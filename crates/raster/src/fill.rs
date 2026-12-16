//! The gap fill (crate document, "Gap fill"): after colour, over the whole raster, read a band
//! of rows at a time ([`GapFill`]). No part of it holds the raster or the bounding rectangle of
//! a gap: the gaps are labelled band by band and joined across the bands, and only a gap that
//! can still be filled keeps its pixels until it is complete.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use parallaxcraft_visibility::Seen;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::grid::{Grid, Pixels, Reason, Rect, State, linear_to_srgb, srgb_to_linear};
use crate::surface::{Scene, Top, TopSurface};
use crate::{FILL_FIT_RMS_PIXELS, FILL_MAX_LEVEL, FILL_MIN_UP, FILL_WIDTH_LIMIT, TILE_SIZE};

/// Which enclosed empty pixels the fill closes: the step setting `fill` (crate document, "Gap
/// fill"; owner decision pxc-maec).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FillMode {
    /// Every enclosed hole of surface-gap, occlusion and no-valid-image pixels up to the width
    /// limit, from its observed border, with no plane or camera check (the default; as the
    /// reference's hole filling). A masked pixel is never part of a hole.
    #[default]
    Holes,
    /// Only enclosed surface gaps, each with the plane and camera checks.
    Gaps,
    /// No fill: the holes of [`FillMode::Holes`] are found and counted, and each stays empty
    /// (refused as `switched_off`).
    Off,
}

impl FillMode {
    /// The words of the setting, the default first.
    pub const WORDS: [&'static str; 3] = ["holes", "gaps", "off"];

    pub fn from_word(word: &str) -> Option<Self> {
        match word {
            "holes" => Some(Self::Holes),
            "gaps" => Some(Self::Gaps),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Self::Holes => "holes",
            Self::Gaps => "gaps",
            Self::Off => "off",
        }
    }
}

/// What the fill did.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FillReport {
    /// The holes: connected groups of the pixels the fill takes (surface gaps; with
    /// [`FillMode::Holes`] and [`FillMode::Off`] also occlusion and no valid image).
    pub gaps: u64,
    pub filled_gaps: u64,
    pub filled_pixels: u64,
    /// Gaps left empty, by reason code: `not_enclosed`, `too_wide`, `plane_fit`,
    /// `plane_facing`, `outside_volume`, `no_camera`, `no_data`, `switched_off` (the step's
    /// `fill` setting).
    pub refused: BTreeMap<String, u64>,
}

const NEIGHBOURS_4: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const NEIGHBOURS_8: [(i64, i64); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// The pixel index of (x, y) + (dx, dy), when inside the raster.
fn step(w: u32, h: u32, p: usize, d: (i64, i64)) -> Option<usize> {
    let (x, y) = ((p % w as usize) as i64 + d.0, (p / w as usize) as i64 + d.1);
    (x >= 0 && y >= 0 && x < w as i64 && y < h as i64).then(|| y as usize * w as usize + x as usize)
}

/// The class of a pixel for the fill: in a hole ([`FillMode`]), observed, or any other pixel.
const OTHER: u8 = 0;
const GAP: u8 = 1;
const OBSERVED: u8 = 2;

fn class_of(state: u8, reason: u8, mode: FillMode) -> u8 {
    let hole_reason = reason == Reason::SurfaceGap as u8
        || (mode != FillMode::Gaps
            && (reason == Reason::Occlusion as u8 || reason == Reason::NoValidImage as u8));
    if state == State::Empty as u8 && hole_reason {
        GAP
    } else if state == State::Observed as u8 {
        OBSERVED
    } else {
        OTHER
    }
}

/// The square of the half width limit: a gap pixel farther than this from every pixel that is not
/// a surface gap makes its gap too wide (`2 d − 1 > FILL_WIDTH_LIMIT`).
fn half_limit_squared() -> f64 {
    let r = (FILL_WIDTH_LIMIT + 1.0) / 2.0;
    r * r
}

/// The rows above and below a pixel that can hold a pixel within the half width limit: the
/// reach of the width pre-check, and at least the one row of the neighbours.
pub fn halo_rows() -> u32 {
    (half_limit_squared().sqrt().floor() as u32).max(1)
}

/// Bytes per held pixel of a gap that can be filled while it is open: its index and its share of
/// the sites (a pixel of a gap one pixel wide has about 3 sites of its own).
const OPEN_GAP_BYTES_PER_PIXEL: u64 = 8 + 3 * std::mem::size_of::<Site>() as u64;

/// The peak memory of a [`GapFill`] of a raster `width` pixels wide given rows of tiles of
/// `tile` rows, without the rows given to it: the rows it holds (class and colour, `tile` and
/// the halo on each side), the labels of a row of tiles, the distances along those rows, and as
/// many pixels of open gaps that can be filled as a row of tiles has. A raster whose gaps that
/// can be filled are open over more rows than that (enclosed cracks one pixel wide down most of
/// the raster) holds their pixels beyond it.
pub fn memory(width: u32, tile: u32) -> u64 {
    let (w, t, halo) = (u64::from(width), u64::from(tile), u64::from(halo_rows()));
    let held = (t + 2 * halo) * w;
    held * (4 + 2) + (t + 1) * w * 4 + t * w * OPEN_GAP_BYTES_PER_PIXEL
}

/// A pixel next to a gap that is not a surface gap (a site of the width check; an observed one
/// is a border pixel with its colour).
#[derive(Clone, Copy, Debug)]
struct Site {
    pixel: usize,
    class: u8,
    rgb: [u8; 3],
}

/// One gap while its bands are read, joined across them.
#[derive(Clone, Debug, Default)]
struct Part {
    /// The first pixel in raster order.
    first: usize,
    /// Every 4-neighbour seen so far is inside the raster and observed or in the gap.
    enclosed: bool,
    /// A pixel is farther than the half width limit from every pixel that is not a gap.
    too_wide: bool,
    /// The pixels and the sites seen so far, while the gap can be filled.
    pixels: Vec<usize>,
    sites: Vec<Site>,
}

impl Part {
    fn collecting(&self) -> bool {
        self.enclosed && !self.too_wide
    }

    fn stop_collecting(&mut self) {
        if !self.collecting() {
            self.pixels = Vec::new();
            self.sites = Vec::new();
        }
    }
}

const NONE: u32 = u32::MAX;

/// The rows of the raster that the fill holds: their class and colour.
#[derive(Debug, Default)]
struct Window {
    /// The first row held.
    y0: usize,
    rows: usize,
    class: Vec<u8>,
    rgb: Vec<u8>,
}

/// The gap fill of a raster, given its rows a band at a time from the top
/// ([`GapFill::push`]), then [`GapFill::finish`]. It holds the rows of the band being labelled
/// and [`halo_rows`] on each side, the labels of the last labelled row, and the gaps that have
/// pixels in that row (the open gaps). A gap is complete when a band has none of its pixels in
/// its last row: then its fill is decided, with the rules of the crate document, from its own
/// pixels and its observed border only.
///
/// The width pre-check: a gap with a pixel farther than the half width limit from every pixel
/// that is not a surface gap (exactly, from the rows of the halo) is too wide. The width check of
/// a gap ([`width_within_limit`]) gives each pixel the distance to a pixel that is not a gap, so
/// never less than the nearest; so the pre-check refuses only gaps that the check refuses, and a
/// gap too wide to fill never keeps its pixels. A gap that is not enclosed keeps none either.
pub struct GapFill<'s, 'a> {
    scene: &'s Scene<'a>,
    grid: &'s Grid,
    mode: FillMode,
    w: usize,
    h: usize,
    halo: usize,
    window: Window,
    /// The rows labelled so far.
    done: usize,
    /// The part of each pixel of row `done - 1` (`NONE`: not a gap).
    last: Vec<u32>,
    parts: Vec<Part>,
    parent: Vec<u32>,
    report: FillReport,
    filled: Vec<(usize, [u8; 3])>,
    /// The complete gaps, as the tests see them.
    #[cfg(test)]
    complete: Vec<Part>,
}

impl std::fmt::Debug for GapFill<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GapFill").field("done", &self.done).field("open", &self.parts.len()).finish()
    }
}

impl<'s, 'a> GapFill<'s, 'a> {
    /// The fill of a raster of `grid` by `mode`; with [`FillMode::Off`] it finds the holes and
    /// leaves each empty with the reason `switched_off`.
    pub fn new(scene: &'s Scene<'a>, grid: &'s Grid, mode: FillMode) -> Self {
        Self {
            scene,
            grid,
            mode,
            w: grid.width as usize,
            h: grid.height as usize,
            halo: halo_rows() as usize,
            window: Window::default(),
            done: 0,
            last: Vec::new(),
            parts: Vec::new(),
            parent: Vec::new(),
            report: FillReport::default(),
            filled: Vec::new(),
            #[cfg(test)]
            complete: Vec::new(),
        }
    }

    /// The next rows of the raster, in order from the top, as wide as the raster (the states,
    /// reasons and colours are read).
    pub fn push(&mut self, band: &Pixels) {
        if band.w as usize != self.w {
            return;
        }
        let n = band.w as usize * band.h as usize;
        let win = &mut self.window;
        win.class.reserve_exact(n);
        win.rgb.reserve_exact(3 * n);
        let mode = self.mode;
        win.class.extend((0..n).map(|i| class_of(band.state[i], band.reason[i], mode)));
        win.rgb.extend_from_slice(&band.rgb[..3 * n]);
        win.rows += band.h as usize;
        let end = win.y0 + win.rows;
        // The rows whose halo below is held (all of them at the raster's end).
        let ready = if end >= self.h { self.h } else { end.saturating_sub(self.halo) };
        if ready > self.done {
            self.label(self.done, ready);
        }
    }

    /// The report and the filled pixels (raster index and colour, in raster order). Rows not
    /// given are not labelled.
    pub fn finish(mut self) -> (FillReport, Vec<(usize, [u8; 3])>) {
        let end = (self.window.y0 + self.window.rows).min(self.h);
        if end > self.done {
            self.label(self.done, end);
        }
        // Every open gap is complete now.
        let open: Vec<usize> = (0..self.parts.len()).filter(|&k| self.parent[k] == k as u32).collect();
        let parts: Vec<Part> = open.into_iter().map(|k| std::mem::take(&mut self.parts[k])).collect();
        self.decide(parts);
        self.filled.sort_unstable_by_key(|f| f.0);
        (self.report, self.filled)
    }

    fn find(&mut self, mut k: u32) -> u32 {
        while self.parent[k as usize] != k {
            let up = self.parent[self.parent[k as usize] as usize];
            self.parent[k as usize] = up;
            k = up;
        }
        k
    }

    /// Joins two parts; gives the root.
    fn union(&mut self, a: u32, b: u32) -> u32 {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return ra;
        }
        let (root, other) = if self.parts[ra as usize].pixels.len() >= self.parts[rb as usize].pixels.len() {
            (ra, rb)
        } else {
            (rb, ra)
        };
        let o = std::mem::take(&mut self.parts[other as usize]);
        self.parent[other as usize] = root;
        let r = &mut self.parts[root as usize];
        r.first = r.first.min(o.first);
        r.enclosed &= o.enclosed;
        r.too_wide |= o.too_wide;
        if r.collecting() {
            r.pixels.extend(o.pixels);
            r.sites.extend(o.sites);
        } else {
            r.stop_collecting();
        }
        root
    }

    fn class(&self, y: usize, x: usize) -> u8 {
        self.window.class[(y - self.window.y0) * self.w + x]
    }

    /// Labels rows `a..b` (held, with their halo), joins them to the open gaps, decides the
    /// gaps that are complete, and drops the rows that no later band needs.
    fn label(&mut self, a: usize, b: usize) {
        let w = self.w;
        // The labels of row a − 1 (the open gaps), then of rows a..b.
        let mut labels = vec![NONE; (b - a + 1) * w];
        if a > 0 && self.last.len() == w {
            labels[..w].copy_from_slice(&self.last);
        }
        for y in a..b {
            let row = (y - a + 1) * w;
            let mut x = 0;
            while x < w {
                if self.class(y, x) != GAP {
                    x += 1;
                    continue;
                }
                let l = x;
                while x < w && self.class(y, x) == GAP {
                    x += 1;
                }
                let mut part = NONE;
                for u in l..x {
                    let above = labels[row - w + u];
                    if above != NONE {
                        part = if part == NONE { self.find(above) } else { self.union(part, above) };
                    }
                }
                if part == NONE {
                    part = self.parts.len() as u32;
                    self.parts.push(Part { first: y * w + l, enclosed: true, ..Part::default() });
                    self.parent.push(part);
                }
                labels[row + l..row + x].fill(part);
            }
        }
        self.enclosure(a, b, &labels);
        self.width_check(a, b, &labels);
        self.collect(a, b, &labels);
        // The gaps with a pixel in row b − 1 stay open; the others are complete.
        let mut open = vec![false; self.parts.len()];
        let mut last = labels[(b - a) * w..].to_vec();
        if b < self.h {
            for l in last.iter_mut().filter(|l| **l != NONE) {
                *l = self.find(*l);
                open[*l as usize] = true;
            }
        }
        let mut complete = Vec::new();
        let mut parts = Vec::new();
        let mut renamed = vec![NONE; self.parts.len()];
        for k in 0..self.parts.len() {
            if self.parent[k] != k as u32 {
                continue;
            }
            let part = std::mem::take(&mut self.parts[k]);
            if open[k] {
                renamed[k] = parts.len() as u32;
                parts.push(part);
            } else {
                complete.push(part);
            }
        }
        for l in last.iter_mut().filter(|l| **l != NONE) {
            *l = renamed[*l as usize];
        }
        self.parent = (0..parts.len() as u32).collect();
        self.parts = parts;
        self.last = last;
        self.done = b;
        self.decide(complete);
        // Keep the halo above the next band.
        let keep_from = b.saturating_sub(self.halo).max(self.window.y0);
        let drop = keep_from - self.window.y0;
        self.window.class.drain(..drop * w);
        self.window.rgb.drain(..3 * drop * w);
        self.window.y0 = keep_from;
        self.window.rows -= drop;
    }

    /// The enclosure of each gap: a 4-neighbour outside the raster, or neither observed nor a
    /// gap, opens it.
    fn enclosure(&mut self, a: usize, b: usize, labels: &[u32]) {
        let (w, h) = (self.w, self.h);
        for y in a..b {
            let row = (y - a + 1) * w;
            for x in 0..w {
                let l = labels[row + x];
                if l == NONE {
                    continue;
                }
                let root = self.find(l) as usize;
                if !self.parts[root].enclosed {
                    continue;
                }
                let closes = |s: &Self, yy: usize, xx: usize| s.class(yy, xx) != OTHER;
                let enclosed = x > 0
                    && x + 1 < w
                    && y > 0
                    && y + 1 < h
                    && closes(self, y, x - 1)
                    && closes(self, y, x + 1)
                    && closes(self, y - 1, x)
                    && closes(self, y + 1, x);
                if !enclosed {
                    self.parts[root].enclosed = false;
                    self.parts[root].stop_collecting();
                }
            }
        }
    }

    /// The width pre-check (type document) of the pixels of gaps that can still be filled.
    fn width_check(&mut self, a: usize, b: usize, labels: &[u32]) {
        let (w, h, reach) = (self.w, self.h, self.halo);
        let limit = half_limit_squared();
        let far = (reach + 1) as u64;
        // The distance along its row from each pixel to the nearest pixel that is not a gap,
        // `far` when none is nearer, for the rows of the band and its reach.
        let (r0, r1) = (a.saturating_sub(reach), (b + reach).min(h));
        let mut along = vec![far as u16; (r1 - r0) * w];
        for y in r0..r1 {
            let out = &mut along[(y - r0) * w..(y - r0 + 1) * w];
            let mut d = far;
            for (x, o) in out.iter_mut().enumerate() {
                d = if self.class(y, x) != GAP { 0 } else { (d + 1).min(far) };
                *o = d as u16;
            }
            let mut d = far;
            for x in (0..w).rev() {
                d = if self.class(y, x) != GAP { 0 } else { (d + 1).min(far) };
                out[x] = out[x].min(d as u16);
            }
        }
        let sq = |v: u16| u64::from(v) * u64::from(v);
        for y in a..b {
            let row = (y - a + 1) * w;
            for x in 0..w {
                let l = labels[row + x];
                if l == NONE {
                    continue;
                }
                let root = self.find(l) as usize;
                if !self.parts[root].collecting() {
                    continue;
                }
                let mut best = sq(along[(y - r0) * w + x]);
                for dy in 1..=reach {
                    let dy2 = (dy * dy) as u64;
                    if dy2 >= best {
                        break;
                    }
                    for yy in [y.checked_sub(dy), Some(y + dy).filter(|&v| v < h)].into_iter().flatten() {
                        best = best.min(dy2 + sq(along[(yy - r0) * w + x]));
                    }
                }
                if best as f64 > limit {
                    self.parts[root].too_wide = true;
                    self.parts[root].stop_collecting();
                }
            }
        }
    }

    /// The pixels and the sites (8-neighbours inside the raster that are not gaps) of the gaps
    /// that can still be filled.
    fn collect(&mut self, a: usize, b: usize, labels: &[u32]) {
        let (w, h) = (self.w as u32, self.h as u32);
        for y in a..b {
            let row = (y - a + 1) * self.w;
            for x in 0..self.w {
                let l = labels[row + x];
                if l == NONE {
                    continue;
                }
                let root = self.find(l) as usize;
                if !self.parts[root].collecting() {
                    continue;
                }
                let p = y * self.w + x;
                let mut sites = Vec::new();
                for d in NEIGHBOURS_8 {
                    if let Some(q) = step(w, h, p, d) {
                        let (qy, qx) = (q / self.w, q % self.w);
                        let class = self.class(qy, qx);
                        if class != GAP {
                            let i = 3 * ((qy - self.window.y0) * self.w + qx);
                            let mut rgb = [0; 3];
                            rgb.copy_from_slice(&self.window.rgb[i..i + 3]);
                            sites.push(Site { pixel: q, class, rgb });
                        }
                    }
                }
                let part = &mut self.parts[root];
                part.pixels.push(p);
                part.sites.extend(sites);
            }
        }
    }

    /// The fill of complete gaps.
    fn decide(&mut self, parts: Vec<Part>) {
        if parts.is_empty() {
            return;
        }
        #[cfg(test)]
        self.complete.extend(parts.iter().cloned());
        let (scene, grid, mode) = (self.scene, self.grid, self.mode);
        let outcomes: Vec<Decision> = parts
            .into_par_iter()
            .map(|part| {
                if mode == FillMode::Off {
                    return Err("switched_off");
                }
                if !part.enclosed {
                    return Err("not_enclosed");
                }
                if part.too_wide {
                    return Err("too_wide");
                }
                let gap = Gap::new(grid, part);
                let values = fill_gap(scene, grid, &gap, mode)?;
                Ok(gap.order.into_iter().zip(values).collect())
            })
            .collect();
        for o in outcomes {
            self.report.gaps += 1;
            match o {
                Ok(values) => {
                    self.report.filled_gaps += 1;
                    self.report.filled_pixels += values.len() as u64;
                    self.filled.extend(values);
                }
                Err(code) => *self.report.refused.entry(code.to_string()).or_default() += 1,
            }
        }
    }
}

/// Fills the enclosed holes of a whole raster in place by `mode`, a band of [`TILE_SIZE`] rows
/// at a time ([`GapFill`]).
pub fn fill(scene: &Scene<'_>, grid: &Grid, raster: &mut Pixels, mode: FillMode) -> FillReport {
    fill_in_bands(scene, grid, raster, mode, TILE_SIZE)
}

/// [`fill`] with bands of `rows` rows (the result does not depend on it).
pub fn fill_in_bands(
    scene: &Scene<'_>,
    grid: &Grid,
    raster: &mut Pixels,
    mode: FillMode,
    rows: u32,
) -> FillReport {
    let mut f = GapFill::new(scene, grid, mode);
    let rows = rows.max(1);
    let mut y0 = 0;
    while y0 < raster.h {
        let n = rows.min(raster.h - y0);
        f.push(&raster.crop(&Rect { x0: 0, y0, w: raster.w, h: n }));
        y0 += n;
    }
    let (report, filled) = f.finish();
    apply(raster, &filled);
    report
}

/// Sets filled pixels (index into `px` and colour) on pixels of a raster or a tile.
pub fn apply(px: &mut Pixels, filled: &[(usize, [u8; 3])]) {
    for &(i, rgb) in filled {
        if i >= px.state.len() {
            continue;
        }
        px.state[i] = State::Filled as u8;
        px.reason[i] = Reason::None as u8;
        px.rgb[3 * i..3 * i + 3].copy_from_slice(&rgb);
    }
}

/// The fill of a complete gap: its filled pixels and their colours, or the reason code why it
/// stays empty.
type Decision = Result<Vec<(usize, [u8; 3])>, &'static str>;

/// A complete gap that can be filled: its pixels in the order of the breadth-first walk from its
/// first pixel (the neighbours in the order of NEIGHBOURS_4: the first refused pixel names the
/// reason, and the width search breaks ties by it), and its sites.
struct Gap {
    order: Vec<usize>,
    member: HashMap<usize, usize>,
    sites: HashMap<usize, (u8, [u8; 3])>,
}

impl Gap {
    fn new(grid: &Grid, part: Part) -> Self {
        let (w, h) = (grid.width, grid.height);
        let pixels: std::collections::HashSet<usize> = part.pixels.into_iter().collect();
        let mut order = vec![part.first];
        let mut member = HashMap::with_capacity(pixels.len());
        member.insert(part.first, 0);
        let mut k = 0;
        while k < order.len() {
            let p = order[k];
            k += 1;
            for d in NEIGHBOURS_4 {
                if let Some(q) = step(w, h, p, d)
                    && pixels.contains(&q)
                    && !member.contains_key(&q)
                {
                    member.insert(q, order.len());
                    order.push(q);
                }
            }
        }
        let sites = part.sites.into_iter().map(|s| (s.pixel, (s.class, s.rgb))).collect();
        Self { order, member, sites }
    }

    fn observed(&self, p: usize) -> bool {
        self.sites.get(&p).is_some_and(|s| s.0 == OBSERVED)
    }

    fn rgb(&self, p: usize) -> [u8; 3] {
        self.sites.get(&p).map_or([0; 3], |s| s.1)
    }
}

/// The fill colours of one gap (in the order of its walk), or the reason code why it stays empty.
/// The plane and camera checks are those of [`FillMode::Gaps`]; a hole of [`FillMode::Holes`]
/// needs its enclosure, its width and data on its border only.
fn fill_gap(scene: &Scene<'_>, grid: &Grid, gap: &Gap, mode: FillMode) -> Result<Vec<[u8; 3]>, &'static str> {
    let (w, h) = (grid.width, grid.height);
    // Enclosed: every 4-neighbour is inside the raster and observed (or in the gap).
    let mut border: Vec<usize> = Vec::new();
    for &p in &gap.order {
        for d in NEIGHBOURS_4 {
            match step(w, h, p, d) {
                None => return Err("not_enclosed"),
                Some(q) if gap.member.contains_key(&q) => {}
                Some(q) if gap.observed(q) => border.push(q),
                Some(_) => return Err("not_enclosed"),
            }
        }
    }
    border.sort_unstable();
    border.dedup();
    width_within_limit(w, h, gap)?;
    if mode != FillMode::Gaps {
        return pull_push(w, gap, &border);
    }
    let (centroid, normal) = border_plane(scene, grid, &border)?;
    for &p in &gap.order {
        let (i, j) = ((p % w as usize) as u32, (p / w as usize) as u32);
        let point = scene.on_plane(&centroid, &normal, grid.centre(i, j)).ok_or("plane_facing")?;
        if !scene.volume.contains(&point) {
            return Err("outside_volume");
        }
        if !some_camera_sees(scene, grid, &centroid, &normal, &point, i, j) {
            return Err("no_camera");
        }
    }
    pull_push(w, gap, &border)
}

/// The width check: the largest disc inside the gap, `2 d − 1` pixels, at most the limit. The
/// distance of a gap pixel is to a site found by propagation (never less than the nearest).
fn width_within_limit(w: u32, h: u32, gap: &Gap) -> Result<(), &'static str> {
    let xy = |p: usize| ((p % w as usize) as i64, (p / w as usize) as i64);
    let d2 = |a: (i64, i64), b: (i64, i64)| ((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)) as u64;
    // Nearest site (a pixel that is not a gap) of each gap pixel, by propagation.
    let mut best: Vec<(u64, (i64, i64))> = vec![(u64::MAX, (0, 0)); gap.order.len()];
    let mut heap = BinaryHeap::new();
    for (k, &p) in gap.order.iter().enumerate() {
        for d in NEIGHBOURS_8 {
            if let Some(q) = step(w, h, p, d)
                && gap.sites.contains_key(&q)
            {
                let v = d2(xy(p), xy(q));
                if v < best[k].0 {
                    best[k] = (v, xy(q));
                }
            }
        }
        if best[k].0 != u64::MAX {
            heap.push(Reverse((best[k].0, k)));
        }
    }
    let limit = (FILL_WIDTH_LIMIT + 1.0) / 2.0;
    let mut largest = 0u64;
    while let Some(Reverse((v, k))) = heap.pop() {
        if v != best[k].0 {
            continue;
        }
        largest = largest.max(v);
        if (largest as f64).sqrt() > limit {
            return Err("too_wide");
        }
        let site = best[k].1;
        for d in NEIGHBOURS_8 {
            if let Some(q) = step(w, h, gap.order[k], d)
                && let Some(&kq) = gap.member.get(&q)
            {
                let vq = d2(xy(q), site);
                if vq < best[kq].0 {
                    best[kq] = (vq, site);
                    heap.push(Reverse((vq, kq)));
                }
            }
        }
    }
    let width = 2.0 * (largest as f64).sqrt() - 1.0;
    if width > FILL_WIDTH_LIMIT { Err("too_wide") } else { Ok(()) }
}

/// The plane of the top points of the border pixels (total least squares): a point on it and
/// its unit normal. The normal points up, or with [`TopSurface::Topmost`] to the side that the
/// border faces face (the side their colours were seen from).
fn border_plane(
    scene: &Scene<'_>,
    grid: &Grid,
    border: &[usize],
) -> Result<(Vector3<f64>, Vector3<f64>), &'static str> {
    let w = grid.width as usize;
    let tops: Vec<Top> =
        border.iter().filter_map(|&p| scene.top_at(grid.centre((p % w) as u32, (p / w) as u32))).collect();
    let points: Vec<Vector3<f64>> = tops.iter().map(|t| t.point).collect();
    if points.len() < 3 || points.len() != border.len() {
        return Err("plane_fit");
    }
    let centroid = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let mut cov = Matrix3::zeros();
    for p in &points {
        let d = p - centroid;
        cov += d * d.transpose();
    }
    // Capped (pxc-1d0): nalgebra's uncapped eigen never returns on a non-converging matrix.
    let eig = SymmetricEigen::try_new(cov, f64::EPSILON, 1000).ok_or("plane_fit")?;
    let mut k = 0;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[k] {
            k = i;
        }
    }
    let mut normal = eig.eigenvectors.column(k).into_owned();
    let up = scene.frame.up();
    let side = match scene.top_surface {
        TopSurface::FrontFacing => up,
        TopSurface::Topmost => tops.iter().map(|t| t.normal).sum(),
    };
    if normal.dot(&side) < 0.0 {
        normal = -normal;
    }
    let rms = (eig.eigenvalues[k].max(0.0) / points.len() as f64).sqrt();
    // The plane must meet the plan rays well (NaN fails both checks).
    if normal.dot(&up).is_nan() || normal.dot(&up).abs() < FILL_MIN_UP {
        return Err("plane_facing");
    }
    if rms.is_nan() || rms > FILL_FIT_RMS_PIXELS * grid.pixel {
        return Err("plane_fit");
    }
    Ok((centroid, normal))
}

/// Whether one camera sees the front of the plane at the point, has the pixel's footprint on
/// the plane in its valid region and unmasked, and passes the occlusion-only query.
fn some_camera_sees(
    scene: &Scene<'_>,
    grid: &Grid,
    centroid: &Vector3<f64>,
    normal: &Vector3<f64>,
    point: &Vector3<f64>,
    i: u32,
    j: u32,
) -> bool {
    // Any camera will do: the order of the walk does not change the answer.
    (0..scene.cameras.len()).any(|c| {
        let cam = &scene.cameras[c];
        if (cam.centre() - point).dot(normal) <= 0.0 {
            return false;
        }
        let (fi, fj) = (i as f64, j as f64);
        let footprint = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .iter()
            .map(|(di, dj)| scene.on_plane(centroid, normal, grid.plan_at(fi + di, fj + dj)))
            .chain(std::iter::once(Some(*point)));
        for p in footprint {
            match p.and_then(|p| cam.pixel(&p)) {
                Some(px) if !cam.masked(&px) => {}
                _ => return false,
            }
        }
        scene.index.point_visible(cam.centre(), point) == Seen::Visible
    })
}

/// The cells of one pull–push level: the linear colour sum and the count of border pixels.
type Cells = HashMap<(i64, i64), ([f64; 3], f64)>;

/// Pull–push from the observed border of the whole gap (crate document).
fn pull_push(w: u32, gap: &Gap, border: &[usize]) -> Result<Vec<[u8; 3]>, &'static str> {
    let w = w as usize;
    let mut levels: Vec<Cells> = Vec::new();
    for l in 1..=FILL_MAX_LEVEL {
        let mut cells = Cells::new();
        for &p in border {
            let (x, y) = ((p % w) as i64, (p / w) as i64);
            let e = cells.entry((x >> l, y >> l)).or_insert(([0.0; 3], 0.0));
            let rgb = gap.rgb(p);
            for k in 0..3 {
                e.0[k] += srgb_to_linear(rgb[k]);
            }
            e.1 += 1.0;
        }
        levels.push(cells);
    }
    let mut out = Vec::with_capacity(gap.order.len());
    for &p in &gap.order {
        let (x, y) = ((p % w) as f64, (p / w) as f64);
        let mut value = None;
        for (li, cells) in levels.iter().enumerate() {
            let s = (1u64 << (li + 1)) as f64;
            let (fx, fy) = ((x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5);
            let (cx, cy) = (fx.floor(), fy.floor());
            let (ax, ay) = (fx - cx, fy - cy);
            let mut sum = [0.0; 3];
            let mut weight = 0.0;
            for (dy, wy) in [(0i64, 1.0 - ay), (1, ay)] {
                for (dx, wx) in [(0i64, 1.0 - ax), (1, ax)] {
                    let wgt = wx * wy;
                    if wgt <= 0.0 {
                        continue;
                    }
                    if let Some((c, n)) = cells.get(&(cx as i64 + dx, cy as i64 + dy)) {
                        for k in 0..3 {
                            sum[k] += wgt * c[k] / n;
                        }
                        weight += wgt;
                    }
                }
            }
            if weight > 0.0 {
                value = Some(sum.map(|v| linear_to_srgb(v / weight)));
                break;
            }
        }
        out.push(value.ok_or("no_data")?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::testkit::{Kit, rotation_q};

    /// A raster of gaps, observed pixels and other empty pixels from a fixed sequence, with a
    /// square gap of `wide` pixels in an observed frame (0: none).
    fn raster(w: u32, h: u32, share: u32, seed: u32, wide: u32) -> Pixels {
        let mut px = Pixels::empty(w, h, Reason::SurfaceGap);
        let mut s = seed;
        for i in 0..(w * h) as usize {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let (x, y) = (i as u32 % w, i as u32 / w);
            let in_frame = wide > 0 && x >= 2 && y >= 2 && x < wide + 6 && y < wide + 6;
            let in_square = in_frame && x >= 4 && y >= 4 && x < wide + 4 && y < wide + 4;
            match s % 10 {
                _ if in_square => {}
                k if k < share && !in_frame => {}
                9 if !in_frame => px.reason[i] = Reason::Mask as u8,
                _ => {
                    px.state[i] = State::Observed as u8;
                    px.reason[i] = Reason::None as u8;
                    px.rgb[3 * i] = s as u8;
                }
            }
        }
        px
    }

    /// Guards the labels joined across bands: on rasters of gaps, observed pixels and other
    /// empty pixels, every band height gives the gaps of the plain search (4-connected, first
    /// pixel in raster order), the enclosure by the rule (every 4-neighbour inside and observed or
    /// in the gap), the width pre-check by the exact distance to the nearest pixel that is not a
    /// gap, and for a gap that can be filled the breadth-first order of the plain search and its
    /// sites. A square gap wider than the limit is refused by the pre-check, which the width check
    /// of the gap agrees with.
    #[test]
    fn gaps_joined_across_bands_follow_the_plain_rule() {
        let kit = Kit::default();
        let q = rotation_q();
        let (index, cameras, _) = kit.render(&q);
        let volume = Kit::volume(&q, [-1.0; 3], [1.0; 3]);
        let scene = Scene::new(&index, Kit::frame(&q), volume, &cameras);
        let mut kinds = [false; 3];
        for (w, h, share, wide) in [
            (40u32, 30u32, 5u32, 0u32),
            (17, 23, 7, 0),
            (64, 9, 3, 0),
            (1, 12, 6, 0),
            (90, 80, 4, 70),
            (75, 74, 4, 64),
        ] {
            let px = raster(w, h, share, 0x9e37_79b9 ^ w, wide);
            let n = (w * h) as usize;
            let is_gap = |i: usize| class_of(px.state[i], px.reason[i], FillMode::Gaps) == GAP;
            // The plain search: breadth first from each unseen gap pixel, in raster order.
            let mut want = Vec::new();
            let mut seen = vec![false; n];
            for start in 0..n {
                if seen[start] || !is_gap(start) {
                    continue;
                }
                let mut gap = vec![start];
                seen[start] = true;
                let mut k = 0;
                while k < gap.len() {
                    let p = gap[k];
                    k += 1;
                    for d in NEIGHBOURS_4 {
                        if let Some(q) = step(w, h, p, d)
                            && !seen[q]
                            && is_gap(q)
                        {
                            seen[q] = true;
                            gap.push(q);
                        }
                    }
                }
                let enclosed = gap.iter().all(|&p| {
                    NEIGHBOURS_4.iter().all(|&d| {
                        step(w, h, p, d).is_some_and(|q| is_gap(q) || px.state[q] == State::Observed as u8)
                    })
                });
                let far = gap.iter().any(|&p| {
                    let (x, y) = ((p % w as usize) as i64, (p / w as usize) as i64);
                    let nearest = (0..n)
                        .filter(|&q| !is_gap(q))
                        .map(|q| ((q % w as usize) as i64 - x).pow(2) + ((q / w as usize) as i64 - y).pow(2))
                        .min()
                        .unwrap_or(i64::MAX);
                    nearest as f64 > half_limit_squared()
                });
                let mut sites: Vec<usize> = gap
                    .iter()
                    .flat_map(|&p| NEIGHBOURS_8.iter().filter_map(move |&d| step(w, h, p, d)))
                    .filter(|&q| !is_gap(q))
                    .collect();
                sites.sort_unstable();
                sites.dedup();
                want.push((gap[0], enclosed, far, gap, sites));
            }
            let grid = Grid { pixel: 1.0, left: 0, top: 0, width: w, height: h };
            for rows in [1, 2, 3, 7, h] {
                // Off finds the holes of `holes`: the raster has surface gaps and masks only.
                let mut f = GapFill::new(&scene, &grid, FillMode::Off);
                let mut y0 = 0;
                while y0 < h {
                    let k = rows.min(h - y0);
                    f.push(&px.crop(&Rect { x0: 0, y0, w, h: k }));
                    y0 += k;
                }
                let complete = std::mem::take(&mut f.complete);
                let (report, _) = f.finish();
                let mut got = complete;
                got.sort_by_key(|p| p.first);
                assert_eq!(got.len(), want.len(), "{w} × {h} in bands of {rows}");
                assert_eq!(report.gaps, want.len() as u64);
                for (part, (first, enclosed, far, gap, sites)) in got.into_iter().zip(&want) {
                    let at = format!("gap at {first} of {w} × {h} in bands of {rows}");
                    assert_eq!(
                        (part.first, part.enclosed, part.too_wide && part.enclosed),
                        (*first, *enclosed, *far && *enclosed),
                        "{at}"
                    );
                    kinds[0] |= *enclosed && !*far;
                    kinds[1] |= !*enclosed;
                    kinds[2] |= *enclosed && *far;
                    if part.collecting() {
                        let g = Gap::new(&grid, part);
                        assert_eq!(&g.order, gap, "{at}");
                        let mut s: Vec<usize> = g.sites.keys().copied().collect();
                        s.sort_unstable();
                        assert_eq!(&s, sites, "{at}");
                        assert!(width_within_limit(w, h, &g).is_ok(), "{at}");
                    } else if *enclosed {
                        // The pre-check refused it: the width check of the whole gap does too.
                        let g = Gap {
                            order: gap.clone(),
                            member: gap.iter().enumerate().map(|(k, &p)| (p, k)).collect(),
                            sites: sites.iter().map(|&q| (q, (OBSERVED, [0; 3]))).collect(),
                        };
                        assert_eq!(width_within_limit(w, h, &g), Err("too_wide"), "{at}");
                    }
                }
            }
        }
        assert_eq!(kinds, [true; 3], "gaps that can be filled, not enclosed, and too wide");
    }
}
