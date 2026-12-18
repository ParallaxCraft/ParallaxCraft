//! Seams moved by image content: the step setting `seams` = `content` (plans/fv/dense.md §5.14a,
//! "Seams moved by image content"; FV-01). A seam is put where the two images at its sides agree,
//! by exact minimum cuts (the idea: Kwatra et al. 2003; the moves: Boykov, Veksler, Zabih 2001;
//! the solver: [`parallaxcraft_geometry::maxflow`], Boykov and Kolmogorov 2004).
//!
//! # The seam lattice and its inputs
//!
//! Level `s` of the raster's pyramid lattice (`seam_scale` `full`, `1/2`, `1/4`, `1/8`: s = 0 to
//! 3): a seam pixel is a square of 2^s × 2^s output pixels from the raster's first pixel. Per
//! output pixel the colour step gives every valid source in score order with its score and its
//! colour ([`Stack`]). Per seam pixel [`SeamInputs`] keeps its observed output pixels and, per
//! image with a valid sample on at least one of them (an allowed image), the count of its valid
//! samples, their colours summed in linear light as whole numbers (1/65535 of white), and their
//! scores summed. Sums of whole numbers do not depend on their order, so every task that adds the
//! same samples gets the same values.
//!
//! # Features and the sum
//!
//! An image has a feature at a seam pixel where it has a valid sample on every observed output
//! pixel of it: per channel `log2(c + c0) − log2(m + c0)` in whole units of 2^−16 stop, `c` the
//! mean of its samples over the seam pixel, `m` the mean of its valid samples over a square of
//! [`MEAN_RADIUS_PIXELS`] output pixels each side of the seam pixel ([`mean_radius`] seam pixels,
//! at least one), `c0` = [`C0`]. The sum E = Σ D_P(L_P) + Σ V_PQ(L_P, L_Q) of the design, with
//! every term a whole number of [`UNIT`] per stop:
//!
//! - `D_P(l) = seam_stay · k · 4^s · loss`, the loss of image `l` at P: its mean score less the
//!   start image's, over the score's height error ([`crate::CONTENT_SCORE_HEIGHT_ERROR`] output
//!   pixels, the score's with these seams),
//!   at least 0, at most [`LOSS_MAX`]. The score of the default seams is the plan error of a
//!   sample in output pixels, `hypot(e · t, max(r, 1))`; over `e` it is the tangent `t` of the
//!   nadir score where the photo resolves the output pixel, a number with no unit.
//! - `V_PQ(a, b) = 2^s · (c_len + d_P(a, b) + d_Q(a, b))` for `a ≠ b`; `d_X(a, b)` the sum over the
//!   channels of the absolute feature difference, at most `d_max`, where both have a feature at
//!   X, else `u`. It is a metric between images at each pair of neighbours (`u ≥ d_max / 2`), so
//!   each expansion move is an exact minimum cut.
//!
//! # Bounded moves
//!
//! A pass has lines of frozen seam pixels (columns `x ≡ o_x`, rows `y ≡ o_y` modulo
//! [`SEAM_BLOCK`]); a sweep is four passes with the offsets of [`pass_offset`]; the step runs
//! [`SEAM_SWEEPS`] sweeps. The lattice is cut into squares that own a pass's labels
//! ([`squares`]): square `k` holds the seam pixels with `⌊(x − o_x) / B⌋ = k` (and the same in
//! y), so its first column and row are frozen lines (or the raster's border) and the rest is one
//! block. A square's solve ([`solve_square`]) reads the labels of its square and of the row and
//! column after it (the next lines) from the pass before, and the inputs about them
//! ([`square_window`]); it changes only the block's pixels. For each offered image in rising id
//! (the images that label a pixel of the square or of the line after it), each free pixel where
//! the image is allowed keeps its image or takes the offered one; the choice is the minimum cut
//! of the block's grid graph with the fewest pixels taking the offered image. The rounds over the
//! offered images repeat until one changes nothing, at most [`SEAM_ROUNDS`].
//!
//! The labels of a square are those of the whole lattice solved square by square in any order
//! and grouping: no pair of neighbours joins two blocks of a pass, the inputs are whole numbers
//! summed in any order, and the cut does not depend on the max-flow's order of work.

use std::collections::BTreeMap;

use parallaxcraft_geometry::maxflow::{DOWN, Grid as FlowGrid, INFINITE, RIGHT};
use serde::{Deserialize, Serialize};

use crate::grid::{Grid, NO_SOURCE, Rect, srgb_to_linear};

/// The side of a block of a pass with its line, in seam pixels (Proposal: 512).
pub const SEAM_BLOCK: u32 = 512;
/// The sweeps of four passes (Proposal: 2).
pub const SEAM_SWEEPS: u32 = 2;
/// The rounds over the offered images in a block's solve, at most (Proposal: 4).
pub const SEAM_ROUNDS: u32 = 4;
/// The whole units of one stop (Proposal: 2^16).
pub const UNIT: i64 = 1 << 16;
/// `k`: stops per unit of loss (Proposal: 1/16).
pub const K_PER_LOSS: f64 = 1.0 / 16.0;
/// `c_len`: the cost of a seam per output pixel of its length, stops (Proposal: 1/8).
pub const C_LEN: f64 = 1.0 / 8.0;
/// `d_max`: the largest feature difference counted, stops (Proposal: 3).
pub const D_MAX: f64 = 3.0;
/// `u`: the difference where a comparison is missing, stops (Proposal: `d_max`).
pub const D_MISSING: f64 = D_MAX;
/// `c0`: the floor of the feature against noise in the dark, of white (Proposal: 1/256).
pub const C0: f64 = 1.0 / 256.0;
/// The output pixels each side of a seam pixel over which the feature's mean `m` is taken: a
/// square of about 64 output pixels (Proposal).
pub const MEAN_RADIUS_PIXELS: u32 = 32;
/// The largest loss (a camera level with the point has an infinite score; ours).
pub const LOSS_MAX: f64 = 64.0;
/// The whole units of white in the colour sums.
const WHITE: f64 = 65535.0;

/// The seam pixels each side of a seam pixel of level `s` over which `m` is taken.
pub fn mean_radius(s: u32) -> u32 {
    (MEAN_RADIUS_PIXELS >> s.min(31)).max(1)
}

/// The settings of the seam step (`seam_scale` as its level `s`, `seam_stay`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeamSettings {
    /// The level of the seam lattice: 0 (`full`) to 3 (`1/8`).
    pub level: u32,
    /// `seam_stay`, at least 0.
    pub stay: f64,
}

impl Default for SeamSettings {
    fn default() -> Self {
        Self { level: 2, stay: 1.0 }
    }
}

impl SeamSettings {
    /// The level of a `seam_scale` word.
    pub fn level_of(word: &str) -> Option<u32> {
        Some(match word {
            "full" => 0,
            "1/2" => 1,
            "1/4" => 2,
            "1/8" => 3,
            _ => return None,
        })
    }

    /// The `seam_scale` word of a level.
    pub fn scale_word(level: u32) -> &'static str {
        match level {
            0 => "full",
            1 => "1/2",
            2 => "1/4",
            _ => "1/8",
        }
    }

    /// The seam pixels per side of a raster of `size` output pixels.
    pub fn lattice(&self, size: (u32, u32)) -> (u32, u32) {
        let side = 1u32 << self.level.min(31);
        (size.0.div_ceil(side), size.1.div_ceil(side))
    }
}

/// A rectangle of the seam lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeamRect {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

impl SeamRect {
    pub fn len(&self) -> usize {
        self.w as usize * self.h as usize
    }

    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    pub fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x0 && y >= self.y0 && x - self.x0 < self.w && y - self.y0 < self.h
    }

    /// The index of a seam pixel in the rectangle's row order.
    fn at(&self, x: u32, y: u32) -> usize {
        (y - self.y0) as usize * self.w as usize + (x - self.x0) as usize
    }

    /// The rectangle grown by `n` on every side, within a lattice of `size`.
    pub fn grown(&self, n: u32, size: (u32, u32)) -> SeamRect {
        let x0 = self.x0.saturating_sub(n);
        let y0 = self.y0.saturating_sub(n);
        let x1 = (self.x0 + self.w).saturating_add(n).min(size.0);
        let y1 = (self.y0 + self.h).saturating_add(n).min(size.1);
        SeamRect { x0, y0, w: x1.saturating_sub(x0), h: y1.saturating_sub(y0) }
    }

    /// The part shared with `other`.
    pub fn meet(&self, other: &SeamRect) -> SeamRect {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = (self.x0 + self.w).min(other.x0 + other.w);
        let y1 = (self.y0 + self.h).min(other.y0 + other.h);
        SeamRect { x0, y0, w: x1.saturating_sub(x0), h: y1.saturating_sub(y0) }
    }
}

/// One valid source of an output pixel: its image, its score (the plan error of its sample in
/// output pixels) and its colour (8-bit sRGB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub image: u32,
    pub score: f64,
    pub rgb: [u8; 3],
}

/// Every valid source of each output pixel of a rectangle, in score order (the selected image of
/// the default seams first); an observed pixel has at least one, the others none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stack {
    pub w: u32,
    pub h: u32,
    /// The sources of pixel `p` are `sources[first[p]..first[p + 1]]`.
    pub first: Vec<u32>,
    pub sources: Vec<Source>,
}

impl Stack {
    /// A stack from each pixel's sources, row order.
    pub fn from_pixels(w: u32, h: u32, pixels: impl IntoIterator<Item = Vec<Source>>) -> Self {
        let mut out = Stack { w, h, first: vec![0], sources: Vec::new() };
        for s in pixels {
            out.sources.extend(s);
            out.first.push(out.sources.len() as u32);
        }
        out
    }

    pub fn of(&self, p: usize) -> &[Source] {
        &self.sources[self.first[p] as usize..self.first[p + 1] as usize]
    }
}

/// What one allowed image gives at one seam pixel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    pub image: u32,
    /// Its valid samples on the seam pixel's output pixels.
    pub valid: u32,
    /// Their linear colours summed, 1/65535 of white.
    pub sum: [u64; 3],
    /// Their scores summed.
    pub score: f64,
}

/// The inputs of the seam step on a rectangle of the seam lattice (module document).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeamInputs {
    pub rect: SeamRect,
    /// The observed output pixels of each seam pixel.
    pub observed: Vec<u32>,
    /// The cells of seam pixel `p` are `cells[first[p]..first[p + 1]]`, by rising image id.
    pub first: Vec<u32>,
    pub cells: Vec<Cell>,
}

/// The linear value of an 8-bit sRGB sample in whole units of 1/65535 of white.
fn linear_units(v: u8) -> u64 {
    static TABLE: std::sync::LazyLock<[u64; 256]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|v| (srgb_to_linear(v as u8) * WHITE).round() as u64)
    });
    TABLE[v as usize]
}

impl SeamInputs {
    /// No input on a rectangle.
    pub fn empty(rect: SeamRect) -> Self {
        Self { rect, observed: vec![0; rect.len()], first: vec![0; rect.len() + 1], cells: Vec::new() }
    }

    /// The inputs of the seam pixels of a stack of output pixels whose first pixel is the raster's
    /// pixel `origin` (a multiple of 2^`level` on each axis; a stack that ends inside a seam pixel
    /// ends at the raster's border).
    pub fn of_stack(stack: &Stack, origin: (u32, u32), level: u32) -> Self {
        let side = 1u32 << level.min(31);
        let rect = SeamRect {
            x0: origin.0 >> level,
            y0: origin.1 >> level,
            w: stack.w.div_ceil(side),
            h: stack.h.div_ceil(side),
        };
        let mut out = SeamInputs { rect, observed: Vec::new(), first: vec![0], cells: Vec::new() };
        let mut cells: BTreeMap<u32, Cell> = BTreeMap::new();
        for sy in 0..rect.h {
            for sx in 0..rect.w {
                cells.clear();
                let mut observed = 0;
                for y in sy * side..((sy + 1) * side).min(stack.h) {
                    for x in sx * side..((sx + 1) * side).min(stack.w) {
                        let sources = stack.of((y * stack.w + x) as usize);
                        observed += u32::from(!sources.is_empty());
                        for s in sources {
                            let c = cells.entry(s.image).or_insert(Cell {
                                image: s.image,
                                valid: 0,
                                sum: [0; 3],
                                score: 0.0,
                            });
                            c.valid += 1;
                            for k in 0..3 {
                                c.sum[k] += linear_units(s.rgb[k]);
                            }
                            c.score += s.score;
                        }
                    }
                }
                out.observed.push(observed);
                let mut these: Vec<Cell> = cells.values().copied().collect();
                keep_cells(&mut these);
                out.cells.extend(these);
                out.first.push(out.cells.len() as u32);
            }
        }
        out
    }

    /// The cells of the seam pixel at index `p` of the rectangle.
    pub fn cells_at(&self, p: usize) -> &[Cell] {
        &self.cells[self.first[p] as usize..self.first[p + 1] as usize]
    }

    /// The inputs of `rect` from chunks that cover parts of it; a seam pixel in no chunk has no
    /// observed pixel.
    pub fn assemble<'a>(rect: SeamRect, chunks: impl IntoIterator<Item = &'a SeamInputs>) -> Self {
        let mut at: Vec<Option<(&SeamInputs, usize)>> = vec![None; rect.len()];
        for c in chunks {
            let m = rect.meet(&c.rect);
            for y in m.y0..m.y0 + m.h {
                for x in m.x0..m.x0 + m.w {
                    at[rect.at(x, y)] = Some((c, c.rect.at(x, y)));
                }
            }
        }
        let mut out =
            SeamInputs { rect, observed: Vec::with_capacity(rect.len()), first: vec![0], cells: Vec::new() };
        for a in at {
            match a {
                Some((c, p)) => {
                    out.observed.push(c.observed[p]);
                    out.cells.extend_from_slice(c.cells_at(p));
                }
                None => out.observed.push(0),
            }
            out.first.push(out.cells.len() as u32);
        }
        out
    }
}

/// The labels of a rectangle of the seam lattice: an image id per seam pixel, [`NO_SOURCE`] where
/// the seam pixel has no observed output pixel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Labels {
    pub rect: SeamRect,
    pub label: Vec<u32>,
}

impl Labels {
    pub fn get(&self, x: u32, y: u32) -> Option<u32> {
        self.rect.contains(x, y).then(|| self.label[self.rect.at(x, y)]).filter(|&l| l != NO_SOURCE)
    }

    /// The labels of `rect` from parts that cover it (the later part wins where two overlap).
    pub fn assemble<'a>(rect: SeamRect, parts: impl IntoIterator<Item = &'a Labels>) -> Self {
        let mut out = Labels { rect, label: vec![NO_SOURCE; rect.len()] };
        for part in parts {
            let m = rect.meet(&part.rect);
            for y in m.y0..m.y0 + m.h {
                for x in m.x0..m.x0 + m.w {
                    out.label[rect.at(x, y)] = part.label[part.rect.at(x, y)];
                }
            }
        }
        out
    }
}

/// An allowed image at a seam pixel, prepared for the sum: its feature (none where it has no
/// valid sample on some observed output pixel) and its `D`.
#[derive(Clone, Copy, Debug)]
struct Allowed {
    image: u32,
    feature: Option<[i32; 3]>,
    data: i64,
}

/// The seam pixels of a rectangle prepared for the sum: per seam pixel its start label and its
/// allowed images ([`Allowed`], by rising image id).
#[derive(Clone, Debug)]
pub struct Prepared {
    rect: SeamRect,
    start: Vec<u32>,
    first: Vec<u32>,
    allowed: Vec<Allowed>,
    level: u32,
}

/// The mean score of a cell.
fn mean_score(c: &Cell) -> f64 {
    if c.valid == 0 { f64::INFINITY } else { c.score / f64::from(c.valid) }
}

/// At most [`SEAM_CELLS`] cells of a seam pixel, by rising image id: the start label's (the best
/// mean score) and those with the most valid samples, ties to the better mean score, then to the
/// lower id.
fn keep_cells(cells: &mut Vec<Cell>) {
    if cells.len() <= SEAM_CELLS {
        return;
    }
    let start = start_of(cells);
    cells.sort_by(|a, b| {
        (b.image == start)
            .cmp(&(a.image == start))
            .then(b.valid.cmp(&a.valid))
            .then(mean_score(a).total_cmp(&mean_score(b)))
            .then(a.image.cmp(&b.image))
    });
    cells.truncate(SEAM_CELLS);
    cells.sort_by_key(|c| c.image);
}

/// The start label of a seam pixel: the allowed image with the best mean score, ties to the
/// lower image id (the default seams on the lattice).
fn start_of(cells: &[Cell]) -> u32 {
    let mut best: Option<(f64, u32)> = None;
    for c in cells {
        let m = mean_score(c);
        // Cells come by rising id, so a tie keeps the earlier (lower) id.
        if best.is_none_or(|(b, _)| m.total_cmp(&b).is_lt()) {
            best = Some((m, c.image));
        }
    }
    best.map_or(NO_SOURCE, |(_, i)| i)
}

/// Per image, the summed-area table of its valid samples' colour sums and counts over the
/// inputs' rectangle (within the box of the seam pixels where it is allowed).
struct Area {
    /// The rectangle of the table and the table of (sum r, sum g, sum b, count) with a zero row
    /// and column first.
    bx: SeamRect,
    table: Vec<[u64; 4]>,
}

impl Area {
    /// The sums of one image's cells over `bx` (within the inputs).
    fn of(inputs: &SeamInputs, image: u32, bx: SeamRect) -> Self {
        let bx = bx.meet(&inputs.rect);
        let tw = bx.w as usize + 1;
        let mut table = vec![[0u64; 4]; tw * (bx.h as usize + 1)];
        for y in 0..bx.h as usize {
            let mut row = [0u64; 4];
            for x in 0..bx.w as usize {
                let p = inputs.rect.at(bx.x0 + x as u32, bx.y0 + y as u32);
                if let Some(c) = inputs.cells_at(p).iter().find(|c| c.image == image) {
                    row[0] += c.sum[0];
                    row[1] += c.sum[1];
                    row[2] += c.sum[2];
                    row[3] += u64::from(c.valid);
                }
                let above = table[y * tw + x + 1];
                table[(y + 1) * tw + x + 1] = std::array::from_fn(|k| above[k] + row[k]);
            }
        }
        Self { bx, table }
    }

    /// The sums over a rectangle.
    fn sum(&self, rect: &SeamRect) -> [u64; 4] {
        let (bx, t) = (&self.bx, &self.table);
        let m = bx.meet(rect);
        if m.is_empty() {
            return [0; 4];
        }
        let tw = bx.w as usize + 1;
        let (x0, y0) = ((m.x0 - bx.x0) as usize, (m.y0 - bx.y0) as usize);
        let (x1, y1) = (x0 + m.w as usize, y0 + m.h as usize);
        std::array::from_fn(|k| {
            t[y1 * tw + x1][k] + t[y0 * tw + x0][k] - t[y0 * tw + x1][k] - t[y1 * tw + x0][k]
        })
    }
}

/// The feature of a channel: `log2(c + c0) − log2(m + c0)` in whole units.
fn feature_value(c: f64, m: f64) -> i32 {
    let v = ((c + C0).log2() - (m + C0).log2()) * UNIT as f64;
    v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

impl Prepared {
    /// The seam pixels of `region` prepared from `inputs`, which must hold `region` grown by
    /// [`mean_radius`] within the lattice of `lattice` seam pixels per side (so that each mean
    /// `m` is that of the whole raster).
    pub fn new(settings: &SeamSettings, inputs: &SeamInputs, region: SeamRect, lattice: (u32, u32)) -> Self {
        let rad = mean_radius(settings.level);
        let stay = settings.stay.max(0.0) * K_PER_LOSS * f64::from(1u32 << (2 * settings.level.min(15)));
        let mut out = Prepared {
            rect: region,
            start: Vec::with_capacity(region.len()),
            first: vec![0],
            allowed: Vec::new(),
            level: settings.level,
        };
        // The cells that have a feature: (image, index in `allowed`, x, y).
        let mut wanted: Vec<(u32, u32, u32, u32)> = Vec::new();
        for y in region.y0..region.y0 + region.h {
            for x in region.x0..region.x0 + region.w {
                let cells: &[Cell] =
                    if inputs.rect.contains(x, y) { inputs.cells_at(inputs.rect.at(x, y)) } else { &[] };
                let observed =
                    if inputs.rect.contains(x, y) { inputs.observed[inputs.rect.at(x, y)] } else { 0 };
                let start = if observed == 0 { NO_SOURCE } else { start_of(cells) };
                out.start.push(start);
                if start == NO_SOURCE {
                    out.first.push(out.allowed.len() as u32);
                    continue;
                }
                let start_score = cells.iter().find(|c| c.image == start).map_or(0.0, mean_score);
                for c in cells {
                    if c.valid == observed && c.valid > 0 {
                        wanted.push((c.image, out.allowed.len() as u32, x, y));
                    }
                    let loss = (mean_score(c) - start_score) / crate::CONTENT_SCORE_HEIGHT_ERROR;
                    let loss = if loss.is_nan() { LOSS_MAX } else { loss.clamp(0.0, LOSS_MAX) };
                    let data = (stay * loss * UNIT as f64).round() as i64;
                    out.allowed.push(Allowed { image: c.image, feature: None, data });
                }
                out.first.push(out.allowed.len() as u32);
            }
        }
        // The means `m`, one image at a time: a task holds one image's table, over the squares
        // of its cells, not one per image of its window.
        wanted.sort_unstable();
        for group in wanted.chunk_by(|a, b| a.0 == b.0) {
            let image = group[0].0;
            let square = |x: u32, y: u32| SeamRect { x0: x, y0: y, w: 1, h: 1 }.grown(rad, lattice);
            let (x0, y0, x1, y1) = group.iter().fold((u32::MAX, u32::MAX, 0, 0), |b, &(_, _, x, y)| {
                let q = square(x, y);
                (b.0.min(q.x0), b.1.min(q.y0), b.2.max(q.x0 + q.w), b.3.max(q.y0 + q.h))
            });
            let area = Area::of(inputs, image, SeamRect { x0, y0, w: x1 - x0, h: y1 - y0 });
            for &(_, i, x, y) in group {
                let Some(c) = inputs.cells_at(inputs.rect.at(x, y)).iter().find(|c| c.image == image) else {
                    continue;
                };
                let s = area.sum(&square(x, y));
                let n = s[3].max(1) as f64 * WHITE;
                let v = f64::from(c.valid) * WHITE;
                out.allowed[i as usize].feature =
                    Some(std::array::from_fn(|k| feature_value(c.sum[k] as f64 / v, s[k] as f64 / n)));
            }
        }
        out
    }

    fn allowed_at(&self, p: usize) -> &[Allowed] {
        &self.allowed[self.first[p] as usize..self.first[p + 1] as usize]
    }

    /// The index of a seam pixel of the region.
    fn index(&self, x: u32, y: u32) -> Option<usize> {
        self.rect.contains(x, y).then(|| self.rect.at(x, y))
    }

    /// The start labels of the region.
    pub fn start_labels(&self) -> Labels {
        Labels { rect: self.rect, label: self.start.clone() }
    }

    /// `D_P(l)`; `None` where `l` is not allowed at P.
    fn data(&self, p: usize, l: u32) -> Option<i64> {
        self.allowed_at(p).iter().find(|a| a.image == l).map(|a| a.data)
    }

    fn feature(&self, p: usize, l: u32) -> Option<[i32; 3]> {
        self.allowed_at(p).iter().find(|a| a.image == l).and_then(|a| a.feature)
    }

    /// `d_X(a, b)` in whole units, and whether both had a feature.
    fn difference(&self, p: usize, a: u32, b: u32) -> (i64, bool) {
        match (self.feature(p, a), self.feature(p, b)) {
            (Some(fa), Some(fb)) => {
                let d: i64 = (0..3).map(|k| (i64::from(fa[k]) - i64::from(fb[k])).abs()).sum();
                (d.min(units(D_MAX)), true)
            }
            _ => (units(D_MISSING), false),
        }
    }

    /// `V_PQ(a, b)`.
    fn pair(&self, p: usize, q: usize, a: u32, b: u32) -> i64 {
        if a == b {
            return 0;
        }
        let unit = 1i64 << self.level.min(16);
        unit * (units(C_LEN) + self.difference(p, a, b).0 + self.difference(q, a, b).0)
    }
}

/// A number of stops in whole units.
fn units(stops: f64) -> i64 {
    (stops * UNIT as f64).round() as i64
}

/// The offsets `(o_x, o_y)` of pass `pass` (0 to 4 · [`SEAM_SWEEPS`] − 1) for blocks of `block`.
pub fn pass_offset(pass: u32, block: u32) -> (u32, u32) {
    let h = block / 2;
    match pass % 4 {
        0 => (0, 0),
        1 => (h, h),
        2 => (h, 0),
        _ => (0, h),
    }
}

/// The squares of a pass on a lattice of `size` seam pixels per side, in row order: each with its
/// index `(kx, ky)` (module document, "Bounded moves").
pub fn squares(size: (u32, u32), pass: u32, block: u32) -> Vec<((i64, i64), SeamRect)> {
    let (ox, oy) = pass_offset(pass, block);
    let range = |n: u32, o: u32| {
        let b = i64::from(block);
        let first = (-i64::from(o)).div_euclid(b);
        let last = (i64::from(n) - 1 - i64::from(o)).div_euclid(b);
        (first..=last).map(move |k| {
            let lo = (k * b + i64::from(o)).max(0);
            let hi = ((k + 1) * b + i64::from(o)).min(i64::from(n));
            (k, lo as u32, (hi - lo) as u32)
        })
    };
    if size.0 == 0 || size.1 == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (ky, y0, h) in range(size.1, oy) {
        for (kx, x0, w) in range(size.0, ox) {
            out.push(((kx, ky), SeamRect { x0, y0, w, h }));
        }
    }
    out
}

/// The labels a square's solve reads: the square and the column and row after it (the next
/// lines), within the lattice.
pub fn square_labels_rect(square: &SeamRect, size: (u32, u32)) -> SeamRect {
    let x1 = (square.x0 + square.w + 1).min(size.0);
    let y1 = (square.y0 + square.h + 1).min(size.1);
    SeamRect { x0: square.x0, y0: square.y0, w: x1 - square.x0, h: y1 - square.y0 }
}

/// The inputs a square's solve reads: its labels' rectangle grown by the mean's radius and one.
pub fn square_window(square: &SeamRect, size: (u32, u32), level: u32) -> SeamRect {
    square_labels_rect(square, size).grown(mean_radius(level) + 1, size)
}

/// The sums of the seam step over the seam pixels of a square (each pair of neighbours counted at
/// its first pixel, left or upper): the sum E, the seam length in pairs of neighbours with
/// different labels, the pairs with a comparison of features at one or both sides with the sum
/// of their mean differences, and the share of changed seam pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeamSums {
    pub energy: i64,
    pub seam_pairs: u64,
    pub compared_pairs: u64,
    /// The sum over the compared pairs of the mean of their comparisons, whole units.
    pub difference: i64,
    pub problem_pixels: u64,
}

impl SeamSums {
    pub fn add(&mut self, o: &SeamSums) {
        self.energy += o.energy;
        self.seam_pairs += o.seam_pairs;
        self.compared_pairs += o.compared_pairs;
        self.difference += o.difference;
        self.problem_pixels += o.problem_pixels;
    }
}

/// [`SeamSums`] of the labels of `square` (`labels` holds [`square_labels_rect`], `prepared` the
/// same rectangle).
pub fn square_sums(prepared: &Prepared, labels: &Labels, square: &SeamRect) -> SeamSums {
    let mut out = SeamSums::default();
    for y in square.y0..square.y0 + square.h {
        for x in square.x0..square.x0 + square.w {
            let Some(l) = labels.get(x, y) else { continue };
            let Some(p) = prepared.index(x, y) else { continue };
            out.problem_pixels += 1;
            out.energy += prepared.data(p, l).unwrap_or(0);
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                let (Some(m), Some(q)) = (labels.get(nx, ny), prepared.index(nx, ny)) else { continue };
                if m == l {
                    continue;
                }
                out.energy += prepared.pair(p, q, l, m);
                out.seam_pairs += 1;
                let (dp, cp) = prepared.difference(p, l, m);
                let (dq, cq) = prepared.difference(q, l, m);
                let n = i64::from(cp) + i64::from(cq);
                if n > 0 {
                    out.compared_pairs += 1;
                    out.difference += (if cp { dp } else { 0 } + if cq { dq } else { 0 }) / n;
                }
            }
        }
    }
    out
}

/// What a square's solve did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolveStats {
    /// Cuts solved (offered images over rounds).
    pub cuts: u64,
    /// Free seam pixels whose label changed.
    pub changed: u64,
    /// Free seam pixels of the block.
    pub free: u64,
}

/// The solve of one square of a pass (module document, "Bounded moves"): `labels` holds the
/// labels of [`square_labels_rect`] from the pass before, `prepared` was made on that rectangle.
/// Gives the square's labels after the pass.
pub fn solve_square(
    prepared: &Prepared,
    labels: &Labels,
    square: &SeamRect,
    pass: u32,
    block: u32,
) -> (Labels, SolveStats) {
    let (ox, oy) = pass_offset(pass, block);
    let frozen = |v: u32, o: u32| v % block == o % block;
    let mut cur = Labels::assemble(labels.rect, [labels]);
    let mut stats = SolveStats::default();
    // The free seam pixels of the block: in the square, off the lines, with an observed pixel.
    let free: Vec<bool> = (0..square.len())
        .map(|i| {
            let (x, y) = (square.x0 + i as u32 % square.w, square.y0 + i as u32 / square.w);
            !frozen(x, ox) && !frozen(y, oy) && cur.get(x, y).is_some()
        })
        .collect();
    stats.free = free.iter().filter(|f| **f).count() as u64;
    if stats.free > 0 {
        for _ in 0..SEAM_ROUNDS {
            // The offered images: those that label a pixel of the square or of the next lines.
            let mut offered: Vec<u32> = cur.label.iter().copied().filter(|&l| l != NO_SOURCE).collect();
            offered.sort_unstable();
            offered.dedup();
            let mut changed = 0;
            for &alpha in &offered {
                stats.cuts += 1;
                changed += expand(prepared, &mut cur, square, &free, alpha);
            }
            if changed == 0 {
                break;
            }
        }
    }
    let out = Labels::assemble(*square, [&cur]);
    // The changed count: pixels that differ from the labels read.
    stats.changed = out
        .label
        .iter()
        .enumerate()
        .filter(|(i, l)| {
            let (x, y) = (square.x0 + *i as u32 % square.w, square.y0 + *i as u32 / square.w);
            labels.get(x, y) != Some(**l).filter(|&l| l != NO_SOURCE)
        })
        .count() as u64;
    (out, stats)
}

/// One expansion move with the offered image `alpha` over the free pixels of a square; gives the
/// pixels that took it.
fn expand(prepared: &Prepared, cur: &mut Labels, square: &SeamRect, free: &[bool], alpha: u32) -> u64 {
    let (w, h) = (square.w as usize, square.h as usize);
    let mut g = FlowGrid::new(w, h);
    // e0, e1: the cost of keeping and of taking alpha, per node, beside the edges.
    let mut e0 = vec![0i64; w * h];
    let mut e1 = vec![0i64; w * h];
    let mut forced = vec![false; w * h];
    let mut any = false;
    for i in 0..w * h {
        if !free[i] {
            continue;
        }
        let (x, y) = (square.x0 + (i % w) as u32, square.y0 + (i / w) as u32);
        let (Some(p), Some(f)) = (prepared.index(x, y), cur.get(x, y)) else { continue };
        e0[i] += prepared.data(p, f).unwrap_or(0);
        match prepared.data(p, alpha) {
            Some(d) if f != alpha => {
                e1[i] += d;
                any = true;
            }
            Some(d) => e1[i] += d,
            None => forced[i] = true,
        }
        // The pairs of neighbours, each once: with the free pixel to the right or below as an
        // edge of the graph; with a fixed neighbour (frozen, or outside the square) as a cost of
        // this node.
        for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
            if nx < 0 || ny < 0 {
                continue;
            }
            let (nx, ny) = (nx as u32, ny as u32);
            let (Some(q), Some(g_label)) = (prepared.index(nx, ny), cur.get(nx, ny)) else { continue };
            let j = square.contains(nx, ny).then(|| square.at(nx, ny)).filter(|&j| free[j]);
            match j {
                None => {
                    e0[i] += prepared.pair(p, q, f, g_label);
                    e1[i] += prepared.pair(p, q, alpha, g_label);
                }
                Some(j) if dx == 1 || dy == 1 => {
                    // E(x_i, x_j): A = V(f_i, f_j), B = V(f_i, α), C = V(α, f_j), D = 0.
                    let a = prepared.pair(p, q, f, g_label);
                    let b = prepared.pair(p, q, f, alpha);
                    let c = prepared.pair(p, q, alpha, g_label);
                    // A + (C − A) x_i + (0 − C) x_j + (B + C − A) (1 − x_i) x_j.
                    e0[i] += a;
                    e1[i] += c;
                    e1[j] -= c;
                    let wgt = (b + c - a).max(0);
                    g.add_edge(i, if dx == 1 { RIGHT } else { DOWN }, wgt, 0);
                }
                Some(_) => {}
            }
        }
    }
    if !any {
        return 0;
    }
    for i in 0..w * h {
        if !free[i] {
            continue;
        }
        if forced[i] {
            g.add_terminals(i, INFINITE, 0);
        } else if e1[i] >= e0[i] {
            g.add_terminals(i, e1[i] - e0[i], 0);
        } else {
            g.add_terminals(i, 0, e0[i] - e1[i]);
        }
    }
    let (_, take) = g.solve();
    let mut changed = 0;
    for i in 0..w * h {
        if free[i] && take[i] && !forced[i] {
            let (x, y) = (square.x0 + (i % w) as u32, square.y0 + (i / w) as u32);
            let k = cur.rect.at(x, y);
            if cur.label[k] != alpha {
                cur.label[k] = alpha;
                changed += 1;
            }
        }
    }
    changed
}

/// The whole seam step on a lattice of `size` seam pixels per side, square by square, pass by
/// pass, with the inputs of a rectangle from `inputs` (a test or a small run that holds them):
/// the start labels, the final labels, and the sums of the start labels and after each pass.
pub fn solve_lattice(
    settings: &SeamSettings,
    size: (u32, u32),
    block: u32,
    inputs: impl Fn(SeamRect) -> SeamInputs + Sync,
) -> (Labels, Labels, Vec<SeamSums>) {
    use rayon::prelude::*;
    let all = SeamRect { x0: 0, y0: 0, w: size.0, h: size.1 };
    let prepare = |r: &SeamRect| {
        let window = r.grown(mean_radius(settings.level) + 1, size);
        Prepared::new(settings, &inputs(window), *r, size)
    };
    let start: Vec<Labels> = squares(size, 0, block)
        .par_iter()
        .map(|(_, sq)| Labels::assemble(*sq, [&prepare(&square_labels_rect(sq, size)).start_labels()]))
        .collect();
    let start = Labels::assemble(all, &start);
    let sums = |labels: &Labels| {
        let parts: Vec<SeamSums> = squares(size, 0, block)
            .par_iter()
            .map(|(_, sq)| {
                let r = square_labels_rect(sq, size);
                square_sums(&prepare(&r), &Labels::assemble(r, [labels]), sq)
            })
            .collect();
        parts.iter().fold(SeamSums::default(), |mut a, s| {
            a.add(s);
            a
        })
    };
    let mut out = vec![sums(&start)];
    let mut labels = start.clone();
    // Per pass, each square's labels read and its result: from the second sweep on, a square that
    // reads what it read one sweep before copies that result (the early stop, per block).
    let mut seen: Vec<Vec<(Labels, Labels)>> = Vec::new();
    for pass in 0..4 * SEAM_SWEEPS {
        let earlier = (pass >= 4).then(|| &seen[pass as usize - 4]);
        let parts: Vec<(Labels, Labels)> = squares(size, pass, block)
            .par_iter()
            .enumerate()
            .map(|(i, (_, sq))| {
                let r = square_labels_rect(sq, size);
                let read = Labels::assemble(r, [&labels]);
                if let Some((was, result)) = earlier.and_then(|e| e.get(i))
                    && *was == read
                {
                    return (read, result.clone());
                }
                let result = solve_square(&prepare(&r), &read, sq, pass, block).0;
                (read, result)
            })
            .collect();
        labels = Labels::assemble(all, parts.iter().map(|(_, l)| l));
        seen.push(parts);
        out.push(sums(&labels));
    }
    (start, labels, out)
}

/// The source of each output pixel of a stack after the seams: the image of its seam pixel where
/// that image has a valid sample on it, else its first source (the default seams); and its second
/// source for the blend: the image across the nearest seam ([`crate::seams::targets`]) where it
/// has a valid sample on the pixel, else the first other valid source in score order. The seams of
/// the targets are those of the label field (the label of a pixel is that of its seam pixel), so
/// a tile's targets do not depend on its neighbours' stacks: `labels` holds the seam pixels of
/// the stack and [`label_margin`] around it. The stack covers the raster's pixels `rect`. Gives,
/// per pixel, the indices into its sources (`None` for an empty pixel).
pub fn choose(
    stack: &Stack,
    grid: &Grid,
    rect: &Rect,
    level: u32,
    labels: &Labels,
) -> Vec<Option<(usize, Option<usize>)>> {
    let field = |x: u32, y: u32| labels.get(x >> level, y >> level);
    let w = rect.w;
    let targets = crate::seams::targets(
        grid,
        std::slice::from_ref(rect),
        |_, p| field(rect.x0 + p as u32 % w, rect.y0 + p as u32 / w),
        field,
    );
    let targets = targets.first().map_or(&[][..], Vec::as_slice);
    let mut out = Vec::with_capacity(stack.w as usize * stack.h as usize);
    for y in 0..stack.h {
        for x in 0..stack.w {
            let p = (y * stack.w + x) as usize;
            let sources = stack.of(p);
            if sources.is_empty() {
                out.push(None);
                continue;
            }
            let label = field(rect.x0 + x, rect.y0 + y);
            let chosen = label.and_then(|l| sources.iter().position(|s| s.image == l)).unwrap_or(0);
            let across = targets
                .get(p)
                .copied()
                .flatten()
                .and_then(|t| sources.iter().position(|s| s.image == t))
                .filter(|&k| k != chosen);
            let second = across.or_else(|| (0..sources.len()).find(|&k| k != chosen));
            out.push(Some((chosen, second)));
        }
    }
    out
}

/// The seam pixels around a stack's whose labels [`choose`] reads at seam level `level`: the
/// lattice points of the targets' window ([`crate::seams::ring_margin`]) and one more.
pub fn label_margin(level: u32) -> u32 {
    crate::seams::ring_margin().div_ceil(1 << level) + 1
}

/// The most valid sources a pixel's walk keeps for the seam step, best by score first (ours: the
/// colour task's walk, its memory and the windows' sampling follow it). Measured (pxc-r197, before
/// pxc-0z1r): on the truth case 4 gives the pixel error of 8 at `1/4` and `1/8` (0.0039, 0.0038
/// against 0.0039, 0.0037 with the blend) and at most 0.0002 more on the moved part at `full` and
/// `1/2`; with 8 the colour tasks of gopro-415's region took twice the time of the default seams'
/// and declared 8.07 GB each.
pub const SEAM_SOURCES: u8 = 4;

/// The most allowed images of a seam pixel (ours): the union of its output pixels' sources is
/// bounded by it ([`SeamInputs::of_stack`] keeps the start image and those with the most valid
/// samples), so the memory of a pass follows its window, whatever the images.
pub const SEAM_CELLS: usize = 2 * SEAM_SOURCES as usize;

/// A level-0 tile with every valid source of each pixel (an intermediate artifact of the seam
/// step): its place, the states and reasons of its pixels (those of the default seams), and the
/// [`Stack`].
#[derive(Clone, Debug, PartialEq)]
pub struct StackTile {
    pub tx: u32,
    pub ty: u32,
    pub state: Vec<u8>,
    pub reason: Vec<u8>,
    pub stack: Stack,
}

/// A little-endian reader of the codecs below.
struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("the bytes end early")?;
        let out = &self.b[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "short")?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "short")?))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "short")?))
    }

    fn end(&self) -> Result<(), String> {
        if self.at == self.b.len() { Ok(()) } else { Err("bytes past the end".into()) }
    }
}

impl StackTile {
    /// The tile's bytes, little-endian: tx, ty, width, height (u32 each), a flag (1: with scores),
    /// per pixel its state, reason and source count (u8 each), then per source its image (u32),
    /// with the flag its score (f64), and its colour (3 bytes).
    pub fn encode(&self, scores: bool) -> Vec<u8> {
        let n = self.state.len();
        let mut out = Vec::with_capacity(17 + 3 * n + self.stack.sources.len() * 15);
        for v in [self.tx, self.ty, self.stack.w, self.stack.h] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.push(u8::from(scores));
        for p in 0..n {
            out.extend_from_slice(&[self.state[p], self.reason[p], self.stack.of(p).len() as u8]);
        }
        for s in &self.stack.sources {
            out.extend_from_slice(&s.image.to_le_bytes());
            if scores {
                out.extend_from_slice(&s.score.to_le_bytes());
            }
            out.extend_from_slice(&s.rgb);
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { b: bytes, at: 0 };
        let (tx, ty, w, h) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        let scores = r.take(1)?[0] == 1;
        let n = (w as usize).checked_mul(h as usize).ok_or("too many pixels")?;
        let px = r.take(n.checked_mul(3).ok_or("too many pixels")?)?;
        let mut out = StackTile {
            tx,
            ty,
            state: Vec::with_capacity(n),
            reason: Vec::with_capacity(n),
            stack: Stack { w, h, first: vec![0], sources: Vec::new() },
        };
        let mut total = 0u32;
        for &[state, reason, count] in px.as_chunks::<3>().0 {
            out.state.push(state);
            out.reason.push(reason);
            total += u32::from(count);
            out.stack.first.push(total);
        }
        for _ in 0..total {
            let image = r.u32()?;
            let score = if scores { r.f64()? } else { 0.0 };
            let rgb: [u8; 3] = r.take(3)?.try_into().map_err(|_| "short")?;
            out.stack.sources.push(Source { image, score, rgb });
        }
        r.end()?;
        Ok(out)
    }
}

impl SeamInputs {
    /// The bytes of the inputs, little-endian: the rectangle (4 × u32), per seam pixel its observed
    /// pixels and cell count (u32 each), then per cell its image, valid count (u32 each), sums
    /// (3 × u64) and score sum (f64).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + 8 * self.observed.len() + 44 * self.cells.len());
        for v in [self.rect.x0, self.rect.y0, self.rect.w, self.rect.h] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for p in 0..self.observed.len() {
            out.extend_from_slice(&self.observed[p].to_le_bytes());
            out.extend_from_slice(&(self.first[p + 1] - self.first[p]).to_le_bytes());
        }
        for c in &self.cells {
            out.extend_from_slice(&c.image.to_le_bytes());
            out.extend_from_slice(&c.valid.to_le_bytes());
            for v in c.sum {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&c.score.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { b: bytes, at: 0 };
        let rect = SeamRect { x0: r.u32()?, y0: r.u32()?, w: r.u32()?, h: r.u32()? };
        let n = rect.len();
        let mut out = SeamInputs { rect, observed: Vec::with_capacity(n), first: vec![0], cells: Vec::new() };
        let mut total = 0u32;
        for _ in 0..n {
            out.observed.push(r.u32()?);
            total = total.checked_add(r.u32()?).ok_or("too many cells")?;
            out.first.push(total);
        }
        for _ in 0..total {
            let image = r.u32()?;
            let valid = r.u32()?;
            let sum = [r.u64()?, r.u64()?, r.u64()?];
            let score = r.f64()?;
            out.cells.push(Cell { image, valid, sum, score });
        }
        r.end()?;
        Ok(out)
    }
}

impl Labels {
    /// The bytes of the labels, little-endian: the rectangle (4 × u32) and a u32 per seam pixel.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + 4 * self.label.len());
        for v in [self.rect.x0, self.rect.y0, self.rect.w, self.rect.h] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for l in &self.label {
            out.extend_from_slice(&l.to_le_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { b: bytes, at: 0 };
        let rect = SeamRect { x0: r.u32()?, y0: r.u32()?, w: r.u32()?, h: r.u32()? };
        let label = (0..rect.len()).map(|_| r.u32()).collect::<Result<_, _>>()?;
        r.end()?;
        Ok(Labels { rect, label })
    }
}

/// The stack of a rectangle with photos given by a function (a test, a truth case or a small run
/// that holds all photos): the geometry pass of [`crate::colour::Sources::Seams`], every request
/// coloured from its photo. `None` when a photo is missing or of the wrong size.
pub fn stack_rect<'i>(
    scene: &crate::surface::Scene<'_>,
    grid: &crate::grid::Grid,
    rect: crate::grid::Rect,
    mut photo: impl FnMut(usize) -> Option<crate::colour::Image<'i>>,
) -> Option<(crate::grid::Pixels, Stack)> {
    use parallaxcraft_camera::CameraModel as _;
    let g = crate::colour::tile_geometry(scene, grid, rect, crate::colour::Sources::Seams, None);
    let (px, mut stack, requests) = g.into_stack();
    let mut streams: BTreeMap<u32, std::vec::IntoIter<[u8; 3]>> = BTreeMap::new();
    for (c, r) in requests {
        let image = photo(c)?;
        let colours = r.colours(scene.cameras[c].model.size(), &image, (0, 0))?;
        streams.insert(u32::try_from(scene.cameras[c].image).ok()?, colours.into_iter());
    }
    for s in &mut stack.sources {
        s.rgb = streams.get_mut(&s.image)?.next()?;
    }
    Some((px, stack))
}

#[cfg(test)]
mod tests;
