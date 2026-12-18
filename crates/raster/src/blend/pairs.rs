//! An image's colour past its validity (pxc-3a6d): the colour of a source of the pixel there, at
//! the gain of the image over that source, low-passed over the pixels where both are sources.
//!
//! The pyramid of an image works on its difference to the mosaic (module document of
//! [`super`]), known only where the image is one of a pixel's two sources: on its own region it
//! is none, and past the end of its validity (a photo's frame edge, a junction) it is not known.
//! Taken as none there, an image whose validity ends at a seam carries none of the step across it
//! in its coarse bands, and the step stays where the seams meet frame edges (85 % of
//! `gopro-415`'s seam pixel pairs lack the image across on one side or both). But the gain between
//! two photos is smooth where they differ by exposure, and it is known wherever both are sources
//! of a pixel: beside a frame-edge seam the image across is the second source on the photo's side.
//!
//! So per window the pixels with two sources give each pair of images `(i, j)` (lower id first)
//! their luminances in linear light (Rec. 709 weights), summed with their count on a lattice of
//! cells of [`cell_side`] pixels (global: cell `k` holds the pixels `k · side …`) and smoothed by
//! the binomial kernel `[1 4 6 4 1]` over the cells; the estimate at a pixel is the bilinear
//! interpolation of the smoothed sums between the four cell centres about it (a normalised
//! convolution), and the gain of one image over the other is the ratio of its sum to the other's,
//! each with a small luminance per pixel ([`EPS_FX`]) so the gain of dark colours tends to 1. Where
//! the count holds less than `1 / MIN_SHARE_DEN` of the interpolated footprint, a few stray pixels
//! would decide it, and there is none. One gain for the three channels: an exposure scales them
//! alike, and where a few pixels of the pair differ in content (parallax: an object one photo sees
//! where the other sees the ground) a gain per channel carried their colour into the image's
//! colours past its validity, and the blend gave saturated dots there (pxc-n7n8: on a region of
//! `gopro-415` 29 % fewer pixels far in colour from both their sources, the seam excess the same).
//!
//! An image `i` that is not a source of an observed pixel `p` with two sources takes there the
//! colour of the selected image at the gain of `i` over it, else that of the second source at its
//! gain, else none: photos that agree (a gain of 1) give the selected colours, the mosaic, with no
//! texture of their own past their validity, and a photo that differs by exposure carries the
//! exposure past its frame edge. A gain, not a difference: exposure scales linear light, and a
//! difference would carry the texture times the exposure step.
//!
//! The sums are of whole numbers (fixed point, [`FX_BITS`]), exact in any order, and a cell's sums
//! come from its own pixels only: an estimate is a fixed function of the pixels less than
//! [`fill_reach`] away, whatever window holds them. A pair keeps its smoothed cells per row of cells
//! over the span of the cells its pixels reach (a pair's pixels lie along its seam: a box would
//! hold the window many times over).

use std::collections::BTreeMap;
use std::sync::LazyLock;

use rayon::prelude::*;

use super::Second;
use crate::grid::{NO_SOURCE, Pixels, Rect, State, srgb_to_linear};

/// The level of the pair lattice: cells of `2^min(levels, PAIR_LEVEL)` pixels, so an estimate
/// reaches less than `7/2` cells past the pair's pixels (ours, pxc-3a6d: on `gopro-415`'s replayed
/// layers the seam excess was 0.897 grey levels with cells of 8 pixels, 0.923 with 4 and 0.934 with
/// 16 at a [`MIN_SHARE_DEN`] of 64, 0.840 with 8 and 0.861 with 4 at 256; with the colours past
/// validity counted in level 0's shares 0.987 with 8, 1.07 with 16 and 1.17 with 32).
const PAIR_LEVEL: u32 = 3;

/// The share of the interpolated footprint that the pair's pixels must hold for an estimate: one in
/// this many: with cells of 8 pixels one or two pixels of the pair near the pixel (ours, pxc-3a6d: on
/// `gopro-415`'s replayed layers with cells of 8 pixels the seam excess was 0.897 grey levels at
/// 1/64, 0.840 at 1/256, 0.811 at 1/1024, 0.804 at 1/4096 and 0.801 with any count, whose 90th
/// percentile of the seam steps was the highest of the three).
const MIN_SHARE_DEN: i64 = 1024;

/// The fractional bits of linear light in the sums.
const FX_BITS: u32 = 20;

/// The luminance (linear light) added per pixel to both sums of a gain: 2^-10, about 3 levels of
/// 8-bit sRGB, so the gain of dark colours tends to 1 rather than to the ratio of their noise.
const EPS_FX: i64 = 1 << (FX_BITS - 10);

/// The Rec. 709 luminance weights of linear red, green and blue, in parts of [`LUM_DEN`].
const LUM_WEIGHTS: [i64; 3] = [2126, 7152, 722];

/// The sum of [`LUM_WEIGHTS`]: the sums hold luminance times this, exact in any order.
const LUM_DEN: i64 = 10_000;

/// The smoothing of the cells, per axis.
const SMOOTH: [i64; 5] = [1, 4, 6, 4, 1];

/// The sum of [`SMOOTH`]², the most weight of the smoothed count per pixel of a cell.
const SMOOTH_SUM: i64 = 256;

/// A cell's count and its sums of the luminance of the pair's lower id, then of its higher id
/// (linear light in fixed point times [`LUM_DEN`]).
type Sums = [i64; 3];

/// A pair of images, lower id first.
type Key = (u32, u32);

/// A raw cell of a pair: its row, its column and its sums.
type RawCell = (i64, i64, Sums);

/// A cell of a row of cells: its pair, its column and its sums.
type StripCell = (Key, i64, Sums);

/// Linear light in fixed point.
fn lin_fx(v: u8) -> i64 {
    static TABLE: LazyLock<[i64; 256]> = LazyLock::new(|| {
        std::array::from_fn(|v| (srgb_to_linear(v as u8) * f64::from(1u32 << FX_BITS)).round() as i64)
    });
    TABLE[v as usize]
}

/// The luminance of the colour of pixel `p` of `rgb`, linear light in fixed point times
/// [`LUM_DEN`].
fn lum_fx(rgb: &[u8], p: usize) -> i64 {
    (0..3).map(|c| LUM_WEIGHTS[c] * lin_fx(rgb[3 * p + c])).sum()
}

/// The log2 of the side of the pair lattice's cells.
fn cell_shift(levels: u32) -> u32 {
    levels.min(PAIR_LEVEL)
}

/// The side of the pair lattice's cells, pixels.
pub fn cell_side(levels: u32) -> u32 {
    1 << cell_shift(levels)
}

/// The pixels about a pixel that its estimate reads: less than this many (the four cell centres
/// about it, each smoothed over two cells either side: `7/2` cells).
pub fn fill_reach(levels: u32) -> u32 {
    (7 * cell_side(levels)).div_ceil(2)
}

/// A row of a pair's cells: its first cell column, and its cells' place in the pair's sums.
#[derive(Clone, Copy, Default)]
struct Span {
    cx0: i64,
    at: usize,
    len: usize,
}

/// One pair's smoothed cells: from the cell row `cy0`, per row the span of its cells.
struct PairCells {
    cy0: i64,
    rows: Vec<Span>,
    sums: Vec<Sums>,
}

impl PairCells {
    /// The smoothed sums of the cell (cx, cy), none outside the spans.
    fn at(&self, cx: i64, cy: i64) -> Option<&Sums> {
        let r = usize::try_from(cy - self.cy0).ok()?;
        let s = self.rows.get(r)?;
        let i = usize::try_from(cx - s.cx0).ok().filter(|&i| i < s.len)?;
        Some(&self.sums[s.at + i])
    }
}

/// The pairs of images of a window and their smoothed sums.
pub(super) struct Pairs {
    shift: u32,
    cells: Vec<PairCells>,
    /// Each image's partners in ascending id: the other image, the pair's cells, and whether this
    /// image is the pair's lower id.
    partners: BTreeMap<u32, Vec<(u32, usize, bool)>>,
}

/// The cells where an image may have a colour from its pairs ([`Pairs::active`]): a mask over
/// the cells that meet the window.
pub(super) struct Active {
    cx0: i64,
    cy0: i64,
    w: usize,
    h: usize,
    shift: u32,
    mask: Vec<bool>,
}

impl Active {
    /// The window columns `[x0, x1)` of the active cells of window row `y`, in runs, within the
    /// window columns `[lo, hi)`.
    pub(super) fn runs(&self, window: &Rect, y: usize, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        let s = self.shift;
        let cy = ((window.y0 as usize + y) >> s) as i64 - self.cy0;
        let mut out: Vec<(usize, usize)> = Vec::new();
        let Ok(cy) = usize::try_from(cy) else { return out };
        if cy >= self.h || lo >= hi {
            return out;
        }
        let gx = |x: usize| window.x0 as usize + x;
        let first = (gx(lo) >> s) as i64 - self.cx0;
        let last = (gx(hi - 1) >> s) as i64 - self.cx0;
        for cx in first.max(0)..=last.min(self.w as i64 - 1) {
            if !self.mask[cy * self.w + cx as usize] {
                continue;
            }
            // The cell's window columns within [lo, hi).
            let c0 = ((self.cx0 + cx) << s) as usize;
            let a = c0.saturating_sub(window.x0 as usize).max(lo);
            let b = (c0 + (1 << s)).saturating_sub(window.x0 as usize).min(hi);
            match out.last_mut() {
                Some(run) if run.1 == a => run.1 = b,
                _ if a < b => out.push((a, b)),
                _ => {}
            }
        }
        out
    }
}

/// The pair of a window pixel with two sources, lower id first.
fn pair_of(px: &Pixels, second: &Second, p: usize) -> Option<Key> {
    let (a, b) = (px.source[p], second.source[p]);
    (px.state[p] == State::Observed as u8 && a != NO_SOURCE && b != NO_SOURCE && a != b)
        .then(|| (a.min(b), a.max(b)))
}

impl Pairs {
    /// The pairs of the window's pixels with two sources, for a pyramid of `levels`.
    pub(super) fn new(window: &Rect, px: &Pixels, second: &Second, levels: u32) -> Pairs {
        let shift = cell_shift(levels);
        let (w, h) = (window.w as usize, window.h as usize);
        // The window's rows by cell row: [first row, end row) of each.
        let side = 1usize << shift;
        let gy0 = window.y0 as usize;
        let mut strips = Vec::new();
        let mut y = 0;
        while y < h {
            let end = (((gy0 + y) >> shift) + 1) * side - gy0;
            strips.push((y, end.min(h)));
            y = end.min(h);
        }
        // Per strip (a cell row), its cells with a count per pair, in ascending (pair, column).
        let per_strip: Vec<(i64, Vec<StripCell>)> = strips
            .par_iter()
            .map(|&(y0, y1)| {
                let mut cells: Vec<StripCell> = Vec::new();
                for y in y0..y1 {
                    for x in 0..w {
                        let p = y * w + x;
                        let Some(key) = pair_of(px, second, p) else { continue };
                        let cx = ((window.x0 as usize + x) >> shift) as i64;
                        // The lower id's luminance, then the higher's.
                        let (lo, hi) = if px.source[p] == key.0 {
                            (&px.rgb, &second.rgb)
                        } else {
                            (&second.rgb, &px.rgb)
                        };
                        let v: Sums = [1, lum_fx(lo, p), lum_fx(hi, p)];
                        match cells.last_mut() {
                            Some((k, c, s)) if *k == key && *c == cx => add(s, &v, 1),
                            _ => cells.push((key, cx, v)),
                        }
                    }
                }
                cells.sort_by_key(|&(k, c, _)| (k, c));
                let mut merged: Vec<StripCell> = Vec::with_capacity(cells.len());
                for (k, c, s) in cells {
                    match merged.last_mut() {
                        Some((mk, mc, ms)) if *mk == k && *mc == c => add(ms, &s, 1),
                        _ => merged.push((k, c, s)),
                    }
                }
                (((gy0 + y0) >> shift) as i64, merged)
            })
            .collect();
        // Each pair's raw cells, in ascending (row, column).
        let mut raw: BTreeMap<Key, Vec<RawCell>> = BTreeMap::new();
        for (cy, cells) in per_strip {
            for (k, cx, s) in cells {
                raw.entry(k).or_default().push((cy, cx, s));
            }
        }
        let keys: Vec<Key> = raw.keys().copied().collect();
        let cells = raw.into_values().collect::<Vec<_>>().into_par_iter().map(|r| smooth(&r)).collect();
        let mut partners: BTreeMap<u32, Vec<(u32, usize, bool)>> = BTreeMap::new();
        for (g, &(lo, hi)) in keys.iter().enumerate() {
            partners.entry(lo).or_default().push((hi, g, true));
            partners.entry(hi).or_default().push((lo, g, false));
        }
        for list in partners.values_mut() {
            list.sort_unstable_by_key(|e| e.0);
        }
        Pairs { shift, cells, partners }
    }

    /// The cells about which the pairs `partners` may give a colour, over the cells that meet the
    /// window: those within one cell of a smoothed cell with a count (a pixel's estimate reads the
    /// cell centres either side of it).
    pub(super) fn active(&self, partners: &[(u32, usize, bool)], window: &Rect) -> Active {
        let s = self.shift;
        let (cx0, cy0) = (i64::from(window.x0 >> s), i64::from(window.y0 >> s));
        let cx1 = i64::from((window.x0 + window.w).div_ceil(1 << s));
        let cy1 = i64::from((window.y0 + window.h).div_ceil(1 << s));
        let (w, h) = ((cx1 - cx0).max(0) as usize, (cy1 - cy0).max(0) as usize);
        let mut mask = vec![false; w * h];
        for &(_, g, _) in partners {
            let pc = &self.cells[g];
            for (r, span) in pc.rows.iter().enumerate() {
                let gy = pc.cy0 + r as i64;
                for (i, sums) in pc.sums[span.at..span.at + span.len].iter().enumerate() {
                    if sums[0] == 0 {
                        continue;
                    }
                    let gx = span.cx0 + i as i64;
                    for y in (gy - 1 - cy0).max(0)..(gy + 2 - cy0).min(h as i64) {
                        let row = &mut mask[y as usize * w..(y as usize + 1) * w];
                        for x in (gx - 1 - cx0).max(0)..(gx + 2 - cx0).min(w as i64) {
                            row[x as usize] = true;
                        }
                    }
                }
            }
        }
        Active { cx0, cy0, w, h, shift: s, mask }
    }

    /// The pixels about a pixel that its estimate reads ([`fill_reach`] of the pyramid's levels).
    pub(super) fn reach(&self) -> usize {
        (7usize << self.shift).div_ceil(2)
    }

    /// The partners of image `id` (none for an image with no pair in the window).
    pub(super) fn partners(&self, id: u32) -> &[(u32, usize, bool)] {
        self.partners.get(&id).map_or(&[], Vec::as_slice)
    }

    /// The estimates along the window row `y`: its cell rows and their weights.
    pub(super) fn row(&self, window: &Rect, y: usize) -> Row {
        let (j0, wy) = axis(window.y0 + y as u32, 1 << self.shift);
        Row { y, j0, wy, cache: [(usize::MAX, 0, [[0; 3]; 2]); 2], next: 0 }
    }

    /// The gain (linear light) of one image of the pair `g` over the other (`lower`: of the lower
    /// id over the higher) at the global column `x` of `row`: the ratio of their interpolated
    /// luminance sums, each with [`EPS_FX`] per pixel; none where the pair's pixels hold too little
    /// of the footprint.
    fn gain(&self, g: usize, lower: bool, x: u32, row: &mut Row) -> Option<f64> {
        let c = 1i64 << self.shift;
        let (i0, wx) = axis(x, c);
        let e = match row.cache.iter().position(|e| e.0 == g && e.1 == i0) {
            Some(e) => e,
            None => {
                let (pc, e) = (&self.cells[g], row.next);
                let mut cols = [[0; 3]; 2];
                for (di, col) in cols.iter_mut().enumerate() {
                    for (dj, &ky) in row.wy.iter().enumerate() {
                        if let Some(v) = pc.at(i0 + di as i64, row.j0 + dj as i64).filter(|_| ky > 0) {
                            add(col, v, ky);
                        }
                    }
                }
                row.cache[e] = (g, i0, cols);
                row.next = 1 - e;
                e
            }
        };
        let mut s: Sums = [0; 3];
        for (col, &kx) in row.cache[e].2.iter().zip(&wx) {
            add(&mut s, col, kx);
        }
        // The whole footprint: every pixel of the cells under the smoothing and the bilinear
        // weights.
        let full = 4 * c * c * c * c * SMOOTH_SUM;
        let n = s[0];
        if n == 0 || n * MIN_SHARE_DEN < full {
            return None;
        }
        let eps = n * EPS_FX * LUM_DEN;
        let (num, den) = if lower { (1, 2) } else { (2, 1) };
        Some((s[num] + eps) as f64 / (s[den] + eps) as f64)
    }

    /// The colour (linear light) of the image with `partners` at the window pixel `x` of `row`,
    /// observed, with two sources, of which it is neither: the selected colour at the image's gain
    /// over the selected image, else the second source's at its gain over that; none where neither
    /// pair has an estimate.
    pub(super) fn fill(
        &self,
        partners: &[(u32, usize, bool)],
        window: &Rect,
        px: &Pixels,
        second: &Second,
        x: usize,
        row: &mut Row,
    ) -> Option<[f64; 3]> {
        let p = row.y * window.w as usize + x;
        let x = window.x0 + x as u32;
        for (src, rgb) in [(px.source[p], &px.rgb), (second.source[p], &second.rgb)] {
            let Ok(i) = partners.binary_search_by_key(&src, |e| e.0) else { continue };
            let (_, g, lower) = partners[i];
            if let Some(gain) = self.gain(g, lower, x, row) {
                return Some(std::array::from_fn(|k| srgb_to_linear(rgb[3 * p + k]) * gain));
            }
        }
        None
    }
}

/// The cell centres about a pixel centre `v` along an axis, with cells of `c` pixels: the first,
/// and the weights of both (sum `2c`).
fn axis(v: u32, c: i64) -> (i64, [i64; 2]) {
    let t = 2 * i64::from(v) + 1 - c;
    let i0 = t.div_euclid(2 * c);
    let f = t - 2 * c * i0;
    (i0, [2 * c - f, f])
}

/// The estimates along a window row: its cell rows about it and their weights, and the last two
/// cell columns read (pair, first column, the sums of both columns weighted down the cell rows), which
/// the pixels between the same cell centres share.
pub(super) struct Row {
    y: usize,
    j0: i64,
    wy: [i64; 2],
    cache: [(usize, i64, [Sums; 2]); 2],
    next: usize,
}

/// Adds `k` times `v` to `s`.
fn add(s: &mut Sums, v: &Sums, k: i64) {
    for (o, x) in s.iter_mut().zip(v) {
        *o += k * x;
    }
}

/// A pair's raw cells (row, column, sums; ascending), smoothed by [`SMOOTH`] along rows, then along
/// columns: per row of cells, the span of the cells the smoothing reaches.
fn smooth(raw: &[RawCell]) -> PairCells {
    // Along rows: per raw row, its cells' span grown by two cells either side.
    let mut hor: Vec<(i64, i64, Vec<Sums>)> = Vec::new(); // (row, first column, sums)
    let mut i = 0;
    while i < raw.len() {
        let cy = raw[i].0;
        let j = i + raw[i..].iter().take_while(|e| e.0 == cy).count();
        let (first, last) = (raw[i].1 - 2, raw[j - 1].1 + 2);
        let mut row = vec![[0; 3]; (last - first + 1) as usize];
        for &(_, cx, ref s) in &raw[i..j] {
            for (m, &k) in SMOOTH.iter().enumerate() {
                add(&mut row[(cx - 2 + m as i64 - first) as usize], s, k);
            }
        }
        hor.push((cy, first, row));
        i = j;
    }
    let Some((cy0, cy1)) = hor.first().zip(hor.last()).map(|(a, b)| (a.0 - 2, b.0 + 2)) else {
        return PairCells { cy0: 0, rows: Vec::new(), sums: Vec::new() };
    };
    // Along columns: row r takes the rows r − 2 … r + 2 along rows, over the hull of their spans.
    let mut rows = Vec::with_capacity((cy1 - cy0 + 1) as usize);
    let mut sums = Vec::new();
    let mut lo = 0; // the first row along rows within reach of r
    for r in cy0..=cy1 {
        while lo < hor.len() && hor[lo].0 < r - 2 {
            lo += 1;
        }
        let near = hor[lo..].iter().take_while(|e| e.0 <= r + 2);
        let Some((first, last)) = near.clone().fold(None, |b: Option<(i64, i64)>, e| {
            let (f, l) = (e.1, e.1 + e.2.len() as i64 - 1);
            Some(b.map_or((f, l), |(bf, bl)| (bf.min(f), bl.max(l))))
        }) else {
            rows.push(Span { cx0: 0, at: sums.len(), len: 0 });
            continue;
        };
        let at = sums.len();
        sums.resize(at + (last - first + 1) as usize, [0; 3]);
        for (cy, f, row) in near {
            let k = SMOOTH[(cy - r + 2) as usize];
            for (q, s) in row.iter().enumerate() {
                add(&mut sums[at + (f - first) as usize + q], s, k);
            }
        }
        rows.push(Span { cx0: first, at, len: (last - first + 1) as usize });
    }
    PairCells { cy0, rows, sums }
}
