//! What the review of the images shows of their pixels (plans/fv/sparse.md §5.1, rows "Pixel
//! grid" and "Sharpness score"): the thumbnail, which ingest makes, and the sharpness score,
//! which the optional image quality step measures. Both are functions of the decoded pixels and
//! the Exif orientation only, so a content key (the file hash and [`KERNEL_VERSION`], or
//! [`SHARPNESS_VERSION`]) names them.
//!
//! # Thumbnail
//!
//! The photo is decoded at the smallest level that is at least as long as the thumbnail
//! ([`thumbnail_level`]: 1/8 for a photo of 2,048 pixels and more). That level is reduced by a
//! box filter so that its longer side is at most [`THUMBNAIL_SIDE`] pixels, turned into the
//! display grid by the Exif orientation (the only place where the orientation acts on pixels,
//! plans/plan.md §3.8), and written as a baseline JPEG of quality [`THUMBNAIL_QUALITY`] with
//! 8-bit samples (16-bit samples keep their high byte).
//!
//! # Sharpness
//!
//! It informs; it never removes an image. Both measures work on the luma
//! `0.299 R + 0.587 G + 0.114 B` of the coded values, scaled to 0 to 1.
//!
//! - **Grid score:** the variance of the 4-neighbour Laplacian in each cell of a grid of
//!   [`GRID_COLUMNS`] columns and as many rows as keep the cells near square, so that a blurred
//!   part of the image shows in its cells (Pech-Pacheco et al. 2000). The score is the median
//!   cell. The reference app keeps only one global median, which a blurred tile hardly moves (FE-021).
//! - **Blur width:** the standard deviation σ in pixels of a Gaussian edge spread, from the
//!   ratio R of the gradient magnitudes after Gaussian blurs of [`BLUR_SIGMA_1`] and
//!   [`BLUR_SIGMA_2`] (the re-blur method of Zhuo and Sim 2011, at two scales): at an edge
//!   blurred by σ, `R² = (σ² + σ₂²) ÷ (σ² + σ₁²)`, so `σ² = (σ₂² − R² σ₁²) ÷ (R² − 1)`. The
//!   width is the median over the edge pixels: those whose gradient is at least
//!   [`EDGE_GRADIENT_FLOOR`] and in the top [`EDGE_SHARE`] of the image. With fewer than
//!   [`MIN_EDGE_PIXELS`] edge pixels there is no width. The review compares it with
//!   the reference app's quality value (1 ÷ blur width, FE-022).

use serde::{Deserialize, Serialize};

use crate::{DecodedImage, Samples};

/// The version of the kernels that ingest runs on the decoded pixels (the thumbnail and the image
/// circle of [`crate::circle`]): raise it when one changes. From 3 both come from a reduced
/// decode, and the sharpness is no part of ingest.
pub const KERNEL_VERSION: u32 = 3;
/// The version of the [`sharpness`] kernel: raise it when its values change.
pub const SHARPNESS_VERSION: u32 = 1;
/// The longest side of a thumbnail, in pixels.
pub const THUMBNAIL_SIDE: u32 = 256;
/// The JPEG quality of a thumbnail.
pub const THUMBNAIL_QUALITY: u8 = 85;
/// The columns of the sharpness grid.
pub const GRID_COLUMNS: u32 = 8;
/// The most rows of the sharpness grid (a very tall image).
pub const GRID_MAX_ROWS: u32 = 32;
/// The Gaussian blurs of the blur width, in pixels.
pub const BLUR_SIGMA_1: f64 = 1.0;
pub const BLUR_SIGMA_2: f64 = 2.0;
/// The lowest gradient (luma per pixel, after the first blur) of an edge pixel.
pub const EDGE_GRADIENT_FLOOR: f32 = 0.01;
/// The share of the pixels with the highest gradients that can be edge pixels.
pub const EDGE_SHARE: f64 = 0.05;
/// The fewest edge pixels that give a blur width.
pub const MIN_EDGE_PIXELS: usize = 50;
/// The side of a cell of [`blur_cells`], pixels (ours: about 3,000 cells of a 12-megapixel photo).
pub const BLUR_CELL: u32 = 64;
/// The lowest gradient of an edge pixel of a cell: above the noise of a flat area in a phone
/// photo (ours).
pub const CELL_GRADIENT_FLOOR: f32 = 0.02;
/// The share of a cell's pixels with the highest gradients that can be its edge pixels (ours).
pub const CELL_EDGE_SHARE: f64 = 0.10;
/// The fewest edge pixels that give a cell its blur width.
pub const CELL_MIN_EDGES: usize = 20;
/// The largest blur width of a cell, pixels: beyond it the two blurs no longer tell widths apart.
pub const CELL_MAX_SIGMA: f64 = 8.0;

/// The sharpness of one image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sharpness {
    pub columns: u32,
    pub rows: u32,
    /// The Laplacian variance of each cell, row by row from the top left of the stored grid.
    pub cells: Vec<f64>,
    /// The median cell.
    pub score: f64,
    /// The blur width σ in pixels, when the image has enough edges.
    pub blur_px: Option<f64>,
}

/// The blur width of each cell of a photo ([`blur_cells`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlurCells {
    /// The side of a cell, pixels ([`BLUR_CELL`]); the last column and row may be narrower.
    pub cell: u32,
    pub columns: u32,
    pub rows: u32,
    /// The blur width σ in pixels of each cell, row by row from the top left of the stored grid;
    /// none for a cell with too few edges.
    pub sigma: Vec<Option<f32>>,
}

/// A thumbnail in the display grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thumbnail {
    pub width: u32,
    pub height: u32,
    /// A baseline JPEG.
    pub jpeg: Vec<u8>,
}

fn sample(samples: &Samples, i: usize) -> f32 {
    match samples {
        Samples::U8(v) => v.get(i).map_or(0.0, |s| f32::from(*s) / 255.0),
        Samples::U16(v) => v.get(i).map_or(0.0, |s| f32::from(*s) / 65535.0),
    }
}

/// The luma of each pixel, 0 to 1, rows from the top of the stored grid.
///
/// 8-bit samples go through tables of the three weighted terms: the same products and the same
/// sum order as the formula per pixel, so the same values (pxc-sntb).
pub fn luma(image: &DecodedImage) -> Vec<f32> {
    let bands = usize::from(image.bands.max(1));
    let n = image.width as usize * image.height as usize;
    if let Samples::U8(v) = &image.samples
        && let Some(full) = v.get(..n * bands)
    {
        let unit = |s: usize| s as f32 / 255.0;
        if bands >= 3 {
            let r: [f32; 256] = std::array::from_fn(|s| 0.299 * unit(s));
            let g: [f32; 256] = std::array::from_fn(|s| 0.587 * unit(s));
            let b: [f32; 256] = std::array::from_fn(|s| 0.114 * unit(s));
            return full
                .chunks_exact(bands)
                .map(|p| r[usize::from(p[0])] + g[usize::from(p[1])] + b[usize::from(p[2])])
                .collect();
        }
        let one: [f32; 256] = std::array::from_fn(unit);
        return full.chunks_exact(bands).map(|p| one[usize::from(p[0])]).collect();
    }
    (0..n)
        .map(|p| {
            let i = p * bands;
            if bands >= 3 {
                0.299 * sample(&image.samples, i)
                    + 0.587 * sample(&image.samples, i + 1)
                    + 0.114 * sample(&image.samples, i + 2)
            } else {
                sample(&image.samples, i)
            }
        })
        .collect()
}

/// The middle value (the mean of the two middle values for an even count); 0 for none.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => 0.0,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

/// The sharpness of an image from its luma (`width × height`, rows from the top).
///
/// On a processor with AVX2 the same code runs compiled for it ([`pulp`], plans/fv/platform.md
/// §3.10 rule 3): the loops are element-wise multiplies and adds in the same order, never
/// fused, so the values are the same bits as on any other processor (pxc-sntb).
pub fn sharpness(luma: &[f32], width: u32, height: u32) -> Sharpness {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || sharpness_of(luma, width, height),
        );
    }
    sharpness_of(luma, width, height)
}

#[inline(always)]
fn sharpness_of(luma: &[f32], width: u32, height: u32) -> Sharpness {
    let (w, h) = (width as usize, height as usize);
    let columns = GRID_COLUMNS.min(width.max(1));
    let rows = ((f64::from(height) * f64::from(columns) / f64::from(width.max(1))).round() as u32)
        .clamp(1, GRID_MAX_ROWS.min(height.max(1)));
    let (cols_u, rows_u) = (columns as usize, rows as usize);
    let mut sums = vec![(0.0f64, 0.0f64, 0u64); cols_u * rows_u];
    if w >= 3 && h >= 3 && luma.len() >= w * h {
        // The interior columns of each cell column, so that a row runs cell by cell; each cell
        // still adds its pixels in raster order, so the sums are the same as pixel by pixel.
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(cols_u);
        for x in 1..w - 1 {
            let c = x * cols_u / w;
            match spans.get_mut(c) {
                Some(span) => span.1 = x + 1,
                None => spans.push((x, x + 1)),
            }
        }
        for y in 1..h - 1 {
            let cell_row = y * rows_u / h;
            let (up, mid, down) =
                (&luma[(y - 1) * w..y * w], &luma[y * w..(y + 1) * w], &luma[(y + 1) * w..(y + 2) * w]);
            for (c, &(x0, x1)) in spans.iter().enumerate() {
                let cell = &mut sums[cell_row * cols_u + c];
                let (mut s, mut s2) = (cell.0, cell.1);
                for x in x0..x1 {
                    let lap = f64::from(mid[x - 1] + mid[x + 1] + up[x] + down[x] - 4.0 * mid[x]);
                    s += lap;
                    s2 += lap * lap;
                }
                *cell = (s, s2, cell.2 + (x1 - x0) as u64);
            }
        }
    }
    let cells: Vec<f64> = sums
        .iter()
        .map(|&(s, s2, n)| {
            if n < 2 {
                return 0.0;
            }
            let n = n as f64;
            (s2 / n - (s / n) * (s / n)).max(0.0)
        })
        .collect();
    let score = median(cells.clone());
    let blur_px = blur_width(luma, w, h);
    Sharpness { columns, rows, cells, score, blur_px }
}

/// The normalised taps of a Gaussian of `sigma` (radius `3σ` rounded up).
#[inline(always)]
fn taps(sigma: f64) -> Vec<f32> {
    let radius = (3.0 * sigma).ceil() as usize;
    let weights: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let d = i as f64 - radius as f64;
            (-(d * d) / (2.0 * sigma * sigma)).exp() as f32
        })
        .collect();
    let total: f32 = weights.iter().sum();
    weights.iter().map(|v| v / total).collect()
}

/// A separable Gaussian blur (edges clamped) made one row at a time: the rows of the pass across
/// that the pass down needs are kept in a ring of `2r + 1` rows, so no buffer of the image's
/// size is filled (pxc-sntb: those buffers cost more in page faults than the arithmetic). Each
/// value is the sum of the same taps in the same order as a whole-image pass.
struct RowBlur<'a> {
    luma: &'a [f32],
    w: usize,
    h: usize,
    weights: Vec<f32>,
    /// The pass across of up to `2r + 1` rows: slot `row % (2r + 1)` holds row `held[slot]`.
    ring: Vec<f32>,
    held: Vec<usize>,
    padded: Vec<f32>,
}

impl<'a> RowBlur<'a> {
    #[inline(always)]
    fn new(luma: &'a [f32], w: usize, h: usize, sigma: f64) -> Self {
        let weights = taps(sigma);
        let n = weights.len();
        Self {
            luma,
            w,
            h,
            ring: vec![0.0; n * w],
            held: vec![usize::MAX; n],
            padded: vec![0.0; w + n - 1],
            weights,
        }
    }

    /// The row of the image that tap `k` of output row `y` reads (clamped at the edges).
    #[inline(always)]
    fn source(&self, y: usize, k: usize) -> usize {
        (y + k).saturating_sub(self.weights.len() / 2).min(self.h - 1)
    }

    /// The pass across row `row` into its ring slot, unless the slot holds it already. Across
    /// the row from a copy padded with its end values, tap by tap over the whole row, so each
    /// pixel's sum keeps the tap order while the row runs as vectors (pxc-0fy).
    #[inline(always)]
    fn across(&mut self, row: usize) {
        let (w, n, radius) = (self.w, self.weights.len(), self.weights.len() / 2);
        let slot = row % n;
        if self.held[slot] == row {
            return;
        }
        let src = &self.luma[row * w..row * w + w];
        let (first, last) = (src[0], src[w - 1]);
        self.padded[..radius].fill(first);
        self.padded[radius..radius + w].copy_from_slice(src);
        self.padded[radius + w..].fill(last);
        let dst = &mut self.ring[slot * w..slot * w + w];
        dst.fill(0.0);
        for (t, k) in self.weights.iter().enumerate() {
            for (out, v) in dst.iter_mut().zip(&self.padded[t..t + w]) {
                *out += v * k;
            }
        }
        self.held[slot] = row;
    }

    /// The blurred row `y` into `dst`: the pass down over the ring, the rows in tap order.
    #[inline(always)]
    fn row(&mut self, y: usize, dst: &mut [f32]) {
        let (w, n) = (self.w, self.weights.len());
        // The rows of one output row are at most n consecutive rows: distinct slots.
        for k in 0..n {
            self.across(self.source(y, k));
        }
        dst.fill(0.0);
        for (k, weight) in self.weights.iter().enumerate() {
            let slot = self.source(y, k) % n;
            for (o, v) in dst.iter_mut().zip(&self.ring[slot * w..slot * w + w]) {
                *o += weight * v;
            }
        }
    }
}

/// Three consecutive blurred rows around a row, in slots `row % 3`.
struct ThreeRows<'a> {
    blur: RowBlur<'a>,
    rows: Vec<f32>,
    held: [usize; 3],
}

impl<'a> ThreeRows<'a> {
    #[inline(always)]
    fn new(blur: RowBlur<'a>) -> Self {
        let w = blur.w;
        Self { blur, rows: vec![0.0; 3 * w], held: [usize::MAX; 3] }
    }

    /// Rows `y - 1`, `y`, and `y + 1` of the blur (`y` interior).
    #[inline(always)]
    fn around(&mut self, y: usize) -> (&[f32], &[f32], &[f32]) {
        let w = self.blur.w;
        for r in y - 1..=y + 1 {
            if self.held[r % 3] != r {
                self.blur.row(r, &mut self.rows[r % 3 * w..r % 3 * w + w]);
                self.held[r % 3] = r;
            }
        }
        let at = |r: usize| &self.rows[r % 3 * w..r % 3 * w + w];
        (at(y - 1), at(y), at(y + 1))
    }
}

/// The length of `(dx, dy)`: the square root in f64 of the exact sum of squares, rounded once
/// to f32 (what glibc's `hypotf` gives for finite values; the same on every platform, and it
/// runs as vectors).
#[inline(always)]
fn length(dx: f32, dy: f32) -> f32 {
    let (dx, dy) = (f64::from(dx), f64::from(dy));
    (dx * dx + dy * dy).sqrt() as f32
}

#[inline(always)]
fn blur_width(luma: &[f32], w: usize, h: usize) -> Option<f64> {
    if w < 3 || h < 3 || luma.len() < w * h {
        return None;
    }
    // The edge pixels by their first gradient (central differences), with their index: the
    // second gradient only for the pixels kept (the selection compares the first gradient
    // alone, so it keeps the same pixels as a list of both gradients would).
    let mut b1 = ThreeRows::new(RowBlur::new(luma, w, h, BLUR_SIGMA_1));
    let mut edges: Vec<(f32, u32)> = Vec::new();
    let mut g1_row = vec![0.0f32; w - 2];
    for y in 1..h - 1 {
        let (up, mid, down) = b1.around(y);
        for (i, g) in g1_row.iter_mut().enumerate() {
            *g = length((mid[i + 2] - mid[i]) / 2.0, (down[i + 1] - up[i + 1]) / 2.0);
        }
        for (i, &g1) in g1_row.iter().enumerate() {
            if g1 >= EDGE_GRADIENT_FLOOR {
                edges.push((g1, (y * w + i + 1) as u32));
            }
        }
    }
    drop(b1);
    let keep = ((EDGE_SHARE * ((w - 2) * (h - 2)) as f64).ceil() as usize).min(edges.len());
    if keep < MIN_EDGE_PIXELS {
        return None;
    }
    if keep < edges.len() {
        edges.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
    }
    // The kept pixels in image order, so the second blur runs down the image once (the median
    // does not depend on the order).
    let kept = &mut edges[..keep];
    kept.sort_unstable_by_key(|e| e.1);
    let mut b2 = ThreeRows::new(RowBlur::new(luma, w, h, BLUR_SIGMA_2));
    let (s1, s2) = (BLUR_SIGMA_1 * BLUR_SIGMA_1, BLUR_SIGMA_2 * BLUR_SIGMA_2);
    let mut widths: Vec<f64> = Vec::with_capacity(keep);
    for &(g1, p) in kept.iter() {
        let (x, y) = (p as usize % w, p as usize / w);
        let (up, mid, down) = b2.around(y);
        let g2 = length((mid[x + 1] - mid[x - 1]) / 2.0, (down[x] - up[x]) / 2.0);
        if g2 > 0.0 {
            // At a pixel off the edge line the second blur can raise the gradient: no width.
            let r2 = (f64::from(g1) / f64::from(g2)).powi(2);
            if r2 > 1.0 {
                widths.push(((s2 - r2 * s1) / (r2 - 1.0)).max(0.0).sqrt());
            }
        }
    }
    (widths.len() >= MIN_EDGE_PIXELS).then(|| median(widths))
}

/// The blur width of each cell of [`BLUR_CELL`] pixels of an image from its luma (`width ×
/// height`, rows from the top): the re-blur width of [`blur_width`] over the cell's edge
/// pixels, those whose gradient after the first blur is at least [`CELL_GRADIENT_FLOOR`] and in
/// the cell's top [`CELL_EDGE_SHARE`]; the median of their `σ²` (at most [`CELL_MAX_SIGMA`]²),
/// from [`CELL_MIN_EDGES`] widths. The width of a region tells a part of the photo that is out of
/// focus (the orthomosaic's source score, `parallaxcraft-raster` `focus`); one width per image
/// does not, as the focus of a close photo falls off with depth.
///
/// The same dispatch as [`sharpness`]: the same bits on every processor.
pub fn blur_cells(luma: &[f32], width: u32, height: u32) -> BlurCells {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || blur_cells_of(luma, width, height),
        );
    }
    blur_cells_of(luma, width, height)
}

#[inline(always)]
fn blur_cells_of(luma: &[f32], width: u32, height: u32) -> BlurCells {
    let (w, h, side) = (width as usize, height as usize, BLUR_CELL as usize);
    let (columns, rows) = (w.div_ceil(side), h.div_ceil(side));
    let mut sigma = vec![None; columns * rows];
    let out = |sigma| BlurCells { cell: BLUR_CELL, columns: columns as u32, rows: rows as u32, sigma };
    if w < 3 || h < 3 || luma.len() < w * h {
        return out(sigma);
    }
    let mut b1 = ThreeRows::new(RowBlur::new(luma, w, h, BLUR_SIGMA_1));
    let mut b2 = ThreeRows::new(RowBlur::new(luma, w, h, BLUR_SIGMA_2));
    let (s1, s2) = (BLUR_SIGMA_1 * BLUR_SIGMA_1, BLUR_SIGMA_2 * BLUR_SIGMA_2);
    // A band of cells at a time: the first gradient of its interior pixels, the edge pixels of
    // each cell, then the second gradient of those in image order (the rows of both blurs are
    // made once, down the image).
    let mut g1 = vec![0.0f32; side * w];
    let mut cell_pixels: Vec<(f32, u32)> = Vec::with_capacity(side * side);
    let mut kept: Vec<(u32, f32, u32)> = Vec::new();
    let mut widths: Vec<Vec<f64>> = vec![Vec::new(); columns];
    for band in 0..rows {
        let (y0, y1) = (band * side, ((band + 1) * side).min(h));
        let (ya, yb) = (y0.max(1), y1.min(h - 1));
        for y in ya..yb {
            let (up, mid, down) = b1.around(y);
            let row = &mut g1[(y - y0) * w..(y - y0) * w + w];
            for x in 1..w - 1 {
                row[x] = length((mid[x + 1] - mid[x - 1]) / 2.0, (down[x] - up[x]) / 2.0);
            }
        }
        kept.clear();
        for c in 0..columns {
            let (xa, xb) = ((c * side).max(1), ((c + 1) * side).min(w - 1));
            cell_pixels.clear();
            for y in ya..yb {
                for x in xa..xb {
                    cell_pixels.push((g1[(y - y0) * w + x], (y * w + x) as u32));
                }
            }
            let n = cell_pixels.len();
            let keep = ((CELL_EDGE_SHARE * n as f64).ceil() as usize).min(n);
            if keep < CELL_MIN_EDGES {
                continue;
            }
            if keep < n {
                cell_pixels.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
            }
            let edges = cell_pixels[..keep].iter().filter(|e| e.0 >= CELL_GRADIENT_FLOOR);
            kept.extend(edges.map(|&(g, p)| (p, g, c as u32)));
        }
        kept.sort_unstable_by_key(|e| e.0);
        for &(p, g, c) in &kept {
            let (x, y) = (p as usize % w, p as usize / w);
            let (up, mid, down) = b2.around(y);
            let g2 = length((mid[x + 1] - mid[x - 1]) / 2.0, (down[x] - up[x]) / 2.0);
            if g2 > 0.0 {
                let r2 = (f64::from(g) / f64::from(g2)).powi(2);
                if r2 > 1.0 {
                    widths[c as usize].push((s2 - r2 * s1) / (r2 - 1.0));
                }
            }
        }
        for (c, v) in widths.iter_mut().enumerate() {
            if v.len() >= CELL_MIN_EDGES {
                let m = median(std::mem::take(v)).clamp(0.0, CELL_MAX_SIGMA * CELL_MAX_SIGMA);
                sigma[band * columns + c] = Some(m.sqrt() as f32);
            }
            v.clear();
        }
    }
    out(sigma)
}

/// The stored pixel `(sx, sy)` that the display pixel `(x, y)` shows, for an image stored as
/// `w × h` with the Exif orientation `code` (CIPA DC-008 tag 0x0112). Codes outside 1 to 8 act
/// as 1.
pub fn stored_pixel(code: u8, w: u32, h: u32, x: u32, y: u32) -> (u32, u32) {
    let (mx, my) = (w.saturating_sub(1), h.saturating_sub(1));
    match code {
        2 => (mx - x, y),
        3 => (mx - x, my - y),
        4 => (x, my - y),
        5 => (y, x),
        6 => (y, my - x),
        7 => (mx - y, my - x),
        8 => (mx - y, x),
        _ => (x, y),
    }
}

/// The 8-bit samples of `image` reduced by a box filter to `tw × th`, in the stored grid.
fn reduce(image: &DecodedImage, bands: usize, tw: usize, th: usize) -> Vec<u8> {
    let (w, h) = (image.width as usize, image.height as usize);
    let src_bands = usize::from(image.bands);
    let value = |i: usize| -> u32 {
        match &image.samples {
            Samples::U8(v) => v.get(i).copied().map_or(0, u32::from),
            Samples::U16(v) => v.get(i).map_or(0, |s| u32::from(*s >> 8)),
        }
    };
    let mut out = vec![0u8; tw * th * bands];
    // The rows of a box are summed per column first, then the columns of each box: integer
    // sums, so the same values as box by box (pxc-sntb).
    let mut columns = vec![0u32; w * bands];
    for ty in 0..th {
        let (y0, y1) = (ty * h / th, ((ty + 1) * h / th).max(ty * h / th + 1));
        columns.fill(0);
        for y in y0..y1 {
            let start = y * w * src_bands;
            let row = match &image.samples {
                Samples::U8(v) => v.get(start..start + w * src_bands),
                Samples::U16(_) => None,
            };
            match row {
                Some(row) => {
                    for (col, px) in columns.chunks_exact_mut(bands).zip(row.chunks_exact(src_bands)) {
                        for (c, s) in col.iter_mut().zip(px) {
                            *c += u32::from(*s);
                        }
                    }
                }
                None => {
                    for (x, col) in columns.chunks_exact_mut(bands).enumerate() {
                        for (b, c) in col.iter_mut().enumerate() {
                            *c += value(start + x * src_bands + b);
                        }
                    }
                }
            }
        }
        for tx in 0..tw {
            let (x0, x1) = (tx * w / tw, ((tx + 1) * w / tw).max(tx * w / tw + 1));
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            for b in 0..bands {
                let sum: u32 = (x0..x1).map(|x| columns[x * bands + b]).sum();
                out[(ty * tw + tx) * bands + b] = u8::try_from((sum + n / 2) / n).unwrap_or(u8::MAX);
            }
        }
    }
    out
}

/// The level of [`crate::decode_level`] that a thumbnail of a photo of this size is made from: the
/// smallest whose longer side is at least [`THUMBNAIL_SIDE`], so no thumbnail is an enlargement.
pub fn thumbnail_level(width: u32, height: u32) -> u8 {
    let long = width.max(height);
    (0..=crate::MAX_LEVEL).rev().find(|l| long >> l >= THUMBNAIL_SIDE).unwrap_or(0)
}

/// The thumbnail of a decoded image (the photo at any level) in the display grid of the Exif
/// orientation `code`.
pub fn thumbnail(image: &DecodedImage, code: u8) -> Result<Thumbnail, String> {
    let (w, h) = (image.width, image.height);
    if w == 0 || h == 0 {
        return Err("the image is empty".into());
    }
    let long = w.max(h);
    let scale =
        |v: u32| (u64::from(v) * u64::from(THUMBNAIL_SIDE.min(long)) / u64::from(long)).max(1) as usize;
    let (tw, th) = (scale(w), scale(h));
    let bands = if image.bands >= 3 { 3 } else { 1 };
    let stored = reduce(image, bands, tw, th);
    let (dw, dh) = if (5..=8).contains(&code) { (th, tw) } else { (tw, th) };
    let mut display = vec![0u8; dw * dh * bands];
    for y in 0..dh {
        for x in 0..dw {
            let (sx, sy) = stored_pixel(code, tw as u32, th as u32, x as u32, y as u32);
            let (s, d) = ((sy as usize * tw + sx as usize) * bands, (y * dw + x) * bands);
            display[d..d + bands].copy_from_slice(&stored[s..s + bands]);
        }
    }
    let jpeg = craft_jpeg::encode_baseline(
        &display,
        dw,
        dh,
        bands,
        THUMBNAIL_QUALITY,
        craft_jpeg::ChromaSubsampling::S420,
        &[],
    )
    .map_err(|e| e.to_string())?;
    Ok(Thumbnail { width: dw as u32, height: dh as u32, jpeg })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertical edge at `x0` blurred by a Gaussian of `sigma` pixels, with a little texture
    /// (Abramowitz and Stegun 7.1.26 for erf: error below 2e-7).
    fn blurred_edge(w: usize, h: usize, x0: f64, sigma: f64) -> Vec<f32> {
        let erf = |x: f64| {
            let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
            let p = t
                * (0.254_829_592
                    + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
            (1.0 - p * (-x * x).exp()).copysign(x)
        };
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let edge = 0.5 * (1.0 + erf((x - x0) / (sigma * std::f64::consts::SQRT_2)));
                (0.2 + 0.6 * edge + 0.002 * ((x * 0.7 + y * 1.3).sin())) as f32
            })
            .collect()
    }

    /// Guards the dispatch: the AVX2 build of the kernels gives the bits of the plain build,
    /// so a sharpness value never depends on the processor.
    #[test]
    fn every_processor_gives_the_same_sharpness() {
        let (w, h) = (97, 61);
        let luma = blurred_edge(w, h, 40.3, 1.7);
        let plain = sharpness_of(&luma, w as u32, h as u32);
        let any = sharpness(&luma, w as u32, h as u32);
        assert_eq!(
            plain.cells.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            any.cells.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(plain.blur_px.map(f64::to_bits), any.blur_px.map(f64::to_bits));
        assert!(plain.blur_px.is_some());
        let bits = |c: &BlurCells| c.sigma.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>();
        assert_eq!(
            bits(&blur_cells_of(&luma, w as u32, h as u32)),
            bits(&blur_cells(&luma, w as u32, h as u32))
        );
    }

    /// Guards the cells: each cell measures its own region, so a photo sharp on one side and out
    /// of focus on the other gives each side its width (within a tenth on the blurred side; below
    /// the first blur the method reads a sharp edge a little wide).
    #[test]
    fn each_cell_gives_the_blur_of_its_own_region() {
        let (w, h) = (256usize, 128usize);
        let sharp = 0.8;
        let soft = 3.0;
        // Vertical edges every 16 pixels, blurred by `sharp` left of x = 128 and `soft` right of it.
        let luma: Vec<f32> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f64;
                let s = if x < 128.0 { sharp } else { soft };
                let mut v = 0.0;
                for k in 0..=16 {
                    let e = 8.3 + 16.0 * f64::from(k);
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    v += sign * 0.5 * (1.0 + libm_erf((x - e) / (s * std::f64::consts::SQRT_2)));
                }
                (0.2 + 0.5 * v) as f32
            })
            .collect();
        let c = blur_cells(&luma, w as u32, h as u32);
        assert_eq!((c.columns, c.rows), (4, 2));
        for row in 0..2 {
            let left = f64::from(c.sigma[row * 4].expect("a width"));
            let right = f64::from(c.sigma[row * 4 + 3].expect("a width"));
            assert!(left < 1.3, "sharp cell of row {row}: {left}");
            assert!((right - soft).abs() < 0.1 * soft, "blurred cell of row {row}: {right}");
        }
    }

    /// erf (Abramowitz and Stegun 7.1.26: error below 2e-7).
    fn libm_erf(x: f64) -> f64 {
        let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
        let p = t
            * (0.254_829_592
                + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        (1.0 - p * (-x * x).exp()).copysign(x)
    }
}
