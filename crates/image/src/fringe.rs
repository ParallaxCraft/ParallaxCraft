//! Lateral chromatic aberration (pxc-nwxq): a lens, or a flat port before it, that shows red and
//! blue at another distance from the frame centre than the luma, so that every hard edge has a
//! coloured fringe. [`measure`] and [`fit`] estimate the shift of a sensor from its own photos;
//! [`correct`] takes the fringes out of the pixels that a stage reads colours from.
//!
//! The geometric channel is the luma: it is what the features are matched on and what the depth
//! maps read, so the cameras model it, and the shifts here are against it.
//!
//! # The estimate
//!
//! A grey scene through a lens that shows channel c at `s` further from the centre than the luma
//! has the false chroma `F_s(p) = Y(p - s u) - Y(p)` (`u` the unit vector from the centre, `Y` the
//! luma) in `c - Y`. On a reduced photo, per tile and shift `s`, the least squares fit of
//! `c - Y = F_s + g Y + h` (`g` the channel's own contrast) against the one without `F_s` gives
//! the chroma energy that `F_s` explains, 0 when it explains none. The sums over the tiles of each
//! bin of the radius ([`Evidence`]) add up over photos, and the peak of a bin is the shift there.
//!
//! The factor of `F_s` is 1 or 0, not free. A camera removes faint chroma before it writes the
//! photo, so many tiles hold none of the fringe; they count nothing and do not pull the shift to
//! 0, as a correlation of the channels does. With a free factor a larger shift with a smaller
//! factor explains the same tile, and the peak lies too far out.
//!
//! A bin counts when its peak explains [`MIN_SHARE`] of the chroma and [`MIN_RATIO`] times what
//! the shift of the same size the other way explains; a channel has a shift when [`MIN_BINS`] bins
//! count. Measured: on a camera in a flat-port housing 16 and 17 of 19 bins count over 24 photos,
//! and each of them shows the shift alone; of 70 photos of two phones none does.
//!
//! # The correction
//!
//! The same cameras leave the fine detail of red and blue as a copy of the luma's, which is not
//! shifted. Red and blue read whole at their shifted positions would put that detail beside the
//! luma's and make new fringes. So only the low band of the two channels moves (half size, then
//! [`LOW_SIGMA`]), times the share of `F_s` that the photo holds there (0 to 1, a least squares fit
//! under a gaussian of [`GATE_SIGMA`]). All fine detail stays, and so does green. Not taken: green
//! also takes what the two add to the luma, so that the luma stays. Where a photo holds the whole
//! fringe green is its sharpest channel and the luma the blurred sum of the displaced ones, and
//! green widened to it: on a grey print in an orthomosaic 4 of 14 edges from 1.1 to 2.0 mm, with
//! more colour left at them.
//!
//! A pixel's result depends only on the photo within [`margin`] of it, so a part of a photo gives
//! the values of the whole ([`widen`]).
//!
//! The loops are element-wise multiplies and adds in a fixed order, never fused, and run compiled
//! for AVX2 where the processor has it ([`compiled`]): the same bits on every processor.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{DecodedImage, Part, Samples};

/// The version of the estimate and the correction, part of the keys of the tasks that use them.
pub const FRINGE_VERSION: u32 = 1;

/// The weights of red, green and blue in the luma (BT.601, a JPEG's own).
const LUMA: [f32; 3] = [0.299, 0.587, 0.114];
/// The bins of the radius, from the centre to the corner.
const BINS: usize = 20;
/// The shifts tried each way.
const REACH: usize = 24;
/// All shifts tried; the one at [`REACH`] is 0.
const SHIFTS: usize = 2 * REACH + 1;
/// Between two shifts, as a share of the half diagonal (2 px of a photo of 27 megapixels).
const STEP: f64 = 1.0 / 1800.0;
/// The longest side of the reduced photo that is measured.
const MEASURED_SIDE: u32 = 1400;
/// The side of a tile of the measured photo, and the pixels of a row that are worked on together.
const TILE: usize = 16;
/// Of the chroma of a bin, what its best shift must explain.
const MIN_SHARE: f64 = 0.15;
/// How many times more the best shift of a bin must explain than its mirror.
const MIN_RATIO: f64 = 20.0;
/// The bins that must count for a channel to have a shift.
const MIN_BINS: usize = 10;

/// The gaussian of the low band that moves, in pixels of the half-size photo. Measured on photos
/// with the aberration: 0.75 to 1.5 leave the same false colour, less than 0.5 and 2.5.
const LOW_SIGMA: f64 = 1.0;
/// The gaussian window of the local share, in pixels of the quarter-size photo.
const GATE_SIGMA: f64 = 3.0;
/// The variance (8-bit levels squared) under which a window tells nothing: the noise of the levels.
const FLAT: f32 = 0.5;
/// The parts are aligned to the quarter-size grid.
const GRID: u32 = 4;

/// The shifts of red and blue against the luma, outwards positive: at the share `q` of the half
/// diagonal from the frame centre, `q (k0 + k1 q² + k2 q⁴)` half diagonals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fringe {
    pub red: [f64; 3],
    pub blue: [f64; 3],
}

fn shift(k: &[f64; 3], q: f64) -> f64 {
    let q2 = q * q;
    q * (k[0] + q2 * (k[1] + q2 * k[2]))
}

fn half_diagonal((w, h): (u32, u32)) -> f64 {
    0.5 * f64::from(w).hypot(f64::from(h))
}

impl Fringe {
    /// The shifts of red and blue at the corner of a photo of `size`, in its pixels.
    pub fn at_corner(&self, size: (u32, u32)) -> [f64; 2] {
        [&self.red, &self.blue].map(|k| shift(k, 1.0) * half_diagonal(size))
    }

    /// The largest shift anywhere in a photo of `size`, in its pixels.
    fn largest(&self, size: (u32, u32)) -> f64 {
        let at = |k: &[f64; 3]| (0..=64).map(|i| shift(k, f64::from(i) / 64.0).abs()).fold(0.0, f64::max);
        at(&self.red).max(at(&self.blue)) * half_diagonal(size)
    }
}

/// What the photos of a sensor say about its shifts: per channel (red, blue) and bin of the
/// radius the chroma energy, and per shift the energy that it explains. Sums over tiles, so the
/// evidence of several photos adds up ([`Evidence::add`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    explained: Vec<f64>,
    chroma: Vec<f64>,
}

impl Default for Evidence {
    fn default() -> Self {
        Self { explained: vec![0.0; 2 * BINS * SHIFTS], chroma: vec![0.0; 2 * BINS] }
    }
}

impl Evidence {
    pub fn add(&mut self, other: &Evidence) {
        for (a, b) in self.explained.iter_mut().zip(&other.explained) {
            *a += b;
        }
        for (a, b) in self.chroma.iter_mut().zip(&other.chroma) {
            *a += b;
        }
    }
}

/// Runs `f` compiled for AVX2 where the processor has it (module document; the dispatch of
/// [`crate::review::sharpness`]). `f` is a closure marked `#[inline(always)]`: one that is called
/// and not inlined stays compiled for the base processor.
#[inline(always)]
fn compiled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(f);
    }
    f()
}

/// [`TILE`] pixels of a row.
type Lane = [f32; TILE];
/// The pixels of a tile.
type Square = [Lane; TILE];

/// The sum of the products of two tiles.
#[inline(always)]
fn dot(a: &Square, b: &Square) -> f64 {
    let mut sums = [0.0f32; TILE];
    for (a, b) in a.iter().zip(b) {
        for i in 0..TILE {
            sums[i] += a[i] * b[i];
        }
    }
    total(&sums)
}

#[inline(always)]
fn total(sums: &Lane) -> f64 {
    sums.iter().copied().map(f64::from).sum()
}

/// A plane of values, row after row.
struct Plane {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Plane {
    fn zeros(w: usize, h: usize) -> Self {
        Self { w, h, v: vec![0.0; w * h] }
    }

    fn of(w: usize, h: usize, row: impl Fn(usize, &mut [f32]) + Sync) -> Self {
        let mut out = Self::zeros(w, h);
        out.v.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, out)| {
            compiled(
                #[inline(always)]
                || row(y, out),
            );
        });
        out
    }

    #[inline(always)]
    fn row(&self, y: usize) -> &[f32] {
        &self.v[y * self.w..(y + 1) * self.w]
    }

    /// The bilinear values at the offsets (`dx`, `dy`) from every `every`-th pixel of row `y` from
    /// column `x` on; the border repeats outside. The offset's own whole and rest, so that a value
    /// does not depend on where the plane starts in its photo.
    #[inline(always)]
    fn beside(&self, (x, y): (usize, usize), every: usize, dx: &Lane, dy: &Lane) -> Lane {
        let (right, low) = (self.w as i32 - 1, self.h as i32 - 1);
        let (mut at, mut next, mut below) = ([0u32; TILE], [0u32; TILE], [0u32; TILE]);
        let (mut fx, mut fy) = ([0.0f32; TILE], [0.0f32; TILE]);
        for i in 0..TILE {
            let (wx, wy) = (dx[i].floor(), dy[i].floor());
            fx[i] = dx[i] - wx;
            fy[i] = dy[i] - wy;
            let (x0, y0) = ((x + every * i) as i32 + wx as i32, y as i32 + wy as i32);
            let (x1, y1) = ((x0 + 1).clamp(0, right), (y0 + 1).clamp(0, low));
            let (x0, y0) = (x0.clamp(0, right), y0.clamp(0, low));
            at[i] = y0 as u32 * self.w as u32 + x0 as u32;
            next[i] = (x1 - x0) as u32;
            below[i] = (y1 - y0) as u32 * self.w as u32;
        }
        let mut corners = [[0.0f32; TILE]; 4];
        for i in 0..TILE {
            let (a, b) = (at[i] as usize, (at[i] + below[i]) as usize);
            let next = next[i] as usize;
            corners[0][i] = self.v[a];
            corners[1][i] = self.v[a + next];
            corners[2][i] = self.v[b];
            corners[3][i] = self.v[b + next];
        }
        let [a, b, c, d] = &corners;
        let mut out = [0.0f32; TILE];
        for i in 0..TILE {
            let top = a[i] + fx[i] * (b[i] - a[i]);
            let low = c[i] + fx[i] * (d[i] - c[i]);
            out[i] = top + fy[i] * (low - top);
        }
        out
    }

    /// Each column under `kernel` ([`gaussian`]; the rows were blurred by [`blur_row`]). The border
    /// repeats outside.
    fn blurred_down(&self, kernel: &[f32]) -> Self {
        Plane::of(
            self.w,
            self.h,
            #[inline(always)]
            |y, out| {
                for (o, v) in out.iter_mut().zip(self.row(y)) {
                    *o = kernel[0] * v;
                }
                for (i, k) in kernel.iter().enumerate().skip(1) {
                    weigh(out, *k, self.row(y.saturating_sub(i)), self.row((y + i).min(self.h - 1)));
                }
            },
        )
    }

    /// Row `y` at twice the size (a last odd column or row repeats): bilinear between the centres
    /// of the blocks of 2 × 2 that the values stand for.
    #[inline(always)]
    fn doubled_row(&self, y: usize, out: &mut [f32]) {
        let own = (y / 2).min(self.h - 1);
        let other = if y.is_multiple_of(2) { own.saturating_sub(1) } else { (own + 1).min(self.h - 1) };
        let (a, b) = (self.row(own), self.row(other));
        // The row between the two, with its ends repeated.
        let mut mid = vec![0.0f32; self.w + 2];
        for ((m, a), b) in mid[1..].iter_mut().zip(a).zip(b) {
            *m = 0.75 * a + 0.25 * b;
        }
        mid[0] = mid[1];
        mid[self.w + 1] = mid[self.w];
        let n = self.w.min(out.len() / 2);
        let (pairs, last) = out.split_at_mut(2 * n);
        let (left, own, right) = (&mid[..n], &mid[1..=n], &mid[2..n + 2]);
        for i in 0..n {
            pairs[2 * i] = 0.75 * own[i] + 0.25 * left[i];
            pairs[2 * i + 1] = 0.75 * own[i] + 0.25 * right[i];
        }
        last.fill(mid[self.w]);
    }
}

fn gaussian_radius(sigma: f64) -> usize {
    (3.0 * sigma).ceil() as usize
}

/// The weights of a gaussian of `sigma` cut at three times it: of the centre, then of each distance.
fn gaussian(sigma: f64) -> Vec<f32> {
    let mut kernel: Vec<f32> =
        (0..=gaussian_radius(sigma)).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp() as f32).collect();
    let sum: f32 = kernel[0] + 2.0 * kernel[1..].iter().sum::<f32>();
    kernel.iter_mut().for_each(|k| *k /= sum);
    kernel
}

/// Adds `k` times the sums of `a` and `b`.
#[inline(always)]
fn weigh(out: &mut [f32], k: f32, a: &[f32], b: &[f32]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o += k * (a + b);
    }
}

/// `src` under `kernel` ([`gaussian`]): each value from its own neighbours in a fixed order, so a
/// part gives the values of the whole. The ends repeat outside.
#[inline(always)]
fn blur_row(kernel: &[f32], src: &[f32], out: &mut [f32]) {
    let (Some(first), Some(last)) = (src.first(), src.last()) else { return };
    let r = kernel.len() - 1;
    let mut wide = Vec::with_capacity(src.len() + 2 * r);
    wide.resize(r, *first);
    wide.extend_from_slice(src);
    wide.resize(src.len() + 2 * r, *last);
    for (o, v) in out.iter_mut().zip(src) {
        *o = kernel[0] * v;
    }
    for (i, k) in kernel.iter().enumerate().skip(1) {
        weigh(out, *k, &wide[r - i..], &wide[r + i..]);
    }
}

/// Red, blue and luma as the means of `side` × `side` blocks of an image of three bands or more,
/// in 8-bit levels.
fn reduced(image: &DecodedImage, side: usize) -> [Plane; 3] {
    match &image.samples {
        Samples::U8(v) => block_means(v, image, side, 1.0),
        Samples::U16(v) => block_means(v, image, side, 1.0 / 257.0),
    }
}

fn block_means<T: Copy + Sync + Into<u32>>(
    samples: &[T],
    image: &DecodedImage,
    side: usize,
    level: f32,
) -> [Plane; 3] {
    let bands = usize::from(image.bands);
    let stride = image.width as usize * bands;
    let (w, h) = (image.width as usize / side, image.height as usize / side);
    let scale = level / (side * side) as f32;
    let [mut red, mut blue, mut y] = [(); 3].map(|()| Plane::zeros(w, h));
    let rows = red.v.par_chunks_mut(w).zip(blue.v.par_chunks_mut(w)).zip(y.v.par_chunks_mut(w));
    rows.enumerate().for_each(|(row, ((red, blue), y))| {
        compiled(
            #[inline(always)]
            || {
                let mut sums = vec![[0u32; 3]; w];
                // Three bands at half size, the case of every corrected photo, a third of the time.
                if bands == 3 && side == 2 {
                    let (a, b) = samples[2 * row * stride..(2 * row + 2) * stride].split_at(stride);
                    let (a, b) = (a.as_chunks::<6>().0, b.as_chunks::<6>().0);
                    for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                        for k in 0..3 {
                            sum[k] = (a[k].into() + a[k + 3].into()) + (b[k].into() + b[k + 3].into());
                        }
                    }
                } else {
                    for from in samples.chunks_exact(stride).skip(row * side).take(side) {
                        for (sum, block) in sums.iter_mut().zip(from.chunks_exact(side * bands)) {
                            for p in block.chunks_exact(bands) {
                                for k in 0..3 {
                                    sum[k] += p[k].into();
                                }
                            }
                        }
                    }
                }
                for (((s, red), blue), y) in sums.iter().zip(red).zip(blue).zip(y) {
                    let [r, g, b] = s.map(|s| s as f32 * scale);
                    (*red, *blue, *y) = (r, b, LUMA[0] * r + LUMA[1] * g + LUMA[2] * b);
                }
            },
        );
    });
    [red, blue, y]
}

/// The evidence of one tile: its bin of the radius, and per channel its chroma energy and what
/// each shift explains of it.
struct TileEvidence {
    bin: usize,
    chroma: [f64; 2],
    explained: [[f64; SHIFTS]; 2],
}

/// The evidence of the tile at (`x0`, `y0`) of the reduced photo with the frame centre `centre`
/// and the half diagonal `half` (module document).
#[inline(always)]
fn tile_evidence(
    [red, blue, y]: [&Plane; 3],
    (x0, y0): (usize, usize),
    centre: [f64; 2],
    half: f64,
) -> TileEvidence {
    let n = (TILE * TILE) as f64;
    let tile = |p: &Plane| -> Square {
        let mut out = [[0.0f32; TILE]; TILE];
        for (row, out) in out.iter_mut().enumerate() {
            out.copy_from_slice(&p.row(y0 + row)[x0..x0 + TILE]);
        }
        out
    };
    // About its mean, so that the sums of products below are the covariances.
    let centred = |mut t: Square| -> Square {
        let mean = (dot(&t, &[[1.0; TILE]; TILE]) / n) as f32;
        t.iter_mut().flatten().for_each(|v| *v -= mean);
        t
    };
    let seen = tile(y);
    let light = centred(seen);
    let var_y = dot(&light, &light) + 1e-3 * n;
    // The chroma without the channel's own contrast.
    let colours = [red, blue].map(|p| {
        let mut c = tile(p);
        for (c, y) in c.iter_mut().flatten().zip(seen.iter().flatten()) {
            *c -= y;
        }
        let mut c = centred(c);
        let own = (dot(&c, &light) / var_y) as f32;
        for (c, y) in c.iter_mut().flatten().zip(light.iter().flatten()) {
            *c -= own * y;
        }
        c
    });
    // The unit vectors from the frame centre.
    let (mut ux, mut uy) = ([[0.0f32; TILE]; TILE], [[0.0f32; TILE]; TILE]);
    for row in 0..TILE {
        let dy = ((y0 + row) as f64 - centre[1]) as f32;
        for i in 0..TILE {
            let dx = (x0 + i) as f32 - centre[0] as f32;
            let r = (dx * dx + dy * dy).sqrt().max(1e-6);
            ux[row][i] = dx / r;
            uy[row][i] = dy / r;
        }
    }
    let mid = [x0, y0].map(|v| v as f64 + 0.5 * (TILE - 1) as f64);
    let q = (mid[0] - centre[0]).hypot(mid[1] - centre[1]) / half;
    let mut out = TileEvidence {
        bin: ((q * BINS as f64) as usize).min(BINS - 1),
        chroma: [dot(&colours[0], &colours[0]), dot(&colours[1], &colours[1])],
        explained: [[0.0; SHIFTS]; 2],
    };
    for j in (0..SHIFTS).filter(|&j| j != REACH) {
        let d = ((j as f64 - REACH as f64) * STEP * half) as f32;
        let mut f: Square = [[0.0; TILE]; TILE];
        for row in 0..TILE {
            let (mut dx, mut dy) = ([0.0f32; TILE], [0.0f32; TILE]);
            for i in 0..TILE {
                dx[i] = -d * ux[row][i];
                dy[i] = -d * uy[row][i];
            }
            let there = y.beside((x0, y0 + row), 1, &dx, &dy);
            for i in 0..TILE {
                f[row][i] = there[i] - seen[row][i];
            }
        }
        let f = centred(f);
        let with_y = dot(&f, &light);
        let var_f = dot(&f, &f) - with_y * with_y / var_y;
        for (e, c) in out.explained.iter_mut().zip(&colours) {
            e[j] = (2.0 * dot(&f, c) - var_f).max(0.0);
        }
    }
    out
}

/// The evidence of one photo (module document). None at all for a photo with no colour.
pub fn measure(image: &DecodedImage) -> Evidence {
    let mut out = Evidence::default();
    // Always reduced: the fine detail of red and blue is the luma's (module document).
    let side = image.width.max(image.height).div_ceil(MEASURED_SIDE).max(2) as usize;
    let (columns, rows) = (image.width as usize / side / TILE, image.height as usize / side / TILE);
    if image.bands < 3 || columns == 0 || rows == 0 {
        return out;
    }
    let [red, blue, y] = reduced(image, side);
    // The frame centre and the half diagonal, in pixels of the reduced photo.
    let half = half_diagonal((image.width, image.height)) / side as f64;
    let centre = [image.width, image.height].map(|n| 0.5 * f64::from(n) / side as f64 - 0.5);
    let tiles: Vec<TileEvidence> = (0..columns * rows)
        .into_par_iter()
        .map(|t| {
            let at = (t % columns * TILE, t / columns * TILE);
            compiled(
                #[inline(always)]
                || tile_evidence([&red, &blue, &y], at, centre, half),
            )
        })
        .collect();
    for t in tiles {
        for k in 0..2 {
            out.chroma[k * BINS + t.bin] += t.chroma[k];
            let to = (k * BINS + t.bin) * SHIFTS;
            for (o, e) in out.explained[to..to + SHIFTS].iter_mut().zip(&t.explained[k]) {
                *o += e;
            }
        }
    }
    out
}

/// The shifts that the evidence of a sensor's photos shows; `None` when neither channel has one
/// (module document): its photos are then read as they are.
pub fn fit(evidence: &Evidence) -> Option<Fringe> {
    if evidence.explained.len() != 2 * BINS * SHIFTS || evidence.chroma.len() != 2 * BINS {
        return None;
    }
    let channel = |k: usize| -> Option<[f64; 3]> {
        let (mut counted, mut a, mut b) = (0, Matrix3::zeros(), Vector3::zeros());
        for bin in 0..BINS {
            let at = (k * BINS + bin) * SHIFTS;
            let e = &evidence.explained[at..at + SHIFTS];
            let best = (0..SHIFTS).fold(REACH, |m, j| if e[j] > e[m] { j } else { m });
            let (top, mirror) = (e[best], e[SHIFTS - 1 - best]);
            if best == REACH || top < MIN_SHARE * evidence.chroma[k * BINS + bin] || top < MIN_RATIO * mirror
            {
                continue;
            }
            counted += 1;
            // A peak at the last shift tried may lie past it: it counts, and says no shift.
            if best == 0 || best == SHIFTS - 1 {
                continue;
            }
            // The peak between the shifts, from the parabola through its neighbours (not across 0,
            // where nothing is explained).
            let bend = e[best - 1] - 2.0 * top + e[best + 1];
            let between = if best.abs_diff(REACH) > 1 && bend < 0.0 {
                0.5 * (e[best - 1] - e[best + 1]) / bend
            } else {
                0.0
            };
            let s = (best as f64 - REACH as f64 + between) * STEP;
            let q = (bin as f64 + 0.5) / BINS as f64;
            let row = Vector3::new(q, q.powi(3), q.powi(5));
            a += top * row * row.transpose();
            b += top * s * row;
        }
        if counted < MIN_BINS {
            return None;
        }
        let k = a.try_inverse()? * b;
        k.iter().all(|v| v.is_finite()).then_some([k[0], k[1], k[2]])
    };
    let (red, blue) = (channel(0), channel(1));
    if red.is_none() && blue.is_none() {
        return None;
    }
    Some(Fringe { red: red.unwrap_or_default(), blue: blue.unwrap_or_default() })
}

/// How far from a pixel its corrected value reads a photo of `size`, in pixels.
fn margin(size: (u32, u32), fringe: &Fringe) -> u32 {
    // The low band and the window of the share about the pixel, each with the step to its grid,
    // then the shift and the bilinear neighbour of its sample.
    let low = 2 * gaussian_radius(LOW_SIGMA) as u32 + 4;
    let gate = GRID * gaussian_radius(GATE_SIGMA) as u32 + 2 * GRID;
    low.max(gate) + fringe.largest(size).ceil() as u32 + 4
}

/// The part of a photo of `size` to decode so that [`correct`] gives `part` its values.
pub fn widen(part: Part, size: (u32, u32), fringe: &Fringe) -> Part {
    let m = margin(size, fringe);
    let up = |v: u32, end: u32| (v.saturating_add(m).div_ceil(GRID) * GRID).min(end);
    Part {
        x0: part.x0.saturating_sub(m) / GRID * GRID,
        y0: part.y0.saturating_sub(m) / GRID * GRID,
        x1: up(part.x1, size.0),
        y1: up(part.y1, size.1),
    }
}

/// `part` of a photo, cut from `image`, which holds `held` of it.
pub fn cut(image: &DecodedImage, held: Part, part: Part) -> DecodedImage {
    let (x, y) = (held.x0, held.y0);
    crate::cut(image, Part { x0: part.x0 - x, y0: part.y0 - y, x1: part.x1 - x, y1: part.y1 - y })
}

/// The shift of a channel at the pixels of the half-size part of a photo.
struct Shifts {
    k: [f32; 3],
    /// The first pixel from the frame centre, in pixels of the photo: a multiple of a half, so
    /// that every part has the same positions.
    start: [f32; 2],
    /// One over the square of the half diagonal.
    per: f32,
}

impl Shifts {
    /// The offsets, in pixels of the half-size part, at every `every`-th pixel of row `y` from
    /// column `x` on: along the vector from the centre, `k0 + k1 q² + k2 q⁴` times as long.
    #[inline(always)]
    fn at(&self, (x, y): (usize, usize), every: usize) -> [Lane; 2] {
        let [k0, k1, k2] = self.k;
        let dy = self.start[1] + (2 * y) as f32;
        let (mut ox, mut oy) = ([0.0f32; TILE], [0.0f32; TILE]);
        for i in 0..TILE {
            let dx = self.start[0] + (2 * (x + every * i)) as f32;
            let q2 = (dx * dx + dy * dy) * self.per;
            let s = 0.5 * (k0 + q2 * (k1 + q2 * k2));
            ox[i] = s * dx;
            oy[i] = s * dy;
        }
        [ox, oy]
    }

    /// `of` read at the shifted places (against them with `sign` -1), less its own values, at every
    /// `every`-th pixel of row `y`.
    #[inline(always)]
    fn step_row(&self, of: &Plane, y: usize, every: usize, sign: f32, out: &mut [f32]) {
        let own = of.row(y);
        for (i, out) in out.chunks_mut(TILE).enumerate() {
            let x = i * TILE * every;
            let [dx, dy] = self.at((x, y), every).map(|d| d.map(|d| sign * d));
            let there = of.beside((x, y), every, &dx, &dy);
            for ((o, a), b) in out.iter_mut().zip(&there).zip(own[x..].iter().step_by(every)) {
                *o = a - b;
            }
        }
    }

    /// The share, 0 to 1, of the false chroma of a grey scene that channel `c` holds about each
    /// place, at the quarter size: under the window of [`GATE_SIGMA`] the least squares factor of
    /// `F` in `c - Y`, beside the channel's own contrast and a constant. One pixel of the half-size
    /// part stands for each place: the window holds over 50 of them.
    fn share_held(&self, c: &Plane, y: &Plane) -> Plane {
        let (w, h) = (c.w / 2, c.h / 2);
        let window = gaussian(GATE_SIGMA);
        // The means of the values and of their products under the window, side by side in a row.
        let means = Plane::of(
            STATISTICS * w,
            h,
            #[inline(always)]
            |row, out| {
                let mut f = vec![0.0f32; w];
                self.step_row(y, 2 * row, 2, -1.0, &mut f);
                let (y, c) = (&y.row(2 * row)[..2 * w], &c.row(2 * row)[..2 * w]);
                let mut values = vec![0.0f32; STATISTICS * w];
                {
                    let mut each = values.chunks_exact_mut(w);
                    let [my, yy, mf, mc, ff, fy, cf, cy] =
                        [(); STATISTICS].map(|()| each.next().unwrap_or_default());
                    for i in 0..w {
                        let (f, y) = (f[i], y[2 * i]);
                        let c = c[2 * i] - y;
                        (my[i], mf[i], mc[i]) = (y, f, c);
                        (yy[i], ff[i], fy[i], cf[i], cy[i]) = (y * y, f * f, f * y, c * f, c * y);
                    }
                }
                for (values, out) in values.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
                    blur_row(&window, values, out);
                }
            },
        )
        .blurred_down(&window);
        Plane::of(
            w,
            h,
            #[inline(always)]
            |row, out| {
                let mut each = means.row(row).chunks_exact(w);
                let [my, yy, mf, mc, ff, fy, cf, cy] =
                    [(); STATISTICS].map(|()| each.next().unwrap_or_default());
                for (i, o) in out.iter_mut().enumerate() {
                    let var_y = yy[i] - my[i] * my[i] + FLAT;
                    let cov_fy = fy[i] - mf[i] * my[i];
                    let cov_cy = cy[i] - mc[i] * my[i];
                    let var_f = ff[i] - mf[i] * mf[i] - cov_fy * cov_fy / var_y + FLAT;
                    let cov_cf = cf[i] - mc[i] * mf[i] - cov_cy * cov_fy / var_y;
                    *o = (cov_cf / var_f).clamp(0.0, 1.0);
                }
            },
        )
    }

    /// What channel `c` gains, at the half size: its low band at the shifted place less the one
    /// here, times the share that it holds.
    fn gain(&self, c: &Plane, y: &Plane) -> Plane {
        let share = self.share_held(c, y);
        let low = gaussian(LOW_SIGMA);
        let mut gain = Plane::of(
            c.w,
            c.h,
            #[inline(always)]
            |row, out| {
                let mut step = vec![0.0f32; c.w];
                self.step_row(c, row, 1, 1.0, &mut step);
                blur_row(&low, &step, out);
            },
        )
        .blurred_down(&low);
        gain.v.par_chunks_mut(c.w).enumerate().for_each(|(row, gain)| {
            compiled(
                #[inline(always)]
                || {
                    let mut of = vec![0.0f32; gain.len()];
                    share.doubled_row(row, &mut of);
                    gain.iter_mut().zip(&of).for_each(|(g, s)| *g *= s);
                },
            );
        });
        gain
    }
}

/// The values of [`Shifts::share_held`]'s least squares: `Y`, `F`, `c - Y` and their products.
const STATISTICS: usize = 8;

/// Takes the colour fringes out of `image`, the pixels of a photo of `size` from column `origin.0`
/// and row `origin.1` on (multiples of 4, as [`widen`] gives). Pixels nearer than the margin to a
/// side of the part that is not a side of the photo are not the photo's: [`cut`] them off.
/// A photo with no colour stays as it is.
pub fn correct(image: &mut DecodedImage, origin: (u32, u32), size: (u32, u32), fringe: &Fringe) {
    let (w, h, bands) = (image.width as usize, image.height as usize, usize::from(image.bands));
    if bands < 3 || w < 2 * GRID as usize || h < 2 * GRID as usize {
        return;
    }
    let [red, blue, y] = reduced(image, 2);
    let start = [(origin.0, size.0), (origin.1, size.1)]
        .map(|(o, n)| (f64::from(o) + 1.0 - 0.5 * f64::from(n)) as f32);
    let per = half_diagonal(size).powi(-2) as f32;
    // One channel after the other, and the full size only row by row: the planes hold at most
    // about 10 bytes a pixel of the part, less than its decode did.
    let gains = [(&red, &fringe.red), (&blue, &fringe.blue)].map(|(c, k)| {
        let shifted = k.iter().any(|v| *v != 0.0);
        shifted.then(|| Shifts { k: k.map(|k| k as f32), start, per }.gain(c, &y))
    });
    match &mut image.samples {
        Samples::U8(v) => {
            add_doubled(v, (w, bands), &gains, 1.0, |v, g| (i32::from(v) + g).clamp(0, 255) as u8);
        }
        Samples::U16(v) => {
            add_doubled(v, (w, bands), &gains, 257.0, |v, g| (i32::from(v) + g).clamp(0, 65535) as u16);
        }
    }
}

/// Adds the gains of red and blue, at twice their size and in steps of 1 / `level`, to the rows of
/// `w` pixels of `bands` samples.
fn add_doubled<T: Copy + Send>(
    samples: &mut [T],
    (w, bands): (usize, usize),
    gains: &[Option<Plane>; 2],
    level: f32,
    add: impl Fn(T, i32) -> T + Sync,
) {
    samples.par_chunks_mut(w * bands).enumerate().for_each(|(y, row)| {
        compiled(
            #[inline(always)]
            || {
                let (mut red, mut blue) = (vec![0.0f32; w], vec![0.0f32; w]);
                for (of, gain) in [&mut red, &mut blue].into_iter().zip(gains) {
                    let Some(gain) = gain else { continue };
                    gain.doubled_row(y, of);
                    for g in of.iter_mut() {
                        *g = (level * *g + 0.5).floor();
                    }
                }
                // What each sample of the row gains, in the row's order.
                let mut steps = vec![0i32; w * bands];
                if bands == 3 {
                    for ((s, r), b) in steps.as_chunks_mut::<3>().0.iter_mut().zip(&red).zip(&blue) {
                        *s = [*r as i32, 0, *b as i32];
                    }
                } else {
                    for ((s, r), b) in steps.chunks_exact_mut(bands).zip(&red).zip(&blue) {
                        (s[0], s[2]) = (*r as i32, *b as i32);
                    }
                }
                for (p, s) in row.iter_mut().zip(&steps) {
                    *p = add(*p, *s);
                }
            },
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lens with the shifts of a camera in a flat-port housing, about: red in, blue out.
    const LENS: Fringe = Fringe { red: [-0.0007, -0.003, -0.0012], blue: [0.002, 0.008, 0.003] };
    /// The size of the test photos, and its half diagonal.
    const SIZE: (u32, u32) = (1200, 900);
    const HALF: f64 = 750.0;

    /// A smooth hash of a lattice point, 0 to 1.
    fn noise(x: i64, y: i64) -> f64 {
        let mut v =
            (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        v = (v ^ (v >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((v ^ (v >> 32)) & 0xFFFF) as f64 / 65535.0
    }

    /// The luma of a scene of stones: patches of about `side` pixels with soft edges.
    fn stones(x: f64, y: f64, side: f64) -> f64 {
        let (gx, gy) = (x / side, y / side);
        let (x0, y0) = (gx.floor(), gy.floor());
        let ease = |t: f64| ((t - 0.5) * 4.0).clamp(-0.5, 0.5) + 0.5;
        let (fx, fy) = (ease(gx - x0), ease(gy - y0));
        let v = |i: i64, j: i64| noise(x0 as i64 + i, y0 as i64 + j);
        let (a, b) = (v(0, 0) + fx * (v(1, 0) - v(0, 0)), v(0, 1) + fx * (v(1, 1) - v(0, 1)));
        40.0 + 170.0 * (a + fy * (b - a))
    }

    /// A photo of the scene through `lens`: `tint` the contrast of red, green and blue.
    fn photo(size: (u32, u32), lens: &Fringe, tint: [f64; 3], fine: bool) -> DecodedImage {
        let half = half_diagonal(size);
        let mut v = Vec::with_capacity(3 * size.0 as usize * size.1 as usize);
        for y in 0..size.1 {
            for x in 0..size.0 {
                let d = [
                    f64::from(x) - 0.5 * f64::from(size.0) + 0.5,
                    f64::from(y) - 0.5 * f64::from(size.1) + 0.5,
                ];
                let r = d[0].hypot(d[1]).max(1e-6);
                // The same fine detail in every channel, at the luma's place.
                let grain = if fine { 24.0 * (noise(i64::from(x), i64::from(y)) - 0.5) } else { 0.0 };
                for (k, t) in [&lens.red, &[0.0; 3], &lens.blue].into_iter().zip(tint) {
                    let s = shift(k, r / half) * half;
                    let at = [0, 1].map(|a| d[a] - s * d[a] / r);
                    v.push((t * stones(at[0], at[1], 23.0) + grain).round().clamp(0.0, 255.0) as u8);
                }
            }
        }
        DecodedImage { width: size.0, height: size.1, bands: 3, samples: Samples::U8(v) }
    }

    fn bytes(i: &DecodedImage) -> &[u8] {
        match &i.samples {
            Samples::U8(v) => v,
            Samples::U16(_) => &[],
        }
    }

    /// The rms of red and blue against green about the frame's outer half.
    fn false_colour(i: &DecodedImage) -> f64 {
        let (w, h) = (i.width as usize, i.height as usize);
        let (mut sum, mut n) = (0.0, 0.0);
        for (p, v) in bytes(i).as_chunks::<3>().0.iter().enumerate() {
            let q = (p % w).abs_diff(w / 2) as f64 / w as f64 + (p / w).abs_diff(h / 2) as f64 / h as f64;
            if q > 0.4 {
                sum +=
                    (f64::from(v[0]) - f64::from(v[1])).powi(2) + (f64::from(v[2]) - f64::from(v[1])).powi(2);
                n += 2.0;
            }
        }
        (sum / n).sqrt()
    }

    /// The estimate finds the shifts of a lens from a photo, in a scene whose channels differ in
    /// contrast, and finds none where there is none: a sensor without the aberration must keep its
    /// pixels.
    #[test]
    fn the_shifts_of_a_lens_are_found_and_none_is_invented() {
        let found = fit(&measure(&photo(SIZE, &LENS, [0.8, 1.0, 0.9], true))).unwrap();
        // Against the luma, which the lens moves too: by the weights of its channels.
        let to_luma = |q: f64| 0.299 * shift(&LENS.red, q) + 0.114 * shift(&LENS.blue, q);
        for q in [0.5, 0.7, 0.9] {
            for (k, true_k) in [(&found.red, &LENS.red), (&found.blue, &LENS.blue)] {
                let (got, want) = (shift(k, q) * HALF, (shift(true_k, q) - to_luma(q)) * HALF);
                assert!((got - want).abs() < 0.3 + 0.2 * want.abs(), "at {q}: {got} px, not {want}");
            }
        }
        assert_eq!(fit(&measure(&photo(SIZE, &Fringe::default(), [0.8, 1.0, 0.9], true))), None);
    }

    /// The correction takes the fringes of a grey scene out and leaves the fine detail that every
    /// channel shares where it is (channels moved whole would double it: pxc-nwxq).
    #[test]
    fn the_fringes_go_and_the_fine_detail_stays() {
        for fine in [false, true] {
            let mut seen = photo(SIZE, &LENS, [1.0; 3], fine);
            let before = false_colour(&seen);
            correct(&mut seen, (0, 0), SIZE, &LENS);
            let after = false_colour(&seen);
            // The hardest part of an edge is above the low band and stays.
            assert!(after < 0.6 * before, "fine {fine}: {before} -> {after}");
        }
        // Detail alone, with no fringe in it: nothing moves.
        let mut same = photo(SIZE, &Fringe::default(), [1.0; 3], true);
        correct(&mut same, (0, 0), SIZE, &LENS);
        assert!(false_colour(&same) < 1.0, "{}", false_colour(&same));
    }

    /// A part of a photo gives the pixels of the whole, wherever it lies: the tasks that colour
    /// from parts must not depend on how the work is split.
    #[test]
    fn a_part_gives_the_pixels_of_the_whole() {
        let size = (1201, 903);
        let seen = photo(size, &LENS, [0.8, 1.0, 0.9], true);
        let all = Part { x0: 0, y0: 0, x1: size.0, y1: size.1 };
        let mut whole = seen.clone();
        correct(&mut whole, (0, 0), size, &LENS);
        for part in [
            Part { x0: 1003, y0: 701, x1: 1201, y1: 903 },
            Part { x0: 0, y0: 333, x1: 57, y1: 390 },
            Part { x0: 611, y0: 207, x1: 612, y1: 208 },
        ] {
            let held = widen(part, size, &LENS);
            let mut got = cut(&seen, all, held);
            correct(&mut got, (held.x0, held.y0), size, &LENS);
            assert!(cut(&got, held, part) == cut(&whole, all, part), "{part:?} from {held:?}");
        }
    }
}
