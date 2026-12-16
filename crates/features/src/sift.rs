//! The SIFT detector and descriptor of the first version, CPU (plans/fv/sparse.md §5.2 rows
//! "Detector and descriptor" and "Detector values"), written from the papers: Lowe 2004
//! ("Distinctive image features from scale-invariant keypoints") for the scale space, the
//! extrema, their refinement, the contrast and edge tests, the orientation histogram, and the
//! 4 × 4 × 8 descriptor; Arandjelović and Zisserman 2012 ("Three things everyone should know
//! to improve object retrieval") for RootSIFT.
//!
//! The stated values (versioned with the kernel, [`KERNEL_VERSION`]):
//!
//! | Value | Here |
//! | --- | --- |
//! | Start level | the detection size, a step setting ([`crate::DetectionSize`]: double, full, 1/2, 1/4, 1/8; default 1/2, owner 2026-12-07, pxc-gbl): [`Settings::reduction`] times the mean of each 2 × 2 block of the grey image (an odd last row or column is dropped), never a point-sampled image; double size interpolates linearly and assumes a camera blur of 2 × 0.5 px (Lowe 2004 §3.3) |
//! | Scales per octave, base σ, assumed camera blur | 3, 1.6, 0.5 |
//! | Octave count | until the short side of the next octave is below [`Settings::min_octave_size`] = 32 px |
//! | Gaussian filter | separable, radius ⌈4σ⌉, weights normalised to 1, borders replicated |
//! | Next octave | every second pixel of the level with σ = 2 σ₀ (pixel centres stay on full-image pixel centres) |
//! | Extremum | strictly above or below its 26 neighbours in the difference of Gaussians, after a pre-test \|D\| ≥ 0.5 × contrast |
//! | Refinement | at most 5 quadratic steps; offsets above 0.5 move the sample point; a point that does not settle (it leaves the octave's scales or interior, a singular step, or no settling in 5 steps) keeps its first step's estimate when every offset of that step is at most 1 and it passes the edge test, else it is dropped (the one-step rule of FE-044 as a fallback; pxc-ekec: +16 % key points at 1/4) |
//! | Contrast | none: threshold 0, as the reference app; the per-image feature limit keeps the strongest responses (sparse §5.2 "Detector values", measured in pxc-jm3) |
//! | Edge | tr² ÷ det < (r + 1)² ÷ r with r = 10, det > 0 |
//! | Border margin | [`Settings::margin_sigmas`] = 3 × σ and one pixel more inside the octave image; orientation and descriptor samples outside the image are skipped (pxc-ekec: the whole rotated descriptor window, 10.6 σ, lost a sixth of the key points at 1/4) |
//! | Orientation | 36 bins, Gaussian weight σ_w = 1.5 σ, radius 3 σ_w, six circular [1, 1, 1] ÷ 3 smoothings; a key point for each local peak ≥ 0.8 × the highest, refined by a parabola |
//! | Descriptor | 4 × 4 cells of 8 orientations, cell width 3σ, Gaussian weight σ = 2 cells, trilinear interpolation; L2 normalisation, clip at 0.2, L2 normalisation |
//! | RootSIFT, 8 bit | L1 normalisation and square root, then round(512 v) capped at 255 |
//! | Mask (sparse §5.2 row "Masks") | excluded pixels never filled; their taint follows every reduction, interpolation, blur and downsampling (the module `taint`); a key point is dropped when a sample of its extremum test or refinement is tainted, its centre pixel is excluded, or more than [`MAX_INVALID_SUPPORT`] of its descriptor support has invalid gradients (weight zero in the orientation histogram and the descriptor) |
//!
//! A key point's position is the refined extremum in full-image pixels: with the reduction k
//! and the octave o, x = x_o · 2^(o+k) + (2^k − 1) ÷ 2 for k ≥ 1 (the centre of the 2^k × 2^k
//! block of a reduced pixel), x_o · 2^(o+k) for k ≤ 0, its size the scale-space σ × 2^(o+k), its response \|D(x̂)\|. Key points of one
//! extremum with other orientations share its location id. The order of key points is the
//! scan order (octave, scale, row, column), then orientation peaks by bin: it depends on the
//! image only (D24).

use std::collections::HashSet;
use std::f32::consts::{PI, SQRT_2};

use parallaxcraft_artifact::matches::{DESCRIPTOR_LEN, KeyPoint};

use crate::grey::{GreyImage, pixel_index};
use crate::taint::{OctaveTaint, Taint};

/// The kernel id of the CPU detector (plans/fv/platform.md §3.6).
pub const KERNEL_ID: &str = "c2.features.sift";
/// Its version: the method, its stated values, and the meaning of the output.
pub const KERNEL_VERSION: u32 = 4;

/// The stated values of the detector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The detection size as a count of 2 × 2 mean reductions of the full image: −1 double
    /// (linear interpolation), 0 full, 1 half, 2 quarter, 3 eighth size.
    pub reduction: i32,
    pub scales_per_octave: usize,
    pub base_sigma: f32,
    pub camera_blur: f32,
    pub contrast: f32,
    pub prefilter: f32,
    pub edge_ratio: f32,
    pub min_octave_size: usize,
    /// The border margin of a key point in octave pixels: this × its σ, and one pixel more.
    pub margin_sigmas: f32,
    pub kernel_radius_sigmas: f32,
    pub refine_steps: u32,
    pub orientation_bins: usize,
    pub orientation_peak: f32,
    pub orientation_sigma: f32,
    pub orientation_smoothing: u32,
    pub magnification: f32,
    pub clip: f32,
    pub quantisation: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            reduction: 1,
            scales_per_octave: 3,
            base_sigma: 1.6,
            camera_blur: 0.5,
            contrast: 0.0,
            prefilter: 0.5,
            edge_ratio: 10.0,
            min_octave_size: 32,
            margin_sigmas: 3.0,
            kernel_radius_sigmas: 4.0,
            refine_steps: 5,
            orientation_bins: 36,
            orientation_peak: 0.8,
            orientation_sigma: 1.5,
            orientation_smoothing: 6,
            magnification: 3.0,
            clip: 0.2,
            quantisation: 512.0,
        }
    }
}

pub(crate) const DESCRIPTOR_CELLS: usize = 4;
pub(crate) const DESCRIPTOR_BINS: usize = 8;

/// A detected key point with its descriptor, before the limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub point: KeyPoint,
    pub descriptor: [u8; DESCRIPTOR_LEN],
}

/// Where a descriptor is computed: the Gaussian level, the position and σ in octave pixels.
struct Site {
    level: usize,
    xo: f32,
    yo: f32,
    sigma_o: f32,
    orientation: f32,
}

/// A refined extremum: position and scale index in octave units, D(x̂), and the integer
/// sample point it settled at.
pub(crate) struct Refined {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) scale: f32,
    pub(crate) value: f32,
    pub(crate) at: (usize, usize, usize),
}

/// One octave: its Gaussian levels, `levels[i]` with σ₀ · 2^(i/s) in octave pixels.
struct Octave {
    w: usize,
    h: usize,
    levels: Vec<Vec<f32>>,
}

impl Octave {
    #[inline]
    fn at(&self, level: usize, x: usize, y: usize) -> f32 {
        self.levels[level][y * self.w + x]
    }

    #[inline]
    fn dog(&self, i: usize, x: usize, y: usize) -> f32 {
        self.at(i + 1, x, y) - self.at(i, x, y)
    }

    #[inline]
    fn gradient(&self, level: usize, x: usize, y: usize) -> (f32, f32) {
        let l = &self.levels[level];
        let w = self.w;
        (l[y * w + x + 1] - l[y * w + x - 1], l[(y + 1) * w + x] - l[(y - 1) * w + x])
    }
}

/// The radius in samples of the Gaussian filter of `sigma`: ⌈k σ⌉, at least 1.
pub(crate) fn kernel_radius(sigma: f32, radius_sigmas: f32) -> usize {
    (radius_sigmas * sigma).ceil().max(1.0) as usize
}

pub(crate) fn gaussian_kernel(sigma: f32, radius_sigmas: f32) -> Vec<f32> {
    let r = kernel_radius(sigma, radius_sigmas);
    let mut k: Vec<f32> = (0..=2 * r)
        .map(|i| {
            let d = i as f32 - r as f32;
            (-(d * d) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// A separable Gaussian blur with replicated borders: vertical, then horizontal, each sum in
/// ascending tap order.
fn blur(src: &[f32], w: usize, h: usize, sigma: f32, radius_sigmas: f32) -> Vec<f32> {
    let k = gaussian_kernel(sigma, radius_sigmas);
    let r = k.len() / 2;
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        let out = &mut tmp[y * w..(y + 1) * w];
        for (t, weight) in k.iter().enumerate() {
            let sy = (y + t).saturating_sub(r).min(h - 1);
            let row = &src[sy * w..(sy + 1) * w];
            for (o, s) in out.iter_mut().zip(row) {
                *o += weight * s;
            }
        }
    }
    let mut out = vec![0f32; w * h];
    let mut padded = vec![0f32; w + 2 * r];
    for y in 0..h {
        let row = &tmp[y * w..(y + 1) * w];
        for (i, p) in padded.iter_mut().enumerate() {
            *p = row[i.saturating_sub(r).min(w - 1)];
        }
        let o = &mut out[y * w..(y + 1) * w];
        for (t, weight) in k.iter().enumerate() {
            for (v, s) in o.iter_mut().zip(&padded[t..t + w]) {
                *v += weight * s;
            }
        }
    }
    out
}

/// Double size by linear interpolation (Lowe 2004 §3.3): sample 2i of the result is pixel i,
/// so a (2w − 1) × (2h − 1) image with full-image position x ÷ 2.
fn double(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (2 * w - 1, 2 * h - 1);
    let mut wide = Vec::with_capacity(nw * h);
    for row in src.chunks_exact(w) {
        for x in 0..w {
            wide.push(row[x]);
            if x + 1 < w {
                wide.push(0.5 * (row[x] + row[x + 1]));
            }
        }
    }
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..h {
        out.extend_from_slice(&wide[y * nw..(y + 1) * nw]);
        if y + 1 < h {
            out.extend((0..nw).map(|x| 0.5 * (wide[y * nw + x] + wide[(y + 1) * nw + x])));
        }
    }
    (out, nw, nh)
}

// Half size by the mean of each 2 × 2 block, an odd last row or column dropped: the one
// reduction of `parallaxcraft-image` (the same sums in the same order as before, so the same
// feature bytes).
use parallaxcraft_image::reduce::halve;

fn downsample(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = Vec::with_capacity(nw * nh);
    for y in (0..h).step_by(2) {
        out.extend(src[y * w..(y + 1) * w].iter().step_by(2));
    }
    (out, nw, nh)
}

/// The scale space of an image, one octave at a time.
struct Pyramid<'a> {
    settings: &'a Settings,
    /// The σ of level i relative to the octave sampling.
    sigmas: Vec<f32>,
}

impl Pyramid<'_> {
    /// The σ of the blur from level i − 1 to level i.
    fn increment(&self, i: usize) -> f32 {
        (self.sigmas[i].powi(2) - self.sigmas[i - 1].powi(2)).sqrt()
    }

    fn octave(&self, base: Vec<f32>, w: usize, h: usize) -> Octave {
        let s = self.settings;
        let mut levels = vec![base];
        for i in 1..self.sigmas.len() {
            let next = blur(&levels[i - 1], w, h, self.increment(i), s.kernel_radius_sigmas);
            levels.push(next);
        }
        Octave { w, h, levels }
    }

    /// The taint of the levels of an octave whose base has the taint `base`: each level's blur
    /// dilates it by that blur's kernel radius.
    fn octave_taint(&self, base: Taint) -> OctaveTaint {
        let s = self.settings;
        let mut levels = vec![base];
        for i in 1..self.sigmas.len() {
            let next = levels[i - 1].dilate(kernel_radius(self.increment(i), s.kernel_radius_sigmas));
            levels.push(next);
        }
        OctaveTaint { levels }
    }
}

fn is_extremum(o: &Octave, i: usize, x: usize, y: usize, v: f32) -> bool {
    let maximum = v > 0.0;
    for di in 0..3 {
        for dy in 0..3 {
            for dx in 0..3 {
                if di == 1 && dy == 1 && dx == 1 {
                    continue;
                }
                let n = o.dog(i + di - 1, x + dx - 1, y + dy - 1);
                if (maximum && n >= v) || (!maximum && n <= v) {
                    return false;
                }
            }
        }
    }
    true
}

/// The quadratic refinement of an extremum. A point that settles is kept when it passes the edge
/// test; one that does not settle inside the octave keeps its first step's estimate when every
/// offset of that step is at most 1 and it passes the edge test; else `None`. With a `taint`, a
/// step that would read a tainted sample ends the refinement as one that does not settle (each
/// step checks the samples it reads before it reads them, and where they lie follows from samples
/// already checked, so the outcome never depends on an excluded pixel).
fn refine(
    o: &Octave,
    s: &Settings,
    taint: Option<&OctaveTaint>,
    mut i: usize,
    mut x: usize,
    mut y: usize,
) -> Option<Refined> {
    let last = s.scales_per_octave;
    let r = f64::from(s.edge_ratio);
    let edge_passes = |dxx: f64, dyy: f64, dxy: f64| {
        let (tr, det) = (dxx + dyy, dxx * dyy - dxy * dxy);
        det > 0.0 && tr * tr * r < (r + 1.0) * (r + 1.0) * det
    };
    let mut first: Option<Refined> = None;
    for step in 0..s.refine_steps {
        if taint.is_some_and(|t| t.step(i, x, y)) {
            return first;
        }
        let d = |di: isize, dx: isize, dy: isize| -> f64 {
            f64::from(o.dog(
                (i as isize + di) as usize,
                (x as isize + dx) as usize,
                (y as isize + dy) as usize,
            ))
        };
        let v = d(0, 0, 0);
        let g = [
            (d(0, 1, 0) - d(0, -1, 0)) / 2.0,
            (d(0, 0, 1) - d(0, 0, -1)) / 2.0,
            (d(1, 0, 0) - d(-1, 0, 0)) / 2.0,
        ];
        let dxx = d(0, 1, 0) + d(0, -1, 0) - 2.0 * v;
        let dyy = d(0, 0, 1) + d(0, 0, -1) - 2.0 * v;
        let dss = d(1, 0, 0) + d(-1, 0, 0) - 2.0 * v;
        let dxy = (d(0, 1, 1) - d(0, -1, 1) - d(0, 1, -1) + d(0, -1, -1)) / 4.0;
        let dxs = (d(1, 1, 0) - d(1, -1, 0) - d(-1, 1, 0) + d(-1, -1, 0)) / 4.0;
        let dys = (d(1, 0, 1) - d(1, 0, -1) - d(-1, 0, 1) + d(-1, 0, -1)) / 4.0;
        let hm = [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]];
        let Some(off) = solve3(&hm, &[-g[0], -g[1], -g[2]]) else { return first };
        let estimate = || Refined {
            x: (x as f64 + off[0]) as f32,
            y: (y as f64 + off[1]) as f32,
            scale: (i as f64 + off[2]) as f32,
            value: (v + 0.5 * (g[0] * off[0] + g[1] * off[1] + g[2] * off[2])) as f32,
            at: (i, x, y),
        };
        if off.iter().all(|v| v.abs() <= 0.5) {
            return edge_passes(dxx, dyy, dxy).then(estimate);
        }
        if step == 0 && off.iter().all(|v| v.abs() <= 1.0) && edge_passes(dxx, dyy, dxy) {
            first = Some(estimate());
        }
        let moved = |v: usize, o: f64| -> Option<usize> {
            let n = v as f64 + o.round();
            (n >= 0.0).then_some(n as usize)
        };
        let (Some(ni), Some(nx), Some(ny)) = (moved(i, off[2]), moved(x, off[0]), moved(y, off[1])) else {
            return first;
        };
        if ni < 1 || ni > last || nx < 1 || nx + 1 >= o.w || ny < 1 || ny + 1 >= o.h {
            return first;
        }
        (i, x, y) = (ni, nx, ny);
    }
    first
}

/// Solves the symmetric 3 × 3 system by Gaussian elimination with partial pivoting.
fn solve3(a: &[[f64; 3]; 3], b: &[f64; 3]) -> Option<[f64; 3]> {
    let mut m = [
        [a[0][0], a[0][1], a[0][2], b[0]],
        [a[1][0], a[1][1], a[1][2], b[1]],
        [a[2][0], a[2][1], a[2][2], b[2]],
    ];
    let scale = a.iter().flatten().fold(0.0f64, |s, v| s.max(v.abs()));
    if scale.is_nan() || scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    for c in 0..3 {
        let p = (c..3).max_by(|&r1, &r2| m[r1][c].abs().total_cmp(&m[r2][c].abs()))?;
        if m[p][c].abs() <= 1e-12 * scale {
            return None;
        }
        m.swap(c, p);
        for r in c + 1..3 {
            let f = m[r][c] / m[c][c];
            for k in c..4 {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    let mut x = [0.0; 3];
    for c in (0..3).rev() {
        let mut v = m[c][3];
        for k in c + 1..3 {
            v -= m[c][k] * x[k];
        }
        x[c] = v / m[c][c];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn angle_of(gx: f32, gy: f32) -> f32 {
    let a = gy.atan2(gx);
    if a < 0.0 { a + 2.0 * PI } else { a }
}

pub(crate) fn descriptor_radius(s: &Settings, sigma_o: f32) -> f32 {
    s.magnification * sigma_o * SQRT_2 * (DESCRIPTOR_CELLS as f32 + 1.0) * 0.5
}

/// The orientations of a key point: the refined angles of the histogram peaks, by bin. With a
/// `taint`, an invalid gradient ([`OctaveTaint::gradient`]) has weight zero.
fn orientations(
    o: &Octave,
    s: &Settings,
    taint: Option<&OctaveTaint>,
    level: usize,
    xo: f32,
    yo: f32,
    sigma_o: f32,
) -> Vec<f32> {
    let bins = s.orientation_bins;
    let mut hist = vec![0f32; bins];
    let sw = s.orientation_sigma * sigma_o;
    let r = (3.0 * sw).round() as isize;
    let (xi, yi) = (xo.round() as isize, yo.round() as isize);
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy > r * r {
                continue;
            }
            let (px, py) = (xi + dx, yi + dy);
            if px < 1 || py < 1 || px as usize + 1 >= o.w || py as usize + 1 >= o.h {
                continue;
            }
            if taint.is_some_and(|t| t.gradient(level, px as usize, py as usize)) {
                continue;
            }
            let (gx, gy) = o.gradient(level, px as usize, py as usize);
            let (ox, oy) = (px as f32 - xo, py as f32 - yo);
            let weight = (-(ox * ox + oy * oy) / (2.0 * sw * sw)).exp();
            let bin = ((angle_of(gx, gy) * bins as f32 / (2.0 * PI)) as usize).min(bins - 1);
            hist[bin] += weight * (gx * gx + gy * gy).sqrt();
        }
    }
    for _ in 0..s.orientation_smoothing {
        let prev = hist.clone();
        for b in 0..bins {
            hist[b] = (prev[(b + bins - 1) % bins] + prev[b] + prev[(b + 1) % bins]) / 3.0;
        }
    }
    let top = hist.iter().fold(0f32, |m, v| m.max(*v));
    let mut out = Vec::new();
    if top.is_nan() || top <= 0.0 {
        return out;
    }
    for b in 0..bins {
        let (l, c, rr) = (hist[(b + bins - 1) % bins], hist[b], hist[(b + 1) % bins]);
        if c > l && c > rr && c >= s.orientation_peak * top {
            let denom = l - 2.0 * c + rr;
            let p = if denom != 0.0 { 0.5 * (l - rr) / denom } else { 0.0 };
            let mut a = (b as f32 + 0.5 + p) * 2.0 * PI / bins as f32;
            if a >= 2.0 * PI {
                a -= 2.0 * PI;
            }
            if a < 0.0 {
                a += 2.0 * PI;
            }
            out.push(a);
        }
    }
    out
}

/// The samples of a descriptor's support: those inside its window (the 4 × 4 cells and their
/// half-cell interpolation border, rotated), and of those the invalid gradients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Support {
    samples: u32,
    invalid: u32,
}

impl Support {
    /// The share of invalid samples (0 for an empty support).
    fn invalid_share(self) -> f32 {
        if self.samples == 0 { 0.0 } else { self.invalid as f32 / self.samples as f32 }
    }
}

/// The unrounded RootSIFT descriptor of a key point (L1 normalised, square root: unit L2 norm)
/// and its support. With a `taint`, an invalid gradient has weight zero.
fn descriptor(
    o: &Octave,
    s: &Settings,
    taint: Option<&OctaveTaint>,
    c: &Site,
) -> ([f32; DESCRIPTOR_LEN], Support) {
    let d = DESCRIPTOR_CELLS as f32;
    let n = DESCRIPTOR_BINS;
    let hw = s.magnification * c.sigma_o;
    let radius = descriptor_radius(s, c.sigma_o).round() as isize;
    let theta = c.orientation;
    let (cos, sin) = (theta.cos(), theta.sin());
    let (xi, yi) = (c.xo.round() as isize, c.yo.round() as isize);
    let mut hist = [0f32; DESCRIPTOR_LEN];
    let mut support = Support::default();
    let weight_sigma = 0.5 * d;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let (px, py) = (xi + dx, yi + dy);
            if px < 1 || py < 1 || px as usize + 1 >= o.w || py as usize + 1 >= o.h {
                continue;
            }
            let (ox, oy) = (px as f32 - c.xo, py as f32 - c.yo);
            let rx = (cos * ox + sin * oy) / hw;
            let ry = (-sin * ox + cos * oy) / hw;
            let rbin = ry + d / 2.0 - 0.5;
            let cbin = rx + d / 2.0 - 0.5;
            if rbin <= -1.0 || rbin >= d || cbin <= -1.0 || cbin >= d {
                continue;
            }
            support.samples += 1;
            if taint.is_some_and(|t| t.gradient(c.level, px as usize, py as usize)) {
                support.invalid += 1;
                continue;
            }
            let (gx, gy) = o.gradient(c.level, px as usize, py as usize);
            let magnitude = (gx * gx + gy * gy).sqrt();
            let mut angle = angle_of(gx, gy) - theta;
            if angle < 0.0 {
                angle += 2.0 * PI;
            }
            if angle >= 2.0 * PI {
                angle -= 2.0 * PI;
            }
            let obin = angle * n as f32 / (2.0 * PI);
            let weight = (-(rx * rx + ry * ry) / (2.0 * weight_sigma * weight_sigma)).exp();
            let v = magnitude * weight;
            let (r0, c0, o0) = (floor_small(rbin), floor_small(cbin), floor_small(obin));
            let (fr, fc, fo) = (rbin - r0, cbin - c0, obin - o0);
            // The bins as integers: r0 and c0 in −1..d, o0 in 0..=n (the range checks above).
            let (ri0, ci0, oi0) = (r0 as isize, c0 as isize, o0 as usize);
            let cells = DESCRIPTOR_CELLS as isize;
            for (ri, wr) in [(ri0, 1.0 - fr), (ri0 + 1, fr)] {
                if ri < 0 || ri >= cells {
                    continue;
                }
                for (ci, wc) in [(ci0, 1.0 - fc), (ci0 + 1, fc)] {
                    if ci < 0 || ci >= cells {
                        continue;
                    }
                    let cell = (ri as usize * DESCRIPTOR_CELLS + ci as usize) * n;
                    for (oi, wo) in [(oi0, 1.0 - fo), (oi0 + 1, fo)] {
                        hist[cell + oi % n] += v * wr * wc * wo;
                    }
                }
            }
        }
    }
    let norm = hist.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut hist {
            *v = (*v / norm).min(s.clip);
        }
        let norm = hist.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut hist {
                *v /= norm;
            }
        }
    }
    let l1: f32 = hist.iter().sum();
    let mut out = [0f32; DESCRIPTOR_LEN];
    if l1 > 0.0 {
        for (o, v) in out.iter_mut().zip(hist) {
            *o = (v / l1).sqrt();
        }
    }
    (out, support)
}

/// The 8-bit form of an unrounded RootSIFT descriptor: round(512 v), capped at 255.
fn quantise(s: &Settings, v: &[f32; DESCRIPTOR_LEN]) -> [u8; DESCRIPTOR_LEN] {
    std::array::from_fn(|i| (v[i] * s.quantisation).round().min(255.0) as u8)
}

/// `x.floor()` for |x| < 2³¹ by truncation: `f32::floor` is a library call on the baseline
/// x86-64 target, three times per window pixel of a descriptor (pxc-0fy). Equal to it, also for
/// −0.0 and NaN, so the descriptor bytes do not change.
#[inline]
fn floor_small(x: f32) -> f32 {
    let t = x as i32 as f32;
    if t > x {
        t - 1.0
    } else if t < x {
        t
    } else {
        x
    }
}

/// What the scan keeps of a refined extremum: `None` when it is below the contrast, when an
/// earlier extremum of the octave (in scan order) settled at the same sample point (`seen`),
/// or when it lies within [`Settings::margin_sigmas`] × σ + 1 of the `w` × `h` octave's border
/// (window samples outside the octave are skipped); else its σ in octave pixels and
/// its Gaussian level. Shared by the CPU kernel and the GPU path, which runs it on the CPU.
pub(crate) fn place(
    s: &Settings,
    w: usize,
    h: usize,
    r: &Refined,
    seen: &mut HashSet<(usize, usize, usize)>,
) -> Option<(f32, usize)> {
    if r.value.abs() < s.contrast || !seen.insert(r.at) {
        return None;
    }
    let sigma_o = s.base_sigma * 2f32.powf(r.scale / s.scales_per_octave as f32);
    let margin = s.margin_sigmas * sigma_o + 1.0;
    let (xo, yo) = (r.x, r.y);
    if xo < margin || yo < margin || xo > (w - 1) as f32 - margin || yo > (h - 1) as f32 - margin {
        return None;
    }
    let level = (r.scale.round() as usize).clamp(1, s.scales_per_octave);
    Some((sigma_o, level))
}

/// The key point of a refined extremum in full-image pixels: `factor` full-image pixels per
/// octave pixel, `offset` the position of octave pixel 0. Its colour is set when it is kept.
pub(crate) fn keypoint(
    r: &Refined,
    sigma_o: f32,
    orientation: f32,
    location: u32,
    factor: f32,
    offset: f32,
) -> KeyPoint {
    KeyPoint {
        x: r.x * factor + offset,
        y: r.y * factor + offset,
        sigma: sigma_o * factor,
        response: r.value.abs(),
        orientation,
        location,
        colour: [0; 3],
    }
}

/// The largest share of invalid gradient samples in a key point's descriptor support: a key
/// point with more is dropped (plans/fv/sparse.md §5.2 row "Masks", Proposal: 50 %).
pub const MAX_INVALID_SUPPORT: f32 = 0.5;

/// The unrounded form of a candidate's descriptor and the share of invalid gradient samples in
/// its support, for the tests of the 8-bit form and of the mask rules.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unrounded {
    pub descriptor: [f32; DESCRIPTOR_LEN],
    pub invalid_support: f32,
}

/// The detection of one image: the key points with their descriptors, before the limit. Each
/// octave describes its own key points before the next octave is made, so at most one octave
/// is in memory.
#[derive(Debug)]
pub struct Detector {
    candidates: Vec<Candidate>,
    /// Per candidate when asked for ([`Detector::run_with`]), else empty.
    unrounded: Vec<Unrounded>,
}

impl Detector {
    /// Detects and describes the key points of a grey image (a cancel check between octaves
    /// and between scales: `cancelled` gives `None`).
    pub fn run(image: &GreyImage, settings: &Settings, cancelled: &dyn Fn() -> bool) -> Option<Self> {
        Self::run_with(image, settings, None, false, cancelled)
    }

    /// [`Detector::run`] with the excluded pixels of the image's grid (`excluded`, the full
    /// image's taint: plans/fv/sparse.md §5.2 row "Masks"), and with the unrounded descriptors
    /// kept when `unrounded`. The excluded pixels are never filled; their taint goes through the
    /// same reduction, interpolation, blurs and downsampling as the image ([`crate::taint`]). A
    /// key point is dropped when a sample of its 3 × 3 × 3 extremum test or of a refinement step
    /// (the subpixel and edge tests) is tainted, when the full-image pixel under its centre is
    /// excluded, or when more than [`MAX_INVALID_SUPPORT`] of its descriptor support samples
    /// have an invalid gradient; an invalid gradient has weight zero in the orientation
    /// histogram and the descriptor. With no `excluded`, no taint is made and these rules drop
    /// nothing: the arithmetic and its order are those of the plain detector.
    pub(crate) fn run_with(
        image: &GreyImage,
        settings: &Settings,
        excluded: Option<&Taint>,
        unrounded: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Option<Self> {
        let s = settings;
        let count = s.scales_per_octave + 3;
        let sigmas: Vec<f32> =
            (0..count).map(|i| s.base_sigma * 2f32.powf(i as f32 / s.scales_per_octave as f32)).collect();
        let pyramid = Pyramid { settings: s, sigmas };
        let mut detector = Detector { candidates: Vec::new(), unrounded: Vec::new() };
        let (mut w, mut h) = (image.width, image.height);
        let mut reduced: Option<Vec<f32>> = None;
        let mut taint: Option<Taint> = excluded.cloned();
        let mut camera_blur = s.camera_blur;
        if s.reduction < 0 {
            if w < 2 || h < 2 {
                return Some(detector);
            }
            let (next, nw, nh) = double(&image.data, w, h);
            (reduced, w, h) = (Some(next), nw, nh);
            taint = taint.map(|t| t.double());
            camera_blur *= 2.0;
        }
        for _ in 0..s.reduction.max(0) {
            if w < 6 || h < 6 {
                return Some(detector);
            }
            let (next, nw, nh) = halve(reduced.as_deref().unwrap_or(&image.data), w, h);
            (reduced, w, h) = (Some(next), nw, nh);
            taint = taint.map(|t| t.halve());
        }
        if w < 3 || h < 3 {
            return Some(detector);
        }
        let first = (s.base_sigma * s.base_sigma - camera_blur * camera_blur).max(0.01).sqrt();
        let mut base = blur(reduced.as_deref().unwrap_or(&image.data), w, h, first, s.kernel_radius_sigmas);
        let mut base_taint = taint.map(|t| t.dilate(kernel_radius(first, s.kernel_radius_sigmas)));
        drop(reduced);
        // Full-image pixels per detection pixel, and where detection pixel 0 is.
        let reduction = 2f32.powi(s.reduction);
        let offset = if s.reduction > 0 { (reduction - 1.0) * 0.5 } else { 0.0 };
        let mut location = 0u32;
        let mut octave_index = 0usize;
        loop {
            if cancelled() {
                return None;
            }
            let octave = pyramid.octave(base, w, h);
            let octave_taint = base_taint.map(|t| pyramid.octave_taint(t));
            let ot = octave_taint.as_ref();
            let factor = (1u64 << octave_index) as f32 * reduction;
            let mut seen: HashSet<(usize, usize, usize)> = HashSet::new();
            for i in 1..=s.scales_per_octave {
                if cancelled() {
                    return None;
                }
                for y in 1..h.saturating_sub(1) {
                    for x in 1..w.saturating_sub(1) {
                        let v = octave.dog(i, x, y);
                        if v.abs() < s.prefilter * s.contrast || !is_extremum(&octave, i, x, y, v) {
                            continue;
                        }
                        if ot.is_some_and(|t| t.cube(i, x, y)) {
                            continue;
                        }
                        let Some(r) = refine(&octave, s, ot, i, x, y) else { continue };
                        let Some((sigma_o, level)) = place(s, w, h, &r, &mut seen) else { continue };
                        if let Some(full) = excluded {
                            let point = keypoint(&r, sigma_o, 0.0, 0, factor, offset);
                            let (px, py) = (pixel_index(point.x, full.w), pixel_index(point.y, full.h));
                            if full.at(px, py) {
                                continue;
                            }
                        }
                        let (xo, yo) = (r.x, r.y);
                        let angles = orientations(&octave, s, ot, level, xo, yo, sigma_o);
                        let mut described = false;
                        for orientation in angles {
                            let site = Site { level, xo, yo, sigma_o, orientation };
                            let (descriptor, support) = descriptor(&octave, s, ot, &site);
                            if ot.is_some() && support.invalid_share() > MAX_INVALID_SUPPORT {
                                continue;
                            }
                            detector.candidates.push(Candidate {
                                point: keypoint(&r, sigma_o, orientation, location, factor, offset),
                                descriptor: quantise(s, &descriptor),
                            });
                            if unrounded {
                                let invalid_support = support.invalid_share();
                                detector.unrounded.push(Unrounded { descriptor, invalid_support });
                            }
                            described = true;
                        }
                        if described {
                            location += 1;
                        }
                    }
                }
            }
            let (next, nw, nh) = downsample(&octave.levels[s.scales_per_octave], w, h);
            base_taint = octave_taint.map(|t| t.levels[s.scales_per_octave].downsample());
            drop(octave);
            if nw.min(nh) < s.min_octave_size {
                break;
            }
            (base, w, h) = (next, nw, nh);
            octave_index += 1;
        }
        Some(detector)
    }

    /// A detection of these candidates (the GPU path, which makes them on the device).
    pub(crate) fn from_candidates(candidates: Vec<Candidate>) -> Self {
        Self { candidates, unrounded: Vec::new() }
    }

    /// The candidates in detection order (feature ids before the limit).
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// The unrounded descriptor of candidate `id`, when the run kept them.
    pub(crate) fn unrounded(&self, id: usize) -> Option<Unrounded> {
        self.unrounded.get(id).copied()
    }

    /// The key points and descriptors of the candidates `kept` (ascending feature ids), with
    /// location ids made contiguous from 0 in that order, and the colour from `colour`.
    pub fn keep(
        self,
        kept: &[usize],
        colour: &dyn Fn(f32, f32) -> [u8; 3],
    ) -> Option<(Vec<KeyPoint>, Vec<[u8; DESCRIPTOR_LEN]>, u32)> {
        let mut points = Vec::with_capacity(kept.len());
        let mut descriptors = Vec::with_capacity(kept.len());
        let mut last: Option<u32> = None;
        let mut next = 0u32;
        for &id in kept {
            let c = self.candidates.get(id)?;
            if last != Some(c.point.location) {
                last = Some(c.point.location);
                next += 1;
            }
            let mut p = c.point;
            p.location = next - 1;
            p.colour = colour(p.x, p.y);
            descriptors.push(c.descriptor);
            points.push(p);
        }
        Some((points, descriptors, next))
    }
}
