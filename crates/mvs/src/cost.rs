//! The matching cost of the propagation method ([`crate::propagate`]; dense §5.10 rows "Matching
//! cost" and "Depth and normal per pixel"): the images it reads, the patch of a map pixel, the
//! cost of one neighbour for a plane, and the combination over the neighbours.
//!
//! **Images at twice the map size.** Below the photo's size (level `L ≥ 1`) the patches are read
//! from the views one level finer ([`crate::propagate::image_level`]), so a map pixel holds 2 × 2
//! image pixels: the cost sees the texture the map size averages away, and the depth is found to
//! a finer part of a map pixel. At the photo's size the image is the map. Judged against exact
//! truth on `synthetic-ring24` (pxc-lpem; `cargo xtask scoreboard --c5`, the GPU, the joint view
//! selection), the map size had the same precision in image pixels at both sizes, so its 1/4
//! maps were twice as coarse: error 90 % 0.306 % at 1/4 (the reference 0.220 %), 0.161 % at 1/2;
//! at twice the map size (8 × 8 window, below) 0.143 % and 0.101 % (the reference 0.180 % at
//! 1/2), valid share 94.3 % at both (was 93.4 % and 93.3 %; the reference 94.3 % and 93.6 %). On
//! `phone-28` at 1/2 against the reference's mesh (one ruler) it is closer with fewer pixels:
//! far share 14.7 % against 15.3 % (the reference's maps 9.9 %), median 0.78 against 0.80 cells
//! (0.70), valid share 28.5 % against 34.6 % (19.8 %), near pixels covering 72.4 % of the mesh
//! against 78.0 % (66.5 %). The tail it removed is far ground seen at a grazing angle, where one
//! map pixel holds 1 to 3 % of the depth. Each neighbour is read from a mip pyramid of its image
//! (2 × 2 means): the
//! finest mip whose step, the image pixels of the neighbour one reference image pixel moves by,
//! is at most [`MIP_STEP`] pixels; a neighbour seen from far away or at a slant is read from a
//! coarser mip instead of being undersampled.
//!
//! **The patch** of map pixel `(x, y)`: the image pixels of a window about its centre
//! (`s (x + ½) − ½` in image pixels, `s` the image pixels of a map pixel), 8 × 8 at `s = 2` (the
//! map pixel's 4 × 4) and 5 × 5 at `s = 1`, only those of one checkerboard colour (32 or 13
//! samples): half the reads for nearly the same information, since adjacent pixels are strongly
//! correlated. The window at `s = 2` was chosen on both rulers before the joint view selection
//! (pxc-lpem): on the ring at 1/4 a 6 × 6 window (18 samples) had error 90 % 0.156 % against
//! 0.142 %, 10 × 10 0.144 %; on `phone-28` 6 × 6 lost to the map size (far share 17.9 % against
//! 16.9 %, median 0.89 against 0.83 cells), 8 × 8 won (15.9 %, 0.80). pxc-zzy4 had chosen the
//! map size on the valid share alone, before the depth was judged against truth.
//!
//! **The cost** of a plane in one neighbour: `(1 − ZNCC) / 2` of the reference samples and the
//! neighbour's, in [0, 1], plain means and deviations over the samples valid in both. The plane
//! maps the patch by an affine warp: the plane points of the centre ray and of the rays one
//! image pixel to the right and down, projected into the neighbour, give the centre and the two
//! steps. No cost when more than 60 % of the samples are not valid in both or fewer than 5 are,
//! when the plane is seen nearly edge-on from either camera, or when either set of samples is
//! flat: its deviation below [`Costs::flat`] times the camera's texture scale `c = (g_max −
//! g_min + 1)/256` in grey levels of [0, 1] (a tenth of that near the coarse prior, where the
//! prior holds the depth).
//!
//! **The combination** over the neighbours of an evaluation ([`combine`]): the 10 smallest
//! neighbour costs, the threshold `max(1.15 × best, 0.1)`, the mean of those at most the
//! threshold; those neighbours are the inliers of the pixel. A mean below 0.075 is divided by
//! the inlier count, so a well matched pixel ranks better with more neighbours that agree. A
//! pixel with no neighbour cost has no cost.
//!
//! The rules are the reference method's (facts of the reference run, D10); the code is ours.

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::{DepthView, MAX_NEIGHBOURS};

use crate::view::{GreyView, reduce};

/// A neighbour is read from the finest mip whose step is at most this many of its pixels.
pub const MIP_STEP: f64 = 1.5;

/// The largest share of patch samples that may be invalid.
const MAX_INVALID_SHARE: f64 = 0.6;
/// The fewest valid samples of a cost.
const MIN_VALID: usize = 5;
/// The combination: the best this many neighbour costs.
pub const BEST_K: usize = 10;
/// The relative threshold of the combination: max(factor × best, floor).
const RELATIVE_FACTOR: f64 = 1.15;
const RELATIVE_FLOOR: f64 = 0.1;
/// A combined mean below this is divided by the inlier count.
const BONUS_BELOW: f64 = 0.075;
/// The smallest cosine between a plane normal and a viewing ray (80°): past it the plane is
/// nearly parallel to the ray and gives no cost.
const COS_MAX_INCIDENCE: f64 = 0.173_648_177_666_930_4;

/// The mips of one image: level 0 the image, each next a 2 × 2 reduction, while both sides are
/// at least 8 pixels. Values are grey levels of [0, 1] with NaN where not valid, padded with
/// one column and one row of NaN (row stride `w + 1`), the layout of `sweep::sample`.
#[derive(Clone, Debug)]
pub struct Mips {
    pub levels: Vec<(Vec<f32>, u32, u32)>,
}

impl Mips {
    pub fn new(image: &GreyView) -> Self {
        let (mut w, mut h) = (image.view.width as usize, image.view.height as usize);
        let mut grey: Vec<f32> = image.grey.iter().map(|g| g / 255.0).collect();
        let mut mask = image.mask.clone();
        let mut levels = Vec::new();
        loop {
            levels.push((padded(&grey, &mask, w), w as u32, h as u32));
            if w / 2 < 8 || h / 2 < 8 {
                break;
            }
            (grey, mask, w, h) = reduce(&grey, &mask, w, h);
        }
        Self { levels }
    }

    /// The sizes of the mips of a view of `w × h`, with no values: for a solver that reads the
    /// images from elsewhere (the GPU's, from their [`crate::gpu::propagate::PackedView`]s).
    pub fn sizes(mut w: u32, mut h: u32) -> Self {
        let mut levels = vec![(Vec::new(), w, h)];
        while w / 2 >= 8 && h / 2 >= 8 {
            (w, h) = (w / 2, h / 2);
            levels.push((Vec::new(), w, h));
        }
        Self { levels }
    }
}

/// An image of a task as the propagation's host code reads it ([`crate::propagate::pass_a_with`]):
/// a grey view, or the same view packed for the device.
pub(crate) trait Image: Sync {
    fn view(&self) -> DepthView;
    /// The grey range of its valid pixels ([`GreyView::range`]).
    fn range(&self) -> f32;
    /// Its pixels with image data.
    fn mask(&self) -> Vec<bool>;
    /// Its mips, with their values where the solver reads them here.
    fn mips(&self) -> Mips;
}

impl Image for GreyView {
    fn view(&self) -> DepthView {
        self.view
    }

    fn range(&self) -> f32 {
        self.range
    }

    fn mask(&self) -> Vec<bool> {
        self.mask.clone()
    }

    fn mips(&self) -> Mips {
        Mips::new(self)
    }
}

/// The values of a raster with NaN where not valid, padded by one column and row of NaN.
fn padded(grey: &[f32], mask: &[bool], w: usize) -> Vec<f32> {
    let w = w.max(1);
    let mut out = Vec::with_capacity((w + 1) * (grey.len() / w + 1));
    for (row, mask) in grey.chunks_exact(w).zip(mask.chunks_exact(w)) {
        out.extend(row.iter().zip(mask).map(|(v, m)| if *m { *v } else { f32::NAN }));
        out.push(f32::NAN);
    }
    out.resize(out.len() + w + 1, f32::NAN);
    out
}

/// Bilinear sample of a padded raster: valid only when every source pixel with a weight is.
#[inline]
pub fn sample(values: &[f32], w: u32, h: u32, x: f64, y: f64) -> Option<f32> {
    if !(x >= 0.0 && y >= 0.0 && x < f64::from(w) && y < f64::from(h)) {
        return None;
    }
    let (xi, yi) = (x as i32, y as i32);
    let (fx, fy) = (x - f64::from(xi), y - f64::from(yi));
    let (need_x1, need_y1) = (fx > 1e-9, fy > 1e-9);
    let stride = w as usize + 1;
    let i = yi as usize * stride + xi as usize;
    let quad = values.get(i..i + stride + 2)?;
    let v00 = quad[0];
    let v10 = if need_x1 { quad[1] } else { v00 };
    let v01 = if need_y1 { quad[stride] } else { v00 };
    let v11 = if need_x1 && need_y1 {
        quad[stride + 1]
    } else if need_x1 {
        v10
    } else {
        v01
    };
    let (fx, fy) = (fx as f32, fy as f32);
    let top = v00 + (v10 - v00) * fx;
    let bottom = v01 + (v11 - v01) * fx;
    let g = top + (bottom - top) * fy;
    (!g.is_nan()).then_some(g)
}

/// The texture scale of an image: `(g_max − g_min + 1)/256` of its valid grey levels.
pub(crate) fn texture_scale(image: &impl Image) -> f64 {
    (f64::from(image.range()) + 1.0) / 256.0
}

/// One neighbour seen from the reference: `y = r · x_ref + t`, its image view (the finest mip)
/// and its mips.
#[derive(Debug)]
pub struct Neighbour<'a> {
    pub mips: &'a Mips,
    pub view: DepthView,
    pub r: Matrix3<f64>,
    pub t: Vector3<f64>,
    /// The texture scale of its image.
    pub scale: f64,
}

impl<'a> Neighbour<'a> {
    /// The neighbour with image view `view` (its finest mip), seen from a reference with pose
    /// `reference`.
    pub fn new(reference: &DepthView, view: DepthView, mips: &'a Mips, scale: f64) -> Self {
        let rr = reference.pose.rotation.to_rotation_matrix().into_inner();
        let rn = view.pose.rotation.to_rotation_matrix().into_inner();
        let r = rn * rr.transpose();
        Self { mips, view, r, t: view.pose.translation - r * reference.pose.translation, scale }
    }

    #[inline]
    fn project(&self, y: &Vector3<f64>) -> Option<(f64, f64)> {
        if y.z.is_nan() || y.z <= 0.0 {
            return None;
        }
        let iz = 1.0 / y.z;
        let (px, py) = (y.x * iz, y.y * iz);
        Some((self.view.cx + self.view.fx * px + self.view.skew * py, self.view.cy + self.view.fy * py))
    }
}

/// The most samples of a patch (8 × 8, one colour).
pub const MAX_SAMPLES: usize = 32;

/// The patch of one map pixel.
#[derive(Clone, Debug)]
pub struct Patch {
    /// The window size in samples of both colours (36 or 25), for the share of invalid ones.
    pub window: usize,
    /// The valid samples: offset from the centre in image pixels, and grey value in [0, 1].
    pub n: usize,
    pub dx: [f32; MAX_SAMPLES],
    pub dy: [f32; MAX_SAMPLES],
    pub g: [f32; MAX_SAMPLES],
    /// The ray of the map pixel centre and of the image points one image pixel to the right and
    /// down of it (z = 1), reference frame.
    pub centre: Vector3<f64>,
    pub right: Vector3<f64>,
    pub down: Vector3<f64>,
    /// The deviation of the reference samples, grey levels of [0, 1].
    pub sigma: f64,
}

/// The cost rules of one reference view: its texture scale and the flat thresholds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    /// Flat: a deviation below this × the texture scale, grey levels of [0, 1].
    pub flat: f64,
    /// The same near the coarse prior.
    pub flat_prior: f64,
}

/// The patch of map pixel `(x, y)` in mip `m` of the reference image (`view` the view of that
/// mip, `s` image pixels per map pixel, 1 or 2); none when too few of its samples are valid.
pub fn patch(mips: &Mips, m: usize, view: &DepthView, s: u32, x: u32, y: u32) -> Option<Patch> {
    let (values, w, h) = mips.levels.get(m)?;
    let (w, h) = (i64::from(*w), i64::from(*h));
    // The side of the window, its first pixel and its centre, in image pixels.
    let (side, x0, y0, cx, cy) = if s >= 2 {
        (8, 2 * i64::from(x) - 3, 2 * i64::from(y) - 3, 2.0 * f64::from(x) + 0.5, 2.0 * f64::from(y) + 0.5)
    } else {
        (5, i64::from(x) - 2, i64::from(y) - 2, f64::from(x), f64::from(y))
    };
    let mut p = Patch {
        window: 0,
        n: 0,
        dx: [0.0; MAX_SAMPLES],
        dy: [0.0; MAX_SAMPLES],
        g: [0.0; MAX_SAMPLES],
        centre: view.ray(cx, cy),
        right: view.ray(cx + 1.0, cy),
        down: view.ray(cx, cy + 1.0),
        sigma: 0.0,
    };
    for j in 0..side {
        for i in 0..side {
            if (i + j) % 2 != 0 {
                continue;
            }
            p.window += 1;
            let (sx, sy) = (x0 + i, y0 + j);
            if sx < 0 || sy < 0 || sx >= w || sy >= h {
                continue;
            }
            let g = values[sy as usize * (w as usize + 1) + sx as usize];
            if g.is_nan() {
                continue;
            }
            p.dx[p.n] = (sx as f64 - cx) as f32;
            p.dy[p.n] = (sy as f64 - cy) as f32;
            p.g[p.n] = g;
            p.n += 1;
        }
    }
    if (p.window - p.n) as f64 > MAX_INVALID_SHARE * p.window as f64 || p.n < MIN_VALID {
        return None;
    }
    let n = p.n as f64;
    let mean = p.g[..p.n].iter().map(|g| f64::from(*g)).sum::<f64>() / n;
    let var = p.g[..p.n].iter().map(|g| (f64::from(*g) - mean).powi(2)).sum::<f64>() / n;
    p.sigma = var.sqrt();
    Some(p)
}

/// The cost of the plane through the point at depth `z` on the centre ray with normal `n`
/// (reference frame, facing the camera) in neighbour `nb`; `flat` the flat deviation threshold of
/// both sets of samples before the texture scales.
pub fn cost(
    patch: &Patch,
    nb: &Neighbour<'_>,
    z: f64,
    n: &Vector3<f64>,
    ref_scale: f64,
    flat: f64,
) -> Option<f64> {
    let x0 = patch.centre * z;
    let c = n.dot(&x0);
    let tr = c / n.dot(&patch.right);
    let td = c / n.dot(&patch.down);
    if !(tr.is_finite() && tr > 0.0 && td.is_finite() && td > 0.0) {
        return None;
    }
    let y0 = nb.r * x0 + nb.t;
    if y0.z.is_nan() || y0.z <= 0.0 || (nb.r * n).dot(&y0.normalize()).abs() < COS_MAX_INCIDENCE {
        return None;
    }
    let u0 = nb.project(&y0)?;
    let ur = nb.project(&(nb.r * (patch.right * tr) + nb.t))?;
    let ud = nb.project(&(nb.r * (patch.down * td) + nb.t))?;
    let (ax, ay) = (ur.0 - u0.0, ur.1 - u0.1);
    let (bx, by) = (ud.0 - u0.0, ud.1 - u0.1);
    // The mip whose step is at most MIP_STEP of its pixels.
    let mut step = (ax * ax + ay * ay).max(bx * bx + by * by).sqrt();
    let mut m = 0usize;
    while step > MIP_STEP && m + 1 < nb.mips.levels.len() {
        step *= 0.5;
        m += 1;
    }
    let (values, mw, mh) = &nb.mips.levels[m];
    let k = 1.0 / f64::from(1u32 << m);
    let (mut sr, mut sn, mut srr, mut snn, mut srn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut valid = 0usize;
    for i in 0..patch.n {
        let (dx, dy) = (f64::from(patch.dx[i]), f64::from(patch.dy[i]));
        let u = u0.0 + dx * ax + dy * bx;
        let v = u0.1 + dx * ay + dy * by;
        let Some(g) = sample(values, *mw, *mh, (u + 0.5) * k - 0.5, (v + 0.5) * k - 0.5) else { continue };
        let (r, g) = (f64::from(patch.g[i]), f64::from(g));
        valid += 1;
        sr += r;
        sn += g;
        srr += r * r;
        snn += g * g;
        srn += r * g;
    }
    if (patch.window - valid) as f64 > MAX_INVALID_SHARE * patch.window as f64 || valid < MIN_VALID {
        return None;
    }
    let nv = valid as f64;
    let (mr, mn) = (sr / nv, sn / nv);
    let var_r = (srr / nv - mr * mr).max(0.0);
    let var_n = (snn / nv - mn * mn).max(0.0);
    if var_r.sqrt() < flat * ref_scale || var_n.sqrt() < flat * nb.scale {
        return None;
    }
    let ncc = ((srn / nv - mr * mn) / (var_r * var_n).sqrt()).clamp(-1.0, 1.0);
    Some((1.0 - ncc) / 2.0)
}

/// The combined cost of the neighbour costs of one evaluation, and its inliers (bit i:
/// neighbour i); none when no neighbour gave a cost.
pub fn combine(costs: &[Option<f64>; MAX_NEIGHBOURS]) -> Option<(f64, u16)> {
    let mut all = [(0.0f64, 0usize); MAX_NEIGHBOURS];
    let mut n = 0;
    for (i, c) in costs.iter().enumerate() {
        if let Some(c) = c {
            all[n] = (*c, i);
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let all = &mut all[..n];
    all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let threshold = (RELATIVE_FACTOR * all[0].0).max(RELATIVE_FLOOR);
    let (mut sum, mut count, mut inliers) = (0.0, 0u32, 0u16);
    for (c, i) in all.iter().take(BEST_K) {
        if *c <= threshold {
            sum += c;
            count += 1;
            inliers |= 1 << i;
        }
    }
    let mut mean = sum / f64::from(count);
    if mean < BONUS_BELOW {
        mean /= f64::from(count);
    }
    Some((mean, inliers))
}

/// The neighbours evaluated in pass `k` of a level (bit i: list position i): the first three
/// always, the others one in four, in turn; all of them when `all`.
pub fn evaluated(k: u32, planned: usize, all: bool) -> u16 {
    let mut bits = 0u16;
    for i in 0..planned.min(MAX_NEIGHBOURS) {
        if all || i < 3 || (i - 3) % 4 == (k % 4) as usize {
            bits |= 1 << i;
        }
    }
    bits
}

/// The factor of the coarse prior on a cost at depth `z`: `1 − 0.25 (1 − |z − prior| / 3 tol)`
/// within three tolerances of the prior, 1 elsewhere or without a prior.
#[inline]
pub fn prior_factor(z: f64, prior: f64, tol: f64) -> f64 {
    if prior > 0.0 && tol > 0.0 {
        let d = (z - prior).abs() / (3.0 * tol);
        if d < 1.0 {
            return 1.0 - 0.25 * (1.0 - d);
        }
    }
    1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The combination: the mean of the costs within max(1.15 × best, 0.1) among the best 10,
    /// those are the inliers, and a mean below 0.075 is divided by their count.
    #[test]
    fn the_combination_keeps_the_costs_near_the_best_and_rewards_agreement() {
        let mut c = [None; MAX_NEIGHBOURS];
        c[0] = Some(0.30);
        c[2] = Some(0.20);
        c[5] = Some(0.22);
        // Threshold 0.23: neighbours 2 and 5.
        let (cost, inl) = combine(&c).unwrap_or_default();
        assert!((cost - 0.21).abs() < 1e-12 && inl == 0b100100, "{cost} {inl:b}");
        let mut c = [None; MAX_NEIGHBOURS];
        c[1] = Some(0.04);
        c[3] = Some(0.08);
        c[4] = Some(0.11);
        // Threshold 0.1 (the floor): neighbours 1 and 3, mean 0.06 < 0.075, halved.
        let (cost, inl) = combine(&c).unwrap_or_default();
        assert!((cost - 0.03).abs() < 1e-12 && inl == 0b1010, "{cost} {inl:b}");
        assert_eq!(combine(&[None; MAX_NEIGHBOURS]), None);
    }

    #[test]
    fn the_neighbour_subsets_take_the_first_three_and_every_fourth_in_turn() {
        assert_eq!(evaluated(0, 12, false), 0b1000_1000_1111);
        assert_eq!(evaluated(1, 12, false), 0b1_0001_0111);
        assert_eq!(evaluated(3, 5, false), 0b111);
        assert_eq!(evaluated(3, 5, true), 0b11111);
    }
}
