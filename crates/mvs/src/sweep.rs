//! Pass A: the CPU plane sweep of the MVP depth method (dense §5.10, "MVP depth method", rows
//! "Depth and normal per pixel" and "Matching cost"; "Admissible depth").
//!
//! Per pixel of the reference view:
//!
//! 1. The admissible interval is the ray inside the work volume; the proposal interval of the
//!    plan, clipped to it, is where most hypotheses go.
//! 2. Hypotheses are fronto-parallel planes (the sweep plane, not the surface normal) at depths
//!    spaced by the projected shift in the neighbour views: from each depth the next is the one
//!    whose projection moves by the shift step in the neighbour that moves fastest there, so a
//!    near surface is not skipped, also with the camera inside the volume (the interval then
//!    starts at zero, which is never a hypothesis). A neighbour counts only where the
//!    projection is in front of it and near its raster. The steps are widened to keep the
//!    hypothesis budget, with a bounded share outside the proposal interval.
//! 3. Each hypothesis is scored with the cost and support rules ([`Scorer`]); the best accepted
//!    one is kept, then refined by halving its bracket.
//! 4. The normal comes from a robust plane fit to the points of connected valid pixels
//!    ([`fit_normal`]); no plane, no depth.
//! 5. The depth with its fitted normal is scored again; its inliers are stored. A final
//!    hypothesis without support gives no depth.
//!
//! Only the best state per pixel is kept; the cost volume is never held.

use nalgebra::{Matrix3, SymmetricEigen, UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthHeader, DepthView, MAX_NEIGHBOURS, MapOutcome, encode_normal,
};
use rayon::prelude::*;

use crate::params::DepthParams;
use crate::plan::{DepthPlan, ViewPlan, admissible};
use crate::view::GreyView;

/// The work stopped on a cancel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("cancelled")]
pub struct Cancelled;

/// The cost of one neighbour for one hypothesis: none when the neighbour gives no cost.
pub type Costs = [Option<f64>; MAX_NEIGHBOURS];

/// The most samples of a matching window ([`crate::params::MAX_WINDOW_RADIUS`]).
const MAX_WINDOW_SAMPLES: usize = (2 * crate::params::MAX_WINDOW_RADIUS as usize + 1).pow(2);

/// The score of a hypothesis under the support rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// The ranking cost: the mean of the K′ smallest entries, each a cost within the relative
    /// threshold (capped at the rejection cost) or the rejection cost.
    pub rank: f64,
    /// Bit i: neighbour i is an inlier (within the relative threshold and the absolute bound,
    /// among the K′ best entries).
    pub inliers: u16,
}

impl Score {
    /// A hypothesis is accepted with at least one inlier neighbour image.
    pub fn accepted(&self) -> bool {
        self.inliers != 0
    }
}

/// The support rules: ranking with a fixed denominator K′ = min(K, planned neighbours),
/// missing entries counted as the rejection cost; inliers need the relative threshold and the
/// absolute bound. Equal costs are ordered by the stable physical-image order (the list order).
pub fn score(costs: &[Option<f64>], planned: usize, params: &DepthParams) -> Score {
    let k_prime = params.best_k.min(planned);
    let reject = params.rejection_cost;
    let best = costs.iter().take(planned).flatten().copied().fold(f64::INFINITY, f64::min);
    if k_prime == 0 || !best.is_finite() {
        return Score { rank: reject, inliers: 0 };
    }
    let threshold = (params.relative_factor * best).max(params.relative_floor);
    // On the stack (once per hypothesis); the index breaks ties, so the order is total.
    let mut all = [(0.0, 0usize); MAX_NEIGHBOURS];
    let entries = &mut all[..planned.min(MAX_NEIGHBOURS)];
    for (i, e) in entries.iter_mut().enumerate() {
        *e = match costs.get(i).copied().flatten() {
            Some(c) if c <= threshold => (c.min(reject), i),
            _ => (reject, i),
        };
    }
    entries.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let rank = entries.iter().take(k_prime).map(|e| e.0).sum::<f64>() / k_prime as f64;
    let mut inliers = 0u16;
    for (c, i) in entries.iter().take(k_prime) {
        if let Some(cost) = costs.get(*i).copied().flatten()
            && cost <= threshold
            && cost <= params.absolute_bound
            && *c < reject
        {
            inliers |= 1 << i;
        }
    }
    Score { rank, inliers }
}

/// A neighbour seen from the reference view: `x_n = r · x_ref + t`.
struct Neighbour<'a> {
    grey: &'a GreyView,
    /// The grey values with NaN where the view mask is off (one load per source pixel), and one
    /// more column and row of NaN ([`sample`]).
    values: Vec<f32>,
    r: Matrix3<f64>,
    t: Vector3<f64>,
    /// The flat threshold of its grey range.
    flat: f64,
}

/// The grey values of a raster `w` wide with NaN where it has no data, padded with one column
/// and one row of NaN: `(w + 1) × (h + 1)` values, row stride `w + 1`.
fn padded_values(grey: &[f32], mask: &[bool], w: usize) -> Vec<f32> {
    let w = w.max(1);
    let mut out = Vec::with_capacity((w + 1) * (grey.len() / w + 1));
    for (row, mask) in grey.chunks_exact(w).zip(mask.chunks_exact(w)) {
        out.extend(row.iter().zip(mask).map(|(v, m)| if *m { *v } else { f32::NAN }));
        out.push(f32::NAN);
    }
    out.resize(out.len() + w + 1, f32::NAN);
    out
}

/// Bilinear sample of a raster with NaN where it has no data: the rule of
/// [`crate::view::bilinear`] (valid only when every source pixel with a weight is valid and
/// inside the raster), with one array and no libm call, for the innermost loop of the sweep.
/// `values` is padded ([`padded_values`]): a source pixel past the last column or row is NaN,
/// so the edge needs no test of its own.
#[inline]
fn sample(values: &[f32], w: usize, h: usize, x: f64, y: f64) -> Option<f32> {
    // Also refuses NaN and infinities; for non-negative values truncation is the floor.
    if !(x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64) {
        return None;
    }
    // Through i32 (the raster is far below 2^31): one conversion instruction each way, where
    // usize needs several on the baseline target; the same values.
    let (xi, yi) = (x as i32, y as i32);
    let (fx, fy) = (x - f64::from(xi), y - f64::from(yi));
    quad(values, w + 1, xi, yi, fx as f32, fy as f32, fx > 1e-9, fy > 1e-9)
}

/// The bilinear value at source pixel `(xi, yi)` (inside the raster) with the weights `fx`, `fy`
/// of the next column and row, which are read only when needed (`need_x1`, `need_y1`): the
/// second half of [`sample`], shared with its vector form ([`Projector`]).
#[inline]
#[allow(clippy::too_many_arguments)]
fn quad(
    values: &[f32],
    stride: usize,
    xi: i32,
    yi: i32,
    fx: f32,
    fy: f32,
    need_x1: bool,
    need_y1: bool,
) -> Option<f32> {
    let i = yi as usize * stride + xi as usize;
    // The four source pixels (one bounds check); past the raster they are the NaN padding.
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
    let top = v00 + (v10 - v00) * fx;
    let bottom = v01 + (v11 - v01) * fx;
    // A NaN of any weighted source pixel reaches the result.
    let g = top + (bottom - top) * fy;
    (!g.is_nan()).then_some(g)
}

/// The projection of the samples of a patch into one neighbour at their ray parameters, and
/// their bilinear values there: the inner loop of [`Scorer::costs`]. The vector form (AVX2, four
/// samples at a time, chosen at run time; plans/fv/platform.md §3.10 rule 3) makes the same
/// operations in the same order per sample as the scalar form, with no fused multiply-add, so
/// both give the same bits.
struct Projector<'a> {
    values: &'a [f32],
    width: usize,
    height: usize,
    /// `cx, cy, fx, fy, skew` of the neighbour view.
    k: [f64; 5],
    t: [f64; 3],
}

impl Projector<'_> {
    /// The value of each sample (NaN: none): sample `k` is the point `t_k · (dx, dy, dz)_k + t`
    /// of the neighbour frame, none for a NaN `t_k`.
    fn run(&self, d: [&[f64]; 3], ts: &[f64], gs: &mut [f32]) {
        let done = self.run_simd(d, ts, gs);
        for k in done..ts.len() {
            gs[k] = self.one(d[0][k], d[1][k], d[2][k], ts[k]).unwrap_or(f32::NAN);
        }
    }

    #[inline]
    fn one(&self, dx: f64, dy: f64, dz: f64, t: f64) -> Option<f32> {
        if t.is_nan() {
            return None;
        }
        let (x, y, z) = (dx * t + self.t[0], dy * t + self.t[1], dz * t + self.t[2]);
        // The projection of the view (`DepthView::project`), with one division; a point behind
        // the camera or not finite gives no sample.
        if z.is_nan() || z <= 0.0 {
            return None;
        }
        let iz = 1.0 / z;
        let (px, py) = (x * iz, y * iz);
        let [cx, cy, fx, fy, skew] = self.k;
        let (u, v) = (cx + fx * px + skew * py, cy + fy * py);
        sample(self.values, self.width, self.height, u, v)
    }

    /// The samples of whole groups of four in the vector form; the count done.
    #[cfg(target_arch = "x86_64")]
    fn run_simd(&self, d: [&[f64]; 3], ts: &[f64], gs: &mut [f32]) -> usize {
        match pulp::x86::V3::try_new() {
            Some(simd) => simd.vectorize(
                #[inline(always)]
                || self.avx2(simd, d, ts, gs),
            ),
            None => 0,
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn run_simd(&self, _d: [&[f64]; 3], _ts: &[f64], _gs: &mut [f32]) -> usize {
        0
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn avx2(&self, simd: pulp::x86::V3, d: [&[f64]; 3], ts: &[f64], gs: &mut [f32]) -> usize {
        use std::arch::x86_64::{__m128, __m128i, __m256d, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ};
        let avx = simd.avx;
        let groups = ts.len() / 4;
        let load = |a: &[f64], g: usize| -> __m256d {
            let mut v = [0.0f64; 4];
            v.copy_from_slice(&a[4 * g..4 * g + 4]);
            pulp::cast(v)
        };
        let splat = |x: f64| avx._mm256_set1_pd(x);
        let [cx, cy, fx, fy, skew] = self.k.map(splat);
        let (t0, t1, t2) = (splat(self.t[0]), splat(self.t[1]), splat(self.t[2]));
        let (zero, one, tiny) = (splat(0.0), splat(1.0), splat(1e-9));
        let (w, h) = (splat(self.width as f64), splat(self.height as f64));
        let stride = self.width + 1;
        for g in 0..groups {
            let t = load(ts, g);
            let x = avx._mm256_add_pd(avx._mm256_mul_pd(load(d[0], g), t), t0);
            let y = avx._mm256_add_pd(avx._mm256_mul_pd(load(d[1], g), t), t1);
            let z = avx._mm256_add_pd(avx._mm256_mul_pd(load(d[2], g), t), t2);
            // Ordered compares: false for NaN, as the scalar tests (a NaN t gives a NaN z).
            let front = avx._mm256_cmp_pd::<_CMP_GT_OQ>(z, zero);
            let iz = avx._mm256_div_pd(one, z);
            let (px, py) = (avx._mm256_mul_pd(x, iz), avx._mm256_mul_pd(y, iz));
            let u = avx
                ._mm256_add_pd(avx._mm256_add_pd(cx, avx._mm256_mul_pd(fx, px)), avx._mm256_mul_pd(skew, py));
            let v = avx._mm256_add_pd(cy, avx._mm256_mul_pd(fy, py));
            let inside = avx._mm256_and_pd(
                avx._mm256_and_pd(front, avx._mm256_cmp_pd::<_CMP_GE_OQ>(u, zero)),
                avx._mm256_and_pd(
                    avx._mm256_cmp_pd::<_CMP_GE_OQ>(v, zero),
                    avx._mm256_and_pd(
                        avx._mm256_cmp_pd::<_CMP_LT_OQ>(u, w),
                        avx._mm256_cmp_pd::<_CMP_LT_OQ>(v, h),
                    ),
                ),
            );
            let lanes = avx._mm256_movemask_pd(inside);
            let out = &mut gs[4 * g..4 * g + 4];
            if lanes == 0 {
                out.fill(f32::NAN);
                continue;
            }
            // Outside lanes are never read; their conversions may be the integer indefinite.
            let (xi, yi) = (avx._mm256_cvttpd_epi32(u), avx._mm256_cvttpd_epi32(v));
            let (ffx, ffy) = (
                avx._mm256_sub_pd(u, avx._mm256_cvtepi32_pd(xi)),
                avx._mm256_sub_pd(v, avx._mm256_cvtepi32_pd(yi)),
            );
            let nx = avx._mm256_movemask_pd(avx._mm256_cmp_pd::<_CMP_GT_OQ>(ffx, tiny));
            let ny = avx._mm256_movemask_pd(avx._mm256_cmp_pd::<_CMP_GT_OQ>(ffy, tiny));
            let (xi, yi): ([i32; 4], [i32; 4]) = (pulp::cast::<__m128i, _>(xi), pulp::cast::<__m128i, _>(yi));
            let fx32: [f32; 4] = pulp::cast::<__m128, _>(avx._mm256_cvtpd_ps(ffx));
            let fy32: [f32; 4] = pulp::cast::<__m128, _>(avx._mm256_cvtpd_ps(ffy));
            for (l, o) in out.iter_mut().enumerate() {
                *o = if lanes & (1 << l) != 0 {
                    quad(
                        self.values,
                        stride,
                        xi[l],
                        yi[l],
                        fx32[l],
                        fy32[l],
                        nx & (1 << l) != 0,
                        ny & (1 << l) != 0,
                    )
                    .unwrap_or(f32::NAN)
                } else {
                    f32::NAN
                };
            }
        }
        4 * groups
    }
}

/// The patch of one reference pixel. Only the samples with a valid reference value are kept,
/// in window order (the order of the sums); `samples` counts the whole window for the share of
/// invalid samples.
pub(crate) struct Patch {
    samples: usize,
    /// Rays of the kept samples (z = 1), reference view frame.
    rays: Vec<Vector3<f64>>,
    /// `r · ray` of each kept sample in each neighbour frame, `[neighbour × kept + sample]`
    /// (zero for an absent neighbour), one array per coordinate: the point of a sample at ray
    /// parameter `t` is `t · this + t_n`, so a hypothesis costs no matrix product per sample.
    toward: [Vec<f64>; 3],
    /// The weight `w`, `w · r` and `w · r · r` of each kept sample (`r` its grey value): the
    /// products of the sums that do not depend on the neighbour, made once per pixel with the
    /// same operations.
    w: Vec<f64>,
    wr: Vec<f64>,
    wrr: Vec<f64>,
    /// The ray of the pixel (z = 1), reference view frame.
    pub(crate) centre: Vector3<f64>,
}

/// Scores hypotheses of one reference view against its planned neighbours.
pub struct Scorer<'a> {
    reference: &'a GreyView,
    /// In the planned order; None: absent.
    neighbours: Vec<Option<Neighbour<'a>>>,
    params: DepthParams,
    cos_max_incidence: f64,
    offsets: Vec<(i32, i32)>,
    space_weights: Vec<f64>,
    flat_reference: f64,
}

impl std::fmt::Debug for Scorer<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scorer").field("neighbours", &self.neighbours.len()).finish()
    }
}

fn flat_threshold(range: f32, params: &DepthParams) -> f64 {
    params.flat_sigma * (f64::from(range) + 1.0) / 256.0
}

impl<'a> Scorer<'a> {
    /// A scorer for `reference` and its planned neighbours (None: absent).
    pub fn new(reference: &'a GreyView, neighbours: &[Option<&'a GreyView>], params: &DepthParams) -> Self {
        let rr = reference.view.pose.rotation.to_rotation_matrix().into_inner();
        let tr = reference.view.pose.translation;
        let neighbours = neighbours
            .iter()
            .map(|n| {
                n.map(|g| {
                    let rn = g.view.pose.rotation.to_rotation_matrix().into_inner();
                    let r = rn * rr.transpose();
                    let values = padded_values(&g.grey, &g.mask, g.view.width as usize);
                    let flat = flat_threshold(g.range, params);
                    Neighbour { grey: g, values, r, t: g.view.pose.translation - r * tr, flat }
                })
            })
            .collect();
        let rad = params.window_radius;
        let mut offsets = Vec::new();
        let mut space_weights = Vec::new();
        for dy in -rad..=rad {
            for dx in -rad..=rad {
                offsets.push((dx, dy));
                let d2 = f64::from(dx * dx + dy * dy);
                space_weights.push((-d2 / (2.0 * params.sigma_space * params.sigma_space)).exp());
            }
        }
        Self {
            reference,
            neighbours,
            params: *params,
            cos_max_incidence: params.max_incidence_deg.to_radians().cos(),
            offsets,
            space_weights,
            flat_reference: flat_threshold(reference.range, params),
        }
    }

    /// The planned neighbour count.
    pub fn planned(&self) -> usize {
        self.neighbours.len()
    }

    pub(crate) fn patch(&self, x: u32, y: u32) -> Option<Patch> {
        let v = &self.reference.view;
        let (w, h) = (v.width as i32, v.height as i32);
        let i0 = y as usize * v.width as usize + x as usize;
        if !self.reference.mask[i0] {
            return None;
        }
        let g0 = f64::from(self.reference.grey[i0]);
        let n = self.offsets.len();
        let (mut rays, mut wv, mut wr, mut wrr) =
            (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for (k, (dx, dy)) in self.offsets.iter().enumerate() {
            let (sx, sy) = (x as i32 + dx, y as i32 + dy);
            let inside = sx >= 0 && sy >= 0 && sx < w && sy < h;
            let i = if inside { sy as usize * v.width as usize + sx as usize } else { 0 };
            if !(inside && self.reference.mask[i]) {
                continue;
            }
            let g = f64::from(self.reference.grey[i]);
            let dg = g - g0;
            let grey_w = (-dg * dg / (2.0 * self.params.sigma_grey * self.params.sigma_grey)).exp();
            let wk = self.space_weights[k] * grey_w;
            rays.push(v.ray(f64::from(sx), f64::from(sy)));
            wv.push(wk);
            wr.push(wk * g);
            wrr.push(wk * g * g);
        }
        let valid = rays.len();
        if (n - valid) as f64 > self.params.max_invalid_share * n as f64
            || valid < self.params.min_valid_samples
        {
            return None;
        }
        let mut toward: [Vec<f64>; 3] =
            std::array::from_fn(|_| Vec::with_capacity(self.neighbours.len() * valid));
        for nb in &self.neighbours {
            match nb {
                Some(nb) => {
                    for d in &rays {
                        let v = nb.r * d;
                        for (c, a) in toward.iter_mut().enumerate() {
                            a.push(v[c]);
                        }
                    }
                }
                None => toward.iter_mut().for_each(|a| a.resize(a.len() + valid, 0.0)),
            }
        }
        let centre = v.ray(f64::from(x), f64::from(y));
        Some(Patch { samples: n, centre, rays, toward, w: wv, wr, wrr })
    }

    /// The costs of the hypothesis (depth `z` of the patch centre, plane normal `normal` in the
    /// reference view frame, facing the camera) for each planned neighbour.
    pub(crate) fn costs(&self, patch: &Patch, z: f64, normal: &Vector3<f64>) -> Costs {
        let mut out: Costs = [None; MAX_NEIGHBOURS];
        let x0 = patch.centre * z;
        let ray0 = patch.centre.normalize();
        if z.is_nan() || z <= 0.0 || normal.dot(&ray0).abs() < self.cos_max_incidence {
            return out;
        }
        let nx0 = normal.dot(&x0);
        // The plane intersection of each sample ray (the exact homography), NaN for none; on
        // the stack, as this runs once per hypothesis.
        let (n, m) = (patch.samples, patch.rays.len());
        let mut ts = [f64::NAN; MAX_WINDOW_SAMPLES];
        for (t, d) in ts.iter_mut().zip(&patch.rays) {
            let v = nx0 / normal.dot(d);
            if v.is_finite() && v > 0.0 {
                *t = v;
            }
        }
        let (ts, w, wr, wrr) = (&ts[..m], &patch.w[..m], &patch.wr[..m], &patch.wrr[..m]);
        for (j, nb) in self.neighbours.iter().enumerate() {
            let Some(nb) = nb else { continue };
            let y0 = nb.r * x0 + nb.t;
            if y0.z.is_nan()
                || y0.z <= 0.0
                || (nb.r * normal).dot(&y0.normalize()).abs() < self.cos_max_incidence
            {
                continue;
            }
            let v = &nb.grey.view;
            let projector = Projector {
                values: &nb.values,
                width: v.width as usize,
                height: v.height as usize,
                k: [v.cx, v.cy, v.fx, v.fy, v.skew],
                t: [nb.t.x, nb.t.y, nb.t.z],
            };
            // Two loops: the samples of the neighbour first (NaN: none), then the sums in window
            // order, so each loop keeps its values in registers.
            let mut gs = [f32::NAN; MAX_WINDOW_SAMPLES];
            let toward: [&[f64]; 3] = std::array::from_fn(|c| &patch.toward[c][j * m..(j + 1) * m]);
            projector.run(toward, ts, &mut gs[..m]);
            let (mut sw, mut sr, mut sn, mut srr, mut snn, mut srn) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut valid = 0usize;
            for k in 0..m {
                let g = gs[k];
                if g.is_nan() {
                    continue;
                }
                let g = f64::from(g);
                let wg = w[k] * g;
                valid += 1;
                sw += w[k];
                sr += wr[k];
                sn += wg;
                srr += wrr[k];
                snn += wg * g;
                srn += wr[k] * g;
            }
            if (n - valid) as f64 > self.params.max_invalid_share * n as f64
                || valid < self.params.min_valid_samples
                || sw <= 0.0
            {
                continue;
            }
            let (mr, mn) = (sr / sw, sn / sw);
            let var_r = (srr / sw - mr * mr).max(0.0);
            let var_n = (snn / sw - mn * mn).max(0.0);
            if var_r.sqrt() < self.flat_reference || var_n.sqrt() < nb.flat {
                continue;
            }
            let ncc = ((srn / sw - mr * mn) / (var_r * var_n).sqrt()).clamp(-1.0, 1.0);
            out[j] = Some((1.0 - ncc) / 2.0);
        }
        out
    }

    /// The score of a hypothesis at pixel `(x, y)`; none when the pixel has no usable patch.
    pub fn score_at(&self, x: u32, y: u32, z: f64, normal: &Vector3<f64>) -> Option<(Score, Costs)> {
        let patch = self.patch(x, y)?;
        let costs = self.costs(&patch, z, normal);
        Some((score(&costs, self.planned(), &self.params), costs))
    }
}

/// One linear constraint `a + b·z ≥ 0` on depth: the part of [lo, hi] where it holds.
fn clip(lo: &mut f64, hi: &mut f64, a: f64, b: f64) {
    if b.abs() < 1e-300 {
        if a < 0.0 {
            *hi = f64::NEG_INFINITY;
        }
    } else if b > 0.0 {
        *lo = lo.max(-a / b);
    } else {
        *hi = hi.min(-a / b);
    }
}

/// The projection of the centre ray in one neighbour: `h(z) = h0 + z·h1` (homogeneous), the
/// interval where it is in front and near the raster, and the shift rate numerator.
struct Track {
    h0z: f64,
    h1z: f64,
    rate: f64,
    lo: f64,
    hi: f64,
}

impl Track {
    /// |dq/dz| in neighbour pixels per unit depth.
    fn speed(&self, z: f64) -> f64 {
        let hz = self.h0z + z * self.h1z;
        self.rate / (hz * hz)
    }
}

fn tracks(scorer: &Scorer<'_>, d: &Vector3<f64>, za: f64, zb: f64) -> Vec<Track> {
    let margin = f64::from(scorer.params.window_radius);
    let mut out = Vec::new();
    for nb in scorer.neighbours.iter().flatten() {
        let v = &nb.grey.view;
        let k = |p: &Vector3<f64>| {
            Vector3::new(v.fx * p.x + v.skew * p.y + v.cx * p.z, v.fy * p.y + v.cy * p.z, p.z)
        };
        let (h0, h1) = (k(&nb.t), k(&(nb.r * d)));
        let (mut lo, mut hi) = (za, zb);
        clip(&mut lo, &mut hi, h0.z, h1.z);
        let (x0, x1) = (-0.5 - margin, f64::from(v.width) - 0.5 + margin);
        let (y0, y1) = (-0.5 - margin, f64::from(v.height) - 0.5 + margin);
        clip(&mut lo, &mut hi, h0.x - x0 * h0.z, h1.x - x0 * h1.z);
        clip(&mut lo, &mut hi, x1 * h0.z - h0.x, x1 * h1.z - h1.x);
        clip(&mut lo, &mut hi, h0.y - y0 * h0.z, h1.y - y0 * h1.z);
        clip(&mut lo, &mut hi, y1 * h0.z - h0.y, y1 * h1.z - h1.y);
        if hi <= lo {
            continue;
        }
        let rate = ((h1.x * h0.z - h0.x * h1.z).powi(2) + (h1.y * h0.z - h0.y * h1.z).powi(2)).sqrt();
        out.push(Track { h0z: h0.z, h1z: h1.z, rate, lo, hi });
    }
    out
}

/// Depths from `za` to `zb` spaced by the projected shift (`step_in` inside `proposal`,
/// `step_out` outside), at most `cap`, appended to `out` when given (a count needs no list);
/// gives the counts inside and outside.
fn shift_depths(
    tracks: &[Track],
    zb: f64,
    proposal: Option<(f64, f64)>,
    (step_in, step_out): (f64, f64),
    cap: usize,
    mut out: Option<&mut Vec<f64>>,
) -> (usize, usize) {
    let (mut n_in, mut n_out) = (0usize, 0usize);
    let Some(mut z) = tracks.iter().map(|t| t.lo).min_by(f64::total_cmp) else { return (0, 0) };
    let speed = |z: f64| -> Option<f64> {
        tracks.iter().filter(|t| t.lo <= z && z <= t.hi).map(|t| t.speed(z)).max_by(f64::total_cmp)
    };
    let inside = |z: f64| proposal.is_none_or(|(a, b)| a <= z && z <= b);
    while z <= zb && n_in + n_out < cap {
        let Some(g) = speed(z) else {
            match tracks.iter().map(|t| t.lo).filter(|lo| *lo > z).min_by(f64::total_cmp) {
                Some(next) => {
                    z = next;
                    continue;
                }
                None => break,
            }
        };
        let is_in = inside(z);
        if z > 0.0 {
            if let Some(out) = out.as_deref_mut() {
                out.push(z);
            }
            if is_in {
                n_in += 1;
            } else {
                n_out += 1;
            }
        }
        let step = if is_in { step_in } else { step_out };
        let tiny = 1e-9 * z.max(zb * 1e-6).max(f64::MIN_POSITIVE);
        if !(g > 0.0 && g.is_finite()) {
            // No projection moves (the centres coincide): one depth stands for the stretch.
            let end = tracks.iter().filter(|t| t.lo <= z && z <= t.hi).map(|t| t.hi).fold(z, f64::max);
            z = end + tiny;
            continue;
        }
        let dz = step / g;
        let g2 = speed(z + dz).unwrap_or(g);
        let dz = if g2 > g && g2.is_finite() { step / g2 } else { dz };
        z += dz.max(tiny);
    }
    (n_in, n_out)
}

/// The hypothesis depths of one pixel within the budget.
fn hypotheses(
    scorer: &Scorer<'_>,
    d: &Vector3<f64>,
    za: f64,
    zb: f64,
    proposal: Option<(f64, f64)>,
) -> Vec<f64> {
    let p = &scorer.params;
    let tracks = tracks(scorer, d, za, zb);
    if tracks.is_empty() {
        return Vec::new();
    }
    let budget = p.hypothesis_budget;
    // Count the depths of the whole interval: with steps widened until the count stays below
    // the cap, so that the count never stops before the far end.
    let (mut si, mut so) = (p.shift_step_in, p.shift_step_out);
    let cap = 4 * budget;
    let (n_in, n_out) = loop {
        let (a, b) = shift_depths(&tracks, zb, proposal, (si, so), cap, None);
        if a + b < cap {
            break (a, b);
        }
        si *= 4.0;
        so *= 4.0;
    };
    let out_budget = ((p.outside_share * budget as f64).floor() as usize).max(usize::from(n_out > 0));
    let in_budget = (budget.saturating_sub(n_out.min(out_budget)) as f64 * 0.95).max(1.0);
    let step_out = (so * n_out as f64 / out_budget as f64).max(p.shift_step_out);
    let step_in = (si * n_in as f64 / in_budget).max(p.shift_step_in);
    let mut out = Vec::with_capacity(budget);
    shift_depths(&tracks, zb, proposal, (step_in, step_out), budget, Some(&mut out));
    out
}

/// The robust plane fit of one pixel's normal (paragraph "MVP depth method"): the points of
/// the valid pixels connected to it within the fit radius, accepted by their distance and
/// their plane residual relative to the local sample footprint; the reference pixel is always
/// in. The normal faces the camera. None when the points do not fix a plane, or the plane is
/// nearly parallel to the ray.
pub fn fit_normal(
    view: &DepthView,
    depth: &[f64],
    x: u32,
    y: u32,
    params: &DepthParams,
) -> Option<Vector3<f64>> {
    let (w, h) = (view.width as i32, view.height as i32);
    let at = |px: i32, py: i32| -> Option<f64> {
        (px >= 0 && py >= 0 && px < w && py < h)
            .then(|| depth[py as usize * w as usize + px as usize])
            .filter(|z| *z > 0.0)
    };
    let (xi, yi) = (x as i32, y as i32);
    let z0 = at(xi, yi)?;
    let p0 = view.point(f64::from(x), f64::from(y), z0);
    let footprint = z0 / (view.fx * view.fy).sqrt();
    // The sample radius: the 3D spacing to adjacent valid pixels, capped.
    let mut radius = footprint;
    for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        if let Some(z) = at(xi + dx, yi + dy) {
            let p = view.point(f64::from(xi + dx), f64::from(yi + dy), z);
            radius = radius.max((p - p0).norm());
        }
    }
    radius = radius.min(params.radius_cap * footprint);
    // Connected valid pixels in the window (4-connectivity, never across an invalid pixel).
    let r = params.fit_radius;
    let side = (2 * r + 1) as usize;
    let mut seen = vec![false; side * side];
    let mut stack = vec![(xi, yi)];
    seen[(r as usize) * side + r as usize] = true;
    let mut points = Vec::new();
    while let Some((px, py)) = stack.pop() {
        let Some(z) = at(px, py) else { continue };
        let p = view.point(f64::from(px), f64::from(py), z);
        let cheb = f64::from((px - xi).abs().max((py - yi).abs()));
        if (px, py) == (xi, yi) || (p - p0).norm() <= params.fit_distance * cheb * footprint {
            points.push((p, (px, py) == (xi, yi)));
        } else {
            continue;
        }
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (nx, ny) = (px + dx, py + dy);
            if (nx - xi).abs() > r || (ny - yi).abs() > r {
                continue;
            }
            let s = (ny - yi + r) as usize * side + (nx - xi + r) as usize;
            if !seen[s] && at(nx, ny).is_some() {
                seen[s] = true;
                stack.push((nx, ny));
            }
        }
    }
    let bound = params.fit_residual * radius;
    let mut normal = Vector3::zeros();
    for _ in 0..params.fit_rounds.max(1) {
        if points.len() < params.fit_min_points {
            return None;
        }
        let n = points.len() as f64;
        let c = points.iter().fold(Vector3::zeros(), |a, (p, _)| a + p) / n;
        let cov = points.iter().fold(Matrix3::zeros(), |a, (p, _)| a + (p - c) * (p - c).transpose()) / n;
        // Capped (pxc-1d0): nalgebra's uncapped eigen never returns on a non-converging matrix.
        let eig = SymmetricEigen::try_new(cov, f64::EPSILON, 1000)?;
        let mut order = [0usize, 1, 2];
        order.sort_by(|a, b| eig.eigenvalues[*a].total_cmp(&eig.eigenvalues[*b]));
        if eig.eigenvalues[order[1]] < (0.5 * footprint).powi(2) {
            return None;
        }
        normal = eig.eigenvectors.column(order[0]).into_owned();
        let before = points.len();
        let mut reference_ok = true;
        points.retain(|(p, is_ref)| {
            let keep = normal.dot(&(p - c)).abs() <= bound;
            if *is_ref && !keep {
                reference_ok = false;
            }
            keep || *is_ref
        });
        if !reference_ok {
            return None;
        }
        if points.len() == before {
            break;
        }
    }
    if points.len() < params.fit_min_points {
        return None;
    }
    if normal.dot(&p0) > 0.0 {
        normal = -normal;
    }
    let cos = normal.dot(&p0.normalize()).abs();
    (normal.iter().all(|v| v.is_finite()) && cos >= params.max_incidence_deg.to_radians().cos())
        .then_some(normal)
}

/// The local refinement: `rounds` halvings of the bracket `(lo, hi)` around the depth `z` with
/// rank `rank`. Each round scores the midpoints between the depth and the bracket ends and moves
/// to the better accepted one, else shrinks the bracket to the midpoints. Depths stay positive
/// and inside `range`.
pub(crate) fn refine(
    scorer: &Scorer<'_>,
    patch: &Patch,
    normal: &Vector3<f64>,
    (mut z, mut rank): (f64, f64),
    (mut lo, mut hi): (f64, f64),
    range: (f64, f64),
    rounds: u32,
) -> f64 {
    for _ in 0..rounds {
        let (m1, m2) = ((lo + z) / 2.0, (z + hi) / 2.0);
        let mut moved = None;
        for m in [m1, m2] {
            if m <= 0.0 || m == z || m < range.0 || m > range.1 {
                continue;
            }
            let s = score(&scorer.costs(patch, m, normal), scorer.planned(), &scorer.params);
            if s.accepted() && s.rank < rank {
                rank = s.rank;
                moved = Some(m);
            }
        }
        match moved {
            Some(m) if m < z => {
                hi = z;
                z = m;
            }
            Some(m) => {
                lo = z;
                z = m;
            }
            None => {
                lo = m1;
                hi = m2;
            }
        }
    }
    z
}

/// Counts of one pass A run, for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SweepCounts {
    /// Pixels of the view mask.
    pub in_view: u64,
    /// Pixels with an accepted sweep hypothesis.
    pub swept: u64,
    /// Pixels with a fitted normal.
    pub with_normal: u64,
    /// Pixels whose final hypothesis is supported (stored).
    pub valid: u64,
    /// The propagation: the pixels in view that each check of the finest level removed, in the
    /// order of [`crate::checks::REASONS`] (zero for the sweep).
    pub checks: [u64; 6],
    /// The propagation: the pixels the checks of the finest level kept whose depth lies outside
    /// the work volume, so they store none ([`crate::propagate`], the search interval).
    pub outside: u64,
}

/// Runs pass A for one reference image of the plan. `neighbours` holds the planned
/// neighbours in the plan's order (None: absent, with its reason in `absent`). `cancelled` is
/// checked between rows.
pub fn pass_a(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    params: &DepthParams,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(DepthEstimate, SweepCounts), Cancelled> {
    pass_a_swept(plan, view_plan, reference, neighbours, absent, params, cancelled).map(|(e, c, _)| (e, c))
}

/// [`pass_a`], and the swept depths of its first pass (the GPU check compares them).
pub(crate) fn pass_a_swept(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    params: &DepthParams,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(DepthEstimate, SweepCounts, Vec<f64>), Cancelled> {
    let view = reference.view;
    let n = view.pixels();
    let scorer = Scorer::new(reference, neighbours, params);
    let counts = SweepCounts {
        in_view: reference.mask.iter().filter(|m| **m).count() as u64,
        ..SweepCounts::default()
    };
    let usable = neighbours.iter().any(Option::is_some) && plan.volume.rotation().is_ok();
    let (sweep, spacing) = if usable {
        sweep_depths(plan, view_plan, &view, &scorer, params, cancelled)?
    } else {
        (vec![0.0; n], vec![0.0; n])
    };
    let (estimate, counts) = normal_pass(
        plan,
        view_plan,
        reference,
        &scorer,
        (&sweep, &spacing),
        absent,
        params,
        counts,
        usable,
        cancelled,
    )?;
    Ok((estimate, counts, sweep))
}

/// The first pass of pass A, the sweep (GPU kernel 1): for each pixel the refined depth of its
/// best accepted fronto-parallel hypothesis (0: none) and half the spacing of its hypotheses
/// there, the bracket of the second pass. Every pixel is computed alone, so the rows run in
/// parallel (the task's pool) and join in row order: the bytes of the serial loop on any thread
/// count.
pub(crate) fn sweep_depths(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    view: &DepthView,
    scorer: &Scorer<'_>,
    params: &DepthParams,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(Vec<f64>, Vec<f64>), Cancelled> {
    let (w, h) = (view.width, view.height);
    let n = view.pixels();
    let rotation = plan.volume.rotation().unwrap_or_else(|_| UnitQuaternion::identity());
    let fronto = Vector3::new(0.0, 0.0, -1.0);
    let rows = |y: u32| y as usize * w as usize..(y as usize + 1) * w as usize;
    let mut sweep = vec![0.0f64; n];
    let mut spacing = vec![0.0f64; n];
    let swept: Vec<_> = (0..h)
        .into_par_iter()
        .map(|y| {
            if cancelled() {
                return None;
            }
            let mut row: Vec<Option<(f64, f64)>> = vec![None; w as usize];
            for x in 0..w {
                let Some(patch) = scorer.patch(x, y) else { continue };
                let d = patch.centre;
                let Some((za, zb)) = admissible(view, &rotation, &plan.volume, &d) else { continue };
                let proposal = view_plan.proposal.map(|[a, b]| (a.max(za), b.min(zb))).filter(|(a, b)| a < b);
                let zs = hypotheses(scorer, &d, za, zb, proposal);
                let mut best: Option<(usize, f64)> = None;
                for (k, z) in zs.iter().enumerate() {
                    let s = score(&scorer.costs(&patch, *z, &fronto), scorer.planned(), params);
                    if s.accepted() && best.is_none_or(|(_, r)| s.rank < r) {
                        best = Some((k, s.rank));
                    }
                }
                let Some((k, best_rank)) = best else { continue };
                let z = zs[k];
                let lo = if k > 0 { zs[k - 1] } else { z };
                let hi = zs.get(k + 1).copied().unwrap_or(z);
                let refined =
                    refine(scorer, &patch, &fronto, (z, best_rank), (lo, hi), (za, zb), params.refine_rounds);
                row[x as usize] = Some((refined, (hi - lo) / 2.0));
            }
            Some(row)
        })
        .collect();
    for (y, row) in swept.into_iter().enumerate() {
        let row = row.ok_or(Cancelled)?;
        let at = rows(y as u32);
        for ((s, g), done) in sweep[at.clone()].iter_mut().zip(&mut spacing[at]).zip(row) {
            if let Some((z, half)) = done {
                *s = z;
                *g = half;
            }
        }
    }
    Ok((sweep, spacing))
}

/// The second pass of pass A: the samples of the estimate.
pub(crate) struct Slanted {
    pub depth: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
    pub inliers: Vec<u16>,
    pub valid: Vec<bool>,
    /// Pixels with a fitted normal.
    pub with_normal: u64,
}

/// The second pass of pass A, the normal pass (GPU kernel 2), from the swept depths and their
/// half spacing (0: not swept): each pixel's plane fit over the swept depths of its window, the
/// slanted refinement in its bracket, the final score. It reads only the finished first pass, so
/// its rows run in parallel as the sweep's do.
pub(crate) fn slanted(
    view: &DepthView,
    scorer: &Scorer<'_>,
    sweep: &[f64],
    spacing: &[f64],
    params: &DepthParams,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Slanted, Cancelled> {
    let view = *view;
    let (w, h) = (view.width, view.height);
    let n = view.pixels();
    let mut out = Slanted {
        depth: vec![0.0f32; n],
        normal: vec![[0i16; 2]; n],
        inliers: vec![0u16; n],
        valid: vec![false; n],
        with_normal: 0,
    };
    let rows: Vec<_> = (0..h)
        .into_par_iter()
        .map(|y| {
            if cancelled() {
                return None;
            }
            let mut row: Vec<(u32, f32, [i16; 2], u16)> = Vec::new();
            let mut with_normal = 0u64;
            for x in 0..w {
                let i = y as usize * w as usize + x as usize;
                if sweep[i] <= 0.0 {
                    continue;
                }
                let Some(nrm) = fit_normal(&view, sweep, x, y, params) else { continue };
                with_normal += 1;
                let Some(patch) = scorer.patch(x, y) else { continue };
                // The slanted refinement: the same local search with the fitted plane.
                let z0 = sweep[i];
                let s0 = score(&scorer.costs(&patch, z0, &nrm), scorer.planned(), params);
                let rank0 = if s0.accepted() { s0.rank } else { f64::INFINITY };
                let q = spacing[i] / 2.0;
                let zf = refine(
                    scorer,
                    &patch,
                    &nrm,
                    (z0, rank0),
                    (z0 - q, z0 + q),
                    (0.0, f64::INFINITY),
                    params.refine_rounds,
                );
                // A refinement that did not move leaves the score of z0 (a zero bracket always).
                let s = if zf == z0 {
                    s0
                } else {
                    score(&scorer.costs(&patch, zf, &nrm), scorer.planned(), params)
                };
                let z = zf as f32;
                if !s.accepted() || !(z.is_finite() && z > 0.0) {
                    continue;
                }
                row.push((x, z, encode_normal([nrm.x, nrm.y, nrm.z]), s.inliers));
            }
            Some((row, with_normal))
        })
        .collect();
    for (y, done) in rows.into_iter().enumerate() {
        let (row, with_normal) = done.ok_or(Cancelled)?;
        out.with_normal += with_normal;
        for (x, z, nrm, inl) in row {
            let i = y * w as usize + x as usize;
            out.depth[i] = z;
            out.normal[i] = nrm;
            out.inliers[i] = inl;
            out.valid[i] = true;
        }
    }
    Ok(out)
}

/// The normal pass of pass A and its map, for both depth methods: [`slanted`] on the first
/// depths (`first[i] > 0`: the sweep's, or the propagation's, whose bracket `spacing` is 0), the
/// counts, the outcome and the header. `counts` holds `in_view`; `usable` says whether the first
/// pass could run (a neighbour and the work volume's rotation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn normal_pass(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    scorer: &Scorer<'_>,
    (first, spacing): (&[f64], &[f64]),
    absent: Vec<Absent>,
    params: &DepthParams,
    mut counts: SweepCounts,
    usable: bool,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(DepthEstimate, SweepCounts), Cancelled> {
    let view = reference.view;
    counts.swept = first.iter().filter(|z| **z > 0.0).count() as u64;
    let Slanted { depth, normal, inliers, valid, with_normal } =
        slanted(&view, scorer, first, spacing, params, cancelled)?;
    counts.with_normal = with_normal;
    counts.valid = valid.iter().filter(|v| **v).count() as u64;
    let outcome = if counts.valid > 0 {
        MapOutcome::Depth
    } else {
        let reason = if counts.in_view == 0 {
            "no_image_data"
        } else if !usable {
            "no_neighbour"
        } else {
            "no_support"
        };
        MapOutcome::Empty { reason: reason.into() }
    };
    let header = header(plan, view_plan, view, absent, params, outcome, counts.valid, &depth, &valid, None);
    let estimate = DepthEstimate {
        header,
        view_mask: reference.mask.clone(),
        depth,
        normal,
        inliers,
        valid,
        coarse: Vec::new(),
    };
    Ok((estimate, counts))
}

/// The header of a map of `view_plan` with these samples (level 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn header(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    view: DepthView,
    absent: Vec<Absent>,
    params: &DepthParams,
    outcome: MapOutcome,
    valid_count: u64,
    depth: &[f32],
    valid: &[bool],
    footprints: Option<(
        parallaxcraft_artifact::depth::Partition,
        Vec<parallaxcraft_artifact::depth::FootprintBin>,
    )>,
) -> DepthHeader {
    let mut range: Option<[f64; 2]> = None;
    let mut cover: Option<[[f64; 3]; 2]> = None;
    for (i, z) in depth.iter().enumerate().filter(|(i, _)| valid[*i]) {
        let z = f64::from(*z);
        let (x, y) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
        let p = view.pose.camera_to_scene(&view.point(x, y, z));
        range = Some(range.map_or([z, z], |[a, b]| [a.min(z), b.max(z)]));
        let p = [p.x, p.y, p.z];
        cover = Some(cover.map_or([p, p], |[lo, hi]| {
            [
                [lo[0].min(p[0]), lo[1].min(p[1]), lo[2].min(p[2])],
                [hi[0].max(p[0]), hi[1].max(p[1]), hi[2].max(p[2])],
            ]
        }));
    }
    let (partition, footprints) = match footprints {
        Some((p, f)) => (Some(p), f),
        None => (None, Vec::new()),
    };
    DepthHeader {
        image: view_plan.image,
        view,
        frame: plan.frame,
        camera: view_plan.camera,
        size_level: plan.size_level,
        neighbours: view_plan.neighbours.clone(),
        absent,
        variant: params.variant().text().into(),
        kernel: params.method.kernel().into(),
        params: params.canonical(),
        work_volume: plan.volume,
        outcome,
        valid: valid_count,
        depth_range: range,
        coverage: cover,
        partition,
        footprints,
        places: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::plan::plan;
    use crate::testkit::{TestCamera, TestScene, axis_box, image_id, index_of, plane_scene};

    fn params(size: DepthSize) -> DepthParams {
        DepthParams::with_settings(size, FilterStrength::KeepDetail)
    }

    #[test]
    fn support_rules_rank_with_fixed_denominator_and_need_the_absolute_bound() {
        let p = params(DepthSize::Full);
        // Within the relative threshold but above the absolute bound: ranked, never an inlier.
        let s = score(&[Some(0.35), Some(0.36), None], 3, &p);
        assert!(!s.accepted(), "the relative threshold alone gave support: {s:?}");
        // A missing view counts as the rejection cost: it never shrinks the denominator.
        let lone = score(&[Some(0.1), None, None], 3, &p);
        assert!((lone.rank - (0.1 + 0.5 + 0.5) / 3.0).abs() < 1e-12, "{lone:?}");
        assert_eq!(lone.inliers, 0b001);
        // Inliers: within max(1.15 × best, 0.1) and the absolute bound.
        let s = score(&[Some(0.2), Some(0.21), Some(0.5), Some(0.25)], 4, &p);
        assert_eq!(s.inliers, 0b0011, "{s:?}");
    }

    /// A pass A: the CPU's, or the GPU's in the tier-1 test.
    type PassA<'a> = &'a dyn Fn(
        &DepthPlan,
        &ViewPlan,
        &GreyView,
        &[Option<&GreyView>],
        &DepthParams,
    ) -> Result<(DepthEstimate, SweepCounts), String>;

    fn cpu(
        plan: &DepthPlan,
        vp: &ViewPlan,
        reference: &GreyView,
        neighbours: &[Option<&GreyView>],
        p: &DepthParams,
    ) -> Result<(DepthEstimate, SweepCounts), String> {
        pass_a(plan, vp, reference, neighbours, Vec::new(), p, &|| false).map_err(|e| e.to_string())
    }

    /// The vector form of the projector gives the bits of its scalar form (the costs, and so the
    /// maps, must not depend on the processor): samples behind the camera, with no ray
    /// parameter, outside the raster, on whole pixels, on the last column and row, next to
    /// pixels without data, and the tail of fewer than four.
    #[test]
    fn projector_vector_form_gives_the_scalar_bits() {
        let (w, h) = (13usize, 9usize);
        let grey: Vec<f32> = (0..w * h).map(|i| ((i * 37) % 251) as f32 * 0.73).collect();
        let mask: Vec<bool> = (0..w * h).map(|i| i % 17 != 5).collect();
        let values = padded_values(&grey, &mask, w);
        // Dyadic values, so that the whole pixels below are hit exactly.
        let projector = Projector {
            values: &values,
            width: w,
            height: h,
            k: [6.0, 4.0, 4.0, 4.0, 0.25],
            t: [0.25, -0.125, 0.5],
        };
        let n = 4003;
        // A deterministic spread of rays and parameters, some degenerate.
        let f = |i: usize, s: u32| f64::from(crate::propagate::mix(i as u32 ^ s) >> 8) / 16_777_216.0;
        let mut d: [Vec<f64>; 3] =
            std::array::from_fn(|c| (0..n).map(|i| 2.4 * f(i, c as u32) - 1.2).collect());
        let mut ts: Vec<f64> = (0..n)
            .map(|i| match i % 11 {
                0 => f64::NAN,
                1 => -0.5,
                _ => 3.0 * f(i, 7),
            })
            .collect();
        // Whole pixels, the last column and row, and one past: points at z = 1 that project there.
        for i in (2..n).step_by(13) {
            let (u, v) = ((i % (w + 2)) as f64 - 1.0, ((i / 7) % (h + 2)) as f64 - 1.0);
            let py = (v - 4.0) / 4.0;
            let px = (u - 6.0 - 0.25 * py) / 4.0;
            ts[i] = 1.0;
            d[0][i] = px - 0.25;
            d[1][i] = py + 0.125;
            d[2][i] = 0.5;
        }
        let mut vector = vec![0.0f32; n];
        projector.run([&d[0], &d[1], &d[2]], &ts, &mut vector);
        let scalar: Vec<f32> =
            (0..n).map(|k| projector.one(d[0][k], d[1][k], d[2][k], ts[k]).unwrap_or(f32::NAN)).collect();
        let bits = |v: &[f32]| v.iter().map(|g| g.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&vector), bits(&scalar));
        let valid = scalar.iter().filter(|g| !g.is_nan()).count();
        assert!(valid > n / 10 && valid < n * 9 / 10, "{valid} of {n} valid: the cases are not mixed");
    }

    /// The sweep's sampler on its padded raster gives what the reference rule gives
    /// ([`crate::view::bilinear`]), at the last column and row too, on whole pixels, and next
    /// to pixels without data.
    #[test]
    fn padded_sampler_follows_the_bilinear_rule() {
        let (w, h) = (5u32, 4u32);
        let grey: Vec<f32> = (0..w * h).map(|i| (i * 7 % 11) as f32).collect();
        let mask: Vec<bool> = (0..w * h).map(|i| i != 7 && i != 19).collect();
        let values = padded_values(&grey, &mask, w as usize);
        let steps = [0.0, 1e-10, 0.25, 0.5, 0.999];
        for y in 0..h {
            for x in 0..w {
                for (fx, fy) in steps.iter().flat_map(|a| steps.iter().map(move |b| (*a, *b))) {
                    let (u, v) = (f64::from(x) + fx, f64::from(y) + fy);
                    let want = crate::view::bilinear(&grey, &mask, w, h, u, v);
                    let got = sample(&values, w as usize, h as usize, u, v);
                    assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "at ({u}, {v})");
                }
            }
        }
    }

    /// Runs pass A on view `image` and returns (valid share of the pixels that see a surface,
    /// median relative depth error, 90th percentile, median normal error in degrees).
    fn run(
        scene: &TestScene,
        p: &DepthParams,
        image: usize,
        pass: PassA,
    ) -> Result<(f64, f64, f64, f64), String> {
        let plan = plan(&scene.scene(2), p).map_err(|e| e.to_string())?;
        let vp = plan.view_of(image_id(image).image).ok_or("no view plan")?;
        let level = plan.size_level;
        let greys: Vec<GreyView> = (0..scene.cameras.len())
            .map(|i| scene.grey(i, level))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let reference = &greys[image];
        let neighbours: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let (e, counts) = pass(&plan, vp, reference, &neighbours, p)?;
        e.check().map_err(|e| e.to_string())?;
        let view = e.header.view;
        let (mut seen, mut errs, mut nerrs) = (0usize, Vec::new(), Vec::new());
        for i in 0..view.pixels() {
            let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
            let Some((z, n)) = scene.surface(&view, u, v) else { continue };
            seen += 1;
            if e.valid[i] {
                errs.push((f64::from(e.depth[i]) - z).abs() / z);
                let m = Vector3::from(parallaxcraft_artifact::depth::decode_normal(e.normal[i]));
                nerrs.push(m.dot(&n).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        if errs.is_empty() {
            return Err(format!("no valid depth: {counts:?}"));
        }
        errs.sort_by(f64::total_cmp);
        nerrs.sort_by(f64::total_cmp);
        let at = |v: &[f64], q: f64| v[((v.len() - 1) as f64 * q) as usize];
        Ok((errs.len() as f64 / seen as f64, at(&errs, 0.5), at(&errs, 0.9), at(&nerrs, 0.5)))
    }

    fn tilted_plane(pass: PassA) -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.4, (32, 24), 32.0);
        let (share, med, p90, normal) = run(&scene, &params(DepthSize::Full), 1, pass)?;
        eprintln!("tilted plane: share {share:.3} median {med:.4} p90 {p90:.4} normal {normal:.1}°");
        assert!(share > 0.6 && med < 0.01 && p90 < 0.03 && normal < 10.0);
        Ok(())
    }

    #[test]
    fn pass_a_recovers_a_tilted_plane() -> Result<(), String> {
        tilted_plane(&cpu)
    }

    /// 1/16: a 256 × 192 photo gives a 16 × 12 view at level 4, whose pass A recovers the
    /// plane.
    #[test]
    fn size_1_16_recovers_a_plane_at_level_4() -> Result<(), String> {
        sixteenth(&cpu)
    }

    fn sixteenth(pass: PassA) -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.2, (256, 192), 256.0);
        let p = params(DepthSize::Sixteenth);
        let (share, med, p90, _) = run(&scene, &p, 1, pass)?;
        eprintln!("1/16: share {share:.3} median {med:.4} p90 {p90:.4}");
        // The lateral footprint is 1/16 of the depth here (f = 16 view pixels): the median
        // error is within a third of it, the 90th percentile within one.
        let footprint = 1.0 / 16.0;
        assert!(share > 0.6 && med < footprint / 3.0 && p90 < footprint);
        let plan = plan(&scene.scene(32), &p).map_err(|e| e.to_string())?;
        let view = plan.view_of(image_id(1).image).ok_or("no view plan")?.view;
        assert_eq!((plan.size_level, view.width, view.height), (4, 16, 12));
        Ok(())
    }

    #[test]
    fn camera_inside_the_volume_finds_a_near_oblique_surface() -> Result<(), String> {
        inside(&cpu)
    }

    /// Tier 1 (plans/speed.md §S4 "C5 depth maps"): the truth thresholds of the three cases
    /// above with pass A on the GPU of the node. `Swarm/jobs.py run --gpu -- cargo test -p
    /// parallaxcraft-mvs --features gpu --lib gpu_pass_a -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_pass_a_meets_the_truth_thresholds() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let gpu = |plan: &DepthPlan,
                   vp: &ViewPlan,
                   reference: &GreyView,
                   nb: &[Option<&GreyView>],
                   p: &DepthParams| {
            crate::gpu::pass_a(
                &runner,
                plan,
                vp,
                reference,
                nb,
                Vec::new(),
                p,
                crate::gpu::Passes::Paced,
                &cancel,
            )
            .map(|(e, c, _)| (e, c))
            .map_err(|e| e.to_string())
        };
        tilted_plane(&gpu)?;
        sixteenth(&gpu)?;
        inside(&gpu)
    }

    fn inside(pass: PassA) -> Result<(), String> {
        // The cameras are inside the work volume (the admissible interval starts at 0) and the
        // plane, tilted 50°, is near them while the volume reaches far beyond.
        let mut scene = plane_scene(3, 0.6, 2.0, 50f64.to_radians(), (32, 24), 32.0);
        scene.volume = axis_box([-40.0, -40.0, -5.0], [40.0, 40.0, 60.0]);
        scene.cameras.iter_mut().for_each(|c| {
            *c = TestCamera::look_at(
                c.pose.centre(),
                c.pose.centre() + Vector3::z(),
                -Vector3::y(),
                c.f,
                c.width,
                c.height,
            )
        });
        let (share, med, p90, _) = run(&scene, &params(DepthSize::Full), 1, pass)?;
        eprintln!("inside: share {share:.3} median {med:.4} p90 {p90:.4}");
        assert!(share > 0.5 && med < 0.02 && p90 < 0.06);
        Ok(())
    }
}
