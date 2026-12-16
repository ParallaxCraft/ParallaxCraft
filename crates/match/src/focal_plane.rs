//! The focal length from one plane seen in several views, for the focal-start search
//! ([`crate::focal`]) when its pairs are planar.
//!
//! The homography of one pair of views of a plane exists for every f, so a planar pair alone says
//! nothing about f. Several views do: the plane has one orientation, and each view gives two
//! equations in it and f (Triggs 1998, autocalibration from planar scenes; Zhang 2000 §2.3 is the
//! same constraint with a known plane). Three views are the least; the search asks for four, so
//! that the k1 below leaves something to check. We do not solve those equations on the homographies:
//! their errors weigh the far corners of the plane wrongly, and the lens distortion that the start
//! leaves out (several pixels at the corner of a common lens) bends them. Instead each candidate f
//! gets a small adjustment of its own on the matches:
//!
//! - unknowns: the pose of each view relative to the plane z = 0, and one radial term k1 for all
//!   views, with a weak prior at 0 ([`PlaneSettings::k1_sigma`]). k1 only keeps the distortion out
//!   of f; it is not returned, the start has no distortion (sparse §5.1);
//! - the residual of a match: its point of image a taken to the plane and to image b, in stored
//!   pixels, whitened by the first-order effect of the noise of both points (so it is the transfer
//!   error of [`parallaxcraft_geometry::homography`], bound to one plane);
//! - Levenberg–Marquardt with Cauchy weights, then the cost: the squared residuals of every match,
//!   each cut at the threshold of the search. The set of matches is the same for every candidate,
//!   so the costs compare.
//!
//! The start of an adjustment: the homography of the pair with the most inliers is decomposed (at
//! most two admissible planes), and the other views join through the homographies of their pairs,
//! the richest first. Both planes are adjusted, the lower cost stays.

use nalgebra::{DMatrix, DVector, Matrix2, Matrix3, Rotation3, Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_geometry::batch::RayPairs;
use parallaxcraft_geometry::homography::{self, SignedMap};
use parallaxcraft_geometry::observation::{RayObservation, RayPair, skew};
use parallaxcraft_geometry::ransac;
use parallaxcraft_geometry::sample::{Sampler, mix_seed};

use crate::verify::PlaneProblem;

/// The stated values of the plane adjustment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneSettings {
    /// The sample cap of a pair's homography.
    pub samples: u32,
    /// The standard deviation of the prior of k1 around 0.
    pub k1_sigma: f64,
    /// The scale of the Cauchy weights ÷ the threshold.
    pub robust: f64,
    /// The Levenberg–Marquardt steps of each start before the better one goes on, and of that one
    /// after it, at most.
    pub steps: [u32; 2],
    /// A step that lowers the cost by less than this share of it is the last.
    pub gain: f64,
    /// The matches of a pair, at most (thinned evenly).
    pub matches: usize,
}

impl Default for PlaneSettings {
    fn default() -> Self {
        Self { samples: 500, k1_sigma: 0.2, robust: 0.5, steps: [10, 30], gain: 1e-5, matches: 150 }
    }
}

/// One planar pair: its views, and its matches as stored pixels of a and b.
#[derive(Clone, Debug)]
pub struct PlanePair {
    pub views: [usize; 2],
    pub matches: Vec<[Vector2<f64>; 2]>,
    pub seed: u64,
}

/// The adjustment of one candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneFit {
    /// The sum over all matches of the squared residual, cut at the squared threshold, pixels².
    pub cost: f64,
    /// The matches within the threshold.
    pub inliers: u32,
    /// The inliers of the pairs' own homographies: what one plane must explain.
    pub expected: u32,
    /// The pairs with enough of them, and the views those pairs join.
    pub pairs: u32,
    pub views: u32,
    /// The largest distance between two view centres ÷ the mean distance of the plane.
    pub baseline: f64,
    pub k1: f64,
}

/// A view of the plane z = 0: `x_camera = rotation · (X, Y, 0) + translation`.
#[derive(Clone, Copy, Debug)]
struct PlaneView {
    rotation: Matrix3<f64>,
    translation: Vector3<f64>,
}

impl PlaneView {
    /// The map from the plane's (X, Y, 1) to the camera.
    fn map(&self) -> Matrix3<f64> {
        Matrix3::from_columns(&[
            self.rotation.column(0).into_owned(),
            self.rotation.column(1).into_owned(),
            self.translation,
        ])
    }

    /// The view whose map is nearest to `m` up to a positive scale (Zhang 2000 §3.1, Appendix C).
    fn nearest(m: &Matrix3<f64>) -> Option<Self> {
        let (a, b): (Vector3<f64>, Vector3<f64>) = (m.column(0).into(), m.column(1).into());
        let scale = 0.5 * (a.norm() + b.norm());
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        // The orthonormal pair nearest to (a, b), in the plane they span.
        let (a, b) = (a / scale, b / scale);
        let (sum, difference) = (a.try_normalize(1e-9)?, b.try_normalize(1e-9)?);
        let p = (sum + difference).try_normalize(1e-9)?;
        let q = (sum - difference).try_normalize(1e-9)?;
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let (r1, r2) = ((p + q) * half, (p - q) * half);
        let rotation = Matrix3::from_columns(&[r1, r2, r1.cross(&r2)]);
        Some(Self { rotation, translation: m.column(2) / scale })
    }

    /// The view after a small motion `(ω, v)` in the camera's frame.
    fn moved(&self, w: &Vector3<f64>, v: &Vector3<f64>) -> Self {
        let r = Rotation3::new(*w);
        Self { rotation: r * self.rotation, translation: r * self.translation + v }
    }

    fn centre(&self) -> Vector3<f64> {
        -(self.rotation.transpose() * self.translation)
    }
}

/// A match through the candidate camera: the ray of a with ∂ray/∂pixel and ∂ray/∂k1, and the
/// stored pixel of b; the same with the images changed over is the second direction.
#[derive(Clone, Copy)]
struct Observed {
    ray: RayObservation,
    d_k1: Vector3<f64>,
}

/// The column of k1 in the derivatives of a projection.
const K1: usize = 3;

fn observe(camera: &Camera, pixel: &Vector2<f64>) -> Option<Observed> {
    let ray = camera.back_project(pixel).ok()?.direction.into_inner();
    let d = camera.project_with_derivatives(&ray)?;
    let ray = RayObservation::new(ray, &d.d_point)?;
    Some(Observed { ray, d_k1: -(ray.d_pixel * d.d_terms.column(K1)) })
}

/// The residual of a match from a to b, whitened, with its derivatives with respect to the motion
/// of view a, of view b, and k1.
struct Residual {
    r: Vector2<f64>,
    d_a: nalgebra::Matrix2x6<f64>,
    d_b: nalgebra::Matrix2x6<f64>,
    d_k1: Vector2<f64>,
}

/// `whole`: with the derivatives (else they are zero).
fn residual(
    camera: &Camera,
    a: &Observed,
    to_plane: &Matrix3<f64>,
    map_b: &Matrix3<f64>,
    pixel_b: &Vector2<f64>,
    whole: bool,
) -> Option<Residual> {
    // The plane point of the ray: (X, Y, 1) · q.z, with q.z > 0 in front of a.
    let q = to_plane * a.ray.ray;
    if !(q.z > 0.0 && q.z.is_finite()) {
        return None;
    }
    let p = map_b * q;
    let d = camera.project_with_derivatives(&p)?;
    let transfer = map_b * to_plane;
    // The noise of the pixel of a, carried to b, beside the noise of the pixel of b.
    let carried: Matrix2<f64> = d.d_point * transfer * a.ray.d_pixel;
    let covariance = Matrix2::identity() + carried * carried.transpose();
    let whiten = covariance.cholesky()?.l().try_inverse()?;
    let r = whiten * (d.pixel - pixel_b);
    if !whole {
        let zero = nalgebra::Matrix2x6::zeros();
        return Some(Residual { r, d_a: zero, d_b: zero, d_k1: Vector2::zeros() });
    }
    let out = whiten * d.d_point;
    let (mut d_a, mut d_b) = (nalgebra::Matrix2x6::zeros(), nalgebra::Matrix2x6::zeros());
    d_a.fixed_view_mut::<2, 3>(0, 0).copy_from(&(out * transfer * skew(&a.ray.ray)));
    d_a.fixed_view_mut::<2, 3>(0, 3).copy_from(&(-q.z * (out * transfer)));
    d_b.fixed_view_mut::<2, 3>(0, 0).copy_from(&(-(out * skew(&p))));
    d_b.fixed_view_mut::<2, 3>(0, 3).copy_from(&(q.z * out));
    let d_k1 = out * transfer * a.d_k1 + whiten * d.d_terms.column(K1);
    Some(Residual { r, d_a, d_b, d_k1 })
}

/// The adjustment of a set of views on the pairs of one plane.
struct Adjustment<'a> {
    pairs: &'a [PlanePair],
    /// The camera of a k1 (at the candidate's f).
    camera: &'a dyn Fn(f64) -> Option<Camera>,
    /// The inlier threshold, pixels.
    threshold: f64,
    s: &'a PlaneSettings,
}

#[derive(Clone)]
struct State {
    views: Vec<Option<PlaneView>>,
    k1: f64,
}

/// The sums of one evaluation: the robust cost and the normal equations.
struct Normal {
    cost: f64,
    h: DMatrix<f64>,
    g: DVector<f64>,
}

impl Adjustment<'_> {
    /// Calls `visit` with the residual of each match in each direction (none: it cannot be taken
    /// over, or the growth did not reach one of its views), its pair, and its views (from, to).
    fn each(
        &self,
        state: &State,
        whole: bool,
        mut visit: impl FnMut(usize, [usize; 2], Option<Residual>),
    ) -> Option<()> {
        let camera = (self.camera)(state.k1)?;
        let maps: Vec<Option<(Matrix3<f64>, Matrix3<f64>)>> = state
            .views
            .iter()
            .map(|v| v.as_ref().and_then(|v| v.map().try_inverse().map(|i| (v.map(), i))))
            .collect();
        for (k, pair) in self.pairs.iter().enumerate() {
            let [i, j] = pair.views;
            let (Some(a), Some(b)) = (&maps[i], &maps[j]) else {
                for _ in &pair.matches {
                    visit(k, [i, j], None);
                    visit(k, [j, i], None);
                }
                continue;
            };
            for [pa, pb] in &pair.matches {
                let (oa, ob) = (observe(&camera, pa), observe(&camera, pb));
                let forward = oa.and_then(|o| residual(&camera, &o, &a.1, &b.0, pb, whole));
                let back = ob.and_then(|o| residual(&camera, &o, &b.1, &a.0, pa, whole));
                visit(k, [i, j], forward);
                visit(k, [j, i], back);
            }
        }
        Some(())
    }

    fn evaluate(&self, state: &State) -> Option<Normal> {
        let n = 6 * state.views.len() + 1;
        let scale = self.s.robust * self.threshold;
        // Past this a residual counts as one at the threshold's fourfold: no pull, a fixed cost.
        let lost = scale * scale * (1.0 + (4.0 * self.threshold / scale).powi(2)).ln();
        let prior = 1.0 / self.s.k1_sigma;
        let mut cost = (state.k1 * prior).powi(2);
        let mut h = DMatrix::<f64>::zeros(n, n);
        let mut g = DVector::<f64>::zeros(n);
        h[(n - 1, n - 1)] = prior * prior;
        g[n - 1] = state.k1 * prior * prior;
        self.each(state, true, |_, [from, to], r| {
            let Some(r) = r else {
                cost += lost;
                return;
            };
            let e2 = r.r.norm_squared() / (scale * scale);
            cost += scale * scale * (1.0 + e2).ln();
            let w = 1.0 / (1.0 + e2);
            let (f, t) = (6 * from, 6 * to);
            let mut add = |row: usize, column: usize, m: nalgebra::Matrix6<f64>| {
                let mut view = h.fixed_view_mut::<6, 6>(row, column);
                view += m;
            };
            add(f, f, w * r.d_a.transpose() * r.d_a);
            add(t, t, w * r.d_b.transpose() * r.d_b);
            let cross = w * r.d_a.transpose() * r.d_b;
            add(f, t, cross);
            add(t, f, cross.transpose());
            for (at, d) in [(f, &r.d_a), (t, &r.d_b)] {
                let (c, b) = (w * d.transpose() * r.d_k1, w * d.transpose() * r.r);
                for k in 0..6 {
                    h[(at + k, n - 1)] += c[k];
                    h[(n - 1, at + k)] += c[k];
                    g[at + k] += b[k];
                }
            }
            h[(n - 1, n - 1)] += w * r.d_k1.norm_squared();
            g[n - 1] += w * r.d_k1.dot(&r.r);
        })?;
        cost.is_finite().then_some(Normal { cost, h, g })
    }

    /// Levenberg–Marquardt from `state`, at most `steps` steps: the state with its robust cost. The
    /// damping also holds what the plane leaves free (its own position, direction and scale), and
    /// views without a pair.
    fn run(&self, mut state: State, steps: u32) -> Option<(f64, State)> {
        let mut now = self.evaluate(&state)?;
        let mut damping = 1e-3;
        for _ in 0..steps {
            let (h, g) = (&now.h, &now.g);
            let mut a = h.clone();
            for k in 0..a.nrows() {
                a[(k, k)] += damping * h[(k, k)] + 1e-9 * h[(k, k)].max(1.0);
            }
            let next = a.cholesky().map(|c| c.solve(&(-g))).and_then(|d| {
                let mut next = state.clone();
                for (k, v) in next.views.iter_mut().enumerate() {
                    if let Some(view) = v {
                        let at = |o: usize| Vector3::new(d[6 * k + o], d[6 * k + o + 1], d[6 * k + o + 2]);
                        *view = view.moved(&at(0), &at(3));
                    }
                }
                next.k1 += d[d.len() - 1];
                self.evaluate(&next).filter(|e| e.cost < now.cost).map(|e| (next, e))
            });
            match next {
                Some((next, sums)) => {
                    let last = now.cost - sums.cost <= self.s.gain * now.cost;
                    (state, now) = (next, sums);
                    damping = (damping * 0.2).max(1e-9);
                    if last {
                        break;
                    }
                }
                None => {
                    damping *= 10.0;
                    if damping > 1e6 {
                        break;
                    }
                }
            }
        }
        Some((now.cost, state))
    }
}

/// The homography of a pair between the rays of the candidate camera, and its inliers.
struct PairMap {
    map: SignedMap,
    rays: RayPairs,
    inliers: Vec<usize>,
}

fn pair_map(pair: &PlanePair, camera: &Camera, settings: &ransac::Settings) -> Option<PairMap> {
    let rays: Vec<RayPair> = pair
        .matches
        .iter()
        .filter_map(|[a, b]| Some(RayPair { a: observe(camera, a)?.ray, b: observe(camera, b)?.ray }))
        .collect();
    let rays = RayPairs::from(rays);
    let found =
        ransac::lo_ransac(&PlaneProblem(&rays), settings, &mut Sampler::new(mix_seed(&[pair.seed, 7])))?;
    Some(PairMap { map: found.model, rays, inliers: found.inliers })
}

/// The starts of an adjustment: the views of the plane that the richest pair sees, for each of its
/// admissible poses, each grown over the homographies of the other pairs.
fn starts(pairs: &[PlanePair], maps: &[Option<PairMap>], views: usize) -> Vec<Vec<Option<PlaneView>>> {
    let mut order: Vec<usize> = (0..pairs.len()).filter(|&k| maps[k].is_some()).collect();
    let count = |k: usize| maps[k].as_ref().map_or(0, |m| m.inliers.len());
    order.sort_by_key(|&k| (std::cmp::Reverse(count(k)), k));
    let Some(first) = order.first().and_then(|&k| maps[k].as_ref().map(|m| (k, m))) else {
        return Vec::new();
    };
    let (seed, m) = first;
    homography::decompose(&m.map, &m.rays, &m.inliers)
        .iter()
        .filter_map(|pose| {
            // H ~ R + t nᵀ ÷ d: the plane normal in view a from what H adds to R.
            let h = m.map.signed();
            let s = nalgebra::SVD::try_new(h, false, false, f64::EPSILON, 1000)?.singular_values[1];
            let normal = ((h / s - pose.rotation).transpose() * pose.translation).try_normalize(1e-9)?;
            let basis = parallaxcraft_geometry::observation::tangent_basis(&normal);
            // The plane at distance 1 from view a, its origin the point nearest to the view.
            let first = PlaneView {
                rotation: Matrix3::from_columns(&[
                    basis.column(0).into_owned(),
                    basis.column(1).into_owned(),
                    basis.column(0).cross(&basis.column(1)),
                ]),
                translation: normal,
            };
            let mut out = vec![None; views];
            out[pairs[seed].views[0]] = Some(first);
            while let Some((to, map)) = order.iter().find_map(|&k| {
                let map = maps[k].as_ref()?.map.signed();
                let [a, b] = pairs[k].views;
                match (&out[a], &out[b]) {
                    (Some(v), None) => Some((b, map * v.map())),
                    (None, Some(v)) => Some((a, map.try_inverse()? * v.map())),
                    _ => None,
                }
            }) {
                // A view whose homography gives no pose ends the growth: the adjustment needs all.
                out[to] = Some(PlaneView::nearest(&map)?);
            }
            Some(out)
        })
        .collect()
}

/// The adjustment of the views of one plane at one candidate f: `camera` gives the candidate
/// camera of a k1, `threshold` is the inlier threshold in pixels, and `min_inliers` the fewest
/// inliers of a pair that counts. `None` when the matches give no start or no camera.
pub fn fit(
    pairs: &[PlanePair],
    views: usize,
    camera: &dyn Fn(f64) -> Option<Camera>,
    threshold: f64,
    min_inliers: usize,
    s: &PlaneSettings,
) -> Option<PlaneFit> {
    let plain = camera(0.0)?;
    let ransac = ransac::Settings { threshold, confidence: 0.999, max_samples: s.samples, lo_rounds: 4 };
    let maps: Vec<Option<PairMap>> = pairs
        .iter()
        .map(|p| pair_map(p, &plain, &ransac).filter(|m| m.inliers.len() >= min_inliers))
        .collect();
    let adjustment = Adjustment { pairs, camera, threshold, s };
    // Both planes for a few steps, then the better one to its end.
    let mut best: Option<(f64, State)> = None;
    for views in starts(pairs, &maps, views) {
        let Some((cost, state)) = adjustment.run(State { views, k1: 0.0 }, s.steps[0]) else { continue };
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, state));
        }
    }
    let (_, state) = adjustment.run(best?.1, s.steps[1])?;
    let limit = threshold * threshold;
    let (mut cost, mut inliers) = (0.0, vec![0u32; pairs.len()]);
    adjustment.each(&state, false, |k, [from, to], r| {
        let e2 = r.map_or(limit, |r| r.r.norm_squared());
        cost += 0.5 * e2.min(limit);
        // A match counts once, in its own direction.
        inliers[k] += u32::from([from, to] == pairs[k].views && e2 < limit);
    })?;
    let counted: Vec<usize> = (0..pairs.len()).filter(|&k| inliers[k] as usize >= min_inliers).collect();
    let mut joined: Vec<usize> = counted.iter().flat_map(|&k| pairs[k].views).collect();
    joined.sort_unstable();
    joined.dedup();
    let seen: Vec<PlaneView> = joined.iter().filter_map(|&v| state.views[v]).collect();
    let spread = seen
        .iter()
        .flat_map(|a| seen.iter().map(move |b| (a.centre() - b.centre()).norm()))
        .fold(0.0, f64::max);
    let height = seen.iter().map(|v| v.centre().z.abs()).sum::<f64>() / seen.len().max(1) as f64;
    Some(PlaneFit {
        cost,
        inliers: inliers.iter().sum(),
        expected: maps.iter().flatten().map(|m| m.inliers.len() as u32).sum(),
        pairs: counted.len() as u32,
        views: joined.len() as u32,
        baseline: if height > 0.0 { spread / height } else { 0.0 },
        k1: state.k1,
    })
}
