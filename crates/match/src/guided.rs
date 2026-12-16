//! Guided matching: the second matching pass of a verified pair (plans/fv/sparse.md §5.4 row
//! "Guided matching"; plans/fv/platform.md §5.16), written from the epipolar and transfer
//! geometry of Hartley and Zisserman 2004 (ch. 9 and 13), with the guided search of Shah,
//! Srivastava and Narayanan 2015 ("Geometry-aware feature matching for structure from motion
//! applications") as the idea; the band, its bound and the rules inside it are ours.
//!
//! The pair's verified model sets a search band in image b for each location of image a, of the
//! width θ of the threshold of the pair's kept inliers in stored pixels (the outcome's
//! `inlier_threshold_px`: the ladder's θ* or wider, [`Settings::keep`]), by the support kind:
//!
//! - an essential matrix: the band about the epipolar plane, `e(a, b) ≤ θ` with e the
//!   first-order epipolar error on rays ([`essential::epipolar_error`]);
//! - a fundamental matrix (two frame sensors): its first-order error on undistorted pixels,
//!   through the derivative of the undistortion ([`fundamental::epipolar_error`]);
//! - a plane or a pure rotation: a neighbourhood of the transferred ray,
//!   `e(a, b)² ≤ θ²` with the first-order transfer error ([`homography::transfer_error_sq`]).
//!   No translation is derived from these models.
//!
//! Inside the band the rules of the descriptor search act unchanged ([`crate::search`]): the
//! location distance (the smallest key point distance, lower feature ids on a tie), the best two
//! distinct locations on each side ranked by (distance, location id), the mutual check and the
//! ratio test for 0.8 in both directions, with the second-best location of the band. The
//! matches it gives are mutual, so one-to-one. A band that holds one location has no second:
//! there the ratio test takes the pair's reference distance instead, the median distance from
//! an inlier of the first verification to its nearest non-match in the image
//! ([`lone_reference`]). A repeated texture whose twin lies outside the band is then matched,
//! while a lone location whose descriptor is as far as a non-match is not.
//!
//! **The screen.** Testing every location pair with the full first-order error costs too much
//! (12,000² pairs), so a cheap test on unit rays in `f32` comes first, which never rejects a
//! pair inside the band. For an essential matrix scaled to unit Frobenius norm (so ‖E‖₂ ≤ 1),
//! `q = r_bᵀ E r_a` and its gradient with respect to the four stored pixel coordinates,
//! `[(Eᵀ r_b)ᵀ ∂r_a/∂p_a, (E r_a)ᵀ ∂r_b/∂p_b]`, has norm at most `ρ_a + ‖E r_a‖ ρ_b`, with ρ the
//! largest radians per stored pixel of the ray (the Frobenius norm of `∂r/∂p`, the largest of
//! image b). So `e ≤ θ` implies `|q| ≤ θ (ρ_a + ‖E r_a‖ ρ_b)`, the screen. A fundamental
//! matrix is screened by the same rule on rays with `K_bᵀ F K_a`, and a map by the angle between
//! the transferred and the observed ray, `≤ θ (ρ_b + κ ρ_a)` with κ the map's largest
//! stretch at the ray; for these two the first-order errors are of other functions of the same
//! constraint, so the screen takes twice its bound. The screen's `f32` sums are widened by a
//! stated relative margin.
//!
//! The pass gives the guided matches only; [`merge`] joins them with the pair's candidates for
//! the second verification, and flags the inliers that the descriptor search did not give:
//! they are counted apart and are never evidence for a critical link (sparse §5.4).
//!
//! **Agreement with the first inliers.** The ratio test inside a band competes only with the few
//! locations of the band, and the band follows the start calibration, which leaves the lens
//! distortion out: the true match can lie outside the band while a wrong location inside it
//! passes. So a guided match must also agree with the first verification's inliers in the
//! change of key point orientation and of scale between the two images: within
//! [`AGREEMENT_SPREADS`] robust spreads of their centre ([`Agreement`]). On `phone-28` (pxc-ee2n)
//! a quarter of the guided inliers without this rule were more than 4 px off the reference
//! run's two-view geometry (searched inliers: 0.8 %), with a median orientation change 79° off
//! the pair's (correct guided matches: 11°), and they turned the two weakest views by 3–5°.

use std::ops::Range;

use nalgebra::Matrix3;
use parallaxcraft_artifact::matches::{CandidateMatch, FeatureSet, SupportKind, VerifyOutcome};
use parallaxcraft_camera::Camera;
use parallaxcraft_camera::CameraModel;
use parallaxcraft_geometry::essential;
use parallaxcraft_geometry::fundamental;
use parallaxcraft_geometry::homography::{self, SignedMap};
use parallaxcraft_geometry::observation::{RayObservation, RayPair};
use parallaxcraft_geometry::pixel::{PixelObservation, PixelPair};

use crate::nearest::{Grid2, KdTree};
use crate::search::{EMPTY, Local, LocalGroup, Rows, Rule, Top2, accept, accept_by, distance, tops_local};
use crate::verify::{Models, Settings, Verification, View, start_matrix, undistorted, verify, verify_from};

/// The search method recorded for guided matches.
pub const SEARCH: &str = "guided_band";
/// The relative margin of the screen's `f32` sums.
const SCREEN_MARGIN: f32 = 1e-3;
/// The factor of the screen bound for a fundamental matrix and a map (see the module text).
const OTHER_FUNCTION: f64 = 2.0;
/// A guided match agrees with the first inliers when its orientation change and its log scale
/// change each lie within this many robust spreads of theirs ([`Agreement`]). Measured on
/// `phone-28` against 2 and 1.5 (pxc-ee2n): the tighter limits leave the same share of wrong
/// guided inliers (3.2–3.4 % against 2.9 %) and drop guided matches that pin the principal
/// point (cy 6 px from the reference's at 3, 20 px at 2 and 1.5).
pub const AGREEMENT_SPREADS: f64 = 3.0;
/// The smallest spreads used: 2° of orientation change and 5 % of scale change (a pair whose
/// first inliers agree more closely than key point noise would otherwise reject true matches).
const MIN_ANGLE_SPREAD: f64 = 2.0 * std::f64::consts::PI / 180.0;
const MIN_SCALE_SPREAD: f64 = 0.05;
/// The fewest first inliers that give the agreement; a pair with fewer gets no guided pass.
const MIN_AGREEMENT_INLIERS: usize = 8;

/// The angle in (−π, π].
fn wrap(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    let r = (a + std::f64::consts::PI).rem_euclid(t) - std::f64::consts::PI;
    if r <= -std::f64::consts::PI { r + t } else { r }
}

/// The median of values (sorted in place); NaN when empty.
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// The key of the total order of `f64` ([`f64::total_cmp`]) as an integer.
fn total_key(v: f64) -> i64 {
    let k = v.to_bits() as i64;
    k ^ (((k >> 63) as u64) >> 1) as i64
}

/// Batcher's odd-even merge sort of eight values (19 comparators).
#[rustfmt::skip]
const EIGHT_NETWORK: [(usize, usize); 19] = [
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
    (0, 4), (1, 5), (2, 6), (3, 7), (2, 4), (3, 5), (1, 2), (3, 4), (5, 6),
];

/// [`median`] of eight values, the same bits, by a sorting network on the keys of the total
/// order (no branch on the values); other lengths by [`median`].
fn median_of_eight(v: &mut [f64]) -> f64 {
    let Ok(v8) = <&mut [f64; 8]>::try_from(&mut *v) else { return median(v) };
    let mut k = v8.map(total_key);
    for (i, j) in EIGHT_NETWORK {
        let (lo, hi) = (k[i].min(k[j]), k[i].max(k[j]));
        (k[i], k[j]) = (lo, hi);
    }
    let value = |key: i64| f64::from_bits((key ^ (((key >> 63) as u64) >> 1) as i64) as u64);
    0.5 * (value(k[3]) + value(k[4]))
}

/// How a pair's first inliers change key point orientation and scale from image a to image b:
/// the centre of the orientation changes (the direction of their mean unit vector), the median
/// log scale ratio, and the median absolute deviation of each from its centre (at least the
/// stated floors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Agreement {
    pub angle: f64,
    pub angle_spread: f64,
    pub scale: f64,
    pub scale_spread: f64,
}

impl Agreement {
    /// The orientation and log scale change of a match.
    fn change(m: &CandidateMatch, a: &FeatureSet, b: &FeatureSet) -> Option<(f64, f64)> {
        let (pa, pb) = (a.keypoints.get(m.feature_a as usize)?, b.keypoints.get(m.feature_b as usize)?);
        let ratio = f64::from(pb.sigma) / f64::from(pa.sigma);
        let angle = wrap(f64::from(pb.orientation) - f64::from(pa.orientation));
        (ratio.is_finite() && ratio > 0.0 && angle.is_finite()).then(|| (angle, ratio.ln()))
    }

    /// The agreement of a pair's first inliers; `None` with fewer than
    /// [`MIN_AGREEMENT_INLIERS`] usable inliers.
    pub fn of(inliers: &[CandidateMatch], a: &FeatureSet, b: &FeatureSet) -> Option<Agreement> {
        let changes: Vec<(f64, f64)> = inliers.iter().filter_map(|m| Self::change(m, a, b)).collect();
        if changes.len() < MIN_AGREEMENT_INLIERS {
            return None;
        }
        let (s, c) = changes.iter().fold((0.0, 0.0), |(s, c), (t, _)| (s + t.sin(), c + t.cos()));
        let angle = s.atan2(c);
        let scale = median(&mut changes.iter().map(|(_, l)| *l).collect::<Vec<_>>());
        let angle_spread =
            median(&mut changes.iter().map(|(t, _)| wrap(t - angle).abs()).collect::<Vec<_>>());
        let scale_spread = median(&mut changes.iter().map(|(_, l)| (l - scale).abs()).collect::<Vec<_>>());
        Some(Agreement {
            angle,
            angle_spread: angle_spread.max(MIN_ANGLE_SPREAD),
            scale,
            scale_spread: scale_spread.max(MIN_SCALE_SPREAD),
        })
    }

    /// A match agrees: its orientation and log scale change each within
    /// [`AGREEMENT_SPREADS`] spreads of the centre.
    pub fn agrees(&self, m: &CandidateMatch, a: &FeatureSet, b: &FeatureSet) -> bool {
        Self::change(m, a, b).is_some_and(|(t, l)| {
            wrap(t - self.angle).abs() <= AGREEMENT_SPREADS * self.angle_spread
                && (l - self.scale).abs() <= AGREEMENT_SPREADS * self.scale_spread
        })
    }
}

/// The locations of one image: the key point range of each (key points are ordered by
/// location), the ray of its position, the undistorted pixel for a frame sensor, and the rays as
/// `f32` columns for the screen (NaN where the position does not back-project).
struct Located {
    ranges: Vec<Range<usize>>,
    rays: Vec<Option<RayObservation>>,
    pixels: Vec<Option<PixelObservation>>,
    columns: [Vec<f32>; 3],
    /// The largest radians per stored pixel over the image's rays.
    rho_max: f64,
}

/// The ray of a stored pixel with its derivative, and its radians per stored pixel.
fn observe(camera: &Camera, x: f32, y: f32) -> Option<(RayObservation, f64)> {
    let ray = camera.back_project(&nalgebra::Vector2::new(f64::from(x), f64::from(y))).ok()?;
    let d = camera.project_with_derivatives(&ray.direction.into_inner())?;
    let o = RayObservation::new(ray.direction.into_inner(), &d.d_point)?;
    let rho = o.d_pixel.norm();
    rho.is_finite().then_some((o, rho))
}

/// The key point range of each location of a set.
fn location_ranges(set: &FeatureSet) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::with_capacity(set.header.locations as usize);
    for (k, p) in set.keypoints.iter().enumerate() {
        // Key points are ordered by location, ids from 0 with no gap (the kind's check).
        if ranges.len() as u32 == p.location + 1
            && let Some(r) = ranges.last_mut()
        {
            r.end = k + 1;
        } else {
            ranges.push(k..k + 1);
        }
    }
    ranges
}

fn locate(set: &FeatureSet, camera: &Camera, pixels: bool) -> Located {
    let ranges = location_ranges(set);
    let n = ranges.len();
    let mut out = Located {
        ranges,
        rays: Vec::with_capacity(n),
        pixels: Vec::with_capacity(n),
        columns: [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)],
        rho_max: 0.0,
    };
    for r in &out.ranges {
        let p = &set.keypoints[r.start];
        let seen = observe(camera, p.x, p.y);
        let ray = seen.map(|(o, rho)| {
            out.rho_max = out.rho_max.max(rho);
            o
        });
        let pixel = if pixels { ray.and_then(|o| undistorted(camera, &o.ray)) } else { None };
        for (c, k) in out.columns.iter_mut().zip(0..3) {
            c.push(ray.map_or(f32::NAN, |o| o.ray[k] as f32));
        }
        out.rays.push(ray);
        out.pixels.push(pixel);
    }
    out
}

/// The band of a verified model.
enum Band {
    Epipolar(Matrix3<f64>),
    Fundamental { f: Matrix3<f64>, screen: Matrix3<f64> },
    Map(SignedMap),
}

fn matrix(m: &[f64; 9]) -> Matrix3<f64> {
    Matrix3::from_row_slice(m)
}

fn unit_frobenius(m: Matrix3<f64>) -> Option<Matrix3<f64>> {
    let n = m.norm();
    (n.is_finite() && n > 0.0).then(|| m / n)
}

impl Band {
    fn of(outcome: &VerifyOutcome, ca: &Camera, cb: &Camera) -> Option<(Band, f64)> {
        let VerifyOutcome::Verified { support, model, sign, inlier_threshold_px, fundamental, .. } = outcome
        else {
            return None;
        };
        let band = match (support, fundamental) {
            (SupportKind::General, Some(f)) => {
                let f = matrix(f);
                let screen = unit_frobenius(start_matrix(cb).transpose() * f * start_matrix(ca))?;
                Band::Fundamental { f, screen }
            }
            (SupportKind::General, None) => Band::Epipolar(unit_frobenius(matrix(model))?),
            (SupportKind::Planar | SupportKind::Rotation, _) => {
                Band::Map(SignedMap { matrix: matrix(model), sign: *sign })
            }
        };
        Some((band, *inlier_threshold_px))
    }
}

/// The reference distance of a band with one location: the median over `inliers` (the first
/// verification's) of the smaller second-best distance of the descriptor search, the distance to
/// the nearest non-match. [`EMPTY`] when no inlier has one (a lone location then never passes).
pub fn lone_reference(inliers: &[CandidateMatch]) -> u32 {
    let mut d: Vec<u32> = inliers.iter().map(|m| m.d2_a.min(m.d2_b)).filter(|d| *d != EMPTY).collect();
    if d.is_empty() {
        return EMPTY;
    }
    let mid = d.len() / 2;
    *d.select_nth_unstable(mid).1
}

/// The guided matches of a verified pair (by location of a), or `None` when its outcome is not
/// verified, a camera is missing, or `cancelled` is set (checked every 256 locations). `lone` is
/// the second distance of a band that holds one location ([`lone_reference`]).
pub fn search(
    a: &FeatureSet,
    b: &FeatureSet,
    ca: &Camera,
    cb: &Camera,
    outcome: &VerifyOutcome,
    lone: u32,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    let (band, theta) = Band::of(outcome, ca, cb)?;
    // Sets read without their descriptors (key points only) give no guided match.
    if a.descriptors.len() != a.keypoints.len() || b.descriptors.len() != b.keypoints.len() {
        return Some(Vec::new());
    }
    let pixels = matches!(band, Band::Fundamental { .. });
    let (la, lb) = (locate(a, ca, pixels), locate(b, cb, pixels));
    let mut top_a = vec![Top2::NONE; la.ranges.len()];
    let mut top_b = vec![Top2::NONE; lb.ranges.len()];
    let [bx, by, bz] = &lb.columns;
    let mut hits: Vec<usize> = Vec::new();
    let mut dots = vec![0f32; lb.ranges.len()];
    for (i, ray_a) in la.rays.iter().enumerate() {
        if i % 256 == 0 && cancelled() {
            return None;
        }
        let Some(oa) = ray_a else { continue };
        let rho_a = oa.d_pixel.norm();
        // The screen: a direction and a bound; epipolar kinds bound |d · r_b|, maps 1 − d · r_b.
        let (d, bound, epipolar) = match &band {
            Band::Epipolar(e) => {
                let n = e * oa.ray;
                (n, theta * (rho_a + n.norm() * lb.rho_max), true)
            }
            Band::Fundamental { screen, .. } => {
                let n = screen * oa.ray;
                (n, OTHER_FUNCTION * theta * (rho_a + n.norm() * lb.rho_max), true)
            }
            Band::Map(m) => {
                let h = m.signed() * oa.ray;
                let norm = h.norm();
                if !(norm.is_finite() && norm > 0.0) {
                    continue;
                }
                let kappa = m.matrix.norm() / norm;
                let angle = OTHER_FUNCTION * theta * (lb.rho_max + kappa * rho_a);
                // 1 − cos(angle) for the angle bound (all of the sphere past π).
                let gap = if angle >= std::f64::consts::PI { 2.0 } else { 1.0 - angle.cos() };
                (h / norm, gap, false)
            }
        };
        let (dx, dy, dz) = (d.x as f32, d.y as f32, d.z as f32);
        let bound = (bound as f32) * (1.0 + SCREEN_MARGIN) + f32::EPSILON;
        // The dot products in one pass the compiler can vectorise, then the few that pass.
        for (((t, x), y), z) in dots.iter_mut().zip(bx).zip(by).zip(bz) {
            *t = dx * x + dy * y + dz * z;
        }
        hits.clear();
        if epipolar {
            hits.extend(dots.iter().enumerate().filter(|(_, t)| t.abs() <= bound).map(|(j, _)| j));
        } else {
            hits.extend(dots.iter().enumerate().filter(|(_, t)| 1.0 - **t <= bound).map(|(j, _)| j));
        }
        for &j in &hits {
            let Some(ob) = &lb.rays[j] else { continue };
            let inside = match &band {
                Band::Epipolar(e) => {
                    essential::epipolar_error(e, &RayPair { a: *oa, b: *ob }).is_some_and(|x| x <= theta)
                }
                Band::Fundamental { f, .. } => match (&la.pixels[i], &lb.pixels[j]) {
                    (Some(pa), Some(pb)) => fundamental::epipolar_error(f, &PixelPair { a: *pa, b: *pb })
                        .is_some_and(|x| x <= theta),
                    _ => false,
                },
                Band::Map(m) => homography::transfer_error_sq(m, &RayPair { a: *oa, b: *ob })
                    .is_some_and(|x| x <= theta * theta),
            };
            if !inside {
                continue;
            }
            for fa in la.ranges[i].clone() {
                for fb in lb.ranges[j].clone() {
                    let dist = distance(&a.descriptors[fa], &b.descriptors[fb]);
                    top_a[i].update(dist, j as u32, fa as u32, fb as u32);
                    top_b[j].update(dist, i as u32, fa as u32, fb as u32);
                }
            }
        }
    }
    for t in top_a.iter_mut().chain(top_b.iter_mut()) {
        if t.best.loc != EMPTY && t.second.loc == EMPTY {
            t.second.d = lone;
        }
    }
    accept(&top_a, &top_b)
}

/// The tiles of the transfer search: the tile side ÷ the larger side of image b, and the reach,
/// in tiles, of the window around the tile of a location's carried place (the window holds
/// (2 reach + 1)² tiles). Every place within `reach` tile sides of the carried place along x and y
/// is in the window.
///
/// The default, 1/16 with reach 1 (pxc-35qk). Smaller tiles were tried (pxc-oa57) and lost: on
/// the verification tasks of gopro-415 1/48 took 22 % less CPU (1/24 12 %, 1/32 17 %) and kept
/// 46 % more guided inliers, as the ratio test against fewer local candidates passes more, but
/// after C2's tracks gopro-415 kept 9 % fewer tie points (176,226 to 160,357) and its C3 cameras
/// moved from the reference run's (centre error at the 90th percentile 0.054 camera spacings
/// against 0.040), synthetic-ring24 kept 6.7 % fewer (its cameras 0.022° from the truth against
/// 0.012°). A wider window where the nearest first inliers disagree on the motion won the ring
/// back but most of the time. Reach 2 at 1/32 or 1/40 gains little: the kernel works in whole
/// blocks of 16 places of b, and the finer tiles give it shorter runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileWindow {
    pub share: f64,
    pub reach: u32,
}

impl Default for TileWindow {
    fn default() -> Self {
        Self { share: 1.0 / 16.0, reach: 1 }
    }
}

/// The first inliers around a location whose median motion predicts its place in image b.
pub const TRANSFER_NEIGHBOURS: usize = 8;

/// The position of each location of a set: that of its first key point.
fn location_positions(set: &FeatureSet) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(set.header.locations as usize);
    for p in &set.keypoints {
        if out.len() as u32 == p.location {
            out.push([f64::from(p.x), f64::from(p.y)]);
        }
    }
    out
}

/// The guided matches of a pair by transfer (`guided_search = "tiles"`, pxc-35qk): each location
/// of image a is carried to image b by the median motion of its [`TRANSFER_NEIGHBOURS`] nearest
/// first inliers, and compared with the locations of b in the tile of that place and the tiles
/// around it up to `window.reach` tiles away ([`TileWindow`]). The best two of each location of
/// a and of b over those comparisons make the matches by `rule`, the ratio test against the
/// local candidates only; a location with one candidate takes `lone` as its second distance
/// ([`lone_reference`]). No model of the pair: the motion of the first inliers alone places the
/// search. `rows_a`: the descriptor rows of a when the caller keeps them for several pairs (made
/// here when `None`). `None` on a cancel (checked every 256 locations).
#[allow(clippy::too_many_arguments)]
pub fn search_tiles(
    a: &FeatureSet,
    b: &FeatureSet,
    first: &[CandidateMatch],
    rule: Rule,
    lone: u32,
    window: TileWindow,
    rows_a: Option<&Rows>,
    cancelled: &dyn Fn() -> bool,
) -> Option<Vec<CandidateMatch>> {
    if a.descriptors.len() != a.keypoints.len() || b.descriptors.len() != b.keypoints.len() {
        return Some(Vec::new());
    }
    let anchors: Vec<([f64; 2], [f64; 2])> = first
        .iter()
        .filter_map(|m| {
            let (pa, pb) = (a.keypoints.get(m.feature_a as usize)?, b.keypoints.get(m.feature_b as usize)?);
            Some(([f64::from(pa.x), f64::from(pa.y)], [f64::from(pb.x), f64::from(pb.y)]))
        })
        .filter(|(p, q)| p.iter().chain(q).all(|v| v.is_finite()))
        .collect();
    if anchors.len() < TRANSFER_NEIGHBOURS {
        return Some(Vec::new());
    }
    let placed: Vec<([f64; 2], u32)> = anchors.iter().enumerate().map(|(k, (p, _))| (*p, k as u32)).collect();
    // The grid where it gives the tree's neighbours (finite places), else the tree itself.
    let grid = Grid2::new(&placed);
    let tree = std::cell::OnceCell::new();
    let mut near = Vec::with_capacity(TRANSFER_NEIGHBOURS);
    let ranges_a = location_ranges(a);
    let ranges_b = location_ranges(b);
    let pos_a = location_positions(a);
    let pos_b = location_positions(b);
    let side = f64::from(b.header.width.max(b.header.height));
    let tile = (window.share * side).max(1.0);
    let reach = i64::from(window.reach);
    let cols = (f64::from(b.header.width) / tile).ceil().max(1.0) as i64;
    let rows = (f64::from(b.header.height) / tile).ceil().max(1.0) as i64;
    let cell = |p: [f64; 2]| ((p[0] / tile).floor() as i64, (p[1] / tile).floor() as i64);
    // The key points of b by tile, row after row: neighbouring tiles of one row are one run.
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); (cols * rows) as usize];
    for (p, range) in pos_b.iter().zip(&ranges_b) {
        let (cx, cy) = cell(*p);
        if (0..cols).contains(&cx) && (0..rows).contains(&cy) {
            buckets[(cy * cols + cx) as usize].extend(range.clone().map(|f| f as u32));
        }
    }
    let mut order_b = Vec::with_capacity(b.keypoints.len());
    let mut starts = Vec::with_capacity(buckets.len() + 1);
    for bucket in &buckets {
        starts.push(order_b.len());
        order_b.extend_from_slice(bucket);
    }
    starts.push(order_b.len());
    // The key points of a by the tile their place falls in: those of one tile share their
    // candidates. The best two do not depend on the order of the comparisons (`Top2::update`).
    // By tile, row after row, from `reach` tiles outside the image on each side.
    let wide = cols + 2 * reach;
    let mut by_tile: Vec<Vec<u32>> = vec![Vec::new(); (wide * (rows + 2 * reach)) as usize];
    let mut dx = Vec::with_capacity(TRANSFER_NEIGHBOURS);
    let mut dy = Vec::with_capacity(TRANSFER_NEIGHBOURS);
    for (i, (p, range)) in pos_a.iter().zip(&ranges_a).enumerate() {
        if i % 256 == 0 && cancelled() {
            return None;
        }
        dx.clear();
        dy.clear();
        match &grid {
            Some(grid) if p.iter().all(|v| v.is_finite()) => {
                grid.nearest_into(p, TRANSFER_NEIGHBOURS, None, &mut near)
            }
            _ => {
                near = tree.get_or_init(|| KdTree::new(placed.clone())).nearest(p, TRANSFER_NEIGHBOURS, None)
            }
        }
        for &(_, k) in &near {
            let (pa, pb) = anchors[k as usize];
            dx.push(pb[0] - pa[0]);
            dy.push(pb[1] - pa[1]);
        }
        let (cx, cy) = cell([p[0] + median_of_eight(&mut dx), p[1] + median_of_eight(&mut dy)]);
        // A place more than `reach` tiles outside the image has no candidate.
        if (-reach..cols + reach).contains(&cx) && (-reach..rows + reach).contains(&cy) {
            by_tile[((cy + reach) * wide + cx + reach) as usize].extend(range.clone().map(|f| f as u32));
        }
    }
    let groups: Vec<LocalGroup> = by_tile
        .into_iter()
        .enumerate()
        .filter(|(_, a)| !a.is_empty())
        .map(|(t, a)| {
            let (cx, cy) = (t as i64 % wide - reach, t as i64 / wide - reach);
            let (x0, x1) = ((cx - reach).max(0), (cx + reach).min(cols - 1));
            let b = ((cy - reach).max(0)..=(cy + reach).min(rows - 1))
                .map(|y| starts[(y * cols + x0) as usize]..starts[(y * cols + x1 + 1) as usize])
                .collect();
            LocalGroup { a, b }
        })
        .collect();
    let (mut top_a, mut top_b) = tops_local(a, b, &Local { order_b, groups }, rows_a, cancelled)?;
    for t in top_a.iter_mut().chain(top_b.iter_mut()) {
        if t.best.loc != EMPTY && t.second.loc == EMPTY {
            t.second.d = lone;
        }
    }
    accept_by(rule, &top_a, &top_b)
}

/// The matches of the second verification: every guided match, then each candidate whose two
/// locations no guided match holds, by location of a; and for each the flag "guided" (its
/// location pair is not a candidate). A guided match that the descriptor search proposed too is
/// taken as that candidate, with the search's key points and distances: it is not guided.
pub fn merge(candidates: &[CandidateMatch], guided: &[CandidateMatch]) -> (Vec<CandidateMatch>, Vec<bool>) {
    use std::collections::{BTreeMap, BTreeSet};
    let held_a: BTreeSet<u32> = guided.iter().map(|m| m.location_a).collect();
    let held_b: BTreeSet<u32> = guided.iter().map(|m| m.location_b).collect();
    let searched: BTreeMap<(u32, u32), &CandidateMatch> =
        candidates.iter().map(|m| ((m.location_a, m.location_b), m)).collect();
    let mut all: Vec<CandidateMatch> = guided
        .iter()
        .map(|g| searched.get(&(g.location_a, g.location_b)).map_or(*g, |c| **c))
        .chain(
            candidates
                .iter()
                .filter(|m| !held_a.contains(&m.location_a) && !held_b.contains(&m.location_b))
                .copied(),
        )
        .collect();
    all.sort_by_key(|m| m.location_a);
    let flags = all.iter().map(|m| !searched.contains_key(&(m.location_a, m.location_b))).collect();
    (all, flags)
}

/// The guided flags of a verification's inliers, from the flags of the matches it verified.
pub fn flags_of(inliers: &[CandidateMatch], matches: &[CandidateMatch], flags: &[bool]) -> Vec<bool> {
    inliers
        .iter()
        .map(|m| {
            matches
                .binary_search_by_key(&m.location_a, |c| c.location_a)
                .ok()
                .and_then(|k| flags.get(k).copied())
                .unwrap_or(false)
        })
        .collect()
}

/// A verified pair after its second pass: the verification and one guided flag per inlier.
#[derive(Clone, Debug, PartialEq)]
pub struct Guided {
    pub verification: Verification,
    pub guided: Vec<bool>,
}

/// The second pass of a pair: the guided matches of its first verification that agree with its
/// first inliers ([`Agreement`]), merged with its candidates and verified again with the same
/// seed, from the first verification's models when given ([`crate::verify::verify_from`]). The
/// first verification stays when the pair is not verified, when its first inliers are too few
/// for the agreement, when the band finds nothing new, or when the second verification does not
/// verify it. `None` on a cancel.
#[allow(clippy::too_many_arguments)]
pub fn second_pass(
    candidates: &[CandidateMatch],
    sets: (&FeatureSet, &FeatureSet),
    views: (&View<'_>, &View<'_>),
    first: Verification,
    models: Option<&Models>,
    seed: u64,
    s: &Settings,
    cancelled: &dyn Fn() -> bool,
) -> Option<Guided> {
    second_pass_with(candidates, sets, views, first, models, seed, s, None, cancelled)
}

/// [`second_pass`] with the descriptor rows of image a kept by the caller for the pairs that share
/// it ([`Rows::of`] of `sets.0`), the same result.
#[allow(clippy::too_many_arguments)]
pub fn second_pass_with(
    candidates: &[CandidateMatch],
    sets: (&FeatureSet, &FeatureSet),
    views: (&View<'_>, &View<'_>),
    first: Verification,
    models: Option<&Models>,
    seed: u64,
    s: &Settings,
    rows_a: Option<&Rows>,
    cancelled: &dyn Fn() -> bool,
) -> Option<Guided> {
    let keep = |v: Verification| Some(Guided { verification: v, guided: Vec::new() });
    let (Some(ca), Some(cb)) = (views.0.camera, views.1.camera) else { return keep(first) };
    if !matches!(first.outcome, VerifyOutcome::Verified { .. }) {
        return keep(first);
    }
    let Some(agreement) = Agreement::of(&first.inliers, sets.0, sets.1) else { return keep(first) };
    let lone = lone_reference(&first.inliers);
    let mut found = if s.guided_tiles {
        search_tiles(sets.0, sets.1, &first.inliers, s.rule, lone, s.tile_window, rows_a, cancelled)?
    } else {
        search(sets.0, sets.1, ca, cb, &first.outcome, lone, cancelled)?
    };
    found.retain(|m| agreement.agrees(m, sets.0, sets.1));
    if s.neighbours {
        let side = |f: &FeatureSet| f64::from(f.header.width.max(f.header.height));
        found = crate::neighbours::filter_matches(
            &found,
            &sets.0.keypoints,
            &sets.1.keypoints,
            (side(sets.0), side(sets.1)),
        );
    }
    let (all, flags) = merge(candidates, &found);
    if !flags.iter().any(|f| *f) {
        return keep(first);
    }
    let mut second = match models {
        Some(m) => verify_from(&all, views.0, views.1, seed, s, m).0,
        None => verify(&all, views.0, views.1, seed, s),
    };
    // The second fit sees a superset of the first's candidates; a second fit with fewer inliers
    // (another model of a near-degenerate pair) does not replace the first.
    if second.inliers.len() < first.inliers.len() {
        return keep(first);
    }
    let VerifyOutcome::Verified { guided, .. } = &mut second.outcome else { return keep(first) };
    let inlier_flags = flags_of(&second.inliers, &all, &flags);
    *guided = inlier_flags.iter().filter(|f| **f).count() as u32;
    let inlier_flags = if *guided == 0 { Vec::new() } else { inlier_flags };
    Some(Guided { verification: second, guided: inlier_flags })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::search::{self as descriptor, Tiles};

    /// The sorting network gives the bits of [`median`] (the place of a location, pxc-42mh):
    /// ties, signed zeros, infinities and NaN of both signs.
    #[test]
    fn median_of_eight_is_the_median() {
        let special = [0.0, -0.0, 1.5, -1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN];
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..4000 {
            let v: [f64; 8] = std::array::from_fn(|_| {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let pick = (h >> 33) as usize;
                if round % 3 == 0 { special[pick % special.len()] } else { ((pick % 9) as f64 - 4.0) * 0.25 }
            });
            let (mut x, mut y) = (v, v);
            assert_eq!(median_of_eight(&mut x).to_bits(), median(&mut y).to_bits(), "{v:?}");
        }
    }
    use crate::testscene;
    use crate::verify::camera;

    /// Guided matching (sparse §5.4 row "Guided matching"): a repeated texture that the ratio test
    /// of the descriptor search cannot tell apart is found in the band of the pair's model, with
    /// the ratio and one-to-one rules inside the band (a band with one location takes the pair's
    /// reference distance). Every guided inlier is a true correspondence, a point whose
    /// descriptor changed between the images is not matched although it lies alone in its band,
    /// and the flags count the guided inliers.
    #[test]
    fn guided_matching_finds_repeated_texture_in_the_band() {
        let (n, twins, changed) = (300, 120, 200..230);
        let (a, mut b) = testscene::pair(n, twins, 5);
        for d in &mut b.descriptors[changed.clone()] {
            for v in d.iter_mut() {
                *v = v.wrapping_add(97);
            }
        }
        let never = || false;
        let candidates = descriptor::search(&a, &b, Tiles::default(), &never).unwrap();
        let missed = twins - candidates.iter().filter(|m| (m.location_a as usize) < twins).count();
        assert!(missed > twins / 2, "the case needs twins that the search misses: {missed}");
        let start = camera(&testscene::start(testscene::F)).unwrap();

        let (va, vb) = (testscene::view(&start, &a), testscene::view(&start, &b));
        let s = Settings::default();
        let (first, models) = crate::verify::verify_models(&candidates, &va, &vb, 7, &s);
        let g = second_pass(&candidates, (&a, &b), (&va, &vb), first.clone(), models.as_ref(), 7, &s, &never)
            .unwrap();
        let VerifyOutcome::Verified { guided, .. } = g.verification.outcome else {
            panic!("{:?}", g.verification.outcome)
        };
        assert!(guided as usize > missed * 3 / 4, "{guided} guided of {missed} missed twins");
        assert_eq!(g.guided.len(), g.verification.inliers.len());
        assert_eq!(g.guided.iter().filter(|f| **f).count(), guided as usize);
        let inliers = &g.verification.inliers;
        assert!(inliers.iter().all(|m| m.location_a == m.location_b), "a false match is an inlier");
        // An inlier that is not flagged is a candidate of the search, as it was proposed.
        assert!(inliers.iter().zip(&g.guided).all(|(m, f)| *f || candidates.contains(m)));
        assert!(
            !inliers.iter().any(|m| changed.contains(&(m.location_a as usize))),
            "a changed point matched"
        );
        let one_to_one =
            |side: fn(&CandidateMatch) -> u32| inliers.iter().map(side).collect::<BTreeSet<_>>().len();
        assert_eq!(
            (one_to_one(|m| m.location_a), one_to_one(|m| m.location_b)),
            (inliers.len(), inliers.len())
        );
        assert!(inliers.len() >= first.inliers.len() + guided as usize);
    }

    /// The tile search (pxc-35qk): twins that the descriptor search cannot tell apart lie far from
    /// each other, so in the tiles around the place where the first inliers carry a location
    /// only the true twin competes; the tile search finds most of them, with either match rule,
    /// and every guided inlier is a true correspondence.
    #[test]
    fn the_tile_search_finds_twins_near_their_carried_place() {
        let (n, twins) = (300, 120);
        let (a, b) = testscene::pair(n, twins, 5);
        let never = || false;
        let candidates = descriptor::search(&a, &b, Tiles::default(), &never).unwrap();
        let missed = twins - candidates.iter().filter(|m| (m.location_a as usize) < twins).count();
        let start = camera(&testscene::start(testscene::F)).unwrap();
        let (va, vb) = (testscene::view(&start, &a), testscene::view(&start, &b));
        for rule in [Rule::Mutual, Rule::EitherWay] {
            let s = Settings { guided_tiles: true, rule, ..Settings::default() };
            let (first, models) = crate::verify::verify_models(&candidates, &va, &vb, 7, &s);
            let g = second_pass(&candidates, (&a, &b), (&va, &vb), first, models.as_ref(), 7, &s, &never)
                .unwrap();
            let VerifyOutcome::Verified { guided, .. } = g.verification.outcome else {
                panic!("{:?}", g.verification.outcome)
            };
            assert!(guided as usize > missed * 3 / 4, "{rule:?}: {guided} guided of {missed} missed twins");
            let inliers = &g.verification.inliers;
            assert!(
                inliers.iter().all(|m| m.location_a == m.location_b),
                "{rule:?}: a false match is an inlier"
            );
        }
    }

    /// The agreement rule (pxc-ee2n): a location of the band whose key point turned or changed
    /// scale unlike the pair's first inliers is not a guided match, although its descriptor and
    /// its position pass every other rule; the twins that agree are still found.
    #[test]
    fn a_guided_match_agrees_with_the_first_inliers_in_orientation_and_scale() {
        let (n, twins) = (300, 120);
        let (a, mut b) = testscene::pair(n, twins, 5);
        // Twins 0..40 turned by a quarter turn in b, twins 40..60 at twice the scale.
        for p in &mut b.keypoints[..40] {
            p.orientation = std::f32::consts::FRAC_PI_2;
        }
        for p in &mut b.keypoints[40..60] {
            p.sigma *= 2.0;
        }
        let never = || false;
        let candidates = descriptor::search(&a, &b, Tiles::default(), &never).unwrap();
        let start = camera(&testscene::start(testscene::F)).unwrap();
        let (va, vb) = (testscene::view(&start, &a), testscene::view(&start, &b));
        let s = Settings::default();
        let (first, models) = crate::verify::verify_models(&candidates, &va, &vb, 7, &s);
        let g =
            second_pass(&candidates, (&a, &b), (&va, &vb), first, models.as_ref(), 7, &s, &never).unwrap();
        let guided: Vec<u32> = g
            .verification
            .inliers
            .iter()
            .zip(&g.guided)
            .filter(|(_, f)| **f)
            .map(|(m, _)| m.location_a)
            .collect();
        assert!(!guided.iter().any(|l| *l < 60), "a disagreeing location was matched: {guided:?}");
        let found = guided.iter().filter(|l| (60..twins as u32).contains(l)).count();
        let missed = (60..twins as u32)
            .filter(|l| !candidates.iter().any(|m| m.location_a == *l && m.location_b == *l))
            .count();
        assert!(found > missed * 3 / 4, "{found} guided of {missed} missed agreeing twins");
    }
}
