//! The orientation measures of plans/fv/evaluation.md §8.4 ("Orientation", "Alignment"; the
//! Synthetic sets and Hard cases rows of "Proposed targets"; plan §8.7 rules 4 and 5), for our
//! run and for a stored reference result alike (tier 2R measures both with this code).
//!
//! - **Components.** Result components map one to one to the expected components of the
//!   manifest by the assignment that maximises the total count of shared eligible images
//!   ([`assign`]: Kuhn's method with the shortest augmenting paths of Crouse 2016 for a
//!   rectangular matrix), never by an error; the manifest's tie rule decides between equal
//!   totals. A result component that holds images of two expected components is a merge and
//!   fails their component condition. Only the matched component counts for its expected
//!   component; images in other fragments are not oriented for it, and are reported apart.
//! - **Errors.** One alignment per matched expected component ([`crate::align`]); the camera
//!   centre error is the distance in the evaluation frame, the rotation error the angle of the
//!   relative rotation after the alignment's rotation, in degrees. Median, 95th percentile,
//!   mean, RMS and largest, each with the count it covers; missing cameras apart.
//! - **Focal length.** |f_est − f_true| / f_true, the signed bias apart, where the fixture makes
//!   f observable and both models give f the same definition.
//! - **Held-out observations.** Known points with their true pixels, never inputs of the run:
//!   each point goes into the result frame by the inverse of the one alignment and is projected
//!   with the estimated pose and calibration ([`crate::analytic::Lens::checked_pixel`]); a point
//!   the estimated camera cannot project, or of a camera that is not oriented in its matched
//!   component, is a missing prediction, never a zero residual.
//!
//! Quantiles are linear between the closest ranks (Hyndman and Fan type 7): the median of an
//! even count is the mean of the middle two.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::Vector3;
use parallaxcraft_types::Pose;
use serde::{Deserialize, Serialize};

use crate::align::{Alignment, CameraPair, align};
use crate::analytic::{Lens, Model};
use crate::manifest::AlignmentSpec;

/// How the assignment chooses between equal totals of shared images (fixed in the manifest).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TieRule {
    /// The larger result components first, then the result component that comes first in the
    /// result's own order.
    #[default]
    LargerThenFirst,
}

/// One camera of a result component.
#[derive(Clone, Debug, PartialEq)]
pub struct ResultCamera {
    /// Scene to camera, in the published frame of the result.
    pub pose: Pose,
    pub lens: Lens,
    /// The sensor of the camera (its calibration group).
    pub sensor: String,
}

/// A component of a result, its cameras by image label.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResultComponent {
    pub cameras: BTreeMap<String, ResultCamera>,
    /// The calibration terms (by name, `f`, `cx`, …) that the result reports as estimated, per
    /// sensor; `None` when the result does not say.
    pub estimated: Option<BTreeMap<String, BTreeSet<String>>>,
}

/// A truth camera: its pose (world to camera) and lens.
#[derive(Clone, Debug, PartialEq)]
pub struct TruthPose {
    pub pose: Pose,
    pub lens: Lens,
}

/// A held-out observation: a known point in the truth frame and its true pixel in a camera.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldOut {
    pub camera: String,
    pub point: Vector3<f64>,
    pub pixel: [f64; 2],
}

/// What the measure reads.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    /// The truth cameras of the eligible images, by image label.
    pub truth: &'a BTreeMap<String, TruthPose>,
    /// The expected components (eligible image labels); each image in at most one.
    pub expected: &'a [Vec<String>],
    pub alignment: &'a AlignmentSpec,
    pub tie: TieRule,
    pub result: &'a [ResultComponent],
    pub heldout: &'a [HeldOut],
    /// Whether the fixture makes the focal length observable.
    pub focal_observable: bool,
    /// The calibration terms that the fixture does not make observable.
    pub unobservable_terms: &'a [String],
}

/// The values of the measure, and the alignment of each expected component.
#[derive(Clone, Debug, PartialEq)]
pub struct Measure {
    pub values: BTreeMap<String, f64>,
    /// The matched result component of each expected component.
    pub assignment: Vec<Option<usize>>,
    pub alignments: Vec<Alignment>,
}

/// The assignment of result components (columns) to expected components (rows) that maximises
/// the total of `shared`, with the tie rule; `None` for a row with no shared image.
pub fn assign(shared: &[Vec<usize>], sizes: &[usize], tie: TieRule) -> Vec<Option<usize>> {
    let rows = shared.len();
    let cols = sizes.len();
    if rows == 0 || cols == 0 {
        return vec![None; rows];
    }
    // One weight per edge, lexicographic in (shared, the tie rule): the tie terms of a whole
    // assignment never add up to one shared image.
    let TieRule::LargerThenFirst = tie;
    let order_span = cols as i128 + 1;
    let size_span = order_span * (rows as i128 + 1);
    let total_size: i128 = sizes.iter().map(|&s| s as i128).sum();
    let shared_span = size_span * (total_size + 1) * (rows as i128 + 1);
    let weight = |i: usize, j: usize| {
        let s = shared[i].get(j).copied().unwrap_or(0) as i128;
        s * shared_span + sizes[j] as i128 * size_span + (cols - j) as i128
    };
    // Kuhn's method with potentials on the smaller side as rows (Crouse 2016, §III). Costs are
    // the weights below the largest: never negative, and every full assignment of the smaller
    // side has the same number of edges, so the shift changes no choice.
    let largest = (0..rows).flat_map(|i| (0..cols).map(move |j| (i, j))).map(|(i, j)| weight(i, j)).max();
    let largest = largest.unwrap_or(0);
    let transpose = rows > cols;
    let (n, m) = if transpose { (cols, rows) } else { (rows, cols) };
    let cost = |r: usize, c: usize| largest - if transpose { weight(c, r) } else { weight(r, c) };
    let mut u = vec![0i128; n + 1];
    let mut v = vec![0i128; m + 1];
    let mut owner = vec![0usize; m + 1]; // column → row (1-based; 0 = free)
    let mut way = vec![0usize; m + 1];
    for row in 1..=n {
        owner[0] = row;
        let mut col0 = 0;
        let mut min_v = vec![i128::MAX; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[col0] = true;
            let r0 = owner[col0];
            let mut delta = i128::MAX;
            let mut col1 = 0;
            for col in 1..=m {
                if used[col] {
                    continue;
                }
                let current = cost(r0 - 1, col - 1) - u[r0] - v[col];
                if current < min_v[col] {
                    min_v[col] = current;
                    way[col] = col0;
                }
                if min_v[col] < delta {
                    delta = min_v[col];
                    col1 = col;
                }
            }
            for col in 0..=m {
                if used[col] {
                    u[owner[col]] += delta;
                    v[col] -= delta;
                } else {
                    min_v[col] -= delta;
                }
            }
            col0 = col1;
            if owner[col0] == 0 {
                break;
            }
        }
        loop {
            let col1 = way[col0];
            owner[col0] = owner[col1];
            col0 = col1;
            if col0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![None; rows];
    for (col, &row) in owner.iter().enumerate().skip(1) {
        if row == 0 {
            continue;
        }
        let (r, c) = if transpose { (col - 1, row - 1) } else { (row - 1, col - 1) };
        if shared[r].get(c).copied().unwrap_or(0) > 0 {
            out[r] = Some(c);
        }
    }
    out
}

/// The value at quantile `q` of `values` (sorted here), linear between the closest ranks.
pub fn quantile(values: &[f64], q: f64) -> Option<f64> {
    let mut v: Vec<f64> = values.to_vec();
    if v.is_empty() || v.iter().any(|x| x.is_nan()) {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let h = (v.len() - 1) as f64 * q.clamp(0.0, 1.0);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    Some(v[lo] + (v[hi] - v[lo]) * (h - lo as f64))
}

/// Median, 95th percentile, mean, RMS, largest and count of `values` under `name`.
fn stats(out: &mut BTreeMap<String, f64>, name: &str, unit: &str, values: &[f64]) {
    out.insert(format!("{name}_count"), values.len() as f64);
    if values.is_empty() {
        return;
    }
    let n = values.len() as f64;
    let mut put = |stat: &str, v: f64| {
        out.insert(format!("{name}_{stat}{unit}"), v);
    };
    put("median", quantile(values, 0.5).unwrap_or(f64::NAN));
    put("p95", quantile(values, 0.95).unwrap_or(f64::NAN));
    put("mean", values.iter().sum::<f64>() / n);
    put("rms", (values.iter().map(|v| v * v).sum::<f64>() / n).sqrt());
    put("max", values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
}

fn same_family(a: &Model, b: &Model) -> bool {
    matches!((a, b), (Model::Frame, Model::Frame) | (Model::Fisheye { .. }, Model::Fisheye { .. }))
}

/// The orientation measure. `Err` with the reason when a finished result cannot be measured (an
/// expected component with no result component, a missing anchor, a degenerate alignment): the
/// check fails with no aligned error value.
pub fn measure(input: &Input<'_>) -> Result<Measure, String> {
    let sets: Vec<BTreeSet<&str>> =
        input.result.iter().map(|c| c.cameras.keys().map(String::as_str).collect()).collect();
    let shared: Vec<Vec<usize>> = input
        .expected
        .iter()
        .map(|e| sets.iter().map(|s| e.iter().filter(|l| s.contains(l.as_str())).count()).collect())
        .collect();
    let sizes: Vec<usize> = sets.iter().map(BTreeSet::len).collect();
    let assignment = assign(&shared, &sizes, input.tie);

    let mut values = BTreeMap::new();
    let eligible: usize = input.expected.iter().map(Vec::len).sum();
    let anywhere: BTreeSet<&str> = sets.iter().flatten().copied().collect();
    // A result component with images of two expected components merges them.
    let merges = (0..sets.len())
        .filter(|&j| shared.iter().filter(|row| row.get(j).copied().unwrap_or(0) > 0).count() > 1)
        .count();
    let reconstructions_with_translation = input
        .result
        .iter()
        .filter(|c| {
            let centres: Vec<Vector3<f64>> = c.cameras.values().map(|k| k.pose.centre()).collect();
            let size = centres.iter().map(|x| x.norm()).fold(1.0, f64::max);
            centres.iter().any(|x| (x - centres[0]).norm() > 1e-9 * size)
        })
        .count();
    values.insert("components_expected".into(), input.expected.len() as f64);
    values.insert("components".into(), input.result.len() as f64);
    values.insert("merges".into(), merges as f64);
    values.insert("reconstructions_with_translation".into(), reconstructions_with_translation as f64);
    values.insert("eligible".into(), eligible as f64);
    values.insert(
        "oriented_anywhere".into(),
        input.expected.iter().flatten().filter(|l| anywhere.contains(l.as_str())).count() as f64,
    );

    let mut oriented = 0usize;
    let mut smallest_share = f64::INFINITY;
    let mut centre = Vec::new();
    let mut rotation = Vec::new();
    let mut alignments = Vec::new();
    let mut aligned_by_label: BTreeMap<&str, (&Alignment, &ResultCamera)> = BTreeMap::new();
    let mut failures = Vec::new();
    for (k, expected) in input.expected.iter().enumerate() {
        let Some(j) = assignment[k] else {
            smallest_share = 0.0;
            failures.push(format!(
                "expected component {} ({} images) has no result component",
                k + 1,
                expected.len()
            ));
            continue;
        };
        let component = &input.result[j];
        let here = expected.iter().filter(|l| component.cameras.contains_key(*l)).count();
        oriented += here;
        smallest_share = smallest_share.min(here as f64 / expected.len().max(1) as f64);
        let mut pairs = Vec::new();
        for label in expected {
            let Some(truth) = input.truth.get(label) else {
                return Err(format!("{label}: an expected image with no truth camera"));
            };
            pairs.push(CameraPair {
                label: label.clone(),
                truth: truth.pose,
                result: component.cameras.get(label).map(|c| c.pose),
                weight: 1.0,
            });
        }
        let spec = AlignmentSpec {
            anchors: input.alignment.anchors.iter().filter(|a| expected.contains(a)).cloned().collect(),
            ..input.alignment.clone()
        };
        let alignment = match align(&pairs, &spec) {
            Ok(a) => a,
            Err(e) => {
                failures.push(format!("expected component {}: the alignment: {e}", k + 1));
                continue;
            }
        };
        for p in &pairs {
            if let Some(r) = &p.result {
                let e = alignment.camera_error(&p.truth, r);
                centre.push(e.centre);
                rotation.push(e.rotation.to_degrees());
            }
        }
        alignments.push((k, alignment));
    }
    values.insert("oriented".into(), oriented as f64);
    values.insert("oriented_share".into(), oriented as f64 / eligible.max(1) as f64);
    values.insert("oriented_share_min".into(), if smallest_share.is_finite() { smallest_share } else { 0.0 });
    values.insert("missing".into(), (eligible - oriented) as f64);
    if !failures.is_empty() {
        let shares = format!("{oriented} of {eligible} eligible images oriented in their expected component");
        return Err(format!("{}; {shares}", failures.join("; ")));
    }
    stats(&mut values, "centre", "", &centre);
    stats(&mut values, "rotation", "_deg", &rotation);
    if let Some((_, a)) = alignments.first() {
        values.insert("fit_scale".into(), a.scale);
    }
    for (k, alignment) in &alignments {
        let Some(j) = assignment[*k] else { continue };
        for (label, camera) in &input.result[j].cameras {
            if input.expected[*k].contains(label) {
                aligned_by_label.insert(label.as_str(), (alignment, camera));
            }
        }
    }

    // The focal length, per sensor of the matched components: the worst sensor and its bias.
    let mut focal: Option<(f64, f64)> = None;
    let mut comparable = true;
    for (label, (_, camera)) in &aligned_by_label {
        let Some(truth) = input.truth.get(*label) else { continue };
        if !same_family(&truth.lens.model, &camera.lens.model) {
            comparable = false;
            continue;
        }
        let bias = (camera.lens.terms[0] - truth.lens.terms[0]) / truth.lens.terms[0];
        if focal.is_none_or(|(e, _)| bias.abs() > e) {
            focal = Some((bias.abs(), bias));
        }
    }
    if input.focal_observable
        && comparable
        && let Some((error, bias)) = focal
    {
        values.insert("focal_error".into(), error);
        values.insert("focal_bias".into(), bias);
    }
    // Terms that the fixture does not make observable and that the result reports estimated.
    let mut claimed = 0usize;
    let mut stated = false;
    for (k, _) in &alignments {
        let Some(j) = assignment[*k] else { continue };
        if let Some(estimated) = &input.result[j].estimated {
            stated = true;
            claimed += estimated
                .values()
                .map(|terms| input.unobservable_terms.iter().filter(|t| terms.contains(*t)).count())
                .sum::<usize>();
        }
    }
    if stated {
        values.insert("unobservable_estimated".into(), claimed as f64);
    }

    // Held-out observations.
    if !input.heldout.is_empty() {
        let mut residuals = Vec::new();
        for h in input.heldout {
            let Some((alignment, camera)) = aligned_by_label.get(h.camera.as_str()) else { continue };
            let x = alignment.inverse_point(&h.point);
            let p = camera.pose.scene_to_camera(&x);
            if let Ok(pixel) = camera.lens.checked_pixel(&p) {
                residuals.push((pixel[0] - h.pixel[0]).hypot(pixel[1] - h.pixel[1]));
            }
        }
        let total = input.heldout.len();
        values.insert("heldout_observations".into(), total as f64);
        values.insert("heldout_missing".into(), (total - residuals.len()) as f64);
        values.insert("heldout_coverage".into(), residuals.len() as f64 / total as f64);
        stats(&mut values, "heldout", "_px", &residuals);
    }
    Ok(Measure { values, assignment, alignments: alignments.into_iter().map(|(_, a)| a).collect() })
}

/// The grid pixels of an image: `cols` × `rows` whole pixels from edge to edge (the centre
/// among them for odd counts).
pub fn grid_pixels(width: u32, height: u32, grid: [u32; 2]) -> Vec<[f64; 2]> {
    let axis = |size: u32, n: u32| {
        let last = f64::from(size.max(1) - 1);
        let n = n.max(2);
        (0..n).map(move |i| (last * f64::from(i) / f64::from(n - 1)).round())
    };
    axis(height, grid[1]).flat_map(|y| axis(width, grid[0]).map(move |x| [x, y])).collect()
}

/// Held-out observations from an analytic scene: the ray of each grid pixel of each camera
/// (through its true lens) meets the scene at its known point.
pub fn heldout_from_scene(
    cameras: &[(String, TruthPose)],
    scene: &crate::surface::AnalyticScene,
    grid: [u32; 2],
) -> Vec<HeldOut> {
    let mut out = Vec::new();
    for (label, t) in cameras {
        for pixel in grid_pixels(t.lens.width, t.lens.height, grid) {
            let Ok(ray) = t.lens.checked_ray(pixel) else { continue };
            let origin = t.pose.centre();
            let direction = t.pose.rotation.inverse() * ray;
            if let Some(s) = scene.first_hit(&origin, &direction) {
                out.push(HeldOut { camera: label.clone(), point: origin + direction * s, pixel });
            }
        }
    }
    out
}

/// A truth depth map of the generator (`PXCDEPTH`, width and height as little-endian u32,
/// then f32 z along the camera axis per pixel, row by row; NaN where no surface).
#[derive(Clone, Debug, PartialEq)]
pub struct DepthImage {
    pub width: u32,
    pub height: u32,
    pub z: Vec<f32>,
}

impl DepthImage {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let header = bytes.get(..16).ok_or("shorter than its header")?;
        if &header[..8] != b"PXCDEPTH" {
            return Err("not a PXCDEPTH file".into());
        }
        let word = |i: usize| u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]);
        let (width, height) = (word(8), word(12));
        let count = width as usize * height as usize;
        let body = &bytes[16..];
        if body.len() != count * 4 {
            return Err(format!("{} bytes for {width} × {height} samples", body.len()));
        }
        let z = body.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        Ok(Self { width, height, z })
    }
}

/// Held-out observations from truth depth maps: each grid pixel lifted along its true ray to
/// its depth (z along the camera axis), where the map has one.
pub fn heldout_from_depth(cameras: &[(String, TruthPose, DepthImage)], grid: [u32; 2]) -> Vec<HeldOut> {
    let mut out = Vec::new();
    for (label, t, depth) in cameras {
        if (depth.width, depth.height) != (t.lens.width, t.lens.height) {
            continue;
        }
        for pixel in grid_pixels(t.lens.width, t.lens.height, grid) {
            let index = pixel[1] as usize * depth.width as usize + pixel[0] as usize;
            let Some(&z) = depth.z.get(index) else { continue };
            let Ok(ray) = t.lens.checked_ray(pixel) else { continue };
            if !z.is_finite() || ray.z.abs() < 1e-9 {
                continue;
            }
            let p = ray * (f64::from(z) / ray.z);
            out.push(HeldOut { camera: label.clone(), point: t.pose.camera_to_scene(&p), pixel });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use nalgebra::UnitQuaternion;

    use super::*;
    use crate::manifest::{Datum, FitFamily};

    /// Catches a greedy mapping: the largest overlap first (expected 0 to result 0, 5 images)
    /// leaves expected 1 with nothing, a total of 5; the best assignment gives 4 + 4 = 8.
    #[test]
    fn assignment_maximises_shared_images_where_greedy_would_not() {
        let shared = vec![vec![5, 4], vec![4, 0]];
        assert_eq!(assign(&shared, &[9, 4], TieRule::LargerThenFirst), vec![Some(1), Some(0)]);
        // More expected than result components (the transposed path), and the tie rule: equal
        // totals go to the larger result component, then the first.
        let shared = vec![vec![0, 3], vec![3, 0], vec![3, 3]];
        let a = assign(&shared, &[5, 5], TieRule::LargerThenFirst);
        assert_eq!(a.iter().filter(|x| x.is_some()).count(), 2);
        let total: usize = a.iter().enumerate().filter_map(|(i, j)| j.map(|j| shared[i][j])).sum();
        assert_eq!(total, 6);
        assert_eq!(assign(&[vec![2, 2]], &[3, 7], TieRule::LargerThenFirst), vec![Some(1)]);
        assert_eq!(assign(&[vec![2, 2]], &[7, 7], TieRule::LargerThenFirst), vec![Some(0)]);
        assert_eq!(assign(&[vec![0, 0]], &[7, 7], TieRule::LargerThenFirst), vec![None]);
    }

    fn lens() -> Lens {
        let mut terms = [0.0; 13];
        terms[0] = 500.0;
        Lens { model: Model::Frame, terms, width: 640, height: 480 }
    }

    fn ring() -> BTreeMap<String, TruthPose> {
        (0..6)
            .map(|i| {
                let a = i as f64;
                let rotation = UnitQuaternion::from_euler_angles(0.1 * a, 0.2, 0.3 * a);
                let centre = Vector3::new(a.cos() * 3.0, a.sin() * 3.0, 1.0 + 0.1 * a);
                (format!("c{i}"), TruthPose { pose: Pose::from_centre(rotation, &centre), lens: lens() })
            })
            .collect()
    }

    fn spec() -> AlignmentSpec {
        AlignmentSpec {
            datum: Datum::Free,
            fit: FitFamily::Similarity,
            anchors: vec![],
            conditioning_limit: 1e-3,
            min_cameras: 3,
        }
    }

    /// Catches a residual of zero for a prediction that does not exist: a held-out point
    /// behind its estimated camera is missing, and lowers the coverage.
    #[test]
    fn unprojectable_heldout_point_counts_as_missing() {
        let truth = ring();
        let cameras = truth
            .iter()
            .map(|(l, t)| (l.clone(), ResultCamera { pose: t.pose, lens: t.lens, sensor: "s".into() }))
            .collect();
        let result = vec![ResultComponent { cameras, estimated: None }];
        let c0 = &truth["c0"];
        let front = c0.pose.camera_to_scene(&Vector3::new(0.2, -0.1, 4.0));
        let behind = c0.pose.camera_to_scene(&Vector3::new(0.2, -0.1, -4.0));
        let pixel = c0.lens.checked_pixel(&Vector3::new(0.2, -0.1, 4.0)).unwrap();
        let heldout = vec![
            HeldOut { camera: "c0".into(), point: front, pixel },
            HeldOut { camera: "c0".into(), point: behind, pixel },
        ];
        let expected = vec![truth.keys().cloned().collect::<Vec<_>>()];
        let input = Input {
            truth: &truth,
            expected: &expected,
            alignment: &spec(),
            tie: TieRule::LargerThenFirst,
            result: &result,
            heldout: &heldout,
            focal_observable: true,
            unobservable_terms: &[],
        };
        let m = measure(&input).unwrap();
        assert_eq!(m.values["heldout_missing"], 1.0);
        assert_eq!(m.values["heldout_coverage"], 0.5);
        assert_eq!(m.values["heldout_count"], 1.0);
        assert!(m.values["heldout_median_px"] < 1e-6);
    }

    /// Catches a signed focal error used as an error, and a focal error compared across model
    /// families (f is not the same quantity in a frame and a fisheye model).
    #[test]
    fn focal_error_is_absolute_with_the_bias_apart() {
        let truth = ring();
        let make = |f: f64, model: Model| {
            let cameras = truth
                .iter()
                .map(|(l, t)| {
                    let mut lens = t.lens;
                    lens.terms[0] = f;
                    lens.model = model;
                    (l.clone(), ResultCamera { pose: t.pose, lens, sensor: "s".into() })
                })
                .collect();
            vec![ResultComponent { cameras, estimated: None }]
        };
        let expected = vec![truth.keys().cloned().collect::<Vec<_>>()];
        let run = |result: &[ResultComponent]| {
            measure(&Input {
                truth: &truth,
                expected: &expected,
                alignment: &spec(),
                tie: TieRule::LargerThenFirst,
                result,
                heldout: &[],
                focal_observable: true,
                unobservable_terms: &[],
            })
            .unwrap()
            .values
        };
        let low = run(&make(495.0, Model::Frame));
        assert!((low["focal_error"] - 0.01).abs() < 1e-12 && (low["focal_bias"] + 0.01).abs() < 1e-12);
        let other = run(&make(500.0, Model::Fisheye { max_theta: 1.5 }));
        assert!(!other.contains_key("focal_error"), "a fisheye f against a frame f: {other:?}");
    }
}
