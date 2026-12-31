//! The dense and surface measure on a rendered scene (plans/fv/evaluation.md §8.4 "Dense and
//! surface"): accuracy (result to truth), completeness (truth to result), and their F-score at
//! the manifest's distance, with RMS and the 95th percentile. The mesh case; the dense cloud
//! (MVP-C6) shares the truth side, the domain classes, and the accuracy. No bar here: the
//! manifest's thresholds judge the values (D23).
//!
//! In the evaluation frame (the truth world frame, after the one alignment), inside the
//! manifest's evaluation volume:
//!
//! - **Truth.** The analytic surface of the rendered scene: its boxes and its ground plane. The
//!   distance query of the truth is to this analytic surface. The fixed truth samples cover the
//!   faces in the volume at the manifest's density and seed; a sample is in the known surface
//!   when at least the manifest's number of truth cameras of eligible images see it (in the
//!   raster, the face towards the camera, no box or ground in between).
//! - **Known domain of a result sample.** At least one truth camera sees its place: in the
//!   raster and no truth geometry on the segment before it (within the distance of it). Such a
//!   sample is on the known surface or in known free space; both count in the accuracy. A
//!   sample that no truth camera sees is in a region with no truth: counted apart, no value.
//! - **Result samples.** The result triangles are clipped at the volume (never kept or dropped
//!   whole by their vertices) and sampled in proportion to area at the manifest's density and
//!   seed: the count comes from the total area, spread over the cumulative area in triangle
//!   order (never rounded per triangle); equal weights.
//! - **Values.** Accuracy: the share of known result samples within the distance of the truth;
//!   completeness: the share of truth samples within the distance of the clipped result
//!   triangles (nearest point on a triangle, never on the samples); F-score: their harmonic
//!   mean, 0 when both are 0. An empty result has completeness and F-score 0 and no accuracy.
//!   RMS and the 95th percentile (nearest rank) are over the known result samples.

use std::collections::BTreeMap;

use nalgebra::Vector3;

use crate::analytic::frame_pixel;
use crate::truth::TruthCamera;

type V = Vector3<f64>;

/// The analytic truth of a rendered scene: axis-aligned boxes (min, max) and the ground plane
/// `z = ground`.
#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticScene {
    pub boxes: Vec<[[f64; 3]; 2]>,
    pub ground: Option<f64>,
}

/// The fixed rules of the measure (from the fixture manifest).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    pub volume: [[f64; 3]; 2],
    pub distance: f64,
    /// Samples per unit area, of the result and of the truth.
    pub density: f64,
    pub seed: u64,
    /// The truth cameras that must see a truth sample.
    pub min_views: usize,
}

/// The triangle clipped at the box `[lo, hi]` (Sutherland and Hodgman), as a fan.
pub(crate) fn clip(t: &[V; 3], lo: &V, hi: &V) -> Vec<[V; 3]> {
    let mut poly: Vec<V> = t.to_vec();
    for axis in 0..3 {
        for (bound, keep_below) in [(lo[axis], false), (hi[axis], true)] {
            let inside = |p: &V| if keep_below { p[axis] <= bound } else { p[axis] >= bound };
            let mut out = Vec::with_capacity(poly.len() + 1);
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                if inside(&a) {
                    out.push(a);
                }
                if inside(&a) != inside(&b) {
                    let s = (bound - a[axis]) / (b[axis] - a[axis]);
                    let mut x = a + (b - a) * s;
                    x[axis] = bound;
                    out.push(x);
                }
            }
            poly = out;
            if poly.len() < 3 {
                return Vec::new();
            }
        }
    }
    (1..poly.len() - 1).map(|i| [poly[0], poly[i], poly[i + 1]]).collect()
}

fn area(t: &[V; 3]) -> f64 {
    (t[1] - t[0]).cross(&(t[2] - t[0])).norm() / 2.0
}

/// A fraction in [0, 1) from a seed (SplitMix64).
fn fraction(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Samples of triangles in proportion to area (module text), each with its triangle: sample k
/// sits at the cumulative area `(k + offset)·A/n`, in its triangle at the k-th point of an R2
/// sequence.
fn samples(tris: &[[V; 3]], density: f64, seed: u64) -> Vec<(usize, V)> {
    let total: f64 = tris.iter().map(area).sum();
    if total.is_nan() || total <= 0.0 {
        return Vec::new();
    }
    let n = ((total * density).round() as usize).max(1);
    let offset = fraction(seed);
    let (a1, a2) = (0.754_877_666_246_692_7, 0.569_840_290_998_053_2);
    let mut out = Vec::with_capacity(n);
    let (mut at, mut before) = (0usize, 0.0f64);
    for k in 0..n {
        let target = (k as f64 + offset) * total / n as f64;
        while at + 1 < tris.len() && before + area(&tris[at]) < target {
            before += area(&tris[at]);
            at += 1;
        }
        let (mut r1, mut r2) = ((0.5 + a1 * k as f64).fract(), (0.5 + a2 * k as f64).fract());
        if r1 + r2 > 1.0 {
            (r1, r2) = (1.0 - r1, 1.0 - r2);
        }
        let t = &tris[at];
        out.push((at, t[0] + (t[1] - t[0]) * r1 + (t[2] - t[0]) * r2));
    }
    out
}

impl AnalyticScene {
    /// The faces of the scene in the volume with their outward normals, as triangles.
    fn faces(&self, volume: &[[f64; 3]; 2]) -> Vec<([V; 3], V)> {
        let (lo, hi) = (V::from(volume[0]), V::from(volume[1]));
        let mut quads: Vec<([V; 4], V)> = Vec::new();
        for b in &self.boxes {
            let (a, c) = (V::from(b[0]), V::from(b[1]));
            for axis in 0..3 {
                let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
                for (value, sign) in [(a[axis], -1.0), (c[axis], 1.0)] {
                    let corner = |su: f64, sw: f64| {
                        let mut p = V::zeros();
                        p[axis] = value;
                        p[u] = su;
                        p[w] = sw;
                        p
                    };
                    let mut n = V::zeros();
                    n[axis] = sign;
                    quads.push((
                        [corner(a[u], a[w]), corner(c[u], a[w]), corner(c[u], c[w]), corner(a[u], c[w])],
                        n,
                    ));
                }
            }
        }
        if let Some(g) = self.ground {
            let p = |x: f64, y: f64| V::new(x, y, g);
            quads.push(([p(lo.x, lo.y), p(hi.x, lo.y), p(hi.x, hi.y), p(lo.x, hi.y)], V::z()));
        }
        let mut out = Vec::new();
        for (q, n) in quads {
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                out.extend(clip(&t, &lo, &hi).into_iter().map(|c| (c, n)));
            }
        }
        out
    }

    /// The distance of a point from the analytic surface.
    fn distance(&self, p: &V) -> f64 {
        let mut d = self.ground.map_or(f64::INFINITY, |g| (p.z - g).abs());
        for b in &self.boxes {
            let (a, c) = (V::from(b[0]), V::from(b[1]));
            let out = V::from_fn(|i, _| (a[i] - p[i]).max(p[i] - c[i]).max(0.0));
            let to_box = if out.norm() > 0.0 {
                out.norm()
            } else {
                (0..3).map(|i| (p[i] - a[i]).min(c[i] - p[i])).fold(f64::INFINITY, f64::min)
            };
            d = d.min(to_box);
        }
        d
    }

    /// The first place where the ray `o + t·d` (t > 0) meets the analytic surface: its `t`.
    pub(crate) fn first_hit(&self, o: &V, d: &V) -> Option<f64> {
        self.first_hit_face(o, d).map(|(t, _)| t)
    }

    /// [`Self::first_hit`] with the normal of the face it meets there (a unit axis, of either
    /// sign: the ground's +z or the axis of the box face).
    pub(crate) fn first_hit_face(&self, o: &V, d: &V) -> Option<(f64, V)> {
        let mut best = (f64::INFINITY, V::z());
        if let Some(g) = self.ground
            && d.z != 0.0
        {
            let t = (g - o.z) / d.z;
            if t > 0.0 {
                best.0 = t;
            }
        }
        for b in &self.boxes {
            let (mut lo, mut hi) = ((f64::NEG_INFINITY, 0), (f64::INFINITY, 0));
            let mut misses = false;
            for i in 0..3 {
                if d[i] == 0.0 {
                    misses |= o[i] < b[0][i] || o[i] > b[1][i];
                    continue;
                }
                let (t0, t1) = ((b[0][i] - o[i]) / d[i], (b[1][i] - o[i]) / d[i]);
                if t0.min(t1) > lo.0 {
                    lo = (t0.min(t1), i);
                }
                if t0.max(t1) < hi.0 {
                    hi = (t0.max(t1), i);
                }
            }
            // From outside, the entry; a ray that starts inside a box meets its exit.
            let (t, axis) = if lo.0 > 0.0 { lo } else { hi };
            if !misses && lo.0 <= hi.0 && t > 0.0 && t < best.0 {
                best = (t, V::ith(axis, 1.0));
            }
        }
        best.0.is_finite().then_some(best)
    }

    /// Whether truth geometry lies on the segment from `o` to `p`, short of `slack` before `p`.
    fn blocked(&self, o: &V, p: &V, slack: f64) -> bool {
        let dir = p - o;
        let len = dir.norm();
        if len == 0.0 {
            return false;
        }
        let end = 1.0 - slack / len;
        if let Some(g) = self.ground
            && (o.z - g) * (p.z - g) < 0.0
            && (p.z - g).abs() > slack
        {
            return true;
        }
        self.boxes.iter().any(|b| {
            let (mut lo, mut hi) = (0.0f64, end);
            for i in 0..3 {
                if dir[i] == 0.0 {
                    if o[i] < b[0][i] || o[i] > b[1][i] {
                        return false;
                    }
                    continue;
                }
                let (t0, t1) = ((b[0][i] - o[i]) / dir[i], (b[1][i] - o[i]) / dir[i]);
                lo = lo.max(t0.min(t1));
                hi = hi.min(t0.max(t1));
            }
            lo < hi
        })
    }
}

/// Whether a truth camera sees the place `p` (with the face normal `n`, if on a face).
fn sees(scene: &AnalyticScene, cam: &TruthCamera, p: &V, n: Option<&V>, slack: f64) -> bool {
    let centre = cam.pose.centre();
    if n.is_some_and(|n| n.dot(&(centre - p)) <= 0.0) {
        return false;
    }
    let t = &cam.terms;
    let terms = [t.f, t.cx, t.cy, t.k1, t.k2, t.k3, t.k4, t.p1, t.p2, t.p3, t.p4, t.b1, t.b2];
    let Some([u, v]) = frame_pixel(&terms, cam.width, cam.height, &cam.pose.scene_to_camera(p)) else {
        return false;
    };
    let inside = u >= -0.5 && v >= -0.5 && u < f64::from(cam.width) - 0.5 && v < f64::from(cam.height) - 0.5;
    inside && !scene.blocked(&centre, p, slack)
}

/// The closest point of a triangle to `p` (Ericson, Real-Time Collision Detection, 5.1.5).
pub(crate) fn closest(t: &[V; 3], p: &V) -> V {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(&ap), ac.dot(&ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(&bp), ac.dot(&bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(&cp), ac.dot(&cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// The measure (module text) of result triangles in the evaluation frame.
pub fn measure(
    result: &[[V; 3]],
    scene: &AnalyticScene,
    cameras: &[TruthCamera],
    rules: &Rules,
) -> BTreeMap<String, f64> {
    let (lo, hi) = (V::from(rules.volume[0]), V::from(rules.volume[1]));
    let tau = rules.distance;
    let clipped: Vec<[V; 3]> = result.iter().flat_map(|t| clip(t, &lo, &hi)).collect();
    let truth = truth_samples(scene, cameras, rules);

    // Accuracy on the known result samples.
    let result_samples = samples(&clipped, rules.density, rules.seed);
    let mut known: Vec<f64> = Vec::new();
    let mut no_truth = 0usize;
    for (_, p) in &result_samples {
        if cameras.iter().any(|c| sees(scene, c, p, None, tau)) {
            known.push(scene.distance(p));
        } else {
            no_truth += 1;
        }
    }
    known.sort_by(f64::total_cmp);

    // Completeness: truth samples near the clipped triangles (a grid of cells of the distance).
    let cell = |p: &V| [(p.x / tau).floor() as i64, (p.y / tau).floor() as i64, (p.z / tau).floor() as i64];
    let mut grid: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    for (k, t) in clipped.iter().enumerate() {
        let (mn, mx) = (cell(&(t[0].inf(&t[1]).inf(&t[2]))), cell(&(t[0].sup(&t[1]).sup(&t[2]))));
        for x in mn[0] - 1..=mx[0] + 1 {
            for y in mn[1] - 1..=mx[1] + 1 {
                for z in mn[2] - 1..=mx[2] + 1 {
                    grid.entry([x, y, z]).or_default().push(k);
                }
            }
        }
    }
    let near = |p: &V| {
        grid.get(&cell(p)).is_some_and(|ks| ks.iter().any(|k| (closest(&clipped[*k], p) - p).norm() <= tau))
    };
    let covered = truth.iter().filter(|p| near(p)).count();

    let mut values = scores(&known, covered, truth.len(), tau);
    values.insert("result_samples".into(), result_samples.len() as f64);
    values.insert("known_result_samples".into(), known.len() as f64);
    values.insert("no_truth_samples".into(), no_truth as f64);
    values
}

/// The fixed truth samples on the known surface: the faces in the volume sampled at the rules'
/// density and seed, kept where at least `min_views` truth cameras see them.
fn truth_samples(scene: &AnalyticScene, cameras: &[TruthCamera], rules: &Rules) -> Vec<V> {
    let faces = scene.faces(&rules.volume);
    let tris: Vec<[V; 3]> = faces.iter().map(|(t, _)| *t).collect();
    let mut truth = Vec::new();
    for (face, p) in samples(&tris, rules.density, rules.seed.wrapping_add(1)) {
        let n = &faces[face].1;
        if cameras.iter().filter(|c| sees(scene, c, &p, Some(n), rules.distance)).count() >= rules.min_views {
            truth.push(p);
        }
    }
    truth
}

/// Accuracy, RMS and 95th percentile of the sorted distances `known` of the known result
/// samples; completeness from the covered truth samples; their F-score (module text).
fn scores(known: &[f64], covered: usize, truth: usize, tau: f64) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    let completeness = if truth == 0 { 0.0 } else { covered as f64 / truth as f64 };
    let accuracy =
        (!known.is_empty()).then(|| known.iter().filter(|d| **d <= tau).count() as f64 / known.len() as f64);
    let f_score = match accuracy {
        Some(a) if a + completeness > 0.0 => 2.0 * a * completeness / (a + completeness),
        _ => 0.0,
    };
    if let Some(a) = accuracy {
        values.insert("accuracy".into(), a);
        let rms = (known.iter().map(|d| d * d).sum::<f64>() / known.len() as f64).sqrt();
        values.insert("rms".into(), rms);
        let rank = ((0.95 * known.len() as f64).ceil() as usize).clamp(1, known.len());
        values.insert("p95".into(), known[rank - 1]);
    }
    values.insert("completeness".into(), completeness);
    values.insert("f_score".into(), f_score);
    values.insert("distance".into(), tau);
    values.insert("truth_samples".into(), truth as f64);
    values
}

/// The fixed reduction grid of the cloud measure (from the fixture manifest): the origin of a
/// cell corner and the cell side, in the evaluation frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudGrid {
    pub origin: [f64; 3],
    pub cell: f64,
}

/// The measure of a point cloud in the evaluation frame (plans/fv/evaluation.md §8.4 "Dense and
/// surface", MVP-C6), with the truth side of the surface measure:
///
/// - the cloud is restricted to the evaluation volume, and each point gets its truth-domain
///   class (known when a truth camera sees its place, as for a surface sample);
/// - then it is reduced to one point per occupied cell of the fixed grid: the point nearest the
///   cell centre, among the known points of the cell when it has any, the earlier point on a tie;
/// - accuracy, RMS and the 95th percentile are over the known reduced points (each weight 1),
///   their distance the query to the analytic surface; reduced points with no truth are counted
///   apart (`no_truth_points`);
/// - completeness is the share of truth samples within the distance of the nearest point of the
///   cloud in the volume before the reduction, points with no truth included.
pub fn measure_cloud(
    points: &[V],
    scene: &AnalyticScene,
    cameras: &[TruthCamera],
    rules: &Rules,
    grid: &CloudGrid,
) -> BTreeMap<String, f64> {
    let (lo, hi) = (V::from(rules.volume[0]), V::from(rules.volume[1]));
    let tau = rules.distance;
    let inside: Vec<&V> = points.iter().filter(|p| (0..3).all(|i| p[i] >= lo[i] && p[i] <= hi[i])).collect();

    // Classes first, then the reduction.
    let origin = V::from(grid.origin);
    let key = |p: &V| ((p - origin) / grid.cell).map(|v| v.floor() as i64);
    let mut cells: std::collections::HashMap<Vector3<i64>, (bool, f64, usize)> =
        std::collections::HashMap::new();
    for (k, p) in inside.iter().enumerate() {
        let known = cameras.iter().any(|c| sees(scene, c, p, None, tau));
        let c = key(p);
        let centre = origin + (c.map(|v| v as f64) + V::repeat(0.5)) * grid.cell;
        let d = (*p - centre).norm();
        let better = |(was_known, was_d, _): &(bool, f64, usize)| (known, -d) > (*was_known, -*was_d);
        match cells.get(&c) {
            Some(old) if !better(old) => {}
            _ => {
                cells.insert(c, (known, d, k));
            }
        }
    }
    let mut known: Vec<f64> = Vec::new();
    let mut no_truth = 0usize;
    for (is_known, _, k) in cells.values() {
        if *is_known {
            known.push(scene.distance(inside[*k]));
        } else {
            no_truth += 1;
        }
    }
    known.sort_by(f64::total_cmp);

    // Completeness: truth samples near a point of the cloud in the volume (a grid of cells of the
    // distance).
    let near_key = |p: &V| (p / tau).map(|v| v.floor() as i64);
    let mut near: std::collections::HashMap<Vector3<i64>, Vec<&V>> = std::collections::HashMap::new();
    for p in &inside {
        near.entry(near_key(p)).or_default().push(p);
    }
    let truth = truth_samples(scene, cameras, rules);
    let covered = truth
        .iter()
        .filter(|t| {
            let c = near_key(t);
            (-1..=1).any(|x| {
                (-1..=1).any(|y| {
                    (-1..=1).any(|z| {
                        near.get(&(c + Vector3::new(x, y, z)))
                            .is_some_and(|ps| ps.iter().any(|p| (*p - *t).norm() <= tau))
                    })
                })
            })
        })
        .count();
    let mut values = scores(&known, covered, truth.len(), tau);
    values.insert("points".into(), points.len() as f64);
    values.insert("points_in_volume".into(), inside.len() as f64);
    values.insert("reduced_points".into(), cells.len() as f64);
    values.insert("known_points".into(), known.len() as f64);
    values.insert("no_truth_points".into(), no_truth as f64);
    values.insert("grid_cell".into(), grid.cell);
    values
}

/// One rendered map and the pinhole view of its truth camera at level 0.
struct RenderedView<'a> {
    view: crate::depth::View,
    depth: &'a crate::truth::RenderedDepth,
}

impl RenderedView<'_> {
    /// The rendered z at the pixel nearest `p`'s projection, with `p`'s z in the view; `None`
    /// outside the image or behind the camera, or where nothing was rendered.
    fn at(&self, p: &V) -> Option<(f64, f64)> {
        let x = self.view.pose.scene_to_camera(p);
        let [u, v] = self.view.project(&x)?;
        let (i, j) = (u.round(), v.round());
        if i < 0.0 || j < 0.0 || i >= f64::from(self.view.width) || j >= f64::from(self.view.height) {
            return None;
        }
        let z = f64::from(self.depth.z[j as usize * self.view.width as usize + i as usize]);
        (z > 0.0).then_some((z, x.z))
    }
}

/// The rendered maps of the cameras that have one of their own size.
fn rendered_views<'a>(
    rendered: &'a BTreeMap<String, crate::truth::RenderedDepth>,
    cameras: &[TruthCamera],
) -> Vec<RenderedView<'a>> {
    cameras
        .iter()
        .filter_map(|c| {
            let depth = rendered.get(&c.label)?;
            let view = crate::depth::View::of_truth(c, 0);
            ((depth.width, depth.height) == (view.width, view.height)).then_some(RenderedView { view, depth })
        })
        .collect()
}

/// The point nearest the centre of each occupied cell of `grid`, the earlier on a tie.
fn reduce(points: impl Iterator<Item = V>, grid: &CloudGrid) -> Vec<V> {
    let origin = V::from(grid.origin);
    let mut cells: std::collections::HashMap<Vector3<i64>, (f64, V)> = std::collections::HashMap::new();
    for p in points {
        let c = ((p - origin) / grid.cell).map(|v| v.floor() as i64);
        let centre = origin + (c.map(|v| v as f64) + V::repeat(0.5)) * grid.cell;
        let d = (p - centre).norm();
        if cells.get(&c).is_none_or(|(old, _)| d < *old) {
            cells.insert(c, (d, p));
        }
    }
    let mut out: Vec<(Vector3<i64>, V)> = cells.into_iter().map(|(c, (_, p))| (c, p)).collect();
    out.sort_by_key(|(c, _)| (c.x, c.y, c.z));
    out.into_iter().map(|(_, p)| p).collect()
}

/// An exact nearest-point index: a k-d tree over a point array, split at the median.
struct KdTree {
    points: Vec<V>,
}

impl KdTree {
    fn new(mut points: Vec<V>) -> KdTree {
        fn build(p: &mut [V], depth: usize) {
            if p.len() <= 1 {
                return;
            }
            let axis = depth % 3;
            let mid = p.len() / 2;
            p.select_nth_unstable_by(mid, |a, b| a[axis].total_cmp(&b[axis]));
            let (left, right) = p.split_at_mut(mid);
            build(left, depth + 1);
            build(&mut right[1..], depth + 1);
        }
        build(&mut points, 0);
        KdTree { points }
    }

    /// The distance from `q` to the nearest point (infinite when there is none).
    fn nearest(&self, q: &V) -> f64 {
        fn search(p: &[V], depth: usize, q: &V, best: &mut f64) {
            if p.is_empty() {
                return;
            }
            let mid = p.len() / 2;
            let axis = depth % 3;
            *best = best.min((p[mid] - q).norm_squared());
            let delta = q[axis] - p[mid][axis];
            let (near, far) =
                if delta < 0.0 { (&p[..mid], &p[mid + 1..]) } else { (&p[mid + 1..], &p[..mid]) };
            search(near, depth + 1, q, best);
            if delta * delta < *best {
                search(far, depth + 1, q, best);
            }
        }
        let mut best = f64::INFINITY;
        search(&self.points, 0, q, &mut best);
        best.sqrt()
    }
}

/// The cloud measure on rendered reference depth (plans/fv/evaluation.md §8.4, a set with depth
/// maps and no surface; BlendedMVS):
///
/// - **truth samples**: every rendered depth sample lifted with its camera, reduced to one per
///   cell of the fixed grid, kept where at least `min_views` rendered maps hold it (their depth at
///   its pixel within the distance of its z), so a surface seen in many maps gets no more weight;
/// - **known result points**: in the volume, and at least `min_views` rendered maps show the
///   point's place (a rendered depth at its pixel, the point not behind it by more than the
///   distance: space behind a rendered depth, or where none is, has no truth), as many as a truth
///   sample needs, so a place has truth samples wherever it has known points; reduced as the truth;
/// - accuracy, RMS and the 95th percentile on the known reduced points, their distance the
///   query to the nearest truth sample (the sampled-cloud query); completeness of the truth
///   samples within the distance of a point of the cloud in the volume. The values are named as
///   in [`measure_cloud`].
pub fn measure_cloud_rendered(
    points: &[V],
    rendered: &BTreeMap<String, crate::truth::RenderedDepth>,
    cameras: &[TruthCamera],
    rules: &Rules,
    grid: &CloudGrid,
) -> BTreeMap<String, f64> {
    use rayon::prelude::*;
    let (lo, hi) = (V::from(rules.volume[0]), V::from(rules.volume[1]));
    let in_volume = |p: &V| (0..3).all(|i| p[i] >= lo[i] && p[i] <= hi[i]);
    let tau = rules.distance;
    let views = rendered_views(rendered, cameras);

    let lifted = views.iter().flat_map(|r| {
        let w = r.view.width as usize;
        r.depth.z.iter().enumerate().filter(|(_, z)| **z > 0.0).map(move |(k, z)| {
            let x = r.view.ray((k % w) as f64, (k / w) as f64) * f64::from(*z);
            r.view.pose.camera_to_scene(&x)
        })
    });
    let truth: Vec<V> = reduce(lifted.filter(in_volume), grid)
        .into_par_iter()
        .filter(|p| {
            let held = views.iter().filter(|r| r.at(p).is_some_and(|(z, pz)| (z - pz).abs() <= tau)).count();
            held >= rules.min_views
        })
        .collect();

    let inside: Vec<V> = points.iter().filter(|p| in_volume(p)).copied().collect();
    let shown = |p: &V| {
        views.iter().filter(|r| r.at(p).is_some_and(|(z, pz)| pz <= z + tau)).count() >= rules.min_views
    };
    let (known_points, unknown): (Vec<V>, Vec<V>) = inside.par_iter().partition(|p| shown(p));
    let reduced_known = reduce(known_points.into_iter(), grid);
    let no_truth = reduce(unknown.into_iter(), grid).len();
    let index = KdTree::new(truth.clone());
    let mut known: Vec<f64> = reduced_known.par_iter().map(|p| index.nearest(p)).collect();
    known.sort_by(f64::total_cmp);

    let cloud = KdTree::new(inside.clone());
    let covered = truth.par_iter().filter(|t| cloud.nearest(t) <= tau).count();
    let mut values = scores(&known, covered, truth.len(), tau);
    values.insert("points".into(), points.len() as f64);
    values.insert("points_in_volume".into(), inside.len() as f64);
    values.insert("known_points".into(), known.len() as f64);
    values.insert("no_truth_points".into(), no_truth as f64);
    values.insert("grid_cell".into(), grid.cell);
    values
}

#[cfg(test)]
mod tests {
    use nalgebra::UnitQuaternion;
    use parallaxcraft_types::Pose;
    use parallaxcraft_types::sensor::FrameTerms;

    use super::*;

    fn camera(label: &str, centre: V) -> TruthCamera {
        // Looking down (−z): camera x = world x, camera y = −world y, camera z = −world z.
        let rotation = UnitQuaternion::from_axis_angle(&V::x_axis(), std::f64::consts::PI);
        TruthCamera {
            label: label.into(),
            photo: None,
            pose: Pose::from_centre(rotation, &centre),
            width: 400,
            height: 400,
            terms: FrameTerms::pinhole(300.0),
            model: parallaxcraft_types::sensor::CameraModelKind::Frame,
            max_field_angle: None,
        }
    }

    /// Rendered truth of the ground seen from above by two cameras: the truth lifted is the
    /// result with every score 1 (depth and cloud), its places seen by one map only without
    /// truth; lifted by twice the distance it scores 0; points behind the rendered surface have
    /// no truth and stay out of the accuracy.
    #[test]
    fn rendered_truth_scores_itself_offsets_and_space_behind() {
        let small = |label: &str, x: f64| TruthCamera {
            width: 40,
            height: 40,
            terms: FrameTerms::pinhole(30.0),
            ..camera(label, V::new(x, 0.0, 3.0))
        };
        let cameras = [small("a", -0.2), small("b", 0.2)];
        let rendered: BTreeMap<String, crate::truth::RenderedDepth> = cameras
            .iter()
            .map(|c| {
                (c.label.clone(), crate::truth::RenderedDepth { width: 40, height: 40, z: vec![3.0; 1600] })
            })
            .collect();
        // A pixel covers 0.1 on the ground: the distance is a few pixels, the cell a quarter of it.
        let rules = Rules {
            volume: [[-3.0, -3.0, -2.0], [3.0, 3.0, 1.0]],
            distance: 0.3,
            density: 0.0,
            seed: 0,
            min_views: 2,
        };
        let grid = CloudGrid { origin: [-3.0, -3.0, -2.0], cell: 0.075 };
        let lift = |dz: f64| -> Vec<V> {
            let mut out = Vec::new();
            for c in &cameras {
                let view = crate::depth::View::of_truth(c, 0);
                for k in 0..1600 {
                    let x = view.ray((k % 40) as f64, (k / 40) as f64) * 3.0;
                    out.push(view.pose.camera_to_scene(&x) + V::new(0.0, 0.0, dz));
                }
            }
            out
        };
        let v = measure_cloud_rendered(&lift(0.0), &rendered, &cameras, &rules, &grid);
        assert!(v["truth_samples"] > 1000.0, "{v:?}");
        assert_eq!((v["accuracy"], v["completeness"], v["rms"]), (1.0, 1.0, 0.0), "{v:?}");
        assert_eq!(v["known_points"], v["truth_samples"], "places seen by one map only have no truth: {v:?}");
        let v = measure_cloud_rendered(&lift(0.6), &rendered, &cameras, &rules, &grid);
        assert_eq!((v["accuracy"], v["completeness"]), (0.0, 0.0), "{v:?}");
        let v = measure_cloud_rendered(&lift(-1.0), &rendered, &cameras, &rules, &grid);
        assert_eq!((v["known_points"], v["f_score"]), (0.0, 0.0), "{v:?}");
        assert!(v["no_truth_points"] > 100.0, "{v:?}");

        // The depth measure on the same truth: the rendered map itself as the result.
        let view = crate::depth::View::of_truth(&cameras[0], 0);
        let (depth, valid) = (vec![3.0f32; 1600], vec![true; 1600]);
        let map = crate::depth::ResultMap { view, width: 40, height: 40, depth: &depth, valid: &valid };
        let images = [crate::depth::Image { truth: &cameras[0], maps: vec![map] }];
        let identity = crate::align::Alignment {
            scale: 1.0,
            rotation: UnitQuaternion::identity(),
            translation: V::zeros(),
            conditioning: 1.0,
            used: Vec::new(),
        };
        let depth_rules =
            crate::depth::Rules { volume: rules.volume, jump: 0.05, error_limit: 0.005, margin: 0.05 };
        let d = crate::depth::measure(
            &images,
            crate::depth::SurfaceTruth::Rendered(&rendered),
            &identity,
            0,
            &depth_rules,
            &[],
        );
        assert_eq!((d["valid_share"], d["correct_share"], d["false_share"]), (1.0, 1.0, 0.0), "{d:?}");
    }

    /// The truth is one box on the ground seen from above. The truth itself as the result
    /// scores 1; a copy lifted by twice the distance scores 0 on accuracy and completeness;
    /// a result piece where no camera sees (under the ground) is counted with no truth and not
    /// in the accuracy; an empty result has no accuracy and F-score 0.
    #[test]
    fn surface_measure_scores_truth_offsets_and_unknown_regions() {
        let scene = AnalyticScene { boxes: vec![[[-0.5, -0.5, 0.0], [0.5, 0.5, 0.5]]], ground: Some(0.0) };
        let rules = Rules {
            volume: [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
            distance: 0.02,
            density: 4000.0,
            seed: 3,
            min_views: 2,
        };
        let cameras = [camera("a", V::new(-0.3, 0.0, 3.0)), camera("b", V::new(0.3, 0.0, 3.0))];
        let tris: Vec<[V; 3]> = scene.faces(&rules.volume).into_iter().map(|(t, _)| t).collect();
        let v = measure(&tris, &scene, &cameras, &rules);
        assert!(v["truth_samples"] > 1000.0, "{v:?}");
        assert_eq!((v["accuracy"], v["completeness"], v["f_score"]), (1.0, 1.0, 1.0), "{v:?}");

        let lifted: Vec<[V; 3]> = tris.iter().map(|t| t.map(|p| p + V::z() * 0.04)).collect();
        let v = measure(&lifted, &scene, &cameras, &rules);
        assert!(v["completeness"] < 0.05 && v["accuracy"] < 0.05, "{v:?}");

        let mut below = tris.clone();
        below.push([V::new(0.6, 0.6, -0.5), V::new(0.9, 0.6, -0.5), V::new(0.6, 0.9, -0.5)]);
        let v = measure(&below, &scene, &cameras, &rules);
        assert!(v["no_truth_samples"] > 50.0 && v["accuracy"] == 1.0, "{v:?}");

        let v = measure(&[], &scene, &cameras, &rules);
        assert!(!v.contains_key("accuracy") && v["f_score"] == 0.0 && v["completeness"] == 0.0, "{v:?}");
    }

    /// The cloud measure on the same truth: the truth samples themselves as the cloud score 1
    /// (and the reduction keeps one point per cell, preferring a known point); the cloud lifted
    /// by twice the distance scores 0; points that no camera sees are counted apart and never
    /// in the accuracy, though they still count for completeness; an empty cloud has no
    /// accuracy and F-score 0.
    #[test]
    fn cloud_measure_scores_truth_offsets_reduction_and_unknown_regions() {
        let scene = AnalyticScene { boxes: vec![[[-0.5, -0.5, 0.0], [0.5, 0.5, 0.5]]], ground: Some(0.0) };
        let rules = Rules {
            volume: [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
            distance: 0.02,
            density: 4000.0,
            seed: 3,
            min_views: 2,
        };
        let grid = CloudGrid { origin: [-1.0, -1.0, -1.0], cell: 0.005 };
        let cameras = [camera("a", V::new(-0.3, 0.0, 3.0)), camera("b", V::new(0.3, 0.0, 3.0))];
        let truth = truth_samples(&scene, &cameras, &rules);
        let v = measure_cloud(&truth, &scene, &cameras, &rules, &grid);
        assert_eq!((v["accuracy"], v["completeness"], v["f_score"]), (1.0, 1.0, 1.0), "{v:?}");
        assert_eq!(v["points_in_volume"], truth.len() as f64);

        // A second copy of every point, 1 mm off: the same cells, so the reduction halves the
        // count; and a point below the ground (unseen) in a cell of its own.
        let mut doubled: Vec<V> = truth.iter().flat_map(|p| [*p, p + V::new(0.001, 0.0, 0.0)]).collect();
        doubled.push(V::new(0.7, 0.7, -0.5));
        doubled.push(V::new(5.0, 0.0, 0.0));
        let v = measure_cloud(&doubled, &scene, &cameras, &rules, &grid);
        assert!(v["reduced_points"] < 0.75 * v["points_in_volume"], "{v:?}");
        assert_eq!(
            (v["points"], v["no_truth_points"], v["accuracy"]),
            (doubled.len() as f64, 1.0, 1.0),
            "{v:?}"
        );

        let lifted: Vec<V> = truth.iter().map(|p| p + V::z() * 0.04).collect();
        let v = measure_cloud(&lifted, &scene, &cameras, &rules, &grid);
        assert!(v["completeness"] < 0.05 && v["accuracy"] < 0.05, "{v:?}");

        let v = measure_cloud(&[], &scene, &cameras, &rules, &grid);
        assert!(!v.contains_key("accuracy") && v["f_score"] == 0.0 && v["completeness"] == 0.0, "{v:?}");
    }
}
