//! The proved valid region of a calibration (plans/fv/sparse.md §5.1, "Valid image region"):
//! the search for the checked radius, with each condition bounded over cells and edge segments
//! rather than tested at samples. The rules are in the crate document.

use nalgebra::{Matrix2, Vector2};

use crate::CalibrationError;
use crate::interval::Interval;
use crate::lens::Lens;

/// The lowest accepted derivative of the radial mapping `r·L(r)` inside the valid disc.
pub const RADIAL_DERIVATIVE_MARGIN: f64 = 1e-3;
/// The lowest accepted Jacobian determinant of the distortion inside the valid disc.
pub const DETERMINANT_MARGIN: f64 = 1e-3;
/// The step of the radius search, in model units (r, or θ in radians).
pub const RADIUS_STEP: f64 = 0.01;
/// The edge segments of the image of the disc edge before refinement.
pub const RING_SAMPLES: usize = 360;
/// The angular cells of each annulus of the search before subdivision.
pub const ANNULUS_CELLS: usize = 64;
/// The most edge segments: the image of the disc edge is refined by doubling up to this when
/// the deviation of the edge from its polygon decides a test.
pub const MAX_RING_SAMPLES: usize = 8 * RING_SAMPLES;
/// The margin, in pixels, by which the image of the disc must cover the cover target.
pub const COVER_MARGIN_PX: f64 = 2.0;
/// The work limit of one search: cell and segment bounds evaluated. A part not decided at
/// the limit is "validity not established".
pub const REGION_WORK_LIMIT: usize = 2_000_000;
/// The domain limit of the frame model's radius search (tan 84.3°): the frame model does not
/// reach 90°.
pub const FRAME_MAX_RADIUS: f64 = 10.0;

/// The part of the image that the image of the valid disc must cover, grown by
/// [`COVER_MARGIN_PX`]. Masks only remove pixels, so covering the image area covers every
/// usable source region of the sensor; a circular fisheye sensor states its image circle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CoverTarget {
    /// The image area `[−0.5, w − 0.5) × [−0.5, h − 0.5)`.
    #[default]
    ImageArea,
    /// The image circle of a circular fisheye sensor: its centre and radius in pixels.
    ImageCircle { centre: Vector2<f64>, radius: f64 },
}

/// Why the search ended at the stored radius.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionEnd {
    /// The image of the disc covers the cover target with the margin.
    Covers,
    /// A condition fails just past the radius: the radial derivative or the determinant is
    /// at or below its margin somewhere, or the image of a larger edge crosses itself.
    ConditionFails,
    /// The model domain ends the search (the frame limit, or the fisheye maximum field angle).
    Domain,
    /// The work limit left a part undecided: validity not established past the radius.
    WorkLimit,
}

/// A checked valid region: the radius of the disc and why the search ended there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    /// The checked radius, in model units.
    pub radius: f64,
    pub end: RegionEnd,
}

impl Region {
    /// Whether the image of the disc covers the cover target.
    pub fn covers(&self) -> bool {
        self.end == RegionEnd::Covers
    }
}

/// The result of a bounded check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Proved,
    Fails,
    Undecided,
}

/// Whether the lens has no distortion term: its map is affine, so the radial derivative and the
/// determinant are 1 at every radius (each annulus is proved) and no disc of it covers the image
/// area before its exact ellipse holds the four grown corners.
fn distortion_free(lens: &Lens) -> bool {
    let t = &lens.terms;
    [t.k1, t.k2, t.k3, t.k4, t.p1, t.p2, t.p3, t.p4].iter().all(|v| *v == 0.0)
}

/// The first search step whose disc can cover the image area of a distortion-free lens: below
/// it the exact image of the disc misses a grown corner, and so does every polygon inscribed in
/// it. The search from there gives the result of the search from step 1 (the pinholes of
/// undistorted and virtual views: hundreds of annuli fewer).
fn first_step(lens: &Lens, target: CoverTarget) -> usize {
    if !distortion_free(lens) || target != CoverTarget::ImageArea {
        return 1;
    }
    let (lo, wx, hy) = (-0.5 - COVER_MARGIN_PX, f64::from(lens.width) - 0.5, f64::from(lens.height) - 0.5);
    let corners = [
        (lo, lo),
        (wx + COVER_MARGIN_PX, lo),
        (lo, hy + COVER_MARGIN_PX),
        (wx + COVER_MARGIN_PX, hy + COVER_MARGIN_PX),
    ];
    let r = corners.iter().map(|&(x, y)| lens.undo_affine(&Vector2::new(x, y)).norm()).fold(0.0, f64::max);
    ((r / RADIUS_STEP).floor() as usize).max(1)
}

/// Searches the region of `lens` up to `domain`.
pub(crate) fn search(lens: &Lens, domain: f64, target: CoverTarget) -> Result<Region, CalibrationError> {
    search_from(lens, domain, target, first_step(lens, target))
}

/// [`search`] from the step `first`, every annulus below it taken as proved.
fn search_from(
    lens: &Lens,
    domain: f64,
    target: CoverTarget,
    first: usize,
) -> Result<Region, CalibrationError> {
    let mut work = REGION_WORK_LIMIT;
    let mut last = 0.0;
    let mut end = RegionEnd::Domain;
    let mut step = first;
    if RADIUS_STEP * step as f64 >= domain {
        step = 1;
    } else if step > 1 {
        // Each annulus below is proved (see `distortion_free`); the search goes on from there.
        last = RADIUS_STEP * (step - 1) as f64;
    }
    loop {
        let mut r = RADIUS_STEP * step as f64;
        if r > domain {
            if last >= domain {
                break;
            }
            r = domain;
        }
        match annulus(lens, last, r, &mut work) {
            Verdict::Proved => {}
            Verdict::Fails => {
                end = RegionEnd::ConditionFails;
                break;
            }
            Verdict::Undecided => {
                end = RegionEnd::WorkLimit;
                break;
            }
        }
        match edge_check(lens, r, Some(target), &mut work) {
            EdgeVerdict { simple: Verdict::Proved, covers: true } => {
                last = r;
                end = RegionEnd::Covers;
                break;
            }
            // The disc is one-to-one but does not cover yet: grow it.
            EdgeVerdict { simple: Verdict::Proved, .. } => last = r,
            // Coverage was reached but the edge is not proved simple: the larger disc fails.
            EdgeVerdict { covers: true, simple } => {
                end = if simple == Verdict::Undecided {
                    RegionEnd::WorkLimit
                } else {
                    RegionEnd::ConditionFails
                };
                break;
            }
            // Not covering and not proved simple: keep growing; the edge of the final disc is
            // checked below.
            EdgeVerdict { .. } => last = r,
        }
        if r >= domain {
            break;
        }
        step += 1;
    }
    // The edge of the stored disc must not cross itself; step back until it does not.
    if end != RegionEnd::Covers {
        while last > 0.0 {
            match edge_check(lens, last, None, &mut work).simple {
                Verdict::Proved => break,
                Verdict::Fails => end = RegionEnd::ConditionFails,
                Verdict::Undecided => end = RegionEnd::WorkLimit,
            }
            last = (last - RADIUS_STEP).max(0.0);
            if last < RADIUS_STEP * 0.5 {
                last = 0.0;
            }
        }
    }
    if last > 0.0 { Ok(Region { radius: last, end }) } else { Err(CalibrationError::NoValidRegion) }
}

/// Bounds the radial derivative over (r0, r1] and the determinant over the annulus
/// r0 ≤ |q| ≤ r1, subdividing cells the bounds do not decide.
fn annulus(lens: &Lens, r0: f64, r1: f64, work: &mut usize) -> Verdict {
    // Radial derivative, by bisection of the radius interval.
    let mut stack = vec![(r0, r1)];
    while let Some((a, b)) = stack.pop() {
        if *work == 0 {
            return Verdict::Undecided;
        }
        *work -= 1;
        if lens.radial_derivative(0.5 * (a + b)) <= RADIAL_DERIVATIVE_MARGIN
            || lens.radial_derivative(b) <= RADIAL_DERIVATIVE_MARGIN
        {
            return Verdict::Fails;
        }
        let bound = lens.radial_derivative_bound(Interval::new(a, b));
        if bound.above(RADIAL_DERIVATIVE_MARGIN) {
            continue;
        }
        if b - a < 1e-12 {
            return Verdict::Undecided;
        }
        let m = 0.5 * (a + b);
        stack.push((a, m));
        stack.push((m, b));
    }
    // Determinant, over polar cells.
    let da = std::f64::consts::TAU / ANNULUS_CELLS as f64;
    let mut cells: Vec<(f64, f64, f64, f64)> =
        (0..ANNULUS_CELLS).map(|i| (r0, r1, da * i as f64, da * (i + 1) as f64)).collect();
    while let Some((ra, rb, aa, ab)) = cells.pop() {
        if *work == 0 {
            return Verdict::Undecided;
        }
        *work -= 1;
        // A concrete point at or below the margin fails the condition at once.
        let (rm, am) = (0.5 * (ra + rb), 0.5 * (aa + ab));
        for (r, a) in [(rm, am), (rb, aa)] {
            if lens.distort(r * a.cos(), r * a.sin()).jac.determinant() <= DETERMINANT_MARGIN {
                return Verdict::Fails;
            }
        }
        let j = jacobian_over_cell(lens, ra, rb, aa, ab);
        let det = j[0] * j[3] - j[1] * j[2];
        if det.above(DETERMINANT_MARGIN) {
            continue;
        }
        if rb - ra < 1e-12 && ab - aa < 1e-12 {
            return Verdict::Undecided;
        }
        cells.push((ra, rm, aa, am));
        cells.push((rm, rb, aa, am));
        cells.push((ra, rm, am, ab));
        cells.push((rm, rb, am, ab));
    }
    Verdict::Proved
}

fn jacobian_over_cell(lens: &Lens, ra: f64, rb: f64, aa: f64, ab: f64) -> [Interval; 4] {
    let r = Interval::new(ra, rb);
    let angle = Interval::new(aa, ab);
    let x = r * angle.cos();
    let y = r * angle.sin();
    lens.jacobian_bound(x, y, r.sqr())
}

/// The result of the edge check at one radius.
#[derive(Clone, Copy, Debug)]
struct EdgeVerdict {
    simple: Verdict,
    covers: bool,
}

/// The image of the edge of the disc of radius r: a polygon of N samples and, per segment, a
/// bound on how far the curve leaves its chord. With a target, the simple test runs only when
/// the curve covers it (the winding test needs a simple curve; a disc that does not cover yet
/// grows); with none, it always runs. N doubles while a deviation bound decides a test.
fn edge_check(lens: &Lens, r: f64, target: Option<CoverTarget>, work: &mut usize) -> EdgeVerdict {
    if let Some(t) = target {
        let points = Edge::points(lens, r, RING_SAMPLES);
        let unbounded = Edge { points, deviation: vec![0.0; RING_SAMPLES], monotone: true };
        if !unbounded.covers(lens, t, false) {
            return EdgeVerdict { simple: Verdict::Undecided, covers: false };
        }
    }
    let mut n = RING_SAMPLES;
    loop {
        let Some(edge) = Edge::new(lens, r, n, work) else {
            return EdgeVerdict { simple: Verdict::Undecided, covers: false };
        };
        let can_refine = n < MAX_RING_SAMPLES && edge.deviation.iter().any(|&d| d > 0.25);
        let covers = match target {
            Some(t) => {
                let covers = edge.monotone && edge.covers(lens, t, true);
                if !covers {
                    if can_refine && edge.monotone && edge.covers(lens, t, false) {
                        n *= 2;
                        continue;
                    }
                    return EdgeVerdict { simple: Verdict::Undecided, covers: false };
                }
                true
            }
            None => false,
        };
        let simple = if edge.monotone { edge.simple(work) } else { Verdict::Fails };
        if simple == Verdict::Undecided && can_refine && *work > 0 {
            n *= 2;
            continue;
        }
        return EdgeVerdict { simple, covers };
    }
}

struct Edge {
    points: Vec<Vector2<f64>>,
    /// Per segment i (from point i to i + 1): the most the curve leaves the chord, in pixels.
    deviation: Vec<f64>,
    /// Every curve piece moves forward along its own chord and the next one's: no piece and
    /// no two neighbouring pieces cross themselves.
    monotone: bool,
}

impl Edge {
    /// The image of n equally spaced points of the circle of radius r.
    fn points(lens: &Lens, r: f64, n: usize) -> Vec<Vector2<f64>> {
        let da = std::f64::consts::TAU / n as f64;
        (0..n)
            .map(|i| {
                let a = da * i as f64;
                let d = lens.distort(r * a.cos(), r * a.sin());
                lens.pixel_of(d.xd, d.yd)
            })
            .collect()
    }

    fn new(lens: &Lens, r: f64, n: usize, work: &mut usize) -> Option<Self> {
        let da = std::f64::consts::TAU / n as f64;
        let points = Self::points(lens, r, n);
        // The tangent γ′(a) = r · A · J · (−sin a, cos a), bounded per segment.
        let affine = lens.affine();
        let ri = Interval::point(r);
        let mut tangents = Vec::with_capacity(n);
        for i in 0..n {
            if *work == 0 {
                return None;
            }
            *work -= 1;
            let angle = Interval::new(da * i as f64, da * (i + 1) as f64);
            let (c, s) = (angle.cos(), angle.sin());
            let j = lens.jacobian_bound(ri * c, ri * s, ri.sqr());
            // J · t with t = (−s, c), then A ·, then r ·.
            let jt = [-(j[0] * s) + j[1] * c, -(j[2] * s) + j[3] * c];
            tangents.push(apply(&affine, jt).map(|v| v * r));
        }
        let mut deviation = Vec::with_capacity(n);
        let mut monotone = true;
        for i in 0..n {
            let chord = points[(i + 1) % n] - points[i];
            let len = chord.norm();
            if len.is_nan() || len <= 0.0 {
                return Some(Self { points, deviation: vec![f64::INFINITY; n], monotone: false });
            }
            let d = chord / len;
            let normal = Vector2::new(-d.y, d.x);
            let along = |g: &[Interval; 2]| g[0] * d.x + g[1] * d.y;
            let across = tangents[i][0] * normal.x + tangents[i][1] * normal.y;
            deviation.push(across.mag() * da / 2.0);
            if !(along(&tangents[i]).above(0.0) && along(&tangents[(i + 1) % n]).above(0.0)) {
                monotone = false;
            }
        }
        Some(Self { points, deviation, monotone })
    }

    /// Whether the curve is simple: every two segments that are not neighbours stay further
    /// apart than their two deviation bounds.
    fn simple(&self, work: &mut usize) -> Verdict {
        let n = self.points.len();
        let boxes: Vec<(Vector2<f64>, Vector2<f64>)> = (0..n)
            .map(|i| {
                let (a, b) = (self.points[i], self.points[(i + 1) % n]);
                let pad = self.deviation[i];
                (a.inf(&b).add_scalar(-pad), a.sup(&b).add_scalar(pad))
            })
            .collect();
        for i in 0..n {
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let (lo_i, hi_i) = boxes[i];
                let (lo_j, hi_j) = boxes[j];
                if lo_i.x > hi_j.x || lo_j.x > hi_i.x || lo_i.y > hi_j.y || lo_j.y > hi_i.y {
                    continue;
                }
                if *work == 0 {
                    return Verdict::Undecided;
                }
                *work -= 1;
                let gap = segment_distance(
                    self.points[i],
                    self.points[(i + 1) % n],
                    self.points[j],
                    self.points[(j + 1) % n],
                );
                if gap <= self.deviation[i] + self.deviation[j] {
                    return if gap == 0.0 { Verdict::Fails } else { Verdict::Undecided };
                }
            }
        }
        Verdict::Proved
    }

    /// Whether the simple curve encloses the target grown by the margin: every segment keeps
    /// more than its deviation away from it, and the polygon winds around a point of it.
    /// With `bounded` false, the deviation bounds are left out: a pass then only says that
    /// refining the polygon may decide the test.
    fn covers(&self, lens: &Lens, target: CoverTarget, bounded: bool) -> bool {
        let n = self.points.len();
        let dev = |i: usize| if bounded { self.deviation[i] } else { 0.0 };
        let m = COVER_MARGIN_PX;
        let seg = |i: usize| (self.points[i], self.points[(i + 1) % n]);
        match target {
            CoverTarget::ImageArea => {
                let lo = Vector2::new(-0.5 - m, -0.5 - m);
                let hi = Vector2::new(f64::from(lens.width) - 0.5 + m, f64::from(lens.height) - 0.5 + m);
                (0..n).all(|i| {
                    let (a, b) = seg(i);
                    segment_rect_distance(a, b, lo, hi) > dev(i)
                }) && winding_number(&self.points, &((lo + hi) / 2.0)) != 0
            }
            CoverTarget::ImageCircle { centre, radius } => {
                (0..n).all(|i| {
                    let (a, b) = seg(i);
                    point_segment_distance(centre, a, b) - (radius + m) > dev(i)
                }) && winding_number(&self.points, &centre) != 0
            }
        }
    }
}

fn apply(m: &Matrix2<f64>, v: [Interval; 2]) -> [Interval; 2] {
    [v[0] * m[(0, 0)] + v[1] * m[(0, 1)], v[0] * m[(1, 0)] + v[1] * m[(1, 1)]]
}

fn point_segment_distance(p: Vector2<f64>, a: Vector2<f64>, b: Vector2<f64>) -> f64 {
    let ab = b - a;
    let len2 = ab.norm_squared();
    let t = if len2 > 0.0 { ((p - a).dot(&ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (a + ab * t - p).norm()
}

fn cross(a: Vector2<f64>, b: Vector2<f64>) -> f64 {
    a.x * b.y - a.y * b.x
}

fn segments_cross(a: Vector2<f64>, b: Vector2<f64>, c: Vector2<f64>, d: Vector2<f64>) -> bool {
    let d1 = cross(b - a, c - a);
    let d2 = cross(b - a, d - a);
    let d3 = cross(d - c, a - c);
    let d4 = cross(d - c, b - c);
    d1 * d2 <= 0.0 && d3 * d4 <= 0.0 && !(d1 == 0.0 && d2 == 0.0)
}

fn segment_distance(a: Vector2<f64>, b: Vector2<f64>, c: Vector2<f64>, d: Vector2<f64>) -> f64 {
    if segments_cross(a, b, c, d) {
        return 0.0;
    }
    point_segment_distance(a, c, d)
        .min(point_segment_distance(b, c, d))
        .min(point_segment_distance(c, a, b))
        .min(point_segment_distance(d, a, b))
}

fn segment_rect_distance(a: Vector2<f64>, b: Vector2<f64>, lo: Vector2<f64>, hi: Vector2<f64>) -> f64 {
    let inside = |p: Vector2<f64>| p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y;
    if inside(a) || inside(b) {
        return 0.0;
    }
    let corners = [lo, Vector2::new(hi.x, lo.y), hi, Vector2::new(lo.x, hi.y)];
    (0..4).map(|k| segment_distance(a, b, corners[k], corners[(k + 1) % 4])).fold(f64::INFINITY, f64::min)
}

/// The winding number of a closed polygon around a point (Sunday's crossing rule).
pub(crate) fn winding_number(polygon: &[Vector2<f64>], p: &Vector2<f64>) -> i32 {
    let mut wn = 0;
    let n = polygon.len();
    for i in 0..n {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        let side = (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
        if a.y <= p.y {
            if b.y > p.y && side > 0.0 {
                wn += 1;
            }
        } else if b.y <= p.y && side < 0.0 {
            wn -= 1;
        }
    }
    wn
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_types::sensor::FrameTerms;

    /// The fast start of a distortion-free lens finds the region of the full search (wide and
    /// narrow pinholes, skew, offset principal points), in a fraction of its time.
    #[test]
    fn a_pinhole_region_is_the_full_search_region() {
        for (w, h, terms) in [
            (64, 48, FrameTerms { cx: 1.7, cy: -2.3, b1: 0.8, ..FrameTerms::pinhole(60.0) }),
            (300, 180, FrameTerms { cx: -40.0, cy: 12.5, b1: -3.0, b2: 0.4, ..FrameTerms::pinhole(35.0) }),
            (41, 56, FrameTerms { cx: 9.0, cy: -20.0, ..FrameTerms::pinhole(8.0) }),
        ] {
            let lens = Lens { width: w, height: h, terms };
            assert!(first_step(&lens, CoverTarget::ImageArea) > 10, "{terms:?}");
            let fast = search(&lens, FRAME_MAX_RADIUS, CoverTarget::ImageArea).unwrap();
            let full = search_from(&lens, FRAME_MAX_RADIUS, CoverTarget::ImageArea, 1).unwrap();
            assert_eq!(fast, full, "{terms:?}");
        }
    }
}
