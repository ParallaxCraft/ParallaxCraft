//! Handles in the 3D view (app subplan §6.6 "Work volume editing (FV, M4-07)"; UI-074): the
//! geometry of dragging a box (a work volume) by its handles, and the drag primitives that other
//! handles reuse (the orientation's rotate tool turns with [`ring_angle`]).
//!
//! All of it is `f64` in the frame the view shows, from rays of the view camera ([`ray_at`]): a
//! model frame far from its origin keeps its precision, which the `f32` rays of a picking camera
//! would not.
//!
//! **A drag starts from a stored reference** ([`BoxDrag`]: the box, the handle, the press point on
//! the handle's constraint) and computes each preview from it and the pointer's ray alone, never
//! from the previous preview. A ray that gives no stable point on the constraint (a plane seen
//! edge-on, a line seen end-on, a turn whose point is at its pivot, a point behind the eye) gives
//! no preview ([`BoxDrag::preview`] is `None`): the box does not move by a jump, and the caller
//! keeps what it showed. A press with no stable point starts no drag at all.
//!
//! The handles of a box: a square at the middle of each face resizes the box along that face's
//! axis (the opposite face stays); a drag on a face elsewhere moves the box in that face's plane;
//! a ring about each box axis through the centre turns the box about it. No handle changes the
//! model frame: the end of a drag is one `work_volume.set` of the new box.
//!
//! The rotate tool of the model frame ([`FrameRings`], pxc-gx1b) is a ring about each model axis
//! through the box centre, all of one radius, and the axes themselves: a drag on a ring turns
//! the axes with the pointer ([`RingDrag`]), and its end is one `model_frame.orient`. The rings
//! of both are drawn and picked by the same code.

use crate::layer::{Geometry, Topology, Vertex};
use parallaxcraft_commands::view::ViewCamera;

/// A point or a direction in the frame of the view.
pub type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: V3) -> Option<V3> {
    let n = norm(a);
    (n.is_finite() && n > 0.0).then(|| mul(a, 1.0 / n))
}

/// The smallest angle between a ray and a plane, or between a ray and a line, that gives a
/// stable drag: closer to edge-on (end-on) a pixel of pointer moves the point without bound.
pub const STABLE_DEG: f64 = 6.0;

/// The part of a ring's radius around its pivot where a turn has no stable angle.
pub const PIVOT_PART: f64 = 0.05;

/// A ray of the view: from `origin` along the unit `dir`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: V3,
    pub dir: V3,
}

impl Ray {
    /// The point at `t` along the ray.
    pub fn at(&self, t: f64) -> V3 {
        add(self.origin, mul(self.dir, t))
    }
}

/// The ray of the view camera through the screen point `at` (pixels from the viewport's top
/// left) of a viewport of `viewport` pixels: the inverse of the projection of
/// [`crate::camera::RenderCamera`]. None for a degenerate camera or viewport.
pub fn ray_at(camera: &ViewCamera, viewport: [f32; 2], at: [f32; 2]) -> Option<Ray> {
    let forward = unit(sub(camera.target, camera.eye))?;
    let right = unit(cross(forward, camera.up))?;
    let up = cross(right, forward);
    let (w, h) = (f64::from(viewport[0]), f64::from(viewport[1]));
    let tan = (camera.fov_deg.to_radians() / 2.0).tan();
    if !(w > 0.0 && h > 0.0 && tan.is_finite() && tan > 0.0) {
        return None;
    }
    let x = 2.0 * f64::from(at[0]) / w - 1.0;
    let y = 1.0 - 2.0 * f64::from(at[1]) / h;
    let dir = add(forward, add(mul(right, x * tan * w / h), mul(up, y * tan)));
    Some(Ray { origin: camera.eye, dir: unit(dir)? })
}

/// The point where `ray` meets the plane through `point` with the normal `normal` (a unit
/// vector), in front of the eye; none when the ray is within [`STABLE_DEG`] of the plane.
pub fn plane_point(point: V3, normal: V3, ray: &Ray) -> Option<V3> {
    let d = dot(normal, ray.dir);
    if d.abs() < STABLE_DEG.to_radians().sin() {
        return None;
    }
    let t = dot(normal, sub(point, ray.origin)) / d;
    (t.is_finite() && t > 0.0).then(|| ray.at(t))
}

/// The parameter `s` of the point `point + s · dir` of the line (a unit `dir`) nearest to `ray`,
/// with the nearest point of the ray in front of the eye; none when the ray is within
/// [`STABLE_DEG`] of the line (the line is seen end-on).
pub fn line_param(point: V3, dir: V3, ray: &Ray) -> Option<f64> {
    let b = dot(dir, ray.dir);
    let denom = 1.0 - b * b;
    if denom < STABLE_DEG.to_radians().sin().powi(2) {
        return None;
    }
    let w = sub(point, ray.origin);
    let (d, e) = (dot(dir, w), dot(ray.dir, w));
    let s = (b * e - d) / denom;
    let t = (e - b * d) / denom;
    (s.is_finite() && t > 0.0).then_some(s)
}

/// The signed angle (radians, right-handed about `axis`, a unit vector) that turns the press
/// point of a ring to the point of `ray`, both on the plane through `pivot` normal to `axis`.
/// None when either ray gives no stable point on the plane, or either point is within
/// [`PIVOT_PART`] of `radius` from the pivot (a drag that starts at the pivot has no angle).
pub fn ring_angle(pivot: V3, axis: V3, radius: f64, press: &Ray, ray: &Ray) -> Option<f64> {
    let near = PIVOT_PART * radius;
    let arm = |r: &Ray| {
        let v = sub(plane_point(pivot, axis, r)?, pivot);
        let v = sub(v, mul(axis, dot(v, axis)));
        (norm(v) > near).then_some(v)
    };
    let (a, b) = (arm(press)?, arm(ray)?);
    let angle = dot(axis, cross(a, b)).atan2(dot(a, b));
    angle.is_finite().then_some(angle)
}

/// `v` turned by `angle` (radians) about the unit `axis` (Rodrigues).
pub fn turn(v: V3, axis: V3, angle: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    add(add(mul(v, c), mul(cross(axis, v), s)), mul(axis, dot(axis, v) * (1.0 - c)))
}

/// A box: its centre, its unit axes X, Y, Z (a proper rotation) and half its side along each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxShape {
    pub centre: V3,
    pub axes: [V3; 3],
    pub half: [f64; 3],
}

/// A handle of a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoxHandle {
    /// The square in the middle of the face on the `positive` (else negative) side of `axis`:
    /// moves that face along the axis, the opposite face stays.
    Face { axis: usize, positive: bool },
    /// A face elsewhere: moves the box in the plane of the faces normal to `axis`.
    Move { axis: usize, positive: bool },
    /// The ring about `axis` through the centre: turns the box about it.
    Turn { axis: usize },
}

/// The smallest side a resize leaves, as a part of the side it started from.
const SMALLEST_PART: f64 = 1.0e-3;

impl BoxShape {
    /// The middle of the face on the `positive` side of `axis` (else the negative side).
    pub fn face_centre(&self, axis: usize, positive: bool) -> V3 {
        let sign = if positive { 1.0 } else { -1.0 };
        add(self.centre, mul(self.axes[axis], sign * self.half[axis]))
    }

    /// The radius of the ring about `axis`: it goes round the box's section across that axis.
    pub fn ring_radius(&self, axis: usize) -> f64 {
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        1.1 * (self.half[a].powi(2) + self.half[b].powi(2)).sqrt()
    }

    /// The side of the squares of the face handles.
    fn square(&self) -> f64 {
        0.15 * self.half.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// The first face the ray enters, with its distance along the ray: the axis and the side.
    pub fn hit(&self, ray: &Ray) -> Option<(f64, usize, bool)> {
        let o = sub(ray.origin, self.centre);
        let (mut near, mut far) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut face = None;
        for k in 0..3 {
            let (p, d) = (dot(o, self.axes[k]), dot(ray.dir, self.axes[k]));
            if d.abs() < 1e-15 {
                if p.abs() > self.half[k] {
                    return None;
                }
                continue;
            }
            let (t0, t1) = ((-self.half[k] - p) / d, (self.half[k] - p) / d);
            let (lo, hi) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
            if lo > near {
                near = lo;
                // The ray enters through the side it comes from.
                face = Some((k, d < 0.0));
            }
            far = far.min(hi);
        }
        let (k, positive) = face?;
        (near <= far && near > 0.0).then_some((near, k, positive))
    }
}

/// A drag of a box by one of its handles: the stored reference that every preview starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxDrag {
    pub reference: BoxShape,
    pub handle: BoxHandle,
    /// The ray at the press.
    pub press: Ray,
}

impl BoxDrag {
    /// Starts a drag of `handle` of `reference` from the press ray; none when the ray gives no
    /// stable point on the handle (the drag then moves nothing).
    pub fn start(reference: BoxShape, handle: BoxHandle, press: Ray) -> Option<Self> {
        let drag = Self { reference, handle, press };
        drag.preview(&press).map(|_| drag)
    }

    /// The box with the pointer on `ray`, from the reference alone; none when `ray` gives no
    /// stable point on the handle (the caller keeps what it showed: no jump).
    pub fn preview(&self, ray: &Ray) -> Option<BoxShape> {
        let r = &self.reference;
        let mut out = *r;
        match self.handle {
            BoxHandle::Face { axis, positive } => {
                let (point, dir) = (r.face_centre(axis, positive), r.axes[axis]);
                let moved = line_param(point, dir, ray)? - line_param(point, dir, &self.press)?;
                let sign = if positive { 1.0 } else { -1.0 };
                let opposite = r.face_centre(axis, !positive);
                let half = (r.half[axis] + sign * moved / 2.0).max(SMALLEST_PART * r.half[axis]);
                out.half[axis] = half;
                out.centre = add(opposite, mul(dir, sign * half));
            }
            BoxHandle::Move { axis, positive } => {
                let (point, normal) = (r.face_centre(axis, positive), r.axes[axis]);
                let moved = sub(plane_point(point, normal, ray)?, plane_point(point, normal, &self.press)?);
                out.centre = add(r.centre, moved);
            }
            BoxHandle::Turn { axis } => {
                let a = r.axes[axis];
                let angle = ring_angle(r.centre, a, r.ring_radius(axis), &self.press, ray)?;
                out.axes = r.axes.map(|v| turn(v, a, angle));
            }
        }
        let finite =
            out.centre.iter().chain(&out.half).chain(out.axes.iter().flatten()).all(|v| v.is_finite());
        finite.then_some(out)
    }
}

/// The colours of the handles along the box axes X, Y, Z (those of the box's axis lines), and
/// of the handle under the pointer or in a drag.
pub const HANDLE_AXES: [[u8; 4]; 3] = [[220, 80, 80, 255], [90, 190, 90, 255], [90, 130, 235, 255]];
pub const HANDLE_ACTIVE: [u8; 4] = [255, 255, 255, 255];

/// The segments of a drawn ring.
const RING_SEGMENTS: usize = 64;

/// The closed line of the circle of radius `r` about `centre` in the plane of the unit vectors
/// `u` and `v`.
fn circle(centre: V3, u: V3, v: V3, r: f64) -> Vec<V3> {
    (0..=RING_SEGMENTS)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / RING_SEGMENTS as f64;
            add(centre, add(mul(u, r * a.cos()), mul(v, r * a.sin())))
        })
        .collect()
}

/// The points of the ring about `axis` of `b`.
fn ring_points(b: &BoxShape, axis: usize) -> Vec<V3> {
    circle(b.centre, b.axes[(axis + 1) % 3], b.axes[(axis + 2) % 3], b.ring_radius(axis))
}

/// The depth along `ray` of the point of the line `ring` nearest to the screen point `at`, when
/// that point is within `r` pixels of it on the screen.
fn ring_depth(
    ring: &[V3],
    camera: &ViewCamera,
    viewport: [f32; 2],
    at: [f32; 2],
    r: f64,
    ray: &Ray,
) -> Option<f64> {
    let at = [f64::from(at[0]), f64::from(at[1])];
    let mut best: Option<f64> = None;
    for pair in ring.windows(2) {
        let (Some(p), Some(q)) = (screen_of(camera, viewport, pair[0]), screen_of(camera, viewport, pair[1]))
        else {
            continue;
        };
        let pq = [q[0] - p[0], q[1] - p[1]];
        let len2 = pq[0] * pq[0] + pq[1] * pq[1];
        let t = if len2 > 0.0 {
            (((at[0] - p[0]) * pq[0] + (at[1] - p[1]) * pq[1]) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let off = ((p[0] + t * pq[0] - at[0]).powi(2) + (p[1] + t * pq[1] - at[1]).powi(2)).sqrt();
        if off <= r {
            let depth = dot(sub(add(pair[0], mul(sub(pair[1], pair[0]), t)), ray.origin), ray.dir);
            if best.is_none_or(|d| depth < d) {
                best = Some(depth);
            }
        }
    }
    best
}

/// The handles of `b` as lines: a square at each face middle and a ring about each axis, in the
/// colour of their axis, `active` in [`HANDLE_ACTIVE`].
pub fn handle_lines(b: &BoxShape, active: Option<BoxHandle>) -> Geometry {
    let mut out = Vec::new();
    let mut line = |p: V3, q: V3, colour: [u8; 4]| {
        out.push(Vertex { position: p, colour });
        out.push(Vertex { position: q, colour });
    };
    let s = b.square() / 2.0;
    for axis in 0..3 {
        let (u, v) = (b.axes[(axis + 1) % 3], b.axes[(axis + 2) % 3]);
        for positive in [false, true] {
            let colour = if active == Some(BoxHandle::Face { axis, positive }) {
                HANDLE_ACTIVE
            } else {
                HANDLE_AXES[axis]
            };
            let c = b.face_centre(axis, positive);
            let corner = |a: f64, b: f64| add(c, add(mul(u, a * s), mul(v, b * s)));
            let corners = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
            for k in 0..4 {
                line(corners[k], corners[(k + 1) % 4], colour);
            }
            line(corners[0], corners[2], colour);
            line(corners[1], corners[3], colour);
        }
        let colour = if active == Some(BoxHandle::Turn { axis }) { HANDLE_ACTIVE } else { HANDLE_AXES[axis] };
        let ring = ring_points(b, axis);
        for pair in ring.windows(2) {
            line(pair[0], pair[1], colour);
        }
    }
    Geometry::plain(Topology::Lines, out)
}

/// The handle of `b` under the screen point `at` (see [`ray_at`] for the arguments): a face
/// square within `radius` pixels of its middle, else a ring within `radius` pixels, else the face
/// the ray enters (a move). The nearest to the eye wins among squares and rings.
pub fn pick_handle(
    b: &BoxShape,
    camera: &ViewCamera,
    viewport: [f32; 2],
    at: [f32; 2],
    radius: f32,
) -> Option<BoxHandle> {
    let ray = ray_at(camera, viewport, at)?;
    let screen = |p: V3| screen_of(camera, viewport, p);
    let off = |s: [f64; 2]| ((s[0] - f64::from(at[0])).powi(2) + (s[1] - f64::from(at[1])).powi(2)).sqrt();
    let depth = |p: V3| dot(sub(p, ray.origin), ray.dir);
    let mut best: Option<(f64, BoxHandle)> = None;
    let offer = |best: &mut Option<(f64, BoxHandle)>, d: f64, h: BoxHandle| {
        if best.is_none_or(|(e, _)| d < e) {
            *best = Some((d, h));
        }
    };
    let r = f64::from(radius);
    for axis in 0..3 {
        for positive in [false, true] {
            let c = b.face_centre(axis, positive);
            if screen(c).is_some_and(|s| off(s) <= r) {
                offer(&mut best, depth(c), BoxHandle::Face { axis, positive });
            }
        }
    }
    if best.is_none() {
        for axis in 0..3 {
            if let Some(d) = ring_depth(&ring_points(b, axis), camera, viewport, at, r, &ray) {
                offer(&mut best, d, BoxHandle::Turn { axis });
            }
        }
    }
    if let Some((_, h)) = best {
        return Some(h);
    }
    b.hit(&ray).map(|(_, axis, positive)| BoxHandle::Move { axis, positive })
}

/// The rotate tool of a frame: a ring about each of its unit `axes` (a proper rotation, in the
/// frame of the view) through `centre`, all of one `radius`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameRings {
    pub centre: V3,
    pub axes: [V3; 3],
    pub radius: f64,
}

impl FrameRings {
    /// The rings about the model `axes` round the box `b`: through its centre, just outside the
    /// sphere about its corners.
    pub fn about(b: &BoxShape, axes: [V3; 3]) -> Self {
        Self { centre: b.centre, axes, radius: 1.15 * norm(b.half) }
    }

    fn ring(&self, axis: usize) -> Vec<V3> {
        circle(self.centre, self.axes[(axis + 1) % 3], self.axes[(axis + 2) % 3], self.radius)
    }

    /// The rings and the axes (from the centre to the rings) as lines, in the colour of their
    /// axis, the ring of `active` in [`HANDLE_ACTIVE`].
    pub fn lines(&self, active: Option<usize>) -> Geometry {
        let mut out = Vec::new();
        for axis in 0..3 {
            let colour = if active == Some(axis) { HANDLE_ACTIVE } else { HANDLE_AXES[axis] };
            for pair in self.ring(axis).windows(2) {
                out.push(Vertex { position: pair[0], colour });
                out.push(Vertex { position: pair[1], colour });
            }
            out.push(Vertex { position: self.centre, colour: HANDLE_AXES[axis] });
            out.push(Vertex {
                position: add(self.centre, mul(self.axes[axis], self.radius)),
                colour: HANDLE_AXES[axis],
            });
        }
        Geometry::plain(Topology::Lines, out)
    }

    /// The axis of the ring within `radius` pixels of the screen point `at` (see [`ray_at`]),
    /// the nearest to the eye of those.
    pub fn pick(&self, camera: &ViewCamera, viewport: [f32; 2], at: [f32; 2], radius: f32) -> Option<usize> {
        let ray = ray_at(camera, viewport, at)?;
        (0..3)
            .filter_map(|axis| {
                Some((ring_depth(&self.ring(axis), camera, viewport, at, f64::from(radius), &ray)?, axis))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, axis)| axis)
    }
}

/// A drag of a ring of [`FrameRings`]: the stored reference that every preview starts from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingDrag {
    pub reference: FrameRings,
    pub axis: usize,
    /// The ray at the press.
    pub press: Ray,
}

impl RingDrag {
    /// Starts a drag of the ring about `axis`; none when the press gives no stable angle.
    pub fn start(reference: FrameRings, axis: usize, press: Ray) -> Option<Self> {
        let drag = Self { reference, axis, press };
        drag.angle(&press).map(|_| drag)
    }

    /// The angle (radians, right-handed about the ring's axis) that the pointer on `ray` turned
    /// the ring by; none when `ray` gives no stable point on its plane.
    pub fn angle(&self, ray: &Ray) -> Option<f64> {
        let r = &self.reference;
        ring_angle(r.centre, r.axes[self.axis], r.radius, &self.press, ray)
    }

    /// The rings with their axes turned by the angle of `ray`, from the reference alone.
    pub fn preview(&self, ray: &Ray) -> Option<FrameRings> {
        let angle = self.angle(ray)?;
        let a = self.reference.axes[self.axis];
        Some(FrameRings { axes: self.reference.axes.map(|v| turn(v, a, angle)), ..self.reference })
    }
}

/// The screen position (pixels) of `p`, none behind the eye.
pub fn screen_of(camera: &ViewCamera, viewport: [f32; 2], p: V3) -> Option<[f64; 2]> {
    let forward = unit(sub(camera.target, camera.eye))?;
    let right = unit(cross(forward, camera.up))?;
    let up = cross(right, forward);
    let d = sub(p, camera.eye);
    let z = dot(d, forward);
    let tan = (camera.fov_deg.to_radians() / 2.0).tan();
    let (w, h) = (f64::from(viewport[0]), f64::from(viewport[1]));
    if !(z > 0.0 && tan > 0.0 && w > 0.0 && h > 0.0) {
        return None;
    }
    let x = dot(d, right) / (z * tan * w / h);
    let y = dot(d, up) / (z * tan);
    Some([(x + 1.0) * w / 2.0, (1.0 - y) * h / 2.0])
}

/// A similarity from the internal frame of a box to its world frame: x_w = s R x_i + t, with
/// the rotation as a unit quaternion (w, x, y, z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldOf {
    pub scale: f64,
    pub rotation: [f64; 4],
    pub translation: V3,
}

/// `v` turned by the unit quaternion `q` (w, x, y, z).
fn rotate(q: [f64; 4], v: V3) -> V3 {
    let (w, u) = (q[0], [q[1], q[2], q[3]]);
    let t = mul(cross(u, v), 2.0);
    add(add(v, mul(t, w)), cross(u, t))
}

/// The unit quaternion (w, x, y, z) of the rotation whose columns are `c` (Shepperd's method).
fn quaternion_of(c: [V3; 3]) -> [f64; 4] {
    // m[r][k]: row r of column k.
    let m = |r: usize, k: usize| c[k][r];
    let trace = m(0, 0) + m(1, 1) + m(2, 2);
    let q = if trace > 0.0 {
        let s = 2.0 * (trace + 1.0).sqrt();
        [s / 4.0, (m(2, 1) - m(1, 2)) / s, (m(0, 2) - m(2, 0)) / s, (m(1, 0) - m(0, 1)) / s]
    } else if m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2) {
        let s = 2.0 * (1.0 + m(0, 0) - m(1, 1) - m(2, 2)).sqrt();
        [(m(2, 1) - m(1, 2)) / s, s / 4.0, (m(0, 1) + m(1, 0)) / s, (m(0, 2) + m(2, 0)) / s]
    } else if m(1, 1) > m(2, 2) {
        let s = 2.0 * (1.0 + m(1, 1) - m(0, 0) - m(2, 2)).sqrt();
        [(m(0, 2) - m(2, 0)) / s, (m(0, 1) + m(1, 0)) / s, s / 4.0, (m(1, 2) + m(2, 1)) / s]
    } else {
        let s = 2.0 * (1.0 + m(2, 2) - m(0, 0) - m(1, 1)).sqrt();
        [(m(1, 0) - m(0, 1)) / s, (m(0, 2) + m(2, 0)) / s, (m(1, 2) + m(2, 1)) / s, s / 4.0]
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let q = q.map(|v| v / n);
    // One sign for one rotation: w ≥ 0.
    if q[0] < 0.0 { q.map(|v| -v) } else { q }
}

impl BoxShape {
    /// The numbers of the box as `work_volume.set` takes them in the world frame `world`: the
    /// centre, the side lengths, and the rotation of the box axes (w, x, y, z).
    pub fn world_numbers(&self, world: &WorldOf) -> (V3, V3, [f64; 4]) {
        let centre = add(mul(rotate(world.rotation, self.centre), world.scale), world.translation);
        let extents = self.half.map(|h| 2.0 * h * world.scale);
        let axes = self.axes.map(|a| rotate(world.rotation, a));
        (centre, extents, quaternion_of(axes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEWPORT: [f32; 2] = [400.0, 300.0];

    fn unit_box() -> BoxShape {
        BoxShape {
            centre: [1.0, 2.0, 3.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            half: [2.0, 1.0, 0.5],
        }
    }

    fn camera(eye: V3, target: V3) -> ViewCamera {
        ViewCamera { eye, target, up: [0.0, 0.0, 1.0], fov_deg: 50.0 }
    }

    /// Equal within what a pointer position in `f32` pixels keeps.
    fn close(a: V3, b: V3) -> bool {
        norm(sub(a, b)) < 1e-4
    }

    /// The ray through a screen point projects back to that point, and the middle of the
    /// viewport is the ray to the target.
    #[test]
    fn a_ray_and_the_screen_point_agree() {
        let c = camera([1.0e6, -2.0e6 - 10.0, 5.0], [1.0e6, -2.0e6, 0.0]);
        let centre = ray_at(&c, VIEWPORT, [200.0, 150.0]).unwrap_or_else(|| panic!());
        let to_target = unit(sub(c.target, c.eye)).unwrap_or_else(|| panic!());
        assert!(close(centre.dir, to_target));
        for at in [[10.0, 20.0], [390.0, 280.0], [123.0, 45.0]] {
            let ray = ray_at(&c, VIEWPORT, at).unwrap_or_else(|| panic!());
            let s = screen_of(&c, VIEWPORT, ray.at(7.0)).unwrap_or_else(|| panic!());
            assert!(
                (s[0] - f64::from(at[0])).abs() < 1e-6 && (s[1] - f64::from(at[1])).abs() < 1e-6,
                "{s:?}"
            );
        }
    }

    /// UI-074: a face seen edge-on gives no move, whatever the pointer does: the drag does not
    /// start, and a drag started at a stable angle gives no preview where the ray grazes the face,
    /// never a jump. The box is unchanged; the frame (not in the box) is never touched.
    #[test]
    fn a_face_seen_edge_on_moves_nothing() {
        let b = unit_box();
        // The top face (+Z) seen from the side: the eye at the height of the face.
        let side = camera([1.0, -20.0, 3.5], [1.0, 2.0, 3.5]);
        let handle = BoxHandle::Move { axis: 2, positive: true };
        for x in [100.0, 200.0, 300.0] {
            let press = ray_at(&side, VIEWPORT, [x, 150.0]).unwrap_or_else(|| panic!());
            assert!(BoxDrag::start(b, handle, press).is_none(), "an edge-on face starts no drag");
        }
        // Seen from above it moves with the pointer, and a ray that grazes the plane gives no
        // preview.
        let above = camera([1.0, -6.0, 20.0], [1.0, 2.0, 3.5]);
        let press = ray_at(&above, VIEWPORT, [200.0, 150.0]).unwrap_or_else(|| panic!());
        let drag = BoxDrag::start(b, handle, press).unwrap_or_else(|| panic!());
        let moved = drag.preview(&ray_at(&above, VIEWPORT, [260.0, 150.0]).unwrap_or_else(|| panic!()));
        let moved = moved.unwrap_or_else(|| panic!());
        assert!(moved.centre[0] > b.centre[0] + 0.1 && (moved.centre[2] - b.centre[2]).abs() < 1e-9);
        let grazing =
            Ray { origin: [1.0, -20.0, 3.5], dir: unit([0.0, 1.0, 0.01]).unwrap_or_else(|| panic!()) };
        assert_eq!(drag.preview(&grazing), None);
        // The preview comes from the reference alone: the same ray gives the same box.
        let again = ray_at(&above, VIEWPORT, [260.0, 150.0]).unwrap_or_else(|| panic!());
        assert_eq!(drag.preview(&again), Some(moved));
    }

    /// UI-074: a turn that starts at the pivot has no angle and moves nothing; a turn started on
    /// its ring turns the axes about the ring's axis by the pointer's angle and keeps the centre
    /// and the sides; a pointer that crosses the pivot gives no preview, not a flip.
    #[test]
    fn a_drag_that_starts_at_the_pivot_moves_nothing() {
        let b = unit_box();
        let above = camera([1.0, 1.999, 30.0], [1.0, 2.0, 3.0]);
        let handle = BoxHandle::Turn { axis: 2 };
        let at = |p: V3| {
            let s = screen_of(&above, VIEWPORT, p).unwrap_or_else(|| panic!());
            ray_at(&above, VIEWPORT, [s[0] as f32, s[1] as f32]).unwrap_or_else(|| panic!())
        };
        assert!(BoxDrag::start(b, handle, at(b.centre)).is_none(), "a press at the pivot starts nothing");
        let r = b.ring_radius(2);
        let drag = BoxDrag::start(b, handle, at([1.0 + r, 2.0, 3.0])).unwrap_or_else(|| panic!());
        let turned = drag.preview(&at([1.0, 2.0 + r, 3.0])).unwrap_or_else(|| panic!());
        assert!(
            close(turned.axes[0], [0.0, 1.0, 0.0]) && close(turned.axes[1], [-1.0, 0.0, 0.0]),
            "{turned:?}"
        );
        assert!(turned.centre == b.centre && turned.half == b.half);
        assert_eq!(drag.preview(&at(b.centre)), None);
    }

    /// A face square resizes the box along its axis: the opposite face stays where it was, and a
    /// drag past the opposite face leaves a small positive side, never a negative one.
    #[test]
    fn a_face_handle_moves_its_face_and_keeps_the_opposite_one() {
        let b = unit_box();
        let front = camera([1.0, -20.0, 3.0], [1.0, 2.0, 3.0]);
        let at = |p: V3| {
            let s = screen_of(&front, VIEWPORT, p).unwrap_or_else(|| panic!());
            ray_at(&front, VIEWPORT, [s[0] as f32, s[1] as f32]).unwrap_or_else(|| panic!())
        };
        let handle = BoxHandle::Face { axis: 0, positive: true };
        let drag = BoxDrag::start(b, handle, at(b.face_centre(0, true))).unwrap_or_else(|| panic!());
        let grown = drag.preview(&at([5.0, 2.0, 3.0])).unwrap_or_else(|| panic!());
        assert!((grown.half[0] - 3.0).abs() < 1e-4, "{grown:?}");
        assert!(close(grown.face_centre(0, false), b.face_centre(0, false)));
        let past = drag.preview(&at([-9.0, 2.0, 3.0])).unwrap_or_else(|| panic!());
        assert!(past.half[0] > 0.0 && close(past.face_centre(0, false), b.face_centre(0, false)));
        // A face seen end-on along its axis (looking down X) gives no resize.
        let along = camera([20.0, 2.0, 3.0], [1.0, 2.0, 3.0]);
        let s = screen_of(&along, VIEWPORT, b.face_centre(0, true)).unwrap_or_else(|| panic!());
        let ray = ray_at(&along, VIEWPORT, [s[0] as f32, s[1] as f32]).unwrap_or_else(|| panic!());
        assert!(BoxDrag::start(b, handle, ray).is_none());
    }

    /// The handle under the pointer: a face square at its middle, a ring on its circle, a move
    /// elsewhere on a face, and nothing off the box.
    #[test]
    fn the_handle_under_the_pointer() {
        let b = unit_box();
        let above = camera([1.0, 1.999, 30.0], [1.0, 2.0, 3.0]);
        let s = |p: V3| {
            let s = screen_of(&above, VIEWPORT, p).unwrap_or_else(|| panic!());
            [s[0] as f32, s[1] as f32]
        };
        let pick = |p: V3| pick_handle(&b, &above, VIEWPORT, s(p), 6.0);
        assert_eq!(pick(b.face_centre(2, true)), Some(BoxHandle::Face { axis: 2, positive: true }));
        let diagonal = b.ring_radius(2) * std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(pick([1.0 + diagonal, 2.0 + diagonal, 3.0]), Some(BoxHandle::Turn { axis: 2 }));
        assert_eq!(pick([2.6, 2.8, 3.5]), Some(BoxHandle::Move { axis: 2, positive: true }));
        assert_eq!(pick([9.0, 9.0, 3.0]), None);
    }

    /// The rotate tool of the frame: a ring is found where it is drawn and nowhere between the
    /// rings, and a drag on it turns the axes with the pointer about its axis, the axis itself
    /// staying.
    #[test]
    fn a_frame_ring_turns_the_axes_with_the_pointer() {
        let rings = FrameRings::about(&unit_box(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let above = camera([1.0, 1.999, 30.0], [1.0, 2.0, 3.0]);
        let s = |p: V3| {
            let s = screen_of(&above, VIEWPORT, p).unwrap_or_else(|| panic!());
            [s[0] as f32, s[1] as f32]
        };
        let on_z = |a: f64| add(rings.centre, [rings.radius * a.cos(), rings.radius * a.sin(), 0.0]);
        let at = on_z(0.3);
        assert_eq!(rings.pick(&above, VIEWPORT, s(at), 6.0), Some(2));
        let inside = add(rings.centre, [0.4 * rings.radius, 0.4 * rings.radius, 0.0]);
        assert_eq!(rings.pick(&above, VIEWPORT, s(inside), 6.0), None);
        let ray = |p: V3| ray_at(&above, VIEWPORT, s(p)).unwrap_or_else(|| panic!());
        let drag = RingDrag::start(rings, 2, ray(at)).unwrap_or_else(|| panic!());
        let turned = drag.preview(&ray(on_z(0.3 + 0.5))).unwrap_or_else(|| panic!());
        let x = [0.5f64.cos(), 0.5f64.sin(), 0.0];
        assert!(close(turned.axes[0], x) && close(turned.axes[2], [0.0, 0.0, 1.0]), "{turned:?}");
    }

    /// The world numbers of a box through a similarity are those of the engine's convention:
    /// x_w = s R x_i + t for the centre, s for the sides, R for the axes.
    #[test]
    fn the_world_numbers_of_a_box() {
        let b = unit_box();
        // A quarter turn about Z, scale 2, a shift.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let world = WorldOf { scale: 2.0, rotation: [h, 0.0, 0.0, h], translation: [10.0, 0.0, -1.0] };
        let (centre, extents, q) = b.world_numbers(&world);
        assert!(close(centre, [10.0 - 4.0, 2.0, 5.0]), "{centre:?}");
        assert_eq!(extents, [8.0, 4.0, 2.0]);
        assert!(q.iter().zip(world.rotation).all(|(a, b)| (a - b).abs() < 1e-12), "{q:?}");
        // A half turn about X has trace −1: the other branch of the conversion.
        let half = WorldOf { scale: 1.0, rotation: [0.0, 1.0, 0.0, 0.0], translation: [0.0; 3] };
        let (_, _, q) = b.world_numbers(&half);
        assert!((q[1].abs() - 1.0).abs() < 1e-12, "{q:?}");
    }
}
