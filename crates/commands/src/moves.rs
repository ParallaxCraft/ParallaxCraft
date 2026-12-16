//! The camera moves of a view: pure changes of a [`ViewCamera`] (app subplan §6.6; facts UI-006,
//! UI-039, UI-067). The 3D view's mouse and keys (`parallaxcraft-ui`, `navigate`) and the view
//! commands of the CLI and MCP (app subplan §3.5 "Each view action has a command") make the same
//! moves with these functions, and apply the result as the view action `Camera`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::view::ViewCamera;

/// The turntable's turn per pixel of drag (the shared orbit camera's 0.008 rad per point).
pub const TURNTABLE_PER_PX: f64 = 0.008;

/// The turntable's pitch limit: the eye stays within 89° of the horizon.
pub const PITCH_LIMIT_DEG: f64 = 89.0;

/// The turn of the trackball per screen pixel of drag (0.5°: a drag of about 120 px, the radius
/// of the reference trackball, turns the model by about one radian).
pub const TURN_PER_PX: f64 = std::f64::consts::PI / 360.0;

/// The zoom of one wheel notch (UI-006: × 1.1274 per notch).
pub const ZOOM_PER_NOTCH: f64 = 1.1274;

/// A fixed axis view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AxisView {
    /// From −Y, looking along +Y (key 1).
    Front,
    /// From +Y (Ctrl+1).
    Back,
    /// From +X (key 3).
    Right,
    /// From −X (Ctrl+3).
    Left,
    /// From +Z, looking down (key 7).
    Top,
    /// From −Z (Ctrl+7).
    Bottom,
}

/// A point or a direction in the frame of the view.
pub type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: V3) -> Option<V3> {
    let n = dot(a, a).sqrt();
    (n.is_finite() && n > 0.0).then(|| scale(a, 1.0 / n))
}

/// The view axes of a camera: the distance to the target, forward, right and up (unit vectors).
/// `None` for a degenerate camera.
fn axes(c: &ViewCamera) -> Option<(f64, V3, V3, V3)> {
    let offset = sub(c.target, c.eye);
    let distance = dot(offset, offset).sqrt();
    let forward = unit(offset)?;
    let right = unit(cross(forward, c.up))?;
    let up = cross(right, forward);
    Some((distance, forward, right, up))
}

/// Rodrigues' rotation of `v` about the unit `axis` by `angle` radians.
fn rotate(v: V3, axis: V3, angle: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    add(add(scale(v, c), scale(cross(axis, v), s)), scale(axis, dot(axis, v) * (1.0 - c)))
}

/// The frame units of one screen pixel at the target, for a viewport `height_px` high.
pub fn units_per_px(c: &ViewCamera, height_px: f64) -> f64 {
    let distance = dot(sub(c.target, c.eye), sub(c.target, c.eye)).sqrt();
    2.0 * distance * (c.fov_deg.to_radians() / 2.0).tan() / height_px.max(1.0)
}

/// The trackball: the camera at the press, turned for a drag of `(dx, dy)` screen pixels from the
/// press point (y down). The model turns with the pointer about the target; the camera turns the
/// other way.
pub fn orbit(at_press: &ViewCamera, dx: f64, dy: f64) -> ViewCamera {
    let Some((_, forward, right, up)) = axes(at_press) else { return *at_press };
    let drag = sub(scale(right, dx), scale(up, dy));
    let Some(axis) = unit(cross(scale(forward, -1.0), drag)) else { return *at_press };
    let angle = -(dx.hypot(dy)) * TURN_PER_PX;
    let offset = rotate(sub(at_press.eye, at_press.target), axis, angle);
    ViewCamera {
        eye: add(at_press.target, offset),
        up: rotate(up, axis, angle),
        target: at_press.target,
        fov_deg: at_press.fov_deg,
    }
}

/// The turntable: the camera at the press, turned for a drag of `(dx, dy)` screen pixels from
/// the press point (y down) about the target, with `up_axis` fixed: a drag to the right turns
/// the model to the right about that axis, a drag down raises the eye, never past
/// [`PITCH_LIMIT_DEG`]. The result has no roll (the horizon is level).
pub fn turntable(at_press: &ViewCamera, dx: f64, dy: f64, up_axis: V3) -> ViewCamera {
    let Some(u) = unit(up_axis) else { return *at_press };
    let offset = sub(at_press.eye, at_press.target);
    let distance = dot(offset, offset).sqrt();
    let Some(back) = unit(offset) else { return *at_press };
    let limit = PITCH_LIMIT_DEG.to_radians();
    let elevation = dot(back, u).clamp(-1.0, 1.0).asin();
    let pitch = (elevation + dy * TURNTABLE_PER_PX).clamp(-limit, limit);
    // The horizontal direction from the target to the eye; straight above or below the target it
    // is the one the screen's down side points to.
    let flat = |v: V3| sub(v, scale(u, dot(v, u)));
    let Some(horizontal) = unit(flat(back)).filter(|_| elevation.abs() < limit).or_else(|| {
        let side = if elevation >= 0.0 { -1.0 } else { 1.0 };
        unit(flat(scale(at_press.up, side)))
    }) else {
        return *at_press;
    };
    let horizontal = rotate(horizontal, u, -dx * TURNTABLE_PER_PX);
    let back = add(scale(horizontal, pitch.cos()), scale(u, pitch.sin()));
    let forward = scale(back, -1.0);
    let Some(right) = unit(cross(forward, u)) else { return *at_press };
    ViewCamera {
        eye: add(at_press.target, scale(back, distance)),
        up: cross(right, forward),
        target: at_press.target,
        fov_deg: at_press.fov_deg,
    }
}

/// Moves the eye toward the target by the factor `exp(-amount)` of the distance (positive:
/// closer), as the shared orbit camera's zoom.
pub fn dolly(c: &ViewCamera, amount: f64) -> ViewCamera {
    let k = (-amount).exp();
    if !k.is_finite() || k <= 0.0 {
        return *c;
    }
    ViewCamera { eye: add(c.target, scale(sub(c.eye, c.target), k)), ..*c }
}

/// Pans so that the scene follows a drag of `(dx, dy)` screen pixels (y down), in a viewport
/// `height_px` high.
pub fn pan(c: &ViewCamera, dx: f64, dy: f64, height_px: f64) -> ViewCamera {
    let Some((_, _, right, up)) = axes(c) else { return *c };
    let s = units_per_px(c, height_px);
    let shift = add(scale(right, -dx * s), scale(up, dy * s));
    ViewCamera { eye: add(c.eye, shift), target: add(c.target, shift), ..*c }
}

/// Zooms by `notches` wheel notches (positive: closer) toward the point under the pointer, at
/// `(px, py)` screen pixels from the viewport centre (y down) in a viewport `height_px` high.
/// The point of the target plane under the pointer stays under it.
pub fn zoom(c: &ViewCamera, notches: f64, px: f64, py: f64, height_px: f64) -> ViewCamera {
    let Some((_, _, right, up)) = axes(c) else { return *c };
    let s = units_per_px(c, height_px);
    let under = add(c.target, add(scale(right, px * s), scale(up, -py * s)));
    let k = ZOOM_PER_NOTCH.powf(-notches);
    if !k.is_finite() || k <= 0.0 {
        return *c;
    }
    let toward = |p: V3| add(under, scale(sub(p, under), k));
    ViewCamera { eye: toward(c.eye), target: toward(c.target), ..*c }
}

/// The inside view's turn (a cave, a tunnel): the camera at the press, its target turned about
/// the eye, so the view looks around from where it stands. The scene follows the pointer as it
/// does outside: a drag to the right turns the view to the left, a drag down turns it up. The eye
/// does not move.
pub fn look_around(at_press: &ViewCamera, dx: f64, dy: f64, up_axis: V3) -> ViewCamera {
    let swapped = ViewCamera { eye: at_press.target, target: at_press.eye, ..*at_press };
    let turned = turntable(&swapped, -dx, dy, up_axis);
    let Some((_, forward, _, _)) = axes(&turned) else { return *at_press };
    let Some(right) = unit(cross(scale(forward, -1.0), up_axis)) else { return *at_press };
    ViewCamera {
        eye: turned.target,
        target: turned.eye,
        up: cross(right, scale(forward, -1.0)),
        fov_deg: at_press.fov_deg,
    }
}

/// The inside view's wheel: the eye and the target move together along the view, by
/// `ln(ZOOM_PER_NOTCH)` (12 %) of the distance a notch (positive: forward), so the view walks
/// through a cave rather than stopping at its target, and a notch back undoes a notch forward.
pub fn walk(c: &ViewCamera, notches: f64) -> ViewCamera {
    let part = notches * ZOOM_PER_NOTCH.ln();
    if !part.is_finite() {
        return *c;
    }
    let shift = scale(sub(c.target, c.eye), part);
    ViewCamera { eye: add(c.eye, shift), target: add(c.target, shift), ..*c }
}

/// The camera that steps into its target (the inside view on): the eye goes to the target and
/// looks the same way, the new target as far ahead as the old one was.
pub fn step_in(c: &ViewCamera) -> ViewCamera {
    let ahead = sub(c.target, c.eye);
    ViewCamera { eye: c.target, target: add(c.target, ahead), ..*c }
}

/// The camera that steps back out ([`step_in`] undone): the target goes to the eye, the eye as
/// far behind it.
pub fn step_out(c: &ViewCamera) -> ViewCamera {
    let ahead = sub(c.target, c.eye);
    ViewCamera { eye: sub(c.eye, ahead), target: c.eye, ..*c }
}

/// Moves the camera so that `point` becomes the target, with the same view direction and
/// distance (the double click).
pub fn recentre(c: &ViewCamera, point: V3) -> ViewCamera {
    let shift = sub(point, c.target);
    ViewCamera { eye: add(c.eye, shift), target: point, ..*c }
}

/// A direction given along the axes `X, Y, Z` of a frame, in the coordinates the axes are given
/// in (none: they are the coordinate axes).
fn along(v: V3, axes: Option<&[V3; 3]>) -> V3 {
    match axes {
        Some([x, y, z]) => add(add(scale(*x, v[0]), scale(*y, v[1])), scale(*z, v[2])),
        None => v,
    }
}

/// The camera `c`, given in a frame with the axes `axes`, in the coordinates of the view.
pub fn in_frame(c: &ViewCamera, axes: &[V3; 3]) -> ViewCamera {
    let offset = along(sub(c.eye, c.target), Some(axes));
    ViewCamera { eye: add(c.target, offset), up: along(c.up, Some(axes)), ..*c }
}

/// The rotation of the view of `c` in a frame with the axes `axes` (in the coordinates of the
/// view): the quaternion `[w, x, y, z]` (`w` not negative) whose matrix has as columns the view's
/// right, up and backward (towards the viewer) directions in that frame. It is the `view` of the
/// orthomosaic projection `view` (C10, pxc-gx1b); the fixed axis views give the axes of the
/// projections of the same names. `None` for a degenerate camera.
pub fn view_rotation(c: &ViewCamera, axes: &[V3; 3]) -> Option<[f64; 4]> {
    let (_, forward, right, up) = self::axes(c)?;
    let column = |v: V3| [dot(v, axes[0]), dot(v, axes[1]), dot(v, axes[2])];
    let columns = [column(right), column(up), column(scale(forward, -1.0))];
    quaternion_of(&[0, 1, 2].map(|i| [0, 1, 2].map(|j| columns[j][i])))
}

/// A rotation matrix, by rows.
pub type M3 = [[f64; 3]; 3];

/// The product `a · b`.
pub fn product(a: &M3, b: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// The transpose (the inverse of a rotation).
pub fn transposed(m: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| m[j][i]))
}

/// The matrix of the unit quaternion `[w, x, y, z]` (normalised first).
pub fn matrix_of(q: [f64; 4]) -> M3 {
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// The rotation of `angles` in degrees about X, then Y, then Z (each about the fixed axes):
/// `Rz · Ry · Rx`.
pub fn matrix_of_angles(angles: [f64; 3]) -> M3 {
    let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(|a| a.to_radians().sin_cos());
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    product(&rz, &product(&ry, &rx))
}

/// The angles in degrees about X, Y and Z of [`matrix_of_angles`] that give `m`: X and Z in
/// (−180, 180], Y in [−90, 90]; at Y = ±90 (where X and Z turn about one line) X is 0.
pub fn angles_of(m: &M3) -> [f64; 3] {
    let y = (-m[2][0]).clamp(-1.0, 1.0).asin();
    let (x, z) = if y.cos() > 1e-9 {
        (m[2][1].atan2(m[2][2]), m[1][0].atan2(m[0][0]))
    } else {
        (0.0, (-m[0][1]).atan2(m[1][1]))
    };
    [x, y, z].map(f64::to_degrees)
}

/// A turn as a command gives it: `w,x,y,z` (a quaternion, not all zero) or `x,y,z` (degrees
/// about X, then Y, then Z, [`matrix_of_angles`]); the unit quaternion with `w` not negative.
pub fn parse_turn(text: &str) -> Result<[f64; 4], String> {
    let values: Option<Vec<f64>> =
        text.split(',').map(|w| w.trim().parse::<f64>().ok().filter(|v| v.is_finite())).collect();
    let q = match values.as_deref() {
        Some([w, x, y, z]) => [*w, *x, *y, *z],
        Some([x, y, z]) => quaternion_of(&matrix_of_angles([*x, *y, *z])).ok_or("not a rotation")?,
        _ => return Err(format!("a turn is w,x,y,z or three angles x,y,z in degrees, not {text:?}")),
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(n.is_finite() && n > 0.0) {
        return Err(format!("a turn is not all zero: {text:?}"));
    }
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    Ok(q.map(|v| sign * v / n))
}

/// The unit quaternion `[w, x, y, z]` (`w` not negative) of a rotation matrix; `None` when it
/// has a value that is not finite.
pub fn quaternion_of(r: &M3) -> Option<[f64; 4]> {
    let m = |i: usize, j: usize| r[i][j];
    // The largest of 4w², 4x², 4y², 4z² gives the most accurate division.
    let t = m(0, 0) + m(1, 1) + m(2, 2);
    let q = if t > 0.0 {
        let s = 2.0 * (1.0 + t).sqrt();
        [0.25 * s, (m(2, 1) - m(1, 2)) / s, (m(0, 2) - m(2, 0)) / s, (m(1, 0) - m(0, 1)) / s]
    } else if m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2) {
        let s = 2.0 * (1.0 + m(0, 0) - m(1, 1) - m(2, 2)).sqrt();
        [(m(2, 1) - m(1, 2)) / s, 0.25 * s, (m(0, 1) + m(1, 0)) / s, (m(0, 2) + m(2, 0)) / s]
    } else if m(1, 1) > m(2, 2) {
        let s = 2.0 * (1.0 + m(1, 1) - m(0, 0) - m(2, 2)).sqrt();
        [(m(0, 2) - m(2, 0)) / s, (m(0, 1) + m(1, 0)) / s, 0.25 * s, (m(1, 2) + m(2, 1)) / s]
    } else {
        let s = 2.0 * (1.0 + m(2, 2) - m(0, 0) - m(1, 1)).sqrt();
        [(m(1, 0) - m(0, 1)) / s, (m(0, 2) + m(2, 0)) / s, (m(1, 2) + m(2, 1)) / s, 0.25 * s]
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    (n.is_finite() && n > 0.0).then(|| q.map(|v| sign * v / n))
}

/// A fixed axis view about the same target and at the same distance, along the axes of the
/// model frame when there is one (`axes`, in the coordinates of the view).
pub fn axis_view(c: &ViewCamera, view: AxisView, axes: Option<&[V3; 3]>) -> ViewCamera {
    let distance = dot(sub(c.target, c.eye), sub(c.target, c.eye)).sqrt().max(f64::MIN_POSITIVE);
    let (from, up) = match view {
        AxisView::Front => ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Back => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Right => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Left => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Top => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        AxisView::Bottom => ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    };
    ViewCamera { eye: add(c.target, scale(along(from, axes), distance)), up: along(up, axes), ..*c }
}

/// The turn of the model (in model coordinates, [`M3`]) that makes the current view of `c` the
/// axis view `view` of the turned frame (the presets of `model_frame.orient`, pxc-gx1b): after
/// it, [`axis_view`] along the turned axes looks as `c` does now. `axes` are the model axes in
/// the coordinates of the view. None when the camera has no direction.
pub fn preset_turn(c: &ViewCamera, view: AxisView, axes: &[V3; 3]) -> Option<M3> {
    let now = matrix_of(view_rotation(c, axes)?);
    let (back, up) = match view {
        AxisView::Front => ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Back => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Right => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Left => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        AxisView::Top => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        AxisView::Bottom => ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    };
    // The axis view's right, up and back in the model frame, as columns.
    let side = [cross(up, back), up, back];
    let side = [0, 1, 2].map(|i| [0, 1, 2].map(|j| side[j][i]));
    Some(product(&side, &transposed(&now)))
}

/// The camera that shows every point of `points` (the box about them), seen from the current
/// direction. `None` when there is no finite point.
pub fn fit(c: &ViewCamera, points: impl IntoIterator<Item = V3>) -> Option<ViewCamera> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points.into_iter().filter(|p| p.iter().all(|v| v.is_finite())) {
        for i in 0..3 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    if lo[0] > hi[0] {
        return None;
    }
    let centre = scale(add(lo, hi), 0.5);
    let radius = (dot(sub(hi, lo), sub(hi, lo)).sqrt() / 2.0).max(1e-9);
    let distance = 1.1 * radius / (c.fov_deg.to_radians() / 2.0).sin().max(1e-6);
    let back = axes(c).map_or([0.0, -1.0, 0.0], |(_, f, _, _)| scale(f, -1.0));
    let up = axes(c).map_or([0.0, 0.0, 1.0], |(_, _, _, u)| u);
    Some(ViewCamera { eye: add(centre, scale(back, distance)), target: centre, up, fov_deg: c.fov_deg })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: V3, b: V3, tol: f64) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < tol)
    }

    fn front() -> ViewCamera {
        ViewCamera { eye: [0.0, -10.0, 0.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 30.0 }
    }

    /// The trackball keeps the distance, depends only on the press point and the pointer (out and
    /// back gives no turn), and a drag to the right turns the model to the right, so the camera
    /// goes to the left.
    #[test]
    fn the_trackball_turns_by_the_drag_not_its_path() {
        let c = front();
        let turned = orbit(&c, 90.0, 0.0);
        let d = sub(turned.eye, turned.target);
        assert!((dot(d, d).sqrt() - 10.0).abs() < 1e-9, "the distance stays");
        assert!(turned.eye[0] < -1.0, "the camera goes left as the model turns right: {:?}", turned.eye);
        assert_eq!(orbit(&c, 0.0, 0.0), c, "back at the press point: no turn");
        let vertical = orbit(&c, 0.0, -90.0);
        assert!(vertical.eye[2] < -1.0, "a drag up turns the top of the model away: {:?}", vertical.eye);
    }

    /// A pan moves the eye and the target together, so that a point at the target follows the
    /// pointer one to one; a zoom keeps the point under the pointer under it.
    #[test]
    fn pan_follows_the_pointer_and_zoom_keeps_the_point_under_it() {
        let c = front();
        let h = 600.0;
        let s = units_per_px(&c, h);
        let p = pan(&c, 100.0, 0.0, h);
        assert!(near(sub(p.target, c.target), [-100.0 * s, 0.0, 0.0], 1e-9), "{:?}", p.target);
        assert!(near(sub(p.eye, c.eye), sub(p.target, c.target), 1e-12));

        let (px, py) = (120.0, -40.0);
        let under = [px * s, 0.0, -py * s];
        let z = zoom(&c, 2.0, px, py, h);
        let d = sub(z.target, z.eye);
        assert!((dot(d, d).sqrt() - 10.0 / ZOOM_PER_NOTCH.powi(2)).abs() < 1e-9, "closer by the notches");
        let s2 = units_per_px(&z, h);
        let again = add(z.target, [px * s2, 0.0, -py * s2]);
        assert!(near(again, under, 1e-9), "{again:?} {under:?}");
    }

    /// The turntable keeps the target and the distance, leaves the view level about the fixed up
    /// axis whatever the camera's roll at the press, turns the model with the pointer, raises the
    /// eye on a drag down and never past the pitch limit, also from straight above.
    #[test]
    fn the_turntable_keeps_the_up_axis_and_the_pitch_limit() {
        let z = [0.0, 0.0, 1.0];
        let rolled = orbit(&front(), 40.0, 25.0);
        let rolled = ViewCamera {
            up: rotate(rolled.up, unit(sub(rolled.target, rolled.eye)).unwrap(), 0.4),
            ..rolled
        };
        for c in [front(), rolled, axis_view(&front(), AxisView::Top, None)] {
            for (dx, dy) in [(60.0, 0.0), (-30.0, 40.0), (0.0, 1e4), (0.0, -1e4)] {
                let t = turntable(&c, dx, dy, z);
                let d = sub(t.eye, t.target);
                assert_eq!(t.target, c.target);
                assert!((dot(d, d).sqrt() - 10.0).abs() < 1e-9, "the distance stays: {t:?}");
                let (_, forward, right, up) = axes(&t).expect("a valid camera");
                assert!(dot(right, z).abs() < 1e-12, "level: {t:?}");
                assert!(dot(up, z) > 0.0 && near(up, t.up, 1e-12), "upright: {t:?}");
                let elevation = (-dot(forward, z)).asin().to_degrees();
                assert!(elevation.abs() <= PITCH_LIMIT_DEG + 1e-9, "{elevation}");
            }
        }
        let c = front();
        assert!(turntable(&c, 90.0, 0.0, z).eye[0] < -1.0, "a drag right turns the camera left");
        assert!(turntable(&c, 0.0, 90.0, z).eye[2] > 1.0, "a drag down raises the eye");
        assert!(near(turntable(&c, 0.0, 0.0, z).eye, c.eye, 1e-12), "no drag, no turn");
    }

    /// The rotation of a fixed axis view, in the model frame it follows, has the axes of the
    /// orthomosaic projection of its name (`parallaxcraft-raster`'s `Projection::side_axes`:
    /// right, up, towards the viewer), whatever the model frame; the top view is no rotation.
    #[test]
    fn the_view_rotation_of_an_axis_view_is_its_side() {
        let matrix = |[w, x, y, z]: [f64; 4]| {
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)],
                [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)],
                [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
            ]
        };
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let turned = [[0.0, r, r], [0.0, -r, r], [1.0, 0.0, 0.0]];
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let sides = [
            (AxisView::Top, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            (AxisView::Bottom, [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
            (AxisView::Front, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
            (AxisView::Back, [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            (AxisView::Right, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            (AxisView::Left, [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]),
        ];
        for axes in [identity, turned] {
            for (view, columns) in sides {
                let camera = axis_view(&front(), view, Some(&axes));
                let q = view_rotation(&camera, &axes).expect("a valid camera");
                for (k, column) in matrix(q).into_iter().enumerate() {
                    assert!(near(column, columns[k], 1e-12), "{view:?} column {k}: {column:?}");
                }
            }
        }
        let top = view_rotation(&axis_view(&front(), AxisView::Top, Some(&turned)), &turned).unwrap();
        assert!(near([top[1], top[2], top[3]], [0.0; 3], 1e-12) && top[0] > 0.0, "{top:?}");
    }

    /// The angles of a turn come back from its matrix (also at the Y = ±90 lock, as the same
    /// rotation), through its quaternion too, and a command's turn reads either form.
    #[test]
    fn turn_angles_and_quaternions_agree() {
        let close = |a: &M3, b: &M3| (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < 1e-12));
        for angles in [[0.0, 0.0, 0.0], [10.0, -20.0, 30.0], [-170.0, 89.0, 120.0], [35.0, 90.0, -15.0]] {
            let m = matrix_of_angles(angles);
            assert!(close(&matrix_of_angles(angles_of(&m)), &m), "{angles:?}");
            assert!(close(&matrix_of(quaternion_of(&m).unwrap()), &m), "{angles:?}");
            assert!(close(&product(&m, &transposed(&m)), &matrix_of_angles([0.0; 3])));
        }
        let [w, x, y, z] = parse_turn("90, 0, 0").unwrap();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!((w - h).abs() < 1e-12 && (x - h).abs() < 1e-12 && y.abs() < 1e-12 && z.abs() < 1e-12);
        assert_eq!(parse_turn("-2,0,0,0").unwrap(), [1.0, 0.0, 0.0, 0.0]);
        for bad in ["0,0,0,0", "1,2", "a,b,c", "1,2,3,4,5"] {
            assert!(parse_turn(bad).is_err(), "{bad}");
        }
    }

    /// A preset turns the model so that the axis view of the turned frame is the view seen now:
    /// the same eye and the same up, for each of the six, from an oblique camera and a frame
    /// that is not the view's.
    #[test]
    fn a_preset_makes_the_view_seen_the_axis_view() {
        let c = ViewCamera {
            eye: [3.0, -5.0, 4.0],
            target: [0.5, 0.2, -0.3],
            up: [0.1, 0.3, 1.0],
            fov_deg: 40.0,
        };
        let m = matrix_of_angles([20.0, -35.0, 110.0]);
        let (_, forward, _, up) = axes(&c).unwrap();
        for view in [
            AxisView::Front,
            AxisView::Back,
            AxisView::Right,
            AxisView::Left,
            AxisView::Top,
            AxisView::Bottom,
        ] {
            let turned = product(&preset_turn(&c, view, &m).unwrap(), &m);
            let seen = axis_view(&c, view, Some(&turned));
            let (_, f, _, u) = axes(&seen).unwrap();
            let gap = |a: V3, b: V3| (0..3).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max);
            assert!(gap(f, forward) < 1e-12 && gap(u, up) < 1e-12, "{view:?}: {f:?} {u:?}");
        }
    }

    /// The fixed views look along the axes from the same distance; the fit frames the points.
    #[test]
    fn axis_views_and_fit() {
        let c = front();
        assert!(near(axis_view(&c, AxisView::Top, None).eye, [0.0, 0.0, 10.0], 1e-12));
        assert!(near(axis_view(&c, AxisView::Right, None).eye, [10.0, 0.0, 0.0], 1e-12));
        // With a model frame whose Z is the view's +X, the top view looks down that axis, and
        // up on the screen is the model's Y.
        let axes = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        let top = axis_view(&c, AxisView::Top, Some(&axes));
        assert!(near(top.eye, [10.0, 0.0, 0.0], 1e-12) && near(top.up, [0.0, 0.0, 1.0], 1e-12), "{top:?}");
        assert!(near(in_frame(&c, &axes).eye, [0.0, 0.0, -10.0], 1e-12), "the front camera, turned");
        let fitted = fit(&c, [[100.0, 0.0, 0.0], [102.0, 2.0, 2.0]]).expect("points");
        assert!(near(fitted.target, [101.0, 1.0, 1.0], 1e-12));
        let half = (3.0f64).sqrt();
        let d = sub(fitted.target, fitted.eye);
        assert!(dot(d, d).sqrt() * (15f64).to_radians().sin() >= half, "the box fits in the view");
        assert!(fit(&c, std::iter::empty()).is_none());
    }
}
