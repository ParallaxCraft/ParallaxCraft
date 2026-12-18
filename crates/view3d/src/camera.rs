//! The render camera: the view state's camera (in `f64`) as an eye-relative transform.
//!
//! Positions stay `f64` until [`RenderCamera::offset`] subtracts the eye; only that offset goes to
//! `f32`. A point 1,000 km from the frame origin and 1 mm from its neighbour stays 1 mm apart,
//! which an `f32` of the global coordinate would round away.

use parallaxcraft_commands::view::ViewCamera;

/// The near and far planes of a view with no window, as parts of the distance from the eye to
/// the target (the GUI's view keeps the same).
pub const NEAR_PART: f64 = 1.0e-3;
pub const FAR_PART: f64 = 1.0e3;

/// A column-major 4×4 matrix (the layout WGSL reads).
pub type Mat4 = [[f32; 4]; 4];

/// The camera of one frame of drawing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderCamera {
    pub eye: [f64; 3],
    /// The view-projection of eye-relative positions.
    pub view_proj: Mat4,
    /// The direction toward the light of the shaded faces, a unit vector in the frame: fixed to
    /// the camera, from behind the eye and a little above it, so a face toward the viewer is lit
    /// and its slopes shade.
    pub light: [f64; 3],
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = dot(a, a).sqrt();
    (n.is_finite() && n > 0.0).then(|| [a[0] / n, a[1] / n, a[2] / n])
}

/// How far above the view direction the light of the shaded faces comes, as a part of it.
const LIGHT_RISE: f64 = 0.35;

impl RenderCamera {
    /// The render camera of a view camera, for a viewport of `aspect` (width ÷ height), with
    /// the near and far planes in frame units. `None` for a degenerate camera (eye on the
    /// target, up along the view direction, non-finite values).
    pub fn new(camera: &ViewCamera, aspect: f64, near: f64, far: f64) -> Option<Self> {
        let forward = unit(sub(camera.target, camera.eye))?;
        let right = unit(cross(forward, camera.up))?;
        let up = cross(right, forward);
        let f = 1.0 / (camera.fov_deg.to_radians() / 2.0).tan();
        if !(f.is_finite() && aspect > 0.0 && near > 0.0 && far > near) {
            return None;
        }
        // View (rotation only: the eye is the origin of the offsets) then a right-handed
        // perspective with depth in [0, 1].
        let view = [
            [right[0], up[0], -forward[0], 0.0],
            [right[1], up[1], -forward[1], 0.0],
            [right[2], up[2], -forward[2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let proj = [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, near * far / (near - far), 0.0],
        ];
        let mut view_proj = [[0.0f32; 4]; 4];
        for (c, column) in view_proj.iter_mut().enumerate() {
            for (r, cell) in column.iter_mut().enumerate() {
                *cell = (0..4).map(|k| proj[k][r] * view[c][k]).sum::<f64>() as f32;
            }
        }
        let toward = |i: usize| -forward[i] + LIGHT_RISE * up[i];
        let light = unit([toward(0), toward(1), toward(2)])?;
        Some(Self { eye: camera.eye, view_proj, light })
    }

    /// The eye-relative position of a frame position: the subtraction is `f64`, only the
    /// result is `f32`.
    pub fn offset(&self, p: [f64; 3]) -> [f32; 3] {
        let d = sub(p, self.eye);
        [d[0] as f32, d[1] as f32, d[2] as f32]
    }

    /// The view-projection of offsets from `anchor` (a frame position): the eye-relative one,
    /// moved by `anchor - eye`, which is taken in `f64`.
    pub fn view_proj_from(&self, anchor: [f64; 3]) -> Mat4 {
        let t = sub(anchor, self.eye);
        let m = &self.view_proj;
        let mut out = *m;
        for (r, cell) in out[3].iter_mut().enumerate() {
            let moved = (0..3).map(|c| f64::from(m[c][r]) * t[c]).sum::<f64>() + f64::from(m[3][r]);
            *cell = moved as f32;
        }
        out
    }

    /// The clip-space position of a frame position (for tests and picking).
    pub fn clip(&self, p: [f64; 3]) -> [f32; 4] {
        let o = self.offset(p);
        let v = [o[0], o[1], o[2], 1.0];
        let m = &self.view_proj;
        [0, 1, 2, 3].map(|r| (0..4).map(|c| m[c][r] * v[c]).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two points 1 mm apart, 1,000 km from the frame origin, stay 1 mm apart on screen input:
    /// an `f32` of the global coordinate (spacing 0.0625 at 1e6) would merge them.
    #[test]
    fn far_coordinates_keep_their_precision_through_the_offset() {
        let base = [1.0e6, -2.0e6, 350.0];
        let camera = ViewCamera {
            eye: [base[0], base[1] - 5.0, base[2] + 2.0],
            target: base,
            up: [0.0, 0.0, 1.0],
            fov_deg: 50.0,
        };
        let rc = RenderCamera::new(&camera, 1.5, 0.01, 100.0).expect("a valid camera");
        let a = rc.offset(base);
        let b = rc.offset([base[0] + 0.001, base[1], base[2]]);
        assert!(((b[0] - a[0]) - 0.001).abs() < 1e-6, "{a:?} {b:?}");
        assert_eq!((base[0] as f32 + 0.001) - base[0] as f32, 0.0, "f32 of the global value loses it");
        // The target projects to the centre of the viewport.
        let c = rc.clip(base);
        assert!((c[0] / c[3]).abs() < 1e-5 && (c[1] / c[3]).abs() < 1e-5, "{c:?}");
        // Offsets from an anchor near the geometry (the uploaded vertex bytes) with the moved
        // view-projection land where the eye-relative ones do, the 1 mm kept.
        let anchor = [base[0] + 0.3, base[1] - 0.2, base[2] + 0.1];
        let m = rc.view_proj_from(anchor);
        let clip_from = |p: [f64; 3]| -> [f32; 4] {
            let o = [(p[0] - anchor[0]) as f32, (p[1] - anchor[1]) as f32, (p[2] - anchor[2]) as f32, 1.0];
            [0, 1, 2, 3].map(|r| (0..4).map(|c| m[c][r] * o[c]).sum())
        };
        for p in [base, [base[0] + 0.001, base[1], base[2]]] {
            let (a, b) = (rc.clip(p), clip_from(p));
            let (sa, sb) = ([a[0] / a[3], a[1] / a[3]], [b[0] / b[3], b[1] / b[3]]);
            assert!((sa[0] - sb[0]).abs() < 1e-5 && (sa[1] - sb[1]).abs() < 1e-5, "{sa:?} {sb:?}");
        }
        let (a, b) = (clip_from(base), clip_from([base[0] + 0.001, base[1], base[2]]));
        assert!((b[0] / b[3] - a[0] / a[3]).abs() > 1e-5, "1 mm apart on screen");
    }

    #[test]
    fn a_degenerate_camera_gives_no_render_camera() {
        let on_target = ViewCamera { eye: [1.0; 3], target: [1.0; 3], ..ViewCamera::default() };
        assert!(RenderCamera::new(&on_target, 1.0, 0.1, 10.0).is_none());
        let up_along_view =
            ViewCamera { eye: [0.0, 0.0, 5.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 50.0 };
        assert!(RenderCamera::new(&up_along_view, 1.0, 0.1, 10.0).is_none());
    }
}
