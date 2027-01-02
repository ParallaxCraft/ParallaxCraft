//! Tiny synthetic scenes for the tier-0 cases and the stage tests: a floor of unit cells (holes
//! by leaving cells out), roofs, exact cameras, a pattern with no symmetry, and photos rendered
//! here by casting each photo pixel's ray into the scene. Everything is built in the model
//! frame and moved into an internal frame by a rotation `Q` that is not trivial.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_camera::{Camera as LensCamera, CameraModel};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::CameraModelKind;
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_visibility::SurfaceIndex;

use crate::grid::{PlanFrame, Volume};
use crate::surface::{Camera, Mask};

/// A rotation that is not trivial: 37° about (1, 2, 3).
pub fn rotation_q() -> Matrix3<f64> {
    Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(Vector3::new(1.0, 2.0, 3.0)),
        37f64.to_radians(),
    )
    .into_inner()
}

/// The pattern of the floor at a model position: smooth, with no symmetry, in sRGB [0, 1].
pub fn pattern(x: f64, y: f64) -> [f64; 3] {
    [
        0.5 + 0.45 * (0.9 * x + 0.3 * y).sin(),
        0.5 + 0.45 * (0.4 * x - 0.8 * y + 1.0).sin(),
        0.5 + 0.45 * (0.7 * x + 1.1 * y + 2.0).cos(),
    ]
}

/// The colour of a roof face.
pub const ROOF: [u8; 3] = [250, 20, 20];

/// What a face shows in the photos.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Material {
    Floor,
    Roof,
}

/// A scene in model coordinates.
#[derive(Clone, Debug, Default)]
pub struct Kit {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub materials: Vec<Material>,
    /// Cameras: centre and target in model coordinates, focal length in pixels, and a mask
    /// (true = masked) by model position of the scene point it sees, applied when rendering
    /// the mask of the image.
    pub cameras: Vec<KitCamera>,
}

#[derive(Clone, Debug)]
pub struct KitCamera {
    pub centre: [f64; 3],
    pub target: [f64; 3],
    pub f: f64,
    pub size: (u32, u32),
    /// A model rectangle (x0, y0, x1, y1) of the plane z = 0: a photo pixel whose ray meets
    /// that plane inside it is masked (also where the floor has a hole).
    pub mask: Option<[f64; 4]>,
    /// The camera model: the frame model (the default) or the fisheye model with no distortion
    /// (equidistant: the image radius is `f · θ`).
    pub model: CameraModelKind,
}

impl Kit {
    /// A floor of unit cells over `[x0, x1) × [y0, y1)` at height `z`, normal up, without the
    /// cells for which `hole(cx, cy)` is true (the cell's lower corner).
    pub fn floor(&mut self, x0: i32, x1: i32, y0: i32, y1: i32, z: f64, hole: impl Fn(i32, i32) -> bool) {
        for cy in y0..y1 {
            for cx in x0..x1 {
                if hole(cx, cy) {
                    continue;
                }
                let (x, y) = (cx as f64, cy as f64);
                self.quad(
                    [x, y, z],
                    [x + 1.0, y, z],
                    [x + 1.0, y + 1.0, z],
                    [x, y + 1.0, z],
                    Material::Floor,
                );
            }
        }
    }

    /// A quad of two faces with the winding a, b, c, d (its normal by the right-hand rule).
    pub fn quad(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], m: Material) {
        // Shared vertices within the scene: look the corners up so that adjacent cells share
        // them (the self-hit rule of the visibility operation uses shared vertices).
        let ids = [a, b, c, d].map(|p| self.vertex(p));
        self.triangles.push([ids[0], ids[1], ids[2]]);
        self.triangles.push([ids[0], ids[2], ids[3]]);
        self.materials.push(m);
        self.materials.push(m);
    }

    /// A dome (the upper half of a sphere) of radius `r` on the floor at `centre` (its z the
    /// floor height), `n` rings of latitude and `4 n` sectors, faces outwards, the floor's
    /// material. `lift` moves each vertex along its radius by the given length (a surface error).
    pub fn dome(&mut self, centre: [f64; 3], r: f64, n: u32, lift: impl Fn([f64; 3]) -> f64) {
        let at = |ring: u32, sector: u32| -> [f64; 3] {
            let lat = std::f64::consts::FRAC_PI_2 * f64::from(ring) / f64::from(n);
            let lon = std::f64::consts::TAU * f64::from(sector % (4 * n)) / f64::from(4 * n);
            let d = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
            let base = [centre[0] + r * d[0], centre[1] + r * d[1], centre[2] + r * d[2]];
            // The rim stays on the floor: no lift at ring 0.
            let l = if ring == 0 { 0.0 } else { lift(base) };
            [base[0] + l * d[0], base[1] + l * d[1], base[2] + l * d[2]]
        };
        let top = [centre[0], centre[1], centre[2] + r + lift([centre[0], centre[1], centre[2] + r])];
        for ring in 0..n {
            for sector in 0..4 * n {
                let (a, b) = (at(ring, sector), at(ring, sector + 1));
                if ring + 1 == n {
                    let ids = [a, b, top].map(|p| self.vertex(p));
                    self.triangles.push(ids);
                    self.materials.push(Material::Floor);
                } else {
                    self.quad(a, b, at(ring + 1, sector + 1), at(ring + 1, sector), Material::Floor);
                }
            }
        }
    }

    fn vertex(&mut self, p: [f64; 3]) -> u32 {
        if let Some(i) = self.positions.iter().position(|q| *q == p) {
            return i as u32;
        }
        self.positions.push(p);
        (self.positions.len() - 1) as u32
    }

    /// A camera looking from `centre` at `target`.
    pub fn camera(&mut self, centre: [f64; 3], target: [f64; 3]) -> &mut KitCamera {
        self.cameras.push(KitCamera {
            centre,
            target,
            f: 80.0,
            size: (96, 72),
            mask: None,
            model: CameraModelKind::Frame,
        });
        self.cameras.last_mut().unwrap()
    }

    /// The positions in the internal frame `X = Q · X_model`.
    pub fn internal_positions(&self, q: &Matrix3<f64>) -> Vec<[f64; 3]> {
        self.positions
            .iter()
            .map(|p| {
                let x = q * Vector3::from(*p);
                [x.x, x.y, x.z]
            })
            .collect()
    }

    /// The pose of a camera in the internal frame.
    pub fn pose(&self, c: &KitCamera, q: &Matrix3<f64>) -> Pose {
        let centre = Vector3::from(c.centre);
        let z = (Vector3::from(c.target) - centre).normalize();
        let helper = if z.y.abs() < 0.9 { Vector3::new(0.0, -1.0, 0.0) } else { Vector3::new(1.0, 0.0, 0.0) };
        // Image x roughly along model +x, image y down roughly along model −y.
        let x = helper.cross(&z).normalize();
        let y = z.cross(&x);
        let r_model = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
        let r = r_model * q.transpose();
        let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        Pose::from_centre(rotation, &(q * centre))
    }

    /// The camera model of a kit camera.
    pub fn model(c: &KitCamera) -> LensCamera {
        LensCamera::new(c.model, c.size.0, c.size.1, FrameTerms::pinhole(c.f)).unwrap()
    }

    /// The work volume: the model box `lo..hi` in the internal frame.
    pub fn volume(q: &Matrix3<f64>, lo: [f64; 3], hi: [f64; 3]) -> Volume {
        let c = q * Vector3::new((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0);
        let axes = [0, 1, 2].map(|k| {
            let a = q.column(k);
            [a[0], a[1], a[2]]
        });
        Volume::new([c.x, c.y, c.z], axes, [0, 1, 2].map(|k| (hi[k] - lo[k]) / 2.0)).unwrap()
    }

    /// Renders the photo (RGB, 8 bit) and the mask of each camera, and makes the cameras.
    pub fn render(&self, q: &Matrix3<f64>) -> (SurfaceIndex, Vec<Camera>, Vec<Vec<u8>>) {
        let index = SurfaceIndex::new(&self.internal_positions(q), &self.triangles).unwrap();
        let mut cameras = Vec::new();
        let mut photos = Vec::new();
        for (k, c) in self.cameras.iter().enumerate() {
            let pose = self.pose(c, q);
            let model = Self::model(c);
            let (w, h) = c.size;
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            let mut masked = vec![false; (w * h) as usize];
            for v in 0..h {
                for u in 0..w {
                    // A fisheye pixel outside the valid region (a corner past its field) stays black.
                    let Ok(ray) = model.back_project(&Vector2::new(u as f64, v as f64)) else { continue };
                    let dir = pose.direction_to_scene(&ray.direction).into_inner();
                    let origin = pose.centre();
                    let i = (v * w + u) as usize;
                    if let Some(m) = c.mask {
                        let (om, dm) = (q.transpose() * origin, q.transpose() * dir);
                        let s = -om.z / dm.z;
                        let p = om + dm * s;
                        masked[i] = s > 0.0 && p.x >= m[0] && p.x <= m[2] && p.y >= m[1] && p.y <= m[3];
                    }
                    let Some(hit) = index.first_hit(&origin, &dir, 0.0, f64::INFINITY) else { continue };
                    let p = q.transpose() * (origin + dir * hit.t);
                    let col = match self.materials[hit.face as usize] {
                        Material::Floor => pattern(p.x, p.y).map(|v| (v * 255.0).round() as u8),
                        Material::Roof => ROOF,
                    };
                    rgb[3 * i..3 * i + 3].copy_from_slice(&col);
                }
            }
            let mask = c.mask.map(|_| Mask { width: w, height: h, masked });
            cameras.push(Camera::new(k as u64 + 1, pose, model, mask));
            photos.push(rgb);
        }
        (index, cameras, photos)
    }

    /// The plan frame of `q`.
    pub fn frame(q: &Matrix3<f64>) -> PlanFrame {
        PlanFrame::new(*q).unwrap()
    }
}
