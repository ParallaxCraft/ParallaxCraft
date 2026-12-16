//! Tiny synthetic scenes for the tests of the depth stage (feature `testkit`): textured
//! rectangles seen by pinhole cameras, with the true depth of each pixel. It stands in until
//! `parallaxcraft-synth` v0 gives the shared scenes (plane, step with occlusion, thin wall,
//! camera inside the box); its scenes are not truth fixtures.

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{
    DepthEstimate, DepthView, EstimateLevel, MapOutcome, PhysicalCamera, PhysicalImage, VolumeBox,
    encode_normal, level_size,
};
use parallaxcraft_image::{DecodedImage, Samples};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{ContentHash, ContentRef, ImageId, LocalId, Pose};

use crate::params::DepthParams;
use crate::plan::{DepthPlan, Scene, SceneCamera, ScenePoint, ViewPlan};
use crate::sweep::header;
use crate::view::{GreyView, ViewError, image_views, resample, undistort};

/// A textured rectangle: `origin + s·u + t·v` for s, t in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad {
    pub origin: Vector3<f64>,
    pub u: Vector3<f64>,
    pub v: Vector3<f64>,
    /// The texture seed.
    pub seed: u32,
    /// The texture cell size in scene units.
    pub cell: f64,
}

impl Quad {
    /// The intersection distance of a ray with the rectangle, with its texture coordinates.
    fn hit(&self, o: &Vector3<f64>, d: &Vector3<f64>) -> Option<(f64, f64, f64)> {
        let n = self.u.cross(&self.v);
        let denom = n.dot(d);
        if denom.abs() < 1e-12 {
            return None;
        }
        let t = n.dot(&(self.origin - o)) / denom;
        if t <= 1e-9 {
            return None;
        }
        let p = o + d * t - self.origin;
        let (uu, vv, uv) = (self.u.dot(&self.u), self.v.dot(&self.v), self.u.dot(&self.v));
        let (pu, pv) = (p.dot(&self.u), p.dot(&self.v));
        let det = uu * vv - uv * uv;
        let s = (pu * vv - pv * uv) / det;
        let r = (pv * uu - pu * uv) / det;
        ((0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&r)).then_some((
            t,
            s * self.u.norm(),
            r * self.v.norm(),
        ))
    }

    fn texture(&self, a: f64, b: f64) -> f64 {
        let value = |i: i64, j: i64, seed: u32| -> f64 {
            let mut h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ u64::from(seed).wrapping_mul(0x1656_67B1_9E37_79F9);
            h ^= h >> 29;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 32;
            (h % 10_000) as f64 / 10_000.0
        };
        let noise = |x: f64, y: f64, seed: u32| -> f64 {
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let (i, j) = (x0 as i64, y0 as i64);
            let top = value(i, j, seed) * (1.0 - fx) + value(i + 1, j, seed) * fx;
            let bottom = value(i, j + 1, seed) * (1.0 - fx) + value(i + 1, j + 1, seed) * fx;
            top * (1.0 - fy) + bottom * fy
        };
        let (x, y) = (a / self.cell, b / self.cell);
        0.65 * noise(x, y, self.seed) + 0.35 * noise(2.0 * x + 0.5, 2.0 * y + 0.5, self.seed ^ 0x55)
    }
}

/// A pinhole test camera with no distortion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TestCamera {
    pub pose: Pose,
    pub f: f64,
    pub width: u32,
    pub height: u32,
    /// A fisheye lens (Kannala and Brandt, the terms at the photo size) in place of the pinhole.
    pub fisheye: Option<FrameTerms>,
}

impl TestCamera {
    /// A camera at `centre` looking at `target` (y of the image down, roughly along −`up`).
    pub fn look_at(
        centre: Vector3<f64>,
        target: Vector3<f64>,
        up: Vector3<f64>,
        f: f64,
        width: u32,
        height: u32,
    ) -> Self {
        let z = (target - centre).normalize();
        // y (down) is −up made normal to z; x = y × z, so the frame is right-handed.
        let y = (-up + z * up.dot(&z)).normalize();
        let x = y.cross(&z);
        // The rows of R (scene to camera) are the camera axes in the scene frame.
        let r = Rotation3::from_matrix_unchecked(Matrix3::from_rows(&[
            x.transpose(),
            y.transpose(),
            z.transpose(),
        ]));
        let q = UnitQuaternion::from_rotation_matrix(&r);
        Self { pose: Pose::from_centre(q, &centre), f, width, height, fisheye: None }
    }

    /// The same camera with an equidistant fisheye lens of focal length `f` (r = f·θ).
    pub fn with_fisheye(self, f: f64) -> Self {
        Self { f, fisheye: Some(FrameTerms::pinhole(f)), ..self }
    }

    /// The physical camera of the test camera.
    pub fn physical(&self) -> PhysicalCamera {
        match self.fisheye {
            Some(terms) => PhysicalCamera {
                model: CameraModelKind::Fisheye,
                terms,
                width: self.width,
                height: self.height,
            },
            None => PhysicalCamera {
                model: CameraModelKind::Frame,
                terms: FrameTerms::pinhole(self.f),
                width: self.width,
                height: self.height,
            },
        }
    }

    /// The views of the camera at the full size (its one view, or its virtual views).
    pub fn views(&self) -> Vec<DepthView> {
        image_views(&self.physical(), self.pose, 0).map(|v| v.views).unwrap_or_default()
    }

    /// The ray of a pixel in the camera frame: z = 1 for the pinhole; for the fisheye the unit
    /// ray of the equidistant lens (θ = r/f about the image centre, the model with no further
    /// term), none past its valid region (θ above the region's radius).
    fn ray_with(&self, valid_theta: Option<f64>, u: f64, v: f64) -> Option<Vector3<f64>> {
        let cx = f64::from(self.width) / 2.0 - 0.5;
        let cy = f64::from(self.height) / 2.0 - 0.5;
        let (x, y) = ((u - cx) / self.f, (v - cy) / self.f);
        match valid_theta {
            Some(max) => {
                let theta = x.hypot(y);
                if theta > max {
                    return None;
                }
                let k = if theta > 0.0 { theta.sin() / theta } else { 1.0 };
                Some(Vector3::new(x * k, y * k, theta.cos()))
            }
            None => Some(Vector3::new(x, y, 1.0)),
        }
    }

    /// The radius (θ) of the fisheye's valid region.
    fn lens(&self) -> Option<f64> {
        let terms = self.fisheye?;
        parallaxcraft_camera::Camera::new(CameraModelKind::Fisheye, self.width, self.height, terms)
            .ok()
            .map(|c| c.valid_radius())
    }
}

/// A rendered image (one grey band) and the true z of each pixel centre (0: no surface; the
/// camera z, so for a fisheye it can be negative).
#[derive(Clone, Debug, PartialEq)]
pub struct Rendered {
    pub image: DecodedImage,
    pub depth: Vec<f64>,
}

/// Renders the rectangles into a camera: 3 × 3 samples per pixel; the grey of a ray with no
/// surface is `background`.
pub fn render(quads: &[Quad], cam: &TestCamera, background: u8) -> Rendered {
    let (w, h) = (cam.width as usize, cam.height as usize);
    let centre = cam.pose.centre();
    let mut pixels = vec![0u8; w * h];
    let mut depth = vec![0.0; w * h];
    let lens = cam.lens();
    let nearest = |u: f64, v: f64| -> Option<(f64, f64, f64, usize)> {
        let d_cam = cam.ray_with(lens, u, v)?;
        let d = cam.pose.rotation.inverse() * d_cam;
        quads
            .iter()
            .enumerate()
            .filter_map(|(k, q)| q.hit(&centre, &d).map(|(t, a, b)| (t, a, b, k)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(t, a, b, k)| (t * d_cam.z, a, b, k))
    };
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0;
            for sy in 0..3 {
                for sx in 0..3 {
                    let (u, v) =
                        (x as f64 + (f64::from(sx) - 1.0) / 3.0, y as f64 + (f64::from(sy) - 1.0) / 3.0);
                    sum += match nearest(u, v) {
                        Some((_, a, b, k)) => 40.0 + 175.0 * quads[k].texture(a, b),
                        None => f64::from(background),
                    };
                }
            }
            pixels[y * w + x] = (sum / 9.0).round().clamp(0.0, 255.0) as u8;
            if let Some((z, ..)) = nearest(x as f64, y as f64) {
                depth[y * w + x] = z;
            }
        }
    }
    let image = DecodedImage { width: cam.width, height: cam.height, bands: 1, samples: Samples::U8(pixels) };
    Rendered { image, depth }
}

/// A physical image identity for test image `n` (camera `n` of a test scene).
pub fn image_id(n: usize) -> PhysicalImage {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&(n as u64).to_le_bytes());
    PhysicalImage { image: ImageId(n as u64), hash: ContentHash::from_bytes(bytes) }
}

/// The camera index of a test image.
pub fn index_of(image: &PhysicalImage) -> usize {
    image.image.0 as usize
}

/// A test scene: rectangles, cameras (camera i is image i), and an axis-aligned work volume.
#[derive(Clone, Debug, PartialEq)]
pub struct TestScene {
    pub quads: Vec<Quad>,
    pub cameras: Vec<TestCamera>,
    pub volume: VolumeBox,
    pub background: u8,
}

impl TestScene {
    /// The nearest surface on the ray of view pixel `(u, v)`: its z and its normal in the view
    /// frame, facing the camera.
    pub fn surface(&self, view: &DepthView, u: f64, v: f64) -> Option<(f64, Vector3<f64>)> {
        let d = view.pose.rotation.inverse() * view.ray(u, v);
        let o = view.centre();
        self.quads
            .iter()
            .filter_map(|q| q.hit(&o, &d).map(|(t, ..)| (t, q)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(t, q)| {
                // Both in the view frame: the normal faces the camera.
                let n = view.pose.rotation * q.u.cross(&q.v).normalize();
                let n = if n.dot(&view.ray(u, v)) > 0.0 { -n } else { n };
                (t, n)
            })
    }

    /// The scene the stage reads: the cameras and, as sparse points, the surface points of a
    /// grid of every `step`-th pixel of each camera, with the cameras that see each one.
    pub fn scene(&self, step: u32) -> Scene {
        let cameras: Vec<SceneCamera> = self
            .cameras
            .iter()
            .enumerate()
            .map(|(i, c)| SceneCamera { image: image_id(i), camera: c.physical(), pose: c.pose })
            .collect();
        // Every view of every camera, with its camera.
        let views: Vec<(u32, DepthView)> = self
            .cameras
            .iter()
            .enumerate()
            .flat_map(|(i, c)| c.views().into_iter().map(move |v| (i as u32, v)))
            .collect();
        let mut points = Vec::new();
        for (_, view) in &views {
            for y in (0..view.height).step_by(step as usize) {
                for x in (0..view.width).step_by(step as usize) {
                    let Some((z, _)) = self.surface(view, f64::from(x), f64::from(y)) else { continue };
                    let p = view.pose.camera_to_scene(&view.point(f64::from(x), f64::from(y), z));
                    let mut seen: Vec<u32> = views
                        .iter()
                        .filter(|(_, w)| {
                            let q = w.pose.scene_to_camera(&p);
                            w.project(&q).filter(|(u, v)| w.in_raster(*u, *v)).is_some_and(|(u, v)| {
                                self.surface(w, u, v).is_some_and(|(zs, _)| (zs - q.z).abs() <= 1e-3 * q.z)
                            })
                        })
                        .map(|(j, _)| *j)
                        .collect();
                    seen.dedup();
                    if seen.len() >= 2 {
                        points.push(ScenePoint { xyz: [p.x, p.y, p.z], cameras: seen });
                    }
                }
            }
        }
        let frame = ContentRef { payload: ContentHash::from_bytes([7; 32]), local: LocalId(0) };
        Scene { frame, volume: self.volume, cameras, points }
    }

    /// The rendered photo of camera `i`.
    pub fn photo(&self, i: usize) -> DecodedImage {
        render(&self.quads, &self.cameras[i], self.background).image
    }

    /// The grey view of camera `i` at the plan's size.
    pub fn grey(&self, i: usize, level: u32) -> Result<GreyView, ViewError> {
        let c = &self.cameras[i];
        undistort(&self.photo(i), None, &c.physical(), c.pose, level)
    }

    /// The grey view of camera `i` resampled into one of its depth views.
    pub fn grey_in(&self, i: usize, view: &DepthView, level: u32) -> Result<GreyView, ViewError> {
        resample(&self.photo(i), None, &self.cameras[i].physical(), view, level)
    }

    /// A pass A map with the true depth and normal of every pixel that sees a surface, all
    /// planned neighbours inliers: the input of filter tests that do not run the sweep.
    pub fn truth_estimate(
        &self,
        plan: &DepthPlan,
        image: usize,
        params: &DepthParams,
    ) -> Option<DepthEstimate> {
        self.truth_estimate_of(plan, plan.view_of(image_id(image).image)?, params)
    }

    /// [`TestScene::truth_estimate`] of one view plan (a virtual view too).
    pub fn truth_estimate_of(
        &self,
        plan: &DepthPlan,
        vp: &ViewPlan,
        params: &DepthParams,
    ) -> Option<DepthEstimate> {
        let view = vp.view;
        let n = view.pixels();
        let mut depth = vec![0.0f32; n];
        let mut normal = vec![[0i16; 2]; n];
        let mut valid = vec![false; n];
        let all = if vp.neighbours.len() >= 16 { u16::MAX } else { (1u16 << vp.neighbours.len()) - 1 };
        // A virtual view sees only where its ray reaches the photo's raster.
        let lens = (!crate::view::is_photo_view(&view))
            .then(|| crate::view::level_model_camera(&vp.camera, plan.size_level).ok())
            .flatten();
        let in_photo = |u: f64, v: f64| {
            lens.as_ref().is_none_or(|c| {
                matches!(
                    parallaxcraft_camera::CameraModel::project(c, &crate::view::physical_ray(&view, u, v)),
                    parallaxcraft_camera::Projection::InRaster(_)
                )
            })
        };
        for i in 0..n {
            let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
            if !in_photo(u, v) {
                continue;
            }
            if let Some((z, nrm)) = self.surface(&view, u, v)
                && self.volume_contains(&view.pose.camera_to_scene(&view.point(u, v, z)))
            {
                depth[i] = z as f32;
                normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
                valid[i] = true;
            }
        }
        let count = valid.iter().filter(|v| **v).count() as u64;
        let outcome =
            if count > 0 { MapOutcome::Depth } else { MapOutcome::Empty { reason: "no_support".into() } };
        let header = header(plan, vp, view, Vec::new(), params, outcome, count, &depth, &valid, None);
        let inliers = valid.iter().map(|v| if *v { all } else { 0 }).collect();
        Some(DepthEstimate {
            header,
            view_mask: vec![true; n],
            depth,
            normal,
            inliers,
            valid,
            coarse: Vec::new(),
        })
    }

    /// The true coarse levels of a pass A map (1/2, 1/4, ... down to level `levels`), every
    /// planned neighbour an inlier, as [`DepthEstimate::coarse`] holds them.
    pub fn truth_coarse(&self, estimate: &mut DepthEstimate, levels: u32) {
        let view = estimate.header.view;
        let all = estimate.inliers.iter().copied().max().unwrap_or(0);
        estimate.coarse = (1..=levels)
            .map(|l| {
                let (w, h) = level_size(view.width, view.height, l);
                let lv = view.at_level(l, w, h);
                let n = lv.pixels();
                let mut out = EstimateLevel {
                    width: w,
                    height: h,
                    depth: vec![0.0; n],
                    normal: vec![[0, 0]; n],
                    inliers: vec![0; n],
                    valid: vec![false; n],
                };
                for i in 0..n {
                    let (u, v) = ((i % w as usize) as f64, (i / w as usize) as f64);
                    if let Some((z, nrm)) = self.surface(&lv, u, v)
                        && self.volume_contains(&lv.pose.camera_to_scene(&lv.point(u, v, z)))
                    {
                        out.depth[i] = z as f32;
                        out.normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
                        out.inliers[i] = all;
                        out.valid[i] = true;
                    }
                }
                out
            })
            .collect();
    }

    fn volume_contains(&self, p: &Vector3<f64>) -> bool {
        (0..3).all(|a| self.volume.min[a] <= p[a] && p[a] <= self.volume.max[a])
    }
}

/// An axis-aligned work volume.
pub fn axis_box(min: [f64; 3], max: [f64; 3]) -> VolumeBox {
    VolumeBox { rotation: [1.0, 0.0, 0.0, 0.0], min, max }
}

/// A textured plane `z = depth` (scene frame), tilted about the y axis by `tilt` radians,
/// seen by `n` cameras on the x axis at z = 0 with spacing `baseline`, looking along +z.
pub fn plane_scene(n: usize, baseline: f64, depth: f64, tilt: f64, size: (u32, u32), f: f64) -> TestScene {
    let half = depth;
    let (c, s) = (tilt.cos(), tilt.sin());
    let u = Vector3::new(2.0 * half * c, 0.0, 2.0 * half * s);
    let v = Vector3::new(0.0, 2.0 * half, 0.0);
    let origin = Vector3::new(0.0, 0.0, depth) - u / 2.0 - v / 2.0;
    let quad = Quad { origin, u, v, seed: 11, cell: 2.0 * depth / f };
    let cameras = (0..n)
        .map(|i| {
            let x = (i as f64 - (n as f64 - 1.0) / 2.0) * baseline;
            let centre = Vector3::new(x, 0.0, 0.0);
            TestCamera::look_at(
                centre,
                centre + Vector3::new(0.0, 0.0, 1.0),
                Vector3::new(0.0, -1.0, 0.0),
                f,
                size.0,
                size.1,
            )
        })
        .collect();
    let volume = axis_box([-2.0 * depth, -2.0 * depth, 0.5 * depth], [2.0 * depth, 2.0 * depth, 1.5 * depth]);
    TestScene { quads: vec![quad], cameras, volume, background: 128 }
}

/// A step with occlusion: a textured back plane `z = depth` (scene frame) and a front plane at
/// 0.6 × depth over part of the view (x from −0.3 × depth to 0.05 × depth, y within ±0.3 × depth),
/// seen by `n` cameras on the x axis at z = 0 with spacing `baseline`, looking along +z. Each
/// camera sees the back plane beside the front one where its neighbours see the front plane.
pub fn step_scene(n: usize, baseline: f64, depth: f64, size: (u32, u32), f: f64) -> TestScene {
    let mut scene = plane_scene(n, baseline, depth, 0.0, size, f);
    let near = 0.6 * depth;
    let front = Quad {
        origin: Vector3::new(-0.3 * depth, -0.3 * depth, near),
        u: Vector3::new(0.35 * depth, 0.0, 0.0),
        v: Vector3::new(0.0, 0.6 * depth, 0.0),
        seed: 31,
        cell: 2.0 * near / f,
    };
    scene.quads.push(front);
    scene.volume =
        axis_box([-2.0 * depth, -2.0 * depth, 0.3 * depth], [2.0 * depth, 2.0 * depth, 1.5 * depth]);
    scene
}

/// The analytic fisheye case (plans/plan.md §8.10 "Fisheye cases"): a textured room (a cube of
/// half side 4 around the origin, seen from inside) and four cameras: 0 and 1 equidistant
/// fisheyes of 96 × 96 pixels with r = 24·θ looking along +z (their raster reaches 114.6°
/// from the axis on its sides, so they see past 90°, behind their own image plane), 2 a pinhole
/// looking along +x, 3 a pinhole looking along +z.
pub fn fisheye_room() -> TestScene {
    let s = 4.0;
    let a = Vector3::new(2.0 * s, 0.0, 0.0);
    let b = Vector3::new(0.0, 2.0 * s, 0.0);
    let c = Vector3::new(0.0, 0.0, 2.0 * s);
    let low = Vector3::new(-s, -s, -s);
    let cell = 2.0 * s / 32.0;
    let quad =
        |origin: Vector3<f64>, u: Vector3<f64>, v: Vector3<f64>, seed: u32| Quad { origin, u, v, seed, cell };
    let quads = vec![
        quad(low + c, a, b, 21),
        quad(low, a, b, 22),
        quad(low + a, c, b, 23),
        quad(low, c, b, 24),
        quad(low + b, a, c, 25),
        quad(low, a, c, 26),
    ];
    let down = Vector3::new(0.0, -1.0, 0.0);
    let look = |centre: Vector3<f64>, dir: Vector3<f64>, f: f64, w: u32, h: u32| {
        TestCamera::look_at(centre, centre + dir, down, f, w, h)
    };
    let cameras = vec![
        look(Vector3::zeros(), Vector3::z(), 24.0, 96, 96).with_fisheye(24.0),
        look(Vector3::new(0.8, 0.2, 0.3), Vector3::z(), 24.0, 96, 96).with_fisheye(24.0),
        look(Vector3::new(0.2, 0.5, 0.1), Vector3::x(), 60.0, 96, 72),
        look(Vector3::new(-0.3, -0.3, 0.2), Vector3::z(), 60.0, 96, 72),
    ];
    let m = s + 0.1;
    TestScene { quads, cameras, volume: axis_box([-m, -m, -m], [m, m, m]), background: 128 }
}
