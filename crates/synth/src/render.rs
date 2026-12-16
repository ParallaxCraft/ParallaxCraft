//! The CPU renderer (plans/fv/evaluation.md §8.3 "Renderer": our own, on wgpu, with a CPU path
//! for CI; the wgpu path is [`crate::gpu`], checked against this one). One ray per sample from
//! the camera model's back-projection (frame or fisheye, through `parallaxcraft-camera`), the
//! nearest surface by exact intersection, `n × n` samples per pixel on a regular grid inside the
//! pixel's area. The depth map holds z along the camera axis at the pixel centre (plan §3.8),
//! `NaN` where no surface is hit; a pixel outside the valid region of the calibration is black,
//! with no depth, and outside the usable region.

use nalgebra::{Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_types::Pose;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::scene::{BACKGROUND, OUTSIDE, Scene, Surface};
use crate::texture::{hash32, lattice};

/// A rendered view.
#[derive(Clone, Debug, PartialEq)]
pub struct Render {
    pub width: u32,
    pub height: u32,
    /// Row-major RGB, sRGB-encoded, 0 to 1, before quantisation.
    pub rgb: Vec<f32>,
    /// Row-major z along the camera axis, `NaN` with no surface.
    pub depth: Vec<f32>,
    /// Row-major: the pixel centre is in the usable region (inside the valid region of the
    /// calibration, and not on the moving backdrop).
    pub usable: Vec<bool>,
}

/// Photo effects applied after the render, all off by default (plans/fv/evaluation.md §8.3
/// "Cameras": noise, blur and exposure as options).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effects {
    /// The standard deviation of the pixel noise, in 8-bit levels.
    #[serde(default)]
    pub noise: f64,
    /// The standard deviation of a Gaussian blur, in pixels.
    #[serde(default)]
    pub blur: f64,
    /// The exposure of each photo varies by up to this many stops either way (seeded).
    #[serde(default)]
    pub exposure_stops: f64,
}

impl Render {
    /// The 8-bit RGB bytes.
    pub fn rgb8(&self) -> Vec<u8> {
        self.rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect()
    }

    /// The depth map file: `PXCDEPTH`, width and height as little-endian u32, then the f32
    /// values row by row, little-endian.
    pub fn depth_file(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.depth.len() * 4);
        out.extend_from_slice(b"PXCDEPTH");
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        for d in &self.depth {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out
    }

    /// Applies `effects` with the photo's own `seed`.
    pub fn apply(&mut self, effects: &Effects, seed: u32) {
        let (w, h) = (self.width as usize, self.height as usize);
        if effects.exposure_stops != 0.0 {
            let u = lattice(seed, 1, 2, 3) * 2.0 - 1.0;
            let gain = (2f64.powf(u * effects.exposure_stops)) as f32;
            self.rgb.iter_mut().for_each(|v| *v *= gain);
        }
        if effects.blur > 0.0 {
            let sigma = effects.blur;
            let r = (3.0 * sigma).ceil() as i64;
            let kernel: Vec<f64> =
                (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp()).collect();
            let sum: f64 = kernel.iter().sum();
            let kernel: Vec<f32> = kernel.iter().map(|k| (k / sum) as f32).collect();
            for pass in 0..2 {
                let src = self.rgb.clone();
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3 {
                            let mut acc = 0.0f32;
                            for (k, wk) in kernel.iter().enumerate() {
                                let o = k as i64 - r;
                                let (sx, sy) = if pass == 0 {
                                    ((x as i64 + o).clamp(0, w as i64 - 1) as usize, y)
                                } else {
                                    (x, (y as i64 + o).clamp(0, h as i64 - 1) as usize)
                                };
                                acc += wk * src[(sy * w + sx) * 3 + c];
                            }
                            self.rgb[(y * w + x) * 3 + c] = acc;
                        }
                    }
                }
            }
        }
        if effects.noise > 0.0 {
            let sigma = (effects.noise / 255.0) as f32;
            for (i, v) in self.rgb.iter_mut().enumerate() {
                // The sum of four uniform values: near-Gaussian, variance 4/12.
                let s: f64 = (0..4).map(|k| lattice(hash32(seed ^ k), i as i32, 7, 11)).sum::<f64>() - 2.0;
                *v += sigma * (s as f32) * 3f32.sqrt();
            }
        }
    }
}

/// The world-frame direction of the sample `pixel`, or `None` outside the valid region.
pub fn sample_ray(camera: &Camera, pose: &Pose, pixel: Vector2<f64>) -> Option<Vector3<f64>> {
    let ray = camera.back_project(&pixel).ok()?;
    Some(pose.direction_to_scene(&ray.direction).into_inner())
}

/// The rays of one camera, with a quick refusal of the pixels far outside the image of a
/// fisheye's valid disc (where back-projection fails only after its subdivision search).
#[derive(Clone, Copy, Debug)]
pub struct Rays {
    camera: Camera,
    /// The principal point and the largest distance from it of the image of the disc's edge.
    disc: Option<(Vector2<f64>, f64)>,
}

impl Rays {
    pub fn new(camera: Camera) -> Self {
        let disc = match camera {
            Camera::Fisheye(f) => {
                let pp = f.principal_point();
                let theta = f.valid_radius() * (1.0 - 1e-9);
                let mut edge: f64 = 0.0;
                for k in 0..1440 {
                    let phi = std::f64::consts::TAU * f64::from(k) / 1440.0;
                    let p = Vector3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
                    if let parallaxcraft_camera::Projection::InRaster(q)
                    | parallaxcraft_camera::Projection::OutsideRaster(q) = camera.project(&p)
                    {
                        edge = edge.max((q - pp).norm());
                    }
                }
                (edge > 0.0).then_some((pp, edge))
            }
            Camera::Frame(_) => None,
        };
        Rays { camera, disc }
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// [`sample_ray`], refusing at once a pixel more than 2 px past the disc's image.
    pub fn ray(&self, pose: &Pose, pixel: Vector2<f64>) -> Option<Vector3<f64>> {
        if let Some((pp, edge)) = self.disc
            && (pixel - pp).norm() > edge + 2.0
        {
            return None;
        }
        sample_ray(&self.camera, pose, pixel)
    }
}

/// The sample positions of one pixel: `n × n` on a regular grid inside its area
/// `[x − 0.5, x + 0.5) × [y − 0.5, y + 0.5)`.
pub fn samples(x: u32, y: u32, n: u32) -> impl Iterator<Item = Vector2<f64>> {
    (0..n).flat_map(move |j| {
        (0..n).map(move |i| {
            Vector2::new(
                f64::from(x) - 0.5 + (f64::from(i) + 0.5) / f64::from(n),
                f64::from(y) - 0.5 + (f64::from(j) + 0.5) / f64::from(n),
            )
        })
    })
}

/// Renders `scene` through `camera` at `pose` (world to camera) as the photo `shot`, with
/// `samples × samples` samples per pixel. Rows render in parallel; each pixel is independent,
/// so the result does not depend on the thread count.
pub fn render(scene: &Scene, camera: &Camera, pose: &Pose, shot: u32, samples_per_axis: u32) -> Render {
    let (width, height) = camera.size();
    let n = samples_per_axis.max(1);
    let origin = pose.centre();
    let rays = Rays::new(*camera);
    let rows: Vec<(Vec<f32>, Vec<f32>, Vec<bool>)> = (0..height)
        .into_par_iter()
        .map(|y| {
            let mut rgb = Vec::with_capacity(width as usize * 3);
            let mut depth = Vec::with_capacity(width as usize);
            let mut usable = Vec::with_capacity(width as usize);
            for x in 0..width {
                let mut sum = [0.0f64; 3];
                for s in samples(x, y, n) {
                    let colour = match rays.ray(pose, s) {
                        None => OUTSIDE,
                        Some(d) => scene
                            .trace(&origin, &d)
                            .map_or(BACKGROUND, |hit| scene.shade(&hit, &origin, shot)),
                    };
                    for c in 0..3 {
                        sum[c] += colour[c];
                    }
                }
                let count = f64::from(n * n);
                rgb.extend(sum.map(|c| (c / count) as f32));
                let centre = rays.ray(pose, Vector2::new(f64::from(x), f64::from(y)));
                let hit = centre.and_then(|d| scene.trace(&origin, &d));
                depth.push(hit.map_or(f32::NAN, |hit| pose.scene_to_camera(&hit.point).z as f32));
                usable.push(centre.is_some() && hit.is_none_or(|h| h.surface != Surface::Backdrop));
            }
            (rgb, depth, usable)
        })
        .collect();
    let mut out = Render { width, height, rgb: Vec::new(), depth: Vec::new(), usable: Vec::new() };
    for (rgb, depth, usable) in rows {
        out.rgb.extend(rgb);
        out.depth.extend(depth);
        out.usable.extend(usable);
    }
    out
}
