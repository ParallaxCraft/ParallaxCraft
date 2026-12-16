//! Analytic fusion inputs of tiny synthetic scenes (the test kit of `parallaxcraft-mvs`): true
//! depth and normals, no depth estimation. The stage tests and the check row of the GPU kernel
//! (`gpu::check`) read them.

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{VolumeBox, encode_normal};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_mvs::testkit::{TestCamera, TestScene};
use parallaxcraft_mvs::view::{level_camera, view_geometry};

use crate::cloud::FusionSource;
use crate::colour::{ColourFrame, ColourImage, Window};

/// Analytic maps of a scene: per camera one view with the true depth and normal of every pixel
/// whose surface point is in the work volume, and a photo of one flat linear colour.
#[derive(Clone, Debug)]
pub struct Analytic {
    pub views: Vec<Vec<SampleMap>>,
    pub colours: Vec<ColourImage>,
}

impl FusionSource for Analytic {
    type Error = String;
    fn images(&self) -> usize {
        self.views.len()
    }
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, String> {
        Ok(self.views[i].clone())
    }
    fn colour(&self, i: usize) -> Result<ColourImage, String> {
        Ok(self.colours[i].clone())
    }
    fn colour_frame(&self, i: usize) -> Result<Option<ColourFrame>, String> {
        let c = &self.colours[i];
        Ok(Some(ColourFrame { camera: c.camera, pose: c.pose, width: c.width, height: c.height }))
    }
    fn colour_in(&self, i: usize, window: Window) -> Result<ColourImage, String> {
        Ok(self.colours[i].cut(window))
    }
}

/// Whether a scene point is inside a work volume (no rounding tolerance).
pub fn inside(volume: &VolumeBox, x: &Vector3<f64>) -> bool {
    let Ok(r) = volume.rotation() else { return false };
    let b = r * x;
    (0..3).all(|a| volume.min[a] <= b[a] && b[a] <= volume.max[a])
}

/// The true map of a camera of a scene, as view `view_id` of its image.
pub fn truth_map(
    scene: &TestScene,
    cam: &TestCamera,
    view_id: u32,
    dp: &DepthParams,
) -> Result<SampleMap, String> {
    let mut view = view_geometry(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?;
    view.view = view_id;
    let n = view.pixels();
    let (mut depth, mut normal, mut valid) = (vec![0f32; n], vec![[0i16; 2]; n], vec![false; n]);
    for i in 0..n {
        let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v)
            && inside(&scene.volume, &view.pose.camera_to_scene(&view.point(u, v, z)))
        {
            // The normal faces the camera in the view frame (the test kit's sign is not
            // reliable for a rotated camera).
            let nrm = if nrm.dot(&view.ray(u, v)) > 0.0 { -nrm } else { nrm };
            depth[i] = z as f32;
            normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
            valid[i] = true;
        }
    }
    Ok(SampleMap::new(view, &depth, &normal, &valid, dp))
}

/// The analytic input of a scene: one true map per camera, photos of the flat linear colours
/// `colours` in turn.
pub fn analytic(scene: &TestScene, colours: &[[f32; 3]], dp: &DepthParams) -> Result<Analytic, String> {
    let mut views = Vec::new();
    let mut images = Vec::new();
    for (i, cam) in scene.cameras.iter().enumerate() {
        views.push(vec![truth_map(scene, cam, 0, dp)?]);
        let camera = level_camera(&cam.physical(), 0).map_err(|e| e.to_string())?;
        let rgb = vec![colours[i % colours.len()]; (cam.width * cam.height) as usize];
        images.push(ColourImage::whole(camera.into(), cam.pose, cam.width, cam.height, rgb));
    }
    Ok(Analytic { views, colours: images })
}

/// Depth noise on the maps of an analytic input: each sample's point moves along its ray by a
/// share of its depth, uniform in `±amount / 2` and fixed by the image and the pixel.
pub fn jitter(source: &mut Analytic, amount: f64) {
    for (i, map) in source.views.iter_mut().flatten().enumerate() {
        for (j, p) in map.points.iter_mut().enumerate() {
            let h = (j as u64 ^ (i as u64) << 40).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            *p *= 1.0 + amount * (h as f64 / f64::from(1u32 << 24) - 0.5);
        }
    }
}
