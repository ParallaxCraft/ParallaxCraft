//! The reference's stored depth maps and dense clouds measured with our own code (tier 2R,
//! plans/fv/evaluation.md §8.4 "Tier 2R"; bead pxc-wk92): the depth and cloud rows of
//! [`crate::tier2r`] go through the same measure functions as our runs
//! ([`crate::cases::depth_of_maps`], [`crate::cases::cloud_of_points`]), after the one alignment
//! of the run's own stored cameras to the truth.
//!
//! - **Alignment.** The cameras of the largest component of the stored chunk, paired with the
//!   truth cameras of the eligible photos by label, fitted by the manifest's alignment
//!   ([`crate::align`]), as for our runs.
//! - **Depth maps.** A depth container holds `<level>/d<camera>.exr`, z along the camera axis in
//!   the chunk's internal units, 0 where there is no depth. Level 0 is the finest stored map;
//!   each next level must be half its size (checked, never assumed). The measure reads level 0,
//!   the map at its chosen size, as it reads the first level of ours. The grid of a stored map is
//!   the pinhole of the camera's adjusted calibration at the map's size (no lens terms, the
//!   finding of the same-input bench, [`crate::same_input`]): `fx = (f + b1)/s`, `fy = f/s`,
//!   `skew = b2/s`, the principal point `(W/2 + cx)/s − 0.5`, with `s` the power of two that
//!   makes the photo the map's size.
//! - **Clouds.** The leaf points of the stored octree, in the chunk's internal frame, mapped by
//!   the alignment.
//! - **Surfaces.** The mesh of the stored model container (`doc.xml` and its PLY), in the chunk's
//!   internal frame, mapped by the alignment; measured as our runs' surfaces.

use std::collections::BTreeMap;
use std::path::Path;

use nalgebra::Vector3;

use crate::align::{Alignment, CameraPair, align};
use crate::cases::{self, Measured};
use crate::depth::{ResultMap, View};
use crate::fixture::Fixture;
use crate::manifest::AlignmentSpec;
use crate::orientation::ResultCamera;
use crate::truth::Truth;

/// The cameras of the largest component of a stored chunk, by label.
fn largest(chunk: &craft_psx::Chunk) -> Result<BTreeMap<String, ResultCamera>, String> {
    let components = crate::tier2r::chunk_components(chunk)?;
    components
        .into_iter()
        .max_by_key(|c| c.cameras.len())
        .map(|c| c.cameras)
        .ok_or_else(|| "the chunk has no aligned camera".into())
}

/// The one alignment of a stored chunk's largest component to the truth.
pub fn chunk_alignment(
    chunk: &craft_psx::Chunk,
    truth: &Truth,
    spec: &AlignmentSpec,
) -> Result<Alignment, String> {
    let cameras = largest(chunk)?;
    let stem = |photo: &str| Path::new(photo).file_stem().and_then(|s| s.to_str()).map(String::from);
    let pairs: Vec<CameraPair> = truth
        .cameras
        .iter()
        .filter_map(|c| {
            let label = stem(c.photo.as_deref()?)?;
            Some(CameraPair {
                result: cameras.get(&label).map(|r| r.pose),
                label,
                truth: c.pose,
                weight: 1.0,
            })
        })
        .collect();
    align(&pairs, spec).map_err(|e| format!("the alignment: {e}"))
}

/// The pinhole view of a stored map of `width` × `height` of a camera (module text); `None` when
/// the map is not the photo at a power-of-two size.
pub fn stored_view(camera: &ResultCamera, width: u32, height: u32) -> Option<View> {
    let (pw, ph) = (camera.lens.width, camera.lens.height);
    let level = (0..16).find(|l| (pw >> l).max(1) == width && (ph >> l).max(1) == height)?;
    let s = f64::from(1u32 << level);
    let t = &camera.lens.terms;
    let (f, cx, cy, b1, b2) = (t[0], t[1], t[2], t[11], t[12]);
    Some(View {
        width,
        height,
        fx: (f + b1) / s,
        fy: f / s,
        skew: b2 / s,
        cx: (f64::from(pw) / 2.0 + cx) / s - 0.5,
        cy: (f64::from(ph) / 2.0 + cy) / s - 0.5,
        pose: camera.pose,
    })
}

/// The depth measure of the stored depth container at `path`, its maps on the cameras of `chunk`.
pub fn depth_values(
    fixture: &Fixture,
    truth: &Truth,
    chunk: &craft_psx::Chunk,
    alignment: &Alignment,
    path: &Path,
) -> Measured {
    let read = || -> Result<Vec<craft_psx::depth::DepthMap>, String> {
        let folder = path.parent().ok_or("no folder")?;
        let name = path.file_name().and_then(|n| n.to_str()).ok_or("not a UTF-8 name")?;
        let index = craft_psx::depth::DepthMaps { blocks: vec![name.to_string()], meta: BTreeMap::new() };
        craft_psx::depth::read_block(&Dir(folder), &index, 0, &|_, _| true, &craft_psx::Limits::LARGE)
            .map_err(|e| e.to_string())
    };
    let stored = match read() {
        Ok(m) => m,
        Err(e) => return Measured::Failed(format!("the depth container: {e}")),
    };
    let cameras = match largest(chunk) {
        Ok(c) => c,
        Err(e) => return Measured::Failed(e),
    };
    let label_of: BTreeMap<u32, &str> = chunk.cameras.iter().map(|c| (c.id, c.label.as_str())).collect();
    // The levels of each camera: level 0 the finest, each next one half its size.
    let finest: BTreeMap<u32, &craft_psx::depth::DepthMap> =
        stored.iter().filter(|m| m.level == 0).map(|m| (m.camera, m)).collect();
    for m in stored.iter().filter(|m| m.level > 0) {
        let Some(f) = finest.get(&m.camera) else {
            return Measured::Failed(format!("camera {}: level {} with no level 0", m.camera, m.level));
        };
        let half = |v: u32| (v >> m.level).max(1);
        if (m.width, m.height) != (half(f.width), half(f.height)) {
            return Measured::Failed(format!(
                "camera {}: level {} is {}x{}, level 0 {}x{}: not a pyramid",
                m.camera, m.level, m.width, m.height, f.width, f.height
            ));
        }
    }
    let valid: BTreeMap<u32, Vec<bool>> =
        finest.iter().map(|(c, m)| (*c, m.z.iter().map(|z| *z > 0.0).collect())).collect();
    let mut maps = Vec::new();
    for (camera, m) in &finest {
        // A map of a camera outside the largest component has no pose of this alignment.
        let Some(label) = label_of.get(camera) else { continue };
        let Some(c) = cameras.get(*label) else { continue };
        let Some(view) = stored_view(c, m.width, m.height) else {
            return Measured::Failed(format!(
                "camera {label}: a {}x{} map of a {}x{} photo",
                m.width, m.height, c.lens.width, c.lens.height
            ));
        };
        let map = ResultMap { view, width: m.width, height: m.height, depth: &m.z, valid: &valid[camera] };
        maps.push(((*label).to_string(), map));
    }
    let mut measured = cases::depth_of_maps(fixture, truth, alignment, &maps);
    if let Measured::Values(v) = &mut measured {
        v.insert("result_maps".into(), maps.len() as f64);
    }
    measured
}

/// The cloud measure of the stored octree cloud at `path`, mapped by `alignment`.
pub fn cloud_values(fixture: &Fixture, truth: &Truth, alignment: &Alignment, path: &Path) -> Measured {
    let read = || -> Result<craft_psx::cloud::Points, String> {
        let name = path.file_name().and_then(|n| n.to_str()).ok_or("not a UTF-8 name")?;
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let limits = craft_psx::Limits::LARGE;
        let tree = craft_psx::cloud::octree(name, &bytes, &limits).map_err(|e| e.to_string())?;
        craft_psx::cloud::points(name, &bytes, &tree, true, &limits).map_err(|e| e.to_string())
    };
    let points = match read() {
        Ok(p) => p,
        Err(e) => return Measured::Failed(format!("the stored cloud: {e}")),
    };
    let aligned: Vec<Vector3<f64>> =
        points.positions.iter().map(|p| alignment.point(&Vector3::from(*p))).collect();
    cases::cloud_of_points(fixture, truth, &aligned)
}

/// The surface measure of the stored model container at `path` (its mesh in the chunk's internal
/// frame, read by `craft-psx`), mapped by `alignment`: [`cases::surface_of_triangles`], the path
/// of our runs' surfaces.
pub fn surface_values(fixture: &Fixture, truth: &Truth, alignment: &Alignment, path: &Path) -> Measured {
    let read = || -> Result<craft_psx::model::Model, String> {
        let folder = path.parent().ok_or("no folder")?;
        let name = path.file_name().and_then(|n| n.to_str()).ok_or("not a UTF-8 name")?;
        let frame = craft_psx::chunk::Frame {
            folder: String::new(),
            photos: BTreeMap::new(),
            products: BTreeMap::from([("model".to_string(), name.to_string())]),
        };
        craft_psx::model::read(&Dir(folder), &frame, &craft_psx::Limits::LARGE)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "no model".into())
    };
    let model = match read() {
        Ok(m) => m,
        Err(e) => return Measured::Failed(format!("the stored surface: {e}")),
    };
    let x: Vec<Vector3<f64>> =
        model.mesh.positions.iter().map(|p| alignment.point(&Vector3::from(p.map(f64::from)))).collect();
    let tris: Vec<[Vector3<f64>; 3]> = model.mesh.faces.iter().map(|f| f.map(|i| x[i as usize])).collect();
    let mut measured = cases::surface_of_triangles(fixture, truth, &tris);
    if let Measured::Values(v) = &mut measured {
        v.insert("faces".into(), tris.len() as f64);
    }
    measured
}

struct Dir<'a>(&'a Path);

impl craft_psx::Source for Dir<'_> {
    fn read(&self, path: &str, _max: u64) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.0.join(path))
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::UnitQuaternion;
    use parallaxcraft_types::Pose;
    use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

    use super::*;
    use crate::analytic::{Lens, Model};
    use crate::truth::TruthCamera;

    /// A stored map at a quarter of the photo has the pixel grid of the truth camera at level 2
    /// (the pyramid convention of the evaluation views), principal point offsets and the affinity
    /// terms included; a map that is not the photo at a power of two has no view. Guards the
    /// pixel-centre convention that puts the reference's maps on the truth's evaluation pixels.
    #[test]
    fn a_stored_map_has_the_grid_of_the_truth_camera_at_its_level() {
        let terms =
            FrameTerms { f: 1400.0, cx: 3.25, cy: -1.5, b1: 2.0, b2: 0.5, ..FrameTerms::pinhole(1400.0) };
        let pose = Pose::from_centre(UnitQuaternion::identity(), &Vector3::new(1.0, 2.0, 3.0));
        let camera = ResultCamera {
            pose,
            lens: Lens { model: Model::Frame, terms: terms.to_array(), width: 1600, height: 1200 },
            sensor: "s".into(),
        };
        let truth = TruthCamera {
            label: "a".into(),
            photo: Some("a.jpg".into()),
            pose,
            width: 1600,
            height: 1200,
            terms,
            model: CameraModelKind::Frame,
            max_field_angle: None,
        };
        assert_eq!(stored_view(&camera, 400, 300), Some(View::of_truth(&truth, 2)));
        assert_eq!(stored_view(&camera, 400, 299), None);
    }
}
