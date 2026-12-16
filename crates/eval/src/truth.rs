//! Truth readers. Each converts its file once into the conventions of plan §3.8, and nothing
//! downstream sees the file's own convention:
//!
//! - poses become world-to-camera rotations with x right, **y down**, z forward
//!   (`x_camera = R · x_world + t`): the frozen sets store camera-to-world rotations (a
//!   **transpose**), and `local_axes` stores an *up* axis (negated to get y down);
//! - pixels move by **−0.5**: the frozen sets put (0, 0) at the corner of the first pixel, we put
//!   it at the centre of the first pixel;
//! - the calibration becomes [`FrameTerms`]: the frozen sets are ideal pinholes with the
//!   principal point at the image centre (`u = W/2 + f·X/Z` in their pixels is
//!   `u = W/2 − 0.5 + f·X/Z` in ours, so `cx = cy = 0`).
//!
//! The world frame keeps the file's axes and units (z up, metres): the evaluator compares
//! results in it after the alignment, and plan §3.8 fixes no world axes for truth.
//!
//! BlendedMVS (`cams/<id>_cam.txt`, `rendered_depth_maps/<id>.pfm`): the extrinsic is already
//! world to camera with y down; its pixels move by −0.5 as the frozen sets' and its PFM rows run
//! from the bottom up. Both were settled on the development scene (pxc-wk92): lifting each
//! rendered depth into another view and reading that view's depth there agrees to a median
//! relative 3.6e-5 with the corner convention and rows flipped, 2.1e-4 with the centre convention,
//! 3.4e-3 with the rows as stored.

use std::collections::BTreeMap;
use std::path::Path;

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use serde::{Deserialize, Serialize};

use crate::manifest::{Manifest, TruthFormat};
use crate::surface::AnalyticScene;

/// The largest distance of a stored rotation from orthonormal (‖RᵀR − I‖ and |det R − 1|) that
/// a reader accepts.
const ROTATION_TOLERANCE: f64 = 1e-9;

/// The shift from the frozen sets' pixel convention (corner of the first pixel at 0) to ours
/// (centre of the first pixel at 0).
const PIXEL_SHIFT: f64 = -0.5;

/// The truth of a fixture, in the conventions of plan §3.8.
#[derive(Clone, Debug, PartialEq)]
pub struct Truth {
    pub cameras: Vec<TruthCamera>,
    /// Control targets and markers by label, in the world frame.
    pub targets: BTreeMap<String, Vector3<f64>>,
    /// Known image positions of known targets.
    pub marker_pixels: Vec<MarkerPixel>,
    pub scale_bars: Vec<ScaleBar>,
    /// The unit of the world frame (`m`).
    pub units: String,
    /// The analytic geometry of a rendered scene (its boxes and ground plane), when the truth
    /// file states it: the truth of the dense and surface measure.
    pub scene: Option<AnalyticScene>,
    /// Rendered reference depth by camera label, when the set gives depth maps and no surface
    /// (BlendedMVS): the truth of the depth and dense measures there.
    pub rendered: BTreeMap<String, RenderedDepth>,
}

/// A rendered reference depth map on the grid of its truth camera: z along the camera axis,
/// row by row from the top, 0 where no surface was rendered (no truth).
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedDepth {
    pub width: u32,
    pub height: u32,
    pub z: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TruthCamera {
    pub label: String,
    /// The photo relative to the input folder; `None` when no eligible image belongs to it.
    pub photo: Option<String>,
    /// World to camera.
    pub pose: Pose,
    pub width: u32,
    pub height: u32,
    pub terms: FrameTerms,
    /// The camera model of the terms (the frame model for every set but the synthetic fisheye
    /// scenes).
    pub model: CameraModelKind,
    /// The stated maximum field angle of a fisheye camera, in radians.
    pub max_field_angle: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkerPixel {
    pub marker: String,
    pub camera: String,
    /// In our pixel frame (centre of the first pixel at 0).
    pub pixel: [f64; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScaleBar {
    pub a: String,
    pub b: String,
    pub distance: f64,
}

/// Truth that cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum TruthError {
    #[error("the fixture has no truth")]
    NoTruth,
    #[error("{path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error("{path}: {message}")]
    Invalid { path: String, message: String },
}

/// The truth file that `parallaxcraft-synth` writes: already in the conventions of plan §3.8.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynthTruth {
    /// The convention statement (see `docs/conventions.md`).
    pub convention: String,
    pub units: String,
    pub width: u32,
    pub height: u32,
    pub cameras: Vec<SynthCamera>,
    #[serde(default)]
    pub targets: BTreeMap<String, [f64; 3]>,
    /// Image positions of the targets, from the stated equations ([`crate::analytic`]).
    #[serde(default)]
    pub target_pixels: Vec<SynthTargetPixel>,
    /// The analytic geometry of the scene inside the evaluation volume of its manifest, when the
    /// scene is only axis-aligned boxes on the ground plane there: the boxes (min, max) and the
    /// plane `z = ground_z` (the truth of the depth and cloud measures; pxc-wk92).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<[[f64; 3]; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground_z: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynthCamera {
    pub label: String,
    /// The photo, relative to the input folder.
    pub photo: String,
    /// The depth map, relative to the scene folder.
    pub depth: String,
    pub pose: Pose,
    pub terms: FrameTerms,
    /// The camera model (`frame` when absent).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,
    /// The stated maximum field angle of a fisheye camera, in degrees.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_field_angle_deg: Option<f64>,
    /// The image size of this camera when it is not the scene's (a swapped or cropped image).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[u32; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynthTargetPixel {
    pub target: String,
    pub camera: String,
    pub pixel: [f64; 2],
}

/// The statement written into [`SynthTruth::convention`].
pub const SYNTH_CONVENTION: &str = "plans/plan.md §3.8: pose x_camera = R·x_world + t with q = [w, x, y, z], camera x right, \
     y down, z forward; pixel (0, 0) is the centre of the first pixel; terms of docs/conventions.md; world z up, metres; \
     depth maps hold z along the camera axis (not the distance along the ray), little-endian f32, NaN where no surface";

/// Reads the truth of a fixture. `eligible` are the eligible images relative to the input
/// folder, to link each truth camera to its photo.
pub fn read(manifest: &Manifest, root: &Path, eligible: &[String]) -> Result<Truth, TruthError> {
    let (Some(file), Some(format)) = (&manifest.truth.file, manifest.truth.format) else {
        return Err(TruthError::NoTruth);
    };
    let invalid = |message: String| TruthError::Invalid { path: file.clone(), message };
    let text = match format {
        // A folder, read by its own reader below.
        TruthFormat::BlendedMvs => String::new(),
        _ => read_text(root, file)?,
    };
    let mut truth = match format {
        TruthFormat::Ring24 => {
            let raw: Ring24 = serde_json::from_str(&text).map_err(|e| invalid(e.to_string()))?;
            ring24(raw, eligible).map_err(invalid)?
        }
        TruthFormat::LocalAxes => {
            let raw: LocalAxes = serde_json::from_str(&text).map_err(|e| invalid(e.to_string()))?;
            local_axes(raw, eligible).map_err(invalid)?
        }
        TruthFormat::Synth => {
            let raw: SynthTruth = serde_json::from_str(&text).map_err(|e| invalid(e.to_string()))?;
            synth(raw)
        }
        TruthFormat::Checkerboard => {
            return Err(invalid("board corners, no camera truth: read by crate::board".into()));
        }
        TruthFormat::BlendedMvs => return blended_mvs(root, file, eligible).map_err(invalid),
        TruthFormat::SurveyScan => {
            return Err(invalid("no reader for this public set yet (M4-09)".into()));
        }
    };
    if let Some(path) = &manifest.truth.marker_projections {
        let shift = if format == TruthFormat::Synth { 0.0 } else { PIXEL_SHIFT };
        truth.marker_pixels = marker_projections(&read_text(root, path)?, shift)
            .map_err(|message| TruthError::Invalid { path: path.clone(), message })?;
    }
    if let Some(path) = &manifest.truth.scale_bars {
        truth.scale_bars = scale_bars(&read_text(root, path)?)
            .map_err(|message| TruthError::Invalid { path: path.clone(), message })?;
    }
    Ok(truth)
}

fn read_text(root: &Path, path: &str) -> Result<String, TruthError> {
    std::fs::read_to_string(root.join(path)).map_err(|e| TruthError::Io { path: path.into(), source: e })
}

#[derive(Deserialize)]
struct Ring24 {
    units: String,
    w: u32,
    h: u32,
    f: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
    cameras: Vec<Ring24Camera>,
    #[serde(default)]
    boxes: Vec<[[f64; 3]; 2]>,
    #[serde(default)]
    ground_z: Option<f64>,
}

/// The analytic scene of a truth file, if it states boxes or a ground plane.
fn scene(boxes: Vec<[[f64; 3]; 2]>, ground: Option<f64>) -> Option<AnalyticScene> {
    (!boxes.is_empty() || ground.is_some()).then_some(AnalyticScene { boxes, ground })
}

#[derive(Deserialize)]
struct Ring24Camera {
    label: String,
    file: String,
    center: [f64; 3],
    /// Camera to world, by rows; its columns are the camera's right, down, forward axes.
    #[serde(rename = "R")]
    r: [[f64; 3]; 3],
}

fn ring24(raw: Ring24, eligible: &[String]) -> Result<Truth, String> {
    if [raw.k1, raw.k2, raw.k3, raw.p1, raw.p2].iter().any(|v| *v != 0.0) {
        return Err("distortion terms other than zero are not read by v0".into());
    }
    let terms = FrameTerms { cx: raw.cx, cy: raw.cy, ..FrameTerms::pinhole(raw.f) };
    let mut cameras = Vec::new();
    for c in raw.cameras {
        let camera_to_world = Matrix3::from_fn(|i, j| c.r[i][j]);
        // Transpose: world to camera. Its rows are right, down, forward: already y down.
        let rotation =
            proper_rotation(&camera_to_world.transpose()).map_err(|e| format!("{}: {e}", c.label))?;
        let photo =
            eligible.iter().find(|p| Path::new(p).file_name().is_some_and(|n| *n == *c.file)).cloned();
        let pose = Pose::from_centre(rotation, &Vector3::from(c.center));
        cameras.push(TruthCamera {
            label: c.label,
            photo,
            pose,
            width: raw.w,
            height: raw.h,
            terms,
            model: CameraModelKind::Frame,
            max_field_angle: None,
        });
    }
    Ok(Truth {
        cameras,
        targets: BTreeMap::new(),
        marker_pixels: Vec::new(),
        scale_bars: Vec::new(),
        units: raw.units,
        scene: scene(raw.boxes, raw.ground_z),
        rendered: BTreeMap::new(),
    })
}

#[derive(Deserialize)]
struct LocalAxes {
    units: String,
    f_px: f64,
    size: [u32; 2],
    cameras: BTreeMap<String, LocalAxesCamera>,
    #[serde(default)]
    targets: BTreeMap<String, LocalAxesTarget>,
    #[serde(default)]
    boxes: Vec<[[f64; 3]; 2]>,
    #[serde(default)]
    ground_z: Option<f64>,
}

#[derive(Deserialize)]
struct LocalAxesCamera {
    local: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    forward: [f64; 3],
}

#[derive(Deserialize)]
struct LocalAxesTarget {
    local: [f64; 3],
}

fn local_axes(raw: LocalAxes, eligible: &[String]) -> Result<Truth, String> {
    let terms = FrameTerms::pinhole(raw.f_px);
    let mut cameras = Vec::new();
    for (label, c) in raw.cameras {
        // X = (P − local)·right, Y = −(P − local)·up, Z = (P − local)·forward: the rows of the
        // world-to-camera rotation are right, −up (y down), forward.
        let (right, up, forward) = (Vector3::from(c.right), Vector3::from(c.up), Vector3::from(c.forward));
        let world_to_camera =
            Matrix3::from_rows(&[right.transpose(), (-up).transpose(), forward.transpose()]);
        let rotation = proper_rotation(&world_to_camera).map_err(|e| format!("{label}: {e}"))?;
        let photo = eligible
            .iter()
            .find(|p| Path::new(p).file_stem().and_then(|s| s.to_str()) == Some(label.as_str()))
            .cloned();
        let pose = Pose::from_centre(rotation, &Vector3::from(c.local));
        cameras.push(TruthCamera {
            label,
            photo,
            pose,
            width: raw.size[0],
            height: raw.size[1],
            terms,
            model: CameraModelKind::Frame,
            max_field_angle: None,
        });
    }
    let targets = raw.targets.into_iter().map(|(k, t)| (k, Vector3::from(t.local))).collect();
    Ok(Truth {
        cameras,
        targets,
        marker_pixels: Vec::new(),
        scale_bars: Vec::new(),
        units: raw.units,
        scene: scene(raw.boxes, raw.ground_z),
        rendered: BTreeMap::new(),
    })
}

fn synth(raw: SynthTruth) -> Truth {
    let cameras = raw
        .cameras
        .into_iter()
        .map(|c| {
            let [width, height] = c.size.unwrap_or([raw.width, raw.height]);
            TruthCamera {
                label: c.label,
                photo: Some(c.photo),
                pose: c.pose,
                width,
                height,
                terms: c.terms,
                model: c.model,
                max_field_angle: c.max_field_angle_deg.map(f64::to_radians),
            }
        })
        .collect();
    Truth {
        cameras,
        targets: raw.targets.into_iter().map(|(k, v)| (k, Vector3::from(v))).collect(),
        marker_pixels: raw
            .target_pixels
            .into_iter()
            .map(|p| MarkerPixel { marker: p.target, camera: p.camera, pixel: p.pixel })
            .collect(),
        scale_bars: Vec::new(),
        units: raw.units,
        scene: scene(raw.boxes, raw.ground_z),
        rendered: BTreeMap::new(),
    }
}

/// The largest distance from orthonormal of a BlendedMVS rotation (printed to six decimals); the
/// reader takes the nearest rotation.
const PRINTED_ROTATION_TOLERANCE: f64 = 1e-5;

/// BlendedMVS: every rendered map of `depth_dir` (`<id>.pfm`) with its `cams/<id>_cam.txt`
/// (module text for the conventions).
fn blended_mvs(root: &Path, depth_dir: &str, eligible: &[String]) -> Result<Truth, String> {
    let dir = root.join(depth_dir);
    let mut ids: Vec<String> = std::fs::read_dir(&dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".pfm").map(String::from))
        .collect();
    ids.sort();
    if ids.is_empty() {
        return Err("no rendered depth map".into());
    }
    let (mut cameras, mut rendered) = (Vec::new(), BTreeMap::new());
    for id in ids {
        let cam_path = root.join("cams").join(format!("{id}_cam.txt"));
        let text = std::fs::read_to_string(&cam_path).map_err(|e| format!("{}: {e}", cam_path.display()))?;
        let (extrinsic, k) = blended_mvs_cam(&text).map_err(|e| format!("{id}_cam.txt: {e}"))?;
        let bytes = std::fs::read(dir.join(format!("{id}.pfm"))).map_err(|e| format!("{id}.pfm: {e}"))?;
        let depth = pfm(&bytes).map_err(|e| format!("{id}.pfm: {e}"))?;
        let m = extrinsic.fixed_view::<3, 3>(0, 0).into_owned();
        let off = (m.transpose() * m - Matrix3::identity()).norm();
        if !(off <= PRINTED_ROTATION_TOLERANCE && (m.determinant() - 1.0).abs() <= PRINTED_ROTATION_TOLERANCE)
        {
            return Err(format!("{id}_cam.txt: not a rotation (‖RᵀR − I‖ = {off:e})"));
        }
        // The nearest rotation, from the normalised quaternion of the matrix (an identity start
        // stalls at half turns).
        let start =
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(m)).to_rotation_matrix();
        let rotation =
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_eps(&m, 1e-12, 100, start));
        let translation = extrinsic.fixed_view::<3, 1>(0, 3).into_owned();
        let pose = Pose::from_centre(rotation, &-(rotation.inverse() * translation));
        let (w, h) = (f64::from(depth.width), f64::from(depth.height));
        // Ours: u = W/2 − 0.5 + cx + fx·X/Z; the file: u + 0.5 = K[0][2] + fx·X/Z.
        let terms = FrameTerms {
            cx: k[(0, 2)] + PIXEL_SHIFT - (w / 2.0 - 0.5),
            cy: k[(1, 2)] + PIXEL_SHIFT - (h / 2.0 - 0.5),
            b1: k[(0, 0)] - k[(1, 1)],
            b2: k[(0, 1)],
            ..FrameTerms::pinhole(k[(1, 1)])
        };
        let photo = eligible
            .iter()
            .find(|p| Path::new(p).file_stem().and_then(|s| s.to_str()) == Some(id.as_str()))
            .cloned();
        cameras.push(TruthCamera {
            label: id.clone(),
            photo,
            pose,
            width: depth.width,
            height: depth.height,
            terms,
            model: CameraModelKind::Frame,
            max_field_angle: None,
        });
        rendered.insert(id, depth);
    }
    Ok(Truth {
        cameras,
        targets: BTreeMap::new(),
        marker_pixels: Vec::new(),
        scale_bars: Vec::new(),
        units: "the arbitrary units of the source reconstruction".into(),
        scene: None,
        rendered,
    })
}

/// The 4 × 4 extrinsic and the 3 × 3 intrinsic of a BlendedMVS camera file.
fn blended_mvs_cam(text: &str) -> Result<(nalgebra::Matrix4<f64>, Matrix3<f64>), String> {
    let mut words = text.split_whitespace();
    let mut block = |name: &str, n: usize| -> Result<Vec<f64>, String> {
        if words.next() != Some(name) {
            return Err(format!("no {name} block"));
        }
        (0..n).map(|_| words.next().ok_or("too short")?.parse::<f64>().map_err(|e| e.to_string())).collect()
    };
    let e = block("extrinsic", 16)?;
    let k = block("intrinsic", 9)?;
    let e = nalgebra::Matrix4::from_row_slice(&e);
    if e.row(3).iter().copied().ne([0.0, 0.0, 0.0, 1.0]) {
        return Err("the extrinsic's last row is not 0 0 0 1".into());
    }
    let k = Matrix3::from_row_slice(&k);
    if k.row(2).iter().copied().ne([0.0, 0.0, 1.0])
        || k[(1, 0)] != 0.0
        || k[(0, 0)] <= 0.0
        || k[(1, 1)] <= 0.0
    {
        return Err("not a pinhole intrinsic".into());
    }
    Ok((e, k))
}

/// A one-channel PFM (`Pf`), rows turned to run from the top; values that are not finite or not
/// positive become 0 (no surface).
fn pfm(bytes: &[u8]) -> Result<RenderedDepth, String> {
    let mut lines = bytes.splitn(4, |b| *b == b'\n');
    let mut next = || lines.next().and_then(|l| std::str::from_utf8(l).ok()).ok_or("a short header");
    if next()?.trim() != "Pf" {
        return Err("not a one-channel PFM".into());
    }
    let size: Vec<u32> =
        next()?.split_whitespace().map(str::parse).collect::<Result<_, _>>().map_err(|e| format!("{e}"))?;
    let [width, height] = size[..] else { return Err("no width and height".into()) };
    let scale: f64 = next()?.trim().parse().map_err(|e| format!("{e}"))?;
    let data = lines.next().ok_or("no data")?;
    let n = width as usize * height as usize;
    if data.len() != 4 * n {
        return Err(format!("{} bytes of data for {width} x {height}", data.len()));
    }
    let value = |b: &[u8; 4]| if scale < 0.0 { f32::from_le_bytes(*b) } else { f32::from_be_bytes(*b) };
    let stored: Vec<f32> = data.as_chunks::<4>().0.iter().map(value).collect();
    let mut z = Vec::with_capacity(n);
    for row in stored.chunks_exact(width as usize).rev() {
        z.extend(row.iter().map(|v| if v.is_finite() && *v > 0.0 { *v } else { 0.0 }));
    }
    Ok(RenderedDepth { width, height, z })
}

/// A rotation matrix checked to be orthonormal with determinant +1.
fn proper_rotation(m: &Matrix3<f64>) -> Result<UnitQuaternion<f64>, String> {
    if !m.iter().all(|v| v.is_finite()) {
        return Err("the rotation is not finite".into());
    }
    let orthogonality = (m.transpose() * m - Matrix3::identity()).norm();
    let det = m.determinant();
    if orthogonality > ROTATION_TOLERANCE || (det - 1.0).abs() > ROTATION_TOLERANCE {
        return Err(format!("not a proper rotation (‖RᵀR − I‖ = {orthogonality:e}, det = {det})"));
    }
    Ok(UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*m)))
}

/// `marker,photo,u,v`, with `shift` added to u and v.
fn marker_projections(text: &str, shift: f64) -> Result<Vec<MarkerPixel>, String> {
    rows(text, &["marker", "photo", "u", "v"])?
        .into_iter()
        .map(|(line, f)| {
            let u = number(f[2], line)?;
            let v = number(f[3], line)?;
            Ok(MarkerPixel { marker: f[0].into(), camera: f[1].into(), pixel: [u + shift, v + shift] })
        })
        .collect()
}

/// `marker_a,marker_b,distance_m`.
fn scale_bars(text: &str) -> Result<Vec<ScaleBar>, String> {
    rows(text, &["marker_a", "marker_b", "distance_m"])?
        .into_iter()
        .map(|(line, f)| Ok(ScaleBar { a: f[0].into(), b: f[1].into(), distance: number(f[2], line)? }))
        .collect()
}

/// The data rows of a small CSV with a fixed header and no quoting; CRLF or LF.
fn rows<'a>(text: &'a str, header: &[&str]) -> Result<Vec<(usize, Vec<&'a str>)>, String> {
    let mut lines = text.lines().map(|l| l.trim_end_matches('\r'));
    let head: Vec<_> = lines.next().unwrap_or_default().split(',').collect();
    if head != header {
        return Err(format!("the header is {head:?}, expected {header:?}"));
    }
    lines
        .enumerate()
        .filter(|(_, l)| !l.is_empty())
        .map(|(i, l)| {
            let fields: Vec<_> = l.split(',').collect();
            if fields.len() == header.len() {
                Ok((i + 2, fields))
            } else {
                Err(format!("line {}: {} fields, expected {}", i + 2, fields.len(), header.len()))
            }
        })
        .collect()
}

fn number(text: &str, line: usize) -> Result<f64, String> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("line {line}: {text:?} is not a number"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settled BlendedMVS conventions (module text): the extrinsic is world to camera, the
    /// principal point moves by −0.5, the PFM rows run from the bottom, and a depth that is not
    /// positive and finite is no surface.
    #[test]
    fn blended_mvs_reader_keeps_the_settled_conventions() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("cams")).unwrap();
        std::fs::create_dir_all(dir.path().join("depth")).unwrap();
        // Looking down from (1, 2, 5): camera x = world x, y = −world y, z = −world z.
        let cam = "extrinsic\n1 0 0 -1\n0 -1 0 2\n0 0 -1 5\n0 0 0 1\n\nintrinsic\n10 0 2.5\n0 10 1.0\n0 0 1\n\n1 0.01 128 2\n";
        std::fs::write(dir.path().join("cams/00000007_cam.txt"), cam).unwrap();
        let mut pfm = b"Pf\n3 2\n-1.000000\n".to_vec();
        for v in [4.0f32, 5.0, 6.0, 1.0, f32::NAN, -2.0] {
            pfm.extend(v.to_le_bytes());
        }
        std::fs::write(dir.path().join("depth/00000007.pfm"), pfm).unwrap();
        let t = blended_mvs(dir.path(), "depth", &["images/00000007.jpg".to_string()]).unwrap();
        let c = &t.cameras[0];
        assert_eq!(
            (c.label.as_str(), c.photo.as_deref(), c.width, c.height),
            ("00000007", Some("images/00000007.jpg"), 3, 2)
        );
        assert!((c.pose.centre() - Vector3::new(1.0, 2.0, 5.0)).norm() < 1e-12);
        // Ours: u0 = W/2 − 0.5 + cx = 2.5 − 0.5 = 2.0; v0 = 1.0 − 0.5 = 0.5.
        assert_eq!((c.terms.f, c.terms.cx, c.terms.cy), (10.0, 2.5 - 0.5 - 1.0, 1.0 - 0.5 - 0.5));
        assert_eq!(t.rendered["00000007"].z, vec![1.0, 0.0, 0.0, 4.0, 5.0, 6.0]);
    }
}
