//! The camera export (plans/fv/formats.md §7.2 row "Cameras and sparse model", §3.8 "Export
//! transform" and row "COLMAP files", §7.5 rows "Camera JSON" and "COLMAP model"; MVP-C12): the
//! oriented cameras of one component in the original-photos mode, as our camera JSON (always)
//! and as a COLMAP text model (only when every calibration maps exactly).
//!
//! # Input
//!
//! [`CameraExport`]: the checked orientation of one component, as the stage adapter reads it
//! from the bound products, with the resolved export transform and the photo path mapping. Its
//! geometry is in the internal frame `b` of the component; the writers apply the transform once,
//! in `f64`.
//!
//! # The camera JSON (`cameras.json`, format `parallaxcraft.cameras`, version 1)
//!
//! One canonical JSON object (RFC 8785: sorted members, no white space). Ids that can pass 2^53
//! are decimal strings. Members:
//!
//! | Member | Content |
//! | --- | --- |
//! | `format`, `version` | `"parallaxcraft.cameras"`, `1` |
//! | `component` | the id of the component local to its orientation product (decimal string), never the project id |
//! | `frame` | `name` (`"model"` in the MVP), `status` (`"scale_not_known"`), `units` (`"model units"`: never metres) |
//! | `transform` | `s`, `q` (3 × 3, row-major), `d`: `x_file = s · q · x_internal + d`; `shift`: the shift that `d` holds (`d` = frame translation − shift) |
//! | `pixels` | `"stored_grid"`: the calibration and every pixel position are in the pixel grid as stored in the file, never turned by the Exif orientation |
//! | `pose` | `"scene_to_camera"`: the 4 × 4 matrix maps file coordinates to the camera frame, `x_camera = R · x_file + t` (x right, y down, z forward) |
//! | `sensors[]` | `sensor` (id), `model` (`"frame"` or `"fisheye"`), `width`, `height`, `terms` (f, cx, cy, k1 to k4, p1 to p4, b1, b2 as they are: the model of `docs/conventions.md`), `max_field_angle` (fisheye only, radians), `valid_region` (`radius` in normalised coordinates, `covers_image`), `colmap_camera_id` (when COLMAP is written) |
//! | `images[]` | `image` (id), `label` (a name for people, not the identity), `path` (the photo relative to the export folder, with `/`), `sensor`, `width`, `height`, `exif_orientation`; an oriented image also has `centre` (file frame), `pose` (4 × 4, row-major, last row 0 0 0 1), `colmap_image_id` (when COLMAP is written); an image that is not oriented has `reason` and no pose |
//!
//! The projection of a point `X` (file frame) to its pixel: `x_camera = R · X + t`, then the
//! model of `docs/conventions.md` named by the sensor's `model`, with its terms. The pixel
//! origin is the centre of the first pixel at (0, 0).
//!
//! # The COLMAP model (text: `cameras.txt`, `images.txt`, `points3D.txt`; or binary: the same
//! names with `.bin`)
//!
//! Written by `craft-colmap` from the mapping of formats §3.8, as text or as binary by the
//! request's [`ColmapEncoding`] (the same content either way):
//!
//! - Frame sensors: `OPENCV` when k3 = 0, else `FULL_OPENCV` with COLMAP's k4, k5, k6 = 0 (they
//!   are the denominator of its rational model, not our k4). The choice is by value: the two give
//!   the same projection when k3 = 0.
//! - Fisheye sensors: `OPENCV_FISHEYE`, whose θ·(1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸) is our
//!   fisheye model, so k1 to k4 map one to one. Only when p1, p2 and b2 are zero (COLMAP's
//!   fisheye has no such terms) and the valid region stays below 90° from the axis (COLMAP takes
//!   θ from X/Z, so it cannot hold a ray at or past 90°); else refused with the reason.
//! - `fx = f + b1`, `fy = f`, principal point `(W/2 + cx, H/2 + cy)` (COLMAP puts the first pixel
//!   centre at (0.5, 0.5); our offsets are from the image centre, so no other half pixel is
//!   added), `k1 k2 k3` one to one, and the tangential pair swapped: COLMAP `p1` = our `p2`,
//!   COLMAP `p2` = our `p1`.
//! - Refused, with the reason, when a term that COLMAP cannot hold (frame: k4, b2, p3, p4;
//!   fisheye: p1, p2, b2) is not zero: the camera JSON is still written. No term is set to zero
//!   and nothing is refitted.
//! - Observations: our pixel + 0.5. Ids: sensors, images, and points are numbered 1, 2, ... in
//!   the order of their ids (checked against the id range of COLMAP, never truncated); the
//!   camera JSON gives the map. Each observation in `images.txt` belongs to a written point, and
//!   each track entry is the index of its observation. Each image has its observation line, also
//!   when it is empty. A point's colour is the one the request gives it ([`ExportPoint::colour`],
//!   its colour in the photos) and its error is the mean reprojection error in pixels by the
//!   written COLMAP model.
//! - Names: the photo path relative to the image root that the request states (the root is in
//!   the result, never in a file: it can hold a user name, D24), or the image label when the
//!   request names images by label. A name that the line cannot hold (white space, outside the
//!   root) or that two images share refuses the COLMAP part with the reason.
//! - Tie points: the request may leave them out ([`CameraExport::points`] empty): then
//!   `points3D.txt` holds no point and `images.txt` no observation.
//! - COLMAP holds no valid region: the result says so, and the camera JSON holds it.
//!
//! # The camera XML (`cameras.xml`, with `format` = `xml`, in place of the COLMAP model)
//!
//! The camera exchange file of the reference app, which its camera import reads (formats §7.1
//! row "Cameras, markers (reference-app exchange)", §3.8 row of its `.psx` and camera XML;
//! pxc-ecju), so that it can continue from our orientation. The schema of its own export (the
//! reference run's file, read with `craft-psx`), written by our own code with `craft-xml`:
//!
//! - `<document version="1.2.0"><chunk>` with `<sensors>`, `<components>` (one, holding every
//!   written camera), `<cameras>` and the chunk `<transform>` (identity, scale 1: the file frame is
//!   the frame of the cameras; the import of the reference app drops it, FX-072, and keeps the
//!   cameras in that frame).
//! - A sensor per calibration, numbered 0, 1, ... in the order of our sensor ids, `type` our
//!   model id (`frame`, `fisheye`), with one `<calibration class="adjusted">`: its terms are ours
//!   one to one (the same model, `docs/conventions.md`: offsets from the image centre, `f` the y
//!   focal length, `p1` with x), zero terms left out. Exact, never refitted: the reason this
//!   format and not Bundler, which has no principal point, no k3 and no tangential terms.
//! - A camera per oriented image, numbered 0, 1, ... in the order of the image ids, `label` the
//!   image label (the import finds the photo by it: our label is the file name without its
//!   extension, as the reference app's), `<transform>` the 4 × 4 camera-to-file matrix in rows
//!   (the inverse of our pose: camera axes x right, y down, z forward, as ours), `<orientation>`
//!   the Exif orientation (the calibration is in the stored grid, as ours). Images with no pose
//!   are not written. Two oriented images with one label refuse the export.
//! - No tie points (the import makes none), no image paths, no covariance, no coordinate system.
//!
//! # Checks
//!
//! [`check_camera_set`] reads the staged files back (the JSON with `serde_json`, the text model
//! with the strict reader of `craft-colmap`) and compares, for every written observation, the
//! projection by the written values with the projection by the pinned product in the internal
//! frame, the transform applied by this crate from the request (never read from the file). A
//! difference above [`PROJECTION_TOLERANCE_PX`] fails the check.

use std::collections::{BTreeMap, BTreeSet};

use craft_colmap::binary::BinaryModel;
use craft_colmap::{CameraModel as ColmapModel, Reconstruction, TextModel};
use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_camera::{Camera, CameraModel as _, FisheyeCamera, FrameCamera};
#[cfg(doc)]
use parallaxcraft_types::sensor::FrameTerm;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{FrameStatus, ImageId, LocalId, Pose, SensorId};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::ExportError;
use crate::ExportTransform;
use crate::encode::StagedFile;

/// The file name of the camera JSON.
pub const CAMERA_JSON: &str = "cameras.json";
/// The file name of the camera XML.
pub const CAMERA_XML: &str = "cameras.xml";
/// The document version of the camera XML: the one the reference app's own export writes.
pub const CAMERA_XML_VERSION: &str = "1.2.0";

/// The file written beside the camera JSON: the COLMAP model (the default) or the camera XML that
/// the reference app imports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraFormat {
    #[default]
    Colmap,
    Xml,
}

impl CameraFormat {
    /// Whether this is COLMAP: the input skips it then, so its bytes stay those of before the XML.
    pub fn is_colmap(&self) -> bool {
        *self == CameraFormat::Colmap
    }
}
/// The format name in the camera JSON.
pub const CAMERA_FORMAT: &str = "parallaxcraft.cameras";
/// The version of the camera JSON.
pub const CAMERA_FORMAT_VERSION: u32 = 1;
/// The largest difference, in pixels, between a projection by the written values and by the
/// pinned product.
pub const PROJECTION_TOLERANCE_PX: f64 = 1e-6;

/// How the COLMAP model is written: text (the default) or binary, the same content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColmapEncoding {
    #[default]
    Text,
    Binary,
}

impl ColmapEncoding {
    /// Whether this is the text encoding: the input skips it then, so its bytes stay those of
    /// the text-only export.
    pub fn is_text(&self) -> bool {
        *self == ColmapEncoding::Text
    }

    /// The three file names, in the order cameras, images, points.
    pub fn files(self) -> [&'static str; 3] {
        match self {
            ColmapEncoding::Text => {
                [craft_colmap::CAMERAS_TXT, craft_colmap::IMAGES_TXT, craft_colmap::POINTS3D_TXT]
            }
            ColmapEncoding::Binary => [
                craft_colmap::binary::CAMERAS_BIN,
                craft_colmap::binary::IMAGES_BIN,
                craft_colmap::binary::POINTS3D_BIN,
            ],
        }
    }
}

/// A calibration of the component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorCalibration {
    pub sensor: SensorId,
    /// The camera model of the terms (absent when frame).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,

    pub width: u32,
    pub height: u32,
    pub terms: FrameTerms,
    /// The radius of the valid region in normalised coordinates.
    pub valid_radius: f64,
    pub covers_image: bool,
}

/// An image of the block, oriented in the component or not.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportImage {
    pub image: ImageId,
    pub label: String,
    pub sensor: SensorId,
    /// The stored grid.
    pub width: u32,
    pub height: u32,
    pub exif_orientation: u16,
    /// The photo relative to the final export folder, with `/`.
    pub path: String,
    /// The COLMAP image name (the photo relative to the stated image root, or the label), or why
    /// the line cannot hold it.
    pub colmap_name: Result<String, String>,
    /// The pose in the internal frame (scene to camera), for an oriented image.
    pub pose: Option<Pose>,
    /// Why the image has no pose in this component.
    pub reason: Option<String>,
}

/// An observation: an image and its pixel in the stored grid (centre of the first pixel at
/// (0, 0)).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub image: ImageId,
    pub pixel: [f64; 2],
}

/// An accepted tie point with the observations of its support set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportPoint {
    pub track: u32,
    /// In the internal frame.
    pub x: [f64; 3],
    /// Its colour in the photos, encoded 8-bit RGB (the COLMAP point colour).
    pub colour: [u8; 3],
    pub observations: Vec<Observation>,
}

/// The input of the camera writers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraExport {
    /// The component, by its id local to the orientation product.
    pub component: LocalId,
    pub frame_status: FrameStatus,
    /// The export frame (`model`).
    pub frame: String,
    pub transform: ExportTransform,
    /// The shift that `transform.shift` (the `d`) holds.
    pub shift: [f64; 3],
    pub sensors: Vec<SensorCalibration>,
    /// Every image of the block that the export lists, by id.
    pub images: Vec<ExportImage>,
    /// By track id.
    pub points: Vec<ExportPoint>,
    /// How the COLMAP model is written.
    #[serde(default, skip_serializing_if = "ColmapEncoding::is_text")]
    pub colmap_encoding: ColmapEncoding,
    /// The file beside the camera JSON.
    #[serde(default, skip_serializing_if = "CameraFormat::is_colmap")]
    pub format: CameraFormat,
}

impl SensorCalibration {
    /// The checked camera of the calibration (a fisheye gets the default maximum field angle,
    /// as in the orientation).
    pub fn camera(&self) -> Result<Camera, ExportError> {
        Camera::new(self.model, self.width, self.height, self.terms)
            .map_err(|err| ExportError::Input(format!("sensor {}: {err}", self.sensor)))
    }
}

/// The export plan: the complete file set, or the refusal of the whole export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraPlan {
    /// Every output name, sorted.
    pub files: Vec<String>,
    /// `None` when the COLMAP model is written or not asked for (`format` = `xml`); else why it
    /// is refused.
    pub colmap_refused: Option<String>,
    /// For the result: what a reader must know.
    pub warnings: Vec<String>,
    /// Usable-content counts.
    pub counts: BTreeMap<String, u64>,
}

/// The COLMAP camera of a calibration by the mapping of formats §3.8, or why it is refused.
pub fn colmap_camera(c: &SensorCalibration) -> Result<(ColmapModel, Vec<f64>), String> {
    let t = &c.terms;
    let (target, cannot_hold): (&str, Vec<(&str, f64)>) = match c.model {
        CameraModelKind::Frame => {
            ("OPENCV and FULL_OPENCV", vec![("k4", t.k4), ("b2", t.b2), ("p3", t.p3), ("p4", t.p4)])
        }
        CameraModelKind::Fisheye => ("OPENCV_FISHEYE", vec![("p1", t.p1), ("p2", t.p2), ("b2", t.b2)]),
    };
    let held: Vec<String> =
        cannot_hold.iter().filter(|(_, v)| *v != 0.0).map(|(n, v)| format!("{n} = {v}")).collect();
    if !held.is_empty() {
        return Err(format!(
            "COLMAP {target} cannot hold the term(s) {} of sensor {}; the export does not set a fitted term to zero or refit it, and the camera JSON holds them",
            held.join(", "),
            c.sensor
        ));
    }
    let (w, h) = (f64::from(c.width), f64::from(c.height));
    let (fx, fy, cx, cy) = (t.f + t.b1, t.f, w / 2.0 + t.cx, h / 2.0 + t.cy);
    match c.model {
        CameraModelKind::Fisheye => {
            let camera = Camera::new(c.model, c.width, c.height, c.terms)
                .map_err(|err| format!("sensor {}: {err}", c.sensor))?;
            if camera.valid_radius() >= std::f64::consts::FRAC_PI_2 {
                return Err(format!(
                    "the valid region of the fisheye sensor {} reaches {:.1}° from the axis; COLMAP OPENCV_FISHEYE takes the angle from X/Z and cannot hold a ray at or past 90°: export the undistorted images (mode undistorted_images), which cover it with virtual views",
                    c.sensor,
                    camera.valid_radius().to_degrees()
                ));
            }
            Ok((ColmapModel::OpencvFisheye, vec![fx, fy, cx, cy, t.k1, t.k2, t.k3, t.k4]))
        }
        CameraModelKind::Frame => {
            // fx, fy, cx, cy, k1, k2, then COLMAP's p1, p2: our tangential pair swapped.
            let mut params = vec![fx, fy, cx, cy, t.k1, t.k2, t.p2, t.p1];
            if t.k3 == 0.0 {
                Ok((ColmapModel::Opencv, params))
            } else {
                params.extend([t.k3, 0.0, 0.0, 0.0]);
                Ok((ColmapModel::FullOpencv, params))
            }
        }
    }
}

/// The exported pose: `R_e = R · Qᵀ`, `C_e = s · Q · C_b + d`, `t_e = −R_e · C_e`.
pub fn exported_pose(pose: &Pose, transform: &ExportTransform) -> (Matrix3<f64>, Vector3<f64>, Vector3<f64>) {
    let q = Matrix3::from_fn(|i, j| transform.rotation[i][j]);
    let r = pose.rotation.to_rotation_matrix().into_inner() * q.transpose();
    let c = Vector3::from(transform.position(pose.centre().into()));
    let t = -(r * c);
    (r, t, c)
}

/// The unit quaternion `(w, x, y, z)` of a rotation, with `w ≥ 0` (one of the two signs, always
/// the same one).
fn quaternion(r: &Matrix3<f64>) -> [f64; 4] {
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r));
    let q = q.quaternion();
    let v = [q.w, q.i, q.j, q.k];
    let first = v.iter().copied().find(|x| *x != 0.0).unwrap_or(1.0);
    if first < 0.0 { v.map(|x| -x) } else { v }
}

fn checked_id<T: TryFrom<usize>>(n: usize, what: &str) -> Result<T, ExportError> {
    T::try_from(n + 1).map_err(|_| ExportError::Refused(format!("COLMAP cannot number {n} {what}")))
}

fn sensor_of(e: &CameraExport, id: SensorId) -> Result<&SensorCalibration, ExportError> {
    e.sensors
        .iter()
        .find(|s| s.sensor == id)
        .ok_or_else(|| ExportError::Input(format!("no calibration of sensor {id}")))
}

/// The written order of the oriented images and of the sensors: by id.
fn oriented(e: &CameraExport) -> Vec<&ExportImage> {
    let mut v: Vec<&ExportImage> = e.images.iter().filter(|i| i.pose.is_some()).collect();
    v.sort_by_key(|i| i.image);
    v
}

fn sorted_sensors(e: &CameraExport) -> Vec<&SensorCalibration> {
    let mut v: Vec<&SensorCalibration> = e.sensors.iter().collect();
    v.sort_by_key(|s| s.sensor);
    v
}

/// The COLMAP model of the export (with the ids of the crate document), or why it is refused.
pub fn colmap_model(e: &CameraExport) -> Result<Result<Reconstruction, String>, ExportError> {
    let mut model = Reconstruction::default();
    let mut camera_ids = BTreeMap::new();
    for (n, s) in sorted_sensors(e).into_iter().enumerate() {
        let (m, params) = match colmap_camera(s) {
            Ok(c) => c,
            Err(reason) => return Ok(Err(reason)),
        };
        let id: u32 = checked_id(n, "cameras")?;
        camera_ids.insert(s.sensor, id);
        model.cameras.push(craft_colmap::Camera { id, model: m, width: s.width, height: s.height, params });
    }
    let mut image_ids = BTreeMap::new();
    let mut names = BTreeMap::new();
    for (n, i) in oriented(e).into_iter().enumerate() {
        let name = match &i.colmap_name {
            Ok(name) if names.contains_key(name) => {
                return Ok(Err(format!(
                    "images {} and {} have the same COLMAP image name {name:?}; name the images by file",
                    names[name], i.image
                )));
            }
            Ok(name) if craft_colmap::name_ok(name) => name.clone(),
            Ok(name) => {
                return Ok(Err(format!(
                    "a COLMAP image name cannot hold the path {name:?} (image {})",
                    i.image
                )));
            }
            Err(reason) => return Ok(Err(reason.clone())),
        };
        names.insert(name.clone(), i.image);
        let Some(pose) = &i.pose else { continue };
        let (r, t, _) = exported_pose(pose, &e.transform);
        let id: u32 = checked_id(n, "images")?;
        image_ids.insert(i.image, (id, model.images.len()));
        let camera_id = *camera_ids
            .get(&i.sensor)
            .ok_or_else(|| ExportError::Input(format!("no calibration of sensor {}", i.sensor)))?;
        model.images.push(craft_colmap::Image {
            id,
            qvec: quaternion(&r),
            tvec: [t.x, t.y, t.z],
            camera_id,
            name,
            points: vec![],
        });
    }
    let mut points: Vec<&ExportPoint> = e.points.iter().collect();
    points.sort_by_key(|p| p.track);
    for (n, p) in points.into_iter().enumerate() {
        let id: u64 = checked_id(n, "points")?;
        let mut track = Vec::new();
        for o in &p.observations {
            let Some(&(image_id, k)) = image_ids.get(&o.image) else {
                return Err(ExportError::Input(format!(
                    "track {} observes image {}, which has no pose",
                    p.track, o.image
                )));
            };
            let Some(image) = model.images.get_mut(k) else { continue };
            let point2d_idx = u32::try_from(image.points.len()).map_err(|_| {
                ExportError::Refused(format!("image {} has too many observations for COLMAP", o.image))
            })?;
            image
                .points
                .push(craft_colmap::Point2D { xy: [o.pixel[0] + 0.5, o.pixel[1] + 0.5], point3d: Some(id) });
            track.push(craft_colmap::TrackElement { image_id, point2d_idx });
        }
        let xyz = e.transform.position(p.x);
        model.points3d.push(craft_colmap::Point3D { id, xyz, rgb: p.colour, error: 0.0, track });
    }
    // The error of each point: the mean reprojection error by the written model.
    let cameras: BTreeMap<u32, &craft_colmap::Camera> = model.cameras.iter().map(|c| (c.id, c)).collect();
    let images: BTreeMap<u32, &craft_colmap::Image> = model.images.iter().map(|i| (i.id, i)).collect();
    let mut errors = Vec::with_capacity(model.points3d.len());
    for p in &model.points3d {
        let mut sum = 0.0;
        for t in &p.track {
            let image = images.get(&t.image_id).copied();
            let observed = image.and_then(|i| i.points.get(t.point2d_idx as usize));
            let projected = image.and_then(|i| {
                let x_cam = rotate(&i.qvec, &p.xyz, &i.tvec);
                cameras.get(&i.camera_id).and_then(|c| c.project(x_cam))
            });
            match (observed, projected) {
                (Some(o), Some(x)) => sum += (x[0] - o.xy[0]).hypot(x[1] - o.xy[1]),
                _ => {
                    return Err(ExportError::Unrepresentable(format!(
                        "point {} is behind a camera of its track",
                        p.id
                    )));
                }
            }
        }
        errors.push(if p.track.is_empty() { 0.0 } else { sum / p.track.len() as f64 });
    }
    for (p, error) in model.points3d.iter_mut().zip(errors) {
        p.error = error;
    }
    Ok(Ok(model))
}

/// `R(q) · x + t` for a COLMAP pose.
fn rotate(q: &[f64; 4], x: &[f64; 3], t: &[f64; 3]) -> [f64; 3] {
    let r = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
    let y = r * Vector3::from(*x) + Vector3::from(*t);
    [y.x, y.y, y.z]
}

fn terms_json(t: &FrameTerms) -> Json {
    json!({
        "f": t.f, "cx": t.cx, "cy": t.cy, "k1": t.k1, "k2": t.k2, "k3": t.k3, "k4": t.k4,
        "p1": t.p1, "p2": t.p2, "p3": t.p3, "p4": t.p4, "b1": t.b1, "b2": t.b2,
    })
}

fn frame_status_text(s: FrameStatus) -> &'static str {
    match s {
        FrameStatus::ScaleNotKnown => "scale_not_known",
        FrameStatus::Scaled => "scaled",
        FrameStatus::Georeferenced => "georeferenced",
    }
}

/// The bytes of the camera JSON. `colmap` says whether the COLMAP model is written, so that the
/// id maps are given only then.
pub fn camera_json(e: &CameraExport, colmap: bool) -> Result<Vec<u8>, ExportError> {
    e.transform.validate_proper()?;
    let camera_ids: BTreeMap<SensorId, usize> =
        sorted_sensors(e).iter().enumerate().map(|(n, s)| (s.sensor, n + 1)).collect();
    let image_ids: BTreeMap<ImageId, usize> =
        oriented(e).iter().enumerate().map(|(n, i)| (i.image, n + 1)).collect();
    let sensors: Vec<Json> = sorted_sensors(e)
        .into_iter()
        .map(|s| {
            let mut v = json!({
                "sensor": s.sensor.to_string(),
                "model": s.model.id(),
                "width": s.width,
                "height": s.height,
                "terms": terms_json(&s.terms),
                "valid_region": { "radius": s.valid_radius, "covers_image": s.covers_image },
            });
            if s.model == CameraModelKind::Fisheye
                && let Some(o) = v.as_object_mut()
            {
                o.insert(
                    "max_field_angle".into(),
                    json!(parallaxcraft_camera::FISHEYE_DEFAULT_MAX_FIELD_ANGLE),
                );
            }
            if colmap && let (Some(id), Some(o)) = (camera_ids.get(&s.sensor), v.as_object_mut()) {
                o.insert("colmap_camera_id".into(), json!(id.to_string()));
            }
            v
        })
        .collect();
    let mut listed: Vec<&ExportImage> = e.images.iter().collect();
    listed.sort_by_key(|i| i.image);
    let mut images = Vec::with_capacity(listed.len());
    for i in listed {
        let mut v = json!({
            "image": i.image.to_string(),
            "label": i.label,
            "path": i.path,
            "sensor": i.sensor.to_string(),
            "width": i.width,
            "height": i.height,
            "exif_orientation": i.exif_orientation,
        });
        let Some(o) = v.as_object_mut() else { continue };
        match (&i.pose, &i.reason) {
            (Some(pose), _) => {
                let (r, t, c) = exported_pose(pose, &e.transform);
                let row = |k: usize| json!([r[(k, 0)], r[(k, 1)], r[(k, 2)], t[k]]);
                o.insert("centre".into(), json!([c.x, c.y, c.z]));
                o.insert("pose".into(), json!([row(0), row(1), row(2), [0.0, 0.0, 0.0, 1.0]]));
                if colmap && let Some(id) = image_ids.get(&i.image) {
                    o.insert("colmap_image_id".into(), json!(id.to_string()));
                }
            }
            (None, Some(reason)) => {
                o.insert("reason".into(), json!(reason));
            }
            (None, None) => {
                return Err(ExportError::Input(format!("image {} has no pose and no reason", i.image)));
            }
        }
        images.push(v);
    }
    let doc = json!({
        "format": CAMERA_FORMAT,
        "version": CAMERA_FORMAT_VERSION,
        "component": e.component.0.to_string(),
        "frame": { "name": e.frame, "status": frame_status_text(e.frame_status), "units": "model units" },
        "transform": { "s": e.transform.scale, "q": e.transform.rotation, "d": e.transform.shift, "shift": e.shift },
        "pixels": "stored_grid",
        "pose": "scene_to_camera",
        "sensors": sensors,
        "images": images,
    });
    crate::json_bytes(&doc)
}

/// The export plan (crate document): checks the input, chooses the file set, and finds a
/// refusal before encoding.
pub fn plan(e: &CameraExport) -> Result<CameraPlan, ExportError> {
    e.transform.validate_proper()?;
    if !e.shift.iter().all(|v| v.is_finite()) {
        return Err(ExportError::Input("the shift is not finite".into()));
    }
    let mut seen = BTreeSet::new();
    for i in &e.images {
        if !seen.insert(i.image) {
            return Err(ExportError::Input(format!("image {} is listed twice", i.image)));
        }
        if i.pose.is_some() {
            let s = sensor_of(e, i.sensor)?;
            if (s.width, s.height) != (i.width, i.height) {
                return Err(ExportError::Input(format!(
                    "image {} is {} × {}, its calibration {} × {}",
                    i.image, i.width, i.height, s.width, s.height
                )));
            }
        }
    }
    for s in &e.sensors {
        s.camera()?;
    }
    let poses = e.images.iter().filter(|i| i.pose.is_some()).count() as u64;
    if poses == 0 {
        return Err(ExportError::Refused("no_valid_solution: the component has no oriented image".into()));
    }
    let observations: u64 = e.points.iter().map(|p| p.observations.len() as u64).sum();
    let xml = e.format == CameraFormat::Xml;
    let colmap_refused = if xml { None } else { colmap_model(e)?.err() };
    let mut files = vec![CAMERA_JSON.to_string()];
    if xml {
        let mut labels = BTreeMap::new();
        for i in oriented(e) {
            if let Some(other) = labels.insert(i.label.as_str(), i.image) {
                return Err(ExportError::Refused(format!(
                    "images {other} and {} have the same label {:?}: the camera XML names a camera by its label",
                    i.image, i.label
                )));
            }
        }
        files.push(CAMERA_XML.to_string());
    } else if colmap_refused.is_none() {
        files.extend(e.colmap_encoding.files().map(String::from));
    }
    files.sort();
    let colmap = !xml && colmap_refused.is_none();
    let mut warnings = vec![
        "the calibration and the pixel positions are in the stored pixel grid: do not turn the photos by their Exif orientation".to_string(),
    ];
    if colmap {
        warnings.push("the COLMAP files hold no valid region; cameras.json holds it".into());
    }
    if xml {
        warnings.push(format!(
            "{CAMERA_XML} holds no valid region, no tie points and no image paths; its cameras are named by label"
        ));
    }
    let turned: Vec<String> =
        e.images.iter().filter(|i| i.exif_orientation != 1).map(|i| i.label.clone()).collect();
    if !turned.is_empty() {
        warnings.push(format!(
            "{} photo(s) have an Exif orientation other than 1 ({}): a viewer that turns them does not match the cameras",
            turned.len(),
            turned.iter().take(5).cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    if let Some(reason) = &colmap_refused {
        warnings.push(format!("COLMAP refused: {reason}"));
    }
    let counts = BTreeMap::from([
        ("images_listed".to_string(), e.images.len() as u64),
        ("poses_written".to_string(), poses),
        ("images_without_pose".to_string(), e.images.len() as u64 - poses),
        ("points".to_string(), if colmap { e.points.len() as u64 } else { 0 }),
        ("observations".to_string(), if colmap { observations } else { 0 }),
    ]);
    Ok(CameraPlan { files, colmap_refused, warnings, counts })
}

/// Encodes one planned file.
pub fn encode(e: &CameraExport, plan: &CameraPlan, name: &str) -> Result<StagedFile, ExportError> {
    if !plan.files.iter().any(|f| f == name) {
        return Err(ExportError::Input(format!("{name} is not a file of the plan")));
    }
    let bytes = if name == CAMERA_JSON {
        camera_json(e, writes_colmap(e, plan))?
    } else if name == CAMERA_XML {
        camera_xml(e)?
    } else {
        let model = colmap_model(e)?.map_err(ExportError::Unrepresentable)?;
        colmap_file(&model, e.colmap_encoding, name)?
    };
    Ok(StagedFile { name: name.to_string(), bytes })
}

/// Whether the plan writes the COLMAP model.
fn writes_colmap(e: &CameraExport, plan: &CameraPlan) -> bool {
    e.format == CameraFormat::Colmap && plan.colmap_refused.is_none()
}

/// A number of the camera XML: the shortest decimal that reads back as the same `f64`.
fn dec(v: f64) -> String {
    format!("{v}")
}

fn dec_list(v: &[f64]) -> String {
    v.iter().map(|x| dec(*x)).collect::<Vec<_>>().join(" ")
}

/// The calibration terms in the order of the camera XML.
fn xml_terms(t: &FrameTerms) -> [(&'static str, f64); 13] {
    [
        ("f", t.f),
        ("cx", t.cx),
        ("cy", t.cy),
        ("b1", t.b1),
        ("b2", t.b2),
        ("k1", t.k1),
        ("k2", t.k2),
        ("k3", t.k3),
        ("k4", t.k4),
        ("p1", t.p1),
        ("p2", t.p2),
        ("p3", t.p3),
        ("p4", t.p4),
    ]
}

fn identity_similarity() -> craft_xml::El {
    use craft_xml::El;
    El::new("transform")
        .with_child(El::new("rotation").with_text("1 0 0 0 1 0 0 0 1"))
        .with_child(El::new("translation").with_text("0 0 0"))
        .with_child(El::new("scale").with_text("1"))
}

/// The bytes of the camera XML (crate document, "The camera XML").
pub fn camera_xml(e: &CameraExport) -> Result<Vec<u8>, ExportError> {
    use craft_xml::El;
    e.transform.validate_proper()?;
    let mut sensor_ids = BTreeMap::new();
    let sensors = sorted_sensors(e);
    let mut sensors_el = El::new("sensors").with_attr("next_id", sensors.len());
    for (n, s) in sensors.into_iter().enumerate() {
        sensor_ids.insert(s.sensor, n);
        let resolution = || El::new("resolution").with_attr("width", s.width).with_attr("height", s.height);
        let mut calibration = El::new("calibration")
            .with_attr("type", s.model.id())
            .with_attr("class", "adjusted")
            .with_child(resolution());
        for (name, v) in xml_terms(&s.terms) {
            if !v.is_finite() {
                return Err(ExportError::Input(format!("sensor {}: {name} is not finite", s.sensor)));
            }
            if name == "f" || v != 0.0 {
                calibration.push(El::new(name).with_text(dec(v)));
            }
        }
        sensors_el.push(
            El::new("sensor")
                .with_attr("id", n)
                .with_attr("label", format!("sensor {}", s.sensor))
                .with_attr("type", s.model.id())
                .with_child(resolution())
                .with_child(calibration),
        );
    }
    let oriented = oriented(e);
    let mut cameras_el =
        El::new("cameras").with_attr("next_id", oriented.len()).with_attr("next_group_id", 0);
    for (n, i) in oriented.iter().enumerate() {
        let Some(pose) = &i.pose else { continue };
        let sensor = sensor_ids
            .get(&i.sensor)
            .ok_or_else(|| ExportError::Input(format!("no calibration of sensor {}", i.sensor)))?;
        // Camera to file: x_file = Rᵀ · x_camera + C.
        let (r, _, c) = exported_pose(pose, &e.transform);
        let m = [
            r[(0, 0)],
            r[(1, 0)],
            r[(2, 0)],
            c.x,
            r[(0, 1)],
            r[(1, 1)],
            r[(2, 1)],
            c.y,
            r[(0, 2)],
            r[(1, 2)],
            r[(2, 2)],
            c.z,
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        if !m.iter().all(|v| v.is_finite()) {
            return Err(ExportError::Input(format!("image {} has a pose that is not finite", i.image)));
        }
        cameras_el.push(
            El::new("camera")
                .with_attr("id", n)
                .with_attr("sensor_id", sensor)
                .with_attr("component_id", 0)
                .with_attr("label", &i.label)
                .with_child(El::new("transform").with_text(dec_list(&m)))
                .with_child(El::new("orientation").with_text(i.exif_orientation.to_string())),
        );
    }
    let ids = (0..oriented.len()).map(|n| n.to_string()).collect::<Vec<_>>().join(" ");
    let component = El::new("component")
        .with_attr("id", 0)
        .with_attr("label", format!("component {}", e.component.0))
        .with_child(identity_similarity())
        .with_child(El::new("partition").with_child(El::new("camera_ids").with_text(ids)));
    let chunk = El::new("chunk")
        .with_attr("label", format!("component {}", e.component.0))
        .with_attr("enabled", "true")
        .with_child(sensors_el)
        .with_child(
            El::new("components").with_attr("next_id", 1).with_attr("active_id", 0).with_child(component),
        )
        .with_child(cameras_el)
        .with_child(identity_similarity());
    let doc = El::new("document").with_attr("version", CAMERA_XML_VERSION).with_child(chunk);
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    doc.write_xml_pretty(&mut out, "  ");
    out.push('\n');
    Ok(out.into_bytes())
}

/// The check of the camera XML: read back with `craft-psx`, every oriented image is a camera of
/// its label with the exact calibration of its sensor, its pose, and its Exif orientation, and
/// every written observation projects as by the product.
fn check_camera_xml(
    bytes: &[u8],
    e: &CameraExport,
    expected: &[(ImageId, [f64; 2], [f64; 3])],
) -> Result<(), ExportError> {
    let at = |msg: String| ExportError::CheckFailed(format!("{CAMERA_XML}: {msg}"));
    let chunk = craft_psx::parse_chunk(bytes).map_err(|err| at(err.to_string()))?;
    let identity = |t: &craft_psx::Similarity| {
        t.rotation == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            && t.translation == [0.0; 3]
            && t.scale == 1.0
    };
    if !chunk.transform.as_ref().is_some_and(identity) {
        return Err(at("the chunk transform is not the identity".into()));
    }
    let oriented = oriented(e);
    if chunk.cameras.len() != oriented.len() {
        return Err(at(format!("{} cameras, {} oriented images", chunk.cameras.len(), oriented.len())));
    }
    let by_label: BTreeMap<&str, &craft_psx::Camera> =
        chunk.cameras.iter().map(|c| (c.label.as_str(), c)).collect();
    let mut poses: BTreeMap<ImageId, (Matrix3<f64>, Vector3<f64>, Camera)> = BTreeMap::new();
    for i in oriented {
        let (Some(k), Some(pose)) = (by_label.get(i.label.as_str()), &i.pose) else {
            return Err(at(format!("no camera has the label {:?} of image {}", i.label, i.image)));
        };
        let ours = sensor_of(e, i.sensor)?;
        let sensor = chunk.sensor(k.sensor_id).ok_or_else(|| at(format!("camera {}: no sensor", k.id)))?;
        let cal =
            sensor.calibration.as_ref().ok_or_else(|| at(format!("sensor {}: no calibration", sensor.id)))?;
        let terms = FrameTerms {
            f: cal.term("f"),
            cx: cal.term("cx"),
            cy: cal.term("cy"),
            k1: cal.term("k1"),
            k2: cal.term("k2"),
            k3: cal.term("k3"),
            k4: cal.term("k4"),
            p1: cal.term("p1"),
            p2: cal.term("p2"),
            p3: cal.term("p3"),
            p4: cal.term("p4"),
            b1: cal.term("b1"),
            b2: cal.term("b2"),
        };
        let same = sensor.kind == ours.model.id()
            && cal.kind == ours.model.id()
            && (sensor.width, sensor.height, cal.width, cal.height)
                == (ours.width, ours.height, ours.width, ours.height)
            && terms == ours.terms;
        if !same {
            return Err(at(format!(
                "image {}: the calibration is not that of sensor {}",
                i.image, ours.sensor
            )));
        }
        if k.orientation != Some(u32::from(i.exif_orientation)) {
            return Err(at(format!("image {}: the Exif orientation is {:?}", i.image, k.orientation)));
        }
        let Some(m) = k.transform else { return Err(at(format!("image {}: no transform", i.image))) };
        let rt = Matrix3::new(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
        let c = Vector3::new(m[3], m[7], m[11]);
        let (r, _, centre) = exported_pose(pose, &e.transform);
        let scale = centre.norm().max(1.0);
        if m[12..] != [0.0, 0.0, 0.0, 1.0]
            || (rt.transpose() - r).amax() > 1e-12
            || (c - centre).amax() > 1e-12 * scale
        {
            return Err(at(format!("image {}: the transform is not its pose", i.image)));
        }
        let camera = Camera::new(ours.model, sensor.width, sensor.height, terms)
            .map_err(|err| at(format!("sensor {}: {err}", sensor.id)))?;
        poses.insert(i.image, (rt.transpose(), c, camera));
    }
    for (image, px, xf) in expected {
        let Some((r, c, camera)) = poses.get(image) else {
            return Err(at(format!("image {image} has no camera")));
        };
        let got = camera.project(&(r * (Vector3::from(*xf) - c))).valid_pixel().map(|p| [p.x, p.y]);
        if !got.is_some_and(|g| close(g, *px)) {
            return Err(at(format!("image {image} projects a point to {got:?}, the product to {px:?}")));
        }
    }
    Ok(())
}

/// One file of a COLMAP model in its encoding (by its name, [`ColmapEncoding::files`]).
pub fn colmap_file(
    model: &Reconstruction,
    encoding: ColmapEncoding,
    name: &str,
) -> Result<Vec<u8>, ExportError> {
    let [cameras_name, images_name, _] = encoding.files();
    let unrepresentable = |err: craft_colmap::WriteError| ExportError::Unrepresentable(err.0);
    Ok(match encoding {
        ColmapEncoding::Text => {
            let TextModel { cameras, images, points3d } =
                craft_colmap::write_text(model).map_err(unrepresentable)?;
            if name == cameras_name {
                cameras
            } else if name == images_name {
                images
            } else {
                points3d
            }
            .into_bytes()
        }
        ColmapEncoding::Binary => {
            let BinaryModel { cameras, images, points3d } =
                craft_colmap::binary::write_binary(model).map_err(unrepresentable)?;
            if name == cameras_name {
                cameras
            } else if name == images_name {
                images
            } else {
                points3d
            }
        }
    })
}

/// Reads a staged COLMAP model back with the strict reader of its encoding.
pub fn read_colmap(files: &[StagedFile], encoding: ColmapEncoding) -> Result<Reconstruction, ExportError> {
    let [c, i, p] = encoding.files();
    let file = |name: &str| -> Result<&[u8], ExportError> {
        files
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.bytes.as_slice())
            .ok_or_else(|| ExportError::CheckFailed(format!("{name} is missing")))
    };
    let limits = craft_colmap::ReadLimits::default();
    match encoding {
        ColmapEncoding::Text => {
            let text = |name: &str| {
                std::str::from_utf8(file(name)?)
                    .map_err(|_| ExportError::CheckFailed(format!("{name} is not UTF-8")))
            };
            craft_colmap::read_text(text(c)?, text(i)?, text(p)?, &limits)
        }
        ColmapEncoding::Binary => craft_colmap::binary::read_binary(file(c)?, file(i)?, file(p)?, &limits),
    }
    .map_err(|err| ExportError::CheckFailed(err.0))
}

fn fail<T>(msg: String) -> Result<T, ExportError> {
    Err(ExportError::CheckFailed(msg))
}

/// The pixel of an internal-frame point by the pinned product.
fn product_pixel(camera: &Camera, pose: &Pose, x: [f64; 3]) -> Option<[f64; 2]> {
    let p = camera.project(&pose.scene_to_camera(&Vector3::from(x))).valid_pixel()?;
    Some([p.x, p.y])
}

fn close(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= PROJECTION_TOLERANCE_PX && (a[1] - b[1]).abs() <= PROJECTION_TOLERANCE_PX
}

fn num(v: &Json) -> Option<f64> {
    v.as_f64()
}

/// The terms of a sensor entry of the camera JSON.
fn read_terms(v: &Json) -> Option<FrameTerms> {
    let t = v.get("terms")?;
    let g = |k: &str| t.get(k).and_then(num);
    Some(FrameTerms {
        f: g("f")?,
        cx: g("cx")?,
        cy: g("cy")?,
        k1: g("k1")?,
        k2: g("k2")?,
        k3: g("k3")?,
        k4: g("k4")?,
        p1: g("p1")?,
        p2: g("p2")?,
        p3: g("p3")?,
        p4: g("p4")?,
        b1: g("b1")?,
        b2: g("b2")?,
    })
}

/// `[R | t]` of a 4 × 4 pose of the camera JSON.
fn read_pose(v: &Json) -> Option<(Matrix3<f64>, Vector3<f64>)> {
    let rows = v.as_array()?;
    let at = |i: usize, j: usize| rows.get(i).and_then(|r| r.get(j)).and_then(num);
    let r = Matrix3::new(
        at(0, 0)?,
        at(0, 1)?,
        at(0, 2)?,
        at(1, 0)?,
        at(1, 1)?,
        at(1, 2)?,
        at(2, 0)?,
        at(2, 1)?,
        at(2, 2)?,
    );
    let last = [at(3, 0)?, at(3, 1)?, at(3, 2)?, at(3, 3)?];
    (last == [0.0, 0.0, 0.0, 1.0]).then_some((r, Vector3::new(at(0, 3)?, at(1, 3)?, at(2, 3)?)))
}

/// The export check of a staged camera set (crate document, "Checks"). Gives the counts of the
/// result.
pub fn check_camera_set(
    files: &[StagedFile],
    e: &CameraExport,
    plan: &CameraPlan,
) -> Result<BTreeMap<String, u64>, ExportError> {
    let staged: BTreeSet<&str> = files.iter().map(|f| f.name.as_str()).collect();
    let planned: BTreeSet<&str> = plan.files.iter().map(String::as_str).collect();
    if staged.len() != files.len() || staged != planned {
        return fail(format!("the staged files {staged:?} are not the planned files {planned:?}"));
    }
    let get = |name: &str| files.iter().find(|f| f.name == name).map(|f| f.bytes.as_slice());
    let models: BTreeMap<SensorId, Camera> =
        e.sensors.iter().map(|s| s.camera().map(|c| (s.sensor, c))).collect::<Result<_, _>>()?;
    let images: BTreeMap<ImageId, &ExportImage> = e.images.iter().map(|i| (i.image, i)).collect();
    // Every written observation: its image, its pixel by the product, and the point in the file frame.
    let mut expected: Vec<(ImageId, [f64; 2], [f64; 3])> = Vec::new();
    for p in &e.points {
        for o in &p.observations {
            let image = images.get(&o.image).copied();
            let (Some(image), Some(model)) = (image, image.and_then(|i| models.get(&i.sensor))) else {
                return fail(format!("track {} observes image {}, which is not exported", p.track, o.image));
            };
            let Some(pose) = &image.pose else {
                return fail(format!("track {} observes image {}, which has no pose", p.track, o.image));
            };
            let Some(px) = product_pixel(model, pose, p.x) else {
                return fail(format!("track {} has no projection in image {}", p.track, o.image));
            };
            expected.push((o.image, px, e.transform.position(p.x)));
        }
    }

    // The camera JSON, read with an independent JSON reader.
    let Some(bytes) = get(CAMERA_JSON) else { return fail(format!("{CAMERA_JSON} is missing")) };
    let doc: Json = serde_json::from_slice(bytes)
        .map_err(|err| ExportError::CheckFailed(format!("{CAMERA_JSON}: {err}")))?;
    let mut json_sensors = BTreeMap::new();
    for s in doc.get("sensors").and_then(Json::as_array).into_iter().flatten() {
        let (Some(id), Some(terms)) = (s.get("sensor").and_then(Json::as_str), read_terms(s)) else {
            return fail(format!("{CAMERA_JSON}: a sensor entry is not complete"));
        };
        let w = s.get("width").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok());
        let h = s.get("height").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok());
        let (Some(w), Some(h)) = (w, h) else {
            return fail(format!("{CAMERA_JSON}: sensor {id} has no size"));
        };
        let at = |err: parallaxcraft_camera::CalibrationError| {
            ExportError::CheckFailed(format!("{CAMERA_JSON}: sensor {id}: {err}"))
        };
        let camera: Camera = match s.get("model").and_then(Json::as_str) {
            Some("frame") => FrameCamera::new(w, h, terms).map_err(at)?.into(),
            Some("fisheye") => {
                let Some(angle) = s.get("max_field_angle").and_then(num) else {
                    return fail(format!("{CAMERA_JSON}: the fisheye sensor {id} has no max_field_angle"));
                };
                FisheyeCamera::new(w, h, terms, angle).map_err(at)?.into()
            }
            other => return fail(format!("{CAMERA_JSON}: sensor {id} has the model {other:?}")),
        };
        json_sensors.insert(id.to_string(), camera);
    }
    let mut json_poses = BTreeMap::new();
    let listed = doc.get("images").and_then(Json::as_array).map_or(0, Vec::len);
    if listed != e.images.len() {
        return fail(format!("{CAMERA_JSON} lists {listed} images, the export {}", e.images.len()));
    }
    for v in doc.get("images").and_then(Json::as_array).into_iter().flatten() {
        let id = v.get("image").and_then(Json::as_str).and_then(|s| s.parse::<ImageId>().ok());
        let Some(image) = id.and_then(|id| images.get(&id).copied()) else {
            return fail(format!("{CAMERA_JSON}: an image entry names no exported image"));
        };
        if v.get("path").and_then(Json::as_str) != Some(image.path.as_str()) {
            return fail(format!(
                "{CAMERA_JSON}: image {} has a path that is not its mapped photo",
                image.image
            ));
        }
        match (image.pose.is_some(), v.get("pose")) {
            (true, Some(pose)) => {
                let Some(pose) = read_pose(pose) else {
                    return fail(format!("{CAMERA_JSON}: image {} has no valid 4 × 4 pose", image.image));
                };
                json_poses.insert(image.image, pose);
            }
            (false, None) if v.get("reason").and_then(Json::as_str).is_some() => {}
            _ => return fail(format!("{CAMERA_JSON}: image {} has the wrong pose state", image.image)),
        }
    }
    for (image, px, xf) in &expected {
        let sensor = images.get(image).map(|i| i.sensor.to_string()).unwrap_or_default();
        let (Some((r, t)), Some(camera)) = (json_poses.get(image), json_sensors.get(&sensor)) else {
            return fail(format!("{CAMERA_JSON}: image {image} has no pose or calibration"));
        };
        let x_cam = r * Vector3::from(*xf) + t;
        let got = camera.project(&x_cam).valid_pixel().map(|p| [p.x, p.y]);
        if !got.is_some_and(|g| close(g, *px)) {
            return fail(format!(
                "{CAMERA_JSON}: image {image} projects a point to {got:?}, the product to {px:?}"
            ));
        }
    }

    // The camera XML, read back with the reader of the reference app's files.
    if e.format == CameraFormat::Xml {
        let Some(bytes) = get(CAMERA_XML) else { return fail(format!("{CAMERA_XML} is missing")) };
        check_camera_xml(bytes, e, &expected)?;
    }

    // The COLMAP model, read back with the strict reader of its encoding.
    if writes_colmap(e, plan) {
        let model = read_colmap(files, e.colmap_encoding)?;
        let cameras: BTreeMap<u32, &craft_colmap::Camera> = model.cameras.iter().map(|c| (c.id, c)).collect();
        let by_name: BTreeMap<&str, &craft_colmap::Image> =
            model.images.iter().map(|i| (i.name.as_str(), i)).collect();
        let oriented = oriented(e);
        if model.images.len() != oriented.len() || model.points3d.len() != e.points.len() {
            return fail("the COLMAP model does not have the exported images and points".into());
        }
        let mut cursor: BTreeMap<ImageId, usize> = BTreeMap::new();
        let mut points = e.points.iter().collect::<Vec<_>>();
        points.sort_by_key(|p| p.track);
        for (p, written) in points.into_iter().zip(&model.points3d) {
            if written.rgb != p.colour {
                return fail(format!(
                    "COLMAP point {} has the colour {:?}, track {} {:?}",
                    written.id, written.rgb, p.track, p.colour
                ));
            }
            for o in &p.observations {
                let name = images.get(&o.image).and_then(|i| i.colmap_name.as_ref().ok());
                let Some(ci) = name.and_then(|n| by_name.get(n.as_str()).copied()) else {
                    return fail(format!("images.txt has no line for image {}", o.image));
                };
                let k = cursor.entry(o.image).or_insert(0);
                let written = ci.points.get(*k).map(|w| w.xy);
                *k += 1;
                let xf = e.transform.position(p.x);
                let projected =
                    cameras.get(&ci.camera_id).and_then(|c| c.project(rotate(&ci.qvec, &xf, &ci.tvec)));
                let product = images
                    .get(&o.image)
                    .and_then(|i| Some((models.get(&i.sensor)?, i.pose.as_ref()?)))
                    .and_then(|(m, pose)| product_pixel(m, pose, p.x))
                    .map(|q| [q[0] + 0.5, q[1] + 0.5]);
                let observed = [o.pixel[0] + 0.5, o.pixel[1] + 0.5];
                let ok = matches!((written, projected, product), (Some(w), Some(x), Some(q)) if close(w, observed) && close(x, q));
                if !ok {
                    return fail(format!(
                        "COLMAP image {}: observation {written:?} (expected {observed:?}), projection {projected:?} (product {product:?})",
                        o.image
                    ));
                }
            }
        }
    }
    Ok(plan.counts.clone())
}

/// A path as the export compares it: an optional drive (`C:`) and its parts, from an absolute
/// path with `/` or `\`. `None` for a relative path or one with `.` or `..`.
fn parts(path: &str) -> Option<(Option<String>, Vec<&str>)> {
    let (drive, rest) = match path.as_bytes() {
        [d, b':', b'/' | b'\\', ..] if d.is_ascii_alphabetic() => {
            (Some(path[..2].to_ascii_uppercase()), &path[3..])
        }
        [b'/', ..] => (None, &path[1..]),
        _ => return None,
    };
    let parts: Vec<&str> = rest.split(['/', '\\']).filter(|p| !p.is_empty()).collect();
    if parts.iter().any(|p| *p == "." || *p == "..") {
        return None;
    }
    Some((drive, parts))
}

/// The path of `file` relative to the folder `from`, with `/`, both absolute. Refused, with the
/// reason, when no relative path exists (another drive on Windows).
pub fn relative_path(from: &str, file: &str) -> Result<String, String> {
    let (Some((fd, fp)), Some((td, tp))) = (parts(from), parts(file)) else {
        return Err(format!("{file:?} or {from:?} is not an absolute path without . or .."));
    };
    if fd != td {
        return Err(format!(
            "no relative path leads from {from:?} to {file:?}: they are on different drives"
        ));
    }
    let common = fp.iter().zip(&tp).take_while(|(a, b)| a == b).count();
    if common == tp.len() {
        return Err(format!("{file:?} is not a file under the export folder's root"));
    }
    let mut out: Vec<&str> = std::iter::repeat_n("..", fp.len() - common).collect();
    out.extend(&tp[common..]);
    Ok(out.join("/"))
}

/// The path of `file` under the image root `root`, with `/`, or why COLMAP cannot name it (it
/// is not under the root).
pub fn path_under(root: &str, file: &str) -> Result<String, String> {
    let rel = relative_path(root, file)?;
    if rel.split('/').any(|p| p == "..") {
        return Err(format!(
            "the photo {file:?} is not under the COLMAP image root; give another image root"
        ));
    }
    Ok(rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Our p1 goes with x in (r² + 2x²); COLMAP's p2 does: the pair is swapped (sparse §5.1,
    /// FE-026).
    #[test]
    fn the_tangential_pair_is_swapped() -> Result<(), String> {
        let terms = FrameTerms { p1: 0.003, p2: -0.007, ..FrameTerms::pinhole(100.0) };
        let c = SensorCalibration {
            sensor: SensorId(1),
            model: Default::default(),
            width: 40,
            height: 30,
            terms,
            valid_radius: 1.0,
            covers_image: true,
        };
        let (_, params) = colmap_camera(&c)?;
        assert_eq!((params[6], params[7]), (-0.007, 0.003));
        Ok(())
    }

    #[test]
    fn relative_paths_and_drives() {
        assert_eq!(relative_path("/a/out/x", "/a/photos/1.jpg").as_deref(), Ok("../../photos/1.jpg"));
        assert_eq!(relative_path("/a", "/a/p/1.jpg").as_deref(), Ok("p/1.jpg"));
        assert!(relative_path("D:/out", "C:/photos/1.jpg").is_err(), "another drive");
        assert_eq!(relative_path("C:\\out", "c:\\photos\\1.jpg").as_deref(), Ok("../photos/1.jpg"));
        assert!(path_under("/a/photos", "/a/other/1.jpg").is_err());
        assert!(relative_path("/a/../b", "/a/1.jpg").is_err());
    }
}
