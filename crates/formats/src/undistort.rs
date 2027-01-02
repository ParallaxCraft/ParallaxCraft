//! The camera export in the undistorted-images mode (plans/fv/formats.md §7.2 row "Cameras and
//! sparse model", rules "Written camera images carry their camera", "Undistorted export"; D19;
//! M1-08): every oriented photo written again as one pinhole image, or as virtual pinhole views
//! when one pinhole cannot hold it, with a COLMAP model of the written images and a side file
//! that maps every written view to its photo. The resampling is not here (formats §7.6: the
//! export adapter calls the resampler of `parallaxcraft-image`); this module has the model, the
//! remapped observations, the side file, and the checks.
//!
//! # Written views
//!
//! [`WrittenView`]: one image file and its mask file, with its pinhole camera (frame model with
//! `f`, `cx`, `cy`, `b1` only) and the rotation `A` from the physical camera frame to the view
//! frame. A view keeps the physical camera centre: `R_v = A · R_e`, `t_v = A · t_e`. The views
//! come from `parallaxcraft-camera` (`undistorted_pinhole`, `virtual_views`), never from here.
//! File names: `<label>.<ext>` for the one pinhole of a photo, `<label>_<face>_<tile>.<ext>` for a
//! virtual view, the label reduced to `[A-Za-z0-9._-]` (other characters become `_`); a name
//! that two photos would share, also in another case, is refused in the plan. The mask of
//! `<name>.<ext>` is `<name>.mask.png`: 8-bit grey, [`MASK_VALID`] where the written pixel is
//! valid, 0 elsewhere.
//!
//! # Observations
//!
//! Each observation (stored grid of its photo) is back-projected through the full physical
//! calibration and goes to exactly one view: of the views where its ray lands in the raster in
//! the written area (a valid mask pixel among the four around the position, the rule of the
//! coverage), the one whose optical axis makes the smallest angle with the ray, a tie broken by
//! the view order. An observation with no such view is removed and counted
//! (`observations_outside_views`; one past the valid region of the calibration:
//! `observations_outside_region`). A track that keeps observations of
//! fewer than two physical photos is not written, and is counted (`tracks_one_photo`, with its
//! observations in `observations_of_dropped_tracks`); views of one photo never count as two
//! photos. Indices and track references are built again from the written observations.
//!
//! # The COLMAP model
//!
//! One `PINHOLE` camera per written view (`fx = f + b1`, `fy = f`, principal point
//! `(W/2 + cx, H/2 + cy)`), one image per written view, named by its file, in the order of the
//! photos (by id) and their views; ids 1, 2, ...; observations: the view pixel + 0.5. A point's
//! colour is the one the request gives it, also when some of its observations are not written,
//! and its error is its mean reprojection error by the written model.
//!
//! # The side file (`views.json`, format `parallaxcraft.views`, version 1)
//!
//! Canonical JSON. For each photo: `image`, `label`, `content` (the pinned content hash), `path`
//! (the photo relative to the export folder), `sensor`, `width`, `height` (stored grid), `pose`
//! and `centre` (file frame, as the camera JSON), and its `views`: `colmap_image_id`, `name`,
//! `mask`, `face`, `tile`, `width`, `height`, `terms` (f, cx, cy, b1), `rotation` (`A`, row-major).
//! For each sensor its full native calibration (`model`, `terms`, `max_field_angle` of a fisheye,
//! `valid_region`). Photos that are not written are listed with their reason. COLMAP cannot hold
//! the map from views to photos: a program that ignores this file can count the views of one
//! photo as different photos (the result warns).
//!
//! # Coverage
//!
//! [`coverage`] starts from the usable source region, never from the views or the observations:
//! each usable source pixel centre is back-projected, and it is covered when its ray lands in
//! the raster of a written view with a valid mask pixel among the (up to) four pixels around its
//! position (the bilinear neighbourhood the resampler reads). It counts usable pixels, pixels
//! outside the valid region of the calibration, pixels whose 3 × 3 neighbourhood leaves the raster
//! or the usable region (lost to the resampling support), covered and uncovered ones. It keeps no
//! image: the caller gives the masks as functions.

use std::collections::{BTreeMap, BTreeSet};

use craft_colmap::Reconstruction;
use nalgebra::{Matrix3, Rotation3, Vector2, Vector3};
use parallaxcraft_camera::pinhole::Pixels;
use parallaxcraft_camera::{
    Camera, CameraModel as _, Extent, FrameCamera, PinholeOutcome, PinholeRequest, PinholeView,
    PrincipalPoint, ViewRequest, undistorted_pinhole, virtual_views,
};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{ContentHash, FrameStatus, ImageId, LocalId, Pose, SensorId};
use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::camera::{
    ColmapEncoding, ExportPoint, SensorCalibration, colmap_file, exported_pose, read_colmap,
};
use crate::encode::StagedFile;
use crate::plan::{BigTiff, FileFormat, TiffCompression, TiffLayout, TiffOptions};
use crate::{ExportError, ExportTransform};

/// The side file.
pub const VIEWS_JSON: &str = "views.json";
/// Its format name and version.
pub const VIEWS_FORMAT: &str = "parallaxcraft.views";
pub const VIEWS_FORMAT_VERSION: u32 = 1;
/// The mask value of a valid written pixel.
pub const MASK_VALID: u8 = 255;
/// The largest difference, in pixels, between a written value and the value from the product.
pub const TOLERANCE_PX: f64 = 1e-6;

/// The file format of the written images.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFileFormat {
    /// Lossless, with the valid area in alpha.
    #[default]
    Png,
    /// Lossy at the stated quality, no alpha.
    Jpeg,
    /// Deflate with the horizontal predictor, tiled, the valid area in alpha.
    Tiff,
}

impl ImageFileFormat {
    pub fn ext(self) -> &'static str {
        match self {
            ImageFileFormat::Png => "png",
            ImageFileFormat::Jpeg => "jpg",
            ImageFileFormat::Tiff => "tif",
        }
    }
}

/// Full coverage (the default) or one cropped view per photo.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewsMode {
    #[default]
    Cover,
    OneCropped,
}

/// One written image of a photo.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WrittenView {
    pub name: String,
    pub mask: String,
    /// `pinhole` for the one pinhole of a photo, else the face of the virtual view.
    pub face: String,
    pub tile: u16,
    pub width: u32,
    pub height: u32,
    /// `f`, `cx`, `cy`, `b1`; every other term 0.
    pub terms: FrameTerms,
    /// `A`, row-major: from the physical camera frame to the view frame.
    pub rotation: [[f64; 3]; 3],
}

impl WrittenView {
    /// The checked view camera and rotation.
    pub fn view(&self) -> Result<PinholeView, ExportError> {
        let camera = FrameCamera::new(self.width, self.height, self.terms)
            .map_err(|e| ExportError::Input(format!("view {}: {e}", self.name)))?;
        let m = Matrix3::from_fn(|i, j| self.rotation[i][j]);
        Ok(PinholeView { camera, rotation: Rotation3::from_matrix_unchecked(m) })
    }
}

/// A photo with its pose and its written views.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalImage {
    pub image: ImageId,
    pub label: String,
    pub sensor: SensorId,
    pub width: u32,
    pub height: u32,
    pub content: ContentHash,
    /// The photo relative to the final export folder, with `/`.
    pub path: String,
    /// The pose in the internal frame.
    pub pose: Pose,
    pub views: Vec<WrittenView>,
}

/// A photo of the block with no written image, and why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotWritten {
    pub image: ImageId,
    pub label: String,
    pub reason: String,
}

/// The input of the undistorted export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UndistortedExport {
    pub component: LocalId,
    pub frame_status: FrameStatus,
    pub frame: String,
    pub transform: ExportTransform,
    pub shift: [f64; 3],
    pub sensors: Vec<SensorCalibration>,
    /// By id.
    pub images: Vec<PhysicalImage>,
    pub not_written: Vec<NotWritten>,
    /// Observations in the stored grid of the photos.
    pub points: Vec<ExportPoint>,
    pub colmap_encoding: ColmapEncoding,
    pub image_format: ImageFileFormat,
    pub jpeg_quality: u8,
    pub views: ViewsMode,
}

/// The label as a file name stem: `[A-Za-z0-9._-]`, other characters `_`.
pub fn stem(label: &str) -> String {
    let s: String =
        label.chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
    if s.is_empty() || s.starts_with('.') { format!("_{s}") } else { s }
}

/// The file stems of the photos: [`stem`] of each label, and `<stem>_<image id>` for every
/// photo whose stem another photo shares (ASCII case folded: one name on every file system).
pub fn stems(photos: &[(ImageId, &str)]) -> Vec<String> {
    let base: Vec<String> = photos.iter().map(|(_, l)| stem(l)).collect();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for b in &base {
        *seen.entry(b.to_ascii_lowercase()).or_default() += 1;
    }
    base.into_iter()
        .zip(photos)
        .map(|(b, (id, _))| if seen[&b.to_ascii_lowercase()] > 1 { format!("{b}_{id}") } else { b })
        .collect()
}

/// The image and mask names of a view of the photo with the file stem `stem`.
pub fn view_names(
    stem: &str,
    face: &str,
    tile: u16,
    single: bool,
    format: ImageFileFormat,
) -> (String, String) {
    let base = if single { stem.to_string() } else { format!("{stem}_{face}_{tile}") };
    (format!("{base}.{}", format.ext()), format!("{base}.mask.png"))
}

/// The most pixels of one cover pinhole, as a multiple of the photo's.
pub const COVER_PIXEL_FACTOR: u64 = 4;
/// The overlap of neighbouring virtual views, degrees.
pub const VIEW_OVERLAP_DEG: f64 = 2.0;
/// The largest step of the usable samples of the view geometry, pixels.
pub const VIEW_STRIDE: u32 = 16;

/// The step of the usable samples of a photo: [`VIEW_STRIDE`] for a photo of 1024 pixels or more
/// on its short side, less for a smaller one (at least 64 samples per side), because the
/// views are widened by `stride + 1` source pixels.
pub fn view_stride(width: u32, height: u32) -> u32 {
    (width.min(height) / 64).clamp(1, VIEW_STRIDE)
}
/// The most virtual views of one photo.
pub const MAX_VIEWS: usize = 96;

/// The view settings of the mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewSettings {
    pub principal_point: PrincipalPoint,
    pub pixels: Pixels,
    pub views: ViewsMode,
}

/// One view of a photo before it is named: its face (`pinhole` for the one pinhole of a photo),
/// its tile, its camera, `A`.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewGeometry {
    pub face: String,
    pub tile: u16,
    pub camera: FrameCamera,
    pub rotation: Rotation3<f64>,
}

/// The views of one photo (the rules of the C12 adapter's "Views"): the one pinhole of
/// `undistorted_pinhole` (extent `cover` with `views = cover`, else `source`) when it holds the
/// usable region within 60° and [`COVER_PIXEL_FACTOR`] times the photo's pixels; else the
/// virtual views of `virtual_views` at full detail (scale 1, overlap [`VIEW_OVERLAP_DEG`]°, at
/// most the photo's pixels per view). `usable` is sampled every [`view_stride`] pixels.
pub fn views_of(
    camera: &Camera,
    usable: &dyn Fn(u32, u32) -> bool,
    image: ImageId,
    settings: &ViewSettings,
) -> Result<Vec<ViewGeometry>, String> {
    let (w, h) = camera.size();
    let pixels = u64::from(w) * u64::from(h);
    let request = PinholeRequest {
        principal_point: settings.principal_point,
        pixels: settings.pixels,
        extent: if settings.views == ViewsMode::Cover { Extent::Cover } else { Extent::Source },
        stride: view_stride(w, h),
        max_pixels: COVER_PIXEL_FACTOR * pixels,
    };
    match undistorted_pinhole(camera, usable, &request).map_err(|e| e.to_string())? {
        PinholeOutcome::Pinhole(camera) => Ok(vec![ViewGeometry {
            face: "pinhole".into(),
            tile: 0,
            camera,
            rotation: Rotation3::identity(),
        }]),
        PinholeOutcome::TooWide(_) => {
            let request = ViewRequest {
                image,
                scale: 1.0,
                overlap: VIEW_OVERLAP_DEG.to_radians(),
                max_pixels: pixels,
                max_views: MAX_VIEWS,
                stride: view_stride(w, h),
                sampling_bound: None,
            };
            let v = virtual_views(camera, usable, &request).map_err(|e| e.to_string())?;
            Ok(v.views
                .into_iter()
                .map(|v| ViewGeometry {
                    face: format!("{:?}", v.id.face).to_lowercase(),
                    tile: v.id.tile,
                    camera: v.camera,
                    rotation: v.rotation,
                })
                .collect())
        }
    }
}

/// The written view of a geometry, named.
pub fn written_view(g: &ViewGeometry, stem: &str, single: bool, format: ImageFileFormat) -> WrittenView {
    let (name, mask) = view_names(stem, &g.face, g.tile, single, format);
    let (width, height) = g.camera.size();
    let m = g.rotation.matrix();
    WrittenView {
        name,
        mask,
        face: g.face.clone(),
        tile: g.tile,
        width,
        height,
        terms: *g.camera.terms(),
        rotation: [
            [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
            [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
            [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
        ],
    }
}

/// The TIFF settings of a written image.
pub fn tiff_options() -> TiffOptions {
    TiffOptions { compression: TiffCompression::Deflate, layout: TiffLayout::Tiled, bigtiff: BigTiff::Auto }
}

/// The bytes of one written image from its RGBA samples (alpha 255 valid, 0 not).
pub fn encode_view_image(
    e: &UndistortedExport,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Vec<u8>, ExportError> {
    let format = match e.image_format {
        ImageFileFormat::Png => FileFormat::Png,
        ImageFileFormat::Jpeg => FileFormat::Jpeg,
        ImageFileFormat::Tiff => {
            // Classic TIFF while the uncompressed tiles with headers fit 32 bits.
            let bound = u64::from(width.div_ceil(256)) * u64::from(height.div_ceil(256)) * 256 * 256 * 4 * 2;
            if bound < (1 << 31) { FileFormat::Tiff } else { FileFormat::BigTiff }
        }
    };
    crate::encode::encode_image(format, width, height, rgba, e.jpeg_quality, tiff_options())
}

/// The bytes of one mask file.
pub fn encode_view_mask(width: u32, height: u32, valid: &[bool]) -> Result<Vec<u8>, ExportError> {
    let bytes: Vec<u8> = valid.iter().map(|&v| if v { MASK_VALID } else { 0 }).collect();
    crate::encode::encode_mask_png(width, height, &bytes)
}

/// The written views in their global order (photos by id, then their views): photo index, view.
pub fn ordered_views(e: &UndistortedExport) -> Vec<(usize, &WrittenView)> {
    e.images.iter().enumerate().flat_map(|(k, i)| i.views.iter().map(move |v| (k, v))).collect()
}

/// Every output name, sorted; refused when two files would share a name (ASCII case folded, as in
/// [`stems`]: `a.png` and `A.png` are one file on some file systems) or COLMAP cannot hold an
/// image name.
pub fn file_names(e: &UndistortedExport) -> Result<Vec<String>, ExportError> {
    let mut names = BTreeSet::new();
    let mut folded = BTreeMap::new();
    let mut add = |n: &str| {
        if let Some(other) = folded.insert(n.to_ascii_lowercase(), n.to_string()) {
            return Err(ExportError::Refused(if other == n {
                format!("two written files would have the name {n:?}")
            } else {
                format!(
                    "two written files would have the names {other:?} and {n:?}, which differ only in case"
                )
            }));
        }
        names.insert(n.to_string());
        Ok(())
    };
    for (_, v) in ordered_views(e) {
        if !craft_colmap::name_ok(&v.name) {
            return Err(ExportError::Refused(format!("COLMAP cannot hold the image name {:?}", v.name)));
        }
        add(&v.name)?;
        add(&v.mask)?;
    }
    for f in e.colmap_encoding.files() {
        add(f)?;
    }
    add(VIEWS_JSON)?;
    Ok(names.into_iter().collect())
}

/// The cameras of the sensors, checked.
fn cameras(e: &UndistortedExport) -> Result<BTreeMap<SensorId, Camera>, ExportError> {
    e.sensors.iter().map(|s| s.camera().map(|c| (s.sensor, c))).collect()
}

/// A point with its written observations: global view index and view pixel (centre of the first
/// pixel at (0, 0)).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssignedPoint {
    pub track: u32,
    pub x: [f64; 3],
    /// [`ExportPoint::colour`].
    pub colour: [u8; 3],
    pub observations: Vec<(usize, [f64; 2])>,
}

/// The written observations and their counts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Assignment {
    /// The written points, by track.
    pub points: Vec<AssignedPoint>,
    pub counts: BTreeMap<String, u64>,
}

/// Whether a view position is in the written area: a valid mask pixel among the (up to) four
/// pixels around it, the bilinear neighbourhood the resampler reads (the rule of the
/// observations and of [`coverage`]).
fn near_valid(mask: &dyn Fn(u32, u32) -> bool, q: &Vector2<f64>) -> bool {
    let (x0, y0) = (q.x.floor(), q.y.floor());
    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].iter().any(|(dx, dy)| {
        let (u, v) = (x0 + dx, y0 + dy);
        u >= 0.0 && v >= 0.0 && mask(u as u32, v as u32)
    })
}

/// Each observation to one view (module document, "Observations"). `mask(view, x, y)`: the
/// written mask of a view by its global index.
pub fn assign(
    e: &UndistortedExport,
    mask: &dyn Fn(usize, u32, u32) -> bool,
) -> Result<Assignment, ExportError> {
    let cams = cameras(e)?;
    let mut first_view = Vec::with_capacity(e.images.len());
    let mut views = Vec::new();
    for i in &e.images {
        first_view.push(views.len());
        for v in &i.views {
            views.push(v.view()?);
        }
    }
    let by_id: BTreeMap<ImageId, usize> = e.images.iter().enumerate().map(|(k, i)| (i.image, k)).collect();
    let mut counts: BTreeMap<String, u64> = [
        "observations_in",
        "observations_written",
        "observations_outside_views",
        "observations_outside_region",
        "observations_of_dropped_tracks",
        "tracks_one_photo",
        "points_written",
    ]
    .iter()
    .map(|k| (k.to_string(), 0))
    .collect();
    let mut bump = |k: &str, n: u64| {
        if let Some(c) = counts.get_mut(k) {
            *c += n;
        }
    };
    let mut points: Vec<&ExportPoint> = e.points.iter().collect();
    points.sort_by_key(|p| p.track);
    let mut out = Vec::new();
    for p in points {
        let mut kept: Vec<(usize, [f64; 2])> = Vec::new();
        let mut photos = BTreeSet::new();
        for o in &p.observations {
            bump("observations_in", 1);
            let k = *by_id.get(&o.image).ok_or_else(|| {
                ExportError::Input(format!(
                    "track {} observes image {}, which is not written",
                    p.track, o.image
                ))
            })?;
            let image = &e.images[k];
            let camera = cams
                .get(&image.sensor)
                .ok_or_else(|| ExportError::Input(format!("no calibration of sensor {}", image.sensor)))?;
            let Ok(ray) = camera.back_project(&Vector2::new(o.pixel[0], o.pixel[1])) else {
                bump("observations_outside_region", 1);
                continue;
            };
            let ray = ray.direction.into_inner();
            let mut best: Option<(f64, usize, Vector2<f64>)> = None;
            for (n, v) in views[first_view[k]..first_view[k] + image.views.len()].iter().enumerate() {
                let g = first_view[k] + n;
                let Some(q) = v.pixel_of(&ray) else { continue };
                if !near_valid(&|x, y| mask(g, x, y), &q) {
                    continue;
                }
                let along = (v.rotation * ray).z;
                if best.is_none_or(|b| along > b.0) {
                    best = Some((along, g, q));
                }
            }
            match best {
                Some((_, g, q)) => {
                    photos.insert(k);
                    kept.push((g, [q.x, q.y]));
                }
                None => bump("observations_outside_views", 1),
            }
        }
        if photos.len() < 2 {
            bump("tracks_one_photo", 1);
            bump("observations_of_dropped_tracks", kept.len() as u64);
            continue;
        }
        bump("observations_written", kept.len() as u64);
        bump("points_written", 1);
        out.push(AssignedPoint { track: p.track, x: p.x, colour: p.colour, observations: kept });
    }
    Ok(Assignment { points: out, counts })
}

fn quaternion(r: &Matrix3<f64>) -> [f64; 4] {
    let q = nalgebra::UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r));
    let q = q.quaternion();
    let v = [q.w, q.i, q.j, q.k];
    let first = v.iter().copied().find(|x| *x != 0.0).unwrap_or(1.0);
    if first < 0.0 { v.map(|x| -x) } else { v }
}

/// The pose of a view in the file frame: `R_v = A · R_e`, `t_v = A · t_e`.
fn view_pose(image: &PhysicalImage, view: &WrittenView, t: &ExportTransform) -> (Matrix3<f64>, Vector3<f64>) {
    let (r, tr, _) = exported_pose(&image.pose, t);
    let a = Matrix3::from_fn(|i, j| view.rotation[i][j]);
    (a * r, a * tr)
}

fn pinhole_params(v: &WrittenView) -> Vec<f64> {
    let t = &v.terms;
    vec![t.f + t.b1, t.f, f64::from(v.width) / 2.0 + t.cx, f64::from(v.height) / 2.0 + t.cy]
}

fn checked<T: TryFrom<usize>>(n: usize, what: &str) -> Result<T, ExportError> {
    T::try_from(n + 1).map_err(|_| ExportError::Refused(format!("COLMAP cannot number {n} {what}")))
}

/// The COLMAP model of the written views (module document, "The COLMAP model").
pub fn colmap_model(e: &UndistortedExport, a: &Assignment) -> Result<Reconstruction, ExportError> {
    let mut model = Reconstruction::default();
    for (g, (k, v)) in ordered_views(e).into_iter().enumerate() {
        let id: u32 = checked(g, "images")?;
        model.cameras.push(craft_colmap::Camera {
            id,
            model: craft_colmap::CameraModel::Pinhole,
            width: v.width,
            height: v.height,
            params: pinhole_params(v),
        });
        let (r, t) = view_pose(&e.images[k], v, &e.transform);
        model.images.push(craft_colmap::Image {
            id,
            qvec: quaternion(&r),
            tvec: [t.x, t.y, t.z],
            camera_id: id,
            name: v.name.clone(),
            points: vec![],
        });
    }
    for (n, p) in a.points.iter().enumerate() {
        let id: u64 = checked(n, "points")?;
        let xyz = e.transform.position(p.x);
        let mut track = Vec::with_capacity(p.observations.len());
        let mut sum = 0.0;
        for (g, q) in &p.observations {
            let image = model
                .images
                .get_mut(*g)
                .ok_or_else(|| ExportError::Input(format!("track {} names view {g}", p.track)))?;
            let point2d_idx = u32::try_from(image.points.len())
                .map_err(|_| ExportError::Refused("too many observations in one image for COLMAP".into()))?;
            let xy = [q[0] + 0.5, q[1] + 0.5];
            image.points.push(craft_colmap::Point2D { xy, point3d: Some(id) });
            track.push(craft_colmap::TrackElement { image_id: image.id, point2d_idx });
            let projected = project(&model.cameras[*g], &image.qvec, &image.tvec, &xyz).ok_or_else(|| {
                ExportError::Unrepresentable(format!("point {id} is behind a view of its track"))
            })?;
            sum += (projected[0] - xy[0]).hypot(projected[1] - xy[1]);
        }
        let error = sum / track.len().max(1) as f64;
        model.points3d.push(craft_colmap::Point3D { id, xyz, rgb: p.colour, error, track });
    }
    Ok(model)
}

fn project(c: &craft_colmap::Camera, q: &[f64; 4], t: &[f64; 3], x: &[f64; 3]) -> Option<[f64; 2]> {
    let r = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
    let y = r * Vector3::from(*x) + Vector3::from(*t);
    c.project([y.x, y.y, y.z])
}

fn terms_json(t: &FrameTerms) -> Json {
    json!({
        "f": t.f, "cx": t.cx, "cy": t.cy, "k1": t.k1, "k2": t.k2, "k3": t.k3, "k4": t.k4,
        "p1": t.p1, "p2": t.p2, "p3": t.p3, "p4": t.p4, "b1": t.b1, "b2": t.b2,
    })
}

/// The bytes of the side file (module document).
pub fn views_json(e: &UndistortedExport) -> Result<Vec<u8>, ExportError> {
    e.transform.validate_proper()?;
    let mut sensors: Vec<&SensorCalibration> = e.sensors.iter().collect();
    sensors.sort_by_key(|s| s.sensor);
    let sensors: Vec<Json> = sensors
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
            v
        })
        .collect();
    let mut id = 0usize;
    let mut images = Vec::with_capacity(e.images.len());
    for i in &e.images {
        let (r, t, c) = exported_pose(&i.pose, &e.transform);
        let row = |k: usize| json!([r[(k, 0)], r[(k, 1)], r[(k, 2)], t[k]]);
        let views: Vec<Json> = i
            .views
            .iter()
            .map(|v| {
                id += 1;
                json!({
                    "colmap_image_id": id.to_string(),
                    "name": v.name,
                    "mask": v.mask,
                    "face": v.face,
                    "tile": v.tile,
                    "width": v.width,
                    "height": v.height,
                    "terms": { "f": v.terms.f, "cx": v.terms.cx, "cy": v.terms.cy, "b1": v.terms.b1 },
                    "rotation": v.rotation,
                })
            })
            .collect();
        images.push(json!({
            "image": i.image.to_string(),
            "label": i.label,
            "content": i.content.to_string(),
            "path": i.path,
            "sensor": i.sensor.to_string(),
            "width": i.width,
            "height": i.height,
            "centre": [c.x, c.y, c.z],
            "pose": [row(0), row(1), row(2), [0.0, 0.0, 0.0, 1.0]],
            "views": views,
        }));
    }
    let not_written: Vec<Json> = e
        .not_written
        .iter()
        .map(|n| json!({ "image": n.image.to_string(), "label": n.label, "reason": n.reason }))
        .collect();
    let doc = json!({
        "format": VIEWS_FORMAT,
        "version": VIEWS_FORMAT_VERSION,
        "component": e.component.0.to_string(),
        "frame": { "name": e.frame, "status": format!("{:?}", e.frame_status), "units": "model units" },
        "transform": { "s": e.transform.scale, "q": e.transform.rotation, "d": e.transform.shift, "shift": e.shift },
        "pixels": "each view's own pixel grid, the centre of the first pixel at (0, 0); the photos' calibrations in their stored grid",
        "pose": "scene_to_camera",
        "views_mode": match e.views { ViewsMode::Cover => "cover", ViewsMode::OneCropped => "one_cropped" },
        "sensors": sensors,
        "images": images,
        "not_written": not_written,
    });
    crate::json_bytes(&doc)
}

/// One non-image file of the plan: the side file or a COLMAP file.
pub fn encode_model_file(e: &UndistortedExport, a: &Assignment, name: &str) -> Result<Vec<u8>, ExportError> {
    if name == VIEWS_JSON {
        return views_json(e);
    }
    if !e.colmap_encoding.files().contains(&name) {
        return Err(ExportError::Input(format!("{name} is not a model file")));
    }
    colmap_file(&colmap_model(e, a)?, e.colmap_encoding, name)
}

fn fail<T>(msg: String) -> Result<T, ExportError> {
    Err(ExportError::CheckFailed(msg))
}

/// The export check of the model files (the COLMAP model read back with the strict reader of its
/// encoding, the side file with `serde_json`): every written observation is its assigned view
/// pixel + 0.5, and the projection of its point by the written camera and pose is the
/// projection by the pinned product through the view (+ 0.5). `names` is the staged file set.
pub fn check_model(
    files: &[StagedFile],
    names: &[String],
    e: &UndistortedExport,
    a: &Assignment,
) -> Result<(), ExportError> {
    let model = read_colmap(files, e.colmap_encoding)?;
    let views = ordered_views(e);
    if model.images.len() != views.len() || model.points3d.len() != a.points.len() {
        return fail(format!(
            "the COLMAP model has {} images and {} points, the export {} views and {} points",
            model.images.len(),
            model.points3d.len(),
            views.len(),
            a.points.len()
        ));
    }
    let staged: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    let cams = cameras(e)?;
    let by_name: BTreeMap<&str, &craft_colmap::Image> =
        model.images.iter().map(|i| (i.name.as_str(), i)).collect();
    let cameras_by_id: BTreeMap<u32, &craft_colmap::Camera> =
        model.cameras.iter().map(|c| (c.id, c)).collect();
    for (_, v) in &views {
        if !staged.contains(v.name.as_str()) || !staged.contains(v.mask.as_str()) {
            return fail(format!("the view {} is not a file of the staged set", v.name));
        }
        if !by_name.contains_key(v.name.as_str()) {
            return fail(format!("the COLMAP model has no image {}", v.name));
        }
    }
    let built = views.iter().map(|(_, v)| v.view()).collect::<Result<Vec<_>, _>>()?;
    let mut cursor: BTreeMap<usize, usize> = BTreeMap::new();
    for (p, written) in a.points.iter().zip(&model.points3d) {
        if written.rgb != p.colour {
            return fail(format!(
                "COLMAP point {} has the colour {:?}, track {} {:?}",
                written.id, written.rgb, p.track, p.colour
            ));
        }
        let xf = e.transform.position(p.x);
        for (g, q) in &p.observations {
            let (k, v) = views[*g];
            let image = &e.images[k];
            let Some(ci) = by_name.get(v.name.as_str()) else { return fail(format!("no image {}", v.name)) };
            let n = cursor.entry(*g).or_insert(0);
            let written = ci.points.get(*n).map(|o| o.xy);
            *n += 1;
            let projected =
                cameras_by_id.get(&ci.camera_id).and_then(|c| project(c, &ci.qvec, &ci.tvec, &xf));
            let product = cams.get(&image.sensor).and(built.get(*g)).and_then(|view| {
                let x_cam = image.pose.scene_to_camera(&Vector3::from(p.x));
                view.camera.project(&(view.rotation * x_cam)).valid_pixel().map(|u| [u.x + 0.5, u.y + 0.5])
            });
            let close = |a: [f64; 2], b: [f64; 2]| {
                (a[0] - b[0]).abs() <= TOLERANCE_PX && (a[1] - b[1]).abs() <= TOLERANCE_PX
            };
            let observed = [q[0] + 0.5, q[1] + 0.5];
            let ok = matches!((written, projected, product), (Some(w), Some(x), Some(y)) if close(w, observed) && close(x, y));
            if !ok {
                return fail(format!(
                    "COLMAP image {}: observation {written:?} (assigned {observed:?}), projection {projected:?} (product {product:?})",
                    v.name
                ));
            }
        }
    }
    let side = files
        .iter()
        .find(|f| f.name == VIEWS_JSON)
        .ok_or_else(|| ExportError::CheckFailed(format!("{VIEWS_JSON} is missing")))?;
    let doc: Json = serde_json::from_slice(&side.bytes)
        .map_err(|err| ExportError::CheckFailed(format!("{VIEWS_JSON}: {err}")))?;
    let listed: usize = doc
        .get("images")
        .and_then(Json::as_array)
        .map_or(0, |a| a.iter().map(|i| i.get("views").and_then(Json::as_array).map_or(0, Vec::len)).sum());
    if listed != views.len() {
        return fail(format!("{VIEWS_JSON} maps {listed} views, the export writes {}", views.len()));
    }
    Ok(())
}

/// The coverage counts of one photo (module document, "Coverage").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Coverage {
    pub usable: u64,
    pub outside_region: u64,
    pub lost_to_support: u64,
    pub covered: u64,
    pub uncovered: u64,
}

/// A mask as the coverage check reads it.
pub type MaskFn<'a> = &'a (dyn Fn(u32, u32) -> bool + Sync);

/// The coverage of the source rows `rows` of one photo by its written views (module document).
/// `views[k]` pairs a view with its written mask. Rows are independent: the caller sums blocks.
pub fn coverage(
    camera: &Camera,
    usable: MaskFn<'_>,
    views: &[(PinholeView, MaskFn<'_>)],
    rows: std::ops::Range<u32>,
) -> Coverage {
    let (w, h) = camera.size();
    let usable_at = |x: i64, y: i64| {
        x >= 0 && y >= 0 && x < i64::from(w) && y < i64::from(h) && usable(x as u32, y as u32)
    };
    let mut c = Coverage::default();
    for y in rows.start..rows.end.min(h) {
        for x in 0..w {
            if !usable(x, y) {
                continue;
            }
            c.usable += 1;
            let Ok(ray) = camera.back_project(&Vector2::new(f64::from(x), f64::from(y))) else {
                c.outside_region += 1;
                continue;
            };
            let ray = ray.direction.into_inner();
            let hit = views.iter().any(|(v, mask)| v.pixel_of(&ray).is_some_and(|q| near_valid(mask, &q)));
            let (xi, yi) = (i64::from(x), i64::from(y));
            let support = (-1..=1).all(|dy| (-1..=1).all(|dx| usable_at(xi + dx, yi + dy)));
            if hit {
                c.covered += 1;
            } else if !support {
                c.lost_to_support += 1;
            } else {
                c.uncovered += 1;
            }
        }
    }
    c
}
