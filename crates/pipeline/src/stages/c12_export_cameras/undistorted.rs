//! The undistorted-images mode of C12 (M1-08; plans/fv/formats.md §7.2 "Undistorted export"):
//! the views of each photo from `parallaxcraft-camera`, the resampling by the warp resampler of
//! `parallaxcraft-image`, the files by `parallaxcraft-formats::undistort`. This module has the
//! task contracts only.
//!
//! # Tasks
//!
//! The other exports are one task each ([`crate::stages::export_set`]). This mode writes the
//! pixels of every photo (its files do not fit in the memory of one task, and the warp of a photo
//! is a GPU task), so its work is split by photo.
//!
//! | Kind | Split | Output |
//! | --- | --- | --- |
//! | `c12.plan` | one | [`ViewsPlan`]: the writer input with the views of every photo, every output name; or the refusal |
//! | `c12.image` | one per written photo | [`ImageOutcome`]: for each view its image file and its mask file (written at the staging place of the step, with their hashes) and its valid mask (an artifact), with counts; the coverage of the photo by its written masks |
//! | `c12.model` | one per model file | [`WrittenFile`]: `views.json` or one COLMAP file, written at the staging place, with its hash |
//! | `c12.check` | one | the [`ExportOutcome`]: the checked set, or the failed check |
//!
//! # Views (decisions where the plan is silent, pxc-afx7)
//!
//! - The views of a photo come from `parallaxcraft_formats::undistort::views_of`: with `views =
//!   cover`, one pinhole when every usable ray lies within 60° of the axis and it has at most
//!   `COVER_PIXEL_FACTOR` times the photo's pixels, else virtual views at full detail; with
//!   `views = one_cropped`, one pinhole of the photo's size. They are computed once per sensor
//!   and usable region.
//! - The resampling is `parallaxcraft_image::view_warp`: on the CPU, or on the GPU (kernel
//!   `image.warp`, a tolerant kernel with its check row) when the run allows it.
//! - The written images are 8-bit sRGB RGBA (alpha: valid), from 8-bit photos as they are and
//!   from 16-bit ones by their high byte; a grey photo is written as RGB with equal bands.
//! - Each image task also checks the coverage of its photo from the usable source region, with
//!   the mask files it wrote read back.

use std::collections::BTreeMap;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_camera::{Camera, PinholeView, PrincipalPoint};
use parallaxcraft_formats::ExportError;
use parallaxcraft_formats::camera::CameraExport;
use parallaxcraft_formats::encode::StagedFile;
use parallaxcraft_formats::undistort::{
    self as und, Assignment, Coverage, ImageFileFormat, NotWritten, PhysicalImage, UndistortedExport,
    ViewGeometry, ViewSettings, ViewsMode,
};
use parallaxcraft_image::mask::ValidMask;
use parallaxcraft_image::view_warp::{self, Photo, Warped};
use parallaxcraft_image::warp;
use parallaxcraft_types::{ContentHash, ImageId, Resources, SensorId};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{PlanOutcome, READ_BUDGET, common_facts, writer_input};
use crate::info::MODE_UNDISTORTED;
use crate::photo::{self, PhotoError};
use crate::stage::{ExportSummary, Names, Planned, PlannedTask, StageError, StageInputs, get_json, put_json};
use crate::stages::c01_ingest::{self, Inventory, UsableRegion};
use crate::stages::export_set::{
    CheckedExport, EXPORT_TASK, ExportOutcome, PhotoLink, Staging, export_failure, put_outcome, wrong_input,
};
use crate::task::{TaskEnv, TaskFailure, TaskInput};

/// The name of the task that plans the mode.
const PLAN_TASK: &str = "plan";
/// The container kind of its output.
const PLAN_KIND: &str = "c12.plan";

/// The output of `c12.plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum ViewsPlan {
    /// The writer input with the views of every photo, every output name (sorted), the usable
    /// region of each written photo, and the result's warnings.
    Planned {
        export: Box<UndistortedExport>,
        files: Vec<String>,
        regions: Vec<ContentHash>,
        photos: Vec<PhotoLink>,
        warnings: Vec<String>,
        limits: Vec<String>,
    },
    Refused {
        reason: String,
    },
}

/// The plan that the mode's plan task gave, or none: the stage has no such task (the
/// original-photos mode) or it has not run yet.
fn planned_views(inputs: &StageInputs<'_>) -> Result<Option<(ContentHash, ViewsPlan)>, StageError> {
    let Some(task) = inputs.tasks.iter().find(|t| t.name == PLAN_TASK) else { return Ok(None) };
    let output = task.output.ok_or_else(|| StageError::Invalid("the plan task has no output".into()))?;
    Ok(Some((output, get_json(inputs.store, &output, PLAN_KIND)?)))
}

/// The next planning round of the mode: the plan task, then the tasks of its plan. `bound`: the
/// inputs of the plan task.
pub fn plan_round(
    inputs: &StageInputs<'_>,
    bound: impl FnOnce() -> Result<Vec<ContentHash>, StageError>,
    params: BTreeMap<String, String>,
) -> Result<Planned, StageError> {
    Ok(match planned_views(inputs)? {
        None => {
            let task = PlannedTask {
                name: PLAN_TASK.into(),
                kind: &PLAN,
                items: vec![],
                item_specs: vec![],
                inputs: bound()?,
                after: vec![],
                after_items: vec![],
                params,
            };
            Planned { tasks: vec![task], complete: false }
        }
        Some((output, ViewsPlan::Planned { export, regions, .. })) => {
            Planned { tasks: tasks(output, &export, &regions), complete: true }
        }
        Some((_, ViewsPlan::Refused { .. })) => Planned { tasks: vec![], complete: true },
    })
}

/// The reason why the plan of the mode refused the export, if it did.
pub fn refusal(inputs: &StageInputs<'_>) -> Result<Option<String>, StageError> {
    Ok(match planned_views(inputs)? {
        Some((_, ViewsPlan::Refused { reason })) => Some(reason),
        _ => None,
    })
}

/// The statistic of the device time of the GPU warps of a task, in microseconds.
pub const STAT_GPU_MICROS: &str = "c12.image.gpu_micros";
/// The container kind of an image task's output.
pub const IMAGE_KIND: &str = "c12.image";
/// The container kind of a [`WrittenFile`].
const WRITTEN_KIND: &str = "c12.written";

/// The output of `c12.model`: a file of the set that the task wrote at the staging place of the
/// step, with the hash of its bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WrittenFile {
    pub name: String,
    pub hash: ContentHash,
}

/// The settings of the mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub principal_point: PrincipalPoint,
    pub pixels: parallaxcraft_camera::pinhole::Pixels,
    pub views: ViewsMode,
    pub image_format: ImageFileFormat,
    pub jpeg_quality: u8,
}

impl Settings {
    pub fn from_params(value: &dyn Fn(&str) -> Option<String>) -> Result<Self, String> {
        let get = |k: &str| value(k).ok_or_else(|| format!("the parameter {k} is not set"));
        let principal_point = match get("principal_point")?.as_str() {
            "kept" => PrincipalPoint::Kept,
            "centred" => PrincipalPoint::Centred,
            other => return Err(format!("principal_point {other:?} is not kept or centred")),
        };
        let pixels = match get("pixels")?.as_str() {
            "kept" => parallaxcraft_camera::pinhole::Pixels::Kept,
            "square" => parallaxcraft_camera::pinhole::Pixels::Square,
            other => return Err(format!("pixels {other:?} is not kept or square")),
        };
        let views = match get("views")?.as_str() {
            "cover" => ViewsMode::Cover,
            "one_cropped" => ViewsMode::OneCropped,
            other => return Err(format!("views {other:?} is not cover or one_cropped")),
        };
        let image_format = match get("image_format")?.as_str() {
            "png" => ImageFileFormat::Png,
            "jpeg" => ImageFileFormat::Jpeg,
            "tiff" => ImageFileFormat::Tiff,
            other => return Err(format!("image_format {other:?} is not png, jpeg or tiff")),
        };
        let q = get("jpeg_quality")?;
        let jpeg_quality = q
            .parse::<u8>()
            .ok()
            .filter(|v| (1..=100).contains(v))
            .ok_or_else(|| format!("jpeg_quality {q:?} is not 1 to 100"))?;
        Ok(Settings { principal_point, pixels, views, image_format, jpeg_quality })
    }

    /// Every setting, written out (so the plan task's key holds each).
    pub fn params(&self) -> [(&'static str, String); 5] {
        [
            (
                "principal_point",
                match self.principal_point {
                    PrincipalPoint::Kept => "kept",
                    PrincipalPoint::Centred => "centred",
                }
                .into(),
            ),
            (
                "pixels",
                match self.pixels {
                    parallaxcraft_camera::pinhole::Pixels::Kept => "kept",
                    parallaxcraft_camera::pinhole::Pixels::Square => "square",
                }
                .into(),
            ),
            (
                "views",
                match self.views {
                    ViewsMode::Cover => "cover",
                    ViewsMode::OneCropped => "one_cropped",
                }
                .into(),
            ),
            (
                "image_format",
                match self.image_format {
                    ImageFileFormat::Png => "png",
                    ImageFileFormat::Jpeg => "jpeg",
                    ImageFileFormat::Tiff => "tiff",
                }
                .into(),
            ),
            ("jpeg_quality", self.jpeg_quality.to_string()),
        ]
    }
}

/// The usable region of a photo, as a mask.
pub fn usable_mask(
    store: &dyn parallaxcraft_store::ArtifactStore,
    name: &ContentHash,
) -> Result<ValidMask, TaskFailure> {
    let region: UsableRegion = get_json(store, name, c01_ingest::REGION_KIND)?;
    match (region.region.as_str(), region.valid) {
        ("whole_image", _) => Ok(ValidMask::all_valid(region.width, region.height)),
        ("masked", Some(valid)) => {
            let bytes = store.get(&valid, &READ_BUDGET)?;
            let mask = ValidMask::decode(&bytes).map_err(|e| wrong_input(format!("{valid}: {e}")))?;
            if (mask.width(), mask.height()) != (region.width, region.height) {
                return Err(wrong_input(format!("{name}: the mask is not the size of the region")));
            }
            Ok(mask)
        }
        (other, _) => Err(wrong_input(format!("the region {other:?} is not known to this version"))),
    }
}

/// The writer input of the mode from the original-photos input (the same component, poses,
/// points and paths): the views of every oriented photo. `regions`: the usable region artifact
/// of each image.
#[allow(clippy::type_complexity)]
pub fn plan(
    store: &dyn parallaxcraft_store::ArtifactStore,
    inventory: &Inventory,
    export: CameraExport,
    photos: &[PhotoLink],
    settings: &Settings,
) -> Result<Result<(UndistortedExport, Vec<String>, Vec<ContentHash>, Vec<String>), String>, TaskFailure> {
    let records: BTreeMap<ImageId, &c01_ingest::ImageRecord> =
        inventory.images.iter().map(|r| (r.id, r)).collect();
    let hashes: BTreeMap<ImageId, ContentHash> = photos.iter().map(|p| (p.image, p.hash)).collect();
    let mut cameras: BTreeMap<SensorId, Camera> = BTreeMap::new();
    for s in &export.sensors {
        cameras.insert(s.sensor, s.camera().map_err(|e| wrong_input(e.to_string()))?);
    }
    let mut cache: BTreeMap<(SensorId, ContentHash), Vec<ViewGeometry>> = BTreeMap::new();
    let view_settings = ViewSettings {
        principal_point: settings.principal_point,
        pixels: settings.pixels,
        views: settings.views,
    };
    let mut listed: Vec<&parallaxcraft_formats::camera::ExportImage> = export.images.iter().collect();
    listed.sort_by_key(|i| i.image);
    let (mut images, mut not_written, mut regions) = (Vec::new(), Vec::new(), Vec::new());
    let mut wide = 0usize;
    let posed: Vec<(ImageId, &str)> =
        listed.iter().filter(|i| i.pose.is_some()).map(|i| (i.image, i.label.as_str())).collect();
    let stems: BTreeMap<ImageId, String> = posed.iter().map(|p| p.0).zip(und::stems(&posed)).collect();
    for i in listed {
        let Some(pose) = i.pose else {
            not_written.push(NotWritten {
                image: i.image,
                label: i.label.clone(),
                reason: i.reason.clone().unwrap_or_default(),
            });
            continue;
        };
        let record = records
            .get(&i.image)
            .ok_or_else(|| wrong_input(format!("image {} is not in the image list", i.image)))?;
        let camera = cameras
            .get(&i.sensor)
            .ok_or_else(|| wrong_input(format!("no calibration of sensor {}", i.sensor)))?;
        let key = (i.sensor, record.region);
        let geometry = match cache.entry(key) {
            std::collections::btree_map::Entry::Occupied(o) => o.get().clone(),
            std::collections::btree_map::Entry::Vacant(slot) => {
                let usable = usable_mask(store, &record.region)?;
                if (usable.width(), usable.height()) != (i.width, i.height) {
                    return Err(wrong_input(format!("image {}: its region is not its size", i.image)));
                }
                match und::views_of(camera, &|x, y| usable.get(x, y), i.image, &view_settings) {
                    Ok(v) => slot.insert(v).clone(),
                    Err(why) => {
                        return Ok(Err(format!(
                            "no_valid_solution: the views of image {} ({}): {why}",
                            i.image, i.label
                        )));
                    }
                }
            }
        };
        let single = geometry.len() == 1 && geometry[0].face == "pinhole";
        if !single {
            wide += 1;
        }
        let stem = stems.get(&i.image).map_or("", String::as_str);
        let views =
            geometry.iter().map(|g| und::written_view(g, stem, single, settings.image_format)).collect();
        let content = *hashes
            .get(&i.image)
            .ok_or_else(|| wrong_input(format!("image {} has no pinned photo", i.image)))?;
        regions.push(record.region);
        images.push(PhysicalImage {
            image: i.image,
            label: i.label.clone(),
            sensor: i.sensor,
            width: i.width,
            height: i.height,
            content,
            path: i.path.clone(),
            pose,
            views,
        });
    }
    let e = UndistortedExport {
        component: export.component,
        frame_status: export.frame_status,
        frame: export.frame,
        transform: export.transform,
        shift: export.shift,
        sensors: export.sensors,
        images,
        not_written,
        points: export.points,
        colmap_encoding: export.colmap_encoding,
        image_format: settings.image_format,
        jpeg_quality: settings.jpeg_quality,
        views: settings.views,
    };
    let files = match und::file_names(&e) {
        Ok(f) => f,
        Err(ExportError::Refused(r)) => return Ok(Err(r)),
        Err(other) => return Err(wrong_input(other.to_string())),
    };
    let mut warnings = vec![
        "each written image carries its own pinhole camera (views.json, COLMAP); the photos' Exif is not copied, and the images have no Exif orientation (1)".to_string(),
    ];
    if wide > 0 {
        warnings.push(format!(
            "{wide} photo(s) are written as several virtual views: COLMAP cannot hold the map from views to photos, so a program that ignores views.json counts the views of one photo as different photos"
        ));
    }
    if settings.views == ViewsMode::OneCropped {
        warnings.push(
            "one cropped view per photo: the result counts the source pixels and observations it leaves out"
                .into(),
        );
    }
    if e.image_format == ImageFileFormat::Jpeg {
        warnings.push("JPEG has no alpha: the valid area of each image is in its mask file only".into());
    }
    Ok(Ok((e, files, regions, warnings)))
}

/// One written view of an image task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewOut {
    pub name: String,
    /// The hash of the image file at the staging place.
    pub image: ContentHash,
    pub mask_name: String,
    /// The hash of the mask file at the staging place.
    pub mask: ContentHash,
    /// The valid pixels ([`ValidMask::encode`]).
    pub valid: ContentHash,
    pub valid_pixels: u64,
    pub low_support: u64,
    pub subdivided: u64,
}

/// The output of `c12.image`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageOutcome {
    pub image: ImageId,
    pub views: Vec<ViewOut>,
    pub coverage: Coverage,
}

/// The tasks after the plan: one image task per photo, then the model files and the check.
pub fn tasks(output: ContentHash, e: &UndistortedExport, regions: &[ContentHash]) -> Vec<PlannedTask> {
    let mut tasks: Vec<PlannedTask> = e
        .images
        .iter()
        .zip(regions)
        .enumerate()
        .map(|(k, (i, region))| PlannedTask {
            name: format!("image-{k}"),
            kind: &IMAGE,
            items: vec![i.image.to_string()],
            item_specs: vec![],
            inputs: vec![output, *region],
            after: vec![],
            after_items: vec![],
            params: BTreeMap::from([("image".to_string(), k.to_string())]),
        })
        .collect();
    let images: Vec<String> = tasks.iter().map(|t| t.name.clone()).collect();
    let mut models = Vec::new();
    for (k, file) in model_files(e).into_iter().enumerate() {
        models.push(format!("model-{k}"));
        tasks.push(PlannedTask {
            name: format!("model-{k}"),
            kind: &MODEL,
            items: vec![file.clone()],
            item_specs: vec![],
            inputs: vec![output],
            after: images.clone(),
            after_items: vec![],
            params: BTreeMap::from([("file".to_string(), file)]),
        });
    }
    let mut after = models;
    after.extend(images);
    tasks.push(PlannedTask {
        name: EXPORT_TASK.into(),
        kind: &CHECK,
        items: vec![],
        item_specs: vec![],
        inputs: vec![output],
        after,
        after_items: vec![],
        params: BTreeMap::new(),
    });
    tasks
}

/// The model files: the COLMAP files and the side file.
pub fn model_files(e: &UndistortedExport) -> Vec<String> {
    let mut v: Vec<String> = e.colmap_encoding.files().iter().map(|s| s.to_string()).collect();
    v.push(und::VIEWS_JSON.to_string());
    v
}

fn undistorted_plan(
    store: &dyn parallaxcraft_store::ArtifactStore,
    name: &ContentHash,
) -> Result<(UndistortedExport, Vec<String>), TaskFailure> {
    match get_json::<ViewsPlan>(store, name, PLAN_KIND)? {
        ViewsPlan::Planned { export, files, .. } => Ok((*export, files)),
        ViewsPlan::Refused { reason } => Err(wrong_input(format!("the plan refused the export: {reason}"))),
    }
}

/// The 8-bit samples of a pinned photo.
fn read_photo(
    env: &dyn TaskEnv,
    input: &TaskInput,
    hash: ContentHash,
) -> Result<(u32, u32, usize, Vec<u8>), TaskFailure> {
    let at = photo::locate(env, input, hash)?;
    let pinned = at.pinned(hash, c01_ingest::MAX_FILE_BYTES);
    let d = photo::decoded(env, &pinned, &c01_ingest::DECODE_LIMITS).map_err(|e| match e {
        PhotoError::Failure(f) => f,
        PhotoError::Decode(e) => wrong_input(format!("{}/{}: {e}", at.root, at.path)),
    })?;
    let data = match d.samples {
        parallaxcraft_image::Samples::U8(v) => v,
        parallaxcraft_image::Samples::U16(v) => v.into_iter().map(|s| (s >> 8) as u8).collect(),
    };
    Ok((d.width, d.height, usize::from(d.bands), data))
}

#[derive(Debug)]
pub struct PlanKind;
#[derive(Debug)]
pub struct ImageKind;
#[derive(Debug)]
pub struct ModelKind;
#[derive(Debug)]
pub struct CheckKind;
pub static PLAN: PlanKind = PlanKind;
pub static IMAGE: ImageKind = ImageKind;
pub static MODEL: ModelKind = ModelKind;
pub static CHECK: CheckKind = CheckKind;

impl crate::task::TaskKind for PlanKind {
    fn info(&self) -> crate::task::KindInfo {
        super::kind_info("c12.plan")
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let (request, inventory, outcome) = writer_input(input, env)?;
        let settings =
            request.undistorted.ok_or_else(|| wrong_input("the mode is not the undistorted-images mode"))?;
        let outcome = match outcome {
            PlanOutcome::Refused { reason } => ViewsPlan::Refused { reason },
            PlanOutcome::Planned { export, photos, limits, .. } => {
                env.check_cancel()?;
                match plan(env.store(), &inventory, *export, &photos, &settings)? {
                    Ok((e, files, regions, warnings)) => {
                        ViewsPlan::Planned { export: Box::new(e), files, regions, photos, warnings, limits }
                    }
                    Err(reason) => ViewsPlan::Refused { reason },
                }
            }
        };
        let names = match &outcome {
            ViewsPlan::Planned { regions, .. } => Names::needs(regions.iter().copied()),
            ViewsPlan::Refused { .. } => Names::NONE,
        };
        put_json(env.store(), env.scope(), PLAN_KIND, &outcome, &names)
    }
}

/// The photo as the warp reads it: RGBA8, three sRGB bands (a grey photo repeated), alpha 255
/// where usable.
fn photo_rgba(bands: usize, data: &[u8], usable: &ValidMask) -> Vec<u8> {
    let w = usable.width() as usize;
    let mut rgba = Vec::with_capacity(data.len() / bands * 4);
    for (k, px) in data.chunks_exact(bands).enumerate() {
        let c = |b: usize| px[b.min(bands - 1)];
        let a = if usable.get((k % w) as u32, (k / w) as u32) { 255 } else { 0 };
        rgba.extend([c(0), c(1), c(2), a]);
    }
    rgba
}

/// The bytes of a warped view: RGBA (sRGB, alpha 255 valid, transparent black elsewhere).
fn view_bytes(warped: &Warped, table: &[f32; 256]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(warped.valid.len() * 4);
    for (v, ok) in warped.values.as_chunks::<3>().0.iter().zip(&warped.valid) {
        if *ok {
            rgba.extend([0, 1, 2].map(|b| warp::linear_to_srgb(table, v[b])));
            rgba.push(255);
        } else {
            rgba.extend([0; 4]);
        }
    }
    rgba
}

impl crate::task::TaskKind for ImageKind {
    fn info(&self) -> crate::task::KindInfo {
        super::kind_info("c12.image")
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { memory: 2 << 30, ..Resources::TASK_PARALLEL }]
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }

    /// The warp of each view on the GPU (kernel `image.warp`); the decode, the encoding and the
    /// coverage stay on the CPU.
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(view_warp::gpu::KERNEL_ID)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan_name, region] = input.inputs.as_slice() else {
            return Err(wrong_input("two inputs: the plan and the usable region"));
        };
        let k: usize = input
            .params
            .get("image")
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| wrong_input("no image parameter"))?;
        let store = env.store();
        let staging = Staging::open(input, env)?;
        let (e, _) = undistorted_plan(store, plan_name)?;
        let image = e.images.get(k).ok_or_else(|| wrong_input(format!("the plan has no image {k}")))?;
        let sensor =
            e.sensors.iter().find(|s| s.sensor == image.sensor).ok_or_else(|| wrong_input("no sensor"))?;
        let physical = sensor.camera().map_err(|err| wrong_input(err.to_string()))?;
        let usable = usable_mask(store, region)?;
        let (w, h, bands, data) = read_photo(env, input, image.content)?;
        if (w, h) != (image.width, image.height) || (usable.width(), usable.height()) != (w, h) {
            return Err(wrong_input(format!(
                "image {}: the decoded size is not the pinned size",
                image.image
            )));
        }
        if !matches!(bands, 1 | 3 | 4) {
            return Err(wrong_input(format!("image {}: {bands} bands", image.image)));
        }
        env.check_cancel()?;
        let table = warp::srgb_to_linear();
        let rgba = photo_rgba(bands, &data, &usable);
        drop(data);
        let photo = Photo { width: w, height: h, rgba: &rgba };
        let mut views = Vec::with_capacity(image.views.len());
        let mut written = Vec::with_capacity(image.views.len());
        for v in &image.views {
            env.check_cancel()?;
            let view = v.view().map_err(|err| wrong_input(err.to_string()))?;
            let warped = if input.on_gpu() {
                // The lease covers the upload, the passes and the download of this view only.
                let lease = env.gpu()?;
                let (warped, stats) = view_warp::gpu::gpu(
                    &lease,
                    &photo,
                    &physical,
                    &view,
                    view_warp::gpu::PASS_ROWS,
                    env.cancel(),
                )?;
                env.count(STAT_GPU_MICROS, stats.gpu_time().as_micros() as u64);
                warped
            } else {
                view_warp::cpu(&photo, &physical, &view)
            };
            let (valid, low_support, subdivided) = (&warped.valid, warped.low_support, warped.subdivided);
            let rgba = view_bytes(&warped, &table);
            let file = und::encode_view_image(&e, v.width, v.height, &rgba).map_err(export_failure)?;
            let mask_png = und::encode_view_mask(v.width, v.height, valid).map_err(export_failure)?;
            let mut mask = ValidMask::none_valid(v.width, v.height);
            for (n, ok) in valid.iter().enumerate() {
                if *ok {
                    mask.set(n as u32 % v.width, n as u32 / v.width, true);
                }
            }
            views.push(ViewOut {
                name: v.name.clone(),
                image: staging.write(&v.name, &file)?,
                mask_name: v.mask.clone(),
                mask: staging.write(&v.mask, &mask_png)?,
                valid: store.put(env.scope(), &mask.encode(), NameRule::Plain)?.name,
                valid_pixels: mask.valid_count(),
                low_support,
                subdivided,
            });
            // The coverage check reads the staged mask file back.
            let read = parallaxcraft_image::mask::read_mask(&mask_png, v.width, v.height, u64::MAX)
                .map_err(|err| wrong_input(format!("{}: {err}", v.mask)))?;
            written.push((view, read));
        }
        env.check_cancel()?;
        let fns: Vec<_> = written.iter().map(|(_, m)| move |x: u32, y: u32| m.get(x, y)).collect();
        let refs: Vec<(PinholeView, und::MaskFn<'_>)> =
            written.iter().zip(&fns).map(|((v, _), f)| (*v, f as und::MaskFn<'_>)).collect();
        let at = |x: u32, y: u32| usable.get(x, y);
        let blocks: Vec<u32> = (0..h).step_by(64).collect();
        let coverage = blocks
            .par_iter()
            .map(|&y0| und::coverage(&physical, &at, &refs, y0..(y0 + 64).min(h)))
            .reduce(Coverage::default, |a, b| Coverage {
                usable: a.usable + b.usable,
                outside_region: a.outside_region + b.outside_region,
                lost_to_support: a.lost_to_support + b.lost_to_support,
                covered: a.covered + b.covered,
                uncovered: a.uncovered + b.uncovered,
            });
        let names = Names::needs(views.iter().map(|v| v.valid));
        put_json(
            store,
            env.scope(),
            IMAGE_KIND,
            &ImageOutcome { image: image.image, views, coverage },
            &names,
        )
    }
}

/// The written masks of every view in the global order, from the image task outputs.
fn masks(
    store: &dyn parallaxcraft_store::ArtifactStore,
    outcomes: &[ImageOutcome],
) -> Result<Vec<ValidMask>, TaskFailure> {
    let mut out = Vec::new();
    for o in outcomes {
        for v in &o.views {
            let bytes = store.get(&v.valid, &READ_BUDGET)?;
            out.push(ValidMask::decode(&bytes).map_err(|e| wrong_input(format!("{}: {e}", v.valid)))?);
        }
    }
    Ok(out)
}

/// The image task outputs among a task's inputs (after the plan and any model files).
fn image_outcomes(
    store: &dyn parallaxcraft_store::ArtifactStore,
    names: &[ContentHash],
) -> Result<Vec<ImageOutcome>, TaskFailure> {
    names.iter().map(|n| get_json::<ImageOutcome>(store, n, IMAGE_KIND)).collect()
}

/// The assignment of the observations to the written masks.
fn assignment(e: &UndistortedExport, masks: &[ValidMask]) -> Result<Assignment, TaskFailure> {
    und::assign(e, &|g, x, y| masks.get(g).is_some_and(|m| m.get(x, y))).map_err(export_failure)
}

impl crate::task::TaskKind for ModelKind {
    fn info(&self) -> crate::task::KindInfo {
        super::kind_info("c12.model")
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan_name, images)) = input.inputs.split_first() else {
            return Err(wrong_input("the plan, then the image outputs"));
        };
        let file = input.params.get("file").ok_or_else(|| wrong_input("no file parameter"))?;
        let store = env.store();
        let (e, _) = undistorted_plan(store, plan_name)?;
        let outcomes = image_outcomes(store, images)?;
        let a = assignment(&e, &masks(store, &outcomes)?)?;
        let bytes = und::encode_model_file(&e, &a, file).map_err(export_failure)?;
        let hash = Staging::open(input, env)?.write(file, &bytes)?;
        put_json(store, env.scope(), WRITTEN_KIND, &WrittenFile { name: file.clone(), hash }, &Names::NONE)
    }
}

impl crate::task::TaskKind for CheckKind {
    fn info(&self) -> crate::task::KindInfo {
        super::kind_info("c12.check")
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan_name, encoded)) = input.inputs.split_first() else {
            return Err(wrong_input("the plan, then the encoded files"));
        };
        let store = env.store();
        let (export, files, photos, warnings, limits) =
            match get_json::<ViewsPlan>(store, plan_name, PLAN_KIND)? {
                ViewsPlan::Planned { export, files, photos, warnings, limits, .. } => {
                    (export, files, photos, warnings, limits)
                }
                ViewsPlan::Refused { .. } => return Err(wrong_input("the plan refused the export")),
            };
        let models = model_files(&export).len();
        if encoded.len() < models {
            return Err(wrong_input("the model files, then the image outputs"));
        }
        let (m, images) = encoded.split_at(models);
        let staging = Staging::open(input, env)?;
        let outcome = match check(store, &staging, &export, &files, m, images)? {
            Ok((files, counts)) => {
                let mut facts = common_facts(export.component, &export.frame, export.shift, &limits);
                facts.insert("mode".into(), MODE_UNDISTORTED.into());
                let summary = ExportSummary { files, counts, warnings, facts };
                ExportOutcome::Checked(Box::new(CheckedExport { summary, limits, photos }))
            }
            Err(reason) => ExportOutcome::CheckFailed { reason },
        };
        put_outcome(env, &outcome)
    }
}

/// The staged files of a set with their artifacts, and the counts of its content.
type CheckedViews = (Vec<(String, ContentHash)>, BTreeMap<String, u64>);

/// The check of the undistorted set: the model files read back from the staging place, every
/// planned file staged once, and the coverage of every photo; or why it failed. `models`: the
/// model task outputs in the order of [`model_files`]; `images`: the image task outputs.
fn check(
    store: &dyn parallaxcraft_store::ArtifactStore,
    staging: &Staging,
    e: &UndistortedExport,
    planned: &[String],
    models: &[ContentHash],
    images: &[ContentHash],
) -> Result<Result<CheckedViews, String>, TaskFailure> {
    let outcomes = image_outcomes(store, images)?;
    let a = assignment(e, &masks(store, &outcomes)?)?;
    let mut files: Vec<(String, ContentHash)> = Vec::new();
    let mut staged = Vec::new();
    for (name, output) in model_files(e).into_iter().zip(models) {
        let written: WrittenFile = get_json(store, output, WRITTEN_KIND)?;
        if written.name != name {
            return Err(wrong_input(format!("the model task wrote {}, not {name}", written.name)));
        }
        staged.push(StagedFile { name: name.clone(), bytes: staging.read(&name, &written.hash)? });
        files.push((name, written.hash));
    }
    let mut counts = a.counts.clone();
    let mut total = Coverage::default();
    let (mut views, mut low, mut sub, mut valid) = (0u64, 0u64, 0u64, 0u64);
    for o in &outcomes {
        for v in &o.views {
            files.push((v.name.clone(), v.image));
            files.push((v.mask_name.clone(), v.mask));
            views += 1;
            low += v.low_support;
            sub += v.subdivided;
            valid += v.valid_pixels;
        }
        let c = o.coverage;
        total.usable += c.usable;
        total.outside_region += c.outside_region;
        total.lost_to_support += c.lost_to_support;
        total.covered += c.covered;
        total.uncovered += c.uncovered;
    }
    files.sort();
    let names: Vec<String> = files.iter().map(|f| f.0.clone()).collect();
    if names != planned {
        return Ok(Err(format!(
            "the staged files are not the planned files ({} against {})",
            names.len(),
            planned.len()
        )));
    }
    match und::check_model(&staged, &names, e, &a) {
        Ok(_) => {}
        Err(ExportError::CheckFailed(reason)) => return Ok(Err(reason)),
        Err(err) => return Ok(Err(err.to_string())),
    }
    if e.views == ViewsMode::Cover && total.uncovered > 0 {
        return Ok(Err(format!(
            "{} usable source pixel(s) are in no written view (full-coverage mode)",
            total.uncovered
        )));
    }
    counts.insert("photos_written".into(), e.images.len() as u64);
    counts.insert("photos_not_written".into(), e.not_written.len() as u64);
    counts.insert("views_written".into(), views);
    counts.insert("valid_pixels".into(), valid);
    counts.insert("pixels_low_support".into(), low);
    counts.insert("pixels_subdivided".into(), sub);
    counts.insert("source_pixels_usable".into(), total.usable);
    counts.insert("source_pixels_covered".into(), total.covered);
    counts.insert("source_pixels_outside_region".into(), total.outside_region);
    counts.insert("source_pixels_lost_to_support".into(), total.lost_to_support);
    counts.insert("source_pixels_not_covered".into(), total.uncovered);
    Ok(Ok((files, counts)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Vector2;
    use parallaxcraft_camera::CameraModel as _;
    use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

    /// The colour of a ray: two bands follow its unit direction, one is constant.
    fn colour(ray: &nalgebra::Vector3<f64>) -> [u8; 3] {
        let d = ray.normalize();
        let band = |v: f64| (128.0 + 120.0 * v).round().clamp(0.0, 255.0) as u8;
        [band(d.x), band(d.y), 77]
    }

    /// A written image carries its camera: a photo coloured by the direction of each pixel's
    /// ray, written through its pinhole and through virtual views of a wide fisheye, gives each
    /// valid written pixel the colour of that pixel's own ray (within the rounding of the
    /// resampling); a pixel outside the photo is transparent black; the hole of the usable region
    /// colours no valid pixel.
    #[test]
    fn undistorted_pixels_carry_their_camera() {
        let (w, h) = (96u32, 72u32);
        let frame = FrameTerms {
            cx: 2.5,
            cy: -1.5,
            k1: -0.12,
            k2: 0.02,
            p1: 0.002,
            b1: 1.5,
            ..FrameTerms::pinhole(80.0)
        };
        let fisheye = FrameTerms { cx: 0.5, k1: 0.01, ..FrameTerms::pinhole(30.0) };
        for (model, terms) in [(CameraModelKind::Frame, frame), (CameraModelKind::Fisheye, fisheye)] {
            let camera = Camera::new(model, w, h, terms).unwrap();
            let mut usable = ValidMask::all_valid(w, h);
            for y in 30..34 {
                for x in 60..66 {
                    usable.set(x, y, false);
                }
            }
            let mut bytes = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let ray = camera.back_project(&Vector2::new(f64::from(x), f64::from(y))).unwrap();
                    // The hole is white: it must never show.
                    let c = if usable.get(x, y) { colour(&ray.direction.into_inner()) } else { [255; 3] };
                    bytes.extend(c);
                }
            }
            let table = warp::srgb_to_linear();
            let rgba = photo_rgba(3, &bytes, &usable);
            let photo = Photo { width: w, height: h, rgba: &rgba };
            let settings = ViewSettings {
                principal_point: PrincipalPoint::Kept,
                pixels: parallaxcraft_camera::pinhole::Pixels::Kept,
                views: ViewsMode::Cover,
            };
            let views = und::views_of(&camera, &|x, y| usable.get(x, y), ImageId(1), &settings).unwrap();
            assert_eq!(
                views.len() > 1,
                model == CameraModelKind::Fisheye,
                "{model:?}: {} views",
                views.len()
            );
            let (mut checked, mut worst) = (0, 0i32);
            for g in &views {
                let view = PinholeView { camera: g.camera, rotation: g.rotation };
                let warped = view_warp::cpu(&photo, &camera, &view);
                let (rgba, valid) = (view_bytes(&warped, &table), warped.valid);
                let (vw, vh) = g.camera.size();
                for y in 0..vh {
                    for x in 0..vw {
                        let k = (y * vw + x) as usize;
                        let px = &rgba[4 * k..4 * k + 4];
                        if !valid[k] {
                            assert_eq!(px, [0, 0, 0, 0], "{model:?} {}: an invalid pixel", g.face);
                            continue;
                        }
                        assert_eq!(px[3], 255);
                        assert!(px[..3] != [255; 3], "{model:?} {}: the hole shows at {x},{y}", g.face);
                        let want = colour(&view.ray(&Vector2::new(f64::from(x), f64::from(y))));
                        for b in 0..2 {
                            worst = worst.max((i32::from(px[b]) - i32::from(want[b])).abs());
                        }
                        checked += 1;
                    }
                }
            }
            assert!(checked > (w * h / 2) as usize, "{model:?}: {checked} valid pixels");
            assert!(worst <= 3, "{model:?}: a written pixel is {worst} levels from the colour of its ray");
        }
    }
}
