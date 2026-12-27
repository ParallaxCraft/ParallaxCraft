//! C12 camera export (MVP-C12; plans/fv/formats.md §7.2 row "Cameras and sparse model", rules
//! "Staged export", "Export stage contract", "Byte-reproducible (D24)"; §3.8 "Export
//! transform"). An export step: the oriented cameras of one component, in the model frame, as
//! our camera JSON (always) and a COLMAP text model (only when every calibration maps exactly),
//! in a new folder at the step's path. The writers, the mapping, and the check are in
//! `parallaxcraft-formats` (`camera`) and `craft-colmap`; this module has the task contracts.
//!
//! # Tasks
//!
//! | Kind | Failure kind | Split | Output |
//! | --- | --- | --- | --- |
//! | `c12.export` | required; declared outcome `unrepresentable` | one | [`ExportOutcome`]: it makes the writer input ([`PlanOutcome`]: the component, its calibrations and poses, the tie points with their observations, the export transform, the photo path mappings, every output name, and the COLMAP choice; or the refusal), encodes every file, and checks the set in memory with the export check of formats |
//!
//! The undistorted-images mode writes the pixels of every photo, so it keeps a split by photo
//! with a plan task before it and a check task after it ([`undistorted`]).
//!
//! No kind accepts reduced input. A refusal that the plan finds (no oriented image, several
//! components and none named, a model frame of another orientation, a photo path that the
//! camera JSON cannot hold) ends the step `no_valid_solution` with the reason, and nothing is
//! published. A format limit found while encoding is `unrepresentable`. A staged set that fails
//! its check ends `no_valid_solution`. The engine publishes the checked set.
//!
//! References (plans/fv/platform.md §3.4): in the undistorted mode the plan needs the usable
//! region of each written photo, an image task's output its image, mask and valid-pixel files.
//!
//! # Inputs
//!
//! The image list (C1: the photo paths, labels, Exif orientations, pinned content hashes), the
//! orientation (C3), and the model frame (C4), which must belong to this orientation and
//! component. The observations of the tie points come from the matches (C2) that the
//! orientation names as its input, their colours from the feature sets of its cameras
//! ([`super::tie_colours`], the same colours as in the point export and the 3D view). The task's
//! parameters hold everything that changes the bytes: the destination (the camera JSON
//! paths are relative to it), the image root, the mode, the shift, and the component.
//!
//! # Photo hash check
//!
//! Before publication, in [`StagePackage::assemble`] (so also when every task output came from
//! an earlier run), each mapped photo is read through its source root and hashed against the
//! hash that the orientation pinned. A changed photo is "source changed", an unreadable one a
//! storage failure: neither is published as a usable link.
//!
//! # Step parameters (`info::C12`)
//!
//! `mode` (`original_photos`, no default), `names` (`file`, the default: COLMAP image names are
//! the photo paths relative to `image_root`, which has no default; `label`: the image labels, no
//! image root), `tie_points` (`on`, the default: COLMAP `points3D.txt` with its tracks and the
//! observations of `images.txt`; `off`: both written with no point and no observation), `shift`
//! (x,y,z in file units, default 0,0,0), `component` (`largest`, the default, or a local component
//! id: with none the component of the model frame of C4, which is the largest by default). Every value is a parameter of the task that plans, so of
//! its cache key.
//!
//! # Decisions where the plan is silent (bead pxc-inf, open points)
//!
//! - One step writes both formats: the camera JSON always, COLMAP when every calibration maps
//!   exactly. A refused COLMAP part is a warning and a fact of the result
//!   (`colmap: refused: <reason>`); the step still ends `ok` (or `partial` for a partial input).
//! - FULL_OPENCV by the value of k3 (not its term state): the projection is the same when k3 = 0.
//! - Images of the block that the component does not hold are listed in the camera JSON with no
//!   pose and a reason: the reason of the orientation, or `in_other_component: <id>`.
//! - The image root is stated in the result only, never in a file (it can hold a user name, D24).
//! - Names by label (bead pxc-nqf): the label is a name for the line, never the image identity
//!   (the camera JSON maps COLMAP image ids to our ids); two images with one label, or a label
//!   that the line cannot hold, refuse the COLMAP part with the reason.
//! - `tie_points = off` reads no matches and writes no point; the camera JSON holds no point in
//!   either case.

mod undistorted;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use parallaxcraft_artifact::orientation::{Component, Review, TiePoint};
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_formats::ExportError;
use parallaxcraft_formats::camera::{
    self as cam, CameraExport, CameraFormat, CameraPlan, ColmapEncoding, ExportImage, ExportPoint,
    Observation, SensorCalibration,
};
use parallaxcraft_formats::encode::StagedFile;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, FrameStatus, ImageId, LocalId, Resources, SolutionStatus};
use rayon::prelude::*;

use super::c01_ingest::{Inventory, read_inventory};
use super::c02_match::read_match_tracks;
use super::c03_orient::read_orientation;
use super::c04_model_frame::{ModelFrameState, put_hand_param, read_state, with_task_frame};
use super::export_set::{
    self, CheckedExport, EXPORT_RESOURCES, ExportOutcome, PARAM_MEMORY, PhotoLink, Staging, check_and_write,
    declared_memory, export_failure, export_task, model_frame_transform, product_header, put_outcome, usable,
    wrong_input,
};
use super::tie_colours::tie_point_colours;
use crate::info::{
    C12 as INFO, CAMERA_FORMAT, CAMERA_NAMES, FORMAT_COLMAP, FORMAT_XML, MODE_ORIGINAL, MODE_UNDISTORTED,
    NAMES_FILE, NAMES_LABEL, StageInfo,
};
use crate::stage::{Assembled, DESTINATION, ExportSummary, Planned, StageError, StageInputs, StagePackage};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The version of the kinds of this stage: the method and checks of `parallaxcraft-formats`
/// (`camera`, with its format profile) and of this adapter (4: the outputs of the undistorted
/// mode declare the artifacts they name, pxc-tqf8; 5: the tie points have their photo colours,
/// pxc-o83tz; 6: its plan refuses names that differ only in case).
pub const KERNEL_VERSION: u32 = 6;

/// The largest photo that the hash check reads.
const MAX_PHOTO_BYTES: u64 = 1 << 31;

/// The writer input of the export, or the refusal.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanOutcome {
    Planned { export: Box<CameraExport>, plan: CameraPlan, photos: Vec<PhotoLink>, limits: Vec<String> },
    Refused { reason: String },
}

fn invalid(detail: impl Into<String>) -> StageError {
    StageError::Invalid(detail.into())
}

/// The step settings that the task reads, checked.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub destination: String,
    pub names: Names,
    pub tie_points: bool,
    pub shift: [f64; 3],
    pub component: Option<u32>,
    pub colmap_encoding: ColmapEncoding,
    /// The file beside the camera JSON.
    pub format: CameraFormat,
    /// `None`: the original-photos mode.
    pub undistorted: Option<undistorted::Settings>,
}

/// How COLMAP names an image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Names {
    /// The photo path relative to this image root.
    File { image_root: String },
    /// The image label.
    Label,
}

impl Request {
    fn from_params(p: &BTreeMap<String, String>) -> Result<Self, String> {
        let get = |k: &str| p.get(k).ok_or_else(|| format!("the parameter {k} is not set"));
        let value = |k: &str| p.get(k).map(String::as_str).or_else(|| INFO.param(k).map(|s| s.default));
        let undistorted = match get("mode")?.as_str() {
            MODE_ORIGINAL => None,
            MODE_UNDISTORTED => Some(undistorted::Settings::from_params(&|k| value(k).map(str::to_string))?),
            other => return Err(format!("the mode {other:?} is not supported")),
        };
        let format = match value(CAMERA_FORMAT) {
            Some(FORMAT_COLMAP) => CameraFormat::Colmap,
            Some(FORMAT_XML) if undistorted.is_none() => CameraFormat::Xml,
            Some(FORMAT_XML) => return Err(format!("format = {FORMAT_XML} writes original photos only")),
            other => return Err(format!("the format {other:?} is not colmap or xml")),
        };
        let names = match value(CAMERA_NAMES) {
            // The undistorted mode names the images it writes, the camera XML by label: the
            // COLMAP name says nothing there.
            _ if undistorted.is_some() || format == CameraFormat::Xml => Names::Label,
            Some(NAMES_FILE) => Names::File { image_root: get("image_root")?.clone() },
            Some(NAMES_LABEL) if p.contains_key("image_root") => {
                return Err("image_root has no effect with names = label".into());
            }
            Some(NAMES_LABEL) => Names::Label,
            other => return Err(format!("the names {other:?} are not file or label")),
        };
        let tie_points = match value("tie_points") {
            Some("on") => true,
            Some("off") => false,
            other => return Err(format!("tie_points {other:?} is not on or off")),
        };
        let shift_text = value("shift").unwrap_or("0,0,0");
        let words: Vec<&str> = shift_text.split(',').collect();
        let mut shift = [0.0; 3];
        if words.len() != 3 {
            return Err(format!("{shift_text:?} is not a shift x,y,z"));
        }
        for (slot, word) in shift.iter_mut().zip(words) {
            *slot = word
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("{shift_text:?} is not a shift x,y,z"))?;
        }
        let component = match p.get("component").filter(|c| c.as_str() != "largest") {
            Some(c) => Some(c.parse().map_err(|_| format!("the component {c:?} is not a local id"))?),
            None => None,
        };
        let colmap_encoding = match value("colmap_encoding") {
            Some("text") => ColmapEncoding::Text,
            Some("binary") => ColmapEncoding::Binary,
            other => return Err(format!("colmap_encoding {other:?} is not text or binary")),
        };
        Ok(Request {
            destination: get(DESTINATION)?.clone(),
            names,
            tie_points,
            shift,
            component,
            colmap_encoding,
            format,
            undistorted,
        })
    }

    fn params(&self) -> BTreeMap<String, String> {
        let mode = if self.undistorted.is_some() { MODE_UNDISTORTED } else { MODE_ORIGINAL };
        let mut p = BTreeMap::from([
            ("mode".to_string(), mode.to_string()),
            (DESTINATION.to_string(), self.destination.clone()),
            ("tie_points".to_string(), if self.tie_points { "on" } else { "off" }.to_string()),
            ("shift".to_string(), format!("{},{},{}", self.shift[0], self.shift[1], self.shift[2])),
        ]);
        if self.format == CameraFormat::Xml {
            p.insert(CAMERA_FORMAT.into(), FORMAT_XML.into());
        }
        match &self.names {
            _ if self.undistorted.is_some() || self.format == CameraFormat::Xml => {}
            Names::File { image_root } => {
                p.insert(CAMERA_NAMES.into(), NAMES_FILE.into());
                p.insert("image_root".into(), image_root.clone());
            }
            Names::Label => {
                p.insert(CAMERA_NAMES.into(), NAMES_LABEL.into());
            }
        }
        if let Some(c) = self.component {
            p.insert("component".into(), c.to_string());
        }
        // Text keeps the parameters (so the keys) of the text-only export.
        if self.colmap_encoding == ColmapEncoding::Binary {
            p.insert("colmap_encoding".into(), "binary".into());
        }
        if let Some(u) = &self.undistorted {
            p.extend(u.params().map(|(k, v)| (k.to_string(), v)));
        }
        p
    }
}

/// Joins a source root and a relative path with `/`.
fn photo_file(root: &str, path: &str) -> String {
    format!("{}/{}", root.trim_end_matches(['/', '\\']), path)
}

/// The component that the export writes, or the reason of the refusal.
fn chosen_component<'a>(
    orientation: &ContentHash,
    components: &'a [Component],
    state: &ModelFrameState,
    request: &Request,
) -> Result<&'a Component, String> {
    let component = match (request.component, components) {
        (Some(id), _) => components
            .iter()
            .find(|c| c.id.0 == id)
            .ok_or_else(|| format!("unknown_component: the orientation has no component {id}"))?,
        (None, []) => return Err("no_valid_solution: the orientation has no component".into()),
        // None named: the component of the model frame (the largest by default, or the one the
        // user set it for); the others are reported by the model frame, not a stop.
        (None, several) => several.iter().find(|c| c.id.0 == state.component).ok_or_else(|| {
            format!(
                "the model frame belongs to component {}, which this orientation does not have: set the model frame of this orientation first",
                state.component
            )
        })?,
    };
    if state.orientation != *orientation || state.component != component.id.0 {
        return Err(format!(
            "the model frame belongs to component {} of orientation {}, not to component {} of {orientation}: set the model frame of this orientation first",
            state.component, state.orientation, component.id.0
        ));
    }
    Ok(component)
}

/// The writer input from the bound products (a pure function of its inputs). `component`: the one
/// of `components` to write; `colours`: of its tie points, in their order, when the request
/// writes them.
#[allow(clippy::too_many_arguments)]
fn build_export(
    inventory: &Inventory,
    content: &ProductContent,
    components: &[Component],
    component: &Component,
    review: &Review,
    state: &ModelFrameState,
    tracks: &Tracks,
    colours: &[[u8; 3]],
    request: &Request,
) -> Result<PlanOutcome, TaskFailure> {
    let refuse = |reason: String| Ok(PlanOutcome::Refused { reason });
    // Q of the file: the rotation that maps the internal frame of the component to the model
    // frame (the Q trap of `model_frame_transform`). The shift comes last: `d = t − shift`, with
    // the frame translation `t = 0` in the model frame.
    let mut transform = model_frame_transform(state)?;
    for (d, shift) in transform.shift.iter_mut().zip(request.shift) {
        *d -= shift;
    }
    let sensors: Vec<SensorCalibration> = component
        .calibrations
        .iter()
        .map(|c| SensorCalibration {
            sensor: c.sensor,
            model: c.model,
            width: c.width,
            height: c.height,
            terms: c.terms,
            valid_radius: c.valid_radius,
            covers_image: c.covers_image,
        })
        .collect();
    let mut in_other: BTreeMap<ImageId, LocalId> = BTreeMap::new();
    for c in components.iter().filter(|c| c.id != component.id) {
        for k in &c.cameras {
            in_other.insert(k.image, c.id);
        }
    }
    let not_oriented: BTreeMap<ImageId, &str> =
        review.not_oriented.iter().map(|n| (n.image, n.reason.as_str())).collect();
    let cameras: BTreeMap<ImageId, &parallaxcraft_artifact::orientation::Camera> =
        component.cameras.iter().map(|k| (k.image, k)).collect();
    let mut images = Vec::new();
    let mut photos = Vec::new();
    for record in inventory.eligible() {
        let file = photo_file(&record.source.root, &record.source.path);
        let path = match cam::relative_path(&request.destination, &file) {
            Ok(p) => p,
            Err(why) => {
                return refuse(format!(
                    "the camera JSON cannot hold the path of photo {} ({why}): choose an export folder from which the photos can be named",
                    record.label
                ));
            }
        };
        let (pose, reason) = match cameras.get(&record.id) {
            Some(k) => {
                if k.content != record.content.hash {
                    return Err(TaskFailure::SourceChanged(format!(
                        "image {} ({}) has other bytes in the image list ({}) than the orientation pinned ({})",
                        record.id, record.label, record.content.hash, k.content
                    )));
                }
                photos.push(PhotoLink {
                    image: record.id,
                    root: record.source.root.clone(),
                    path: record.source.path.clone(),
                    hash: k.content,
                });
                (Some(k.pose), None)
            }
            None => {
                let reason = match (in_other.get(&record.id), not_oriented.get(&record.id)) {
                    (Some(c), _) => format!("in_other_component: {}", c.0),
                    (None, Some(r)) => (*r).to_string(),
                    (None, None) => "not_oriented: the orientation has no result for this image".into(),
                };
                (None, Some(reason))
            }
        };
        images.push(ExportImage {
            image: record.id,
            label: record.label.clone(),
            sensor: record.sensor,
            width: record.content.width,
            height: record.content.height,
            exif_orientation: u16::from(record.content.metadata.orientation.0),
            path,
            colmap_name: match &request.names {
                Names::File { image_root } => cam::path_under(image_root, &file),
                Names::Label => Ok(record.label.clone()),
            },
            pose,
            reason,
        });
    }
    if let Some(k) = component.cameras.iter().find(|k| !images.iter().any(|i| i.image == k.image)) {
        return Err(wrong_input(format!(
            "the oriented image {} is not an eligible image of the image list",
            k.image
        )));
    }
    let mut points = Vec::new();
    if request.tie_points {
        if colours.len() != component.points.len() {
            return Err(wrong_input(format!(
                "{} colours for {} tie points",
                colours.len(),
                component.points.len()
            )));
        }
        points.reserve_exact(component.points.len());
        for (p, &colour) in component.points.iter().zip(colours) {
            let obs = point_observations(p, tracks.get(&p.track).map_or(&[][..], |o| &o[..]))?;
            points.push(ExportPoint { track: p.track, x: p.x, colour, observations: obs });
        }
    }
    let export = CameraExport {
        component: component.id,
        frame_status: FrameStatus::ScaleNotKnown,
        frame: "model".into(),
        transform,
        shift: request.shift,
        sensors,
        images,
        points,
        colmap_encoding: request.colmap_encoding,
        format: request.format,
    };
    let plan = match cam::plan(&export) {
        Ok(p) => p,
        Err(ExportError::Refused(r)) => return refuse(r),
        Err(e) => return Err(wrong_input(e.to_string())),
    };
    // A partial orientation makes the export partial, with its limits; so do principal points and
    // focal lengths per photo, which the files cannot hold yet.
    let mut limits = Vec::new();
    if content.solution_status != SolutionStatus::Complete {
        limits.extend(content.limits.iter().map(|l| l.code.clone()));
        if limits.is_empty() {
            limits.push("partial_orientation".into());
        }
    }
    // The files hold one calibration per sensor: a photo's own principal point (C3
    // `principal_point` = `photo`) is written as its sensor's mean (pxc-tc84).
    let own = component.cameras.iter().filter(|k| k.principal != [0.0, 0.0]).count();
    if own > 0 {
        limits.push(format!(
            "principal_point_per_photo_not_written: {own} cameras have their own principal point; the files give each its sensor's mean"
        ));
    }
    // A photo's own focal length (C3 `focal_length` = `photo`) likewise: its sensor's f.
    let own = component.cameras.iter().filter(|k| k.focal != 0.0).count();
    if own > 0 {
        limits.push(format!(
            "focal_length_per_photo_not_written: {own} cameras have their own focal length; the files give each its sensor's"
        ));
    }
    Ok(PlanOutcome::Planned { export: Box::new(export), plan, photos, limits })
}

/// The observations of a tie point, one per support image: the one the product names
/// (pxc-lhdp). Its pixel is the product's own where the orientation added it to the track (a join
/// of tracks, a loop or link match, an attached image, the track extension), else that of the
/// matches track's observation at its location. The matches track of the id may lack it, or hold
/// another observation in the same image (one of a joined track's); a track the orientation made
/// is not in the matches at all (`track` empty).
fn point_observations(
    p: &TiePoint,
    track: &[(ImageId, u32, [f64; 2])],
) -> Result<Vec<Observation>, TaskFailure> {
    if p.locations.len() != p.support.len() {
        return Err(wrong_input(format!(
            "track {} has {} support images and {} locations",
            p.track,
            p.support.len(),
            p.locations.len()
        )));
    }
    p.support
        .iter()
        .zip(&p.locations)
        .map(|(image, &location)| {
            let added = p.added.iter().find(|a| a.image == *image).map(|a| a.pixel);
            added
                .or_else(|| track.iter().find(|o| o.0 == *image && o.1 == location).map(|o| o.2))
                .map(|pixel| Observation { image: *image, pixel })
                .ok_or_else(|| {
                    wrong_input(format!("track {} has no observation in a support image", p.track))
                })
        })
        .collect()
}

/// The observations of each track by track id: image, location and stored-grid pixel.
pub type Tracks = BTreeMap<u32, Vec<(ImageId, u32, [f64; 2])>>;

/// The observations of every track of a matches product: image, location and stored-grid pixel.
fn read_tracks(store: &dyn ArtifactStore, matches: &ContentHash) -> Result<Tracks, TaskFailure> {
    let tracks = read_match_tracks(store, matches)?;
    let images = &tracks.header.images;
    let mut out = BTreeMap::new();
    for (k, &(first, len)) in tracks.spans.iter().enumerate() {
        let range = first as usize..first as usize + len as usize;
        let observations = tracks
            .observations
            .get(range)
            .ok_or_else(|| wrong_input(format!("{matches}: track {k} span")))?;
        let mut obs = Vec::with_capacity(observations.len());
        for o in observations {
            let image = images
                .get(o.image as usize)
                .ok_or_else(|| wrong_input(format!("{matches}: image index {}", o.image)))?;
            obs.push((image.image, o.location, [f64::from(o.x), f64::from(o.y)]));
        }
        out.insert(k as u32, obs);
    }
    Ok(out)
}

#[derive(Debug)]
struct ExportKind;

static EXPORT: ExportKind = ExportKind;
static KINDS: [&dyn TaskKind; 5] =
    [&EXPORT, &undistorted::PLAN, &undistorted::IMAGE, &undistorted::MODEL, &undistorted::CHECK];

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo { id, version: KERNEL_VERSION, required: true, input_errors: &[], variants: 1 }
}

/// The inputs of the task that plans, read: the writer input from the image list, the
/// orientation and the model frame, with the request and the image list.
fn writer_input(
    input: &TaskInput,
    env: &dyn TaskEnv,
) -> Result<(Request, Inventory, PlanOutcome), TaskFailure> {
    let [inventory, orientation, state] = input.inputs.as_slice() else {
        return Err(wrong_input("three inputs: the image list, the orientation, the model frame"));
    };
    let request = Request::from_params(&input.params).map_err(wrong_input)?;
    let store = env.store();
    let inputs = tracing::info_span!("read_inputs").entered();
    let inventory = read_inventory(store, inventory)?;
    let (content, components, review) = read_orientation(store, orientation)?;
    let state = with_task_frame(read_state(store, state)?, &input.params)?;
    drop(inputs);
    let matches = content
        .inputs
        .iter()
        .find(|i| i.role == "c02")
        .map(|i| i.hash)
        .ok_or_else(|| wrong_input(format!("the orientation {orientation} names no matches")))?;
    env.check_cancel()?;
    let _build = tracing::info_span!("plan").entered();
    let component = match chosen_component(orientation, &components, &state, &request) {
        Ok(c) => c,
        Err(reason) => return Ok((request, inventory, PlanOutcome::Refused { reason })),
    };
    // The colours before the tracks: what they read is gone when the tracks are held.
    let (colours, tracks) = if request.tie_points {
        let colours = tie_point_colours(store, component, || env.check_cancel())?;
        (colours, read_tracks(store, &matches)?)
    } else {
        (Vec::new(), Tracks::new())
    };
    let outcome = build_export(
        &inventory,
        &content,
        &components,
        component,
        &review,
        &state,
        &tracks,
        &colours,
        &request,
    )?;
    Ok((request, inventory, outcome))
}

/// The facts that the result of either mode states.
fn common_facts(
    component: LocalId,
    frame: &str,
    shift: [f64; 3],
    limits: &[String],
) -> BTreeMap<String, String> {
    let mut facts = BTreeMap::from([
        ("component".to_string(), component.0.to_string()),
        ("frame".to_string(), format!("{frame} (scale not known, model units)")),
        ("shift".to_string(), format!("{},{},{}", shift[0], shift[1], shift[2])),
    ]);
    if !limits.is_empty() {
        facts.insert("input_limits".into(), limits.join(", "));
    }
    facts
}

impl TaskKind for ExportKind {
    fn info(&self) -> KindInfo {
        kind_info("c12.export")
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { memory: MEMORY_BASE, ..EXPORT_RESOURCES }]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let (export, plan, photos, limits) = match writer_input(input, env)?.2 {
            PlanOutcome::Planned { export, plan, photos, limits } => (export, plan, photos, limits),
            PlanOutcome::Refused { reason } => return put_outcome(env, &ExportOutcome::Refused { reason }),
        };
        env.check_cancel()?;
        let encoded: Vec<Result<StagedFile, ExportError>> = tracing::info_span!("encode")
            .in_scope(|| plan.files.par_iter().map(|file| cam::encode(&export, &plan, file)).collect());
        let staged: Vec<StagedFile> =
            encoded.into_iter().collect::<Result<_, _>>().map_err(export_failure)?;
        env.check_cancel()?;
        let staging = Staging::open(input, env)?;
        let (checked, files) =
            check_and_write(&staging, &staged, || cam::check_camera_set(&staged, &export, &plan))?;
        let counts = match checked {
            Ok(counts) => counts,
            Err(ExportError::CheckFailed(reason)) => {
                return put_outcome(env, &ExportOutcome::CheckFailed { reason });
            }
            Err(e @ ExportError::Resource(_)) => return Err(export_failure(e)),
            Err(e) => return put_outcome(env, &ExportOutcome::CheckFailed { reason: e.to_string() }),
        };
        let mut facts = common_facts(export.component, &export.frame, export.shift, &limits);
        let colmap = match (export.format, &plan.colmap_refused) {
            (CameraFormat::Xml, _) => format!("not written: format = {FORMAT_XML} ({})", cam::CAMERA_XML),
            (CameraFormat::Colmap, None) => "written".into(),
            (CameraFormat::Colmap, Some(r)) => format!("refused: {r}"),
        };
        facts.insert("colmap".into(), colmap);
        // The settings that the files do not show: how COLMAP names the images, from which
        // root, and whether the tie points were asked for.
        for key in [CAMERA_NAMES, "image_root", "tie_points"] {
            if let Some(v) = input.params.get(key) {
                facts.insert(key.to_string(), v.clone());
            }
        }
        let summary = ExportSummary { files, counts, warnings: plan.warnings, facts };
        put_outcome(env, &ExportOutcome::Checked(Box::new(CheckedExport { summary, limits, photos })))
    }
}

/// Hashes each linked photo through its source root against the pinned hash.
///
/// It runs on the host's serial path before publication, so the photos are hashed on a few
/// threads at once and no copy of their bytes is kept (pxc-0pxo: 28 photos one after the
/// other made much of C12's time on `phone-28`). The first failure in the photo order is the
/// one reported, as a check one photo after the other would report it.
pub fn check_photos(photos: &[PhotoLink]) -> Result<(), StageError> {
    let never = AtomicBool::new(false);
    let mut roots: BTreeMap<&str, cap_std::fs::Dir> = BTreeMap::new();
    for p in photos {
        if !roots.contains_key(p.root.as_str()) {
            let dir =
                cap_std::fs::Dir::open_ambient_dir(&p.root, cap_std::ambient_authority()).map_err(|e| {
                    StageError::Unavailable(format!("the source cannot be read: {}: {e}", p.root))
                })?;
            roots.insert(p.root.as_str(), dir);
        }
    }
    let check = |p: &PhotoLink| -> Result<(), StageError> {
        let Some(dir) = roots.get(p.root.as_str()) else { return Ok(()) };
        let (hash, _) =
            parallaxcraft_store::source::hash_source(dir, Path::new(&p.path), MAX_PHOTO_BYTES, &never)
                .map_err(|e| {
                    StageError::Unavailable(format!(
                        "the source cannot be read: {}: {e}",
                        photo_file(&p.root, &p.path)
                    ))
                })?;
        if hash != p.hash {
            return Err(StageError::Unavailable(format!(
                "the source changed: {} has the hash {hash}, the orientation pinned {}",
                photo_file(&p.root, &p.path),
                p.hash
            )));
        }
        Ok(())
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, CHECK_THREADS)
        .min(photos.len().max(1));
    if threads <= 1 {
        return photos.iter().try_for_each(check);
    }
    // Photo k goes to thread k % threads; each thread stops at its own first failure, and the
    // failure of the lowest photo index is the result.
    let failures: Vec<(usize, StageError)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let check = &check;
                scope.spawn(move || {
                    photos
                        .iter()
                        .enumerate()
                        .skip(t)
                        .step_by(threads)
                        .find_map(|(k, p)| check(p).err().map(|e| (k, e)))
                })
            })
            .collect();
        // A thread that stopped checks nothing: that is a failure, never a pass.
        handles
            .into_iter()
            .filter_map(|h| {
                h.join().unwrap_or_else(|_| {
                    Some((usize::MAX, StageError::Unavailable("the photo hash check stopped".into())))
                })
            })
            .collect()
    });
    match failures.into_iter().min_by_key(|(k, _)| *k) {
        Some((_, e)) => Err(e),
        None => Ok(()),
    }
}

/// The most threads that [`check_photos`] hashes on.
const CHECK_THREADS: usize = 8;

/// The memory of the export task beside what its products hold: the code, the image list, the
/// camera records.
const MEMORY_BASE: u64 = 256 << 20;
/// The bytes the task holds for an image (its records in each file and in the check), for a tie
/// point (the component's record, the point lines of the files), and, with tie points, for an
/// observation (the tracks, the observation in the files and in the check's reading of them).
const IMAGE_BYTES: u64 = 64 << 10;
const TIE_POINT_BYTES: u64 = 512;
const OBSERVATION_BYTES: u64 = 192;

/// The peak memory of the export task from the counts of the bound orientation and its matches
/// (pxc-xbq1): the task reads the components whole, and with tie points the tracks, and holds the
/// files and the check's reading of them in memory.
fn plan_memory(inputs: &StageInputs<'_>, request: &Request) -> Result<u64, StageError> {
    let orientation = product_header(inputs.store, &bound(inputs, "c03")?)?;
    let images = usable(&orientation, "oriented_images") + usable(&orientation, "not_oriented");
    let tie_points = usable(&orientation, "tie_points");
    let observations = match orientation.inputs.iter().find(|r| r.role == "c02") {
        Some(matches) if request.tie_points => {
            usable(&product_header(inputs.store, &matches.hash)?, "observations")
        }
        _ => 0,
    };
    Ok(MEMORY_BASE + images * IMAGE_BYTES + tie_points * TIE_POINT_BYTES + observations * OBSERVATION_BYTES)
}

/// The C12 stage package.
#[derive(Debug)]
pub struct CamerasPackage;

pub static STAGE: CamerasPackage = CamerasPackage;

fn bound(inputs: &StageInputs<'_>, read: &str) -> Result<ContentHash, StageError> {
    inputs.reads.get(read).copied().ok_or_else(|| invalid(format!("{read} is not bound")))
}

impl StagePackage for CamerasPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    /// The camera file names each photo by its path: a relink gives it a new key.
    fn writes_source_locations(&self) -> bool {
        true
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let request = Request::from_params(inputs.settings).map_err(invalid)?;
        let bound = || Ok(vec![bound(inputs, "c01")?, bound(inputs, "c03")?, bound(inputs, "c04")?]);
        if request.undistorted.is_some() {
            return undistorted::plan_round(inputs, bound, request.params());
        }
        let mut params = request.params();
        params.insert(PARAM_MEMORY.to_string(), plan_memory(inputs, &request)?.to_string());
        put_hand_param(inputs, &mut params)?;
        Ok(Planned { tasks: vec![export_task(&EXPORT, bound()?, params)], complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        if let Some(reason) = undistorted::refusal(inputs)? {
            return Ok(Assembled::NoValidSolution { reason });
        }
        export_set::assemble(inputs, |export| check_photos(&export.photos))
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_artifact::orientation::AddedObservation;

    use super::*;

    /// A tie point's observations are the ones the product names (pxc-lhdp): an added one by its
    /// own pixel, the others by image and location in the matches track, never another
    /// observation of that track in the same image (a joined track's). A support image with
    /// neither is refused, as is a support without a location each.
    #[test]
    fn tie_point_observations_are_the_products_own() {
        let point = |support: &[u64], locations: &[u32], added: &[(u64, [f64; 2])]| TiePoint {
            track: 3,
            x: [0.0; 3],
            support: support.iter().map(|&i| ImageId(i)).collect(),
            solved: vec![],
            max_error_px: 0.0,
            max_error_normalised: 0.0,
            angle_deg: 0.0,
            mean_scale: 0.0,
            uncertainty_ratio: None,
            uncertainty_capped: false,
            locations: locations.to_vec(),
            others: vec![],
            added: added.iter().map(|&(i, pixel)| AddedObservation { image: ImageId(i), pixel }).collect(),
        };
        // The matches track: image 1 at location 4, image 2 at locations 5 and 6.
        let track = [(ImageId(1), 4, [1.0, 1.0]), (ImageId(2), 5, [2.0, 2.0]), (ImageId(2), 6, [3.0, 3.0])];
        let pixels = |p: &TiePoint, track: &[(ImageId, u32, [f64; 2])]| {
            point_observations(p, track).map(|o| o.iter().map(|o| (o.image.0, o.pixel)).collect::<Vec<_>>())
        };
        // Image 2 by its location 6, image 9 (a joined track's, not in this track) added.
        let joined = point(&[1, 2, 9], &[4, 6, 0], &[(9, [9.0, 9.5])]);
        assert_eq!(pixels(&joined, &track).unwrap(), [(1, [1.0, 1.0]), (2, [3.0, 3.0]), (9, [9.0, 9.5])]);
        // An added observation in an image the matches track also holds: the product's pixel.
        let moved = point(&[1, 2], &[4, 7], &[(2, [7.0, 7.5])]);
        assert_eq!(pixels(&moved, &track).unwrap(), [(1, [1.0, 1.0]), (2, [7.0, 7.5])]);
        // A track the orientation made: all added.
        let made = point(&[4, 5], &[1, 2], &[(4, [4.0, 4.0]), (5, [5.0, 5.0])]);
        assert_eq!(pixels(&made, &[]).unwrap(), [(4, [4.0, 4.0]), (5, [5.0, 5.0])]);
        assert!(pixels(&point(&[1, 2], &[4, 7], &[]), &track).is_err());
        assert!(pixels(&point(&[1, 2], &[4], &[]), &track).is_err());
    }

    /// Every C12 setting reaches the request that the task reads, and so the task's
    /// parameters (its cache key): another value gives other parameters, and the parameters
    /// read back give the same request. The text encoding keeps the keys of the text-only export.
    #[test]
    fn each_setting_reaches_the_plan_key() {
        let base = |mode: &str| {
            let mut p = BTreeMap::from([
                ("mode".to_string(), mode.to_string()),
                (DESTINATION.to_string(), "/out".to_string()),
            ]);
            if mode == MODE_ORIGINAL {
                p.insert("image_root".into(), "/photos".into());
            }
            p
        };
        let original = Request::from_params(&base(MODE_ORIGINAL)).unwrap();
        assert!(!original.params().contains_key("colmap_encoding"));
        let undistorted = Request::from_params(&base(MODE_UNDISTORTED)).unwrap();
        assert_ne!(original.params(), undistorted.params());
        let cases = [
            (MODE_ORIGINAL, "colmap_encoding", "binary"),
            (MODE_ORIGINAL, "format", "xml"),
            (MODE_UNDISTORTED, "colmap_encoding", "binary"),
            (MODE_UNDISTORTED, "principal_point", "centred"),
            (MODE_UNDISTORTED, "pixels", "square"),
            (MODE_UNDISTORTED, "views", "one_cropped"),
            (MODE_UNDISTORTED, "image_format", "jpeg"),
            (MODE_UNDISTORTED, "image_format", "tiff"),
            (MODE_UNDISTORTED, "jpeg_quality", "75"),
        ];
        for (mode, key, value) in cases {
            let first = Request::from_params(&base(mode)).unwrap();
            let mut p = base(mode);
            p.insert(key.into(), value.into());
            let r = Request::from_params(&p).unwrap();
            assert_ne!(r, first, "{key} = {value}");
            assert_ne!(r.params(), first.params(), "{key} = {value}: the key");
            assert_eq!(r.params().get(key).map(String::as_str), Some(value), "{key}");
            assert_eq!(Request::from_params(&r.params()).unwrap(), r, "{key} = {value}: read back");
        }
    }

    /// `format = xml` needs no image root, and refuses the COLMAP settings and the undistorted
    /// mode, where it would write nothing they say.
    #[test]
    fn camera_xml_settings_are_checked() {
        let p = |pairs: &[(&str, &str)]| {
            INFO.checked_params(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect())
        };
        assert!(p(&[("mode", MODE_ORIGINAL), (CAMERA_FORMAT, FORMAT_XML)]).is_ok());
        assert!(p(&[("mode", MODE_ORIGINAL)]).is_err(), "COLMAP by file needs the image root");
        for key in ["image_root", "tie_points", "colmap_encoding"] {
            let v = if key == "image_root" { "/photos" } else { "on" };
            assert!(p(&[("mode", MODE_ORIGINAL), (CAMERA_FORMAT, FORMAT_XML), (key, v)]).is_err(), "{key}");
        }
        assert!(p(&[("mode", MODE_UNDISTORTED), (CAMERA_FORMAT, FORMAT_XML)]).is_err());
    }

    /// `largest` is the default component: the same request, the same task key, as none named;
    /// an id reaches the request and the key.
    #[test]
    fn component_largest_is_the_default_and_an_id_reaches_the_key() {
        let base = BTreeMap::from([
            ("mode".to_string(), MODE_ORIGINAL.to_string()),
            (DESTINATION.to_string(), "/out".to_string()),
            (CAMERA_NAMES.to_string(), NAMES_LABEL.to_string()),
        ]);
        let none = Request::from_params(&base).unwrap();
        let mut p = base.clone();
        p.insert("component".into(), "largest".into());
        let largest = Request::from_params(&p).unwrap();
        assert_eq!((largest.component, largest.params()), (None, none.params()));
        p.insert("component".into(), "4".into());
        let four = Request::from_params(&p).unwrap();
        assert_eq!(four.component, Some(4));
        assert_ne!(four.params(), none.params());
    }

    /// The photo check on several threads: every photo is checked, and of two changed photos
    /// the first in the photo order is reported, as a check one after the other reports it.
    #[test]
    fn photo_check_finds_the_first_changed_photo() {
        let dir = std::env::temp_dir().join(format!("pxc-c12-photos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let root = dir.to_string_lossy().into_owned();
        let mut photos: Vec<PhotoLink> = (0..12u64)
            .map(|k| {
                let bytes = vec![k as u8; 1000 + k as usize];
                std::fs::write(dir.join(format!("p{k}.jpg")), &bytes).unwrap();
                PhotoLink {
                    image: ImageId(k),
                    root: root.clone(),
                    path: format!("p{k}.jpg"),
                    hash: parallaxcraft_artifact::plain_hash(&bytes),
                }
            })
            .collect();
        assert!(check_photos(&photos).is_ok());
        for k in [9, 5] {
            std::fs::write(dir.join(format!("p{k}.jpg")), b"changed").unwrap();
        }
        let e = check_photos(&photos).unwrap_err().to_string();
        assert!(e.contains("source changed") && e.contains("p5.jpg"), "{e}");
        photos.truncate(5);
        assert!(check_photos(&photos).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
