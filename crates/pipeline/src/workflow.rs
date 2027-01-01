//! The typed workflow model (D21; app subplan §2.7 W7 steps 1, 2, 5, "Pipeline input rules")
//! and its one validation. The pipeline file (TOML, version 1) and its JSON form (over the CLI
//! and MCP) are front ends with no rules of their own: [`parse_toml`] and [`parse_json`] read
//! them strictly (unknown and duplicate keys are errors, at every level) into one file form,
//! which one validation checks. [`workflow_schema`] is the JSON Schema of that form, generated
//! from its Rust types: the JSON form is the TOML file with the same keys, `step` an array.
//!
//! The model has a setup part (the project, source folders, saved settings such as the C7
//! threshold) and a computation part (the ordered job steps). A setup edit after a computation
//! step is refused with the step named, never moved. Each job step binds the results it reads
//! to earlier steps by id, explicitly. A switched-off step makes nothing and never passes its
//! input on: a switched-on step that reads it reads the product of its output kind that a step
//! of its kind made, the one current product or the one the file names (`product`); the engine
//! binds it from the revision the job pins (plans/plan.md §3.4, app §2.7) and takes no newest
//! product by itself.
//!
//! Example: `examples/stub-run.toml` (the C1 to C13 graph).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use schemars::JsonSchema;
use serde::de::{Error as _, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_types::project_path::ProjectPaths;
use parallaxcraft_types::{ConfidenceFilter, ConfidenceThreshold, ContentHash, ThresholdError};

use crate::info::{INFOS, ParamKind, StepKind, stage_info};

/// The version of the pipeline file.
pub const PIPELINE_FILE_VERSION: u32 = 1;

/// The longest workflow text that a front end reads (TOML or JSON): input is hostile.
pub const MAX_WORKFLOW_BYTES: usize = 16 << 20;

/// A refused workflow: where, and why. A refused file makes no edit.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{at}: {message}")]
pub struct WorkflowError {
    /// The field path (`step[3].inputs`), or `file` for the whole file.
    pub at: String,
    pub message: String,
}

fn refuse(at: impl Into<String>, message: impl Into<String>) -> WorkflowError {
    WorkflowError { at: at.into(), message: message.into() }
}

/// Whether the run makes the project or opens it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectMode {
    Create,
    Open,
}

/// What a run does after a stage ends with no usable result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OnFailure {
    #[default]
    Stop,
    Continue,
}

/// The target project.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProjectTarget {
    /// The project path, absolute: its head file `<name>.pxc` or its data folder `<name>.files`
    /// (D20; checked when the file is read).
    pub path: PathBuf,
    pub mode: ProjectMode,
}

impl ProjectTarget {
    fn paths(&self) -> ProjectPaths {
        ProjectPaths::of(&self.path).unwrap_or_else(|_| ProjectPaths::named(&self.path, ""))
    }

    /// The project name: the file name with no extension.
    pub fn name(&self) -> String {
        self.paths().name
    }

    /// Whether `path` is part of the project: its head file, or in its data folder.
    pub fn holds(&self, path: &Path) -> bool {
        let paths = self.paths();
        path == paths.head_file() || path.starts_with(paths.folder())
    }

    /// Whether the project is there (its head file or its data folder).
    pub fn exists(&self) -> bool {
        let paths = self.paths();
        paths.head_file().exists() || paths.folder().exists()
    }
}

/// A setup edit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SetupStep {
    /// Adds a source folder to the block: the whole folder, or only `files` (relative paths
    /// with `/`, sorted, each once).
    AddImages { id: String, folder: PathBuf, files: Vec<String> },
    /// Saves a setting of a stage (C7: `dense.confidence_threshold`, canonical text of 1 to 255).
    /// `max`: C7's upper bound (`dense.confidence_max`, 1 to 255, at least the value), or none:
    /// the edit saves the range as a whole, so a step without `max` clears a saved one.
    SaveSetting {
        id: String,
        stage: String,
        key: String,
        value: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        max: Option<String>,
    },
    /// Excludes images of the block by label (`exclude`), or includes them again: they stay in
    /// the inventory with their features, and the stages after ingest do not use them.
    ExcludeImages { id: String, labels: Vec<String>, exclude: bool },
    /// Gives the work volume of a component of the current orientation by numbers, in its world
    /// frame (MVP-C4; plans/fv/app.md §6.6 "Work volume editing"). The numbers are canonical
    /// text, `x,y,z` (the centre), `lx,ly,lz` (the full side lengths), and `w,x,y,z` (the unit
    /// quaternion of the box in the world frame).
    WorkVolume { id: String, component: u32, centre: String, extents: String, rotation: String },
    /// Sets the model frame of a component by hand (pxc-gx1b; the command `model_frame.orient`):
    /// `rotation` turns the frame of its box into the frame wanted (canonical text, `w,x,y,z`, or
    /// `x,y,z` angles in degrees about X, then Y, then Z); none resets to the box's frame. The
    /// component defaults to the one of the model frame of the head. The next model frame step
    /// takes it.
    ModelOrientation { id: String, component: Option<u32>, rotation: Option<String> },
    /// Imports the masks of the block (M1-01): one mask file per photo in a folder, by a name
    /// pattern with `{filename}`; none: the import is cleared.
    ImportMasks { id: String, import: Option<parallaxcraft_types::MaskImport> },
    /// Splits a sensor of the image inventory by folder or a key field (`by`), or the `images`
    /// to a new sensor (M1-01). The sensor edits need the image inventory of an earlier ingest.
    SplitSensor { id: String, sensor: String, by: Option<String>, images: Vec<String> },
    /// Merges sensors into one.
    MergeSensors { id: String, sensors: Vec<String>, into: String },
    /// Assigns images to a sensor.
    AssignImages { id: String, images: Vec<String>, sensor: String },
    /// Sets the user setup of a sensor (camera model, start values, term states, ...); with no
    /// sensor named, of the block's only sensor (refused when it has several).
    SetSensor { id: String, sensor: Option<String>, setup: parallaxcraft_types::SetupArgs },
}

impl SetupStep {
    pub fn id(&self) -> &str {
        match self {
            SetupStep::AddImages { id, .. }
            | SetupStep::SaveSetting { id, .. }
            | SetupStep::ExcludeImages { id, .. }
            | SetupStep::WorkVolume { id, .. }
            | SetupStep::ModelOrientation { id, .. }
            | SetupStep::ImportMasks { id, .. }
            | SetupStep::SplitSensor { id, .. }
            | SetupStep::MergeSensors { id, .. }
            | SetupStep::AssignImages { id, .. }
            | SetupStep::SetSensor { id, .. } => id,
        }
    }
}

/// An output of an export step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// The expanded destination, absolute.
    pub path: PathBuf,
    /// The user allows the replacement of an existing destination.
    pub replace: bool,
}

/// A job step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStep {
    pub id: String,
    /// The stage package id (`c06`).
    pub stage: String,
    /// The switch: a switched-off step does not run.
    pub enabled: bool,
    /// For each package id the stage reads, the step id that gives it.
    pub inputs: BTreeMap<String, String>,
    /// The typed parameters of the step in canonical text (C2: [`FEATURE_LIMIT`] and
    /// [`TIE_POINT_LIMIT`], C10: [`PIXEL_SIZE`], defaults written out; C4 and C6: `component`, a
    /// local component id of the orientation). The stage reads them with its saved settings.
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    pub output: Option<Output>,
}

/// A checked workflow.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Workflow {
    pub version: u32,
    pub project: ProjectTarget,
    pub on_failure: OnFailure,
    /// The run's GPU choice (plans/speed.md §S2 rule 7), when the file states it; else the
    /// client's, else `auto`. A run setting: it chooses the variants, never a result's meaning.
    pub gpu: Option<GpuSetting>,
    /// The setup edits, in file order (switched-off ones are not here).
    pub setup: Vec<SetupStep>,
    pub steps: Vec<JobStep>,
    /// The products that switched-off steps pass on, as the file names them (`product`), by
    /// step id. A switched-off step that the file does not name here passes on the one current
    /// product of its output kind (plans/plan.md §3.4).
    pub products: BTreeMap<String, ContentHash>,
}

impl Workflow {
    /// The enabled job steps, in order.
    pub fn enabled_steps(&self) -> impl Iterator<Item = &JobStep> {
        self.steps.iter().filter(|s| s.enabled)
    }
}

/// A pipeline file (version 1): the project, the setup edits, and the job steps, in order. The
/// TOML file and its JSON form have the same keys. Unknown and duplicate keys are refused.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "PipelineFile")]
struct FileForm {
    /// The version of the pipeline file: 1.
    version: u32,
    project: ProjectForm,
    /// After a stage ends with no usable result: stop the run, or continue with the steps that
    /// do not depend on it.
    #[serde(default)]
    on_failure: OnFailure,
    /// The GPU of the run: `auto` (a real GPU when the node has one, discrete first), `off`
    /// (the CPU only), a device by the name or id that `parallaxcraft doctor` lists, or several
    /// at once (a list, or names separated by commas: one GPU slot each). Default `auto`. It
    /// chooses where each stage runs, never what it gives.
    #[serde(default)]
    gpu: Option<GpuForm>,
    /// The steps, in order: setup edits (`add_images`, `exclude_images`, `include_images`,
    /// `confidence_threshold`) before the first job step.
    #[serde(default, rename = "step")]
    steps: Vec<StepForm>,
}

/// The `gpu` of a pipeline file as written: its text, or a list of devices.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
enum GpuForm {
    Text(String),
    List(Vec<String>),
}

/// The target project.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "Project")]
struct ProjectForm {
    /// The project: its head file `<name>.pxc` or its data folder `<name>.files`; a relative
    /// path is relative to the base folder.
    path: String,
    /// `create` makes a new project (refused when one is there); `open` opens one.
    mode: ProjectMode,
}

/// A step. Which keys a step takes depends on its kind; a key that its kind does not take is
/// refused.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(rename = "Step")]
struct StepForm {
    /// The step id, unique in the file: `a-z`, `0-9`, `_` and `-`, 1 to 64 characters.
    id: String,
    /// The step kind.
    #[schemars(schema_with = "step_kind_schema")]
    kind: String,
    /// The switch (default on): a switched-off step does not run and makes no edit.
    #[serde(default)]
    enabled: Option<bool>,
    /// The ids of the earlier steps whose results this step reads.
    #[serde(default)]
    inputs: Option<Vec<String>>,
    /// `add_images`: the source folder; `import_masks`: the mask folder.
    #[serde(default)]
    folder: Option<String>,
    /// `import_masks`: the name of the mask of a photo, with `{filename}` (the file name of the
    /// photo without its extension); default `{filename}_mask.png`.
    #[serde(default)]
    pattern: Option<String>,
    /// `import_masks`: clears the import; `set_sensor`: starts from no user setup.
    #[serde(default)]
    clear: Option<bool>,
    /// `split_sensor`, `assign_images`, `set_sensor`: the sensor label (as the sensor list
    /// shows it). A `set_sensor` step without it sets the block's only sensor, so a file can set
    /// the camera model of a one-camera set without knowing the label that ingest gives it.
    #[serde(default)]
    sensor: Option<String>,
    /// `merge_sensors`: the sensors to merge into `into`.
    #[serde(default)]
    sensors: Option<Vec<String>>,
    /// `merge_sensors`: the sensor that keeps its start and term states.
    #[serde(default)]
    into: Option<String>,
    /// `split_sensor`: `folder` or a key field (`lens_serial`, `focal_length_mm`, ...); or give
    /// `images`.
    #[serde(default)]
    by: Option<String>,
    /// `set_sensor`: the user setup.
    #[serde(default)]
    setup: Option<SetupForm>,
    /// `add_images`: only these files of the folder (relative paths with `/`); none: the whole
    /// folder.
    #[serde(default)]
    files: Option<Vec<String>>,
    /// `exclude_images`, `include_images`, `assign_images`, `split_sensor`: the labels of the
    /// images (the file name without its extension, as the image list shows it).
    #[serde(default)]
    images: Option<Vec<String>>,
    /// `work_volume`: the local id of the component of the current orientation.
    #[serde(default)]
    component: Option<u32>,
    /// `work_volume`: the centre of the box in the world frame of the component, `[x, y, z]`.
    #[serde(default)]
    centre: Option<Vec<f64>>,
    /// `work_volume`: the full side lengths along the box axes, `[lx, ly, lz]`, positive.
    #[serde(default)]
    extents: Option<Vec<f64>>,
    /// `work_volume`: the unit quaternion `[w, x, y, z]` of the box in the world frame (default
    /// `[1, 0, 0, 0]`: the box axes are the world axes).
    #[serde(default)]
    rotation: Option<Vec<f64>>,
    /// `confidence_threshold`: the saved confidence threshold, a whole number from 1 to 255.
    #[serde(default)]
    value: Option<i64>,
    /// `confidence_threshold`: the saved upper bound, 1 to 255 and at least `value`; none: no
    /// upper bound (a saved one is cleared). C8 never reads it.
    #[serde(default)]
    max: Option<i64>,
    /// An export step: its destination, a template with the fields `{project}` and `{step}`.
    #[serde(default)]
    path: Option<String>,
    /// An export step: the user allows the replacement of an existing destination.
    #[serde(default)]
    replace: Option<bool>,
    /// The typed step parameters that the stage declares ([`crate::info::ParamSpec`]): words,
    /// numbers, or true and false.
    #[serde(default)]
    params: Option<BTreeMap<String, ParamValue>>,
    /// A switched-off product step: the product (its header, 64 hex digits) that it passes on
    /// to the switched-on steps that read it, made by a step of its kind. Needed when several
    /// such products are current, or none is; without it the one current product is read.
    #[serde(default)]
    product: Option<String>,
}

/// The schema of a step kind: the kinds that the validation accepts, from the one stage list.
fn step_kind_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
    let kinds: Vec<&str> = IMAGE_SETUP_KINDS.iter().copied().chain(INFOS.iter().map(|i| i.name)).collect();
    schemars::json_schema!({ "type": "string", "enum": kinds })
}

/// A step parameter as the file gives it: a word, a whole number, a decimal number (only for a
/// parameter that takes one), true or false, a list of numbers (only for a rectangle or for
/// three numbers `[x, y, z]`), or a list of words (only for a set of words: C3's `terms`).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
enum ParamValue {
    Flag(bool),
    Integer(i64),
    Decimal(f64),
    Word(String),
    /// Numbers (only for a parameter that takes a list: C10's `region`, C11's `shift`).
    Numbers(Vec<f64>),
    /// Words (only for a parameter that takes a set of words: C3's `terms`; `[]` is none).
    Words(Vec<String>),
}

/// The user setup of a sensor in a `set_sensor` step (see
/// [`parallaxcraft_types::SetupArgs`]).
#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct SetupForm {
    /// `frame` or `fisheye`.
    #[serde(default)]
    model: Option<String>,
    /// Start values by term (`f`, `cx`, `cy`, `k1` to `k4`, `p1` to `p4`, `b1`, `b2`); f, cx, cy,
    /// b1, b2 in pixels of the stored grid.
    #[serde(default)]
    values: BTreeMap<String, f64>,
    /// Terms the user fixes.
    #[serde(default)]
    fixed: Vec<String>,
    /// Terms the user frees.
    #[serde(default)]
    free: Vec<String>,
    /// The focal length in millimetres (with the pixel size).
    #[serde(default)]
    focal_mm: Option<f64>,
    /// The pixel size in millimetres, `[x, y]`.
    #[serde(default)]
    pixel_mm: Option<Vec<f64>>,
    /// A lens preset: its name, with `lens_fov`, its diagonal field of view in degrees.
    #[serde(default)]
    lens_preset: Option<String>,
    #[serde(default)]
    lens_fov: Option<f64>,
}

/// The setup step kinds of the image set that are not a stage.
const IMAGE_SETUP_KINDS: &[&str] = &[
    "add_images",
    "exclude_images",
    "include_images",
    "work_volume",
    "model_orientation",
    "import_masks",
    "split_sensor",
    "merge_sensors",
    "assign_images",
    "set_sensor",
];

/// The sensor and mask setup kinds (M1-01).
const SENSOR_SETUP_KINDS: &[&str] =
    &["import_masks", "split_sensor", "merge_sensors", "assign_images", "set_sensor"];

/// The C10 step parameter of the pixel size of the orthomosaic (rules: [`crate::info::C10`]).
pub const PIXEL_SIZE: &str = "pixel_size";

/// The typed parameters of a step in canonical text, checked against the stage's specs.
fn step_params(
    info: &crate::info::StageInfo,
    given: BTreeMap<String, ParamValue>,
    base: &Path,
) -> Result<BTreeMap<String, String>, String> {
    let mut texts = BTreeMap::new();
    for (key, value) in given {
        let text = match value {
            // A file or folder path parameter: a relative path is relative to the folder of the
            // file.
            ParamValue::Word(s)
                if info
                    .param(&key)
                    .is_some_and(|p| matches!(p.kind, ParamKind::Path | ParamKind::Folder)) =>
            {
                resolve(base, &s, &key).map_err(|e| e.message)?.to_string_lossy().into_owned()
            }
            ParamValue::Word(s) => s,
            ParamValue::Integer(i) => i.to_string(),
            ParamValue::Flag(b) => b.to_string(),
            ParamValue::Decimal(f)
                if info.param(&key).is_some_and(|p| {
                    matches!(
                        p.kind,
                        ParamKind::DecimalOrAuto
                            | ParamKind::DecimalOrNone
                            | ParamKind::Decimal
                            | ParamKind::Number { .. }
                    )
                }) =>
            {
                f.to_string()
            }
            ParamValue::Decimal(_) => {
                return Err(format!("{key} is a decimal number, not a word, an integer, or true or false"));
            }
            ParamValue::Numbers(v)
                if info.param(&key).is_some_and(|p| {
                    matches!(p.kind, ParamKind::Region | ParamKind::Vector3 | ParamKind::Rotation)
                }) =>
            {
                v.iter().map(f64::to_string).collect::<Vec<_>>().join(",")
            }
            // `[]` reads as an empty list of numbers: for a set of words it is the empty set.
            ParamValue::Numbers(v)
                if v.is_empty()
                    && info.param(&key).is_some_and(|p| matches!(p.kind, ParamKind::WordSet(_))) =>
            {
                crate::info::NO_WORDS.to_string()
            }
            ParamValue::Numbers(_) => return Err(format!("{key} does not take a list of numbers")),
            ParamValue::Words(w)
                if info.param(&key).is_some_and(|p| matches!(p.kind, ParamKind::WordSet(_))) =>
            {
                if w.is_empty() { crate::info::NO_WORDS.to_string() } else { w.join(",") }
            }
            ParamValue::Words(_) => return Err(format!("{key} does not take a list of words")),
        };
        texts.insert(key, text);
    }
    info.checked_params(texts)
}

/// The file list of an `add_images` step (and of `images.add`): relative paths with `/` and
/// no empty, `.`, or `..` part, each kept once, sorted. An empty list is the whole folder.
pub fn file_list(files: Vec<String>) -> Result<Vec<String>, String> {
    for f in &files {
        if f.starts_with('/')
            || f.contains('\\')
            || f.split('/').any(|p| p.is_empty() || p == "." || p == "..")
        {
            return Err(format!("{f:?} is not a relative path inside the folder"));
        }
    }
    let set: std::collections::BTreeSet<String> = files.into_iter().collect();
    Ok(set.into_iter().collect())
}

/// The C2 step parameter of the feature limit N: `auto` (the default: 1,000 per megapixel of
/// the full image, at least 8,000, at most 40,000) or a whole number 0 to
/// [`MAX_FEATURE_LIMIT`]; 0 keeps every key point.
pub const FEATURE_LIMIT: &str = "feature_limit";
/// The C2 step parameter of the detection size (plans/fv/sparse.md §5.2 "Image size for
/// detection"): `2x` (an upscale), `full`, `1/2`, `1/4` or `1/8` of the photo side, default `1/2` (owner
/// 2026-12-07, pxc-gbl); named as C5's depth `size`.
pub const DETECTION_SIZE: &str = "size";
/// The C2 step parameter of the tie-point limit M: a whole number 0 to
/// [`MAX_TIE_POINT_LIMIT`], default [`DEFAULT_TIE_POINT_LIMIT`]; 0 keeps every track (D14.16).
pub const TIE_POINT_LIMIT: &str = "tie_point_limit";
/// The C2 step parameter of the rate of `feature_limit = "auto"`: key points per megapixel of
/// the full image, a whole number 1 to [`MAX_FEATURE_LIMIT_PER_MPX`], default 1,000. Only with
/// `auto` (a number limit makes it a setting with no effect, refused).
pub const FEATURE_LIMIT_PER_MPX: &str = "feature_limit_per_mpx";
/// The largest rate: one key point per pixel.
pub const MAX_FEATURE_LIMIT_PER_MPX: u64 = 1_000_000;
/// The C2 step parameter of the pair selection (plans/fv/sparse.md §5.3): `all` ("All pairs"),
/// `list` (the pairs of [`PAIRS_FILE`]), `order` (a window in capture order per camera body),
/// `position` (the nearest cameras by GNSS position), `similarity` (the most similar images by
/// global descriptor) or `combined` (the default: the union of order, position when the images
/// have positions, and similarity, each with its share of [`PAIR_BUDGET`]; up to B + 1 images
/// it gives all pairs).
pub const PAIR_SELECTION: &str = "pair_selection";
/// The C2 step parameter of the selective modes: the proposals of each image, a whole number 1
/// to [`MAX_PAIR_BUDGET`], default [`DEFAULT_PAIR_NEIGHBOURS`]: with `order` the window (N/2 on
/// each side), with `position` the k nearest. At most [`PAIR_BUDGET`].
pub const PAIR_NEIGHBOURS: &str = "pair_neighbours";
/// The C2 step parameter of `pair_selection = "order"` and `"combined"`: `open` (the default:
/// the first and last images of a walk are not neighbours) or `closed` (a loop: orbits,
/// turntables).
pub const PAIR_LOOP: &str = "pair_loop";
/// The C2 step parameter of the selective modes: the most proposals of one image, B (sparse §5.3
/// "Limit"), a whole number 1 to [`MAX_PAIR_BUDGET`], default [`DEFAULT_PAIR_BUDGET`].
pub const PAIR_BUDGET: &str = "pair_budget";
/// The C2 step parameter of the rescue pass (sparse §5.3 "Rescue pass"): the most pairs between
/// parts of the block that one image proposes, 0 to [`MAX_PAIR_BUDGET`], default
/// [`DEFAULT_PAIR_RESCUE`]; 0 turns the pass off. With `similarity` and `combined` only: when the
/// verified pairs leave the images in separate parts, or in parts joined by weak links alone, the
/// proposals are compared on a few strong key points, and the best of them matched and verified.
pub const PAIR_RESCUE: &str = "pair_rescue";
/// The C2 step parameters of `pair_selection = "combined"` (sparse §5.3 "Limit"), whole numbers
/// 0 to 100: the percent of [`PAIR_BUDGET`] for the order window and for the nearest positions
/// (together below 100: similarity has the rest), and the percent of similarity's share kept
/// for images outside the order window (loop closures). A share a source cannot use passes on.
pub const PAIR_SHARE_ORDER: &str = "pair_share_order";
pub const PAIR_SHARE_POSITION: &str = "pair_share_position";
pub const PAIR_SHARE_OUTSIDE_WINDOW: &str = "pair_share_outside_window";
pub const DEFAULT_PAIR_NEIGHBOURS: u32 = 48;
pub const DEFAULT_PAIR_BUDGET: u32 = 64;
pub const DEFAULT_PAIR_RESCUE: u32 = 64;
pub const MAX_PAIR_BUDGET: u32 = 10_000;
/// The C2 step parameter of the pair list of `pair_selection = "list"`: a text file with one
/// pair of image labels per line (two labels split by a comma, or else by white space; blank
/// lines and lines that start with `#` are skipped). Needed with `list`, refused otherwise.
pub const PAIRS_FILE: &str = "pairs_file";
/// The C2 step parameter of guided matching (plans/fv/sparse.md §5.4 row "Guided matching"):
/// `on` (the default, first-capabilities C2) or `off`. On, each verified pair is matched a
/// second time inside the band of its model and verified again.
pub const GUIDED_MATCHING: &str = "guided_matching";
/// The C2 step parameter of the stationary candidates (sparse §5.4 row "Stationary tracks"):
/// `on` (the default) or `off`. On, C2 marks the tracks that stay at one image position on one
/// sensor; the orientation leaves them out until its check after orientation.
pub const STATIONARY_FILTER: &str = "stationary_filter";
/// The C2 step parameter of the local contrast option (sparse §5.1 row "Local contrast
/// option", §5.2 row "Masks"): `off` (the default) or `on`: contrast-limited adaptive histogram
/// equalisation of the grey image before detection.
pub const LOCAL_CONTRAST: &str = "local_contrast";
/// The C2 step parameters of the masks (owner answer pxc-hur0, D34.1): `mask_keypoints` makes
/// the imported masks act in detection (no key point from an excluded pixel), `mask_tie_points`
/// leaves out of the tracks every match with an observation on an excluded pixel. Each `off`
/// (the default) or `on`; with no mask import neither changes anything. The image circle of a
/// sensor acts in detection either way (sparse §5.1 "Usable source region").
pub const MASK_KEYPOINTS: &str = "mask_keypoints";
pub const MASK_TIE_POINTS: &str = "mask_tie_points";
/// The largest feature limit: the most key points one feature set holds.
pub const MAX_FEATURE_LIMIT: u64 = 1 << 22;
pub const MAX_TIE_POINT_LIMIT: u32 = 1_000_000;
pub const DEFAULT_TIE_POINT_LIMIT: u32 = 4_000;

/// A feature limit in its canonical text: `None` for `auto`.
pub fn feature_limit(text: &str) -> Result<Option<u64>, String> {
    if text == "auto" {
        return Ok(None);
    }
    match text.parse::<u64>() {
        Ok(n) if n.to_string() == text && n <= MAX_FEATURE_LIMIT => Ok(Some(n)),
        _ => Err(format!("{text:?} is not \"auto\" or a whole number 0 to {MAX_FEATURE_LIMIT}")),
    }
}

/// A tie-point limit in its canonical text.
pub fn tie_point_limit(text: &str) -> Result<u32, String> {
    match text.parse::<u32>() {
        Ok(n) if n.to_string() == text && n <= MAX_TIE_POINT_LIMIT => Ok(n),
        _ => Err(format!("{text:?} is not a whole number 0 to {MAX_TIE_POINT_LIMIT}")),
    }
}

/// Reads a pipeline file strictly and validates it. Relative paths are relative to `base`
/// (the folder of the file).
pub fn parse_toml(text: &str, base: &Path) -> Result<Workflow, WorkflowError> {
    check_size(text)?;
    let form: FileForm = toml::from_str(text).map_err(|e| refuse("file", e.message().to_string()))?;
    validate_form(form, base)
}

/// Reads the JSON form of a pipeline file strictly and validates it, as [`parse_toml`] does the
/// file. `base` is the folder that its relative paths are relative to: the caller gives it
/// explicitly, never the current folder. A key given twice in one object, at any level, is
/// refused in the raw text, before any parse can drop it ([`check_json_keys`]).
pub fn parse_json(text: &str, base: &Path) -> Result<Workflow, WorkflowError> {
    check_size(text)?;
    check_json_keys(text).map_err(|m| refuse("file", m))?;
    let form: FileForm = serde_json::from_str(text).map_err(|e| refuse("file", e.to_string()))?;
    validate_form(form, base)
}

/// The switch of one step of a pipeline file, as written (default on).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepSwitch {
    pub id: String,
    pub kind: String,
    pub enabled: bool,
}

/// The steps of a pipeline file (TOML, or its JSON form when `json`) with their switches, in
/// file order: setup edits and job steps alike, switched-off ones too. It only reads the steps'
/// `id`, `kind` and `enabled`; [`parse_toml`] and [`parse_json`] check the file.
pub fn step_switches(text: &str, json: bool) -> Result<Vec<StepSwitch>, WorkflowError> {
    let file = FileValue::read(text, json)?;
    let word = |step: &serde_json::Value, key: &str| {
        step.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string()
    };
    Ok(file
        .steps()
        .iter()
        .map(|step| StepSwitch {
            id: word(step, "id"),
            kind: word(step, "kind"),
            enabled: step.get("enabled").and_then(serde_json::Value::as_bool).unwrap_or(true),
        })
        .collect())
}

/// The text of a pipeline file with the switches of its steps set as `switches` says, by step
/// id (a run with other switches than the file, from the GUI's "Run pipeline"): the same form,
/// TOML or JSON, so the engine reads and checks it as it does the file, on the one path of
/// `pipeline.run`. A step id the file does not have is refused. The comments and the layout of
/// the file are not kept: the text is a request, not a file to save.
pub fn set_switches(
    text: &str,
    json: bool,
    switches: &BTreeMap<String, bool>,
) -> Result<String, WorkflowError> {
    let mut file = FileValue::read(text, json)?;
    let mut left: BTreeSet<&String> = switches.keys().collect();
    for step in file.steps_mut() {
        let Some(id) = step.get("id").and_then(|v| v.as_str()).map(str::to_string) else { continue };
        if let (Some(on), Some(object)) = (switches.get(&id), step.as_object_mut()) {
            object.insert("enabled".into(), serde_json::Value::Bool(*on));
            left.remove(&id);
        }
    }
    if let Some(id) = left.first() {
        return Err(refuse("step", format!("the file has no step {id:?}")));
    }
    file.write(json)
}

/// A pipeline file as a tree of values, for [`step_switches`] and [`set_switches`]. Read as
/// strictly as the file: its size, and in the JSON form a key given twice.
struct FileValue(serde_json::Value);

impl FileValue {
    fn read(text: &str, json: bool) -> Result<Self, WorkflowError> {
        check_size(text)?;
        let value = if json {
            check_json_keys(text).map_err(|m| refuse("file", m))?;
            serde_json::from_str(text).map_err(|e| refuse("file", e.to_string()))?
        } else {
            let table: toml::Table =
                toml::from_str(text).map_err(|e| refuse("file", e.message().to_string()))?;
            serde_json::to_value(table).map_err(|e| refuse("file", e.to_string()))?
        };
        Ok(Self(value))
    }

    fn steps(&self) -> &[serde_json::Value] {
        self.0.get("step").and_then(serde_json::Value::as_array).map_or(&[], Vec::as_slice)
    }

    fn steps_mut(&mut self) -> &mut [serde_json::Value] {
        self.0.get_mut("step").and_then(serde_json::Value::as_array_mut).map_or(&mut [], Vec::as_mut_slice)
    }

    fn write(&self, json: bool) -> Result<String, WorkflowError> {
        if json {
            return serde_json::to_string_pretty(&self.0).map_err(|e| refuse("file", e.to_string()));
        }
        let table: toml::Table =
            serde_json::from_value(self.0.clone()).map_err(|e| refuse("file", e.to_string()))?;
        toml::to_string(&table).map_err(|e| refuse("file", e.to_string()))
    }
}

fn check_size(text: &str) -> Result<(), WorkflowError> {
    if text.len() > MAX_WORKFLOW_BYTES {
        return Err(refuse("file", format!("longer than {MAX_WORKFLOW_BYTES} bytes")));
    }
    Ok(())
}

/// The JSON Schema (2020-12) of the pipeline file and its JSON form, generated from the types
/// that [`parse_toml`] and [`parse_json`] read. The step kinds are the ones that the
/// validation accepts. The validation checks more than the schema can say (bindings, the keys
/// of each kind, ranges, paths); the schema never accepts a key that the parser refuses.
pub fn workflow_schema() -> serde_json::Value {
    schemars::schema_for!(FileForm).to_value()
}

/// Refuses JSON text that gives a key twice in one object, at any level: the check of the JSON
/// input boundary on the raw text (app subplan §2.7), which a parse into a map would not see.
/// Its nesting is bounded by the recursion limit of `serde_json`.
pub fn check_json_keys(text: &str) -> Result<(), String> {
    serde_json::from_str::<UniqueKeys>(text).map(|_| ()).map_err(|e| e.to_string())
}

/// A JSON value with no key twice in an object ([`check_json_keys`]).
struct UniqueKeys;

impl<'de> Deserialize<'de> for UniqueKeys {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueKeysVisitor)
    }
}

struct UniqueKeysVisitor;

impl<'de> Visitor<'de> for UniqueKeysVisitor {
    type Value = UniqueKeys;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_i64<E>(self, _: i64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_u64<E>(self, _: u64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_f64<E>(self, _: f64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_str<E>(self, _: &str) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_unit<E>(self) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<UniqueKeys, A::Error> {
        while seq.next_element::<UniqueKeys>()?.is_some() {}
        Ok(UniqueKeys)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<UniqueKeys, A::Error> {
        let mut seen = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(A::Error::custom(format!("the key {key:?} is given twice in one object")));
            }
            map.next_value::<UniqueKeys>()?;
        }
        Ok(UniqueKeys)
    }
}

fn resolve(base: &Path, text: &str, at: &str) -> Result<PathBuf, WorkflowError> {
    if text.is_empty() {
        return Err(refuse(at, "an empty path"));
    }
    let path = Path::new(text);
    let joined = if path.is_absolute() { path.to_path_buf() } else { base.join(path) };
    let mut out = PathBuf::new();
    for c in joined.components() {
        match c {
            Component::ParentDir => {
                if !out.pop() {
                    return Err(refuse(at, "the path leaves the file system root"));
                }
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    if !out.is_absolute() {
        return Err(refuse(at, "the base folder is not absolute"));
    }
    Ok(out)
}

/// Expands an output template: `{project}` and `{step}`; `{{` and `}}` give braces. A field
/// gives a part of one path component: a value with a separator, a drive name, `.` or `..` is
/// an error, as is an unknown field.
pub fn expand_template(template: &str, project: &str, step: &str) -> Result<String, String> {
    let field_ok = |v: &str| !(v.is_empty() || v == "." || v == ".." || v.contains(['/', '\\', ':', '\0']));
    let mut out = String::new();
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '{' => {
                let mut name = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(c) => name.push(c),
                        None => return Err(format!("an unclosed field in {template:?}")),
                    }
                }
                let value = match name.as_str() {
                    "project" => project,
                    "step" => step,
                    _ => return Err(format!("unknown field {{{name}}}")),
                };
                if !field_ok(value) {
                    return Err(format!(
                        "the field {{{name}}} gives {value:?}, which is not part of one path component"
                    ));
                }
                out.push_str(value);
            }
            '}' => return Err(format!("a lone }} in {template:?}")),
            c => out.push(c),
        }
    }
    Ok(out)
}

fn id_ok(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn validate_form(form: FileForm, base: &Path) -> Result<Workflow, WorkflowError> {
    if form.version != PIPELINE_FILE_VERSION {
        return Err(refuse("version", format!("pipeline file version {} is not supported", form.version)));
    }
    let project =
        ProjectTarget { path: resolve(base, &form.project.path, "project.path")?, mode: form.project.mode };
    ProjectPaths::of(&project.path).map_err(|e| refuse("project.path", e))?;
    let gpu = form
        .gpu
        .map(|g| match g {
            GpuForm::Text(text) => text.parse::<GpuSetting>(),
            GpuForm::List(names) => GpuSetting::of_devices(names),
        })
        .transpose()
        .map_err(|e| refuse("gpu", e.to_string()))?;
    let mut setup = Vec::new();
    let mut steps: Vec<JobStep> = Vec::new();
    let mut ids = BTreeSet::new();
    let mut first_job_step: Option<String> = None;
    let mut outputs: Vec<(PathBuf, String)> = Vec::new();
    let mut products = BTreeMap::new();
    for (n, step) in form.steps.into_iter().enumerate() {
        let at =
            |field: &str| if field.is_empty() { format!("step[{n}]") } else { format!("step[{n}].{field}") };
        if !id_ok(&step.id) {
            return Err(refuse(at("id"), format!("{:?} is not a step id ([a-z0-9_-], 1 to 64)", step.id)));
        }
        if !ids.insert(step.id.clone()) {
            return Err(refuse(at("id"), format!("the step id {} is used twice", step.id)));
        }
        let enabled = step.enabled.unwrap_or(true);
        let not_for = |field: &str, present: bool| -> Result<(), WorkflowError> {
            if present {
                Err(refuse(at(field), format!("a {} step has no `{field}`", step.kind)))
            } else {
                Ok(())
            }
        };
        if SENSOR_SETUP_KINDS.contains(&step.kind.as_str()) {
            if let Some(job) = &first_job_step {
                return Err(refuse(
                    at(""),
                    format!("the setup edit {} comes after the computation step {job}", step.id),
                ));
            }
            for (field, present) in [
                ("inputs", step.inputs.is_some()),
                ("files", step.files.is_some()),
                ("value", step.value.is_some()),
                ("max", step.max.is_some()),
                ("path", step.path.is_some()),
                ("replace", step.replace.is_some()),
                ("params", step.params.is_some()),
                ("product", step.product.is_some()),
                ("component", step.component.is_some()),
                ("centre", step.centre.is_some()),
                ("extents", step.extents.is_some()),
                ("rotation", step.rotation.is_some()),
            ] {
                not_for(field, present)?;
            }
            let kind = step.kind.as_str();
            let only = |fields: &[&str]| -> Result<(), WorkflowError> {
                for (field, present) in [
                    ("folder", step.folder.is_some()),
                    ("pattern", step.pattern.is_some()),
                    ("clear", step.clear.is_some()),
                    ("sensor", step.sensor.is_some()),
                    ("sensors", step.sensors.is_some()),
                    ("into", step.into.is_some()),
                    ("by", step.by.is_some()),
                    ("images", step.images.is_some()),
                    ("setup", step.setup.is_some()),
                ] {
                    if !fields.contains(&field) {
                        not_for(field, present)?;
                    }
                }
                Ok(())
            };
            let need = |field: &str, v: Option<String>| {
                v.ok_or_else(|| refuse(at(field), format!("a {kind} step needs {field}")))
            };
            let made = match kind {
                "import_masks" => {
                    only(&["folder", "pattern", "clear"])?;
                    let import = match (step.folder, step.clear.unwrap_or(false)) {
                        (Some(_), true) => {
                            return Err(refuse(at("clear"), "a mask folder, or clear, not both"));
                        }
                        (None, false) => {
                            return Err(refuse(
                                at("folder"),
                                "an import_masks step needs a folder, or clear",
                            ));
                        }
                        (None, true) => {
                            not_for("pattern", step.pattern.is_some())?;
                            None
                        }
                        (Some(f), false) => {
                            let folder = resolve(base, &f, &at("folder"))?;
                            let folder = folder
                                .to_str()
                                .ok_or_else(|| refuse(at("folder"), "the mask folder is not UTF-8"))?
                                .to_string();
                            let pattern = step
                                .pattern
                                .unwrap_or_else(|| parallaxcraft_types::DEFAULT_MASK_PATTERN.into());
                            Some(
                                parallaxcraft_types::MaskImport::new(folder, pattern)
                                    .map_err(|m| refuse(at("pattern"), m))?,
                            )
                        }
                    };
                    SetupStep::ImportMasks { id: step.id, import }
                }
                "split_sensor" => {
                    only(&["sensor", "by", "images"])?;
                    let images = step.images.unwrap_or_default();
                    parallaxcraft_types::SplitBy::of(step.by.as_deref(), &images)
                        .map_err(|m| refuse(at("by"), m))?;
                    SetupStep::SplitSensor {
                        id: step.id,
                        sensor: need("sensor", step.sensor)?,
                        by: step.by,
                        images,
                    }
                }
                "merge_sensors" => {
                    only(&["sensors", "into"])?;
                    let sensors = step.sensors.filter(|s| !s.is_empty());
                    let sensors =
                        sensors.ok_or_else(|| refuse(at("sensors"), "a merge_sensors step needs sensors"))?;
                    SetupStep::MergeSensors { id: step.id, sensors, into: need("into", step.into)? }
                }
                "assign_images" => {
                    only(&["images", "sensor"])?;
                    let images = step.images.filter(|s| !s.is_empty());
                    let images =
                        images.ok_or_else(|| refuse(at("images"), "an assign_images step needs images"))?;
                    SetupStep::AssignImages { id: step.id, images, sensor: need("sensor", step.sensor)? }
                }
                _ => {
                    only(&["sensor", "setup", "clear"])?;
                    let form = step.setup.unwrap_or_default();
                    let pixel_mm =
                        form.pixel_mm.map(|p| p.iter().map(f64::to_string).collect::<Vec<_>>().join(","));
                    let setup = parallaxcraft_types::SetupArgs {
                        clear: step.clear.unwrap_or(false),
                        model: form.model,
                        values: form.values.iter().map(|(k, v)| format!("{k}={v}")).collect(),
                        fixed: form.fixed,
                        free: form.free,
                        focal_mm: form.focal_mm.map(|v| v.to_string()),
                        pixel_mm,
                        lens_preset: form.lens_preset,
                        lens_fov: form.lens_fov.map(|v| v.to_string()),
                    };
                    setup.apply(&Default::default()).map_err(|m| refuse(at("setup"), m))?;
                    SetupStep::SetSensor { id: step.id, sensor: step.sensor, setup }
                }
            };
            if enabled {
                setup.push(made);
            }
            continue;
        }
        for (field, present) in [
            ("pattern", step.pattern.is_some()),
            ("clear", step.clear.is_some()),
            ("sensor", step.sensor.is_some()),
            ("sensors", step.sensors.is_some()),
            ("into", step.into.is_some()),
            ("by", step.by.is_some()),
            ("setup", step.setup.is_some()),
        ] {
            not_for(field, present)?;
        }
        if step.kind == "work_volume" {
            if let Some(job) = &first_job_step {
                return Err(refuse(
                    at(""),
                    format!("the setup edit {} comes after the computation step {job}", step.id),
                ));
            }
            not_for("inputs", step.inputs.is_some())?;
            not_for("folder", step.folder.is_some())?;
            not_for("files", step.files.is_some())?;
            not_for("images", step.images.is_some())?;
            not_for("value", step.value.is_some())?;
            not_for("max", step.max.is_some())?;
            not_for("path", step.path.is_some())?;
            not_for("replace", step.replace.is_some())?;
            not_for("params", step.params.is_some())?;
            not_for("product", step.product.is_some())?;
            let component = step
                .component
                .ok_or_else(|| refuse(at("component"), "a work_volume step needs a component"))?;
            let numbers = |field: &str, given: Option<Vec<f64>>, n: usize| -> Result<String, WorkflowError> {
                let values =
                    given.ok_or_else(|| refuse(at(field), format!("a work_volume step needs {field}")))?;
                if values.len() != n || values.iter().any(|v| !v.is_finite()) {
                    return Err(refuse(at(field), format!("{field} is {n} finite numbers")));
                }
                Ok(values
                    .iter()
                    .map(|v| if *v == 0.0 { "0".to_string() } else { v.to_string() })
                    .collect::<Vec<_>>()
                    .join(","))
            };
            let centre = numbers("centre", step.centre, 3)?;
            let extents = numbers("extents", step.extents, 3)?;
            let rotation = match step.rotation {
                Some(r) => numbers("rotation", Some(r), 4)?,
                None => "1,0,0,0".to_string(),
            };
            if extents.split(',').any(|l| l.parse::<f64>().is_ok_and(|l| l <= 0.0)) {
                return Err(refuse(at("extents"), "every side length is positive"));
            }
            if enabled {
                setup.push(SetupStep::WorkVolume { id: step.id, component, centre, extents, rotation });
            }
            continue;
        }
        if step.kind == "model_orientation" {
            if let Some(job) = &first_job_step {
                return Err(refuse(
                    at(""),
                    format!("the setup edit {} comes after the computation step {job}", step.id),
                ));
            }
            for (field, present) in [
                ("inputs", step.inputs.is_some()),
                ("folder", step.folder.is_some()),
                ("files", step.files.is_some()),
                ("images", step.images.is_some()),
                ("value", step.value.is_some()),
                ("max", step.max.is_some()),
                ("path", step.path.is_some()),
                ("replace", step.replace.is_some()),
                ("params", step.params.is_some()),
                ("product", step.product.is_some()),
                ("centre", step.centre.is_some()),
                ("extents", step.extents.is_some()),
            ] {
                not_for(field, present)?;
            }
            let rotation = match step.rotation {
                None => None,
                // Three angles, or a quaternion that is not all zero.
                Some(v)
                    if (v.len() == 3 || (v.len() == 4 && v.iter().any(|x| *x != 0.0)))
                        && v.iter().all(|x| x.is_finite()) =>
                {
                    Some(
                        v.iter()
                            .map(|x| if *x == 0.0 { "0".to_string() } else { x.to_string() })
                            .collect::<Vec<_>>()
                            .join(","),
                    )
                }
                Some(_) => {
                    return Err(refuse(
                        at("rotation"),
                        "rotation is w,x,y,z or three angles x,y,z in degrees, finite numbers",
                    ));
                }
            };
            if enabled {
                setup.push(SetupStep::ModelOrientation { id: step.id, component: step.component, rotation });
            }
            continue;
        }
        not_for("component", step.component.is_some())?;
        not_for("centre", step.centre.is_some())?;
        not_for("extents", step.extents.is_some())?;
        not_for("rotation", step.rotation.is_some())?;
        if step.kind == "add_images" {
            if let Some(job) = &first_job_step {
                return Err(refuse(
                    at(""),
                    format!("the setup edit {} comes after the computation step {job}", step.id),
                ));
            }
            not_for("inputs", step.inputs.is_some())?;
            not_for("value", step.value.is_some())?;
            not_for("max", step.max.is_some())?;
            not_for("path", step.path.is_some())?;
            not_for("replace", step.replace.is_some())?;
            not_for("params", step.params.is_some())?;
            not_for("product", step.product.is_some())?;
            not_for("images", step.images.is_some())?;
            let folder =
                step.folder.ok_or_else(|| refuse(at("folder"), "an add_images step needs a folder"))?;
            let folder = resolve(base, &folder, &at("folder"))?;
            let files = file_list(step.files.unwrap_or_default()).map_err(|m| refuse(at("files"), m))?;
            if enabled {
                setup.push(SetupStep::AddImages { id: step.id, folder, files });
            }
            continue;
        }
        if step.kind == "exclude_images" || step.kind == "include_images" {
            if let Some(job) = &first_job_step {
                return Err(refuse(
                    at(""),
                    format!("the setup edit {} comes after the computation step {job}", step.id),
                ));
            }
            not_for("inputs", step.inputs.is_some())?;
            not_for("folder", step.folder.is_some())?;
            not_for("files", step.files.is_some())?;
            not_for("value", step.value.is_some())?;
            not_for("max", step.max.is_some())?;
            not_for("path", step.path.is_some())?;
            not_for("replace", step.replace.is_some())?;
            not_for("params", step.params.is_some())?;
            not_for("product", step.product.is_some())?;
            let labels = step
                .images
                .ok_or_else(|| refuse(at("images"), format!("a {} step needs images", step.kind)))?;
            let labels =
                parallaxcraft_types::ExcludedImages::new(labels).map_err(|m| refuse(at("images"), m))?;
            if labels.is_empty() {
                return Err(refuse(at("images"), "no image label"));
            }
            if enabled {
                setup.push(SetupStep::ExcludeImages {
                    id: step.id,
                    labels: labels.labels().map(str::to_string).collect(),
                    exclude: step.kind == "exclude_images",
                });
            }
            continue;
        }
        not_for("images", step.images.is_some())?;
        let info = stage_info(&step.kind)
            .filter(|i| i.name == step.kind)
            .ok_or_else(|| refuse(at("kind"), format!("unknown step kind {:?}", step.kind)))?;
        not_for("folder", step.folder.is_some())?;
        not_for("files", step.files.is_some())?;
        if info.step == StepKind::SetupEdit {
            if let Some(job) = &first_job_step {
                return Err(refuse(
                    at(""),
                    format!("the setup edit {} comes after the computation step {job}", step.id),
                ));
            }
            not_for("inputs", step.inputs.is_some())?;
            not_for("path", step.path.is_some())?;
            not_for("replace", step.replace.is_some())?;
            not_for("params", step.params.is_some())?;
            not_for("product", step.product.is_some())?;
            let value = step
                .value
                .ok_or_else(|| refuse(at("value"), format!("a {} step needs a value", step.kind)))?;
            // The only setup edit of a stage is C7: the value is the threshold, 1 to 255. A
            // switched-off step is checked too, so that a file does not hide a wrong value.
            let threshold = u64::try_from(value)
                .map_err(|_| ThresholdError::NotANumber(value.to_string()))
                .and_then(ConfidenceThreshold::new)
                .map_err(|e| refuse(at("value"), e.to_string()))?;
            let max = step
                .max
                .map(|m| {
                    u64::try_from(m)
                        .map_err(|_| ThresholdError::NotANumber(m.to_string()))
                        .and_then(ConfidenceThreshold::new)
                        .and_then(|m| ConfidenceFilter::new(threshold, Some(m)).map(|_| m))
                        .map_err(|e| refuse(at("max"), e.to_string()))
                })
                .transpose()?;
            let value = threshold.to_string();
            if enabled {
                setup.push(SetupStep::SaveSetting {
                    id: step.id,
                    stage: info.id.into(),
                    key: info.output.into(),
                    value,
                    max: max.map(|m| m.to_string()),
                });
            }
            continue;
        }
        not_for("value", step.value.is_some())?;
        not_for("max", step.max.is_some())?;
        first_job_step.get_or_insert_with(|| step.id.clone());
        // The declared parameters ([`crate::info::ParamSpec`]); C2 and C10 write their defaults out.
        // Before the inputs: the parameters of a step can choose what it reads.
        let params =
            step_params(info, step.params.unwrap_or_default(), base).map_err(|m| refuse(at("params"), m))?;
        let mut inputs = BTreeMap::new();
        for bound in step.inputs.unwrap_or_default() {
            let source = steps
                .iter()
                .find(|s| s.id == bound)
                .ok_or_else(|| refuse(at("inputs"), format!("{bound} is not an earlier computation step")))?;
            if info.read_rule(&source.stage, &params) == crate::info::ReadRule::Unread {
                let under =
                    if info.reads.contains(&source.stage.as_str()) { " with these parameters" } else { "" };
                return Err(refuse(
                    at("inputs"),
                    format!("a {} step does not read the result of {bound}{under}", step.kind),
                ));
            }
            if inputs.insert(source.stage.clone(), bound.clone()).is_some() {
                return Err(refuse(at("inputs"), format!("two inputs give the result of {}", source.stage)));
            }
        }
        if let Some(missing) = info.reads.iter().find(|r| {
            info.read_rule(r, &params) == crate::info::ReadRule::Required && !inputs.contains_key(**r)
        }) {
            let kind = stage_info(missing).map_or(*missing, |i| i.name);
            return Err(refuse(
                at("inputs"),
                format!("a {} step needs the result of a {kind} step", step.kind),
            ));
        }
        if !info.one_of.is_empty() && info.one_of.iter().filter(|r| inputs.contains_key(**r)).count() != 1 {
            let kinds: Vec<&str> = info.one_of.iter().map(|r| stage_info(r).map_or(*r, |i| i.name)).collect();
            return Err(refuse(
                at("inputs"),
                format!(
                    "a {} step needs the result of exactly one of these steps: {}",
                    step.kind,
                    kinds.join(", ")
                ),
            ));
        }
        let output = if info.step == StepKind::Export {
            let template = step.path.ok_or_else(|| refuse(at("path"), "an export step needs a path"))?;
            let expanded =
                expand_template(&template, &project.name(), &step.id).map_err(|e| refuse(at("path"), e))?;
            let path = resolve(base, &expanded, &at("path"))?;
            if enabled {
                if let Some((_, other)) = outputs.iter().find(|(p, _)| *p == path) {
                    return Err(refuse(at("path"), format!("the step {other} writes the same path")));
                }
                if project.holds(&path) {
                    return Err(refuse(at("path"), "an output inside the project folder"));
                }
                outputs.push((path.clone(), step.id.clone()));
            }
            Some(Output { path, replace: step.replace.unwrap_or(false) })
        } else {
            not_for("path", step.path.is_some())?;
            not_for("replace", step.replace.is_some())?;
            None
        };
        // A point export reads the source that its `source` names: the dense cloud, or the
        // orientation for the tie points.
        if info.id == crate::info::C11.id {
            let read = crate::info::point_source_read(&params);
            if !inputs.contains_key(read) {
                let kind = stage_info(read).map_or(read, |i| i.name);
                return Err(refuse(
                    at("inputs"),
                    format!("a {} step with this source needs the result of a {kind} step", step.kind),
                ));
            }
        }
        if let Some(text) = step.product {
            if info.step != StepKind::Product {
                return Err(refuse(at("product"), format!("a {} step passes on no product", step.kind)));
            }
            if enabled {
                return Err(refuse(
                    at("product"),
                    "a switched-on step makes its own product; only a switched-off step names one",
                ));
            }
            let header: ContentHash = text
                .parse()
                .map_err(|_| refuse(at("product"), format!("{text:?} is not a product header")))?;
            products.insert(step.id.clone(), header);
        }
        steps.push(JobStep { id: step.id, stage: info.id.into(), enabled, inputs, params, output });
    }
    for (path, step) in &outputs {
        for s in &setup {
            if let SetupStep::AddImages { folder, .. } = s
                && path.starts_with(folder)
            {
                return Err(refuse(format!("step {step}"), "an output inside a source folder"));
            }
        }
    }
    Ok(Workflow { version: form.version, project, on_failure: form.on_failure, gpu, setup, steps, products })
}
