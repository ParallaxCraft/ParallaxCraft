//! C13 raster export (MVP-C13; plans/fv/formats.md §7.2 rows "Plan-view orthomosaic", rules
//! "Staged export", "Export stage contract", "Byte-reproducible (D24)", §7.5 row "Plan-view
//! orthomosaic image", §3.8 "Export transform"). The orthomosaic of C10 leaves the project as a
//! PNG, JPEG, or TIFF with a mask file and a side file (the full 3D grid in the file frame), and
//! on request a smaller copy with its own mask and side file. The method (the encoders, the
//! size rule, the area filter, the grid transform, the check) is in `parallaxcraft-formats`
//! (layer 2); this module has the task contracts and the checks.
//!
//! The stage writes only at the staging place of its step beside the destination: it gives the
//! engine the staged set (file names and hashes) and the engine checks it there and publishes it
//! as a new folder (jobs §4.6 "Export publication"). A cache hit is not a published file.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c13.export` | one CPU task | required; declared outcome `unrepresentable` | the orthomosaic header, the model frame state; the step parameters | [`ExportOutcome`]: it plans the export ([`PlanOutcome`]: the complete file set with names, formats and sizes, the transform, the ids; or a typed refusal), encodes the image, mask, and side file of each image group (`main`, and `copy` when asked) side by side, and checks the set in memory |
//!
//! No kind accepts reduced input. The four ends stay apart: a refusal in the plan
//! (`no_valid_solution` with the refusal as the reason; nothing runs), an attempt failure (the
//! job system retries or pauses), a failed check (`no_valid_solution`), and `unrepresentable`
//! (a limit of a format found while encoding: no retry, nothing published). A `partial`
//! orthomosaic is exported with its limits (the stage ends `partial` after the publication).
//!
//! # The method
//!
//! The grid of the orthomosaic is read in the internal frame of its component
//! (`Manifest::internal_geometry`); the writer applies the export transform once, in `f64`
//! (formats §3.8): the model frame, `s = 1`, `d = 0`, `Q` the rotation of the model frame state
//! (the **Q trap** of the bead: `Q_formats = Qᵀ_sparse`). The plan refuses a product whose frame
//! is not the bound model frame, and one whose plan frame is not that rotation (a grid never
//! gets rotated twice). The raster is read tile by tile in bounded row blocks.
//!
//! # Choices where the plan is silent (MVP)
//!
//! They are written out in the crate document of `parallaxcraft-formats` (the format profile,
//! [`parallaxcraft_formats::PROFILE_VERSION`]) and in the close reason of the bead. The names in the output folder
//! are `orthomosaic.<png|jpg|tif>`, `orthomosaic.mask.png`, `orthomosaic.grid.json`, and with a
//! copy `orthomosaic.small.*`. The defaults of the parameters are in [`crate::info::C13`].
//! Independent readers: the tier-0 tests of `parallaxcraft-formats` read every format with the
//! `png`, `tiff`, and `jpeg-decoder` crates, never with the writer's code.
//!
//! # While C10 is a stub
//!
//! A C13 step that reads an orthomosaic made by a stub (its kind starts with `stub.`) runs the
//! C13 stub kind, as before.

use std::collections::BTreeMap;

use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_formats::check::check_raster_views;
use parallaxcraft_formats::encode::{Group, RasterIds, StagedOutput, encode_group, world_file_fits};
use parallaxcraft_formats::plan::{
    Background, BigTiff, DEFAULT_JPEG_QUALITY, RasterFormat, RasterPlan, RasterRequest, TiffCompression,
    TiffLayout, TiffOptions, plan_raster,
};
use parallaxcraft_formats::raster::{Grid as FileGrid, RasterSource, RowBlock as FileRows};
use parallaxcraft_formats::{ExportError, ExportTransform};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, Resources, SolutionStatus};
use rayon::prelude::*;

use super::c04_model_frame::{put_hand_param, read_state, with_task_frame};
use super::c10_orthomosaic::{self, Reader};
use super::export_set::{
    self, CheckedExport, EXPORT_RESOURCES, ExportOutcome, PARAM_MEMORY, Staging, declared_memory,
    export_failure, export_task, model_frame_transform, product_header, put_outcome, usable, wrong_input,
};
use super::stub::{StubKind, StubStage};
use crate::info::C13 as INFO;
use crate::stage::{Assembled, ExportSummary, Planned, StageError, StageInfo, StageInputs, StagePackage};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The version of the task contracts of this package (raised with the method or the checks).
pub const KIND_VERSION: u32 = 3;
/// The name of the files of the export folder, without the extension.
pub const BASE_NAME: &str = "orthomosaic";

/// How far the rotation of the model frame state may be from `Qᵀ` of the plan frame of the
/// orthomosaic (both come from the same rotation: this is a rounding bound).
const FRAME_TOLERANCE: f64 = 1e-9;

/// The plan of the export: everything the encoding and the check need, from the pinned inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportPlan {
    pub transform: ExportTransform,
    pub request: RasterRequest,
    /// The complete file set, with names, formats and sizes.
    pub files: RasterPlan,
    pub ids: RasterIds,
    /// The limits of a `partial` orthomosaic; empty for a complete one.
    pub limits: Vec<String>,
}

/// The plan of the export, or the refusal.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanOutcome {
    Plan(Box<ExportPlan>),
    Refused { code: String, detail: String },
}

fn param<'a>(params: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    params.get(key).map(String::as_str)
}

/// The request of the step from its parameters in canonical text (the defaults are the ones of
/// the parameter specs, written once in [`crate::info::C13`]).
fn request_of(params: &BTreeMap<String, String>) -> Result<RasterRequest, String> {
    let spec = |k: &str| INFO.param(k).map(|p| p.default).unwrap_or_default();
    let format = match param(params, "format").unwrap_or_else(|| spec("format")) {
        "png" => RasterFormat::Png,
        "jpeg" => RasterFormat::Jpeg,
        "tiff" => RasterFormat::Tiff,
        other => return Err(format!("{other:?} is not a raster format")),
    };
    let jpeg_quality = match param(params, "jpeg_quality") {
        Some(q) => q.parse::<u8>().map_err(|_| format!("{q:?} is not a JPEG quality"))?,
        None => DEFAULT_JPEG_QUALITY,
    };
    let background = match param(params, "background").unwrap_or_else(|| spec("background")) {
        "black" => Background::Black,
        "white" => Background::White,
        other => return Err(format!("{other:?} is not a background")),
    };
    let copy_long_side = match param(params, "copy_long_side") {
        Some(l) => Some(l.parse::<u32>().map_err(|_| format!("{l:?} is not a long side"))?),
        None => None,
    };
    let word = |k: &str| param(params, k).unwrap_or_else(|| spec(k));
    let compression = match word("tiff_compression") {
        "none" => TiffCompression::None,
        "lzw" => TiffCompression::Lzw,
        "deflate" => TiffCompression::Deflate,
        "jpeg" => TiffCompression::Jpeg,
        other => return Err(format!("{other:?} is not a TIFF compression")),
    };
    let layout = match word("tiff_layout") {
        "auto" => TiffLayout::Auto,
        "tiled" => TiffLayout::Tiled,
        "strips" => TiffLayout::Strips,
        other => return Err(format!("{other:?} is not a TIFF layout")),
    };
    let bigtiff = match word("bigtiff") {
        "auto" => BigTiff::Auto,
        "on" => BigTiff::On,
        other => return Err(format!("{other:?} is not a BigTIFF choice")),
    };
    let world_file = match word("world_file") {
        "off" => false,
        "on" => true,
        other => return Err(format!("{other:?} is not on or off")),
    };
    Ok(RasterRequest {
        format,
        jpeg_quality,
        background,
        copy_long_side,
        base_name: BASE_NAME.into(),
        tiff: TiffOptions { compression, layout, bigtiff },
        world_file,
    })
}

fn open_ortho<'a>(store: &'a dyn ArtifactStore, header: &ContentHash) -> Result<Reader<'a>, TaskFailure> {
    c10_orthomosaic::open(store, header).map_err(|e| wrong_input(e.to_string()))
}

/// The grid of the orthomosaic in the internal frame of its component.
fn file_grid(reader: &Reader<'_>) -> FileGrid {
    let g = &reader.manifest.grid;
    let geo = &reader.manifest.internal_geometry;
    FileGrid {
        width: g.width,
        height: g.height,
        origin: geo.origin,
        column_step: geo.column_step,
        row_step: geo.row_step,
    }
}

/// The orthomosaic as a bounded raster source for the encoders.
struct OrthoSource<'a, 'r> {
    reader: &'r Reader<'a>,
    grid: FileGrid,
}

impl RasterSource for OrthoSource<'_, '_> {
    fn grid(&self) -> FileGrid {
        self.grid
    }

    fn read_rows(&self, y0: u32, rows: u32) -> Result<FileRows, ExportError> {
        let b = self.reader.read_rows(y0, rows).map_err(|e| ExportError::Input(e.to_string()))?;
        Ok(FileRows { width: b.width, rows: b.rows, rgb: b.rgb, state: b.state })
    }
}

/// The peak memory of the export task from the size of the orthomosaic in its header and the
/// request (pxc-xbq1: the plan's bounded encoding); `None` when the request does not plan (the
/// task then refuses it).
fn plan_memory(
    store: &dyn ArtifactStore,
    ortho: &ContentHash,
    params: &BTreeMap<String, String>,
) -> Result<Option<u64>, StageError> {
    let header = product_header(store, ortho)?;
    let (width, height) = (usable(&header, "width"), usable(&header, "height"));
    let (Ok(width), Ok(height)) = (u32::try_from(width), u32::try_from(height)) else { return Ok(None) };
    let Ok(request) = request_of(params) else { return Ok(None) };
    Ok(plan_raster(width, height, &request).ok().map(|p| p.memory_bytes))
}

/// The plan of the export of the orthomosaic `ortho`, opened as `reader`, in the model frame
/// `frame`.
fn plan_outcome(
    params: &BTreeMap<String, String>,
    ortho: &ContentHash,
    reader: &Reader<'_>,
    frame: &ContentHash,
    store: &dyn ArtifactStore,
) -> Result<PlanOutcome, TaskFailure> {
    let refuse = |code: &str, detail: String| Ok(PlanOutcome::Refused { code: code.into(), detail });
    let request = match request_of(params) {
        Ok(r) => r,
        Err(detail) => return refuse("bad_parameter", detail),
    };
    let state = with_task_frame(read_state(store, frame)?, params)?;
    let content = &reader.content;
    let frame_ref = state.frame_ref();
    if content.frame != Some(frame_ref) {
        return refuse(
            "frame_mismatch",
            format!(
                "the orthomosaic is not in the frame of the bound model frame (orientation {}, component {})",
                state.orientation, state.component
            ),
        );
    }
    let limits = match content.solution_status {
        SolutionStatus::Complete => vec![],
        SolutionStatus::Partial => content.limits.iter().map(|l| l.code.clone()).collect(),
        SolutionStatus::Failed => {
            return refuse("failed_input", "the orthomosaic has no valid solution".into());
        }
    };
    let transform = model_frame_transform(&state)?;
    // The plan frame of the product stores the columns of `Q · P`: `Q` of the model frame
    // (`X_model = Qᵀ X`, so `Q` is the transpose of the export rotation) and `P` the plan axes of
    // the projection in the model frame (the identity from the top). A difference would rotate
    // the grid twice or not at all. The export puts the grid where it lies in the model frame,
    // whatever side it is seen from.
    let m = &reader.manifest;
    let q = nalgebra::Matrix3::from_fn(|r, c| transform.rotation[c][r]);
    let p = nalgebra::Matrix3::from_fn(|r, c| m.projection_axes[c][r]);
    let plan = nalgebra::Matrix3::from_fn(|r, c| m.plan_frame[c][r]);
    if (q * p - plan).abs().max() > FRAME_TOLERANCE {
        return refuse(
            "frame_mismatch",
            "the plan frame of the orthomosaic is not the bound model frame turned by its projection".into(),
        );
    }
    let counts = &reader.manifest.counts;
    if counts.observed == 0 {
        return refuse(
            "no_valid_pixel",
            format!(
                "no pixel of the orthomosaic has a valid sample ({} pixels)",
                reader.manifest.grid.pixels()
            ),
        );
    }
    // A world file holds only a grid parallel to the XY plane of the file frame: known here, so
    // a tilted grid is refused before any encoding.
    if request.world_file {
        match world_file_fits(&file_grid(reader), &transform) {
            Ok(()) => {}
            Err(ExportError::Refused(detail)) => return refuse("refused", detail),
            Err(e) => return Err(export_failure(e)),
        }
    }
    let grid = &reader.manifest.grid;
    let files = match plan_raster(grid.width, grid.height, &request) {
        Ok(p) => p,
        Err(ExportError::Refused(detail)) => return refuse("refused", detail),
        Err(e) => return Err(export_failure(e)),
    };
    // The surface that the orthomosaic was made from is one of its inputs (`c08` or `c09`).
    let surface = ["c08", "c09"]
        .iter()
        .find_map(|r| content.inputs.iter().find(|i| i.role == *r))
        .map(|i| i.hash.to_hex())
        .ok_or_else(|| wrong_input("the orthomosaic names no surface among its inputs"))?;
    Ok(PlanOutcome::Plan(Box::new(ExportPlan {
        transform,
        request,
        files,
        ids: RasterIds { orthomosaic: ortho.to_hex(), surface, component: state.component.to_string() },
        limits,
    })))
}

#[derive(Debug)]
struct ExportTask;

impl TaskKind for ExportTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c13.export",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// The threads that read the blocks and code the tiles; the memory is the floor below the
    /// plan's ([`plan_memory`]).
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { memory: 256 << 20, ..EXPORT_RESOURCES }]
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [ortho, frame] = input.inputs.as_slice() else {
            return Err(wrong_input("two inputs: the orthomosaic and the model frame state"));
        };
        let reader = open_ortho(env.store(), ortho)?;
        let plan = match plan_outcome(&input.params, ortho, &reader, frame, env.store())? {
            PlanOutcome::Plan(plan) => plan,
            PlanOutcome::Refused { code, detail } => {
                return put_outcome(env, &ExportOutcome::Refused { reason: format!("{code}: {detail}") });
            }
        };
        env.check_cancel()?;
        let groups: &[Group] =
            if plan.files.copy.is_some() { &[Group::Main, Group::Copy] } else { &[Group::Main] };
        let source = OrthoSource { reader: &reader, grid: file_grid(&reader) };
        // The files at the staging place of the step, their parts beside them (pxc-zeie).
        let staging = Staging::open(input, env)?;
        let encoded: Vec<_> = tracing::info_span!("encode").in_scope(|| {
            groups
                .par_iter()
                .map(|g| {
                    encode_group(
                        &source,
                        &plan.files,
                        &plan.request,
                        &plan.transform,
                        &plan.ids,
                        *g,
                        &staging,
                    )
                })
                .collect()
        });
        let mut staged: Vec<StagedOutput> = Vec::new();
        for group in encoded {
            match group {
                Ok(done) => staged.extend(done.files),
                Err(ExportError::CheckFailed(reason)) => {
                    return put_outcome(env, &ExportOutcome::CheckFailed { reason });
                }
                Err(e) => return Err(export_failure(e)),
            }
        }
        // The folder lists the files in the order of the plan.
        let order = |name: &str| plan.files.files.iter().position(|f| f.name == name).unwrap_or(usize::MAX);
        staged.sort_by_key(|f| order(&f.name));
        env.check_cancel()?;
        let views: Vec<_> = staged.iter().map(StagedOutput::view).collect();
        let outcome = match tracing::info_span!("check").in_scope(|| check_raster_views(&views, &plan.files))
        {
            Ok(()) => ExportOutcome::Checked(Box::new(CheckedExport {
                summary: ExportSummary {
                    files: staged.iter().map(|f| (f.name.clone(), f.artifact)).collect(),
                    ..ExportSummary::default()
                },
                limits: plan.limits,
                ..CheckedExport::default()
            })),
            Err(ExportError::CheckFailed(reason)) => ExportOutcome::CheckFailed { reason },
            Err(e) => return Err(export_failure(e)),
        };
        put_outcome(env, &outcome)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }
}

static EXPORT: ExportTask = ExportTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c13", per_image: false, export: true };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
static KINDS: [&dyn TaskKind; 2] = [&EXPORT, &STUB_KIND];

/// Whether the orthomosaic that the step reads was made by the C10 stub.
fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    let ortho = inputs
        .reads
        .get("c10")
        .ok_or_else(|| StageError::Invalid("the orthomosaic (c10) is not bound".into()))?;
    let bytes = inputs.store.get(ortho, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(ortho, &bytes)
        .map_err(|e| StageError::Invalid(format!("the orthomosaic product {ortho}: {e}")))?;
    Ok(content.product.starts_with("stub."))
}

/// The C13 package.
#[derive(Debug)]
pub struct RasterExportPackage;

pub static STAGE: RasterExportPackage = RasterExportPackage;

impl StagePackage for RasterExportPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.plan(inputs);
        }
        let bound = |r: &str| {
            inputs.reads.get(r).copied().ok_or_else(|| StageError::Invalid(format!("{r} is not bound")))
        };
        let mut params = inputs.settings.clone();
        if let Some(memory) = plan_memory(inputs.store, &bound("c10")?, &params)? {
            params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        }
        put_hand_param(inputs, &mut params)?;
        let task = export_task(&EXPORT, vec![bound("c10")?, bound("c04")?], params);
        Ok(Planned { tasks: vec![task], complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.assemble(inputs, scope);
        }
        export_set::assemble(inputs, |_| Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::info::ParamKind;

    /// The format a parameter needs beside it (the rules of `check_raster_params`).
    fn companion(key: &str) -> Option<&'static str> {
        match key {
            "jpeg_quality" => Some("jpeg"),
            "tiff_compression" | "tiff_layout" | "bigtiff" => Some("tiff"),
            _ => None,
        }
    }

    /// Each value of each step parameter is accepted by the schema, reaches the request of the
    /// writers, and changes the parameters of the export task (which carries the step's checked
    /// parameters, so its cache key); the defaults give the request of a step that sets nothing.
    #[test]
    fn every_setting_value_reaches_the_writer_request_and_the_task_key() {
        let default = request_of(&INFO.checked_params(BTreeMap::new()).unwrap()).unwrap();
        assert_eq!(default.tiff, TiffOptions::default());
        assert!(!default.world_file);
        let mut keys = BTreeSet::new();
        for spec in INFO.params {
            let values: Vec<String> = match spec.kind {
                ParamKind::Choice(words) => words.iter().map(|w| w.to_string()).collect(),
                ParamKind::Integer { min, max } => vec![(min + 1).to_string(), max.to_string()],
                _ => Vec::new(),
            };
            assert!(!values.is_empty(), "{}: no values", spec.key);
            for value in values {
                let mut given = BTreeMap::from([(spec.key.to_string(), value.clone())]);
                if let Some(format) = companion(spec.key) {
                    given.insert("format".into(), format.into());
                }
                let params = INFO.checked_params(given).unwrap();
                let r = request_of(&params).unwrap();
                let reached = match spec.key {
                    "format" => format!("{:?}", r.format).to_lowercase() == value,
                    "jpeg_quality" => r.jpeg_quality.to_string() == value,
                    "background" => format!("{:?}", r.background).to_lowercase() == value,
                    "copy_long_side" => r.copy_long_side.map(|l| l.to_string()) == Some(value.clone()),
                    "tiff_compression" => format!("{:?}", r.tiff.compression).to_lowercase() == value,
                    "tiff_layout" => format!("{:?}", r.tiff.layout).to_lowercase() == value,
                    "bigtiff" => format!("{:?}", r.tiff.bigtiff).to_lowercase() == value,
                    "world_file" => (if r.world_file { "on" } else { "off" }) == value,
                    _ => false,
                };
                assert!(reached, "{} = {value}", spec.key);
                // The default of a written parameter is the step that sets nothing; every other
                // value gives the plan task parameters of its own.
                let new = keys.insert(params);
                if !(spec.written && value == spec.default) {
                    assert!(new, "{} = {value} gives the plan task its own parameters", spec.key);
                }
            }
        }
        // A TIFF setting of another format, and the JPEG quality of another format, are refused.
        for (key, value) in [("tiff_compression", "lzw"), ("bigtiff", "on"), ("tiff_layout", "strips")] {
            let given = BTreeMap::from([(key.to_string(), value.to_string())]);
            assert!(INFO.checked_params(given).is_err(), "{key} with png");
        }
        // The JPEG quality is a setting of the JPEG-coded TIFF too: it reaches the request and
        // gives the plan task its own parameters; with another TIFF compression it is refused.
        let tiff = |compression: &str, quality: Option<&str>| {
            let mut given = BTreeMap::from([
                ("format".to_string(), "tiff".to_string()),
                ("tiff_compression".to_string(), compression.to_string()),
            ]);
            given.extend(quality.map(|q| ("jpeg_quality".to_string(), q.to_string())));
            INFO.checked_params(given)
        };
        let plain = tiff("jpeg", None).unwrap();
        let low = tiff("jpeg", Some("40")).unwrap();
        assert_ne!(plain, low);
        let r = request_of(&low).unwrap();
        assert_eq!((r.tiff.compression, r.jpeg_quality), (TiffCompression::Jpeg, 40));
        assert!(tiff("lzw", Some("40")).is_err(), "jpeg_quality with tiff_compression = lzw");
    }
}
