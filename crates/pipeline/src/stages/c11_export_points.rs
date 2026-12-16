//! C11 point export (MVP-C11; plans/fv/formats.md §7.2 "Staged export", "Export stage
//! contract", "Byte-reproducible (D24)", §7.5 row "PLY", §3.8 "Export transform"; dense §5.11
//! "Saved confidence threshold"). The dense cloud, or the tie points of the orientation, leave
//! the project as a PLY (binary or ASCII) or a text file, with the attributes the step asks for,
//! and a side file with the frame; the method (the writer and the transform) is in
//! `parallaxcraft-formats` (layer 2). This module has the task contracts and the checks.
//!
//! The stage writes only at the staging place of its step beside the destination: it gives the
//! engine the staged set (file names and hashes) and the engine checks it there and publishes it
//! (jobs §4.6 "Export publication"). A cache hit is not a published file.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c11.export` | one CPU task | required; declared outcome `unrepresentable` | the dense cloud header, the model frame state; the saved threshold; the step parameters | [`ExportOutcome`]: it plans the export ([`PlanOutcome`]: the files, the point count, the transform; or a typed refusal), encodes `points.ply` or `points.txt` and `points.json`, and checks both in memory |
//!
//! No point at or above the threshold, a cloud in another frame than the bound model frame, or a
//! failed check ends the stage `failed` with `no_valid_solution`: nothing is published. A
//! `partial` cloud is exported with its limits (the engine ends the stage `partial` after the
//! publication).
//!
//! # The method
//!
//! A point is written when `support >= T` (`ConfidenceThreshold::keeps`, inclusive), `T` the saved
//! threshold of the pinned revision, and `support <= M` when a maximum `M` is saved
//! (`ConfidenceFilter`, C7), read from the full-resolution blocks in cloud order; the
//! cloud artifact is never changed. The writer applies the export transform once, in `f64`,
//! before any cast (formats §3.8): the model frame, `s = 1`, `d = −shift`, `Q` the rotation of the
//! model frame state (`ModelFrame::rotation`, which is `Qᵀ` of the work volume: the **Q trap**
//! of the bead, `Q_formats = Qᵀ_sparse`). The cloud must be in the frame that the model frame
//! state names (the orientation payload and component), else `frame_mismatch`.
//!
//! # The step parameters ([`crate::info::C11`])
//!
//! - `format`: `ply` (default) or `text` (one point a line, no header; the side file names the
//!   columns). `ply_encoding`: `binary` (default) or `ascii`, for `ply` only.
//! - `normals`, `colours`, `confidence`: `on` (default) or `off` (the names of C6's `colours`
//!   and of the surface export). `on` writes the attribute when
//!   the cloud holds it: a cloud made without colours (C6 `colours = off`,
//!   `usable.coloured_points` 0) is written without colour. The side file lists the columns.
//! - `shift`: `x,y,z` in file units, subtracted from every coordinate after the rotation; the
//!   side file gives it and the transform that holds it.
//! - `source`: `dense_cloud` (default; the step binds a dense cloud) or `tie_points` (the step
//!   binds the orientation, which must be the one of the model frame state, else
//!   `frame_mismatch`). Tie points have no native confidence (formats §7.2 row "Point cloud"):
//!   they are not filtered by the saved threshold, which is then no input, and get no
//!   `confidence` property, never a made-up 0; they have no normal. Their colour is the mean of
//!   the key point colours (C2, sparse §5.2 "Key point record") of their support observations,
//!   read through the matches product that the orientation names as its input; an orientation
//!   with no matches input has no colour. The export frame and the shift are those of the dense
//!   cloud. The tie points are written in the order of the component (by track id).
//!
//! Every parameter given is an input of the task, so a changed value computes again.
//!
//! # Choices where the plan is silent (MVP)
//!
//! - Positions of a binary PLY are `float` when the precision rule of formats §7.2 holds for the
//!   dense cloud's stated spacing and bounds after the export transform and shift
//!   ([`PositionType::choose`]), else `double`; tie points have no stated spacing and are
//!   `double`. The choice is a function of the cloud, the frame and the shift, which are inputs
//!   of the task (so of its cache key); the side file's `precision` states it. ASCII and text
//!   write the shortest decimals that read back the same `f64`. No `class`.
//! - The output is a folder of two files, the point file and `points.json` (the side file with
//!   the transform, the shift, the frame, the unit, the frame status, the component, the
//!   columns, and the threshold; app §2.7: a multi-file export has its own output folder).
//! - One cloud of one component per file: the cloud product is of one component.
//! - Independent reader: the tier-0 test reads the bytes with a parser written from the PLY
//!   specification (Turk, 1994), never with this writer's code.
//!
//! # While C6 is a stub
//!
//! A C11 step that reads a cloud made by a stub (its kind starts with `stub.`) runs the C11 stub
//! kind, as before.

use std::collections::BTreeMap;

use parallaxcraft_artifact::dense_cloud::HEADER_ROLE;
use parallaxcraft_artifact::matches::Tracks;
use parallaxcraft_artifact::orientation::{COMPONENT_ROLE, TiePoint};
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_formats::ExportTransform;
use parallaxcraft_formats::ply::{
    PlyPoint, PointAttributes, PointCheck, PointEncoding, PointLayout, PositionType,
};
use parallaxcraft_formats::side::{PointSideFile, SIDE_FORMAT};
use parallaxcraft_pointcloud::cloud::CloudRefs;
use parallaxcraft_pointcloud::histogram::SupportHistogram;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{
    CONFIDENCE_MAX_KEY, CONFIDENCE_THRESHOLD_KEY, ConfidenceFilter, ConfidenceThreshold, ContentHash,
    ContentRef, Resources, SolutionStatus,
};
use rayon::prelude::*;

use super::c02_match::{read_features, read_matches};
use super::c03_orient::read_component;
use super::c04_model_frame::{put_hand_param, read_state, with_task_frame};
use super::c06_dense_cloud::{BLOCK_POINTS, USABLE_COLOURED, read_block, read_dense_cloud};
use super::export_set::{
    self, CheckedExport, EXPORT_RESOURCES, ExportOutcome, PARAM_MEMORY, StagedWriter, Staging,
    declared_memory, export_task, model_frame_transform, product_header, put_outcome, usable, wrong_input,
};
use super::stub::{StubKind, StubStage};
use crate::info::{C11 as INFO, TIE_POINTS_SOURCE, point_source_read};
use crate::stage::{Assembled, ExportSummary, Planned, StageError, StageInfo, StageInputs, StagePackage};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The version of the task contracts of this package (raised with the writer or the checks).
pub const KIND_VERSION: u32 = 5;
/// The names of the files of the export folder: the point file (PLY or text) and the side file.
pub const PLY_NAME: &str = "points.ply";
pub const TEXT_NAME: &str = "points.txt";
pub const SIDE_NAME: &str = "points.json";

/// The reservation of the task: some threads (the encoding of the blocks and the hash are a small
/// part of a second with 8; the rest is the disk). Its memory is the floor below the size that
/// the plan declares ([`export_memory`]).
const FILE_RESOURCES: Resources = Resources { cpu: 8, memory: MEMORY_BASE, ..EXPORT_RESOURCES };
/// The blocks of the cloud that are encoded at the same time; a cancel is seen between groups.
/// The file is written by groups: one group is encoded while the one before it is written and
/// checked, so the task holds two groups of the file, never the whole file (pxc-xbq1).
const BLOCK_GROUP: usize = 16;
/// The memory of the task beside its blocks and records: the code, the plan, the side file, the
/// write buffer of the staged file.
const MEMORY_BASE: u64 = 256 << 20;
/// The bytes of a decoded block a point (positions, normals, colours, support) with the stored
/// bytes it is decoded from.
const BLOCK_BYTES_PER_POINT: u64 = 2 * (24 + 12 + 3 + 1);
/// The bytes a tie point export holds a tie point (the component's record with its support and
/// solved lists, the colour) and an observation of the matches (the track records, the location
/// colours of its image).
const TIE_POINT_BYTES: u64 = 512;
const OBSERVATION_BYTES: u64 = 64;
/// The points of a tie point file that are encoded before they are written.
const TIE_POINT_GROUP: usize = 1 << 16;

/// The plan of the export: everything the encoding and the check need, from the pinned inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportPlan {
    /// What the file holds: the dense cloud or the tie points.
    pub source: PointSource,
    /// The source product header: the dense cloud, or the orientation.
    pub cloud: ContentHash,
    /// The frame of the points: the orientation payload and the component.
    pub frame: ContentRef,
    /// The saved minimum: the dense cloud only (tie points have no native confidence).
    pub threshold: Option<u8>,
    /// The saved upper bound, when there is one.
    pub threshold_max: Option<u8>,
    /// The encoding and the attributes of the point file: those the step asks for that the cloud
    /// holds (a cloud made with C6 `colours = off` has no colour).
    pub layout: PointLayout,
    /// The shift that the step subtracts from the export frame (in `transform` already).
    pub shift: [f64; 3],
    /// The points that the file holds (those the filter keeps).
    pub points: u64,
    /// The points of the cloud.
    pub total: u64,
    pub transform: ExportTransform,
    /// The blocks of the cloud, in point order (none for tie points).
    pub blocks: Vec<ContentHash>,
    /// Tie points: the payload of the component that holds them.
    pub component: Option<ContentHash>,
    /// Tie points: the matches product that gives their colour, when the file holds colour.
    pub matches: Option<ContentHash>,
    pub partial: bool,
}

/// The source of the points of an export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointSource {
    DenseCloud,
    TiePoints,
}

impl ExportPlan {
    /// The confidence filter of the plan: none for a source with no native confidence.
    fn filter(&self) -> Result<Option<ConfidenceFilter>, TaskFailure> {
        let Some(min) = self.threshold else { return Ok(None) };
        let bound = |v: u8| ConfidenceThreshold::new(u64::from(v)).map_err(|e| wrong_input(e.to_string()));
        let max = self.threshold_max.map(bound).transpose()?;
        ConfidenceFilter::new(bound(min)?, max).map(Some).map_err(|e| wrong_input(e.to_string()))
    }

    /// The name of the point file.
    pub fn file_name(&self) -> &'static str {
        if self.layout.encoding == PointEncoding::Text { TEXT_NAME } else { PLY_NAME }
    }
}

/// What the step asks for (its parameters, [`crate::info::C11`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Request {
    encoding: PointEncoding,
    /// The attributes asked for; the file holds those of them that the cloud holds.
    attributes: PointAttributes,
    shift: [f64; 3],
    source: PointSource,
}

/// The request of the step from its parameters in canonical text, the stage's defaults for the
/// ones not given. The rules between them are checked before any job; again here, because a task
/// never trusts its caller.
fn request_of(params: &BTreeMap<String, String>) -> Result<Request, String> {
    let get = |key: &str| {
        let spec = INFO.param(key).ok_or_else(|| format!("c11 has no parameter {key}"))?;
        match params.get(key) {
            Some(text) => spec.check(text),
            None => Ok(spec.default.to_string()),
        }
    };
    let encoding = match (get("format")?.as_str(), get("ply_encoding")?.as_str()) {
        ("text", _) if params.contains_key("ply_encoding") => {
            return Err("ply_encoding is a setting of the ply format only".into());
        }
        ("text", _) => PointEncoding::Text,
        ("ply", "ascii") => PointEncoding::PlyAscii,
        ("ply", _) => PointEncoding::PlyBinary,
        (other, _) => return Err(format!("{other:?} is not a point format")),
    };
    let on = |key: &str| get(key).map(|v| v == "on");
    let attributes =
        PointAttributes { normal: on("normals")?, colour: on("colours")?, confidence: on("confidence")? };
    let shift_text = get("shift")?;
    let mut shift = [0.0; 3];
    for (slot, word) in shift.iter_mut().zip(shift_text.split(',')) {
        *slot = word.parse().map_err(|_| format!("{shift_text:?} is not a shift"))?;
    }
    let source =
        if get("source")? == TIE_POINTS_SOURCE { PointSource::TiePoints } else { PointSource::DenseCloud };
    Ok(Request { encoding, attributes, shift, source })
}

/// The plan of the export, or the refusal.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanOutcome {
    Plan(Box<ExportPlan>),
    Refused { code: String, detail: String },
}

/// The side file that belongs to a plan.
fn side_file(plan: &ExportPlan) -> PointSideFile {
    PointSideFile {
        format: SIDE_FORMAT.into(),
        version: 1,
        file: plan.file_name().into(),
        points: plan.points.to_string(),
        precision: plan.layout.positions.name().into(),
        encoding: plan.layout.encoding,
        columns: plan.layout.columns().into_iter().map(String::from).collect(),
        frame: "model".into(),
        frame_status: "scale_not_known".into(),
        unit: "model units".into(),
        crs: None,
        component: plan.frame.local.0,
        cloud: plan.cloud.to_hex(),
        source: match plan.source {
            PointSource::DenseCloud => "dense_cloud",
            PointSource::TiePoints => "tie_points",
        }
        .into(),
        transform: plan.transform,
        shift: plan.shift,
        confidence_min: plan.threshold,
        confidence_max: plan.threshold_max,
    }
}

/// The saved minimum (always an input) and the saved maximum (an input only when one is saved).
fn filter_of(params: &BTreeMap<String, String>) -> Result<ConfidenceFilter, TaskFailure> {
    let text = params
        .get(CONFIDENCE_THRESHOLD_KEY)
        .ok_or_else(|| wrong_input("the saved confidence threshold is not an input of the task"))?;
    let min =
        ConfidenceThreshold::from_text(text).map_err(|e| wrong_input(format!("the saved threshold: {e}")))?;
    let max = params
        .get(CONFIDENCE_MAX_KEY)
        .map(|t| ConfidenceThreshold::from_text(t))
        .transpose()
        .map_err(|e| wrong_input(format!("the saved maximum: {e}")))?;
    ConfidenceFilter::new(min, max).map_err(|e| wrong_input(e.to_string()))
}

/// The number of points that `filter` keeps: from the stored histogram, which the header's
/// count must equal (a cloud with no histogram has "not known" counts: the support columns are
/// then read block by block).
fn kept_points(
    store: &dyn ArtifactStore,
    histogram: Option<&ContentHash>,
    blocks: &[ContentHash],
    total: u64,
    filter: ConfidenceFilter,
) -> Result<u64, TaskFailure> {
    if let Some(h) = histogram {
        let bytes = store.get(h, &READ_BUDGET)?;
        let histogram = SupportHistogram::from_bytes(&bytes).map_err(|e| wrong_input(e.to_string()))?;
        if histogram.total() != total {
            return Err(wrong_input(format!(
                "the histogram counts {} points, the cloud header {total}",
                histogram.total()
            )));
        }
        return Ok(histogram.kept_in(filter));
    }
    let mut kept = 0u64;
    for b in blocks {
        kept += read_block(store, b)?.support.iter().filter(|s| filter.keeps(**s)).count() as u64;
    }
    Ok(kept)
}

/// The export transform of the model frame state with the shift of the request: Q of the file is
/// the rotation that maps the internal frame of the component to the model frame, `Qᵀ` of the
/// work volume (the Q trap). The shift comes last: `d = t − shift`, with the frame translation
/// `t = 0` in the model frame.
fn transform_of(
    state: &super::c04_model_frame::ModelFrameState,
    shift: [f64; 3],
) -> Result<ExportTransform, TaskFailure> {
    let mut transform = model_frame_transform(state)?;
    for (d, shift) in transform.shift.iter_mut().zip(shift) {
        *d -= shift;
    }
    Ok(transform)
}

fn plan_outcome(input: &TaskInput, env: &dyn TaskEnv) -> Result<PlanOutcome, TaskFailure> {
    let [source, frame] = input.inputs.as_slice() else {
        return Err(wrong_input(
            "two inputs: the source (dense cloud or orientation) and the model frame state",
        ));
    };
    let request = request_of(&input.params).map_err(wrong_input)?;
    let state = with_task_frame(read_state(env.store(), frame)?, &input.params)?;
    if request.source == PointSource::TiePoints {
        return tie_point_plan(source, &state, request, env.store());
    }
    let cloud = source;
    let filter = filter_of(&input.params)?;
    // The header of the product and its payload roles; the cloud header chunk (C6's own
    // record of the fusion) is not an input of the export.
    let bytes = env.store().get(cloud, &READ_BUDGET)?;
    let content =
        ProductContent::decode(cloud, &bytes).map_err(|e| wrong_input(format!("the cloud {cloud}: {e}")))?;
    let refs = CloudRefs::from_content(&content).map_err(|e| wrong_input(e.to_string()))?;
    let refuse = |code: &str, detail: String| Ok(PlanOutcome::Refused { code: code.into(), detail });
    let frame_ref = state.frame_ref();
    if content.frame != Some(frame_ref) {
        return refuse(
            "frame_mismatch",
            format!(
                "the cloud is not in the frame of the bound model frame (orientation {}, component {})",
                state.orientation, state.component
            ),
        );
    }
    let partial = match content.solution_status {
        SolutionStatus::Complete => false,
        SolutionStatus::Partial => true,
        SolutionStatus::Failed => return refuse("failed_cloud", "the cloud has no valid solution".into()),
    };
    let total = refs.points;
    let kept = kept_points(env.store(), refs.histogram.as_ref(), &refs.blocks, total, filter)?;
    if kept == 0 {
        let range = match filter.max {
            Some(max) => format!("from {} to {max}", filter.min),
            None => format!("of {} or more", filter.min),
        };
        return refuse(
            "no_points",
            format!("no point has a support count {range} ({total} points in the cloud)"),
        );
    }
    let held_colour = content.usable.get(USABLE_COLOURED).is_none_or(|n| n != "0");
    let wanted = request.attributes;
    // The precision rule (formats §7.2): float positions only when the stated spacing allows.
    // A cloud with no header states no spacing and is written as double.
    let header =
        content.payloads.iter().any(|p| p.role == HEADER_ROLE).then(|| read_dense_cloud(env.store(), cloud));
    let header = header.transpose()?.map(|c| c.header);
    let transform = transform_of(&state, request.shift)?;
    let positions = header.map_or(PositionType::Double, |h| {
        PositionType::choose(request.encoding, Some(h.spacing), h.bounds, &transform)
    });
    let layout = PointLayout {
        encoding: request.encoding,
        positions,
        attributes: PointAttributes { colour: wanted.colour && held_colour, ..wanted },
    };
    Ok(PlanOutcome::Plan(Box::new(ExportPlan {
        source: PointSource::DenseCloud,
        cloud: *cloud,
        frame: frame_ref,
        threshold: Some(filter.min.get()),
        threshold_max: filter.max.map(ConfidenceThreshold::get),
        layout,
        shift: request.shift,
        points: kept,
        total,
        transform,
        blocks: refs.blocks,
        component: None,
        matches: None,
        partial,
    })))
}

/// The plan of a tie point export: the component of the model frame state in the bound
/// orientation, all of its tie points, no filter, no normal, no confidence; colour when the
/// orientation names its matches.
fn tie_point_plan(
    orientation: &ContentHash,
    state: &super::c04_model_frame::ModelFrameState,
    request: Request,
    store: &dyn ArtifactStore,
) -> Result<PlanOutcome, TaskFailure> {
    let refuse = |code: &str, detail: String| Ok(PlanOutcome::Refused { code: code.into(), detail });
    if *orientation != state.orientation {
        return refuse(
            "frame_mismatch",
            format!(
                "the orientation {orientation} is not the one of the bound model frame ({})",
                state.orientation
            ),
        );
    }
    let bytes = store.get(orientation, &READ_BUDGET)?;
    let content = ProductContent::decode(orientation, &bytes)
        .map_err(|e| wrong_input(format!("the orientation {orientation}: {e}")))?;
    let role = format!("{COMPONENT_ROLE}{}", state.component);
    let Some(payload) = content.payloads.iter().find(|p| p.role == role).map(|p| p.hash) else {
        return refuse(
            "frame_mismatch",
            format!("the orientation has no component {} of the bound model frame", state.component),
        );
    };
    let partial = match content.solution_status {
        SolutionStatus::Complete => false,
        SolutionStatus::Partial => true,
        SolutionStatus::Failed => {
            return refuse("failed_orientation", "the orientation has no valid solution".into());
        }
    };
    let points = read_component(store, &payload)?.points.len() as u64;
    if points == 0 {
        return refuse("no_points", format!("component {} has no tie point", state.component));
    }
    let matches = content.inputs.iter().find(|r| r.role == "c02").map(|r| r.hash);
    let wanted = request.attributes;
    let layout = PointLayout {
        encoding: request.encoding,
        positions: PositionType::Double,
        attributes: PointAttributes {
            normal: false,
            colour: wanted.colour && matches.is_some(),
            confidence: false,
        },
    };
    Ok(PlanOutcome::Plan(Box::new(ExportPlan {
        source: PointSource::TiePoints,
        cloud: *orientation,
        frame: state.frame_ref(),
        threshold: None,
        threshold_max: None,
        matches: matches.filter(|_| layout.attributes.colour),
        layout,
        shift: request.shift,
        points,
        total: points,
        transform: transform_of(state, request.shift)?,
        blocks: vec![],
        component: Some(payload),
        partial,
    })))
}

/// The colour of each tie point: the mean, rounded, of the colours of its support observations
/// (`colour_of(image index of the tracks, location)`), found through its track; a tie point whose
/// track the matches do not hold (one that the orientation made, plans/fv/sparse.md §5.5
/// "Verification again after a calibration change") through its own support locations. A tie
/// point with no such observation is a wrong input.
pub fn tie_point_colours(
    tracks: &Tracks,
    points: &[TiePoint],
    mut colour_of: impl FnMut(u32, u32) -> Result<[u8; 3], TaskFailure>,
) -> Result<Vec<[u8; 3]>, TaskFailure> {
    let index: BTreeMap<_, u32> =
        tracks.header.images.iter().enumerate().map(|(i, im)| (im.image, i as u32)).collect();
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        let Some(&(first, len)) = tracks.spans.get(p.track as usize) else {
            let (mut sum, mut n) = ([0u32; 3], 0u32);
            for (image, &location) in p.support.iter().zip(&p.locations) {
                let Some(&at) = index.get(image) else { continue };
                for (s, v) in sum.iter_mut().zip(colour_of(at, location)?) {
                    *s += u32::from(v);
                }
                n += 1;
            }
            if n == 0 {
                return Err(wrong_input(format!("track {} is not in the matches", p.track)));
            }
            out.push(sum.map(|s| ((s + n / 2) / n) as u8));
            continue;
        };
        let observations =
            tracks.observations.get(first as usize..(first as usize + len as usize)).ok_or_else(|| {
                wrong_input(format!("the span of track {} is outside the observations", p.track))
            })?;
        let (mut sum, mut n) = ([0u32; 3], 0u32);
        for image in &p.support {
            let Some(&at) = index.get(image) else { continue };
            let Some(o) = observations.iter().find(|o| o.image == at) else { continue };
            let c = colour_of(o.image, o.location)?;
            for (s, v) in sum.iter_mut().zip(c) {
                *s += u32::from(v);
            }
            n += 1;
        }
        if n == 0 {
            return Err(wrong_input(format!("tie point {} has no observation in its track", p.track)));
        }
        out.push(sum.map(|s| ((s + n / 2) / n) as u8));
    }
    Ok(out)
}

/// Where the bytes of the point file go while they are encoded: the file at the staging place
/// and the check of the file, side by side, so the file is never held whole (pxc-xbq1). The check
/// sees exactly the bytes that the writer hashes. After a failed check nothing more is written
/// and the file is never published.
struct PointSink<K> {
    file: StagedWriter,
    check: PointCheck<K>,
    failed: Option<String>,
}

impl<K: Fn(u8) -> bool + Send> PointSink<K> {
    fn push(&mut self, bytes: &[u8]) -> Result<(), TaskFailure> {
        if self.failed.is_some() {
            return Ok(());
        }
        let (file, check) = (&mut self.file, &mut self.check);
        let (written, checked) = rayon::join(|| file.write(bytes), || check.push(bytes));
        written?;
        if let Err(reason) = checked {
            self.failed = Some(reason);
        }
        Ok(())
    }
}

fn unrepresentable(e: parallaxcraft_formats::FormatError) -> TaskFailure {
    match e {
        parallaxcraft_formats::FormatError::Unrepresentable(m) => TaskFailure::Unrepresentable(m),
        other => wrong_input(other.to_string()),
    }
}

/// Writes a tie point file into `sink`: the points of the component in its order, by groups of
/// [`TIE_POINT_GROUP`].
fn encode_tie_points<K: Fn(u8) -> bool + Send>(
    plan: &ExportPlan,
    env: &dyn TaskEnv,
    sink: &mut PointSink<K>,
) -> Result<(), TaskFailure> {
    let payload = plan.component.ok_or_else(|| wrong_input("a tie point plan names no component"))?;
    let component = read_component(env.store(), &payload)?;
    let colours = match plan.matches.filter(|_| plan.layout.attributes.colour) {
        Some(matches) => {
            let m = read_matches(env.store(), &matches)?;
            let mut by_image: BTreeMap<u32, Vec<[u8; 3]>> = BTreeMap::new();
            let images = &m.tracks.header.images;
            Some(tie_point_colours(&m.tracks, &component.points, |image, location| {
                if let std::collections::btree_map::Entry::Vacant(slot) = by_image.entry(image) {
                    env.check_cancel()?;
                    let features = images
                        .get(image as usize)
                        .and_then(|i| i.features)
                        .ok_or_else(|| wrong_input(format!("image index {image} has no features")))?;
                    let set = read_features(env.store(), &features, true)?;
                    let mut colours = Vec::new();
                    for k in &set.keypoints {
                        if k.location as usize == colours.len() {
                            colours.push(k.colour);
                        }
                    }
                    slot.insert(colours);
                }
                by_image
                    .get(&image)
                    .and_then(|c| c.get(location as usize))
                    .copied()
                    .ok_or_else(|| wrong_input(format!("image index {image} has no location {location}")))
            })?)
        }
        None if plan.layout.attributes.colour => {
            return Err(wrong_input("the plan writes colour and names no matches"));
        }
        None => None,
    };
    if component.points.len() as u64 != plan.points {
        return Err(wrong_input(format!(
            "the plan counts {} points, the component holds {}",
            plan.points,
            component.points.len()
        )));
    }
    sink.push(&plan.layout.header(plan.points))?;
    let mut out = Vec::new();
    for (g, group) in component.points.chunks(TIE_POINT_GROUP).enumerate() {
        env.check_cancel()?;
        out.clear();
        for (j, p) in group.iter().enumerate() {
            let i = g * TIE_POINT_GROUP + j;
            let point = PlyPoint {
                position: p.x,
                normal: None,
                colour: colours.as_ref().map(|c| c[i]),
                confidence: None,
            };
            plan.layout.push_point(&mut out, &plan.transform, &point).map_err(unrepresentable)?;
        }
        sink.push(&out)?;
    }
    Ok(())
}

/// Writes the point file into `sink`: the blocks in cloud order, the points that the filter
/// keeps, with the attributes of the plan's layout. The blocks of a group are encoded in
/// parallel, each to its own bytes, while the group before is written and checked; the parts go
/// to the sink in their order: the same file at any thread count.
fn encode_points<K: Fn(u8) -> bool + Send>(
    plan: &ExportPlan,
    env: &dyn TaskEnv,
    sink: &mut PointSink<K>,
) -> Result<(), TaskFailure> {
    if plan.source == PointSource::TiePoints {
        return encode_tie_points(plan, env, sink);
    }
    let filter = plan.filter()?.ok_or_else(|| wrong_input("a dense cloud plan has no threshold"))?;
    let layout = plan.layout;
    let attributes = layout.attributes;
    let encode = |b: &ContentHash| -> Result<(Vec<u8>, u64), TaskFailure> {
        let block = read_block(env.store(), b)?;
        let mut out = Vec::with_capacity(block.len().saturating_mul(layout.record_bytes()));
        let mut written = 0u64;
        if attributes.colour && block.colour.len() != block.len() {
            return Err(wrong_input(format!("block {b} has no colour, the cloud states it has")));
        }
        for i in 0..block.len() {
            let Some(p) = block.point(i) else { continue };
            if !filter.keeps(p.support) {
                continue;
            }
            let point = PlyPoint {
                position: p.position,
                normal: attributes.normal.then_some(p.normal),
                colour: if attributes.colour { p.colour } else { None },
                confidence: attributes.confidence.then_some(p.support),
            };
            layout.push_point(&mut out, &plan.transform, &point).map_err(unrepresentable)?;
            written += 1;
        }
        Ok((out, written))
    };
    sink.push(&layout.header(plan.points))?;
    let mut written = 0u64;
    let mut drain = |parts: Vec<Result<(Vec<u8>, u64), TaskFailure>>| -> Result<(), TaskFailure> {
        for part in parts {
            let (bytes, points) = part?;
            sink.push(&bytes)?;
            written += points;
        }
        Ok(())
    };
    let mut pending = None;
    for group in plan.blocks.chunks(BLOCK_GROUP) {
        env.check_cancel()?;
        let (encoded, drained) = rayon::join(
            || group.par_iter().map(encode).collect::<Vec<_>>(),
            || pending.take().map_or(Ok(()), &mut drain),
        );
        drained?;
        pending = Some(encoded);
    }
    pending.map_or(Ok(()), &mut drain)?;
    if written != plan.points {
        return Err(wrong_input(format!(
            "the plan counts {} points, the blocks give {written}",
            plan.points
        )));
    }
    Ok(())
}

/// The peak memory of an export task of `points` points of `layout` in `blocks` blocks: two
/// groups of encoded blocks, the blocks that the threads decode, the base (dense cloud). The
/// whole file is never held.
fn dense_memory(layout: PointLayout, blocks: u64) -> u64 {
    let in_flight = blocks.min(2 * BLOCK_GROUP as u64);
    let block_points = BLOCK_POINTS as u64;
    let record = layout.planned_record_bytes() as u64;
    let decoding = blocks.min(u64::from(FILE_RESOURCES.cpu)) * block_points * BLOCK_BYTES_PER_POINT;
    MEMORY_BASE + in_flight * block_points * record + decoding
}

/// Checks the side file against the plan (the point file is checked while it is written,
/// [`PointSink`]).
fn check_side(plan: &ExportPlan, side: &[u8]) -> Result<(), String> {
    let side = PointSideFile::from_bytes(side).map_err(|e| e.to_string())?;
    if side != side_file(plan) {
        return Err("the side file is not the one of the plan".into());
    }
    Ok(())
}

#[derive(Debug)]
struct ExportTask;

impl TaskKind for ExportTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c11.export",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = match tracing::info_span!("plan").in_scope(|| plan_outcome(input, env))? {
            PlanOutcome::Plan(plan) => plan,
            PlanOutcome::Refused { code, detail } => {
                return put_outcome(env, &ExportOutcome::Refused { reason: format!("{code}: {detail}") });
            }
        };
        env.check_cancel()?;
        let filter = plan.filter()?;
        let staging = Staging::open(input, env)?;
        let mut sink = PointSink {
            file: staging.file(plan.file_name())?,
            check: PointCheck::new(plan.layout, plan.points, move |c| filter.is_none_or(|f| f.keeps(c))),
            failed: None,
        };
        tracing::info_span!("encode").in_scope(|| encode_points(&plan, env, &mut sink))?;
        env.check_cancel()?;
        let side = side_file(&plan).to_bytes().map_err(|e| wrong_input(e.to_string()))?;
        let PointSink { file, check, failed } = sink;
        let checked = match failed {
            Some(reason) => Err(reason),
            None => check.finish().and_then(|()| check_side(&plan, &side)),
        };
        let outcome = match checked {
            Ok(()) => {
                let points = file.finish()?;
                let side = staging.write(SIDE_NAME, &side)?;
                let files = vec![(plan.file_name().to_string(), points), (SIDE_NAME.to_string(), side)];
                ExportOutcome::Checked(Box::new(CheckedExport {
                    summary: ExportSummary { files, ..ExportSummary::default() },
                    ..CheckedExport::default()
                }))
            }
            Err(reason) => ExportOutcome::CheckFailed { reason },
        };
        put_outcome(env, &outcome)
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![FILE_RESOURCES]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }
}

static EXPORT: ExportTask = ExportTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c11", per_image: false, export: true };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
static KINDS: [&dyn TaskKind; 2] = [&EXPORT, &STUB_KIND];

/// The peak memory of the export task from the sizes in the header of its source (pxc-xbq1): a
/// dense cloud by its blocks and the record of the asked layout ([`dense_memory`]); tie points by
/// the counts of the orientation and of its matches, which the task holds whole.
fn plan_memory(
    store: &dyn ArtifactStore,
    source: ContentHash,
    params: &BTreeMap<String, String>,
) -> Result<u64, StageError> {
    let request = request_of(params).map_err(StageError::Invalid)?;
    let source = product_header(store, &source)?;
    let layout = PointLayout {
        encoding: request.encoding,
        positions: PositionType::Double,
        attributes: request.attributes,
    };
    if request.source == PointSource::DenseCloud {
        let refs = CloudRefs::from_content(&source).map_err(|e| StageError::Invalid(e.to_string()))?;
        return Ok(dense_memory(layout, refs.blocks.len() as u64));
    }
    let observations = match source.inputs.iter().find(|r| r.role == "c02") {
        Some(matches) => usable(&product_header(store, &matches.hash)?, "observations"),
        None => 0,
    };
    let tie_points = usable(&source, "tie_points");
    let group = tie_points.min(TIE_POINT_GROUP as u64) * layout.planned_record_bytes() as u64;
    Ok(MEMORY_BASE + tie_points * TIE_POINT_BYTES + observations * OBSERVATION_BYTES + group)
}

/// Whether the source that the step reads (the dense cloud or the orientation) was made by a stub.
fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    let read = point_source_read(inputs.settings);
    let cloud = inputs
        .reads
        .get(read)
        .ok_or_else(|| StageError::Invalid(format!("the source of the points ({read}) is not bound")))?;
    let bytes = inputs.store.get(cloud, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(cloud, &bytes)
        .map_err(|e| StageError::Invalid(format!("the cloud product {cloud}: {e}")))?;
    Ok(content.product.starts_with("stub."))
}

/// The C11 package.
#[derive(Debug)]
pub struct PointExportPackage;

pub static STAGE: PointExportPackage = PointExportPackage;

impl StagePackage for PointExportPackage {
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
        let read = point_source_read(inputs.settings);
        let mut params = BTreeMap::new();
        // The saved threshold filters the dense cloud only: tie points have no native
        // confidence, so it is no input of their export.
        if read == "c06" {
            let threshold = inputs.settings.get(CONFIDENCE_THRESHOLD_KEY).ok_or_else(|| {
                StageError::Invalid("the saved confidence threshold is not an input".into())
            })?;
            params.insert(CONFIDENCE_THRESHOLD_KEY.to_string(), threshold.clone());
            // The saved maximum is an input only when one is saved: no maximum keeps the key.
            if let Some(max) = inputs.settings.get(CONFIDENCE_MAX_KEY) {
                params.insert(CONFIDENCE_MAX_KEY.to_string(), max.clone());
            }
        }
        // The step's own parameters, as given: each value is part of the task inputs.
        for spec in INFO.params {
            if let Some(value) = inputs.settings.get(spec.key) {
                params.insert(spec.key.to_string(), value.clone());
            }
        }
        let memory = plan_memory(inputs.store, bound(read)?, &params)?;
        params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        put_hand_param(inputs, &mut params)?;
        let task = export_task(&EXPORT, vec![bound(read)?, bound("c04")?], params);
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
    use parallaxcraft_artifact::matches::{Observation, TrackImage, TracksHeader};
    use parallaxcraft_types::ImageId;

    use super::*;

    fn tie_point(track: u32, support: &[u64]) -> TiePoint {
        TiePoint {
            track,
            x: [0.0; 3],
            support: support.iter().map(|&i| ImageId(i)).collect(),
            solved: vec![],
            max_error_px: 0.0,
            max_error_normalised: 0.0,
            angle_deg: 0.0,
            mean_scale: 0.0,
            uncertainty_ratio: None,
            uncertainty_capped: false,
            locations: vec![],
            others: vec![],
            added: vec![],
        }
    }

    /// The colour of a tie point is the rounded mean over its support observations only (an
    /// observation of its track outside the support set does not count), found by track span,
    /// image index and location; a tie point with no support observation is refused.
    #[test]
    fn tie_point_colour_is_the_mean_of_its_support_observations() {
        let image = |id: u64| TrackImage {
            image: ImageId(id),
            width: 1,
            height: 1,
            features: None,
            absent: None,
            locations: 2,
            keypoints: 2,
            tracks: 1,
            low_coverage: false,
        };
        let obs = |track: u32, image: u32, location: u32| Observation {
            track,
            image,
            location,
            x: 0.0,
            y: 0.0,
            sigma: 1.0,
        };
        let tracks = Tracks {
            header: TracksHeader {
                method: "test".into(),
                images: vec![image(10), image(20), image(30)],
                pairs: vec![],
                weak_cuts: vec![],
                joined: 0,
                rejected: 0,
                masked: 0,
                starts: vec![],
                tie_masks: vec![],
            },
            observations: vec![obs(0, 0, 0), obs(0, 1, 1), obs(1, 0, 1), obs(1, 1, 0), obs(1, 2, 1)],
            spans: vec![(0, 2), (2, 3)],
            stationary: vec![],
        };
        // (image index, location) → colour.
        let colour = |image: u32, location: u32| -> Result<[u8; 3], TaskFailure> {
            Ok(match (image, location) {
                (0, 1) => [10, 0, 255],
                (1, 0) => [11, 1, 254],
                (2, 1) => [200, 200, 200],
                (i, l) => [i as u8, l as u8, 7],
            })
        };
        let points = [tie_point(1, &[10, 20]), tie_point(0, &[20])];
        let got = tie_point_colours(&tracks, &points, colour).unwrap();
        assert_eq!(got, [[11, 1, 255], [1, 1, 7]]);
        assert!(tie_point_colours(&tracks, &[tie_point(0, &[30])], colour).is_err());
        assert!(tie_point_colours(&tracks, &[tie_point(5, &[10])], colour).is_err());
        // A track that the orientation made (not in the matches): through its own locations.
        let made = TiePoint { locations: vec![1, 1], ..tie_point(5, &[10, 30]) };
        assert_eq!(tie_point_colours(&tracks, &[made], colour).unwrap(), [[105, 100, 228]]);
    }
}
