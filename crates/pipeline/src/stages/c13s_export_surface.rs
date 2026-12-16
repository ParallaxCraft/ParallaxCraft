//! The surface export of MVP-C13 (plans/fv/formats.md §7.2 row "Surface with vertex colours, no
//! texture", rules "Large meshes", "Staged export", "Export stage contract", "Byte-reproducible
//! (D24)", §7.5 rows "PLY", "glTF 2.0 and GLB", "OBJ with MTL", §3.8 "Export transform"): the
//! surface of C8 (full) or C9 (decimated, or the unchanged surface that C9 gave back) leaves the
//! project as a PLY, an OBJ, a glTF, or a GLB (the glTF scene in one file) with vertex colours
//! (none when the surface was made without them), with a side file. It is the second export step
//! kind of the package C13, `export_surface`, with the package id `c13s`. Its settings (pxc-z0f,
//! [`crate::info::C13S`]): one switch per vertex attribute (normals, colours, the support count as
//! confidence) and the digits of a text position; the defaults write what the surface holds,
//! with full digits.
//!
//! The method (the writers, the precision rule, the face check) is in `parallaxcraft-formats`
//! (layer 2); this module has the task contracts and the checks. The stage never writes to a
//! user path: it gives the engine the staged set and the engine publishes it as a new folder
//! (jobs §4.6 "Export publication").
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c13s.export` | one task: the whole mesh is held, and the files share the precision decision | required; declared outcome `unrepresentable` | the surface header, the model frame state; the step parameters | [`ExportOutcome`]: it plans the export ([`PlanOutcome`]: the complete file set, the position type, the glTF origin and scale, the size parts; or a typed refusal), and streams each file to the staging place of the step while the export check reads the same bytes; its [`ExportSummary`] has the counts, warnings, losses and facts (frame, shift, precision, origin, parts) |
//!
//! No kind accepts reduced input. A surface whose part, held as a mesh, does not fit the node
//! beside the export (or, in glTF, one 4 GiB buffer) is written in size parts of bounded size
//! (pxc-3e1l, M5-05, formats §7.2 "Large meshes"): a file per part for PLY and OBJ, a node and a
//! buffer per part for glTF, a node per part in one GLB, with the index `surface.parts.json`. The
//! bound is a task parameter from the node's memory ([`PARAM_PART_BOUND`]), not a setting; the
//! task holds the mesh, the records in flight and the written positions of one part, never a
//! whole file. A GLB over its 32-bit length is refused in the plan. The four ends stay apart as
//! in C13: a refusal in the plan, an attempt failure, a failed check (a collapsed face, a flipped
//! normal, a missing file: `no_valid_solution`), and `unrepresentable`.
//!
//! # The method and the choices where the plan is silent
//!
//! In the crate document of `parallaxcraft-formats` (module `surface`, format profile
//! [`parallaxcraft_formats::PROFILE_VERSION`]). Positions are written in the export frame (the bound model frame,
//! `s = 1`); PLY and OBJ keep the axes, glTF changes them to `(x, z, −y)`. A glTF has an assumed
//! scale, for viewing only (a step parameter with no default): it is recorded as assumed, never
//! changes the frame status, and is missing → refused before the run. The side file names the
//! carried support count of a decimated surface with its source, the effective threshold, and
//! the "not observed" vertices of the formats that have no property for them.
//!
//! # While C8 and C9 are stubs
//!
//! A step that reads a product made by a stub (its kind starts with `stub.`) runs the stub kind
//! of C13, as before.

use std::collections::BTreeMap;

use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_artifact::surface::{
    COLOURS_CHUNK, FACES_CHUNK, OBSERVED_CHUNK, POSITIONS_CHUNK, SURFACE_SCHEMA, SurfaceHeader,
    VERTEX_SUPPORT_CHUNK, faces_of, observed_of, positions_of,
};
use parallaxcraft_formats::surface::{
    CarriedFrom, GltfScale, PART_FACE_BYTES, PART_VERTEX_BYTES, PlyEncoding, PositionType, SurfaceAttributes,
    SurfaceFormat, SurfaceMesh, SurfaceMeta, SurfacePlan, SurfaceRequest, SurfaceWriter, VertexColours,
    plan_surface, surface_result,
};
use parallaxcraft_formats::{ExportError, ExportTransform};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, Resources, SolutionStatus};

use super::c04_model_frame::{put_hand_param, read_state, with_task_frame};
use super::export_set::{
    self, CheckedExport, EXPORT_RESOURCES, ExportOutcome, PARAM_MEMORY, Staging, declared_memory,
    export_failure, export_task, model_frame_transform, product_header, put_outcome, usable, wrong_input,
};
use super::stub::{StubKind, StubStage};
use super::{c08_mesh, c09_decimate};
use crate::info::C13S as INFO;
use crate::stage::{Assembled, ExportSummary, Planned, StageError, StageInfo, StageInputs, StagePackage};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The version of the task contracts of this package (raised with the method or the checks).
pub const KIND_VERSION: u32 = 7;
/// The name of the files of the export folder, without the extension.
pub const BASE_NAME: &str = "surface";
/// The task parameter that bounds a size part, in bytes of a part held as a mesh
/// ([`SurfaceRequest::part_bound`]): set by the plan step from the node's memory when the whole
/// surface does not fit there beside what the task holds. Not a setting: absent, one part.
pub const PARAM_PART_BOUND: &str = "part_bound";

/// The plan of the export: everything the encoding and the check need, from the pinned inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportPlan {
    pub transform: ExportTransform,
    pub request: SurfaceRequest,
    pub files: SurfacePlan,
    pub meta: SurfaceMeta,
    /// The limits of a `partial` surface; empty for a complete one.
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

/// The request of the step from its parameters in canonical text. The rules between the
/// parameters are the ones of [`crate::info::C13S`], checked before any job; they are checked
/// again here, because a task never trusts its caller.
fn request_of(params: &BTreeMap<String, String>) -> Result<SurfaceRequest, String> {
    let spec = |k: &str| INFO.param(k).map(|p| p.default).unwrap_or_default();
    let encoding = match param(params, "ply_encoding").unwrap_or_else(|| spec("ply_encoding")) {
        "binary" => PlyEncoding::BinaryLittleEndian,
        "ascii" => PlyEncoding::Ascii,
        other => return Err(format!("{other:?} is not a PLY encoding")),
    };
    let format = match param(params, "format").unwrap_or_else(|| spec("format")) {
        "ply" => SurfaceFormat::Ply(encoding),
        "obj" => SurfaceFormat::Obj,
        "gltf" => SurfaceFormat::Gltf,
        "glb" => SurfaceFormat::Glb,
        other => return Err(format!("{other:?} is not a surface format")),
    };
    let gltf_scale = match param(params, "gltf_scale") {
        None => None,
        Some(text) => {
            let v: f64 = text.parse().map_err(|_| format!("{text:?} is not a scale"))?;
            Some(if v == 1.0 { GltfScale::One } else { GltfScale::Value(v) })
        }
    };
    let switch = |k: &str| match param(params, k).unwrap_or_else(|| spec(k)) {
        "on" => Ok(true),
        "off" => Ok(false),
        other => Err(format!("{k}: {other:?} is not on or off")),
    };
    let attributes = SurfaceAttributes {
        normals: switch("normals")?,
        colours: switch("colours")?,
        confidence: switch("confidence")?,
    };
    let text_digits = match param(params, "precision").unwrap_or_else(|| spec("precision")) {
        "auto" => None,
        d => Some(d.parse::<u8>().map_err(|_| format!("{d:?} is not a number of digits"))?),
    };
    // The canonical text of a `Vector3`: three finite numbers, checked by the schema.
    let shift_text = param(params, "shift").unwrap_or_else(|| spec("shift"));
    let mut shift = [0.0; 3];
    let words: Vec<&str> = shift_text.split(',').collect();
    if words.len() != 3 {
        return Err(format!("{shift_text:?} is not a shift x,y,z"));
    }
    for (slot, word) in shift.iter_mut().zip(words) {
        *slot = word.parse().map_err(|_| format!("{shift_text:?} is not a shift x,y,z"))?;
    }
    let part_bound = match param(params, PARAM_PART_BOUND) {
        None => None,
        Some(text) => {
            Some(text.parse::<u64>().map_err(|_| format!("{text:?} is not a part bound in bytes"))?)
        }
    };
    Ok(SurfaceRequest {
        format,
        base_name: BASE_NAME.into(),
        gltf_scale,
        attributes,
        text_digits,
        shift,
        part_bound,
    })
}

/// The surface that a bound product holds, for the writers, with its content.
struct Loaded {
    content: ProductContent,
    mesh: SurfaceMesh,
    threshold: u8,
}

/// Reads the surface of a stored surface container for the writers, one layer at a time
/// (pxc-3e1l): the faces, then the positions, the support counts and the colours with their marks;
/// never the ids, the face support or the whole container, so the read holds the surface and the
/// bytes of one layer. A surface made without colours (C8 `colours = "off"`) is written without
/// them, and the side file says so.
fn read_layers(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<(SurfaceHeader, SurfaceMesh), TaskFailure> {
    let head = store.head(name, &READ_BUDGET)?;
    SURFACE_SCHEMA.check_head(&head).map_err(|e| wrong_input(format!("the surface {name}: {e}")))?;
    let header = c08_mesh::surface_header(store, name)?;
    let chunk = |id: u32| store.chunk(name, &head, id, &READ_BUDGET);
    let n = header.vertices as usize;
    let faces = faces_of(&chunk(FACES_CHUNK)?);
    let positions = positions_of(&chunk(POSITIONS_CHUNK)?);
    let support = chunk(VERTEX_SUPPORT_CHUNK)?;
    let colours = match (head.entry(COLOURS_CHUNK), head.entry(OBSERVED_CHUNK)) {
        (Some(_), Some(_)) => {
            let colors = chunk(COLOURS_CHUNK)?.as_chunks::<3>().0.to_vec();
            let observed = observed_of(&chunk(OBSERVED_CHUNK)?, n).map_err(|e| wrong_input(e.to_string()))?;
            Some(VertexColours { colors, not_observed: observed.into_iter().map(|o| !o).collect() })
        }
        (None, None) => None,
        _ => return Err(wrong_input("the surface has colours without marks, or marks without colours")),
    };
    if positions.len() != n
        || support.len() != n
        || faces.len() as u64 != header.faces
        || colours.as_ref().is_some_and(|c| c.colors.len() != n)
    {
        return Err(wrong_input(format!("the layers of the surface {name} do not match its header")));
    }
    let carried = header
        .decimation
        .as_ref()
        .map(|d| CarriedFrom { product: d.source_product.to_hex(), resolution: header.resolution });
    let mesh = SurfaceMesh {
        positions,
        colours,
        normals: None,
        faces,
        support: Some(support),
        support_carried_from: carried,
        resolution: Some(header.resolution),
    };
    Ok((header, mesh))
}

/// Reads the surface of a C8 surface product or of a C9 result (the decimated surface, or the
/// unchanged full surface that the step gave back): both name it by the role `surface`.
fn load(store: &dyn ArtifactStore, header: &ContentHash) -> Result<Loaded, TaskFailure> {
    let content = c08_mesh::product(store, header)?;
    if !matches!(content.product.as_str(), c08_mesh::PRODUCT | c09_decimate::PRODUCT) {
        return Err(wrong_input(format!("{header} is a {}, not a surface", content.product)));
    }
    let (surface, mesh) = read_layers(store, &c08_mesh::role(&content, c08_mesh::ROLE_SURFACE)?)?;
    Ok(Loaded { mesh, content, threshold: surface.threshold })
}

/// The plan of the export of the surface `surface`, read as `loaded`, in the model frame `frame`.
fn plan_outcome(
    params: &BTreeMap<String, String>,
    surface: &ContentHash,
    loaded: &Loaded,
    frame: &ContentHash,
    store: &dyn ArtifactStore,
) -> Result<PlanOutcome, TaskFailure> {
    let refuse = |code: &str, detail: String| Ok(PlanOutcome::Refused { code: code.into(), detail });
    let request = match request_of(params) {
        Ok(r) => r,
        Err(detail) => return refuse("bad_parameter", detail),
    };
    let state = with_task_frame(read_state(store, frame)?, params)?;
    let frame_ref = state.frame_ref();
    if loaded.content.frame != Some(frame_ref) {
        return refuse(
            "frame_mismatch",
            format!(
                "the surface is not in the frame of the bound model frame (orientation {}, component {})",
                state.orientation, state.component
            ),
        );
    }
    let limits = match loaded.content.solution_status {
        SolutionStatus::Complete => vec![],
        SolutionStatus::Partial => loaded.content.limits.iter().map(|l| l.code.clone()).collect(),
        SolutionStatus::Failed => return refuse("failed_input", "the surface has no valid solution".into()),
    };
    let transform = model_frame_transform(&state)?;
    let files = match plan_surface(&loaded.mesh, &request, &transform) {
        Ok(p) => p,
        Err(ExportError::Refused(detail)) => return refuse("refused", detail),
        Err(e) => return Err(export_failure(e)),
    };
    Ok(PlanOutcome::Plan(Box::new(ExportPlan {
        transform,
        request,
        files,
        meta: SurfaceMeta {
            surface: surface.to_hex(),
            component: state.component.to_string(),
            effective_threshold: Some(u32::from(loaded.threshold)),
        },
        limits,
    })))
}

/// The memory of the export task beside its surface: the code, the plan, the side file, the
/// records in flight (two groups a thread) and the write buffers of the staged files.
const MEMORY_BASE: u64 = 256 << 20;
/// The bytes of a vertex and a face while the surface is read a layer at a time
/// ([`read_layers`]): first the faces as read and decoded ([`READ_FACE_BYTES`] a face), then the
/// positions as read and decoded beside the faces ([`READ_VERTEX_BYTES`] a vertex with the
/// smaller layers, and [`HELD_FACE_BYTES`] a face).
const READ_VERTEX_BYTES: u64 = 52;
const READ_FACE_BYTES: u64 = 24;
/// The bytes of a vertex and a face of the surface that the task holds while it writes: the
/// position, the colour and its mark, the support count; the face.
const HELD_VERTEX_BYTES: u64 = 32;
const HELD_FACE_BYTES: u64 = 12;
/// The bytes of the order of the parts' faces and of the split while it is planned, a vertex
/// and a face; the face bits of the check are an eighth of a byte a face.
const SPLIT_VERTEX_BYTES: u64 = 8;
const SPLIT_FACE_BYTES: u64 = 8;
/// The bytes of a computed normal (the surface holds none).
const NORMAL_BYTES: u64 = 24;
/// The smallest part bound: a node with less room than this holds parts of this size, and the
/// declaration says what the task needs.
const MIN_PART_BOUND: u64 = 64 << 20;

/// The memory of the export task and the bound of its parts, from the counts of the surface, the
/// computed normals, and the memory of the node (pxc-3e1l): the task reads the surface, then holds
/// it with the records in flight and the written positions of one part. The whole surface is one
/// part when it fits the room of the node beside what the task holds; else a part takes that
/// room, at least [`MIN_PART_BOUND`].
fn task_memory(vertices: u64, faces: u64, normals: bool, node_memory: u64) -> (u64, Option<u64>) {
    let read = faces.saturating_mul(READ_FACE_BYTES).max(
        vertices.saturating_mul(READ_VERTEX_BYTES).saturating_add(faces.saturating_mul(HELD_FACE_BYTES)),
    );
    let held = [
        vertices.saturating_mul(HELD_VERTEX_BYTES + SPLIT_VERTEX_BYTES),
        faces.saturating_mul(HELD_FACE_BYTES + SPLIT_FACE_BYTES),
        faces / 8,
        if normals { vertices.saturating_mul(NORMAL_BYTES) } else { 0 },
    ]
    .into_iter()
    .fold(0u64, u64::saturating_add);
    let whole =
        vertices.saturating_mul(PART_VERTEX_BYTES).saturating_add(faces.saturating_mul(PART_FACE_BYTES));
    let room = (node_memory - node_memory / 8).saturating_sub(MEMORY_BASE).saturating_sub(held);
    let bound = room.max(MIN_PART_BOUND);
    let (part, bound) = if whole <= bound { (whole, None) } else { (bound, Some(bound)) };
    (MEMORY_BASE + read.max(held.saturating_add(part)), bound)
}

#[derive(Debug)]
struct ExportTask;

impl TaskKind for ExportTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c13s.export",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { memory: MEMORY_BASE, ..EXPORT_RESOURCES }]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [surface, frame] = input.inputs.as_slice() else {
            return Err(wrong_input("two inputs: the surface and the model frame state"));
        };
        let loaded = tracing::info_span!("read_inputs").in_scope(|| load(env.store(), surface))?;
        let plan = match plan_outcome(&input.params, surface, &loaded, frame, env.store())? {
            PlanOutcome::Plan(plan) => plan,
            PlanOutcome::Refused { code, detail } => {
                return put_outcome(env, &ExportOutcome::Refused { reason: format!("{code}: {detail}") });
            }
        };
        env.check_cancel()?;
        let outcome =
            match tracing::info_span!("encode").in_scope(|| stream_files(&plan, &loaded.mesh, input, env))? {
                Ok((faces_written, files)) => ExportOutcome::Checked(Box::new(CheckedExport {
                    summary: summary_of(&plan, &loaded.mesh, faces_written, files),
                    limits: plan.limits,
                    ..CheckedExport::default()
                })),
                Err(reason) => ExportOutcome::CheckFailed { reason },
            };
        put_outcome(env, &outcome)
    }

    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &["unrepresentable"]
    }
}

/// Streams the planned files to the staging place of the step, in the order of the plan, while
/// the export check reads the same bytes (pxc-3e1l): the files are never held whole. Gives the
/// written faces and the files, or the reason of a failed check (the files written so far are
/// named by no outcome, so they are never published).
#[allow(clippy::type_complexity)]
fn stream_files(
    plan: &ExportPlan,
    mesh: &SurfaceMesh,
    input: &TaskInput,
    env: &dyn TaskEnv,
) -> Result<Result<(u64, Vec<(String, ContentHash)>), String>, TaskFailure> {
    let checked = |e: ExportError| match e {
        ExportError::CheckFailed(reason) => Ok(Err(reason)),
        e => Err(export_failure(e)),
    };
    let writer = match SurfaceWriter::new(mesh, &plan.files, &plan.request, &plan.transform, &plan.meta) {
        Ok(w) => w,
        Err(e) => return checked(e),
    };
    let mut check = writer.check();
    let staging = Staging::open(input, env)?;
    let mut files = Vec::with_capacity(plan.files.files.len());
    for (i, (name, _)) in plan.files.files.iter().enumerate() {
        env.check_cancel()?;
        let mut file = staging.file(name)?;
        if let Err(e) = check.begin(name) {
            return checked(e);
        }
        // A storage failure or a cancel stops the writer; the check's own end is a failed check.
        let mut stop = None;
        let written = writer.write(i, &mut |bytes: &[u8]| {
            let (put, read) =
                rayon::join(|| file.write(bytes).and_then(|()| env.check_cancel()), || check.push(bytes));
            match put {
                Err(f) => {
                    stop = Some(f);
                    Err(ExportError::Storage("the staged file was not written".into()))
                }
                Ok(()) => read,
            }
        });
        if let Some(f) = stop {
            return Err(f);
        }
        if let Err(e) = written.and_then(|()| check.end()) {
            return checked(e);
        }
        files.push((name.clone(), file.finish()?));
    }
    match check.finish() {
        Ok(faces) => Ok(Ok((faces, files))),
        Err(e) => checked(e),
    }
}

/// The summary of a checked surface set, which the result object shows (plans/fv/formats.md §7.2:
/// the selected and written faces with the colour coverage, the precision and the origin rule
/// used, every loss, the frame and the shift).
fn summary_of(
    plan: &ExportPlan,
    mesh: &SurfaceMesh,
    faces_written: u64,
    files: Vec<(String, ContentHash)>,
) -> ExportSummary {
    let r = surface_result(mesh, &plan.files, faces_written);
    let mut counts = BTreeMap::from([
        ("vertices".to_string(), r.vertices),
        ("faces_selected".to_string(), r.faces_selected),
        ("faces_written".to_string(), r.faces_written),
        ("not_observed_vertices".to_string(), r.not_observed_vertices),
    ]);
    // A split export says so; one part keeps the summary of an unsplit export.
    if r.size_parts > 1 {
        counts.insert("parts".to_string(), r.size_parts);
    }
    let mut warnings = r.warnings;
    warnings.extend(r.losses.iter().map(|l| format!("not held by the format: {l}")));
    let triple = |v: [f64; 3]| format!("{},{},{}", v[0], v[1], v[2]);
    let mut facts = BTreeMap::from([
        ("component".to_string(), plan.meta.component.clone()),
        ("frame".to_string(), "model (scale not known, model units)".to_string()),
        ("shift".to_string(), triple(plan.files.shift)),
        (
            "precision".to_string(),
            match r.precision {
                PositionType::F32 => "float".to_string(),
                PositionType::F64 => "double".to_string(),
            },
        ),
        (
            "origin".to_string(),
            plan.files.origin.map_or("none: positions in the file frame".to_string(), |o| {
                format!("{} (the common origin, in the side file)", triple(o))
            }),
        ),
    ]);
    if let Some(rule) = r.origin_rule {
        facts.insert("origin_rule".into(), rule);
    }
    if let Some(rule) = r.parts_rule {
        facts.insert("parts_rule".into(), rule);
    }
    if let Some(digits) = plan.files.text_digits {
        facts.insert("text_digits".into(), digits.to_string());
    }
    if let Some(scale) = plan.files.gltf_scale {
        facts.insert("gltf_scale".into(), format!("{scale} (assumed, for viewing only)"));
    }
    if !plan.limits.is_empty() {
        facts.insert("input_limits".into(), plan.limits.join(", "));
    }
    ExportSummary { files, counts, warnings, facts }
}

static EXPORT: ExportTask = ExportTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c13s", per_image: false, export: true };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
static KINDS: [&dyn TaskKind; 2] = [&EXPORT, &STUB_KIND];

/// The surface product that the step binds: the full surface (c08) or the result of C9.
fn bound_surface(inputs: &StageInputs<'_>) -> Result<ContentHash, StageError> {
    let mut given = INFO.one_of.iter().filter_map(|r| inputs.reads.get(*r));
    match (given.next(), given.next()) {
        (Some(h), None) => Ok(*h),
        _ => Err(StageError::Invalid(
            "bind exactly one surface: the mesh (c08) or the decimated surface (c09)".into(),
        )),
    }
}

/// Whether the surface that the step reads was made by a stub.
fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    let header = bound_surface(inputs)?;
    let bytes =
        inputs.store.get(&header, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(&header, &bytes)
        .map_err(|e| StageError::Invalid(format!("the surface product {header}: {e}")))?;
    Ok(content.product.starts_with("stub."))
}

/// The C13S package.
#[derive(Debug)]
pub struct SurfaceExportPackage;

pub static STAGE: SurfaceExportPackage = SurfaceExportPackage;

impl StagePackage for SurfaceExportPackage {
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
        let surface = bound_surface(inputs)?;
        let frame =
            inputs.reads.get("c04").copied().ok_or_else(|| StageError::Invalid("c04 is not bound".into()))?;
        let mut params = inputs.settings.clone();
        let header = product_header(inputs.store, &surface)?;
        let (vertices, faces) =
            (usable(&header, c08_mesh::USABLE_VERTICES), usable(&header, c08_mesh::USABLE_FACES));
        // Computed normals are held beside the surface (a stored surface has none).
        let normals = request_of(&params).is_ok_and(|r| r.attributes.normals);
        let (memory, bound) = task_memory(vertices, faces, normals, inputs.budget.memory);
        params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        if let Some(bound) = bound {
            params.insert(PARAM_PART_BOUND.to_string(), bound.to_string());
        }
        put_hand_param(inputs, &mut params)?;
        let task = export_task(&EXPORT, vec![surface, frame], params);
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

    /// A part bound is set only when the whole surface does not fit the node beside what the task
    /// holds; then the task's declaration fits the node (less its eighth) wherever the surface
    /// itself fits it, so admission never pauses an export that parts make possible, and a larger
    /// node gives larger parts.
    #[test]
    fn the_part_bound_follows_the_node_and_the_declaration_fits_it() {
        let (v, f) = (4_000_000, 8_000_000);
        assert_eq!(task_memory(v, f, false, 64 << 30).1, None, "a large node: one part");
        assert_eq!(task_memory(1000, 2000, false, 1 << 20).1, None, "a small surface: one part");
        let mut last = 0;
        for node in [760_000_000u64, 820_000_000, 880_000_000] {
            let (declared, bound) = task_memory(v, f, false, node);
            let bound = bound.unwrap_or_else(|| panic!("a node of {node} bytes needs parts"));
            assert!(declared <= node - node / 8, "{declared} on a node of {node}");
            assert!(bound > last, "a larger node gives larger parts");
            last = bound;
        }
        // Computed normals are held beside the surface: they leave less room for a part.
        assert!(task_memory(v, f, true, 880_000_000).1 < task_memory(v, f, false, 880_000_000).1);
    }

    /// The parameters a parameter needs beside it (the rules of `check_surface_params`).
    fn companions(key: &str) -> &'static [(&'static str, &'static str)] {
        match key {
            "gltf_scale" => &[("format", "gltf")],
            "precision" => &[("format", "obj")],
            _ => &[],
        }
    }

    /// Each value of each step parameter is accepted by the schema, reaches the request of the
    /// writers, and changes the parameters of the export task (which carries the step's checked
    /// parameters, so its cache key); the defaults give the request of a step that sets nothing:
    /// what the surface holds, full digits.
    #[test]
    fn every_setting_value_reaches_the_writer_request_and_the_task_key() {
        let on = |b: bool| if b { "on" } else { "off" };
        let default = request_of(&INFO.checked_params(BTreeMap::new()).unwrap()).unwrap();
        assert_eq!(default.attributes, SurfaceAttributes::default());
        assert_eq!((default.text_digits, default.shift), (None, [0.0; 3]));
        let mut keys = BTreeSet::new();
        for spec in INFO.params {
            let values: Vec<String> = match spec.kind {
                ParamKind::Choice(words) => words.iter().map(|w| w.to_string()).collect(),
                ParamKind::IntegerOrAuto { min, max } => {
                    vec!["auto".into(), min.to_string(), max.to_string()]
                }
                ParamKind::Decimal => vec!["1".into(), "2.5".into()],
                ParamKind::Vector3 => vec!["0,0,0".into(), "1000,-2000,5.5".into()],
                _ => Vec::new(),
            };
            assert!(!values.is_empty(), "{}: no values", spec.key);
            for value in values {
                let mut given = BTreeMap::from([(spec.key.to_string(), value.clone())]);
                for (k, v) in companions(spec.key) {
                    given.insert(k.to_string(), v.to_string());
                }
                if spec.key == "format" && matches!(value.as_str(), "gltf" | "glb") {
                    given.insert("gltf_scale".into(), "3".into());
                }
                if spec.key == "ply_encoding" {
                    given.insert("format".into(), "ply".into());
                }
                let params = INFO.checked_params(given).unwrap();
                let r = request_of(&params).unwrap();
                let reached = match spec.key {
                    "format" => match (value.as_str(), r.format) {
                        ("ply", SurfaceFormat::Ply(_)) => true,
                        (v, f) => format!("{f:?}").to_lowercase() == v,
                    },
                    "ply_encoding" => {
                        r.format
                            == SurfaceFormat::Ply(if value == "ascii" {
                                PlyEncoding::Ascii
                            } else {
                                PlyEncoding::BinaryLittleEndian
                            })
                    }
                    "gltf_scale" => match r.gltf_scale {
                        Some(GltfScale::One) => value == "1",
                        Some(GltfScale::Value(v)) => v.to_string() == value,
                        None => false,
                    },
                    "normals" => on(r.attributes.normals) == value,
                    "colours" => on(r.attributes.colours) == value,
                    "confidence" => on(r.attributes.confidence) == value,
                    "shift" => r.shift.map(|v| v.to_string()).join(",") == value,
                    "precision" => r.text_digits.map_or("auto".to_string(), |d| d.to_string()) == value,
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
        // The precision belongs to the text formats, the glTF scale to glTF and GLB, which need it.
        for given in [
            vec![("precision", "3")],
            vec![("format", "ply"), ("ply_encoding", "binary"), ("precision", "3")],
            vec![("format", "glb")],
            vec![("format", "obj"), ("gltf_scale", "1")],
        ] {
            let given: BTreeMap<String, String> =
                given.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            assert!(INFO.checked_params(given.clone()).is_err(), "{given:?}");
        }
        let ascii = BTreeMap::from([
            ("format".to_string(), "ply".to_string()),
            ("ply_encoding".to_string(), "ascii".to_string()),
            ("precision".to_string(), "3".to_string()),
        ]);
        assert!(INFO.checked_params(ascii).is_ok());
    }
}
