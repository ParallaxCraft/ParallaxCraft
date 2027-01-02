//! C9 decimation (MVP-C9; plans/fv/dense.md §5.12 row "Decimate", "Parallel and ordered
//! passes", "Decimation to a face budget", "Several products of one kind"; §5.13 "Surface
//! visibility for colour products", "Vertex colours"; plans/fv/jobs.md §4.4 rows "Surface
//! decimate", "Vertex colours"). The method is in `parallaxcraft-meshproc`: quadric edge
//! collapses with the intersection check, in the order of the step's setting `method` (§5.12
//! "The method of decimation"): `tiled` (the default) reduces tiles of the surface on the task's
//! threads, each to a share of the budget, and then takes the rest to the budget in quota rounds
//! of tiles (the ordered scans of the whole surface only to prove that no collapse is left); `ordered` is one ordered CPU pass; `parallel` collapses independent
//! edges in rounds on the task's threads; all with the same rules and the same result for any
//! number of threads. The method is part of the cache key and of the
//! kernel. The colours are the CPU operation of C8 (its task kinds `c08.colour` and
//! `c08.finish`, on the decimated geometry only). This module has the task contract, the reads
//! of the full surface, the output checks, and the product.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | (plan) | the planning round, no task | — | the full surface's header (a bounded read) | decimate, or give the surface back |
//! | `c09.decimate` | one CPU task: the whole surface of one component; `tiled`: tiles on the task's threads, then quota rounds of tiles to the budget (`ordered`: one ordered pass; `parallel`: rounds on the task's threads); memory declared from the surface's faces and the budget ([`decimate_memory`]) | required | the full surface product | [`DecimateOutcome`]: the decimated geometry (`pxc.surface` without colours) with its pass report, "budget not reached" with the achieved count, or a typed refusal |
//! | `c08.colour` | one per range of [`super::c08_mesh::COLOUR_CHUNK`] vertices | required | the decimated geometry; the colour cameras of the full surface | the colours of the range |
//! | `c08.finish` | one (reduce) | required | the geometry; the cameras; every range | the coloured decimated surface |
//!
//! **Plan.** Decimation runs only when the full surface has more faces than the budget. At or
//! below it nothing runs: no new geometry and no new colouring. The stage still publishes a
//! successful result, a `decimated_surface` product that names the unchanged surface (its
//! product header and its `pxc.surface` payload, which is the product's own `surface` payload:
//! no new bytes), the effective budget, and the face count ([`DecimationReport`] with the
//! outcome `unchanged`). So a later step binds it as a decimation result like any other (app
//! subplan §2.1 step 10: "no reduction was necessary"; plans/plan.md §3.4).
//!
//! **Budget not reached.** When no permitted collapse is left above the budget (known after an
//! ordered scan of all remaining candidates on the current surface that applies none), the step
//! ends `no_valid_solution` (`budget_not_reached`) with the requested and the achieved face
//! count; nothing is published and no product claims the budget (D12.2). It is not retried and
//! not a pause (plans/plan.md §4.3).
//!
//! **Colours** are computed again from the images, never carried through the collapses (the
//! quadric has no colour term): the colour tasks of C8 on the decimated geometry, so the
//! visibility index holds only that surface (the full surface never hides its decimated copy),
//! with the colour cameras of the full surface (the orientation it was made from; when they are
//! not available the read refuses, never the current orientation in their place). A full
//! surface made without colours (the C8 step's `colours = "off"`) gives a decimated surface
//! without colours: no colour tasks run, and the decimated geometry is the surface.
//!
//! References (plans/fv/platform.md §3.4): the outcome needs its geometry; the report names the
//! full surface product and its surface for provenance only.
//!
//! # Output checks (before publication)
//!
//! The coloured surface is read again and checked: its stored form ([`SurfaceMesh::check`]);
//! the topology of the decimated surface (`parallaxcraft_meshproc::Mesh::check`: one or two
//! faces per edge in opposite directions, every vertex used, no zero area) with every vertex
//! inside the work volume of the source (its oriented box, with the rounding tolerance of C8
//! only); at most the budget; no part lost; the frame, the work volume, the resolution, and the
//! source named in the header; a colour or a "not observed" mark on every vertex and an observed
//! vertex (no colour at all when the source has none); a supported area above zero.
//!
//! # The product
//!
//! A `decimated_surface` of one component, with the payloads `surface` (the coloured
//! `pxc.surface`, whose header carries [`Decimation`]: the source, the budget, the face counts,
//! the parts before and after, and the label `carried` of its support counts), `cameras` (the
//! colour cameras of the full surface), and `report` ([`DecimationReport`]); the input `c08`
//! (the full surface product); the frame pair, the status, and the limits of the source (a
//! partial source gives a partial product). Usable-content counts: `faces`, `vertices`,
//! `source_faces`, `budget`, `parts_before`, `parts_after`. The full surface is never changed.
//! [`read_product`] is the reader of C10, C13, and the viewer.
//!
//! # Values that are ours (open points of the bead)
//!
//! The face budget is a required step parameter, 1 to 2^31, with no default (the plan gives
//! none). The resolution of a decimated surface is the resolution of its source (the voxel size
//! its support was measured at). A partial full surface is accepted (C8 makes one only when its
//! step permits partial input) and gives a partial product. The method's limits are in the
//! crate document of `parallaxcraft-meshproc`.
//!
//! # While C8 is a stub
//!
//! A C9 step that reads a product made by a stub runs the C9 stub kind.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::{
    CARRIED_SUPPORT, Decimation, MODEL_UNITS, SurfaceHeader, SurfaceMesh, Topology as StoredTopology,
};
use parallaxcraft_meshproc::{
    ConvexVolume, DecimateError, Decimated, Mesh, Outcome, Refusal, decimate, decimate_parallel,
    decimate_tiled_owned,
};
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_surface::select::{self, CONTAINMENT_TOLERANCE};
use parallaxcraft_types::{ContentHash, Resources};
use serde::{Deserialize, Serialize};

use super::c08_mesh::{
    self, ColourCameras, ROLE_CAMERAS, ROLE_SURFACE, colour_tasks, read_cameras, read_surface_mesh, role,
    surface_header,
};
use super::stub::{StubKind, StubStage};
use crate::info::C09 as INFO;
use crate::stage::{
    Assembled, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage, get_json,
    put_json,
};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The product kind and its version.
pub const PRODUCT: &str = "decimated_surface";
pub const PRODUCT_VERSION: u32 = 1;
/// The step parameter: the face budget.
pub const PARAM_BUDGET: &str = "budget";
/// The step parameter: the method, `ordered`, `parallel` or `tiled` (the default).
pub const PARAM_METHOD: &str = "method";
/// The task parameter of `c09.decimate`: the memory it declares, in bytes, from the faces of the
/// surface it reads and the budget ([`decimate_memory`]).
pub const PARAM_MEMORY: &str = "memory";
/// The payload of the [`DecimationReport`].
pub const ROLE_REPORT: &str = "report";
/// The version of the task contract of this package (raised with the kernel or the checks; 3:
/// the outcome declares its geometry, pxc-tqf8; 4: its surface is stored coded, LZ4 after the
/// record filter, pxc-0j5a; 5: `tiled` keeps a reserve of the faces over the budget when they
/// are fewer than the budget, pxc-s5oq; 6: `tiled` takes the reserve in quota rounds of tiles,
/// not in an ordered pass over the whole surface, pxc-4owg; 7: one quota round shares out what
/// its tiles leave open on the same cut, and the tile passes end sooner, pxc-24vl).
pub const KIND_VERSION: u32 = 7;
/// The laps of a `c09.decimate` attempt, in microseconds, as its statistics (beside the result,
/// never in it; bead pxc-65si): the read of the full surface, the method's passes with their
/// output check, and the encoding and store of the geometry. A measure gives the decimation's
/// own time from them, apart from the colour tasks of the stage, without a trace.
pub const STAT_READ_US: &str = "c09.read.us";
pub const STAT_DECIMATE_US: &str = "c09.decimate.us";
pub const STAT_STORE_US: &str = "c09.store.us";
/// The kernel of the decimation with its version: the method of `parallaxcraft-meshproc`.
pub const DECIMATE_KERNEL: &str = "meshproc.decimate/1";
/// The kernel of the method `parallel` with its version.
pub const PARALLEL_KERNEL: &str = "meshproc.decimate_parallel/1";
/// The kernel of the method `tiled` with its version.
pub const TILED_KERNEL: &str = "meshproc.decimate_tiled/4";

/// The method of the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// One total order of collapses (D24).
    Ordered,
    /// Rounds of collapses that are each the cheapest in their neighbourhood, on every CPU slot
    /// of the task; the same bytes at any thread count.
    Parallel,
    /// Tiles, each with a share of the budget, on every CPU slot of the task, then quota rounds
    /// of tiles to the budget; the same bytes at any thread count.
    Tiled,
}

impl Method {
    fn kernel(self) -> &'static str {
        match self {
            Method::Ordered => DECIMATE_KERNEL,
            Method::Parallel => PARALLEL_KERNEL,
            Method::Tiled => TILED_KERNEL,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Method::Ordered => "ordered",
            Method::Parallel => "parallel",
            Method::Tiled => "tiled",
        }
    }
}
/// Usable-content counts of the product.
pub const USABLE_FACES: &str = "faces";
pub const USABLE_VERTICES: &str = "vertices";
pub const USABLE_SOURCE_FACES: &str = "source_faces";
pub const USABLE_BUDGET: &str = "budget";
pub const USABLE_PARTS_BEFORE: &str = "parts_before";
pub const USABLE_PARTS_AFTER: &str = "parts_after";

const OUTCOME_KIND: &str = "c09.outcome";
const REPORT_KIND: &str = "c09.report";

/// What one ordered pass did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassReport {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub source_faces: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub budget: u64,
    /// The faces at the end (the achieved count).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub faces: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub vertices: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts_before: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts_after: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub collapses: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub scans: u64,
    /// Collapses applied after the same edge was refused earlier in the pass.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub applied_after_refusal: u64,
    /// Refusals in the last scan, by reason, in canonical text.
    pub refused: BTreeMap<String, String>,
}

/// The output of `c09.decimate`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum DecimateOutcome {
    /// The decimated geometry (`pxc.surface` without colours).
    Decimated { geometry: ContentHash, report: PassReport },
    /// No permitted collapse is left and the surface has more faces than the budget.
    BudgetNotReached { report: PassReport },
    /// The stage cannot decimate this input: the code and the reason.
    Refused { code: String, detail: String },
}

/// The `report` payload of the product.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecimationReport {
    /// `decimated`, or `unchanged` (the surface met the budget: it is given back).
    pub outcome: String,
    /// The full surface product and its `pxc.surface` payload.
    pub source_product: ContentHash,
    pub source_surface: ContentHash,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub budget: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub source_faces: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub faces: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts_before: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub parts_after: u64,
    /// The pass, when one ran.
    pub pass: Option<PassReport>,
}

/// The outcomes of [`DecimationReport::outcome`].
pub const DECIMATED: &str = "decimated";
pub const UNCHANGED: &str = "unchanged";

#[derive(Debug)]
struct DecimateTask;

static DECIMATE: DecimateTask = DecimateTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c09", per_image: false, export: false };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
/// The kinds the stage plans: its own, the colour kinds of C8, and the stub (their versions are
/// part of the stage key).
static KINDS: [&dyn TaskKind; 4] = [&DECIMATE, &c08_mesh::COLOUR, &c08_mesh::FINISH, &STUB_KIND];

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

fn refusal_name(r: Refusal) -> &'static str {
    match r {
        Refusal::FanVertex => "fan_vertex",
        Refusal::BoundaryEnds => "boundary_ends",
        Refusal::Link => "link",
        Refusal::LastFace => "last_face",
        Refusal::WorkVolume => "work_volume",
        Refusal::TurnOver => "turn_over",
        Refusal::Degenerate => "degenerate",
        Refusal::Intersection => "intersection",
        Refusal::Tolerance => "tolerance",
        Refusal::Tile => "tile",
    }
}

fn pass_report(r: &parallaxcraft_meshproc::Report) -> PassReport {
    PassReport {
        source_faces: r.source_faces,
        budget: r.budget,
        faces: r.faces,
        vertices: r.vertices,
        parts_before: u64::from(r.parts_before),
        parts_after: u64::from(r.parts_after),
        collapses: r.collapses,
        scans: u64::from(r.scans),
        applied_after_refusal: r.applied_after_refusal,
        refused: r.refused.iter().map(|(k, n)| (refusal_name(*k).to_string(), n.to_string())).collect(),
    }
}

/// The face budget of the step, or why it is refused.
fn budget_of(params: &BTreeMap<String, String>) -> Result<u64, String> {
    let text = params.get(PARAM_BUDGET).ok_or("no face budget: the step needs the parameter budget")?;
    INFO.param(PARAM_BUDGET)
        .ok_or("the budget has no spec")?
        .check(text)?
        .parse::<u64>()
        .map_err(|e| e.to_string())
}

/// The method of the step (its default when the step does not set it), or why it is refused.
fn method_of(params: &BTreeMap<String, String>) -> Result<Method, String> {
    let spec = INFO.param(PARAM_METHOD).ok_or("the method has no spec")?;
    match spec.check(params.get(PARAM_METHOD).map_or(spec.default, String::as_str))?.as_str() {
        "ordered" => Ok(Method::Ordered),
        "parallel" => Ok(Method::Parallel),
        "tiled" => Ok(Method::Tiled),
        other => Err(format!("method {other:?} has no kernel")),
    }
}

/// The work volume of a surface as a convex volume, with the rounding tolerance of C8 (a share
/// of a voxel).
fn work_volume(h: &SurfaceHeader) -> Result<ConvexVolume, String> {
    select::work_volume(&h.work_volume, CONTAINMENT_TOLERANCE * h.resolution)
}

/// The full surface as the method's input: positions, faces, stable ids, support.
fn mesh_of(s: &SurfaceMesh) -> Mesh {
    Mesh {
        positions: s.positions.clone(),
        triangles: s.faces.clone(),
        ids: s.ids.clone(),
        support: s.vertex_support.iter().map(|v| u32::from(*v)).collect(),
    }
}

/// The faces of the largest part, from the part of each face.
fn largest_part(part_of_face: &[u32], parts: u32) -> u64 {
    let mut faces = vec![0u64; parts as usize];
    for p in part_of_face {
        if let Some(n) = faces.get_mut(*p as usize) {
            *n += 1;
        }
    }
    faces.into_iter().max().unwrap_or(0)
}

fn area(p: &[[f64; 3]], f: &[u32; 3]) -> f64 {
    let [a, b, c] = f.map(|i| nalgebra::Vector3::from(p[i as usize]));
    (b - a).cross(&(c - a)).norm() / 2.0
}

/// The decimated geometry in the stored form: vertices in the order of their stable ids (the
/// record order of `pxc.surface`), the carried support (a face: the smallest of its vertices),
/// and the header that names the source; the topology is that of the method's output check.
fn stored_geometry(
    h: &SurfaceHeader,
    source_product: ContentHash,
    source_surface: ContentHash,
    decimated: &Decimated,
    report: &PassReport,
    budget: u64,
    method: Method,
) -> Result<SurfaceMesh, TaskFailure> {
    let (out, topology) = (&decimated.mesh, &decimated.topology);
    let mut order: Vec<usize> = (0..out.positions.len()).collect();
    order.sort_by_key(|i| out.ids[*i]);
    let mut new_index = vec![0u32; order.len()];
    for (k, i) in order.iter().enumerate() {
        new_index[*i] = k as u32;
    }
    let positions: Vec<[f64; 3]> = order.iter().map(|i| out.positions[*i]).collect();
    let saturate = |v: u32| u8::try_from(v).unwrap_or(u8::MAX);
    let vertex_support: Vec<u8> = order.iter().map(|i| saturate(out.support[*i])).collect();
    let faces: Vec<[u32; 3]> = out.triangles.iter().map(|t| t.map(|v| new_index[v as usize])).collect();
    let face_support =
        faces.iter().map(|f| f.iter().map(|v| vertex_support[*v as usize]).min().unwrap_or(0)).collect();
    let supported_area = faces.iter().map(|f| area(&positions, f)).sum();
    let mut params = BTreeMap::new();
    params.insert("decimate.budget".to_string(), budget.to_string());
    params.insert("decimate.method".to_string(), method.name().to_string());
    match method {
        Method::Parallel => {
            params
                .insert("decimate.round_share".to_string(), parallaxcraft_meshproc::ROUND_SHARE.to_string());
        }
        Method::Tiled => {
            params.insert("decimate.tile_faces".to_string(), parallaxcraft_meshproc::TILE_FACES.to_string());
            params.insert("decimate.tile_slack".to_string(), parallaxcraft_meshproc::TILE_SLACK.to_string());
        }
        Method::Ordered => {}
    }
    params.insert("decimate.border_weight".to_string(), parallaxcraft_meshproc::BORDER_WEIGHT.to_string());
    params.insert("decimate.turn_over_cos".to_string(), parallaxcraft_meshproc::TURN_OVER_COS.to_string());
    params.insert(
        "decimate.degenerate_shape".to_string(),
        parallaxcraft_meshproc::DEGENERATE_SHAPE.to_string(),
    );
    params.insert(
        "decimate.ill_conditioned_ratio".to_string(),
        parallaxcraft_meshproc::ILL_CONDITIONED_RATIO.to_string(),
    );
    let header = SurfaceHeader {
        frame: h.frame,
        work_volume: h.work_volume,
        resolution: h.resolution,
        unit: MODEL_UNITS.into(),
        kernel: format!("{}+{}", h.kernel, method.kernel()),
        params,
        threshold: h.threshold,
        vertices: positions.len() as u64,
        faces: faces.len() as u64,
        supported_area,
        topology: StoredTopology {
            boundary_edges: topology.boundary_edges,
            fan_vertices: topology.fan_vertices.iter().filter(|f| **f).count() as u64,
            parts: u64::from(topology.parts),
            largest_part_faces: largest_part(&topology.part_of_face, topology.parts),
            rejected_patches: 0,
            rejected_area: 0.0,
        },
        colour: None,
        decimation: Some(Decimation {
            source_product,
            source_surface,
            budget,
            source_faces: report.source_faces,
            parts_before: report.parts_before,
            parts_after: report.parts_after,
            support: CARRIED_SUPPORT.into(),
        }),
        // A decimated height field is still one: its row names the cell rule it was made with.
        height_field: h.height_field.clone(),
    };
    let ids = order.iter().map(|i| out.ids[*i]).collect();
    Ok(SurfaceMesh {
        header,
        positions,
        ids,
        faces,
        vertex_support,
        face_support,
        colours: None,
        observed: None,
        needs: Vec::new(),
    })
}

// The memory model of `c09.decimate` (bytes; at or above the peaks measured on the reference
// surface of `phone-28` and on the surface of `gopro-415`). `ordered` (pxc-f5tv): 9.0 GiB at a
// tenth of 12.6 M faces in the method's bench. `tiled` since its quota rounds (pxc-4owg; the
// method's own peak above the input it is handed, in a bench of the method): `gopro-415`'s C8
// surface of 12.4 M faces to 10.0 M, 1.83 GiB (5.88 with the last pass over the whole surface),
// to a tenth 0.76 GiB (1.57), about 53 B per source face and 130 per budget face; `phone-28`'s
// reference of 1.32 M faces to 1.0 M, 0.26 GiB (0.69); the task held about 0.45 GiB more than
// the method in the census of pxc-6jb2. A base; per face of the source surface its stored form,
// the method's input, its check, and the method's state of each vertex (`ordered` and `parallel`:
// the state of the whole surface, its queue and its index); with `tiled` also per face of the
// budget the tiles' state that grows with the faces kept, the decimated surface, its check and
// its stored form.
const MEMORY_BASE: u64 = 512 << 20;
const MEMORY_PER_FACE_WHOLE: u64 = 1200;
const MEMORY_PER_FACE_TILED: u64 = 120;
const MEMORY_PER_BUDGET_FACE_TILED: u64 = 240;

/// The memory that `c09.decimate` declares for a surface with `method` and `budget`.
pub fn decimate_memory(h: &SurfaceHeader, budget: u64, method: Method) -> u64 {
    let work = match method {
        Method::Ordered | Method::Parallel => h.faces.saturating_mul(MEMORY_PER_FACE_WHOLE),
        Method::Tiled => h
            .faces
            .saturating_mul(MEMORY_PER_FACE_TILED)
            .saturating_add(budget.min(h.faces).saturating_mul(MEMORY_PER_BUDGET_FACE_TILED)),
    };
    MEMORY_BASE.saturating_add(work)
}

/// Decimates the full surface of a product to at most `budget` faces with `method` (the task's
/// work). `lap` gets each part's time by its statistic ([`STAT_READ_US`], [`STAT_DECIMATE_US`],
/// [`STAT_STORE_US`]).
pub fn decimate_surface(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    source_product: &ContentHash,
    budget: u64,
    method: Method,
    cancelled: &(dyn Fn() -> bool + Sync),
    lap: &dyn Fn(&str, Duration),
) -> Result<DecimateOutcome, TaskFailure> {
    // The phases are spans of the run's trace (plans/fv/platform.md §3.10 rule 7).
    let start = Instant::now();
    let source =
        tracing::info_span!("decimate.read").in_scope(|| c08_mesh::read_surface(store, source_product))?;
    lap(STAT_READ_US, start.elapsed());
    let refused = |code: &str, detail: String| Ok(DecimateOutcome::Refused { code: code.into(), detail });
    let volume = match work_volume(&source.surface.header) {
        Ok(v) => v,
        Err(e) => return refused("input_not_valid", format!("the work volume of the surface: {e}")),
    };
    // The method takes the decoded layers themselves: the surface is not held twice.
    let SurfaceMesh { header: source_header, positions, ids, faces, vertex_support, .. } = source.surface;
    let input = Mesh {
        positions,
        triangles: faces,
        ids,
        support: vertex_support.into_iter().map(u32::from).collect(),
    };
    let start = Instant::now();
    let run = match method {
        Method::Ordered => decimate(&input, budget, Some(&volume), cancelled),
        Method::Parallel => decimate_parallel(&input, budget, Some(&volume), cancelled),
        Method::Tiled => decimate_tiled_owned(input, budget, Some(&volume), cancelled),
    };
    lap(STAT_DECIMATE_US, start.elapsed());
    let out = match run {
        Ok(o) => o,
        Err(DecimateError::Cancelled) => return Err(TaskFailure::Cancelled),
        Err(DecimateError::Input(e)) => return refused("input_not_valid", e.to_string()),
        Err(e @ (DecimateError::ZeroBudget | DecimateError::Tolerance)) => {
            return refused("bad_parameter", e.to_string());
        }
        Err(DecimateError::OutputCheck(e)) => {
            return Err(TaskFailure::Error { code: "output_check".into(), detail: e });
        }
        // Only a reduction in parts reads states; a decimation holds its own.
        Err(e @ DecimateError::States(_)) => return Err(wrong_input(e.to_string())),
    };
    match out {
        Outcome::WithinBudget { faces } => Err(wrong_input(format!(
            "the surface has {faces} faces, at most the budget {budget}: the plan gives it back"
        ))),
        Outcome::BudgetNotReached { report } => {
            Ok(DecimateOutcome::BudgetNotReached { report: pass_report(&report) })
        }
        Outcome::Decimated(d) => {
            let report = pass_report(&d.report);
            let start = Instant::now();
            let _geometry = tracing::info_span!("decimate.geometry").entered();
            let geometry = stored_geometry(
                &source_header,
                *source_product,
                source.surface_hash,
                &d,
                &report,
                budget,
                method,
            )?;
            drop(_geometry);
            let (_, bytes) = tracing::info_span!("decimate.encode")
                .in_scope(|| geometry.encode())
                .map_err(|e| wrong_input(e.to_string()))?;
            let geometry = tracing::info_span!("decimate.put")
                .in_scope(|| store.put(scope, &bytes, NameRule::Container))?
                .name;
            lap(STAT_STORE_US, start.elapsed());
            Ok(DecimateOutcome::Decimated { geometry, report })
        }
    }
}

impl TaskKind for DecimateTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c09.decimate",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [source] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the surface product"));
        };
        let budget = budget_of(&input.params).map_err(wrong_input)?;
        let method = method_of(&input.params).map_err(wrong_input)?;
        let cancel = || env.cancel().load(Ordering::Relaxed);
        let lap =
            |name: &str, time: Duration| env.count(name, u64::try_from(time.as_micros()).unwrap_or(u64::MAX));
        let outcome = decimate_surface(env.store(), env.scope(), source, budget, method, &cancel, &lap)?;
        let names = match &outcome {
            DecimateOutcome::Decimated { geometry, .. } => Names::needs([*geometry]),
            _ => Names::NONE,
        };
        put_json(env.store(), env.scope(), OUTCOME_KIND, &outcome, &names)
    }

    /// The methods `parallel` and `tiled` run on every CPU slot they get; `ordered` on one.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        match method_of(params) {
            Ok(Method::Parallel | Method::Tiled) => vec![Resources::TASK_PARALLEL],
            _ => Vec::new(),
        }
    }
}

fn source_of(inputs: &StageInputs<'_>) -> Result<ContentHash, StageError> {
    inputs
        .reads
        .get("c08")
        .copied()
        .ok_or_else(|| StageError::Invalid("the surface (c08) is not bound".into()))
}

fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    Ok(c08_mesh::product(inputs.store, &source_of(inputs)?)?.product.starts_with("stub."))
}

fn output_of(inputs: &StageInputs<'_>, name: &str) -> Result<ContentHash, StageError> {
    inputs
        .tasks
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| t.output)
        .ok_or_else(|| StageError::Invalid(format!("the {name} task has no output")))
}

/// The full surface product: its content, the surface payload, its header, and the cameras.
struct Source {
    content: ProductContent,
    surface: ContentHash,
    header: SurfaceHeader,
    cameras: ContentHash,
}

fn source(store: &dyn ArtifactStore, header: &ContentHash) -> Result<Source, StageError> {
    let content = c08_mesh::product(store, header)?;
    if content.product != c08_mesh::PRODUCT {
        return Err(StageError::Invalid(format!(
            "{header} is a {}, not a {} (C9 reads only the full surface)",
            content.product,
            c08_mesh::PRODUCT
        )));
    }
    let surface = role(&content, ROLE_SURFACE)?;
    let cameras = role(&content, ROLE_CAMERAS)?;
    let header = surface_header(store, &surface)?;
    Ok(Source { content, surface, header, cameras })
}

/// The C9 package.
#[derive(Debug)]
pub struct DecimatePackage;

pub static STAGE: DecimatePackage = DecimatePackage;

impl StagePackage for DecimatePackage {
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
        let product = source_of(inputs)?;
        let budget = budget_of(inputs.settings).map_err(StageError::Invalid)?;
        let method = method_of(inputs.settings).map_err(StageError::Invalid)?;
        let names: BTreeSet<&str> = inputs.tasks.iter().map(|t| t.name.as_str()).collect();
        if names.is_empty() {
            let s = source(inputs.store, &product)?;
            if s.header.faces <= budget {
                // Given back: no geometry, no colouring.
                return Ok(Planned { tasks: vec![], complete: true });
            }
            let task = PlannedTask {
                name: "decimate".into(),
                kind: &DECIMATE,
                items: vec![],
                item_specs: vec![],
                inputs: vec![product],
                after: vec![],
                after_items: vec![],
                params: [
                    (PARAM_BUDGET.to_string(), budget.to_string()),
                    (PARAM_METHOD.to_string(), method.name().to_string()),
                    (PARAM_MEMORY.to_string(), decimate_memory(&s.header, budget, method).to_string()),
                ]
                .into(),
            };
            return Ok(Planned { tasks: vec![task], complete: false });
        }
        match get_json::<DecimateOutcome>(inputs.store, &output_of(inputs, "decimate")?, OUTCOME_KIND)? {
            DecimateOutcome::Decimated { geometry, .. } => {
                let src = source(inputs.store, &product)?;
                if src.header.colour.is_none() {
                    // A surface without colours: none for its decimated copy either.
                    return Ok(Planned { tasks: vec![], complete: true });
                }
                let header = surface_header(inputs.store, &geometry)?;
                Ok(Planned {
                    tasks: colour_tasks(inputs.store, geometry, src.cameras, &header, &inputs.budget)?,
                    complete: true,
                })
            }
            _ => Ok(Planned { tasks: vec![], complete: true }),
        }
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.assemble(inputs, scope);
        }
        let product = source_of(inputs)?;
        let budget = budget_of(inputs.settings).map_err(StageError::Invalid)?;
        let src = source(inputs.store, &product)?;
        let ran = inputs.tasks.iter().any(|t| t.name == "decimate");
        let (surface, report) = if !ran {
            if src.header.faces > budget {
                return Err(StageError::Invalid("the surface is over the budget, and no pass ran".into()));
            }
            let parts = src.header.topology.parts;
            let report = DecimationReport {
                outcome: UNCHANGED.into(),
                source_product: product,
                source_surface: src.surface,
                budget,
                source_faces: src.header.faces,
                faces: src.header.faces,
                parts_before: parts,
                parts_after: parts,
                pass: None,
            };
            (src.surface, report)
        } else {
            let (pass, geometry) = match get_json::<DecimateOutcome>(
                inputs.store,
                &output_of(inputs, "decimate")?,
                OUTCOME_KIND,
            )? {
                DecimateOutcome::Decimated { report, geometry } => (report, geometry),
                DecimateOutcome::BudgetNotReached { report } => {
                    return Ok(Assembled::NoValidSolution {
                        reason: format!(
                            "budget_not_reached: no permitted collapse is left at {} faces; the budget is {} (the surface has {}, in {} parts, which decimation keeps)",
                            report.faces, report.budget, report.source_faces, report.parts_before
                        ),
                    });
                }
                DecimateOutcome::Refused { code, detail } => {
                    return Ok(Assembled::NoValidSolution { reason: format!("{code}: {detail}") });
                }
            };
            // A source without colours: the decimated geometry is the surface.
            let finished = if src.header.colour.is_some() { output_of(inputs, "finish")? } else { geometry };
            let _check = tracing::info_span!("c09.output_check").entered();
            let mesh = read_surface_mesh(inputs.store, &finished)?;
            check_decimated(&src, &product, budget, &mesh).map_err(StageError::Invalid)?;
            drop(_check);
            let report = DecimationReport {
                outcome: DECIMATED.into(),
                source_product: product,
                source_surface: src.surface,
                budget,
                source_faces: src.header.faces,
                faces: mesh.header.faces,
                parts_before: pass.parts_before,
                parts_after: pass.parts_after,
                pass: Some(pass),
            };
            (finished, report)
        };
        let faces = report.faces;
        let vertices =
            if ran { surface_header(inputs.store, &surface)?.vertices } else { src.header.vertices };
        let usable: BTreeMap<String, String> = [
            (USABLE_FACES, faces),
            (USABLE_VERTICES, vertices),
            (USABLE_SOURCE_FACES, report.source_faces),
            (USABLE_BUDGET, budget),
            (USABLE_PARTS_BEFORE, report.parts_before),
            (USABLE_PARTS_AFTER, report.parts_after),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        // The full surface is named for provenance only: the product does not read it.
        let names = Names::provenance([report.source_product, report.source_surface]);
        let report = put_json(inputs.store, scope, REPORT_KIND, &report, &names)?;
        let mut content = ProductContent {
            product: PRODUCT.into(),
            product_version: PRODUCT_VERSION,
            payloads: vec![
                RoleHash { role: ROLE_SURFACE.into(), hash: surface },
                RoleHash { role: ROLE_CAMERAS.into(), hash: src.cameras },
                RoleHash { role: ROLE_REPORT.into(), hash: report },
            ],
            inputs: vec![RoleHash { role: "c08".into(), hash: product }],
            frame: src.content.frame,
            defines: vec![],
            solution_status: src.content.solution_status,
            usable,
            items: ItemTally { planned: 1, with_result: 1, missing: BTreeMap::new() },
            limits: src.content.limits.clone(),
        };
        content.normalise();
        let (_, bytes) = content.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
        let header = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        Ok(Assembled::Product { header, content: Box::new(content) })
    }
}

/// The output checks of a decimated surface against its source: coloured when the source is.
fn check_decimated(src: &Source, product: &ContentHash, budget: u64, m: &SurfaceMesh) -> Result<(), String> {
    let (h, s) = (&m.header, &src.header);
    if h.frame != s.frame || h.work_volume != s.work_volume || h.resolution != s.resolution {
        return Err(
            "the decimated surface is not in the frame, work volume, and resolution of its source".into()
        );
    }
    let d = h.decimation.as_ref().ok_or("the decimated surface does not name its source")?;
    if d.source_product != *product || d.source_surface != src.surface || d.support != CARRIED_SUPPORT {
        return Err(
            "the decimated surface names another source, or its support is not labelled carried".into()
        );
    }
    if h.faces > budget || d.budget != budget {
        return Err(format!("{} faces against the budget {budget}", h.faces));
    }
    if d.parts_after != d.parts_before || d.parts_before != s.topology.parts {
        return Err(format!("{} parts before, {} after", d.parts_before, d.parts_after));
    }
    let volume = work_volume(h)?;
    let topology = mesh_of(m).check(Some(&volume)).map_err(|e| format!("the decimated surface: {e}"))?;
    if u64::from(topology.parts) != d.parts_after {
        return Err("the parts of the surface are not the ones its header states".into());
    }
    if s.colour.is_none() {
        if m.colours.is_some() || h.colour.is_some() {
            return Err("the decimated surface has colours, and its source has none".into());
        }
    } else {
        let (Some(_), Some(observed), Some(info)) = (&m.colours, &m.observed, &h.colour) else {
            return Err("the decimated surface has no colours".into());
        };
        if observed.len() != m.positions.len() || info.observed == 0 {
            return Err("no vertex of the decimated surface has an observed colour".into());
        }
    }
    if h.supported_area.is_nan() || h.supported_area <= 0.0 {
        return Err("the decimated surface has no supported area".into());
    }
    Ok(())
}

/// A decimation result as its readers get it (C10, C13, the viewer): the content, the surface
/// (the decimated one, or the unchanged full surface that the step gave back), its payload
/// hash, the colour cameras, and the report.
#[derive(Clone, Debug, PartialEq)]
pub struct DecimatedProduct {
    pub content: ProductContent,
    pub surface: SurfaceMesh,
    pub surface_hash: ContentHash,
    pub cameras: ColourCameras,
    pub report: DecimationReport,
}

/// Reads a decimation result: its content, the surface (checked), the cameras, and the report.
pub fn read_product(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<DecimatedProduct, TaskFailure> {
    let content = c08_mesh::product(store, header)?;
    if content.product != PRODUCT {
        return Err(wrong_input(format!("{header} is a {}, not a {PRODUCT}", content.product)));
    }
    let surface_hash = role(&content, ROLE_SURFACE)?;
    let surface = read_surface_mesh(store, &surface_hash)?;
    let cameras = read_cameras(store, &role(&content, ROLE_CAMERAS)?, &surface.header.frame)?;
    let report: DecimationReport = get_json(store, &role(&content, ROLE_REPORT)?, REPORT_KIND)?;
    Ok(DecimatedProduct { content, surface, surface_hash, cameras, report })
}

/// The surface header and the report of a decimation result (bounded reads: the product
/// content, the surface header and the report, not the mesh): what a product row states.
pub fn read_summary(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<(SurfaceHeader, DecimationReport), TaskFailure> {
    let content = c08_mesh::product(store, header)?;
    if content.product != PRODUCT {
        return Err(wrong_input(format!("{header} is a {}, not a {PRODUCT}", content.product)));
    }
    let surface = surface_header(store, &role(&content, ROLE_SURFACE)?)?;
    let report: DecimationReport = get_json(store, &role(&content, ROLE_REPORT)?, REPORT_KIND)?;
    Ok((surface, report))
}
