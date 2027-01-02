//! C8 surface (MVP-C8; plans/fv/dense.md §5.11 option A and "FV and R1 details for option A",
//! §5.13 "Vertex colours", §5 "Interfaces", "Stage validity and accepted inputs"; plans/fv/jobs.md
//! §4.4 rows "Surface: integration", "Surface: extraction", "Vertex colours"). The methods are
//! in `parallaxcraft-fusion` (the volume), `parallaxcraft-surface` (extraction, support,
//! selection, topology), and `parallaxcraft-texture` (vertex colours, on the shared visibility
//! operation of `parallaxcraft-visibility` with border fins that only hide); this module has the
//! task contracts, the reading of the depth product, and the output checks.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c08.plan` | one CPU task per component | required | the depth product header | [`PlanOutcome`]: the lattice, the tiles with the depth items that can reach them (one list for integration, one for support), the colour cameras ([`ColourCameras`]), the memory estimate; or a typed refusal |
//! | `c08.integrate` | one per block of planned tiles ([`BLOCK_TILES`]) | required | the plan; the filtered maps it names | for each tile, `pxc.surface.voxels`: the voxels the tile owns; the task's output is the block index of them (`c08.block`) |
//! | `c08.extract` | one per block of planned tiles | required | the plan; the voxel indexes of the block and of the blocks above it | for each tile, `pxc.surface.candidates`: the patches that pass the geometric rule, with their counts; the output is their block index |
//! | `c08.join` | one (reduce) | required | the plan; every block's candidate index | `pxc.surface.candidates` of the component (the auxiliary artifact) |
//! | `c08.octree` | one per component (method D, when it fits the node's budget) | required | the plan; every filtered map it names | `pxc.surface.candidates` of the component, made by [`parallaxcraft_surface::octree`] |
//! | `c08.cubes`, `c08.solve`, `c08.mesh`, `c08.dual` | method D in blocks, past the node's budget ([`blocks`]) | required | the plan; the windows of the maps that see a block | `pxc.surface.candidates` of the component (from `c08.dual`) |
//! | `c08.select` | one | required | the candidates; the threshold; the detail tolerance | `pxc.surface` without colours: the checked geometry, its detail reduced (a task input, not a product) |
//! | `c08.check`, `c08.piece`, `c08.gather` | the selection in pieces, past one selection task's budget ([`pieces`]; the gather is the task `select`) | required | the candidates in pieces; the threshold; the detail tolerance | `pxc.surface` without colours, as `c08.select` |
//! | `c08.colour` | one per range of at most [`COLOUR_CHUNK`] vertices, of equal sizes | required | the geometry; the colour cameras | `pxc.surface.colours` of the range |
//! | `c08.finish` | one (reduce) | required | the geometry; the colour cameras; every range | `pxc.surface` with colours and marks |
//!
//! The plan runs in rounds: the plan task; then the tiles, the join, and the selection (method D:
//! the octree task, or in blocks the cubes, then the solve and mesh of each block, then the join
//! sized from the parts; then the selection, its memory from the candidates' size); then the colour ranges (their count
//! follows from the vertices) and the finish. Only the selection has the threshold and the detail
//! tolerance as inputs. With the step's colours off, the last round plans nothing and the selected
//! geometry is the surface: no colours, no marks, no colour header.
//!
//! **Memory** (plans/fv/jobs.md §4.3 "Memory bound", §4.7): every kind of method D and the tasks
//! after it declare their memory from their inputs (the plan's samples and pixels, the size of the
//! candidates or of the surface, the photos), at or above the peaks measured on phone-28, the
//! checker board and gopro-415 (pxc-jltt); the stage declares its storage from the samples. Past
//! the node's budget the selection runs in pieces ([`pieces`]), and a colour task holds only the
//! photos its budget leaves room for (pxc-esm7).
//!
//! **A change of the threshold or the detail tolerance** binds the candidate patches of the current surface by hash and runs
//! only the selection, the topology check, and the colours (dense §5.11 "Saved confidence
//! threshold"): when the current surface was made from the same depth product with the same
//! computation inputs and its candidates are stored, the first round plans the selection at
//! once. Otherwise the normal path runs.
//!
//! The assembly reads the coloured surface again and checks it before it is published: the
//! frame and the work volume of the plan, every vertex inside the work volume (rounding
//! tolerance only), colours and marks on every vertex (none with the colours off), the
//! reference to the candidates. A
//! surface with no face ends `failed` with `no_valid_solution` (`empty_surface`).
//!
//! References (plans/fv/platform.md §3.4): the plan needs each item's map and the colour
//! cameras, and names the depth product and the frame's payload for provenance; the colour
//! cameras name the frame's payload for provenance.
//!
//! # The product
//!
//! A `surface` product of one component, with the payloads `surface` (the coloured
//! `pxc.surface`), `candidates` (the auxiliary artifact; the surface also references it, so
//! clean-up keeps it), `cameras` (the colour cameras of the orientation the surface was made
//! from: C9 and C10 test visibility with these and refuse others), and `plan`; `usable.faces`
//! and `usable.vertices`, and the diagnostic facts `usable.diag_voxels_{known,unknown,
//! ambiguous}`; the frame pair; the status and limits of the depth product.
//!
//! # Inputs
//!
//! The depth product of one component, read through its published interface
//! ([`super::c05_depth::read_product`]); the filtered maps at the chosen size only, never the
//! cloud or the reduced levels. A map of another frame pair is refused (`frame_mismatch`).
//! Accepted: a depth product `complete` or `partial`; absent depth items make the surface
//! `partial` and are used only when the step permits partial input (`partial_input`), else
//! `partial_input_not_permitted`. A valid empty depth item is not partial; its camera still
//! gives colour. An image that C5 found undecodable (`image_undecodable`) is not a colour
//! camera; a photo that cannot be decoded at colour time is left out and counted. The photos
//! are read through their source roots and checked against the pinned hash of their physical
//! image; a changed photo fails the task (`source_changed`).
//!
//! # Tiles
//!
//! The lattice is cut into tiles of [`TILE_CELLS`] cells per side. The plan task finds the
//! depth items that can reach a tile from a conservative box per item (its covered region,
//! widened by the band and four sample radii for integration; that box with the camera centre
//! for support), by the range of tiles each box covers, never by testing all pairs. A tile
//! that no item reaches is not planned: its voxels are unknown.
//!
//! # While C5 is a stub
//!
//! A C8 step that reads a product made by a stub (its kind starts with `stub.`) runs the C8
//! stub kind. This branch goes when the end-to-end stub run no longer has stubs.
//!
//! # Step parameters
//!
//! `threshold` (1 to 255, or `auto` for the saved threshold), `partial_input` (`true` or
//! `false`, default `false`), `colours` (`on` or `off`, default `on`: off skips `c08.colour` and
//! `c08.finish`; C9 then decimates without colours, C10 colours from the photos as always, and
//! the surface export writes no colour and says so), `detail_tolerance` ([`PARAM_DETAIL`]: the
//! detail reduction of the selected surface; `none` keeps every extracted face), `method` ([`PARAM_METHOD`]: `a` or `d`;
//! method D reads every map at the chosen size in one task, so the plan has no tiles, and the
//! support of a patch counts the maps that voted near the surface in its cells), `component` (a local component id: when
//! given, the depth product must be of that component). The specs are in [`crate::info`]. The method's values are
//! versioned computation inputs of its crates, not settings.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use nalgebra::Vector3;
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::{ContainerWriter, Head, REFERENCES_CHUNK, ReferenceKind};
use parallaxcraft_artifact::depth::{
    DepthHeader, DepthLevel, DepthMap, DepthView, FootprintBin, MapChunks, PhysicalCamera, PhysicalImage,
    TileGrid, TileSummary, VolumeBox,
};
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::{
    self, Candidates, CandidatesHeader, ColourInfo, ColoursHeader, SurfaceError as SurfaceArtifactError,
    SurfaceHeader, SurfaceMesh, VertexColours, VoxelCounts, VoxelTile,
};
use parallaxcraft_fusion::FusionError;
use parallaxcraft_fusion::colour::{ColourImage, Window, WindowBounds};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_fusion::volume::{
    Accumulator, VOLUME_KERNEL, View, VolumeParams, covered_area, footprint_spread, tile_voxels, tile_window,
    tiles, volume_lattice,
};
use parallaxcraft_image::DecodeLimits;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::{SampleMap, footprint_summary};
use parallaxcraft_store::{ArtifactStore, ContainerRead, READ_BUDGET, StoreError, TempScope};
use parallaxcraft_surface::EXTRACT_KERNEL;
use parallaxcraft_surface::extract::{Field, extract};
use parallaxcraft_surface::gpu::octree as gpu_octree;
use parallaxcraft_surface::gpu::support;
use parallaxcraft_surface::gpu::volume::{self, TileMap};
use parallaxcraft_surface::octree::{self, OCTREE_KERNEL, OctreeParams, vote::DepthImage};
use parallaxcraft_surface::select::{
    CONTAINMENT_TOLERANCE, cpu_tallies, join, select, select_detail, tile_candidates,
};
use parallaxcraft_surface::support::{PatchSamples, Tally};
use parallaxcraft_texture::colour::{
    COLOUR_KERNEL, Chain, ColourError, ColourParams, ColourSource, NEUTRAL, RangeVertices, Rays, finish,
    observe, to_srgb,
};
use parallaxcraft_texture::index::HidingIndex;
use parallaxcraft_types::{
    CONFIDENCE_THRESHOLD_KEY, ConfidenceThreshold, ContentHash, ContentRef, Pose, Resources, SolutionStatus,
};
use parallaxcraft_visibility::SurfaceIndex;
use parallaxcraft_visibility::gpu::{GpuRays, PASS_QUERIES};
use rayon::prelude::*;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

mod blocks;
mod dual_parts;
mod height;
mod pieces;

use super::c05_depth::{DepthProduct, ItemEntry, ItemOutcome, read_product};
use super::stub::{StubKind, StubStage};
use crate::held_rays::{HeldRays, HeldTaps};
use crate::info::C08 as INFO;
use crate::photo::{self, PhotoError};
use crate::stage::{
    Assembled, KnownSizes, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage,
    get_json, put_json,
};
use crate::task::{
    KindInfo, STAT_COLOUR_CANDIDATES, STAT_COLOUR_LEVEL_SAMPLES, STAT_RAY_CPU_DECIDED, STAT_RAY_QUERIES,
    STAT_WORK_FACES, TaskEnv, TaskFailure, TaskInput, TaskKind,
};

/// The product kind and its version.
pub const PRODUCT: &str = "surface";
pub const PRODUCT_VERSION: u32 = 1;
/// Step parameters.
pub const PARAM_THRESHOLD: &str = "threshold";
pub const PARAM_PARTIAL: &str = "partial_input";
pub const PARAM_COMPONENT: &str = "component";
/// The step parameter of the vertex colours (`on`, `off`).
pub const PARAM_COLOURS: &str = "colours";
/// The step parameter of the speck joining of method D (`on`, `off`; pxc-z741): on joins the
/// small solid and free pockets of the solved field to the larger component beside them
/// ([`parallaxcraft_surface::octree::specks`]), off leaves the field as solved.
pub const PARAM_SPECKS: &str = "specks";
/// The step parameter of the method: `a`, the truncated signed distance on voxel bricks with
/// patch support (plans/fv/dense.md §5.11 option A); `d`, histogram fusion with a TGV regulariser
/// on an adaptive octree (option D, [`parallaxcraft_surface::octree`]).
pub const PARAM_METHOD: &str = "method";
/// The step parameter of the detail reduction (plans/fv/dense.md §5.12 "Detail setting",
/// [`select_detail`]): the largest RMS distance from the extracted surface, as a share of the
/// local sample size; `none` keeps every extracted face.
pub const PARAM_DETAIL: &str = "detail_tolerance";
pub use parallaxcraft_surface::select::DETAIL_KEY;
/// Payload roles of the product.
pub const ROLE_SURFACE: &str = "surface";
pub const ROLE_CANDIDATES: &str = "candidates";
pub const ROLE_CAMERAS: &str = "cameras";
pub const ROLE_PLAN: &str = "plan";
/// Usable-content counts of the product.
pub const USABLE_FACES: &str = "faces";
pub const USABLE_VERTICES: &str = "vertices";
/// The version of the task contracts of this package (raised with a kernel or the checks): 4
/// since `surface.cpu_octree/3` (the plan names the kernel, so a plan of an older kernel is not
/// reused), 5 since the plan holds the GPU memory of the octree task, 7 since the plan and the
/// colour cameras declare the artifacts they name (pxc-tqf8), 8 since its artifacts are stored
/// coded (LZ4 after the record filter, pxc-0j5a), 9 since the plan holds each item's samples by
/// footprint bin (pxc-hxps), 10 since a `c08.cubes` counts the leaves its cubes make per sub-cell
/// (pxc-ygvv), 11 since `surface.cpu_octree/4`: a field counts the maps that agree with each leaf
/// and that see through it, a part marks its agreed vertices (pxc-g952), 12 since
/// `surface.cpu_octree/5`: the dual cells' interior test and inner vertices, and the views of a
/// fisheye or very wide photo read as one image (pxc-gn4q), 13 since `surface.cpu_octree/6`: the
/// trimming joins two large parts (pxc-j88gn).
pub const KIND_VERSION: u32 = 13;
/// The cells along one side of a tile.
pub const TILE_CELLS: u64 = 128;
/// The tiles along one side of a block: one `c08.integrate` and one `c08.extract` task per
/// block of planned tiles. Each tile still makes its own artifact; the block only sets how many
/// tiles a task holds, so the products do not depend on it. Larger tasks are fewer coordinator
/// passes, whose durable writes bound a stage of thousands of short tasks (pxc-poc5, pxc-jm5r).
pub const BLOCK_TILES: u32 = 2;
/// The version of the tile task contracts (`c08.integrate`, `c08.extract`, `c08.join`): 2 since
/// a task holds a block of tiles and its output is a [`BLOCK_KIND`] index; 3 since the
/// candidates count their voxels by state; 4 since a voxel whose images disagree in distance
/// takes the robust value (`fusion.cpu_volume/4`); 5 since its voxels and candidates are stored
/// coded (LZ4 after the record filter, pxc-0j5a).
const TILE_KINDS_VERSION: u32 = 5;
/// The version of `c08.select`: 6 since it reduces the detail of the surface; 7 since its pieces
/// and surface are stored coded (LZ4 after the record filter, pxc-0j5a).
const SELECT_KIND_VERSION: u32 = 7;
/// The most vertices of one colour task. Each task reads the surface, makes its index and opens
/// the device before it holds it, and reads every photo that sees its range, so few large ones;
/// the colours do not depend on the number. pxc-crrd: at 1 M vertices `gopro-415` had 7 tasks,
/// each decoding nearly all 415 photos (~144 s CPU of a task's ~350); its range's own memory is
/// small beside the surface's ([`colour_memory`]).
pub const COLOUR_CHUNK: u64 = 1 << 24;
/// The CPU slots of a colour task: its photos are decoded and sampled in parallel, and summed in
/// image order. Not every slot of a larger machine: each thread holds one decoded photo.
pub const COLOUR_THREADS: u32 = parallaxcraft_texture::gpu::CPU_SLOTS;

/// The undecodable-image code of the depth stage: such an image is not a colour camera.
pub const UNDECODABLE: &str = "image_undecodable";

const PLAN_KIND: &str = "c08.plan";
/// The container kind of the output of a block task: the artifact of each tile of the block.
const BLOCK_KIND: &str = "c08.block";
/// The container kind of the [`ColourCameras`] artifact.
pub const CAMERAS_KIND: &str = "c08.cameras";
/// The largest photo that colour reads, bytes.
const PHOTO_LIMIT: u64 = 1 << 30;

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

impl From<parallaxcraft_surface::SurfaceError> for TaskFailure {
    fn from(e: parallaxcraft_surface::SurfaceError) -> Self {
        match e {
            parallaxcraft_surface::SurfaceError::Cancelled => TaskFailure::Cancelled,
            parallaxcraft_surface::SurfaceError::Input(m) => wrong_input(m),
        }
    }
}

/// A depth item with a map that has valid samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthItem {
    pub image: PhysicalImage,
    pub map: ContentHash,
}

/// What method D's blocks need of a depth item to find the maps that see a block: the view of
/// level 0 of its map, the covered box of its valid samples (internal frame), their count, and
/// where they lie: the samples in each footprint bin of the plan's partition
/// ([`SurfacePlan::partition`]), `[bin, samples]` for the bins that hold any, in bin order (the
/// cubes blocks' estimate, pxc-hxps: spread evenly over the covered box, the samples of a
/// block on the surface were counted 1.47 times too few on gopro-415).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemReach {
    pub view: DepthView,
    pub coverage: [[f64; 3]; 2],
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub valid: u64,
    pub bins: Vec<[u32; 2]>,
    /// The map's matching precision against the median map's, the factor on its pixel in the
    /// distance weight, at that pixel ([`item_precision`]; 1 when the distance weight is off).
    pub precision: octree::precision::Precision,
}

/// The views of a physical image that comes as virtual views (a fisheye or very wide photo): every
/// planned view, empty ones too, in view order, as its map's header gives it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageViews {
    pub image: PhysicalImage,
    pub views: Vec<DepthView>,
}

/// The owner rule of each item's map among the views of its physical image (method D; dense §5.10
/// "Virtual views"; [`octree::vote::Owner`]): None for a photo of one view. The cubes of an
/// image's views carry the number of its first item.
pub(crate) fn item_owners(plan: &SurfacePlan) -> Result<Vec<Option<octree::vote::Owner>>, TaskFailure> {
    let mut first = BTreeMap::new();
    plan.items
        .iter()
        .enumerate()
        .map(|(i, it)| {
            let image = *first.entry(it.image).or_insert(i as u32);
            let Some(group) = plan.image_views.iter().find(|g| g.image == it.image) else { return Ok(None) };
            let id =
                plan.reach.get(i).ok_or_else(|| wrong_input("the plan has no reach of an item"))?.view.view;
            let k = group.views.iter().position(|v| v.view == id).ok_or_else(|| {
                wrong_input(format!("view {id} is not a planned view of image {}", it.image.image))
            })?;
            Ok(octree::vote::Owner::of_views(&group.views, k, image))
        })
        .collect()
}

/// A planned tile: the depth items (indices into [`SurfacePlan::items`]) that its integration
/// and its patch support read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TilePlan {
    pub tile: [u32; 3],
    pub integrate: Vec<u32>,
    pub support: Vec<u32>,
}

/// A colour camera: a physical camera of the orientation with the pose. Its photo is found by
/// the pinned hash through the job's image list ([`crate::photo::locate`]): no camera holds a
/// source location (D14.11).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColourCamera {
    pub image: PhysicalImage,
    pub camera: PhysicalCamera,
    /// The internal frame to the camera.
    pub pose: Pose,
}

/// The colour cameras of a surface: the cameras of the orientation it was made from, one per
/// physical image (a photo with virtual views at its own pose).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColourCameras {
    pub frame: ContentRef,
    /// The finest pyramid level of the colour samples (the depth-map size): each vertex takes
    /// the level that fits its footprint, this or coarser ([`colour_levels`]).
    pub level: u32,
    pub cameras: Vec<ColourCamera>,
    /// Images that the depth stage could not decode: not read.
    pub undecodable: Vec<PhysicalImage>,
}

/// The frozen plan of the stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfacePlan {
    /// The depth product header.
    pub depth: ContentHash,
    pub frame: ContentRef,
    pub volume: VolumeBox,
    pub size_level: u32,
    /// The depth stage's computation inputs (the lookup and evidence rules).
    pub depth_params: BTreeMap<String, String>,
    /// Items with valid samples, in the stable physical-image order: one per view with samples of
    /// an image that comes as virtual views (method D), in view order.
    pub items: Vec<DepthItem>,
    /// Method D: what its blocks need of each item, in the order of `items` (empty with method A).
    pub reach: Vec<ItemReach>,
    /// Method D: every planned view of each image that comes as virtual views, for the owner rule
    /// of its maps ([`item_owners`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_views: Vec<ImageViews>,
    /// Method D: the bins along each axis of the work volume's box of the items' footprint bins
    /// (`parallaxcraft_mvs::filter::partition`); None with method A.
    pub partition: Option<[u32; 3]>,
    /// The footprint spread: 10 %, median, 90 %.
    pub footprint: [f64; 3],
    /// The voxel size.
    pub voxel: f64,
    pub tile_cells: u64,
    /// The planned tiles in (z, y, x) order.
    pub tiles: Vec<TilePlan>,
    /// The [`ColourCameras`] artifact.
    pub cameras: ContentHash,
    /// The computation inputs of the candidates (no threshold).
    pub params: BTreeMap<String, String>,
    /// The memory of one integration task at most, or of the octree task, bytes.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub memory: u64,
    /// The GPU memory of the octree task's GPU variant, bytes (0 with method A).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub gpu_memory: u64,
    /// Valid empty items (not partial).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub empty: u64,
    /// Absent items by reason code: each counted once.
    pub absent: BTreeMap<String, String>,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub planned: u64,
    pub status: SolutionStatus,
    pub limits: Vec<Limit>,
}

/// The output of `c08.plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum PlanOutcome {
    Plan(Box<SurfacePlan>),
    /// The stage cannot make a surface from this input: the code and the reason.
    Refused {
        code: String,
        detail: String,
    },
}

impl PlanOutcome {
    /// The tasks read the map of each item and the colour cameras: their bytes are needed. The
    /// depth product and the frame's payload are named for provenance only.
    pub fn names(&self) -> Names {
        match self {
            PlanOutcome::Plan(plan) => Names::needs(plan.items.iter().map(|i| i.map).chain([plan.cameras]))
                .and_provenance([plan.depth, plan.frame.payload]),
            PlanOutcome::Refused { .. } => Names::NONE,
        }
    }
}

#[derive(Debug)]
struct PlanTask;
#[derive(Debug)]
struct IntegrateTask;
#[derive(Debug)]
struct ExtractTask;
#[derive(Debug)]
struct JoinTask;
#[derive(Debug)]
struct SelectTask;
#[derive(Debug)]
struct OctreeTask;
#[derive(Debug)]
pub(crate) struct ColourTask;
#[derive(Debug)]
pub(crate) struct FinishTask;

static PLAN: PlanTask = PlanTask;
static INTEGRATE: IntegrateTask = IntegrateTask;
static EXTRACT: ExtractTask = ExtractTask;
static JOIN: JoinTask = JoinTask;
static SELECT: SelectTask = SelectTask;
static OCTREE: OctreeTask = OctreeTask;
pub(crate) static COLOUR: ColourTask = ColourTask;
pub(crate) static FINISH: FinishTask = FinishTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c08", per_image: false, export: false };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
static KINDS: [&dyn TaskKind; 22] = [
    &PLAN,
    &INTEGRATE,
    &EXTRACT,
    &JOIN,
    &SELECT,
    &OCTREE,
    &blocks::CUBES,
    &blocks::SOLVE,
    &blocks::MESH,
    &blocks::DUAL,
    &dual_parts::TRIM,
    &dual_parts::CUT,
    &dual_parts::INDEX,
    &pieces::CHECK,
    &pieces::PIECE,
    &pieces::GATHER,
    &COLOUR,
    &FINISH,
    &height::PLAN,
    &height::CELLS,
    &height::HEIGHTS,
    &STUB_KIND,
];

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo { id, version: KIND_VERSION, required: true, input_errors: &["wrong_input"], variants: 1 }
}

fn tile_kind_info(id: &'static str) -> KindInfo {
    KindInfo { version: TILE_KINDS_VERSION, ..kind_info(id) }
}

/// The output of a block task: the artifact of each tile of the block, in plan order. The
/// container needs the bytes of each, so clean-up keeps them while the index is kept.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BlockIndex {
    tiles: Vec<([u32; 3], ContentHash)>,
}

fn put_block(env: &dyn TaskEnv, tiles: Vec<([u32; 3], ContentHash)>) -> Result<ContentHash, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let mut writer = ContainerWriter::new(BLOCK_KIND, 1).map_err(|e| encode(e.to_string()))?;
    for (_, hash) in &tiles {
        writer.reference(*hash, ReferenceKind::NeedsBytes);
    }
    let json = parallaxcraft_types::canonical::to_canonical_json(&BlockIndex { tiles })
        .map_err(|e| encode(e.to_string()))?;
    writer.chunk(1, 1, json).map_err(|e| encode(e.to_string()))?;
    let (_, bytes) = writer.finish().map_err(|e| encode(e.to_string()))?;
    put(env, &bytes)
}

/// The tile artifacts of block indexes ([`put_block`]), by tile.
fn read_blocks(
    store: &dyn ArtifactStore,
    blocks: &[ContentHash],
) -> Result<BTreeMap<[u32; 3], ContentHash>, TaskFailure> {
    let mut out = BTreeMap::new();
    for b in blocks {
        for (tile, hash) in get_json::<BlockIndex>(store, b, BLOCK_KIND)?.tiles {
            if out.insert(tile, hash).is_some() {
                return Err(wrong_input("two block inputs name the same tile"));
            }
        }
    }
    Ok(out)
}

/// The block of a tile ([`BLOCK_TILES`] tiles a side).
fn block_of(t: [u32; 3]) -> [u32; 3] {
    t.map(|v| v / BLOCK_TILES)
}

pub(crate) fn product(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<ProductContent, TaskFailure> {
    let bytes = store.get(header, &READ_BUDGET)?;
    ProductContent::decode(header, &bytes).map_err(|e| wrong_input(format!("the product {header}: {e}")))
}

/// Whether the depth product that the step reads was made by the C5 stub.
fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    Ok(product(inputs.store, &depth_of(inputs)?)?.product.starts_with("stub."))
}

fn depth_of(inputs: &StageInputs<'_>) -> Result<ContentHash, StageError> {
    inputs.reads.get("c05").copied().ok_or_else(|| StageError::Invalid("the depth (c05) is not bound".into()))
}

/// Reads the header chunk of a filtered map (a bounded read).
fn map_header(store: &dyn ArtifactStore, map: &ContentHash) -> Result<DepthHeader, TaskFailure> {
    let mut read = store.open_container(map, &READ_BUDGET)?;
    let kind = read.head().kind();
    if kind != parallaxcraft_artifact::depth::DEPTH_MAP_KIND {
        return Err(wrong_input(format!("{map} is a {kind}, not a filtered depth map")));
    }
    let json = read.chunk(1, &READ_BUDGET)?;
    serde_json::from_slice(&json).map_err(|e| wrong_input(format!("the header of {map}: {e}")))
}

/// The plan's code for a request that one lattice cannot give at its resolution: the job pauses
/// (`plan`), where any other refusal ends the stage with no valid solution.
const TOO_LARGE: &str = "too_large";

/// The plan's code for a depth product with virtual views under option A, which reads one view a
/// photo (method D reads them).
const VIRTUAL_VIEWS: &str = "virtual_views";

/// The footprint summary of a physical image from those of its views (dense §5.11 "Footprint
/// summary": one per physical image, of its owner samples; a view's map holds the places it owns):
/// per bin the samples of all its views and the median of the views' medians weighted by their
/// samples. A photo of one view keeps its own.
fn image_footprint(views: Vec<Vec<FootprintBin>>) -> Vec<FootprintBin> {
    if views.len() == 1 {
        return views.into_iter().flatten().collect();
    }
    let mut by_bin: BTreeMap<u32, Vec<(f64, u64)>> = BTreeMap::new();
    for b in views.into_iter().flatten().filter(|b| b.samples > 0 && b.median.is_finite() && b.median > 0.0) {
        by_bin.entry(b.bin).or_default().push((b.median, b.samples));
    }
    by_bin
        .into_iter()
        .map(|(bin, mut medians)| {
            medians.sort_by(|a, b| a.0.total_cmp(&b.0));
            let samples: u64 = medians.iter().map(|m| m.1).sum();
            let (mut below, mut median) = (0u64, medians[0].0);
            for (m, n) in &medians {
                (below, median) = (below + n, *m);
                if 2 * below >= samples {
                    break;
                }
            }
            FootprintBin { bin, samples, median }
        })
        .collect()
}

/// The offers of a request the lattice cannot reach (plans/plan.md §3.5, dense §5.11).
const SMALLER_REQUEST: &str =
    "a smaller work volume, or depth maps at a smaller size (a coarser result), each as a new request";

/// The limit code of a surface with regions coarser than their samples ask (dense §5.11, the
/// report's regions where the requested resolution was not reached).
pub const RESOLUTION_NOT_REACHED: &str = "resolution_not_reached";

/// Method D on a work volume whose finest octree cell is coarser than the cubes of its median
/// sample (the footprint's median times the cube factor): the resolution that is possible and
/// the offers, each a new request (plans/plan.md §3.5). A smaller work volume: the longest side
/// at which the finest cell is the cube the samples ask for. A coarser result: depth maps at a
/// smaller size, whose footprints are about twice as large a halving, when the depth step has
/// that size (1/8 at most).
fn too_coarse(volume: &VolumeBox, p: &OctreeParams, finest: f64, footprint: f64, size_level: u32) -> String {
    let need = p.cube_factor * footprint;
    let side = octree::root_side(volume);
    let fits = side * need / finest;
    let halvings = (finest / need).log2().ceil().max(1.0) as u32;
    let size = |level: u32| if level == 0 { "full".to_string() } else { format!("1/{}", 1u64 << level) };
    let coarser = match size_level.saturating_add(halvings) {
        l @ 0..=3 => format!(
            ", or depth maps at size {} (now {}), about {}× coarser",
            size(l),
            size(size_level),
            1u64 << halvings
        ),
        _ => String::new(),
    };
    format!(
        "the octree's finest cell in this work volume is {finest:.4e}, coarser than the cubes its samples ask for \
         ({need:.4e}): that resolution needs a work volume of at most {fits:.4e} on its longest side (now \
         {side:.4e}){coarser}; each as a new request"
    )
}

/// The regions where the requested resolution is not reached (dense §5.11, the report): the
/// footprint bins whose median footprint (over the images, as [`footprint_spread`] takes it)
/// asks for a cube finer than the octree's finest cell in the work volume. There the surface
/// has the finest cells, coarser than the samples ask: a limit that names how many regions,
/// their share of the samples and the box that holds them, never a silent coarser surface.
/// `None` when every region is reached.
fn unreached_regions(
    volume: &VolumeBox,
    partition: Option<[u32; 3]>,
    items: &[&[FootprintBin]],
    cube_factor: f64,
    finest: f64,
) -> Option<Limit> {
    let mut bins: BTreeMap<u32, (Vec<f64>, u64)> = BTreeMap::new();
    for item in items {
        for b in item.iter().filter(|b| b.samples > 0 && b.median.is_finite() && b.median > 0.0) {
            let e = bins.entry(b.bin).or_default();
            e.0.push(b.median);
            e.1 += b.samples;
        }
    }
    let total: u64 = bins.values().map(|b| b.1).sum();
    let (mut count, mut samples, mut asked) = (0usize, 0u64, f64::INFINITY);
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (bin, (mut medians, n)) in bins.clone() {
        medians.sort_by(f64::total_cmp);
        let cube = cube_factor * medians[(medians.len() - 1) / 2];
        if cube >= finest {
            continue;
        }
        count += 1;
        samples += n;
        asked = asked.min(cube);
        if let Some(parts) = partition {
            let at = [bin % parts[0], bin / parts[0] % parts[1], bin / parts[0] / parts[1]];
            for a in 0..3 {
                let step = (volume.max[a] - volume.min[a]) / f64::from(parts[a].max(1));
                lo[a] = lo[a].min(volume.min[a] + step * f64::from(at[a]));
                hi[a] = hi[a].max(volume.min[a] + step * f64::from(at[a] + 1));
            }
        }
    }
    if count == 0 {
        return None;
    }
    let point = |p: [f64; 3]| format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]);
    let within = if lo[0].is_finite() {
        format!(" within the box from {} to {} along the work volume's axes", point(lo), point(hi))
    } else {
        String::new()
    };
    Some(Limit {
        code: RESOLUTION_NOT_REACHED.into(),
        detail: format!(
            "{count} of {} regions of the work volume ({:.1} % of the samples){within} ask for cubes down to \
             {asked:.4e} and the octree's finest cell is {finest:.4e}: there the surface has the finest cells, \
             coarser than its samples ask; a smaller work volume reaches them, as a new request",
            bins.len(),
            100.0 * samples as f64 / total.max(1) as f64
        ),
    })
}

fn refused(code: &str, detail: impl Into<String>) -> PlanOutcome {
    PlanOutcome::Refused { code: code.into(), detail: detail.into() }
}

/// The step parameters that the plan reads: partial input and the component.
fn step_params(params: &BTreeMap<String, String>) -> Result<(bool, Option<u32>), String> {
    let partial = match params.get(PARAM_PARTIAL).map(String::as_str) {
        None | Some("false") => false,
        Some("true") => true,
        Some(t) => return Err(format!("partial_input {t:?} is not true or false")),
    };
    let component = match params.get(PARAM_COMPONENT) {
        None => None,
        Some(t) => Some(t.parse::<u32>().map_err(|_| format!("{t:?} is not a component id"))?),
    };
    Ok((partial, component))
}

/// Whether the step's method is D (the octree), from its parameter checked by its spec.
fn octree_method(params: &BTreeMap<String, String>) -> Result<bool, String> {
    let spec = INFO.param(PARAM_METHOD).ok_or("the mesh step declares no parameter method")?;
    let text = params.get(PARAM_METHOD).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))?;
    Ok(text == "d")
}

/// The values of method D: its defaults, or (a measurement trial, never a setting) the defaults
/// changed by `PXC_OCTREE_TRIAL` (`key=value,…`, [`OctreeParams::with_text`]). The values are
/// in the plan's computation inputs, so a trial never reuses another's candidates.
fn octree_params() -> OctreeParams {
    let base = OctreeParams::default();
    match std::env::var("PXC_OCTREE_TRIAL") {
        Ok(text) => base.with_text(&text).unwrap_or(base),
        Err(_) => base,
    }
}

/// Whether the step joins specks, from its parameter checked by its spec (default `on`).
fn specks_on(params: &BTreeMap<String, String>) -> Result<bool, String> {
    let spec = INFO.param(PARAM_SPECKS).ok_or("the mesh step declares no parameter specks")?;
    let text = params.get(PARAM_SPECKS).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))?;
    Ok(text == "on")
}

/// The values of method D under the step's speck setting: with `specks` off no speck is joined.
fn octree_params_for(specks: bool) -> OctreeParams {
    let mut p = octree_params();
    if !specks {
        p.speck_volume = 0.0;
    }
    p
}

/// The values of method D of a plan: the plan's computation inputs hold the speck values only
/// when the step joins specks ([`OctreeParams::canonical`]); the distance weight measures each
/// map's pixel against the plan's median footprint.
fn plan_octree_params(plan: &SurfacePlan) -> OctreeParams {
    let mut p = octree_params_for(plan.params.contains_key("octree.speck_volume"));
    p.footprint = plan.footprint[1];
    p
}

/// The values of method D ([`octree_params`]) with the plan's median footprint, which the distance
/// weight measures each map's pixel against: the tasks of the blocks.
fn octree_params_of(plan: &SurfacePlan) -> OctreeParams {
    OctreeParams { footprint: plan.footprint[1], ..octree_params() }
}

/// The key of a plan's method in its computation inputs (only method D writes it).
const METHOD_KEY: &str = "surface.method";

/// Whether a plan was made for method D.
fn plan_is_octree(plan: &SurfacePlan) -> bool {
    plan.params.get(METHOD_KEY).map(String::as_str) == Some("d")
}

/// The computation inputs of the candidates: the kernels of the method with their values, and
/// the step parameters that the plan reads.
fn candidate_params(
    partial: bool,
    component: Option<u32>,
    octree: bool,
    specks: bool,
) -> BTreeMap<String, String> {
    let mut m = if octree {
        let mut m = octree_params_for(specks).canonical();
        m.insert(METHOD_KEY.into(), "d".into());
        m
    } else {
        let mut m = VolumeParams::default().canonical();
        m.extend(parallaxcraft_surface::canonical());
        m
    };
    m.insert("step.partial_input".into(), partial.to_string());
    m.insert("step.component".into(), component.map_or_else(|| "any".into(), |c| c.to_string()));
    m
}

/// The method values of the tasks that make the candidates, under the step's settings
/// ([`TaskKind::method`]); none for settings that the plan refuses.
fn candidate_values(settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    match octree_method(settings).and_then(|octree| Ok((octree, specks_on(settings)?))) {
        Ok((true, specks)) => super::method_values(&[("octree", &octree_params_for(specks))]),
        Ok((false, _)) => super::method_values(&[
            ("volume", &VolumeParams::default()),
            ("surface", &parallaxcraft_surface::canonical()),
        ]),
        Err(_) => BTreeMap::new(),
    }
}

fn kernel_text() -> String {
    format!("{VOLUME_KERNEL}+{EXTRACT_KERNEL}")
}

/// Whether the step makes vertex colours: the parameter checked by its spec (default `on`).
pub fn colours_on(settings: &BTreeMap<String, String>) -> Result<bool, String> {
    let spec = INFO.param(PARAM_COLOURS).ok_or("the mesh step declares no parameter colours")?;
    let text = settings.get(PARAM_COLOURS).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))?;
    Ok(text == "on")
}

/// The tolerance of the detail reduction, from its parameter checked by its spec; None keeps
/// every extracted face.
fn detail_tolerance(params: &BTreeMap<String, String>) -> Result<Option<f64>, String> {
    match detail_text(params)?.as_str() {
        "none" => Ok(None),
        t => t.parse().map(Some).map_err(|_| format!("{t:?} is not a tolerance")),
    }
}

/// The detail setting in canonical text (its default when the step does not set it).
fn detail_text(params: &BTreeMap<String, String>) -> Result<String, String> {
    let spec = INFO.param(PARAM_DETAIL).ok_or("the mesh step declares no parameter detail_tolerance")?;
    params.get(PARAM_DETAIL).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))
}

/// The effective threshold of the step: the explicit parameter, else the saved threshold (method
/// D: its own, [`octree::AUTO_THRESHOLD`]; its support counts maps near the surface, not the
/// views of a point).
fn effective_threshold(settings: &BTreeMap<String, String>) -> Result<u8, String> {
    let text = match settings.get(PARAM_THRESHOLD).map(String::as_str) {
        None | Some("auto") if !crate::info::height_field(settings) && octree_method(settings)? => {
            return Ok(octree::AUTO_THRESHOLD);
        }
        None | Some("auto") => settings.get(CONFIDENCE_THRESHOLD_KEY).map(String::as_str),
        Some(t) => Some(t),
    };
    match text {
        None => Ok(ConfidenceThreshold::DEFAULT.get()),
        Some(t) => ConfidenceThreshold::from_text(t).map(|c| c.get()).map_err(|e| e.to_string()),
    }
}

/// A box in the internal frame, as a box in lattice coordinates widened by `pad` (model units).
fn lattice_box(lattice: &Lattice, b: [[f64; 3]; 2], pad: f64) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for k in 0..8 {
        let corner = Vector3::new(b[k & 1][0], b[(k >> 1) & 1][1], b[(k >> 2) & 1][2]);
        let g = lattice.to_lattice(&corner);
        for a in 0..3 {
            lo[a] = lo[a].min(g[a]);
            hi[a] = hi[a].max(g[a]);
        }
    }
    let p = pad / lattice.cell;
    (lo.map(|v| v - p), hi.map(|v| v + p))
}

/// The tiles a lattice box covers.
fn tile_range(
    lo: [f64; 3],
    hi: [f64; 3],
    tile: u64,
    count: [u64; 3],
) -> Option<[std::ops::RangeInclusive<u64>; 3]> {
    let mut out = [0..=0, 0..=0, 0..=0];
    for a in 0..3 {
        if !(lo[a].is_finite() && hi[a].is_finite()) || hi[a] < 0.0 || lo[a] >= (count[a] * tile) as f64 {
            return None;
        }
        let first = (lo[a].max(0.0) / tile as f64).floor() as u64;
        let last = ((hi[a] / tile as f64).floor() as u64).min(count[a] - 1);
        out[a] = first..=last;
    }
    Some(out)
}

/// The covered box of a map in the internal frame and its largest sample radius: from the
/// header when it has them (the radius bound is the depth stage's cap at the largest depth),
/// else from the map.
/// A box in the internal frame with the largest sample radius of what it holds.
type Covered = ([[f64; 3]; 2], f64);

fn coverage(
    store: &dyn ArtifactStore,
    map: &ContentHash,
    h: &DepthHeader,
    dp: &DepthParams,
) -> Result<Option<Covered>, TaskFailure> {
    if let (Some(c), Some(r)) = (h.coverage, h.depth_range) {
        let lateral = (h.view.fx * h.view.fy).sqrt();
        return Ok(Some((c, dp.radius_cap * r[1] / lateral)));
    }
    let bytes = store.get(map, &READ_BUDGET)?;
    let full = DepthMap::decode(map, &bytes).map_err(|e| wrong_input(format!("the map {map}: {e}")))?;
    let Some(sm) = SampleMap::of_level(&full, 0, dp) else { return Ok(None) };
    let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    let mut radius = 0f64;
    for i in (0..sm.valid.len()).filter(|i| sm.valid[*i]) {
        let p = sm.view.pose.camera_to_scene(&sm.points[i]);
        for a in 0..3 {
            b[0][a] = b[0][a].min(p[a]);
            b[1][a] = b[1][a].max(p[a]);
        }
        radius = radius.max(sm.radius[i]);
    }
    Ok((b[0][0] <= b[1][0]).then_some((b, radius)))
}

/// The colour cameras of a depth plan ([`ColourCameras`], stored): the cameras of the orientation,
/// one per physical image at the pose of the photo (its views of the plan are virtual views of
/// one camera; the colour pass reads the photo through its own lens model, a fisheye too), less
/// the undecodable images, at the plan's size level.
pub(crate) fn put_colour_cameras(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    stage_plan: &super::c05_depth::StagePlan,
    frame: ContentRef,
    undecodable: Vec<PhysicalImage>,
) -> Result<ContentHash, TaskFailure> {
    let mut views: Vec<_> = stage_plan.plan.views.iter().collect();
    views.sort_by_key(|v| v.image);
    views.dedup_by_key(|v| v.image);
    let mut cameras = Vec::new();
    for v in views.into_iter().filter(|v| !undecodable.contains(&v.image)) {
        if !stage_plan.sources.iter().any(|s| s.image == v.image) {
            return Err(wrong_input(format!("the depth plan has no source for image {}", v.image.image)));
        }
        let pose = parallaxcraft_mvs::view::physical_pose(&v.view);
        cameras.push(ColourCamera { image: v.image, camera: v.camera, pose });
    }
    let level = stage_plan.plan.size_level;
    let cameras = ColourCameras { frame, level, cameras, undecodable };
    put_json(store, scope, CAMERAS_KIND, &cameras, &Names::provenance([cameras.frame.payload]))
}

/// The plan: binds the depth items, checks the frames and the input state, fixes the lattice,
/// finds the tiles, and writes the colour cameras.
pub fn plan_surface(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    depth: &ContentHash,
    params: &BTreeMap<String, String>,
) -> Result<PlanOutcome, TaskFailure> {
    let (partial_ok, component) = match step_params(params) {
        Ok(p) => p,
        Err(e) => return Ok(refused("bad_parameter", e)),
    };
    let octree = match octree_method(params) {
        Ok(o) => o,
        Err(e) => return Ok(refused("bad_parameter", e)),
    };
    let specks = match specks_on(params) {
        Ok(o) => o,
        Err(e) => return Ok(refused("bad_parameter", e)),
    };
    let product = read_product(store, depth)?;
    let DepthProduct { content, plan: stage_plan, items: manifest, maps } = &product;
    let Some(frame) = content.frame else {
        return Ok(refused("no_frame", "the depth product names no component frame"));
    };
    if frame != stage_plan.plan.frame {
        return Ok(refused("frame_mismatch", "the depth product and its plan name other frames"));
    }
    if let Some(c) = component
        && c != frame.local.0
    {
        return Ok(refused(
            "component_mismatch",
            format!("the depth product is of component {}, the step names {c}", frame.local.0),
        ));
    }
    if content.solution_status == SolutionStatus::Failed {
        return Ok(refused("input_not_usable", "the depth product has the status failed"));
    }
    let absent_count =
        manifest.items.iter().filter(|e| matches!(e.outcome, ItemOutcome::Missing { .. })).count() as u64;
    if (absent_count > 0 || content.solution_status == SolutionStatus::Partial) && !partial_ok {
        return Ok(refused(
            "partial_input_not_permitted",
            format!(
                "the depth product is partial ({absent_count} absent items); permit partial input to use it"
            ),
        ));
    }
    let volume = stage_plan.plan.volume;
    let size_level = stage_plan.plan.size_level;
    let vp = VolumeParams { tile_cells: TILE_CELLS, ..VolumeParams::default() };
    let mut items = Vec::new();
    let mut bounds = Vec::new();
    let mut empty = 0u64;
    // Method D: the pixels and the valid samples of the maps (its memory).
    let (mut pixels, mut samples, mut largest) = (0u64, 0u64, 0u64);
    let mut undecodable = Vec::new();
    let mut depth_params: Option<BTreeMap<String, String>> = None;
    let mut footprints: Vec<Vec<FootprintBin>> = Vec::new();
    let mut reach = Vec::new();
    let mut image_views = Vec::new();
    // The partitions of the items' footprint bins (one: the maps' depth kernel is one).
    let mut partitions = BTreeSet::new();
    let mut entries: Vec<&ItemEntry> = manifest.items.iter().collect();
    entries.sort_by_key(|e| e.image);
    for entry in entries {
        let image = entry.image;
        // The maps of the image's views: one for a photo, one per virtual view of a fisheye or
        // very wide photo (in view order).
        let views: Vec<ContentHash> = maps.iter().filter(|(id, _)| *id == image.image).map(|m| m.1).collect();
        match (&entry.outcome, views.is_empty()) {
            (ItemOutcome::Missing { code }, true) => {
                if code == UNDECODABLE {
                    undecodable.push(image);
                }
                continue;
            }
            (ItemOutcome::Missing { .. }, false) | (_, true) => {
                return Err(wrong_input(format!(
                    "the item manifest and the maps disagree on image {}",
                    image.image
                )));
            }
            _ => {}
        }
        if views.len() != entry.views.len().max(1) {
            return Err(wrong_input(format!(
                "image {} has {} planned views and {} maps",
                image.image,
                entry.views.len().max(1),
                views.len()
            )));
        }
        if views.len() > 1 && !octree {
            return Ok(refused(
                VIRTUAL_VIEWS,
                format!(
                    "image {} comes as {} virtual views (a fisheye or very wide photo): option A of the surface reads none; method d does (M5-01)",
                    image.image,
                    views.len()
                ),
            ));
        }
        // The footprint bins of each view with samples, the views that gave items, and every
        // view (for the owner rule).
        let (mut view_bins, mut used, mut planned) = (Vec::new(), 0usize, Vec::new());
        let several = views.len() > 1;
        for map in views {
            let h = map_header(store, &map)?;
            if several {
                planned.push(h.view);
            }
            if h.frame != frame {
                return Ok(refused(
                    "frame_mismatch",
                    format!("the map {map} is in frame {:?}, the depth product in {:?}", h.frame, frame),
                ));
            }
            if h.image != image || h.size_level != size_level {
                return Err(wrong_input(format!(
                    "the map {map} is not the planned map of image {}",
                    image.image
                )));
            }
            if *depth_params.get_or_insert_with(|| h.params.clone()) != h.params {
                return Err(wrong_input(format!("the map {map} has another depth kernel than the others")));
            }
            if matches!(entry.outcome, ItemOutcome::Empty { .. }) || h.valid == 0 {
                continue;
            }
            let dp = DepthParams::from_canonical(&h.params).map_err(wrong_input)?;
            // The map's own summary when it has one of this volume, with the partition it was made
            // on (its medians hold whatever the partition; the cubes estimate places its bins by
            // it).
            let (part, bins) = match h.partition {
                Some(part) if h.work_volume == volume && !h.footprints.is_empty() => {
                    (part, h.footprints.clone())
                }
                _ => {
                    let bytes = store.get(&map, &READ_BUDGET)?;
                    let full = DepthMap::decode(&map, &bytes)
                        .map_err(|e| wrong_input(format!("the map {map}: {e}")))?;
                    let level = full
                        .levels
                        .first()
                        .ok_or_else(|| wrong_input(format!("the map {map} has no level")))?;
                    let head = &full.header;
                    footprint_summary(&volume, level, &head.view, &head.camera, head.size_level, &dp)
                }
            };
            // The summary of a virtual view counts places of its photo, the reach the map's own
            // samples (each makes its cubes); a photo's one view has as many of both.
            let places: u64 = bins.iter().map(|b| b.samples).sum();
            let own = |samples: u64| (samples as f64 * (h.valid as f64 / places as f64)).round() as u32;
            let held: Vec<[u32; 2]> =
                bins.iter().filter(|b| b.samples > 0).map(|b| [b.bin, own(b.samples)]).collect();
            view_bins.push(bins);
            let Some(cov) = coverage(store, &map, &h, &dp)? else { continue };
            if octree {
                let m = map_head(store, &map)?;
                let view = m.header.view.at_level(0, m.grid.width, m.grid.height);
                partitions.insert(part.bins);
                reach.push(ItemReach {
                    view,
                    coverage: cov.0,
                    valid: h.valid,
                    bins: held,
                    precision: Default::default(),
                });
            }
            bounds.push((cov, h.view.pose.centre()));
            let view = u64::from(h.view.width) * u64::from(h.view.height);
            pixels += view;
            largest = largest.max(view);
            samples += h.valid;
            items.push(DepthItem { image, map });
            used += 1;
        }
        if !view_bins.is_empty() {
            footprints.push(image_footprint(view_bins));
        }
        empty += u64::from(used == 0);
        if used > 0 && several {
            image_views.push(ImageViews { image, views: planned });
        }
    }
    // Method D with the distance weight: each map's precision from the maps' agreement.
    let op = octree_params();
    if octree && op.distance_weight > 0.0 {
        let precision = item_precision(store, &items, &reach, largest, op.precision_slope)?;
        for (r, p) in reach.iter_mut().zip(precision) {
            r.precision = p;
        }
    }
    let Some(depth_params) = depth_params else {
        return Ok(refused("no_depth", "the depth product has no map"));
    };
    let slices: Vec<&[FootprintBin]> = footprints.iter().map(Vec::as_slice).collect();
    let Some(footprint) = footprint_spread(&slices) else {
        return Ok(refused("no_depth", "no depth item has a valid sample in the work volume"));
    };
    // The regions of the work volume whose samples ask for cells finer than the lattice gives
    // (method D: the octree's deepest level), for the report.
    let mut unreached = None;
    let lattice = if octree {
        // Method D sizes its cells from the samples; the plan's voxel is the median footprint,
        // the unit of the containment check. A work volume whose finest octree cell is coarser
        // than the median sample's cube cannot give the requested resolution: the stage pauses
        // the job with what is possible (`plan`).
        let p = octree_params();
        let finest = octree::finest_cell(&volume, &p);
        if finest > p.cube_factor * footprint[1] {
            return Ok(refused(TOO_LARGE, too_coarse(&volume, &p, finest, footprint[1], size_level)));
        }
        let partition = (partitions.len() == 1).then(|| partitions.first().copied()).flatten();
        unreached = unreached_regions(&volume, partition, &slices, p.cube_factor, finest);
        Lattice::new(volume, footprint[1], u64::MAX).map_err(|e| wrong_input(e.to_string()))?
    } else {
        match volume_lattice(volume, footprint[1], covered_area(&slices), &vp) {
            Ok(l) => l,
            Err(FusionError::TooLarge(detail)) => {
                return Ok(refused(TOO_LARGE, format!("{detail}; {SMALLER_REQUEST}")));
            }
            Err(e) => return Err(wrong_input(e.to_string())),
        }
    };
    // The tiles: each item's boxes give the ranges of tiles it can reach.
    let dp = DepthParams::from_canonical(&depth_params).map_err(wrong_input)?;
    let count = tiles(&lattice, &vp);
    let trunc = vp.truncation * lattice.cell;
    let mut planned: BTreeMap<(u64, u64, u64), TilePlan> = BTreeMap::new();
    let mut support: BTreeMap<(u64, u64, u64), Vec<u32>> = BTreeMap::new();
    // Method D has no tiles: one task reads every map.
    let bounds = if octree { &[][..] } else { &bounds[..] };
    for (i, ((cov, radius), centre)) in bounds.iter().enumerate() {
        let reach = trunc + 4.0 * radius;
        let (lo, hi) = lattice_box(&lattice, *cov, reach);
        if let Some([xs, ys, zs]) = tile_range(lo, hi, vp.tile_cells, count) {
            for z in zs {
                for y in ys.clone() {
                    for x in xs.clone() {
                        let t = planned.entry((z, y, x)).or_insert_with(|| TilePlan {
                            tile: [x as u32, y as u32, z as u32],
                            integrate: vec![],
                            support: vec![],
                        });
                        t.integrate.push(i as u32);
                    }
                }
            }
        }
        let mut with_centre = *cov;
        for a in 0..3 {
            with_centre[0][a] = with_centre[0][a].min(centre[a]);
            with_centre[1][a] = with_centre[1][a].max(centre[a]);
        }
        let (lo, hi) = lattice_box(
            &lattice,
            with_centre,
            reach + dp.agreement * radius.max(lattice.cell) + lattice.cell,
        );
        if let Some([xs, ys, zs]) = tile_range(lo, hi, vp.tile_cells, count) {
            for z in zs {
                for y in ys.clone() {
                    for x in xs.clone() {
                        support.entry((z, y, x)).or_default().push(i as u32);
                    }
                }
            }
        }
    }
    let tiles: Vec<TilePlan> = planned
        .into_iter()
        .map(|(k, mut t)| {
            t.support = support.remove(&k).unwrap_or_default();
            t
        })
        .collect();
    let cameras = put_colour_cameras(store, scope, stage_plan, frame, undecodable)?;
    let side = vp.tile_cells / u64::from(parallaxcraft_artifact::surface::BRICK) + 2;
    // The sums of a voxel and its outputs (state, distance, weight, and their brick lists); for
    // method D the layers of every map and the octree.
    let memory = if octree {
        OCTREE_MEMORY_BASE + OCTREE_MEMORY_PER_PIXEL * pixels + OCTREE_MEMORY_PER_SAMPLE * samples
    } else {
        side * side
            * side
            * parallaxcraft_artifact::surface::BRICK_VOXELS as u64
            * (parallaxcraft_fusion::volume::VOXEL_SUM_BYTES + 24)
    };
    let mut limits = content.limits.clone();
    limits.extend(unreached);
    let mut status = content.solution_status;
    if absent_count > 0 {
        status = SolutionStatus::Partial;
        limits.push(Limit {
            code: "absent_depth_items".into(),
            detail: format!("{absent_count} depth items are absent; the surface is partial"),
        });
    }
    let partition = match partitions.len() {
        0 => None,
        1 => partitions.pop_first(),
        _ => return Err(wrong_input("the maps' footprint bins are of more than one partition")),
    };
    Ok(PlanOutcome::Plan(Box::new(SurfacePlan {
        depth: *depth,
        frame,
        volume,
        size_level,
        depth_params,
        items,
        reach,
        image_views,
        partition,
        footprint,
        voxel: lattice.cell,
        tile_cells: vp.tile_cells,
        tiles,
        cameras,
        params: candidate_params(partial_ok, component, octree, specks),
        memory,
        gpu_memory: if octree { gpu_octree::gpu_memory(samples, largest) } else { 0 },
        empty,
        absent: content.items.missing.clone(),
        planned: content.items.planned,
        status,
        limits,
    })))
}

/// The bytes that [`item_precision`] reads at once: the maps' depth and validity and their stored
/// tiles, [`PRECISION_BYTES_PER_PIXEL`] a pixel; with the samples of every map
/// ([`PRECISION_SAMPLE_BYTES`]) it stays within a task's memory ([`Resources::TASK_DEFAULT`]).
const PRECISION_READ_BYTES: u64 = 192 << 20;
const PRECISION_BYTES_PER_PIXEL: u64 = 9;
/// The bytes of the samples of all maps ([`item_precision`]): about
/// [`parallaxcraft_surface::octree::precision::SAMPLES`] a map, fewer where there are many maps.
const PRECISION_SAMPLE_BYTES: usize = 192 << 20;

/// Each item's matching precision against the median item's (`octree::precision`, pxc-9nb9), from
/// the depth of level 0 of each map, read twice, as many at a time as [`PRECISION_READ_BYTES`] holds
/// of the largest map (`largest` pixels; 1 to [`OCTREE_READS`]): first for its samples, then for the
/// samples of every other item of another physical image whose covered box meets its own. Each pair
/// is measured from both sides: a map read late has its own samples in its pairs too (read once, in
/// order, the close-ups of `phone-42-checker` met two maps fewer and took others' errors). With
/// `slope` each map's factor follows its depth (the pairs of its near and far halves too).
fn item_precision(
    store: &dyn ArtifactStore,
    items: &[DepthItem],
    reach: &[ItemReach],
    largest: u64,
    slope: bool,
) -> Result<Vec<octree::precision::Precision>, TaskFailure> {
    use parallaxcraft_surface::octree::precision;
    let count =
        (PRECISION_SAMPLE_BYTES / (precision::SAMPLE_BYTES * items.len().max(1))).min(precision::SAMPLES);
    // Two maps whose valid samples lie in boxes apart see no surface together.
    let meet = |a: usize, b: usize| {
        let (p, q) = (&reach[a].coverage, &reach[b].coverage);
        (0..3).all(|k| p[0][k] <= q[1][k] && q[0][k] <= p[1][k])
    };
    let reads = usize::try_from(PRECISION_READ_BYTES / (PRECISION_BYTES_PER_PIXEL * largest.max(1)))
        .unwrap_or(OCTREE_READS)
        .clamp(1, OCTREE_READS);
    let read = |chunk: &[DepthItem]| -> Result<Vec<(DepthView, Vec<f32>)>, TaskFailure> {
        chunk
            .par_iter()
            .map(|it| {
                let m = map_head(store, &it.map)?;
                let view = m.header.view.at_level(0, m.grid.width, m.grid.height);
                let (region, tiles) = m.grid.covering([0, 0, m.grid.width, m.grid.height]);
                let ids: Vec<u32> = tiles.iter().map(|k| MapChunks::tile_id(0, *k)).collect();
                let chunks = store.chunks(&it.map, &m.head, &ids, &READ_BUDGET)?;
                let chunks: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
                let level = MapChunks::region_depth(&m.header, 0, &m.index, region, &tiles, &chunks)
                    .map_err(|e| wrong_input(format!("the map {}: {e}", it.map)))?;
                Ok((view, level.depth))
            })
            .collect()
    };
    let mut samples: Vec<precision::Samples> = Vec::with_capacity(items.len());
    for chunk in items.chunks(reads) {
        let maps = read(chunk)?;
        samples.extend(
            maps.par_iter()
                .map(|(view, depth)| precision::Samples::of(view, depth, count))
                .collect::<Vec<_>>(),
        );
    }
    let mut found = Vec::new();
    for (c, chunk) in items.chunks(reads).enumerate() {
        let maps = read(chunk)?;
        let base = c * reads;
        // Every other item against each map read, in order (the sums do not depend on threads).
        let jobs: Vec<(usize, usize)> = (0..maps.len())
            .flat_map(|k| {
                (0..items.len())
                    .filter(move |e| items[*e].image != items[base + k].image && meet(*e, base + k))
                    .map(move |e| (k, e))
            })
            .collect();
        found.extend(
            jobs.par_iter()
                .map(|&(k, e)| {
                    let m = base + k;
                    precision::pair(e, &samples[e], m, &samples[m], &maps[k].0, &maps[k].1, slope)
                })
                .collect::<Vec<_>>(),
        );
    }
    Ok(precision::factors(items.len(), &found, &samples))
}

fn load_plan(store: &dyn ArtifactStore, name: &ContentHash) -> Result<SurfacePlan, TaskFailure> {
    match get_json::<PlanOutcome>(store, name, PLAN_KIND)? {
        PlanOutcome::Plan(p) => Ok(*p),
        PlanOutcome::Refused { code, .. } => Err(wrong_input(format!("the plan was refused ({code})"))),
    }
}

/// The lattice and the volume values of a plan, checked against this kernel version.
fn plan_lattice(plan: &SurfacePlan) -> Result<(Lattice, VolumeParams, DepthParams), TaskFailure> {
    let vp = VolumeParams { tile_cells: plan.tile_cells, ..VolumeParams::default() };
    if plan.params.get("volume.kernel").map(String::as_str) != Some(VOLUME_KERNEL)
        || plan.params.get("surface.kernel").map(String::as_str) != Some(EXTRACT_KERNEL)
    {
        return Err(wrong_input("the plan was made by another kernel version"));
    }
    vp.check().map_err(wrong_input)?;
    let lattice = Lattice::new(plan.volume, plan.voxel, vp.max_voxels_per_axis - 1)
        .map_err(|e| wrong_input(e.to_string()))?;
    let dp = DepthParams::from_canonical(&plan.depth_params).map_err(wrong_input)?;
    Ok((lattice, vp, dp))
}

/// The part of level 0 of the filtered map of a plan item that tile `t` reads: the pixels of the
/// tile's window ([`tile_window`]) and a ring of one pixel around it, which the sample radius
/// reads, as whole stored tiles of the map.
struct Level0 {
    view: DepthView,
    /// The window of the tile, `[x0, y0, width, height]` in pixels of the view.
    window: [u32; 4],
    /// The pixels that `level` covers, `[x0, y0, width, height]` of the view.
    region: [u32; 4],
    level: DepthLevel,
}

impl Level0 {
    /// The samples of the pixels that the tile uses (the whole map would give the tile the same
    /// bytes, for far more work: [`tile_window`]).
    fn samples(&self, dp: &DepthParams) -> SampleMap {
        let l = &self.level;
        SampleMap::of_region(self.view, self.region, &l.depth, &l.normal, &l.valid, dp, self.window)
    }

    /// The confidences of the samples of `map` (from [`Level0::samples`]), in its order.
    fn confidence(&self, map: &SampleMap) -> Vec<u8> {
        let [x0, y0, w, h] = map.window.map(|v| v as usize);
        let [rx, ry, rw, _] = self.region.map(|v| v as usize);
        let mut out = Vec::with_capacity(w * h);
        for y in y0..y0 + h {
            out.extend_from_slice(&self.level.confidence[(y - ry) * rw + x0 - rx..][..w]);
        }
        out
    }

    /// The same pixels for a GPU kernel: only the window of the tile is uploaded. The window
    /// also holds every pixel that a lookup at a voxel of the tile reads (the projected box of
    /// the tile with a margin of at least one voxel and two pixels).
    fn tile_map(&self) -> TileMap<'_> {
        let l = &self.level;
        TileMap {
            view: self.view,
            region: self.region,
            depth: &l.depth,
            normal: &l.normal,
            valid: &l.valid,
            confidence: &l.confidence,
            window: self.window,
        }
    }
}

/// The window, `[x0, y0, width, height]`, clipped as a GPU upload clips it (at least one pixel
/// inside the view), with a ring of one pixel, clipped to the view: the pixels a tile reads.
fn with_ring(window: [u32; 4], width: u32, height: u32) -> [u32; 4] {
    let span = |first: u32, len: u32, size: u32| {
        let first = first.min(size - 1);
        let end = first + len.min(size - first).max(1);
        let ring = first.saturating_sub(1);
        (ring, (end + 1).min(size) - ring)
    };
    let (x, w) = span(window[0], window[2], width);
    let (y, h) = span(window[1], window[3], height);
    [x, y, w, h]
}

/// What every read of a filtered map starts from: its checked head, its header, and the tile
/// grid and tile index of level 0 (about 100 KB at 1/2 on `phone-28`, against 37 MB of tiles).
struct MapHead {
    head: Head,
    header: DepthHeader,
    grid: TileGrid,
    index: Vec<TileSummary>,
}

/// The [`MapHead`]s that this process read last, by map name: a runner reads each map once
/// for the many tiles that it reaches (a tile task reads about 18 maps; 26 maps at 1/2 on
/// `phone-28`). A map is named by its content, so an entry is never out of date; the tiles of
/// each read are still read and checked against the head. At most [`MAP_HEADS`] entries, a few
/// MB, inside the task memory.
static HEADS: Mutex<Vec<(ContentHash, Arc<MapHead>)>> = Mutex::new(Vec::new());
const MAP_HEADS: usize = 64;

fn map_head(store: &dyn ArtifactStore, map: &ContentHash) -> Result<Arc<MapHead>, TaskFailure> {
    let held = |heads: &Vec<(ContentHash, Arc<MapHead>)>| {
        heads.iter().find(|(n, _)| n == map).map(|(_, h)| h.clone())
    };
    if let Some(h) = held(&HEADS.lock().unwrap_or_else(PoisonError::into_inner)) {
        return Ok(h);
    }
    let bad = |e: parallaxcraft_artifact::depth::DepthError| wrong_input(format!("the map {map}: {e}"));
    let mut read = store.open_container(map, &READ_BUDGET)?;
    MapChunks::open(read.head()).map_err(bad)?;
    let first = read.chunks(&[MapChunks::HEADER, MapChunks::index_id(0)], &READ_BUDGET)?;
    let head = read.head().clone();
    drop(read);
    let [json, index] = first.as_slice() else {
        return Err(wrong_input(format!("the map {map}: a short read")));
    };
    let header = MapChunks::header(json).map_err(bad)?;
    let index = MapChunks::index(&header, 0, index).map_err(bad)?;
    let grid = MapChunks::grid(&header, 0).map_err(bad)?;
    let read = Arc::new(MapHead { head, header, grid, index });
    let mut heads = HEADS.lock().unwrap_or_else(PoisonError::into_inner);
    if held(&heads).is_none() {
        if heads.len() >= MAP_HEADS {
            heads.remove(0);
        }
        heads.push((*map, read.clone()));
    }
    Ok(read)
}

/// What tile `t` reads of level 0 of the filtered map of a plan item ([`Level0`]), checked
/// against the plan: the head, the header and the tile index first ([`map_head`]; the largest
/// valid depth bounds the window), then the stored tiles under the window in one ranged read.
/// Each chunk is read and checked once; the tiles outside the window are not read.
fn load_level0(
    store: &dyn ArtifactStore,
    plan: &SurfacePlan,
    item: usize,
    (lattice, vp, dp): (&Lattice, &VolumeParams, &DepthParams),
    t: [u32; 3],
) -> Result<Level0, TaskFailure> {
    let it =
        plan.items.get(item).ok_or_else(|| wrong_input("a tile names an item the plan does not have"))?;
    let bad = |e: parallaxcraft_artifact::depth::DepthError| wrong_input(format!("the map {}: {e}", it.map));
    let m = map_head(store, &it.map)?;
    let h = &m.header;
    if h.frame != plan.frame || h.image != it.image || h.work_volume != plan.volume {
        return Err(wrong_input(format!("the map {} is not the one the plan bound", it.map)));
    }
    let view = h.view.at_level(0, m.grid.width, m.grid.height);
    let max_depth = m.index.iter().fold(0.0f64, |d, s| d.max(f64::from(s.max_depth)));
    let window = tile_window(lattice, vp, dp, t.map(u64::from), &view, max_depth);
    let (region, tiles) = m.grid.covering(with_ring(window, m.grid.width, m.grid.height));
    let ids: Vec<u32> = tiles.iter().map(|k| MapChunks::tile_id(0, *k)).collect();
    let chunks = store.chunks(&it.map, &m.head, &ids, &READ_BUDGET)?;
    let chunks: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
    let level = MapChunks::region(h, 0, &m.index, region, &tiles, &chunks).map_err(bad)?;
    Ok(Level0 { view, window, region: level.region, level: level.pixels })
}

/// The tiles of a block task, in plan order: the parameter `tiles`, `x,y,z` joined by `;`.
fn tiles_param(params: &BTreeMap<String, String>) -> Result<Vec<[u32; 3]>, TaskFailure> {
    let text = params.get("tiles").ok_or_else(|| wrong_input("no tiles parameter"))?;
    text.split(';')
        .map(|t| {
            let v: Vec<u32> = t
                .split(',')
                .map(str::parse)
                .collect::<Result<_, _>>()
                .map_err(|_| wrong_input("a bad tile"))?;
            <[u32; 3]>::try_from(v).map_err(|_| wrong_input("a bad tile"))
        })
        .collect()
}

fn tiles_text(tiles: &[[u32; 3]]) -> String {
    tiles.iter().map(|t| t.map(|v| v.to_string()).join(",")).collect::<Vec<_>>().join(";")
}

fn tile_name(t: [u32; 3]) -> String {
    format!("{}-{}-{}", t[0], t[1], t[2])
}

fn the_tile(plan: &SurfacePlan, t: [u32; 3]) -> Result<&TilePlan, TaskFailure> {
    plan.tiles.iter().find(|p| p.tile == t).ok_or_else(|| wrong_input("the tile is not planned"))
}

fn cancelled(env: &dyn TaskEnv) -> impl Fn() -> bool + '_ {
    move || env.cancel().load(Ordering::Relaxed)
}

fn put(env: &dyn TaskEnv, bytes: &[u8]) -> Result<ContentHash, TaskFailure> {
    Ok(env.store().put(env.scope(), bytes, NameRule::Container)?.name)
}

/// The times of the parts of the surface, microseconds summed over the tasks (the stage's
/// `stats` in the run report; plans/speed.md §S4 "C8 surface", what the package reports): the
/// reads and decodes of the maps, the integration, the extraction, the support vote; on the GPU
/// the packing and staging of the maps before the task holds the device, and the device time of
/// the marks, the sums, the states and the votes. Of the tiles of the block
/// tasks also the encoding and the durable store of each (on a GPU task the stores run beside
/// the next tiles, so their sum is not wall time of the task).
pub const STAT_ENCODE_US: &str = "c08.encode.us";
pub const STAT_PUT_US: &str = "c08.put.us";
pub const STAT_MAPS_US: &str = "c08.maps.us";
/// The samples in the boxes of the cubes blocks, and the cubes held for them (one a cube and map):
/// what the memory of a cubes task follows.
pub const STAT_CUBES_SAMPLES: &str = "c08.cubes.samples";
pub const STAT_CUBES_HELD: &str = "c08.cubes.held";
pub const STAT_STAGE_US: &str = "c08.stage.us";
pub const STAT_INTEGRATE_US: &str = "c08.integrate.us";
pub const STAT_EXTRACT_US: &str = "c08.extract.us";
pub const STAT_SUPPORT_US: &str = "c08.support.us";
pub const STAT_GPU_MARKS_US: &str = "c08.gpu.marks.us";
pub const STAT_GPU_SUMS_US: &str = "c08.gpu.sums.us";
pub const STAT_GPU_FINISH_US: &str = "c08.gpu.finish.us";
pub const STAT_GPU_SUPPORT_US: &str = "c08.gpu.support.us";
/// The selection with its topology check and the detail reduction, without the read of the
/// candidates and the store of the surface; the faces before and after the reduction.
pub const STAT_SELECT_US: &str = "c08.select.us";
pub const STAT_DETAIL_SOURCE_FACES: &str = "c08.detail.source_faces";
pub const STAT_DETAIL_FACES: &str = "c08.detail.faces";

fn count_us(env: &dyn TaskEnv, name: &str, time: Duration) {
    env.count(name, u64::try_from(time.as_micros()).unwrap_or(u64::MAX));
}

/// The bytes of a tile's artifact, with the encoding timed ([`STAT_ENCODE_US`]).
fn encode_tile(
    env: &dyn TaskEnv,
    encode: impl FnOnce() -> Result<(ContentHash, Vec<u8>), parallaxcraft_artifact::surface::SurfaceError>,
) -> Result<Vec<u8>, TaskFailure> {
    let start = Instant::now();
    let (_, bytes) = encode().map_err(|e| wrong_input(e.to_string()))?;
    count_us(env, STAT_ENCODE_US, start.elapsed());
    Ok(bytes)
}

/// The block index of `tiles`: `make` gives the bytes of each tile in order, and the tiles are
/// stored on the task's slots ([`STAT_PUT_US`]). With the 8 slots of a GPU task a tile is stored
/// beside the next ones; a CPU task has one slot, so it stores them one after another when all
/// are made. More puts at once than the tasks' slots made the CPU path no faster (pxc-9u97:
/// their flushes compete with the coordinator's). The index is written when every tile is
/// durable.
fn store_block(
    env: &dyn TaskEnv,
    tiles: Vec<[u32; 3]>,
    mut make: impl FnMut([u32; 3]) -> Result<Vec<u8>, TaskFailure>,
) -> Result<ContentHash, TaskFailure> {
    let timed_put = |bytes: Vec<u8>| {
        let start = Instant::now();
        let hash = put(env, &bytes);
        count_us(env, STAT_PUT_US, start.elapsed());
        hash
    };
    let mut stored: Vec<Option<Result<ContentHash, TaskFailure>>> = tiles.iter().map(|_| None).collect();
    rayon::in_place_scope(|scope| {
        for (t, slot) in tiles.iter().zip(&mut stored) {
            env.check_cancel()?;
            let bytes = make(*t)?;
            scope.spawn(move |_| *slot = Some(timed_put(bytes)));
        }
        Ok::<(), TaskFailure>(())
    })?;
    let mut out = Vec::with_capacity(tiles.len());
    for (t, hash) in tiles.into_iter().zip(stored) {
        let hash = hash.ok_or_else(|| TaskFailure::Error {
            code: "encode".into(),
            detail: "a tile of the block was not stored".into(),
        })?;
        out.push((t, hash?));
    }
    put_block(env, out)
}

/// Whether the integrate task names its GPU kernel (`fusion.volume`), so that a run with a
/// usable GPU integrates there. Off: the kernel passes its check rows and its device time is a
/// few seconds of the stage, but the stage is not faster end to end on a 32-core workstation
/// (pxc-03gw, `phone-28` at 1/2, exclusive: 41.5 and 34.1 s with both kernels named against
/// 27.1 and 30.2 s on the CPU). The CPU path runs a task per core, the GPU path at most 8 GPU
/// tasks, each bound by its map reads and tile stores (plans/speed.md §S4 "C8 surface").
const C8_ON_GPU: bool = false;

/// Whether the extract task names the support vote's kernel (`surface.support`). Off even when
/// the integration runs on the GPU: the vote is a few seconds of the whole stage on the CPU, and
/// as a GPU task the extraction ran with 8 tasks in flight instead of one per core (pxc-03gw).
const SUPPORT_ON_GPU: bool = false;

/// The GPU places of an integrate, extract or colour task: one of the 8 of a GPU, so 8 are in flight.
/// A block task holds the device about a seventh of its time (its maps are read, packed and
/// staged before, its tiles encoded and stored after), so with four in flight the stage was
/// bound by the CPU work of the four and not by the device (pxc-03gw).
const GPU_PLACES: u32 = 1;

impl TaskKind for PlanTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.plan")
    }

    /// Every slot: method D reads each map once for its precision ([`item_precision`]), with
    /// nothing else of the stage running yet; its memory stays that of a task
    /// ([`PRECISION_READ_BYTES`], [`PRECISION_SAMPLE_BYTES`]).
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [depth] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the depth product header"));
        };
        let outcome = plan_surface(env.store(), env.scope(), depth, &input.params)?;
        put_json(env.store(), env.scope(), PLAN_KIND, &outcome, &outcome.names())
    }
}

/// Level 0 of the filtered maps of plan items ([`load_level0`]), in the order of the items, for
/// a GPU kernel: read in parallel on the task's slots (the GPU variant asks for
/// [`parallaxcraft_surface::gpu::CPU_SLOTS`]).
fn level_maps(
    env: &dyn TaskEnv,
    plan: &SurfacePlan,
    items: &[u32],
    values: (&Lattice, &VolumeParams, &DepthParams),
    t: [u32; 3],
) -> Result<Vec<Level0>, TaskFailure> {
    use rayon::prelude::*;
    items
        .par_iter()
        .map(|i| {
            env.check_cancel()?;
            load_level0(env.store(), plan, *i as usize, values, t)
        })
        .collect()
}

impl TaskKind for IntegrateTask {
    fn info(&self) -> KindInfo {
        tile_kind_info("c08.integrate")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        C8_ON_GPU.then_some(volume::VOLUME_KERNEL_ID)
    }

    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the plan"));
        };
        let plan = load_plan(env.store(), plan)?;
        let (lattice, vp, dp) = plan_lattice(&plan)?;
        store_block(env, tiles_param(&input.params)?, |t| {
            integrate_tile(input, env, &plan, (&lattice, &vp, &dp), t)
        })
    }
}

/// The voxels of tile `t` (`pxc.surface.voxels`), encoded: one tile of a `c08.integrate` block.
fn integrate_tile(
    input: &TaskInput,
    env: &dyn TaskEnv,
    plan: &SurfacePlan,
    (lattice, vp, dp): (&Lattice, &VolumeParams, &DepthParams),
    t: [u32; 3],
) -> Result<Vec<u8>, TaskFailure> {
    let tile = the_tile(plan, t)?;
    if input.on_gpu() {
        // The maps first (level 0 only), then the device for the integration alone.
        let start = Instant::now();
        let maps = level_maps(env, plan, &tile.integrate, (lattice, vp, dp), t)?;
        let views: Vec<TileMap<'_>> = maps.iter().map(Level0::tile_map).collect();
        count_us(env, STAT_MAPS_US, start.elapsed());
        let (voxels, stats) = {
            // The maps packed and staged with the warm runner before the task holds the device:
            // the hold has their transfer, the passes and the downloads.
            let warm = env.gpu_runner()?;
            let start = Instant::now();
            let job = volume::Integration::new(&warm, lattice, vp, dp, t.map(u64::from))?;
            let staged = job.stage_all(&views, volume::BATCH_BYTES)?;
            count_us(env, STAT_STAGE_US, start.elapsed());
            let _device = env.gpu()?;
            let start = Instant::now();
            let out = job.integrate_staged(&views, staged, env.cancel())?;
            count_us(env, STAT_INTEGRATE_US, start.elapsed());
            out
        };
        count_us(env, STAT_GPU_MARKS_US, stats.marks.gpu_time());
        count_us(env, STAT_GPU_SUMS_US, stats.sums.gpu_time());
        count_us(env, STAT_GPU_FINISH_US, stats.finish.gpu_time());
        return encode_tile(env, || voxels.encode());
    }
    let mut acc = Accumulator::new(lattice, vp, t.map(u64::from));
    let cancel = cancelled(env);
    let (mut maps_time, mut integrate_time) = (Duration::ZERO, Duration::ZERO);
    let _integrate = tracing::info_span!("integrate", maps = tile.integrate.len()).entered();
    for i in &tile.integrate {
        env.check_cancel()?;
        let start = Instant::now();
        let map = load_level0(env.store(), plan, *i as usize, (lattice, vp, dp), t)?;
        let sm = map.samples(dp);
        let confidence = map.confidence(&sm);
        let view = View { map: &sm, confidence: &confidence };
        maps_time += start.elapsed();
        let start = Instant::now();
        acc.integrate(&view, lattice, vp, dp, &cancel).map_err(|_| TaskFailure::Cancelled)?;
        integrate_time += start.elapsed();
    }
    let start = Instant::now();
    let voxels = acc.finish(vp);
    count_us(env, STAT_MAPS_US, maps_time);
    count_us(env, STAT_INTEGRATE_US, integrate_time + start.elapsed());
    encode_tile(env, || voxels.encode())
}

impl TaskKind for ExtractTask {
    fn info(&self) -> KindInfo {
        tile_kind_info("c08.extract")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        SUPPORT_ON_GPU.then_some(support::SUPPORT_KERNEL_ID)
    }

    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan, blocks)) = input.inputs.split_first() else {
            return Err(wrong_input(
                "the inputs: the plan, then the voxels of the block and the blocks above it",
            ));
        };
        let plan = load_plan(env.store(), plan)?;
        let values = plan_lattice(&plan)?;
        let voxels = read_blocks(env.store(), blocks)?;
        let planned: BTreeSet<[u32; 3]> = plan.tiles.iter().map(|t| t.tile).collect();
        store_block(env, tiles_param(&input.params)?, |t| {
            // The voxels of the tile and of the planned tiles above it, in this order.
            let mut inputs = Vec::new();
            for n in tiles_above(t).filter(|n| planned.contains(n)) {
                inputs.push(*voxels.get(&n).ok_or_else(|| wrong_input("a block input lacks a tile"))?);
            }
            let (lattice, vp, dp) = &values;
            extract_tile(input, env, &plan, (lattice, vp, dp), t, &inputs)
        })
    }
}

/// Tile `t` and the tiles above it along each axis, in the order the extraction reads them.
fn tiles_above(t: [u32; 3]) -> impl Iterator<Item = [u32; 3]> {
    (0..8u32).map(move |d| [t[0] + (d & 1), t[1] + ((d >> 1) & 1), t[2] + ((d >> 2) & 1)])
}

/// The candidate patches of tile `t` (`pxc.surface.candidates`), encoded, from the voxels of the
/// tile and of the planned tiles above it: one tile of a `c08.extract` block.
fn extract_tile(
    input: &TaskInput,
    env: &dyn TaskEnv,
    plan: &SurfacePlan,
    (lattice, vp, dp): (&Lattice, &VolumeParams, &DepthParams),
    t: [u32; 3],
    voxels: &[ContentHash],
) -> Result<Vec<u8>, TaskFailure> {
    let tile = the_tile(plan, t)?;
    let mut field = Field::default();
    // The tile's own voxels by state (the tiles above are counted by their own extraction).
    let mut counts = VoxelCounts::default();
    for v in voxels {
        let bytes = env.store().get(v, &READ_BUDGET)?;
        let tile = VoxelTile::decode(v, &bytes).map_err(|e| wrong_input(e.to_string()))?;
        if (0..3).any(|a| tile.header.tile[a] != t[a] && tile.header.tile[a] != t[a] + 1) {
            return Err(wrong_input("a voxel input is not of the tile or a tile above it"));
        }
        if tile.header.tile == t {
            let (known, ambiguous) = (tile.header.known, tile.header.ambiguous);
            let unknown = (tile.states.len() as u64).saturating_sub(known + ambiguous);
            counts = VoxelCounts { known, unknown, ambiguous };
        }
        field.add(&tile).map_err(wrong_input)?;
    }
    let (lo, hi) = tile_voxels(lattice, vp, t.map(u64::from));
    let cells = [0, 1, 2].map(|a| hi[a].min(lattice.cubes[a]));
    let bound = [0, 1, 2].map(|a| (plan.volume.max[a] - plan.volume.min[a]) / lattice.cell);
    let cancel = cancelled(env);
    let start = Instant::now();
    let extracted = {
        let _extract = tracing::info_span!("extract").entered();
        extract(&field, lo, cells, bound, &cancel).map_err(|_| TaskFailure::Cancelled)?
    };
    count_us(env, STAT_EXTRACT_US, start.elapsed());
    let header = CandidatesHeader {
        frame: plan.frame,
        work_volume: plan.volume,
        resolution: lattice.cell,
        kernel: kernel_text(),
        params: plan.params.clone(),
        rejected: 0,
        voxels: Some(counts),
        pieces: None,
    };
    let candidates = if input.on_gpu() {
        let mut tally = |s: &[Option<PatchSamples>]| -> Result<Vec<Tally>, TaskFailure> {
            // The maps first (level 0 only), then the device for the votes alone.
            let start = Instant::now();
            let maps = level_maps(env, plan, &tile.support, (lattice, vp, dp), t)?;
            let images: Vec<TileMap<'_>> = maps.iter().map(Level0::tile_map).collect();
            count_us(env, STAT_MAPS_US, start.elapsed());
            // Staged before the hold, as the integration's.
            let warm = env.gpu_runner()?;
            let start = Instant::now();
            let staged = support::stage_all(&warm, lattice, lo, &images, dp, volume::BATCH_BYTES)?;
            count_us(env, STAT_STAGE_US, start.elapsed());
            let _device = env.gpu()?;
            let start = Instant::now();
            let p = support::PASS_PATCHES;
            let (tallies, stats) =
                support::tallies_staged(&warm, lattice, lo, s, &images, staged, p, env.cancel())?;
            count_us(env, STAT_SUPPORT_US, start.elapsed());
            count_us(env, STAT_GPU_SUPPORT_US, stats.gpu_time());
            Ok(tallies)
        };
        tile_candidates(&extracted, lattice, header, &mut tally)?
    } else {
        let store = env.store();
        let maps_time = std::cell::Cell::new(Duration::ZERO);
        let mut map_of = |k: usize| -> Result<Option<SampleMap>, TaskFailure> {
            let start = Instant::now();
            let map = load_level0(store, plan, tile.support[k] as usize, (lattice, vp, dp), t)?;
            let sm = map.samples(dp);
            maps_time.set(maps_time.get() + start.elapsed());
            Ok(Some(sm))
        };
        let start = Instant::now();
        let mut tally = |s: &[_]| cpu_tallies(s, lattice, tile.support.len(), &mut map_of, dp, &cancel);
        let candidates = tile_candidates(&extracted, lattice, header, &mut tally)?;
        count_us(env, STAT_MAPS_US, maps_time.get());
        count_us(env, STAT_SUPPORT_US, start.elapsed().saturating_sub(maps_time.get()));
        candidates
    };
    encode_tile(env, || candidates.encode())
}

/// Stored candidates, chunk by chunk side by side: each chunk is read, checked and decoded once
/// (a whole read checks every chunk, then the decode did it again, one chunk at a time: 18.8 s
/// of the selection's read of 61.7 M triangles on gopro-415, pxc-fwz8).
pub(super) fn read_candidates(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<Candidates, TaskFailure> {
    let head = store.head(name, &READ_BUDGET)?;
    parallaxcraft_artifact::surface::CANDIDATES_SCHEMA
        .check_head(&head)
        .map_err(|e| wrong_input(format!("{name}: {e}")))?;
    let chunks: Vec<Vec<u8>> = Candidates::CHUNKS
        .par_iter()
        .map(|id| store.chunk(name, &head, *id, &READ_BUDGET))
        .collect::<Result<_, _>>()?;
    Candidates::from_chunks(chunks).map_err(|e| wrong_input(e.to_string()))
}

/// Stored candidates read whole: candidates in pieces with their pieces joined (pxc-esm7).
pub fn read_whole_candidates(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<Candidates, TaskFailure> {
    pieces::read_whole(store, name)
}

/// What a task of kind `kind` (`c08.cubes`, `c08.solve`) counted that its plan estimated (its
/// parameter `estimate`): the samples of its cubes block, the leaves of its solve block's tree.
pub fn block_count(store: &dyn ArtifactStore, kind: &str, output: &ContentHash) -> Result<u64, TaskFailure> {
    blocks::block_count(store, kind, output)
}

/// The header of stored candidates (a bounded read).
fn candidates_header(store: &dyn ArtifactStore, name: &ContentHash) -> Result<CandidatesHeader, TaskFailure> {
    header_of(store, name, parallaxcraft_artifact::surface::CANDIDATES_KIND)
}

impl TaskKind for JoinTask {
    fn info(&self) -> KindInfo {
        tile_kind_info("c08.join")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan, blocks)) = input.inputs.split_first() else {
            return Err(wrong_input("the inputs: the plan, then the candidates of every block"));
        };
        let plan = load_plan(env.store(), plan)?;
        let parts = read_blocks(env.store(), blocks)?;
        if parts.len() != plan.tiles.len() {
            return Err(wrong_input("the join does not have the candidates of every planned tile"));
        }
        // The tiles in plan order.
        let mut tiles = Vec::with_capacity(parts.len());
        for t in &plan.tiles {
            env.check_cancel()?;
            let p =
                parts.get(&t.tile).ok_or_else(|| wrong_input("the join lacks the candidates of a tile"))?;
            tiles.push(read_candidates(env.store(), p)?);
        }
        let header = CandidatesHeader {
            frame: plan.frame,
            work_volume: plan.volume,
            resolution: plan.voxel,
            kernel: kernel_text(),
            params: plan.params.clone(),
            rejected: 0,
            // The join sums the tiles' counts.
            voxels: None,
            pieces: None,
        };
        let joined = join(header, &tiles)?;
        let (_, bytes) = joined.encode().map_err(|e| wrong_input(e.to_string()))?;
        put(env, &bytes)
    }
}

impl TaskKind for SelectTask {
    fn info(&self) -> KindInfo {
        KindInfo { version: SELECT_KIND_VERSION, ..kind_info("c08.select") }
    }

    /// The threshold that `auto` stands for: the settings of the stage key hold only the word.
    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        effective_threshold(settings).map(|t| super::method_values(&[("threshold", &t)])).unwrap_or_default()
    }

    /// The topology check and the detail reduction run on every CPU slot.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [candidates] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the candidate patches"));
        };
        let threshold = input
            .params
            .get(PARAM_THRESHOLD)
            .ok_or_else(|| wrong_input("no threshold"))
            .and_then(|t| ConfidenceThreshold::from_text(t).map_err(|e| wrong_input(e.to_string())))?;
        let tolerance = detail_tolerance(&input.params).map_err(wrong_input)?;
        let c = pieces::read_whole(env.store(), candidates)?;
        let start = Instant::now();
        let mut mesh = match tolerance {
            None => select(&c, threshold.get())?,
            Some(t) => {
                let cancel = env.cancel();
                let (mesh, report) =
                    select_detail(&c, threshold.get(), t, &|| cancel.load(Ordering::Relaxed))?;
                env.count(STAT_DETAIL_SOURCE_FACES, report.source_faces);
                env.count(STAT_DETAIL_FACES, report.faces);
                tracing::info!(?report, "c08 detail");
                mesh
            }
        };
        count_us(env, STAT_SELECT_US, start.elapsed());
        drop(c);
        mesh.needs = vec![*candidates];
        put_surface(env, mesh)
    }
}

/// The task parameter of a task's memory (from its inputs).
const PARAM_MEMORY: &str = "memory";
/// … and of the GPU memory of its GPU variant.
const PARAM_GPU_MEMORY: &str = "gpu_memory";
/// The memory of method D: a base, the layers of every map (depth and radius, and the sample map
/// of the maps being read), and the octree with its solve per valid sample (about one leaf per
/// two samples with its neighbour lists, votes and fields). At or above its task-own peak
/// (pxc-smko: runner peak less its start, mmap threshold pinned): phone-28 at depth 1/2 3.67 GiB
/// on the GPU and 3.44 on the CPU (declared 4.33, one task at a 5 GiB node), the checker board
/// 6.26 on the CPU (declared 7.21). It decides one task or blocks; the base is the join's
/// ([`blocks`]), so a small scene is one task wherever its blocks would fit.
const OCTREE_MEMORY_BASE: u64 = 512 << 20;
const OCTREE_MEMORY_PER_PIXEL: u64 = 9;
const OCTREE_MEMORY_PER_SAMPLE: u64 = 165;
/// The maps an octree task decodes at once.
const OCTREE_READS: usize = 8;

/// The time parts of method D (microseconds, the stage's stats).
pub const STAT_OCTREE_US: &str = "c08.octree.us";
pub const STAT_GPU_VOTES_US: &str = "c08.octree.gpu.votes.us";
pub const STAT_GPU_SOLVE_US: &str = "c08.octree.gpu.solve.us";

impl TaskKind for OctreeTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.octree")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    /// The votes and the solve on the GPU; the octree before them and the surface after them on
    /// the CPU without the device (plans/speed.md §S4 "C8 surface", "Method D").
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_surface::gpu::OCTREE_KERNEL_ID)
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_GPU_MEMORY)?.parse().ok()
    }

    /// The job packs the cells on the host; every device buffer of the votes and the solve is
    /// made and freed in `Job::run`, under the lease (pxc-7zr2).
    fn gpu_memory_under_lease(&self) -> bool {
        true
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        use rayon::prelude::*;
        let [plan] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the plan"));
        };
        let plan = load_plan(env.store(), plan)?;
        if !plan_is_octree(&plan)
            || plan.params.get("octree.kernel").map(String::as_str) != Some(OCTREE_KERNEL)
        {
            return Err(wrong_input("the plan was made by another method or kernel version"));
        }
        let dp = DepthParams::from_canonical(&plan.depth_params).map_err(wrong_input)?;
        let start = Instant::now();
        let mut images = Vec::with_capacity(plan.items.len());
        for chunk in plan.items.chunks(OCTREE_READS) {
            env.check_cancel()?;
            let read: Vec<DepthImage> = chunk
                .par_iter()
                .map(|it| {
                    let bytes = env.store().get(&it.map, &READ_BUDGET)?;
                    let full = DepthMap::decode(&it.map, &bytes)
                        .map_err(|e| wrong_input(format!("the map {}: {e}", it.map)))?;
                    if full.header.frame != plan.frame
                        || full.header.image != it.image
                        || full.header.work_volume != plan.volume
                    {
                        return Err(wrong_input(format!("the map {} is not the one the plan bound", it.map)));
                    }
                    let sm = SampleMap::of_level(&full, 0, &dp)
                        .ok_or_else(|| wrong_input(format!("the map {} has no level", it.map)))?;
                    Ok(DepthImage::of_samples(&sm))
                })
                .collect::<Result<_, TaskFailure>>()?;
            images.extend(read);
        }
        for ((m, owner), r) in images.iter_mut().zip(item_owners(&plan)?).zip(&plan.reach) {
            m.owner = owner;
            m.precision = r.precision;
        }
        count_us(env, STAT_MAPS_US, start.elapsed());
        let header = CandidatesHeader {
            frame: plan.frame,
            work_volume: plan.volume,
            resolution: plan.voxel,
            kernel: OCTREE_KERNEL.into(),
            params: plan.params.clone(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let cancel = || env.cancel().load(Ordering::Relaxed);
        let start = Instant::now();
        let (candidates, report) = {
            let _span = tracing::info_span!("octree", maps = images.len()).entered();
            let mut prepared = octree::Prepared::new(&images, header, &plan_octree_params(&plan), &cancel)?;
            let solved = if input.on_gpu() {
                // The cells packed for the device before the task holds it.
                let runner = env.gpu_runner()?;
                let job = gpu_octree::Job::new(&prepared, gpu_octree::CHUNK_CELLS)?;
                prepared.lap("pack");
                let device = env.gpu()?;
                prepared.lap("wait");
                let (solved, stats) = job.run(&runner, &prepared, None, env.cancel())?;
                drop(device);
                prepared.lap("device");
                count_us(env, STAT_GPU_VOTES_US, stats.votes.gpu_time());
                count_us(env, STAT_GPU_SOLVE_US, stats.solve.gpu_time());
                solved
            } else {
                prepared.solve(&cancel).map_err(|_| TaskFailure::Cancelled)?
            };
            prepared.surface(&solved, &cancel)?
        };
        count_us(env, STAT_OCTREE_US, start.elapsed());
        for (part, seconds) in &report.seconds {
            count_us(env, &format!("c08.octree.{part}.us"), Duration::from_secs_f64(*seconds));
        }
        tracing::info!(?report, "c08 octree");
        drop(images);
        let (_, bytes) = candidates.encode().map_err(|e| wrong_input(e.to_string()))?;
        put(env, &bytes)
    }
}

pub(crate) fn read_surface_mesh(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<SurfaceMesh, TaskFailure> {
    let mut read = store.open_container(name, &READ_BUDGET)?;
    let head = read.head().clone();
    SurfaceMesh::read(&head, |id| read.chunk(id, &READ_BUDGET).map_err(SurfaceRead::Store)).map_err(|e| {
        match e {
            SurfaceRead::Store(e) => e.into(),
            SurfaceRead::Surface(e) => wrong_input(e.to_string()),
        }
    })
}

/// Why a stored surface could not be read: its store, or what it holds.
enum SurfaceRead {
    Store(StoreError),
    Surface(SurfaceArtifactError),
}

impl From<SurfaceArtifactError> for SurfaceRead {
    fn from(e: SurfaceArtifactError) -> Self {
        Self::Surface(e)
    }
}

/// A stored surface of which a task takes the layers it needs, one at a time (pxc-29kb: the
/// colour tasks of a large surface held every layer beside its stored bytes).
struct Layers<'a> {
    header: SurfaceHeader,
    read: Box<dyn ContainerRead + 'a>,
}

impl<'a> Layers<'a> {
    fn open(store: &'a dyn ArtifactStore, name: &ContentHash) -> Result<Self, TaskFailure> {
        let mut read = store.open_container(name, &READ_BUDGET)?;
        let bad = |e: String| wrong_input(format!("the surface {name}: {e}"));
        surface::SURFACE_SCHEMA.check_head(read.head()).map_err(|e| bad(e.to_string()))?;
        let header = surface::header_of(&read.chunk(surface::HEADER_CHUNK, &READ_BUDGET)?)
            .map_err(|e| bad(e.to_string()))?;
        let count = |id| read.head().entry(id).map(|e| e.element_count);
        if count(surface::POSITIONS_CHUNK) != Some(header.vertices)
            || count(surface::FACES_CHUNK) != Some(header.faces)
        {
            return Err(bad("the header counts do not match the layers".into()));
        }
        Ok(Self { header, read })
    }

    fn positions(&mut self) -> Result<Vec<[f64; 3]>, TaskFailure> {
        Ok(surface::positions_of(&self.read.chunk(surface::POSITIONS_CHUNK, &READ_BUDGET)?))
    }

    /// The faces, each of vertices that the surface has.
    fn faces(&mut self) -> Result<Vec<[u32; 3]>, TaskFailure> {
        let faces = surface::faces_of(&self.read.chunk(surface::FACES_CHUNK, &READ_BUDGET)?);
        if faces.par_iter().any(|f| f.iter().any(|v| u64::from(*v) >= self.header.vertices)) {
            return Err(wrong_input("a face of the surface has an index out of range"));
        }
        Ok(faces)
    }
}

/// Stores a surface a layer at a time, each let go as it is stored ([`SurfaceMesh::into_chunks`]).
fn put_surface(env: &dyn TaskEnv, mesh: SurfaceMesh) -> Result<ContentHash, TaskFailure> {
    let (outline, chunks) = mesh.into_chunks().map_err(|e| wrong_input(e.to_string()))?;
    let mut out = env.store().create_container(env.scope(), outline)?;
    for chunk in chunks {
        out.chunk(chunk)?;
    }
    Ok(out.finish()?.name)
}

/// The header of a stored surface (a bounded read).
pub(crate) fn surface_header(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<SurfaceHeader, TaskFailure> {
    header_of(store, name, parallaxcraft_artifact::surface::SURFACE_KIND)
}

/// The JSON header (chunk 1) of a stored artifact of `kind`, without its arrays.
fn header_of<T: DeserializeOwned>(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    kind: &str,
) -> Result<T, TaskFailure> {
    let mut read = store.open_container(name, &READ_BUDGET)?;
    if read.head().kind() != kind {
        return Err(wrong_input(format!("{name} is a {}, not a {kind}", read.head().kind())));
    }
    let json = read.chunk(1, &READ_BUDGET)?;
    serde_json::from_slice(&json).map_err(|e| wrong_input(format!("the header of {name}: {e}")))
}

/// The cameras and photos of the colour pass, read from the store and the source roots.
struct Photos<'a> {
    env: &'a dyn TaskEnv,
    input: &'a TaskInput,
    cameras: &'a ColourCameras,
    /// The lens model of each image at full size, made when first asked.
    full: Vec<std::sync::OnceLock<Result<parallaxcraft_camera::Camera, String>>>,
}

impl<'a> Photos<'a> {
    fn new(env: &'a dyn TaskEnv, input: &'a TaskInput, cameras: &'a ColourCameras) -> Self {
        let full = cameras.cameras.iter().map(|_| std::sync::OnceLock::new()).collect();
        Self { env, input, cameras, full }
    }
}

/// The pyramid levels of a colour camera's photo that the colour pass samples ([`ColourSource::levels`]):
/// from the depth maps' level (the finest; a vertex is no finer than the depth samples it was
/// made from, dense §5.13 "Vertex colours") to the coarsest whose raster has a pixel a side.
pub(crate) fn colour_levels(camera: &PhysicalCamera, finest: u32) -> std::ops::RangeInclusive<u32> {
    let side = camera.width.min(camera.height).max(1);
    let coarsest = 31 - side.leading_zeros();
    finest..=coarsest.max(finest)
}

impl ColourSource for Photos<'_> {
    type Error = TaskFailure;

    fn images(&self) -> usize {
        self.cameras.cameras.len()
    }

    fn levels(&self, i: usize) -> std::ops::RangeInclusive<u32> {
        let finest = self.cameras.level;
        self.cameras.cameras.get(i).map_or(finest..=finest, |c| colour_levels(&c.camera, finest))
    }

    /// The lens model of any kind (a fisheye too, M5-07: the colours are read along the actual
    /// ray), at the level.
    fn view(&self, i: usize, level: u32) -> Result<(parallaxcraft_camera::Camera, Pose), TaskFailure> {
        let c = &self.cameras.cameras[i];
        let full = self.full[i].get_or_init(|| {
            parallaxcraft_mvs::view::level_model_camera(&c.camera, 0).map_err(|e| e.to_string())
        });
        let (w, h) = parallaxcraft_mvs::view::level_size(c.camera.width, c.camera.height, level);
        let camera = full.as_ref().map_err(|e| wrong_input(e.clone()))?;
        let camera = camera.at_level(level, w, h).map_err(|e| wrong_input(e.to_string()))?;
        Ok((camera, c.pose))
    }

    /// The task decodes the photo under the windows of all its levels once and converts only
    /// those parts to linear light, keeping nothing: the colour tasks never write the whole levels
    /// (pxc-118o: on gopro-415 a colour task wrote the whole level of 415 photos, 34 GB, to a
    /// cache that held 29, and waited on the disk; pxc-xycw: where the cache held them all, the
    /// first task wrote 61 GB with the decoded photos in 204 s, against 34 s for the window reads,
    /// and the later tasks read them no faster). The same pixels either way (pxc-ick6).
    fn photos(
        &self,
        i: usize,
        seen: &[(u32, WindowBounds)],
    ) -> Result<Option<Vec<ColourImage>>, TaskFailure> {
        let c = &self.cameras.cameras[i];
        let at = photo::locate(self.env, self.input, c.image.hash)?;
        let photo = at.pinned(c.image.hash, PHOTO_LIMIT);
        let size = (c.camera.width, c.camera.height);
        let windows: Vec<(u32, Window)> = seen
            .iter()
            .map(|(level, bounds)| {
                let (width, height) = parallaxcraft_mvs::view::level_size(size.0, size.1, *level);
                (*level, bounds.window(width, height, 0).unwrap_or(Window::full(width, height)))
            })
            .collect();
        let made = photo::linear_colour_windows(self.env, &photo, &DecodeLimits::default(), size, &windows);
        let rgbs = match made {
            Ok(Ok(rgbs)) => rgbs,
            Ok(Err(e)) => return Err(wrong_input(e)),
            Err(PhotoError::Failure(f)) => return Err(f),
            Err(PhotoError::Decode(_)) => return Ok(None),
        };
        let mut out = Vec::with_capacity(windows.len());
        for ((level, window), rgb) in windows.into_iter().zip(rgbs) {
            let (camera, pose) = self.view(i, level)?;
            let (width, height) = parallaxcraft_mvs::view::level_size(size.0, size.1, level);
            out.push(ColourImage { camera, pose, width, height, window, rgb });
        }
        Ok(Some(out))
    }

    fn cancelled(&self) -> bool {
        self.env.cancel().load(Ordering::Relaxed)
    }
}

/// The colour task's parameter: the photos it may hold at once, when fewer than
/// [`COLOUR_THREADS`] (the node's memory budget).
const PARAM_PHOTOS: &str = "photos";

fn photos_param(params: &BTreeMap<String, String>) -> u32 {
    params
        .get(PARAM_PHOTOS)
        .and_then(|t| t.parse::<u32>().ok())
        .map_or(COLOUR_THREADS, |n| n.clamp(1, COLOUR_THREADS))
}

fn range_param(params: &BTreeMap<String, String>, key: &str) -> Result<u64, TaskFailure> {
    params
        .get(key)
        .and_then(|t| t.parse::<u64>().ok())
        .ok_or_else(|| wrong_input(format!("no whole-number parameter {key}")))
}

/// Reads the colour cameras and checks that they are of the surface's orientation.
pub(crate) fn read_cameras(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    frame: &ContentRef,
) -> Result<ColourCameras, TaskFailure> {
    let cameras: ColourCameras = get_json(store, name, CAMERAS_KIND)?;
    if cameras.frame != *frame {
        return Err(TaskFailure::Error {
            code: "orientation_mismatch".into(),
            detail: "the colour cameras are not of the orientation the surface was made from".into(),
        });
    }
    Ok(cameras)
}

impl TaskKind for ColourTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c08.colour",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input", "orientation_mismatch"],
            variants: 1,
        }
    }

    /// No setting changes them: C9 plans this kind too, with its own settings.
    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        super::method_values(&[("colour", &ColourParams::default())])
    }

    /// [`COLOUR_THREADS`] CPU slots, or the photos it may hold at once ([`PARAM_PHOTOS`]): its
    /// photos are read and sampled in parallel.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let memory = self.memory(&[], params).unwrap_or(parallaxcraft_texture::gpu::MEMORY);
        vec![Resources { cpu: photos_param(params), memory, ..Resources::TASK_DEFAULT }]
    }

    /// From its inputs ([`colour_memory`]), on every variant.
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    /// The ray tests on the GPU (plans/speed.md §S4 "Vertex colours"): the same colours.
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_texture::gpu::KERNEL_ID)
    }

    /// It holds the device for its batches of ray tests only, about a third of its time.
    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    /// Its memory on the GPU variant: the CPU variant's with the device's
    /// ([`COLOUR_DEVICE_MEMORY`]), which the plan leaves room for on a node with a GPU.
    fn gpu_host_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        self.memory(&[], params).map(|m| m.saturating_add(COLOUR_DEVICE_MEMORY))
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [geometry, cameras] = input.inputs.as_slice() else {
            return Err(wrong_input("two inputs: the surface geometry and the colour cameras"));
        };
        let _colour = tracing::info_span!("colour", gpu = input.on_gpu()).entered();
        let mut mesh = Layers::open(env.store(), geometry)?;
        let cameras = read_cameras(env.store(), cameras, &mesh.header.frame)?;
        let (first, count) = (range_param(&input.params, "first")?, range_param(&input.params, "count")?);
        if first.checked_add(count).is_none_or(|end| end > mesh.header.vertices) {
            return Err(wrong_input("the vertex range is outside the surface"));
        }
        let params = ColourParams::default();
        let res = mesh.header.resolution;
        // The index takes the surface over: it holds the only copy (pxc-vy2k).
        let positions = mesh.positions()?.into_iter().map(Vector3::from).collect();
        let faces = mesh.faces()?;
        drop(mesh);
        let hiding =
            HidingIndex::of(positions, faces, params.border_cells * res, |p, t| photo::index_tree(env, p, t))
                .map_err(|e| wrong_input(format!("the surface cannot be indexed: {e}")))?;
        let range = first as usize..(first + count) as usize;
        let (positions, faces) = hiding.surface();
        let vertices = RangeVertices::new(positions, faces, range.clone());
        let source = Photos::new(env, input, &cameras);
        // The GPU variant: the index of this task on the device (once per task; the scratch
        // cache keeps its tree), the ray tests there, the close ones and the rest on the CPU.
        // The colours, and so the bytes of the range, are those of the CPU variant; the share of
        // the queries that the CPU decided goes to the task's statistics (the run report). The
        // device is held for each batch of ray tests only ([`HeldTaps`]): the photo reads and the
        // sums between them, most of the pass, run beside the other GPU tasks' device work
        // (plans/speed.md §S3 "Who holds the GPU when"; pxc-b8p8).
        let runner = if input.on_gpu() { Some(env.gpu_runner()?) } else { None };
        let device = match &runner {
            Some(r) => Some(GpuRays::new(r, hiding.index(), PASS_QUERIES, env.cancel())?),
            None => None,
        };
        // The texel rays of the images of a shared camera are made and decided on the device
        // (parallaxcraft_texture::taps; pxc-q4vb), with the same colours.
        let held = device.as_ref().map(|d| HeldRays::new(d, env));
        let taps = held.as_ref().map(|h| HeldTaps::new(h, hiding.first_fin()));
        let rays = taps.as_ref().map_or(Rays::Cpu, |t| Rays::Taps(t));
        // At most the photos its memory holds at once, also on the GPU variant (whose pool is the
        // kernel's CPU slots): the colours are summed in image order, so they are the same.
        let photos = photos_param(&input.params) as usize;
        let pool = (photos < rayon::current_num_threads())
            .then(|| rayon::ThreadPoolBuilder::new().num_threads(photos).build())
            .transpose()
            .map_err(|e| TaskFailure::Resource(format!("the colour task's photo threads: {e}")))?;
        let observed = || observe(&hiding, vertices, res, &params, &source, rays);
        let seen = match pool.as_ref() {
            Some(p) => p.install(observed),
            None => observed(),
        };
        let seen = match seen {
            Ok(s) => s,
            Err(ColourError::Source(e)) => return Err(e),
            Err(ColourError::Cancelled) => return Err(TaskFailure::Cancelled),
            Err(ColourError::Gpu(e)) => {
                return Err(held.as_ref().and_then(HeldRays::failure).unwrap_or_else(|| e.into()));
            }
        };
        // Every query of a CPU attempt is decided on the CPU; of a GPU attempt, the close ones and
        // those of the batches that the device was held for.
        let (cpu_batches, cpu_queries) = held.as_ref().map_or((0, 0), HeldRays::on_cpu);
        let cpu_decided = device.as_ref().map_or(seen.ray_queries, |d| d.counts().close + cpu_queries);
        if cpu_batches > 0 {
            env.count(STAT_DEVICE_HELD_BATCHES, cpu_batches);
        }
        drop(taps);
        drop(held);
        drop(device);
        drop(runner);
        let colours = VertexColours {
            header: ColoursHeader {
                surface: *geometry,
                first,
                count,
                kernel: COLOUR_KERNEL.into(),
                params: params.canonical(),
                images: seen.images,
                undecodable: seen.undecodable,
            },
            colours: seen.colours.iter().map(|c| c.map_or([0, 0, 0], to_srgb)).collect(),
            observed: seen.colours.iter().map(Option::is_some).collect(),
        };
        let (_, bytes) = colours.encode().map_err(|e| wrong_input(e.to_string()))?;
        let stored = put(env, &bytes)?;
        env.count(STAT_RAY_QUERIES, seen.ray_queries);
        env.count(STAT_RAY_CPU_DECIDED, cpu_decided);
        // The candidate images of the range (dense §5.13 "Visibility budget"), and the samples
        // taken at each pyramid level (the level that fits each vertex's footprint).
        env.count(STAT_COLOUR_CANDIDATES, seen.candidates);
        for (level, n) in &seen.levels {
            env.count(&format!("{STAT_COLOUR_LEVEL_SAMPLES}{level}"), *n);
        }
        // The busy time of the steps, summed over the threads (pxc-oj58).
        for (step, ms) in seen.busy.millis() {
            env.count(&format!("colour.busy_ms.{step}"), ms);
        }
        Ok(stored)
    }
}

impl TaskKind for FinishTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.finish")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [geometry, cameras, ranges @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the inputs: the geometry, the colour cameras, then every vertex range"));
        };
        let mut mesh = Layers::open(env.store(), geometry)?;
        let cameras = read_cameras(env.store(), cameras, &mesh.header.frame)?;
        let vertices = usize::try_from(mesh.header.vertices).unwrap_or(usize::MAX);
        let mut stored: Vec<Option<[u8; 3]>> = Vec::with_capacity(vertices);
        let mut undecodable = 0u64;
        for r in ranges {
            let bytes = env.store().get(r, &READ_BUDGET)?;
            let c = VertexColours::decode(r, &bytes).map_err(|e| wrong_input(e.to_string()))?;
            if c.header.surface != *geometry || c.header.first != stored.len() as u64 {
                return Err(wrong_input("the colour ranges are not of this surface in order"));
            }
            undecodable = undecodable.max(c.header.undecodable);
            stored.extend(c.colours.iter().zip(&c.observed).map(|(c, o)| o.then_some(*c)));
        }
        if stored.len() != vertices {
            return Err(wrong_input("the colour ranges do not cover the surface"));
        }
        let done = finish(&mesh.positions()?, &mesh.faces()?, &stored);
        // The write holds a stored chunk of the surface at a time: let go first of what only the
        // colours needed (pxc-hxps).
        drop(stored);
        let observed = done.observed.iter().filter(|o| **o).count() as u64;
        let Layers { mut header, mut read } = mesh;
        header.colour = Some(ColourInfo {
            space: "sRGB (IEC 61966-2-1), 8 bit; averaged in linear light".into(),
            kernel: COLOUR_KERNEL.into(),
            neutral: NEUTRAL,
            observed,
            not_observed: header.vertices - observed,
            not_observed_area: done.not_observed_area,
            images: cameras.cameras.len() as u64,
            undecodable: cameras.undecodable.len() as u64 + undecodable,
        });
        env.count(STAT_WORK_FACES, header.faces);
        // The geometry has the same bytes with the colours: its chunks go over as they are stored,
        // never decoded beside each other (pxc-29kb).
        let bad = |e: SurfaceArtifactError| wrong_input(e.to_string());
        let references = read.chunk(REFERENCES_CHUNK, &READ_BUDGET)?;
        let needs = surface::needs_of(read.head(), &references).map_err(bad)?;
        let outline = surface::outline(&needs, true).map_err(bad)?;
        let mut out = env.store().create_container(env.scope(), outline)?;
        out.chunk(surface::header_chunk(&header).map_err(bad)?)?;
        for id in surface::GEOMETRY_CHUNKS {
            env.check_cancel()?;
            out.stored(read.stored(id, &READ_BUDGET)?)?;
        }
        out.chunk(surface::colours_chunk(&done.colours))?;
        out.chunk(surface::observed_chunk(&done.observed))?;
        Ok(out.finish()?.name)
    }
}

/// A surface product as its readers get it (C9, C10, C13, the viewer): the canonical content,
/// the coloured surface, and the payloads by role.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceProduct {
    pub content: ProductContent,
    pub surface: SurfaceMesh,
    pub surface_hash: ContentHash,
    /// The candidate patches a threshold change selects again from; a height field has none.
    pub candidates: Option<ContentHash>,
    /// The colour cameras artifact (the orientation the surface was made from).
    pub cameras_hash: ContentHash,
    pub cameras: ColourCameras,
}

pub(crate) fn role(content: &ProductContent, role: &str) -> Result<ContentHash, TaskFailure> {
    content
        .payloads
        .iter()
        .find(|p| p.role == role)
        .map(|p| p.hash)
        .ok_or_else(|| wrong_input(format!("the surface product has no {role} payload")))
}

/// Reads a surface product: its content, the coloured surface (checked), and its payloads.
pub fn read_surface(store: &dyn ArtifactStore, header: &ContentHash) -> Result<SurfaceProduct, TaskFailure> {
    let content = product(store, header)?;
    if content.product != PRODUCT {
        return Err(wrong_input(format!("{header} is a {}, not a {PRODUCT}", content.product)));
    }
    let surface_hash = role(&content, ROLE_SURFACE)?;
    let surface = read_surface_mesh(store, &surface_hash)?;
    let cameras_hash = role(&content, ROLE_CAMERAS)?;
    let cameras = read_cameras(store, &cameras_hash, &surface.header.frame)?;
    Ok(SurfaceProduct {
        candidates: match surface.header.height_field {
            Some(_) => None,
            None => Some(role(&content, ROLE_CANDIDATES)?),
        },
        content,
        surface,
        surface_hash,
        cameras_hash,
        cameras,
    })
}

/// The header of the coloured surface of a surface product (bounded reads: the product content
/// and the surface header, not the mesh): what a product row states.
pub fn read_surface_header(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<SurfaceHeader, TaskFailure> {
    let content = product(store, header)?;
    if content.product != PRODUCT {
        return Err(wrong_input(format!("{header} is a {}, not a {PRODUCT}", content.product)));
    }
    surface_header(store, &role(&content, ROLE_SURFACE)?)
}

/// The coloured surface of a surface product, checked, without its colour cameras: what a
/// viewer draws.
pub fn read_surface_geometry(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<SurfaceMesh, TaskFailure> {
    let content = product(store, header)?;
    if content.product != PRODUCT {
        return Err(wrong_input(format!("{header} is a {}, not a {PRODUCT}", content.product)));
    }
    read_surface_mesh(store, &role(&content, ROLE_SURFACE)?)
}

/// The stored candidates of the current surface that a threshold change can select again.
#[derive(Clone, Copy, Debug)]
struct Reuse {
    plan: ContentHash,
    candidates: ContentHash,
    cameras: ContentHash,
}

/// The current surface of this depth product with the same computation inputs, whose
/// candidates are stored; None in every other case (the normal path runs).
fn reusable(
    inputs: &StageInputs<'_>,
    depth: &ContentHash,
    params: &BTreeMap<String, String>,
) -> Option<Reuse> {
    let current = inputs.current?;
    let content = product(inputs.store, &current).ok()?;
    if content.product != PRODUCT {
        return None;
    }
    let (plan, candidates, cameras) = (
        role(&content, ROLE_PLAN).ok()?,
        role(&content, ROLE_CANDIDATES).ok()?,
        role(&content, ROLE_CAMERAS).ok()?,
    );
    let PlanOutcome::Plan(p) = get_json::<PlanOutcome>(inputs.store, &plan, PLAN_KIND).ok()? else {
        return None;
    };
    let (partial, component) = step_params(params).ok()?;
    let octree = octree_method(params).ok()?;
    let specks = specks_on(params).ok()?;
    if p.depth != *depth || p.params != candidate_params(partial, component, octree, specks) {
        return None;
    }
    inputs.store.head(&candidates, &READ_BUDGET).ok()?;
    Some(Reuse { plan, candidates, cameras })
}

/// The step parameters that the plan task reads, from the stage settings.
fn plan_params(settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    [PARAM_PARTIAL, PARAM_COMPONENT, PARAM_METHOD, PARAM_SPECKS]
        .iter()
        .filter_map(|k| settings.get(*k).map(|v| ((*k).to_string(), v.clone())))
        .collect()
}

fn output_of(inputs: &StageInputs<'_>, name: &str) -> Result<ContentHash, StageError> {
    inputs
        .tasks
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| t.output)
        .ok_or_else(|| StageError::Invalid(format!("the {name} task has no output")))
}

/// The selection at `threshold` with the detail setting `detail` (canonical text, so a changed
/// default is another task).
fn select_task(
    store: &dyn ArtifactStore,
    threshold: u8,
    detail: &str,
    candidates: ContentHash,
) -> Result<PlannedTask, StageError> {
    let memory = select_memory(pieces::whole_bytes(store, &candidates)?);
    Ok(PlannedTask {
        name: "select".into(),
        kind: &SELECT,
        items: vec![],
        item_specs: vec![],
        inputs: vec![candidates],
        after: vec![],
        after_items: vec![],
        params: [
            (PARAM_THRESHOLD.to_string(), threshold.to_string()),
            (PARAM_DETAIL.to_string(), detail.to_string()),
            (PARAM_MEMORY.to_string(), memory.to_string()),
        ]
        .into(),
    })
}

/// The bytes of an artifact's chunks once unpacked: what a task that decodes it holds.
pub(crate) fn unpacked(store: &dyn ArtifactStore, name: &ContentHash) -> Result<u64, StageError> {
    let head = store.head(name, &READ_BUDGET).map_err(|e| StageError::Invalid(format!("{name}: {e}")))?;
    Ok(head.entries().iter().map(|e| e.unpacked_len).sum())
}

// The memory of the tasks that read a whole surface (bytes): a base, and per unpacked byte of
// the artifact they read (the selection: the candidates, its surface and the detail reduction;
// the finish: the surface, its colours and the coloured copy). At or above their task-own peaks
// (pxc-smko): the selection 1.77 GiB on phone-28 (declared 2.17) and 1.91 on the checker board
// (2.32); the finish 0.31-0.32 GiB on both (0.48), and 2.44 on gopro-415 (pxc-esm7, 2.85).
const SELECT_MEMORY_BASE: u64 = 512 << 20;
const SELECT_MEMORY_PER_BYTE: u64 = 5;

/// The memory of one selection task over candidates of `bytes` unpacked.
fn select_memory(bytes: u64) -> u64 {
    SELECT_MEMORY_BASE + SELECT_MEMORY_PER_BYTE * bytes
}
/// The finish: a base and per two unpacked bytes of the surface, of which it holds the positions
/// and the faces while it makes the colours (0.35 GiB of surface on gopro-415, in a fresh runner:
/// 1.57 GiB at first, pxc-hxps; 0.93 once the encode let go of each layer as it was coded,
/// pxc-pi5n; 0.47 once a layer was read, coded and written at a time and the others copied as they
/// are stored, pxc-29kb, against 0.59 declared). The colours' neighbour lists take at most 8 bytes
/// a face and 8 a vertex, whichever vertices no image saw: by the sizes of its arrays, the finish
/// holds 1.3 a byte of surface with the longest lists.
const FINISH_MEMORY_BASE: u64 = 64 << 20;
const FINISH_MEMORY_PER_TWO_BYTES: u64 = 3;
/// The bytes C8 publishes per valid depth sample with method D in one task, and in blocks (their
/// cubes, fields and parts too); pxc-jltt, at or above the measured: phone-28 23.6 and 49.7, the
/// checker board 17.4.
pub const STORAGE_PER_SAMPLE: u64 = 32;
pub const BLOCKED_STORAGE_PER_SAMPLE: u64 = 64;

/// The colour round of a surface geometry: one `c08.colour` task per range of at most
/// [`COLOUR_CHUNK`] vertices (the fewest ranges of equal sizes whose task fits the node with one
/// photo at once, [`ColourMemory`]), then `c08.finish` (`finish` names the coloured surface). C9
/// plans the same round on its decimated geometry.
pub(crate) fn colour_tasks(
    store: &dyn ArtifactStore,
    geometry: ContentHash,
    cameras: ContentHash,
    surface: &SurfaceHeader,
    node: &Resources,
) -> Result<Vec<PlannedTask>, StageError> {
    let read = get_json::<ColourCameras>(store, &cameras, CAMERAS_KIND)?;
    let model = ColourMemory::new(&read, surface, node);
    // On a node with a GPU the colour task's GPU variant reserves the device's memory too.
    let device = if node.gpu_memory == 0 { 0 } else { COLOUR_DEVICE_MEMORY };
    let budget = blocks::Budget::of(node).memory.saturating_sub(device);
    let vertices = surface.vertices;
    // The fewest ranges, more while a task does not fit with one photo at once (each photo
    // being sampled holds what it sees of its range).
    let mut ranges = vertices.div_ceil(COLOUR_CHUNK).max(1);
    let size = loop {
        let size = vertices.div_ceil(ranges);
        if size <= 1 || model.of(size, 1) <= budget {
            break size;
        }
        ranges *= 2;
    };
    let (memory, photos) = model.fit(size, budget);
    let memory = memory.to_string();
    let mut tasks = Vec::new();
    let mut first = 0u64;
    while first < vertices {
        let count = size.min(vertices - first);
        tasks.push(PlannedTask {
            name: format!("colour-{}", tasks.len()),
            kind: &COLOUR,
            items: vec![format!("vertices-{first}")],
            item_specs: vec![],
            inputs: vec![geometry, cameras],
            after: vec![],
            after_items: vec![],
            params: [
                ("first".to_string(), first.to_string()),
                ("count".to_string(), count.to_string()),
                (PARAM_MEMORY.to_string(), memory.clone()),
            ]
            .into_iter()
            .chain(photos.map(|n| (PARAM_PHOTOS.to_string(), n.to_string())))
            .collect(),
        });
        first += count;
    }
    let after = tasks.iter().map(|t| t.name.clone()).collect();
    tasks.push(PlannedTask {
        name: "finish".into(),
        kind: &FINISH,
        items: vec![],
        item_specs: vec![],
        inputs: vec![geometry, cameras],
        after,
        after_items: vec![],
        params: [(
            PARAM_MEMORY.to_string(),
            (FINISH_MEMORY_BASE + FINISH_MEMORY_PER_TWO_BYTES * unpacked(store, &geometry)? / 2).to_string(),
        )]
        .into(),
    });
    Ok(tasks)
}

// The memory of a colour task (bytes): a base; the index of the surface and its fins, held through
// the pass, and what its build holds beside it (`SurfaceIndex::memory`); the range's vertices in
// their spatial order (vertex, position, normal, spacing, first face: 64 bytes) with their sums
// (32); and per photo at once its decoded pixels (per photo pixel, with the file) while it is
// reduced, its linear colour at the levels its vertices take (per pixel of those levels), and the
// vertices of the range it sees with their samples, those of the images done ahead of the sums
// too (`parallaxcraft_texture::colour::observe`): these grow with the range and with the photos.
// pxc-29kb, gopro-415's surface of 6.2 M vertices and 12.4 M faces on the CPU, in fresh runners
// with a runner's allocator settings, GiB at the peak and declared:
//   6 M vertices, 8 photos at once, the whole task: 5.16, 5.60;
//   the first 11 minutes of tasks: 6 M and 16 photos 8.41, 9.64; 6 M and 4: 3.23, 3.58;
//   the first 4: 6 M and 2: 2.13, 2.58; 2 M and 8: 3.17, 4.17; 1 M and 2: 1.38, 1.79;
//   while the index is made: 0.71, 0.85.
// The rule before (280 bytes a range vertex and 4 for each photo at once, fitted by pxc-hxps on 10
// to 16 photos before a photo gave more than one level) declared 5.20 and 7.80 for the first two,
// and more than these for few photos, which are all that a small node holds.
const COLOUR_MEMORY_BASE: u64 = 256 << 20;
const COLOUR_BYTES_PER_RANGE_VERTEX: u64 = 96;
const COLOUR_BYTES_PER_PHOTO_PIXEL: u64 = 4;
const COLOUR_BYTES_PER_LEVEL_PIXEL: u64 = 24;
const COLOUR_PHOTO_BYTES_PER_RANGE_VERTEX: u64 = 36;
/// The colour task's GPU variant beyond its model, in a fresh device runner: the device, the
/// surface's index uploaded and the rays' staging (pxc-hxps, gopro-415's 6.4 M vertices on 16
/// threads: 7.55 GiB against 6.59 on the CPU).
const COLOUR_DEVICE_MEMORY: u64 = 1 << 30;
/// The statistic of the ray batches of the colour tasks answered on the CPU because another task
/// held the device longer than a batch waits for it ([`HeldRays`]).
const STAT_DEVICE_HELD_BATCHES: &str = "colour.batches_on_cpu";

/// The memory of colour tasks of a surface with these cameras ([`Self::of`]).
struct ColourMemory {
    /// The index of the surface and its fins, and what its build holds beside it.
    index: u64,
    build: u64,
    /// The largest photo's memory while it is sampled, and the ray tables of the cameras the
    /// images share (pxc-he26, [`ray_tables_memory`]).
    photo: u64,
    tables: u64,
    /// The photos a task reads at once with all of its threads: at most the node's slots, the
    /// threads a task is granted (pxc-hxps: gopro-415 at a 10 GiB node declared 26 photos at
    /// once and sampled 16, on the node's 16 slots).
    threads: u64,
}

impl ColourMemory {
    fn new(cameras: &ColourCameras, surface: &SurfaceHeader, node: &Resources) -> Self {
        // Two fins with two corners of their own at each open edge.
        let fins = 2 * surface.topology.boundary_edges;
        let (index, build) = SurfaceIndex::memory(surface.vertices + fins, surface.faces + fins);
        // The photo, and its levels from the finest that the pass may read: each vertex takes one
        // of them, so the windows of an image hold at most the pixels of all its level rasters.
        let photo = cameras
            .cameras
            .iter()
            .map(|c| {
                let levels: u64 = colour_levels(&c.camera, cameras.level)
                    .map(|l| {
                        let (w, h) = parallaxcraft_mvs::view::level_size(c.camera.width, c.camera.height, l);
                        u64::from(w) * u64::from(h)
                    })
                    .sum();
                COLOUR_BYTES_PER_PHOTO_PIXEL * u64::from(c.camera.width) * u64::from(c.camera.height)
                    + COLOUR_BYTES_PER_LEVEL_PIXEL * levels
            })
            .max()
            .unwrap_or(0);
        let threads = u64::from(COLOUR_THREADS.min(node.cpu.max(1))).min(cameras.cameras.len() as u64).max(1);
        Self { index, build, photo, tables: ray_tables_memory(cameras), threads }
    }

    /// A task of `range` vertices with `photos` photos at once: the larger of the surface while
    /// its index is made and of the pass.
    fn of(&self, range: u64, photos: u64) -> u64 {
        let pass = COLOUR_BYTES_PER_RANGE_VERTEX * range
            + self.tables
            + photos * (self.photo + COLOUR_PHOTO_BYTES_PER_RANGE_VERTEX * range);
        COLOUR_MEMORY_BASE + self.index + self.build.max(pass)
    }

    /// A task of `range` vertices in `budget`: its memory, and the photos it may hold at once
    /// when fewer than its threads fit (pxc-esm7; at least one).
    fn fit(&self, range: u64, budget: u64) -> (u64, Option<u32>) {
        if self.of(range, self.threads) <= budget {
            return (self.of(range, self.threads), None);
        }
        let photos = (1..self.threads).rev().find(|n| self.of(range, *n) <= budget).unwrap_or(1);
        (self.of(range, photos), Some(photos as u32))
    }
}

/// The ray tables of the cameras that the colour pass's images share, at each level the pass may
/// read, every block filled (`parallaxcraft_texture::colour::shared_cameras`, the same rule as
/// the pass): a physical camera gives the same level cameras to each of its images.
fn ray_tables_memory(cameras: &ColourCameras) -> u64 {
    let mut chains: BTreeMap<String, Option<Chain>> = BTreeMap::new();
    let views: Vec<Option<Chain>> = cameras
        .cameras
        .iter()
        .map(|c| {
            chains
                .entry(format!("{:?}", c.camera))
                .or_insert_with(|| {
                    let full = parallaxcraft_mvs::view::level_model_camera(&c.camera, 0).ok()?;
                    let levels = colour_levels(&c.camera, cameras.level);
                    let fine = *levels.start();
                    let cameras: Option<Vec<_>> = levels
                        .map(|l| {
                            let (w, h) =
                                parallaxcraft_mvs::view::level_size(c.camera.width, c.camera.height, l);
                            full.at_level(l, w, h).ok()
                        })
                        .collect();
                    cameras.map(|cameras| Chain { fine, cameras })
                })
                .clone()
        })
        .collect();
    let (_, shared) = parallaxcraft_texture::colour::shared_cameras(&views);
    shared.iter().flat_map(|c| &c.cameras).map(parallaxcraft_texture::colour::ray_table_bytes).sum()
}

/// The checks of a surface against its plan before publication: coloured, or with no colour
/// at all when the step's colours are off.
fn check_surface(
    plan: &SurfacePlan,
    surface: &SurfaceMesh,
    candidates: &ContentHash,
    colours: bool,
) -> Result<(), String> {
    if surface.header.frame != plan.frame || surface.header.work_volume != plan.volume {
        return Err("the surface is not in the frame and work volume of its plan".into());
    }
    match (colours, surface.colours.is_some() && surface.header.colour.is_some()) {
        (true, false) => return Err("the surface has no colours".into()),
        (false, true) => return Err("the surface has colours, and the step's colours are off".into()),
        _ => {}
    }
    if surface.needs != [*candidates] {
        return Err("the surface does not reference its candidate patches".into());
    }
    let lattice = Lattice::new(plan.volume, plan.voxel, u64::MAX).map_err(|e| e.to_string())?;
    let bound = [0, 1, 2].map(|a| (plan.volume.max[a] - plan.volume.min[a]) / plan.voxel);
    for p in &surface.positions {
        let g = lattice.to_lattice(&Vector3::from(*p));
        if (0..3).any(|a| g[a] < -CONTAINMENT_TOLERANCE || g[a] > bound[a] + CONTAINMENT_TOLERANCE) {
            return Err(format!("a vertex {p:?} is outside the work volume"));
        }
    }
    Ok(())
}

/// The C8 package.
#[derive(Debug)]
pub struct SurfacePackage;

pub static STAGE: SurfacePackage = SurfacePackage;

impl StagePackage for SurfacePackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    /// Method D, from its smallest parts (pxc-hxps): the base of the plan task and of a piece
    /// ([`blocks::BASE`]), and a colour task with one photo at once, the largest (a range reads
    /// every photo that sees it), decoded and at the depth level ([`ColourMemory`]). Its blocks
    /// read windows of the maps, as small as a block; what the kinds of the whole surface hold
    /// follows the surface, which no stage before knows. Method A declares nothing before its
    /// plan (pxc-82zw).
    fn least_memory(&self, settings: &BTreeMap<String, String>, known: &KnownSizes) -> Option<u64> {
        if crate::info::height_field(settings) || !octree_method(settings).ok()? {
            return None;
        }
        let (w, h) = known.largest_photo?;
        let level = known.map_pixels(known.largest_photo)?;
        let photo =
            COLOUR_BYTES_PER_PHOTO_PIXEL * u64::from(w) * u64::from(h) + COLOUR_BYTES_PER_LEVEL_PIXEL * level;
        Some(blocks::BASE.max(COLOUR_MEMORY_BASE + photo))
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        if crate::info::height_field(inputs.settings) {
            return height::plan(inputs);
        }
        if reads_a_stub(inputs)? {
            return STUB.plan(inputs);
        }
        let depth = depth_of(inputs)?;
        let threshold = effective_threshold(inputs.settings).map_err(StageError::Invalid)?;
        let colours = colours_on(inputs.settings).map_err(StageError::Invalid)?;
        let detail = detail_text(inputs.settings).map_err(StageError::Invalid)?;
        let params = plan_params(inputs.settings);
        let names: BTreeSet<&str> = inputs.tasks.iter().map(|t| t.name.as_str()).collect();
        // Round 1: the plan task, or the selection of the current candidates.
        if names.is_empty() {
            if let Some(r) = reusable(inputs, &depth, &params) {
                return Ok(Planned {
                    tasks: pieces::round(inputs, &names, threshold, &detail, r.candidates)?,
                    complete: false,
                });
            }
            let plan = PlannedTask {
                name: "plan".into(),
                kind: &PLAN,
                items: vec![],
                item_specs: vec![],
                inputs: vec![depth],
                after: vec![],
                after_items: vec![],
                params,
            };
            return Ok(Planned { tasks: vec![plan], complete: false });
        }
        // Round 3: the colours of the selected geometry (none with the colours off).
        if names.contains("select") {
            if !colours {
                return Ok(Planned { tasks: vec![], complete: true });
            }
            let cameras = if names.contains("plan") {
                load_plan(inputs.store, &output_of(inputs, "plan")?)?.cameras
            } else {
                reusable(inputs, &depth, &params)
                    .ok_or_else(|| StageError::Invalid("the reused surface is no longer current".into()))?
                    .cameras
            };
            let geometry = output_of(inputs, "select")?;
            let header = surface_header(inputs.store, &geometry)?;
            if header.faces == 0 {
                return Ok(Planned { tasks: vec![], complete: true });
            }
            return Ok(Planned {
                tasks: colour_tasks(inputs.store, geometry, cameras, &header, &inputs.budget)?,
                complete: true,
            });
        }
        // The selection of reused candidates in pieces, round by round.
        if !names.contains("plan") {
            let r = reusable(inputs, &depth, &params)
                .ok_or_else(|| StageError::Invalid("the reused surface is no longer current".into()))?;
            return Ok(Planned {
                tasks: pieces::round(inputs, &names, threshold, &detail, r.candidates)?,
                complete: false,
            });
        }
        // Round 2: the tiles, the join, and the selection.
        let plan_out = output_of(inputs, "plan")?;
        let plan = match get_json::<PlanOutcome>(inputs.store, &plan_out, PLAN_KIND)? {
            PlanOutcome::Plan(p) => p,
            // A request the lattice cannot reach pauses the job with what is possible and the
            // offers, each a new request (plans/plan.md §3.5, dense §5.11); any other refusal
            // ends the stage with no valid solution (`assemble`).
            PlanOutcome::Refused { code, detail } if code == TOO_LARGE => {
                return Err(StageError::SmallerProblem(format!(
                    "the mesh step cannot reach the resolution its depth samples ask for: {detail}"
                )));
            }
            PlanOutcome::Refused { .. } => return Ok(Planned { tasks: vec![], complete: true }),
        };
        if plan_is_octree(&plan) {
            // Past the node's budget, method D in blocks (pxc-jltt; [`blocks`]).
            // The selection, once the candidates are there: its memory from their size.
            if let Some(made) = ["octree", "dual"].iter().find(|n| names.contains(**n)) {
                let candidates = output_of(inputs, made)?;
                return Ok(Planned {
                    tasks: pieces::round(inputs, &names, threshold, &detail, candidates)?,
                    complete: false,
                });
            }
            let budget = blocks::Budget::of(&inputs.budget);
            if names.iter().any(|n| n.starts_with("mesh-")) {
                return Ok(Planned {
                    tasks: dual_parts::round(inputs, &names, plan_out, budget)?,
                    complete: false,
                });
            }
            if names.iter().any(|n| n.starts_with("cubes-")) {
                let tasks = blocks::plan_solves(inputs, &plan, plan_out, budget)?;
                return Ok(Planned { tasks, complete: false });
            }
            if !budget.holds(plan.memory, plan.gpu_memory) {
                let tasks = blocks::plan_cubes(&plan, plan_out, budget, &inputs.budget)
                    .map_err(StageError::Invalid)?;
                return Ok(Planned { tasks, complete: false });
            }
            let octree = PlannedTask {
                name: "octree".into(),
                kind: &OCTREE,
                items: vec![],
                item_specs: vec![],
                inputs: vec![plan_out],
                after: vec![],
                after_items: vec![],
                params: [
                    (PARAM_MEMORY.to_string(), plan.memory.to_string()),
                    (PARAM_GPU_MEMORY.to_string(), plan.gpu_memory.to_string()),
                ]
                .into(),
            };
            return Ok(Planned { tasks: vec![octree], complete: false });
        }
        // The planned tiles by block ([`BLOCK_TILES`]), each block's tiles in plan order.
        let mut blocks: BTreeMap<[u32; 3], Vec<[u32; 3]>> = BTreeMap::new();
        for t in &plan.tiles {
            blocks.entry(block_of(t.tile)).or_default().push(t.tile);
        }
        let planned: BTreeSet<[u32; 3]> = plan.tiles.iter().map(|t| t.tile).collect();
        let mut tasks = Vec::new();
        for (b, tiles) in &blocks {
            let name = tile_name(*b);
            tasks.push(PlannedTask {
                name: format!("integrate-{name}"),
                kind: &INTEGRATE,
                items: tiles.iter().map(|t| format!("tile-{}", tile_name(*t))).collect(),
                item_specs: vec![],
                inputs: vec![plan_out],
                after: vec![],
                after_items: vec![],
                params: [("tiles".to_string(), tiles_text(tiles))].into(),
            });
        }
        for (b, tiles) in &blocks {
            let name = tile_name(*b);
            // The blocks of the tiles that the block's extraction reads.
            let above: BTreeSet<[u32; 3]> = tiles
                .iter()
                .flat_map(|t| tiles_above(*t))
                .filter(|n| planned.contains(n))
                .map(block_of)
                .collect();
            tasks.push(PlannedTask {
                name: format!("extract-{name}"),
                kind: &EXTRACT,
                items: tiles.iter().map(|t| format!("cells-{}", tile_name(*t))).collect(),
                item_specs: vec![],
                inputs: vec![plan_out],
                after: above.iter().map(|n| format!("integrate-{}", tile_name(*n))).collect(),
                after_items: vec![],
                params: [("tiles".to_string(), tiles_text(tiles))].into(),
            });
        }
        tasks.push(PlannedTask {
            name: "join".into(),
            kind: &JOIN,
            items: vec![],
            item_specs: vec![],
            inputs: vec![plan_out],
            after: blocks.keys().map(|b| format!("extract-{}", tile_name(*b))).collect(),
            after_items: vec![],
            params: BTreeMap::new(),
        });
        tasks.push(PlannedTask {
            name: "select".into(),
            kind: &SELECT,
            items: vec![],
            item_specs: vec![],
            inputs: vec![],
            after: vec!["join".into()],
            after_items: vec![],
            params: [
                (PARAM_THRESHOLD.to_string(), threshold.to_string()),
                (PARAM_DETAIL.to_string(), detail.to_string()),
            ]
            .into(),
        });
        Ok(Planned { tasks, complete: false })
    }

    /// Method D: from the valid samples of the depth maps, what its tasks publish: the blocks'
    /// cubes, fields and parts when it runs in blocks, the candidates, the surface and its
    /// colours. From the plan once it exists; before it, the valid samples of the bound depth
    /// product (the plan takes the same maps) at the bytes of one task, the fewer of the two: a
    /// known floor that the preflight checks (dense §5.11: a request that the disk cannot hold
    /// is refused before the job; one that needs blocks pauses before them once planned).
    fn storage(&self, inputs: &StageInputs<'_>) -> Option<parallaxcraft_types::DeclaredStorage> {
        if crate::info::height_field(inputs.settings) || !octree_method(inputs.settings).ok()? {
            return None;
        }
        let planned = inputs.tasks.iter().find(|t| t.name == "plan").and_then(|t| t.output);
        let (samples, per, provisional) = match planned {
            Some(plan) => match get_json::<PlanOutcome>(inputs.store, &plan, PLAN_KIND).ok()? {
                PlanOutcome::Plan(p) => {
                    let whole = blocks::Budget::of(&inputs.budget).holds(p.memory, p.gpu_memory);
                    let per = if whole { STORAGE_PER_SAMPLE } else { BLOCKED_STORAGE_PER_SAMPLE };
                    (p.reach.iter().map(|r| r.valid).sum::<u64>(), per, false)
                }
                PlanOutcome::Refused { .. } => return None,
            },
            None => {
                let product = read_product(inputs.store, &depth_of(inputs).ok()?).ok()?;
                let valid = product.items.items.iter().map(|e| match e.outcome {
                    ItemOutcome::Depth { valid, .. } => valid,
                    _ => 0,
                });
                (valid.sum::<u64>(), STORAGE_PER_SAMPLE, false)
            }
        };
        Some(parallaxcraft_types::DeclaredStorage {
            bytes: per * samples,
            provisional,
            what: format!("the surface of {samples} depth samples (method D, with its blocks)"),
            offer: Some(format!(
                "{SMALLER_REQUEST} (about {per} bytes a depth sample; each halving of the size leaves about \
                 a quarter of the samples)"
            )),
        })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        if crate::info::height_field(inputs.settings) {
            return height::assemble(inputs, scope);
        }
        if reads_a_stub(inputs)? {
            return STUB.assemble(inputs, scope);
        }
        let depth = depth_of(inputs)?;
        let names: BTreeSet<&str> = inputs.tasks.iter().map(|t| t.name.as_str()).collect();
        let plan_hash = if names.contains("plan") {
            output_of(inputs, "plan")?
        } else {
            reusable(inputs, &depth, &plan_params(inputs.settings))
                .ok_or_else(|| StageError::Invalid("the reused surface is no longer current".into()))?
                .plan
        };
        let plan = match get_json::<PlanOutcome>(inputs.store, &plan_hash, PLAN_KIND)? {
            PlanOutcome::Plan(p) => p,
            PlanOutcome::Refused { code, detail } => {
                return Ok(Assembled::NoValidSolution { reason: format!("{code}: {detail}") });
            }
        };
        let geometry = output_of(inputs, "select")?;
        let header = surface_header(inputs.store, &geometry)?;
        if header.faces == 0 {
            let candidates = read_surface_mesh(inputs.store, &geometry)?.needs.first().copied();
            let (patches, rejected) = match candidates {
                None => (0, 0),
                Some(c) => match candidates_header(inputs.store, &c)? {
                    // In pieces: the patches of every piece.
                    CandidatesHeader { pieces: Some(p), rejected, .. } => {
                        let mut n = 0;
                        for q in &p.list {
                            n += read_candidates(inputs.store, &q.candidates)?.patches.len();
                        }
                        (n, rejected)
                    }
                    _ => {
                        let c = read_candidates(inputs.store, &c)?;
                        (c.patches.len(), c.header.rejected)
                    }
                },
            };
            return Ok(Assembled::NoValidSolution {
                reason: format!(
                    "empty_surface: no face at the threshold {} ({patches} candidate patches, {rejected} rejected by the geometric rule, {} by the topology check)",
                    header.threshold, header.topology.rejected_patches
                ),
            });
        }
        // With the colours off, the selected geometry is the surface.
        let colours = colours_on(inputs.settings).map_err(StageError::Invalid)?;
        let surface_hash = if colours { output_of(inputs, "finish")? } else { geometry };
        let surface = read_surface_mesh(inputs.store, &surface_hash)?;
        let candidates = *surface
            .needs
            .first()
            .ok_or_else(|| StageError::Invalid("the surface does not reference its candidates".into()))?;
        check_surface(&plan, &surface, &candidates, colours).map_err(StageError::Invalid)?;
        let absent: u64 = plan.absent.values().filter_map(|v| v.parse::<u64>().ok()).sum();
        // The items of an image's virtual views are one physical image.
        let images = plan.items.iter().map(|i| i.image).collect::<BTreeSet<_>>().len() as u64;
        let with_result = images + plan.empty;
        let mut usable = BTreeMap::new();
        usable.insert(USABLE_FACES.to_string(), surface.faces.len().to_string());
        usable.insert(USABLE_VERTICES.to_string(), surface.positions.len().to_string());
        // The voxel states (diagnostic facts, `diag_`: never usable output).
        if let Some(v) = candidates_header(inputs.store, &candidates)?.voxels {
            for (key, n) in [
                ("diag_voxels_known", v.known),
                ("diag_voxels_unknown", v.unknown),
                ("diag_voxels_ambiguous", v.ambiguous),
            ] {
                usable.insert(key.to_string(), n.to_string());
            }
        }
        let mut content = ProductContent {
            product: PRODUCT.into(),
            product_version: PRODUCT_VERSION,
            payloads: vec![
                RoleHash { role: ROLE_SURFACE.into(), hash: surface_hash },
                RoleHash { role: ROLE_CANDIDATES.into(), hash: candidates },
                RoleHash { role: ROLE_CAMERAS.into(), hash: plan.cameras },
                RoleHash { role: ROLE_PLAN.into(), hash: plan_hash },
            ],
            inputs: vec![RoleHash { role: "c05".into(), hash: plan.depth }],
            frame: Some(plan.frame),
            defines: vec![],
            solution_status: plan.status,
            usable,
            items: ItemTally {
                planned: plan.planned.max(with_result + absent),
                with_result,
                missing: plan.absent.clone(),
            },
            limits: plan.limits.clone(),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The regions of the report (dense §5.11): a bin whose median footprint over the images
    /// (the lower middle of an even count, as the plan's spread takes it) asks for a cube finer
    /// than the finest cell is unreached; the limit names the count, the share of the samples
    /// and the box of those bins along the work volume's axes (x fastest). A wrong median or bin
    /// order names the wrong regions; none unreached gives no limit.
    #[test]
    fn the_unreached_regions_are_the_bins_whose_samples_ask_for_finer_cells() {
        let volume = VolumeBox::axis_aligned([0.0, 0.0, 0.0], [4.0, 1.0, 1.0]);
        let bin = |bin, samples, median| FootprintBin { bin, samples, median };
        // Bin 1 (x 1..2): medians 0.1, 0.2, 0.3 -> 0.2; bin 2 (x 2..3): 0.1, 1.0 -> 0.1; bin 3:
        // 1.0, 2.0 -> 1.0.
        let a = [bin(1, 10, 0.1), bin(2, 20, 0.1), bin(3, 5, 1.0)];
        let b = [bin(1, 10, 0.2), bin(2, 30, 1.0), bin(3, 5, 2.0)];
        let c = [bin(1, 20, 0.3)];
        let items: [&[FootprintBin]; 3] = [&a, &b, &c];
        let limit = unreached_regions(&volume, Some([4, 1, 1]), &items, 2.0, 1.0).expect("a limit");
        assert_eq!(limit.code, RESOLUTION_NOT_REACHED);
        for part in [
            "2 of 3 regions",
            "(90.0 % of the samples)",
            "from (1.0000, 0.0000, 0.0000) to (3.0000, 1.0000, 1.0000)",
            "down to 2.0000e-1",
        ] {
            assert!(limit.detail.contains(part), "{part}: {}", limit.detail);
        }
        assert!(unreached_regions(&volume, Some([4, 1, 1]), &items, 2.0, 0.2).is_none());
    }
}
