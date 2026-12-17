//! C6 dense cloud (MVP-C6; plans/fv/dense.md §5.11 "Grid", "Point confidence", "Colours", §5
//! "Interfaces", "Stage validity and accepted inputs"; plans/fv/jobs.md §4.4 row "Dense-cloud
//! fusion"). The method is in `parallaxcraft-fusion` (layer 2); this module has the task
//! contracts, the reading of the depth product, and the output checks.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c06.plan` | one CPU task | required | the depth product header; the bound image list | [`PlanOutcome`]: the cell size and lattice, each depth item bound by its map hashes or counted absent, the source photos for colour, with the second depth filter the neighbours of each map; or a typed refusal |
//! | `c06.prepare` | a CPU task for each batch of images | required | the output of `c06.plan` | [`Prepared`]: each image's maps after the second depth filter (with it), and where its samples lie (the census of the tiles) |
//! | `c06.fuse` | a task for each tile of the lattice, GPU first | required | the outputs of `c06.plan` and of every `c06.prepare` | [`FuseOutcome`]: the tile's blocks of points, its counts and its histogram, or "no point" with the counts |
//! | `c06.levels` | one CPU task, when the tiles gave points | required | the outputs of `c06.plan` and of every `c06.fuse` | [`LevelsOutcome`]: the octree with levels of detail of the joined cloud ([`parallaxcraft_pointcloud::levels`]), its nodes stored |
//!
//! **Parts** (dense §5.11, M4-04; [`tiles`]). A set of any size fits the machine: the second
//! depth filter runs in batches of images, each holding only its maps and their neighbours',
//! within a share of the node's memory; the fusion runs in tiles of the lattice whose samples
//! fit it. A tile gives the points of one fusion of the whole lattice at its own nodes (it makes
//! the groups of two node layers around them for its thinning) and reads only the maps of the
//! images that can see it; a batch gives the maps of one re-filter of every map. So the cloud
//! does not depend on how it was split but for the order of its points: tile after tile, each in
//! node order (one tile: the order of one fusion). The planning rounds: the plan; the batches;
//! the tiles, from the census of the batches; the levels of detail, within the node's memory (a
//! cloud past it is built in chunks of the octree, the same octree). Each batch and tile is sized to a part of the node
//! ([`tiles::part`], of [`tiles::LANES`] side by side) and declares that part's CPU slots on its
//! GPU variant too, so with more than one lane tasks run side by side within the node's budgets:
//! one's CPU part while another holds the device (plans/fv/jobs.md §4.7, plans/speed.md §S3 "Who
//! holds the GPU when"). At one lane, where the GPU memory splits the re-filter into batches, two
//! batches of the whole node's GPU room run side by side on half the slots each: a batch holds the
//! device's memory only under the lease, so admission counts it once (pxc-70qv).
//!
//! The reduce is the assembly: it joins the tiles (their blocks in tile order, the counts and
//! histograms summed), writes the cloud header and the histogram, reads every block again (one
//! block at a time) and checks the product before it is published: finite positions and
//! normals, support counts of 1 or more, every point inside the work volume (rounding tolerance
//! only), the histogram equal to the points, one frame. An empty cloud ends `failed` with
//! `no_valid_solution`.
//!
//! References (plans/fv/platform.md §3.4): the plan needs each item's maps and names the depth
//! product and the frame's payload for provenance; a prepared batch needs its filtered maps, a
//! fused tile its blocks.
//!
//! # The product
//!
//! A `dense_cloud` product of one component: the blocks of points (`points:000000`, ...) and the
//! support histogram (`support_histogram`) in the formats of `parallaxcraft-pointcloud`, which
//! C7 and C11 read; the octree with levels of detail for the view (`levels` and a `level:r…`
//! block for each node, [`parallaxcraft_pointcloud::levels`]: display only, nothing else reads
//! it; the assembly checks that its leaves hold the cloud's points); the cloud header (`cloud`, [`CloudHeader`]) with the stated spacing, the
//! density, the kernel and its inputs, the bounds and the fusion counts; `usable.points`, and
//! the diagnostic facts `usable.diag_*` (the fusion counts and the points that more than one
//! image supports). A block holds 1 to [`BLOCK_POINTS`] points (full but the last of each tile),
//! so a reader holds one bounded block at a time.
//!
//! # Inputs
//!
//! The depth product of one component, read through its published interface
//! ([`super::c05_depth::read_product`]: the stage plan with the frame pair, the work volume,
//! the size level and the photo sources; the item manifest; one filtered map per image with its
//! header; the plan reads level 0 of every map once for the cell size). The frame pair (payload hash and local id) must be the frame
//! of every map; a map of another frame is refused (`frame_mismatch`), so geometry of two
//! components is never fused. Not inputs: the saved confidence threshold and the block-to-world
//! transform (plans/fv/platform.md §5.16): a change of either computes nothing here. Accepted
//! inputs: a depth product `complete` or `partial`; missing depth items make the cloud
//! `partial` and are counted once each, and they are used only when the step permits partial
//! input (`partial_input`), else the stage ends with `partial_input_not_permitted`. A valid
//! empty depth item is not partial. The depth stage's computation inputs are read from the map
//! headers (`DepthParams::from_canonical`), so the lookup and the evidence test are its own.
//!
//! The photos for colour are the pinned sources of the depth plan: each is read through its
//! source root and checked against the pinned hash of its physical image, then reduced to the
//! map size by 2 × 2 box means in linear light (the raster of the camera at that level).
//!
//! # On the GPU
//!
//! The fusion has a GPU variant (`fusion.points`: [`parallaxcraft_fusion::gpu`], plans/speed.md
//! §S4 "C6 dense cloud"). When the run's `gpu` setting allows it and the node's self-test passed
//! it, the planner runs the fuse task's GPU variant first; work past the device's limits (an image
//! with virtual views, a node layer past a slab) moves it to the CPU variant. The product is the
//! one of [`KERNEL`], within the band of the kernel's check row (step 6, the consensus position,
//! runs on the CPU in both); the task keys differ
//! by the execution profile. A GPU attempt counts the nodes that the CPU kernel made, the device
//! memory it used, its slabs and batches and the time of each step ([`STAT_CPU_NODES`],
//! [`STAT_GPU_BYTES`], [`STAT_SLABS`], [`STAT_MAP_BATCHES`], [`STAT_PHOTO_BATCHES`],
//! [`STAT_STEP_MS`]).
//!
//! # While C5 is a stub
//!
//! A C6 step that reads a product made by a stub (its kind starts with `stub.`) runs the C6
//! stub kind, as before. This branch goes when the end-to-end stub run no longer has stubs.
//!
//! # Step parameters
//!
//! `density` (1 to 400 percent, default 100), `partial_input` (`true` or `false`, default
//! `false`), `component` (a local component id: when given, the depth product must be of that
//! component), `colours` (`on` or `off`, default `on`: off reads no photo, and the blocks have
//! no colour column; `usable.coloured_points` is then 0). A surface (C8) takes its colours from
//! the photos, never from the cloud, so it does not depend on this setting.
//! `max_check_images` (`none`, default, or 1 to 255): the most images that check one point,
//! those of the largest sample weight; the support count is then at most the cap. The specs
//! are in [`crate::info`]; the pipeline file checks them.
//!
//! Always on, and not settings (the reference offers neither choice; owner, 2026-12-12: no
//! invented settings): the second depth filter ([`parallaxcraft_fusion::refilter`]) fills the
//! holes of every map from its coarser stored levels, checks every map again against its
//! neighbours before the fusion and moves each kept depth to the mean of the maps that agree
//! (measured on `phone-28`: the cloud's median distance to the reference's surface 0.72 -> 0.56
//! of its cells, 90 % 3.09 -> 2.36 (pxc-fkfz); the fill then raises the share of the reference's
//! points within 2 cells of ours 85.6 -> 92.5 % (pxc-4qze), and the keep rules of filled pixels
//! lower the share of the points of support 2 or more that lie off that surface 4.7 -> 3.7 %
//! (pxc-ui7z); the work holds every map at once, about 20 bytes a map pixel). And the
//! see-through vote: a point of support 2 or more that too many images look past is dropped
//! (step 7 of [`parallaxcraft_fusion`]; on `phone-28` that share falls 3.6 -> 2.6 %, with 7 %
//! fewer correct points: pxc-rb6k). Each has an internal control for measuring,
//! [`PARAM_REFILTER`] and [`PARAM_SEE_THROUGH`] (`on` or `off`), with no step spec: a pipeline
//! file refuses them; a direct start of the stage (the engine's test harness, the same-input
//! replays of `xtask measure c6 --param`) gives them.
//! The tolerances of the method are versioned computation inputs of `parallaxcraft-fusion`, not
//! settings.

use std::collections::BTreeMap;

use nalgebra::Vector3;
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::dense_cloud::{CloudHeader, FusionCounts, HEADER_ROLE};
use parallaxcraft_artifact::depth::{
    DepthError, DepthHeader, DepthMap, DepthView, MapChunks, PhysicalCamera, PhysicalImage, STORED_LEVELS,
    TileSummary, VolumeBox,
};
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_fusion::cloud::{
    BlockCount, Census, FuseError, FusionSource, StepTimes, Subset, census, fuse_tile,
};
use parallaxcraft_fusion::colour::{ColourFrame, ColourImage, Window, level_size};
use parallaxcraft_fusion::gpu::{GpuFuseError, Report, Sizes};
use parallaxcraft_fusion::lattice::{Lattice, Tile, axial_footprint, cell_size};
use parallaxcraft_fusion::refilter::{
    CleanMap, LevelGrid, Pace, Round, Window as MapWindow, grid_areas, grid_buffers, neighbour_lists,
    part_reads, parts, probes, refilter_layers, refilter_layers_gpu,
};
use parallaxcraft_fusion::{FusionError, FusionParams, KERNEL};
use parallaxcraft_image::DecodeLimits;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_pointcloud::block::{Point, PointBlock, on_step};
use parallaxcraft_pointcloud::cloud::{CloudRefs, HISTOGRAM_ROLE, USABLE_POINTS, block_role};
use parallaxcraft_pointcloud::histogram::SupportHistogram;
use parallaxcraft_pointcloud::levels::{self, BlockSource, Cube, LEVELS_ROLE, Levels, LevelsError};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, ContentRef, KeepRule, Pose, Resources, SolutionStatus};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::c05_depth::{DepthProduct, ItemEntry, ItemOutcome, read_product};
use super::stub::{StubKind, StubStage};
use crate::info::C06 as INFO;
use crate::photo::{self, PhotoError};
use crate::sizing::{self, Unit};
use crate::stage::{
    Assembled, KnownSizes, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage,
    TaskOutcome, get_json, put_json,
};
use crate::task::{KindInfo, STAT_WORK_POINTS, TaskEnv, TaskFailure, TaskInput, TaskKind};

mod clean;
pub mod tiles;

/// The product kind and its version.
pub const PRODUCT: &str = "dense_cloud";
pub const PRODUCT_VERSION: u32 = 1;
/// Step parameters.
pub const PARAM_DENSITY: &str = "density";
pub const PARAM_PARTIAL: &str = "partial_input";
pub const PARAM_COMPONENT: &str = "component";
pub const PARAM_COLOURS: &str = "colours";
pub const PARAM_MAX_CHECK_IMAGES: &str = "max_check_images";
/// Internal controls for measuring, never offered (no step spec: a pipeline file refuses them):
/// the second depth filter and the see-through vote, `on` (as when not given) or `off`. `off`
/// enters the plan's parameters and so the keys; `on` is left out.
pub const PARAM_REFILTER: &str = "refilter";
pub const PARAM_SEE_THROUGH: &str = "see_through";
/// Task parameters, not settings: the memory a task plans for (`c06.plan`, `c06.prepare`,
/// `c06.fuse`, in bytes, from [`tiles`]), the CPU slots of its part of the node (`c06.prepare`,
/// `c06.fuse`; none: every slot), the images of a batch (`c06.prepare`: plan item indices), the
/// tile (`c06.fuse`: its owned nodes, `x0 x1 y0 y1 z0 z1`), and whether a tile is the first (it
/// carries the counts of every sample, `first`).
const PARAM_MEMORY: &str = "memory";
const PARAM_SLOTS: &str = "slots";
const PARAM_IMAGES: &str = "images";
const PARAM_TILE: &str = "tile";
const PARAM_FIRST: &str = "first";
/// The samples and the cubes with samples a fuse tile reads (estimated, [`tiles::Reads`]), and what
/// each step of its task holds beside them (bytes, one a step of [`tiles::FUSE_STEPS`]): what its
/// split at run time cuts ([`tiles::FuseUnit`]).
const PARAM_SAMPLES: &str = "samples";
const PARAM_CUBES: &str = "cubes";
const PARAM_STEPS: &str = "steps";
/// Task parameters of the memory pace ([`tiles`]): the maps a task reads at once (a fuse task:
/// its threads, each reading one map), and the neighbour maps a `c06.prepare` task draws at once
/// on the CPU. Scheduling only.
const PARAM_READS: &str = "reads";
const PARAM_DRAWN: &str = "drawn";
/// Task parameter of a fuse task: the photos its colour step decodes at once, each on a thread of
/// its own (a photo for colour takes far less than a map read: more of them fit the budget).
/// Scheduling only.
const PARAM_PHOTO_LOADS: &str = "photo_loads";
/// Task parameters of a fuse task on a node with a GPU ([`tiles::gpu_sizes`]): the device bytes
/// of a batch and of a slab buffer, and the GPU memory the task declares.
const PARAM_GPU_BATCH: &str = "gpu_batch_bytes";
const PARAM_GPU_PHOTOS: &str = "gpu_photo_bytes";
const PARAM_GPU_SLAB: &str = "gpu_slab_bytes";
const PARAM_GPU_MEMORY: &str = "gpu_memory";
/// The reference maps of one GPU submission of the second depth filter (scheduling only: the
/// check row's two pass sizes give the same bytes).
const REFILTER_PASS_MAPS: u64 = 4;
/// Internal controls of the split, never offered (no step spec: a pipeline file refuses them):
/// the most samples of a tile and the most map pixels a batch holds, below what the machine
/// would take, and the tasks planned to run side by side ([`tiles::LANES`]). Tests split a small
/// scene with them; the cloud is the same.
pub const PARAM_TILE_SAMPLES: &str = "tile_samples";
pub const PARAM_BATCH_PIXELS: &str = "batch_pixels";
pub const PARAM_LANES: &str = "lanes";
/// The rounds of a batch of the second depth filter ([`RoundParam`]; none: one round of every
/// layer whole with its neighbours' windows).
const PARAM_ROUNDS: &str = "rounds";

/// The memory of a task beside what [`tiles`] counts for its size.
const TASK_MEMORY_BASE: u64 = 512 << 20;
pub use parallaxcraft_pointcloud::cloud::USABLE_COLOURED;
/// The version of the task contracts of this package (raised with the kernel or the checks); 20
/// since the plan stores the blocks of its layers and a batch runs in rounds that hold of each
/// neighbour the part they read (pxc-j87w; 19: a census block holds a sketch of its cubes and a
/// fuse tile declares its steps by the samples and the cubes it reads, pxc-ora2).
pub const KIND_VERSION: u32 = 20;
/// The statistics of an attempt of `c06.fuse` ([`TaskEnv::count`], beside the result): on the
/// GPU the nodes past a bound of the device that the CPU kernel made and the most bytes on the
/// device, the slabs of its groups and the batches of its maps and photos; on either variant the
/// time of each step in milliseconds.
pub const STAT_CPU_NODES: &str = "fusion.points.cpu_nodes";
pub const STAT_GPU_BYTES: &str = "fusion.points.gpu_bytes";
pub const STAT_SLABS: &str = "fusion.points.slabs";
pub const STAT_MAP_BATCHES: &str = "fusion.points.map_batches";
pub const STAT_PHOTO_BATCHES: &str = "fusion.points.photo_batches";
pub const STAT_STEP_MS: [&str; 6] = [
    "fusion.points.ms.gather",
    "fusion.points.ms.group",
    "fusion.points.ms.support",
    "fusion.points.ms.thin",
    "fusion.points.ms.colour",
    "fusion.points.ms.refine",
];

/// The statistics of the second depth filter ([`PARAM_REFILTER`] on): its time in
/// milliseconds, and the map pixels with a depth before it and after it.
pub const STAT_REFILTER_MS: &str = "fusion.refilter.ms";
/// The thread time of the parts of the second depth filter, ms: reading the maps, making the
/// layers, the drawings, the pixels.
pub const STAT_REFILTER_PARTS: [&str; 4] = [
    "fusion.refilter.thread_ms.read",
    "fusion.refilter.thread_ms.layer",
    "fusion.refilter.thread_ms.draw",
    "fusion.refilter.thread_ms.pixel",
];
/// The pixels of the neighbour parts the rounds of a task held: kept from the round before, and
/// read and made (pxc-i5zu).
pub const STAT_REFILTER_HELD: [&str; 2] = ["fusion.refilter.parts.kept_px", "fusion.refilter.parts.made_px"];
pub const STAT_REFILTER_INPUT: &str = "fusion.refilter.input";
pub const STAT_REFILTER_KEPT: &str = "fusion.refilter.kept";

const PLAN_KIND: &str = "c06.plan";
const PREPARED_KIND: &str = "c06.prepared";
const FUSE_KIND: &str = "c06.fused";
const LEVELS_OUT_KIND: &str = "c06.levels";
/// The version of `c06.levels`.
pub const LEVELS_KIND_VERSION: u32 = 1;
/// The points of an octree subtree that `c06.levels` builds in memory ([`levels::BuildParams`]).
pub const PARAM_CHUNK_POINTS: &str = "chunk_points";
/// The largest photo that colour reads, bytes.
const PHOTO_LIMIT: u64 = 1 << 30;

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

/// A planned depth item with a map: one physical image and its views. A task finds the photo's
/// bytes by the pinned hash through the job's image list ([`crate::photo::locate`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedItem {
    pub image: PhysicalImage,
    /// The filtered maps of its views, by view id.
    pub maps: Vec<ContentHash>,
    /// The physical camera and the pose of the photo (internal frame to camera).
    pub camera: PhysicalCamera,
    pub pose: Pose,
    /// The view of each map, by view id: what a tile asks whether it can see.
    pub views: Vec<DepthView>,
}

/// The frozen plan of the stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloudPlan {
    /// The depth product header.
    pub depth: ContentHash,
    pub frame: ContentRef,
    pub volume: VolumeBox,
    /// The chosen depth-map size: the level of the photo.
    pub size_level: u32,
    /// The depth stage's computation inputs (the lookup rules), from the map headers.
    pub depth_params: BTreeMap<String, String>,
    /// Items with a map, in the stable physical-image order.
    pub items: Vec<PlannedItem>,
    /// Valid empty items (not partial).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub empty: u64,
    /// Absent items by reason code: each counted once.
    pub absent: BTreeMap<String, String>,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub planned: u64,
    pub footprint: f64,
    pub cell: f64,
    pub density: u32,
    pub params: BTreeMap<String, String>,
    pub status: SolutionStatus,
    pub limits: Vec<Limit>,
    /// With the second depth filter: the item of each of its layers (each item's views with a
    /// map, by view id, in item order), the width and height of what a batch holds of each where
    /// it filters it (a bound: [`parallaxcraft_fusion::refilter::Probe::own`], the rectangle the
    /// GPU keeps for it), the pixels of the window of its depths (what a batch holds of a layer
    /// it only draws into others), and the neighbours of each layer (layer indices), best first.
    pub layers: Vec<u32>,
    pub layer_own: Vec<[u32; 2]>,
    pub layer_window_pixels: Vec<u64>,
    pub neighbours: Vec<Vec<u32>>,
    /// With the second depth filter: the blocks of each layer ([`LAYERS_KIND`]), from which the
    /// stage's plan cuts the batches into what each reads of its neighbours (pxc-j87w).
    pub layer_blocks: Option<ContentHash>,
}

/// The output of `c06.plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum PlanOutcome {
    Plan(Box<CloudPlan>),
    /// The stage cannot make a cloud from this input: the code and the reason.
    Refused {
        code: String,
        detail: String,
    },
}

impl PlanOutcome {
    /// The tasks read the maps of each item: their bytes are needed. The depth product and the
    /// frame's payload are named for provenance only.
    pub fn names(&self) -> Names {
        match self {
            PlanOutcome::Plan(plan) => {
                Names::needs(plan.items.iter().flat_map(|i| i.maps.iter().copied()).chain(plan.layer_blocks))
                    .and_provenance([plan.depth, plan.frame.payload])
            }
            PlanOutcome::Refused { .. } => Names::NONE,
        }
    }
}

/// The output of `c06.fuse`: one tile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum FuseOutcome {
    /// The points of the tile: its blocks in point order (none when it has no point), the
    /// number of points of each support count (1 to 255), their bounds, and the counts (the
    /// samples' only in the first tile, for every image).
    Tile {
        blocks: Vec<ContentHash>,
        #[serde(with = "parallaxcraft_types::u64_text")]
        points: u64,
        support: Vec<u64>,
        bounds: Option<[[f64; 3]; 2]>,
        counts: FusionCounts,
    },
    /// The request does not fit the resource limits.
    TooLarge { detail: String },
}

/// The output of `c06.levels`: the hierarchy of the octree with levels of detail
/// ([`parallaxcraft_pointcloud::levels`]), which names its nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelsOutcome {
    pub levels: ContentHash,
}

#[derive(Debug)]
struct PlanTask;
#[derive(Debug)]
struct PrepareTask;
#[derive(Debug)]
struct FuseTask;
#[derive(Debug)]
struct LevelsTask;

static PLAN: PlanTask = PlanTask;
static PREPARE: PrepareTask = PrepareTask;
static FUSE: FuseTask = FuseTask;
static LEVELS: LevelsTask = LevelsTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c06", per_image: false, export: false };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
static KINDS: [&dyn TaskKind; 5] = [&PLAN, &PREPARE, &FUSE, &LEVELS, &STUB_KIND];

fn product(store: &dyn ArtifactStore, header: &ContentHash) -> Result<ProductContent, TaskFailure> {
    let bytes = store.get(header, &READ_BUDGET)?;
    ProductContent::decode(header, &bytes).map_err(|e| wrong_input(format!("the product {header}: {e}")))
}

/// Whether the depth product that the step reads was made by the C5 stub.
fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    let depth =
        inputs.reads.get("c05").ok_or_else(|| StageError::Invalid("the depth (c05) is not bound".into()))?;
    Ok(product(inputs.store, depth)?.product.starts_with("stub."))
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

fn refused(code: &str, detail: impl Into<String>) -> PlanOutcome {
    PlanOutcome::Refused { code: code.into(), detail: detail.into() }
}

/// The step parameters, checked (the pipeline file checks them too, by their specs in
/// [`crate::info`]; a direct start of the stage gives them here).
fn step_params(params: &BTreeMap<String, String>) -> Result<(FusionParams, bool, Option<u32>), String> {
    let density = match params.get(PARAM_DENSITY) {
        None => FusionParams::default().density,
        Some(t) => t.parse::<u32>().map_err(|_| format!("the density {t:?} is not a whole number"))?,
    };
    let switch = |key: &str, default: bool| match params.get(key).map(String::as_str) {
        None => Ok(default),
        Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(t) => Err(format!("{key} {t:?} is not on or off")),
    };
    let default = FusionParams::with_density(density);
    let fusion = FusionParams {
        colours: switch(PARAM_COLOURS, default.colours)?,
        max_check_images: check_cap(params.get(PARAM_MAX_CHECK_IMAGES).map(String::as_str))?,
        refilter: switch(PARAM_REFILTER, default.refilter)?,
        see_through: switch(PARAM_SEE_THROUGH, default.see_through)?,
        ..default
    };
    fusion.check()?;
    let partial = match params.get(PARAM_PARTIAL).map(String::as_str) {
        None | Some("false") => false,
        Some("true") => true,
        Some(t) => return Err(format!("partial_input {t:?} is not true or false")),
    };
    let component = match params.get(PARAM_COMPONENT) {
        None => None,
        Some(t) => Some(t.parse::<u32>().map_err(|_| format!("{t:?} is not a component id"))?),
    };
    Ok((fusion, partial, component))
}

/// The method values of both C6 tasks under the step's settings ([`TaskKind::method`]); none for
/// settings that the plan refuses.
fn fusion_values(settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    step_params(settings).map(|(p, ..)| super::method_values(&[("fusion", &p)])).unwrap_or_default()
}

/// The cap on the images that check a point: `none` (or not given) is no cap.
fn check_cap(text: Option<&str>) -> Result<Option<u32>, String> {
    match text {
        None | Some("none") => Ok(None),
        Some(t) => {
            t.parse::<u32>().map(Some).map_err(|_| format!("max_check_images {t:?} is not none or a number"))
        }
    }
}

/// The plan: binds the depth items, checks the frames and the input state, and fixes the cell.
pub fn plan_cloud(
    store: &dyn ArtifactStore,
    depth: &ContentHash,
    params: &BTreeMap<String, String>,
) -> Result<PlanOutcome, TaskFailure> {
    let (fusion, partial_ok, component) = match step_params(params) {
        Ok(p) => p,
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
    let absent_count: u64 =
        manifest.items.iter().filter(|e| matches!(e.outcome, ItemOutcome::Missing { .. })).count() as u64;
    if (absent_count > 0 || content.solution_status == SolutionStatus::Partial) && !partial_ok {
        return Ok(refused(
            "partial_input_not_permitted",
            format!(
                "the depth product is partial ({absent_count} absent items); permit partial input to fuse it"
            ),
        ));
    }
    let volume = stage_plan.plan.volume;
    let size_level = stage_plan.plan.size_level;
    let mut items = Vec::new();
    let mut empty = 0u64;
    let mut depth_params: Option<BTreeMap<String, String>> = None;
    let mut footprint_maps: Vec<ContentHash> = Vec::new();
    // The items in the stable physical-image order.
    let mut entries: Vec<&ItemEntry> = manifest.items.iter().collect();
    entries.sort_by_key(|e| e.image);
    for entry in entries {
        let image = entry.image;
        // The maps of all its views (one for a photo that fits one view), by view id: the
        // fusion reads each place from its owner view, so overlapping views add no sample.
        let image_maps: Vec<ContentHash> =
            maps.iter().filter(|(id, _)| *id == image.image).map(|m| m.1).collect();
        match (&entry.outcome, image_maps.is_empty()) {
            (ItemOutcome::Missing { .. }, true) => continue,
            (ItemOutcome::Missing { .. }, false) | (_, true) => {
                return Err(wrong_input(format!(
                    "the item manifest and the maps disagree on image {}",
                    image.image
                )));
            }
            _ => {}
        }
        let mut headers = Vec::with_capacity(image_maps.len());
        for map in &image_maps {
            let h = map_header(store, map)?;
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
            headers.push(h);
        }
        if matches!(entry.outcome, ItemOutcome::Empty { .. }) || headers.iter().all(|h| h.valid == 0) {
            empty += 1;
            continue;
        }
        // Every map with depth gives its samples to the cell size (the filter keeps only the
        // owner's samples, so the views of one image add up).
        footprint_maps.extend(image_maps.iter().zip(&headers).filter(|(_, h)| h.valid > 0).map(|(m, _)| *m));
        if !stage_plan.sources.iter().any(|s| s.image == image) {
            return Err(wrong_input(format!("the depth plan has no source for image {}", image.image)));
        }
        let first = &headers[0];
        items.push(PlannedItem {
            image,
            maps: image_maps,
            camera: first.camera,
            pose: parallaxcraft_mvs::view::physical_pose(&first.view),
            views: headers.iter().map(|h| h.view).collect(),
        });
    }
    let Some(depth_params) = depth_params else {
        return Ok(refused("no_depth", "the depth product has no map"));
    };
    // The footprint: the mean axial footprint of the valid samples in the work volume, over
    // every map (each map read once, in parallel; summed in item order).
    let sums: Vec<Result<(f64, u64), TaskFailure>> = footprint_maps
        .par_iter()
        .map(|map| {
            let bytes = store.get(map, &READ_BUDGET)?;
            let full =
                DepthMap::decode(map, &bytes).map_err(|e| wrong_input(format!("the map {map}: {e}")))?;
            let level =
                full.levels.first().ok_or_else(|| wrong_input(format!("the map {map} has no level")))?;
            axial_footprint(&volume, level, &full.header.view).map_err(|e| wrong_input(e.to_string()))
        })
        .collect();
    let (mut sum, mut count) = (0.0, 0u64);
    for r in sums {
        let (s, n) = r?;
        sum += s;
        count += n;
    }
    if count == 0 {
        return Ok(refused("no_depth", "no depth item has a valid sample in the work volume"));
    }
    let footprint = sum / count as f64;
    let density = fusion.density;
    let cell = cell_size(footprint, density);
    let mut limits = content.limits.clone();
    let mut status = content.solution_status;
    if absent_count > 0 {
        status = SolutionStatus::Partial;
        limits.push(Limit {
            code: "absent_depth_items".into(),
            detail: format!("{absent_count} depth items are absent; the cloud is partial"),
        });
    }
    Ok(PlanOutcome::Plan(Box::new(CloudPlan {
        depth: *depth,
        frame,
        volume,
        size_level,
        depth_params,
        items,
        empty,
        absent: content.items.missing.clone(),
        planned: content.items.planned,
        footprint,
        cell,
        density,
        params: fusion.canonical(),
        status,
        limits,
        layers: Vec::new(),
        layer_own: Vec::new(),
        layer_window_pixels: Vec::new(),
        neighbours: Vec::new(),
        layer_blocks: None,
    })))
}

/// The kind of the blocks of the layers of a plan ([`CloudPlan::layer_blocks`]): chunk 1 the
/// canonical JSON of each layer's [`LayerHead`], chunk 2 the nearest then the farthest depth of
/// each depth interval of each block of each layer in turn ([`parts::INTERVALS`] a block), as
/// little-endian `f32` ([`parts::DepthBlocks`]).
const LAYERS_KIND: &str = "c06.layers";

/// What a plan keeps of a layer for [`parts::row_parts`] beside its blocks' depths.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerHead {
    view: DepthView,
    /// The window of its depths: first column and row, width and height.
    window: [u32; 4],
    side: u32,
    cols: u32,
    rows: u32,
}

/// Stores the blocks of the layers of `probes`.
fn put_layer_blocks(
    env: &dyn TaskEnv,
    probes: &[parallaxcraft_fusion::refilter::Probe],
) -> Result<ContentHash, TaskFailure> {
    use parallaxcraft_artifact::container::ContainerWriter;
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let heads: Vec<LayerHead> = probes
        .iter()
        .map(|p| LayerHead {
            view: p.view,
            window: [p.window.x0, p.window.y0, p.window.width, p.window.height],
            side: p.blocks.side,
            cols: p.blocks.cols,
            rows: p.blocks.rows,
        })
        .collect();
    let json =
        parallaxcraft_types::canonical::to_canonical_json(&heads).map_err(|e| encode(e.to_string()))?;
    let depths: Vec<u8> = probes
        .iter()
        .flat_map(|p| p.blocks.near.iter().chain(&p.blocks.far))
        .flat_map(|d| d.to_le_bytes())
        .collect();
    let mut writer = ContainerWriter::new(LAYERS_KIND, 1).map_err(|e| encode(e.to_string()))?;
    writer.chunk(1, 1, json).map_err(|e| encode(e.to_string()))?;
    writer.chunk(2, depths.len() as u64 / 4, depths).map_err(|e| encode(e.to_string()))?;
    let (_, bytes) = writer.finish().map_err(|e| encode(e.to_string()))?;
    Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
}

/// The blocks of the layers of a plan ([`put_layer_blocks`]): each layer's view and blocks.
fn layer_blocks(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<Vec<(DepthView, parts::DepthBlocks, MapWindow)>, StageError> {
    let bad = |e: String| StageError::Invalid(format!("the blocks of the layers {name}: {e}"));
    let heads: Vec<LayerHead> = get_json(store, name, LAYERS_KIND).map_err(|e| bad(format!("{e:?}")))?;
    let head = store.head(name, &READ_BUDGET).map_err(|e| bad(e.to_string()))?;
    let bytes = store.chunk(name, &head, 2, &READ_BUDGET).map_err(|e| bad(e.to_string()))?;
    let mut depths = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
    let mut out = Vec::with_capacity(heads.len());
    for h in heads {
        let n = (h.cols * h.rows) as usize * parts::INTERVALS;
        let near: Vec<f32> = depths.by_ref().take(n).collect();
        let far: Vec<f32> = depths.by_ref().take(n).collect();
        if near.len() != n || far.len() != n {
            return Err(bad("short".into()));
        }
        let [x0, y0, width, height] = h.window;
        let blocks = parts::DepthBlocks { side: h.side, cols: h.cols, rows: h.rows, near, far };
        out.push((h.view, blocks, MapWindow { x0, y0, width, height }));
    }
    Ok(out)
}

/// The fusion parameters of a plan, checked against the kernel's canonical form.
fn plan_params(plan: &CloudPlan) -> Result<FusionParams, TaskFailure> {
    let colours = plan.params.get(PARAM_COLOURS).map(String::as_str) != Some("off");
    let max_check_images =
        check_cap(plan.params.get(PARAM_MAX_CHECK_IMAGES).map(String::as_str)).map_err(wrong_input)?;
    // The canonical form names the second depth filter and the see-through vote only when on.
    let on = |key: &str| plan.params.get(key).map(String::as_str) == Some("on");
    let params = FusionParams {
        colours,
        max_check_images,
        refilter: on(PARAM_REFILTER),
        see_through: on(PARAM_SEE_THROUGH),
        ..FusionParams::with_density(plan.density)
    };
    if params.canonical() != plan.params {
        return Err(wrong_input("the plan was made with other fusion parameters (another kernel version)"));
    }
    Ok(params)
}

/// With the second depth filter: its layers (the views with a map, in item then view order),
/// their sizes, and the neighbours of each (dense §5.10 step 3), read from every map once.
fn plan_layers(plan: &mut CloudPlan, env: &dyn TaskEnv, input: &TaskInput) -> Result<(), TaskFailure> {
    let params = plan_params(plan)?;
    if !params.refilter {
        return Ok(());
    }
    let dp = DepthParams::from_canonical(&plan.depth_params).map_err(wrong_input)?;
    // Maps read at once: as many as the task's memory holds while each is read, at most a thread
    // each.
    let largest = plan
        .items
        .iter()
        .flat_map(|i| &i.views)
        .map(|v| u64::from(v.width) * u64::from(v.height))
        .max()
        .unwrap_or(0);
    let room = match input.params.get(PARAM_MEMORY) {
        Some(v) => v.parse::<u64>().map_err(|_| wrong_input(format!("{PARAM_MEMORY} {v:?}")))?,
        None => u64::MAX,
    };
    let threads = rayon::current_num_threads() as u64;
    let reads = tiles::reads_at_once(
        room.saturating_sub(TASK_MEMORY_BASE).saturating_mul(4),
        tiles::READ_BYTES_PER_PIXEL * largest,
        threads,
    );
    let probes = {
        let source = StoreSource { env, input, plan, dp };
        match probes(&source, reads as usize) {
            Ok(p) => p,
            Err(FuseError::Source(e)) => return Err(e),
            Err(FuseError::Fusion(FusionError::Cancelled)) => return Err(TaskFailure::Cancelled),
            Err(FuseError::Fusion(e)) => return Err(wrong_input(e.to_string())),
        }
    };
    let lists = neighbour_lists(&probes, params.refilter_neighbours as usize);
    let to_u32 = |n: usize| u32::try_from(n).map_err(|_| wrong_input("too many layers"));
    plan.layers = probes.iter().map(|p| to_u32(p.image)).collect::<Result<_, _>>()?;
    plan.layer_own = probes.iter().map(|p| [p.own.width, p.own.height]).collect();
    plan.layer_window_pixels = probes.iter().map(|p| p.window.pixels()).collect();
    plan.neighbours = lists
        .iter()
        .map(|l| l.iter().map(|n| to_u32(*n)).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    plan.layer_blocks = Some(put_layer_blocks(env, &probes)?);
    Ok(())
}

impl TaskKind for PlanTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c06.plan",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        fusion_values(settings)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [depth] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the depth product header"));
        };
        let mut outcome = plan_cloud(env.store(), depth, &input.params)?;
        if let PlanOutcome::Plan(plan) = &mut outcome {
            let _span = tracing::info_span!("layers").entered();
            plan_layers(plan, env, input)?;
        }
        put_json(env.store(), env.scope(), PLAN_KIND, &outcome, &outcome.names())
    }

    /// The plan reads every map (its footprint, the probes of the layers) in parallel, as many
    /// at once as its memory holds.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }
}

/// What a batch of `c06.prepare` gives for one of its images.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedImage {
    /// The plan item.
    pub item: u32,
    /// With the second depth filter: its maps after it ([`clean`]), one for each of its layers.
    pub maps: Vec<ContentHash>,
    /// Its valid samples and those outside the work volume.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub samples: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub outside: u64,
    /// The pixels of the window of its largest sample map: what a fusion thread holds of it.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub window: u64,
}

/// The output of `c06.prepare`: its images, and the census of their owner samples inside by
/// block ([`tiles::block_size`]; [`tiles::StoredBlock`]), keys increasing. Only the plan of the
/// tiles reads the census, so a batch stores the sum of its images'.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prepared {
    pub images: Vec<PreparedImage>,
    pub blocks: Vec<tiles::StoredBlock>,
}

impl Prepared {
    /// The output of a batch from the image and the census of each of its images.
    fn of(images: Vec<(PreparedImage, Census)>) -> Self {
        let mut blocks: BTreeMap<u64, BlockCount> = BTreeMap::new();
        let images = images
            .into_iter()
            .map(|(image, census)| {
                for (k, n) in &census.blocks {
                    blocks.entry(*k).or_default().merge(n);
                }
                image
            })
            .collect();
        Prepared { images, blocks: blocks.iter().map(|(k, n)| tiles::stored(*k, n)).collect() }
    }
}

/// The batches of the re-filter: the images of each, its rounds (none: no re-filter), with the
/// memory it reserves.
type Batches = Vec<tiles::Batch>;

/// What the layers of a plan read of their neighbours (pxc-j87w): the blocks of each layer, and
/// what each of its block rows reads; none without the second depth filter.
#[derive(Default)]
struct PlanParts {
    blocks: Vec<(DepthView, parts::DepthBlocks, MapWindow)>,
    rows: Vec<tiles::RowParts>,
}

impl PlanParts {
    fn geometry(&self) -> Vec<parts::Geometry<'_>> {
        self.blocks
            .iter()
            .map(|(view, blocks, window)| parts::Geometry { view, window: *window, blocks })
            .collect()
    }

    /// What each block of layer `k` reads of its neighbours `list` ([`parts::cell_parts`]).
    fn cells(&self, k: usize, list: &[u32]) -> Vec<Vec<Option<MapWindow>>> {
        let list: Vec<usize> = list.iter().map(|n| *n as usize).collect();
        parts::cell_parts(&self.geometry(), k, &list)
    }
}

/// What each layer of a plan reads of its neighbours, by block row of its raster (pxc-j87w).
fn plan_row_parts(
    store: &dyn ArtifactStore,
    plan: &CloudPlan,
    fusion: &FusionParams,
) -> Result<PlanParts, StageError> {
    match (&plan.layer_blocks, fusion.refilter) {
        (_, false) => Ok(PlanParts::default()),
        (None, true) => Err(StageError::Invalid("the plan has no blocks of its layers".into())),
        (Some(name), true) => {
            let blocks = layer_blocks(store, name)?;
            if blocks.len() != plan.layers.len() || plan.neighbours.len() != plan.layers.len() {
                return Err(StageError::Invalid("the plan's layers and their blocks differ".into()));
            }
            let mut out = PlanParts { blocks, rows: Vec::new() };
            let geometry = out.geometry();
            let _span = tracing::info_span!("row_parts", layers = geometry.len()).entered();
            let rows = plan
                .neighbours
                .par_iter()
                .enumerate()
                .map(|(k, list)| {
                    let list: Vec<usize> = list.iter().map(|n| *n as usize).collect();
                    let b = geometry[k].blocks;
                    tiles::RowParts {
                        side: b.side,
                        cols: b.cols,
                        rows: parts::row_parts(&geometry, k, &list),
                    }
                })
                .collect();
            out.rows = rows;
            Ok(out)
        }
    }
}

/// Round 2 of the stage's plan, the batches of the second depth filter and of the census, for a
/// job on the node `whole` in `lanes` parts, `batch_pixels` the internal control
/// [`PARAM_BATCH_PIXELS`]: the maps a batch reads at once, the neighbours it draws at once, the
/// CPU slots of a batch, and each batch with its rounds and its memory.
fn plan_batches(
    (plan, fusion, read): (&CloudPlan, &FusionParams, &PlanParts),
    (whole, lanes): (&Resources, u64),
    batch_pixels: u64,
) -> Result<(u64, u64, u32, Batches), StageError> {
    let node = tiles::part(whole, lanes);
    let largest = plan
        .items
        .iter()
        .flat_map(|i| &i.views)
        .map(|v| u64::from(v.width) * u64::from(v.height))
        .max()
        .unwrap_or(0);
    // The widest map: the device's tables hold 2 bytes of weight code a pixel up to about 12 800
    // pixels, 4 past it ([`parallaxcraft_fusion::refilter::gpu::table_bytes_per_pixel`]).
    let widest = plan.items.iter().flat_map(|i| &i.views).map(|v| v.width).max().unwrap_or(0);
    let budget = tiles::task_budget(&node).saturating_sub(TASK_MEMORY_BASE);
    let on_gpu = node.gpu_memory > 0;
    let gpu_memory = node.gpu_memory - node.gpu_memory / 8;
    let own_pixels: Vec<u64> = plan.layer_own.iter().map(|[w, h]| u64::from(*w) * u64::from(*h)).collect();
    let planned = |node: &Resources| -> Result<(u64, u64, Batches), StageError> {
        let threads = tiles::threads(node);
        // The maps read at once, and on the CPU the reference rasters of neighbours drawn at once
        // (a longer list is drawn into bands of rows), each within a quarter of the room; on the
        // GPU the layers on their way to the device. A batch reads its maps, then draws them with
        // the reads done: the larger of the two steps beside what it holds, not their sum
        // (pxc-j87w).
        let reads = tiles::reads_at_once(budget, tiles::READ_BYTES_PER_PIXEL * largest, threads);
        let drawn = tiles::reads_at_once(budget, tiles::DRAWN_BYTES_PER_PIXEL * largest, 2 * threads);
        let drawn_bytes = drawn * tiles::DRAWN_BYTES_PER_PIXEL * largest;
        let read_bytes = reads * tiles::READ_BYTES_PER_PIXEL * largest;
        let fixed = TASK_MEMORY_BASE + read_bytes.max(if on_gpu { tiles::UPLOAD_BYTES } else { drawn_bytes });
        let room = tiles::task_budget(node).saturating_sub(fixed);
        let groups = if fusion.refilter {
            let mut layers: Vec<Vec<usize>> = vec![Vec::new(); plan.items.len()];
            for (l, i) in plan.layers.iter().enumerate() {
                let slot = layers
                    .get_mut(*i as usize)
                    .ok_or_else(|| StageError::Invalid("a layer of no plan item".into()))?;
                slot.push(l);
            }
            let costs = (tiles::HELD_BYTES_PER_PIXEL, tiles::OWN_BYTES_PER_PIXEL);
            let room = room.min(batch_pixels.saturating_mul(tiles::HELD_BYTES_PER_PIXEL));
            let cells = |k: usize| read.cells(k, plan.neighbours.get(k).map_or(&[][..], Vec::as_slice));
            let lists = (plan.neighbours.as_slice(), read.rows.as_slice(), &cells as tiles::Cells<'_>);
            // On the GPU each round is one batch of the device's kernel in the GPU memory of the
            // part, packed as the device packs it: the batch's own layers in their bounds, each
            // other layer the part of its depths that the round holds. A round past it (one block
            // of a map that reads too much) runs on the CPU and holds its drawings on the host.
            let device = |ls: &[usize], decided: &[usize], boxes: &BTreeMap<usize, MapWindow>| {
                let mut set: Vec<usize> = decided
                    .iter()
                    .flat_map(|k| {
                        let list = plan.neighbours.get(*k).map_or(&[][..], Vec::as_slice);
                        std::iter::once(*k).chain(list.iter().map(|j| *j as usize))
                    })
                    .filter(|j| ls.contains(j) || boxes.contains_key(j))
                    .collect();
                set.sort_unstable();
                set.dedup();
                let slots: Vec<(u32, u32)> = set
                    .iter()
                    .map(|j| match boxes.get(j).filter(|_| !ls.contains(j)) {
                        None => plan.layer_own.get(*j).map_or((1, 1), |[w, h]| (*w, *h)),
                        Some(part) => {
                            let drawn = read.blocks.get(*j).map_or(*part, |(_, _, w)| *w);
                            part.meet(&drawn).map_or((1, 1), |w| (w.width, w.height))
                        }
                    })
                    .collect();
                let refs = || decided.iter().map(|k| own_pixels.get(*k).copied().unwrap_or(0));
                let refs = (refs().sum(), refs().max().unwrap_or(0));
                parallaxcraft_fusion::refilter::gpu::round_fits(&slots, refs, (gpu_memory, widest))
            };
            let device = on_gpu.then_some(&device as tiles::Device<'_>);
            tiles::batches(&layers, lists, &own_pixels, costs, (room, device))
                .into_iter()
                .map(|(b, rounds, bytes)| {
                    let ls: Vec<usize> = b.iter().flat_map(|i| layers[*i].iter().copied()).collect();
                    let off = |r: &Round| {
                        let boxes = r.parts.iter().filter_map(|(j, w)| w.map(|w| (*j, w))).collect();
                        let decided: Vec<usize> = r.units.iter().map(|(w, _)| ls[*w]).collect();
                        device.is_some_and(|fit| !fit(&ls, &decided, &boxes))
                    };
                    let fallback = if rounds.iter().any(off) {
                        drawn_bytes.saturating_sub(fixed - TASK_MEMORY_BASE)
                    } else {
                        0
                    };
                    (b, rounds, fixed + bytes + fallback)
                })
                .collect()
        } else {
            let read = TASK_MEMORY_BASE + reads * tiles::SAMPLE_MAP_BYTES_PER_PIXEL * largest;
            vec![((0..plan.items.len()).collect::<Vec<_>>(), Vec::new(), read)]
        };
        Ok((reads, drawn, groups))
    };
    let (mut reads, mut drawn, mut groups) = planned(&node)?;
    let mut slots = node.cpu;
    // Two batches side by side where the GPU memory split them (pxc-70qv): a batch holds the
    // device's memory only under the lease ([`PrepareTask`]), so two of the whole node's GPU room
    // are in flight, each on half the CPU slots: one reads and makes its layers while the other
    // draws. Only where the batches stay those of the whole node's slots (the GPU room bounds them,
    // not the host) and two of them fit the node's memory together; else one at a time on every
    // slot.
    if on_gpu && fusion.refilter && lanes == 1 && groups.len() > 1 {
        let pair = tiles::part(whole, 2);
        let (r, d, g) = planned(&Resources { cpu: pair.cpu, ..node })?;
        let same = g.iter().map(|(b, r, _)| (b, r)).eq(groups.iter().map(|(b, r, _)| (b, r)));
        let mut largest: Vec<u64> = g.iter().map(|(_, _, m)| *m).collect();
        largest.sort_unstable_by(|a, b| b.cmp(a));
        let two = largest.iter().take(2).sum::<u64>();
        if same && two <= tiles::task_budget(&node) {
            (reads, drawn, groups) = (r, d, g);
            slots = pair.cpu;
        }
    }
    Ok((reads, drawn, slots, groups))
}

/// The CPU slots of a task sized to a part of the node ([`PARAM_SLOTS`]); none: every slot.
fn slots_of(params: &BTreeMap<String, String>) -> Option<u32> {
    params.get(PARAM_SLOTS)?.parse().ok().filter(|n| *n > 0)
}

/// The plan items of a task parameter: indices, comma separated.
fn items_param(params: &BTreeMap<String, String>, plan: &CloudPlan) -> Result<Vec<usize>, TaskFailure> {
    let text = params.get(PARAM_IMAGES).ok_or_else(|| wrong_input("a batch names no images"))?;
    let items: Vec<usize> = text
        .split(',')
        .map(|t| t.parse::<usize>().ok().filter(|i| *i < plan.items.len()))
        .collect::<Option<_>>()
        .ok_or_else(|| wrong_input(format!("the images {text:?} are not items of the plan")))?;
    if items.is_empty() || !items.is_sorted() {
        return Err(wrong_input(format!("the images {text:?} are not in order")));
    }
    Ok(items)
}

/// One image of a batch and its census, from its sample maps (virtual views over the places of
/// the physical image, with its lens at the map size).
fn census_of(
    source: &StoreSource,
    i: usize,
    maps: &[SampleMap],
    lattice: &Lattice,
    block: u64,
    held: Vec<ContentHash>,
) -> Result<(PreparedImage, Census), TaskFailure> {
    let lens = if maps.len() > 1 { source.colour_frame(i)?.map(|f| f.camera) } else { None };
    let c = census(maps, lens.as_ref(), &source.dp, lattice, block);
    let image = PreparedImage {
        item: i as u32,
        maps: held,
        samples: c.samples,
        outside: c.outside,
        window: maps.iter().map(|m| u64::from(m.window[2]) * u64::from(m.window[3])).max().unwrap_or(0),
    };
    Ok((image, c))
}

/// A batch of images: their maps after the second depth filter (with it), stored, and the
/// census of their samples. The re-filter holds only the maps of the batch and of their
/// neighbours; the census one image's sample maps for each thread.
fn prepare(plan: &CloudPlan, env: &dyn TaskEnv, input: &TaskInput) -> Result<Prepared, TaskFailure> {
    let params = plan_params(plan)?;
    let dp = DepthParams::from_canonical(&plan.depth_params).map_err(wrong_input)?;
    let lattice = Lattice::new(plan.volume, plan.cell, params.max_cells_per_axis)
        .map_err(|e| wrong_input(format!("the plan's lattice: {e}")))?;
    let block = tiles::block_size(&lattice);
    let items = items_param(&input.params, plan)?;
    let source = StoreSource { env, input, plan, dp };
    let failed = |e: FuseError<TaskFailure>| match e {
        FuseError::Source(e) => e,
        FuseError::Fusion(FusionError::Cancelled) => TaskFailure::Cancelled,
        FuseError::Fusion(e) => wrong_input(e.to_string()),
    };
    if !params.refilter {
        let images = items
            .par_iter()
            .map(|i| {
                env.check_cancel()?;
                census_of(&source, *i, &source.views(*i)?, &lattice, block, Vec::new())
            })
            .collect::<Result<_, TaskFailure>>()?;
        return Ok(Prepared::of(images));
    }
    if plan.layers.len() != plan.neighbours.len() {
        return Err(wrong_input("the plan's layers and neighbour lists differ in number"));
    }
    let images: Vec<usize> = plan.layers.iter().map(|i| *i as usize).collect();
    let wanted: Vec<usize> = (0..images.len()).filter(|l| items.binary_search(&images[*l]).is_ok()).collect();
    let lists: Vec<Vec<usize>> =
        wanted.iter().map(|l| plan.neighbours[*l].iter().map(|n| *n as usize).collect()).collect();
    let start = std::time::Instant::now();
    let pace = pace_of(&input.params)?;
    let rounds = rounds_of(&input.params, &wanted, &lists)?;
    let refiltered = tracing::info_span!("refilter", on_gpu = input.on_gpu(), rounds = rounds.len())
        .in_scope(|| {
            if input.on_gpu() {
                // The device opens beside the reads; the lease is taken once the layers of a round
                // are made and held to its drawings' end (plans/speed.md §S3 "Who holds the GPU
                // when"), so a batch reads beside another's passes.
                env.gpu_runner()?;
                let budget = input
                    .params
                    .get(PARAM_GPU_MEMORY)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(parallaxcraft_fusion::refilter::gpu::GPU_MEMORY);
                refilter_layers_gpu(
                    &source,
                    params.see_through,
                    &images,
                    (&wanted, &lists),
                    &rounds,
                    pace,
                    || env.gpu(),
                    budget,
                    REFILTER_PASS_MAPS,
                    env.cancel(),
                )
                .map_err(|e| match e {
                    GpuFuseError::Gpu(e) => e.into(),
                    GpuFuseError::Fuse(e) => failed(e),
                })
            } else {
                refilter_layers(&source, params.see_through, &images, (&wanted, &lists), &rounds, pace)
                    .map_err(failed)
            }
        })?;
    let c = refiltered.counts;
    tracing::info!(
        input = c.input,
        filled = c.filled,
        kept = c.kept,
        edge = c.edge,
        no_surface = c.no_surface,
        depth = c.depth,
        normal = c.normal,
        unsupported = c.unsupported,
        neighbours = c.neighbours,
        "second depth filter"
    );
    env.count(STAT_REFILTER_MS, start.elapsed().as_millis() as u64);
    for (name, ms) in STAT_REFILTER_PARTS.iter().zip(refiltered.times.ms()) {
        env.count(name, ms);
    }
    for (name, px) in STAT_REFILTER_HELD.iter().zip(refiltered.times.parts()) {
        env.count(name, px);
    }
    env.count(STAT_REFILTER_KEPT, c.kept);
    env.count(STAT_REFILTER_INPUT, c.input);
    // The maps of each image, in layer order.
    let mut by_item: BTreeMap<usize, Vec<CleanMap>> = items.iter().map(|i| (*i, Vec::new())).collect();
    for (l, map) in wanted.iter().zip(refiltered.maps) {
        by_item.entry(images[*l]).or_default().push(map);
    }
    let images = by_item
        .into_par_iter()
        .map(|(i, maps)| {
            env.check_cancel()?;
            let held =
                maps.iter().map(|m| clean::put(env.store(), env.scope(), m)).collect::<Result<_, _>>()?;
            let samples: Vec<SampleMap> = maps.iter().map(|m| m.sample_map(&dp)).collect();
            census_of(&source, i, &samples, &lattice, block, held)
        })
        .collect::<Result<_, TaskFailure>>()?;
    Ok(Prepared::of(images))
}

impl TaskKind for PrepareTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c06.prepare",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        fusion_values(settings)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the output of the plan task"));
        };
        let PlanOutcome::Plan(plan) = get_json::<PlanOutcome>(env.store(), plan, PLAN_KIND)? else {
            return Err(wrong_input("a batch of a refused plan"));
        };
        let prepared = prepare(&plan, env, input)?;
        let held = Names::needs(prepared.images.iter().flat_map(|i| i.maps.iter().copied()));
        put_json(env.store(), env.scope(), PREPARED_KIND, &prepared, &held)
    }

    /// The CPU slots of its part of the node.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { cpu: slots_of(params).unwrap_or(u32::MAX), ..Resources::TASK_DEFAULT }]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_GPU_MEMORY)?.parse().ok()
    }

    fn gpu_slots(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        slots_of(params)
    }

    /// `refilter_layers_gpu` takes the lease after the batch's layers are read and made, makes
    /// every device buffer of the drawings under it and drops it before the census (pxc-x989).
    fn gpu_memory_under_lease(&self) -> bool {
        true
    }

    /// Steps 3 to 6 of the second depth filter on the GPU (plans/speed.md §S4 "C6 dense cloud").
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_fusion::refilter::gpu::KERNEL)
    }

    /// Only the tiles read the maps of a batch; the product holds none of them.
    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }
}

/// The fusion input of a tile with the second depth filter: the maps after it, as the batches
/// stored them, read one image at a time (the photos for colour from the plan's source).
///
/// A map is read, and its samples made, only over the pixels that the tile's box can reach
/// ([`within_box`]; the bands of those rows, [`clean::read`]): every place the tile's steps look
/// up, or whose samples it gathers, lies in that box, so the cloud is the one of the whole maps.
/// What the image saw is read only by the step that votes with it (refine).
struct CleanSource<'a> {
    base: StoreSource<'a>,
    maps: Vec<&'a [ContentHash]>,
    /// The corners of the box of the places the tile reads ([`Tile::corners`]).
    reads: [Vector3<f64>; 8],
}

/// The pixels a sample map needs around the box's outline: the owner pixel of a lookup rounds,
/// its bilinear neighbours are one further, their radius reads the ring around them, and the
/// gathered samples' continuity their neighbours; one more for the rounding of the box.
const BOX_MARGIN_PIXELS: f64 = 4.0;

/// The pixels `[x0, y0, x1, y1)` of `view` that the box of `corners` (internal frame) projects
/// into, grown by [`BOX_MARGIN_PIXELS`] and clipped to the raster; the whole raster when a corner
/// lies behind the camera (the box then reaches to the camera plane).
fn within_box(view: &DepthView, corners: &[Vector3<f64>; 8]) -> [u32; 4] {
    let whole = [0, 0, view.width, view.height];
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for c in corners {
        let Some((u, v)) = view.project(&view.pose.scene_to_camera(c)) else { return whole };
        lo = [lo[0].min(u), lo[1].min(v)];
        hi = [hi[0].max(u), hi[1].max(v)];
    }
    let clip = |x: f64, end: u32| x.clamp(0.0, f64::from(end)) as u32;
    [
        clip((lo[0] - BOX_MARGIN_PIXELS).floor(), view.width),
        clip((lo[1] - BOX_MARGIN_PIXELS).floor(), view.height),
        clip((hi[0] + BOX_MARGIN_PIXELS).ceil() + 1.0, view.width),
        clip((hi[1] + BOX_MARGIN_PIXELS).ceil() + 1.0, view.height),
    ]
}

/// The footprint of a tile in each image that can see it, in the image order of its fusion
/// ([`parallaxcraft_fusion::cloud::seeing`]): the pixels of its sample maps there, those of each
/// view within the tile's read box ([`within_box`]), at most the window of the image's depths
/// (`windows`, by plan item: [`PreparedImage::window`]).
fn footprints(plan: &CloudPlan, lattice: &Lattice, tile: &Tile, windows: &[u64]) -> Vec<u64> {
    let corners = tile.corners(lattice);
    plan.items
        .iter()
        .zip(windows)
        .filter(|(item, _)| {
            item.views.iter().any(|v| parallaxcraft_fusion::cloud::view_sees_box(v, &corners))
        })
        .map(|(item, window)| {
            let within: u64 = item
                .views
                .iter()
                .map(|v| {
                    let [x0, y0, x1, y1] = within_box(v, &corners);
                    u64::from(x1.saturating_sub(x0)) * u64::from(y1.saturating_sub(y0))
                })
                .sum();
            within.min(*window)
        })
        .collect()
}

impl CleanSource<'_> {
    /// The maps of image `i` around the tile's box, with what it saw where `seen` asks.
    fn read(&self, i: usize, seen: bool) -> Result<Vec<clean::Part>, TaskFailure> {
        let _read = tracing::info_span!("clean.read").entered();
        let within = |view: &DepthView| within_box(view, &self.reads);
        self.maps[i].iter().map(|m| clean::read(self.base.env.store(), m, within, seen)).collect()
    }

    fn samples(&self, maps: &[clean::Part]) -> Vec<SampleMap> {
        let _made = tracing::info_span!("clean.sample").entered();
        maps.iter().map(|m| m.map.sample_map_part(&self.base.dp, m.part)).collect()
    }

    /// What the image saw over each whole view (0 outside the part read); None where a map
    /// holds none.
    fn seen_of(maps: &[clean::Part]) -> Option<Vec<Vec<f32>>> {
        maps.iter().map(|m| (!m.map.seen.is_empty()).then(|| m.map.seen_whole())).collect()
    }
}

impl FusionSource for CleanSource<'_> {
    type Error = TaskFailure;

    fn images(&self) -> usize {
        self.maps.len()
    }

    fn views(&self, i: usize) -> Result<Vec<SampleMap>, TaskFailure> {
        Ok(self.samples(&self.read(i, false)?))
    }

    fn seen(&self, i: usize) -> Result<Option<Vec<Vec<f32>>>, TaskFailure> {
        Ok(Self::seen_of(&self.read(i, true)?))
    }

    fn views_seen(&self, i: usize) -> Result<(Vec<SampleMap>, Option<Vec<Vec<f32>>>), TaskFailure> {
        let maps = self.read(i, true)?;
        let seen = Self::seen_of(&maps);
        Ok((self.samples(&maps), seen))
    }

    fn colour(&self, i: usize) -> Result<ColourImage, TaskFailure> {
        self.base.colour(i)
    }

    fn colour_frame(&self, i: usize) -> Result<Option<ColourFrame>, TaskFailure> {
        self.base.colour_frame(i)
    }

    fn colour_in(&self, i: usize, window: Window) -> Result<ColourImage, TaskFailure> {
        self.base.colour_in(i, window)
    }

    fn colour_loads(&self) -> Option<usize> {
        self.base.colour_loads()
    }

    fn cancelled(&self) -> bool {
        self.base.cancelled()
    }
}

/// The fusion input read from the store: one physical image at a time.
struct StoreSource<'a> {
    env: &'a dyn TaskEnv,
    input: &'a TaskInput,
    plan: &'a CloudPlan,
    dp: DepthParams,
}

impl StoreSource<'_> {
    /// The lens model at the level (fisheye too): colours are read along the actual ray.
    fn level_camera(&self, i: usize) -> Result<parallaxcraft_camera::Camera, TaskFailure> {
        parallaxcraft_mvs::view::level_model_camera(&self.plan.items[i].camera, self.plan.size_level)
            .map_err(|e| wrong_input(e.to_string()))
    }

    /// The colour of image `i` at the plan's level: the whole raster, or only `window` of it.
    /// A tile decodes the photo under its window and converts only that part to linear light;
    /// nothing is kept in the scratch cache. Each tile reads every photo that sees it, and the
    /// next tile reads them again: a cache that did not hold them all pushed out each level before
    /// its next read (gopro-415: each tile wrote 48-67 GB of levels and decoded photos and found
    /// none), and where the cache held a fixed part of them, the hits (a whole level of 81 MB read
    /// and checked) were slower than the window reads (a tile's colour 17.5 s against 11.3 s;
    /// pxc-xj72).
    fn read_colour(&self, i: usize, window: Option<Window>) -> Result<ColourImage, TaskFailure> {
        let item = &self.plan.items[i];
        let at = photo::locate(self.env, self.input, item.image.hash)?;
        let photo = at.pinned(item.image.hash, PHOTO_LIMIT);
        let size = (item.camera.width, item.camera.height);
        let level = self.plan.size_level;
        let failed = |e: PhotoError| match e {
            PhotoError::Failure(f) => f,
            PhotoError::Decode(e) => wrong_input(format!("{}/{}: {e}", at.root, at.path)),
        };
        let camera = self.level_camera(i)?;
        let image = match window {
            Some(window) => {
                let rgb = photo::linear_colour_window(
                    self.env,
                    &photo,
                    &DecodeLimits::default(),
                    size,
                    level,
                    &window,
                )
                .map_err(failed)?
                .map_err(wrong_input)?;
                let (width, height) = level_size(size.0, size.1, level);
                ColourImage { camera, pose: item.pose, width, height, window, rgb }
            }
            None => {
                let (width, height, rgb) =
                    photo::linear_colour(self.env, &photo, &DecodeLimits::default(), size, level)
                        .map_err(failed)?
                        .map_err(wrong_input)?;
                ColourImage::whole(camera, item.pose, width, height, rgb)
            }
        };
        Ok(image)
    }

    /// The maps of physical image `i`, by view id: each with its first `levels` stored levels
    /// (at least the finest), as sample maps.
    fn read(&self, i: usize, levels: usize) -> Result<Vec<Vec<SampleMap>>, TaskFailure> {
        self.read_with(i, levels, |map, l| SampleMap::of_level(map, l, &self.dp))
    }

    /// The maps of physical image `i`, by view id: each with its first `levels` stored levels
    /// (at least the finest), each made by `of` (None: the map has no such level).
    fn read_with<T>(
        &self,
        i: usize,
        levels: usize,
        of: impl Fn(&DepthMap, usize) -> Option<T>,
    ) -> Result<Vec<Vec<T>>, TaskFailure> {
        let item = &self.plan.items[i];
        let mut out = Vec::new();
        for name in &item.maps {
            let bytes = self.env.store().get(name, &READ_BUDGET)?;
            let map =
                DepthMap::decode(name, &bytes).map_err(|e| wrong_input(format!("the map {name}: {e}")))?;
            let h = &map.header;
            if h.frame != self.plan.frame || h.image != item.image || h.work_volume != self.plan.volume {
                return Err(wrong_input(format!("the map {name} is not the one the plan bound")));
            }
            let stored: Vec<T> = (0..levels).map_while(|l| of(&map, l)).collect();
            if stored.is_empty() {
                return Err(wrong_input(format!("the map {name} has no stored level")));
            }
            out.push(stored);
        }
        Ok(out)
    }
}

impl FusionSource for StoreSource<'_> {
    type Error = TaskFailure;

    fn images(&self) -> usize {
        self.plan.items.len()
    }

    fn views(&self, i: usize) -> Result<Vec<SampleMap>, TaskFailure> {
        self.read(i, 1).map(|views| views.into_iter().flatten().collect())
    }

    fn levels(&self, i: usize) -> Result<Vec<Vec<SampleMap>>, TaskFailure> {
        self.read(i, STORED_LEVELS)
    }

    /// The levels as grids straight from the stored levels: the same depths and normal codes as
    /// grids of [`FusionSource::levels`], without each level's points, normals and radii. Each map
    /// is read in ranges: its head, header and tile indexes, then only the tiles that hold a
    /// sample, each chunk checked once; the normals only of the finest level, with `normals`.
    fn grids(&self, i: usize, normals: bool) -> Result<Vec<Vec<LevelGrid>>, TaskFailure> {
        self.grids_within(i, normals, &[])
    }

    /// [`FusionSource::grids`] of a map held as a part reads only the filled tiles that meet the
    /// pixels of [`part_reads`] of each level (pxc-a0nl: a round of a small node decoded each
    /// neighbour's whole map to cut a part of it).
    fn grids_within(
        &self,
        i: usize,
        normals: bool,
        parts: &[Option<MapWindow>],
    ) -> Result<Vec<Vec<LevelGrid>>, TaskFailure> {
        let item = &self.plan.items[i];
        let store = self.env.store();
        let mut out = Vec::with_capacity(item.maps.len());
        for (k, name) in item.maps.iter().enumerate() {
            let bad = |e: DepthError| wrong_input(format!("the map {name}: {e}"));
            let mut map = store.open_container(name, &READ_BUDGET)?;
            MapChunks::open(map.head()).map_err(bad)?;
            let levels = 0..STORED_LEVELS as u32;
            let ids: Vec<u32> =
                std::iter::once(MapChunks::HEADER).chain(levels.clone().map(MapChunks::index_id)).collect();
            let first = map.chunks(&ids, &READ_BUDGET)?;
            let Some((json, indexes)) = first.split_first() else {
                return Err(wrong_input(format!("the map {name}: a short read")));
            };
            let header = MapChunks::header(json).map_err(bad)?;
            if header.frame != self.plan.frame
                || header.image != item.image
                || header.work_volume != self.plan.volume
            {
                return Err(wrong_input(format!("the map {name} is not the one the plan bound")));
            }
            let indexes: Vec<Vec<TileSummary>> = levels
                .clone()
                .zip(indexes)
                .map(|(l, bytes)| MapChunks::index(&header, l, bytes))
                .collect::<Result<_, _>>()
                .map_err(bad)?;
            let sizes: Vec<(u32, u32)> = levels
                .clone()
                .map(|l| MapChunks::grid(&header, l).map(|g| (g.width, g.height)))
                .collect::<Result<_, _>>()
                .map_err(bad)?;
            let tiles: Vec<Vec<usize>> = match parts.get(k).copied().flatten() {
                None => indexes.iter().map(|x| MapChunks::filled_tiles(x)).collect(),
                Some(part) => levels
                    .clone()
                    .zip(&indexes)
                    .zip(part_reads(&part, &sizes))
                    .map(|((l, x), within)| MapChunks::filled_tiles_within(&header, l, x, within))
                    .collect::<Result<_, _>>()
                    .map_err(bad)?,
            };
            let ids: Vec<u32> = levels
                .clone()
                .zip(&tiles)
                .flat_map(|(l, ks)| ks.iter().map(move |k| MapChunks::tile_id(l, *k)))
                .collect();
            // Each level's grid over the box of its tiles read and what the fill can give it.
            let read: Vec<[u32; 4]> = levels
                .clone()
                .zip(&tiles)
                .map(|(l, ks)| MapChunks::tiles_box(&header, l, ks))
                .collect::<Result<_, _>>()
                .map_err(bad)?;
            let areas = grid_areas(&read, &sizes);
            let chunks = map.chunks(&ids, &READ_BUDGET)?;
            drop(map);
            let mut chunks: &[Vec<u8>] = &chunks;
            let mut grids = Vec::with_capacity(STORED_LEVELS);
            for ((l, (index, ks)), area) in levels.zip(indexes.iter().zip(&tiles)).zip(areas) {
                let (these, rest) = chunks.split_at_checked(ks.len()).unwrap_or((chunks, &[]));
                chunks = rest;
                let these: Vec<&[u8]> = these.iter().map(Vec::as_slice).collect();
                let pixels = (area[2] - area[0]) as usize * (area[3] - area[1]) as usize;
                let room = sizes[l as usize].0 as usize * sizes[l as usize].1 as usize;
                let (depth, normal) = grid_buffers(pixels, room, normals && l == 0);
                let raster = MapChunks::raster_of(&header, l, index, (ks, &these), area, depth, normal)
                    .map_err(bad)?;
                let view = header.view.at_level(l, raster.width, raster.height);
                grids.push(LevelGrid::of_raster(view, raster));
            }
            out.push(grids);
        }
        Ok(out)
    }

    fn colour(&self, i: usize) -> Result<ColourImage, TaskFailure> {
        self.read_colour(i, None)
    }

    fn colour_frame(&self, i: usize) -> Result<Option<ColourFrame>, TaskFailure> {
        let item = &self.plan.items[i];
        let (width, height) = level_size(item.camera.width, item.camera.height, self.plan.size_level);
        Ok(Some(ColourFrame { camera: self.level_camera(i)?, pose: item.pose, width, height }))
    }

    fn colour_in(&self, i: usize, window: Window) -> Result<ColourImage, TaskFailure> {
        self.read_colour(i, Some(window))
    }

    /// The photos the plan gave the task to decode at once (more than its map reads where the
    /// budget holds them).
    fn colour_loads(&self) -> Option<usize> {
        self.input.params.get(PARAM_PHOTO_LOADS)?.parse().ok().filter(|n| *n > 0)
    }

    fn cancelled(&self) -> bool {
        self.env.cancel().load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The most points in one block of the product.
pub const BLOCK_POINTS: usize = 1 << 16;

/// The step of the stored positions of the cloud in `volume`: its diagonal bounds the extent of
/// its points on any axis (block.rs).
/// Drops the points whose stored position (on the cloud's `step`, [`on_step`]) leaves the work
/// volume of `lattice`, and gives their number: the fusion keeps a point inside the volume, and
/// one within half a step of a face can round out of it, which the cloud's check refuses
/// (pxc-vgeg).
fn drop_outside_on_step(points: &mut Vec<Point>, lattice: &Lattice, step: f64) -> u64 {
    let before = points.len();
    points.retain(|p| lattice.contains(on_step(p.position, step)));
    (before - points.len()) as u64
}

fn position_step_of(volume: &VolumeBox) -> f64 {
    let d = (0..3).map(|a| (volume.max[a] - volume.min[a]).powi(2)).sum::<f64>().sqrt();
    parallaxcraft_pointcloud::block::position_step(d)
}

fn bounds(positions: &[[f64; 3]]) -> [[f64; 3]; 2] {
    let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for p in positions {
        for a in 0..3 {
            b[0][a] = b[0][a].min(p[a]);
            b[1][a] = b[1][a].max(p[a]);
        }
    }
    b
}

/// Adds the counts of a tile.
fn add_counts(to: &mut FusionCounts, tile: &FusionCounts) {
    let FusionCounts {
        samples,
        samples_outside,
        groups,
        rejected_inseparable,
        rejected_unsupported,
        rejected_outside,
        thinned,
        uncoloured,
        seen_through,
    } = *tile;
    to.samples += samples;
    to.samples_outside += samples_outside;
    to.groups += groups;
    to.rejected_inseparable += rejected_inseparable;
    to.rejected_unsupported += rejected_unsupported;
    to.rejected_outside += rejected_outside;
    to.thinned += thinned;
    to.uncoloured += uncoloured;
    to.seen_through += seen_through;
}

/// A fusion that ended without a cloud, on either variant: a refusal of the request or a failure.
fn fuse_failed(e: FuseError<TaskFailure>) -> Result<FuseOutcome, TaskFailure> {
    match e {
        FuseError::Source(e) => Err(e),
        FuseError::Fusion(FusionError::Cancelled) => Err(TaskFailure::Cancelled),
        FuseError::Fusion(FusionError::TooLarge(detail)) => Ok(FuseOutcome::TooLarge { detail }),
        FuseError::Fusion(FusionError::Input(e)) => Err(wrong_input(e)),
    }
}

/// The statistics of a GPU attempt.
fn record(env: &dyn TaskEnv, report: &Report) {
    env.count(STAT_CPU_NODES, report.cpu_nodes);
    env.count(STAT_GPU_BYTES, report.gpu_bytes);
    env.count(STAT_SLABS, u64::from(report.slabs[1]));
    env.count(STAT_MAP_BATCHES, u64::from(report.batches[0]));
    env.count(STAT_PHOTO_BATCHES, u64::from(report.batches[1]));
    record_times(env, &report.steps);
}

/// The time of each step, on either variant.
fn record_times(env: &dyn TaskEnv, s: &StepTimes) {
    for (name, time) in STAT_STEP_MS.iter().zip([s.gather, s.group, s.support, s.thin, s.colour, s.refine]) {
        env.count(name, time.as_millis() as u64);
    }
}

/// The tile of a task parameter: its owned nodes `x0 x1 y0 y1 z0 z1`, within the lattice.
fn tile_param(params: &BTreeMap<String, String>, lattice: &Lattice) -> Result<Tile, TaskFailure> {
    let text = params.get(PARAM_TILE).ok_or_else(|| wrong_input("a fuse task names no tile"))?;
    let v: Vec<u64> = text
        .split(' ')
        .map(|t| t.parse::<u64>().ok())
        .collect::<Option<_>>()
        .ok_or_else(|| wrong_input(format!("the tile {text:?} is not six node indices")))?;
    let nodes = lattice.nodes();
    let tile = match v.as_slice() {
        [x0, x1, y0, y1, z0, z1] => Tile { nodes: [[*x0, *x1], [*y0, *y1], [*z0, *z1]] },
        _ => return Err(wrong_input(format!("the tile {text:?} is not six node indices"))),
    };
    if (0..3).any(|a| tile.nodes[a][0] >= tile.nodes[a][1] || tile.nodes[a][1] > nodes[a]) {
        return Err(wrong_input(format!("the tile {text:?} is not a box of the lattice")));
    }
    Ok(tile)
}

fn tile_text(tile: &Tile) -> String {
    let [[x0, x1], [y0, y1], [z0, z1]] = tile.nodes;
    format!("{x0} {x1} {y0} {y1} {z0} {z1}")
}

/// What each step of a fuse tile holds beside its samples, as its task parameter [`PARAM_STEPS`].
fn steps_text(steps: &[u64; tiles::FUSE_STEPS]) -> String {
    steps.map(|b| b.to_string()).join(" ")
}

/// The fusion of one tile of a plan: runs the kernel (its GPU variant when `on_gpu`) over the
/// images that can see the tile and writes its blocks. Both variants give the product of
/// [`KERNEL`] (the GPU's within the band of its check row): the header names that method.
fn fuse_plan(
    plan: &CloudPlan,
    prepared: &[Prepared],
    env: &dyn TaskEnv,
    input: &TaskInput,
) -> Result<FuseOutcome, TaskFailure> {
    let on_gpu = input.on_gpu();
    let dp = DepthParams::from_canonical(&plan.depth_params).map_err(wrong_input)?;
    let params = plan_params(plan)?;
    let lattice = match Lattice::new(plan.volume, plan.cell, params.max_cells_per_axis) {
        Ok(l) => l,
        Err(FusionError::TooLarge(detail)) => return Ok(FuseOutcome::TooLarge { detail }),
        Err(e) => return Err(wrong_input(e.to_string())),
    };
    let tile = tile_param(&input.params, &lattice)?;
    let first = input.params.get(PARAM_FIRST).is_some_and(|v| v == "true");
    // The batches' images by plan item.
    let mut images: Vec<Option<&PreparedImage>> = vec![None; plan.items.len()];
    for p in prepared.iter().flat_map(|p| &p.images) {
        let slot =
            images.get_mut(p.item as usize).ok_or_else(|| wrong_input("a batch names no plan item"))?;
        if slot.replace(p).is_some() {
            return Err(wrong_input(format!("two batches hold item {}", p.item)));
        }
    }
    let images: Vec<&PreparedImage> =
        images.into_iter().collect::<Option<_>>().ok_or_else(|| wrong_input("an item is in no batch"))?;
    let seeing = parallaxcraft_fusion::cloud::seeing(plan.items.iter().map(|i| &i.views), &lattice, &tile);
    let sizes = gpu_sizes_of(&input.params)?;
    let step = position_step_of(&plan.volume);
    let base = StoreSource { env, input, plan, dp };
    let mut outcome = if params.refilter {
        let clean = CleanSource {
            maps: images.iter().map(|i| i.maps.as_slice()).collect(),
            base,
            reads: tile.corners(&lattice),
        };
        let source = Subset { source: &clean, images: seeing };
        fuse_tile_of(&source, &tile, env, on_gpu, &params, &dp, &lattice, &sizes, step)?
    } else {
        let source = Subset { source: &base, images: seeing };
        fuse_tile_of(&source, &tile, env, on_gpu, &params, &dp, &lattice, &sizes, step)?
    };
    // A tile counts the samples it read; the first carries those of every image (the census).
    if let FuseOutcome::Tile { counts, .. } = &mut outcome {
        counts.samples = if first { images.iter().map(|i| i.samples).sum() } else { 0 };
        counts.samples_outside = if first { images.iter().map(|i| i.outside).sum() } else { 0 };
    }
    Ok(outcome)
}

/// The fusion of one tile over the maps of `source` and its blocks.
#[allow(clippy::too_many_arguments)]
fn fuse_tile_of<S: FusionSource<Error = TaskFailure> + Sync>(
    source: &S,
    tile: &Tile,
    env: &dyn TaskEnv,
    on_gpu: bool,
    params: &FusionParams,
    dp: &DepthParams,
    lattice: &Lattice,
    sizes: &Sizes,
    step: f64,
) -> Result<FuseOutcome, TaskFailure> {
    let (params, dp) = (*params, *dp);
    let fuse_span = tracing::info_span!("fuse", images = source.images()).entered();
    let mut fused = if on_gpu {
        // The lease memory for the steps on the device, the device itself only for each of
        // their device parts (pxc-fssj): the samples are gathered before, the points refined
        // after, and the map loads, decodes and sorts between the parts leave the device to
        // other tasks.
        let runner = env.gpu_runner()?;
        let memory = || env.gpu_memory().map_err(|e| GpuFuseError::Fuse(FuseError::Source(e)));
        // A wait for the device that ends other than in a cancel or a lost device (its lock file)
        // is kept here and is the task's failure.
        let failed: std::sync::Mutex<Option<TaskFailure>> = std::sync::Mutex::new(None);
        let turn = || -> Result<parallaxcraft_fusion::gpu::Turn, parallaxcraft_gpu::GpuError> {
            match env.gpu() {
                Ok(lease) => Ok(Box::new(lease)),
                Err(TaskFailure::Cancelled) => Err(parallaxcraft_gpu::GpuError::Cancelled),
                Err(TaskFailure::DeviceLost(d)) => Err(parallaxcraft_gpu::GpuError::DeviceLost(d)),
                Err(e) => {
                    let detail = e.to_string();
                    *failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    Err(parallaxcraft_gpu::GpuError::DeviceLost(detail))
                }
            }
        };
        let fused = parallaxcraft_fusion::gpu::fuse_leased(
            &runner,
            memory,
            &turn,
            source,
            lattice,
            tile,
            &params,
            &dp,
            sizes,
            env.cancel(),
        );
        if let Some(e) = failed.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return Err(e);
        }
        match fused {
            Ok((fused, report)) => {
                record(env, &report);
                fused
            }
            Err(GpuFuseError::Gpu(e)) => return Err(e.into()),
            Err(GpuFuseError::Fuse(e)) => return fuse_failed(e),
        }
    } else {
        match fuse_tile(source, lattice, tile, &params, &dp) {
            Ok((fused, times)) => {
                record_times(env, &times);
                fused
            }
            Err(e) => return fuse_failed(e),
        }
    };
    drop(fuse_span);
    fused.counts.rejected_outside += drop_outside_on_step(&mut fused.points, lattice, step);
    env.count(STAT_WORK_POINTS, fused.points.len() as u64);
    let mut histogram = SupportHistogram::new();
    for chunk in fused.points.chunks(BLOCK_POINTS) {
        let support: Vec<u8> = chunk.iter().map(|p| p.support).collect();
        histogram.add(&support).map_err(|e| wrong_input(e.to_string()))?;
    }
    // The blocks are encoded and stored in parallel (each put waits for the disk), joined in
    // block order; the positions are stored on the cloud's step, so a point is the same in
    // whichever tile and block it is, and the bounds are those of the points as stored.
    let stored: Vec<(ContentHash, [[f64; 3]; 2])> = fused
        .points
        .par_chunks(BLOCK_POINTS)
        .map(|chunk| {
            env.check_cancel()?;
            let block = PointBlock {
                position: chunk.iter().map(|p| p.position).collect(),
                normal: chunk.iter().map(|p| p.normal).collect(),
                colour: chunk.iter().filter_map(|p| p.colour).collect(),
                support: chunk.iter().map(|p| p.support).collect(),
            };
            let (_, bytes) = block.encode_on(step).map_err(|e| wrong_input(e.to_string()))?;
            let name = env.store().put(env.scope(), &bytes, NameRule::Container)?.name;
            Ok((name, bounds(&block.stored_on(step).position)))
        })
        .collect::<Result<_, TaskFailure>>()?;
    let bounds = (!fused.points.is_empty()).then(|| {
        stored.iter().fold([[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]], |mut b, (_, s)| {
            for a in 0..3 {
                b[0][a] = b[0][a].min(s[0][a]);
                b[1][a] = b[1][a].max(s[1][a]);
            }
            b
        })
    });
    Ok(FuseOutcome::Tile {
        blocks: stored.into_iter().map(|(name, _)| name).collect(),
        points: fused.points.len() as u64,
        support: histogram.counts().to_vec(),
        bounds,
        counts: fused.counts,
    })
}

impl TaskKind for FuseTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c06.fuse",
            version: KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        fusion_values(settings)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan, batches)) = input.inputs.split_first() else {
            return Err(wrong_input("the inputs: the output of the plan task and of each batch"));
        };
        let PlanOutcome::Plan(plan) = get_json::<PlanOutcome>(env.store(), plan, PLAN_KIND)? else {
            return Err(wrong_input("a tile of a refused plan"));
        };
        let prepared: Vec<Prepared> =
            batches.iter().map(|b| get_json(env.store(), b, PREPARED_KIND)).collect::<Result<_, _>>()?;
        // Within the threads its plan gave it: each reads one map at a time.
        let threads = input.params.get(PARAM_READS).and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0);
        let outcome = match threads {
            Some(n) if n < rayon::current_num_threads() => rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| TaskFailure::Resource(format!("a pool of {n} threads: {e}")))?
                .install(|| fuse_plan(&plan, &prepared, env, input))?,
            _ => fuse_plan(&plan, &prepared, env, input)?,
        };
        let held = match &outcome {
            FuseOutcome::Tile { blocks, .. } => blocks.clone(),
            FuseOutcome::TooLarge { .. } => Vec::new(),
        };
        put_json(env.store(), env.scope(), FUSE_KIND, &outcome, &Names::needs(held))
    }

    /// The fusion reads, checks, and colours its images in parallel (one thread each), on the
    /// CPU slots of its part of the node.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { cpu: slots_of(params).unwrap_or(u32::MAX), ..Resources::TASK_DEFAULT }]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    /// The tile halved by its nodes ([`tiles::FuseUnit`]), then each half until it fits the room
    /// of `budget`; the first part carries the census counts of a first tile. The parts give the
    /// tile's points, in their order.
    fn split(
        &self,
        items: &[String],
        params: &BTreeMap<String, String>,
        budget: &Resources,
    ) -> Option<Vec<crate::task::TaskPart>> {
        let number = |key: &str| params.get(key)?.parse::<u64>().ok();
        let samples = number(PARAM_SAMPLES)?;
        let cubes = number(PARAM_CUBES)?;
        let steps: Vec<u64> =
            params.get(PARAM_STEPS)?.split(' ').map(str::parse).collect::<Result<_, _>>().ok()?;
        let fixed: [u64; tiles::FUSE_STEPS] = steps.try_into().ok()?;
        let tile = match params.get(PARAM_TILE)?.split(' ').map(str::parse).collect::<Result<Vec<u64>, _>>() {
            Ok(v) => match v.as_slice() {
                [x0, x1, y0, y1, z0, z1] if x0 < x1 && y0 < y1 && z0 < z1 => {
                    Tile { nodes: [[*x0, *x1], [*y0, *y1], [*z0, *z1]] }
                }
                _ => return None,
            },
            Err(_) => return None,
        };
        let parts = tiles::FuseUnit { tile, samples, cubes, fixed }.split().ok()?;
        let parts = sizing::fit(parts, tiles::task_budget(budget)).units;
        let parts = parts
            .into_iter()
            .enumerate()
            .map(|(k, unit)| {
                let mut params = params.clone();
                params.insert(PARAM_TILE.into(), tile_text(&unit.tile));
                params.insert(PARAM_MEMORY.into(), unit.need().to_string());
                params.insert(PARAM_SAMPLES.into(), unit.samples.to_string());
                params.insert(PARAM_CUBES.into(), unit.cubes.to_string());
                if k > 0 {
                    params.remove(PARAM_FIRST);
                }
                (items.to_vec(), params)
            })
            .collect();
        Some(parts)
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_GPU_MEMORY)?.parse().ok()
    }

    fn gpu_slots(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        slots_of(params)
    }

    /// `fuse_leased` gathers the samples before it takes the lease memory and refines the points
    /// after it drops it; every device buffer of steps 2 to 5 is made and freed under it (pxc-7zr2:
    /// a fuse tile reserved half the GPU for its whole attempt, and C8's GPU tasks waited for it),
    /// and the device is held only for each device part (pxc-fssj).
    fn gpu_memory_under_lease(&self) -> bool {
        true
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_fusion::gpu::KERNEL)
    }
}

/// The blocks of the fused tiles, in point order, read from the store.
struct StoredBlocks<'a> {
    store: &'a dyn ArtifactStore,
    blocks: Vec<ContentHash>,
    env: &'a dyn TaskEnv,
}

impl BlockSource for StoredBlocks<'_> {
    type Error = TaskFailure;
    fn blocks(&self) -> usize {
        self.blocks.len()
    }
    fn block(&self, index: usize) -> Result<PointBlock, TaskFailure> {
        self.env.check_cancel()?;
        let name = self.blocks.get(index).ok_or_else(|| wrong_input("a block of no tile"))?;
        read_block(self.store, name)
    }
}

/// The octree with levels of detail of the cloud of the plan's tiles: its nodes stored, its
/// hierarchy checked against the tiles' points and stored.
fn build_levels(input: &TaskInput, env: &dyn TaskEnv) -> Result<LevelsOutcome, TaskFailure> {
    let Some((plan, tiles)) = input.inputs.split_first() else {
        return Err(wrong_input("the inputs: the output of the plan task and of each tile"));
    };
    let PlanOutcome::Plan(plan) = get_json::<PlanOutcome>(env.store(), plan, PLAN_KIND)? else {
        return Err(wrong_input("the levels of a refused plan"));
    };
    let (mut blocks, mut points, mut joined) = (Vec::new(), 0u64, None::<[[f64; 3]; 2]>);
    for t in tiles {
        let FuseOutcome::Tile { blocks: b, points: p, bounds, .. } = get_json(env.store(), t, FUSE_KIND)?
        else {
            return Err(wrong_input("the levels of a tile too large"));
        };
        blocks.extend(b);
        points += p;
        joined = match (joined, bounds) {
            (Some(j), Some(b)) => Some([
                std::array::from_fn(|a| j[0][a].min(b[0][a])),
                std::array::from_fn(|a| j[1][a].max(b[1][a])),
            ]),
            (j, b) => j.or(b),
        };
    }
    let bounds = joined.ok_or_else(|| wrong_input("the levels of a cloud with no point"))?;
    let chunk_points = match input.params.get(PARAM_CHUNK_POINTS) {
        Some(v) => v
            .parse()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| wrong_input(format!("{PARAM_CHUNK_POINTS} {v:?}")))?,
        None => u64::MAX,
    };
    let params = levels::BuildParams { chunk_points, batch_points: chunk_points, ..Default::default() };
    let source = StoredBlocks { store: env.store(), blocks, env };
    let put = |name: &ContentHash, bytes: Vec<u8>| -> Result<(), TaskFailure> {
        let put = env.store().put(env.scope(), &bytes, NameRule::Container)?;
        if put.name != *name {
            return Err(wrong_input("a node block stored under another name"));
        }
        Ok(())
    };
    let step = position_step_of(&plan.volume);
    let built =
        levels::build(&source, points, Cube::around(bounds), step, &params, put).map_err(|e| match e {
            LevelsError::Cloud(e) => wrong_input(e.to_string()),
            LevelsError::Source(e) => e,
        })?;
    built.check(points).map_err(|e| wrong_input(e.to_string()))?;
    let (_, bytes) = built.encode().map_err(|e| wrong_input(e.to_string()))?;
    let levels = env.store().put(env.scope(), &bytes, NameRule::Container)?.name;
    Ok(LevelsOutcome { levels })
}

impl TaskKind for LevelsTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c06.levels",
            version: LEVELS_KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        [("node_points", levels::NODE_POINTS), ("grid_bits", levels::GRID_BITS as usize)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let outcome = build_levels(input, env)?;
        let bytes = env.store().get(&outcome.levels, &levels::READ_BUDGET)?;
        let hierarchy = Levels::decode(&outcome.levels, &bytes).map_err(|e| wrong_input(e.to_string()))?;
        let needs = std::iter::once(outcome.levels).chain(hierarchy.nodes.iter().map(|n| n.hash));
        put_json(env.store(), env.scope(), LEVELS_OUT_KIND, &outcome, &Names::needs(needs))
    }

    /// The build reads the blocks and builds the subtrees in parallel, on the CPU slots of the
    /// node.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { cpu: slots_of(params).unwrap_or(u32::MAX), ..Resources::TASK_DEFAULT }]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }
}

/// A round of a batch of the second depth filter ([`Round`]) in its task's parameter
/// [`PARAM_ROUNDS`]: each layer it decides (its index among the batch's layers, its first row
/// and the row past its last, then its first column and the column past its last, of the whole
/// raster), and the box it holds of each other layer it reads (the layer, then the first column
/// and row, the width and the height).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RoundParam {
    units: Vec<[u64; 5]>,
    parts: Vec<[u32; 5]>,
}

/// The task parameter of a batch's rounds.
fn rounds_param(rounds: &[Round]) -> String {
    let rounds: Vec<RoundParam> = rounds
        .iter()
        .map(|r| RoundParam {
            units: r
                .units
                .iter()
                .map(|(w, [rows, cols])| {
                    let end = |e: usize| u64::try_from(e).unwrap_or(u64::MAX);
                    [*w as u64, rows.start as u64, end(rows.end), cols.start as u64, end(cols.end)]
                })
                .collect(),
            parts: r
                .parts
                .iter()
                .filter_map(|(l, p)| p.map(|p| [*l as u32, p.x0, p.y0, p.width, p.height]))
                .collect(),
        })
        .collect();
    serde_json::to_string(&rounds).unwrap_or_default()
}

/// The rounds of a batch from its task's parameters: every layer whole with its neighbours'
/// windows where it gives none.
fn rounds_of(
    params: &BTreeMap<String, String>,
    wanted: &[usize],
    lists: &[Vec<usize>],
) -> Result<Vec<Round>, TaskFailure> {
    let Some(v) = params.get(PARAM_ROUNDS) else { return Ok(vec![Round::whole(wanted, lists)]) };
    let rounds: Vec<RoundParam> =
        serde_json::from_str(v).map_err(|e| wrong_input(format!("{PARAM_ROUNDS}: {e}")))?;
    let size = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
    Ok(rounds
        .into_iter()
        .map(|r| Round {
            units: r
                .units
                .iter()
                .map(|[w, r0, r1, c0, c1]| (size(*w), [size(*r0)..size(*r1), size(*c0)..size(*c1)]))
                .collect(),
            parts: r
                .parts
                .iter()
                .map(|[l, x0, y0, width, height]| {
                    (*l as usize, Some(MapWindow { x0: *x0, y0: *y0, width: *width, height: *height }))
                })
                .collect(),
        })
        .collect())
}

/// The memory pace of a `c06.prepare` task, from its parameters; the re-filter's own where the
/// plan gave none.
fn pace_of(params: &BTreeMap<String, String>) -> Result<Pace, TaskFailure> {
    let mut pace = Pace::default();
    for (key, slot) in [(PARAM_READS, &mut pace.reads), (PARAM_DRAWN, &mut pace.drawn)] {
        if let Some(v) = params.get(key) {
            *slot = v.parse().ok().filter(|n| *n > 0).ok_or_else(|| wrong_input(format!("{key} {v:?}")))?;
        }
    }
    Ok(pace)
}

/// The GPU sizes of a fuse task, from its parameters; the kernel's defaults where the plan gave
/// none. The slabs on the device at once take half the task's GPU memory ([`tiles::gpu_sizes`]).
fn gpu_sizes_of(params: &BTreeMap<String, String>) -> Result<Sizes, TaskFailure> {
    let mut sizes = Sizes::default();
    if let Some(v) = params.get(PARAM_GPU_MEMORY) {
        let task: u64 = v
            .parse()
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| wrong_input(format!("{PARAM_GPU_MEMORY} {v:?}")))?;
        sizes.resident_bytes = task / 2;
    }
    for (key, slot) in [
        (PARAM_GPU_BATCH, &mut sizes.batch_bytes),
        (PARAM_GPU_PHOTOS, &mut sizes.photo_bytes),
        (PARAM_GPU_SLAB, &mut sizes.slab_bytes),
    ] {
        if let Some(v) = params.get(key) {
            *slot = v.parse().ok().filter(|n| *n > 0).ok_or_else(|| wrong_input(format!("{key} {v:?}")))?;
        }
    }
    Ok(sizes)
}

/// The fuse tasks of a plan: each tile with the memory it declares, and the pace and the GPU
/// sizes they share.
#[derive(Clone, Debug, PartialEq)]
struct FuseTiles {
    tiles: Vec<tiles::FuseUnit>,
    threads: u64,
    photo_loads: u64,
    gpu: Option<tiles::GpuSizes>,
}

/// The tiles of the fusion from the census of the batches (`prepared`), for a task in `node`
/// (its part of the node) and at most `tile_samples` samples a tile (the internal control).
fn fuse_tiles(
    plan: &CloudPlan,
    fusion: &FusionParams,
    prepared: &[Prepared],
    node: &Resources,
    tile_samples: u64,
) -> Result<FuseTiles, StageError> {
    let lattice = Lattice::new(plan.volume, plan.cell, fusion.max_cells_per_axis)
        .map_err(|e| StageError::Invalid(format!("the plan's lattice: {e}")))?;
    let block = tiles::block_size(&lattice);
    let mut census: BTreeMap<u64, BlockCount> = BTreeMap::new();
    let mut windows = vec![0u64; plan.items.len()];
    for p in prepared {
        for (k, n) in p.blocks.iter().map(tiles::from_stored) {
            census.entry(k).or_default().merge(&n);
        }
        for i in &p.images {
            let slot = windows
                .get_mut(i.item as usize)
                .ok_or_else(|| StageError::Invalid("a batch names no plan item".into()))?;
            *slot = i.window;
        }
    }
    let largest = plan
        .items
        .iter()
        .flat_map(|i| &i.views)
        .map(|v| u64::from(v.width) * u64::from(v.height))
        .max()
        .unwrap_or(0);
    let threads = tiles::threads(node);
    let budget = tiles::task_budget(node).saturating_sub(TASK_MEMORY_BASE);
    // The threads of a tile: the support step holds about three maps a thread
    // ([`tiles::FuseShape::steps`]), the largest windows together within half the budget. The
    // colour decodes its photos on threads of its own, each the part of a photo under the
    // tile's window: its photo at most whole, decoded and in linear light, within a quarter.
    let per_image = windows.iter().map(|w| 3 * tiles::SUPPORT_MAP_BYTES_PER_PIXEL * w).collect();
    let (fuse_threads, _) = tiles::threads_within(budget / 2, per_image, threads);
    let photo = largest << (2 * plan.size_level.min(16));
    let colour = tiles::PHOTO_BYTES_PER_PIXEL * photo + tiles::LINEAR_BYTES_PER_PIXEL * largest;
    let (photo_loads, _) = tiles::threads_within(budget / 4, vec![colour; windows.len()], threads);
    let gpu = tiles::gpu_sizes(node, budget, fuse_threads, largest);
    let shape = tiles::FuseShape { threads: fuse_threads, view_pixels: largest, gpu };
    // A tile within the budget: its largest step (pxc-g5f7), from the samples it reads, its own
    // and those of the layers beside it, and its footprints in the images that see it.
    let unit = |tile: Tile, reads: tiles::Reads| tiles::FuseUnit {
        tile,
        samples: reads.samples,
        cubes: reads.cubes,
        fixed: shape.steps(&footprints(plan, &lattice, &tile, &windows)).map(|b| TASK_MEMORY_BASE + b),
    };
    let room = tiles::task_budget(node);
    let target = fusion.max_samples.min(tile_samples);
    let fits =
        |tile: &Tile, reads: tiles::Reads| reads.samples <= target && unit(*tile, reads).need() <= room;
    let mut planned = tiles::tiles(&lattice, block, &census, fits);
    if planned.is_empty() {
        // No sample inside: one tile gives the counts of the fusion that finds no point.
        planned.push((Tile::whole(&lattice), tiles::Reads::default()));
    }
    // A tile of one census block past the room is cut further by its nodes (pxc-8rsu), its parts
    // keeping what the tile's steps hold beside its samples; one that does not fit at one node is a shortfall, never a
    // task planned over the budget.
    let units = planned.into_iter().map(|(tile, reads)| unit(tile, reads));
    let tiles = sizing::fit(units, room).or_shortfall("the fusion tiles")?;
    Ok(FuseTiles { tiles, threads: fuse_threads, photo_loads, gpu })
}

/// A dense cloud product as its readers get it (C7, C11, the viewer): the canonical content,
/// the cloud header, and the payloads by role.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseCloudProduct {
    pub content: ProductContent,
    pub header: CloudHeader,
    pub refs: CloudRefs,
}

/// Reads the dense cloud product: its canonical content, its cloud header (checked), and its
/// block and histogram roles.
pub fn read_dense_cloud(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<DenseCloudProduct, TaskFailure> {
    let content = product(store, header)?;
    let refs = CloudRefs::from_content(&content).map_err(|e| wrong_input(e.to_string()))?;
    let cloud = content
        .payloads
        .iter()
        .find(|p| p.role == HEADER_ROLE)
        .ok_or_else(|| wrong_input("the dense cloud has no header payload"))?;
    let bytes = store.get(&cloud.hash, &READ_BUDGET)?;
    let header = CloudHeader::decode(&cloud.hash, &bytes).map_err(|e| wrong_input(e.to_string()))?;
    Ok(DenseCloudProduct { content, header, refs })
}

/// Reads one block of points (a bounded read), checked.
pub fn read_block(store: &dyn ArtifactStore, block: &ContentHash) -> Result<PointBlock, TaskFailure> {
    let bytes = store.get(block, &parallaxcraft_pointcloud::block::READ_BUDGET)?;
    PointBlock::decode(block, &bytes).map_err(|e| wrong_input(e.to_string()))
}

/// The output checks of a cloud before publication: every block read again, the counts, the
/// histogram, the frame, and the work volume.
fn check_cloud(
    store: &dyn ArtifactStore,
    plan: &CloudPlan,
    header: &CloudHeader,
    blocks: &[ContentHash],
    histogram: &ContentHash,
) -> Result<(), String> {
    if header.frame != plan.frame || header.work_volume != plan.volume {
        return Err("the cloud is not in the frame and work volume of its plan".into());
    }
    let lattice = Lattice::new(plan.volume, plan.cell, u64::MAX).map_err(|e| e.to_string())?;
    let mut again = SupportHistogram::new();
    for (i, b) in blocks.iter().enumerate() {
        let block = read_block(store, b).map_err(|e| e.to_string())?;
        if block.len() > BLOCK_POINTS || block.is_empty() {
            return Err(format!("block {i} holds {} points: a block holds 1 to {BLOCK_POINTS}", block.len()));
        }
        if let Some(p) = block.position.iter().find(|p| !lattice.contains(**p)) {
            return Err(format!("a point {p:?} is outside the work volume"));
        }
        again.add(&block.support).map_err(|e| e.to_string())?;
    }
    let bytes = store.get(histogram, &READ_BUDGET).map_err(|e| e.to_string())?;
    let stored = SupportHistogram::from_bytes(&bytes).map_err(|e| e.to_string())?;
    if again != stored || again.total() != header.points {
        return Err("the histogram does not match the stored points".into());
    }
    Ok(())
}

/// Round 4: the octree with levels of detail of the joined tiles, one task after every tile,
/// within a part of the node's memory: a cloud past it is built in chunks. None where a tile was
/// too large or the cloud has no point (the assembly reports it).
fn plan_levels(
    inputs: &StageInputs<'_>,
    fused: &[&TaskOutcome],
    node: &Resources,
    slots: (String, String),
) -> Result<Planned, StageError> {
    let mut fused = fused.to_vec();
    fused.sort_by(|a, b| a.name.cmp(&b.name));
    let mut points = 0u64;
    for t in &fused {
        let output =
            t.output.ok_or_else(|| StageError::Invalid(format!("the {} task has no output", t.name)))?;
        match get_json::<FuseOutcome>(inputs.store, &output, FUSE_KIND)? {
            FuseOutcome::Tile { points: p, .. } => points += p,
            FuseOutcome::TooLarge { .. } => return Ok(Planned { tasks: vec![], complete: true }),
        }
    }
    if points == 0 {
        return Ok(Planned { tasks: vec![], complete: true });
    }
    let per = levels::BUILD_BYTES_PER_POINT;
    let room = tiles::task_budget(node).saturating_sub(TASK_MEMORY_BASE);
    let chunk = (room / per).max(levels::NODE_POINTS as u64);
    let mut params: BTreeMap<String, String> =
        [(PARAM_MEMORY.to_string(), (TASK_MEMORY_BASE + points.min(chunk) * per).to_string()), slots].into();
    if points > chunk {
        params.insert(PARAM_CHUNK_POINTS.into(), chunk.to_string());
    }
    let mut after = vec!["plan".to_string()];
    after.extend(fused.iter().map(|t| t.name.clone()));
    let task = PlannedTask {
        name: "levels".into(),
        kind: &LEVELS,
        items: vec![],
        item_specs: vec![],
        inputs: vec![],
        after,
        after_items: vec![],
        params,
    };
    Ok(Planned { tasks: vec![task], complete: true })
}

/// The C6 package.
#[derive(Debug)]
pub struct DenseCloudPackage;

pub static STAGE: DenseCloudPackage = DenseCloudPackage;

impl StagePackage for DenseCloudPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    /// The smallest unit of each step, of the largest view, beside the task's base: a batch of
    /// the second depth filter holds the map it filters while it reads one more (in tiles of its
    /// blocks it holds no more of its neighbours than a block reads of them, about a view on
    /// gopro-415 at 1/2 with 100 neighbours: median 0.98 views, pxc-j87w), a batch
    /// of the census reads one map (pxc-82zw), a fusion tile holds the colour of one image, its
    /// photo decoded and at the level in linear light (more than the map at 1/4 and smaller
    /// sizes). A tile's samples come from the census, after the batches.
    fn least_memory(&self, _settings: &BTreeMap<String, String>, known: &KnownSizes) -> Option<u64> {
        let largest = known.map_pixels(known.largest_photo)?;
        let photo = largest << (2 * known.depth_level?.min(16));
        let colour = tiles::PHOTO_BYTES_PER_PIXEL * photo + tiles::LINEAR_BYTES_PER_PIXEL * largest;
        let refilter =
            (tiles::OWN_BYTES_PER_PIXEL + tiles::HELD_BYTES_PER_PIXEL + tiles::READ_BYTES_PER_PIXEL)
                * largest;
        Some(TASK_MEMORY_BASE + refilter.max(colour))
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.plan(inputs);
        }
        let depth = inputs
            .reads
            .get("c05")
            .ok_or_else(|| StageError::Invalid("the depth (c05) is not bound".into()))?;
        // `colours = on`, `max_check_images = none` and the internal controls `refilter = on` and
        // `see_through = on` are the defaults: left out, so the task key is the one of a step that
        // does not set them.
        let params: BTreeMap<String, String> = [
            PARAM_DENSITY,
            PARAM_PARTIAL,
            PARAM_COMPONENT,
            PARAM_COLOURS,
            PARAM_MAX_CHECK_IMAGES,
            PARAM_REFILTER,
            PARAM_SEE_THROUGH,
        ]
        .iter()
        .filter_map(|k| inputs.settings.get(*k).map(|v| ((*k).to_string(), v.clone())))
        .filter(|(k, v)| {
            !((k == PARAM_COLOURS && v == "on")
                || (k == PARAM_MAX_CHECK_IMAGES && v == "none")
                || ((k == PARAM_REFILTER || k == PARAM_SEE_THROUGH) && v == "on"))
        })
        .collect();
        // Round 1: the plan, within a quarter of the node's budget for the maps it reads.
        let Some(planned) = inputs.tasks.iter().find(|t| t.name == "plan") else {
            let mut params = params;
            let memory =
                TASK_MEMORY_BASE + tiles::task_budget(&inputs.budget).saturating_sub(TASK_MEMORY_BASE) / 4;
            params.insert(PARAM_MEMORY.into(), memory.to_string());
            let plan = PlannedTask {
                name: "plan".into(),
                kind: &PLAN,
                items: vec![],
                item_specs: vec![],
                inputs: vec![*depth],
                after: vec![],
                after_items: vec![],
                params,
            };
            return Ok(Planned { tasks: vec![plan], complete: false });
        };
        let output =
            planned.output.ok_or_else(|| StageError::Invalid("the plan task has no output".into()))?;
        let plan = match get_json::<PlanOutcome>(inputs.store, &output, PLAN_KIND)? {
            PlanOutcome::Plan(p) => p,
            // The assembly reports the refusal.
            PlanOutcome::Refused { .. } => return Ok(Planned { tasks: vec![], complete: true }),
        };
        let fusion = plan_params(&plan)?;
        let control = |key: &str| -> Result<u64, StageError> {
            inputs.settings.get(key).map_or(Ok(u64::MAX), |v| {
                v.parse::<u64>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| StageError::Invalid(format!("{key} {v:?}")))
            })
        };
        // The batches and the tiles, each in a part of the node.
        let lanes = match control(PARAM_LANES)? {
            u64::MAX => tiles::LANES,
            n => n,
        };
        let node = tiles::part(&inputs.budget, lanes);
        let slots = (PARAM_SLOTS.to_string(), node.cpu.to_string());
        let on_gpu = node.gpu_memory > 0;
        let batches: Vec<&TaskOutcome> =
            inputs.tasks.iter().filter(|t| t.name.starts_with("prepare-")).collect();
        if batches.is_empty() {
            // Round 2: the batches of the second depth filter and of the census. The re-filter
            // on the GPU: the GPU memory of its part less an eighth.
            let gpu_memory = node.gpu_memory - node.gpu_memory / 8;
            let read = plan_row_parts(inputs.store, &plan, &fusion)?;
            let (reads, drawn, slots, groups) =
                plan_batches((&plan, &fusion, &read), (&inputs.budget, lanes), control(PARAM_BATCH_PIXELS)?)?;
            let slots = (PARAM_SLOTS.to_string(), slots.to_string());
            let tasks = groups
                .into_iter()
                .enumerate()
                .map(|(k, (images, rounds, memory))| {
                    let mut params: BTreeMap<String, String> = [
                        (
                            PARAM_IMAGES.to_string(),
                            images.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
                        ),
                        (PARAM_MEMORY.to_string(), memory.to_string()),
                        (PARAM_READS.to_string(), reads.to_string()),
                        (PARAM_DRAWN.to_string(), drawn.to_string()),
                        slots.clone(),
                    ]
                    .into();
                    if fusion.refilter && on_gpu {
                        params.insert(PARAM_GPU_MEMORY.into(), gpu_memory.to_string());
                    }
                    if fusion.refilter {
                        params.insert(PARAM_ROUNDS.into(), rounds_param(&rounds));
                    }
                    PlannedTask {
                        name: format!("prepare-{k:04}"),
                        kind: &PREPARE,
                        items: vec![],
                        item_specs: vec![],
                        inputs: vec![],
                        after: vec!["plan".into()],
                        after_items: vec![],
                        params,
                    }
                })
                .collect();
            return Ok(Planned { tasks, complete: false });
        }
        let fused: Vec<&TaskOutcome> = inputs.tasks.iter().filter(|t| t.name.starts_with("fuse-")).collect();
        if !fused.is_empty() {
            return plan_levels(inputs, &fused, &node, slots);
        }
        // Round 3: the tiles, from the census of the batches.
        let prepared = batches
            .iter()
            .map(|b| {
                let output = b
                    .output
                    .ok_or_else(|| StageError::Invalid(format!("the {} task has no output", b.name)))?;
                Ok(get_json::<Prepared>(inputs.store, &output, PREPARED_KIND)?)
            })
            .collect::<Result<Vec<_>, StageError>>()?;
        let FuseTiles { tiles: planned_tiles, threads: fuse_threads, photo_loads, gpu } =
            fuse_tiles(&plan, &fusion, &prepared, &node, control(PARAM_TILE_SAMPLES)?)?;
        let mut after = vec!["plan".to_string()];
        after.extend(batches.iter().map(|b| b.name.clone()));
        let tasks = planned_tiles
            .iter()
            .enumerate()
            .map(|(k, unit)| {
                let mut params: BTreeMap<String, String> = [
                    (PARAM_TILE.to_string(), tile_text(&unit.tile)),
                    (PARAM_MEMORY.to_string(), unit.need().to_string()),
                    (PARAM_SAMPLES.to_string(), unit.samples.to_string()),
                    (PARAM_CUBES.to_string(), unit.cubes.to_string()),
                    (PARAM_STEPS.to_string(), steps_text(&unit.fixed)),
                    (PARAM_READS.to_string(), fuse_threads.to_string()),
                    (PARAM_PHOTO_LOADS.to_string(), photo_loads.max(fuse_threads).to_string()),
                    slots.clone(),
                ]
                .into();
                if k == 0 {
                    params.insert(PARAM_FIRST.into(), "true".into());
                }
                if let Some(g) = gpu {
                    params.insert(PARAM_GPU_BATCH.into(), g.batch_bytes.to_string());
                    params.insert(PARAM_GPU_PHOTOS.into(), g.photo_bytes.to_string());
                    params.insert(PARAM_GPU_SLAB.into(), g.slab_bytes.to_string());
                    params.insert(PARAM_GPU_MEMORY.into(), g.gpu_memory.to_string());
                }
                PlannedTask {
                    name: format!("fuse-{k:04}"),
                    kind: &FUSE,
                    items: vec![format!("tile-{k}")],
                    item_specs: vec![],
                    inputs: vec![],
                    after: after.clone(),
                    after_items: vec![],
                    params,
                }
            })
            .collect();
        Ok(Planned { tasks, complete: false })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.assemble(inputs, scope);
        }
        let output = |name: &str| {
            inputs
                .tasks
                .iter()
                .find(|t| t.name == name)
                .and_then(|t| t.output)
                .ok_or_else(|| StageError::Invalid(format!("the {name} task has no output")))
        };
        let plan = match get_json::<PlanOutcome>(inputs.store, &output("plan")?, PLAN_KIND)? {
            PlanOutcome::Plan(p) => p,
            PlanOutcome::Refused { code, detail } => {
                return Ok(Assembled::NoValidSolution { reason: format!("{code}: {detail}") });
            }
        };
        // The tiles in plan order: their blocks one after the other, the rest summed.
        let mut tiles: Vec<&TaskOutcome> =
            inputs.tasks.iter().filter(|t| t.name.starts_with("fuse-")).collect();
        tiles.sort_by(|a, b| a.name.cmp(&b.name));
        if tiles.is_empty() {
            return Err(StageError::Invalid("the plan has no tile".into()));
        }
        let mut blocks: Vec<ContentHash> = Vec::new();
        let mut points = 0u64;
        let mut support = vec![0u64; parallaxcraft_pointcloud::histogram::BINS];
        let mut joined: Option<[[f64; 3]; 2]> = None;
        let mut counts = FusionCounts::default();
        for t in tiles {
            match get_json::<FuseOutcome>(inputs.store, &output(&t.name)?, FUSE_KIND)? {
                FuseOutcome::Tile { blocks: b, points: p, support: s, bounds, counts: c } => {
                    if s.len() != support.len() {
                        return Err(StageError::Invalid(format!(
                            "the {} task has a damaged histogram",
                            t.name
                        )));
                    }
                    blocks.extend(b);
                    points += p;
                    support.iter_mut().zip(s).for_each(|(a, b)| *a += b);
                    joined = match (joined, bounds) {
                        (Some(j), Some(b)) => Some([
                            std::array::from_fn(|a| j[0][a].min(b[0][a])),
                            std::array::from_fn(|a| j[1][a].max(b[1][a])),
                        ]),
                        (j, b) => j.or(b),
                    };
                    add_counts(&mut counts, &c);
                }
                FuseOutcome::TooLarge { detail } => {
                    return Ok(Assembled::NoValidSolution { reason: format!("too_large: {detail}") });
                }
            }
        }
        let Some(bounds) = joined.filter(|_| points > 0) else {
            return Ok(Assembled::NoValidSolution {
                reason: format!(
                    "no_points: the fusion gave no supported point ({} samples, {} groups, {} inseparable, {} unsupported)",
                    counts.samples, counts.groups, counts.rejected_inseparable, counts.rejected_unsupported
                ),
            });
        };
        let histogram_bytes: Vec<u8> = support.iter().flat_map(|n| n.to_le_bytes()).collect();
        let histogram = inputs
            .store
            .put(scope, &histogram_bytes, NameRule::Plain)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        let header = CloudHeader {
            frame: plan.frame,
            work_volume: plan.volume,
            spacing: plan.cell,
            density: plan.density,
            footprint: plan.footprint,
            kernel: KERNEL.into(),
            params: plan.params.clone(),
            points,
            counts,
            bounds,
        };
        let (_, bytes) = header.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
        let header_name = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        check_cloud(inputs.store, &plan, &header, &blocks, &histogram).map_err(StageError::Invalid)?;

        let absent: u64 = plan.absent.values().filter_map(|v| v.parse::<u64>().ok()).sum();
        let mut payloads = vec![
            RoleHash { role: HEADER_ROLE.into(), hash: header_name },
            RoleHash { role: HISTOGRAM_ROLE.into(), hash: histogram },
        ];
        // The octree with levels of detail: its hierarchy, checked against the cloud, and its nodes.
        let outcome: LevelsOutcome = get_json(inputs.store, &output("levels")?, LEVELS_OUT_KIND)?;
        let bytes = inputs
            .store
            .get(&outcome.levels, &levels::READ_BUDGET)
            .map_err(|e| StageError::Unavailable(e.to_string()))?;
        let hierarchy = Levels::decode(&outcome.levels, &bytes)
            .and_then(|l| l.check(points).map(|()| l))
            .map_err(|e| StageError::Invalid(e.to_string()))?;
        payloads.push(RoleHash { role: LEVELS_ROLE.into(), hash: outcome.levels });
        payloads.extend(hierarchy.nodes.iter().map(|n| RoleHash { role: n.key.role(), hash: n.hash }));
        for (i, b) in blocks.iter().enumerate() {
            let i = u32::try_from(i).map_err(|_| StageError::Invalid("too many blocks".into()))?;
            payloads.push(RoleHash { role: block_role(i), hash: *b });
        }
        let mut usable = BTreeMap::new();
        usable.insert(USABLE_POINTS.to_string(), header.points.to_string());
        let coloured =
            if plan.params.get(PARAM_COLOURS).is_some_and(|v| v == "off") { 0 } else { header.points };
        usable.insert(USABLE_COLOURED.to_string(), coloured.to_string());
        // Where the samples went (diagnostic facts, `diag_`: never usable output).
        let supported = SupportHistogram::from_bytes(
            &inputs
                .store
                .get(&histogram, &READ_BUDGET)
                .map_err(|e| StageError::Unavailable(e.to_string()))?,
        )
        .map_err(|e| StageError::Invalid(e.to_string()))?;
        let c = &header.counts;
        for (key, n) in [
            // Points that more than one image supports.
            ("diag_points_confident", supported.total().saturating_sub(supported.count(1))),
            ("diag_samples", c.samples),
            ("diag_samples_outside", c.samples_outside),
            ("diag_groups", c.groups),
            ("diag_inseparable", c.rejected_inseparable),
            ("diag_unsupported", c.rejected_unsupported),
            ("diag_thinned", c.thinned),
        ] {
            usable.insert(key.to_string(), n.to_string());
        }
        let mut content = ProductContent {
            product: PRODUCT.into(),
            product_version: PRODUCT_VERSION,
            payloads,
            inputs: vec![RoleHash { role: "c05".into(), hash: plan.depth }],
            frame: Some(plan.frame),
            defines: vec![],
            solution_status: plan.status,
            usable,
            items: ItemTally {
                planned: plan.planned.max(plan.items.len() as u64 + plan.empty + absent),
                with_result: plan.items.len() as u64 + plan.empty,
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

    /// A point the fusion keeps just inside a face of the work volume, within half a position
    /// step of it, rounds out of the volume where it is stored: the fuse drops it, and every
    /// stored point is inside (pxc-vgeg: phone-28 at 4 GiB ended C6 with a point 7e-9 past a face).
    #[test]
    fn stored_points_stay_in_the_work_volume() {
        let probe = VolumeBox::axis_aligned([0.0; 3], [5.0, 5.0, 4.0]);
        let step = position_step_of(&probe);
        // The face x = max lies 0.6 steps past a whole step: inside by 0.05 steps rounds out.
        let max = 5.0 + 0.6 * step;
        let volume = VolumeBox::axis_aligned([0.0; 3], [max, 5.0, 4.0]);
        assert_eq!(position_step_of(&volume), step);
        let lattice = Lattice::new(volume, 0.01, 1 << 20).unwrap();
        let point =
            |x: f64| Point { position: [x, 2.5, 2.0], normal: [0.0, 0.0, 1.0], colour: None, support: 2 };
        let mut points = vec![point(2.5), point(max - 0.05 * step), point(max - 0.45 * step)];
        assert!(points.iter().all(|p| lattice.contains(p.position)));
        assert_eq!(drop_outside_on_step(&mut points, &lattice, step), 1);
        assert_eq!(points, vec![point(2.5), point(max - 0.45 * step)]);
        let block = PointBlock {
            position: points.iter().map(|p| p.position).collect(),
            normal: points.iter().map(|p| p.normal).collect(),
            colour: Vec::new(),
            support: points.iter().map(|p| p.support).collect(),
        };
        let stored = block.stored_on(step).position;
        assert_eq!(stored, points.iter().map(|p| on_step(p.position, step)).collect::<Vec<_>>());
        assert!(stored.iter().all(|p| lattice.contains(*p)));
    }

    /// The fuse task names a registered kernel whose first variant is the GPU's: with the GPU
    /// on, the planner gives the task the GPU profile, which is part of the task key
    /// (`coord::cache`); with it off, the CPU variant keeps the keys of a run without GPU.
    #[test]
    fn the_fuse_task_has_a_gpu_variant_with_its_own_profile() {
        let registry = crate::stages::kernel_registry().unwrap();
        let id = FUSE.gpu_kernel().unwrap();
        let entry = registry.get(&parallaxcraft_gpu::KernelId::new(id).unwrap()).unwrap();
        let keys: Vec<String> = entry.variants.iter().map(|v| v.profile.key()).collect();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], parallaxcraft_gpu::ExecutionProfile::gpu().key());
        assert_ne!(keys[0], keys[1], "the GPU and the CPU variant have other keys");
    }

    /// A planned fuse tile that does not fit the node that runs it is split at run time from its
    /// task parameters alone: parts that partition its nodes, each within the node's room, each
    /// keeping what the tile's steps hold beside its samples (a parameter lost or misread makes
    /// the job pause instead), and the census counts of a first tile on the first part only.
    #[test]
    fn a_fuse_task_splits_from_its_parameters_within_a_smaller_node() {
        let tile = Tile { nodes: [[0, 64], [0, 32], [0, 16]] };
        let unit = tiles::FuseUnit {
            tile,
            samples: 40_000_000,
            cubes: 4_000_000,
            fixed: [3 << 30, 2 << 30, 4 << 30, 1 << 30, 3 << 30],
        };
        let params: BTreeMap<String, String> = [
            (PARAM_TILE.to_string(), tile_text(&tile)),
            (PARAM_MEMORY.to_string(), unit.need().to_string()),
            (PARAM_SAMPLES.to_string(), unit.samples.to_string()),
            (PARAM_CUBES.to_string(), unit.cubes.to_string()),
            (PARAM_STEPS.to_string(), steps_text(&unit.fixed)),
            (PARAM_FIRST.to_string(), "1".to_string()),
        ]
        .into();
        let budget = Resources { memory: unit.need() * 6 / 7, ..Resources::TASK_DEFAULT };
        let parts = FuseTask.split(&[], &params, &budget).expect("a split");
        assert!(parts.len() >= 2);
        let room = tiles::task_budget(&budget);
        let mut owned = 0u64;
        for (k, (_, part)) in parts.iter().enumerate() {
            assert!(part[PARAM_MEMORY].parse::<u64>().unwrap() <= room);
            assert_eq!(part[PARAM_STEPS], params[PARAM_STEPS]);
            assert_eq!(part.contains_key(PARAM_FIRST), k == 0);
            let nodes = part[PARAM_TILE].split(' ').map(|t| t.parse::<u64>().unwrap()).collect::<Vec<_>>();
            let t = Tile { nodes: [[nodes[0], nodes[1]], [nodes[2], nodes[3]], [nodes[4], nodes[5]]] };
            assert!((0..3).all(|a| tile.nodes[a][0] <= t.nodes[a][0] && t.nodes[a][1] <= tile.nodes[a][1]));
            owned += (0..3).map(|a| t.nodes[a][1] - t.nodes[a][0]).product::<u64>();
        }
        assert_eq!(owned, 64 * 32 * 16, "the parts cover the tile's nodes once");
    }
}
