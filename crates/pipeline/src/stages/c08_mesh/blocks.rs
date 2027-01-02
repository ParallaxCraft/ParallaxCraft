//! Method D in blocks (pxc-jltt; plans/fv/dense.md §5.11 option D; plans/fv/jobs.md §4.3
//! "Memory bound"): the tasks of the mesh step when one `c08.octree` task over the whole
//! component would not fit the node's memory. The method is
//! [`parallaxcraft_surface::octree::block`]; this module has the task contracts, the layout of the
//! blocks from the node budget, and the artifacts between the tasks.
//!
//! | Kind | Split | Input | Output |
//! | --- | --- | --- | --- |
//! | `c08.cubes` | one per cubes block (octree nodes of one level, sized from the plan's sample counts) | the plan; the window of each map that sees the block | `c08.cubes`: the kept sample cubes of its samples, their counts per level and per sub-cell, the deepest level, the cubes coarser than the block |
//! | `c08.solve` | one per solve block (octree nodes, split from the cubes counts until each fits) | the plan; the cubes of the blocks around it | `c08.field`: the solved values of the leaves it owns |
//! | `c08.mesh` | one per solve block | the plan; its field and the fields of the blocks that touch it | `c08.part`: the dual cells of the corners it owns |
//! | `c08.dual` | one (reduce) | the plan; every part | `pxc.surface.candidates` of the component, in pieces when one selection task would not fit the budget (pxc-esm7, [`super::pieces`]) |
//!
//! The rounds: the plan task; the cubes; then (from the cubes' counts, read in the host's round)
//! the tree's depth, the solve blocks, their meshes, the join and the selection; then the colours.
//!
//! **The budget** of a task is the node's memory budget (the planner's [`StageInputs::budget`]:
//! the machine's, lowered by the node setting `PARALLAXCRAFT_MEMORY_GIB`) less an eighth. Every
//! kind declares its memory from its inputs ([`PARAM_MEMORY`]), the solve its GPU memory too, and
//! no block's solve is planned past the GPU's memory budget either. The cubes, solve and mesh
//! tasks take their share of the node's CPU slots ([`slots`]), so the blocks that the memory
//! holds side by side run side by side.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::depth::{DepthView, MapChunks};
use parallaxcraft_artifact::surface::{CandidatesHeader, VoxelCounts};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_surface::gpu::octree as gpu_octree;
use parallaxcraft_surface::octree::block::{self, BlockCubes, CubeFrame, Field, UnitBox};
use parallaxcraft_surface::octree::mesh::{DualPatch, Vertex};
use parallaxcraft_surface::octree::tree::{self, coords_of, key, level_of};
use parallaxcraft_surface::octree::vote::{DepthImage, Owner};
use parallaxcraft_surface::octree::{OCTREE_KERNEL, OctreeParams, Prepared, Report, mesh, root_side};
use parallaxcraft_types::{ContentHash, Resources};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{
    PARAM_GPU_MEMORY, PARAM_MEMORY, STAT_CUBES_HELD, STAT_CUBES_SAMPLES, STAT_GPU_SOLVE_US,
    STAT_GPU_VOTES_US, STAT_MAPS_US, STAT_OCTREE_US, SurfacePlan, candidate_values, count_us, item_owners,
    kind_info, load_plan, map_head, octree_params, octree_params_of, plan_is_octree, put, with_ring,
    wrong_input,
};
use crate::stage::{PlannedTask, StageError, StageInputs};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The container kinds between the tasks.
pub(super) const CUBES_KIND: &str = "c08.cubes";
pub(super) const FIELD_KIND: &str = "c08.field";
pub(super) const PART_KIND: &str = "c08.part";

/// What one task of the mesh step may plan for: the node's budget (the planner's, lowered by the
/// node setting) less an eighth for what the estimates miss; GPU memory without a limit on a node
/// with no GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Budget {
    pub memory: u64,
    pub gpu_memory: u64,
}

impl Budget {
    pub(super) fn of(node: &Resources) -> Self {
        let less = |b: u64| b - b / 8;
        let gpu_memory = if node.gpu_memory == 0 { u64::MAX } else { less(node.gpu_memory) };
        Self { memory: less(node.memory), gpu_memory }
    }

    /// Whether a task of `memory` and `gpu_memory` fits.
    pub(super) fn holds(&self, memory: u64, gpu_memory: u64) -> bool {
        memory <= self.memory && gpu_memory <= self.gpu_memory
    }
}

/// The task parameter of the CPU slots of a task of a round of many ([`slots`]); without it a
/// task takes every slot of the node.
pub(super) const PARAM_SLOTS: &str = "slots";

/// The CPU slots of one of `tasks` tasks of a kind in a round, on a node with the budget `node`,
/// the task reserving `memory` and, on its kind's GPU variant, `gpu` (its GPU memory and its GPU
/// places): the node's slots times the largest share that the task takes of the node's memory,
/// GPU memory or GPU places, and at least `1/tasks` of them; rounded down, at least one
/// (plans/fv/platform.md §3.10 rule 4: task grain and runner slots so that each core is busy and
/// the memory per task fits). The tasks that the node's memory holds side by side then ask at most
/// the node's slots together, so they do run side by side, and a task alone in its round has the
/// whole node. With every slot each, the 579 solve blocks of gopro-415 at a 12 GiB node ran one at
/// a time on about 10 of 32 cores (pxc-4v44).
pub(super) fn slots(node: &Resources, tasks: usize, memory: u64, gpu: Option<(u64, u32)>) -> u32 {
    let cpu = u64::from(node.cpu.max(1));
    let share = |need: u64, of: u64| match of {
        0 => 0,
        of => u64::try_from(u128::from(cpu) * u128::from(need) / u128::from(of)).unwrap_or(u64::MAX),
    };
    let mut n = (cpu / u64::try_from(tasks.max(1)).unwrap_or(u64::MAX)).max(share(memory, node.memory));
    if let Some((gpu_memory, places)) = gpu.filter(|_| node.gpu > 0) {
        n = n.max(share(gpu_memory, node.gpu_memory)).max(share(u64::from(places), u64::from(node.gpu)));
    }
    u32::try_from(n.clamp(1, cpu)).unwrap_or(u32::MAX)
}

/// A task's CPU slots ([`PARAM_SLOTS`]), when its plan gives them.
pub(super) fn slots_param(params: &BTreeMap<String, String>) -> Option<u32> {
    params.get(PARAM_SLOTS)?.parse().ok().filter(|n| *n > 0)
}

/// The reservation of a task of a round of many: its CPU slots ([`slots_param`]; every slot of
/// the node without it), its memory from [`PARAM_MEMORY`] (the kind's `memory`).
pub(super) fn reservation(params: &BTreeMap<String, String>) -> Vec<Resources> {
    vec![Resources { cpu: slots_param(params).unwrap_or(u32::MAX), ..Resources::TASK_DEFAULT }]
}

// The memory model of the blocked tasks (bytes): what a task's runner holds beyond its start
// (the worker's watch, [`TaskKind::memory`]). Fitted on phone-28 at 4 and 5 GiB nodes (GPU on and
// off, `glibc.malloc.mmap_threshold` fixed for the working set; 330 solve, 310 mesh and 15 cubes
// tasks of finer and coarser layouts; pxc-srlm): on the blocks this model lays out at 5 GiB a
// declaration is 1.2-1.9 times its task's own peak for the solve (it was 2.7-11), 1.1-2.0 for the
// mesh (6-60), 1.15 for the cubes (2.0-4.7), and none under it. The spread is the task's: one
// block peaks within a tenth of itself across runs, two blocks of the same terms differ by twice;
// the bases are most of a small block's declaration.
/// The base of a task of the join: its runner, the plan, the store's buffers.
pub(super) const BASE: u64 = 512 << 20;
/// The own base of a cubes or solve task: the plan, the store's buffers, its threads.
const TASK_BASE: u64 = 128 << 20;
/// A map being read by a cubes block: its stored tiles, the decoded region, its depth and radius
/// and its keys while they grow, for each pixel of the largest window (pxc-q3eb: at most 13 bytes
/// on 29 blocks of gopro-415 and 385 of phone-28, in two layouts each, [`READS`] at once).
const READ_BYTES_PER_PIXEL: u64 = 25;
/// The maps read at once.
const READS: u64 = 8;
/// A sample of a cubes block: the key of its cube, held once a map however many of its samples
/// lie in it, so at most this (pxc-q3eb: 0.33 to 0.6 keys a sample on those blocks, which peak at
/// most 0.37 of their declaration; the pairs of all the samples, gathered and sorted, took 38).
const CUBES_BYTES_PER_SAMPLE: u64 = 8;
/// The samples of a cubes block per sample of its estimate: the footprint bins spread their
/// samples over their volume, so a block on the surface holds more than its share (pxc-hxps,
/// gopro-415's 256 blocks of level 3: the whole within 0.3 % of its estimate, the ten densest
/// 1.4 to 2.0 times theirs; the empty ones less).
const CUBES_SAMPLES_PER_ESTIMATE: u64 = 2;
/// The samples that take a cubes task as long as the read of one more map (pxc-q3eb: 0.64 s of CPU
/// a million samples and 0.12 s a map, the same on gopro-415 and phone-28): what it does, for its
/// share of the slots.
const CUBES_SAMPLES_PER_MAP: u64 = 200_000;
/// A map held by a solve block per pixel of its window: on the GPU variant packed for the device
/// (depth and radius of level 0 and of the pyramid above it, 11 bytes), on the CPU one its depth
/// and radius with the weight-averaged pyramid made beside them (8 to 9). With the two terms below
/// fitted on replayed peaks (pxc-onhg): gopro-415's 32 solve blocks peak 274 MiB + 11.1 bytes a
/// pixel + 66 a leaf of the estimate on the GPU, 8.5 and 128 on the CPU; phone-28's one block at
/// a 4 GiB node 3.52 GiB on the CPU (about 265 bytes a leaf of the estimate beside its maps) and
/// 2.85 on the GPU. pxc-hxps, gopro-415's 267 blocks at a 10 GiB node in fresh CPU runners: the
/// blocks of few leaves peaked 0.65-0.72 times this term and the one below at 13 and 32 bytes
/// (the largest 6.56 GiB, declared 8.36); at 11 and 26 the 203 blocks over 0.3 GiB peak at most
/// about 0.95 times their declaration.
const HELD_BYTES_PER_PIXEL: u64 = 11;
/// The maps being read by a solve block at once, per pixel of its largest window: the reads run
/// on the task's threads beside the tree and the maps already held (the sum of the windows read
/// at once stays near one large window).
const SOLVE_READ_BYTES_PER_PIXEL: u64 = 26;
/// A leaf of a solve block's tree (the leaves that the cubes blocks counted in its padded box,
/// [`BlockCubes::leaves`]) with its cuts, votes, solve and field: the tree is made before the reads
/// and held through them, so its bytes add to the maps' (it was the larger of the two). The CPU
/// variant's votes and solve make it the larger per leaf: about 330 bytes on gopro-415 and 265 on
/// phone-28 (pxc-hxps). pxc-ygvv: the leaves per kept cube are 2 and 4.9 there, so an estimate
/// from the kept cubes alone was 1.5-3.6 times gopro-415's trees over 1 M leaves; the counted
/// leaves are 0.97-1.04 times them. gopro-415 at a 10 GiB node in fresh CPU runners: its 186
/// blocks over 0.3 GiB peak at most 0.91 of their declaration (0.79 at the median).
const SOLVE_BYTES_PER_LEAF: u64 = 330;
/// The GPU variant of a solve has its own host model (pxc-ldx3): the same maps, reads and kept
/// cubes as the CPU one, a base beside them, and a leaf of the tree with its cells packed for the
/// device (the votes and the solve run on the device, so the host holds no CPU votes or solve per
/// leaf). It was the CPU model plus 768 MiB (pxc-hxps). gopro-415's 23 largest and mid-size blocks
/// replayed at a 10 GiB node in fresh device runners (glibc huge pages on, as the worker runs
/// them), own peak against the CPU model's maps term: 0.09-0.53 GiB over it for blocks of a few
/// leaves (whose maps were 3.1-7.1 GiB: the maps packed at 11 bytes a pixel, the device and its
/// staging), and at most 166 bytes a leaf more for trees of 1.5-5.6 M leaves. With the two terms
/// below they peak 0.79-0.94 of their declaration (0.88 at the median); with the old one 0.73-0.97
/// (0.85): the blocks that ran on the device were over-declared, those of large maps under.
/// The device that a fresh runner opens, its staging and the maps packed above the CPU's term.
const SOLVE_GPU_BASE: u64 = 1 << 30;
/// A leaf of the solve block's tree on the GPU variant: the tree, its cuts packed in chunks, and
/// the solved field read back from the device.
const SOLVE_GPU_BYTES_PER_LEAF: u64 = 160;
/// The version of `c08.solve`: 13 since its speed is measured per unit of its work
/// ([`solve_ms`]), not per task: the times of the versions before it are in another unit.
const SOLVE_KIND_VERSION: u32 = 13;
/// The time of a solve block in ms ([`solve_ms`]): for a GiB of its maps' memory on each variant
/// (the reads and their packing or pyramid), and for a million leaves of the estimate: on the GPU
/// variant whole (the tree, the packing, the device and the field), on the CPU variant as CPU
/// time that its slots share (the votes and the solve).
/// Measured (pxc-j4u1, RTX 4090 and 32 threads, gopro-415 at a 16 GiB node, 12 blocks replayed in
/// pairs): 12.2 GiB of maps and 0.2 M leaves 22.0 s on the GPU and 23.4 s on the CPU; 3.3 GiB and
/// no leaf 6.0 and 3.8 s; 8.3 GiB and 10 M leaves 29.1 s and 1,490 CPU s; 1.9 GiB and 2.6 M leaves
/// 10.8 s and 250 CPU s. The host was full (the CPU variant got 2-8 of its 5-23 slots), so its CPU
/// time of a leaf counts here, not its wall: 84-140 s a million beside the GPU variant's, rounded
/// up for the slots that wait.
const SOLVE_GPU_MS_PER_MAPS_GIB: f64 = 1800.0;
const SOLVE_CPU_MS_PER_MAPS_GIB: f64 = 1600.0;
const SOLVE_GPU_MS_PER_MLEAF: f64 = 1800.0;
const SOLVE_CPU_MS_PER_MLEAF: f64 = 150_000.0;
/// A mesh task's own base: small blocks of the checker board (a few leaves) peaked 0.14 GiB
/// task-own, which the per-leaf term does not reach (pxc-wnda).
const MESH_BASE: u64 = 160 << 20;
/// A leaf of a mesh block's tree (its own field, the edges of the fields that touch it, the grid
/// with its index and neighbour lists, and the part it makes), of the solve block's estimate:
/// 155-190 bytes fitted on phone-28's blocks of up to 1.3 M leaves, 235 on a block of 2.8 M.
/// pxc-ygvv, gopro-415 at a 10 GiB node in fresh CPU runners, per leaf the solve counted: at most
/// 200 over the base (its blocks peak at most 0.77 of this declaration; 0.89 at 200 a leaf).
const MESH_BYTES_PER_LEAF: u64 = 240;
/// The join per four bytes of the parts (unpacked): the parts, the joined surface, the candidates.
/// Fitted with [`JOIN_SMALL_BYTES`] on two sizes, peaks in fresh runners: gopro-415's 2.69 GB of
/// parts 7.90 GiB (pxc-hxps; 8.67 in the census run, where 18 declared 11.77) and phone-28's
/// 350 MiB 1783 MiB at a 4 GiB node (pxc-3ldq; 1.06 times 512 MiB + 3.25 a byte): both 0.95 of
/// their declaration.
const JOIN_BYTES_PER_FOUR_PART_BYTES: u64 = 12;
/// A join holds one byte more per byte of its parts up to this many (pxc-3ldq): the small set's
/// join peaks about 320 MiB over the large set's rate, which a tiny join (a few leaves, near its
/// base, as the whole octree task of a few leaves) does not reach.
const JOIN_SMALL_BYTES: u64 = 320 << 20;
/// The blocks are octree nodes at least this many solve-level paddings wide.
const MIN_BLOCK_PADDINGS: u64 = 2;

fn encode_err(e: impl ToString) -> TaskFailure {
    TaskFailure::Error { code: "encode".into(), detail: e.to_string() }
}

fn u64s(v: impl IntoIterator<Item = u64>) -> Vec<u8> {
    v.into_iter().flat_map(u64::to_le_bytes).collect()
}

fn read_u64s(b: &[u8]) -> Vec<u64> {
    b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn read_f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// The chunks `ids` of a container of `kind`, after its JSON header (chunk 1).
pub(super) fn read_container<T: serde::de::DeserializeOwned>(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    kind: &str,
    ids: &[u32],
) -> Result<(T, Vec<Vec<u8>>), TaskFailure> {
    let mut read = store.open_container(name, &READ_BUDGET)?;
    if read.head().kind() != kind {
        return Err(wrong_input(format!("{name} is a {}, not a {kind}", read.head().kind())));
    }
    let mut all = vec![1];
    all.extend_from_slice(ids);
    let mut chunks = read.chunks(&all, &READ_BUDGET)?;
    drop(read);
    let json = chunks.remove(0);
    let header =
        serde_json::from_slice(&json).map_err(|e| wrong_input(format!("the header of {name}: {e}")))?;
    Ok((header, chunks))
}

/// One column chunk of a container between C8 tasks: its id, element count, bytes, and the
/// bytes of one number and the numbers of one element (for the record filter of its codec).
pub(super) type Column = (u32, u64, Vec<u8>, [u8; 2]);

pub(super) fn write_container(
    env: &dyn TaskEnv,
    kind: &str,
    header: &impl Serialize,
    chunks: Vec<Column>,
) -> Result<ContentHash, TaskFailure> {
    let mut w = ContainerWriter::new(kind, 1).map_err(encode_err)?;
    let json = parallaxcraft_types::canonical::to_canonical_json(header).map_err(encode_err)?;
    w.chunk(1, 1, json).map_err(encode_err)?;
    for (id, n, bytes, [lane, lanes]) in chunks {
        w.records(id, n, bytes, lane, lanes).map_err(encode_err)?;
    }
    let (_, bytes) = w.finish().map_err(encode_err)?;
    put(env, &bytes)
}

/// The header of a `c08.cubes` artifact; its chunks: 10 the kept keys, 11 the counts per level,
/// 12 the counts per sub-cell, 13 the shared pairs (key, image), 14 the leaves per sub-cell for
/// the tree depths from `leaves_depth` up ([`BlockCubes::leaves`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CubesHeader {
    #[serde(with = "parallaxcraft_types::u64_text")]
    node: u64,
    deepest: u32,
    #[serde(with = "parallaxcraft_types::u64_text")]
    samples: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    cubes: u64,
    leaves_depth: u32,
}

/// A block's cubes without its kept keys (what the host reads to lay out the solve).
fn read_cubes(store: &dyn ArtifactStore, name: &ContentHash, kept: bool) -> Result<BlockCubes, TaskFailure> {
    let ids: &[u32] = if kept { &[11, 12, 13, 14, 10] } else { &[11, 12, 13, 14] };
    let (h, c): (CubesHeader, _) = read_container(store, name, CUBES_KIND, ids)?;
    let shared = read_u64s(&c[2]).chunks(2).map(|p| (p[0], p.get(1).copied().unwrap_or(0) as u32)).collect();
    Ok(BlockCubes {
        node: h.node,
        deepest: h.deepest,
        samples: h.samples,
        cubes: h.cubes,
        levels: read_u64s(&c[0]),
        cells: read_u64s(&c[1]),
        shared,
        kept: if kept { read_u64s(&c[4]) } else { vec![] },
        leaves_depth: h.leaves_depth,
        leaves: read_u64s(&c[3]),
    })
}

/// The header of a `c08.field` artifact (chunks: 10 keys, 11 u, 12 band, 13 supported, 14 the maps
/// agreeing, 15 the maps seeing through) and of a `c08.part` (chunks: 10 vertex identities, 11
/// positions, 12 levels, 13 marks: [`SUPPORTED`] and [`AGREED`], 14 patches, 15 triangles): the block, the tree's depth, its leaves and those with a vote, and the leaves
/// of the whole tree the solve made (the block's padded region).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BlockHeader {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub node: u64,
    pub depth: u32,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub leaves: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub voted: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub tree: u64,
}

/// The marks of a vertex of a `c08.part` (chunk 13, a byte each): supported, agreed.
pub(super) const SUPPORTED: u8 = 1;
pub(super) const AGREED: u8 = 2;

fn read_field(store: &dyn ArtifactStore, name: &ContentHash) -> Result<(BlockHeader, Field), TaskFailure> {
    let (h, c): (BlockHeader, _) = read_container(store, name, FIELD_KIND, &[10, 11, 12, 13, 14, 15])?;
    let f = Field {
        keys: read_u64s(&c[0]),
        u: read_f32s(&c[1]),
        band: c[2].clone(),
        supported: c[3].iter().map(|b| *b != 0).collect(),
        agree: c[4].clone(),
        through: c[5].clone(),
    };
    let n = f.keys.len();
    let lens = [f.u.len(), f.band.len(), f.supported.len(), f.agree.len(), f.through.len()];
    if lens.iter().any(|len| *len != n) {
        return Err(wrong_input(format!("the field {name} has layers of other lengths")));
    }
    Ok((h, f))
}

/// The chunks of a `c08.part`, decoded: 10 the vertex identities, 11 the positions, 14 the
/// patches, 15 the triangles (12 the levels: [`read_f32s`]; 13 the marks: a byte each).
pub(super) fn read_ids(b: &[u8]) -> Vec<u128> {
    b.as_chunks::<16>().0.iter().map(|b| u128::from_le_bytes(*b)).collect()
}

pub(super) fn read_at(b: &[u8]) -> Vec<[f64; 3]> {
    b.as_chunks::<24>()
        .0
        .iter()
        .map(|b| {
            std::array::from_fn(|i| f64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap_or([0; 8])))
        })
        .collect()
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

pub(super) fn read_patches(b: &[u8]) -> Vec<DualPatch> {
    b.as_chunks::<20>()
        .0
        .iter()
        .map(|r| DualPatch {
            key: u64::from_le_bytes(r[..8].try_into().unwrap_or([0; 8])),
            first: u32_at(r, 8),
            count: u32_at(r, 12),
            support: u32_at(r, 16),
        })
        .collect()
}

pub(super) fn read_triangles(b: &[u8]) -> Vec<[u32; 3]> {
    b.as_chunks::<12>().0.iter().map(|r| [0, 4, 8].map(|i| u32_at(r, i))).collect()
}

pub(super) fn read_part(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<(BlockHeader, mesh::Dual), TaskFailure> {
    let (h, c): (BlockHeader, _) = read_container(store, name, PART_KIND, &[10, 11, 12, 13, 14, 15])?;
    let ids = read_ids(&c[0]);
    let at = read_at(&c[1]);
    let levels = read_f32s(&c[2]);
    if at.len() != ids.len() || levels.len() != ids.len() || c[3].len() != ids.len() {
        return Err(wrong_input(format!("the part {name} has vertex layers of other lengths")));
    }
    let vertices = (0..ids.len())
        .map(|i| Vertex {
            id: ids[i],
            at: at[i],
            level: levels[i],
            supported: c[3][i] & SUPPORTED != 0,
            agreed: c[3][i] & AGREED != 0,
        })
        .collect();
    let patches = read_patches(&c[4]);
    let triangles = read_triangles(&c[5]);
    let n = ids.len();
    let runs = patches.iter().any(|p| p.first as usize + p.count as usize > triangles.len());
    if runs || triangles.iter().flatten().any(|v| *v as usize >= n) {
        return Err(wrong_input(format!("the part {name} has patches or triangles past its layers")));
    }
    Ok((h, mesh::Dual { vertices, patches, triangles }))
}

fn mark(on: bool, bit: u8) -> u8 {
    if on { bit } else { 0 }
}

pub(super) fn node_name(node: u64) -> String {
    let c = coords_of(node);
    format!("{}-{}-{}-{}", level_of(node), c[0], c[1], c[2])
}

pub(super) fn node_param(params: &BTreeMap<String, String>, name: &str) -> Result<u64, TaskFailure> {
    params.get(name).and_then(|t| t.parse().ok()).ok_or_else(|| wrong_input(format!("no parameter {name}")))
}

fn items_param(params: &BTreeMap<String, String>) -> Result<Vec<u32>, TaskFailure> {
    let text = params.get("items").ok_or_else(|| wrong_input("no items parameter"))?;
    text.split(',')
        .filter(|t| !t.is_empty())
        .map(|t| t.parse().map_err(|_| wrong_input("a bad item")))
        .collect()
}

fn items_text(items: &[u32]) -> String {
    items.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// The lattice whose cells are the finest cells of a tree `depth` levels deep.
pub(super) fn depth_lattice(plan: &SurfacePlan, depth: u32) -> Result<Lattice, String> {
    let cell = root_side(&plan.volume) / f64::from(1u32 << depth);
    Lattice::new(plan.volume, cell, 1 << tree::COORD_BITS).map_err(|e| e.to_string())
}

fn unit_box_f64(b: UnitBox) -> ([f64; 3], [f64; 3]) {
    (b.0.map(|v| v as f64), b.1.map(|v| v as f64))
}

/// The pixels of a map's window that sees the box `b` (lattice units of `lattice`), with a margin
/// of two pixels; `None` when it does not see it.
fn window_of(view: &DepthView, lattice: &Lattice, b: UnitBox) -> Option<[u32; 4]> {
    let (lo, hi) = unit_box_f64(b);
    block::box_window(view, lattice, lo, hi, 2.0, 0.0)
}

/// Item `i`'s map over the window that sees the box `b` (lattice units of `lattice`), checked
/// against the plan, with the owner rule of its physical image's views (`owners`, from
/// [`item_owners`]); `None` when the map does not see the box.
fn read_window(
    store: &dyn ArtifactStore,
    plan: &SurfacePlan,
    owners: &[Option<Owner>],
    dp: &DepthParams,
    i: u32,
    lattice: &Lattice,
    b: UnitBox,
) -> Result<Option<DepthImage>, TaskFailure> {
    let it = plan
        .items
        .get(i as usize)
        .ok_or_else(|| wrong_input("a block names an item the plan does not have"))?;
    let bad = |e: parallaxcraft_artifact::depth::DepthError| wrong_input(format!("the map {}: {e}", it.map));
    let m = map_head(store, &it.map)?;
    let h = &m.header;
    if h.frame != plan.frame || h.image != it.image || h.work_volume != plan.volume {
        return Err(wrong_input(format!("the map {} is not the one the plan bound", it.map)));
    }
    let view = h.view.at_level(0, m.grid.width, m.grid.height);
    let Some(window) = window_of(&view, lattice, b) else { return Ok(None) };
    let (region, tiles) = m.grid.covering(with_ring(window, m.grid.width, m.grid.height));
    let ids: Vec<u32> = tiles.iter().map(|k| MapChunks::tile_id(0, *k)).collect();
    let chunks = store.chunks(&it.map, &m.head, &ids, &READ_BUDGET)?;
    let chunks: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
    let level = MapChunks::region_depth(h, 0, &m.index, region, &tiles, &chunks).map_err(bad)?;
    let layers = SampleMap::depth_radius(view, level.region, &level.depth, &level.valid, dp, window);
    let owner = owners.get(i as usize).cloned().flatten();
    let mut d = DepthImage::of_layers(&view, layers).with_owner(owner);
    // The map's precision factor in the distance weight, from the plan.
    d.precision = plan.reach.get(i as usize).map_or_else(Default::default, |r| r.precision);
    Ok(Some(d))
}

/// The maps of `items` over the windows that see box `b`, each as `made` makes it of the item and
/// its map, in item order (the order of the votes), [`READS`] at a time.
fn read_windows<T: Send>(
    env: &dyn TaskEnv,
    plan: &SurfacePlan,
    items: &[u32],
    lattice: &Lattice,
    b: UnitBox,
    made: impl Fn(u32, DepthImage) -> Result<T, TaskFailure> + Sync,
) -> Result<Vec<T>, TaskFailure> {
    let dp = DepthParams::from_canonical(&plan.depth_params).map_err(wrong_input)?;
    let owners = item_owners(plan)?;
    // [`READS`] lanes take the next map as each ends, so a lane never waits for the slowest map
    // of a chunk (pxc-q8fv: a whole-map window beside small ones held the other 7 reads); at most
    // [`READS`] maps are read at once, as the memory model has it.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lanes: Vec<Vec<(usize, T)>> = (0..READS as usize)
        .into_par_iter()
        .map(|_| {
            let mut got = Vec::new();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(i) = items.get(k) else { return Ok(got) };
                env.check_cancel()?;
                if let Some(m) = read_window(env.store(), plan, &owners, &dp, *i, lattice, b)? {
                    got.push((k, made(*i, m)?));
                }
            }
        })
        .collect::<Result<_, TaskFailure>>()?;
    let mut read: Vec<(usize, T)> = lanes.into_iter().flatten().collect();
    read.sort_unstable_by_key(|r| r.0);
    Ok(read.into_iter().map(|r| r.1).collect())
}

pub(super) fn checked_plan(env: &dyn TaskEnv, input: &TaskInput) -> Result<SurfacePlan, TaskFailure> {
    let plan = input.inputs.first().ok_or_else(|| wrong_input("the first input is the plan"))?;
    let plan = load_plan(env.store(), plan)?;
    if !plan_is_octree(&plan) || plan.params.get("octree.kernel").map(String::as_str) != Some(OCTREE_KERNEL) {
        return Err(wrong_input("the plan was made by another method or kernel version"));
    }
    Ok(plan)
}

#[derive(Debug)]
pub(super) struct CubesTask;
#[derive(Debug)]
pub(super) struct SolveTask;
#[derive(Debug)]
pub(super) struct MeshTask;
#[derive(Debug)]
pub(super) struct DualTask;

pub(super) static CUBES: CubesTask = CubesTask;
pub(super) static SOLVE: SolveTask = SolveTask;
pub(super) static MESH: MeshTask = MeshTask;
pub(super) static DUAL: DualTask = DualTask;

fn declared(params: &BTreeMap<String, String>, key: &str) -> Option<u64> {
    params.get(key)?.parse().ok()
}

impl TaskKind for CubesTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.cubes")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    /// Its share of the node's slots ([`slots`]): its maps are read and cut into cubes in
    /// parallel.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        reservation(params)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params, PARAM_MEMORY)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = checked_plan(env, input)?;
        let op = octree_params_of(&plan);
        let node = node_param(&input.params, "node")?;
        let frame = CubeFrame::new(&plan.volume, &op, node).map_err(TaskFailure::from)?;
        let items = items_param(&input.params)?;
        let start = Instant::now();
        let owned = block::node_box(node, frame_depth(&op));
        let made =
            read_windows(env, &plan, &items, &frame.lattice, owned, |i, m| Ok(frame.map_cubes(&m, i, &op)))?;
        count_us(env, STAT_MAPS_US, start.elapsed());
        env.count(STAT_CUBES_HELD, made.iter().map(|m| m.keys.len() as u64).sum());
        let start = Instant::now();
        let c = frame.finish(made, &op);
        count_us(env, STAT_OCTREE_US, start.elapsed());
        env.count(STAT_CUBES_SAMPLES, c.samples);
        let header = CubesHeader {
            node,
            deepest: c.deepest,
            samples: c.samples,
            cubes: c.cubes,
            leaves_depth: c.leaves_depth,
        };
        let shared = u64s(c.shared.iter().flat_map(|(k, i)| [*k, u64::from(*i)]));
        write_container(
            env,
            CUBES_KIND,
            &header,
            vec![
                (10, c.kept.len() as u64, u64s(c.kept.iter().copied()), [8, 1]),
                (11, c.levels.len() as u64, u64s(c.levels.iter().copied()), [8, 1]),
                (12, c.cells.len() as u64, u64s(c.cells.iter().copied()), [8, 1]),
                (13, c.shared.len() as u64, shared, [8, 2]),
                (14, c.leaves.len() as u64, u64s(c.leaves.iter().copied()), [8, 1]),
            ],
        )
    }
}

/// The finest units of the cubes (the cells of `max_depth`).
fn frame_depth(op: &OctreeParams) -> u32 {
    op.max_depth.min(tree::COORD_BITS)
}

/// About the time in ms of a solve block on the GPU variant or on the CPU variant with its slots,
/// on a development node with nothing else to do: from the memory of its maps (what its
/// declaration holds beside its leaves) and the leaves of its estimate. The two are not in
/// proportion: gopro-415's 11 GiB blocks have 0.01 to 2.4 M leaves.
fn solve_ms(params: &BTreeMap<String, String>, on_gpu: bool) -> Option<f64> {
    let leaves = declared(params, PARAM_ESTIMATE)?;
    let maps = declared(params, PARAM_MEMORY)?.saturating_sub(SOLVE_BYTES_PER_LEAF * leaves);
    let (maps, leaves) = (maps as f64 / f64::from(1u32 << 30), leaves as f64 / 1e6);
    Some(if on_gpu {
        SOLVE_GPU_MS_PER_MAPS_GIB * maps + SOLVE_GPU_MS_PER_MLEAF * leaves
    } else {
        let slots = f64::from(slots_param(params)?);
        SOLVE_CPU_MS_PER_MAPS_GIB * maps + SOLVE_CPU_MS_PER_MLEAF * leaves / slots
    })
}

impl TaskKind for SolveTask {
    fn info(&self) -> KindInfo {
        KindInfo { version: SOLVE_KIND_VERSION, ..kind_info("c08.solve") }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    /// The CPU variant's share of the node's slots ([`slots`]) and its memory ([`PARAM_MEMORY`]);
    /// the GPU variant has its own ([`PARAM_GPU_SLOTS`], [`PARAM_GPU_HOST`]): the maps, the tree
    /// and the packing before its device part and the field after it, beside the blocks that
    /// hold the device.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let mut r = reservation(params);
        if let Some(memory) = declared(params, PARAM_MEMORY) {
            r[0].memory = memory;
        }
        r
    }

    /// The floor of both variants: the smaller of the two models.
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        let cpu = declared(params, PARAM_MEMORY)?;
        Some(declared(params, PARAM_GPU_HOST).map_or(cpu, |gpu| gpu.min(cpu)))
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_surface::gpu::OCTREE_KERNEL_ID)
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params, PARAM_GPU_MEMORY)
    }

    /// The cells and the maps are packed on the host before the lease; every device buffer of
    /// the votes and the solve is made and freed in `Job::run`, under it (pxc-7zr2).
    fn gpu_memory_under_lease(&self) -> bool {
        true
    }

    /// Its memory on the GPU variant, a model of its own ([`PARAM_GPU_HOST`]: the maps, reads
    /// and tree the host keeps for the device part, with the device); the CPU variant declares
    /// [`PARAM_MEMORY`] in its reservation.
    fn gpu_host_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params, PARAM_GPU_HOST)
    }

    fn gpu_slots(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        params.get(PARAM_GPU_SLOTS)?.parse().ok().filter(|n| *n > 0)
    }

    /// The time of its model ([`solve_ms`]), one unit for each variant.
    fn work(&self, _items: &[String], params: &BTreeMap<String, String>, on_gpu: bool) -> Option<u64> {
        solve_ms(params, on_gpu).map(|ms| (ms.round() as u64).max(1))
    }

    /// By block ([`solve_ms`]): one of many maps and few leaves reads and packs them for most of
    /// its time, on the CPU as fast as on the GPU (measured 0.6-1.1 times its time), so it need
    /// not wait for a busy device; a leaf's votes and solve take the CPU about 100 CPU s a
    /// million (measured on a full host 2.7 times the GPU's time for 0.9 M leaves on 11 slots,
    /// which declares 1.9, and 6-31 times for the blocks of more leaves a slot, which declare
    /// more than the speed rule takes, `parallaxcraft_jobs::CPU_STANDS_IN_MILLI`). Of gopro-415's
    /// 182 blocks at a 16 GiB node, the 81 that it takes hold 40 % of the solves' time on the
    /// device; over all of them the GPU model explains 82 % of the variance of the recorded times
    /// (pxc-j4u1). `phone-28` fits the node whole: its one `c08.octree` task, 16.4 s on the GPU and
    /// 257 s on the CPU (226 s of them the solve of the leaves), declares none.
    fn cpu_per_gpu(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<f64> {
        Some(solve_ms(params, false)? / solve_ms(params, true)?)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = checked_plan(env, input)?;
        let op = octree_params_of(&plan);
        let node = node_param(&input.params, "node")?;
        let depth = node_param(&input.params, "depth")? as u32;
        if depth == 0 || depth > frame_depth(&op) {
            return Err(wrong_input("the depth of the tree is out of range"));
        }
        let own = block::node_box(node, depth);
        let region = block::Region::of(node, depth, &op);
        let tree_box = block::tree_box(node, depth, &op);
        // The kept cubes around the block, and those coarser than every cubes block.
        let mut kept: Vec<u64> = input
            .params
            .get("coarse")
            .map(|t| t.split(',').filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).collect())
            .unwrap_or_default();
        for c in &input.inputs[1..] {
            let cubes = read_cubes(env.store(), c, true)?;
            kept.extend(cubes.kept.into_iter().filter(|k| block::cell_meets(*k, depth, &tree_box)));
        }
        kept.par_sort_unstable();
        kept.dedup();
        let kept = parallaxcraft_surface::octree::lifted(kept, depth);
        let lattice = depth_lattice(&plan, depth).map_err(wrong_input)?;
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
        // The maps are read after the tree, and only when its leaves meet the block's padded box:
        // a block of empty space (no leaf) reads no map and never takes the device (pxc-q8fv:
        // gopro-415's empty blocks read about 400 maps for 4-7 s and waited for the device).
        let maps: Vec<DepthImage>;
        let mut read_time = std::time::Duration::ZERO;
        let padded = region.padded;
        let start = Instant::now();
        let (field, voted, leaves) = {
            let _span = tracing::info_span!("octree block", node).entered();
            let clock = (Report::default(), Instant::now());
            let mut prepared =
                Prepared::of_cubes(&[], header, &op, depth, kept, Some(region), clock, &cancel)
                    .map_err(TaskFailure::from)?;
            let items = items_param(&input.params)?;
            let solved = if prepared.cuts.is_empty() {
                // A tree with no leaf reads no map and has nothing for the device.
                maps = Vec::new();
                prepared.solve(&cancel).map_err(|_| TaskFailure::Cancelled)?
            } else if input.on_gpu() {
                // The cells packed for the device, then each map packed as it is read, in its
                // place: the device waits for no packing, and the host holds each map once, packed
                // (pxc-ylfr: packed under the lease, 6-11 s of the device's 10-12 s a block).
                maps = Vec::new();
                let runner = env.gpu_runner()?;
                let job = gpu_octree::Job::new(&prepared, gpu_octree::CHUNK_CELLS)?;
                prepared.lap("pack");
                let read = Instant::now();
                let p = &prepared;
                let packed = read_windows(env, &plan, &items, &lattice, padded, |_, m| {
                    gpu_octree::PackedMap::new(p, &m).map_err(TaskFailure::from)
                })?;
                read_time = read.elapsed();
                count_us(env, STAT_MAPS_US, read_time);
                prepared.lap("read");
                let device = env.gpu()?;
                prepared.lap("wait");
                let (solved, stats) = job.with_maps(packed).run(&runner, &prepared, None, env.cancel())?;
                drop(device);
                prepared.lap("device");
                count_us(env, STAT_GPU_VOTES_US, stats.votes.gpu_time());
                count_us(env, STAT_GPU_SOLVE_US, stats.solve.gpu_time());
                solved
            } else {
                let read = Instant::now();
                maps = read_windows(env, &plan, &items, &lattice, padded, |_, m| Ok(m))?;
                read_time = read.elapsed();
                count_us(env, STAT_MAPS_US, read_time);
                prepared.maps = &maps;
                prepared.lap("read");
                prepared.solve(&cancel).map_err(|_| TaskFailure::Cancelled)?
            };
            let leaves = prepared.report().leaves;
            let (field, voted) = prepared.field(&solved, own, &cancel).map_err(TaskFailure::from)?;
            tracing::info!(report = ?prepared.report(), "c08 octree block");
            for (part, seconds) in &prepared.report().seconds {
                count_us(env, &format!("c08.octree.{part}.us"), std::time::Duration::from_secs_f64(*seconds));
            }
            (field, voted, leaves)
        };
        // The octree's own time, the map reads left out (they have their own statistic).
        count_us(env, STAT_OCTREE_US, start.elapsed().saturating_sub(read_time));
        env.count("c08.solve.leaves", leaves);
        drop(maps);
        let header = BlockHeader { node, depth, leaves: field.keys.len() as u64, voted, tree: leaves };
        let n = field.keys.len() as u64;
        write_container(
            env,
            FIELD_KIND,
            &header,
            vec![
                (10, n, u64s(field.keys.iter().copied()), [8, 1]),
                (11, n, f32s(&field.u), [4, 1]),
                (12, n, field.band, [1, 1]),
                (13, n, field.supported.iter().map(|s| u8::from(*s)).collect(), [1, 1]),
                (14, n, field.agree, [1, 1]),
                (15, n, field.through, [1, 1]),
            ],
        )
    }
}

impl TaskKind for MeshTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.mesh")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    /// Its share of the node's slots ([`slots`]).
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        reservation(params)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params, PARAM_MEMORY)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = checked_plan(env, input)?;
        let op = octree_params_of(&plan);
        let node = node_param(&input.params, "node")?;
        let depth = node_param(&input.params, "depth")? as u32;
        let own = block::node_box(node, depth);
        let [_, first, rest @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the inputs: the plan, the block's field, the fields that touch it"));
        };
        let (h, field) = read_field(env.store(), first)?;
        if h.node != node || h.depth != depth {
            return Err(wrong_input("the first field is not the block's"));
        }
        let mut fields = vec![field];
        for f in rest {
            let (o, field) = read_field(env.store(), f)?;
            if o.depth != depth {
                return Err(wrong_input("a field of another tree"));
            }
            fields.push(field.touching(depth, &own));
        }
        let cancel = || env.cancel().load(Ordering::Relaxed);
        let dual =
            block::mesh_block(fields, depth, &plan.volume, own, &op, &cancel).map_err(TaskFailure::from)?;
        let n = dual.vertices.len() as u64;
        let mut at = Vec::with_capacity(24 * dual.vertices.len());
        for v in &dual.vertices {
            at.extend(v.at.iter().flat_map(|x| x.to_le_bytes()));
        }
        let levels: Vec<f32> = dual.vertices.iter().map(|v| v.level).collect();
        let mut patches = Vec::with_capacity(20 * dual.patches.len());
        for p in &dual.patches {
            patches.extend(p.key.to_le_bytes());
            patches.extend(p.first.to_le_bytes());
            patches.extend(p.count.to_le_bytes());
            patches.extend(p.support.to_le_bytes());
        }
        write_container(
            env,
            PART_KIND,
            &h,
            vec![
                (10, n, dual.vertices.iter().flat_map(|v| v.id.to_le_bytes()).collect(), [8, 2]),
                (11, n, at, [8, 3]),
                (12, n, f32s(&levels), [4, 1]),
                (
                    13,
                    n,
                    dual.vertices
                        .iter()
                        .map(|v| mark(v.supported, SUPPORTED) | mark(v.agreed, AGREED))
                        .collect(),
                    [1, 1],
                ),
                (14, dual.patches.len() as u64, patches, [4, 5]),
                (
                    15,
                    dual.triangles.len() as u64,
                    dual.triangles.iter().flatten().flat_map(|v| v.to_le_bytes()).collect(),
                    [4, 3],
                ),
            ],
        )
    }
}

impl TaskKind for DualTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.dual")
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        candidate_values(settings)
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared(params, PARAM_MEMORY)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan = checked_plan(env, input)?;
        let op = octree_params_of(&plan);
        let depth = node_param(&input.params, "depth")? as u32;
        // The parts side by side (all are held for the join), in their order.
        let read: Vec<_> =
            input.inputs[1..].par_iter().map(|p| read_part(env.store(), p)).collect::<Result<_, _>>()?;
        let (mut parts, mut leaves, mut voted) = (Vec::with_capacity(read.len()), 0u64, 0u64);
        for (h, part) in read {
            if h.depth != depth {
                return Err(wrong_input("a part of another tree"));
            }
            leaves += h.leaves;
            voted += h.voted;
            parts.push(part);
        }
        let start = Instant::now();
        let dual = mesh::join_parts(parts).map_err(TaskFailure::from)?;
        let lattice = depth_lattice(&plan, depth).map_err(wrong_input)?;
        let header = CandidatesHeader {
            frame: plan.frame,
            work_volume: plan.volume,
            resolution: lattice.cell,
            kernel: OCTREE_KERNEL.into(),
            params: plan.params.clone(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let voxels = VoxelCounts { known: voted, unknown: leaves - voted.min(leaves), ambiguous: 0 };
        let (candidates, trim) =
            parallaxcraft_surface::octree::candidates_of(dual, header, &lattice, &op, voxels)
                .map_err(TaskFailure::from)?;
        count_us(env, "c08.dual.us", start.elapsed());
        tracing::info!(?trim, "c08 dual");
        // Past one selection task's budget, in pieces (pxc-esm7).
        if let Some(index) = super::pieces::publish(env, &candidates, &input.params, lattice.cell)? {
            return Ok(index);
        }
        let (_, bytes) = candidates.encode().map_err(|e| wrong_input(e.to_string()))?;
        put(env, &bytes)
    }
}

/// A block of the plan: its node, the items whose maps see it, its memory and GPU memory, and
/// what they are estimated from: the samples of a cubes block, the leaves of a solve block's
/// tree (each task gets its estimate as a parameter, [`PARAM_ESTIMATE`]).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Planned {
    pub node: u64,
    pub items: Vec<u32>,
    pub memory: u64,
    pub gpu_memory: u64,
    /// The host memory of the solve's GPU variant (0 for a cubes block).
    pub gpu_host: u64,
    pub samples: u64,
    pub leaves: u64,
}

/// The parameter of a solve task's host memory on its GPU variant ([`SOLVE_GPU_BASE`],
/// [`SOLVE_GPU_BYTES_PER_LEAF`]) and of that variant's CPU slots ([`slots`]).
const PARAM_GPU_HOST: &str = "gpu_host_memory";
const PARAM_GPU_SLOTS: &str = "gpu_slots";

/// The parameter of a cubes or solve task with what its plan estimated: the samples of the
/// cubes block, the leaves of the solve block's tree (what it counted, [`block_count`]).
pub(super) const PARAM_ESTIMATE: &str = "estimate";

/// What a cubes task counted (the samples of its block) or a solve task's tree held (its
/// leaves), from its output.
pub(super) fn block_count(
    store: &dyn ArtifactStore,
    kind: &str,
    output: &ContentHash,
) -> Result<u64, TaskFailure> {
    match kind {
        "c08.cubes" => Ok(read_container::<CubesHeader>(store, output, CUBES_KIND, &[])?.0.samples),
        "c08.solve" => Ok(read_container::<BlockHeader>(store, output, FIELD_KIND, &[])?.0.tree),
        _ => Err(wrong_input(format!("{kind} counts no block"))),
    }
}

/// The covered box of each item in lattice units of `lattice`.
fn covered(plan: &SurfacePlan, lattice: &Lattice) -> Vec<UnitBox> {
    plan.reach
        .iter()
        .map(|r| {
            let (lo, hi) = super::lattice_box(lattice, r.coverage, 0.0);
            (lo.map(|v| v.floor().max(0.0) as u64), hi.map(|v| v.ceil().max(0.0) as u64 + 1))
        })
        .collect()
}

/// Where each item's samples lie for the cubes blocks' estimate: each footprint bin that holds
/// some (the plan's partition of the work volume's box) cut to the item's covered box
/// (`covers`, finest units of `lattice`), with its samples; they are spread evenly over it.
fn sample_boxes(
    plan: &SurfacePlan,
    lattice: &Lattice,
    covers: &[UnitBox],
) -> Result<Vec<Vec<(UnitBox, f64)>>, String> {
    let n = plan.partition.ok_or("the plan has no partition of its items' samples")?;
    let side = |a: usize| plan.volume.max[a] - plan.volume.min[a];
    let edge = |a: usize, i: u32| f64::from(i) * side(a) / f64::from(n[a]) / lattice.cell;
    Ok(covers
        .iter()
        .zip(&plan.reach)
        .map(|(cov, r)| {
            r.bins
                .iter()
                .filter_map(|[bin, samples]| {
                    let i = [bin % n[0], (bin / n[0]) % n[1], bin / (n[0] * n[1])];
                    let lo: [u64; 3] =
                        std::array::from_fn(|a| (edge(a, i[a]).floor().max(0.0) as u64).max(cov.0[a]));
                    let hi: [u64; 3] =
                        std::array::from_fn(|a| (edge(a, i[a] + 1).ceil().max(0.0) as u64).min(cov.1[a]));
                    (0..3).all(|a| lo[a] < hi[a]).then_some(((lo, hi), f64::from(*samples)))
                })
                .collect()
        })
        .collect())
}

fn volume_of(b: &UnitBox) -> f64 {
    (0..3).map(|a| b.1[a].saturating_sub(b.0[a]) as f64).product()
}

fn overlap(a: &UnitBox, b: &UnitBox) -> f64 {
    (0..3).map(|i| a.1[i].min(b.1[i]).saturating_sub(a.0[i].max(b.0[i])) as f64).product()
}

/// The children of an octree node.
fn children(node: u64) -> impl Iterator<Item = u64> {
    let (l, c) = (level_of(node), coords_of(node));
    (0..8u32).map(move |o| key(l + 1, [2 * c[0] + (o & 1), 2 * c[1] + ((o >> 1) & 1), 2 * c[2] + (o >> 2)]))
}

/// The cubes blocks: the nodes of the coarsest level whose every node's cubes task fits
/// `budget`, each with the items whose samples can lie in it (for the estimate, each item's
/// samples of a footprint bin spread evenly over the bin cut to its covered box,
/// [`sample_boxes`]). `Err`: no level up to the blocks' finest fits.
pub(super) fn cubes_layout(plan: &SurfacePlan, budget: Budget) -> Result<Vec<Planned>, String> {
    let op = octree_params();
    let unit = frame_depth(&op);
    let lattice = depth_lattice(plan, unit)?;
    let covers = covered(plan, &lattice);
    let boxes = sample_boxes(plan, &lattice, &covers)?;
    let extent = lattice.cubes;
    let finest = unit.saturating_sub(8);
    // The nodes of each level that items can reach: the children of the last level's.
    let mut nodes = vec![key(0, [0; 3])];
    for _ in 0..=finest {
        let mut blocks = Vec::new();
        let mut fits = true;
        for node in nodes {
            let b = block::node_box(node, unit);
            if (0..3).any(|a| b.0[a] >= extent[a]) {
                continue;
            }
            let (mut samples, mut largest, mut items) = (0f64, 0u64, Vec::new());
            for (item, (cov, r)) in covers.iter().zip(&plan.reach).enumerate() {
                if overlap(cov, &b) <= 0.0 {
                    continue;
                }
                let Some(w) = window_of(&r.view, &lattice, b) else { continue };
                samples += boxes[item].iter().map(|(x, s)| s * overlap(x, &b) / volume_of(x)).sum::<f64>();
                largest = largest.max(u64::from(w[2]) * u64::from(w[3]));
                items.push(item as u32);
            }
            if items.is_empty() {
                continue;
            }
            // The last maps being read beside the cubes of the others.
            let most = CUBES_SAMPLES_PER_ESTIMATE * samples.ceil() as u64;
            let memory = TASK_BASE + CUBES_BYTES_PER_SAMPLE * most + READS * READ_BYTES_PER_PIXEL * largest;
            fits &= budget.holds(memory, 0);
            blocks.push(Planned {
                node,
                items,
                memory,
                gpu_memory: 0,
                gpu_host: 0,
                samples: samples.ceil() as u64,
                leaves: 0,
            });
        }
        if fits {
            return Ok(blocks);
        }
        nodes = blocks.iter().flat_map(|b| children(b.node)).collect();
    }
    Err(format!(
        "the cubes of the surface do not fit {:.1} GiB in blocks of 1/{} of the work volume's side",
        budget.memory as f64 / f64::from(1u32 << 30),
        1u64 << finest
    ))
}

/// What the sub-cells of the cubes blocks hold in box `b` (finest units of `unit` levels; `per_cell`
/// gives a block's counts per sub-cell: its kept cubes, its leaves), a sub-cell that `b` cuts by
/// the share of its volume inside.
fn in_box<'c>(
    cubes: &'c [BlockCubes],
    unit: u32,
    b: &UnitBox,
    per_cell: impl Fn(&'c BlockCubes) -> &'c [u64],
) -> f64 {
    let mut n = 0.0;
    for c in cubes {
        if !block::meets(&block::node_box(c.node, unit), b) {
            continue;
        }
        for (k, count) in block::sub_cells(c.node).zip(per_cell(c)) {
            if *count == 0 {
                continue;
            }
            let s = block::node_box(k, unit);
            let o = overlap(&s, b);
            if o > 0.0 {
                n += *count as f64 * o / volume_of(&s);
            }
        }
    }
    n
}

/// The solve blocks: from the cubes blocks down, each node split into its children until its
/// solve fits `budget` (or it is as fine as a block may be); nodes with no kept cube in their
/// padded box are left out (no surface comes near them), and nodes outside the lattice (their trees
/// have no leaf of their own).
pub(super) fn solve_layout(
    plan: &SurfacePlan,
    cubes: &[BlockCubes],
    depth: u32,
    budget: Budget,
) -> Result<Vec<Planned>, String> {
    let op = octree_params();
    let unit = frame_depth(&op);
    let lattice = depth_lattice(plan, depth)?;
    let pad = block::padding(depth, &op);
    let finest = depth.saturating_sub((MIN_BLOCK_PADDINGS * pad).max(1).ilog2() + 1);
    let shift = unit - depth;
    let to_unit = |b: UnitBox| (b.0.map(|v| v << shift), b.1.map(|v| v << shift));
    let estimate = |node: u64| -> Option<Planned> {
        let own = block::node_box(node, depth);
        if (0..3).any(|a| own.0[a] >= lattice.cubes[a]) {
            return None;
        }
        let padded = block::widened(own, pad);
        let region = to_unit(padded);
        if in_box(cubes, unit, &region, |c| &c.cells) <= 0.0 {
            return None;
        }
        // The leaves of its tree: those of the cubes blocks' own trees in its padded box.
        let leaves = in_box(cubes, unit, &region, |c| c.leaves_at(depth)).ceil() as u64;
        let (mut pixels, mut largest, mut items) = (0u64, 0u64, Vec::new());
        for (i, r) in plan.reach.iter().enumerate() {
            if let Some(w) = window_of(&r.view, &lattice, padded) {
                let n = u64::from(w[2]) * u64::from(w[3]);
                pixels += n;
                largest = largest.max(n);
                items.push(i as u32);
            }
        }
        let read: u64 = cubes
            .iter()
            .filter(|c| {
                block::meets(&block::node_box(c.node, unit), &to_unit(block::tree_box(node, depth, &op)))
            })
            .map(|c| 8 * c.levels.iter().sum::<u64>())
            .sum();
        // The tree, made first, the maps held and those being read, and the cubes it read; on
        // the GPU variant the device beside them and the tree packed for it.
        let maps = TASK_BASE + HELD_BYTES_PER_PIXEL * pixels + SOLVE_READ_BYTES_PER_PIXEL * largest + read;
        let memory = maps + SOLVE_BYTES_PER_LEAF * leaves;
        let gpu_host = maps + SOLVE_GPU_BASE + SOLVE_GPU_BYTES_PER_LEAF * leaves;
        let gpu_memory = gpu_octree::gpu_memory(2 * leaves, largest);
        Some(Planned { node, items, memory, gpu_memory, gpu_host, samples: 0, leaves })
    };
    // On a node with a GPU a block runs on either variant: it fits by the larger model.
    let gpu = budget.gpu_memory != u64::MAX;
    let mut todo: Vec<u64> = cubes.iter().map(|c| c.node).collect();
    let mut out = Vec::new();
    while let Some(node) = todo.pop() {
        let Some(p) = estimate(node) else { continue };
        let host = if gpu { p.memory.max(p.gpu_host) } else { p.memory };
        if budget.holds(host, p.gpu_memory) || level_of(node) >= finest {
            out.push(p);
        } else {
            todo.extend(children(node));
        }
    }
    out.sort_by_key(|p| p.node);
    Ok(out)
}

/// Round 2 of method D past the budget: the cubes tasks, each with its share of the slots of
/// `node` (the node's full budget): of its memory ([`slots`]), or of the round's work where that is
/// more, so that blocks of one round that run side by side end together (pxc-q3eb: the largest of
/// gopro-415's four holds half the round's work in a sixth of the node's memory).
pub(super) fn plan_cubes(
    plan: &SurfacePlan,
    plan_out: ContentHash,
    budget: Budget,
    node: &Resources,
) -> Result<Vec<PlannedTask>, String> {
    let blocks = cubes_layout(plan, budget)?;
    let n = blocks.len();
    let work = |b: &Planned| b.samples + CUBES_SAMPLES_PER_MAP * b.items.len() as u64;
    let all = blocks.iter().map(work).sum::<u64>().max(1);
    // Rounded up: a grant gives what is free, and at most this.
    let share = |b: &Planned| (u64::from(node.cpu) * work(b)).div_ceil(all) as u32;
    Ok(blocks
        .into_iter()
        .map(|b| PlannedTask {
            name: format!("cubes-{}", node_name(b.node)),
            kind: &CUBES,
            items: vec![],
            item_specs: vec![],
            inputs: vec![plan_out],
            after: vec![],
            after_items: vec![],
            params: [
                ("node".to_string(), b.node.to_string()),
                ("items".to_string(), items_text(&b.items)),
                (PARAM_MEMORY.to_string(), b.memory.to_string()),
                (PARAM_ESTIMATE.to_string(), b.samples.to_string()),
                (PARAM_SLOTS.to_string(), slots(node, n, b.memory, None).max(share(&b)).to_string()),
            ]
            .into(),
        })
        .collect())
}

/// Round 3 of method D past the budget: from the cubes, the tree's depth and the solve blocks,
/// and their meshes (the join follows in a round of its own, [`plan_join`]).
pub(super) fn plan_solves(
    inputs: &StageInputs<'_>,
    plan: &SurfacePlan,
    plan_out: ContentHash,
    budget: Budget,
) -> Result<Vec<PlannedTask>, StageError> {
    let op = octree_params();
    let unit = frame_depth(&op);
    let (cubes, names) = cubes_of(inputs)?;
    let g = block::global(&cubes, &op);
    let depth = g.depth;
    let blocks = solve_layout(plan, &cubes, depth, budget).map_err(StageError::Invalid)?;
    let coarse = g.coarse.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    let shift = unit - depth;
    // The share of the node's slots of each block's tasks ([`slots`]): a solve's GPU variant
    // by its own host model (not its kernel's typical host memory), its GPU memory and its
    // places.
    let node = &inputs.budget;
    let n = blocks.len();
    let places = SOLVE.gpu_places();
    let mut tasks = Vec::new();
    for b in &blocks {
        let tb = block::tree_box(b.node, depth, &op);
        let tb = (tb.0.map(|v| v << shift), tb.1.map(|v| v << shift));
        let after: Vec<String> = cubes
            .iter()
            .filter(|c| block::meets(&block::node_box(c.node, unit), &tb))
            .filter_map(|c| names.get(&c.node).cloned())
            .collect();
        tasks.push(PlannedTask {
            name: format!("solve-{}", node_name(b.node)),
            kind: &SOLVE,
            items: vec![],
            item_specs: vec![],
            inputs: vec![plan_out],
            after,
            after_items: vec![],
            params: [
                ("node".to_string(), b.node.to_string()),
                ("depth".to_string(), depth.to_string()),
                ("coarse".to_string(), coarse.clone()),
                ("items".to_string(), items_text(&b.items)),
                (PARAM_MEMORY.to_string(), b.memory.to_string()),
                (PARAM_ESTIMATE.to_string(), b.leaves.to_string()),
                (PARAM_GPU_MEMORY.to_string(), b.gpu_memory.to_string()),
                (PARAM_GPU_HOST.to_string(), b.gpu_host.to_string()),
                (PARAM_SLOTS.to_string(), slots(node, n, b.memory, None).to_string()),
                (
                    PARAM_GPU_SLOTS.to_string(),
                    slots(node, n, b.gpu_host, Some((b.gpu_memory, places))).to_string(),
                ),
            ]
            .into(),
        });
    }
    for b in &blocks {
        let own = block::node_box(b.node, depth);
        let closed = (own.0.map(|v| v.saturating_sub(1)), own.1.map(|v| v + 1));
        let touching: Vec<&Planned> = blocks
            .iter()
            .filter(|o| o.node != b.node && block::meets(&block::node_box(o.node, depth), &closed))
            .collect();
        let memory = MESH_BASE + MESH_BYTES_PER_LEAF * b.leaves;
        let mut after = vec![format!("solve-{}", node_name(b.node))];
        after.extend(touching.iter().map(|o| format!("solve-{}", node_name(o.node))));
        tasks.push(PlannedTask {
            name: format!("mesh-{}", node_name(b.node)),
            kind: &MESH,
            items: vec![],
            item_specs: vec![],
            inputs: vec![plan_out],
            after,
            after_items: vec![],
            params: [
                ("node".to_string(), b.node.to_string()),
                ("depth".to_string(), depth.to_string()),
                (PARAM_MEMORY.to_string(), memory.to_string()),
                (PARAM_SLOTS.to_string(), slots(node, n, memory, None).to_string()),
            ]
            .into(),
        });
    }
    Ok(tasks)
}

/// The cubes blocks of round 2 and their task names.
fn cubes_of(inputs: &StageInputs<'_>) -> Result<(Vec<BlockCubes>, BTreeMap<u64, String>), StageError> {
    let mut cubes = Vec::new();
    let mut names = BTreeMap::new();
    for t in inputs.tasks.iter().filter(|t| t.name.starts_with("cubes-")) {
        let out =
            t.output.ok_or_else(|| StageError::Invalid(format!("the {} task has no output", t.name)))?;
        let c = read_cubes(inputs.store, &out, false).map_err(|e| StageError::Invalid(format!("{e:?}")))?;
        names.insert(c.node, t.name.clone());
        cubes.push(c);
    }
    Ok((cubes, names))
}

/// The depth of the tree of method D in blocks, from the cubes of round 2.
pub(super) fn tree_depth(inputs: &StageInputs<'_>) -> Result<u32, StageError> {
    Ok(block::global(&cubes_of(inputs)?.0, &octree_params()).depth)
}

/// A meshed part of round 3: its task's name and its output's unpacked bytes.
pub(super) struct Meshed {
    pub task: String,
    pub bytes: u64,
}

/// The meshed parts, in the order of the stage's tasks.
pub(super) fn meshed(inputs: &StageInputs<'_>) -> Result<Vec<Meshed>, StageError> {
    inputs
        .tasks
        .iter()
        .filter(|t| t.name.starts_with("mesh-"))
        .map(|t| {
            let output =
                t.output.ok_or_else(|| StageError::Invalid(format!("the {} task has no output", t.name)))?;
            Ok(Meshed { task: t.name.clone(), bytes: super::unpacked(inputs.store, &output)? })
        })
        .collect()
}

/// The memory of one `c08.dual` over parts of `bytes` unpacked.
pub(super) fn join_memory(bytes: u64) -> u64 {
    BASE + JOIN_BYTES_PER_FOUR_PART_BYTES * bytes / 4 + bytes.min(JOIN_SMALL_BYTES)
}

/// Round 4 of method D past the budget, when one task holds it: the join of the meshed parts, its
/// memory from their size.
pub(super) fn plan_join(meshed: &[Meshed], depth: u32, plan_out: ContentHash, budget: Budget) -> PlannedTask {
    let bytes = meshed.iter().map(|m| m.bytes).sum();
    PlannedTask {
        name: "dual".into(),
        kind: &DUAL,
        items: vec![],
        item_specs: vec![],
        inputs: vec![plan_out],
        after: meshed.iter().map(|m| m.task.clone()).collect(),
        after_items: vec![],
        params: [
            ("depth".to_string(), depth.to_string()),
            (PARAM_MEMORY.to_string(), join_memory(bytes).to_string()),
            (super::pieces::PARAM_SELECT_BUDGET.to_string(), budget.memory.to_string()),
        ]
        .into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// A solve block offers its CPU variant for a busy GPU only where the maps are its work
    /// (pxc-j4u1): with one ratio for the kind, the block of 10 M leaves of gopro-415 would run
    /// 186 s on the CPU, not 29 s on the GPU, or the block of 396 maps would wait for the device
    /// that it hardly needs. The blocks as measured.
    #[test]
    fn a_solve_block_stands_in_on_the_cpu_only_where_its_maps_are_the_work() {
        let block = |maps_gib: f64, leaves: u64, slots: u32| -> BTreeMap<String, String> {
            let memory = (maps_gib * GIB as f64) as u64 + SOLVE_BYTES_PER_LEAF * leaves;
            [(PARAM_MEMORY, memory), (PARAM_ESTIMATE, leaves), (PARAM_SLOTS, u64::from(slots))]
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .into()
        };
        let ratio = |p: &BTreeMap<String, String>| SOLVE.cpu_per_gpu(&[], p);
        let maps = block(12.2, 208_193, 24);
        assert!((0.6..1.3).contains(&ratio(&maps).unwrap()), "{:?}", ratio(&maps));
        let leafy = [(8.3, 9_990_000, 23), (5.3, 5_490_000, 14), (1.9, 2_590_000, 5), (0.8, 410_000, 1)];
        for (gib, leaves, slots) in leafy {
            let r = ratio(&block(gib, leaves, slots)).unwrap();
            assert!(r > 2.2, "{leaves} leaves: {r}, past what the speed rule takes");
        }
        // With no estimate (not from the plan) it is measured per task, with no ratio.
        assert_eq!((SOLVE.work(&[], &BTreeMap::new(), true), ratio(&BTreeMap::new())), (None, None));
    }

    /// The slots of a round's tasks follow their share of the node (pxc-4v44): tasks that the
    /// memory holds side by side never ask more slots together than the node has (with every
    /// slot each they ran one at a time), a task alone in its round has the whole node, and a GPU
    /// variant takes at least the share of its GPU memory and of its places.
    #[test]
    fn tasks_that_the_memory_holds_side_by_side_fit_the_slots_together() {
        let node = Resources::cpu(32, 12 * GIB, 0);
        for sizes in [vec![6, 6], vec![10, 1, 1], vec![2, 2, 2, 2, 2, 2], vec![5, 4, 3], vec![11, 1]] {
            let slots: Vec<u32> = sizes.iter().map(|g| slots(&node, 579, g * GIB, None)).collect();
            assert!(slots.iter().sum::<u32>() <= 32, "{sizes:?} GiB: {slots:?}");
            assert!(slots.iter().all(|s| *s >= 1));
        }
        assert_eq!(slots(&node, 579, 6 * GIB, None), 16);
        assert_eq!(slots(&node, 1, GIB, None), 32, "alone in its round");
        assert_eq!(slots(&node, 4, GIB, None), 8, "a quarter of a round of four");
        // A GPU variant: a quarter of the GPU's places, or three quarters of its memory.
        let gpu = node.with_gpu(Resources::GPU_PLACES, 16 * GIB);
        assert_eq!(slots(&gpu, 579, GIB, Some((GIB, Resources::GPU_TASK_PLACES))), 8);
        assert_eq!(slots(&gpu, 579, GIB, Some((12 * GIB, Resources::GPU_TASK_PLACES))), 24);
        // The GPU terms count only on a node that offers a GPU.
        assert_eq!(slots(&node, 579, GIB, Some((12 * GIB, Resources::GPU_TASK_PLACES))), 2);
    }
}
