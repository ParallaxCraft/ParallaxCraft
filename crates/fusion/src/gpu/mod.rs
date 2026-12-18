//! The point fusion of C6 on the GPU, the kernel `fusion.points` (plans/speed.md §S4 "C6 dense
//! cloud"; the kernel form of §S3). One method: the CPU kernel [`crate::KERNEL`]
//! ([`crate::cloud`]) is the reference, and a cloud from the GPU has the same product, the same
//! node order and the same counts, with values within the band of [`check`].
//!
//! **The global order stays on the CPU:** the samples of each map in image and pixel order with
//! their hole weights (step 1, the CPU kernel's own code), the stable sort by cube, the cube table
//! and the node list. They fix everything after them, and no kernel makes an order of its own.
//! Four kernels follow:
//!
//! - **`fusion.group`** (`group.wgsl`, entries `group_count` and `group_write`): one invocation for
//!   a node, the grouping of the CPU kernel on arrays of a fixed size: the samples of its 8 cubes
//!   in the stable order by image (a merge of the cubes' runs) and by falling weight (an insertion
//!   in the invocation), the seed test for each image, the seed test across images, the two
//!   rejection tests, the work volume, the image list under the cap. It runs twice: the first run
//!   counts each node's groups and their images, a prefix sum on the CPU in node order gives each
//!   node its place, the second run writes. A node past a bound of `group.wgsl` (64 samples of one
//!   image, 32 image parts, 8 groups) is left out by the device and made by the CPU kernel
//!   (`cloud::group_node`) at its place; [`Report::cpu_nodes`] counts them.
//! - **`fusion.support`** (`points.wgsl` on `maps.wgsl`, entry `support`): for each group and each
//!   of its images whose map is in the batch on the device, the evidence test of the C5 filter
//!   ([`MapSet`]) at the group's point and normal with the cloud's radius. The count is an
//!   integer sum over the batches.
//! - **`fusion.thin`** (entry `thin_round`): the thinning rounds over the groups of the 27 nodes
//!   around, through the node table; each reads only the round before it.
//! - **`fusion.colour`** (entry `colour`): for each kept group the images of the batch of photos
//!   that support it, in image order (the batches run in image order too): the facing weight, the
//!   lens projection of `FrameCamera`, the bilinear read in linear light; the sums are `f32`, the
//!   sRGB code is made on the CPU.
//!
//! **Slabs and batches are scheduling only** (any [`Sizes`] give the same cloud; the check holds
//! two). A slab is a range of node layers (equal last lattice coordinate): the group step reads
//! the samples of the slab's cubes; the colour reads only the slab's own groups (each group
//! once); the support needs no slab: for each batch of maps the groups that name one of its
//! images go up with only those entries; the thinning, which runs once the support of every
//! group is final, also
//! those of one node layer below and as many above as it has rounds. A layer whose slab would
//! pass [`Sizes::slab_bytes`] after the group step (a flat ground across the tile) is cut into
//! bands of node rows, for the thinning each with the rows as many rounds around it ([`Slab`]).
//! With several slabs, the groups wait on the host between the slabs (76 bytes and 4 for each of
//! their images), so each step reads every photo and map once. The colour step has slabs of its
//! own, over the kept groups and the images that support
//! them, and loads only the photos they name, of each only the window its groups project into
//! (`FusionSource::colour_in`; a layer holds the window, the read clamps to the photo and then to
//! the window, so the values read are those of the whole photo). The host takes back only what a
//! step wrote to a slab's core. A slab keeps every one of its buffers within
//! [`Sizes::slab_bytes`]; a slab of the group step of one layer, and a band of one row, within
//! the device's storage binding. The maps and the photos go to the device in batches of whole
//! image ranges within [`Sizes::batch_bytes`] (an image alone past it is a batch of its own).
//!
//! **Numbers** (S3 rules 1 to 4): `f32` geometry relative to the node in the group step (the
//! difference of a stored `f32` lattice coordinate and its node is exact) and relative to the
//! middle node of the lattice after it (the frames formed in `f64` on the CPU): one origin for
//! every slab, so the slab plan does not move a rounding; sums inside a node in `f32`; no order
//! made by an atomic (the counts are integer sums); bilinear reads as four texel loads and the CPU
//! formula. The output points are formed on the CPU in `f64` from the node and the device's
//! offset.
//!
//! **Out of reach of the device:** an image with more than one view (virtual views), a node layer
//! whose samples or groups do not fit one storage binding in the group step, a node row whose
//! slab does not after it. All are [`GpuError::TooLarge`], and the
//! task runs the CPU variant: the GPU never changes the method.

pub mod check;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::LazyLock;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::dense_cloud::FusionCounts;
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_camera::CameraModel;
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelRegistry, KernelVariant, NumericClass,
    RegistryError, ResourceRequest,
};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::gpu::{MAPS_WGSL, MapSet, PackedMaps};
use parallaxcraft_pointcloud::block::Point;
use parallaxcraft_types::Pose;
use rayon::prelude::*;

use crate::FusionError;
use crate::cloud::{self, FuseError, Fused, FusionSource, NodeGroups, Sample, StepTimes};
use crate::colour::{ColourFrame, ColourImage, Window, WindowBounds, linear_to_srgb8};
use crate::lattice::{Lattice, Tile};
use crate::params::FusionParams;

/// The kernel id of the registry.
pub const KERNEL: &str = "fusion.points";
/// The version of the kernel entry.
pub const KERNEL_VERSION: u32 = 1;
/// The GPU memory the GPU variant asks for (a batch, a slab and the tables).
pub const GPU_MEMORY: u64 = 2 << 30;
/// The CPU slots of the GPU variant: every slot of the node, as the CPU variant asks
/// (`Resources::TASK_PARALLEL`; a grant is at most the node's budget, and the free slots down to
/// a quarter of it when fewer are free). Step 1 and the reading of
/// the maps and photos use them, and decoding the photos is most of the stage's time on this path
/// (measured on `phone-28` at 1/8 on 4 slots: 4.8 s of the fuse's 5.6 s).
pub const CPU_SLOTS: u32 = u32::MAX;
/// Nodes or groups in one pass.
pub const PASS_ITEMS: u64 = 1 << 16;
/// The invocations of a workgroup (every entry).
const WORKGROUP: u32 = 64;
/// A node past a bound of the device (group.wgsl).
const OVERFLOW: u32 = u32::MAX;
/// An image in an entry or a sample word; the flags are above it.
const IMAGE_BITS: u32 = 0x0fff_ffff;
/// An entry's flag: its image supports the group.
const SUPPORTED: u32 = 0x8000_0000;

const COMMON_WGSL: &str = include_str!("common.wgsl");
const GROUP_WGSL: &str = include_str!("group.wgsl");
/// The modules (maps.wgsl first: the group step takes only `decode_normal` from it, and its
/// bind group is not part of that layout).
static COUNT_MODULE: LazyLock<String> =
    LazyLock::new(|| [MAPS_WGSL, COMMON_WGSL, GROUP_WGSL, include_str!("count.wgsl")].concat());
static WRITE_MODULE: LazyLock<String> =
    LazyLock::new(|| [MAPS_WGSL, COMMON_WGSL, GROUP_WGSL, include_str!("write.wgsl")].concat());
static POINTS_MODULE: LazyLock<String> =
    LazyLock::new(|| [MAPS_WGSL, COMMON_WGSL, include_str!("points.wgsl")].concat());

/// Registers the kernel: the GPU variant first, then the CPU variant.
pub fn register(registry: &mut KernelRegistry) -> Result<(), RegistryError> {
    registry.register(KernelEntry {
        id: KernelId::new(KERNEL)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: ResourceRequest {
                    cpu_slots: CPU_SLOTS,
                    ..ResourceRequest::gpu(GPU_MEMORY, 2 << 30)
                },
            },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(2 << 30) },
        ],
    })
}

/// How the work is cut: scheduling only, any sizes give the same cloud.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    /// Nodes or groups in one pass.
    pub pass_items: u64,
    /// The most bytes of one buffer of a slab (at most the device's storage binding).
    pub slab_bytes: u64,
    /// The most bytes of the slabs on the device at once (one slab at least): a slab that stays
    /// there is not sent up again for the next batch.
    pub resident_bytes: u64,
    /// The most bytes of the maps of one batch on the device.
    pub batch_bytes: u64,
    /// The most bytes of the photos of one batch on the device (their host share is smaller than
    /// the maps': a photo holds 12 bytes a texel of 16 on the host, a map 90 of 9).
    pub photo_bytes: u64,
}

impl Default for Sizes {
    fn default() -> Self {
        Self {
            pass_items: PASS_ITEMS,
            slab_bytes: 96 << 20,
            resident_bytes: 1 << 30,
            batch_bytes: 768 << 20,
            photo_bytes: 768 << 20,
        }
    }
}

/// What the GPU path did, besides the cloud.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The time of each step from the host (step 1 on the CPU, with the cube table and the
    /// node list).
    pub steps: StepTimes,
    /// The slabs of the group step and of the steps after it.
    pub slabs: [u32; 2],
    /// The batches of maps and of photos.
    pub batches: [u32; 2],
    /// Nodes past a bound of the device, made by the CPU kernel.
    pub cpu_nodes: u64,
    /// The pass loops of every kernel.
    pub stats: PassStats,
    /// The most bytes of buffers and textures on the device at once.
    pub gpu_bytes: u64,
}

impl Report {
    fn device_bytes(&mut self, bytes: u64) {
        self.gpu_bytes = self.gpu_bytes.max(bytes);
    }
}

/// Why the GPU path gave no cloud: the device (where the error says so, the task runs the CPU
/// variant), or the fusion itself (as the CPU kernel would end).
#[derive(Debug)]
pub enum GpuFuseError<E> {
    Gpu(GpuError),
    Fuse(FuseError<E>),
}

impl<E> From<GpuError> for GpuFuseError<E> {
    fn from(e: GpuError) -> Self {
        Self::Gpu(e)
    }
}

impl<E> From<FuseError<E>> for GpuFuseError<E> {
    fn from(e: FuseError<E>) -> Self {
        Self::Fuse(e)
    }
}

/// The groups in node order as the device stores them, waiting on the host between the steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Groups {
    /// The offset from the node (lattice units), the weight.
    pub pos: Vec<[f32; 4]>,
    /// The unit normal in the lattice axes.
    pub normal: Vec<[f32; 4]>,
    /// The node (index in the node list), the first entry, the images, the support count.
    pub info: Vec<[u32; 4]>,
    /// Per image of a group: image | [`SUPPORTED`].
    pub entries: Vec<u32>,
    /// Per node: its first group and its first entry; one more of each at the end.
    pub node_group: Vec<u32>,
    pub node_entry: Vec<u32>,
    /// The thinning marks of each group: the two words of the states of its rounds (points.wgsl,
    /// `thin_state`) while the thinning runs; after it, the states and whether it is kept.
    pub marks: Vec<[u32; 2]>,
    /// The colour sums of each group: facing-weighted linear RGB, the weight.
    pub sums: Vec<[f32; 4]>,
}

impl Groups {
    /// The groups that the thinning kept, in the same order, each with only the images that
    /// support it (all the colour step reads), and their places in these groups.
    fn kept(&self) -> (Vec<u32>, Groups) {
        let places: Vec<u32> = (0..self.pos.len() as u32)
            .into_par_iter()
            .with_min_len(CHUNK)
            .filter(|j| self.marks[*j as usize][1] != 0)
            .collect();
        let supported = |j: &u32| {
            let i = self.info[*j as usize];
            self.entries[i[1] as usize..(i[1] + i[2]) as usize].iter().copied().filter(|e| e & SUPPORTED != 0)
        };
        let rows = || places.par_iter().with_min_len(CHUNK);
        let mut info: Vec<[u32; 4]> = rows()
            .map(|j| {
                let i = self.info[*j as usize];
                [i[0], 0, supported(j).count() as u32, i[3]]
            })
            .collect();
        let mut first = 0;
        for i in &mut info {
            i[1] = first;
            first += i[2];
        }
        let entries: Vec<u32> = rows().flat_map_iter(supported).collect();
        // The first kept group at or after a group: places are ascending.
        let node_group: Vec<u32> =
            self.node_group.par_iter().map(|g| places.partition_point(|j| j < g) as u32).collect();
        let node_entry: Vec<u32> =
            node_group.par_iter().map(|g| info.get(*g as usize).map_or(first, |i| i[1])).collect();
        let kept = Groups {
            pos: rows().map(|j| self.pos[*j as usize]).collect(),
            normal: rows().map(|j| self.normal[*j as usize]).collect(),
            marks: vec![[1; 2]; places.len()],
            sums: vec![[0.0; 4]; places.len()],
            info,
            entries,
            node_group,
            node_entry,
        };
        (places, kept)
    }

    /// Sets the colour sums of the groups at `places` (ascending).
    fn set_sums(&mut self, places: &[u32], sums: &[[f32; 4]]) {
        self.sums.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
            let start = c * CHUNK;
            let a = places.partition_point(|j| (*j as usize) < start);
            let b = places.partition_point(|j| (*j as usize) < start + out.len());
            for (j, s) in places[a..b].iter().zip(&sums[a..b]) {
                out[*j as usize - start] = *s;
            }
        });
    }
}

/// What the GPU path made: the groups and the node list (the check compares them with the CPU
/// kernel's), the counts and the report.
#[derive(Debug)]
pub(crate) struct Made {
    pub node_keys: Vec<u64>,
    pub node_coords: Vec<[u32; 3]>,
    pub groups: Groups,
    pub counts: FusionCounts,
    pub report: Report,
}

/// Fuses the filtered depth of `source` into the points of `tile` on `lattice` on the GPU: the
/// points of [`crate::cloud::fuse_tile`] within the band of [`check`], in the same order, with
/// the same counts.
#[allow(clippy::too_many_arguments)]
pub fn fuse<S: FusionSource + Sync>(
    runner: &Runner,
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
    sizes: &Sizes,
    cancel: &AtomicBool,
) -> Result<(Fused, Report), GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    fuse_leased(runner, || Ok(()), &no_turn, source, lattice, tile, params, dp, sizes, cancel)
}

/// The device, held for one device part of the fuse until it is dropped ([`fuse_leased`]).
pub type Turn = Box<dyn Send>;

/// The device's turn of a runner that has it to itself.
fn no_turn() -> Result<Turn, GpuError> {
    Ok(Box::new(()))
}

/// [`fuse`] on `runner`, whose device memory `memory` gives and whose device `turn` gives for
/// each device part (plans/speed.md §S3 "Who holds the GPU when"). Step 1 (the samples, on the
/// CPU) runs before the memory is taken, steps 6 and 7 (on the CPU) after it is dropped. Between
/// them the device buffers live under the memory, and the device is held only for the passes and
/// the downloads that wait for them: a group slab's count and its write, a support part, a
/// thinning slab, a colour batch, the slabs brought back at a step's end. The map loads, decodes,
/// packing, group sorts and uploads into staging between them run without it, so other tasks'
/// passes run beside them (pxc-fssj: one hold of the whole of steps 2 to 5 was 88 to 121 s on
/// `gopro-415`, nearly all CPU work).
#[allow(clippy::too_many_arguments)]
pub fn fuse_leased<S: FusionSource + Sync, M>(
    runner: &Runner,
    memory: impl FnOnce() -> Result<M, GpuFuseError<S::Error>>,
    turn: &(dyn Fn() -> Result<Turn, GpuError> + Sync),
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
    sizes: &Sizes,
    cancel: &AtomicBool,
) -> Result<(Fused, Report), GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    let gathered = gather_step(source, lattice, tile, params, dp)?;
    let made = {
        let _memory = memory()?;
        make_from(runner, turn, gathered, source, lattice, tile, params, dp, sizes, cancel)?
    };
    let mut counts = made.counts;
    let g = &made.groups;
    let point = |j: usize| {
        let [nx, ny, nz] = made.node_coords[g.info[j][0] as usize];
        let off = g.pos[j];
        let p = Vector3::new(
            f64::from(nx) + f64::from(off[0]),
            f64::from(ny) + f64::from(off[1]),
            f64::from(nz) + f64::from(off[2]),
        );
        let x = lattice.to_internal(&p);
        let m = g.normal[j];
        let n = lattice.dir_to_internal(&Vector3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2])));
        let n = n.normalize().cast::<f32>();
        let colour = params.colours.then(|| {
            let s = g.sums[j].map(f64::from);
            if s[3] > 0.0 {
                [linear_to_srgb8(s[0] / s[3]), linear_to_srgb8(s[1] / s[3]), linear_to_srgb8(s[2] / s[3])]
            } else {
                [128, 128, 128]
            }
        });
        Point {
            position: [x.x, x.y, x.z],
            normal: [n.x, n.y, n.z],
            colour,
            support: g.info[j][3].min(255) as u8,
        }
    };
    // In parallel, joined in group order.
    let kept = || (0..g.pos.len()).into_par_iter().with_min_len(CHUNK).filter(|j| g.marks[*j][1] != 0);
    let mut points: Vec<Point> = kept().map(point).collect();
    if params.colours {
        counts.uncoloured +=
            kept().filter(|j| g.sums[*j][3].partial_cmp(&0.0) != Some(Ordering::Greater)).count() as u64;
    }
    // Steps 6 and 7 on the CPU, as in the CPU kernel, without the groups in memory.
    let Made { groups, node_keys, node_coords, mut report, .. } = made;
    drop((groups, node_keys, node_coords));
    let t = std::time::Instant::now();
    let _step = tracing::info_span!("step.refine").entered();
    counts.seen_through = crate::cloud::refine(source, lattice, params, dp, &mut points)?;
    report.steps.refine = t.elapsed();
    Ok((Fused { points, counts }, report))
}

/// The GPU path up to the kept groups (those of the tile's own nodes) with their colour sums.
#[allow(clippy::too_many_arguments)]
pub(crate) fn make<S: FusionSource + Sync>(
    runner: &Runner,
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
    sizes: &Sizes,
    cancel: &AtomicBool,
) -> Result<Made, GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    let gathered = gather_step(source, lattice, tile, params, dp)?;
    make_from(runner, &no_turn, gathered, source, lattice, tile, params, dp, sizes, cancel)
}

/// Step 1, on the CPU before the device: the samples sorted by cube, the cube table and the node
/// list, with the counts and the time.
pub(crate) struct Gathered {
    samples: Vec<Sample>,
    cubes: Vec<(u64, usize, usize)>,
    node_keys: Vec<u64>,
    counts: FusionCounts,
    time: std::time::Duration,
}

fn gather_step<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
) -> Result<Gathered, GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    params.check().map_err(|e| FuseError::<S::Error>::Fusion(FusionError::Input(e)))?;
    // Node coordinates go into 21 bits of a device key.
    if lattice.cubes.iter().any(|c| *c >= (1 << 21) - 1) {
        return Err(GpuError::TooLarge(format!("{KERNEL}: a lattice of {:?} cubes", lattice.cubes)).into());
    }
    if source.images() > IMAGE_BITS as usize {
        return Err(GpuError::TooLarge(format!("{KERNEL}: {} images", source.images())).into());
    }
    let t = Instant::now();
    let _step = tracing::info_span!("step.gather").entered();
    let mut counts = FusionCounts::default();
    let samples = cloud::gather(source, lattice, tile, params, dp, &mut counts)?;
    let (cubes, node_keys) = cloud::cubes_and_nodes(&samples, lattice, tile);
    Ok(Gathered { samples, cubes, node_keys, counts, time: t.elapsed() })
}

/// The device steps of [`make`] from the samples of step 1.
#[allow(clippy::too_many_arguments)]
fn make_from<S: FusionSource + Sync>(
    runner: &Runner,
    turn: &(dyn Fn() -> Result<Turn, GpuError> + Sync),
    gathered: Gathered,
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
    sizes: &Sizes,
    cancel: &AtomicBool,
) -> Result<Made, GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    let Gathered { samples, cubes, node_keys, mut counts, time } = gathered;
    let mut report = Report::default();
    report.steps.gather = time;
    let limits = runner.limits();
    let slab_limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let ctx = Ctx {
        runner,
        turn,
        lattice,
        tile,
        params,
        uniform: Uniform::new(lattice, params),
        sizes: Sizes {
            pass_items: sizes.pass_items.clamp(1, u64::from(u16::MAX) * u64::from(WORKGROUP)),
            slab_bytes: sizes.slab_bytes.min(slab_limit),
            resident_bytes: sizes.resident_bytes,
            batch_bytes: sizes.batch_bytes,
            photo_bytes: sizes.photo_bytes,
        },
        slab_limit,
        origin: lattice.cubes.map(|c| (c / 2) as u32),
        cancel,
    };

    let nodes = Nodes::new(lattice, node_keys);

    let t = Instant::now();
    let step = tracing::info_span!("step.group").entered();
    let mut groups = group_step(&ctx, &samples, &cubes, &nodes, &mut counts, &mut report)?;
    drop(samples);
    report.steps.group = t.elapsed();
    drop(step);

    // Step 3: the support of each group reads only its own images, so each batch of maps sends
    // up only the groups that name one of them, with those entries.
    let t = Instant::now();
    let step = tracing::info_span!("step.support").entered();
    report.batches[0] = support_step(&ctx, source, dp, &nodes, &mut groups, &mut report)?;
    report.steps.support = t.elapsed();
    drop(step);

    // Step 4: the thinning on the final support, slab after slab, each once on the device; its
    // core goes back to the host for the slabs after it.
    let t = Instant::now();
    let step = tracing::info_span!("step.thin").entered();
    let slabs = group_slabs(&ctx, &nodes, &groups, true)?;
    report.slabs[1] = slabs.len() as u32;
    let mut resident = Resident::new(&ctx, &nodes, &slabs);
    for s in 0..slabs.len() {
        thin_slab(&ctx, s, &mut groups, &mut resident, &mut report)?;
        resident.leave(&mut groups)?;
    }
    report.steps.thin = t.elapsed();
    drop(step);
    // Only the groups of the tile's own nodes are counted and kept.
    let owned: Vec<bool> = groups
        .info
        .par_iter()
        .with_min_len(CHUNK)
        .map(|i| tile.owns(nodes.coords[i[0] as usize].map(u64::from)))
        .collect();
    counts.rejected_unsupported =
        groups.info.par_iter().zip(&owned).filter(|(i, o)| **o && i[3] == 0).count() as u64;
    // The kept mark of each group from the state of its last thinning round.
    let last = params.thin_rounds as usize;
    groups.marks.par_iter_mut().zip(&groups.info).for_each(|(m, i)| {
        let state = (m[last & 1] >> (2 * (last - 1))) & 3;
        *m = [m[last & 1], u32::from(i[3] > 0 && state != u32::from(crate::cloud::THIN_REMOVED))];
    });
    counts.thinned = (groups.info.par_iter(), &groups.marks, &owned)
        .into_par_iter()
        .filter(|(i, m, o)| **o && i[3] > 0 && m[1] == 0)
        .count() as u64;
    groups.marks.par_iter_mut().zip(&owned).filter(|(_, o)| !**o).for_each(|(m, _)| m[1] = 0);
    drop(owned);

    if params.colours {
        let t = Instant::now();
        let _step = tracing::info_span!("step.colour").entered();
        let (places, mut kept) = groups.kept();
        let slabs = group_slabs(&ctx, &nodes, &kept, false)?;
        let mut resident = Resident::new(&ctx, &nodes, &slabs);
        // The photos decode on threads of their own where the source may load more at once.
        let mut step = || colour_step(&ctx, source, &nodes.coords, &mut kept, &mut resident, &mut report);
        report.batches[1] = match cloud::colour_pool(source) {
            Some(pool) => pool.install(step)?,
            None => step()?,
        };
        resident.leave(&mut kept)?;
        groups.set_sums(&places, &kept.sums);
        report.steps.colour = t.elapsed();
    }
    Ok(Made { node_keys: nodes.keys, node_coords: nodes.coords, groups, counts, report })
}

/// What every step reads.
struct Ctx<'a> {
    runner: &'a Runner,
    /// The device for one device part ([`fuse_leased`]).
    turn: &'a (dyn Fn() -> Result<Turn, GpuError> + Sync),
    lattice: &'a Lattice,
    /// The tile: its own nodes are counted and kept.
    tile: &'a Tile,
    params: &'a FusionParams,
    uniform: Uniform,
    sizes: Sizes,
    /// The most bytes of one buffer of a slab of one node layer: the device's storage binding.
    /// [`Sizes::slab_bytes`] is the target of a slab of several.
    slab_limit: u64,
    /// The origin of the device geometry after the group step: the middle node of the lattice,
    /// the same for every slab, so that any slab plan gives the same bytes.
    origin: [u32; 3],
    cancel: &'a AtomicBool,
}

impl Ctx<'_> {
    /// The device, until the turn is dropped: for the passes of a device part and the downloads
    /// that wait for them, never for the host's work before or after.
    fn device(&self) -> Result<Turn, GpuError> {
        (self.turn)()
    }
}

/// The node list on the device's terms.
struct Nodes {
    /// The keys of the CPU kernel, ascending.
    keys: Vec<u64>,
    coords: Vec<[u32; 3]>,
    /// The first node of each node layer (equal last coordinate), and the end.
    layers: Vec<usize>,
    /// The first node of each node row (equal last two coordinates), and the end.
    rows: Vec<usize>,
    /// The first row of each layer, and the end.
    layer_rows: Vec<usize>,
}

impl Nodes {
    fn new(lattice: &Lattice, keys: Vec<u64>) -> Self {
        let coords: Vec<[u32; 3]> = keys.par_iter().map(|k| lattice.node_at(*k).map(|c| c as u32)).collect();
        Self::of_coords(keys, coords)
    }

    /// The nodes of `keys` at the lattice coordinates `coords`, in the keys' order (z, y, x).
    fn of_coords(keys: Vec<u64>, coords: Vec<[u32; 3]>) -> Self {
        let mut rows: Vec<usize> = (0..coords.len())
            .into_par_iter()
            .filter(|i| *i == 0 || coords[*i][1..] != coords[i - 1][1..])
            .collect();
        let mut layer_rows: Vec<usize> =
            (0..rows.len()).filter(|r| *r == 0 || coords[rows[*r]][2] != coords[rows[r - 1]][2]).collect();
        let mut layers: Vec<usize> = layer_rows.iter().map(|r| rows[*r]).collect();
        rows.push(coords.len());
        layer_rows.push(rows.len() - 1);
        layers.push(coords.len());
        Self { keys, coords, layers, rows, layer_rows }
    }

    /// The nodes of the layers `l`.
    fn of_layers(&self, l: Range<usize>) -> Range<usize> {
        self.layers[l.start]..self.layers[l.end]
    }

    fn layer_count(&self) -> usize {
        self.layers.len() - 1
    }

    /// The nodes of layer `l` in the rows of `y` (second coordinate) from `y.0` to `y.1`, both
    /// included.
    fn of_rows(&self, l: usize, y: (u32, u32)) -> Range<usize> {
        let rows = &self.rows[self.layer_rows[l]..self.layer_rows[l + 1]];
        let a = rows.partition_point(|r| self.coords[*r][1] < y.0);
        let b = rows.partition_point(|r| self.coords[*r][1] <= y.1);
        let at = |k: usize| if k < rows.len() { rows[k] } else { self.layers[l + 1] };
        at(a)..at(b)
    }
}

/// The key of lattice coordinates on the device: x + 2^21·y + 2^42·z as (low, high) words, in the
/// order of the CPU kernel's keys.
fn device_key(c: [u32; 3]) -> [u32; 2] {
    let k = u64::from(c[0]) | (u64::from(c[1]) << 21) | (u64::from(c[2]) << 42);
    [k as u32, (k >> 32) as u32]
}

/// Little-endian words of a uniform or storage struct, in WGSL layout order.
#[derive(Default)]
struct Words(Vec<u8>);

impl Words {
    fn f(&mut self, values: &[f64]) -> &mut Self {
        for v in values {
            self.0.extend((*v as f32).to_le_bytes());
        }
        self
    }

    fn u(&mut self, values: &[u32]) -> &mut Self {
        for v in values {
            self.0.extend(v.to_le_bytes());
        }
        self
    }
}

// The tables go up and come down as little-endian words, the words of every host this kernel runs
// on: they go up as the bytes of the host's own tables, and come down straight to their place, on
// the threads of the task in chunks of `CHUNK` rows.
const _: () = assert!(cfg!(target_endian = "little"), "the tables go to the device as they are");

/// The rows of one parallel chunk of a conversion.
const CHUNK: usize = 1 << 14;

/// The `Rgba32Uint` texels of a photo layer: the linear RGB words and a zero word.
fn rgba_texels(rgb: &[[f32; 3]]) -> Vec<u8> {
    const ROWS: usize = 4096;
    let mut out = vec![0u8; 16 * rgb.len()];
    out.par_chunks_mut(16 * ROWS).zip(rgb.par_chunks(ROWS)).for_each(|(o, c)| {
        for (t, c) in o.as_chunks_mut::<16>().0.iter_mut().zip(c) {
            for (w, v) in t.as_chunks_mut::<4>().0.iter_mut().zip(c) {
                *w = v.to_le_bytes();
            }
        }
    });
    out
}

fn u32s(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
}

/// Appends the first `n` rows of downloaded bytes to `to`.
fn append<T: bytemuck::AnyBitPattern + Send>(to: &mut Vec<T>, bytes: &[u8], n: usize) {
    let rows = bytes.par_chunks_exact(size_of::<T>()).take(n).with_min_len(CHUNK);
    to.par_extend(rows.map(bytemuck::pod_read_unaligned::<T>));
}

/// The constant part of the kernels' `Params` (common.wgsl): the tolerances, the hole weights,
/// the work volume, the thinning bounds, the lattice and the image cap.
struct Uniform(Vec<u8>);

impl Uniform {
    fn new(lattice: &Lattice, params: &FusionParams) -> Self {
        let cos = |deg: f64| deg.to_radians().cos();
        let mut w = Words::default();
        w.f(&[
            params.group_plane,
            cos(params.group_normal_deg),
            params.min_trilinear,
            params.support_radius * lattice.cell,
        ]);
        // The hole weight of k continuous neighbours, as step 1 stores it.
        let hole: Vec<f64> =
            (0..12u16).map(|k| if k <= 8 { f64::from(f32::from(1 + k) / 9.0) } else { 0.0 }).collect();
        w.f(&hole);
        let (lo, hi): (Vec<f64>, Vec<f64>) = (0..3)
            .map(|a| {
                let extent = lattice.volume.max[a] - lattice.volume.min[a];
                let tol = 1e-9 * extent;
                (-tol / lattice.cell, (extent + tol) / lattice.cell)
            })
            .unzip();
        w.f(&[lo[0], lo[1], lo[2], 0.0]).f(&[hi[0], hi[1], hi[2], 0.0]);
        w.f(&[cos(params.thin_normal_deg), params.thin_band, params.thin_tangent, 0.0]);
        let c = lattice.cubes.map(|c| c as u32);
        w.u(&[c[0], c[1], c[2], params.max_check_images.unwrap_or(0)]);
        Self(w.0)
    }

    /// The whole `Params`: the table sizes, the global index of the slab's first node, group,
    /// entry and sample, the origin of the geometry ([`Ctx::origin`]).
    fn bytes(&self, sizes: [u32; 2], base: [u32; 4], origin: [u32; 3]) -> Vec<u8> {
        let mut w = Words(self.0.clone());
        w.u(&[sizes[0], sizes[1], 0, 0]).u(&base).u(&[origin[0], origin[1], origin[2], 0]);
        w.0
    }
}

/// A storage buffer holding the rows of a table (at least 32 bytes: an empty table still binds).
fn storage<T: bytemuck::NoUninit>(runner: &Runner, label: &str, rows: &[T]) -> Result<Buffer, GpuError> {
    let bytes: &[u8] = bytemuck::cast_slice(rows);
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    if bytes.len() < 32 {
        let mut padded = [0u8; 32];
        padded[..bytes.len()].copy_from_slice(bytes);
        return runner.upload(label, &padded, usage);
    }
    runner.upload(label, bytes, usage)
}

fn uniform(runner: &Runner, label: &str, bytes: &[u8]) -> Result<Buffer, GpuError> {
    runner.upload(label, bytes, wgpu::BufferUsages::UNIFORM)
}

fn bind_group(
    runner: &Runner,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    group: u32,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> Result<wgpu::BindGroup, GpuError> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
        .collect();
    runner.scoped(|| {
        runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(group),
            entries: &entries,
        })
    })
}

/// The pass loop of one entry over the items `items` of a slab, the image batch `batch`. At the
/// default [`Sizes::pass_items`] the passes are paced from the device's throughput
/// ([`Runner::run_paced_passes`], from that size up to the dispatch limit): a pass of 65,536
/// groups takes well under a millisecond on a discrete GPU, so fixed passes spent the step in
/// submissions and waits (pxc-oii8). A smaller size (the check's) keeps passes of that size.
#[allow(clippy::too_many_arguments)]
fn passes(
    ctx: &Ctx<'_>,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind: &[&wgpu::BindGroup],
    pass: &Buffer,
    items: Range<usize>,
    batch: Range<usize>,
) -> Result<PassStats, GpuError> {
    let runner = ctx.runner;
    let first = items.start as u64;
    let total = (items.end - items.start) as u64;
    let record = |encoder: &mut wgpu::CommandEncoder, r: Range<u64>| {
        let n = (r.end - r.start) as u32;
        let mut words = Words::default();
        words.u(&[(first + r.start) as u32, n, batch.start as u32, batch.end as u32]);
        // Written on the queue before this pass's commands, after the earlier passes.
        runner.queue().write_buffer(pass.wgpu(), 0, &words.0);
        let mut cp = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        cp.set_pipeline(pipeline);
        for (g, b) in bind.iter().enumerate() {
            cp.set_bind_group(g as u32, *b, &[]);
        }
        cp.dispatch_workgroups(n.div_ceil(WORKGROUP), 1, 1);
        Ok(())
    };
    if ctx.sizes.pass_items < PASS_ITEMS {
        return runner.run_passes(total, ctx.sizes.pass_items, ctx.cancel, record, |_, _| {});
    }
    let most = u64::from(runner.limits().max_compute_workgroups_per_dimension) * u64::from(WORKGROUP);
    runner.run_paced_passes(label, total, (ctx.sizes.pass_items, most), ctx.cancel, record, |_, _| {})
}

/// [`passes`] over each range of `items`, in order.
#[allow(clippy::too_many_arguments)]
fn passes_over(
    ctx: &Ctx<'_>,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind: &[&wgpu::BindGroup],
    pass: &Buffer,
    items: &[Range<usize>],
    batch: &Range<usize>,
) -> Result<PassStats, GpuError> {
    let mut stats = PassStats::default();
    for r in items {
        stats = stats + passes(ctx, label, pipeline, bind, pass, r.clone(), batch.clone())?;
    }
    Ok(stats)
}

fn pass_buffer(runner: &Runner) -> Result<Buffer, GpuError> {
    runner.buffer("fusion.pass", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)
}

/// The layer ranges of a step, largest first from the start: a range of several layers fits
/// `fits` at the slab size, a layer alone at the device's limit (past it,
/// [`GpuError::TooLarge`]).
fn plan_layers(
    ctx: &Ctx<'_>,
    layers: usize,
    what: &str,
    fits: impl Fn(Range<usize>, u64) -> bool,
) -> Result<Vec<Range<usize>>, GpuError> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < layers {
        if !fits(start..start + 1, ctx.slab_limit) {
            return Err(GpuError::TooLarge(format!(
                "{KERNEL}: one node layer of {what} past the device's storage binding"
            )));
        }
        let mut end = start + 1;
        while end < layers && fits(start..end + 1, ctx.sizes.slab_bytes) {
            end += 1;
        }
        out.push(start..end);
        start = end;
    }
    Ok(out)
}

// ---- step 2: fusion.group -----------------------------------------------------------------------

/// The groups of every node: the device's for the nodes within its bounds, the CPU kernel's for
/// the others, in node order.
fn group_step(
    ctx: &Ctx<'_>,
    samples: &[Sample],
    cubes: &[(u64, usize, usize)],
    nodes: &Nodes,
    counts: &mut FusionCounts,
    report: &mut Report,
) -> Result<Groups, GpuError> {
    if samples.len() >= u32::MAX as usize {
        return Err(GpuError::TooLarge(format!("{KERNEL}: {} samples", samples.len())));
    }
    let cube_z: Vec<u64> = cubes.iter().map(|c| ctx.lattice.cube_at(c.0)[2]).collect();
    // The cubes of the nodes of layers `l`: those of the last coordinate one below the first
    // layer's to the last layer's.
    let cubes_of = |l: &Range<usize>| -> Range<usize> {
        let n = nodes.of_layers(l.clone());
        let (z0, z1) = (u64::from(nodes.coords[n.start][2]), u64::from(nodes.coords[n.end - 1][2]));
        cube_z.partition_point(|z| *z + 1 < z0)..cube_z.partition_point(|z| *z <= z1)
    };
    let samples_of = |c: &Range<usize>| -> Range<usize> {
        if c.is_empty() { 0..0 } else { cubes[c.start].1..cubes[c.end - 1].2 }
    };
    let fits = |l: Range<usize>, limit: u64| {
        let c = cubes_of(&l);
        let s = samples_of(&c);
        let n = nodes.of_layers(l).len() as u64;
        20 * s.len() as u64 <= limit && 16 * c.len() as u64 <= limit && 16 * (n + 1) <= limit
    };
    let mut stack = plan_layers(ctx, nodes.layer_count(), "samples", fits)?;
    stack.reverse();
    let count = ctx.runner.pipeline("fusion.group.count", &COUNT_MODULE, "group_count")?;
    let write = ctx.runner.pipeline("fusion.group.write", &WRITE_MODULE, "group_write")?;
    let mut groups = Groups {
        node_group: vec![0; nodes.keys.len() + 1],
        node_entry: vec![0; nodes.keys.len() + 1],
        ..Groups::default()
    };
    // Room for about the groups a surface gives (2 to 2.5 a node on `phone-28`), so that the
    // tables do not move as they grow.
    let room = nodes.keys.len().saturating_mul(5) / 2;
    groups.pos.reserve(room);
    groups.normal.reserve(room);
    groups.info.reserve(room);
    groups.entries.reserve(room.saturating_mul(2));
    // The groups and the entries of a node in the slab counted last.
    let mut rate = [0f64; 2];
    // A slab whose groups do not fit is split in two; the halves run in node order. One that
    // would not fit at the rate of the slab before it is split before it is counted.
    while let Some(l) = stack.pop() {
        let c = cubes_of(&l);
        let limit = if l.len() == 1 { ctx.slab_limit } else { ctx.sizes.slab_bytes };
        let slab = GroupSlab { nodes: nodes.of_layers(l.clone()), samples: samples_of(&c), cubes: c, limit };
        let n = slab.nodes.len() as f64;
        if l.len() > 1 && !fits_output(rate[0] * n, rate[1] * n, limit) {
            let mid = l.start + l.len() / 2;
            stack.push(mid..l.end);
            stack.push(l.start..mid);
            continue;
        }
        let made =
            group_slab(ctx, &slab, samples, cubes, nodes, &count, &write, &mut groups, counts, report)?;
        rate = [made.groups as f64 / n, made.entries as f64 / n];
        if !made.written {
            if l.len() == 1 {
                return Err(GpuError::TooLarge(format!(
                    "{KERNEL}: the groups of one node layer past the device's storage binding"
                )));
            }
            let mid = l.start + l.len() / 2;
            stack.push(mid..l.end);
            stack.push(l.start..mid);
        } else {
            report.slabs[0] += 1;
        }
    }
    let n = nodes.keys.len();
    groups.node_group[n] = groups.pos.len() as u32;
    groups.node_entry[n] = groups.entries.len() as u32;
    groups.marks = vec![[0; 2]; groups.pos.len()];
    groups.sums = vec![[0.0; 4]; groups.pos.len()];
    Ok(groups)
}

struct GroupSlab {
    nodes: Range<usize>,
    cubes: Range<usize>,
    samples: Range<usize>,
    /// The most bytes of one of its output buffers.
    limit: u64,
}

/// What a slab of the group step counted.
struct SlabGroups {
    /// Whether its groups fit, and were appended.
    written: bool,
    groups: usize,
    entries: usize,
}

/// Whether the output buffers of `groups` groups with `entries` images stay within `limit` bytes.
fn fits_output(groups: f64, entries: f64, limit: u64) -> bool {
    16.0 * groups <= limit as f64 && 4.0 * entries <= limit as f64
}

/// One slab of the group step, appended to `groups`; nothing is appended when its groups do not
/// fit the slab size.
#[allow(clippy::too_many_arguments)]
fn group_slab(
    ctx: &Ctx<'_>,
    slab: &GroupSlab,
    samples: &[Sample],
    cubes: &[(u64, usize, usize)],
    nodes: &Nodes,
    count_pipeline: &wgpu::ComputePipeline,
    write_pipeline: &wgpu::ComputePipeline,
    groups: &mut Groups,
    counts: &mut FusionCounts,
    report: &mut Report,
) -> Result<SlabGroups, GpuError> {
    let runner = ctx.runner;
    let n = slab.nodes.len();
    // 5 words a sample: the lattice coordinates, the normal code, image | continuous neighbours.
    let mut words = vec![0u8; 20 * slab.samples.len()];
    let rows = samples[slab.samples.clone()].par_chunks(CHUNK);
    words.par_chunks_mut(20 * CHUNK).zip(rows).for_each(|(o, rows)| {
        for (o, s) in o.as_chunks_mut::<20>().0.iter_mut().zip(rows) {
            let k = ((s.w * 9.0).round() as u32).saturating_sub(1).min(8);
            let code = u32::from(s.n[0] as u16) | (u32::from(s.n[1] as u16) << 16);
            let row = [s.g[0].to_bits(), s.g[1].to_bits(), s.g[2].to_bits(), code, s.image | (k << 28)];
            for (b, v) in o.as_chunks_mut::<4>().0.iter_mut().zip(row) {
                *b = v.to_le_bytes();
            }
        }
    });
    let cube_table: Vec<[u32; 4]> = cubes[slab.cubes.clone()]
        .iter()
        .map(|(key, a, b)| {
            let [x, y] = device_key(ctx.lattice.cube_at(*key).map(|c| c as u32));
            [x, y, *a as u32, *b as u32]
        })
        .collect();
    let node_table = |places: Option<&[[u32; 2]]>| -> Vec<[u32; 4]> {
        slab.nodes
            .clone()
            .into_par_iter()
            .enumerate()
            .map(|(i, g)| {
                let [x, y] = device_key(nodes.coords[g]);
                // The count run reads whether the tile owns the node (it counts only those); the
                // write run, the node's places.
                let owned = u32::from(ctx.tile.owns(nodes.coords[g].map(u64::from)));
                let p = places.map_or([owned, 0], |p| p[i]);
                [x, y, p[0], p[1]]
            })
            .collect()
    };
    let sizes = [cube_table.len() as u32, n as u32];
    let base = |g: usize, e: usize| [slab.nodes.start as u32, g as u32, e as u32, slab.samples.start as u32];
    let params = runner.upload(
        "fusion.group.params",
        &ctx.uniform.bytes(sizes, base(0, 0), [0; 3]),
        wgpu::BufferUsages::UNIFORM,
    )?;
    let pass = pass_buffer(runner)?;
    let sample_buf = storage(runner, "fusion.group.samples", &words)?;
    drop(words);
    let cube_buf = storage(runner, "fusion.group.cubes", &cube_table)?;
    let node_buf = storage(runner, "fusion.group.nodes", &node_table(None))?;
    let count_buf = storage(runner, "fusion.group.counts", &vec![[0u32; 2]; n])?;
    let totals = storage(runner, "fusion.group.totals", &[0u32; 4])?;
    let inputs = sample_buf.len() + cube_buf.len() + node_buf.len() + count_buf.len();

    let turn = ctx.device()?;
    let bind = bind_group(
        runner,
        "fusion.group.count",
        count_pipeline,
        0,
        &[
            (0, params.binding()),
            (1, pass.binding()),
            (2, sample_buf.binding()),
            (3, cube_buf.binding()),
            (4, node_buf.binding()),
            (5, count_buf.binding()),
            (6, totals.binding()),
        ],
    )?;
    report.stats =
        report.stats + passes(ctx, "fusion.group.count", count_pipeline, &[&bind], &pass, 0..n, 0..0)?;
    // One download each: a joined one goes through one staging buffer of their sum, past the
    // device's buffer size on a large slab.
    let made: Vec<u32> = u32s(&runner.download(&count_buf)?).take(2 * n).collect();
    let total: Vec<u32> = u32s(&runner.download(&totals)?).collect();
    drop(turn);

    // The nodes past a bound, made by the CPU kernel (in parallel, each alone).
    let overflow: Vec<usize> = (0..n).filter(|i| made[2 * i] == OVERFLOW).collect();
    let on_cpu: Vec<NodeGroups> = overflow
        .par_iter()
        .map(|i| {
            let mut out = NodeGroups::default();
            let mut gathered = Vec::new();
            let node = slab.nodes.start + i;
            cloud::group_node(
                nodes.keys[node],
                samples,
                cubes,
                ctx.lattice,
                ctx.params,
                ctx.tile.owns(nodes.coords[node].map(u64::from)),
                &mut gathered,
                &mut out,
            );
            out
        })
        .collect();

    // Each node's place: the prefix sum in node order.
    let (g0, e0) = (groups.pos.len(), groups.entries.len());
    let mut places = vec![[0u32; 2]; n];
    let (mut g, mut e) = (g0 as u64, e0 as u64);
    let mut cpu = on_cpu.iter();
    for (i, place) in places.iter_mut().enumerate() {
        *place = [g as u32, e as u32];
        let (ng, ne) = if made[2 * i] == OVERFLOW {
            let m = cpu.next().ok_or_else(|| GpuError::Kernel(format!("{KERNEL}: a lost overflow node")))?;
            (m.candidates.len() as u64, m.flat.len() as u64)
        } else {
            (u64::from(made[2 * i]), u64::from(made[2 * i + 1]))
        };
        g += ng;
        e += ne;
    }
    let (ng, ne) = ((g - g0 as u64) as usize, (e - e0 as u64) as usize);
    let done = SlabGroups { written: true, groups: ng, entries: ne };
    if !fits_output(ng as f64, ne as f64, slab.limit) || e >= u64::from(u32::MAX) {
        return Ok(SlabGroups { written: false, ..done });
    }

    runner.queue().write_buffer(node_buf.wgpu(), 0, bytemuck::cast_slice(&node_table(Some(&places))));
    runner.queue().write_buffer(params.wgpu(), 0, &ctx.uniform.bytes(sizes, base(g0, e0), [0; 3]));
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let gpos = runner.buffer("fusion.group.pos", (16 * ng as u64).max(16), usage)?;
    let gnorm = runner.buffer("fusion.group.normal", (16 * ng as u64).max(16), usage)?;
    let ginfo = runner.buffer("fusion.group.info", (16 * ng as u64).max(16), usage)?;
    let entries = runner.buffer("fusion.group.entries", (4 * ne as u64).max(16), usage)?;
    report.device_bytes(inputs + gpos.len() + gnorm.len() + ginfo.len() + entries.len());
    let turn = ctx.device()?;
    let bind = bind_group(
        runner,
        "fusion.group.write",
        write_pipeline,
        0,
        &[
            (0, params.binding()),
            (1, pass.binding()),
            (2, sample_buf.binding()),
            (3, cube_buf.binding()),
            (4, node_buf.binding()),
            (7, gpos.binding()),
            (8, gnorm.binding()),
            (9, ginfo.binding()),
            (10, entries.binding()),
        ],
    )?;
    report.stats =
        report.stats + passes(ctx, "fusion.group.write", write_pipeline, &[&bind], &pass, 0..n, 0..0)?;

    append(&mut groups.pos, &runner.download(&gpos)?, ng);
    append(&mut groups.normal, &runner.download(&gnorm)?, ng);
    append(&mut groups.info, &runner.download(&ginfo)?, ng);
    append(&mut groups.entries, &runner.download(&entries)?, ne);
    drop(turn);
    if groups.pos.len() != g0 + ng || groups.info.len() != g0 + ng || groups.entries.len() != e0 + ne {
        return Err(GpuError::Kernel(format!("{KERNEL}: the group step downloaded another size")));
    }
    let nodes_of_slab = (
        &mut groups.node_group[slab.nodes.clone()],
        &mut groups.node_entry[slab.nodes.clone()],
        places.as_slice(),
    );
    nodes_of_slab.into_par_iter().with_min_len(CHUNK).for_each(|(g, e, place)| [*g, *e] = *place);
    // The CPU's groups at their places: offsets from the node, as the device stores them.
    for (i, m) in overflow.iter().zip(&on_cpu) {
        let node = slab.nodes.start + i;
        let nd = nodes.coords[node].map(f64::from);
        let [pg, pe] = places[*i];
        for (k, c) in m.candidates.iter().enumerate() {
            let at = pg as usize + k;
            groups.pos[at] =
                [(c.p.x - nd[0]) as f32, (c.p.y - nd[1]) as f32, (c.p.z - nd[2]) as f32, c.weight];
            groups.normal[at] = [c.n.x, c.n.y, c.n.z, 0.0];
            groups.info[at] = [node as u32, pe + c.first, u32::from(c.count), 0];
        }
        groups.entries[pe as usize..pe as usize + m.flat.len()].copy_from_slice(&m.flat);
        counts.groups += m.groups;
        counts.rejected_inseparable += m.rejected_inseparable;
        counts.rejected_outside += m.rejected_outside;
    }
    counts.groups += u64::from(total[0]);
    counts.rejected_inseparable += u64::from(total[1]);
    counts.rejected_outside += u64::from(total[2]);
    report.cpu_nodes += overflow.len() as u64;
    Ok(done)
}

// ---- the slabs of steps 3 to 5 ------------------------------------------------------------------

/// A slab of the steps after the grouping: the core nodes whose groups it computes, and for the
/// thinning the window around them that the thinning of the core reads (the support and the
/// colour read no other group: their slabs are their cores).
///
/// The core is a range of node layers, or a band of rows of one layer when that layer's slab
/// alone passes [`Sizes::slab_bytes`]. The thinning runs after the support of every group is
/// final, slab after slab in node order: every node before the core (the layer below; for a band,
/// also the rows before it in its layer) has the states of every thinning round from the slabs
/// before. After the core nothing is final yet, so the slab makes it itself: round `r` of the `R`
/// rounds over the nodes within `R - r` of the core that are not final, which round `r + 1`
/// reads one node less far. The window holds them and the nodes they read: the layer below the
/// core to `R` layers above it, of a band only the rows within `R` of it. Only the core comes
/// back to the host.
#[derive(Clone, Debug, PartialEq)]
struct Slab {
    /// The nodes of the window: ascending ranges, one for each of its layers (one in all for a
    /// core of whole layers); its buffers hold their groups one after the other.
    pieces: Vec<Range<usize>>,
    /// The nodes of the core, within one piece.
    core: Range<usize>,
    /// The nodes of each thinning round, the first first.
    rounds: Vec<Vec<Range<usize>>>,
}

/// The rows of a slab's core: every row of its layers (`None`), or the rows of one layer from
/// `y.0` to `y.1` (the second lattice coordinate, both included).
type Band = Option<(u32, u32)>;

impl Slab {
    /// The slab of the core layers `l` (one layer for a band) for `rounds` thinning rounds; with
    /// no window when the step does not `read` the groups around its own (all but the thinning).
    fn new(nodes: &Nodes, l: Range<usize>, band: Band, rounds: usize, read: bool) -> Self {
        let layers = nodes.layer_count();
        let above = |d: usize| (l.end + d).min(layers);
        let core = match band {
            Some(y) => nodes.of_rows(l.start, y),
            None => nodes.of_layers(l.clone()),
        };
        if !read {
            return Self { pieces: vec![core.clone()], core, rounds: Vec::new() };
        }
        // The nodes of layers `k` from `lo` rows below the band to `hi` above it (all of them for a
        // core of whole layers: one range).
        let rows = |k: Range<usize>, lo: usize, hi: usize| -> Vec<Range<usize>> {
            match band {
                Some(y) => merged(k.map(|k| {
                    nodes.of_rows(k, (y.0.saturating_sub(lo as u32), y.1.saturating_add(hi as u32)))
                })),
                None => merged(std::iter::once(nodes.of_layers(k))),
            }
        };
        // The nodes within `d` of the core that are not final: the core's layers from its first
        // row on, the `d` layers above from `d` rows below the band; `d` rows above it.
        let reach = |d: usize| {
            let mut r = rows(l.clone(), 0, d);
            r.extend(rows(l.end..above(d), d, d));
            merged(r.into_iter())
        };
        Self {
            pieces: rows(l.start.saturating_sub(1)..above(rounds), rounds, rounds),
            rounds: (1..=rounds).map(|r| reach(rounds - r)).collect(),
            core,
        }
    }

    /// Where the rows of `starts` ([`Groups::node_group`] or [`Groups::node_entry`]) of the nodes
    /// `n` are in the slab's buffers.
    fn places(&self, starts: &[u32], n: &[Range<usize>]) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut at = 0;
        for p in &self.pieces {
            let p0 = starts[p.start] as usize;
            for t in n {
                let (a, b) = (t.start.max(p.start), t.end.min(p.end));
                if a < b {
                    out.push(at + starts[a] as usize - p0..at + starts[b] as usize - p0);
                }
            }
            at += starts[p.end] as usize - p0;
        }
        merged(out.into_iter())
    }

    /// The place in the slab's buffers of the first row of `starts` of node `i` (of a piece, or
    /// its end).
    fn place(&self, starts: &[u32], i: usize) -> usize {
        let mut at = 0;
        for p in &self.pieces {
            if (p.start..=p.end).contains(&i) {
                return at + (starts[i] - starts[p.start]) as usize;
            }
            at += (starts[p.end] - starts[p.start]) as usize;
        }
        at
    }

    /// How the buffers name a node and an entry of piece `k`: the node, group and entry that its
    /// first row stands for. A slab of one piece keeps the host's indices (the uniform's bases);
    /// one of several counts from 0 (bases 0) and rewrites them ([`Slab::info`]).
    fn names(&self, groups: &Groups, k: usize) -> [usize; 3] {
        let p = &self.pieces[k];
        if self.pieces.len() == 1 {
            return [p.start, groups.node_group[p.start] as usize, groups.node_entry[p.start] as usize];
        }
        let before = &self.pieces[..k];
        let count = |s: &[u32]| before.iter().map(|q| (s[q.end] - s[q.start]) as usize).sum::<usize>();
        [
            before.iter().map(ExactSizeIterator::len).sum(),
            count(&groups.node_group),
            count(&groups.node_entry),
        ]
    }

    /// The info rows of the groups `g` of piece `k` as the slab's buffers hold them.
    fn info(&self, groups: &Groups, k: usize, g: Range<usize>) -> Vec<[u32; 4]> {
        let p = &self.pieces[k];
        let [n, _, e] = self.names(groups, k);
        let (dn, de) = (n as i64 - p.start as i64, e as i64 - i64::from(groups.node_entry[p.start]));
        groups.info[g]
            .par_iter()
            .with_min_len(CHUNK)
            .map(|i| [(i64::from(i[0]) + dn) as u32, (i64::from(i[1]) + de) as u32, i[2], i[3]])
            .collect()
    }
}

/// The rows `ranges` of `rows`, one after the other (borrowed when there is one range).
fn gather<'a, T: Copy>(rows: &'a [T], ranges: &[Range<usize>]) -> Cow<'a, [T]> {
    if let [r] = ranges {
        return Cow::Borrowed(&rows[r.clone()]);
    }
    let mut out = Vec::with_capacity(ranges.iter().map(ExactSizeIterator::len).sum());
    for r in ranges {
        out.extend_from_slice(&rows[r.clone()]);
    }
    Cow::Owned(out)
}

/// Ranges in order with the empty ones left out and the adjacent ones joined.
fn merged(ranges: impl Iterator<Item = Range<usize>>) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    for r in ranges.filter(|r| !r.is_empty()) {
        match out.last_mut() {
            Some(last) if last.end == r.start => last.end = r.end,
            _ => out.push(r),
        }
    }
    out
}

/// The slabs of steps 3 to 5 over `groups` (the step `read`s the groups around a core, or only
/// its own): whole layers while the buffers of their slab stay within [`Sizes::slab_bytes`]; a
/// layer whose slab alone passes it, cut into bands of rows within it, a band of one row within
/// the device's storage binding (past it, [`GpuError::TooLarge`]). The bands of a layer run in
/// row order, so the slabs run in node order.
fn group_slabs(ctx: &Ctx<'_>, nodes: &Nodes, groups: &Groups, read: bool) -> Result<Vec<Slab>, GpuError> {
    let rounds = ctx.params.thin_rounds as usize;
    plan_slabs(nodes, groups, rounds, [ctx.sizes.slab_bytes, ctx.slab_limit], read)
}

/// [`group_slabs`] for `rounds` thinning rounds, the slab size and the device's limit `bytes`.
fn plan_slabs(
    nodes: &Nodes,
    groups: &Groups,
    rounds: usize,
    bytes: [u64; 2],
    read: bool,
) -> Result<Vec<Slab>, GpuError> {
    let layers = nodes.layer_count();
    let [target, limit] = bytes;
    let slab = |l: Range<usize>, band: Band| Slab::new(nodes, l, band, rounds, read);
    let fits = |s: &Slab, limit: u64| {
        let rows =
            |starts: &[u32]| s.pieces.iter().map(|p| u64::from(starts[p.end] - starts[p.start])).sum::<u64>();
        let n: u64 = s.pieces.iter().map(|p| p.len() as u64).sum();
        16 * (n + 1) <= limit
            && 16 * rows(&groups.node_group) <= limit
            && 4 * rows(&groups.node_entry) <= limit
    };
    let mut out: Vec<Slab> = Vec::new();
    // The first layer of the last slab while it is one of whole layers.
    let mut open: Option<usize> = None;
    for l in 0..layers {
        // It takes this layer too while it still fits.
        if let (Some(first), Some(last)) = (open, out.last_mut()) {
            let wider = slab(first..l + 1, None);
            if fits(&wider, target) {
                *last = wider;
                continue;
            }
        }
        let alone = slab(l..l + 1, None);
        if fits(&alone, target) {
            out.push(alone);
            open = Some(l);
            continue;
        }
        open = None;
        // Bands of rows.
        let y = |r: usize| nodes.coords[nodes.rows[r]][1];
        let rows = nodes.layer_rows[l]..nodes.layer_rows[l + 1];
        let mut a = rows.start;
        while a < rows.end {
            let mut s = slab(l..l + 1, Some((y(a), y(a))));
            if !fits(&s, limit) {
                return Err(GpuError::TooLarge(format!(
                    "{KERNEL}: one node row of groups past the device's storage binding"
                )));
            }
            let mut b = a + 1;
            while b < rows.end {
                let wider = slab(l..l + 1, Some((y(a), y(b))));
                if !fits(&wider, target) {
                    break;
                }
                s = wider;
                b += 1;
            }
            out.push(s);
            a = b;
        }
    }
    Ok(out)
}

/// The buffers of one slab on the device.
struct SlabBuffers {
    params: Buffer,
    nodes: Buffer,
    pos: Buffer,
    normal: Buffer,
    info: Buffer,
    entries: Buffer,
    marks: Buffer,
    sums: Buffer,
}

impl SlabBuffers {
    fn bytes(&self) -> u64 {
        [&self.nodes, &self.pos, &self.normal, &self.info, &self.entries, &self.marks, &self.sums]
            .iter()
            .map(|b| b.len())
            .sum()
    }
}

/// The slab buffers a step writes ([`Resident::enter`]): the support count (`info.w`) and the
/// supported flags of the entries (step 3), the marks (step 4), the colour sums (step 5).
const WRITES_INFO: u8 = 1;
const WRITES_ENTRIES: u8 = 2;
const WRITES_MARKS: u8 = 4;
const WRITES_SUMS: u8 = 8;

/// The slabs on the device: steps 3 to 5 run on them. As many stay on the device as
/// [`Sizes::resident_bytes`] holds (one at least), so a step that visits every slab for each batch
/// of maps or photos sends a slab up once, not once a batch, while they fit. What the steps wrote
/// to a slab's core goes back to the host when the slab leaves the device, before another slab
/// whose side layers hold part of that core goes up or is thinned ([`Resident::refresh_below`]),
/// and at [`Resident::leave`]; only the core, so the host always holds each node's values from
/// the one slab that makes them. Any room gives the same bytes: a slab computes the support of
/// its core and of the layers above that its thinning reads, over every batch it is on the
/// device for, from the host's values when it went up.
struct Resident<'a> {
    ctx: &'a Ctx<'a>,
    nodes: &'a Nodes,
    slabs: &'a [Slab],
    /// The slabs on the device, each with the buffers written since the host last took them back
    /// (`WRITES_*`).
    held: Vec<(usize, SlabBuffers, u8)>,
}

impl<'a> Resident<'a> {
    fn new(ctx: &'a Ctx<'a>, nodes: &'a Nodes, slabs: &'a [Slab]) -> Self {
        Self { ctx, nodes, slabs, held: Vec::new() }
    }

    /// Slab `s` on the device, for a step that writes the buffers `writes` (`WRITES_*`). Room is
    /// made by sending back the slab of the highest index: the steps visit the slabs in order, so
    /// the first ones stay and one place takes the others in turn.
    fn enter(&mut self, s: usize, groups: &mut Groups, writes: u8) -> Result<&SlabBuffers, GpuError> {
        let k = match self.held.iter().position(|h| h.0 == s) {
            Some(k) => k,
            None => {
                let need = self.bytes_of(s, groups);
                loop {
                    let held: u64 = self.held.iter().map(|h| h.1.bytes()).sum();
                    if self.held.is_empty() || held + need <= self.ctx.sizes.resident_bytes {
                        break;
                    }
                    let last = (0..self.held.len()).max_by_key(|k| self.held[*k].0).unwrap_or(0);
                    let (t, b, w) = self.held.swap_remove(last);
                    self.sync_slab(t, &b, w, groups)?;
                }
                // The host's values of the window come from the slabs whose cores hold them.
                let p = &self.slabs[s].pieces;
                let window = p.first().map_or(0, |p| p.start)..p.last().map_or(0, |p| p.end);
                self.sync_overlapping(&window, groups)?;
                let buffers = self.upload(&self.slabs[s], groups)?;
                self.held.push((s, buffers, 0));
                self.held.len() - 1
            }
        };
        let h = &mut self.held[k];
        h.2 |= writes;
        Ok(&h.1)
    }

    /// The bytes of slab `s` on the device (as [`SlabBuffers::bytes`] counts them).
    fn bytes_of(&self, s: usize, groups: &Groups) -> u64 {
        let pieces = &self.slabs[s].pieces;
        let rows =
            |starts: &[u32]| pieces.iter().map(|p| u64::from(starts[p.end] - starts[p.start])).sum::<u64>();
        let n: u64 = pieces.iter().map(|p| p.len() as u64).sum();
        16 * (n + 1) + (16 * 4 + 8) * rows(&groups.node_group) + 4 * rows(&groups.node_entry)
    }

    /// Brings back what was written to the cores of the slabs on the device that hold any of
    /// `nodes`.
    fn sync_overlapping(&mut self, nodes: &Range<usize>, groups: &mut Groups) -> Result<(), GpuError> {
        for k in 0..self.held.len() {
            let (t, w) = (self.held[k].0, self.held[k].2);
            let core = &self.slabs[t].core;
            if w != 0 && core.start < nodes.end && nodes.start < core.end {
                let (t, b) = (self.held[k].0, &self.held[k].1);
                Self::sync_with(self.ctx, &self.slabs[t], b, w, groups)?;
                self.held[k].2 = 0;
            }
        }
        Ok(())
    }

    /// Before the thinning of slab `s`: the support and the marks of its nodes before the core,
    /// final in the slabs whose cores hold them, from the host (those slabs' values first brought
    /// back), with the states of every round in both words of the marks (points.wgsl,
    /// `thin_state`).
    fn refresh_below(&mut self, s: usize, groups: &mut Groups) -> Result<(), GpuError> {
        let slab = &self.slabs[s];
        let below = slab.pieces.first().map_or(0, |p| p.start)..slab.core.start;
        if below.is_empty() {
            return Ok(());
        }
        self.sync_overlapping(&below, groups)?;
        let Some(h) = self.held.iter().find(|h| h.0 == s) else {
            return Err(GpuError::Kernel(format!("{KERNEL}: slab {s} is not on the device")));
        };
        let last = self.ctx.params.thin_rounds as usize & 1;
        let queue = self.ctx.runner.queue();
        for (k, p) in slab.pieces.iter().enumerate() {
            let n = p.start..p.end.min(below.end);
            if n.is_empty() {
                continue;
            }
            let g = groups.node_group[n.start] as usize..groups.node_group[n.end] as usize;
            let at = slab.place(&groups.node_group, n.start) as u64;
            let info = slab.info(groups, k, g.clone());
            let marks: Vec<[u32; 2]> = groups.marks[g].iter().map(|m| [m[last]; 2]).collect();
            self.ctx.runner.scoped(|| {
                queue.write_buffer(h.1.info.wgpu(), 16 * at, bytemuck::cast_slice(&info));
                queue.write_buffer(h.1.marks.wgpu(), 8 * at, bytemuck::cast_slice(&marks));
            })?;
        }
        Ok(())
    }

    fn upload(&self, slab: &Slab, groups: &Groups) -> Result<SlabBuffers, GpuError> {
        let _span = tracing::info_span!("slab.upload").entered();
        let runner = self.ctx.runner;
        let span = |starts: &[u32]| -> Vec<Range<usize>> {
            slab.pieces.iter().map(|p| starts[p.start] as usize..starts[p.end] as usize).collect()
        };
        let (g, e) = (span(&groups.node_group), span(&groups.node_entry));
        // Each node's key and its first group and entry as the buffers name them; one more row
        // after the last node holds the ends.
        let mut rows: Vec<[u32; 4]> =
            Vec::with_capacity(slab.pieces.iter().map(|p| p.len()).sum::<usize>() + 1);
        for (k, p) in slab.pieces.iter().enumerate() {
            let [_, g0, e0] = slab.names(groups, k);
            let (pg, pe) = (groups.node_group[p.start], groups.node_entry[p.start]);
            rows.par_extend(p.clone().into_par_iter().map(|i| {
                let [x, y] = device_key(self.nodes.coords[i]);
                [x, y, groups.node_group[i] - pg + g0 as u32, groups.node_entry[i] - pe + e0 as u32]
            }));
        }
        let names = slab.names(groups, 0);
        let ends =
            |r: &[Range<usize>], first: usize| first + r.iter().map(ExactSizeIterator::len).sum::<usize>();
        rows.push([u32::MAX, u32::MAX, ends(&g, names[1]) as u32, ends(&e, names[2]) as u32]);
        let info = match slab.pieces.len() {
            1 => Cow::Borrowed(&groups.info[g[0].clone()]),
            _ => Cow::Owned((0..g.len()).flat_map(|k| slab.info(groups, k, g[k].clone())).collect()),
        };
        let params = self.ctx.uniform.bytes(
            [0, (rows.len() - 1) as u32],
            [names[0] as u32, names[1] as u32, names[2] as u32, 0],
            self.ctx.origin,
        );
        Ok(SlabBuffers {
            params: uniform(runner, "fusion.slab.params", &params)?,
            nodes: storage(runner, "fusion.slab.nodes", &rows)?,
            pos: storage(runner, "fusion.slab.pos", &gather(&groups.pos, &g))?,
            normal: storage(runner, "fusion.slab.normal", &gather(&groups.normal, &g))?,
            info: storage(runner, "fusion.slab.info", &info)?,
            entries: storage(runner, "fusion.slab.entries", &gather(&groups.entries, &e))?,
            marks: storage(runner, "fusion.slab.marks", &gather(&groups.marks, &g))?,
            sums: storage(runner, "fusion.slab.sums", &gather(&groups.sums, &g))?,
        })
    }

    fn sync_slab(&self, s: usize, b: &SlabBuffers, written: u8, groups: &mut Groups) -> Result<(), GpuError> {
        Self::sync_with(self.ctx, &self.slabs[s], b, written, groups)
    }

    /// Brings what the steps wrote (`written`) to the core of `slab` on the device back to the
    /// host, in one download.
    fn sync_with(
        ctx: &Ctx<'_>,
        slab: &Slab,
        b: &SlabBuffers,
        written: u8,
        groups: &mut Groups,
    ) -> Result<(), GpuError> {
        if written == 0 {
            return Ok(());
        }
        let _span = tracing::info_span!("slab.sync").entered();
        let core_g = groups.node_group[slab.core.start] as usize..groups.node_group[slab.core.end] as usize;
        let core_e = groups.node_entry[slab.core.start] as usize..groups.node_entry[slab.core.end] as usize;
        let wanted: Vec<(u8, &Buffer)> = [
            (WRITES_INFO, &b.info),
            (WRITES_ENTRIES, &b.entries),
            (WRITES_MARKS, &b.marks),
            (WRITES_SUMS, &b.sums),
        ]
        .into_iter()
        .filter(|(w, _)| written & w != 0)
        .collect();
        let buffers: Vec<&Buffer> = wanted.iter().map(|w| w.1).collect();
        // In as few downloads as the device's buffer size allows (each goes through one staging
        // buffer of the sum of its buffers).
        let limit = ctx.runner.limits().max_buffer_size;
        let mut parts: Vec<Vec<u8>> = Vec::with_capacity(buffers.len());
        let mut group: Vec<&Buffer> = Vec::new();
        for buffer in buffers {
            let size = |b: &&Buffer| b.len().max(4).next_multiple_of(4);
            if !group.is_empty() && group.iter().map(size).sum::<u64>() + size(&buffer) > limit {
                parts.extend(ctx.runner.download_all(&std::mem::take(&mut group))?);
            }
            group.push(buffer);
        }
        if !group.is_empty() {
            parts.extend(ctx.runner.download_all(&group)?);
        }
        // The rows of `N` words of a downloaded buffer that hold the core, set into `to` (the
        // core's rows on the host) by `set`.
        fn take<T: Send, const N: usize>(
            bytes: &[u8],
            skip: usize,
            to: &mut [T],
            set: impl Fn(&mut T, [u32; N]) + Sync,
        ) -> Result<(), GpuError> {
            let words = bytes.as_chunks::<4>().0;
            if words.len() < N * (skip + to.len()) {
                return Err(GpuError::Kernel(format!("{KERNEL}: a slab downloaded another size")));
            }
            let rows = words[N * skip..].par_chunks_exact(N);
            to.par_iter_mut().zip(rows).with_min_len(CHUNK).for_each(|(t, r)| {
                set(t, std::array::from_fn(|k| u32::from_le_bytes(r[k])));
            });
            Ok(())
        }
        let (gs, es) = (
            slab.place(&groups.node_group, slab.core.start),
            slab.place(&groups.node_entry, slab.core.start),
        );
        for ((w, _), bytes) in wanted.iter().zip(&parts) {
            match *w {
                WRITES_INFO => {
                    take(bytes, gs, &mut groups.info[core_g.clone()], |t, r: [u32; 4]| t[3] = r[3])?;
                }
                WRITES_ENTRIES => {
                    take(bytes, es, &mut groups.entries[core_e.clone()], |t, [w]: [u32; 1]| *t = w)?
                }
                WRITES_MARKS => take(bytes, gs, &mut groups.marks[core_g.clone()], |t, r: [u32; 2]| *t = r)?,
                _ => take(bytes, gs, &mut groups.sums[core_g.clone()], |t, r: [u32; 4]| {
                    *t = r.map(f32::from_bits)
                })?,
            }
        }
        Ok(())
    }

    /// Brings what the steps wrote back to the host (holding the device for it) and frees the
    /// slabs.
    fn leave(&mut self, groups: &mut Groups) -> Result<(), GpuError> {
        let _turn = match self.held.iter().any(|h| h.2 != 0) {
            true => Some(self.ctx.device()?),
            false => None,
        };
        for (t, b, w) in std::mem::take(&mut self.held) {
            self.sync_slab(t, &b, w, groups)?;
        }
        Ok(())
    }

    /// The groups of the nodes `nodes` of slab `s` (its core, a [`Slab::rounds`], [`Slab::support`]),
    /// as places in its buffers.
    fn items(
        &self,
        s: usize,
        groups: &Groups,
        nodes: impl Fn(&Slab) -> &[Range<usize>],
    ) -> Vec<Range<usize>> {
        let slab = &self.slabs[s];
        slab.places(&groups.node_group, nodes(slab))
    }
}

/// The frame of a camera: lattice offsets from the origin of the device geometry
/// ([`Ctx::origin`]) to the camera frame (A·q + c) and lattice directions to it (B), formed in
/// `f64` (Frame in points.wgsl).
fn frame(words: &mut Words, lattice: &Lattice, pose: &Pose, origin: [u32; 3]) {
    let to_internal: Matrix3<f64> = lattice.rotation().inverse().to_rotation_matrix().into_inner();
    let b = pose.rotation.to_rotation_matrix().into_inner() * to_internal;
    let a = b * lattice.cell;
    let o =
        Vector3::from(std::array::from_fn(|k| lattice.volume.min[k] + f64::from(origin[k]) * lattice.cell));
    let c = pose.rotation * (to_internal * o) + pose.translation;
    for r in 0..3 {
        words.f(&[a[(r, 0)], a[(r, 1)], a[(r, 2)], c[r]]);
    }
    for r in 0..3 {
        words.f(&[b[(r, 0)], b[(r, 1)], b[(r, 2)], 0.0]);
    }
}

/// Reads the images `used` of `0..n` in waves (in parallel, joined in image order) and hands them
/// to `run` in batches of whole image ranges whose texture (the largest layer, `texel` bytes a
/// texel, times the layers) stays within `budget` and the layer count; an image not used is None.
/// Gives the batches.
///
/// A wave is read by `threads` readers that take the images in order, each the next one, until
/// the images taken hold a batch's `budget` of texels at their own sizes: a wave is a run of
/// whole images, the batches form as they would from one read, and no reader waits for a wave's
/// slowest image while there are images left in it (the CPU path's one parallel loop over the
/// images does not either; decoding the photos is most of the colour step on both paths). A wave
/// sized by the images read before it held 15 GiB of maps on a gopro-415 ground tile whose first
/// footprints were small (pxc-fftv). The next wave is read while the batches that the last one
/// closed run (the device's work beside the host's reading: plans/speed.md §S3), so the host
/// holds about three batches: the ones running, the one being formed and one wave, and an image
/// a reader past the budget.
#[allow(clippy::too_many_arguments)]
fn in_batches<T: Send, E: Send>(
    used: &[bool],
    threads: usize,
    load: impl Fn(usize) -> Result<T, E> + Sync,
    side: impl Fn(&T) -> (u32, u32) + Sync,
    texel: u64,
    budget: u64,
    max_layers: usize,
    mut run: impl FnMut(Range<usize>, Vec<Option<T>>) -> Result<(), E> + Send,
) -> Result<u32, E> {
    let n = used.len();
    let read = |from: usize| -> (Range<usize>, Vec<Result<Option<T>, E>>) {
        let _span = tracing::info_span!("batch.load").entered();
        // The next image to take and the texel bytes of the images taken: one lock, so that once
        // a reader finds the budget reached every later one does, and the wave has no gap.
        let taken = std::sync::Mutex::new((from, 0u64));
        let got = std::sync::Mutex::new(Vec::new());
        fn lock<X>(m: &std::sync::Mutex<X>) -> std::sync::MutexGuard<'_, X> {
            m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        }
        (0..threads.max(1)).into_par_iter().for_each(|_| {
            loop {
                let k = {
                    let mut t = lock(&taken);
                    if t.0 >= n || (t.0 > from && t.1 >= budget) {
                        break;
                    }
                    t.0 += 1;
                    t.0 - 1
                };
                let item = if used[k] { load(k).map(Some) } else { Ok(None) };
                let bytes = match &item {
                    Ok(Some(t)) => {
                        let (w, h) = side(t);
                        u64::from(w) * u64::from(h) * texel
                    }
                    Ok(None) => 0,
                    // No image after a failed one is needed.
                    Err(_) => u64::MAX,
                };
                {
                    let mut t = lock(&taken);
                    t.1 = t.1.saturating_add(bytes);
                }
                lock(&got).push((k, item));
            }
        });
        let mut got = got.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
        got.sort_unstable_by_key(|(k, _)| *k);
        (from..from + got.len(), got.into_iter().map(|(_, item)| item).collect())
    };
    let mut batches = 0;
    let mut start = 0;
    let mut items: Vec<Option<T>> = Vec::new();
    let mut largest = (1u64, 1u64);
    let mut next = (n > 0).then(|| read(0));
    while let Some((range, loaded)) = next.take() {
        // The batches this wave closes.
        let mut closed: Vec<(Range<usize>, Vec<Option<T>>)> = Vec::new();
        for (k, item) in range.clone().zip(loaded) {
            let item = item?;
            let (w, h) = item.as_ref().map_or((1, 1), &side);
            let grown = (largest.0.max(u64::from(w)), largest.1.max(u64::from(h)));
            let layers = items.len() + 1;
            if items.iter().any(Option::is_some)
                && (grown.0 * grown.1 * texel * layers as u64 > budget || layers > max_layers)
            {
                closed.push((start..k, std::mem::take(&mut items)));
                start = k;
                largest = (u64::from(w), u64::from(h));
            } else {
                largest = grown;
            }
            items.push(item);
        }
        let following = range.end;
        batches += closed.len() as u32;
        let (ran, loaded) = rayon::join(
            || {
                closed.into_iter().try_for_each(|(r, batch)| {
                    let _run = tracing::info_span!("batch.run", images = r.len()).entered();
                    run(r, batch)
                })
            },
            || (following < n).then(|| read(following)),
        );
        ran?;
        next = loaded;
    }
    if items.iter().any(Option::is_some) {
        let _run = tracing::info_span!("batch.run", images = n - start).entered();
        run(start..n, items)?;
        batches += 1;
    }
    Ok(batches)
}

/// The images that the entries of `groups` name (with `filter` on an entry and its group).
fn used_images(n: usize, groups: &Groups, filter: impl Fn(u32, usize) -> bool + Sync) -> Vec<bool> {
    let mark = |mut used: Vec<bool>, (j, info): (usize, &[u32; 4])| {
        for e in &groups.entries[info[1] as usize..(info[1] + info[2]) as usize] {
            let image = (e & IMAGE_BITS) as usize;
            if image < n && filter(*e, j) {
                used[image] = true;
            }
        }
        used
    };
    let either = |mut a: Vec<bool>, b: Vec<bool>| {
        a.iter_mut().zip(b).for_each(|(a, b)| *a |= b);
        a
    };
    groups
        .info
        .par_iter()
        .enumerate()
        .with_min_len(CHUNK)
        .fold(|| vec![false; n], mark)
        .reduce(|| vec![false; n], either)
}

fn cancelled<E>(source: &impl FusionSource<Error = E>) -> Result<(), GpuFuseError<E>> {
    if source.cancelled() {
        Err(GpuFuseError::Fuse(FuseError::Fusion(FusionError::Cancelled)))
    } else {
        Ok(())
    }
}

// ---- step 3: fusion.support ---------------------------------------------------------------------

/// The groups that name each image: for image `i`, `groups[start[i]..start[i + 1]]`, ascending
/// (a group once for each of its entries of that image).
struct ImageGroups {
    start: Vec<usize>,
    groups: Vec<u32>,
}

impl ImageGroups {
    fn new(n: usize, groups: &Groups) -> Self {
        let images = |info: &[u32; 4]| {
            groups.entries[info[1] as usize..(info[1] + info[2]) as usize]
                .iter()
                .map(|e| (e & IMAGE_BITS) as usize)
                .filter(|i| *i < n)
        };
        let count = |mut c: Vec<usize>, info: &[u32; 4]| {
            images(info).for_each(|i| c[i] += 1);
            c
        };
        let counts = groups
            .info
            .par_iter()
            .with_min_len(CHUNK)
            .fold(|| vec![0; n], count)
            .reduce(|| vec![0; n], |a, b| a.iter().zip(b).map(|(a, b)| a + b).collect());
        let mut start = Vec::with_capacity(n + 1);
        let mut at = 0;
        for c in counts {
            start.push(at);
            at += c;
        }
        start.push(at);
        let mut next = start.clone();
        let mut out = vec![0u32; at];
        for (j, info) in groups.info.iter().enumerate() {
            for i in images(info) {
                out[next[i]] = j as u32;
                next[i] += 1;
            }
        }
        Self { start, groups: out }
    }

    /// The groups that name an image of `batch`, ascending, each once.
    fn of(&self, batch: &Range<usize>) -> Vec<u32> {
        let mut g = self.groups[self.start[batch.start]..self.start[batch.end]].to_vec();
        g.par_sort_unstable();
        g.dedup();
        g
    }
}

/// The places in [`Groups::entries`] of the entries of group `j` whose image is in `batch`.
fn batch_entries<'a>(
    groups: &'a Groups,
    j: u32,
    batch: &'a Range<usize>,
) -> impl Iterator<Item = usize> + 'a {
    let i = groups.info[j as usize];
    (i[1] as usize..(i[1] + i[2]) as usize)
        .filter(move |e| batch.contains(&((groups.entries[*e] & IMAGE_BITS) as usize)))
}

/// `set(row, k)` on the row of `rows` at each of `places` (ascending), the k-th, in parallel by
/// chunks of the rows.
fn scatter<T: Send>(rows: &mut [T], places: &[u32], set: impl Fn(&mut T, usize) + Sync) {
    rows.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
        let start = c * CHUNK;
        let a = places.partition_point(|j| (*j as usize) < start);
        let b = places.partition_point(|j| (*j as usize) < start + out.len());
        for (k, j) in (a..b).zip(&places[a..b]) {
            set(&mut out[*j as usize - start], k);
        }
    });
}

/// The parts of a batch's groups, each with `counts` entries of the batch, that one upload of
/// the support holds: each of its buffers within `bytes` (one group at least).
fn support_parts(counts: &[u32], bytes: u64) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let (mut start, mut n, mut entries) = (0, 0u64, 0u64);
    for (k, c) in counts.iter().enumerate() {
        let c = u64::from(*c);
        if n > 0 && (16 * (n + 2) > bytes || 4 * (entries + c) > bytes) {
            parts.push(start..k);
            (start, n, entries) = (k, 0, 0);
        }
        n += 1;
        entries += c;
    }
    if n > 0 {
        parts.push(start..counts.len());
    }
    parts
}

/// Step 3: the support needs no slab, as it reads only each group's own images. For each batch
/// of maps, the groups that name an image of the batch go up with only their entries of the
/// batch (each entry goes up once in all), as a slab of one group a node with its node, group and
/// entry places rewritten to the part's (bases 0: the WGSL is the slab's) and a count from 0, in
/// parts within [`Sizes::slab_bytes`]; the host adds the counts that come back and takes the
/// flags. Slabs on the device for every batch passed the room of a gopro-415 tile and went up and
/// back for each batch (pxc-oii8). The count is an integer sum over the batches, so the bytes do
/// not depend on the batches or the parts.
fn support_step<S: FusionSource + Sync>(
    ctx: &Ctx<'_>,
    source: &S,
    dp: &DepthParams,
    nodes: &Nodes,
    groups: &mut Groups,
    report: &mut Report,
) -> Result<u32, GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    let runner = ctx.runner;
    let pipeline = runner.pipeline("fusion.support", &POINTS_MODULE, "support")?;
    let pass = pass_buffer(runner)?;
    let index = ImageGroups::new(source.images(), groups);
    let used: Vec<bool> = index.start.windows(2).map(|w| w[1] > w[0]).collect();
    // One view per image (the MVP's): the owner view is that view. Each map is packed for the
    // device on the thread that read it, beside the batches that run; a batch only joins them
    // (packing a batch's maps was most of the step on gopro-415, pxc-oii8).
    let load = |i: usize| -> Result<Option<(DepthView, PackedMaps)>, GpuFuseError<S::Error>> {
        cancelled(source)?;
        let mut views = source.views(i).map_err(FuseError::Source)?;
        if views.len() > 1 {
            return Err(GpuError::TooLarge(format!("{KERNEL}: image {i} has {} views", views.len())).into());
        }
        let Some(map) = views.pop() else { return Ok(None) };
        let _pack = tracing::info_span!("support.pack").entered();
        Ok(Some((map.view, PackedMaps::of_sample(&map)?)))
    };
    let side = |m: &Option<(DepthView, PackedMaps)>| m.as_ref().map_or((1, 1), |m| (m.0.width, m.0.height));
    let max_layers = runner.limits().max_texture_array_layers as usize;
    let threads = rayon::current_num_threads();
    in_batches(&used, threads, load, side, 9, ctx.sizes.batch_bytes, max_layers, |batch, maps| {
        let (views, packed): (Vec<Option<DepthView>>, Vec<Option<PackedMaps>>) =
            maps.into_iter().map(|m| m.flatten().unzip()).unzip();
        let batch_bytes: u64 =
            9 * views.iter().flatten().map(|v| v.pixels() as u64).max().unwrap_or(1) * views.len() as u64;
        // The maps go to staging (a copy) on a thread of their own while this one finds the batch's
        // groups and their entries of the batch: the pool's threads are reading the next maps, so
        // a join in the pool ran the two one after the other.
        let shared: &Groups = groups;
        let (set, (touched, counts)) = std::thread::scope(|scope| {
            let maps = scope.spawn(|| {
                let _maps = tracing::info_span!("support.maps").entered();
                MapSet::of_packed(runner, PackedMaps::join(packed)?, dp)
            });
            let _groups = tracing::info_span!("support.groups").entered();
            let touched = index.of(&batch);
            let counts: Vec<u32> = touched
                .par_iter()
                .with_min_len(CHUNK)
                .map(|j| batch_entries(shared, *j, &batch).count() as u32)
                .collect();
            (maps.join(), (touched, counts))
        });
        let set = set
            .map_err(|_| GpuError::Kernel(format!("{KERNEL}: the thread that stages the maps panicked")))??;
        let group1 = set.bind(runner, &pipeline)?;
        let mut xf = Words::default();
        for v in &views {
            match v {
                Some(v) => frame(&mut xf, ctx.lattice, &v.pose, ctx.origin),
                None => {
                    xf.f(&[0.0; 24]);
                }
            }
        }
        let xf = storage(runner, "fusion.support.frames", &xf.0)?;
        for part in support_parts(&counts, ctx.sizes.slab_bytes) {
            let up_span = tracing::info_span!("support.up", groups = part.len()).entered();
            let (g, c) = (&touched[part.clone()], &counts[part]);
            let mut first = Vec::with_capacity(g.len() + 1);
            let mut at = 0u32;
            for n in c {
                first.push(at);
                at += n;
            }
            first.push(at);
            // Node row k for group k (its key), then a row of the ends.
            let rows: Vec<[u32; 4]> = (0..g.len() + 1)
                .into_par_iter()
                .with_min_len(CHUNK)
                .map(|k| match g.get(k) {
                    Some(j) => {
                        let [x, y] = device_key(nodes.coords[groups.info[*j as usize][0] as usize]);
                        [x, y, k as u32, first[k]]
                    }
                    None => [u32::MAX, u32::MAX, k as u32, first[k]],
                })
                .collect();
            let info: Vec<[u32; 4]> = (0..g.len())
                .into_par_iter()
                .with_min_len(CHUNK)
                .map(|k| [k as u32, first[k], c[k], 0])
                .collect();
            let rows_of = |t: &[[f32; 4]]| -> Vec<[f32; 4]> {
                g.par_iter().with_min_len(CHUNK).map(|j| t[*j as usize]).collect()
            };
            let places: Vec<u32> = g
                .par_iter()
                .with_min_len(CHUNK)
                .flat_map_iter(|j| batch_entries(groups, *j, &batch).map(|e| e as u32))
                .collect();
            let entries: Vec<u32> =
                places.par_iter().with_min_len(CHUNK).map(|e| groups.entries[*e as usize]).collect();
            let params = ctx.uniform.bytes([0, g.len() as u32], [0; 4], ctx.origin);
            let params = uniform(runner, "fusion.support.params", &params)?;
            let node_buf = storage(runner, "fusion.support.nodes", &rows)?;
            let pos = storage(runner, "fusion.support.pos", &rows_of(&groups.pos))?;
            let normal = storage(runner, "fusion.support.normal", &rows_of(&groups.normal))?;
            let info_buf = storage(runner, "fusion.support.info", &info)?;
            let entry_buf = storage(runner, "fusion.support.entries", &entries)?;
            drop((rows, info, entries));
            drop(up_span);
            report.device_bytes(
                [&node_buf, &pos, &normal, &info_buf, &entry_buf].iter().map(|b| b.len()).sum::<u64>()
                    + batch_bytes,
            );
            let group0 = bind_group(
                runner,
                "fusion.support",
                &pipeline,
                0,
                &[
                    (0, params.binding()),
                    (1, pass.binding()),
                    (4, node_buf.binding()),
                    (7, pos.binding()),
                    (8, normal.binding()),
                    (9, info_buf.binding()),
                    (10, entry_buf.binding()),
                    (11, xf.binding()),
                ],
            )?;
            let turn = ctx.device()?;
            let passes_span = tracing::info_span!("support.passes", groups = g.len()).entered();
            report.stats = report.stats
                + passes(
                    ctx,
                    "fusion.support",
                    &pipeline,
                    &[&group0, &group1],
                    &pass,
                    0..g.len(),
                    batch.clone(),
                )?;
            drop(passes_span);
            let _down = tracing::info_span!("support.down").entered();
            let got = runner.download_all(&[&info_buf, &entry_buf])?;
            drop(turn);
            let (got_info, got_entries) = (got[0].as_chunks::<16>().0, got[1].as_chunks::<4>().0);
            if got_info.len() < g.len() || got_entries.len() < places.len() {
                return Err(GpuError::Kernel(format!("{KERNEL}: the support downloaded another size")).into());
            }
            // The supports of the batch add to the group's count; an entry is in one batch only.
            scatter(&mut groups.info, g, |i, k| {
                let r = &got_info[k];
                i[3] += u32::from_le_bytes([r[12], r[13], r[14], r[15]]);
            });
            scatter(&mut groups.entries, &places, |e, k| *e = u32::from_le_bytes(got_entries[k]));
        }
        Ok(())
    })
}

// ---- step 4: fusion.thin ------------------------------------------------------------------------

/// The thinning rounds of the slab `s` on the device, on the final support ([`Slab`]).
fn thin_slab(
    ctx: &Ctx<'_>,
    s: usize,
    groups: &mut Groups,
    resident: &mut Resident<'_>,
    report: &mut Report,
) -> Result<(), GpuError> {
    let runner = ctx.runner;
    let pass = pass_buffer(runner)?;
    let rounds: Vec<Vec<Range<usize>>> = (0..ctx.params.thin_rounds as usize)
        .map(|r| resident.items(s, groups, |slab| &slab.rounds[r]))
        .collect();
    // The slab's entry may bring another back and its rounds run on the device: one turn.
    let _turn = ctx.device()?;
    resident.enter(s, groups, WRITES_MARKS)?;
    resident.refresh_below(s, groups)?;
    let pipeline = runner.pipeline("fusion.thin_round", &POINTS_MODULE, "thin_round")?;
    for (r, items) in rounds.into_iter().enumerate() {
        let b = resident.enter(s, groups, WRITES_MARKS)?;
        report.device_bytes(b.bytes());
        let bind = bind_group(
            runner,
            "fusion.thin",
            &pipeline,
            0,
            &[
                (0, b.params.binding()),
                (1, pass.binding()),
                (4, b.nodes.binding()),
                (7, b.pos.binding()),
                (8, b.normal.binding()),
                (9, b.info.binding()),
                (12, b.marks.binding()),
            ],
        )?;
        // The round goes in the pass's batch word (points.wgsl, `thin_round`).
        let round = r + 1..r + 1;
        report.stats =
            report.stats + passes_over(ctx, "fusion.thin", &pipeline, &[&bind], &pass, &items, &round)?;
    }
    Ok(())
}

// ---- step 5: fusion.colour ----------------------------------------------------------------------

/// What the colour step reads of a photo.
#[derive(Clone, Copy, Debug)]
enum PhotoPart {
    /// The whole photo: not used, or a source that cannot tell its camera before reading it.
    Whole,
    /// The pixels the groups that name it fall in.
    Window(Window),
    /// None: its groups fall outside its raster.
    Nothing,
}

/// The pixels a bilinear read may take around a position, beyond those of the position in
/// `f64`: the device projects in `f32`.
const WINDOW_MARGIN: u32 = 2;

/// The part of each used photo that the kept groups naming it project into: the positions in
/// `f64` from the same node and offset as the device's, grown by [`WINDOW_MARGIN`]. A group seen
/// from behind its normal or out of the lens's valid field is read by no photo and adds nothing.
fn photo_windows<S: FusionSource + Sync>(
    lattice: &Lattice,
    source: &S,
    node_coords: &[[u32; 3]],
    groups: &Groups,
    used: &[bool],
) -> Result<Vec<PhotoPart>, GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    let frames: Vec<Option<ColourFrame>> = used
        .par_iter()
        .enumerate()
        .map(|(i, u)| if *u { source.colour_frame(i) } else { Ok(None) })
        .collect::<Result<_, _>>()
        .map_err(FuseError::Source)?;
    if frames.iter().all(Option::is_none) {
        return Ok(vec![PhotoPart::Whole; used.len()]);
    }
    let n = used.len();
    let add = |mut b: Vec<WindowBounds>, j: usize| {
        let info = groups.info[j];
        let [nx, ny, nz] = node_coords[info[0] as usize];
        let off = groups.pos[j];
        let g = Vector3::new(
            f64::from(nx) + f64::from(off[0]),
            f64::from(ny) + f64::from(off[1]),
            f64::from(nz) + f64::from(off[2]),
        );
        let x = lattice.to_internal(&g);
        let m = groups.normal[j];
        let normal =
            lattice.dir_to_internal(&Vector3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2])));
        for e in &groups.entries[info[1] as usize..(info[1] + info[2]) as usize] {
            let image = (e & IMAGE_BITS) as usize;
            let Some(f) = frames.get(image).and_then(Option::as_ref) else { continue };
            if e & SUPPORTED == 0 || groups.marks[j][1] == 0 {
                continue;
            }
            // The device's facing test in `f32`: only a clear back face is left out here.
            if normal.dot(&(f.pose.centre() - x)) < -1e-3 * (f.pose.centre() - x).norm() {
                continue;
            }
            if let Some(p) = f.camera.project(&f.pose.scene_to_camera(&x)).valid_pixel() {
                b[image].add(&p);
            }
        }
        b
    };
    let join =
        |a: Vec<WindowBounds>, b: Vec<WindowBounds>| a.into_iter().zip(b).map(|(a, b)| a.join(b)).collect();
    let bounds: Vec<WindowBounds> = (0..groups.info.len())
        .into_par_iter()
        .with_min_len(CHUNK)
        .fold(|| vec![WindowBounds::default(); n], add)
        .reduce(|| vec![WindowBounds::default(); n], join);
    Ok(frames
        .iter()
        .zip(&bounds)
        .map(|(f, b)| match f {
            None => PhotoPart::Whole,
            Some(f) => {
                b.window(f.width, f.height, WINDOW_MARGIN).map_or(PhotoPart::Nothing, PhotoPart::Window)
            }
        })
        .collect())
}

fn colour_step<S: FusionSource + Sync>(
    ctx: &Ctx<'_>,
    source: &S,
    node_coords: &[[u32; 3]],
    groups: &mut Groups,
    resident: &mut Resident<'_>,
    report: &mut Report,
) -> Result<u32, GpuFuseError<S::Error>>
where
    S::Error: Send,
{
    let runner = ctx.runner;
    let pipeline = runner.pipeline("fusion.colour", &POINTS_MODULE, "colour")?;
    let pass = pass_buffer(runner)?;
    // The photos to load: those of the supported entries of kept groups (from steps 3 and 4).
    let mut used = used_images(source.images(), groups, |e, j| e & SUPPORTED != 0 && groups.marks[j][1] != 0);
    // Of each, only the part its groups fall in, where the source can tell its camera first.
    let windows = photo_windows(ctx.lattice, source, node_coords, groups, &used)?;
    for (u, w) in used.iter_mut().zip(&windows) {
        *u &= !matches!(w, PhotoPart::Nothing);
    }
    let load = |i: usize| -> Result<ColourImage, GpuFuseError<S::Error>> {
        cancelled(source)?;
        Ok(match windows[i] {
            PhotoPart::Window(w) => source.colour_in(i, w),
            _ => source.colour(i),
        }
        .map_err(FuseError::Source)?)
    };
    let side = |c: &ColourImage| (c.window.width(), c.window.height());
    let max_layers = runner.limits().max_texture_array_layers as usize;
    let threads = rayon::current_num_threads();
    in_batches(&used, threads, load, side, 16, ctx.sizes.photo_bytes, max_layers, |batch, photos| {
        let sizes: Vec<(u32, u32)> = photos.iter().map(|p| p.as_ref().map_or((1, 1), side)).collect();
        // Staged without the device: the copies run with the batch's first pass, in its turn.
        let (_texture, view) = runner.stage_texture_array(
            "fusion.colour.photos",
            wgpu::TextureFormat::Rgba32Uint,
            &sizes,
            |z| photos[z].as_ref().map(|p| rgba_texels(&p.rgb)),
        )?;
        let largest = sizes.iter().map(|s| u64::from(s.0)).max().unwrap_or(1)
            * sizes.iter().map(|s| u64::from(s.1)).max().unwrap_or(1);
        let batch_bytes = 16 * largest * sizes.len() as u64;
        let mut w = Words::default();
        for (z, p) in photos.iter().enumerate() {
            match p {
                Some(p) => {
                    frame(&mut w, ctx.lattice, &p.pose, ctx.origin);
                    let t = p.camera.terms();
                    let pp = p.camera.principal_point();
                    let (cw, ch) = p.camera.size();
                    let r = p.camera.valid_radius();
                    w.f(&[t.f + t.b1, t.b2, t.f, r * r]);
                    w.f(&[pp.x, pp.y, f64::from(cw), f64::from(ch)]);
                    w.f(&[t.k1, t.k2, t.k3, t.k4]).f(&[t.p1, t.p2, t.p3, t.p4]);
                    w.u(&[z as u32, p.width, p.height, 0]);
                    let c = &p.window;
                    w.u(&[c.x0, c.y0, c.width(), c.height()]);
                }
                None => {
                    w.f(&[0.0; 40]).u(&[z as u32, 1, 1, 0]).u(&[0, 0, 1, 1]);
                }
            }
        }
        let photo_buf = storage(runner, "fusion.colour.photos", &w.0)?;
        let _turn = ctx.device()?;
        for s in 0..resident.slabs.len() {
            let items = resident.items(s, groups, |slab| std::slice::from_ref(&slab.core));
            let b = resident.enter(s, groups, WRITES_SUMS)?;
            report.device_bytes(b.bytes() + batch_bytes);
            let bind = bind_group(
                runner,
                "fusion.colour",
                &pipeline,
                0,
                &[
                    (0, b.params.binding()),
                    (1, pass.binding()),
                    (4, b.nodes.binding()),
                    (7, b.pos.binding()),
                    (8, b.normal.binding()),
                    (9, b.info.binding()),
                    (10, b.entries.binding()),
                    (12, b.marks.binding()),
                    (13, photo_buf.binding()),
                    (14, b.sums.binding()),
                    (15, wgpu::BindingResource::TextureView(&view)),
                ],
            )?;
            report.stats =
                report.stats + passes_over(ctx, "fusion.colour", &pipeline, &[&bind], &pass, &items, &batch)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
