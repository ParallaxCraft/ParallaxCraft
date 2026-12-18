//! How C6 splits its work so that a set of any size fits the machine (dense §5.11, M4-04): the
//! second depth filter in batches of images (`c06.prepare`), the fusion in tiles of the lattice
//! (`c06.fuse`). Both are scheduling only: a tile gives the points of one fusion of the whole
//! lattice at its own nodes ([`parallaxcraft_fusion::lattice::Tile`]), a batch the maps of one
//! re-filter of every map, so the product does not depend on the machine but for the order of
//! its points (the tiles' points follow each other in tile order, each in node order; one tile:
//! the order of one fusion).

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_fusion::cloud::{BlockCount, CubeSketch, blocks_of};
use parallaxcraft_fusion::lattice::{HALO, Lattice, Tile};
use parallaxcraft_fusion::refilter::{Round, Window, parts};

use crate::sizing::{Room, Unit};

/// The memory of the re-filter for each pixel of a map it holds (what drawing and the conflict
/// test read: depth, weight, facing triangles), and in addition for each pixel of a map it
/// filters (normal, fill mark, what the image sees; its clean map and the bytes of its
/// container).
pub const HELD_BYTES_PER_PIXEL: u64 = 9;
pub const OWN_BYTES_PER_PIXEL: u64 = 9 + 24;
/// The memory of the transient work of the re-filter, per pixel of a map: a neighbour drawn into
/// a reference on the CPU (depth and weight), and a map being read with its coarser levels and
/// made into a layer.
pub const DRAWN_BYTES_PER_PIXEL: u64 = 8;
pub const READ_BYTES_PER_PIXEL: u64 = 40;
/// The host bytes of the layers on their way to the device, at most, on the GPU path.
pub const UPLOAD_BYTES: u64 = 256 << 20;
/// The memory of a sample map for each pixel of its window (point, normal, radius, spread,
/// links), and of the map it is made from: what the re-filter holds of a map read without its
/// clean map (the fusion's own maps: [`FuseShape`]).
pub const SAMPLE_MAP_BYTES_PER_PIXEL: u64 = 90;

/// The blocks of the census along the longest axis of the lattice: the grain of the tiles.
pub const BLOCKS_PER_AXIS: u64 = 256;

/// The cubes a side of a census block of a lattice: at least [`HALO`] + 1, so the cube layers a
/// tile reads beside its blocks lie in the blocks next to them ([`BlockCount`]).
pub fn block_size(lattice: &Lattice) -> u64 {
    lattice.cubes.iter().max().copied().unwrap_or(1).div_ceil(BLOCKS_PER_AXIS).max(HALO + 1)
}

/// A census block as a stage output stores it: its key, its samples, those of its `low` and its
/// `high` layers along each axis, and the sketch of its cubes ([`BlockCount`]) in two halves of 32
/// bits (a JSON number holds 53).
pub type StoredBlock = [u64; 10];

/// A census block in its stored form.
pub fn stored(key: u64, n: &BlockCount) -> StoredBlock {
    let [lo, hi] = [n.cubes.0 & 0xffff_ffff, n.cubes.0 >> 32];
    [key, n.samples, n.low[0], n.low[1], n.low[2], n.high[0], n.high[1], n.high[2], lo, hi]
}

/// A stored census block: its key and its counts.
pub fn from_stored(b: &StoredBlock) -> (u64, BlockCount) {
    let n = BlockCount {
        samples: b[1],
        low: [b[2], b[3], b[4]],
        high: [b[5], b[6], b[7]],
        cubes: CubeSketch((b[8] & 0xffff_ffff) | (b[9] << 32)),
    };
    (b[0], n)
}

/// The tasks of the stage that its plan sizes to run side by side on a node (the `lanes`
/// control sets others). The re-filter batches and the fusion tiles each alternate a CPU part
/// (reads, layers, grouping, refinement, colour, encoding) and a GPU part, and the device goes to
/// one task at a time (plans/speed.md §S3 "Who holds the GPU when"): with two in flight one's CPU
/// part could run while the other holds the device. One, measured (pxc-lvwt) after the batches
/// and the tiles took the device only for their passes (pxc-x989, pxc-po40): a lane is a part of
/// the node, so two lanes halve each task's slots, memory and GPU memory. Where one lane plans
/// one task (box-s1 of gopro-415 at 80 GiB / 20 GiB GPU; phone-28 at the default node) that task
/// only loses threads: C6 64 s against 73-78 s on box-s1. Where the GPU memory splits the
/// batches (box-s1 at 4 GiB GPU; phone-28 at 12 GiB / 4 GiB), two lanes make twice the smaller
/// batches, which run side by side no faster than half as many one at a time, and a fuse tile in
/// half the GPU memory takes 80-87 s against 33 s: C6 75-78 s at one lane, 79-135 s at two in
/// any mix of prepare and fuse lanes.
pub const LANES: u64 = 1;

/// The part of the node that one task of the stage plans for, of `lanes` side by side
/// (plans/fv/jobs.md §4.3 "Memory bound", §4.7): a share of its memory, of its CPU slots (at least
/// one) and of its GPU memory ([`Room::of`]). Never the size of the machine that plans.
pub fn part(node: &parallaxcraft_types::Resources, lanes: u64) -> parallaxcraft_types::Resources {
    let lanes = lanes.max(1);
    let room = Room::of(node, lanes);
    parallaxcraft_types::Resources {
        cpu: room.cpu,
        memory: node.memory / lanes,
        gpu_memory: room.gpu_memory,
        ..*node
    }
}

/// The memory one task may plan for in a part of the node ([`part`]; the plan task: the whole
/// node, the worker's budget, which the user can lower) less an eighth for what the estimate
/// misses: the room of [`Room::of`].
pub fn task_budget(node: &parallaxcraft_types::Resources) -> u64 {
    Room::of(node, 1).memory
}

/// The images a task reads at once (each `bytes` while it is read), so that they take at most a
/// quarter of `room`: at least one, at most `threads` ([`Room::at_once`]).
pub fn reads_at_once(room: u64, bytes: u64, threads: u64) -> u64 {
    Room { memory: room, cpu: 1, gpu_memory: 0 }.at_once(bytes, threads)
}

/// The threads of a task whose threads each hold one image at a time, image `i` taking
/// `bytes[i]`: as many as the largest images held together fit in `share`, at least one, at
/// most `threads`. Returns the threads and the bytes they hold at most.
pub fn threads_within(share: u64, mut bytes: Vec<u64>, threads: u64) -> (u64, u64) {
    bytes.sort_unstable_by(|a, b| b.cmp(a));
    let (mut n, mut held) = (0u64, 0u64);
    for b in bytes.into_iter().take(threads.max(1) as usize) {
        if n > 0 && held + b > share {
            break;
        }
        (n, held) = (n + 1, held + b);
    }
    (n.max(1), held)
}

/// The memory a fusion thread holds for the colour of one image: its photo decoded (for each
/// pixel of the photo) and in linear light at the level (for each pixel of the level).
pub const PHOTO_BYTES_PER_PIXEL: u64 = 4;
pub const LINEAR_BYTES_PER_PIXEL: u64 = 12;

/// The device bytes of a map texel (the support step) and of a photo texel (the colour step) on
/// the GPU path of the fusion.
pub const MAP_TEXEL_BYTES: u64 = 9;
pub const PHOTO_TEXEL_BYTES: u64 = 16;
/// The buffers of a slab of the GPU path, each within the slab size.
pub const SLAB_BUFFERS: u64 = 7;

/// How a fuse task on the GPU cuts its work ([`parallaxcraft_fusion::gpu::Sizes`]), from the
/// node's GPU-memory budget and the host room the task has: the device bytes of a batch and of a
/// slab buffer, and the GPU memory the task declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSizes {
    pub batch_bytes: u64,
    pub photo_bytes: u64,
    pub slab_bytes: u64,
    pub gpu_memory: u64,
}

/// The GPU sizes of a fuse task of `threads` threads: half the node's GPU memory for the task, a
/// quarter of that for a batch of maps or of photos and a quarter for a slab buffer's share of a
/// slab; the slabs that stay on the device between batches take half the task (the task sets
/// that from its GPU memory), the last quarter is for the tables and what the estimate misses.
/// A batch of maps holds at most half `threads` layers of `view_pixels` (pxc-g5f7; the support
/// step holds a few batches on the host, [`FuseShape::steps`]), and a batch of photos, whose host part follows its
/// device bytes, at most an eighth of `room`. `None` for a node without a GPU.
pub fn gpu_sizes(
    node: &parallaxcraft_types::Resources,
    room: u64,
    threads: u64,
    view_pixels: u64,
) -> Option<GpuSizes> {
    if node.gpu_memory == 0 {
        return None;
    }
    let task = node.gpu_memory / 2;
    let layers = MAP_TEXEL_BYTES * view_pixels.max(1) * (threads / 2).max(1);
    let batch_bytes = (task / 4).min(layers).max(1 << 20);
    let photo_bytes = (task / 4).min(room / 8 * PHOTO_HOST_DEN / PHOTO_HOST_NUM).max(1 << 20);
    let slab_bytes = (task / 4 / SLAB_BUFFERS).max(1 << 20);
    Some(GpuSizes { batch_bytes, photo_bytes, slab_bytes, gpu_memory: task })
}

/// What a fuse task's memory follows beside the samples it reads ([`FuseShape::steps`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuseShape {
    /// The threads that read the maps.
    pub threads: u64,
    /// The pixels of the largest view: a layer of a batch of maps on the device, what an image
    /// saw for the see-through vote.
    pub view_pixels: u64,
    /// The GPU sizes; None on the CPU.
    pub gpu: Option<GpuSizes>,
}

// The memory of a fuse task, by step, fitted on 34 gopro-415 tiles replayed each alone in a fresh
// runner at nodes of 12 GiB (4 to 7 threads), 37.2 GiB (15 to 20) and a 117 GiB node's sizes
// (32 threads), with the runner's high-water mark at the end of each step (pxc-g5f7, kit
// /data/pxc-bench/g5f7-kit; pxc-ora2, kit /data/pxc-bench/ora2-kit): the runner's peak is that of
// its largest step, not their sum. A step holds what it makes of the samples it reads, and the maps it reads at once, each over
// the tile's footprint in its image (consecutive images in the fusion's order, a wave of a map a
// thread). Per step: bytes a sample read, the maps, photos or views it holds, and what the
// least-squares fit missed at most on those tiles. The groups a sample (0.14 to 1.52 on those
// tiles) are not known before the fusion; they follow the cubes with samples (4.5 to 9.3 groups a
// cube, more where a cube holds more samples), which the census estimates (pxc-ora2,
// [`CubeSketch`]): a step holds bytes a sample read and bytes a cube.

/// The steps of the fusion whose peaks the declaration follows: gathering the samples, grouping
/// them, the support vote (the GPU's batches of maps), the colour (its batches of photos), and the
/// refine of the points.
pub const FUSE_STEPS: usize = 5;
/// The bytes of a step for each sample read and for each cube with samples it reads (its groups
/// and points), fitted on the census estimates of 34 replayed tiles (pxc-ora2, kit
/// /data/pxc-bench/ora2-kit, fit8.py).
pub const STEP_BYTES_PER_SAMPLE: [u64; FUSE_STEPS] = [31, 48, 83, 42, 24];
pub const STEP_BYTES_PER_CUBE: [u64; FUSE_STEPS] = [32, 388, 372, 565, 192];
/// What each step holds whatever the samples beside the maps and photos: the most the fit missed.
pub const STEP_SLACK: [u64; FUSE_STEPS] = [448 << 20, 704 << 20, 1600 << 20, 2 << 30, 1536 << 20];
/// The gathering holds a wave of maps, a map a thread, for each pixel of its footprint; the
/// grouping what the allocator keeps of them.
pub const GATHER_MAP_BYTES_PER_PIXEL: u64 = 66;
pub const GROUP_MAP_BYTES_PER_PIXEL: u64 = 17;
/// The CPU support holds two waves of maps, a map a thread, for each pixel of their footprints.
pub const SUPPORT_MAP_BYTES_PER_PIXEL: u64 = 52;
/// The GPU support holds its maps packed (9 bytes a pixel, pxc-oii8) in batches of
/// [`GpuSizes::batch_bytes`], each laid out at its largest map, and reads the next wave of them
/// until it holds a batch's bytes (pxc-fftv): the batches that run, the one being formed, the wave
/// being read and the staging of a batch, whatever the tile's footprints. Bytes held for each
/// byte of a batch; and, for each pixel of a wave of footprints (a map a thread), a map as its
/// reader reads and packs it. Fitted on 15 gopro-415 tiles (6.7 to 25.8 M samples) replayed with
/// the GPU sizes and threads of nodes of 8, 12, 37.2 and 117 GiB, the step's high-water mark
/// against `5·batch + 48·wave` with the per-sample and per-cube bytes above: at most 0.89 of it
/// (pxc-q6n9, kit /data/pxc-bench/q6n9-kit; the former `52·(2·max(T, L) + L)` footprints were 0.45
/// to 1.40 on them: past its declaration where a 117 GiB node's batches outgrew the footprints).
pub const SUPPORT_GPU_BATCHES: u64 = 5;
pub const SUPPORT_GPU_READ_BYTES_PER_PIXEL: u64 = 48;
/// The colour holds its photo batches: host bytes `PHOTO_HOST_NUM / PHOTO_HOST_DEN` of the
/// device's (the decoded parts, in linear light, and as texels).
pub const PHOTO_HOST_NUM: u64 = 8;
pub const PHOTO_HOST_DEN: u64 = 5;
/// The refine holds a wave of maps over their footprints, and what each thread's image saw over
/// its whole view.
pub const REFINE_MAP_BYTES_PER_PIXEL: u64 = 31;
pub const SEEN_BYTES_PER_PIXEL: u64 = 32;

/// The most pixels `n` consecutive footprints hold together.
fn consecutive(footprints: &[u64], n: u64) -> u64 {
    let n = usize::try_from(n).unwrap_or(usize::MAX).clamp(1, footprints.len().max(1));
    footprints.windows(n).map(|w| w.iter().sum::<u64>()).max().unwrap_or_else(|| footprints.iter().sum())
}

impl FuseShape {
    /// What each step of a tile holds beside the [`STEP_BYTES_PER_SAMPLE`] of the samples it
    /// reads, from its footprints in the images that see it, in the fusion's image order.
    pub fn steps(&self, footprints: &[u64]) -> [u64; FUSE_STEPS] {
        let threads = self.threads.max(1);
        let wave = consecutive(footprints, threads);
        let (support, colour) = match self.gpu {
            Some(g) => (
                SUPPORT_GPU_BATCHES * g.batch_bytes + SUPPORT_GPU_READ_BYTES_PER_PIXEL * wave,
                g.photo_bytes * PHOTO_HOST_NUM / PHOTO_HOST_DEN,
            ),
            // The CPU kernel holds a wave of maps, and a photo a thread.
            None => (
                SUPPORT_MAP_BYTES_PER_PIXEL * consecutive(footprints, 2 * threads),
                threads * LINEAR_BYTES_PER_PIXEL * self.view_pixels,
            ),
        };
        let refine = REFINE_MAP_BYTES_PER_PIXEL * wave + SEEN_BYTES_PER_PIXEL * threads * self.view_pixels;
        let held =
            [GATHER_MAP_BYTES_PER_PIXEL * wave, GROUP_MAP_BYTES_PER_PIXEL * wave, support, colour, refine];
        std::array::from_fn(|k| held[k] + STEP_SLACK[k])
    }
}

/// The threads of a task that takes every CPU slot of its part of the node: its CPU budget, at
/// most the threads this process runs.
pub fn threads(node: &parallaxcraft_types::Resources) -> u64 {
    let here = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
    u64::from(node.cpu).clamp(1, here)
}

/// What the re-filter reads of a layer's neighbours, by block row of its raster
/// ([`parts::row_parts`]): its block side and columns, and for each block row the box of each
/// neighbour of its list (None: nothing).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowParts {
    pub side: u32,
    pub cols: u32,
    pub rows: Vec<Vec<Option<Window>>>,
}

/// What each block of a layer reads of each of its neighbours ([`parts::cell_parts`]).
pub type CellParts = Vec<Vec<Option<Window>>>;

/// The [`CellParts`] of a layer, made when a batch needs them.
pub type Cells<'a> = &'a dyn Fn(usize) -> CellParts;

/// Whether the GPU holds a round in one batch of its kernel: the layers of the batch, the layers
/// the round decides, and the box of each other layer it holds
/// ([`parallaxcraft_fusion::refilter::gpu::round_fits`]).
pub type Device<'a> = &'a dyn Fn(&[usize], &[usize], &BTreeMap<usize, Window>) -> bool;

/// A batch of the re-filter: its images, its rounds (each unit a layer as its index among the
/// batch's layers in layer order, with a rectangle of its whole raster), and the bytes its own
/// layers and its largest round hold.
pub type Batch = (Vec<usize>, Vec<Round>, u64);

/// The batches of the re-filter (pxc-j87w): groups of images in order, each run in rounds that
/// decide a strip of block rows of each of its layers (the same share of each layer's rows). A
/// batch holds its own layers whole through the rounds, `own_bytes` and `held_bytes` for each of
/// their pixels (`own_pixels[l]`), and in each round of each other layer the part that the strips
/// read ([`RowParts`] of each layer, `neighbours[l]` its list), `held_bytes` a pixel; a round takes
/// as many block rows as fit `budget` (and the GPU's batch, `device`), all of them where they fit.
/// A block row of an image alone that does not fit is cut into tiles of its blocks' columns that
/// do ([`Cells`]; at least one block a tile). An image joins the batch before it when the batch
/// still fits in strips and then reads no more maps in its rounds than the two apart (each round
/// reads the maps of its parts again). `layers[i]` are the layers of image `i`.
pub fn batches(
    layers: &[Vec<usize>],
    (neighbours, parts, cells): (&[Vec<u32>], &[RowParts], Cells<'_>),
    own_pixels: &[u64],
    (held_bytes, own_bytes): (u64, u64),
    (budget, device): (u64, Option<Device<'_>>),
) -> Vec<Batch> {
    type Boxes = BTreeMap<usize, Window>;
    let held = |boxes: &Boxes, wanted: &BTreeSet<usize>| -> u64 {
        boxes.iter().filter(|(j, _)| !wanted.contains(j)).map(|(_, w)| w.pixels()).sum::<u64>() * held_bytes
    };
    let own = |wanted: &BTreeSet<usize>| -> u64 {
        wanted.iter().map(|l| own_pixels.get(*l).copied().unwrap_or(0) * (own_bytes + held_bytes)).sum()
    };
    let join = |boxes: &mut Boxes, list: &[u32], read: Vec<Option<Window>>| {
        for (j, part) in list.iter().zip(read) {
            if let Some(part) = part {
                boxes.entry(*j as usize).and_modify(|w| *w = w.join(&part)).or_insert(part);
            }
        }
    };
    // What layer `k`'s block rows `rows` read, joined into `boxes`.
    let add = |boxes: &mut Boxes, k: usize, rows: std::ops::Range<usize>| {
        if let (Some(list), Some(p)) = (neighbours.get(k), parts.get(k)) {
            join(boxes, list, parts::strip(&p.rows, rows));
        }
    };
    let made: std::cell::RefCell<BTreeMap<usize, std::rc::Rc<CellParts>>> = Default::default();
    let cells_of =
        |k: usize| std::rc::Rc::clone(made.borrow_mut().entry(k).or_insert_with(|| cells(k).into()));
    let block_rows = |k: usize| parts.get(k).map_or(0, |p| p.rows.len());
    let block_cols = |k: usize| parts.get(k).map_or(0, |p| p.cols as usize);
    let side = |k: usize| parts.get(k).map_or(0, |p| p.side as usize);
    // The rounds of the layers `ls` (ascending), with the bytes of the batch, the maps its rounds
    // read and whether each round fits; `alone`: an image's, whose block rows may be cut into
    // tiles. Steps of the share of a layer's rows (and columns): the block rows (columns) of the
    // layer with the most.
    let plan = |ls: &[usize], alone: bool| -> (Vec<Round>, u64, usize, bool) {
        let wanted: BTreeSet<usize> = ls.iter().copied().collect();
        let base = own(&wanted);
        let steps = ls.iter().map(|k| block_rows(*k)).max().unwrap_or(0).max(1);
        let row_at = |k: usize, step: usize| block_rows(k) * step / steps;
        let col_steps = ls.iter().map(|k| block_cols(*k)).max().unwrap_or(0).max(1);
        let col_at = |k: usize, step: usize| block_cols(k) * step / col_steps;
        // The row or column of blocks `b` of `n` as one of the raster: the last to its end.
        let edge = |b: usize, n: usize, side: usize| if b >= n { usize::MAX } else { b * side };
        // The rows of each layer from step `from` to step `to` into `boxes`.
        let grow = |boxes: &mut Boxes, from: usize, to: usize| {
            for k in ls {
                let (r0, r1) = (row_at(*k, from), row_at(*k, to));
                if r0 < r1 {
                    add(boxes, *k, r0..r1);
                }
            }
        };
        // The blocks of row step `a` and column steps `from` to `to` into `boxes`.
        let grow_cols = |boxes: &mut Boxes, a: usize, from: usize, to: usize| {
            for k in ls {
                let (r0, r1, c0, c1) = (row_at(*k, a), row_at(*k, a + 1), col_at(*k, from), col_at(*k, to));
                if let (true, Some(list)) = (r0 < r1 && c0 < c1, neighbours.get(*k)) {
                    join(boxes, list, parts::area(&cells_of(*k), block_cols(*k), [r0..r1, c0..c1]));
                }
            }
        };
        // The units of row steps `a` to `b`, and of the tile of row step `a` and column steps
        // `c` to `d`: each layer of `ls` (as its index there) with a rectangle of its raster.
        let strip = |a: usize, b: usize| -> Vec<parallaxcraft_fusion::refilter::Unit> {
            ls.iter()
                .enumerate()
                .filter_map(|(w, k)| {
                    let (r0, r1, rows, s) = (row_at(*k, a), row_at(*k, b), block_rows(*k), side(*k));
                    (r0 < r1 || (r0 == 0 && rows == 0 && b == steps))
                        .then(|| (w, [r0 * s..edge(r1, rows, s), 0..usize::MAX]))
                })
                .collect()
        };
        let tile = |a: usize, c: usize, d: usize| -> Vec<parallaxcraft_fusion::refilter::Unit> {
            ls.iter()
                .enumerate()
                .filter_map(|(w, k)| {
                    let (r0, r1, c0, c1) = (row_at(*k, a), row_at(*k, a + 1), col_at(*k, c), col_at(*k, d));
                    let (rows, cols, s) = (block_rows(*k), block_cols(*k), side(*k));
                    (r0 < r1 && c0 < c1).then(|| (w, [r0 * s..edge(r1, rows, s), c0 * s..edge(c1, cols, s)]))
                })
                .collect()
        };
        // Whether a round of `units` holding `boxes` fits the host and the device.
        let fits = |boxes: &Boxes, units: &[parallaxcraft_fusion::refilter::Unit]| -> bool {
            let decided: Vec<usize> = units.iter().map(|(w, _)| ls[*w]).collect();
            base + held(boxes, &wanted) <= budget && device.is_none_or(|fit| fit(ls, &decided, boxes))
        };
        let (mut rounds, mut most, mut reads, mut fit) = (Vec::new(), 0u64, 0usize, true);
        let mut finish = |boxes: &Boxes, units: Vec<parallaxcraft_fusion::refilter::Unit>| {
            fit &= fits(boxes, &units);
            let round = Round {
                units,
                parts: boxes
                    .iter()
                    .filter(|(j, _)| !wanted.contains(j))
                    .map(|(j, w)| (*j, Some(*w)))
                    .collect(),
            };
            most = most.max(held(boxes, &wanted));
            reads += round.parts.len();
            rounds.push(round);
        };
        let mut a = 0;
        while a < steps {
            let (mut b, mut boxes) = (a + 1, Boxes::new());
            grow(&mut boxes, a, b);
            if !fits(&boxes, &strip(a, b)) && alone && col_steps > 1 {
                // One block row does not fit: tiles of its columns, as many as fit.
                let mut c = 0;
                while c < col_steps {
                    let (mut d, mut boxes) = (c + 1, Boxes::new());
                    grow_cols(&mut boxes, a, c, d);
                    while d < col_steps {
                        let mut wider = boxes.clone();
                        grow_cols(&mut wider, a, d, d + 1);
                        if !fits(&wider, &tile(a, c, d + 1)) {
                            break;
                        }
                        (boxes, d) = (wider, d + 1);
                    }
                    finish(&boxes, tile(a, c, d));
                    c = d;
                }
                a = b;
                continue;
            }
            while b < steps {
                let mut longer = boxes.clone();
                grow(&mut longer, b, b + 1);
                if !fits(&longer, &strip(a, b + 1)) {
                    break;
                }
                (boxes, b) = (longer, b + 1);
            }
            finish(&boxes, strip(a, b));
            a = b;
        }
        (rounds, base + most, reads, fit)
    };
    let mut out: Vec<Batch> = Vec::new();
    let (mut images, mut ls): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut current: (Vec<Round>, u64, usize, bool) = (Vec::new(), 0, 0, true);
    for (i, own_layers) in layers.iter().enumerate() {
        let alone = plan(own_layers, true);
        if !images.is_empty() {
            let more: Vec<usize> = ls.iter().chain(own_layers).copied().collect();
            let joined = plan(&more, false);
            if joined.3 && joined.2 <= current.2 + alone.2 {
                (images, ls, current) = ([images, vec![i]].concat(), more, joined);
                continue;
            }
            out.push((std::mem::take(&mut images), std::mem::take(&mut current.0), current.1));
        }
        (images, ls, current) = (vec![i], own_layers.clone(), alone);
    }
    if !images.is_empty() {
        out.push((images, current.0, current.1));
    }
    out
}

/// A box of census blocks, `[first, end)` along each axis.
type Blocks = [[u64; 2]; 3];
/// A census block with samples: its coordinates (in blocks) and its counts.
type Entry = ([u64; 3], BlockCount);

/// What a tile reads (its own blocks and the layers it reads beside them): the samples, and the
/// cubes with samples ([`CubeSketch`]), estimated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    pub samples: u64,
    pub cubes: u64,
}

/// What a tile of the blocks `b` reads ([`Tile::reads_cubes`]): the samples of its blocks, and of
/// each block beside them those of the layers it reads ([`BlockCount`]; beside it along two or
/// three axes, at most the fewest of them); the cubes of a block in the share of its samples
/// read. `region` holds the blocks within one block of `b`: the cube layers it reads lie there,
/// as a block has at least [`HALO`] + 1 cubes a side ([`block_size`]).
fn reads_of(b: &Blocks, region: &[Entry]) -> Reads {
    let (mut samples, mut cubes) = (0u64, 0.0f64);
    for (c, n) in region {
        let read = (0..3).fold(n.samples, |read, a| {
            if c[a] < b[a][0] {
                read.min(n.high[a])
            } else if c[a] >= b[a][1] {
                read.min(n.low[a])
            } else {
                read
            }
        });
        samples += read;
        if read > 0 {
            cubes += n.cubes.count() * read as f64 / n.samples as f64;
        }
    }
    Reads { samples, cubes: cubes.ceil() as u64 }
}

/// The tiles of a lattice from the census (the owner samples by block of `block` cubes, at
/// least [`HALO`] + 1, keyed as [`parallaxcraft_fusion::cloud::census`] keys them): boxes of
/// blocks halved along their longest axis at the median of their samples (in the middle of a
/// box that holds none) until each `fits` with what it reads (its own blocks and the layers it
/// reads beside them) or is one block; the tiles that read no sample are left out. Each with what
/// it reads, in the order of their first node (last axis first).
pub fn tiles(
    lattice: &Lattice,
    block: u64,
    census: &BTreeMap<u64, BlockCount>,
    fits: impl Fn(&Tile, Reads) -> bool,
) -> Vec<(Tile, Reads)> {
    let block = block.max(1);
    let nb = blocks_of(lattice, block);
    let nodes = lattice.nodes();
    let tile_of = |b: &Blocks| Tile {
        nodes: std::array::from_fn(|a| {
            let end = if b[a][1] == nb[a] { nodes[a] } else { b[a][1] * block };
            [b[a][0] * block, end]
        }),
    };
    let entries: Vec<Entry> = census
        .iter()
        .filter(|(_, n)| n.samples > 0)
        .map(|(k, n)| ([k % nb[0], (k / nb[0]) % nb[1], k / (nb[0] * nb[1])], *n))
        .collect();
    // Whether a block lies within one block of a box: one whose layers a tile of the box reads.
    let near = |b: &Blocks, c: &[u64; 3]| (0..3).all(|a| c[a] + 1 >= b[a][0] && c[a] <= b[a][1]);
    let mut leaves: Vec<(Blocks, Reads)> = Vec::new();
    // Boxes of blocks still to cut, each with the blocks within one block of it.
    let mut stack: Vec<(Blocks, Vec<Entry>)> = vec![([[0, nb[0]], [0, nb[1]], [0, nb[2]]], entries)];
    while let Some((b, region)) = stack.pop() {
        let reads = reads_of(&b, &region);
        let extent = b.map(|r| r[1] - r[0]);
        let axis = (0..3).filter(|a| extent[*a] > 1).max_by_key(|a| (extent[*a], 3 - *a));
        let Some(axis) = axis.filter(|_| !fits(&tile_of(&b), reads)) else {
            if reads.samples > 0 {
                leaves.push((b, reads));
            }
            continue;
        };
        // The first cut where the samples below reach half, one block in from either end.
        let mut slices: BTreeMap<u64, u64> = BTreeMap::new();
        for (c, n) in region.iter().filter(|(c, _)| (0..3).all(|a| c[a] >= b[a][0] && c[a] < b[a][1])) {
            *slices.entry(c[axis]).or_default() += n.samples;
        }
        let total: u64 = slices.values().sum();
        let mut below = 0;
        let mut cut = (b[axis][0] + b[axis][1]) / 2;
        for (s, n) in slices.iter().filter(|_| total > 0) {
            if below + n > total / 2 {
                cut = *s;
                break;
            }
            below += n;
        }
        let cut = cut.clamp(b[axis][0] + 1, b[axis][1] - 1);
        let (mut low, mut high) = (b, b);
        low[axis][1] = cut;
        high[axis][0] = cut;
        let lo_r: Vec<Entry> = region.iter().filter(|e| near(&low, &e.0)).copied().collect();
        let hi_r: Vec<Entry> = region.into_iter().filter(|e| near(&high, &e.0)).collect();
        stack.push((high, hi_r));
        stack.push((low, lo_r));
    }
    let mut out: Vec<(Tile, Reads)> = leaves.into_iter().map(|(b, reads)| (tile_of(&b), reads)).collect();
    out.sort_by_key(|(t, _)| [t.nodes[2][0], t.nodes[1][0], t.nodes[0][0]]);
    out
}

/// A fusion tile as a unit of work (pxc-8rsu, [`crate::sizing`]): its nodes, the samples and the
/// cubes with samples it reads (its own and those of the layers it reads beside it, [`Reads`]),
/// and what each step of its task holds beside them (its base and [`FuseShape::steps`]: the maps,
/// photos and views of the step, from its footprints; its parts keep them, never less than their
/// own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FuseUnit {
    pub tile: Tile,
    pub samples: u64,
    pub cubes: u64,
    pub fixed: [u64; FUSE_STEPS],
}

impl Unit for FuseUnit {
    /// The largest step: the runner's peak is that of one step, not their sum.
    fn need(&self) -> u64 {
        (0..FUSE_STEPS)
            .map(|k| {
                let read = self.samples.saturating_mul(STEP_BYTES_PER_SAMPLE[k]);
                let cubes = self.cubes.saturating_mul(STEP_BYTES_PER_CUBE[k]);
                self.fixed[k].saturating_add(read).saturating_add(cubes)
            })
            .max()
            .unwrap_or(0)
    }

    /// Halved along its longest axis (in nodes, the first of equal ones) in the middle. Each half
    /// reads its share of the tile's samples and cubes by its nodes along that axis with the
    /// [`HALO`] layers it reads beside them on both sides: an estimate where the census has no
    /// finer count, which never says a half reads less than its share of an even spread. A half that reads more ends
    /// for memory and is cut again. A tile gives the points of one fusion at its own nodes
    /// whatever its box ([`Tile`]), so the halves give the tile's points. At its smallest: one
    /// node along every axis.
    fn split(self) -> Result<Vec<Self>, Self> {
        let extent = self.tile.nodes.map(|r| r[1] - r[0]);
        let Some(axis) = (0..3).filter(|a| extent[*a] > 1).max_by_key(|a| (extent[*a], 3 - *a)) else {
            return Err(self);
        };
        let [first, end] = self.tile.nodes[axis];
        let cut = first + extent[axis] / 2;
        let share = |count: u64, nodes: u64| -> u64 {
            let read = u128::from(count) * u128::from(nodes + 2 * HALO);
            u64::try_from(read.div_ceil(u128::from(extent[axis] + 2 * HALO))).unwrap_or(u64::MAX)
        };
        let (mut low, mut high) = (self, self);
        low.tile.nodes[axis][1] = cut;
        (low.samples, low.cubes) = (share(self.samples, cut - first), share(self.cubes, cut - first));
        high.tile.nodes[axis][0] = cut;
        (high.samples, high.cubes) = (share(self.samples, end - cut), share(self.cubes, end - cut));
        Ok(vec![low, high])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_artifact::depth::VolumeBox;

    /// The threads hold the largest images together within a quarter of the room: one large
    /// image does not set the share of all the small ones, and one thread runs whatever its size.
    #[test]
    fn threads_hold_the_largest_images_within_the_room() {
        assert_eq!(threads_within(100, vec![10, 60, 10, 10, 10, 10], 8), (5, 100));
        assert_eq!(threads_within(100, vec![10, 60, 10, 10, 10], 2), (2, 70));
        assert_eq!(threads_within(10, vec![500, 10], 8), (1, 500));
    }

    /// The tiles partition the nodes (each node of a tile with samples owned once); the samples
    /// a tile is said to read are never fewer than those in the cubes it reads (what its fusion
    /// gathers and its memory is declared for), and at most the target where a tile is more
    /// than one block; one tile when the samples fit.
    #[test]
    fn tiles_partition_the_nodes_and_count_what_they_read() {
        let lattice =
            Lattice::new(VolumeBox::axis_aligned([0.0; 3], [40.0, 30.0, 10.0]), 1.0, 1 << 20).unwrap();
        // The smallest block side the census allows.
        let block = HALO + 1;
        let nb = blocks_of(&lattice, block);
        // Samples on a slanted sheet, more where x and y are larger, and a dense flat layer in
        // the cube layer next to a block border (what tiles above it read of it).
        let mut samples: Vec<([u64; 3], u64)> = Vec::new();
        for x in 0..lattice.cubes[0] {
            for y in 0..lattice.cubes[1] {
                samples.push(([x, y, (x + y) / 3 % lattice.cubes[2]], 1 + x * y % 7));
                samples.push(([x, y, block - 1], 5));
            }
        }
        let mut census: BTreeMap<u64, BlockCount> = BTreeMap::new();
        for (c, n) in &samples {
            let b = c.map(|v| v / block);
            for _ in 0..*n {
                census.entry(b[0] + nb[0] * (b[1] + nb[1] * b[2])).or_default().add(*c, block);
            }
        }
        let total: u64 = samples.iter().map(|s| s.1).sum();
        let whole = tiles(&lattice, block, &census, |_, reads| reads.samples <= total);
        assert_eq!(whole.len(), 1);
        assert_eq!(whole[0].1.samples, total);
        let target = total / 7;
        let split = tiles(&lattice, block, &census, |_, reads| reads.samples <= target);
        assert!(split.len() >= 7, "{} tiles", split.len());
        let n = lattice.nodes();
        for x in 0..n[0] {
            for y in 0..n[1] {
                for z in 0..n[2] {
                    let owners = split.iter().filter(|(t, _)| t.owns([x, y, z])).count();
                    assert!(owners <= 1, "node {x} {y} {z} owned {owners} times");
                }
            }
        }
        // Every cube with samples is owned by one tile (its first node).
        for (c, _) in &samples {
            assert_eq!(split.iter().filter(|(t, _)| t.owns(*c)).count(), 1, "cube {c:?}");
        }
        for (t, said) in &split {
            let read: u64 = samples.iter().filter(|(c, _)| t.reads_cube(&lattice, *c)).map(|s| s.1).sum();
            assert!(read <= said.samples, "a tile reads {read} samples, said {}", said.samples);
            let single = (0..3).all(|a| t.nodes[a][1] - t.nodes[a][0] <= block + 1);
            assert!(single || said.samples <= target, "a tile of {} samples", said.samples);
        }
    }

    /// A tile past the room is cut by its nodes into boxes that partition it (a node lost or owned
    /// twice changes the cloud), each part needing less, down to single nodes; a tile of one node
    /// is the smallest unit.
    #[test]
    fn a_fuse_tile_is_cut_by_its_nodes_until_it_fits() {
        let tile = Tile { nodes: [[3, 10], [0, 4], [5, 6]] };
        let unit = FuseUnit { tile, samples: 1_000_000, cubes: 100_000, fixed: [1 << 20; FUSE_STEPS] };
        // Room for 60 % of the tile's samples: the parts of one node read the node layers of the
        // halo too (13 of 19 along x, 13 of 16 along y).
        let room = FuseUnit { samples: 600_000, cubes: 60_000, ..unit }.need();
        let fitted = crate::sizing::fit([unit], room);
        assert_eq!(fitted.short().count(), 0);
        assert!(fitted.units.len() > 2);
        for x in 0..12 {
            for y in 0..5 {
                for z in 0..7 {
                    let owners = fitted.units.iter().filter(|u| u.tile.owns([x, y, z])).count();
                    assert_eq!(owners, usize::from(tile.owns([x, y, z])), "node {x} {y} {z}");
                }
            }
        }
        // The halves of a box need less than the box, and their reads cover its share of an even
        // spread (never fewer samples than the nodes and halo layers they read).
        let halves = unit.split().unwrap();
        assert!(halves.iter().all(|h| h.need() < unit.need()));
        assert_eq!(halves[0].tile.nodes[0], [3, 6]);
        assert!(halves.iter().map(|h| h.samples).sum::<u64>() >= unit.samples);
        assert!(halves.iter().map(|h| h.cubes).sum::<u64>() >= unit.cubes);
        let one = FuseUnit { tile: Tile { nodes: [[4, 5], [1, 2], [5, 6]] }, ..unit };
        assert_eq!(one.split(), Err(one));
    }

    /// The batches of the re-filter take the images in order, each in one batch, and decide each
    /// block of each layer once; each round holds the part of every layer its blocks read that is
    /// not one of the batch's own, and fits the budget unless one block of one image does not.
    /// Below an image's whole parts the images still share a batch, in strips; below one block
    /// row of an image alone, its block row in tiles of its columns (pxc-j87w).
    #[test]
    fn batches_hold_their_maps_within_the_budget() {
        // Six images of one layer of 10 pixels each, of two by two blocks of 10 pixels a side;
        // each layer's neighbours are the next two. Block row 0 reads 10 pixels of both (its
        // first block of the first, its second of the second), block row 1 another 10 of the
        // first (both its blocks): the whole layer 20 of the first and 10 of the second.
        let layers: Vec<Vec<usize>> = (0..6).map(|i| vec![i]).collect();
        let neighbours: Vec<Vec<u32>> = (0..6u32).map(|l| vec![(l + 1) % 6, (l + 2) % 6]).collect();
        let b = |x0| Some(Window { x0, y0: 0, width: 10, height: 1 });
        let cells = vec![vec![b(0), None], vec![None, b(0)], vec![b(10), None], vec![b(10), None]];
        let rows = vec![vec![b(0), b(0)], vec![b(10), None]];
        let parts: Vec<RowParts> =
            (0..6).map(|_| RowParts { side: 10, cols: 2, rows: rows.clone() }).collect();
        let own = vec![10; 6];
        let made = |_: usize| cells.clone();
        let lists = (neighbours.as_slice(), parts.as_slice(), &made as Cells<'_>);
        let check_on = |budget: u64, device: Option<Device<'_>>| -> Vec<Batch> {
            let cut = batches(&layers, lists, &own, (1, 0), (budget, device));
            let order: Vec<usize> = cut.iter().flat_map(|(i, _, _)| i.clone()).collect();
            assert_eq!(order, (0..6).collect::<Vec<_>>(), "budget {budget}");
            for (images, rounds, bytes) in &cut {
                let mine = |l: usize| images.contains(&l);
                let held: Vec<u64> = rounds
                    .iter()
                    .map(|r| r.parts.iter().map(|(_, p)| p.map_or(0, |p| p.pixels())).sum())
                    .collect();
                assert_eq!(*bytes, 10 * images.len() as u64 + held.iter().max().unwrap(), "budget {budget}");
                assert!(*bytes <= budget || images.len() == 1, "budget {budget}: {images:?} {bytes}");
                for (w, l) in images.iter().enumerate() {
                    // Each block decided once, and what it reads held: its own batch's layer or a
                    // part around it.
                    for (block, reads) in cells.iter().enumerate() {
                        let (y, x) = (block / 2 * 10, block % 2 * 10);
                        let deciding: Vec<&Round> = rounds
                            .iter()
                            .filter(|r| {
                                r.units
                                    .iter()
                                    .any(|(u, [rs, cs])| *u == w && rs.contains(&y) && cs.contains(&x))
                            })
                            .collect();
                        assert_eq!(deciding.len(), 1, "budget {budget}: block {block} of image {l}");
                        for (j, read) in neighbours[*l].iter().zip(reads) {
                            let (j, Some(read)) = (*j as usize, read) else { continue };
                            let part = deciding[0].parts.iter().find(|p| p.0 == j).and_then(|p| p.1);
                            assert!(mine(j) || part.is_some_and(|p| p.join(read) == p), "budget {budget}");
                        }
                    }
                }
            }
            cut
        };
        let check = |budget: u64| check_on(budget, None);
        let images = |b: &[Batch]| b.iter().map(|(i, _, _)| i.clone()).collect::<Vec<_>>();
        let rounds = |b: &[Batch]| b.iter().map(|(_, r, _)| r.len()).collect::<Vec<_>>();
        // Every map in one batch: each neighbour is one of its own layers.
        let one = check(1000);
        assert_eq!(images(&one), vec![(0..6).collect::<Vec<_>>()]);
        assert!(one[0].1[0].parts.is_empty() && one[0].2 == 60);
        // An image holds 10 of its own and 30 of its neighbours' parts (40); two in one round
        // 20 + 30 (layer 2 read by both: their join, 20). Image 2 joins in two rounds: own 30,
        // block row 0 of all three reads 20 of layers 3 and 4, block row 1 10 of layer 3.
        let three = check(50);
        assert_eq!(images(&three), vec![vec![0, 1, 2], vec![3, 4, 5]]);
        assert_eq!(rounds(&three), vec![2, 2]);
        // Two whole images (50) do not fit 45, but in two rounds they do (40): one batch reads 3
        // parts, two batches of one image 4.
        let pairs = check(45);
        assert_eq!(images(&pairs), vec![vec![0, 1], vec![2, 3], vec![4, 5]]);
        assert!(pairs.iter().all(|(_, r, bytes)| r.len() == 2 && *bytes == 40));
        // Below one image's 40: each image alone in strips of a block row.
        for budget in [39, 30] {
            let cut = check(budget);
            assert_eq!(rounds(&cut), vec![2; 6], "budget {budget}");
            assert!(cut.iter().all(|(_, _, bytes)| *bytes == 30));
        }
        // Below block row 0's 30: it in a tile a block (20 each), block row 1 whole (20).
        let tiles = check(25);
        assert_eq!(rounds(&tiles), vec![3; 6]);
        assert!(tiles.iter().all(|(_, _, bytes)| *bytes == 20));
        // Below one block's 20: a tile a block all the same.
        let blocks = check(15);
        assert_eq!(rounds(&blocks), vec![4; 6]);
        assert!(blocks.iter().all(|(_, _, bytes)| *bytes == 20));
        // A GPU that holds one neighbour's part a round, the host all: block row 0 reads two,
        // so a tile a block (one each), block row 1 whole; two images together would read two in
        // a round, so each alone.
        let one_part = |ls: &[usize], _: &[usize], boxes: &BTreeMap<usize, Window>| {
            boxes.keys().filter(|j| !ls.contains(j)).count() <= 1
        };
        let device = check_on(1000, Some(&one_part));
        assert_eq!(rounds(&device), vec![3; 6]);
        assert!(device.iter().all(|(_, r, _)| r.iter().all(|r| r.parts.len() <= 1)));
    }
}
