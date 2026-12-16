//! The GPU variant of the exact top-two search `c2.match.exact` (plans/speed.md §S4 "C2
//! descriptor matching"; plans/fv/sparse.md §5.4). It gives the same candidate matches as the
//! CPU kernel [`crate::search::search`], with tolerance zero.
//!
//! - **On the GPU** (`search.wgsl`), one direction per dispatch: a workgroup takes 64 key
//!   points of the query image and one chunk of about 1,024 key points of the other image; each
//!   invocation streams the chunk through workgroup memory, four distances at a time, and keeps
//!   the best two distinct locations of that image by (distance, location id), each with its
//!   lowest key point of that distance. The chunks give the device enough invocations (a pair
//!   of `phone-28`: about 150,000 in a direction). The pass with the images swapped gives the
//!   other direction. No distance matrix is stored: the lists are six words per key point and
//!   chunk, and a last dispatch joins those of a key point's chunks into one.
//! - **On the CPU**: the lists of all key points of one location are merged by
//!   [`Top2::update`](crate::search) into the location's top two, and the mutual and ratio
//!   tests run as in the CPU path ([`crate::search`]).
//!
//! **Why the result is the CPU's, ties included.** The CPU kernel updates both sides in one pass
//! over the tiles; its top two of a location is the best two distinct locations of the other
//! image by (location distance, location id), each with the key point pair that is least by
//! (distance, a, b), whatever the order of the values (the proof at `Top2::update`). The GPU
//! keeps a top two per key point and chunk instead of per location. The merge gives the same
//! state: a location L among the best two of location l has its minimum at some key point k of
//! l in some chunk c, and every location that ranks before L in the list of (k, c) ranks before
//! L at the location level too, so at most one other location does and L is in that list.
//! Every (key point, chunk) that reaches L's minimum lists L with its lowest partner key point,
//! so the merge (an exact top two of a stream in any order) ends with the least pair. The two directions are two total orders over
//! the same integers, so each side's minima are those of the CPU's single pass. The tier-0 test
//! below runs this decomposition on the CPU against [`crate::search::search`] with ties, equal
//! descriptors and several key points per location; the check row runs the shader against it.
//!
//! **Exact distances, in two forms** ([`Product`]). On Vulkan the dot product is the packed
//! integer one (`search_packed.wgsl`): four byte products an instruction, and the descriptors
//! stay packed in workgroup memory, whose bandwidth bounded the other form (pxc-f246: 5.1 ms
//! to 0.8 ms a pair of 8,900 key points). Elsewhere it is summed in `f32` over
//! unpacked bytes (`search_float.wgsl`): every partial sum is an integer of at most 128 × 255² =
//! 8,323,200 < 2²⁴, so every addition and multiplication has a representable exact result,
//! which correctly rounded `f32` arithmetic returns in any order of additions and with or
//! without fused multiply-add. The norms are integers from the host. Both give the same
//! integers, and the check row runs both where the device has both.
//!
//! [`search`] matches one pair, uploading its descriptors once for both directions.
//! [`search_pairs`] matches a group of pairs (the task grain of the GPU path, plans/speed.md
//! §S4): each feature set is uploaded once and stays on the device for all its pairs of the
//! group, within a byte bound ([`RESIDENT_BYTES`]), and [`BATCH_PAIRS`] pairs or more share a
//! submission, its wait and the download.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parallaxcraft_artifact::matches::{CandidateMatch, DESCRIPTOR_LEN, FeatureHeader, FeatureSet, KeyPoint};
use parallaxcraft_gpu::check::{KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner};
use parallaxcraft_gpu::{ExecutionProfile, GpuError, KernelVariant, ResourceRequest};
use parallaxcraft_types::ContentHash;

use crate::search::{self, EMPTY, Tiles, Top2, Tops};

/// The form of the dot product in the kernel. Both give the same integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Product {
    /// The packed integer dot product, four byte products in one instruction.
    Packed,
    /// Multiply-adds in `f32` over unpacked bytes.
    Float,
}

impl Product {
    /// The form for the runner's device. Vulkan 1.3 requires the packed integer dot product of
    /// its drivers; on the other backends the shader compiler can spell it out byte by byte,
    /// which is slower than the `f32` form.
    fn of(runner: &Runner) -> Self {
        if runner.info().backend == "vulkan" { Self::Packed } else { Self::Float }
    }

    /// The WGSL of the kernel with this form.
    fn wgsl(self) -> &'static str {
        match self {
            Self::Packed => concat!(include_str!("search_packed.wgsl"), include_str!("search.wgsl")),
            Self::Float => concat!(include_str!("search_float.wgsl"), include_str!("search.wgsl")),
        }
    }

    /// The pipelines of the two entry points: the search of the chunks, and the join of their
    /// lists.
    fn pipelines(self, runner: &Runner) -> Result<[wgpu::ComputePipeline; 2], GpuError> {
        let get = |entry: &str| {
            runner.pipeline(&format!("{} {self:?} {entry}", search::KERNEL_ID), self.wgsl(), entry)
        };
        Ok([get("top2")?, get("join")?])
    }
}

/// Query key points per workgroup (the shader's `GROUP`).
const GROUP: u64 = 64;

/// The distances one pass computes, at most: about 0.4 ms of arithmetic on the development GPU
/// and well under a second on a small integrated one.
pub const PASS_DISTANCES: u64 = 1 << 28;

/// The words of one query key point's list: best distance, location, key point; the second.
const LIST: usize = 6;

/// Reference key points per chunk (a multiple of the shader's tile of 16): a pair of `phone-28`
/// (12,192 key points) gives 12 chunks, about 150,000 invocations in a direction.
const CHUNK: usize = 1024;

/// The bytes of the lists of one direction, at most (the chunks grow when it would be more).
const MAX_LIST_BYTES: usize = 64 << 20;

/// The chunk size and count for `nq` query and `nr` reference key points: scheduling only (the
/// merge is exact for any split of the reference key points).
fn chunks(nq: usize, nr: usize) -> (usize, usize) {
    let most = (MAX_LIST_BYTES / (nq.max(1) * LIST * 4)).max(1);
    let count = nr.div_ceil(CHUNK).clamp(1, most);
    let chunk = nr.div_ceil(count).next_multiple_of(16).max(16);
    (chunk, nr.div_ceil(chunk).max(1))
}

/// The GPU variant of the registry entry of `c2.match.exact`: 256 MiB of device memory for a
/// typical group; a match group declares its own from its key point counts
/// ([`group_device_bytes`]: a pair of a million key points an image holds 466 MiB). A pair
/// whose descriptors pass the baseline's binding size (1,048,576 key points an image) goes to the
/// CPU variant. The host holds the feature sets of the whole group.
///
/// Four CPU slots: a group merges the lists of a batch of pairs on them while the device runs
/// the next batch ([`search_pairs`]).
pub fn variant() -> KernelVariant {
    KernelVariant {
        profile: ExecutionProfile::gpu(),
        resources: ResourceRequest { cpu_slots: 4, ..ResourceRequest::gpu(256 << 20, 512 << 20) },
    }
}

/// The query key points of one pass for a reference image of `nr` key points: scheduling only.
pub fn pass_rows(nr: usize) -> u64 {
    (PASS_DISTANCES / (nr as u64).max(1)).max(GROUP)
}

/// One image on the device.
struct Uploaded {
    desc: Buffer,
    norm: Buffer,
    loc: Buffer,
    n: usize,
}

fn le_bytes(values: impl Iterator<Item = u32>) -> Vec<u8> {
    values.flat_map(u32::to_le_bytes).collect()
}

fn upload(runner: &Runner, f: &FeatureSet) -> Result<Uploaded, GpuError> {
    let storage = wgpu::BufferUsages::STORAGE;
    // The bytes of a descriptor in order are its 32 little-endian words.
    let desc = f.descriptors.as_flattened();
    let norms = f.descriptors.iter().map(|d| d.iter().map(|&v| u32::from(v) * u32::from(v)).sum::<u32>());
    let locs = f.keypoints.iter().map(|p| p.location);
    Ok(Uploaded {
        desc: runner.upload("match.desc", desc, storage)?,
        norm: runner.upload("match.norm", &le_bytes(norms), storage)?,
        loc: runner.upload("match.loc", &le_bytes(locs), storage)?,
        n: f.keypoints.len(),
    })
}

/// How the work is cut into passes: scheduling only.
#[derive(Clone, Copy, Debug)]
enum Passes {
    /// At most [`PASS_DISTANCES`] each, over as many directions as fit.
    Shared,
    /// This many query key points of one direction each.
    Rows(u64),
}

/// A range of the query key points of one direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    direction: usize,
    row0: u64,
    rows: u64,
}

/// The pieces of each pass for directions of these query and reference key point counts (none
/// zero), in their order. Pieces of a shared pass start at a whole workgroup, and one has at
/// most `max_rows` query key points.
fn plan(sizes: &[(usize, usize)], passes: Passes, max_rows: u64) -> Vec<Vec<Piece>> {
    let mut out: Vec<Vec<Piece>> = Vec::new();
    // The distances the last pass can still take.
    let mut room = 0;
    for (direction, &(nq, nr)) in sizes.iter().enumerate() {
        let (nq, nr) = (nq as u64, nr as u64);
        let mut row0 = 0;
        while row0 < nq {
            let left = (nq - row0).min(max_rows);
            let rows = match passes {
                Passes::Rows(n) => {
                    out.push(Vec::new());
                    left.min(n.max(1))
                }
                Passes::Shared => {
                    if room < nr * left.min(GROUP) {
                        out.push(Vec::new());
                        room = PASS_DISTANCES.max(nr * GROUP);
                    }
                    let rows = if room >= nr * left { left } else { room / nr / GROUP * GROUP };
                    room -= nr * rows;
                    rows
                }
            };
            if let Some(pass) = out.last_mut() {
                pass.push(Piece { direction, row0, rows });
            }
            row0 += rows;
        }
    }
    out
}

/// The bytes between two parameter blocks: the baseline's uniform buffer alignment.
const PARAMS_STRIDE: usize = 256;
/// The bytes of one parameter block (the shader's `Params`).
const PARAMS_BYTES: u64 = 32;

/// The lists of every key point of `q` against `r` for each direction `(q, r)` (no empty side):
/// the search of the chunks in passes, the join of each key point's lists after the last one,
/// and one download of them all.
fn search_directions(
    runner: &Runner,
    product: Product,
    directions: &[(&Uploaded, &Uploaded)],
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(Vec<Vec<u32>>, PassStats), GpuError> {
    let groups = runner.limits().max_compute_workgroups_per_dimension;
    let [search, join] = product.pipelines(runner)?;
    let sizes: Vec<(usize, usize)> = directions.iter().map(|(q, r)| (q.n, r.n)).collect();
    let cut: Vec<(usize, usize)> = sizes.iter().map(|&(nq, nr)| chunks(nq, nr)).collect();
    if let Some((_, count)) = cut.iter().find(|(_, count)| *count > groups as usize) {
        return Err(GpuError::TooLarge(format!("{}: {count} chunks of the other image", search::KERNEL_ID)));
    }
    let plan = plan(&sizes, passes, u64::from(groups) * GROUP);
    // A parameter block for each piece, then one for each direction's join over all its rows.
    let whole = |direction| Piece { direction, row0: 0, rows: sizes[direction].0 as u64 };
    let blocks: Vec<Piece> = plan.iter().flatten().copied().chain((0..sizes.len()).map(whole)).collect();
    let mut bytes = Vec::with_capacity(blocks.len() * PARAMS_STRIDE);
    for b in &blocks {
        let ((nq, nr), (chunk, count)) = (sizes[b.direction], cut[b.direction]);
        let words = [nq as u32, nr as u32, b.row0 as u32, b.rows as u32, chunk as u32, count as u32, 0, 0];
        bytes.extend(le_bytes(words.into_iter()));
        bytes.resize(bytes.len().next_multiple_of(PARAMS_STRIDE), 0);
    }
    let params = runner.upload("match.params", &bytes, wgpu::BufferUsages::UNIFORM)?;
    let storage = wgpu::BufferUsages::STORAGE;
    let lists = sizes
        .iter()
        .zip(&cut)
        .map(|(&(nq, _), &(_, count))| {
            let each = (nq * LIST * 4) as u64;
            Ok((
                runner.buffer("match.top", each * count as u64, storage)?,
                runner.buffer("match.joined", each, storage | wgpu::BufferUsages::COPY_SRC)?,
            ))
        })
        .collect::<Result<Vec<_>, GpuError>>()?;
    let binds = runner.scoped(|| {
        fn entry(binding: u32, buffer: &Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.binding() }
        }
        let bind = |n: usize, pipeline: &wgpu::ComputePipeline, buffers: &[wgpu::BindGroupEntry<'_>]| {
            let block = wgpu::BufferBinding {
                buffer: params.wgpu(),
                offset: (n * PARAMS_STRIDE) as u64,
                size: wgpu::BufferSize::new(PARAMS_BYTES),
            };
            let mut entries =
                vec![wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(block) }];
            entries.extend_from_slice(buffers);
            runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("match"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let pieces = blocks.len() - sizes.len();
        let mut binds = Vec::with_capacity(blocks.len());
        for (n, b) in blocks.iter().enumerate() {
            let ((q, r), (top, joined)) = (directions[b.direction], &lists[b.direction]);
            binds.push(if n < pieces {
                let of_pair = [
                    entry(1, &q.desc),
                    entry(2, &q.norm),
                    entry(3, &r.desc),
                    entry(4, &r.norm),
                    entry(5, &r.loc),
                    entry(6, top),
                ];
                bind(n, &search, &of_pair)
            } else {
                bind(n, &join, &[entry(6, top), entry(7, joined)])
            });
        }
        binds
    })?;
    let mut at = 0;
    let stats = runner.run_passes(
        plan.len() as u64,
        1,
        cancel,
        |encoder, range| {
            let label =
                wgpu::ComputePassDescriptor { label: Some(search::KERNEL_ID), timestamp_writes: None };
            let mut pass = encoder.begin_compute_pass(&label);
            pass.set_pipeline(&search);
            for piece in plan.iter().take(range.end as usize).skip(range.start as usize).flatten() {
                pass.set_bind_group(0, &binds[at], &[]);
                let count = cut[piece.direction].1 as u32;
                pass.dispatch_workgroups((piece.rows as u32).div_ceil(GROUP as u32), count, 1);
                at += 1;
            }
            if range.end == plan.len() as u64 {
                pass.set_pipeline(&join);
                for ((nq, _), bind) in sizes.iter().zip(&binds[at..]) {
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups((*nq as u32).div_ceil(GROUP as u32), 1, 1);
                }
            }
            Ok(())
        },
        |_, _| {},
    )?;
    let joined: Vec<&Buffer> = lists.iter().map(|(_, joined)| joined).collect();
    let words = |b: Vec<u8>| b.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    Ok((runner.download_all(&joined)?.into_iter().map(words).collect(), stats))
}

/// Merges the lists of the query key points, one each, into the top two of their locations.
/// `a_side`: the queries are the key points of image a (the reference key point is `fb`); else
/// of b.
fn merge(lists: &[u32], points: &[KeyPoint], locations: u32, a_side: bool) -> Option<Vec<Top2>> {
    let mut tops = vec![Top2::NONE; locations as usize];
    for (k, list) in lists.as_chunks::<LIST>().0.iter().enumerate() {
        let top = tops.get_mut(points.get(k)?.location as usize)?;
        for e in [&list[..3], &list[3..]] {
            if e[1] == EMPTY {
                continue;
            }
            let (fa, fb) = if a_side { (k as u32, e[2]) } else { (e[2], k as u32) };
            top.update(e[0], e[1], fa, fb);
        }
    }
    Some(tops)
}

/// The checks of a pair before it goes to the device: as many descriptors as key points, and
/// descriptors within the device's binding size.
fn check_pair(runner: &Runner, a: &FeatureSet, b: &FeatureSet) -> Result<(), GpuError> {
    let (na, nb) = (a.keypoints.len(), b.keypoints.len());
    if a.descriptors.len() != na || b.descriptors.len() != nb {
        return Err(GpuError::Kernel(format!(
            "{}: descriptors and key points differ in count",
            search::KERNEL_ID
        )));
    }
    let binding = runner.limits().max_storage_buffer_binding_size;
    if (na.max(nb) as u64).saturating_mul(DESCRIPTOR_LEN as u64) > binding
        || u32::try_from(na.max(nb)).is_err()
    {
        return Err(GpuError::TooLarge(format!(
            "{}: the descriptors of a pair of {na} and {nb} key points",
            search::KERNEL_ID
        )));
    }
    Ok(())
}

/// Whether the two sets have anything to compare.
fn comparable(a: &FeatureSet, b: &FeatureSet) -> bool {
    !a.keypoints.is_empty() && !b.keypoints.is_empty()
}

/// The lists of the two directions of a pair: for the key points of a, and for those of b.
type PairLists = [Vec<u32>; 2];

/// The lists of a pair with an empty side: as on the CPU, every top two is empty.
fn empty_lists(a: &FeatureSet, b: &FeatureSet) -> PairLists {
    [a, b].map(|f| vec![EMPTY; f.keypoints.len() * LIST])
}

/// The top two of every location of a and of b from the lists of the two directions (on the
/// CPU).
fn merged(a: &FeatureSet, b: &FeatureSet, [of_a, of_b]: &PairLists) -> Result<Tops, GpuError> {
    let bad =
        || GpuError::Kernel(format!("{}: a key point names a location past its header", search::KERNEL_ID));
    let top_a = merge(of_a, &a.keypoints, a.header.locations, true).ok_or_else(bad)?;
    let top_b = merge(of_b, &b.keypoints, b.header.locations, false).ok_or_else(bad)?;
    Ok((top_a, top_b))
}

/// The top two of every location of a and of b on the GPU, in passes of at most `pass_rows`
/// query key points.
fn tops(
    runner: &Runner,
    product: Product,
    a: &FeatureSet,
    b: &FeatureSet,
    pass_rows: u64,
    cancel: &AtomicBool,
) -> Result<(Tops, PassStats), GpuError> {
    check_pair(runner, a, b)?;
    if !comparable(a, b) {
        return Ok((merged(a, b, &empty_lists(a, b))?, PassStats::default()));
    }
    let (ua, ub) = (upload(runner, a)?, upload(runner, b)?);
    let directions = [(&ua, &ub), (&ub, &ua)];
    let (lists, stats) = search_directions(runner, product, &directions, Passes::Rows(pass_rows), cancel)?;
    let lists = lists.try_into().map_err(|_| missing())?;
    Ok((merged(a, b, &lists)?, stats))
}

fn missing() -> GpuError {
    GpuError::Kernel(format!("{}: a pair of the group has no result", search::KERNEL_ID))
}

/// The bytes of uploaded feature sets that a group keeps on the device at most: below the GPU
/// variant's 256 MiB with the lists of a batch ([`BATCH_LIST_BYTES`]).
pub const RESIDENT_BYTES: u64 = 96 << 20;

/// The pairs whose directions go to the device together: they share the submission, the wait for
/// it and the download. More go together, up to [`MOST_PAIRS`], only while they hold fewer than
/// [`BATCH_DISTANCES`], so that small pairs fill the device too.
const BATCH_PAIRS: usize = 8;
/// The pairs of a batch at most: each has buffers and bindings of its own, however small it is.
const MOST_PAIRS: usize = 128;
/// The distances (of both directions) that a batch of more than [`BATCH_PAIRS`] pairs holds at
/// most: about those of eight pairs of 8,900 key points. Eight pairs of the 2,300 key points of
/// the rescue pass hold a fifteenth of it (pxc-ttlw).
const BATCH_DISTANCES: u64 = 5 * PASS_DISTANCES;
/// The bytes of the lists of such a batch on the device, at most: those of the largest pair.
const BATCH_LIST_BYTES: u64 = 2 * MAX_LIST_BYTES as u64;

/// The bytes of the lists of both directions of a pair of `na` and `nb` key points.
pub fn list_bytes_of(na: usize, nb: usize) -> u64 {
    ((na * chunks(na, nb).1 + nb * chunks(nb, na).1) * LIST * 4) as u64
}

/// The length of the next batch at the front of `pairs` of sets of `counts` key points: at least
/// one pair, then more while they stay within the bounds above and their sets within `limit`
/// bytes.
fn batch_len(counts: &[usize], pairs: &[(usize, usize)], limit: u64) -> usize {
    let (mut used, mut resident, mut lists, mut distances) = (BTreeSet::new(), 0, 0, 0u64);
    for (n, &(i, j)) in pairs.iter().enumerate().take(MOST_PAIRS) {
        let (na, nb) = (counts[i], counts[j]);
        distances += 2 * na as u64 * nb as u64;
        if n >= BATCH_PAIRS && distances > BATCH_DISTANCES {
            return n;
        }
        if na > 0 && nb > 0 {
            lists += list_bytes_of(na, nb);
            resident += [i, j]
                .into_iter()
                .filter(|k| used.insert(*k))
                .map(|k| uploaded_bytes_of(counts[k]))
                .sum::<u64>();
        }
        if n > 0 && (resident > limit || lists > BATCH_LIST_BYTES) {
            return n;
        }
    }
    pairs.len().min(MOST_PAIRS)
}

/// The device bytes of an uploaded feature set: descriptors, norms and locations.
pub fn uploaded_bytes(set: &FeatureSet) -> u64 {
    uploaded_bytes_of(set.keypoints.len())
}

/// The device bytes of an uploaded feature set of `n` key points.
fn uploaded_bytes_of(n: usize) -> u64 {
    n as u64 * (DESCRIPTOR_LEN as u64 + 8)
}

/// The sets of `counts` key points that are on the device when a batch that uses `used` starts,
/// by the rule of [`Device::lists`]: past `limit` bytes the sets the batch does not use leave
/// first, then the absent ones it uses arrive. `bytes`: the bytes of the resident sets.
fn make_room(counts: &[usize], used: &BTreeSet<usize>, resident: &mut [bool], bytes: &mut u64, limit: u64) {
    let need: u64 = used.iter().filter(|&&k| !resident[k]).map(|&k| uploaded_bytes_of(counts[k])).sum();
    if *bytes + need > limit {
        for (k, on) in resident.iter_mut().enumerate() {
            if *on && !used.contains(&k) {
                *on = false;
                *bytes -= uploaded_bytes_of(counts[k]);
            }
        }
    }
    for &k in used {
        if !resident[k] {
            resident[k] = true;
            *bytes += uploaded_bytes_of(counts[k]);
        }
    }
}

/// The most device bytes that [`search_pairs`] of `pairs` over sets of `counts` key points holds
/// at once, as [`Runner::peak_bytes`] counts them: the GPU memory a match group declares from its
/// sizes in place of the variant's typical 256 MiB (pxc-rvjp: a pair of a million key points an
/// image needs 466 MiB; a group of `gopro-415` at quarter size well under 256). Each batch
/// holds the resident sets, its parameter blocks, the lists of both directions of its pairs and
/// their joins, and the staging of their download; the buffers of a batch go before the next.
pub fn group_device_bytes(counts: &[usize], pairs: &[(usize, usize)]) -> u64 {
    device_bytes_within(counts, pairs, RESIDENT_BYTES)
}

/// [`group_device_bytes`] with `limit` bytes of resident feature sets.
fn device_bytes_within(counts: &[usize], pairs: &[(usize, usize)], limit: u64) -> u64 {
    use parallaxcraft_gpu::runner::size_class;
    let set_bytes = |n: usize| size_class(n as u64 * DESCRIPTOR_LEN as u64) + 2 * size_class(n as u64 * 4);
    let max_rows =
        u64::from(parallaxcraft_gpu::baseline::BASELINE.max_compute_workgroups_per_dimension) * GROUP;
    let (mut resident, mut bytes, mut peak) = (vec![false; counts.len()], 0, 0);
    let mut rest = pairs;
    while !rest.is_empty() {
        let (batch, later) = rest.split_at(batch_len(counts, rest, limit));
        rest = later;
        let filled = batch.iter().filter(|&&(i, j)| counts[i] > 0 && counts[j] > 0);
        let sizes: Vec<(usize, usize)> =
            filled.clone().flat_map(|&(i, j)| [(counts[i], counts[j]), (counts[j], counts[i])]).collect();
        if sizes.is_empty() {
            continue;
        }
        let used: BTreeSet<usize> = filled.flat_map(|&(i, j)| [i, j]).collect();
        make_room(counts, &used, &mut resident, &mut bytes, limit);
        let held: u64 = (0..counts.len()).filter(|&k| resident[k]).map(|k| set_bytes(counts[k])).sum();
        let blocks = plan(&sizes, Passes::Shared, max_rows).iter().map(Vec::len).sum::<usize>() + sizes.len();
        let params = size_class((blocks * PARAMS_STRIDE) as u64);
        let (mut lists, mut joined) = (0, 0);
        for &(nq, nr) in &sizes {
            let each = (nq * LIST * 4) as u64;
            lists += size_class(each * chunks(nq, nr).1 as u64) + size_class(each);
            joined += each;
        }
        peak = peak.max(held + params + lists + size_class(joined));
    }
    peak
}

/// The candidate matches of each pair `(i, j)` of `sets` (a = `sets[i]`, b = `sets[j]`) on the
/// GPU, in the order of `pairs`: the same as [`search::search`] of each pair. Each set is
/// uploaded when a pair first needs it and stays while the sets on the device fit
/// [`RESIDENT_BYTES`]; past that, the sets the current pair does not use leave first. Pairs that
/// share an image, in the order the plan gives (by a, then b), upload each image about once.
pub fn search_pairs(
    runner: &Runner,
    sets: &[&FeatureSet],
    pairs: &[(usize, usize)],
    cancel: &AtomicBool,
) -> Result<(Vec<Vec<CandidateMatch>>, PassStats), GpuError> {
    search_pairs_within(runner, sets, pairs, search::Rule::Mutual, RESIDENT_BYTES, cancel)
}

/// [`search_pairs`] with the matches made by `rule` ([`search::search_by`]).
pub fn search_pairs_by(
    runner: &Runner,
    sets: &[&FeatureSet],
    pairs: &[(usize, usize)],
    rule: search::Rule,
    cancel: &AtomicBool,
) -> Result<(Vec<Vec<CandidateMatch>>, PassStats), GpuError> {
    search_pairs_within(runner, sets, pairs, rule, RESIDENT_BYTES, cancel)
}

/// [`search_pairs_by`] with `limit` bytes of resident feature sets.
fn search_pairs_within(
    runner: &Runner,
    sets: &[&FeatureSet],
    pairs: &[(usize, usize)],
    rule: search::Rule,
    limit: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<Vec<CandidateMatch>>, PassStats), GpuError> {
    search_pairs_then(runner, sets, pairs, rule, limit, cancel, &|_, matches| matches)
}

/// The bytes of downloaded lists that wait for a thread of the host at most, past which the
/// thread of the device merges lists too.
const WAITING_BYTES: u64 = 256 << 20;

/// The most bytes of lists that the host holds during a group search: those that wait for a
/// thread, and those of the batch being downloaded.
pub const HOST_LIST_BYTES: u64 = WAITING_BYTES + BATCH_LIST_BYTES;

/// [`search_pairs_by`] with `limit` bytes of resident feature sets, and `then` of each pair (by
/// its position in `pairs`) and its matches in place of the matches: it runs on the threads of the
/// task's pool while the device searches the next pairs, and the matches of a pair go at once.
pub(crate) fn search_pairs_then<T: Send>(
    runner: &Runner,
    sets: &[&FeatureSet],
    pairs: &[(usize, usize)],
    rule: search::Rule,
    limit: u64,
    cancel: &AtomicBool,
    then: &(dyn Fn(usize, Vec<CandidateMatch>) -> T + Sync),
) -> Result<(Vec<T>, PassStats), GpuError> {
    for &(i, j) in pairs {
        let (Some(a), Some(b)) = (sets.get(i), sets.get(j)) else {
            return Err(GpuError::Kernel(format!("{}: a pair names no feature set", search::KERNEL_ID)));
        };
        check_pair(runner, a, b)?;
    }
    let counts: Vec<usize> = sets.iter().map(|s| s.keypoints.len()).collect();
    let mut device = Device { runner, sets, limit, resident: sets.iter().map(|_| None).collect(), bytes: 0 };
    let mut stats: Option<PassStats> = None;
    let mut out: Vec<Option<Result<T, GpuError>>> = pairs.iter().map(|_| None).collect();
    let waiting = AtomicU64::new(0);
    // The device runs the batches in order on this thread; the merge and the tests of each pair
    // run on the other threads of the task's pool meanwhile (all of them by the end of the scope).
    rayon::scope(|scope| -> Result<(), GpuError> {
        let (mut pairs, mut slots, mut first) = (pairs, out.as_mut_slice(), 0);
        while !pairs.is_empty() {
            while waiting.load(Ordering::Relaxed) > WAITING_BYTES {
                if rayon::yield_now() != Some(rayon::Yield::Executed) {
                    std::thread::yield_now();
                }
            }
            let (batch, rest) = pairs.split_at(batch_len(&counts, pairs, limit));
            let (now, later) = slots.split_at_mut(batch.len());
            (pairs, slots) = (rest, later);
            let (lists, s) = device.lists(batch, cancel)?;
            if let Some(s) = s {
                stats = Some(stats.map_or(s, |t| t + s));
            }
            for (k, ((slot, &(i, j)), lists)) in (first..).zip(now.iter_mut().zip(batch).zip(lists)) {
                let (a, b, waiting) = (sets[i], sets[j], &waiting);
                let bytes = lists.iter().map(|l| 4 * l.len() as u64).sum();
                waiting.fetch_add(bytes, Ordering::Relaxed);
                scope.spawn(move |_| {
                    let matches = merged(a, b, &lists).and_then(|(top_a, top_b)| {
                        search::accept_by(rule, &top_a, &top_b).ok_or_else(past_the_other)
                    });
                    drop(lists);
                    waiting.fetch_sub(bytes, Ordering::Relaxed);
                    *slot = Some(matches.map(|m| then(k, m)));
                });
            }
            first += batch.len();
        }
        Ok(())
    })?;
    let out = out.into_iter().map(|m| m.unwrap_or_else(|| Err(missing()))).collect::<Result<_, _>>()?;
    Ok((out, stats.unwrap_or_default()))
}

fn past_the_other() -> GpuError {
    GpuError::Kernel(format!("{}: a best location past the other image", search::KERNEL_ID))
}

/// The feature sets of a group on the device.
struct Device<'a> {
    runner: &'a Runner,
    sets: &'a [&'a FeatureSet],
    limit: u64,
    resident: Vec<Option<Uploaded>>,
    /// The bytes of the resident sets.
    bytes: u64,
}

impl Device<'_> {
    /// The lists of both directions of each pair of `batch`, and the stats where any pair has
    /// something to compare.
    fn lists(
        &mut self,
        batch: &[(usize, usize)],
        cancel: &AtomicBool,
    ) -> Result<(Vec<PairLists>, Option<PassStats>), GpuError> {
        let sets = self.sets;
        let on_device = |&(i, j): &(usize, usize)| comparable(sets[i], sets[j]);
        let used: BTreeSet<usize> =
            batch.iter().copied().filter(on_device).flat_map(|(i, j)| [i, j]).collect();
        if used.is_empty() {
            return Ok((batch.iter().map(|&(i, j)| empty_lists(sets[i], sets[j])).collect(), None));
        }
        let counts: Vec<usize> = sets.iter().map(|s| s.keypoints.len()).collect();
        let mut on: Vec<bool> = self.resident.iter().map(Option::is_some).collect();
        make_room(&counts, &used, &mut on, &mut self.bytes, self.limit);
        // Those that leave go first, then those that arrive are uploaded.
        for (slot, &on) in self.resident.iter_mut().zip(&on) {
            if !on {
                *slot = None;
            }
        }
        for (k, slot) in self.resident.iter_mut().enumerate() {
            if on[k] && slot.is_none() {
                *slot = Some(upload(self.runner, sets[k])?);
            }
        }
        let mut directions = Vec::with_capacity(2 * batch.len());
        for &(i, j) in batch.iter().filter(|p| on_device(p)) {
            let (Some(a), Some(b)) = (&self.resident[i], &self.resident[j]) else { return Err(missing()) };
            directions.extend([(a, b), (b, a)]);
        }
        let product = Product::of(self.runner);
        let (lists, stats) = search_directions(self.runner, product, &directions, Passes::Shared, cancel)?;
        let mut lists = lists.into_iter();
        let of_pair = |p: &(usize, usize)| {
            if !on_device(p) {
                return Ok(empty_lists(sets[p.0], sets[p.1]));
            }
            match (lists.next(), lists.next()) {
                (Some(a), Some(b)) => Ok([a, b]),
                _ => Err(missing()),
            }
        };
        Ok((batch.iter().map(of_pair).collect::<Result<_, _>>()?, Some(stats)))
    }
}

/// The candidate matches of two feature sets on the GPU: the same as [`search::search`].
pub fn search(
    runner: &Runner,
    a: &FeatureSet,
    b: &FeatureSet,
    pass_rows: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<CandidateMatch>, PassStats), GpuError> {
    let ((top_a, top_b), stats) = tops(runner, Product::of(runner), a, b, pass_rows, cancel)?;
    let matches = search::accept(&top_a, &top_b).ok_or_else(past_the_other)?;
    Ok((matches, stats))
}

// ---------------------------------------------------------------------------------------------
// The check row (plans/speed.md §S3 "Check, self-test, report").

/// The check row of the kernel.
#[derive(Debug)]
pub struct Check;

/// The check row of the kernel, for the table.
pub static CHECK: Check = Check;

/// A fixed generator (no dependency of the check on a random-number crate).
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % u64::from(n.max(1))) as u32
    }
}

/// A feature set of `locations`, each a list of descriptors (one key point each).
fn feature_set(locations: &[Vec<[u8; DESCRIPTOR_LEN]>]) -> FeatureSet {
    let mut keypoints = Vec::new();
    let mut descriptors = Vec::new();
    for (l, ds) in locations.iter().enumerate() {
        for (k, d) in ds.iter().enumerate() {
            keypoints.push(KeyPoint {
                x: l as f32,
                y: 0.0,
                sigma: 1.6,
                response: 1.0,
                orientation: k as f32,
                location: l as u32,
                colour: [0; 3],
            });
            descriptors.push(*d);
        }
    }
    FeatureSet {
        header: FeatureHeader {
            source: ContentHash::from_bytes([1; 32]),
            region: ContentHash::from_bytes([2; 32]),
            width: 64,
            height: 64,
            method: "check".into(),
            limit: 0,
            detected: keypoints.len() as u64,
            locations: locations.len() as u32,
        },
        keypoints,
        descriptors,
    }
}

/// The cases of the check: two feature sets each.
fn case_sets(case: usize) -> (FeatureSet, FeatureSet) {
    let mut rng = Lcg(case as u64 + 11);
    // Coarse values: many equal distances, so the tie rules decide.
    let mut coarse = |levels: u32, step: u32| -> [u8; DESCRIPTOR_LEN] {
        std::array::from_fn(|_| (rng.below(levels) * step).min(255) as u8)
    };
    match case {
        // Ties: near and exact copies of a in b (two locations of b equal to one of a), every
        // third location of a with a second key point, and noise.
        0 => {
            let a: Vec<Vec<_>> = (0..40)
                .map(|l| if l % 3 == 0 { vec![coarse(5, 20), coarse(5, 20)] } else { vec![coarse(5, 20)] })
                .collect();
            let mut b = Vec::new();
            for (l, ds) in a.iter().enumerate() {
                let mut near = ds[ds.len() - 1];
                near[l % DESCRIPTOR_LEN] = near[l % DESCRIPTOR_LEN].saturating_add(3);
                match l % 5 {
                    0 | 1 => b.push(vec![near]),
                    2 => {
                        b.push(vec![ds[0]]);
                        b.push(vec![ds[0]]);
                    }
                    _ => b.push(vec![coarse(5, 20)]),
                }
            }
            (feature_set(&a), feature_set(&b))
        }
        // Equal descriptors: every distance is zero, so ids alone decide.
        1 => {
            let d = coarse(256, 1);
            let a: Vec<Vec<_>> = (0..9).map(|l| vec![d; 1 + l % 2]).collect();
            let b: Vec<Vec<_>> = (0..7).map(|l| vec![d; 1 + l % 3]).collect();
            (feature_set(&a), feature_set(&b))
        }
        // One location with many key points, and sizes that are not a multiple of the tile or
        // the workgroup (67 and 131 key points).
        2 => {
            let mut a: Vec<Vec<_>> = vec![(0..9).map(|_| coarse(3, 40)).collect()];
            a.extend((0..58).map(|_| vec![coarse(3, 40)]));
            let mut b: Vec<Vec<_>> = (0..120).map(|_| vec![coarse(3, 40)]).collect();
            b.push((0..11).map(|_| coarse(3, 40)).collect());
            (feature_set(&a), feature_set(&b))
        }
        // An empty side.
        3 => (feature_set(&[]), feature_set(&(0..5).map(|_| vec![coarse(256, 1)]).collect::<Vec<_>>())),
        // Larger, full byte range and coarse values mixed: 1,000 and 1,500 key points.
        _ => {
            let a: Vec<Vec<_>> = (0..900)
                .map(|l| if l % 9 == 0 { vec![coarse(256, 1), coarse(4, 60)] } else { vec![coarse(4, 60)] })
                .collect();
            let b: Vec<Vec<_>> =
                (0..1_500).map(|l| vec![if l % 2 == 0 { coarse(256, 1) } else { coarse(4, 60) }]).collect();
            (feature_set(&a), feature_set(&b))
        }
    }
}

/// The words of the top two lists of a side.
fn top_words(tops: &[Top2]) -> Vec<u32> {
    tops.iter().flat_map(Top2::words).collect()
}

fn match_words(matches: &[CandidateMatch]) -> Vec<u32> {
    matches
        .iter()
        .flat_map(|m| [m.location_a, m.location_b, m.feature_a, m.feature_b, m.d1, m.d2_a, m.d2_b])
        .collect()
}

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        search::KERNEL_ID
    }

    /// Integer distances and the same tie rule: equal results.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "the top two of every location of both images (distances, locations, key point pairs) and \
         the accepted matches equal the CPU kernel's word for word, ties included"
    }

    fn cases(&self) -> &'static [&'static str] {
        &[
            "ties: copies and near copies, two key points at every third location",
            "equal descriptors: every distance zero",
            "one location with many key points; 67 x 131, not a multiple of the tile",
            "an empty side",
            "1,000 x 1,500 key points, coarse and full-range bytes",
        ]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [7, 1 << 20]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let (a, b) = case_sets(case);
        let never = || false;
        let cpu = search::tops(&a, &b, Tiles::default(), &never)
            .ok_or_else(|| GpuError::Kernel("the CPU search refused a check case".into()))?;
        let cpu_matches = search::accept(&cpu.0, &cpu.1).unwrap_or_default();
        let (never, product) = (AtomicBool::new(false), Product::of(runner));
        let (gpu, mut stats) = tops(runner, product, &a, &b, pass_items, &never)?;
        let gpu_matches = search::accept(&gpu.0, &gpu.1).unwrap_or_default();
        let u32s = |name, cpu, gpu| Output { name, values: Values::U32 { cpu, gpu }, valid: None };
        let mut outputs = vec![
            u32s("top_a", top_words(&cpu.0), top_words(&gpu.0)),
            u32s("top_b", top_words(&cpu.1), top_words(&gpu.1)),
            u32s("matches", match_words(&cpu_matches), match_words(&gpu_matches)),
        ];
        // The form of the dot product that this device does not use runs on others: it is
        // checked here too.
        if product == Product::Packed {
            let (gpu, s) = tops(runner, Product::Float, &a, &b, pass_items, &never)?;
            outputs.push(u32s("top_a in f32", top_words(&cpu.0), top_words(&gpu.0)));
            outputs.push(u32s("top_b in f32", top_words(&cpu.1), top_words(&gpu.1)));
            stats = stats + s;
        }
        Ok(Run { outputs, stats })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's per key point update, in Rust: the same rule as `update` in `search.wgsl`.
    fn update(t: &mut [u32; LIST], d: u32, l: u32, j: u32) {
        let mut top = Top2::NONE;
        (top.best.d, top.best.loc, top.best.fb, top.second.d, top.second.loc, top.second.fb) =
            (t[0], t[1], t[2], t[3], t[4], t[5]);
        top.best.fa = 0;
        top.second.fa = 0;
        top.update(d, l, 0, j);
        *t = [top.best.d, top.best.loc, top.best.fb, top.second.d, top.second.loc, top.second.fb];
    }

    /// The lists of the shader for one direction, computed on the CPU: the reference key points
    /// in chunks of `chunk`, each met in ascending or descending order (the shader's is
    /// ascending; the result must not depend on the order or the split), then the lists of the
    /// chunks joined (the shader's `join`).
    fn lists(q: &FeatureSet, r: &FeatureSet, chunk: usize, reverse: bool) -> Vec<u32> {
        let dist = |x: &[u8; DESCRIPTOR_LEN], y: &[u8; DESCRIPTOR_LEN]| -> u32 {
            x.iter().zip(y).map(|(u, v)| (i32::from(*u) - i32::from(*v)).pow(2) as u32).sum()
        };
        let count = r.descriptors.len().div_ceil(chunk).max(1);
        let mut words = Vec::new();
        for dq in &q.descriptors {
            let mut joined = [EMPTY; LIST];
            for c in 0..count {
                let mut t = [EMPTY; LIST];
                let mut order: Vec<usize> = (c * chunk..((c + 1) * chunk).min(r.descriptors.len())).collect();
                if reverse {
                    order.reverse();
                }
                for j in order {
                    update(&mut t, dist(dq, &r.descriptors[j]), r.keypoints[j].location, j as u32);
                }
                for e in t.as_chunks::<3>().0.iter().filter(|e| e[1] != EMPTY) {
                    update(&mut joined, e[0], e[1], e[2]);
                }
            }
            words.extend(joined);
        }
        words
    }

    /// The pieces of a plan cover each direction once, in order, and no shared pass is larger
    /// than the bound, unless one workgroup alone is.
    #[test]
    fn passes_cover_every_key_point_once() {
        let sizes = [(8_860, 9_100), (70, 8_860), (200_000, 90_000), (3, 5), (65, 1 << 23)];
        for passes in [Passes::Shared, Passes::Rows(64), Passes::Rows(50_000)] {
            let plan = plan(&sizes, passes, 65_535 * GROUP);
            for (d, &(nq, _)) in sizes.iter().enumerate() {
                let mut next = 0;
                for p in plan.iter().flatten().filter(|p| p.direction == d) {
                    assert!(p.row0 == next && p.rows > 0, "{passes:?} {p:?}");
                    next += p.rows;
                }
                assert_eq!(next, nq as u64, "{passes:?}, direction {d}");
            }
            for pass in &plan {
                let distances: u64 = pass.iter().map(|p| p.rows * sizes[p.direction].1 as u64).sum();
                let groups: u64 = pass.iter().map(|p| p.rows.div_ceil(GROUP)).sum();
                match passes {
                    Passes::Shared => assert!(distances <= PASS_DISTANCES || groups == 1, "{pass:?}"),
                    Passes::Rows(n) => assert!(pass.len() == 1 && pass[0].rows <= n),
                }
            }
        }
        // The two small pairs of directions share passes.
        assert_eq!(plan(&sizes[..2], Passes::Shared, 1 << 20).len(), 1);
    }

    /// Tier 0, no GPU: two directions of per key point lists, merged by location, give the CPU
    /// kernel's top two of both sides word for word, on the small check cases (ties, equal
    /// descriptors, many key points at one location, an empty side), whatever the split of the
    /// other image into chunks and the order in which a key point meets it.
    #[test]
    fn two_directions_of_key_point_lists_equal_the_one_pass_search() {
        let never = || false;
        // The small cases (the large one is for the device: seconds here in a debug build).
        for case in 0..4 {
            let (a, b) = case_sets(case);
            let (cpu_a, cpu_b) = search::tops(&a, &b, Tiles { a: 3, b: 5 }, &never).unwrap();
            for (chunk, reverse) in [(1 << 20, false), (1 << 20, true), (7, false), (1, true)] {
                let top_a =
                    merge(&lists(&a, &b, chunk, reverse), &a.keypoints, a.header.locations, true).unwrap();
                let top_b =
                    merge(&lists(&b, &a, chunk, reverse), &b.keypoints, b.header.locations, false).unwrap();
                assert_eq!(
                    top_words(&top_a),
                    top_words(&cpu_a),
                    "case {case}, chunk {chunk}, reverse {reverse}"
                );
                assert_eq!(
                    top_words(&top_b),
                    top_words(&cpu_b),
                    "case {case}, chunk {chunk}, reverse {reverse}"
                );
            }
            if case == 0 {
                assert!(search::accept(&cpu_a, &cpu_b).unwrap().len() >= 5, "too few matches: no case");
            }
        }
    }

    /// Tier 0, no GPU: on wgpu's noop device the WGSL of both forms compiles, the bindings
    /// validate, and the two directions dispatch in the asked number of passes.
    #[test]
    fn the_kernel_compiles_and_dispatches_on_the_noop_device() {
        let runner = noop();
        assert!(runner.is_some(), "wgpu's noop device opens");
        let Some(runner) = runner else { return };
        let (a, b) = case_sets(2);
        let cancel = AtomicBool::new(false);
        for product in [Product::Packed, Product::Float] {
            let passes =
                |a, b, rows| tops(&runner, product, a, b, rows, &cancel).map(|(_, stats)| stats.passes);
            assert_eq!(passes(&a, &b, 64), Ok(2 + 3));
            assert_eq!(passes(&a, &b, 1 << 20), Ok(2));
        }
        // An empty side dispatches nothing.
        let (e, f) = case_sets(3);
        assert_eq!(search(&runner, &e, &f, 64, &cancel).unwrap().1.passes, 0);
        // A group whose sets all fit goes in one pass; with a bound below two sets each of its
        // four pairs with two filled sides goes alone, with no binding of a set that left.
        let sets = [&a, &b, &e, &f, &a];
        let pairs = [(0, 1), (1, 4), (0, 2), (3, 1), (4, 0)];
        for (limit, passes) in [(0, 4), (uploaded_bytes(&a), 4), (RESIDENT_BYTES, 1)] {
            let (found, stats) =
                search_pairs_within(&runner, &sets, &pairs, search::Rule::Mutual, limit, &cancel).unwrap();
            assert_eq!((found.len(), stats.passes), (pairs.len(), passes), "limit {limit}");
            // What follows a pair's search names the pair by its place in the whole list.
            let rule = search::Rule::EitherWay;
            let (places, _) =
                search_pairs_then(&runner, &sets, &pairs, rule, limit, &cancel, &|k, _| k).unwrap();
            assert_eq!(places, (0..pairs.len()).collect::<Vec<_>>(), "limit {limit}");
        }
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(search(&runner, &a, &b, 64, &cancel).unwrap_err(), GpuError::Cancelled);
    }

    /// The GPU memory a match group declares ([`group_device_bytes`]) is the most the search of
    /// its pairs holds on the device, as the runner counts it: a declaration below it lets
    /// admission put more on the device than it has. Groups of one and several batches, with
    /// sets that leave and come back, a pair past the bound alone, and empty sides.
    #[test]
    fn declared_device_bytes_are_the_runners_peak() {
        let Some(runner) = noop() else { panic!("wgpu's noop device opens") };
        let cancel = AtomicBool::new(false);
        let cases: Vec<(FeatureSet, FeatureSet)> = (0..4).map(case_sets).collect();
        let sets: Vec<&FeatureSet> = cases.iter().flat_map(|(a, b)| [a, b]).collect();
        let n = sets.len();
        // Every ordered pair three times: more than one batch of [`MOST_PAIRS`].
        let many: Vec<(usize, usize)> = (0..3)
            .flat_map(|_| (0..n).flat_map(move |i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))))
            .collect();
        assert!(many.len() > MOST_PAIRS);
        let few = vec![(0, 1), (1, 4), (0, 6), (7, 1), (4, 0)];
        let counts: Vec<usize> = sets.iter().map(|s| s.keypoints.len()).collect();
        let three = (0..3).map(|k| uploaded_bytes(sets[k])).sum();
        for pairs in [&few, &many] {
            for limit in [0, uploaded_bytes(sets[0]), three, RESIDENT_BYTES] {
                runner.reset_peak();
                search_pairs_within(&runner, &sets, pairs, search::Rule::Mutual, limit, &cancel).unwrap();
                let declared = device_bytes_within(&counts, pairs, limit);
                assert_eq!(runner.peak_bytes(), declared, "{} pairs, limit {limit}", pairs.len());
            }
        }
    }

    /// A runner on wgpu's noop device (shaders compile, bindings and dispatches validate,
    /// nothing is computed).
    fn noop() -> Option<Runner> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::NOOP;
        desc.backend_options.noop = wgpu::NoopBackendOptions { enable: true, ..Default::default() };
        let instance = wgpu::Instance::new(desc);
        let adapter =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::NOOP)).into_iter().next()?;
        let info =
            parallaxcraft_gpu::device::AdapterInfo::of(&craft_gpu_device::Candidate::of(&adapter, None));
        parallaxcraft_gpu::device::open_on(&adapter, info, std::time::Instant::now()).ok().map(Runner::new)
    }
}
