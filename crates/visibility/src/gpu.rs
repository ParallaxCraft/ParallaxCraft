//! The device path of the ray queries (kernel `visibility.rays`, [`crate::rays`]): the index on
//! the device, the queries in passes, the registry entry and the check row (plans/speed.md §S3
//! "Adding a kernel"). The answers are the device's classes; a reader confirms them with
//! [`SurfaceIndex::confirm_segment`], [`SurfaceIndex::confirm_first`] and
//! [`SurfaceIndex::confirm_front`].

use std::ops::Range;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, PoisonError};

use nalgebra::{Matrix3, Rotation3, Vector3};
use parallaxcraft_gpu::check::{KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::{Buffer, PassChain, PassStats, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};

use crate::rays::{
    Beam, CORNER_BYTES, Extra, FIRST_LIST, FIRST_WORDS, FRONT_LIST, Facing, FirstAnswer, FrontAnswer,
    KERNEL_ID, KERNEL_VERSION, Layout, NODE_BYTES, OrientedBox, Ray, RayService, SLOT_BYTES, Segment,
    SegmentAnswer, Target, encode_beam, encode_ray, encode_segment, first_answer, front_answer, origin_words,
    segment_answer, shared_origin,
};
use crate::{Seen, SurfaceIndex};

const WGSL: &str = include_str!("rays.wgsl");
/// The invocations of a workgroup.
const GROUP: u64 = 64;
/// The queries of one upload: 32 MiB of queries and 8 or 16 MiB of answers.
const CHUNK: usize = 1 << 20;
/// The most bytes of the state words of one upload, when the index has more than one part.
const STATE_BYTES: usize = 32 << 20;
/// The flags of a dispatch: the first part of the index (no state yet), the last (the answer).
const FIRST: u32 = 1;
const LAST: u32 = 2;
/// The queries of one pass of a reader: well under a second on any device.
pub const PASS_QUERIES: u64 = 1 << 16;

/// The registry entry: the GPU variant (the index and a chunk of queries on the device) and the
/// CPU variant (the CPU operation).
pub fn entry() -> Result<KernelEntry, RegistryError> {
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: ResourceRequest::gpu(512 << 20, 512 << 20),
            },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(256 << 20) },
        ],
    })
}

/// What a device path did: the queries, those the CPU decided (the cost of the guard band), and
/// the pass loops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub queries: u64,
    pub close: u64,
    /// The pass loops, summed; `None` before the first.
    pub stats: Option<PassStats>,
}

impl Counts {
    /// The share of queries that the CPU decided.
    pub fn close_share(&self) -> f64 {
        self.close as f64 / self.queries.max(1) as f64
    }
}

/// Adds loop `s` to `sum`. A loop of no pass ran nothing and adds nothing: it has no device
/// time, and a sum has one only where all its loops have.
fn add_loop(sum: &mut Option<PassStats>, s: PassStats) {
    if s.passes > 0 {
        *sum = Some(sum.map_or(s, |t| t + s));
    }
}

/// The index of the ray queries on the device of one runner: its layout and the buffers of its
/// parts. Its buffers are read only, and the runner it was made on is the one to query it with.
#[derive(Debug)]
pub struct DeviceIndex {
    layout: Layout,
    /// The nodes, slots and corners of each part; none for an empty index (the host answers).
    parts: Vec<[Buffer; 3]>,
}

impl DeviceIndex {
    /// The index on the device, in parts that each fit a binding of the device (rays.rs "The
    /// parts"); `TooLarge` when it is outside the domain of the device numbers, `OutOfMemory`
    /// when the device does not hold it (the caller runs the CPU variant).
    pub fn new(runner: &Runner, index: &SurfaceIndex) -> Result<Self, GpuError> {
        Self::in_parts(runner, index, u64::MAX)
    }

    /// [`DeviceIndex::new`] with parts of at most `part_bytes` per binding (the check row's
    /// split case); the answers are the same for any part size.
    pub fn in_parts(runner: &Runner, index: &SurfaceIndex, part_bytes: u64) -> Result<Self, GpuError> {
        let limits = runner.limits();
        let binding = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let mut layout = Layout::split(index, part_bytes.min(binding))?;
        let storage = wgpu::BufferUsages::STORAGE;
        // The host keeps no copy of a part once it is on the device (the host answers from the
        // layout only when it has no part).
        let parts = std::mem::take(&mut layout.parts)
            .into_iter()
            .map(|p| {
                Ok([
                    runner.upload("rays.nodes", &words_bytes(&p.nodes), storage)?,
                    runner.upload("rays.slots", &words_bytes(&p.slots), storage)?,
                    runner.upload("rays.corners", &words_bytes(&p.corners), storage)?,
                ])
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        Ok(Self { layout, parts })
    }

    /// The device bytes of an index of so many vertices and faces, at least (a vertex at the
    /// border of two parts is in both); its layout takes as many on the host while it is made,
    /// and its largest array once more.
    pub fn memory(vertices: u64, faces: u64) -> u64 {
        SurfaceIndex::node_count(faces) * NODE_BYTES + faces * SLOT_BYTES + vertices * CORNER_BYTES
    }

    /// The device bytes of its parts.
    pub fn bytes(&self) -> u64 {
        self.parts.iter().flatten().map(Buffer::len).sum()
    }
}

/// The ray queries on the device of `runner`, over one index.
#[derive(Debug)]
pub struct GpuRays<'a> {
    runner: &'a Runner,
    index: Arc<DeviceIndex>,
    pass_queries: u64,
    cancel: &'a AtomicBool,
    counts: Mutex<Counts>,
}

fn words_bytes<const W: usize>(words: &[[u32; W]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * W * 4);
    for w in words.iter().flatten() {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

/// The state words of a query of `entry` between two parts of the index: the flags of a
/// segment; the flags with the list count, best face, its `t` interval, the least lower `t` let
/// go and the list of a first hit; the flags, count and list of a front-hits query.
fn state_words(entry: &str) -> usize {
    match entry {
        "segment" => 1,
        "first_hit" => 5 + 2 * FIRST_LIST,
        _ => 2 + 3 * FRONT_LIST,
    }
}

/// The answer words of a query of `entry`: [`FIRST_WORDS`] of a first hit, else two.
fn answer_words(entry: &str) -> usize {
    if entry == "first_hit" { FIRST_WORDS } else { 2 }
}

impl<'a> GpuRays<'a> {
    /// The queries over `index` made on the device here ([`DeviceIndex::new`]).
    pub fn new(
        runner: &'a Runner,
        index: &SurfaceIndex,
        pass_queries: u64,
        cancel: &'a AtomicBool,
    ) -> Result<Self, GpuError> {
        Self::in_parts(runner, index, pass_queries, cancel, u64::MAX)
    }

    /// [`GpuRays::new`] with parts of at most `part_bytes` per binding ([`DeviceIndex::in_parts`]).
    pub fn in_parts(
        runner: &'a Runner,
        index: &SurfaceIndex,
        pass_queries: u64,
        cancel: &'a AtomicBool,
        part_bytes: u64,
    ) -> Result<Self, GpuError> {
        let index = Arc::new(DeviceIndex::in_parts(runner, index, part_bytes)?);
        Ok(Self::on(runner, index, pass_queries, cancel))
    }

    /// The queries over an index already on the device of `runner` (made there: its buffers are
    /// that device's).
    pub fn on(
        runner: &'a Runner,
        index: Arc<DeviceIndex>,
        pass_queries: u64,
        cancel: &'a AtomicBool,
    ) -> Self {
        Self { runner, index, pass_queries, cancel, counts: Mutex::new(Counts::default()) }
    }

    /// The parts of the index on the device.
    pub fn part_count(&self) -> usize {
        self.index.parts.len()
    }

    /// What the device path did so far.
    pub fn counts(&self) -> Counts {
        *self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The answers of `count` queries from entry point `entry`, `query(i)` the words of query
    /// `i`, `answer` reading the answer words of one (two for all but a first hit, the rest
    /// zero), and the pass loop. The queries are encoded straight into the upload and the
    /// answers read where they are mapped (pxc-mu89: three copies on the host before). With
    /// `origin` (a first-hit batch whose queries all have those origin words, rays.rs "One
    /// origin") the upload holds the four last words of each query, the origin is in the
    /// uniform, and the device reads the same query.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch<T>(
        &self,
        entry: &str,
        count: usize,
        query: impl Fn(usize) -> [u32; 8],
        origin: Option<[u32; 3]>,
        extra: &Extra,
        answers: &mut Vec<T>,
        mut answer: impl FnMut([u32; FIRST_WORDS]) -> Result<T, GpuError>,
    ) -> Result<PassStats, GpuError> {
        let two = |w: [u32; 2]| [w[0], w[1], 0, 0, 0, 0];
        if self.index.parts.is_empty() {
            let host = |q: &[u32; 8]| match entry {
                "segment" => two(crate::rays::segment::<f32>(&self.index.layout, q)),
                "first_hit" => crate::rays::first_hit::<f32>(&self.index.layout, q, 0.0),
                _ => two(crate::rays::front_hits::<f32>(&self.index.layout, extra, q)),
            };
            answers.reserve(count);
            for i in 0..count {
                answers.push(answer(host(&query(i)))?);
            }
            return Ok(PassStats::default());
        }
        let runner = self.runner;
        let storage = wgpu::BufferUsages::STORAGE;
        let width = answer_words(entry);
        let chunk_len = self.chunk_len(entry);
        answers.reserve(count);
        let mut stats = None;
        for start in (0..count).step_by(chunk_len) {
            let chunk = start..(start + chunk_len).min(count);
            let width_q = if origin.is_some() { 16 } else { 32 };
            let q = runner.upload_with(
                "rays.queries",
                (chunk.len() * width_q) as u64,
                storage,
                |at, block| {
                    // A block is whole queries: its bytes and its start are multiples of 32 (of 16
                    // from one origin).
                    if origin.is_some() {
                        for (j, bytes) in block.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                            let w = query(chunk.start + at / 16 + j);
                            for (b, w) in
                                bytes.as_chunks_mut::<4>().0.iter_mut().zip([w[4], w[5], w[6], w[3]])
                            {
                                *b = w.to_le_bytes();
                            }
                        }
                        return;
                    }
                    for (j, bytes) in block.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        let w = query(chunk.start + at / 32 + j);
                        for (b, w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(w) {
                            *b = w.to_le_bytes();
                        }
                    }
                },
            )?;
            let out = self.answer_buffer(entry, chunk.len())?;
            if let Some(s) = self.walk(None, entry, chunk.len(), &q, &out, origin, extra, 0.0)? {
                add_loop(&mut stats, s);
            }
            runner.download_with(&out, |bytes| {
                for b in bytes.chunks_exact(width * 4).take(chunk.len()) {
                    let mut w = [0u32; FIRST_WORDS];
                    for (w, x) in w.iter_mut().zip(b.as_chunks::<4>().0) {
                        *w = u32::from_le_bytes(*x);
                    }
                    answers.push(answer(w)?);
                }
                Ok(())
            })?;
        }
        Ok(stats.unwrap_or_default())
    }

    /// The most queries of `entry` in one walk ([`GpuRays::walk`]): their state words between
    /// parts fit [`STATE_BYTES`].
    fn chunk_len(&self, entry: &str) -> usize {
        if self.index.parts.len() <= 1 { CHUNK } else { CHUNK.min(STATE_BYTES / (4 * state_words(entry))) }
    }

    /// A buffer for the answers of `count` queries of `entry`, which a reader can copy out.
    fn answer_buffer(&self, entry: &str, count: usize) -> Result<Buffer, GpuError> {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        self.runner.buffer("rays.answers", (count.max(1) * answer_words(entry) * 4) as u64, usage)
    }

    /// The walk of every part for `count` queries of `entry` whose words are on the device in
    /// `q` (eight words each, or four from the origin words `origin`), their answers into `out`
    /// ([`answer_words`] each), the directions in error by `dir_err` beyond the host's rounding
    /// (rays.rs "A direction made on the device"). At most [`GpuRays::chunk_len`] queries. The
    /// pass loops' sum, `None` when no pass ran or they are `chain`'s, submitted and not waited for.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        mut chain: Option<&mut PassChain<'_>>,
        entry: &str,
        count: usize,
        q: &Buffer,
        out: &Buffer,
        origin: Option<[u32; 3]>,
        extra: &Extra,
        dir_err: f32,
    ) -> Result<Option<PassStats>, GpuError> {
        let runner = self.runner;
        if count > self.chunk_len(entry) {
            return Err(GpuError::Kernel(format!("{KERNEL_ID}: a walk of {count} {entry} queries")));
        }
        let pipeline = runner.pipeline(&format!("{KERNEL_ID}/{entry}"), WGSL, entry)?;
        let max_pass = u64::from(runner.limits().max_compute_workgroups_per_dimension) * GROUP;
        let pass_queries = self.pass_queries.clamp(1, max_pass);
        let storage = wgpu::BufferUsages::STORAGE;
        let stride = state_words(entry);
        let last = self.index.parts.len().saturating_sub(1);
        // The state words of the queries between parts; one word (never read) for an index of
        // one part.
        let state_len = if last == 0 { 4 } else { (count * stride * 4) as u64 };
        let state = runner.buffer("rays.state", state_len, storage)?;
        let params =
            runner.buffer("rays.params", 128, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
        let mut stats = None;
        for (k, [nodes, slots, corners]) in self.index.parts.iter().enumerate() {
            let bind = runner.scoped(|| {
                runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(KERNEL_ID),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: nodes.binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: slots.binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: corners.binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: q.binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: out.binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: params.binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: state.binding() },
                    ],
                })
            })?;
            let flags = if k == 0 { FIRST } else { 0 } | if k == last { LAST } else { 0 };
            let record = |encoder: &mut wgpu::CommandEncoder, range: Range<u64>| {
                if k == 0 && range.start == 0 {
                    // A pooled buffer holds old answers: an answer never written reads 0.
                    encoder.clear_buffer(out.wgpu(), 0, None);
                }
                let count = (range.end - range.start) as u32;
                let mut words = vec![
                    count,
                    range.start as u32,
                    self.index.layout.radius.to_bits(),
                    extra.abs_term.to_bits(),
                ];
                words.extend(extra.vol.iter().flatten().map(|v| v.to_bits()));
                words.extend([extra.merge.to_bits(), u32::from(extra.any_facing), flags, stride as u32]);
                words.extend(origin.unwrap_or_default());
                words.push(u32::from(origin.is_some()));
                words.extend([dir_err.to_bits(), 0, 0, 0]);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                // Written on the queue before this pass's commands, after the earlier passes.
                runner.queue().write_buffer(params.wgpu(), 0, &bytes);
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(KERNEL_ID),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(u64::from(count).div_ceil(GROUP) as u32, 1, 1);
                Ok(())
            };
            match chain.as_deref_mut() {
                Some(chain) => chain.run_passes(count as u64, pass_queries, self.cancel, record)?,
                None => {
                    let s = runner.run_passes(count as u64, pass_queries, self.cancel, record, |_, _| {})?;
                    add_loop(&mut stats, s);
                }
            }
        }
        Ok(stats)
    }

    /// The first hits of `count` queries, `query(i)` the words of query `i` (from the origin
    /// words `origin`, when they all start there), added to `answers` as they are read.
    fn first_hit_answers(
        &self,
        count: usize,
        query: impl Fn(usize) -> [u32; 8],
        origin: Option<[f32; 3]>,
        answers: &mut Vec<FirstAnswer>,
    ) -> Result<(), GpuError> {
        let mut close = 0;
        let stats = self.dispatch(
            "first_hit",
            count,
            query,
            origin.map(|o| o.map(f32::to_bits)),
            &Extra::default(),
            answers,
            |w| {
                let a = first_answer(w)?;
                close += usize::from(a == FirstAnswer::Close);
                Ok(a)
            },
        )?;
        self.count(count, close, stats);
        Ok(())
    }

    fn count(&self, queries: usize, close: usize, stats: PassStats) {
        let mut c = self.counts.lock().unwrap_or_else(PoisonError::into_inner);
        c.queries += queries as u64;
        c.close += close as u64;
        add_loop(&mut c.stats, stats);
    }
}

/// The calls of a reader that keeps its queries and answers on the device and adds its own
/// kernels between them (the colour pass's texel rays, `parallaxcraft-texture`): the queries
/// are on the device, the answers stay there, and the reader adds what the CPU decided to the
/// counts ([`GpuRays::add_counts`]).
impl GpuRays<'_> {
    /// The runner of the device.
    pub fn runner(&self) -> &Runner {
        self.runner
    }

    /// The cancel flag of the task.
    pub fn cancel(&self) -> &AtomicBool {
        self.cancel
    }

    /// Whether the index is on the device: an empty index has no part, and the host answers.
    pub fn on_device(&self) -> bool {
        !self.index.parts.is_empty()
    }

    /// The most queries of one call of [`GpuRays::segments_on_device`] and
    /// [`GpuRays::first_hits_on_device`].
    pub fn most_queries(&self) -> usize {
        self.chunk_len("first_hit").min(self.chunk_len("segment"))
    }

    /// The origin words of a query from `origin` (relative to the index centre).
    pub fn origin_words(&self, origin: &Vector3<f64>) -> [f32; 3] {
        origin_words(&self.index.layout, origin)
    }

    /// The eight words of a segment query as the device reads it.
    pub fn segment_words(&self, q: &Segment) -> [u32; 8] {
        encode_segment(&self.index.layout, q)
    }

    /// The answers of `count` segment queries whose words ([`GpuRays::segment_words`]) are in
    /// `queries`: a buffer of two words a query, on the device once the passes submitted on `chain`
    /// have run.
    pub fn segments_on_device(
        &self,
        chain: &mut PassChain<'_>,
        count: usize,
        queries: &Buffer,
    ) -> Result<Buffer, GpuError> {
        let out = self.answer_buffer("segment", count)?;
        self.walk(Some(chain), "segment", count, queries, &out, None, &Extra::default(), 0.0)?;
        Ok(out)
    }

    /// The answers of `count` first-hit queries from the origin words `origin` whose directions
    /// and range ends are in `beams` (four words a query: the direction, then the end of the
    /// range; a range end not above zero makes the query close), each direction within
    /// `dir_err` per component of the CPU's beyond the host's rounding (rays.rs "A direction
    /// made on the device"): a buffer of [`FIRST_WORDS`] words a query, on the device once the
    /// passes submitted on `chain` have run.
    pub fn first_hits_on_device(
        &self,
        chain: &mut PassChain<'_>,
        count: usize,
        origin: [f32; 3],
        beams: &Buffer,
        dir_err: f32,
    ) -> Result<Buffer, GpuError> {
        let out = self.answer_buffer("first_hit", count)?;
        let o = Some(origin.map(f32::to_bits));
        self.walk(Some(chain), "first_hit", count, beams, &out, o, &Extra::default(), dir_err)?;
        Ok(out)
    }

    /// Adds `queries` asked, `close` of them decided on the CPU, and the pass loops `stats` to the
    /// counts.
    pub fn add_counts(&self, queries: u64, close: u64, stats: Option<PassStats>) {
        let mut c = self.counts.lock().unwrap_or_else(PoisonError::into_inner);
        c.queries += queries;
        c.close += close;
        if let Some(s) = stats {
            add_loop(&mut c.stats, s);
        }
    }
}

impl RayService for GpuRays<'_> {
    fn segments(&self, queries: &[Segment]) -> Result<Vec<SegmentAnswer>, GpuError> {
        let mut out = Vec::new();
        let stats = self.dispatch(
            "segment",
            queries.len(),
            |i| encode_segment(&self.index.layout, &queries[i]),
            None,
            &Extra::default(),
            &mut out,
            |w| segment_answer([w[0], w[1]]),
        )?;
        self.count(out.len(), out.iter().filter(|a| **a == SegmentAnswer::Close).count(), stats);
        Ok(out)
    }

    fn first_hits(&self, rays: &[Ray]) -> Result<Vec<FirstAnswer>, GpuError> {
        let mut out = Vec::new();
        match shared_origin(&self.index.layout, rays) {
            Some(o) => self.first_hit_answers(
                rays.len(),
                |i| encode_beam(&o, &rays[i].dir, rays[i].t_max),
                Some(o),
                &mut out,
            )?,
            None => self.first_hit_answers(
                rays.len(),
                |i| encode_ray(&self.index.layout, &rays[i]),
                None,
                &mut out,
            )?,
        }
        Ok(out)
    }

    /// The answers are read where they are mapped into `answers`, with no vector of their own.
    fn first_hits_from(
        &self,
        origin: &Vector3<f64>,
        beams: &[Beam],
        answers: &mut Vec<FirstAnswer>,
    ) -> Result<(), GpuError> {
        if !origin.iter().all(|v| v.is_finite()) {
            let rays: Vec<Ray> = beams.iter().map(|b| b.from(origin)).collect();
            answers.extend(self.first_hits(&rays)?);
            return Ok(());
        }
        let o = origin_words(&self.index.layout, origin);
        self.first_hit_answers(
            beams.len(),
            |i| encode_beam(&o, &beams[i].dir, beams[i].t_max),
            Some(o),
            answers,
        )
    }

    fn front_hits(
        &self,
        rays: &[Ray],
        volume: &OrientedBox,
        merge: f64,
        facing: Facing,
    ) -> Result<Vec<FrontAnswer>, GpuError> {
        let extra = Extra::of(&self.index.layout, volume, merge, facing, rays);
        let mut out = Vec::new();
        let stats = self.dispatch(
            "front_hits",
            rays.len(),
            |i| encode_ray(&self.index.layout, &rays[i]),
            None,
            &extra,
            &mut out,
            |w| front_answer([w[0], w[1]]),
        )?;
        self.count(out.len(), out.iter().filter(|a| **a == FrontAnswer::Close).count(), stats);
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// The check row and its cases.

/// The check row of the kernel.
#[derive(Debug)]
pub struct Check;

/// The check row of the kernel, for the table.
pub static CHECK: Check = Check;

/// The cases of the check row (the tier-0 guard test runs the same scenes).
pub(crate) const CASES: &[&str] = &[
    "the colour scene: a front square over a back square, three cameras",
    "rays through shared edges and vertices, a tilted grid, points on faces and their edges",
    "grazing rays and sliver faces",
    "a second surface just in front of and just behind the target, a fin",
    "an empty index, and queries the device cannot take",
    "random triangles, some without area, in a rotated box",
];

/// The parts of the check's split run: a first, a middle and a last part at least.
pub(crate) const SPLIT_PARTS: u64 = 3;
/// The least pass of the split run: each part is a pass loop of its own, so the self-test's
/// small passes would multiply by the parts (case 0: 6040 passes and 0.55 s on the development GPU
/// instead of 1208); passes of this size still put a segment batch of case 0 in two passes.
const SPLIT_PASS: u64 = 4096;

/// The part size of the check's split run: the largest array of `index` in one part over
/// [`SPLIT_PARTS`], so a tree of more than a few leaves is cut into at least that many parts.
pub(crate) fn split_bytes(index: &SurfaceIndex) -> Result<u64, GpuError> {
    let whole = Layout::of(index)?;
    let largest = whole.parts.iter().map(|p| {
        (p.nodes.len() as u64 * crate::rays::NODE_BYTES)
            .max(p.slots.len() as u64 * crate::rays::SLOT_BYTES)
            .max(p.corners.len() as u64 * crate::rays::CORNER_BYTES)
    });
    Ok(largest.max().unwrap_or(0) / SPLIT_PARTS)
}

/// The facings of the front hits that the check asks, in the order of its answers.
pub(crate) const FACINGS: [Facing; 2] = [Facing::Front, Facing::Any];

/// One case: a surface, the queries of the three kinds, the box and merge distance of the
/// front hits.
pub(crate) struct Case {
    pub index: SurfaceIndex,
    pub segments: Vec<Segment>,
    pub rays: Vec<Ray>,
    pub tops: Vec<Ray>,
    pub volume: OrientedBox,
    pub merge: f64,
}

/// A fixed generator, so a case is the same on every node.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }

    fn point(&mut self, h: f64) -> Vector3<f64> {
        Vector3::new(self.range(-h, h), self.range(-h, h), self.range(-h, h))
    }
}

#[derive(Default)]
struct Mesh {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
}

impl Mesh {
    /// A square grid of `step × step` cells around `centre`, spanned by `ex` and `ey` with
    /// half size `half`; its normals are `ey × ex`.
    fn grid(&mut self, centre: [f64; 3], ex: [f64; 3], ey: [f64; 3], half: f64, step: usize) {
        let base = self.positions.len() as u32;
        let n = step + 1;
        let s = |k: usize| -half + 2.0 * half * k as f64 / step as f64;
        for j in 0..n {
            for i in 0..n {
                self.positions.push([0, 1, 2].map(|a| centre[a] + ex[a] * s(i) + ey[a] * s(j)));
            }
        }
        let at = |i: usize, j: usize| base + (j * n + i) as u32;
        for j in 0..step {
            for i in 0..step {
                self.faces.push([at(i, j), at(i, j + 1), at(i + 1, j)]);
                self.faces.push([at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)]);
            }
        }
    }

    fn tri(&mut self, a: Vector3<f64>, b: Vector3<f64>, c: Vector3<f64>) {
        let base = self.positions.len() as u32;
        self.positions.extend([a, b, c].map(|v| [v.x, v.y, v.z]));
        self.faces.push([base, base + 1, base + 2]);
    }

    fn index(&self) -> SurfaceIndex {
        // A case is built from finite values: the index never refuses it.
        SurfaceIndex::new(&self.positions, &self.faces).unwrap_or_else(|_| empty())
    }

    /// Segments from each centre to every vertex, the vertex as the target.
    fn to_vertices(&self, centres: &[Vector3<f64>]) -> Vec<Segment> {
        let mut holder = vec![None; self.positions.len()];
        for (f, t) in self.faces.iter().enumerate().rev() {
            for &v in t {
                holder[v as usize] = Some(f as u32);
            }
        }
        let mut out = Vec::new();
        for c in centres {
            for (v, p) in self.positions.iter().enumerate() {
                if let Some(face) = holder[v] {
                    let target = Target::Vertex { vertex: v as u32, face };
                    out.push(Segment { centre: *c, point: Vector3::from(*p), target });
                }
            }
        }
        out
    }

    /// Segments from each centre to points on every `step`-th face, the face as the target: its
    /// centroid, and with `edges` a point on its first edge (a neighbour meets the ray at the
    /// end too) and a point a millionth of the face from its first corner.
    fn to_faces(&self, centres: &[Vector3<f64>], step: usize, edges: bool) -> Vec<Segment> {
        let mut out = Vec::new();
        for c in centres {
            for (f, t) in self.faces.iter().enumerate().step_by(step) {
                let [a, b, d] = t.map(|v| Vector3::from(self.positions[v as usize]));
                let target = Target::Face { face: f as u32 };
                let points = [(a + b + d) / 3.0, (a + b) / 2.0, a + ((b - a) + (d - a)) * 1e-6];
                for point in points.into_iter().take(if edges { 3 } else { 1 }) {
                    out.push(Segment { centre: *c, point, target });
                }
            }
        }
        out
    }
}

fn empty() -> SurfaceIndex {
    SurfaceIndex {
        vertices: Vec::new(),
        triangles: Vec::new(),
        nodes: Vec::new(),
        order: Vec::new(),
        centre: Vector3::zeros(),
        scale: 0.0,
    }
}

fn rays_to(centres: &[Vector3<f64>], points: &[Vector3<f64>], t_max: f64) -> Vec<Ray> {
    centres.iter().flat_map(|c| points.iter().map(move |p| Ray { origin: *c, dir: p - c, t_max })).collect()
}

fn lattice(h: f64, n: usize, z: f64) -> Vec<Vector3<f64>> {
    let s = |k: usize| -h + 2.0 * h * k as f64 / (n - 1) as f64;
    (0..n * n).map(|k| Vector3::new(s(k % n), s(k / n), z)).collect()
}

fn down_rays(points: &[Vector3<f64>], z: f64, t_max: f64) -> Vec<Ray> {
    points.iter().map(|p| Ray { origin: Vector3::new(p.x, p.y, z), dir: Vector3::z(), t_max }).collect()
}

fn aligned(centre: [f64; 3], half: [f64; 3]) -> OrientedBox {
    OrientedBox { centre: Vector3::from(centre), axes: Matrix3::identity(), half: Vector3::from(half) }
}

/// Case `k` of [`CASES`].
pub(crate) fn case(k: usize) -> Case {
    let mut m = Mesh::default();
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    match k {
        0 => {
            m.grid([0.0, 0.0, 0.0], x, y, 0.48, 10);
            m.grid([0.0, 0.0, 1.0], x, y, 2.0, 20);
            let centres =
                [Vector3::new(0.0, 0.0, -5.0), Vector3::new(0.7, -0.3, -4.0), Vector3::new(-1.5, 1.0, -6.0)];
            // Off the grid lines (case 1 has the rays through edges and vertices).
            let tops = down_rays(&lattice(2.17, 23, 0.0), -3.0, 6.0);
            let mut segments = m.to_vertices(&centres);
            segments.extend(m.to_faces(&centres, 1, false));
            Case {
                index: m.index(),
                segments,
                rays: rays_to(&centres, &lattice(2.2, 30, 1.0), 3.0),
                tops,
                volume: aligned([0.0, 0.0, 0.5], [1.5, 1.5, 1.0]),
                merge: 6e-9,
            }
        }
        1 => {
            m.grid([0.0, 0.0, 0.0], x, y, 1.0, 8);
            m.grid([0.3, -0.2, 0.8], [0.8, 0.6, 0.0], [-0.36, 0.48, 0.8], 0.7, 7);
            // The vertices, the midpoints of the edges and the centroids, exactly in f64.
            let mut points = Vec::new();
            for f in &m.faces {
                let [a, b, c] = f.map(|v| Vector3::from(m.positions[v as usize]));
                points.extend([a, (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0, (a + b + c) / 3.0]);
            }
            let centres =
                [Vector3::new(0.0, 0.0, -4.0), Vector3::new(2.5, 1.0, -3.0), Vector3::new(-1.0, -2.5, -2.5)];
            let mut segments = m.to_vertices(&centres);
            segments.extend(m.to_faces(&centres, 2, true));
            // Points on the surface with no target: the occlusion-only query meets them.
            segments.extend(points.iter().step_by(3).map(|p| Segment {
                centre: centres[0],
                point: *p,
                target: Target::None,
            }));
            Case {
                index: m.index(),
                segments,
                rays: rays_to(&centres, &points, 3.0),
                tops: down_rays(&points, -2.0, 4.0),
                volume: aligned([0.0, 0.0, 0.4], [1.2, 1.2, 1.0]),
                merge: 4e-9,
            }
        }
        2 => {
            m.grid([0.0, 0.0, 0.0], x, y, 1.0, 6);
            let mut slivers = Vec::new();
            for (i, eps) in [1e-3, 1e-6, 1e-9, 0.0].into_iter().enumerate() {
                let yy = -0.6 + 0.4 * i as f64;
                let (a, b) = (Vector3::new(-0.5, yy, 0.3), Vector3::new(0.5, yy, 0.3));
                let c = Vector3::new(0.1, yy + eps, 0.3 + eps);
                m.tri(a, b, c);
                slivers.push((a + b + c) / 3.0);
                // A needle: a face whose edges are a millionth of the others.
                let n0 = Vector3::new(0.7, yy, -0.2);
                m.tri(n0, n0 + Vector3::new(1e-6, 0.0, 0.0), n0 + Vector3::new(0.0, 1e-6, 1e-7));
                slivers.push(n0);
            }
            let mut rays = Vec::new();
            for theta in [0.0, 1e-12, 1e-9, 1e-6, 1e-3, 0.1] {
                for h in [0.0, 1e-9, 1e-6, 1e-3, 0.3] {
                    for k in 0..5 {
                        let yy = -0.8 + 0.4 * k as f64;
                        let dir = Vector3::new(f64::cos(theta), 0.05 * k as f64, -f64::sin(theta));
                        rays.push(Ray { origin: Vector3::new(-1.5, yy, h), dir, t_max: 3.0 });
                    }
                }
            }
            let centres =
                [Vector3::new(0.0, 0.0, -3.0), Vector3::new(-3.0, 0.2, 1e-6), Vector3::new(2.0, -0.1, 0.31)];
            rays.extend(rays_to(&centres, &slivers, 3.0));
            let tops = down_rays(
                &slivers.iter().chain(&lattice(1.1, 9, 0.0)).copied().collect::<Vec<_>>(),
                -1.0,
                3.0,
            );
            let mut segments = m.to_vertices(&centres);
            segments.extend(m.to_faces(&centres, 1, true));
            Case {
                index: m.index(),
                segments,
                rays,
                tops,
                volume: aligned([0.0, 0.0, 0.2], [1.0, 1.0, 0.5]),
                merge: 3e-9,
            }
        }
        3 => {
            m.grid([0.0, 0.0, 1.0], x, y, 1.0, 6);
            let target = m.positions.len();
            for (k, d) in [-1e-3, -1e-6, -1e-9, 1e-9, 1e-6, 1e-3].into_iter().enumerate() {
                m.grid([-0.75 + 0.3 * k as f64, 0.1, 1.0 + d], x, y, 0.15, 2);
            }
            // A fin across the surface at its border, as the colour pass adds them.
            m.grid([0.9, 0.0, 0.9], z, y, 0.3, 2);
            let centres =
                [Vector3::new(0.0, 0.0, -4.0), Vector3::new(1.5, 0.5, -3.5), Vector3::new(-2.0, 0.3, -3.0)];
            let mut segments = m.to_vertices(&centres);
            segments
                .retain(|s| matches!(s.target, Target::Vertex { vertex, .. } if (vertex as usize) < target));
            let first_square = 2 * 6 * 6;
            segments.extend(
                m.to_faces(&centres, 1, true)
                    .into_iter()
                    .filter(|s| matches!(s.target, Target::Face { face } if (face as usize) < first_square)),
            );
            Case {
                index: m.index(),
                segments,
                rays: rays_to(&centres, &lattice(1.05, 25, 1.0), 3.0),
                tops: down_rays(&lattice(1.05, 25, 0.0), -1.0, 3.0),
                volume: aligned([0.0, 0.0, 0.75], [1.1, 1.1, 0.5]),
                merge: 3e-9,
            }
        }
        4 => {
            let c = Vector3::new(0.0, 0.0, -2.0);
            let p = Vector3::new(0.3, 0.1, 1.0);
            let segments = vec![
                Segment { centre: c, point: p, target: Target::None },
                Segment { centre: c, point: c, target: Target::None },
                Segment { centre: c, point: Vector3::new(f64::NAN, 0.0, 0.0), target: Target::None },
            ];
            let rays = vec![
                Ray { origin: c, dir: p - c, t_max: 2.0 },
                Ray { origin: c, dir: Vector3::zeros(), t_max: 2.0 },
                Ray { origin: c, dir: p - c, t_max: f64::INFINITY },
                Ray { origin: c, dir: p - c, t_max: -1.0 },
            ];
            Case {
                index: empty(),
                segments,
                tops: rays.clone(),
                rays,
                volume: aligned([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                merge: 1e-9,
            }
        }
        _ => {
            let mut rng = Lcg(17);
            for f in 0..2000 {
                let a = rng.point(1.0);
                let scale = 10f64.powf(rng.range(-4.0, -0.5));
                let b = a + rng.point(1.0) * scale;
                let c = if f % 50 == 0 { a + (b - a) * 0.5 } else { a + rng.point(1.0) * scale };
                m.tri(a, b, c);
            }
            let centres: Vec<Vector3<f64>> = (0..4).map(|_| rng.point(1.0).normalize() * 3.0).collect();
            let mut segments = m.to_vertices(&centres[..1]);
            segments.truncate(1500);
            segments.extend(m.to_faces(&centres[1..2], 4, false));
            let points: Vec<Vector3<f64>> = (0..500).map(|_| rng.point(1.0)).collect();
            let rotation = Rotation3::from_euler_angles(0.3, -0.2, 0.7).into_inner();
            Case {
                index: m.index(),
                segments,
                rays: rays_to(&centres, &points, 2.0),
                tops: down_rays(&lattice(1.2, 30, 0.0), -3.0, 6.0),
                volume: OrientedBox {
                    centre: Vector3::new(0.05, -0.02, 0.0),
                    axes: rotation,
                    half: Vector3::repeat(0.8),
                },
                merge: 6e-9,
            }
        }
    }
}

/// The CPU operation's answers of a case: seen codes, first-hit faces, front faces and layers
/// (`u32::MAX`: none).
pub(crate) fn cpu_answers(c: &Case) -> [Vec<u32>; 4] {
    let seen = c
        .segments
        .iter()
        .map(|q| match q.target {
            Target::Vertex { face, .. } | Target::Face { face } => {
                c.index.face_point_visible(&q.centre, &q.point, face)
            }
            Target::None => c.index.point_visible(&q.centre, &q.point),
        })
        .map(seen_code)
        .collect();
    let first = c
        .rays
        .iter()
        .map(|r| {
            c.index.first_hit(&r.origin, &r.dir, f64::MIN_POSITIVE, r.t_max).map_or(u32::MAX, |h| h.face)
        })
        .collect();
    let front: Vec<_> = FACINGS
        .into_iter()
        .flat_map(|facing| {
            c.tops.iter().map(move |r| {
                c.index.front_hits(&r.origin, &r.dir, r.t_max, c.merge, facing, |x| c.volume.contains(x))
            })
        })
        .collect();
    [
        seen,
        first,
        front.iter().map(|f| f.map_or(u32::MAX, |f| f.face)).collect(),
        front.iter().map(|f| f.map_or(0, |f| f.layers)).collect(),
    ]
}

/// The answers of a ray service on a case, confirmed on the CPU, in the form of
/// [`cpu_answers`]. With `beams` the first hits are asked a run of rays of one origin at a time
/// (rays.rs "One origin"), else all at once.
pub(crate) fn confirmed_answers(
    c: &Case,
    service: &dyn RayService,
    beams: bool,
) -> Result<[Vec<u32>; 4], GpuError> {
    let seen = service
        .segments(&c.segments)?
        .into_iter()
        .zip(&c.segments)
        .map(|(a, q)| seen_code(c.index.confirm_segment(q, a)))
        .collect();
    let first_answers = if beams {
        let mut out = Vec::with_capacity(c.rays.len());
        for run in c.rays.chunk_by(|a, b| a.origin == b.origin) {
            out.extend(service.first_hits(run)?);
        }
        out
    } else {
        service.first_hits(&c.rays)?
    };
    let first = first_answers
        .into_iter()
        .zip(&c.rays)
        .map(|(a, r)| match a {
            // An interval that misses the CPU's t is a wrong answer (a face no CPU answer names).
            FirstAnswer::Hit { face, lo, hi }
                if !c
                    .index
                    .intersect_face(face, &r.origin, &r.dir)
                    .is_some_and(|t| f64::from(lo) <= t && t <= f64::from(hi)) =>
            {
                u32::MAX - 1
            }
            // A finite interval among faces holds the t of the CPU's first hit, which exists.
            FirstAnswer::Among { lo, hi, .. }
                if hi.is_finite()
                    && !c
                        .index
                        .confirm_first(r, a)
                        .is_some_and(|h| f64::from(lo) <= h.t && h.t <= f64::from(hi)) =>
            {
                u32::MAX - 1
            }
            _ => c.index.confirm_first(r, a).map_or(u32::MAX, |h| h.face),
        })
        .collect();
    let mut front = Vec::with_capacity(FACINGS.len() * c.tops.len());
    for facing in FACINGS {
        let answers = service.front_hits(&c.tops, &c.volume, c.merge, facing)?;
        front.extend(
            answers
                .into_iter()
                .zip(&c.tops)
                .map(|(a, r)| c.index.confirm_front(r, &c.volume, c.merge, facing, a)),
        );
    }
    Ok([
        seen,
        first,
        front.iter().map(|f| f.map_or(u32::MAX, |f| f.face)).collect(),
        front.iter().map(|f| f.map_or(0, |f| f.layers)).collect(),
    ])
}

fn seen_code(s: Seen) -> u32 {
    match s {
        Seen::Visible => 0,
        Seen::Occluded => 1,
        Seen::Undecided => 2,
    }
}

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        KERNEL_ID
    }

    /// Decisions only, with CPU confirmation: every answer equals the CPU operation's.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "for every query the confirmed answer is the CPU operation's: the seen class of a segment, \
         the face of the first hit (the CPU's t of a clear one inside its interval), the face and \
         the layer count of the front hits, with the index on the device whole and in parts (its walk one dispatch a part, the state of each query \
         carried between them); the device answers a query clearly only when the CPU's f64 answer \
         is that one (guard band, crates/visibility rays.rs), and a phone-28 surface is checked \
         through the C8 colours"
    }

    fn cases(&self) -> &'static [&'static str] {
        CASES
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [7, 4096]
    }

    /// The case with the index on the device whole, then in at least [`SPLIT_PARTS`] parts in
    /// passes of at least [`SPLIT_PASS`].
    fn run(&self, runner: &Runner, case_index: usize, pass_items: u64) -> Result<Run, GpuError> {
        let c = case(case_index);
        let cancel = AtomicBool::new(false);
        let cpu = cpu_answers(&c);
        let whole = GpuRays::new(runner, &c.index, pass_items, &cancel)?;
        let split = split_bytes(&c.index)?;
        let parts = GpuRays::in_parts(runner, &c.index, pass_items.max(SPLIT_PASS), &cancel, split)?;
        let names = [
            ["segment seen", "first hit face", "front hit face", "front layers"],
            [
                "segment seen, parts",
                "first hit face, parts, one origin",
                "front hit face, parts",
                "front layers, parts",
            ],
        ];
        let mut outputs = Vec::new();
        let mut stats = None;
        // The whole index takes the first hits of a case at once, the parts a run of one origin
        // at a time: both ways of sending them.
        for ((rays, names), beams) in [whole, parts].iter().zip(names).zip([false, true]) {
            let gpu = confirmed_answers(&c, rays, beams)?;
            if let Some(s) = rays.counts().stats {
                add_loop(&mut stats, s);
            }
            outputs.extend(names.into_iter().zip(cpu.clone().into_iter().zip(gpu)).map(
                |(name, (cpu, gpu))| Output { name, values: Values::Decision { cpu, gpu }, valid: None },
            ));
        }
        Ok(Run { outputs, stats: stats.unwrap_or_default() })
    }
}
