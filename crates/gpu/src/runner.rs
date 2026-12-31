//! The compute runner (plans/speed.md §S3 "Runner"; plans/fv/platform.md §3.6 "A kernel runs as
//! many short passes", "Warm runners"): one device, its compiled pipelines by name, a pool of
//! buffers with a size limit, uploads and downloads through staging buffers, and the pass loop.
//!
//! A runner lives as long as its runner process: its pipelines and idle buffers stay warm
//! between tasks. Every method that submits work waits for that work before it returns, also
//! after a cancel or an error, so a buffer that goes back to the pool has no GPU work pending
//! and a new attempt never sees the state of an earlier one unless it writes it first.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use craft_gpu_device::{DeviceHealth, WaitOutcome};

use crate::device::{self, AdapterInfo, DeviceError, Opened};
use crate::error::GpuError;
use crate::setting::GpuSetting;

/// The bytes of idle buffers a runner keeps for reuse, at most.
pub const POOL_LIMIT: u64 = 512 << 20;

/// Submitted passes that have not finished, at most: one runs while the next is recorded.
pub const IN_FLIGHT: usize = 2;

/// The longest one pass may take. A pass is meant to take well under a second (a cancel is
/// answered between passes); a device that does not finish one in this time is treated as
/// stopped, and the attempt fails as a lost device.
pub const PASS_DEADLINE: Duration = Duration::from_secs(10);

/// The time a paced pass loop aims each pass at ([`Runner::run_paced_passes`]): long enough
/// that the device is full and a submission costs little next to it, short enough that a cancel
/// is answered at once and no system watchdog stops a pass on a device many times slower.
pub const PASS_TARGET: Duration = Duration::from_millis(40);

/// The staging bytes of texture uploads written before the runner waits for their copies
/// ([`Runner::texture_array`]): the bound of the staging memory of an upload.
pub const STAGING_BYTES: u64 = 256 << 20;

/// The bytes [`Runner::upload_with`] fills at a time: a block stays in the cache of the core.
pub const FILL_BLOCK: usize = 64 << 10;

/// The copies of a filled staging ([`Runner::fill_staging`]) not submitted yet: per rectangle,
/// its place in the staging, its row stride, and the rectangle (layer, x, y, width, height).
#[derive(Debug, Default)]
pub struct Staged {
    copies: Vec<(usize, usize, [u32; 5])>,
}

/// How a pass loop sizes its passes.
#[derive(Clone, Copy, Debug)]
enum Pace<'a> {
    /// Every pass this many items (the last one the rest).
    Fixed(u64),
    /// From the throughput of the finished passes: the first pass, the most items of one, and
    /// the label the last size is kept under.
    Paced { first: u64, most: u64, last: &'a str },
}

/// The items of the next pass of a paced loop, after a pass of `items` that ran for `ran`:
/// [`PASS_TARGET`] at that pass's rate, at most four times the current size and at most `most`.
fn paced(current: u64, items: u64, ran: Duration, most: u64) -> u64 {
    let rate = items as f64 / ran.as_secs_f64().max(1e-6);
    let aim = (rate * PASS_TARGET.as_secs_f64()) as u64;
    aim.clamp(1, current.saturating_mul(4).min(most).max(1))
}

/// The passes of one loop that are timed by the device, at most (16 bytes of stamps each, read
/// back once at the end of the loop). A loop with more keeps the pass time only.
pub const STAMPED_PASSES: u64 = 1 << 16;

/// What a pass loop did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassStats {
    /// The passes submitted (and finished).
    pub passes: u32,
    /// The items that finished.
    pub items: u64,
    /// From the first submission to the end of the last pass.
    pub time: Duration,
    /// The device's own time of the passes, from its timestamps (plans/fv/platform.md §3.10
    /// rule 7): the sum of each pass's time from its first command to its last. `None` where the
    /// device has no timestamp queries, the loop stopped early, it had more than
    /// [`STAMPED_PASSES`] passes, or the device gave stamps that cannot be right.
    pub device: Option<Duration>,
}

/// The stats of two loops of one run, together (a kernel of several loops): the device time
/// only where both have one.
impl std::ops::Add for PassStats {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            passes: self.passes + other.passes,
            items: self.items + other.items,
            time: self.time + other.time,
            device: self.device.zip(other.device).map(|(a, b)| a + b),
        }
    }
}

impl PassStats {
    /// The GPU time of the loop: the device's time where it has one, else the pass time (an
    /// upper bound of it).
    pub fn gpu_time(&self) -> Duration {
        self.device.unwrap_or(self.time)
    }
}

/// The GPU time of pass loops: the device's own time where it timed a loop, else the loop's
/// pass time (from its first submission to its last pass finished, an upper bound of it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuTime {
    pub total: Duration,
    /// Of `total`, the pass time of the loops the device did not time: all of it on a device
    /// without timestamp queries, zero where the device timed every loop.
    pub pass: Duration,
}

impl GpuTime {
    /// The time from `earlier` to this one (a counter read twice).
    pub fn since(self, earlier: Self) -> Self {
        Self { total: self.total.saturating_sub(earlier.total), pass: self.pass.saturating_sub(earlier.pass) }
    }
}

impl std::ops::Add for GpuTime {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self { total: self.total + other.total, pass: self.pass + other.pass }
    }
}

/// The pass loops of one runner that the device times at once, at most: each loop that runs
/// beside another (several threads on one runner, as the photos of a C2 features batch) writes
/// its stamps into queries of its own, so no loop's stamps are reset or overwritten by another's
/// passes. A loop that finds every group taken runs untimed (its pass time counts).
pub const STAMP_GROUPS: u32 = 16;

/// The timestamp queries of a runner: two per pass in flight, for each of [`STAMP_GROUPS`]
/// loops.
#[derive(Debug)]
struct Stamps {
    set: wgpu::QuerySet,
    /// Nanoseconds per tick.
    period: f64,
    /// The groups of queries that no loop holds, a bit each.
    free: Mutex<u32>,
}

impl Stamps {
    /// A group of queries for one loop, while one is free.
    fn take(&self) -> Option<StampGroup<'_>> {
        let mut free = lock(&self.free);
        let group = free.trailing_zeros();
        (group < STAMP_GROUPS).then(|| {
            *free &= !(1 << group);
            StampGroup { stamps: self, group }
        })
    }
}

/// The queries of one pass loop: its [`IN_FLIGHT`] pairs, free again when it drops.
#[derive(Debug)]
struct StampGroup<'a> {
    stamps: &'a Stamps,
    group: u32,
}

impl StampGroup<'_> {
    /// The first query of the pair of pass slot `slot`.
    fn first(&self, slot: u32) -> u32 {
        (self.group * IN_FLIGHT as u32 + slot) * 2
    }
}

impl Drop for StampGroup<'_> {
    fn drop(&mut self) {
        *lock(&self.stamps.free) |= 1 << self.group;
    }
}

/// The bytes of the resolved stamps of one pass slot (the resolve offset's alignment).
const SLOT_BYTES: u64 = wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;

/// The idle buffers of a runner, and the account of its device bytes ([`Runner::peak_bytes`]).
#[derive(Debug)]
struct Pool {
    free: Vec<(u64, wgpu::BufferUsages, wgpu::Buffer)>,
    bytes: u64,
    limit: u64,
    /// The tasks that keep the idle buffers ([`Runner::keep_idle`]).
    kept: u32,
    /// The bytes of the buffers out of the pool.
    in_use: u64,
    /// The textures made and the staging of their layers since the last reset.
    textures: u64,
    /// The most of `in_use + textures` since the last reset.
    peak: u64,
}

impl Pool {
    fn count(&mut self, in_use: u64, textures: u64) {
        self.in_use += in_use;
        self.textures += textures;
        self.peak = self.peak.max(self.in_use + self.textures);
    }

    fn take(&mut self, size: u64, usage: wgpu::BufferUsages) -> Option<wgpu::Buffer> {
        let i = self.free.iter().position(|(s, u, _)| *s == size && *u == usage)?;
        let (s, _, buffer) = self.free.swap_remove(i);
        self.bytes -= s;
        Some(buffer)
    }

    fn give(&mut self, size: u64, usage: wgpu::BufferUsages, buffer: wgpu::Buffer) {
        if self.bytes + size <= self.limit {
            self.bytes += size;
            self.free.push((size, usage, buffer));
        }
    }
}

/// The outcome of a buffer's map, set by its callback, and the signal that it was set.
#[derive(Default)]
struct MapSlot {
    outcome: Mutex<Option<Result<(), wgpu::BufferAsyncError>>>,
    ready: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The size class of a buffer of `len` bytes: a power of two up to 1 MiB, then whole 64 KiB, so
/// the buffers of repeated tasks of one size are reused. The device bytes [`Runner::peak_bytes`]
/// counts for a buffer of `len` bytes, so a kind can declare its GPU memory from its sizes.
pub fn size_class(len: u64) -> u64 {
    let len = len.max(4);
    if len <= 1 << 20 { len.next_power_of_two().max(256) } else { len.div_ceil(1 << 16) << 16 }
}

/// A buffer of the runner. It goes back to the pool when it is dropped, even while a bind group
/// still uses it: keep it as long as its bind groups run, or the next buffer of its size class
/// is this one and its writes reach those passes.
#[derive(Debug)]
pub struct Buffer {
    inner: wgpu::Buffer,
    /// The bytes asked for (the buffer itself can be larger).
    len: u64,
    size: u64,
    usage: wgpu::BufferUsages,
    pool: Arc<Mutex<Pool>>,
}

impl Buffer {
    /// The wgpu buffer.
    pub fn wgpu(&self) -> &wgpu::Buffer {
        &self.inner
    }

    /// The bytes asked for.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether no bytes were asked for.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// A binding of the bytes asked for (rounded up to 4), not of the whole pooled buffer.
    pub fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.inner,
            offset: 0,
            size: wgpu::BufferSize::new(self.len.max(4).next_multiple_of(4)),
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut pool = lock(&self.pool);
        pool.in_use = pool.in_use.saturating_sub(self.size);
        pool.give(self.size, self.usage, self.inner.clone());
    }
}

/// Copies of buffers that the device has finished into one staging buffer
/// ([`Runner::copy_for_download`]), not read yet ([`Runner::read_downloads_with`]).
#[derive(Debug)]
#[must_use]
pub struct Downloads {
    staging: Buffer,
    /// The bytes of the staging that are mapped.
    total: u64,
    /// The asked length and the copied size of each buffer, in order.
    parts: Vec<(u64, u64)>,
}

/// The compute runner of one device.
#[derive(Debug)]
pub struct Runner {
    info: AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    health: DeviceHealth,
    limits: wgpu::Limits,
    open_time: Duration,
    /// Why the device is open through another backend than the chosen one ([`Opened::fallback`]).
    fallback: Option<String>,
    pipelines: Mutex<BTreeMap<String, wgpu::ComputePipeline>>,
    pool: Arc<Mutex<Pool>>,
    /// The GPU time of all pass loops of this runner, in nanoseconds ([`Runner::gpu_time`]).
    gpu_ns: AtomicU64,
    /// Of it, the time of the loops the device did not time (their pass time).
    pass_ns: AtomicU64,
    /// The time spent compiling pipelines (part of the runner's start-up, plans/fv/platform.md
    /// §3.10 rule 7).
    compile_ns: AtomicU64,
    stamps: Option<Stamps>,
    /// The pass size each paced loop label ended with ([`Runner::run_paced_passes`]).
    paces: Mutex<BTreeMap<String, u64>>,
}

impl Runner {
    /// Opens the device that `setting` names and makes its runner.
    pub fn open(setting: &GpuSetting) -> Result<Self, DeviceError> {
        Ok(Self::new(device::open(setting)?))
    }

    /// The runner of an opened device.
    pub fn new(opened: Opened) -> Self {
        let Opened { info, device, queue, health, limits, open_time, fallback } = opened;
        let stamps = device.features().contains(device::TIMESTAMPS).then(|| Stamps {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pass stamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * IN_FLIGHT as u32 * STAMP_GROUPS,
            }),
            period: f64::from(queue.get_timestamp_period()),
            free: Mutex::new(u32::MAX >> (32 - STAMP_GROUPS)),
        });
        Self {
            info,
            device,
            queue,
            health,
            limits,
            open_time,
            fallback,
            pipelines: Mutex::new(BTreeMap::new()),
            pool: Arc::new(Mutex::new(Pool {
                free: Vec::new(),
                bytes: 0,
                limit: POOL_LIMIT,
                kept: 0,
                in_use: 0,
                textures: 0,
                peak: 0,
            })),
            gpu_ns: AtomicU64::new(0),
            pass_ns: AtomicU64::new(0),
            compile_ns: AtomicU64::new(0),
            stamps,
            paces: Mutex::new(BTreeMap::new()),
        }
    }

    /// Whether the device times the passes itself ([`PassStats::device`]).
    pub fn has_timestamps(&self) -> bool {
        self.stamps.is_some()
    }

    /// The device.
    pub fn info(&self) -> &AdapterInfo {
        &self.info
    }

    /// The notice of a fallback to another backend of the device when it was opened
    /// ([`device::open_first`]); `None` when the chosen backend opened.
    pub fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// The limits of the created device (the baseline profile).
    pub fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    /// The GPU time of every pass loop this runner ran ([`PassStats::gpu_time`], summed): the
    /// GPU time of a task is the difference over the task (plans/speed.md §S7).
    pub fn gpu_time(&self) -> GpuTime {
        GpuTime {
            total: Duration::from_nanos(self.gpu_ns.load(Ordering::Relaxed)),
            pass: Duration::from_nanos(self.pass_ns.load(Ordering::Relaxed)),
        }
    }

    /// The time this runner spent compiling pipelines so far: the start-up part of a task is
    /// the difference over the task.
    pub fn compile_time(&self) -> Duration {
        Duration::from_nanos(self.compile_ns.load(Ordering::Relaxed))
    }

    /// How long listing the adapters and opening the device took (part of the cold start).
    pub fn open_time(&self) -> Duration {
        self.open_time
    }

    /// The wgpu device, for what the runner does not wrap (textures, bind groups).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The wgpu queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// `Ok` while the device is usable. A lost device is [`GpuError::DeviceLost`]; an error that
    /// a call made outside [`Runner::scoped`] is a bug of that call, [`GpuError::Kernel`]. Both
    /// stay: the runner is not [`Runner::usable`] any more and must be made again.
    pub fn status(&self) -> Result<(), GpuError> {
        match self.health.polling_fault() {
            None => Ok(()),
            Some(fault) if fault.is_lost() => Err(GpuError::DeviceLost(fault.detail().to_string())),
            Some(fault) => {
                Err(GpuError::Kernel(format!("an error outside a kernel's scope: {}", fault.detail())))
            }
        }
    }

    /// Whether the runner can take more work: no lost device and no error outside a scope. Out
    /// of memory in a scope keeps a runner usable.
    pub fn usable(&self) -> bool {
        self.health.polling_fault().is_none()
    }

    /// Runs `f` with the device's errors caught: out of memory and validation become typed
    /// errors, and a device that was lost meanwhile is [`GpuError::DeviceLost`].
    pub fn scoped<T>(&self, f: impl FnOnce() -> T) -> Result<T, GpuError> {
        self.status()?;
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = f();
        let invalid = pollster::block_on(validation.pop());
        let oom = pollster::block_on(memory.pop());
        self.health.poll(&self.device);
        self.status()?;
        // An error whose cause is a lost device is the loss, not the kernel's fault.
        let lost = |e: &wgpu::Error| {
            let probe = DeviceHealth::new();
            probe.caught(&self.device, e);
            probe.fault().is_some_and(|f| f.is_lost())
        };
        match (oom, invalid) {
            (Some(e), _) | (None, Some(e)) if lost(&e) => Err(GpuError::DeviceLost(e.to_string())),
            (Some(e), _) => Err(GpuError::OutOfMemory(e.to_string())),
            (None, Some(e)) => Err(GpuError::Kernel(e.to_string())),
            (None, None) => Ok(out),
        }
    }

    /// The compute pipeline `name` with entry point `entry` of the WGSL module `wgsl`, compiled
    /// on first use and kept while the runner lives.
    pub fn pipeline(&self, name: &str, wgsl: &str, entry: &str) -> Result<wgpu::ComputePipeline, GpuError> {
        if let Some(p) = lock(&self.pipelines).get(name) {
            return Ok(p.clone());
        }
        let started = Instant::now();
        let pipeline = self.scoped(|| {
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        })?;
        let spent = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.compile_ns.fetch_add(spent, Ordering::Relaxed);
        lock(&self.pipelines).insert(name.to_string(), pipeline.clone());
        Ok(pipeline)
    }

    /// A buffer of `len` bytes with `usage`, from the pool when one of its size class is idle.
    pub fn buffer(&self, label: &str, len: u64, usage: wgpu::BufferUsages) -> Result<Buffer, GpuError> {
        let size = size_class(len);
        if size > self.limits.max_buffer_size {
            return Err(GpuError::TooLarge(format!(
                "{label}: a buffer of {len} bytes, where the baseline allows {}",
                self.limits.max_buffer_size
            )));
        }
        let pooled = lock(&self.pool).take(size, usage);
        let inner = match pooled {
            Some(b) => b,
            None => self.scoped(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            })?,
        };
        lock(&self.pool).count(size, 0);
        Ok(Buffer { inner, len, size, usage, pool: Arc::clone(&self.pool) })
    }

    /// The most device bytes the work since the last [`Runner::reset_peak`] held at once: its
    /// buffers out of the pool, and every texture it made with the staging copies of their
    /// layers (on a GPU of shared memory the staging is device memory too). Not the idle pool,
    /// which [`crate::budget::RUNNER_KEEP`] covers. The measure against which a kind's declared
    /// GPU memory is tested (pxc-bojt).
    pub fn peak_bytes(&self) -> u64 {
        lock(&self.pool).peak
    }

    /// The device bytes of the buffers out of the pool now: after an attempt (and
    /// [`Runner::trim`]), what the process keeps on the device for a later attempt
    /// (plans/fv/platform.md §3.6 "Warm runners": kept device memory counts against the budget).
    pub fn held_bytes(&self) -> u64 {
        lock(&self.pool).in_use
    }

    /// Starts a new [`Runner::peak_bytes`] from the buffers in use now.
    pub fn reset_peak(&self) {
        let mut pool = lock(&self.pool);
        pool.textures = 0;
        pool.peak = pool.in_use;
    }

    /// A buffer holding `bytes` (written through the queue's staging memory).
    pub fn upload(&self, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> Result<Buffer, GpuError> {
        let buffer = self.buffer(label, bytes.len() as u64, usage | wgpu::BufferUsages::COPY_DST)?;
        if bytes.len() % 4 == 0 {
            self.scoped(|| self.queue.write_buffer(&buffer.inner, 0, bytes))?;
        } else {
            let mut padded = bytes.to_vec();
            padded.resize(bytes.len().next_multiple_of(4), 0);
            self.scoped(|| self.queue.write_buffer(&buffer.inner, 0, &padded))?;
        }
        Ok(buffer)
    }

    /// A buffer of `len` bytes (a multiple of 4) that `fill` writes straight into the queue's
    /// staging memory, in blocks of at most [`FILL_BLOCK`] bytes: `fill(at, block)` gives bytes
    /// `at..at + block.len()`. The host holds no copy of the whole (pxc-mu89: the queries of a
    /// ray kernel were encoded into one vector and copied twice more on their way).
    pub fn upload_with(
        &self,
        label: &str,
        len: u64,
        usage: wgpu::BufferUsages,
        mut fill: impl FnMut(usize, &mut [u8]),
    ) -> Result<Buffer, GpuError> {
        if len % 4 != 0 {
            return Err(GpuError::Kernel(format!("{label}: an upload of {len} bytes, not whole words")));
        }
        let buffer = self.buffer(label, len, usage | wgpu::BufferUsages::COPY_DST)?;
        let Some(size) = wgpu::BufferSize::new(len) else { return Ok(buffer) };
        let total = usize::try_from(len).map_err(|_| GpuError::TooLarge(format!("{label}: {len} bytes")))?;
        let mut block = vec![0u8; FILL_BLOCK.min(total)];
        let written = self.scoped(|| {
            let Some(mut view) = self.queue.write_buffer_with(&buffer.inner, 0, size) else { return false };
            let mut at = 0;
            while at < total {
                let n = block.len().min(total - at);
                fill(at, &mut block[..n]);
                view.slice(at..at + n).copy_from_slice(&block[..n]);
                at += n;
            }
            true
        })?;
        if written {
            Ok(buffer)
        } else {
            Err(GpuError::Kernel(format!("{label}: the staging of {len} bytes was refused")))
        }
    }

    /// A 2D array texture of `format` with one layer per entry of `sizes` (width, height), sized
    /// to the largest, and its view as a `texture_2d_array` for `textureLoad` (no filtering
    /// sampler: plans/speed.md §S3 rule 4). `layer(z)` gives the bytes of layer z (rows of
    /// `width` texels, no padding), or None to leave it unwritten; the host holds one layer at a
    /// time, and the staging copies of the written layers are freed once they pass
    /// [`STAGING_BYTES`] (one wait for many small layers, not one each). Work past the
    /// baseline's texture side or layer count is [`GpuError::TooLarge`].
    pub fn texture_array<B: AsRef<[u8]>>(
        &self,
        label: &str,
        format: wgpu::TextureFormat,
        sizes: &[(u32, u32)],
        layer: impl FnMut(usize) -> Option<B>,
    ) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
        self.texture_array_with(label, format, sizes, layer, true)
    }

    /// [`Runner::texture_array`] with no submission, for a task that writes its device inputs
    /// before it holds the device (plans/speed.md §S3 "Who holds the GPU when"): the host
    /// copies each layer into staging now, beside another task's kernels, and the copies to the
    /// device run with the next submission of the runner, the first pass of the task once it
    /// holds the device. The staging of every layer stays until then (a layer's source is
    /// dropped as it is staged, so the host holds no more than its packed layers did): on a GPU
    /// of shared memory, and on a discrete one whose memory the host maps whole (resizable BAR:
    /// wgpu puts every `MAP_WRITE` buffer in host-visible device memory first), the texels are on
    /// the device twice, and the task's declared GPU memory must count both (pxc-dmci).
    pub fn stage_texture_array<B: AsRef<[u8]>>(
        &self,
        label: &str,
        format: wgpu::TextureFormat,
        sizes: &[(u32, u32)],
        layer: impl FnMut(usize) -> Option<B>,
    ) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
        self.texture_array_with(label, format, sizes, layer, false)
    }

    fn texture_array_with<B: AsRef<[u8]>>(
        &self,
        label: &str,
        format: wgpu::TextureFormat,
        sizes: &[(u32, u32)],
        layer: impl FnMut(usize) -> Option<B>,
        wait: bool,
    ) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
        let width = sizes.iter().map(|l| l.0).max().unwrap_or(1).max(1);
        let height = sizes.iter().map(|l| l.1).max().unwrap_or(1).max(1);
        let count = u32::try_from(sizes.len().max(1)).unwrap_or(u32::MAX);
        let rects: Vec<[u32; 5]> = (0u32..).zip(sizes).map(|(z, (w, h))| [z, 0, 0, *w, *h]).collect();
        self.texture_rects_with(label, format, (width, height, count), &rects, layer, wait)
    }

    /// A 2D array texture of `format`, `extent` (width, height, layers), with rectangle `k` of
    /// `rects` (layer, x, y, width, height) written from `rect(k)` (rows of `width` texels, no
    /// padding; None leaves it unwritten), as [`Runner::texture_array`] writes its layers: many
    /// small maps packed into the pages of one texture.
    pub fn texture_atlas<B: AsRef<[u8]>>(
        &self,
        label: &str,
        format: wgpu::TextureFormat,
        extent: (u32, u32, u32),
        rects: &[[u32; 5]],
        rect: impl FnMut(usize) -> Option<B>,
    ) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
        self.texture_rects_with(label, format, extent, rects, rect, true)
    }

    fn texture_rects_with<B: AsRef<[u8]>>(
        &self,
        label: &str,
        format: wgpu::TextureFormat,
        extent: (u32, u32, u32),
        rects: &[[u32; 5]],
        layer: impl FnMut(usize) -> Option<B>,
        wait: bool,
    ) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
        let (texture, view) = self.empty_texture_array(label, format, extent)?;
        self.write_rects(label, &texture, rects, layer, wait)?;
        Ok((texture, view))
    }

    /// A 2D array texture of `format` and `extent` (width, height, layers) with nothing
    /// written, and its view as a `texture_2d_array`: the layers are written later with
    /// [`Runner::write_texture_layers`] (a group of depth tasks keeps its images in the layers
    /// of one texture and writes a layer again when another image takes its place, pxc-diy0).
    /// Work past the baseline's texture side or layer count is [`GpuError::TooLarge`].
    pub fn empty_texture_array(
        &self,
        label: &str,
        format: wgpu::TextureFormat,
        (width, height, count): (u32, u32, u32),
    ) -> Result<(wgpu::Texture, wgpu::TextureView), GpuError> {
        let texel = u64::from(format.block_copy_size(None).unwrap_or(4));
        let (width, height, count) = (width.max(1), height.max(1), count.max(1));
        let side = self.limits.max_texture_dimension_2d;
        if width > side || height > side || count > self.limits.max_texture_array_layers {
            return Err(GpuError::TooLarge(format!(
                "{label}: {count} layers of {width} × {height}, where the baseline allows {side} × {side} and {} layers",
                self.limits.max_texture_array_layers
            )));
        }
        let texture = self.scoped(|| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: count },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        })?;
        lock(&self.pool).count(0, u64::from(width) * u64::from(height) * u64::from(count) * texel);
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Ok((texture, view))
    }

    /// Writes rectangle `k` of `rects` (layer, x, y, width, height) of `texture` (one of this
    /// runner's) from `rect(k)`, as [`Runner::texture_atlas`] writes them: rows of `width`
    /// texels, no padding; None leaves it as it is. The copies run before the next submission
    /// and after every one before (the queue's order), so a layer that the work submitted so far
    /// read may be written again. The staging is freed once it passes [`STAGING_BYTES`] and at
    /// the end.
    pub fn write_texture_layers<B: AsRef<[u8]>>(
        &self,
        label: &str,
        texture: &wgpu::Texture,
        rects: &[[u32; 5]],
        rect: impl FnMut(usize) -> Option<B>,
    ) -> Result<(), GpuError> {
        self.write_rects(label, texture, rects, rect, true)
    }

    /// [`Runner::write_texture_layers`] through `staging`, a `MAP_WRITE | COPY_SRC` buffer of this
    /// runner that a task writes many textures through, one after another ([`Runner::buffer`];
    /// at least [`Runner::staged_len`] of the rectangles): [`Runner::fill_staging`], then
    /// [`Runner::copy_staged`] with the next submission. The same staging memory for every write,
    /// where `write_texture_layers` has wgpu make new staging for each (pxc-ylfr: a 48 MB map of a
    /// method D block took 24 ms that way, 17 ms through one buffer, most of it the copy into the
    /// mapped memory).
    pub fn write_texture_layers_through<B: AsRef<[u8]>>(
        &self,
        label: &str,
        staging: &Buffer,
        texture: &wgpu::Texture,
        rects: &[[u32; 5]],
        rect: impl FnMut(usize) -> Option<B>,
    ) -> Result<(), GpuError> {
        let staged = self.fill_staging(label, staging, texture, rects, rect)?;
        self.copy_staged(label, staging, texture, &staged)
    }

    /// Fills `staging` (as [`Runner::write_texture_layers_through`] has it) with rectangle `k` of
    /// `rects` of `texture` from `rect(k)` (rows of `width` texels, no padding; None leaves it as
    /// it is), for [`Runner::copy_staged`]. The staging is mapped once the copies submitted
    /// before from it have run. Nothing is submitted, so a task fills one staging while the
    /// device runs what it copied from another (pxc-ay14: the device waited for each map's copy
    /// into the staging). One thread copies: the writes into the mapped memory went at 2-3 GB/s
    /// with one thread or with 32, which only spent 30 times the CPU.
    pub fn fill_staging<B: AsRef<[u8]>>(
        &self,
        label: &str,
        staging: &Buffer,
        texture: &wgpu::Texture,
        rects: &[[u32; 5]],
        mut rect: impl FnMut(usize) -> Option<B>,
    ) -> Result<Staged, GpuError> {
        let texel = u64::from(texture.format().block_copy_size(None).unwrap_or(4));
        let size = texture.size();
        let (width, height, count) = (size.width, size.height, size.depth_or_array_layers);
        let need = Self::staged_len(texel, rects);
        if need > staging.size
            || !staging.usage.contains(wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC)
        {
            return Err(GpuError::Kernel(format!("{label}: a staging buffer too small or not mappable")));
        }
        let mut staged = Staged { copies: Vec::with_capacity(rects.len()) };
        if need == 0 {
            return Ok(staged);
        }
        // The rectangles' bytes, each at its place in the staging, rows aligned for a copy.
        let mut sources = Vec::with_capacity(rects.len());
        let mut at = 0usize;
        for (k, [z, x, y, w, h]) in rects.iter().copied().enumerate() {
            if z >= count || x.saturating_add(w) > width || y.saturating_add(h) > height {
                return Err(GpuError::Kernel(format!(
                    "{label}: a rectangle of {w} × {h} at ({x}, {y}) of layer {z} past {width} × {height} × {count}"
                )));
            }
            let row = u64::from(w) * texel;
            let stride = row.next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
            let (row, stride) = (row as usize, stride as usize);
            if let Some(bytes) = rect(k) {
                if bytes.as_ref().len() != row * h as usize {
                    return Err(GpuError::Kernel(format!(
                        "{label}: a layer of {w} × {h} with {} bytes",
                        bytes.as_ref().len()
                    )));
                }
                sources.push((bytes, row, stride, at, h as usize));
                staged.copies.push((at, stride, [z, x, y, w, h]));
            }
            at += stride * h as usize;
        }
        // Mapped once the copies submitted before from it have run (a map waits for them).
        let slot = Arc::new(MapSlot::default());
        let callback = Arc::clone(&slot);
        staging.inner.map_async(wgpu::MapMode::Write, 0..need, move |r| {
            *lock(&callback.outcome) = Some(r);
            callback.ready.notify_all();
        });
        self.health.poll(&self.device);
        let filled = self.mapped(&slot).and_then(|()| {
            let mut view = staging
                .inner
                .get_mapped_range_mut(0..need)
                .map_err(|e| GpuError::Kernel(format!("{label}: {e}")))?;
            for (bytes, row, stride, at, _) in &sources {
                for (r, line) in bytes.as_ref().chunks_exact(*row).enumerate() {
                    view.slice(at + r * stride..at + r * stride + row).copy_from_slice(line);
                }
            }
            Ok(())
        });
        // Unmapped before the copies (a no-op when the map never completed).
        staging.inner.unmap();
        filled.map(|()| staged)
    }

    /// Copies what [`Runner::fill_staging`] put in `staging` to `texture`, with the next
    /// submission: after every one before (the queue's order), so a layer that the work
    /// submitted so far read may be written again.
    pub fn copy_staged(
        &self,
        label: &str,
        staging: &Buffer,
        texture: &wgpu::Texture,
        staged: &Staged,
    ) -> Result<(), GpuError> {
        if staged.copies.is_empty() {
            return Ok(());
        }
        self.scoped(|| {
            let mut encoder =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            for (at, stride, [z, x, y, w, h]) in &staged.copies {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging.inner,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: *at as u64,
                            bytes_per_row: Some(*stride as u32),
                            rows_per_image: Some(*h),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: *x, y: *y, z: *z },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
                );
            }
            self.queue.submit([encoder.finish()])
        })?;
        Ok(())
    }

    /// The staging bytes that [`Runner::write_texture_layers_through`] needs for `rects` of a
    /// texture of `texel` bytes: their rows aligned for a copy.
    pub fn staged_len(texel: u64, rects: &[[u32; 5]]) -> u64 {
        let align = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        rects
            .iter()
            .map(|[_, _, _, w, h]| (u64::from(*w) * texel).next_multiple_of(align) * u64::from(*h))
            .sum()
    }

    fn write_rects<B: AsRef<[u8]>>(
        &self,
        label: &str,
        texture: &wgpu::Texture,
        rects: &[[u32; 5]],
        mut layer: impl FnMut(usize) -> Option<B>,
        wait: bool,
    ) -> Result<(), GpuError> {
        let texel = u64::from(texture.format().block_copy_size(None).unwrap_or(4));
        let size = texture.size();
        let (width, height, count) = (size.width, size.height, size.depth_or_array_layers);
        let mut staged = 0u64;
        for (k, [z, x, y, w, h]) in rects.iter().copied().enumerate() {
            if z >= count || x.saturating_add(w) > width || y.saturating_add(h) > height {
                return Err(GpuError::Kernel(format!(
                    "{label}: a rectangle of {w} × {h} at ({x}, {y}) of layer {z} past {width} × {height} × {count}"
                )));
            }
            let Some(bytes) = layer(k) else { continue };
            let bytes = bytes.as_ref();
            if bytes.len() as u64 != u64::from(w) * u64::from(h) * texel {
                return Err(GpuError::Kernel(format!(
                    "{label}: a layer of {w} × {h} with {} bytes",
                    bytes.len()
                )));
            }
            self.scoped(|| {
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((u64::from(w) * texel) as u32),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                )
            })?;
            // The copies run on the next submission; their staging memory is freed when it has
            // finished.
            staged += bytes.len() as u64;
            lock(&self.pool).count(0, bytes.len() as u64);
            if wait && staged >= STAGING_BYTES {
                self.free_staging(staged)?;
                staged = 0;
            }
        }
        if wait && staged > 0 {
            self.free_staging(staged)?;
        }
        Ok(())
    }

    /// Runs the copies of the `staged` bytes written so far and waits for them: their staging
    /// memory is freed, and [`Runner::peak_bytes`] no longer counts it.
    fn free_staging(&self, staged: u64) -> Result<(), GpuError> {
        let index = self.scoped(|| self.queue.submit([]))?;
        self.finish(index, None)?;
        let mut pool = lock(&self.pool);
        pool.textures = pool.textures.saturating_sub(staged);
        Ok(())
    }

    /// A `MAP_WRITE | COPY_SRC` buffer holding `bytes` (zeros up to a whole word), written through
    /// its mapping with no submission: a task fills it before it holds the device, and copies it
    /// to the device's own buffer with its first submission under the hold (the copy into
    /// mapped memory runs at 2-3 GB/s, [`Runner::fill_staging`]).
    pub fn staging_with(&self, label: &str, bytes: &[u8]) -> Result<Buffer, GpuError> {
        let len = (bytes.len() as u64).max(4).next_multiple_of(4);
        let staging =
            self.buffer(label, len, wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC)?;
        let slot = Arc::new(MapSlot::default());
        let callback = Arc::clone(&slot);
        staging.inner.map_async(wgpu::MapMode::Write, 0..len, move |r| {
            *lock(&callback.outcome) = Some(r);
            callback.ready.notify_all();
        });
        self.health.poll(&self.device);
        let filled = self.mapped(&slot).and_then(|()| {
            let mut view = staging
                .inner
                .get_mapped_range_mut(0..len)
                .map_err(|e| GpuError::Kernel(format!("{label}: {e}")))?;
            view.slice(..bytes.len()).copy_from_slice(bytes);
            view.slice(bytes.len()..).fill(0);
            Ok(())
        });
        staging.inner.unmap();
        filled.map(|()| staging)
    }

    /// One submission and one wait: the commands `record` records, then the bytes of each of
    /// `reads` (their asked lengths, the buffers need `COPY_SRC`) copied out through one staging
    /// buffer, together with the device's timestamps around the commands where it has them. A
    /// chain of steps that each waited for its kernels and then for its read-back (and a pass
    /// loop for its stamps) waits once (pxc-r4ie: a photo's detection had about 84 waits, each a
    /// wake-up of its thread on a loaded host). The stats are one pass's, its device time from
    /// the stamps (else the pass time), and count in [`Runner::gpu_time`]. `cancel` is checked
    /// before the submission.
    pub fn submit_and_read(
        &self,
        cancel: &AtomicBool,
        record: impl FnOnce(&mut wgpu::CommandEncoder) -> Result<(), GpuError>,
        reads: &[&Buffer],
    ) -> Result<(PassStats, Vec<Vec<u8>>), GpuError> {
        if cancel.load(Ordering::Relaxed) {
            return Err(GpuError::Cancelled);
        }
        let start = Instant::now();
        let group = self.stamps.as_ref().and_then(Stamps::take);
        let resolve = group.as_ref().and_then(|_| {
            self.buffer(
                "stamp resolve",
                SLOT_BYTES,
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            )
            .ok()
        });
        let stamped = group.as_ref().zip(resolve.as_ref());
        let sizes: Vec<u64> = reads.iter().map(|b| b.len.max(4).next_multiple_of(4)).collect();
        let stamps_at = sizes.iter().sum::<u64>();
        let total = stamps_at + if stamped.is_some() { 16 } else { 0 };
        let staging = if total > 0 {
            Some(self.buffer(
                "download",
                total,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            )?)
        } else {
            None
        };
        let submitted = self.scoped(|| -> Result<wgpu::SubmissionIndex, GpuError> {
            let mut encoder =
                self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pass") });
            if let Some((g, _)) = stamped {
                encoder.write_timestamp(&g.stamps.set, g.first(0));
            }
            record(&mut encoder)?;
            if let Some((g, r)) = stamped {
                let first = g.first(0);
                encoder.write_timestamp(&g.stamps.set, first + 1);
                encoder.resolve_query_set(&g.stamps.set, first..first + 2, &r.inner, 0);
            }
            if let Some(staging) = &staging {
                let mut at = 0;
                for (b, size) in reads.iter().zip(&sizes) {
                    encoder.copy_buffer_to_buffer(&b.inner, 0, &staging.inner, at, *size);
                    at += size;
                }
                if let Some((_, r)) = stamped {
                    encoder.copy_buffer_to_buffer(&r.inner, 0, &staging.inner, stamps_at, 16);
                }
            }
            Ok(self.queue.submit([encoder.finish()]))
        })??;
        let (parts, stamps) = match &staging {
            None => {
                self.finish(submitted, None)?;
                (Vec::new(), None)
            }
            // The map waits for the commands: they were submitted first.
            Some(staging) => self.read_back_with(staging, total, |mapped| {
                let mut at = 0usize;
                let mut parts = Vec::with_capacity(reads.len());
                for (b, size) in reads.iter().zip(&sizes) {
                    let len = usize::try_from(b.len).unwrap_or(usize::MAX);
                    let part = mapped.get(at..at.saturating_add(len));
                    parts.push(
                        part.ok_or_else(|| GpuError::Kernel("download: a short mapping".into()))?.to_vec(),
                    );
                    at += usize::try_from(*size).unwrap_or(usize::MAX);
                }
                let stamps = stamped.and_then(|_| mapped.get(at..at + 16)).map(<[u8]>::to_vec);
                Ok((parts, stamps))
            })?,
        };
        let device = match (group.as_ref(), stamps) {
            (Some(g), Some(bytes)) => device_time(&bytes, g.stamps.period),
            _ => None,
        };
        let stats = PassStats { passes: 1, items: 0, time: start.elapsed(), device };
        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        self.gpu_ns.fetch_add(ns(stats.gpu_time()), Ordering::Relaxed);
        if stats.device.is_none() {
            self.pass_ns.fetch_add(ns(stats.time), Ordering::Relaxed);
        }
        Ok((stats, parts))
    }

    /// The bytes of `buffer` (its asked length), through a staging buffer. The buffer needs
    /// `COPY_SRC`.
    pub fn download(&self, buffer: &Buffer) -> Result<Vec<u8>, GpuError> {
        let mut parts = self.download_all(&[buffer])?;
        parts.pop().ok_or_else(|| GpuError::Kernel("download: no bytes".into()))
    }

    /// `read` of the bytes of `buffer` (its asked length) where they are mapped, with no copy on
    /// the host. The buffer needs `COPY_SRC`.
    pub fn download_with<T>(
        &self,
        buffer: &Buffer,
        read: impl FnOnce(&[u8]) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let size = buffer.len.max(4).next_multiple_of(4);
        let staging =
            self.buffer("download", size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
        self.scoped(|| {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("download") });
            encoder.copy_buffer_to_buffer(&buffer.inner, 0, &staging.inner, 0, size);
            self.queue.submit([encoder.finish()])
        })?;
        let len = usize::try_from(buffer.len).unwrap_or(usize::MAX);
        self.read_back_with(&staging, size, |mapped| {
            read(mapped.get(..len).ok_or_else(|| GpuError::Kernel("download: a short mapping".into()))?)
        })
    }

    /// The bytes of each of `buffers` (their asked lengths), through one staging buffer: one
    /// submission of the copies and one wait for all (a GPU task's hold ends with its
    /// downloads, plans/speed.md §S3 "Who holds the GPU when"). The buffers need `COPY_SRC`.
    pub fn download_all(&self, buffers: &[&Buffer]) -> Result<Vec<Vec<u8>>, GpuError> {
        let copied = self.copy_for_download(buffers)?;
        self.read_downloads_with(copied, |parts| Ok(parts.iter().map(|p| p.to_vec()).collect()))
    }

    /// The device part of [`Runner::download_all`]: the copies of `buffers` (their asked
    /// lengths) into one staging buffer, submitted and finished. [`Runner::read_downloads_with`]
    /// reads them on the host, which takes no device time, so a task that holds the device for
    /// its passes can read its downloads after it drops its hold (plans/speed.md §S3 "Who holds
    /// the GPU when"). The buffers need `COPY_SRC`; they can go back to the pool once this returns.
    pub fn copy_for_download(&self, buffers: &[&Buffer]) -> Result<Downloads, GpuError> {
        self.copy_out(buffers, None)
    }

    /// [`Runner::copy_for_download`], and with `stamps` (the queries of a [`PassChain`] and their
    /// resolve buffer) the chain's last stamp and both stamps in [`CHAIN_STAMPS`] bytes at the
    /// end of the staging buffer.
    fn copy_out(
        &self,
        buffers: &[&Buffer],
        stamps: Option<&(StampGroup<'_>, Buffer)>,
    ) -> Result<Downloads, GpuError> {
        let parts: Vec<(u64, u64)> =
            buffers.iter().map(|b| (b.len, b.len.max(4).next_multiple_of(4))).collect();
        let copied = parts.iter().map(|(_, size)| size).sum::<u64>().max(4);
        let total = copied + stamps.map_or(0, |_| CHAIN_STAMPS);
        let staging =
            self.buffer("download", total, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
        let index = self.scoped(|| {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("download") });
            let mut at = 0;
            for (b, (_, size)) in buffers.iter().zip(&parts) {
                encoder.copy_buffer_to_buffer(&b.inner, 0, &staging.inner, at, *size);
                at += size;
            }
            if let Some((group, resolve)) = stamps {
                let (set, first) = (&group.stamps.set, group.first(0));
                encoder.write_timestamp(set, first + 1);
                encoder.resolve_query_set(set, first..first + 2, &resolve.inner, 0);
                encoder.copy_buffer_to_buffer(&resolve.inner, 0, &staging.inner, copied, CHAIN_STAMPS);
            }
            self.queue.submit([encoder.finish()])
        })?;
        self.finish(index, None)?;
        Ok(Downloads { staging, total, parts })
    }

    /// `read` of the bytes of each buffer of `copied` (their asked lengths, in their order) where
    /// they are mapped, on the host.
    pub fn read_downloads_with<T>(
        &self,
        copied: Downloads,
        read: impl FnOnce(&[&[u8]]) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let Downloads { staging, total, parts } = copied;
        self.read_back_with(&staging, total, |mapped| read(&views(&parts, mapped)?))
    }

    /// Loops of short passes submitted one after the other with one wait, at their end
    /// ([`PassChain`]).
    pub fn chain(&self) -> PassChain<'_> {
        let stamped = self.stamps.as_ref().and_then(Stamps::take).and_then(|group| {
            let usage = wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC;
            Some((group, self.buffer("stamp resolve", SLOT_BYTES * IN_FLIGHT as u64, usage).ok()?))
        });
        PassChain {
            runner: self,
            in_flight: VecDeque::new(),
            stamped,
            stats: PassStats::default(),
            start: Instant::now(),
        }
    }

    /// [`Runner::read_downloads_with`] of the answers of a finished chain, with what its passes
    /// did.
    pub fn read_chained_with<T>(
        &self,
        chained: Chained,
        read: impl FnOnce(&[&[u8]]) -> Result<T, GpuError>,
    ) -> Result<(T, PassStats), GpuError> {
        let Chained { copied: Downloads { staging, total, parts }, mut stats, period } = chained;
        let mut device = None;
        let out = self.read_back_with(&staging, total, |mapped| {
            let stamps = mapped.len().checked_sub(CHAIN_STAMPS as usize).and_then(|at| mapped.get(at..));
            device = stamps.zip(period).and_then(|(s, period)| device_time(s, period));
            read(&views(&parts, mapped)?)
        });
        stats.device = device;
        self.add_time(&stats);
        Ok((out?, stats))
    }

    /// Adds a loop to the runner's GPU time ([`Runner::gpu_time`]).
    fn add_time(&self, stats: &PassStats) {
        let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        self.gpu_ns.fetch_add(ns(stats.gpu_time()), Ordering::Relaxed);
        if stats.device.is_none() {
            self.pass_ns.fetch_add(ns(stats.time), Ordering::Relaxed);
        }
    }

    /// The first `len` bytes of the `MAP_READ` buffer `staging` (`size` bytes mapped), once no
    /// submitted work uses it.
    fn read_back(&self, staging: &Buffer, size: u64, len: u64) -> Result<Vec<u8>, GpuError> {
        let len = usize::try_from(len).unwrap_or(usize::MAX);
        self.read_back_with(staging, size, |view| {
            view.get(..len)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| GpuError::Kernel("download: a short mapping".into()))
        })
    }

    /// `read` of the mapped bytes of the `MAP_READ` buffer `staging` (`size` bytes), once no
    /// submitted work uses it.
    fn read_back_with<T>(
        &self,
        staging: &Buffer,
        size: u64,
        read: impl FnOnce(&[u8]) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let mapped = Arc::new(MapSlot::default());
        let slot = Arc::clone(&mapped);
        staging.inner.map_async(wgpu::MapMode::Read, 0..size, move |r| {
            *lock(&slot.outcome) = Some(r);
            slot.ready.notify_all();
        });
        let mapped_read = || -> Result<T, GpuError> {
            // The map completes on a poll of the device.
            self.finish(self.queue.submit([]), None)?;
            self.mapped(&mapped)?;
            let view = staging
                .inner
                .get_mapped_range(0..size)
                .map_err(|e| GpuError::Kernel(format!("download: {e}")))?;
            read(&view)
        };
        let bytes = mapped_read();
        // Unmapped before it goes back to the pool (a no-op when the map never completed).
        staging.inner.unmap();
        bytes
    }

    /// Waits for the map callback of `slot`, once the submission that the map waited for has
    /// finished. The callback can still be on its way: wgpu runs the callbacks a poll collected on
    /// the polling thread after that poll returns, so when another thread's poll collected this
    /// one, this thread's wait can end first (pxc-s4eg: read as a lost device, 3 of 4 C8 tasks
    /// went to the CPU on Windows). A callback that does not come within [`PASS_DEADLINE`] is a
    /// lost device.
    fn mapped(&self, slot: &MapSlot) -> Result<(), GpuError> {
        const SLICE: Duration = Duration::from_millis(5);
        let deadline = Instant::now() + PASS_DEADLINE;
        loop {
            {
                let mut outcome = lock(&slot.outcome);
                if outcome.is_none() {
                    outcome =
                        slot.ready.wait_timeout(outcome, SLICE).unwrap_or_else(PoisonError::into_inner).0;
                }
                match outcome.take() {
                    Some(Ok(())) => return Ok(()),
                    Some(Err(e)) => return Err(GpuError::Kernel(format!("download: {e}"))),
                    None => {}
                }
            }
            self.status()?;
            if Instant::now() >= deadline {
                return Err(GpuError::DeviceLost("download: the buffer was never mapped".into()));
            }
            // In case no other thread's poll holds the callback.
            self.health.poll(&self.device);
        }
    }

    /// Waits for submission `index`: `Ok(true)` when it finished, `Ok(false)` when `cancel` came
    /// first (the work may still run), an error when the device was lost or the pass took
    /// longer than [`PASS_DEADLINE`].
    fn wait(&self, index: wgpu::SubmissionIndex, cancel: Option<&AtomicBool>) -> Result<bool, GpuError> {
        let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        match self.health.wait_timeout_cancelable(&self.device, index, PASS_DEADLINE, &cancelled) {
            WaitOutcome::Finished => self.status().map(|()| true),
            WaitOutcome::Canceled => Ok(false),
            WaitOutcome::TimedOut => Err(self.status().err().unwrap_or_else(|| {
                GpuError::DeviceLost(format!("a pass did not finish within {} s", PASS_DEADLINE.as_secs()))
            })),
        }
    }

    /// Waits for submission `index` to finish, without a cancel.
    fn finish(&self, index: wgpu::SubmissionIndex, cancel: Option<&AtomicBool>) -> Result<(), GpuError> {
        if self.wait(index, cancel)? { Ok(()) } else { Err(GpuError::Cancelled) }
    }

    /// The pass loop: `total` items in passes of `pass_items`. `record` records the commands of
    /// one pass (the items of `range`) into the encoder; the runner submits it, keeps at most
    /// [`IN_FLIGHT`] passes unfinished, reports finished items (never submitted ones) to
    /// `progress`, and checks `cancel` between passes. After a cancel or an error it submits no
    /// new pass and waits for those submitted before it returns.
    pub fn run_passes(
        &self,
        total: u64,
        pass_items: u64,
        cancel: &AtomicBool,
        record: impl FnMut(&mut wgpu::CommandEncoder, Range<u64>) -> Result<(), GpuError>,
        progress: impl FnMut(u64, u64),
    ) -> Result<PassStats, GpuError> {
        self.pass_loop(total, Pace::Fixed(pass_items), cancel, record, progress)
    }

    /// The pass loop of [`Runner::run_passes`] with passes sized from the device's own
    /// throughput (plans/speed.md §S3 rule 5: where the items are independent, the pass size is
    /// scheduling only, and a runner may choose it): each pass aims at [`PASS_TARGET`], from the
    /// rate of the passes that finished, at most `most` items and at most four times the pass
    /// before. The first pass has `first` items, or the size the last loop of `label` on this
    /// runner ended with (the items of one label are alike: rows of one kernel).
    pub fn run_paced_passes(
        &self,
        label: &str,
        total: u64,
        (first, most): (u64, u64),
        cancel: &AtomicBool,
        record: impl FnMut(&mut wgpu::CommandEncoder, Range<u64>) -> Result<(), GpuError>,
        progress: impl FnMut(u64, u64),
    ) -> Result<PassStats, GpuError> {
        let most = most.max(1);
        let first = lock(&self.paces).get(label).copied().unwrap_or(first).clamp(1, most);
        self.pass_loop(total, Pace::Paced { first, most, last: label }, cancel, record, progress)
    }

    fn pass_loop(
        &self,
        total: u64,
        pace: Pace<'_>,
        cancel: &AtomicBool,
        mut record: impl FnMut(&mut wgpu::CommandEncoder, Range<u64>) -> Result<(), GpuError>,
        mut progress: impl FnMut(u64, u64),
    ) -> Result<PassStats, GpuError> {
        let (mut pass_items, most) = match pace {
            Pace::Fixed(n) => (n.max(1), None),
            Pace::Paced { first, most, .. } => (first.max(1), Some(most.max(1))),
        };
        // A paced loop has at most one pass per item: its stamps stop at the log's end.
        let planned = if most.is_some() { total.min(STAMPED_PASSES) } else { total.div_ceil(pass_items) };
        let stamped = self.stamp_buffers(planned);
        let start = Instant::now();
        // Each pass in flight: its submission, its items, when it was submitted.
        let mut in_flight: VecDeque<(wgpu::SubmissionIndex, u64, Instant)> = VecDeque::new();
        // When the last finished pass finished: the next one ran from then (or from its
        // submission, if later).
        let mut last_done = start;
        let mut stats = PassStats::default();
        let mut next = 0;
        let mut outcome = Ok(());
        // A finished pass: its items count, and a paced loop sizes the passes after it.
        let mut finished =
            |stats: &mut PassStats, (items, submitted): (u64, Instant), pass_items: &mut u64| {
                let done = Instant::now();
                let ran = done.saturating_duration_since(submitted.max(last_done));
                last_done = done;
                stats.items += items;
                progress(stats.items, total);
                if let Some(most) = most {
                    *pass_items = paced(*pass_items, items, ran, most);
                }
            };
        while next < total {
            if cancel.load(Ordering::Relaxed) {
                outcome = Err(GpuError::Cancelled);
                break;
            }
            let range = next..total.min(next.saturating_add(pass_items));
            let stamp = stamped.as_ref().filter(|_| u64::from(stats.passes) < planned);
            let submitted = self.scoped(|| -> Result<wgpu::SubmissionIndex, GpuError> {
                let mut encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pass") });
                let slot = stamp.map(|(group, resolve, log)| {
                    let at = (stats.passes as usize % IN_FLIGHT) as u32;
                    let first = group.first(at);
                    encoder.write_timestamp(&group.stamps.set, first);
                    (group, resolve, log, first, at)
                });
                record(&mut encoder, range.clone())?;
                if let Some((group, resolve, log, first, at)) = slot {
                    let set = &group.stamps.set;
                    let offset = u64::from(at) * SLOT_BYTES;
                    encoder.write_timestamp(set, first + 1);
                    encoder.resolve_query_set(set, first..first + 2, &resolve.inner, offset);
                    let at = u64::from(stats.passes) * 16;
                    encoder.copy_buffer_to_buffer(&resolve.inner, offset, &log.inner, at, 16);
                }
                Ok(self.queue.submit([encoder.finish()]))
            });
            match submitted {
                Ok(Ok(index)) => in_flight.push_back((index, range.end - range.start, Instant::now())),
                Ok(Err(e)) | Err(e) => {
                    outcome = Err(e);
                    break;
                }
            }
            stats.passes += 1;
            next = range.end;
            if in_flight.len() >= IN_FLIGHT
                && let Some((index, items, at)) = in_flight.pop_front()
            {
                match self.wait(index, Some(cancel)) {
                    Ok(true) => finished(&mut stats, (items, at), &mut pass_items),
                    Ok(false) => {
                        outcome = Err(GpuError::Cancelled);
                        break;
                    }
                    Err(e) => {
                        outcome = Err(e);
                        break;
                    }
                }
            }
        }
        // What was submitted finishes before the buffers can go back to the pool.
        while let Some((index, items, at)) = in_flight.pop_front() {
            match self.wait(index, None) {
                Ok(_) => finished(&mut stats, (items, at), &mut pass_items),
                Err(e) => {
                    if outcome.is_ok() || outcome == Err(GpuError::Cancelled) {
                        outcome = Err(e);
                    }
                    break;
                }
            }
        }
        stats.time = start.elapsed();
        if let Pace::Paced { last: label, .. } = pace
            && outcome.is_ok()
        {
            lock(&self.paces).insert(label.to_string(), pass_items);
        }
        if outcome.is_ok()
            && u64::from(stats.passes) <= planned
            && let Some((group, _, log)) = &stamped
        {
            // A device whose stamps cannot be read keeps the pass time; the loop's result stands.
            let bytes = u64::from(stats.passes) * 16;
            let period = group.stamps.period;
            stats.device = self.read_back(log, log.len, bytes).ok().and_then(|b| device_time(&b, period));
        }
        self.add_time(&stats);
        outcome.map(|()| stats)
    }

    /// The timestamp queries and the buffers of a loop of `passes` passes: a group of queries of
    /// its own, one resolve slot per pass in flight, and the log the stamps of every pass are
    /// copied to. `None` without timestamps, for a loop of more than [`STAMPED_PASSES`], while
    /// [`STAMP_GROUPS`] other loops are timed, or when the buffers cannot be had (the loop then
    /// runs untimed).
    fn stamp_buffers(&self, passes: u64) -> Option<(StampGroup<'_>, Buffer, Buffer)> {
        if passes == 0 || passes > STAMPED_PASSES {
            return None;
        }
        let group = self.stamps.as_ref()?.take()?;
        let resolve = self
            .buffer(
                "stamp resolve",
                SLOT_BYTES * IN_FLIGHT as u64,
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            )
            .ok()?;
        let log = self
            .buffer("stamp log", passes * 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)
            .ok()?;
        Some((group, resolve, log))
    }

    /// Frees the idle buffers (the worker asks when a task or the user needs the memory), but not
    /// while a task keeps them ([`Runner::keep_idle`]).
    pub fn trim(&self) {
        let mut pool = lock(&self.pool);
        if pool.kept == 0 {
            pool.free.clear();
            pool.bytes = 0;
        }
    }

    /// Keeps the idle buffers through [`Runner::trim`] until the result drops, which frees them:
    /// for a task with many short device parts, whose GPU memory is its own while it is in flight
    /// (not under the lease), so each part takes the buffers of the part before. Without it each
    /// end of a lease frees them, and each part makes its buffers again (plans/speed.md §S3 "Who
    /// holds the GPU when").
    pub fn keep_idle(&self) -> KeptIdle<'_> {
        lock(&self.pool).kept += 1;
        KeptIdle(self)
    }
}

/// The bytes of the two stamps of a [`PassChain`].
const CHAIN_STAMPS: u64 = 16;

/// The passes of a [`PassChain`] that may be unfinished at once: a bound on what a cancel waits
/// for. Passes of one chain are far shorter than a pass may be.
const CHAINED: usize = 16;

/// Loops of short passes that depend on each other, submitted one after the other
/// ([`Runner::chain`]): the queue runs them in their order, so the host waits once, for the copy
/// of the answers ([`PassChain::finish`]), and not after each loop as [`Runner::run_passes`] does.
/// For batches of a few milliseconds of device time, where those waits are most of a hold of the
/// device (plans/speed.md §S3 "Who holds the GPU when"). A buffer of a loop may go back to the
/// pool once the loop is submitted: whoever takes it writes it later on the same queue. A chain
/// dropped before its end waits for what it submitted.
#[derive(Debug)]
pub struct PassChain<'a> {
    runner: &'a Runner,
    in_flight: VecDeque<wgpu::SubmissionIndex>,
    /// The queries of the first and the last stamp, and their resolve buffer.
    stamped: Option<(StampGroup<'a>, Buffer)>,
    stats: PassStats,
    start: Instant,
}

/// The answers of a finished chain, copied for their download and not read yet
/// ([`Runner::read_chained_with`]), which needs no device time.
#[derive(Debug)]
#[must_use]
pub struct Chained {
    copied: Downloads,
    /// Its device time, from its first pass to its copies, comes with the read.
    stats: PassStats,
    /// Nanoseconds per tick of its stamps; `None` with no stamps.
    period: Option<f64>,
}

impl PassChain<'_> {
    /// Submits a loop of `total` items in passes of `pass_items`, recorded as
    /// [`Runner::run_passes`] records them, after everything the chain submitted before.
    pub fn run_passes(
        &mut self,
        total: u64,
        pass_items: u64,
        cancel: &AtomicBool,
        mut record: impl FnMut(&mut wgpu::CommandEncoder, Range<u64>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let mut next = 0;
        while next < total {
            if cancel.load(Ordering::Relaxed) {
                return Err(GpuError::Cancelled);
            }
            let range = next..total.min(next.saturating_add(pass_items.max(1)));
            let begin = self.stamped.as_ref().filter(|_| self.stats.passes == 0);
            let index = self.runner.scoped(|| -> Result<wgpu::SubmissionIndex, GpuError> {
                let mut encoder = self
                    .runner
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("chained pass") });
                if let Some((group, _)) = begin {
                    encoder.write_timestamp(&group.stamps.set, group.first(0));
                }
                record(&mut encoder, range.clone())?;
                Ok(self.runner.queue.submit([encoder.finish()]))
            })??;
            self.in_flight.push_back(index);
            self.stats.passes += 1;
            self.stats.items += range.end - range.start;
            next = range.end;
            if self.in_flight.len() > CHAINED
                && let Some(first) = self.in_flight.pop_front()
                && !self.runner.wait(first, Some(cancel))?
            {
                return Err(GpuError::Cancelled);
            }
        }
        Ok(())
    }

    /// Copies `buffers` for their download ([`Runner::copy_for_download`]) after the last pass,
    /// and waits for all of the chain.
    pub fn finish(mut self, buffers: &[&Buffer]) -> Result<Chained, GpuError> {
        let stamps = self.stamped.as_ref().filter(|_| self.stats.passes > 0);
        let period = stamps.map(|(group, _)| group.stamps.period);
        let copied = self.runner.copy_out(buffers, stamps)?;
        // The copy came last, so everything before it has finished.
        self.in_flight.clear();
        self.stats.time = self.start.elapsed();
        Ok(Chained { copied, stats: self.stats, period })
    }
}

impl Drop for PassChain<'_> {
    fn drop(&mut self) {
        if let Some(last) = self.in_flight.pop_back() {
            // A lost device is told by the error that ended the chain, or by the next call.
            let _ = self.runner.wait(last, None);
        }
    }
}

/// The bytes of each part (asked length, copied size) of a mapped staging buffer.
fn views<'m>(parts: &[(u64, u64)], mapped: &'m [u8]) -> Result<Vec<&'m [u8]>, GpuError> {
    let mut at = 0usize;
    let mut views = Vec::with_capacity(parts.len());
    for (len, size) in parts {
        let len = usize::try_from(*len).unwrap_or(usize::MAX);
        let part = mapped.get(at..at.saturating_add(len));
        views.push(part.ok_or_else(|| GpuError::Kernel("download: a short mapping".into()))?);
        at += usize::try_from(*size).unwrap_or(usize::MAX);
    }
    Ok(views)
}

/// The idle buffers of a runner, kept ([`Runner::keep_idle`]).
#[derive(Debug)]
#[must_use]
pub struct KeptIdle<'a>(&'a Runner);

impl Drop for KeptIdle<'_> {
    fn drop(&mut self) {
        lock(&self.0.pool).kept -= 1;
        self.0.trim();
    }
}

/// The device time of the passes whose stamps `bytes` holds (a begin and an end tick of each, in
/// `period` nanoseconds per tick). `None` when a pass ends before it begins or no pass has a
/// tick (a device that writes no stamps): such stamps measure nothing.
fn device_time(bytes: &[u8], period: f64) -> Option<Duration> {
    let mut ticks: u64 = 0;
    let mut stamped = false;
    for [begin, end] in bytes.as_chunks::<8>().0.as_chunks::<2>().0 {
        let (begin, end) = (u64::from_le_bytes(*begin), u64::from_le_bytes(*end));
        ticks = ticks.checked_add(end.checked_sub(begin)?)?;
        stamped |= end != 0;
    }
    (stamped && period > 0.0).then(|| Duration::from_secs_f64(ticks as f64 * period * 1e-9))
}

/// A runner on wgpu's noop device: no GPU, nothing computed (outputs keep their first bytes),
/// but shaders compile and every binding and dispatch is validated (tier-0 tests; other crates'
/// tests turn on the feature `noop`).
#[cfg(any(test, feature = "noop"))]
pub fn noop() -> Option<Runner> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::NOOP;
    desc.backend_options.noop = wgpu::NoopBackendOptions { enable: true, ..Default::default() };
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::NOOP)).into_iter().next()?;
    let info = AdapterInfo::of(&craft_gpu_device::Candidate::of(&adapter, None));
    device::open_on(&adapter, info, Instant::now()).ok().map(Runner::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamps(pairs: &[(u64, u64)]) -> Vec<u8> {
        pairs.iter().flat_map(|&(b, e)| b.to_le_bytes().into_iter().chain(e.to_le_bytes())).collect()
    }

    /// The device time sums each pass from its begin to its end stamp (the gaps between passes
    /// are not device time), in the device's tick period; stamps that measure nothing (all zero,
    /// a pass that ends before it begins) give none, so the pass time stays.
    #[test]
    fn device_time_from_stamps() {
        let t = device_time(&stamps(&[(100, 400), (1000, 1100)]), 2.5);
        assert_eq!(t, Some(Duration::from_nanos(1000)));
        assert_eq!(device_time(&stamps(&[(0, 0), (0, 0)]), 1.0), None);
        assert_eq!(device_time(&stamps(&[(100, 400), (500, 450)]), 1.0), None);
    }

    /// A paced loop aims the next pass at [`PASS_TARGET`] from the last pass's rate, but grows a
    /// pass at most four times, never past the most items and never to none: a short first pass
    /// cannot jump to a size that a slower part of the work (or a slower device) runs for
    /// seconds, near the pass deadline.
    #[test]
    fn paced_passes_aim_at_the_target_within_their_bounds() {
        let ms = Duration::from_millis;
        assert_eq!(paced(1000, 1000, ms(20), u64::MAX), 2000);
        assert_eq!(paced(1000, 1000, ms(400), u64::MAX), 100);
        assert_eq!(paced(1000, 1000, ms(1), u64::MAX), 4000);
        assert_eq!(paced(1000, 1000, ms(1), 2500), 2500);
        assert_eq!(paced(1, 1, Duration::from_secs(10), u64::MAX), 1);
    }

    /// A task that keeps the idle buffers finds them after each end of a lease (its trim), and the
    /// last such task frees them (pxc-b8p8: a colour task that made its buffers again for every
    /// batch held the device twice as long).
    #[test]
    fn kept_idle_buffers_outlive_a_trim_until_the_last_task_ends() {
        let Some(runner) = noop() else { panic!("wgpu's noop device opens") };
        let idle = |runner: &Runner| lock(&runner.pool).bytes;
        let (first, second) = (runner.keep_idle(), runner.keep_idle());
        drop(runner.buffer("t", 1 << 16, wgpu::BufferUsages::STORAGE));
        assert_eq!(idle(&runner), 1 << 16);
        runner.trim();
        drop(first);
        assert_eq!(idle(&runner), 1 << 16, "the second task still keeps them");
        drop(second);
        assert_eq!(idle(&runner), 0);
    }

    /// Downloads from several threads on one runner all map (pxc-s4eg): another thread's poll
    /// can hold a download's map callback past this thread's wait. The noop device copies
    /// nothing, so only the outcome is checked; the bytes are checked on a real GPU (tests/it).
    #[test]
    fn downloads_from_several_threads_all_map_on_the_noop_device() {
        let Some(runner) = noop() else { panic!("wgpu's noop device opens") };
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let failed: Vec<GpuError> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        (0..200)
                            .filter_map(|_| {
                                runner.upload("t", &[0; 64], usage).and_then(|b| runner.download(&b)).err()
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });
        assert!(failed.is_empty(), "{} failed, first {:?}", failed.len(), failed.first());
    }
}
