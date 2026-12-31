//! Task kinds: the execution part of a stage package (plans/plan.md §4.3, the task
//! descriptor; plans/fv/jobs.md §4.2: a task names a kind compiled into the binary, with its
//! parameters; a worker refuses a kind it does not know).
//!
//! A kind runs in a runner process (or a test thread) and sees only [`TaskEnv`]: the store, a
//! read-only handle of a source root, and the cancel flag. It never gets write authority over
//! the project (plans/fv/platform.md §3.9): its result is the name of the output artifact it
//! published; the host decides whether it commits.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use cap_std::fs::Dir;
use parallaxcraft_store::scratch::ScratchCache;
use parallaxcraft_store::{ArtifactStore, StoreError, TempScope};
use parallaxcraft_types::{ContentHash, ItemSpec, KeepRule, Resources};

/// What a task gets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskInput {
    pub kind: String,
    pub kind_version: u32,
    /// The items the task owns.
    pub items: Vec<String>,
    /// Of a batch with item specs: the spec of each item, in order (its inputs are positions in
    /// `inputs`); empty for any other task. Such a batch gives its item manifest
    /// ([`crate::stage::put_items`]) as its output.
    pub item_specs: Vec<ItemSpec>,
    /// Input artifacts: those bound at plan time, then the outputs of the tasks it reads.
    pub inputs: Vec<ContentHash>,
    /// Parameters in canonical text form.
    pub params: BTreeMap<String, String>,
    /// For a segment of a chain, its index k (from 1); segment k > 1 gets the state of segment
    /// k − 1 as its last input. `None` for an ordinary task.
    pub segment: Option<u32>,
    /// The execution profile of the attempt's variant (`cpu`, `gpu:gpu`): the planner chose
    /// it ([`TaskKind::gpu_kernel`]); the kind runs that path.
    pub profile: String,
    /// The place of the attempt's variant among the variants of its profile, from 0: the GPU
    /// variants in the order of [`TaskKind::smaller_gpu_variants`] (0 the first), the CPU ones in
    /// the order of [`TaskKind::resources`].
    pub variant: u32,
}

impl TaskInput {
    /// Whether the attempt runs the GPU variant of its kind ([`TaskEnv::gpu`]).
    pub fn on_gpu(&self) -> bool {
        self.profile.starts_with("gpu:")
    }

    /// The items of a batch with item specs, in the task's item order: each item's spec and the
    /// inputs it declares.
    pub fn batch_items(&self) -> Result<Vec<BatchItem<'_>>, TaskFailure> {
        if self.item_specs.len() != self.items.len() {
            return Err(TaskFailure::Error {
                code: "bad_task".into(),
                detail: format!("{} item specs for {} items", self.item_specs.len(), self.items.len()),
            });
        }
        self.items
            .iter()
            .zip(&self.item_specs)
            .map(|(item, spec)| {
                let inputs = spec
                    .inputs
                    .iter()
                    .map(|p| usize::try_from(*p).ok().and_then(|p| self.inputs.get(p)).copied())
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| TaskFailure::Error {
                        code: "bad_task".into(),
                        detail: format!("item {item} names an input the task does not have"),
                    })?;
                Ok(BatchItem { spec, inputs })
            })
            .collect()
    }
}

/// One item of a batch ([`TaskInput::batch_items`]).
#[derive(Debug)]
pub struct BatchItem<'a> {
    pub spec: &'a ItemSpec,
    /// The task inputs its spec names, in its order.
    pub inputs: Vec<ContentHash>,
}

/// Why a task gave no result. The mapping to attempt ends is the job system's.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TaskFailure {
    /// An error with the kind's code (a declared stable input error, or another error).
    #[error("{code}: {detail}")]
    Error { code: String, detail: String },
    /// Out of memory or another resource of the task's size.
    #[error("the task ran out of a resource: {0}")]
    Resource(String),
    /// Source bytes differ from the pinned hash: never an item error.
    #[error("the source changed: {0}")]
    SourceChanged(String),
    /// A listed source file is gone or cannot be read: never an item error.
    #[error("the source cannot be read: {0}")]
    SourceUnreadable(String),
    /// A storage failure: never an item error.
    #[error("storage: {0}")]
    Storage(String),
    /// A name that the task publishes holds bytes that fail their check: never replaced by the
    /// writer (plans/fv/jobs.md §4.5 rule 2); the host confirms and quarantines them.
    #[error("storage: {detail}")]
    DamagedOutput { name: ContentHash, detail: String },
    /// A declared terminal outcome (an export format limit).
    #[error("unrepresentable: {0}")]
    Unrepresentable(String),
    /// The task stopped on a cancel.
    #[error("cancelled")]
    Cancelled,
    /// The GPU of the node was lost, stopped answering, or is not there: a node-side end, the
    /// same variant again on a new device (plans/fv/jobs.md §4.3).
    #[error("the GPU device was lost: {0}")]
    DeviceLost(String),
    /// The runner could not open the run's GPU, which the run's check found when it started
    /// (pxc-i42u): a node-side end like [`TaskFailure::DeviceLost`], told apart in the report.
    #[error("{DEVICE_UNAVAILABLE}: {0}")]
    DeviceUnavailable(String),
}

/// How the detail of [`TaskFailure::DeviceUnavailable`] starts.
pub const DEVICE_UNAVAILABLE: &str = "the GPU could not be opened";

impl From<parallaxcraft_gpu::GpuError> for TaskFailure {
    /// Out of memory and work past the device limits move the task to its next variant; a lost
    /// device runs the same variant again; a kernel error is a bug and shows as one.
    fn from(e: parallaxcraft_gpu::GpuError) -> Self {
        use parallaxcraft_gpu::GpuError;
        match e {
            GpuError::OutOfMemory(_) | GpuError::TooLarge(_) => TaskFailure::Resource(e.to_string()),
            GpuError::DeviceLost(d) => TaskFailure::DeviceLost(d),
            GpuError::Cancelled => TaskFailure::Cancelled,
            GpuError::Kernel(d) => TaskFailure::Error { code: "gpu_kernel".into(), detail: d },
        }
    }
}

impl From<StoreError> for TaskFailure {
    fn from(e: StoreError) -> Self {
        match e {
            StoreError::OverBudget { .. } => TaskFailure::Resource(e.to_string()),
            StoreError::CorruptExisting { name, .. } => {
                TaskFailure::DamagedOutput { name, detail: e.to_string() }
            }
            _ => TaskFailure::Storage(e.to_string()),
        }
    }
}

/// The device held by a task ([`TaskEnv::gpu`]): the runner, and the hold that frees the
/// runner's idle buffers and gives the device to the next task when the last lease of it is
/// dropped.
pub struct GpuLease {
    runner: std::sync::Arc<parallaxcraft_gpu::runner::Runner>,
    _hold: std::sync::Arc<dyn Send + Sync>,
}

impl GpuLease {
    /// The lease of `runner`, held until `hold` (shared by the clones of a lease) is dropped.
    pub fn new(
        runner: std::sync::Arc<parallaxcraft_gpu::runner::Runner>,
        hold: std::sync::Arc<dyn Send + Sync>,
    ) -> Self {
        Self { runner, _hold: hold }
    }
}

impl std::ops::Deref for GpuLease {
    type Target = parallaxcraft_gpu::runner::Runner;
    fn deref(&self) -> &Self::Target {
        &self.runner
    }
}

impl std::fmt::Debug for GpuLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuLease").field("runner", &self.runner).finish_non_exhaustive()
    }
}

/// The device's lease memory held by a task ([`TaskEnv::gpu_memory`]): released when the last
/// clone of its hold is dropped.
pub struct GpuMemory {
    _hold: Option<std::sync::Arc<dyn Send + Sync>>,
}

impl GpuMemory {
    /// The lease memory held until `hold` (shared by the task's holds of it) is dropped.
    pub fn new(hold: std::sync::Arc<dyn Send + Sync>) -> Self {
        Self { _hold: Some(hold) }
    }

    /// No hold: an environment that runs one task on its device at a time needs none.
    pub fn none() -> Self {
        Self { _hold: None }
    }
}

impl std::fmt::Debug for GpuMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMemory").field("held", &self._hold.is_some()).finish()
    }
}

/// What a running task can use.
pub trait TaskEnv: Sync {
    /// The artifact store of the project.
    fn store(&self) -> &dyn ArtifactStore;
    /// The temporary scope of this attempt (rule 2 of plans/fv/jobs.md §4.5).
    fn scope(&self) -> &TempScope;
    /// Opens a source root for reading (confined: paths cannot leave it).
    fn source_root(&self, root: &str) -> Result<Dir, TaskFailure>;
    /// Opens the destination folder of an export for its staging writes (plans/fv/jobs.md §4.6
    /// "Export publication"): the folder that holds the staging name of the step's export intent,
    /// which the host made before the step's tasks. A job that keeps a client's rights opens it
    /// through the kept write root that holds it. The default, an environment that writes no
    /// export, is a storage error.
    fn export_folder(&self, folder: &std::path::Path) -> Result<Dir, TaskFailure> {
        Err(TaskFailure::Storage(format!("{}: this environment writes no export", folder.display())))
    }
    /// The cancel flag: a kind checks it between its units of work.
    fn cancel(&self) -> &AtomicBool;

    /// The scratch cache of the worker, if it has one (plans/fv/platform.md §3.10 rule 6): a
    /// saved computation, never a result; a task gives the same bytes without it
    /// ([`crate::photo`]).
    fn scratch(&self) -> Option<&ScratchCache> {
        None
    }

    /// Stops with [`TaskFailure::Cancelled`] when a cancel came.
    fn check_cancel(&self) -> Result<(), TaskFailure> {
        if self.cancel().load(Ordering::Relaxed) { Err(TaskFailure::Cancelled) } else { Ok(()) }
    }

    /// The device, for the device part of an attempt of a GPU variant ([`TaskInput::on_gpu`]):
    /// waits until no other task uses the device (or a cancel came), then gives the warm GPU
    /// runner of this runner process, with the device of the run's `gpu` setting and its
    /// pipelines kept between tasks. The task holds the device until it drops the lease
    /// (plans/speed.md §S3 "Who holds the GPU when"), so it takes the lease after its decode
    /// and reads and drops it before its encode and publication: other GPU tasks do their CPU
    /// work meanwhile. Asked again while the task holds it, the same lease. The default, an
    /// environment with no GPU, is a lost device: a node-side end, and after its limit the
    /// task's CPU variant.
    fn gpu(&self) -> Result<GpuLease, TaskFailure> {
        Err(TaskFailure::DeviceLost("this environment has no GPU".into()))
    }

    /// [`TaskEnv::gpu`] that waits for the device `patience` at most: `None` when another task
    /// still holds it then, so the caller does that piece of work on its CPU instead (a C10
    /// colour round behind a C6 fuse tile that holds the device for minutes: pxc-2qe1). The
    /// default waits as long as [`TaskEnv::gpu`].
    fn gpu_within(&self, patience: std::time::Duration) -> Result<Option<GpuLease>, TaskFailure> {
        let _ = patience;
        self.gpu().map(Some)
    }

    /// The device's lease memory without the device, for a kind whose device buffers live under
    /// the lease ([`TaskKind::gpu_memory_under_lease`]) and that has several device parts with
    /// CPU work between them: it holds this from before its first device buffer to after its
    /// last, and takes [`TaskEnv::gpu`] only for each device part, so other tasks' passes run
    /// between the parts while no other lease-memory task makes its buffers beside its own
    /// (plans/speed.md §S3 "Who holds the GPU when"; pxc-fssj). A lease of such a kind takes the
    /// lease memory itself (the same hold, while the task holds it). Waits for it as
    /// [`TaskEnv::gpu`] waits for the device. The default, an environment with one task on its
    /// device at a time, holds nothing.
    fn gpu_memory(&self) -> Result<GpuMemory, TaskFailure> {
        Ok(GpuMemory::none())
    }

    /// The warm GPU runner of this runner process without the device, for work on it that runs
    /// no pass: a task compiles its pipelines while it reads its inputs, so its hold of the
    /// device ([`TaskEnv::gpu`]) is its uploads, passes and downloads only (plans/speed.md §S3
    /// "Who holds the GPU when"). Opens the device the first time in the process. The default,
    /// an environment with no GPU, is a lost device.
    fn gpu_runner(&self) -> Result<std::sync::Arc<parallaxcraft_gpu::runner::Runner>, TaskFailure> {
        Err(TaskFailure::DeviceLost("this environment has no GPU".into()))
    }

    /// Notes that the task read `bytes` of a source file (the bytes read of its use,
    /// plans/fv/jobs.md §4.9). Reads through [`TaskEnv::store`] are counted by the environment.
    /// The default, an environment that keeps none, drops it.
    fn source_read(&self, bytes: u64) {
        let _ = bytes;
    }

    /// Adds `n` to the counter `name` of this attempt's statistics ([`STAT_RAY_QUERIES`]):
    /// figures that ride beside the result, never in its bytes, so the output stays the same on
    /// every device (plans/speed.md §S3 "Check, self-test, report"). The run report sums them
    /// per stage over the committing attempts, from runner processes too. Cheap enough to call
    /// once per pass, not per query. The default, an environment that keeps none, drops them.
    fn count(&self, name: &str, n: u64) {
        let _ = (name, n);
    }
}

/// The ray queries of `visibility.rays` (plans/speed.md §S4 "Visibility and colour sampling"):
/// all of them, on any device.
pub const STAT_RAY_QUERIES: &str = "visibility.rays.queries";
/// The ray queries that the CPU operation decided: all of a CPU attempt, the close ones of a GPU
/// attempt. The report gives their share of [`STAT_RAY_QUERIES`].
pub const STAT_RAY_CPU_DECIDED: &str = "visibility.rays.cpu_decided";
/// The candidate images of the colour tasks, summed over their vertex ranges: the images the
/// broad test kept for a block of the range (plans/fv/dense.md §5.13 "Visibility budget").
pub const STAT_COLOUR_CANDIDATES: &str = "colour.candidates";
/// The prefix of the colour samples taken at a pyramid level, the level after it (the level that
/// fits each vertex's footprint, dense §5.13 "Vertex colours").
pub const STAT_COLOUR_LEVEL_SAMPLES: &str = "colour.level_samples.";

/// The sizes of what a job produced (`work.*`): the engine's time estimate reads them to size the
/// work of the steps that are not planned yet (plans/fv/jobs.md §4.7, the time left). The photos
/// of the image list and the sum of their pixels.
pub const STAT_WORK_PHOTOS: &str = "work.photos";
pub const STAT_WORK_PIXELS: &str = "work.pixels";
/// The sides of the largest and of the smallest photo of the image list (by pixels): the memory
/// floors of the stages after it, before they are planned ([`crate::stage::KnownSizes`]).
pub const STAT_LARGEST_PHOTO_WIDTH: &str = "photos.largest_width";
pub const STAT_LARGEST_PHOTO_HEIGHT: &str = "photos.largest_height";
pub const STAT_SMALLEST_PHOTO_WIDTH: &str = "photos.smallest_width";
pub const STAT_SMALLEST_PHOTO_HEIGHT: &str = "photos.smallest_height";
/// The key points found.
pub const STAT_WORK_FEATURES: &str = "work.features";
/// The tie points selected for the adjustment.
pub const STAT_WORK_TIE_POINTS: &str = "work.tie_points";
/// The points of the dense cloud, the faces of the coloured surface, the pixels of the
/// orthomosaic.
pub const STAT_WORK_POINTS: &str = "work.points";
pub const STAT_WORK_FACES: &str = "work.faces";
pub const STAT_WORK_RASTER_PIXELS: &str = "work.raster_pixels";

/// A part of a task ([`TaskKind::split`]): its items and its params.
pub type TaskPart = (Vec<String>, BTreeMap<String, String>);

/// A GPU variant of a kind after its first ([`TaskKind::smaller_gpu_variants`]): what it
/// reserves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuVariant {
    /// Its GPU memory.
    pub gpu_memory: u64,
    /// Its system memory.
    pub memory: u64,
}

/// The static contract of a task kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindInfo {
    /// The kind id (`c01.read`, `stub.c02`).
    pub id: &'static str,
    /// The kind version: its method, output checks, and the meaning of inputs and outputs. A
    /// stub kind has its own id and version, so no stub result is a cache or reuse candidate
    /// for a real stage.
    pub version: u32,
    /// A required task never skips: its exhaustion pauses the job.
    pub required: bool,
    /// The codes the kind declares as stable input errors.
    pub input_errors: &'static [&'static str],
    /// The number of resource variants.
    pub variants: u32,
}

/// A task kind.
pub trait TaskKind: Send + Sync + std::fmt::Debug {
    fn info(&self) -> KindInfo;

    /// Runs the task and gives the name of its published output artifact. A segment kind
    /// gives a segment state ([`crate::stage::put_segment`]), which carries the chain status.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure>;

    /// The values this build computes with that the task's parameters do not name: the default
    /// values of the kind's parameter types, under the step's effective `settings` (plans/plan.md
    /// §4.3 "Cache key": "a later change of a default cannot give a false hit"). The planner puts
    /// their hash into the key of the task, of its items and of its stage. A kind that passes a
    /// default to its method declares it here; a change of the code itself still raises
    /// [`KindInfo::version`]. Default: none.
    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        let _ = settings;
        BTreeMap::new()
    }

    /// A segment kind (plans/fv/jobs.md §4.3 "Long sequential work is a chain of segments"):
    /// a planned task of this kind starts a chain, and this is the fixed maximum length of
    /// that chain for the task's items and parameters (at least 1). The job system adds
    /// segment k + 1 after segment k commits with `continue`; segment `max` must give `done`.
    /// `None` (the default): an ordinary kind.
    fn chain_length(&self, items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        let _ = (items, params);
        None
    }

    /// The terminal outcome codes that the kind declares (`unrepresentable`: an export format
    /// cannot represent the product, plans/fv/formats.md §7.2). Only a declared code ends the
    /// task, and its stage, with no output; any other is an execution error. Default: none.
    fn terminal_outcomes(&self) -> &'static [&'static str] {
        &[]
    }

    /// The keep rule of the kind's outputs (plans/fv/jobs.md §4.5 "Lifetime and clean-up"). A
    /// kind that declares [`KeepRule::UntilConsumersEnd`] promises that only the tasks that bind
    /// its output read it, never its stage's check or product. Default: [`KeepRule::Cache`].
    fn keep(&self) -> KeepRule {
        KeepRule::Cache
    }

    /// A depth task kind (plans/fv/jobs.md §4.7 "GPU slots"): its lease of the device may be
    /// held beside one other such lease when the internal control of the depth tasks per GPU is
    /// 2 ([`crate::controls::DepthControls`]); any other GPU task holds the device alone. Only a
    /// kind whose GPU kernel has the concurrency cases of `gpu_kernels_match_cpu_reference`
    /// says yes. Default: no.
    fn shares_device(&self) -> bool {
        false
    }

    /// The reservation of each resource variant of a task (`info().variants` entries, from
    /// the smallest working set up or in the order the variants run): its CPU thread count,
    /// peak memory, and scratch with the outputs it keeps until its answer (plans/fv/jobs.md
    /// §4.7). Empty (the default): [`Resources::TASK_DEFAULT`] for every variant.
    fn resources(&self, items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let _ = (items, params);
        Vec::new()
    }

    /// The parts of a task of this kind for a node with the budget `budget` (pxc-8rsu): smaller
    /// tasks of the kind, as (items, params), in order, whose outputs together give its readers
    /// what this task's output gives them (the same result, or a border difference that the kind's
    /// own tests bound). The task's unit split once ([`crate::sizing::Unit::split`]), then each part
    /// until it fits the room of `budget` ([`crate::sizing::fit`]). The job system takes them where
    /// no variant of the task fits the node that runs it, or where it ended for memory again with
    /// the larger reservation, instead of pausing the job. `None` (the default): the kind cannot
    /// split, or the task is its smallest unit.
    fn split(
        &self,
        items: &[String],
        params: &BTreeMap<String, String>,
        budget: &Resources,
    ) -> Option<Vec<TaskPart>> {
        let _ = (items, params, budget);
        None
    }

    /// The peak system memory of one attempt, when its items and params give its size (plans/fv/
    /// jobs.md §4.7: a reservation holds the peak working set): admission reserves at least this
    /// on every variant, the GPU one included (whose kernel declares a typical size). `None` (the
    /// default): each variant's declared reservation.
    fn memory(&self, items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        let _ = (items, params);
        None
    }

    /// The GPU memory of this task's GPU variant, when its items and params give its size: it
    /// replaces its kernel's declared working set (the kernel registry's, sized for a typical
    /// task) as what admission reserves for the task while it is in flight (plans/speed.md §S3
    /// "Who holds the GPU when"), smaller or larger. `None` (the default): the kernel's.
    fn gpu_memory(&self, items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        let _ = (items, params);
        None
    }

    /// The system memory of this task's GPU variant, when its items and params give it: it
    /// replaces its kernel's declared host memory (sized for a typical task) as what admission
    /// reserves, smaller or larger; [`TaskKind::memory`] still raises it. A C8 solve block of
    /// 0.4-1.3 GiB reserved its kernel's 2 GiB, so two ran at a 5 GiB node (pxc-srlm). `None`
    /// (the default): the kernel's.
    fn gpu_host_memory(&self, items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        let _ = (items, params);
        None
    }

    /// The GPU variants of this kind after its first, each with smaller internal working sets
    /// and the same output (plans/fv/jobs.md §4.3 "Retry budget": a task-sized resource end
    /// moves a task to its next variant; dense §5.10 row "Tiles"): the GPU memory and the
    /// system memory of each, in the order they run. The planner puts them after the first GPU
    /// variant, before the CPU variants, with the first one's slots and places; their memory is
    /// their own, raised by [`TaskKind::memory`] as every variant's. A task learns which it runs
    /// from [`TaskInput::variant`]. Default: none.
    fn smaller_gpu_variants(&self, items: &[String], params: &BTreeMap<String, String>) -> Vec<GpuVariant> {
        let _ = (items, params);
        Vec::new()
    }

    /// This task's GPU variant holds its GPU memory only while it holds the device lease: it
    /// makes its device buffers after it takes the lease ([`TaskEnv::gpu`]) and frees them
    /// before the lease drops, which trims the runner's idle ones. The device goes to one task
    /// at a time, so admission counts the largest such memory of the tasks in flight once, not
    /// each task's (`Resources::gpu_lease_memory`; plans/speed.md §S3 "Who holds the GPU
    /// when"). Default: no, each task in flight reserves its GPU memory.
    fn gpu_memory_under_lease(&self) -> bool {
        false
    }

    /// The CPU slots of this task's GPU variant, when its items and params give them: they
    /// replace its kernel's declared slots as what admission reserves (a task sized to a part of
    /// the node runs its CPU parts on that part's slots, so tasks of the kind run side by side;
    /// plans/fv/jobs.md §4.7). `None` (the default): the kernel's.
    fn gpu_slots(&self, items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        let _ = (items, params);
        None
    }

    /// The GPU places that a task of this kind's GPU variant takes while it is in flight, of the
    /// [`Resources::GPU_PLACES`] of a GPU (plans/speed.md §S3 "Who holds the GPU when"). A kind
    /// whose tasks hold the device a short part of their time takes fewer, so more of them
    /// read, pack, encode and publish beside the one that holds it. Default:
    /// [`Resources::GPU_TASK_PLACES`], four in flight.
    fn gpu_places(&self) -> u32 {
        Resources::GPU_TASK_PLACES
    }

    /// The time of a task on this kind's CPU variant over its time on the GPU variant, as
    /// measured on a development node: the speed rule's first estimate of the variant that
    /// neither this run nor the workstation's history has measured yet (plans/fv/jobs.md §4.7;
    /// `TaskSpec::cpu_per_gpu_milli`). On a GPU node the CPU variant of a kind runs only by the
    /// speed rule, so with no estimate it is never measured there and the rule never takes it.
    /// The rule takes only a CPU variant that is a fair stand-in for the GPU while the GPU is
    /// busy with other work (the C5 filter, about twice the time): a task that declares more than
    /// `CPU_STANDS_IN_MILLI` never runs there by it, also once its class is measured (CR-025).
    /// The items and params give the task where the ratio differs from one task of the kind to
    /// another (a C8 solve block). `None` (the default): no estimate.
    fn cpu_per_gpu(&self, items: &[String], params: &BTreeMap<String, String>) -> Option<f64> {
        let _ = (items, params);
        None
    }

    /// The work of one task on the GPU variant (`on_gpu`) or a CPU variant, in a unit that its
    /// time there is about in proportion to, when its items and params give it
    /// (plans/fv/jobs.md §4.7; `TaskSpec::work_size`): the speed history measures the class of
    /// each variant per unit of its work, and the speed rule scales its times by it. For a kind
    /// whose tasks have no items and differ much in size: per task, the rule would give each the
    /// mean of its class. `None` (the default): its items count.
    fn work(&self, items: &[String], params: &BTreeMap<String, String>, on_gpu: bool) -> Option<u64> {
        let _ = (items, params, on_gpu);
        None
    }

    /// The kernel of this kind's GPU variant (plans/speed.md §S3 "Variants and keys"): its id
    /// in the kernel registry, which holds the GPU variant's reservation, and in the check
    /// table. When the run's `gpu` setting allows it and the node's self-test passed the
    /// kernel, the planner puts the GPU variant before the kind's CPU variants, and `run` sees
    /// [`TaskInput::on_gpu`]. `None` (the default): CPU variants only.
    fn gpu_kernel(&self) -> Option<&'static str> {
        None
    }
}
