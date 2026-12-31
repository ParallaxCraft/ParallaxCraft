//! The GPU of this node for a run (plans/speed.md §S3 "Variants and keys", "Check, self-test,
//! report"; plans/fv/jobs.md §4.12 "Self-test"): the device that the run's `gpu` setting
//! chooses, its self-test, and the GPU variants it offers the planner.
//!
//! The device is opened and the self-test of every row of the check table
//! (`parallaxcraft_pipeline::stages::kernel_checks`) runs once per process and setting, when the
//! first job that has a stage with a GPU kernel runs (a node start; a new build, adapter or
//! driver is a new process). The host keeps the result, not the device: its tasks open the
//! device in their runner processes. A GPU variant whose self-test fails is off on this node,
//! with a notice; its tasks run their CPU variants. After the self-test, the runner's bounded
//! allocation probe gives the GPU-memory budget of admission, unless the node setting names one
//! (`parallaxcraft_gpu::budget`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_gpu::baseline::BASELINE;
use parallaxcraft_gpu::budget::{self, Budget};
use parallaxcraft_gpu::check::{SelfTest, self_test};
use parallaxcraft_gpu::device::{self, AdapterInfo};
use parallaxcraft_gpu::runner::Runner;
use parallaxcraft_jobs::{AttemptEnd, CPU_PROFILE, JobState, ResourceClass, TaskState};
use serde::Serialize;

/// One GPU slot of a run (plans/fv/jobs.md §4.7 "GPU slots"): a device and its GPU-memory
/// budget for admission.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSlotOffer {
    pub device: AdapterInfo,
    /// Its GPU-memory budget in bytes.
    pub memory: u64,
    pub budget: Budget,
}

impl GpuSlotOffer {
    /// The slot of admission: the device line, the setting that opens it alone, its budget.
    /// The setting pins the backend the probe opened, so the run's tasks keep it (after a
    /// fallback too: pxc-7xw2).
    pub fn slot(&self) -> parallaxcraft_worker::GpuSlot {
        parallaxcraft_worker::GpuSlot {
            name: self.device.line(),
            setting: self.device.pinned(),
            memory: self.memory,
        }
    }
}

/// What the GPU of this node offers a run.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuOffer {
    /// The setting it answers.
    pub setting: GpuSetting,
    /// The chosen device; `None`: the run has no GPU (the notices say why). With a list of
    /// devices, the first.
    pub device: Option<AdapterInfo>,
    /// The GPU-memory budget of the device for admission ([`GpuOffer::budget`] in bytes; 0 with
    /// no device). With a list, the smallest of its devices': the stages plan a task to fit any.
    pub memory: u64,
    /// Every GPU slot of the run, in the setting's order: one, or one per device of a list
    /// (each self-tested, each with its own budget); empty with no device.
    pub slots: Vec<GpuSlotOffer>,
    /// The budget and where it comes from: the node setting, the probe, or the table.
    pub budget: Option<Budget>,
    /// The GPU variants that passed the self-test, as `kernel/variant`.
    pub kernels: BTreeSet<String>,
    /// The self-test, for `doctor` and the report.
    pub self_test: Option<SelfTest>,
    /// Why the run has no GPU, or why a GPU variant is off on this node.
    pub notices: Vec<String>,
}

impl GpuOffer {
    /// No GPU for this run, and why.
    pub fn none(setting: &GpuSetting, reason: impl Into<String>) -> Self {
        Self {
            setting: setting.clone(),
            device: None,
            memory: 0,
            slots: Vec::new(),
            budget: None,
            kernels: BTreeSet::new(),
            self_test: None,
            notices: vec![reason.into()],
        }
    }

    /// Whether the GPU variant of `kernel` runs on this node.
    pub fn offers(&self, kernel: &str) -> bool {
        self.device.is_some() && self.kernels.contains(&format!("{kernel}/gpu"))
    }

    /// Why a task kind with GPU kernel `kernel` (`None`: it has none) runs on the CPU in this
    /// run; `None` when it runs on the GPU (plans/speed.md §S2 rule 3: no silent CPU path).
    pub fn why_cpu(&self, kernel: Option<&str>) -> Option<String> {
        let Some(kernel) = kernel else {
            return Some("the stage has no GPU kernel yet".into());
        };
        if self.offers(kernel) {
            return None;
        }
        Some(match (&self.device, self.notices.first()) {
            (None, Some(n)) => n.clone(),
            (None, None) => "no usable GPU".into(),
            (Some(d), _) => format!("the self-test of {kernel} failed on {}", d.name),
        })
    }
}

/// The offer of this process for `setting`, made on first use.
pub fn offer(setting: &GpuSetting) -> Arc<GpuOffer> {
    static OFFERS: OnceLock<Mutex<BTreeMap<String, Arc<GpuOffer>>>> = OnceLock::new();
    let offers = OFFERS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut offers = offers.lock().unwrap_or_else(PoisonError::into_inner);
    // A budget setting given since (the Preferences GPU page) makes a new offer.
    let key = format!("{}|{:?}", setting.as_text(), budget::setting().ok().flatten());
    Arc::clone(offers.entry(key).or_insert_with(|| Arc::new(probe(setting))))
}

/// Opens the device of `setting`, runs the self-test of the check table and the budget's
/// allocation probe (unless the node setting names the budget), and closes it. A list of
/// devices: each in turn; a GPU variant is offered when it passed on every one of them, and a
/// device that cannot be opened leaves the run with no GPU (a list is used whole or not at all).
pub fn probe(setting: &GpuSetting) -> GpuOffer {
    if !setting.allows_gpu() {
        return GpuOffer::none(setting, "the gpu setting is off");
    }
    if let GpuSetting::Devices(_) = setting {
        let each: Vec<GpuOffer> = setting.each().iter().map(probe).collect();
        if let Some(none) = each.iter().find(|o| o.device.is_none()) {
            return GpuOffer { setting: setting.clone(), ..none.clone() };
        }
        let mut kernels = each[0].kernels.clone();
        for o in &each[1..] {
            kernels.retain(|k| o.kernels.contains(k));
        }
        let smallest = each.iter().min_by_key(|o| o.memory).unwrap_or(&each[0]);
        return GpuOffer {
            setting: setting.clone(),
            device: each[0].device.clone(),
            memory: smallest.memory,
            budget: smallest.budget,
            slots: each.iter().flat_map(|o| o.slots.clone()).collect(),
            kernels,
            self_test: each[0].self_test.clone(),
            notices: each.iter().flat_map(|o| o.notices.clone()).collect(),
        };
    }
    let runner = match Runner::open(setting) {
        Ok(r) => r,
        Err(e) => return GpuOffer::none(setting, e.to_string()),
    };
    let rows = parallaxcraft_pipeline::stages::kernel_checks();
    let test = self_test(&rows, &runner);
    let kernels = test.available();
    // The chosen backend of the device did not open and another one did (pxc-7xw2).
    let mut notices: Vec<String> = runner.fallback().map(str::to_string).into_iter().collect();
    if let Some(fallback) = runner.fallback() {
        tracing::warn!(setting = %setting, "{fallback}");
    }
    notices.extend(test.results.iter().filter(|r| !r.passed()).map(|r| {
        format!("{} {} is off on this node, its self-test failed: {}", r.kernel, r.variant, r.line())
    }));
    let info = runner.info().clone();
    // The probe after the self-test: the runner keeps its pipelines, as a task's runner does.
    // It holds the workstation's device like a task's device part, so it never takes memory from
    // another process's passes (without the lock file it runs unheld).
    let named = budget::setting().unwrap_or_else(|e| {
        notices.push(e);
        None
    });
    let budget = {
        let lock = parallaxcraft_worker::admission::app_data_dir()
            .map(|d| d.join("workstation").join(parallaxcraft_worker::device::lock_file_of(&info.id)));
        let _hold =
            parallaxcraft_worker::device::DeviceHold::take(lock.as_deref(), &AtomicBool::new(false), false);
        budget::budget(named, Some(&runner), &info, parallaxcraft_worker::admission::machine_memory())
    };
    GpuOffer {
        setting: setting.clone(),
        memory: budget.bytes,
        slots: vec![GpuSlotOffer { device: info.clone(), memory: budget.bytes, budget }],
        budget: Some(budget),
        device: Some(info),
        kernels,
        self_test: Some(test),
        notices,
    }
}

/// One limit of the chosen adapter against the baseline profile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LimitLine {
    pub name: &'static str,
    pub baseline: u64,
    pub adapter: u64,
    /// The adapter meets the baseline in this limit.
    pub meets: bool,
}

/// What `parallaxcraft doctor` shows of this node's GPUs (plans/speed.md §S3; plans/fv/jobs.md
/// §4.12): the devices, the choice of the setting, the chosen adapter's limits against the
/// baseline profile, and the self-test with the cold and warm start of the runner.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Doctor {
    pub setting: String,
    /// The compute GPUs of the node, then the software adapters, one line each.
    pub devices: Vec<String>,
    /// The device the setting chooses.
    pub chosen: Option<AdapterInfo>,
    /// Why the setting chooses none.
    pub no_gpu: Option<String>,
    pub baseline_version: u32,
    pub limits: Vec<LimitLine>,
    /// One line for each row of the check table.
    pub self_test: Vec<String>,
    /// The GPU variants this node offers, as `kernel/variant`.
    pub offers: Vec<String>,
    /// The GPU-memory budget of admission and where it comes from (with a list of devices, the
    /// smallest).
    pub gpu_memory: Option<Budget>,
    /// The GPU slots of the setting, one line each: the device and its GPU-memory budget
    /// (plans/fv/jobs.md §4.7 "GPU slots").
    pub gpus: Vec<String>,
    /// The chosen GPU shares the system memory (unified memory): its budget caps the GPU side of
    /// the one pool that its tasks and the CPU tasks share (pxc-divi).
    pub unified_memory: bool,
    /// The system-memory budget of the tasks and where it comes from
    /// (`parallaxcraft_worker::admission::memory_source`).
    pub memory: String,
    /// The CPU slots of the tasks and where they come from.
    pub slots: String,
    /// Opening the device and the first run of the first kernel (pipelines compiled), ms.
    pub cold_start_ms: f64,
    /// The same run with the pipelines warm, ms.
    pub warm_start_ms: f64,
    pub notices: Vec<String>,
    /// A GPU is chosen and opened.
    pub usable_gpu: bool,
}

/// The `doctor` report for `setting`, measured now (not the cached offer of a run).
pub fn doctor(setting: &GpuSetting) -> Doctor {
    let devices = device::device_lines(&device::adapters());
    let (chosen, no_gpu, limits) = match device::chosen(setting) {
        Ok((info, have)) => (Some(info), None, limit_lines(&have)),
        Err(e) => (None, Some(e.to_string()), Vec::new()),
    };
    let offer = if chosen.is_some() {
        probe(setting)
    } else {
        GpuOffer::none(setting, no_gpu.clone().unwrap_or_default())
    };
    // The device opened through another backend than the chosen one (pxc-7xw2): that one and
    // its limits.
    let (chosen, limits) = match (&offer.device, &chosen) {
        (Some(opened), Some(info)) if opened != info => {
            match device::chosen(&GpuSetting::Device(opened.pinned())) {
                Ok((info, have)) => (Some(info), limit_lines(&have)),
                Err(_) => (chosen, limits),
            }
        }
        _ => (chosen, limits),
    };
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
    Doctor {
        setting: setting.to_string(),
        devices,
        usable_gpu: offer.device.is_some(),
        no_gpu: if offer.device.is_some() { None } else { no_gpu.or_else(|| offer.notices.first().cloned()) },
        chosen,
        baseline_version: BASELINE.version,
        limits,
        self_test: offer
            .self_test
            .as_ref()
            .map(|t| t.results.iter().map(|r| r.line()).collect())
            .unwrap_or_default(),
        offers: offer.kernels.iter().cloned().collect(),
        unified_memory: offer.device.as_ref().is_some_and(|d| d.kind == "integrated"),
        gpu_memory: offer.budget,
        gpus: offer
            .slots
            .iter()
            .map(|s| {
                format!(
                    "{}: {:.1} GiB of GPU memory",
                    s.device.line(),
                    s.memory as f64 / f64::from(1u32 << 30)
                )
            })
            .collect(),
        memory: parallaxcraft_worker::admission::memory_source(),
        slots: slots_source(),
        cold_start_ms: offer.self_test.as_ref().map_or(0.0, |t| ms(t.cold_start)),
        warm_start_ms: offer.self_test.as_ref().map_or(0.0, |t| ms(t.warm_start)),
        notices: offer.notices,
    }
}

/// The limits of an adapter against the baseline profile.
fn limit_lines(have: &parallaxcraft_gpu::baseline::Baseline) -> Vec<LimitLine> {
    BASELINE
        .entries()
        .iter()
        .zip(have.entries())
        .map(|(b, a)| LimitLine {
            name: b.name,
            baseline: b.value,
            adapter: a.value,
            meets: if b.smaller_is_better { a.value <= b.value } else { a.value >= b.value },
        })
        .collect()
}

/// The CPU slots of the tasks and where they come from, for a person.
pub fn slots_source() -> String {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    match parallaxcraft_worker::admission::slots_setting() {
        Ok(Some(n)) if n < cores => format!("{n} from the setting, of {cores} cores"),
        _ => format!("{cores}, the cores of this computer"),
    }
}

/// Where the committed tasks of a stage ran, for its report (plans/speed.md §S2 rule 3): `gpu`,
/// `cpu: <why>`, or `gpu for N tasks, cpu for M: <why>`; `None` when no task committed. `gpu`
/// is followed by ` (<device>)` from the grants of the committed attempts, never from the GPU
/// of the asking process; a result with none (a cache hit) stays plain `gpu`. `gpu_kinds`: the
/// kinds of the stage that have a GPU kernel ([`stage_gpu_kinds`]); where there are any, only
/// their tasks count, since a task of another kind (C5's plan) is CPU work by design, not a
/// fallback.
pub fn ran_on(job: &JobState, tasks: &[&TaskState], gpu_kinds: &[&str]) -> Option<String> {
    use parallaxcraft_pipeline::task::DEVICE_UNAVAILABLE;
    let on_gpu = |t: &TaskState, v: u32| t.spec.profile_of(v) != CPU_PROFILE;
    let counted = |t: &TaskState| gpu_kinds.is_empty() || gpu_kinds.contains(&t.spec.kind.as_str());
    let committed: Vec<(&TaskState, u32)> = tasks
        .iter()
        .filter(|t| counted(t))
        .filter_map(|t| t.commit.as_ref().map(|c| (*t, c.variant)))
        .collect();
    if committed.is_empty() {
        return None;
    }
    let gpu = committed.iter().filter(|(t, v)| on_gpu(t, *v)).count();
    let cpu = committed.len() - gpu;
    // More than one where a resumed job went on with another GPU.
    let devices: BTreeSet<&str> = committed
        .iter()
        .filter(|(t, v)| on_gpu(t, *v))
        .filter_map(|(t, _)| job.attempts.get(&t.commit.as_ref()?.attempt?)?.device.as_deref())
        .collect();
    let named = if devices.is_empty() {
        "gpu".to_string()
    } else {
        format!("gpu ({})", devices.into_iter().collect::<Vec<_>>().join(", "))
    };
    if cpu == 0 {
        return Some(named);
    }
    let has_gpu_variant = |t: &TaskState| t.spec.profiles.iter().any(|p| p != CPU_PROFILE);
    let planned = committed.iter().any(|(t, _)| has_gpu_variant(t));
    let why = if gpu_kinds.is_empty() {
        "no GPU kernel yet".to_string()
    } else if !planned {
        "no GPU variant in this run (the gpu setting, no usable GPU, or the kernel's self-test)".into()
    } else {
        // The ends of the GPU attempts of the tasks that committed on the CPU; a task whose own
        // kernel had no GPU variant in this run (a stage with kinds of several kernels, one of
        // them not offered) says that instead.
        const NOT_OFFERED: &str = "their kernel had no GPU variant in this run";
        // A resource end names its error (the out-of-memory text or the limit it passed): the
        // first text of each class, with the count of the attempts that ended so.
        let mut ends: BTreeMap<&str, (usize, String)> = BTreeMap::new();
        {
            let mut end = |class: &'static str, detail: &str| {
                let e = ends.entry(class).or_insert_with(|| (0, detail.to_string()));
                e.0 += 1;
            };
            if committed.iter().any(|(t, v)| !on_gpu(t, *v) && !has_gpu_variant(t)) {
                end(NOT_OFFERED, "");
            }
            for (t, _) in committed.iter().filter(|(t, v)| !on_gpu(t, *v) && has_gpu_variant(t)) {
                for a in
                    t.attempts.iter().filter_map(|id| job.attempts.get(id)).filter(|a| on_gpu(t, a.variant))
                {
                    match &a.end {
                        Some(AttemptEnd::Resource { class: ResourceClass::TaskSized, detail, .. }) => {
                            end("the GPU ran out of memory or the work passed its limits", detail);
                        }
                        // A runner that could not open the run's GPU is no lost device (pxc-i42u).
                        Some(AttemptEnd::Resource { class: ResourceClass::NodeSide, detail, .. })
                            if detail.contains(DEVICE_UNAVAILABLE) =>
                        {
                            end(DEVICE_UNAVAILABLE, detail);
                        }
                        Some(AttemptEnd::Resource { class: ResourceClass::NodeSide, detail, .. }) => {
                            end("the GPU device was lost", detail);
                        }
                        Some(AttemptEnd::Error { .. }) => end("the GPU kernel failed", ""),
                        _ => end("the GPU variant did not finish", ""),
                    }
                }
            }
        }
        let fell_back = committed.iter().any(|(t, v)| !on_gpu(t, *v) && has_gpu_variant(t));
        if fell_back && ends.keys().all(|e| *e == NOT_OFFERED) {
            ends.insert(
                "the GPU variant did not run (larger than the GPU budget, or the GPU was busy and the measured \
                 speeds said the CPU ends first)",
                (1, String::new()),
            );
        }
        ends.into_iter()
            .map(|(class, (n, detail))| match (n, detail.is_empty()) {
                (_, true) => class.to_string(),
                (1, false) => detail,
                (n, false) => format!("{detail} ({n} GPU attempts)"),
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    Some(if gpu == 0 {
        format!("cpu: {why}")
    } else {
        format!("{named} for {gpu} tasks, cpu for {cpu}: {why}")
    })
}

/// The statistics of a stage's tasks ([`parallaxcraft_jobs::TaskStats`]): summed over the
/// attempts that committed (a cache hit brings none; a failed or replaced attempt counts not).
pub fn stage_stats(job: &JobState, tasks: &[&TaskState]) -> BTreeMap<String, u64> {
    let mut sum = BTreeMap::<String, u64>::new();
    let ends = tasks
        .iter()
        .filter_map(|t| t.commit.as_ref()?.attempt)
        .filter_map(|a| job.attempts.get(&a)?.end.as_ref());
    for end in ends {
        if let AttemptEnd::Committed { stats, .. } = end {
            for (name, n) in stats {
                let c = sum.entry(name.clone()).or_default();
                *c = c.saturating_add(*n);
            }
        }
    }
    sum
}

/// The cost lines of the statistics for the report's `ran_on` (plans/speed.md §S4: the share of
/// close queries is reported): `; ray queries decided on the CPU: 1.2 % of 81 920`, and for the
/// colour tasks the candidate images and the samples by pyramid level (plans/fv/dense.md §5.13
/// "Visibility budget"): `; colour candidates: 28; samples by level: 1: 9 120, 2: 30 211`; or
/// nothing.
pub fn stats_line(stats: &BTreeMap<String, u64>) -> String {
    use parallaxcraft_pipeline::task::{
        STAT_COLOUR_CANDIDATES, STAT_COLOUR_LEVEL_SAMPLES, STAT_RAY_CPU_DECIDED, STAT_RAY_QUERIES,
    };
    let Some(&queries) = stats.get(STAT_RAY_QUERIES).filter(|q| **q > 0) else { return String::new() };
    let cpu = stats.get(STAT_RAY_CPU_DECIDED).copied().unwrap_or(0);
    #[allow(clippy::cast_precision_loss)]
    let share = 100.0 * cpu as f64 / queries as f64;
    let mut line = format!("; ray queries decided on the CPU: {share:.2} % of {queries}");
    if let Some(n) = stats.get(STAT_COLOUR_CANDIDATES) {
        line.push_str(&format!("; colour candidates: {n}"));
        let levels: Vec<(u32, u64)> = stats
            .iter()
            .filter_map(|(k, n)| Some((k.strip_prefix(STAT_COLOUR_LEVEL_SAMPLES)?.parse().ok()?, *n)))
            .collect();
        let mut levels = levels;
        levels.sort_unstable();
        let text: Vec<String> = levels.iter().map(|(l, n)| format!("{l}: {n}")).collect();
        if !text.is_empty() {
            line.push_str(&format!("; samples by level: {}", text.join(", ")));
        }
    }
    line
}

/// The task kinds of a stage package of the job, by package id, that have a GPU kernel.
pub fn stage_gpu_kinds(stage: &str) -> Vec<&'static str> {
    parallaxcraft_pipeline::stages::stage(stage)
        .map(|s| s.kinds().iter().filter(|k| k.gpu_kernel().is_some()).map(|k| k.info().id).collect())
        .unwrap_or_default()
}

/// Whether a stage of the job has a task kind with a GPU kernel: only such a job opens the GPU.
pub fn job_has_gpu_kernels(job: &JobState) -> bool {
    job.stages.iter().any(|s| !stage_gpu_kinds(&s.spec.kind).is_empty())
}

#[cfg(test)]
mod tests {
    use parallaxcraft_jobs::{
        AttemptId, AttemptState, Commit, FailurePolicy, JobId, JobRecord, TaskId, TaskSpec,
    };
    use parallaxcraft_types::ContentHash;

    use super::*;

    const HASH: ContentHash = ContentHash::from_bytes([0; 32]);

    /// A committed task: `profiles` of its variants, and the variant that committed.
    fn committed(id: &str, kind: &str, profiles: &[&str], variant: u32) -> TaskState {
        let spec = TaskSpec {
            id: TaskId::new(id).unwrap(),
            kind: kind.into(),
            kind_version: 1,
            required: true,
            input_errors: vec![],
            terminal_outcomes: vec![],
            resources: vec![],
            items: vec![],
            item_specs: vec![],
            inputs: vec![],
            after: vec![],
            after_items: vec![],
            keep: Default::default(),
            params: BTreeMap::new(),
            method: None,
            variants: 2,
            profiles: profiles.iter().map(ToString::to_string).collect(),
            replaces: None,
            redo_of: None,
            segment: None,
            reads_sources: false,
            splits: false,
            cpu_per_gpu_milli: 0,
            cpu_work: 0,
            gpu_work: 0,
        };
        TaskState {
            spec,
            stage: "bake".into(),
            place: 0,
            generation: 1,
            superseded: false,
            commit: Some(Commit { attempt: None, variant, output: HASH, released: false }),
            status: None,
            skip: None,
            terminal: None,
            budget: 0,
            rebound: false,
            attempts: vec![],
            items: vec![],
        }
    }

    /// A task of a CPU-only kind is not a fallback, and a real fallback still says why
    /// (plans/speed.md §S2 rule 3).
    #[test]
    fn only_tasks_of_gpu_kinds_can_have_fallen_back() {
        let mut job = JobState {
            job: JobId(1),
            request_id: "r".into(),
            request_hash: HASH,
            revision: HASH,
            policy: FailurePolicy::Stop,
            stages: vec![],
            tasks: BTreeMap::new(),
            attempts: BTreeMap::new(),
            pause: None,
            cancelled: false,
            ended: false,
        };
        let kinds = ["k.bake"];
        let on_gpu = committed("bake/a", "k.bake", &["gpu:gpu", "cpu"], 0);
        let cpu_only = committed("bake/finish", "k.finish", &[], 0);
        assert_eq!(ran_on(&job, &[&on_gpu, &cpu_only], &kinds).as_deref(), Some("gpu"));

        let mut fell_back = committed("bake/b", "k.bake", &["gpu:gpu", "cpu"], 1);
        fell_back.attempts.push(AttemptId(1));
        job.attempts.insert(
            AttemptId(1),
            AttemptState {
                task: fell_back.spec.id.clone(),
                generation: 1,
                variant: 0,
                node: "n".into(),
                cpu: 1,
                device: None,
                budget: 0,
                lost: false,
                retired: false,
                end: Some(AttemptEnd::Resource {
                    class: ResourceClass::TaskSized,
                    detail: "the GPU ran out of memory: buffer of 3 GB".into(),
                    used: None,
                }),
            },
        );
        assert_eq!(
            ran_on(&job, &[&on_gpu, &fell_back, &cpu_only], &kinds).as_deref(),
            Some("gpu for 1 tasks, cpu for 1: the GPU ran out of memory: buffer of 3 GB")
        );

        // The device is the one of the grant record, also for a reader that has no GPU: the
        // grant of the GPU variant names it, the committed attempt keeps it.
        let granted = committed("bake/c", "k.bake", &["gpu:gpu", "cpu"], 0);
        let id = granted.spec.id.clone();
        job.tasks.insert(id.clone(), granted.into());
        let grant = |variant| JobRecord::Grant {
            job: JobId(1),
            attempt: AttemptId(2),
            task: id.clone(),
            generation: 1,
            variant,
            node: "n".into(),
            cpu: 1,
            device: None,
        };
        let mut grants = vec![grant(1), grant(0)];
        job.name_device(&mut grants, Some("Card A"));
        assert!(matches!(&grants[0], JobRecord::Grant { device: None, .. }), "a CPU variant");
        job.attempts.remove(&AttemptId(1));
        let mut written = grants.pop().unwrap();
        if let JobRecord::Grant { attempt, .. } = &mut written {
            *attempt = AttemptId(1);
        }
        job.apply(&written).unwrap();
        let mut on_card = (*job.tasks[&id]).clone();
        on_card.commit =
            Some(Commit { attempt: Some(AttemptId(1)), variant: 0, output: HASH, released: false });
        assert_eq!(ran_on(&job, &[&on_card, &cpu_only], &kinds).as_deref(), Some("gpu (Card A)"));
    }
}
