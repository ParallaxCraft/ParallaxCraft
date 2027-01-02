//! The preflight estimate and "what runs again" (plans/fv/jobs.md §4.12 "Preflight", row M1-07;
//! plans/fv/platform.md §5.16), the speed history they read ([`history`]; §4.7, measured
//! speeds), and the time left of a running job ([`forecast`], on the sizes of [`sizes`]).
//!
//! One planner: the engine runs the command of the request on a dry project
//! ([`parallaxcraft_project::Project::open_dry`]) with the code of a run, and its job is
//! planned by [`parallaxcraft_coord::Coordinator::plan_only`]: the same stage reuse, plan
//! rounds and task lookups as a run, with no attempt. This module only reads the planned job:
//! it counts, and it prices the tasks that run with the measured speeds.

pub mod forecast;
pub mod history;
pub mod sizes;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use parallaxcraft_commands::estimate::{
    Amount, EstimateReport, RunTime, StepEstimate, StepPlan, StorageEstimate, TaskClassEstimate,
};
use parallaxcraft_coord::speed::{KindUse, kind_class};
use parallaxcraft_coord::{CoordError, Coordinator, JobHead, StageHead};
use parallaxcraft_jobs::{CPU_PROFILE, JobState, StageOutcome, StageState, TaskId, TaskState};
use parallaxcraft_types::{DeclaredStorage, Resources};

use crate::gpu::GpuOffer;
pub use history::{SPEEDS_FILE, SpeedHistory};

/// What the estimate needs besides the planned job.
pub(crate) struct Context<'a> {
    pub state: &'a JobState,
    /// The steps of the request, for their parameters and export destinations.
    pub steps: &'a [parallaxcraft_pipeline::workflow::JobStep],
    /// The job whose request is planned again (`job.again`).
    pub earlier: Option<JobHead>,
    /// The steps of the other jobs that the unplanned steps take their ranges from.
    pub earlier_steps: Vec<EarlierStep>,
    /// The full budget of the node, its GPU included.
    pub full: Resources,
    /// Runner processes: the slots, and the runners that are kept warm now.
    pub slots: usize,
    pub kept_runners: usize,
    pub history: SpeedHistory,
    pub offer: Option<&'a GpuOffer>,
    /// The device line of the run's GPU, for the GPU classes.
    pub device: Option<String>,
    pub project: PathBuf,
    pub scratch: Option<PathBuf>,
    /// The free space of the project store, within its stated budget (`None`: not known).
    pub store_free: Option<u64>,
    /// Capabilities the request needs that are missing.
    pub missing: Vec<String>,
    /// The storage that planned stages declare for their layers, by step (the depth layers).
    pub declared: BTreeMap<String, DeclaredStorage>,
}

/// The tasks of a planned stage, sorted by what the next run does with them.
struct Sorted<'a> {
    hits: u64,
    runs: Vec<&'a TaskState>,
    undecided: Vec<&'a TaskState>,
}

fn sort_tasks<'a>(state: &'a JobState, stage: &'a StageState, ready: &[&TaskId]) -> Sorted<'a> {
    let mut sorted = Sorted { hits: 0, runs: Vec::new(), undecided: Vec::new() };
    for t in state.active_tasks(stage) {
        match t.commit {
            Some(c) if c.attempt.is_none() => sorted.hits += 1,
            // A task that ended before (a skip, a terminal outcome, a commit) runs nothing.
            _ if t.closed() => {}
            // Looked up with no hit, or a task that reads the sources (never looked up).
            _ if t.spec.reads_sources || ready.contains(&&t.spec.id) => sorted.runs.push(t),
            // Its key needs a result of this job that does not exist yet.
            _ => sorted.undecided.push(t),
        }
    }
    sorted
}

/// A task class for a person: `<kind> on the CPU`, `<kind> on <device>`.
fn class_text(class: &str) -> String {
    let mut parts = class.splitn(3, '|');
    let (kind, profile, device) = (parts.next(), parts.next(), parts.next());
    match (kind, profile, device) {
        (Some(k), Some(CPU_PROFILE), _) => format!("{k} on the CPU"),
        (Some(k), Some(_), Some(d)) => format!("{k} on {d}"),
        _ => class.to_string(),
    }
}

/// The class of a task's first variant on this run (its device for a GPU variant).
fn class_of(t: &TaskState, state: &JobState, device: Option<&str>) -> (String, String) {
    let variant = state.current_variant(t).unwrap_or(0);
    let profile = t.spec.profile_of(variant).to_string();
    let device = (profile != CPU_PROFILE).then_some(device).flatten();
    (kind_class(&t.spec.kind, &profile, device), profile)
}

/// The time and bytes of `tasks` from the speed history: `None` with the first class that has
/// no measurement.
fn price(c: &Context<'_>, tasks: &[&TaskState]) -> Result<(u64, u64), String> {
    priced(&c.history, c.state, c.device.as_deref(), &c.full, tasks)
}

/// [`price`] from its parts: the tasks of one reservation size run side by side, as many as the
/// node's CPU cores hold; the groups one after the other.
fn priced(
    history: &SpeedHistory,
    state: &JobState,
    device: Option<&str>,
    full: &Resources,
    tasks: &[&TaskState],
) -> Result<(u64, u64), String> {
    // By reservation: the CPU cores of a CPU task, the GPU places of a GPU task (the GPU tasks
    // in flight share the device's places, however many cores the node has).
    let mut by_need: BTreeMap<(u32, u32), (f64, usize)> = BTreeMap::new();
    let mut bytes = 0f64;
    for t in tasks {
        let (class, _) = class_of(t, state, device);
        let (ms, b) = history
            .per_item(&class, t.spec.kind_version)
            .ok_or_else(|| format!("no measured speed of {}", class_text(&class)))?;
        let variant = state.current_variant(t).unwrap_or(0);
        let work = t.spec.work_size(variant) as f64;
        let need = t.spec.resources_on(variant, full);
        let e = by_need.entry((need.gpu, need.cpu.max(1))).or_default();
        e.0 += ms * work;
        e.1 += 1;
        bytes += b * work;
    }
    let wall: f64 = by_need
        .iter()
        .map(|((gpu, cpu), (ms, n))| {
            let side_by_side = if *gpu > 0 {
                full.gpu_tasks_side_by_side(*gpu, 0).unwrap_or(1)
            } else {
                (full.cpu.max(1) / cpu).max(1)
            };
            ms / (side_by_side as f64).min(*n as f64).max(1.0)
        })
        .sum();
    Ok((wall.round() as u64, bytes.round() as u64))
}

/// The speed rule's measured times from `history`: the wall time of a task's class on a variant
/// (`device` names the GPU of a GPU variant) per unit of work, times the task's work size
/// (`TaskSpec::work_size`), and the same of its device use on a GPU variant (pxc-4d3d).
pub fn speed_rule(history: SpeedHistory, device: Option<String>) -> parallaxcraft_coord::SpeedRule {
    let history = std::sync::Arc::new(history);
    let class = move |spec: &parallaxcraft_jobs::TaskSpec, variant: u32| {
        let profile = spec.profile_of(variant);
        let device = (profile != CPU_PROFILE).then_some(device.as_deref()).flatten();
        kind_class(&spec.kind, profile, device)
    };
    let class = std::sync::Arc::new(class);
    let (h, c) = (std::sync::Arc::clone(&history), std::sync::Arc::clone(&class));
    parallaxcraft_coord::SpeedRule {
        ms: Box::new(move |spec, variant| {
            let (ms, _) = h.per_item(&c(spec, variant), spec.kind_version)?;
            Some(ms * spec.work_size(variant) as f64)
        }),
        device: Box::new(move |spec, variant| {
            if spec.profile_of(variant) == CPU_PROFILE {
                return None;
            }
            let d = history.device_per_item(&class(spec, variant), spec.kind_version)?;
            let work = spec.work_size(variant) as f64;
            Some(parallaxcraft_jobs::DeviceTime { wait_ms: d.wait_ms * work, held_ms: d.held_ms * work })
        }),
    }
}

/// The sizes known before the job counts them ([`forecast::Setup::before`]): the photos that an
/// ingest of the job that runs would list from `sources`, and their pixels from the headers.
/// Nothing when the job has no ingest to run.
pub(crate) fn sizes_before(
    state: &JobState,
    sources: &[parallaxcraft_pipeline::stage::SourceRoot],
) -> forecast::Known {
    use sizes::Fact;
    let mut known: forecast::Known = [None; sizes::FACTS];
    let ingest = state
        .stages
        .iter()
        .any(|s| s.spec.kind == sizes::producer(Fact::Photos) && s.reuse.is_none() && s.end.is_none());
    if ingest
        && let Some((photos, pixels)) =
            parallaxcraft_pipeline::stages::c01_ingest::photos_before_ingest(sources)
        && photos > 0
    {
        known[Fact::Photos as usize] = Some(photos as f64);
        known[Fact::Pixels as usize] = pixels.map(|p| p as f64);
    }
    known
}

/// The meter of the job that runs, with the clock of this process: the time used counts from the
/// start of the run here (a resumed job starts again at 0).
#[derive(Debug)]
pub struct RunClock {
    meter: forecast::RunMeter,
    started: std::time::Instant,
    /// The last estimate with its time, and the time before which there is no new one.
    last: Option<(u64, RunTime)>,
    wait_until: u64,
    /// The estimate at the first look at the job, the run's 0 %: what the preflight said before
    /// the start (pxc-14mq).
    first: Option<RunTime>,
}

/// The least time between two estimates, and the time that one may cost: a thousandth of it.
const EVERY_MS: u64 = 1_000;
const COST: u64 = 1_000;

impl RunClock {
    pub fn start(setup: forecast::Setup) -> Self {
        Self {
            meter: forecast::RunMeter::new(setup),
            started: std::time::Instant::now(),
            last: None,
            wait_until: 0,
            first: None,
        }
    }

    /// Takes in the state of the job.
    pub fn observe(&mut self, state: &JobState) {
        let now = self.now();
        self.meter.observe(now, state);
        if self.first.is_none() {
            self.first = Some(self.meter.read(now, state));
        }
    }

    /// The estimate at the first look at the job.
    pub fn first(&self) -> Option<&RunTime> {
        self.first.as_ref()
    }

    /// Takes in the state of the job and gives its time, used and left. Between two estimates
    /// it is the last one, moved by the time that has passed.
    pub fn read(&mut self, state: &JobState) -> RunTime {
        let now = self.now();
        self.meter.observe(now, state);
        if let Some((at, last)) = &self.last
            && now < self.wait_until
            && !state.ended
        {
            return last.later(now.saturating_sub(*at));
        }
        let clock = std::time::Instant::now();
        let time = self.meter.read(now, state);
        let cost = u64::try_from(clock.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.wait_until = now + EVERY_MS.max(cost.saturating_mul(COST) / 1_000);
        self.last = Some((now, time.clone()));
        time
    }

    /// What the job measured, for the speed history.
    pub fn measured(&self, state: &JobState, uses: &BTreeMap<String, KindUse>) -> history::Measured {
        self.meter.measured(state, uses)
    }

    fn now(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// The step that `stage` waits for: the first of its inputs with no result yet.
fn waits_for(state: &JobState, stage: &StageState) -> Option<String> {
    stage.spec.after.iter().find(|a| state.stage(a).is_none_or(|s| s.end.is_none())).cloned()
}

/// A planned step of an earlier job, of a stage package that a step not planned yet has too.
pub(crate) struct EarlierStep {
    kind: String,
    tasks: u64,
    /// Its time (ms) and bytes, priced from the speed history as its tasks would run now;
    /// `None`: a class of it is not measured.
    price: Option<(u64, u64)>,
}

/// Whether a step is planned only after an earlier one has its result.
fn unplanned(stage: &StageState) -> bool {
    stage.reuse.is_none() && stage.generation == 0 && stage.end.is_none()
}

/// The steps of the other jobs that the unplanned steps of `state` take their ranges from. The
/// jobs that have one are read one at a time ([`Coordinator::visit`]).
pub(crate) fn earlier_steps(
    coord: &Coordinator,
    state: &JobState,
    history: &SpeedHistory,
    device: Option<&str>,
    full: &Resources,
) -> Result<Vec<EarlierStep>, CoordError> {
    let kinds: BTreeSet<&str> =
        state.stages.iter().filter(|s| unplanned(s)).map(|s| s.spec.kind.as_str()).collect();
    let has_one = |s: &StageHead| s.generation > 0 && s.complete && kinds.contains(s.spec.kind.as_str());
    let jobs: Vec<_> =
        coord.jobs().filter(|j| j.job != state.job && j.stages.iter().any(has_one)).map(|j| j.job).collect();
    let mut steps = Vec::new();
    for job in jobs {
        coord.visit(job, |j| {
            for s in &j.stages {
                if s.generation > 0 && s.complete && kinds.contains(s.spec.kind.as_str()) {
                    let tasks: Vec<&TaskState> = j.active_tasks(s).collect();
                    steps.push(EarlierStep {
                        kind: s.spec.kind.clone(),
                        tasks: tasks.len() as u64,
                        price: priced(history, j, device, full, &tasks).ok(),
                    });
                }
            }
        })?;
    }
    Ok(steps)
}

/// The task counts of steps of the same stage package in earlier jobs (a range for a step
/// that is planned only after an earlier one).
fn earlier_counts(c: &Context<'_>, kind: &str) -> Option<(u64, u64)> {
    let counts: Vec<u64> = c.earlier_steps.iter().filter(|s| s.kind == kind).map(|s| s.tasks).collect();
    Some((*counts.iter().min()?, *counts.iter().max()?))
}

/// The time and bytes of the step of `kind` in earlier jobs, each priced from the speed history
/// as the tasks it planned would run now: the least and the most (time, then bytes); `None`
/// when no earlier step of the kind has every class measured.
fn earlier_prices(c: &Context<'_>, kind: &str) -> Option<((u64, u64), (u64, u64))> {
    let (ms, bytes): (Vec<u64>, Vec<u64>) =
        c.earlier_steps.iter().filter(|s| s.kind == kind).filter_map(|s| s.price).unzip();
    Some(((*ms.iter().min()?, *ms.iter().max()?), (*bytes.iter().min()?, *bytes.iter().max()?)))
}

/// What changed for a step since the same step of the earlier job: the steps it reads that
/// computed again, or its key (its settings, parameters or kinds).
fn changed(c: &Context<'_>, stage: &StageState) -> Vec<String> {
    let Some(old) = c.earlier.as_ref().and_then(|e| e.stage(&stage.spec.id)) else { return Vec::new() };
    let mut out = Vec::new();
    for read in &stage.spec.after {
        let now = c.state.stage(read);
        if now.is_some_and(|s| s.reuse.is_none() && s.end.is_none()) {
            out.push(format!("it reads {read}, which runs again"));
        }
    }
    if out.is_empty() && old.key.is_some() && stage.key.is_some() && old.key != stage.key {
        out.push("its key changed: a saved setting, a parameter, or a task version it reads".into());
    }
    out
}

/// The estimate of the planned job of `c`.
pub(crate) fn build(c: &Context<'_>) -> EstimateReport {
    let state = c.state;
    let ready: Vec<&TaskId> = state.lookup_ready_ids().collect();
    let mut report = EstimateReport { missing: c.missing.clone(), ..EstimateReport::default() };
    let mut total_tasks = Amount::exact(0);
    let mut total_runs = Amount::exact(0);
    let mut project_bytes = Amount::exact(0);
    let mut export_bytes: Vec<(String, PathBuf, Amount)> = Vec::new();
    let mut classes: BTreeMap<String, TaskClassEstimate> = BTreeMap::new();
    let mut gpu_runs = false;
    let mut most_side_by_side = 0usize;
    // The declared layers of the steps that run: from a stage plan (a known need) and
    // provisional ones (checked again when the stage plans).
    let mut declared_known: Vec<(String, u64)> = Vec::new();
    let mut declared_provisional: Vec<(String, u64)> = Vec::new();
    for stage in &state.stages {
        let kind = stage.spec.kind.clone();
        let mut step = StepEstimate {
            step: stage.spec.id.clone(),
            stage: kind.clone(),
            plan: StepPlan::None,
            reason: None,
            tasks: Amount::exact(0),
            hits: 0,
            runs: Amount::exact(0),
            run_tasks: Vec::new(),
            undecided: 0,
            changed: Vec::new(),
            time_ms: Amount::exact(0),
            written_bytes: Amount::exact(0),
            runs_on: None,
        };
        if let Some(r) = &stage.reuse {
            step.plan = StepPlan::Reused;
            step.reason = Some(format!("the result of step {} of job {}", r.stage, r.job));
        } else if stage.generation == 0 && stage.end.is_none() {
            step.plan = StepPlan::AfterEarlier;
            let after = waits_for(state, stage).unwrap_or_else(|| "an earlier step".into());
            let reason = format!("planned when {after} has its result");
            step.tasks = match earlier_counts(c, &kind) {
                Some((low, high)) => Amount::Range {
                    low,
                    high,
                    reason: format!("{reason}; earlier runs planned {low} to {high}"),
                },
                None => Amount::not_known(reason.clone()),
            };
            step.runs = step.tasks.clone();
            (step.time_ms, step.written_bytes) = match earlier_prices(c, &kind) {
                Some(((t0, t1), (b0, b1))) => {
                    let why = format!("{reason}; the tasks of earlier runs at the measured speeds");
                    (
                        Amount::Range { low: t0, high: t1, reason: why.clone() },
                        Amount::Range { low: b0, high: b1, reason: why },
                    )
                }
                None => (Amount::not_known(reason.clone()), Amount::not_known(reason.clone())),
            };
            step.reason = Some(reason);
            step.changed = vec![format!("it reads {after}, which runs again")];
        } else if stage.generation == 0 {
            step.reason = stage.end.as_ref().map(outcome_text);
        } else {
            step.plan = StepPlan::Planned;
            let sorted = sort_tasks(state, stage, &ready);
            let planned = state.active_tasks(stage).count() as u64;
            step.hits = sorted.hits;
            step.undecided = sorted.undecided.len() as u64;
            step.run_tasks = sorted.runs.iter().map(|t| t.spec.id.as_str().to_string()).collect();
            let runs = sorted.runs.len() as u64;
            let more =
                &format!("at least {planned} tasks: the stage plans more from the results of its first ones");
            let undecided_reason = "their keys need results of this run: no hit is promised";
            step.tasks =
                if stage.complete { Amount::exact(planned) } else { Amount::not_known(more.as_str()) };
            step.runs = match (stage.complete, step.undecided) {
                (false, _) => Amount::not_known(more.as_str()),
                (true, 0) => Amount::exact(runs),
                (true, u) => Amount::Range { low: runs, high: runs + u, reason: undecided_reason.into() },
            };
            let mut all: Vec<&TaskState> = sorted.runs.clone();
            all.extend(sorted.undecided.iter().copied());
            most_side_by_side = most_side_by_side.max(all.len());
            let mut on: Vec<String> = Vec::new();
            for t in &all {
                let (class, profile) = class_of(t, state, c.device.as_deref());
                let gpu = profile != CPU_PROFILE;
                gpu_runs |= gpu;
                let where_ = if gpu {
                    format!("gpu ({})", c.device.as_deref().unwrap_or("gpu"))
                } else {
                    "cpu".into()
                };
                if !on.contains(&where_) {
                    on.push(where_);
                }
                let variant = state.current_variant(t).unwrap_or(0);
                let need = t.spec.resources_on(variant, &c.full);
                let fits = state.fitting_variant(t, &c.full).is_some();
                let e = classes.entry(class.clone()).or_insert_with(|| TaskClassEstimate {
                    class: class_text(&class),
                    tasks: 0,
                    cpu: 0,
                    memory_bytes: 0,
                    gpu_memory_bytes: 0,
                    scratch_bytes: 0,
                    node_cpu: c.full.cpu,
                    node_memory_bytes: c.full.memory,
                    node_gpu_memory_bytes: c.full.gpu_memory,
                    shortfall: false,
                });
                e.tasks += 1;
                e.cpu = e.cpu.max(need.cpu);
                // The declared reservation, or the measured peak of the class when larger.
                let measured = c.history.peak_memory(&class);
                e.memory_bytes = e.memory_bytes.max(need.memory).max(measured);
                e.gpu_memory_bytes = e.gpu_memory_bytes.max(need.gpu_memory_held());
                e.scratch_bytes = e.scratch_bytes.max(need.scratch);
                if !fits && !e.shortfall {
                    e.shortfall = true;
                    report.shortfalls.push(format!(
                        "{} ({}) cannot fit the full budget of this workstation with any of its variants: {}",
                        t.spec.id,
                        t.spec.kind,
                        need.shortfall(&c.full).unwrap_or_default()
                    ));
                    report.options.extend(options(c, stage, &need));
                }
            }
            step.runs_on = (!on.is_empty()).then(|| on.join(", "));
            let priced = |tasks: &[&TaskState]| price(c, tasks);
            match (priced(&sorted.runs), priced(&all)) {
                (Ok((ms, bytes)), Ok((ms_all, bytes_all))) if stage.complete => {
                    let range = |low: u64, high: u64| {
                        if low == high {
                            Amount::exact(low)
                        } else {
                            Amount::Range { low, high, reason: undecided_reason.into() }
                        }
                    };
                    step.time_ms = range(ms, ms_all);
                    step.written_bytes = range(bytes, bytes_all);
                }
                (Err(e), _) | (_, Err(e)) => {
                    step.time_ms = Amount::not_known(e.clone());
                    step.written_bytes = Amount::not_known(e);
                }
                _ => {
                    step.time_ms = Amount::not_known(more.as_str());
                    step.written_bytes = Amount::not_known(more.as_str());
                }
            }
            if let Some(d) = c.declared.get(&stage.spec.id).filter(|_| !all.is_empty() || !stage.complete) {
                // The declared layers in place of the measured bytes: of the tasks that run
                // (a hit writes nothing), all of them before the stage's own plan exists.
                let share = |n: usize| {
                    if planned == 0 || !stage.complete {
                        d.bytes
                    } else {
                        u64::try_from(u128::from(d.bytes) * n as u128 / u128::from(planned))
                            .unwrap_or(u64::MAX)
                    }
                };
                let (low, high) = (share(sorted.runs.len()), share(all.len()));
                let what = format!("step {} ({})", stage.spec.id, d.what);
                if d.provisional {
                    step.written_bytes = Amount::Range {
                        low,
                        high,
                        reason: format!("{}: provisional, checked again when the step plans", d.what),
                    };
                    declared_provisional.push((what, high));
                } else {
                    step.written_bytes = if low == high {
                        Amount::exact(low)
                    } else {
                        Amount::Range { low, high, reason: undecided_reason.into() }
                    };
                    declared_known.push((what, low));
                }
            }
            if all.is_empty() {
                step.time_ms = Amount::exact(0);
                step.written_bytes = Amount::exact(0);
            }
            step.changed = changed(c, stage);
            // CPU kernels where a GPU kernel exists: no usable GPU, or a stage planned to its
            // end whose tasks all run on the CPU (a stage whose first round is only its CPU plan
            // task says nothing yet).
            if let Some(o) = c.offer
                && !crate::gpu::stage_gpu_kinds(&kind).is_empty()
                && (o.device.is_none() || (stage.complete && step.runs_on.as_deref() == Some("cpu")))
            {
                let why = o.notices.first().cloned().unwrap_or_else(|| {
                    if o.device.is_none() { "no usable GPU" } else { "no task of the step fits the GPU" }
                        .into()
                });
                let time = step.time_ms.text(|ms| format!("{:.1} min", ms as f64 / 60_000.0));
                report.warnings.push(format!(
                    "step {} runs CPU kernels where a GPU kernel exists ({why}): {time} on the CPU, where \
                     the GPU path of a depth or surface step is many times faster",
                    stage.spec.id
                ));
            }
        }
        total_tasks = total_tasks.plus(&step.tasks);
        total_runs = total_runs.plus(&step.runs);
        report.hits += step.hits;
        // The bytes go to the store of the project; an export's also to its destination.
        project_bytes = project_bytes.plus(&step.written_bytes);
        if let Some(out) = c.steps.iter().find(|s| s.id == stage.spec.id).and_then(|s| s.output.as_ref()) {
            export_bytes.push((
                format!("export {}", stage.spec.id),
                out.path.clone(),
                step.written_bytes.clone(),
            ));
        }
        *report.counts.entry(kind).or_default() += 1;
        report.steps.push(step);
    }
    // One cold start for each runner that must start: as many as the tasks that run side by
    // side need, less the runners kept warm.
    let needed = most_side_by_side.min(c.slots.max(1));
    report.runner_starts = needed.saturating_sub(c.kept_runners) as u64;
    let cold = match report.runner_starts {
        0 => Amount::exact(0),
        n => match c.history.cold_start_ms(gpu_runs) {
            Some(ms) => Amount::exact(ms * n),
            None => Amount::not_known("no measured cold start of a runner"),
        },
    };
    report.cold_start_ms = Some(cold);
    report.tasks = Some(total_tasks);
    report.runs = Some(total_runs);
    report.storage = storage(c, project_bytes, export_bytes);
    let (shortfalls, warnings) = storage_check(&report.storage, &declared_known, &declared_provisional);
    if !shortfalls.is_empty() {
        report.options.push(
            "free space on the file system of the project, or a smaller size (size = 1/2, 1/4, 1/8)".into(),
        );
        // What the declaring steps offer instead (the surface: a smaller work volume).
        report.options.extend(
            c.declared.iter().filter_map(|(id, d)| d.offer.as_ref().map(|o| format!("step {id}: {o}"))),
        );
    }
    report.shortfalls.extend(shortfalls);
    report.warnings.extend(warnings);
    report.classes = classes.into_values().collect();
    report.options.sort();
    report.options.dedup();
    report
}

/// The storage check of the preflight (plans/fv/jobs.md §4.12): the layers that planned steps
/// declare from their own plans are a known need of the project store; more than its file
/// system has free is a shortfall, which stops the start. A provisional count, or the measured
/// bytes of the other steps, over the free space is a warning: an uncertain estimate is no
/// proof that the job cannot finish. The project root is the first of `storage`.
fn storage_check(
    storage: &[StorageEstimate],
    known: &[(String, u64)],
    provisional: &[(String, u64)],
) -> (Vec<String>, Vec<String>) {
    let (mut shortfalls, mut warnings) = (Vec::new(), Vec::new());
    let Some(project) = storage.first() else { return (shortfalls, warnings) };
    let Some(free) = project.free_bytes else { return (shortfalls, warnings) };
    let need: u64 = known.iter().map(|(_, b)| *b).fold(0, u64::saturating_add);
    let names = |list: &[(String, u64)]| list.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(", ");
    if need > free {
        shortfalls.push(format!(
            "the project store needs at least {need} bytes for {} and its file system has {free} free: {} short",
            names(known),
            need - free
        ));
        return (shortfalls, warnings);
    }
    let maybe = need.saturating_add(provisional.iter().map(|(_, b)| *b).fold(0, u64::saturating_add));
    let high = project.additional_bytes.bounds().map_or(0, |(_, h)| h);
    if maybe > free || high > free {
        let what = if provisional.is_empty() {
            "the measured bytes of its steps".to_string()
        } else {
            names(provisional)
        };
        warnings.push(format!(
            "the storage of {} may not fit: up to {} bytes, {free} free ({what})",
            project.roots.join(", "),
            maybe.max(high)
        ));
    }
    (shortfalls, warnings)
}

/// The options this build has for a task that cannot fit (D12.2: only implemented ones).
fn options(c: &Context<'_>, stage: &StageState, need: &Resources) -> Vec<String> {
    let mut out = Vec::new();
    let package = stage.spec.kind.as_str();
    let has_size = parallaxcraft_pipeline::stages::stage(package)
        .is_some_and(|p| p.info().params.iter().any(|p| p.key == "size"));
    if has_size && (need.memory > c.full.memory || need.gpu_memory_held() > c.full.gpu_memory_of_one()) {
        out.push(format!("step {}: a smaller size (size = 1/2, 1/4, 1/8)", stage.spec.id));
    }
    if need.gpu > 0 && need.gpu_memory_held() > c.full.gpu_memory {
        out.push("the gpu setting off: the CPU variant".into());
    }
    out
}

/// The text of a stage end for a reason.
fn outcome_text(o: &StageOutcome) -> String {
    match o {
        StageOutcome::Ok { .. } | StageOutcome::Partial { .. } => "it has its result".into(),
        StageOutcome::NoValidSolution { reason } => format!("no valid solution: {reason}"),
        StageOutcome::DependencyUnusable { upstream } => format!("{upstream} has no usable result"),
        StageOutcome::StoppedByPolicy => "stopped by the failure policy".into(),
    }
}

/// The storage of the run: the roots on one file system added together; a root whose file
/// system is not known stands alone, with a note.
fn storage(
    c: &Context<'_>,
    project_bytes: Amount,
    exports: Vec<(String, PathBuf, Amount)>,
) -> Vec<StorageEstimate> {
    let mut roots: Vec<(String, PathBuf, Amount)> =
        vec![(format!("project {}", c.project.display()), c.project.clone(), project_bytes)];
    if let Some(s) = &c.scratch {
        roots.push((
            format!("scratch {}", s.display()),
            s.clone(),
            Amount::not_known("the scratch use of a task is not measured yet"),
        ));
    }
    roots.extend(exports.into_iter().map(|(n, p, a)| (format!("{n} {}", p.display()), p, a)));
    let mut out: Vec<(Option<u64>, StorageEstimate)> = Vec::new();
    for (name, path, bytes) in roots {
        let fs = parallaxcraft_worker::admission::file_system_of(&path);
        match out.iter_mut().find(|(f, _)| fs.is_some() && *f == fs) {
            Some((_, e)) => {
                e.roots.push(name);
                e.additional_bytes = e.additional_bytes.plus(&bytes);
            }
            None => out.push((
                fs,
                StorageEstimate {
                    roots: vec![name],
                    additional_bytes: bytes,
                    free_bytes: parallaxcraft_worker::admission::free_space(&path),
                    note: fs.is_none().then(|| {
                        "the file system of this root is not known: it is not counted with the others".into()
                    }),
                },
            )),
        }
    }
    // The project store's file system: its free space within the store's stated budget.
    if let Some((_, project)) = out.first_mut() {
        project.free_bytes = c.store_free;
    }
    out.into_iter().map(|(_, e)| e).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(free: u64, additional: Amount) -> Vec<StorageEstimate> {
        vec![StorageEstimate {
            roots: vec!["project p".into()],
            additional_bytes: additional,
            free_bytes: Some(free),
            note: None,
        }]
    }

    /// The speed rule's times of a kind with a work size follow the size of each task, on both
    /// uses of the device too, not the mean of the class (pxc-j4u1): with the mean, the largest
    /// solve block of gopro-415 (31 s on the GPU, the mean 7.8 s) went to the CPU for 93 s
    /// (pxc-4d3d's replay). A kind with none scales by its items.
    #[test]
    fn the_speed_rule_scales_a_class_by_the_work_of_the_task() {
        let task = |work: u64, items: &[&str]| -> parallaxcraft_jobs::TaskSpec {
            let text = format!(
                "id = \"s/a\"\nkind = \"k\"\nkind_version = 1\nrequired = true\nvariants = 2\n\
                 profiles = [\"gpu:gpu\", \"cpu\"]\nitems = {items:?}\ngpu_work = {work}"
            );
            toml::from_str(&text).unwrap()
        };
        let (small, large) = (task(1_000, &[]), task(9_000, &[]));
        let mut used = KindUse::default();
        for (t, wall_ms) in [(&small, 2_000), (&large, 18_000)] {
            let usage = parallaxcraft_jobs::Usage { wall_ms, device_ms: wall_ms / 2, ..Default::default() };
            used.add(t.work_size(0), &usage);
        }
        let mut history = SpeedHistory::default();
        let run = history::ClassRun { version: 1, used, ..Default::default() };
        history.join(
            &history::Measured {
                classes: BTreeMap::from([(kind_class("k", "gpu:gpu", Some("d")), run)]),
                ..Default::default()
            },
            1,
        );
        let rule = speed_rule(history, Some("d".into()));
        for (t, ms) in [(&small, 2_000.0), (&large, 18_000.0)] {
            assert!(((rule.ms)(t, 0).unwrap() - ms).abs() < 1e-6);
            assert!(((rule.device)(t, 0).unwrap().held_ms - ms / 2.0).abs() < 1e-6);
        }
        assert_eq!(task(0, &["a", "b", "c"]).work_size(0), 3);
        assert_eq!(large.work_size(1), 1, "the CPU variant has a unit of its own");
    }

    /// The preflight stops a start only on a known need (the depth layers of a planned step)
    /// over the free space; a provisional count or measured bytes over it only warn (jobs §4.12:
    /// an uncertain estimate is no proof). Swapping the two either refuses runs that fit or
    /// starts runs that cannot.
    #[test]
    fn a_known_layer_need_stops_and_an_uncertain_one_warns() {
        let layers = |b: u64| vec![("step c05 (depth layers)".to_string(), b)];
        let (stop, warn) = storage_check(&project(100, Amount::exact(150)), &layers(150), &[]);
        assert_eq!((stop.len(), warn.len()), (1, 0), "{stop:?}");
        assert!(stop[0].contains("50 short"), "{stop:?}");
        let (stop, warn) = storage_check(&project(100, Amount::not_known("x")), &[], &layers(150));
        assert_eq!((stop.len(), warn.len()), (0, 1), "provisional: {warn:?}");
        let (stop, warn) = storage_check(&project(100, Amount::exact(120)), &layers(80), &[]);
        assert_eq!((stop.len(), warn.len()), (0, 1), "measured bytes over the free space: {warn:?}");
        let (stop, warn) = storage_check(&project(100, Amount::exact(80)), &layers(80), &[]);
        assert!(stop.is_empty() && warn.is_empty());
    }
}
