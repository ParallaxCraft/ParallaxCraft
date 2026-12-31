//! The times of the stages this coordinator ran (plans/fv/platform.md §3.10 rule 7;
//! plans/speed.md §S7 "The record"). A run report kept in memory for the run of this process:
//! no record and no cache key reads it; the speed rule reads its class times where the
//! workstation's history has none (pxc-nwvs), which changes where a task runs, never its bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use parallaxcraft_jobs::{AttemptId, DeviceTime, JobId, JobRecord, JobState, TaskId, Usage};

/// The times of one stage of a job in this process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageTiming {
    /// Wall time from the stage's first grant to its end, in milliseconds (from its first
    /// planning or reuse lookup when no attempt ran); `None` while the stage has not ended in
    /// this process. A stage planned early waits for its inputs and slots before its first
    /// grant: that wait is no time of the stage.
    pub wall_ms: Option<u64>,
    /// Of `wall_ms`, the time in which the stage itself worked: at least one attempt of it was
    /// open, or the coordinator planned or published it. A task that waits for slots that
    /// another stage holds is no work of this one, so this is the time to compare with a step
    /// of a run in sequence. All of `wall_ms` when no attempt ran; `None` with it.
    pub own_ms: Option<u64>,
    /// The CPU time of the attempts that ran, summed; `None` when an attempt had no process
    /// clock (tasks in threads, a platform with none).
    pub cpu_ms: Option<u64>,
    /// The wall time of the attempts that ran, summed (the work, without the waits).
    pub task_wall_ms: u64,
    /// The GPU time of the attempts that ran a GPU variant, summed; `None` when none did.
    pub gpu_ms: Option<u64>,
    /// Of `gpu_ms`, the pass time of the loops the device did not time (no timestamp queries):
    /// 0 where the device timed all of it.
    pub gpu_pass_ms: Option<u64>,
    /// Bytes its attempts read (store and sources) and published, summed.
    pub read_bytes: u64,
    pub written_bytes: u64,
    /// The largest peak resident memory of a runner during one of its attempts; `None` when
    /// no attempt reported one.
    pub peak_memory_bytes: Option<u64>,
    /// The runner start-up its attempts paid (process starts, devices opened, first pipeline
    /// compilations), summed; `None` when none paid any.
    pub startup_ms: Option<u64>,
    /// Runner processes started for its attempts.
    pub runner_starts: u64,
    /// The file work of its attempts, summed: files created, flushes of files and folders with
    /// their time, and all the time in file work (summed over each task's threads).
    pub files_created: u64,
    pub syncs: u64,
    pub sync_ms: u64,
    pub io_ms: u64,
    /// The variants that ran (execution profiles: `cpu`, `gpu:gpu`), with their attempts.
    pub variants: BTreeMap<String, u64>,
    /// Attempts that ran and reported an end with their use.
    pub attempts: u64,
    /// Tasks whose result came from the result cache (a checked binding: no attempt ran).
    pub hits: u64,
    /// The stage reused an earlier stage's result: no task ran.
    pub reused: bool,
}

impl StageTiming {
    /// The text of the variants that ran: the one variant, or each with its attempts
    /// (`cpu ×2, gpu:gpu ×5`); `None` when no attempt reported one.
    pub fn variant(&self) -> Option<String> {
        match self.variants.len() {
            0 => None,
            1 => self.variants.keys().next().cloned(),
            _ => Some(self.variants.iter().map(|(v, n)| format!("{v} ×{n}")).collect::<Vec<_>>().join(", ")),
        }
    }
}

/// The measured use of the attempts of one task class in a job: a task kind on one variant
/// profile and device (plans/fv/jobs.md §4.7, measured speeds; the engine keeps them as the
/// speed history of the workstation).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct KindUse {
    /// Attempts that reported their use, and the work of their tasks: their items, or what their
    /// kind counts in place of them (`TaskSpec::work_size`).
    pub attempts: u64,
    pub items: u64,
    /// Their wall time, less their start-up.
    pub wall_ms: u64,
    pub written_bytes: u64,
    /// The start-up that attempts paid (process starts, devices opened, pipelines compiled), and
    /// how many paid one.
    pub startup_ms: u64,
    pub startups: u64,
    /// The largest peak resident memory of a runner during one attempt (0: none reported):
    /// the measured working set of the class (plans/fv/jobs.md §4.7, the reservation holds the
    /// peak working set).
    #[serde(default)]
    pub peak_memory_bytes: u64,
    /// The largest memory of one committed attempt's own (its runner's peak less what the runner
    /// held when the task started) over the memory it reserved, in thousandths (0: none
    /// reported): how far the declaration of the class falls short of its use. The planner
    /// raises the reservations of the class by it (pxc-76jb).
    #[serde(default)]
    pub own_per_reserved_milli: u64,
    /// The attempts that ended for memory, and the largest own memory of one of them over its
    /// reservation, in thousandths (pxc-82zw). Kept apart from the committed attempts: one task
    /// whose size model missed says little of the others of its class (pxc-fftv), so the planner
    /// raises the class by them only where they are a share of its attempts
    /// (`SpeedHistory::memory_factor` of the engine).
    #[serde(default)]
    pub memory_ends: u64,
    #[serde(default)]
    pub ended_per_reserved_milli: u64,
    /// The largest memory reservation of its attempts (0: none known): the declaration that
    /// `cargo xtask memory-report` sets the peaks against.
    #[serde(default)]
    pub reserved_memory_bytes: u64,
    /// The time its attempts waited for the device and held it, summed (worker/src/device.rs;
    /// 0: none took the device): the speed rule's device queue (plans/fv/jobs.md §4.7, pxc-4d3d).
    #[serde(default)]
    pub device_wait_ms: u64,
    #[serde(default)]
    pub device_ms: u64,
}

impl KindUse {
    /// The device use of one item ([`DeviceTime`]); `None` when no attempt held the device.
    pub fn device_per_item(&self) -> Option<DeviceTime> {
        let items = self.items as f64;
        (self.device_ms > 0 && self.items > 0).then_some(DeviceTime {
            wait_ms: self.device_wait_ms as f64 / items,
            held_ms: self.device_ms as f64 / items,
        })
    }
}

impl KindUse {
    /// Adds the use of one attempt of a task of `items` items (its work size).
    pub fn add(&mut self, items: u64, usage: &Usage) {
        let startup = usage.startup_ms.unwrap_or(0);
        self.attempts += 1;
        self.items = self.items.saturating_add(items.max(1));
        self.wall_ms = self.wall_ms.saturating_add(usage.wall_ms.saturating_sub(startup));
        self.written_bytes = self.written_bytes.saturating_add(usage.written_bytes);
        self.device_wait_ms = self.device_wait_ms.saturating_add(usage.device_wait_ms);
        self.device_ms = self.device_ms.saturating_add(usage.device_ms);
        if usage.startup_ms.is_some() {
            self.startup_ms = self.startup_ms.saturating_add(startup);
            self.startups += 1;
        }
        let milli = self.add_memory(usage);
        self.own_per_reserved_milli = self.own_per_reserved_milli.max(milli);
    }

    /// Adds the memory of an attempt that ended for memory, whose time says nothing of the speed
    /// of its class, but whose use is the floor of the reservations of its task.
    pub fn add_memory_end(&mut self, usage: &Usage) {
        let milli = self.add_memory(usage);
        self.memory_ends += 1;
        self.ended_per_reserved_milli = self.ended_per_reserved_milli.max(milli);
    }

    /// Adds the peak and reservation of one attempt; gives its own memory over its reservation
    /// in thousandths (0: not reported).
    fn add_memory(&mut self, usage: &Usage) -> u64 {
        self.peak_memory_bytes = self.peak_memory_bytes.max(usage.peak_memory_bytes.unwrap_or(0));
        self.reserved_memory_bytes = self.reserved_memory_bytes.max(usage.reserved_memory_bytes.unwrap_or(0));
        match (usage.peak_memory_bytes, usage.reserved_memory_bytes) {
            (Some(peak), Some(reserved)) if reserved > 0 => {
                let own = peak.saturating_sub(usage.base_memory_bytes.unwrap_or(0));
                u64::try_from(u128::from(own) * 1000 / u128::from(reserved)).unwrap_or(u64::MAX)
            }
            _ => 0,
        }
    }

    /// Adds the memory of another record of the same class, not its time: an earlier write of
    /// the same run (whose counts this one holds), or memory ends alone.
    pub fn merge_memory(&mut self, other: &KindUse) {
        self.peak_memory_bytes = self.peak_memory_bytes.max(other.peak_memory_bytes);
        self.own_per_reserved_milli = self.own_per_reserved_milli.max(other.own_per_reserved_milli);
        self.reserved_memory_bytes = self.reserved_memory_bytes.max(other.reserved_memory_bytes);
        self.memory_ends = self.memory_ends.max(other.memory_ends);
        self.ended_per_reserved_milli = self.ended_per_reserved_milli.max(other.ended_per_reserved_milli);
    }

    /// Adds another record of the same class.
    pub fn merge(&mut self, other: &KindUse) {
        self.attempts = self.attempts.saturating_add(other.attempts);
        self.items = self.items.saturating_add(other.items);
        self.wall_ms = self.wall_ms.saturating_add(other.wall_ms);
        self.written_bytes = self.written_bytes.saturating_add(other.written_bytes);
        self.device_wait_ms = self.device_wait_ms.saturating_add(other.device_wait_ms);
        self.device_ms = self.device_ms.saturating_add(other.device_ms);
        self.startup_ms = self.startup_ms.saturating_add(other.startup_ms);
        self.startups = self.startups.saturating_add(other.startups);
        let ends = self.memory_ends.saturating_add(other.memory_ends);
        self.merge_memory(other);
        self.memory_ends = ends;
    }
}

/// The class of a task's attempt for the speed history: `<kind>|<profile>|<device>` (`cpu` as
/// the device of a CPU variant).
pub fn kind_class(kind: &str, profile: &str, device: Option<&str>) -> String {
    format!("{kind}|{profile}|{}", device.unwrap_or("cpu"))
}

/// When a stage works: while an attempt of it is open, or the coordinator plans or publishes it.
#[derive(Debug, Default)]
struct Work {
    attempts: BTreeSet<AttemptId>,
    /// The coordinator plans the stage or publishes its result.
    hosted: bool,
    /// The start of the open span of work.
    since: Option<Instant>,
    /// The closed spans, summed.
    done: Duration,
}

impl Work {
    /// Opens or closes the span at `now`, after a change of `attempts` or `hosted`.
    fn turn(&mut self, now: Instant) {
        if self.hosted || !self.attempts.is_empty() {
            self.since.get_or_insert(now);
        } else if let Some(since) = self.since.take() {
            self.done += now.saturating_duration_since(since);
        }
    }
}

#[derive(Debug)]
struct Open {
    planned: Instant,
    granted: Option<Instant>,
    work: Work,
    timing: StageTiming,
    /// The stage's span in a trace (plans/fv/platform.md §3.10 rule 7): from its planning to
    /// its end, never entered (the coordinator follows many stages at once).
    span: tracing::Span,
}

/// The timings of the stages, by job and step id.
#[derive(Debug, Default)]
pub(crate) struct Timings {
    stages: BTreeMap<(JobId, String), Open>,
    /// The use of each task class ([`kind_class`]), by job.
    kinds: BTreeMap<JobId, BTreeMap<String, KindUse>>,
    /// A coordinator that only plans (an estimate) opens no trace spans: the trace of a run
    /// holds the stages that ran.
    pub(crate) quiet: bool,
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

impl Timings {
    /// The coordinator starts to work on the stage: a planning round, its reuse lookup or its
    /// publish. The record that comes of it ends that work ([`Self::note`]).
    pub(crate) fn start(&mut self, job: JobId, stage: &str) {
        self.start_at(job, stage, Instant::now());
    }

    fn start_at(&mut self, job: JobId, stage: &str, now: Instant) {
        let quiet = self.quiet;
        let o = self.stages.entry((job, stage.to_string())).or_insert_with(|| Open {
            planned: now,
            granted: None,
            work: Work::default(),
            timing: StageTiming::default(),
            span: if quiet {
                tracing::Span::none()
            } else {
                tracing::info_span!("stage", step = stage, job = job.0)
            },
        });
        o.work.hosted = true;
        o.work.turn(now);
    }

    /// The coordinator's work on the stage ends.
    fn unhost(&mut self, job: JobId, stage: &str, now: Instant) {
        if let Some(o) = self.stages.get_mut(&(job, stage.to_string())) {
            o.work.hosted = false;
            o.work.turn(now);
        }
    }

    /// The stage that holds a task of the job.
    fn holder(&mut self, job: JobId, state: Option<&JobState>, task: &TaskId) -> Option<&mut Open> {
        let stage = state?.tasks.get(task)?.stage.clone();
        self.stages.get_mut(&(job, stage))
    }

    fn open(&mut self, job: JobId, stage: &str) -> Option<&mut StageTiming> {
        self.stages.get_mut(&(job, stage.to_string())).map(|o| &mut o.timing)
    }

    /// Notes what a durable record says: the start and end of an attempt, a hit, a reuse, the
    /// end of a stage. `state` is the job's state after the record.
    pub(crate) fn note(&mut self, record: &JobRecord, state: Option<&JobState>) {
        self.note_at(record, state, Instant::now());
    }

    fn note_at(&mut self, record: &JobRecord, state: Option<&JobState>, now: Instant) {
        match record {
            JobRecord::Grant { job, attempt, task, .. } => {
                if let Some(o) = self.holder(*job, state, task) {
                    if o.granted.is_none() {
                        // The wall time starts here, and with it the work in it.
                        o.granted = Some(now);
                        o.work = Work::default();
                    }
                    o.work.attempts.insert(*attempt);
                    o.work.turn(now);
                }
            }
            JobRecord::End { job, attempt, .. }
            | JobRecord::Retire { job, attempt }
            | JobRecord::Lost { job, attempt } => {
                if let Some(a) = state.and_then(|s| s.attempts.get(attempt))
                    && let Some(o) = self.holder(*job, state, &a.task)
                {
                    o.work.attempts.remove(attempt);
                    o.work.turn(now);
                }
            }
            JobRecord::Hit { job, task, .. } | JobRecord::ItemHit { job, task, .. } => {
                if let Some(o) = self.holder(*job, state, task) {
                    o.timing.hits += 1;
                }
            }
            JobRecord::Reuse { job, stage, .. } => {
                if let Some(t) = self.open(*job, stage) {
                    t.reused = true;
                }
                self.unhost(*job, stage, now);
            }
            JobRecord::StagePlan { job, stage, .. } => {
                // A plan after a reuse drops it (its re-check failed): the stage computes.
                if let Some(t) = self.open(*job, stage) {
                    t.reused = false;
                }
                self.unhost(*job, stage, now);
            }
            JobRecord::Pause { job, .. } | JobRecord::Cancel { job } => {
                // Nothing is planned or published now; the attempts in flight run on.
                for (_, o) in self.stages.iter_mut().filter(|((j, _), _)| j == job) {
                    o.work.hosted = false;
                    o.work.turn(now);
                }
            }
            JobRecord::StageEnd { job, stage, .. } => {
                if let Some(o) = self.stages.get_mut(&(*job, stage.clone()))
                    && o.timing.wall_ms.is_none()
                {
                    let wall = now.saturating_duration_since(o.granted.unwrap_or(o.planned));
                    o.work.hosted = false;
                    o.work.attempts.clear();
                    o.work.turn(now);
                    o.timing.wall_ms = Some(millis(wall));
                    o.timing.own_ms = Some(millis(if o.granted.is_some() { o.work.done } else { wall }));
                    o.span = tracing::Span::none();
                }
            }
            _ => {}
        }
    }

    /// Adds the use of an attempt of `stage`.
    pub(crate) fn used(&mut self, job: JobId, stage: &str, usage: Usage) {
        let Some(t) = self.open(job, stage) else { return };
        let first = t.attempts == 0;
        t.attempts += 1;
        t.task_wall_ms = t.task_wall_ms.saturating_add(usage.wall_ms);
        t.cpu_ms = match (first, t.cpu_ms, usage.cpu_ms) {
            (true, _, cpu) => cpu,
            (false, Some(sum), Some(cpu)) => Some(sum.saturating_add(cpu)),
            _ => None,
        };
        if let Some(gpu) = usage.gpu_ms {
            t.gpu_ms = Some(t.gpu_ms.unwrap_or(0).saturating_add(gpu));
            // A runner that does not say how its time was taken gave its pass time.
            let pass = usage.gpu_pass_ms.unwrap_or(gpu);
            t.gpu_pass_ms = Some(t.gpu_pass_ms.unwrap_or(0).saturating_add(pass));
        }
        t.read_bytes = t.read_bytes.saturating_add(usage.read_bytes);
        t.written_bytes = t.written_bytes.saturating_add(usage.written_bytes);
        t.peak_memory_bytes = t.peak_memory_bytes.max(usage.peak_memory_bytes);
        if let Some(startup) = usage.startup_ms {
            t.startup_ms = Some(t.startup_ms.unwrap_or(0).saturating_add(startup));
        }
        t.runner_starts += u64::from(usage.runner_started);
        t.files_created = t.files_created.saturating_add(usage.files_created);
        t.syncs = t.syncs.saturating_add(usage.syncs);
        t.sync_ms = t.sync_ms.saturating_add(usage.sync_ms);
        t.io_ms = t.io_ms.saturating_add(usage.io_ms);
        if let Some(variant) = usage.variant {
            *t.variants.entry(variant).or_default() += 1;
        }
    }

    /// Adds the use of an attempt of task class `class` with `items` items.
    pub(crate) fn used_by_class(&mut self, job: JobId, class: String, items: u64, usage: &Usage) {
        self.kinds.entry(job).or_default().entry(class).or_default().add(items, usage);
    }

    /// Adds the memory of an attempt of task class `class` that ended for memory.
    pub(crate) fn memory_end_by_class(&mut self, job: JobId, class: String, usage: &Usage) {
        self.kinds.entry(job).or_default().entry(class).or_default().add_memory_end(usage);
    }

    /// The use of each task class of a job in this process.
    pub(crate) fn classes(&self, job: JobId) -> BTreeMap<String, KindUse> {
        self.kinds.get(&job).cloned().unwrap_or_default()
    }

    /// The timings of a job's stages, by step id.
    pub(crate) fn of(&self, job: JobId) -> BTreeMap<String, StageTiming> {
        self.stages
            .iter()
            .filter(|((j, _), _)| *j == job)
            .map(|((_, stage), o)| (stage.clone(), o.timing.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_jobs::{AttemptEnd, FailurePolicy, StageOutcome, StageSpec, TaskSpec};
    use parallaxcraft_types::ContentHash;

    use super::*;

    fn usage(gpu_ms: Option<u64>, variant: &str) -> Usage {
        let gpu_pass_ms = gpu_ms.map(|_| 1);
        Usage {
            wall_ms: 10,
            cpu_ms: Some(5),
            gpu_ms,
            gpu_pass_ms,
            variant: Some(variant.into()),
            ..Usage::default()
        }
    }

    /// The stage's GPU time sums its GPU attempts only, and a stage whose tasks ran on both
    /// paths names each variant with its attempts (plans/speed.md §S7 "The record").
    #[test]
    fn stage_sums_gpu_time_and_names_its_variants() {
        let mut timings = Timings::default();
        let job = JobId(1);
        timings.start(job, "mixed");
        timings.start(job, "plain");
        timings.used(job, "mixed", usage(Some(7), "gpu:gpu"));
        timings.used(job, "mixed", usage(Some(5), "gpu:gpu"));
        timings.used(job, "mixed", usage(None, "cpu"));
        timings.used(job, "plain", usage(None, "cpu"));
        let of = timings.of(job);
        assert_eq!((of["mixed"].gpu_ms, of["mixed"].gpu_pass_ms), (Some(12), Some(2)));
        assert_eq!(of["mixed"].variant().as_deref(), Some("cpu ×1, gpu:gpu ×2"));
        assert_eq!(of["mixed"].cpu_ms, Some(15));
        assert_eq!((of["plain"].gpu_ms, of["plain"].gpu_pass_ms), (None, None));
        assert_eq!(of["plain"].variant().as_deref(), Some("cpu"));
    }

    /// Two stages at once, as C6 and C8 on the same depth maps (pxc-7ktw): the plan task of
    /// `mesh` runs at once, its next task waits for the slots that `cloud` holds. That wait is
    /// in the stage's wall time and not in its own time; its publish is in both, and attempts
    /// that overlap count once.
    #[test]
    fn own_time_leaves_out_the_wait_for_another_stage() {
        let job = JobId(1);
        let hash = ContentHash::from_bytes([1; 32]);
        let stage = |id: &str| StageSpec { id: id.into(), kind: "test".into(), after: vec![] };
        let task = |id: &&str| -> TaskSpec {
            let text =
                format!("id = \"{id}\"\nkind = \"t\"\nkind_version = 1\nrequired = true\nvariants = 1");
            toml::from_str(&text).unwrap()
        };
        let plan = |stage: &str, tasks: &[&str]| JobRecord::StagePlan {
            job,
            stage: stage.into(),
            generation: 1,
            tasks: tasks.iter().map(task).collect(),
            supersedes: vec![],
            complete: true,
            key: None,
            rebinds: None,
        };
        let grant = |attempt: u64, task: &str| JobRecord::Grant {
            job,
            attempt: AttemptId(attempt),
            task: TaskId::new(task).unwrap(),
            generation: 1,
            variant: 0,
            node: "n".into(),
            cpu: 1,
            device: None,
        };
        let end = |attempt: u64| JobRecord::End {
            job,
            attempt: AttemptId(attempt),
            end: AttemptEnd::Committed {
                output: hash,
                chain: None,
                stats: Default::default(),
                items: vec![],
            },
        };
        let stage_end = |stage: &str| JobRecord::StageEnd {
            job,
            stage: stage.into(),
            outcome: StageOutcome::Ok { published: Some(hash) },
        };
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut state = JobState::created(&JobRecord::Created {
            job,
            request_id: "r".into(),
            request_hash: hash,
            revision: hash,
            stages: vec![stage("cloud"), stage("mesh")],
            policy: FailurePolicy::Stop,
        })
        .unwrap();
        let mut note = |timings: &mut Timings, s: u64, record: JobRecord| {
            state.apply(&record).unwrap();
            timings.note_at(&record, Some(&state), at(s));
        };

        let mut timings = Timings::default();
        timings.start_at(job, "cloud", at(0));
        note(&mut timings, 1, plan("cloud", &["cloud/fuse"]));
        timings.start_at(job, "mesh", at(1));
        note(&mut timings, 2, plan("mesh", &["mesh/plan", "mesh/octree", "mesh/colour"]));
        note(&mut timings, 2, grant(1, "cloud/fuse"));
        note(&mut timings, 2, grant(2, "mesh/plan"));
        note(&mut timings, 3, end(2));
        note(&mut timings, 40, end(1));
        timings.start_at(job, "cloud", at(40));
        note(&mut timings, 42, stage_end("cloud"));
        note(&mut timings, 42, grant(3, "mesh/octree"));
        note(&mut timings, 50, grant(4, "mesh/colour"));
        note(&mut timings, 60, end(3));
        note(&mut timings, 70, end(4));
        timings.start_at(job, "mesh", at(70));
        note(&mut timings, 75, stage_end("mesh"));

        let of = timings.of(job);
        assert_eq!((of["cloud"].wall_ms, of["cloud"].own_ms), (Some(40_000), Some(40_000)));
        assert_eq!((of["mesh"].wall_ms, of["mesh"].own_ms), (Some(73_000), Some(34_000)));
    }
}
