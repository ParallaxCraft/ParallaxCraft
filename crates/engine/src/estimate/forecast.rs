//! The time left of a running job (plans/fv/jobs.md §4.7): all its steps together, from the
//! first minute, as a range that narrows.
//!
//! 1. The sizes of the job ([`super::sizes`]): what its steps have produced so far, and for the
//!    rest a forecast from the sizes before it, with the ratio that earlier jobs here had.
//! 2. The speed of each task class: what earlier runs here measured (else the shipped number),
//!    moved by how this run compares with it so far (a busy or another machine, for the CPU and
//!    the GPU apart), and then by the class's own finished tasks, which soon outweigh both.
//! 3. A simulation of the rest of the job: the tasks in flight, the planned ones and the steps
//!    not planned yet, with the steps that each one waits for, the CPU threads, the places of
//!    the one GPU, and the tasks that run side by side. It runs many times, each time with
//!    other sizes and speeds inside what is known of them: the range holds the middle 8 of 10.
//!
//! It only reads the job: no decision, no record and no cache key reads it. Its clock is the
//! caller's, so a recorded job replays to the same numbers (`tests/it/time_left.rs`).

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_commands::estimate::{RunTime, StepTime, TimeSpan};
use parallaxcraft_coord::speed::{KindUse, kind_class};
use parallaxcraft_jobs::{
    AttemptEnd, AttemptId, CPU_PROFILE, JobId, JobState, StageState, TaskState, least_cpu,
};
use parallaxcraft_types::{ChainStatus, Resources};

use super::history::{ClassRun, LogValue, Measured, SpeedHistory, middle};
use super::sizes::{self, FACT_TABLE, FACTS, Fact, Need, Settings, Sizes};

/// The profile of a task's GPU variant in a class of a step that is not planned yet.
const GPU_PROFILE: &str = "gpu:gpu";
/// The runs of the simulation for a range.
const DRAWS: usize = 64;
/// The shares of the runs below and above the range shown.
const LOW: f64 = 0.1;
const HIGH: f64 = 0.9;
/// How far the speed of a whole run strays from earlier runs here, and from the shipped numbers
/// (another machine), as the spread of its logarithm.
const RUN_SPREAD: f64 = 0.15;
const MACHINE_SPREAD: f64 = 0.8;
/// The spread of one shipped speed against the others of the same machine, and of one task
/// against the others of its class.
const SHIPPED_SPREAD: f64 = 0.45;
const TASK_SPREAD: f64 = 0.3;
/// On a machine with a history, a run that is slower or faster so far is so for its load, which
/// comes and goes: the part of it that is expected to stay for the steps to come, the time after
/// which what a step said of it counts half, and the spread of the load from one step to another
/// that is assumed until the history tells it ([`SpeedHistory::unsteady`]): a machine on which a
/// person also works or builds.
const LOAD_STAYS: f64 = 0.6;
const LOAD_HALF_LIFE_MS: f64 = 180_000.0;
const LOAD_SPREAD: f64 = 0.4;
/// How far one class strays from the run it is in: no single class (one that waited for a disk)
/// moves the speed of the whole run far.
const CLASS_SPREAD: f64 = 0.3;
/// The spread that stays in a class's speed however many of its tasks have ended: the machine
/// changes during a run.
const DRIFT: f64 = 0.06;
/// What each finished task takes from the weight of the ones before it in its class.
const RECENT: f64 = 0.97;
/// Time of a class too short to say much of the machine: a task of half a second that waits for
/// a thread or the disk takes several times as long, and says nothing of one that takes minutes.
const SHORT_MS: f64 = 3_000.0;
/// The coordinator's part of a stage that has tasks (its plan, checks and publish), in ms,
/// until it is measured.
const HOST_MS: f64 = 400.0;
/// A change of the expected total that is worth a reason, and how long the reason stays.
const CHANGED: f64 = 0.15;
const CHANGED_LEAST_MS: f64 = 5_000.0;
const REASON_MS: u64 = 120_000;
/// How far a size ratio that earlier runs here measured may stand from the shipped one, in its
/// spreads (a factor of e^3 for the points of a sample). The sets measured so far stand at most
/// 3.2 spreads away (the raw faces of a sample on gopro-415).
const RATIO_BOUND: f64 = 6.0;
/// The share of the time left that makes a step the one named as the longest.
const LONGEST: f64 = 0.4;

/// The sizes that a job counted to their end.
pub type Known = [Option<f64>; FACTS];

/// What a meter starts with.
#[derive(Clone, Debug)]
pub struct Setup {
    pub history: SpeedHistory,
    /// The device line of the run's GPU; `None`: the run uses none.
    pub device: Option<String>,
    /// The full budget of the node, and the tasks it runs at once.
    pub full: Resources,
    pub slots: usize,
    pub settings: Settings,
    /// The sizes that the earlier jobs of the project produced, the oldest first: those of a
    /// step that this job reuses, reads or finds in the cache.
    pub earlier: Vec<(JobId, Known)>,
    /// The sizes known before the job counts them, where no earlier job has them: the photos of
    /// an ingest that runs, and their pixels, from the files ([`super::sizes_before`]).
    pub before: Known,
    /// The Unix time (s) that the ages of the history count from.
    pub now: u64,
}

/// The finished tasks of one class in one stage.
#[derive(Clone, Debug, Default)]
struct Log {
    class: String,
    version: u32,
    /// All of them: their weight ([`sizes::weight`]) and time.
    weight: f64,
    ms: f64,
    /// The same, the older ones counted for less, and how many tasks that is.
    recent_weight: f64,
    recent_ms: f64,
    recent: f64,
    /// Side by side while others waited: tasks in flight times ms, and those ms.
    lane_ms: f64,
    waited_ms: f64,
    /// When the last one ended, in ms of the run.
    ended_at: u64,
}

/// The time marks of a stage, in ms of the run.
#[derive(Clone, Copy, Debug, Default)]
struct Marks {
    ready: Option<u64>,
    granted: Option<u64>,
    /// The time in which this step ran and no task of the job was in flight: the plans, checks
    /// and publishes of the coordinator.
    host_ms: u64,
    /// The tasks that were planned when the counts were taken.
    planned: usize,
}

/// What an earlier estimate stood on, to say what changed.
#[derive(Clone, Debug)]
struct Anchor {
    total_ms: f64,
    basis: Basis,
}

/// The middle values that an estimate stands on.
#[derive(Clone, Debug, Default)]
struct Basis {
    /// The logarithm of each size over what it is in proportion to.
    ratios: [f64; FACTS],
    /// How this run compares with the speeds before it: CPU, GPU.
    run: [f64; 2],
    /// How each class's own tasks compare with that.
    own: BTreeMap<String, f64>,
}

/// The meter of one run.
#[derive(Debug)]
pub struct RunMeter {
    setup: Setup,
    /// The shares at which each value of a run of the simulation is taken: a row per value.
    draws: Vec<[f64; DRAWS]>,
    /// The next attempt to see, and those in flight with their start.
    next: AttemptId,
    open: BTreeMap<AttemptId, u64>,
    /// By stage and kind.
    logs: BTreeMap<(usize, String), Log>,
    /// The tasks of each stage and kind that have not ended.
    to_run: BTreeMap<(usize, String), usize>,
    /// The time of the ended segments of each chain, by stage and chain.
    chains: BTreeMap<(usize, String), f64>,
    marks: Vec<Marks>,
    /// The step that ran at the last look.
    running: Option<usize>,
    /// The sums of the sizes' statistics.
    stats: BTreeMap<String, u64>,
    seen_at: u64,
    shown: Option<u32>,
    anchor: Option<Anchor>,
    reason: Option<(u64, String)>,
}

/// The tasks of one kind that are still to run.
#[derive(Clone, Debug)]
struct Rest {
    stage: usize,
    kind: &'static str,
    /// The class of its tasks, and the version of the kind.
    class: String,
    version: u32,
    gpu: bool,
    /// Of a planned kind: the weight of all its tasks, the tasks that wait with their weight,
    /// and the ones in flight (time so far, weight). `None`: not planned yet.
    planned: Option<Planned>,
    need: (u32, u32),
    /// The most tasks side by side.
    lanes: f64,
    overlaps: bool,
}

#[derive(Clone, Debug, Default)]
struct Planned {
    weight: f64,
    waiting: f64,
    waiting_weight: f64,
    open: Vec<(f64, f64)>,
}

/// A part of the simulation: `lane_ms` of task time, at most `lanes` tasks side by side.
#[derive(Clone, Debug)]
struct Part {
    stage: usize,
    lane_ms: f64,
    lanes: f64,
    cpu: f64,
    gpu: f64,
    /// It runs beside the part before it, and never ends before that one.
    overlaps: bool,
}

/// What is known of the speed of a class: the earlier or shipped speed, and its own tasks.
#[derive(Clone, Debug)]
struct Belief {
    before: Option<LogValue>,
    measured: bool,
    own: Option<LogValue>,
    /// The time of its own tasks that the comparison with other runs stands on, and how long ago
    /// the last one ended (ms).
    own_ms: f64,
    ago_ms: f64,
    gpu: bool,
}

/// The logistic distribution with a standard deviation of 1: like the normal one in the middle,
/// with more far values, as times have.
const LOGISTIC: f64 = 0.551_328_895_421_792;

fn quantile(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    LOGISTIC * (p / (1.0 - p)).ln()
}

fn below(z: f64) -> f64 {
    1.0 / (1.0 + (-z / LOGISTIC).exp())
}

/// The rows of shares for the simulation: each row holds the middle of every one of [`DRAWS`]
/// equal parts once, in an order of its own. Fixed, so two estimates of one state are equal and
/// the range moves only with the job.
fn shares(rows: usize) -> Vec<[f64; DRAWS]> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        // SplitMix64.
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    (0..rows)
        .map(|_| {
            let mut row: [f64; DRAWS] = std::array::from_fn(|i| (i as f64 + 0.5) / DRAWS as f64);
            for i in (1..DRAWS).rev() {
                row.swap(i, (random() % (i as u64 + 1)) as usize);
            }
            row
        })
        .collect()
}

/// The rows of the shares: the sizes, the run's CPU and GPU, then a row per kind, by its place.
const RUN_ROW: usize = FACTS;
const KIND_ROW: usize = RUN_ROW + 2;
const KIND_ROWS: usize = 96;

/// The version of a task kind in this build.
fn version_of(stage: &str, kind: &str) -> u32 {
    parallaxcraft_pipeline::stages::stage(stage)
        .and_then(|s| s.kinds().iter().map(|k| k.info()).find(|i| i.id == kind).map(|i| i.version))
        .unwrap_or(0)
}

fn host_class(stage: &str) -> String {
    format!("{stage}.host|{CPU_PROFILE}|cpu")
}

impl RunMeter {
    pub fn new(setup: Setup) -> Self {
        Self {
            setup,
            draws: shares(KIND_ROW + KIND_ROWS),
            next: AttemptId(0),
            open: BTreeMap::new(),
            logs: BTreeMap::new(),
            to_run: BTreeMap::new(),
            chains: BTreeMap::new(),
            marks: Vec::new(),
            running: None,
            stats: BTreeMap::new(),
            seen_at: 0,
            shown: None,
            anchor: None,
            reason: None,
        }
    }

    /// Takes in what changed in the job up to `now` (ms of the run): the attempts that started
    /// and ended, and the stages. Its cost goes with the changes, not with the job.
    pub fn observe(&mut self, now: u64, state: &JobState) {
        let past = now.saturating_sub(self.seen_at);
        self.seen_at = now;
        self.marks.resize(state.stages.len(), Marks::default());
        // The step that ran up to now, with no task in flight: the coordinator's time.
        if self.open.is_empty()
            && let Some(m) = self.running.and_then(|i| self.marks.get_mut(i))
        {
            m.host_ms += past;
        }
        self.running = running_stage(state);
        let past = past as f64;
        for (i, s) in state.stages.iter().enumerate() {
            let m = &mut self.marks[i];
            if m.ready.is_none() && state.stage_may_run(s) {
                m.ready = Some(now);
            }
            if m.planned != s.tasks.len() {
                m.planned = s.tasks.len();
                self.to_run.retain(|(stage, _), _| *stage != i);
                for t in state.active_tasks(s).filter(|t| !t.closed()) {
                    *self.to_run.entry((i, t.spec.kind.clone())).or_default() += 1;
                }
            }
        }
        let stage_of = |id: &str| state.stages.iter().position(|s| s.spec.id == id);
        // The tasks that were in flight side by side since the last look.
        let mut side_by_side: BTreeMap<(usize, &str), f64> = BTreeMap::new();
        for id in self.open.keys() {
            if let Some(t) = state.attempts.get(id).and_then(|a| state.tasks.get(&a.task))
                && let Some(i) = stage_of(&t.stage)
            {
                *side_by_side.entry((i, t.spec.kind.as_str())).or_default() += 1.0;
            }
        }
        for ((i, kind), n) in side_by_side {
            let key = (i, kind.to_string());
            let more = self.to_run.get(&key).is_some_and(|left| *left as f64 > n);
            if more && let Some(log) = self.logs.get_mut(&key) {
                log.lane_ms += n * past;
                log.waited_ms += past;
            }
        }
        for (id, attempt) in state.attempts.range(self.next..) {
            self.next = AttemptId(id.0 + 1);
            // An attempt that ended before this process saw it (a resumed job) has its result
            // and no time.
            if attempt.open() && !attempt.lost {
                self.open.insert(*id, now);
                if let Some(i) = state.tasks.get(&attempt.task).and_then(|t| stage_of(&t.stage)) {
                    self.marks[i].granted.get_or_insert(now);
                }
            } else {
                self.count(attempt.end.as_ref());
            }
        }
        let closed: Vec<(AttemptId, u64)> = self
            .open
            .iter()
            .filter(|(id, _)| state.attempts.get(id).is_none_or(|a| !a.open() || a.lost))
            .map(|(id, at)| (*id, *at))
            .collect();
        for (id, started) in closed {
            self.open.remove(&id);
            let Some(attempt) = state.attempts.get(&id) else { continue };
            let Some(task) = state.tasks.get(&attempt.task) else { continue };
            let Some(i) = stage_of(&task.stage) else { continue };
            if !matches!(attempt.end, Some(AttemptEnd::Committed { .. })) {
                continue;
            }
            self.count(attempt.end.as_ref());
            if let Some(left) = self.to_run.get_mut(&(i, task.spec.kind.clone())) {
                *left = left.saturating_sub(1);
            }
            let ms = now.saturating_sub(started) as f64;
            if let Some(s) = &task.spec.segment {
                *self.chains.entry((i, s.chain.clone())).or_default() += ms;
            }
            let class =
                kind_class(&task.spec.kind, task.spec.profile_of(attempt.variant), attempt.device.as_deref());
            let log = self.logs.entry((i, task.spec.kind.clone())).or_default();
            if log.class != class {
                // The other variant from here on: its speed is another one.
                *log = Log { class, version: task.spec.kind_version, ..Log::default() };
            }
            let weight = sizes::weight(&task.spec);
            log.weight += weight;
            log.ms += ms;
            log.recent_weight = log.recent_weight * RECENT + weight;
            log.recent_ms = log.recent_ms * RECENT + ms;
            log.recent = log.recent * RECENT + 1.0;
            log.ended_at = now;
        }
    }

    /// Adds the sizes that a committed attempt counted.
    fn count(&mut self, end: Option<&AttemptEnd>) {
        let Some(AttemptEnd::Committed { stats, .. }) = end else { return };
        for (_, name) in sizes::STATS {
            if let Some(n) = stats.get(*name) {
                *self.stats.entry((*name).to_string()).or_default() += n;
            }
        }
    }

    /// The sizes that the job itself has so far: the value for the whole job, and the share of
    /// it that is counted.
    fn counted(&self, state: &JobState) -> [Option<(f64, f64)>; FACTS] {
        let mut out = [None; FACTS];
        // The share of a kind's tasks that have their end, by weight; and their number and weight.
        let tasks = |kinds: &[&str]| {
            let (mut n, mut all, mut closed, mut items) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for t in state.stages.iter().flat_map(|s| state.active_tasks(s)) {
                if kinds.contains(&t.spec.kind.as_str()) {
                    let w = sizes::weight(&t.spec);
                    n += 1.0;
                    all += w;
                    items += t.spec.items.len() as f64;
                    closed += if t.closed() { w } else { 0.0 };
                }
            }
            (n, all, closed, items)
        };
        for (fact, name) in sizes::STATS {
            if let Some(v) = self.stats.get(*name).filter(|v| **v > 0) {
                out[*fact as usize] = Some((*v as f64, 1.0));
            }
        }
        let mut scale = |fact: Fact, kinds: &[&str]| {
            let (_, all, closed, _) = tasks(kinds);
            if let Some((v, _)) = out[fact as usize] {
                out[fact as usize] = (closed > 0.0).then_some((v * all / closed, closed / all));
            }
        };
        scale(Fact::Features, &["c02.features"]);
        scale(Fact::Samples, &["c05.filter"]);
        if out[Fact::Photos as usize].is_none() {
            let (_, _, _, items) = tasks(&["c01.read"]);
            out[Fact::Photos as usize] = (items > 0.0).then_some((items, 1.0));
        }
        let (_, _, _, verified) = tasks(&["c02.verify"]);
        let (_, _, _, matched) = tasks(&["c02.match.group"]);
        let pairs = verified.max(matched);
        out[Fact::Pairs as usize] = (pairs > 0.0).then_some((pairs, 1.0));
        // A pass A task is a group of views, each an item (jobs §4.4).
        let (_, pixels, _, views) = tasks(&["c05.propagate", "c05.pass_a"]);
        if views > 0.0 {
            out[Fact::Views as usize] = Some((views, 1.0));
            out[Fact::MapPixels as usize] = Some((pixels, 1.0));
        }
        // The fuse tiles name the samples they fuse. Only a count that every tile names: their
        // weight falls back to the number of their items, and 16 tiles once stood for the depth
        // samples of a whole set, the history learned "e^16 points a sample", and the next run
        // forecast 1e16 points (9,000 h left for 50 min).
        if let Some(samples) = named_sum(state, "c06.fuse", "samples").filter(|s| *s > 0.0) {
            out[Fact::Samples as usize] = Some((samples, 1.0));
        }
        out
    }

    /// The size that an earlier job of the project counted, for a step that this job does not
    /// compute: the job that a reused step names, else the newest one.
    fn earlier(&self, fact: Fact, state: &JobState) -> Option<f64> {
        let stage = state.stages.iter().find(|s| s.spec.kind == sizes::producer(fact));
        let of = |known: &Known| known[fact as usize].filter(|v| *v > 0.0);
        match stage {
            Some(s) if s.reuse.is_some() => {
                let from = s.reuse.as_ref()?.job;
                self.setup.earlier.iter().find(|(j, _)| *j == from).and_then(|(_, k)| of(k))
            }
            Some(s) if s.end.is_none() => None,
            _ => self.setup.earlier.iter().rev().find_map(|(_, k)| of(k)),
        }
    }

    /// The sizes as ratios to what they are in proportion to: the logarithm and its spread (0:
    /// known). `None` while the photos are not known.
    fn ratios(&self, state: &JobState) -> Option<[LogValue; FACTS]> {
        let counted = self.counted(state);
        let mut sizes = Sizes::default();
        let mut out = [LogValue { ln: 0.0, sd: 0.0 }; FACTS];
        for (i, info) in FACT_TABLE.iter().enumerate() {
            let base = (info.base)(&sizes, &self.setup.settings).max(f64::MIN_POSITIVE);
            let forecast = self.forecast_ratio(info);
            let before = self.setup.before[info.fact as usize].filter(|v| *v > 0.0);
            out[i] = match (counted[i], self.earlier(info.fact, state).or(before)) {
                (Some((v, part)), _) => {
                    LogValue { ln: (v / base).ln(), sd: forecast.sd * 0.5 * (1.0 - part) }
                }
                (None, Some(v)) => LogValue { ln: (v / base).ln(), sd: 0.0 },
                // The count of the photos starts every forecast.
                (None, _) if info.fact == Fact::Photos => return None,
                (None, _) => forecast,
            };
            sizes.0[i] = base * out[i].ln.exp();
        }
        Some(out)
    }

    /// The ratio of a size to what it is in proportion to, before the job counts it: what earlier
    /// runs here measured, held within [`RATIO_BOUND`] spreads of the shipped ratio (a size
    /// counted wrong in one run must not make the next one's forecast absurd), else the shipped
    /// ratio.
    fn forecast_ratio(&self, info: &sizes::FactInfo) -> LogValue {
        let shipped = info.ratio.ln();
        let bound = RATIO_BOUND * info.spread;
        self.setup.history.ratio(info.name, self.setup.now).map_or(
            LogValue { ln: shipped, sd: info.spread },
            |r| LogValue {
                ln: r.ln.clamp(shipped - bound, shipped + bound),
                sd: r.sd.max(info.spread * 0.5),
            },
        )
    }

    /// The sizes from their ratios, each moved by `z` of its spread.
    fn sizes(&self, ratios: &[LogValue; FACTS], z: impl Fn(usize) -> f64) -> Sizes {
        let mut sizes = Sizes::default();
        for (i, info) in FACT_TABLE.iter().enumerate() {
            let move_ = if ratios[i].sd > 0.0 { ratios[i].sd * z(i) } else { 0.0 };
            sizes.0[i] = (info.base)(&sizes, &self.setup.settings) * (ratios[i].ln + move_).exp();
        }
        sizes
    }

    /// The tasks side by side that a need allows on this node.
    fn fits(&self, cpu: u32, gpu: u32, memory: u64, gpu_memory: u64) -> f64 {
        let full = &self.setup.full;
        let mut n =
            (full.cpu.max(1) / cpu.max(1)).max(1).min(u32::try_from(self.setup.slots.max(1)).unwrap_or(1));
        // Per GPU: its places and its memory, times the GPUs (plans/fv/jobs.md §4.7 "GPU slots").
        if let Some(side_by_side) = full.gpu_tasks_side_by_side(gpu, gpu_memory) {
            n = n.min(side_by_side);
        }
        let mut n = f64::from(n);
        if full.memory > 0 && memory > 0 {
            n = n.min((full.memory / memory).max(1) as f64);
        }
        n
    }

    /// What is left to run of each stage that has not ended, in order.
    fn rest(&self, now: u64, state: &JobState) -> Vec<Rest> {
        let mut out = Vec::new();
        for (i, stage) in state.stages.iter().enumerate() {
            if stage.end.is_some() || stage.reuse.is_some() {
                continue;
            }
            let mut planned = self.planned(now, i, stage, state);
            let row = sizes::stage(&stage.spec.kind);
            let kinds = row.map_or(&[][..], |r| r.kinds);
            // A kind before the last planned one is planned or does not come.
            let last = kinds.iter().rposition(|k| planned.iter().any(|(kind, _)| *kind == k.kind));
            let gpu_kinds = crate::gpu::stage_gpu_kinds(&stage.spec.kind);
            for (k, info) in kinds.iter().enumerate() {
                if let Some(at) = planned.iter().position(|(kind, _)| *kind == info.kind) {
                    let (_, mut rest) = planned.remove(at);
                    rest.overlaps = info.overlaps;
                    out.push(rest);
                    continue;
                }
                let comes =
                    !stage.complete && last.is_none_or(|l| k > l) && (info.usual)(&self.setup.settings);
                if !comes {
                    continue;
                }
                let device = self.setup.device.as_deref().filter(|_| gpu_kinds.contains(&info.kind));
                let profile = if device.is_some() { GPU_PROFILE } else { CPU_PROFILE };
                let class = kind_class(info.kind, profile, device);
                let (cpu, gpu) = match info.need {
                    Need::All => (self.setup.full.cpu.max(1), u32::from(device.is_some())),
                    Need::Cores(c, g) => {
                        (c.min(self.setup.full.cpu.max(1)), if device.is_some() { g } else { 0 })
                    }
                };
                let fits = self.fits(cpu, gpu, 0, 0);
                out.push(Rest {
                    stage: i,
                    kind: info.kind,
                    version: version_of(&stage.spec.kind, info.kind),
                    gpu: device.is_some(),
                    planned: None,
                    need: (cpu, gpu),
                    lanes: self.setup.history.lanes(&class).map_or(fits, |l| l.min(fits)),
                    class,
                    overlaps: info.overlaps,
                });
            }
            // Planned kinds that the table does not name run after the others.
            out.extend(planned.into_iter().map(|(_, rest)| rest));
        }
        out
    }

    /// The planned kinds of a stage with what is left of them.
    fn planned<'s>(
        &self,
        now: u64,
        i: usize,
        stage: &'s StageState,
        state: &'s JobState,
    ) -> Vec<(&'s str, Rest)> {
        let mut out: Vec<(&str, Rest)> = Vec::new();
        let mut chains: BTreeSet<&str> = BTreeSet::new();
        for t in state.active_tasks(stage) {
            let kind = t.spec.kind.as_str();
            let at = match out.iter().position(|(k, _)| *k == kind) {
                Some(at) => at,
                None => {
                    out.push((kind, self.rest_of(i, t, state)));
                    out.len() - 1
                }
            };
            let Some(p) = out[at].1.planned.as_mut() else { continue };
            let open = t.attempts.iter().rev().find_map(|a| self.open.get(a));
            if let Some(s) = &t.spec.segment {
                // A chain is one task, in flight from its first segment to its last.
                if !chains.insert(&s.chain) {
                    continue;
                }
                p.weight += 1.0;
                let of_chain = |t: &&TaskState| t.spec.segment.as_ref().is_some_and(|x| x.chain == s.chain);
                let Some(last) = state.active_tasks(stage).filter(of_chain).last() else { continue };
                let ended = last.closed() && last.status.is_none_or(|s| s != ChainStatus::Continue);
                if !ended {
                    let before = self.chains.get(&(i, s.chain.clone())).copied().unwrap_or(0.0);
                    let running = last.attempts.iter().rev().find_map(|a| self.open.get(a));
                    let so_far = before + running.map_or(0.0, |at| now.saturating_sub(*at) as f64);
                    p.open.push((so_far, 1.0));
                }
                continue;
            }
            let weight = sizes::weight(&t.spec);
            p.weight += weight;
            match open {
                _ if t.closed() => {}
                Some(at) => p.open.push((now.saturating_sub(*at) as f64, weight)),
                None => {
                    p.waiting += 1.0;
                    p.waiting_weight += weight;
                }
            }
        }
        out
    }

    /// The class, need and lanes of a planned kind, from one of its tasks.
    fn rest_of(&self, i: usize, t: &TaskState, state: &JobState) -> Rest {
        let (class, profile) = super::class_of(t, state, self.setup.device.as_deref());
        let need = t.spec.resources_on(state.current_variant(t).unwrap_or(0), &self.setup.full);
        let fits = self.fits(need.cpu, need.gpu, need.memory, need.gpu_memory);
        let seen = self
            .logs
            .get(&(i, t.spec.kind.clone()))
            .filter(|l| l.waited_ms > 2_000.0)
            .map(|l| (l.lane_ms / l.waited_ms).max(1.0));
        Rest {
            stage: i,
            kind: sizes::kind(&t.spec.kind).map_or("", |k| k.kind),
            gpu: profile != CPU_PROFILE,
            version: t.spec.kind_version,
            planned: Some(Planned::default()),
            need: (need.cpu.max(1), need.gpu),
            lanes: seen.or_else(|| self.setup.history.lanes(&class)).map_or(fits, |l| l.min(fits)),
            class,
            overlaps: false,
        }
    }

    /// The work of a kind of a planned or coming stage: the table's, or its items.
    fn work(&self, kind: &str, weight: f64, sizes: &Sizes) -> f64 {
        sizes::kind(kind).map_or(weight, |k| (k.work)(sizes, &self.setup.settings))
    }

    /// What is known of the speed of each class that has finished tasks or is still to run.
    fn beliefs(&self, rest: &[Rest], sizes: &Sizes, state: &JobState) -> BTreeMap<String, Belief> {
        let mut out: BTreeMap<String, Belief> = BTreeMap::new();
        let belief = |class: &str, kind: &str, version: u32, gpu: bool, work: f64| {
            let history = self.setup.history.rate(class, version, work, self.setup.now);
            let shipped = || {
                let k = sizes::kind(kind)?;
                let ms = if gpu { k.gpu_ms } else { k.cpu_ms }?;
                Some(LogValue { ln: ms.ln(), sd: SHIPPED_SPREAD })
            };
            Belief {
                measured: history.is_some(),
                before: history.or_else(shipped),
                own: None,
                own_ms: 0.0,
                ago_ms: 0.0,
                gpu,
            }
        };
        for r in rest {
            let weight = r.planned.as_ref().map_or(1.0, |p| p.weight);
            out.entry(r.class.clone()).or_insert_with(|| {
                belief(&r.class, r.kind, r.version, r.gpu, self.work(r.kind, weight, sizes))
            });
        }
        // The weight of all tasks of a kind in a stage, its chains counted as one task each.
        for ((i, kind), log) in &self.logs {
            let Some(stage) = state.stages.get(*i) else { continue };
            let mut chains: BTreeSet<&str> = BTreeSet::new();
            let mut all = 0.0;
            let mut chained = false;
            for t in state.active_tasks(stage).filter(|t| t.spec.kind == *kind) {
                match &t.spec.segment {
                    Some(s) => {
                        chained = true;
                        all += f64::from(u8::from(chains.insert(&s.chain)));
                    }
                    None => all += sizes::weight(&t.spec),
                }
            }
            let work = self.work(kind, all, sizes);
            let b = out
                .entry(log.class.clone())
                .or_insert_with(|| belief(&log.class, kind, log.version, !log.class.ends_with("|cpu"), work));
            // A chain that runs tells its time only at its end.
            if all <= 0.0
                || work <= 0.0
                || (chained && stage.end.is_none() && !chain_over(stage, state, kind))
            {
                continue;
            }
            let (ms, weight, n) =
                if chained { (log.ms, all, all) } else { (log.recent_ms, log.recent_weight, log.recent) };
            let rate = (ms.max(1.0) / (work * weight / all)).ln();
            let sd = (TASK_SPREAD * TASK_SPREAD / n.max(1.0) + DRIFT * DRIFT).sqrt();
            b.own = Some(LogValue { ln: rate, sd });
            b.own_ms = log.ms;
            b.ago_ms = self.seen_at.saturating_sub(log.ended_at) as f64;
        }
        out
    }

    /// How this run compares with the speeds before it, for the CPU and the GPU classes: the
    /// logarithm of the factor, and its spread.
    fn run_speed(&self, beliefs: &BTreeMap<String, Belief>, overdue: &[(bool, f64)]) -> [LogValue; 2] {
        [false, true].map(|gpu| {
            let of = || beliefs.values().filter(move |b| b.gpu == gpu);
            // A step that never ran here does not make the machine an unknown one.
            let known = of().filter(|b| b.before.is_some()).count();
            let measured = 2 * of().filter(|b| b.measured).count() > known;
            let prior = if measured { RUN_SPREAD } else { MACHINE_SPREAD };
            let mut apart: Vec<(f64, f64)> = Vec::new();
            for (class, b) in beliefs.iter().filter(|(_, b)| b.gpu == gpu) {
                // The photos are read from a disk (perhaps a slow or a busy one): that says
                // nothing of the processor.
                if class.starts_with("c01.") {
                    continue;
                }
                let (Some(before), Some(own)) = (b.before, b.own) else { continue };
                let short = SHORT_MS / b.own_ms.max(1.0);
                let w = 1.0 / (before.sd.powi(2) + own.sd.powi(2) + CLASS_SPREAD.powi(2) + short * short);
                // What an earlier step says of the load is old; of another machine it stays true.
                let w = if measured { w * 0.5f64.powf(b.ago_ms / LOAD_HALF_LIFE_MS) } else { w };
                apart.push((own.ln - before.ln, w));
            }
            // A task that runs longer than it should says so before it ends.
            for (_, over) in overdue.iter().filter(|(g, _)| *g == gpu) {
                apart.push((*over, 1.0 / CLASS_SPREAD.powi(2)));
            }
            // The middle one of them, so that one class that waited for the disk does not move
            // the run; held towards no difference by how little they say together.
            let said: f64 = apart.iter().map(|(_, w)| w).sum();
            let weight = said + 1.0 / (prior * prior);
            let ln = middle(apart).map_or(0.0, |m| m.ln) * said / weight;
            let load = self.setup.history.unsteady(gpu, LOAD_SPREAD, self.setup.now);
            let stays = if measured { LOAD_STAYS } else { 1.0 };
            LogValue { ln: ln * stays, sd: (1.0 / weight).sqrt().hypot(load) }
        })
    }

    /// The parts of one run of the simulation. `z` gives the draw of a row (0: the middle), and
    /// `basis` the middle values.
    fn parts(&self, model: &Model<'_>, basis: &Basis, z: &dyn Fn(usize) -> f64) -> Vec<Part> {
        let mut ratios = model.ratios;
        for (r, ln) in ratios.iter_mut().zip(&basis.ratios) {
            r.ln = *ln;
        }
        let sizes = self.sizes(&ratios, z);
        let run = [0, 1].map(|g| basis.run[g] + model.run[g].sd * z(RUN_ROW + g));
        let mut out: Vec<Part> = Vec::with_capacity(model.rest.len() + model.state.stages.len());
        let mut stage = None;
        for (n, r) in model.rest.iter().enumerate() {
            if stage.is_some_and(|s| s != r.stage) {
                out.extend(stage.map(|s| self.host_part(model, s, z)));
            }
            stage = Some(r.stage);
            let Some(b) = model.beliefs.get(&r.class) else { continue };
            let Some((ln, sd)) = speed(b, run[usize::from(r.gpu)], basis.own.get(&r.class).copied()) else {
                continue;
            };
            let row = KIND_ROW + model.rows[n] % KIND_ROWS;
            // A grant starts with the least of its declaration and takes what other stages leave
            // (pxc-0qk1): a step that declares the whole node does not keep the next one from
            // starting beside it. Its measured time is that of the threads it got.
            let least = least_cpu(&Resources::cpu(r.need.0, 0, 0), self.setup.full.cpu.max(1));
            let part = |lane_ms: f64, lanes: f64| Part {
                stage: r.stage,
                lane_ms,
                lanes: lanes.max(1.0),
                cpu: f64::from(least),
                gpu: f64::from(r.need.1),
                overlaps: r.overlaps,
            };
            let speed_at = |z: f64| (ln + sd * z).exp();
            match &r.planned {
                None => {
                    let Some(k) = sizes::kind(r.kind) else { continue };
                    let ms = (k.work)(&sizes, &self.setup.settings) * speed_at(z(row));
                    let tasks = (k.tasks)(&sizes).max(1.0);
                    if ms > 0.0 {
                        out.push(part(lane_time(ms, tasks, r.lanes), r.lanes.min(tasks)));
                    }
                }
                Some(p) => {
                    if p.waiting == 0.0 && p.open.is_empty() {
                        continue;
                    }
                    let unit = self.work(r.kind, p.weight, &sizes) / p.weight.max(f64::MIN_POSITIVE);
                    let middle = speed_at(0.0) * unit;
                    let drawn = z(row);
                    // The tasks in flight: each runs on from where it is.
                    let left: Vec<f64> =
                        p.open.iter().map(|(so_far, w)| still(*so_far, middle * w, sd, drawn)).collect();
                    let waiting = p.waiting_weight * unit * speed_at(drawn);
                    let in_flight: f64 = left.iter().sum();
                    let longest = left.iter().copied().fold(0.0, f64::max);
                    let tasks = p.waiting + left.len() as f64;
                    let lanes = r.lanes.max(left.len() as f64).min(tasks);
                    let lane_ms = if p.waiting == 0.0 {
                        longest * lanes
                    } else {
                        in_flight + lane_time(waiting, p.waiting, lanes)
                    };
                    out.push(part(lane_ms, lanes));
                }
            }
        }
        out.extend(stage.map(|s| self.host_part(model, s, z)));
        out
    }

    /// The coordinator's part of a stage: its plan, checks and publish.
    fn host_part(&self, model: &Model<'_>, stage: usize, z: &dyn Fn(usize) -> f64) -> Part {
        let class = host_class(&model.state.stages[stage].spec.kind);
        let known = self.setup.history.rate(&class, 0, 1.0, self.setup.now);
        let v = known.unwrap_or(LogValue { ln: HOST_MS.ln(), sd: 0.8 });
        let ms = (v.ln + v.sd * z(KIND_ROW + (KIND_ROWS - 1 - stage % 16))).exp();
        Part { stage, lane_ms: ms, lanes: 1.0, cpu: 0.0, gpu: 0.0, overlaps: false }
    }

    /// The estimate at `now` (ms of the run).
    pub fn read(&mut self, now: u64, state: &JobState) -> RunTime {
        let mut time = RunTime { used_ms: now, ..RunTime::default() };
        if state.ended || state.stages.iter().all(|s| s.end.is_some()) {
            time.left = Some(TimeSpan { low_ms: 0, likely_ms: 0, high_ms: 0 });
            time.done_permille = Some(1000);
            return time;
        }
        time.step = self.running_step(now, state);
        let Some(ratios) = self.ratios(state) else {
            time.done_permille = self.shown;
            return time;
        };
        let rest = self.rest(now, state);
        let sizes = self.sizes(&ratios, |_| 0.0);
        let beliefs = self.beliefs(&rest, &sizes, state);
        let run = self.run_speed(&beliefs, &[]);
        let overdue = self.overdue(&rest, &beliefs, &run, &sizes);
        let run = self.run_speed(&beliefs, &overdue);
        let rows = rest
            .iter()
            .map(|r| sizes::STAGES.iter().flat_map(|s| s.kinds).position(|k| k.kind == r.kind).unwrap_or(0))
            .collect();
        for r in &rest {
            let known = beliefs.get(&r.class).is_some_and(|b| b.before.is_some() || b.own.is_some());
            let title = title(&state.stages[r.stage]);
            if !known && !time.not_known.contains(&title) {
                time.not_known.push(title);
            }
        }
        // A stage that this table does not know and that has no plan yet.
        for (i, s) in state.stages.iter().enumerate() {
            if s.end.is_none() && s.reuse.is_none() && !s.complete && sizes::stage(&s.spec.kind).is_none() {
                let title = title(s);
                if !rest.iter().any(|r| r.stage == i) && !time.not_known.contains(&title) {
                    time.not_known.push(title);
                }
            }
        }
        let basis = Basis {
            ratios: ratios.map(|r| r.ln),
            run: run.map(|r| r.ln),
            own: beliefs.iter().filter_map(|(c, b)| Some((c.clone(), own_shift(b, &run)?))).collect(),
        };
        let model = Model { state, rest, ratios, beliefs, run, rows };
        let after: Vec<Vec<usize>> = state
            .stages
            .iter()
            .map(|s| {
                let of = |id: &String| state.stages.iter().position(|o| o.spec.id == *id);
                s.spec.after.iter().filter_map(of).collect()
            })
            .collect();
        let capacity = (f64::from(self.setup.full.cpu.max(1)), {
            let places = self.setup.full.gpu;
            f64::from(if places > 0 { places } else { Resources::GPU_PLACES })
        });
        let simulate = |parts: &[Part]| simulate(parts, &after, capacity);
        let runs: Vec<Vec<f64>> = (0..DRAWS)
            .map(|d| simulate(&self.parts(&model, &basis, &|row| quantile(self.draws[row][d]))))
            .collect();
        let end = |run: &Vec<f64>| run.iter().copied().fold(0.0, f64::max);
        let left = span(runs.iter().map(end).collect());
        time.left = Some(left);
        if let Some((step, i)) = time.step.as_mut().zip(running_stage(state)) {
            let known = !time.not_known.contains(&step.title);
            step.left = known.then(|| span(runs.iter().map(|r| r[i]).collect()));
        }
        let middle_parts = self.parts(&model, &basis, &|_| 0.0);
        let middle = simulate(&middle_parts);
        // Its own work: a step that waits for threads beside another one is not the long one.
        let mut work = vec![0.0f64; after.len()];
        for p in &middle_parts {
            work[p.stage] += p.lane_ms / p.lanes;
        }
        let longest = work.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        if let Some((i, ms)) = longest
            && time.not_known.is_empty()
            && *ms > LONGEST * end(&middle)
            && running_stage(state) != Some(i)
        {
            time.longest = Some(title(&state.stages[i]));
        }
        // The share of the whole run: it never goes down, and all of it is only a job that ended.
        let share = now as f64 / (now + left.likely_ms).max(1) as f64;
        let share = ((share * 1000.0) as u32).min(999);
        self.shown = Some(self.shown.map_or(share, |s| s.max(share)));
        time.done_permille = self.shown.filter(|_| time.not_known.is_empty());
        // Why the expected total is another one than before.
        let total = now as f64 + end(&middle);
        match &self.anchor {
            Some(a)
                if (total / a.total_ms).ln().abs() > CHANGED
                    && (total - a.total_ms).abs() > CHANGED_LEAST_MS =>
            {
                let without = |old: &Basis| now as f64 + end(&simulate(&self.parts(&model, old, &|_| 0.0)));
                if let Some(why) = why(&a.basis, &basis, &model, total, &without) {
                    self.reason = Some((now, why));
                }
                self.anchor = Some(Anchor { total_ms: total, basis });
            }
            Some(_) => {}
            None => self.anchor = Some(Anchor { total_ms: total, basis }),
        }
        time.changed = self
            .reason
            .as_ref()
            .filter(|(at, _)| now.saturating_sub(*at) < REASON_MS)
            .map(|(_, r)| r.clone());
        time
    }

    /// The tasks in flight that run longer than their class should take: how much longer, as
    /// a logarithm, for the CPU or the GPU. Only of classes with no finished task of their own.
    fn overdue(
        &self,
        rest: &[Rest],
        beliefs: &BTreeMap<String, Belief>,
        run: &[LogValue; 2],
        sizes: &Sizes,
    ) -> Vec<(bool, f64)> {
        let mut out = Vec::new();
        for r in rest {
            let (Some(p), Some(b)) = (&r.planned, beliefs.get(&r.class)) else { continue };
            if b.own.is_some() || p.weight <= 0.0 {
                continue;
            }
            let Some((ln, _)) = speed(b, run[usize::from(r.gpu)].ln, None) else { continue };
            let unit = self.work(r.kind, p.weight, sizes) / p.weight * ln.exp();
            let over = p.open.iter().map(|(so_far, w)| (so_far / (unit * w)).ln()).fold(0.0, f64::max);
            if over > 0.0 && p.open.iter().any(|(so_far, _)| *so_far > SHORT_MS) {
                out.push((r.gpu, over));
            }
        }
        out
    }

    /// The step that runs, with its place and the time since it started.
    fn running_step(&self, now: u64, state: &JobState) -> Option<StepTime> {
        let i = running_stage(state)?;
        let since = self.marks.get(i).and_then(|m| m.granted.or(m.ready)).unwrap_or(now);
        Some(StepTime {
            title: title(&state.stages[i]),
            number: i as u64 + 1,
            of: state.stages.len() as u64,
            used_ms: now.saturating_sub(since),
            left: None,
        })
    }

    /// What the job measured, for the history: the classes of its kinds whose tasks all ended,
    /// and its sizes. `uses` is the coordinator's measured use of each class.
    pub fn measured(&self, state: &JobState, uses: &BTreeMap<String, KindUse>) -> Measured {
        let mut out = Measured::default();
        // The version of the kind of a class that ran in the job.
        let version_of_class = |class: &str| {
            state.attempts.values().find_map(|a| {
                let t = state.tasks.get(&a.task)?;
                (kind_class(&t.spec.kind, t.spec.profile_of(a.variant), a.device.as_deref()) == class)
                    .then_some(t.spec.kind_version)
            })
        };
        let Some(ratios) = self.ratios(state) else {
            // With no size known, the items alone (`uses`) still say something.
            for (class, used) in uses {
                let version = version_of_class(class).unwrap_or_default();
                let run = ClassRun { version, used: used.clone(), ..ClassRun::default() };
                out.classes.insert(class.clone(), run);
            }
            return out;
        };
        let sizes = self.sizes(&ratios, |_| 0.0);
        for ((i, kind), log) in &self.logs {
            let Some(stage) = state.stages.get(*i) else { continue };
            let tasks: Vec<&TaskState> = state.active_tasks(stage).filter(|t| t.spec.kind == *kind).collect();
            let chained = tasks.iter().any(|t| t.spec.segment.is_some());
            let all: f64 = tasks.iter().map(|t| sizes::weight(&t.spec)).sum();
            // The time of a chain's segments is that of the whole chain, once it is over.
            let part = if chained {
                f64::from(u8::from(chain_over(stage, state, kind)))
            } else {
                log.weight / all.max(f64::MIN_POSITIVE)
            };
            let work = self.work(kind, all, &sizes) * part;
            let run = ClassRun {
                at: 0,
                run: 0,
                version: log.version,
                work,
                held_ms: log.ms,
                lanes: if log.waited_ms > 0.0 { log.lane_ms / log.waited_ms } else { 0.0 },
                used: uses.get(&log.class).cloned().unwrap_or_default(),
            };
            out.classes.insert(log.class.clone(), run);
        }
        // A class whose attempts all ended for memory has no time, but the memory it needs.
        for (class, used) in uses {
            if out.classes.contains_key(class) || (used.own_per_reserved_milli == 0 && used.memory_ends == 0)
            {
                continue;
            }
            if let Some(version) = version_of_class(class) {
                out.memory.insert(class.clone(), (version, used.clone()));
            }
        }
        for (m, s) in self.marks.iter().zip(&state.stages) {
            if s.end.is_some() && s.reuse.is_none() && m.host_ms > 0 {
                let run = ClassRun { work: 1.0, held_ms: m.host_ms as f64, ..ClassRun::default() };
                out.classes.insert(host_class(&s.spec.kind), run);
            }
        }
        // A size that this job counted to its end, against one that it knows.
        for ((info, ratio), counted) in FACT_TABLE.iter().zip(&ratios).zip(self.counted(state)) {
            if info.spread > 0.0 && counted.is_some_and(|(_, part)| part >= 1.0) && ratio.ln.is_finite() {
                out.ratios.insert(info.name.into(), ratio.ln.exp());
            }
        }
        out
    }

    /// The sizes that a job of the project produced, for the runs after it.
    pub fn sizes_of(state: &JobState) -> Known {
        let mut meter = Self::new(Setup {
            history: SpeedHistory::default(),
            device: None,
            full: Resources::cpu(1, 0, 0),
            slots: 1,
            settings: Settings::of(&[]),
            earlier: Vec::new(),
            before: [None; FACTS],
            now: 0,
        });
        for a in state.attempts.values() {
            meter.count(a.end.as_ref());
        }
        meter.counted(state).map(|c| c.filter(|(_, part)| *part >= 1.0).map(|(v, _)| v))
    }
}

/// What an estimate reads.
struct Model<'a> {
    state: &'a JobState,
    rest: Vec<Rest>,
    ratios: [LogValue; FACTS],
    beliefs: BTreeMap<String, Belief>,
    run: [LogValue; 2],
    /// The row of the shares of each of `rest`.
    rows: Vec<usize>,
}

/// The title of a stage for a person.
fn title(stage: &StageState) -> String {
    sizes::stage(&stage.spec.kind).map_or_else(|| stage.spec.id.clone(), |s| s.title.to_string())
}

/// The stage that runs: the first one that has not ended, and runs or may run.
fn running_stage(state: &JobState) -> Option<usize> {
    state.stages.iter().position(|s| s.reuse.is_none() && state.stage_may_run(s))
}

/// The sum of a size that every planned task of a kind names (`None`: none is planned, or one
/// does not name it).
fn named_sum(state: &JobState, kind: &str, key: &str) -> Option<f64> {
    let mut sum = None;
    for t in state.stages.iter().flat_map(|s| state.active_tasks(s)).filter(|t| t.spec.kind == kind) {
        let v = t.spec.params.get(key)?.parse::<f64>().ok()?;
        sum = Some(sum.unwrap_or(0.0) + v);
    }
    sum
}

/// Whether every chain of a kind has its last segment.
fn chain_over(stage: &StageState, state: &JobState, kind: &str) -> bool {
    let mut last: BTreeMap<&str, bool> = BTreeMap::new();
    for t in state.active_tasks(stage).filter(|t| t.spec.kind == kind) {
        if let Some(s) = &t.spec.segment {
            let over = t.closed() && t.status.is_none_or(|s| s != ChainStatus::Continue);
            last.insert(&s.chain, over);
        }
    }
    last.values().all(|over| *over)
}

/// How far the own tasks of a class stand from what the speeds before and this run say.
fn own_shift(b: &Belief, run: &[LogValue; 2]) -> Option<f64> {
    Some(b.own?.ln - b.before?.ln - run[usize::from(b.gpu)].ln)
}

/// The speed of a class (logarithm of ms for one unit, and its spread) in a run that compares
/// as `run` with the ones before: the earlier speed and the class's own tasks, each by how much
/// it says. `own` is the shift of the own tasks, when another one than the belief's is asked for.
fn speed(b: &Belief, run: f64, own: Option<f64>) -> Option<(f64, f64)> {
    match (b.before, b.own) {
        (None, None) => None,
        (None, Some(own)) => Some((own.ln, own.sd)),
        (Some(before), None) => Some((before.ln + run, before.sd)),
        (Some(before), Some(seen)) => {
            let expected = before.ln + run;
            let seen_ln = own.map_or(seen.ln, |shift| expected + shift);
            let (v, w) = (before.sd.powi(2), seen.sd.powi(2));
            Some(((expected * w + seen_ln * v) / (v + w), (v * w / (v + w)).sqrt()))
        }
    }
}

/// The time that a task in flight still takes: it has run for `so_far`, its class takes `middle`
/// (spread `sd`), and the draw is `z`. It has not ended yet, so only the longer times count; and
/// the longer it runs past its time, the less is known of the rest.
fn still(so_far: f64, middle: f64, sd: f64, z: f64) -> f64 {
    let sd = sd.max(DRIFT);
    let over = (so_far / middle.max(f64::MIN_POSITIVE)).ln();
    let passed = if so_far > 0.0 { below(over / sd) } else { 0.0 };
    let p = passed + (1.0 - passed) * below(z);
    let left = (middle * (sd * quantile(p)).exp() - so_far).max(0.0);
    left * (1.0 + 2.0 * over.max(0.0))
}

/// The task time of `tasks` tasks of `ms` together on `lanes`: at the end some lanes wait for
/// the last tasks.
fn lane_time(ms: f64, tasks: f64, lanes: f64) -> f64 {
    if tasks > lanes { ms + ms / tasks * (lanes - 1.0) * 0.5 } else { ms }
}

/// Runs the parts through: each stage's parts one after the other (or beside the one before),
/// after the stages that it waits for; as many tasks side by side as the CPU and the GPU have
/// room for, the earlier stages first. `after` names the stages that each stage waits for. The
/// end of each stage, in ms from now (0: it has nothing left to run).
fn simulate(parts: &[Part], after: &[Vec<usize>], capacity: (f64, f64)) -> Vec<f64> {
    let mut left: Vec<f64> = parts.iter().map(|p| p.lane_ms.max(0.0)).collect();
    let mut open_parts = vec![0usize; after.len()];
    for p in parts {
        open_parts[p.stage] += 1;
    }
    let mut out = vec![0.0f64; after.len()];
    let mut done = vec![false; parts.len()];
    // With no work left, but beside a part before it that still runs: it ends with that one.
    let mut drained = vec![false; parts.len()];
    let mut now = 0.0f64;
    // Each turn ends or drains a part.
    while done.contains(&false) {
        let (mut cpu, mut gpu) = capacity;
        let mut rates = vec![0.0f64; parts.len()];
        for (i, p) in parts.iter().enumerate() {
            if done[i] || drained[i] || after[p.stage].iter().any(|s| open_parts[*s] > 0) {
                continue;
            }
            // The parts of its stage before it have ended, or run and may have company.
            let mut first = i;
            while first > 0 && parts[first - 1].stage == p.stage {
                first -= 1;
            }
            let waits = (first..i).any(|j| !done[j] && !(p.overlaps && j + 1 == i && rates[j] > 0.0));
            if waits {
                continue;
            }
            let mut lanes = p.lanes;
            if p.cpu > 0.0 {
                lanes = lanes.min((cpu / p.cpu).floor());
            }
            if p.gpu > 0.0 {
                lanes = lanes.min((gpu / p.gpu).floor());
            }
            if lanes < 1.0 {
                continue;
            }
            cpu -= lanes * p.cpu;
            gpu -= lanes * p.gpu;
            rates[i] = lanes;
        }
        let turn = (0..parts.len())
            .filter(|i| rates[*i] > 0.0)
            .map(|i| left[i] / rates[i])
            .fold(f64::INFINITY, f64::min);
        if turn.is_finite() {
            now += turn;
        } else {
            // Nothing fits an empty node: a need over its budget. It runs alone.
            let Some(i) = (0..parts.len()).find(|i| !done[*i] && !drained[*i]) else { break };
            now += left[i] / parts[i].lanes;
            left[i] = 0.0;
            rates[i] = 1.0;
        }
        for (i, p) in parts.iter().enumerate() {
            if rates[i] > 0.0 && turn.is_finite() {
                left[i] -= turn * rates[i];
            }
            if done[i] || (!drained[i] && (rates[i] == 0.0 || left[i] > 1e-6)) {
                continue;
            }
            let behind = p.overlaps && i > 0 && parts[i - 1].stage == p.stage && !done[i - 1];
            if behind {
                drained[i] = true;
            } else {
                done[i] = true;
                open_parts[p.stage] -= 1;
                out[p.stage] = now;
            }
        }
    }
    out
}

/// The range of the values of the runs.
fn span(mut values: Vec<f64>) -> TimeSpan {
    values.sort_by(f64::total_cmp);
    let at = |p: f64| {
        let i = ((values.len() as f64 - 1.0) * p).round() as usize;
        values.get(i).map_or(0, |v| v.round() as u64)
    };
    TimeSpan { low_ms: at(LOW), likely_ms: at(0.5), high_ms: at(HIGH) }
}

/// What moved the expected total the most between two estimates: each thing the new one stands
/// on is set back to the old one in turn, and the one that changes the total the most is named.
fn why(
    old: &Basis,
    new: &Basis,
    model: &Model<'_>,
    total: f64,
    without: &dyn Fn(&Basis) -> f64,
) -> Option<String> {
    let mut causes: Vec<(f64, String)> = Vec::new();
    let mut consider = |basis: Basis, text: &dyn Fn(bool) -> String| {
        let effect = total - without(&basis);
        causes.push((effect, text(effect > 0.0)));
    };
    let measured = model.beliefs.values().any(|b| b.measured);
    consider(Basis { run: old.run, ..new.clone() }, &|longer| match (longer, measured) {
        (true, true) => "this machine is busier or slower than in the runs before".into(),
        (false, true) => "this machine is faster than in the runs before".into(),
        (true, false) => "this machine is slower than first assumed".into(),
        (false, false) => "this machine is faster than first assumed".into(),
    });
    for (i, info) in FACT_TABLE.iter().enumerate() {
        if (old.ratios[i] - new.ratios[i]).abs() > 0.05 {
            let mut basis = new.clone();
            basis.ratios[i] = old.ratios[i];
            let more = new.ratios[i] > old.ratios[i];
            consider(basis, &|_| {
                format!("{} {} than expected", if more { "more" } else { "fewer" }, info.text)
            });
        }
    }
    for (class, shift) in &new.own {
        let before = old.own.get(class).copied().unwrap_or(0.0);
        if (shift - before).abs() > 0.05 {
            let mut basis = new.clone();
            basis.own.insert(class.clone(), before);
            let stage = class.split('.').next().and_then(sizes::stage).map_or("a step", |s| s.title);
            consider(basis, &|longer| {
                format!("{stage} takes {} than expected", if longer { "longer" } else { "less time" })
            });
        }
    }
    let up = causes.iter().map(|(e, _)| *e).fold(0.0, |a: f64, e| if e.abs() > a.abs() { e } else { a });
    causes.into_iter().find(|(e, _)| *e == up && e.abs() > 0.0).map(|(_, text)| text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(stage: usize, lane_ms: f64, lanes: f64, need: (f64, f64), overlaps: bool) -> Part {
        Part { stage, lane_ms, lanes, cpu: need.0, gpu: need.1, overlaps }
    }

    /// The rest of a run is no sum of task times over a guessed number of tasks: a part that
    /// runs beside another one ends with it, two steps that both need every thread take turns,
    /// and a step after them waits for both. A part beside another one that had nothing left
    /// once ended the whole simulation early ("5 s left" six minutes before the end).
    #[test]
    fn the_schedule_holds_the_order_the_lanes_and_the_threads() {
        let node = (32.0, 8.0);
        let after = [vec![], vec![0], vec![0], vec![1, 2]];
        let parts = [
            // Depth: 4 maps at once on the GPU, and beside it a filter that is done early.
            part(0, 40_000.0, 4.0, (3.0, 1.0), false),
            part(0, 8_000.0, 5.0, (4.0, 0.0), true),
            // Two steps of every thread, ready together.
            part(1, 5_000.0, 1.0, (32.0, 0.0), false),
            part(2, 7_000.0, 1.0, (32.0, 1.0), false),
            part(3, 2_000.0, 1.0, (1.0, 0.0), false),
        ];
        let ends = simulate(&parts, &after, node);
        let close = |a: f64, b: f64| (a - b).abs() < 1.0;
        assert!(close(ends[0], 10_000.0), "{ends:?}");
        assert!(close(ends[1], 15_000.0) && close(ends[2], 22_000.0), "{ends:?}");
        assert!(close(ends[3], 24_000.0), "{ends:?}");
        // A need over the whole node runs alone, and the run still ends.
        let ends = simulate(&[part(0, 3_000.0, 1.0, (64.0, 0.0), false)], &[vec![]], node);
        assert!(close(ends[0], 3_000.0), "{ends:?}");
    }

    /// How this run compares with the ones before it comes from the classes with real work in
    /// them: a half-second plan that waited for a thread and an export that waited for the disk
    /// made a whole run "4 times slower" (159 s left for 59), and one step that never ran here
    /// made the machine an unknown one.
    #[test]
    fn short_tasks_and_one_slow_class_do_not_make_the_run_slow() {
        let meter = RunMeter::new(Setup {
            history: SpeedHistory::default(),
            device: None,
            full: Resources::cpu(32, 0, 0),
            slots: 32,
            settings: Settings::of(&[]),
            earlier: Vec::new(),
            before: [None; FACTS],
            now: 0,
        });
        let class = |measured, apart: Option<f64>, own_ms| Belief {
            before: Some(LogValue { ln: 0.0, sd: 0.2 }),
            measured,
            own: apart.map(|ln| LogValue { ln, sd: 0.1 }),
            own_ms,
            ago_ms: 0.0,
            gpu: false,
        };
        let beliefs = BTreeMap::from([
            ("c02.verify|cpu|cpu".to_string(), class(true, Some(0.1), 100_000.0)),
            ("c05.filter|cpu|cpu".to_string(), class(true, Some(0.0), 80_000.0)),
            ("c03.adjust|cpu|cpu".to_string(), class(true, Some(0.05), 10_000.0)),
            ("c04.frame|cpu|cpu".to_string(), class(true, Some(2.5), 90.0)),
            ("c08.plan|cpu|cpu".to_string(), class(true, Some(1.6), 700.0)),
            ("c12.encode|cpu|cpu".to_string(), class(true, Some(3.0), 21_000.0)),
            ("c09.decimate|cpu|cpu".to_string(), class(false, None, 0.0)),
        ]);
        let [cpu, _] = meter.run_speed(&beliefs, &[]);
        assert!(cpu.ln.abs() < 0.1, "{cpu:?}");
        assert!(cpu.sd < MACHINE_SPREAD, "{cpu:?}");
    }

    /// A size that one run counted wrong (16 fuse tiles for the depth samples of 415 photos)
    /// left "e^16 points a sample" in the history, and the next run forecast 1e16 points:
    /// 9,000 h left for 50 min. What the history says of a ratio stays near the shipped one.
    #[test]
    fn a_wrong_ratio_in_the_history_is_bounded() {
        let mut history = SpeedHistory::default();
        let mut measured = super::super::history::Measured::default();
        measured.ratios.insert("points".into(), 1.2e7);
        measured.ratios.insert("samples".into(), 0.3);
        history.join(&measured, 0);
        let meter = RunMeter::new(Setup {
            history,
            device: None,
            full: Resources::cpu(32, 0, 0),
            slots: 32,
            settings: Settings::of(&[]),
            earlier: Vec::new(),
            before: [None; FACTS],
            now: 0,
        });
        let info = |fact: Fact| FACT_TABLE.iter().find(|i| i.fact == fact).expect("a fact");
        let points = meter.forecast_ratio(info(Fact::Points));
        assert!(points.ln <= 0.6f64.ln() + 3.0 + 1e-9, "{points:?}");
        // A measured ratio inside the bound is taken as it is.
        let samples = meter.forecast_ratio(info(Fact::Samples));
        assert!((samples.ln - 0.3f64.ln()).abs() < 1e-9, "{samples:?}");
    }

    /// A task that runs longer than its class should take is not "about to end" for ever: the
    /// time it still takes grows with the time it is over.
    #[test]
    fn a_task_past_its_time_has_more_left() {
        let left = |so_far| still(so_far, 10_000.0, 0.2, 0.0);
        assert!((left(0.0) - 10_000.0).abs() < 1.0);
        assert!(left(5_000.0) < 5_500.0);
        assert!(left(20_000.0) > left(12_000.0), "{} {}", left(20_000.0), left(12_000.0));
        assert!(left(20_000.0) > 1_000.0);
    }
}
