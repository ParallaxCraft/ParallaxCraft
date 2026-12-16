//! The speed record of a run (plans/speed.md §S7 "The record"; plans/fv/platform.md §3.10 rules 7
//! and 8): for each stage that ran, its wall time, CPU time, GPU time where the device has
//! timestamps, the device, the variant, the settings, the cache state, and the usable output.
//! A run report: it is in no cache key and changes no result.
//!
//! [`StageSpeed`] is the part of a stage's result ([`crate::StageReport::speed`]); [`SpeedRecord`]
//! is the file that `cargo xtask speed` writes; [`table`] is the table that the CLI prints after
//! a run and the speed task prints against the baseline and the targets.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::CommandResult;

/// The version of the record's file format.
pub const SPEED_FORMAT: u32 = 1;

/// Where a stage's result came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheState {
    /// Every task ran.
    Computed,
    /// Some tasks took their result from the result cache, the others ran.
    PartlyCached,
    /// Every task took its result from the result cache: no task ran.
    Cached,
    /// The stage reused an earlier stage's result (stage reuse): no task ran.
    Reused,
}

impl CacheState {
    /// The stage computed at least part of its result: its time is compute time.
    pub fn computed(self) -> bool {
        matches!(self, Self::Computed | Self::PartlyCached)
    }

    fn word(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::PartlyCached => "partly cached",
            Self::Cached => "cached",
            Self::Reused => "reused",
        }
    }
}

/// The times of one stage of a run, in milliseconds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageSpeed {
    /// From the stage's first grant to its end (from its planning when no attempt ran).
    pub wall_ms: u64,
    /// Of `wall_ms`, the time in which the stage worked: at least one attempt of it was open, or
    /// it was planned or published; its waits for other stages are out. Absent in a record of a
    /// build that did not measure it: [`Self::own_ms`] reads it.
    #[serde(default)]
    pub own_ms: Option<u64>,
    /// The wall time of its attempts, summed: the work without the waits for slots.
    #[serde(default)]
    pub task_wall_ms: u64,
    /// The CPU time of its attempts, summed; absent where a runner has no process clock.
    #[serde(default)]
    pub cpu_ms: Option<u64>,
    /// The GPU time of its attempts that ran a GPU variant, summed: the device's own time of
    /// their GPU passes in the warm runner, from timestamp queries where the device has them
    /// (plans/fv/platform.md §3.10 rule 7), else the pass time (from a pass loop's first
    /// submission to its last pass finished, an upper bound). Absent when no attempt ran on a
    /// GPU.
    #[serde(default)]
    pub gpu_ms: Option<u64>,
    /// Of `gpu_ms`, the pass time of the loops the device did not time (a device without
    /// timestamp queries, a loop of more passes than are timed): 0 where `gpu_ms` is all device
    /// time. Absent with `gpu_ms`.
    #[serde(default)]
    pub gpu_pass_ms: Option<u64>,
    /// Bytes its attempts read (artifacts and source files) and published, summed
    /// (plans/fv/jobs.md §4.9).
    pub read_bytes: u64,
    pub written_bytes: u64,
    /// The largest peak resident memory of a runner during one of its attempts (the high-water
    /// mark reset at each attempt's start); absent where it cannot be reset.
    #[serde(default)]
    pub peak_memory_bytes: Option<u64>,
    /// The runner start-up its attempts paid: new runner processes, devices opened, first
    /// pipeline compilations (plans/fv/platform.md §3.10 rule 7). The device part is inside
    /// `task_wall_ms`; this says how much of it was start-up. Absent when none was paid.
    #[serde(default)]
    pub startup_ms: Option<u64>,
    /// Runner processes started for its attempts (their start is in `startup_ms`).
    #[serde(default)]
    pub runner_starts: u64,
    /// The file work of its attempts (pxc-srrt): files created, flushes of files and folders
    /// and their time, and all the time in file work (creations, folder checks, reads, writes,
    /// flushes, publications), summed over each task's threads, so it can pass `task_wall_ms`.
    #[serde(default)]
    pub files_created: u64,
    #[serde(default)]
    pub syncs: u64,
    #[serde(default)]
    pub sync_ms: u64,
    #[serde(default)]
    pub io_ms: u64,
    /// Where its tasks ran (the stage's `ran_on`: `cpu`, `gpu (<device>)`, or both with
    /// their counts), when reported.
    #[serde(default)]
    pub device: Option<String>,
    /// The variants of its task kind that ran (execution profiles: `cpu`, `gpu:gpu`; several
    /// with their attempts), when reported.
    #[serde(default)]
    pub variant: Option<String>,
    pub cache: CacheState,
    /// Attempts that ran.
    pub attempts: u64,
    /// Tasks whose result came from the result cache.
    pub hits: u64,
    /// The stage's effective step parameters (the request's, defaults written out).
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
}

impl StageSpeed {
    /// The stage's time to compare with a step of a run in sequence: without its waits for
    /// other stages (its wall time in a record that does not say). Stages that ran beside it
    /// still shared the cores and the GPU with it, so it bounds the stage alone from above.
    pub fn own_ms(&self) -> u64 {
        self.own_ms.unwrap_or(self.wall_ms)
    }

    /// The share of its own time in which the device worked for the stage (pxc-tdv3): its GPU
    /// time over [`Self::own_ms`]. An upper bound where part of the GPU time is pass time; above
    /// 1 where two of its tasks shared the device (depth tasks, 2 per GPU). None when no attempt
    /// ran on a GPU.
    pub fn gpu_busy_share(&self) -> Option<f64> {
        let own = self.own_ms();
        self.gpu_ms.filter(|_| own > 0).map(|gpu| gpu as f64 / own as f64)
    }
}

/// A [`StageSpeed::gpu_busy_share`] as words: `GPU busy 24 %`, `≤` before an upper bound.
pub fn gpu_busy_words(s: &StageSpeed) -> Option<String> {
    let share = s.gpu_busy_share()?;
    let bound = if s.gpu_pass_ms.is_some_and(|p| p > 0) { "≤" } else { "" };
    Some(format!("GPU busy {bound}{:.0} %", share * 100.0))
}

/// One row of the record: a stage that ran.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeedRow {
    pub step: String,
    pub stage: String,
    /// The stage outcome (`ok`, `partial`, ...).
    pub outcome: String,
    /// Why the outcome is not `ok` (a `partial` stage: its limit codes, `, ` between them).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(flatten)]
    pub speed: StageSpeed,
    /// The usable output of its product (`eligible_images`, `points`, ...).
    #[serde(default)]
    pub usable: BTreeMap<String, u64>,
}

/// The record of one run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeedRecord {
    pub format: u32,
    /// The fixture (`phone-28`), or `run` for a run outside the speed task.
    pub fixture: String,
    /// `cold` (an empty result cache and scratch cache, a new runner) or `warm` (the same with
    /// the files read before), or `run`.
    pub run: String,
    /// The host: its name, logical cores, and the load when the run started (a load above the
    /// core count makes every time an upper bound).
    #[serde(default)]
    pub host: BTreeMap<String, String>,
    /// The build: version and profile.
    pub build: String,
    /// When the run started, in seconds since 1970.
    pub started: u64,
    /// The wall time of the whole run, process start-up included.
    pub total_ms: u64,
    /// The job's status.
    pub status: String,
    pub rows: Vec<SpeedRow>,
}

impl SpeedRecord {
    /// The record of a job result: one row for each stage that ran in this run.
    pub fn of(result: &CommandResult) -> Vec<SpeedRow> {
        result
            .stages
            .iter()
            .filter_map(|s| {
                let speed = s.speed.clone()?;
                let prefix = format!("{}.", s.step);
                let usable = result
                    .counts
                    .iter()
                    .filter_map(|(k, v)| k.strip_prefix(&prefix).map(|k| (k.to_string(), *v)))
                    .collect();
                Some(SpeedRow {
                    step: s.step.clone(),
                    stage: s.stage.clone(),
                    outcome: s.outcome.clone(),
                    reason: s.reason.clone(),
                    speed,
                    usable,
                })
            })
            .collect()
    }
}

/// The targets of plans/speed.md §S6 (a proposal: reported, never blocking), in seconds, by
/// stage package; `None` for a stage with none.
pub fn target_s(stage: &str) -> Option<u64> {
    Some(match stage {
        "c01" => 5,
        "c02" => 25,
        "c03" => 30,
        "c05" => 300,
        "c06" => 30,
        "c08" => 60,
        "c09" => 15,
        "c10" => 20,
        // C11 to C13: 5 s together.
        "c11" | "c12" | "c13" | "c13s" => 5,
        _ => return None,
    })
}

/// The target of the whole workflow (plans/speed.md §S6), in seconds.
pub const WHOLE_TARGET_S: u64 = 520;

/// A slowdown larger than this, in percent, against a comparable baseline row is marked
/// (plans/fv/platform.md §3.10 rule 8: Proposal 10 %). A report, never a failure here.
pub const SLOWDOWN_MARGIN_PERCENT: u64 = 10;

fn seconds(ms: u64) -> String {
    format!("{:.1}", ms as f64 / 1000.0)
}

/// How a row compares with its baseline row: comparable only with the same stage, settings, and
/// cache state, and no less usable output (less output is never a speed gain). A `diag_` fact
/// says where the data went; it is not output, so fewer of it is no loss.
fn against(row: &SpeedRow, base: Option<&SpeedRow>) -> String {
    let Some(base) = base else { return "-".into() };
    let less = base
        .usable
        .iter()
        .filter(|(k, _)| !k.starts_with("diag_"))
        .any(|(k, v)| row.usable.get(k).is_none_or(|n| n < v));
    if base.stage != row.stage
        || base.speed.settings != row.speed.settings
        || base.speed.cache != row.speed.cache
        || less
    {
        return "not comparable".into();
    }
    // Like for like: the own times where both records have them.
    let (now, then) = match (row.speed.own_ms, base.speed.own_ms) {
        (Some(now), Some(then)) => (now, then),
        _ => (row.speed.wall_ms, base.speed.wall_ms),
    };
    let change = (now as f64 / then.max(1) as f64 - 1.0) * 100.0;
    let mark = if now.saturating_mul(100) > then.saturating_mul(100 + SLOWDOWN_MARGIN_PERCENT) {
        " SLOWER"
    } else {
        ""
    };
    format!("{} s ({change:+.0} %){mark}", seconds(then))
}

/// The table of a run: one line per stage that ran, its times, its cache state, and, where
/// given, the baseline row of the same step and the target of §S6. `wall s` is the stage's
/// span from its first grant to its end; `own s` the part of it in which the stage worked,
/// without its waits for other stages (the baseline compares this); `task s` the wall time of
/// its attempts, summed (the work without the waits for slots); `start s` the runner start-up they paid (process starts,
/// devices opened, first pipelines: apart, so it never hides in compute time); `peak MB` the
/// largest runner peak of one attempt. Times of a stage that computed nothing (cached, reused)
/// are in brackets and are not added to the compute time. Stages run side by side, so the
/// spans added are more than the whole run.
pub fn table(rows: &[SpeedRow], baseline: Option<&SpeedRecord>, total_ms: Option<u64>) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<16} {:<5} {:>9} {:>9} {:>9} {:>9} {:>7} {:>7} {:>8} {:>8} {:>7} {:<16} {:>6} {:<26} {:>7}",
        "step",
        "stage",
        "wall s",
        "own s",
        "task s",
        "cpu s",
        "gpu s",
        "start s",
        "read MB",
        "write MB",
        "peak MB",
        "cache",
        "tasks",
        "baseline",
        "target"
    );
    let mut compute = 0u64;
    for row in rows {
        let s = &row.speed;
        let time = |ms: u64| if s.cache.computed() { seconds(ms) } else { format!("({})", seconds(ms)) };
        if s.cache.computed() {
            compute = compute.saturating_add(s.wall_ms);
        }
        let cache = match s.cache {
            CacheState::PartlyCached => format!("{} {}", s.cache.word(), s.hits),
            other => other.word().to_string(),
        };
        let base = baseline.and_then(|b| b.rows.iter().find(|r| r.step == row.step));
        let target = target_s(&row.stage).map_or("-".to_string(), |t| format!("{t} s"));
        let _ = writeln!(
            out,
            "{:<16} {:<5} {:>9} {:>9} {:>9} {:>9} {:>7} {:>7} {:>8} {:>8} {:>7} {:<16} {:>6} {:<26} {:>7}",
            row.step,
            row.stage,
            time(s.wall_ms),
            time(s.own_ms()),
            seconds(s.task_wall_ms),
            s.cpu_ms.map_or("-".into(), seconds),
            gpu_cell(s),
            s.startup_ms.map_or("-".into(), seconds),
            megabytes(s.read_bytes),
            megabytes(s.written_bytes),
            s.peak_memory_bytes.map_or("-".into(), megabytes),
            cache,
            s.attempts,
            against(row, base),
            target,
        );
        // A stage that ran on the CPU alone gets no line: only the GPU and mixed ones.
        let device =
            [s.device.as_deref().filter(|d| *d != "cpu"), s.variant.as_deref().filter(|v| *v != "cpu")]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
        if !device.is_empty() {
            let busy = gpu_busy_words(s).map_or(String::new(), |w| format!("; {w}"));
            let _ = writeln!(out, "{:<16} on {}{busy}", "", device.join(", "));
        }
        // Where its tasks waited on files and process starts (pxc-srrt), when they did.
        if s.io_ms > 0 || s.runner_starts > 0 {
            let _ = writeln!(
                out,
                "{:<16} file work {} s ({} files created, {} flushes {} s); {} runner starts",
                "",
                seconds(s.io_ms),
                s.files_created,
                s.syncs,
                seconds(s.sync_ms),
                s.runner_starts
            );
        }
    }
    let _ = writeln!(out, "computed stages, spans added: {} s", seconds(compute));
    if let Some(total) = total_ms {
        let base = baseline.map_or(String::new(), |b| format!(", baseline {} s", seconds(b.total_ms)));
        let _ = writeln!(out, "whole run: {} s{base}, target {WHOLE_TARGET_S} s", seconds(total));
    }
    out
}

fn megabytes(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e6)
}

/// The `gpu s` cell: `≤` where part of the time is pass time, so the value bounds the device's
/// time from above.
fn gpu_cell(s: &StageSpeed) -> String {
    match (s.gpu_ms, s.gpu_pass_ms) {
        (None, _) => "-".into(),
        (Some(gpu), Some(0)) => seconds(gpu),
        (Some(gpu), _) => format!("≤{}", seconds(gpu)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(step: &str, stage: &str, wall_ms: u64, cache: CacheState, points: u64) -> SpeedRow {
        SpeedRow {
            step: step.into(),
            stage: stage.into(),
            outcome: "ok".into(),
            reason: None,
            speed: StageSpeed {
                wall_ms,
                own_ms: None,
                task_wall_ms: wall_ms,
                cpu_ms: Some(wall_ms * 2),
                gpu_ms: None,
                gpu_pass_ms: None,
                read_bytes: 0,
                written_bytes: 0,
                peak_memory_bytes: None,
                startup_ms: None,
                runner_starts: 0,
                files_created: 0,
                syncs: 0,
                sync_ms: 0,
                io_ms: 0,
                device: None,
                variant: None,
                cache,
                attempts: 3,
                hits: 0,
                settings: BTreeMap::from([("size".into(), "1/8".into())]),
            },
            usable: BTreeMap::from([("points".into(), points)]),
        }
    }

    /// The baseline column: a slowdown past the margin is marked; less usable output, other
    /// settings, or another cache state is not comparable (rule 8); cached times are in brackets
    /// and stay out of the compute time.
    #[test]
    fn the_table_compares_only_comparable_rows() {
        let base = SpeedRecord {
            format: SPEED_FORMAT,
            fixture: "phone-28".into(),
            run: "cold".into(),
            host: BTreeMap::new(),
            build: "test".into(),
            started: 0,
            total_ms: 10_000,
            status: "ok".into(),
            rows: vec![
                row("a", "c01", 1000, CacheState::Computed, 10),
                row("b", "c02", 1000, CacheState::Computed, 10),
            ],
        };
        let mut other = row("c", "c03", 1000, CacheState::Computed, 10);
        other.speed.settings.insert("size".into(), "1/2".into());
        let mut base_c = other.clone();
        base_c.speed.settings.insert("size".into(), "1/4".into());
        let base = SpeedRecord { rows: [base.rows.clone(), vec![base_c]].concat(), ..base };
        let rows = vec![
            row("a", "c01", 1200, CacheState::Computed, 10),
            row("b", "c02", 500, CacheState::Computed, 9),
            other,
            row("d", "c05", 300, CacheState::Cached, 10),
        ];
        let text = table(&rows, Some(&base), Some(3000));
        let line = |step: &str| {
            text.lines().find(|l| l.starts_with(&format!("{step} "))).unwrap_or_default().to_string()
        };
        assert!(line("a").contains("(+20 %) SLOWER"), "{text}");
        assert!(line("b").contains("not comparable"), "less output is no gain: {text}");
        assert!(line("c").contains("not comparable"), "other settings: {text}");
        assert!(line("d").contains("(0.3)") && line("d").contains("cached"), "{text}");
        assert!(text.contains("spans added: 2.7 s"), "the cached stage is not compute time: {text}");
    }
}
