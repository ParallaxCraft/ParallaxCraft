//! The speed history of this workstation (plans/fv/jobs.md §4.7, measured speeds): for each task
//! class (a task kind on a variant profile and a device, [`kind_class`]) its newest runs, each
//! with the work it did and the time that took; and for each size of a job ([`Fact`]) how it
//! stood to the sizes before it. A newer run counts for more than an older one, a run on a busy
//! machine is one outlier among them, and a run of another kernel version counts for nothing.
//! Kept in the app data folder beside the workstation record; it never leaves the machine.
//!
//! [`kind_class`]: parallaxcraft_coord::speed::kind_class

use std::collections::BTreeMap;
use std::path::Path;

use parallaxcraft_coord::speed::KindUse;
use parallaxcraft_jobs::DeviceTime;
use serde::{Deserialize, Serialize};

/// The file of the speed history, in the folder of the workstation record.
pub const SPEEDS_FILE: &str = "speeds.toml";

/// The runs kept of each class and size.
const KEPT_RUNS: usize = 8;

/// The least share of a class's attempts that ended for memory for those ends to raise the
/// reservations of the whole class ([`SpeedHistory::memory_factor`]).
const MEMORY_END_SHARE: f64 = 0.1;
/// What a run counts against the one after it, and the days after which it counts half. The
/// newest of three runs counts for less than the two others together, so that one run on a busy
/// machine is never the middle one by its weight alone.
const FADE: f64 = 0.8;
const HALF_LIFE_DAYS: f64 = 30.0;
/// The spread of the logarithm of a speed from one run to the next: what one run alone tells,
/// and the least that several runs can.
const ONE_RUN_SPREAD: f64 = 0.2;
const LEAST_SPREAD: f64 = 0.08;
/// The runs that the assumed unsteadiness of a machine counts as against the measured one.
const ASSUMED_RUNS: f64 = 4.0;
/// The spread added for each factor e between the work to do and the nearest work measured: a
/// law that holds at 28 photos is a guess at 2,800.
const FAR_SPREAD: f64 = 0.25;

/// What one run of a job measured of a task class.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClassRun {
    /// When the job ended (Unix time, s).
    pub at: u64,
    /// The run of a job that measured it (its start, Unix time in ms; 0: not known): a later
    /// write of the same run replaces it (a run writes what it measured at each stage end).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub run: u64,
    /// The version of the task kind.
    pub version: u32,
    /// The work that its tasks did ([`super::sizes`]), and their time from grant to end, summed.
    pub work: f64,
    pub held_ms: f64,
    /// The tasks that ran side by side while others waited, on average (0: none waited).
    #[serde(default)]
    pub lanes: f64,
    /// The measured use of the attempts (plans/fv/jobs.md §4.7).
    #[serde(default)]
    pub used: KindUse,
}

/// What one run measured of a size: its value over the value it is in proportion to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RatioRun {
    pub at: u64,
    /// The run that measured it ([`ClassRun::run`]).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub run: u64,
    pub ratio: f64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// What a finished job adds to the history.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Measured {
    pub classes: BTreeMap<String, ClassRun>,
    pub ratios: BTreeMap<String, f64>,
    /// The classes whose attempts measured only memory (each ended for memory), with the
    /// version of their kind: their memory joins the newest run of the class.
    pub memory: BTreeMap<String, (u32, KindUse)>,
    /// The run that measured it ([`ClassRun::run`]; 0: one write at its end).
    pub run: u64,
}

/// The speeds and sizes that the jobs of this workstation measured. A history that cannot be
/// read is an empty one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeedHistory {
    /// The newest runs of each class, the newest last.
    #[serde(default)]
    pub classes: BTreeMap<String, Vec<ClassRun>>,
    #[serde(default)]
    pub ratios: BTreeMap<String, Vec<RatioRun>>,
}

/// A value known by its logarithm, with the spread of that logarithm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogValue {
    pub ln: f64,
    pub sd: f64,
}

/// The middle of `values` (logarithm, weight; the newest last) and their spread: the weighted
/// median from three values on, so that one run on a busy machine does not move it.
pub(super) fn middle(mut values: Vec<(f64, f64)>) -> Option<LogValue> {
    let total: f64 = values.iter().map(|(_, w)| w).sum();
    if values.is_empty() || total <= 0.0 {
        return None;
    }
    let mean = values.iter().map(|(v, w)| v * w).sum::<f64>() / total;
    let ln = if values.len() < 3 {
        mean
    } else {
        values.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut seen = 0.0;
        values
            .iter()
            .find(|(_, w)| {
                seen += w;
                seen >= total / 2.0
            })
            .map_or(mean, |(v, _)| *v)
    };
    // The mean distance from the middle, as a standard deviation, held towards what one run
    // alone tells.
    let away = values.iter().map(|(v, w)| (v - ln).abs() * w).sum::<f64>() / total * 1.25;
    let n = values.len() as f64;
    let sd = ((away * away * (n - 1.0) + ONE_RUN_SPREAD * ONE_RUN_SPREAD) / n).sqrt().max(LEAST_SPREAD);
    Some(LogValue { ln, sd })
}

impl SpeedHistory {
    /// The history in `folder` (empty when there is none).
    pub fn load(folder: &Path) -> Self {
        std::fs::read_to_string(folder.join(SPEEDS_FILE))
            .ok()
            .and_then(|t| toml::from_str(&t).ok())
            .unwrap_or_default()
    }

    /// Adds what a job measured and writes the history (a new file put in place: a reader never
    /// sees half of one). Two processes that write at once keep the later one; a history is a
    /// measurement, not a record.
    pub fn add(folder: &Path, measured: &Measured) -> std::io::Result<()> {
        if measured.classes.is_empty() && measured.ratios.is_empty() && measured.memory.is_empty() {
            return Ok(());
        }
        let mut history = Self::load(folder);
        history.join(measured, unix_now());
        let text = toml::to_string(&history).map_err(std::io::Error::other)?;
        std::fs::create_dir_all(folder)?;
        let temporary = folder.join(format!("{SPEEDS_FILE}.{}", std::process::id()));
        std::fs::write(&temporary, text)?;
        std::fs::rename(&temporary, folder.join(SPEEDS_FILE))
    }

    /// Adds what a job that ended at `at` measured. The runs of another version of a kind go:
    /// another kernel has another speed.
    pub fn join(&mut self, measured: &Measured, at: u64) {
        fn keep<T>(runs: &mut Vec<T>) {
            runs.drain(..runs.len().saturating_sub(KEPT_RUNS));
        }
        for (class, run) in &measured.classes {
            let runs = self.classes.entry(class.clone()).or_default();
            // An earlier write of the same run is replaced; the memory it saw stays.
            let mut used = run.used.clone();
            runs.retain(|r| {
                let same = measured.run != 0 && r.run == measured.run;
                if same {
                    used.merge_memory(&r.used);
                }
                r.version == run.version && !same
            });
            runs.push(ClassRun { at, run: measured.run, used, ..run.clone() });
            keep(runs);
        }
        // Memory alone is no run of its own: it would push a measured speed out of the kept
        // runs. It joins the newest run of its version, else it is the first one.
        for (class, (version, used)) in &measured.memory {
            let runs = self.classes.entry(class.clone()).or_default();
            runs.retain(|r| r.version == *version);
            match runs.last_mut() {
                Some(last) => last.used.merge_memory(used),
                None => {
                    runs.push(ClassRun { at, version: *version, used: used.clone(), ..ClassRun::default() })
                }
            }
        }
        for (name, ratio) in &measured.ratios {
            let runs = self.ratios.entry(name.clone()).or_default();
            runs.retain(|r| measured.run == 0 || r.run != measured.run);
            runs.push(RatioRun { at, run: measured.run, ratio: *ratio });
            keep(runs);
        }
    }

    /// The runs of a class at a version of its kind, with the weight of each.
    fn runs(&self, class: &str, version: u32, now: u64) -> Vec<(&ClassRun, f64)> {
        let runs = self.classes.get(class).map_or(&[][..], Vec::as_slice);
        let runs: Vec<_> = runs.iter().filter(|r| r.version == version).collect();
        let n = runs.len();
        runs.into_iter().enumerate().map(|(i, r)| (r, fade(n - 1 - i, r.at, now))).collect()
    }

    /// The time of one unit of work of a class, for `work` units to do.
    pub fn rate(&self, class: &str, version: u32, work: f64, now: u64) -> Option<LogValue> {
        let runs = self.runs(class, version, now);
        let of = |r: &ClassRun| (r.work > 0.0 && r.held_ms > 0.0).then(|| (r.held_ms / r.work).ln());
        let value = middle(runs.iter().filter_map(|(r, w)| Some((of(r)?, *w))).collect())?;
        let far = runs
            .iter()
            .filter(|(r, _)| r.work > 0.0 && work > 0.0)
            .map(|(r, _)| (work / r.work).ln().abs())
            .fold(f64::INFINITY, f64::min);
        let far = if far.is_finite() { FAR_SPREAD * far } else { 0.0 };
        Some(LogValue { sd: value.sd.hypot(far), ..value })
    }

    /// How unsteady this machine is: how far the speed of its CPU or its GPU classes moves from
    /// one run to the next, as the spread of the logarithm; each class counts by its time. A
    /// machine that does nothing else has a small one, one that is shared a large one. It starts
    /// at `assumed` and moves to the measured one with the runs: three calm runs do not say that
    /// the fourth one is calm.
    pub fn unsteady(&self, gpu: bool, assumed: f64, now: u64) -> f64 {
        let (mut sum, mut time) = (0.0, 0.0);
        let mut most = 0usize;
        for (_, all) in self.classes.iter().filter(|(class, _)| class.ends_with("|cpu") != gpu) {
            let Some(newest) = all.last() else { continue };
            let n = all.len();
            let speeds: Vec<_> = all
                .iter()
                .enumerate()
                .filter(|(_, r)| r.version == newest.version && r.work > 0.0 && r.held_ms > 0.0)
                .map(|(i, r)| ((r.held_ms / r.work).ln(), fade(n - 1 - i, r.at, now)))
                .collect();
            if speeds.len() < 2 {
                continue;
            }
            most = most.max(speeds.len());
            let Some(speed) = middle(speeds) else { continue };
            sum += newest.held_ms * speed.sd * speed.sd;
            time += newest.held_ms;
        }
        let measured = if time > 0.0 { sum / time } else { 0.0 };
        let n = most as f64;
        ((n * measured + ASSUMED_RUNS * assumed * assumed) / (n + ASSUMED_RUNS)).sqrt()
    }

    /// The tasks of a class that ran side by side in its newest run that measured it.
    pub fn lanes(&self, class: &str) -> Option<f64> {
        self.classes.get(class)?.iter().rev().map(|r| r.lanes).find(|l| *l >= 1.0)
    }

    /// The ratio of a size to what it is in proportion to.
    pub fn ratio(&self, name: &str, now: u64) -> Option<LogValue> {
        let runs = self.ratios.get(name)?;
        let n = runs.len();
        middle(
            runs.iter()
                .enumerate()
                .filter(|(_, r)| r.ratio > 0.0)
                .map(|(i, r)| (r.ratio.ln(), fade(n - 1 - i, r.at, now)))
                .collect(),
        )
    }

    /// The measured wall time per item and the bytes written per item of a class at a version
    /// of its kind.
    pub fn per_item(&self, class: &str, version: u32) -> Option<(f64, f64)> {
        let runs = self.runs(class, version, unix_now());
        let of = |value: fn(&KindUse) -> u64| {
            let (sum, items) = runs.iter().fold((0.0, 0.0), |(s, n), (r, w)| {
                (s + value(&r.used) as f64 * w, n + r.used.items as f64 * w)
            });
            (items > 0.0).then_some(sum / items)
        };
        Some((of(|u| u.wall_ms)?, of(|u| u.written_bytes)?))
    }

    /// The device use of one item of a class on a GPU variant, weighted as [`Self::per_item`]:
    /// its wait for the device and its hold of it, in ms; `None` when no kept run of the class
    /// measured a hold (pxc-4d3d).
    pub fn device_per_item(&self, class: &str, version: u32) -> Option<DeviceTime> {
        let runs = self.runs(class, version, unix_now());
        let (wait, held, items) = runs.iter().filter(|(r, _)| r.used.device_ms > 0).fold(
            (0.0, 0.0, 0.0),
            |(wait, held, n), (r, w)| {
                (
                    wait + r.used.device_wait_ms as f64 * w,
                    held + r.used.device_ms as f64 * w,
                    n + r.used.items as f64 * w,
                )
            },
        );
        (items > 0.0).then_some(DeviceTime { wait_ms: wait / items, held_ms: held / items })
    }

    /// The largest measured memory of a class (0: none).
    pub fn peak_memory(&self, class: &str) -> u64 {
        self.classes.get(class).into_iter().flatten().map(|r| r.used.peak_memory_bytes).max().unwrap_or(0)
    }

    /// How far the class's memory went past its reservations in its kept runs: the largest
    /// factor (`None`: it kept within them, or nothing was measured). Its committed attempts
    /// count always; its attempts that ended for memory only where they are at least
    /// [`MEMORY_END_SHARE`] of its attempts in those runs: a few tasks whose size model missed are
    /// retried at their measured use, and raising every other task of the class by them made a
    /// stage serial for good (pxc-fftv: one gopro-415 fuse tile of 65 raised them all to the
    /// node's budget).
    pub fn memory_factor(&self, class: &str) -> Option<f64> {
        let runs = self.classes.get(class).map_or(&[][..], Vec::as_slice);
        let (attempts, ends) = runs.iter().fold((0u64, 0u64), |(a, e), r| {
            (a.saturating_add(r.used.attempts), e.saturating_add(r.used.memory_ends))
        });
        let ended = ends > 0 && ends as f64 >= MEMORY_END_SHARE * (attempts + ends) as f64;
        let milli = runs
            .iter()
            .map(|r| {
                r.used.own_per_reserved_milli.max(if ended { r.used.ended_per_reserved_milli } else { 0 })
            })
            .max()
            .unwrap_or(0);
        (milli > 1000).then_some(milli as f64 / 1000.0)
    }

    /// The measured cold start of one runner: the start-up the attempts of the classes on
    /// `device` paid (`cpu`: the process start; a GPU: with its device and pipelines).
    pub fn cold_start_ms(&self, gpu: bool) -> Option<u64> {
        let (ms, n) = self
            .classes
            .iter()
            .filter(|(class, _)| class.ends_with("|cpu") != gpu)
            .flat_map(|(_, runs)| runs)
            .fold((0u64, 0u64), |(ms, n), r| (ms + r.used.startup_ms, n + r.used.startups));
        (n > 0).then(|| ms / n)
    }
}

/// The weight of a run with `newer` runs after it.
fn fade(newer: usize, at: u64, now: u64) -> f64 {
    let days = now.saturating_sub(at) as f64 / 86_400.0;
    FADE.powi(i32::try_from(newer).unwrap_or(i32::MAX)) * 0.5f64.powf(days / HALF_LIFE_DAYS)
}

/// The Unix time in seconds.
pub fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: u64 = 86_400;

    fn run(version: u32, ms_per_unit: f64) -> Measured {
        let run = ClassRun { version, work: 100.0, held_ms: 100.0 * ms_per_unit, ..ClassRun::default() };
        Measured { classes: BTreeMap::from([("k|cpu|cpu".to_string(), run)]), ..Measured::default() }
    }

    /// Old runs fade, one run on a busy machine does not move the speed, and a new kernel
    /// version starts with no history: the old one summed everything that ever ran here.
    #[test]
    fn old_runs_fade_and_a_new_version_drops_them() {
        let now = 100 * DAY;
        let rate = |h: &SpeedHistory, v| h.rate("k|cpu|cpu", v, 100.0, now).map(|r| r.ln.exp());
        let mut h = SpeedHistory::default();
        for (day, speed) in [(1, 9.0), (2, 9.0), (90, 2.0), (95, 2.0), (98, 2.0)] {
            h.join(&run(1, speed), day * DAY);
        }
        assert!((rate(&h, 1).unwrap() - 2.0).abs() < 1e-9, "the recent speed");
        h.join(&run(1, 8.0), 99 * DAY);
        assert!((rate(&h, 1).unwrap() - 2.0).abs() < 1e-9, "one run on a busy machine");
        let mut short = SpeedHistory::default();
        for (day, speed) in [(97, 2.0), (98, 2.1), (99, 8.0)] {
            short.join(&run(1, speed), day * DAY);
        }
        assert!(rate(&short, 1).unwrap() < 2.2, "nor the newest one of three");
        assert_eq!(rate(&h, 2), None, "another kernel version has no speed yet");
        h.join(&run(2, 1.0), 99 * DAY);
        assert_eq!(h.classes["k|cpu|cpu"].len(), 1, "the runs of the old version are gone");
        for _ in 0..20 {
            h.join(&run(2, 1.0), now);
        }
        assert_eq!(h.classes["k|cpu|cpu"].len(), KEPT_RUNS);
        // Work far from what was measured has a wider range.
        let sd = |work| h.rate("k|cpu|cpu", 2, work, now).unwrap().sd;
        assert!(sd(10_000.0) > sd(100.0) + 0.5, "{} {}", sd(10_000.0), sd(100.0));
    }

    /// A run writes what it measured at each stage end and again at its end (pxc-82zw): one
    /// record of the run, never one per write, or the runs before it fade and drop out; and memory
    /// alone (attempts that ended for memory) joins the newest run, keeping its speed.
    #[test]
    fn a_run_written_twice_is_one_run_and_memory_alone_joins_the_newest() {
        let mut h = SpeedHistory::default();
        h.join(&run(1, 2.0), DAY);
        let again = |speed| Measured { run: 7, ..run(1, speed) };
        h.join(&again(3.0), 2 * DAY);
        h.join(&again(4.0), 2 * DAY);
        let runs = &h.classes["k|cpu|cpu"];
        assert_eq!(runs.len(), 2, "the first run, and run 7 once");
        assert!((runs[1].held_ms / runs[1].work - 4.0).abs() < 1e-9, "its last write");
        let used = KindUse { memory_ends: 1, ended_per_reserved_milli: 2500, ..KindUse::default() };
        let memory = Measured {
            memory: BTreeMap::from([("k|cpu|cpu".to_string(), (1, used.clone()))]),
            ..Measured::default()
        };
        h.join(&memory, 3 * DAY);
        assert_eq!(h.classes["k|cpu|cpu"].len(), 2, "no run of its own");
        assert_eq!(h.memory_factor("k|cpu|cpu"), Some(2.5));
        assert!((h.classes["k|cpu|cpu"][1].held_ms / h.classes["k|cpu|cpu"][1].work - 4.0).abs() < 1e-9);
        h.join(&memory, 3 * DAY);
        assert_eq!(h.classes["k|cpu|cpu"].len(), 2);
        let mut fresh = SpeedHistory::default();
        fresh.join(&memory, 3 * DAY);
        assert_eq!(fresh.memory_factor("k|cpu|cpu"), Some(2.5), "the first record of a class");
    }

    /// Attempts that ended for memory raise their class only where they are a share of its
    /// attempts (pxc-fftv): one gopro-415 fuse tile of 65 that ended twice at 1.6 times its
    /// reservation raised every tile to the node's budget, and the stage ran one tile at a time.
    /// Committed attempts over their reservations raise it always.
    #[test]
    fn a_few_memory_ends_do_not_raise_their_class() {
        let factor = |attempts, ends, own| {
            let used = KindUse {
                attempts,
                memory_ends: ends,
                ended_per_reserved_milli: 1635,
                own_per_reserved_milli: own,
                ..KindUse::default()
            };
            let mut h = SpeedHistory::default();
            h.join(
                &Measured {
                    classes: BTreeMap::from([(
                        "k|gpu|d".to_string(),
                        ClassRun { version: 1, used, ..ClassRun::default() },
                    )]),
                    ..Measured::default()
                },
                DAY,
            );
            h.memory_factor("k|gpu|d")
        };
        assert_eq!(factor(63, 2, 600), None, "two ends of 65 attempts");
        assert_eq!(factor(63, 2, 1200), Some(1.2), "the committed attempts' own factor");
        assert_eq!(factor(10, 10, 600), Some(1.635), "half the attempts ended for memory");
        assert_eq!(factor(0, 1, 0), Some(1.635), "every attempt ended for memory");
    }
}
