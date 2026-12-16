//! The preflight estimate of a request and "what runs again" (plans/fv/jobs.md §4.12
//! "Preflight", row M1-07; plans/fv/platform.md §5.16): what the job system says before a run,
//! computed by the planner and the cache rules of a run (the engine plans the request on a dry
//! project; nothing here computes a value of its own). A value that is not known is
//! [`Amount::NotKnown`], never 0 (`plans/plan.md` §3.5).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A number of the estimate: exact, a range with the reason it is one, or not known with the
/// reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Amount {
    Exact {
        value: u64,
    },
    /// Between `low` and `high`: a value that needs an earlier stage's result.
    Range {
        low: u64,
        high: u64,
        reason: String,
    },
    NotKnown {
        reason: String,
    },
}

impl Amount {
    pub fn exact(value: u64) -> Self {
        Self::Exact { value }
    }

    pub fn not_known(reason: impl Into<String>) -> Self {
        Self::NotKnown { reason: reason.into() }
    }

    /// The bounds, when known.
    pub fn bounds(&self) -> Option<(u64, u64)> {
        match self {
            Self::Exact { value } => Some((*value, *value)),
            Self::Range { low, high, .. } => Some((*low, *high)),
            Self::NotKnown { .. } => None,
        }
    }

    /// The sum of two amounts: not known when either is (with its reason), a range when either
    /// is one.
    pub fn plus(&self, other: &Amount) -> Amount {
        match (self, other) {
            (Self::NotKnown { reason }, _) | (_, Self::NotKnown { reason }) => {
                Self::not_known(reason.clone())
            }
            (Self::Exact { value: a }, Self::Exact { value: b }) => Self::exact(a.saturating_add(*b)),
            (a, b) => {
                let ((la, ha), (lb, hb)) = (a.bounds().unwrap_or_default(), b.bounds().unwrap_or_default());
                let reason = [a, b]
                    .iter()
                    .find_map(|x| match x {
                        Self::Range { reason, .. } => Some(reason.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                Self::Range { low: la.saturating_add(lb), high: ha.saturating_add(hb), reason }
            }
        }
    }

    /// The text of the amount for a person: `12`, `10 to 14 (reason)`, `not known (reason)`.
    pub fn text(&self, unit: impl Fn(u64) -> String) -> String {
        match self {
            Self::Exact { value } => unit(*value),
            Self::Range { low, high, reason } => format!("{} to {} ({reason})", unit(*low), unit(*high)),
            Self::NotKnown { reason } => format!("not known ({reason})"),
        }
    }
}

/// What the next run does with one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepPlan {
    /// A checked earlier result with the same stage key: no task runs.
    Reused,
    /// Planned: its tasks are counted (hits and tasks to run).
    Planned,
    /// Planned only when an earlier step has its result: its tasks are a range or not known.
    AfterEarlier,
    /// It made no plan (a switched-off step, a stage that ends with no valid solution, ...).
    None,
}

/// The estimate of one step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepEstimate {
    /// The step id and its stage package (`c05`).
    pub step: String,
    pub stage: String,
    pub plan: StepPlan,
    /// Why: the reused result's job and step, the earlier step it waits for, or the step's end.
    #[serde(default)]
    pub reason: Option<String>,
    /// The tasks of the step: all of them, the checked cache hits among them (they need only
    /// their checks), and those that run.
    pub tasks: Amount,
    pub hits: u64,
    pub runs: Amount,
    /// The tasks that run, by id, when the plan names them ("what runs again").
    #[serde(default)]
    pub run_tasks: Vec<String>,
    /// The tasks whose key depends on a result of this job that does not exist yet: no hit is
    /// promised for them.
    #[serde(default)]
    pub undecided: u64,
    /// What changed since the earlier job's step, for "what runs again": `reads <step>`, a
    /// setting with its old and new value, the kinds of its tasks.
    #[serde(default)]
    pub changed: Vec<String>,
    /// The time of the tasks that run, from measured speeds (ms of the step's wall time).
    pub time_ms: Amount,
    /// Bytes the tasks that run publish into the store.
    pub written_bytes: Amount,
    /// Where its tasks run (`gpu (<device>)`, `cpu`, or both): from the plan's variants.
    #[serde(default)]
    pub runs_on: Option<String>,
}

/// The additional use of one storage root (one file system: the roots on it added together).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageEstimate {
    /// The roots on this file system (`project`, `scratch`, `export <step>`), with their paths.
    pub roots: Vec<String>,
    pub additional_bytes: Amount,
    /// Free bytes now, when the system tells.
    #[serde(default)]
    pub free_bytes: Option<u64>,
    /// Two roots whose relation is not known are listed apart, with this note.
    #[serde(default)]
    pub note: Option<String>,
}

/// The resources of one task class (a task kind and its first variant) against one node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskClassEstimate {
    /// `<kind> (<variant profile>)`.
    pub class: String,
    pub tasks: u64,
    pub cpu: u32,
    pub memory_bytes: u64,
    pub gpu_memory_bytes: u64,
    pub scratch_bytes: u64,
    /// The full budget of the node, for the same resources.
    pub node_cpu: u32,
    pub node_memory_bytes: u64,
    pub node_gpu_memory_bytes: u64,
    /// The task class fits no node budget with any of its variants.
    pub shortfall: bool,
}

/// The preflight estimate of a request (`estimate`), or what runs again (`runs_again`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EstimateReport {
    pub steps: Vec<StepEstimate>,
    /// All tasks, the hits, and those that run.
    pub tasks: Option<Amount>,
    pub runs: Option<Amount>,
    pub hits: u64,
    /// The time of the whole request, from the model of the time left (plans/fv/jobs.md §4.7):
    /// what the meter of the run reads at its start, with the same range and words. The
    /// steps' `time_ms` price their planned tasks at the measured speeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<RunTime>,
    /// Runner processes that must start, and one measured cold start for each (ms in all).
    pub runner_starts: u64,
    pub cold_start_ms: Option<Amount>,
    pub storage: Vec<StorageEstimate>,
    pub classes: Vec<TaskClassEstimate>,
    /// Capabilities the request needs that are missing (an absent named GPU, ...).
    #[serde(default)]
    pub missing: Vec<String>,
    /// Known shortfalls of the work that must run: the start is refused.
    #[serde(default)]
    pub shortfalls: Vec<String>,
    /// What the user can do about a shortfall: only options this build implements.
    #[serde(default)]
    pub options: Vec<String>,
    /// Warnings (a stage that runs CPU kernels where a GPU kernel exists, ...).
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Counts of the request by stage package, for the tests and the report.
    #[serde(default)]
    pub counts: BTreeMap<String, u64>,
}

impl EstimateReport {
    /// One line for a dialog or the CLI's text: tasks, time, and the disk space of the first
    /// root ("not known" where it is not).
    pub fn line(&self) -> String {
        let n =
            |a: &Option<Amount>| a.as_ref().map_or("not known".to_string(), |a| a.text(|v| v.to_string()));
        let time = self.time.as_ref().map_or("not known".to_string(), RunTime::left_text);
        let disk = self.storage.first().map_or("not known".to_string(), |s| {
            s.additional_bytes.text(|b| format!("{:.1} GB", b as f64 / 1e9))
        });
        let mut line =
            format!("{} tasks to run ({} hits), time {time}, disk {disk}", n(&self.runs), self.hits);
        if !self.shortfalls.is_empty() {
            line.push_str(&format!("; cannot start: {}", self.shortfalls.join("; ")));
        }
        line
    }
}

/// A time in ms as a range: the real value lies inside it in about 8 of 10 runs, and `likely_ms`
/// is its middle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSpan {
    pub low_ms: u64,
    pub likely_ms: u64,
    pub high_ms: u64,
}

impl TimeSpan {
    /// The same range `ms` later or earlier on the clock: the total from the time left.
    fn after(self, ms: u64) -> Self {
        Self {
            low_ms: self.low_ms.saturating_add(ms),
            likely_ms: self.likely_ms.saturating_add(ms),
            high_ms: self.high_ms.saturating_add(ms),
        }
    }

    /// The unit and the step of its ends, by the size of the high one: no digit that the
    /// estimate does not have.
    fn grain(&self) -> Grain {
        match self.high_ms {
            0..120_000 => Grain { unit: "s", unit_ms: 1_000, step_ms: 5_000 },
            120_000..1_200_000 => Grain { unit: "min", unit_ms: 60_000, step_ms: 30_000 },
            1_200_000..7_200_000 => Grain { unit: "min", unit_ms: 60_000, step_ms: 300_000 },
            _ => Grain { unit: "h", unit_ms: 3_600_000, step_ms: 1_800_000 },
        }
    }

    /// `40 to 70 min`, or `about 5 min` where both ends round to the same.
    pub fn text(&self) -> String {
        let g = self.grain();
        let (low, high) = (self.low_ms / g.step_ms, self.high_ms.div_ceil(g.step_ms).max(1));
        if low + 1 >= high {
            format!("about {} {}", g.number(high), g.unit)
        } else {
            format!("{} to {} {}", g.number(low), g.number(high), g.unit)
        }
    }

    /// `at least 40 min`.
    fn at_least(&self) -> String {
        let g = Self { high_ms: self.low_ms, ..*self }.grain();
        format!("at least {} {}", g.number((self.low_ms / g.step_ms).max(1)), g.unit)
    }
}

/// The unit of a shown time, and the step that its numbers are rounded to.
struct Grain {
    unit: &'static str,
    unit_ms: u64,
    step_ms: u64,
}

impl Grain {
    fn number(&self, steps: u64) -> String {
        let v = (steps * self.step_ms) as f64 / self.unit_ms as f64;
        if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v:.1}") }
    }
}

/// A time used in minutes and seconds (`12:05`), from an hour on with the hours (`1:02:05`).
pub fn clock(ms: u64) -> String {
    let s = ms / 1000;
    match s / 3600 {
        0 => format!("{}:{:02}", s / 60, s % 60),
        h => format!("{h}:{:02}:{:02}", s / 60 % 60, s % 60),
    }
}

/// The time of the running step of a run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTime {
    /// The step for a person (`Depth maps`), and its place among the steps of the run, from 1.
    pub title: String,
    pub number: u64,
    pub of: u64,
    pub used_ms: u64,
    /// Absent: not known yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<TimeSpan>,
}

impl StepTime {
    /// `Depth maps, step 5 of 10`.
    pub fn name(&self) -> String {
        format!("{}, step {} of {}", self.title, self.number, self.of)
    }

    /// `Depth maps, step 5 of 10: 1 to 2 min left`.
    pub fn text(&self) -> String {
        let left = self.left.map_or("time left not known yet".to_string(), |l| format!("{} left", l.text()));
        format!("{}: {left}", self.name())
    }
}

/// The time of a run that is under way (plans/fv/jobs.md §4.7, the time left): all the steps of
/// the request together, also those that are not planned yet. An estimate, not a promise: a
/// range that narrows, and that may go up and then says why. The time of the running step
/// stands apart, under its own name.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunTime {
    /// The time since the run started.
    pub used_ms: u64,
    /// The time left of the whole run; absent: nothing is known yet. With steps in `not_known`
    /// it is the time of the others: the run takes at least that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<TimeSpan>,
    /// The steps with no basis for a time yet.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_known: Vec<String>,
    /// The time used as a share of the expected total, in thousandths: it never goes down.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_permille: Option<u32>,
    /// The step that runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<StepTime>,
    /// The step with the most of the time left, where one has much of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longest: Option<String>,
    /// Why the expected total changed lately (`more tie points than expected`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed: Option<String>,
}

impl RunTime {
    /// The same estimate `ms` later: that much more is used and less is left.
    pub fn later(&self, ms: u64) -> Self {
        let mut t = self.clone();
        let less = |s: &mut TimeSpan| {
            s.low_ms = s.low_ms.saturating_sub(ms);
            s.likely_ms = s.likely_ms.saturating_sub(ms);
            s.high_ms = s.high_ms.saturating_sub(ms);
        };
        t.used_ms += ms;
        t.left.iter_mut().for_each(less);
        if let Some(step) = &mut t.step {
            step.used_ms += ms;
            step.left.iter_mut().for_each(less);
        }
        t
    }

    fn span_text(&self, span: Option<TimeSpan>) -> String {
        match span {
            None => "not known yet".into(),
            Some(s) if self.not_known.is_empty() => s.text(),
            Some(s) => format!("{}, {} not known yet", s.at_least(), self.not_known.join(" and ")),
        }
    }

    /// The time left of the whole run: `40 to 70 min`, `at least 40 min, Surface not known
    /// yet`, `not known yet`.
    pub fn left_text(&self) -> String {
        self.span_text(self.left)
    }

    /// The expected time of the whole run from its start to its end, as [`Self::left_text`].
    pub fn total_text(&self) -> String {
        self.span_text(self.left.map(|l| l.after(self.used_ms)))
    }

    /// One line for a terminal: the whole run first, then the running step under its name:
    /// `whole run: 10:00 used, 40 to 70 min left, 50 to 80 min in all; Depth maps, step 5 of 10:
    /// 1 to 2 min left`.
    pub fn line(&self) -> String {
        let mut line = format!("whole run: {} used, {} left", clock(self.used_ms), self.left_text());
        if self.left.is_some() {
            line.push_str(&format!(", {} in all", self.total_text()));
        }
        for part in self.notes().into_iter().chain(self.step.as_ref().map(StepTime::text)) {
            line.push_str("; ");
            line.push_str(&part);
        }
        line
    }

    /// What stands beside the time left: the step that takes most of it, and why the total
    /// changed.
    pub fn notes(&self) -> Vec<String> {
        let longest = self.longest.as_ref().map(|s| format!("most of it: {s}"));
        let changed = self.changed.as_ref().map(|c| format!("changed: {c}"));
        longest.into_iter().chain(changed).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text holds no digit that the range does not have, and a step with no basis is
    /// named, never left out of the total in silence.
    #[test]
    fn the_whole_run_is_shown_as_a_range() {
        let span = |low: u64, high: u64| TimeSpan {
            low_ms: low * 1000,
            likely_ms: (low + high) * 500,
            high_ms: high * 1000,
        };
        assert_eq!(span(21, 38).text(), "20 to 40 s");
        assert_eq!(span(41, 44).text(), "about 45 s");
        assert_eq!(span(170, 400).text(), "2.5 to 7 min");
        assert_eq!(span(2430, 4150).text(), "40 to 70 min");
        assert_eq!(span(7300, 14_000).text(), "2 to 4 h");
        let mut t = RunTime { used_ms: 600_000, left: Some(span(2430, 4150)), ..RunTime::default() };
        assert_eq!((t.left_text().as_str(), t.total_text().as_str()), ("40 to 70 min", "50 to 80 min"));
        t.not_known = vec!["Surface".into()];
        assert_eq!(t.left_text(), "at least 40 min, Surface not known yet");
        assert_eq!(RunTime::default().left_text(), "not known yet");
    }
}
