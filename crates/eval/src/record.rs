//! Result records and the report (plans/plan.md §8.6, §8.7 rule 3, §8.9).
//!
//! Each check is passed, failed, or not run; not run is not passed, and finished is not
//! accurate. A measure that has a value but no bar (D23: the MVP measures have none) is
//! `reported`: a fourth state that is never counted as a pass. The report lists every record,
//! the "not run" ones each with its reason.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::manifest::Threshold;

/// The state of a check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum State {
    Passed,
    Failed {
        reason: String,
    },
    NotRun {
        reason: String,
    },
    /// A value with no bar: shown, never a pass.
    Reported,
}

impl State {
    pub fn label(&self) -> &'static str {
        match self {
            State::Passed => "passed",
            State::Failed { .. } => "failed",
            State::NotRun { .. } => "not run",
            State::Reported => "reported (no bar)",
        }
    }

    fn reason(&self) -> &str {
        match self {
            State::Failed { reason } | State::NotRun { reason } => reason,
            State::Passed | State::Reported => "",
        }
    }
}

/// One result record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// `<case>@<fixture>`.
    pub check: String,
    pub fixture: String,
    /// The stage package that owns the measure (`c03`), or `fixture` for the fixture's own
    /// checks.
    pub stage: String,
    pub state: State,
    /// The measured values by name.
    #[serde(default)]
    pub values: BTreeMap<String, f64>,
    /// The thresholds that judged the values, by value id.
    #[serde(default)]
    pub thresholds: BTreeMap<String, Threshold>,
    /// The SHA-256 of the fixture's checksum list, when the fixture opened.
    #[serde(default)]
    pub fixture_hash: Option<String>,
    #[serde(default)]
    pub truth_provenance: Option<String>,
    #[serde(default)]
    pub used_for_tuning: Option<bool>,
    pub evaluator: String,
    /// The processing profile of the run that the record judges (absent: the shipped defaults).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// The runs the record reads, by their folder: the three cold runs of a tier 2R row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runs: Vec<String>,
}

/// A rule of a measure's definition (plans/fv/evaluation.md §8.4), not a tunable threshold: it
/// holds on every fixture and in every profile. A broken rule fails the record; rules that hold
/// alone never make it passed (with no threshold of the manifest it stays `reported`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub value: &'static str,
    pub max: Option<f64>,
    pub min: Option<f64>,
    pub source: &'static str,
}

/// The state of measured values against the thresholds of the manifest: no threshold for any
/// value gives `reported`; a value outside its threshold fails; all inside pass. A threshold of
/// the case whose value the measure did not give (a tile shift with no measured tile) fails: an
/// undefined value never passes.
pub fn judge(
    case: &str,
    values: &BTreeMap<String, f64>,
    thresholds: &BTreeMap<String, Threshold>,
) -> (State, BTreeMap<String, Threshold>) {
    judge_in(case, crate::manifest::DEFAULT_PROFILE, values, thresholds, &[])
}

/// Whether `value` meets the bound of `t` (NaN never does).
pub fn meets(value: f64, max: Option<f64>, min: Option<f64>) -> bool {
    let over = max.is_some_and(|m| value.is_nan() || value > m);
    let under = min.is_some_and(|m| value.is_nan() || value < m);
    !(over || under)
}

/// [`judge`] for a run of `profile` (only the thresholds of that profile judge it, plans/fv/
/// evaluation.md §8.4), with the rules of the measure's definition. The rules are recorded
/// among the thresholds as `rule:<case>.<value>`.
pub fn judge_in(
    case: &str,
    profile: &str,
    values: &BTreeMap<String, f64>,
    thresholds: &BTreeMap<String, Threshold>,
    rules: &[Rule],
) -> (State, BTreeMap<String, Threshold>) {
    let mut used = BTreeMap::new();
    let mut failures = Vec::new();
    let prefix = crate::manifest::threshold_id(case, profile, "");
    for (id, t) in thresholds.iter().filter(|(id, _)| id.starts_with(&prefix)) {
        used.insert(id.clone(), t.clone());
        match values.get(&id[prefix.len()..]) {
            None => failures.push(format!("{id} is not defined ({})", t.source)),
            Some(&value) if !meets(value, t.max, t.min) => {
                failures.push(format!("{id} = {value} outside its threshold ({})", t.source));
            }
            Some(_) => {}
        }
    }
    let mut rules_used = BTreeMap::new();
    for rule in rules {
        let id = format!("rule:{case}.{}", rule.value);
        rules_used.insert(id.clone(), Threshold { max: rule.max, min: rule.min, source: rule.source.into() });
        // A rule applies to a value the measure gave: the measure says what it covers.
        if let Some(&value) = values.get(rule.value)
            && !meets(value, rule.max, rule.min)
        {
            failures.push(format!("{id} = {value} breaks the rule ({})", rule.source));
        }
    }
    let state = if !failures.is_empty() {
        State::Failed { reason: failures.join("; ") }
    } else if used.is_empty() {
        State::Reported
    } else {
        State::Passed
    };
    used.extend(rules_used);
    (state, used)
}

impl Record {
    /// The check as the report shows it: with the profile of its run, when it names one, so
    /// two runs of one scene (at two profiles) read apart.
    pub fn shown(&self) -> String {
        match &self.profile {
            Some(p) => format!("{} ({p})", self.check),
            None => self.check.clone(),
        }
    }
}

/// Writes `results.json` (all records) and `report.md` into `out` (made if missing).
pub fn write(out: &Path, title: &str, records: &[Record]) -> std::io::Result<()> {
    std::fs::create_dir_all(out)?;
    let json = serde_json::to_string_pretty(records).map_err(std::io::Error::other)?;
    std::fs::write(out.join("results.json"), json + "\n")?;
    std::fs::write(out.join("report.md"), report(title, records))
}

/// The report: counts by state, every record, then each "not run" with its reason.
pub fn report(title: &str, records: &[Record]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for r in records {
        *counts.entry(r.state.label()).or_default() += 1;
    }
    let mut s = format!(
        "# {title}\n\nGenerated by `cargo xtask accuracy` ({}); not written by hand.\n\n",
        crate::EVALUATOR_VERSION
    );
    let summary: Vec<_> = counts.iter().map(|(k, v)| format!("{v} {k}")).collect();
    let _ = writeln!(s, "{} checks: {}.\n", records.len(), summary.join(", "));
    s.push_str("| Check | Stage | State | Values | Thresholds | Truth | Tuned | Fixture hash |\n");
    s.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for r in records {
        let values: Vec<_> = r.values.iter().map(|(k, v)| format!("{k} = {v:.6}")).collect();
        let thresholds: Vec<_> = r
            .thresholds
            .iter()
            .map(|(k, t)| {
                let bound = match (t.min, t.max) {
                    (Some(lo), Some(hi)) => format!("{lo} ≤ x ≤ {hi}"),
                    (Some(lo), None) => format!("≥ {lo}"),
                    (None, Some(hi)) => format!("≤ {hi}"),
                    (None, None) => String::new(),
                };
                format!("{k} {bound}")
            })
            .collect();
        let _ = writeln!(
            s,
            "| {} | {} | {} | {} | {} | {} | {} | {} |",
            r.shown(),
            r.stage,
            r.state.label(),
            values.join("; "),
            thresholds.join("; "),
            r.truth_provenance.as_deref().unwrap_or(""),
            r.used_for_tuning.map_or("", |t| if t { "yes" } else { "no" }),
            r.fixture_hash.as_deref().map_or("", |h| &h[..h.len().min(12)]),
        );
    }
    let not_run: Vec<_> = records.iter().filter(|r| matches!(r.state, State::NotRun { .. })).collect();
    let failed: Vec<_> = records.iter().filter(|r| matches!(r.state, State::Failed { .. })).collect();
    for (heading, list) in [("Not run", not_run), ("Failed", failed)] {
        if !list.is_empty() {
            let _ = writeln!(s, "\n## {heading}\n");
            for r in list {
                let _ = writeln!(s, "- `{}`: {}", r.shown(), r.state.reason());
            }
        }
    }
    s
}
