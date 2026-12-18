//! `cargo xtask memory-report --data-dir <dir> --budget-gib <g>` (pxc-76jb; plans/fv/jobs.md §4.7:
//! the reservation of a task holds its peak working set; §4.13 "Smallest workstation"): after a
//! run made with `PARALLAXCRAFT_DATA_DIR=<dir>` (a new folder, so its speed history holds that run
//! only) and `PARALLAXCRAFT_MEMORY_GIB=<g>`, one row per task class: the largest reservation
//! declared, the largest peak of a runner during one task, the task's own peak against its
//! reservation, and a fail where a task used more than it declared or its runner more than the
//! budget. The rows name the under-declared kinds for their stage beads.
//!
//! `--run phone-28 --out <dir>` makes that run first (pxc-6jb2, the standing check of the
//! out-of-core rule, plans/plan.md §3.1 item 7): the `phone-28` workflow of `cargo xtask speed`
//! from a new project with a new data folder at `<g>` GiB, a budget scaled to the set so that the
//! stages must cut their tasks to it. A stage that stops sizing its tasks to the node pauses the
//! run with a shortfall, or shows a class over its reservation or the budget: both fail.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// One task class of the run.
#[derive(Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) class: String,
    pub(crate) attempts: u64,
    pub(crate) reserved: u64,
    pub(crate) peak: u64,
    /// The task's own peak over its reservation, in thousandths (0: not measured).
    pub(crate) own_milli: u64,
}

impl Row {
    /// Why the class fails at `budget` bytes, if it does.
    pub(crate) fn fail(&self, budget: u64) -> Option<String> {
        let mib = |b: u64| b >> 20;
        if self.peak > budget {
            Some(format!("a runner peaked at {} MiB, over the budget of {} MiB", mib(self.peak), mib(budget)))
        } else if self.own_milli > 1000 {
            Some(format!("a task used {:.2} times its reservation", self.own_milli as f64 / 1000.0))
        } else {
            None
        }
    }
}

/// The rows of the speed history `text` (`speeds.toml`): each class's largest values over its
/// kept runs.
pub(crate) fn rows(text: &str) -> Result<Vec<Row>, String> {
    let history: toml::Table = toml::from_str(text).map_err(|e| format!("the speed history: {e}"))?;
    let Some(classes) = history.get("classes").and_then(toml::Value::as_table) else { return Ok(Vec::new()) };
    let number = |used: &toml::Table, key: &str| {
        used.get(key).and_then(toml::Value::as_integer).and_then(|n| u64::try_from(n).ok()).unwrap_or(0)
    };
    let mut rows = Vec::new();
    for (class, runs) in classes {
        let mut row = Row { class: class.clone(), attempts: 0, reserved: 0, peak: 0, own_milli: 0 };
        for used in runs.as_array().into_iter().flatten().filter_map(|r| r.get("used")?.as_table()) {
            row.attempts += number(used, "attempts");
            row.reserved = row.reserved.max(number(used, "reserved_memory_bytes"));
            row.peak = row.peak.max(number(used, "peak_memory_bytes"));
            row.own_milli = row
                .own_milli
                .max(number(used, "own_per_reserved_milli"))
                .max(number(used, "ended_per_reserved_milli"));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// The report of the run whose data folder is `data_dir`, at `budget` bytes; with whether any
/// class failed.
pub fn run(data_dir: &Path, budget: u64) -> Result<(String, bool), String> {
    let path = data_dir.join("workstation").join("speeds.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let rows = rows(&text)?;
    let mib = |b: u64| b >> 20;
    let mut out = format!(
        "memory report at a budget of {} MiB\n\n| class | attempts | reserved MiB | runner peak MiB | own / reserved | verdict |\n| --- | --- | --- | --- | --- | --- |\n",
        mib(budget)
    );
    let mut failed = false;
    for r in &rows {
        let verdict = r.fail(budget).map_or("ok".to_string(), |why| format!("FAIL: {why}"));
        failed |= verdict != "ok";
        let own =
            if r.own_milli == 0 { "-".to_string() } else { format!("{:.2}", r.own_milli as f64 / 1000.0) };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {own} | {verdict} |",
            r.class,
            r.attempts,
            mib(r.reserved),
            mib(r.peak)
        );
    }
    Ok((out, failed))
}

/// The run of the standing check: the `phone-28` workflow at `depth_size` from a new project in
/// `out` with the CLI `cli` (none: built in release), its data folder `out/data` new and the
/// node's memory setting at `budget` bytes; then [`run`] on that folder. A run that did not end
/// `ok` or `partial` (a shortfall pauses it) fails with its reasons before the rows.
pub fn run_phone_28(
    repo: &Path,
    cli: Option<PathBuf>,
    out: &Path,
    budget: u64,
    depth_size: &str,
) -> Result<(String, bool), String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let cli = match cli {
        Some(cli) => cli,
        None => crate::speed::build_cli(repo)?,
    };
    let data = out.join("data");
    if data.exists() {
        std::fs::remove_dir_all(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    }
    let options = crate::speed::Options {
        repo: repo.to_path_buf(),
        fixture: "phone-28".into(),
        out: out.to_path_buf(),
        cli: Some(cli.clone()),
        depth_size: depth_size.into(),
        baseline: None,
        record_baseline: false,
        cold_only: true,
        until: None,
    };
    let gib = budget as f64 / f64::from(1u32 << 30);
    let env = [
        ("PARALLAXCRAFT_DATA_DIR", data.display().to_string()),
        ("PARALLAXCRAFT_MEMORY_GIB", gib.to_string()),
    ];
    let ran = crate::speed::run_once_with_env(&options, &cli, "memory", &env);
    let (rows, failed) = match run(&data, budget) {
        Ok(report) => report,
        // A run that ended before any task reported has no history: its own error says why.
        Err(e) if ran.is_err() => (format!("no report: {e}\n"), true),
        Err(e) => return Err(e),
    };
    match ran {
        Ok(_) => Ok((rows, failed)),
        Err(e) => Ok((format!("FAIL: the phone-28 run at {gib} GiB: {e}\n\n{rows}"), true)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A class that used more than it reserved, or whose runner passed the budget, fails; one
    /// within both passes (catches a report that lists the numbers and judges none).
    #[test]
    fn under_declared_and_over_budget_classes_fail() {
        let text = r#"
[[classes."c03.orient|cpu|cpu"]]
at = 1
version = 1
work = 1.0
held_ms = 1.0
[classes."c03.orient|cpu|cpu".used]
attempts = 1
peak_memory_bytes = 6442450944
own_per_reserved_milli = 11500
reserved_memory_bytes = 536870912

[[classes."c01.read|cpu|cpu"]]
at = 1
version = 1
work = 1.0
held_ms = 1.0
[classes."c01.read|cpu|cpu".used]
attempts = 28
peak_memory_bytes = 104857600
own_per_reserved_milli = 600
reserved_memory_bytes = 134217728
"#;
        let rows = rows(text).unwrap();
        let budget = 12 << 30;
        let verdicts: Vec<(&str, bool)> =
            rows.iter().map(|r| (r.class.as_str(), r.fail(budget).is_some())).collect();
        assert_eq!(verdicts, [("c01.read|cpu|cpu", false), ("c03.orient|cpu|cpu", true)]);
        assert!(rows[1].fail(4 << 30).unwrap().contains("over the budget"));
    }
}
