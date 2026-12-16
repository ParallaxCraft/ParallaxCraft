//! `cargo xtask bench` (plans/fv/platform.md §3.10 rules 7 and 8; tier 1 of plans/plan.md §8.6):
//! the fixed micro-benchmarks of the hot kernels and a fixed small stage workload on a synthetic
//! scene, repeated, recorded with the host load and the other users of the GPU, and compared
//! with this machine's recorded baseline and its spread.
//!
//! - **Kernels.** Each is an `#[ignore]`d release test that prints `BENCH {json}` lines: `id`,
//!   `value` (its best round), `unit`, and where it has them `cpu` (the thread's CPU time in the
//!   same unit) and `warmup_ms` (a GPU kernel's device opening and first pass, apart from the
//!   work). The tests are built once, then each runs `--reps` times as its own process.
//! - **Stages.** The release CLI runs the speed workflow (C1 to C13, depth maps at 1/8) on the
//!   photos of `synthetic-aerial` from a new project and an empty scratch cache, `--reps` times;
//!   each stage's wall and CPU time are rows (`stage.<step>`), its runner start-up apart.
//!
//! **Repetition.** Every sample is a new process: the variation between processes (memory
//! layout, address randomisation) is larger than the one between rounds inside one, so that is
//! the level that is repeated (Kalibera and Jones 2013). Each process gets another environment
//! size (`PARALLAXCRAFT_BENCH_PAD`), which moves the stack: a measurement bias that would stay
//! fixed otherwise (Mytkowicz et al. 2009). A row keeps all its samples; it is reported by its
//! median.
//!
//! **Load.** The 1-minute load is read before and after each row; one above the core count makes
//! the row's wall times upper bounds. A GPU row reads the other compute users of the GPU
//! (`nvidia-smi`; "not known" where the platform cannot tell); one or more makes it an upper
//! bound too. An upper bound is never compared by its wall time: a row with CPU samples on both
//! sides is compared by those, else it gives no verdict.
//!
//! **Verdict.** A row is compared with the baseline row of the same id and unit on the same
//! host. Slower: its median above the baseline median by more than the margin (10 %) and above
//! every baseline sample (the measured spread; the run under test never widens it). The baseline
//! (`<out>/baseline-bench.json`) is written only on request (`--record-baseline`), with a reason
//! when it replaces another: it does not move after each passing run. It stays on the machine.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::speed;

/// The version of the bench record's format.
const BENCH_FORMAT: u64 = 1;

/// A slowdown past this, in percent, and past the spread is marked (rule 8: Proposal 10 %).
pub const MARGIN_PERCENT: f64 = 10.0;

/// One kernel benchmark: an `#[ignore]`d test of a package's test target.
struct Kernel {
    package: &'static str,
    target: &'static str,
    test: &'static str,
    gpu: bool,
}

/// The fixed kernels.
const KERNELS: &[Kernel] = &[
    Kernel { package: "parallaxcraft-match", target: "it", test: "blocked_search_speed", gpu: false },
    Kernel { package: "parallaxcraft-gpu", target: "it", test: "reduce2_bench", gpu: true },
];

/// The synthetic scene of the stage workload.
const STAGE_FIXTURE: &str = "synthetic-aerial";

pub struct Options {
    pub repo: PathBuf,
    pub out: PathBuf,
    /// Processes per row.
    pub reps: usize,
    /// Only the kernels, or only the stages.
    pub only: Option<String>,
    pub record_baseline: Option<String>,
}

/// One row: a benchmark's samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub id: String,
    pub unit: String,
    pub samples: Vec<f64>,
    /// The CPU time of each sample in the same unit, where measured.
    pub cpu: Vec<f64>,
    /// Warm-up (device opening, first pipelines, runner start-up), milliseconds per sample.
    pub warmup_ms: Vec<f64>,
    /// Why the wall times are upper bounds; empty: they are not.
    pub upper_bound: Vec<String>,
    /// The other users of the GPU at the row's start, for a GPU row: a count or "not known".
    pub gpu_users: Option<String>,
}

impl Row {
    fn new(id: &str, unit: &str) -> Self {
        Row {
            id: id.into(),
            unit: unit.into(),
            samples: Vec::new(),
            cpu: Vec::new(),
            warmup_ms: Vec::new(),
            upper_bound: Vec::new(),
            gpu_users: None,
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "id": self.id, "unit": self.unit, "samples": self.samples, "cpu": self.cpu,
            "warmup_ms": self.warmup_ms, "upper_bound": self.upper_bound, "gpu_users": self.gpu_users,
        })
    }

    fn of_json(v: &Value) -> Option<Self> {
        let nums = |k: &str| -> Vec<f64> {
            v[k].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()
        };
        Some(Row {
            id: v["id"].as_str()?.into(),
            unit: v["unit"].as_str()?.into(),
            samples: nums("samples"),
            cpu: nums("cpu"),
            warmup_ms: nums("warmup_ms"),
            upper_bound: v["upper_bound"]
                .as_array()
                .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            gpu_users: v["gpu_users"].as_str().map(str::to_string),
        })
    }
}

fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    Some(if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 })
}

/// The verdict of `row` against its baseline row (rule 8).
pub fn verdict(row: &Row, base: Option<&Row>) -> String {
    let Some(base) = base else { return "no baseline".into() };
    if base.unit != row.unit {
        return "not comparable: another unit".into();
    }
    // Wall times under load are upper bounds: only the CPU times can be compared then.
    let bounded = !row.upper_bound.is_empty() || !base.upper_bound.is_empty();
    let (now, then, what) = if bounded {
        if row.cpu.is_empty() || base.cpu.is_empty() {
            return format!("upper bound ({}): not compared", row.upper_bound.join(", "));
        }
        (&row.cpu, &base.cpu, "cpu ")
    } else {
        (&row.samples, &base.samples, "")
    };
    let (Some(now_m), Some(then_m)) = (median(now), median(then)) else { return "no samples".into() };
    let top = then.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let change = (now_m / then_m.max(f64::MIN_POSITIVE) - 1.0) * 100.0;
    let slower = change > MARGIN_PERCENT && now_m > top;
    format!("{what}{change:+.1} %{}", if slower { " SLOWER" } else { "" })
}

/// The 1-minute load average, where the platform gives it.
fn load() -> Option<f64> {
    crate::speed::load_1m()
}

fn cores() -> f64 {
    std::thread::available_parallelism().map_or(1.0, |n| n.get() as f64)
}

/// The other compute users of the GPU, by `nvidia-smi`; "not known" where it cannot tell.
fn gpu_users() -> String {
    let out = Command::new("nvidia-smi").args(["--query-compute-apps=pid", "--format=csv,noheader"]).output();
    match out {
        Ok(o) if o.status.success() => {
            String::from_utf8_lossy(&o.stdout).lines().filter(|l| !l.trim().is_empty()).count().to_string()
        }
        _ => "not known".into(),
    }
}

/// Marks `row` an upper bound for a load above the core count (`load` before or after).
fn mark_load(row: &mut Row, load: Option<f64>) {
    if let Some(l) = load
        && l > cores()
    {
        let why = format!("load {l:.1} above {} cores", cores());
        if !row.upper_bound.contains(&why) {
            row.upper_bound.push(why);
        }
    }
}

fn target_dir(repo: &Path) -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| repo.join("target"), PathBuf::from)
}

/// Builds a kernel's test target in release and gives its executable.
fn build_test(repo: &Path, k: &Kernel) -> Result<PathBuf, String> {
    let out = Command::new("cargo")
        .current_dir(repo)
        .args(["test", "--release", "--locked", "--no-run", "--message-format=json", "-p", k.package])
        .args(["--test", k.target])
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo test --no-run: {e}"))?;
    if !out.status.success() {
        return Err(format!("cargo test --no-run -p {}: {}", k.package, out.status));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["reason"] == "compiler-artifact" && v["target"]["name"] == k.target)
        .filter(|v| v["package_id"].as_str().is_some_and(|p| p.contains(k.package)))
        .find_map(|v| v["executable"].as_str().map(PathBuf::from))
        .ok_or_else(|| format!("no test executable of {} --test {}", k.package, k.target))
}

/// The `BENCH` lines of a test's output (libtest may print `test <name> ... ` before it on the
/// same line).
fn bench_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|l| l.find("BENCH ").map(|i| &l[i + "BENCH ".len()..]))
        .filter_map(|j| serde_json::from_str(j).ok())
        .collect()
}

fn pad(rep: usize) -> String {
    "x".repeat(rep * 64 + 1)
}

fn kernels(o: &Options, rows: &mut BTreeMap<String, Row>) -> Result<(), String> {
    for k in KERNELS {
        let exe = build_test(&o.repo, k)?;
        let users = k.gpu.then(gpu_users);
        for rep in 0..o.reps {
            let before = load();
            eprintln!("bench: {} {} ({} of {})", k.package, k.test, rep + 1, o.reps);
            // ubs:ignore[rust.security.command-executable] The program is the test executable that cargo just built for a fixed kernel of KERNELS, never user input.
            let out = Command::new(&exe)
                .current_dir(o.repo.join("crates").join(k.package.trim_start_matches("parallaxcraft-")))
                .env("PARALLAXCRAFT_BENCH_PAD", pad(rep))
                .args([k.test, "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
                .output()
                .map_err(|e| format!("{}: {e}", exe.display()))?;
            if !out.status.success() {
                return Err(format!(
                    "{} {} failed: {}\n{}",
                    k.package,
                    k.test,
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            let after = load();
            for line in bench_lines(&String::from_utf8_lossy(&out.stdout)) {
                let (Some(id), Some(value), Some(unit)) =
                    (line["id"].as_str(), line["value"].as_f64(), line["unit"].as_str())
                else {
                    continue;
                };
                let row = rows.entry(id.to_string()).or_insert_with(|| Row::new(id, unit));
                row.samples.push(value);
                if let Some(c) = line["cpu"].as_f64() {
                    row.cpu.push(c);
                }
                if let Some(w) = line["warmup_ms"].as_f64() {
                    row.warmup_ms.push(w);
                }
                mark_load(row, before);
                mark_load(row, after);
                if let Some(users) = &users {
                    row.gpu_users = Some(users.clone());
                    let why = format!("{users} other GPU users");
                    if users != "0" && users != "not known" && !row.upper_bound.contains(&why) {
                        row.upper_bound.push(why);
                    }
                }
            }
        }
    }
    Ok(())
}

fn stages(o: &Options, rows: &mut BTreeMap<String, Row>) -> Result<(), String> {
    let cli = speed::build_cli(&o.repo)?;
    for rep in 0..o.reps {
        let before = load();
        let options = speed::Options {
            repo: o.repo.clone(),
            fixture: STAGE_FIXTURE.into(),
            out: o.out.join("stages"),
            cli: Some(cli.clone()),
            depth_size: "1/8".into(),
            baseline: None,
            record_baseline: false,
            cold_only: true,
            until: None,
        };
        // The pad varies the environment size of each run (see the module text).
        let record =
            speed::run_once_with_env(&options, &cli, "cold", &[("PARALLAXCRAFT_BENCH_PAD", pad(rep))])?;
        let after = load();
        let mut whole = Row::new("stage.whole", "s");
        whole.samples.push(record.total_ms as f64 / 1e3);
        for r in record.rows.iter().filter(|r| r.speed.cache.computed()) {
            let id = format!("stage.{}", r.step);
            let row = rows.entry(id.clone()).or_insert_with(|| Row::new(&id, "s"));
            row.samples.push(r.speed.wall_ms as f64 / 1e3);
            if let Some(cpu) = r.speed.cpu_ms {
                row.cpu.push(cpu as f64 / 1e3);
            }
            row.warmup_ms.push(r.speed.startup_ms.unwrap_or(0) as f64);
            mark_load(row, before);
            mark_load(row, after);
        }
        let row = rows.entry(whole.id.clone()).or_insert_with(|| Row::new("stage.whole", "s"));
        row.samples.extend(whole.samples);
        mark_load(row, before);
        mark_load(row, after);
    }
    let _ = std::fs::remove_dir_all(o.out.join("stages"));
    Ok(())
}

fn record_of(rows: &BTreeMap<String, Row>, reason: Option<&str>) -> Value {
    let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    json!({
        "format": BENCH_FORMAT,
        "host": speed::host(),
        "build": format!("{} release", env!("CARGO_PKG_VERSION")),
        "started": started,
        "reason": reason,
        "rows": rows.values().map(Row::to_json).collect::<Vec<_>>(),
    })
}

fn rows_of(record: &Value) -> BTreeMap<String, Row> {
    record["rows"]
        .as_array()
        .map(|a| a.iter().filter_map(Row::of_json).map(|r| (r.id.clone(), r)).collect())
        .unwrap_or_default()
}

/// The table of a run against the baseline.
pub fn table(rows: &BTreeMap<String, Row>, base: &BTreeMap<String, Row>) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<28} {:>12} {:>12} {:>10} {:<8} {:<32}",
        "bench", "median", "cpu", "warm-up ms", "unit", "against baseline"
    );
    for row in rows.values() {
        let m = median(&row.samples).map_or("-".into(), |m| format!("{m:.4}"));
        let c = median(&row.cpu).map_or("-".into(), |m| format!("{m:.4}"));
        let w = median(&row.warmup_ms).map_or("-".into(), |m| format!("{m:.0}"));
        let _ = writeln!(
            out,
            "{:<28} {:>12} {:>12} {:>10} {:<8} {:<32}",
            row.id,
            m,
            c,
            w,
            row.unit,
            verdict(row, base.get(&row.id))
        );
    }
    out
}

/// Runs the task; gives the records it wrote.
pub fn run(o: &Options) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let mut rows = BTreeMap::new();
    if o.only.as_deref() != Some("stages") {
        kernels(o, &mut rows)?;
    }
    if o.only.as_deref() != Some("kernels") {
        stages(o, &mut rows)?;
    }
    let baseline_path = o.out.join("baseline-bench.json");
    let base_record: Option<Value> =
        std::fs::read_to_string(&baseline_path).ok().and_then(|t| serde_json::from_str(&t).ok());
    // Only a baseline of this host is comparable.
    let host = speed::host();
    let base = base_record
        .as_ref()
        .filter(|b| b["host"]["name"].as_str() == host.get("name").map(String::as_str))
        .map(rows_of)
        .unwrap_or_default();
    let record = record_of(&rows, None);
    let path = o.out.join("bench.json");
    let text = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    println!(
        "\nbench on {} ({} cores, {} samples per row; target dir {}):",
        host.get("name").map_or("?", String::as_str),
        host.get("cores").map_or("?", String::as_str),
        o.reps,
        target_dir(&o.repo).display()
    );
    print!("{}", table(&rows, &base));
    let mut written = vec![path];
    if let Some(reason) = &o.record_baseline {
        let text =
            serde_json::to_string_pretty(&record_of(&rows, Some(reason))).map_err(|e| e.to_string())?;
        std::fs::write(&baseline_path, text).map_err(|e| format!("{}: {e}", baseline_path.display()))?;
        println!("bench: baseline written: {}", baseline_path.display());
        written.push(baseline_path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(samples: &[f64], cpu: &[f64]) -> Row {
        Row { samples: samples.to_vec(), cpu: cpu.to_vec(), ..Row::new("k", "ms") }
    }

    /// A `BENCH` line is found after libtest's `test <name> ... ` on the same line (catches
    /// kernel rows that silently go missing).
    #[test]
    fn bench_lines_follow_the_test_name() {
        let out = "running 1 test\ntest x ... BENCH {\"id\":\"k\",\"value\":1.5,\"unit\":\"ms\"}\nok\n";
        let lines = bench_lines(out);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0]["id"], "k");
    }

    /// A row taken with a load above the core count is an upper bound: never compared by its
    /// wall time (a false slowdown otherwise), by its CPU time where both sides have it.
    /// Unloaded, a slowdown counts only past the margin and the baseline's spread.
    #[test]
    fn an_upper_bound_is_never_compared_by_its_wall_time() {
        let base = row(&[10.0, 10.5, 11.0], &[]);
        let mut loaded = row(&[30.0, 31.0, 29.0], &[]);
        mark_load(&mut loaded, Some(cores() + 1.0));
        assert!(!loaded.upper_bound.is_empty());
        let v = verdict(&loaded, Some(&base));
        assert!(v.starts_with("upper bound") && !v.contains("SLOWER"), "{v}");
        let with_cpu = Row { cpu: vec![9.0, 9.1, 9.2], ..loaded };
        let v = verdict(&with_cpu, Some(&Row { cpu: vec![9.0, 9.0, 9.1], ..base.clone() }));
        assert!(v.starts_with("cpu ") && !v.contains("SLOWER"), "{v}");
        // Past the margin but inside the spread of the baseline: no verdict of slower.
        let spread = row(&[10.0, 13.0, 10.0], &[]);
        assert!(!verdict(&row(&[11.5, 11.5, 11.5], &[]), Some(&spread)).contains("SLOWER"));
        assert!(verdict(&row(&[13.5, 13.6, 13.4], &[]), Some(&spread)).contains("SLOWER"));
    }
}
