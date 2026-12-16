//! `cargo xtask speed phone-28` (plans/speed.md §S7 "The record"; plans/fv/platform.md §3.10
//! rules 7 and 8): builds the CLI in release, runs the `phone-28` workflow from one pipeline
//! file cold and then warm, writes the record of each run, and prints its table against the
//! recorded baseline of this machine and the targets of §S6.
//!
//! Both runs start from a new project, so no result is reused: a second run of the same
//! project is a check of cache reuse, not a speed measurement (rule 7). The cold run starts with
//! the photos possibly out of the file cache; the warm run follows it, with the files read
//! before. The scratch cache of the runners (`PARALLAXCRAFT_SCRATCH`, platform §3.10 rule 6)
//! is a new empty folder in the cold run's folder, so the cold run decodes everything; the warm
//! run keeps that folder, as a second run on the same machine would. With
//! `PARALLAXCRAFT_SCRATCH=off` both runs have none. The record's `host` map says which
//! (`scratch`: `empty`, `warm` or `off`). The baseline is a record of this machine (`<out>/baseline-phone-28.json`), written
//! only on request (`--record-baseline`): it does not move forward after each run (rule 8). It
//! stays on the machine, out of the repository.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use parallaxcraft_commands::CommandResult;
use parallaxcraft_commands::speed::{SPEED_FORMAT, SpeedRecord, table};

/// The workflow, with `@PROJECT@`, `@PHOTOS@` and `@DEPTH_SIZE@` to fill.
pub(crate) const PHONE_28: &str = include_str!("phone-28.toml");

pub struct Options {
    pub repo: PathBuf,
    /// The fixture whose photos run (`phone-28`; `cargo xtask bench` runs a synthetic one).
    pub fixture: String,
    /// The run folder: projects, exports, pipeline files and records.
    pub out: PathBuf,
    /// The CLI to run; none: build it in release and use that.
    pub cli: Option<PathBuf>,
    /// The depth map size of C5.
    pub depth_size: String,
    /// The baseline record; none: `<out>/baseline-phone-28.json` when it exists.
    pub baseline: Option<PathBuf>,
    /// Write the warm run's record as the baseline.
    pub record_baseline: bool,
    /// Only the cold run.
    pub cold_only: bool,
    /// The last step to run (`orient` for C1 to C3); none: the whole workflow.
    pub until: Option<String>,
}

/// The workflow up to and with the step `until`.
fn workflow_until(text: &str, until: Option<&str>) -> Result<String, String> {
    let Some(until) = until else { return Ok(text.to_string()) };
    let mut parts = text.split("[[step]]");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        out.push_str("[[step]]");
        out.push_str(part);
        if part.lines().any(|l| l.trim() == format!("id = \"{until}\"")) {
            return Ok(out);
        }
    }
    Err(format!("the workflow has no step {until}"))
}

fn target_dir(repo: &Path) -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| repo.join("target"), PathBuf::from)
}

pub(crate) fn build_cli(repo: &Path) -> Result<PathBuf, String> {
    let status = Command::new("cargo")
        .current_dir(repo)
        .args(["build", "--release", "--locked", "-p", "parallaxcraft-cli"])
        .status()
        .map_err(|e| format!("cargo build: {e}"))?;
    if !status.success() {
        return Err(format!("cargo build --release -p parallaxcraft-cli: {status}"));
    }
    let name = format!("parallaxcraft-cli{}", std::env::consts::EXE_SUFFIX);
    Ok(target_dir(repo).join("release").join(name))
}

/// The host part of a record: name, logical cores, and the load average when the run starts
/// (a load above the core count makes every time an upper bound, rule 7).
pub(crate) fn host() -> BTreeMap<String, String> {
    let mut host = BTreeMap::new();
    let name = std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    host.insert("name".into(), name.unwrap_or_else(|| "unknown".into()));
    let cores = std::thread::available_parallelism().map_or(0, std::num::NonZero::get);
    host.insert("cores".into(), cores.to_string());
    host.insert("os".into(), std::env::consts::OS.into());
    if let Some(load) = load_1m() {
        host.insert("load_1m".into(), load.to_string());
    }
    host
}

/// The 1-minute load average: /proc/loadavg on Linux, `sysctl -n vm.loadavg` where that is
/// missing (macOS, FreeBSD); none when neither gives it.
pub(crate) fn load_1m() -> Option<f64> {
    if let Some(load) = std::fs::read_to_string("/proc/loadavg").ok().as_deref().and_then(parse_load) {
        return Some(load);
    }
    let out = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    parse_load(&String::from_utf8_lossy(&out.stdout))
}

/// The first load figure of `/proc/loadavg` ("0.52 0.48 0.40 1/512 999") or of the `sysctl`
/// line of macOS ("{ 2.35 2.10 1.98 }").
pub(crate) fn parse_load(text: &str) -> Option<f64> {
    text.split_whitespace().find(|w| *w != "{").and_then(|w| w.parse().ok())
}

/// The scratch cache of a run and its word in the record: off when the caller turned it off;
/// for the cold run a new empty folder in its run folder; for the warm run the cold run's.
fn scratch_of(o: &Options, run: &str) -> (Option<PathBuf>, &'static str) {
    if std::env::var_os("PARALLAXCRAFT_SCRATCH").is_some_and(|v| v == "off") {
        return (None, "off");
    }
    let folder = o.out.join("cold").join("scratch");
    if run == "cold" { (Some(folder), "empty") } else { (Some(folder), "warm") }
}

/// One run: a new project, the pipeline file, the CLI to its end, the record.
fn run_once(o: &Options, cli: &Path, run: &str) -> Result<SpeedRecord, String> {
    run_once_with_env(o, cli, run, &[])
}

/// [`run_once`] with more variables in the CLI's environment.
pub(crate) fn run_once_with_env(
    o: &Options,
    cli: &Path,
    run: &str,
    env: &[(&str, String)],
) -> Result<SpeedRecord, String> {
    let folder = o.out.join(run);
    if folder.exists() {
        std::fs::remove_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    }
    std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let (scratch, scratch_state) = scratch_of(o, run);
    if let Some(scratch) = &scratch {
        std::fs::create_dir_all(scratch).map_err(|e| format!("{}: {e}", scratch.display()))?;
    }
    let photos = o.repo.join("fixtures").join(&o.fixture).join("photos");
    let text = workflow_until(PHONE_28, o.until.as_deref())?
        .replace("@PROJECT@", &folder.join("phone-28.pxc").display().to_string())
        .replace("@PHOTOS@", &photos.display().to_string())
        .replace("@DEPTH_SIZE@", &o.depth_size);
    let file = folder.join("phone-28.toml");
    std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut host = host();
    host.insert("scratch".into(), scratch_state.into());
    let started = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let clock = Instant::now();
    eprintln!("speed: {run} run of {} ({})", o.fixture, file.display());
    let mut command = Command::new(cli);
    command.envs(env.iter().map(|(k, v)| (k, v)));
    if let Some(scratch) = &scratch {
        command.env("PARALLAXCRAFT_SCRATCH", scratch);
    }
    let output = command
        .args(["pipeline", "run"])
        .arg(&file)
        .args(["--request-id", &format!("speed-{run}")])
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("{}: {e}", cli.display()))?;
    let total_ms = u64::try_from(clock.elapsed().as_millis()).unwrap_or(u64::MAX);
    let result: CommandResult = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("the result of the {run} run does not read: {e}"))?;
    let record = SpeedRecord {
        format: SPEED_FORMAT,
        fixture: match &o.until {
            Some(step) => format!("{} to {step}", o.fixture),
            None => o.fixture.clone(),
        },
        run: run.into(),
        host,
        build: format!("{} release", env!("CARGO_PKG_VERSION")),
        started,
        total_ms,
        status: serde_json::to_value(result.status)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
        rows: SpeedRecord::of(&result),
    };
    let path = o.out.join(format!("speed-{run}.json"));
    write_record(&path, &record)?;
    if !result.reasons.is_empty() {
        eprintln!("speed: {run} run: {}", result.reasons.join("; "));
    }
    // A run that did not end with a usable result is no measurement (and never a baseline).
    if !matches!(record.status.as_str(), "ok" | "partial") {
        return Err(format!("the {run} run ended {}: {}", record.status, path.display()));
    }
    Ok(record)
}

fn write_record(path: &Path, record: &SpeedRecord) -> Result<(), String> {
    let text = serde_json::to_string_pretty(record).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_record(path: &Path) -> Result<SpeedRecord, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let record: SpeedRecord = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if record.format != SPEED_FORMAT {
        return Err(format!("{}: record format {} is not {SPEED_FORMAT}", path.display(), record.format));
    }
    Ok(record)
}

/// Runs the task; gives the records it wrote.
pub fn run(o: &Options) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let cli = match &o.cli {
        Some(cli) => cli.clone(),
        None => build_cli(&o.repo)?,
    };
    let default_baseline = o.out.join("baseline-phone-28.json");
    let baseline_path = o.baseline.clone().unwrap_or_else(|| default_baseline.clone());
    let baseline = if baseline_path.exists() { Some(read_record(&baseline_path)?) } else { None };
    if baseline.is_none() {
        eprintln!("speed: no baseline at {} (write one with --record-baseline)", baseline_path.display());
    }
    let runs: &[&str] = if o.cold_only { &["cold"] } else { &["cold", "warm"] };
    let mut written = Vec::new();
    let mut last = None;
    for run in runs {
        let record = run_once(o, &cli, run)?;
        let comparable = baseline.as_ref().filter(|b| {
            b.run == record.run
                && b.fixture == record.fixture
                && b.host.get("name") == record.host.get("name")
        });
        println!(
            "\nphone-28, {run} run, {} ({} cores, load {}), status {}:",
            record.host.get("name").map_or("?", String::as_str),
            record.host.get("cores").map_or("?", String::as_str),
            record.host.get("load_1m").map_or("?", String::as_str),
            record.status,
        );
        print!("{}", table(&record.rows, comparable, Some(record.total_ms)));
        written.push(o.out.join(format!("speed-{run}.json")));
        last = Some(record);
    }
    if o.record_baseline
        && let Some(record) = last
    {
        write_record(&default_baseline, &record)?;
        println!("speed: baseline written: {}", default_baseline.display());
        written.push(default_baseline);
    }
    Ok(written)
}
