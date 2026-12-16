//! `cargo xtask native-check`: the native storage cases on the system it runs on, with one log to
//! send back (`pxc-gqd`, the follow-up of MVP-00b; the runbook is `docs/native-check.md`).
//!
//! 1. The system: OS, architecture, `rustc -vV`, the commit, and the file system of the temp
//!    folder (where the tests make their folders) and of the output folder.
//! 2. `cargo test` of `craft-atomic-publish`, `parallaxcraft-store` and `parallaxcraft-project`:
//!    native publication, the lock across paths and processes, the reserve, the crash points.
//! 3. The real-runner case of the CLI (`worker_stop_at_each_crash_point_is_safe_runner`).
//! 4. A project made here, with one saved edit, packed as `made-on-<os>.tar` for another system.
//! 5. Each `--open` project (a `.tar` of step 4 from another system, or a folder): opened
//!    read-only, then written (a saved threshold, which takes the next epoch), then opened again.
//!
//! Every step runs, also after a failure. The log is `<out>/native-check-<os>-<arch>.log`; the
//! last line is the result.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// The variable that puts the CLI's data folder (the node identity) into `out`.
const DATA_DIR: &str = "PARALLAXCRAFT_DATA_DIR";

pub struct Options {
    pub repo: PathBuf,
    pub out: PathBuf,
    pub open: Vec<PathBuf>,
}

struct Log {
    file: fs::File,
    passed: Vec<String>,
    failed: Vec<String>,
}

impl Log {
    fn line(&mut self, text: &str) {
        println!("{text}");
        // A log that cannot be written still prints; the summary says where it is.
        let _ = writeln!(self.file, "{text}");
    }

    fn step(&mut self, name: &str, ok: bool, detail: &str) {
        let word = if ok { "PASS" } else { "FAIL" };
        self.line(&format!("== {word} {name}{}{detail}", if detail.is_empty() { "" } else { ": " }));
        if ok { self.passed.push(name.to_string()) } else { self.failed.push(name.to_string()) }
    }

    /// Runs `command`, writes its command line, exit and output to the log; gives success and
    /// standard output.
    fn run(&mut self, mut command: Command) -> (bool, String) {
        let shown = format!(
            "{} {}",
            command.get_program().to_string_lossy(),
            command.get_args().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" ")
        );
        self.line(&format!("$ {shown}"));
        match command.output() {
            Ok(o) => {
                let stdout = String::from_utf8_lossy(&o.stdout).into_owned();
                for text in [stdout.as_str(), &String::from_utf8_lossy(&o.stderr)] {
                    if !text.is_empty() {
                        self.line(text.trim_end());
                    }
                }
                self.line(&format!("exit: {}", o.status));
                (o.status.success(), stdout)
            }
            Err(e) => {
                self.line(&format!("not started: {e}"));
                (false, String::new())
            }
        }
    }
}

fn os_name() -> &'static str {
    std::env::consts::OS
}

fn cargo(repo: &Path) -> Command {
    let mut c = Command::new("cargo");
    c.current_dir(repo);
    c
}

/// The CLI through `cargo run`, with its data folder in `out`.
fn cli(repo: &Path, out: &Path, args: &[&str]) -> Command {
    let mut c = cargo(repo);
    c.args(["run", "--quiet", "--locked", "-p", "parallaxcraft-cli", "--"])
        .args(args)
        .env(DATA_DIR, out.join("data"));
    c
}

/// The command that names the file system of `path` on this system (best effort: its output
/// goes to the log, a failure is not a failed step).
fn file_system_command(path: &Path) -> Command {
    let mut c;
    if cfg!(windows) {
        let drive: String = path.to_string_lossy().chars().take(2).collect();
        c = Command::new("fsutil");
        c.args(["fsinfo", "volumeinfo", &drive]);
    } else if cfg!(target_os = "macos") {
        c = Command::new("sh");
        c.arg("-c").arg("df \"$1\" | tail -1 | awk '{print $1}' | xargs diskutil info | grep -E 'Type|Mount Point|File System'");
        c.args(["sh", &path.to_string_lossy()]);
    } else {
        c = Command::new("df");
        c.arg("-T").arg(path);
    }
    c
}

/// The `status` of a CLI JSON reply and its `counts.epochs`, read without a JSON parser of the
/// CLI's types: the reply is the CLI's stable output.
fn reply(stdout: &str) -> Option<(String, Option<u64>)> {
    let v: serde_json::Value = serde_json::from_str(stdout).ok()?;
    let status = v.get("status")?.as_str()?.to_string();
    Some((status, v.get("counts").and_then(|c| c.get("epochs")).and_then(serde_json::Value::as_u64)))
}

fn unique() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Opens `project` read-only; gives its epoch count when the open is `ok`.
fn open_read_only(log: &mut Log, o: &Options, project: &Path) -> Option<u64> {
    let (ok, stdout) = log.run(cli(&o.repo, &o.out, &["project", "open", &project.to_string_lossy()]));
    match reply(&stdout) {
        Some((status, Some(epochs))) if ok && status == "ok" => Some(epochs),
        _ => None,
    }
}

fn save_threshold(log: &mut Log, o: &Options, project: &Path, value: &str) -> bool {
    let p = project.to_string_lossy();
    let (ok, stdout) = log.run(cli(&o.repo, &o.out, &["threshold", "save", &p, "--value", value]));
    ok && reply(&stdout).is_some_and(|(s, _)| s == "ok")
}

/// Step 4: a project with one saved edit, packed for another system.
fn make_exchange(log: &mut Log, o: &Options) {
    // The project: its head file `<name>.pxc` beside its folder `<name>.files`.
    let name = format!("made-on-{}-{}", os_name(), unique());
    let project = o.out.join(format!("{name}.pxc"));
    let p = project.to_string_lossy().into_owned();
    let (ok, stdout) = log.run(cli(&o.repo, &o.out, &["project", "create", &p]));
    let created = ok && reply(&stdout).is_some_and(|(s, _)| s == "ok");
    let saved = created && save_threshold(log, o, &project, "7");
    let epochs = if saved { open_read_only(log, o, &project) } else { None };
    // `tar` keeps the empty folders of a project; it is part of Windows 10 and later, macOS,
    // FreeBSD and Linux.
    let tar_name = format!("made-on-{}.tar", os_name());
    let tar = o.out.join(&tar_name);
    let packed = epochs.is_some() && {
        let mut c = Command::new("tar");
        c.current_dir(&o.out).args(["-cf", &tar_name, &format!("{name}.pxc"), &format!("{name}.files")]);
        log.run(c).0
    };
    let detail = if packed {
        format!("{} ({} epochs); send it with the log", tar.display(), epochs.unwrap_or(0))
    } else {
        "the project was not made, written, opened or packed (see above)".to_string()
    };
    log.step("exchange-make", packed, &detail);
}

/// Step 5: a project made on another system, from its `.tar` or its folder.
fn open_foreign(log: &mut Log, o: &Options, n: usize, given: &Path) {
    let name = format!("exchange-open-{n}");
    let project = if given.extension().is_some_and(|e| e == "tar") {
        let into = o.out.join(format!("opened-{}-{n}", unique()));
        if let Err(e) = fs::create_dir_all(&into) {
            log.step(&name, false, &format!("{}: {e}", into.display()));
            return;
        }
        let mut c = Command::new("tar");
        c.current_dir(&into).arg("-xf").arg(given);
        if !log.run(c).0 {
            log.step(&name, false, &format!("{} did not unpack", given.display()));
            return;
        }
        // The project: the `.pxc` head file in the archive.
        let found = fs::read_dir(&into).ok().and_then(|entries| {
            entries
                .flatten()
                .map(|e| e.path())
                .find(|p| p.is_file() && p.extension().is_some_and(|x| x == "pxc"))
        });
        match found {
            Some(p) => p,
            None => {
                log.step(&name, false, &format!("no project in {}", given.display()));
                return;
            }
        }
    } else {
        given.to_path_buf()
    };
    let before = open_read_only(log, o, &project);
    let wrote = before.is_some() && save_threshold(log, o, &project, "9");
    let after = if wrote { open_read_only(log, o, &project) } else { None };
    let ok = matches!((before, after), (Some(b), Some(a)) if a == b + 1);
    let detail = format!(
        "{}: epochs {} read-only, {} after a write here",
        project.display(),
        before.map_or("-".to_string(), |e| e.to_string()),
        after.map_or("-".to_string(), |e| e.to_string())
    );
    log.step(&name, ok, &detail);
}

/// Runs every step; gives the log's path and the names of the failed steps.
pub fn run(o: &Options) -> Result<(PathBuf, Vec<String>), String> {
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    // An absolute path with no Windows `\\?\` prefix, which `tar` and `fsutil` do not take.
    let out = std::path::absolute(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let open = o.open.iter().map(|p| std::path::absolute(p).unwrap_or_else(|_| p.clone())).collect();
    let o = &Options { repo: o.repo.clone(), out, open };
    let path = o.out.join(format!("native-check-{}-{}.log", os_name(), std::env::consts::ARCH));
    let file = fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut log = Log { file, passed: Vec::new(), failed: Vec::new() };

    let mut head = String::new();
    let _ = write!(head, "native-check on {} {} at {} (unix)", os_name(), std::env::consts::ARCH, unique());
    log.line(&head);
    log.run({
        let mut c = Command::new("rustc");
        c.arg("-vV");
        c
    });
    log.run({
        let mut c = Command::new("git");
        c.current_dir(&o.repo).args(["log", "-1", "--format=%H %cI %s"]);
        c
    });
    log.run({
        let mut c = Command::new("git");
        c.current_dir(&o.repo).args(["status", "--short"]);
        c
    });
    let temp = std::env::temp_dir();
    log.line(&format!("temp folder (the tests' folders): {}", temp.display()));
    log.run(file_system_command(&temp));
    log.line(&format!("output folder: {}", o.out.display()));
    log.run(file_system_command(&o.out));

    let mut tests = cargo(&o.repo);
    tests.args(["test", "--locked", "-p", "craft-atomic-publish", "-p", "parallaxcraft-store"]);
    tests.args(["-p", "parallaxcraft-project"]);
    let ok = log.run(tests).0;
    log.step("store-tests", ok, "craft-atomic-publish, parallaxcraft-store, parallaxcraft-project");

    let mut runner = cargo(&o.repo);
    runner.args(["test", "--locked", "-p", "parallaxcraft-cli", "--test", "it"]);
    runner.args(["worker_stop_at_each_crash_point_is_safe_runner", "--", "--exact"]);
    let ok = log.run(runner).0;
    log.step("runner-test", ok, "worker_stop_at_each_crash_point_is_safe_runner");

    make_exchange(&mut log, o);
    for (n, given) in o.open.iter().enumerate() {
        open_foreign(&mut log, o, n + 1, given);
    }

    log.line(&format!(
        "native-check {}: {} passed, {} failed{}{}; log {}",
        if log.failed.is_empty() { "PASS" } else { "FAIL" },
        log.passed.len(),
        log.failed.len(),
        if log.failed.is_empty() { "" } else { ": " },
        log.failed.join(", "),
        path.display()
    ));
    Ok((path, log.failed))
}
