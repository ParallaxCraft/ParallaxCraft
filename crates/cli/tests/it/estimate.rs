//! The preflight estimate and "what runs again" (plans/fv/jobs.md §4.12 "Preflight", row M1-07;
//! plans/fv/platform.md §5.16), through the CLI program on the stub run's five photos: the
//! estimate plans with the run's own planner and cache rules, so its counts equal what the run
//! that follows does; it edits nothing; a value it cannot know says so.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use parallaxcraft_engine::{Engine, Execution};
use parallaxcraft_project::OpenMode;
use serde_json::Value;

use super::{program, stub_run_setup};

/// Runs the program with `args` and the workstation record and speed history in `data`, with
/// the GPU off (the gate's tests never use one).
fn call(data: &Path, args: &[&str]) -> (i32, Value) {
    let out = program(data).args(["--gpu", "off"]).args(args).output().unwrap();
    let json = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
        .unwrap();
    (out.status.code().unwrap_or(-1), json)
}

fn step<'a>(estimate: &'a Value, id: &str) -> &'a Value {
    estimate["estimate"]["steps"].as_array().unwrap().iter().find(|s| s["step"] == id).unwrap()
}

fn exact(amount: &Value) -> Option<u64> {
    (amount["kind"] == "exact").then(|| amount["value"].as_u64().unwrap())
}

fn stage<'a>(result: &'a Value, id: &str) -> &'a Value {
    result["stages"].as_array().unwrap().iter().find(|s| s["step"] == id).unwrap()
}

/// The head revision of a project (`project open`).
fn head(data: &Path, project: &Path) -> Value {
    let (code, r) = call(data, &["project", "open", project.to_str().unwrap()]);
    assert_eq!(code, 0, "{r:#}");
    r["artifacts"][0].clone()
}

/// The estimate of each planned step equals the run that follows it: its tasks, the tasks that
/// run and the hits (a second implementation would drift); a step after one that runs is not
/// promised, and a time with no measured speed is "not known", never 0. The estimate makes no
/// project and no revision. After a run, a step command and the confidence threshold (C7) are
/// estimated and run again: the listed tasks are those the run runs.
#[test]
fn estimate_equals_the_run_that_follows() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    let data = data.path();
    let file = stub_run_setup(&tmp);
    let project = tmp.path().join("stub-run.pxc");
    let p = project.to_str().unwrap();

    let (code, e) = call(data, &["estimate", &file]);
    assert_eq!((code, e["status"].as_str()), (0, Some("ok")), "{e:#}");
    assert!(!project.exists(), "the estimate made the project");
    // Ingest lists its folder first and plans its images from the listing: until it runs, its
    // tasks are not known (never 0), and so is the time of a speed not measured yet.
    let ingest = step(&e, "ingest");
    assert_eq!(ingest["plan"], "planned", "{ingest:#}");
    assert_eq!(ingest["tasks"]["kind"], "not_known", "{ingest:#}");
    assert_eq!(ingest["time_ms"]["kind"], "not_known", "no speed is measured yet: {ingest:#}");
    let after = step(&e, "match");
    assert_eq!(
        (after["plan"].as_str(), after["tasks"]["kind"].as_str()),
        (Some("after_earlier"), Some("not_known"))
    );
    // The project, its exports and the scratch folder of the test are on one file system:
    // their bytes are added together, once.
    let storage = e["estimate"]["storage"].as_array().unwrap();
    assert!(storage[0]["roots"].as_array().unwrap().len() >= 2, "{storage:#?}");

    let (code, run) = call(data, &["pipeline", "run", &file, "--request-id", "run-1"]);
    assert_eq!((code, run["status"].as_str()), (0, Some("ok")), "{run:#}");

    // The run measured the speeds: the same file's listing has a time now, and the later
    // steps a range from this run's counts.
    let before = head(data, &project);
    let (code, e) = call(data, &["estimate", &file]);
    assert_eq!(code, 0, "{e:#}");
    assert_eq!(head(data, &project), before, "the estimate made a revision");
    assert_eq!(
        step(&e, "ingest")["run_tasks"],
        serde_json::json!(["ingest/list"]),
        "{:#}",
        step(&e, "ingest")
    );
    assert!(e["estimate"]["cold_start_ms"]["kind"] == "exact", "{e:#}");
    assert_eq!(step(&e, "match")["tasks"]["kind"], "range", "{:#}", step(&e, "match"));
    // Its time is the earlier run's tasks at the measured speeds.
    assert_eq!(step(&e, "match")["time_ms"]["kind"], "range", "{:#}", step(&e, "match"));

    // A step command with a new parameter that only C2's tie-point selection reads: its
    // features and pairs are hits, and the rounds after them are planned from their results.
    let args =
        ["images", "match", p, "--size", "full", "--feature-limit", "auto", "--tie-point-limit", "3000"];
    let (code, e) = call(data, &[&["estimate", "--"][..], &args].concat());
    assert_eq!(code, 0, "{e:#}");
    let (code, r) = call(data, &args);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    same_work(&e, &r);

    // C7: a saved threshold, then what the next run of a surface job runs again (option A: method
    // D's automatic threshold is its own).
    let (code, r) = call(data, &["surface", "make", p, "--method", "a"]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let job = r["job"].as_str().unwrap().to_string();
    let (code, _) = call(data, &["threshold", "save", p, "--value", "3"]);
    assert_eq!(code, 0);
    let (code, e) = call(data, &["job", "again", p, &job]);
    assert_eq!(code, 0, "{e:#}");
    // Only the selection reads the threshold: it runs first, and the rest follows from it.
    assert_eq!(step(&e, "mesh")["run_tasks"], serde_json::json!(["mesh/select"]), "{e:#}");
    let (code, r) = call(data, &["surface", "make", p, "--method", "a"]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    same_work(&e, &r);
}

/// For each planned step of estimate `e`: its tasks, the tasks that run and the hits equal those
/// of the run `r` that followed.
fn same_work(e: &Value, r: &Value) {
    for s in e["estimate"]["steps"].as_array().unwrap().iter().filter(|s| s["plan"] == "planned") {
        let ran = stage(r, s["step"].as_str().unwrap());
        let tasks = ran["tasks"].as_u64().unwrap();
        // Every attempt of these small runs commits at the first try; the other tasks are task
        // or item hits.
        let attempts = ran["speed"]["attempts"].as_u64().unwrap_or(0);
        if s["tasks"]["kind"] == "not_known" {
            // A stage that plans more from the results of the tasks that run: those are known,
            // the rest is "at least", never promised.
            let first = s["run_tasks"].as_array().unwrap().len() as u64;
            assert!(first > 0 && first <= attempts, "{s:#}\n{ran:#}");
            assert!(s["tasks"]["reason"].as_str().unwrap().starts_with("at least"), "{s:#}");
            continue;
        }
        assert_eq!(exact(&s["tasks"]), Some(tasks), "{s:#}\n{ran:#}");
        assert_eq!(exact(&s["runs"]), Some(attempts), "{s:#}\n{ran:#}");
        assert_eq!(s["hits"].as_u64(), Some(tasks - attempts), "{s:#}\n{ran:#}");
    }
}

/// A GPU named in the request that the node does not have: the estimate lists it as missing
/// and plans on; the run refuses before any edit.
#[test]
fn estimate_lists_an_absent_named_gpu() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    let file = stub_run_setup(&tmp);
    let named = ["--gpu", "no such device 9f3"];
    let out = program(data.path()).args(named).args(["estimate", &file]).output().unwrap();
    let e: Value = serde_json::from_slice(&out.stdout).unwrap();
    let missing = e["estimate"]["missing"].as_array().unwrap();
    assert!(!missing.is_empty(), "{e:#}");
    let out = program(data.path()).args(named).args(["pipeline", "run", &file]).output().unwrap();
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(r["status"], "refused", "{r:#}");
}

/// A known shortfall of the work that must run (a task that fits the node with none of its
/// variants) stops a workflow before its first edit, with the shortfall; the estimate names it.
#[test]
fn a_shortfall_stops_the_start_before_any_edit() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    std::fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 2).unwrap();
    let text = format!(
        "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n\n[[step]]\nid = \"photos\"\nkind = \
         \"add_images\"\nfolder = \"{}\"\n\n[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
        photos.display()
    );
    let workflow = parallaxcraft_pipeline::workflow::parse_toml(&text, tmp.path()).unwrap();
    let mut request = toml::Table::new();
    request.insert("request_id".into(), "make".into());
    let (mut engine, _) =
        Engine::create(&tmp.path().join("p.pxc"), &request, "test", Execution::Threads { slots: 1 }).unwrap();
    // A node of 1 MiB of memory: no task fits.
    let tiny = parallaxcraft_types::Resources::cpu(1, 1 << 20, 1 << 30);
    engine.set_admission(parallaxcraft_worker::Admission { budget: tiny, record: None, gpus: Vec::new() });
    let replay = engine.project().replay().unwrap();
    let (before, _) = engine.project().current_revision(&replay).unwrap();
    let e = engine.preflight(&workflow, "run", "h").unwrap();
    assert!(!e.shortfalls.is_empty(), "{e:#?}");
    let refused = engine.run_workflow(&workflow, "run", "h", &AtomicBool::new(false)).unwrap_err();
    assert!(refused.to_string().contains("cannot fit"), "{refused}");
    drop(engine);
    let engine =
        Engine::open(&tmp.path().join("p.pxc"), OpenMode::ReadOnly, "test", Execution::Threads { slots: 1 })
            .unwrap();
    let replay = engine.project().replay().unwrap();
    assert_eq!(engine.project().current_revision(&replay).unwrap().0, before, "an edit before the refusal");
    assert_eq!(engine.coordinator().jobs().count(), 0, "a job before the refusal");
}

/// The preflight's time is the model of the time left (plans/fv/jobs.md §4.7): before the start
/// it equals the first estimate of the run's own meter, the photos counted from the files
/// before the ingest lists them. Two models drift apart: the number before the start and the
/// first one of the progress window differ.
#[test]
fn the_preflight_time_is_the_runs_first_estimate() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    std::fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 3).unwrap();
    let text = format!(
        "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n\n[[step]]\nid = \"photos\"\nkind = \
         \"add_images\"\nfolder = \"{}\"\n\n[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\n[[step]]\nid = \
         \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n",
        photos.display()
    );
    let workflow = parallaxcraft_pipeline::workflow::parse_toml(&text, tmp.path()).unwrap();
    let mut request = toml::Table::new();
    request.insert("request_id".into(), "make".into());
    let (mut engine, _) =
        Engine::create(&tmp.path().join("p.pxc"), &request, "test", Execution::Threads { slots: 1 }).unwrap();
    let report = engine.preflight(&workflow, "run", "h").unwrap();
    assert!(report.warnings.iter().any(|w| w.contains("no speed is measured")), "{report:#?}");
    let before = report.time.expect("a time");
    let left = before.left.expect("the photos are counted from the files before the ingest");
    engine.run_workflow(&workflow, "run", "h", &AtomicBool::new(false)).unwrap();
    let first = engine.first_estimate().expect("the run's first estimate").clone();
    assert_eq!(before.not_known, first.not_known);
    // The same model on the same planned job: the run's first look is a few ms in, with that
    // much less left.
    let run = first.left.expect("a time left");
    let close = |a: u64, b: u64| a.abs_diff(b) <= first.used_ms + a / 100;
    assert!(
        close(left.low_ms, run.low_ms + first.used_ms)
            && close(left.likely_ms, run.likely_ms + first.used_ms)
            && close(left.high_ms, run.high_ms + first.used_ms),
        "preflight {before:?}, the run's first estimate {first:?}"
    );
}

/// `doctor` checks the project, data and scratch folders (a usable local folder, its free
/// space), the workstation record and the versions, and writes its bundle (the report and the
/// speed history) into a new folder of the chosen one (plans/fv/jobs.md §4.12 `doctor`).
#[test]
fn doctor_checks_the_storage_and_writes_its_bundle() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    let project = tmp.path().join("p.pxc");
    let (code, made) = call(data.path(), &["project", "create", project.to_str().unwrap()]);
    assert_eq!(code, 0, "{made:#}");
    // The speed history that runs keep beside the workstation record.
    std::fs::create_dir_all(data.path().join("workstation")).unwrap();
    std::fs::write(data.path().join("workstation/speeds.toml"), "[classes]\n").unwrap();
    let into = tmp.path().join("bundles");
    std::fs::create_dir(&into).unwrap();
    let args = ["doctor", "--project", project.to_str().unwrap(), "--bundle", into.to_str().unwrap()];
    let (code, r) = call(data.path(), &args);
    // No GPU with `--gpu off`: exit code 1, and the report says so.
    assert_eq!((code, r["status"].as_str()), (1, Some("ok")), "{r:#}");
    let d = &r["doctor"];
    let storage = d["storage"].as_array().unwrap();
    let project_check = storage.iter().find(|s| s["role"] == "project").unwrap();
    assert_eq!(project_check["usable"], true, "{project_check:#}");
    if cfg!(target_os = "linux") {
        assert!(project_check["file_system"].is_string() && project_check["free_bytes"].as_u64() > Some(0));
    }
    assert!(storage.iter().any(|s| s["role"] == "data"), "{storage:#?}");
    assert_eq!(d["record"]["usable"], true, "{d:#}");
    assert!(
        d["versions"]["kernels"].as_array().unwrap().iter().any(|k| k.as_str().unwrap().starts_with("c01."))
    );
    let bundle = std::path::PathBuf::from(d["bundle"].as_str().unwrap());
    assert!(bundle.starts_with(&into) && bundle.join("doctor.json").is_file(), "{bundle:?}");
    assert!(bundle.join("speeds.toml").is_file(), "the speed history is in the bundle");
}
