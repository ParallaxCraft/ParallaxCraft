//! The stub run of MVP-00: the example pipeline file through the CLI program, with tasks in
//! runner processes of the same program, on five small photos of a textured scene (the stages
//! that have landed run for real); and the `#[ignore]`d phone-28 runs of the C beads (tier 1).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

mod c02;
mod c03;
mod c04;
mod c05;
mod c10;
mod c11;
mod c12;
mod c13;
mod estimate;
mod exit;
mod items;
mod mcp;
mod relink;
mod review;
mod runners;
mod view;

/// The program with its own workstation record in `data`: test processes that run at the same
/// time do not share the CPU slots of the host's record, so a grant never ends `no_fit` because
/// of another test (pxc-9kx). Its scratch cache is in `data` too, never the user's cache folder.
fn program(data: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_parallaxcraft-cli"));
    command.env("PARALLAXCRAFT_DATA_DIR", data);
    command.env("PARALLAXCRAFT_SCRATCH", data.join("scratch"));
    command
}

/// Runs the CLI with `args`. The gate's tests never use the GPU (plans/plan.md §8.6: GPU kernels
/// on real backends are tier 1), so a run is `--gpu off` unless `args` name a `--gpu`.
fn cli(args: &[&str]) -> (i32, serde_json::Value) {
    let data = tempfile::tempdir().unwrap();
    let mut command = program(data.path());
    if !args.contains(&"--gpu") {
        command.args(["--gpu", "off"]);
    }
    let out = command.args(args).output().unwrap();
    let json = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
        .unwrap();
    (out.status.code().unwrap_or(-1), json)
}

/// The example pipeline file and five small photos of a textured scene in `tmp`; gives the path
/// of the file.
fn stub_run_setup(tmp: &tempfile::TempDir) -> String {
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    fs::create_dir(tmp.path().join("photos")).unwrap();
    // Five small photos of a textured scene: the stages that have landed orient them and run on
    // them for real; the others are stubs.
    parallaxcraft_synth::corner::corner_photos(&tmp.path().join("photos"), 5).unwrap();
    // The example file as it is, but for two image sizes: C5 runs for real, and an unoptimised
    // plane sweep at the default size (1/2) would take most of a minute; C2 detects at full
    // size, because half of these 320 × 240 photos gives too few tie points for a start of C3.
    let file = tmp.path().join("stub-run.toml");
    let example = fs::read_to_string(repo.join("examples/stub-run.toml")).unwrap();
    let depth = "kind = \"depth\"\ninputs = [\"ingest\", \"orient\", \"frame\"]\n";
    assert!(example.contains(depth), "the depth step of the example file");
    let detection = "params = { size = \"1/2\", feature_limit";
    assert!(example.contains(detection), "the match step of the example file");
    let example = example
        .replace(depth, &format!("{depth}params = {{ size = \"1/8\" }}\n"))
        .replace(detection, "params = { size = \"full\", feature_limit");
    fs::write(&file, example).unwrap();
    file.to_str().unwrap().to_string()
}

/// The thirteen job steps of the example file, each `ok`.
fn all_steps_ok(result: &serde_json::Value) {
    let stages = result["stages"].as_array().unwrap();
    let steps: Vec<_> =
        stages.iter().map(|s| (s["stage"].as_str().unwrap(), s["outcome"].as_str().unwrap())).collect();
    let expected: Vec<_> =
        ["c01", "c02", "c03", "c04", "c05", "c06", "c08", "c09", "c10", "c11", "c12", "c13", "c13s"]
            .into_iter()
            .map(|s| (s, "ok"))
            .collect();
    assert_eq!(steps, expected);
}

/// The trace of the stub run (plans/fv/platform.md §3.10 rule 7): it parses as trace-event JSON
/// with the runners' parts merged; one span per attempt that ran, of a task kind of a stage of
/// the run, and one stage span per stage (catches a broken writer or a lost part). The speed
/// rows carry the bytes: the photos read by C1, artifacts published by each computed stage
/// (catches bytes that are not counted).
fn stub_run_trace(trace: &Path, result: &serde_json::Value) {
    let text = fs::read_to_string(trace).unwrap();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let events = value["traceEvents"].as_array().unwrap();
    let parts = fs::read_dir(trace.parent().unwrap())
        .unwrap()
        .filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().ends_with(".part"))
        .count();
    assert_eq!(parts, 0, "every part is merged and removed");
    let stages = result["stages"].as_array().unwrap();
    let attempts: u64 = stages.iter().map(|s| s["speed"]["attempts"].as_u64().unwrap()).sum();
    let begun: Vec<&serde_json::Value> =
        events.iter().filter(|e| e["ph"] == "B" && e["name"] == "attempt").collect();
    assert_eq!(begun.len() as u64, attempts, "one span per attempt");
    for e in &begun {
        let kind = e["args"]["kind"].as_str().unwrap();
        let stage = kind.split('.').next().unwrap();
        assert!(stages.iter().any(|s| s["stage"] == stage), "{kind} is of no stage of the run");
    }
    let staged = events.iter().filter(|e| e["ph"] == "b" && e["name"] == "stage").count();
    assert_eq!(staged, stages.len(), "one stage span per stage");
    let speed = |stage: &str| &stages.iter().find(|s| s["stage"] == stage).unwrap()["speed"];
    let photos: u64 = fs::read_dir(trace.parent().unwrap().join("photos"))
        .unwrap()
        .map(|e| e.unwrap().metadata().unwrap().len())
        .sum();
    assert!(speed("c01")["read_bytes"].as_u64().unwrap() >= photos, "{}", speed("c01"));
    // A computed stage published its artifacts: files created and flushed (pxc-srrt: the file
    // work of each attempt reaches the stage's speed row).
    for s in stages.iter().filter(|s| s["speed"]["cache"] == "computed" && s["speed"]["attempts"] != 0) {
        assert!(s["speed"]["written_bytes"].as_u64().unwrap() > 0, "{s}");
        assert!(s["speed"]["files_created"].as_u64().unwrap() > 0, "{s}");
        assert!(s["speed"]["syncs"].as_u64().unwrap() > 0, "{s}");
    }
    // The audit's records (pxc-srrt): each attempt's file work by kind, the scheduler's passes,
    // and the machine the run had.
    let named = |ph: &'static str, name: &'static str| {
        events.iter().filter(move |e| e["ph"] == ph && e["name"] == name)
    };
    let io: Vec<_> = named("i", "attempt.io").collect();
    assert_eq!(io.len() as u64, attempts, "one file-work mark per attempt");
    let sum = |key: &str| io.iter().map(|e| e["args"][key].as_u64().unwrap()).sum::<u64>();
    assert!(sum("reads") > 0 && sum("folders") > 0 && sum("publishes") > 0, "{io:?}");
    assert!(named("C", "sched").any(|e| e["args"]["in_flight"].as_u64().is_some_and(|n| n > 0)));
    assert_eq!(named("i", "machine").count(), 1, "the machine is named once");
    assert!(begun.iter().all(|e| e["args"]["threads"].as_u64().is_some_and(|n| n > 0)));
}

#[test]
fn stub_run_from_the_example_file() {
    let tmp = tempfile::tempdir().unwrap();
    let file = stub_run_setup(&tmp);
    let file = file.as_str();

    let trace = tmp.path().join("run.trace.json");
    let traced = ["--trace", trace.to_str().unwrap()];
    let (code, result) = cli(&[&["pipeline", "run", file, "--request-id", "run-1"][..], &traced].concat());
    assert_eq!((code, result["status"].as_str()), (0, Some("ok")), "{result:#}");
    stub_run_trace(&trace, &result);
    // The result names the setup edits: the photos and the C7 threshold of the example file.
    let kinds: Vec<_> =
        result["edits"].as_array().unwrap().iter().map(|e| e["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["add_images", "confidence_threshold"]);
    assert_eq!(result["edits"][1]["value"], "4");
    // Thirteen job steps (C7 is a setup edit, not a job step), each with its result.
    all_steps_ok(&result);
    // The exports reached their user paths through export publication, each a folder whose
    // every file opens in its independent reader (not the writers' code).
    let typed: parallaxcraft_client::CommandResult = serde_json::from_value(result.clone()).unwrap();
    for (step, extension) in [("points", ".txt"), ("cameras", ""), ("raster", ""), ("surface", "")] {
        let path = tmp.path().join(format!("exports/stub-run-{step}{extension}"));
        let s = typed.stages.iter().find(|s| s.step == step).unwrap();
        assert!(s.files.iter().all(|f| Path::new(f).starts_with(&path)), "{step}: {:?}", s.files);
        parallaxcraft_eval::exports::read_files(&s.files).map_err(|e| format!("{step}: {e}")).unwrap();
    }
    // C12 is real: a folder with the camera JSON and the COLMAP text model, named in the result.
    let cameras = tmp.path().join("exports/stub-run-cameras");
    let names = |dir: &Path| {
        let mut v: Vec<String> =
            fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    };
    assert_eq!(names(&cameras), ["cameras.json", "cameras.txt", "images.txt", "points3D.txt"]);
    let export = result["exports"].as_array().unwrap().iter().find(|e| e["step"] == "cameras").unwrap();
    assert_eq!(export["facts"]["colmap"], "written", "{export}");
    let doc: serde_json::Value =
        serde_json::from_slice(&fs::read(cameras.join("cameras.json")).unwrap()).unwrap();
    let posed = doc["images"].as_array().unwrap().iter().filter(|i| i.get("pose").is_some()).count() as u64;
    assert_eq!(result["counts"]["cameras.poses_written"].as_u64(), Some(posed));
    assert!(posed >= 3, "{doc}");
    assert_eq!(doc["images"][0]["path"], "../../photos/corner_0.jpg", "relative to the export folder");

    // `job status` from another process shows the same job and result; the stage times and
    // the resolved settings (pxc-kq0w) are the running process's report only (plans/speed.md
    // §S7), and every stage that ran has them.
    let mut stages = result["stages"].clone();
    for stage in stages.as_array_mut().unwrap() {
        assert!(stage["speed"]["wall_ms"].is_u64(), "{stage}");
        stage.as_object_mut().unwrap().remove("speed");
        stage.as_object_mut().unwrap().remove("settings");
    }
    let project = tmp.path().join("stub-run.pxc");
    let (code, status) = cli(&["job", "status", project.to_str().unwrap(), "1"]);
    assert_eq!((code, &status["stages"]), (0, &stages));
    // A retry of the request gives its job: no second job, and no export is written again.
    let (code, mut retry) = cli(&["pipeline", "run", file, "--request-id", "run-1"]);
    for stage in retry["stages"].as_array_mut().unwrap() {
        stage.as_object_mut().unwrap().remove("settings");
    }
    assert_eq!((code, retry["job"].as_str(), &retry["stages"]), (0, Some("1"), &stages));

    // `cameras export` alone: the same names and bytes in a sibling folder (D24).
    let project = project.to_str().unwrap();
    let photos = tmp.path().join("photos");
    let again = tmp.path().join("exports/again");
    let export = |dest: &Path, id: &str| {
        let root = photos.to_str().unwrap();
        cli(&[
            "cameras",
            "export",
            project,
            dest.to_str().unwrap(),
            "--mode",
            "original_photos",
            "--image-root",
            root,
            "--request-id",
            id,
        ])
    };
    let (code, r) = export(&again, "c12-again");
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    for name in names(&cameras) {
        assert_eq!(fs::read(cameras.join(&name)).unwrap(), fs::read(again.join(&name)).unwrap(), "{name}");
    }
    // The COLMAP points have the colours of the tie point export (pxc-o83tz), in both modes: a
    // tie point has one colour in the whole app. The undistorted model holds a part of the points.
    let ties = tmp.path().join("exports/ties");
    let (code, r) = cli(&[
        "points",
        "export",
        project,
        ties.to_str().unwrap(),
        "--source",
        "tie_points",
        "--format",
        "text",
    ]);
    assert_eq!(code, 0, "{r:#}");
    let views = tmp.path().join("exports/views");
    let (code, r) =
        cli(&["cameras", "export", project, views.to_str().unwrap(), "--mode", "undistorted_images"]);
    assert_eq!(code, 0, "{r:#}");
    // Position and colour of each line, from column `at` on.
    let coloured = |file: PathBuf, at: usize| -> Vec<([f64; 3], [f64; 3])> {
        let text = fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        text.lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(|l| {
                let v: Vec<f64> = l.split_whitespace().map(|w| w.parse().unwrap()).collect();
                (std::array::from_fn(|k| v[at + k]), std::array::from_fn(|k| v[at + 3 + k]))
            })
            .collect()
    };
    let want = coloured(ties.join("points.txt"), 0);
    assert!(want.iter().any(|p| p.1 != want[0].1), "the photos have colours");
    for (dir, all) in [(&cameras, true), (&views, false)] {
        let got = coloured(dir.join("points3D.txt"), 1);
        assert!(!got.is_empty() && (!all || got.len() == want.len()), "{}", dir.display());
        for (x, colour) in &got {
            let near = |p: &&([f64; 3], [f64; 3])| p.0.iter().zip(x).all(|(a, b)| (a - b).abs() < 1e-6);
            let point = want.iter().find(near).unwrap_or_else(|| panic!("no tie point at {x:?}"));
            assert_eq!(*colour, point.1, "{}: {x:?}", dir.display());
        }
    }
    // A missing choice is refused before the run.
    let (_, r) = cli(&[
        "cameras",
        "export",
        project,
        tmp.path().join("exports/no-root").to_str().unwrap(),
        "--mode",
        "original_photos",
    ]);
    assert_eq!(r["status"], "refused", "{r:#}");
    // The other values of names and tie_points (bead pxc-nqf) reach the writers and the task
    // key: COLMAP names by label, no point and no observation, a new export (not the files of
    // the default). An image root with names by label has no effect and is refused.
    let labels = tmp.path().join("exports/labels");
    let (code, r) = cli(&[
        "cameras",
        "export",
        project,
        labels.to_str().unwrap(),
        "--mode",
        "original_photos",
        "--names",
        "label",
        "--tie-points",
        "off",
    ]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let images = fs::read_to_string(labels.join("images.txt")).unwrap();
    let data: Vec<&str> = images.lines().filter(|l| !l.starts_with('#')).collect();
    let doc: serde_json::Value =
        serde_json::from_slice(&fs::read(labels.join("cameras.json")).unwrap()).unwrap();
    let mut expected: Vec<&str> = doc["images"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i.get("pose").is_some())
        .map(|i| i["label"].as_str().unwrap())
        .collect();
    let mut written: Vec<&str> = data.chunks(2).map(|p| p[0].rsplit(' ').next().unwrap()).collect();
    expected.sort_unstable();
    written.sort_unstable();
    assert_eq!(written, expected, "{images}");
    assert!(data.chunks(2).all(|p| p[1].is_empty()), "{images}");
    let points = fs::read_to_string(labels.join("points3D.txt")).unwrap();
    assert!(points.lines().all(|l| l.starts_with('#')), "{points}");
    let (_, r) = cli(&[
        "cameras",
        "export",
        project,
        tmp.path().join("exports/label-root").to_str().unwrap(),
        "--mode",
        "original_photos",
        "--names",
        "label",
        "--image-root",
        photos.to_str().unwrap(),
    ]);
    assert_eq!(r["status"], "refused", "{r:#}");
    // A photo whose bytes changed at the same path is never published as a link, also when the
    // tasks of the export are the ones of a run before.
    let mut bytes = fs::read(photos.join("corner_0.jpg")).unwrap();
    bytes.extend_from_slice(b"changed");
    fs::write(photos.join("corner_0.jpg"), bytes).unwrap();
    let changed = tmp.path().join("exports/changed");
    let (_, r) = export(&changed, "c12-changed");
    assert_ne!(r["status"], "ok", "{r:#}");
    assert!(r.to_string().contains("source changed"), "{r:#}");
    assert!(!changed.exists(), "nothing is published");
}

/// The real-runner cases of `worker_stop_at_each_crash_point_is_safe` (plans/fv/jobs.md §4.6) on
/// the real local store, in one run: a runner process ends after its task's output is in the
/// store and before its end is sent, and a later one ends after its end is sent. The job still
/// ends `ok`, with one committed result for each task and its exports.
#[test]
fn worker_stop_at_each_crash_point_is_safe_runner() {
    let tmp = tempfile::tempdir().unwrap();
    let file = stub_run_setup(&tmp);
    let marker = tmp.path().join("runner-stopped");
    let data = tempfile::tempdir().unwrap();
    // The gate's tests never use the GPU (tier 1 does).
    let out = program(data.path())
        .args(["--gpu", "off", "pipeline", "run", &file, "--request-id", "run-1"])
        .env(parallaxcraft_worker::TEST_STOP_VARIABLE, format!("after-output,after-end:{}", marker.display()))
        .output()
        .unwrap();
    let result: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
        .unwrap();
    for when in ["after-output", "after-end"] {
        assert!(tmp.path().join(format!("runner-stopped.{when}")).exists(), "no runner stopped {when}");
    }
    assert_eq!((out.status.code(), result["status"].as_str()), (Some(0), Some("ok")), "{result:#}");
    all_steps_ok(&result);
    let stages = result["stages"].as_array().unwrap();
    assert!(stages.iter().all(|s| s["committed"] == s["tasks"]), "one result for each task: {result:#}");
    // The task whose runner stopped before its end ran again; so did a task that the worker gave
    // to the second runner before it saw that runner end.
    let tasks: u64 = stages.iter().map(|s| s["tasks"].as_u64().unwrap()).sum();
    let attempts = result["counts"]["attempts"].as_u64().unwrap();
    assert!((tasks + 1..=tasks + 2).contains(&attempts), "{attempts} attempts for {tasks} tasks");
    for (step, extension) in [("points", ".txt"), ("cameras", ""), ("raster", ""), ("surface", "")] {
        assert!(tmp.path().join(format!("exports/stub-run-{step}{extension}")).exists(), "{step}");
    }
}

/// pxc-fp4j: a task that panics in a runner process ends its attempt with the panic's message
/// (the runner's task thread used to die with the process alive, so no end ever came), and the
/// same runner takes the next task.
#[test]
fn a_task_that_panics_in_a_runner_ends_its_attempt() {
    use parallaxcraft_jobs::{Assignment, AttemptEnd, AttemptId, Executor, JobId, TaskSpec, Waited};

    let tmp = tempfile::tempdir().unwrap();
    let command = parallaxcraft_worker::RunnerCommand {
        program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
        args: vec!["runner".into()],
    };
    let worker = parallaxcraft_worker::Worker::processes("test", tmp.path().to_str().unwrap(), 1, command);
    let run = |attempt, params: &str| {
        let spec: TaskSpec = toml::from_str(&format!(
            "id = \"t.heavy/work-1\"\nkind = \"t.work\"\nkind_version = 1\nrequired = true\n[params]\n{params}"
        ))
        .unwrap();
        worker.start(vec![Assignment {
            job: JobId(1),
            attempt: AttemptId(attempt),
            spec,
            inputs: vec![],
            resources: parallaxcraft_types::Resources::cpu(1, 1 << 20, 0),
            variant: 0,
            device: None,
        }]);
        // A bound, so that a lost end fails the test and does not hang it.
        match worker.wait_for(std::time::Duration::from_secs(60)) {
            Waited::Finished(f) => f.end,
            other => panic!("no end of attempt {attempt}: {other:?}"),
        }
    };
    let end = run(1, "panic = \"index out of bounds in a test\"");
    assert!(
        matches!(&end, AttemptEnd::Error { code, detail }
            if code == "panic" && detail.contains("index out of bounds in a test")),
        "{end:?}"
    );
    let end = run(2, "");
    assert!(matches!(end, AttemptEnd::Committed { .. }), "{end:?}");
}

/// MVP-C1 end to end (tier 1, nightly; `cargo test -p parallaxcraft-cli -- --ignored`): the
/// photos of `phone-28` in place, through a pipeline file and the CLI, then a second ingest by
/// the `images ingest` command. Checks the inventory: its product checks, 28 eligible images
/// with labels in file-name order, the stored grid, the sensors with their starts, thumbnails,
/// that the second ingest adds nothing, and the values of the image quality step.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn ingest_end_to_end_on_phone_28() {
    use parallaxcraft_pipeline::stages::c01_ingest::{ImageOutcome, read_inventory};
    use parallaxcraft_types::sensor::StartSource;

    let tmp = tempfile::tempdir().unwrap();
    let photos = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../fixtures/phone-28/photos")
        .canonicalize()
        .unwrap();
    let file = tmp.path().join("ingest.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
        photos.to_str().unwrap()
    );
    fs::write(&file, text).unwrap();
    let project = tmp.path().join("phone.pxc");

    // `images ingest` on a block with no source folder is refused before any job.
    let empty = tmp.path().join("empty.pxc");
    let (code, refused) = cli(&["project", "create", empty.to_str().unwrap(), "--request-id", "make"]);
    assert_eq!(code, 0, "{refused:#}");
    let (code, refused) = cli(&["images", "ingest", empty.to_str().unwrap(), "--request-id", "early"]);
    assert_eq!((code, refused["status"].as_str()), (2, Some("refused")), "{refused:#}");

    let started = std::time::Instant::now();
    let (code, result) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", "e2e-1"]);
    let first = started.elapsed();
    assert_eq!((code, result["status"].as_str()), (0, Some("ok")), "{result:#}");
    let counts = &result["counts"];
    assert_eq!(
        (
            counts["ingest.eligible_images"].as_u64(),
            counts["ingest.failures"].as_u64(),
            counts["ingest.examined_files"].as_u64()
        ),
        (Some(28), Some(0), Some(28)),
        "{result:#}"
    );

    let read = || {
        let p =
            parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "e2e")
                .unwrap();
        let (_, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
        let header = revision.block(1).unwrap().current_product("image_list", "block").unwrap().header;
        read_inventory(p.store(), &header).unwrap()
    };
    let inv = read();
    let labels: Vec<_> = inv.images.iter().map(|i| i.label.clone()).collect();
    let expected: Vec<_> = (5346..=5373).map(|n| format!("IMG_{n}")).collect();
    assert_eq!(labels, expected);
    for i in &inv.images {
        assert!(i.eligible && i.outcome == ImageOutcome::Ok, "{}", i.label);
        let c = &i.content;
        assert_eq!(
            (c.width, c.height, c.metadata.orientation.0, c.thumbnail_size),
            (4032, 3024, 6, [192, 256]),
            "{}",
            i.label
        );
    }
    // One sensor for the 28 photos, f by rule (2): IMG_5371 has a digital zoom of 504/503, which
    // is within 0.5 % of 1 and splits nothing (owner decision pxc-t1x).
    let f = 52.0 * 5040.0 / 43.2666;
    let sizes: Vec<_> = inv
        .sensors
        .iter()
        .map(|s| {
            assert_eq!(s.sensor.start_source, StartSource::Exif35mm);
            assert!((s.sensor.terms.f - f).abs() < 0.01, "f = {}", s.sensor.terms.f);
            assert!(s.split_by.is_empty(), "{:?}", s.split_by);
            inv.images.iter().filter(|i| i.sensor == s.sensor.id).count()
        })
        .collect();
    assert_eq!(sizes, [28]);

    // A second ingest by its command: it reads and hashes every photo again and adds nothing.
    let started = std::time::Instant::now();
    let (code, again) = cli(&["images", "ingest", project.to_str().unwrap(), "--request-id", "e2e-2"]);
    let second = started.elapsed();
    assert_eq!((code, again["status"].as_str()), (0, Some("ok")), "{again:#}");
    assert_eq!(read(), inv);

    // The optional image quality step by its command: every photo gets a score and a blur width.
    let (code, quality) = cli(&["images", "quality", project.to_str().unwrap(), "--request-id", "e2e-3"]);
    assert_eq!((code, quality["status"].as_str()), (0, Some("ok")), "{quality:#}");
    let (code, list) = cli(&["images", "list", project.to_str().unwrap()]);
    let rows = list["images"].as_array().unwrap();
    assert_eq!((code, rows.len()), (0, 28), "{list:#}");
    for r in rows {
        assert!(
            r["quality"] == "measured"
                && r["sharpness"].as_f64().is_some_and(|s| s > 0.0)
                && r["blur_px"].as_f64().is_some_and(|b| b > 0.0 && b < 10.0),
            "{r:#}"
        );
    }
    eprintln!(
        "phone-28 ingest: first run {first:.1?}, second run {second:.1?}, {} sensors",
        inv.sensors.len()
    );
}

/// M1-01 end to end on `synthetic-reference` (tier 1, nightly; `cargo test -p parallaxcraft-cli
/// -- --ignored ingest_end_to_end_on_synthetic_reference`): the rendered photos in place,
/// through a pipeline file and the CLI. Checks the inventory (19 images in two folders and the
/// root, the hidden, AppleDouble and system files left out with their reasons, whole regions),
/// the sensor of the renders with its start by rule (2), the
/// small photo with no Exif on a sensor of its own with no focal length, and the
/// sensor edits as a user makes them: a split by folder in a pipeline file and a fixed focal
/// length by `sensors set`, applied by the next ingest.
#[test]
#[ignore = "tier 1: synthetic-reference end to end"]
fn ingest_end_to_end_on_synthetic_reference() {
    use parallaxcraft_pipeline::stages::c01_ingest::{Inventory, read_inventory};
    use parallaxcraft_types::sensor::{FrameTerm, StartSource, TermState};

    let tmp = tempfile::tempdir().unwrap();
    let fixture =
        Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../fixtures/synthetic-reference");
    let photos = fixture.join("photos").canonicalize().unwrap();
    let truth: serde_json::Value =
        serde_json::from_slice(&fs::read(fixture.join("truth.json")).unwrap()).unwrap();
    let f_truth = truth["f_px"].as_f64().unwrap();
    let project = tmp.path().join("reference.pxc");
    let run = |name: &str, steps: &str, mode: &str| {
        let file = tmp.path().join(format!("{name}.toml"));
        let text = format!("version = 1\n[project]\npath = \"reference.pxc\"\nmode = \"{mode}\"\n{steps}");
        fs::write(&file, text).unwrap();
        let started = std::time::Instant::now();
        let (code, result) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", name]);
        assert_eq!((code, result["status"].as_str()), (0, Some("ok")), "{result:#}");
        started.elapsed()
    };
    let read = || -> Inventory {
        let p =
            parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "e2e")
                .unwrap();
        let (_, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
        let header = revision.block(1).unwrap().current_product("image_list", "block").unwrap().header;
        read_inventory(p.store(), &header).unwrap()
    };
    let ingest = "[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n";
    let add = format!(
        "[[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n",
        photos.to_str().unwrap()
    );
    let first = run("first", &format!("{add}{ingest}"), "create");

    let inv = read();
    assert_eq!(inv.images.len(), 19);
    let left_out: Vec<(&str, String)> = inv
        .files
        .iter()
        .filter_map(|f| match &f.outcome {
            parallaxcraft_pipeline::stages::c01_ingest::FileOutcome::Excluded { reason } => {
                Some((f.path.as_str(), reason.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        left_out,
        [
            (".hidden", "hidden".to_string()),
            ("nadir/._N_0001.jpg", "hidden".into()),
            ("nadir/thumbs.db", "system_file".into())
        ]
    );
    // The renders are 1600 × 1200; `loose_in_root` is a 64 × 48 photo with no Exif: a sensor of
    // its own, with no focal length.
    for i in &inv.images {
        assert!(i.eligible && i.mask.is_none(), "{}", i.label);
        let size = if i.label == "loose_in_root" { (64, 48) } else { (1600, 1200) };
        assert_eq!(
            (i.content.width, i.content.height, i.content.circle),
            (size.0, size.1, None),
            "{}",
            i.label
        );
    }
    let sensor_of = |inv: &Inventory, label: &str| {
        let image = inv.images.iter().find(|i| i.label == label).unwrap();
        inv.sensor(image.sensor).unwrap().clone()
    };
    assert_eq!(inv.sensors.len(), 2);
    let loose = sensor_of(&inv, "loose_in_root");
    assert_eq!(loose.sensor.start_source, StartSource::NoFocalLength);
    let sensor = sensor_of(&inv, "N_0001");
    let label = sensor.sensor.label.clone();
    let f0 = sensor.sensor.terms.f;
    assert_eq!(sensor.sensor.start_source, StartSource::Exif35mm);
    // Rule (2) from the 35 mm value the generator writes, 32 (from the width: 1400 / 1600 × 36 =
    // 31.5): 32 × 2000 ÷ 43.2666, 5.7 % from the rendered focal length, which orientation refines.
    let rule2 = 32.0 * 1600f64.hypot(1200.0) / 43.2666;
    assert!((f0 - rule2).abs() < 0.01, "f = {f0}, rule (2) {rule2}, rendered {f_truth}");

    // A split by folder in a pipeline file, then a fixed focal length by the CLI.
    let split =
        format!("[[step]]\nid = \"split\"\nkind = \"split_sensor\"\nsensor = {label:?}\nby = \"folder\"\n");
    run("split", &format!("{split}{ingest}"), "open");
    let inv = read();
    let sizes: Vec<(String, usize)> = inv
        .sensors
        .iter()
        .map(|s| (s.sensor.label.clone(), inv.images.iter().filter(|i| i.sensor == s.sensor.id).count()))
        .collect();
    // The nadir folder holds the first image of the sensor: it stays.
    assert_eq!(
        sizes,
        [(loose.sensor.label.clone(), 1), (label.clone(), 12), (format!("{label} / oblique"), 6)]
    );
    assert!(inv.sensors.iter().filter(|s| s.sensor.id != loose.sensor.id).all(|s| s.sensor.terms.f == f0));
    let oblique = format!("{label} / oblique");
    let args = ["sensors", "set", project.to_str().unwrap(), &oblique, "--value", "f=1400", "--fix", "f"];
    let (code, set) = cli(&args);
    assert_eq!((code, set["status"].as_str()), (0, Some("ok")), "{set:#}");
    let (code, again) = cli(&["images", "ingest", project.to_str().unwrap(), "--request-id", "after-set"]);
    assert_eq!((code, again["status"].as_str()), (0, Some("ok")), "{again:#}");
    let inv = read();
    let s = inv.sensors.iter().find(|s| s.sensor.label == oblique).unwrap();
    assert_eq!((s.sensor.terms.f, s.sensor.start_source), (1400.0, StartSource::User));
    assert_eq!(s.sensor.term_states.get(FrameTerm::F), TermState::FixedByUser);
    eprintln!("synthetic-reference ingest: first run {first:.1?}, f {f0:.1} px (rendered {f_truth})");
}

/// MVP-C2 end to end (tier 1, nightly; in release: `cargo test -p parallaxcraft-cli --release
/// -- --ignored match_end_to_end`): 27 photos of `phone-28` through a pipeline file (add,
/// ingest, match) and the CLI; the 28th photo by `images add`, `images ingest`, and
/// `images match`; then `images match` again. Checks the product checks of sparse §5 for
/// features, pairs, match and verify, and tracks; the exact feature limit; the tie-point
/// minimum and bound; 378 pairs; that the added photo computes only its features and its 27
/// pairs; and that an unchanged run computes nothing.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn match_end_to_end_on_phone_28() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::time::Instant;

    use parallaxcraft_artifact::container::ReadBudget;
    use parallaxcraft_artifact::matches::{
        Candidates, FeatureSet, LinkState, PairState, Verified, VerifyOutcome,
    };
    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_pipeline::stages::c02_match::{read_matches, start_calibration};
    use parallaxcraft_store::ArtifactStore;

    // The product's default GPU setting (`auto`): the features on the GPU of the node.
    let cli = |args: &[&str]| cli(&[&["--gpu", "auto"][..], args].concat());

    let tmp = tempfile::tempdir().unwrap();
    let photos = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../fixtures/phone-28/photos")
        .canonicalize()
        .unwrap();
    let photos_arg = photos.to_str().unwrap();
    let names: Vec<String> = (5346..=5373).map(|n| format!("IMG_{n}.jpeg")).collect();
    let file = tmp.path().join("match.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {photos_arg:?}\nfiles = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n",
        &names[..27]
    );
    fs::write(&file, text).unwrap();
    let project = tmp.path().join("phone.pxc");
    let p = project.to_str().unwrap();
    let c02 = |r: &serde_json::Value| -> serde_json::Value {
        r["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c02").cloned().unwrap()
    };

    let started = Instant::now();
    let (code, first) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", "e2e-1"]);
    let t_first = started.elapsed();
    assert_eq!((code, first["status"].as_str()), (0, Some("ok")), "{first:#}");
    assert_eq!(first["counts"]["match.attempted_pairs"].as_u64(), Some(351), "{first:#}");

    // The 28th photo: its features and its 27 pairs, then tracks and selection; nothing else.
    let (code, r) = cli(&["images", "add", p, photos_arg, &names[27], "--request-id", "add-28"]);
    assert_eq!(code, 0, "{r:#}");
    let (code, r) = cli(&["images", "ingest", p, "--request-id", "ingest-28"]);
    assert_eq!((code, r["status"].as_str()), (0, Some("ok")), "{r:#}");
    let started = Instant::now();
    let (code, added) = cli(&["images", "match", p, "--request-id", "match-28"]);
    let t_added = started.elapsed();
    assert_eq!((code, added["status"].as_str()), (0, Some("ok")), "{added:#}");
    // Computed: the new image's features and global descriptor, the pair list, one match group
    // for the 27 new pairs, their verifications in one task (VERIFY_PAIRS, 64 pairs), the tracks
    // and the selection: 8 attempts. Every other planned item (a reused feature set, descriptor,
    // pair or verification) is a cache hit, and all hits of a planning round go out in one
    // durable step (pxc-rmyt: the 28th photo took 36.6 s CPU with one record per hit).
    let speed = &c02(&added)["speed"];
    assert_eq!(
        (speed["attempts"].as_u64(), c02(&added)["skipped"].as_u64()),
        (Some(8), Some(0)),
        "{added:#}"
    );

    // Unchanged inputs: nothing runs, and the product is the same.
    let started = Instant::now();
    let (code, again) = cli(&["images", "match", p, "--request-id", "match-again"]);
    let t_again = started.elapsed();
    assert_eq!((code, c02(&again)["tasks"].as_u64()), (0, Some(0)), "{again:#}");
    assert_eq!(c02(&again)["published"], c02(&added)["published"]);

    // The product checks (sparse §5) of the current product.
    let project =
        parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "e2e")
            .unwrap();
    let (_, revision) = project.current_revision(&project.replay().unwrap()).unwrap();
    let block = revision.block(1).unwrap();
    let store = project.store();
    let inv = read_inventory(store, &block.current_product("image_list", "block").unwrap().header).unwrap();
    let m = read_matches(store, &block.current_product("matches", "block").unwrap().header).unwrap();
    let budget = ReadBudget { bytes: 1 << 30 };
    let get = |name: &parallaxcraft_types::ContentHash| store.get(name, &budget).unwrap();
    assert_eq!((m.pairs.images.len(), m.pairs.pairs.len()), (28, 378));

    // Features: of the pinned bytes and region; exactly N = 1,000 per megapixel key points (or
    // all that were detected); valid location ids; positions in the stored grid; finite scales.
    let limit = (4032u64 * 3024 / 1000).clamp(4_000, 40_000);
    let mut sets = BTreeMap::new();
    for ti in &m.tracks.header.images {
        let image = inv.image(ti.image).unwrap();
        let name = ti.features.unwrap();
        let set = FeatureSet::decode(&get(&name), &name, &budget).unwrap();
        assert_eq!(
            (set.header.source, set.header.region, set.header.limit),
            (image.content.hash, image.region, limit)
        );
        // The default detection size, 1/2 (sparse §5.2 "Image size for detection").
        assert!(set.header.method.ends_with(" size=1/2"), "{}", set.header.method);
        assert_eq!(set.keypoints.len() as u64, limit.min(set.header.detected), "{}", image.label);
        assert_eq!((ti.keypoints as usize, ti.locations), (set.keypoints.len(), set.header.locations));
        let (w, h) = (image.content.width as f32, image.content.height as f32);
        for k in &set.keypoints {
            let inside = k.x >= -0.5 && k.x < w - 0.5 && k.y >= -0.5 && k.y < h - 0.5;
            assert!(inside && k.location < ti.locations && k.sigma > 0.0, "{}: {k:?}", image.label);
        }
        sets.insert(ti.image, set);
    }

    // Match and verify: valid location references; the start calibration used; verified pairs
    // with their support kind, a link (accepted, or provisional with its critical evidence), and
    // inliers among their candidates but for the guided ones; unresolved pairs with their
    // reason. No pair is absent.
    let mut linked = BTreeSet::new();
    let (mut guided, mut provisional) = (0u64, 0u64);
    // The pairs of the blurred view IMG_5367 that C5 needs (pxc-vdwl): reported.
    let label = |id| inv.image(id).map(|i| i.label.clone()).unwrap_or_default();
    let mut blurred = Vec::new();
    for pr in &m.tracks.header.pairs {
        let (a, b) = (&sets[&pr.a], &sets[&pr.b]);
        let name = pr.candidates.unwrap();
        let c = Candidates::decode(&get(&name), &name, &budget).unwrap();
        for cm in &c.matches {
            assert_eq!(a.keypoints[cm.feature_a as usize].location, cm.location_a);
            assert_eq!(b.keypoints[cm.feature_b as usize].location, cm.location_b);
        }
        let name = pr.verified.unwrap();
        let v = Verified::decode(&get(&name), &name, &budget).unwrap();
        let start = |id| start_calibration(&inv, inv.image(id).unwrap());
        assert_eq!((&v.header.calibration_a, &v.header.calibration_b), (&start(pr.a), &start(pr.b)));
        let candidates: BTreeSet<_> = c.matches.iter().collect();
        let flagged = |k: usize| v.guided.get(k).copied().unwrap_or(false);
        let (la, lb) = (label(pr.a), label(pr.b));
        let other = if la.contains("5367") { &lb } else { &la };
        if (la.contains("5367") || lb.contains("5367"))
            && ["5365", "5366", "5353"].iter().any(|n| other.contains(n))
        {
            let g = v.guided.iter().filter(|g| **g).count();
            blurred.push(format!(
                "{other}: {} candidates, {} inliers ({g} guided)",
                c.matches.len(),
                v.inliers.len()
            ));
        }
        assert!(v.inliers.iter().enumerate().all(|(k, i)| flagged(k) || candidates.contains(i)));
        if let VerifyOutcome::Verified { support, inliers, .. } = &v.header.outcome {
            assert_eq!((pr.state, pr.support, pr.inliers), (PairState::Verified, Some(*support), *inliers));
            assert_eq!(v.inliers.len(), *inliers as usize);
            assert_eq!(pr.guided, v.guided.iter().filter(|g| **g).count() as u32);
            match pr.link {
                Some(LinkState::Accepted) => assert!(pr.critical.is_none()),
                Some(LinkState::Provisional) => {
                    assert!(pr.critical.is_some());
                    provisional += 1;
                }
                None => panic!("a verified pair with no link"),
            }
            guided += u64::from(pr.guided);
            linked.extend([pr.a, pr.b]);
        } else {
            assert_eq!(pr.state, PairState::Unresolved);
            assert!(pr.reason.is_some() && pr.link.is_none());
        }
    }
    // Reported, not a product check: the images with no verified pair, with their key point
    // counts (Lowe's contrast threshold left six soft images unlinked; with threshold 0 none
    // is: pxc-jm3).
    let unlinked: Vec<String> = m
        .tracks
        .header
        .images
        .iter()
        .filter(|i| !linked.contains(&i.image))
        .map(|i| format!("{} ({} key points)", inv.image(i.image).unwrap().label, i.keypoints))
        .collect();
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    for pr in &m.tracks.header.pairs {
        *reasons.entry(pr.reason.as_deref().unwrap_or("verified")).or_default() += 1;
    }

    // Tracks: each observation is the position of its location (one per image in a track is
    // checked by the reader).
    let t = &m.tracks;
    for o in &t.observations {
        let image = &t.header.images[o.image as usize];
        let first = sets[&image.image].keypoints.iter().find(|k| k.location == o.location).unwrap();
        assert_eq!((o.x, o.y), (first.x, first.y));
    }

    // Selection: at least min(M, its tracks) per image, at most Σ min(M, its tracks) in all; a
    // stationary candidate takes no part.
    let tie = 4_000u32;
    let mut tracks_of = [0u32; 28];
    let mut kept_of = [0u32; 28];
    for (n, &(first, len)) in t.spans.iter().enumerate() {
        if t.stationary.get(n).copied().unwrap_or(false) {
            assert!(!m.selection.selected[n], "a stationary candidate is selected");
            continue;
        }
        for o in &t.observations[first as usize..(first + len) as usize] {
            tracks_of[o.image as usize] += 1;
            kept_of[o.image as usize] += u32::from(m.selection.selected[n]);
        }
    }
    let kept = m.selection.selected.iter().filter(|s| **s).count() as u64;
    let bound: u64 = tracks_of.iter().map(|&n| u64::from(tie.min(n))).sum();
    assert!((0..28).all(|i| kept_of[i] >= tie.min(tracks_of[i])) && kept <= bound, "{kept} > {bound}");

    let counts = &added["counts"];
    let count = |k: &str| counts[format!("match.{k}")].as_u64().unwrap_or_default();
    let range =
        sets.values().map(|s| s.keypoints.len()).fold((usize::MAX, 0), |(lo, hi), n| (lo.min(n), hi.max(n)));
    eprintln!(
        "phone-28 match: 27 photos {t_first:.1?} (with ingest), the 28th {t_added:.1?}, unchanged {t_again:.1?}; \
         key points {range:?} per image (N = {limit}); pairs {} verified, {} unresolved; verified matches {}; \
         guided matches {guided}, provisional links {provisional}, stationary tracks {}; \
         tracks {}, observations {}, selected {kept} (bound {bound}); components {}, weak cuts {}; \
         pair outcomes {reasons:?}; {} images with no verified pair: {unlinked:?}; IMG_5367 with {blurred:?}",
        count("verified_pairs"),
        count("unresolved_pairs"),
        count("verified_matches"),
        t.stationary.iter().filter(|s| **s).count(),
        count("tracks"),
        count("observations"),
        count("components"),
        count("weak_cuts"),
        unlinked.len(),
    );
}

/// pxc-it07 (tier 1, `Swarm/jobs.py run`): the 20 renders of `synthetic-object` through ingest
/// and match. The object turns in front of a fixed backdrop, so the backdrop's tracks stay at one
/// position on the one sensor: C2 marks them stationary candidates (pxc-l07 counted 1,774 of
/// 1,990 tracks static), and the selection leaves them out. With the masks imported and the mask
/// for key points on, the backdrop gives no key point, so no track is stationary.
#[test]
#[ignore = "tier 1: synthetic-object through C1 and C2"]
fn match_end_to_end_on_synthetic_object() {
    use parallaxcraft_pipeline::stages::c02_match::read_matches;

    let cli = |args: &[&str]| cli(&[&["--gpu", "off"][..], args].concat());
    let tmp = tempfile::tempdir().unwrap();
    let fixture =
        Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../fixtures/synthetic-object");
    let photos = fixture.join("photos").canonicalize().unwrap();
    let masks = fixture.join("masks").canonicalize().unwrap();
    let run = |name: &str, setup: &str, params: &str| {
        let file = tmp.path().join(format!("{name}.toml"));
        let text = format!(
            "version = 1\n[project]\npath = \"{name}.pxc\"\nmode = \"create\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n{setup}\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n{params}",
            photos.to_str().unwrap()
        );
        fs::write(&file, text).unwrap();
        let started = std::time::Instant::now();
        let (code, result) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", name]);
        assert_eq!((code, result["status"].as_str()), (0, Some("ok")), "{result:#}");
        let elapsed = started.elapsed();
        let p = parallaxcraft_project::Project::open(
            &tmp.path().join(format!("{name}.pxc")),
            parallaxcraft_project::OpenMode::ReadOnly,
            "e2e",
        )
        .unwrap();
        let (_, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
        let header = revision.block(1).unwrap().current_product("matches", "block").unwrap().header;
        let m = read_matches(p.store(), &header).unwrap();
        let stationary = m.tracks.stationary.iter().filter(|s| **s).count();
        let selected = (0..m.tracks.spans.len())
            .filter(|&k| m.tracks.stationary.get(k).copied().unwrap_or(false) && m.selection.selected[k])
            .count();
        assert_eq!(selected, 0, "{name}: a stationary candidate is selected");
        let keypoints: u64 = m.tracks.header.images.iter().map(|i| u64::from(i.keypoints)).sum();
        eprintln!(
            "synthetic-object {name}: {elapsed:.1?}; key points {keypoints}; tracks {}, stationary {stationary}; \
             counts {}",
            m.tracks.spans.len(),
            result["counts"]
        );
        (m.tracks.spans.len(), stationary, keypoints)
    };
    let (tracks, stationary, keypoints) = run("plain", "", "");
    assert!(stationary * 2 > tracks, "the backdrop is most of the tracks: {stationary} of {tracks}");
    let setup = format!(
        "[[step]]\nid = \"masks\"\nkind = \"import_masks\"\nfolder = {:?}\npattern = \"{{filename}}_mask.png\"\n",
        masks.to_str().unwrap()
    );
    let (_, masked_stationary, masked_keypoints) =
        run("masked", &setup, "params = { mask_keypoints = \"on\" }\n");
    assert!(masked_keypoints < keypoints, "{masked_keypoints} of {keypoints}");
    assert!(masked_stationary * 20 < stationary, "the masks keep the backdrop out: {masked_stationary}");
}

/// Trial T-MATCH-0, its single-workstation part on `phone-28` (M1-16; plans/fv/sparse.md §5.4
/// "The default search is chosen by measurement"). Tier 1, on a real GPU:
/// `Swarm/jobs.py run --gpu -- <the release test binary> --ignored --nocapture t_match_0`.
///
/// The 28 photos through ingest, match and orient (`--gpu auto`) three times: the full exact
/// search (production), and the strong subset ranked by key point size and by response, then
/// guided matching (the internal policies of `parallaxcraft_match::subset`, through
/// `PXC_TRIAL_SEARCH_POLICY`). For each subset run, the truth tests against the exact run: the
/// verified pairs (the known overlaps of this set), the exact run's critical links (bridges, weak
/// cuts, long loops) still verified, and the orientation (the phone-28 condition and the
/// differences to the reference run). Then the cost of each part, per pair, on the exact run's
/// feature sets: the exact search on the GPU (all pairs in one group) and on one CPU thread (a
/// sample), the subset search, the first verification, guided matching (whose share of C2 says
/// whether it needs a GPU form), and the fallback. Prints the table of sparse §5.4; it asserts
/// only that every run ends and that the exact run passes the phone-28 condition. Both parts
/// together run over the 15 minutes of a GPU job, so they are two jobs: by default the three runs
/// and the truth tests (about 7 minutes), with `PXC_T_MATCH_0_POLICIES=exact_full/1` the exact run
/// and the costs. The CPU class (pxc-psbs) is a CPU job of about 2 minutes, `PXC_T_MATCH_0_GPU=off
/// PXC_T_MATCH_0_POLICIES=exact_full/1,shortlist/1`: the exact search against the shortlist search.
#[test]
#[ignore = "tier 1: phone-28 on a real GPU (trial T-MATCH-0)"]
fn t_match_0_on_phone_28() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::time::Instant;

    use parallaxcraft_artifact::container::ReadBudget;
    use parallaxcraft_artifact::matches::{Candidates, PairState, Verified, VerifyOutcome};
    use parallaxcraft_eval::cases::{Measured, RunOutput, poses_check};
    use parallaxcraft_eval::record::{State, judge};
    use parallaxcraft_match::{guided, search, search_gpu, subset, verify};
    use parallaxcraft_pipeline::stages::c02_match::{TRIAL_SEARCH_POLICY_ENV, read_features, read_matches};
    use parallaxcraft_store::ArtifactStore as _;
    use parallaxcraft_types::ContentHash;

    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let manifest = parallaxcraft_eval::manifest::load_named(&repo, "phone-28").unwrap();
    let budget = ReadBudget { bytes: 1 << 30 };
    // `PXC_T_MATCH_0_POLICIES` (a comma list, the exact one first) splits the trial into GPU
    // jobs under the job limit: `exact_full/1` alone gives the exact run and the costs.
    let chosen = std::env::var("PXC_T_MATCH_0_POLICIES").ok();
    let chosen = chosen.as_deref().unwrap_or("exact_full/1,subset_size/1,subset_response/1");
    let policies: Vec<&str> = chosen.split(',').collect();
    let gpu = std::env::var("PXC_T_MATCH_0_GPU").unwrap_or_else(|_| "auto".into());
    assert_eq!(policies.first(), Some(&"exact_full/1"), "the trial needs the exact run");
    // Per policy: verified pairs with their inliers, critical pairs, counts, c02 speed, C3 values.
    struct Outcome {
        verified: BTreeMap<(u64, u64), (u64, u64)>,
        critical: BTreeSet<(u64, u64)>,
        fallbacks: usize,
        subset_pairs: usize,
        line: String,
        project: std::path::PathBuf,
    }
    let mut outcomes = Vec::new();
    for &policy in &policies {
        let name = policy.split('/').next().unwrap();
        let file = tmp.path().join(format!("{name}.toml"));
        let text = format!(
            "version = 1\n[project]\npath = \"{name}.pxc\"\nmode = \"create\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
             [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n",
            photos.to_str().unwrap()
        );
        fs::write(&file, text).unwrap();
        let data = tempfile::tempdir().unwrap();
        let mut command = program(data.path());
        command.env(TRIAL_SEARCH_POLICY_ENV, policy);
        let started = Instant::now();
        let out = command
            .args(["--gpu", &gpu, "pipeline", "run", file.to_str().unwrap(), "--request-id", name])
            .output()
            .unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let run: serde_json::Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
            .unwrap();
        let stage =
            |s: &str| run["stages"].as_array().unwrap().iter().find(|x| x["stage"] == s).cloned().unwrap();
        let (c02, c03) = (stage("c02"), stage("c03"));
        assert!(out.status.success() && c02["outcome"] == "ok", "{policy}: {run:#}");
        let output = RunOutput {
            project: tmp.path().join(format!("{name}.pxc")),
            result: serde_json::from_value(run.clone()).unwrap(),
            seconds,
        };
        let values = match poses_check(&output, &[repo.join("fixtures/phone-28/reference-run")]) {
            Measured::Values(v) => v,
            other => panic!("{policy}: {other:?}"),
        };
        let (state, _) = judge("poses", &values, &manifest.thresholds);
        let project = parallaxcraft_project::Project::open(
            &output.project,
            parallaxcraft_project::OpenMode::ReadOnly,
            "e2e",
        )
        .unwrap();
        let store = project.store();
        let published: ContentHash = c02["published"].as_str().unwrap().parse().unwrap();
        let m = read_matches(store, &published).unwrap();
        let mut o = Outcome {
            verified: BTreeMap::new(),
            critical: BTreeSet::new(),
            fallbacks: 0,
            subset_pairs: 0,
            line: String::new(),
            project: output.project.clone(),
        };
        for p in &m.tracks.header.pairs {
            let key = (p.a.0, p.b.0);
            if let Some(c) = p.candidates {
                let c = Candidates::decode(&store.get(&c, &budget).unwrap(), &c, &budget).unwrap();
                o.subset_pairs +=
                    usize::from(subset::kind_of(&c.header.search).unwrap() != subset::Kind::ExactFull);
            }
            if let Some(v) = p.verified {
                let v = Verified::decode(&store.get(&v, &budget).unwrap(), &v, &budget).unwrap();
                o.fallbacks += usize::from(v.header.fallback.is_some());
            }
            if p.state == PairState::Verified {
                o.verified.insert(key, (u64::from(p.inliers), u64::from(p.guided)));
            }
            if p.critical.is_some() {
                o.critical.insert(key);
            }
        }
        let speed = &c02["speed"];
        o.line = format!(
            "{policy}: {seconds:.1} s; c02 wall {} ms, cpu {} ms, gpu {} ms, ran on {}; {} pairs by another search, {} fallbacks; \
             verified pairs {}, matches {:?}, guided {}, tracks {:?}; c03 {} {:?}; phone-28 condition {state:?}; values {values:?}",
            speed["wall_ms"],
            speed["cpu_ms"],
            speed["gpu_ms"],
            c02["ran_on"],
            o.subset_pairs,
            o.fallbacks,
            o.verified.len(),
            run["counts"]["match.verified_matches"],
            o.verified.values().map(|v| v.1).sum::<u64>(),
            run["counts"]["match.tracks"],
            c03["outcome"],
            c03["speed"]["wall_ms"],
        );
        eprintln!("T-MATCH-0 {}", o.line);
        if policy == policies[0] {
            assert_eq!(state, State::Passed, "the exact run passes the phone-28 condition");
        }
        drop(project);
        outcomes.push(o);
    }
    // The truth tests of each subset run against the exact run.
    let exact = &outcomes[0];
    for (policy, o) in policies.iter().zip(&outcomes).skip(1) {
        let lost: Vec<_> = exact.verified.keys().filter(|k| !o.verified.contains_key(k)).collect();
        let gained: Vec<_> = o.verified.keys().filter(|k| !exact.verified.contains_key(k)).collect();
        let critical_lost: Vec<_> = exact.critical.iter().filter(|k| !o.verified.contains_key(k)).collect();
        let (mut fewer, mut sum_exact, mut sum_subset) = (0, 0u64, 0u64);
        for (k, (n, _)) in &exact.verified {
            if let Some((m, _)) = o.verified.get(k) {
                sum_exact += *n;
                sum_subset += *m;
                fewer += usize::from(m < n);
            }
        }
        eprintln!(
            "T-MATCH-0 truth {policy}: verified pairs lost {lost:?}, gained {gained:?}; of {} critical links of the \
             exact run lost {critical_lost:?}; on the shared pairs inliers {sum_subset} against {sum_exact} \
             ({fewer} pairs with fewer)",
            exact.critical.len()
        );
    }

    // The cost of each part, per pair, on the exact run's feature sets (the second job).
    if policies.len() > 1 {
        return;
    }
    let project = parallaxcraft_project::Project::open(
        &exact.project,
        parallaxcraft_project::OpenMode::ReadOnly,
        "e2e",
    )
    .unwrap();
    let (_, revision) = project.current_revision(&project.replay().unwrap()).unwrap();
    let block = revision.block(1).unwrap();
    let store = project.store();
    let m = read_matches(store, &block.current_product("matches", "block").unwrap().header).unwrap();
    let images: Vec<_> = m.tracks.header.images.iter().map(|i| i.features.unwrap()).collect();
    let sets: Vec<_> = images.iter().map(|f| read_features(store, f, false).unwrap()).collect();
    let index = |f| images.iter().position(|i| *i == f).unwrap();
    let never = || false;
    let mut pairs = Vec::new();
    let mut starts = Vec::new();
    for p in &m.tracks.header.pairs {
        let Some(v) = p.verified else { continue };
        let v = Verified::decode(&store.get(&v, &budget).unwrap(), &v, &budget).unwrap();
        pairs.push((index(v.header.features_a), index(v.header.features_b)));
        starts.push((v.header.calibration_a, v.header.calibration_b));
    }
    let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto).unwrap();
    let refs: Vec<_> = sets.iter().collect();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let _ = search_gpu::search_pairs(&runner, &refs, &pairs[..1], &cancel).unwrap();
    let t = Instant::now();
    let (exact_found, _) = search_gpu::search_pairs(&runner, &refs, &pairs, &cancel).unwrap();
    let gpu_exact = t.elapsed().as_secs_f64();
    let gpu_bytes: u64 = sets.iter().map(search_gpu::uploaded_bytes).sum();
    let sample: Vec<usize> = (0..pairs.len()).step_by(12).collect();
    let t = Instant::now();
    for &k in &sample {
        let (i, j) = pairs[k];
        let _ = search::search(&sets[i], &sets[j], search::Tiles::default(), &never).unwrap();
    }
    let cpu_exact = t.elapsed().as_secs_f64() / sample.len() as f64;
    let mut rows = Vec::new();
    for rank in [subset::Rank::Size, subset::Rank::Response] {
        let (mut t_subset, mut t_verify, mut t_guided, mut t_fallback, mut n_fallback) =
            (0.0, 0.0, 0.0, 0.0, 0);
        let (mut t_verify_exact, mut t_guided_exact, mut t_band) = (0.0, 0.0, 0.0);
        let mut guided_pairs = 0;
        for (k, &(i, j)) in pairs.iter().enumerate() {
            let (a, b) = (&sets[i], &sets[j]);
            let (ca, cb) = (&starts[k].0, &starts[k].1);
            let cam = |c: &Option<_>| c.as_ref().and_then(verify::camera);
            let (cam_a, cam_b) = (cam(ca), cam(cb));
            let va = verify::View {
                camera: cam_a.as_ref(),
                points: &a.keypoints,
                width: a.header.width,
                height: a.header.height,
            };
            let vb = verify::View {
                camera: cam_b.as_ref(),
                points: &b.keypoints,
                width: b.header.width,
                height: b.header.height,
            };
            let settings = verify::Settings::default();
            // The exact path: verification and guided matching of the exact candidates.
            let t = Instant::now();
            let (first, models) = verify::verify_models(&exact_found[k], &va, &vb, 7, &settings);
            t_verify_exact += t.elapsed().as_secs_f64();
            let verified = matches!(first.outcome, VerifyOutcome::Verified { .. });
            // The band search alone (the part a GPU form would take); the rest of the second
            // pass is the merge and the second verification.
            if let (true, Some(ca), Some(cb)) = (verified, cam_a.as_ref(), cam_b.as_ref()) {
                let lone = guided::lone_reference(&first.inliers);
                let t = Instant::now();
                let _ = guided::search(a, b, ca, cb, &first.outcome, lone, &never);
                t_band += t.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            let _ = guided::second_pass(
                &exact_found[k],
                (a, b),
                (&va, &vb),
                first,
                models.as_ref(),
                7,
                &settings,
                &never,
            );
            if verified {
                t_guided_exact += t.elapsed().as_secs_f64();
                guided_pairs += 1;
            }
            if cam_a.is_none() || cam_b.is_none() {
                continue;
            }
            // The subset path.
            let n = (subset::subset_size(a.header.limit), subset::subset_size(b.header.limit));
            let t = Instant::now();
            let found = subset::search(a, b, n, rank, &never).unwrap();
            t_subset += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (first, models) = verify::verify_models(&found, &va, &vb, 7, &settings);
            t_verify += t.elapsed().as_secs_f64();
            let (found, (first, models)) = if matches!(first.outcome, VerifyOutcome::Verified { .. }) {
                (found, (first, models))
            } else {
                // The fallback's exact search is the GPU result above (the same candidates; its
                // time is the GPU search a pair); its verification is timed here.
                n_fallback += 1;
                let all = exact_found[k].clone();
                let t = Instant::now();
                let again = verify::verify_models(&all, &va, &vb, 7, &settings);
                t_fallback += t.elapsed().as_secs_f64();
                (all, again)
            };
            let t = Instant::now();
            let _ =
                guided::second_pass(&found, (a, b), (&va, &vb), first, models.as_ref(), 7, &settings, &never);
            t_guided += t.elapsed().as_secs_f64();
        }
        rows.push(format!(
            "{rank:?}: subset search {:.1} ms a pair, first verification {:.1} ms, guided {:.1} ms, {n_fallback} \
             fallbacks, their verification {:.1} ms each (the search: the GPU exact search a pair); exact path: verification {:.1} ms, guided {:.1} ms \
             a verified pair ({guided_pairs} pairs, {:.1} s in all; of it the band search {:.1} ms a pair)",
            1e3 * t_subset / pairs.len() as f64,
            1e3 * t_verify / pairs.len() as f64,
            1e3 * t_guided / pairs.len() as f64,
            1e3 * t_fallback / n_fallback.max(1) as f64,
            1e3 * t_verify_exact / pairs.len() as f64,
            1e3 * t_guided_exact / guided_pairs.max(1) as f64,
            t_guided_exact,
            1e3 * t_band / guided_pairs.max(1) as f64,
        ));
    }
    eprintln!(
        "T-MATCH-0 cost ({} pairs, device {}): exact search on the GPU {:.1} ms a pair ({gpu_exact:.2} s in one group, \
         {:.0} MB of descriptors on the device), on one CPU thread {:.0} ms a pair ({} sampled)",
        pairs.len(),
        runner.info().line(),
        1e3 * gpu_exact / pairs.len() as f64,
        gpu_bytes as f64 / 1e6,
        1e3 * cpu_exact,
        sample.len(),
    );
    for r in rows {
        eprintln!("T-MATCH-0 cost {r}");
    }
}

fn project_arg(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// The range of the threshold is the one of the engine in the CLI too: 0 and 256 are refused
/// (exit code 2) and no project record is written; 1 and 255 are saved. A query of a cloud that
/// is not there, or with a value out of range, is refused as well.
#[test]
fn threshold_range_holds_in_the_cli() {
    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("p.pxc");
    let p = project_arg(&project);
    assert_eq!(cli(&["project", "create", p, "--request-id", "make"]).0, 0);
    for bad in ["0", "256"] {
        let (code, r) = cli(&["threshold", "save", p, "--value", bad, "--request-id", "bad"]);
        assert_eq!((code, r["status"].as_str()), (2, Some("refused")), "{bad}: {r:#}");
    }
    let (code, r) = cli(&["threshold", "save", p, "--value", "255", "--request-id", "top"]);
    assert_eq!(
        (code, r["edits"][0]["changed"].as_bool(), r["edits"][0]["value"].as_str()),
        (0, Some(true), Some("255")),
        "{r:#}"
    );
    let (code, r) = cli(&["threshold", "save", p, "--value", "1", "--request-id", "bottom"]);
    assert_eq!((code, r["edits"][0]["value"].as_str()), (0, Some("1")), "{r:#}");
    let nothing = "0".repeat(64);
    for args in [
        ["cloud", "histogram", p, &nothing, "--value", "5"],
        ["cloud", "histogram", p, &nothing, "--value", "0"],
    ] {
        let (code, r) = cli(&args);
        assert_eq!((code, r["status"].as_str()), (2, Some("refused")), "{r:#}");
    }
}

/// The deterministic support counts of the snapshot cloud: 1 to 40, many points at the low end.
fn supports(n: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let u = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f64 / (1u64 << 24) as f64;
            1 + (u * u * 39.0) as u8
        })
        .collect()
}

/// MVP-C7 end to end on `phone-28`, through the pipeline file and the CLI as a user runs it: the
/// photos are ingested for real (28 images) and the threshold is a setup edit before the job. The
/// result names the edit; a second request with the same value makes no revision; a changed value
/// does; the query of a dense cloud gives a histogram that sums to the point count, counts that
/// equal an independent count, and pages that join to the kept points. MVP-C6 has not landed, so
/// the cloud is a snapshot of 3 000 points that the test publishes (said in the close reason).
#[test]
#[ignore = "tier 1: phone-28; the dense cloud is a snapshot until MVP-C6 lands"]
fn c07_phone28_threshold_and_cloud_queries() {
    use parallaxcraft_engine::harness::publish_cloud_snapshot;
    use parallaxcraft_engine::{Engine, Execution};
    use parallaxcraft_pointcloud::block::PointBlock;
    use parallaxcraft_project::OpenMode;

    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    // The first file adds the photos; a file for the open project does not add them again.
    let file = |name: &str, mode: &str, value: u32| {
        let add = if mode == "create" {
            format!(
                "[[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\n",
                photos.to_str().unwrap()
            )
        } else {
            String::new()
        };
        let text = format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"{mode}\"\n\n{add}[[step]]\nid = \"threshold\"\nkind = \"confidence_threshold\"\nvalue = {value}\n\n[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n"
        );
        let path = tmp.path().join(name);
        fs::write(&path, text).unwrap();
        path
    };
    let project = tmp.path().join("p.pxc");
    let p = project_arg(&project);

    let started = std::time::Instant::now();
    let first = file("first.toml", "create", 5);
    let (code, run) = cli(&["pipeline", "run", project_arg(&first), "--request-id", "run-1"]);
    assert_eq!((code, run["status"].as_str()), (0, Some("ok")), "{run:#}");
    let edit = run["edits"].as_array().unwrap().iter().find(|e| e["kind"] == "confidence_threshold").unwrap();
    assert_eq!(
        (edit["step"].as_str(), edit["value"].as_str(), edit["changed"].as_bool()),
        (Some("threshold"), Some("5"), Some(true)),
        "{run:#}"
    );
    let revision = edit["revision"].as_str().unwrap().to_string();
    let stages = run["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 1, "C7 is a setup edit, not a job step: {run:#}");
    assert_eq!((stages[0]["stage"].as_str(), stages[0]["outcome"].as_str()), (Some("c01"), Some("ok")));
    assert_eq!(run["counts"]["ingest.eligible_images"].as_u64(), Some(28), "{run:#}");

    // The same value in a second request: no revision. The edit names the head that holds the
    // value, the one that the first run left (its job published the image list after the edit).
    let head = || {
        let p = parallaxcraft_project::Project::open(&project, OpenMode::ReadOnly, "test").unwrap();
        p.current_revision(&p.replay().unwrap()).unwrap().0.to_hex()
    };
    let left_by_first = head();
    let second = file("second.toml", "open", 5);
    let (code, again) = cli(&["pipeline", "run", project_arg(&second), "--request-id", "run-2"]);
    assert_eq!(code, 0, "{again:#}");
    let edit =
        again["edits"].as_array().unwrap().iter().find(|e| e["kind"] == "confidence_threshold").unwrap();
    assert_eq!(
        (edit["changed"].as_bool(), edit["revision"].as_str()),
        (Some(false), Some(left_by_first.as_str())),
        "{again:#}"
    );

    // The cloud snapshot: 3 blocks, 3 000 points.
    let counts = supports(3000);
    let blocks: Vec<PointBlock> = counts
        .chunks(1000)
        .map(|c| PointBlock {
            position: (0..c.len()).map(|i| [i as f64, 0.0, 1.0]).collect(),
            normal: vec![[0.0, 0.0, 1.0]; c.len()],
            colour: vec![[200, 100, 50]; c.len()],
            support: c.to_vec(),
        })
        .collect();
    let cloud = {
        let mut engine =
            Engine::open(&project, OpenMode::Write, "test", Execution::Threads { slots: 1 }).unwrap();
        publish_cloud_snapshot(&mut engine, &blocks, true, "cloud-snapshot").unwrap().to_hex()
    };
    let (code, q) = cli(&["cloud", "histogram", p, &cloud]);
    assert_eq!((code, q["threshold"].as_u64()), (0, Some(5)), "the saved value is the threshold: {q:#}");
    let sum: u64 = q["histogram"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).sum();
    let kept = counts.iter().filter(|s| **s >= 5).count() as u64;
    assert_eq!(
        (sum, q["counts"]["total"].as_u64(), q["counts"]["kept"].as_u64(), q["counts"]["below"].as_u64()),
        (3000, Some(3000), Some(kept), Some(3000 - kept)),
        "{q:#}"
    );

    // Pages through the CLI join to the kept points, each once and in order.
    let mut keys = Vec::new();
    let mut from: Option<String> = None;
    loop {
        let mut args = vec!["cloud", "points", p, &cloud, "--limit", "400"];
        if let Some(f) = &from {
            args.extend(["--from", f]);
        }
        let (code, page) = cli(&args);
        assert_eq!(code, 0, "{page:#}");
        for pt in page["points"].as_array().unwrap() {
            assert!(pt["support"].as_u64().unwrap() >= 5);
            keys.push(pt["key"].as_str().unwrap().to_string());
        }
        match page["next"].as_str() {
            Some(n) => from = Some(n.to_string()),
            None => break,
        }
    }
    assert_eq!(keys.len() as u64, kept);
    let mut sorted = keys.clone();
    sorted.dedup();
    assert_eq!(sorted.len(), keys.len(), "no point twice");

    // A saved change makes a revision; a lower value brings the points back.
    let (code, saved) = cli(&[
        "threshold",
        "save",
        p,
        "--value",
        "2",
        "--expected-revision",
        &revision,
        "--request-id",
        "two",
    ]);
    assert_eq!((code, saved["edits"][0]["changed"].as_bool()), (0, Some(true)), "{saved:#}");
    let (_, q) = cli(&["cloud", "histogram", p, &cloud]);
    let kept2 = counts.iter().filter(|s| **s >= 2).count() as u64;
    assert_eq!((q["threshold"].as_u64(), q["counts"]["kept"].as_u64()), (Some(2), Some(kept2)), "{q:#}");
    assert!(kept2 > kept);
    eprintln!("c07 phone-28: {:?}, {kept} of 3000 points kept at 5, {kept2} at 2", started.elapsed());
}

/// MVP-C3 end to end (owner rule; tier 1): the 28 photos through a pipeline file and the CLI,
/// with ingest, match, and orient all real (C1 and C2 have landed). The product checks are the
/// nightly `poses` check (parallaxcraft-eval `cases::poses_check`, their one definition):
/// - a reported solution status;
/// - every component in its internal frame with its reference camera;
/// - finite poses of eligible images, each image in one component;
/// - usable calibrations, and valid tie points;
/// - every eligible image oriented or named with its reason.
///
/// Pair selection on `phone-28` (pxc-o58, pxc-1dj; sparse §5.3), through the CLI as a user runs
/// it: ingest by a pipeline file, then `images match --pair-selection <mode>` and `images orient`.
/// The mode is `PXC_PAIR_SELECTION`: `combined` (the default), `similarity`, `order` or `all`;
/// the neighbours `PXC_PAIR_NEIGHBOURS` (default 10), the budget `PXC_PAIR_BUDGET` (default 64),
/// the loop `PXC_PAIR_LOOP` (default open). Checks the selection's own report (by order: the
/// window of the capture times, one body, 28 images in time order; by similarity: a global
/// descriptor for each image), that a selective mode gives at most 28 × B pairs, and that C3
/// runs on them. `all` and `combined` (the default) must pass the C3 condition of the phone-28
/// manifest; by order and by similarity alone the values are a diagnostic: a window of 10 (open)
/// or 20 (closed) orients 5 images only (pxc-o58), similarity alone at B = 10 joins 24 of 28
/// (combined at B = 10: 26, a pass, with 181 of the 378 pairs; pxc-1dj).
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn orient_by_pair_selection_on_phone_28() {
    use std::time::Instant;

    use parallaxcraft_eval::cases::{Measured, RunOutput, poses_check};
    use parallaxcraft_eval::record::{State, judge};
    use parallaxcraft_pipeline::stages::c02_match::read_matches;
    use parallaxcraft_types::ContentHash;

    let neighbours = std::env::var("PXC_PAIR_NEIGHBOURS").unwrap_or_else(|_| "10".into());
    let budget = std::env::var("PXC_PAIR_BUDGET").unwrap_or_else(|_| "64".into());
    let closed = std::env::var("PXC_PAIR_LOOP").unwrap_or_else(|_| "open".into());
    let mode = std::env::var("PXC_PAIR_SELECTION").unwrap_or_else(|_| "combined".into());
    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("ingest.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
        photos.to_str().unwrap()
    );
    fs::write(&file, text).unwrap();
    let started = Instant::now();
    let (code, run) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", "order-1"]);
    assert_eq!(code, 0, "{run:#}");
    let t_ingest = started.elapsed().as_secs_f64();
    let project = tmp.path().join("phone.pxc");
    let p = project.to_str().unwrap();
    let started = Instant::now();
    let mut args = vec!["images", "match", p, "--request-id", "order-2", "--pair-selection", &mode];
    if mode != "all" {
        args.extend(["--pair-neighbours", &neighbours, "--pair-budget", &budget]);
    }
    if matches!(mode.as_str(), "order" | "combined") {
        args.extend(["--pair-loop", &closed]);
    }
    let (code, matched) = cli(&args);
    let t_match = started.elapsed().as_secs_f64();
    assert_eq!((code, matched["status"].as_str()), (0, Some("ok")), "{matched:#}");
    let started = Instant::now();
    let (code, oriented) = cli(&["images", "orient", p, "--request-id", "order-3"]);
    let t_orient = started.elapsed().as_secs_f64();
    let c03 = oriented["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c03").cloned().unwrap();
    assert!(code == 0 && matches!(c03["outcome"].as_str(), Some("ok" | "partial")), "{oriented:#}");

    // The pairs: the selection's report, at most B proposals per image.
    let c02 = matched["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c02").cloned().unwrap();
    let header: ContentHash = c02["published"].as_str().unwrap().parse().unwrap();
    let m = {
        let project =
            parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "e2e")
                .unwrap();
        read_matches(project.store(), &header).unwrap()
    };
    let most = match m.pairs.selection.clone() {
        Some(report) => {
            if matches!(mode.as_str(), "order" | "combined") {
                assert_eq!(report.groups.len(), 1, "one camera body: {report:?}");
                assert_eq!(
                    (report.groups[0].by.as_str(), report.groups[0].images.len()),
                    ("capture_time", 28)
                );
            }
            if matches!(mode.as_str(), "similarity" | "combined") {
                assert_eq!((report.descriptors.len(), report.without_descriptor.len()), (28, 0));
            }
            let b: usize = budget.parse().unwrap();
            assert!(m.pairs.pairs.len() <= (28 * b).min(378), "{} pairs", m.pairs.pairs.len());
            eprintln!("selection report: sources {:?}", report.sources);
            report.most_pairs
        }
        None => {
            assert!(mode == "all" && m.pairs.pairs.len() == 378);
            27
        }
    };
    let verified = m
        .tracks
        .header
        .pairs
        .iter()
        .filter(|p| p.state == parallaxcraft_artifact::matches::PairState::Verified)
        .count();

    // One report of the three commands: the checks read the stages of ingest, match, and orient.
    let mut joined = oriented.clone();
    joined["stages"] = serde_json::Value::Array(
        [&run, &matched, &oriented]
            .iter()
            .flat_map(|r| r["stages"].as_array().cloned().unwrap_or_default())
            .collect(),
    );
    let output = RunOutput {
        project: project.clone(),
        result: serde_json::from_value(joined).unwrap(),
        seconds: t_ingest + t_match + t_orient,
    };
    let measured = poses_check(&output, &[repo.join("fixtures/phone-28/reference-run")]);
    assert!(matches!(measured, Measured::Values(_)), "{measured:?}");
    let Measured::Values(values) = measured else { return };
    eprintln!(
        "c02 {mode} on phone-28: neighbours {neighbours}, budget {budget} ({closed}), {} pairs, {verified} verified, \
         most {most} per image; ingest {t_ingest:.1} s, match {t_match:.1} s, orient {t_orient:.1} s; values {values:?}",
        m.pairs.pairs.len(),
    );
    if !matches!(mode.as_str(), "all" | "combined") {
        return;
    }
    let manifest = parallaxcraft_eval::manifest::load_named(&repo, "phone-28").unwrap();
    let (state, used) = judge("poses", &values, &manifest.thresholds);
    assert_eq!(used.len(), 2, "both thresholds of the condition apply: {used:?}");
    assert_eq!(state, State::Passed, "the C3 condition of the phone-28 manifest");
}

/// The condition frozen in the phone-28 manifest judges the values: the 28 eligible images, at
/// least 26 of them in one component. Diagnostics, with no bar: the oriented set and the reasons
/// of the others, the differences to the reference run after one similarity fit, tie points, f,
/// RMS, σ0.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn orient_end_to_end_on_phone_28() {
    use std::time::Instant;

    use parallaxcraft_eval::cases::{Measured, RunOutput, poses_check};
    use parallaxcraft_eval::record::{State, judge};
    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_types::ContentHash;

    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("orient.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
         [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n",
        photos.to_str().unwrap()
    );
    fs::write(&file, text).unwrap();
    let started = Instant::now();
    let (code, run) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", "orient-1"]);
    let seconds = started.elapsed().as_secs_f64();
    let c03 = run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c03").cloned().unwrap();
    assert!(code == 0 && matches!(c03["outcome"].as_str(), Some("ok" | "partial")), "{run:#}");

    // The product checks and their values (a failed check is not `Values`).
    let output = RunOutput {
        project: tmp.path().join("phone.pxc"),
        result: serde_json::from_value(run.clone()).unwrap(),
        seconds,
    };
    let measured = poses_check(&output, &[repo.join("fixtures/phone-28/reference-run")]);
    assert!(matches!(measured, Measured::Values(_)), "{measured:?}");
    let Measured::Values(values) = measured else { return };

    // Diagnostics: the oriented set and the reasons of the others.
    let project = parallaxcraft_project::Project::open(
        &output.project,
        parallaxcraft_project::OpenMode::ReadOnly,
        "e2e",
    )
    .unwrap();
    let store = project.store();
    let published = |stage: &str| {
        let s = run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == stage).unwrap();
        s["published"].as_str().unwrap().parse::<ContentHash>().unwrap()
    };
    let inv = read_inventory(store, &published("c01")).unwrap();
    let (content, components, review) = read_orientation(store, &published("c03")).unwrap();
    let label = |id| inv.image(id).map(|i| i.label.clone()).unwrap_or_default();
    for c in &components {
        let oriented: Vec<String> = c.cameras.iter().map(|k| label(k.image)).collect();
        eprintln!("c03 phone-28 component {:?}: {oriented:?}", c.id);
    }
    for g in &review.groups {
        let solves: Vec<_> = g.solves.iter().map(|s| (s.round, s.stop.as_str(), s.iterations)).collect();
        for s in &g.calibrations {
            eprintln!(
                "c03 phone-28 group {:?}: sensor {} terms {:?} saved {:?} effective {:?} σ (a priori) {:?} position σ {:?} px; solves {solves:?}; failure {:?}",
                g.components,
                s.sensor,
                s.terms,
                s.saved,
                s.effective,
                s.sigma,
                s.position_sigma_px,
                g.failure
            );
        }
    }
    // f against the reference run's adjusted f (its camera export), a diagnostic (D35).
    let cams = fs::read_to_string(repo.join("fixtures/phone-28/reference-run/exports/phone-28.cams.xml"))
        .unwrap_or_default();
    let reference_f =
        cams.split("<f>").nth(1).and_then(|s| s.split("</f>").next()).and_then(|s| s.parse::<f64>().ok());
    eprintln!("c03 phone-28: f {:?} px, reference run f {reference_f:?} px", values.get("largest_f_px"));
    let reasons: Vec<String> =
        review.not_oriented.iter().map(|n| format!("{}: {}", label(n.image), n.reason)).collect();
    eprintln!(
        "c03 phone-28: {seconds:.1} s; status {:?}; limits {:?}; not oriented {reasons:?}; values {values:?}",
        content.solution_status,
        content.limits.iter().map(|l| l.code.as_str()).collect::<Vec<_>>(),
    );

    // The condition frozen in the manifest judges the values.
    let manifest = parallaxcraft_eval::manifest::load_named(&repo, "phone-28").unwrap();
    let (state, used) = judge("poses", &values, &manifest.thresholds);
    assert_eq!(used.len(), 2, "both thresholds of the condition apply: {used:?}");
    assert_eq!(state, State::Passed, "the C3 condition of the phone-28 manifest");
}

/// The partition and merge engine on `phone-28` (pxc-1mk5; sparse §5.5 "Partition and merge",
/// "Sub-model review mode (R1)"), through the CLI as a user runs it: ingest, match and orient by a
/// pipeline file (one model), then `images orient --partition on --submodel-size 12` on the same
/// project (sub-models of at most 12 own images, merged and adjusted globally), then the same
/// with `--global-adjustment off` (the review mode). The merged orientation passes the C3 condition
/// of the phone-28 manifest with its f and RMS near the one-model run's; the review mode publishes
/// each sub-model apart, partial, with the limit `not_globally_adjusted`. Prints the sub-models,
/// their overlap, the merge decisions and the times.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn orient_partitioned_on_phone_28() {
    use std::time::Instant;

    use parallaxcraft_eval::cases::{Measured, RunOutput, poses_check};
    use parallaxcraft_eval::record::{State, judge};
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_types::ContentHash;

    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("orient.toml");
    let text = format!(
        "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
         [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n",
        photos.to_str().unwrap()
    );
    fs::write(&file, text).unwrap();
    let started = Instant::now();
    let (code, run) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", "part-1"]);
    let t_whole = started.elapsed().as_secs_f64();
    assert_eq!(code, 0, "{run:#}");
    let project = tmp.path().join("phone.pxc");
    let p = project.to_str().unwrap();
    let stage = |r: &serde_json::Value, name: &str| {
        r["stages"].as_array().unwrap().iter().find(|s| s["stage"] == name).cloned().unwrap()
    };
    // The values of the C3 checks of an orientation run, with the stages of ingest and match.
    let values_of = |r: &serde_json::Value, seconds: f64| {
        let mut joined = r.clone();
        joined["stages"] =
            serde_json::Value::Array(vec![stage(&run, "c01"), stage(&run, "c02"), stage(r, "c03")]);
        let output =
            RunOutput { project: project.clone(), result: serde_json::from_value(joined).unwrap(), seconds };
        match poses_check(&output, &[repo.join("fixtures/phone-28/reference-run")]) {
            Measured::Values(v) => v,
            other => panic!("{other:?}"),
        }
    };
    let whole = values_of(&run, t_whole);
    let orient = |id: &str, extra: &[&str]| {
        let mut args =
            vec!["images", "orient", p, "--request-id", id, "--partition", "on", "--submodel-size", "12"];
        args.extend(extra);
        let started = Instant::now();
        let (code, r) = cli(&args);
        let seconds = started.elapsed().as_secs_f64();
        let c03 = stage(&r, "c03");
        assert!(code == 0 && matches!(c03["outcome"].as_str(), Some("ok" | "partial")), "{r:#}");
        (r, seconds)
    };
    let (cut, t_cut) = orient("part-2", &[]);
    let (review_run, t_review) = orient("part-3", &["--global-adjustment", "off"]);
    let merged = values_of(&cut, t_cut);
    let apart = values_of(&review_run, t_review);

    let opened =
        parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "e2e")
            .unwrap();
    let published = |r: &serde_json::Value| {
        stage(r, "c03")["published"].as_str().unwrap().parse::<ContentHash>().unwrap()
    };
    let (_, _, review) = read_orientation(opened.store(), &published(&cut)).unwrap();
    let part = review.partition.clone().expect("a partition review");
    let copies: Vec<(usize, usize)> =
        part.submodels.iter().map(|m| (m.images.len(), m.copies.len())).collect();
    let borders: Vec<_> =
        part.borders.iter().map(|b| (b.submodels, b.pairs, b.cameras, b.tracks, b.weak)).collect();
    let decisions: Vec<_> = part
        .decisions
        .iter()
        .map(|d| {
            (d.submodels, d.cameras, d.points, d.outcome.as_str(), d.reason.as_deref(), d.held_out, d.joint)
        })
        .collect();
    eprintln!(
        "c03 partition on phone-28: sub-models (own, copies) {copies:?}; borders (pair, pairs, cameras, tracks, weak) {borders:?}; \
         decisions (sub-models, cameras, points, outcome, reason, held out, joint) {decisions:?}; joint solves {} rejected {}; \
         parts after the merge {}; copies replaced {} removed {}",
        part.joint_solves, part.joint_rejected, part.parts_out, part.copies_replaced, part.copies_removed
    );
    eprintln!("c03 one model ({t_whole:.1} s with C1 and C2): {whole:?}");
    eprintln!("c03 merged ({t_cut:.1} s): {merged:?}");
    eprintln!("c03 review mode ({t_review:.1} s): {apart:?}");
    assert!(part.submodels.len() >= 2 && copies.iter().all(|(own, _)| *own <= 12), "{copies:?}");
    assert!(part.globally_adjusted);

    // The merged model: the manifest's condition, f and RMS near the one-model run's.
    let manifest = parallaxcraft_eval::manifest::load_named(&repo, "phone-28").unwrap();
    let (state, used) = judge("poses", &merged, &manifest.thresholds);
    assert_eq!(used.len(), 2, "both thresholds of the condition apply: {used:?}");
    assert_eq!(state, State::Passed, "the C3 condition of the phone-28 manifest, merged");
    let f = |v: &std::collections::BTreeMap<String, f64>| v["largest_f_px"];
    assert!((f(&merged) / f(&whole) - 1.0).abs() < 0.01, "f {} against {}", f(&merged), f(&whole));
    let rms = |v: &std::collections::BTreeMap<String, f64>| v["largest_rms_px"];
    assert!(rms(&merged) < 1.25 * rms(&whole), "RMS {} against {}", rms(&merged), rms(&whole));

    // The review mode: each sub-model apart, partial, never complete.
    let (content, components, review) = read_orientation(opened.store(), &published(&review_run)).unwrap();
    assert!(content.limits.iter().any(|l| l.code == "not_globally_adjusted"), "{:?}", content.limits);
    assert_eq!(content.solution_status, parallaxcraft_types::SolutionStatus::Partial);
    assert!(review.partition.as_ref().is_some_and(|r| !r.globally_adjusted));
    assert!(components.len() >= 2, "{} components", components.len());
    let mut images: Vec<_> = components.iter().flat_map(|c| c.cameras.iter().map(|k| k.image)).collect();
    let n = images.len();
    images.sort();
    images.dedup();
    assert_eq!(images.len(), n, "one pose per physical image");
}

/// The partition of a continued orientation on `phone-28` (pxc-5l02; sparse §5.5 "Scale and
/// partition", M2-09), through the CLI as a user runs it: the first 19 photos ingested, matched at
/// 1/4 and oriented by a pipeline file; the other 9 added, matched and continued under `keep` by a
/// second file (one model); then `images orient --start continue --partition on --submodel-size 3`
/// on the same project. Both continue from the same base (by hash). The partitioned run cuts the 9
/// targets only, keeps every base camera bit for bit and the base's f, and passes the C3 condition
/// of the phone-28 manifest with its RMS and its differences to the reference run near the
/// one-model continuation's. At this size targets with no pair to the base are alone in sub-models
/// whose borders are all weak, which cannot start: they get their poses from the merged model
/// (pxc-ckfr), and every photo is oriented. Prints the sub-models, their borders, the merge
/// decisions and the times.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn orient_continued_partitioned_on_phone_28() {
    use std::collections::BTreeMap;
    use std::time::Instant;

    use parallaxcraft_eval::cases::{Measured, RunOutput, poses_check};
    use parallaxcraft_eval::record::{State, judge};
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_types::ContentHash;

    let tmp = tempfile::tempdir().unwrap();
    let repo = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let mut names: Vec<_> = fs::read_dir(&photos).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    assert_eq!(names.len(), 28);
    let (first, added) = (tmp.path().join("first"), tmp.path().join("added"));
    for (dir, part) in [(&first, &names[..19]), (&added, &names[19..])] {
        fs::create_dir(dir).unwrap();
        for name in part {
            fs::copy(photos.join(name), dir.join(name)).unwrap();
        }
    }
    let run_file = |name: &str, mode: &str, folder: &Path, orient: &str| {
        let file = tmp.path().join(name);
        let text = format!(
            "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"{mode}\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\nparams = {{ size = \"1/4\" }}\n\
             [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\nparams = {{ {orient} }}\n",
            folder.to_str().unwrap()
        );
        fs::write(&file, text).unwrap();
        let started = Instant::now();
        let (code, run) = cli(&["pipeline", "run", file.to_str().unwrap(), "--request-id", name]);
        assert_eq!(code, 0, "{run:#}");
        (run, started.elapsed().as_secs_f64())
    };
    let (_, t_base) = run_file("base.toml", "create", &first, "");
    let (run, t_one) = run_file("continue.toml", "open", &added, "start = \"continue\"");
    let project = tmp.path().join("phone.pxc");
    let p = project.to_str().unwrap();
    let stage = |r: &serde_json::Value, name: &str| {
        r["stages"].as_array().unwrap().iter().find(|s| s["stage"] == name).cloned().unwrap()
    };
    // The values of the C3 checks of an orientation run, with the stages of ingest and match.
    let values_of = |r: &serde_json::Value, seconds: f64| {
        let mut joined = r.clone();
        joined["stages"] =
            serde_json::Value::Array(vec![stage(&run, "c01"), stage(&run, "c02"), stage(r, "c03")]);
        let output =
            RunOutput { project: project.clone(), result: serde_json::from_value(joined).unwrap(), seconds };
        match poses_check(&output, &[repo.join("fixtures/phone-28/reference-run")]) {
            Measured::Values(v) => v,
            other => panic!("{other:?}"),
        }
    };
    let started = Instant::now();
    let args = [
        "images",
        "orient",
        p,
        "--request-id",
        "cut",
        "--start",
        "continue",
        "--partition",
        "on",
        "--submodel-size",
        "3",
    ];
    let (code, cut) = cli(&args);
    let t_cut = started.elapsed().as_secs_f64();
    assert!(code == 0 && matches!(stage(&cut, "c03")["outcome"].as_str(), Some("ok" | "partial")), "{cut:#}");
    let one = values_of(&run, t_one);
    let merged = values_of(&cut, t_cut);

    let opened =
        parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "e2e")
            .unwrap();
    let published = |r: &serde_json::Value| {
        stage(r, "c03")["published"].as_str().unwrap().parse::<ContentHash>().unwrap()
    };
    let (_, one_components, one_review) = read_orientation(opened.store(), &published(&run)).unwrap();
    let (_, components, review) = read_orientation(opened.store(), &published(&cut)).unwrap();
    let (a, b) = (one_review.continuation.clone().unwrap(), review.continuation.clone().unwrap());
    assert_eq!((a.base, a.mode.as_str()), (b.base, "keep"), "the same base by hash");
    let (_, base_components, _) = read_orientation(opened.store(), &a.base).unwrap();

    let part = review.partition.clone().expect("a partition review");
    let copies: Vec<(usize, usize)> =
        part.submodels.iter().map(|m| (m.images.len(), m.copies.len())).collect();
    let borders: Vec<_> =
        part.borders.iter().map(|b| (b.submodels, b.base, b.pairs, b.cameras, b.tracks, b.weak)).collect();
    let decisions: Vec<_> = part
        .decisions
        .iter()
        .map(|d| (d.submodels, d.cameras, d.points, d.outcome.as_str(), d.reason.as_deref()))
        .collect();
    eprintln!(
        "c03 continued partition on phone-28: kept {} targets {}; sub-models (own, copies) {copies:?}; borders \
         (pair, base, pairs, cameras, tracks, weak) {borders:?}; decisions (sub-models, cameras, points, outcome, \
         reason) {decisions:?}; parts after the merge {}; posed from the merged model {:?}",
        b.kept.len(),
        b.targets.len(),
        part.parts_out,
        part.posed_after
    );
    eprintln!("c03 base of 19 ({t_base:.1} s with C1 and C2)");
    eprintln!("c03 continued, one model ({t_one:.1} s with C1 and C2 of the 9): {one:?}");
    eprintln!("c03 continued, partitioned ({t_cut:.1} s): {merged:?}");
    assert!(part.submodels.len() >= 2 && copies.iter().all(|(own, _)| *own <= 3), "{copies:?}");
    assert!(part.borders.iter().any(|b| b.base), "a sub-model borders the base: {borders:?}");
    assert!(copies.iter().any(|(own, copies)| *own < 3 && *copies == 0), "none stands alone: {copies:?}");
    assert!(!part.posed_after.is_empty());
    let oriented: usize = components.iter().map(|c| c.cameras.len()).sum();
    assert_eq!((components.len(), oriented), (1, 28), "every photo in one component");

    // Every base camera bit for bit, in both continuations.
    for c in &base_components {
        for cam in &c.cameras {
            for (what, comps) in [("one model", &one_components), ("partitioned", &components)] {
                let now = comps.iter().flat_map(|k| &k.cameras).find(|k| k.image == cam.image);
                assert_eq!(now, Some(cam), "{what}: a kept camera is the base's");
            }
        }
    }
    // The manifest's condition; the base's f; RMS and the reference differences near one model's.
    let manifest = parallaxcraft_eval::manifest::load_named(&repo, "phone-28").unwrap();
    let (state, used) = judge("poses", &merged, &manifest.thresholds);
    assert_eq!(used.len(), 2, "both thresholds of the condition apply: {used:?}");
    assert_eq!(state, State::Passed, "the C3 condition of the phone-28 manifest, partitioned");
    let v = |m: &BTreeMap<String, f64>, k: &str| m.get(k).copied().unwrap_or(f64::NAN);
    assert_eq!(v(&merged, "largest_f_px"), v(&one, "largest_f_px"), "the base's calibration");
    assert!(v(&merged, "largest_rms_px") < 1.25 * v(&one, "largest_rms_px"));
    for (k, floor) in [("reference_rotation_rms_deg", 0.01), ("reference_centre_rms_share", 1e-4)] {
        assert!(v(&merged, k) <= 1.5 * v(&one, k) + floor, "{k}: {} against {}", v(&merged, k), v(&one, k));
    }
}
