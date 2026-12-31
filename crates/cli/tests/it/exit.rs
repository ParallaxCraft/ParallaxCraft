//! The MVP exit on `phone-28` (plans/plan.md §10, "MVP: the owner's workflow", paragraph "Exit";
//! tier 1, nightly; never the gate). The 28 photos through the example pipeline file
//! (`examples/stub-run.toml`, every C1 to C13 step, default settings) and the CLI program, with
//! tasks in its runner processes, as a user runs it; then every product check of the nightly
//! frame (`parallaxcraft_eval::cases::PHONE28_CHECKS`), every export opened in an independent
//! reader, a second request with unchanged inputs that opens the first run's project, and a
//! third that exports every format the MVP writes.
//!
//! In release, through the heavy-run gate:
//! `cargo test --release -p parallaxcraft-cli --test it mvp_exit_phone28 -- --ignored --nocapture`.
//! `PXC_EXIT_DIR=<folder>` keeps the project and the exports there (a new folder); else they go
//! to a temporary folder that is deleted. `PXC_EXIT_GPU=<setting>` passes `--gpu <setting>` to
//! each run (default: the program's, `auto`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use parallaxcraft_client::CommandResult;
use parallaxcraft_eval::cases::{PHONE28_CHECKS, RunOutput};
use parallaxcraft_eval::exports::read_files;
use parallaxcraft_eval::fixture::Fixture;
use parallaxcraft_eval::manifest;
use parallaxcraft_eval::nightly::{GRAPH_FILE, PHONE28, evaluate_phone28};
use parallaxcraft_eval::record::State;

use super::program;

/// The processing steps of the example file (job steps that are not exports), by stage.
const PROCESSING: [&str; 9] = ["c01", "c02", "c03", "c04", "c05", "c06", "c08", "c09", "c10"];
const EXPORTS: [&str; 4] = ["c11", "c12", "c13", "c13s"];

/// The example file pointed at the photos, the project at `project` (relative to the file),
/// and every export into the folder `exports`.
fn pipeline_file(repo: &Path, photos: &Path, mode: &str, exports: &str) -> String {
    let text = fs::read_to_string(repo.join(GRAPH_FILE)).unwrap();
    let photos = photos.to_str().unwrap();
    let swaps = [
        ("folder = \"photos\"", format!("folder = {photos:?}")),
        ("image_root = \"photos\"", format!("image_root = {photos:?}")),
        ("path = \"stub-run.pxc\"\nmode = \"create\"", format!("path = \"project.pxc\"\nmode = \"{mode}\"")),
        ("\"exports/", format!("\"{exports}/")),
    ];
    let mut out = text;
    for (from, to) in swaps {
        assert!(out.contains(from), "{GRAPH_FILE} has no {from:?}");
        out = out.replace(from, &to);
    }
    out
}

/// The export steps of the third request: every format of C11 and C13 that the default run
/// does not write, each from the same products.
const MORE_EXPORTS: &str = r#"
[[step]]
id = "points_text"
kind = "export_points"
inputs = ["dense", "frame"]
path = "exports3/{project}-{step}"
params = { format = "text" }

[[step]]
id = "points_ascii"
kind = "export_points"
inputs = ["dense", "frame"]
path = "exports3/{project}-{step}"
params = { format = "ply", ply_encoding = "ascii" }

[[step]]
id = "raster_jpeg"
kind = "export_raster"
inputs = ["ortho", "frame"]
path = "exports3/{project}-{step}"
params = { format = "jpeg", world_file = "on" }

[[step]]
id = "raster_tiff"
kind = "export_raster"
inputs = ["ortho", "frame"]
path = "exports3/{project}-{step}"
params = { format = "tiff", tiff_compression = "deflate" }

[[step]]
id = "surface_obj"
kind = "export_surface"
inputs = ["decimate", "frame"]
path = "exports3/{project}-{step}"
params = { format = "obj" }

[[step]]
id = "surface_gltf"
kind = "export_surface"
inputs = ["decimate", "frame"]
path = "exports3/{project}-{step}"
params = { format = "gltf", gltf_scale = 1.0 }

[[step]]
id = "surface_glb"
kind = "export_surface"
inputs = ["mesh", "frame"]
path = "exports3/{project}-{step}"
params = { format = "glb", gltf_scale = 1.0 }
"#;

/// Runs phone-28 through the example file in `work` up to the step before `cut` (its id), with
/// the GPU of `PXC_EXIT_GPU`; gives the project. Each step must end ok or partial.
pub(super) fn phone28_through(work: &Path, cut: &str) -> PathBuf {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let fixture = Fixture::open(&manifest::load_named(&repo, PHONE28).unwrap(), &repo);
    let photos = fixture.as_ref().unwrap().pipeline_input().photos;
    let text = pipeline_file(&repo, &photos, "create", "exports1");
    let at =
        text.find(&format!("[[step]]\nid = \"{cut}\"")).expect("the example file has the step to cut at");
    let (code, result, seconds) = run(work, "through", &text[..at]);
    eprintln!("phone-28 through {cut}: {seconds:.0} s, {:?}", result.status);
    assert_eq!(code, 0, "{result:#?}");
    for s in &result.stages {
        assert!(
            matches!(s.outcome.as_str(), "ok" | "partial"),
            "{} ended {}: {:?}",
            s.step,
            s.outcome,
            s.reason
        );
    }
    work.join("project.pxc")
}

/// Runs one pipeline file through the CLI program; gives its exit code, result, and seconds.
fn run(work: &Path, name: &str, text: &str) -> (i32, CommandResult, f64) {
    let file = work.join(format!("{name}.toml"));
    fs::write(&file, text).unwrap();
    let data = work.join("data");
    fs::create_dir_all(&data).unwrap();
    let mut command = program(&data);
    if let Some(gpu) = std::env::var_os("PXC_EXIT_GPU") {
        command.arg("--gpu").arg(gpu);
    }
    let start = Instant::now();
    let out =
        command.args(["pipeline", "run", file.to_str().unwrap(), "--request-id", name]).output().unwrap();
    let seconds = start.elapsed().as_secs_f64();
    fs::write(work.join(format!("{name}.json")), &out.stdout).unwrap();
    let result: CommandResult = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
        .unwrap();
    (out.status.code().unwrap_or(-1), result, seconds)
}

fn stage<'a>(r: &'a CommandResult, stage: &str) -> &'a parallaxcraft_commands::StageReport {
    r.stages.iter().find(|s| s.stage == stage).ok_or_else(|| format!("no {stage} step: {r:#?}")).unwrap()
}

/// The files of the export steps of a result, by step id, as name → bytes.
fn export_bytes(r: &CommandResult) -> BTreeMap<String, BTreeMap<String, Vec<u8>>> {
    r.stages
        .iter()
        .filter(|s| EXPORTS.contains(&s.stage.as_str()))
        .map(|s| {
            let files = s
                .files
                .iter()
                .map(|f| {
                    let name = Path::new(f).file_name().unwrap().to_string_lossy().into_owned();
                    (name, fs::read(f).unwrap())
                })
                .collect();
            (s.step.clone(), files)
        })
        .collect()
}

#[test]
#[ignore = "tier 1: the MVP exit on phone-28"]
fn mvp_exit_phone28() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let fixture = Fixture::open(&manifest::load_named(&repo, PHONE28).unwrap(), &repo);
    let photos = fixture.as_ref().unwrap().pipeline_input().photos;
    let tmp = tempfile::tempdir().unwrap();
    let work: PathBuf = match std::env::var_os("PXC_EXIT_DIR") {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            fs::create_dir(&dir).unwrap();
            dir
        }
        None => tmp.path().to_path_buf(),
    };
    let project = work.join("project.pxc");

    // 1. The whole graph, all stages real, default settings.
    let (code, first, seconds) = run(&work, "exit-1", &pipeline_file(&repo, &photos, "create", "exports1"));
    eprintln!("run 1: {seconds:.0} s, {:?}", first.status);
    for s in &first.stages {
        eprintln!(
            "  {} {} {} {:.1} s (gpu {:.1} s) tasks {} committed {} skipped {} ran on {:?}{}",
            s.step,
            s.stage,
            s.outcome,
            s.speed.as_ref().map_or(0, |v| v.wall_ms) as f64 / 1000.0,
            s.speed.as_ref().and_then(|v| v.gpu_ms).unwrap_or(0) as f64 / 1000.0,
            s.tasks,
            s.committed,
            s.skipped,
            s.ran_on,
            s.reason.as_deref().map(|r| format!(" ({r})")).unwrap_or_default()
        );
    }
    eprintln!("  counts {:?}\n  warnings {:?}", first.counts, first.warnings);
    assert_eq!(code, 0, "{first:#?}");
    // C3 ends partial on phone-28 (an image without a pose, as in the reference run); the
    // stages after it carry the partial input. Every step gives its result.
    for s in &first.stages {
        assert!(
            matches!(s.outcome.as_str(), "ok" | "partial"),
            "{} ended {}: {:?}",
            s.step,
            s.outcome,
            s.reason
        );
    }
    let steps: Vec<&str> = first.stages.iter().map(|s| s.stage.as_str()).collect();
    assert_eq!(steps, [&PROCESSING[..], &EXPORTS[..]].concat(), "every job step of the example file");

    // 2. The checked result of each stage, and the exports in their independent readers.
    let output = RunOutput { project: project.clone(), result: first.clone(), seconds };
    let records = evaluate_phone28(&fixture, Some(&Ok(output)));
    parallaxcraft_eval::record::write(&work, "MVP exit phone-28", &records).unwrap();
    let mut failed = Vec::new();
    for (check, r) in PHONE28_CHECKS.iter().zip(&records[1..]) {
        eprintln!("{} {} {:?} {:?}", check.stage, check.id, r.state, r.values);
        if !matches!(r.state, State::Passed | State::Reported) || r.values.is_empty() {
            failed.push(format!("{}: {:?}", check.id, r.state));
        }
    }
    assert!(failed.is_empty(), "product checks: {failed:#?}");
    let wrong = independent_readers_agree(&first, &records);
    assert!(wrong.is_empty(), "the exports in independent readers: {wrong:#?}");

    // 3. A second request with unchanged inputs opens the project: ingest lists and checks the
    // sources again, every processing result is reused, and each export publishes the same
    // bytes to its new folder (plans/plan.md §4.3 "Stage reuse"; D24).
    let (code, second, seconds2) = run(&work, "exit-2", &pipeline_file(&repo, &photos, "open", "exports2"));
    eprintln!("run 2: {seconds2:.0} s, {:?}", second.status);
    assert_eq!(code, 0, "{second:#?}");
    for id in PROCESSING {
        let (a, b) = (stage(&first, id), stage(&second, id));
        assert_eq!(a.published, b.published, "{id}: the same result");
        if id != "c01" {
            assert!(b.reused.is_some() && b.committed == 0, "{id} computed again: {b:#?}");
        }
    }
    for id in EXPORTS {
        let b = stage(&second, id);
        assert!(b.outcome == first_outcome(&first, id) && !b.files.is_empty(), "{id}: {b:#?}");
    }
    assert_eq!(export_bytes(&first), export_bytes(&second), "the exports of the second run");

    // 4. Every other export format of the MVP, from the same products in a third request.
    let mut text = pipeline_file(&repo, &photos, "open", "exports3");
    let cut = text.find("# C11 to C13").expect("the export section of the example file");
    text.truncate(cut);
    text.push_str(MORE_EXPORTS);
    let (code, third, seconds3) = run(&work, "exit-3", &text);
    eprintln!("run 3: {seconds3:.0} s, {:?}", third.status);
    assert_eq!(code, 0, "{third:#?}");
    for s in third.stages.iter().filter(|s| EXPORTS.contains(&s.stage.as_str())) {
        let counts = read_files(&s.files).map_err(|e| format!("{}: {e}", s.step)).unwrap();
        eprintln!("  {} {:?}", s.step, counts);
        assert!(matches!(s.outcome.as_str(), "ok" | "partial"), "{s:#?}");
    }
    let all: BTreeMap<String, f64> = third
        .stages
        .iter()
        .filter(|s| EXPORTS.contains(&s.stage.as_str()))
        .flat_map(|s| read_files(&s.files).unwrap())
        .collect();
    let readers = [
        "text.points",
        "ply.vertices",
        "jpeg.files",
        "world.files",
        "tiff.files",
        "obj.faces",
        "gltf.faces",
        "glb.files",
    ];
    for k in readers {
        assert!(all.get(k).is_some_and(|v| *v > 0.0), "no {k} in the third run: {all:?}");
    }
    eprintln!("MVP exit: run 1 {seconds:.0} s, run 2 {seconds2:.0} s, run 3 {seconds3:.0} s");
}

/// Opens every export of a run in the independent readers and compares their counts with the
/// values of the product checks, which read the same files with our own readers: a writer and
/// our reader that agree on a wrong layout disagree with the independent one. Gives the
/// disagreements.
fn independent_readers_agree(
    r: &CommandResult,
    records: &[parallaxcraft_eval::record::Record],
) -> Vec<String> {
    let value = |id: &str, key: &str| -> Option<f64> {
        PHONE28_CHECKS
            .iter()
            .zip(&records[1..])
            .find(|(c, _)| c.id == id)
            .and_then(|(_, r)| r.values.get(key).copied())
    };
    let mut wrong = Vec::new();
    fn expect(wrong: &mut Vec<String>, what: &str, independent: Option<f64>, ours: Option<f64>) {
        if independent.is_none() || independent != ours {
            wrong.push(format!("{what}: independent {independent:?}, ours {ours:?}"));
        }
    }
    for s in r.stages.iter().filter(|s| EXPORTS.contains(&s.stage.as_str())) {
        let counts = match read_files(&s.files) {
            Ok(c) => c,
            Err(e) => {
                wrong.push(format!("{}: {e}", s.step));
                continue;
            }
        };
        eprintln!("  independent {} {counts:?}", s.step);
        let any = |keys: &[&str]| keys.iter().find_map(|k| counts.get(*k).copied());
        match s.stage.as_str() {
            "c11" => expect(
                &mut wrong,
                "c11 points",
                any(&["ply.vertices", "text.points"]),
                value("points_export", "points"),
            ),
            "c12" => {
                if value("cameras_export", "colmap") == Some(1.0) {
                    expect(
                        &mut wrong,
                        "c12 COLMAP images",
                        any(&["colmap.images"]),
                        value("cameras_export", "colmap_images"),
                    );
                    expect(
                        &mut wrong,
                        "c12 COLMAP points",
                        any(&["colmap.points"]),
                        value("cameras_export", "colmap_points"),
                    );
                }
                expect(&mut wrong, "c12 camera JSON", any(&["json.files"]).map(|n| n.min(1.0)), Some(1.0));
            }
            "c13" => {
                // Each image of the set (the orthomosaic and its mask) has the grid's size.
                let size = (value("raster_export", "width"), value("raster_export", "height"));
                for f in s.files.iter().filter(|f| !f.ends_with(".json")) {
                    let c = read_files(std::slice::from_ref(f)).unwrap_or_default();
                    for format in ["png", "jpeg", "tiff"] {
                        if let Some(w) = c.get(&format!("{format}.width")) {
                            let got = (Some(*w), c.get(&format!("{format}.height")).copied());
                            if got != size {
                                wrong.push(format!("c13 {f}: independent {got:?}, ours {size:?}"));
                            }
                        }
                    }
                }
            }
            "c13s" => {
                let v = any(&["ply.vertices", "obj.vertices", "gltf.vertices"]);
                let f = any(&["ply.faces", "obj.faces", "gltf.faces"]);
                expect(&mut wrong, "c13s vertices", v, value("surface_export", "vertices"));
                expect(&mut wrong, "c13s faces", f, value("surface_export", "faces"));
            }
            _ => {}
        }
    }
    wrong
}

fn first_outcome<'a>(r: &'a CommandResult, id: &str) -> &'a str {
    stage(r, id).outcome.as_str()
}

/// The GUI shell of the desktop app on the engine, as the app builds it (runner processes of
/// this program), driven through its own entries: the File actions, each Process dialog with its
/// defaults, the threshold dialog, and the export dialogs. A test step waits for every answer,
/// and fails on an error in the GUI's log.
struct Gui {
    shell: parallaxcraft_ui::Shell,
    /// The final results of the jobs the GUI ran, in order.
    jobs: Vec<CommandResult>,
    /// The log events already read.
    seen: usize,
}

impl Gui {
    fn new() -> Self {
        use parallaxcraft_engine::{ControlledClient, Execution, InProcessClient};
        use parallaxcraft_worker::RunnerCommand;

        let gpu = std::env::var("PXC_EXIT_GPU").ok().map(|g| g.parse().unwrap());
        let execution = Execution::Processes {
            command: RunnerCommand {
                program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
                args: vec!["runner".into()],
            },
            slots: parallaxcraft_worker::default_slots(),
            gpu,
            runners: parallaxcraft_engine::RunnerPool::default(),
        };
        let control = parallaxcraft_client::JobControl::new();
        let commands = ControlledClient {
            client: InProcessClient { node: "local".into(), execution: execution.clone() },
            control: control.clone(),
        };
        let queries = InProcessClient { node: "local".into(), execution };
        let backend = parallaxcraft_ui::backend::ThreadBackend::new(
            Box::new(commands),
            Box::new(queries),
            Some(control),
        );
        let shell = parallaxcraft_ui::Shell::new(Box::new(backend), parallaxcraft_ui::stages::entries());
        Self { shell, jobs: Vec::new(), seen: 0 }
    }

    /// Waits until every answer has come and no job runs; fails on a new error in the log.
    fn settle(&mut self, what: &str) {
        let start = Instant::now();
        loop {
            self.shell.poll();
            if !self.shell.busy() {
                break;
            }
            assert!(start.elapsed().as_secs() < 6 * 3600, "{what}: no end after 6 hours");
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        let events = self.shell.log.matching();
        let errors: Vec<String> = events[self.seen..]
            .iter()
            .filter(|e| parallaxcraft_ui::log::word(e.level) == "Error")
            .map(|e| e.message.clone())
            .collect();
        self.seen = events.len();
        assert!(errors.is_empty(), "{what}: the GUI logged {errors:#?}");
    }

    /// Waits for the job of `what`, which must end ok or partial.
    fn job(&mut self, what: &str) {
        let start = Instant::now();
        self.settle(what);
        let result = self
            .shell
            .job
            .as_ref()
            .and_then(|j| j.result.clone())
            .ok_or_else(|| format!("{what}: no job"))
            .unwrap();
        eprintln!(
            "GUI {what}: {:.0} s, {:?}, job {:?}",
            start.elapsed().as_secs_f64(),
            result.status,
            result.job
        );
        for s in &result.stages {
            eprintln!(
                "  {} {} {} tasks {} committed {} reused {:?} speed {:?}",
                s.step,
                s.stage,
                s.outcome,
                s.tasks,
                s.committed,
                s.reused,
                s.speed.as_ref().map(|v| (v.wall_ms, v.task_wall_ms, v.cpu_ms, v.gpu_ms))
            );
        }
        assert!(
            matches!(result.status, parallaxcraft_client::Status::Ok | parallaxcraft_client::Status::Partial),
            "{what}: {result:#?}"
        );
        assert!(
            result.job.is_some() && self.jobs.iter().all(|j| j.job != result.job),
            "{what}: the GUI follows no new job (it shows job {:?})",
            result.job
        );
        self.jobs.push(result);
    }
}

/// The MVP exit from the GUI: `phone-28` through every GUI entry of C1 to C13 on a new project,
/// each dialog with its defaults but for the values the example pipeline file sets (the
/// threshold 4 and the face budget 100,000, which has no default), then the product checks of
/// the nightly frame on the products the GUI made, the exports in their independent readers,
/// and each GUI job as the CLI shows it.
///
/// `cargo test --release -p parallaxcraft-cli --test it mvp_exit_phone28_gui -- --ignored
/// --nocapture`, through the heavy-run gate, with `PARALLAXCRAFT_DATA_DIR` set to a folder of the
/// run (the workstation record of the runs, as the CLI tests give theirs); `PXC_EXIT_DIR` and
/// `PXC_EXIT_GPU` as for [`mvp_exit_phone28`].
#[test]
#[ignore = "tier 1: the MVP exit on phone-28, from the GUI"]
fn mvp_exit_phone28_gui() {
    use parallaxcraft_ui::shell::PathAsk;

    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let fixture = Fixture::open(&manifest::load_named(&repo, PHONE28).unwrap(), &repo);
    let photos = fixture.as_ref().unwrap().pipeline_input().photos;
    let tmp = tempfile::tempdir().unwrap();
    let work: PathBuf = match std::env::var_os("PXC_EXIT_DIR") {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            fs::create_dir(&dir).unwrap();
            dir
        }
        None => tmp.path().to_path_buf(),
    };
    let project = work.join("gui-project.pxc");
    let exports = work.join("gui-exports");
    fs::create_dir(&exports).unwrap();
    let started = Instant::now();
    let mut gui = Gui::new();

    // File > New project, File > Add photos.
    gui.shell.paths_given(PathAsk::NewProject, vec![project.clone()]);
    gui.settle("project.create");
    assert_eq!(gui.shell.project.as_deref(), Some(project.as_path()));
    gui.shell.paths_given(PathAsk::AddPhotos, vec![photos.clone()]);
    gui.settle("images.add");
    // C7 first, as the pipeline file saves it before its job: the threshold dialog with 4.
    gui.shell.open_threshold();
    gui.settle("threshold dialog");
    gui.shell.threshold.as_mut().unwrap().text = "4".into();
    gui.shell.save_threshold();
    gui.settle("confidence_threshold.save");

    // The Process menu, in processing order: each dialog with its defaults.
    for entry in parallaxcraft_ui::stages::entries() {
        gui.shell.open_dialog(entry);
        if entry.command == "surface.decimate" {
            gui.shell.dialog.as_mut().unwrap().set("budget", "100000");
        }
        gui.shell.run_dialog();
        assert!(
            gui.shell.dialog.is_none(),
            "{}: the dialog refused to run: {:?}",
            entry.command,
            gui.shell.log.matching().last()
        );
        gui.job(entry.command);
    }
    // C10 has its own dialog: the decimated surface first, the automatic pixel size.
    gui.shell.open_ortho();
    gui.shell.run_ortho();
    assert!(gui.shell.ortho.is_none(), "the orthomosaic dialog refused to run");
    gui.job("orthomosaic.make");

    // The exports: points (C11), cameras (C12), the orthomosaic and the surface (C13).
    gui.shell.open_export();
    gui.settle("export dialog");
    gui.shell.export.as_mut().unwrap().destination = exports.join("points").display().to_string();
    gui.shell.run_export();
    assert!(gui.shell.export.is_none(), "the point export dialog refused to run");
    gui.job("points.export");
    for (export, name) in [
        (&parallaxcraft_ui::stages::c12::CAMERAS, "cameras"),
        (&parallaxcraft_ui::stages::c13::RASTER, "orthomosaic"),
        (&parallaxcraft_ui::stages::c13s::SURFACE, "surface"),
    ] {
        gui.shell.open_file_export(export);
        let dialog = gui.shell.file_export.as_mut().unwrap();
        dialog.destination = exports.join(name).display().to_string();
        if name == "cameras" {
            dialog.params.set("mode", "original_photos");
            dialog.params.set("image_root", photos.to_str().unwrap());
        }
        gui.shell.run_file_export();
        assert!(
            gui.shell.file_export.is_none(),
            "{name}: the export dialog refused to run: {:?}",
            gui.shell.log.matching().last()
        );
        gui.job(export.entry.command);
    }
    let seconds = started.elapsed().as_secs_f64();

    // Each GUI job as the CLI shows it.
    for r in &gui.jobs {
        let job = r.job.clone().unwrap();
        let data = work.join("data");
        fs::create_dir_all(&data).unwrap();
        let out = program(&data).args(["job", "status", project.to_str().unwrap(), &job]).output().unwrap();
        let shown: CommandResult = serde_json::from_slice(&out.stdout).unwrap();
        // The same job but for what the asking process adds: the stage times, which only the
        // process that ran it measured.
        let mut ran = r.stages.clone();
        for s in &mut ran {
            s.speed = None;
        }
        assert_eq!((&shown.stages, &shown.counts), (&ran, &r.counts), "job {job} in the CLI");
    }
    gui.shell.refresh();
    gui.settle("refresh");
    assert_eq!(
        gui.shell.project_jobs.len(),
        gui.jobs.len(),
        "the Jobs pane lists every job: {:?}",
        gui.shell.project_jobs
    );

    // The checked result of every stage, from the products the GUI made. C7's is its finished
    // edit, which is no job: the threshold dialog opened again shows the saved value and the
    // revision it read it at.
    let mut merged = CommandResult::new("gui", parallaxcraft_client::Status::Ok);
    merged.stages = gui.jobs.iter().flat_map(|r| r.stages.clone()).collect();
    gui.shell.open_threshold();
    gui.settle("threshold dialog, again");
    let dialog = gui.shell.threshold.take().expect("the threshold dialog");
    assert_eq!(dialog.saved, Some(4), "the saved threshold in the GUI");
    merged.edits.push(parallaxcraft_commands::EditReport {
        step: "threshold.save".into(),
        kind: "confidence_threshold".into(),
        revision: dialog.revision.clone().expect("the revision of the saved threshold"),
        changed: true,
        value: Some("4".into()),
        max: dialog.saved_max.map(|m| m.to_string()),
    });
    let records =
        evaluate_phone28(&fixture, Some(&Ok(RunOutput { project, result: merged.clone(), seconds })));
    parallaxcraft_eval::record::write(&work, "MVP exit phone-28 from the GUI", &records).unwrap();
    let mut failed = Vec::new();
    for (check, r) in PHONE28_CHECKS.iter().zip(&records[1..]) {
        eprintln!("GUI {} {} {:?} {:?}", check.stage, check.id, r.state, r.values);
        if !matches!(r.state, State::Passed | State::Reported) || r.values.is_empty() {
            failed.push(format!("{}: {:?}", check.id, r.state));
        }
    }
    assert!(failed.is_empty(), "product checks: {failed:#?}");
    let wrong = independent_readers_agree(&merged, &records);
    assert!(wrong.is_empty(), "the GUI's exports in independent readers: {wrong:#?}");
    eprintln!("MVP exit from the GUI: {seconds:.0} s");
}

/// The product checks of the nightly frame on a run that is already there: the folder of
/// `PXC_EXIT_RUN` holds the result of [`mvp_exit_phone28`]'s first request (`exit-1.json`) and its
/// project (`project/`). Seconds, not hours: for the loop of a fix after a failed exit run.
#[test]
#[ignore = "tier 1: the checks of a kept MVP exit run (PXC_EXIT_RUN)"]
fn mvp_exit_checks_of_a_kept_run() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let fixture = Fixture::open(&manifest::load_named(&repo, PHONE28).unwrap(), &repo);
    let dir =
        PathBuf::from(std::env::var_os("PXC_EXIT_RUN").expect("PXC_EXIT_RUN names the folder of a run"));
    let result: CommandResult = serde_json::from_slice(&fs::read(dir.join("exit-1.json")).unwrap()).unwrap();
    let output = RunOutput { project: dir.join("project.pxc"), result: result.clone(), seconds: 0.0 };
    let records = evaluate_phone28(&fixture, Some(&Ok(output)));
    for (check, r) in PHONE28_CHECKS.iter().zip(&records[1..]) {
        eprintln!("{} {} {:?} {:?}", check.stage, check.id, r.state, r.values);
    }
    eprintln!("independent readers: {:#?}", independent_readers_agree(&result, &records));
}

/// FV-07 from the GUI (pxc-7q75), on a copy of the `phone-28` photos: the example graph run from
/// "Run pipeline file" (its dialog reads and estimates it first) through C13; the photo folder
/// moved and found again by "Locate photos", and the graph run again from the dialog with its
/// `add_images` step switched off: no processing step after ingest computes again; then one
/// photo changed (other bytes, the same picture), marked by a run of the ingest step alone and
/// accepted by "Use the changed photos" after its estimate: the next run computes again only
/// what depends on that photo (the features of the other photos stay).
///
/// `cargo test --release -p parallaxcraft-cli --test it fv07_gui -- --ignored --nocapture`,
/// through the heavy-run gate with the GPU, with `PARALLAXCRAFT_DATA_DIR` as for
/// [`mvp_exit_phone28_gui`] and `PXC_EXIT_DIR` set. Each part fits one GPU job:
/// `PXC_FV07_PART=1` makes the project in `PXC_EXIT_DIR` (the first run), `2` continues there with
/// the relink, `3` with the changed photo. Unset, all three run in one process.
#[test]
#[ignore = "tier 1: FV-07 on phone-28, from the GUI"]
fn fv07_gui_run_pipeline_relink_and_changed_photo() {
    use parallaxcraft_ui::shell::PathAsk;

    let part = std::env::var("PXC_FV07_PART").unwrap_or_default();
    let doing = |p: &str| part.is_empty() || part == p;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let work: PathBuf =
        std::env::var_os("PXC_EXIT_DIR").map_or_else(|| tmp.path().to_path_buf(), PathBuf::from);
    let (photos, moved) = (work.join("photos"), work.join("photos-moved"));
    let started = Instant::now();
    let mut gui = Gui::new();
    // The dialog of a pipeline file: checked, estimated, run with `switch` (step id, on) set.
    let run = |gui: &mut Gui, name: &str, text: &str, switches: &[(&str, bool)]| -> CommandResult {
        let file = work.join(format!("{name}.toml"));
        fs::write(&file, text).unwrap();
        gui.shell.paths_given(PathAsk::RunPipeline, vec![file]);
        for (id, on) in switches {
            let dialog = gui.shell.pipeline.as_mut().expect("the pipeline dialog");
            let at = dialog.steps.iter().position(|s| s.id == *id).unwrap_or_else(|| panic!("no step {id}"));
            dialog.set_switch(at, *on);
            gui.shell.refresh_pipeline_estimate();
        }
        gui.settle(&format!("{name}: the dialog's estimate"));
        let dialog = gui.shell.pipeline.as_ref().expect("the pipeline dialog");
        assert!(dialog.blocked().is_none(), "{name}: {:?}", dialog.blocked());
        for (_, line) in dialog.preflight.iter().flat_map(|p| p.lines()) {
            eprintln!("{name} estimate: {line}");
        }
        gui.shell.run_pipeline();
        gui.job(name);
        gui.jobs.last().cloned().unwrap()
    };
    // Per stage: tasks, those that ran (committed less the cache hits), whether it was reused.
    let tasks = |r: &CommandResult| -> Vec<(String, u64, u64, bool)> {
        r.stages
            .iter()
            .map(|s| (s.stage.clone(), s.tasks, s.committed - s.hits, s.reused.is_some()))
            .collect()
    };
    // A part in a process of its own opens the project the first part made.
    let project = work.join("project.pxc");
    let open = |gui: &mut Gui| {
        if gui.shell.project.as_deref() != Some(project.as_path()) {
            gui.shell.paths_given(PathAsk::OpenProject, vec![project.clone()]);
            gui.settle("project.open");
        }
    };

    if doing("1") {
        let source = Fixture::open(&manifest::load_named(&repo, PHONE28).unwrap(), &repo);
        let source = source.as_ref().unwrap().pipeline_input().photos;
        fs::create_dir_all(&photos).unwrap();
        for entry in fs::read_dir(&source).unwrap() {
            let path = entry.unwrap().path();
            if path.is_file() {
                fs::copy(&path, photos.join(path.file_name().unwrap())).unwrap();
            }
        }
        // 1. The whole graph from the dialog.
        let first = run(&mut gui, "fv07-1", &pipeline_file(&repo, &photos, "create", "exports1"), &[]);
        let steps: Vec<&str> = first.stages.iter().map(|s| s.stage.as_str()).collect();
        assert_eq!(steps, [&PROCESSING[..], &EXPORTS[..]].concat(), "every job step of the example file");
        eprintln!("run 1: {:.0} s, tasks {:?}", started.elapsed().as_secs_f64(), tasks(&first));
    }

    if doing("2") {
        // 2. The folder moved, found again; the graph again with add_images off.
        open(&mut gui);
        fs::rename(&photos, &moved).unwrap();
        gui.shell.paths_given(PathAsk::LocatePhotos, vec![moved.clone()]);
        gui.settle("images.relink");
        let report = gui.shell.relink.clone().expect("the relink report");
        assert!(report.not_found.is_empty() && !report.found.is_empty(), "{report:?}");
        let again = Instant::now();
        let second =
            run(&mut gui, "fv07-2", &pipeline_file(&repo, &moved, "open", "exports2"), &[("photos", false)]);
        eprintln!("run 2 after relink: {:.0} s, tasks {:?}", again.elapsed().as_secs_f64(), tasks(&second));
        let computed: Vec<_> = second
            .stages
            .iter()
            .filter(|s| PROCESSING[1..].contains(&s.stage.as_str()) && s.committed > s.hits)
            .map(|s| (s.stage.clone(), s.committed - s.hits))
            .collect();
        assert!(computed.is_empty(), "after the relink these computed again: {computed:?}");
    }
    if !doing("3") {
        return;
    }
    open(&mut gui);

    // 3. One photo with other bytes: the same JPEG with bytes after its end, which no decoder
    // reads, so the picture is the same and only the content hash differs.
    let mut names: Vec<PathBuf> = fs::read_dir(&moved).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    let jpeg = |p: &&PathBuf| {
        p.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
    };
    let changed = names.iter().find(jpeg).expect("a JPEG photo");
    let mut bytes = fs::read(changed).unwrap();
    bytes.extend_from_slice(b"pxc-7q75 changed bytes");
    fs::write(changed, bytes).unwrap();
    let label = changed.file_stem().unwrap().to_str().unwrap().to_string();
    let text = pipeline_file(&repo, &moved, "open", "exports3");
    let mut only_ingest: Vec<(&str, bool)> = vec![("photos", false)];
    let file_steps = parallaxcraft_pipeline::workflow::step_switches(&text, false).unwrap();
    for s in &file_steps {
        if s.kind != "ingest" && s.id != "photos" {
            only_ingest.push((s.id.as_str(), false));
        }
    }
    let marked = run(&mut gui, "fv07-3", &text, &only_ingest);
    eprintln!("ingest alone: {:?}", tasks(&marked));
    gui.shell.open_use_changed(Vec::new());
    gui.settle("use changed: its estimate");
    let dialog = gui.shell.use_changed.clone().expect("the dialog");
    eprintln!("use changed: {:?}", dialog.notes);
    for (_, line) in dialog.preflight.iter().flat_map(|p| p.lines()) {
        eprintln!("use changed estimate: {line}");
    }
    assert!(dialog.blocked().is_none(), "{:?}", dialog.blocked());
    assert!(dialog.notes.iter().any(|n| n.contains(&label)), "it names {label}: {:?}", dialog.notes);
    gui.shell.run_use_changed();
    gui.settle("images.use_changed");

    let again = Instant::now();
    let fourth = run(&mut gui, "fv07-4", &text, &[("photos", false)]);
    eprintln!(
        "run after accepting {label}: {:.0} s, tasks {:?}",
        again.elapsed().as_secs_f64(),
        tasks(&fourth)
    );
    // C2 runs the work of the changed photo; the work of the others comes from the cache.
    let features = stage(&fourth, "c02");
    assert!(
        features.reused.is_none() && features.hits > 0 && features.committed > features.hits,
        "only the work of {label} computes again in C2: {features:?}"
    );
    for s in &fourth.stages {
        assert!(
            matches!(s.outcome.as_str(), "ok" | "partial"),
            "{} ended {}: {:?}",
            s.step,
            s.outcome,
            s.reason
        );
    }
    eprintln!("FV-07 GUI: {:.0} s in all", started.elapsed().as_secs_f64());
}
