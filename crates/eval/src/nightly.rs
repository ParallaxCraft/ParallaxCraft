//! The nightly `phone-28` frame (tier 1, plans/plan.md §8.6; D16, D18): the photos through the
//! current graph (the pipeline file `examples/stub-run.toml`, every C1 to C13 step), then every
//! product check of [`crate::cases::PHONE28_CHECKS`]. `phone-28` has no truth: its records show
//! completion, time, and product checks, never an error number or an accuracy claim. A stage
//! that the milestone does not have yet is not a failure: its check is "not run".
//!
//! The run goes through the product's own path: the pipeline file through the release CLI, as a
//! user runs it, with its runner processes and `--gpu auto` (the speed bar is with the GPU, D38;
//! the CPU depth path on `phone-28` takes hours, owner 2026-12-07). The scheduler of the nightly
//! run is not stated in the plan; the entry is the ignored test `nightly_phone28_frame` of this
//! crate, in a `Swarm/jobs.py run --gpu` job after `cargo build --release -p parallaxcraft-cli`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use parallaxcraft_client::CommandResult;

use crate::cases::{Measured, PHONE28_CHECKS, ProductCheck, RunOutput};
use crate::fixture::{Fixture, FixtureError};
use crate::manifest::{self, Threshold};
use crate::record::{self, Record, State};

/// The name of the fixture.
pub const PHONE28: &str = "phone-28";

/// The pipeline file of the current graph, relative to the repository root.
pub const GRAPH_FILE: &str = "examples/stub-run.toml";

/// The `gpu` setting of the run: the GPU where there is one, the CPU path only as the fallback.
pub const GPU: &str = "auto";

/// The CLI of the run: the one `PARALLAXCRAFT_CLI` names, else the release build of `repo`.
pub fn cli_program(repo: &Path) -> Result<PathBuf, String> {
    let path = std::env::var_os("PARALLAXCRAFT_CLI")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("target").join("release").join("parallaxcraft-cli"));
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "{}: no CLI (cargo build --release -p parallaxcraft-cli, or name one in PARALLAXCRAFT_CLI)",
            path.display()
        ))
    }
}

/// Runs the graph of [`GRAPH_FILE`] on the photos folder `photos` (read-only; the pipeline file,
/// the project, the exports, the app data and the scratch cache go to `work`, made if missing)
/// through the CLI of [`cli_program`] with `--gpu` [`GPU`].
pub fn run_graph(repo: &Path, photos: &Path, work: &Path) -> Result<RunOutput, String> {
    run_graph_with(repo, photos, work, &GraphOptions::default())
}

/// What a run changes in the graph of [`GRAPH_FILE`]: the steps after the last one dropped, and
/// the parameters of a processing profile merged into the steps of each kind
/// ([`crate::manifest::Profile`]).
#[derive(Clone, Debug, Default)]
pub struct GraphOptions<'a> {
    /// The kind of the last step that runs (`orient`: C1 to C3); `None`: every step.
    pub last_kind: Option<&'a str>,
    /// Step parameters by step kind, merged over the file's own.
    pub params: Option<&'a BTreeMap<String, toml::Table>>,
    /// The fixture's mask folder (absolute) and the name of a photo's mask in it
    /// ([`crate::fixture::PipelineInput::mask_import`]): an `import_masks` step after the
    /// photos; where they act is the steps' own setting (the match step's `mask_keypoints` is
    /// off by default). The masks are a pipeline input of the fixture (its usable source
    /// region), never truth.
    pub masks: Option<(&'a Path, &'a str)>,
    /// The `--gpu` setting of the CLI (`auto`, `off`, ...); `None`: [`GPU`]. Small runs that do
    /// not fill the GPU run with `off` beside the GPU jobs.
    pub gpu: Option<&'a str>,
    /// The camera model that the user sets for the set's one sensor (the fixture's sensor setup,
    /// [`crate::fixture::PipelineInput::camera_model`]): the run is two requests
    /// ([`graph_files`]). `None`: the model ingest gives it, one request.
    pub camera_model: Option<&'a str>,
}

/// The mask file name of a photo in a fixture's mask folder, unless its manifest names another
/// (`[input] mask_pattern`): the synthetic scenes' `masks/<camera>.png`.
pub const FIXTURE_MASK_PATTERN: &str = "{filename}.png";

/// [`run_graph`] with [`GraphOptions`]. Each call is a cold run when `work` is new: its own
/// project, app data and scratch cache, no result of another run.
pub fn run_graph_with(
    repo: &Path,
    photos: &Path,
    work: &Path,
    options: &GraphOptions<'_>,
) -> Result<RunOutput, String> {
    let run = run_graph_ended(repo, photos, work, options)?;
    match run.failure() {
        Some(f) => Err(f),
        None => Ok(run),
    }
}

/// [`run_graph_with`] that also returns a job that ended failed or cancelled
/// ([`RunOutput::failure`]), for a measure that judges the failure itself (an expected refusal).
/// The error is a run that did not give a result at all.
pub fn run_graph_ended(
    repo: &Path,
    photos: &Path,
    work: &Path,
    options: &GraphOptions<'_>,
) -> Result<RunOutput, String> {
    let text = std::fs::read_to_string(repo.join(GRAPH_FILE)).map_err(|e| format!("{GRAPH_FILE}: {e}"))?;
    run_files(repo, &graph_files(&text, photos, options)?, work, options.gpu, "nightly")
}

/// [`run_graph_ended`] on the project that an earlier call left in `work`, when there is one: its
/// results stand for the steps that did not change. `request` names this call's requests; a
/// request of the same name with the same steps gives that request's result again.
pub fn run_graph_kept(
    repo: &Path,
    photos: &Path,
    work: &Path,
    options: &GraphOptions<'_>,
    request: &str,
) -> Result<RunOutput, String> {
    let text = std::fs::read_to_string(repo.join(GRAPH_FILE)).map_err(|e| format!("{GRAPH_FILE}: {e}"))?;
    let mut files = graph_files(&text, photos, options)?;
    if let Some(project) = files.first_mut().and_then(|f| f.get_mut("project")?.as_table_mut())
        && project.get("path").and_then(toml::Value::as_str).is_some_and(|p| work.join(p).exists())
    {
        project.insert("mode".into(), "open".into());
    }
    run_files(repo, &files, work, options.gpu, request)
}

/// Runs the pipeline files one after another through the CLI, in `work` (made if missing), and
/// gives the last one's result, or the first that ended without its own.
fn run_files(
    repo: &Path,
    files: &[toml::Table],
    work: &Path,
    gpu: Option<&str>,
    request: &str,
) -> Result<RunOutput, String> {
    let cli = cli_program(repo)?;
    let (data, scratch) = (work.join("data"), work.join("scratch"));
    for folder in [work, &data, &scratch] {
        std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    }
    let start = Instant::now();
    let mut run = None;
    for (n, file) in files.iter().enumerate() {
        let file_text = toml::to_string(file).map_err(|e| e.to_string())?;
        let name = if n + 1 == files.len() { "graph.toml".to_string() } else { format!("graph-{n}.toml") };
        let file_path = work.join(name);
        std::fs::write(&file_path, file_text).map_err(|e| format!("{}: {e}", file_path.display()))?;
        // ubs:ignore[rust.security.command-executable] The program is our own CLI: the release build of this checkout, or the one the developer names in PARALLAXCRAFT_CLI.
        let output = std::process::Command::new(&cli)
            .env("PARALLAXCRAFT_DATA_DIR", &data)
            .env("PARALLAXCRAFT_SCRATCH", &scratch)
            .args(["--gpu", gpu.unwrap_or(GPU), "pipeline", "run"])
            .arg(&file_path)
            .args(["--request-id", &format!("{request}-{}", n + 1)])
            .stderr(std::process::Stdio::inherit())
            .output()
            .map_err(|e| format!("{}: {e}", cli.display()))?;
        let result: CommandResult = serde_json::from_slice(&output.stdout)
            .map_err(|e| format!("the result of {} does not read ({}): {e}", cli.display(), output.status))?;
        let project = file
            .get("project")
            .and_then(|p| p.get("path"))
            .and_then(toml::Value::as_str)
            .map(|p| work.join(p))
            .unwrap_or_else(|| work.to_path_buf());
        let out = RunOutput { project, result, seconds: start.elapsed().as_secs_f64() };
        // A first request that ended without its result is the run's outcome.
        let failed = out.failure().is_some();
        run = Some(out);
        if failed {
            break;
        }
    }
    run.ok_or_else(|| "no request".into())
}

/// The id of the `set_sensor` step that [`GraphOptions::camera_model`] adds.
pub const SENSOR_STEP: &str = "fixture-sensor";

/// The pipeline files of a run, in order, from the text of [`GRAPH_FILE`]: one request, or with
/// [`GraphOptions::camera_model`] two on the same project. A sensor edit needs the image
/// inventory of an earlier ingest, and a request's setup edits all come before its job, so the
/// first request runs the graph up to its ingest step, and the second opens that project, sets
/// the only sensor's camera model (a `set_sensor` step after the photos) and runs the graph.
pub fn graph_files(
    text: &str,
    photos: &Path,
    options: &GraphOptions<'_>,
) -> Result<Vec<toml::Table>, String> {
    let mut file: toml::Table = toml::from_str(text).map_err(|e| format!("{GRAPH_FILE}: {e}"))?;
    let kind = |s: &toml::Value| s.get("kind").and_then(toml::Value::as_str).map(str::to_string);
    let photos_text = photos.to_str().ok_or("the photos path is not UTF-8")?;
    let Some(toml::Value::Array(steps)) = file.get_mut("step") else {
        return Err(format!("{GRAPH_FILE} has no steps"));
    };
    // Point the one add_images step at the photos.
    let photo_steps: Vec<usize> =
        (0..steps.len()).filter(|&i| kind(&steps[i]).as_deref() == Some("add_images")).collect();
    let [at] = photo_steps[..] else {
        return Err(format!("{GRAPH_FILE} has {} add_images steps, expected 1", photo_steps.len()));
    };
    if let Some(step) = steps[at].as_table_mut() {
        step.insert("folder".into(), photos_text.into());
    }
    let mut after_photos = at + 1;
    if let Some((masks, pattern)) = options.masks {
        let folder = masks.to_str().ok_or("the mask folder is not UTF-8")?;
        let step = toml::Table::from_iter([
            ("id".to_string(), toml::Value::from("fixture-masks")),
            ("kind".to_string(), "import_masks".into()),
            ("folder".to_string(), folder.into()),
            ("pattern".to_string(), pattern.into()),
        ]);
        steps.insert(after_photos, toml::Value::Table(step));
        after_photos += 1;
    }
    if let Some(last) = options.last_kind {
        let end = steps
            .iter()
            .position(|s| kind(s).as_deref() == Some(last))
            .ok_or_else(|| format!("{GRAPH_FILE} has no {last} step"))?;
        steps.truncate(end + 1);
    }
    for (kind_name, params) in options.params.into_iter().flatten() {
        let mut found = false;
        for step in steps.iter_mut().filter_map(toml::Value::as_table_mut) {
            if step.get("kind").and_then(toml::Value::as_str) != Some(kind_name.as_str()) {
                continue;
            }
            found = true;
            let own = step.entry("params").or_insert_with(|| toml::Value::Table(toml::Table::new()));
            let own = own.as_table_mut().ok_or_else(|| format!("{GRAPH_FILE}: {kind_name} params"))?;
            own.extend(params.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        if !found {
            return Err(format!("the profile sets {kind_name}, but the graph has no such step"));
        }
    }
    let Some(model) = options.camera_model else {
        return Ok(vec![file]);
    };
    let mut first = file.clone();
    if let Some(toml::Value::Array(steps)) = first.get_mut("step") {
        let ingest = steps
            .iter()
            .position(|s| kind(s).as_deref() == Some("ingest"))
            .ok_or_else(|| format!("{GRAPH_FILE} has no ingest step: the sensor setup needs one"))?;
        steps.truncate(ingest + 1);
    }
    if let Some(toml::Value::Array(steps)) = file.get_mut("step") {
        let step = toml::Table::from_iter([
            ("id".to_string(), toml::Value::from(SENSOR_STEP)),
            ("kind".to_string(), "set_sensor".into()),
            (
                "setup".to_string(),
                toml::Value::Table(toml::Table::from_iter([("model".to_string(), model.into())])),
            ),
        ]);
        steps.insert(after_photos, toml::Value::Table(step));
    }
    let project = file.get_mut("project").and_then(toml::Value::as_table_mut);
    project.ok_or_else(|| format!("{GRAPH_FILE} has no [project]"))?.insert("mode".into(), "open".into());
    Ok(vec![first, file])
}

/// The nightly frame: checksums, the run into `work`, every product check; the records and the
/// report go to `work` too.
pub fn run_phone28(repo: &Path, work: &Path) -> Result<Vec<Record>, String> {
    let manifest = manifest::load_named(repo, PHONE28).map_err(|e| e.to_string())?;
    let fixture = Fixture::open(&manifest, repo);
    let run = match &fixture {
        Ok(f) => Some(run_graph(repo, &f.pipeline_input().photos, work)),
        Err(_) => None,
    };
    let records = evaluate_phone28(&fixture, run.as_ref());
    record::write(work, "Nightly phone-28 report", &records).map_err(|e| e.to_string())?;
    Ok(records)
}

/// The records of the nightly frame: the run itself, then one per product check.
pub fn evaluate_phone28(
    fixture: &Result<Fixture, FixtureError>,
    run: Option<&Result<RunOutput, String>>,
) -> Vec<Record> {
    let hash = fixture.as_ref().ok().map(|f| f.hash().to_string());
    let base = |check: String, stage: &str, state: State| Record {
        check,
        fixture: PHONE28.into(),
        stage: stage.into(),
        state,
        values: BTreeMap::new(),
        thresholds: BTreeMap::new(),
        fixture_hash: hash.clone(),
        truth_provenance: Some("none".into()),
        used_for_tuning: Some(false),
        evaluator: crate::EVALUATOR_VERSION.into(),
        profile: None,
        runs: Vec::new(),
    };
    let run_state = match (fixture, run) {
        (Err(e), _) => e.state(),
        (Ok(_), None) => State::NotRun { reason: "no run".into() },
        (Ok(_), Some(Err(e))) => State::Failed { reason: e.clone() },
        (Ok(_), Some(Ok(_))) => State::Reported,
    };
    let mut run_record = base(format!("run@{PHONE28}"), "pipeline", run_state);
    if let Some(Ok(r)) = run {
        run_record.values.insert("seconds".into(), r.seconds);
        let ok = r.result.stages.iter().filter(|s| s.outcome == "ok").count();
        run_record.values.insert("stages_ok".into(), ok as f64);
        run_record.values.insert("stages".into(), r.result.stages.len() as f64);
    }
    let thresholds = fixture.as_ref().map(|f| f.manifest().thresholds.clone()).unwrap_or_default();
    let comparison = fixture.as_ref().map(Fixture::comparison).unwrap_or_default();
    let mut records = vec![run_record];
    for check in PHONE28_CHECKS {
        let mut record = base(format!("{}@{PHONE28}", check.id), check.stage, State::Reported);
        check_into(check, run.and_then(|r| r.as_ref().ok()), &comparison, &thresholds, &mut record);
        records.push(record);
    }
    records
}

/// Runs one product check. Its values are judged by the manifest's thresholds (the frozen
/// conditions, such as the C3 count); with none they are reported. No value is an accuracy
/// claim (D18).
fn check_into(
    check: &ProductCheck,
    run: Option<&RunOutput>,
    comparison: &[std::path::PathBuf],
    thresholds: &BTreeMap<String, Threshold>,
    record: &mut Record,
) {
    let Some(f) = check.check else {
        record.state =
            State::NotRun { reason: format!("no product check: stage {} has not added it", check.stage) };
        return;
    };
    let Some(run) = run else {
        record.state = State::NotRun { reason: "no finished run".into() };
        return;
    };
    match f(run, comparison) {
        Measured::Values(values) => {
            let (state, used) = record::judge(check.id, &values, thresholds);
            record.state = state;
            record.values = values;
            record.thresholds = used;
        }
        Measured::Failed(reason) => record.state = State::Failed { reason },
        Measured::NotRun(reason) => record.state = State::NotRun { reason },
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use parallaxcraft_pipeline::workflow::{ProjectMode, SetupStep, parse_toml};

    use super::*;

    /// A fixture's sensor setup reaches the pipeline as two requests on one project, both valid
    /// pipeline files of the current graph: the first through ingest, the second opening the
    /// project, setting the only sensor's model before its job, and running the rest. Guards the
    /// M1 gate's fisheye scenes (pxc-fugr): a dropped step runs them with the frame model, and a
    /// sensor edit in the first request is refused (no inventory yet).
    #[test]
    fn a_stated_camera_model_is_a_set_sensor_step_of_a_second_request() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text = std::fs::read_to_string(repo.join(GRAPH_FILE)).unwrap();
        let photos = Path::new("/photos");
        let masks = Path::new("/masks");
        let options = GraphOptions {
            last_kind: Some("orient"),
            masks: Some((masks, FIXTURE_MASK_PATTERN)),
            camera_model: Some("fisheye"),
            ..GraphOptions::default()
        };
        let files = graph_files(&text, photos, &options).unwrap();
        let parsed: Vec<_> = files
            .iter()
            .map(|f| parse_toml(&toml::to_string(f).unwrap(), std::env::temp_dir().as_path()).unwrap())
            .collect();
        let [first, second] = &parsed[..] else { panic!("{} requests", parsed.len()) };
        let stages = |w: &parallaxcraft_pipeline::workflow::Workflow| {
            w.enabled_steps().map(|s| s.stage.clone()).collect::<Vec<_>>()
        };
        assert_eq!(stages(first), ["c01"]);
        assert_eq!(stages(second), ["c01", "c02", "c03"]);
        assert_eq!((first.project.mode, second.project.mode), (ProjectMode::Create, ProjectMode::Open));
        assert_eq!(first.project.path, second.project.path);
        let sensor_steps = |w: &parallaxcraft_pipeline::workflow::Workflow| {
            w.setup
                .iter()
                .filter_map(|s| match s {
                    SetupStep::SetSensor { sensor, setup, .. } => Some((sensor.clone(), setup.model.clone())),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert!(sensor_steps(first).is_empty());
        assert_eq!(sensor_steps(second), [(None, Some("fisheye".to_string()))]);
        for w in [first, second] {
            assert!(w.setup.iter().any(|s| matches!(s, SetupStep::ImportMasks { .. })), "the masks");
        }

        // No stated model: one request, as before.
        let one = graph_files(&text, photos, &GraphOptions { camera_model: None, ..options }).unwrap();
        assert_eq!(one.len(), 1);
    }
}
