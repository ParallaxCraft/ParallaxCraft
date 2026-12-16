//! `cargo xtask accuracy` (plans/plan.md §8.9): every fixture manifest and every measure case
//! into result records and a report. A case with no measure, a fixture that is not there, and a
//! measure with no run are all "not run", each with its reason, in the report.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::cases::{CaseInput, MEASURE_CASES, MeasureCase, Measured, RunKind, RunOutput};
use crate::fixture::{Fixture, FixtureError};
use crate::manifest::{self, Manifest, ManifestError};
use crate::nightly;
use crate::record::{self, Record, State};

/// The options of a run.
#[derive(Clone, Debug)]
pub struct Options {
    /// The repository root.
    pub repo: PathBuf,
    /// Where `results.json`, `report.md`, and the run projects go.
    pub out: PathBuf,
    /// Run the pipeline on each fixture that has a case with a measure. Without it, such cases
    /// are "not run: no run".
    pub run_pipeline: bool,
}

/// Runs every manifest and case, writes the records and the report, and returns the records.
pub fn run(options: &Options) -> Result<Vec<Record>, AccuracyError> {
    let manifests = manifest::load_all(&options.repo)?;
    let mut records = Vec::new();
    let mut fixtures: BTreeMap<String, Result<Fixture, FixtureError>> = BTreeMap::new();
    for m in &manifests {
        let fixture = Fixture::open(m, &options.repo);
        records.push(fixture_record(m, &fixture));
        fixtures.insert(m.name.clone(), fixture);
    }
    let mut runs: BTreeMap<(String, RunKind), Result<MadeRun, String>> = BTreeMap::new();
    for case in MEASURE_CASES {
        for name in case.fixtures {
            let fixture = fixtures.get(*name);
            let run = match (fixture, case.measure, options.run_pipeline) {
                (Some(Ok(f)), Some(_), true) => {
                    Some(runs.entry(((*name).to_string(), case.run)).or_insert_with(|| {
                        match case.run {
                            RunKind::Graph => {
                                let input = f.pipeline_input();
                                let graph = nightly::GraphOptions {
                                    masks: input.mask_import(),
                                    camera_model: input.camera_model.as_deref(),
                                    ..nightly::GraphOptions::default()
                                };
                                nightly::run_graph_with(
                                    &options.repo,
                                    &input.photos,
                                    &options.out.join("runs").join(name),
                                    &graph,
                                )
                                .map(|r| (r, BTreeMap::new()))
                            }
                            RunKind::OrthoBenchmark => crate::ortho_bench::run(
                                &options.repo,
                                f,
                                &options.out.join("runs").join(format!("{name}-ortho-benchmark")),
                            )
                            .map(|b| (b.run, b.inputs)),
                        }
                    }))
                }
                _ => None,
            };
            let run = run.map(|r| &*r);
            let mut record = evaluate(case, name, fixture, run.map(|r| r.as_ref().map(|(r, _)| r)));
            // The run inputs that the evaluator made (E §8.4: the record stores them).
            if let Some(Ok((_, inputs))) = run {
                record.values.extend(inputs.iter().map(|(k, v)| (format!("input_{k}"), *v)));
            }
            records.push(record);
        }
    }
    record::write(&options.out, "Accuracy report", &records).map_err(AccuracyError::Write)?;
    Ok(records)
}

/// A run of a fixture and the run inputs that the evaluator made for it, by name.
type MadeRun = (RunOutput, BTreeMap<String, f64>);

/// An accuracy run that could not finish.
#[derive(Debug, thiserror::Error)]
pub enum AccuracyError {
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error("writing the report: {0}")]
    Write(std::io::Error),
}

/// The record of a fixture's own checks: its checksums.
pub fn fixture_record(manifest: &Manifest, fixture: &Result<Fixture, FixtureError>) -> Record {
    let (state, hash) = match fixture {
        Ok(f) => (State::Passed, Some(f.hash().to_string())),
        Err(e) => (e.state(), None),
    };
    Record {
        check: format!("checksums@{}", manifest.name),
        fixture: manifest.name.clone(),
        stage: "fixture".into(),
        state,
        values: BTreeMap::new(),
        thresholds: BTreeMap::new(),
        fixture_hash: hash,
        truth_provenance: Some(format!("{:?}", manifest.truth.provenance).to_lowercase()),
        used_for_tuning: Some(manifest.used_for_tuning),
        evaluator: crate::EVALUATOR_VERSION.into(),
        profile: None,
        runs: Vec::new(),
    }
}

/// The record of one measure case on one fixture. `fixture` is `None` when the fixture has no
/// manifest; `run` is `None` when no run was made.
pub fn evaluate(
    case: &MeasureCase,
    name: &str,
    fixture: Option<&Result<Fixture, FixtureError>>,
    run: Option<Result<&RunOutput, &String>>,
) -> Record {
    evaluate_in(case, name, manifest::DEFAULT_PROFILE, fixture, run)
}

/// [`evaluate`] for a run of `profile`: judged only by the thresholds of that profile, and by
/// the rules of the case's definition.
pub fn evaluate_in(
    case: &MeasureCase,
    name: &str,
    profile: &str,
    fixture: Option<&Result<Fixture, FixtureError>>,
    run: Option<Result<&RunOutput, &String>>,
) -> Record {
    let mut record = Record {
        check: format!("{}@{name}", case.id),
        fixture: name.into(),
        stage: case.stage.into(),
        state: State::NotRun { reason: String::new() },
        values: BTreeMap::new(),
        thresholds: BTreeMap::new(),
        fixture_hash: None,
        truth_provenance: None,
        used_for_tuning: None,
        evaluator: crate::EVALUATOR_VERSION.into(),
        profile: (profile != manifest::DEFAULT_PROFILE).then(|| profile.to_string()),
        runs: run.and_then(|r| r.ok()).map(|r| r.project.display().to_string()).into_iter().collect(),
    };
    let fixture = match fixture {
        None => {
            record.state = State::NotRun { reason: format!("no manifest tests/fixtures/{name}.toml") };
            return record;
        }
        Some(Err(e)) => {
            record.state = e.state();
            return record;
        }
        Some(Ok(f)) => f,
    };
    let m = fixture.manifest();
    record.fixture_hash = Some(fixture.hash().into());
    record.truth_provenance = Some(format!("{:?}", m.truth.provenance).to_lowercase());
    record.used_for_tuning = Some(m.used_for_tuning);
    let Some(measure) = case.measure else {
        record.state = State::NotRun { reason: format!("no measure: stage {} has not added it", case.stage) };
        return record;
    };
    let run = match run {
        Some(Err(e)) => {
            record.state = State::Failed { reason: format!("the run failed: {e}") };
            return record;
        }
        Some(Ok(r)) => Some(r),
        None => None,
    };
    match measure(&CaseInput { fixture, run }) {
        Measured::Values(values) => {
            let (state, thresholds) = record::judge_in(case.id, profile, &values, &m.thresholds, case.rules);
            record.state = state;
            record.values = values;
            record.thresholds = thresholds;
        }
        Measured::Failed(reason) => record.state = State::Failed { reason },
        Measured::NotRun(reason) => record.state = State::NotRun { reason },
    }
    record
}

/// The depth and dense cloud cases of one fixture from one run of the pipeline through C6 at
/// the shipped settings (the public sets' development and evaluation scenes, M4-09): its
/// records, judged by the fixture's thresholds.
pub fn run_dense_fixture(
    repo: &Path,
    out: &Path,
    name: &str,
    gpu: Option<&str>,
) -> Result<Vec<Record>, String> {
    let manifest = manifest::load_all(repo)
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|m| m.name == name)
        .ok_or_else(|| format!("no manifest tests/fixtures/{name}.toml"))?;
    let fixture = Fixture::open(&manifest, repo);
    let mut records = vec![fixture_record(&manifest, &fixture)];
    let cases: Vec<&MeasureCase> =
        MEASURE_CASES.iter().filter(|c| c.id == "depth" || c.id == "dense_cloud").collect();
    let run = fixture.as_ref().ok().map(|f| {
        let input = f.pipeline_input();
        let graph = nightly::GraphOptions {
            last_kind: Some("dense_cloud"),
            params: None,
            masks: input.mask_import(),
            camera_model: input.camera_model.as_deref(),
            gpu,
        };
        nightly::run_graph_ended(repo, &input.photos, &out.join("runs").join(name), &graph)
    });
    for case in cases {
        let run = run.as_ref().map(|r| r.as_ref());
        records.push(evaluate(case, name, Some(&fixture), run));
    }
    record::write(out, &format!("Depth and dense cloud on {name}"), &records)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(records)
}

/// The C4 gate's known-rotation case at tier 1 (plan §8.10 row C4): each fixture of
/// [`crate::cases::MODEL_FRAME_FIXTURES`] run cold from its photos through the model frame only,
/// judged by the `model_frame` case; the records and the report in `out`.
pub fn run_model_frame(repo: &Path, out: &Path, gpu: Option<&str>) -> Result<Vec<Record>, String> {
    let manifests = manifest::load_all(repo).map_err(|e| e.to_string())?;
    let case = MEASURE_CASES.iter().find(|c| c.id == "model_frame").ok_or("no model_frame case")?;
    let mut records = Vec::new();
    for name in crate::cases::MODEL_FRAME_FIXTURES {
        let manifest = manifests
            .iter()
            .find(|m| m.name == *name)
            .ok_or_else(|| format!("no manifest tests/fixtures/{name}.toml"))?;
        let fixture = Fixture::open(manifest, repo);
        records.push(fixture_record(manifest, &fixture));
        let run = fixture.as_ref().ok().map(|f| {
            let input = f.pipeline_input();
            let graph = nightly::GraphOptions {
                last_kind: Some("model_frame"),
                params: None,
                masks: input.mask_import(),
                camera_model: input.camera_model.as_deref(),
                gpu,
            };
            nightly::run_graph_ended(repo, &input.photos, &out.join("runs").join(name), &graph)
        });
        records.push(evaluate(case, name, Some(&fixture), run.as_ref().map(|r| r.as_ref())));
    }
    record::write(out, "The model frame against the known rotation", &records)
        .map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(records)
}

/// The default output folder below the repository root.
pub fn default_out(repo: &Path) -> PathBuf {
    repo.join("target").join("accuracy")
}
