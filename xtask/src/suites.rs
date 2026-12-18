//! `cargo xtask accuracy <suite>`: the suites of M1-11 (`pxc-uwuu`). Each writes its records and
//! report to the output folder and returns a one-line summary.

use std::path::Path;

use parallaxcraft_eval::record::{Record, State};
use parallaxcraft_eval::tier2r;
use parallaxcraft_synth::gate;

pub fn run(
    repo: &Path,
    out: &Path,
    suite: &str,
    only: Vec<String>,
    gpu: Option<String>,
) -> Result<String, String> {
    let options = |development, stage| gate::Options {
        repo: repo.to_path_buf(),
        out: out.to_path_buf(),
        development,
        only: only.clone(),
        gpu: gpu.clone(),
        stage,
    };
    let write = |name: &str, text: &str| {
        std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
        let path = out.join(name);
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok::<_, String>(path)
    };
    match suite {
        "m1-dev-study" => {
            let run = gate::run(&options(true, gate::Stage::Orientation), None)?;
            let path = write("proposed-thresholds.toml", &gate::proposal_text(&run.records, &run.facts)?)?;
            Ok(format!("{}; proposed thresholds: {}", summary(out, &run.records), path.display()))
        }
        "m1-gate" => {
            let thresholds = gate::load_thresholds(repo)?;
            let run = gate::run(&options(false, gate::Stage::Orientation), Some(&thresholds))?;
            Ok(summary(out, &run.records))
        }
        "m4-dev-study" => {
            let run = gate::run(&options(true, gate::Stage::Dense), None)?;
            let text = gate::dense_proposal_text(repo, &run.records, &run.facts)?;
            let path = write("proposed-thresholds.toml", &text)?;
            Ok(format!("{}; proposed thresholds: {}", summary(out, &run.records), path.display()))
        }
        "m4-gate" => {
            let thresholds = gate::load_thresholds(repo)?;
            let run = gate::run(&options(false, gate::Stage::Dense), Some(&thresholds))?;
            Ok(summary(out, &run.records))
        }
        "blendedmvs-dev-study" => {
            let records =
                parallaxcraft_eval::accuracy::run_dense_fixture(repo, out, "blendedmvs-dev", gpu.as_deref())?;
            let value = |case: &str, name: &str| {
                let check = format!("{case}@blendedmvs-dev");
                records
                    .iter()
                    .find(|r| r.check == check && r.state == State::Reported)
                    .and_then(|r| r.values.get(name).copied())
                    .filter(|v| v.is_finite())
            };
            let (limits, note) = gate::dense_limits(&value, "blendedmvs-dev");
            let mut text = String::from(
                "# The limits of blendedmvs-eval proposed by its development scene (M4-09): paste into the\n# [thresholds] of tests/fixtures/blendedmvs-eval.toml and commit before its first run.\n[thresholds]\n",
            );
            for (case, name, t) in limits {
                let bound = match (t.min, t.max) {
                    (Some(v), _) => format!("min = {v}"),
                    (_, Some(v)) => format!("max = {v}"),
                    _ => continue,
                };
                text.push_str(&format!("\"{case}.{name}\" = {{ {bound}, source = {:?} }}\n", t.source));
            }
            if let Some(note) = note {
                text.push_str(&format!("# {note}\n"));
            }
            let path = write("proposed-thresholds.toml", &text)?;
            Ok(format!("{}; proposed thresholds: {}", summary(out, &records), path.display()))
        }
        "blendedmvs-eval" => {
            let records = parallaxcraft_eval::accuracy::run_dense_fixture(
                repo,
                out,
                "blendedmvs-eval",
                gpu.as_deref(),
            )?;
            Ok(summary(out, &records))
        }
        "c4-frame" => {
            let records = parallaxcraft_eval::accuracy::run_model_frame(repo, out, gpu.as_deref())?;
            Ok(summary(out, &records))
        }
        "tier2r-orientation" | "tier2r-depth" | "tier2r-cloud" | "tier2r-surface" => {
            let stage = match suite {
                "tier2r-orientation" => "c03",
                "tier2r-depth" => "c05",
                "tier2r-surface" => "c08",
                _ => "c06",
            };
            let options = tier2r::SuiteOptions {
                repo: repo.to_path_buf(),
                out: out.to_path_buf(),
                stage: stage.into(),
                gpu: gpu.clone(),
            };
            let records = tier2r::run_suite(&options)?;
            Ok(summary(out, &records))
        }
        "tier2r-reference" => {
            let mut text = String::new();
            for stage in ["c03", "c05", "c06", "c08"] {
                text.push_str(&tier2r::reference_text(repo, stage)?);
            }
            let path = write("reference.toml", &text)?;
            Ok(format!("the reference values to freeze: {}", path.display()))
        }
        other => Err(format!(
            "no suite {other} (m1-dev-study, m1-gate, m4-dev-study, m4-gate, blendedmvs-dev-study, blendedmvs-eval, c4-frame, tier2r-orientation, tier2r-depth, tier2r-cloud, tier2r-surface, tier2r-reference)"
        )),
    }
}

fn summary(out: &Path, records: &[Record]) -> String {
    let count = |f: fn(&State) -> bool| records.iter().filter(|r| f(&r.state)).count();
    format!(
        "{}: {} checks, {} passed, {} failed, {} not run, {} reported",
        out.join("report.md").display(),
        records.len(),
        count(|s| matches!(s, State::Passed)),
        count(|s| matches!(s, State::Failed { .. })),
        count(|s| matches!(s, State::NotRun { .. })),
        count(|s| matches!(s, State::Reported)),
    )
}
