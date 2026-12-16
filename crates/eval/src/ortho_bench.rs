//! The two-request benchmark of the plan-view orthomosaic (plans/fv/evaluation.md §8.4
//! "Plan-view orthomosaic"; §8.3 "Manifest fields", the one exception).
//!
//! The mosaic must be made along the evaluation grid mapped into the reconstruction, and the
//! mapping needs the finished orientation; a setup edit never depends on a result of its own
//! request, so the benchmark is two normal workflow requests on one project, both from the
//! pipeline file of the current graph ([`crate::nightly::GRAPH_FILE`]):
//!
//! 1. The graph's steps up to the model frame: the photos, ingest, match, orient, and the C4
//!    step, which gives the automatic work volume and frame of the orientation.
//! 2. The evaluator makes the one alignment ([`crate::cases`]) and maps the evaluation grid by
//!    its inverse: the box axes are the world axes taken into the component (the projection
//!    direction is world down), the pixel size is the evaluation pixel over the alignment's
//!    scale. The second request binds the first request's orientation (switched-off steps),
//!    sets the work volume by numbers as a setup edit (`work_volume`: the mapped rotation, its
//!    extents holding the whole automatic box of request 1), sets the model frame from it with
//!    the C4 step, and computes depth, mesh, decimation, and the orthomosaic with the mapped
//!    pixel size, with no new orientation.
//!
//! The run gets only these settings, never the grid's origin and extent, the truth geometry,
//! the ideal image, or the masks. There is no benchmark-only path: both requests are pipeline
//! files through the engine's command path, as `pipeline run` takes them. The numbers of the
//! box edit are in the world frame of the component, which is its model frame once request 1
//! has set one (`x_world = Qᵀ · x_internal`).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use parallaxcraft_client::{Command, CommandResult, EngineClient, Status, WorkflowSource};
use parallaxcraft_engine::{Execution, InProcessClient};

use crate::cases::{RunOutput, oriented, photo_alignment, published};
use crate::fixture::Fixture;
use crate::nightly::GRAPH_FILE;

/// The step kinds of request 1, in the graph's order.
const FIRST: &[&str] = &["add_images", "ingest", "match", "orient", "model_frame"];
/// The step kinds of request 2 that the graph computes after the orientation, up to the mosaic
/// (the exports and the dense cloud are not part of the compared chain).
const SECOND: &[&str] = &["model_frame", "depth", "mesh", "decimate", "orthomosaic"];
/// Setup edits of the graph that request 2 keeps (before its first computation step).
const SETUP: &[&str] = &["confidence_threshold"];
/// Steps switched off in request 2: their current products pass on (the orientation by header).
const BOUND: &[&str] = &["ingest", "match", "orient"];

/// The benchmark run and the run inputs the evaluator made, by name: the mapped frame (as a
/// quaternion of the box axes in the component's internal frame), both boxes (centre and full
/// extents in the internal frame), and the pixel size. The record stores them (E §8.4).
#[derive(Debug)]
pub struct Benchmark {
    pub run: RunOutput,
    pub inputs: BTreeMap<String, f64>,
}

fn steps(file: &toml::Table) -> Vec<toml::Table> {
    file.get("step")
        .and_then(toml::Value::as_array)
        .map(|s| s.iter().filter_map(toml::Value::as_table).cloned().collect())
        .unwrap_or_default()
}

fn kind(step: &toml::Table) -> &str {
    step.get("kind").and_then(toml::Value::as_str).unwrap_or_default()
}

fn execute(file: &toml::Table, work: &Path, request: &str) -> Result<CommandResult, String> {
    let text = toml::to_string(file).map_err(|e| e.to_string())?;
    let mut client = InProcessClient { node: "accuracy".into(), execution: Execution::Threads { slots: 4 } };
    let result = client.execute(Command::PipelineRun {
        workflow: WorkflowSource::Toml { text, base: work.to_path_buf() },
        request_id: request.into(),
    });
    match result.status {
        Status::Ok | Status::Partial => Ok(result),
        _ => {
            let failed = result.stages.iter().filter(|s| s.outcome != "ok").map(|s| {
                format!(
                    "{} {}{}",
                    s.stage,
                    s.outcome,
                    s.reason.as_deref().map(|r| format!(" ({r})")).unwrap_or_default()
                )
            });
            let reasons: Vec<String> = result.reasons.iter().cloned().chain(failed).collect();
            Err(format!("{request}: {:?}: {}", result.status, reasons.join("; ")))
        }
    }
}

fn with_steps(file: &toml::Table, steps: Vec<toml::Table>) -> toml::Table {
    let mut out = file.clone();
    out.insert("step".into(), toml::Value::Array(steps.into_iter().map(toml::Value::Table).collect()));
    out
}

fn floats(v: &[f64]) -> toml::Value {
    toml::Value::Array(v.iter().map(|x| toml::Value::Float(*x)).collect())
}

/// The box along the mapped axes (the columns of `axes`, in the internal frame) that holds the
/// whole box `auto` (centre, unit axes as columns, half extents): its centre and full extents.
pub fn holding_box(
    axes: &Matrix3<f64>,
    auto_centre: &Vector3<f64>,
    auto_axes: &Matrix3<f64>,
    auto_half: &Vector3<f64>,
) -> (Vector3<f64>, Vector3<f64>) {
    // The half extent of the auto box along a mapped axis a: Σ |a · q_k| h_k.
    let along = axes.transpose() * auto_axes;
    let half = Vector3::from_fn(|k, _| (0..3).map(|j| along[(k, j)].abs() * auto_half[j]).sum::<f64>());
    (*auto_centre, 2.0 * half)
}

/// Runs both requests of the benchmark for the fixture into `work` (the project and nothing
/// else; made if missing).
pub fn run(repo: &Path, fixture: &Fixture, work: &Path) -> Result<Benchmark, String> {
    let spec = fixture.manifest().orthomosaic.as_ref().ok_or("the manifest fixes no orthomosaic grid")?;
    let eval_pixel = spec.pixel;
    let edit = |s: &mut toml::Table, scale: f64| {
        if kind(s) == "orthomosaic" {
            let params = s.entry("params").or_insert_with(|| toml::Value::Table(toml::Table::new()));
            if let Some(p) = params.as_table_mut() {
                p.insert("pixel_size".into(), toml::Value::Float(eval_pixel / scale));
            }
        }
    };
    let m = run_mapped(repo, fixture, work, SECOND, "ortho-benchmark", &edit)?;
    let mut inputs = m.inputs;
    inputs.insert("pixel_size".into(), eval_pixel / m.alignment.scale);
    Ok(Benchmark { run: m.run, inputs })
}

/// The two requests of a benchmark whose chain needs the world axes as its model frame, and
/// what the evaluator made for them.
pub(crate) struct Mapped {
    /// The run of the compared chain (request 2, with request 1 for the bound stages).
    pub run: RunOutput,
    /// The pipeline file of request 2 (a later request on the same project changes a step of it).
    pub file: toml::Table,
    /// The one alignment of the result to the truth (`X_t = s·Q·X_r + b`).
    pub alignment: crate::align::Alignment,
    /// The box numbers the evaluator made.
    pub inputs: BTreeMap<String, f64>,
}

/// Request 1 up to the model frame, then request 2 with the mapped box and the steps of the
/// kinds `second` (each changed by `edit` with the alignment's scale), as the module states.
pub(crate) fn run_mapped(
    repo: &Path,
    fixture: &Fixture,
    work: &Path,
    second_kinds: &[&str],
    request: &str,
    edit: &dyn Fn(&mut toml::Table, f64),
) -> Result<Mapped, String> {
    let manifest = fixture.manifest();
    let alignment_spec = manifest.alignment.as_ref().ok_or("the manifest fixes no alignment")?;
    let text = std::fs::read_to_string(repo.join(GRAPH_FILE)).map_err(|e| format!("{GRAPH_FILE}: {e}"))?;
    let mut graph: toml::Table = toml::from_str(&text).map_err(|e| format!("{GRAPH_FILE}: {e}"))?;
    let photos = fixture.pipeline_input().photos;
    let photos = photos.to_str().ok_or("the photos path is not UTF-8")?;
    let mut all = steps(&graph);
    for s in all.iter_mut().filter(|s| kind(s) == "add_images") {
        s.insert("folder".into(), photos.into());
    }
    graph.insert("step".into(), toml::Value::Array(all.iter().cloned().map(toml::Value::Table).collect()));
    std::fs::create_dir_all(work).map_err(|e| format!("{}: {e}", work.display()))?;
    let start = Instant::now();

    // Request 1: up to the model frame.
    let first: Vec<_> = all.iter().filter(|s| FIRST.contains(&kind(s))).cloned().collect();
    let r1 = execute(&with_steps(&graph, first), work, &format!("{request}-1"))?;
    let project = graph
        .get("project")
        .and_then(|p| p.get("path"))
        .and_then(toml::Value::as_str)
        .map(|p| work.join(p))
        .unwrap_or_else(|| work.to_path_buf());
    let run1 = RunOutput { project: project.clone(), result: r1.clone(), seconds: 0.0 };
    let unmeasured = |m: crate::cases::Measured| format!("request 1: {m:?}");
    let orientation = published(&run1, "c03").map_err(unmeasured)?;
    let frame_value = published(&run1, "c04").map_err(unmeasured)?;
    let o = oriented(&run1).map_err(unmeasured)?;
    let truth = fixture.truth().map_err(|e| format!("the truth: {e}"))?;
    let alignment = photo_alignment(&truth, &o, alignment_spec)?;
    let state = {
        use parallaxcraft_project::{OpenMode, Project};
        let p = Project::open(&project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        parallaxcraft_pipeline::stages::c04_model_frame::read_state(p.store(), &frame_value)
            .map_err(|e| format!("the model frame of request 1: {e:?}"))?
    };

    // The mapped frame: the world axes in the internal frame are the columns of Rᵀ.
    let mapped: Matrix3<f64> = alignment.rotation.inverse().to_rotation_matrix().into_inner();
    let v = &state.volume;
    let auto_axes = Matrix3::from_columns(&v.axes.map(Vector3::from));
    let (centre, extents) =
        holding_box(&mapped, &Vector3::from(v.centre), &auto_axes, &Vector3::from(v.half_extents));
    // Into the world frame of the component: its model frame from request 1.
    let to_world: UnitQuaternion<f64> = state.frame.rotation();
    let world_centre = to_world * centre;
    let box_to_world = to_world * alignment.rotation.inverse();
    let q = box_to_world.quaternion();

    // Request 2: the box, the bound orientation, the frame from the box, and the chain.
    let mut second = vec![toml::Table::from_iter([
        ("id".to_string(), "mapped-box".into()),
        ("kind".to_string(), "work_volume".into()),
        ("component".to_string(), toml::Value::Integer(i64::from(state.component))),
        ("centre".to_string(), floats(&[world_centre.x, world_centre.y, world_centre.z])),
        ("extents".to_string(), floats(&[extents.x, extents.y, extents.z])),
        ("rotation".to_string(), floats(&[q.w, q.i, q.j, q.k])),
    ])];
    second.extend(all.iter().filter(|s| SETUP.contains(&kind(s))).cloned());
    for s in all.iter().filter(|s| BOUND.contains(&kind(s)) || second_kinds.contains(&kind(s))) {
        let mut s = s.clone();
        if BOUND.contains(&kind(&s)) {
            s.insert("enabled".into(), false.into());
            if kind(&s) == "orient" {
                s.insert("product".into(), orientation.to_string().into());
            }
        }
        edit(&mut s, alignment.scale);
        second.push(s);
    }
    let mut file2 = with_steps(&graph, second);
    if let Some(p) = file2.get_mut("project").and_then(toml::Value::as_table_mut) {
        p.insert("mode".into(), "open".into());
    }
    let r2 = execute(&file2, work, &format!("{request}-2"))?;
    let seconds = start.elapsed().as_secs_f64();
    // The frame of request 2 must come from the mapped box: a stale box gives the automatic
    // frame, which a near-nadir scene would not show as a direction error.
    let run2 = RunOutput { project: project.clone(), result: r2.clone(), seconds };
    let frame2 = published(&run2, "c04").map_err(|m| format!("request 2: {m:?}"))?;
    let state2 = {
        use parallaxcraft_project::{OpenMode, Project};
        let p = Project::open(&project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        parallaxcraft_pipeline::stages::c04_model_frame::read_state(p.store(), &frame2)
            .map_err(|e| format!("the model frame of request 2: {e:?}"))?
    };
    let turn = state2.frame.rotation().angle_to(&alignment.rotation).to_degrees();
    if state2.user_box_stale || state2.orientation != orientation || turn > 1e-6 {
        return Err(format!(
            "request 2 did not set the mapped frame: user box stale {}, same orientation {}, {turn:e}° from the mapped rotation",
            state2.user_box_stale,
            state2.orientation == orientation
        ));
    }

    // One run of the compared chain: request 2's steps, with request 1's for the stages that
    // request 2 only bound.
    let mut result = r2;
    for s in r1.stages {
        if !result.stages.iter().any(|t| t.stage == s.stage && t.published.is_some()) {
            result.stages.retain(|t| t.stage != s.stage);
            result.stages.push(s);
        }
    }
    let mut inputs = BTreeMap::new();
    let mut put = |k: &str, v: f64| {
        inputs.insert(k.to_string(), v);
    };
    let m = UnitQuaternion::from_matrix(&mapped).into_inner();
    for (k, v) in [("w", m.w), ("x", m.i), ("y", m.j), ("z", m.k)] {
        put(&format!("mapped_axes_{k}"), v);
    }
    for (i, axis) in ["x", "y", "z"].iter().enumerate() {
        put(&format!("auto_box_centre_{axis}"), v.centre[i]);
        put(&format!("auto_box_half_extent_{axis}"), v.half_extents[i]);
        put(&format!("mapped_box_centre_{axis}"), centre[i]);
        put(&format!("mapped_box_extent_{axis}"), extents[i]);
    }
    Ok(Mapped { run: RunOutput { project, result, seconds }, file: file2, alignment, inputs })
}

/// Runs a pipeline file on the project of `work` (a later request of a benchmark).
pub(crate) fn execute_file(file: &toml::Table, work: &Path, request: &str) -> Result<CommandResult, String> {
    execute(file, work, request)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The box along new axes holds every corner of the automatic box, and no larger along an
    /// axis than its corners reach: the frame change removes no part of the computation domain.
    #[test]
    fn the_mapped_box_holds_the_automatic_box() {
        let auto_axes = UnitQuaternion::from_euler_angles(0.2, -0.5, 0.9).to_rotation_matrix().into_inner();
        let mapped = UnitQuaternion::from_euler_angles(-0.4, 0.1, 2.0).to_rotation_matrix().into_inner();
        let (c, h) = (Vector3::new(1.0, -2.0, 0.5), Vector3::new(3.0, 1.5, 0.4));
        let (centre, extents) = holding_box(&mapped, &c, &auto_axes, &h);
        let mut reach = Vector3::zeros();
        for corner in 0..8 {
            let sign = Vector3::from_fn(|k, _| if corner >> k & 1 == 1 { 1.0 } else { -1.0 });
            let p = c + auto_axes * sign.component_mul(&h);
            let local = mapped.transpose() * (p - centre);
            reach = reach.zip_map(&local, |r: f64, l: f64| r.max(l.abs()));
        }
        assert!((2.0 * reach - extents).abs().max() < 1e-12, "{reach} {extents}");
    }
}
