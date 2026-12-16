//! The height-field benchmark (M5-03; plans/fv/dense.md §5.11 "Height-field surface"): a fixture
//! with an analytic scene of boxes on a ground plane (`synthetic-aerial`) through depth, the dense
//! cloud and the mesh step with `surface_type = height_field`, once per cell rule, scored by the
//! vertical error of the vertices against the known scene.
//!
//! A height field is along the model frame's up axis, so the chain runs as the orthomosaic
//! benchmark's ([`crate::ortho_bench`]): request 1 up to the model frame, request 2 with the work
//! volume along the world axes mapped into the component (model up = world up), depth and the
//! dense cloud. Then one request per cell rule runs the mesh step alone, its upstream steps
//! switched off (their current products pass on), so its time is the height field's. The run
//! gets no truth: the evaluator only maps the box, as there.
//!
//! The vertical error of a vertex is its truth-frame height (through the one alignment of the
//! orientation to the truth cameras) less the scene's height at its plan position: the top of
//! the box it stands on, or the ground. A vertex within two cells (in plan) of a box edge is left
//! out: there a cell holds wall points and its height is the rule's choice, not an error.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use nalgebra::Vector3;

use crate::cases::{RunOutput, published_surface};
use crate::fixture::Fixture;
use crate::ortho_bench::{execute_file, run_mapped};

/// The step kinds of request 2 after the box edit.
const SECOND: &[&str] = &["model_frame", "depth", "dense_cloud"];
/// The cell rules, the default first.
pub const RULES: [&str; 2] = ["robust", "highest"];
/// Vertices this many cells (in plan) from a box edge are not scored.
const EDGE_CELLS: f64 = 2.0;

/// The request of one cell rule: the steps of request 2 switched off (the setup edits left out),
/// then the mesh step as a height field reading the dense cloud and the model frame.
fn rule_request(second: &toml::Table, rule: &str, cell: Option<f64>) -> toml::Table {
    let mut file = second.clone();
    let old: Vec<toml::Table> = second
        .get("step")
        .and_then(toml::Value::as_array)
        .map(|s| s.iter().filter_map(toml::Value::as_table).cloned().collect())
        .unwrap_or_default();
    let mut steps: Vec<toml::Value> = old
        .into_iter()
        .filter(|s| {
            let kind = s.get("kind").and_then(toml::Value::as_str).unwrap_or_default();
            !["work_volume", "confidence_threshold"].contains(&kind)
        })
        .map(|mut s| {
            s.insert("enabled".into(), false.into());
            toml::Value::Table(s)
        })
        .collect();
    let mut params = toml::Table::new();
    params.insert("surface_type".into(), "height_field".into());
    params.insert("cell_rule".into(), rule.into());
    if let Some(c) = cell {
        params.insert("cell_size".into(), toml::Value::Float(c));
    }
    steps.push(toml::Value::Table(toml::Table::from_iter([
        ("id".to_string(), "mesh".into()),
        ("kind".to_string(), "mesh".into()),
        ("inputs".to_string(), toml::Value::Array(vec!["dense".into(), "frame".into()])),
        ("params".to_string(), toml::Value::Table(params)),
    ])));
    file.insert("step".into(), toml::Value::Array(steps));
    file
}

/// The scene's height at a plan position (the highest box over it, or the ground), and whether
/// the position is within `margin` of a box edge.
fn scene_height(boxes: &[[[f64; 3]; 2]], ground: f64, x: f64, y: f64, margin: f64) -> (f64, bool, bool) {
    let mut height = ground;
    let mut near_edge = false;
    let mut on_box = false;
    for [lo, hi] in boxes {
        let inside = |m: f64| x >= lo[0] - m && x <= hi[0] + m && y >= lo[1] - m && y <= hi[1] + m;
        if inside(margin) && !inside(-margin) {
            near_edge = true;
        }
        if inside(0.0) && hi[2] > height {
            height = hi[2];
            on_box = true;
        }
    }
    (height, near_edge, on_box)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Runs the benchmark for the fixture into `work`: one record of values per cell rule.
pub fn run(
    repo: &Path,
    fixture: &Fixture,
    work: &Path,
) -> Result<BTreeMap<String, BTreeMap<String, f64>>, String> {
    let truth = fixture.truth().map_err(|e| format!("the truth: {e}"))?;
    let scene = truth.scene.clone().ok_or("the truth states no analytic scene")?;
    let ground = scene.ground.unwrap_or(0.0);
    let m = run_mapped(repo, fixture, work, SECOND, "height-benchmark", &|_, _| {})?;
    // The cloud's spacing (the auto cell size), for a run at twice it.
    let spacing = {
        use parallaxcraft_project::{OpenMode, Project};
        let cloud = crate::cases::published(&m.run, "c06").map_err(|e| format!("the dense cloud: {e:?}"))?;
        let p = Project::open(&m.run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        parallaxcraft_pipeline::stages::c06_dense_cloud::read_dense_cloud(p.store(), &cloud)
            .map_err(|e| format!("the dense cloud: {e:?}"))?
            .header
            .spacing
    };
    let mut out = BTreeMap::new();
    let runs = [
        (RULES[0], None, RULES[0]),
        (RULES[1], None, RULES[1]),
        (RULES[0], Some(2.0 * spacing), "robust_2x"),
    ];
    for (rule, cell, name) in runs {
        let start = Instant::now();
        let file = rule_request(&m.file, rule, cell);
        let result = execute_file(&file, work, &format!("height-benchmark-{name}"))?;
        let run =
            RunOutput { project: m.run.project.clone(), result, seconds: start.elapsed().as_secs_f64() };
        for r in &run.result.stages {
            eprintln!(
                "{name}: {} {} tasks {} reused {:?} {:?}",
                r.stage, r.outcome, r.tasks, r.reused, r.reason
            );
        }
        let p = published_surface(&run).map_err(|e| format!("{name}: {e:?}"))?;
        let mesh = &p.surface;
        let hf = mesh.header.height_field.as_ref().ok_or("the surface is not a height field")?;
        let a = &m.alignment;
        let cell = mesh.header.resolution * a.scale;
        let (mut all, mut roof, mut flat) = (Vec::new(), Vec::new(), Vec::new());
        let mut signed = 0.0;
        for v in &mesh.positions {
            // A surface is in the internal frame of its component, the alignment's result frame.
            let t = a.point(&Vector3::from(*v));
            let (h, near_edge, on_box) = scene_height(&scene.boxes, ground, t.x, t.y, EDGE_CELLS * cell);
            if near_edge {
                continue;
            }
            let e = t.z - h;
            signed += e;
            all.push(e.abs());
            if on_box { roof.push(e.abs()) } else { flat.push(e.abs()) }
        }
        for v in [&mut all, &mut roof, &mut flat] {
            v.sort_by(f64::total_cmp);
        }
        let within = all.iter().filter(|e| **e <= cell).count() as f64 / all.len().max(1) as f64;
        let mut values = BTreeMap::new();
        for (k, v) in [
            ("seconds", run.seconds),
            ("faces", mesh.faces.len() as f64),
            ("vertices", mesh.positions.len() as f64),
            ("cell_size_truth", cell),
            ("cells", hf.cells as f64),
            ("empty_share", hf.empty_cells as f64 / (hf.cells + hf.empty_cells).max(1) as f64),
            ("empty_regions", hf.empty_regions as f64),
            ("scored_vertices", all.len() as f64),
            ("vertical_bias", signed / all.len().max(1) as f64),
            ("vertical_median_abs", quantile(&all, 0.5)),
            ("vertical_p90_abs", quantile(&all, 0.9)),
            ("within_one_cell_share", within),
            ("roof_median_abs", quantile(&roof, 0.5)),
            ("roof_p90_abs", quantile(&roof, 0.9)),
            ("ground_median_abs", quantile(&flat, 0.5)),
            ("ground_p90_abs", quantile(&flat, 0.9)),
        ] {
            values.insert(k.to_string(), v);
        }
        values.insert("chain_seconds".into(), m.run.seconds);
        out.insert(name.to_string(), values);
    }
    Ok(out)
}
