//! The one place where a stage adds its measure case and its `phone-28` product check
//! (plans/fv/evaluation.md §10 row M0-08 and the MVP rows).
//!
//! Each MVP measure has a slot here from v0 on. A slot with no function reads "not run: no
//! measure", and the report lists it; nobody puts a simpler measure with another meaning in its
//! place (E §10). A stage bead fills its slot: it writes the function (in this crate, by the
//! definitions of E §8.4, with the one alignment of [`crate::align`]) and sets `measure` or
//! `check` to it. Thresholds come from the fixture manifest, never from the function (plan §8.7
//! rule 2); with none, the values are reported (D23).

use std::collections::BTreeMap;
use std::path::PathBuf;

use parallaxcraft_client::CommandResult;

use crate::fixture::Fixture;
use crate::record::Rule;
use crate::{analytic, orientation, products};

/// A pipeline run of a fixture's inputs: the project it made and the job's result object.
#[derive(Clone, Debug)]
pub struct RunOutput {
    pub project: PathBuf,
    pub result: CommandResult,
    /// Wall time of the whole run, in seconds.
    pub seconds: f64,
}

impl RunOutput {
    /// The outcome of the job step of stage `stage` (`c03`), if it has one.
    pub fn stage_outcome(&self, stage: &str) -> Option<&str> {
        self.result.stages.iter().find(|s| s.stage == stage).map(|s| s.outcome.as_str())
    }

    /// Why the job did not end ok or partial: its reasons, then each step that did not end ok,
    /// with its reason; `None` for a finished job.
    pub fn failure(&self) -> Option<String> {
        use parallaxcraft_client::Status;
        if matches!(self.result.status, Status::Ok | Status::Partial) {
            return None;
        }
        let steps = self.result.stages.iter().filter(|s| s.outcome != "ok").map(|s| {
            format!(
                "{} {}{}",
                s.stage,
                s.outcome,
                s.reason.as_deref().map(|r| format!(" ({r})")).unwrap_or_default()
            )
        });
        let reasons: Vec<String> = self.result.reasons.iter().cloned().chain(steps).collect();
        Some(format!("{:?}: {}", self.result.status, reasons.join("; ")))
    }
}

/// What a measure gets: the fixture (truth through [`Fixture::truth`]) and the run, if one was
/// made.
#[derive(Clone, Copy, Debug)]
pub struct CaseInput<'a> {
    pub fixture: &'a Fixture,
    pub run: Option<&'a RunOutput>,
}

/// What a measure or check gives.
#[derive(Clone, Debug, PartialEq)]
pub enum Measured {
    /// Values by name; the manifest's thresholds judge them.
    Values(BTreeMap<String, f64>),
    /// A finished result that must succeed but cannot be measured (a missing anchor, a
    /// degenerate alignment, a missing product): fails, with no value.
    Failed(String),
    /// An input is not available.
    NotRun(String),
}

/// A measure function.
pub type MeasureFn = fn(&CaseInput<'_>) -> Measured;

/// A product check on a run with no truth (`phone-28`). It gets the run and the fixture's
/// reference comparison artifacts (absolute paths; diagnostics only, D18).
pub type CheckFn = fn(&RunOutput, &[PathBuf]) -> Measured;

/// A measure case: one measure of one product, on the fixtures it applies to.
#[derive(Clone, Copy, Debug)]
pub struct MeasureCase {
    /// The case id, the prefix of its threshold ids (`orientation`).
    pub id: &'static str,
    /// The stage package that adds the measure (`c03`).
    pub stage: &'static str,
    /// What it measures, by E §8.4.
    pub definition: &'static str,
    pub fixtures: &'static [&'static str],
    pub measure: Option<MeasureFn>,
    /// The run the measure reads.
    pub run: RunKind,
    /// The rules of the measure's definition, on every fixture and profile ([`Rule`]).
    pub rules: &'static [Rule],
}

/// The run a measure case reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RunKind {
    /// One request of the current graph ([`crate::nightly::run_graph`]).
    Graph,
    /// The two requests of the plan-view orthomosaic benchmark ([`crate::ortho_bench`]).
    OrthoBenchmark,
}

/// A product check of the nightly `phone-28` run.
#[derive(Clone, Copy, Debug)]
pub struct ProductCheck {
    pub id: &'static str,
    pub stage: &'static str,
    pub definition: &'static str,
    pub check: Option<CheckFn>,
}

/// The four frozen synthetic sets with camera and geometry truth.
const SYNTHETIC: &[&str] =
    &["synthetic-aerial", "synthetic-object", "synthetic-reference", "synthetic-ring24"];

/// The fixtures of the depth and dense cloud cases: the rendered scenes with analytic truth and
/// the public BlendedMVS scenes (rendered reference depth; reported until R1, plans/fv/evaluation.md §8.4).
const DENSE_FIXTURES: &[&str] =
    &["synthetic-object", "synthetic-ring24", "blendedmvs-dev", "blendedmvs-eval"];

/// The fixtures of the C4 known-rotation case at tier 1 (plan §8.10 row C4): rendered scenes
/// whose truth frame has Z up.
pub const MODEL_FRAME_FIXTURES: &[&str] = &["synthetic-ring24", "synthetic-object"];

/// The measure cases of the MVP gates (plan §10; E §8.4 "Measures").
pub const MEASURE_CASES: &[MeasureCase] = &[
    MeasureCase {
        id: "orientation",
        stage: "c03",
        definition: "share of eligible images oriented in the expected component (one-to-one component assignment); camera centre and rotation error after the one alignment (median, 95th percentile, mean, RMS, largest); focal length error with its bias apart; held-out residuals with missing predictions counted",
        fixtures: SYNTHETIC,
        measure: Some(orientation_measure),
        run: RunKind::Graph,
        rules: ORIENTATION_RULES,
    },
    MeasureCase {
        id: "camera_model",
        stage: "c03",
        definition: "total projection error of fixed rays (RMS, 95th percentile) over the usable and the required regions, distortion field of one model family, f and principal point errors, coverage",
        fixtures: SYNTHETIC,
        measure: Some(camera_model_measure),
        run: RunKind::Graph,
        rules: CAMERA_MODEL_RULES,
    },
    MeasureCase {
        id: "model_frame",
        stage: "c04",
        definition: "the model frame of the run's component against the box that the work-volume rule gives on the run's points moved into the truth frame by the one alignment (the known rotation), with the truth cameras; the angle of the box's up from the truth's up; the frame the box's rotation",
        fixtures: MODEL_FRAME_FIXTURES,
        measure: Some(model_frame_measure),
        run: RunKind::Graph,
        rules: MODEL_FRAME_RULES,
    },
    MeasureCase {
        id: "depth",
        stage: "c05",
        definition: "depth error on returned samples, completeness and correct-depth share on the reconstructable truth domain",
        fixtures: DENSE_FIXTURES,
        measure: Some(depth_measure),
        run: RunKind::Graph,
        rules: &[],
    },
    MeasureCase {
        id: "dense_cloud",
        stage: "c06",
        definition: "accuracy, completeness, and F-score at the manifest's distance, in the regions the cameras see",
        fixtures: DENSE_FIXTURES,
        measure: Some(dense_cloud_measure),
        run: RunKind::Graph,
        rules: &[],
    },
    MeasureCase {
        id: "surface",
        stage: "c08",
        definition: "accuracy, completeness, and F-score of the surface at the manifest's distance, against the analytic scene",
        fixtures: &["synthetic-object", "synthetic-ring24"],
        measure: Some(surface_measure),
        run: RunKind::Graph,
        rules: &[],
    },
    MeasureCase {
        id: "orthomosaic",
        stage: "c10",
        definition: "tile shift against an ideal orthographic render, position of known patterns, valid coverage in the fixed grid",
        fixtures: &["synthetic-aerial", "synthetic-reference"],
        measure: Some(orthomosaic_measure),
        run: RunKind::OrthoBenchmark,
        rules: &[],
    },
];

/// The product checks of the nightly `phone-28` run (D16, D18): products and their validity,
/// never an accuracy claim. The C3 functional condition is frozen in the fixture manifest.
pub const PHONE28_CHECKS: &[ProductCheck] = &[
    ProductCheck {
        id: "image_list",
        stage: "c01",
        definition: "every photo listed once, on a listed sensor with its start f or no focal length; eligible images read",
        check: Some(products::image_list_check),
    },
    ProductCheck {
        id: "matches",
        stage: "c02",
        definition: "verified pairs and tracks",
        check: Some(matches_check),
    },
    ProductCheck {
        id: "poses",
        stage: "c03",
        definition: "the frozen C3 condition of the manifest; solution status",
        check: Some(poses_check),
    },
    ProductCheck {
        id: "model_frame",
        stage: "c04",
        definition: "the model frame of the run's orientation and component, its valid box, the frame the box's rotation",
        check: Some(products::model_frame_check),
    },
    ProductCheck {
        id: "depth_maps",
        stage: "c05",
        definition: "one item per oriented image of the frame's component; each map in the frame, its valid samples as stated; size, valid share",
        check: Some(products::depth_maps_check),
    },
    ProductCheck {
        id: "dense_cloud",
        stage: "c06",
        definition: "dense cloud in the frame of its depth maps, inside its work volume, with colour and confidence (support) counts",
        check: Some(products::dense_cloud_check),
    },
    ProductCheck {
        id: "confidence_filter",
        stage: "c07",
        definition: "the threshold edit (1 to 255, its bound at least the value) held by its revision; the surface's threshold",
        check: Some(products::threshold_check),
    },
    ProductCheck {
        id: "mesh",
        stage: "c08",
        definition: "surface form checks, colours, containment, frame and status",
        check: Some(mesh_check),
    },
    ProductCheck {
        id: "decimation",
        stage: "c09",
        definition: "the result of the run's surface: faces as stated, within the budget, or the surface given back",
        check: Some(products::decimation_check),
    },
    ProductCheck {
        id: "orthomosaic",
        stage: "c10",
        definition: "grid size and filled share",
        check: Some(orthomosaic_check),
    },
    ProductCheck {
        id: "points_export",
        stage: "c11",
        definition: "point file and side file read back by our readers: counts, the model frame, the saved filter",
        check: Some(products::points_export_check),
    },
    ProductCheck {
        id: "cameras_export",
        stage: "c12",
        definition: "cameras.json and the COLMAP text model read back by our readers: a pose per oriented image",
        check: Some(products::cameras_export_check),
    },
    ProductCheck {
        id: "raster_export",
        stage: "c13",
        definition: "image, mask, and side file read back by our readers: the orthomosaic's grid and counts",
        check: Some(products::raster_export_check),
    },
    ProductCheck {
        id: "surface_export",
        stage: "c13s",
        definition: "surface file and side file read back by our readers: the decimated surface's counts",
        check: Some(products::surface_export_check),
    },
];

/// C2 (plans/fv/sparse.md §5.2 to §5.4): the `matches` product that the run published, read by
/// its reader, which refuses a product whose pair list, tracks, and selection disagree or whose
/// selection breaks the tie-point limit. Its numbers are reported; `linked_images` counts the
/// images with at least one verified pair, and `link_5370_5372` is 1 when the weakest link of
/// `phone-28` (the pair of those two photos, D33) is verified.
fn matches_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use std::collections::BTreeSet;
    use std::str::FromStr;

    use parallaxcraft_artifact::matches::PairState;
    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_pipeline::stages::c02_match::read_matches;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_types::ContentHash;

    let Some(stage) = run.result.stages.iter().find(|s| s.stage == "c02") else {
        return Measured::NotRun("the run has no match step".into());
    };
    let published = match (stage.outcome.as_str(), stage.published.as_deref()) {
        ("ok" | "partial", Some(p)) => p,
        _ => return Measured::Failed(format!("the match step ended {}", stage.outcome)),
    };
    let inventory = match self::published(run, "c01") {
        Ok(h) => h,
        Err(m) => return m,
    };
    let read = || -> Result<_, String> {
        let product = ContentHash::from_str(published).map_err(|e| e.to_string())?;
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let inventory = read_inventory(project.store(), &inventory).map_err(|e| e.to_string())?;
        let matches = read_matches(project.store(), &product).map_err(|e| e.to_string())?;
        Ok((inventory, matches))
    };
    let (inventory, m) = match read() {
        Ok(read) => read,
        Err(e) => return Measured::Failed(format!("the matches product: {e}")),
    };
    let pairs = &m.tracks.header.pairs;
    let verified: Vec<_> = pairs.iter().filter(|p| p.state == PairState::Verified).collect();
    let linked: BTreeSet<_> = verified.iter().flat_map(|p| [p.a, p.b]).collect();
    let values = [
        ("images", m.tracks.header.images.len()),
        ("pairs", m.pairs.pairs.len()),
        ("verified_pairs", verified.len()),
        ("unresolved_pairs", pairs.iter().filter(|p| p.state == PairState::Unresolved).count()),
        ("linked_images", linked.len()),
        ("tracks", m.tracks.spans.len()),
        ("observations", m.tracks.observations.len()),
        ("selected_tracks", m.selection.selected.iter().filter(|s| **s).count()),
        ("weak_cuts", m.tracks.header.weak_cuts.len()),
    ];
    let mut values: BTreeMap<String, f64> =
        values.into_iter().map(|(k, v)| (k.to_string(), v as f64)).collect();
    let id = |stem: &str| {
        let named = |label: &str| std::path::Path::new(label).file_stem().is_some_and(|s| s == stem);
        inventory.images.iter().find(|i| named(&i.label)).map(|i| i.id)
    };
    if let (Some(a), Some(b)) = (id("IMG_5370"), id("IMG_5372")) {
        let link = verified.iter().any(|p| (p.a, p.b) == (a, b) || (p.a, p.b) == (b, a));
        values.insert("link_5370_5372".into(), f64::from(u8::from(link)));
    }
    Measured::Values(values)
}

/// C10 (plans/fv/dense.md §5.14a): the `orthomosaic` product that the run published, opened by
/// its reader, which refuses a manifest whose grid, levels, tile domain, or counts disagree. Its
/// grid size and the shares of observed, filled, and empty pixels are reported.
fn orthomosaic_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use std::str::FromStr;

    use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_types::ContentHash;

    let Some(stage) = run.result.stages.iter().find(|s| s.stage == "c10") else {
        return Measured::NotRun("the run has no orthomosaic step".into());
    };
    let published = match (stage.outcome.as_str(), stage.published.as_deref()) {
        ("ok" | "partial", Some(p)) => p,
        _ => return Measured::Failed(format!("the orthomosaic step ended {}", stage.outcome)),
    };
    let read = || -> Result<_, String> {
        let product = ContentHash::from_str(published).map_err(|e| e.to_string())?;
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let reader = open(project.store(), &product).map_err(|e| e.to_string())?;
        Ok(reader.manifest)
    };
    let m = match read() {
        Ok(m) => m,
        Err(e) => return Measured::Failed(format!("the orthomosaic product: {e}")),
    };
    let total = m.grid.pixels() as f64;
    let empty: u64 = m.counts.empty.values().sum();
    let values = [
        ("width", f64::from(m.grid.width)),
        ("height", f64::from(m.grid.height)),
        ("pixel_size", m.grid.pixel),
        ("levels", m.levels.len() as f64),
        ("observed_share", m.counts.observed as f64 / total),
        ("filled_share", m.counts.filled as f64 / total),
        ("empty_share", empty as f64 / total),
        ("layered_pixels", m.counts.layered as f64),
        ("filled_gaps", m.fill.filled_gaps as f64),
        ("refused_gaps", m.fill.refused.values().sum::<u64>() as f64),
    ];
    Measured::Values(values.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// Level 0 of a published orthomosaic, whole: its colours, pixel states, and the declared pixel
/// transform in the internal frame of its component.
struct ReadMosaic {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
    state: Vec<u8>,
    /// The declared pixel transform in the internal frame: corner, column step, row step.
    geometry: [[f64; 3]; 3],
    /// The pixel size in model units.
    pixel: f64,
}

fn read_mosaic(run: &RunOutput) -> Result<ReadMosaic, Measured> {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
    use parallaxcraft_project::{OpenMode, Project};

    let header = published(run, "c10")?;
    let fail = |e: String| Measured::Failed(format!("the orthomosaic product: {e}"));
    let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| fail(e.to_string()))?;
    let reader = open(project.store(), &header).map_err(|e| fail(e.to_string()))?;
    let (width, height) = (reader.manifest.grid.width, reader.manifest.grid.height);
    let (mut rgb, mut state) = (Vec::new(), Vec::new());
    let block = 256;
    for y0 in (0..height).step_by(block as usize) {
        let rows = reader.read_rows(y0, block.min(height - y0)).map_err(|e| fail(e.to_string()))?;
        rgb.extend_from_slice(&rows.rgb);
        state.extend_from_slice(&rows.state);
    }
    Ok(ReadMosaic {
        width,
        height,
        rgb,
        state,
        geometry: {
            let g = &reader.manifest.internal_geometry;
            [g.origin, g.column_step, g.row_step]
        },
        pixel: reader.manifest.grid.pixel,
    })
}

/// C10 on a rendered scene (plans/fv/evaluation.md §8.4 "Plan-view orthomosaic", [`crate::ortho`]):
/// the one alignment pairs the cameras of the orientation the mosaic was made from with the truth
/// cameras by photo; the published mosaic is sampled at the mapped centres of the manifest's
/// evaluation grid and compared, tile by tile, with the ideal image of the known scene. The
/// mosaic fails when its projection direction is further from the mapped one than the manifest's
/// angular tolerance (a raster fit cannot correct a direction). Values: those of
/// [`crate::ortho::ShiftReport::values`], `direction_error_deg`, `valid_pixels` (the valid truth
/// pixels of the grid), and `pixel_ratio` (our pixel size in evaluation pixels).
fn orthomosaic_measure(input: &CaseInput<'_>) -> Measured {
    use nalgebra::Vector3;

    use crate::ortho::{Mosaic, ShiftRules, direction_error_deg, ideal, sample_mosaic, tile_shifts};

    let manifest = input.fixture.manifest();
    let (Some(spec), Some(alignment_spec)) = (&manifest.orthomosaic, &manifest.alignment) else {
        return Measured::NotRun("the manifest fixes no orthomosaic grid or no alignment".into());
    };
    let Some(run) = input.run else { return Measured::NotRun("no run of the fixture".into()) };
    let truth = match input.fixture.truth() {
        Ok(t) => t,
        Err(e) => return Measured::NotRun(format!("the truth: {e}")),
    };
    let o = match oriented(run) {
        Ok(o) => o,
        Err(m) => return m,
    };
    let mosaic = match read_mosaic(run) {
        Ok(m) => m,
        Err(m) => return m,
    };
    let alignment = match photo_alignment(&truth, &o, alignment_spec) {
        Ok(a) => a,
        Err(e) => return Measured::Failed(e),
    };
    let g = &mosaic.geometry;
    let view = Mosaic {
        width: mosaic.width,
        height: mosaic.height,
        rgb: &mosaic.rgb,
        state: &mosaic.state,
        origin: Vector3::from(g[0]),
        column_step: Vector3::from(g[1]),
        row_step: Vector3::from(g[2]),
    };
    let direction = direction_error_deg(&view, &alignment);
    if direction.is_nan() || direction > spec.angular_tolerance_deg {
        return Measured::Failed(format!(
            "the mosaic's projection direction is {direction:.3}° from the mapped one (tolerance {}°)",
            spec.angular_tolerance_deg
        ));
    }
    let scene = match input.fixture.scene() {
        Ok(s) => s,
        Err(e) => return Measured::NotRun(format!("the scene: {e}")),
    };
    let eligible: Vec<_> = truth.cameras.iter().filter(|c| c.photo.is_some()).cloned().collect();
    let truth_image = ideal(&scene, &eligible, spec);
    let output = sample_mosaic(&view, &alignment, spec);
    let report = tile_shifts(&output.plane(), &truth_image.plane(), &ShiftRules::of(spec));
    let mut values = report.values(spec.tolerance);
    values.insert("direction_error_deg".into(), direction);
    values.insert("valid_pixels".into(), truth_image.mask.iter().filter(|v| **v).count() as f64);
    values.insert("pixel_ratio".into(), mosaic.pixel * alignment.scale / spec.pixel);
    Measured::Values(values)
}

/// The one alignment of a run's largest component to the truth: the truth cameras of eligible
/// photos paired with the oriented cameras by photo file stem.
pub(crate) fn photo_alignment(
    truth: &crate::truth::Truth,
    o: &Oriented,
    spec: &crate::manifest::AlignmentSpec,
) -> Result<crate::align::Alignment, String> {
    use crate::align::{CameraPair, align};

    let stem =
        |photo: &str| std::path::Path::new(photo).file_stem().and_then(|s| s.to_str()).map(String::from);
    let result = o.largest_poses();
    let pairs: Vec<CameraPair> = truth
        .cameras
        .iter()
        .filter_map(|c| {
            let label = stem(c.photo.as_deref()?)?;
            Some(CameraPair { result: result.get(&label).copied(), label, truth: c.pose, weight: 1.0 })
        })
        .collect();
    align(&pairs, spec).map_err(|e| format!("the alignment: {e}"))
}

/// The `surface` product that the run's mesh step (C8) published, read by its reader, which
/// refuses a surface with a vertex outside the work volume, colours or marks that do not match
/// the vertices, or no reference to its candidates. A stub product (the step read a stub depth
/// product: a stage before it has not landed) is not run, not failed.
pub(crate) fn published_surface(
    run: &RunOutput,
) -> Result<parallaxcraft_pipeline::stages::c08_mesh::SurfaceProduct, Measured> {
    use std::str::FromStr;

    use parallaxcraft_artifact::product::ProductContent;
    use parallaxcraft_pipeline::stages::c08_mesh::read_surface;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_store::ArtifactStore;
    use parallaxcraft_types::ContentHash;

    let Some(stage) = run.result.stages.iter().find(|s| s.stage == "c08") else {
        return Err(Measured::NotRun("the run has no mesh step".into()));
    };
    let published = match (stage.outcome.as_str(), stage.published.as_deref()) {
        ("ok" | "partial", Some(p)) => p,
        _ => return Err(Measured::Failed(format!("the mesh step ended {}", stage.outcome))),
    };
    let read = || -> Result<Result<_, String>, String> {
        let product = ContentHash::from_str(published).map_err(|e| e.to_string())?;
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let budget = parallaxcraft_artifact::container::ReadBudget { bytes: 1 << 20 };
        let bytes = project.store().get(&product, &budget).map_err(|e| e.to_string())?;
        let content = ProductContent::decode(&product, &bytes).map_err(|e| e.to_string())?;
        if content.product.starts_with("stub.") {
            return Ok(Err(format!("the mesh step ran its stub ({})", content.product)));
        }
        Ok(Ok(read_surface(project.store(), &product).map_err(|e| format!("{e:?}"))?))
    };
    match read() {
        Ok(Ok(p)) => Ok(p),
        Ok(Err(stub)) => Err(Measured::NotRun(stub)),
        Err(e) => Err(Measured::Failed(format!("the surface product: {e}"))),
    }
}

/// C8 (plans/fv/dense.md §5.11 to §5.13): the published surface, read by its reader; the
/// product, the surface, and its colour cameras name one frame. Its size, topology summary,
/// and colour coverage are reported, with the status (1 complete, 0 partial), and its area inside
/// the reference run's region where the comparison folders hold its exports.
fn mesh_check(run: &RunOutput, comparison: &[PathBuf]) -> Measured {
    let p = match published_surface(run) {
        Ok(p) => p,
        Err(m) => return m,
    };
    let (m, frame) = (&p.surface, p.surface.header.frame);
    if p.content.frame != Some(frame) || p.cameras.frame != frame {
        return Measured::Failed("the product, the surface, and its cameras name different frames".into());
    }
    let Some(colour) = &m.header.colour else {
        return Measured::Failed("the surface has no colours".into());
    };
    let t = &m.header.topology;
    let complete = p.content.solution_status == parallaxcraft_types::SolutionStatus::Complete;
    let values = [
        ("vertices", m.positions.len() as f64),
        ("faces", m.faces.len() as f64),
        ("resolution", m.header.resolution),
        ("threshold", f64::from(m.header.threshold)),
        ("supported_area", m.header.supported_area),
        ("boundary_edges", t.boundary_edges as f64),
        ("fan_vertices", t.fan_vertices as f64),
        ("parts", t.parts as f64),
        ("largest_part_share", t.largest_part_faces as f64 / m.faces.len().max(1) as f64),
        ("rejected_patches", t.rejected_patches as f64),
        ("rejected_area", t.rejected_area),
        ("observed_share", colour.observed as f64 / m.positions.len().max(1) as f64),
        ("not_observed_area", colour.not_observed_area),
        ("colour_images", colour.images as f64),
        ("undecodable_images", colour.undecodable as f64),
        ("complete", if complete { 1.0 } else { 0.0 }),
    ];
    let mut values: BTreeMap<String, f64> = values.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    if let Some(area) = area_in_reference_region(run, comparison, &m.positions, &m.faces) {
        values.insert("area_in_reference_region".into(), area);
    }
    Measured::Values(values)
}

/// C8 on a rendered scene (plans/fv/evaluation.md §8.4 "Dense and surface", [`crate::surface`]):
/// the published surface in the evaluation frame after the one alignment, which pairs the colour
/// cameras of the surface (the orientation it was made from) with the truth cameras by photo,
/// against the analytic scene of the truth, with the manifest's rules.
fn surface_measure(input: &CaseInput<'_>) -> Measured {
    use std::path::Path;

    use nalgebra::Vector3;

    use crate::align::{CameraPair, align};

    let manifest = input.fixture.manifest();
    let (Some(_), Some(spec)) = (&manifest.geometry, &manifest.alignment) else {
        return Measured::NotRun("the manifest fixes no geometry rules or no alignment".into());
    };
    let Some(run) = input.run else { return Measured::NotRun("no run of the fixture".into()) };
    let p = match published_surface(run) {
        Ok(p) => p,
        Err(m) => return m,
    };
    let truth = match input.fixture.truth() {
        Ok(t) => t,
        Err(e) => return Measured::Failed(format!("the truth: {e}")),
    };
    if truth.scene.is_none() && truth.rendered.is_empty() {
        return Measured::NotRun("the truth states no analytic scene and no rendered depth".into());
    }
    // The colour cameras name images; their photos are in the run's image list.
    let paths = match image_paths(run) {
        Ok(p) => p,
        Err(m) => return m,
    };
    let same =
        |a: &str, b: &str| Path::new(a).file_name().is_some_and(|n| Some(n) == Path::new(b).file_name());
    let path_of = |c: &parallaxcraft_pipeline::stages::c08_mesh::ColourCamera| {
        paths.get(&c.image.image).map(String::as_str).unwrap_or_default()
    };
    let pairs: Vec<CameraPair> = truth
        .cameras
        .iter()
        .map(|t| CameraPair {
            label: t.label.clone(),
            truth: t.pose,
            result: t
                .photo
                .as_ref()
                .and_then(|photo| p.cameras.cameras.iter().find(|c| same(path_of(c), photo)).map(|c| c.pose)),
            weight: 1.0,
        })
        .collect();
    let alignment = match align(&pairs, spec) {
        Ok(a) => a,
        Err(e) => return Measured::Failed(format!("the alignment: {e}")),
    };
    let x: Vec<Vector3<f64>> =
        p.surface.positions.iter().map(|q| alignment.point(&Vector3::from(*q))).collect();
    let tris: Vec<[Vector3<f64>; 3]> = p.surface.faces.iter().map(|f| f.map(|i| x[i as usize])).collect();
    surface_of_triangles(input.fixture, &truth, &tris)
}

/// The surface measure of triangles in the evaluation frame (after the one alignment), with the
/// manifest's rules: the one path of our runs ([`surface_measure`]) and of the reference's stored
/// meshes (tier 2R). On rendered reference depth, points spread evenly over the triangles at the
/// manifest's density are measured as a cloud ([`cloud_of_points`]).
pub(crate) fn surface_of_triangles(
    fixture: &Fixture,
    truth: &crate::truth::Truth,
    tris: &[[nalgebra::Vector3<f64>; 3]],
) -> Measured {
    use crate::surface::{Rules, measure};

    let Some(g) = &fixture.manifest().geometry else {
        return Measured::NotRun("the manifest fixes no geometry rules".into());
    };
    let Some(scene) = &truth.scene else {
        use crate::same_input::measure::{area, even_points};
        let positions: Vec<[f64; 3]> = tris.iter().flatten().map(|p| (*p).into()).collect();
        let faces: Vec<[u32; 3]> = (0..tris.len() as u32).map(|k| [3 * k, 3 * k + 1, 3 * k + 2]).collect();
        let points = even_points(&positions, &faces, (area(&positions, &faces) * g.density).ceil() as usize);
        let points: Vec<_> = points.into_iter().map(nalgebra::Vector3::from).collect();
        return cloud_of_points(fixture, truth, &points);
    };
    let rules = Rules {
        volume: [g.volume_min, g.volume_max],
        distance: g.distance,
        density: g.density,
        seed: g.seed,
        min_views: g.min_views,
    };
    let eligible: Vec<_> = truth.cameras.iter().filter(|c| c.photo.is_some()).cloned().collect();
    Measured::Values(measure(tris, scene, &eligible, &rules))
}

/// What the depth and cloud measures share: the truth with its analytic scene, the geometry
/// rules, and the one alignment of the run (the cameras of its orientation by photo).
fn geometry_input<'a>(
    input: &CaseInput<'a>,
) -> Result<(crate::truth::Truth, crate::align::Alignment, &'a RunOutput), Measured> {
    let manifest = input.fixture.manifest();
    let Some(spec) = &manifest.alignment else {
        return Err(Measured::NotRun("the manifest fixes no alignment".into()));
    };
    let Some(run) = input.run else { return Err(Measured::NotRun("no run of the fixture".into())) };
    let truth = input.fixture.truth().map_err(|e| Measured::NotRun(format!("the truth: {e}")))?;
    if truth.scene.is_none() && truth.rendered.is_empty() {
        return Err(Measured::NotRun("the truth states no analytic scene and no rendered depth".into()));
    }
    let o = oriented(run)?;
    let alignment = photo_alignment(&truth, &o, spec).map_err(Measured::Failed)?;
    Ok((truth, alignment, run))
}

/// C5 on a rendered scene (plans/fv/evaluation.md §8.4 "Depth maps", [`crate::depth`]): every map
/// of the published depth product, lifted by its own view and mapped by the one alignment, against
/// the analytic depth of the truth cameras of the eligible photos (the evaluation views of the
/// manifest), with the manifest's rules ([`depth_of_maps`]).
fn depth_measure(input: &CaseInput<'_>) -> Measured {
    use parallaxcraft_artifact::depth::DepthMap;
    use parallaxcraft_pipeline::stages::c05_depth::read_product;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_store::{ArtifactStore, READ_BUDGET};

    use crate::depth::{ResultMap, View};

    let (truth, alignment, run) = match geometry_input(input) {
        Ok(x) => x,
        Err(m) => return m,
    };
    let read = || -> Result<Vec<(u64, DepthMap)>, String> {
        let header = published(run, "c05").map_err(|m| format!("{m:?}"))?;
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let p = read_product(project.store(), &header).map_err(|e| format!("the depth product: {e}"))?;
        let mut maps = Vec::new();
        for (image, hash) in &p.maps {
            let bytes = project.store().get(hash, &READ_BUDGET).map_err(|e| e.to_string())?;
            maps.push((image.0, DepthMap::decode(hash, &bytes).map_err(|e| e.to_string())?));
        }
        Ok(maps)
    };
    let maps = match read() {
        Ok(m) => m,
        Err(e) => return Measured::Failed(e),
    };
    let labels = match oriented(run) {
        Ok(o) => o.labels,
        Err(m) => return m,
    };
    let labelled: Vec<(String, ResultMap<'_>)> = maps
        .iter()
        .filter_map(|(id, m)| {
            let label = labels.get(&parallaxcraft_types::ImageId(*id))?;
            let (v, level) = (&m.header.view, m.levels.first()?);
            let view = View {
                width: v.width,
                height: v.height,
                fx: v.fx,
                fy: v.fy,
                skew: v.skew,
                cx: v.cx,
                cy: v.cy,
                pose: v.pose,
            };
            Some((
                label.clone(),
                ResultMap {
                    view,
                    width: level.width,
                    height: level.height,
                    depth: &level.depth,
                    valid: &level.valid,
                },
            ))
        })
        .collect();
    let mut measured = depth_of_maps(input.fixture, &truth, &alignment, &labelled);
    if let Measured::Values(v) = &mut measured {
        v.insert("result_maps".into(), maps.len() as f64);
    }
    measured
}

/// The depth measure of result maps by image label, in the result frame that `alignment` maps to
/// the truth: the one path of our runs ([`depth_measure`]) and of the reference's stored maps
/// (tier 2R, [`crate::tier2r`]). The evaluation views are the truth cameras of the eligible
/// photos at the manifest's level; a photo with no map has no valid pixel.
pub(crate) fn depth_of_maps(
    fixture: &Fixture,
    truth: &crate::truth::Truth,
    alignment: &crate::align::Alignment,
    maps: &[(String, crate::depth::ResultMap<'_>)],
) -> Measured {
    use crate::depth::{Image, Region, Rules, SurfaceTruth, measure};

    let manifest = fixture.manifest();
    let (Some(g), Some(spec)) = (&manifest.geometry, &manifest.depth) else {
        return Measured::NotRun("the manifest fixes no geometry or no depth rules".into());
    };
    let surface = match &truth.scene {
        Some(scene) => SurfaceTruth::Scene(scene),
        None if !truth.rendered.is_empty() && spec.level == 0 => SurfaceTruth::Rendered(&truth.rendered),
        None if !truth.rendered.is_empty() => {
            return Measured::NotRun("rendered reference depth is evaluated at level 0 only".into());
        }
        None => return Measured::NotRun("the truth states no analytic scene and no rendered depth".into()),
    };
    let stem =
        |photo: &str| std::path::Path::new(photo).file_stem().and_then(|s| s.to_str()).map(String::from);
    let images: Vec<Image<'_>> = truth
        .cameras
        .iter()
        .filter(|c| c.photo.is_some())
        .map(|c| {
            let label = c.photo.as_deref().and_then(stem);
            let maps = maps.iter().filter(|(l, _)| Some(l) == label.as_ref()).map(|(_, m)| *m).collect();
            Image { truth: c, maps }
        })
        .collect();
    let rules = Rules {
        volume: [g.volume_min, g.volume_max],
        jump: spec.jump,
        error_limit: spec.error_limit,
        margin: spec.margin,
    };
    let regions: Vec<Region> = spec
        .regions
        .iter()
        .map(|r| Region { name: r.name.clone(), min_deg: r.min_deg, max_deg: r.max_deg, bounds: r.bounds })
        .collect();
    Measured::Values(measure(&images, surface, alignment, spec.level, &rules, &regions))
}

/// C6 on a rendered scene (plans/fv/evaluation.md §8.4 "Dense and surface",
/// [`crate::surface::measure_cloud`]): every point of the published dense cloud, mapped by the one
/// alignment, against the analytic scene of the truth ([`cloud_of_points`]).
fn dense_cloud_measure(input: &CaseInput<'_>) -> Measured {
    use nalgebra::Vector3;
    use parallaxcraft_pipeline::stages::c06_dense_cloud::{read_block, read_dense_cloud};
    use parallaxcraft_project::{OpenMode, Project};

    let (truth, alignment, run) = match geometry_input(input) {
        Ok(x) => x,
        Err(m) => return m,
    };
    let read = || -> Result<Vec<Vector3<f64>>, String> {
        let header = published(run, "c06").map_err(|m| format!("{m:?}"))?;
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let c = read_dense_cloud(project.store(), &header).map_err(|e| format!("the dense cloud: {e}"))?;
        let mut points = Vec::new();
        for b in &c.refs.blocks {
            let block = read_block(project.store(), b).map_err(|e| format!("block {b}: {e}"))?;
            points.extend(block.position.iter().map(|p| alignment.point(&Vector3::from(*p))));
        }
        Ok(points)
    };
    match read() {
        Ok(points) => cloud_of_points(input.fixture, &truth, &points),
        Err(e) => Measured::Failed(e),
    }
}

/// The cloud measure of points in the evaluation frame (after the one alignment), with the
/// manifest's rules and grid: the one path of our runs ([`dense_cloud_measure`]) and of the
/// reference's stored clouds (tier 2R).
pub(crate) fn cloud_of_points(
    fixture: &Fixture,
    truth: &crate::truth::Truth,
    points: &[nalgebra::Vector3<f64>],
) -> Measured {
    use crate::surface::{CloudGrid, Rules, measure_cloud, measure_cloud_rendered};

    let manifest = fixture.manifest();
    let Some(g) = &manifest.geometry else {
        return Measured::NotRun("the manifest fixes no geometry rules".into());
    };
    let Some(cell) = g.cloud_cell else {
        return Measured::NotRun("the manifest fixes no cloud grid".into());
    };
    if truth.scene.is_none() && truth.rendered.is_empty() {
        return Measured::NotRun("the truth states no analytic scene and no rendered depth".into());
    }
    let rules = Rules {
        volume: [g.volume_min, g.volume_max],
        distance: g.distance,
        density: g.density,
        seed: g.seed,
        min_views: g.min_views,
    };
    let grid = CloudGrid { origin: g.cloud_origin.unwrap_or(g.volume_min), cell };
    let eligible: Vec<_> = truth.cameras.iter().filter(|c| c.photo.is_some()).cloned().collect();
    Measured::Values(match &truth.scene {
        Some(scene) => measure_cloud(points, scene, &eligible, &rules, &grid),
        None => measure_cloud_rendered(points, &truth.rendered, &eligible, &rules, &grid),
    })
}

/// The product header that the job step of `stage` published, or why there is none.
pub(crate) fn published(run: &RunOutput, stage: &str) -> Result<parallaxcraft_types::ContentHash, Measured> {
    use std::str::FromStr;

    let Some(s) = run.result.stages.iter().find(|s| s.stage == stage) else {
        return Err(Measured::NotRun(format!("the run has no {stage} step")));
    };
    match (s.outcome.as_str(), s.published.as_deref()) {
        ("ok" | "partial", Some(p)) => parallaxcraft_types::ContentHash::from_str(p)
            .map_err(|e| Measured::Failed(format!("the {stage} product: {e}"))),
        _ => Err(Measured::Failed(format!(
            "the {stage} step ended {}{}",
            s.outcome,
            s.reason.as_deref().map(|r| format!(": {r}")).unwrap_or_default()
        ))),
    }
}

/// The orientation product of a run, read by its readers and checked.
pub(crate) struct Oriented {
    complete: bool,
    pub(crate) components: Vec<parallaxcraft_artifact::orientation::Component>,
    pub(crate) review: parallaxcraft_artifact::orientation::Review,
    pub(crate) eligible: usize,
    /// The labels of the images, by image id, from the run's inventory.
    pub(crate) labels: BTreeMap<parallaxcraft_types::ImageId, String>,
}

impl Oriented {
    pub(crate) fn largest(&self) -> Option<&parallaxcraft_artifact::orientation::Component> {
        self.components.iter().max_by_key(|c| c.cameras.len())
    }

    /// The poses of the largest component, by image label.
    pub(crate) fn largest_poses(&self) -> BTreeMap<String, parallaxcraft_types::Pose> {
        let cameras = self.largest().map_or(&[][..], |c| c.cameras.as_slice());
        cameras.iter().filter_map(|k| Some((self.labels.get(&k.image)?.clone(), k.pose))).collect()
    }
}

/// The source path of each image of the run's image list (C1).
fn image_paths(
    run: &RunOutput,
) -> Result<std::collections::BTreeMap<parallaxcraft_types::ImageId, String>, Measured> {
    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_project::{OpenMode, Project};

    let inventory = published(run, "c01")?;
    let project = Project::open(&run.project, OpenMode::ReadOnly, "eval")
        .map_err(|e| Measured::Failed(e.to_string()))?;
    let inv = read_inventory(project.store(), &inventory)
        .map_err(|e| Measured::Failed(format!("the image list: {e}")))?;
    Ok(inv.images.into_iter().map(|i| (i.id, i.source.path)).collect())
}

/// Reads the run's C3 product (plans/fv/sparse.md §5) and checks it: every component in its
/// internal frame with its reference camera among its cameras; finite unit poses of eligible
/// images, each image in one component; a finite calibration with a positive f and valid radius
/// for the sensor of each camera; tie points at finite positions with at least two supporting
/// cameras of their component; and every eligible image oriented or named with its reason.
pub(crate) fn oriented(run: &RunOutput) -> Result<Oriented, Measured> {
    use std::collections::BTreeSet;

    use parallaxcraft_pipeline::stages::c01_ingest::read_inventory;
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_types::{FrameStatus, SolutionStatus};

    let inventory = published(run, "c01")?;
    let orientation = published(run, "c03")?;
    let fail = |e: String| Measured::Failed(e);
    let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| fail(e.to_string()))?;
    let store = project.store();
    let inv = read_inventory(store, &inventory).map_err(|e| fail(format!("the image list: {e}")))?;
    let (content, components, review) =
        read_orientation(store, &orientation).map_err(|e| fail(format!("the orientation product: {e}")))?;
    let eligible: BTreeSet<_> = inv.eligible().map(|i| i.id).collect();
    let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    let mut seen = BTreeSet::new();
    for c in &components {
        let images: BTreeSet<_> = c.cameras.iter().map(|k| k.image).collect();
        if c.frame != FrameStatus::ScaleNotKnown || !images.contains(&c.reference) {
            return Err(fail(format!(
                "component {:?}: frame {:?}, reference {}",
                c.id, c.frame, c.reference
            )));
        }
        for k in &c.cameras {
            let (q, t) = k.pose.to_parts();
            let unit = (q.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-9;
            if !(finite(&q) && finite(&t) && unit) {
                return Err(fail(format!("image {}: the pose is not a finite rotation", k.image)));
            }
            if !eligible.contains(&k.image) || !seen.insert(k.image) {
                return Err(fail(format!("image {}: not eligible, or in two components", k.image)));
            }
            if !c.calibrations.iter().any(|s| s.sensor == k.sensor) {
                return Err(fail(format!("image {}: its sensor has no calibration", k.image)));
            }
        }
        for s in &c.calibrations {
            if !(finite(&s.terms.to_array()) && s.terms.f > 0.0 && s.valid_radius > 0.0) {
                return Err(fail(format!("sensor {}: the calibration is not usable", s.sensor)));
            }
        }
        for p in &c.points {
            let supported = p.support.len() >= 2 && p.support.iter().all(|i| images.contains(i));
            if !(finite(&p.x) && p.max_error_px.is_finite() && supported) {
                return Err(fail(format!("track {}: not a valid tie point", p.track)));
            }
        }
    }
    if seen.len() + review.not_oriented.len() != eligible.len() {
        return Err(fail(format!(
            "{} oriented and {} not oriented of {} eligible images",
            seen.len(),
            review.not_oriented.len(),
            eligible.len()
        )));
    }
    Ok(Oriented {
        complete: content.solution_status == SolutionStatus::Complete,
        components,
        review,
        eligible: eligible.len(),
        labels: inv.images.iter().map(|i| (i.id, i.label.clone())).collect(),
    })
}

/// The camera errors of `result` against `reference` (both by label) after the one alignment of
/// [`crate::align`]: (centre RMS, centre max, rotation RMS, rotation max in degrees, the cameras
/// compared, the largest distance between their reference centres, the fitted scale: reference
/// lengths per result length).
fn camera_errors(
    reference: &BTreeMap<String, parallaxcraft_types::Pose>,
    result: &BTreeMap<String, parallaxcraft_types::Pose>,
    spec: &crate::manifest::AlignmentSpec,
) -> Result<[f64; 7], String> {
    let each = camera_errors_each(reference, result, spec)?;
    let used: Vec<&crate::align::CameraError> = each.errors.values().collect();
    let n = used.len().max(1) as f64;
    let rms = |f: &dyn Fn(&crate::align::CameraError) -> f64| {
        (used.iter().map(|e| f(e) * f(e)).sum::<f64>() / n).sqrt()
    };
    let max = |f: &dyn Fn(&crate::align::CameraError) -> f64| used.iter().map(|e| f(e)).fold(0.0, f64::max);
    let centre = |e: &crate::align::CameraError| e.centre;
    let rotation = |e: &crate::align::CameraError| e.rotation.to_degrees();
    Ok([rms(&centre), max(&centre), rms(&rotation), max(&rotation), n, each.size, each.alignment.scale])
}

/// The share of correct runs whose every photo lies inside [`rotation_bound`]: a run with no
/// pose wrong beyond its own uncertainty fails the rotation verdict 1 time in 100.
pub const ROTATION_RUN_CONFIDENCE: f64 = 0.99;

/// The largest Mahalanobis distance of a photo's rotation difference to the reference, in units
/// of the difference's uncertainty (pxc-hqc8, owner decision pxc-kgto, [`judge_rotations`]), for
/// a run of `photos` judged photos: the square root of the chi-square quantile of 3 degrees of
/// freedom at [`ROTATION_RUN_CONFIDENCE`]`^(1/photos)`. Per run, not per photo: with 28 photos a
/// per-photo 99 % bound (3.37) would fail one correct run in four. 28 photos: 4.29.
pub fn rotation_bound(photos: usize) -> f64 {
    chi3_quantile(ROTATION_RUN_CONFIDENCE.powf(1.0 / photos.max(1) as f64)).sqrt()
}

/// The quantile of the chi-square distribution of 3 degrees of freedom at `p` (0 < p < 1).
fn chi3_quantile(p: f64) -> f64 {
    let tail = 1.0 - p;
    // The chi-square tail of 3 degrees of freedom: erfc(√(x/2)) + √(2x/π)·e^(−x/2), falling in x.
    let upper = |x: f64| erfc((x / 2.0).sqrt()) + (2.0 * x / std::f64::consts::PI).sqrt() * (-x / 2.0).exp();
    let (mut lo, mut hi) = (0.0f64, 400.0f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if upper(mid) > tail { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// erfc(x) for x ≥ 0 (Numerical Recipes' Chebyshev fit, relative error under 1.2e-7).
fn erfc(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.5 * x);
    let p = -x * x - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    t * p.exp()
}

/// Our rotation uncertainty of one camera against its rotation difference `d` (radians, camera
/// axes, [`crate::align::CameraError::rotation_vector`]), from its stored 6 × 6 pose covariance
/// (rotation first, left increment about the camera axes): our rotation sigma in degrees (the
/// square root of the largest eigenvalue of the 3 × 3 rotation block) and the Mahalanobis
/// distance √(dᵀ·Σ⁻¹·d). None without a covariance; the distance is none when the block is not
/// positive definite (the fixed camera of a fixed-camera datum).
pub(crate) fn rotation_in_sigma(
    d: &nalgebra::Vector3<f64>,
    covariance: &[f64],
) -> Option<(f64, Option<f64>)> {
    if covariance.len() != 36 || covariance.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let block = nalgebra::Matrix3::from_fn(|i, j| 0.5 * (covariance[i * 6 + j] + covariance[j * 6 + i]));
    // 3 × 3 symmetric: converges in a few sweeps; the cap only guards a NaN.
    let eigen = nalgebra::SymmetricEigen::try_new(block, 1e-15, 200)?;
    let largest = eigen.eigenvalues.max();
    if largest.is_nan() || largest <= 0.0 {
        return None;
    }
    let distance = block.cholesky().map(|c| d.dot(&c.solve(d)).max(0.0).sqrt());
    Some((largest.sqrt().to_degrees(), distance))
}

/// One photo's rotation sigma (degrees), its distance under our covariance, the judged distance.
pub(crate) type PhotoRotation = (Option<f64>, Option<f64>, Option<f64>);

/// The rotation verdict of a run's largest component against the reference (pxc-hqc8): each
/// photo's rotation difference in units of our own rotation uncertainty.
#[derive(Debug, Default)]
pub(crate) struct RotationJudging {
    /// By label: our rotation sigma (degrees), the Mahalanobis distance under our covariance,
    /// and the judged distance (that over [`RotationJudging::scale`]), where available.
    pub per_photo: BTreeMap<String, PhotoRotation>,
    /// The bound of the distance ([`rotation_bound`] of the judged photos).
    pub bound: f64,
    /// The photos beyond the bound.
    pub outside: Vec<String>,
    /// The photos without a distance (no covariance, or the fixed camera).
    pub unjudged: Vec<String>,
    /// The photos whose sigma is more than [`HIGH_SIGMA`] times the median sigma: reported,
    /// still judged.
    pub high_sigma: Vec<String>,
    /// The median and largest distance in units of the difference's uncertainty (judged).
    pub median_distance: Option<f64>,
    pub max_distance: Option<f64>,
    /// The median distance in units of our own sigma alone.
    pub median_own: Option<f64>,
    /// The factor k of the difference's uncertainty over ours (at least 1).
    pub scale: f64,
    /// The covariances are scaled by σ0² of the last solve.
    pub scaled: bool,
}

/// A photo with a sigma this many times the run's median is named as weakly tied.
pub(crate) const HIGH_SIGMA: f64 = 4.0;

/// Judges the rotations of `o`'s largest component against `reference` (by label) by its pose
/// covariances. The frame fit of this judging weighs each camera by our own rotation
/// information (1/σ², σ the largest rotation sigma; the median weight without one): an
/// unweighted fit lets two weakly tied photos 0.5° off turn the frame by 0.03°, as much as the
/// sigma of the well-tied ones, and would judge them all by the fit's error. The plain-angle
/// RMS keeps the unweighted fit.
pub(crate) fn judge_rotations(
    o: &Oriented,
    reference: &BTreeMap<String, parallaxcraft_types::Pose>,
    spec: &crate::manifest::AlignmentSpec,
) -> Result<RotationJudging, String> {
    let mut j = RotationJudging::default();
    let review = o.largest().and_then(|c| o.review.components.iter().find(|r| r.id == c.id));
    j.scaled = review.and_then(|r| r.covariance.as_ref().ok()).is_some_and(|c| c.scaled);
    let covariance: BTreeMap<&String, &[f64]> = review
        .map(|r| {
            r.cameras
                .iter()
                .filter_map(|c| Some((o.labels.get(&c.image)?, c.pose_covariance.as_slice())))
                .collect()
        })
        .unwrap_or_default();
    let mut weights: BTreeMap<String, f64> = covariance
        .iter()
        .filter_map(|(l, c)| {
            let (sigma, _) = rotation_in_sigma(&nalgebra::Vector3::zeros(), c)?;
            Some(((*l).clone(), sigma.to_radians().powi(-2)))
        })
        .collect();
    let mut sorted: Vec<f64> = weights.values().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let typical = sorted.get(sorted.len() / 2).copied().unwrap_or(1.0);
    let result = o.largest_poses();
    for label in result.keys() {
        weights.entry(label.clone()).or_insert(typical);
    }
    let errors = camera_errors_weighted(reference, &result, &weights, spec)?.errors;
    for (label, e) in &errors {
        let found = covariance.get(label).and_then(|c| rotation_in_sigma(&e.rotation_vector, c));
        let (sigma, distance) = found.map_or((None, None), |(s, d)| (Some(s), d));
        if distance.is_none() {
            j.unjudged.push(label.clone());
        }
        j.per_photo.insert(label.clone(), (sigma, distance, None));
    }
    let median = |mut v: Vec<f64>| -> Option<f64> {
        v.sort_by(f64::total_cmp);
        (!v.is_empty()).then(|| {
            let n = v.len();
            if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
        })
    };
    // The difference holds the reference's pose error too, which we do not know: its covariance
    // is taken as k²·Σ_ours (the reference's error proportional to ours, both from like
    // photos), k from the median distance over the photos (the median of a chi with 3 degrees
    // of freedom, 1.538, when k is right), never below 1. The median is robust: a few photos far
    // off do not move k, so the bound finds the photos that disagree beyond their own
    // uncertainty while the bulk of the photos sets the scale. The distances under our sigma
    // alone stay in the record.
    let own: Vec<f64> = j.per_photo.values().filter_map(|p| p.1).collect();
    j.median_own = median(own.clone());
    j.scale = j.median_own.map_or(1.0, |m| (m / chi3_quantile(0.5).sqrt()).max(1.0));
    for p in j.per_photo.values_mut() {
        p.2 = p.1.map(|d| d / j.scale);
    }
    let distances: Vec<f64> = j.per_photo.values().filter_map(|p| p.2).collect();
    j.bound = rotation_bound(distances.len());
    j.median_distance = median(distances.clone());
    j.max_distance = distances.iter().copied().reduce(f64::max);
    let sigma_median = median(j.per_photo.values().filter_map(|p| p.0).collect());
    for (label, (sigma, _, distance)) in &j.per_photo {
        if distance.is_some_and(|d| d > j.bound) {
            j.outside.push(label.clone());
        }
        if let (Some(s), Some(m)) = (sigma, sigma_median)
            && *s > HIGH_SIGMA * m
        {
            j.high_sigma.push(label.clone());
        }
    }
    Ok(j)
}

/// The error of each camera of `result` against `reference` (both by label) after the one
/// alignment of [`crate::align`].
pub(crate) struct CameraErrors {
    /// By label, the cameras that both have.
    pub errors: BTreeMap<String, crate::align::CameraError>,
    /// The largest distance between the compared reference centres.
    pub size: f64,
    /// The fitted map from the result's frame to the reference's; its scale is reference lengths
    /// per result length.
    pub alignment: crate::align::Alignment,
}

pub(crate) fn camera_errors_each(
    reference: &BTreeMap<String, parallaxcraft_types::Pose>,
    result: &BTreeMap<String, parallaxcraft_types::Pose>,
    spec: &crate::manifest::AlignmentSpec,
) -> Result<CameraErrors, String> {
    camera_errors_weighted(reference, result, &BTreeMap::new(), spec)
}

/// [`camera_errors_each`] with each camera's weight in the fit (1 where `weights` has none).
pub(crate) fn camera_errors_weighted(
    reference: &BTreeMap<String, parallaxcraft_types::Pose>,
    result: &BTreeMap<String, parallaxcraft_types::Pose>,
    weights: &BTreeMap<String, f64>,
    spec: &crate::manifest::AlignmentSpec,
) -> Result<CameraErrors, String> {
    use crate::align::{CameraPair, align};

    let pairs: Vec<CameraPair> = reference
        .iter()
        .map(|(label, truth)| CameraPair {
            label: label.clone(),
            truth: *truth,
            result: result.get(label).copied(),
            weight: weights.get(label).copied().unwrap_or(1.0),
        })
        .collect();
    let alignment = align(&pairs, spec).map_err(|e| format!("the alignment: {e}"))?;
    let used: Vec<&CameraPair> = pairs.iter().filter(|p| p.result.is_some()).collect();
    let size = used
        .iter()
        .flat_map(|a| used.iter().map(move |b| (a.truth.centre() - b.truth.centre()).norm()))
        .fold(0.0, f64::max);
    let errors = used
        .iter()
        .filter_map(|p| Some((p.label.clone(), alignment.camera_error(&p.truth, p.result.as_ref()?))))
        .collect();
    Ok(CameraErrors { errors, size, alignment })
}

/// The one similarity fit of the cameras of a result to the reference run's.
fn reference_fit() -> crate::manifest::AlignmentSpec {
    use crate::manifest::{AlignmentSpec, Datum, FitFamily};

    AlignmentSpec {
        datum: Datum::Free,
        fit: FitFamily::Similarity,
        anchors: Vec::new(),
        conditioning_limit: 1e-3,
        min_cameras: 3,
    }
}

/// The processing region of a reference run (its summary export, `exports/<name>.summary.json` in
/// a comparison folder), in its internal frame: the centre, the axes (columns), the half
/// extents. None when there is no such export.
pub(crate) fn reference_region(
    comparison: &[PathBuf],
) -> Option<(nalgebra::Vector3<f64>, nalgebra::Matrix3<f64>, nalgebra::Vector3<f64>)> {
    let file = comparison.iter().find_map(|dir| {
        let entries = std::fs::read_dir(dir.join("exports")).ok()?;
        entries.flatten().map(|e| e.path()).find(|p| p.to_string_lossy().ends_with(".summary.json"))
    })?;
    let summary: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    let region = &summary["region"];
    let three = |v: &serde_json::Value| -> Option<nalgebra::Vector3<f64>> {
        let v: Vec<f64> = v.as_array()?.iter().filter_map(serde_json::Value::as_f64).collect();
        (v.len() == 3).then(|| nalgebra::Vector3::from_column_slice(&v))
    };
    let rows = region["rot"].as_array()?.iter().map(three).collect::<Option<Vec<_>>>()?;
    let [a, b, c] = rows.as_slice() else { return None };
    let axes = nalgebra::Matrix3::from_columns(&[*a, *b, *c]).transpose();
    Some((three(&region["center"])?, axes, three(&region["size"])? / 2.0))
}

/// The area of the faces of a result's mesh whose centre lies inside the reference run's
/// processing region, in the result's units, after the one fit of the cameras. The two runs set
/// their regions by themselves, so only this part of two surfaces is like for like (pxc-9i0e).
/// None without the reference's exports or the fit.
fn area_in_reference_region(
    run: &RunOutput,
    comparison: &[PathBuf],
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> Option<f64> {
    use nalgebra::Vector3;

    let (centre, axes, half) = reference_region(comparison)?;
    let poses = oriented(run).ok()?.largest_poses();
    let fit = camera_errors_each(&reference_poses(comparison)?, &poses, &reference_fit()).ok()?.alignment;
    let area = faces.iter().map(|f| {
        let [a, b, c] = f.map(|k| Vector3::from(positions[k as usize]));
        let middle = fit.scale * (fit.rotation * ((a + b + c) / 3.0)) + fit.translation;
        let local = axes.tr_mul(&(middle - centre));
        let inside = (0..3).all(|k| local[k].abs() <= half[k]);
        if inside { 0.5 * (b - a).cross(&(c - a)).norm() } else { 0.0 }
    });
    Some(area.sum())
}

/// The camera poses of a reference run's camera export (`exports/<name>.meta.json` in a
/// comparison folder: per camera its photo path and its camera-to-chunk transform), by photo
/// file stem. None when there is no such export.
pub(crate) fn reference_poses(comparison: &[PathBuf]) -> Option<BTreeMap<String, parallaxcraft_types::Pose>> {
    use nalgebra::{Matrix3, UnitQuaternion, Vector3};

    let file = comparison.iter().find_map(|dir| {
        let entries = std::fs::read_dir(dir.join("exports")).ok()?;
        entries.flatten().map(|e| e.path()).find(|p| p.to_string_lossy().ends_with(".meta.json"))
    })?;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    let poses = meta["cameras"].as_object()?.values().filter_map(|c| {
        let stem = std::path::Path::new(c["path"].as_str()?).file_stem()?.to_str()?.to_string();
        let rows: Vec<Vec<f64>> = c["transform"]
            .as_array()?
            .iter()
            .map(|r| r.as_array().map(|r| r.iter().filter_map(serde_json::Value::as_f64).collect()))
            .collect::<Option<_>>()?;
        if rows.len() < 3 || rows.iter().take(3).any(|r| r.len() < 4) {
            return None;
        }
        // The columns of the transform's rotation are the camera axes in the chunk frame.
        let to_chunk = Matrix3::from_fn(|i, j| rows[i][j]);
        let centre = Vector3::new(rows[0][3], rows[1][3], rows[2][3]);
        let rotation = UnitQuaternion::from_matrix(&to_chunk.transpose());
        Some((stem, parallaxcraft_types::Pose::from_centre(rotation, &centre)))
    });
    Some(poses.collect())
}

/// C3 on `phone-28` (plans/fv/evaluation.md §8.3 "`phone-28` checks and diagnostics"): the checks
/// of [`oriented`] fail the record. Values:
/// - `largest_component_images` (the manifest's frozen condition) and the counts;
/// - `complete`: 1 when the solution status is complete;
/// - the largest component's f, RMS image error, and σ0 of its last solve.
///
/// Diagnostics, never a condition (D18): the centre and rotation differences of the largest
/// component to the reference run's cameras after one similarity fit, the centres as shares of
/// the largest distance between the compared reference centres; the rotations also in units of
/// our own rotation uncertainty ([`judge_rotations`]: the photos beyond [`rotation_bound`]).
pub fn poses_check(run: &RunOutput, comparison: &[PathBuf]) -> Measured {
    let o = match oriented(run) {
        Ok(o) => o,
        Err(m) => return m,
    };
    let mut values = BTreeMap::new();
    let mut put = |k: &str, v: f64| {
        values.insert(k.to_string(), v);
    };
    put("eligible_images", o.eligible as f64);
    put("oriented_images", o.components.iter().map(|c| c.cameras.len()).sum::<usize>() as f64);
    put("components", o.components.len() as f64);
    put("not_oriented", o.review.not_oriented.len() as f64);
    put("tie_points", o.components.iter().map(|c| c.points.len()).sum::<usize>() as f64);
    put("complete", f64::from(u8::from(o.complete)));
    put("settled", f64::from(u8::from(o.components.iter().all(|c| c.settled))));
    if let Some(c) = o.largest() {
        put("largest_component_images", c.cameras.len() as f64);
        if let Some(s) = c.calibrations.first() {
            put("largest_f_px", s.terms.f);
        }
        if let Some(r) = o.review.components.iter().find(|r| r.id == c.id) {
            put("largest_rms_px", r.residuals.rms_px);
            let group = o.review.groups.get(r.group as usize);
            if let Some(s2) = group.and_then(|g| g.solves.last()).and_then(|s| s.sigma0_squared) {
                put("largest_sigma0", s2.sqrt());
            }
        }
    } else {
        put("largest_component_images", 0.0);
    }
    if let Some(reference) = reference_poses(comparison) {
        let spec = reference_fit();
        if let Ok([c_rms, c_max, r_rms, r_max, n, size, scale]) =
            camera_errors(&reference, &o.largest_poses(), &spec)
        {
            // Lengths of the result's frame times this are lengths of the reference's.
            put("reference_scale", scale);
            put("reference_cameras", n);
            put("reference_centre_rms_share", c_rms / size.max(f64::MIN_POSITIVE));
            put("reference_centre_max_share", c_max / size.max(f64::MIN_POSITIVE));
            put("reference_rotation_rms_deg", r_rms);
            put("reference_rotation_max_deg", r_max);
        }
        if let Ok(j) = judge_rotations(&o, &reference, &spec) {
            put("reference_rotation_bound", j.bound);
            put("reference_rotation_outside", j.outside.len() as f64);
            put("reference_rotation_unjudged", j.unjudged.len() as f64);
            put("reference_rotation_high_sigma", j.high_sigma.len() as f64);
            if let Some(m) = j.median_distance {
                put("reference_rotation_median_mahalanobis", m);
            }
            if let Some(m) = j.max_distance {
                put("reference_rotation_max_mahalanobis", m);
            }
            if let Some(m) = j.median_own {
                put("reference_rotation_median_mahalanobis_own", m);
            }
            put("reference_rotation_scale", j.scale);
        }
    }
    Measured::Values(values)
}

/// The rules of the orientation measure's definition (plans/fv/evaluation.md §8.4).
pub const ORIENTATION_RULES: &[Rule] = &[
    Rule {
        value: "merges",
        max: Some(0.0),
        min: None,
        source: "E §8.4 Orientation: a merge of expected separate components fails their component condition",
    },
    Rule {
        value: "unobservable_estimated",
        max: Some(0.0),
        min: None,
        source: "E §8.4 Hard cases: a case claims no calibration term that its observations cannot fix",
    },
];

/// The rules of the camera-model measure's definition (plans/fv/evaluation.md §8.4 "Calibration").
pub const CAMERA_MODEL_RULES: &[Rule] = &[Rule {
    value: "failed_rays",
    max: Some(0.0),
    min: None,
    source: "E §8.4 Calibration: a fixed ray that the estimated calibration cannot project fails",
}];

/// The result components of a run's C3 product, by image label: each camera's pose and the
/// lens of its sensor, and the terms that each sensor reports as estimated.
pub(crate) fn result_components(o: &Oriented) -> Vec<orientation::ResultComponent> {
    use parallaxcraft_types::sensor::{CameraModelKind, EffectiveTermState};

    o.components
        .iter()
        .map(|c| {
            let lenses: BTreeMap<_, analytic::Lens> = c
                .calibrations
                .iter()
                .map(|s| {
                    let model = match s.model {
                        CameraModelKind::Frame => analytic::Model::Frame,
                        // The estimated fisheye has no stated field limit: the checks of plan
                        // §3.8 decide where it projects.
                        CameraModelKind::Fisheye => {
                            analytic::Model::Fisheye { max_theta: std::f64::consts::PI }
                        }
                    };
                    let lens =
                        analytic::Lens { model, terms: s.terms.to_array(), width: s.width, height: s.height };
                    (s.sensor, lens)
                })
                .collect();
            let cameras = c
                .cameras
                .iter()
                .filter_map(|k| {
                    let label = o.labels.get(&k.image)?.clone();
                    let lens = *lenses.get(&k.sensor)?;
                    Some((
                        label,
                        orientation::ResultCamera { pose: k.pose, lens, sensor: k.sensor.to_string() },
                    ))
                })
                .collect();
            let review = o.review.components.iter().find(|r| r.id == c.id);
            let estimated = review.and_then(|r| o.review.groups.get(r.group as usize)).map(|g| {
                g.calibrations
                    .iter()
                    .map(|s| {
                        let terms = s
                            .effective
                            .iter()
                            .filter(|(_, state)| *state == EffectiveTermState::Estimated)
                            .map(|(term, _)| term.name().to_string())
                            .collect();
                        (s.sensor.to_string(), terms)
                    })
                    .collect()
            });
            orientation::ResultComponent { cameras, estimated }
        })
        .collect()
}

/// The image label of a truth camera: its photo's file stem, as the run's image list names it.
fn truth_label(c: &crate::truth::TruthCamera) -> Option<String> {
    std::path::Path::new(c.photo.as_deref()?).file_stem().and_then(|s| s.to_str()).map(String::from)
}

/// The lens of a truth camera in the evaluator's own equations.
pub(crate) fn truth_lens(c: &crate::truth::TruthCamera) -> analytic::Lens {
    use parallaxcraft_types::sensor::CameraModelKind;
    let model = match c.model {
        CameraModelKind::Frame => analytic::Model::Frame,
        CameraModelKind::Fisheye => {
            analytic::Model::Fisheye { max_theta: c.max_field_angle.unwrap_or(std::f64::consts::PI) }
        }
    };
    analytic::Lens { model, terms: c.terms.to_array(), width: c.width, height: c.height }
}

/// What the orientation measure of a fixture reads besides the result: its truth cameras by
/// label, its expected components, its rules and held-out observations.
pub(crate) struct OrientationTruth {
    pub truth: BTreeMap<String, orientation::TruthPose>,
    pub expected: Vec<Vec<String>>,
    pub alignment: crate::manifest::AlignmentSpec,
    pub rules: crate::manifest::OrientationSpec,
    pub heldout: Vec<orientation::HeldOut>,
}

/// Reads the orientation truth of a fixture. `Err` with a "not run" when an input is missing.
pub(crate) fn read_orientation_truth(fixture: &Fixture) -> Result<OrientationTruth, Measured> {
    use crate::manifest::HeldOutSource;

    let truth = fixture.truth().map_err(|e| Measured::NotRun(format!("the truth: {e}")))?;
    let manifest = fixture.manifest();
    let alignment =
        manifest.alignment.clone().ok_or_else(|| Measured::NotRun("the manifest has no alignment".into()))?;
    let rules = manifest.orientation.clone().unwrap_or_default();
    let cameras: Vec<(String, orientation::TruthPose)> = truth
        .cameras
        .iter()
        .filter_map(|c| Some((truth_label(c)?, orientation::TruthPose { pose: c.pose, lens: truth_lens(c) })))
        .collect();
    let by_label: BTreeMap<String, orientation::TruthPose> = cameras.iter().cloned().collect();
    let expected = if rules.components.is_empty() {
        vec![by_label.keys().cloned().collect()]
    } else {
        if let Some(l) = rules.components.iter().flatten().find(|l| !by_label.contains_key(*l)) {
            return Err(Measured::NotRun(format!("the expected image {l} has no eligible truth camera")));
        }
        rules.components.clone()
    };
    let grid = rules.heldout.as_ref().map(|h| h.grid);
    let heldout = match rules.heldout.as_ref().map(|h| h.source) {
        None => Vec::new(),
        Some(HeldOutSource::AnalyticScene) => {
            let scene = truth.scene.as_ref().ok_or_else(|| {
                Measured::NotRun(
                    "held-out observations from the analytic scene, but the truth states none".into(),
                )
            })?;
            orientation::heldout_from_scene(&cameras, scene, grid.unwrap_or([2, 2]))
        }
        Some(HeldOutSource::DepthMaps) => {
            let file = manifest.truth.file.as_deref().unwrap_or_default();
            let raw: crate::truth::SynthTruth = fixture
                .read_pinned(file)
                .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
                .map_err(|e| Measured::NotRun(format!("the depth maps of the truth: {e}")))?;
            let mut with_depth = Vec::new();
            for c in &raw.cameras {
                let label = std::path::Path::new(&c.photo).file_stem().and_then(|s| s.to_str()).unwrap_or("");
                let Some(t) = by_label.get(label) else { continue };
                let bytes = fixture.read_pinned(&c.depth).map_err(Measured::NotRun)?;
                let depth = orientation::DepthImage::parse(&bytes)
                    .map_err(|e| Measured::NotRun(format!("{}: {e}", c.depth)))?;
                with_depth.push((label.to_string(), t.clone(), depth));
            }
            orientation::heldout_from_depth(&with_depth, grid.unwrap_or([2, 2]))
        }
    };
    Ok(OrientationTruth { truth: by_label, expected, alignment, rules, heldout })
}

/// Whether the C3 step of the run ended other than ok: it published no orientation.
fn refused(run: &RunOutput) -> bool {
    run.stage_outcome("c03").is_some_and(|s| s != "ok")
}

/// C3 on a fixture with camera truth (plans/fv/evaluation.md §8.4 "Orientation"; the M1 form of
/// the C3 gate): the measure of [`orientation`] on the run's C3 product. A case whose stated
/// outcome is a refusal gives only `components` and `reconstructions_with_translation` (a
/// refused or failed C3 step is such a result: nothing published). A case whose camera model
/// does not project the lens gives only `components` and `unfit_model_stated` (1: the product
/// says so, or nothing is published). Any other failed run fails.
fn orientation_measure(input: &CaseInput<'_>) -> Measured {
    match input.run {
        Some(run) => orientation_truth(input.fixture, run),
        None => Measured::NotRun("no run".into()),
    }
}

/// [`orientation_measure`] on one run of `fixture` (also the C2+C3 measure command, bead pxc-n4or).
pub fn orientation_truth(fixture: &Fixture, run: &RunOutput) -> Measured {
    use crate::manifest::Outcome;

    let t = match read_orientation_truth(fixture) {
        Ok(t) => t,
        Err(m) => return m,
    };
    let refusal = t.rules.outcome == Outcome::Refusal;
    if refused(run) && refusal {
        return Measured::Values(BTreeMap::from([
            ("components".to_string(), 0.0),
            ("reconstructions_with_translation".to_string(), 0.0),
            ("refused".to_string(), 1.0),
        ]));
    }
    let unfit = t.rules.outcome == Outcome::UnfitModel;
    if refused(run) && unfit {
        return Measured::Values(BTreeMap::from([
            ("components".to_string(), 0.0),
            ("unfit_model_stated".to_string(), 1.0),
        ]));
    }
    if let Some(f) = run.failure() {
        return Measured::Failed(format!("the run failed: {f}"));
    }
    let oriented = match oriented(run) {
        Ok(o) => o,
        Err(m) => return m,
    };
    if unfit {
        let published = oriented.review.groups.iter().filter(|g| g.failure.is_none());
        let stated = published.flat_map(|g| &g.calibrations).all(|k| k.unfit.is_some()) && !oriented.complete;
        return Measured::Values(BTreeMap::from([
            ("components".to_string(), oriented.components.len() as f64),
            ("unfit_model_stated".to_string(), f64::from(u8::from(stated))),
        ]));
    }
    let result = result_components(&oriented);
    let input = orientation::Input {
        truth: &t.truth,
        expected: &t.expected,
        alignment: &t.alignment,
        tie: t.rules.tie_rule,
        result: &result,
        heldout: &t.heldout,
        focal_observable: !t.rules.unobservable_terms.iter().any(|x| x == "f"),
        unobservable_terms: &t.rules.unobservable_terms,
    };
    if refusal {
        let m = orientation::measure(&input);
        let with_translation = result
            .iter()
            .filter(|c| {
                let centres: Vec<_> = c.cameras.values().map(|k| k.pose.centre()).collect();
                let size = centres.iter().map(|x| x.norm()).fold(1.0, f64::max);
                centres.iter().any(|x| (x - centres[0]).norm() > 1e-9 * size)
            })
            .count();
        let mut values = BTreeMap::from([
            ("components".to_string(), result.len() as f64),
            ("reconstructions_with_translation".to_string(), with_translation as f64),
            ("refused".to_string(), 0.0),
        ]);
        if let Ok(m) = m {
            values.extend(m.values.into_iter().filter(|(k, _)| k.starts_with("rotation_")));
        }
        return Measured::Values(values);
    }
    match orientation::measure(&input) {
        Ok(m) => Measured::Values(m.values),
        Err(e) => Measured::Failed(e),
    }
}

/// The rule of the model frame case on every fixture: the frame is the rotation of its box.
const MODEL_FRAME_RULES: &[Rule] = &[Rule {
    value: "frame_error",
    max: Some(1e-9),
    min: None,
    source: "sparse §5.5: the frame's rotation is Qᵀ of the box (X_model = Qᵀ X_internal)",
}];

fn model_frame_measure(input: &CaseInput<'_>) -> Measured {
    match input.run {
        Some(run) => model_frame_truth(input.fixture, run),
        None => Measured::NotRun("no run".into()),
    }
}

/// [`model_frame_measure`] on one run of `fixture`: the known-rotation case of the C4 gate at
/// tier 1 (plan §8.10 row C4; sparse §5.5 "Work volume"). The one alignment of the frame
/// component's cameras to the truth (E §8.4 rule 4) is the known rotation between the internal
/// frame and the truth frame. The work-volume rule, given the run's points moved into the truth
/// frame, the truth camera centres and the truth pose of the reference camera, must give the
/// run's box turned by that rotation (`known_rotation_deg`); the box's up is compared with the
/// truth's up, Z in the synthetic scenes (`up_deg`, which a flipped up makes 180°).
pub fn model_frame_truth(fixture: &Fixture, run: &RunOutput) -> Measured {
    use nalgebra::{Quaternion, UnitQuaternion, Vector3};
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_pipeline::stages::c04_model_frame::{
        COMPONENT_ROLE, VolumeSource, read_component, read_state,
    };
    use parallaxcraft_project::{OpenMode, Project};

    use crate::align::{CameraPair, align};

    let t = match read_orientation_truth(fixture) {
        Ok(t) => t,
        Err(m) => return m,
    };
    if let Some(f) = run.failure() {
        return Measured::Failed(format!("the run failed: {f}"));
    }
    let labels = match oriented(run) {
        Ok(o) => o.labels,
        Err(m) => return m,
    };
    let read = || -> Result<_, Measured> {
        let fail = |what: &str, e: String| Measured::Failed(format!("{what}: {e}"));
        let (orientation, state) = (published(run, "c03")?, published(run, "c04")?);
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval")
            .map_err(|e| fail("the project", e.to_string()))?;
        let store = project.store();
        let s = read_state(store, &state).map_err(|e| fail("the model frame", e.to_string()))?;
        if s.orientation != orientation || s.volume_source != VolumeSource::Automatic {
            return Err(Measured::Failed("the frame is not of the run's automatic box".into()));
        }
        let (content, _, _) =
            read_orientation(store, &orientation).map_err(|e| fail("the orientation", e.to_string()))?;
        let role = format!("{COMPONENT_ROLE}{}", s.component);
        let payload =
            content.payloads.iter().find(|p| p.role == role).ok_or_else(|| {
                Measured::Failed(format!("the orientation has no component {}", s.component))
            })?;
        let c = read_component(store, &payload.hash).map_err(|e| fail("the component", e.to_string()))?;
        Ok((s, c))
    };
    let (s, c) = match read() {
        Ok(r) => r,
        Err(m) => return m,
    };
    // The truth pose of each pose of the component, in the order of the poses.
    let truth: Option<Vec<_>> =
        c.images.iter().map(|i| labels.get(i).and_then(|l| Some((l, t.truth.get(l)?.pose)))).collect();
    let Some(truth) = truth.filter(|t| t.len() == c.poses.len()) else {
        return Measured::Failed("an image of the frame's component has no truth camera".into());
    };
    let pairs: Vec<CameraPair> = truth
        .iter()
        .zip(&c.poses)
        .map(|((label, pose), result)| CameraPair {
            label: (*label).clone(),
            truth: *pose,
            result: Some(*result),
            weight: 1.0,
        })
        .collect();
    let spec = crate::manifest::AlignmentSpec {
        anchors: t
            .alignment
            .anchors
            .iter()
            .filter(|a| pairs.iter().any(|p| &p.label == *a))
            .cloned()
            .collect(),
        ..t.alignment.clone()
    };
    let a = match align(&pairs, &spec) {
        Ok(a) => a,
        Err(e) => return Measured::Failed(format!("the alignment: {e}")),
    };
    let r = a.rotation.to_rotation_matrix().into_inner();
    let points: Vec<Vector3<f64>> =
        c.points.iter().map(|p| a.scale * (r * Vector3::from(*p)) + a.translation).collect();
    let centres: Vec<Vector3<f64>> = truth.iter().map(|(_, pose)| pose.centre()).collect();
    let Some((_, reference)) = truth.get(c.reference as usize) else {
        return Measured::Failed("the reference camera is not a pose".into());
    };
    let expected = match parallaxcraft_frame::work_volume(&points, &centres, reference, s.box_points) {
        Ok(v) => v,
        Err(e) => return Measured::Failed(format!("no box in the truth frame: {e}")),
    };
    // The run's box axes in the truth frame, against the box of the truth frame.
    let ours = r * s.volume.q();
    let turn = UnitQuaternion::from_matrix(&(ours.transpose() * expected.q()));
    let up = ours.column(2).angle(&Vector3::z());
    let [w, i, j, k] = s.frame.rotation;
    let q = Quaternion::new(w, i, j, k);
    let frame_error = if (q.norm() - 1.0).abs() < 1e-9 {
        let frame = UnitQuaternion::from_quaternion(q).to_rotation_matrix().into_inner();
        (frame - s.volume.q().transpose()).abs().max()
    } else {
        f64::INFINITY
    };
    let from_points = |s: parallaxcraft_frame::AxisSource| {
        if s == parallaxcraft_frame::AxisSource::Points { 1.0 } else { 0.0 }
    };
    Measured::Values(BTreeMap::from([
        ("known_rotation_deg".to_string(), turn.angle().to_degrees()),
        ("up_deg".to_string(), up.to_degrees()),
        ("frame_error".to_string(), frame_error),
        ("x_from_points".to_string(), from_points(s.volume.report.x)),
        ("up_from_points".to_string(), from_points(s.volume.report.z)),
        ("cameras".to_string(), c.poses.len() as f64),
    ]))
}

/// The camera-model measure (plans/fv/evaluation.md §8.4 "Calibration"; the calibration-recovery
/// target): each sensor of the expected components' matched result components against the true
/// lens of its images, on the fixture's fixed rays.
fn camera_model_measure(input: &CaseInput<'_>) -> Measured {
    let Some(run) = input.run else {
        return Measured::NotRun("no run".into());
    };
    let manifest = input.fixture.manifest();
    let Some(spec) = manifest.camera_model.clone() else {
        return Measured::NotRun("the manifest has no camera_model rules".into());
    };
    let t = match read_orientation_truth(input.fixture) {
        Ok(t) => t,
        Err(m) => return m,
    };
    // An expected refusal has no calibration to compare: the refusal is reported, and the
    // orientation case judges it.
    if refused(run) && t.rules.outcome == crate::manifest::Outcome::Refusal {
        return Measured::Values(BTreeMap::from([("refused".to_string(), 1.0)]));
    }
    if let Some(f) = run.failure() {
        return Measured::Failed(format!("the run failed: {f}"));
    }
    let o = match oriented(run) {
        Ok(o) => o,
        Err(m) => return m,
    };
    let result = result_components(&o);
    let sets: Vec<std::collections::BTreeSet<&str>> =
        result.iter().map(|c| c.cameras.keys().map(String::as_str).collect()).collect();
    let shared: Vec<Vec<usize>> = t
        .expected
        .iter()
        .map(|e| sets.iter().map(|s| e.iter().filter(|l| s.contains(l.as_str())).count()).collect())
        .collect();
    let sizes: Vec<usize> = sets.iter().map(std::collections::BTreeSet::len).collect();
    let assignment = orientation::assign(&shared, &sizes, t.rules.tie_rule);
    // One pair per sensor: the first camera of the sensor in a matched component gives the true
    // lens and the usable region (one mask per sensor: its images share the lens support).
    let mut sensors: BTreeMap<String, crate::camera_model::SensorPair> = BTreeMap::new();
    let mut spreads: BTreeMap<String, crate::camera_model::Spread> = BTreeMap::new();
    for (k, j) in assignment.iter().enumerate() {
        let Some(j) = j else {
            return Measured::Failed(format!("expected component {} has no result component", k + 1));
        };
        for (label, camera) in &result[*j].cameras {
            if sensors.contains_key(&camera.sensor) || !t.expected[k].contains(label) {
                continue;
            }
            if let Some(s) = o.components.get(*j).and_then(|c| calibration_spread(&o, c.id, &camera.sensor)) {
                spreads.insert(camera.sensor.clone(), s);
            }
            let Some(truth) = t.truth.get(label) else { continue };
            let usable = match &manifest.input.masks {
                None => None,
                Some(folder) => match read_mask(input.fixture, folder, label) {
                    Ok(m) => m,
                    Err(e) => return Measured::NotRun(e),
                },
            };
            sensors.insert(
                camera.sensor.clone(),
                crate::camera_model::SensorPair { truth: truth.lens, estimated: camera.lens, usable },
            );
        }
    }
    let rules = crate::camera_model::Rules {
        grid_px: spec.grid_px,
        regions: &spec.regions,
        other_family_radius_px: spec.other_family_radius_px,
        f_observable: spec.observable.iter().any(|x| x == "f"),
        principal_point_observable: ["cx", "cy"].iter().all(|x| spec.observable.iter().any(|o| o == x)),
    };
    let spread: Vec<_> = sensors.keys().map(|k| spreads.get(k).cloned()).collect();
    let pairs: Vec<_> = sensors.into_values().collect();
    match crate::camera_model::measure(&pairs, &rules) {
        Ok(mut v) => {
            v.extend(crate::camera_model::in_sigmas(&pairs, &spread, &rules));
            Measured::Values(v)
        }
        Err(e) => Measured::NotRun(format!("the fixture's true lens: {e}")),
    }
}

/// The standard deviations of f, cx and cy that the run gives for `sensor` of component `id`:
/// the a priori values of its group's calibration review scaled by σ0 of the group's last solve
/// (1 without one), with the correlation of cx and cy.
fn calibration_spread(
    o: &Oriented,
    id: parallaxcraft_types::LocalId,
    sensor: &str,
) -> Option<crate::camera_model::Spread> {
    use parallaxcraft_types::sensor::FrameTerm;
    let review = o.review.components.iter().find(|r| r.id == id)?;
    let group = o.review.groups.get(review.group as usize)?;
    let calibration = group.calibrations.iter().find(|c| c.sensor.to_string() == sensor)?;
    let sigma0 =
        group.solves.last().and_then(|s| s.sigma0_squared).filter(|v| v.is_finite()).map_or(1.0, f64::sqrt);
    let at = |term| calibration.sigma.iter().position(|(t, _)| *t == term);
    let value = |i: Option<usize>| i.and_then(|i| calibration.sigma.get(i)).map(|(_, s)| s * sigma0);
    let (f, cx, cy) = (at(FrameTerm::F), at(FrameTerm::Cx), at(FrameTerm::Cy));
    let n = calibration.sigma.len();
    let correlation = match (cx, cy) {
        (Some(a), Some(b)) => calibration.correlation.get(a * n + b).copied().unwrap_or(0.0),
        _ => 0.0,
    };
    Some(crate::camera_model::Spread {
        f: value(f),
        cx: value(cx),
        cy: value(cy),
        cxy_correlation: correlation,
    })
}

/// The usable-region mask of image `label` in `folder` (`<label>.png`, 8-bit grey), if the
/// fixture pins one: an image without one is usable everywhere.
fn read_mask(
    fixture: &Fixture,
    folder: &str,
    label: &str,
) -> Result<Option<crate::camera_model::Mask>, String> {
    let path = format!("{folder}/{label}.png");
    let Ok(bytes) = fixture.read_pinned(&path) else { return Ok(None) };
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder.read_info().map_err(|e| format!("{path}: {e}"))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| format!("{path}: too large"))?];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("{path}: {e}"))?;
    if info.color_type != png::ColorType::Grayscale || info.bit_depth != png::BitDepth::Eight {
        return Err(format!("{path}: not an 8-bit grey mask"));
    }
    buf.truncate(info.buffer_size());
    Ok(Some(crate::camera_model::Mask { width: info.width, height: info.height, values: buf }))
}

#[cfg(test)]
mod rotation_judging_tests {
    use nalgebra::{UnitQuaternion, Vector3};
    use parallaxcraft_types::Pose;

    use super::{rotation_bound, rotation_in_sigma};
    use crate::align::Alignment;

    /// The bound is the chi-square quantile of 3 degrees of freedom: 11.345 at 99 % for one
    /// photo; per run, 28 photos widen it.
    #[test]
    fn rotation_bound_is_the_chi_square_quantile_per_run() {
        assert!((rotation_bound(1) - 11.3449f64.sqrt()).abs() < 1e-3, "{}", rotation_bound(1));
        assert!((rotation_bound(28) - 4.2928).abs() < 1e-3, "{}", rotation_bound(28));
    }

    /// The difference is taken about our camera's axes, as the stored covariance (left
    /// increment), whatever the fitted frame rotation: a wrong side or frame would judge an
    /// anisotropic covariance along the wrong axis.
    #[test]
    fn rotation_difference_is_in_the_covariance_frame() {
        let truth = Pose::from_centre(
            UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1),
            &Vector3::new(1.0, 2.0, 3.0),
        );
        let q = UnitQuaternion::from_euler_angles(-0.7, 0.4, 0.2);
        let fit = Alignment {
            scale: 2.0,
            rotation: q,
            translation: Vector3::zeros(),
            conditioning: 1.0,
            used: Vec::new(),
        };
        // Ours: the truth's rotation in our frame (R_t·Q), off by 0.01 rad about our camera's x.
        let d = Vector3::new(0.01, 0.0, 0.0);
        let ours =
            Pose::from_centre(UnitQuaternion::from_scaled_axis(d) * truth.rotation * q, &Vector3::zeros());
        let e = fit.camera_error(&truth, &ours);
        assert!((e.rotation_vector - d).norm() < 1e-12, "{:?}", e.rotation_vector);
        // σ 0.01 rad about x, 0.001 about y and z: 1 sigma away, sigma 0.01 rad.
        let mut cov = vec![0.0; 36];
        for (k, s) in [0.01, 0.001, 0.001, 1.0, 1.0, 1.0].iter().enumerate() {
            cov[k * 6 + k] = s * s;
        }
        let (sigma, distance) = rotation_in_sigma(&e.rotation_vector, &cov).unwrap();
        assert!((sigma - 0.01f64.to_degrees()).abs() < 1e-9);
        assert!((distance.unwrap() - 1.0).abs() < 1e-9);
        // The fixed camera of a fixed-camera datum: a sigma of 0, no distance.
        assert_eq!(rotation_in_sigma(&d, &[0.0; 36]), None);
    }
}
