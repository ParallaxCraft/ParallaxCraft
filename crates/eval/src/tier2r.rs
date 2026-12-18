//! Tier 2R (plans/plan.md §8.6 "Tier 2R protocol"; plans/fv/evaluation.md §8.4 "Tier 2R"): the
//! table of reference rows ([`TABLE_FILE`]), the reference values and margins computed from the
//! stored reference artifacts with our own measure, and the verdict of three cold runs of ours.
//!
//! - **Table.** Each mandatory row names its fixture, stage, measure case and profile, the
//!   reference artifacts it needs (path below the reference repository, SHA-256, format, read
//!   path, units, conventions, source run, conditions), the eligible repeats, and the data that
//!   is missing. A row whose stage has its evaluator carries, per measure, the reference value
//!   (the median of the eligible repeats), the margin (their adverse spread, zero with one
//!   repeat), the per-repeat values, the unit and the better direction, frozen before our runs.
//! - **Staleness.** A changed evaluator, truth or measure definition makes the frozen numbers
//!   stale: the runner computes them again from the pinned artifacts and refuses ("not run")
//!   a row whose frozen numbers differ, until they are frozen again.
//! - **Verdict** ([`verdict`]). The bars of a row (each reference value with its margin, the
//!   truth thresholds of its profile, the rules of its measure) hold together: at least two of
//!   the three runs must meet all of them. A failed reconstruction, or a finished run with no
//!   required value, fails the row also when the other two pass; work that did not run is
//!   "not run". The median of each value over the three runs is reported, never a better run.
//!
//! The reference orientation is read from the stored chunk documents by `craft-psx` and
//! measured by [`crate::orientation::measure`], the code that measures our runs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::analytic::{Lens, Model};
use crate::cases::{self, CaseInput, Measured};
use crate::fixture::Fixture;
use crate::manifest::{self, Threshold};
use crate::orientation::{self, ResultCamera, ResultComponent, quantile};
use crate::record::{self, Record, Rule, State};

/// The table of reference rows, relative to the repository root.
pub const TABLE_FILE: &str = "tests/compare/reference-2c360ac.toml";

/// The environment variable that names the folder of the reference repository (its artifact
/// paths are relative to it).
pub const ROOT_ENV: &str = "PXC_REFERENCE_ROOT";

/// The schema of the table.
pub const TABLE_SCHEMA: u32 = 1;

/// The tier 2R table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    pub schema: u32,
    /// The commit of the reference repository whose frozen fixtures the rows use.
    pub commit: String,
    /// Where the artifacts are: the reference repository, by [`ROOT_ENV`].
    pub root: String,
    /// The reference repository's folder name, found beside this repository when [`ROOT_ENV`]
    /// is unset ([`reference_root`]).
    pub folder: String,
    #[serde(default)]
    pub notes: Vec<String>,
    #[serde(rename = "row")]
    pub rows: Vec<Row>,
}

/// What a row holds so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowState {
    /// The artifacts and the missing data are listed; the package that first delivers the
    /// measure computes and freezes the values.
    Inventory,
    /// The reference values and margins are computed and frozen.
    Frozen,
    /// A mandatory input is missing: the row blocks its exit until a reference run adds it.
    Missing,
}

/// Which way a measure is better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Better {
    Lower,
    Higher,
}

/// A row of the table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub id: String,
    pub fixture: String,
    pub stage: String,
    /// The measure case ([`crate::cases::MEASURE_CASES`]).
    pub case: String,
    /// The processing profile of the fixture manifest that our runs use.
    pub profile: String,
    /// The exit that the row first holds (`M1`).
    pub exit: String,
    pub mandatory: bool,
    pub state: RowState,
    /// The date and evaluator of the frozen numbers.
    #[serde(default)]
    pub frozen: Option<String>,
    #[serde(default)]
    pub evaluator: Option<String>,
    /// The conditions of the reference runs, and of ours.
    pub conditions: Vec<String>,
    pub our_conditions: Vec<String>,
    #[serde(default, rename = "artifact")]
    pub artifacts: Vec<Artifact>,
    #[serde(default, rename = "measure")]
    pub measures: Vec<RowMeasure>,
    /// The data the row needs that is not stored.
    #[serde(default)]
    pub missing: Vec<String>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// A stored reference artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub id: String,
    /// Below the reference repository ([`ROOT_ENV`]).
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    pub format: String,
    /// How the evaluator reads it.
    pub read: String,
    pub content: String,
    pub units: String,
    pub conventions: String,
    /// The run that made it.
    pub source: String,
    pub conditions: String,
    /// An eligible repeat of the row's reference value (a whole-chain run with the row's
    /// conditions).
    pub repeat: bool,
    /// The artifact (of any row) whose chunk holds the poses and calibration of this one: the
    /// cameras of a depth-map or cloud artifact, which is measured through their alignment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cameras: Option<String>,
}

/// A measure of a row, with its frozen reference value and margin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RowMeasure {
    /// The value name of the measure case (`centre_rms`).
    pub value: String,
    pub unit: String,
    pub better: Better,
    /// The joint group whose measures must hold together (`orientation`).
    pub group: String,
    /// The median of the eligible repeats; absent until frozen.
    #[serde(default)]
    pub reference: Option<f64>,
    /// The adverse spread of the repeats (zero with one).
    #[serde(default)]
    pub margin: Option<f64>,
    /// The value of each eligible repeat, by artifact id.
    #[serde(default)]
    pub repeats: BTreeMap<String, f64>,
    #[serde(default)]
    pub note: Option<String>,
}

impl RowMeasure {
    /// The bar of this measure: the reference value with its margin.
    pub fn bar(&self, row: &Row) -> Option<Bar> {
        let (reference, margin) = (self.reference?, self.margin?);
        let (max, min) = match self.better {
            Better::Lower => (Some(reference + margin), None),
            Better::Higher => (None, Some(reference - margin)),
        };
        Some(Bar {
            id: format!("tier2r:{}.{}", row.id, self.value),
            value: self.value.clone(),
            max,
            min,
            source: format!(
                "tier 2R {}: reference {reference} {} + margin {margin} ({} repeats)",
                row.id,
                self.unit,
                self.repeats.len()
            ),
        })
    }
}

/// Reads the table.
pub fn load(repo: &Path) -> Result<Table, String> {
    let path = repo.join(TABLE_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{TABLE_FILE}: {e}"))?;
    let table: Table = toml::from_str(&text).map_err(|e| format!("{TABLE_FILE}: {e}"))?;
    if table.schema != TABLE_SCHEMA {
        return Err(format!("{TABLE_FILE}: schema {} (this evaluator reads {TABLE_SCHEMA})", table.schema));
    }
    for row in &table.rows {
        let fail = |m: String| Err(format!("{TABLE_FILE}, row {}: {m}", row.id));
        if row.state == RowState::Missing && row.missing.is_empty() {
            return fail("a row that misses data names it".into());
        }
        for m in &row.measures {
            if let Some(a) = m.repeats.keys().find(|a| !row.artifacts.iter().any(|x| &x.id == *a && x.repeat))
            {
                return fail(format!("{}: {a} is not an eligible repeat of the row", m.value));
            }
        }
    }
    Ok(table)
}

/// The folder of the reference repository: [`ROOT_ENV`], else the table's `folder` beside the
/// repository or beside a folder that holds it (a worktree lies inside the main checkout).
pub fn reference_root(repo: &Path, folder: &str) -> PathBuf {
    if let Some(named) = std::env::var_os(ROOT_ENV) {
        return PathBuf::from(named);
    }
    let repo = repo.canonicalize().unwrap_or_else(|_| repo.to_path_buf());
    repo.ancestors()
        .skip(1)
        .map(|a| a.join(folder))
        .find(|p| p.is_dir())
        .unwrap_or_else(|| repo.parent().unwrap_or(&repo).join(folder))
}

/// Checks the bytes of an artifact against its pin. `Err` with the reason: a file that is not
/// there (the row is not run) or other bytes (the row is stale).
pub fn check_artifact(root: &Path, a: &Artifact) -> Result<PathBuf, ArtifactError> {
    let path = root.join(&a.path);
    let bytes =
        std::fs::read(&path).map_err(|e| ArtifactError::Absent(format!("{}: {e}", path.display())))?;
    let found: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if found != a.sha256 {
        return Err(ArtifactError::Changed(format!(
            "{}: SHA-256 {found}, the table pins {}",
            a.path, a.sha256
        )));
    }
    Ok(path)
}

/// Why an artifact cannot be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtifactError {
    Absent(String),
    Changed(String),
}

struct Folder(PathBuf);

impl craft_psx::Source for Folder {
    fn read(&self, path: &str, _max: u64) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.0.join(path))
    }
}

/// Reads the stored orientation of a chunk container (`chunk.zip`).
pub fn read_chunk_file(path: &Path) -> Result<craft_psx::Chunk, String> {
    let folder = path.parent().ok_or("no folder")?.to_path_buf();
    let name = path.file_name().and_then(|n| n.to_str()).ok_or("not a UTF-8 name")?;
    let r = craft_psx::ChunkRef { id: 0, path: name.into() };
    craft_psx::chunk::chunk(&Folder(folder), &r, &craft_psx::Limits::LARGE).map_err(|e| e.to_string())
}

/// The result components of a stored chunk: the aligned cameras of each component (all of the
/// chunk when it names none), each with its pose and the frame lens of its sensor's
/// calibration. The terms are the 13 of our frame model, with the same equations and pixel
/// origin ([`crate::same_input`]).
pub fn chunk_components(chunk: &craft_psx::Chunk) -> Result<Vec<ResultComponent>, String> {
    let mut by_component: BTreeMap<Option<u32>, ResultComponent> = BTreeMap::new();
    for camera in chunk.cameras.iter().filter(|c| c.enabled) {
        let Some(t) = &camera.transform else { continue };
        let sensor =
            chunk.sensor(camera.sensor_id).ok_or_else(|| format!("camera {}: no sensor", camera.label))?;
        let cal =
            sensor.calibration.as_ref().ok_or_else(|| format!("sensor {}: no calibration", sensor.label))?;
        if cal.kind != "frame" {
            return Err(format!("sensor {}: a {} calibration (only frame is read)", sensor.label, cal.kind));
        }
        let terms = parallaxcraft_types::sensor::FrameTerms {
            f: cal.term("f"),
            cx: cal.term("cx"),
            cy: cal.term("cy"),
            k1: cal.term("k1"),
            k2: cal.term("k2"),
            k3: cal.term("k3"),
            k4: cal.term("k4"),
            p1: cal.term("p1"),
            p2: cal.term("p2"),
            p3: cal.term("p3"),
            p4: cal.term("p4"),
            b1: cal.term("b1"),
            b2: cal.term("b2"),
        };
        let lens =
            Lens { model: Model::Frame, terms: terms.to_array(), width: cal.width, height: cal.height };
        let pose = crate::same_input::pose_of(t);
        by_component
            .entry(camera.component_id)
            .or_default()
            .cameras
            .insert(camera.label.clone(), ResultCamera { pose, lens, sensor: sensor.id.to_string() });
    }
    Ok(by_component.into_values().collect())
}

/// The adverse spread rule (plans/fv/evaluation.md §8.4 "Tier 2R"): the reference value is the
/// median of the repeats; the margin is the largest minus the median when lower is better, the
/// median minus the smallest when higher is better; zero with one repeat. `None` with none.
pub fn reference_and_margin(values: &[f64], better: Better) -> Option<(f64, f64)> {
    let median = quantile(values, 0.5)?;
    let margin = match better {
        Better::Lower => values.iter().copied().fold(f64::NEG_INFINITY, f64::max) - median,
        Better::Higher => median - values.iter().copied().fold(f64::INFINITY, f64::min),
    };
    Some((median, margin))
}

/// The reference values of a row, computed again from its pinned artifacts: per measure, the
/// value of each eligible repeat, the reference value and the margin.
pub fn compute_reference(
    table: &Table,
    row: &Row,
    fixture: &Fixture,
    root: &Path,
) -> Result<Vec<RowMeasure>, ArtifactError> {
    let per_repeat = match row.case.as_str() {
        "orientation" => orientation_repeats(row, fixture, root)?,
        "depth" | "dense_cloud" | "surface" => dense_repeats(table, row, fixture, root)?,
        other => {
            return Err(ArtifactError::Changed(format!("{}: no reference reader for case {other}", row.id)));
        }
    };
    let mut out = Vec::new();
    for m in &row.measures {
        let repeats: BTreeMap<String, f64> = per_repeat
            .iter()
            .map(|(id, v)| (id.clone(), v.get(&m.value).copied().unwrap_or(f64::NAN)))
            .collect();
        let values: Vec<f64> = repeats.values().copied().collect();
        let rm = reference_and_margin(&values, m.better);
        out.push(RowMeasure { reference: rm.map(|r| r.0), margin: rm.map(|r| r.1), repeats, ..m.clone() });
    }
    Ok(out)
}

/// The measured values of each eligible repeat, by repeat id.
type Repeats = Vec<(String, BTreeMap<String, f64>)>;

/// The orientation measure of each eligible repeat's stored chunk.
fn orientation_repeats(row: &Row, fixture: &Fixture, root: &Path) -> Result<Repeats, ArtifactError> {
    let truth = cases::read_orientation_truth(fixture).map_err(|m| {
        ArtifactError::Absent(format!("the truth of {}: {}", row.fixture, measured_reason(&m)))
    })?;
    let mut per_repeat: Vec<(String, BTreeMap<String, f64>)> = Vec::new();
    for a in row.artifacts.iter().filter(|a| a.repeat) {
        let path = check_artifact(root, a)?;
        let chunk = read_chunk_file(&path).map_err(|e| ArtifactError::Changed(format!("{}: {e}", a.path)))?;
        let result =
            chunk_components(&chunk).map_err(|e| ArtifactError::Changed(format!("{}: {e}", a.path)))?;
        let input = orientation::Input {
            truth: &truth.truth,
            expected: &truth.expected,
            alignment: &truth.alignment,
            tie: truth.rules.tie_rule,
            result: &result,
            heldout: &truth.heldout,
            focal_observable: !truth.rules.unobservable_terms.iter().any(|t| t == "f"),
            unobservable_terms: &truth.rules.unobservable_terms,
        };
        let m = orientation::measure(&input).map_err(|e| ArtifactError::Changed(format!("{}: {e}", a.id)))?;
        per_repeat.push((a.id.clone(), m.values));
    }
    Ok(per_repeat)
}

/// The depth, cloud or surface measure of each eligible repeat's stored maps, cloud or mesh
/// ([`crate::dense_reference`]), through the one alignment of the chunk that its `cameras` names.
fn dense_repeats(table: &Table, row: &Row, fixture: &Fixture, root: &Path) -> Result<Repeats, ArtifactError> {
    let truth =
        fixture.truth().map_err(|e| ArtifactError::Absent(format!("the truth of {}: {e}", row.fixture)))?;
    let spec = fixture
        .manifest()
        .alignment
        .clone()
        .ok_or_else(|| ArtifactError::Absent(format!("{} fixes no alignment", row.fixture)))?;
    let mut per_repeat = Vec::new();
    for a in row.artifacts.iter().filter(|a| a.repeat) {
        let changed = |e: String| ArtifactError::Changed(format!("{}: {e}", a.id));
        let cameras_id = a.cameras.as_deref().ok_or_else(|| changed("no cameras artifact named".into()))?;
        let cameras = table
            .rows
            .iter()
            .flat_map(|r| &r.artifacts)
            .find(|c| c.id == cameras_id)
            .ok_or_else(|| changed(format!("no artifact {cameras_id} in the table")))?;
        let chunk = read_chunk_file(&check_artifact(root, cameras)?).map_err(changed)?;
        let path = check_artifact(root, a)?;
        let alignment = crate::dense_reference::chunk_alignment(&chunk, &truth, &spec).map_err(changed)?;
        let measured = match row.case.as_str() {
            "depth" => crate::dense_reference::depth_values(fixture, &truth, &chunk, &alignment, &path),
            "surface" => crate::dense_reference::surface_values(fixture, &truth, &alignment, &path),
            _ => crate::dense_reference::cloud_values(fixture, &truth, &alignment, &path),
        };
        match measured {
            Measured::Values(v) => per_repeat.push((a.id.clone(), v)),
            other => return Err(changed(measured_reason(&other))),
        }
    }
    Ok(per_repeat)
}

/// The reference values of every row of `stage` that has eligible repeats, computed from the
/// pinned artifacts, as the `[[row.measure]]` tables to freeze in [`TABLE_FILE`].
pub fn reference_text(repo: &Path, stage: &str) -> Result<String, String> {
    #[derive(Serialize)]
    struct Measures<'a> {
        measure: &'a [RowMeasure],
    }
    let table = load(repo)?;
    let root = reference_root(repo, &table.folder);
    let mut out = String::new();
    for row in table.rows.iter().filter(|r| r.stage == stage && r.artifacts.iter().any(|a| a.repeat)) {
        let manifest = manifest::load_named(repo, &row.fixture).map_err(|e| e.to_string())?;
        let fixture = Fixture::open(&manifest, repo).map_err(|e| e.to_string())?;
        let computed =
            compute_reference(&table, row, &fixture, &root).map_err(|e| format!("{}: {e:?}", row.id))?;
        let text = toml::to_string(&Measures { measure: &computed }).map_err(|e| e.to_string())?;
        let text = text
            .replace("[[measure]]", "[[row.measure]]")
            .replace("[measure.repeats]", "[row.measure.repeats]");
        out.push_str(&format!(
            "# row {} ({}; evaluator {})\n{text}\n",
            row.id,
            row.profile,
            crate::EVALUATOR_VERSION
        ));
    }
    Ok(out)
}

/// The frozen numbers of `row` that differ from `computed` (relative 1e-9): the row is stale.
pub fn stale(row: &Row, computed: &[RowMeasure]) -> Vec<String> {
    let differ = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() > 1e-9 * a.abs().max(b.abs()).max(1e-12),
        (a, b) => a.is_some() != b.is_some(),
    };
    let mut out = Vec::new();
    for (frozen, now) in row.measures.iter().zip(computed) {
        if differ(frozen.reference, now.reference) || differ(frozen.margin, now.margin) {
            out.push(format!(
                "{}: frozen {:?} ± {:?}, computed {:?} ± {:?}",
                frozen.value, frozen.reference, frozen.margin, now.reference, now.margin
            ));
        }
        if frozen.repeats.keys().ne(now.repeats.keys()) {
            out.push(format!("{}: other repeats", frozen.value));
        }
    }
    out
}

/// A bar of the verdict: a value that every counted run must meet, with the other bars.
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    pub id: String,
    pub value: String,
    pub max: Option<f64>,
    pub min: Option<f64>,
    pub source: String,
}

impl Bar {
    fn threshold(&self) -> Threshold {
        Threshold { max: self.max, min: self.min, source: self.source.clone() }
    }
}

/// The bars of the manifest's truth thresholds of `case` in `profile`, and of the case's rules.
pub fn truth_bars(
    case: &str,
    profile: &str,
    thresholds: &BTreeMap<String, Threshold>,
    rules: &[Rule],
) -> Vec<Bar> {
    let prefix = manifest::threshold_id(case, profile, "");
    let mut out: Vec<Bar> = thresholds
        .iter()
        .filter_map(|(id, t)| {
            let value = id.strip_prefix(&prefix)?;
            Some(Bar {
                id: id.clone(),
                value: value.into(),
                max: t.max,
                min: t.min,
                source: t.source.clone(),
            })
        })
        .collect();
    out.extend(rules.iter().map(|r| Bar {
        id: format!("rule:{case}.{}", r.value),
        value: r.value.into(),
        max: r.max,
        min: r.min,
        source: r.source.into(),
    }));
    out
}

/// What one run of a row gave.
#[derive(Clone, Debug, PartialEq)]
pub enum RunValues {
    /// A finished run and its measured values.
    Values(BTreeMap<String, f64>),
    /// A failed reconstruction, or a finished run that the measure could not measure.
    Failed(String),
    /// Work that did not run (unavailable data, over budget).
    NotRun(String),
}

impl From<Measured> for RunValues {
    fn from(m: Measured) -> Self {
        match m {
            Measured::Values(v) => RunValues::Values(v),
            Measured::Failed(r) => RunValues::Failed(r),
            Measured::NotRun(r) => RunValues::NotRun(r),
        }
    }
}

fn measured_reason(m: &Measured) -> String {
    match m {
        Measured::Values(_) => String::new(),
        Measured::Failed(r) | Measured::NotRun(r) => r.clone(),
    }
}

/// The verdict of a row: its state, the runs that met every bar together, and the median of
/// each barred value over the runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    pub state: State,
    pub passing: Vec<usize>,
    pub medians: BTreeMap<String, f64>,
}

/// The number of cold runs of a row.
pub const RUNS: usize = 3;

/// The verdict of the runs of a row against its bars (plan §8.6, "Tier 2R protocol").
pub fn verdict(runs: &[RunValues], bars: &[Bar]) -> Verdict {
    let mut medians = BTreeMap::new();
    let finished: Vec<&BTreeMap<String, f64>> = runs
        .iter()
        .filter_map(|r| match r {
            RunValues::Values(v) => Some(v),
            _ => None,
        })
        .collect();
    for bar in bars {
        let values: Vec<f64> = finished.iter().filter_map(|v| v.get(&bar.value).copied()).collect();
        if let Some(m) = quantile(&values, 0.5) {
            medians.insert(bar.value.clone(), m);
        }
    }
    let done = |state| Verdict { state, passing: Vec::new(), medians: medians.clone() };
    // A failed reconstruction fails the row, whatever the other runs did.
    let failed: Vec<String> = runs
        .iter()
        .enumerate()
        .filter_map(|(k, r)| match r {
            RunValues::Failed(reason) => Some(format!("run {}: {reason}", k + 1)),
            _ => None,
        })
        .collect();
    if !failed.is_empty() {
        return done(State::Failed { reason: failed.join("; ") });
    }
    // So does a finished run with no required value.
    let undefined: Vec<String> = runs
        .iter()
        .enumerate()
        .filter_map(|(k, r)| match r {
            RunValues::Values(v) => {
                let absent: Vec<&str> =
                    bars.iter().filter(|b| !v.contains_key(&b.value)).map(|b| b.value.as_str()).collect();
                (!absent.is_empty()).then(|| format!("run {} gives no {}", k + 1, absent.join(", ")))
            }
            _ => None,
        })
        .collect();
    if !undefined.is_empty() {
        return done(State::Failed { reason: undefined.join("; ") });
    }
    let not_run: Vec<String> = runs
        .iter()
        .enumerate()
        .filter_map(|(k, r)| match r {
            RunValues::NotRun(reason) => Some(format!("run {}: {reason}", k + 1)),
            _ => None,
        })
        .collect();
    if !not_run.is_empty() {
        return done(State::NotRun { reason: not_run.join("; ") });
    }
    if runs.len() < RUNS {
        return done(State::NotRun { reason: format!("{} of the {RUNS} cold runs", runs.len()) });
    }
    let mut passing = Vec::new();
    let mut misses = Vec::new();
    for (k, v) in finished.iter().enumerate() {
        let missed: Vec<String> = bars
            .iter()
            .filter(|b| !record::meets(v[&b.value], b.max, b.min))
            .map(|b| format!("{} = {}", b.id, v[&b.value]))
            .collect();
        if missed.is_empty() {
            passing.push(k);
        } else {
            misses.push(format!("run {}: {}", k + 1, missed.join(", ")));
        }
    }
    let state = if passing.len() * 3 >= RUNS * 2 {
        State::Passed
    } else {
        State::Failed {
            reason: format!(
                "{} of {} runs meet every bar together; {}",
                passing.len(),
                RUNS,
                misses.join("; ")
            ),
        }
    };
    Verdict { state, passing, medians }
}

/// The record of a row: its verdict on the truth and tier 2R bars together, with the verdicts
/// on each set apart in the values (`passing_runs_truth`, `passing_runs_tier2r`), the median
/// and each run's values.
pub fn row_record(
    row: &Row,
    fixture_hash: Option<String>,
    runs: &[RunValues],
    run_folders: Vec<String>,
    truth: &[Bar],
    tier2r: &[Bar],
) -> Record {
    let all: Vec<Bar> = truth.iter().chain(tier2r).cloned().collect();
    let joint = verdict(runs, &all);
    let mut values: BTreeMap<String, f64> =
        joint.medians.iter().map(|(k, v)| (format!("median_{k}"), *v)).collect();
    for (k, r) in runs.iter().enumerate() {
        if let RunValues::Values(v) = r {
            values.extend(v.iter().map(|(name, x)| (format!("run{}_{name}", k + 1), *x)));
        }
    }
    values.insert("passing_runs".into(), joint.passing.len() as f64);
    values.insert("passing_runs_truth".into(), verdict(runs, truth).passing.len() as f64);
    values.insert("passing_runs_tier2r".into(), verdict(runs, tier2r).passing.len() as f64);
    Record {
        check: format!("tier2r:{}", row.id),
        fixture: row.fixture.clone(),
        stage: row.stage.clone(),
        state: joint.state,
        values,
        thresholds: all.iter().map(|b| (b.id.clone(), b.threshold())).collect(),
        fixture_hash,
        truth_provenance: None,
        used_for_tuning: Some(false),
        evaluator: crate::EVALUATOR_VERSION.into(),
        profile: Some(row.profile.clone()),
        runs: run_folders,
    }
}

/// The options of a tier 2R suite run.
#[derive(Clone, Debug)]
pub struct SuiteOptions {
    pub repo: PathBuf,
    pub out: PathBuf,
    /// Only the rows of this stage (`c03`).
    pub stage: String,
    /// The `--gpu` setting of the runs; `None`: the product's default.
    pub gpu: Option<String>,
}

/// Runs the rows of a stage: per row, the frozen reference numbers checked against the pinned
/// artifacts, then three cold runs of the row's profile (C1 to the row's stage), each measured
/// and judged with the others. Writes `results.json` and `report.md` to `out`.
pub fn run_suite(options: &SuiteOptions) -> Result<Vec<Record>, String> {
    let table = load(&options.repo)?;
    let root = reference_root(&options.repo, &table.folder);
    let mut records = Vec::new();
    for row in table.rows.iter().filter(|r| r.stage == options.stage) {
        let record = run_row(options, &root, &table, row);
        eprintln!("tier2r {}: {}", row.id, record.state.label());
        records.push(record);
    }
    record::write(&options.out, "Tier 2R", &records).map_err(|e| e.to_string())?;
    Ok(records)
}

fn not_run_record(row: &Row, reason: String) -> Record {
    let mut r = row_record(row, None, &[], Vec::new(), &[], &[]);
    r.state = State::NotRun { reason };
    r
}

/// The kind of the last step that a row's runs compute, by its stage.
fn last_kind(stage: &str) -> Option<&'static str> {
    match stage {
        "c03" => Some("orient"),
        "c05" => Some("depth"),
        "c06" => Some("dense_cloud"),
        "c08" => Some("mesh"),
        _ => None,
    }
}

fn run_row(options: &SuiteOptions, root: &Path, table: &Table, row: &Row) -> Record {
    let Some(case) = cases::MEASURE_CASES.iter().find(|c| c.id == row.case) else {
        return not_run_record(row, format!("no measure case {}", row.case));
    };
    if row.state != RowState::Frozen {
        let missing = row.missing.join("; ");
        return not_run_record(row, format!("no frozen reference values ({:?}): {missing}", row.state));
    }
    if let Some(m) = row.measures.iter().find(|m| m.reference.is_none() || m.margin.is_none()) {
        return not_run_record(row, format!("{}: no frozen reference value and margin", m.value));
    }
    let manifest = match manifest::load_named(&options.repo, &row.fixture) {
        Ok(m) => m,
        Err(e) => return not_run_record(row, e.to_string()),
    };
    let fixture = match Fixture::open(&manifest, &options.repo) {
        Ok(f) => f,
        Err(e) => {
            let mut r = not_run_record(row, e.to_string());
            r.state = e.state();
            return r;
        }
    };
    match compute_reference(table, row, &fixture, root) {
        Ok(computed) => {
            let changed = stale(row, &computed);
            if !changed.is_empty() {
                return not_run_record(
                    row,
                    format!(
                        "stale reference numbers (compute and freeze them again): {}",
                        changed.join("; ")
                    ),
                );
            }
        }
        Err(ArtifactError::Absent(e)) => {
            return not_run_record(row, format!("reference artifact not here: {e}"));
        }
        Err(ArtifactError::Changed(e)) => return not_run_record(row, format!("reference artifact: {e}")),
    }
    let params = if row.profile == manifest::DEFAULT_PROFILE {
        None
    } else {
        match manifest.profiles.iter().find(|p| p.name == row.profile) {
            Some(p) => Some(&p.steps),
            None => return not_run_record(row, format!("{} has no profile {}", row.fixture, row.profile)),
        }
    };
    let Some(last) = last_kind(&row.stage) else {
        return not_run_record(row, format!("no tier 2R runner for stage {}", row.stage));
    };
    let input = fixture.pipeline_input();
    let mut runs = Vec::new();
    let mut folders = Vec::new();
    for k in 1..=RUNS {
        let work = options.out.join("runs").join(&row.id).join(format!("run{k}"));
        let start = std::time::Instant::now();
        let graph = crate::nightly::GraphOptions {
            last_kind: Some(last),
            params,
            masks: input.mask_import(),
            camera_model: input.camera_model.as_deref(),
            gpu: options.gpu.as_deref(),
        };
        // A failed job reaches the measure, which fails it with the job's reasons.
        let run = crate::nightly::run_graph_ended(&options.repo, &input.photos, &work, &graph);
        let measured = match &run {
            Ok(r) => case.measure.map_or(Measured::NotRun("no measure".into()), |m| {
                m(&CaseInput { fixture: &fixture, run: Some(r) })
            }),
            Err(e) => Measured::Failed(format!("the run failed: {e}")),
        };
        eprintln!("tier2r {} run {k}: {:.0} s", row.id, start.elapsed().as_secs_f64());
        let mut values = RunValues::from(measured);
        if let (RunValues::Values(v), Ok(r)) = (&mut values, &run) {
            v.insert("run_seconds".into(), r.seconds);
        }
        runs.push(values);
        folders.push(work.display().to_string());
    }
    let truth = truth_bars(&row.case, &row.profile, &manifest.thresholds, case.rules);
    let tier2r: Vec<Bar> = row.measures.iter().filter_map(|m| m.bar(row)).collect();
    row_record(row, Some(fixture.hash().into()), &runs, folders, &truth, &tier2r)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    fn bar(value: &str, max: f64) -> Bar {
        Bar { id: value.into(), value: value.into(), max: Some(max), min: None, source: "t".into() }
    }

    fn run(centre: f64, share: f64) -> RunValues {
        RunValues::Values(BTreeMap::from([("centre_rms".to_string(), centre), ("share".to_string(), share)]))
    }

    /// The verdict rules: two of three runs meeting every bar together pass, two different
    /// passing subsets never do; one failed reconstruction fails the row; a finished run with no
    /// required value fails it; work that did not run is not run.
    #[test]
    fn two_of_three_runs_meet_every_bar_together() {
        let share =
            Bar { id: "share".into(), value: "share".into(), max: None, min: Some(0.98), source: "t".into() };
        let bars = [bar("centre_rms", 0.01), share];
        let v = verdict(&[run(0.005, 1.0), run(0.02, 1.0), run(0.009, 0.99)], &bars);
        assert_eq!((v.state, v.passing), (State::Passed, vec![0, 2]));
        assert_eq!(v.medians["centre_rms"], 0.009);

        // Each bar holds in two runs, but only one run holds both: failed.
        let split = verdict(&[run(0.005, 0.9), run(0.02, 1.0), run(0.009, 1.0)], &bars);
        assert!(matches!(split.state, State::Failed { .. }) && split.passing == [2], "{split:?}");

        let crashed = verdict(
            &[run(0.005, 1.0), RunValues::Failed("no reconstruction".into()), run(0.005, 1.0)],
            &bars,
        );
        assert!(
            matches!(&crashed.state, State::Failed { reason } if reason.contains("run 2")),
            "{crashed:?}"
        );

        let silent = RunValues::Values(BTreeMap::from([("share".to_string(), 1.0)]));
        let undefined = verdict(&[run(0.005, 1.0), silent, run(0.005, 1.0)], &bars);
        assert!(
            matches!(&undefined.state, State::Failed { reason } if reason.contains("gives no centre_rms"))
        );

        let absent =
            verdict(&[run(0.005, 1.0), RunValues::NotRun("over budget".into()), run(0.005, 1.0)], &bars);
        assert!(matches!(absent.state, State::NotRun { .. }));
        assert!(matches!(verdict(&[run(0.005, 1.0), run(0.005, 1.0)], &bars).state, State::NotRun { .. }));
    }

    /// The margin is the adverse spread of the repeats; with no repeat beside the one run it is 0.
    #[test]
    fn margin_is_the_adverse_spread_and_zero_with_no_repeat() {
        assert_eq!(reference_and_margin(&[0.2], Better::Lower), Some((0.2, 0.0)));
        assert_eq!(reference_and_margin(&[0.9], Better::Higher), Some((0.9, 0.0)));
        let (r, m) = reference_and_margin(&[1.0, 4.0, 2.0], Better::Lower).unwrap();
        assert_eq!((r, m), (2.0, 2.0));
        let (r, m) = reference_and_margin(&[1.0, 4.0, 2.0], Better::Higher).unwrap();
        assert_eq!((r, m), (2.0, 1.0));
        assert_eq!(reference_and_margin(&[], Better::Lower), None);
    }

    /// A reference value read from a tiny stored chunk equals the hand value: four truth cameras
    /// looking at the origin from different sides, the stored chunk the same cameras under a
    /// similarity (scale 2, a quarter turn, a shift) with one camera not aligned and f 0.1 %
    /// long. Hand values: three of four oriented, no centre or rotation error, |Δf|/f = 0.001.
    /// A wrong reading of the stored transform (rows for columns) would leave rotation errors.
    #[test]
    fn reference_value_from_a_tiny_chunk_equals_the_hand_value() {
        use nalgebra::{Rotation3, UnitQuaternion, Vector3};
        use parallaxcraft_types::Pose;

        let lens = |f: f64| Lens {
            model: Model::Frame,
            terms: [f, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            width: 40,
            height: 30,
        };
        let labels = ["a", "b", "c", "d"];
        let centres = [
            Vector3::new(5.0, 0.0, 1.0),
            Vector3::new(0.0, 5.0, 2.0),
            Vector3::new(-5.0, 0.5, 1.5),
            Vector3::new(0.3, -5.0, 1.0),
        ];
        // Each camera's z axis looks at the origin; y roughly down.
        let look = |c: &Vector3<f64>| {
            let z = (-c).normalize();
            let x = z.cross(&Vector3::z()).normalize();
            let y = z.cross(&x);
            Rotation3::from_basis_unchecked(&[x, y, z]) // camera to world
        };
        let truth: BTreeMap<String, orientation::TruthPose> = labels
            .iter()
            .zip(&centres)
            .map(|(l, c)| {
                let pose = Pose::from_centre(UnitQuaternion::from_rotation_matrix(&look(c).inverse()), c);
                (l.to_string(), orientation::TruthPose { pose, lens: lens(100.0) })
            })
            .collect();
        // The stored chunk: internal = (world − shift) rotated a quarter turn about z, × 2.
        let turn = Rotation3::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2);
        let shift = Vector3::new(1.0, -2.0, 0.5);
        let mut cameras = String::new();
        for (i, (l, c)) in labels.iter().zip(&centres).enumerate() {
            if *l == "d" {
                cameras.push_str(&format!(r#"<camera id="{i}" sensor_id="0" label="{l}"/>"#));
                continue;
            }
            let r = turn * look(c); // camera to internal
            let p = turn * (c - shift) * 2.0;
            let m = r.matrix();
            cameras.push_str(&format!(
                r#"<camera id="{i}" sensor_id="0" label="{l}"><transform>{} {} {} {} {} {} {} {} {} {} {} {} 0 0 0 1</transform></camera>"#,
                m[(0, 0)], m[(0, 1)], m[(0, 2)], p.x, m[(1, 0)], m[(1, 1)], m[(1, 2)], p.y, m[(2, 0)], m[(2, 1)], m[(2, 2)], p.z
            ));
        }
        let xml = format!(
            r#"<document><chunk label="c"><sensors><sensor id="0" type="frame"><resolution width="40" height="30"/>
            <calibration type="frame" class="adjusted"><resolution width="40" height="30"/><f>100.1</f></calibration>
            </sensor></sensors><cameras>{cameras}</cameras></chunk></document>"#
        );
        let chunk = craft_psx::parse_chunk(xml.as_bytes()).unwrap();
        let result = chunk_components(&chunk).unwrap();
        let expected = vec![labels.iter().map(|l| l.to_string()).collect::<Vec<_>>()];
        let alignment = manifest::AlignmentSpec {
            datum: manifest::Datum::Free,
            fit: manifest::FitFamily::Similarity,
            anchors: vec!["a".into()],
            conditioning_limit: 1e-3,
            min_cameras: 3,
        };
        let input = orientation::Input {
            truth: &truth,
            expected: &expected,
            alignment: &alignment,
            tie: Default::default(),
            result: &result,
            heldout: &[],
            focal_observable: true,
            unobservable_terms: &[],
        };
        let v = orientation::measure(&input).unwrap().values;
        assert_eq!(v["oriented_share"], 0.75);
        assert_eq!(v["missing"], 1.0);
        assert!(v["centre_max"] < 1e-9 && v["rotation_max_deg"] < 1e-9, "{v:?}");
        assert!((v["fit_scale"] - 0.5).abs() < 1e-12, "{v:?}");
        assert!((v["focal_error"] - 0.001).abs() < 1e-12 && (v["focal_bias"] - 0.001).abs() < 1e-12, "{v:?}");
    }
}
