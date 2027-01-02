//! The M1 form of the C3 gate (plans/fv/sparse.md, `synthetic_scenes_meet_orientation_targets`;
//! plans/fv/evaluation.md §8.4 "Proposed targets", Synthetic sets, Calibration and Hard cases)
//! and its development study (M1-11).
//!
//! Each scene is generated, run through C1 to C3 by the release CLI (the pipeline file of the
//! nightly run, cut after the orient step), and measured by the orientation and camera-model
//! cases of `parallaxcraft-eval`. Each scene runs at the detection size it is meant for
//! ([`profile`]: `full`, or `2x` for four of them) with the shipped defaults for the rest.
//!
//! - **Development study** (`dev-*` scenes: other seeds, role development): the values are
//!   reported, never judged; [`propose`] turns them into per-family thresholds.
//! - **Gate** (the acceptance scenes): judged by the thresholds of [`THRESHOLDS_FILE`], which
//!   are committed before the acceptance runs and are never set from them.
//!
//! The M4 form ([`Stage::Dense`], M4-09, pxc-wk92) runs the scenes that have analytic dense truth
//! ([`crate::dense_truth`]: boxes on the ground plane) through C1 to C6 and measures them by the
//! depth and dense cloud cases; its study proposes their per-family limits ([`propose_dense`]),
//! frozen in the same file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use parallaxcraft_eval::accuracy;
use parallaxcraft_eval::cases::MEASURE_CASES;
use parallaxcraft_eval::fixture::Fixture;
use parallaxcraft_eval::manifest::{Profile, Threshold, threshold_id};
use parallaxcraft_eval::nightly::{GraphOptions, run_graph_ended};
use parallaxcraft_eval::record::{self, Record};
use serde::{Deserialize, Serialize};

use crate::{Role, SceneSpec, catalog, generate};

/// The frozen per-family thresholds, relative to the repository root (not in the manifest
/// folder: those are fixture manifests).
pub const THRESHOLDS_FILE: &str = "tests/fixtures/synth/thresholds.toml";

/// The measure cases of the gate.
pub const CASES: [&str; 2] = ["orientation", "camera_model"];

/// The measure cases of the M4 form.
pub const DENSE_CASES: [&str; 2] = ["depth", "dense_cloud"];

/// What a run of the gate measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// C1 to C3, the orientation and camera-model cases (M1-11).
    Orientation,
    /// C1 to C6 on the scenes with analytic dense truth, the depth and cloud cases (M4-09).
    Dense,
}

/// The frozen thresholds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    pub schema: u32,
    /// When and from what the numbers were frozen.
    pub frozen: String,
    #[serde(default)]
    pub notes: Vec<String>,
    /// Per family (the scene name without `dev-`): threshold ids as in a fixture manifest
    /// (`<case>.<value>`, `<case>@<profile>.<value>`).
    pub family: BTreeMap<String, BTreeMap<String, Threshold>>,
}

/// Reads [`THRESHOLDS_FILE`].
pub fn load_thresholds(repo: &Path) -> Result<Thresholds, String> {
    let text =
        std::fs::read_to_string(repo.join(THRESHOLDS_FILE)).map_err(|e| format!("{THRESHOLDS_FILE}: {e}"))?;
    let t: Thresholds = toml::from_str(&text).map_err(|e| format!("{THRESHOLDS_FILE}: {e}"))?;
    if t.schema != 1 {
        return Err(format!("{THRESHOLDS_FILE}: schema {}", t.schema));
    }
    Ok(t)
}

/// The family of a scene: its name without the `dev-` of a development copy.
pub fn family(name: &str) -> &str {
    name.strip_prefix("dev-").unwrap_or(name)
}

/// The scenes of a run: the acceptance catalog, or its development copies.
pub fn scenes(development: bool, only: &[String]) -> Vec<SceneSpec> {
    let all = if development { catalog::development() } else { catalog::catalog() };
    all.into_iter().filter(|s| only.is_empty() || only.iter().any(|o| s.name.contains(o.as_str()))).collect()
}

/// The detection size that a scene is meant for, with the reason. The photos have 0.1 to 0.3 MP,
/// and the shipped default `1/2` is chosen for photos of megapixels: at `1/2` a photo keeps a
/// median of 53 to 393 key points (the fisheye scenes 7 to 12) against 379 to 2,162 at `full`
/// (139 to 216), so most pairs have too few right matches to verify, and an expected refusal
/// passes only because nothing matches. The scenes that are still short of right matches at
/// `full` run at `2x`, the size for small images (sparse §5.2).
///
/// Chosen on the development scenes (pxc-5d7v), never on the acceptance scenes; the reasons
/// give their numbers. A "good pair" has at least 15 right candidate matches.
fn detection_size(family: &str) -> (&'static str, &'static str) {
    match family {
        "corridor" => {
            ("2x", "neighbours along the tube overlap little: 27 good pairs at full size, 45 at 2x")
        }
        "hard-weak-link" => ("2x", "one photo of 18 stays out at full size (64 good pairs), none at 2x (70)"),
        "fisheye-ring" => ("2x", "few pixels per degree: 12 of 91 good pairs at full size, 88 at 2x"),
        "fisheye-full-field" => ("2x", "few pixels per degree: 10 of 45 good pairs at full size, 20 at 2x"),
        f if f.starts_with("lens-") => {
            ("full", "detection at full size: the calibration target of plans/fv/evaluation.md §8.4")
        }
        _ => ("full", "photos of 0.1 to 0.3 MP: the default 1/2 is chosen for photos of megapixels"),
    }
}

/// The profile of a scene: the detection size it is meant for ([`detection_size`]); every other
/// setting is the shipped default. The profile has the name of the size, so a run is judged only
/// by thresholds studied at that size.
pub fn profile(spec: &SceneSpec) -> Profile {
    let (size, reason) = detection_size(family(&spec.name));
    Profile {
        name: size.into(),
        note: reason.into(),
        steps: BTreeMap::from([(
            "match".to_string(),
            toml::Table::from_iter([("size".to_string(), size.into())]),
        )]),
    }
}

/// The profile name of the frame-model run of a fisheye scene ([`variants`]): its size, then
/// this.
pub const FRAME_SUFFIX: &str = "-frame";

/// One run of a scene: its profile and the camera model the user sets (the fixture's sensor
/// setup; `None`: the model ingest gives, the frame model).
#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    pub profile: Profile,
    pub camera_model: Option<String>,
    /// The model of the run does not project the lens: C3 must say so
    /// ([`parallaxcraft_eval::manifest::Outcome::UnfitModel`]).
    pub unfit: bool,
}

/// The runs of a scene at a stage. A scene whose fixture states a sensor setup (the fisheye
/// lenses: the user sets the fisheye model) runs with it, and again with the frame model under
/// the profile `<size>-frame`: `lens-wide-fisheye` inside the valid region that its fixture fixes
/// (plans/fv/evaluation.md §8.4 Calibration), judged as a reconstruction; the circular fisheyes,
/// which the frame model cannot project, judged by whether C3 says so (pxc-ihf6). The M4 form
/// runs the frame model only: its limits were studied on that run.
pub fn variants(spec: &SceneSpec, stated_model: Option<&str>, stage: Stage) -> Vec<Variant> {
    let base = profile(spec);
    let frame = |profile: Profile, unfit| Variant { profile, camera_model: None, unfit };
    match (stage, stated_model) {
        (Stage::Orientation, Some(model)) => {
            let name = format!("{}{FRAME_SUFFIX}", base.name);
            let note = format!("{}; the frame model, not the stated sensor setup", base.note);
            let stated =
                Variant { profile: base.clone(), camera_model: Some(model.to_string()), unfit: false };
            let unfit = family(&spec.name) != "lens-wide-fisheye";
            vec![stated, frame(Profile { name, note, ..base }, unfit)]
        }
        _ => vec![frame(base, false)],
    }
}

/// The options of a run.
#[derive(Clone, Debug)]
pub struct Options {
    pub repo: PathBuf,
    /// Scenes, runs, `results.json` and `report.md`.
    pub out: PathBuf,
    pub development: bool,
    /// Only the scenes whose names contain one of these (all when none).
    pub only: Vec<String>,
    /// The `--gpu` setting of the runs; `None`: the product's default.
    pub gpu: Option<String>,
    pub stage: Stage,
}

/// What a scene's fixture states before any run, which decides the thresholds that apply to its
/// family (a threshold on a value the measure does not define for the family fails).
#[derive(Clone, Debug, PartialEq)]
pub struct Facts {
    /// The profile of the family's runs ([`profile`]).
    pub profile: String,
    /// The stated outcome is a refusal.
    pub refusal: bool,
    /// The run's camera model does not project the lens ([`Variant::unfit`]).
    pub unfit_model: bool,
    /// f is observable (not among the stated unobservable terms).
    pub focal_observable: bool,
    /// The fixture has held-out observations.
    pub heldout: bool,
    /// The fixture has camera-model rules.
    pub camera_model: bool,
    /// The true lens is of the model family that the run estimates (its sensor setup's model;
    /// frame with none), so the f and distortion-field bars apply (plans/fv/evaluation.md §8.4
    /// Calibration; the measures compare them only within one family).
    pub same_model_family: bool,
}

/// The records of a run and the facts of its families.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub records: Vec<Record>,
    /// Per family ([`family`]): one per run of the family's scene ([`variants`]).
    pub facts: BTreeMap<String, Vec<Facts>>,
}

/// Generates each scene, runs it through C1 to C3 and measures it. With `thresholds`, each
/// family is judged by its own; without, the values are reported.
pub fn run(options: &Options, thresholds: Option<&Thresholds>) -> Result<Outcome, String> {
    let title = match (options.stage, options.development) {
        (Stage::Orientation, true) => "M1 development study",
        (Stage::Orientation, false) => "M1 gate (C3)",
        (Stage::Dense, true) => "M4 development study",
        (Stage::Dense, false) => "M4 gate (C5, C6)",
    };
    let mut out = Outcome::default();
    for spec in scenes(options.development, &options.only) {
        let dense = || catalog::build(&spec).ok().and_then(|b| crate::dense_truth(&b.scene, &b.shots));
        if options.stage == Stage::Dense && dense().is_none() {
            continue;
        }
        if spec.role == Role::Development && thresholds.is_some() {
            return Err(format!("{}: a development scene is never judged", spec.name));
        }
        let start = std::time::Instant::now();
        let (records, facts) = run_scene(options, &spec, thresholds)?;
        out.records.extend(records);
        out.facts.insert(family(&spec.name).to_string(), facts);
        eprintln!("{} {}: {:.0} s", title, spec.name, start.elapsed().as_secs_f64());
        record::write(&options.out, title, &out.records).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

fn run_scene(
    options: &Options,
    spec: &SceneSpec,
    thresholds: Option<&Thresholds>,
) -> Result<(Vec<Record>, Vec<Facts>), String> {
    let dir = options.out.join("scenes").join(&spec.name);
    let generated = generate(spec, &dir).map_err(|e| format!("{}: {e}", spec.name))?;
    let root = dir.to_str().ok_or("the output path is not UTF-8")?;
    let stated = generated.fixture(&spec.name, root);
    let (mut out, mut all_facts) = (Vec::new(), Vec::new());
    for variant in variants(spec, stated.input.camera_model.as_deref(), options.stage) {
        let mut manifest = stated.clone();
        manifest.input.camera_model = variant.camera_model.clone();
        let profile = variant.profile;
        let profile_name = profile.name.clone();
        let mut rules = manifest.orientation.clone().unwrap_or_default();
        let refusal = rules.outcome == parallaxcraft_eval::manifest::Outcome::Refusal;
        // A scene that no camera model orients is refused, whatever its lens.
        let unfit_model = variant.unfit && !refusal;
        if unfit_model {
            rules.outcome = parallaxcraft_eval::manifest::Outcome::UnfitModel;
            manifest.orientation = Some(rules.clone());
        }
        let run_model = match variant.camera_model.as_deref() {
            Some("fisheye") => parallaxcraft_types::sensor::CameraModelKind::Fisheye,
            Some("frame") | None => parallaxcraft_types::sensor::CameraModelKind::Frame,
            Some(other) => return Err(format!("{}: no camera model {other:?}", spec.name)),
        };
        let facts = Facts {
            profile: profile_name.clone(),
            refusal,
            unfit_model,
            focal_observable: !rules.unobservable_terms.iter().any(|t| t == "f"),
            heldout: rules.heldout.is_some(),
            camera_model: manifest.camera_model.is_some(),
            same_model_family: spec.lens.model == run_model,
        };
        manifest.profiles = vec![profile.clone()];
        if let Some(t) = thresholds {
            manifest.thresholds = t
                .family
                .get(family(&spec.name))
                .cloned()
                .ok_or_else(|| format!("{THRESHOLDS_FILE} has no family {}", family(&spec.name)))?;
        }
        // The manifest root is absolute: the repository folder is not joined to it.
        let fixture = Fixture::open(&manifest, Path::new("/"));
        let run = match &fixture {
            Ok(f) => {
                let input = f.pipeline_input();
                let graph = GraphOptions {
                    last_kind: Some(match options.stage {
                        Stage::Orientation => "orient",
                        Stage::Dense => "dense_cloud",
                    }),
                    params: Some(&profile.steps),
                    masks: input.mask_import(),
                    gpu: options.gpu.as_deref(),
                    camera_model: input.camera_model.as_deref(),
                };
                // The frame run of a scene with a stated sensor setup has a folder of its own.
                let frame_run = variant.camera_model.is_none() && stated.input.camera_model.is_some();
                let run_name =
                    if frame_run { format!("{}{FRAME_SUFFIX}", spec.name) } else { spec.name.clone() };
                let work = options.out.join("runs").join(run_name);
                // A failed job is kept: the measures judge it (an expected refusal passes).
                Some(run_graph_ended(&options.repo, &input.photos, &work, &graph))
            }
            Err(_) => None,
        };
        let cases: &[&str] = match options.stage {
            // A calibration of a model that does not project the lens has nothing to compare.
            Stage::Orientation if unfit_model => &CASES[..1],
            Stage::Orientation => &CASES,
            Stage::Dense => &DENSE_CASES,
        };
        for case in MEASURE_CASES.iter().filter(|c| cases.contains(&c.id)) {
            let mut r = accuracy::evaluate_in(
                case,
                &spec.name,
                &profile_name,
                Some(&fixture),
                run.as_ref().map(|r| r.as_ref()),
            );
            if let Some(Ok(run)) = &run {
                r.values.insert("run_seconds".into(), run.seconds);
            }
            out.push(r);
        }
        all_facts.push(facts);
    }
    Ok((out, all_facts))
}

/// Each run of each family, by family.
fn runs_of(facts: &BTreeMap<String, Vec<Facts>>) -> impl Iterator<Item = (&String, &Facts)> {
    facts.iter().flat_map(|(fam, runs)| runs.iter().map(move |f| (fam, f)))
}

/// A family in a note: with its profile when the family has more than one run.
fn run_label(fam: &str, f: &Facts, facts: &BTreeMap<String, Vec<Facts>>) -> String {
    if facts.get(fam).is_some_and(|runs| runs.len() > 1) {
        format!("{fam}@{}", f.profile)
    } else {
        fam.into()
    }
}

/// The development record of a case for a family's run: its check and its profile.
fn study_record<'a>(records: &'a [Record], case: &str, fam: &str, profile: &str) -> Option<&'a Record> {
    let check = format!("{case}@dev-{fam}");
    let profile = (profile != parallaxcraft_eval::manifest::DEFAULT_PROFILE).then_some(profile);
    records.iter().find(|r| r.check == check && r.profile.as_deref() == profile)
}

/// The tolerances that the plan leaves to the development study, by case, with their floors.
const STUDY_TOLERANCES: [(&str, &str, f64); 6] = [
    ("orientation", "centre_median", 1e-6),
    ("orientation", "centre_p95", 1e-6),
    ("orientation", "rotation_median_deg", 1e-4),
    ("orientation", "rotation_p95_deg", 1e-4),
    ("camera_model", "projection_rms_px", 0.01),
    ("camera_model", "projection_p95_px", 0.01),
];

/// The families whose held-out bar the development study sets, not the fixed 1 px of
/// plans/fv/evaluation.md §8.4: in the corridor C1 finds the same wall points too rarely over the
/// long forward steps for any C3 method to reach 1 px (owner decision on pxc-d5kg, 2026-12-16).
const HELDOUT_FROM_STUDY: [&str; 1] = ["corridor"];

/// The thresholds that a development study proposes, per family, for the acceptance runs, and a
/// note for each tolerance that it could not set:
///
/// - the fixed targets of plans/fv/evaluation.md §8.4, by what the family's fixture states
///   ([`Facts`]), whatever its development run gave: oriented share 98 %, held-out median 1 px
///   with 95 % coverage (with held-out observations), focal length 0.2 % (where f is
///   observable); for the lens cases f 0.1 %, principal point 1 px, distortion field 0.3 px;
///   the f and field bars only where the true lens is of the estimated model family; for an
///   expected refusal no reconstruction with translation;
/// - the tolerances that the plan leaves to the study (centre and rotation median and 95th
///   percentile; total projection error RMS and 95th percentile where a complete calibration is
///   expected; the held-out median of [`HELDOUT_FROM_STUDY`]): twice the development value,
///   rounded up to two significant digits, never below a floor (1e-6 scene units, 1e-4°,
///   0.01 px; 1 px for the held-out median, the §8.4 target) so that an exact development result
///   does not make a zero bar.
///
/// A family whose development run gave no value for a tolerance gets none: an unset threshold
/// is never a pass, so the family cannot pass until a development study sets it.
pub fn propose(
    records: &[Record],
    facts: &BTreeMap<String, Vec<Facts>>,
) -> (BTreeMap<String, BTreeMap<String, Threshold>>, Vec<String>) {
    let fixed = |source: &str| format!("plans/fv/evaluation.md §8.4 Proposed targets, {source}");
    let mut out: BTreeMap<String, BTreeMap<String, Threshold>> = BTreeMap::new();
    let mut notes = Vec::new();
    for (fam, f) in runs_of(facts) {
        let label = run_label(fam, f, facts);
        let mut entry = BTreeMap::new();
        let mut put = |case: &str, name: &str, max: Option<f64>, min: Option<f64>, source: String| {
            entry.insert(threshold_id(case, &f.profile, name), Threshold { max, min, source });
        };
        if f.refusal {
            let source = fixed("Hard cases: the pure-rotation set gives no reconstruction with translation");
            put("orientation", "reconstructions_with_translation", Some(0.0), None, source);
            out.entry(fam.clone()).or_default().extend(entry);
            continue;
        }
        if f.unfit_model {
            let source = "plans/fv/sparse.md §5.1 Frame or fisheye for wide lenses: C3 says that the frame model \
                          does not project the lens";
            put("orientation", "unfit_model_stated", None, Some(1.0), source.into());
            out.entry(fam.clone()).or_default().extend(entry);
            continue;
        }
        let share = fixed("Synthetic sets: at least 98 % oriented in each expected component");
        put("orientation", "oriented_share_min", None, Some(0.98), share);
        // The measures compare f only within one model family (a fisheye f is not a frame f).
        let focal = f.focal_observable && f.same_model_family;
        if focal {
            let source = fixed("Synthetic sets: focal length within 0.2 % where observable");
            put("orientation", "focal_error", Some(0.002), None, source);
        }
        if f.heldout {
            if !HELDOUT_FROM_STUDY.contains(&fam.as_str()) {
                let median = fixed("Synthetic sets: held-out median below 1 px at the stated noise");
                put("orientation", "heldout_median_px", Some(1.0), None, median);
            }
            let coverage = fixed("Synthetic sets: with the observation coverage of the manifest");
            put("orientation", "heldout_coverage", None, Some(0.95), coverage);
        }
        // The projection limits apply to cases that expect a complete calibration: f is
        // observable there (the nadir plane holds it).
        let calibration = f.camera_model && f.focal_observable;
        if f.camera_model && fam.starts_with("lens-") {
            if focal {
                put("camera_model", "f_error", Some(0.001), None, fixed("Calibration: f within 0.1 %"));
            }
            let pp = fixed("Calibration: principal point within 1 px");
            put("camera_model", "principal_point_error_px", Some(1.0), None, pp);
            if f.same_model_family {
                let field = fixed("Calibration: distortion field within 0.3 px RMS");
                put("camera_model", "field_rms_px", Some(0.3), None, field);
            }
        }
        if calibration {
            let source = fixed("Calibration: the checks of plan §3.8 hold over the whole usable region");
            put("camera_model", "coverage_failures", Some(0.0), None, source);
        }
        let mut unset = Vec::new();
        let mut why = BTreeMap::new();
        let heldout = (f.heldout && HELDOUT_FROM_STUDY.contains(&fam.as_str())).then_some((
            "orientation",
            "heldout_median_px",
            1.0,
        ));
        for (case, name, floor) in STUDY_TOLERANCES.into_iter().chain(heldout) {
            if case == "camera_model" && !calibration {
                continue;
            }
            let record = study_record(records, case, fam, &f.profile);
            // Only a development record that ended reported sets a tolerance: a failed run, or
            // one that broke a rule of the measure, sets none.
            let value = record
                .filter(|r| r.state == record::State::Reported)
                .and_then(|r| r.values.get(name))
                .filter(|v| v.is_finite());
            match value {
                Some(v) => {
                    let bar = round_up_2sig((2.0 * v).max(floor));
                    let source = format!("M1 development study: twice dev-{fam} {v:.3e}, at least {floor:e}");
                    put(case, name, Some(bar), None, source);
                }
                None => {
                    unset.push(format!("{case}.{name}"));
                    let reason = match record.map(|r| &r.state) {
                        Some(record::State::Failed { reason }) => reason.clone(),
                        Some(record::State::NotRun { reason }) => format!("not run: {reason}"),
                        _ => "no value".into(),
                    };
                    why.insert(case, reason);
                }
            }
        }
        if !unset.is_empty() {
            let why: Vec<String> =
                why.into_iter().map(|(case, r)| format!("{case}@dev-{fam}: {r}")).collect();
            notes.push(format!("{label}: unset {} ({})", unset.join(", "), why.join("; ")));
        }
        out.entry(fam.clone()).or_default().extend(entry);
    }
    (out, notes)
}

/// The proposal of [`propose`] as the text of a thresholds file, to review and commit before
/// the acceptance runs.
pub fn proposal_text(records: &[Record], facts: &BTreeMap<String, Vec<Facts>>) -> Result<String, String> {
    let (family, notes) = propose(records, facts);
    let t = Thresholds {
        schema: 1,
        frozen: "proposed by the M1 development study: frozen when committed, before the acceptance runs"
            .into(),
        notes,
        family,
    };
    toml::to_string(&t).map_err(|e| e.to_string())
}

/// The limits of the depth and cloud cases that the M4 study leaves to the development scenes
/// (plans/fv/evaluation.md §8.4 Proposed targets, Depth maps and Dense), by case: the shares that
/// must stay high and the errors that must stay low.
const DENSE_SHARES: [(&str, &str); 3] =
    [("depth", "valid_share"), ("depth", "correct_share"), ("dense_cloud", "f_score")];
const DENSE_ERRORS: [(&str, &str, f64); 3] = [
    ("depth", "relative_error_median", 1e-5),
    ("depth", "relative_error_p90", 1e-5),
    ("depth", "false_share", 1e-3),
];

/// The depth and cloud limits that the M4 development study proposes per family (DECIDED,
/// pxc-wk92): a share at most two points below the development value (rounded down to whole
/// points); an error at most twice the development value, at least its floor, as the M1 study's
/// tolerances. A family whose development record did not end reported gets no limit and a note
/// (an unset limit is never a pass of its own); so does one whose development result is not a
/// reconstruction of the scene (fewer than half its known-surface samples correct, as a wrong
/// layout gives): a limit from it would pass anything.
pub fn propose_dense(
    records: &[Record],
    facts: &BTreeMap<String, Vec<Facts>>,
) -> (BTreeMap<String, BTreeMap<String, Threshold>>, Vec<String>) {
    let mut out: BTreeMap<String, BTreeMap<String, Threshold>> = BTreeMap::new();
    let mut notes = Vec::new();
    for (fam, f) in runs_of(facts) {
        let mut entry = BTreeMap::new();
        let value = |case: &str, name: &str| {
            study_record(records, case, fam, &f.profile)
                .filter(|r| r.state == record::State::Reported)
                .and_then(|r| r.values.get(name).copied())
                .filter(|v| v.is_finite())
        };
        let label = format!("dev-{fam}");
        let (limits, note) = dense_limits(&value, &label);
        for (case, name, t) in limits {
            entry.insert(threshold_id(case, &f.profile, name), t);
        }
        if let Some(note) = note {
            notes.push(format!("{}: {note}", run_label(fam, f, facts)));
        }
        out.entry(fam.clone()).or_default().extend(entry);
    }
    (out, notes)
}

/// The M4 limits of one development result (`value(case, name)`, `label` its scene): a share two
/// points below the development value (whole points), an error twice the development value with
/// its floor; none when the result is not a reconstruction (a depth correct share below 0.5).
/// The note names what stays unset, if anything.
pub fn dense_limits(
    value: &dyn Fn(&str, &str) -> Option<f64>,
    label: &str,
) -> (Vec<(&'static str, &'static str, Threshold)>, Option<String>) {
    if value("depth", "correct_share").is_some_and(|v| v < 0.5) {
        let note = "M4 limits unset: the development result is not a reconstruction of the scene (depth correct share below 0.5)";
        return (Vec::new(), Some(note.into()));
    }
    let (mut limits, mut unset) = (Vec::new(), Vec::new());
    for (case, name) in DENSE_SHARES {
        match value(case, name) {
            Some(v) => {
                let bar = ((v - 0.02) * 100.0).floor().max(0.0) / 100.0;
                let source = format!("M4 development study: {label} {v:.4}, less two points");
                limits.push((case, name, Threshold { max: None, min: Some(bar), source }));
            }
            None => unset.push(format!("{case}.{name}")),
        }
    }
    for (case, name, floor) in DENSE_ERRORS {
        match value(case, name) {
            Some(v) => {
                let bar = round_up_2sig((2.0 * v).max(floor));
                let source = format!("M4 development study: twice {label} {v:.3e}, at least {floor:e}");
                limits.push((case, name, Threshold { max: Some(bar), min: None, source }));
            }
            None => unset.push(format!("{case}.{name}")),
        }
    }
    (limits, (!unset.is_empty()).then(|| format!("M4 unset {}", unset.join(", "))))
}

/// The frozen thresholds of `repo` with the proposal of [`propose_dense`] merged into each
/// family, as the text of the thresholds file, to review and commit before the M4 acceptance runs.
pub fn dense_proposal_text(
    repo: &Path,
    records: &[Record],
    facts: &BTreeMap<String, Vec<Facts>>,
) -> Result<String, String> {
    let mut t = load_thresholds(repo)?;
    let (family, notes) = propose_dense(records, facts);
    for (fam, entry) in family {
        t.family.entry(fam).or_default().extend(entry);
    }
    t.notes.extend(notes);
    t.frozen
        .push_str(" M4 depth and cloud limits: proposed by the M4 development study, frozen when committed.");
    toml::to_string(&t).map_err(|e| e.to_string())
}

/// `x` rounded up to two significant digits, as the nearest double to that decimal (so that it
/// prints as written: 1.2, not 1.2000000000000002).
pub fn round_up_2sig(x: f64) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return x;
    }
    let exponent = x.log10().floor() as i32 - 1;
    let digits = (x / 10f64.powi(exponent)).ceil();
    format!("{digits}e{exponent}").parse().unwrap_or(x)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use parallaxcraft_eval::manifest::DEFAULT_PROFILE;

    use super::*;

    /// The proposal follows what each fixture states, not what its development run happened to
    /// give: the fixed targets for a family whose run failed, no focal bar where f is not
    /// observable, no field bar across model families, only the refusal bar for a refusal, the
    /// study tolerances from the development values (rounded to clean decimals), and a note for
    /// each tolerance it could not set. Catches the first study's proposal, which left the
    /// failed families with no bar at all.
    #[test]
    fn proposal_follows_the_stated_facts() {
        let facts = |refusal, focal_observable, camera_model, same_model_family| Facts {
            profile: DEFAULT_PROFILE.into(),
            refusal,
            unfit_model: false,
            focal_observable,
            heldout: true,
            camera_model,
            same_model_family,
        };
        let all = BTreeMap::from([
            ("plane".to_string(), vec![facts(false, true, true, true)]),
            ("hard-pure-rotation".to_string(), vec![facts(true, true, true, true)]),
            ("hard-plane-nadir".to_string(), vec![facts(false, false, true, true)]),
            ("corridor".to_string(), vec![facts(false, true, false, true)]),
            (
                "fisheye-ring".to_string(),
                vec![Facts { unfit_model: true, ..facts(false, true, true, false) }],
            ),
            (
                "lens-wide-fisheye".to_string(),
                vec![
                    Facts { profile: "full".into(), ..facts(false, true, true, true) },
                    Facts { profile: "full-frame".into(), ..facts(false, true, true, false) },
                ],
            ),
        ]);
        let record = |check: &str, values: &[(&str, f64)], state| Record {
            check: check.into(),
            fixture: String::new(),
            stage: "c03".into(),
            state,
            values: values.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            thresholds: BTreeMap::new(),
            fixture_hash: None,
            truth_provenance: None,
            used_for_tuning: Some(true),
            evaluator: String::new(),
            profile: None,
            runs: Vec::new(),
        };
        let failed = record::State::Failed { reason: "the run failed: c03 no_valid_solution".into() };
        let records = [
            record(
                "orientation@dev-plane",
                &[("centre_median", 0.0123), ("rotation_p95_deg", 0.06)],
                record::State::Reported,
            ),
            record("camera_model@dev-plane", &[("projection_rms_px", 0.6)], record::State::Reported),
            record("orientation@dev-hard-plane-nadir", &[], failed.clone()),
            record("orientation@dev-corridor", &[("heldout_median_px", 2.041)], record::State::Reported),
            Record {
                profile: Some("full".into()),
                ..record(
                    "camera_model@dev-lens-wide-fisheye",
                    &[("projection_rms_px", 0.5)],
                    record::State::Reported,
                )
            },
            Record {
                profile: Some("full-frame".into()),
                ..record("camera_model@dev-lens-wide-fisheye", &[], failed)
            },
        ];
        let (family, notes) = propose(&records, &all);
        let bar = |fam: &str, id: &str| family[fam].get(id).map(|t| (t.max, t.min));

        assert_eq!(bar("plane", "orientation.centre_median"), Some((Some(0.025), None)));
        assert_eq!(bar("plane", "orientation.rotation_p95_deg"), Some((Some(0.12), None)));
        assert_eq!(bar("plane", "camera_model.projection_rms_px"), Some((Some(1.2), None)));
        assert_eq!(bar("plane", "orientation.focal_error"), Some((Some(0.002), None)));
        assert_eq!(bar("plane", "orientation.heldout_median_px"), Some((Some(1.0), None)));
        // The corridor's held-out bar is a study tolerance (pxc-d5kg), the others keep 1 px.
        assert_eq!(bar("corridor", "orientation.heldout_median_px"), Some((Some(4.1), None)));
        assert!(
            family["corridor"]["orientation.heldout_median_px"].source.starts_with("M1 development study")
        );

        let refusal: Vec<_> = family["hard-pure-rotation"].keys().collect();
        assert_eq!(refusal, ["orientation.reconstructions_with_translation"]);
        // A model that does not project the lens: only that C3 says so.
        let unfit: Vec<_> = family["fisheye-ring"].keys().collect();
        assert_eq!(unfit, ["orientation.unfit_model_stated"]);

        let nadir = &family["hard-plane-nadir"];
        assert_eq!(bar("hard-plane-nadir", "orientation.oriented_share_min"), Some((None, Some(0.98))));
        assert!(
            !nadir.contains_key("orientation.focal_error")
                && !nadir.keys().any(|k| k.starts_with("camera_model"))
        );
        let note = notes
            .iter()
            .find(|n| n.starts_with("hard-plane-nadir: unset orientation.centre_median"))
            .unwrap();
        assert!(note.contains("no_valid_solution"), "{note}");

        // The two runs of one family stay apart, each under its profile: the fisheye-model run
        // has the f and field bars and its own tolerance; across model families (the frame run
        // of the fisheye lens) the measures define neither f nor the distortion field, and its
        // failed development record sets no tolerance.
        let fisheye = &family["lens-wide-fisheye"];
        for id in
            ["camera_model@full.f_error", "camera_model@full.field_rms_px", "orientation@full.focal_error"]
        {
            assert!(fisheye.contains_key(id), "{id}");
        }
        assert_eq!(bar("lens-wide-fisheye", "camera_model@full.projection_rms_px"), Some((Some(1.0), None)));
        assert!(fisheye.contains_key("camera_model@full-frame.principal_point_error_px"));
        for id in [
            "camera_model@full-frame.f_error",
            "orientation@full-frame.focal_error",
            "camera_model@full-frame.field_rms_px",
            "camera_model@full-frame.projection_rms_px",
        ] {
            assert!(!fisheye.contains_key(id), "{id}");
        }
        assert!(notes.iter().any(|n| n.starts_with("lens-wide-fisheye@full-frame: unset")), "{notes:?}");
    }

    /// The M4 proposal: a share two points below the development value (whole points), an error
    /// twice the development value with its floor, under the family's profile; a family whose
    /// development result is not a reconstruction, or whose run failed, gets no limit and a note.
    #[test]
    fn dense_proposal_takes_two_points_and_twice_the_error() {
        let facts = |profile: &str| Facts {
            profile: profile.into(),
            refusal: false,
            unfit_model: false,
            focal_observable: true,
            heldout: true,
            camera_model: true,
            same_model_family: true,
        };
        let all = BTreeMap::from([
            ("object".to_string(), vec![facts(DEFAULT_PROFILE)]),
            ("hard-repeated".to_string(), vec![facts("full")]),
            ("lens-wide-frame".to_string(), vec![facts("full")]),
        ]);
        let record = |check: &str, values: &[(&str, f64)], state| Record {
            check: check.into(),
            fixture: String::new(),
            stage: "c05".into(),
            state,
            values: values.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            thresholds: BTreeMap::new(),
            fixture_hash: None,
            truth_provenance: None,
            used_for_tuning: Some(true),
            evaluator: String::new(),
            profile: None,
            runs: Vec::new(),
        };
        let reported = || record::State::Reported;
        let depth = [
            ("valid_share", 0.9647),
            ("correct_share", 0.9388),
            ("relative_error_median", 4.8e-4),
            ("relative_error_p90", 1.14e-3),
            ("false_share", 0.0),
        ];
        let records = [
            record("depth@dev-object", &depth, reported()),
            record("dense_cloud@dev-object", &[("f_score", 0.9941)], reported()),
            record("depth@dev-hard-repeated", &[("valid_share", 0.025), ("correct_share", 0.0)], reported()),
            record("depth@dev-lens-wide-frame", &[], record::State::Failed { reason: "c05".into() }),
        ]
        .map(|r| {
            // A record of a run at a named profile carries it, as the measures write it.
            let named = !r.check.ends_with("@dev-object");
            Record { profile: named.then(|| "full".into()), ..r }
        });
        let (out, notes) = propose_dense(&records, &all);
        let o = &out["object"];
        let min = |id: &str| o[id].min.unwrap();
        let max = |id: &str| o[id].max.unwrap();
        assert_eq!(
            (min("depth.valid_share"), min("depth.correct_share"), min("dense_cloud.f_score")),
            (0.94, 0.91, 0.97)
        );
        assert_eq!((max("depth.relative_error_median"), max("depth.relative_error_p90")), (9.6e-4, 2.3e-3));
        assert_eq!(max("depth.false_share"), 1e-3, "the floor of an exact development value");
        assert!(out["hard-repeated"].is_empty() && out["lens-wide-frame"].is_empty(), "{out:?}");
        assert!(
            notes.iter().any(|n| n.starts_with("hard-repeated"))
                && notes.iter().any(|n| n.starts_with("lens-wide-frame"))
        );
    }
}
