//! `cargo xtask scoreboard` (bead pxc-mvkw; plans/speed.md §S1 and §S6; D18): each function we
//! have against the reference run on `phone-28`, in time and in checked result, with a verdict
//! per row. The refine phase ends when every row is ahead (epic pxc-e7b).
//!
//! Two parts:
//!
//! - **Run** (`--run`, heavy: alone on the machine, `Swarm/jobs.py run --gpu --exclusive`): the
//!   `phone-28` workflow of `cargo xtask speed` with our defaults from a new project (cold: an
//!   empty scratch cache and result cache), through the CLI in release with `--gpu auto`, then
//!   with C2 matching at the reference run's detection size 1/4, like for like (bead pxc-l3ez;
//!   C5 stays at the reference's depth size 1/2). Only
//!   the GPU path is measured: the CPU path is the fallback of a node without a GPU, and the bar
//!   is with the GPU (owner, 2026-12-07). It writes `<out>/gpu/run.json`: the speed record of the run
//!   (`parallaxcraft_commands::speed`) and the values of the nightly `phone-28` product checks
//!   ([`parallaxcraft_eval::cases::PHONE28_CHECKS`]). A run file from another machine (the owner's
//!   Mac) is read with `--machine <label>=<run.json>`.
//! - **The second set** (`--checker`, heavy like `--run`; bead pxc-5vuf): the same workflow on
//!   `phone-42-checker`, written to `<out>/gpu-phone-42-checker/run.json` with the values of its
//!   board truth checks ([`parallaxcraft_eval::board`]). It has no reference run: its section
//!   shows our times and our errors against the board's known geometry, with no verdict.
//! - **Render** (always, cheap): reads the two reference runs (`fixtures/phone-28/reference-run/`:
//!   the times of both from their logs ([`read_times`]); the values from the first run alone: the
//!   summary line its script wrote at the end of its log, each depth map's valid share and the
//!   camera file's focal length) and the run files there are, and writes `docs/scoreboard.md`.
//!   Text below the line [`KEPT_MARK`] in the old document is kept: the notes by hand, such as the refine beads
//!   of the rows that are behind.
//!
//! The settings are the defaults, with two exceptions where our step has no default: the C5
//! depth map size is our default 1/2 written out, and the C9 face budget is the reference run's
//! 10,000,000 (the reference's decimation then removes nothing; ours does the same when the
//! surface is smaller). The reference run's settings are in `fixtures/phone-28/README.md`.
//!
//! The verdict is on the GPU path, our default on a node with a GPU. A row is behind on time when
//! our time is longer than that of the reference run with 32 CPU threads for the same steps
//! ([`BAR_RUN`]; the run with 6 threads is shown beside it: owner, 2026-12-10, pxc-p1f7); behind
//! on result when one of its compared values is worse than the reference's by more than [`RESULT_MARGIN`], or a value of
//! ours only is past its bound ([`Better::AtMost`]: the C2+C3 photos whose rotation lies beyond
//! our own uncertainty, pxc-hqc8). The reference
//! is a comparison, never a truth (D18): a value that differs shows where to look.
//!
//! C8 and C10 are judged on the reference's own input to them (bead pxc-9i0e), from the same run
//! of [`crate::c5_judge`]: our orientation differs from the reference's by more than a cell, so
//! the full run's surface has no distance to its mesh worth reading. The full run's surface is
//! held to the parts of the bar that need no distance: largest part, and area inside the
//! reference's region. C9 has no work to time when neither side removes a face
//! ([`Unit::unchanged`]).
//!
//! The result comes before the time. C5 and C6 are judged by their correct samples and points
//! (near the reference's mesh) and by the mesh they cover, read from the run file of
//! [`crate::c5_judge`] ([`apply_rulers`]); a raw count judges nothing (owner, 2026-12-08).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parallaxcraft_commands::CommandResult;
use parallaxcraft_commands::speed::{SPEED_FORMAT, SpeedRecord, SpeedRow};
use parallaxcraft_eval::same_input::FAR_CELLS;
use serde::{Deserialize, Serialize};

mod device_use;

/// The reference run's folder, relative to the repository root.
pub const REFERENCE: &str = "fixtures/phone-28/reference-run";

/// The folder under [`REFERENCE`] of the second run, with 32 CPU threads as our runs have: only
/// its log, whose times are the bar of every time row (owner, 2026-12-10, pxc-p1f7). The values
/// stay those of the first run: the two have other units (lengths ×1.083, areas ×1.173, pxc-dl14).
const BAR_RUN: &str = "threads-32";

/// The second set, with known geometry and no reference run (bead pxc-5vuf).
pub const CHECKER: &str = "phone-42-checker";

/// The run folder of a fixture under `--out`.
fn run_folder(fixture: &str) -> String {
    if fixture == "phone-28" { "gpu".into() } else { format!("gpu-{fixture}") }
}

/// The document, relative to the repository root.
pub const DOC: &str = "docs/scoreboard.md";

/// The line of the document below which the text is kept when it is written again.
pub const ABOUT_HEAD: &str = "## About these numbers";

pub const KEPT_MARK: &str = "<!-- Kept by hand below this line: cargo xtask scoreboard keeps it. -->";

/// The version of the run file.
pub const RUN_FORMAT: u32 = 1;

/// A compared value worse than the reference's by more than this share is behind. The reference
/// run itself moved by 0.4 % in faces between two runs (fixtures/phone-28/README.md); 2 % keeps
/// such noise out of the verdict.
pub const RESULT_MARGIN: f64 = 0.02;

/// The C9 face budget of the scoreboard's workflow: the reference run's decimation target.
const REFERENCE_FACE_BUDGET: &str = "10000000";

/// The photo size of `phone-28` (fixtures/phone-28/README.md), for the valid share of a depth
/// map at its size.
const PHOTO_PIXELS: (f64, f64) = (4032.0, 3024.0);

/// The valid share of the reference run's stored depth maps (finite positive depth over all
/// pixels of its 27 maps at 1/2, measured from its project). The shares in its log (mean
/// 27.1 %) are counted before its last filter, so ours, counted after our filter, does not
/// compare with them.
const REFERENCE_VALID_SHARE: f64 = 0.1968;

/// The area of the reference run's surface, in its units² (measured from its project; its log has
/// only the face count). Its surface ends at its region's sides.
const REFERENCE_SURFACE_AREA: f64 = 48.33;

/// The C8 bar (owner, pxc-b7i0, set for C8 on the reference's depth maps): the share of the faces
/// in the largest part, ...
pub const SURFACE_PART_BAR: f64 = 0.95;
/// ... the area as a share of the reference's, ...
pub const SURFACE_AREA_BAR: f64 = 0.90;
/// ... and the share of our vertices within 2 cells of its mesh.
pub const SURFACE_ACCURACY_BAR: f64 = 0.95;

// ---------------------------------------------------------------------------------------------
// The reference run.

/// The times of one reference run, from its log.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Times {
    /// Seconds by step of its script (`timings_s` of the summary line), and the two parts of its
    /// joined step, [`DEPTH_MAPS`] and [`DENSE_CLOUD`].
    pub steps: BTreeMap<String, f64>,
    /// The whole run, in seconds.
    pub total_s: f64,
}

/// What the scoreboard reads of the reference runs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reference {
    /// The run with 32 CPU threads ([`BAR_RUN`]): the bar of every time row.
    pub bar: Times,
    /// The first run, with 6 CPU threads: shown, judges nothing.
    pub six: Times,
    /// The first run's values, by the measure ids of [`MEASURES`].
    pub values: BTreeMap<String, f64>,
    /// The GPUs it ran on.
    pub gpus: Vec<String>,
}

/// The parts of the reference's joined step `depth+cloud`. Its log times the making and the
/// filtering of the depth maps, as our C5 does both; the cloud is the rest of the step (inferred:
/// the log has no line for it).
const DEPTH_MAPS: &str = "depth maps";
const DENSE_CLOUD: &str = "dense cloud";

/// The times of the log of a reference run.
fn read_times(log: &str) -> Result<Times, String> {
    let summary = summary(log)?;
    let mut steps: BTreeMap<String, f64> = summary
        .get("timings_s")
        .and_then(serde_json::Value::as_object)
        .ok_or("the summary has no timings_s")?
        .iter()
        .filter_map(|(k, t)| Some((k.clone(), t.as_f64()?)))
        .collect();
    let part = |what: &str| {
        log.lines()
            .find_map(|l| l.split_once(what)?.1.strip_suffix(" sec")?.parse::<f64>().ok())
            .ok_or_else(|| format!("the reference log has no line '<n>{what}<s> sec'"))
    };
    let joined = steps.get("depth+cloud").copied().ok_or("the summary has no time of depth+cloud")?;
    let maps = part(" depth maps generated in ")? + part(" depth maps filtered in ")?;
    steps.insert(DEPTH_MAPS.into(), maps);
    steps.insert(DENSE_CLOUD.into(), joined - maps);
    let total_s =
        summary.get("total_s").and_then(serde_json::Value::as_f64).ok_or("the summary has no total_s")?;
    Ok(Times { steps, total_s })
}

/// Reads the reference runs from their folder.
pub fn read_reference(folder: &Path) -> Result<Reference, String> {
    let read = |name: &str| {
        let path = folder.join(name);
        std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let log = read("run.log")?;
    let mut reference = Reference {
        bar: read_times(&read(&format!("{BAR_RUN}/run.log"))?)?,
        six: read_times(&log)?,
        ..parse_summary(&summary(&log)?)
    };
    if let Some(f) = parse_focal(&read("exports/phone-28.cams.xml")?) {
        reference.values.insert("focal_px".into(), f);
    }
    // The summary's cloud counts the single-view points too; the export (and the surface step)
    // read only the rest.
    if let Some(n) = parse_saved_points(&log) {
        reference.values.insert("dense_points".into(), n);
    }
    for id in ["surface_area", "surface_area_in_region"] {
        reference.values.insert(id.into(), REFERENCE_SURFACE_AREA);
    }
    let maps = count_depth_maps(&log);
    if maps > 0 {
        reference.values.insert("depth_maps".into(), maps as f64);
        reference.values.insert("depth_valid_share".into(), REFERENCE_VALID_SHARE);
        if let Some(all) = reference.values.get("dense_points_all").copied() {
            let pixels = (PHOTO_PIXELS.0 / 2.0) * (PHOTO_PIXELS.1 / 2.0);
            let samples = maps as f64 * pixels * REFERENCE_VALID_SHARE;
            reference.values.insert("points_per_sample".into(), all / samples);
        }
    }
    Ok(reference)
}

/// The points that the reference's point export wrote (`saved <n> points`).
fn parse_saved_points(log: &str) -> Option<f64> {
    log.lines().find_map(|l| l.strip_prefix("saved ")?.strip_suffix(" points")?.parse().ok())
}

/// The JSON of the summary line that the reference script writes at the end of its log
/// (`[ref <time>] summary {...}`).
fn summary(log: &str) -> Result<serde_json::Value, String> {
    let line = log
        .lines()
        .rev()
        .find_map(|l| l.strip_prefix("[ref ")?.split_once("] summary ").map(|(_, j)| j))
        .ok_or("the reference log has no summary line")?;
    serde_json::from_str(line).map_err(|e| format!("the summary: {e}"))
}

/// The counts and the GPUs of a reference run's summary.
fn parse_summary(v: &serde_json::Value) -> Reference {
    let number = |p: &str| v.pointer(p).and_then(serde_json::Value::as_f64);
    let mut values = BTreeMap::new();
    for (id, pointer) in [
        ("images", "/photos"),
        ("oriented_images", "/aligned"),
        ("tie_points", "/tie_points"),
        ("dense_points_all", "/dense_points"),
        ("faces", "/models/0/faces"),
        ("ortho_width", "/orthomosaic/width"),
        ("ortho_height", "/orthomosaic/height"),
        ("ortho_pixel_size", "/orthomosaic/resolution"),
    ] {
        if let Some(n) = number(pointer) {
            values.insert(id.to_string(), n);
        }
    }
    // Its decimation removed nothing (its surface was below the budget): the decimated surface is
    // the surface.
    if let Some(n) = values.get("faces").copied() {
        values.insert("decimated_faces".into(), n);
    }
    let gpus = v
        .get("gpus")
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(|g| g.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    Reference { values, gpus, ..Reference::default() }
}

/// The adjusted focal length of the camera file (`<f>`), in pixels.
fn parse_focal(xml: &str) -> Option<f64> {
    let start = xml.find("<f>")? + 3;
    let end = start + xml[start..].find("</f>")?;
    xml[start..end].trim().parse().ok()
}

/// The depth maps of the log: one line per camera, `Camera <n> samples after final
/// filtering: ...`.
fn count_depth_maps(log: &str) -> usize {
    log.lines()
        .filter_map(|line| {
            let rest = &line[line.find("Camera ")? + 7..];
            let (camera, rest) = rest.split_once(' ')?;
            rest.starts_with("samples after final filtering: ").then(|| camera.parse::<u32>().ok())?
        })
        .collect::<std::collections::BTreeSet<_>>()
        .len()
}

// ---------------------------------------------------------------------------------------------
// Our run.

/// One run of our workflow on one path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub format: u32,
    /// `gpu` (this machine, `--gpu auto`), or the label of another machine's run.
    pub path: String,
    pub record: SpeedRecord,
    /// The values of the nightly product checks that gave values, by check id.
    #[serde(default)]
    pub checks: BTreeMap<String, BTreeMap<String, f64>>,
    /// The run's resolved settings, budgets and GPU (pxc-kq0w, [`crate::measure::cli_settings`]),
    /// with the CLI's hash as `binary/cli`.
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    /// The device's use of each GPU stage, by stage id, from the run's trace (pxc-tdv3).
    #[serde(default)]
    pub device_use: BTreeMap<String, device_use::DeviceUse>,
}

/// The 1-minute load average per core up to which a run starts idle.
const IDLE_LOAD_PER_CORE: f64 = 0.125;

/// The longest a run waits for the load to fall before it starts (an exclusive run freezes the
/// other work, and the load average then takes some minutes to fall).
const IDLE_WAIT: Duration = Duration::from_secs(180);

/// Whether the host's load is that of an idle machine; unknown load (no value in the record) is
/// not idle.
fn is_idle(host: &BTreeMap<String, String>) -> bool {
    let number = |k: &str| host.get(k).and_then(|v| v.parse::<f64>().ok());
    matches!((number("load_1m"), number("cores")), (Some(l), Some(c)) if l <= c * IDLE_LOAD_PER_CORE)
}

/// The limit codes that leave a partial run judged (bead pxc-6eqh): each says that a photo is
/// not in the orientation or has few tie points, and the oriented-images and tie-point measures
/// judge that. `phone-28` always has one such photo (IMG_5368; the reference run has no pose for
/// it either). The codes after the first two are why C3 left an image out. Any other code keeps
/// the run invalid until it is judged here; C3's `hard_check_failed` and `no_features` are left
/// out on purpose, as they say that something failed. `observation_set_not_settled` (C3 ended
/// before its set of observations stopped changing, pxc-hbfn owns that) is judged too: the run
/// still gave every step's result, so a result that fell short shows in the oriented-images,
/// tie-point and later measures, and the limit alone is no reason to hold every verdict back;
/// the run's note names it.
const JUDGED_LIMITS: &[&str] = &[
    "observation_set_not_settled",
    "images_not_oriented",
    "below_tie_point_limit",
    "ambiguous_pair_pose",
    "ambiguous_pose",
    "calibration_not_usable",
    "component_too_small",
    "ill_conditioned_pose",
    "no_calibration",
    "no_correspondences",
    "no_focal_length",
    "no_hypothesis",
    "no_sensor",
    "no_valid_start",
    "no_verified_pairs",
    "not_oriented",
    "poor_inlier_spread",
    "pose_invalid_after_filtering",
    "retry_limit",
    "segment_limit",
    "separated_in_end_sequence",
    "too_few_correspondences",
    "too_few_inliers",
];

/// The steps of the whole workflow that must have run: those of the rows with a stage of ours.
fn workflow_steps() -> impl Iterator<Item = &'static str> {
    UNITS.iter().filter(|u| !u.setup && !u.optional).flat_map(|u| u.steps).copied()
}

/// The rows to show for `runs`: an optional step has its row when a run holds it.
fn shown_units(runs: &[Run]) -> impl Iterator<Item = &'static Unit> {
    UNITS.iter().filter(|u| !u.optional || runs.iter().any(|r| r.seconds(u.steps).is_some()))
}

impl Run {
    /// Why the run gives no verdicts, where `steps` are those it must have; none: it is judged.
    /// A complete run is judged. A partial one is judged when every step gave its result and
    /// each partial step names only [`JUDGED_LIMITS`].
    fn invalid(&self, steps: impl IntoIterator<Item = &'static str>) -> Option<String> {
        match self.record.status.as_str() {
            "ok" => return None,
            "partial" => {}
            status => return Some(format!("status {status}")),
        }
        if let Some(step) = steps.into_iter().find(|s| self.row(s).is_none()) {
            return Some(format!("status partial, step {step} did not run"));
        }
        for r in &self.record.rows {
            match r.outcome.as_str() {
                "ok" => {}
                "partial" => {
                    let Some(reason) = r.reason.as_deref().filter(|r| !r.is_empty()) else {
                        return Some(format!("status partial, step {} states no reason", r.step));
                    };
                    if let Some(code) = reason.split(", ").find(|c| !JUDGED_LIMITS.contains(c)) {
                        return Some(format!("status partial, step {} has the limit {code}", r.step));
                    }
                }
                other => return Some(format!("status partial, step {} ended {other}", r.step)),
            }
        }
        // A partial run whose rows are all ok: the step that made it partial is not in them.
        if self.record.rows.iter().all(|r| r.outcome == "ok") {
            return Some("status partial, no step says why".into());
        }
        None
    }

    fn started_idle(&self) -> bool {
        is_idle(&self.record.host)
    }

    /// The mark of a run whose times or verdicts do not count, and of a partial run that is
    /// judged.
    fn marks(&self, steps: impl IntoIterator<Item = &'static str>) -> String {
        let mut s = String::new();
        if let Some(why) = self.invalid(steps) {
            let _ = writeln!(s, "\n**Invalid run ({}): {why}. It gives no verdicts.**", self.path);
        } else if self.record.status == "partial" {
            let codes: std::collections::BTreeSet<&str> = self
                .record
                .rows
                .iter()
                .filter_map(|r| r.reason.as_deref())
                .flat_map(|r| r.split(", "))
                .collect();
            let codes: Vec<&str> = codes.into_iter().collect();
            let _ = writeln!(
                s,
                "\nPartial run ({}), judged: every step gave its result; limits: {}.",
                self.path,
                codes.join(", ")
            );
        }
        if !self.started_idle() {
            let load = self.record.host.get("load_1m").map_or("unknown", String::as_str);
            let _ = writeln!(
                s,
                "\n**Upper bound, not idle ({}): load average {load} at the start. No row is ahead.**",
                self.path
            );
        }
        s
    }

    fn row(&self, step: &str) -> Option<&SpeedRow> {
        self.record.rows.iter().find(|r| r.step == step)
    }

    /// How the steps that ran on the GPU used it (pxc-tdv3): the GPU busy share of each step's
    /// own time (its GPU time over it), the share of its working time in which one of its tasks
    /// held the device, and the device's idle time while it worked, with the longest stretch
    /// (from the trace). Empty when no step ran on the GPU.
    fn gpu_use(&self, steps: &[&str]) -> String {
        let mut parts = Vec::new();
        for step in steps {
            let Some(row) = self.row(step) else { continue };
            let Some(busy) = parallaxcraft_commands::speed::gpu_busy_words(&row.speed) else { continue };
            let mut words = if steps.len() > 1 { format!("{step}: {busy}") } else { busy };
            if let Some(used) = self.device_use.get(&row.stage)
                && let Some(held) = used.held_share()
            {
                let _ = write!(
                    words,
                    ", held {:.0} %, device idle {} (longest {})",
                    held * 100.0,
                    seconds_cell(Some(used.idle_ms as f64 / 1000.0)),
                    seconds_cell(Some(used.longest_idle_ms as f64 / 1000.0)),
                );
            }
            parts.push(words);
        }
        parts.join("; ")
    }

    fn usable(&self, step: &str, key: &str) -> Option<f64> {
        self.row(step).and_then(|r| r.usable.get(key)).map(|n| *n as f64)
    }

    fn check(&self, check: &str, key: &str) -> Option<f64> {
        self.checks.get(check).and_then(|v| v.get(key)).copied()
    }

    /// Reference lengths per length of our internal frame (the fit of the cameras).
    fn reference_scale(&self) -> Option<f64> {
        self.check("poses", "reference_scale")
    }

    /// Our value of a measure of [`MEASURES`].
    pub fn value(&self, measure: &str) -> Option<f64> {
        match measure {
            "images" => self.usable("ingest", "eligible_images"),
            "oriented_images" => self.usable("orient", "oriented_images"),
            "tie_points" => self.usable("orient", "tie_points"),
            "link_5370_5372" => self.check("matches", "link_5370_5372"),
            "focal_px" => self.check("poses", "largest_f_px"),
            "rms_px" => self.check("poses", "largest_rms_px"),
            "centre_difference" => self.check("poses", "reference_centre_rms_share"),
            "rotation_difference_deg" => self.check("poses", "reference_rotation_rms_deg"),
            "rotation_outside_sigma" => self.check("poses", "reference_rotation_outside"),
            "rotation_median_mahalanobis" => self.check("poses", "reference_rotation_median_mahalanobis_own"),
            "rotation_high_sigma" => self.check("poses", "reference_rotation_high_sigma"),
            "depth_maps" => self.usable("depth", "maps"),
            "depth_valid_share" => {
                let maps = self.usable("depth", "maps")?;
                let valid = self.usable("depth", "valid_samples")?;
                let size = self.row("depth").and_then(|r| r.speed.settings.get("size"))?;
                let f = fraction(size)?;
                let pixels = (PHOTO_PIXELS.0 * f).round() * (PHOTO_PIXELS.1 * f).round();
                (maps > 0.0).then_some(valid / (maps * pixels))
            }
            "depth_correct" => self.check(RULER_DEPTH, "ruler_near_pixels"),
            "depth_correct_share" => self.check(RULER_DEPTH, "ruler_far_share").map(|f| 1.0 - f),
            "depth_coverage" => self.check(RULER_DEPTH, "ruler_coverage"),
            "points_correct" => self.check(RULER_CLOUD, "ruler_near_pixels"),
            "points_correct_share" => self.check(RULER_CLOUD, "ruler_far_share").map(|f| 1.0 - f),
            "points_coverage" => self.check(RULER_CLOUD, "ruler_coverage"),
            "dense_points" => self.usable("dense", "diag_points_confident"),
            "dense_points_all" => self.usable("dense", "points"),
            "points_per_sample" => {
                let samples = self.usable("depth", "valid_samples")?;
                (samples > 0.0).then_some(self.usable("dense", "points")? / samples)
            }
            "fusion_inseparable" => self.usable("dense", "diag_inseparable"),
            "fusion_unsupported" => self.usable("dense", "diag_unsupported"),
            "fusion_thinned" => self.usable("dense", "diag_thinned"),
            "faces" => self.usable("mesh", "faces"),
            "surface_parts" => self.check("mesh", "parts"),
            "surface_largest_share" => self.check("mesh", "largest_part_share"),
            "surface_area" => Some(self.check("mesh", "supported_area")? * self.reference_scale()?.powi(2)),
            "surface_area_in_region" => {
                Some(self.check("mesh", "area_in_reference_region")? * self.reference_scale()?.powi(2))
            }
            "surface_same_accuracy" => self.check(SURFACE_SAME, "accuracy_cells_within_2"),
            "surface_same_completeness" => self.check(SURFACE_SAME, "completeness_cells_within_2"),
            "surface_same_area" => self.check(SURFACE_SAME, "area"),
            "surface_same_largest" => self.check(SURFACE_SAME, "largest_part_share"),
            "surface_own_accuracy" => self.check(SURFACE_OWN, "accuracy_cells_within_2"),
            "surface_own_completeness" => self.check(SURFACE_OWN, "completeness_cells_within_2"),
            "surface_same_accuracy_by_area" => self.check(SURFACE_SAME, "accuracy_by_area_within_2"),
            "surface_same_completeness_by_area" => self.check(SURFACE_SAME, "completeness_by_area_within_2"),
            "surface_own_accuracy_by_area" => self.check(SURFACE_OWN, "accuracy_by_area_within_2"),
            "surface_own_completeness_by_area" => self.check(SURFACE_OWN, "completeness_by_area_within_2"),
            "surface_own_area" => self.check(SURFACE_OWN, "area"),
            "surface_own_largest" => self.check(SURFACE_OWN, "largest_part_share"),
            "ortho_same_observed" => self.check(ORTHO_SAME, "observed"),
            "ortho_same_photo" => self.check(ORTHO_SAME, "winner_same_share"),
            "ortho_same_colour" => self.check(ORTHO_SAME, "pixel_colour_diff_median"),
            "ortho_same_colour_p90" => self.check(ORTHO_SAME, "pixel_colour_diff_p90"),
            "voxels_known" => self.usable("mesh", "diag_voxels_known"),
            "voxels_unknown" => self.usable("mesh", "diag_voxels_unknown"),
            "voxels_ambiguous" => self.usable("mesh", "diag_voxels_ambiguous"),
            "decimated_faces" => self.usable("decimate", "faces"),
            "ortho_width" => self.usable("ortho", "width"),
            "ortho_height" => self.usable("ortho", "height"),
            "ortho_pixel_size" => Some(self.check("orthomosaic", "pixel_size")? * self.reference_scale()?),
            "ortho_covered_area" => {
                let pixel = self.check("orthomosaic", "pixel_size")? * self.reference_scale()?;
                Some(self.usable("ortho", "observed_pixels")? * pixel * pixel)
            }
            "ortho_covered_share" => {
                let total = self.usable("ortho", "width")? * self.usable("ortho", "height")?;
                let covered =
                    self.usable("ortho", "observed_pixels")? + self.usable("ortho", "filled_pixels")?;
                (total > 0.0).then_some(covered / total)
            }
            _ => None,
        }
    }

    /// Our time of the steps, in seconds: their own times summed (without their waits for other
    /// stages of the run: the reference's steps ran in sequence); none when a step did not run here or took its result from a cache (no compute time to compare).
    pub fn seconds(&self, steps: &[&str]) -> Option<f64> {
        if steps.is_empty() {
            return Some(self.record.total_ms as f64 / 1000.0);
        }
        let mut ms = 0;
        for step in steps {
            let row = self.row(step)?;
            if !row.speed.cache.computed() {
                return None;
            }
            ms += row.speed.own_ms();
        }
        Some(ms as f64 / 1000.0)
    }

    /// Where the steps' tasks ran, as `GPU`, `CPU` or both (the first word of each row's
    /// device; the device names are in the run file).
    fn devices(&self, steps: &[&str]) -> String {
        let mut seen: Vec<String> = Vec::new();
        for step in steps {
            let Some(d) = self.row(step).and_then(|r| r.speed.device.as_deref()) else { continue };
            for part in d.split(", ") {
                let word = part.split([' ', ':', '(']).next().unwrap_or_default().to_uppercase();
                if matches!(word.as_str(), "GPU" | "CPU") && !seen.contains(&word) {
                    seen.push(word);
                }
            }
        }
        seen.sort_by(|a, b| b.cmp(a));
        seen.join("+")
    }
}

/// A size setting (`full`, `1/2`, ...) as a fraction of the photo's side.
fn fraction(size: &str) -> Option<f64> {
    match size.trim() {
        "full" => Some(1.0),
        s => {
            let (a, b) = s.split_once('/')?;
            let (a, b) = (a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?);
            (b > 0.0).then_some(a / b)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The rows.

/// Which way a value is better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Better {
    Higher,
    /// Shown with its difference; no verdict (a different measure, or no better direction).
    Shown,
    /// Ours only, judged against this bound: behind when ours is above it.
    AtMost(f64),
    /// Ours only, judged against this bar: behind when ours is under it.
    AtLeast(f64),
    /// Judged against this share of the reference's value: behind when ours is under it.
    ShareOfReference(f64),
}

/// A compared value.
#[derive(Clone, Copy, Debug)]
pub struct Measure {
    pub id: &'static str,
    pub label: &'static str,
    pub better: Better,
    /// Shown as a share in percent.
    pub share: bool,
}

const fn m(id: &'static str, label: &'static str, better: Better, share: bool) -> Measure {
    Measure { id, label, better, share }
}

/// The measures, by id.
pub const MEASURES: &[Measure] = &[
    m("images", "eligible images", Better::Higher, false),
    m("oriented_images", "oriented images", Better::Higher, false),
    m("tie_points", "tie points", Better::Higher, false),
    m("link_5370_5372", "pair 5370-5372 verified (1: yes; ours only)", Better::Shown, false),
    m("focal_px", "adjusted f (px)", Better::Shown, false),
    m("rms_px", "reprojection RMS (px, ours only)", Better::Shown, false),
    m("centre_difference", "camera centres vs the reference, RMS share of the extent", Better::Shown, true),
    m(
        "rotation_difference_deg",
        "camera rotations vs the reference, RMS (°; information)",
        Better::Shown,
        false,
    ),
    // The rotation verdict (pxc-hqc8, owner decision pxc-kgto): each photo's rotation difference
    // in units of our own rotation uncertainty; none may lie beyond the chi-square bound.
    m(
        "rotation_outside_sigma",
        "photos whose rotation differs from the reference's beyond our own uncertainty (ours only)",
        Better::AtMost(0.0),
        false,
    ),
    m(
        "rotation_median_mahalanobis",
        "rotation difference in units of our own sigma, median over photos (ours only; 1.54 if the reference had no error)",
        Better::Shown,
        false,
    ),
    m(
        "rotation_high_sigma",
        "weakly tied photos: rotation sigma over 4 × the median (ours only)",
        Better::Shown,
        false,
    ),
    m("depth_maps", "depth maps", Better::Higher, false),
    m("depth_correct", "correct depth samples", Better::Higher, false),
    m("depth_coverage", "reference surface covered by correct samples", Better::Higher, true),
    m("depth_correct_share", "share of the depth samples that are correct", Better::Shown, true),
    m("depth_valid_share", "valid share of a depth map (mean)", Better::Shown, true),
    m("points_correct", "correct points of two or more views", Better::Higher, false),
    m("points_coverage", "reference surface covered by correct points", Better::Higher, true),
    m(
        "points_correct_share",
        "share of the points of two or more views that are correct",
        Better::Shown,
        true,
    ),
    m("dense_points", "dense points that two or more views support", Better::Shown, false),
    m("dense_points_all", "dense points, all", Better::Shown, false),
    m("points_per_sample", "dense points per valid depth sample", Better::Shown, false),
    m("fusion_inseparable", "cloud groups rejected as inseparable (ours only)", Better::Shown, false),
    m("fusion_unsupported", "cloud groups rejected as unsupported (ours only)", Better::Shown, false),
    m("fusion_thinned", "cloud groups thinned away (ours only)", Better::Shown, false),
    // C8 on the reference's depth maps against its mesh: the owner's bar as it was set.
    m(
        "surface_same_accuracy",
        "on its maps: our vertices within 2 cells of its surface (bar 95 %)",
        Better::AtLeast(SURFACE_ACCURACY_BAR),
        true,
    ),
    m(
        "surface_same_area",
        "on its maps: surface area (its project's units²; bar 90 % of its)",
        Better::ShareOfReference(SURFACE_AREA_BAR),
        false,
    ),
    m(
        "surface_same_largest",
        "on its maps: share of the faces in the largest part (bar 95 %)",
        Better::AtLeast(SURFACE_PART_BAR),
        true,
    ),
    m(
        "surface_same_completeness",
        "on its maps: its vertices within 2 cells of our surface (no bar)",
        Better::Shown,
        true,
    ),
    // By area, from points spread evenly over each surface: the vertex shares move with the number
    // of faces (detail_tolerance 0.05 took accuracy by vertex from 97.0 to 95.5 % and left it at
    // 83.1 % by area, pxc-7l5l). The coarse parts that close unseen space count in full here.
    m(
        "surface_same_accuracy_by_area",
        "on its maps: share of our surface's area within 2 cells of its surface (no bar)",
        Better::Shown,
        true,
    ),
    m(
        "surface_same_completeness_by_area",
        "on its maps: share of its surface's area within 2 cells of ours (no bar)",
        Better::Shown,
        true,
    ),
    // The same on our own maps of its orientation: the bar without its distance.
    m(
        "surface_own_area",
        "on our maps: surface area (its project's units²; bar 90 % of its)",
        Better::ShareOfReference(SURFACE_AREA_BAR),
        false,
    ),
    m(
        "surface_own_largest",
        "on our maps: share of the faces in the largest part (bar 95 %)",
        Better::AtLeast(SURFACE_PART_BAR),
        true,
    ),
    m(
        "surface_own_accuracy",
        "on our maps: our vertices within 2 cells of its surface (shown: its surface is made from its own maps)",
        Better::Shown,
        true,
    ),
    m(
        "surface_own_completeness",
        "on our maps: its vertices within 2 cells of our surface (no bar)",
        Better::Shown,
        true,
    ),
    m(
        "surface_own_accuracy_by_area",
        "on our maps: share of our surface's area within 2 cells of its surface (no bar)",
        Better::Shown,
        true,
    ),
    m(
        "surface_own_completeness_by_area",
        "on our maps: share of its surface's area within 2 cells of ours (no bar)",
        Better::Shown,
        true,
    ),
    // The reference decimates its surface inside the mesher: faces are no measure of quality.
    m("faces", "surface faces (no quality measure)", Better::Shown, false),
    m("surface_area", "surface area of the full run, whole (reference units²)", Better::Shown, false),
    m(
        "surface_area_in_region",
        "surface area of the full run inside the reference's region (reference units²; bar 90 % of its)",
        Better::ShareOfReference(SURFACE_AREA_BAR),
        false,
    ),
    m("surface_parts", "surface parts (ours only)", Better::Shown, false),
    // One connected surface holds nearly all faces; a share far below 1 is a surface in pieces.
    m(
        "surface_largest_share",
        "share of the faces in the largest part (ours only; bar 95 %)",
        Better::AtLeast(SURFACE_PART_BAR),
        true,
    ),
    m("voxels_known", "voxels known (ours only)", Better::Shown, false),
    m("voxels_unknown", "voxels unknown in stored bricks (ours only)", Better::Shown, false),
    m("voxels_ambiguous", "voxels ambiguous (ours only)", Better::Shown, false),
    m("decimated_faces", "faces after decimation (the surface's own)", Better::Shown, false),
    // C10 on the reference's mesh, plane and pixel size.
    m("ortho_same_observed", "on its surface and pixel: pixels coloured from a photo", Better::Higher, false),
    m(
        "ortho_same_photo",
        "on its surface and pixel: pixels coloured from the same photo as its",
        Better::Shown,
        true,
    ),
    m(
        "ortho_same_colour",
        "on its surface and pixel: colour difference to its, median (of 255)",
        Better::Shown,
        false,
    ),
    m(
        "ortho_same_colour_p90",
        "on its surface and pixel: colour difference to its, 90 % (of 255)",
        Better::Shown,
        false,
    ),
    // The frame is the surface's bounding box: a stray part widens it. The reference run's plane
    // is about 100° from ours (its script set it), so frame and pixel are of two views (pxc-9i0e).
    m("ortho_width", "orthomosaic frame width (px; another plan direction than its)", Better::Shown, false),
    m("ortho_height", "orthomosaic frame height (px; another plan direction than its)", Better::Shown, false),
    m(
        "ortho_pixel_size",
        "orthomosaic pixel size (reference units; another plan direction than its)",
        Better::Shown,
        false,
    ),
    m("ortho_covered_area", "orthomosaic observed area (reference units²)", Better::Shown, false),
    m("ortho_covered_share", "orthomosaic covered share (ours only)", Better::Shown, true),
];

fn measure(id: &str) -> Option<&'static Measure> {
    MEASURES.iter().find(|m| m.id == id)
}

/// One row of the scoreboard: a function, our steps, the reference run's steps.
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub function: &'static str,
    /// Our step ids in the workflow; empty: the whole run.
    pub steps: &'static [&'static str],
    /// The reference run's step names (its summary's `timings_s`); empty with steps empty: the
    /// whole run; empty otherwise: the reference has no such step.
    pub reference: &'static [&'static str],
    pub measures: &'static [&'static str],
    /// Ours is a saved value that the later steps read, with no stage and no time of its own.
    pub setup: bool,
    /// No default workflow holds the step: it has a row when a run holds it ([`shown_units`]).
    pub optional: bool,
    /// What to know of the reference's time (read from its log), of the run with 32 threads and
    /// of the one with 6; empty: nothing.
    pub notes: (&'static str, &'static str),
    /// The measure the result is judged by: without it (on both sides, where it is compared with
    /// the reference's) the row is not judged. Empty: any compared value.
    pub result: &'static str,
    /// The measures of what goes in and what comes out of the step: where both sides put out
    /// just what they took in, neither did the work, so there is no time to compare and the row
    /// is not counted.
    pub unchanged: Option<(&'static str, &'static str)>,
}

/// A row without notes or a required measure.
const PLAIN: Unit = Unit {
    function: "",
    steps: &[],
    reference: &[],
    measures: &[],
    setup: false,
    optional: false,
    notes: ("", ""),
    result: "",
    unchanged: None,
};

/// The checks of a run that hold the one-ruler values of the C5 maps and the C6 cloud.
const RULER_DEPTH: &str = "ruler_depth";
const RULER_CLOUD: &str = "ruler_cloud";

/// The checks of a run that hold the values of C8 on the reference's maps, of C8 on our maps of
/// its orientation, and of C10 on its surface; their measures' ids start with them.
const SURFACE_SAME: &str = "surface_same";
const SURFACE_OWN: &str = "surface_own";
const ORTHO_SAME: &str = "ortho_same";

/// The row of C2 and C3, run at the reference run's detection size, 1/4 of the photo side
/// ([`MATCH_SIZE`]): like for like, so it is judged, and its result feeds the later rows.
pub const C2_ROW: &str = "C2 features and matching + C3 orientation at 1/4";

/// The match size of the scoreboard's `phone-28` run: the reference run's (its alignment
/// downscale 4). Our product default is a setting of its own with its own measured default.
pub const MATCH_SIZE: &str = "1/4";

/// The compared values of both C2 and C3 rows.
const C2_MEASURES: &[&str] = &[
    "oriented_images",
    "tie_points",
    "link_5370_5372",
    "focal_px",
    "rms_px",
    "centre_difference",
    "rotation_difference_deg",
    "rotation_outside_sigma",
    "rotation_median_mahalanobis",
    "rotation_high_sigma",
];

/// The rows, in pipeline order. Where the reference times two of our functions as one step
/// (matching with alignment), they are one row; its depth maps and dense cloud, one step in its
/// summary, are two rows with the times its log gives each.
pub const UNITS: &[Unit] = &[
    Unit {
        function: "C1 ingest",
        steps: &["ingest"],
        reference: &["addPhotos"],
        measures: &["images"],
        ..PLAIN
    },
    Unit { function: "Image quality (optional step)", steps: &["quality"], optional: true, ..PLAIN },
    Unit {
        function: C2_ROW,
        steps: &["match", "orient"],
        reference: &["match+align"],
        notes: ("19 s of it the first GPU use", "38 s of it the first GPU use"),
        measures: C2_MEASURES,
        ..PLAIN
    },
    Unit { function: "C4 model frame", steps: &["frame"], reference: &["alignObject"], ..PLAIN },
    Unit {
        function: "C5 depth maps",
        steps: &["depth"],
        reference: &[DEPTH_MAPS],
        notes: ("one of its 27 maps made on the CPU held it up", "all maps on the GPU"),
        result: "depth_correct",
        measures: &[
            "depth_correct",
            "depth_coverage",
            "depth_correct_share",
            "depth_maps",
            "depth_valid_share",
        ],
        ..PLAIN
    },
    Unit {
        function: "C6 dense cloud",
        steps: &["dense"],
        reference: &[DENSE_CLOUD],
        notes: ("inferred", "inferred"),
        result: "points_correct",
        measures: &[
            "points_correct",
            "points_coverage",
            "points_correct_share",
            "dense_points",
            "dense_points_all",
            "points_per_sample",
            "fusion_inseparable",
            "fusion_unsupported",
            "fusion_thinned",
        ],
        ..PLAIN
    },
    Unit {
        function: "C7 confidence threshold",
        steps: &["threshold"],
        reference: &["confidenceSplit"],
        setup: true,
        ..PLAIN
    },
    Unit {
        function: "C8 surface",
        steps: &["mesh"],
        reference: &["buildModel"],
        result: "surface_same_accuracy",
        measures: &[
            "surface_same_accuracy",
            "surface_same_area",
            "surface_same_largest",
            "surface_same_completeness",
            "surface_same_accuracy_by_area",
            "surface_same_completeness_by_area",
            "surface_own_area",
            "surface_own_largest",
            "surface_own_accuracy",
            "surface_own_completeness",
            "surface_own_accuracy_by_area",
            "surface_own_completeness_by_area",
            "surface_area_in_region",
            "surface_largest_share",
            "surface_area",
            "faces",
            "surface_parts",
            "voxels_known",
            "voxels_unknown",
            "voxels_ambiguous",
        ],
        ..PLAIN
    },
    Unit {
        function: "C9 decimation",
        steps: &["decimate"],
        reference: &["decimateModel"],
        measures: &["decimated_faces"],
        unchanged: Some(("faces", "decimated_faces")),
        ..PLAIN
    },
    Unit {
        function: "C10 orthomosaic",
        steps: &["ortho"],
        reference: &["buildOrthomosaic"],
        result: "ortho_same_observed",
        measures: &[
            "ortho_same_observed",
            "ortho_same_photo",
            "ortho_same_colour",
            "ortho_same_colour_p90",
            "ortho_width",
            "ortho_height",
            "ortho_pixel_size",
            "ortho_covered_area",
            "ortho_covered_share",
        ],
        ..PLAIN
    },
    Unit { function: "C11 points export", steps: &["points"], reference: &["exportPLY"], ..PLAIN },
    Unit { function: "C12 cameras export", steps: &["cameras"], reference: &["exportCameras"], ..PLAIN },
    Unit { function: "C13 raster export", steps: &["raster"], reference: &["exportRaster+resize"], ..PLAIN },
    Unit { function: "C13 surface export", steps: &["surface"], ..PLAIN },
    Unit { function: "Whole workflow", ..PLAIN },
];

impl Unit {
    /// The row's time in one reference run, in seconds; none when it has no such step.
    fn seconds_in(&self, times: &Times) -> Option<f64> {
        if self.steps.is_empty() {
            return Some(times.total_s);
        }
        if self.reference.is_empty() {
            return None;
        }
        self.reference.iter().map(|s| times.steps.get(*s).copied()).sum()
    }

    /// The reference's time that the row is judged by.
    pub fn reference_seconds(&self, r: &Reference) -> Option<f64> {
        self.seconds_in(&r.bar)
    }
}

/// The verdict of a row on one run.
#[derive(Clone, Debug, PartialEq)]
pub struct Verdict {
    /// Our time over the reference's (above 1: behind on time); none without both.
    pub time_ratio: Option<f64>,
    /// The compared values worse than the reference's, or past their bar: measure label, the gap.
    pub behind: Vec<(&'static str, String)>,
    /// Our run has no time for the row.
    pub not_run: bool,
    /// The row is a saved value on our side ([`Unit::setup`]).
    pub setup: bool,
    /// The first earlier row whose result is behind: this row's input is not as good as the
    /// reference's, so neither its time nor its result compares.
    pub upstream: Option<&'static str>,
    /// The run's status when the run is invalid ([`Run::invalid`]): it has no verdicts.
    pub invalid: Option<String>,
    /// The run did not start idle: its times are upper bounds and no row is ahead.
    pub upper_bound: bool,
    /// The row has values but none that judges the result: a faster time says nothing yet.
    pub unmeasured: bool,
    /// Neither side did the step's work ([`Unit::unchanged`]).
    pub no_work: bool,
}

impl Verdict {
    /// The verdict's words: `ahead`, `behind on time (x2.1)`, `behind on result (...)`, or why
    /// there is none.
    pub fn words(&self, has_reference: bool) -> String {
        if let Some(status) = &self.invalid {
            return format!("no verdict (run {status})");
        }
        if self.not_run {
            return "not run".into();
        }
        if !self.setup && !has_reference {
            return "no reference step".into();
        }
        if let Some(stage) = self.upstream {
            return format!("not comparable (upstream behind: {stage})");
        }
        if !self.behind.is_empty() {
            let what: Vec<String> = self.behind.iter().map(|(label, gap)| format!("{label} {gap}")).collect();
            return format!("behind on result ({}); not comparable on time (result behind)", what.join("; "));
        }
        if self.no_work {
            return "not compared (no face to remove on either side at this budget)".into();
        }
        if let Some(r) = self.time_ratio.filter(|r| *r > 1.0) {
            let bound = if self.upper_bound { ", upper bound, not idle" } else { "" };
            return format!("behind on time ({}{bound})", times(r));
        }
        if self.unmeasured {
            "not judged (no measure of the result yet)".into()
        } else if self.upper_bound {
            "upper bound, not idle".into()
        } else if self.setup {
            "ahead (a saved value: no stage, no time of its own)".into()
        } else {
            "ahead".into()
        }
    }

    /// Whether our time may be set beside the reference's.
    pub fn comparable(&self) -> bool {
        self.invalid.is_none() && self.upstream.is_none() && self.behind.is_empty() && !self.no_work
    }

    pub fn ahead(&self) -> bool {
        self.comparable()
            && !self.upper_bound
            && !self.unmeasured
            && (self.setup || (!self.not_run && self.time_ratio.is_none_or(|r| r <= 1.0)))
    }
}

/// Our time over the reference's in words; near 1 with the digit that tells ahead from behind.
fn times(ratio: f64) -> String {
    if (0.95..1.05).contains(&ratio) { format!("×{ratio:.2}") } else { format!("×{ratio:.1}") }
}

/// The relative gap of ours to the reference's value, in percent.
fn gap(ours: f64, reference: f64) -> String {
    if reference == 0.0 {
        return "(reference 0)".into();
    }
    format!("{:+.0} %", (ours / reference - 1.0) * 100.0)
}

/// The verdict of `unit` on `run`.
pub fn verdict(unit: &Unit, reference: &Reference, run: &Run) -> Verdict {
    let ours = run.seconds(unit.steps);
    let time_ratio = match (ours, unit.reference_seconds(reference)) {
        (Some(o), Some(r)) if r > 0.0 => Some(o / r),
        _ => None,
    };
    // The rows are in pipeline order; the whole workflow is after every one of them.
    let upstream = UNITS
        .iter()
        .take_while(|u| u.function != unit.function)
        .find(|u| !behind_values(u, reference, run).is_empty())
        .map(|u| u.function);
    let made = run;
    let invalid = made.invalid(workflow_steps());
    // A value against a bar of its own needs no value of the reference.
    let judged = |id: &str| {
        made.value(id).is_some()
            && (measure(id).is_some_and(|m| matches!(m.better, Better::AtMost(_) | Better::AtLeast(_)))
                || reference.values.contains_key(id))
    };
    let same = |values: &dyn Fn(&str) -> Option<f64>, (before, after): (&str, &str)| {
        values(before).is_some_and(|n| values(after) == Some(n))
    };
    Verdict {
        time_ratio: time_ratio.filter(|_| !unit.setup),
        behind: behind_values(unit, reference, run),
        not_run: !unit.setup && ours.is_none(),
        setup: unit.setup,
        upstream,
        invalid: invalid.map(|_| made.record.status.clone()),
        upper_bound: !made.started_idle(),
        unmeasured: (!unit.measures.is_empty()
            && unit.measures.iter().all(|id| measure(id).is_none_or(|m| m.better == Better::Shown)))
            || (!unit.result.is_empty() && !judged(unit.result)),
        no_work: unit.unchanged.is_some_and(|ids| {
            same(&|id| made.value(id), ids) && same(&|id| reference.values.get(id).copied(), ids)
        }),
    }
}

/// Puts the values of the C5 run beside both sides, the one ruler's of C5 and C6 and those of C8
/// and C10 on the reference's input: ours into `run`'s checks, the reference's into its values.
fn apply_rulers(reference: &mut Reference, run: &mut Run, c5: &crate::c5_judge::C5Run) {
    for (check, sides, correct, coverage, share) in [
        (RULER_DEPTH, &c5.ruler, "depth_correct", "depth_coverage", "depth_correct_share"),
        (RULER_CLOUD, &c5.cloud, "points_correct", "points_coverage", "points_correct_share"),
    ] {
        let Some(sides) = sides else { continue };
        run.checks.insert(check.into(), sides.ours.clone());
        let far = sides.reference.get("ruler_far_share").copied();
        for (id, value) in [
            (correct, sides.reference.get("ruler_near_pixels").copied()),
            (coverage, sides.reference.get("ruler_coverage").copied()),
            (share, far.map(|f| 1.0 - f)),
        ] {
            if let Some(value) = value {
                reference.values.insert(id.into(), value);
            }
        }
    }
    for (check, sides) in
        [(SURFACE_SAME, &c5.surface), (SURFACE_OWN, &c5.surface_ours), (ORTHO_SAME, &c5.ortho)]
    {
        let Some(sides) = sides else { continue };
        run.checks.insert(check.into(), sides.ours.clone());
        for (key, id) in [
            ("area", format!("{check}_area")),
            ("largest_part_share", format!("{check}_largest")),
            ("observed", format!("{check}_observed")),
        ] {
            if let Some(value) = sides.reference.get(key) {
                reference.values.insert(id, *value);
            }
        }
    }
}

/// The compared values of `unit` that are worse than the reference's, or past their bar, each
/// with its gap in words.
fn behind_values(unit: &Unit, reference: &Reference, run: &Run) -> Vec<(&'static str, String)> {
    let mut behind = Vec::new();
    for id in unit.measures {
        let Some(m) = measure(id) else { continue };
        let Some(o) = run.value(id) else { continue };
        let r = reference.values.get(*id).copied();
        let least = |share: f64| r.filter(|r| o < r * share).map(|r| gap(o, r));
        let worse = match m.better {
            Better::Shown => None,
            Better::Higher => least(1.0 - RESULT_MARGIN),
            Better::ShareOfReference(share) => least(share),
            Better::AtMost(bound) => (o > bound).then(|| value_cell(Some(o), m.share)),
            Better::AtLeast(bar) => (o < bar).then(|| value_cell(Some(o), m.share)),
        };
        behind.extend(worse.map(|gap| (m.label, gap)));
    }
    behind
}

// ---------------------------------------------------------------------------------------------
// The document.

fn seconds_cell(s: Option<f64>) -> String {
    match s {
        Some(s) if s < 10.0 => format!("{s:.2} s"),
        Some(s) => format!("{s:.1} s"),
        None => "—".into(),
    }
}

fn value_cell(v: Option<f64>, share: bool) -> String {
    match v {
        None => "—".into(),
        Some(v) if share && v > 0.0 && v < 1e-3 => format!("{:.3} %", v * 100.0),
        Some(v) if share => format!("{:.1} %", v * 100.0),
        Some(v) if v.fract() == 0.0 && v.abs() < 1e15 => group(v as i64),
        Some(v) if v.abs() >= 100.0 => format!("{v:.1}"),
        // A pixel size in model units: four decimals would leave one digit of it.
        Some(v) if v != 0.0 && v.abs() < 0.01 => format!("{v:.9}"),
        Some(v) => format!("{v:.4}"),
    }
}

/// An integer with thousands separators.
fn group(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

fn host_line(run: &Run) -> String {
    let h = &run.record.host;
    let get = |k: &str| h.get(k).map_or("?", String::as_str);
    // No host name: the document is committed, the run file keeps it.
    format!(
        "{} {} cores, 1-minute load average {} at the start, {}, status {}, scratch {}",
        get("os"),
        get("cores"),
        get("load_1m"),
        run.record.build,
        run.record.status,
        get("scratch")
    )
}

/// The document of the reference and our runs (the first run is the one the verdict is on),
/// then the section of [`CHECKER`] when it has a run. `kept` is the text below [`KEPT_MARK`] of
/// the old document.
pub fn render(reference: &Reference, runs: &[Run], checker: Option<&Run>, kept: &str) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "# Scoreboard: each function against the reference run on `phone-28`\n");
    // The rows with a reference step count; a row of ours alone is never ahead or behind.
    // Nor does a step that had nothing to do on either side.
    let idle = |u: &Unit| runs.first().is_some_and(|r| verdict(u, reference, r).no_work);
    let compared: Vec<&Unit> =
        UNITS.iter().filter(|u| u.reference_seconds(reference).is_some() && !idle(u)).collect();
    let ahead =
        runs.first().map_or(0, |r| compared.iter().filter(|u| verdict(u, reference, r).ahead()).count());
    let tally = if runs.first().is_some_and(|r| r.invalid(workflow_steps()).is_some()) {
        "no verdicts: the run is invalid".to_string()
    } else {
        format!("{ahead} of {} compared rows ahead", compared.len())
    };
    let _ = writeln!(
        s,
        "Each function against the reference run, by `cargo xtask scoreboard` (bead pxc-mvkw; do \
         not edit above the kept line): {tally}. How to read the numbers: [About these \
         numbers](#about-these-numbers), below the tables.\n"
    );
    let _ = writeln!(
        s,
        "- Reference: two runs on {}, {:.1} s in total with 32 CPU threads and {:.1} s with 6.",
        reference.gpus.join(", "),
        reference.bar.total_s,
        reference.six.total_s
    );
    for run in runs {
        let _ = writeln!(s, "- Ours, {}: {}.", run.path, host_line(run));
    }
    if runs.is_empty() {
        let _ = writeln!(s, "- Ours: no run file yet (`cargo xtask scoreboard --run`).");
    }
    for run in runs {
        s.push_str(&run.marks(workflow_steps()));
    }
    // The time table.
    let _ = writeln!(s, "\n## Time\n");
    let _ = writeln!(
        s,
        "A step on the GPU also says how it used the device (pxc-tdv3): GPU busy is its GPU time over \
         its own time (≤ where part of it is pass time, above 100 % where two depth tasks shared \
         the device); held is the share of its working time in which one of its tasks held the \
         device; device idle is its working time in which no task held the device, with the longest \
         stretch. Held but not busy is CPU work inside a GPU task; idle is no GPU task in flight.\n"
    );
    let mut head = String::from("| Function | Reference, 32 threads (the bar) |");
    let mut rule = String::from("| --- | --- |");
    for run in runs {
        let _ = write!(head, " Ours, {} |", run.path);
        rule.push_str(" --- |");
    }
    // The second run comes after the verdict: the nightly report reads the verdict by its place.
    head.push_str(" Verdict | Reference, 6 threads (shown) |");
    rule.push_str(" --- | --- |");
    let _ = writeln!(s, "{head}\n{rule}");
    for unit in shown_units(runs) {
        let reference_s = unit.reference_seconds(reference);
        let noted = |times: &Times, note: &str| {
            let cell = seconds_cell(unit.seconds_in(times));
            if note.is_empty() { cell } else { format!("{cell} ({note})") }
        };
        let _ = write!(s, "| {} | {} |", unit.function, noted(&reference.bar, unit.notes.0));
        for run in runs {
            if unit.setup {
                let _ = write!(s, " a saved value |");
                continue;
            }
            let own = run;
            let ours = own.seconds(unit.steps);
            let mut cell = seconds_cell(ours);
            if unit.steps.len() > 1 && ours.is_some() {
                let parts: Vec<String> = unit
                    .steps
                    .iter()
                    .map(|st| format!("{st} {}", seconds_cell(own.seconds(&[st]))))
                    .collect();
                let _ = write!(cell, " ({})", parts.join(", "));
            }
            if let (Some(o), Some(r)) = (ours, reference_s)
                && r > 0.0
                && verdict(unit, reference, run).comparable()
            {
                let _ = write!(cell, ", {}", times(o / r));
            }
            let devices = own.devices(unit.steps);
            if !devices.is_empty() {
                let _ = write!(cell, "; {devices}");
            }
            let gpu = own.gpu_use(unit.steps);
            if !gpu.is_empty() {
                let _ = write!(cell, "; {gpu}");
            }
            let _ = write!(s, " {cell} |");
        }
        let words = runs.first().map_or_else(
            || "not run".to_string(),
            |r| verdict(unit, reference, r).words(reference_s.is_some()),
        );
        let _ = writeln!(s, " {words} | {} |", noted(&reference.six, unit.notes.1));
    }
    // The result table.
    let _ = writeln!(s, "\n## Result\n");
    let mut head = String::from("| Function | Measure | Reference |");
    let mut rule = String::from("| --- | --- | --- |");
    for run in runs {
        let _ = write!(head, " Ours, {} |", run.path);
        rule.push_str(" --- |");
    }
    let _ = writeln!(s, "{head}\n{rule}");
    for unit in UNITS {
        for id in unit.measures {
            let Some(m) = measure(id) else { continue };
            let r = reference.values.get(*id).copied();
            let _ = write!(s, "| {} | {} | {} |", unit.function, m.label, value_cell(r, m.share));
            for run in runs {
                let o = run.value(id);
                let mut cell = value_cell(o, m.share);
                if verdict(unit, reference, run).upstream.is_some() {
                    cell.push_str(" (not comparable: upstream behind)");
                } else if let (Some(o), Some(r)) = (o, r)
                    && !m.share
                {
                    let _ = write!(cell, " ({})", gap(o, r));
                }
                let _ = write!(s, " {cell} |");
            }
            s.push('\n');
        }
    }
    render_checker(&mut s, checker);
    let _ = writeln!(s, "{ABOUT_HEAD}\n");
    let _ = writeln!(
        s,
        "Written by `cargo xtask scoreboard` (bead pxc-mvkw) from the reference run in \
         `{REFERENCE}/` and our run files; do not edit above the kept line. The refine phase \
         (`plans/plan.md` §10, epic pxc-e7b) ends when every row is ahead. The reference run is a \
         comparison, never a truth (D18): a different value shows where to look, not an error. \
         Reference settings: `fixtures/phone-28/README.md`.\n"
    );
    let _ = writeln!(s, "### The reference's two runs\n");
    let _ = writeln!(
        s,
        "- The reference ran twice with the same settings on the same hardware as our development \
         host.\n\
         - Every time is judged against its run with 32 CPU threads, as many as our runs have \
         (`{REFERENCE}/{BAR_RUN}/run.log`; owner, 2026-12-10, pxc-p1f7). Its run with 6 threads \
         (`{REFERENCE}/run.log`) is the last column of the time table and judges nothing.\n\
         - The values in the result table are those of the run with 6 threads, except the correct \
         samples and points, the mesh covered and the rows \"on its maps\", \"on our maps\" and \
         \"on its surface and pixel\": those are measured on the project of the run with 32, where \
         the same length is 1.083 times the number (an area 1.173 times). Nothing is converted \
         between the two.\n\
         - Its summary times the depth maps and the dense cloud as one step: the log times the \
         making and the filtering of the maps, which is the C5 row, and the C6 row is the rest of \
         the step (inferred).\n\
         - Its depth maps' valid share ({:.1} %) is measured from its stored maps, because the log \
         counts samples before its last filter.\n\
         - Its dense cloud used downstream is the points that two or more views support, as ours \
         below.\n",
        REFERENCE_VALID_SHARE * 100.0
    );
    let _ = writeln!(s, "### Our run\n");
    let _ = writeln!(
        s,
        "- Our run: the `phone-28` workflow of `cargo xtask speed` with our defaults on the GPU \
         (`--gpu auto`), cold, from the photos to the exports, through the CLI in release, alone \
         on the machine.\n\
         - Our stages run side by side where their inputs allow it: a row's time is the time in \
         which its stage worked, without its waits for other stages. Stages that overlap still \
         share the cores and the GPU, so it is an upper bound of the stage alone.\n\
         - The C5 size is our default 1/2, the confidence threshold is 2 (the reference run's \
         split) and the C9 face budget is the reference run's 10,000,000.\n\
         - Both sides match at the reference run's detection size 1/4 (our run sets it; our \
         product default is 1/2, a setting of its own) and make the depth maps at 1/2, like for \
         like.\n\
         - Lengths and areas in reference units are ours times the scale of the camera fit.\n\
         - The CPU path is the fallback of a node without a GPU and has no column: the bar is \
         with the GPU.\n"
    );
    let _ = writeln!(s, "### How the verdicts are decided\n");
    let _ = writeln!(
        s,
        "- The verdict is on our first run: behind on time when our time for the same steps is \
         longer, behind on result when a compared value is worse than the reference's by more \
         than {:.0} %.\n\
         - The result of the C5 and C6 rows is their correct depth samples and points, within \
         {FAR_CELLS} of the reference's cloud cells of its mesh, then the share of that mesh they \
         cover; the share that is correct and the raw counts are shown. Both sides are measured \
         by `cargo xtask scoreboard --c5` (our C5 and C6 on the reference's orientation, not the \
         run below), and a row without them is not judged.\n\
         - A row's time is judged only after its result is level or better. A row behind on \
         result has no verdict on time, and every later row is not comparable.\n\
         - The camera rotations of C2+C3 are judged in units of the uncertainty of their \
         difference (owner, 2026-12-09): each photo's rotation difference to the reference's, \
         after a similarity fit weighted by our rotation information (1/σ²), as a Mahalanobis \
         distance under our 3 × 3 rotation covariance (scaled by σ0²) times k², where k (at \
         least 1) takes in the reference's own pose error, taken as proportional to ours and set \
         by the median distance over the photos. The row is behind when a photo lies beyond the \
         chi-square bound of 3 degrees of freedom that 99 % of correct runs keep (per run, not \
         per photo: 4.29 for 28 photos). The plain-angle RMS is information; weakly tied photos \
         (sigma over 4 × the median) are named, still judged.\n\
         - A run that is partial only because a photo is not oriented or has few tie points, \
         with every step's result, is judged; any other run that did not complete gives no \
         verdicts, and one that did not start idle gives no row as ahead.\n\
         - A row whose values judge nothing yet is not ahead.\n\
         - C8 and C10 are judged on the reference's own input, in the `--c5` run: C8 on its depth \
         maps against its mesh by the owner's bar (pxc-b7i0: accuracy at least {:.0} % of our \
         vertices within 2 of its cloud cells of its mesh, area at least {:.0} % of its, largest \
         part at least {:.0} % of the faces), and by the bar's area and largest part on our own \
         maps and in the full run (there inside its region); C10 on its mesh, plane and pixel \
         size, by the pixels coloured from a photo.\n\
         - A step that changes nothing on either side (C9 at this face budget) is not compared.\n",
        RESULT_MARGIN * 100.0,
        SURFACE_ACCURACY_BAR * 100.0,
        SURFACE_AREA_BAR * 100.0,
        SURFACE_PART_BAR * 100.0
    );
    let _ = writeln!(s, "{KEPT_MARK}\n");
    s.push_str(kept.trim_start_matches('\n'));
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// A value of the [`CHECKER`] section: a value of a board truth check.
#[derive(Clone, Copy, Debug)]
pub struct TruthValue {
    pub check: &'static str,
    pub key: &'static str,
    pub label: &'static str,
    pub share: bool,
}

const fn t(check: &'static str, key: &'static str, label: &'static str, share: bool) -> TruthValue {
    TruthValue { check, key, label, share }
}

/// The rows of the [`CHECKER`] section: a function, our steps, its values.
pub const CHECKER_UNITS: &[(&str, &[&str], &[TruthValue])] = &[
    (
        "C2 features and matching + C3 orientation",
        &["match", "orient"],
        &[
            t("board_orientation", "board_photos_oriented", "photos with the whole board, oriented", false),
            t(
                "board_orientation",
                "corner_reprojection_rms_px",
                "board corners, reprojection RMS (px)",
                false,
            ),
            t("board_orientation", "f_rel_diff", "f against the OpenCV calibration", true),
            t("board_orientation", "principal_point_diff_px", "principal point against OpenCV's (px)", false),
            t(
                "board_orientation",
                "model_diff_board_max_px",
                "camera model against OpenCV's in the board's image region, largest (px)",
                false,
            ),
            t("board_orientation", "planarity_rms_mm", "board corners, RMS from their plane (mm)", false),
            t("board_orientation", "grid_rms_mm", "board corners, RMS from the fitted grid (mm)", false),
            t("board_orientation", "spacing_ratio", "board spacing, rows over columns (1 is right)", false),
            t("board_orientation", "right_angle_error_deg", "board axes, off the right angle (°)", false),
        ],
    ),
    (
        "C5 depth maps",
        &["depth"],
        &[
            t("board_depth", "valid_share", "valid share of a depth map (all maps)", true),
            t("board_depth", "board_valid_share", "valid share on the board", true),
            t("board_depth", "board_valid_share_min", "valid share on the board, weakest map", true),
            t("board_depth", "error_mm_p50", "depth error on the board, median (mm)", false),
            t("board_depth", "error_mm_p90", "depth error on the board, 90 % (mm)", false),
            t("board_depth", "error_mm_p99", "depth error on the board, 99 % (mm)", false),
            t(
                "board_depth",
                "error_px_p50",
                "disparity error on the board, median (px at the map size)",
                false,
            ),
            t("board_depth", "error_px_p90", "disparity error on the board, 90 % (px)", false),
        ],
    ),
    (
        "C6 dense cloud",
        &["dense"],
        &[
            t("board_cloud", "points", "points", false),
            t("board_cloud", "board_points_per_cm2", "points on the board per cm²", false),
            t("board_cloud", "board_rms_mm", "board points, RMS from the plane (mm)", false),
            t("board_cloud", "board_p95_mm", "board points, 95 % from the plane (mm)", false),
            t("board_cloud", "globe_rms_mm", "globe points, RMS from the fitted sphere (mm)", false),
            t("board_cloud", "globe_radius_mm", "globe radius, fitted (mm)", false),
            t("board_cloud", "globe_radius_noring_mm", "globe radius without the equator ring (mm)", false),
            t("board_cloud", "globe_radius_error_mm", "that radius minus the measured 151.2 (mm)", false),
            t("board_cloud", "globe_radius_error_rel", "the same, of the measured radius", true),
            t("board_cloud", "globe_radius_in_band", "inside the tape's band, 149.6 to 151.5 (1 yes)", false),
        ],
    ),
    (
        "C8 surface",
        &["mesh"],
        &[
            t("board_surface", "board_rms_mm", "board vertices, RMS from the plane (mm)", false),
            t("board_surface", "board_p95_mm", "board vertices, 95 % from the plane (mm)", false),
            t("board_surface", "globe_rms_mm", "globe vertices, RMS from the fitted sphere (mm)", false),
            t("board_surface", "board_area_rms_mm", "board by area, RMS from the plane (mm)", false),
            t("board_surface", "board_area_bias_mm", "board by area, mean height (mm)", false),
            t("board_surface", "globe_area_rms_mm", "globe by area, RMS from the fitted sphere (mm)", false),
            t("board_surface", "globe_area_radius_mm", "globe radius by area (mm)", false),
            t("board_surface", "globe_radius_noring_mm", "globe radius without the equator ring (mm)", false),
            t("board_surface", "globe_radius_error_mm", "that radius minus the measured 151.2 (mm)", false),
            t("board_surface", "globe_radius_in_band", "inside the tape's band (1 yes)", false),
        ],
    ),
    ("Whole workflow", &[], &[]),
];

/// The [`CHECKER`] section: our times and our values against the board's truth, no verdict.
fn render_checker(s: &mut String, run: Option<&Run>) {
    let _ = writeln!(
        s,
        "## The second set: `{CHECKER}` against the board's truth
"
    );
    let _ = writeln!(
        s,
        "The same workflow on the 42 photos of `fixtures/{CHECKER}` (24 MP), judged against its \
         printed board of known geometry (9 × 6 inner corners, 25.0 mm squares, flat): the \
         corners measured in 18 photos and an independent OpenCV calibration on them \
         (`fixtures/{CHECKER}/README.md`; `crates/eval/src/board.rs`). The board plane and the \
         scale come from the corners triangulated in our own C3 product. There is no reference \
         run of this set yet, so no verdict (`cargo xtask scoreboard --checker`, bead pxc-5vuf).\n"
    );
    let Some(run) = run else {
        let _ = writeln!(s, "No run file yet.\n");
        return;
    };
    let _ = writeln!(s, "- Ours, {}: {}.", run.path, host_line(run));
    s.push_str(&run.marks(workflow_steps()));
    let _ = writeln!(s, "\n| Function | Our time | Measure | Ours |\n| --- | --- | --- | --- |");
    for (function, steps, values) in CHECKER_UNITS {
        let mut time = seconds_cell(run.seconds(steps));
        let gpu = run.gpu_use(steps);
        if !gpu.is_empty() {
            let _ = write!(time, "; {gpu}");
        }
        if values.is_empty() {
            let _ = writeln!(s, "| {function} | {time} | | |");
        }
        for (k, v) in values.iter().enumerate() {
            let (f, t) = if k == 0 { (*function, time.as_str()) } else { ("", "") };
            let cell = value_cell(run.check(v.check, v.key), v.share);
            let _ = writeln!(s, "| {f} | {t} | {} | {cell} |", v.label);
        }
    }
    s.push('\n');
}

/// The text below [`KEPT_MARK`] of a document.
pub fn kept_part(doc: &str) -> &str {
    doc.split_once(KEPT_MARK).map_or("", |(_, rest)| rest)
}

// ---------------------------------------------------------------------------------------------
// The task.

pub struct Options {
    pub repo: PathBuf,
    /// The run folder.
    pub out: PathBuf,
    /// The CLI to run; none: build it in release.
    pub cli: Option<PathBuf>,
    /// Make the GPU run first.
    pub run: bool,
    /// Make the GPU run of [`CHECKER`] first.
    pub checker: bool,
    /// Make the C5 run first ([`crate::c5_judge`]), with the reference project's `.files`
    /// folder for its `phone-28` part.
    pub c5: bool,
    pub psx: Option<PathBuf>,
    /// Run files of other machines: `<label>=<run.json>`.
    pub machines: Vec<String>,
    /// The document to write.
    pub doc: PathBuf,
}

/// The workflow of the scoreboard: the speed task's, with the C5 size and the C9 budget set
/// (the same for both sets).
fn workflow(project: &Path, photos: &Path, fixture: &str) -> Result<String, String> {
    let text = crate::speed::PHONE_28
        .replace("@PROJECT@", &project.display().to_string())
        .replace("@PHOTOS@", &photos.display().to_string())
        .replace("@DEPTH_SIZE@", "1/2");
    // `phone-28` matches at the reference run's size, like for like; the checker has no reference.
    let text = if fixture == CHECKER {
        text
    } else {
        let from = "id = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n";
        if text.matches(from).count() != 1 {
            return Err(
                "the speed workflow's match step changed: set the scoreboard's match size again".into()
            );
        }
        text.replace(from, &format!("{from}params = {{ size = \"{MATCH_SIZE}\" }}\n"))
    };
    let from = "params = { budget = 100000 }";
    if text.matches(from).count() != 1 {
        return Err("the speed workflow's decimation step changed: set the scoreboard's budget again".into());
    }
    Ok(text.replace(from, &format!("params = {{ budget = {REFERENCE_FACE_BUDGET} }}")))
}

/// One `pipeline run` of the CLI (`--gpu auto`) with the scratch cache `scratch`: its result,
/// also written to `result`, and its wall time in seconds.
pub(crate) fn pipeline(
    cli: &Path,
    file: &Path,
    scratch: &Path,
    data: &Path,
    request: &str,
    result: &Path,
) -> Result<(CommandResult, f64), String> {
    traced_pipeline(cli, file, scratch, data, request, result, None)
}

/// [`pipeline`], with the run's trace written to `trace` when given.
fn traced_pipeline(
    cli: &Path,
    file: &Path,
    scratch: &Path,
    data: &Path,
    request: &str,
    result: &Path,
    trace: Option<&Path>,
) -> Result<(CommandResult, f64), String> {
    for f in [scratch, data] {
        std::fs::create_dir_all(f).map_err(|e| format!("{}: {e}", f.display()))?;
    }
    let clock = Instant::now();
    eprintln!("scoreboard: {request} ({})", file.display());
    // ubs:ignore[rust.security.command-executable] The program is our own CLI: the one cargo just built, or the one the developer names with --cli.
    let mut command = Command::new(cli);
    if let Some(trace) = trace {
        command.arg("--trace").arg(trace);
    }
    let output = command
        .env("PARALLAXCRAFT_SCRATCH", scratch)
        .env("PARALLAXCRAFT_DATA_DIR", data)
        .args(["--gpu", "auto", "pipeline", "run"])
        .arg(file)
        .args(["--request-id", request])
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("{}: {e}", cli.display()))?;
    let seconds = clock.elapsed().as_secs_f64();
    std::fs::write(result, &output.stdout).map_err(|e| format!("{}: {e}", result.display()))?;
    let parsed: CommandResult = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("the result of {request} does not read: {e}"))?;
    if !parsed.reasons.is_empty() {
        eprintln!("scoreboard: {request}: {}", parsed.reasons.join("; "));
    }
    Ok((parsed, seconds))
}

/// The speed record of one run.
fn record(
    fixture: &str,
    host: BTreeMap<String, String>,
    started: u64,
    result: &CommandResult,
    seconds: f64,
) -> SpeedRecord {
    SpeedRecord {
        format: SPEED_FORMAT,
        fixture: fixture.into(),
        run: "cold".into(),
        host,
        build: format!("{} release", env!("CARGO_PKG_VERSION")),
        started,
        total_ms: (seconds * 1000.0) as u64,
        status: serde_json::to_value(result.status)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
        rows: SpeedRecord::of(result),
    }
}

pub(crate) fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The GPU run of the workflow (`--gpu auto`) on `fixture`: its folder, the CLI, the record,
/// the checks (`phone-28`: the nightly product checks; [`CHECKER`]: its board truth checks), and
/// written to
/// `<out>/<run folder>/run.json`.
fn run_path(o: &Options, cli: &Path, fixture: &str) -> Result<PathBuf, String> {
    let path = run_folder(fixture);
    let folder = o.out.join(&path);
    if folder.exists() {
        std::fs::remove_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    }
    std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let data = folder.join("data");
    let photos = o.repo.join("fixtures").join(fixture).join("photos");
    let project = folder.join(format!("{fixture}.pxc"));
    let file = folder.join(format!("{fixture}.toml"));
    std::fs::write(&file, workflow(&project, &photos, fixture)?)
        .map_err(|e| format!("{}: {e}", file.display()))?;
    let waiting = Instant::now();
    let mut host = crate::speed::host();
    while !is_idle(&host) && host.contains_key("load_1m") && waiting.elapsed() < IDLE_WAIT {
        std::thread::sleep(Duration::from_secs(5));
        host = crate::speed::host();
    }
    host.insert("scratch".into(), "empty".into());
    host.insert("gpu_setting".into(), "auto".into());
    let started = now();
    let trace = folder.join("run.trace.json");
    let (result, seconds) = traced_pipeline(
        cli,
        &file,
        &folder.join("scratch"),
        &data,
        &format!("scoreboard-{path}"),
        &folder.join("result.json"),
        Some(&trace),
    )?;
    let device_use = device_use::of_file(&trace).unwrap_or_else(|e| {
        eprintln!("scoreboard: the device's use is not known: {e}");
        BTreeMap::new()
    });
    let main = record(fixture, host, started, &result, seconds);
    let mut settings = BTreeMap::new();
    crate::measure::cli_settings(&mut settings, fixture, &result);
    settings.insert("binary/cli".into(), crate::measure::file_hash(cli));
    let checks = if fixture == CHECKER {
        board_checks(&o.repo, project.clone(), result, seconds)
    } else {
        product_checks(&o.repo, project.clone(), result, seconds, None)
    };
    let run = Run { format: RUN_FORMAT, path, record: main, checks, settings, device_use };
    let out = folder.join("run.json");
    let text = serde_json::to_string_pretty(&run).map_err(|e| e.to_string())?;
    std::fs::write(&out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(out)
}

/// The values of the nightly `phone-28` product checks on a finished run; `only`: these check
/// ids alone.
fn product_checks(
    repo: &Path,
    project: PathBuf,
    result: CommandResult,
    seconds: f64,
    only: Option<&[&str]>,
) -> BTreeMap<String, BTreeMap<String, f64>> {
    use parallaxcraft_eval::cases::{Measured, PHONE28_CHECKS, RunOutput};

    let comparison = parallaxcraft_eval::manifest::load_named(repo, "phone-28")
        .ok()
        .and_then(|m| parallaxcraft_eval::fixture::Fixture::open(&m, repo).ok())
        .map(|f| f.comparison())
        .unwrap_or_default();
    let run = RunOutput { project, result, seconds };
    let mut checks = BTreeMap::new();
    for check in PHONE28_CHECKS.iter().filter(|c| only.is_none_or(|ids| ids.contains(&c.id))) {
        let Some(f) = check.check else { continue };
        match f(&run, &comparison) {
            Measured::Values(values) => {
                checks.insert(check.id.to_string(), values);
            }
            Measured::Failed(why) | Measured::NotRun(why) => {
                eprintln!("scoreboard: check {}: {why}", check.id)
            }
        }
    }
    checks
}

/// The values of the board truth checks of [`CHECKER`] on a finished run.
fn board_checks(
    repo: &Path,
    project: PathBuf,
    result: CommandResult,
    seconds: f64,
) -> BTreeMap<String, BTreeMap<String, f64>> {
    use parallaxcraft_eval::cases::{Measured, RunOutput};

    let run = RunOutput { project, result, seconds };
    let checks = match parallaxcraft_eval::board::run_checks(repo, &run) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("scoreboard: the board checks: {e}");
            return BTreeMap::new();
        }
    };
    let mut values = BTreeMap::new();
    for (id, measured) in checks {
        match measured {
            Measured::Values(v) => {
                values.insert(id, v);
            }
            Measured::Failed(why) | Measured::NotRun(why) => eprintln!("scoreboard: check {id}: {why}"),
        }
    }
    values
}

fn read_run(path: &Path) -> Result<Run, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let run: Run = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if run.format != RUN_FORMAT {
        return Err(format!("{}: run format {} is not {RUN_FORMAT}", path.display(), run.format));
    }
    Ok(run)
}

/// Runs the task: the runs asked for, then the document from the run files there are.
pub fn run(o: &Options) -> Result<PathBuf, String> {
    std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    if o.run {
        let cli = match &o.cli {
            Some(cli) => cli.clone(),
            None => crate::speed::build_cli(&o.repo)?,
        };
        let written = run_path(o, &cli, "phone-28")?;
        eprintln!("scoreboard: {}", written.display());
    }
    if o.checker {
        let cli = match &o.cli {
            Some(cli) => cli.clone(),
            None => crate::speed::build_cli(&o.repo)?,
        };
        let written = run_path(o, &cli, CHECKER)?;
        eprintln!("scoreboard: {}", written.display());
    }
    if o.c5 {
        let cli = match &o.cli {
            Some(cli) => cli.clone(),
            None => crate::speed::build_cli(&o.repo)?,
        };
        let written = crate::c5_judge::run(&o.repo, &o.out, &cli, o.psx.as_deref())?;
        eprintln!("scoreboard: {}", written.display());
    }
    let mut reference = read_reference(&o.repo.join(REFERENCE))?;
    let c5_run = crate::c5_judge::read(&o.out)?;
    // A C5 part asked for that gave nothing fails the task, once the document shows what ran.
    let c5_missing = match &c5_run {
        Some(c5) if o.c5 => Some(c5.missing(o.psx.is_some()))
            .filter(|m| !m.is_empty())
            .map(|m| format!("the C5 run gave nothing for {} ({})", m.join(", "), c5.notes.join("; "))),
        _ => None,
    };
    let mut runs = Vec::new();
    let file = o.out.join("gpu").join("run.json");
    if file.exists() {
        let mut run = read_run(&file)?;
        if let Some(c5) = &c5_run {
            apply_rulers(&mut reference, &mut run, c5);
        }
        runs.push(run);
    }
    for machine in &o.machines {
        let (label, file) =
            machine.split_once('=').ok_or(format!("--machine {machine}: <label>=<run.json>"))?;
        let mut run = read_run(Path::new(file))?;
        run.path = label.to_string();
        runs.push(run);
    }
    let file = o.out.join(run_folder(CHECKER)).join("run.json");
    let checker = if file.exists() { Some(read_run(&file)?) } else { None };
    let old = std::fs::read_to_string(&o.doc).unwrap_or_default();
    let doc = render(&reference, &runs, checker.as_ref(), kept_part(&old));
    // The C5 section (bead pxc-8jlz) before the kept text.
    let c5 = crate::c5_judge::render(c5_run.as_ref());
    let doc = doc.replacen(ABOUT_HEAD, &format!("{c5}{ABOUT_HEAD}"), 1);
    std::fs::write(&o.doc, doc).map_err(|e| format!("{}: {e}", o.doc.display()))?;
    match c5_missing {
        Some(why) => Err(format!("{why}; {} is written", o.doc.display())),
        None => Ok(o.doc.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference run's files read as the scoreboard needs them: the step times that the rows
    /// name exist (a renamed step in the reference script would leave a row without its time),
    /// and the values match its README.
    #[test]
    fn reference_run_reads_with_every_row_step() {
        let run = crate::repo_root().join(REFERENCE);
        if !run.exists() {
            eprintln!("skipped: {} is absent (public snapshots leave it out)", run.display());
            return;
        }
        let r = read_reference(&run).unwrap();
        for unit in UNITS {
            for step in unit.reference {
                for times in [&r.bar, &r.six] {
                    assert!(times.steps.contains_key(*step), "{}: no reference step {step}", unit.function);
                }
            }
        }
        // The bar is the run with 32 threads, the one shown has 6; each log gives the two parts of
        // its own joined step.
        let close = |a: f64, b: f64| assert!((a - b).abs() < 0.01, "{a} is not {b}");
        for (times, total, maps, cloud) in [(&r.bar, 192.6, 47.21, 26.92), (&r.six, 260.1, 23.82, 66.39)] {
            close(times.total_s, total);
            close(times.steps[DEPTH_MAPS], maps);
            close(times.steps[DENSE_CLOUD], cloud);
        }
        assert_eq!(r.values["oriented_images"], 27.0);
        assert_eq!(r.values["tie_points"], 9825.0);
        assert_eq!(r.values["faces"], 1_319_240.0);
        assert_eq!((r.values["ortho_width"], r.values["ortho_height"]), (4870.0, 6258.0));
        assert!((r.values["ortho_pixel_size"] - 0.000_897_867).abs() < 1e-9);
        // The cloud used downstream, not the whole cloud of the summary.
        assert_eq!(r.values["dense_points"], 7_262_555.0);
        assert_eq!(r.values["dense_points_all"], 11_831_705.0);
        assert!((r.values["focal_px"] - 6102.0).abs() < 0.01);
        assert_eq!(r.values["depth_maps"], 27.0);
        assert!((r.values["points_per_sample"] - 0.73).abs() < 0.005);
    }

    #[test]
    fn depth_maps_count_one_line_per_camera() {
        let log = "[GPU 1] Camera 0 samples after final filtering: 30% (2 avg) = 100% - 6%\n\
                   [GPU 2] Camera 1 samples after final filtering: 40% (1 avg)\n\
                   Camera 1 (10 neighbs) level #1/3 filtering: 8% good\n\
                   [GPU 2] Camera 1 samples after final filtering: 40% (again)\n";
        assert_eq!(count_depth_maps(log), 2);
    }

    /// A faster row with no value that judges its result is not ahead (the surface rows).
    #[test]
    fn a_row_without_a_result_measure_is_not_ahead() {
        let unit = UNITS.iter().find(|u| u.function == "C8 surface").unwrap();
        let mut r = reference();
        r.bar.steps.insert("buildModel".into(), 80.0);
        let run = run_of(vec![row("mesh", 20_000, &[("faces", 1)], &[])], 0);
        let v = verdict(unit, &r, &run);
        assert!(!v.ahead(), "{v:?}");
        assert_eq!(v.words(true), "not judged (no measure of the result yet)");
    }

    /// A row as a run file has it: the fields that the scoreboard reads, the rest at their
    /// defaults (so a new field of the record does not break these tests).
    fn row(step: &str, wall_ms: u64, usable: &[(&str, u64)], settings: &[(&str, &str)]) -> SpeedRow {
        let settings: BTreeMap<&str, &str> = settings.iter().copied().collect();
        let usable: BTreeMap<&str, u64> = usable.iter().copied().collect();
        serde_json::from_value(serde_json::json!({
            "step": step, "stage": "", "outcome": "ok", "wall_ms": wall_ms, "cache": "computed",
            "attempts": 1, "hits": 0, "settings": settings, "usable": usable,
            "read_bytes": 0, "written_bytes": 0,
        }))
        .unwrap()
    }

    fn run_of(rows: Vec<SpeedRow>, total_ms: u64) -> Run {
        Run {
            format: RUN_FORMAT,
            path: "gpu".into(),
            record: SpeedRecord {
                format: SPEED_FORMAT,
                fixture: "phone-28".into(),
                run: "cold".into(),
                host: [("cores".to_string(), "32".to_string()), ("load_1m".to_string(), "1.0".to_string())]
                    .into(),
                build: String::new(),
                started: 0,
                total_ms,
                status: "ok".into(),
                rows,
            },
            checks: BTreeMap::new(),
            settings: BTreeMap::new(),
            device_use: BTreeMap::new(),
        }
    }

    fn reference() -> Reference {
        Reference {
            bar: Times {
                steps: [
                    ("match+align", 40.0),
                    (DEPTH_MAPS, 18.0),
                    (DENSE_CLOUD, 27.0),
                    ("buildModel", 43.0),
                    ("buildOrthomosaic", 18.0),
                ]
                .map(|(step, s)| (step.to_string(), s))
                .into(),
                total_s: 260.0,
            },
            six: Times::default(),
            values: [("oriented_images".to_string(), 27.0), ("tie_points".to_string(), 10_000.0)].into(),
            gpus: Vec::new(),
        }
    }

    /// A row joins our steps against the reference's one step; slower is behind on time, a value
    /// worse beyond the margin is behind on result, within the margin is not.
    #[test]
    fn verdict_joins_steps_and_judges_time_and_result() {
        let unit = UNITS.iter().find(|u| u.function == C2_ROW).unwrap();
        let r = reference();
        let c2 = |match_ms, orient_ms, oriented, ties| {
            run_of(
                vec![
                    row("match", match_ms, &[], &[]),
                    row("orient", orient_ms, &[("oriented_images", oriented), ("tie_points", ties)], &[]),
                ],
                0,
            )
        };
        let good = || c2(10_000, 20_000, 27, 9_900);
        let bad = || c2(50_000, 34_000, 26, 9_000);
        let fast = good();
        let v = verdict(unit, &r, &fast);
        assert!((v.time_ratio.unwrap() - 0.75).abs() < 1e-12);
        assert!(v.ahead(), "{v:?}");
        assert_eq!(v.words(true), "ahead");

        let slow = bad();
        let v = verdict(unit, &r, &slow);
        assert!(!v.ahead());
        assert_eq!(v.behind.len(), 2);
        assert_eq!(
            v.words(true),
            "behind on result (oriented images -4 %; tie points -10 %); not comparable on time (result behind)"
        );
        // A photo whose rotation lies beyond our own uncertainty puts the row behind, with no
        // reference value of that measure (pxc-hqc8).
        let mut tilted = good();
        tilted.checks.insert("poses".into(), [("reference_rotation_outside".to_string(), 1.0)].into());
        let v = verdict(unit, &r, &tilted);
        assert!(!v.ahead());
        assert!(
            v.words(true).starts_with("behind on result (photos whose rotation differs"),
            "{}",
            v.words(true)
        );
        tilted.checks.insert("poses".into(), [("reference_rotation_outside".to_string(), 0.0)].into());
        assert!(verdict(unit, &r, &tilted).ahead());
        // A C2+C3 row behind makes every later row, and the whole workflow, not comparable.
        let later = [UNITS.iter().find(|u| u.function == "C4 model frame").unwrap(), UNITS.last().unwrap()];
        for later in later {
            assert_eq!(verdict(later, &r, &slow).upstream, Some(C2_ROW));
            assert_eq!(verdict(later, &r, &fast).upstream, None);
        }

        // One that started under load gives no 'ahead'.
        let mut busy = good();
        busy.record.host.insert("load_1m".into(), "26.40".into());

        assert_eq!(verdict(unit, &r, &busy).words(true), "upper bound, not idle");
        assert!(!verdict(unit, &r, &busy).ahead());

        // A step that did not run leaves the row without our time.
        let missing = run_of(vec![row("match", 1, &[], &[])], 0);
        assert_eq!(verdict(unit, &r, &missing).words(true), "not run");
        // The whole workflow is the run's total.
        let whole = UNITS.last().unwrap();
        assert!((verdict(whole, &r, &run_of(vec![], 520_000)).time_ratio.unwrap() - 2.0).abs() < 1e-12);
    }

    /// A partial run is judged only when every step gave its result and each partial step names
    /// limits that a measure judges: else a broken run would show rows as ahead, or the one
    /// photo of `phone-28` that no run orients would keep every verdict away (pxc-6eqh).
    #[test]
    fn a_partial_run_is_judged_only_for_the_judged_limits() {
        let unit = UNITS.iter().find(|u| u.function == C2_ROW).unwrap();
        let r = reference();
        let with = |outcome: &str, reason: Option<&str>| {
            let mut orient = row("orient", 1_000, &[("oriented_images", 27), ("tie_points", 10_000)], &[]);
            orient.outcome = outcome.into();
            orient.reason = reason.map(str::to_string);
            // Every step of the workflow gave its result.
            let mut rows: Vec<_> = workflow_steps()
                .filter(|id| *id != "match" && *id != "orient")
                .map(|id| row(id, 1_000, &[], &[]))
                .collect();
            rows.extend([row("match", 1_000, &[], &[]), orient]);
            let mut run = run_of(rows, 0);
            run.record.status = "partial".into();
            run
        };
        let words = |run: &Run| verdict(unit, &r, run).words(true);
        let judged = with("partial", Some("below_tie_point_limit, images_not_oriented, retry_limit"));
        assert_eq!(words(&judged), "ahead");
        let unsettled = with("partial", Some("images_not_oriented, observation_set_not_settled"));
        assert_eq!(words(&unsettled), "ahead");
        for (outcome, reason) in [
            ("partial", Some("images_not_oriented, hard_check_failed")),
            ("partial", None),
            ("no_valid_solution", Some("images_not_oriented")),
            ("ok", None),
        ] {
            assert_eq!(words(&with(outcome, reason)), "no verdict (run partial)", "{outcome} {reason:?}");
        }
        let mut failed = judged.clone();
        failed.record.status = "failed".into();
        assert_eq!(words(&failed), "no verdict (run failed)");
        // A step of the run is not there.
        let mut missing = judged;
        missing.record.rows.remove(0);
        assert_eq!(words(&missing), "no verdict (run partial)");
    }

    /// macOS has no /proc/loadavg: its `sysctl` line gives the same figure (pxc-cv3q).
    #[test]
    fn the_load_is_read_from_both_platform_formats() {
        assert_eq!(crate::speed::parse_load("0.52 0.48 0.40 1/512 999\n"), Some(0.52));
        assert_eq!(crate::speed::parse_load("{ 2.35 2.10 1.98 }\n"), Some(2.35));
        assert_eq!(crate::speed::parse_load(""), None);
    }

    /// C5 and C6 each have their own verdict: by correct samples or points and coverage, not by
    /// raw counts, then by time; a row without the
    /// one-ruler values is not judged, and later rows name the stage that is behind.
    #[test]
    fn c5_and_c6_are_judged_apart_by_their_correct_values() {
        let unit = |name: &str| UNITS.iter().find(|u| u.function == name).unwrap();
        let (c5, c6, c8) = (unit("C5 depth maps"), unit("C6 dense cloud"), unit("C8 surface"));
        let steps = |depth_ms| {
            run_of(
                vec![
                    row("depth", depth_ms, &[("maps", 27)], &[]),
                    row("dense", 20_000, &[("points", 1)], &[]),
                ],
                0,
            )
        };
        let sides = |near: f64, coverage: f64| {
            let of = |n: f64, c: f64| {
                [("ruler_near_pixels", n), ("ruler_coverage", c), ("ruler_far_share", 0.1)]
                    .map(|(k, v)| (k.to_string(), v))
                    .into()
            };
            Some(crate::c5_judge::Sides {
                ours: of(near, coverage),
                reference: of(100.0, 0.5),
                seconds: None,
            })
        };
        let judged = |depth_ms| {
            let (mut r, mut run) = (reference(), steps(depth_ms));
            let c5 = crate::c5_judge::C5Run {
                ruler: sides(150.0, 0.6),
                cloud: sides(60.0, 0.6),
                ..Default::default()
            };
            apply_rulers(&mut r, &mut run, &c5);
            (r, run)
        };
        let (r, run) = judged(17_000);
        assert_eq!(verdict(c5, &r, &run).words(true), "ahead");
        assert_eq!(
            verdict(c6, &r, &run).words(true),
            "behind on result (correct points of two or more views -40 %); not comparable on time (result behind)"
        );
        assert_eq!(verdict(c8, &r, &run).upstream, Some("C6 dense cloud"));
        // The time of the run with 6 threads does not count, and a row just behind says so.
        let (mut r, run) = judged(18_500);
        r.six.steps.insert(DEPTH_MAPS.into(), 24.0);
        assert_eq!(verdict(c5, &r, &run).words(true), "behind on time (×1.03)");
        let bare = steps(1_000);
        assert_eq!(verdict(c5, &reference(), &bare).words(true), "not judged (no measure of the result yet)");
    }

    /// C8 is judged by the owner's bar on the reference's maps (its accuracy needs no value of the
    /// reference, its area is a share of it), then by time;
    /// C10 by its pixels from a photo. A decimation that removes no face on either side is not
    /// compared, however fast (pxc-9i0e).
    #[test]
    fn surface_and_orthomosaic_are_judged_on_the_references_input() {
        let unit = |name: &str| UNITS.iter().find(|u| u.function == name).unwrap();
        let judged = |mesh_ms, accuracy: f64, area: f64, observed: f64, decimated: u64| {
            let mut run = run_of(
                vec![
                    row("mesh", mesh_ms, &[("faces", 7_000)], &[]),
                    row("decimate", 1, &[("faces", decimated)], &[]),
                    row("ortho", 15_000, &[], &[]),
                ],
                0,
            );
            let mut r = reference();
            r.bar.steps.insert("decimateModel".into(), 2.0);
            r.values.extend([("faces".to_string(), 1_300.0), ("decimated_faces".to_string(), 1_300.0)]);
            let of = |values: &[(&str, f64)]| values.iter().map(|(k, v)| (k.to_string(), *v)).collect();
            let sides = |ours: &[(&str, f64)], theirs: &[(&str, f64)]| {
                Some(crate::c5_judge::Sides { ours: of(ours), reference: of(theirs), seconds: None })
            };
            let c5 = crate::c5_judge::C5Run {
                surface: sides(&[("accuracy_cells_within_2", accuracy), ("area", area)], &[("area", 50.0)]),
                ortho: sides(&[("observed", observed)], &[("observed", 100.0)]),
                ..Default::default()
            };
            apply_rulers(&mut r, &mut run, &c5);
            ["C8 surface", "C9 decimation", "C10 orthomosaic"].map(|name| {
                let v = verdict(unit(name), &r, &run);
                (v.ahead(), v.words(true))
            })
        };
        let [c8, c9, c10] = judged(40_000, 0.96, 45.5, 99.0, 7_000);
        assert!(c8.0 && c10.0, "{c8:?} {c10:?}");
        assert!(!c9.0 && c9.1.starts_with("not compared"), "{c9:?}");
        // A budget that removes faces is work, whose result has no measure yet.
        assert!(judged(40_000, 0.96, 45.5, 99.0, 3_500)[1].1.starts_with("not judged"));
        assert_eq!(judged(64_200, 0.96, 45.5, 99.0, 7_000)[0].1, "behind on time (×1.5)");
        assert!(judged(40_000, 0.949, 45.5, 99.0, 7_000)[0].1.contains("(bar 95 %) 94.9 %"));
        assert!(judged(40_000, 0.96, 44.5, 99.0, 7_000)[0].1.contains("bar 90 % of its) -11 %"));
        assert!(judged(40_000, 0.96, 45.5, 97.0, 7_000)[2].1.starts_with("behind on result"));
    }

    /// The valid share of a depth map divides by the pixels of a map at the step's size.
    #[test]
    fn depth_valid_share_uses_the_step_size() {
        let run = run_of(
            vec![row("depth", 1, &[("maps", 2), ("valid_samples", 2016 * 1512)], &[("size", "1/2")])],
            0,
        );
        assert!((run.value("depth_valid_share").unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(fraction("full"), Some(1.0));
        assert_eq!(fraction("1/8"), Some(0.125));
    }

    /// Writing the document again keeps the notes below the mark, once.
    #[test]
    fn render_keeps_the_text_below_the_mark() {
        let first = render(&reference(), &[], None, "\nNotes: pxc-abc closes the C5 gap.\n");
        let second = render(&reference(), &[], None, kept_part(&first));
        assert_eq!(first, second);
        assert_eq!(second.matches("pxc-abc").count(), 1);
    }

    /// An optional step has its row only when a run holds it, and no run needs it for a verdict.
    #[test]
    fn an_optional_step_has_a_row_only_when_it_ran() {
        let doc = |rows| render(&reference(), &[run_of(rows, 0)], None, "");
        assert!(!doc(vec![row("ingest", 1, &[], &[])]).contains("Image quality"));
        assert!(doc(vec![row("quality", 1, &[], &[])]).contains("| Image quality (optional step) |"));
        assert!(workflow_steps().all(|s| s != "quality"));
    }

    /// The scoreboard's workflow is the speed workflow with the reference's face budget.
    #[test]
    fn workflow_sets_the_reference_budget() {
        let text = workflow(Path::new("/p/x.pxc"), Path::new("/photos"), "phone-28").unwrap();
        assert!(text.contains("budget = 10000000"));
        assert!(text.contains("size = \"1/2\""));
        // Matching at the reference run's size, the checker at the default.
        assert!(text.contains("params = { size = \"1/4\" }"));
        let checker = workflow(Path::new("/p/x.pxc"), Path::new("/photos"), CHECKER).unwrap();
        assert!(!checker.contains("size = \"1/4\""));
        assert!(!text.lines().any(|l| !l.starts_with('#') && l.contains('@')), "{text}");
    }
}
