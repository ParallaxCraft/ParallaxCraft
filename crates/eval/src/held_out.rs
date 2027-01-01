//! `cargo xtask held-out`: C1 to C10 on the held-out photo sets, as one table (bead pxc-dpyz).
//!
//! Method values were chosen and judged on a few sets, which so say little about other photos.
//! The held-out sets are never used to choose a value: they are run once on a final rule, and a
//! clear loss there stops it. They stay outside the repository: a folder with one folder per set,
//! each with its fixture manifest `<set>.toml` (`root = "<set>"`), checksum list, photos and truth.
//!
//! **Measures.** With truth (rendered reference depth): the depth, cloud and surface measures of
//! [`crate::cases`] by the manifest's rules. Without: the photos placed and their reprojection
//! error, the coverage of the maps, the surface and the raster, and the maps and the surface
//! against the run's own tie points ([`map_values`]), which come from the features and the
//! cameras alone: a map or a surface that errs, errs against them. They cannot show an error of
//! the cameras. The raster's seams are measured by [`seam_values`].
//!
//! One set's project is kept in the work folder and opened again by the next label, so a change
//! of a late stage runs that stage only. A stage is known by its settings and its version: a
//! change of the code alone is taken for the stage before it, so its label runs on a project of
//! its own ([`Options::fresh`]), and a run that computed nothing says so.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use nalgebra::Vector3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cases::{CaseInput, MEASURE_CASES, Measured, PHONE28_CHECKS, RunOutput};
use crate::depth::View;
use crate::fixture::Fixture;
use crate::manifest;
use crate::nightly::{self, GraphOptions};

/// The settings of the held-out runs: those of the reference workflow (`fixtures/reference-settings`),
/// which the method values were judged at. A set of small photos states other sizes in its
/// `settings.toml` (parameters by step kind, over these).
const SETTINGS: &str = r#"
match = { size = "1/4", guided_matching = "on", stationary_filter = "on" }
depth = { size = "1/2", filter = "keep_detail" }
decimate = { budget = 10000000 }
"#;

/// The step kinds with settings here, and those a run may end at ([`Options::last`]), in order.
const STEPS: [&str; 6] = ["match", "orient", "depth", "dense_cloud", "mesh", "decimate"];

/// A tie point is a ruler when at least this many photos see it …
const TIE_PHOTOS: usize = 3;
/// … over at least this angle, in degrees: a pixel's error then moves it by less than
/// [`TIE_OFF`] of its depth in any camera with a focal length of 600 pixels or more.
const TIE_ANGLE_DEG: f64 = 5.0;
/// A depth is off a tie point past this share of the tie point's depth.
const TIE_OFF: f64 = 0.02;

/// Half the distance of a seam pair and the shifts of its control pairs along the axis, pixels.
const SEAM_HALF: i64 = 2;
const SEAM_CONTROLS: [i64; 4] = [-8, -4, 4, 8];

/// What to run.
#[derive(Clone, Debug)]
pub struct Options {
    pub repo: PathBuf,
    /// The folder of the sets.
    pub sets: PathBuf,
    /// The kept projects (`projects/<set>`) and the results (`<label>/<set>.json`).
    pub out: PathBuf,
    pub label: String,
    /// Only these sets (all when none).
    pub only: Vec<String>,
    /// The last step kind to run: a trial of an earlier stage needs no later one. The rows of the
    /// stages after it stay empty.
    pub last: Option<String>,
    /// A project of the label's own (`fresh/<label>/<set>`), from the photos: for a change that
    /// has no new stage version or setting. A run that was stopped goes on where it was.
    pub fresh: bool,
    pub gpu: Option<String>,
}

/// The result of one set under one label.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetResult {
    pub set: String,
    /// Why the run, or a measure of it, gave nothing.
    pub problems: Vec<String>,
    pub values: BTreeMap<String, f64>,
}

/// The rows of the table: the value, its name in the table, and whether more is better (`None`:
/// neither).
const ROWS: &[(&str, &str, Option<bool>)] = &[
    ("photos", "photos", None),
    ("placed", "C3 photos placed (largest component)", Some(true)),
    ("components", "C3 components", None),
    ("rms_px", "C3 reprojection RMS, px", Some(false)),
    ("tie_points", "C3 tie points", Some(true)),
    ("maps_valid", "C5 valid share of the maps", Some(true)),
    ("maps_tie_covered", "C5 tie points with a depth", Some(true)),
    ("maps_tie_error", "C5 median error at them, of depth", Some(false)),
    ("maps_tie_off", "C5 share of them off by 2 %", Some(false)),
    ("depth_valid", "C5 truth: valid share", Some(true)),
    ("depth_correct", "C5 truth: correct share (0.5 %)", Some(true)),
    ("depth_false", "C5 truth: false share", Some(false)),
    ("depth_median", "C5 truth: median error, of depth", Some(false)),
    ("cloud_points", "C6 points", None),
    ("cloud_accuracy", "C6 truth: accuracy", Some(true)),
    ("cloud_completeness", "C6 truth: completeness", Some(true)),
    ("cloud_f", "C6 truth: F-score", Some(true)),
    ("faces", "C8 faces", None),
    ("largest_part", "C8 largest part's share", Some(true)),
    ("surface_tie_covered", "C8 tie points on the surface's image", Some(true)),
    ("surface_tie_error", "C8 median error at them, of depth", Some(false)),
    ("surface_tie_off", "C8 share of them off by 2 %", Some(false)),
    ("surface_accuracy", "C8 truth: accuracy", Some(true)),
    ("surface_completeness", "C8 truth: completeness", Some(true)),
    ("surface_f", "C8 truth: F-score", Some(true)),
    ("raster_observed", "C10 observed share of the raster", Some(true)),
    ("seam_net", "C10 seam step over its controls, grey", Some(false)),
    ("seam_pairs", "C10 seam pixels", None),
    ("seconds", "seconds of this run (kept stages are not run again)", None),
];

/// Runs the sets and writes each result as it is made; the table of the label.
pub fn run(o: &Options) -> Result<String, String> {
    let results = o.out.join(&o.label);
    std::fs::create_dir_all(&results).map_err(|e| format!("{}: {e}", results.display()))?;
    let sets = set_names(&o.sets)?;
    if let Some(unknown) = o.only.iter().find(|n| !sets.contains(n)) {
        return Err(format!("no set {unknown} in {} ({})", o.sets.display(), sets.join(", ")));
    }
    for set in sets.iter().filter(|s| o.only.is_empty() || o.only.contains(s)) {
        let result = run_set(o, set)?;
        let text = serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?;
        let path = results.join(format!("{set}.json"));
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    table(&o.out, &[&o.label])
}

/// The sets of the folder: every folder with its manifest.
fn set_names(sets: &Path) -> Result<Vec<String>, String> {
    let mut names: Vec<String> = std::fs::read_dir(sets)
        .map_err(|e| format!("{}: {e}", sets.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| sets.join(n).join(format!("{n}.toml")).is_file())
        .collect();
    names.sort();
    if names.is_empty() { Err(format!("{} holds no set", sets.display())) } else { Ok(names) }
}

fn run_set(o: &Options, set: &str) -> Result<SetResult, String> {
    let folder = o.sets.join(set);
    let manifest = manifest::load(&folder.join(format!("{set}.toml"))).map_err(|e| e.to_string())?;
    if manifest.used_for_tuning {
        return Err(format!("{set}: the manifest says the set was used for tuning"));
    }
    let fixture = Fixture::open(&manifest, &o.sets).map_err(|e| format!("{set}: {e}"))?;
    let input = fixture.pipeline_input();
    let mut params: BTreeMap<String, toml::Table> = toml::from_str(SETTINGS).map_err(|e| e.to_string())?;
    let own = folder.join("settings.toml");
    if own.is_file() {
        let text = std::fs::read_to_string(&own).map_err(|e| format!("{}: {e}", own.display()))?;
        let own: BTreeMap<String, toml::Table> =
            toml::from_str(&text).map_err(|e| format!("{}: {e}", own.display()))?;
        for (kind, values) in own {
            params.entry(kind).or_default().extend(values);
        }
    }
    if let Some(last) = &o.last {
        // The graph ends there, and settings of a step it does not have are refused.
        let at = |kind: &str| STEPS.iter().position(|s| *s == kind);
        params.retain(|kind, _| at(kind) <= at(last));
    }
    let options = GraphOptions {
        last_kind: Some(o.last.as_deref().unwrap_or("orthomosaic")),
        params: Some(&params),
        masks: input.mask_import(),
        camera_model: input.camera_model.as_deref(),
        gpu: o.gpu.as_deref(),
    };
    let projects = if o.fresh { o.out.join("fresh").join(&o.label) } else { o.out.join("projects") };
    let work = projects.join(set);
    let mut result = SetResult { set: set.into(), ..SetResult::default() };
    result.values.insert("photos".into(), input.eligible.len() as f64);
    // A request of its own each time: a run that was stopped is run again, on what it finished.
    let now =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?;
    let request = format!("{}-{}", o.label, now.as_secs());
    let run = match nightly::run_graph_kept(&o.repo, &input.photos, &work, &options, &request) {
        Ok(run) => run,
        Err(e) => {
            result.problems.push(format!("run: {e}"));
            return Ok(result);
        }
    };
    result.values.insert("seconds".into(), run.seconds);
    result.problems.extend(run.failure().map(|f| format!("run: {f}")));
    // The ingest always reads the folder again.
    if run.result.stages.iter().all(|s| s.stage == "c01" || s.reused.is_some()) {
        let note = "no stage was computed: these are the results of an earlier run (see --fresh)";
        result.problems.push(note.into());
    }
    measure(&fixture, &run, o.last.is_some(), &mut result);
    // The decoded photos of the run, up to 1 GB a photo of 53 megapixels: only the project is kept.
    let scratch = work.join("scratch");
    std::fs::remove_dir_all(&scratch).map_err(|e| format!("{}: {e}", scratch.display()))?;
    Ok(result)
}

/// Every measure of a run, also of one that ended early: its finished stages have their values.
/// `partial`: the run was cut on purpose, so a measure without its product is no problem.
fn measure(fixture: &Fixture, run: &RunOutput, partial: bool, result: &mut SetResult) {
    let check = |id: &str| {
        PHONE28_CHECKS
            .iter()
            .find(|c| c.id == id)
            .and_then(|c| c.check)
            .map_or_else(|| Measured::NotRun(format!("no check {id}")), |f| f(run, &[]))
    };
    let case = |id: &str| {
        MEASURE_CASES.iter().find(|c| c.id == id).and_then(|c| c.measure).map_or_else(
            || Measured::NotRun(format!("no measure {id}")),
            |f| f(&CaseInput { fixture, run: Some(run) }),
        )
    };
    let mut take = |what: &str, measured: Measured, names: &[(&str, &str)]| match measured {
        Measured::Values(v) => {
            for (from, to) in names {
                if let Some(x) = v.get(*from) {
                    result.values.insert((*to).to_string(), *x);
                }
            }
        }
        Measured::NotRun(_) if partial => {}
        Measured::Failed(e) | Measured::NotRun(e) => result.problems.push(format!("{what}: {e}")),
    };
    take(
        "poses",
        check("poses"),
        &[
            ("largest_component_images", "placed"),
            ("components", "components"),
            ("largest_rms_px", "rms_px"),
            ("tie_points", "tie_points"),
        ],
    );
    take("dense cloud", check("dense_cloud"), &[("points", "cloud_points")]);
    take("mesh", check("mesh"), &[("faces", "faces"), ("largest_part_share", "largest_part")]);
    take("orthomosaic", check("orthomosaic"), &[("observed_share", "raster_observed")]);
    let same = |names: &[&'static str]| names.iter().map(|n| (*n, *n)).collect::<Vec<_>>();
    take(
        "depth maps",
        map_values(run),
        &same(&[
            "maps_valid",
            "maps_tie_covered",
            "maps_tie_error",
            "maps_tie_off",
            "surface_tie_covered",
            "surface_tie_error",
            "surface_tie_off",
        ]),
    );
    take("seams", raster_seams(run), &same(&["seam_net", "seam_pairs"]));
    if fixture.manifest().geometry.is_some() {
        take(
            "depth truth",
            case("depth"),
            &[
                ("valid_share", "depth_valid"),
                ("correct_share", "depth_correct"),
                ("false_share", "depth_false"),
                ("relative_error_median", "depth_median"),
            ],
        );
        let scores = |stage: &str| {
            ["accuracy", "completeness", "f_score"]
                .map(|n| (n, format!("{stage}_{}", if n == "f_score" { "f" } else { n })))
        };
        for (id, stage) in [("dense_cloud", "cloud"), ("surface", "surface")] {
            let names = scores(stage);
            let names: Vec<(&str, &str)> = names.iter().map(|(a, b)| (*a, b.as_str())).collect();
            take(&format!("{stage} truth"), case(id), &names);
        }
    }
}

/// A photo's depth raster and the tie points it sees: how many, how many have a depth there, and
/// the relative errors of those.
fn at_ties(view: &View, depth: impl Fn(usize) -> Option<f64>, ties: &[Vector3<f64>]) -> (usize, Vec<f64>) {
    let mut seen = 0;
    let mut errors = Vec::new();
    for x in ties {
        let p = view.pose.scene_to_camera(x);
        let Some([u, v]) = view.project(&p) else { continue };
        let (u, v) = (u.round(), v.round());
        if u < 0.0 || v < 0.0 || u >= f64::from(view.width) || v >= f64::from(view.height) {
            continue;
        }
        seen += 1;
        if let Some(d) = depth(v as usize * view.width as usize + u as usize) {
            errors.push((d / p.z - 1.0).abs());
        }
    }
    (seen, errors)
}

/// The valid share of the depth maps (of all their pixels; a fisheye photo has several maps), and
/// the maps (C5) and the surface seen from the same views (C8) against the tie points of the
/// largest component that each photo supports: the share with a depth, the median relative error,
/// and the share off by more than [`TIE_OFF`]. A tie point's own error is in the values, alike for
/// two runs on the same orientation.
fn map_values(run: &RunOutput) -> Measured {
    use parallaxcraft_artifact::depth::DepthMap;
    use parallaxcraft_pipeline::stages::c05_depth::read_product;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_store::{ArtifactStore, READ_BUDGET};

    let o = match crate::cases::oriented(run) {
        Ok(o) => o,
        Err(m) => return m,
    };
    let Some(component) = o.largest() else { return Measured::NotRun("no component".into()) };
    let mut ties: BTreeMap<u64, Vec<Vector3<f64>>> = BTreeMap::new();
    for p in &component.points {
        if p.support.len() >= TIE_PHOTOS && p.angle_deg >= TIE_ANGLE_DEG {
            for image in &p.support {
                ties.entry(image.0).or_default().push(Vector3::from(p.x));
            }
        }
    }
    let surface = crate::cases::published_surface(run).ok();
    let header = match crate::cases::published(run, "c05") {
        Ok(h) => h,
        Err(m) => return m,
    };
    let project = match Project::open(&run.project, OpenMode::ReadOnly, "eval") {
        Ok(p) => p,
        Err(e) => return Measured::Failed(e.to_string()),
    };
    let product = match read_product(project.store(), &header) {
        Ok(p) => p,
        Err(e) => return Measured::Failed(format!("the depth product: {e}")),
    };
    // The bytes one after another (the store is not shared between threads), the work in parallel.
    let mut maps = Vec::new();
    for (image, hash) in &product.maps {
        match project.store().get(hash, &READ_BUDGET) {
            Ok(bytes) => maps.push((image.0, *hash, bytes)),
            Err(e) => return Measured::Failed(e.to_string()),
        }
    }
    // The valid pixels and the pixels of a map, and the tie points on the map and on the surface.
    type Sides = [(usize, Vec<f64>); 2];
    let per_map: Result<Vec<([usize; 2], Sides)>, String> = maps
        .par_iter()
        .map(|(image, hash, bytes)| {
            let map = DepthMap::decode(hash, bytes).map_err(|e| e.to_string())?;
            let (v, level) = (&map.header.view, map.levels.first().ok_or("a map without levels")?);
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
            let ties = ties.get(image).map_or(&[][..], Vec::as_slice);
            let of_map = at_ties(
                &view,
                |k| level.valid.get(k).copied().unwrap_or(false).then(|| f64::from(level.depth[k])),
                ties,
            );
            let of_surface = surface.as_ref().map_or((0, Vec::new()), |s| {
                let z = crate::same_input::measure::render(
                    &s.surface.positions,
                    &s.surface.faces,
                    view.width as usize,
                    view.height as usize,
                    |p| {
                        let x = view.pose.scene_to_camera(p);
                        view.project(&x).map(|[a, b]| (a, b, x.z))
                    },
                );
                at_ties(&view, |k| z.get(k).copied().filter(|d| *d > 0.0).map(f64::from), ties)
            });
            let valid = level.valid.iter().filter(|v| **v).count();
            Ok(([valid, level.valid.len()], [of_map, of_surface]))
        })
        .collect();
    let per_map = match per_map {
        Ok(p) => p,
        Err(e) => return Measured::Failed(e),
    };
    let mut values = BTreeMap::new();
    let [valid, pixels] = per_map.iter().fold([0, 0], |[v, n], (m, _)| [v + m[0], n + m[1]]);
    if pixels > 0 {
        values.insert("maps_valid".to_string(), valid as f64 / pixels as f64);
    }
    for (side, name) in ["maps", "surface"].into_iter().enumerate() {
        let seen: usize = per_map.iter().map(|(_, m)| m[side].0).sum();
        let mut errors: Vec<f64> = per_map.iter().flat_map(|(_, m)| m[side].1.iter().copied()).collect();
        if seen == 0 || errors.is_empty() {
            continue;
        }
        errors.sort_by(f64::total_cmp);
        let off = errors.len() - errors.partition_point(|e| *e <= TIE_OFF);
        values.insert(format!("{name}_tie_covered"), errors.len() as f64 / seen as f64);
        values.insert(format!("{name}_tie_error"), errors[errors.len() / 2]);
        values.insert(format!("{name}_tie_off"), off as f64 / errors.len() as f64);
    }
    Measured::Values(values)
}

/// [`seam_values`] of the run's orthomosaic.
fn raster_seams(run: &RunOutput) -> Measured {
    use parallaxcraft_pipeline::stages::c10_orthomosaic::open;
    use parallaxcraft_project::{OpenMode, Project};

    let header = match crate::cases::published(run, "c10") {
        Ok(h) => h,
        Err(m) => return m,
    };
    let read = || -> Result<BTreeMap<String, f64>, String> {
        let project = Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| e.to_string())?;
        let reader = open(project.store(), &header).map_err(|e| e.to_string())?;
        let (width, height) = (reader.manifest.grid.width, reader.manifest.grid.height);
        let (mut grey, mut source) = (Vec::new(), Vec::new());
        for y0 in (0..height).step_by(256) {
            let rows = reader.read_rows(y0, 256.min(height - y0)).map_err(|e| e.to_string())?;
            grey.extend(
                rows.rgb
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|[r, g, b]| 0.299 * f32::from(*r) + 0.587 * f32::from(*g) + 0.114 * f32::from(*b)),
            );
            // An observed pixel has state 2; the others have no photo.
            source.extend(rows.source.iter().zip(&rows.state).map(|(s, state)| (*state == 2).then_some(*s)));
        }
        Ok(seam_values(width as usize, height as usize, &grey, &source))
    };
    match read() {
        Ok(v) => Measured::Values(v),
        Err(e) => Measured::Failed(format!("the orthomosaic product: {e}")),
    }
}

/// The grey step across the seams of a raster beyond that of its content (`seam_net`): the median
/// step of the pixels [`SEAM_HALF`] either side of each change of photo, less the median step of
/// pairs as far apart [`SEAM_CONTROLS`] pixels along the same axis that lie in one photo. The
/// grey is smoothed first (a binomial kernel of about 1.5 pixels), so noise is no step.
pub fn seam_values(
    width: usize,
    height: usize,
    grey: &[f32],
    source: &[Option<u32>],
) -> BTreeMap<String, f64> {
    let smooth = smoothed(width, height, grey);
    let (w, h) = (width as i64, height as i64);
    let at = |x: i64, y: i64| (x >= 0 && y >= 0 && x < w && y < h).then(|| (y * w + x) as usize);
    let step = |a: usize, b: usize| (smooth[a] - smooth[b]).abs();
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let (mut seams, mut controls) = (Vec::new(), Vec::new());
            for x in 0..w {
                for (dx, dy) in [(1, 0), (0, 1)] {
                    let pixel = |k: i64| at(x + dx * k, y + dy * k);
                    let photo = |k: i64| pixel(k).and_then(|p| source[p]);
                    // The seam lies between the pixels 0 and 1; a pair is the pixels 1 - half and half.
                    let (Some(a), Some(b)) = (photo(0), photo(1)) else { continue };
                    let ends = |shift: i64| Some((pixel(shift + 1 - SEAM_HALF)?, pixel(shift + SEAM_HALF)?));
                    let Some((p, q)) = ends(0) else { continue };
                    if a == b || source[p].is_none() || source[q].is_none() {
                        continue;
                    }
                    seams.push(step(p, q));
                    for shift in SEAM_CONTROLS {
                        let Some((p, q)) = ends(shift) else { continue };
                        let first = source[p];
                        if first.is_some() && (2 - SEAM_HALF..=SEAM_HALF).all(|k| photo(shift + k) == first) {
                            controls.push(step(p, q));
                        }
                    }
                }
            }
            (seams, controls)
        })
        .collect();
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied().map(f64::from)
    };
    let (seams, controls): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    let seams = seams.concat();
    let mut values = BTreeMap::from([("seam_pairs".to_string(), seams.len() as f64)]);
    if let (Some(s), Some(c)) = (median(seams), median(controls.concat())) {
        values.insert("seam_net".into(), s - c);
    }
    values
}

/// The raster smoothed by a binomial kernel of 9 pixels each way (a deviation of 1.41 pixels),
/// edge pixels repeated.
fn smoothed(width: usize, height: usize, grey: &[f32]) -> Vec<f32> {
    const KERNEL: [f32; 9] = [1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0];
    let filter = |n: usize, k: usize, value: &dyn Fn(usize) -> f32| -> f32 {
        KERNEL.iter().enumerate().map(|(i, c)| c * value((k + i).saturating_sub(4).min(n - 1))).sum::<f32>()
            / 256.0
    };
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut across = vec![0.0f32; grey.len()];
    across.par_chunks_mut(width).zip(grey.par_chunks(width)).for_each(|(out, row)| {
        for (x, o) in out.iter_mut().enumerate() {
            *o = filter(width, x, &|k| row[k]);
        }
    });
    let mut out = vec![0.0f32; grey.len()];
    out.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = filter(height, y, &|k| across[k * width + x]);
        }
    });
    out
}

/// The table of one label, or of two side by side (`before → after`, the better and worse values
/// marked `+` and `-`), from the results that `out` holds.
pub fn table(out: &Path, labels: &[&str]) -> Result<String, String> {
    let mut results: Vec<BTreeMap<String, SetResult>> = Vec::new();
    for label in labels {
        let folder = out.join(label);
        let mut sets = BTreeMap::new();
        for entry in std::fs::read_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.extension().is_some_and(|x| x == "json") {
                let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                let r: SetResult =
                    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
                sets.insert(r.set.clone(), r);
            }
        }
        results.push(sets);
    }
    let [first, rest @ ..] = &results[..] else { return Err("no label".into()) };
    let after = rest.first();
    let sets: Vec<&String> = first.keys().filter(|s| after.is_none_or(|a| a.contains_key(*s))).collect();
    if sets.is_empty() {
        return Err(format!("{}: no set with a result of every label", labels.join(", ")));
    }
    let names: Vec<&str> = sets.iter().map(|s| s.as_str()).collect();
    let mut text =
        format!("| {} | {} |\n|---|{}\n", labels.join(" → "), names.join(" | "), "---|".repeat(sets.len()));
    for (key, name, more) in ROWS {
        let cells: Vec<String> = sets
            .iter()
            .map(|s| {
                let value =
                    |r: &BTreeMap<String, SetResult>| r.get(*s).and_then(|r| r.values.get(*key)).copied();
                match (value(first), after.map(value)) {
                    (a, None) => a.map_or_else(|| "–".into(), number),
                    (None, Some(None)) => "–".into(),
                    (a, Some(b)) => {
                        let show = |v: Option<f64>| v.map_or_else(|| "–".into(), number);
                        let (from, to) = (show(a), show(b));
                        let mark = match (a, b, more) {
                            (Some(a), Some(b), Some(more)) if from != to => {
                                if (b > a) == *more {
                                    " +"
                                } else {
                                    " -"
                                }
                            }
                            _ => "",
                        };
                        if from == to { from } else { format!("{from} → {to}{mark}") }
                    }
                }
            })
            .collect();
        if cells.iter().any(|c| c != "–") {
            let _ = writeln!(text, "| {name} | {} |", cells.join(" | "));
        }
    }
    for (label, sets) in labels.iter().zip(&results) {
        for r in sets.values() {
            for p in &r.problems {
                let _ = writeln!(text, "\n{label}, {}: {p}", r.set);
            }
        }
    }
    Ok(text)
}

/// Four significant digits; a whole number whole.
fn number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{v:.0}");
    }
    let digits = 3 - v.abs().log10().floor() as i32;
    format!("{v:.*}", digits.clamp(0, 9) as usize)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// A ramp with a step of 10 grey levels where the photo changes: the net step is the step's
    /// height after the smoothing, whatever the slope of the content; the same raster with one
    /// photo has no seam, and a step inside one photo is content. Guards the no-truth seam row.
    #[test]
    fn the_seam_step_is_the_step_at_a_change_of_photo_and_not_the_content() {
        let (w, h) = (64usize, 40usize);
        let raster = |step: f32| -> Vec<f32> {
            (0..w * h).map(|k| (k % w) as f32 * 2.0 + if k % w >= 32 { step } else { 0.0 }).collect()
        };
        let two: Vec<Option<u32>> = (0..w * h).map(|k| Some(u32::from(k % w >= 32))).collect();
        let v = seam_values(w, h, &raster(10.0), &two);
        assert_eq!(v["seam_pairs"], h as f64);
        assert!((v["seam_net"] - 7.1).abs() < 0.5, "{v:?}");
        assert!(seam_values(w, h, &raster(0.0), &two)["seam_net"].abs() < 1e-3);
        let one = seam_values(w, h, &raster(10.0), &vec![Some(0); w * h]);
        assert_eq!((one["seam_pairs"], one.get("seam_net")), (0.0, None));
    }

    /// Two labels side by side: a loss is marked as one whichever way the row counts, and a set
    /// that only one label ran is left out. Guards the reading of a before/after table.
    #[test]
    fn a_table_of_two_labels_marks_gains_and_losses_by_the_row() {
        let dir = tempfile::tempdir().unwrap();
        let put = |label: &str, set: &str, values: &[(&str, f64)]| {
            let r = SetResult {
                set: set.into(),
                problems: Vec::new(),
                values: values.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
            };
            std::fs::create_dir_all(dir.path().join(label)).unwrap();
            let text = serde_json::to_string(&r).unwrap();
            std::fs::write(dir.path().join(label).join(format!("{set}.json")), text).unwrap();
        };
        put("a", "x", &[("placed", 40.0), ("rms_px", 0.5), ("photos", 40.0)]);
        put("a", "y", &[("placed", 1.0)]);
        put("b", "x", &[("placed", 39.0), ("rms_px", 0.4), ("photos", 40.0)]);
        let t = table(dir.path(), &["a", "b"]).unwrap();
        assert!(t.contains("| 40 → 39 - |") && t.contains("| 0.5000 → 0.4000 + |"), "{t}");
        assert!(t.contains("| photos | 40 |") && !t.contains('y'), "{t}");
    }
}
