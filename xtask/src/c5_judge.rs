//! `cargo xtask scoreboard --c5` (bead pxc-8jlz): C5 judged the way the reference's depth maps
//! were judged, the minimum gate of every C5 change, as a section of the scoreboard.
//!
//! - **Exact truth** (the main verdict): C1 to C5 on `synthetic-ring24`, the scene the reference
//!   was measured on (AV-026), through the CLI with `--gpu auto`, matched and oriented as the
//!   reference workflow does (full size, 40,000 features, 4,000 tie points), the depth maps at
//!   1/2 and again at 1/4 on the same project; each judged by
//!   [`parallaxcraft_eval::depth_judge`]. Pass rule (AV-026, the band for a reimplementation):
//!   our valid share at most 1 point under the reference's, our error median and 90 % value at
//!   most 25 % above its.
//! - **One ruler on `phone-28`**: our C5 on the reference run's own orientation, our maps' pixels
//!   and the reference's stored maps' pixels against the reference's mesh, in its cloud cells
//!   ([`parallaxcraft_eval::same_input`], row `c05 ruler`; it needs the local reference project,
//!   `--psx`). Level when our far share is not above the reference's and our near pixels cover
//!   at least as much of its mesh.
//! - **C8 and C10 on the reference's input** (bead pxc-9i0e), in the same run: our surface on its
//!   depth maps and on our maps of its orientation, against its mesh; our orthomosaic on its
//!   mesh, plane and pixel. The scoreboard's C8 and C10 rows are judged by these.
//!
//! Heavy (a GPU run, minutes): `Swarm/jobs.py run --gpu`, with the task built in release (the
//! same-input part runs in this process): `cargo run --release -p xtask -- scoreboard --c5
//! --psx <reference .files folder>`. The run file is `<out>/c5/run.json`; the section is
//! rendered from it whenever the scoreboard is written. A part asked for that gives nothing to
//! judge ([`C5Run::missing`]) fails the task, after the document is written (pxc-uqtv).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The run folder under `--out`.
pub const FOLDER: &str = "c5";

/// The version of the run file.
pub const FORMAT: u32 = 1;

/// The scene of the exact-truth measure.
pub const RING: &str = "synthetic-ring24";

/// The C5 sizes of the ring measure.
pub const SIZES: [&str; 2] = ["1/2", "1/4"];

/// The reference's values on the ring (AV-026, 24 maps each): size, valid share, error median,
/// error 90 %, share within 1 %.
pub const RING_REFERENCE: [(&str, f64, f64, f64, f64); 2] =
    [("1/2", 0.936, 0.000_47, 0.0018, 0.9975), ("1/4", 0.943, 0.000_62, 0.0022, 0.992)];

/// The pass band (AV-026): valid share at most this under the reference's ...
pub const VALID_BAND: f64 = 0.01;
/// ... and the error median and 90 % value at most this factor of the reference's.
pub const ERROR_BAND: f64 = 1.25;

/// The C5 run file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct C5Run {
    pub format: u32,
    pub host: BTreeMap<String, String>,
    /// When the run started, in seconds since 1970.
    pub started: u64,
    /// The ring measure by C5 size, with the C5 stage's wall time (`c05_seconds`).
    pub ring: BTreeMap<String, BTreeMap<String, f64>>,
    /// The one-ruler row on `phone-28`: ours and the reference's maps.
    pub ruler: Option<Sides>,
    /// The one-ruler row of the C6 cloud made from those maps (bead pxc-qv33): the scoreboard's
    /// C6 row reads it, as its C5 row reads `ruler`.
    pub cloud: Option<Sides>,
    /// C8 on the reference's depth maps, against its mesh (bead pxc-9i0e): the scoreboard's C8
    /// row is judged by it.
    pub surface: Option<Sides>,
    /// C8 on our own maps of the reference's orientation, against its mesh.
    pub surface_ours: Option<Sides>,
    /// C10 on the reference's mesh, plane and pixel size: the scoreboard's C10 row is judged by
    /// it.
    pub ortho: Option<Sides>,
    /// What did not run, and why.
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sides {
    pub ours: BTreeMap<String, f64>,
    pub reference: BTreeMap<String, f64>,
    /// The wall time of our stage in this run, seconds.
    pub seconds: Option<f64>,
}

/// The ring workflow: C1 to C5 at the reference workflow's matching settings; the first run
/// creates the project and adds the photos, the second opens it (C1 to C4 reused). The box holds
/// every tie point: the measure is C5 over whole maps, and the reference does not cut its maps
/// at its region. The default box leaves out the far ground of this scene (pxc-dl14).
/// `PXC_C5_VARIANT` names the depth step's variant (a trial of variant a_b; the phone-28 ruler
/// reads it too), else the default.
fn ring_workflow(project: &Path, photos: &Path, size: &str, create: bool) -> String {
    let variant = std::env::var("PXC_C5_VARIANT").map(|v| format!(", variant = {v:?}")).unwrap_or_default();
    let mut s = format!(
        "version = 1\non_failure = \"stop\"\n\n[project]\npath = {:?}\nmode = \"{}\"\n\n",
        project.display().to_string(),
        if create { "create" } else { "open" }
    );
    if create {
        let _ = writeln!(
            s,
            "[[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n",
            photos.display().to_string()
        );
    }
    let _ = write!(
        s,
        "[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
         params = {{ size = \"full\", feature_limit = \"40000\", tie_point_limit = \"4000\" }}\n\n\
         [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n\n\
         [[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n\
         params = {{ box_points = \"all\" }}\n\n\
         [[step]]\nid = \"depth\"\nkind = \"depth\"\ninputs = [\"ingest\", \"orient\", \"frame\"]\n\
         params = {{ size = \"{size}\"{variant} }}\n"
    );
    s
}

/// The ring measure at each size, into `run`.
fn ring(repo: &Path, cli: &Path, folder: &Path, run: &mut C5Run) -> Result<(), String> {
    use parallaxcraft_eval::cases::{Measured, RunOutput};

    let manifest = parallaxcraft_eval::manifest::load_named(repo, RING).map_err(|e| e.to_string())?;
    let fixture = parallaxcraft_eval::fixture::Fixture::open(&manifest, repo).map_err(|e| e.to_string())?;
    let photos = fixture.pipeline_input().photos;
    let project = folder.join(format!("{RING}.pxc"));
    for (k, size) in SIZES.iter().enumerate() {
        let tag = size.replace('/', "-");
        let file = folder.join(format!("{RING}-{tag}.toml"));
        std::fs::write(&file, ring_workflow(&project, &photos, size, k == 0))
            .map_err(|e| format!("{}: {e}", file.display()))?;
        let (result, seconds) = crate::scoreboard::pipeline(
            cli,
            &file,
            &folder.join(format!("scratch-{tag}")),
            &folder.join("data"),
            &format!("c5-{RING}-{tag}"),
            &folder.join(format!("result-{tag}.json")),
        )?;
        let c05 = result.stages.iter().find(|s| s.stage == "c05");
        let c05_seconds = c05.and_then(|s| s.speed.as_ref()).map(|s| s.own_ms() as f64 / 1000.0);
        let output = RunOutput { project: project.clone(), result, seconds };
        match parallaxcraft_eval::depth_judge::judge_run(&fixture, &output) {
            Measured::Values(mut v) => {
                if let Some(t) = c05_seconds {
                    v.insert("c05_seconds".into(), t);
                }
                run.ring.insert((*size).into(), v);
            }
            Measured::Failed(why) | Measured::NotRun(why) => run.notes.push(format!("ring {size}: {why}")),
        }
    }
    // Run outputs are deleted (the record is the run file).
    let _ = std::fs::remove_file(&project);
    for f in [project.with_extension("files"), folder.join("data")] {
        let _ = std::fs::remove_dir_all(f);
    }
    for size in SIZES {
        let _ = std::fs::remove_dir_all(folder.join(format!("scratch-{}", size.replace('/', "-"))));
    }
    Ok(())
}

/// The rows on `phone-28` from the reference project's `.files` folder `psx`, into `run`: the
/// depth maps and the cloud made from them by the one ruler, then the surface and the
/// orthomosaic.
fn ruler(repo: &Path, psx: &Path, folder: &Path, run: &mut C5Run) -> Result<(), String> {
    use parallaxcraft_eval::same_input;

    let work = folder.join("same-input");
    let options = same_input::Options {
        reference: psx.to_path_buf(),
        photos: repo.join("fixtures/phone-28/photos"),
        work: work.clone(),
        size: "1/2".into(),
        exports: None,
        only: Some("ruler".into()),
        through_c08: false,
        c06_trials: Vec::new(),
        c05_params: Vec::new(),
    };
    let report = same_input::run(&options);
    let _ = std::fs::remove_dir_all(&work);
    let report = report?;
    let row = |stage: &str| report.rows.iter().find(|r| r.stage == stage);
    let r = row("c05 ruler").ok_or("the same-input run gave no one-ruler row")?;
    let mut ours = r.ours.clone();
    let mut reference = r.reference.clone();
    if let Some(c) = row("c05") {
        // The valid shares at level 0 of both sides, over our grid.
        ours.extend(c.ours.get("valid_share").map(|v| ("valid_share".to_string(), *v)));
        reference.extend(c.reference.get("valid_share").map(|v| ("valid_share".to_string(), *v)));
    }
    run.ruler = Some(Sides { ours, reference, seconds: row("c05").and_then(|c| c.seconds) });
    let mut notes = Vec::new();
    // A row that gave no product has no values, only the reason in its notes.
    let mut sides = |stage: &str| {
        let r = row(stage).filter(|r| r.seconds.is_some());
        if r.is_none() {
            let why = row(stage).or(row("c08 judge")).map_or("no such row".into(), |r| r.notes.join("; "));
            notes.push(format!("phone-28 {stage}: {why}"));
        }
        // A value that is not a number would be written as null, which the reader refuses.
        let finite = |m: &BTreeMap<String, f64>| {
            m.iter().filter(|(_, v)| v.is_finite()).map(|(k, v)| (k.clone(), *v)).collect()
        };
        r.map(|r| Sides { ours: finite(&r.ours), reference: finite(&r.reference), seconds: r.seconds })
    };
    run.cloud = sides("c06 ruler");
    run.surface = sides("c08 reference");
    run.surface_ours = sides("c08 ours");
    run.ortho = sides("c10 topmost");
    run.notes.extend(notes);
    Ok(())
}

/// Makes the C5 run: the ring through `cli`, the one ruler when `psx` is given; writes
/// `<out>/c5/run.json`.
pub fn run(repo: &Path, out: &Path, cli: &Path, psx: Option<&Path>) -> Result<PathBuf, String> {
    let folder = out.join(FOLDER);
    if folder.exists() {
        std::fs::remove_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    }
    std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut run = C5Run {
        format: FORMAT,
        host: crate::speed::host(),
        started: crate::scoreboard::now(),
        ..C5Run::default()
    };
    if let Err(e) = ring(repo, cli, &folder, &mut run) {
        run.notes.push(format!("ring: {e}"));
    }
    match psx {
        Some(psx) => {
            if let Err(e) = ruler(repo, psx, &folder, &mut run) {
                run.notes.push(format!("phone-28 one ruler: {e}"));
            }
        }
        None => run.notes.push("phone-28 one ruler: not run (no --psx)".into()),
    }
    let file = folder.join("run.json");
    let text = serde_json::to_string_pretty(&run).map_err(|e| e.to_string())?;
    std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(file)
}

impl C5Run {
    /// The parts of the run that gave nothing to judge, of those asked for: each ring size with
    /// no verdict; with `--psx` (`psx`), the one ruler with no verdict and each row on the
    /// reference's input with no product. Why is in `notes`.
    pub fn missing(&self, psx: bool) -> Vec<String> {
        let mut missing: Vec<String> = SIZES
            .iter()
            .filter(|size| self.ring.get(**size).and_then(|v| ring_passes(v, size)).is_none())
            .map(|size| format!("{RING} at {size}"))
            .collect();
        if psx {
            let rows = [
                ("phone-28 C5 one ruler", self.ruler.as_ref().and_then(ruler_level).is_some()),
                ("phone-28 C6 one ruler", self.cloud.is_some()),
                ("phone-28 C8 on the reference's maps", self.surface.is_some()),
                ("phone-28 C8 on our maps", self.surface_ours.is_some()),
                ("phone-28 C10", self.ortho.is_some()),
            ];
            missing.extend(rows.into_iter().filter(|(_, made)| !made).map(|(part, _)| part.to_string()));
        }
        missing
    }
}

/// Reads `<out>/c5/run.json`, if there is one.
pub fn read(out: &Path) -> Result<Option<C5Run>, String> {
    let file = out.join(FOLDER).join("run.json");
    if !file.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let run: C5Run = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    if run.format != FORMAT {
        return Err(format!("{}: format {} is not {FORMAT}", file.display(), run.format));
    }
    Ok(Some(run))
}

/// The ring verdict of one size: `Some(true)` passes the band, `Some(false)` fails it, `None`
/// when a value is missing.
pub fn ring_passes(values: &BTreeMap<String, f64>, size: &str) -> Option<bool> {
    let (_, valid, p50, p90, _) = RING_REFERENCE.iter().find(|r| r.0 == size)?;
    let v = |k: &str| values.get(k).copied();
    Some(
        v("valid_share")? >= valid - VALID_BAND
            && v("error_p50")? <= p50 * ERROR_BAND
            && v("error_p90")? <= p90 * ERROR_BAND,
    )
}

/// The one-ruler verdict: `Some(true)` when our far share is not above the reference's and our
/// coverage not below it.
pub fn ruler_level(s: &Sides) -> Option<bool> {
    let get = |m: &BTreeMap<String, f64>, k: &str| m.get(k).copied();
    Some(
        get(&s.ours, "ruler_far_share")? <= get(&s.reference, "ruler_far_share")?
            && get(&s.ours, "ruler_coverage")? >= get(&s.reference, "ruler_coverage")?,
    )
}

fn pct(v: Option<f64>, digits: usize) -> String {
    v.map_or("—".into(), |v| format!("{:.digits$} %", v * 100.0))
}

fn num(v: Option<f64>, digits: usize) -> String {
    v.map_or("—".into(), |v| format!("{v:.digits$}"))
}

fn words(pass: Option<bool>, yes: &str, no: &str) -> String {
    match pass {
        Some(true) => yes.into(),
        Some(false) => no.into(),
        None => "no verdict (a value is missing)".into(),
    }
}

/// The section of the scoreboard.
pub fn render(run: Option<&C5Run>) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "## C5 depth maps judged as the reference's were\n");
    let _ = writeln!(
        s,
        "The minimum gate of every C5 change (bead pxc-8jlz): until it passes, no C5 change is \
         judged by valid share or point counts. `cargo xtask scoreboard --c5` \
         (`xtask/src/c5_judge.rs`).\n\n\
         **Exact truth, `{RING}`** (the scene the reference was measured on). C1 to C5 through \
         the CLI on the GPU, matched at full size with 40,000 features and 4,000 tie points, the \
         depth maps at 1/2 and at 1/4. Per map, a 64 × 48 grid of pixels: the true depth on the \
         ray of the true camera at the map's size, our depth divided by the scale of the camera \
         centres' spread; the relative error pooled over all maps (`crates/eval/src/depth_judge.rs`). \
         The valid share counts every pixel of a map, mean over the 24 maps. The work volume holds \
         every tie point (`box_points = \"all\"`), because the reference does not cut its maps at \
         its region. The default box (`most`) leaves out the far ground of this scene, which runs \
         to the horizon: with it the valid share is 80.9 % at 1/2 and 80.7 % at 1/4, under the bar \
         (pxc-dl14). The reference's values are AV-026 (`plans/reference-facts/accuracy-verification.md`). It passes when our \
         valid share is at most {:.0} point under the reference's and our error median and 90 % \
         value are at most {:.0} % above its.\n",
        VALID_BAND * 100.0,
        (ERROR_BAND - 1.0) * 100.0
    );
    let Some(run) = run else {
        let _ = writeln!(s, "No run file yet.\n");
        return s;
    };
    for note in &run.notes {
        let _ = writeln!(s, "- {note}");
    }
    if !run.notes.is_empty() {
        s.push('\n');
    }
    let _ = writeln!(s, "| Size | Measure | Reference | Ours |\n| --- | --- | --- | --- |");
    for (size, valid, p50, p90, within) in RING_REFERENCE {
        let Some(v) = run.ring.get(size) else {
            let _ = writeln!(s, "| {size} | | | not run |");
            continue;
        };
        let g = |k: &str| v.get(k).copied();
        let rows: [(&str, Option<f64>, Option<f64>, usize); 7] = [
            ("valid share (mean over maps)", Some(valid), g("valid_share"), 1),
            ("relative error, median", Some(p50), g("error_p50"), 3),
            ("relative error, 90 %", Some(p90), g("error_p90"), 3),
            ("relative error, 99 %", None, g("error_p99"), 3),
            ("within 1 %", Some(within), g("within_1pct"), 2),
            ("within 5 %", None, g("within_5pct"), 2),
            ("maps", Some(24.0), g("maps"), 0),
        ];
        for (k, (label, r, o, d)) in rows.into_iter().enumerate() {
            let size_cell = if k == 0 { size } else { "" };
            let (rc, oc) = if label == "maps" { (num(r, d), num(o, d)) } else { (pct(r, d), pct(o, d)) };
            let _ = writeln!(s, "| {size_cell} | {label} | {rc} | {oc} |");
        }
        // A run file from before the normals were judged (pxc-fptu) has none.
        if let (Some(p50), Some(p90)) = (g("normal_deg_p50"), g("normal_deg_p90")) {
            let _ =
                writeln!(s, "| | normal to the truth's, median / 90 % (degrees) | | {p50:.1} / {p90:.1} |");
        }
        let _ = writeln!(s, "| | C5 time (s) | | {} |", num(g("c05_seconds"), 1));
        let _ = writeln!(s, "| | **verdict** | | **{}** |", words(ring_passes(v, size), "passes", "fails"));
    }
    // Where our pixels go.
    let reasons: Vec<&String> = run
        .ring
        .values()
        .flat_map(|v| v.keys())
        .filter(|k| k.starts_with("lost."))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if !reasons.is_empty() {
        let _ = writeln!(
            s,
            "\nOur pixels lost, as shares of all pixels of the maps (pass A's checks at the finest \
             level, the rest of pass A, the vote, small islands; from the run's counters):\n"
        );
        let mut head = String::from("| Loss |");
        let mut rule = String::from("| --- |");
        for size in run.ring.keys() {
            let _ = write!(head, " {size} |");
            rule.push_str(" --- |");
        }
        let _ = writeln!(s, "{head}\n{rule}");
        for k in reasons {
            let _ = write!(s, "| {} |", k.trim_start_matches("lost."));
            for v in run.ring.values() {
                let _ = write!(s, " {} |", pct(v.get(k).copied(), 2));
            }
            s.push('\n');
        }
    }
    let _ = writeln!(
        s,
        "\n**One ruler, `phone-28`.** Our C5 at 1/2 on the reference run's own orientation and \
         region (so the orientation's error stays out), and the reference's stored maps (level 0, \
         read into our grid): every valid pixel inside the work volume lifted, its distance to the \
         reference's mesh in the reference's cloud cell; far is over 2.5 cells. Coverage is the \
         share of the mesh's area that a near pixel lands on. Level when our far share is not \
         above the reference's and our coverage not below it. The far share is split into pixels \
         the other side's maps confirm (a depth within 1 % in a window of 6 pixels: real surface \
         that the mesh lacks) and the rest; the headline far share stays as it is. The median by \
         confidence is ours only (the reference stores none).\n"
    );
    let Some(sides) = &run.ruler else {
        let _ = writeln!(s, "Not run.\n");
        return s;
    };
    let _ = writeln!(s, "| Measure | Reference maps | Our maps |\n| --- | --- | --- |");
    let rows: [(&str, &str, bool, usize); 10] = [
        ("valid share at level 0 (mean over maps)", "valid_share", true, 1),
        ("pixels inside the work volume", "ruler_pixels", false, 0),
        ("share of valid pixels outside the work volume", "ruler_outside_share", true, 2),
        ("far share (over 2.5 cells)", "ruler_far_share", true, 2),
        ("  of it: the other side's maps hold the same depth (1 %, 6 px)", "ruler_far_confirmed", true, 2),
        ("  of it: not confirmed by the other side's maps", "ruler_far_unconfirmed", true, 2),
        ("coverage of the mesh by near pixels", "ruler_coverage", true, 2),
        ("distance, median (cells)", "ruler_median_cells", false, 2),
        ("distance, 90 % (cells)", "ruler_p90_cells", false, 2),
        ("near pixels", "ruler_near_pixels", false, 0),
    ];
    for (label, key, share, d) in rows {
        let (r, o) = (sides.reference.get(key).copied(), sides.ours.get(key).copied());
        let (rc, oc) = if share { (pct(r, d), pct(o, d)) } else { (num(r, d), num(o, d)) };
        let _ = writeln!(s, "| {label} | {rc} | {oc} |");
    }
    let by_conf: Vec<String> = ["2", "3", "4", "5", "6up"]
        .iter()
        .filter_map(|c| {
            let v = sides.ours.get(&format!("ruler_median_cells_conf_{c}"))?;
            Some(format!("{} {v:.2}", c.replace("up", "+")))
        })
        .collect();
    let _ = writeln!(s, "| distance median by our confidence (cells) | — | {} |", by_conf.join(", "));
    let _ = writeln!(s, "| our C5 time (s) | | {} |", num(sides.seconds, 1));
    let _ = writeln!(s, "| **verdict** | | **{}** |\n", words(ruler_level(sides), "level", "behind"));
    render_surface(&mut s, run);
    s
}

/// The section of C8 and C10 in the same judging run (bead pxc-9i0e).
fn render_surface(s: &mut String, run: &C5Run) {
    if run.surface.is_none() && run.surface_ours.is_none() && run.ortho.is_none() {
        return;
    }
    let _ = writeln!(s, "## C8 surface and C10 orthomosaic on the reference's input\n");
    let _ = writeln!(
        s,
        "From the same run, after the one ruler: the values that judge the C8 and C10 rows above. \
         C8 runs on the reference's depth maps, like for like with its mesh, and on our own maps of \
         its orientation; accuracy is the share of our vertices within 2 of its cloud cells of its \
         mesh, completeness the share of its vertices within 2 cells of ours. The bar (owner, \
         pxc-b7i0) is set for its maps: largest part and area hold on our maps too, accuracy there \
         is shown only, because its mesh is made from its own maps and the C5 row judges the \
         difference of the maps. The rows by area take points spread evenly over each surface, so \
         they do not depend on how many faces a mesh has where it is flat; they are lower because \
         the coarse parts that close space few photos saw hold much area and few vertices, and the \
         two surfaces close it in different places. C10 runs on its mesh, plane and pixel size, \
         with our default top surface.\n"
    );
    let bars = [crate::scoreboard::SURFACE_PART_BAR, crate::scoreboard::SURFACE_AREA_BAR];
    let bar = |v: f64| format!("at least {:.0} %", v * 100.0);
    let _ = writeln!(
        s,
        "| C8 | Reference | Ours on its maps | Ours on our maps | Bar |\n| --- | --- | --- | --- | --- |"
    );
    let reference = run.surface.as_ref().or(run.surface_ours.as_ref());
    let cell = |side: Option<&Sides>, key: &str, share: bool, digits: usize| {
        let v = side.and_then(|s| s.ours.get(key).copied());
        if share { pct(v, digits) } else { num(v, digits) }
    };
    let rows: [(&str, &str, bool, usize, String); 13] = [
        ("faces", "faces", false, 0, String::new()),
        ("parts", "parts", false, 0, String::new()),
        ("share of the faces in the largest part", "largest_part_share", true, 2, bar(bars[0])),
        ("area (units² of its project)", "area", false, 2, format!("{} of the reference's", bar(bars[1]))),
        (
            "accuracy: within 2 cells",
            "accuracy_cells_within_2",
            true,
            2,
            format!("{}, on its maps", bar(crate::scoreboard::SURFACE_ACCURACY_BAR)),
        ),
        ("accuracy, median (cells)", "accuracy_cells_median", false, 2, String::new()),
        ("accuracy, 90 % (cells)", "accuracy_cells_p90", false, 2, String::new()),
        ("completeness: within 2 cells", "completeness_cells_within_2", true, 2, String::new()),
        ("completeness, 90 % (cells)", "completeness_cells_p90", false, 2, String::new()),
        ("accuracy by area: within 2 cells", "accuracy_by_area_within_2", true, 2, String::new()),
        ("accuracy by area, median (cells)", "accuracy_by_area_median", false, 2, String::new()),
        ("completeness by area: within 2 cells", "completeness_by_area_within_2", true, 2, String::new()),
        ("completeness by area, median (cells)", "completeness_by_area_median", false, 2, String::new()),
    ];
    for (label, key, share, digits, bar) in rows {
        let r = reference.and_then(|s| s.reference.get(key).copied());
        let r = if share { pct(r, digits) } else { num(r, digits) };
        let (a, b) = (
            cell(run.surface.as_ref(), key, share, digits),
            cell(run.surface_ours.as_ref(), key, share, digits),
        );
        let _ = writeln!(s, "| {label} | {r} | {a} | {b} | {bar} |");
    }
    let time = |side: &Option<Sides>| num(side.as_ref().and_then(|s| s.seconds), 1);
    let _ =
        writeln!(s, "| time in this run (s) | | {} | {} | |", time(&run.surface), time(&run.surface_ours));
    let Some(o) = &run.ortho else {
        let _ = writeln!(s, "\nC10: not run.\n");
        return;
    };
    let _ = writeln!(s, "\n| C10 | Reference | Ours |\n| --- | --- | --- |");
    let rows: [(&str, &str, bool, usize); 7] = [
        ("pixel size (units of its project)", "pixel", false, 9),
        ("observed pixels", "observed", false, 0),
        ("pixels that both observe", "pixels_both_observed", false, 0),
        ("pixels that only the reference observes", "pixels_reference_only", false, 0),
        ("same photo, share of the pixels of both", "winner_same_share", true, 1),
        ("colour difference, median (of 255, mean of the channels)", "pixel_colour_diff_median", false, 1),
        ("colour difference, 90 %", "pixel_colour_diff_p90", false, 1),
    ];
    for (label, key, share, digits) in rows {
        let show = |v: Option<f64>| if share { pct(v, digits) } else { num(v, digits) };
        let (r, v) = (show(o.reference.get(key).copied()), show(o.ours.get(key).copied()));
        let _ = writeln!(s, "| {label} | {r} | {v} |");
    }
    let _ = writeln!(s, "| time in this run (s) | | {} |\n", num(o.seconds, 1));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pass band of AV-026, at its edges: one point under the valid share passes, a little
    /// more fails; 25 % above the error median passes, a little more fails.
    #[test]
    fn ring_band_edges() {
        let ok = |valid: f64, p50: f64, p90: f64| {
            let v = BTreeMap::from([
                ("valid_share".to_string(), valid),
                ("error_p50".to_string(), p50),
                ("error_p90".to_string(), p90),
            ]);
            ring_passes(&v, "1/2")
        };
        assert_eq!(ok(0.9265, 0.000_587, 0.002_249), Some(true));
        assert_eq!(ok(0.9255, 0.000_587, 0.002_249), Some(false));
        assert_eq!(ok(0.99, 0.000_59, 0.0001), Some(false));
        assert_eq!(ok(0.99, 0.0001, 0.00226), Some(false));
        assert_eq!(ring_passes(&BTreeMap::new(), "1/2"), None);
    }

    /// A part asked for that gave nothing to judge is missing, and fails the task (pxc-uqtv: the
    /// rings did not run and the command still passed): a ring size with no values or no verdict;
    /// the phone-28 rows only when `--psx` asked for them.
    #[test]
    fn a_part_with_nothing_to_judge_is_missing() {
        let judged = BTreeMap::from([
            ("valid_share".to_string(), 0.95),
            ("error_p50".to_string(), 0.0005),
            ("error_p90".to_string(), 0.002),
        ]);
        let mut run = C5Run::default();
        run.ring.insert("1/2".into(), judged);
        run.ring.insert("1/4".into(), BTreeMap::from([("maps".to_string(), 24.0)]));
        assert_eq!(run.missing(false), [format!("{RING} at 1/4")]);
        assert_eq!(run.missing(true).len(), 6);
        let level =
            BTreeMap::from([("ruler_far_share".to_string(), 0.1), ("ruler_coverage".to_string(), 0.5)]);
        run.ruler = Some(Sides { ours: level.clone(), reference: level, seconds: None });
        run.cloud = Some(Sides::default());
        assert_eq!(
            run.missing(true)[1..],
            ["phone-28 C8 on the reference's maps", "phone-28 C8 on our maps", "phone-28 C10"]
        );
    }
}
