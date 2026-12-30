//! `cargo xtask measure <stage>` (bead pxc-n4or): one command per stage that prints its key
//! numbers, ours beside the reference's, and writes them as JSON, so that a change to a function
//! is measured before and after (`Swarm/AGENTS.md`, "Measure what changes a function").
//!
//! - `c23`: C1 to C3 on `phone-28` from its photos through the CLI (`--gpu auto`), at each
//!   `--size` (1/4, the reference run's size, the default; more sizes run in order on the same project), and on `synthetic-ring24` at
//!   the reference workflow's matching settings. On `phone-28`: oriented photos, tie points,
//!   projections, reprojection RMS and f; the camera centres and rotations against the
//!   reference run's after one similarity fit, the rotations also in units of our own rotation
//!   uncertainty (each photo's sigma and Mahalanobis distance, and the verdict: no photo beyond
//!   the bound, pxc-hqc8); the tie points of each photo and of each photo
//!   pair against the reference's ([`parallaxcraft_eval::stage_measure`]). On the ring: the
//!   camera centres and rotations against the exact truth.
//! - `c5`: our C5 at 1/2 (another size by `--param size=`, the reference's maps then lifted on
//!   their own grid, pxc-32da) on the reference run's orientation of a set, judged against the
//!   reference's maps and mesh: the `c05` row (valid shares, agreement with its maps) and the one
//!   ruler (far share, coverage, median and 90 % distance in its cloud cells, also by area: each
//!   pixel weighted by the surface it stands for, so far pixels count as C8 sees them, pxc-upea;
//!   [`parallaxcraft_eval::same_input::c05_judge`]). `--photos` names another set than
//!   `phone-28` with its reference project (`--psx`), as `gopro-415`; `--part run` (GPU) and
//!   `--part judge` (CPU) split a large set into two jobs.
//! - `c6`, `c8`: C6 or C8 alone on the kept same-input project of `phone-28`
//!   ([`parallaxcraft_eval::same_input::replay`]): the reference run's orientation, our C5 at
//!   1/2 on it, and the reference's own maps. Each stage runs on the reference's maps and on
//!   ours, measured against the reference's mesh and cloud. C6: points, points per valid sample,
//!   correct points (two or more views, within 2.5 cells of the mesh) and the mesh they cover,
//!   median and 90 % distance. C8: faces, parts, the largest part's share, area, accuracy and
//!   completeness, and both surfaces against the reference's triangulated tie points (`ties_*`,
//!   paired with a 95 % interval: a ruler neither surface made, pxc-ivmi). `c8` also runs C8 on a
//!   kept C1 to C5 project of `phone-42-checker` through the CLI, judged by its board
//!   ([`parallaxcraft_eval::board::surface_check`]: the board's area share, flatness). The phone-28
//!   part needs the reference project (`--psx`). `c6 --photos` (and `c8 --photos`, instead of its phone-28 and checker parts) runs the stage on
//!   another set with its reference project, as `gopro-415`, in a kept same-input project of
//!   that set: `--part setup` makes only that project (resumable), `--part run` (GPU) runs the
//!   stage and keeps what each input made (`project/measure-runs/`), and `--part judge` (CPU)
//!   measures that without running the stage again, with any binary; `--job <n>`
//!   with one `--input` judges a job of the project instead (one cut before it kept its mark).
//!   Without `--part`, each input runs and is measured in turn.
//!
//! - `c9` (bead pxc-65si): C9 alone on the surfaces that `c8 --photos --part run` kept in the
//!   kept same-input project of a set (`--photos`, `--psx`), one per `--input`, at the set's
//!   pinned budget (`[c09] budget`; `--param budget=<faces>` with `--why` for another), on the
//!   CPU (its colour tasks too). Measured against the full surface it decimated (by area both
//!   ways, its most bent tenth, open borders, parts) and against the reference's mesh beside the
//!   full surface ([`parallaxcraft_eval::same_input::decimation`]); its time with the decimation
//!   task's own laps. `--part run` and `--part judge` split it as for `c8`.
//!
//! **Rows survive.** Each input's row is written into the record as soon as that input ends,
//! with a `partial` note until the whole record replaces it: a run that dies keeps the rows of
//! the inputs that ended. A long stage prints a progress line every 30 s (stage, tasks done of
//! planned, elapsed).
//! - `c10`: C10 on the reference run's mesh, cameras, plane and pixel size (`--psx`; `--photos`
//!   for another set than `phone-28`, as `gopro-415`), the default top surface: the row `c10
//!   topmost` the scoreboard judges C10 by: pixels observed, pixels both observe, the same photo
//!   chosen, the colour difference per pixel (pxc-7o3a). It needs no C5 to C9. The recorded
//!   reference projects of `phone-28` and `phone-42-checker` have world frames tilted from
//!   gravity (106.6 and 16.8 degrees), so their orthomosaics are side views: give `--psx` their
//!   levelled copies, the same projects with only the world frame turned level and the
//!   orthomosaic made again (pxc-yeyx). The record's `reader reference_frame_tilt_deg` is the
//!   angle, and each row says so past 1 degree.
//! - `compare <a.json> <b.json>`: two runs of one stage side by side.
//!
//! **No drift between settings** (pxc-kq0w, the rule "No drift between settings when
//! measuring"). A record holds the fully resolved settings of every stage it ran (each step value
//! with its default filled in and each task kind's method values, as the engine resolved them),
//! the node's CPU, memory and GPU-memory budgets with where each came from, the GPU setting and
//! device, and the hashes of the binaries that ran. `compare` lists every difference in them; any
//! difference but the settings declared under test (`--change <name>`) makes the comparison
//! void, in its output and its exit status. A run judged against the reference must have the
//! set's pinned settings (`fixtures/reference-settings/<set>.toml`, those of the reference run):
//! one with other settings is refused unless `--why` says why (the reason goes in the record).
//!
//! The table shows the headline measures and the stage's time; the JSON has every measure.
//!
//! `c8 --part phone-28` or `--part checker` runs one of its two parts, and `--input ours` one of
//! the two inputs of `c6` and `c8`: one GPU job each when the machine is loaded (a GPU job
//! stops at 15 minutes).
//!
//! **Kept inputs.** The first `c6` or `c8` makes `<out>/kept-same-input` (the reference's maps and
//! our C5, about 10 minutes on the GPU) and `c8` makes `<out>/kept-checker` (C1 to C5, more than
//! one GPU job: a run stopped half way goes on where it stopped); later runs reuse them
//! (`--fresh` makes them again). Each run copies a kept project and runs its stage in the copy,
//! where it never ran before: nothing comes from a task cache, so a changed method is measured
//! even without a new kind version. The copy is deleted after the run; the record
//! is the JSON, `<out>/<stage>/<label>.json` (the label defaults to the commit).
//!
//! Heavy (the GPU, minutes): run it through `Swarm/jobs.py run --gpu`, with the task and the CLI
//! built in release (`cargo build --release -p parallaxcraft-cli -p xtask`, then
//! `target/release/xtask measure c23 --cli target/release/parallaxcraft-cli`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use parallaxcraft_commands::CommandResult;
use parallaxcraft_eval::cases::{Measured, RunOutput};
use parallaxcraft_eval::same_input::{ReplayPart, Row};
use serde::{Deserialize, Serialize};

/// The version of the record (2: the resolved settings, pxc-kq0w; a record of 1 does not compare).
pub const FORMAT: u32 = 2;

/// The ring scene of the C2+C3 truth.
const RING: &str = "synthetic-ring24";

/// The checker fixture of the C8 board measure.
const CHECKER: &str = parallaxcraft_eval::board::CHECKER;

/// What to run.
#[derive(Debug, Clone)]
pub struct Options {
    pub repo: PathBuf,
    pub out: PathBuf,
    pub cli: Option<PathBuf>,
    /// The reference project's `.files` folder (`c6`, `c8`).
    pub psx: Option<PathBuf>,
    pub label: Option<String>,
    /// Make the kept inputs again.
    pub fresh: bool,
    /// `c23`: the match sizes.
    pub sizes: Vec<String>,
    /// `c6`, `c8`: `reference`, `ours` (default both).
    pub inputs: Vec<String>,
    /// `c23` (the match step), `c6`, `c8`: step parameters `name=value`.
    pub params: Vec<String>,
    /// `c8`: `phone-28` or `checker` alone (default both); `c5`: `run` or `judge` alone.
    pub part: Option<String>,
    /// `c5`: the photos of the set of `psx` (default `fixtures/phone-28/photos`).
    pub photos: Option<PathBuf>,
    /// `c6 --photos --part judge`: the job of the kept project to judge (default: the last run
    /// of each input).
    pub job: Option<u64>,
    /// Why a run judged against the reference has other settings than the set's pinned ones;
    /// without it such a run is refused.
    pub why: Option<String>,
}

/// One run of one stage's measure.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Record {
    pub format: u32,
    /// `c23`, `c5`, `c6`, `c8`.
    pub stage: String,
    pub label: String,
    /// The commit of the checkout (`-dirty` with uncommitted changes).
    pub commit: String,
    /// When the run started, seconds since 1970.
    pub started: u64,
    /// The whole command, seconds.
    pub seconds: f64,
    pub host: BTreeMap<String, String>,
    /// The kept input: its commit and when it was made.
    #[serde(default)]
    pub kept: BTreeMap<String, String>,
    pub rows: Vec<Row>,
    pub notes: Vec<String>,
    /// The resolved settings of each run, as `<run>/<stage>/<name>` (`<stage>` `run`: the GPU,
    /// the device and the node's budgets with their sources), and the hashes of the binaries
    /// that ran, as `binary/<name>` (pxc-kq0w).
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
    /// The runs of the record by their name in `settings`: the set each ran on and what judged
    /// it (`reference` or `truth`).
    #[serde(default)]
    pub runs: BTreeMap<String, RunOf>,
}

/// What a run of a record ran on and was judged against.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunOf {
    pub set: String,
    /// `reference` (its pinned settings are required) or `truth`.
    pub against: String,
}

/// A run's name as a key part: no `/` (`phone-28 1/4` → `phone-28 1-4`).
fn run_key(run: &str) -> String {
    run.replace('/', "-")
}

/// Puts the resolved settings of a CLI result into `out` as `<run>/<stage>/<name>`, and its run
/// settings as `<run>/run/<name>`.
pub fn cli_settings(out: &mut BTreeMap<String, String>, run: &str, result: &CommandResult) {
    let run = run_key(run);
    for (k, v) in &result.run_settings {
        out.insert(format!("{run}/run/{k}"), v.clone());
    }
    for stage in &result.stages {
        for (k, v) in &stage.settings {
            out.insert(format!("{run}/{}/{k}", stage.stage), v.clone());
        }
    }
}

/// The BLAKE3 hash of a file (a binary that ran), or why it is not known.
pub fn file_hash(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) => blake3::hash(&bytes).to_hex().to_string(),
        Err(e) => format!("unreadable: {e}"),
    }
}

/// The pinned settings of a set: by stage, by name.
type Pinned = BTreeMap<String, BTreeMap<String, String>>;

/// The pinned settings of `set` (`<repo>/fixtures/reference-settings/<set>.toml`).
fn pinned(repo: &Path, set: &str) -> Result<Pinned, String> {
    let file = repo.join("fixtures/reference-settings").join(format!("{set}.toml"));
    let text = std::fs::read_to_string(&file).map_err(io(&file))?;
    toml::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))
}

/// How the settings of the run `run` in `settings` differ from `pinned`: a value that differs,
/// or a pinned name missing from a stage that ran.
fn pin_differences(settings: &BTreeMap<String, String>, run: &str, pinned: &Pinned) -> Vec<String> {
    let prefix = format!("{run}/");
    let mut ran = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for (key, value) in settings.iter().filter(|(k, _)| k.starts_with(&prefix)) {
        let Some((stage, name)) = key[prefix.len()..].split_once('/') else { continue };
        ran.insert(stage.to_string());
        if let Some(want) = pinned.get(stage).and_then(|p| p.get(name))
            && want != value
        {
            out.push(format!("{key} = {value}, pinned {want}"));
        }
    }
    for stage in &ran {
        for (name, want) in pinned.get(stage).into_iter().flatten() {
            if !settings.contains_key(&format!("{prefix}{stage}/{name}")) {
                out.push(format!("{prefix}{stage}/{name} not recorded, pinned {want}"));
            }
        }
    }
    out
}

/// Checks each run of a record against its set's pinned settings. A run judged against the
/// reference with other settings is refused (an error) unless `why` says why (then a note); a
/// run judged against truth gets a note.
fn check_pinned(repo: &Path, record: &mut Record, why: Option<&str>) -> Result<(), String> {
    let mut refused = Vec::new();
    for (run, of) in record.runs.clone() {
        let pinned = match pinned(repo, &of.set) {
            Ok(p) => p,
            Err(e) if of.against == "reference" => return Err(format!("{run}: no pinned settings: {e}")),
            Err(_) => continue,
        };
        let diffs = pin_differences(&record.settings, &run, &pinned);
        if diffs.is_empty() {
            continue;
        }
        let line = format!("{run}: settings other than the pinned ones of {}: {}", of.set, diffs.join("; "));
        match (of.against.as_str(), why) {
            ("reference", None) => refused.push(line),
            ("reference", Some(why)) => record.notes.push(format!("{line} (why: {why})")),
            _ => record.notes.push(line),
        }
    }
    if refused.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "refused: a run judged against the reference with other settings than the pinned ones \
             (give --why to measure it anyway): {}",
            refused.join(" | ")
        ))
    }
}

/// Before a run: the `--param` and `--size` values that differ from the pinned settings of the
/// set judged against the reference, for `stage` (refused without `--why`, as after the run;
/// this spares the run).
fn precheck(o: &Options, set: &str, stage: &str, given: &[(String, String)]) -> Result<(), String> {
    if o.why.is_some() {
        return Ok(());
    }
    let pinned = pinned(&o.repo, set)?;
    let Some(pins) = pinned.get(stage) else { return Ok(()) };
    let diffs: Vec<String> = given
        .iter()
        .filter_map(|(k, v)| {
            pins.get(k).filter(|want| *want != v).map(|want| format!("{stage} {k} = {v}, pinned {want}"))
        })
        .collect();
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "refused: {set} is judged against the reference, and these differ from its pinned settings \
             (give --why to measure it anyway): {}",
            diffs.join("; ")
        ))
    }
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").current_dir(repo).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The commit of the checkout, `-dirty` when it has uncommitted changes.
fn commit(repo: &Path) -> String {
    let head = git(repo, &["rev-parse", "--short=10", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(repo, &["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
    if dirty { format!("{head}-dirty") } else { head }
}

/// Copies the folder `from` to `to` (made; files copied, not linked: a run appends to the
/// project's logs).
fn copy_dir(from: &Path, to: &Path) -> Result<(), String> {
    std::fs::create_dir_all(to).map_err(io(to))?;
    for entry in std::fs::read_dir(from).map_err(io(from))? {
        let entry = entry.map_err(io(from))?;
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        let kind = entry.file_type().map_err(io(&src))?;
        if kind.is_dir() {
            copy_dir(&src, &dst)?;
        } else if kind.is_file() {
            std::fs::copy(&src, &dst).map_err(io(&src))?;
        }
    }
    Ok(())
}

fn remove(path: &Path) {
    if path.is_dir() {
        let _ = std::fs::remove_dir_all(path);
    } else {
        let _ = std::fs::remove_file(path);
    }
}

/// The CLI result of the pipeline file `text` on the project `<folder>/<name>.pxc`; `request`
/// names the job (one per run of a project: an id names one request).
fn pipeline(
    cli: &Path,
    folder: &Path,
    name: &str,
    request: &str,
    text: &str,
) -> Result<(RunOutput, f64), String> {
    let file = folder.join(format!("{name}.toml"));
    std::fs::write(&file, text).map_err(io(&file))?;
    let project = folder.join(format!("{name}.pxc"));
    let (result, seconds) = crate::scoreboard::pipeline(
        cli,
        &file,
        &folder.join("scratch"),
        &folder.join("data"),
        &format!("measure-{request}"),
        &folder.join(format!("{name}-result.json")),
    )?;
    Ok((RunOutput { project, result, seconds }, seconds))
}

/// The pipeline file of `project` (`create`: made, the photos of `photos` added) with `steps`.
fn workflow(project: &Path, create: Option<&Path>, steps: &str) -> String {
    let mut s = format!(
        "version = 1\non_failure = \"stop\"\n\n[project]\npath = {:?}\nmode = \"{}\"\n\n",
        project.display().to_string(),
        if create.is_some() { "create" } else { "open" }
    );
    if let Some(photos) = create {
        let _ = writeln!(
            s,
            "[[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n",
            photos.display().to_string()
        );
    }
    s.push_str(steps);
    s
}

/// C1 to C3 at the match parameters `params` (an inline TOML table's body).
fn c13_steps(params: &str) -> String {
    format!(
        "[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\nparams = {{ {params} }}\n\n\
         [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n"
    )
}

/// `c23`: the match step parameters `name=value` of `--param`, as more entries of its inline table.
fn match_params(params: &[String]) -> Result<String, String> {
    let mut out = String::new();
    for p in params {
        let (k, v) = p.split_once('=').ok_or(format!("--param {p}: name=value"))?;
        let _ = write!(out, ", {k} = {v:?}");
    }
    Ok(out)
}

/// The seconds of each stage of a CLI result that ran (not reused), as `<stage>_seconds` and
/// summed in the row's time; a note for each reused one.
fn stage_seconds(run: &RunOutput, stages: &[&str], row: &mut Row) {
    for s in run.result.stages.iter().filter(|s| stages.contains(&s.stage.as_str())) {
        if let Some(from) = &s.reused {
            row.notes.push(format!("{} reused from {from}", s.stage));
        } else if let Some(speed) = &s.speed {
            let seconds = speed.own_ms() as f64 / 1000.0;
            row.ours.insert(format!("{}_seconds", s.stage), seconds);
            row.seconds = Some(row.seconds.unwrap_or(0.0) + seconds);
        }
        if s.outcome != "ok" {
            row.notes.push(format!("{}: {} {}", s.stage, s.outcome, s.reason.as_deref().unwrap_or("")));
        }
    }
}

fn c23(o: &Options, cli: &Path, record: &mut Record) -> Result<(), String> {
    let folder = o.out.join("c23").join("run");
    remove(&folder);
    std::fs::create_dir_all(&folder).map_err(io(&folder))?;
    let manifest =
        parallaxcraft_eval::manifest::load_named(&o.repo, "phone-28").map_err(|e| e.to_string())?;
    let fixture =
        parallaxcraft_eval::fixture::Fixture::open(&manifest, &o.repo).map_err(|e| e.to_string())?;
    let comparison = fixture.comparison();
    let photos = fixture.pipeline_input().photos;
    let project = folder.join("phone-28.pxc");
    let extra = match_params(&o.params)?;
    for size in &o.sizes {
        let mut given = parse_params(&o.params)?;
        given.push(("size".into(), size.clone()));
        precheck(o, "phone-28", "c02", &given)?;
    }
    record.settings.insert("binary/cli".into(), file_hash(cli));
    for (k, size) in o.sizes.iter().enumerate() {
        let create = (k == 0).then_some(photos.as_path());
        let text = workflow(&project, create, &c13_steps(&format!("size = \"{size}\"{extra}")));
        let request = format!("phone-28-{}", size.replace('/', "-"));
        let (run, _) = pipeline(cli, &folder, "phone-28", &request, &text)?;
        let name = run_key(&format!("phone-28 {size}"));
        cli_settings(&mut record.settings, &name, &run.result);
        record.runs.insert(name, RunOf { set: "phone-28".into(), against: "reference".into() });
        // The match step's counts (pairs, matches, guided matches, tracks): where a change of C2
        // gains or loses matches.
        let counts = run.result.counts.iter().filter_map(|(k, v)| Some((k.strip_prefix("match.")?, *v)));
        record.rows.push(Row {
            stage: format!("c02 {size}"),
            input: "photos".into(),
            ours: counts.map(|(k, v)| (k.to_string(), v as f64)).collect(),
            ..Row::default()
        });
        match parallaxcraft_eval::stage_measure::orientation_rows(&run, &comparison) {
            Ok(rows) => {
                for mut row in rows {
                    if row.stage == "c23" {
                        stage_seconds(&run, &["c02", "c03"], &mut row);
                    }
                    row.stage = format!("{} {size}", row.stage);
                    record.rows.push(row);
                }
            }
            Err(e) => record.notes.push(format!("phone-28 at {size}: {e}")),
        }
    }
    // The ring against exact truth, matched as the reference workflow matches it.
    let manifest = parallaxcraft_eval::manifest::load_named(&o.repo, RING).map_err(|e| e.to_string())?;
    let fixture =
        parallaxcraft_eval::fixture::Fixture::open(&manifest, &o.repo).map_err(|e| e.to_string())?;
    let photos = fixture.pipeline_input().photos;
    let ring = folder.join(format!("{RING}.pxc"));
    let steps =
        c13_steps(&format!("size = \"full\", feature_limit = \"40000\", tie_point_limit = \"4000\"{extra}"));
    let (run, _) = pipeline(cli, &folder, RING, RING, &workflow(&ring, Some(&photos), &steps))?;
    cli_settings(&mut record.settings, RING, &run.result);
    record.runs.insert(RING.into(), RunOf { set: RING.into(), against: "truth".into() });
    let mut row =
        Row { stage: format!("ring {RING}"), input: "photos, exact truth".into(), ..Row::default() };
    match parallaxcraft_eval::cases::orientation_truth(&fixture, &run) {
        Measured::Values(v) => row.ours = v,
        Measured::Failed(e) | Measured::NotRun(e) => row.notes.push(e),
    }
    stage_seconds(&run, &["c02", "c03"], &mut row);
    record.rows.push(row);
    remove(&folder);
    Ok(())
}

/// The kept same-input project of `phone-28` (made when missing or `fresh`): its folder and the
/// snapshots of its prepare run.
fn kept_same_input(
    o: &Options,
    psx: &Path,
    record: &mut Record,
) -> Result<(PathBuf, BTreeMap<String, String>), String> {
    let folder = o.out.join("kept-same-input");
    let file = folder.join("kept.json");
    if o.fresh || !file.is_file() {
        remove(&folder);
        eprintln!("measure: making the kept same-input project in {}", folder.display());
        let options = parallaxcraft_eval::same_input::Options {
            reference: psx.to_path_buf(),
            photos: o.repo.join("fixtures/phone-28/photos"),
            work: folder.join("project"),
            size: "1/2".into(),
            exports: None,
            only: Some("prepare".into()),
            through_c08: false,
            c06_trials: Vec::new(),
            c05_params: Vec::new(),
        };
        let report = parallaxcraft_eval::same_input::run(&options)?;
        let kept = Kept::of_report(commit(&o.repo), report);
        let text = serde_json::to_string_pretty(&kept).map_err(|e| e.to_string())?;
        std::fs::write(&file, text).map_err(io(&file))?;
    }
    let kept: Kept =
        serde_json::from_slice(&std::fs::read(&file).map_err(io(&file))?).map_err(|e| e.to_string())?;
    record.kept.insert("same_input_commit".into(), kept.commit.clone());
    record.kept.insert("same_input_made".into(), kept.made.to_string());
    kept.put_settings(record, "phone-28");
    Ok((folder.join("project"), kept.snapshots))
}

/// What a kept project was made from.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Kept {
    commit: String,
    made: u64,
    #[serde(default)]
    snapshots: BTreeMap<String, String>,
    /// The resolved settings of the runs that made it (its C5), as its rows held them.
    #[serde(default)]
    settings: BTreeMap<String, String>,
}

impl Kept {
    /// The kept same-input project that `report` made.
    fn of_report(commit: String, report: parallaxcraft_eval::same_input::Report) -> Self {
        let settings = report.rows.iter().flat_map(|r| r.settings.clone()).collect();
        Self { commit, made: crate::scoreboard::now(), snapshots: report.snapshots, settings }
    }

    /// Puts its settings into a record as the run `kept` on `set`, judged against the reference.
    fn put_settings(&self, record: &mut Record, set: &str) {
        for (k, v) in &self.settings {
            record.settings.insert(format!("kept/{k}"), v.clone());
        }
        if self.settings.is_empty() {
            record
                .notes
                .push("the kept project has no recorded settings (made before pxc-kq0w): --fresh".into());
        } else {
            record.runs.insert("kept".into(), RunOf { set: set.into(), against: "reference".into() });
        }
    }
}

/// C1 to C5 of `phone-42-checker` at the default settings (C5 at 1/2).
fn checker_steps() -> String {
    c13_steps("")
        + "\n[[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n\n\
           [[step]]\nid = \"depth\"\nkind = \"depth\"\ninputs = [\"ingest\", \"orient\", \"frame\"]\n\
           params = { size = \"1/2\" }\n"
}

/// The confidence threshold of the `phone-28` workflow (2), an edit of the kept project.
const THRESHOLD_STEP: &str = "[[step]]\nid = \"threshold\"\nkind = \"confidence_threshold\"\nvalue = 2\n\n";

/// C8 on a copy of the kept C1 to C5 project of the checker (made when missing or `fresh`),
/// judged by its board.
fn checker_c08(o: &Options, cli: &Path, record: &mut Record) -> Result<(), String> {
    let kept = o.out.join("kept-checker");
    let file = kept.join("kept.json");
    let photos = parallaxcraft_eval::board::photos(&o.repo)?;
    if o.fresh || !file.is_file() {
        let project = kept.join("checker.pxc");
        // A project begun by an earlier run (stopped by a GPU job's time limit) goes on from
        // its task cache.
        let resume = !o.fresh && project.is_file();
        if !resume {
            remove(&kept);
            std::fs::create_dir_all(&kept).map_err(io(&kept))?;
        }
        eprintln!("measure: making the kept checker project in {} (resumed: {resume})", kept.display());
        let steps = format!("{THRESHOLD_STEP}{}", checker_steps());
        let text = workflow(&project, (!resume).then_some(photos.as_path()), &steps);
        let request = format!("checker-kept-{}", crate::scoreboard::now());
        let (run, _) = pipeline(cli, &kept, "checker", &request, &text)?;
        if !matches!(
            run.result.stages.iter().find(|s| s.stage == "c05").map(|s| s.outcome.as_str()),
            Some("ok" | "partial")
        ) {
            return Err("the checker's C1 to C5 gave no depth maps".into());
        }
        for f in ["scratch", "data"] {
            remove(&kept.join(f));
        }
        let text = serde_json::to_string_pretty(&Kept {
            commit: commit(&o.repo),
            made: crate::scoreboard::now(),
            ..Kept::default()
        })
        .map_err(|e| e.to_string())?;
        std::fs::write(&file, text).map_err(io(&file))?;
    }
    let made: Kept =
        serde_json::from_slice(&std::fs::read(&file).map_err(io(&file))?).map_err(|e| e.to_string())?;
    record.kept.insert("checker_commit".into(), made.commit);
    record.kept.insert("checker_made".into(), made.made.to_string());
    let run_folder = o.out.join("c8").join("checker-run");
    remove(&run_folder);
    copy_dir(&kept, &run_folder)?;
    let project = run_folder.join("checker.pxc");
    // The mesh step with the run's `--param`s (the method's step settings).
    let params: Vec<String> = o
        .params
        .iter()
        .filter_map(|p| p.split_once('='))
        .map(|(k, v)| {
            format!("{k} = {}", if v.parse::<f64>().is_ok() { v.to_string() } else { format!("{v:?}") })
        })
        .collect();
    let steps = checker_steps()
        + "\n[[step]]\nid = \"mesh\"\nkind = \"mesh\"\ninputs = [\"depth\"]\n"
        + &if params.is_empty() { String::new() } else { format!("params = {{ {} }}\n", params.join(", ")) };
    let (run, _) = pipeline(cli, &run_folder, "checker", "checker-c08", &workflow(&project, None, &steps))?;
    record.settings.insert("binary/cli".into(), file_hash(cli));
    cli_settings(&mut record.settings, "checker", &run.result);
    record.runs.insert("checker".into(), RunOf { set: CHECKER.into(), against: "truth".into() });
    let mut row = Row {
        stage: "c08 checker".into(),
        input: "our C1 to C5 of phone-42-checker".into(),
        ..Row::default()
    };
    let manifest = parallaxcraft_eval::manifest::load_named(&o.repo, CHECKER).map_err(|e| e.to_string())?;
    let truth = parallaxcraft_eval::board::BoardTruth::read(&o.repo.join(&manifest.root))?;
    match parallaxcraft_eval::board::surface_check(&run, &truth) {
        Measured::Values(v) => row.ours = v,
        Measured::Failed(e) | Measured::NotRun(e) => row.notes.push(e),
    }
    stage_seconds(&run, &["c08"], &mut row);
    record.rows.push(row);
    remove(&run_folder);
    Ok(())
}

/// C6 or C8 on a copy of the kept same-input project.
fn same_input_stage(o: &Options, stage: &str, record: &mut Record) -> Result<(), String> {
    let psx =
        o.psx.as_deref().ok_or("the phone-28 part needs the reference project: --psx <its .files folder>")?;
    let (kept, snapshots) = kept_same_input(o, psx, record)?;
    let run = o.out.join(record.stage.as_str()).join("run");
    remove(&run);
    copy_dir(&kept, &run)?;
    let inputs = if o.inputs.is_empty() {
        vec!["reference".to_string(), "ours".to_string()]
    } else {
        o.inputs.clone()
    };
    let params: Vec<(String, String)> = o
        .params
        .iter()
        .map(|p| {
            p.split_once('=')
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .ok_or(format!("--param {p}: name=value"))
        })
        .collect::<Result<_, _>>()?;
    let report = parallaxcraft_eval::same_input::replay(
        psx,
        &run,
        &snapshots,
        stage,
        &inputs,
        &params,
        ReplayPart::Both,
        &mut keep_row(o, record),
    );
    remove(&run);
    report.map(drop)
}

/// C6 or C8 (`stage`: `c06` or `c08`) on another set (`--photos`, with its reference project
/// `--psx`), as `gopro-415` (beads pxc-d09j, pxc-118o): the kept same-input project of the set (the reference's orientation, our C5 at 1/2
/// on it, and the reference's maps) in `<out>/kept-same-input-<set>`, made by the first call
/// (more than one GPU job: it goes on where it stopped), or by part `setup` alone. Part `run`
/// (the GPU) runs the stage on each input in the kept project itself, not in a copy (a copy of hundreds
/// of maps costs more than it saves; a stage stopped half way goes on where it stopped), and
/// keeps each input's product as soon as it ends; part `judge` (the CPU) measures those products
/// (or job `--job`) without running the stage (pxc-etub). The same binary run twice finds its
/// stage in the cache; another kernel version or setting computes it again.
fn set_stage(o: &Options, stage: &str, record: &mut Record) -> Result<(), String> {
    let psx = o
        .psx
        .as_deref()
        .ok_or("a stage on another set needs its reference project: --psx <its .files folder>")?;
    let photos = o.photos.as_deref().ok_or("a stage on another set: --photos")?;
    let part = o.part.as_deref();
    let replay_part = match part {
        None => ReplayPart::Both,
        Some("setup") => ReplayPart::Run,
        Some("run") => ReplayPart::Run,
        Some("judge") => ReplayPart::Judge { job: o.job },
        Some(other) => return Err(format!("--part {other}: setup, run or judge")),
    };
    if o.job.is_some() && part != Some("judge") {
        return Err("--job names a kept job to judge: --part judge".into());
    }
    let set = photos
        .parent()
        .and_then(Path::file_name)
        .map_or_else(|| "set".to_string(), |n| n.to_string_lossy().into_owned());
    let folder = o.out.join(format!("kept-same-input-{set}"));
    let file = folder.join("kept.json");
    if o.fresh {
        remove(&folder);
    }
    if !file.is_file() {
        if part == Some("judge") {
            return Err(format!("no kept same-input project of {set} in {}: --part setup", folder.display()));
        }
        // A setup stopped half way (a GPU job's time limit, a dead process) goes on from the
        // tasks it committed.
        eprintln!("measure: making the kept same-input project of {set} in {}", folder.display());
        let options = parallaxcraft_eval::same_input::Options {
            reference: psx.to_path_buf(),
            photos: photos.to_path_buf(),
            work: folder.join("project"),
            size: "1/2".into(),
            exports: None,
            only: Some("prepare".into()),
            through_c08: false,
            c06_trials: Vec::new(),
            c05_params: Vec::new(),
        };
        let report = parallaxcraft_eval::same_input::run(&options)?;
        let kept = Kept::of_report(commit(&o.repo), report);
        let text = serde_json::to_string_pretty(&kept).map_err(|e| e.to_string())?;
        std::fs::write(&file, text).map_err(io(&file))?;
    }
    let kept: Kept =
        serde_json::from_slice(&std::fs::read(&file).map_err(io(&file))?).map_err(|e| e.to_string())?;
    record.kept.insert("same_input_commit".into(), kept.commit.clone());
    record.kept.insert("same_input_made".into(), kept.made.to_string());
    kept.put_settings(record, &set);
    if part == Some("setup") {
        record.notes.push(format!("the kept same-input project of {set} is made"));
        return Ok(());
    }
    let inputs = if o.inputs.is_empty() {
        vec!["reference".to_string(), "ours".to_string()]
    } else {
        o.inputs.clone()
    };
    let params: Vec<(String, String)> = o
        .params
        .iter()
        .map(|p| {
            p.split_once('=')
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .ok_or(format!("--param {p}: name=value"))
        })
        .collect::<Result<_, _>>()?;
    parallaxcraft_eval::same_input::replay(
        psx,
        &folder.join("project"),
        &kept.snapshots,
        stage,
        &inputs,
        &params,
        replay_part,
        &mut keep_row(o, record),
    )
    .map(drop)
}

/// C9 on the surfaces that `c8 --photos --part run` kept in the kept same-input project of a set
/// (bead pxc-65si; module document).
fn set_c09(o: &Options, record: &mut Record) -> Result<(), String> {
    let psx = o.psx.as_deref().ok_or("c9 needs the reference project: --psx <its .files folder>")?;
    if o.photos.is_none() {
        return Err("c9 runs on the kept same-input project of a set: --photos".into());
    }
    let part = match o.part.as_deref() {
        None => ReplayPart::Both,
        Some("run") => ReplayPart::Run,
        Some("judge") => ReplayPart::Judge { job: None },
        Some(other) => return Err(format!("--part {other}: run or judge")),
    };
    if o.job.is_some() {
        return Err("c9 judges the run its run mark names: no --job".into());
    }
    let set = reference_set(o);
    let folder = o.out.join(format!("kept-same-input-{set}"));
    let file = folder.join("kept.json");
    if !file.is_file() {
        return Err(format!(
            "no kept same-input project of {set} in {}: c8 --photos --part run first",
            folder.display()
        ));
    }
    let kept: Kept =
        serde_json::from_slice(&std::fs::read(&file).map_err(io(&file))?).map_err(|e| e.to_string())?;
    record.kept.insert("same_input_commit".into(), kept.commit.clone());
    record.kept.insert("same_input_made".into(), kept.made.to_string());
    kept.put_settings(record, &set);
    let mut params = parse_params(&o.params)?;
    if !params.iter().any(|(k, _)| k == "budget") {
        let budget = pinned(&o.repo, &set)?
            .get("c09")
            .and_then(|p| p.get("budget"))
            .cloned()
            .ok_or_else(|| format!("{set} has no pinned c09 budget: --param budget=<faces>"))?;
        params.push(("budget".into(), budget));
    }
    precheck(o, &set, "c09", &params)?;
    let inputs = if o.inputs.is_empty() {
        vec!["reference".to_string(), "ours".to_string()]
    } else {
        o.inputs.clone()
    };
    parallaxcraft_eval::same_input::decimation::replay(
        psx,
        &folder.join("project"),
        &inputs,
        &params,
        part,
        &mut keep_row(o, record),
    )
    .map(drop)
}

/// C5 on the reference run's orientation of a set (`--photos`, default `phone-28`, with its
/// reference project `--psx`), judged by the `c05` row and the one ruler (bead pxc-f7gw). Part
/// `run` (the GPU) runs our C5 at 1/2 (with `--param`) and keeps the project in
/// `<out>/c5/<label>-project`; part `judge` (the CPU) measures the kept project and keeps it (both
/// parts in one call remove it).
/// A run stopped half way (a GPU job ends at 15 minutes) goes on when called again (`--fresh`
/// starts it over).
/// A set of hundreds of photos takes one GPU job for the run and a CPU job for the judging.
fn c5(o: &Options, label: &str, record: &mut Record) -> Result<(), String> {
    let psx = o.psx.as_deref().ok_or("c5 needs the reference project: --psx <its .files folder>")?;
    let part = o.part.as_deref();
    if !matches!(part, None | Some("run" | "judge")) {
        return Err(format!("--part {}: run or judge", part.unwrap_or_default()));
    }
    let folder = o.out.join("c5").join(format!("{label}-project"));
    let file = folder.join("kept.json");
    if part != Some("judge") {
        let mut given = parse_params(&o.params)?;
        given.push(("size".into(), "1/2".into()));
        precheck(o, &reference_set(o), "c05", &given)?;
        // A run stopped half way goes on; a finished one is made again.
        if o.fresh || file.is_file() {
            remove(&folder);
        }
        std::fs::create_dir_all(&folder).map_err(io(&folder))?;
        let params: Vec<(String, String)> = o
            .params
            .iter()
            .map(|p| {
                p.split_once('=')
                    .map(|(k, v)| (k.to_string(), v.to_string()))
                    .ok_or(format!("--param {p}: name=value"))
            })
            .collect::<Result<_, _>>()?;
        let options = parallaxcraft_eval::same_input::Options {
            reference: psx.to_path_buf(),
            photos: o.photos.clone().unwrap_or_else(|| o.repo.join("fixtures/phone-28/photos")),
            work: folder.join("project"),
            size: "1/2".into(),
            exports: None,
            only: Some("c05keep".into()),
            through_c08: false,
            c06_trials: Vec::new(),
            c05_params: params,
        };
        let report = parallaxcraft_eval::same_input::run(&options)?;
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(&file, text).map_err(io(&file))?;
        record.rows.extend(report.rows);
    }
    if part != Some("run") {
        let kept: parallaxcraft_eval::same_input::Report =
            serde_json::from_slice(&std::fs::read(&file).map_err(io(&file))?).map_err(|e| e.to_string())?;
        let report = parallaxcraft_eval::same_input::c05_judge(psx, &folder.join("project"), &kept);
        // A judge alone keeps the project, to judge it again; the next run of the label replaces it.
        if part == Some("judge") {
            record.rows.extend(kept.rows);
        } else {
            remove(&folder);
        }
        record.rows.extend(report?.rows);
    }
    Ok(())
}

/// C10 on the reference run's mesh, cameras, plane and pixel size of a set (`--photos`, default
/// `phone-28`, with its reference project `--psx`), with the default top surface rule: the row
/// `c10 topmost` the scoreboard judges C10 by (pixels observed, the same photo chosen, the colour
/// difference per pixel; pxc-7o3a). It needs no C5 to C9: C1 and C4 run in a new project in
/// `<out>/c10/<label>-project`, deleted after the run. A run stopped half way (a GPU job ends at
/// 15 minutes) goes on in that project when called again with the label (`--fresh` starts it
/// over); `PXC_SAME_INPUT_GPU=off` runs the CPU path, the same raster, in a CPU job.
fn c10(o: &Options, record: &mut Record) -> Result<(), String> {
    let psx = o.psx.as_deref().ok_or("c10 needs the reference project: --psx <its .files folder>")?;
    let work = o.out.join("c10").join(format!("{}-project", record.label));
    if o.fresh {
        remove(&work);
    }
    let options = parallaxcraft_eval::same_input::Options {
        reference: psx.to_path_buf(),
        photos: o.photos.clone().unwrap_or_else(|| o.repo.join("fixtures/phone-28/photos")),
        work: work.clone(),
        size: "1/2".into(),
        exports: None,
        only: Some("c10top".into()),
        through_c08: false,
        c06_trials: Vec::new(),
        c05_params: Vec::new(),
    };
    let report = parallaxcraft_eval::same_input::run(&options)?;
    remove(&work);
    record.notes.extend(report.reader.iter().map(|(k, v)| format!("reader {k} = {v}")));
    record.rows.extend(report.rows);
    Ok(())
}

/// Writes a record to `<out>/<stage>/<label>.json`; gives its path.
fn save(o: &Options, record: &Record) -> Result<PathBuf, String> {
    let folder = o.out.join(&record.stage);
    std::fs::create_dir_all(&folder).map_err(io(&folder))?;
    let file = folder.join(format!("{}.json", record.label));
    let text = serde_json::to_string_pretty(record).map_err(|e| e.to_string())?;
    std::fs::write(&file, text).map_err(io(&file))?;
    Ok(file)
}

/// Takes each input's row into the record as soon as that input ends, and writes the record so
/// far with a note that it is partial: a run that dies later keeps the rows of the inputs that
/// ended (pxc-etub). The whole record replaces it at the end.
fn keep_row<'a>(o: &'a Options, record: &'a mut Record) -> impl FnMut(&Row) + 'a {
    move |row| {
        record.rows.push(row.clone());
        let mut partial = record.clone();
        partial.seconds = crate::scoreboard::now().saturating_sub(record.started) as f64;
        partial.notes.push(format!("partial: written after the row {}", row.stage));
        match save(o, &partial) {
            Ok(file) => eprintln!("measure: {} written to {}", row.stage, file.display()),
            Err(e) => eprintln!("measure: the partial record is not written: {e}"),
        }
    }
}

/// Runs one stage's measure and writes its record; gives the record's path.
pub fn run(o: &Options, stage: &str) -> Result<PathBuf, String> {
    let started = Instant::now();
    let mut record = Record {
        format: FORMAT,
        stage: stage.into(),
        commit: commit(&o.repo),
        started: crate::scoreboard::now(),
        host: crate::speed::host(),
        ..Record::default()
    };
    record.label = o.label.clone().unwrap_or_else(|| record.commit.clone());
    let cli = || match &o.cli {
        Some(cli) => Ok(cli.clone()),
        None => crate::speed::build_cli(&o.repo),
    };
    match stage {
        "c23" => c23(o, &cli()?, &mut record)?,
        "c5" => {
            let label = record.label.clone();
            c5(o, &label, &mut record)?;
        }
        "c6" if o.photos.is_some() => set_stage(o, "c06", &mut record)?,
        "c8" if o.photos.is_some() => set_stage(o, "c08", &mut record)?,
        "c6" => same_input_stage(o, "c06", &mut record)?,
        "c9" => set_c09(o, &mut record)?,
        "c8" => {
            let part = o.part.as_deref();
            if !matches!(part, None | Some("phone-28" | "checker")) {
                return Err(format!("--part {}: phone-28 or checker", part.unwrap_or_default()));
            }
            if part != Some("checker")
                && let Err(e) = same_input_stage(o, "c08", &mut record)
            {
                record.notes.push(format!("phone-28: {e}"));
            }
            if part != Some("phone-28")
                && let Err(e) = checker_c08(o, &cli()?, &mut record)
            {
                record.notes.push(format!("{CHECKER}: {e}"));
            }
        }
        "c10" => c10(o, &mut record)?,
        other => return Err(format!("no measure of {other}: c23, c5, c6, c8, c9 or c10")),
    }
    record.seconds = started.elapsed().as_secs_f64();
    rows_settings(&mut record, &reference_set(o));
    if let Ok(exe) = std::env::current_exe() {
        record.settings.insert("binary/xtask".into(), file_hash(&exe));
    }
    let checked = check_pinned(&o.repo, &mut record, o.why.as_deref());
    if let Err(e) = &checked {
        record.notes.push(format!("void: {e}"));
    }
    let file = save(o, &record)?;
    print!("{}", render(&record));
    checked.map(|()| file)
}

/// The set that the same-input stages (C5, C6, C8, C9) are judged on against its reference run: the
/// folder above `--photos`, else `phone-28`.
fn reference_set(o: &Options) -> String {
    o.photos
        .as_deref()
        .and_then(Path::parent)
        .and_then(Path::file_name)
        .map_or_else(|| "phone-28".to_string(), |n| n.to_string_lossy().into_owned())
}

/// Takes the settings each same-input row's run had into the record, as the run named by the row
/// (`c06 reference/c06/size`), judged against the reference of `set`.
fn rows_settings(record: &mut Record, set: &str) {
    for row in &record.rows {
        if row.settings.is_empty() {
            continue;
        }
        let run = run_key(&row.stage);
        for (k, v) in &row.settings {
            record.settings.insert(format!("{run}/{k}"), v.clone());
        }
        record.runs.insert(run, RunOf { set: set.into(), against: "reference".into() });
    }
}

/// The `--param` values as (name, value).
fn parse_params(params: &[String]) -> Result<Vec<(String, String)>, String> {
    params
        .iter()
        .map(|p| {
            p.split_once('=')
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .ok_or(format!("--param {p}: name=value"))
        })
        .collect()
}

fn read(path: &Path) -> Result<Record, String> {
    let r: Record = serde_json::from_slice(&std::fs::read(path).map_err(io(path))?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if r.format != FORMAT {
        return Err(format!("{}: format {} is not {FORMAT}", path.display(), r.format));
    }
    Ok(r)
}

/// A value for a table: integers grouped, others with 4 significant digits.
fn cell(v: Option<f64>) -> String {
    match v {
        None => "—".into(),
        Some(v) if v.is_nan() => "NaN".into(),
        Some(v) if v.fract() == 0.0 && v.abs() < 1e15 => format!("{v:.0}"),
        Some(v) if v.abs() >= 100.0 => format!("{v:.1}"),
        Some(v) => format!("{v:.4}"),
    }
}

/// Whether a row is one of the many per-photo or per-pair rows.
fn detail(row: &Row) -> bool {
    row.stage.starts_with("photo ") || row.stage.starts_with("pair ")
}

/// The measures of a row the table shows (the JSON has all): for C6 and C8 the headline ones.
/// An entry ending in `_` takes every measure it begins.
fn headline(stage: &str, key: &str) -> bool {
    let shown: &[&str] = if stage.starts_with("c06") {
        &[
            "points",
            "points_per_valid_sample",
            "ruler_near_pixels",
            "ruler_coverage",
            "ruler_median_cells",
            "ruler_p90_cells",
            "ruler_far_share",
            "ruler_far_confirmed",
            "ruler_far_unconfirmed",
            "to_reference_mesh_cells_",
        ]
    } else if stage == "c08 checker" {
        &["board_", "faces"]
    } else if stage.starts_with("c08") {
        &[
            "faces",
            "parts",
            "largest_part_share",
            "area",
            "accuracy_cells_",
            "accuracy_by_area_",
            "completeness_cells_",
            "completeness_by_area_",
            "ties_",
        ]
    } else {
        return true;
    };
    shown.iter().any(|h| key == *h || (h.ends_with('_') && key.starts_with(h)))
}

/// Pairs worth a line: those where the reference has enough tie points for C5's neighbour rule
/// (50: `min_shared_points`) and we have fewer.
const PAIR_SHOWN: f64 = 50.0;

/// The table of one record.
pub fn render(r: &Record) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "measure {} ({}, commit {}, {:.0} s)", r.stage, r.label, r.commit, r.seconds);
    for (k, v) in &r.kept {
        let _ = writeln!(s, "  kept {k}: {v}");
    }
    let _ = writeln!(s, "  settings: {} resolved values (the JSON's `settings`)", r.settings.len());
    for (k, v) in r.settings.iter().filter(|(k, _)| k.contains("/run/") || k.starts_with("binary/")) {
        let _ = writeln!(s, "    {k} = {v}");
    }
    for n in &r.notes {
        let _ = writeln!(s, "  note: {n}");
    }
    for row in r.rows.iter().filter(|row| !detail(row)) {
        let seconds = row.seconds.map_or(String::new(), |t| format!(", {t:.1} s"));
        let _ = writeln!(s, "\n{} ({}{seconds})", row.stage, row.input);
        for n in &row.notes {
            let _ = writeln!(s, "  note: {n}");
        }
        let keys: std::collections::BTreeSet<&String> =
            row.ours.keys().chain(row.reference.keys()).filter(|k| headline(&row.stage, k)).collect();
        let _ = writeln!(s, "  {:<52} {:>14} {:>14}", "measure", "reference", "ours");
        for k in keys {
            let _ = writeln!(
                s,
                "  {:<52} {:>14} {:>14}",
                k,
                cell(row.reference.get(k).copied()),
                cell(row.ours.get(k).copied())
            );
        }
    }
    let photos: Vec<&Row> = r.rows.iter().filter(|row| row.stage.starts_with("photo ")).collect();
    if !photos.is_empty() {
        let _ = writeln!(
            s,
            "\n{:<26} {:>10} {:>10} {:>8} {:>9} {:>8} {:>8}",
            "photo", "ties ref", "ties ours", "rot °", "centre %", "sigma °", "rot/σ"
        );
        for row in photos {
            let g = |m: &BTreeMap<String, f64>, k: &str| m.get(k).copied();
            let _ = writeln!(
                s,
                "{:<26} {:>10} {:>10} {:>8} {:>9} {:>8} {:>8}",
                row.stage.trim_start_matches("photo "),
                cell(g(&row.reference, "tie_points")),
                cell(g(&row.ours, "tie_points")),
                g(&row.ours, "rotation_deg").map_or("—".into(), |v| format!("{v:.3}")),
                g(&row.ours, "centre_share").map_or("—".into(), |v| format!("{:.3}", v * 100.0)),
                g(&row.ours, "rotation_sigma_deg").map_or("—".into(), |v| format!("{v:.3}")),
                g(&row.ours, "rotation_mahalanobis").map_or("—".into(), |v| format!("{v:.2}")),
            );
        }
    }
    let pairs: Vec<&Row> = r
        .rows
        .iter()
        .filter(|row| row.stage.starts_with("pair "))
        .filter(|row| {
            let ties = |m: &BTreeMap<String, f64>| m.get("tie_points").copied().unwrap_or(0.0);
            let (ours, theirs) = (ties(&row.ours), ties(&row.reference));
            ours < theirs && theirs >= PAIR_SHOWN
        })
        .collect();
    if !pairs.is_empty() {
        let _ = writeln!(
            s,
            "\npairs where the reference has {PAIR_SHOWN} or more tie points and we have fewer (all pairs: the JSON)"
        );
        let _ = writeln!(s, "{:<36} {:>10} {:>10}", "pair", "ties ref", "ties ours");
        for row in pairs {
            let _ = writeln!(
                s,
                "{:<36} {:>10} {:>10}",
                row.stage.trim_start_matches("pair "),
                cell(row.reference.get("tie_points").copied()),
                cell(row.ours.get("tie_points").copied())
            );
        }
    }
    s
}

/// Whether the settings key `key` (`<run>/<stage>/<name>`) is one of the declared changes: its
/// whole name, its name, or for a kind's method value (`c05.plan:min_shared`) the part after `:`.
fn declared(key: &str, changes: &[String]) -> bool {
    let name = key.rsplit('/').next().unwrap_or(key);
    let short = name.rsplit(':').next().unwrap_or(name);
    changes.iter().any(|c| c == key || c == name || c == short)
}

/// The settings differences of two records: the lines to show, and whether any is not declared
/// under test (the comparison is then void). The binaries and the commit differ by design: shown,
/// never void.
pub fn settings_differences(a: &Record, b: &Record, changes: &[String]) -> (Vec<String>, bool) {
    let mut lines = Vec::new();
    let mut void = false;
    if a.settings.is_empty() || b.settings.is_empty() {
        lines
            .push("VOID: a record has no resolved settings: nothing shows that the runs had the same".into());
        return (lines, true);
    }
    let keys: std::collections::BTreeSet<&String> = a.settings.keys().chain(b.settings.keys()).collect();
    for k in keys {
        let (va, vb) = (a.settings.get(k), b.settings.get(k));
        if va == vb {
            continue;
        }
        let shown = |v: Option<&String>| v.map_or("(none)".to_string(), Clone::clone);
        let tag = if k.starts_with("binary/") {
            "binary"
        } else if declared(k, changes) {
            "declared"
        } else {
            void = true;
            "UNDECLARED"
        };
        lines.push(format!("  {tag:<10} {k}: {} → {}", shown(va), shown(vb)));
    }
    if void {
        lines.insert(
            0,
            "VOID: the runs differ in settings other than the change under test (--change <name> declares one)"
                .into(),
        );
    }
    (lines, void)
}

/// Two records of one stage side by side: every settings difference (void when one is not among
/// `changes`), then every measure of ours that differs, with the reference's; the per-photo and
/// per-pair rows only where they differ. Gives the text and whether the comparison is void.
pub fn compare(a: &Path, b: &Path, changes: &[String]) -> Result<(String, bool), String> {
    let (ra, rb) = (read(a)?, read(b)?);
    if ra.stage != rb.stage {
        return Err(format!("{} measures {}, {} measures {}", a.display(), ra.stage, b.display(), rb.stage));
    }
    let mut s = String::new();
    let _ = writeln!(s, "measure {}: {} ({}) → {} ({})", ra.stage, ra.label, ra.commit, rb.label, rb.commit);
    let (lines, void) = settings_differences(&ra, &rb, changes);
    if lines.is_empty() {
        let _ = writeln!(s, "settings: the same ({} resolved values)", ra.settings.len());
    } else {
        let _ = writeln!(s, "settings that differ:");
        for l in &lines {
            let _ = writeln!(s, "{l}");
        }
    }
    let _ =
        writeln!(s, "{:<60} {:>12} {:>12} {:>12} {:>9}", "row / measure", "reference", "a", "b", "change");
    let by_stage = |r: &Record| -> BTreeMap<String, Row> {
        r.rows.iter().map(|row| (row.stage.clone(), row.clone())).collect()
    };
    let (ma, mb) = (by_stage(&ra), by_stage(&rb));
    let stages: Vec<&String> = {
        let mut v: Vec<&String> = ra.rows.iter().map(|r| &r.stage).collect();
        v.extend(rb.rows.iter().map(|r| &r.stage).filter(|st| !ma.contains_key(*st)));
        v
    };
    let mut same = 0usize;
    for st in stages {
        let (x, y) = (ma.get(st), mb.get(st));
        let empty = BTreeMap::new();
        let ox = x.map_or(&empty, |r| &r.ours);
        let oy = y.map_or(&empty, |r| &r.ours);
        let reference = x.or(y).map_or(&empty, |r| &r.reference);
        let keys: std::collections::BTreeSet<&String> = ox.keys().chain(oy.keys()).collect();
        let show_all = !x.or(y).is_some_and(detail);
        let mut lines = Vec::new();
        for k in keys {
            let (va, vb) = (ox.get(k).copied(), oy.get(k).copied());
            if !show_all && va == vb {
                continue;
            }
            let change = match (va, vb) {
                (Some(a), Some(b)) if a == b => "=".to_string(),
                (Some(a), Some(b)) if a != 0.0 => format!("{:+.1} %", (b - a) / a.abs() * 100.0),
                (Some(a), Some(b)) => format!("{:+}", b - a),
                _ => String::new(),
            };
            lines.push(format!(
                "  {:<58} {:>12} {:>12} {:>12} {:>9}",
                k,
                cell(reference.get(k).copied()),
                cell(va),
                cell(vb),
                change
            ));
        }
        if lines.is_empty() {
            same += 1;
            continue;
        }
        let _ = writeln!(s, "{st}");
        for l in lines {
            let _ = writeln!(s, "{l}");
        }
    }
    if same > 0 {
        let _ = writeln!(s, "({same} per-photo or per-pair rows the same in both)");
    }
    if void {
        let _ = writeln!(s, "VOID: this comparison does not compare one change (see the settings above)");
    }
    Ok((s, void))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-pair rows of a comparison show only what changed, the main rows every measure.
    #[test]
    fn compare_shows_changed_detail_rows_only() {
        let row = |stage: &str, v: f64| Row {
            stage: stage.into(),
            ours: BTreeMap::from([("tie_points".to_string(), v)]),
            reference: BTreeMap::from([("tie_points".to_string(), 10.0)]),
            ..Row::default()
        };
        let record = |label: &str, rows: Vec<Row>| Record {
            format: FORMAT,
            stage: "c23".into(),
            label: label.into(),
            rows,
            ..Record::default()
        };
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.json"), dir.path().join("b.json"));
        let rows_a = vec![row("c23 1/2", 5.0), row("pair A B 1/2", 3.0), row("pair A C 1/2", 4.0)];
        let rows_b = vec![row("c23 1/2", 5.0), row("pair A B 1/2", 6.0), row("pair A C 1/2", 4.0)];
        std::fs::write(&a, serde_json::to_string(&record("a", rows_a)).unwrap()).unwrap();
        std::fs::write(&b, serde_json::to_string(&record("b", rows_b)).unwrap()).unwrap();
        let (text, _) = compare(&a, &b, &[]).unwrap();
        assert!(text.contains("c23 1/2\n"), "{text}");
        assert!(text.contains("pair A B 1/2\n"), "{text}");
        assert!(!text.contains("pair A C"), "{text}");
        assert!(text.contains("+100.0 %"), "{text}");
        assert!(text.contains("(1 per-photo or per-pair rows the same in both)"), "{text}");
    }

    fn settings(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    /// Two runs that differ in a default (another landing changed it) or a budget do not compare
    /// one change: the comparison is void unless the difference is the declared change; the
    /// binaries differ by design (pxc-kq0w).
    #[test]
    fn a_comparison_is_void_unless_only_the_declared_change_differs() {
        let record = |filter: &str, memory: &str, binary: &str| Record {
            format: FORMAT,
            stage: "c5".into(),
            settings: settings(&[
                ("c05/c05/filter", filter),
                ("c05/c05/size", "1/2"),
                ("c05/run/budget.memory", memory),
                ("binary/xtask", binary),
            ]),
            ..Record::default()
        };
        let (a, b) = (record("keep_detail", "100", "x"), record("balanced", "100", "y"));
        let (lines, void) = settings_differences(&a, &b, &[]);
        assert!(void, "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("UNDECLARED") && l.contains("c05/c05/filter")), "{lines:?}");
        let (lines, void) = settings_differences(&a, &b, &["filter".into()]);
        assert!(!void, "{lines:?}");
        // A budget is no declared change of a step setting.
        let (_, void) = settings_differences(&a, &record("balanced", "50", "y"), &["filter".into()]);
        assert!(void);
        // A record with no settings cannot show that the runs had the same.
        let (_, void) = settings_differences(&a, &Record { format: FORMAT, ..Record::default() }, &[]);
        assert!(void);
    }

    /// A run judged against the reference with other settings than the set's pinned ones is
    /// refused, unless `--why` says why; a run judged against truth gets a note only (pxc-kq0w).
    #[test]
    fn a_reference_run_off_its_pinned_settings_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let pins = dir.path().join("fixtures/reference-settings");
        std::fs::create_dir_all(&pins).unwrap();
        std::fs::write(pins.join("set.toml"), "[c02]\nsize = \"1/4\"\n").unwrap();
        let record = |against: &str, size: &str| Record {
            settings: settings(&[("r/c02/size", size), ("r/c02/feature_limit", "auto")]),
            runs: BTreeMap::from([("r".to_string(), RunOf { set: "set".into(), against: against.into() })]),
            ..Record::default()
        };
        assert!(check_pinned(dir.path(), &mut record("reference", "1/4"), None).is_ok());
        let e = check_pinned(dir.path(), &mut record("reference", "1/2"), None).unwrap_err();
        assert!(e.contains("r/c02/size = 1/2, pinned 1/4"), "{e}");
        let mut why = record("reference", "1/2");
        assert!(check_pinned(dir.path(), &mut why, Some("a size trial")).is_ok());
        assert!(why.notes.iter().any(|n| n.contains("a size trial")), "{:?}", why.notes);
        let mut truth = record("truth", "1/2");
        assert!(check_pinned(dir.path(), &mut truth, None).is_ok());
        assert_eq!(truth.notes.len(), 1);
        // A pinned setting the run did not record is a difference too.
        let mut missing = record("reference", "1/4");
        missing.settings.remove("r/c02/size");
        assert!(check_pinned(dir.path(), &mut missing, None).is_err());
    }

    /// A run that dies after its first input keeps that input's row on disk (pxc-etub: a run of
    /// hours lost every row when its process died before its end).
    #[test]
    fn rows_of_ended_inputs_survive_a_dead_run() {
        let dir = tempfile::tempdir().unwrap();
        let o = Options {
            repo: dir.path().into(),
            out: dir.path().into(),
            cli: None,
            psx: None,
            label: None,
            fresh: false,
            sizes: Vec::new(),
            inputs: Vec::new(),
            params: Vec::new(),
            part: None,
            photos: None,
            job: None,
            why: None,
        };
        let mut record =
            Record { format: FORMAT, stage: "c6".into(), label: "x".into(), ..Record::default() };
        let row = Row { stage: "c06 reference".into(), seconds: Some(3.0), ..Row::default() };
        // The stub run: the first input ends, then the process dies before the second does.
        let stub = |done: &mut dyn FnMut(&Row)| -> Result<(), String> {
            done(&row);
            Err("died".into())
        };
        assert!(stub(&mut keep_row(&o, &mut record)).is_err());
        let kept = read(&dir.path().join("c6/x.json")).unwrap();
        assert_eq!(kept.rows.len(), 1);
        assert_eq!(kept.rows[0].stage, "c06 reference");
        assert!(kept.notes.iter().any(|n| n.starts_with("partial")), "{:?}", kept.notes);
    }
}
