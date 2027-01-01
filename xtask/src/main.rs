#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Repository tasks, run as `cargo xtask <task>` (the alias is in `.cargo/config.toml`). One
//! binary; each subcommand stays thin and calls its crate.
//!
//! - `synth`: every scene of the `parallaxcraft-synth` catalog, with its manifest, statement and
//!   checksums; `--only` picks scenes by name, `--dev` adds the development copies.
//! - `accuracy`: every fixture manifest and measure case of `parallaxcraft-eval` into
//!   `results.json` and `report.md` (plans/plan.md §8.9); `accuracy <suite>` one suite of M1-11
//!   (`pxc-uwuu`): the development study, the M1 gate, the tier 2R orientation rows.
//!
//! - `layering`, `wasm`, `licences`, `assets`, `names`: the repository checks of the Craft
//!   standard (craft.md §6; MVP-00f, `pxc-sge`). Each prints its problems and fails on any.
//! - `ci`: fmt, clippy, tests and the five checks, on one platform; CI calls this.
//! - `native-check`: the native storage cases and a project exchanged between systems, with a
//!   log to send back (`docs/native-check.md`; `pxc-gqd`).
//! - `papers`: downloads the open copies of the papers of `docs/papers/papers.json` into the
//!   gitignored `docs/papers/pdf/`; `--check` checks the manifest and the notes.
//!
//! - `speed phone-28`: the `phone-28` workflow in release, cold and warm, its speed record and
//!   its table against this machine's baseline and the targets (plans/speed.md §S7; `pxc-1ri`).
//! - `bench`: the fixed kernel micro-benchmarks and a small stage workload on a synthetic scene,
//!   repeated, against this machine's baseline (plans/fv/platform.md §3.10 rules 7, 8; `pxc-nhdy`).
//! - `scoreboard`: each function against the reference run on `phone-28`, in time and result,
//!   into `docs/scoreboard.md`; `--run` makes the GPU run first (`pxc-mvkw`); `--checker` the
//!   run of `phone-42-checker`, against its board's truth (`pxc-5vuf`); `--c5` C5 judged as the
//!   reference's maps were, against exact truth and on one ruler (`pxc-8jlz`).
//! - `measure`: one stage's key numbers in about a minute on a kept input, ours beside the
//!   reference's, for a change measured before and after: `c23` (C2+C3), `c6`, `c8`, `c9`
//!   (`pxc-65si`), and `compare` of two records (`pxc-n4or`).
//!
//! The public test sets are fetched by `xtask/datasets.py`, a script beside this binary.
//!
//! `synth` and `accuracy` were made by MVP-00e (`pxc-qz7`).

mod assets;
mod bench;
mod c5_judge;
mod ci;
mod layering;
mod licences;
mod measure;
mod memory_report;
mod names;
mod native;
mod papers;
mod scoreboard;
mod speed;
mod suites;
mod wasm;
mod workspace;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use parallaxcraft_eval::accuracy;
use parallaxcraft_eval::record::State;

#[derive(Parser)]
#[command(about = "ParallaxCraft repository tasks")]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

/// The arguments of `held-out` (boxed: the parser of the command enum keeps a small frame).
#[derive(clap::Args)]
struct HeldOutArgs {
    /// The folder of the sets, outside the repository: a folder per set with its manifest.
    #[arg(long, value_parser = absolute())]
    sets: PathBuf,
    /// The kept projects and the results by label (default: target/held-out).
    #[arg(long, value_parser = absolute())]
    out: Option<PathBuf>,
    /// The name of this run's results.
    #[arg(long)]
    label: String,
    /// Only these sets (repeat for more).
    #[arg(long)]
    only: Vec<String>,
    /// The last step kind to run, for a trial of an earlier stage (default: orthomosaic).
    #[arg(long, value_parser = ["orient", "depth", "dense_cloud", "mesh", "decimate"])]
    last: Option<String>,
    /// Run from the photos in a project of the label's own: for a change of the code with no new
    /// stage version or setting, which the kept project would take for the stage before it.
    #[arg(long)]
    fresh: bool,
    /// The `--gpu` setting of the runs (default: the product's, `auto`).
    #[arg(long)]
    gpu: Option<String>,
    /// No run: the results that `--label` has, beside those of this earlier label.
    #[arg(long)]
    against: Option<String>,
}

/// The arguments of `memory-report` (boxed likewise).
#[derive(clap::Args)]
struct MemoryReportArgs {
    /// The PARALLAXCRAFT_DATA_DIR of the run (without `--run`).
    #[arg(long, value_parser = absolute(), required_unless_present = "run", conflicts_with = "run")]
    data_dir: Option<PathBuf>,
    /// The memory budget of the run, in GiB.
    #[arg(long)]
    budget_gib: f64,
    /// Make the run first: the fixture's workflow from a new project.
    #[arg(long, value_parser = ["phone-28"])]
    run: Option<String>,
    /// The folder of the run (with `--run`; default: target/memory-check).
    #[arg(long, value_parser = absolute())]
    out: Option<PathBuf>,
    /// A built parallaxcraft-cli to run (with `--run`; default: build it in release).
    #[arg(long, value_parser = absolute())]
    cli: Option<PathBuf>,
    /// The depth map size of C5 (with `--run`).
    #[arg(long, default_value = "1/2")]
    depth_size: String,
}

#[derive(Subcommand)]
enum Task {
    /// Writes the scenes of the synth catalog, each with its manifest, statement and checksums.
    Synth {
        /// The output folder (default: target/synth).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// Only the scenes whose names contain one of these (all when none).
        #[arg(long)]
        only: Vec<String>,
        /// Also the development copies (other seeds, `dev-<name>`).
        #[arg(long)]
        dev: bool,
    },
    /// Evaluates every fixture and measure case; writes results.json and report.md. With a
    /// suite, that suite only: `m1-dev-study` (the development scenes, reported, and the
    /// thresholds they propose), `m1-gate` (the acceptance scenes against the frozen
    /// thresholds), `m4-dev-study` and `m4-gate` (the same for the depth and cloud cases on the
    /// scenes with analytic dense truth, through C6), `blendedmvs-dev-study` (the BlendedMVS
    /// development scene through C6, reported, and the limits it proposes for the evaluation
    /// scene), `blendedmvs-eval` (the evaluation scene against them), `c4-frame` (the C4 gate's
    /// known-rotation case on its fixtures, each run through the model frame), `tier2r-orientation`,
    /// `tier2r-depth`, `tier2r-cloud`, `tier2r-surface` (the orientation, depth, dense cloud and
    /// surface rows of the tier 2R table, three cold runs each), `tier2r-reference` (the reference
    /// values of every row from the stored artifacts, to freeze in the table).
    Accuracy {
        /// The suite (see above); none: every fixture and case.
        suite: Option<String>,
        /// The output folder (default: target/accuracy, or target/accuracy/<suite>).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// Runs the pipeline on each fixture that has a measure.
        #[arg(long)]
        run: bool,
        /// Only the scenes whose names contain one of these (the M1 suites).
        #[arg(long)]
        only: Vec<String>,
        /// The `--gpu` setting of the pipeline runs of a suite (default: the product's, `auto`);
        /// `off` for a CPU job beside the GPU jobs.
        #[arg(long)]
        gpu: Option<String>,
    },
    /// Crate layers, egui and adapters boundaries, web boundary (plans/plan.md §3.3).
    Layering,
    /// Builds each "Web: Yes" crate alone for wasm32-unknown-unknown.
    Wasm,
    /// cargo deny on the whole graph and each target's release graph; git sources; one craft-libs rev.
    Licences,
    /// Each asset and fixture has its origin in ATTRIBUTION.md.
    Assets,
    /// The app name is in package metadata and one constant.
    Names,
    /// fmt, clippy, tests and the checks above.
    Ci,
    /// The native storage tests, a project made here and projects made on other systems, with
    /// one log to send back (docs/native-check.md).
    NativeCheck {
        /// The output folder: the log, the project made here and its .tar (default:
        /// target/native-check).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// A project made on another system: its made-on-<os>.tar or its folder (repeat for more).
        #[arg(long, value_parser = absolute())]
        open: Vec<PathBuf>,
    },
    /// Each task class of a run against its declared memory and the budget (pxc-76jb): run the
    /// workflow with a new PARALLAXCRAFT_DATA_DIR and PARALLAXCRAFT_MEMORY_GIB, then this on that
    /// folder. Exits 1 when a class used more than it reserved or its runner more than the budget.
    /// With `--run phone-28` it makes that run first, at the budget (the standing check, pxc-6jb2):
    /// then a run that pauses (a stage that cannot fit its tasks to the budget) fails too.
    MemoryReport(Box<MemoryReportArgs>),
    /// Runs the phone-28 workflow in release, cold and warm, and writes and prints its speed record.
    Speed {
        /// The fixture; only phone-28.
        #[arg(value_parser = ["phone-28"])]
        fixture: String,
        /// The run folder (default: target/speed).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// A built parallaxcraft-cli to run (default: build it in release).
        #[arg(long, value_parser = absolute())]
        cli: Option<PathBuf>,
        /// The depth map size of C5 (full, 1/2, 1/4, 1/8, 1/16).
        #[arg(long, default_value = "1/8")]
        depth_size: String,
        /// The baseline record (default: <out>/baseline-phone-28.json when it exists).
        #[arg(long, value_parser = absolute())]
        baseline: Option<PathBuf>,
        /// Writes the warm run's record as this machine's baseline.
        #[arg(long)]
        record_baseline: bool,
        /// Only the cold run.
        #[arg(long)]
        cold_only: bool,
        /// The last step to run (`orient`: C1 to C3); default: the whole workflow.
        #[arg(long)]
        until: Option<String>,
    },
    /// Runs the fixed benchmarks (kernels and a synthetic stage workload) and compares them with
    /// this machine's baseline. Heavy: run it through the heavy-run turns.
    Bench {
        /// The run folder (default: target/bench).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// Processes per benchmark (the spread comes from these).
        #[arg(long, default_value_t = 3)]
        reps: usize,
        /// Only `kernels` or only `stages`.
        #[arg(long, value_parser = ["kernels", "stages"])]
        only: Option<String>,
        /// Writes this run as the baseline of this machine, with the reason (a new host, new
        /// work or settings): the baseline never moves forward after a passing run.
        #[arg(long, value_name = "REASON")]
        record_baseline: Option<String>,
    },
    /// Writes docs/scoreboard.md: each function against the reference run on phone-28, from the
    /// run files of <out>; `--run` makes the GPU run first (heavy: alone on the machine,
    /// Swarm/jobs.py run --gpu --exclusive).
    Scoreboard {
        /// The run folder (default: target/scoreboard).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// A built parallaxcraft-cli to run (default: build it in release).
        #[arg(long, value_parser = absolute())]
        cli: Option<PathBuf>,
        /// Make the GPU run (--gpu auto) first.
        #[arg(long)]
        run: bool,
        /// Make the GPU run of phone-42-checker first: the same workflow, judged against the
        /// truth of its board (bead pxc-5vuf).
        #[arg(long)]
        checker: bool,
        /// Make the C5 run first: C5 judged as the reference's maps were, on synthetic-ring24
        /// against exact truth and on phone-28 against the reference's mesh (bead pxc-8jlz; heavy,
        /// GPU; build the task in release: `cargo run --release -p xtask -- scoreboard --c5`).
        /// A part of it that gives nothing to judge fails the task, after the document is
        /// written.
        #[arg(long)]
        c5: bool,
        /// The reference project's `.files` folder (local only) for the phone-28 part of `--c5`.
        #[arg(long, value_parser = absolute())]
        psx: Option<PathBuf>,
        /// The run file of another machine as `<label>=<run.json>` (repeat for more).
        #[arg(long)]
        machine: Vec<String>,
        /// The document to write (default: docs/scoreboard.md).
        #[arg(long, value_parser = absolute())]
        doc: Option<PathBuf>,
    },
    /// One stage's key numbers against the reference run, written as JSON: c23 (C1 to C3 from
    /// the photos), c5 (on the reference's orientation), c6 and c8 (the stage alone on a kept input), c9 (on the
    /// surfaces of a kept c8 run on another set), c10 (on the reference's mesh, plane and pixel); compare: two
    /// records side by side. Heavy (GPU): through Swarm/jobs.py run --gpu, built in release.
    Measure {
        /// c23, c5, c6, c8, c9, c10, or compare.
        #[arg(value_parser = ["c23", "c5", "c6", "c8", "c9", "c10", "compare"])]
        stage: String,
        /// compare: the two records (before, after).
        #[arg(value_parser = absolute())]
        files: Vec<PathBuf>,
        /// The run folder, also of the kept inputs (default: target/measure).
        #[arg(long, value_parser = absolute())]
        out: Option<PathBuf>,
        /// A built parallaxcraft-cli to run (default: build it in release).
        #[arg(long, value_parser = absolute())]
        cli: Option<PathBuf>,
        /// The reference project's `.files` folder (local only): the phone-28 part of c6 and c8.
        #[arg(long, value_parser = absolute())]
        psx: Option<PathBuf>,
        /// The record's name, `<out>/<stage>/<label>.json` (default: the commit).
        #[arg(long)]
        label: Option<String>,
        /// Make the kept inputs again (after a change upstream of the stage).
        #[arg(long)]
        fresh: bool,
        /// c23: the match sizes, in order on one project.
        #[arg(long, default_values = ["1/4"])]
        size: Vec<String>,
        /// c6, c8: the depth maps the stage runs on, `reference` or `ours` (default both); c9: the
        /// C8 surface made on them.
        #[arg(long)]
        input: Vec<String>,
        /// c23 (the match step), c6, c8, c9: a step parameter of the stage, `name=value` (repeat for
        /// more); c9's budget defaults to the set's pinned one.
        #[arg(long)]
        param: Vec<String>,
        /// c8: one part alone, `phone-28` or `checker` (default both); c5, c6 and c8 on another
        /// set: `run` (the GPU) or `judge` (the CPU) alone; c6 and c8 on another set also `setup`:
        /// only the kept same-input project (it goes on where a stopped setup ended). `judge`
        /// measures what the last `run` of each input made (or `--job`), without running the
        /// stage again; c9 `run` or `judge` likewise (on the CPU both).
        #[arg(long)]
        part: Option<String>,
        /// c6 or c8 --part judge on another set: the job of the kept project to judge, as a run cut
        /// before it kept its product (with one --input).
        #[arg(long)]
        job: Option<u64>,
        /// c5, c6, c8, c9, c10: the photos of the set of --psx (c5, c10: default
        /// fixtures/phone-28/photos; c6, c8: the kept same-input project of phone-28 when not given;
        /// c9: required).
        #[arg(long, value_parser = absolute())]
        photos: Option<PathBuf>,
        /// compare: a setting under test (its name, `size`, or its whole key; repeat for more).
        /// Any other difference in the two records' resolved settings makes the comparison void
        /// (exit status 1).
        #[arg(long)]
        change: Vec<String>,
        /// Why a run judged against the reference has other settings than the set's pinned ones
        /// (`fixtures/reference-settings/<set>.toml`); without it such a run is refused.
        #[arg(long)]
        why: Option<String>,
    },
    /// Runs C1 to C10 on the held-out photo sets, which no method value was chosen on, and prints
    /// one table: photos placed, reprojection error, depth, cloud and surface against truth where
    /// a set has it, coverage, seams, failures. The CLI of the run is `PARALLAXCRAFT_CLI`, else the
    /// release build. Once, on a final rule: a value is never chosen here. Heavy (GPU): through
    /// Swarm/jobs.py run --gpu, a set or two a job (`--only`).
    HeldOut(Box<HeldOutArgs>),
    /// Downloads the open-access PDFs of docs/papers/papers.json into docs/papers/pdf/ (gitignored).
    Papers {
        /// Checks the manifest and the notes only; no network.
        #[arg(long)]
        check: bool,
        /// Only these ids (repeat for more).
        #[arg(long)]
        only: Vec<String>,
    },
}

/// Prints the problems of one check and gives its exit code.
fn finish(name: &str, problems: &[String]) -> ExitCode {
    if ci::report(name, problems) { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

pub(crate) fn run_layering(root: &Path) -> Vec<String> {
    let ws = match workspace::load(root, None) {
        Ok(ws) => ws,
        Err(e) => return vec![e],
    };
    let mut bad = layering::check(&ws.members);
    // The web app, when it exists: its resolved wasm32 graph holds no algorithm crate.
    let web = "parallaxcraft-web";
    if ws.members.iter().any(|m| m.name == web) {
        // `cargo tree -p` resolves features for the web app alone; a workspace-wide
        // `cargo metadata` unifies them with the desktop crates (which turn `adapters` on).
        let out = std::process::Command::new("cargo")
            .current_dir(root)
            .args(["tree", "-p", web, "--target", wasm::TARGET, "-e", "normal", "--prefix", "none"])
            .args(["-f", "{p}", "--locked"])
            .output();
        match out {
            Ok(o) if o.status.success() => {
                let text = String::from_utf8_lossy(&o.stdout);
                let names: Vec<String> =
                    text.lines().filter_map(|l| l.split_whitespace().next()).map(str::to_string).collect();
                let graph = std::collections::BTreeMap::from([(web.to_string(), names)]);
                bad.extend(layering::web_boundary(&graph, web));
            }
            Ok(o) => bad.push(format!("cargo tree: {}", String::from_utf8_lossy(&o.stderr))),
            Err(e) => bad.push(format!("cargo tree: {e}")),
        }
    }
    bad
}

pub(crate) fn run_wasm(root: &Path) -> Vec<String> {
    match workspace::load(root, None) {
        Ok(ws) => wasm::run(root, &ws.members),
        Err(e) => vec![e],
    }
}

pub(crate) fn run_licences(root: &Path) -> Vec<String> {
    match workspace::load(root, None) {
        Ok(ws) => licences::run(root, &ws),
        Err(e) => vec![e],
    }
}

pub(crate) fn run_names(root: &Path) -> Vec<String> {
    let list =
        std::process::Command::new("git").current_dir(root).args(["ls-files", "-z", "--", "*.rs"]).output();
    match list {
        Ok(o) if o.status.success() => {
            let files: Vec<String> = String::from_utf8_lossy(&o.stdout)
                .split('\0')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            names::check(root, &files)
        }
        _ => vec!["git ls-files failed: the names check needs a git checkout".to_string()],
    }
}

fn main() -> ExitCode {
    let repo = repo_root();
    match Cli::parse().task {
        Task::Layering => finish("layering", &run_layering(&repo)),
        Task::Wasm => finish("wasm", &run_wasm(&repo)),
        Task::Licences => finish("licences", &run_licences(&repo)),
        Task::Assets => finish("assets", &assets::run(&repo)),
        Task::Names => finish("names", &run_names(&repo)),
        Task::Ci => {
            let failed = ci::run(&repo);
            if failed.is_empty() {
                println!("ci: all parts passed");
                ExitCode::SUCCESS
            } else {
                eprintln!("ci: failed: {}", failed.join(", "));
                ExitCode::FAILURE
            }
        }
        Task::NativeCheck { out, open } => {
            let out = out.unwrap_or_else(|| repo.join("target").join("native-check"));
            match native::run(&native::Options { repo, out, open }) {
                Ok((_, failed)) if failed.is_empty() => ExitCode::SUCCESS,
                Ok(_) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("native-check: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Papers { check: true, .. } => finish("papers", &papers::check(&repo)),
        Task::Papers { check: false, only } => finish("papers", &papers::download(&repo, &only)),
        Task::MemoryReport(args) => {
            let MemoryReportArgs { data_dir, budget_gib, run, out, cli, depth_size } = *args;
            let budget = (budget_gib * f64::from(1u32 << 30)) as u64;
            let report = match (run, data_dir) {
                (Some(_), _) => {
                    let out = out.unwrap_or_else(|| repo.join("target").join("memory-check"));
                    memory_report::run_phone_28(&repo, cli, &out, budget, &depth_size)
                }
                (None, Some(data_dir)) => memory_report::run(&data_dir, budget),
                (None, None) => Err("--data-dir or --run".into()),
            };
            match report {
                Ok((report, failed)) => {
                    print!("{report}");
                    if failed { ExitCode::FAILURE } else { ExitCode::SUCCESS }
                }
                Err(e) => {
                    eprintln!("memory-report: {e}");
                    ExitCode::from(2)
                }
            }
        }
        Task::Speed { fixture: _, out, cli, depth_size, baseline, record_baseline, cold_only, until } => {
            let out = out.unwrap_or_else(|| repo.join("target").join("speed"));
            let options = speed::Options {
                repo,
                fixture: "phone-28".into(),
                out,
                cli,
                depth_size,
                baseline,
                record_baseline,
                cold_only,
                until,
            };
            match speed::run(&options) {
                Ok(written) => {
                    for path in written {
                        println!("speed: {}", path.display());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("speed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Bench { out, reps, only, record_baseline } => {
            let out = out.unwrap_or_else(|| repo.join("target").join("bench"));
            let options = bench::Options { repo, out, reps: reps.max(1), only, record_baseline };
            match bench::run(&options) {
                Ok(written) => {
                    for path in written {
                        println!("bench: {}", path.display());
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("bench: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Scoreboard { out, cli, run, checker, c5, psx, machine, doc } => {
            let out = out.unwrap_or_else(|| repo.join("target").join("scoreboard"));
            let doc = doc.unwrap_or_else(|| repo.join(scoreboard::DOC));
            let options =
                scoreboard::Options { repo, out, cli, run, checker, c5, psx, machines: machine, doc };
            match scoreboard::run(&options) {
                Ok(doc) => {
                    println!("scoreboard: {}", doc.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("scoreboard: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Measure {
            stage,
            files,
            out,
            cli,
            psx,
            label,
            fresh,
            size,
            input,
            param,
            part,
            photos,
            job,
            change,
            why,
        } => {
            if stage == "compare" {
                let [a, b] = files.as_slice() else {
                    eprintln!("measure compare: give two records");
                    return ExitCode::FAILURE;
                };
                return match measure::compare(a, b, &change) {
                    Ok((text, void)) => {
                        print!("{text}");
                        if void { ExitCode::FAILURE } else { ExitCode::SUCCESS }
                    }
                    Err(e) => {
                        eprintln!("measure: {e}");
                        ExitCode::FAILURE
                    }
                };
            }
            let out = out.unwrap_or_else(|| repo.join("target").join("measure"));
            let options = measure::Options {
                repo,
                out,
                cli,
                psx,
                label,
                fresh,
                sizes: size,
                inputs: input,
                params: param,
                part,
                photos,
                job,
                why,
            };
            match measure::run(&options, &stage) {
                Ok(file) => {
                    println!("measure: {}", file.display());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("measure: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Synth { out, only, dev } => {
            let out = out.unwrap_or_else(|| repo.join("target").join("synth"));
            let mut specs = parallaxcraft_synth::catalog::catalog();
            if dev {
                specs.extend(parallaxcraft_synth::catalog::development());
            }
            specs.retain(|s| only.is_empty() || only.iter().any(|o| s.name.contains(o.as_str())));
            for spec in specs {
                let folder = out.join(&spec.name);
                let start = std::time::Instant::now();
                match parallaxcraft_synth::generate(&spec, &folder) {
                    Ok(m) => println!(
                        "{}: {} photos of {} x {}, {} files, {:.1} s, {}",
                        spec.name,
                        spec.cameras,
                        spec.width,
                        spec.height,
                        m.files.len(),
                        start.elapsed().as_secs_f64(),
                        m.generator
                    ),
                    Err(e) => {
                        eprintln!("synth {}: {e}", spec.name);
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Task::HeldOut(args) => {
            use parallaxcraft_eval::held_out;
            let HeldOutArgs { sets, out, label, only, last, fresh, gpu, against } = *args;
            let out = out.unwrap_or_else(|| repo.join("target").join("held-out"));
            let table = match against {
                Some(before) => held_out::table(&out, &[&before, &label]),
                None => held_out::run(&held_out::Options { repo, sets, out, label, only, last, fresh, gpu }),
            };
            match table {
                Ok(table) => {
                    println!("{table}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("held-out: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Accuracy { suite: Some(suite), out, run: _, only, gpu } => {
            let out = out.unwrap_or_else(|| accuracy::default_out(&repo).join(&suite));
            match suites::run(&repo, &out, &suite, only, gpu) {
                Ok(summary) => {
                    println!("{summary}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("accuracy {suite}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Task::Accuracy { suite: None, out, run, only: _, gpu: _ } => {
            let out = out.unwrap_or_else(|| accuracy::default_out(&repo));
            match accuracy::run(&accuracy::Options { repo, out: out.clone(), run_pipeline: run }) {
                Ok(records) => {
                    let count = |f: fn(&State) -> bool| records.iter().filter(|r| f(&r.state)).count();
                    println!(
                        "{}: {} checks, {} passed, {} failed, {} not run, {} reported",
                        out.join("report.md").display(),
                        records.len(),
                        count(|s| matches!(s, State::Passed)),
                        count(|s| matches!(s, State::Failed { .. })),
                        count(|s| matches!(s, State::NotRun { .. })),
                        count(|s| matches!(s, State::Reported)),
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("accuracy: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

/// The parser of every path argument: the path made absolute against the working folder when it
/// is read. The tasks write paths into pipeline files, and the CLI resolves a relative path there
/// against the file's own folder: a relative `--out` was doubled (pxc-uqtv).
fn absolute() -> impl clap::builder::TypedValueParser<Value = PathBuf> {
    use clap::builder::TypedValueParser as _;
    clap::builder::PathBufValueParser::new().try_map(|p| std::path::absolute(&p))
}

/// The repository root: the parent of this crate's folder. Read at run time, as cargo sets it: a
/// build directory shared between worktrees can reuse a binary built in another one.
pub(crate) fn repo_root() -> PathBuf {
    let here = std::env::var_os("CARGO_MANIFEST_DIR")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")), PathBuf::from);
    here.parent().map_or_else(|| here.to_path_buf(), Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Craft rules hold on this repository (the part of `cargo xtask ci` that needs no build
    /// and no network): the layers, an origin for each asset, the app name in one constant. A
    /// parallel package that breaks one fails its own gate, not the nightly run.
    #[test]
    fn the_repository_keeps_the_craft_rules() {
        let root = repo_root();
        let mut problems = run_layering(&root);
        problems.extend(assets::run(&root));
        problems.extend(run_names(&root));
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// Every path argument of every task is absolute once read (pxc-uqtv): a relative `--out`
    /// reached the pipeline files, where the CLI resolves it against the file's own folder.
    #[test]
    fn every_path_argument_is_read_as_absolute() {
        use clap::CommandFactory as _;
        let path = clap::builder::ValueParser::path_buf().type_id();
        let cli = Cli::command();
        for task in cli.get_subcommands() {
            let mut argv = vec!["xtask".to_string(), task.get_name().to_string()];
            let mut paths = Vec::new();
            for arg in task.get_arguments() {
                let value = if arg.get_value_parser().type_id() == path {
                    paths.push(arg.get_id().as_str());
                    "relative/folder".to_string()
                } else if arg.is_required_set() {
                    // Its first choice, or a number.
                    let first = arg.get_possible_values().first().map(|v| v.get_name().to_string());
                    first.unwrap_or_else(|| "1".into())
                } else {
                    continue;
                };
                argv.extend(arg.get_long().map(|long| format!("--{long}")));
                argv.push(value);
            }
            let matches = cli.clone().try_get_matches_from(&argv).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
            let (_, read) = matches.subcommand().unwrap();
            for id in paths {
                for p in read.get_many::<PathBuf>(id).unwrap() {
                    assert!(p.is_absolute() && p.ends_with("relative/folder"), "{argv:?}: {id} is {p:?}");
                }
            }
        }
    }
}
