//! Tier 1 of the item reuse and the clean-up (plans/fv/jobs.md row M1-07; §4.3 "Item keys inside
//! batches", §4.5 "Lifetime and clean-up"): `phone-28` through the CLI program and a pipeline
//! file to C3, first with 24 of the 28 photos, then with all of them, then `project clean`, then
//! once more unchanged.
//!
//! `Swarm/jobs.py run --gpu -- cargo test --release -p parallaxcraft-cli --test it
//! items::item_reuse_and_cleanup_on_phone_28 -- --ignored --nocapture`; `PXC_REUSE_GPU` is the
//! `--gpu` of the runs (default `auto`; `off` for the CPU times).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use parallaxcraft_commands::CommandResult;
use parallaxcraft_engine::{Engine, Execution};
use parallaxcraft_jobs::{JobId, JobState};
use parallaxcraft_project::OpenMode;

use super::program;

/// The job of a run, as the project holds it.
fn job_of(project: &Path, result: &CommandResult) -> JobState {
    let engine = Engine::open(project, OpenMode::ReadOnly, "e2e", Execution::Threads { slots: 1 }).unwrap();
    let job = JobId(result.job.as_deref().unwrap().parse().unwrap());
    engine.coordinator().job(job).unwrap().clone()
}

/// For each task kind of a job (`match/features`: the step of the pipeline file and the local
/// name up to its first `-` or `/`), the items it computed and the items the cache gave (a task
/// hit or an item hit).
fn work(state: &JobState) -> BTreeMap<String, (usize, usize)> {
    let mut out = BTreeMap::new();
    for t in state.tasks.values().filter(|t| !t.superseded) {
        let Some(commit) = t.commit else { continue };
        let Some((stage, local)) = t.spec.id.as_str().split_once('/') else { continue };
        let kind = local.split(['-', '/']).next().unwrap_or(local);
        let entry = out.entry(format!("{stage}/{kind}")).or_insert((0, 0));
        let n = t.spec.items.len().max(1);
        if commit.attempt.is_some() {
            entry.0 += n;
        } else {
            entry.1 += n;
        }
    }
    out
}

/// The pairs (`a-b`) whose verification a job computed, and those it planned.
fn verified(state: &JobState) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut computed = BTreeSet::new();
    let mut planned = BTreeSet::new();
    for t in state.tasks.values().filter(|t| !t.superseded) {
        if !t.spec.id.as_str().starts_with("match/verify-") {
            continue;
        }
        planned.extend(t.spec.items.iter().cloned());
        if t.commit.is_some_and(|c| c.attempt.is_some()) {
            computed.extend(t.spec.items.iter().cloned());
        }
    }
    (computed, planned)
}

#[test]
#[ignore = "tier 1: phone-28 to C3, three runs and a clean-up"]
fn item_reuse_and_cleanup_on_phone_28() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let all = repo.join("fixtures/phone-28/photos");
    let mut names: Vec<String> = fs::read_dir(&all)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.to_ascii_lowercase().ends_with(".jpeg") || n.to_ascii_lowercase().ends_with(".jpg"))
        .collect();
    names.sort();
    assert_eq!(names.len(), 28);
    let tmp = tempfile::tempdir().unwrap();
    let work_dir = tmp.path();
    let photos = work_dir.join("photos");
    fs::create_dir(&photos).unwrap();
    let put = |name: &String| {
        if fs::hard_link(all.join(name), photos.join(name)).is_err() {
            fs::copy(all.join(name), photos.join(name)).unwrap();
        }
    };
    let gpu = std::env::var("PXC_REUSE_GPU").unwrap_or_else(|_| "auto".into());
    let data = work_dir.join("data");
    fs::create_dir(&data).unwrap();
    let project = work_dir.join("project.pxc");
    let run = |name: &str, mode: &str| -> CommandResult {
        let text = format!(
            "version = 1\n[project]\npath = \"project.pxc\"\nmode = \"{mode}\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
             [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n",
            photos.to_str().unwrap()
        );
        let file = work_dir.join(format!("{name}.toml"));
        fs::write(&file, text).unwrap();
        let start = Instant::now();
        let out = program(&data)
            .args(["--gpu", &gpu, "pipeline", "run", file.to_str().unwrap(), "--request-id", name])
            .output()
            .unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let result: CommandResult = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
            .unwrap();
        eprintln!("{name} (--gpu {gpu}): {seconds:.1} s, {:?}", result.status);
        for s in &result.stages {
            eprintln!(
                "  {} {} {:.1} s (gpu {:.1} s) tasks {} committed {} reused {:?} ran on {:?}",
                s.stage,
                s.outcome,
                s.speed.as_ref().map_or(0, |v| v.wall_ms) as f64 / 1000.0,
                s.speed.as_ref().and_then(|v| v.gpu_ms).unwrap_or(0) as f64 / 1000.0,
                s.tasks,
                s.committed,
                s.reused,
                s.ran_on,
            );
        }
        assert_eq!(out.status.code(), Some(0), "{result:#?}");
        for s in &result.stages {
            assert!(
                matches!(s.outcome.as_str(), "ok" | "partial"),
                "{} ended {}: {:?}",
                s.stage,
                s.outcome,
                s.reason
            );
        }
        result
    };

    // 1. 24 photos.
    for n in &names[..24] {
        put(n);
    }
    let first = job_of(&project, &run("reuse-1", "create"));
    let w1 = work(&first);
    eprintln!("reuse-1 computed and cached items: {w1:?}");
    assert_eq!(w1.get("match/features"), Some(&(24, 0)), "{w1:?}");

    // 2. All 28 (the four new ones sort last, so the 24 keep their image ids): the features of
    // the 24 and the pairs that both runs select do not run again.
    for n in &names[24..] {
        put(n);
    }
    let second = job_of(&project, &run("reuse-2", "open"));
    let w2 = work(&second);
    eprintln!("reuse-2 computed and cached items: {w2:?}");
    assert_eq!(w2.get("match/features"), Some(&(4, 24)), "only the new images compute features: {w2:?}");
    let (_, before) = verified(&first);
    let (computed, planned) = verified(&second);
    let again: Vec<&String> = computed.intersection(&before).collect();
    assert!(again.is_empty(), "verified again: {again:?}");
    eprintln!(
        "reuse-2 pairs: {} planned, {} computed, {} of them new",
        planned.len(),
        computed.len(),
        planned.difference(&before).count()
    );

    // 3. The clean-up: what nothing needs goes, with its size.
    let out = program(&data)
        .args(["project", "clean", project.to_str().unwrap(), "--grace", "0s"])
        .output()
        .unwrap();
    let clean: CommandResult = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{e}: {}", String::from_utf8_lossy(&out.stderr)))
        .unwrap();
    eprintln!("project clean: {:?} {:?} {:?}", clean.status, clean.counts, clean.reasons);
    assert_eq!(out.status.code(), Some(0), "{clean:#?}");
    let count = |k: &str| clean.counts.get(k).copied().unwrap_or(0);
    assert!(count("clean.removed") > 0 && count("clean.freed_bytes") > 0, "{:?}", clean.counts);

    // 4. Unchanged: every stage after ingest is reused, and nothing runs.
    let third = run("reuse-3", "open");
    for s in third.stages.iter().filter(|s| s.stage != "c01") {
        assert!(s.reused.is_some(), "{} was not reused: {s:?}", s.stage);
    }
    let w3 = work(&job_of(&project, &third));
    let ran: Vec<_> = w3.iter().filter(|(k, v)| !k.starts_with("ingest/") && v.0 > 0).collect();
    assert!(ran.is_empty(), "{ran:?}");
}
