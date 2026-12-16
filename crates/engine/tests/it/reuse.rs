//! Stage reuse and completion records (plans/plan.md §4.3 "Cache key", "Stage reuse";
//! plans/fv/jobs.md §4.3; the `Cache` cases of plans/plan.md §8.2). The tier-0 cases run the
//! test stages of `parallaxcraft-pipeline` (feature `test-stages`) on the real job system: a
//! chain, a stage that reads it, a state result, and a folder export. The second run of the MVP
//! exit on `phone-28` is tier 1.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_coord::cache::{BindingRef, CacheRecord, Repair, Retirement, Unavailable};
use parallaxcraft_engine::JobRequest;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::{
    AttemptEnd, BlockReason, FailurePolicy, JobState, JobStatus, PauseReason, StageOutcome,
};
use parallaxcraft_pipeline::workflow::{JobStep, Output};
use parallaxcraft_store::{ArtifactStore, Existence, QUARANTINE};
use parallaxcraft_types::ContentHash;

use super::jobs::{heads_of, stop_once};

pub(super) fn step(
    id: &str,
    stage: &str,
    inputs: &[(&str, &str)],
    params: BTreeMap<String, String>,
) -> JobStep {
    JobStep {
        id: id.into(),
        stage: stage.into(),
        enabled: true,
        inputs: inputs.iter().map(|(r, s)| ((*r).to_string(), (*s).to_string())).collect(),
        params,
        output: None,
    }
}

pub(super) fn params(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
}

/// Of one stage of a job: whether it reused a result, its task count, and what it published.
#[derive(Debug)]
pub(super) struct Seen {
    pub(super) reused: Option<String>,
    pub(super) tasks: usize,
    pub(super) published: Option<ContentHash>,
}

pub(super) fn seen(state: &JobState, step: &str) -> Seen {
    let s = state.stage(step).ok_or_else(|| format!("no stage {step}")).unwrap();
    let published = match &s.end {
        Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
        other => {
            assert!(other.is_some(), "stage {step} has no end");
            None
        }
    };
    Seen {
        reused: s.reuse.as_ref().map(|r| format!("{}/{}", r.job, r.stage)),
        tasks: state.active_tasks(s).count(),
        published,
    }
}

/// The steps of a tier-0 job: `chain` (`t.chain` with `segments`), `read` (reads the chain),
/// `heavy` (a state result), and with `dest` a folder export of two files.
pub(super) fn steps(segments: &str, dest: Option<&Path>) -> Vec<JobStep> {
    let mut steps = vec![
        step("chain", "t.chain", &[], params(&[("segments", segments)])),
        step("read", "t.read", &[("t.chain", "chain")], BTreeMap::new()),
        step("heavy", "t.heavy", &[], BTreeMap::new()),
    ];
    if let Some(dest) = dest {
        let mut export = step("export", "t.export", &[], params(&[("files", "2"), ("text", "reuse")]));
        export.output = Some(Output { path: dest.to_path_buf(), replace: false });
        steps.push(export);
    }
    steps
}

pub(super) fn start(
    h: &mut StageHarness,
    request_id: &str,
    steps: Vec<JobStep>,
) -> parallaxcraft_jobs::JobId {
    let request = JobRequest { request_id: request_id.into(), steps, pinned: BTreeMap::new() };
    h.engine_mut().start_job(&request, FailurePolicy::Stop).unwrap()
}

pub(super) fn run(h: &mut StageHarness, request_id: &str, steps: Vec<JobStep>) -> JobState {
    let job = start(h, request_id, steps);
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{request_id}: {:?}", parallaxcraft_engine::report_of(&state));
    state
}

fn completions(h: &StageHarness) -> usize {
    h.engine().coordinator().completions().len()
}

/// The payloads of a published product.
pub(super) fn payloads(h: &StageHarness, header: Option<ContentHash>) -> Vec<ContentHash> {
    let header = header.unwrap();
    let bytes = h.engine().project().store().get(&header, &ReadBudget { bytes: 1 << 20 }).unwrap();
    ProductContent::decode(&header, &bytes).unwrap().payloads.iter().map(|p| p.hash).collect()
}

/// The file of an artifact in the project's store.
fn artifact_path(h: &StageHarness, name: &ContentHash) -> PathBuf {
    let hex = name.to_hex();
    h.engine().project().path().join("products/artifacts").join(&hex[0..2]).join(&hex[2..4]).join(&hex)
}

/// Takes an artifact out of the project's store, as a lost file.
fn lose(h: &StageHarness, name: &ContentHash) {
    std::fs::remove_file(artifact_path(h, name)).unwrap();
}

/// What a case does to an artifact of the store.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Harm {
    /// The same length, another hash: the last byte changes.
    Damage,
    /// The file is gone.
    Lose,
    /// The check cannot read the location (a folder in its place): not a miss.
    Unreachable,
}

/// Harms an artifact; gives its original bytes.
pub(super) fn harm(h: &StageHarness, name: &ContentHash, how: Harm) -> Vec<u8> {
    let path = artifact_path(h, name);
    let original = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    match how {
        Harm::Damage => {
            let mut bytes = original.clone();
            *bytes.last_mut().unwrap() ^= 0x5a;
            std::fs::write(&path, bytes).unwrap();
        }
        Harm::Lose => {}
        Harm::Unreachable => std::fs::create_dir(&path).unwrap(),
    }
    original
}

/// Puts the original bytes of an artifact back at its location (an outside restore).
fn restore(h: &StageHarness, name: &ContentHash, original: &[u8]) {
    let path = artifact_path(h, name);
    if path.exists() {
        std::fs::remove_file(&path).unwrap();
    }
    std::fs::write(path, original).unwrap();
}

pub(super) fn retirements(h: &StageHarness) -> Vec<Retirement> {
    let records = h.engine().coordinator().cache_records();
    records
        .iter()
        .filter_map(|r| if let CacheRecord::Retirement(r) = r { Some(r.clone()) } else { None })
        .collect()
}

pub(super) fn repairs(h: &StageHarness) -> Vec<Repair> {
    let records = h.engine().coordinator().cache_records();
    records
        .iter()
        .filter_map(|r| if let CacheRecord::Repair(r) = r { Some(r.clone()) } else { None })
        .collect()
}

/// The result of a task of a job, and whether it was a cache hit.
pub(super) fn result_of(state: &JobState, task: &str) -> (ContentHash, bool) {
    let c = state.tasks.values().find(|t| t.spec.id.as_str() == task).and_then(|t| t.commit).unwrap();
    (c.output, c.attempt.is_none())
}

/// The files of an output folder and their bytes.
fn folder(path: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(path)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap())
        })
        .collect()
}

/// `no_independent_artifact_is_recomputed` (plans/plan.md §8.2 Cache): a second job with the
/// same inputs and parameters runs no task but its export's. Each other stage reuses the result
/// of the first job, names it, and publishes it again for this job: the same product and state
/// value. An export is never reused (the store keeps no copy of its files, pxc-j5t6): it writes
/// the same files again, at the new destination. The cache gets no second entry of a reused
/// stage, also across a reopen.
#[test]
fn no_independent_artifact_is_recomputed() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let (out_a, out_b) = (tmp.path().join("a"), tmp.path().join("b"));
    let first = run(&mut h, "first", steps("2", Some(&out_a)));
    let records = completions(&h);
    assert!(records >= first.tasks.len(), "one completion record for each committed task");

    let second = run(&mut h, "second", steps("2", Some(&out_b)));
    for step in ["chain", "read", "heavy"] {
        let (s, f) = (seen(&second, step), seen(&first, step));
        assert_eq!(s.reused, Some(format!("{}/{step}", first.job)), "{step}");
        assert_eq!((s.tasks, s.published), (0, f.published), "{step}");
    }
    let (s, f) = (seen(&second, "export"), seen(&first, "export"));
    assert!(s.reused.is_none(), "an export is never reused");
    assert_eq!(second.attempts.len(), 2, "only the export's two tasks ran: {:?}", second.attempts);
    assert_eq!(s.published, f.published, "the same files");
    assert_eq!(heads_of(&h, &format!("{}/chain", second.job)), 1, "the product is published for this job");
    assert_eq!(folder(&out_b), folder(&out_a));
    assert_eq!(folder(&out_b).len(), 2);
    let records = records + 2;
    assert_eq!(completions(&h), records, "a reuse adds no completion record; the export's tasks do");
    let h = h.reopen().unwrap();
    assert_eq!(completions(&h), records, "replay writes no record twice");
}

/// `no_dependent_artifact_is_reused` (plans/plan.md §8.2 Cache): a changed parameter reruns
/// exactly its stage and the stages that read it; a stage on another branch is still reused.
/// A result whose payload is gone is no candidate: the stage computes again (the same bytes),
/// while the stage it reads is reused.
#[test]
fn no_dependent_artifact_is_reused() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let first = run(&mut h, "first", steps("2", None));

    let changed = run(&mut h, "changed", steps("3", None));
    for step in ["chain", "read"] {
        let s = seen(&changed, step);
        assert!(s.reused.is_none() && s.tasks > 0, "{step}: {s:?}");
        assert_ne!(s.published, seen(&first, step).published, "{step}");
    }
    assert_eq!(seen(&changed, "heavy").reused, Some(format!("{}/heavy", first.job)));

    for digest in payloads(&h, seen(&first, "read").published) {
        lose(&h, &digest);
    }
    let again = run(&mut h, "payload gone", steps("2", None));
    assert_eq!(seen(&again, "chain").reused, Some(format!("{}/chain", first.job)));
    let read = seen(&again, "read");
    assert!(read.reused.is_none() && read.tasks > 0, "{read:?}");
    assert_eq!(read.published, seen(&first, "read").published, "the same computation, the same product");
    // Its task key and seed are those of the first job's task: the job and attempt are not in them.
    let digest = |job| {
        let completions = h.engine().coordinator().completions();
        let c = completions.iter().find(|c| c.job == job && c.kind == "t.digest");
        c.map(|c| (c.key, c.seed)).unwrap()
    };
    assert_eq!(digest(again.job), digest(first.job));
}

/// A changed default of a task kind (a value that no parameter names, pxc-neoe) reruns its stage
/// on the same project: neither the stage result nor the task's cached output is reused. The
/// value of before binds both again.
#[test]
fn a_changed_default_is_not_reused() {
    use parallaxcraft_pipeline::stages::test_stages::DIGEST_DEFAULT;
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let first = run(&mut h, "first", steps("2", None));

    DIGEST_DEFAULT.set(2);
    let changed = run(&mut h, "changed", steps("2", None));
    assert_eq!(seen(&changed, "chain").reused, Some(format!("{}/chain", first.job)));
    assert!(seen(&changed, "read").reused.is_none(), "{:?}", seen(&changed, "read"));
    assert!(!result_of(&changed, "read/digest").1, "the task ran, not a cache hit");

    DIGEST_DEFAULT.set(1);
    let back = run(&mut h, "back", steps("2", None));
    assert_eq!(seen(&back, "read").reused, Some(format!("{}/read", first.job)));
}

/// A stop after the `reuse` record and before its publication (plans/fv/jobs.md §4.3 "Stage
/// reuse"; §4.6 "Product commit protocol"): after the restart the result is checked again.
/// Intact, it is published once with no task; with a payload gone, old evidence never
/// publishes: the stage computes, and its plan drops the reuse.
#[test]
fn reuse_is_checked_again_after_a_restart() {
    for gone in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let mut h = StageHarness::new(tmp.path()).unwrap();
        let first = run(&mut h, "first", vec![step("chain", "t.chain", &[], params(&[("segments", "2")]))]);
        let job = start(&mut h, "second", vec![step("chain", "t.chain", &[], params(&[("segments", "2")]))]);
        h.set_stops(Some(stop_once("revision")));
        assert!(h.finish(job).is_err(), "gone {gone}: the run stopped");
        assert!(h.engine().coordinator().job(job).unwrap().stage("chain").unwrap().reuse.is_some());
        if gone {
            lose(&h, &payloads(&h, seen(&first, "chain").published)[0]);
        }

        let mut h = h.reopen().unwrap();
        let state = h.finish(job).unwrap();
        assert_eq!(state.status(), JobStatus::Ok, "gone {gone}");
        let s = seen(&state, "chain");
        assert_eq!(s.published, seen(&first, "chain").published, "gone {gone}");
        assert_eq!(heads_of(&h, &format!("{job}/chain")), 1, "gone {gone}: one publication");
        if gone {
            assert!(s.reused.is_none() && !state.attempts.is_empty(), "the stage computed: {s:?}");
        } else {
            assert!(s.reused.is_some() && state.attempts.is_empty(), "published from the reuse: {s:?}");
        }
    }
}

/// `corrupt_artifact_triggers_recompute` (plans/fv/jobs.md §4.5 rule 5; §4.6 "Tests"). Job A
/// runs a chain of two segments and its reduce; an output of A is harmed, and job B runs the
/// same step. The output is a payload of A's product, so the stage reuse misses and B's tasks
/// go through the task lookup: a binding is a candidate, checked before it is a hit.
/// - A wrong hash or a missing output: the segments hit; the reduce's binding is retired (a
///   damaged output is quarantined first, though A's head still references it), the task
///   computes, and a repair record becomes the binding, also after a restart.
/// - Another hash (a tolerant segment): the repair names the new output, the reduce has a new
///   key, and A's product is unchanged.
/// - Bytes restored before the retirement give a hit; after it only a repair binds the key.
/// - A stop after the quarantine record: replay moves the damaged bytes, never a valid
///   restoration.
/// - A check that cannot read the location starts nothing: the job pauses.
#[test]
fn corrupt_artifact_triggers_recompute() {
    let chain = |tolerant: bool| {
        let mut p = params(&[("segments", "2")]);
        if tolerant {
            p.insert("tolerant".into(), "1".into());
        }
        vec![step("chain", "t.chain", &[], p)]
    };
    let first = |tolerant: bool| {
        let tmp = tempfile::tempdir().unwrap();
        let mut h = StageHarness::new(tmp.path()).unwrap();
        let a = run(&mut h, "a", chain(tolerant));
        (tmp, h, a)
    };
    // The binding of a task of a job: its record, key, and output.
    let binding = |h: &StageHarness, job, task: &str| {
        let completions = h.engine().coordinator().completions();
        let c = completions.iter().find(|c| c.job == job && c.task.as_str() == task).unwrap();
        (c.binding(), c.key, c.outputs[0])
    };
    let present = |h: &StageHarness, name: &ContentHash| {
        matches!(h.engine().project().store().check(name), Ok(Existence::Present(_)))
    };

    for how in [Harm::Damage, Harm::Lose] {
        let (_tmp, mut h, a) = first(false);
        let (old, key, r) = binding(&h, a.job, "chain/reduce");
        harm(&h, &r, how);
        let b = run(&mut h, "b", chain(false));
        assert!(result_of(&b, "chain/chain-1").1 && result_of(&b, "chain/chain-1/2").1, "{how:?}: hits");
        assert_eq!(result_of(&b, "chain/reduce"), (r, false), "{how:?}: computed, the same bytes");
        let decision = match how {
            Harm::Damage => {
                let q = h.engine().coordinator().quarantines();
                assert_eq!(q.iter().map(|q| q.artifact).collect::<Vec<_>>(), [r]);
                let moved = h.engine().project().path().join(QUARANTINE).join(q[0].target());
                assert!(moved.is_file(), "the damaged bytes are in quarantine");
                Unavailable::Quarantined { output: r, quarantine: q[0].id }
            }
            _ => Unavailable::Absent { output: r },
        };
        assert_eq!(
            retirements(&h),
            [Retirement { key, binding: old, decision: decision.clone() }],
            "{how:?}"
        );
        let repair = repairs(&h);
        assert_eq!(repair.len(), 1, "{how:?}");
        assert_eq!((repair[0].replaces, &repair[0].decision), (old, &decision), "{how:?}");
        assert_eq!(
            (repair[0].completion.job, &repair[0].completion.outputs[..]),
            (b.job, &[r][..]),
            "{how:?}"
        );
        assert!(present(&h, &r), "{how:?}: the output is back");
        assert_eq!(seen(&b, "chain").published, seen(&a, "chain").published, "{how:?}: the same product");
        assert_eq!(heads_of(&h, &format!("{}/chain", a.job)), 1, "{how:?}: A's head is unchanged");
        let records = h.engine().coordinator().cache_records().len();
        let h = h.reopen().unwrap();
        assert_eq!(h.engine().coordinator().cache_records().len(), records, "{how:?}: no record twice");
        let active = h.engine().coordinator().bindings().active(&key).map(|c| c.binding());
        assert_eq!(active, Some(repair[0].completion.binding()), "{how:?}: the repair binds the key");
    }

    // Another hash: the end state of a tolerant chain is lost; its repair gives a new state.
    let (_tmp, mut h, a) = first(true);
    let (old, key, end) = binding(&h, a.job, "chain/chain-1/2");
    let (_, reduce_key, _) = binding(&h, a.job, "chain/reduce");
    harm(&h, &end, Harm::Lose);
    let b = run(&mut h, "b", chain(true));
    let repair = repairs(&h);
    assert_eq!(repair.len(), 1);
    assert_eq!((repair[0].replaces, repair[0].completion.key), (old, key));
    let new = repair[0].completion.outputs[0];
    assert_ne!(new, end, "another hash");
    assert_eq!(result_of(&b, "chain/chain-1/2"), (new, false));
    assert_ne!(binding(&h, b.job, "chain/reduce").1, reduce_key, "the consumer has a new key");
    assert_ne!(seen(&b, "chain").published, seen(&a, "chain").published);
    assert_eq!(heads_of(&h, &format!("{}/chain", a.job)), 1, "A's product is unchanged");
    let active = h.engine().coordinator().bindings().active(&key).map(|c| c.outputs.clone());
    assert_eq!(active, Some(vec![new]), "a later lookup binds the repair");

    // Restored before the retirement: a hit. After it: a repair, also with the same hash.
    for (label, retired) in [("retirement", false), ("records grant", true)] {
        let (_tmp, mut h, a) = first(false);
        let (old, _, r) = binding(&h, a.job, "chain/reduce");
        let original = harm(&h, &r, Harm::Lose);
        let job = start(&mut h, "b", chain(false));
        h.set_stops(Some(stop_once(label)));
        assert!(h.finish(job).is_err(), "{label}: the run stopped");
        restore(&h, &r, &original);
        let mut h = h.reopen().unwrap();
        let b = h.finish(job).unwrap();
        assert_eq!(b.status(), JobStatus::Ok, "{label}");
        assert_eq!(result_of(&b, "chain/reduce"), (r, !retired), "{label}");
        assert_eq!(retirements(&h).len(), usize::from(retired), "{label}");
        let replaced: Vec<BindingRef> = repairs(&h).iter().map(|r| r.replaces).collect();
        assert_eq!(replaced, if retired { vec![old] } else { vec![] }, "{label}");
    }

    // A stop after the quarantine record, before the move: replay moves the damaged bytes, and
    // leaves a valid restoration (then the stage is reused as it was).
    for restored in [false, true] {
        let (_tmp, mut h, a) = first(false);
        let (_, _, r) = binding(&h, a.job, "chain/reduce");
        let original = harm(&h, &r, Harm::Damage);
        let job = start(&mut h, "b", chain(false));
        h.set_stops(Some(stop_once("quarantine move")));
        assert!(h.finish(job).is_err(), "restored {restored}: the run stopped");
        let q = h.engine().coordinator().quarantines();
        assert_eq!(q.len(), 1, "restored {restored}: the record is durable before the move");
        let moved = h.engine().project().path().join(QUARANTINE).join(q[0].target());
        assert!(!moved.exists());
        if restored {
            restore(&h, &r, &original);
        }
        let mut h = h.reopen().unwrap();
        assert_eq!((moved.exists(), present(&h, &r)), (!restored, restored), "restored {restored}");
        let b = h.finish(job).unwrap();
        assert_eq!(b.status(), JobStatus::Ok, "restored {restored}");
        assert_eq!(seen(&b, "chain").published, seen(&a, "chain").published, "restored {restored}");
        let reused = seen(&b, "chain").reused.is_some();
        let expected = if restored { (true, 0, 0) } else { (false, 1, 1) };
        assert_eq!((reused, retirements(&h).len(), repairs(&h).len()), expected, "restored {restored}");
    }

    // A check that cannot read the location is not a miss: the job pauses before any attempt,
    // with no quarantine and no retirement.
    let (_tmp, mut h, a) = first(false);
    let (_, _, r) = binding(&h, a.job, "chain/reduce");
    let (_, _, state) = binding(&h, a.job, "chain/chain-1");
    harm(&h, &r, Harm::Lose);
    harm(&h, &state, Harm::Unreachable);
    let records = h.engine().coordinator().cache_records().len();
    let job = start(&mut h, "b", chain(false));
    let b = h.finish(job).unwrap();
    assert_eq!(b.pause.as_ref().map(|p| p.reason), Some(PauseReason::Storage), "{:?}", b.pause);
    assert!(b.attempts.is_empty() && b.tasks.values().all(|t| t.commit.is_none()));
    assert_eq!(h.engine().coordinator().cache_records().len(), records);
    assert!(h.engine().coordinator().quarantines().is_empty());
}

/// Damaged bytes at the name of a task's own output that no binding names (plans/fv/jobs.md
/// §4.5 rules 2 and 5): the reduce output of a chain is damaged in a project with no cache
/// record of it, so no lookup checks it first and the worker's `put` finds it. The host confirms
/// the damage and quarantines it, and the task runs again: the job ends `ok` with no pause.
#[test]
fn damaged_bytes_at_a_task_output_name_are_quarantined_and_the_task_runs_again() {
    let chain = || vec![step("chain", "t.chain", &[], params(&[("segments", "2")]))];
    let tmp = tempfile::tempdir().unwrap();
    let (r, original) = {
        let mut h = StageHarness::new(&tmp.path().join("a")).unwrap();
        let a = run(&mut h, "a", chain());
        let r = result_of(&a, "chain/reduce").0;
        (r, std::fs::read(artifact_path(&h, &r)).unwrap())
    };
    let mut h = StageHarness::new(&tmp.path().join("b")).unwrap();
    let path = artifact_path(&h, &r);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut damaged = original.clone();
    *damaged.last_mut().unwrap() ^= 0x5a;
    std::fs::write(&path, &damaged).unwrap();

    let b = run(&mut h, "b", chain());
    assert_eq!(result_of(&b, "chain/reduce"), (r, false));
    let blocked: Vec<BlockReason> = b
        .attempts
        .values()
        .filter_map(|a| match &a.end {
            Some(AttemptEnd::Blocked { reason, damaged, .. }) => {
                assert_eq!(*damaged, Some(r));
                Some(*reason)
            }
            _ => None,
        })
        .collect();
    assert_eq!(blocked, [BlockReason::DamagedOutput], "one retryable end, no storage pause");
    let q = h.engine().coordinator().quarantines();
    assert_eq!(q.iter().map(|q| q.artifact).collect::<Vec<_>>(), [r]);
    let moved = h.engine().project().path().join(QUARANTINE).join(q[0].target());
    assert_eq!(std::fs::read(moved).unwrap(), damaged, "the damaged bytes are in quarantine");
    assert_eq!(std::fs::read(&path).unwrap(), original, "the recompute published the name");
}

/// Tier 1 (nightly, not the gate): the second run of the MVP exit (plans/plan.md §10) on the 28
/// photos of `phone-28`, three requests on one project. The first computes C1, C2, C4, C5 (size
/// `PXC_C5_SIZE`, default `1/8`) and C6. The second, with unchanged inputs, lists and reads the
/// photos again (C1 never reuses) and reuses every other stage: no task runs, each publishes
/// the result of the first run again, and no completion record is added. The third changes only
/// the density of C6: C2, C4, and C5 are reused and C6 alone computes again, with a new cloud.
/// **MVP-C3 has not landed**, so the orientation is the stage snapshot of the reference run (the
/// one of the C5 case, input and never truth: D18), pinned by each request; the pipeline file
/// cannot pin it, so the requests run through the engine, not the CLI. The second run of C10
/// is in its own phone-28 case (`parallaxcraft-cli`, `c10_phone28_orthomosaic_end_to_end`,
/// through the CLI), whose orientation and surface are snapshots of another scene.
#[test]
#[ignore = "tier 1: phone-28; the orientation is a snapshot until MVP-C3 lands"]
fn second_run_reuses_every_landed_stage_on_phone28() {
    let size = std::env::var("PXC_C5_SIZE").unwrap_or_else(|_| "1/8".into());
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.add_source(&super::photos()).unwrap();
    // The image ids of the C3 snapshot come from an ingest of the same folder.
    let (_, inventory) = super::ingest(&mut h);
    let orientation = super::c04::snapshot(&h, &[(1, super::c05::phone28_component(&inventory))]);

    let request = |id: &str, density: &str| JobRequest {
        request_id: id.into(),
        steps: vec![
            step("ingest", "c01", &[], BTreeMap::new()),
            step(
                "match",
                "c02",
                &[("c01", "ingest")],
                parallaxcraft_pipeline::info::C02.checked_params(Default::default()).unwrap(),
            ),
            step("frame", "c04", &[], BTreeMap::new()),
            step("depth", "c05", &[("c01", "ingest"), ("c04", "frame")], params(&[("size", &size)])),
            step("dense", "c06", &[("c05", "depth")], params(&[("density", density)])),
        ],
        pinned: BTreeMap::from([("c03".to_string(), orientation)]),
    };
    let run = |h: &mut StageHarness, id: &str, density: &str| -> (JobState, Duration) {
        let started = Instant::now();
        let job = h.engine_mut().start_job(&request(id, density), FailurePolicy::Stop).unwrap();
        let state = h.finish(job).unwrap();
        (state, started.elapsed())
    };
    let completions = |h: &StageHarness| h.engine().coordinator().completions().len();
    let steps = ["ingest", "match", "frame", "depth", "dense"];

    // The first run computes every stage.
    let (first, t_first) = run(&mut h, "run-1", "100");
    let report = parallaxcraft_engine::report_of(&first);
    for step in steps {
        let s = seen(&first, step);
        assert!(s.reused.is_none() && s.tasks > 0 && s.published.is_some(), "{step}: {s:?}\n{report:#?}");
    }
    let cache_first = completions(&h);

    // Unchanged inputs: ingest reads again; the other stages publish the same results again
    // with no task, and the cache gets no second entry.
    let (second, t_second) = run(&mut h, "run-2", "100");
    let ingest = seen(&second, "ingest");
    assert!(ingest.reused.is_none() && ingest.tasks > 0, "{ingest:?}");
    assert_eq!(ingest.published, seen(&first, "ingest").published, "an unchanged folder gives the same list");
    for step in &steps[1..] {
        let (s, f) = (seen(&second, step), seen(&first, step));
        assert_eq!((s.reused, s.tasks), (Some(format!("{}/{step}", first.job)), 0), "{step}");
        assert_eq!(s.published, f.published, "{step}");
    }
    assert!(
        second.attempts.values().all(|a| a.task.as_str().starts_with("ingest/")),
        "only ingest runs tasks"
    );
    let reported = parallaxcraft_engine::report_of(&second);
    let reused: Vec<_> =
        reported.stages.iter().filter(|s| s.reused.is_some()).map(|s| s.step.as_str()).collect();
    assert_eq!(reused, &steps[1..]);
    assert_eq!(completions(&h), cache_first, "ingest and reused stages add no cache entry");

    // A changed density: only the dense cloud computes again.
    let (third, t_third) = run(&mut h, "run-3", "50");
    for step in ["match", "frame", "depth"] {
        let s = seen(&third, step);
        assert_eq!((s.reused.is_some(), s.published), (true, seen(&first, step).published), "{step}");
    }
    let dense = seen(&third, "dense");
    assert!(dense.reused.is_none() && dense.tasks > 0, "{dense:?}");
    assert!(dense.published.is_some() && dense.published != seen(&first, "dense").published);
    assert_eq!(completions(&h), cache_first + dense.tasks, "one completion record for each new task");

    let tasks: usize = steps.iter().map(|s| seen(&first, s).tasks).sum();
    eprintln!(
        "phone-28 reuse (C5 size {size}): first run {t_first:.1?} ({tasks} tasks, {cache_first} completion \
         records); second run {t_second:.1?} (ingest {} tasks, 4 stages reused); density 50: \
         {t_third:.1?} (dense {} tasks)",
        ingest.tasks, dense.tasks
    );
}

/// The speed record (plans/speed.md §S7): a run gives one row for each stage that ran in it,
/// with its attempts; a run again of the same request marks every stage as reused (its time is
/// no compute time), and the record reads back from its file format unchanged.
#[test]
fn the_speed_record_has_a_row_per_stage_and_marks_reuse() {
    use parallaxcraft_commands::speed::{CacheState, SPEED_FORMAT, SpeedRecord};
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let first = run(&mut h, "first", steps("2", None));
    let rows = SpeedRecord::of(&h.engine().report(first.job));
    let names: Vec<&str> = rows.iter().map(|r| r.step.as_str()).collect();
    assert_eq!(names, ["chain", "read", "heavy"]);
    for r in &rows {
        assert_eq!(r.speed.cache, CacheState::Computed, "{r:?}");
        assert!(r.speed.attempts >= 1, "{r:?}");
    }
    assert_eq!(rows[0].speed.settings.get("segments").map(String::as_str), Some("2"));

    let second = run(&mut h, "second", steps("2", None));
    let rows = SpeedRecord::of(&h.engine().report(second.job));
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.speed.cache == CacheState::Reused && r.speed.attempts == 0), "{rows:?}");

    let record = SpeedRecord {
        format: SPEED_FORMAT,
        fixture: "run".into(),
        run: "warm".into(),
        host: BTreeMap::new(),
        build: "test".into(),
        started: 0,
        total_ms: 1,
        status: "ok".into(),
        rows,
    };
    let text = serde_json::to_string(&record).unwrap();
    assert_eq!(serde_json::from_str::<SpeedRecord>(&text).unwrap(), record);
}

/// A stage whose one-item batches are all in the item cache takes every item by its item key,
/// with no attempt, and the hits that a lookup round writes together are all durable
/// (pxc-y4hr: the hits of a round are one durable step).
#[test]
fn item_hits_of_a_round_are_durable() {
    let (state, _) = super::bench_coord::item_hit_replay(12);
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    assert!(state.attempts.is_empty(), "every item is a hit");
    let hits = state.tasks.values().filter(|t| t.commit.is_some_and(|c| c.attempt.is_none())).count();
    assert_eq!(hits, 12);
}
