//! Tier-0 cases of the job system extras (MVP-00c): chains of segments, export replacement
//! and recovery, and CPU admission, each on a test stage of `parallaxcraft-pipeline` (feature
//! `test-stages`), on the real job system and local store, tasks in threads. A stop is the
//! coordinator's test hook ([`StageHarness::set_stops`]) followed by a reopen: a new epoch
//! that replays the recovery set.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parallaxcraft_engine::Admission;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::{
    Assignment, AttemptEnd, AttemptId, Executor, JobId, JobState, JobStatus, PauseReason, StageOutcome,
    TaskSpec, TaskState,
};
use parallaxcraft_pipeline::workflow::Output;
use parallaxcraft_project::Stream;
use parallaxcraft_types::Resources;
use parallaxcraft_worker::{Worker, Workstation};

/// A hook that stops once, before the first step whose label is `label`.
pub(super) fn stop_once(label: &'static str) -> parallaxcraft_coord::Stops {
    let fired = Arc::new(AtomicBool::new(false));
    Arc::new(move |l: &str| l == label && !fired.swap(true, Ordering::SeqCst))
}

/// The tasks of chain `chain` of stage `step`, in segment order.
fn segments<'a>(state: &'a JobState, chain: &str) -> Vec<&'a TaskState> {
    let mut s: Vec<&TaskState> =
        state.task_values().filter(|t| t.spec.segment.as_ref().is_some_and(|s| s.chain == chain)).collect();
    s.sort_by_key(|t| t.spec.segment.as_ref().map(|s| s.index));
    s
}

/// The number of records of `name` in the recovery set of the project.
fn records_named(h: &StageHarness, name: &str) -> usize {
    let replay = h.engine().project().replay().unwrap();
    replay
        .entries
        .iter()
        .filter(|e| matches!(e.stream, Stream::Job { .. }))
        .filter(|e| e.item.get("record").and_then(toml::Value::as_str) == Some(name))
        .count()
}

/// The segment cases of `coordinator_replay_restores_graph` on the real job system: a chain
/// runs several segments; a stop after segment 1 committed `continue` and before its addition
/// gives exactly one segment 2 after the restart, and the chain ends at its `done`. A chain
/// that ends `stalled` is an unsuccessful end of the stage, not a task failure or a pause.
#[test]
fn coordinator_replay_restores_graph_with_chains() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let job = h.start_with_params("t.chain", &[], None, &[("segments", "3"), ("max", "5")]).unwrap();
    h.set_stops(Some(stop_once("records segment_added")));
    let stopped = h.finish(job);
    assert!(stopped.is_err(), "the run stopped before the addition: {stopped:?}");
    assert_eq!(records_named(&h, "segment_added"), 0);

    let mut h = h.reopen().unwrap();
    let state = h.engine().coordinator().job(job).unwrap().clone();
    let chain = segments(&state, "chain-1");
    assert_eq!(chain.len(), 2, "replay added segment 2 from the committed state");
    assert!(chain[0].commit.is_some() && chain[1].commit.is_none());
    assert_eq!(records_named(&h, "segment_added"), 1);

    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok);
    let chain = segments(&state, "chain-1");
    let ids: Vec<&str> = chain.iter().map(|t| t.spec.id.as_str()).collect();
    assert_eq!(ids, ["t.chain/chain-1", "t.chain/chain-1/2", "t.chain/chain-1/3"]);
    for t in &chain {
        let commits = state.attempts.values().filter(|a| a.task == t.spec.id && a.end.is_some()).count();
        assert_eq!(commits, 1, "{} ran once", t.spec.id);
    }
    assert_eq!(records_named(&h, "segment_added"), 2, "no addition was made twice");
    let end = chain[2].commit.map(|c| c.output).unwrap();
    let reduce = state.tasks.values().find(|t| t.spec.id.as_str() == "t.chain/reduce").unwrap();
    assert_eq!(state.bound_inputs(&reduce.spec), [end], "the reduce read only the end state");

    // A chain that ends `stalled`: the stage ends with no valid solution; the job is not paused.
    let state = h.run_with_params("t.chain", &[], &[("segments", "2"), ("done", "stalled")]).unwrap();
    assert_eq!(state.status(), JobStatus::Failed);
    assert!(state.pause.is_none());
    assert!(matches!(state.stages[0].end, Some(StageOutcome::NoValidSolution { .. })));
    assert_eq!(segments(&state, "chain-1").len(), 2, "no segment after `done`");

    // A repaired segment (plans/fv/jobs.md §4.5 rule 5, within a job): the state of segment 1
    // is lost after its commit; segment 2 cannot read it, and the host plans segment 1 again
    // (`.r1`). Tolerant, the repair gives another hash: segment 2, planned on the lost state,
    // is superseded, and the repaired state decides again, once, also after a stop between
    // the repair's commit and its decisions.
    let added = records_named(&h, "segment_added");
    let job = h.start_with_params("t.chain", &[], None, &[("segments", "2"), ("tolerant", "1")]).unwrap();
    h.set_stops(Some(stop_once("records segment_added")));
    assert!(h.finish(job).is_err(), "the run stopped before segment 2");
    let h = h.reopen().unwrap();
    let state = h.engine().coordinator().job(job).unwrap().clone();
    let lost = segments(&state, "chain-1")[0].commit.unwrap().output;
    let hex = lost.to_hex();
    let path =
        h.engine().project().path().join("products/artifacts").join(&hex[0..2]).join(&hex[2..4]).join(&hex);
    std::fs::remove_file(path).unwrap();
    let mut h = h;
    h.set_stops(Some(stop_once("records stage_plan segment_added")));
    assert!(h.finish(job).is_err(), "the run stopped before the repair's decisions");
    let mut h = h.reopen().unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    let active: Vec<&str> =
        segments(&state, "chain-1").iter().filter(|t| !t.superseded).map(|t| t.spec.id.as_str()).collect();
    assert_eq!(active, ["t.chain/chain-1.r1", "t.chain/chain-1/2.2"]);
    let task = |id: &str| state.tasks.values().find(|t| t.spec.id.as_str() == id).unwrap();
    assert!(task("t.chain/chain-1").superseded && task("t.chain/chain-1/2").superseded);
    assert_ne!(task("t.chain/chain-1.r1").commit.map(|c| c.output), Some(lost), "another hash");
    let waited = state.attempts.values().filter(|a| a.task.as_str() == "t.chain/chain-1/2");
    assert!(
        waited.clone().count() == 1
            && waited.clone().all(|a| matches!(
                a.end,
                Some(AttemptEnd::Blocked { reason: parallaxcraft_jobs::BlockReason::InputUnavailable, .. })
            )),
        "segment 2 waited for the repair, with no pause"
    );
    assert_eq!(records_named(&h, "segment_added"), added + 2, "segment 2, then once after the repair");
    let end = task("t.chain/chain-1/2.2").commit.map(|c| c.output).unwrap();
    assert_eq!(state.bound_inputs(&task("t.chain/reduce").spec), [end], "the reduce read the new end state");
}

/// pxc-79nw: an interrupted job is not ended, and a project can have many. A load holds the
/// newest one whole and an outline of each other one, whose interrupted attempts it still
/// recovers; such a job is read again, the same, when it is asked for or runs.
#[test]
fn interrupted_jobs_rest_until_they_run() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let params = [("segments", "3"), ("max", "5")];
    let jobs: Vec<JobId> =
        (0..3).map(|_| h.start_with_params("t.chain", &[], None, &params).unwrap()).collect();
    h.set_stops(Some(stop_once("records segment_added")));
    assert!(h.finish(jobs[0]).is_err(), "the run of the oldest job stopped");
    assert_eq!(records_named(&h, "segment_added"), 0);

    let h = h.reopen().unwrap();
    let coord = h.engine().coordinator();
    assert_eq!(coord.whole_jobs(), 1, "the newest job");
    assert_eq!(records_named(&h, "segment_added"), 1, "the recovery of a job that rests after it");
    let recovered = coord.visit(jobs[0], JobState::clone).unwrap();
    assert_eq!(segments(&recovered, "chain-1").len(), 2);
    assert_eq!(coord.whole_jobs(), 1, "a visited job is not kept");
    let head = coord.head(jobs[0]).unwrap();
    assert_eq!((head.status, head.request_id.as_str()), (recovered.status(), recovered.request_id.as_str()));
    assert!(!head.ended);

    let mut h = h.reopen().unwrap();
    let coord = h.engine().coordinator();
    assert_eq!(coord.job(jobs[0]).unwrap(), &recovered, "a restart changes nothing of it");
    assert_eq!(coord.whole_jobs(), 2, "a job that was asked for stays until the next run");
    let state = h.finish(jobs[1]).unwrap();
    assert_eq!(state.status(), JobStatus::Ok);
    assert_eq!(h.engine().coordinator().whole_jobs(), 1, "the job that ran");
    let state = h.finish(jobs[0]).unwrap();
    assert_eq!(state.status(), JobStatus::Ok);
    assert_eq!(segments(&state, "chain-1").len(), 3);

    let h = h.reopen().unwrap();
    assert_eq!(h.engine().coordinator().job(jobs[0]).unwrap(), &state, "its records give the same state");
}

/// The durable steps of an export that replaces an old output, in order.
const EXPORT_STEPS: [&str; 9] = [
    "export intent",
    "export stage",
    "export staged",
    "export backup",
    "export publish",
    "export flush",
    "export outcome",
    "export remove backup",
    "records stage_end",
];

/// Starts a job of `t.export` to `dest`: one file (`files` 0) or a folder of `files` files.
fn export(h: &mut StageHarness, dest: &Path, replace: bool, files: u32, text: &str) -> JobId {
    let n = files.to_string();
    let output = Output { path: dest.to_path_buf(), replace };
    h.start_with_params("t.export", &[], Some(output), &[("files", &n), ("text", text)]).unwrap()
}

/// What is at `path`: the text of a file (under the empty name), or of each file of a folder.
fn read_output(path: &Path) -> BTreeMap<String, String> {
    if !path.is_dir() {
        return BTreeMap::from([(String::new(), std::fs::read_to_string(path).unwrap())]);
    }
    std::fs::read_dir(path)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (e.file_name().into_string().unwrap(), std::fs::read_to_string(e.path()).unwrap())
        })
        .collect()
}

/// The output of `t.export` with `files` and `text`.
fn expected(files: u32, text: &str) -> BTreeMap<String, String> {
    if files == 0 {
        return BTreeMap::from([(String::new(), format!("{text}\nfile\n"))]);
    }
    (1..=files).map(|n| (format!("part-{n}.txt"), format!("{text}\npart-{n}\n"))).collect()
}

/// The staging and backup names in `dir`.
fn leftovers(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.contains(".pxc-staging-") || n.contains(".pxc-backup-"))
        .collect();
    names.sort();
    names
}

/// The number of export records of `name` in the recovery set.
fn export_records(h: &StageHarness, name: &str) -> usize {
    let replay = h.engine().project().replay().unwrap();
    replay
        .entries
        .iter()
        .filter(|e| e.stream == Stream::Exports)
        .filter(|e| e.item.get("record").and_then(toml::Value::as_str) == Some(name))
        .count()
}

#[cfg(unix)]
fn inode(path: &Path) -> u64 {
    std::os::unix::fs::MetadataExt::ino(&std::fs::symlink_metadata(path).unwrap())
}

/// The export records of `name` of one job (its operations are `<job>/...`).
fn job_export_records(h: &StageHarness, job: JobId, name: &str) -> usize {
    let replay = h.engine().project().replay().unwrap();
    let prefix = format!("{job}/");
    replay
        .entries
        .iter()
        .filter(|e| e.stream == Stream::Exports)
        .filter(|e| e.item.get("record").and_then(toml::Value::as_str) == Some(name))
        .filter(|e| e.item.get("op").and_then(toml::Value::as_str).is_some_and(|op| op.starts_with(&prefix)))
        .count()
}

/// The export cases of `product_commit_survives_each_crash_point`: a folder export that
/// replaces an old output stops before each of its durable steps (one project, a destination
/// for each stop); after the restart the new output is published exactly once, from the one
/// intent made before its tasks, and the old output, its backup and the staged files are gone
/// (a staged set with no staging record is checked again and finished). The single-file form has
/// its stops in the other export cases.
#[test]
fn product_commit_survives_each_crash_point_export_steps() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    for (n, label) in EXPORT_STEPS.into_iter().enumerate() {
        let case = format!("stop before {label}");
        let out = tmp.path().join(format!("out-{n}"));
        let dest = out.join("model");
        let old = export(&mut h, &dest, false, 2, "old");
        assert_eq!(h.finish(old).unwrap().status(), JobStatus::Ok, "{case}");
        let job = export(&mut h, &dest, true, 2, "new");
        h.set_stops(Some(stop_once(label)));
        assert!(h.finish(job).is_err(), "{case}: the run stopped");

        h = h.reopen().unwrap();
        let state = h.finish(job).unwrap();
        assert_eq!(state.status(), JobStatus::Ok, "{case}");
        assert_eq!(read_output(&dest), expected(2, "new"), "{case}");
        assert_eq!(job_export_records(&h, job, "published"), 1, "{case}: one publication");
        assert_eq!(job_export_records(&h, job, "intent"), 1, "{case}: one intent");
        assert_eq!(job_export_records(&h, job, "refused"), 0, "{case}");
        assert!(leftovers(&out).is_empty(), "{case}: {:?}", leftovers(&out));
    }
}

/// The other export cases of `product_commit_survives_each_crash_point`: cancel before and after
/// the publication, a destination that recovery cannot explain, a protected backup, the
/// refusals before any write, a declared `unrepresentable` end, and a failed flush.
#[cfg(unix)]
#[test]
fn product_commit_survives_each_crash_point_export_cases() {
    // A folder replacement cancelled before its publication: the stop after the old output
    // moved to its backup name, a cancel, and a stop before the restore; recovery puts the old
    // output back whole and publishes nothing.
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("out");
    let dest = out.join("model");
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let old = export(&mut h, &dest, false, 2, "old");
    h.finish(old).unwrap();
    let job = export(&mut h, &dest, true, 2, "new");
    h.set_stops(Some(stop_once("export publish")));
    assert!(h.finish(job).is_err());
    h.set_stops(Some(stop_once("export restore")));
    assert!(h.engine_mut().cancel_job(job).is_err(), "the cancel is durable, the restore is not");
    let mut h = h.reopen().unwrap();
    assert_eq!(read_output(&dest), expected(2, "old"), "the old output is back, whole");
    assert!(leftovers(&out).is_empty());
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Cancelled);
    assert_eq!(export_records(&h, "published"), 1);

    // Cancelled after the publication, before its durability step: the new output stays.
    let job = export(&mut h, &dest, true, 2, "new");
    h.set_stops(Some(stop_once("export flush")));
    assert!(h.finish(job).is_err());
    h.set_stops(None);
    h.engine_mut().cancel_job(job).unwrap();
    assert_eq!(read_output(&dest), expected(2, "new"));
    assert!(leftovers(&out).is_empty());
    let state = h.engine().coordinator().job(job).unwrap();
    assert!(matches!(state.stages[0].end, Some(StageOutcome::Ok { published: Some(_) })));

    // Equal bytes that another program put at the destination are not ours: the export pauses,
    // keeps every file, and the job has no final result.
    let dest = out.join("equal.txt");
    let job = export(&mut h, &dest, false, 0, "new");
    h.set_stops(Some(stop_once("export publish")));
    assert!(h.finish(job).is_err());
    std::fs::write(&dest, &expected(0, "new")[""]).unwrap();
    let foreign = inode(&dest);
    let mut h = h.reopen().unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.pause.as_ref().map(|p| p.reason), Some(PauseReason::Export), "{:?}", state.pause);
    assert!(!state.ended);
    assert_eq!(inode(&dest), foreign);
    assert_eq!(leftovers(&out).len(), 1, "the staged file is kept");

    // A staged object replaced after its staging record is not published.
    let dest = out.join("swap.txt");
    let old = export(&mut h, &dest, false, 0, "old");
    h.finish(old).unwrap();
    let job = export(&mut h, &dest, true, 0, "new");
    h.set_stops(Some(stop_once("export backup")));
    assert!(h.finish(job).is_err());
    let staged = out.join(leftovers(&out).into_iter().find(|n| n.starts_with(".swap.txt.")).unwrap());
    std::fs::remove_file(&staged).unwrap();
    std::fs::write(&staged, "other\n").unwrap();
    let mut h = h.reopen().unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.pause.as_ref().map(|p| p.reason), Some(PauseReason::Export));
    assert_eq!(read_output(&dest), expected(0, "old"));
    assert_eq!(std::fs::read_to_string(&staged).unwrap(), "other\n");

    // A stop after the outcome and before the backup removal: a backup that became a
    // protected source in the meantime is kept.
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("out");
    let dest = out.join("model.txt");
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let old = export(&mut h, &dest, false, 0, "old");
    h.finish(old).unwrap();
    let job = export(&mut h, &dest, true, 0, "new");
    h.set_stops(Some(stop_once("export remove backup")));
    assert!(h.finish(job).is_err());
    let backup = leftovers(&out);
    assert!(matches!(backup.as_slice(), [b] if b.contains(".pxc-backup-")), "{backup:?}");
    h.add_files(&out, &[&backup[0]]).unwrap();
    let mut h = h.reopen().unwrap();
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    assert_eq!(leftovers(&out), backup, "the protected backup stays");

    // Refusals before any write: no replace permission (also with equal bytes), a link, a
    // source photo, the project folder, and a folder that holds an unrelated file.
    std::fs::write(out.join("photo.jpg"), "photo").unwrap();
    h.add_files(&out, &["photo.jpg"]).unwrap();
    std::os::unix::fs::symlink(out.join("photo.jpg"), out.join("link.txt")).unwrap();
    std::fs::create_dir_all(out.join("mine")).unwrap();
    std::fs::write(out.join("mine/notes.txt"), "mine").unwrap();
    let equal = out.join("equal.txt");
    std::fs::write(&equal, &expected(0, "new")[""]).unwrap();
    let project = h.engine().project().path().join("reports/model.txt");
    let intents = export_records(&h, "intent");
    for (dest, replace, files) in [
        (equal.as_path(), false, 0),
        (&out.join("link.txt"), true, 0),
        (&out.join("photo.jpg"), true, 0),
        (&project, true, 0),
        (&out.join("mine"), true, 2),
    ] {
        let job = export(&mut h, dest, replace, files, "new");
        let state = h.finish(job).unwrap();
        assert_eq!(state.status(), JobStatus::Failed, "{}", dest.display());
        assert!(matches!(state.stages[0].end, Some(StageOutcome::NoValidSolution { .. })));
    }
    assert_eq!(export_records(&h, "intent"), intents, "a refusal writes nothing");
    assert_eq!(std::fs::read_to_string(out.join("photo.jpg")).unwrap(), "photo");
    assert_eq!(read_output(&out.join("mine")), BTreeMap::from([("notes.txt".into(), "mine".into())]));
    assert!(!project.exists());

    // A declared `unrepresentable` end: a terminal end of the stage in the step of the attempt
    // end, with no retry and no publication; the intent made before the task ends `refused`.
    let output = Output { path: out.join("never.txt"), replace: false };
    let job = h.start_with_params("t.export", &[], Some(output), &[("unrepresentable", "1")]).unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Failed);
    assert!(state.pause.is_none());
    assert!(
        matches!(&state.stages[0].end, Some(StageOutcome::NoValidSolution { reason }) if reason.contains("unrepresentable")),
        "{:?}",
        state.stages[0].end
    );
    assert_eq!(state.attempts.len(), 1, "no retry");
    assert_eq!(export_records(&h, "intent"), intents + 1, "the intent before the task");
    assert_eq!(job_export_records(&h, job, "refused"), 1, "it ends with nothing published");
    assert!(!out.join("never.txt").exists());
    assert!(!leftovers(&out).iter().any(|n| n.starts_with(".never.txt.")), "{:?}", leftovers(&out));

    // A failed flush after the publication is a storage error, never a confirmed write: the job
    // pauses with its intent open and keeps the old output's backup; after the resume, recovery
    // flushes, records the publication once, and removes the backup.
    let dest = out.join("flush.txt");
    let old = export(&mut h, &dest, false, 0, "old");
    h.finish(old).unwrap();
    let published = export_records(&h, "published");
    let job = export(&mut h, &dest, true, 0, "new");
    h.set_stops(Some(stop_once("export flush fails")));
    let state = h.finish(job).unwrap();
    assert_eq!(state.pause.as_ref().map(|p| p.reason), Some(PauseReason::Storage), "{:?}", state.pause);
    assert!(!state.ended);
    assert_eq!(export_records(&h, "published"), published, "no outcome");
    assert!(leftovers(&out).iter().any(|n| n.starts_with(".flush.txt.pxc-backup-")), "the backup stays");
    h.set_stops(None);
    h.engine_mut().resume_job(job).unwrap();
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    assert_eq!(read_output(&dest), expected(0, "new"));
    assert_eq!(export_records(&h, "published"), published + 1);
    assert!(!leftovers(&out).iter().any(|n| n.starts_with(".flush.txt.")), "{:?}", leftovers(&out));
}

/// An export is written to the disk once (pxc-j5t6 choice B): its tasks write at the staging name
/// of the intent made before them, and the store keeps no copy. What attempts left beside the
/// set is removed before the staging record; a staged file that changed before the host's check
/// ends the step with nothing published and its files removed; a job cancelled before the staging
/// record removes its staged files on the next start.
#[test]
fn export_staging_leftovers_are_finished_or_removed() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("out");
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let staging_of = |out: &Path, name: &str| {
        out.join(
            leftovers(out).into_iter().find(|n| n.starts_with(&format!(".{name}.pxc-staging-"))).unwrap(),
        )
    };

    // Stray files of attempts that stopped, beside a folder set and beside a single file: removed,
    // never published. The bytes are not in the store.
    let dest = out.join("model");
    let job = export(&mut h, &dest, false, 2, "new");
    h.set_stops(Some(stop_once("export stage")));
    assert!(h.finish(job).is_err());
    let staging = staging_of(&out, "model");
    std::fs::write(staging.join(".part-1.txt.part-a9"), "partial").unwrap();
    std::fs::write(staging.join(".scratch-a9-3"), "part").unwrap();
    let mut h = h.reopen().unwrap();
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    assert_eq!(read_output(&dest), expected(2, "new"));
    assert!(leftovers(&out).is_empty(), "{:?}", leftovers(&out));
    let store = h.engine().project().store();
    for text in expected(2, "new").values() {
        let hash = parallaxcraft_artifact::plain_hash(text.as_bytes());
        assert!(
            parallaxcraft_store::ArtifactStore::read_parts(store, &hash, &mut |_| Ok(())).is_err(),
            "the store holds no copy"
        );
    }

    let dest = out.join("one.txt");
    let job = export(&mut h, &dest, false, 0, "new");
    h.set_stops(Some(stop_once("export stage")));
    assert!(h.finish(job).is_err());
    let part = format!("{}.part-a7", staging_of(&out, "one.txt").display());
    std::fs::write(&part, "partial").unwrap();
    let mut h = h.reopen().unwrap();
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    assert_eq!(read_output(&dest), expected(0, "new"));
    assert!(!Path::new(&part).exists());

    // A staged file that changed after its task: nothing is published, the files go.
    let dest = out.join("changed");
    let job = export(&mut h, &dest, false, 2, "new");
    h.set_stops(Some(stop_once("export stage")));
    assert!(h.finish(job).is_err());
    std::fs::write(staging_of(&out, "changed").join("part-1.txt"), "other\n").unwrap();
    let mut h = h.reopen().unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Failed);
    assert!(
        matches!(&state.stages[0].end, Some(StageOutcome::NoValidSolution { reason }) if reason.contains("staged files")),
        "{:?}",
        state.stages[0].end
    );
    assert!(!dest.exists());
    assert!(leftovers(&out).is_empty(), "{:?}", leftovers(&out));

    // Cancelled with its files staged and no staging record; the stop comes before their removal:
    // the next start removes them.
    let dest = out.join("cancelled");
    let job = export(&mut h, &dest, false, 2, "new");
    h.set_stops(Some(stop_once("export stage")));
    assert!(h.finish(job).is_err());
    h.set_stops(Some(stop_once("export discard")));
    assert!(h.engine_mut().cancel_job(job).is_err(), "the cancel is durable, the removal is not");
    assert_eq!(leftovers(&out).len(), 1);
    let mut h = h.reopen().unwrap();
    assert!(leftovers(&out).is_empty(), "{:?}", leftovers(&out));
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Cancelled);
    assert_eq!(job_export_records(&h, job, "refused"), 1);
    assert!(!dest.exists());
}

/// The export cases of `mcp_roots_are_enforced` (app subplan §3.5 "The engine checks access
/// too"): a job that keeps a client's rights writes only through the handle of its write root.
/// A folder in the root that became a link out of it after the plan, and a root that is another
/// directory now, are refused with nothing written outside; a replaced destination that has a
/// hard link outside the root keeps the bytes of that link; a new folder in the root is made
/// through the root.
#[cfg(unix)]
#[test]
fn mcp_roots_are_enforced_on_export_writes() {
    use parallaxcraft_engine::rights::JobRights;
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().canonicalize().unwrap();
    let (root, outside) = (base.join("root"), base.join("outside"));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let mut h = StageHarness::new(&base.join("work")).unwrap();
    h.keep_rights(Some(JobRights::of(&[], std::slice::from_ref(&root)).unwrap()));
    let refused = |state: &JobState, why: &str| {
        let reason = match &state.stages[0].end {
            Some(StageOutcome::NoValidSolution { reason }) => reason.clone(),
            other => format!("not refused: {other:?}"),
        };
        assert!(reason.contains(why), "{reason}");
    };

    // A new folder in the root: made through it, and the export lands.
    let dest = root.join("new").join("model.txt");
    let job = export(&mut h, &dest, false, 0, "new");
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    assert_eq!(read_output(&dest), expected(0, "new"));

    // A folder of the root that is a link out of it now.
    std::os::unix::fs::symlink(&outside, root.join("away")).unwrap();
    let job = export(&mut h, &root.join("away").join("model.txt"), false, 0, "new");
    refused(&h.finish(job).unwrap(), "outside the roots of the job");
    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0, "nothing written outside");

    // A replaced destination with a hard link outside the root: the link keeps its bytes.
    let dest = root.join("linked.txt");
    std::fs::write(&dest, "old\n").unwrap();
    std::fs::hard_link(&dest, outside.join("linked.txt")).unwrap();
    let job = export(&mut h, &dest, true, 0, "new");
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    assert_eq!(read_output(&dest), expected(0, "new"));
    assert_eq!(std::fs::read_to_string(outside.join("linked.txt")).unwrap(), "old\n");

    // The root is another directory at its path now.
    std::fs::rename(&root, base.join("root-moved")).unwrap();
    std::fs::create_dir(&root).unwrap();
    let job = export(&mut h, &root.join("model.txt"), false, 0, "new");
    refused(&h.finish(job).unwrap(), "not the folder that the job was given");
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0, "nothing written in the new folder");
}

const GIB: u64 = 1 << 30;

fn budget(memory: u64, record: Option<&Path>) -> Admission {
    Admission {
        budget: Resources::cpu(4, memory, GIB),
        record: record.map(Path::to_path_buf),
        gpus: Vec::new(),
    }
}

fn heavy(h: &mut StageHarness, memory: u64, small: u64) -> JobId {
    let (m, s) = (memory.to_string(), small.to_string());
    h.start_with_params("t.heavy", &[], None, &[("memory", &m), ("small", &s)]).unwrap()
}

/// The measured memory of a task class raises the reservations of its new tasks (pxc-76jb;
/// plans/fv/jobs.md §4.7: the reservation holds the peak working set): a class that used 3
/// times its declaration reserves 3 times it, never past the node's budget (catches a measured
/// peak that is only shown, never used, as C3's 6.1 GB against 512 MiB on 415 photos).
#[test]
fn a_measured_peak_raises_the_reservation_of_its_class() {
    let tmp = tempfile::tempdir().unwrap();
    let record = tmp.path().join("ws/reservations.toml");
    std::fs::create_dir_all(record.parent().unwrap()).unwrap();
    let class = parallaxcraft_coord::speed::kind_class("t.work", parallaxcraft_jobs::CPU_PROFILE, None);
    let speeds = format!(
        "[[classes.\"{class}\"]]\nat = 1\nversion = 1\nwork = 1.0\nheld_ms = 1.0\n[classes.\"{class}\".used]\n\
         attempts = 1\nitems = 1\nwall_ms = 1\nwritten_bytes = 0\nstartup_ms = 0\nstartups = 0\n\
         own_per_reserved_milli = 3000\n"
    );
    std::fs::write(record.parent().unwrap().join("speeds.toml"), speeds).unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(8 * GIB, Some(&record)));
    let job = heavy(&mut h, GIB, 4 * GIB);
    let state = h.finish(job).unwrap();
    let task = state.tasks.values().next().unwrap();
    let memory: Vec<u64> = task.spec.resources.iter().map(|r| r.memory).collect();
    assert_eq!(memory, [3 * GIB, 8 * GIB], "3 times each declaration, at most the node's 8 GiB");
}

/// The memory preflight of later stages (pxc-76jb; plans/fv/jobs.md §4.12 "Preflight"): a job
/// whose later stage (planned only from the result of the one before) cannot fit the node is
/// refused before its first stage runs, not after it (as a too-large C6 or C8 on gopro-415 was,
/// after half an hour of C1 to C5).
#[test]
fn a_job_whose_later_stage_cannot_fit_is_refused_before_its_first() {
    use super::reuse::{params, start, step};
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(GIB, None));
    let four = (4 * GIB).to_string();
    let steps = vec![
        step("chain", "t.chain", &[], params(&[("segments", "2")])),
        step("read", "t.read", &[("t.chain", "chain")], params(&[("memory", &four)])),
    ];
    let job = start(&mut h, "preflight", steps);
    let state = h.finish(job).unwrap();
    let pause = state.pause.clone().unwrap();
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    assert!(pause.detail.contains("step read needs at least 4096 MiB"), "{}", pause.detail);
    assert!(state.attempts.is_empty(), "nothing ran before the refusal");
}

/// The resource cases of `failures_never_skip_good_input` (plans/fv/jobs.md §4.7, §4.12): a
/// task that no variant lets fit the full budget pauses the job before any grant, never a
/// skip; after a larger budget and a resume the variant that fits runs, with no budget used.
#[test]
fn failures_never_skip_good_input_resource_cases() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(GIB, None));
    let job = heavy(&mut h, 4 * GIB, 2 * GIB);
    let state = h.finish(job).unwrap();
    let pause = state.pause.clone().unwrap();
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    assert!(pause.detail.contains("memory"), "{}", pause.detail);
    assert!(state.attempts.is_empty(), "no grant before the pause");
    assert!(state.tasks.values().all(|t| t.skip.is_none()));

    h.set_admission(budget(3 * GIB, None));
    h.engine_mut().resume_job(job).unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok);
    let variants: Vec<u32> = state.attempts.values().map(|a| a.variant).collect();
    assert_eq!(variants, [1], "one attempt, of the variant that fits");
}

/// The split at run time (pxc-8rsu): a task whose kind splits and that no variant lets fit the
/// node is superseded by its parts, each within the node, and the job completes with no pause
/// (catches the shortfall pause of a task that could be cut, as C6 fuse tiles on a smaller node);
/// at its smallest unit the job pauses as a kind without a split does.
#[test]
fn a_task_too_large_for_the_node_runs_as_its_parts() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(GIB, None));
    let run = |h: &mut StageHarness, least: u64| {
        let (m, least) = ((4 * GIB).to_string(), least.to_string());
        let job =
            h.start_with_params("t.heavy", &[], None, &[("memory", &m), ("small", &m), ("split", &least)]);
        h.finish(job.unwrap()).unwrap()
    };
    let state = run(&mut h, GIB / 4);
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    let parts: Vec<_> = state.tasks.values().filter(|t| !t.superseded).collect();
    // 4 GiB halved until a part fits seven eighths of the node: 8 parts of 512 MiB.
    assert_eq!(parts.len(), 8);
    assert!(parts.iter().all(|t| t.commit.is_some() && t.spec.resources[0].memory == GIB / 2));
    assert!(parts.iter().all(|t| t.spec.replaces.is_some()), "each part names the task it replaces");
    assert_eq!(state.attempts.len(), 8, "no attempt of a task that cannot fit");

    // A part may not go below 2 GiB: the smallest unit pauses the job before any grant.
    let state = run(&mut h, 2 * GIB);
    let pause = state.pause.clone().unwrap();
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    assert!(state.attempts.is_empty());
}

/// Threads inside a task (plans/fv/platform.md §3.10 rule 4): a task that asks for N CPU slots
/// is granted and admitted as N and runs in a pool of N threads, nested parallel loops
/// included; a request above the node's CPU budget runs with the whole budget, no shortfall.
#[test]
fn a_task_runs_in_a_pool_of_its_cpu_slots() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(GIB, None));
    for (cpu, threads) in [("3", 3), ("64", 4)] {
        let job = h
            .start_with_params("t.heavy", &[], None, &[("cpu", cpu), ("nested", "1"), ("case", cpu)])
            .unwrap();
        let state = h.finish(job).unwrap();
        assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
        let output = state.tasks.values().find_map(|t| t.commit.map(|c| c.output)).unwrap();
        let (_, pool, peak): (Vec<String>, usize, usize) =
            parallaxcraft_pipeline::stage::get_json(h.engine().project().store(), &output, "t.work").unwrap();
        assert_eq!(pool, threads, "the pool has the granted slots (asked {cpu})");
        assert!((2..=threads).contains(&peak), "the nested loop ran on {peak} threads at once, of {threads}");
    }
}

/// Admission across processes (plans/fv/jobs.md §4.7; plans/fv/platform.md §3.9): the
/// reservations of another process count, and ready work waits for them (no shortfall, no
/// pause) and runs when they end; a reservation whose holder has ended is dropped.
#[cfg(target_os = "linux")]
#[test]
fn admission_counts_the_reservations_of_the_workstation() {
    use parallaxcraft_worker::{ProcessIdentity, Reservation};
    let tmp = tempfile::tempdir().unwrap();
    let record = tmp.path().join("workstation/reservations.toml");
    let ws = Workstation::new(&record);
    let mut gone = std::process::Command::new("sleep").arg("30").spawn().unwrap();
    let held = |key: &str, holder, memory| Reservation {
        key: key.into(),
        holder,
        resources: Resources::cpu(0, memory, 0),
        device: None,
    };
    let both = vec![
        held("gone", ProcessIdentity::of(gone.id()), 3 * GIB),
        held("other", ProcessIdentity::current(), 2 * GIB),
    ];
    ws.reserve(&Resources::UNLIMITED, both).unwrap();
    gone.kill().unwrap();
    gone.wait().unwrap();

    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(3 * GIB, Some(&record)));
    let job = heavy(&mut h, 2 * GIB, 2 * GIB);
    let release = {
        let ws = ws.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            ws.release(&["other".into()]).unwrap();
        })
    };
    let since = std::time::Instant::now();
    let state = h.finish(job).unwrap();
    release.join().unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    assert!(
        since.elapsed() >= std::time::Duration::from_millis(250),
        "the task waited for the other process"
    );
    assert_eq!(state.attempts.len(), 1, "no grant before the resources were free");
    assert!(
        ws.reservations().unwrap().is_empty(),
        "the ended holder is dropped, the task's reservation ended"
    );
}

/// A ready task never waits for ever (pxc-7x6w; plans/fv/jobs.md §4.7, §4.12): with nothing of
/// its job running and no reservation of another process to wait for, memory that another program
/// holds may never come back (a phone-42 C6 waited 56 h on a Mac beside a browser): after the
/// limit the job pauses with the shortfall and the note, and continues when the memory is back.
#[test]
fn ready_work_that_waits_for_other_programs_memory_pauses_its_job() {
    use parallaxcraft_worker::{MachineMemory, MachineWatch};
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(8 * GIB, None));
    // Another program holds 12 of the machine's 16 GiB: the tasks may use about 3 GiB now.
    let machine = Arc::new(std::sync::Mutex::new(MachineMemory { total: 16 * GIB, available: 4 * GIB }));
    h.set_machine(MachineWatch::Given(Arc::clone(&machine)), std::time::Duration::from_millis(300));
    let job = heavy(&mut h, 4 * GIB, 4 * GIB);
    let state = h.finish(job).unwrap();
    let pause = state.pause.clone().expect("the job pauses, it does not wait for ever");
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    assert!(pause.detail.contains("other programs") && pause.detail.contains("16.0 GiB"), "{}", pause.detail);
    assert!(state.attempts.is_empty(), "no grant while the memory was taken");

    machine.lock().unwrap().available = 15 * GIB;
    h.engine_mut().resume_job(job).unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
}

/// A task planned for the whole node that can be cut runs as its parts when other programs keep
/// holding the memory (pxc-g952s: the last C6 tile of a run on a 48 GB Mac waited beside 22 GiB of
/// other programs, and the same run planned for less memory ended in a minute), each part within
/// what is free; one whose parts would not fit either is not cut, and its job pauses.
#[test]
fn a_waiting_task_is_cut_to_the_memory_that_other_programs_leave() {
    use parallaxcraft_worker::{MachineMemory, MachineWatch};
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(8 * GIB, None));
    let machine = MachineMemory { total: 16 * GIB, available: 4 * GIB };
    let machine = MachineWatch::Given(Arc::new(std::sync::Mutex::new(machine)));
    h.set_machine(machine, std::time::Duration::from_millis(600));
    let m = (4 * GIB).to_string();
    let run = |h: &mut StageHarness, least: u64| {
        let params = [("memory", m.as_str()), ("small", &m), ("split", &least.to_string())];
        let job = h.start_with_params("t.heavy", &[], None, &params).unwrap();
        h.finish(job).unwrap()
    };
    let state = run(&mut h, GIB);
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    let parts: Vec<_> = state.tasks.values().filter(|t| !t.superseded).collect();
    // About 3 GiB are free: 4 GiB cut once.
    assert_eq!(parts.len(), 2);
    assert!(parts.iter().all(|t| t.commit.is_some() && t.spec.resources[0].memory == 2 * GIB));

    let state = run(&mut h, 3 * GIB);
    assert_eq!(state.pause.as_ref().map(|p| p.reason), Some(PauseReason::ResourceShortfall));
    assert!(state.tasks.values().all(|t| !t.superseded), "a task that cannot be cut stays as it is");
}

/// Plans `task` alone in the first round of a stage, and cuts it in two halves of its memory; keeps
/// the memory that it was asked to cut it to.
struct OneTask {
    task: TaskSpec,
    room: std::sync::Mutex<Option<u64>>,
}

impl OneTask {
    /// `t.work` with the reservation of each variant and its profile.
    fn new(variants: &[(Resources, &str)]) -> Self {
        let text = "id = \"work\"\nkind = \"t.work\"\nkind_version = 1\nrequired = true\nsplits = true\n";
        let mut task: TaskSpec = toml::from_str(text).unwrap();
        task.variants = u32::try_from(variants.len()).unwrap();
        (task.resources, task.profiles) = variants.iter().map(|(r, p)| (*r, (*p).to_string())).unzip();
        Self { task, room: std::sync::Mutex::new(None) }
    }

    fn named(&self, stage: &parallaxcraft_jobs::StageSpec, name: &str) -> TaskSpec {
        let id = toml::Value::String(format!("{}/{name}", stage.id)).try_into().unwrap();
        TaskSpec { id, ..self.task.clone() }
    }
}

impl parallaxcraft_coord::Planner for OneTask {
    fn plan(
        &self,
        _job: &JobState,
        stage: &parallaxcraft_jobs::StageSpec,
        _items: &parallaxcraft_coord::cache::Bindings,
    ) -> Result<(Vec<TaskSpec>, bool), parallaxcraft_coord::PlanFailure> {
        Ok((vec![self.named(stage, "work")], true))
    }

    fn split(
        &self,
        _job: &JobState,
        stage: &parallaxcraft_jobs::StageSpec,
        task: &TaskSpec,
        full: &Resources,
    ) -> Option<Vec<TaskSpec>> {
        *self.room.lock().unwrap() = Some(full.memory);
        let half = |name| TaskSpec {
            resources: task.resources.iter().map(|r| Resources { memory: r.memory / 2, ..*r }).collect(),
            ..self.named(stage, name)
        };
        Some(vec![half("work-1"), half("work-2")])
    }

    fn assemble(
        &self,
        _job: &JobState,
        _stage: &parallaxcraft_jobs::StageSpec,
    ) -> Result<parallaxcraft_coord::StageResult, parallaxcraft_coord::PlanFailure> {
        Err(parallaxcraft_coord::PlanFailure::Invalid("no task of the test ends".into()))
    }
}

/// A worker that reports `free` and refuses every attempt (its admission sees less).
struct Refuses {
    budget: Resources,
    free: Resources,
    note: Option<String>,
    asked: std::sync::Mutex<Vec<Assignment>>,
}

impl Executor for Refuses {
    fn free_slots(&self) -> usize {
        1
    }
    fn budget(&self) -> Option<Resources> {
        Some(self.budget)
    }
    fn free(&self) -> Option<Resources> {
        Some(self.free)
    }
    fn memory_note(&self) -> Option<String> {
        self.note.clone()
    }
    fn start(&self, assignments: Vec<Assignment>) {
        self.asked.lock().unwrap().extend(assignments);
    }
    fn wait(&self) -> Option<parallaxcraft_jobs::Finished> {
        let a = self.asked.lock().unwrap().pop()?;
        let end = AttemptEnd::NoFit { detail: "memory: asks more than is free".into() };
        Some(parallaxcraft_jobs::Finished { job: a.job, attempt: a.attempt, end, usage: None })
    }
    fn wait_for(&self, _timeout: std::time::Duration) -> parallaxcraft_jobs::Waited {
        self.wait().map_or(parallaxcraft_jobs::Waited::Idle, parallaxcraft_jobs::Waited::Finished)
    }
    fn stop(&self, _job: JobId, _attempt: AttemptId) {}
}

/// Runs a job of `planner` on `executor` until it pauses, its waits for memory `wait` long.
fn until_paused(planner: &OneTask, executor: &Refuses, wait: std::time::Duration) -> JobState {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_machine(parallaxcraft_worker::MachineWatch::System, wait);
    let job = heavy(&mut h, GIB, GIB);
    let state = h.finish_on(job, planner, executor).unwrap();
    let pause = state.pause.as_ref().expect("the job pauses, it does not go on for ever");
    assert_eq!(pause.reason, PauseReason::ResourceShortfall);
    state
}

/// A worker that keeps refusing what it reported room for gets no stream of grants (pxc-g952s: a
/// run wrote 40 record files a second for 30 minutes, 98,000 in all; plans/fv/jobs.md §4.7): the
/// grants come at growing intervals, and the wait ends as any other, with the pause that says what
/// was refused.
#[test]
fn refused_grants_are_held_and_their_job_pauses() {
    let budget = Resources::cpu(4, 8 * GIB, GIB);
    let worker = Refuses { budget, free: budget, note: None, asked: Default::default() };
    let task = OneTask::new(&[(Resources::cpu(1, GIB, 0), "cpu")]);
    let state = until_paused(&task, &worker, std::time::Duration::from_millis(1000));
    let pause = state.pause.as_ref().unwrap();
    assert!(pause.detail.contains("asks more than is free"), "{}", pause.detail);
    // Holds of 0.1, 0.2, 0.4 and 0.8 s: one second has room for 5 grants.
    let grants = state.attempts.len();
    assert!((2..=5).contains(&grants), "{grants} grants");
}

/// On unified memory the variant that waits is the GPU one, with its GPU memory, though the CPU
/// variant would fit what other programs leave (pxc-g952s, the numbers of the Mac run): the task
/// is cut to the memory beside that GPU memory, so its parts run on the GPU.
#[test]
fn a_gpu_task_that_waits_on_unified_memory_is_cut_beside_its_gpu_memory() {
    let budget = Resources::cpu(4, 42 * GIB, GIB).unified_gpu(4, 36 * GIB);
    let free = budget.minus(&Resources::cpu(0, 18 * GIB, 0));
    let host = Resources::cpu(1, 18 * GIB, 0);
    let gpu = Resources { gpu: 1, gpu_lease_memory: 10 * GIB, ..host };
    assert!(!gpu.fits(&free) && host.fits(&free) && gpu.fits(&budget));
    let note = Some("other programs use 18 GiB".to_string());
    let worker = Refuses { budget, free, note, asked: Default::default() };
    let task = OneTask::new(&[(gpu, "gpu:gpu"), (host, "cpu")]);
    let state = until_paused(&task, &worker, std::time::Duration::from_millis(600));
    assert_eq!(*task.room.lock().unwrap(), Some(14 * GIB), "24 GiB free less 10 for the GPU");
    assert_eq!(state.tasks.values().filter(|t| t.superseded).count(), 1);
    assert!(!state.attempts.is_empty(), "the parts fit what is free");
    assert!(state.attempts.values().all(|a| a.variant == 0), "on the GPU");
}

/// The reservation cases of `worker_stop_at_each_crash_point_is_safe`: a reservation is in
/// the workstation record before the runner gets the task and stays after a cancel until the
/// runner reports its end; a grant that does not fit goes back with `no_fit`.
#[test]
fn worker_stop_at_each_crash_point_is_safe_reservations() {
    let tmp = tempfile::tempdir().unwrap();
    let h = StageHarness::new(tmp.path()).unwrap();
    let record = tmp.path().join("workstation/reservations.toml");
    let ws = Workstation::new(&record);
    let store = h.engine().project().path().display().to_string();
    let worker = Worker::threads("test", &store, 2).with_admission(budget(GIB, Some(&record)));
    let spec: TaskSpec =
        toml::from_str("id = \"t.heavy/work-1\"\nkind = \"t.work\"\nkind_version = 1\nrequired = true\n[params]\nmillis = \"5000\"")
            .unwrap();
    let assignment = |attempt| Assignment {
        job: JobId(9),
        attempt: AttemptId(attempt),
        spec: spec.clone(),
        inputs: vec![],
        resources: Resources::cpu(1, 600 << 20, 0),
        variant: 0,
        device: None,
    };
    worker.start(vec![assignment(1)]);
    let held: Vec<String> = ws.reservations().unwrap().into_iter().map(|r| r.key).collect();
    assert_eq!(held, [format!("{store}#j9-a1")]);

    worker.start(vec![assignment(2)]);
    let refused = worker.wait().unwrap();
    assert_eq!(refused.attempt, AttemptId(2));
    assert!(matches!(&refused.end, AttemptEnd::NoFit { detail } if detail.contains("memory")), "{refused:?}");

    worker.stop(JobId(9), AttemptId(1));
    assert_eq!(ws.reservations().unwrap().len(), 1, "a cancel does not end the reservation");
    let ended = worker.wait().unwrap();
    assert_eq!(ended.attempt, AttemptId(1));
    assert!(ws.reservations().unwrap().is_empty(), "the end from the runner ends it");
}

/// pxc-fp4j: a task that panics ends its attempt with the panic's message, and the job pauses
/// as for any task error (it used to wait for ever); the next job of the process still runs.
#[test]
fn a_task_that_panics_ends_its_job() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let state = h.run_with_params("t.heavy", &[], &[("panic", "index out of bounds in a test")]).unwrap();
    assert_eq!(state.pause.as_ref().map(|p| p.reason), Some(PauseReason::TaskFailed), "{:?}", state.pause);
    assert!(!state.attempts.is_empty());
    for a in state.attempts.values() {
        assert!(
            matches!(&a.end, Some(AttemptEnd::Error { code, detail })
                if code == "panic" && detail.contains("index out of bounds in a test")),
            "{:?}",
            a.end
        );
    }
    assert_eq!(h.run("t.heavy", &[]).unwrap().status(), JobStatus::Ok);
}

/// The current `t.chain` products of the head revision.
fn current_chain_products(h: &StageHarness) -> usize {
    h.products().unwrap().iter().filter(|(kind, _, current)| kind == "t.chain" && *current).count()
}

/// The head records of a commit.
pub(super) fn heads_of(h: &StageHarness, commit: &str) -> usize {
    let replay = h.engine().project().replay().unwrap();
    replay
        .entries
        .iter()
        .filter(|e| e.stream == Stream::Heads)
        .filter(|e| {
            e.item.get("decision").and_then(|d| d.get("commit")).and_then(toml::Value::as_str) == Some(commit)
        })
        .count()
}

/// A stage is planned as soon as the stage that it reads has ended, also while a long task of
/// another stage runs (pxc-q3eb: gopro-415's C10 was planned 215 s after C8 had ended, when two
/// C6 tiles had ended). The long task is stopped once the plan is there.
#[test]
fn a_stage_is_planned_while_another_stages_task_runs() {
    use super::reuse::{params, start, step};
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    h.set_admission(budget(GIB, None));
    let steps = vec![
        step("heavy", "t.heavy", &[], params(&[("millis", "20000")])),
        step("chain", "t.chain", &[], params(&[("segments", "1")])),
        step("read", "t.read", &[("t.chain", "chain")], BTreeMap::new()),
    ];
    let job = start(&mut h, "beside", steps);
    let cancel = Arc::new(AtomicBool::new(false));
    let (c, ended) = (cancel.clone(), AtomicBool::new(false));
    h.set_stops(Some(Arc::new(move |l: &str| {
        if l.contains("stage_end") {
            ended.store(true, Ordering::SeqCst);
        } else if l.contains("stage_plan") && ended.load(Ordering::SeqCst) {
            c.store(true, Ordering::SeqCst);
        }
        false
    })));
    h.engine_mut().run_job(job, &cancel).unwrap();
    let state = h.engine().coordinator().job(job).unwrap();
    let committed =
        |step: &str| state.tasks.values().filter(|t| t.stage == step && t.commit.is_some()).count();
    assert!(committed("chain") > 0 && state.stage("read").unwrap().generation > 0);
    assert_eq!(committed("heavy"), 0, "the plan came before the end of the long task");
}

/// Starts a `t.chain` job with two segments and a reduce (several grants, ends, an addition,
/// and the product commit). Each `case` has its own stage key, so the job computes: a repeat of
/// a published stage would reuse it (plans/fv/jobs.md §4.3 "Stage reuse").
fn chain_job(h: &mut StageHarness, case: usize) -> JobId {
    h.start_with_params("t.chain", &[], None, &[("segments", "2"), ("case", &case.to_string())]).unwrap()
}

/// The one-writer job cases of `worker_stop_at_each_crash_point_is_safe` and
/// `product_commit_survives_each_crash_point`: a run of a product stage stops before each of
/// its durable steps (the grants that lease, the ends that commit an output, the segment
/// addition, the revision, the head of step 4, the stage and job ends), one job for each stop
/// in one project. After the restart each task has exactly one committed result, and the job
/// has zero or one publication before the rest of the run and exactly one after it, which is
/// the one current product. A setup edit between steps 3 and 4 is not lost.
#[test]
fn product_commit_survives_each_crash_point_job_steps() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let job = chain_job(&mut h, 0);
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let s = seen.clone();
    h.set_stops(Some(Arc::new(move |l: &str| {
        s.lock().unwrap().push(l.to_string());
        false
    })));
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    let labels = seen.lock().unwrap().clone();
    for step in
        ["records grant", "records end", "records segment_added", "revision", "head", "records stage_end"]
    {
        assert!(labels.iter().any(|l| l == step), "{step} in {labels:?}");
    }
    for (n, label) in labels.iter().enumerate() {
        let case = format!("stop before step {n}, {label}");
        let job = chain_job(&mut h, n + 1);
        let commit = format!("{job}/t.chain");
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = count.clone();
        h.set_stops(Some(Arc::new(move |_: &str| c.fetch_add(1, Ordering::SeqCst) == n)));
        assert!(h.finish(job).is_err(), "{case}: the run stopped");
        if label == "head" {
            // A setup edit between step 3 (the revision) and step 4 (the head).
            h.save_setting("t.note", format!("kept {n}").as_str()).unwrap();
        }

        h = h.reopen().unwrap();
        assert!(heads_of(&h, &commit) <= 1, "{case}");
        let state = h.finish(job).unwrap();
        assert_eq!(state.status(), JobStatus::Ok, "{case}: {:?}", state.pause);
        assert_eq!(heads_of(&h, &commit), 1, "{case}: one publication, never two");
        assert_eq!(current_chain_products(&h), 1, "{case}");
        for t in state.tasks.values() {
            let commits = state
                .attempts
                .values()
                .filter(|a| a.task == t.spec.id && matches!(a.end, Some(AttemptEnd::Committed { .. })))
                .count();
            // A cache hit is a result with no committed attempt.
            let hit = usize::from(t.commit.is_some_and(|c| c.attempt.is_none()));
            assert_eq!(commits + hit, 1, "{case}: {} has one result", t.spec.id);
        }
        if label == "head" {
            let project = h.engine().project();
            let (_, revision) = project.current_revision(&project.replay().unwrap()).unwrap();
            let note = revision.block(1).and_then(|b| b.settings.get("t.note").cloned());
            assert_eq!(note, Some(toml::Value::String(format!("kept {n}"))), "{case}: no lost edit");
        }
    }
}

/// pxc-3kgo: the grants that follow a batch of ends are in the record file of the ends, so one
/// durable step settles the ends and frees the slots. A stop between that file and the
/// completion records of its commits loses neither: the granted tasks, which no worker got, run
/// after the restart, and each task has one committed result and one completion record.
#[test]
fn ends_and_the_next_grants_are_one_durable_step() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let job = h.start_with_params("t.heavy", &[], None, &[("tasks", "12")]).unwrap();
    let merged = Arc::new(AtomicBool::new(false));
    let m = merged.clone();
    h.set_stops(Some(Arc::new(move |l: &str| {
        if l.starts_with("records end") && l.ends_with(" grant") {
            m.store(true, Ordering::SeqCst);
        }
        l == "completions" && m.load(Ordering::SeqCst)
    })));
    let stopped = h.finish(job);
    assert!(matches!(&stopped, Err(e) if e.to_string().contains("completions")), "{stopped:?}");

    h = h.reopen().unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    assert!(state.attempts.values().any(|a| a.lost), "the granted attempts that no worker got");
    for t in state.tasks.values() {
        let ends = state
            .attempts_of(&t.spec.id)
            .filter(|(_, a)| matches!(a.end, Some(AttemptEnd::Committed { .. })));
        assert_eq!(ends.count(), 1, "{}", t.spec.id);
    }
    let cached = h.engine().project().replay().unwrap().entries;
    assert_eq!(cached.iter().filter(|e| e.stream == Stream::Cache).count(), 12);
}

/// pxc-jcu4: a plan round and the grants that follow it are one durable step, and a later round
/// goes with the end before it (ingest plans its read tasks from the committed listing). One mark
/// confirms them, and a stop between their files leaves a state that the restart completes: each
/// task with one committed result, the inventory published once.
#[test]
fn a_plan_round_and_its_grants_are_one_durable_step() {
    let tmp = tempfile::tempdir().unwrap();
    let tree = super::two_photos(tmp.path());
    let project = |name: &str| {
        let mut h = StageHarness::new(&tmp.path().join(name)).unwrap();
        h.add_source(&tree).unwrap();
        let job = h.start_with_params("c01", &[], None, &[]).unwrap();
        (h, job)
    };
    // The label of each file before it is written, with the number of marks then.
    let (mut h, job) = project("whole");
    let marks = h.engine().project().path().join("run/marks");
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let s = seen.clone();
    h.set_stops(Some(Arc::new(move |l: &str| {
        let n = std::fs::read_dir(&marks).unwrap().count();
        s.lock().unwrap().push((l.to_string(), n));
        false
    })));
    assert_eq!(h.finish(job).unwrap().status(), JobStatus::Ok);
    let seen = seen.lock().unwrap().clone();
    let one_step = |labels: &[&str]| {
        seen.windows(labels.len()).position(|w| {
            w.iter().zip(labels).all(|((l, _), want)| l == want) && w.iter().all(|(_, n)| *n == w[0].1)
        })
    };
    let first = one_step(&["records stage_plan", "records grant"]).unwrap_or_else(|| panic!("{seen:?}"));
    let later = one_step(&["records end", "records stage_plan", "records grant"])
        .unwrap_or_else(|| panic!("{seen:?}"));

    for n in [first + 1, later + 1, later + 2] {
        let case = format!("stop before {:?}", seen[n]);
        let (mut h, job) = project(&format!("stop-{n}"));
        let count = std::sync::atomic::AtomicUsize::new(0);
        h.set_stops(Some(Arc::new(move |_: &str| count.fetch_add(1, Ordering::SeqCst) == n)));
        assert!(h.finish(job).is_err(), "{case}: the run stopped");
        let mut h = h.reopen().unwrap();
        let state = h.finish(job).unwrap();
        assert_eq!(state.status(), JobStatus::Ok, "{case}: {:?}", state.pause);
        assert_eq!(state.tasks.len(), 3, "{case}: no round was planned twice");
        for t in state.tasks.values() {
            let ends = state
                .attempts_of(&t.spec.id)
                .filter(|(_, a)| matches!(a.end, Some(AttemptEnd::Committed { .. })));
            assert_eq!(ends.count(), 1, "{case}: {}", t.spec.id);
        }
        assert_eq!(heads_of(&h, &format!("{job}/{}", state.stages[0].spec.id)), 1, "{case}");
    }
}
