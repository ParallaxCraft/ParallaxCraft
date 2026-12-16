//! Clean-up of the project store (plans/fv/jobs.md §4.5 "Lifetime and clean-up"): the local
//! cases of `cleanup_never_removes_reachable_artifacts`, the delete batch at each of its crash
//! points, and the removal cases of `corrupt_artifact_triggers_recompute` (a released layer, an
//! ordinary eviction). Tier 0, on the test stages of `parallaxcraft-pipeline`.

use std::time::Duration;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_coord::CleanupRecord;
use parallaxcraft_coord::cache::Unavailable;
use parallaxcraft_coord::cleanup::GRACE;
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::JobStatus;
use parallaxcraft_project::Stream;
use parallaxcraft_store::{ArtifactStore, Existence};
use parallaxcraft_types::ContentHash;

use super::jobs::stop_once;
use super::reuse::{params, payloads, repairs, result_of, retirements, run, seen, start, step, steps};

fn present(h: &StageHarness, name: &ContentHash) -> bool {
    matches!(h.engine().project().store().check(name), Ok(Existence::Present(_)))
}

/// The records of `cleanup/` other than quarantines, in the project order.
fn records(h: &StageHarness) -> Vec<CleanupRecord> {
    let replay = h.engine().project().replay().unwrap();
    replay
        .entries
        .iter()
        .filter(|e| e.stream == Stream::Cleanup)
        .map(|e| toml::Value::Table(e.item.clone()).try_into::<CleanupRecord>().unwrap())
        .filter(|r| !matches!(r, CleanupRecord::Quarantine(_)))
        .collect()
}

/// The delete batches, and whether each has its end record.
fn batches(h: &StageHarness) -> Vec<(Vec<ContentHash>, bool, bool)> {
    let records = records(h);
    let ended = |id| records.iter().any(|r| matches!(r, CleanupRecord::Deleted(d) if d.batch == id));
    records
        .iter()
        .filter_map(|r| match r {
            CleanupRecord::Delete(d) => Some((d.artifacts.clone(), d.released, ended(d.batch))),
            _ => None,
        })
        .collect()
}

fn clean(h: &mut StageHarness, grace: Duration) -> parallaxcraft_coord::Cleaned {
    h.engine_mut().clean(grace, false).unwrap()
}

/// The reference lists of JSON outputs (plans/fv/platform.md §3.4, pxc-tqf8): the clean-up
/// follows `needs bytes` and nothing else. The state of each chain end stays, reachable only
/// through its segment envelope; a segment before the end, which the next segment's state names
/// for provenance only, goes; the published chain and a reader of it are whole again.
#[test]
fn cleanup_keeps_what_json_needs_and_not_its_provenance() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let a = run(&mut h, "a", steps("3", None));
    let ends = payloads(&h, seen(&a, "chain").published);
    let store = h.engine().project().store();
    let mut states = Vec::new();
    let mut before_end = Vec::new();
    for t in a.tasks.values().filter(|t| t.stage == "chain" && t.status.is_some()) {
        let envelope = t.commit.unwrap().output;
        let state = parallaxcraft_pipeline::stage::read_segment(store, &envelope).unwrap().state;
        if ends.contains(&envelope) {
            states.push(state);
        } else {
            before_end.push(envelope);
        }
    }
    assert!(!states.is_empty() && !before_end.is_empty(), "{states:?} {before_end:?}");

    clean(&mut h, Duration::ZERO);
    assert!(states.iter().all(|s| present(&h, s)), "an end state is needed through its envelope");
    assert!(before_end.iter().all(|e| !present(&h, e)), "a segment named for provenance only goes");
    let again = run(&mut h, "again", steps("3", None));
    for s in ["chain", "read"] {
        assert_eq!(seen(&again, s).published, seen(&a, s).published, "{s}");
    }
}

/// `cleanup_never_removes_reachable_artifacts`, local cases: the products and state values of
/// a retained revision with all they need, a pinned artifact, and the committed outputs of a
/// job that has not published stay; an unreferenced artifact waits for the grace period, then
/// goes, also while that job is open. A reference list that cannot be read removes nothing.
#[test]
fn cleanup_never_removes_reachable_artifacts() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let a = run(&mut h, "a", steps("2", Some(&tmp.path().join("out-a"))));
    let orphan = h.put(b"an orphan", NameRule::Plain).unwrap();
    let pinned = h.put(b"a pinned artifact", NameRule::Plain).unwrap();
    h.engine_mut().pin(pinned, true).unwrap();

    // Job B stops after its tasks committed, before its chain is published: it stays open.
    let b = start(&mut h, "b", vec![step("chain", "t.chain", &[], params(&[("segments", "3")]))]);
    h.set_stops(Some(stop_once("revision")));
    assert!(h.finish(b).is_err());
    let mut h = h.reopen().unwrap();
    let open = h.engine().coordinator().job(b).unwrap().live_artifacts();
    assert!(open.len() >= 4, "the segments and the reduce of B: {open:?}");

    // Within the grace period nothing unmarked goes; the dry run says what waits and its size.
    let scan = h.engine_mut().clean(GRACE, true).unwrap().scan;
    assert!(scan.removable.is_empty() && scan.waiting >= 1 && scan.waiting_bytes >= 9, "{scan:?}");
    assert_eq!(clean(&mut h, GRACE).removed, 0);
    assert!(present(&h, &orphan));

    // Past it the orphan goes, while B is open; what is reachable stays.
    let cleaned = clean(&mut h, Duration::ZERO);
    assert_eq!(cleaned.removed, cleaned.scan.removable.len() as u64);
    assert_eq!(cleaned.freed, cleaned.scan.bytes);
    assert!(!present(&h, &orphan) && present(&h, &pinned));
    assert!(open.iter().all(|o| present(&h, o)), "B's committed outputs stay");
    assert!(batches(&h).iter().all(|(_, released, ended)| !released && *ended));

    // A's products and state values are whole: the same request runs none of their tasks and
    // publishes the same results. The files of an export are no product's: once they are
    // published, a clean-up may remove their artifacts, and the export computes them again.
    let (dest_a, dest_again) = (tmp.path().join("out-a"), tmp.path().join("out-again"));
    let again = run(&mut h, "again", steps("2", Some(&dest_again)));
    let ran: Vec<&str> = again.attempts.values().map(|t| t.task.as_str()).collect();
    assert!(ran.iter().all(|t| t.starts_with("export/")), "{ran:?}");
    for s in ["chain", "read", "heavy"] {
        assert_eq!(seen(&again, s).published, seen(&a, s).published, "{s}");
    }
    assert_eq!(std::fs::read_dir(&dest_again).unwrap().count(), std::fs::read_dir(&dest_a).unwrap().count());
    // B goes on from its committed tasks.
    let b = h.finish(b).unwrap();
    assert_eq!(b.status(), JobStatus::Ok);

    // Without its pin, the artifact goes.
    h.engine_mut().pin(pinned, false).unwrap();
    clean(&mut h, Duration::ZERO);
    assert!(!present(&h, &pinned));

    // A product header whose reference list cannot be read: nothing goes, and the scan says why.
    let late = h.put(b"a later orphan", NameRule::Plain).unwrap();
    let header = seen(&a, "read").published.unwrap();
    let path = h.engine().project().path().join("products/artifacts").join(&header.to_hex()[0..2]);
    let file = path.join(&header.to_hex()[2..4]).join(header.to_hex());
    std::fs::write(&file, b"cut").unwrap();
    let blocked = clean(&mut h, Duration::ZERO);
    assert_eq!(blocked.removed, 0);
    assert!(blocked.scan.blocked.is_some_and(|why| why.contains(&header.to_hex())));
    assert!(present(&h, &late));
}

/// A delete batch at each of its crash points (plans/fv/jobs.md §4.5: the `delete` record is
/// durable before the first removal): a stop before the record leaves nothing pending; a stop
/// after it leaves a pending batch that the next clean-up marks again before it removes, so an
/// artifact pinned in between stays; every batch ends with its `deleted` record, and the
/// products stay whole. A full store frees the reserve for the record and makes it again.
#[test]
fn a_delete_batch_survives_each_crash_point() {
    for label in ["cleanup batch", "cleanup remove", "cleanup done", "cleanup record fails"] {
        let tmp = tempfile::tempdir().unwrap();
        let mut h = StageHarness::new(tmp.path()).unwrap();
        let a = run(&mut h, "a", vec![step("read", "t.chain", &[], params(&[("segments", "1")]))]);
        let product = seen(&a, "read").published.unwrap();
        let orphans: Vec<ContentHash> =
            (0..3u8).map(|n| h.put(&[b'o', n], NameRule::Plain).unwrap()).collect();
        h.set_stops(Some(stop_once(label)));
        let full_store = label == "cleanup record fails";
        assert_eq!(h.engine_mut().clean(Duration::ZERO, false).is_err(), !full_store, "{label}");
        let mut h = h.reopen().unwrap();
        let pending = batches(&h).iter().filter(|(_, _, ended)| !ended).count();
        assert_eq!(pending, usize::from(matches!(label, "cleanup remove" | "cleanup done")), "{label}");
        if present(&h, &orphans[0]) {
            h.engine_mut().pin(orphans[0], true).unwrap();
        }
        clean(&mut h, Duration::ZERO);
        assert!(batches(&h).iter().all(|(_, _, ended)| *ended), "{label}");
        let spared = !matches!(label, "cleanup done" | "cleanup record fails");
        assert_eq!(present(&h, &orphans[0]), spared, "{label}");
        assert!(!present(&h, &orphans[1]) && !present(&h, &orphans[2]), "{label}");
        let payloads = super::reuse::payloads(&h, Some(product));
        assert!(payloads.iter().all(|p| present(&h, p)), "{label}: the product is whole");
        let reserve = std::fs::metadata(h.engine().project().path().join("run/reserve")).unwrap().len();
        assert_eq!(reserve, parallaxcraft_project::RESERVE_BYTES, "{label}: the reserve is made again");
    }
}

/// A layer (keep rule "until its consumers end") goes in a released batch as soon as its
/// readers have ended, with no grace period, while its job still runs; the job publishes. A
/// later job whose readers change looks the layer up: its removal is a miss, never a hit, the
/// binding is retired and the recomputation adds a repair record (`corrupt_artifact_triggers_
/// recompute`: a repair whose input layer was released recomputes that layer).
#[test]
fn a_released_layer_goes_early_and_a_later_job_recomputes_it() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let layer = |note: &str| vec![step("layer", "t.layer", &[], params(&[("note", note)]))];
    let a = run(&mut h, "a", layer("1"));
    let (output, _) = result_of(&a, "layer/layer");
    assert!(!present(&h, &output), "released when its readers ended");
    assert_eq!(batches(&h), [(vec![output], true, true)]);
    assert!(present(&h, &result_of(&a, "layer/use-1").0), "the readers' outputs stay");

    // The same request reuses the stage; no layer is needed.
    let again = run(&mut h, "again", layer("1"));
    assert!(again.attempts.is_empty(), "{:?}", again.attempts);

    // Changed readers: the layer computes again, with the same bytes, as a repair.
    let b = run(&mut h, "b", layer("2"));
    assert_eq!(result_of(&b, "layer/layer"), (output, false));
    let decision = Unavailable::Absent { output };
    assert_eq!(retirements(&h).iter().map(|r| &r.decision).collect::<Vec<_>>(), [&decision]);
    let repair = repairs(&h);
    assert_eq!((repair.len(), &repair[0].decision, repair[0].completion.job), (1, &decision, b.job));
    assert!(!present(&h, &output), "released again");
}

/// A released layer in a later job (plans/fv/jobs.md §4.5, pxc-k5on), as one task and as an item
/// of a batch (the depth stage's pass A maps; the item is a one-item batch in the later jobs).
/// Job B drops a reader: its stage key changes and its reader's key does not. The layer is not
/// made again: its task binds the released name, with no bytes, no attempt and no retirement,
/// and the reader is a hit. In job C the reader's output is damaged with its size kept, so the
/// guess takes the reader for a hit and its lookup misses. The layer is then made again before
/// the reader's first attempt (the same bytes), and the reader computes from it.
#[test]
fn a_released_layer_whose_readers_all_hit_is_not_made_again() {
    use parallaxcraft_coord::cache::CacheRecord;
    for batch in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let mut h = StageHarness::new(tmp.path()).unwrap();
        let layer = |readers: &str, tag: &str| {
            let mut p = params(&[("note", "1"), ("readers", readers), ("tag", tag)]);
            if batch {
                p.insert("batch".into(), "on".into());
            }
            vec![step("layer", "t.layer", &[], p)]
        };
        // The commit of a task, and the output that `use-1` binds of it (of a layer batch, its
        // item `l-1`).
        let result = |s: &parallaxcraft_jobs::JobState, task: &str| {
            let t = s.tasks.values().find(|t| t.spec.id.as_str() == task).unwrap();
            let commit = t.commit.unwrap();
            (commit, t.item_output("l-1").unwrap_or(commit.output))
        };
        let retired = |h: &StageHarness| {
            let records = h.engine().coordinator().cache_records();
            records
                .iter()
                .filter(|r| matches!(r, CacheRecord::Retirement(_) | CacheRecord::ItemRetirement(_)))
                .count()
        };
        let own = if batch { "layer/layer-1" } else { "layer/layer" };
        let a = run(&mut h, "a", layer("2", "a"));
        let (_, output) = result(&a, "layer/layer");
        let (read, _) = result_of(&a, "layer/use-1");
        assert!(!present(&h, &output), "batch {batch}: released when its readers ended");

        let b = run(&mut h, "b", layer("1", "a"));
        assert!(b.attempts.is_empty(), "batch {batch}: nothing runs: {:?}", b.attempts);
        let (named, bound) = result(&b, own);
        assert!(named.released && bound == output && named.attempt.is_none(), "batch {batch}: {named:?}");
        assert_eq!(result_of(&b, "layer/use-1"), (read, true), "batch {batch}");
        assert_eq!(retired(&h), 0, "batch {batch}: the layer's binding stays");
        assert!(!present(&h, &output));

        super::reuse::harm(&h, &read, super::reuse::Harm::Damage);
        let c = run(&mut h, "c", layer("1", "c"));
        assert!(result(&c, own).0.released, "batch {batch}: the guess bound the name");
        let (remade, again) = result(&c, &format!("{own}.r1"));
        assert!(remade.attempt.is_some() && !remade.released && again == output, "batch {batch}: {remade:?}");
        let (reader, _) = result(&c, "layer/use-1");
        assert!(reader.attempt.is_some() && reader.output == read, "batch {batch}: {reader:?}");
        let tries = c.attempts.values().filter(|a| a.task.as_str() == "layer/use-1").count();
        assert_eq!(tries, 1, "batch {batch}: the layer was there before the reader's first attempt");
        let repaired: Vec<ContentHash> = repairs(&h).iter().map(|r| r.completion.outputs[0]).collect();
        assert!(repaired.contains(&read) && present(&h, &read), "batch {batch}: {repaired:?}");
    }
}

/// `corrupt_artifact_triggers_recompute`, an ordinary eviction: a clean-up removes the first
/// segment of A's chain (no product needs it). A later job whose stage reuse misses looks that
/// segment up: the removal is a miss, the binding is retired, and the recomputation (the same
/// bytes) adds a repair record; the end of the chain, which A's product holds, is a hit.
#[test]
fn an_evicted_output_is_a_miss_and_its_recomputation_a_repair() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let chain = || vec![step("chain", "t.chain", &[], params(&[("segments", "2")]))];
    let a = run(&mut h, "a", chain());
    let (first, _) = result_of(&a, "chain/chain-1");
    let (reduce, _) = result_of(&a, "chain/reduce");
    clean(&mut h, Duration::ZERO);
    assert!(!present(&h, &first), "the first segment is no product's");
    assert!(present(&h, &result_of(&a, "chain/chain-1/2").0) && present(&h, &reduce));

    // Another program deletes the reduce output, a payload of A's product: B's stage reuse
    // misses, and its tasks go through the lookup.
    std::fs::remove_file({
        let hex = reduce.to_hex();
        h.engine().project().path().join("products/artifacts").join(&hex[0..2]).join(&hex[2..4]).join(&hex)
    })
    .unwrap();
    let b = run(&mut h, "b", chain());
    assert_eq!(result_of(&b, "chain/chain-1"), (first, false), "computed again, the same bytes");
    assert!(result_of(&b, "chain/chain-1/2").1, "the end of the chain is a hit");
    let repaired: Vec<Unavailable> = repairs(&h).iter().map(|r| r.decision.clone()).collect();
    assert!(repaired.contains(&Unavailable::Absent { output: first }), "{repaired:?}");
    assert!(present(&h, &first));
}

/// The grace clock is the host's (plans/fv/jobs.md §4.5): an artifact listed by one command's
/// scan keeps its first sighting when the next command opens the project again, so a grace
/// period passes across commands of one process, never by a file time.
#[test]
fn the_grace_period_runs_across_commands_of_one_process() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let orphan = h.put(b"an orphan", NameRule::Plain).unwrap();
    let grace = Duration::from_millis(300);
    let first = h.engine_mut().clean(grace, true).unwrap().scan;
    assert!(first.waiting >= 1 && first.removable.is_empty(), "{first:?}");
    let mut h = h.reopen().unwrap();
    std::thread::sleep(grace);
    clean(&mut h, grace);
    assert!(!present(&h, &orphan));
}
