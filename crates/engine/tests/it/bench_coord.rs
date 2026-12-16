//! The coordinator's pass cost on a job of thousands of short tasks (pxc-poc5): a release
//! bench, not a gate test. Each task of `t.heavy` ends at once, so the wall time is the
//! coordinator's: about one pass for every two ends, each with its lookups, grants and durable
//! record writes. `PXC_BENCH_TASKS` sets the number of tasks (4451: C8 on `phone-28` at 1/2).

use super::*;

#[test]
#[ignore = "release bench of the coordinator's pass cost (pxc-poc5)"]
fn coordinator_pass_cost_bench() {
    let n: usize = std::env::var("PXC_BENCH_TASKS").ok().and_then(|v| v.parse().ok()).unwrap_or(4451);
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let tasks = n.to_string();
    let job = h.start_with_params("t.heavy", &[], None, &[("tasks", &tasks)]).unwrap();
    let t0 = std::time::Instant::now();
    let state = h.finish(job).unwrap();
    let wall = t0.elapsed();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    assert_eq!(state.attempts.len(), n, "one attempt for each task");
    eprintln!(
        "BENCH tasks={n} wall={:.3}s ({:.1} ms per end)",
        wall.as_secs_f64(),
        wall.as_secs_f64() * 1e3 / n as f64
    );
}

/// A resumed stage of `n` one-item batches whose items are all in the item cache (pxc-y4hr):
/// a first job computes them, a second with another step parameter (so no task key, no stage
/// key matches) takes each item by its item key. Gives the second job's state after a reopen of
/// the project (what is durable) and the second job's wall time.
pub(super) fn item_hit_replay(n: usize) -> (JobState, std::time::Duration) {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let tasks = n.to_string();
    let first = h.start_with_params("t.heavy", &[], None, &[("tasks", &tasks), ("one_item", "1")]).unwrap();
    assert_eq!(h.finish(first).unwrap().status(), JobStatus::Ok);
    let job = h
        .start_with_params("t.heavy", &[], None, &[("tasks", &tasks), ("one_item", "1"), ("salt", "1")])
        .unwrap();
    let t0 = std::time::Instant::now();
    let state = h.finish(job).unwrap();
    let wall = t0.elapsed();
    let h = h.reopen().unwrap();
    let durable = h.engine().coordinator().job(job).cloned().unwrap();
    assert_eq!(durable, state, "every hit is durable");
    (durable, wall)
}

#[test]
#[ignore = "release bench of a resumed stage that replays its item cache (pxc-y4hr)"]
fn item_hit_replay_bench() {
    let n: usize = std::env::var("PXC_BENCH_TASKS").ok().and_then(|v| v.parse().ok()).unwrap_or(4451);
    let (state, wall) = item_hit_replay(n);
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    assert!(state.attempts.is_empty(), "every item is a hit");
    eprintln!(
        "BENCH item hits={n} wall={:.3}s ({:.2} ms per hit)",
        wall.as_secs_f64(),
        wall.as_secs_f64() * 1e3 / n as f64
    );
}
