//! The GPU variant of a task on the real job system (plans/speed.md §S3), on the test stage
//! `t.gpu` of `parallaxcraft-pipeline` (feature `test-stages`): a task kind whose GPU kernel is
//! `image.reduce2`. Tier 0 runs with the GPU off (tasks in threads never open a device); tier 1
//! (`#[ignore]`, `Swarm/jobs.py run --gpu`) runs on the GPU of the node.

use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::{JobId, JobStatus};

/// The output of the `t.reduce2` task: profile, value bits, validity, width, height.
type Reduced = (String, Vec<u32>, Vec<bool>, usize, usize);

fn run(h: &mut StageHarness, case: &str) -> (Reduced, Option<String>, JobId) {
    let job = h.start_with_params("t.gpu", &[], None, &[("w", "1031"), ("h", "67"), ("case", case)]).unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    let output = state.tasks.values().find_map(|t| t.commit.map(|c| c.output)).unwrap();
    let reduced =
        parallaxcraft_pipeline::stage::get_json(h.engine().project().store(), &output, "t.reduce2").unwrap();
    let ran_on = h.engine().report(job).stages.first().and_then(|s| s.ran_on.clone());
    (reduced, ran_on, job)
}

/// With the GPU off a stage with a GPU kernel runs its CPU variant, plans no GPU variant (its
/// keys stay those of a build without GPU variants), and its report says why (plans/speed.md
/// §S2 rule 3: no silent CPU path). The task's statistics reach the report beside its result,
/// with the share of queries the CPU decided (§S4).
#[test]
fn with_the_gpu_off_a_gpu_stage_runs_on_the_cpu_and_says_why() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let ((profile, ..), ran_on, job) = run(&mut h, "off");
    assert_eq!(profile, "cpu");
    let state = h.engine().coordinator().job(job).unwrap();
    assert!(state.tasks.values().all(|t| t.spec.profiles.is_empty() && t.spec.variants == 1));
    let ran_on = ran_on.unwrap_or_default();
    assert!(ran_on.starts_with("cpu: no GPU variant in this run"), "{ran_on}");
    // 1031 × 67 reduces to 515 × 33.
    assert!(ran_on.ends_with("; ray queries decided on the CPU: 100.00 % of 16995"), "{ran_on}");
    let stats = h.engine().report(job).stages.remove(0).stats;
    let want =
        [("visibility.rays.cpu_decided".to_string(), 16995), ("visibility.rays.queries".to_string(), 16995)];
    assert_eq!(stats, want.into_iter().collect());
}
