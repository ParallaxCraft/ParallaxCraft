//! Runners across jobs (plans/fv/platform.md §3.6 "Warm runners"; plans/fv/jobs.md row M1-07):
//! the app opens an engine for each command, and the runner processes of its execution live
//! across those jobs.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use parallaxcraft_engine::{Engine, Execution, RunnerPool};
use parallaxcraft_gpu::GpuSetting;
use parallaxcraft_jobs::JobId;
use parallaxcraft_worker::{Admission, RunnerCommand};

/// Runs the ingest of the photos in `photos` on a new project `name` in `base`, in an engine of
/// its own on `execution`; gives the job's runner start-up per stage (`None`: none paid) with its
/// attempts.
fn ingest(
    base: &Path,
    name: &str,
    photos: &Path,
    execution: &Execution,
    record: &Path,
) -> Vec<(u64, Option<u64>)> {
    let text = format!(
        "version = 1\n[project]\npath = \"{name}.pxc\"\nmode = \"create\"\n\n[[step]]\nid = \"photos\"\nkind = \
         \"add_images\"\nfolder = '{}'\n\n[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
        photos.display()
    );
    let workflow = parallaxcraft_pipeline::workflow::parse_toml(&text, base).unwrap();
    let mut request = toml::Table::new();
    request.insert("request_id".into(), name.into());
    let (mut engine, _) =
        Engine::create(&base.join(format!("{name}.pxc")), &request, "test", execution.clone()).unwrap();
    // A workstation record of its own (no other test's reservations) and no scratch cache.
    engine.set_admission(Admission { record: Some(record.to_path_buf()), ..Admission::defaults(1) });
    engine.set_scratch(None);
    let run = engine.run_workflow(&workflow, &format!("{name}-run"), name, &AtomicBool::new(false)).unwrap();
    let state = engine.coordinator().job(run.job).unwrap();
    assert!(state.ended && !state.cancelled, "{name}: the job did not end");
    let timings = engine.coordinator().timings(JobId(run.job.0));
    timings.values().map(|t| (t.attempts, t.startup_ms)).collect()
}

/// Two jobs, each on a project of its own in an engine of its own, through one execution of
/// runner processes: the second job runs its attempts in the runners of the first (the same
/// processes, no process start in its record), and the runners are kept after it.
#[test]
fn runners_live_across_jobs() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    std::fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 3).unwrap();
    let record = tmp.path().join("data/workstation/reservations.toml");
    let pool = RunnerPool::default();
    let execution = Execution::Processes {
        command: RunnerCommand {
            program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
            args: vec!["runner".into()],
        },
        // One slot: one runner, which both jobs use.
        slots: 1,
        // The gate's tests never use the GPU (tier 1 does).
        gpu: Some(GpuSetting::Off),
        runners: pool.clone(),
    };
    let first = ingest(tmp.path(), "first", &photos, &execution, &record);
    assert!(first.iter().any(|(_, s)| s.is_some()), "the first job starts its runners: {first:?}");
    let kept = pool.runner_ids();
    assert!(!kept.is_empty(), "the runners are kept after the first job");
    let second = ingest(tmp.path(), "second", &photos, &execution, &record);
    assert!(second.iter().any(|(a, _)| *a > 0), "the second job runs attempts: {second:?}");
    assert!(second.iter().all(|(_, s)| s.is_none()), "the second job paid a runner start: {second:?}");
    assert_eq!(pool.runner_ids(), kept, "the same runner process");
    pool.clear();
    assert!(pool.runner_ids().is_empty());
}

/// Tier 1 (plans/fv/jobs.md row M1-07; `jobs.py run --gpu`, a debug build is enough): on
/// `phone-28` with the GPU, a C1 + C2 job, then the estimate of a second C2 job with another
/// feature limit and that job, through one execution as the app runs them. The second job opens
/// no device and compiles no pipeline: the runner that holds the device is the first job's, and
/// its start-up is only of new CPU runners (one that kept memory is replaced, pxc-rrh5: a few ms
/// each, against the seconds of a device and its pipelines); its tasks equal the estimate's, and
/// the estimated time and disk are printed beside the measured. Run with
/// `PARALLAXCRAFT_DATA_DIR` set to an empty folder (the speed history of the first job prices
/// the second).
#[test]
#[ignore = "tier 1: phone-28 on the GPU"]
fn gpu_runners_live_across_jobs_on_phone28() {
    use parallaxcraft_client::{Command, EngineClient, Query, WorkflowSource};
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let write = |name: &str, mode: &str, limit: &str| {
        let add = if mode == "create" {
            format!("[[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = '{}'\n\n", photos.display())
        } else {
            String::new()
        };
        let text = format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"{mode}\"\n\n{add}[[step]]\nid = \"ingest\"\nkind = \
             \"ingest\"\n\n[[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\nparams = {{ size = \
             \"1/2\", feature_limit = \"{limit}\", tie_point_limit = 4000 }}\n"
        );
        let path = tmp.path().join(name);
        std::fs::write(&path, text).unwrap();
        path
    };
    let first = write("first.toml", "create", "auto");
    let second = write("second.toml", "open", "3000");
    let pool = RunnerPool::default();
    let execution = Execution::Processes {
        command: RunnerCommand {
            program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
            args: vec!["runner".into()],
        },
        slots: parallaxcraft_worker::default_slots(),
        gpu: Some(GpuSetting::Auto),
        runners: pool.clone(),
    };
    let mut client = parallaxcraft_engine::InProcessClient { node: "local".into(), execution };
    let run = |client: &mut parallaxcraft_engine::InProcessClient, path: &Path, id: &str| {
        let start = std::time::Instant::now();
        let workflow = WorkflowSource::File { path: path.to_path_buf() };
        let r = client.execute(Command::PipelineRun { workflow, request_id: id.into() });
        assert_eq!(r.status, parallaxcraft_client::Status::Ok, "{r:#?}");
        (r, start.elapsed())
    };
    let match_of = |r: &parallaxcraft_client::CommandResult| {
        r.stages.iter().find(|s| s.step == "match").cloned().unwrap()
    };
    let (r1, wall1) = run(&mut client, &first, "first");
    let c2 = match_of(&r1);
    let first_startup = c2.speed.as_ref().and_then(|s| s.startup_ms).unwrap_or(0);
    eprintln!("first job: {wall1:?}; match ran on {:?}, start-up {first_startup} ms", c2.ran_on);
    assert!(c2.ran_on.as_deref().is_some_and(|d| d.starts_with("gpu")), "{c2:#?}");
    let devices = pool.device_runner_ids();
    assert!(!devices.is_empty(), "the runner that holds the device is kept after the first job");

    let workflow = WorkflowSource::File { path: second.clone() };
    let e = client.query(Query::Estimate {
        command: Box::new(Command::PipelineRun { workflow, request_id: "second".into() }),
    });
    let e = e.estimate.expect("an estimate");
    let (r2, wall2) = run(&mut client, &second, "second");
    let c2 = match_of(&r2);
    let speed = c2.speed.clone().unwrap();
    let step = e.steps.iter().find(|s| s.step == "match").unwrap();
    eprintln!(
        "second job: {wall2:?}; match: {} tasks, {} attempts, ran on {:?}, start-up {:?} ms, wall {} ms, written {} B",
        c2.tasks, speed.attempts, c2.ran_on, speed.startup_ms, speed.wall_ms, speed.written_bytes
    );
    eprintln!(
        "estimate of match: tasks {:?}, runs {:?}, hits {}, time {:?} ms, disk {:?} B; line: {}",
        step.tasks,
        step.runs,
        step.hits,
        step.time_ms,
        step.written_bytes,
        e.line()
    );
    assert!(c2.ran_on.as_deref().is_some_and(|d| d.starts_with("gpu")), "{c2:#?}");
    assert!(
        speed.startup_ms.unwrap_or(0) * 10 < first_startup,
        "the second job opened a device or compiled a pipeline ({first_startup} ms in the first): {c2:#?}"
    );
    assert_eq!(pool.device_runner_ids(), devices, "the same runner holds the device");
    pool.clear();
}

/// A runner whose task holds far more memory than it declared, at a node budget that cannot hold
/// it (pxc-76jb; plans/fv/jobs.md §4.6 "Runner stops"): the worker ends the runner, and the
/// attempt ends task-sized with the memory it held, never node-side (3 runs at the same size).
/// Each variant runs once more with a larger reservation, then the job pauses with the
/// shortfall and the amount.
#[test]
fn a_runner_over_its_reservation_ends_for_memory_then_the_job_pauses() {
    use parallaxcraft_jobs::{AttemptEnd, PauseReason, ResourceClass};
    use parallaxcraft_types::Resources;
    let tmp = tempfile::tempdir().unwrap();
    let execution = Execution::Processes {
        command: RunnerCommand {
            program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
            args: vec!["runner".into()],
        },
        slots: 1,
        gpu: Some(GpuSetting::Off),
        runners: RunnerPool::default(),
    };
    let mut h = parallaxcraft_engine::harness::StageHarness::with_execution(tmp.path(), execution).unwrap();
    h.engine_mut().set_scratch(None);
    let record = tmp.path().join("data/workstation/reservations.toml");
    h.set_admission(Admission {
        budget: Resources::cpu(1, 128 << 20, 1 << 30),
        record: Some(record),
        gpus: Vec::new(),
    });
    let (declared, held) = (16u64 << 20, 192u64 << 20);
    let params = [("memory", declared.to_string()), ("alloc", held.to_string()), ("millis", "30000".into())];
    let params: Vec<(&str, &str)> = params.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let job = h.start_with_params("t.heavy", &[], None, &params).unwrap();
    let state = h.finish(job).unwrap();
    let pause = state.pause.as_ref().expect("the job pauses");
    assert_eq!(pause.reason, PauseReason::ResourceShortfall, "{}", pause.detail);
    let ends: Vec<(u32, Option<u64>)> = state
        .attempts
        .values()
        .map(|a| match &a.end {
            Some(AttemptEnd::Resource { class: ResourceClass::TaskSized, used, .. }) => (a.variant, *used),
            other => panic!("not a memory end: {other:?}"),
        })
        .collect();
    assert_eq!(ends.iter().map(|e| e.0).collect::<Vec<_>>(), [0, 0, 1, 1], "two runs of each variant");
    assert!(ends.iter().all(|(_, used)| used.is_some_and(|u| u > declared)), "{ends:?}");
    // The memory ends reach the speed history of the class, though no attempt committed: the
    // next run reserves past them from its first attempt (pxc-82zw; lost before at the job's end).
    let speeds = std::fs::read_to_string(tmp.path().join("data/workstation/speeds.toml")).unwrap();
    let history: toml::Table = toml::from_str(&speeds).unwrap();
    let most = history["classes"]
        .as_table()
        .unwrap()
        .iter()
        .filter(|(class, _)| class.starts_with("t.work|"))
        .flat_map(|(_, runs)| runs.as_array().unwrap())
        .filter_map(|r| r["used"].get("ended_per_reserved_milli")?.as_integer())
        .max();
    assert!(most.is_some_and(|m| m > 1000), "{speeds}");
}

/// A runner keeps memory after its task (pxc-rrh5; plans/fv/platform.md §3.6: kept memory counts
/// against the budget, an idle runner stops when a task needs it): the next attempt runs in a
/// fresh runner, the runner that keeps the memory is retired, and the attempt's measured peak is
/// its own, not the kept memory (catches a small task started in the GiB an earlier task left:
/// its peak overstated, the node's budget overrun).
#[test]
fn a_runner_that_keeps_memory_does_not_run_the_next_attempt() {
    use parallaxcraft_types::Resources;
    let tmp = tempfile::tempdir().unwrap();
    let pool = RunnerPool::default();
    let execution = Execution::Processes {
        command: RunnerCommand {
            program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
            args: vec!["runner".into()],
        },
        slots: 1,
        gpu: Some(GpuSetting::Off),
        runners: pool.clone(),
    };
    let mut h = parallaxcraft_engine::harness::StageHarness::with_execution(tmp.path(), execution).unwrap();
    h.engine_mut().set_scratch(None);
    let record = tmp.path().join("data/workstation/reservations.toml");
    h.set_admission(Admission {
        budget: Resources::cpu(1, 1 << 30, 1 << 30),
        record: Some(record),
        gpus: Vec::new(),
    });
    let keep = 256u64 << 20;
    let mut run = |params: &[(&str, String)]| {
        let params: Vec<(&str, &str)> = params.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let job = h.start_with_params("t.heavy", &[], None, &params).unwrap();
        let state = h.finish(job).unwrap();
        assert!(state.ended && state.pause.is_none(), "{state:#?}");
    };
    run(&[("memory", (512u64 << 20).to_string()), ("keep", keep.to_string())]);
    let keeping = pool.runner_ids();
    assert_eq!(keeping.len(), 1, "one runner after the first job");
    run(&[("memory", (16u64 << 20).to_string())]);
    let now = pool.runner_ids();
    assert!(!now.contains(&keeping[0]), "the runner that keeps {keep} B ran an attempt of 16 MiB: {now:?}");
    // The peaks of the two runs of `t.work`: the first holds what it keeps, the second only its own.
    let speeds = std::fs::read_to_string(tmp.path().join("data/workstation/speeds.toml")).unwrap();
    let history: toml::Table = toml::from_str(&speeds).unwrap();
    let peaks: Vec<i64> = history["classes"]
        .as_table()
        .unwrap()
        .iter()
        .filter(|(class, _)| class.starts_with("t.work|"))
        .flat_map(|(_, runs)| runs.as_array().unwrap())
        .filter_map(|r| r["used"].get("peak_memory_bytes")?.as_integer())
        .collect();
    if cfg!(target_os = "linux") {
        let keep = i64::try_from(keep).unwrap();
        assert!(peaks.iter().any(|&p| p >= keep) && peaks.iter().any(|&p| p < keep), "{peaks:?}");
    }
}

/// A runner that cannot open the run's GPU is retired (pxc-i42u: on the Windows station one
/// runner's DirectX 12 listing lost the GPU that the run had opened, and that runner, kept warm,
/// failed every GPU attempt it got for the rest of the run): each GPU attempt after such an end
/// runs in a new runner process, its end says the GPU could not be opened (not that it was lost),
/// and the task commits on the CPU when every try fails. The run's GPU slot names a device no
/// runner can open; nothing opens a device.
#[test]
fn a_runner_that_cannot_open_the_gpu_is_retired() {
    use parallaxcraft_engine::gpu::{GpuOffer, GpuSlotOffer};
    use parallaxcraft_gpu::budget::{Budget, Source};
    use parallaxcraft_gpu::device::AdapterInfo;
    use parallaxcraft_jobs::{AttemptEnd, CPU_PROFILE, JobStatus, ResourceClass};
    use parallaxcraft_types::Resources;
    let tmp = tempfile::tempdir().unwrap();
    let execution = Execution::Processes {
        command: RunnerCommand {
            program: env!("CARGO_BIN_EXE_parallaxcraft-cli").into(),
            args: vec!["runner".into()],
        },
        slots: 1,
        gpu: Some(GpuSetting::Auto),
        runners: RunnerPool::default(),
    };
    let mut h = parallaxcraft_engine::harness::StageHarness::with_execution(tmp.path(), execution).unwrap();
    h.engine_mut().set_scratch(None);
    h.set_admission(Admission {
        budget: Resources::cpu(1, 1 << 30, 1 << 30),
        record: Some(tmp.path().join("data/workstation/reservations.toml")),
        gpus: Vec::new(),
    });
    let device = AdapterInfo {
        id: "pci:ffff:ff:1f.7".into(),
        name: "Absent GPU".into(),
        backend: "dx12".into(),
        kind: "discrete".into(),
        vendor: 0x10de,
        device: 0x2c05,
        driver: String::new(),
    };
    let budget = Budget { bytes: 1 << 30, source: Source::Setting, probed: None };
    h.engine_mut().set_gpu_offer(Some(GpuOffer {
        setting: GpuSetting::Auto,
        device: Some(device.clone()),
        memory: budget.bytes,
        slots: vec![GpuSlotOffer { device, memory: budget.bytes, budget }],
        budget: Some(budget),
        kernels: [format!("{}/gpu", parallaxcraft_gpu::reduce::KERNEL_ID)].into(),
        self_test: None,
        notices: Vec::new(),
    }));
    let job = h.start_with_params("t.gpu", &[], None, &[("w", "64"), ("h", "48")]).unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(state.status(), JobStatus::Ok, "{:?}", state.pause);
    let task = state.tasks.values().next().unwrap();
    let commit = task.commit.as_ref().unwrap();
    assert_eq!(task.spec.profile_of(commit.variant), CPU_PROFILE);
    // The runner process of each GPU attempt, from its end.
    let pids: Vec<&str> = state
        .attempts
        .values()
        .filter(|a| task.spec.profile_of(a.variant) != CPU_PROFILE)
        .map(|a| match &a.end {
            Some(AttemptEnd::Resource { class: ResourceClass::NodeSide, detail, .. })
                if detail.starts_with("the GPU could not be opened") =>
            {
                let (_, rest) = detail.split_once("in runner process ").unwrap_or_default();
                rest.split(';').next().unwrap_or_default()
            }
            other => panic!("not a failed open: {other:?}"),
        })
        .collect();
    let mut distinct = pids.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(pids.len() >= 2 && distinct.len() == pids.len(), "one runner process for each try: {pids:?}");
    let ran_on = h.engine().report(job).stages.first().and_then(|s| s.ran_on.clone()).unwrap_or_default();
    assert!(ran_on.starts_with("cpu: the GPU could not be opened"), "{ran_on}");
}
