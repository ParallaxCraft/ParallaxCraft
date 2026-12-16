//! The job control of a front end (app subplan §3.5 "Job control in the first version"): a pause
//! asked through the control of the command that runs the job is durable when the command
//! answers; the paused job publishes nothing and runs nowhere; `job resume` runs it to its end.
//! The list queries show only durable records, and an unknown count is not 0. A pause and a
//! cancel are durable while a task of the job runs. A job keeps the rights of the client that
//! made it (`mcp_roots_are_enforced`, the cases of kept rights).

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parallaxcraft_client::{Command, EngineClient, JobControl, Query, Status, WorkflowSource};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_engine::rights::{ConfinedClient, JobRights, Rights};
use parallaxcraft_engine::{Engine, Execution, InProcessClient, open_write};
use parallaxcraft_jobs::{JobId, JobState, JobStatus};
use parallaxcraft_project::OpenMode;

/// Waits until `done` holds, at most 30 s.
fn wait_until(what: &str, done: impl Fn() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < Duration::from_secs(30), "{what}: not within 30 s");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The durable state of a job, as another reader of the project sees it.
fn durable_state(project: &Path, job: JobId) -> JobState {
    let engine =
        Engine::open(project, OpenMode::ReadOnly, "reader", Execution::Threads { slots: 1 }).unwrap();
    engine.coordinator().job(job).cloned().unwrap()
}

/// A pause and a cancel of a running job are durable while its task runs, not only when the
/// task ends (app subplan §2.8 W8: control commands do not wait for a task of the job to end).
/// The task of the job runs 60 s unless it is stopped.
#[test]
fn control_is_durable_while_a_task_runs() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let job = h.start_with_params("t.heavy", &[], None, &[("millis", "60000")]).unwrap();
    let project = h.engine().project().path().to_path_buf();
    drop(h);
    let control = JobControl::new();
    let mut engine = open_write(&project, "test", &Execution::Threads { slots: 2 }, &control).unwrap();
    let run_control = Arc::clone(&control);
    let started = Instant::now();
    let run = std::thread::spawn(move || engine.run_job(job, &run_control.cancel));
    wait_until("the task starts", || !durable_state(&project, job).attempts.is_empty());

    control.request_pause();
    wait_until("the pause is durable", || durable_state(&project, job).pause.is_some());
    control.request_cancel();
    wait_until("the cancel is durable", || durable_state(&project, job).cancelled);
    run.join().unwrap().unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(30),
        "the run waited for its task: {:?}",
        started.elapsed()
    );
    assert_eq!(durable_state(&project, job).status(), JobStatus::Cancelled);
}

/// The cases of `mcp_roots_are_enforced` on the rights that a job keeps (app subplan §3.5 "The
/// engine checks access too"; `plans/plan.md` §3.5 "Client rights and job control"): a client
/// with narrower rights than the job's paths gets no state, no control, and no resume of it; a
/// root that is another directory now gives no rights back, also to a resume by the user; a
/// source folder that a link out of the root replaced after the plan is refused when the task
/// reads it, also in a resume by the user (the job runs with its own rights, not the user's).
#[cfg(unix)]
#[test]
fn mcp_roots_are_enforced_on_kept_job_rights() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().canonicalize().unwrap();
    let (src, work, outside) = (base.join("src"), base.join("work"), base.join("outside"));
    fs::create_dir(&src).unwrap();
    fs::create_dir(&work).unwrap();
    let photos = super::two_photos(&src);
    super::two_photos(&outside);
    let rights = |read: &[&Path], write: &[&Path]| -> Arc<dyn Rights> {
        let paths = |list: &[&Path]| list.iter().map(|p| p.to_path_buf()).collect::<Vec<_>>();
        Arc::new(JobRights::of(&paths(read), &paths(write)).unwrap())
    };
    let execution = Execution::Threads { slots: 2 };
    let client = |rights| ConfinedClient {
        inner: InProcessClient { node: "test".into(), execution: execution.clone() },
        rights,
    };
    let project = work.join("p.pxc");
    let file = format!(
        "version = 1\n[project]\npath = {:?}\nmode = \"create\"\n[[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n[[step]]\nid = \"ingest\"\nkind = \"ingest\"\n",
        project.display().to_string(),
        photos.display().to_string()
    );

    // The job of a session keeps the session's rights; a pause asked at its start leaves it
    // paused before its first task.
    let mut session = client(rights(&[&src, &work], &[&work]));
    let mut run = Command::PipelineRun {
        workflow: WorkflowSource::Toml { text: file, base: base.clone() },
        request_id: "r1".into(),
    };
    session.admit(&mut run).unwrap();
    let control = JobControl::new();
    control.request_pause();
    let paused = session.execute_admitted(run, &control);
    assert_eq!(paused.status, Status::Paused, "{paused:?}");
    let job = paused.job.clone().unwrap();
    let mut host = InProcessClient { node: "test".into(), execution: execution.clone() };
    let resume = || Command::JobResume { project: project.clone(), job: job.clone() };

    // No right to the source folder of the job: no state, no control, no resume.
    let mut narrow = client(rights(&[&work], &[&work]));
    for command in [
        Command::JobStatus { project: project.clone(), job: job.clone() },
        Command::JobPause { project: project.clone(), job: job.clone() },
        Command::JobCancel { project: project.clone(), job: job.clone() },
        resume(),
    ] {
        let r = narrow.execute(command);
        assert_eq!(r.status, Status::Refused, "{r:?}");
        assert!(r.reasons[0].contains("no read access"), "{r:?}");
    }

    // The read root is another directory at the same path now: no rights come back.
    let moved = base.join("src-moved");
    fs::rename(&src, &moved).unwrap();
    fs::create_dir(&src).unwrap();
    let r = host.execute(resume());
    assert_eq!(r.status, Status::Paused, "{r:?}");
    assert!(r.reasons.iter().any(|x| x.contains("not the folder that the job was given")), "{r:?}");
    fs::remove_dir(&src).unwrap();
    fs::rename(&moved, &src).unwrap();

    // The source folder is a link out of the root now: the root probe finds another directory
    // than the one the project recorded, and nothing of the outside folder is read.
    fs::rename(&photos, src.join("photos-real")).unwrap();
    std::os::unix::fs::symlink(outside.join("photos"), &photos).unwrap();
    let r = host.execute(resume());
    assert_eq!(r.status, Status::Paused, "{r:?}");
    assert!(r.reasons.iter().any(|x| x.contains("not the folder that the project recorded")), "{r:?}");
    let images = host.query(Query::ImagesList {
        project: project.clone(),
        from: None,
        limit: 10,
        sort: Default::default(),
    });
    assert_eq!(images.image_total, None, "no inventory of the outside folder: {images:?}");

    // The folder back: the session resumes its job, which reads it through the root.
    fs::remove_file(&photos).unwrap();
    fs::rename(src.join("photos-real"), &photos).unwrap();
    let r = session.execute(resume());
    assert_eq!(r.status, Status::Ok, "{r:?}");
    let images = host.query(Query::ImagesList { project, from: None, limit: 10, sort: Default::default() });
    assert_eq!(images.image_total, Some(2), "{images:?}");
}

/// The cases of the GUI shell (`pxc-oo1`): progress is never a product (a job paused with its
/// progress given publishes nothing), and a window that opens a project another process has
/// for writing is read-only, says why, and lists the committed products.
#[test]
fn product_is_shown_only_after_checked_commit_job_control() {
    let tmp = tempfile::tempdir().unwrap();
    fs::create_dir(tmp.path().join("empty")).unwrap();
    let file = r#"
        version = 1
        [project]
        path = "p.pxc"
        mode = "create"
        [[step]]
        id = "photos"
        kind = "add_images"
        folder = "empty"
        [[step]]
        id = "ingest"
        kind = "ingest"
    "#;
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 2 } };
    let project = tmp.path().join("p.pxc");
    let control = JobControl::new();
    control.request_pause();
    let workflow = WorkflowSource::Toml { text: file.into(), base: tmp.path().to_path_buf() };
    let run = Command::PipelineRun { workflow, request_id: "r1".into() };
    let paused = client.execute_with(run, &control);
    assert_eq!(paused.status, Status::Paused, "{paused:?}");
    assert!(paused.reasons.iter().any(|r| r.contains("User")), "{:?}", paused.reasons);
    assert!(control.latest().is_some(), "the run gave its progress to the control");

    let list = client.query(Query::ProductsList { project: project.clone() });
    assert_eq!(list.status, Status::Ok, "{list:?}");
    assert!(list.products.is_empty(), "a paused job published nothing");
    assert_eq!(list.jobs.iter().map(|j| j.status).collect::<Vec<_>>(), [Status::Paused]);
    assert_eq!(list.read_only, None, "no other process has the project");
    let images = client.query(Query::ImagesList {
        project: project.clone(),
        from: None,
        limit: 10,
        sort: Default::default(),
    });
    assert_eq!(images.image_total, None, "no inventory yet: not known, not 0");

    let job = paused.job.clone().unwrap();
    let ended = client.execute(Command::JobResume { project: project.clone(), job: job.clone() });
    assert_eq!(ended.status, Status::Ok, "{ended:?}");
    let list = client.query(Query::ProductsList { project: project.clone() });
    assert_eq!(list.products.iter().map(|p| p.kind.as_str()).collect::<Vec<_>>(), ["image_list"]);
    // A row carries the usable counts of its header (the C2 dialog's preflight reads them).
    assert_eq!(list.products[0].counts.get("eligible_images"), Some(&0), "{:?}", list.products[0]);
    let images = client.query(Query::ImagesList {
        project: project.clone(),
        from: None,
        limit: 10,
        sort: Default::default(),
    });
    assert_eq!(images.image_total, Some(0), "an empty inventory: known to be 0");

    let again = client.execute(Command::JobResume { project: project.clone(), job });
    assert_eq!(again.status, Status::Refused, "an ended job is not resumed: {again:?}");

    let writer = Engine::open(&project, OpenMode::Write, "other", Execution::Threads { slots: 1 }).unwrap();
    let list = client.query(Query::ProductsList { project });
    assert!(list.read_only.is_some(), "another process has the project: {list:?}");
    assert_eq!(list.products.iter().map(|p| p.kind.as_str()).collect::<Vec<_>>(), ["image_list"]);
    drop(writer);
}

/// The inventory queries of the C1 view (pxc-2tl) read the current `image_list` product: each
/// image with its sensor and thumbnail, each sensor, every file of the report once
/// in pages, and a thumbnail by image id; an id that is not in the inventory is refused.
#[test]
fn inventory_queries_give_images_sensors_files_and_thumbnails() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = super::two_photos(tmp.path());
    fs::write(photos.join("copy.jpg"), super::jpeg(1, &super::BODY)).unwrap();
    let file = r#"
        version = 1
        [project]
        path = "p.pxc"
        mode = "create"
        [[step]]
        id = "photos"
        kind = "add_images"
        folder = "photos"
        [[step]]
        id = "ingest"
        kind = "ingest"
    "#;
    let mut client = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 2 } };
    let project = tmp.path().join("p.pxc");
    let workflow = WorkflowSource::Toml { text: file.into(), base: tmp.path().to_path_buf() };
    let run = client.execute(Command::PipelineRun { workflow, request_id: "r1".into() });
    assert_eq!(run.status, Status::Ok, "{run:?}");

    let images = client.query(Query::ImagesList {
        project: project.clone(),
        from: None,
        limit: 10,
        sort: Default::default(),
    });
    assert_eq!(images.image_total, Some(2), "{images:?}");
    let sensors = client.query(Query::ImagesSensors { project: project.clone() });
    assert_eq!(sensors.status, Status::Ok, "{sensors:?}");
    assert_eq!(sensors.sensors.len(), 1, "{sensors:?}");
    let sensor = &sensors.sensors[0];
    assert_eq!(sensor.images, 2);
    for i in &images.images {
        assert_eq!(i.sensor, sensor.id, "each image names its sensor");
        assert!(!i.thumbnail.is_empty(), "{i:?}");
    }

    let first = client.query(Query::ImagesFiles { project: project.clone(), from: None, limit: 2 });
    assert_eq!(first.file_total, Some(3), "{first:?}");
    let rest =
        client.query(Query::ImagesFiles { project: project.clone(), from: first.next.clone(), limit: 2 });
    assert_eq!(rest.next, None);
    let mut files: Vec<(String, String)> =
        first.files.iter().chain(&rest.files).map(|f| (f.path.clone(), f.outcome.clone())).collect();
    files.sort();
    assert_eq!(
        files,
        [("a.jpg", "image"), ("b.jpg", "image"), ("copy.jpg", "duplicate")]
            .map(|(p, o)| (p.into(), o.into()))
    );

    let id = images.images[0].id.clone();
    let thumb = client.query(Query::ImagesThumbnail { project: project.clone(), image: id });
    assert!(
        thumb.thumbnail.as_deref().is_some_and(|b| b.starts_with(&[0xFF, 0xD8])),
        "a JPEG: {:?}",
        thumb.status
    );
    let unknown = client.query(Query::ImagesThumbnail { project, image: "999".into() });
    assert_eq!(unknown.status, Status::Refused, "{unknown:?}");
}
