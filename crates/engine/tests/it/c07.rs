//! MVP-C7, the saved confidence threshold: the registered edit (expected revision, operation id,
//! refusals), the workflow step, the declared input of the consumers, and the cloud queries
//! (`confidence_threshold_excludes_planted_points`, the engine part; plans/fv/dense.md §5.11).
//! The cloud is a snapshot with the layout of `docs/artifact-format.md`: MVP-C6 is not here yet.

use std::fs;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent};
use parallaxcraft_client::{CloudSpread, Command, EngineClient, Query, QueryResult, Status, ThresholdChoice};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_engine::{Execution, InProcessClient};
use parallaxcraft_jobs::JobState;
use parallaxcraft_pipeline::workflow::{SetupStep, parse_toml};
use parallaxcraft_pointcloud::block::PointBlock;
use parallaxcraft_project::{OpenMode, Project, Stream};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{CONFIDENCE_THRESHOLD_KEY, ConfidenceThreshold, ContentHash, SolutionStatus};

fn client() -> InProcessClient {
    InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 2 } }
}

fn threshold(value: u64) -> ConfidenceThreshold {
    ConfidenceThreshold::new(value).unwrap()
}

/// The accepted records of a stream, to see that a refusal wrote none.
fn records(project: &std::path::Path, stream: Stream) -> usize {
    let p = Project::open(project, OpenMode::ReadOnly, "test").unwrap();
    p.replay().unwrap().entries.iter().filter(|e| e.stream == stream).count()
}

fn head(project: &std::path::Path) -> ContentHash {
    let p = Project::open(project, OpenMode::ReadOnly, "test").unwrap();
    p.current_revision(&p.replay().unwrap()).unwrap().0
}

fn saved(project: &std::path::Path) -> Option<ConfidenceThreshold> {
    let p = Project::open(project, OpenMode::ReadOnly, "test").unwrap();
    let (_, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
    revision.block(1).unwrap().saved_confidence_threshold().unwrap()
}

fn save(
    c: &mut InProcessClient,
    project: &std::path::Path,
    value: u64,
    expected: Option<String>,
    id: &str,
) -> parallaxcraft_client::CommandResult {
    c.execute(Command::ConfidenceThresholdSave {
        project: project.to_path_buf(),
        value,
        max: None,
        expected_revision: expected,
        request_id: id.into(),
    })
}

/// The edit: 0 and 256 are refused before any edit; a value makes one revision; the same value
/// again makes none and names the revision that holds it; a retry gives the same result; a head
/// that has moved is accepted when the value is as it was, and a conflict when it is not.
#[test]
fn threshold_edit_is_checked_and_names_its_revision() {
    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("p.pxc");
    let mut c = client();
    assert_eq!(
        c.execute(Command::ProjectCreate { path: project.clone(), request_id: "make".into() }).status,
        Status::Ok
    );
    let start = head(&project);

    let (heads, requests) = (records(&project, Stream::Heads), records(&project, Stream::Requests));
    for bad in [0, 256, 100_000] {
        let r = save(&mut c, &project, bad, None, "bad");
        assert_eq!(r.status, Status::Refused, "{bad}: {r:?}");
    }
    assert_eq!(
        (records(&project, Stream::Heads), records(&project, Stream::Requests)),
        (heads, requests),
        "a refusal writes nothing"
    );
    assert_eq!(saved(&project), None, "not set: the default lives in the schema only");

    let first = save(&mut c, &project, 4, Some(start.to_hex()), "r1");
    assert_eq!((first.status, first.edits[0].changed), (Status::Ok, true), "{first:?}");
    let r1 = head(&project);
    assert_ne!(r1, start);
    assert_eq!(first.edits[0].revision, r1.to_hex());
    assert_eq!(saved(&project), Some(threshold(4)));

    // The same value again: nothing changes, nothing is out of date, and the result names the
    // revision that holds the value. A retry of the first request gives its own result.
    let heads = records(&project, Stream::Heads);
    let again = save(&mut c, &project, 4, None, "r2");
    assert_eq!(
        (again.status, again.edits[0].changed, again.edits[0].revision.as_str()),
        (Status::Ok, false, r1.to_hex().as_str())
    );
    let retry = save(&mut c, &project, 4, Some(start.to_hex()), "r1");
    assert_eq!((retry.status, retry.edits[0].revision.as_str()), (Status::Ok, r1.to_hex().as_str()));
    assert_eq!(records(&project, Stream::Heads), heads);
    assert_eq!(save(&mut c, &project, 5, None, "r1").status, Status::Refused, "an id names one request");

    // Another edit moves the head; a save that expects the older revision still applies,
    // because the value is as it was there. After the value changed, the older one conflicts.
    let folder = tmp.path().join("photos");
    fs::create_dir(&folder).unwrap();
    let add = c.execute(Command::ImagesAdd {
        project: project.clone(),
        folder,
        files: vec![],
        request_id: "add".into(),
    });
    assert_eq!(add.status, Status::Ok, "{add:?}");
    assert_ne!(head(&project), r1);
    let moved = save(&mut c, &project, 5, Some(r1.to_hex()), "r3");
    assert_eq!((moved.status, moved.edits[0].changed), (Status::Ok, true), "{moved:?}");
    assert_eq!(saved(&project), Some(threshold(5)));
    let before = records(&project, Stream::Heads);
    let stale = save(&mut c, &project, 6, Some(r1.to_hex()), "r4");
    assert_eq!(stale.status, Status::Refused, "{stale:?}");
    assert!(stale.reasons[0].starts_with("conflict:"), "{stale:?}");
    let unknown = save(&mut c, &project, 6, Some(ContentHash::from_bytes([7; 32]).to_hex()), "r5");
    assert_eq!(unknown.status, Status::Refused, "{unknown:?}");
    assert_eq!(records(&project, Stream::Heads), before, "a conflict makes no edit");
    assert_eq!(saved(&project), Some(threshold(5)));

    // The maximum is saved with the value; one below the value is refused before any edit; a
    // save without a maximum clears it.
    let saved_max = |project: &std::path::Path| {
        let p = Project::open(project, OpenMode::ReadOnly, "test").unwrap();
        let (_, revision) = p.current_revision(&p.replay().unwrap()).unwrap();
        revision.block(1).unwrap().saved_confidence_max().unwrap()
    };
    let with_max = |c: &mut InProcessClient, max: u64, id: &str| {
        c.execute(Command::ConfidenceThresholdSave {
            project: project.clone(),
            value: 5,
            max: Some(max),
            expected_revision: None,
            request_id: id.into(),
        })
    };
    assert_eq!(with_max(&mut c, 4, "m0").status, Status::Refused);
    let m = with_max(&mut c, 9, "m1");
    assert_eq!((m.status, m.edits[0].changed, m.edits[0].max.as_deref()), (Status::Ok, true, Some("9")));
    assert_eq!(saved_max(&project), Some(threshold(9)));
    let cleared = save(&mut c, &project, 5, None, "m2");
    assert_eq!((cleared.status, cleared.edits[0].changed), (Status::Ok, true), "{cleared:?}");
    assert_eq!(saved_max(&project), None);
}

/// The workflow step has one rule, the one of the command: a whole number from 1 to 255. A
/// refused file names the field, also for a switched-off step, and the accepted value is the
/// canonical text.
#[test]
fn workflow_step_takes_only_a_threshold() {
    let file = |value: &str, enabled: bool| {
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n[[step]]\nid = \"t\"\nkind = \"confidence_threshold\"\nvalue = {value}\nenabled = {enabled}\n"
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    for bad in ["0", "256", "-1", "2.5", "3.0", "\"3\"", "1e2"] {
        for enabled in [true, false] {
            let e = parse_toml(&file(bad, enabled), base).unwrap_err();
            assert!(e.to_string().contains("value") || e.at == "file", "{bad}: {e}");
        }
    }
    for (text, saved) in [("1", "1"), ("255", "255")] {
        let w = parse_toml(&file(text, true), base).unwrap();
        assert!(
            matches!(&w.setup[..], [SetupStep::SaveSetting { key, value, .. }] if key == CONFIDENCE_THRESHOLD_KEY && value == saved),
            "{:?}",
            w.setup
        );
    }
    assert!(
        parse_toml(&file("7", false), base).unwrap().setup.is_empty(),
        "a switched-off step makes no edit"
    );
    // The optional maximum: at least the value, in the same range; it travels with the edit.
    let w = parse_toml(&format!("{}max = 9\n", file("4", true)), base).unwrap();
    assert!(
        matches!(&w.setup[..], [SetupStep::SaveSetting { max: Some(m), .. }] if m == "9"),
        "{:?}",
        w.setup
    );
    for bad in ["3", "256", "0"] {
        let e = parse_toml(&format!("{}max = {bad}\n", file("4", true)), base).unwrap_err();
        assert!(e.to_string().contains("max"), "{bad}: {e}");
    }
}

/// The tasks of a stage that the harness ran, with the declared input.
fn param_of(state: &JobState, stage: &str, key: &str) -> Vec<Option<String>> {
    state
        .tasks
        .values()
        .filter(|t| t.spec.id.as_str().starts_with(&format!("{stage}/")))
        .map(|t| t.spec.params.get(key).cloned())
        .collect()
}

/// The effective value (the saved one, else the default) is a declared input of the mesh and the
/// point export, read from the pinned revision at planning, and not of the dense cloud: a change
/// of it never makes the cloud out of date. The mesh reads a stub depth product here, so its
/// stub task shows the settings it was given; the real selection task of C8 has its own case
/// (`c08::confidence_threshold_excludes_planted_points`).
#[test]
fn effective_threshold_reaches_its_consumers_only() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let mut stub = ProductContent {
        product: "stub.depth_maps".into(),
        product_version: 1,
        payloads: vec![],
        inputs: vec![],
        frame: None,
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: Default::default(),
        items: ItemTally::default(),
        limits: vec![],
    };
    stub.normalise();
    let input = h.put(&stub.encode().unwrap().1, NameRule::Container).unwrap();
    let key = CONFIDENCE_THRESHOLD_KEY;
    let value = |h: &mut StageHarness, stage: &str, reads: &str| {
        let state = h.run(stage, &[(reads, input)]).unwrap();
        param_of(&state, stage, key)
    };

    assert_eq!(
        value(&mut h, "c08", "c05"),
        [Some(ConfidenceThreshold::DEFAULT.to_string())],
        "the default is the effective value"
    );
    h.engine_mut().save_confidence_threshold(threshold(7), None, "op-7").unwrap();
    assert_eq!(value(&mut h, "c08", "c05"), [Some("7".into())]);
    h.engine_mut().save_confidence_threshold(threshold(1), None, "op-1").unwrap();
    assert_eq!(value(&mut h, "c08", "c05"), [Some("1".into())]);
    // The planner gives a stage only the settings it declares; C6 (a real stage now, which
    // refuses this placeholder input) declares none. Its own case shows the cloud unchanged.
    assert!(!parallaxcraft_pipeline::info::C06.settings.contains(&key), "fusion never reads it");
}

fn block(support: &[u8]) -> PointBlock {
    let n = support.len();
    PointBlock {
        position: (0..n).map(|i| [i as f64, 0.5, -1.0]).collect(),
        normal: vec![[0.0, 0.0, 1.0]; n],
        colour: (0..n).map(|i| [i as u8, 10, 20]).collect(),
        support: support.to_vec(),
    }
}

fn counts(r: &QueryResult) -> Option<(u64, u64, u64)> {
    r.counts.map(|c| (c.total, c.kept, c.below))
}

/// The cloud query: the unfiltered cloud holds the planted points; the filtered one has none of
/// them; a point at T is kept; the counts equal the histogram; the pages join to the filtered
/// cloud; the stored cloud stays as it was and a lower value brings the points back; a cloud with
/// no histogram has "not known", never 0; a product that is not a published cloud is refused.
#[test]
fn confidence_threshold_excludes_planted_points() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    // Support counts 1, T-1 (planted below), T, T+1, 255; the second block has more of them.
    let blocks = [block(&[1, 4, 5, 6, 255, 4]), block(&[5, 2, 255, 4, 6])];
    let cloud = h.publish_cloud(&blocks, true).unwrap();
    let bare = h.publish_cloud(&blocks, false).unwrap();
    let project = h.engine().project().path().to_path_buf();
    let stored = h.engine().project().store().list().unwrap();
    let mut c = client();
    let histogram = |c: &mut InProcessClient, value: u64, id: &ContentHash| {
        c.query(Query::CloudHistogram {
            project: project.clone(),
            cloud: id.to_hex(),
            threshold: ThresholdChoice::Value { value },
        })
    };
    let points = |c: &mut InProcessClient, value: u64, from: Option<String>, limit: u64| {
        c.query(Query::CloudPoints {
            project: project.clone(),
            cloud: cloud.to_hex(),
            threshold: ThresholdChoice::Value { value },
            from,
            limit,
            spread: None,
        })
    };

    // Counts: 11 points; at T = 5 the points with 5, 6, 255 are kept (6), the others (5) are below.
    let r = histogram(&mut c, 5, &cloud);
    assert_eq!((r.status, counts(&r)), (Status::Ok, Some((11, 6, 5))), "{r:?}");
    let all = r.histogram.unwrap();
    assert_eq!((all.len(), all[0], all[1], all[3], all[4], all[5], all[254]), (255, 1, 1, 3, 2, 2, 2));
    assert_eq!(counts(&histogram(&mut c, 1, &cloud)), Some((11, 11, 0)));
    assert_eq!(counts(&histogram(&mut c, 255, &cloud)), Some((11, 2, 9)));
    // A range (the C7 maximum): 5 to 6 keeps four points, two are above it; the pages agree.
    let range = ThresholdChoice::Range { min: 5, max: 6 };
    let r = c.query(Query::CloudHistogram {
        project: project.clone(),
        cloud: cloud.to_hex(),
        threshold: range.clone(),
    });
    assert_eq!((r.counts.map(|c| (c.kept, c.below, c.above)), r.threshold_max), (Some((4, 5, 2)), Some(6)));
    let page = c.query(Query::CloudPoints {
        project: project.clone(),
        cloud: cloud.to_hex(),
        threshold: range,
        from: None,
        limit: 100,
        spread: None,
    });
    assert_eq!(page.points.iter().map(|p| p.support).collect::<Vec<_>>(), [5, 6, 5, 6]);
    let bad = ThresholdChoice::Range { min: 6, max: 5 };
    let r =
        c.query(Query::CloudHistogram { project: project.clone(), cloud: cloud.to_hex(), threshold: bad });
    assert_eq!(r.status, Status::Refused, "a maximum below the minimum keeps nothing");

    // Pages of 3 join to the filtered cloud, in order, with each point once; the points are
    // the planted ones above T and none below.
    let mut got = Vec::new();
    let mut from = None;
    loop {
        let page = points(&mut c, 5, from, 3);
        assert_eq!(page.status, Status::Ok, "{page:?}");
        assert!(page.points.len() <= 3);
        got.extend(page.points.iter().map(|p| (p.key.clone(), p.support)));
        match page.next {
            Some(n) => from = Some(n),
            None => break,
        }
    }
    let keys: Vec<&str> = got.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["0:2", "0:3", "0:4", "1:0", "1:2", "1:4"]);
    assert!(got.iter().all(|(_, s)| *s >= 5), "{got:?}");
    assert_eq!(
        got.len() as u64,
        counts(&histogram(&mut c, 5, &cloud)).unwrap().1,
        "the pages agree with the histogram"
    );
    // A point carries its own values from the block.
    let one = points(&mut c, 255, None, 10);
    assert_eq!(
        one.points
            .iter()
            .map(|p| (p.key.as_str(), p.position[0], p.colour.map(|c| c[0])))
            .collect::<Vec<_>>(),
        [("0:4", 4.0, Some(4)), ("1:2", 2.0, Some(2))]
    );

    // The stored cloud is as it was, and a lower value brings the points back.
    assert_eq!(h.engine().project().store().list().unwrap(), stored);
    assert_eq!(points(&mut c, 1, None, 100).points.len(), 11);

    // An even sample (the cloud view, pxc-9i48): of stride 2, rank 0 keeps the even indices of
    // each block and rank 1 the odd ones, together every point once; a stride that is not a power
    // of two, or an empty rank range, is refused.
    let sample = |c: &mut InProcessClient, stride: u64, first_rank: u64, end_rank: u64| {
        c.query(Query::CloudPoints {
            project: project.clone(),
            cloud: cloud.to_hex(),
            threshold: ThresholdChoice::Value { value: 1 },
            from: None,
            limit: 100,
            spread: Some(CloudSpread { stride, first_rank, end_rank }),
        })
    };
    let index = |key: &str| key.split(':').nth(1).and_then(|i| i.parse::<u32>().ok()).unwrap();
    let (even, odd) = (sample(&mut c, 2, 0, 1), sample(&mut c, 2, 1, 2));
    assert!(
        even.points.iter().all(|p| index(&p.key) % 2 == 0)
            && odd.points.iter().all(|p| index(&p.key) % 2 == 1)
    );
    assert_eq!(even.points.len() + odd.points.len(), 11);
    assert_eq!(sample(&mut c, 3, 0, 1).status, Status::Refused);
    assert_eq!(sample(&mut c, 4, 2, 2).status, Status::Refused);

    // No histogram: "not known", not 0. The page query does not need it.
    let none = histogram(&mut c, 5, &bare);
    assert_eq!((none.status, none.counts, none.histogram.is_none()), (Status::Ok, None, true));
    assert!(none.reasons[0].starts_with("not known"), "{none:?}");

    // The saved value, of the head or of a named revision; out of range and unknown names refused.
    let saved = |c: &mut InProcessClient, revision: Option<String>| {
        c.query(Query::CloudHistogram {
            project: project.clone(),
            cloud: cloud.to_hex(),
            threshold: ThresholdChoice::Saved { revision },
        })
    };
    let by_default = saved(&mut c, None);
    assert_eq!(
        (by_default.threshold, counts(&by_default)),
        (Some(ConfidenceThreshold::DEFAULT.get()), Some((11, 9, 2)))
    );
    let before = head(&project);
    drop(h);
    let r = save(&mut c, &project, 6, None, "six");
    assert_eq!(r.status, Status::Ok, "{r:?}");
    let now = saved(&mut c, None);
    assert_eq!((now.threshold, counts(&now)), (Some(6), Some((11, 4, 7))));
    let then = saved(&mut c, Some(before.to_hex()));
    assert_eq!(then.threshold, Some(ConfidenceThreshold::DEFAULT.get()), "the value of the named revision");
    for bad in [0, 256] {
        assert_eq!(histogram(&mut c, bad, &cloud).status, Status::Refused);
    }
    assert_eq!(points(&mut c, 5, None, 0).status, Status::Refused, "a page holds at least one point");
    assert_eq!(points(&mut c, 5, None, 262_145).status, Status::Refused);
    assert_eq!(
        points(&mut c, 5, Some("9:0".into()), 5).status,
        Status::Refused,
        "from a block that is not there"
    );
    assert_eq!(points(&mut c, 5, Some("x".into()), 5).status, Status::Refused);
    let unknown = ContentHash::from_bytes([9; 32]);
    assert_eq!(histogram(&mut c, 5, &unknown).status, Status::Refused, "not a published cloud");
}
