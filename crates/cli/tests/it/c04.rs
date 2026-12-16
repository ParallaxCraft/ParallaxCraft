//! The C4 commands through the CLI on a real orientation: the tiny textured corner of the stub
//! run (the real C1 to C3 on five small photos, seconds), then `model-frame set` and
//! `work-volume set` as a user runs them. The method cases are in `parallaxcraft-frame`, the
//! state contract in the engine's `c04` tests; this guards what only the product path shows: the
//! commands read the orientation that C3 really publishes, the numbers are in the world frame
//! that the model frame gives, and a refusal edits nothing.

use std::fs;

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_pipeline::stages::c04_model_frame::{VolumeSource, read_state};
use parallaxcraft_types::ContentHash;

use super::{cli, project_arg};

fn state_of(
    project: &std::path::Path,
    run: &serde_json::Value,
) -> parallaxcraft_pipeline::stages::c04_model_frame::ModelFrameState {
    let stage = run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c04").unwrap();
    let value: ContentHash = stage["published"].as_str().expect("a published state").parse().unwrap();
    let project =
        parallaxcraft_project::Project::open(project, parallaxcraft_project::OpenMode::ReadOnly, "c04")
            .unwrap();
    read_state(project.store(), &value).unwrap()
}

fn revision_of(project: &std::path::Path) -> String {
    let project =
        parallaxcraft_project::Project::open(project, parallaxcraft_project::OpenMode::ReadOnly, "c04")
            .unwrap();
    project.current_revision(&project.replay().unwrap()).unwrap().0.to_hex()
}

#[test]
fn model_frame_and_work_volume_commands_on_a_real_orientation() {
    let tmp = tempfile::tempdir().unwrap();
    fs::create_dir(tmp.path().join("photos")).unwrap();
    parallaxcraft_synth::corner::corner_photos(&tmp.path().join("photos"), 5).unwrap();
    let file = tmp.path().join("orient.toml");
    fs::write(
        &file,
        "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"create\"\n\
         [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = \"photos\"\n\
         [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
         [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
         params = { size = \"full\", feature_limit = \"auto\", tie_point_limit = 4000 }\n\
         [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n",
    )
    .unwrap();
    let (code, run) = cli(&["pipeline", "run", project_arg(&file), "--request-id", "orient-1"]);
    assert_eq!((code, run["status"].as_str()), (0, Some("ok")), "{run:#}");
    let project = tmp.path().join("p.pxc");
    let p = project_arg(&project);

    // No saved box yet: the automatic box gives the frame, and the result is the C4 step's.
    let (code, first) = cli(&["model-frame", "set", p, "--request-id", "frame-1"]);
    assert_eq!(
        (code, first["command"].as_str(), first["status"].as_str()),
        (0, Some("model_frame.set"), Some("ok")),
        "{first:#}"
    );
    let automatic = state_of(&project, &first);
    assert_eq!(automatic.volume_source, VolumeSource::Automatic);
    let q = automatic.volume.q();
    assert!((q.transpose() * q - Matrix3::identity()).abs().max() < 1e-9, "a proper rotation");
    // Up is the third axis of the box, and after the frame it is the model Z.
    let up = automatic.frame.rotation() * Vector3::from(automatic.volume.axes[2]);
    assert!((up - Vector3::z()).norm() < 1e-9);
    let seen = revision_of(&project);

    // A refusal edits nothing: bad numbers, a component that is not there, a bad revision.
    for args in [
        vec!["--component", "1", "--centre", "0,0", "--extents", "1,1,1"],
        vec!["--component", "1", "--centre", "0,0,0", "--extents", "1,0,1"],
        vec!["--component", "1", "--centre", "0,0,0", "--extents", "1,1,1", "--rotation", "2,0,0,0"],
        vec!["--component", "99", "--centre", "0,0,0", "--extents", "1,1,1"],
        vec!["--component", "1", "--centre", "0,0,0", "--extents", "1,1,1", "--expected-revision", "nope"],
    ] {
        let mut full = vec!["work-volume", "set", p];
        full.extend(args.iter());
        let (code, refused) = cli(&full);
        assert_eq!((code, refused["status"].as_str()), (2, Some("refused")), "{args:?}: {refused:#}");
        assert_eq!(revision_of(&project), seen, "{args:?} edited the project");
    }

    // The numbers are in the world frame of the model frame: a box with the world axes is the
    // automatic box's axes in the internal frame, with the lengths and centre as given.
    let component = automatic.component.to_string();
    let (code, saved) = cli(&[
        "work-volume",
        "set",
        p,
        "--component",
        &component,
        "--centre",
        "0.5,-1,2",
        "--extents",
        "6,4,2",
        "--expected-revision",
        &seen,
        "--request-id",
        "box-1",
    ]);
    assert_eq!(
        (code, saved["status"].as_str(), saved["edits"][0]["kind"].as_str()),
        (0, Some("ok"), Some("work_volume")),
        "{saved:#}"
    );
    assert_eq!(saved["edits"][0]["changed"], true);
    let (_, given) = cli(&["model-frame", "set", p, "--request-id", "frame-2"]);
    let given = state_of(&project, &given);
    assert_eq!(given.volume_source, VolumeSource::ByNumbers);
    assert_eq!(given.volume.half_extents, [3.0, 2.0, 1.0]);
    assert!((given.volume.q() - q).abs().max() < 1e-9);
    let centre = Vector3::from(given.volume.centre);
    assert!((automatic.frame.rotation() * centre - Vector3::new(0.5, -1.0, 2.0)).norm() < 1e-9);
    assert!(given.frame.same_rotation(&automatic.frame));

    // The model frame changed after `seen`... not here (the same axes): the frame state is another
    // artifact, so numbers that name the old revision are a conflict. Exit code 1, no edit.
    let now = revision_of(&project);
    let (code, conflict) = cli(&[
        "work-volume",
        "set",
        p,
        "--component",
        &component,
        "--centre",
        "0,0,0",
        "--extents",
        "1,1,1",
        "--expected-revision",
        &seen,
    ]);
    assert_eq!(code, 2, "{conflict:#}");
    assert!(conflict.to_string().contains("conflict"), "{conflict:#}");
    assert_eq!(revision_of(&project), now);
}

/// MVP-C4 end to end on `phone-28` (tier 1, nightly; never the gate): the 28 photos through a pipeline
/// file and the CLI with ingest, match, orient, and the model frame step all real, then the
/// command twice more. The relations of the plan (plans/fv/sparse.md §5.5 and the cases of
/// `frame_from_work_volume_recovers_known_rotation`) are relations inside our own run, never
/// numbers of another program (D13, D18): the box rotation is orthonormal and proper, the
/// scatter of the sparse points in the box frame is diagonal with the spreads in descending
/// order, up is the world Z after the frame, the box has the margin and no zero side, and a
/// second and a third run give the same state, bit for bit.
#[test]
#[ignore = "tier 1: phone-28 end to end"]
fn c04_end_to_end_on_phone_28() {
    use std::time::Instant;

    use parallaxcraft_pipeline::stages::c04_model_frame::{component_payloads, read_component};

    let tmp = tempfile::tempdir().unwrap();
    let repo = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let photos = repo.join("fixtures/phone-28/photos").canonicalize().unwrap();
    let file = tmp.path().join("frame.toml");
    fs::write(
        &file,
        format!(
            "version = 1\n[project]\npath = \"phone.pxc\"\nmode = \"create\"\n\
             [[step]]\nid = \"photos\"\nkind = \"add_images\"\nfolder = {:?}\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n\
             [[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n\
             [[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n\
             [[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n",
            photos.to_str().unwrap()
        ),
    )
    .unwrap();
    let started = Instant::now();
    let (code, run) = cli(&["pipeline", "run", project_arg(&file), "--request-id", "frame-28"]);
    let seconds = started.elapsed().as_secs_f64();
    let outcome = |stage: &str| {
        run["stages"].as_array().unwrap().iter().find(|s| s["stage"] == stage).unwrap()["outcome"].clone()
    };
    assert!(code == 0 && outcome("c04") == "ok", "{run:#}");
    let project = tmp.path().join("phone.pxc");
    let p = project_arg(&project);
    let first = state_of(&project, &run);

    // Two more runs by the command: the same state, bit for bit.
    let published = |r: &serde_json::Value| {
        r["stages"].as_array().unwrap().iter().find(|s| s["stage"] == "c04").unwrap()["published"].clone()
    };
    let component = first.component.to_string();
    for id in ["frame-28b", "frame-28c"] {
        let (code, again) = cli(&["model-frame", "set", p, "--component", &component, "--request-id", id]);
        assert_eq!(code, 0, "{again:#}");
        assert_eq!(published(&again), published(&run), "the same state on every run");
    }

    // The relations inside the run, on the points that C3 published.
    let reopened =
        parallaxcraft_project::Project::open(&project, parallaxcraft_project::OpenMode::ReadOnly, "c04")
            .unwrap();
    let store = reopened.store();
    let orientation: ContentHash = first.orientation;
    let payload = component_payloads(store, &orientation)
        .unwrap()
        .into_iter()
        .find(|(id, _)| *id == first.component)
        .unwrap()
        .1;
    let c = read_component(store, &payload).unwrap();
    first.volume.validate().unwrap();
    let q = first.volume.q();
    assert!(
        (q.determinant() - 1.0).abs() < 1e-9 && (q.transpose() * q - Matrix3::identity()).abs().max() < 1e-9
    );
    let points: Vec<Vector3<f64>> = c.points.iter().map(|p| Vector3::from(*p)).collect();
    let mean = points.iter().fold(Vector3::zeros(), |a, p| a + p) / points.len() as f64;
    let scatter = points.iter().fold(Matrix3::zeros(), |a, p| a + (p - mean) * (p - mean).transpose())
        / points.len() as f64;
    let in_box = q.transpose() * scatter * q;
    let spread = [in_box[(0, 0)], in_box[(1, 1)], in_box[(2, 2)]];
    // The axes of the largest and least spread come from the points unless the rule of nearly
    // equal spreads took them from the reference camera (the report says which).
    let from_points = first.volume.report.x == parallaxcraft_frame::AxisSource::Points
        && first.volume.report.z == parallaxcraft_frame::AxisSource::Points;
    if from_points {
        assert!(spread[0] >= spread[1] && spread[1] >= spread[2], "{spread:?}");
        let off = (in_box - Matrix3::from_diagonal(&Vector3::from(spread))).abs().max();
        assert!(off < 1e-9 * spread[0], "{off}");
    }
    let up = first.frame.rotation() * Vector3::from(first.volume.axes[2]);
    assert!((up - Vector3::z()).norm() < 1e-9);
    // The far floor does not stretch the box (pxc-dl14): some points are outside, the state says
    // how many, and with `all` the box has the same axes, holds every point and is more than
    // three times as large.
    let outside = first.volume.points_outside(&c.points);
    assert_eq!((first.points, first.points_outside), (points.len() as u64, outside));
    assert!(outside > 0 && outside < first.points / 10, "{outside} of {}", first.points);
    let set_all =
        ["model-frame", "set", p, "--component", &component, "--box-points", "all", "--request-id", "all"];
    let (code, again) = cli(&set_all);
    assert_eq!(code, 0, "{again:#}");
    let all = state_of(&project, &again);
    assert_eq!((all.points_outside, all.volume.axes), (0, first.volume.axes));
    let size = |h: [f64; 3]| h.iter().product::<f64>();
    let ratio = size(all.volume.half_extents) / size(first.volume.half_extents);
    assert!(ratio > 3.0, "{ratio}");
    eprintln!(
        "c04 phone-28: {seconds:.1} s; component {}, {} points; box half extents {:?}; report {:?}; spreads {spread:?}",
        first.component,
        points.len(),
        first.volume.half_extents,
        first.volume.report
    );
}
