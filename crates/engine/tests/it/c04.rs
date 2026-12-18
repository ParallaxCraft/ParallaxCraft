//! Tier-0 cases of C4 (MVP-C4; `frame_from_work_volume_recovers_known_rotation`, the stage part):
//! the stage alone, from a pinned orientation snapshot made here, on the real job system. The
//! method cases are in `parallaxcraft-frame`; these guard the contract of the state result.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_engine::harness::StageHarness;
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_pipeline::stages::c04_model_frame::{OrientedComponent, read_state};
use parallaxcraft_store::TempScope;
use parallaxcraft_types::{ContentHash, Pose, SolutionStatus};

/// A table scene about (5, −3, 2), thin along Z, photographed from above by six cameras, turned
/// by `turn` into the start frame of the component. The scatter is exactly diagonal (every
/// point has its mirror images), so the box axes are exactly the turned scene axes.
pub(super) fn component(turn: &UnitQuaternion<f64>, points: usize) -> OrientedComponent {
    let offset = Vector3::new(5.0, -3.0, 2.0);
    let mut scene = Vec::new();
    for i in 1..=points.div_ceil(8) {
        let f = i as f64;
        let b = Vector3::new(4.0 * f / 5.0, 2.0 + 0.1 * f, 0.3 + 0.01 * f);
        for m in 0..8u32 {
            let s = |bit: u32| if m & bit == 0 { 1.0 } else { -1.0 };
            scene.push(Vector3::new(b.x * s(1), b.y * s(2), b.z * s(4)) + offset);
        }
    }
    let cams: Vec<Vector3<f64>> =
        (0..6).map(|i| offset + Vector3::new(f64::from(i) - 2.5, 0.5 * f64::from(i % 2), 8.0)).collect();
    // The camera looks down: x = scene X, y = −Y, z = −Z.
    let nadir = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(Matrix3::new(
        1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
    )));
    OrientedComponent {
        points: scene.iter().map(|p| (turn * p).into()).collect(),
        // After the turn the camera is at `turn · c` and its rotation is `nadir · turnᵀ`.
        poses: cams.iter().map(|c| Pose::from_centre(nadir * turn.inverse(), &(turn * c))).collect(),
        reference: 2,
        images: vec![],
        calibrations: vec![],
        observers: vec![],
        principal: vec![],
        focal: vec![],
    }
}

/// An orientation product (a stage snapshot) with the given components (C5 uses it too).
pub(super) fn snapshot(h: &StageHarness, components: &[(u32, OrientedComponent)]) -> ContentHash {
    let store = h.engine().project().store();
    let scope = TempScope::new("test", "snapshot").unwrap();
    let payloads = components
        .iter()
        .map(|(id, c)| RoleHash {
            role: format!("component:{id}"),
            hash: parallaxcraft_pipeline::stages::c04_model_frame::put_component(store, &scope, c).unwrap(),
        })
        .collect();
    let mut content = ProductContent {
        product: "orientation".into(),
        product_version: 1,
        payloads,
        inputs: vec![],
        frame: None,
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: Default::default(),
        items: ItemTally { planned: 0, with_result: 0, missing: Default::default() },
        limits: vec![],
    };
    content.normalise();
    let (_, bytes) = content.encode().unwrap();
    h.put(&bytes, NameRule::Container).unwrap()
}

fn published(state: &JobState) -> Option<ContentHash> {
    match &state.stage("c04")?.end {
        Some(StageOutcome::Ok { published } | StageOutcome::Partial { published, .. }) => *published,
        _ => None,
    }
}

/// The reason of a stage that ended with no valid solution; any other end gives its text, so
/// that the assertion of the caller shows it.
fn no_valid_solution(state: &JobState) -> String {
    match state.stage("c04").map(|s| &s.end) {
        Some(Some(StageOutcome::NoValidSolution { reason })) => reason.clone(),
        other => format!("not a no_valid_solution end: {other:?}"),
    }
}

fn head_state(h: &StageHarness) -> Option<ContentHash> {
    let project = h.engine().project();
    let (_, revision) = project.current_revision(&project.replay().unwrap()).unwrap();
    revision.block(1).and_then(|b| b.state.get("model_frame")).map(|e| e.value)
}

/// The state result is the absolute rotation of the box (known rotation recovered, up towards
/// the cameras), names its orientation and component, is the same on a second run, and is the
/// state of the head after the commit. The up of the points rule: the table lies on exact planes
/// through its centre, which the ground plane rule would take (the up chain is a case of
/// `parallaxcraft-frame`).
#[test]
fn c04_state_result_is_the_known_rotation() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let orientation = snapshot(&h, &[(1, component(&turn, 96))]);

    assert_eq!(head_state(&h), None, "never set");
    let points = [("up", "points")];
    let first = h.run_with_params("c04", &[("c03", orientation)], &points).unwrap();
    let value = published(&first).expect("a state result");
    let state = read_state(h.engine().project().store(), &value).unwrap();
    assert_eq!((state.orientation, state.component), (orientation, 1));
    // X_model = Qᵀ X_internal turns the start frame back into the scene frame.
    let back = state.frame.rotation() * turn;
    assert!(back.angle() < 1e-9, "{}", back.angle());
    assert_eq!(head_state(&h), Some(value));

    // A second run gives the same frame, bit for bit (D24).
    let second = h.run_with_params("c04", &[("c03", orientation)], &points).unwrap();
    assert_eq!(published(&second), Some(value));
}

/// A result with no frame is typed and edits nothing: several components and none named, a
/// component with too few points for a box, a component that is not there. A named component
/// gives its frame.
#[test]
fn c04_without_a_frame_is_typed_and_edits_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(-0.3, 0.2, 1.4));
    let orientation =
        snapshot(&h, &[(1, component(&turn, 96)), (2, component(&turn, 8)), (7, component(&turn, 96))]);

    // Several components and none named: the default `largest` (all three have six photos, so
    // the lowest id) sets the frame and lists the others with their photos; it is not a stop.
    let none = h.run("c04", &[("c03", orientation)]).unwrap();
    let state = read_state(h.engine().project().store(), &published(&none).expect("a frame")).unwrap();
    assert_eq!(state.component, 1);
    let others: Vec<(u32, usize)> = state.others.iter().map(|o| (o.component, o.images.len())).collect();
    assert_eq!(others, [(2, 6), (7, 6)]);
    // `largest` as a word is the same step; a component with more photos wins over a lower id.
    let word = h.run_with_params("c04", &[("c03", orientation)], &[("component", "largest")]).unwrap();
    assert_eq!(published(&word), published(&none));
    let mut big = component(&turn, 96);
    big.poses.extend(big.poses.clone());
    let wider = snapshot(&h, &[(1, component(&turn, 96)), (7, big)]);
    let wider = h.run("c04", &[("c03", wider)]).unwrap();
    let state = read_state(h.engine().project().store(), &published(&wider).unwrap()).unwrap();
    assert_eq!((state.component, state.others.len()), (7, 1));
    let sparse = h.run_with_params("c04", &[("c03", orientation)], &[("component", "2")]).unwrap();
    // Component 2 has 8 points: a box. Too few points is tested with 2 below.
    assert!(published(&sparse).is_some(), "{:?}", sparse.stage("c04").map(|s| &s.end));
    let missing = h.run_with_params("c04", &[("c03", orientation)], &[("component", "3")]).unwrap();
    assert!(no_valid_solution(&missing).starts_with("unknown_component"));

    let tiny = OrientedComponent { points: vec![[0.0; 3], [1.0, 0.0, 0.0]], ..component(&turn, 8) };
    let thin = snapshot(&h, &[(1, tiny), (2, component(&turn, 96))]);
    let before = head_state(&h);
    let state = h.run_with_params("c04", &[("c03", thin)], &[("component", "1")]).unwrap();
    assert!(no_valid_solution(&state).starts_with("no_box: component 1: the component has 2 points"));
    assert_eq!(head_state(&h), before, "no frame edit, never an older frame");
    // The other component of the same orientation is not affected.
    let other = h.run_with_params("c04", &[("c03", thin)], &[("component", "2")]).unwrap();
    assert!(published(&other).is_some());
}

/// The setting of the automatic box reaches the method and its cache key: with one far point in
/// 97, `most` (the default) leaves it out and says so in the state and in `work_volume.show`,
/// and `all` after it holds every point (not the earlier box from the cache). The box that is
/// shown is then the one of the setting that was used.
#[test]
fn c04_box_points_setting_reaches_the_box_and_the_count_is_shown() {
    use parallaxcraft_engine::harness::publish_product_snapshot;
    use std::sync::atomic::AtomicBool;

    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let mut scene = component(&turn, 96);
    scene.points.push((turn * Vector3::new(60.0, -3.0, 2.0)).into());
    let orientation = snapshot(&h, &[(0, scene)]);
    publish_product_snapshot(h.engine_mut(), "orientation", orientation, "orientation-1").unwrap();
    let no_cancel = AtomicBool::new(false);
    for (id, word, outside) in [("most", None, 1), ("all", Some("all"), 0)] {
        h.engine_mut().set_model_frame(id, None, word.map(String::from), None, None, &no_cancel).unwrap();
        let state = read_state(h.engine().project().store(), &head_state(&h).unwrap()).unwrap();
        assert_eq!((state.box_points.word(), state.points, state.points_outside), (id, 97, outside));
        let shown = h.engine().work_volume(None).unwrap().work_volume.unwrap();
        assert_eq!((shown.box_points.as_str(), shown.points, shown.points_outside), (id, 97, outside));
        assert!(!shown.frame_of_other_box, "{id}: the box of the setting that was used");
    }
    assert!(
        h.engine_mut().set_model_frame("bad", None, Some("some".into()), None, None, &no_cancel).is_err()
    );
}

fn head_revision(h: &StageHarness) -> ContentHash {
    let project = h.engine().project();
    project.current_revision(&project.replay().unwrap()).unwrap().0
}

/// The box by numbers and the model frame command (the follow-up of C4): the saved box is in the
/// world frame of the component, which follows the model frame; the next C4 step uses it in
/// place of the automatic box; a frame change after the revision the numbers name is a conflict;
/// a new orientation does not keep the box and says so; a component that is not there is refused.
#[test]
fn c04_work_volume_by_numbers_is_in_the_world_frame_and_belongs_to_its_orientation() {
    use parallaxcraft_engine::EngineError;
    use parallaxcraft_engine::frame::BoxNumbers;
    use parallaxcraft_engine::harness::publish_product_snapshot;
    use parallaxcraft_pipeline::stages::c04_model_frame::VolumeSource;
    use std::sync::atomic::AtomicBool;

    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let orientation = snapshot(&h, &[(1, component(&turn, 96)), (2, component(&turn, 16))]);
    let no_cancel = AtomicBool::new(false);
    let numbers =
        BoxNumbers { centre: [1.0, 2.0, 3.0], extents: [8.0, 6.0, 2.0], rotation: [1.0, 0.0, 0.0, 0.0] };
    let state_of =
        |h: &StageHarness| read_state(h.engine().project().store(), &head_state(h).unwrap()).unwrap();

    // No orientation in the block: refused, nothing saved.
    assert!(matches!(
        h.engine_mut().save_work_volume(1, numbers, None, "op-none"),
        Err(EngineError::Refused(m)) if m.contains("no orientation")
    ));
    publish_product_snapshot(h.engine_mut(), "orientation", orientation, "orientation-1").unwrap();
    assert!(matches!(
        h.engine_mut().save_work_volume(9, numbers, None, "op-9"),
        Err(EngineError::Refused(m)) if m.contains("no component 9")
    ));
    // Several components and none named: the largest (component 1, 96 points; equal photos, the
    // lowest id) gets the frame, and the other is listed, not a stop.
    let job = h.engine_mut().set_model_frame("frame-0", None, None, None, None, &no_cancel).unwrap();
    let ended = h.engine().coordinator().job(job).cloned().unwrap();
    assert!(
        matches!(ended.stage("model_frame").map(|s| &s.end), Some(Some(StageOutcome::Ok { .. }))),
        "{:?}",
        ended.stage("model_frame")
    );
    let state = state_of(&h);
    assert_eq!((state.component, state.others.iter().map(|o| o.component).collect::<Vec<_>>()), (1, vec![2]));

    // The automatic frame first: the world frame of component 1 is then the model frame.
    h.engine_mut().set_model_frame("frame-1", Some(1), None, None, None, &no_cancel).unwrap();
    let automatic = state_of(&h);
    assert_eq!(automatic.volume_source, VolumeSource::Automatic);
    let before = head_revision(&h);

    // A box with the world axes: in the internal frame its axes are Q (the frame is Qᵀ), and the
    // lengths are the same (the scale is 1).
    let saved = h.engine_mut().save_work_volume(1, numbers, Some(&before), "op-1").unwrap();
    assert!(saved.changed);
    let again = h.engine_mut().save_work_volume(1, numbers, None, "op-2").unwrap();
    assert!(!again.changed, "the same box saved again makes no revision");
    assert_eq!(again.revision, saved.revision);
    // The query of the viewer and the dialog gives the saved box with the numbers as given, the
    // axes of the frame that is set (those of the box it was set from), and says that this frame
    // is of another box.
    let shown = h.engine().work_volume(Some(1)).unwrap().work_volume.unwrap();
    let given_numbers = shown.volume.unwrap();
    assert!(shown.by_numbers && shown.frame_of_other_box && !shown.user_box_stale, "{shown:?}");
    assert_eq!(shown.components, [1, 2]);
    assert!((Vector3::from(given_numbers.world_centre) - Vector3::new(1.0, 2.0, 3.0)).norm() < 1e-9);
    assert!((Vector3::from(given_numbers.world_extents) - Vector3::new(8.0, 6.0, 2.0)).norm() < 1e-9);
    let axes = shown.model_axes.unwrap();
    for (k, axis) in axes.into_iter().enumerate() {
        let of_box = Vector3::from(automatic.volume.axes[k]);
        assert!((Vector3::from(axis) - of_box).norm() < 1e-9, "model axis {k} is the box axis");
    }
    h.engine_mut().set_model_frame("frame-2", Some(1), None, None, None, &no_cancel).unwrap();
    let shown = h.engine().work_volume(Some(1)).unwrap().work_volume.unwrap();
    assert!(shown.by_numbers && !shown.frame_of_other_box, "{shown:?}");
    let given = state_of(&h);
    assert_eq!(given.volume_source, VolumeSource::ByNumbers);
    assert!((given.volume.q() - automatic.volume.q()).abs().max() < 1e-9, "the axes are the world axes");
    assert_eq!(given.volume.half_extents, [4.0, 3.0, 1.0]);
    let c = automatic.frame.rotation().inverse() * Vector3::new(1.0, 2.0, 3.0);
    assert!((Vector3::from(given.volume.centre) - c).norm() < 1e-9, "the centre is Rᵀ c_w");
    assert!(given.frame.same_rotation(&automatic.frame), "the same axes give the same frame");
    assert_eq!(given.orientation, orientation);

    // The numbers name a revision from before a frame change: a conflict, nothing written.
    h.engine_mut().set_model_frame("frame-3", Some(2), None, None, None, &no_cancel).unwrap();
    let moved = head_revision(&h);
    assert!(matches!(
        h.engine_mut().save_work_volume(1, numbers, Some(&before), "op-3"),
        Err(EngineError::Conflict(m)) if m.contains("model frame changed")
    ));
    assert_eq!(head_revision(&h), moved);

    // A new orientation does not keep the box: the automatic one is used and the result says so.
    let other = snapshot(&h, &[(1, component(&turn, 104)), (2, component(&turn, 16))]);
    assert_ne!(other, orientation);
    publish_product_snapshot(h.engine_mut(), "orientation", other, "orientation-2").unwrap();
    h.engine_mut().set_model_frame("frame-4", Some(1), None, None, None, &no_cancel).unwrap();
    let stale = state_of(&h);
    assert_eq!((stale.volume_source, stale.user_box_stale), (VolumeSource::Automatic, true));
    assert_eq!(stale.orientation, other);
    let shown = h.engine().work_volume(Some(1)).unwrap().work_volume.unwrap();
    assert!(!shown.by_numbers && shown.user_box_stale && shown.model_axes.is_some(), "{shown:?}");
    assert!(h.engine().work_volume(Some(2)).unwrap().work_volume.unwrap().model_axes.is_none());
    assert!(matches!(
        h.engine_mut().set_model_frame("frame-5", Some(1), None, None, Some(&moved), &no_cancel),
        Err(EngineError::Conflict(m)) if m.contains("orientation changed")
    ));
}

/// The model frame by hand (`model_frame.orient`, pxc-gx1b): refused before a model frame is
/// set; the turn is from the frame of the box and moves the world frame of the component, but
/// not the state that the dense steps bind (the same hash: nothing runs again), on this and on
/// the next C4 run; the same turn twice makes no second revision; only the current
/// orthomosaics become out of date; a revision from before the turn is a conflict; the reset
/// gives the box's frame again.
#[test]
fn c04_model_frame_turned_by_hand_moves_the_world_frame_only() {
    use parallaxcraft_engine::EngineError;
    use parallaxcraft_engine::harness::publish_product_snapshot;
    use std::sync::atomic::AtomicBool;

    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(0.4, -1.1, 0.7));
    let orientation = snapshot(&h, &[(1, component(&turn, 96))]);
    publish_product_snapshot(h.engine_mut(), "orientation", orientation, "orientation-1").unwrap();
    let no_cancel = AtomicBool::new(false);
    let out_of_date = |h: &StageHarness, kind: &str| {
        let project = h.engine().project();
        let (_, head) = project.current_revision(&project.replay().unwrap()).unwrap();
        head.block(1)
            .unwrap()
            .products
            .iter()
            .find(|p| p.current && p.kind == kind)
            .unwrap()
            .out_of_date
            .clone()
    };
    let shown = |h: &StageHarness| h.engine().work_volume(Some(1)).unwrap().work_volume.unwrap();
    // A quarter turn about the model's X: Y becomes Z.
    let quarter = UnitQuaternion::from_scaled_axis(Vector3::new(std::f64::consts::FRAC_PI_2, 0.0, 0.0));
    let q = quarter.into_inner();
    let quarter_words = Some([q.w, q.i, q.j, q.k]);

    assert!(matches!(
        h.engine_mut().save_model_orientation(Some(1), quarter_words, None, "o-0"),
        Err(EngineError::Refused(m)) if m.contains("set it first")
    ));
    h.engine_mut().set_model_frame("frame-1", Some(1), None, None, None, &no_cancel).unwrap();
    let state = head_state(&h);
    let automatic = read_state(h.engine().project().store(), &state.unwrap()).unwrap();
    let before = head_revision(&h);
    let other = snapshot(&h, &[]);
    publish_product_snapshot(h.engine_mut(), "orthomosaic", other, "ortho-1").unwrap();
    publish_product_snapshot(h.engine_mut(), "dense_cloud", other, "dense-1").unwrap();

    let saved = h.engine_mut().save_model_orientation(Some(1), quarter_words, None, "o-1").unwrap();
    assert!(saved.changed && saved.component == 1);
    assert_eq!(head_state(&h), state, "the state the dense steps bind is the same");
    let view = shown(&h);
    let world = view.volume.as_ref().unwrap().world_frame_rotation;
    let world =
        UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(world[0], world[1], world[2], world[3]));
    let wanted = quarter * automatic.frame.rotation();
    assert!((world.inverse() * wanted).angle() < 1e-12, "the world frame is the turn of the box frame");
    assert!(view.frame_by_hand && !view.hand_frame_stale, "{view:?}");
    assert_eq!(view.box_axes, Some(automatic.frame.axes()));
    assert!(out_of_date(&h, "orthomosaic").is_some());
    assert_eq!(out_of_date(&h, "dense_cloud"), None);
    let turned = head_revision(&h);
    let again = h.engine_mut().save_model_orientation(Some(1), quarter_words, None, "o-2").unwrap();
    assert!(!again.changed && again.revision == turned, "the same turn again makes no revision");

    // The next run of the step keeps the state and the turn; a revision from before the turn is
    // a conflict.
    h.engine_mut().set_model_frame("frame-2", Some(1), None, None, None, &no_cancel).unwrap();
    assert_eq!(head_state(&h), state);
    assert_eq!(shown(&h).model_axes, view.model_axes);
    assert!(matches!(
        h.engine_mut().save_model_orientation(Some(1), None, Some(&before), "o-3"),
        Err(EngineError::Conflict(_))
    ));
    h.engine_mut().save_model_orientation(Some(1), None, None, "o-4").unwrap();
    let reset = shown(&h);
    assert!(!reset.frame_by_hand && reset.model_axes == Some(automatic.frame.axes()), "{reset:?}");
}

/// The one parameter of the step, the component, is typed and belongs to the C4 step only.
#[test]
fn c04_component_parameter_is_checked_by_the_workflow_model() {
    use parallaxcraft_pipeline::workflow::parse_toml;
    let file = |ingest: &str, frame: &str| {
        format!(
            r#"
            version = 1
            [project]
            path = "p.pxc"
            mode = "create"
            [[step]]
            id = "ingest"
            kind = "ingest"
            {ingest}
            [[step]]
            id = "match"
            kind = "match"
            inputs = ["ingest"]
            [[step]]
            id = "orient"
            kind = "orient"
            inputs = ["ingest", "match"]
            [[step]]
            id = "frame"
            kind = "model_frame"
            inputs = ["orient"]
            {frame}
        "#
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let ok = parse_toml(&file("", "params = { component = 3 }"), base).unwrap();
    assert_eq!(ok.steps[3].params.get("component").map(String::as_str), Some("3"));
    assert!(ok.steps[0].params.is_empty());
    assert!(
        parse_toml(&file("params = { component = 3 }", ""), base)
            .unwrap_err()
            .to_string()
            .contains("component")
    );
    let largest = parse_toml(&file("", "params = { component = \"largest\" }"), base).unwrap();
    assert_eq!(largest.steps[3].params.get("component").map(String::as_str), Some("largest"));
    assert!(parse_toml(&file("", "params = { component = \"x\" }"), base).is_err());
}

/// The `work_volume` setup step of a pipeline file: its numbers are checked when the file is
/// read (a refusal makes no edit), it comes before the first computation step, and no other kind
/// takes its keys.
#[test]
fn c04_work_volume_step_is_checked_by_the_workflow_model() {
    use parallaxcraft_pipeline::workflow::{SetupStep, parse_toml};
    let frame = "[[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n";
    let file = |box_step: &str, other: &str| {
        format!(
            "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n{other}\n\
             [[step]]\nid = \"box\"\nkind = \"work_volume\"\n{box_step}\n\
             [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n[[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n[[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n{frame}"
        )
    };
    let base_dir = std::env::temp_dir();
    let base = base_dir.as_path();
    let ok =
        parse_toml(&file("component = 1\ncentre = [1, -2.5, 0]\nextents = [6, 4, 2]", ""), base).unwrap();
    assert_eq!(
        ok.setup,
        [SetupStep::WorkVolume {
            id: "box".into(),
            component: 1,
            centre: "1,-2.5,0".into(),
            extents: "6,4,2".into(),
            rotation: "1,0,0,0".into(),
        }]
    );
    for (bad, why) in [
        ("component = 1\ncentre = [1, 2]\nextents = [6, 4, 2]", "centre"),
        ("component = 1\ncentre = [1, 2, 3]\nextents = [6, 0, 2]", "extents"),
        ("component = 1\ncentre = [1, 2, 3]\nextents = [6, 4, 2]\nrotation = [1, 0, 0]", "rotation"),
        ("centre = [1, 2, 3]\nextents = [6, 4, 2]", "component"),
    ] {
        let e = parse_toml(&file(bad, ""), base).unwrap_err().to_string();
        assert!(e.contains(why), "{bad}: {e}");
    }
    // After a computation step it is refused; and `centre` belongs to this kind only.
    let late = "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n\
                [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n[[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n[[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n[[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\n\
                [[step]]\nid = \"box\"\nkind = \"work_volume\"\ncomponent = 1\ncentre = [0, 0, 0]\nextents = [1, 1, 1]\n";
    assert!(parse_toml(late, base).unwrap_err().to_string().contains("after the computation step"));
    let stray = "version = 1\n[project]\npath = \"p.pxc\"\nmode = \"open\"\n\
                 [[step]]\nid = \"ingest\"\nkind = \"ingest\"\n[[step]]\nid = \"match\"\nkind = \"match\"\ninputs = [\"ingest\"]\n[[step]]\nid = \"orient\"\nkind = \"orient\"\ninputs = [\"ingest\", \"match\"]\n[[step]]\nid = \"frame\"\nkind = \"model_frame\"\ninputs = [\"orient\"]\ncentre = [0, 0, 0]\n";
    assert!(parse_toml(stray, base).unwrap_err().to_string().contains("centre"));

    // The model frame by hand (pxc-gx1b): angles or a quaternion, none for the reset; a turn of
    // all zeros, two numbers, or a box field is refused.
    let turned = |fields: &str| {
        file(
            "component = 1\ncentre = [1, 2, 3]\nextents = [6, 4, 2]",
            &format!("[[step]]\nid = \"turn\"\nkind = \"model_orientation\"\n{fields}\n"),
        )
    };
    let ok = parse_toml(&turned("rotation = [0, -0.0, 12.5]"), base).unwrap();
    assert_eq!(
        ok.setup[0],
        SetupStep::ModelOrientation { id: "turn".into(), component: None, rotation: Some("0,0,12.5".into()) }
    );
    let reset = parse_toml(&turned("component = 1"), base).unwrap();
    assert_eq!(
        reset.setup[0],
        SetupStep::ModelOrientation { id: "turn".into(), component: Some(1), rotation: None }
    );
    for (bad, why) in [
        ("rotation = [0, 0, 0, 0]", "rotation"),
        ("rotation = [1, 2]", "rotation"),
        ("extents = [1, 1, 1]", "extents"),
    ] {
        let e = parse_toml(&turned(bad), base).unwrap_err().to_string();
        assert!(e.contains(why), "{bad}: {e}");
    }
}
