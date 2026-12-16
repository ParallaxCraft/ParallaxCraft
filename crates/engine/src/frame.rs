//! The C4 commands of the engine (MVP-C4 follow-up; plans/fv/sparse.md §5.5 "Work volume and
//! model frame after orientation", plans/fv/app.md §3.5 and §6.6 "Work volume editing"):
//! "set the model frame from the work volume" (a one-step job on the orientation of the head) and
//! the box by numbers (a setup edit).
//!
//! Both read the orientation of the head: the current product of C3. The MVP has no georeference,
//! position, or control observation, so the refusal of the model frame with one has no case yet;
//! it arrives with the first of them.
//!
//! The read-only query `work_volume.show` gives the front ends the box that the next C4 step
//! takes, its numbers as `work_volume.set` takes them, and the axes of the model frame.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use parallaxcraft_commands::{QueryResult, Status, UpView, VolumeNumbers, WorkVolumeView, component_frame};
use parallaxcraft_frame::{AxisSource, UpReport, volume_from_world, volume_to_world};
use parallaxcraft_jobs::{FailurePolicy, JobId};
use parallaxcraft_pipeline::info::{BOX_POINTS, C03, C04, UP};
use parallaxcraft_pipeline::stages::c04_model_frame::{
    BoxResult, HandFrame, HandFrames, MODEL_ORIENTATION_KEY, PARAM_COMPONENT, Up, UserVolume, UserVolumes,
    VolumeSource, WORK_VOLUME_KEY, component_box, component_payloads, orientation_gravity, read_state,
    seen_frame,
};
use parallaxcraft_project::revision::Revision;
use parallaxcraft_project::{OpenMode, ProjectError, Stream};
use parallaxcraft_types::{ContentHash, Similarity};

use crate::{Engine, EngineError, Execution, JobRequest};

/// Answers `work_volume.show` for the in-process client: it opens the project read-only.
pub(crate) fn answer(
    node: &str,
    execution: &Execution,
    project: &Path,
    component: Option<u32>,
) -> QueryResult {
    Engine::open(project, OpenMode::ReadOnly, node, execution.clone())
        .and_then(|engine| engine.work_volume(component))
        .unwrap_or_else(|e| {
            let status = match &e {
                EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
                EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
                _ => Status::Failed,
            };
            QueryResult::refused("work_volume.show", status, e.to_string())
        })
}

/// The boxes of the user saved in `head`, by component.
fn saved_volumes(head: &Revision) -> Result<UserVolumes, EngineError> {
    match head.block(1).and_then(|b| b.settings.get(WORK_VOLUME_KEY)) {
        Some(v) => UserVolumes::from_text(v.as_str().unwrap_or_default())
            .map_err(|e| EngineError::Refused(format!("the saved work volumes are damaged: {e}"))),
        None => Ok(UserVolumes::default()),
    }
}

/// The saved text of the frames set by hand in `head` ([`MODEL_ORIENTATION_KEY`]), if any.
fn hands_text(head: &Revision) -> Option<&str> {
    head.block(1).and_then(|b| b.settings.get(MODEL_ORIENTATION_KEY)).and_then(|v| v.as_str())
}

/// The frames set by hand saved in `head`, by component.
fn saved_hands(head: &Revision) -> Result<HandFrames, EngineError> {
    match head.block(1).and_then(|b| b.settings.get(MODEL_ORIENTATION_KEY)) {
        Some(v) => HandFrames::from_text(v.as_str().unwrap_or_default())
            .map_err(|e| EngineError::Refused(format!("the saved model frames are damaged: {e}"))),
        None => Ok(HandFrames::default()),
    }
}

/// The product kinds that a frame turned by hand makes out of date: they are seen along the axes
/// of the model frame (plans/fv/sparse.md §5.5: the plan-view orthomosaic is made again).
const SEEN_ALONG_THE_FRAME: &[&str] = &["orthomosaic"];

/// A box in the world frame of a component, as the user gives it (`BoxNumbers` of the command):
/// the centre, the full side lengths along the box axes, and the box rotation as a unit
/// quaternion `(w, x, y, z)` (identity: the box axes are the world axes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxNumbers {
    pub centre: [f64; 3],
    pub extents: [f64; 3],
    pub rotation: [f64; 4],
}

/// What the save of a box did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SavedVolume {
    /// The revision that holds the box: a new one, or the head when nothing changed.
    pub revision: ContentHash,
    /// False when the same box was saved already: no revision was made.
    pub changed: bool,
    pub component: u32,
}

/// The report of how the automatic box found up, as `work_volume.show` gives it.
fn up_view(up: &UpReport, z: AxisSource) -> UpView {
    let source = match z {
        AxisSource::Gravity => "gravity",
        AxisSource::Level => "level",
        AxisSource::Plane => "plane",
        AxisSource::Points => "points",
        AxisSource::ReferenceCamera => "reference_camera",
        AxisSource::User => "user",
    };
    UpView {
        rule: up.rule.word().into(),
        source: source.into(),
        gravity_views: up.gravity.map_or(0, |g| g.views),
        gravity_used: up.gravity.map_or(0, |g| g.used),
        gravity_median_deg: up.gravity.map(|g| g.median_deg),
        gravity_max_deg: up.gravity.map(|g| g.max_deg),
        gravity_check_deg: up.gravity.and_then(|g| g.to_check_deg),
        gravity_refused: up.gravity.is_some_and(|g| g.refused),
        level_used: up.level.map_or(0, |l| l.used),
        level_roll_median_deg: up.level.map(|l| l.median_deg),
        level_to_plane_deg: up.level.and_then(|l| l.to_plane_deg),
        plane_share: up.plane.map(|p| p.inliers as f64 / p.points.max(1) as f64),
        to_points_deg: up.to_points_deg,
    }
}

impl Engine {
    /// The current orientation product of the head, with the head revision.
    fn head_orientation(&self) -> Result<(ContentHash, ContentHash, Revision), EngineError> {
        let (head_hash, head) = self.project().current_head()?;
        let orientation =
            head.block(1).and_then(|b| b.current_product(C03.output, "block")).map(|p| p.header).ok_or_else(
                || EngineError::Refused("the block has no orientation: orient the images first".into()),
            )?;
        Ok((orientation, head_hash, head))
    }

    /// The revision `expected` in the history of the head (the head itself, or an ancestor).
    fn revision_seen(
        &self,
        expected: &ContentHash,
        head_hash: ContentHash,
        head: &Revision,
    ) -> Result<Revision, EngineError> {
        if *expected == head_hash {
            return Ok(head.clone());
        }
        let mut at = head.parent;
        loop {
            let Some(hash) = at else {
                return Err(EngineError::Refused(format!(
                    "revision {expected} is not in the history of this project"
                )));
            };
            let revision = self.project().read_revision(&hash)?;
            if hash == *expected {
                return Ok(revision);
            }
            at = revision.parent;
        }
    }

    /// The orientation product, the state of the model frame, and the frames set by hand of a
    /// revision: what decides the world frame of a component. A command that names a revision is
    /// a conflict when one of them is not the one of the head.
    fn frame_basis(revision: &Revision) -> (Option<ContentHash>, Option<ContentHash>, Option<&str>) {
        let block = revision.block(1);
        (
            block.and_then(|b| b.current_product(C03.output, "block")).map(|p| p.header),
            block.and_then(|b| b.state.get(C04.output)).map(|s| s.value),
            hands_text(revision),
        )
    }

    /// The world frame of a component of `orientation` in the head: the rotation of the model
    /// frame when it was set for that component of that orientation, else the identity (the MVP
    /// has no scale and no translation; the frame status stays what it was).
    fn world_frame(
        &self,
        head: &Revision,
        orientation: &ContentHash,
        component: u32,
    ) -> Result<Similarity, EngineError> {
        let Some(entry) = head.block(1).and_then(|b| b.state.get(C04.output)) else {
            return Ok(Similarity::identity());
        };
        let state = read_state(self.project().store(), &entry.value)
            .map_err(|e| EngineError::Refused(format!("the saved model frame is damaged: {e:?}")))?;
        if state.orientation == *orientation && state.component == component {
            // The frame set by hand, while it is saved (pxc-gx1b), else the state's.
            let seen = seen_frame(self.project().store(), &state, hands_text(head))
                .map_err(|e| EngineError::Refused(format!("the saved model frames are damaged: {e}")))?;
            seen.frame
                .apply_to(&Similarity::identity())
                .map_err(|e| EngineError::Refused(format!("the saved model frame is damaged: {e}")))
        } else {
            Ok(Similarity::identity())
        }
    }

    /// The conflict of an edit that names a revision whose frame basis is not the head's
    /// (plans/plan.md §3.4 "Edits name their revision"): the orientation or the model frame
    /// changed in between, so the numbers would mean another place.
    pub(crate) fn check_basis(
        &self,
        expected: Option<&ContentHash>,
        head_hash: ContentHash,
        head: &Revision,
        what: &str,
    ) -> Result<(), EngineError> {
        let Some(expected) = expected else { return Ok(()) };
        let seen = self.revision_seen(expected, head_hash, head)?;
        let (before, now) = (Self::frame_basis(&seen), Self::frame_basis(head));
        if before.0 != now.0 {
            return Err(EngineError::Conflict(format!(
                "the orientation changed after revision {expected}: {what} again on the new orientation"
            )));
        }
        if before.1 != now.1 || before.2 != now.2 {
            return Err(EngineError::Conflict(format!(
                "the model frame changed after revision {expected}: {what} again in the new frame"
            )));
        }
        Ok(())
    }

    /// Saves the box of a component by numbers in its world frame at revision `expected` (a
    /// setup edit; plans/fv/app.md §6.6 "Work volume editing"). The component must be in the
    /// orientation of the head. A later change of the orientation or of the model frame is a
    /// [`EngineError::Conflict`] and nothing is written. The same box saved again makes no
    /// revision. Editing the box never changes the model frame: it is the next C4 step that does.
    pub fn save_work_volume(
        &mut self,
        component: u32,
        numbers: BoxNumbers,
        expected: Option<&ContentHash>,
        op: &str,
    ) -> Result<SavedVolume, EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            let (head_hash, _) = self.project().current_revision(&replay)?;
            return Ok(SavedVolume { revision: made.unwrap_or(head_hash), changed: true, component });
        }
        let (orientation, head_hash, head) = self.head_orientation()?;
        let payloads = component_payloads(self.project().store(), &orientation)
            .map_err(|e| EngineError::Refused(format!("the orientation of the head: {e:?}")))?;
        if !payloads.iter().any(|(id, _)| *id == component) {
            let ids: Vec<String> = payloads.iter().map(|(id, _)| id.to_string()).collect();
            return Err(EngineError::Refused(format!(
                "the orientation has no component {component} (it has {})",
                if ids.is_empty() { "none".to_string() } else { ids.join(", ") }
            )));
        }
        self.check_basis(expected, head_hash, &head, "set the work volume")?;
        let world = self.world_frame(&head, &orientation, component)?;
        let volume = volume_from_world(numbers.centre, numbers.extents, numbers.rotation, &world)
            .map_err(|e| EngineError::Refused(format!("the work volume: {e}")))?;
        let saved = saved_volumes(&head)?;
        let wanted = saved.clone().with(UserVolume { component, orientation, volume });
        if wanted == saved {
            return Ok(SavedVolume { revision: head_hash, changed: false, component });
        }
        let text = wanted.to_text();
        let revision = self.setup_edit(op, |block| {
            block.settings.insert(WORK_VOLUME_KEY.into(), toml::Value::String(text));
        })?;
        Ok(SavedVolume { revision, changed: true, component })
    }

    /// Saves the model frame of a component set by hand (`model_frame.orient`, a setup edit;
    /// pxc-gx1b): `turn` (a unit quaternion w, x, y, z) turns the frame of the component's box
    /// into the frame wanted; `None` resets to the box's frame. The frame is saved absolute, in
    /// the internal frame, so it holds on every later model frame step until it is reset. It is
    /// a part of the transform to the world, kept apart from what is computed: no step runs
    /// again but those that work along the model frame (they take the setting as an input), and
    /// the current products seen along its axes become out of date. Refused when the head has no
    /// model frame for this component of its orientation; a later change of the orientation or
    /// of the model frame than `expected` is a [`EngineError::Conflict`]. Gives the component and
    /// whether a revision was made.
    pub fn save_model_orientation(
        &mut self,
        component: Option<u32>,
        turn: Option<[f64; 4]>,
        expected: Option<&ContentHash>,
        op: &str,
    ) -> Result<SavedVolume, EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            let (head_hash, _) = self.project().current_revision(&replay)?;
            return Ok(SavedVolume { revision: made.unwrap_or(head_hash), changed: true, component: 0 });
        }
        let (orientation, head_hash, head) = self.head_orientation()?;
        self.check_basis(expected, head_hash, &head, "turn the model frame")?;
        let state = match head.block(1).and_then(|b| b.state.get(C04.output)) {
            Some(entry) => Some(
                read_state(self.project().store(), &entry.value)
                    .map_err(|e| EngineError::Refused(format!("the saved model frame is damaged: {e:?}")))?,
            ),
            None => None,
        }
        .filter(|s| s.orientation == orientation && component.is_none_or(|c| c == s.component))
        .ok_or_else(|| {
            EngineError::Refused(
                "the model frame is not set for this component of the orientation: set it first (model_frame.set)"
                    .into(),
            )
        })?;
        let saved = saved_hands(&head)?;
        let wanted = match turn {
            None => saved.clone().without(state.component),
            Some([w, x, y, z]) => {
                let of_box = parallaxcraft_frame::model_frame(&state.volume)
                    .map_err(|e| EngineError::Refused(format!("the saved work volume: {e}")))?
                    .rotation();
                let turn = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(w, x, y, z));
                let q = (turn * of_box).into_inner();
                // `w` not negative: one text for one rotation.
                let sign = if q.w < 0.0 { -1.0 } else { 1.0 };
                let rotation = [q.w, q.i, q.j, q.k].map(|v| sign * v);
                saved.clone().with(HandFrame { component: state.component, orientation, rotation })
            }
        };
        if wanted == saved {
            return Ok(SavedVolume { revision: head_hash, changed: false, component: state.component });
        }
        let text = (!wanted.frames.is_empty()).then(|| wanted.to_text());
        let revision = self.setup_edit(op, |block| {
            match text {
                Some(t) => block.settings.insert(MODEL_ORIENTATION_KEY.into(), toml::Value::String(t)),
                None => block.settings.remove(MODEL_ORIENTATION_KEY),
            };
            for p in block
                .products
                .iter_mut()
                .filter(|p| p.current && SEEN_ALONG_THE_FRAME.contains(&p.kind.as_str()))
            {
                p.out_of_date = Some("the model frame was turned: it is seen along the old axes".into());
            }
        })?;
        Ok(SavedVolume { revision, changed: true, component: state.component })
    }

    /// The work volume of a component of the orientation of the head (`work_volume.show`):
    /// the named component, else the one with the most cameras.
    pub fn work_volume(&self, component: Option<u32>) -> Result<QueryResult, EngineError> {
        let (orientation, head_hash, head) = self.head_orientation()?;
        let store = self.project().store();
        let damaged = |e: String| EngineError::Project(ProjectError::Damaged(e));
        let payloads = component_payloads(store, &orientation)
            .map_err(|e| damaged(format!("the orientation of the head: {e:?}")))?;
        let component = match component {
            Some(c) => c,
            None => {
                let all = crate::orientation_view::components(store, &orientation).map_err(damaged)?;
                crate::orientation_view::shown(&all)
                    .map(|c| c.id.0)
                    .ok_or_else(|| EngineError::Refused("the orientation has no component".into()))?
            }
        };
        let ids: Vec<u32> = payloads.iter().map(|(id, _)| *id).collect();
        let Some((_, payload)) = payloads.iter().find(|(id, _)| *id == component) else {
            return Err(EngineError::Refused(format!(
                "the orientation has no component {component} (it has {ids:?})"
            )));
        };
        let user = saved_volumes(&head)?;
        // The state of the last C4 step for this component; its setting is the one shown.
        let state = match head.block(1).and_then(|b| b.state.get(C04.output)) {
            Some(entry) => Some(
                read_state(store, &entry.value)
                    .map_err(|e| damaged(format!("the saved model frame: {e:?}")))?,
            )
            .filter(|s| s.orientation == orientation && s.component == component),
            None => None,
        };
        let held = state.as_ref().map(|s| s.box_points).unwrap_or_default();
        let bases = match state.as_ref().is_some_and(|s| s.axes_new) {
            true => vec![],
            false => parallaxcraft_pipeline::stages::c04_model_frame::base_chain(store, &orientation)
                .map_err(|e| damaged(format!("the base of the orientation of the head: {e:?}")))?,
        };
        let rule = state.as_ref().map(|s| s.up).unwrap_or_default();
        let gravity = orientation_gravity(store, &orientation, rule)
            .map_err(|e| damaged(format!("the photos of the orientation of the head: {e:?}")))?;
        let up = Up { rule, gravity: &gravity };
        let found = component_box(store, component, payload, &user, Some(orientation), held, &up, &bases)
            .map_err(|e| damaged(format!("the work volume of component {component}: {e:?}")))?;
        let world = self.world_frame(&head, &orientation, component)?;
        let mut view = WorkVolumeView {
            frame: component_frame(&orientation.to_hex(), component),
            components: ids,
            volume: None,
            no_box: None,
            by_numbers: false,
            box_points: held.word().into(),
            points: 0,
            points_outside: 0,
            user_box_stale: found.user_box_stale,
            model_axes: None,
            frame_of_other_box: false,
            up: None,
            frame_by_hand: false,
            hand_frame_stale: false,
            box_axes: None,
        };
        let mut taken = None;
        match found.result {
            BoxResult::Box { volume, source, points, points_outside } => {
                let (world_centre, world_extents, world_rotation) = volume_to_world(&volume, &world);
                view.by_numbers = source == VolumeSource::ByNumbers;
                view.up = volume.report.up.map(|u| up_view(&u, volume.report.z));
                (view.points, view.points_outside) = (points, points_outside);
                view.volume = Some(VolumeNumbers {
                    centre: volume.centre,
                    axes: volume.axes,
                    half_extents: volume.half_extents,
                    world_centre,
                    world_extents,
                    world_rotation,
                    world_scale: world.scale(),
                    world_frame_rotation: {
                        let q = world.rotation().into_inner();
                        [q.w, q.i, q.j, q.k]
                    },
                    world_translation: {
                        let t = world.translation();
                        [t[0], t[1], t[2]]
                    },
                });
                taken = Some(volume);
            }
            BoxResult::NoBox { why } => view.no_box = Some(why.to_string()),
        }
        if let Some(state) = state {
            let seen = seen_frame(store, &state, hands_text(&head))
                .map_err(|e| damaged(format!("the saved model frames: {e}")))?;
            view.model_axes = Some(seen.frame.axes());
            (view.frame_by_hand, view.hand_frame_stale) = (seen.by_hand, seen.stale);
            view.box_axes = Some(state.frame.axes());
            view.frame_of_other_box = taken.is_some_and(|b| {
                b.centre != state.volume.centre
                    || b.axes != state.volume.axes
                    || b.half_extents != state.volume.half_extents
            });
        }
        let mut r = QueryResult::new("work_volume.show", Status::Ok);
        r.component = Some(component);
        r.revision = Some(head_hash.to_hex());
        r.work_volume = Some(Box::new(view));
        Ok(r)
    }

    /// Runs the C4 step alone on the orientation of the head (`model_frame.set`): a job with
    /// one step that sets the model frame from the box of the component (the saved box of the
    /// user for this orientation, else the automatic one). `component` is needed when the
    /// orientation has more than one. `expected` is the revision the caller saw: a head with
    /// another orientation is a [`EngineError::Conflict`]. `box_points` is the step setting
    /// [`BOX_POINTS`] (absent: its default), `up` the step setting [`UP`]. Refused when the
    /// block has no orientation.
    #[allow(clippy::too_many_arguments)]
    pub fn set_model_frame(
        &mut self,
        request_id: &str,
        component: Option<u32>,
        box_points: Option<String>,
        up: Option<String>,
        expected: Option<&ContentHash>,
        cancel: &AtomicBool,
    ) -> Result<JobId, EngineError> {
        self.writable()?;
        let (orientation, head_hash, head) = self.head_orientation()?;
        // A retry of a request that has its job is not checked again: the job is the answer.
        if let (Some(expected), None) = (expected, self.coord.job_of_request(request_id)) {
            let seen = self.revision_seen(expected, head_hash, &head)?;
            if Self::frame_basis(&seen).0 != Some(orientation) {
                return Err(EngineError::Conflict(format!(
                    "the orientation changed after revision {expected}: set the model frame again on the new orientation"
                )));
            }
        }
        let params: BTreeMap<String, String> = component
            .map(|c| (PARAM_COMPONENT.to_string(), c.to_string()))
            .into_iter()
            .chain(box_points.map(|word| (BOX_POINTS.to_string(), word)))
            .chain(up.map(|word| (UP.to_string(), word)))
            .collect();
        let step = parallaxcraft_pipeline::workflow::JobStep {
            id: "model_frame".into(),
            stage: C04.id.into(),
            enabled: true,
            inputs: BTreeMap::new(),
            params: C04.checked_params(params).map_err(EngineError::Refused)?,
            output: None,
        };
        let request = JobRequest {
            request_id: request_id.into(),
            steps: vec![step],
            pinned: BTreeMap::from([(C03.id.to_string(), orientation)]),
        };
        let job = self.start_job(&request, FailurePolicy::Stop)?;
        self.run_job(job, cancel)?;
        Ok(job)
    }
}
