//! C4 model frame (MVP-C4; plans/fv/sparse.md §5.5 "Work volume and model frame after
//! orientation"; plans/fv/jobs.md §4.4 row "Work volume and model frame", §4.6 "A state
//! result"). A job step with a state result: later stages of the job read the bound result,
//! never the state of the head. The method is in `parallaxcraft-frame` (layer 2); this module
//! has the task contracts and the plug-in places.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c04.box` | one CPU task, every published converged component | required | one payload of the orientation product per component | per component a box in the internal frame, or none with the reason ([`Boxes`]) |
//! | `c04.frame` | one CPU task, the named component | required | the output of `c04.box` | [`FrameOutcome`]: the model frame, or a typed unsuccessful result |
//!
//! The box follows every orientation: it is the first task of the C4 step, so a step that is
//! run reads the box of the orientation that the job pinned (open point of MVP-C4: the plan
//! says both "when orientation ends" and "in the C4 stage"; here the command is the C4 step).
//!
//! References (plans/fv/platform.md §3.4): the state needs the orientation it belongs to (its
//! readers read the component through it).
//!
//! # The result
//!
//! The state result `model_frame` ([`ModelFrameState`]) names its orientation (the product it was
//! made from) and its component, so that "never set" and "set" are different states and dense
//! processing finds which orientation the frame belongs to (plans/fv/dense.md §5.14a). It holds
//! the absolute rotation `Qᵀ` and the box; it is never a turn added to the current rotation, so a
//! second run gives the same frame, and the stored box does not change. The report says "set by
//! the user, not estimated"; the frame status does not change.
//!
//! A result with no frame is typed and gives `no_valid_solution` with a code: `no_box` (the
//! component has no box, with the reason), `unknown_component`, `no_component`. With several
//! components and none named (the default, `component = largest`) the frame is that of the
//! largest one (most oriented photos, the lowest id on a tie) and the state lists the others with
//! their photos ([`ModelFrameState::others`]): they are reported, not a stop. It never returns an older box or frame.
//!
//! # The input from C3
//!
//! The orientation product has, for each published converged component, a payload with the role
//! `component:<local id>` and the container kind [`COMPONENT_KIND`]
//! ([`parallaxcraft_artifact::orientation::Component`]). [`read_component`] (the one place that
//! knows this layout) takes from it what the methods need: the accepted points in the internal
//! frame of the component by track id, one pose per oriented image by image id, and the index
//! of the reference camera ([`OrientedComponent`]); for the depth stage (C5) also the image of
//! each pose, the calibration of each sensor, and the observing images of each point.
//!
//! # A box by numbers
//!
//! The user can give the box of a component by numbers (plans/fv/app.md §6.6 "Work volume
//! editing"): a setup edit saves it as the setting [`WORK_VOLUME_KEY`], one box in the internal
//! frame for each component, with the orientation product it was set on ([`UserVolumes`]). The
//! step reads the saved boxes from the pinned revision like any setting, so a changed box is a
//! changed step input. `c04.box` takes the saved box of a component in place of the automatic one
//! when it was set on the orientation that the step reads. A box that was set on another
//! orientation is not kept (the MVP has no known frame change that could carry it over): the
//! automatic box is used and the state result says that the box must be placed again
//! ([`ModelFrameState::user_box_stale`]).
//!
//! # A frame by hand
//!
//! The user can also set the model frame of a component by hand (pxc-gx1b): a setup edit saves
//! its rotation as the setting [`MODEL_ORIENTATION_KEY`], for the orientation product it was set
//! on ([`HandFrames`]). It is a part of the transform to the world, kept apart from what is
//! computed (plans/fv/sparse.md §5.7): this step never reads it, and its state stays the frame of
//! the box, so the steps that bind the state (the depth maps and all after them) see no change
//! and compute nothing again. The frame the world sees is the one set by hand, while it is saved,
//! else the state's ([`seen_frame`]); the steps that work along the model frame (the
//! orthomosaic, the exports) take the setting as a step input and the frame as a task parameter
//! ([`HAND_FRAME_PARAM`]). A continued component takes the frame set on its base (the internal
//! frame is the base's); one set on another orientation is not used, and [`SeenFrame::stale`]
//! says so.
//!
//! # Step parameters
//!
//! - `component` (a local component id of the orientation), needed only when the orientation has
//!   more than one component;
//! - [`BOX_POINTS`]: the points that the automatic box holds, `most` (the default: a few far
//!   points do not stretch it) or `all`. The state says how many points lie outside the box
//!   ([`ModelFrameState::points_outside`]), so that a user sees that something was left out.
//! - [`UP`]: where up comes from (`parallaxcraft-frame`, "Up"): `gravity` (the default) takes the
//!   direction of gravity that the photos stored (C1 records it per image), else the up of the
//!   cameras held level (the shown right-hand axis of each photo, from its Exif orientation, lies
//!   across gravity; pxc-lu0g), else the ground plane of the points, else their axis of least
//!   spread; `level` starts at the level cameras; `plane` starts at the ground plane; `points` is
//!   the rule before gravity. The photos are those of the image list that the
//!   orientation names as its input ([`orientation_gravity`]): the step binds no read of its own
//!   for them, so a pipeline file needs no change. The report of the box says which source set
//!   up, the spread of the gravity directions, the cameras' roll, and the angle to the up of the
//!   points rule.
//! - [`AXES`]: the box axes of a component that a continued orientation kept from its base
//!   (plans/fv/sparse.md §5.5 "Work volume and model frame"; its frame is the base's): `kept`
//!   (the default) takes the axes of the base component's box and new extents from the points,
//!   so the model frame does not turn; `new` finds the axes from the points again. A box that the
//!   user set on the base component stays. The base orientations are inputs of `c04.box`
//!   ([`base_chain`]).
//!
//! The values of the method (shares, tolerances) are versioned kernel constants of
//! `parallaxcraft-frame`, not settings (plans/fv/sparse.md §5 intro).

use std::collections::BTreeMap;

use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_frame::{
    AxisReport, AxisSource, BoxPoints, FrameError, ModelFrame, NoBox, PhotoUp, UpRule, WorkVolume,
};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use parallaxcraft_types::{ContentHash, ContentRef, ImageId, LocalId, Pose, Resources, SensorId};
use serde::{Deserialize, Serialize};

use crate::info::{AXES, AXES_NEW, BOX_POINTS, C04 as INFO, UP};
use crate::sizing::Room;
use crate::stage::{
    Assembled, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage, get_json,
    put_json,
};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The container kind of the payload of one component in the orientation product, and the
/// role prefix of those payloads (`component:<local id>`).
pub use parallaxcraft_artifact::orientation::{COMPONENT_KIND, COMPONENT_ROLE};
/// The step parameter that names the component: a local id, or `largest` (the default).
pub const PARAM_COMPONENT: &str = "component";
/// The word of [`PARAM_COMPONENT`] for the largest component.
pub const LARGEST: &str = "largest";
/// The saved setting of the frames that the user set by hand, and the key of the stage input of
/// the steps that work along the model frame.
pub use parallaxcraft_types::MODEL_ORIENTATION_KEY;
/// The saved setting of the boxes that the user gave by numbers, and the key of the stage input.
pub use parallaxcraft_types::WORK_VOLUME_KEY;
/// The task parameter of the rotation `Qᵀ` (w,x,y,z) of a frame set by hand, given by the plan
/// of a step that works along the model frame ([`hand_param`]); absent: the frame of the state.
pub const HAND_FRAME_PARAM: &str = "model_frame.by_hand";

const BOXES_KIND: &str = "c04.boxes";
const FRAME_KIND: &str = "c04.model_frame";

/// One oriented component, as C3 publishes it: the data that the method needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrientedComponent {
    /// The accepted sparse points in the internal frame, in a fixed order (by track id).
    pub points: Vec<[f64; 3]>,
    /// The pose (scene to camera) of each oriented image, in a fixed order (by image id).
    pub poses: Vec<Pose>,
    /// The index in `poses` of the reference camera (plans/fv/sparse.md §5.6).
    pub reference: u32,
    /// The image of each pose, in the order of `poses`. Read by the depth stage (C5); C4 does
    /// not need it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageId>,
    /// The component's own calibration of each sensor of its images (plans/fv/sparse.md §5.5
    /// "One calibration per sensor"), by sensor id. Read by C5.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibrations: Vec<SensorCalibration>,
    /// For each point, in the order of `points`: the indices in `poses` of the images with an
    /// accepted observation of it. Read by C5 (neighbour views and depth range).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observers: Vec<Vec<u32>>,
    /// The principal-point offset of each pose's image from its sensor's cx, cy, in the order
    /// of `poses` (C3 `principal_point` = `photo`); empty when every image has its sensor's.
    /// Read by C5 and C10 ([`OrientedComponent::terms`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub principal: Vec<[f64; 2]>,
    /// The focal-length offset of each pose's image from its sensor's f, in the order of
    /// `poses` (C3 `focal_length` = `photo`); empty when every image has its sensor's. Read by
    /// C5 and C10 ([`OrientedComponent::terms`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub focal: Vec<f64>,
}

impl OrientedComponent {
    /// The terms of the image of pose `k`: its sensor's calibration with its own principal
    /// point and focal length.
    pub fn terms(&self, k: usize, sensor: &FrameTerms) -> FrameTerms {
        let mut t = *sensor;
        if let Some(d) = self.principal.get(k) {
            t.cx += d[0];
            t.cy += d[1];
        }
        if let Some(d) = self.focal.get(k) {
            t.f += d;
        }
        t
    }
}

/// The calibration of one sensor in an oriented component.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorCalibration {
    pub sensor: SensorId,
    /// The camera model of the terms (absent when frame).
    #[serde(default, skip_serializing_if = "CameraModelKind::is_frame")]
    pub model: CameraModelKind,

    /// The 13 terms of the frame model at the stored pixel grid of the sensor's images.
    pub terms: FrameTerms,
}

/// Where the box of a component came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolumeSource {
    /// The method of `parallaxcraft-frame`, from the points and the cameras.
    #[default]
    Automatic,
    /// The user gave it by numbers ([`UserVolumes`]).
    ByNumbers,
}

fn is_automatic(source: &VolumeSource) -> bool {
    *source == VolumeSource::Automatic
}

/// One box that the user gave by numbers: in the internal frame of the component, for the
/// orientation product that it was set on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserVolume {
    pub component: u32,
    pub orientation: ContentHash,
    pub volume: WorkVolume,
}

/// The boxes of [`WORK_VOLUME_KEY`]: one for each component, by component id. The text form is
/// canonical (sorted, compact JSON), so that equal boxes are one stage input.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserVolumes {
    pub volumes: Vec<UserVolume>,
}

impl UserVolumes {
    /// Reads the saved text; a text that is not boxes, or a box that is not valid, or two boxes
    /// of one component, is an error (the revision is damaged), never "no box".
    pub fn from_text(text: &str) -> Result<Self, String> {
        let v: Self = serde_json::from_str(text).map_err(|e| format!("{WORK_VOLUME_KEY}: {e}"))?;
        let mut last = None;
        for u in &v.volumes {
            u.volume.validate().map_err(|e| format!("{WORK_VOLUME_KEY}: component {}: {e}", u.component))?;
            if last.is_some_and(|l| l >= u.component) {
                return Err(format!("{WORK_VOLUME_KEY}: the components are not sorted and distinct"));
            }
            last = Some(u.component);
        }
        Ok(v)
    }

    /// The canonical text.
    pub fn to_text(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The boxes with `volume` in place of the box of its component.
    pub fn with(mut self, volume: UserVolume) -> Self {
        self.volumes.retain(|u| u.component != volume.component);
        self.volumes.push(volume);
        self.volumes.sort_by_key(|u| u.component);
        self
    }

    pub fn get(&self, component: u32) -> Option<&UserVolume> {
        self.volumes.iter().find(|u| u.component == component)
    }
}

/// A model frame that the user set by hand for one component: the rotation `Qᵀ` (w, x, y, z;
/// `X_model = Qᵀ X_internal`), for the orientation product it was set on.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandFrame {
    pub component: u32,
    pub orientation: ContentHash,
    pub rotation: [f64; 4],
}

/// The frames of [`MODEL_ORIENTATION_KEY`]: one for each component, by component id, in
/// canonical text as [`UserVolumes`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandFrames {
    pub frames: Vec<HandFrame>,
}

impl HandFrames {
    /// Reads the saved text; a text that is not frames, a rotation that is not a unit quaternion,
    /// or two frames of one component is an error (the revision is damaged), never "no frame".
    pub fn from_text(text: &str) -> Result<Self, String> {
        let v: Self = serde_json::from_str(text).map_err(|e| format!("{MODEL_ORIENTATION_KEY}: {e}"))?;
        let mut last = None;
        for f in &v.frames {
            let length = f.rotation.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !(length.is_finite() && (length - 1.0).abs() < 1e-9) {
                return Err(format!(
                    "{MODEL_ORIENTATION_KEY}: component {}: not a unit rotation",
                    f.component
                ));
            }
            if last.is_some_and(|l| l >= f.component) {
                return Err(format!("{MODEL_ORIENTATION_KEY}: the components are not sorted and distinct"));
            }
            last = Some(f.component);
        }
        Ok(v)
    }

    /// The canonical text.
    pub fn to_text(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The frames with `frame` in place of the frame of its component.
    pub fn with(self, frame: HandFrame) -> Self {
        let mut out = self.without(frame.component);
        out.frames.push(frame);
        out.frames.sort_by_key(|f| f.component);
        out
    }

    /// The frames with none for `component`.
    pub fn without(mut self, component: u32) -> Self {
        self.frames.retain(|f| f.component != component);
        self
    }

    pub fn get(&self, component: u32) -> Option<&HandFrame> {
        self.frames.iter().find(|f| f.component == component)
    }
}

/// What `c04.box` found for one component.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
// One for each component, held for the length of a step: the size of the box's report (with
// how up was found) is no cost worth a box.
#[allow(clippy::large_enum_variant)]
pub enum BoxResult {
    Box {
        volume: WorkVolume,
        #[serde(default, skip_serializing_if = "is_automatic")]
        source: VolumeSource,
        /// The accepted points of the component.
        points: u64,
        /// Those of them that lie outside the box.
        points_outside: u64,
    },
    NoBox {
        why: NoBox,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentBox {
    pub component: u32,
    /// The images of the oriented photos of the component, by pose order (what "largest" counts
    /// and what the state lists for a component that was left out).
    pub images: Vec<ImageId>,
    #[serde(flatten)]
    pub result: BoxResult,
    /// A box that the user gave was saved for another orientation and was not used.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub user_box_stale: bool,
    /// The frame pair of a component that a continued orientation kept from its base
    /// ([`ModelFrameState::kept_frame`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_frame: Option<ContentRef>,
}

/// The output of `c04.box`: one entry for each component, by component id.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Boxes {
    /// The points that an automatic box holds (the step setting).
    pub box_points: BoxPoints,
    /// The step setting [`AXES`] is `new`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub axes_new: bool,
    /// Where up comes from (the step setting [`UP`]).
    #[serde(default)]
    pub up: UpRule,
    pub components: Vec<ComponentBox>,
}

/// How the frame was made: by a command or a workflow step, not estimated from measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameOrigin {
    SetByUser,
}

/// A component of the orientation that the frame is not made for, with its photos.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OtherComponent {
    pub component: u32,
    pub images: Vec<ImageId>,
}

/// The state result of C4.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFrameState {
    /// The orientation product that this frame belongs to.
    pub orientation: ContentHash,
    /// The component of that orientation (a local id).
    pub component: u32,
    /// The box that gave the frame (it is not changed by setting the frame).
    pub volume: WorkVolume,
    /// Whether the box is the automatic one or the user's.
    #[serde(default, skip_serializing_if = "is_automatic")]
    pub volume_source: VolumeSource,
    /// The points that an automatic box holds: the setting of the step.
    pub box_points: BoxPoints,
    /// The step setting [`AXES`] is `new`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub axes_new: bool,
    /// Where up comes from: the setting of the step (what found it is in the box's report).
    #[serde(default)]
    pub up: UpRule,
    /// The accepted points of the component.
    pub points: u64,
    /// Those of them that lie outside the box: what the dense steps leave out.
    pub points_outside: u64,
    /// The other components of the orientation and their photos: left out of this frame, and
    /// of what is made from it, when the step did not name a component.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<OtherComponent>,
    /// The user gave a box for this component on another orientation: it was not used, and the
    /// user must place it again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub user_box_stale: bool,
    /// The frame reference pair of a component that a continued orientation under `base` =
    /// `keep` kept from its base: its internal frame is the base component's, bit for bit
    /// ([`parallaxcraft_artifact::orientation::ContinuedComponent::frame`]). Written only then,
    /// so every other state keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept_frame: Option<ContentRef>,
    pub frame: ModelFrame,
    /// "Set by the user, not estimated"; the frame status does not change.
    pub origin: FrameOrigin,
    /// The version of the method.
    pub kernel_version: u32,
}

impl ModelFrameState {
    /// The frame reference pair of the component's internal frame (plans/fv/platform.md §3.4):
    /// the bound orientation and the component, or for a component that a continued
    /// orientation kept, its base's pair. Every product made in this frame names it, and a
    /// stage that combines geometry compares it.
    pub fn frame_ref(&self) -> ContentRef {
        self.kept_frame.unwrap_or(ContentRef { payload: self.orientation, local: LocalId(self.component) })
    }
}

/// The output of `c04.frame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum FrameOutcome {
    Set(Box<ModelFrameState>),
    NoBox { component: u32, why: NoBox },
    UnknownComponent { component: u32 },
    NoComponent,
}

impl FrameOutcome {
    /// The code and detail of a result with no frame.
    fn no_valid_solution(&self) -> Option<String> {
        Some(match self {
            FrameOutcome::Set(_) => return None,
            FrameOutcome::NoBox { component, why } => format!("no_box: component {component}: {why}"),
            FrameOutcome::UnknownComponent { component } => {
                format!("unknown_component: the orientation has no component {component}")
            }
            FrameOutcome::NoComponent => "no_component: the orientation has no component".into(),
        })
    }
}

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

/// Reads the payload of one component (the one place that knows its layout).
pub fn read_component(
    store: &dyn ArtifactStore,
    payload: &ContentHash,
) -> Result<OrientedComponent, TaskFailure> {
    oriented_of(get_json(store, payload, COMPONENT_KIND)?, payload)
}

/// The component payload `c` (stored as `payload`) as C4 and C5 read it ([`read_component`]),
/// for a reader that also needs its record of a continued orientation.
pub(crate) fn oriented_of(
    c: parallaxcraft_artifact::orientation::Component,
    payload: &ContentHash,
) -> Result<OrientedComponent, TaskFailure> {
    let reference = c
        .cameras
        .iter()
        .position(|k| k.image == c.reference)
        .ok_or_else(|| wrong_input(format!("{payload}: the reference image is not a camera")))?;
    let index: BTreeMap<ImageId, u32> =
        c.cameras.iter().enumerate().map(|(i, k)| (k.image, i as u32)).collect();
    let observers = c
        .points
        .iter()
        .map(|p| {
            p.support.iter().map(|i| index.get(i).copied()).collect::<Option<Vec<u32>>>().ok_or_else(|| {
                wrong_input(format!("{payload}: track {} has support outside the component", p.track))
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(OrientedComponent {
        points: c.points.iter().map(|p| p.x).collect(),
        poses: c.cameras.iter().map(|k| k.pose).collect(),
        reference: reference as u32,
        images: c.cameras.iter().map(|k| k.image).collect(),
        calibrations: c
            .calibrations
            .iter()
            .map(|s| SensorCalibration { sensor: s.sensor, model: s.model, terms: s.terms })
            .collect(),
        observers,
        principal: if c.cameras.iter().all(|k| k.principal == [0.0, 0.0]) {
            vec![]
        } else {
            c.cameras.iter().map(|k| k.principal).collect()
        },
        focal: if c.cameras.iter().all(|k| k.focal == 0.0) {
            vec![]
        } else {
            c.cameras.iter().map(|k| k.focal).collect()
        },
    })
}

/// The base orientations of an orientation product, nearest first: the input of role `base` of
/// a continued orientation, then that one's, and so on.
pub fn base_chain(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
) -> Result<Vec<ContentHash>, StageError> {
    let mut out: Vec<ContentHash> = Vec::new();
    let mut at = *orientation;
    loop {
        let bytes = store.get(&at, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
        let content = ProductContent::decode(&at, &bytes)
            .map_err(|e| StageError::Invalid(format!("the orientation product {at}: {e}")))?;
        match content.inputs.iter().find(|r| r.role == super::c03_orient::continued::BASE_ROLE) {
            Some(r) if r.hash != *orientation && !out.contains(&r.hash) => {
                out.push(r.hash);
                at = r.hash;
            }
            _ => return Ok(out),
        }
    }
}

/// What each photo says about up (the direction of gravity that it stored, and the axes of the
/// photo as it is shown), in its camera frame, by image id.
pub type Gravities = BTreeMap<ImageId, PhotoUp>;

/// The role of the image list among the inputs of an orientation product.
const IMAGES_ROLE: &str = "c01";
/// The box task's parameter that says its last input is the image list.
const GRAVITY_PARAM: &str = "gravity";

/// The image list that an orientation product names as its input (the read key of C1), if any.
pub fn orientation_images(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
) -> Result<Option<ContentHash>, StageError> {
    let bytes = store.get(orientation, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(orientation, &bytes)
        .map_err(|e| StageError::Invalid(format!("the orientation product {orientation}: {e}")))?;
    Ok(content.inputs.iter().find(|r| r.role == IMAGES_ROLE).map(|r| r.hash))
}

/// What the photos of an image list say about up ([`Gravities`]). The stored gravity is left out
/// for the rule `level`, which does not read it.
pub fn gravities(
    store: &dyn ArtifactStore,
    images: &ContentHash,
    rule: UpRule,
) -> Result<Gravities, TaskFailure> {
    let inventory = super::c01_ingest::read_inventory(store, images)?;
    Ok(inventory
        .images
        .iter()
        .map(|i| {
            let m = &i.content.metadata;
            let gravity = m.gravity.filter(|_| rule == UpRule::Gravity).map(|g| g.down);
            (i.id, PhotoUp { gravity, right: m.orientation.shown_right(), down: m.orientation.shown_down() })
        })
        .collect())
}

/// What the photos that an orientation was made from say about up: empty when it names no image
/// list (a stage snapshot) or the rule reads no photo (`plane`, `points`).
pub fn orientation_gravity(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
    rule: UpRule,
) -> Result<Gravities, TaskFailure> {
    if !reads_photos(rule) {
        return Ok(Gravities::new());
    }
    match orientation_images(store, orientation).map_err(|e| wrong_input(format!("{e:?}")))? {
        Some(images) => gravities(store, &images, rule),
        None => Ok(Gravities::new()),
    }
}

/// Whether the rule of up reads the photos (their gravity or their orientation).
pub fn reads_photos(rule: UpRule) -> bool {
    matches!(rule, UpRule::Gravity | UpRule::Level)
}

/// The components of an orientation product: `(local id, payload)`, by id.
pub fn component_payloads(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
) -> Result<Vec<(u32, ContentHash)>, StageError> {
    let bytes = store.get(orientation, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(orientation, &bytes)
        .map_err(|e| StageError::Invalid(format!("the orientation product {orientation}: {e}")))?;
    let mut out = BTreeMap::new();
    for p in &content.payloads {
        let Some(id) = p.role.strip_prefix(COMPONENT_ROLE) else { continue };
        let id: u32 = id
            .parse()
            .map_err(|_| StageError::Invalid(format!("the payload role {:?} has no component id", p.role)))?;
        if out.insert(id, p.hash).is_some() {
            return Err(StageError::Invalid(format!("the orientation names component {id} twice")));
        }
    }
    Ok(out.into_iter().collect())
}

/// The parameter of the box task: its memory in bytes, from the plan ([`box_memory`]).
const PARAM_MEMORY: &str = "memory";

/// The memory of the box task for a tie point of the component it reads: the point's JSON text
/// with its support lists, the decoded point, its position and observers, and the box's tests.
const BOX_POINT_BYTES: u64 = 1024;

/// The memory of the box task of an orientation of `tie_points` tie points: the runner's base
/// ([`Resources::TASK_DEFAULT`], what it declared alone before) and at most every point read at
/// once, as the largest component.
fn box_memory(tie_points: u64) -> u64 {
    Resources::TASK_DEFAULT.memory + tie_points * BOX_POINT_BYTES
}

/// The tie points of an orientation product, from its usable counts.
fn tie_points_of(store: &dyn ArtifactStore, orientation: &ContentHash) -> Result<u64, StageError> {
    let bytes = store.get(orientation, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(orientation, &bytes)
        .map_err(|e| StageError::Invalid(format!("the orientation product {orientation}: {e}")))?;
    Ok(content.usable.get("tie_points").and_then(|n| n.parse().ok()).unwrap_or(0))
}

#[derive(Debug)]
struct BoxTask;
#[derive(Debug)]
struct FrameTask;

static BOX: BoxTask = BoxTask;
static FRAME: FrameTask = FrameTask;
static KINDS: [&dyn TaskKind; 2] = [&BOX, &FRAME];

impl TaskKind for BoxTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c04.box",
            version: BOX_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    /// From the tie points of the orientation ([`box_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    /// The task has no `box_points` or `up` parameter when the step does not set it.
    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        let mut values = super::method_values(&[(BOX_POINTS, &BoxPoints::default())]);
        values.insert(UP.to_string(), UpRule::default().word().to_string());
        values
    }

    /// One payload for each component, then the base orientations ([`base_chain`]), then the
    /// image list when the parameter [`GRAVITY_PARAM`] says so.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let rule = match input.params.get(UP) {
            Some(word) => UpRule::from_word(word)
                .ok_or_else(|| wrong_input(format!("{UP}: {word:?} is not one of its words")))?,
            None => UpRule::default(),
        };
        let (gravity, inputs) = match input.params.contains_key(GRAVITY_PARAM) {
            true => match input.inputs.split_last() {
                Some((images, rest)) => (gravities(env.store(), images, rule)?, rest),
                None => return Err(wrong_input("no image list")),
            },
            false => (Gravities::new(), input.inputs.as_slice()),
        };
        if input.items.len() > inputs.len() {
            return Err(wrong_input("one payload for each component"));
        }
        let (payloads, bases) = inputs.split_at(input.items.len());
        let held = match input.params.get(BOX_POINTS) {
            Some(word) => BoxPoints::from_word(word)
                .ok_or_else(|| wrong_input(format!("{BOX_POINTS}: {word:?} is not one of its words")))?,
            None => BoxPoints::default(),
        };
        let up = Up { rule, gravity: &gravity };
        let axes_new = input.params.get(AXES).is_some_and(|w| w == AXES_NEW);
        let bases = if axes_new { &[][..] } else { bases };
        let mut boxes = Boxes { box_points: held, axes_new, up: up.rule, components: vec![] };
        let user = match input.params.get(WORK_VOLUME_KEY) {
            Some(text) => UserVolumes::from_text(text).map_err(wrong_input)?,
            None => UserVolumes::default(),
        };
        let orientation = input.params.get("orientation").and_then(|h| h.parse::<ContentHash>().ok());
        for (item, payload) in input.items.iter().zip(payloads) {
            env.check_cancel()?;
            let component: u32 =
                item.parse().map_err(|_| wrong_input(format!("{item:?} is not a component id")))?;
            boxes.components.push(component_box(
                env.store(),
                component,
                payload,
                &user,
                orientation,
                held,
                &up,
                bases,
            )?);
        }
        boxes.components.sort_by_key(|c| c.component);
        // A kept frame pair names its base product, for provenance.
        let names =
            Names::provenance(boxes.components.iter().filter_map(|c| c.kept_frame).map(|f| f.payload));
        put_json(env.store(), env.scope(), BOXES_KIND, &boxes, &names)
    }
}

/// The rule of up and the gravity of the photos, for the automatic box.
#[derive(Clone, Copy, Debug)]
pub struct Up<'a> {
    pub rule: UpRule,
    pub gravity: &'a Gravities,
}

/// What the photos of a component say about up, in the order of its poses.
fn camera_gravity(c: &OrientedComponent, gravity: &Gravities) -> Vec<Option<PhotoUp>> {
    c.images.iter().map(|id| gravity.get(id).copied()).collect()
}

/// The box of one component of `orientation`, whose payload is `payload`: the saved box of the
/// user for this orientation, else the automatic one, which holds the points that `held` names.
/// A component that a continued orientation kept from its base (with `bases`, the base
/// orientations of [`base_chain`]; empty for [`AXES`] = `new`) keeps the user's box of its base
/// component, else takes the axes of the base component's automatic box. The step and the query
/// that shows the box (`work_volume.show`) both use it, so the box shown is the box the step
/// takes.
#[allow(clippy::too_many_arguments)]
pub fn component_box(
    store: &dyn ArtifactStore,
    component: u32,
    payload: &ContentHash,
    user: &UserVolumes,
    orientation: Option<ContentHash>,
    held: BoxPoints,
    up: &Up<'_>,
    bases: &[ContentHash],
) -> Result<ComponentBox, TaskFailure> {
    let given = user.get(component);
    let full: parallaxcraft_artifact::orientation::Component = get_json(store, payload, COMPONENT_KIND)?;
    let base_component = full.continued.as_ref().map(|k| k.base_component.0);
    let kept_frame = full.continued.as_ref().map(|k| k.frame);
    let c = oriented_of(full, payload)?;
    let boxed = |volume: WorkVolume, source| BoxResult::Box {
        volume,
        source,
        points: c.points.len() as u64,
        points_outside: volume.points_outside(&c.points),
    };
    if let Some(u) = given.filter(|u| Some(u.orientation) == orientation) {
        return Ok(ComponentBox {
            component,
            images: c.images.clone(),
            result: boxed(u.volume, VolumeSource::ByNumbers),
            user_box_stale: false,
            kept_frame,
        });
    }
    let base = match base_component {
        Some(b) => base_box(store, bases, b, user, held, up)?,
        None => None,
    };
    if let Some((volume, true)) = base {
        return Ok(ComponentBox {
            component,
            images: c.images.clone(),
            result: boxed(volume, VolumeSource::ByNumbers),
            user_box_stale: false,
            kept_frame,
        });
    }
    let result = match base {
        Some((kept, _)) => {
            Some(parallaxcraft_frame::work_volume_on_axes(&c.points, kept.axes, kept.report, held))
        }
        None => parallaxcraft_frame::oriented_work_volume(
            &c.points,
            &c.poses,
            &camera_gravity(&c, up.gravity),
            c.reference as usize,
            held,
            up.rule,
        ),
    }
    .ok_or_else(|| wrong_input(format!("component {component}: the reference camera is not a pose")))?;
    let result = match result {
        Ok(volume) => {
            volume.validate().map_err(|e| wrong_input(format!("component {component}: {e}")))?;
            boxed(volume, VolumeSource::Automatic)
        }
        Err(why) => BoxResult::NoBox { why },
    };
    Ok(ComponentBox { component, images: c.images, result, user_box_stale: given.is_some(), kept_frame })
}

/// The model frame of a state as the world sees it (pxc-gx1b): the frame, whether the user set it
/// by hand, and whether a frame set by hand for the component was saved on another orientation
/// and is not used.
#[derive(Clone, Debug, PartialEq)]
pub struct SeenFrame {
    pub frame: ModelFrame,
    pub by_hand: bool,
    pub stale: bool,
}

/// The frame the world sees for `state` ([`SeenFrame`]): the frame set by hand for its component
/// in `hands` (the text of [`MODEL_ORIENTATION_KEY`], none when it is not saved) on its
/// orientation, else, for a continued component, on its base along the chain of bases; else the
/// frame of the state. A damaged setting or an unreadable orientation is an error, never the
/// frame of the box.
pub fn seen_frame(
    store: &dyn ArtifactStore,
    state: &ModelFrameState,
    hands: Option<&str>,
) -> Result<SeenFrame, String> {
    let of_state = SeenFrame { frame: state.frame, by_hand: false, stale: false };
    let Some(hands) = hands.map(HandFrames::from_text).transpose()? else { return Ok(of_state) };
    let given = hands.get(state.component);
    let mut found = given.filter(|h| h.orientation == state.orientation).map(|h| h.rotation);
    if found.is_none() && !state.axes_new {
        let bases = base_chain(store, &state.orientation).map_err(|e| format!("{e:?}"))?;
        found = base_hand(store, &state.orientation, &bases, state.component, &hands)?;
    }
    match found {
        Some(rotation) => {
            let report = AxisReport { x: AxisSource::User, z: AxisSource::User, ..state.frame.report };
            let length = rotation.iter().map(|x| x * x).sum::<f64>().sqrt();
            Ok(SeenFrame {
                frame: ModelFrame { rotation: rotation.map(|x| x / length), report },
                by_hand: true,
                stale: false,
            })
        }
        None => Ok(SeenFrame { stale: given.is_some(), ..of_state }),
    }
}

/// The frame set by hand on a base of component `id` of `orientation`: the base component of the
/// next of `bases`, then its base, along the chain.
fn base_hand(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
    bases: &[ContentHash],
    id: u32,
    hands: &HandFrames,
) -> Result<Option<[f64; 4]>, String> {
    let payloads = component_payloads(store, orientation).map_err(|e| format!("{e:?}"))?;
    let Some((_, payload)) = payloads.iter().find(|(k, _)| *k == id) else { return Ok(None) };
    let full: parallaxcraft_artifact::orientation::Component =
        get_json(store, payload, COMPONENT_KIND).map_err(|e| format!("{e:?}"))?;
    let (Some(k), Some((first, rest))) = (&full.continued, bases.split_first()) else { return Ok(None) };
    let base = k.base_component.0;
    if let Some(h) = hands.get(base).filter(|h| h.orientation == *first) {
        return Ok(Some(h.rotation));
    }
    base_hand(store, first, rest, base, hands)
}

/// The task parameters of the frame of `state` that a step working along the model frame gives
/// its tasks: [`HAND_FRAME_PARAM`] when the user set the frame by hand, else none (the task takes
/// the state's frame, and its key is that of a project with no frame by hand).
pub fn hand_param(
    store: &dyn ArtifactStore,
    state: &ModelFrameState,
    hands: Option<&str>,
) -> Result<Option<String>, String> {
    let seen = seen_frame(store, state, hands)?;
    Ok(seen.by_hand.then(|| seen.frame.rotation.iter().map(f64::to_string).collect::<Vec<_>>().join(",")))
}

/// Puts the frame set by hand for the bound model frame (`c04`) in the task parameters of a step
/// that works along the model frame ([`HAND_FRAME_PARAM`]), and takes the saved setting out of
/// them: a task key holds the frame of its own component, never the frames of others. An unbound
/// or unreadable state gives no parameter: the task refuses it with its own reason.
pub fn put_hand_param(
    inputs: &StageInputs<'_>,
    params: &mut BTreeMap<String, String>,
) -> Result<(), StageError> {
    params.remove(MODEL_ORIENTATION_KEY);
    let Some(state) = inputs.reads.get("c04").and_then(|h| read_state(inputs.store, h).ok()) else {
        return Ok(());
    };
    let hands = inputs.settings.get(MODEL_ORIENTATION_KEY).map(String::as_str);
    if let Some(rotation) = hand_param(inputs.store, &state, hands).map_err(StageError::Invalid)? {
        params.insert(HAND_FRAME_PARAM.into(), rotation);
    }
    Ok(())
}

/// `state` with the frame that its task works along ([`task_frame`]): how a task of a step that
/// works along the model frame reads the bound state.
pub fn with_task_frame(
    mut state: ModelFrameState,
    params: &BTreeMap<String, String>,
) -> Result<ModelFrameState, TaskFailure> {
    state.frame = task_frame(&state, params)?;
    Ok(state)
}

/// The model frame a task works along: the frame of `state`, turned to the one of the task
/// parameter [`HAND_FRAME_PARAM`] when its plan gave it.
pub fn task_frame(
    state: &ModelFrameState,
    params: &BTreeMap<String, String>,
) -> Result<ModelFrame, TaskFailure> {
    let Some(text) = params.get(HAND_FRAME_PARAM) else { return Ok(state.frame) };
    let words: Option<Vec<f64>> =
        text.split(',').map(|w| w.parse::<f64>().ok().filter(|v| v.is_finite())).collect();
    let Some(rotation) = words.and_then(|w| <[f64; 4]>::try_from(w).ok()) else {
        return Err(wrong_input(format!("{HAND_FRAME_PARAM}: not four numbers: {text:?}")));
    };
    let length = rotation.iter().map(|x| x * x).sum::<f64>().sqrt();
    if length.is_nan() || (length - 1.0).abs() >= 1e-9 {
        return Err(wrong_input(format!("{HAND_FRAME_PARAM}: not a unit rotation: {text:?}")));
    }
    let report = AxisReport { x: AxisSource::User, z: AxisSource::User, ..state.frame.report };
    Ok(ModelFrame { rotation, report })
}

/// The box of component `id` of the first of `bases` that a continued component keeps: the
/// user's box of that orientation (`true`), else, when it was itself continued, its base's, else
/// its automatic box. `None` when there is no base or no box.
fn base_box(
    store: &dyn ArtifactStore,
    bases: &[ContentHash],
    id: u32,
    user: &UserVolumes,
    held: BoxPoints,
    up: &Up<'_>,
) -> Result<Option<(WorkVolume, bool)>, TaskFailure> {
    let Some((first, rest)) = bases.split_first() else { return Ok(None) };
    if let Some(u) = user.get(id).filter(|u| u.orientation == *first) {
        return Ok(Some((u.volume, true)));
    }
    let payloads = component_payloads(store, first).map_err(|e| wrong_input(format!("{e:?}")))?;
    let Some((_, payload)) = payloads.iter().find(|(k, _)| *k == id) else { return Ok(None) };
    let full: parallaxcraft_artifact::orientation::Component = get_json(store, payload, COMPONENT_KIND)?;
    if let Some(k) = &full.continued
        && let Some(found) = base_box(store, rest, k.base_component.0, user, held, up)?
    {
        return Ok(Some(found));
    }
    let c = oriented_of(full, payload)?;
    let gravity = camera_gravity(&c, up.gravity);
    Ok(parallaxcraft_frame::oriented_work_volume(
        &c.points,
        &c.poses,
        &gravity,
        c.reference as usize,
        held,
        up.rule,
    )
    .and_then(Result::ok)
    .map(|v| (v, false)))
}

/// The largest component: the most oriented photos, the lowest id on a tie.
pub fn largest(components: &[ComponentBox]) -> Option<&ComponentBox> {
    components.iter().max_by_key(|c| (c.images.len(), std::cmp::Reverse(c.component)))
}

/// The result of the choice and the frame, from the boxes of `c04.box` (a pure function, so
/// that the cases are tested without a store).
pub fn frame_outcome(
    boxes: &Boxes,
    named: Option<u32>,
    orientation: ContentHash,
) -> Result<FrameOutcome, FrameError> {
    let chosen = match named {
        Some(id) => match boxes.components.iter().find(|c| c.component == id) {
            Some(c) => c,
            None => return Ok(FrameOutcome::UnknownComponent { component: id }),
        },
        None => match largest(&boxes.components) {
            Some(c) => c,
            None => return Ok(FrameOutcome::NoComponent),
        },
    };
    let others = boxes
        .components
        .iter()
        .filter(|c| c.component != chosen.component)
        .map(|c| OtherComponent { component: c.component, images: c.images.clone() })
        .collect();
    match &chosen.result {
        BoxResult::NoBox { why } => Ok(FrameOutcome::NoBox { component: chosen.component, why: why.clone() }),
        BoxResult::Box { volume, source, points, points_outside } => {
            Ok(FrameOutcome::Set(Box::new(ModelFrameState {
                orientation,
                component: chosen.component,
                volume: *volume,
                volume_source: *source,
                box_points: boxes.box_points,
                axes_new: boxes.axes_new,
                up: boxes.up,
                points: *points,
                points_outside: *points_outside,
                others,
                user_box_stale: chosen.user_box_stale,
                kept_frame: chosen.kept_frame,
                frame: parallaxcraft_frame::model_frame(volume)?,
                origin: FrameOrigin::SetByUser,
                kernel_version: parallaxcraft_frame::KERNEL_VERSION,
            })))
        }
    }
}

/// The version of `c04.frame`: the frame kernel's, and the form of its output (1: the state
/// declares the orientation it reads, pxc-tqf8; 2: the kept frame pair of a continued
/// component, pxc-eegv). Raise the digit when the output changes.
const FRAME_VERSION: u32 = parallaxcraft_frame::KERNEL_VERSION * 10 + 2;

/// The version of `c04.box`: the frame kernel's, and the form of its output (1: the kept frame
/// pair of a continued component, pxc-eegv). Raise the digit when the output changes.
const BOX_VERSION: u32 = parallaxcraft_frame::KERNEL_VERSION * 10 + 1;

impl TaskKind for FrameTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c04.frame",
            version: FRAME_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [boxes] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the output of the box task"));
        };
        let boxes: Boxes = get_json(env.store(), boxes, BOXES_KIND)?;
        let named = match input.params.get(PARAM_COMPONENT).filter(|t| t.as_str() != LARGEST) {
            None => None,
            Some(text) => Some(
                text.parse::<u32>().map_err(|_| wrong_input(format!("{text:?} is not a component id")))?,
            ),
        };
        let orientation = input
            .params
            .get("orientation")
            .and_then(|h| h.parse::<ContentHash>().ok())
            .ok_or_else(|| wrong_input("the orientation product is not named"))?;
        let outcome = frame_outcome(&boxes, named, orientation).map_err(|e| wrong_input(e.to_string()))?;
        // The state's readers read the orientation through it (C10 its components).
        let names = match &outcome {
            FrameOutcome::Set(state) => {
                Names::needs([state.orientation]).and_provenance(state.kept_frame.map(|f| f.payload))
            }
            _ => Names::NONE,
        };
        put_json(env.store(), env.scope(), FRAME_KIND, &outcome, &names)
    }
}

/// The C4 package.
#[derive(Debug)]
pub struct ModelFramePackage;

pub static STAGE: ModelFramePackage = ModelFramePackage;

impl StagePackage for ModelFramePackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let orientation = inputs
            .reads
            .get("c03")
            .ok_or_else(|| StageError::Invalid("the orientation (c03) is not bound".into()))?;
        let components = component_payloads(inputs.store, orientation)?;
        let mut params = BTreeMap::new();
        params.insert("orientation".to_string(), orientation.to_hex());
        if let Some(c) = inputs.settings.get(PARAM_COMPONENT).filter(|c| c.as_str() != LARGEST) {
            params.insert(PARAM_COMPONENT.to_string(), c.clone());
        }
        // The saved boxes of the user are an input of the box task, so that a changed box is a
        // new task; the orientation says which saved box is current.
        let mut box_params = BTreeMap::from([("orientation".to_string(), orientation.to_hex())]);
        if let Some(word) = inputs.settings.get(BOX_POINTS) {
            box_params.insert(BOX_POINTS.to_string(), word.clone());
        }
        let axes_new = inputs.settings.get(AXES).is_some_and(|w| w == AXES_NEW);
        if axes_new {
            box_params.insert(AXES.to_string(), AXES_NEW.to_string());
        }
        let rule = match inputs.settings.get(UP) {
            Some(word) => UpRule::from_word(word)
                .ok_or_else(|| StageError::Invalid(format!("{UP}: {word:?} is not one of its words")))?,
            None => UpRule::default(),
        };
        if rule != UpRule::default() {
            box_params.insert(UP.to_string(), rule.word().to_string());
        }
        let bases = if axes_new { vec![] } else { base_chain(inputs.store, orientation)? };
        // The image list of the orientation, for what its photos say about up: only the rules
        // gravity and level read it.
        let images = match reads_photos(rule) {
            true => orientation_images(inputs.store, orientation)?,
            false => None,
        };
        if images.is_some() {
            box_params.insert(GRAVITY_PARAM.to_string(), "images".to_string());
        }
        if let Some(text) = inputs.settings.get(WORK_VOLUME_KEY) {
            UserVolumes::from_text(text).map_err(StageError::Invalid)?;
            box_params.insert(WORK_VOLUME_KEY.to_string(), text.clone());
        }
        // The box task reads one component at a time, whole: at most every tie point of the
        // orientation (pxc-3jn9: the fixed default reservation ran out on a larger set).
        let memory = box_memory(tie_points_of(inputs.store, orientation)?);
        Room::of(&inputs.budget, 1).holds(memory, "the work volume of the largest component")?;
        box_params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        let boxes = PlannedTask {
            name: "box".into(),
            kind: &BOX,
            items: components.iter().map(|(id, _)| id.to_string()).collect(),
            item_specs: vec![],
            inputs: components.iter().map(|(_, h)| *h).chain(bases).chain(images).collect(),
            after: vec![],
            after_items: vec![],
            params: box_params,
        };
        let frame = PlannedTask {
            name: "frame".into(),
            kind: &FRAME,
            items: vec![],
            item_specs: vec![],
            inputs: vec![],
            after: vec!["box".into()],
            after_items: vec![],
            params,
        };
        Ok(Planned { tasks: vec![boxes, frame], complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        let output = inputs
            .tasks
            .iter()
            .find(|t| t.name == "frame")
            .and_then(|t| t.output)
            .ok_or_else(|| StageError::Invalid("the frame task has no output".into()))?;
        let outcome: FrameOutcome = get_json(inputs.store, &output, FRAME_KIND)?;
        if let Some(reason) = outcome.no_valid_solution() {
            return Ok(Assembled::NoValidSolution { reason });
        }
        // The output checks: the stored box is valid and the frame is the one of the box.
        let FrameOutcome::Set(state) = &outcome else {
            return Err(StageError::Invalid("the frame task gave no frame".into()));
        };
        let again = parallaxcraft_frame::model_frame(&state.volume)
            .map_err(|e| StageError::Invalid(e.to_string()))?;
        if !again.same_rotation(&state.frame) {
            return Err(StageError::Invalid("the frame is not the rotation of its box".into()));
        }
        Ok(Assembled::State { kind: INFO.output.into(), value: output })
    }
}

/// Reads the state result of C4 (what later stages bind).
pub fn read_state(store: &dyn ArtifactStore, value: &ContentHash) -> Result<ModelFrameState, TaskFailure> {
    match get_json::<FrameOutcome>(store, value, FRAME_KIND)? {
        FrameOutcome::Set(state) => Ok(*state),
        _ => Err(wrong_input(format!("{value} is not a model frame"))),
    }
}

/// Puts an orientation component payload made from the method input in the store (for stage
/// tests and snapshots), so that [`read_component`] gives `component` back. Where the input
/// leaves them out: image ids 1, 2, ... in pose order, one sensor (id 1, all terms zero), and
/// each point seen by the first two cameras. Every camera is on the first sensor; track ids are
/// 1, 2, ... in point order.
pub fn put_component(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    component: &OrientedComponent,
) -> Result<ContentHash, TaskFailure> {
    use parallaxcraft_artifact::orientation::{Calibration, Camera, Component, TiePoint};
    use parallaxcraft_types::{FrameStatus, ImageId, LocalId, SensorId};
    let image = |k: usize| component.images.get(k).copied().unwrap_or(ImageId(k as u64 + 1));
    let first_two: Vec<ImageId> = (0..component.poses.len().min(2)).map(image).collect();
    let support = |k: usize| match component.observers.get(k) {
        Some(o) => o.iter().map(|&i| image(i as usize)).collect(),
        None => first_two.clone(),
    };
    let calibrations: Vec<SensorCalibration> = if component.calibrations.is_empty() {
        vec![SensorCalibration { sensor: SensorId(1), model: Default::default(), terms: Default::default() }]
    } else {
        component.calibrations.clone()
    };
    let sensor = calibrations[0].sensor;
    let layer1 = Component {
        id: LocalId(0),
        frame: FrameStatus::ScaleNotKnown,
        reference: image(component.reference as usize),
        scale_image: None,
        settled: true,
        cameras: component
            .poses
            .iter()
            .enumerate()
            .map(|(k, pose)| Camera {
                image: image(k),
                content: ContentHash::from_bytes([0; 32]),
                sensor,
                width: 1,
                height: 1,
                pose: *pose,
                principal: component.principal.get(k).copied().unwrap_or_default(),
                focal: component.focal.get(k).copied().unwrap_or_default(),
                features: None,
            })
            .collect(),
        calibrations: calibrations
            .iter()
            .map(|s| Calibration {
                sensor: s.sensor,
                model: s.model,
                width: 1,
                height: 1,
                terms: s.terms,
                valid_radius: 1.0,
                covers_image: true,
            })
            .collect(),
        points: component
            .points
            .iter()
            .enumerate()
            .map(|(k, x)| TiePoint {
                track: k as u32 + 1,
                x: *x,
                support: support(k),
                solved: support(k),
                max_error_px: 0.0,
                max_error_normalised: 0.0,
                angle_deg: 0.0,
                mean_scale: 1.0,
                uncertainty_ratio: None,
                uncertainty_capped: false,
                locations: vec![],
                others: vec![],
                added: vec![],
            })
            .collect(),
        continued: None,
    };
    put_json(store, scope, COMPONENT_KIND, &layer1, &Names::NONE)
}
