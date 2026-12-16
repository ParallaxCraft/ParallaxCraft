//! The GUI entry of C4, model frame (app subplan §2.1 step 9, §6.5, §6.6; see `super`):
//!
//! - the Process menu item "Set model frame from work volume" and its dialog from the C4
//!   parameter schema (the component), with the components of the current orientation;
//! - the Tools item "Set work volume by numbers" (a step that changes what exists): its own
//!   dialog, with the numbers of `work_volume.set` filled from the box shown now;
//! - the work volume as a layer of the one 3D view ([`WorkVolumes`]): the box of the component
//!   whose products are shown, in the same frame as they are;
//! - the model frame by hand (`model_frame.orient`, pxc-gx1b): the Tools dialog of its turn by
//!   angles ([`OrientDialog`]), the Tools items that make the current view one of the six axis
//!   views, and the rotate tool of the 3D view ([`FrameDrag`]).
//!
//! C4 makes a state of the block, not a product, so it has no node in the project tree; its
//! result is the job's answer in the Jobs pane (`choice_required`, `no_box` and the other
//! unsuccessful ends are the reasons there). With a model frame, the standard views of the 3D
//! view follow its axes: up is the direction of gravity that the photos stored when they have
//! it, else the ground plane, else the box's points (the step setting Up), or the user's by
//! hand. No view is named after a compass direction.

use std::collections::BTreeMap;
use std::path::Path;

use egui::Ui;
use parallaxcraft_client::{Command, ProductRow, QueryResult, Status, VolumeNumbers, WorkVolumeView};
use parallaxcraft_commands::moves::{M3, angles_of, matrix_of_angles, product, quaternion_of, transposed};
use parallaxcraft_commands::view::ShownProduct;
use parallaxcraft_pipeline::info::{BOX_POINTS, C03, C04, UP};
use parallaxcraft_view3d::gizmo::{BoxShape, FrameRings, RingDrag, WorldOf};
use parallaxcraft_view3d::layer::{Geometry, Layer, Topology, Vertex};

use super::{StageUi, Values, none_inert};
use crate::tr::Tr;

/// The command of the work volume dialog, and its menu item and title.
pub const VOLUME_COMMAND: &str = "work_volume.set";
pub const VOLUME_LABEL: &str = "Set work volume by numbers";
/// The command of the model frame by hand, and the menu item and title of its dialog.
pub const ORIENT_COMMAND: &str = "model_frame.orient";
pub const ORIENT_LABEL: &str = "Turn model frame by numbers";

/// The colours of the box edges and of its axes X, Y, Z.
const EDGE: [u8; 4] = [235, 170, 40, 255];
const AXES: [[u8; 4]; 3] = [[220, 80, 80, 255], [90, 190, 90, 255], [90, 130, 235, 255]];

fn command_of(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    Command::ModelFrameSet {
        project: project.to_path_buf(),
        component: values.get("component").and_then(|v| v.parse().ok()),
        box_points: values.get(BOX_POINTS).cloned(),
        up: values.get(UP).cloned(),
        expected_revision: None,
        request_id,
    }
}

/// The components the step can take, and what it does.
fn notes(_: &Values, products: &[ProductRow]) -> Vec<String> {
    let orientation = products.iter().find(|p| p.kind == C03.output && p.current);
    let components = match orientation.and_then(|p| p.settings.get("component_list")) {
        Some(list) if list.contains(';') => format!(
            "Components of the orientation: {list}. Leave the component empty for the largest \
             (most photos); the others are listed in the result."
        ),
        Some(list) => format!("The orientation has one component ({list}): the component can stay empty."),
        None => "Orientation: no current orientation; the run is refused.".into(),
    };
    vec![
        components,
        "The axes of the work volume become X, Y and Z. Up (Z) is the direction of gravity that the photos \
         stored, unless the cameras held level or the ground plane contradict it, else the up of the \
         cameras held level (their photos' horizontal edges), else the normal of the ground plane, else \
         the flattest direction of the points (Up). The box \
         is the one you gave by numbers (Tools), else the automatic one. A frame you turned by hand (Tools) \
         stays until you reset it. The frame status does not change."
            .into(),
        "Box points: most leaves the few far tie points out of the automatic box, so that they do not \
         stretch it; all holds every one. The orientation's row says how many are outside."
            .into(),
    ]
}

pub(crate) static MODEL_FRAME: StageUi = StageUi {
    command: "model_frame.set",
    label: "Set model frame from work volume",
    stage: &C04,
    advanced: &[],
    inert: none_inert,
    command_of,
    notes,
    product: None,
    input: None,
    before: &[],
};

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[MODEL_FRAME];

/// The box of a work volume as lines: its 12 edges, and a line from its centre to the middle of
/// its +X, +Y and +Z faces.
struct BoxLayer {
    shown: ShownProduct,
    geometry: Vec<Geometry>,
}

impl Layer for BoxLayer {
    fn product(&self) -> &ShownProduct {
        &self.shown
    }
    fn geometry(&self) -> &[Geometry] {
        &self.geometry
    }
}

/// The box of a work volume's numbers, in the internal frame.
fn shape_of(v: &VolumeNumbers) -> BoxShape {
    BoxShape { centre: v.centre, axes: v.axes, half: v.half_extents }
}

fn box_lines(v: &BoxShape) -> Vec<Vertex> {
    let point = |signs: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| {
            v.centre[i] + (0..3).map(|k| signs[k] * v.half[k] * v.axes[k][i]).sum::<f64>()
        })
    };
    // Corner `m`: bit k set is the + side of axis k.
    let corner = |m: u32| point([1, 2, 4].map(|bit| if m & bit == 0 { -1.0 } else { 1.0 }));
    let mut lines = Vec::with_capacity(30);
    let mut line = |a: [f64; 3], b: [f64; 3], colour| {
        lines.push(Vertex { position: a, colour });
        lines.push(Vertex { position: b, colour });
    };
    for m in 0..8 {
        for bit in [1, 2, 4] {
            if m & bit == 0 {
                line(corner(m), corner(m | bit), EDGE);
            }
        }
    }
    for (k, colour) in AXES.into_iter().enumerate() {
        line(v.centre, point(std::array::from_fn(|i| f64::from(u8::from(i == k)))), colour);
    }
    lines
}

/// The work volume of one component whose products the view shows.
struct OfFrame {
    component: u32,
    view: Option<Box<WorkVolumeView>>,
    layer: Option<BoxLayer>,
    /// The revision the box was read at: an edit in the view names it.
    revision: Option<String>,
    /// The box of a drag of its handles, shown in place of the stored one until the engine
    /// answers with the box saved (view state: Escape or a refusal drops it).
    preview: Option<BoxLayer>,
}

fn box_layer(frame: &str, shape: &BoxShape) -> BoxLayer {
    BoxLayer {
        shown: ShownProduct { header: String::new(), kind: "work_volume".into(), frame: frame.into() },
        geometry: vec![Geometry::plain(Topology::Lines, box_lines(shape))],
    }
}

/// The work volumes of the components whose products the 3D view shows, by frame: the box
/// layer and the axes of the model frame. The shell asks the engine for them
/// (`work_volume.show`).
pub struct WorkVolumes {
    /// The View menu's switch.
    pub show_box: bool,
    frames: BTreeMap<String, OfFrame>,
}

impl Default for WorkVolumes {
    fn default() -> Self {
        Self { show_box: true, frames: BTreeMap::new() }
    }
}

impl WorkVolumes {
    /// Notes that the view shows a product of `frame`; true when its work volume is to be asked.
    pub(crate) fn want(&mut self, frame: &str, component: u32) -> bool {
        let new = !self.frames.contains_key(frame);
        if new {
            let of = OfFrame { component, view: None, layer: None, revision: None, preview: None };
            self.frames.insert(frame.into(), of);
        }
        new
    }

    /// The frames of the view with their components.
    pub(crate) fn frames(&self) -> Vec<(String, u32)> {
        self.frames.iter().map(|(f, of)| (f.clone(), of.component)).collect()
    }

    /// Takes the answer for `frame`. An answer for another frame (the orientation changed) or a
    /// refusal leaves no box: a box is never drawn with products of another frame.
    pub(crate) fn take(&mut self, frame: &str, result: QueryResult) {
        let Some(of) = self.frames.get_mut(frame) else { return };
        of.revision = result.revision.filter(|_| result.status == Status::Ok);
        of.view = result.work_volume.filter(|v| result.status == Status::Ok && v.frame == frame);
        of.layer = of.view.as_ref().and_then(|v| v.volume.as_ref()).map(|v| box_layer(frame, &shape_of(v)));
        of.preview = None;
    }

    /// The box layer of a frame, when the switch is on: the box of a drag while there is one.
    pub(crate) fn layer(&self, frame: &str) -> Option<&dyn Layer> {
        let of = self.frames.get(frame).filter(|_| self.show_box)?;
        let layer = of.preview.as_ref().or(of.layer.as_ref())?;
        Some(layer)
    }

    /// The stored box of a frame, in its internal frame.
    pub fn shape(&self, frame: &str) -> Option<BoxShape> {
        self.view(frame)?.volume.as_ref().map(shape_of)
    }

    /// Shows `shape` in place of the stored box of `frame` (none: the stored box again).
    pub(crate) fn set_preview(&mut self, frame: &str, shape: Option<&BoxShape>) {
        if let Some(of) = self.frames.get_mut(frame) {
            of.preview = shape.map(|s| box_layer(frame, s));
        }
    }

    /// Drops the boxes of drags (an edit was refused: the stored box is what holds).
    pub(crate) fn clear_previews(&mut self) {
        for of in self.frames.values_mut() {
            of.preview = None;
        }
    }

    /// The command that saves `shape` (in the internal frame of `frame`) as the work volume of
    /// its component: its numbers in the world frame of the box read, with the revision it was
    /// read at. None when the box of the frame is not read.
    pub fn edit_command(
        &self,
        project: &Path,
        frame: &str,
        shape: &BoxShape,
        request_id: String,
    ) -> Option<Command> {
        let of = self.frames.get(frame)?;
        let v = of.view.as_ref()?.volume.as_ref()?;
        let world = WorldOf {
            scale: v.world_scale,
            rotation: v.world_frame_rotation,
            translation: v.world_translation,
        };
        let (centre, extents, rotation) = shape.world_numbers(&world);
        Some(Command::WorkVolumeSet {
            project: project.to_path_buf(),
            component: of.component,
            centre: joined(&centre),
            extents: joined(&extents),
            rotation: Some(joined(&rotation)),
            expected_revision: of.revision.clone(),
            request_id,
        })
    }

    /// The rotate tool of the model frame of `frame`: rings about its model axes round the
    /// box; none without a box or a model frame.
    pub fn rings(&self, frame: &str) -> Option<FrameRings> {
        let view = self.view(frame)?;
        Some(FrameRings::about(&shape_of(view.volume.as_ref()?), view.model_axes?))
    }

    /// The command that turns the model frame of `frame`'s component to `turn` from the frame
    /// of its box (none: back to the box's frame), with the revision it was read at. None when
    /// the work volume of the frame is not read.
    pub fn orient_command(
        &self,
        project: &Path,
        frame: &str,
        turn: Option<&M3>,
        request_id: String,
    ) -> Option<Command> {
        let of = self.frames.get(frame)?;
        of.view.as_ref()?;
        let rotation = match turn {
            Some(t) => Some(joined(&quaternion_of(t)?)),
            None => None,
        };
        Some(Command::ModelFrameOrient {
            project: project.to_path_buf(),
            component: Some(of.component),
            reset: rotation.is_none(),
            rotation,
            expected_revision: of.revision.clone(),
            request_id,
        })
    }

    /// The command that makes `axes` (in the frame of the view, as `model_axes`) the model axes
    /// of `frame`'s component: the turn from the frame of its box. None without a model frame.
    pub fn orient_to_axes(
        &self,
        project: &Path,
        frame: &str,
        axes: &[[f64; 3]; 3],
        request_id: String,
    ) -> Option<Command> {
        let of_box = self.view(frame)?.box_axes?;
        self.orient_command(project, frame, Some(&product(axes, &transposed(&of_box))), request_id)
    }

    /// The work volume of a frame, as the engine gave it.
    pub fn view(&self, frame: &str) -> Option<&WorkVolumeView> {
        self.frames.get(frame)?.view.as_deref()
    }

    /// Forgets every frame (another project); the switch stays.
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
    }
}

impl std::fmt::Debug for WorkVolumes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkVolumes").field("show_box", &self.show_box).finish_non_exhaustive()
    }
}

/// A drag of a handle of the work volume box in the 3D view (app subplan §6.6 "Work volume
/// editing"): the frame of the box, the stored reference of the drag, and the box it shows now
/// (none until the pointer gives a stable one). View state: it makes no revision; its end sends
/// one `work_volume.set` ([`crate::shell::Shell::finish_box_drag`]), Escape drops it.
#[derive(Clone, Debug)]
pub struct BoxEdit {
    pub frame: String,
    pub drag: parallaxcraft_view3d::gizmo::BoxDrag,
    pub shown: Option<BoxShape>,
}

/// The turn of the model frame of `view` from the frame of its box, in model coordinates
/// (`T = M Bᵀ`, the rows of `M` and `B` the model axes and the box frame's axes): the turn of
/// `model_frame.orient`. None without a model frame.
pub fn frame_turn(view: &WorkVolumeView) -> Option<M3> {
    Some(product(&view.model_axes?, &transposed(&view.box_axes?)))
}

/// A drag of a ring of the rotate tool of the model frame (app subplan §6.6; pxc-gx1b): the
/// frame, the stored reference of the drag, and the rings it shows now. View state: it makes no
/// revision; its end sends one `model_frame.orient`
/// ([`crate::shell::Shell::finish_frame_drag`]), Escape drops it.
#[derive(Clone, Debug)]
pub struct FrameDrag {
    pub frame: String,
    pub drag: RingDrag,
    pub shown: Option<FrameRings>,
}

/// The dialog "Turn model frame by numbers": the turn of the model frame from the frame of its
/// box as angles about X, then Y, then Z (degrees, each about the fixed axes), or back to the
/// box's frame.
#[derive(Clone, Debug)]
pub struct OrientDialog {
    pub frame: String,
    pub angles: [String; 3],
    /// The angles that filled the fields: OK with the same ones changes nothing.
    filled: [String; 3],
    pub reset: bool,
    pub by_hand: bool,
    pub stale: bool,
}

/// An angle as a field shows it: at most six decimals, no trailing zeros.
fn angle_text(degrees: f64) -> String {
    let text = format!("{degrees:.6}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" { "0".into() } else { text.into() }
}

impl OrientDialog {
    /// The dialog on the model frame of `frame`; none without one.
    pub fn new(volumes: &WorkVolumes, frame: &str) -> Option<Self> {
        let view = volumes.view(frame)?;
        let angles = angles_of(&frame_turn(view)?).map(angle_text);
        Some(Self {
            frame: frame.into(),
            filled: angles.clone(),
            angles,
            reset: false,
            by_hand: view.frame_by_hand,
            stale: view.hand_frame_stale,
        })
    }

    /// Why the dialog cannot send now.
    pub fn blocked(&self) -> Option<String> {
        if self.reset {
            return None;
        }
        if self.angles.iter().any(|a| !a.trim().parse::<f64>().is_ok_and(f64::is_finite)) {
            return Some("Give each angle in degrees.".into());
        }
        if self.angles == self.filled {
            return Some("Change an angle, or go back to the frame of the box.".into());
        }
        None
    }

    pub fn command(
        &self,
        volumes: &WorkVolumes,
        project: &Path,
        request_id: String,
    ) -> Result<Command, String> {
        if let Some(reason) = self.blocked() {
            return Err(reason);
        }
        let turn = match self.reset {
            true => None,
            false => Some(matrix_of_angles(self.angles.clone().map(|a| a.trim().parse().unwrap_or(0.0)))),
        };
        volumes
            .orient_command(project, &self.frame, turn.as_ref(), request_id)
            .ok_or_else(|| "The work volume is not read yet.".into())
    }

    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        ui.label(tr.t(if self.by_hand {
            "The model frame is the one you turned by hand."
        } else {
            "The model frame is the frame of the work volume box."
        }));
        if self.stale {
            ui.label(tr.t("A frame you turned for an older orientation is not used: turn it again."));
        }
        ui.add_enabled_ui(!self.reset, |ui| {
            for (name, text) in ["Turn about X (degrees)", "Turn about Y (degrees)", "Turn about Z (degrees)"]
                .into_iter()
                .zip(&mut self.angles)
            {
                ui.horizontal(|ui| {
                    let name = tr.t(name);
                    let label = ui.label(name);
                    let field = ui.text_edit_singleline(text);
                    crate::panes::name_field(field, &label, name);
                });
            }
        });
        if self.by_hand {
            ui.checkbox(&mut self.reset, tr.t("Back to the frame of the box"));
        }
        ui.label(tr.t(
            "The turn is from the frame of the work volume box: about X, then Y, then Z. It changes the \
             coordinates of the model only: nothing is computed again, and the orthomosaics are made again.",
        ));
    }
}

/// The dialog "Set work volume by numbers": the numbers of `work_volume.set`, as text.
#[derive(Clone, Debug, Default)]
pub struct VolumeDialog {
    /// The component of the numbers; none until the engine answers.
    pub component: Option<u32>,
    pub centre: String,
    pub extents: String,
    pub rotation: String,
    /// The work volume that filled the fields.
    pub view: Option<Box<WorkVolumeView>>,
    /// The revision in whose frame the numbers are.
    pub revision: Option<String>,
    /// Why the engine gave no work volume.
    pub refusal: Option<String>,
    /// Another component the user chose, whose numbers the shell has still to ask for.
    pub ask: Option<u32>,
}

fn joined(values: &[f64]) -> String {
    values.iter().map(f64::to_string).collect::<Vec<_>>().join(",")
}

/// Whether `text` is `n` finite numbers separated by commas; the engine checks the rest.
fn numbers(text: &str, n: usize) -> bool {
    let parts: Vec<&str> = text.split(',').collect();
    parts.len() == n && parts.iter().all(|p| p.trim().parse::<f64>().is_ok_and(f64::is_finite))
}

impl VolumeDialog {
    /// Fills the fields from the engine's answer.
    pub(crate) fn take(&mut self, result: QueryResult) {
        let Some(view) = result.work_volume.filter(|_| result.status == Status::Ok) else {
            self.refusal = Some(result.reasons.join("; "));
            return;
        };
        self.refusal = None;
        self.component = result.component;
        self.revision = result.revision;
        match &view.volume {
            Some(v) => {
                self.centre = joined(&v.world_centre);
                self.extents = joined(&v.world_extents);
                self.rotation = joined(&v.world_rotation);
            }
            None => {
                self.centre.clear();
                self.extents.clear();
                self.rotation = "1,0,0,0".into();
            }
        }
        self.view = Some(view);
    }

    /// Why the box cannot be saved now.
    pub fn blocked(&self) -> Option<String> {
        if let Some(refusal) = &self.refusal {
            return Some(refusal.clone());
        }
        if self.component.is_none() {
            return Some("The work volume is not read yet.".into());
        }
        if !numbers(&self.centre, 3) {
            return Some("Centre: give three numbers, x,y,z.".into());
        }
        if !numbers(&self.extents, 3) {
            return Some("Size: give the three side lengths, lx,ly,lz.".into());
        }
        if !numbers(&self.rotation, 4) {
            return Some("Rotation: give a unit quaternion, w,x,y,z.".into());
        }
        None
    }

    pub fn command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        match (self.blocked(), self.component) {
            (None, Some(component)) => Ok(Command::WorkVolumeSet {
                project: project.to_path_buf(),
                component,
                centre: self.centre.clone(),
                extents: self.extents.clone(),
                rotation: Some(self.rotation.clone()),
                expected_revision: self.revision.clone(),
                request_id,
            }),
            (reason, _) => Err(reason.unwrap_or_default()),
        }
    }

    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        if let Some(refusal) = &self.refusal {
            ui.colored_label(ui.visuals().error_fg_color, refusal.as_str());
        }
        if let Some(view) = &self.view {
            let mut chosen = self.component;
            ui.horizontal(|ui| {
                let name = tr.t("Component");
                let label = ui.label(name);
                let combo = egui::ComboBox::from_id_salt("pxc-volume-component")
                    .selected_text(chosen.map_or_else(String::new, |c| c.to_string()))
                    .show_ui(ui, |ui| {
                        for c in &view.components {
                            ui.selectable_value(&mut chosen, Some(*c), c.to_string());
                        }
                    })
                    .response;
                crate::panes::name_field(combo, &label, name);
            });
            if chosen != self.component {
                self.ask = chosen;
            }
            ui.label(tr.t(if view.by_numbers {
                "The box shown is the one you gave."
            } else {
                "The box shown is the automatic one."
            }));
            if view.points > 0 {
                let (outside, all) = (view.points_outside.to_string(), view.points.to_string());
                ui.label(format!("{} {outside} / {all}", tr.t("Tie points outside the box:")));
            }
            if view.user_box_stale {
                ui.label(tr.t("A box you gave for an older orientation is not used: place it again."));
            }
            if let Some(why) = &view.no_box {
                ui.label(format!("{} {why}", tr.t("No automatic box:")));
            }
            ui.label(tr.t(if view.model_axes.is_some() {
                "The numbers are in the model frame, in model units."
            } else {
                "The numbers are in the frame of the orientation, in its units."
            }));
        }
        for (name, text) in [
            ("Centre (x,y,z)", &mut self.centre),
            ("Size (lx,ly,lz)", &mut self.extents),
            ("Rotation (w,x,y,z)", &mut self.rotation),
        ] {
            ui.horizontal(|ui| {
                let name = tr.t(name);
                let label = ui.label(name);
                let field = ui.text_edit_singleline(text);
                crate::panes::name_field(field, &label, name);
            });
        }
        ui.label(tr.t(
            "Saving the box does not change the model frame: use Process, Set model frame from work volume.",
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: &str = "orientation:abc/component:0/internal";

    fn answer(frame: &str) -> QueryResult {
        let mut r = QueryResult::new("work_volume.show", Status::Ok);
        r.component = Some(0);
        r.revision = Some("r7".into());
        r.work_volume = Some(Box::new(WorkVolumeView {
            frame: frame.into(),
            components: vec![0],
            volume: Some(VolumeNumbers {
                centre: [1.0, 2.0, 3.0],
                // The box axes are turned a quarter about Z in the internal frame.
                axes: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                half_extents: [4.0, 2.0, 1.0],
                world_centre: [2.0, -1.0, 3.0],
                world_extents: [8.0, 4.0, 2.0],
                world_rotation: [1.0, 0.0, 0.0, 0.0],
                world_scale: 1.0,
                world_frame_rotation: [1.0, 0.0, 0.0, 0.0],
                world_translation: [0.0; 3],
            }),
            no_box: None,
            by_numbers: false,
            box_points: "most".into(),
            points: 100,
            points_outside: 3,
            user_box_stale: false,
            model_axes: None,
            frame_of_other_box: false,
            up: None,
            frame_by_hand: false,
            hand_frame_stale: false,
            box_axes: None,
        }));
        r
    }

    /// The box drawn has the corners of the stored box (the axes turn it, the half extents size
    /// it), and an answer for another frame (a new orientation) draws no box at all.
    #[test]
    fn the_box_layer_is_the_stored_box_in_the_frame_of_the_view() {
        let mut volumes = WorkVolumes::default();
        assert!(volumes.want(FRAME, 0));
        assert!(!volumes.want(FRAME, 0), "asked once");
        volumes.take(FRAME, answer(FRAME));
        let lines = &volumes.layer(FRAME).expect("a box").geometry()[0].vertices;
        assert_eq!(lines.len(), 2 * (12 + 3));
        let edges = &lines[..24];
        for (axis, (lo, hi)) in [(-1.0, 3.0), (-2.0, 6.0), (2.0, 4.0)].into_iter().enumerate() {
            let values = edges.iter().map(|v| v.position[axis]);
            assert_eq!(values.clone().fold(f64::INFINITY, f64::min), lo, "axis {axis}");
            assert_eq!(values.fold(f64::NEG_INFINITY, f64::max), hi, "axis {axis}");
        }
        // The +X axis of the box is +Y of the internal frame.
        assert_eq!(lines[25].position, [1.0, 6.0, 3.0]);
        volumes.show_box = false;
        assert!(volumes.layer(FRAME).is_none());
        volumes.show_box = true;
        volumes.take(FRAME, answer("orientation:def/component:0/internal"));
        assert!(volumes.layer(FRAME).is_none() && volumes.view(FRAME).is_none());
    }

    /// The end of a drag sends one `work_volume.set` of the dragged box in the world numbers of
    /// the box read (through its world transform) with the revision it was read at; the box of
    /// the drag is shown until the engine answers, and a new answer shows the stored box.
    #[test]
    fn a_box_edited_in_the_view_is_sent_in_world_numbers_with_its_revision() {
        let mut volumes = WorkVolumes::default();
        volumes.want(FRAME, 0);
        let mut a = answer(FRAME);
        if let Some(v) = a.work_volume.as_mut().and_then(|w| w.volume.as_mut()) {
            (v.world_scale, v.world_translation) = (2.0, [1.0, 0.0, 0.0]);
        }
        volumes.take(FRAME, a.clone());
        let mut shape = volumes.shape(FRAME).unwrap_or_else(|| panic!());
        shape.centre[2] += 1.0;
        volumes.set_preview(FRAME, Some(&shape));
        let drawn = |v: &WorkVolumes| v.layer(FRAME).map(|l| l.geometry()[0].vertices[0].position[2]);
        assert_eq!(drawn(&volumes), Some(3.0), "the dragged box is shown");
        let cmd = volumes.edit_command(Path::new("/p"), FRAME, &shape, "r".into());
        assert!(
            matches!(&cmd, Some(Command::WorkVolumeSet { component: 0, centre, extents, expected_revision: Some(r), .. })
                if centre == "3,4,8" && extents == "16,8,4" && r == "r7"),
            "{cmd:?}"
        );
        volumes.take(FRAME, a);
        assert_eq!(drawn(&volumes), Some(2.0), "the answer shows the stored box");
    }

    /// The dialog is filled with the world numbers and sends them with the revision they belong
    /// to; text that is not numbers blocks it.
    #[test]
    fn the_work_volume_dialog_sends_the_numbers_of_the_revision_it_read() {
        let mut d = VolumeDialog::default();
        assert!(d.blocked().is_some(), "nothing read yet");
        d.take(answer(FRAME));
        let cmd = d.command(Path::new("/p"), "r".into());
        assert!(
            matches!(&cmd, Ok(Command::WorkVolumeSet { component: 0, centre, extents, expected_revision: Some(r), .. })
                if centre == "2,-1,3" && extents == "8,4,2" && r == "r7"),
            "{cmd:?}"
        );
        d.extents = "8,4".into();
        assert!(d.command(Path::new("/p"), "r".into()).is_err());
    }

    /// The model frame by hand is sent as a turn from the frame of the box: the dialog shows
    /// the turn of a frame set by hand and sends a changed one (or the reset) with the revision
    /// it read, and the frame that a sent turn gives (the engine's turn of the box frame) has
    /// the axes of a ring drag.
    #[test]
    fn the_model_frame_by_hand_is_a_turn_from_the_frame_of_the_box() {
        use parallaxcraft_commands::moves::{matrix_of, parse_turn};
        let of_box = matrix_of_angles([10.0, 0.0, 90.0]);
        let mut a = answer(FRAME);
        if let Some(v) = a.work_volume.as_mut() {
            v.box_axes = Some(of_box);
            v.model_axes = Some(product(&matrix_of_angles([0.0, 0.0, 30.0]), &of_box));
            v.frame_by_hand = true;
        }
        let mut volumes = WorkVolumes::default();
        volumes.want(FRAME, 0);
        volumes.take(FRAME, a);
        let mut d = OrientDialog::new(&volumes, FRAME).unwrap_or_else(|| panic!());
        assert_eq!(d.angles, ["0", "0", "30"].map(String::from));
        assert!(d.blocked().is_some(), "nothing changed");
        let close = |a: &M3, b: &M3| (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < 1e-12));
        let sent = |cmd: Option<Command>| match cmd {
            Some(Command::ModelFrameOrient {
                component: Some(0),
                rotation: Some(q),
                reset: false,
                expected_revision: Some(r),
                ..
            }) if r == "r7" => parse_turn(&q).ok().map(matrix_of),
            other => panic!("{other:?}"),
        };
        d.angles[2] = "45".into();
        let turn = sent(d.command(&volumes, Path::new("/p"), "r".into()).ok());
        assert!(turn.is_some_and(|t| close(&t, &matrix_of_angles([0.0, 0.0, 45.0]))));
        d.reset = true;
        let cmd = d.command(&volumes, Path::new("/p"), "r".into());
        assert!(matches!(cmd, Ok(Command::ModelFrameOrient { rotation: None, reset: true, .. })), "{cmd:?}");
        let rings = volumes.rings(FRAME).unwrap_or_else(|| panic!());
        let a = rings.axes[0];
        let dragged = rings.axes.map(|v| parallaxcraft_view3d::gizmo::turn(v, a, 0.4));
        let turn = sent(volumes.orient_to_axes(Path::new("/p"), FRAME, &dragged, "r".into()));
        assert!(turn.is_some_and(|t| close(&product(&t, &of_box), &dragged)));
    }
}
