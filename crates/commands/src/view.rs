//! The view state, the view actions and the view commands (plans/fv/platform.md §3.3 row
//! `parallaxcraft-commands`; app subplan §3.5 "Each view action has a command", §6.6).
//!
//! A view action names its view and its product. It makes no revision, does not enter undo,
//! and does not change processing inputs: showing a product does not make it current. These
//! types have no egui, wgpu or `parallaxcraft-view3d` in them, so the engine, the CLI and MCP use
//! them with no layer 6 dependency; the renderer of `parallaxcraft-view3d` only reads them.
//!
//! The GUI's 3D view applies its actions to its own [`ViewState`]. A client with no window has
//! its own view: the MCP session keeps one view state per project, and a CLI call takes the view
//! state it needs as input ([`ViewCommand`]'s `state`) and returns the new one
//! ([`ViewResult::state`]); it never reaches a view in another process.

use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::Status;
use crate::moves::{self, AxisView};

/// The id of a view: a window's 3D view, or the own view of a client with no window.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ViewId(pub String);

/// The camera of a view, in the frame of the products it shows. Positions are `f64`: a model
/// frame can be far from its origin, and only the renderer's offset from the eye goes to `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ViewCamera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    /// The up direction (a unit vector).
    pub up: [f64; 3],
    /// The vertical field of view in degrees.
    pub fov_deg: f64,
}

impl Default for ViewCamera {
    fn default() -> Self {
        Self { eye: [0.0, -10.0, 5.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 50.0 }
    }
}

/// A product a view shows: its header and the frame its coordinates are in. The frame comes
/// from the engine's data for that product, never from the current head.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShownProduct {
    /// The product header (hex).
    pub header: String,
    /// The product kind (`dense_cloud`, ...).
    pub kind: String,
    /// The frame id of its coordinates (`component:<id>/internal`, `model`, ...).
    pub frame: String,
}

/// What the shown points are coloured by (app subplan §6.6 "Display modes"). A mode whose data no
/// shown product has is not taken: the view says why. Tie points take `colour` alone, and keep it
/// beside a dense cloud in another mode; their quality values colour them in the review.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointColour {
    /// The colour of each point (a cloud made with colours; tie points, the mean of their
    /// observations in the photos).
    #[default]
    Colour,
    /// The support count of each point, the confidence of the cloud.
    Confidence,
    /// The height: along Z of the model frame when it is set, else along Z of the cloud's frame.
    Height,
}

impl PointColour {
    /// Every mode, in the order of the toolbar.
    pub const ALL: [PointColour; 3] = [PointColour::Colour, PointColour::Confidence, PointColour::Height];

    /// The name of the mode in text (`colour`, `confidence`, `height`).
    pub fn word(self) -> &'static str {
        match self {
            PointColour::Colour => "colour",
            PointColour::Confidence => "confidence",
            PointColour::Height => "height",
        }
    }
}

/// How the faces of a surface are drawn (app subplan §6.6 "Display modes"). Every mode keeps the
/// colour of each vertex, and the mark of a vertex with no observed colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceDisplay {
    /// The vertex colours alone, unlit.
    #[default]
    Plain,
    /// Lit by a light fixed to the camera, with the vertex colour as albedo, by the vertex
    /// normals of the level drawn.
    Shaded,
    /// The edges of the faces drawn over the faces (hidden edges stay hidden).
    Wire,
}

impl SurfaceDisplay {
    /// Every mode, in the order of the menu.
    pub const ALL: [SurfaceDisplay; 3] =
        [SurfaceDisplay::Plain, SurfaceDisplay::Shaded, SurfaceDisplay::Wire];

    /// The name of the mode in text (`plain`, `shaded`, `wire`).
    pub fn word(self) -> &'static str {
        match self {
            SurfaceDisplay::Plain => "plain",
            SurfaceDisplay::Shaded => "shaded",
            SurfaceDisplay::Wire => "wire",
        }
    }
}

/// A section cut: the plane through `point` with the normal `normal`. The view hides what lies
/// on the side the normal points away from, so a cut facing the view (the normal along the view
/// direction) hides what is between the eye and the plane, and picks take the first surface
/// behind it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CutPlane {
    pub point: [f64; 3],
    /// Toward the side that is kept; any length above 0.
    pub normal: [f64; 3],
}

impl CutPlane {
    /// The cut with a unit normal; none when a value is not finite or the normal is zero.
    pub fn checked(self) -> Option<Self> {
        let n = self.normal.iter().map(|v| v * v).sum::<f64>().sqrt();
        let finite = self.point.iter().chain(&self.normal).all(|v| v.is_finite());
        (finite && n.is_finite() && n > 0.0)
            .then(|| Self { point: self.point, normal: self.normal.map(|v| v / n) })
    }

    /// The plane through the camera's target facing the view: it hides what lies between the
    /// eye and the target's plane.
    pub fn facing(camera: &ViewCamera) -> Option<Self> {
        let normal = std::array::from_fn(|i| camera.target[i] - camera.eye[i]);
        Self { point: camera.target, normal }.checked()
    }

    /// The signed distance of `p` along the normal (as a part of the normal's length): at or
    /// above 0 the point is kept.
    pub fn side(&self, p: [f64; 3]) -> f64 {
        (0..3).map(|i| (p[i] - self.point[i]) * self.normal[i]).sum()
    }

    /// The point is kept (on the plane or on the side the normal points to).
    pub fn keeps(&self, p: [f64; 3]) -> bool {
        self.side(p) >= 0.0
    }
}

/// The state of one view: what it shows, from where, and what is selected.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ViewState {
    pub camera: ViewCamera,
    /// The products shown, in drawing order. Layers are drawn together only when the engine
    /// says that their frames agree.
    #[serde(default)]
    pub products: Vec<ShownProduct>,
    /// The selected items, as keys of their product (`block:index`, image ids).
    #[serde(default)]
    pub selection: Vec<String>,
    /// What the points of a dense cloud are coloured by.
    #[serde(default)]
    pub point_colour: PointColour,
    /// How the faces of a surface are drawn.
    #[serde(default)]
    pub surface: SurfaceDisplay,
    /// The section cut, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut: Option<CutPlane>,
    /// The inside view: the camera stands at its eye inside a closed shape (a cave, a tunnel),
    /// the turn looks around from there and the wheel walks. Both sides of every face are drawn
    /// in any mode.
    #[serde(default)]
    pub inside: bool,
}

/// A view action: a change of one view's state. Every action has the same effect from the
/// GUI, the CLI (which takes the view state as input and returns the new one) and MCP.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewAction {
    /// Show a product in the view (it does not become current); `alone` hides the others first.
    Show {
        product: ShownProduct,
        #[serde(default)]
        alone: bool,
    },
    /// Stop showing a product.
    Hide { header: String },
    /// Move the camera.
    Camera { camera: ViewCamera },
    /// Turn the model about the target: `right_deg` about the screen's up (positive turns the
    /// model to the right, as a drag to the right does), then `up_deg` toward the viewer
    /// (positive raises the eye, as a drag down does), kept within the turntable's pitch limit.
    Orbit { right_deg: f64, up_deg: f64 },
    /// Move the eye toward the target: `factor` 2 halves the distance, 0.5 doubles it.
    Zoom { factor: f64 },
    /// A fixed axis view about the same target at the same distance (the keys 1, 3, 7).
    Axis { axis: AxisView },
    /// Replace the selection.
    Select { keys: Vec<String> },
    /// Colour the points of a dense cloud by `by`.
    PointColour { by: PointColour },
    /// Draw the faces of a surface in the mode `by`.
    SurfaceDisplay { by: SurfaceDisplay },
    /// Set the section cut (none: no cut). A cut that is not valid leaves the view.
    Cut { cut: Option<CutPlane> },
    /// Turn the inside view on or off: on, the eye steps to the target looking the same way;
    /// off, it steps back out ([`moves::step_in`], [`moves::step_out`]).
    Inside { on: bool },
}

impl ViewState {
    /// Applies a view action. A product shown twice is shown once; a move that cannot be made
    /// (a zoom factor that is not positive, a degenerate camera) leaves the camera.
    pub fn apply(&mut self, action: ViewAction) {
        match action {
            ViewAction::Show { product, alone } => {
                if alone {
                    self.products.retain(|p| p.header == product.header);
                }
                if !self.products.iter().any(|p| p.header == product.header) {
                    self.products.push(product);
                }
            }
            ViewAction::Hide { header } => self.products.retain(|p| p.header != header),
            ViewAction::Camera { camera } => self.camera = camera,
            ViewAction::Orbit { right_deg, up_deg } => {
                let per_px = moves::TURNTABLE_PER_PX;
                let (dx, dy) = (right_deg.to_radians() / per_px, up_deg.to_radians() / per_px);
                if dx.is_finite() && dy.is_finite() {
                    self.camera = if self.inside {
                        moves::look_around(&self.camera, dx, dy, self.camera.up)
                    } else {
                        moves::turntable(&self.camera, dx, dy, self.camera.up)
                    };
                }
            }
            ViewAction::Zoom { factor } => {
                if factor.is_finite() && factor > 0.0 {
                    self.camera = if self.inside {
                        moves::walk(&self.camera, factor.ln() / moves::ZOOM_PER_NOTCH.ln())
                    } else {
                        moves::dolly(&self.camera, factor.ln())
                    };
                }
            }
            ViewAction::Axis { axis } => self.camera = moves::axis_view(&self.camera, axis, None),
            ViewAction::Select { keys } => self.selection = keys,
            ViewAction::PointColour { by } => self.point_colour = by,
            ViewAction::SurfaceDisplay { by } => self.surface = by,
            ViewAction::Cut { cut: None } => self.cut = None,
            ViewAction::Cut { cut: Some(cut) } => {
                if let Some(cut) = cut.checked() {
                    self.cut = Some(cut);
                }
            }
            ViewAction::Inside { on } => {
                if on != self.inside {
                    self.camera =
                        if on { moves::step_in(&self.camera) } else { moves::step_out(&self.camera) };
                    self.inside = on;
                }
            }
        }
    }
}

fn default_width() -> u32 {
    800
}

fn default_height() -> u32 {
    600
}

/// A view command: a view action, or a read of the view, on the view of one project. `state`
/// is the view to start from: the CLI gives it (none: an empty view with the default camera);
/// an MCP session starts from its own view of the project when the call gives none. Each answer
/// is a [`ViewResult`] with the new state. A view command makes no revision and changes no
/// product; `view.render` writes only its image file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewCommand {
    /// Show a product of the project (by its header) in the view; it does not become current.
    /// `alone` hides the other products first.
    ViewShow {
        project: PathBuf,
        product: String,
        #[serde(default)]
        alone: bool,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Stop showing a product (by its header).
    ViewHide {
        project: PathBuf,
        product: String,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Set the camera.
    ViewCamera {
        project: PathBuf,
        camera: ViewCamera,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Turn the model about the target by degrees (see [`ViewAction::Orbit`]).
    ViewOrbit {
        project: PathBuf,
        #[serde(default)]
        right_deg: f64,
        #[serde(default)]
        up_deg: f64,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Move the eye toward the target: `factor` 2 halves the distance, 0.5 doubles it.
    ViewZoom {
        project: PathBuf,
        factor: f64,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// A fixed axis view (`front`, `back`, `right`, `left`, `top`, `bottom`).
    ViewAxis {
        project: PathBuf,
        axis: AxisView,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Frame the drawn products: the camera that shows all of them, from the same direction.
    ViewFit {
        project: PathBuf,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Replace the selection.
    ViewSelect {
        project: PathBuf,
        keys: Vec<String>,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Colour the points of the dense clouds of the view by `points` (`colour`, `confidence`,
    /// `height`), and draw the faces of its surfaces as `surface` (`plain`, `shaded`, `wire`); at
    /// least one of the two. A mode whose data a shown product does not have is refused with
    /// the reason.
    ViewMode {
        project: PathBuf,
        #[serde(default)]
        points: Option<PointColour>,
        #[serde(default)]
        surface: Option<SurfaceDisplay>,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Set the section cut: the plane through `point` with the normal `normal` (toward the side
    /// kept). With neither, the plane through the target facing the view; `off` removes the cut.
    ViewCut {
        project: PathBuf,
        #[serde(default)]
        point: Option<[f64; 3]>,
        #[serde(default)]
        normal: Option<[f64; 3]>,
        #[serde(default)]
        off: bool,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Turn the inside view on (the eye steps to the target) or off (it steps back out).
    ViewInside {
        project: PathBuf,
        on: bool,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// The view and what it draws of each shown product: the vertices read, whether it is drawn
    /// (its frame agrees with the view's), and why it shows less.
    ViewState {
        project: PathBuf,
        #[serde(default)]
        state: Option<ViewState>,
    },
    /// Render the view to a PNG image of `width` × `height` pixels at `out`, as the 3D view
    /// draws it: an agent looks at what the view shows.
    ViewRender {
        project: PathBuf,
        out: PathBuf,
        #[serde(default = "default_width")]
        width: u32,
        #[serde(default = "default_height")]
        height: u32,
        #[serde(default)]
        state: Option<ViewState>,
    },
}

impl ViewCommand {
    /// The registry id (`view.show`).
    pub fn id(&self) -> &'static str {
        match self {
            ViewCommand::ViewShow { .. } => "view.show",
            ViewCommand::ViewHide { .. } => "view.hide",
            ViewCommand::ViewCamera { .. } => "view.camera",
            ViewCommand::ViewOrbit { .. } => "view.orbit",
            ViewCommand::ViewZoom { .. } => "view.zoom",
            ViewCommand::ViewAxis { .. } => "view.axis",
            ViewCommand::ViewFit { .. } => "view.fit",
            ViewCommand::ViewSelect { .. } => "view.select",
            ViewCommand::ViewMode { .. } => "view.mode",
            ViewCommand::ViewCut { .. } => "view.cut",
            ViewCommand::ViewInside { .. } => "view.inside",
            ViewCommand::ViewState { .. } => "view.state",
            ViewCommand::ViewRender { .. } => "view.render",
        }
    }

    /// The project whose view it acts on.
    pub fn project(&self) -> &Path {
        match self {
            ViewCommand::ViewShow { project, .. }
            | ViewCommand::ViewHide { project, .. }
            | ViewCommand::ViewCamera { project, .. }
            | ViewCommand::ViewOrbit { project, .. }
            | ViewCommand::ViewZoom { project, .. }
            | ViewCommand::ViewAxis { project, .. }
            | ViewCommand::ViewFit { project, .. }
            | ViewCommand::ViewSelect { project, .. }
            | ViewCommand::ViewMode { project, .. }
            | ViewCommand::ViewCut { project, .. }
            | ViewCommand::ViewInside { project, .. }
            | ViewCommand::ViewState { project, .. }
            | ViewCommand::ViewRender { project, .. } => project,
        }
    }

    /// The view state the call gives, taken out of the command.
    pub fn take_state(&mut self) -> Option<ViewState> {
        match self {
            ViewCommand::ViewShow { state, .. }
            | ViewCommand::ViewHide { state, .. }
            | ViewCommand::ViewCamera { state, .. }
            | ViewCommand::ViewOrbit { state, .. }
            | ViewCommand::ViewZoom { state, .. }
            | ViewCommand::ViewAxis { state, .. }
            | ViewCommand::ViewFit { state, .. }
            | ViewCommand::ViewSelect { state, .. }
            | ViewCommand::ViewMode { state, .. }
            | ViewCommand::ViewCut { state, .. }
            | ViewCommand::ViewInside { state, .. }
            | ViewCommand::ViewState { state, .. }
            | ViewCommand::ViewRender { state, .. } => state.take(),
        }
    }

    /// The view action of a command that needs no product data, applied as is; none for the
    /// commands that read the products (show, fit, mode, state, render). The cut of `view.cut`
    /// is taken on `camera` (the view's) when the command gives no plane.
    pub fn action(&self, camera: &ViewCamera) -> Option<ViewAction> {
        Some(match self {
            ViewCommand::ViewHide { product, .. } => ViewAction::Hide { header: product.clone() },
            ViewCommand::ViewCamera { camera, .. } => ViewAction::Camera { camera: *camera },
            ViewCommand::ViewOrbit { right_deg, up_deg, .. } => {
                ViewAction::Orbit { right_deg: *right_deg, up_deg: *up_deg }
            }
            ViewCommand::ViewZoom { factor, .. } => ViewAction::Zoom { factor: *factor },
            ViewCommand::ViewAxis { axis, .. } => ViewAction::Axis { axis: *axis },
            ViewCommand::ViewSelect { keys, .. } => ViewAction::Select { keys: keys.clone() },
            ViewCommand::ViewCut { off: true, .. } => ViewAction::Cut { cut: None },
            ViewCommand::ViewCut { point, normal, .. } => {
                let facing = CutPlane::facing(camera);
                let point = point.or(facing.map(|c| c.point));
                let normal = normal.or(facing.map(|c| c.normal));
                ViewAction::Cut { cut: point.zip(normal).map(|(point, normal)| CutPlane { point, normal }) }
            }
            ViewCommand::ViewInside { on, .. } => ViewAction::Inside { on: *on },
            _ => return None,
        })
    }
}

/// What a view draws of one shown product.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerReport {
    pub header: String,
    pub kind: String,
    pub frame: String,
    /// The vertices read (points, line ends and triangle corners).
    pub vertices: u64,
    /// It is drawn: its frame agrees with the view's (the first shown product's).
    pub drawn: bool,
    /// Why it is not drawn, or why it shows less than the product holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// What its points are coloured by, with the ends of the scale and its unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colours: Option<String>,
}

/// The image `view.render` wrote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageReport {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    /// The pixels that something was drawn on (not the background).
    pub drawn_pixels: u64,
    /// The adapter that drew it (a software one where there is no GPU).
    pub adapter: String,
}

/// The answer of a view command: the new view state, and what the view draws of each product
/// when the command read them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewResult {
    /// The registry id of the command.
    pub command: String,
    pub status: Status,
    #[serde(default)]
    pub reasons: Vec<String>,
    /// The view after the command (unchanged when it was refused).
    pub state: ViewState,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<LayerReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageReport>,
}

impl ViewResult {
    /// A result of `command` with `state` and no reasons.
    pub fn new(command: &str, status: Status, state: ViewState) -> Self {
        Self { command: command.into(), status, reasons: Vec::new(), state, layers: Vec::new(), image: None }
    }
}

/// The JSON Schema of every view command (tagged by `command`), generated from [`ViewCommand`].
pub fn view_schema() -> serde_json::Value {
    schemars::schema_for!(ViewCommand).to_value()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn product(header: &str) -> ShownProduct {
        ShownProduct { header: header.into(), kind: "surface".into(), frame: "f".into() }
    }

    fn distance(c: &ViewCamera) -> f64 {
        (0..3).map(|i| (c.eye[i] - c.target[i]).powi(2)).sum::<f64>().sqrt()
    }

    /// Each action changes the view state as the mouse does: a product is shown once, `alone`
    /// keeps it only, a hide drops it; an orbit keeps the target and the distance and turns the
    /// eye the way the drag does; a zoom by 2 halves the distance and a non-positive one changes
    /// nothing; an axis view looks along the axis; a selection replaces the last.
    #[test]
    fn each_view_action_changes_the_state_as_the_mouse_does() {
        let mut s = ViewState::default();
        for h in ["a", "b", "a"] {
            s.apply(ViewAction::Show { product: product(h), alone: false });
        }
        assert_eq!(s.products.iter().map(|p| p.header.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        s.apply(ViewAction::Show { product: product("c"), alone: true });
        assert_eq!(s.products, [product("c")]);
        s.apply(ViewAction::Hide { header: "c".into() });
        assert!(s.products.is_empty());

        let front =
            ViewCamera { eye: [0.0, -10.0, 0.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 40.0 };
        s.apply(ViewAction::Camera { camera: front });
        s.apply(ViewAction::Orbit { right_deg: 90.0, up_deg: 0.0 });
        assert!((distance(&s.camera) - 10.0).abs() < 1e-9 && s.camera.target == [0.0; 3]);
        // The model turns right by a quarter: the eye goes to the left side (−x).
        assert!(s.camera.eye[0] < -9.99, "{:?}", s.camera.eye);
        s.apply(ViewAction::Orbit { right_deg: 0.0, up_deg: 30.0 });
        assert!((s.camera.eye[2] - 5.0).abs() < 1e-9, "the eye is raised by 30°: {:?}", s.camera.eye);
        s.apply(ViewAction::Zoom { factor: 2.0 });
        assert!((distance(&s.camera) - 5.0).abs() < 1e-9);
        let before = s.camera;
        s.apply(ViewAction::Zoom { factor: 0.0 });
        assert_eq!(s.camera, before);
        s.apply(ViewAction::Axis { axis: AxisView::Top });
        assert!((s.camera.eye[2] - 5.0).abs() < 1e-9 && s.camera.eye[0].abs() < 1e-9);
        s.apply(ViewAction::Select { keys: vec!["0:1".into()] });
        assert_eq!(s.selection, ["0:1"]);
    }

    /// The inside view steps the eye to the target and back out to the same camera; inside, a
    /// turn keeps the eye where it stands and a zoom moves the eye and the target together. A
    /// cut that faces the view keeps the far side of the target's plane; a cut that is not valid
    /// leaves the last one.
    #[test]
    fn the_inside_view_and_the_cut_change_the_state_as_the_tools_do() {
        let front =
            ViewCamera { eye: [0.0, -10.0, 0.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 40.0 };
        let mut s = ViewState { camera: front, ..ViewState::default() };
        s.apply(ViewAction::Inside { on: true });
        assert!(s.inside && s.camera.eye == [0.0; 3] && s.camera.target == [0.0, 10.0, 0.0]);
        let stepped = s.camera;
        s.apply(ViewAction::Orbit { right_deg: 30.0, up_deg: 10.0 });
        assert!(s.camera.eye == [0.0; 3] && (distance(&s.camera) - 10.0).abs() < 1e-9, "{:?}", s.camera);
        // The scene follows the pointer: a drag right and down turns the view left and up.
        assert!(s.camera.target[0] < -1.0 && s.camera.target[2] > 0.5, "{:?}", s.camera);
        s.apply(ViewAction::Camera { camera: stepped });
        s.apply(ViewAction::Zoom { factor: 2.0 });
        assert!(
            (s.camera.eye[1] - 10.0 * 2f64.ln()).abs() < 1e-9 && (distance(&s.camera) - 10.0).abs() < 1e-9,
            "{:?}",
            s.camera
        );
        s.apply(ViewAction::Zoom { factor: 0.5 });
        s.apply(ViewAction::Inside { on: false });
        assert!(!s.inside);
        assert!((0..3).all(|i| (s.camera.eye[i] - front.eye[i]).abs() < 1e-9), "{:?}", s.camera);

        let command =
            ViewCommand::ViewCut { project: "/p".into(), point: None, normal: None, off: false, state: None };
        s.apply(command.action(&s.camera).unwrap_or_else(|| panic!()));
        let cut = s.cut.unwrap_or_else(|| panic!());
        assert!(cut.keeps([0.0, 1.0, 0.0]) && !cut.keeps([0.0, -1.0, 0.0]), "{cut:?}");
        s.apply(ViewAction::Cut { cut: Some(CutPlane { point: [0.0; 3], normal: [0.0; 3] }) });
        assert_eq!(s.cut, Some(cut));
        s.apply(ViewAction::Cut { cut: None });
        assert_eq!(s.cut, None);
    }

    /// A CLI call gives its state as JSON: a state with only a camera reads, and a command
    /// with a mistyped field is refused rather than ignored.
    #[test]
    fn a_view_command_reads_its_state_and_refuses_unknown_fields() {
        let c: ViewCommand = serde_json::from_value(serde_json::json!({
            "command": "view_zoom", "project": "/p", "factor": 2.0,
            "state": {"camera": {"eye": [0, -1, 0], "target": [0, 0, 0], "up": [0, 0, 1], "fov_deg": 50}}
        }))
        .expect("reads");
        assert_eq!(c.id(), "view.zoom");
        let bad = serde_json::json!({"command": "view_zoom", "project": "/p", "factr": 2.0});
        assert!(serde_json::from_value::<ViewCommand>(bad).is_err());
    }
}
