//! Mouse and key navigation of the 3D view (app subplan §6.6; facts UI-006, UI-039, UI-067).
//!
//! The conventions follow the reference: a trackball turns the model with the left button, the
//! right or middle button pans, the wheel zooms, a double click re-centres on the clicked point,
//! and number keys give fixed axis views (`0` resets the view to the shown products). Two
//! differences are on purpose (the plan check of UI-006): the wheel zooms to the pointer, not to
//! the view centre, and the trackball is our own (a turn about the view-plane axis normal to the
//! drag, by the angle of the drag length). Like the reference trackball, the turn depends only on
//! the press point and the current pointer, never on the path: each drag starts again from the
//! camera at the press.
//!
//! Every function is a pure change of a [`ViewCamera`]; the 3D view pane applies it as the view
//! action `Camera` (it makes no revision and changes no product).
//!
//! **Two modes** (owner, pxc-l94; app subplan §6.6 "Two orbit modes"). [`Mode::Classic`], the
//! default, is the reference's conventions above. [`Mode::Craft`] is the navigation of the other
//! Craft apps (the orbit camera of craft-mesh-ops and the 3D views built on it): a turntable with
//! a fixed up axis (the model frame's Z), the pitch held inside ±89°, the right button or
//! Alt+left turning, the middle button or Ctrl+Alt+left moving, the wheel and Alt+right dollying
//! toward the target. Both modes change the same [`ViewCamera`], so a switch keeps the view. The
//! Craft moves are written here on that camera in `f64` rather than through the shared
//! `OrbitCamera`: that one is `f32` with a Y up axis and no roll, so a frame in large
//! coordinates would lose precision and a switch from a rolled trackball view would jump. The
//! constants are the shared camera's. [`move_of`] is the table of each mode: which gesture
//! makes which move; the double click and the keys are the same in both.

use parallaxcraft_commands::view::ViewCamera;
use serde::{Deserialize, Serialize};

/// The navigation mode of the 3D view: a user setting, saved with the app's settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// The reference's conventions: trackball on the left button, zoom to the pointer.
    #[default]
    Classic,
    /// The Craft apps' conventions: turntable about a fixed up axis, dolly to the target.
    Craft,
}

impl Mode {
    /// Both modes, in the order the menu lists them.
    pub const ALL: [Mode; 2] = [Mode::Classic, Mode::Craft];

    /// The name the menu shows.
    pub fn label(self) -> &'static str {
        match self {
            Mode::Classic => "Classic",
            Mode::Craft => "Craft",
        }
    }

    /// The mouse lines of the Help menu for this mode (the keys follow them, the same in both).
    pub fn help(self) -> &'static [&'static str] {
        match self {
            Mode::Classic => &[
                "Left button drag: turn the model (trackball).",
                "Right or middle button drag: move the model.",
                "Wheel: zoom to the pointer.",
            ],
            Mode::Craft => &[
                "Right button drag, or Alt and left button drag: turn about the up axis.",
                "Middle button drag, or Ctrl, Alt and left button drag: move the model.",
                "Wheel, or Alt and right button drag: move closer to the view centre.",
                "Left button drag: select the points and cameras in a rectangle (Shift adds, Ctrl takes out).",
            ],
        }
    }
}

/// A mouse button of a drag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
}

/// The modifier keys held during a gesture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Keys {
    pub alt: bool,
    pub ctrl: bool,
    pub shift: bool,
}

/// A mouse gesture over the 3D view, in screen pixels (y down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gesture {
    /// A drag: `from_press` is the pointer's offset from the press point, `delta` its move in
    /// this frame.
    Drag { button: Button, keys: Keys, from_press: (f64, f64), delta: (f64, f64) },
    /// The wheel: `points` of scroll (positive: away from the user, closer), the pointer at `at`
    /// from the viewport centre.
    Wheel { keys: Keys, points: f64, at: (f64, f64) },
}

/// The camera move a gesture makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// [`orbit`], from the camera at the press.
    Trackball,
    /// [`turntable`], from the camera at the press.
    Turntable,
    /// [`pan`] by this frame's move.
    Pan,
    /// [`zoom`] to the pointer by the wheel.
    ZoomToPointer,
    /// [`dolly`] to the target by the wheel.
    DollyWheel,
    /// [`dolly`] to the target by this frame's vertical move.
    DollyDrag,
}

/// The table of each mode: the move a gesture makes, none when the mode gives it no move.
pub fn move_of(mode: Mode, gesture: &Gesture) -> Option<Move> {
    match (mode, gesture) {
        (Mode::Classic, Gesture::Drag { button: Button::Left, .. }) => Some(Move::Trackball),
        (Mode::Classic, Gesture::Drag { .. }) => Some(Move::Pan),
        (Mode::Classic, Gesture::Wheel { .. }) => Some(Move::ZoomToPointer),
        (Mode::Craft, Gesture::Drag { button, keys, .. }) => {
            match (button, keys.alt, keys.ctrl, keys.shift) {
                (Button::Middle, ..) => Some(Move::Pan),
                (Button::Left, true, true, _) => Some(Move::Pan),
                (Button::Left, true, false, _) => Some(Move::Turntable),
                (Button::Right, true, ..) => Some(Move::DollyDrag),
                (Button::Right, false, _, false) => Some(Move::Turntable),
                // The left button alone is the tool's (selection), Shift+right is not a camera move.
                _ => None,
            }
        }
        (Mode::Craft, Gesture::Wheel { .. }) => Some(Move::DollyWheel),
    }
}

/// The camera after `gesture` in `mode`: `at_press` is the camera when the drag began (the
/// turning moves start again from it each frame), `camera` the current one, `height_px` the
/// viewport height and `up_axis` the fixed up axis of the turntable. In the inside view
/// (`inside`) a turn looks around from the eye ([`look_around`]) and the wheel and the dolly
/// drag walk ([`walk`]); the same gestures make them in both modes.
pub fn navigate(
    mode: Mode,
    gesture: &Gesture,
    at_press: &ViewCamera,
    camera: &ViewCamera,
    height_px: f64,
    up_axis: V3,
    inside: bool,
) -> Option<ViewCamera> {
    let step = move_of(mode, gesture)?;
    if inside {
        return match (step, *gesture) {
            (Move::Trackball | Move::Turntable, Gesture::Drag { from_press: (x, y), .. }) => {
                Some(look_around(at_press, x, y, up_axis))
            }
            (Move::ZoomToPointer | Move::DollyWheel, Gesture::Wheel { points, .. }) => {
                Some(walk(camera, points / POINTS_PER_NOTCH))
            }
            (Move::DollyDrag, Gesture::Drag { delta: (_, y), .. }) => {
                Some(walk(camera, -y / POINTS_PER_NOTCH))
            }
            (Move::Pan, Gesture::Drag { delta: (x, y), .. }) => Some(pan(camera, x, y, height_px)),
            _ => None,
        };
    }
    let moved = match (step, *gesture) {
        (Move::Trackball, Gesture::Drag { from_press: (x, y), .. }) => orbit(at_press, x, y),
        (Move::Turntable, Gesture::Drag { from_press: (x, y), .. }) => turntable(at_press, x, y, up_axis),
        (Move::Pan, Gesture::Drag { delta: (x, y), .. }) => pan(camera, x, y, height_px),
        (Move::ZoomToPointer, Gesture::Wheel { points, at: (x, y), .. }) => {
            zoom(camera, points / POINTS_PER_NOTCH, x, y, height_px)
        }
        (Move::DollyWheel, Gesture::Wheel { points, .. }) => dolly(camera, points * DOLLY_PER_WHEEL_POINT),
        (Move::DollyDrag, Gesture::Drag { delta: (_, y), .. }) => dolly(camera, -y * DOLLY_PER_DRAG_PX),
        _ => return None,
    };
    Some(moved)
}

/// The scroll of one wheel notch, in egui points.
pub const POINTS_PER_NOTCH: f64 = 50.0;

/// The dolly exponent per point of wheel scroll (the shared camera's wheel: 0.0025).
pub const DOLLY_PER_WHEEL_POINT: f64 = 0.0025;

/// The dolly exponent per pixel of an Alt+right drag (the shared camera's 0.01).
pub const DOLLY_PER_DRAG_PX: f64 = 0.01;

pub use parallaxcraft_commands::moves::*;

#[cfg(test)]
mod tests {
    use super::*;

    fn front() -> ViewCamera {
        ViewCamera { eye: [0.0, -10.0, 0.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 30.0 }
    }

    /// The same gestures, through the table of each mode: one row per gesture, the move of
    /// Classic and the move of Craft.
    #[test]
    fn each_mode_maps_the_same_gestures_to_its_own_moves() {
        let none = Keys::default();
        let alt = Keys { alt: true, ..none };
        let ctrl_alt = Keys { alt: true, ctrl: true, ..none };
        let shift = Keys { shift: true, ..none };
        let drag = |button, keys| Gesture::Drag { button, keys, from_press: (5.0, 0.0), delta: (5.0, 0.0) };
        use Button::{Left, Middle, Right};
        use Move::*;
        let table: [(Gesture, Option<Move>, Option<Move>); 9] = [
            (drag(Left, none), Some(Trackball), None),
            (drag(Left, alt), Some(Trackball), Some(Turntable)),
            (drag(Left, ctrl_alt), Some(Trackball), Some(Pan)),
            (drag(Right, none), Some(Pan), Some(Turntable)),
            (drag(Right, alt), Some(Pan), Some(DollyDrag)),
            (drag(Right, shift), Some(Pan), None),
            (drag(Middle, none), Some(Pan), Some(Pan)),
            (drag(Middle, alt), Some(Pan), Some(Pan)),
            (
                Gesture::Wheel { keys: none, points: 50.0, at: (0.0, 0.0) },
                Some(ZoomToPointer),
                Some(DollyWheel),
            ),
        ];
        for (gesture, classic, craft) in table {
            assert_eq!(move_of(Mode::Classic, &gesture), classic, "classic: {gesture:?}");
            assert_eq!(move_of(Mode::Craft, &gesture), craft, "craft: {gesture:?}");
        }
        // The wheel goes closer in both modes; Classic toward the pointer, Craft toward the target.
        let c = front();
        let wheel = Gesture::Wheel { keys: none, points: 50.0, at: (100.0, 0.0) };
        let classic = navigate(Mode::Classic, &wheel, &c, &c, 600.0, [0.0, 0.0, 1.0], false).expect("a move");
        let craft = navigate(Mode::Craft, &wheel, &c, &c, 600.0, [0.0, 0.0, 1.0], false).expect("a move");
        assert!(classic.target[0] > 0.0, "the classic zoom goes toward the pointer: {:?}", classic.target);
        assert_eq!(craft.target, c.target, "the craft dolly keeps the target");
        assert!(
            (craft.eye[1] + 10.0 * (-50.0 * DOLLY_PER_WHEEL_POINT).exp()).abs() < 1e-12,
            "{:?}",
            craft.eye
        );
    }
}
