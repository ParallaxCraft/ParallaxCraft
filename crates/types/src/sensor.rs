//! The shared sensor schema: one calibration that images share (plans/fv/sparse.md §5.1, §5.6).
//!
//! The calibration terms of the frame model are stored here as plain values, so that layer 1
//! schemas and format code use them with no dependency on `parallaxcraft-camera`, which owns
//! the projection equations.

use serde::{Deserialize, Serialize};

use crate::SensorId;

/// The camera model of a sensor, with a stable model id in its text form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraModelKind {
    /// The frame camera with radial and tangential distortion (13 terms).
    #[default]
    Frame,
    /// The fisheye camera: the equidistant model with the polynomial of Kannala and Brandt on
    /// the field angle θ (f, cx, cy, k1 to k4, p1, p2, b1, b2), also past 90° from the axis.
    Fisheye,
}

impl CameraModelKind {
    /// The terms of the model, in the stored order. A term outside this list is 0 in a
    /// calibration of the model; a calibration that sets it is refused.
    pub fn terms(self) -> &'static [FrameTerm] {
        match self {
            CameraModelKind::Frame => &FrameTerm::ALL,
            CameraModelKind::Fisheye => &[
                FrameTerm::F,
                FrameTerm::Cx,
                FrameTerm::Cy,
                FrameTerm::K1,
                FrameTerm::K2,
                FrameTerm::K3,
                FrameTerm::K4,
                FrameTerm::P1,
                FrameTerm::P2,
                FrameTerm::B1,
                FrameTerm::B2,
            ],
        }
    }

    /// Whether this is the frame model: records that gained a model field skip it then, so
    /// their stored bytes stay those of before the fisheye model.
    pub fn is_frame(&self) -> bool {
        *self == CameraModelKind::Frame
    }

    /// The stable model id, as stored (`frame`, `fisheye`).
    pub fn id(self) -> &'static str {
        match self {
            CameraModelKind::Frame => "frame",
            CameraModelKind::Fisheye => "fisheye",
        }
    }
}

/// The medium the images of a sensor were captured through (plans/fv/sparse.md §5.8). Not a
/// setting before M2-15 adds its command; M2 and M3 use this one field.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMedium {
    /// Not known (the default).
    #[default]
    Unknown,
    /// Air.
    Air,
    /// Water, behind a housing.
    Water,
}

/// One calibration term of the frame model, in the stored order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameTerm {
    F,
    Cx,
    Cy,
    K1,
    K2,
    K3,
    K4,
    P1,
    P2,
    P3,
    P4,
    B1,
    B2,
}

impl FrameTerm {
    /// All 13 terms in the stored order (the parameter order of derivatives and covariances).
    pub const ALL: [FrameTerm; 13] = [
        FrameTerm::F,
        FrameTerm::Cx,
        FrameTerm::Cy,
        FrameTerm::K1,
        FrameTerm::K2,
        FrameTerm::K3,
        FrameTerm::K4,
        FrameTerm::P1,
        FrameTerm::P2,
        FrameTerm::P3,
        FrameTerm::P4,
        FrameTerm::B1,
        FrameTerm::B2,
    ];

    /// The index of the term in [`FrameTerm::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// The stored name of the term (`f`, `cx`, `k1`, ...).
    pub fn name(self) -> &'static str {
        match self {
            FrameTerm::F => "f",
            FrameTerm::Cx => "cx",
            FrameTerm::Cy => "cy",
            FrameTerm::K1 => "k1",
            FrameTerm::K2 => "k2",
            FrameTerm::K3 => "k3",
            FrameTerm::K4 => "k4",
            FrameTerm::P1 => "p1",
            FrameTerm::P2 => "p2",
            FrameTerm::P3 => "p3",
            FrameTerm::P4 => "p4",
            FrameTerm::B1 => "b1",
            FrameTerm::B2 => "b2",
        }
    }

    /// The term of a stored name; an unknown name is `None` (a calibration that names it is
    /// refused).
    pub fn from_name(name: &str) -> Option<Self> {
        FrameTerm::ALL.into_iter().find(|t| t.name() == name)
    }

    /// The saved state of the term when nothing else sets it: f, cx, cy, k1 to k3, p1, p2 are
    /// free; k4, p3, p4, b1, b2 are fixed by default (plans/fv/sparse.md §5.6).
    pub fn default_state(self) -> TermState {
        match self {
            FrameTerm::K4 | FrameTerm::P3 | FrameTerm::P4 | FrameTerm::B1 | FrameTerm::B2 => {
                TermState::FixedByDefault
            }
            _ => TermState::Free,
        }
    }
}

/// The values of the 13 terms of the frame model. f, cx, cy, b1, b2 are in pixels of the
/// stored grid; the k and p terms have no unit. cx, cy are offsets from the image centre: the
/// principal point in the pixel frame is (w/2 − 0.5 + cx, h/2 − 0.5 + cy). f is the y focal
/// length; the x focal length is f + b1; p1 goes with x (the equations are in the documents of
/// `parallaxcraft-camera`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameTerms {
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub k4: f64,
    pub p1: f64,
    pub p2: f64,
    pub p3: f64,
    pub p4: f64,
    pub b1: f64,
    pub b2: f64,
}

impl FrameTerms {
    /// A calibration with focal length `f` and nothing else.
    pub fn pinhole(f: f64) -> Self {
        Self { f, ..Self::default() }
    }

    /// The values in the order of [`FrameTerm::ALL`].
    pub fn to_array(&self) -> [f64; 13] {
        [
            self.f, self.cx, self.cy, self.k1, self.k2, self.k3, self.k4, self.p1, self.p2, self.p3, self.p4,
            self.b1, self.b2,
        ]
    }

    /// The values from the order of [`FrameTerm::ALL`].
    pub fn from_array(v: [f64; 13]) -> Self {
        let [f, cx, cy, k1, k2, k3, k4, p1, p2, p3, p4, b1, b2] = v;
        Self { f, cx, cy, k1, k2, k3, k4, p1, p2, p3, p4, b1, b2 }
    }

    /// The value of one term.
    pub fn get(&self, term: FrameTerm) -> f64 {
        self.to_array()[term.index()]
    }
}

/// The saved state of one calibration term (plans/fv/sparse.md §5.6). A state of one solve
/// ([`EffectiveTermState`]) never changes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TermState {
    /// Free; its start comes from the start-value rules.
    Free,
    /// Free from a given start value (a calibration file or a user value), which is kept
    /// unchanged as the start through alignment, optimisation, and reload.
    FreeFromGivenStart,
    /// Fixed at a given value by the user: it keeps that value exactly.
    FixedByUser,
    /// Fixed at a given value by default.
    FixedByDefault,
}

/// The state of a term in one solve, with the reason when it was not estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectiveTermState {
    Estimated,
    FixedByUser,
    FixedByDefault,
    HeldNotObservable,
    NotAdjustedOutsideSolveScope,
    NotAdjustedObservabilityNotEstablished,
}

/// The saved states of the 13 terms, in the order of [`FrameTerm::ALL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FrameTermStates(pub [TermState; 13]);

impl Default for FrameTermStates {
    fn default() -> Self {
        Self(FrameTerm::ALL.map(FrameTerm::default_state))
    }
}

impl FrameTermStates {
    /// The state of one term.
    pub fn get(&self, term: FrameTerm) -> TermState {
        self.0[term.index()]
    }
}

/// Where the start calibration of a sensor came from, highest precedence first
/// (plans/fv/sparse.md §5.1 "Start values").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StartSource {
    /// Values the user gave or fixed.
    User,
    /// A full start calibration from metadata (for example DJI DewarpData); its terms stay
    /// together.
    MetadataCalibration,
    /// Rule 1: the focal length and both focal-plane resolutions.
    FocalPlaneResolution,
    /// Rule 2: the 35 mm equivalent on the image diagonal.
    Exif35mm,
    /// Rule 3: a lens preset the user picked.
    LensPreset,
    /// Rule 3: the field-of-view search of the match stage.
    FieldOfViewSearch,
    /// No focal length yet ("no focal length").
    NoFocalLength,
}

/// The metadata values that group images into sensors (plans/fv/sparse.md §5.1 "Sensor
/// groups"). Values are compared exactly: a number from an Exif rational is the correctly
/// rounded quotient, so two encodings of one rational give the same bits. No tolerance.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorKey {
    pub make: Option<String>,
    pub model: Option<String>,
    pub body_serial: Option<String>,
    pub lens_serial: Option<String>,
    pub lens_model: Option<String>,
    /// Width of the stored pixel grid.
    pub width: u32,
    /// Height of the stored pixel grid.
    pub height: u32,
    pub band_count: u8,
    pub bit_depth: u8,
    /// The focal length from metadata, in millimetres, as read (digital zoom included).
    pub focal_length_mm: Option<f64>,
    /// The 35 mm equivalent focal length from metadata, in millimetres.
    pub focal_length_35mm: Option<f64>,
    /// The pixel size from metadata (focal-plane resolution), in millimetres, x and y.
    pub pixel_size_mm: Option<[f64; 2]>,
    /// The digital zoom ratio from metadata, when one acts (not 0, not within 0.5 % of 1): a
    /// zoom step is its own sensor.
    #[serde(default)]
    pub digital_zoom: Option<f64>,
    /// The full start calibration from metadata (DJI DewarpData and the like), in the terms of
    /// the frame model: two different calibrations never share a sensor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_calibration: Option<FrameTerms>,
}

/// A sensor: one calibration that a group of images shares.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sensor {
    pub id: SensorId,
    /// A label unique in the project.
    pub label: String,
    pub model: CameraModelKind,
    pub medium: CaptureMedium,
    pub key: SensorKey,
    /// The current calibration (the start values until an orientation adjusts them).
    pub terms: FrameTerms,
    pub term_states: FrameTermStates,
    pub start_source: StartSource,
}
