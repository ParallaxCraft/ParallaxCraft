//! The start values of a frame-model sensor from metadata (plans/fv/sparse.md §5.1 "Start
//! values"; MVP-C1: rules (1) and (2)). A start value is provisional: it is never a
//! calibration and never shown as estimated. f is the y focal length in pixels of the stored
//! grid; the principal point is at the centre and there is no distortion.
//!
//! The rules, in this order (the first that gives a usable f wins):
//!
//! 1. **Focal-plane resolution.** `f = FocalLength × zoom × FocalPlaneYResolution ÷ unit`, the
//!    unit in millimetres (2 inch, 3 cm, 4 mm, 5 µm; missing or 1 is inch). The x focal length
//!    comes from FocalPlaneXResolution the same way. When x and y differ by less than
//!    [`ASPECT_SHARE`] of the y value, b1 = 0 and keeps its default state; else b1 = fx − fy
//!    with the state "free from a given start value", and a note: rounding in the tags would
//!    otherwise become a lasting x-scale error.
//! 2. **35 mm equivalent.** `f = FocalLengthIn35mmFilm × diagonal ÷ 43.2666` (the diagonal of
//!    the stored grid in pixels; [`DIAGONAL_35MM_MM`] = √(36² + 24²) mm), also with no
//!    FocalLength. No field-of-view conversion: the 35 mm value is the paraxial focal length
//!    times the crop factor. The pixel size then is `FocalLength ÷ f`, when the focal length
//!    is plausible (`phone-28`: 5.96 mm ÷ 6057.33 px = 0.000984 mm).
//!
//! - A focal length outside [`FOCAL_LENGTH_MM`] or a pixel size outside [`PIXEL_SIZE_MM`] is
//!   noted and not used: the next rule gives f (`synthetic-reference` writes 3150 mm).
//! - When both rules give f and they differ by more than [`RULES_DISAGREE_SHARE`], both are
//!   noted.
//! - **Digital zoom per tag.** DigitalZoomRatio 0 means no zoom was used, and a ratio within
//!   [`crate::ZOOM_TOLERANCE`] of 1 is the same as none (pxc-t1x). FocalLength is the focal length of the lens: rule (1) multiplies it by the zoom.
//!   FocalLengthIn35mmFilm gives the angle of view of the recorded image (Exif 2.32), so it
//!   includes the zoom: rule (2) does not multiply it again.
//! - With no usable f the source is [`StartSource::NoFocalLength`] with a typed reason and f is
//!   0: there is no default lens (a 50 mm default starts a wide lens 2.5 to 3 times too long,
//!   LC-014). Such images stay eligible; orientation lists them as not oriented with the
//!   reason until the search of M1-04 or a user value gives a start.
//!
//! Where this equals the reference app (D10): rules (1) and (2) and the 43.2666 mm
//! diagonal. Where not: the reference app ignores a 35 mm value alone, has no range check (it accepts
//! 0.001 mm), never frees b1, and takes 50 mm when nothing is known (FE-011 to FE-014, FE-033).
//! Hartley and Zisserman 2004, ch. 6, for the pixel focal length.

use std::collections::BTreeMap;
use std::ops::RangeInclusive;

use parallaxcraft_types::sensor::{
    CameraModelKind, FrameTerm, FrameTermStates, FrameTerms, StartSource, TermState,
};
use parallaxcraft_types::{SensorSetup, UserTermState};
use serde::{Deserialize, Serialize};

use crate::{CaptureMetadata, PixelLayout, Rational};

/// The diagonal of the 36 × 24 mm frame, in millimetres.
pub const DIAGONAL_35MM_MM: f64 = 43.266_615_305_567_87;
/// The x/y focal-length share below which b1 starts at 0 with its default state.
pub const ASPECT_SHARE: f64 = 0.001;
/// The share above which a disagreement of rules (1) and (2) is noted.
pub const RULES_DISAGREE_SHARE: f64 = 0.05;
/// The plausible pixel sizes, millimetres (0.5 to 20 µm).
pub const PIXEL_SIZE_MM: RangeInclusive<f64> = 0.0005..=0.020;
/// The plausible focal lengths, millimetres.
pub const FOCAL_LENGTH_MM: RangeInclusive<f64> = 1.0..=2000.0;

/// Something the report shows about the start of a sensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "note", rename_all = "snake_case", deny_unknown_fields)]
pub enum StartNote {
    /// The focal length tag is outside [`FOCAL_LENGTH_MM`]; it was not used.
    FocalLengthImplausible { mm: f64 },
    /// The pixel size of the focal-plane resolution is outside [`PIXEL_SIZE_MM`]; rule (1) was
    /// not used.
    PixelSizeImplausible { mm: [f64; 2] },
    /// The focal-plane resolution unit has a code that Exif does not define; rule (1) was not
    /// used.
    UnknownResolutionUnit { unit: u16 },
    /// The x and y focal lengths of rule (1) differ by [`ASPECT_SHARE`] or more: b1 is free
    /// from its given start.
    AspectDiffers { fx: f64, fy: f64 },
    /// Rules (1) and (2) differ by more than [`RULES_DISAGREE_SHARE`]; rule (1) was used.
    RulesDisagree { focal_plane: f64, exif_35mm: f64 },
    /// The metadata calibration cannot be used (the reason); the rules gave the start.
    MetadataCalibrationNotUsable { reason: String },
    /// The user gave values, so the metadata calibration is not used: its terms stay together.
    MetadataCalibrationReplaced,
    /// The user gave the focal length in millimetres, but no pixel size is known: not used.
    FocalMmWithoutPixelSize { mm: f64 },
    /// The lens preset cannot give f for this camera model (a frame lens of 180° or more).
    LensPresetNotUsable { fov_deg: f64 },
    /// The diagonal field of view of the start is above [`FISHEYE_SUGGESTION_DEG`]: the
    /// fisheye model may fit the lens better (plans/fv/sparse.md §5.1 "Frame or fisheye for
    /// wide lenses", Proposal).
    WideLens { fov_deg: f64 },
}

/// The diagonal field of view of a frame-model start above which the report suggests the fisheye
/// model, degrees (Proposal).
pub const FISHEYE_SUGGESTION_DEG: f64 = 120.0;

/// Why a sensor has no focal length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoFocalReason {
    /// The images have no focal length, focal-plane resolution, or 35 mm value.
    NoFocalMetadata,
    /// There is focal metadata, but no rule can use it (see the notes).
    FocalMetadataNotUsable,
}

/// The start of a sensor from its metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Start {
    /// The rule that gave f, or [`StartSource::NoFocalLength`].
    pub source: StartSource,
    /// f and b1; every other term 0. f is 0 when there is no focal length.
    pub terms: FrameTerms,
    pub term_states: FrameTermStates,
    /// The pixel size in millimetres, x and y, when it is known.
    pub pixel_mm: Option<[f64; 2]>,
    pub no_focal: Option<NoFocalReason>,
    pub notes: Vec<StartNote>,
    /// The source of each term other than f that has a given value (a metadata calibration or
    /// the user); f's source is [`Start::source`]. The other terms are the defaults.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub given: BTreeMap<FrameTerm, StartSource>,
}

/// Rule (1): `(fx, fy)` in pixels, or the note why it cannot be used. `None` when the tags
/// are not there.
fn focal_plane_rule(
    meta: &CaptureMetadata,
    focal: f64,
    zoom: f64,
    notes: &mut Vec<StartNote>,
) -> Option<[f64; 2]> {
    meta.focal_plane_x_resolution?;
    meta.focal_plane_y_resolution?;
    let Some(pixel) = meta.focal_plane_pixel_mm() else {
        if let Some(unit) = meta.focal_plane_unit.filter(|_| meta.focal_plane_unit_mm().is_none()) {
            notes.push(StartNote::UnknownResolutionUnit { unit });
        }
        return None;
    };
    if !pixel.iter().all(|p| PIXEL_SIZE_MM.contains(p)) {
        notes.push(StartNote::PixelSizeImplausible { mm: pixel });
        return None;
    }
    Some([focal * zoom / pixel[0], focal * zoom / pixel[1]])
}

/// The start values of a sensor whose images have this metadata and layout.
pub fn start_values(meta: &CaptureMetadata, layout: PixelLayout) -> Start {
    let mut notes = Vec::new();
    let zoom = meta.effective_zoom().map_or(1.0, Rational::value);
    let focal = meta.focal_length.map(Rational::value).filter(|mm| {
        let ok = FOCAL_LENGTH_MM.contains(mm);
        if !ok {
            notes.push(StartNote::FocalLengthImplausible { mm: *mm });
        }
        ok
    });
    let rule1 = focal.and_then(|mm| focal_plane_rule(meta, mm, zoom, &mut notes));
    let diagonal = f64::from(layout.width).hypot(f64::from(layout.height));
    let rule2 = meta.focal_length_35mm.map(|f35| f64::from(f35) * diagonal / DIAGONAL_35MM_MM);
    let mut terms = FrameTerms::default();
    let mut term_states = FrameTermStates::default();
    let (source, pixel_mm) = match (rule1, rule2) {
        (Some([fx, fy]), other) => {
            if let Some(f2) = other.filter(|f2| (fy - f2).abs() > RULES_DISAGREE_SHARE * f2) {
                notes.push(StartNote::RulesDisagree { focal_plane: fy, exif_35mm: f2 });
            }
            terms.f = fy;
            if (fx - fy).abs() >= ASPECT_SHARE * fy {
                terms.b1 = fx - fy;
                term_states.0[FrameTerm::B1.index()] = TermState::FreeFromGivenStart;
                notes.push(StartNote::AspectDiffers { fx, fy });
            }
            (StartSource::FocalPlaneResolution, meta.focal_plane_pixel_mm())
        }
        (None, Some(f)) => {
            terms.f = f;
            (StartSource::Exif35mm, focal.map(|mm| [mm / f; 2]))
        }
        (None, None) => (StartSource::NoFocalLength, None),
    };
    let no_focal = (source == StartSource::NoFocalLength).then(|| {
        let any = meta.focal_length.is_some()
            || meta.focal_length_35mm.is_some()
            || meta.focal_plane_x_resolution.is_some()
            || meta.focal_plane_y_resolution.is_some();
        if any { NoFocalReason::FocalMetadataNotUsable } else { NoFocalReason::NoFocalMetadata }
    });
    Start { source, terms, term_states, pixel_mm, no_focal, notes, given: BTreeMap::new() }
}

/// The start of a sensor from a full metadata calibration (`terms`): its terms stay together.
/// A term that is fixed by default and has a value is free from that given start.
fn calibration_start(meta: &CaptureMetadata, terms: FrameTerms) -> Start {
    let mut term_states = FrameTermStates::default();
    let mut given = BTreeMap::new();
    for term in FrameTerm::ALL.into_iter().filter(|t| *t != FrameTerm::F && terms.get(*t) != 0.0) {
        given.insert(term, StartSource::MetadataCalibration);
        if term.default_state() == TermState::FixedByDefault {
            term_states.0[term.index()] = TermState::FreeFromGivenStart;
        }
    }
    Start {
        source: StartSource::MetadataCalibration,
        terms,
        term_states,
        pixel_mm: meta.focal_plane_pixel_mm(),
        no_focal: None,
        notes: Vec::new(),
        given,
    }
}

/// The focal length in pixels of a diagonal field of view `fov_deg` for a camera model:
/// f = r_d ÷ tan(α/2) for the frame model and f = r_d ÷ (α/2) for the equidistant fisheye model,
/// with r_d the half diagonal of the stored grid and α in radians. `None` when the model cannot
/// have that field (a frame lens of 180° or more, a fisheye of 360° or more).
pub fn focal_of_field(model: CameraModelKind, layout: PixelLayout, fov_deg: f64) -> Option<f64> {
    let half_diagonal = f64::from(layout.width).hypot(f64::from(layout.height)) / 2.0;
    let half = fov_deg.to_radians() / 2.0;
    match model {
        CameraModelKind::Frame => (fov_deg > 0.0 && fov_deg < 180.0).then(|| half_diagonal / half.tan()),
        // Equidistant: the image radius is f θ, so f = r_d ÷ (α/2) in radians.
        CameraModelKind::Fisheye => (fov_deg > 0.0 && fov_deg < 360.0).then_some(half_diagonal / half),
    }
}

/// The start of a sensor by the precedence of plans/fv/sparse.md §5.1 "Start values", highest
/// first: the values and term states that the user gives (`setup`); a full start calibration
/// from metadata when `use_calibration` (the C1 setting `xmp_calibration`), whose terms stay
/// together, so any value of the user replaces it as a whole; rules (1) and (2)
/// ([`start_values`]); a lens preset of the user; else "no focal length" (the field-of-view
/// search of the match stage). A term the user gives is free from that value unless the user
/// fixes it; a term the user fixes with no value is fixed at its start value. The report
/// names the source of each value ([`Start::source`] for f, [`Start::given`] for the others).
pub fn resolve(
    meta: &CaptureMetadata,
    layout: PixelLayout,
    setup: Option<&SensorSetup>,
    use_calibration: bool,
) -> Start {
    let empty = SensorSetup::default();
    let setup = setup.unwrap_or(&empty);
    let model = setup.model.unwrap_or(CameraModelKind::Frame);
    let calibration = meta.calibration.as_ref().filter(|_| use_calibration);
    let mut start = match calibration {
        // A metadata calibration is of the frame model: no start of another model.
        Some(_) if model != CameraModelKind::Frame => {
            let mut s = start_values(meta, layout);
            let reason = format!("it is a frame-model calibration and the sensor is {}", model.id());
            s.notes.push(StartNote::MetadataCalibrationNotUsable { reason });
            s
        }
        Some(_) if setup.gives_values() => {
            let mut s = start_values(meta, layout);
            s.notes.push(StartNote::MetadataCalibrationReplaced);
            s
        }
        Some(c) => match c.terms(layout, meta.focal_plane_pixel_mm()) {
            Ok(terms) => calibration_start(meta, terms),
            Err(reason) => {
                let mut s = start_values(meta, layout);
                s.notes.push(StartNote::MetadataCalibrationNotUsable { reason });
                s
            }
        },
        None => start_values(meta, layout),
    };
    if let Some(p) = setup.pixel_mm {
        start.pixel_mm = Some(p);
    }
    // Rule (3): a lens preset, only when no metadata gives f.
    if let Some(preset) = &setup.lens_preset
        && start.source == StartSource::NoFocalLength
    {
        match focal_of_field(model, layout, preset.fov_deg) {
            Some(f) => {
                start.terms.f = f;
                start.source = StartSource::LensPreset;
                start.no_focal = None;
            }
            None => start.notes.push(StartNote::LensPresetNotUsable { fov_deg: preset.fov_deg }),
        }
    }
    // The user's values and states.
    let mut user_f = None;
    if let Some(mm) = setup.focal_mm {
        match start.pixel_mm {
            Some([_, py]) => user_f = Some(mm / py),
            None => start.notes.push(StartNote::FocalMmWithoutPixelSize { mm }),
        }
    }
    let mut values = start.terms.to_array();
    for term in FrameTerm::ALL {
        let t = setup.terms.get(&term).copied().unwrap_or_default();
        let value = t.value.or(if term == FrameTerm::F { user_f } else { None });
        if let Some(v) = value {
            values[term.index()] = v;
            if term == FrameTerm::F {
                start.source = StartSource::User;
                start.no_focal = None;
            } else {
                start.given.insert(term, StartSource::User);
            }
        }
        let has_given = value.is_some() || start.given.contains_key(&term);
        let state = match t.state {
            Some(UserTermState::Fixed) => Some(TermState::FixedByUser),
            Some(UserTermState::Free) if has_given => Some(TermState::FreeFromGivenStart),
            Some(UserTermState::Free) => Some(TermState::Free),
            None if value.is_some() => Some(TermState::FreeFromGivenStart),
            None => None,
        };
        if let Some(state) = state {
            start.term_states.0[term.index()] = state;
        }
    }
    start.terms = FrameTerms::from_array(values);
    if model == CameraModelKind::Frame && start.terms.f > 0.0 {
        let half_diagonal = f64::from(layout.width).hypot(f64::from(layout.height)) / 2.0;
        let fov_deg = 2.0 * (half_diagonal / start.terms.f).atan().to_degrees();
        if fov_deg > FISHEYE_SUGGESTION_DEG {
            start.notes.push(StartNote::WideLens { fov_deg });
        }
    }
    start
}
