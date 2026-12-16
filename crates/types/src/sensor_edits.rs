//! The sensor edits of a block (M1-01; plans/fv/sparse.md §5.1 "Sensor groups", "Edit sensor
//! groups (first version)", "Start values"): a saved setting of the block, set by setup edits
//! (GUI, CLI, MCP, pipeline file), that ingest applies to the automatic sensor groups.
//!
//! The setting is a state, not a log: the sensors a split made, the sensors merged into
//! another, the images assigned to a sensor, and the user setup of each sensor (camera model,
//! start values and term states, lens preset). Sensors and images are named by their labels,
//! which never change after the first ingest. So the result is canonical: the same state gives
//! the same bytes, whatever the order of the edits that made it, and it does not depend on the
//! ingest order. A split by folder, by a key field, or by a list of images is stored as the
//! sensors it made and the images it assigned to them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::sensor::{CameraModelKind, FrameTerm};

/// The name of the saved setting in a revision block, and the key of the stage input of C1.
pub const SENSOR_EDITS_KEY: &str = "images.sensor_edits";

/// The key fields of a sensor that a split can use (besides the folder): the fields of the
/// sensor key in which the images of a sensor can differ.
pub const SPLIT_KEY_FIELDS: &[&str] = &[
    "make",
    "model",
    "body_serial",
    "lens_serial",
    "lens_model",
    "width",
    "height",
    "band_count",
    "bit_depth",
    "focal_length_mm",
    "focal_length_35mm",
    "pixel_size_mm",
    "digital_zoom",
    "start_calibration",
];

/// The state of a term that the user sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserTermState {
    /// Fixed by the user at its value (the given one, else the start value).
    Fixed,
    /// Free: from the given value when there is one.
    Free,
}

/// One term that the user sets: a value, a state, or both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TermSetup {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<UserTermState>,
}

/// A lens preset that the user picks: a name and the diagonal field of view of the image, in
/// degrees. It gives f only when no metadata does (start rule (3)).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensPreset {
    pub name: String,
    pub fov_deg: f64,
}

/// The user setup of one sensor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorSetup {
    /// The camera model; none: the frame model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<CameraModelKind>,
    /// Terms the user sets. f, cx, cy, b1, b2 in pixels of the stored grid.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub terms: BTreeMap<FrameTerm, TermSetup>,
    /// The focal length in millimetres: with the pixel size (the user's, else the metadata's)
    /// it gives the value of f. Not with a value of f.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_mm: Option<f64>,
    /// The pixel size in millimetres, x and y.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_mm: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_preset: Option<LensPreset>,
}

impl SensorSetup {
    /// Whether nothing is set.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Whether the user gives a value of any term (f in mm included): such values replace a
    /// metadata calibration as a whole.
    pub fn gives_values(&self) -> bool {
        self.focal_mm.is_some() || self.terms.values().any(|t| t.value.is_some())
    }

    /// The checks of a setup: finite values, f, the focal length, and the pixel size above 0, a
    /// field of view between 0 and 360 degrees, f not given twice, a term setup that sets
    /// something, a preset with a name.
    pub fn check(&self) -> Result<(), String> {
        let model = self.model.unwrap_or_default();
        for (term, t) in &self.terms {
            if !model.terms().contains(term) {
                return Err(format!("the {} model has no term {}", model.id(), term_name(*term)));
            }
            if t.value.is_none() && t.state.is_none() {
                return Err(format!("the term {} sets neither a value nor a state", term_name(*term)));
            }
            if let Some(v) = t.value {
                if !v.is_finite() {
                    return Err(format!("the value of {} is not a finite number", term_name(*term)));
                }
                if *term == FrameTerm::F && v <= 0.0 {
                    return Err(format!("f must be above 0 pixels, not {v}"));
                }
            }
        }
        if let Some(mm) = self.focal_mm {
            if !(mm.is_finite() && mm > 0.0) {
                return Err(format!("the focal length must be above 0 mm, not {mm}"));
            }
            if self.terms.get(&FrameTerm::F).is_some_and(|t| t.value.is_some()) {
                return Err("f is given both in pixels and in millimetres".into());
            }
        }
        if let Some(p) = self.pixel_mm
            && !p.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(format!("the pixel size must be above 0 mm, not {p:?}"));
        }
        if let Some(l) = &self.lens_preset {
            if l.name.trim().is_empty() {
                return Err("a lens preset needs a name".into());
            }
            if !(l.fov_deg.is_finite() && l.fov_deg > 0.0 && l.fov_deg < 360.0) {
                return Err(format!(
                    "the field of view of a lens preset must be between 0 and 360 degrees, not {}",
                    l.fov_deg
                ));
            }
        }
        Ok(())
    }
}

/// The name of a term as the commands and the pipeline file write it (`f`, `cx`, ... `b2`).
pub fn term_name(term: FrameTerm) -> &'static str {
    term.name()
}

/// The term of a name; an unknown name is refused with the names that exist.
pub fn term_of_name(name: &str) -> Result<FrameTerm, String> {
    FrameTerm::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = FrameTerm::ALL.iter().map(|t| t.name()).collect();
        format!("unknown calibration term {name:?}: the terms are {}", names.join(", "))
    })
}

/// The sensor edits of a block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorEdits {
    /// Sensors that a split made: label → the label of the sensor it was split from, whose
    /// start values and term states it starts with.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub made: BTreeMap<String, String>,
    /// Sensors merged into another: label → the label of the target sensor.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub merged: BTreeMap<String, String>,
    /// Images assigned to a sensor: image label → sensor label.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub assigned: BTreeMap<String, String>,
    /// The user setup of a sensor, by label.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub setup: BTreeMap<String, SensorSetup>,
}

impl SensorEdits {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The canonical text: JSON with the maps in key order. A stage input carries it only when
    /// the edits are not empty, so a block with none keeps its keys.
    pub fn to_text(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Reads the canonical text ([`SensorEdits::to_text`]); text in another form is refused.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let edits: Self =
            serde_json::from_str(text).map_err(|e| format!("{SENSOR_EDITS_KEY} is not sensor edits: {e}"))?;
        if edits.to_text() != text {
            return Err(format!("{SENSOR_EDITS_KEY} is not in its canonical form"));
        }
        edits.check()?;
        Ok(edits)
    }

    /// The stage input of a set of stage settings: the edits, empty when the key is absent.
    pub fn of_settings(settings: &BTreeMap<String, String>) -> Result<Self, String> {
        settings.get(SENSOR_EDITS_KEY).map_or(Ok(Self::default()), |t| Self::from_text(t))
    }

    /// The sensor that `label` resolves to through the merges (itself when not merged).
    /// `None` when the merges loop.
    pub fn resolve<'a>(&'a self, mut label: &'a str) -> Option<&'a str> {
        for _ in 0..=self.merged.len() {
            match self.merged.get(label) {
                Some(next) => label = next,
                None => return Some(label),
            }
        }
        None
    }

    /// The checks that need no inventory: no empty label, no merge loop, no sensor merged into
    /// itself, valid setups.
    pub fn check(&self) -> Result<(), String> {
        let labels = self.made.iter().chain(&self.merged).chain(&self.assigned);
        if labels.flat_map(|(a, b)| [a, b]).chain(self.setup.keys()).any(|l| l.is_empty()) {
            return Err("a sensor or image label is empty".into());
        }
        for label in self.merged.keys() {
            if self.resolve(label).is_none_or(|t| t == label) {
                return Err(format!("the merges of sensor {label:?} make a loop"));
            }
        }
        for (label, setup) in &self.setup {
            setup.check().map_err(|e| format!("sensor {label:?}: {e}"))?;
        }
        Ok(())
    }
}

/// How a split groups the images of a sensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SplitBy {
    /// The folder of the image file (the source folder and the path below it).
    Folder,
    /// A field of the sensor key (`lens_serial`, `focal_length_mm`, ...).
    Field(String),
    /// These images (labels) go to one new sensor.
    Images(Vec<String>),
}

impl SplitBy {
    /// From the `by` of a command or a pipeline step (`folder` or a key field) and the image
    /// labels: images, or `by`, not both.
    pub fn of(by: Option<&str>, images: &[String]) -> Result<Self, String> {
        match (by, images.is_empty()) {
            (Some(_), false) => Err("split by a folder or a key field, or by images, not both".into()),
            (None, true) => Err("a split needs `by` (folder or a key field) or images".into()),
            (None, false) => Ok(SplitBy::Images(images.to_vec())),
            (Some("folder"), true) => Ok(SplitBy::Folder),
            (Some(field), true) => Ok(SplitBy::Field(field.to_string())),
        }
    }
}

/// One sensor edit (the commands `sensors.split`, `sensors.merge`, `sensors.assign`,
/// `sensors.set`, and the setup steps of a pipeline file).
#[derive(Clone, Debug, PartialEq)]
pub enum SensorEdit {
    Split {
        sensor: String,
        by: SplitBy,
    },
    Merge {
        sensors: Vec<String>,
        into: String,
    },
    Assign {
        images: Vec<String>,
        sensor: String,
    },
    /// The user setup of a sensor after the edit (see [`SetupArgs`]).
    Set {
        sensor: String,
        setup: SensorSetup,
    },
}

/// The arguments of a setup edit as text (CLI, MCP, pipeline file): each given one changes the
/// setup; `clear` starts from an empty one.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetupArgs {
    pub clear: bool,
    /// `frame` or `fisheye`.
    pub model: Option<String>,
    /// `term=value`, value in pixels for f, cx, cy, b1, b2.
    pub values: Vec<String>,
    /// Terms the user fixes, and terms the user frees.
    pub fixed: Vec<String>,
    pub free: Vec<String>,
    /// The focal length in millimetres.
    pub focal_mm: Option<String>,
    /// The pixel size in millimetres: `x,y`, or one value for square pixels.
    pub pixel_mm: Option<String>,
    /// A lens preset: its name and its diagonal field of view in degrees.
    pub lens_preset: Option<String>,
    pub lens_fov: Option<String>,
}

fn number(what: &str, text: &str) -> Result<f64, String> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{what}: {text:?} is not a finite number"))
}

impl SetupArgs {
    /// Whether the arguments set nothing.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The setup after these arguments, from `current`: refused when they set nothing, name an
    /// unknown term, a term twice, or a value that is not a finite number.
    pub fn apply(&self, current: &SensorSetup) -> Result<SensorSetup, String> {
        if self.is_empty() {
            return Err("the sensor setup edit sets nothing".into());
        }
        let mut setup = if self.clear { SensorSetup::default() } else { current.clone() };
        match self.model.as_deref() {
            None => {}
            Some(id) => {
                let models = [CameraModelKind::Frame, CameraModelKind::Fisheye];
                let model = models.into_iter().find(|m| m.id() == id).ok_or_else(|| {
                    format!("unknown camera model {id:?}: the models are frame and fisheye")
                })?;
                setup.model = Some(model);
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for v in &self.values {
            let (name, value) = v.split_once('=').ok_or_else(|| format!("{v:?} is not term=value"))?;
            let term = term_of_name(name.trim())?;
            if !seen.insert(term) {
                return Err(format!("the term {} is given twice", term_name(term)));
            }
            setup.terms.entry(term).or_default().value = Some(number(term_name(term), value)?);
            if term == FrameTerm::F {
                setup.focal_mm = None;
            }
        }
        let fixed: Vec<FrameTerm> =
            self.fixed.iter().map(|n| term_of_name(n.trim())).collect::<Result<_, _>>()?;
        let free: Vec<FrameTerm> =
            self.free.iter().map(|n| term_of_name(n.trim())).collect::<Result<_, _>>()?;
        if let Some(t) = fixed.iter().find(|t| free.contains(t)) {
            return Err(format!("the term {} is both fixed and free", term_name(*t)));
        }
        for (terms, state) in [(fixed, UserTermState::Fixed), (free, UserTermState::Free)] {
            for t in terms {
                setup.terms.entry(t).or_default().state = Some(state);
            }
        }
        if let Some(mm) = &self.focal_mm {
            setup.focal_mm = Some(number("focal_mm", mm)?);
            if let Some(f) = setup.terms.get_mut(&FrameTerm::F) {
                f.value = None;
            }
            setup.terms.retain(|_, t| t.value.is_some() || t.state.is_some());
        }
        if let Some(p) = &self.pixel_mm {
            let v: Vec<f64> = p.split(',').map(|x| number("pixel_mm", x)).collect::<Result<_, _>>()?;
            setup.pixel_mm = Some(match v.as_slice() {
                [s] => [*s, *s],
                [x, y] => [*x, *y],
                _ => return Err(format!("pixel_mm: {p:?} is not one or two numbers")),
            });
        }
        match (&self.lens_preset, &self.lens_fov) {
            (Some(name), Some(fov)) => {
                setup.lens_preset = Some(LensPreset { name: name.clone(), fov_deg: number("lens_fov", fov)? })
            }
            (None, None) => {}
            _ => return Err("a lens preset needs both its name and its field of view".into()),
        }
        setup.check()?;
        Ok(setup)
    }
}
