//! The static description of the 13 MVP stages: id, step kind, what each reads, and its
//! output. The workflow model and the registry read it; it has no layer 2 dependency, so the
//! model is there without the feature `adapters` (plans/fv/platform.md §3.3). One entry per
//! line in [`INFOS`].

use std::collections::BTreeMap;

use parallaxcraft_types::{
    CONFIDENCE_MAX_KEY, CONFIDENCE_THRESHOLD_KEY, EXCLUDED_IMAGES_KEY, MASKS_KEY, MODEL_ORIENTATION_KEY,
    SENSOR_EDITS_KEY, USE_CHANGED_KEY, WORK_VOLUME_KEY,
};

use crate::workflow::{
    DEFAULT_PAIR_BUDGET, DEFAULT_PAIR_NEIGHBOURS, DEFAULT_PAIR_RESCUE, DEFAULT_TIE_POINT_LIMIT,
    DETECTION_SIZE, FEATURE_LIMIT, FEATURE_LIMIT_PER_MPX, GUIDED_MATCHING, LOCAL_CONTRAST, MASK_KEYPOINTS,
    MASK_TIE_POINTS, MAX_FEATURE_LIMIT, MAX_FEATURE_LIMIT_PER_MPX, MAX_PAIR_BUDGET, MAX_TIE_POINT_LIMIT,
    PAIR_BUDGET, PAIR_LOOP, PAIR_NEIGHBOURS, PAIR_RESCUE, PAIR_SELECTION, PAIR_SHARE_ORDER,
    PAIR_SHARE_OUTSIDE_WINDOW, PAIR_SHARE_POSITION, PAIRS_FILE, PIXEL_SIZE, STATIONARY_FILTER,
    TIE_POINT_LIMIT,
};

/// How a step changes the project (app subplan §2.7; plans/plan.md §3.5 "Unattended runs").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    /// A job step that publishes a product.
    Product,
    /// A job step whose result is project state (C4, the model frame); later stages of the
    /// job read the bound result, never the head.
    StateResult,
    /// A job step that writes files to a user path through export publication.
    Export,
    /// A setup edit: no task, committed before the job (C7).
    SetupEdit,
}

/// The extensions of the image formats of the plan (case ignored): files with these are read,
/// and their format comes from their content. The MVP decodes JPEG; the others are skipped with
/// a warning (`image_format_not_read`) until their decoder lands. Here, not in the ingest stage,
/// so the GUI (no stage code) filters its photo picker by it.
pub const IMAGE_EXTENSIONS: &[&str] =
    &["jpg", "jpeg", "jpe", "png", "tif", "tiff", "dng", "heic", "heif", "avif", "webp"];

/// The kind of value of a typed step parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// One of these words.
    Choice(&'static [&'static str]),
    /// An integer in `[min, max]`.
    Integer { min: u64, max: u64 },
    /// `auto`, or an integer in `[min, max]`.
    IntegerOrAuto { min: u64, max: u64 },
    /// `largest`, or an integer in `[min, max]` (a component of an orientation).
    IntegerOrLargest { min: u64, max: u64 },
    /// `none`, or an integer in `[min, max]` (an optional cap).
    IntegerOrNone { min: u64, max: u64 },
    /// `auto`, or a positive finite number (canonical text: its shortest decimal form).
    DecimalOrAuto,
    /// `none`, or a positive finite number (an optional limit; canonical text: its shortest
    /// decimal form).
    DecimalOrNone,
    /// A positive finite number (canonical text: its shortest decimal form).
    Decimal,
    /// A number from `min_milli / 1000` to `max_milli / 1000` (both included), or one of `words`.
    /// Canonical text: the word, or the number's shortest decimal form (`-0` is `0`).
    Number { min_milli: u32, max_milli: u32, words: &'static [&'static str] },
    /// An absolute file path (a pipeline file resolves a relative one against its folder; the
    /// CLI against the current folder).
    Path,
    /// A rectangle of the plan: four finite numbers `min_x,min_y,max_x,max_y` with each min
    /// below its max (canonical text: the shortest decimal forms joined by commas; the pipeline
    /// file may give an array of four numbers).
    Region,
    /// Three finite numbers, any sign (a shift in file units). Canonical text: `x,y,z`, each in
    /// its shortest decimal form (`-0` is `0`); a pipeline file gives an array `[x, y, z]` or that
    /// text.
    Vector3,
    /// A set of these words (none, some, or all), each at most once. Canonical text: the words
    /// in the order of the list, joined by commas, or `none` for the empty set; a pipeline file
    /// may give an array of words.
    WordSet(&'static [&'static str]),
    /// An absolute folder path (a pipeline file resolves a relative one against its folder; the
    /// CLI against the current folder). Canonical text: the path, with no `.` or `..` part. Its
    /// content is not part of the stage key (unlike [`ParamKind::Path`]).
    Folder,
    /// A rotation as a quaternion `w,x,y,z`: four finite numbers, not all zero. Canonical text:
    /// with `w` not negative, divided by its length when that is not 1 within 1e-12 (so the
    /// canonical text of a canonical text is itself), each in its shortest decimal form (`-0` is
    /// `0`); a pipeline file gives an array `[w, x, y, z]` or that text.
    Rotation,
}

/// The unit quaternion `[w, x, y, z]` of a [`ParamKind::Rotation`] text, with `w` not negative,
/// or none when the text is not one.
pub fn parse_rotation(text: &str) -> Option<[f64; 4]> {
    let v: Vec<f64> = text.split(',').map(|t| t.trim().parse::<f64>()).collect::<Result<_, _>>().ok()?;
    let q: [f64; 4] = v.try_into().ok()?;
    let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !(q.iter().all(|x| x.is_finite()) && length.is_finite() && length > 0.0) {
        return None;
    }
    let scale = if (length - 1.0).abs() <= 1e-12 { 1.0 } else { length };
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    Some(q.map(|x| sign * x / scale))
}

/// The canonical text of the empty set of a [`ParamKind::WordSet`].
pub const NO_WORDS: &str = "none";

/// The words of a set in the canonical text of [`ParamKind::WordSet`] (empty for `none`).
pub fn word_set(text: &str) -> Vec<&str> {
    if text == NO_WORDS { Vec::new() } else { text.split(',').collect() }
}

/// The four numbers `[min_x, min_y, max_x, max_y]` of a rectangle in canonical text, or `None`
/// when the text is not one ([`ParamKind::Region`]).
pub fn parse_region(text: &str) -> Option<[f64; 4]> {
    let v: Vec<f64> = text.split(',').map(|t| t.trim().parse::<f64>()).collect::<Result<_, _>>().ok()?;
    let r: [f64; 4] = v.try_into().ok()?;
    (r.iter().all(|x| x.is_finite()) && r[0] < r[2] && r[1] < r[3]).then_some(r)
}

/// A typed step parameter of a stage (plans/plan.md §3.8 "Task parameters"): a step of the
/// pipeline file sets it in its `params` table; the stage reads it in canonical text with its
/// saved settings, and applies its default when the step does not set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamSpec {
    pub key: &'static str,
    pub kind: ParamKind,
    /// The default in canonical text.
    pub default: &'static str,
    /// The step carries the parameter with its default written out when the file does not set
    /// it (C2 and C10: the value is part of the job key), instead of leaving it to the stage.
    /// Written with an empty default: the parameter is **required** (C9's face budget, which
    /// has no default, D14.4): a step that does not set it is refused.
    pub written: bool,
}

impl ParamSpec {
    /// The step must set it: written, with no default.
    pub fn required(&self) -> bool {
        self.written && self.default.is_empty()
    }

    /// The canonical text of a value given as text, or why it is refused.
    pub fn check(&self, text: &str) -> Result<String, String> {
        let integer = |min: u64, max: u64| -> Result<String, String> {
            match text.parse::<u64>() {
                Ok(v) if (min..=max).contains(&v) && v.to_string() == text => Ok(v.to_string()),
                _ => Err(format!("{} must be an integer from {min} to {max}, not {text:?}", self.key)),
            }
        };
        match self.kind {
            ParamKind::Choice(words) if words.contains(&text) => Ok(text.to_string()),
            ParamKind::Choice(words) => {
                Err(format!("{} must be one of {}, not {text:?}", self.key, words.join(", ")))
            }
            ParamKind::Integer { min, max } => integer(min, max),
            ParamKind::IntegerOrAuto { .. } if text == "auto" => Ok(text.to_string()),
            ParamKind::IntegerOrAuto { min, max } => integer(min, max),
            ParamKind::IntegerOrLargest { .. } if text == "largest" => Ok(text.to_string()),
            ParamKind::IntegerOrLargest { min, max } => integer(min, max),
            ParamKind::IntegerOrNone { .. } if text == "none" => Ok(text.to_string()),
            ParamKind::IntegerOrNone { min, max } => integer(min, max),
            ParamKind::DecimalOrAuto if text == "auto" => Ok(text.to_string()),
            ParamKind::DecimalOrAuto => match text.parse::<f64>() {
                Ok(v) if v.is_finite() && v > 0.0 => Ok(v.to_string()),
                _ => Err(format!("{} must be \"auto\" or a positive number, not {text:?}", self.key)),
            },
            ParamKind::DecimalOrNone if text == "none" => Ok(text.to_string()),
            ParamKind::DecimalOrNone => match text.parse::<f64>() {
                Ok(v) if v.is_finite() && v > 0.0 => Ok(v.to_string()),
                _ => Err(format!("{} must be \"none\" or a positive number, not {text:?}", self.key)),
            },
            ParamKind::Decimal => match text.parse::<f64>() {
                Ok(v) if v.is_finite() && v > 0.0 => Ok(v.to_string()),
                _ => Err(format!("{} must be a positive number, not {text:?}", self.key)),
            },
            ParamKind::Number { words, .. } if words.contains(&text) => Ok(text.to_string()),
            ParamKind::Number { min_milli, max_milli, words } => {
                let (min, max) = (f64::from(min_milli) / 1000.0, f64::from(max_milli) / 1000.0);
                match text.parse::<f64>() {
                    Ok(v) if v.is_finite() && (min..=max).contains(&v) => {
                        Ok(if v == 0.0 { "0".to_string() } else { v.to_string() })
                    }
                    _ => {
                        let mut what: Vec<String> = words.iter().map(|w| format!("{w:?}")).collect();
                        what.push(format!("a number from {min} to {max}"));
                        Err(format!("{} must be {}, not {text:?}", self.key, what.join(" or ")))
                    }
                }
            }
            ParamKind::Path if std::path::Path::new(text).is_absolute() && !text.contains('\0') => {
                Ok(text.to_string())
            }
            ParamKind::Path => Err(format!("{} must be an absolute file path, not {text:?}", self.key)),
            ParamKind::Region => match parse_region(text) {
                Some(r) => Ok(r.map(|v| v.to_string()).join(",")),
                None => Err(format!(
                    "{} must be four numbers min_x,min_y,max_x,max_y with each min below its max, not {text:?}",
                    self.key
                )),
            },
            ParamKind::Vector3 => {
                let values: Vec<Option<f64>> =
                    text.split(',').map(|w| w.trim().parse::<f64>().ok().filter(|v| v.is_finite())).collect();
                match values.as_slice() {
                    [Some(x), Some(y), Some(z)] => {
                        // `0.0 == -0.0`: both are written `0`.
                        let word = |v: f64| if v == 0.0 { "0".to_string() } else { v.to_string() };
                        Ok(format!("{},{},{}", word(*x), word(*y), word(*z)))
                    }
                    _ => Err(format!("{} must be three numbers x,y,z, not {text:?}", self.key)),
                }
            }
            ParamKind::Rotation => match parse_rotation(text) {
                // `0.0 == -0.0`: both are written `0`.
                Some(q) => Ok(q.map(|v| if v == 0.0 { "0".to_string() } else { v.to_string() }).join(",")),
                None => Err(format!(
                    "{} must be a rotation w,x,y,z (four numbers, not all zero), not {text:?}",
                    self.key
                )),
            },
            ParamKind::WordSet(words) => {
                let given: Vec<&str> = text.split(',').map(str::trim).collect();
                if given == [NO_WORDS] {
                    return Ok(NO_WORDS.to_string());
                }
                if let Some(bad) = given.iter().find(|w| !words.contains(w)) {
                    return Err(format!(
                        "{} takes the words {} (or {NO_WORDS}), not {bad:?}",
                        self.key,
                        words.join(", ")
                    ));
                }
                Ok(words.iter().filter(|w| given.contains(w)).copied().collect::<Vec<_>>().join(","))
            }
            ParamKind::Folder => {
                let p = std::path::Path::new(text);
                let plain = p
                    .components()
                    .all(|c| !matches!(c, std::path::Component::CurDir | std::path::Component::ParentDir));
                if p.is_absolute() && plain && !text.contains('\0') {
                    Ok(text.to_string())
                } else {
                    Err(format!("{} must be an absolute folder path with no . or .., not {text:?}", self.key))
                }
            }
        }
    }
}

/// The static description of a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageInfo {
    /// The package id (`c01` to `c13`).
    pub id: &'static str,
    /// The step kind name in the workflow model (`ingest`, `dense_cloud`, ...).
    pub name: &'static str,
    pub step: StepKind,
    /// The package ids of the results it reads, in binding order.
    pub reads: &'static [&'static str],
    /// The product kind, state kind, export kind, or saved setting key of its result.
    pub output: &'static str,
    /// The saved settings (setup edits) it reads from the pinned revision, and [`DESTINATION`]
    /// for an export whose files depend on it.
    pub settings: &'static [&'static str],
    /// Reads of which a step binds exactly one, the others not at all (C10: the full surface
    /// of C8 or the decimated surface of C9). Every other read is bound.
    pub one_of: &'static [&'static str],
    /// Its typed step parameters (the `params` table of a step in the pipeline file).
    pub params: &'static [ParamSpec],
    /// The groups its parameters are shown in, in order (app subplan §6.5 "Dialogs for
    /// steps"): every front end takes them from here and none has its own. A parameter in no
    /// group is in the basic part; the group [`ADVANCED`] is shown folded.
    pub groups: &'static [ParamGroup],
}

/// A group of step parameters ([`StageInfo::groups`]): its name (`detection`) and its keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamGroup {
    pub name: &'static str,
    pub keys: &'static [&'static str],
}

/// The name of the group of parameters that a dialog shows folded, under "Advanced".
pub const ADVANCED: &str = "advanced";

impl StageInfo {
    /// How a step with the parameters `params` binds the read `read`. A mesh step (C8) reads the
    /// depth maps for the surface of any shape, and the dense cloud and the model frame for the
    /// height field; every other stage binds every read but one of its choice.
    pub fn read_rule(&self, read: &str, params: &BTreeMap<String, String>) -> ReadRule {
        if !self.reads.contains(&read) {
            return ReadRule::Unread;
        }
        if self.id == "c08" {
            let reads: &[&str] = if height_field(params) { &["c04", "c06"] } else { &["c05"] };
            return if reads.contains(&read) { ReadRule::Required } else { ReadRule::Unread };
        }
        if self.one_of.contains(&read) { ReadRule::Choice } else { ReadRule::Required }
    }

    /// Whether a step with the parameters `params` reads the saved setting `key` (C8 reads the
    /// frame set by hand only for the height field).
    pub fn reads_setting(&self, key: &str, params: &BTreeMap<String, String>) -> bool {
        self.settings.contains(&key)
            && !(self.id == "c08" && key == MODEL_ORIENTATION_KEY && !height_field(params))
    }

    /// The typed parameters of a step in canonical text, each checked by its spec, with the
    /// defaults of the `written` ones added. A key the stage does not declare is refused.
    pub fn checked_params(
        &self,
        given: BTreeMap<String, String>,
    ) -> Result<BTreeMap<String, String>, String> {
        let mut out = BTreeMap::new();
        for (key, text) in given {
            let spec = self.param(&key).ok_or_else(|| {
                let known: Vec<&str> = self.params.iter().map(|p| p.key).collect();
                if known.is_empty() {
                    format!("a {} step has no parameter {key:?}", self.name)
                } else {
                    format!("a {} step has no parameter {key:?} (it has {})", self.name, known.join(", "))
                }
            })?;
            out.insert(key, spec.check(&text)?);
        }
        for spec in self.params.iter().filter(|p| p.written) {
            if spec.required() && !out.contains_key(spec.key) {
                return Err(format!(
                    "a {} step needs the parameter {} (it has no default)",
                    self.name, spec.key
                ));
            }
            out.entry(spec.key.to_string()).or_insert_with(|| spec.default.to_string());
        }
        match self.id {
            "c08" => check_mesh_params(&out)?,
            "c13" => check_raster_params(&out)?,
            "c13s" => check_surface_params(&out)?,
            "c11" => check_point_params(&out)?,
            "c02" => check_match_params(&out)?,
            "c10" => check_ortho_params(&out)?,
            "c12" => check_camera_params(&out)?,
            _ => {}
        }
        Ok(out)
    }

    /// The spec of a typed step parameter.
    pub fn param(&self, key: &str) -> Option<&'static ParamSpec> {
        self.params.iter().find(|p| p.key == key)
    }

    const fn with_one_of(self, one_of: &'static [&'static str]) -> Self {
        StageInfo { one_of, ..self }
    }

    const fn with_params(self, params: &'static [ParamSpec]) -> Self {
        StageInfo { params, ..self }
    }

    const fn with_groups(self, groups: &'static [ParamGroup]) -> Self {
        StageInfo { groups, ..self }
    }

    /// The group of a parameter, if it is in one ([`StageInfo::groups`]).
    pub fn group_of(&self, key: &str) -> Option<&'static str> {
        self.groups.iter().find(|g| g.keys.contains(&key)).map(|g| g.name)
    }
}

const fn info(
    id: &'static str,
    name: &'static str,
    step: StepKind,
    reads: &'static [&'static str],
    output: &'static str,
    settings: &'static [&'static str],
) -> StageInfo {
    StageInfo { id, name, step, reads, output, settings, one_of: &[], params: &[], groups: &[] }
}

/// The step parameters of C5 (plans/fv/dense.md §5.10: the depth size, the filter strength, the
/// neighbour count k, at most 16 per reference depth view, the depth method of pass A: the
/// plane sweep of the MVP or the propagation of M4-03, plans/speed.md §S9 question 3; and the
/// propagation's pass multiplier: each level's passes times this, pxc-07qz; and the estimation
/// variant: `a`, pass A then the filter, or `a_b`, pass A, pass B with the geometric term, then the
/// filter, dense §5.10 paragraph "Pass dependencies", pxc-mod5; and whether the imported masks and
/// image circles of the image list act in depth, dense §5.10 paragraph "Masks": on by default, as
/// in the reference app, DP-026; no key changes in a project without them).
const C05_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "method",
        kind: ParamKind::Choice(&["sweep", "propagation"]),
        default: "propagation",
        written: false,
    },
    ParamSpec {
        key: "size",
        kind: ParamKind::Choice(&["full", "1/2", "1/4", "1/8", "1/16"]),
        default: "1/2",
        written: false,
    },
    ParamSpec {
        key: "filter",
        kind: ParamKind::Choice(&["off", "keep_detail", "balanced", "remove_more"]),
        default: "keep_detail",
        written: false,
    },
    ParamSpec {
        key: "neighbours",
        kind: ParamKind::Integer { min: 1, max: 16 },
        default: "16",
        written: false,
    },
    ParamSpec { key: "passes", kind: ParamKind::Integer { min: 1, max: 8 }, default: "1", written: false },
    ParamSpec { key: "variant", kind: ParamKind::Choice(&["a", "a_b"]), default: "a", written: false },
    ParamSpec { key: "masks", kind: ParamKind::Choice(&["off", "on"]), default: "on", written: false },
];

/// The step parameters of C6 (plans/fv/dense.md §5.11 "Grid"; dense §5 "Stage validity and
/// accepted inputs"): the density in percent (the cell is the footprint ÷ √(density/100)),
/// whether a partial depth product may be fused, and whether the points get colours (`off`
/// skips the colour pass: no photo is read, the cloud has no colour), and the cap on the images
/// that check a point (`none` or 1 to 255; dense §5.11 "Point confidence"). A step also names its
/// `component`. The second depth filter and the see-through vote are not settings (the reference
/// offers no such choice; owner, 2026-12-12): always on, they are internal controls of the stage
/// for measuring, which a pipeline file refuses.
const C06_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "density",
        kind: ParamKind::Integer { min: 1, max: 400 },
        default: "100",
        written: false,
    },
    ParamSpec {
        key: "partial_input",
        kind: ParamKind::Choice(&["false", "true"]),
        default: "false",
        written: false,
    },
    ParamSpec { key: "colours", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec {
        key: "max_check_images",
        kind: ParamKind::IntegerOrNone { min: 1, max: 255 },
        default: "none",
        written: false,
    },
    COMPONENT,
];

/// The local component id of the orientation that a C6 or C8 step works on (C4 and C12 have
/// [`COMPONENT_LARGEST`]).
const COMPONENT: ParamSpec = ParamSpec {
    key: "component",
    kind: ParamKind::Integer { min: 0, max: u32::MAX as u64 },
    default: "",
    written: false,
};

/// The component of a C4 or C12 step: `largest` (the default: the component with the most
/// oriented photos, the lowest id on a tie; the others are reported, not a stop) or a local id.
const COMPONENT_LARGEST: ParamSpec = ParamSpec {
    key: "component",
    kind: ParamKind::IntegerOrLargest { min: 0, max: u32::MAX as u64 },
    default: "largest",
    written: false,
};

/// The step parameters of C2 (plans/fv/sparse.md §5.2; D14.16), written out with their defaults:
/// the detection size (`2x`, `full`, `1/2`, `1/4`, `1/8`; default `1/2`), the feature limit N (`auto`:
/// 1,000 per megapixel of the full image, at least 8,000, at most 40,000; 0 keeps every key
/// point) and the tie-point limit M (0 keeps every track). Not written out, as they are
/// settings of one choice only (checked by `check_match_params`): the rate per megapixel of
/// `auto`, the pair selection (`all`, `list`, `order`, `position`), the pair file of `list`, the
/// neighbours and the budget of `order` and `position`, and the loop of `order`. Also not
/// written out: guided matching (`on`), the stationary candidates (`on`), the local contrast
/// option (`off`), and the masks for key points and for tie points (`off` each).
const C02_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: DETECTION_SIZE,
        kind: ParamKind::Choice(&["2x", "full", "1/2", "1/4", "1/8"]),
        default: "1/2",
        written: true,
    },
    ParamSpec {
        key: FEATURE_LIMIT,
        kind: ParamKind::IntegerOrAuto { min: 0, max: MAX_FEATURE_LIMIT },
        default: "auto",
        written: true,
    },
    ParamSpec {
        key: TIE_POINT_LIMIT,
        kind: ParamKind::Integer { min: 0, max: MAX_TIE_POINT_LIMIT as u64 },
        default: DEFAULT_TIE_POINT_TEXT,
        written: true,
    },
    ParamSpec {
        key: FEATURE_LIMIT_PER_MPX,
        kind: ParamKind::Integer { min: 1, max: MAX_FEATURE_LIMIT_PER_MPX },
        default: "1000",
        written: false,
    },
    ParamSpec {
        key: PAIR_SELECTION,
        kind: ParamKind::Choice(&["all", "list", "order", "position", "similarity", "combined"]),
        default: "combined",
        written: false,
    },
    ParamSpec { key: PAIRS_FILE, kind: ParamKind::Path, default: "", written: false },
    ParamSpec {
        key: PAIR_NEIGHBOURS,
        kind: ParamKind::Integer { min: 1, max: MAX_PAIR_BUDGET as u64 },
        default: DEFAULT_PAIR_NEIGHBOURS_TEXT,
        written: false,
    },
    ParamSpec {
        key: PAIR_LOOP,
        kind: ParamKind::Choice(&["open", "closed"]),
        default: "open",
        written: false,
    },
    ParamSpec {
        key: PAIR_BUDGET,
        kind: ParamKind::Integer { min: 1, max: MAX_PAIR_BUDGET as u64 },
        default: DEFAULT_PAIR_BUDGET_TEXT,
        written: false,
    },
    ParamSpec {
        key: PAIR_RESCUE,
        kind: ParamKind::Integer { min: 0, max: MAX_PAIR_BUDGET as u64 },
        default: DEFAULT_PAIR_RESCUE_TEXT,
        written: false,
    },
    ParamSpec {
        key: PAIR_SHARE_ORDER,
        kind: ParamKind::Integer { min: 0, max: 99 },
        default: "25",
        written: false,
    },
    ParamSpec {
        key: PAIR_SHARE_POSITION,
        kind: ParamKind::Integer { min: 0, max: 99 },
        default: "25",
        written: false,
    },
    ParamSpec {
        key: PAIR_SHARE_OUTSIDE_WINDOW,
        kind: ParamKind::Integer { min: 0, max: 100 },
        default: "25",
        written: false,
    },
    ParamSpec {
        key: GUIDED_MATCHING,
        kind: ParamKind::Choice(&["on", "off"]),
        default: "on",
        written: false,
    },
    ParamSpec {
        key: STATIONARY_FILTER,
        kind: ParamKind::Choice(&["on", "off"]),
        default: "on",
        written: false,
    },
    ParamSpec {
        key: LOCAL_CONTRAST,
        kind: ParamKind::Choice(&["off", "on"]),
        default: "off",
        written: false,
    },
    ParamSpec {
        key: MASK_KEYPOINTS,
        kind: ParamKind::Choice(&["off", "on"]),
        default: "off",
        written: false,
    },
    ParamSpec {
        key: MASK_TIE_POINTS,
        kind: ParamKind::Choice(&["off", "on"]),
        default: "off",
        written: false,
    },
];
/// The groups of the C2 parameters (app subplan §2.1 W1 step 4, §6.5 "Dialogs for steps"):
/// detection (the detection size and the feature limit per image), pair selection (the mode
/// with its pair file, neighbours and loop, and guided matching), tie points (the tie-point
/// minimum per image), and the rest under Advanced.
const C02_GROUPS: &[ParamGroup] = &[
    ParamGroup { name: "detection", keys: &[DETECTION_SIZE, FEATURE_LIMIT] },
    ParamGroup {
        name: "pair_selection",
        keys: &[PAIR_SELECTION, PAIRS_FILE, PAIR_NEIGHBOURS, PAIR_LOOP, GUIDED_MATCHING],
    },
    ParamGroup { name: "tie_points", keys: &[TIE_POINT_LIMIT] },
    ParamGroup {
        name: ADVANCED,
        keys: &[
            FEATURE_LIMIT_PER_MPX,
            PAIR_BUDGET,
            PAIR_RESCUE,
            PAIR_SHARE_ORDER,
            PAIR_SHARE_POSITION,
            PAIR_SHARE_OUTSIDE_WINDOW,
            STATIONARY_FILTER,
            LOCAL_CONTRAST,
            MASK_KEYPOINTS,
            MASK_TIE_POINTS,
        ],
    },
];
const DEFAULT_PAIR_NEIGHBOURS_TEXT: &str = "48";
const DEFAULT_PAIR_BUDGET_TEXT: &str = "64";
const DEFAULT_PAIR_RESCUE_TEXT: &str = "64";
const _: () =
    assert!(DEFAULT_PAIR_NEIGHBOURS == 48 && DEFAULT_PAIR_BUDGET == 64 && DEFAULT_PAIR_RESCUE == 64);
const DEFAULT_TIE_POINT_TEXT: &str = "4000";
const _: () = assert!(DEFAULT_TIE_POINT_LIMIT == 4_000);

/// The step parameters of C10 (plans/fv/dense.md §5.14a; plans/settings.md "C10"):
///
/// - `pixel_size`: `auto` (the automatic size of dense §5.14a, "Default pixel") or a positive
///   number in model units (the frame has no scale, so never metres).
/// - `long_side`: the largest side of the raster in pixels, in place of a numeric pixel size:
///   the pixel is the smallest of the sizes tried that keeps the side at or below it on the
///   lattice (`parallaxcraft_raster::pixel_size::for_long_side`). At least 2: the lattice from
///   zero can split any extent across two pixels.
/// - `region`: a rectangle of the plan frame in model units; the raster covers the extent
///   clipped to it (default: the whole work volume).
/// - `fill`: which enclosed holes the fill closes (`parallaxcraft_raster::fill::FillMode`):
///   `holes` (the default: surface gaps, occlusion and no valid image, as the reference's hole
///   filling), `gaps` (surface gaps with the plane and camera checks), or `off`.
/// - `top_surface`: which face of a plan ray is the surface (`parallaxcraft_raster` "The top
///   surface"): `front_facing`, the highest face that faces up, or `topmost`, the highest face
///   whatever its facing.
/// - `blend`: `pyramid` (the default; the reference run's multi-band blending): the colours of
///   the photos mixed by the masked Laplacian pyramid of dense §5.14a
///   (`parallaxcraft_raster::blend`), or `off`: each pixel from its selected photo alone.
/// - `seams`: `score` (the default: each pixel from its best valid photo by the score) or
///   `content`: the seams moved by image content (dense §5.14a, `parallaxcraft_raster::seams`),
///   with `seam_scale` (`full`, `1/2`, `1/4` the default, `1/8`: the map on which the seams move)
///   and `seam_stay` (at least 0, default 1: how strongly a pixel stays with its best photo by the
///   score), which only `content` takes.
///
/// - `colour_enhancement`: `off` (the default) or `on`: the colour enhancement of dense §5.14a
///   (`parallaxcraft_raster::enhance`), with its strengths `enhancement_contrast` (0 to 1),
///   `enhancement_brightness` (`auto`, `keep`, or the lightness of the median, 0.2 to 0.8),
///   `enhancement_shadows` (0 to 1) and `enhancement_saturation` (0 to 1), which only it takes.
/// - `ghosting_filter`: `off` (the default) or `on`: the ghosting filter of dense §5.14a
///   (`parallaxcraft_raster::ghost`), with `ghosting_size` (the size at which the photos are
///   compared: `full`, `1/2`, `1/4` the default, or `1/8` of the output pixel),
///   `ghosting_tolerance` (the difference of contrast that is no ghost, 0.01 to 5, default 0.15)
///   and `ghosting_views` (the voters of the consensus, at least 3, default 5), which only it
///   takes.
///
/// Only the pixel size is written out (it was before; the others leave the keys of steps that
/// do not set them unchanged).
const C10_PARAMS: &[ParamSpec] = &[
    ParamSpec { key: PIXEL_SIZE, kind: ParamKind::DecimalOrAuto, default: "auto", written: true },
    ParamSpec {
        key: LONG_SIDE,
        kind: ParamKind::Integer { min: 2, max: u32::MAX as u64 },
        default: "",
        written: false,
    },
    ParamSpec { key: REGION, kind: ParamKind::Region, default: "", written: false },
    ParamSpec { key: FILL, kind: ParamKind::Choice(FILLS), default: "holes", written: false },
    ParamSpec {
        key: TOP_SURFACE,
        kind: ParamKind::Choice(&[FRONT_FACING, TOPMOST]),
        default: TOPMOST,
        written: false,
    },
    ParamSpec {
        key: BLEND,
        kind: ParamKind::Choice(&[PYRAMID, BLEND_OFF]),
        default: PYRAMID,
        written: false,
    },
    ParamSpec { key: SEAMS, kind: ParamKind::Choice(&[SCORE, CONTENT]), default: SCORE, written: false },
    ParamSpec { key: SEAM_SCALE, kind: ParamKind::Choice(SEAM_SCALES), default: "1/4", written: false },
    ParamSpec {
        key: SEAM_STAY,
        kind: ParamKind::Number { min_milli: 0, max_milli: 1_000_000, words: &[] },
        default: "1",
        written: false,
    },
    ParamSpec { key: PROJECTION, kind: ParamKind::Choice(PROJECTIONS), default: "top", written: false },
    ParamSpec { key: VIEW, kind: ParamKind::Rotation, default: "", written: false },
    ParamSpec {
        key: COLOUR_ENHANCEMENT,
        kind: ParamKind::Choice(&["off", "on"]),
        default: "off",
        written: false,
    },
    ParamSpec { key: ENHANCEMENT_CONTRAST, kind: SHARE, default: "1", written: false },
    ParamSpec {
        key: ENHANCEMENT_BRIGHTNESS,
        kind: ParamKind::Number { min_milli: 200, max_milli: 800, words: &["auto", "keep"] },
        default: "auto",
        written: false,
    },
    ParamSpec { key: ENHANCEMENT_SHADOWS, kind: SHARE, default: "0.5", written: false },
    ParamSpec { key: ENHANCEMENT_SATURATION, kind: SHARE, default: "0.25", written: false },
    ParamSpec {
        key: GHOSTING_FILTER,
        kind: ParamKind::Choice(&["off", "on"]),
        default: "off",
        written: false,
    },
    ParamSpec { key: GHOSTING_SIZE, kind: ParamKind::Choice(GHOSTING_SIZES), default: "1/4", written: false },
    ParamSpec {
        key: GHOSTING_TOLERANCE,
        kind: ParamKind::Number { min_milli: 10, max_milli: 5000, words: &[] },
        default: "0.15",
        written: false,
    },
    ParamSpec {
        key: GHOSTING_VIEWS,
        kind: ParamKind::Integer { min: 3, max: u32::MAX as u64 },
        default: "5",
        written: false,
    },
];

/// The C10 switch of the ghosting filter ([`C10_PARAMS`]) and its three settings.
pub const GHOSTING_FILTER: &str = "ghosting_filter";
pub const GHOSTING_SIZE: &str = "ghosting_size";
pub const GHOSTING_TOLERANCE: &str = "ghosting_tolerance";
pub const GHOSTING_VIEWS: &str = "ghosting_views";
/// The sizes of [`GHOSTING_SIZE`]: the cells of the filter are 1, 2, 4 or 8 output pixels.
pub const GHOSTING_SIZES: &[&str] = &["full", "1/2", "1/4", "1/8"];
/// The settings that only `ghosting_filter` = `on` takes.
pub const GHOSTING_SETTINGS: [&str; 3] = [GHOSTING_SIZE, GHOSTING_TOLERANCE, GHOSTING_VIEWS];

/// A strength from 0 to 1.
const SHARE: ParamKind = ParamKind::Number { min_milli: 0, max_milli: 1000, words: &[] };

/// The C10 switch of the colour enhancement ([`C10_PARAMS`]), and its four strengths.
pub const COLOUR_ENHANCEMENT: &str = "colour_enhancement";
pub const ENHANCEMENT_CONTRAST: &str = "enhancement_contrast";
pub const ENHANCEMENT_BRIGHTNESS: &str = "enhancement_brightness";
pub const ENHANCEMENT_SHADOWS: &str = "enhancement_shadows";
pub const ENHANCEMENT_SATURATION: &str = "enhancement_saturation";
/// The strengths, which only `colour_enhancement` = `on` takes.
pub const ENHANCEMENT_STRENGTHS: [&str; 4] =
    [ENHANCEMENT_CONTRAST, ENHANCEMENT_BRIGHTNESS, ENHANCEMENT_SHADOWS, ENHANCEMENT_SATURATION];

/// The groups of the C10 parameters: the enhancement's switch and strengths together, the
/// ghosting filter's switch and settings together.
const C10_GROUPS: &[ParamGroup] = &[
    ParamGroup {
        name: "colour_enhancement",
        keys: &[
            COLOUR_ENHANCEMENT,
            ENHANCEMENT_CONTRAST,
            ENHANCEMENT_BRIGHTNESS,
            ENHANCEMENT_SHADOWS,
            ENHANCEMENT_SATURATION,
        ],
    },
    ParamGroup {
        name: "ghosting_filter",
        keys: &[GHOSTING_FILTER, GHOSTING_SIZE, GHOSTING_TOLERANCE, GHOSTING_VIEWS],
    },
];

/// The C10 step parameter of the side the orthomosaic is seen from (pxc-gx1b):
/// from above the model frame (`top`), from one of its other five sides, or from the view of
/// [`VIEW`]. The words are those of the raster crate's projection.
pub const PROJECTION: &str = "projection";
pub const PROJECTIONS: &[&str] = &["top", "bottom", "front", "back", "left", "right", "view"];
/// The C10 step parameter of the view of the projection `view`: the rotation
/// whose matrix has as columns the view's right, up and backward directions (towards the viewer)
/// in the model frame. The GUI gives the axes of its 3D view when the dialog runs.
pub const VIEW: &str = "view";

/// The C10 step parameter of the top surface rule ([`C10_PARAMS`]), and its two words.
pub const TOP_SURFACE: &str = "top_surface";
pub const FRONT_FACING: &str = "front_facing";
pub const TOPMOST: &str = "topmost";

/// The C10 step parameter of the largest side in pixels ([`C10_PARAMS`]).
pub const LONG_SIDE: &str = "long_side";
/// The C10 step parameter of the plan rectangle ([`C10_PARAMS`]).
pub const REGION: &str = "region";
/// The C10 step parameter of the gap fill switch ([`C10_PARAMS`]).
pub const FILL: &str = "fill";
/// The words of [`FILL`], the default first: those of `parallaxcraft_raster::fill::FillMode`.
pub const FILLS: &[&str] = &["holes", "gaps", "off"];
/// The C10 step parameter of the blend ([`C10_PARAMS`]), and its two words.
pub const BLEND: &str = "blend";
pub const PYRAMID: &str = "pyramid";
pub const BLEND_OFF: &str = "off";
/// The C10 step parameter of the seams ([`C10_PARAMS`]), its two words, and the two settings
/// that only `content` takes.
pub const SEAMS: &str = "seams";
pub const SCORE: &str = "score";
pub const CONTENT: &str = "content";
pub const SEAM_SCALE: &str = "seam_scale";
pub const SEAM_STAY: &str = "seam_stay";
/// The words of [`SEAM_SCALE`]: the seam map's size per side as a fraction of the raster's.
pub const SEAM_SCALES: &[&str] = &["full", "1/2", "1/4", "1/8"];

/// The rules between the parameters of an orthomosaic step: a largest side and a numeric pixel
/// size exclude each other (each sets the pixel); the projection `view` comes with its view.
fn check_ortho_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    if params.contains_key(LONG_SIDE) && params.get(PIXEL_SIZE).is_some_and(|p| p != "auto") {
        return Err("long_side and a numeric pixel_size exclude each other: give one".into());
    }
    if params.get(COLOUR_ENHANCEMENT).is_none_or(|v| v != "on")
        && let Some(k) = ENHANCEMENT_STRENGTHS.iter().find(|k| params.contains_key(**k))
    {
        return Err(format!("{k} is a strength of the colour enhancement: it takes colour_enhancement = on"));
    }
    if params.get(GHOSTING_FILTER).is_none_or(|v| v != "on")
        && let Some(k) = GHOSTING_SETTINGS.iter().find(|k| params.contains_key(**k))
    {
        return Err(format!("{k} is a setting of the ghosting filter: it takes ghosting_filter = on"));
    }
    if params.get(SEAMS).is_none_or(|v| v != CONTENT)
        && let Some(k) = [SEAM_SCALE, SEAM_STAY].iter().find(|k| params.contains_key(**k))
    {
        return Err(format!(
            "{k} is a setting of the seams moved by image content: it takes seams = content"
        ));
    }
    if params.get(PROJECTION).is_some_and(|p| p == "view") != params.contains_key(VIEW) {
        return Err(
            "the projection view takes the axes of the view (view = w,x,y,z), and only it does".into()
        );
    }
    Ok(())
}

/// The step parameters of C3 (plans/fv/sparse.md §5.5, §5.6 "Parameters"; plans/settings.md
/// "C3"):
///
/// - `terms`: the calibration terms the adjustment may estimate, for every sensor; the others
///   keep their start values (a term of the default free set left out is fixed by the user).
///   Not set: the saved term states of each sensor (the default free set, and b1 from the
///   focal-plane rule).
/// - `auto_terms`: `on` holds a term whose effect on the image position the data does not fix
///   (step 2 of the observability test); `off` estimates every free term. A term in a null
///   direction of the system (step 1) is held either way: the data cannot fix it at all.
/// - `min_track_length`: the fewest images that see a published tie point (the plan's rule: 2).
/// - `principal_point`: `sensor`, one principal point for the images of a sensor; `photo`, each
///   image its own, the focal length and distortion shared (sensor-shift stabilisation moves
///   the sensor behind the lens from photo to photo; pxc-lpob).
/// - `focal_length`: `sensor`, one focal length for the images of a sensor; `photo`, each image
///   its own under a prior about its sensor's, the principal point and distortion its sensor's
///   (a phone lens changes its focal length with its focus position; pxc-o8uo).
/// - `focal_length_prior`: under `focal_length` = `photo`, the standard deviation of a photo's
///   focal length about its sensor's, in percent of it (default 0.1).
/// - `start`: `new` orients every image from the start calibrations; `continue` takes the
///   published orientation of the block as its base and orients only the images that have no
///   pose in it (plans/fv/sparse.md §5.5 "Continuing an orientation"). With no published
///   orientation, `continue` plans what `new` plans. A published orientation that was itself
///   continued under `keep` on the same matches is not the base: its base is, so that `adjust`
///   after `keep` reuses the plan and the reconstruction.
/// - `base`: under `continue`, `keep` holds the kept cameras, calibrations and points of the
///   base and solves the added part in scope; `adjust` adjusts every image from the base's
///   values. Default `keep`, measured (pxc-i26p): phone-28 at 1/4 oriented from 19 photos and
///   continued with 9 keeps the 19 bit for bit, and the added cameras are about as near the
///   reference run as those of a new run on all 28 (rotation median 0.138° against 0.119°,
///   centre median 0.051 % against 0.038 % of the block), in 1.6 s of C3 against 3.8 s.
/// - `partition` (sparse §5.5 "Partition and merge", M2-09): `auto` cuts a view-graph component of
///   at least the small-job size into overlapping sub-models where it is larger than the sub-model
///   size; `on` also below that size; `off` never (a component that does not fit the node is
///   refused). A continued run cuts its targets only ("Scale and partition"): the kept images
///   are copies of the parts next to the base, which grow from them in the base's frame.
/// - `submodel_size`: the most own images of a sub-model (of a continued run, targets); `auto`,
///   the most whose growth fits the node's memory with the factored solver (C3's memory
///   estimate; a small set on a large machine is one part).
/// - `global_adjustment`: `off` is the sub-model review mode (sparse §5.5 "Sub-model review mode
///   (R1)"): each sub-model a component of its own, one held calibration per sensor, nothing
///   merged; the product is partial ("not globally adjusted") and dense matching refuses it. A
///   continued run has none (refused).
/// - `verify_again` (sparse §5.5 "Verification again after a calibration change"): `on`, a
///   sensor whose adjusted calibration moves a projected image position past the verification's
///   widest threshold has its ordinary links verified again with it after the end sequence; the
///   inliers that this adds join the tracks, and the end sequence runs again. Not under a kept
///   base or with fewer tie points. `off` by default: on gopro-415 and the M1 lens scenes it
///   gained no observation (pxc-8ck2).
const C03_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: START,
        kind: ParamKind::Choice(&[START_NEW, START_CONTINUE]),
        default: START_NEW,
        written: false,
    },
    ParamSpec {
        key: BASE,
        kind: ParamKind::Choice(&[BASE_KEEP, BASE_ADJUST]),
        default: BASE_KEEP,
        written: false,
    },
    ParamSpec {
        key: TERMS,
        kind: ParamKind::WordSet(&TERM_WORDS),
        default: "f,cx,cy,k1,k2,k3,p1,p2",
        written: false,
    },
    ParamSpec { key: AUTO_TERMS, kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec {
        key: MIN_TRACK_LENGTH,
        kind: ParamKind::Integer { min: 2, max: 1000 },
        default: "2",
        written: false,
    },
    ParamSpec {
        key: PRINCIPAL_POINT,
        kind: ParamKind::Choice(&["sensor", "photo"]),
        default: "sensor",
        written: false,
    },
    ParamSpec {
        key: FOCAL_LENGTH,
        kind: ParamKind::Choice(&["sensor", "photo"]),
        default: "sensor",
        written: false,
    },
    ParamSpec { key: FOCAL_LENGTH_PRIOR, kind: ParamKind::Decimal, default: "0.1", written: false },
    ParamSpec {
        key: PARTITION,
        kind: ParamKind::Choice(&["auto", "on", "off"]),
        default: "auto",
        written: false,
    },
    ParamSpec {
        key: SUBMODEL_SIZE,
        kind: ParamKind::IntegerOrAuto { min: 3, max: 10_000_000 },
        default: "auto",
        written: false,
    },
    ParamSpec {
        key: GLOBAL_ADJUSTMENT,
        kind: ParamKind::Choice(&["on", "off"]),
        default: "on",
        written: false,
    },
    ParamSpec { key: VERIFY_AGAIN, kind: ParamKind::Choice(&["on", "off"]), default: "off", written: false },
];

/// The groups of the C3 parameters: all under Advanced (the "Orient images" step shows the
/// detection, pair selection and tie points of C2 first; app subplan §2.1 W1 step 4).
const C03_GROUPS: &[ParamGroup] = &[ParamGroup {
    name: ADVANCED,
    keys: &[
        TERMS,
        AUTO_TERMS,
        MIN_TRACK_LENGTH,
        PRINCIPAL_POINT,
        FOCAL_LENGTH,
        FOCAL_LENGTH_PRIOR,
        PARTITION,
        SUBMODEL_SIZE,
        GLOBAL_ADJUSTMENT,
        VERIFY_AGAIN,
    ],
}];

/// The C3 step parameter of the calibration terms to adjust ([`C03_PARAMS`]).
pub const TERMS: &str = "terms";
/// The C3 step parameter of the automatic choice of terms ([`C03_PARAMS`]).
pub const AUTO_TERMS: &str = "auto_terms";
/// The C3 step parameter of the fewest observations of a tie point ([`C03_PARAMS`]).
pub const MIN_TRACK_LENGTH: &str = "min_track_length";
/// The C3 step parameter of the principal point per sensor or per photo ([`C03_PARAMS`]).
pub const PRINCIPAL_POINT: &str = "principal_point";
/// The C3 step parameter of the focal length per sensor or per photo ([`C03_PARAMS`]).
pub const FOCAL_LENGTH: &str = "focal_length";
/// The C3 step parameter of the prior of a photo's own focal length, percent ([`C03_PARAMS`]).
pub const FOCAL_LENGTH_PRIOR: &str = "focal_length_prior";
/// The C3 step parameter of a new or continued orientation ([`C03_PARAMS`]), and its words.
pub const START: &str = "start";
pub const START_NEW: &str = "new";
pub const START_CONTINUE: &str = "continue";
/// The C3 step parameter of what a continued orientation does with its base ([`C03_PARAMS`]),
/// and its words.
pub const BASE: &str = "base";
pub const BASE_KEEP: &str = "keep";
pub const BASE_ADJUST: &str = "adjust";
/// The C3 step parameter of the partition into sub-models ([`C03_PARAMS`]).
pub const PARTITION: &str = "partition";
/// The C3 step parameter of the most own images of a sub-model ([`C03_PARAMS`]).
pub const SUBMODEL_SIZE: &str = "submodel_size";
/// The C3 step parameter of the global adjustment of merged sub-models ([`C03_PARAMS`]).
pub const GLOBAL_ADJUSTMENT: &str = "global_adjustment";
/// The C3 step parameter of the verification again after a calibration change ([`C03_PARAMS`]).
pub const VERIFY_AGAIN: &str = "verify_again";
/// The words of the calibration terms of the frame model, in its stored order
/// (`parallaxcraft_types::sensor::FrameTerm::ALL`).
pub const TERM_WORDS: [&str; 13] =
    ["f", "cx", "cy", "k1", "k2", "k3", "k4", "p1", "p2", "p3", "p4", "b1", "b2"];

/// The step parameters of C4: the component, the points that the automatic box holds, and the
/// axes of the automatic box of a component that a continued orientation kept from its base.
const C04_PARAMS: &[ParamSpec] = &[
    COMPONENT_LARGEST,
    ParamSpec { key: BOX_POINTS, kind: ParamKind::Choice(&["most", "all"]), default: "most", written: false },
    ParamSpec {
        key: AXES,
        kind: ParamKind::Choice(&[AXES_KEPT, AXES_NEW]),
        default: AXES_KEPT,
        written: false,
    },
    ParamSpec {
        key: UP,
        kind: ParamKind::Choice(&["gravity", "level", "plane", "points"]),
        default: "gravity",
        written: false,
    },
];
/// The C4 setting of where up comes from (`parallaxcraft-frame`, "Up"; pxc-gx1b, pxc-lu0g):
/// `gravity` (the default), the direction of gravity that the photos stored (unless the cameras
/// held level or the ground plane contradict it: the frame crate's check, pxc-46r5), else the cameras held
/// level, else the ground plane, else the points; `level`, the cameras held level, else the ground
/// plane, else the points; `plane`, the ground plane, else the points; `points`, the axis of least
/// spread of the points (the rule before gravity).
pub const UP: &str = "up";
/// The C4 setting of the box axes of a continued component (plans/fv/sparse.md §5.5 "Work
/// volume and model frame"): `kept`, the axes of the base's box with new extents, so the model
/// frame does not turn; `new`, the axes found again from the points. A component that is not
/// continued has new axes either way.
pub const AXES: &str = "axes";
pub const AXES_KEPT: &str = "kept";
pub const AXES_NEW: &str = "new";
/// The C4 setting of the points that the automatic box holds: `most` leaves out the few far
/// ones, `all` holds every accepted point.
pub const BOX_POINTS: &str = "box_points";

/// The step parameters of C8 (plans/fv/dense.md §5.11 "Saved confidence threshold"; dense §5
/// "Stage validity and accepted inputs"): an explicit threshold (1 to 255) overrides the saved
/// one for this step ("auto": the saved threshold; method D: its own, 1); partial input as for C6; the vertex colours
/// (`on`, `off`: off makes the surface without colours, dense §5.13); the method (`a`: the
/// truncated signed distance on voxel bricks, dense §5.11 option A; `d`: histogram fusion with
/// a TGV regulariser on an adaptive octree, option D, pxc-b7i0); the detail reduction
/// (`detail_tolerance`, dense §5.12 "Detail setting": how far the surface may move from the
/// extracted one, RMS, as a share of the local sample size; `none` keeps every extracted face);
/// the speck joining of method D (`specks`, `on`, `off`; pxc-z741). The surface type
/// (`surface_type`, dense §5.11 "Height-field surface", M5-03): `any` (the default, the reference
/// run's) makes the surface from the depth maps; `height_field` makes one height per cell of a
/// plan grid from the dense cloud, with its cell rule (`cell_rule`: `robust`, the median point by
/// order, or `highest`) and its cell size (`cell_size`: `auto`, the cloud's spacing, or a number in
/// model units). A step also names its `component`.
const C08_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "threshold",
        kind: ParamKind::IntegerOrAuto { min: 1, max: 255 },
        default: "auto",
        written: false,
    },
    ParamSpec {
        key: "partial_input",
        kind: ParamKind::Choice(&["false", "true"]),
        default: "false",
        written: false,
    },
    ParamSpec { key: "colours", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    // Method D joins the small pockets of its solved field to the larger component beside them
    // (pxc-e5tz, pxc-z741; the volume 256 finest cells). Measured (xtask measure c8, gopro-415, our
    // maps): the largest part 0.9359 -> 0.9802 (the reference mesh's 0.9844), parts 19673 -> 4236,
    // completeness within 2 cells 0.7888 -> 0.7945, accuracy by vertices 0.7917 -> 0.7845.
    ParamSpec { key: "specks", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    // Measured (pxc-b7i0, phone-28, C8 on the reference run's depth maps): A 44167 parts, the
    // largest 0.313, completeness 0.377 within 2 cells; D 802 parts, 0.749, 0.935 at the same
    // accuracy (0.972 within 2 cells); on our C5 maps A 61859 parts, the largest 0.495,
    // completeness 0.603; D 1071 parts, 0.991, 0.904 (accuracy 0.913 against 0.901).
    ParamSpec { key: "method", kind: ParamKind::Choice(&["a", "d"]), default: "d", written: false },
    // Measured (pxc-j5h6, phone-28, C8 on the reference run's depth maps; the reference has
    // 23.6 k faces per unit of area): none 114.5 k, 0.05 33.2 k, 0.1 16.7 k, 0.2 7.0 k, with
    // the same area and completeness to 0.5 %.
    // Measured (pxc-jemf, xtask measure c8 on gopro-415, 0.05 -> 0.07): our maps 12.76 M -> 9.25 M
    // faces (main's own run 12.95 M -> 9.45 M, under C9's 10 M budget: C9 has nothing to do, as
    // in the reference run's 7.9 M), accuracy and completeness by area 0.5127 / 0.5295 -> 0.5125 /
    // 0.5296; phone-28 on its maps: our vertices within 2 cells of its surface 0.9597 -> 0.9546
    // (bar 95 %), by area 0.8375 -> 0.8377. The shares by our vertices fall with the faces
    // (flat parts keep fewer); 0.085 left that bar 0.9512.
    ParamSpec { key: "detail_tolerance", kind: ParamKind::DecimalOrNone, default: "0.07", written: false },
    ParamSpec {
        key: SURFACE_TYPE,
        kind: ParamKind::Choice(&[ANY_SURFACE, HEIGHT_FIELD]),
        default: ANY_SURFACE,
        written: false,
    },
    // Measured (pxc-8fhn, `height_field_benchmark_synthetic_aerial`): vertical error against the
    // known scene, median 0.02117 m robust and 0.02119 m highest (p90 0.03226 and 0.03228 m), at
    // cells of 0.057 m: robust, which never takes a stray high point, is the default.
    ParamSpec {
        key: CELL_RULE,
        kind: ParamKind::Choice(&["robust", "highest"]),
        default: "robust",
        written: false,
    },
    ParamSpec { key: CELL_SIZE, kind: ParamKind::DecimalOrAuto, default: "auto", written: false },
    COMPONENT,
];

/// The surface type of a mesh step (C8) and its words.
pub const SURFACE_TYPE: &str = "surface_type";
pub const ANY_SURFACE: &str = "any";
pub const HEIGHT_FIELD: &str = "height_field";
/// The cell rule and cell size of a height field.
pub const CELL_RULE: &str = "cell_rule";
pub const CELL_SIZE: &str = "cell_size";
/// The parameters of a mesh step that only the surface of any shape reads, with their defaults.
pub const ANY_SURFACE_ONLY: &[&str] = &["method", "detail_tolerance", "specks"];

/// Whether a mesh step's parameters ask for a height field.
pub fn height_field(params: &BTreeMap<String, String>) -> bool {
    params.get(SURFACE_TYPE).map(String::as_str) == Some(HEIGHT_FIELD)
}

/// The rules between the parameters of a mesh step: the method, the detail tolerance and the
/// specks belong to the surface of any shape, the cell rule and the cell size to the height field;
/// a value other than the default where it does nothing is refused (D12.2).
fn check_mesh_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    let default = |key: &str| C08_PARAMS.iter().find(|p| p.key == key).map(|p| p.default);
    let set = |key: &str| params.get(key).is_some_and(|v| Some(v.as_str()) != default(key));
    if height_field(params) {
        if let Some(key) = ANY_SURFACE_ONLY.iter().find(|k| set(k)) {
            return Err(format!("{key} is a setting of the surface of any shape, not of the height field"));
        }
    } else if let Some(key) = [CELL_RULE, CELL_SIZE].iter().find(|k| set(k)) {
        return Err(format!("{key} is a setting of the height field (surface_type = \"height_field\")"));
    }
    Ok(())
}

/// How a step binds one of its stage's reads under its parameters ([`StageInfo::read_rule`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadRule {
    /// The step binds it.
    Required,
    /// One of the stage's choice ([`StageInfo::one_of`]): the step binds exactly one of them.
    Choice,
    /// The step does not read it under these parameters.
    Unread,
}

/// The step parameters of the raster export (C13; plans/fv/formats.md §7.2 "Plan-view
/// orthomosaic"): the format, the JPEG quality, the background under no data, the long side of
/// the smaller copy, the TIFF compression, layout and BigTIFF choice (TIFF only), and a world
/// file beside each image (formats §7.2: "on request"). The defaults are ours (D14.4) and keep
/// the bytes of a default export; the format and the background are written out, as they change
/// the bytes. No copy is made unless `copy_long_side` is set.
const C13_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "format",
        kind: ParamKind::Choice(&["png", "jpeg", "tiff"]),
        default: "png",
        written: true,
    },
    ParamSpec {
        key: "jpeg_quality",
        kind: ParamKind::Integer { min: 1, max: 100 },
        default: "90",
        written: false,
    },
    ParamSpec {
        key: "background",
        kind: ParamKind::Choice(&["black", "white"]),
        default: "black",
        written: true,
    },
    ParamSpec {
        key: "copy_long_side",
        kind: ParamKind::Integer { min: 0, max: u32::MAX as u64 },
        default: "",
        written: false,
    },
    ParamSpec {
        key: TIFF_COMPRESSION,
        kind: ParamKind::Choice(&["none", "lzw", "deflate", "jpeg"]),
        default: "none",
        written: false,
    },
    ParamSpec {
        key: TIFF_LAYOUT,
        kind: ParamKind::Choice(&["auto", "tiled", "strips"]),
        default: "auto",
        written: false,
    },
    ParamSpec { key: BIGTIFF, kind: ParamKind::Choice(&["auto", "on"]), default: "auto", written: false },
    ParamSpec { key: "world_file", kind: ParamKind::Choice(&["off", "on"]), default: "off", written: false },
];
/// The TIFF settings of the raster export: settings of the `tiff` format only.
const TIFF_COMPRESSION: &str = "tiff_compression";
const TIFF_LAYOUT: &str = "tiff_layout";
const BIGTIFF: &str = "bigtiff";

/// The step parameters of the point export (C11; plans/fv/formats.md §7.2 row "Point cloud",
/// §3.8 "Export transform"): the format (`ply` or `text`), the PLY encoding (`binary` or `ascii`,
/// PLY only), one switch per attribute (`on`: written when the cloud holds it; the side file
/// lists the values written), and the shift subtracted from every coordinate of the export
/// frame (`x,y,z` in file units), and the source: the dense cloud (C6) or the tie points of the
/// orientation (C3), the read that the step binds. Nothing is written out: the defaults are the
/// stage's.
const C11_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: POINT_SOURCE,
        kind: ParamKind::Choice(&[DENSE_CLOUD_SOURCE, TIE_POINTS_SOURCE]),
        default: DENSE_CLOUD_SOURCE,
        written: false,
    },
    ParamSpec { key: "format", kind: ParamKind::Choice(&["ply", "text"]), default: "ply", written: false },
    ParamSpec {
        key: "ply_encoding",
        kind: ParamKind::Choice(&["binary", "ascii"]),
        default: "binary",
        written: false,
    },
    ParamSpec { key: "colours", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec { key: "normals", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec { key: "confidence", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec { key: "shift", kind: ParamKind::Vector3, default: "0,0,0", written: false },
];

/// The source of a point export step (C11): its key and values.
pub const POINT_SOURCE: &str = "source";
pub const DENSE_CLOUD_SOURCE: &str = "dense_cloud";
pub const TIE_POINTS_SOURCE: &str = "tie_points";

/// The read of a point export step that gives its points: `c06` (the dense cloud, the default)
/// or `c03` (the orientation, for `source = tie_points`). Other stages: none.
pub fn point_source_read(params: &BTreeMap<String, String>) -> &'static str {
    match params.get(POINT_SOURCE).map(String::as_str) {
        Some(TIE_POINTS_SOURCE) => "c03",
        _ => "c06",
    }
}

/// The rules between the parameters of a point export step: the PLY encoding belongs to the PLY
/// format only (a setting that does nothing is never accepted, D12.2).
fn check_point_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    if params.contains_key("ply_encoding") && params.get("format").is_some_and(|f| f != "ply") {
        return Err("ply_encoding is a setting of the ply format only".into());
    }
    Ok(())
}

/// The step parameters of the surface export (C13, the MVP surface writers; formats §7.5): the
/// format (`glb` is the glTF scene in one file), the PLY encoding, the glTF scale (`assumed`,
/// for viewing only; a positive number, required for glTF and GLB), one switch per vertex
/// attribute (normals computed from the faces when the surface holds none; the default writes
/// what the surface holds; `on` / `off` as in C6 and C11), the digits after the decimal point of
/// a text position (OBJ, ASCII PLY; `auto`: the digits that give the `f64` back), and the shift
/// subtracted from every position of the export frame before the cast (`x,y,z` in file units,
/// as in C11).
const C13S_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "format",
        kind: ParamKind::Choice(&["ply", "obj", "gltf", "glb"]),
        default: "ply",
        written: true,
    },
    ParamSpec {
        key: "ply_encoding",
        kind: ParamKind::Choice(&["binary", "ascii"]),
        default: "binary",
        written: false,
    },
    ParamSpec { key: "gltf_scale", kind: ParamKind::Decimal, default: "", written: false },
    ParamSpec { key: "normals", kind: ParamKind::Choice(&["off", "on"]), default: "off", written: false },
    ParamSpec { key: "colours", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec { key: "confidence", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec {
        key: PRECISION,
        kind: ParamKind::IntegerOrAuto { min: 0, max: MAX_TEXT_DIGITS },
        default: "auto",
        written: false,
    },
    ParamSpec { key: "shift", kind: ParamKind::Vector3, default: "0,0,0", written: false },
];
/// The digits after the decimal point of a text position of the surface export.
const PRECISION: &str = "precision";
/// The most digits after the decimal point (`parallaxcraft_formats::surface::MAX_TEXT_DIGITS`;
/// this module has no layer 2 dependency).
pub const MAX_TEXT_DIGITS: u64 = 17;

/// The rules between the parameters of a raster export step, checked before any job: a copy
/// has a long side of at least 1, and the JPEG quality is a setting of the JPEG format and of a
/// JPEG-coded TIFF only (a setting that does nothing is never accepted, D12.2).
fn check_raster_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    if params.get("copy_long_side").is_some_and(|v| v == "0") {
        return Err("copy_long_side must be at least 1 (leave it out for no smaller copy)".into());
    }
    let format = params.get("format").map(String::as_str);
    let jpeg_tiff = format == Some("tiff") && params.get(TIFF_COMPRESSION).is_some_and(|c| c == "jpeg");
    if params.contains_key("jpeg_quality") && format != Some("jpeg") && !jpeg_tiff {
        return Err(
            "jpeg_quality is a setting of the jpeg format and of tiff_compression = \"jpeg\" only".into()
        );
    }
    for key in [TIFF_COMPRESSION, TIFF_LAYOUT, BIGTIFF] {
        if params.contains_key(key) && format != Some("tiff") {
            return Err(format!(
                "{key} is a setting of the tiff format only (a JPEG too large is written as TIFF with the defaults)"
            ));
        }
    }
    Ok(())
}

/// The rules between the parameters of a match step, checked before any job: the rate per
/// megapixel belongs to `feature_limit = "auto"` only; the pair file to `pair_selection =
/// "list"`, which needs it; the neighbours and the budget to the selective modes (`order`,
/// `position`, `similarity`, `combined`), with no more neighbours than the budget; the loop to
/// `order` and `combined`; the shares to `combined`, with order and position below 100 together.
fn check_match_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    if params.contains_key(FEATURE_LIMIT_PER_MPX) && params.get(FEATURE_LIMIT).is_some_and(|v| v != "auto") {
        return Err(format!("{FEATURE_LIMIT_PER_MPX} is a setting of {FEATURE_LIMIT} = \"auto\" only"));
    }
    let mode = params.get(PAIR_SELECTION).map_or("combined", String::as_str);
    match (mode == "list", params.contains_key(PAIRS_FILE)) {
        (true, false) => {
            return Err(format!(
                "{PAIR_SELECTION} = \"list\" needs {PAIRS_FILE}: the file of image label pairs"
            ));
        }
        (false, true) => {
            return Err(format!("{PAIRS_FILE} is a setting of {PAIR_SELECTION} = \"list\" only"));
        }
        _ => {}
    }
    let selective = matches!(mode, "order" | "position" | "similarity" | "combined");
    for key in [PAIR_NEIGHBOURS, PAIR_BUDGET] {
        if params.contains_key(key) && !selective {
            return Err(format!(
                "{key} is a setting of {PAIR_SELECTION} = \"order\", \"position\", \"similarity\" or \"combined\" only"
            ));
        }
    }
    if params.contains_key(PAIR_LOOP) && !matches!(mode, "order" | "combined") {
        return Err(format!("{PAIR_LOOP} is a setting of {PAIR_SELECTION} = \"order\" or \"combined\" only"));
    }
    if params.contains_key(PAIR_RESCUE) && !matches!(mode, "similarity" | "combined") {
        return Err(format!(
            "{PAIR_RESCUE} is a setting of {PAIR_SELECTION} = \"similarity\" or \"combined\" only"
        ));
    }
    for key in [PAIR_SHARE_ORDER, PAIR_SHARE_POSITION, PAIR_SHARE_OUTSIDE_WINDOW] {
        if params.contains_key(key) && mode != "combined" {
            return Err(format!("{key} is a setting of {PAIR_SELECTION} = \"combined\" only"));
        }
    }
    let number =
        |key: &str, default: u32| params.get(key).and_then(|v| v.parse::<u32>().ok()).unwrap_or(default);
    let (k, b) = (number(PAIR_NEIGHBOURS, DEFAULT_PAIR_NEIGHBOURS), number(PAIR_BUDGET, DEFAULT_PAIR_BUDGET));
    if selective && k > b {
        return Err(format!(
            "{PAIR_NEIGHBOURS} ({k}) is more than {PAIR_BUDGET} ({b}), the most proposals of one image: raise {PAIR_BUDGET}"
        ));
    }
    let (o, p) = (number(PAIR_SHARE_ORDER, 25), number(PAIR_SHARE_POSITION, 25));
    if o.saturating_add(p) >= 100 {
        return Err(format!(
            "{PAIR_SHARE_ORDER} ({o}) and {PAIR_SHARE_POSITION} ({p}) leave similarity no share of the budget: together below 100"
        ));
    }
    Ok(())
}

/// The rules between the parameters of a surface export step, checked before any job: a glTF or
/// GLB export needs its scale (no default: the scale of a surface is not known), the PLY
/// encoding and the glTF scale belong to their formats only, and the precision to the text
/// formats (OBJ, and PLY with `ply_encoding = "ascii"`).
fn check_surface_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    let format = params.get("format").map(String::as_str);
    let gltf = matches!(format, Some("gltf" | "glb"));
    match (gltf, params.contains_key("gltf_scale")) {
        (true, false) => {
            return Err(
                "a gltf or glb export needs gltf_scale: a positive number (1 keeps the model units; \
                        the scale is assumed and for viewing only)"
                    .into(),
            );
        }
        (true, true) | (false, false) => {}
        (false, true) => return Err("gltf_scale is a setting of the gltf and glb formats only".into()),
    }
    if params.contains_key("ply_encoding") && format != Some("ply") {
        return Err("ply_encoding is a setting of the ply format only".into());
    }
    let text = format == Some("obj")
        || (format == Some("ply") && params.get("ply_encoding").map(String::as_str) == Some("ascii"));
    if params.contains_key(PRECISION) && !text {
        return Err(format!(
            "{PRECISION} is a setting of the text formats only: obj, and ply with ply_encoding = \"ascii\""
        ));
    }
    Ok(())
}

/// The step parameters of C1 (M1-01; plans/settings.md C1 row "Read calibration, orientation
/// and accuracy from XMP"): `xmp_calibration` reads a full start calibration of the metadata
/// (DJI DewarpData and the like) as a provisional start (on by default, plans/fv/sparse.md §5.1);
/// `xmp_accuracy` keeps the position accuracy of the XMP (off by default, FE-020).
pub const C01_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "xmp_calibration",
        kind: ParamKind::Choice(&["on", "off"]),
        default: "on",
        written: false,
    },
    ParamSpec {
        key: "xmp_accuracy",
        kind: ParamKind::Choice(&["off", "on"]),
        default: "off",
        written: false,
    },
];
/// C1 reads the sensor edits and the mask import of the block (M1-01), and the changed photos
/// the user accepted ("Use the changed photos", plans/fv/app.md §2.10 W10).
const C01_SETTINGS: &[&str] = &[SENSOR_EDITS_KEY, MASKS_KEY, USE_CHANGED_KEY];
pub static C01: StageInfo =
    info("c01", "ingest", StepKind::Product, &[], "image_list", C01_SETTINGS).with_params(C01_PARAMS);
/// The optional image quality step (owner, 2026-12-10, pxc-g0zu): the sharpness of the photos, for
/// the review. No default workflow holds it, and no stage reads its product.
pub static C01Q: StageInfo = info("c01q", "image_quality", StepKind::Product, &["c01"], "image_quality", &[]);
/// The stages that choose the images to use read the images the user excluded (C2, C5, C10).
const EXCLUDED: &[&str] = &[EXCLUDED_IMAGES_KEY];

pub static C02: StageInfo = info("c02", "match", StepKind::Product, &["c01"], "matches", EXCLUDED)
    .with_params(C02_PARAMS)
    .with_groups(C02_GROUPS);
pub static C03: StageInfo = info("c03", "orient", StepKind::Product, &["c01", "c02"], "orientation", &[])
    .with_params(C03_PARAMS)
    .with_groups(C03_GROUPS);
pub static C04: StageInfo =
    info("c04", "model_frame", StepKind::StateResult, &["c03"], "model_frame", &[WORK_VOLUME_KEY])
        .with_params(C04_PARAMS);
pub static C05: StageInfo =
    info("c05", "depth", StepKind::Product, &["c01", "c03", "c04"], "depth_maps", EXCLUDED)
        .with_params(C05_PARAMS);
pub static C06: StageInfo =
    info("c06", "dense_cloud", StepKind::Product, &["c05"], "dense_cloud", &[]).with_params(C06_PARAMS);
pub static C07: StageInfo =
    info("c07", "confidence_threshold", StepKind::SetupEdit, &[], CONFIDENCE_THRESHOLD_KEY, &[]);
/// C8 reads the depth maps (`surface_type = any`), or the dense cloud and the model frame, whose up
/// axis is the height (`height_field`, with the frame set by hand): [`StageInfo::read_rule`].
pub static C08: StageInfo = info(
    "c08",
    "mesh",
    StepKind::Product,
    &["c04", "c05", "c06"],
    "surface",
    &[CONFIDENCE_THRESHOLD_KEY, MODEL_ORIENTATION_KEY],
)
.with_params(C08_PARAMS);
/// The step parameters of C9 (plans/fv/dense.md §5.12 "Decimation to a face budget"): the face
/// budget, required (the plan gives no default or range: the bead's proposal), and the method:
/// `tiled` (the default, pxc-f5tv), tiles on the task's threads each to a share of the budget
/// and then quota rounds of tiles to it (pxc-4owg); `ordered`, one total order of collapses (D24); or
/// `parallel`, rounds of collapses that are each the cheapest in their neighbourhood (other
/// results with the same rules). The decimated surface has at most the budget's faces. The
/// surface it reads is the binding (`c08`).
const C09_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "budget",
        kind: ParamKind::Integer { min: 1, max: 1 << 31 },
        default: "",
        written: true,
    },
    ParamSpec {
        key: "method",
        kind: ParamKind::Choice(&["tiled", "ordered", "parallel"]),
        default: "tiled",
        written: false,
    },
];

pub static C09: StageInfo =
    info("c09", "decimate", StepKind::Product, &["c08"], "decimated_surface", &[]).with_params(C09_PARAMS);
/// C10 reads the photos (the image list), the model frame, and one surface: full or decimated.
pub static C10: StageInfo = info(
    "c10",
    "orthomosaic",
    StepKind::Product,
    &["c01", "c04", "c08", "c09"],
    "orthomosaic",
    // The frame set by hand is a part of the transform that it works along (pxc-gx1b).
    &[EXCLUDED_IMAGES_KEY, MODEL_ORIENTATION_KEY],
)
.with_one_of(&["c08", "c09"])
.with_params(C10_PARAMS)
.with_groups(C10_GROUPS);
/// C11 reads its source, the dense cloud or the orientation (the tie points; the step parameter
/// `source` names which, [`point_source_read`]), and the model frame state: the export frame is
/// the rotation of the model frame that the job bound (plans/fv/formats.md §3.8). It reads the
/// saved confidence minimum and the saved maximum, when there is one (the dense cloud only).
pub static C11: StageInfo = info(
    "c11",
    "export_points",
    StepKind::Export,
    &["c06", "c03", "c04"],
    "point_file",
    &[CONFIDENCE_THRESHOLD_KEY, CONFIDENCE_MAX_KEY, MODEL_ORIENTATION_KEY],
)
.with_one_of(&["c06", "c03"])
.with_params(C11_PARAMS);
/// The setting that holds the destination of an export step (the expanded output path,
/// absolute). An export whose files hold paths relative to it (the camera JSON of C12) names it
/// in its [`StageInfo::settings`]; it is then an input of its stage key (plans/fv/formats.md
/// §7.2 "Staged export"). Any other export reuses its files at a new destination.
pub const DESTINATION: &str = "destination";

/// The step parameters of C12 (plans/fv/formats.md §7.2 row "Cameras and sparse model"; app
/// subplan §2.7 step 1; plans/settings.md §C12): the mode is a choice of the user, with no
/// default (required). `names` says how COLMAP names an image: `file` (default), the photo path
/// relative to `image_root`, which the step must then set (no default); or `label`, the image
/// label, where `image_root` has no effect and is refused. `tie_points` (`on` by default) writes
/// the tie points with the cameras (COLMAP `points3D.txt` with its tracks and the observations
/// of `images.txt`); `off` writes those files empty. The shift (in file units, subtracted after
/// the frame transform, as C11's) is zero by default. A step also names its `component` when the
/// orientation has several. `format` is the file beside the camera JSON: `colmap` (the default)
/// or `xml`, the camera XML that the reference app imports (pxc-ecju; a choice because that app's
/// own camera export offers several formats), with original photos only; the COLMAP settings
/// (`names`, `image_root`, `tie_points`, `colmap_encoding`) have no effect with it.
const C12_PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "mode",
        kind: ParamKind::Choice(&[MODE_ORIGINAL, MODE_UNDISTORTED]),
        default: "",
        written: true,
    },
    ParamSpec {
        key: CAMERA_FORMAT,
        kind: ParamKind::Choice(&[FORMAT_COLMAP, FORMAT_XML]),
        default: FORMAT_COLMAP,
        written: false,
    },
    ParamSpec {
        key: CAMERA_NAMES,
        kind: ParamKind::Choice(&[NAMES_FILE, NAMES_LABEL]),
        default: NAMES_FILE,
        written: false,
    },
    ParamSpec { key: "image_root", kind: ParamKind::Folder, default: "", written: false },
    ParamSpec { key: "tie_points", kind: ParamKind::Choice(&["on", "off"]), default: "on", written: false },
    ParamSpec { key: "shift", kind: ParamKind::Vector3, default: "0,0,0", written: false },
    COMPONENT_LARGEST,
    ParamSpec {
        key: "colmap_encoding",
        kind: ParamKind::Choice(&["text", "binary"]),
        default: "text",
        written: false,
    },
    // The undistorted-images mode (M1-08): the pinhole of a frame photo, the views, the image files.
    ParamSpec {
        key: "principal_point",
        kind: ParamKind::Choice(&["kept", "centred"]),
        default: "kept",
        written: false,
    },
    ParamSpec {
        key: "pixels",
        kind: ParamKind::Choice(&["kept", "square"]),
        default: "kept",
        written: false,
    },
    ParamSpec {
        key: "views",
        kind: ParamKind::Choice(&["cover", "one_cropped"]),
        default: "cover",
        written: false,
    },
    ParamSpec {
        key: "image_format",
        kind: ParamKind::Choice(&["png", "jpeg", "tiff"]),
        default: "png",
        written: false,
    },
    ParamSpec {
        key: "jpeg_quality",
        kind: ParamKind::Integer { min: 1, max: 100 },
        default: "90",
        written: false,
    },
];

/// The two C12 modes.
pub const MODE_ORIGINAL: &str = "original_photos";
pub const MODE_UNDISTORTED: &str = "undistorted_images";
/// The parameters of the undistorted-images mode only.
pub const UNDISTORTED_PARAMS: [&str; 5] =
    ["principal_point", "pixels", "views", "image_format", "jpeg_quality"];

/// The C12 parameter that says which file goes beside the camera JSON, and its values.
pub const CAMERA_FORMAT: &str = "format";
pub const FORMAT_COLMAP: &str = "colmap";
pub const FORMAT_XML: &str = "xml";
/// The settings of the COLMAP model, which have no effect with `format` = `xml`.
pub const COLMAP_PARAMS: [&str; 4] = [CAMERA_NAMES, "image_root", "tie_points", "colmap_encoding"];

/// The C12 parameter that says how COLMAP names an image, and its values.
pub const CAMERA_NAMES: &str = "names";
pub const NAMES_FILE: &str = "file";
pub const NAMES_LABEL: &str = "label";

/// `image_root` goes with `names = file` only: needed there, with no effect (refused) by label.
/// The undistorted-images mode names the written images itself: `names` and `image_root` have
/// no effect there, and the settings of that mode none in the original-photos mode.
fn check_camera_params(params: &BTreeMap<String, String>) -> Result<(), String> {
    let undistorted = params.get("mode").is_some_and(|m| m == MODE_UNDISTORTED);
    if params.get(CAMERA_FORMAT).is_some_and(|f| f == FORMAT_XML) {
        if undistorted {
            return Err(format!(
                "format = {FORMAT_XML} writes the cameras of the original photos only (mode = {MODE_ORIGINAL})"
            ));
        }
        if let Some(k) = COLMAP_PARAMS.into_iter().chain(UNDISTORTED_PARAMS).find(|k| params.contains_key(*k))
        {
            return Err(format!(
                "{k} has no effect with format = {FORMAT_XML}: the camera XML names each camera by its label"
            ));
        }
        return Ok(());
    }
    if undistorted {
        return match [CAMERA_NAMES, "image_root"].into_iter().find(|k| params.contains_key(*k)) {
            Some(k) => Err(format!(
                "{k} has no effect with mode = {MODE_UNDISTORTED}: the export names the images it writes"
            )),
            None => Ok(()),
        };
    }
    if let Some(k) = UNDISTORTED_PARAMS.into_iter().find(|k| params.contains_key(*k)) {
        return Err(format!("{k} is a setting of mode = {MODE_UNDISTORTED} only"));
    }
    let by_label = params.get(CAMERA_NAMES).is_some_and(|n| n == NAMES_LABEL);
    match (by_label, params.contains_key("image_root")) {
        (false, false) => Err("a export_cameras step needs the parameter image_root (it has no default) when COLMAP names the images by file (names = file)".into()),
        (true, true) => Err("image_root is a setting of names = file only: names = label names each image by its label".into()),
        _ => Ok(()),
    }
}
/// C12 reads the photos (the image list: paths, pinned hashes), the orientation, and its model
/// frame.
pub static C12: StageInfo = info(
    "c12",
    "export_cameras",
    StepKind::Export,
    &["c01", "c03", "c04"],
    "camera_file",
    &[DESTINATION, MODEL_ORIENTATION_KEY],
)
.with_params(C12_PARAMS);
/// C13 reads the orthomosaic and the model frame state: the export frame is the rotation of the
/// model frame that the job bound (plans/fv/formats.md §3.8).
pub static C13: StageInfo =
    info("c13", "export_raster", StepKind::Export, &["c10", "c04"], "raster_file", &[MODEL_ORIENTATION_KEY])
        .with_params(C13_PARAMS);
/// The second export step kind of MVP-C13: a surface, full (C8) or decimated (C9), as PLY, OBJ,
/// or glTF with vertex colours. It has the package id `c13s`.
pub static C13S: StageInfo = info(
    "c13s",
    "export_surface",
    StepKind::Export,
    &["c08", "c09", "c04"],
    "surface_file",
    &[MODEL_ORIENTATION_KEY],
)
.with_one_of(&["c08", "c09"])
.with_params(C13S_PARAMS);

/// Every stage, in plan order.
#[rustfmt::skip]
pub static INFOS: &[&StageInfo] = &[
    &C01,
    &C01Q,
    &C02,
    &C03,
    &C04,
    &C05,
    &C06,
    &C07,
    &C08,
    &C09,
    &C10,
    &C11,
    &C12,
    &C13,
    &C13S,
];

/// A stage by its id (`c06`) or its step kind name (`dense_cloud`).
pub fn stage_info(key: &str) -> Option<&'static StageInfo> {
    INFOS.iter().copied().find(|s| s.id == key || s.name == key)
}

#[cfg(test)]
mod tests {
    use super::INFOS;

    /// Each key of a parameter group names a parameter of its stage, in one group only: a
    /// renamed parameter left in a group would drop out of every dialog.
    #[test]
    fn every_grouped_key_is_a_parameter_of_its_stage_once() {
        for info in INFOS {
            let mut seen = std::collections::BTreeSet::new();
            for g in info.groups {
                for key in g.keys {
                    assert!(
                        info.param(key).is_some(),
                        "{}: group {} names no parameter {key}",
                        info.id,
                        g.name
                    );
                    assert!(seen.insert(*key), "{}: {key} is in two groups", info.id);
                }
            }
        }
    }
}
