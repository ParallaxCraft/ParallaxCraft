#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Layer 0 types of ParallaxCraft: ids, content hashes, poses, similarity transforms, the
//! statuses that products and frames carry, and the shared sensor schema.
//!
//! No IO and no hashing here: [`ContentHash`] is only the value; `parallaxcraft-artifact`
//! computes it. The conventions (frames, units, pixel positions, transform directions) are in
//! `docs/conventions.md`; this crate follows them:
//!
//! - A camera pose maps the scene to the camera: `x_camera = R · x_scene + t` ([`Pose`]).
//! - A similarity maps the internal frame of a component to its world frame:
//!   `x_world = s · R · x_internal + t`, with `s > 0` and a proper rotation ([`Similarity`]).
//! - Persistent ids are 64 bit and are written as decimal strings in every text form, because
//!   RFC 8785 (I-JSON) numbers hold only integers up to 2^53 exactly.
//! - A reference to a component or frame across artifacts is (payload hash, local id)
//!   ([`ContentRef`]), never a persistent project id.

/// The display name of the app: the one constant that holds it besides the package metadata, so a
/// rename is one change (plans/fv/app.md §1.4). `cargo xtask names` finds other uses in strings.
/// Command ids, document ids, artifact kinds and protocol names never contain it.
pub const APP_NAME: &str = "ParallaxCraft";

pub mod canonical;
mod excluded;
mod hash;
mod ids;
pub mod items;
mod masks;
mod pose;
pub mod project_path;
mod resources;
pub mod sensor;
mod sensor_edits;
mod similarity;
mod status;
mod threshold;
mod use_changed;

/// The name of the saved setting of the work volumes that the user gave by numbers (MVP-C4;
/// plans/fv/app.md §6.6 "Work volume editing"), in a revision block and as a stage input. The
/// value is the canonical JSON text that the C4 stage defines.
pub const WORK_VOLUME_KEY: &str = "model_frame.work_volume";

/// The name of the saved setting of the model frames that the user set by hand (pxc-gx1b), in a
/// revision block and as a stage input; the canonical JSON text that the C4 stage defines.
pub const MODEL_ORIENTATION_KEY: &str = "model_frame.orientation";

/// The prefix of a task parameter that tells a task where to find source bytes (D14.11): access
/// data, never part of a task key, so a relink to the same bytes keeps every key. The bytes are
/// pinned by their content hash, which is a keyed parameter or input.
pub const LOCATION_PARAM_PREFIX: &str = "loc.";

/// The task parameter that gives each task of an export step its staging place: the absolute
/// path of the staging name beside the destination, which the host reserved in the step's export
/// intent before any task of the step ran (plans/fv/jobs.md §4.6 "Export publication"). It is part
/// of the task key, so an encoding of another export operation is never a cache hit: its files
/// are at another staging place, and the store keeps no copy of them.
pub const EXPORT_STAGING_PARAM: &str = "export.staging";

pub use excluded::{EXCLUDED_IMAGES_KEY, ExcludedImages};
pub use hash::{ContentHash, HashParseError};
pub use ids::{ComponentId, ContentRef, FrameId, IdParseError, ImageId, LocalId, MarkerId, SensorId};
pub use items::{ItemResult, ItemSpec, KeepRule};
pub use masks::{DEFAULT_MASK_PATTERN, FILENAME_FIELD, MASKS_KEY, MaskImport};
pub use pose::{Pose, PoseError};
pub use resources::{DeclaredStorage, Resources};
pub use sensor_edits::{
    LensPreset, SENSOR_EDITS_KEY, SPLIT_KEY_FIELDS, SensorEdit, SensorEdits, SensorSetup, SetupArgs, SplitBy,
    TermSetup, UserTermState, term_name, term_of_name,
};
pub use similarity::{Similarity, SimilarityError};
pub use status::{ChainStatus, FrameStatus, SolutionStatus};
pub use threshold::{
    CONFIDENCE_MAX_KEY, CONFIDENCE_THRESHOLD_KEY, ConfidenceFilter, ConfidenceThreshold, ThresholdError,
};
pub use use_changed::{USE_CHANGED_KEY, UseChanged};

/// The `serde` form of a 64-bit count or offset: a decimal string (RFC 8785 cannot hold every
/// `u64`). Use with `#[serde(with = "parallaxcraft_types::u64_text")]`.
pub mod u64_text {
    use serde::{Deserialize, Deserializer, Serializer, de::Error as _};

    /// Writes the value as a decimal string.
    pub fn serialize<S: Serializer>(value: &u64, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(value)
    }

    /// Reads a decimal string with no sign, no leading zero (except "0"), and no other text.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
        let text: std::borrow::Cow<'de, str> = Deserialize::deserialize(d)?;
        parse(&text).ok_or_else(|| D::Error::custom(format!("not a canonical decimal u64: {text:?}")))
    }

    /// Parses the canonical decimal form of a `u64`.
    pub fn parse(text: &str) -> Option<u64> {
        let canonical = !text.is_empty()
            && text.bytes().all(|b| b.is_ascii_digit())
            && (text == "0" || !text.starts_with('0'));
        if canonical { text.parse().ok() } else { None }
    }
}
