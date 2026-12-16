use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::ContentHash;

/// A text that is not the canonical decimal form of a 64-bit id.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not a 64-bit id in decimal form: {0:?}")]
pub struct IdParseError(pub String);

macro_rules! persistent_id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        ///
        /// A persistent 64-bit project id: given once and never used again. Its text form is a
        /// decimal string, also in JSON.
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(pub u64);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({})"), self.0)
            }
        }

        impl FromStr for $name {
            type Err = IdParseError;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                crate::u64_text::parse(s).map(Self).ok_or_else(|| IdParseError(s.chars().take(40).collect()))
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.collect_str(&self.0)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let text: std::borrow::Cow<'de, str> = Deserialize::deserialize(d)?;
                text.parse().map_err(D::Error::custom)
            }
        }
    };
}

persistent_id!(
    /// An image record of the project inventory.
    ImageId
);
persistent_id!(
    /// A sensor: one calibration that images share.
    SensorId
);
persistent_id!(
    /// A marker (control, check, or tie).
    MarkerId
);
persistent_id!(
    /// The persistent project id of a component. Its publication record maps a content-local
    /// id to it; a computation key never holds it.
    ComponentId
);
persistent_id!(
    /// The persistent project id of a frame. Its publication record maps a content-local id
    /// to it; a computation key never holds it.
    FrameId
);

/// An id that is local to the canonical content of one artifact (a component or frame of a
/// reconstruction, from its stable order in the result).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LocalId(pub u32);

/// A reference to a component or frame across artifacts: the payload hash of the
/// reconstruction that defines it and its local id there. A computation key names this pair,
/// never a persistent project id; a new external transform or frame status does not change it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentRef {
    /// The payload hash of the artifact that defines the component or frame.
    pub payload: ContentHash,
    /// Its id local to that payload.
    pub local: LocalId,
}
