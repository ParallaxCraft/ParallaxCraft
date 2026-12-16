//! The saved confidence threshold (plans/fv/dense.md §5.11 "Saved confidence threshold", C7): a
//! minimum support count, the number of physical images that support a point. One value per
//! project, with no product id, from 1 to 255, inclusive: a point whose count equals the
//! threshold is kept. The default is ours and lives here only: no front end has a copy.

use std::fmt;

/// The name of the saved setting in a revision block, and the key of the stage input.
pub const CONFIDENCE_THRESHOLD_KEY: &str = "dense.confidence_threshold";
/// The name of the saved upper bound (C7, optional; none saved: no upper bound). The point
/// export and the cloud view read it; the surface (C8) never does.
pub const CONFIDENCE_MAX_KEY: &str = "dense.confidence_max";

/// A value that is not a confidence threshold.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ThresholdError {
    #[error("the confidence threshold is {0}: it is a whole number from 1 to 255")]
    OutOfRange(u64),
    #[error("{0:?} is not a confidence threshold: it is a whole number from 1 to 255")]
    NotANumber(String),
    #[error("the confidence maximum {max} is below the minimum {min}: no point would be kept")]
    EmptyRange { min: u8, max: u8 },
}

/// A minimum support count, 1 to 255.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConfidenceThreshold(u8);

impl ConfidenceThreshold {
    pub const MIN: u8 = 1;
    pub const MAX: u8 = u8::MAX;
    /// The value that a project has until the user saves one: a point that three physical
    /// images support. (Ours; to be tested on the synthetic scenes of M4, never taken from
    /// another program.)
    pub const DEFAULT: Self = Self(3);

    /// A threshold from a number; 0 and anything above 255 are refused.
    pub fn new(value: u64) -> Result<Self, ThresholdError> {
        match u8::try_from(value) {
            Ok(v) if v >= Self::MIN => Ok(Self(v)),
            _ => Err(ThresholdError::OutOfRange(value)),
        }
    }

    /// The count as a number.
    pub fn get(self) -> u8 {
        self.0
    }

    /// Whether a point with this support count is kept: the bound is inclusive.
    pub fn keeps(self, support: u8) -> bool {
        support >= self.0
    }

    /// Reads the canonical text: decimal, no sign, no leading zero.
    pub fn from_text(text: &str) -> Result<Self, ThresholdError> {
        let value =
            crate::u64_text::parse(text).ok_or_else(|| ThresholdError::NotANumber(text.to_string()))?;
        Self::new(value)
    }
}

impl fmt::Display for ConfidenceThreshold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The confidence filter of the point export and the cloud view: the saved minimum and an
/// optional maximum. A point is kept when `min <= support <= max` (both bounds inclusive).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConfidenceFilter {
    pub min: ConfidenceThreshold,
    pub max: Option<ConfidenceThreshold>,
}

impl ConfidenceFilter {
    /// A filter; a maximum below the minimum is refused.
    pub fn new(min: ConfidenceThreshold, max: Option<ConfidenceThreshold>) -> Result<Self, ThresholdError> {
        match max {
            Some(m) if m < min => Err(ThresholdError::EmptyRange { min: min.get(), max: m.get() }),
            _ => Ok(Self { min, max }),
        }
    }

    /// Whether a point with this support count is kept.
    pub fn keeps(self, support: u8) -> bool {
        self.min.keeps(support) && self.max.is_none_or(|m| support <= m.get())
    }
}

impl From<ConfidenceThreshold> for ConfidenceFilter {
    /// The minimum alone: no upper bound.
    fn from(min: ConfidenceThreshold) -> Self {
        Self { min, max: None }
    }
}

impl fmt::Display for ConfidenceFilter {
    /// `5` (no maximum) or `5 to 9`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.max {
            Some(max) => write!(f, "{} to {max}", self.min),
            None => write!(f, "{}", self.min),
        }
    }
}
