//! The support-count histogram of a cloud: for each count from 1 to 255, the number of points
//! with exactly that count. It is of the full-resolution cloud before any threshold (never of a
//! display level), so a change of the threshold in a dialog never reads the cloud.

use parallaxcraft_types::{ConfidenceFilter, ConfidenceThreshold};

use crate::CloudError;

/// The number of counts: 1 to 255.
pub const BINS: usize = 255;
/// The size of the stored form: 255 counts of 8 bytes, little endian, count 1 first.
pub const BYTES: usize = BINS * 8;

/// The histogram of support counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupportHistogram {
    /// `counts[s - 1]` is the number of points with support count `s`.
    counts: [u64; BINS],
}

impl Default for SupportHistogram {
    fn default() -> Self {
        Self { counts: [0; BINS] }
    }
}

impl SupportHistogram {
    pub fn new() -> Self {
        Self::default()
    }

    /// Counts the points of one block (their support counts). A count of 0 is refused and
    /// nothing is added.
    pub fn add(&mut self, support: &[u8]) -> Result<(), CloudError> {
        if let Some(index) = support.iter().position(|s| *s == 0) {
            return Err(CloudError::ZeroSupport { index: index as u64 });
        }
        let mut next = self.counts;
        for s in support {
            // `s >= 1` was checked, so the slot is there.
            if let Some(slot) = next.get_mut(usize::from(*s) - 1) {
                *slot = slot.checked_add(1).ok_or_else(|| CloudError::Invalid("a count overflows".into()))?;
            }
        }
        self.counts = next;
        Ok(())
    }

    /// The number of points with support count `support` (0 for a count outside 1 to 255).
    pub fn count(&self, support: u8) -> u64 {
        usize::from(support).checked_sub(1).and_then(|i| self.counts.get(i)).copied().unwrap_or(0)
    }

    /// All points.
    pub fn total(&self) -> u64 {
        self.counts.iter().fold(0u64, |a, c| a.saturating_add(*c))
    }

    /// The points that the threshold keeps: support count at or above it.
    pub fn kept(&self, threshold: ConfidenceThreshold) -> u64 {
        self.counts.iter().skip(usize::from(threshold.get()) - 1).fold(0u64, |a, c| a.saturating_add(*c))
    }

    /// The points that a filter keeps: support count from its minimum to its maximum.
    pub fn kept_in(&self, filter: ConfidenceFilter) -> u64 {
        self.kept(filter.min) - self.above(filter)
    }

    /// The points above the maximum of a filter (0 with no maximum). `below(min) + kept_in +
    /// above = total`.
    pub fn above(&self, filter: ConfidenceFilter) -> u64 {
        let Some(max) = filter.max else { return 0 };
        self.counts.iter().skip(usize::from(max.get())).fold(0u64, |a, c| a.saturating_add(*c))
    }

    /// The points that the threshold marks: support count below it. `kept + below = total`.
    pub fn below(&self, threshold: ConfidenceThreshold) -> u64 {
        self.counts.iter().take(usize::from(threshold.get()) - 1).fold(0u64, |a, c| a.saturating_add(*c))
    }

    /// The counts for the dialog: index 0 is support count 1.
    pub fn counts(&self) -> &[u64; BINS] {
        &self.counts
    }

    /// The stored form (a plain artifact).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.counts.iter().flat_map(|c| c.to_le_bytes()).collect()
    }

    /// Reads the stored form; any other length is damage.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CloudError> {
        if bytes.len() != BYTES {
            return Err(CloudError::Damaged(format!(
                "a support histogram has {BYTES} bytes, this has {}",
                bytes.len()
            )));
        }
        let mut counts = [0u64; BINS];
        for (slot, word) in counts.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *slot = u64::from_le_bytes(*word);
        }
        let h = Self { counts };
        if h.counts.iter().try_fold(0u64, |a, c| a.checked_add(*c)).is_none() {
            return Err(CloudError::Damaged("the counts add up to more than 2^64".into()));
        }
        Ok(h)
    }
}
