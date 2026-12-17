//! The changed photos that the user accepted, "Use the changed photos" (plans/fv/app.md §2.10 W10;
//! plans/fv/platform.md §5.16 row "The bytes at a source location differ from the stored hash"):
//! a saved setting of the block, set by a setup edit, that ingest reads.
//!
//! An ingest that finds other bytes at the path of a known image keeps the record with its old
//! bytes and marks it "source changed" (plans/plan.md §3.4: never a new identity in silence). The
//! user's choice names each such image by its label with the content hash of the bytes the
//! ingest saw there; the next ingest that finds exactly those bytes at that path takes them as
//! the image's bytes, with its id and label. Any other bytes stay "source changed": a choice
//! never accepts bytes the user was not shown. Labels are unique in a block and never change.

use std::collections::BTreeMap;

use crate::ContentHash;

/// The name of the saved setting in a revision block, and the key of the stage input of C1.
pub const USE_CHANGED_KEY: &str = "images.use_changed";

/// The accepted new bytes of the changed images: by label, the content hash of the new bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UseChanged(BTreeMap<String, ContentHash>);

impl UseChanged {
    /// Accepts `hash` as the bytes of the image `label`; true when the setting changed.
    pub fn accept(&mut self, label: &str, hash: ContentHash) -> bool {
        self.0.insert(label.to_string(), hash) != Some(hash)
    }

    /// The accepted bytes of an image, if any.
    pub fn accepted(&self, label: &str) -> Option<&ContentHash> {
        self.0.get(label)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The canonical text: a JSON object of the labels in byte order and the hashes in hex. A
    /// stage input carries it only when it is not empty, so a block with none keeps its keys.
    pub fn to_text(&self) -> String {
        serde_json::to_string(&self.0).unwrap_or_default()
    }

    /// Reads the canonical text ([`UseChanged::to_text`]); another form is refused.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let map: BTreeMap<String, ContentHash> = serde_json::from_str(text)
            .map_err(|e| format!("{USE_CHANGED_KEY} is not a list of accepted photos: {e}"))?;
        if map.contains_key("") {
            return Err(format!("{USE_CHANGED_KEY}: an image label is empty"));
        }
        let set = Self(map);
        if set.to_text() != text {
            return Err(format!("{USE_CHANGED_KEY} is not in its canonical form"));
        }
        Ok(set)
    }

    /// The stage input of a set of stage settings: none accepted when the key is absent.
    pub fn of_settings(settings: &BTreeMap<String, String>) -> Result<Self, String> {
        settings.get(USE_CHANGED_KEY).map_or(Ok(Self::default()), |t| Self::from_text(t))
    }
}
