//! The excluded images of a block (MVP-C1 settings; plans/plan.md §8.2 "a disabled image keeps
//! its features"; plans/fv/platform.md §5.16 row "An image disabled"): a saved setting of the
//! block, set by a setup edit, that names images by their label. An excluded image stays in the
//! inventory with its features; the stages that choose the images to use (C2, C5, C10) leave it
//! out and report how many they left out. Labels are unique in a block and never change after the
//! first ingest, so the setting can name an image before or after the ingest that reads it.

use std::collections::BTreeSet;

/// The name of the saved setting in a revision block, and the key of the stage input.
pub const EXCLUDED_IMAGES_KEY: &str = "images.excluded";

/// The labels of the excluded images: sorted, each once, none empty.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExcludedImages(BTreeSet<String>);

impl ExcludedImages {
    /// The set of these labels. An empty label is refused.
    pub fn new<I: IntoIterator<Item = String>>(labels: I) -> Result<Self, String> {
        let set: BTreeSet<String> = labels.into_iter().collect();
        if set.contains("") {
            return Err("an image label is empty".into());
        }
        Ok(Self(set))
    }

    /// Reads the canonical text of a stage input ([`ExcludedImages::to_text`]).
    pub fn from_text(text: &str) -> Result<Self, String> {
        let labels: Vec<String> = serde_json::from_str(text)
            .map_err(|e| format!("{EXCLUDED_IMAGES_KEY} is not a list of image labels: {e}"))?;
        let set = Self::new(labels)?;
        if set.to_text() != text {
            return Err(format!("{EXCLUDED_IMAGES_KEY} is not in its canonical form: {text:?}"));
        }
        Ok(set)
    }

    /// The canonical text: a JSON array of the labels in byte order. A stage input carries it
    /// only when the set is not empty, so a block with no excluded image keeps its keys.
    pub fn to_text(&self) -> String {
        serde_json::to_string(&self.0.iter().collect::<Vec<_>>()).unwrap_or_default()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn contains(&self, label: &str) -> bool {
        self.0.contains(label)
    }

    pub fn labels(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    /// Adds labels; true when the set changed.
    pub fn exclude<'a>(&mut self, labels: impl IntoIterator<Item = &'a str>) -> bool {
        let before = self.0.len();
        self.0.extend(labels.into_iter().filter(|l| !l.is_empty()).map(str::to_string));
        self.0.len() != before
    }

    /// Removes labels; true when the set changed.
    pub fn include<'a>(&mut self, labels: impl IntoIterator<Item = &'a str>) -> bool {
        let before = self.0.len();
        for l in labels {
            self.0.remove(l);
        }
        self.0.len() != before
    }

    /// The stage input of a set of stage settings: the set, empty when the key is absent.
    pub fn of_settings(settings: &std::collections::BTreeMap<String, String>) -> Result<Self, String> {
        settings.get(EXCLUDED_IMAGES_KEY).map_or(Ok(Self::default()), |t| Self::from_text(t))
    }
}
