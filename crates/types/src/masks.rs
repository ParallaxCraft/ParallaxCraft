//! The mask import of a block (M1-01; plans/fv/formats.md §7.5 row "Masks"; plans/fv/sparse.md
//! §5.1 "Usable source region"): a saved setting of the block that names the folder of the
//! mask files and the pattern of their names. Ingest reads the masks in the stored pixel frame of
//! each photo and makes its usable source region from them, with no new decode of the photo.

use serde::{Deserialize, Serialize};

/// The name of the saved setting in a revision block, and the key of the stage input of C1.
pub const MASKS_KEY: &str = "images.masks";

/// The field of a pattern that stands for the file name of the photo without its extension.
pub const FILENAME_FIELD: &str = "{filename}";

/// The pattern of a mask import that names none.
pub const DEFAULT_MASK_PATTERN: &str = "{filename}_mask.png";

/// Where the masks of the photos are: one file per photo, in `folder`, named by `pattern`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskImport {
    /// The mask folder, absolute.
    pub folder: String,
    /// The name of the mask of a photo, relative to the folder with `/`: [`FILENAME_FIELD`]
    /// once, for example `{filename}_mask.png`.
    pub pattern: String,
}

impl MaskImport {
    /// The checks: an absolute folder, a pattern with the field once, no empty, `.` or `..` part.
    pub fn new(folder: String, pattern: String) -> Result<Self, String> {
        if !std::path::Path::new(&folder).is_absolute() {
            return Err(format!("the mask folder {folder:?} is not an absolute path"));
        }
        if pattern.matches(FILENAME_FIELD).count() != 1 {
            return Err(format!("the mask pattern {pattern:?} needs the field {FILENAME_FIELD} once"));
        }
        if pattern.split('/').any(|p| p.is_empty() || p == "." || p == "..") || pattern.contains('\\') {
            return Err(format!("the mask pattern {pattern:?} must stay inside the mask folder"));
        }
        Ok(Self { folder, pattern })
    }

    /// The path of the mask of a photo (relative to the folder), from the photo's path.
    pub fn mask_path(&self, photo_path: &str) -> String {
        let name = photo_path.rsplit('/').next().unwrap_or(photo_path);
        let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
        self.pattern.replace(FILENAME_FIELD, stem)
    }

    /// The canonical text of the stage input.
    pub fn to_text(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Reads the canonical text; another form is refused.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let m: Self =
            serde_json::from_str(text).map_err(|e| format!("{MASKS_KEY} is not a mask import: {e}"))?;
        let m = Self::new(m.folder, m.pattern)?;
        if m.to_text() != text {
            return Err(format!("{MASKS_KEY} is not in its canonical form"));
        }
        Ok(m)
    }
}
