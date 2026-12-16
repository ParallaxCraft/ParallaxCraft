//! The side file of a point export (plans/fv/formats.md §3.8 and §7.2 "the result of every
//! geometry export states its frame and the shift that was applied, and the side file holds
//! both"). A PLY has no frame, unit, or threshold, so this file always goes with it, in one
//! output folder. JSON, written in a fixed field order with counts as decimal strings (D24; ids
//! and counts can pass 2^53).

use serde::{Deserialize, Serialize};

use crate::ply::PointEncoding;
use crate::{ExportTransform, FormatError};

/// The name of the format of the side file.
pub const SIDE_FORMAT: &str = "parallaxcraft.point-export";

/// The side file of one point export.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointSideFile {
    pub format: String,
    pub version: u32,
    /// The name of the point file in the same folder.
    pub file: String,
    /// The number of points in the file (decimal text).
    pub points: String,
    /// The positions' type in the file.
    pub precision: String,
    /// How the points are written: `ply_binary`, `ply_ascii`, or `text`.
    pub encoding: PointEncoding,
    /// The values of a point in file order (`x y z`, then the attributes written): the PLY
    /// property names, and the columns of a text file, which has no header.
    pub columns: Vec<String>,
    /// The frame of the file: `model` in the MVP.
    pub frame: String,
    /// The frame status: `scale_not_known`, `scaled`, or `georeferenced`.
    pub frame_status: String,
    /// The unit of the coordinates (`model units` when the scale is not known).
    pub unit: String,
    /// The coordinate reference system, only when one is known (none in the MVP).
    pub crs: Option<String>,
    /// The component, as its id local to the cloud's frame definition.
    pub component: u32,
    /// The canonical content identity of the exported product (hex): the dense cloud, or the
    /// orientation whose tie points the file holds.
    pub cloud: String,
    /// What the points are: `dense_cloud` or `tie_points`.
    pub source: String,
    /// The transform applied by the writer: `x_file = scale · rotation · x_internal + shift`.
    /// Its `shift` is the frame translation minus [`PointSideFile::shift`].
    pub transform: ExportTransform,
    /// The shift that the request subtracted from every coordinate of the export frame, in
    /// file units (formats §3.8: the shift comes last); zero when none was asked.
    pub shift: [f64; 3],
    /// The saved confidence threshold: a point is in the file when its support count is at
    /// least this value. None for a source with no native confidence (tie points): no point
    /// was filtered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_min: Option<u8>,
    /// The saved upper bound, when there is one: a point is in the file only when its support
    /// count is at most this value too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_max: Option<u8>,
}

impl PointSideFile {
    /// The bytes of the file: pretty JSON with a final newline.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        let mut bytes = serde_json::to_vec_pretty(self).map_err(|e| FormatError::Invalid(e.to_string()))?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    /// Reads a side file, checked.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FormatError> {
        let file: Self = serde_json::from_slice(bytes).map_err(|e| FormatError::Invalid(e.to_string()))?;
        if file.format != SIDE_FORMAT || file.version != 1 {
            return Err(FormatError::Invalid(format!("not a point export side file: {}", file.format)));
        }
        file.transform.validate()?;
        Ok(file)
    }
}
