//! The cloud header of C6 (plans/fv/dense.md §5.11 "Grid", "Point confidence"; §5
//! "Interfaces"). The dense cloud product of one component has these payloads:
//!
//! - the blocks of points (`points:<n>`) and the support histogram (`support_histogram`), in the
//!   formats of `parallaxcraft-pointcloud` (MVP-C7 reads them);
//! - the octree with levels of detail (`levels`, `level:r…`), in the format of
//!   `parallaxcraft-pointcloud`, for display only (M4-04);
//! - one cloud header ([`CloudHeader`], role [`HEADER_ROLE`]): the frame pair, the work volume,
//!   the stated point spacing, the density, the kernel and its computation inputs, the point
//!   count, the bounds, and the counts of the fusion for the report.
//!
//! Positions are in the internal frame of the component, in its units: never metres by
//! themselves (plans/plan.md §3.4). The stated spacing is in the same units.

use std::collections::BTreeMap;

use parallaxcraft_types::canonical::to_canonical_json;
use parallaxcraft_types::{ContentHash, ContentRef};
use serde::{Deserialize, Serialize};

use crate::container::{ContainerWriter, ReadBudget, ReadError, WriteError};
use crate::depth::VolumeBox;
use crate::schema::{ChunkSpec, Schema};

/// The container kind of the cloud header.
pub const CLOUD_HEADER_KIND: &str = "pxc.cloud.header";
/// The payload role of the cloud header in the product.
pub const HEADER_ROLE: &str = "cloud";
/// The largest header, bytes.
pub const MAX_HEADER_BYTES: u64 = 1 << 20;

const HEADER_CHUNK: u32 = 1;

/// The schema of the cloud header.
pub const CLOUD_HEADER_SCHEMA: Schema = Schema {
    kind: CLOUD_HEADER_KIND,
    version: 2,
    chunks: &[ChunkSpec {
        id: HEADER_CHUNK,
        name: "header",
        required: true,
        max_elements: 1,
        max_bytes: MAX_HEADER_BYTES,
        element_size: None,
    }],
    max_references: 0,
    record_order: "one chunk: the RFC 8785 canonical JSON of the header",
};

/// A cloud header that cannot be written or read.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CloudHeaderError {
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error("the cloud header is not valid: {0}")]
    Invalid(String),
}

fn invalid(m: impl Into<String>) -> CloudHeaderError {
    CloudHeaderError::Invalid(m.into())
}

/// The counts of the fusion, for the report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FusionCounts {
    /// Valid owner samples read from the filtered maps.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub samples: u64,
    /// Samples outside the work volume (they give nothing).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub samples_outside: u64,
    /// Candidate groups made in the cells.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub groups: u64,
    /// Groups rejected because they cannot be separated at the cell size (normal spread or
    /// plane residual above the bounds).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub rejected_inseparable: u64,
    /// Groups rejected because no physical image supports their final point.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub rejected_unsupported: u64,
    /// Groups rejected because their final point is outside the work volume.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub rejected_outside: u64,
    /// Groups removed by thinning (a compatible winner replaces each).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub thinned: u64,
    /// Points with no colour sample in any supporting image: stored grey, counted here (before
    /// the see-through vote).
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub uncoloured: u64,
    /// Points dropped because too many images see through them.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub seen_through: u64,
}

/// The header of a dense cloud.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloudHeader {
    /// The component frame of the positions (payload hash and local id).
    pub frame: ContentRef,
    /// The work volume of the cloud: no point lies outside it.
    pub work_volume: VolumeBox,
    /// The stated point spacing: the cloud cell size, in units of the internal frame.
    pub spacing: f64,
    /// The density setting (percent; the cell is the footprint ÷ √(density/100)).
    pub density: u32,
    /// The median tangent-plane footprint that the cell size came from.
    pub footprint: f64,
    /// The kernel id with its version.
    pub kernel: String,
    /// The computation inputs of the kernel, in canonical text.
    pub params: BTreeMap<String, String>,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub points: u64,
    pub counts: FusionCounts,
    /// The bounding box of the points in the internal frame (lower, upper).
    pub bounds: [[f64; 3]; 2],
}

impl CloudHeader {
    /// The checks of a header: finite values, a positive spacing, at least one point.
    pub fn check(&self) -> Result<(), CloudHeaderError> {
        self.work_volume.rotation().map_err(invalid)?;
        if !(self.spacing.is_finite() && self.spacing > 0.0) {
            return Err(invalid("the spacing is not finite and positive"));
        }
        if !(self.footprint.is_finite() && self.footprint > 0.0) {
            return Err(invalid("the footprint is not finite and positive"));
        }
        if self.points == 0 {
            return Err(invalid("a dense cloud has at least one point"));
        }
        if self.bounds.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("the bounds are not finite"));
        }
        Ok(())
    }

    /// The name and bytes of the header container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), CloudHeaderError> {
        self.check()?;
        let json = to_canonical_json(self).map_err(|e| invalid(e.to_string()))?;
        let mut w = ContainerWriter::new(CLOUD_HEADER_KIND, CLOUD_HEADER_SCHEMA.version)?;
        w.chunk(HEADER_CHUNK, 1, json)?;
        Ok(w.finish()?)
    }

    /// Reads a header, checked against its name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, CloudHeaderError> {
        let c = CLOUD_HEADER_SCHEMA.open(bytes, name, &ReadBudget::unlimited())?;
        let json = c.chunk(HEADER_CHUNK, &ReadBudget { bytes: MAX_HEADER_BYTES })?;
        let header: CloudHeader = serde_json::from_slice(&json).map_err(|e| invalid(e.to_string()))?;
        if json != to_canonical_json(&header).map_err(|e| invalid(e.to_string()))? {
            return Err(invalid("the header is not in canonical form"));
        }
        header.check()?;
        Ok(header)
    }
}
