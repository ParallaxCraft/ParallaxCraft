//! The canonical content of a product header (plans/plan.md §4.3 "Artifacts carry no job
//! identity"; plans/fv/platform.md §3.4 "Product header parts").
//!
//! The canonical content holds the payload hashes and what is needed to read them: frames,
//! input content hashes, solution status, usable content, item counts, and limits. It has no
//! job id, attempt id, commit id, time, or project revision, so the same content always has
//! the same bytes (D24). The publication record, which holds those run identities and maps the
//! local component and frame ids to persistent project ids, is a project record
//! (`parallaxcraft-project`).
//!
//! It is stored as a container of kind [`PRODUCT_HEADER_KIND`]: chunk 1 holds the canonical
//! JSON (RFC 8785) of [`ProductContent`]; the reference list names the payloads (bytes
//! needed) and the inputs (provenance only).

use std::collections::BTreeMap;

use parallaxcraft_types::canonical::{CanonicalError, to_canonical_json};
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, SolutionStatus};
use serde::{Deserialize, Serialize};

use crate::container::{ContainerWriter, ReadBudget, ReadError, ReferenceKind, WriteError};
use crate::schema::{ANY_SIZE, ChunkSpec, Schema};

/// The container kind of product headers.
pub const PRODUCT_HEADER_KIND: &str = "pxc.product.header";
/// The chunk that holds the canonical JSON.
pub const CONTENT_CHUNK: u32 = 1;

/// The schema of product headers.
pub const PRODUCT_HEADER_SCHEMA: Schema = Schema {
    kind: PRODUCT_HEADER_KIND,
    version: 1,
    chunks: &[ChunkSpec {
        id: CONTENT_CHUNK,
        name: "content",
        required: true,
        max_elements: 1,
        max_bytes: ANY_SIZE,
        element_size: None,
    }],
    max_references: ANY_SIZE,
    record_order: "one chunk: the RFC 8785 canonical JSON of the content; payloads and inputs sorted by role, then hash",
};

/// A payload or input hash with its role in the product kind.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleHash {
    pub role: String,
    pub hash: ContentHash,
}

/// A component or frame that the canonical content defines, by its content-local id. The
/// publication record maps it to a persistent project id.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalEntity {
    /// `component` or `frame`.
    pub entity: String,
    pub local: LocalId,
}

/// A limit of a product: its own or inherited from an input stage.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limit {
    /// A stable code.
    pub code: String,
    /// Words for the report.
    pub detail: String,
}

/// The item counts of the stage that made the product: each planned item counted once.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemTally {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub planned: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub with_result: u64,
    /// Items with no result, by reason code.
    pub missing: BTreeMap<String, String>,
}

/// The canonical content of a product header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProductContent {
    /// The product kind id (for example `dense_cloud`; a stub kind starts with `stub.`).
    pub product: String,
    /// The version of the product kind.
    pub product_version: u32,
    /// The payload artifacts, sorted.
    pub payloads: Vec<RoleHash>,
    /// The input content hashes, sorted (provenance).
    pub inputs: Vec<RoleHash>,
    /// The internal frame the geometry of the product is in, when it has geometry.
    pub frame: Option<ContentRef>,
    /// The components and frames that this content defines.
    pub defines: Vec<LocalEntity>,
    pub solution_status: SolutionStatus,
    /// Usable content of the product kind (for example `points`), as decimal strings.
    pub usable: BTreeMap<String, String>,
    pub items: ItemTally,
    /// Own and inherited limits, sorted.
    pub limits: Vec<Limit>,
}

/// A product header that cannot be written or read.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ProductError {
    #[error(transparent)]
    Canonical(#[from] CanonicalError),
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error("the product header content is not valid: {0}")]
    Content(String),
}

impl ProductContent {
    /// Puts the lists in their canonical order.
    pub fn normalise(&mut self) {
        self.payloads.sort();
        self.payloads.dedup();
        self.inputs.sort();
        self.inputs.dedup();
        self.defines.sort();
        self.defines.dedup();
        self.limits.sort();
        self.limits.dedup();
    }

    /// The name and bytes of the header container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), ProductError> {
        let mut content = self.clone();
        content.normalise();
        let json = to_canonical_json(&content)?;
        let mut w = ContainerWriter::new(PRODUCT_HEADER_KIND, PRODUCT_HEADER_SCHEMA.version)?;
        for p in &content.payloads {
            w.reference(p.hash, ReferenceKind::NeedsBytes);
        }
        for i in &content.inputs {
            w.reference(i.hash, ReferenceKind::Provenance);
        }
        w.chunk(CONTENT_CHUNK, 1, json)?;
        Ok(w.finish()?)
    }

    /// Reads a header container, checked against its name.
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, ProductError> {
        // The bytes are in memory already: the read of the store had the budget.
        let held = ReadBudget::unlimited();
        let c = PRODUCT_HEADER_SCHEMA.open(bytes, name, &held)?;
        let json = c.chunk(CONTENT_CHUNK, &held)?;
        let content: ProductContent =
            serde_json::from_slice(&json).map_err(|e| ProductError::Content(e.to_string()))?;
        let canonical = to_canonical_json(&content)?;
        if json != canonical {
            return Err(ProductError::Content("the content is not in canonical form".into()));
        }
        Ok(content)
    }
}
