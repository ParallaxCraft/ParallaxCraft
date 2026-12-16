//! The schema of a container kind. A stage adds one for each artifact kind it writes: its
//! kind name, schema version, chunks with their limits, its record order, and whether it has
//! outgoing references (plans/fv/platform.md §3.4, "Reader checks", "Versions").

use crate::container::{Container, Head, REFERENCES_CHUNK, ReadBudget, ReadError};

/// The limit of a chunk or a reference list that grows with the photo set: the format has none.
/// What a reader may hold is its [`ReadBudget`], which follows the machine's memory.
pub const ANY_SIZE: u64 = u64::MAX;

/// One chunk of a schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSpec {
    /// The chunk id (not 0: that is the reference list).
    pub id: u32,
    /// A short name for documents and errors.
    pub name: &'static str,
    /// The chunk must be present.
    pub required: bool,
    /// The largest element count.
    pub max_elements: u64,
    /// The largest unpacked length, bytes.
    pub max_bytes: u64,
    /// The fixed length of one element, when the chunk is an array of them: then
    /// `unpacked length = element count × element size`.
    pub element_size: Option<u64>,
}

/// The schema of a container kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schema {
    /// The kind name in the container header.
    pub kind: &'static str,
    /// The schema version this build writes; the reader accepts this one only.
    pub version: u32,
    pub chunks: &'static [ChunkSpec],
    /// The largest number of outgoing references; 0 states that the kind has none.
    pub max_references: u64,
    /// The record order and chunking rule, in words, for `docs/artifact-format.md` (D24: the
    /// order never depends on hash-table iteration, threads, or the order tasks end).
    pub record_order: &'static str,
}

impl Schema {
    /// Checks a parsed container against the schema: the kind, the version (a version this
    /// build does not know is unsupported, not damage), the chunks and their limits.
    pub fn check(&self, c: &Container<'_>) -> Result<(), ReadError> {
        self.check_head(c.head())
    }

    /// [`Schema::check`] on a checked head alone, for a reader of single chunks.
    pub fn check_head(&self, c: &Head) -> Result<(), ReadError> {
        self.check_head_with(c, &[])
    }

    /// [`Schema::check_head`] for a kind that also has runs of chunks: `(spec, count)` admits
    /// the ids `spec.id .. spec.id + count` under the limits of `spec` (the tiles of a level).
    /// Which ids of a run must be present is the kind's own check.
    pub fn check_head_with(&self, c: &Head, runs: &[(ChunkSpec, u32)]) -> Result<(), ReadError> {
        if c.kind() != self.kind {
            return Err(ReadError::Malformed(format!("kind {} where {} was expected", c.kind(), self.kind)));
        }
        if c.schema_version() != self.version {
            return Err(ReadError::UnsupportedVersion(format!(
                "{} schema version {}",
                self.kind,
                c.schema_version()
            )));
        }
        for e in c.entries() {
            if e.id == REFERENCES_CHUNK {
                if e.element_count > self.max_references {
                    return Err(ReadError::Malformed(format!("{} has too many references", self.kind)));
                }
                continue;
            }
            let spec = self
                .chunks
                .iter()
                .find(|s| s.id == e.id)
                .or_else(|| runs.iter().find(|(s, n)| e.id >= s.id && e.id - s.id < *n).map(|(s, _)| s))
                .ok_or_else(|| {
                    ReadError::Malformed(format!("{} has an unknown chunk {}", self.kind, e.id))
                })?;
            if e.element_count > spec.max_elements || e.unpacked_len > spec.max_bytes {
                return Err(ReadError::Malformed(format!(
                    "chunk {} of {} is above its limit",
                    spec.name, self.kind
                )));
            }
            if let Some(size) = spec.element_size
                && e.element_count.checked_mul(size) != Some(e.unpacked_len)
            {
                return Err(ReadError::Malformed(format!(
                    "chunk {} of {} does not agree with its element size",
                    spec.name, self.kind
                )));
            }
        }
        for spec in self.chunks.iter().filter(|s| s.required) {
            if c.entry(spec.id).is_none() {
                return Err(ReadError::Malformed(format!("{} has no chunk {}", self.kind, spec.name)));
            }
        }
        Ok(())
    }

    /// Parses bytes as a container of this schema, checked against `name`.
    pub fn open<'a>(
        &self,
        bytes: &'a [u8],
        name: &parallaxcraft_types::ContentHash,
        budget: &ReadBudget,
    ) -> Result<Container<'a>, ReadError> {
        let c = Container::parse(bytes, Some(name), budget)?;
        self.check(&c)?;
        Ok(c)
    }
}
