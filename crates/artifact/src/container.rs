//! The container byte layout, version 1 (`docs/artifact-format.md` is the normative text).
//!
//! ```text
//! offset  size  field
//! header (96 bytes)
//!  0       8    magic "PXCART1\n"
//!  8       4    container version (u32) = 1
//! 12       4    schema version (u32) of the kind
//! 16       4    header length (u32) = 96
//! 20       4    chunk count (u32)
//! 24       8    table length (u64) = chunk count × 80
//! 32       8    container length (u64): header, table, chunks, and padding
//! 40      32    kind: ASCII [a-z0-9._], zero padded
//! 72       4    flags (u32) = 0
//! 76      20    reserved, zero
//! chunk table (80 bytes per entry, entries in ascending chunk id, ids unique)
//!  0       4    chunk id (u32)
//!  4       2    codec (u16): 0 = none, 1 = LZ4, 3 = the record filter then LZ4
//!               ([`crate::codec`]; 2 and 4 are reserved)
//!  6       2    reserved, zero
//!  8       8    element count (u64)
//! 16       8    offset (u64) from the start of the container
//! 24       8    stored length (u64)
//! 32       8    unpacked length (u64)
//! 40      32    BLAKE3 hash of the stored bytes
//! 72       8    reserved, zero
//! chunks: in table order; each starts at the next multiple of 8 after the end of the one
//! before it (the first after the table); the gap is zero padding; the container ends at the
//! end of the last chunk (the table when there is none).
//! ```
//!
//! All numbers are little-endian. The name of a container is BLAKE3 in key-derivation mode,
//! with the context [`NAME_CONTEXT`], over the header and the table bytes. The table holds
//! the hash of each chunk's stored bytes, so the name covers every byte, and a chunk can be
//! checked alone before it is used, and then decoded alone (each chunk is coded on its own).
//!
//! Chunk id 0 is the reference list of every container ([`REFERENCES_CHUNK`]): the outgoing
//! references, readable with no knowledge of the kind.

use std::borrow::Cow;

use parallaxcraft_types::ContentHash;
use rayon::prelude::*;

pub use crate::codec::Codec;
use crate::codec::{self, Segment};

/// The magic bytes of container version 1. They fix the hash rule and the place of the header
/// and table lengths.
pub const MAGIC: [u8; 8] = *b"PXCART1\n";
/// The container version this build writes and reads.
pub const CONTAINER_VERSION: u32 = 1;
/// The header length.
pub const HEADER_LEN: usize = 96;
/// The length of one table entry.
pub const ENTRY_LEN: usize = 80;
/// The alignment of chunk starts.
pub const ALIGN: u64 = 8;
/// The BLAKE3 key-derivation context of container names.
pub const NAME_CONTEXT: &str = "ParallaxCraft 2026-12-06 artifact container v1 name";
/// The largest number of chunks of one container.
pub const MAX_CHUNKS: u32 = 1 << 20;
/// The chunk id of the reference list.
pub const REFERENCES_CHUNK: u32 = 0;
/// The largest kind name.
pub const MAX_KIND_LEN: usize = 32;

/// A container that cannot be read. Each kind says which integrity outcome it is.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReadError {
    /// Not the magic of a container this build knows: unsupported, not damage.
    #[error("not a known container (magic)")]
    UnknownMagic,
    /// The header and table do not hash to the expected name: damage.
    #[error("the container header and table do not match the name")]
    NameMismatch,
    /// A required version that this build does not know: not damage.
    #[error("unsupported version: {0}")]
    UnsupportedVersion(String),
    /// A format rule is broken: damage.
    #[error("the container breaks the format: {0}")]
    Malformed(String),
    /// A chunk does not match its table entry: damage of that chunk.
    #[error("chunk {0} does not match its hash")]
    ChunkDamaged(u32),
    /// A valid size above the reader's memory budget: a resource error, not an integrity
    /// outcome.
    #[error("the read needs {needed} bytes; the budget is {budget}")]
    OverBudget {
        /// Bytes the read needs.
        needed: u64,
        /// The budget.
        budget: u64,
    },
    /// The chunk is not in the container.
    #[error("the container has no chunk {0}")]
    NoChunk(u32),
}

impl ReadError {
    /// Whether the error confirms damage of the bytes that were read.
    pub fn is_damage(&self) -> bool {
        matches!(self, ReadError::NameMismatch | ReadError::Malformed(_) | ReadError::ChunkDamaged(_))
    }
}

/// The memory budget of a reader: all buffers that are live at the same time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadBudget {
    /// Bytes.
    pub bytes: u64,
}

impl ReadBudget {
    /// No budget limit (for bytes that are already in memory).
    pub fn unlimited() -> Self {
        Self { bytes: u64::MAX }
    }
}

/// The chunks of a container are checked on the threads of the caller's pool when they hold at
/// least this many stored bytes together ([`Container::check_all_chunks`]).
const PARALLEL_CHECK: u64 = 1 << 20;

/// One entry of the chunk table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkEntry {
    pub id: u32,
    pub codec: Codec,
    pub element_count: u64,
    pub offset: u64,
    pub stored_len: u64,
    pub unpacked_len: u64,
    pub hash: ContentHash,
}

/// The checked header and table of a container, without its chunks: what a ranged reader
/// holds before it reads a chunk (plans/fv/platform.md §3.4 "Checked ranged reads").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Head {
    kind: String,
    schema_version: u32,
    entries: Vec<ChunkEntry>,
    name: ContentHash,
    table_end: u64,
    total_len: u64,
}

/// A parsed container over bytes in memory. The header and table are checked against the
/// name, the padding is checked to be zero, and each chunk is checked when it is read.
#[derive(Debug)]
pub struct Container<'a> {
    bytes: &'a [u8],
    head: Head,
}

fn le_u16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn le_u32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn le_u64(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

fn align_up(v: u64) -> Option<u64> {
    v.checked_add(ALIGN - 1).map(|x| x / ALIGN * ALIGN)
}

/// The name of a container from its header and table bytes.
pub fn container_name(header_and_table: &[u8]) -> ContentHash {
    let mut h = blake3::Hasher::new_derive_key(NAME_CONTEXT);
    h.update(header_and_table);
    ContentHash::from_bytes(*h.finalize().as_bytes())
}

pub(crate) fn valid_kind(kind: &str) -> bool {
    !kind.is_empty()
        && kind.len() <= MAX_KIND_LEN
        && kind.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'_')
}

impl Head {
    /// The length of the header and table that a container with this header has: the bytes a
    /// ranged reader reads first. `header` is at least the first [`HEADER_LEN`] bytes.
    pub fn header_and_table_len(header: &[u8]) -> Result<u64, ReadError> {
        let malformed = |m: &str| ReadError::Malformed(m.to_string());
        if header.get(..8) != Some(&MAGIC[..]) {
            return Err(ReadError::UnknownMagic);
        }
        let chunk_count = le_u32(header, 20).ok_or_else(|| malformed("the header is cut short"))?;
        let table_len = le_u64(header, 24).ok_or_else(|| malformed("the header is cut short"))?;
        if chunk_count > MAX_CHUNKS {
            return Err(malformed("too many chunks"));
        }
        if table_len != u64::from(chunk_count) * ENTRY_LEN as u64 {
            return Err(malformed("the table length does not agree with the chunk count"));
        }
        Ok(HEADER_LEN as u64 + table_len)
    }

    /// Parses and checks the header and table, given at the start of `prefix`, of a container
    /// whose file is `file_len` bytes long. With `expected`, the header and table must hash to
    /// that name (checked before the versions, so damage is never taken for an unknown
    /// version). The table allocation is checked against `budget`.
    pub fn parse(
        prefix: &[u8],
        file_len: u64,
        expected: Option<&ContentHash>,
        budget: &ReadBudget,
    ) -> Result<Self, ReadError> {
        let malformed = |m: &str| ReadError::Malformed(m.to_string());
        let table_end = Self::header_and_table_len(prefix)?;
        let header = prefix.get(..HEADER_LEN).ok_or_else(|| malformed("the header is cut short"))?;
        let chunk_count = le_u32(header, 20).ok_or_else(|| malformed("header"))?;
        let total_len = le_u64(header, 32).ok_or_else(|| malformed("header"))?;
        if total_len != file_len {
            return Err(malformed("the container length does not agree with the file length"));
        }
        let table_len = table_end - HEADER_LEN as u64;
        if table_len > budget.bytes {
            return Err(ReadError::OverBudget { needed: table_len, budget: budget.bytes });
        }
        let table_end = usize::try_from(table_end).map_err(|_| malformed("table length"))?;
        let header_and_table = prefix.get(..table_end).ok_or_else(|| malformed("the table is cut short"))?;
        let name = container_name(header_and_table);
        if let Some(expected) = expected
            && name != *expected
        {
            return Err(ReadError::NameMismatch);
        }
        // Versions only after the name check.
        let version = le_u32(header, 8).ok_or_else(|| malformed("header"))?;
        if version != CONTAINER_VERSION {
            return Err(ReadError::UnsupportedVersion(format!("container version {version}")));
        }
        let schema_version = le_u32(header, 12).ok_or_else(|| malformed("header"))?;
        if le_u32(header, 16) != Some(HEADER_LEN as u32) {
            return Err(malformed("the header length is not 96"));
        }
        if le_u32(header, 72) != Some(0) || header.get(76..96).is_none_or(|r| r.iter().any(|b| *b != 0)) {
            return Err(malformed("flags or reserved header bytes are not zero"));
        }
        let kind_field = header.get(40..72).ok_or_else(|| malformed("header"))?;
        let kind_len = kind_field.iter().position(|b| *b == 0).unwrap_or(MAX_KIND_LEN);
        if kind_field.get(kind_len..).is_some_and(|rest| rest.iter().any(|b| *b != 0)) {
            return Err(malformed("the kind field has bytes after its zero padding"));
        }
        let kind = std::str::from_utf8(kind_field.get(..kind_len).unwrap_or_default())
            .map_err(|_| malformed("the kind is not ASCII"))?
            .to_string();
        if !valid_kind(&kind) {
            return Err(malformed("the kind is not a valid kind name"));
        }

        let mut entries = Vec::with_capacity(chunk_count as usize);
        let mut expected_offset = align_up(table_end as u64).ok_or_else(|| malformed("offset"))?;
        let mut previous_end = table_end as u64;
        for i in 0..chunk_count as usize {
            let at = HEADER_LEN + i * ENTRY_LEN;
            let e = prefix.get(at..at + ENTRY_LEN).ok_or_else(|| malformed("table"))?;
            let id = le_u32(e, 0).ok_or_else(|| malformed("table"))?;
            let codec = match le_u16(e, 4) {
                Some(c) => {
                    Codec::of_code(c).ok_or_else(|| ReadError::UnsupportedVersion(format!("codec {c}")))?
                }
                None => return Err(malformed("table")),
            };
            if le_u16(e, 6) != Some(0) || le_u64(e, 72) != Some(0) {
                return Err(malformed("reserved table bytes are not zero"));
            }
            let element_count = le_u64(e, 8).ok_or_else(|| malformed("table"))?;
            let offset = le_u64(e, 16).ok_or_else(|| malformed("table"))?;
            let stored_len = le_u64(e, 24).ok_or_else(|| malformed("table"))?;
            let unpacked_len = le_u64(e, 32).ok_or_else(|| malformed("table"))?;
            let hash: [u8; 32] =
                e.get(40..72).and_then(|h| h.try_into().ok()).ok_or_else(|| malformed("table"))?;
            if let Some(prev) = entries.last().map(|p: &ChunkEntry| p.id)
                && id <= prev
            {
                return Err(malformed("chunk ids are not unique and ascending"));
            }
            if offset != expected_offset {
                return Err(malformed("a chunk does not start at its aligned place"));
            }
            if codec == Codec::None && unpacked_len != stored_len {
                return Err(malformed("an unpacked length differs from the stored length"));
            }
            let end = offset.checked_add(stored_len).ok_or_else(|| malformed("chunk range"))?;
            if end > total_len {
                return Err(malformed("a chunk range is outside the container"));
            }
            entries.push(ChunkEntry {
                id,
                codec,
                element_count,
                offset,
                stored_len,
                unpacked_len,
                hash: ContentHash::from_bytes(hash),
            });
            previous_end = end;
            expected_offset = align_up(end).ok_or_else(|| malformed("offset"))?;
        }
        if previous_end != total_len {
            return Err(malformed("bytes after the last chunk"));
        }
        Ok(Self { kind, schema_version, entries, name, table_end: table_end as u64, total_len })
    }

    /// The name of the container (the hash of its header and table).
    pub fn name(&self) -> ContentHash {
        self.name
    }

    /// The kind.
    pub fn kind(&self) -> &str {
        &self.kind
    }

    /// The schema version of the kind.
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// The table entries, in chunk id order.
    pub fn entries(&self) -> &[ChunkEntry] {
        &self.entries
    }

    /// The table entry of a chunk.
    pub fn entry(&self, id: u32) -> Option<&ChunkEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// The length of the header and table.
    pub fn table_end(&self) -> u64 {
        self.table_end
    }

    /// The length of the whole container.
    pub fn total_len(&self) -> u64 {
        self.total_len
    }

    /// The entry of a chunk that a reader may read within `budget`: the stored bytes, the
    /// unpacked bytes and the filter's buffer that a read of it holds at once
    /// ([`Codec::read_bytes`]).
    pub fn entry_within(&self, id: u32, budget: &ReadBudget) -> Result<&ChunkEntry, ReadError> {
        let e = self.entry(id).ok_or(ReadError::NoChunk(id))?;
        let needed = e.read_bytes();
        if needed > budget.bytes {
            return Err(ReadError::OverBudget { needed, budget: budget.bytes });
        }
        Ok(e)
    }

    fn checked_entry(&self, id: u32, stored: &[u8]) -> Result<&ChunkEntry, ReadError> {
        let e = self.entry(id).ok_or(ReadError::NoChunk(id))?;
        if stored.len() as u64 != e.stored_len
            // The same BLAKE3 hash, a large chunk's on the threads.
            || crate::plain_hash(stored) != e.hash
        {
            return Err(ReadError::ChunkDamaged(id));
        }
        Ok(e)
    }

    /// Checks the stored bytes of a chunk, read from its range, against its entry, and gives
    /// its unpacked bytes (the stored bytes themselves when the chunk is not coded).
    pub fn check_chunk<'b>(&self, id: u32, stored: &'b [u8]) -> Result<Cow<'b, [u8]>, ReadError> {
        let e = self.checked_entry(id, stored)?;
        codec::decode(e.codec, Cow::Borrowed(stored), e.unpacked_len)
            .map_err(|x| ReadError::Malformed(format!("chunk {id}: {}", x.0)))
    }

    /// [`Head::check_chunk`] of stored bytes the caller owns: the same buffer back when the chunk
    /// is not coded, else let go before the filter's buffer is made.
    pub fn take_chunk(&self, id: u32, stored: Vec<u8>) -> Result<Vec<u8>, ReadError> {
        let e = self.checked_entry(id, &stored)?;
        codec::decode(e.codec, Cow::Owned(stored), e.unpacked_len)
            .map(Cow::into_owned)
            .map_err(|x| ReadError::Malformed(format!("chunk {id}: {}", x.0)))
    }

    /// The chunk as it is stored, from the bytes read from its range, checked against its entry
    /// and never decoded: what a writer puts in another container as it is.
    pub fn stored_chunk(&self, id: u32, stored: Vec<u8>) -> Result<StoredChunk, ReadError> {
        let e = self.checked_entry(id, &stored)?;
        Ok(StoredChunk {
            id,
            elements: e.element_count,
            unpacked: e.unpacked_len,
            codec: e.codec,
            bytes: stored,
            hash: e.hash,
        })
    }
}

impl ChunkEntry {
    /// The bytes a read of this chunk holds at once (stored, unpacked, the filter's buffer).
    pub fn read_bytes(&self) -> u64 {
        self.codec.read_bytes(self.stored_len, self.unpacked_len)
    }
}

impl<'a> Container<'a> {
    /// Parses and checks the header, the table, and the zero padding of a whole container in
    /// memory (see [`Head::parse`]).
    pub fn parse(
        bytes: &'a [u8],
        expected: Option<&ContentHash>,
        budget: &ReadBudget,
    ) -> Result<Self, ReadError> {
        let head = Head::parse(bytes, bytes.len() as u64, expected, budget)?;
        let mut previous_end = head.table_end;
        for e in &head.entries {
            let pad = bytes
                .get(
                    usize::try_from(previous_end).unwrap_or(usize::MAX)
                        ..usize::try_from(e.offset).unwrap_or(0),
                )
                .ok_or_else(|| ReadError::Malformed("padding".into()))?;
            if pad.iter().any(|b| *b != 0) {
                return Err(ReadError::Malformed("padding bytes are not zero".into()));
            }
            previous_end = e.offset + e.stored_len;
        }
        Ok(Self { bytes, head })
    }

    /// The checked header and table.
    pub fn head(&self) -> &Head {
        &self.head
    }

    /// The name of the container (the hash of its header and table).
    pub fn name(&self) -> ContentHash {
        self.head.name
    }

    /// The kind.
    pub fn kind(&self) -> &str {
        &self.head.kind
    }

    /// The schema version of the kind.
    pub fn schema_version(&self) -> u32 {
        self.head.schema_version
    }

    /// The table entries, in chunk id order.
    pub fn entries(&self) -> &[ChunkEntry] {
        &self.head.entries
    }

    /// The table entry of a chunk.
    pub fn entry(&self, id: u32) -> Option<&ChunkEntry> {
        self.head.entry(id)
    }

    /// The checked unpacked bytes of a chunk, within `budget`: borrowed from the container when
    /// the chunk is not coded, else decoded.
    pub fn chunk(&self, id: u32, budget: &ReadBudget) -> Result<Cow<'a, [u8]>, ReadError> {
        let e = self.head.entry_within(id, budget)?;
        let start = usize::try_from(e.offset).map_err(|_| ReadError::Malformed("offset".into()))?;
        let len = usize::try_from(e.stored_len).map_err(|_| ReadError::Malformed("length".into()))?;
        let stored = self.bytes.get(start..start + len).ok_or(ReadError::Malformed("chunk range".into()))?;
        self.head.check_chunk(id, stored)
    }

    /// Checks every chunk against its table entry: its stored bytes hash to the entry, and they
    /// decode to its unpacked length ([`codec::check`], which holds no unpacked bytes). The chunks
    /// are checked side by side on the caller's pool when they hold at least [`PARALLEL_CHECK`]
    /// bytes together; the error is the one of the first damaged chunk in table order (pxc-aroh).
    pub fn check_all_chunks(&self) -> Result<(), ReadError> {
        let check = |e: &ChunkEntry| -> Result<(), ReadError> {
            let start = usize::try_from(e.offset).map_err(|_| ReadError::Malformed("offset".into()))?;
            let len = usize::try_from(e.stored_len).map_err(|_| ReadError::Malformed("length".into()))?;
            let stored =
                self.bytes.get(start..start + len).ok_or(ReadError::Malformed("chunk range".into()))?;
            self.head.checked_entry(e.id, stored)?;
            codec::check(e.codec, stored, e.unpacked_len)
                .map_err(|x| ReadError::Malformed(format!("chunk {}: {}", e.id, x.0)))
        };
        let entries = &self.head.entries;
        let stored: u64 = entries.iter().map(|e| e.stored_len).sum();
        if entries.len() > 1 && stored >= PARALLEL_CHECK {
            entries.par_iter().map(check).collect::<Vec<_>>().into_iter().collect()
        } else {
            entries.iter().try_for_each(check)
        }
    }

    /// The outgoing references of the container (chunk 0).
    pub fn references(&self, budget: &ReadBudget) -> Result<Vec<Reference>, ReadError> {
        let bytes = self.chunk(REFERENCES_CHUNK, budget)?;
        let count = self.entry(REFERENCES_CHUNK).map(|e| e.element_count).unwrap_or(0);
        decode_references(&bytes, count)
    }
}

/// What a reference needs from its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReferenceKind {
    /// The bytes of the target are needed: clean-up keeps the target.
    NeedsBytes,
    /// The hash only records provenance: clean-up does not keep the target.
    Provenance,
}

/// One outgoing reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Reference {
    pub target: ContentHash,
    pub kind: ReferenceKind,
}

/// Length of one encoded reference: kind (u8), 7 zero bytes, hash (32).
const REFERENCE_LEN: usize = 40;

fn encode_references(refs: &[Reference]) -> Vec<u8> {
    let mut sorted = refs.to_vec();
    sorted.sort();
    sorted.dedup();
    let mut out = Vec::with_capacity(sorted.len() * REFERENCE_LEN);
    for r in &sorted {
        out.push(match r.kind {
            ReferenceKind::NeedsBytes => 1,
            ReferenceKind::Provenance => 2,
        });
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(r.target.as_bytes());
    }
    out
}

/// Decodes the checked bytes of a reference list chunk with its element count.
pub fn decode_references(bytes: &[u8], count: u64) -> Result<Vec<Reference>, ReadError> {
    let malformed = |m: &str| ReadError::Malformed(m.to_string());
    if (bytes.len() as u64) != count.checked_mul(REFERENCE_LEN as u64).ok_or_else(|| malformed("count"))? {
        return Err(malformed("the reference list length does not agree with its count"));
    }
    let mut out = Vec::with_capacity(bytes.len() / REFERENCE_LEN);
    for r in bytes.as_chunks::<REFERENCE_LEN>().0 {
        let kind = match r.first() {
            Some(1) => ReferenceKind::NeedsBytes,
            Some(2) => ReferenceKind::Provenance,
            _ => return Err(malformed("unknown reference kind")),
        };
        if r.get(1..8).is_none_or(|z| z.iter().any(|b| *b != 0)) {
            return Err(malformed("reference padding is not zero"));
        }
        let hash: [u8; 32] =
            r.get(8..40).and_then(|h| h.try_into().ok()).ok_or_else(|| malformed("reference"))?;
        let reference = Reference { target: ContentHash::from_bytes(hash), kind };
        if out.last().is_some_and(|p: &Reference| *p >= reference) {
            return Err(malformed("references are not unique and sorted"));
        }
        out.push(reference);
    }
    Ok(out)
}

/// A container that cannot be written.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WriteError {
    #[error("not a valid kind name: {0:?}")]
    BadKind(String),
    #[error("chunk id {0} is used twice or is the reserved reference chunk")]
    BadChunkId(u32),
    #[error("too many chunks")]
    TooManyChunks,
    #[error("the container has {written} of its {stated} chunks")]
    ChunksMissing { stated: u32, written: u32 },
}

/// One chunk given to a writer: its id, element count, bytes, and the layout of its bytes for
/// the record filter (empty: bytes with no structure).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    id: u32,
    elements: u64,
    bytes: Vec<u8>,
    layout: Vec<Segment>,
    /// Stored as it is, whatever the coder of the kind: a byte range of the container is these
    /// bytes (the items of a pack, [`crate::pack`]).
    raw: bool,
}

impl Chunk {
    /// Bytes with no structure for the record filter.
    pub fn bytes(id: u32, element_count: u64, bytes: Vec<u8>) -> Self {
        Self { id, elements: element_count, bytes, layout: Vec::new(), raw: false }
    }

    /// One column of records of `lanes` numbers of `lane` bytes each ([`Segment::numbers`]).
    pub fn records(id: u32, element_count: u64, bytes: Vec<u8>, lane: u8, lanes: u8) -> Self {
        let layout = vec![Segment::numbers(bytes.len(), lane, lanes)];
        Self { id, elements: element_count, bytes, layout, raw: false }
    }

    /// The reference list ([`REFERENCES_CHUNK`]). It is never coded: it is read with no knowledge
    /// of the kind.
    fn references(references: &[Reference]) -> Self {
        let bytes = encode_references(references);
        let count = (bytes.len() / REFERENCE_LEN) as u64;
        Self { id: REFERENCES_CHUNK, elements: count, bytes, layout: Vec::new(), raw: true }
    }

    /// The chunk as `coder` stores it; its unpacked bytes are let go.
    fn stored(self, coder: codec::Coder) -> StoredChunk {
        let unpacked = self.bytes.len() as u64;
        let coded = if self.raw { None } else { codec::encode(coder, &self.layout, &self.bytes) };
        let (codec, bytes) = coded.unwrap_or((Codec::None, self.bytes));
        let hash = ContentHash::from_bytes(*blake3::hash(&bytes).as_bytes());
        StoredChunk { id: self.id, elements: self.elements, unpacked, codec, bytes, hash }
    }
}

/// One chunk as it is stored, with its table values: coded by a [`ChunkCoder`], or taken as it is
/// from another container ([`Head::stored_chunk`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredChunk {
    id: u32,
    elements: u64,
    unpacked: u64,
    codec: Codec,
    bytes: Vec<u8>,
    hash: ContentHash,
}

impl StoredChunk {
    /// The chunk id.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// The stored bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Checks that the stored bytes decode to the unpacked length ([`codec::check`], which holds
    /// no unpacked bytes).
    pub fn check(&self) -> Result<(), ReadError> {
        codec::check(self.codec, &self.bytes, self.unpacked)
            .map_err(|x| ReadError::Malformed(format!("chunk {}: {}", self.id, x.0)))
    }
}

/// The start of a container whose chunks are written one at a time, in ascending id order
/// (pxc-29kb): what a [`ContainerWriter`] knows before the first of them. The bytes are those of
/// a [`ContainerWriter`] with the same content.
#[derive(Clone, Debug)]
pub struct Outline {
    kind: String,
    schema_version: u32,
    references: Vec<Reference>,
    /// The chunks to come, without the reference list.
    chunks: u32,
}

impl Outline {
    /// A container of `kind` with schema version `schema_version`, these outgoing references and
    /// `chunks` chunks beside their list.
    pub fn new(
        kind: &str,
        schema_version: u32,
        references: Vec<Reference>,
        chunks: u32,
    ) -> Result<Self, WriteError> {
        if !valid_kind(kind) {
            return Err(WriteError::BadKind(kind.to_string()));
        }
        Ok(Self { kind: kind.to_string(), schema_version, references, chunks })
    }

    /// The parts of its writer: the chunk of the references, which comes first, the coder of the
    /// chunks after it, and the maker of the header and table.
    pub fn start(self) -> Result<(StoredChunk, ChunkCoder, HeadWriter), WriteError> {
        let count = self.chunks.checked_add(1).ok_or(WriteError::TooManyChunks)?;
        let coder = ChunkCoder(codec::coder_of(&self.kind));
        let head = HeadWriter::new(self.kind, self.schema_version, count)?;
        Ok((Chunk::references(&self.references).stored(coder.0), coder, head))
    }
}

/// Codes the chunks of a kind, each alone ([`codec::coder_of`]).
#[derive(Clone, Copy, Debug)]
pub struct ChunkCoder(codec::Coder);

impl ChunkCoder {
    /// The chunk as it is stored; its unpacked bytes are let go.
    pub fn code(self, chunk: Chunk) -> StoredChunk {
        chunk.stored(self.0)
    }
}

/// Makes the header and table of a container from its chunks in the order of the file: the place
/// of each ([`HeadWriter::place`]), then the bytes before them all ([`HeadWriter::finish`]).
#[derive(Debug)]
pub struct HeadWriter {
    kind: String,
    schema_version: u32,
    count: u32,
    table: Vec<u8>,
    /// The end of the last chunk placed (the table's when there is none).
    end: u64,
    last: Option<u32>,
}

impl HeadWriter {
    /// The header and table of `count` chunks, the reference list with them.
    fn new(kind: String, schema_version: u32, count: u32) -> Result<Self, WriteError> {
        if count > MAX_CHUNKS {
            return Err(WriteError::TooManyChunks);
        }
        let table_len = count as usize * ENTRY_LEN;
        let end = (HEADER_LEN + table_len) as u64;
        Ok(Self { kind, schema_version, count, table: Vec::with_capacity(table_len), end, last: None })
    }

    /// The offset of the next chunk from the start of the container (zero bytes fill the gap before
    /// it). Chunks come in ascending id order.
    pub fn place(&mut self, c: &StoredChunk) -> Result<u64, WriteError> {
        if self.last.is_some_and(|last| c.id <= last) {
            return Err(WriteError::BadChunkId(c.id));
        }
        if self.table.len() / ENTRY_LEN >= self.count as usize {
            return Err(WriteError::TooManyChunks);
        }
        let len = c.bytes.len() as u64;
        let offset = align_up(self.end).unwrap_or(u64::MAX);
        let table = &mut self.table;
        table.extend_from_slice(&c.id.to_le_bytes());
        table.extend_from_slice(&c.codec.code().to_le_bytes());
        table.extend_from_slice(&0u16.to_le_bytes());
        table.extend_from_slice(&c.elements.to_le_bytes());
        table.extend_from_slice(&offset.to_le_bytes());
        table.extend_from_slice(&len.to_le_bytes());
        table.extend_from_slice(&c.unpacked.to_le_bytes());
        table.extend_from_slice(c.hash.as_bytes());
        table.extend_from_slice(&0u64.to_le_bytes());
        self.last = Some(c.id);
        self.end = offset.saturating_add(len);
        Ok(offset)
    }

    /// The name of the container, its header and table, and its length.
    pub fn finish(self) -> Result<(ContentHash, Vec<u8>, u64), WriteError> {
        let written = (self.table.len() / ENTRY_LEN) as u32;
        if written != self.count {
            return Err(WriteError::ChunksMissing { stated: self.count, written });
        }
        let mut out = Vec::with_capacity(HEADER_LEN + self.table.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&(HEADER_LEN as u32).to_le_bytes());
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&(self.table.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.end.to_le_bytes());
        let mut kind = [0u8; MAX_KIND_LEN];
        for (slot, b) in kind.iter_mut().zip(self.kind.bytes()) {
            *slot = b;
        }
        out.extend_from_slice(&kind);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 20]);
        out.extend_from_slice(&self.table);
        Ok((container_name(&out), out, self.end))
    }
}

/// Builds a container. Chunks are written in ascending id order, whatever the order of
/// [`ContainerWriter::chunk`] calls; the bytes depend only on the content (D24). Each chunk is
/// coded alone with the coder of the kind ([`codec::coder_of`]): the same chunk gives the same
/// stored bytes at any thread count. It holds every chunk, and the container at the end; a large
/// container whose chunks can come one at a time is written from an [`Outline`] instead.
#[derive(Debug)]
pub struct ContainerWriter {
    kind: String,
    schema_version: u32,
    references: Vec<Reference>,
    chunks: Vec<Chunk>,
    coder: codec::Coder,
}

/// Chunks of a container are coded on the threads of the caller's pool when they hold at least
/// this many bytes together.
const PARALLEL_CODE: usize = 1 << 20;

impl ContainerWriter {
    /// A container of `kind` with schema version `schema_version`.
    pub fn new(kind: &str, schema_version: u32) -> Result<Self, WriteError> {
        if !valid_kind(kind) {
            return Err(WriteError::BadKind(kind.to_string()));
        }
        Ok(Self {
            kind: kind.to_string(),
            schema_version,
            references: Vec::new(),
            chunks: Vec::new(),
            coder: codec::coder_of(kind),
        })
    }

    /// Codes the chunks with `coder` instead of the coder of the kind (tests, and tools that
    /// compare coders on the same chunks).
    pub fn with_coder(mut self, coder: codec::Coder) -> Self {
        self.coder = coder;
        self
    }

    /// Adds an outgoing reference.
    pub fn reference(&mut self, target: ContentHash, kind: ReferenceKind) -> &mut Self {
        self.references.push(Reference { target, kind });
        self
    }

    /// Adds a chunk with its element count: bytes with no structure for the record filter.
    pub fn chunk(&mut self, id: u32, element_count: u64, bytes: Vec<u8>) -> Result<&mut Self, WriteError> {
        self.add(Chunk::bytes(id, element_count, bytes))
    }

    /// Adds a chunk of one column of records of `lanes` numbers of `lane` bytes each
    /// ([`Segment::numbers`]).
    pub fn records(
        &mut self,
        id: u32,
        element_count: u64,
        bytes: Vec<u8>,
        lane: u8,
        lanes: u8,
    ) -> Result<&mut Self, WriteError> {
        self.add(Chunk::records(id, element_count, bytes, lane, lanes))
    }

    /// Adds a chunk with the layout of its bytes for the record filter. A layout that does not
    /// describe the bytes stores the chunk with no filter.
    pub fn chunk_with(
        &mut self,
        id: u32,
        element_count: u64,
        bytes: Vec<u8>,
        layout: Vec<Segment>,
    ) -> Result<&mut Self, WriteError> {
        self.add(Chunk { id, elements: element_count, bytes, layout, raw: false })
    }

    /// Adds a chunk that is stored as it is, never coded: its stored bytes are `bytes`, at one
    /// range of the container.
    pub fn raw_chunk(
        &mut self,
        id: u32,
        element_count: u64,
        bytes: Vec<u8>,
    ) -> Result<&mut Self, WriteError> {
        self.add(Chunk { id, elements: element_count, bytes, layout: Vec::new(), raw: true })
    }

    /// Adds a chunk.
    pub fn add(&mut self, chunk: Chunk) -> Result<&mut Self, WriteError> {
        if chunk.id == REFERENCES_CHUNK || self.chunks.iter().any(|c| c.id == chunk.id) {
            return Err(WriteError::BadChunkId(chunk.id));
        }
        self.chunks.push(chunk);
        Ok(self)
    }

    /// The name and the bytes of the container.
    pub fn finish(mut self) -> Result<(ContentHash, Vec<u8>), WriteError> {
        self.chunks.push(Chunk::references(&self.references));
        self.chunks.sort_by_key(|c| c.id);
        let count = u32::try_from(self.chunks.len()).map_err(|_| WriteError::TooManyChunks)?;
        let mut head = HeadWriter::new(self.kind, self.schema_version, count)?;
        // Each chunk is coded and hashed alone; its unpacked bytes are dropped once it is coded,
        // so the writer holds at most the unpacked chunks not yet coded, the stored ones and the
        // file.
        let coder = self.coder;
        let total: usize = self.chunks.iter().map(|c| c.bytes.len()).sum();
        let stored: Vec<StoredChunk> = if coder != codec::Coder::None && total >= PARALLEL_CODE {
            self.chunks.into_par_iter().map(|c| c.stored(coder)).collect()
        } else {
            self.chunks.into_iter().map(|c| c.stored(coder)).collect()
        };
        for c in &stored {
            head.place(c)?;
        }
        let (name, start, total_len) = head.finish()?;
        let mut out = Vec::with_capacity(total_len as usize);
        out.extend_from_slice(&start);
        for c in stored {
            out.resize(align_up(out.len() as u64).unwrap_or(u64::MAX) as usize, 0);
            out.extend_from_slice(&c.bytes);
        }
        Ok((name, out))
    }
}
