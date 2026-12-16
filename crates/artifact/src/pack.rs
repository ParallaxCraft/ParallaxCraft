//! Packed items (plans/fv/platform.md §3.4 "Pack files"): small artifacts carried inside one
//! container, so that many of them cost one publication. Any container can carry them: each
//! item is stored as it is (never coded) in a chunk of its own from [`FIRST_ITEM_CHUNK`] on,
//! and the index chunk [`INDEX_CHUNK`] maps each item name to its chunk and its kind. An item
//! keeps its own name: alone or in any pack, it is the same artifact, and a pack name is a
//! storage location, never a computation input.
//!
//! The index has one entry of [`ENTRY_LEN`] bytes per item, in ascending item name, with no name
//! twice:
//!
//! ```text
//! offset  size  field
//!  0      32    the item name
//! 32      32    the item's container kind, zero padded; all zero: a plain byte stream
//! 64       4    the chunk id of the item (u32)
//! 68       4    reserved, zero
//! ```
//!
//! A reader checks the pack's head against the pack name and the index chunk against its table
//! entry, then the index structure ([`index`]); then the item against its own name before it
//! uses a byte ([`check_item`], or the ranged checks of the item's own head).

use parallaxcraft_types::ContentHash;

use crate::container::{Codec, ContainerWriter, Head, MAX_CHUNKS, MAX_KIND_LEN, ReadError, WriteError};
use crate::{Integrity, NameRule, check_whole};

/// The chunk id of the pack index.
pub const INDEX_CHUNK: u32 = 0x4000_0000;
/// The chunk id of the first item; the items follow in the order of the index.
pub const FIRST_ITEM_CHUNK: u32 = INDEX_CHUNK + 1;
/// The length of one index entry.
pub const ENTRY_LEN: usize = 72;

/// One item of a pack: its name, its kind (`None`: a plain byte stream), and its chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackEntry {
    pub name: ContentHash,
    pub kind: Option<String>,
    pub chunk: u32,
}

/// An item that cannot be packed.
#[derive(Debug, thiserror::Error)]
pub enum PackError {
    /// The bytes are not the artifact of the name.
    #[error("item {name}: {detail}")]
    NotTheItem { name: ContentHash, detail: String },
    #[error(transparent)]
    Write(#[from] WriteError),
}

/// Whether a container carries packed items.
pub fn has_items(head: &Head) -> bool {
    head.entry(INDEX_CHUNK).is_some()
}

/// Adds `items` (each the whole bytes of an artifact under its name) to a container that is
/// being written: each item is checked against its name first. The same name twice is one item.
pub fn add_items(
    writer: &mut ContainerWriter,
    mut items: Vec<(ContentHash, Vec<u8>)>,
) -> Result<(), PackError> {
    items.sort_unstable_by_key(|(name, _)| *name);
    items.dedup_by_key(|(name, _)| *name);
    if items.len() >= MAX_CHUNKS as usize {
        return Err(WriteError::TooManyChunks.into());
    }
    let mut index = Vec::with_capacity(items.len() * ENTRY_LEN);
    let count = items.len() as u64;
    for (at, (name, bytes)) in items.into_iter().enumerate() {
        let kind = match check_whole(&name, &bytes) {
            Integrity::Valid(NameRule::Container) => {
                let prefix = bytes.get(..crate::container::HEADER_LEN).unwrap_or_default();
                Some(kind_field(prefix))
            }
            Integrity::Valid(NameRule::Plain) => None,
            Integrity::Damaged(detail) | Integrity::UnsupportedVersion(detail) => {
                return Err(PackError::NotTheItem { name, detail });
            }
        };
        let chunk = FIRST_ITEM_CHUNK + at as u32;
        index.extend_from_slice(name.as_bytes());
        index.extend_from_slice(&kind.unwrap_or([0; MAX_KIND_LEN]));
        index.extend_from_slice(&chunk.to_le_bytes());
        index.extend_from_slice(&0u32.to_le_bytes());
        writer.raw_chunk(chunk, 1, bytes)?;
    }
    writer.raw_chunk(INDEX_CHUNK, count, index)?;
    Ok(())
}

/// The kind field of a container header (bytes 40 to 72).
fn kind_field(header: &[u8]) -> [u8; MAX_KIND_LEN] {
    let mut kind = [0u8; MAX_KIND_LEN];
    if let Some(field) = header.get(40..40 + MAX_KIND_LEN) {
        kind.copy_from_slice(field);
    }
    kind
}

/// The entries of the index of a pack whose head is checked, from the index chunk's checked
/// bytes: entries in ascending name, no name twice, each chunk in the table and stored as it
/// is, each kind a valid kind name or all zero. Any break is damage of the pack.
pub fn index(head: &Head, bytes: &[u8]) -> Result<Vec<PackEntry>, ReadError> {
    let malformed = |m: &str| ReadError::Malformed(format!("pack index: {m}"));
    let entry = head.entry(INDEX_CHUNK).ok_or(ReadError::NoChunk(INDEX_CHUNK))?;
    if entry.codec != Codec::None {
        return Err(malformed("the index is coded"));
    }
    let count = usize::try_from(entry.element_count).map_err(|_| malformed("count"))?;
    if count.checked_mul(ENTRY_LEN) != Some(bytes.len()) || count >= MAX_CHUNKS as usize {
        return Err(malformed("the length does not agree with the count"));
    }
    let mut out: Vec<PackEntry> = Vec::with_capacity(count);
    for e in bytes.as_chunks::<ENTRY_LEN>().0 {
        let name: [u8; 32] = e.get(..32).and_then(|h| h.try_into().ok()).ok_or_else(|| malformed("entry"))?;
        let name = ContentHash::from_bytes(name);
        if out.last().is_some_and(|p| p.name >= name) {
            return Err(malformed("names are not unique and ascending"));
        }
        let field = e.get(32..64).ok_or_else(|| malformed("entry"))?;
        let len = field.iter().position(|b| *b == 0).unwrap_or(MAX_KIND_LEN);
        if field.get(len..).is_some_and(|rest| rest.iter().any(|b| *b != 0)) {
            return Err(malformed("a kind has bytes after its zero padding"));
        }
        let kind = match len {
            0 => None,
            _ => Some(
                std::str::from_utf8(field.get(..len).unwrap_or_default())
                    .ok()
                    .filter(|k| crate::container::valid_kind(k))
                    .ok_or_else(|| malformed("a kind is not a valid kind name"))?
                    .to_string(),
            ),
        };
        let chunk = e.get(64..68).and_then(|c| c.try_into().ok()).map(u32::from_le_bytes);
        let chunk = chunk.ok_or_else(|| malformed("entry"))?;
        if e.get(68..72) != Some(&[0u8; 4][..]) {
            return Err(malformed("reserved bytes are not zero"));
        }
        let item = head.entry(chunk).ok_or_else(|| malformed("an item names a chunk that is not there"))?;
        if chunk < FIRST_ITEM_CHUNK || item.codec != Codec::None {
            return Err(malformed("an item chunk is not a stored item"));
        }
        if out.iter().any(|p| p.chunk == chunk) {
            return Err(malformed("two items name one chunk"));
        }
        out.push(PackEntry { name, kind, chunk });
    }
    Ok(out)
}

/// The entry of `name` in an index ([`index`] keeps them in ascending name).
pub fn find<'a>(entries: &'a [PackEntry], name: &ContentHash) -> Option<&'a PackEntry> {
    entries.binary_search_by(|e| e.name.cmp(name)).ok().and_then(|at| entries.get(at))
}

/// Checks the whole bytes of a packed item, read from its range, against its name and its
/// indexed kind.
pub fn check_item(entry: &PackEntry, bytes: &[u8]) -> Integrity {
    let outcome = check_whole(&entry.name, bytes);
    match (&outcome, &entry.kind) {
        (Integrity::Valid(NameRule::Container), Some(kind)) => {
            let prefix = bytes.get(..crate::container::HEADER_LEN).unwrap_or_default();
            let mut indexed = [0u8; MAX_KIND_LEN];
            for (slot, b) in indexed.iter_mut().zip(kind.bytes()) {
                *slot = b;
            }
            if kind_field(prefix) == indexed {
                outcome
            } else {
                Integrity::Damaged("the item's kind is not its indexed kind".into())
            }
        }
        (Integrity::Valid(NameRule::Plain), None) => outcome,
        (Integrity::Valid(_), _) => Integrity::Damaged("the item is not of its indexed form".into()),
        _ => outcome,
    }
}

/// Checks the head of a packed container item, read from its range of `len` bytes, against its
/// indexed kind (the head itself is checked against the item name by [`Head::parse`]).
pub fn check_item_head(entry: &PackEntry, head: &Head) -> Result<(), ReadError> {
    match &entry.kind {
        Some(kind) if kind == head.kind() => Ok(()),
        _ => Err(ReadError::Malformed("the item's kind is not its indexed kind".into())),
    }
}
