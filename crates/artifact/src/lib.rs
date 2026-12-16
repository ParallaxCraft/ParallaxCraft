#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The artifact container of ParallaxCraft and the layer 1 schemas that the stages share
//! (plans/fv/platform.md §3.4, "One container format" to "Product header parts").
//!
//! - [`codec`]: the codecs of stored chunks (LZ4 and the record filter) and the coder of each
//!   container kind.
//! - [`container`]: one binary container for all typed data, its exact byte layout, its name
//!   (the keyed BLAKE3 hash of its header and chunk table), and the bounded, checking reader.
//!   The byte layout is fixed in `docs/artifact-format.md`.
//! - [`plain_hash`]: the name of a file that is not a container (a plain BLAKE3 hash). The two
//!   hash modes keep the two kinds of names apart.
//! - [`schema`]: a container kind's schema: chunk ids, limits, record order, and the
//!   reference list rule. A stage adds a schema for each artifact kind it writes.
//! - [`matches`]: the layer 1 schemas of the product `matches` of the match stage (C2):
//!   features, pairs, candidate and verified matches, tracks with the view graph, selection.
//! - [`product`]: the product header in its two parts, the canonical content and the
//!   publication record (plans/plan.md §4.3, "Artifacts carry no job identity").
//! - [`depth`]: the depth map schemas of C5, the published interface of the depth stage.
//! - [`orientation`]: the oriented block, the product of C3 (plans/fv/sparse.md §5).
//! - [`dense_cloud`]: the cloud header of C6 (the blocks and the histogram are in
//!   `parallaxcraft-pointcloud`).
//! - [`surface`]: the surface of C8, its candidate patches, and its voxel tiles.
//! - [`pack`]: small artifacts carried in one container under their own names (pack files).

pub mod codec;
pub mod container;
pub mod dense_cloud;
pub mod depth;
pub mod matches;
pub mod orientation;
pub mod pack;
pub mod product;
pub mod schema;
pub mod surface;

use parallaxcraft_types::ContentHash;

/// Byte runs of at least this length are hashed on the threads of the caller's rayon pool (in a
/// task its own pool, so never more threads than its CPU slots). The hash is the same.
const PARALLEL_HASH: usize = 1 << 20;

/// The name of a plain byte stream: its BLAKE3 hash.
pub fn plain_hash(bytes: &[u8]) -> ContentHash {
    let mut hasher = PlainHasher::new();
    hasher.update(bytes);
    hasher.finish()
}

/// An incremental plain hash, for streamed reads of source files.
#[derive(Debug, Default, Clone)]
pub struct PlainHasher(blake3::Hasher);

impl PlainHasher {
    /// A new hasher.
    pub fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    /// Adds bytes.
    pub fn update(&mut self, bytes: &[u8]) {
        if bytes.len() >= PARALLEL_HASH {
            self.0.update_rayon(bytes);
        } else {
            self.0.update(bytes);
        }
    }

    /// The hash of all bytes added.
    pub fn finish(&self) -> ContentHash {
        ContentHash::from_bytes(*self.0.finalize().as_bytes())
    }
}

/// A hash for keys and seeds: BLAKE3 in key-derivation mode with a context string, so a key of
/// one kind never equals a content name or a key of another kind.
pub fn derive_hash(context: &str, parts: &[&[u8]]) -> ContentHash {
    let mut h = blake3::Hasher::new_derive_key(context);
    for p in parts {
        // Length prefix, so that the parts cannot shift into each other.
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    ContentHash::from_bytes(*h.finalize().as_bytes())
}

/// How bytes that claim a name passed their check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameRule {
    /// A container: its header and table hash to the name, and every chunk to its table entry.
    Container,
    /// A plain byte stream: the whole bytes hash to the name.
    Plain,
}

/// The integrity outcome of a whole read of bytes that claim a name
/// (plans/fv/platform.md §3.4 "Integrity outcomes").
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Integrity {
    /// The bytes are the artifact of the name, checked by this rule.
    Valid(NameRule),
    /// A container whose name matches but whose required version this build does not know:
    /// not damage and not absence.
    UnsupportedVersion(String),
    /// The bytes were read completely and do not agree with the name.
    Damaged(String),
}

/// Checks bytes that were read completely against the name they were stored under. A
/// container is checked whole (header, table, every chunk, padding); else the plain hash.
pub fn check_whole(name: &ContentHash, bytes: &[u8]) -> Integrity {
    if bytes.starts_with(&container::MAGIC) {
        match container::Container::parse(bytes, Some(name), &container::ReadBudget::unlimited()) {
            Ok(c) => match c.check_all_chunks() {
                Ok(()) => return Integrity::Valid(NameRule::Container),
                Err(e) => return Integrity::Damaged(e.to_string()),
            },
            Err(container::ReadError::UnsupportedVersion(v)) => return Integrity::UnsupportedVersion(v),
            // Not a container of this name: it can still be a plain file that starts with the
            // magic bytes.
            Err(_) => {}
        }
    }
    if plain_hash(bytes) == *name {
        Integrity::Valid(NameRule::Plain)
    } else {
        Integrity::Damaged("the bytes do not hash to their name".into())
    }
}
