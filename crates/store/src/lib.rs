#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The artifact store (plans/fv/platform.md §3.3 row `parallaxcraft-store`, §3.4; the rules of
//! plans/fv/jobs.md §4.5).
//!
//! - [`ArtifactStore`]: the one Rust definition of the store. Writes give the content name;
//!   reads check what they read before any byte is used; the existence check is
//!   authoritative and has the integrity outcomes of plans/fv/platform.md §3.4.
//! - [`LocalFolder`]: the backend of one workstation (the store of a project, the scratch
//!   cache of a worker). Every access is confined to the opened folder (`cap-std`, rule 8).
//! - [`source`]: the bounded, confined reader of source files (ingest, relink, the image view).
//! - [`scratch`]: the scratch cache of a worker (decoded photos, views, the surface index).
//! - [`io_counts`]: what the file work of this process cost (a report of the run).
//!
//! Publication (rule 2): a write goes to `run/tmp/<node>/<attempt>-<unique>`, is checked,
//! flushed, published under `products/artifacts/ab/cd/<hash>` with no replacement, and the final folder is flushed,
//! with each parent up to a folder whose entry the handle knows durable, before the write is
//! confirmed (a new `ab/cd` chain: each new parent; a known folder: the final folder only). An existing final name is checked and flushed, never
//! replaced. The native operations are in `craft-atomic-publish`.
//!
//! Quarantine (rule 5) is a host-only maintenance operation of [`LocalFolder`], not part of the
//! trait: the host confirms the damage ([`LocalFolder::damage`]), makes its quarantine record
//! durable, and then moves the damaged bytes to `run/quarantine/` ([`LocalFolder::quarantine`]).
//!
//! The native backend and the source reader are the default feature `native`; without it the
//! crate is the trait and its types, which build for wasm32 (plans/fv/platform.md §3.3).
//!
//! Packed items (plans/fv/platform.md §3.4 "Pack files"): a container that carries items
//! ([`parallaxcraft_artifact::pack`]) is published once by rule 2, then named in [`PACKS`] (that
//! folder flushed) before it is confirmed; its items keep their own names and are read from their
//! range in it. A name with no file of its own is looked up in the local location index
//! ([`LOCATED`]), and on a miss in the packs of the registry (once per handle), which also mend
//! the index. A packed item needs its pack ([`LocalFolder::needs`]), so the mark of a clean-up
//! keeps a pack while one of its items is live; the pack goes as one file.
//!
//! Not yet here (later parts): the `SharedFolder` and `HostHttp` backends.

#[cfg(feature = "native")]
pub mod io_counts;
#[cfg(feature = "native")]
mod local;
#[cfg(feature = "native")]
pub mod memory;
#[cfg(feature = "native")]
pub mod relink;
#[cfg(feature = "native")]
pub mod scratch;
#[cfg(feature = "native")]
pub mod source;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::{Chunk, ChunkCoder, Head, Outline, ReadBudget, StoredChunk};
use parallaxcraft_types::ContentHash;

#[cfg(feature = "native")]
pub use local::LocalFolder;
#[cfg(feature = "native")]
pub use memory::READ_BUDGET;

/// The folder of published artifacts, relative to the store's root (the data folder of a
/// project, `docs/project-format.md`).
pub const ARTIFACTS: &str = "products/artifacts";
/// The folder of temporary files (the same file system as [`ARTIFACTS`]).
pub const TMP: &str = "run/tmp";
/// The folder of damaged files that the host moved out of [`ARTIFACTS`] (the same file system).
pub const QUARANTINE: &str = "run/quarantine";
/// The registry of packs (plans/fv/platform.md §3.4 "Pack files"): an empty file named by each
/// published container that carries packed items, durable before the container is confirmed.
/// It is the record through which the store finds every pack again.
pub const PACKS: &str = "products/packs";
/// The local location index of packed items: `ab/cd/<item>` holds the name of a pack that holds
/// the item. A help only, never flushed: a missing or wrong entry sends the lookup to the packs
/// of [`PACKS`], which make it again.
pub const LOCATED: &str = "run/located";

/// Confirmed damage at one location: bytes read completely that fail their check, named by
/// their plain hash and length, so a later move acts only on these bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Damage {
    /// What the check found.
    pub detail: String,
    /// The plain BLAKE3 of the damaged bytes.
    pub bytes: ContentHash,
    pub len: u64,
}

/// What a quarantine move found at the location of the artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quarantined {
    /// The damaged bytes moved to their quarantine name.
    Moved,
    /// They are already at their quarantine name (a move before a stop).
    AlreadyMoved,
    /// Nothing is at the location: nothing to move.
    Gone,
    /// The location holds valid bytes (a restoration): nothing was moved.
    Valid,
    /// The location holds other bytes than the damaged ones of the record: nothing was moved.
    Other,
}

/// A storage failure. Each kind says what the caller may do.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// A storage operation failed (also a failed flush): nothing is confirmed. Not proof of
    /// damage.
    #[error("storage error during {op}: {source}")]
    Storage {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
    /// The file system of the store cannot publish with no replacement.
    #[error("the file system cannot publish with no replacement")]
    Unsupported,
    /// The artifact is absent (confirmed by the backend).
    #[error("artifact {0} is absent")]
    Absent(ContentHash),
    /// The bytes under the name were read completely and are damaged at this location.
    #[error("artifact {name} is damaged: {detail}")]
    Damaged { name: ContentHash, detail: String },
    /// The final name exists but fails its check: it is never used and never replaced here.
    #[error("artifact {name} exists but is damaged: {detail}")]
    CorruptExisting { name: ContentHash, detail: String },
    /// A version that this build does not know: not damage and not absence.
    #[error("artifact {name}: unsupported version: {detail}")]
    UnsupportedVersion { name: ContentHash, detail: String },
    /// A valid size above the reader's memory budget (a resource error).
    #[error("the read needs {needed} bytes; the budget is {budget}")]
    OverBudget { needed: u64, budget: u64 },
    /// Bytes given as a container are not a valid container.
    #[error("the bytes are not a valid container: {0}")]
    NotAContainer(String),
    /// A name that cannot be a path component.
    #[error("not a valid name: {0}")]
    BadName(String),
}

#[cfg(feature = "native")]
impl StoreError {
    pub(crate) fn storage(op: &'static str) -> impl FnOnce(std::io::Error) -> StoreError {
        move |source| StoreError::Storage { op, source }
    }
}

/// The result of the authoritative existence check of a name at one location. An unsupported
/// version is none of these: it is [`StoreError::UnsupportedVersion`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Existence {
    /// Present, and its bytes passed the whole check.
    Present(NameRule),
    /// Absent, confirmed by the backend. Only this starts a repair.
    Absent,
    /// A read or access error, or a check that did not finish: proves nothing.
    NotKnown(String),
    /// Read completely and damaged at this location.
    Damaged(String),
}

/// The result of a publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Put {
    pub name: ContentHash,
    /// The name existed with valid bytes (another writer published the same content).
    pub existed: bool,
}

/// Who writes: the node and the attempt, for the temporary names of rule 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TempScope {
    node: String,
    attempt: String,
}

impl TempScope {
    /// A scope; both parts are short ASCII names (`[A-Za-z0-9._-]`, 1 to 64 bytes).
    pub fn new(node: &str, attempt: &str) -> Result<Self, StoreError> {
        let ok = |s: &str| {
            (1..=64).contains(&s.len())
                && s != "."
                && s != ".."
                && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        };
        if !ok(node) || !ok(attempt) {
            return Err(StoreError::BadName(format!("{node}/{attempt}")));
        }
        Ok(Self { node: node.to_string(), attempt: attempt.to_string() })
    }

    pub fn node(&self) -> &str {
        &self.node
    }

    pub fn attempt(&self) -> &str {
        &self.attempt
    }
}

/// A writer of one plain artifact ([`ArtifactStore::writer`]): the bytes go to a temporary file
/// and are hashed as they pass, so an artifact of any size is never held whole. `finish`
/// publishes them by rule 2 under their plain hash and gives the name when it is durable. A
/// writer dropped without `finish` removes its temporary file: nothing is published.
pub trait PlainWriter: std::io::Write + Send {
    /// The bytes written so far.
    fn written(&self) -> u64;

    /// Publishes the bytes written, as [`ArtifactStore::put`] with [`NameRule::Plain`] does.
    fn finish(self: Box<Self>) -> Result<Put, StoreError>;
}

/// A writer of one container whose chunks come one at a time, in ascending id order
/// ([`ArtifactStore::create_container`]): each is coded, checked and written to a temporary file
/// before the next is asked for, so a container is never held whole (pxc-29kb). `finish` publishes
/// it by rule 2 and gives the name when it is durable; the bytes and the name are those of
/// [`ArtifactStore::put`] of the same content. A writer dropped without `finish`, or one that
/// refused or failed to write a chunk, removes its temporary file: nothing is published.
pub trait ContainerWrite: Send {
    /// The coder of the container's kind.
    fn coder(&self) -> ChunkCoder;

    /// Writes the next chunk as it is stored already.
    fn stored(&mut self, chunk: StoredChunk) -> Result<(), StoreError>;

    /// Codes and writes the next chunk; its unpacked bytes are let go before the write.
    fn chunk(&mut self, chunk: Chunk) -> Result<(), StoreError> {
        self.stored(self.coder().code(chunk))
    }

    /// Publishes the container; every chunk that its outline states must be written.
    fn finish(self: Box<Self>) -> Result<Put, StoreError>;
}

/// A container open for ranged reads ([`ArtifactStore::open_container`]): its checked head and
/// its chunks, each read checked.
pub trait ContainerRead: Send {
    /// The checked head.
    fn head(&self) -> &Head;

    /// Reads the chunks `ids`, each checked, under one budget, in the order of `ids`.
    fn chunks(&mut self, ids: &[u32], budget: &ReadBudget) -> Result<Vec<Vec<u8>>, StoreError>;

    /// Reads one chunk, checked.
    fn chunk(&mut self, id: u32, budget: &ReadBudget) -> Result<Vec<u8>, StoreError> {
        self.chunks(&[id], budget)?.pop().ok_or_else(|| StoreError::Storage {
            op: "read a chunk",
            source: std::io::Error::other("the read gave no chunk"),
        })
    }

    /// Reads one chunk as it is stored, checked against its hash and not decoded: for a writer
    /// that puts it in another container as it is ([`ContainerWrite::stored`]).
    fn stored(&mut self, id: u32, budget: &ReadBudget) -> Result<StoredChunk, StoreError>;
}

/// The artifact store.
pub trait ArtifactStore: std::fmt::Debug + Send + Sync {
    /// Publishes `bytes` under their name by rule 2 and gives the name when it is durable. With
    /// [`NameRule::Container`] the bytes must be a valid container, named by its header and
    /// table; with [`NameRule::Plain`] the name is the plain hash.
    fn put(&self, scope: &TempScope, bytes: &[u8], rule: NameRule) -> Result<Put, StoreError>;

    /// A writer of a plain artifact whose bytes come in parts (the streaming put of an export
    /// file): the same publication as [`ArtifactStore::put`] with [`NameRule::Plain`], with the
    /// hash made while the bytes are written.
    fn writer<'a>(&'a self, scope: &TempScope) -> Result<Box<dyn PlainWriter + 'a>, StoreError>;

    /// A writer of a container whose chunks come one at a time: the same publication as
    /// [`ArtifactStore::put`] with [`NameRule::Container`]. A container that carries packed items
    /// is put whole.
    fn create_container<'a>(
        &'a self,
        scope: &TempScope,
        outline: Outline,
    ) -> Result<Box<dyn ContainerWrite + 'a>, StoreError>;

    /// Reads a whole artifact and checks it before it gives a byte.
    fn get(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Vec<u8>, StoreError>;

    /// Reads a plain artifact (named by its whole bytes) in order, in bounded parts, and gives its
    /// length. The check is complete only at the end: what `part` made of the bytes counts only
    /// when this gives `Ok`. An error of `part` ends the read.
    fn read_parts(
        &self,
        name: &ContentHash,
        part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<u64, StoreError>;

    /// Reads and checks the header and table of a container (a ranged read).
    fn head(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Head, StoreError>;

    /// Reads one chunk of a container by its checked head and checks the chunk. A range check
    /// never makes the whole artifact "checked".
    fn chunk(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
    ) -> Result<Vec<u8>, StoreError>;

    /// Reads the unpacked bytes of one chunk of a container in order, in bounded parts, and gives
    /// their length: a chunk that is not coded is never held whole. As with
    /// [`ArtifactStore::read_parts`] the check is complete only at the end: what `part` made of
    /// the bytes counts only when this gives `Ok`.
    fn chunk_parts(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
        part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<u64, StoreError>;

    /// Reads several chunks of a container by its checked head, each checked as by
    /// [`ArtifactStore::chunk`] and under the same budget, in the order of `ids`: a ranged read
    /// of many chunks (the tiles of a region of a depth map) in one pass where the store can.
    fn chunks(
        &self,
        name: &ContentHash,
        head: &Head,
        ids: &[u32],
        budget: &ReadBudget,
    ) -> Result<Vec<Vec<u8>>, StoreError> {
        ids.iter().map(|id| self.chunk(name, head, *id, budget)).collect()
    }

    /// Opens a container for ranged reads: its head read and checked as by
    /// [`ArtifactStore::head`], and a reader of its chunks, each checked as by
    /// [`ArtifactStore::chunk`]. A store that can holds its file open across the head and the
    /// chunk reads (one open for a reader that reads a head and then the chunks it names; an
    /// open costs 0.3-2.4 ms on NTFS, pxc-40ub). The reader holds no lock: drop it when the read
    /// is done, never keep it past a task (an open file delays the removal of its name).
    fn open_container<'a>(
        &'a self,
        name: &ContentHash,
        budget: &ReadBudget,
    ) -> Result<Box<dyn ContainerRead + 'a>, StoreError>;

    /// The authoritative existence check of a name.
    fn check(&self, name: &ContentHash) -> Result<Existence, StoreError>;

    /// The names of the published artifacts, sorted. Temporary files are never listed.
    fn list(&self) -> Result<Vec<ContentHash>, StoreError>;
}
