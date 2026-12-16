//! Bounded source reads (plans/fv/platform.md §3.4 "Bounded source reads"): the one reader
//! of source files for ingest, relink, the image view, and the photo check of exports.
//!
//! - Paths are relative to the handle of a source root (`cap-std`): a path cannot leave it.
//! - The open does not wait for a special file (named pipe, device, socket); the type is
//!   checked on the opened handle, and a special file is refused before any read.
//! - Reads have a byte limit and stop on a cancel.
//! - The bytes are hashed as they are read, so the decoder uses the bytes that were hashed.
//! - A file-system error is not proof of bad image data ([`SourceError::Io`]).

use std::io::{self, Read};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use cap_std::fs::{Dir, OpenOptions};
use craft_atomic_publish::Identity;
use parallaxcraft_artifact::PlainHasher;
use parallaxcraft_types::ContentHash;

use crate::io_counts::{self, Op};

/// The bytes of one read are taken in blocks of this size (the cancel is checked between).
const BLOCK: usize = 1 << 20;

/// A source file that was read whole.
#[derive(Debug)]
pub struct SourceRead {
    pub bytes: Vec<u8>,
    /// The plain BLAKE3 hash of `bytes`.
    pub hash: ContentHash,
    /// The identity of the opened file.
    pub identity: Identity,
}

/// Why a source file was not read.
#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    /// The path names no file.
    #[error("the file is not there")]
    NotFound,
    /// Not a regular file (a folder, pipe, device, or socket): refused with no read.
    #[error("not a regular file")]
    NotRegular,
    /// The file is longer than the read limit.
    #[error("the file has more than {limit} bytes")]
    TooLarge { limit: u64 },
    /// The read stopped on a cancel.
    #[error("the read was cancelled")]
    Cancelled,
    /// A file-system error: not proof of bad data.
    #[error("the file could not be read: {0}")]
    Io(#[from] io::Error),
}

fn open_flags() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        // O_NONBLOCK: a named pipe with no writer does not block the open. It has no effect on
        // a regular file. The value is a small positive flag, so the cast keeps it.
        #[allow(clippy::cast_possible_wrap)]
        options.custom_flags(rustix::fs::OFlags::NONBLOCK.bits() as i32);
    }
    // Windows: a pipe or a device is not a name inside a folder handle (`\\.\pipe\x` is an
    // absolute path, which the confined open refuses); a reserved device name (`NUL`, `CON`)
    // opens a device, which the type check on the handle refuses with no read.
    options
}

/// Opens a regular file at `path` in `root` for a bounded read (module text), with its length.
fn open_regular(root: &Dir, path: &Path, limit: u64) -> Result<(cap_std::fs::File, u64), SourceError> {
    let file = match io_counts::timed(Op::Read, || root.open_with(path, &open_flags())) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(SourceError::NotFound),
        // Windows refuses to open a folder as a file (access denied) before the type check
        // below can see it: a folder there is still not a regular file, not a file-system error.
        Err(_) if root.symlink_metadata(path).is_ok_and(|m| m.is_dir()) => {
            return Err(SourceError::NotRegular);
        }
        Err(e) => return Err(SourceError::Io(e)),
    };
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(SourceError::NotRegular);
    }
    if meta.len() > limit {
        return Err(SourceError::TooLarge { limit });
    }
    Ok((file, meta.len()))
}

/// Reads `file` to its end in blocks, at most `limit` bytes, giving each block to `sink`; the
/// plain hash and the length of what was read.
fn read_blocks(
    file: cap_std::fs::File,
    limit: u64,
    cancel: &AtomicBool,
    mut sink: impl FnMut(&[u8]),
) -> Result<(ContentHash, u64), SourceError> {
    let mut hasher = PlainHasher::new();
    let mut reader = file.take(limit.saturating_add(1));
    let mut block = vec![0u8; BLOCK];
    let mut len = 0u64;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(SourceError::Cancelled);
        }
        let n = match io_counts::timed(Op::Read, || reader.read(&mut block)) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(SourceError::Io(e)),
        };
        let part = block.get(..n).unwrap_or_default();
        hasher.update(part);
        sink(part);
        len += n as u64;
        if len > limit {
            return Err(SourceError::TooLarge { limit });
        }
    }
    Ok((hasher.finish(), len))
}

/// Reads a whole regular file at `path` in `root`, with at most `limit` bytes.
pub fn read_source(
    root: &Dir,
    path: &Path,
    limit: u64,
    cancel: &AtomicBool,
) -> Result<SourceRead, SourceError> {
    let (file, len) = open_regular(root, path, limit)?;
    let identity = craft_atomic_publish::identity(&file)?;
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    let (hash, _) = read_blocks(file, limit, cancel, |part| bytes.extend_from_slice(part))?;
    Ok(SourceRead { bytes, hash, identity })
}

/// The first bytes (at most `prefix`) and the length of a regular file at `path` in `root`,
/// opened as [`read_source`] opens it: the frame header of a photo, read before the file is
/// read whole (the decode profile that a plan sizes its tasks by).
pub fn read_prefix(root: &Dir, path: &Path, limit: u64, prefix: u64) -> Result<(Vec<u8>, u64), SourceError> {
    let (file, len) = open_regular(root, path, limit)?;
    let mut bytes = Vec::with_capacity(usize::try_from(prefix.min(len)).unwrap_or(0));
    file.take(prefix).read_to_end(&mut bytes)?;
    Ok((bytes, len))
}

/// The plain hash and the length of a regular file at `path` in `root`, read as
/// [`read_source`] reads it but with no copy of the bytes kept (relink hashes candidates).
pub fn hash_source(
    root: &Dir,
    path: &Path,
    limit: u64,
    cancel: &AtomicBool,
) -> Result<(ContentHash, u64), SourceError> {
    let (file, _) = open_regular(root, path, limit)?;
    read_blocks(file, limit, cancel, |_| {})
}

/// The access check of a read, with no read: the file opens as [`read_source`] opens it, is a
/// regular file and is within `limit`. A scratch cache hit is checked with this first: a hit
/// gives no access that a read would not give (plans/fv/platform.md §3.10 rule 6).
pub fn check_source(root: &Dir, path: &Path, limit: u64) -> Result<(), SourceError> {
    open_regular(root, path, limit).map(|_| ())
}

/// One entry of a source folder listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceEntry {
    /// The exact name, as the file system gives it.
    pub name: std::ffi::OsString,
    /// A regular file (only these are candidates for reading).
    pub regular: bool,
}

/// Lists a folder in `root` (one level), sorted by the bytes of the names. The type is a hint
/// only: [`read_source`] checks it again on the opened handle.
pub fn list_folder(root: &Dir, path: &Path) -> Result<Vec<SourceEntry>, SourceError> {
    let dir = if path.as_os_str().is_empty() { root.try_clone()? } else { root.open_dir(path)? };
    let mut out = Vec::new();
    for entry in dir.entries()? {
        let entry = entry?;
        let regular = entry.file_type()?.is_file();
        out.push(SourceEntry { name: entry.file_name(), regular });
    }
    out.sort_by(|a, b| a.name.as_encoded_bytes().cmp(b.name.as_encoded_bytes()));
    Ok(out)
}

/// What a probe of a source root found (plans/fv/platform.md §3.4 "Relink", the last part).
#[derive(Debug)]
pub enum RootProbe {
    /// The folder is there and is the stored directory: its handle.
    Reached(Dir),
    /// The probe cannot reach the folder (it is not there, or the storage does not answer): a
    /// wait for storage, never a refusal.
    NotReachable(String),
    /// The folder answers, but access is refused, or it is not the stored directory, or its
    /// identity cannot be confirmed (no creation time): the job pauses with the reason.
    Refused(String),
}

/// Probes the source root at `path` against its stored identity. A path that now names another
/// directory gives no access; with no creation time on either side nothing is confirmed.
pub fn probe_root(path: &Path, stored: &craft_atomic_publish::StoredIdentity) -> RootProbe {
    let shown = path.display();
    let dir = match Dir::open_ambient_dir(path, cap_std::ambient_authority()) {
        Ok(d) => d,
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            return RootProbe::Refused(format!("the source folder {shown}: access refused ({e})"));
        }
        Err(e) if e.kind() == io::ErrorKind::NotADirectory => {
            return RootProbe::Refused(format!("the source folder {shown} is not a folder"));
        }
        Err(e) => return RootProbe::NotReachable(format!("the source folder {shown} is not reachable: {e}")),
    };
    match craft_atomic_publish::stored_identity(&dir) {
        Ok(live) if stored.confirms(&live) => RootProbe::Reached(dir),
        Ok(live) if live.created_ns.is_none() || stored.created_ns.is_none() => RootProbe::Refused(format!(
            "the source folder {shown}: its file system reports no creation time, so it cannot be \
             confirmed as the folder of the project; locate the photos again to use it"
        )),
        Ok(_) => RootProbe::Refused(format!(
            "the source folder {shown} is not the folder that the project recorded; locate the \
             photos again to use it"
        )),
        Err(e) => RootProbe::NotReachable(format!("the source folder {shown} is not reachable: {e}")),
    }
}

/// The text form of a stored directory identity, as a project stores it: the volume and the
/// file id in hex, then the creation time in nanoseconds from the Unix epoch (decimal), or `-`
/// where the file system reports none: `<volume>:<file>:<created>`.
pub fn identity_text(id: &craft_atomic_publish::StoredIdentity) -> String {
    let created = id.created_ns.map_or_else(|| "-".to_string(), |c| c.to_string());
    format!("{:x}:{:x}:{created}", id.identity.volume, id.identity.file)
}

/// The stored identity of its text form ([`identity_text`]); `None` for a damaged text.
pub fn parse_identity(text: &str) -> Option<craft_atomic_publish::StoredIdentity> {
    let mut parts = text.split(':');
    let (volume, file, created) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let created_ns = if created == "-" { None } else { Some(created.parse::<i128>().ok()?) };
    Some(craft_atomic_publish::StoredIdentity {
        identity: Identity {
            volume: u64::from_str_radix(volume, 16).ok()?,
            file: u64::from_str_radix(file, 16).ok()?,
        },
        created_ns,
    })
}

/// The stored identity of the folder at `path` in its text form ([`identity_text`]).
pub fn identity_of_folder(path: &Path) -> io::Result<String> {
    let dir = Dir::open_ambient_dir(path, cap_std::ambient_authority())?;
    Ok(identity_text(&craft_atomic_publish::stored_identity(&dir)?))
}

/// Whether the open folder `dir` is the one whose stored identity is `stored` (its text form):
/// with no creation time, or a damaged text, nothing is confirmed.
pub fn confirms(dir: &Dir, stored: &str) -> bool {
    parse_identity(stored).is_some_and(|stored| {
        craft_atomic_publish::stored_identity(dir).is_ok_and(|live| stored.confirms(&live))
    })
}

/// Opens the folder at `path` for a search, with the stored identity of the directory that the
/// handle opened (its text form): later checks compare with this one, never with a second
/// resolution of the path.
pub fn open_folder(path: &Path) -> io::Result<(Dir, String)> {
    let dir = Dir::open_ambient_dir(path, cap_std::ambient_authority())?;
    let identity = identity_text(&craft_atomic_publish::stored_identity(&dir)?);
    Ok((dir, identity))
}
