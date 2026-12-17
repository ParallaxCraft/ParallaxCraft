//! The scratch cache of a worker (plans/fv/platform.md §3.10 rule 6; plans/fv/jobs.md §4.5
//! "Scratch"; plans/speed.md §S5 "Decode once").
//!
//! A saved computation, never a product: decoded photos, the reduced and undistorted views of a
//! stage, the surface index. An entry is in no result key, and its loss, eviction or damage only
//! means that the reader computes it again: a run with the cache off gives the same bytes.
//!
//! - **Keys.** The caller derives the key of an entry from every declared input of what made it
//!   (the content hash of the source, the decoder version, the camera and its values, the level,
//!   the kernel version), with [`parallaxcraft_artifact::derive_hash`] and a context string of
//!   its own. Never a path, an image id or a file time.
//! - **Entries.** One file per entry, `v1/entries/<first two hex digits>/<key>`: a header with
//!   the key, the payload length and the BLAKE3 hash of the payload, then the payload. A read
//!   checks all of them before any byte is used; a damaged, short or foreign entry is removed and
//!   counts as a miss.
//! - **Writers.** An entry is written whole to `v1/tmp/` and then renamed into place, so a
//!   reader sees either no entry or a whole one. Two processes that make the same entry both
//!   write it and the last rename wins; both entries have the same bytes.
//! - **One maker.** A process that is about to make an entry holds it first
//!   ([`ScratchCache::hold`], the lock of a file in `v1/locks/`): the runner processes of a run
//!   that miss the same entry at once wait for the one that makes it and then read it, instead
//!   of each making and writing it. The first tasks of C5 at 1/2 on `phone-28` made each view
//!   2.5 times and wrote 2.9 GB to the cache, more thread time than the decodes and views
//!   themselves (pxc-wygw). A hold that cannot be taken is no hold: the maker goes on.
//! - **Size limit.** After a write the cache removes the least recently used entries (by file
//!   time: written, or read) until it is within its limit. A reader holds the bytes it read, so
//!   an eviction never takes data from a running task. A payload larger than the limit is not
//!   kept.
//! - **Sized from its disk** ([`ScratchCache::open_on_disk`]; plans/speed.md §S5 "Decode once",
//!   "No fixed caps"). The limit follows the disk that holds the cache: what the disk could give
//!   it (its own entries and the free space, less a reserve) when it opens, half of that unless
//!   the user's setting names a size, and never more than all of it. The other half stays for the
//!   run's own products on the same disk. The reserve ([`default_reserve`]: 1/50 of the disk, at
//!   least 8 GiB, or the user's setting) is kept free while the cache writes: a write that would
//!   take the disk into it first removes the least recently used entries, and is not made when
//!   that is not enough. Where the system does not tell the free space, the limit is the
//!   setting, else [`FALLBACK_LIMIT`].
//! - **Its own files only.** The cache removes nothing outside its folder, and in it only entry
//!   files and its own temporary and lock files (those left after a day).
//!
//! Every failure of the cache is a miss or a write that did not happen: the cache never fails
//! a task.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use cap_std::ambient_authority;
use cap_std::fs::{Dir, File, OpenOptions};
use parallaxcraft_artifact::PlainHasher;
use parallaxcraft_types::ContentHash;

use crate::io_counts::{self, Op};

/// The format of an entry file; a change gives a new folder (`v1`), so old entries are never read.
const MAGIC: &[u8; 8] = b"PXCSCR\x00\x01";
const VERSION_DIR: &str = "v1";
const HEADER: usize = 8 + 32 + 8 + 32;
/// Temporary files of a stopped writer, and lock files, are removed after this time.
const STALE_TMP: Duration = Duration::from_secs(24 * 3600);
/// How often a process that waits for the hold of an entry tries again.
const HOLD_POLL: Duration = Duration::from_millis(1);

/// The limit of a cache whose disk does not tell its free space, when the user set none: 16 GiB.
/// The decoded photos of `phone-28` are about 1 GiB.
pub const FALLBACK_LIMIT: u64 = 16 << 30;
/// The smallest reserve of free space that the cache leaves on its disk by default.
const MIN_RESERVE: u64 = 8 << 30;

/// The space of the file system that holds a folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskSpace {
    /// The bytes this user may still write.
    pub free: u64,
    /// The size of the file system.
    pub total: u64,
}

/// Reads the space of the disk of a cache now; `None` where the system does not tell.
pub type DiskProbe = Box<dyn Fn() -> Option<DiskSpace> + Send + Sync>;

/// The space of the file system of `path` (`statvfs`); `None` elsewhere.
#[cfg(unix)]
pub fn disk_space(path: &Path) -> Option<DiskSpace> {
    let s = rustix::fs::statvfs(path).ok()?;
    Some(DiskSpace { free: s.f_bavail.checked_mul(s.f_frsize)?, total: s.f_blocks.checked_mul(s.f_frsize)? })
}

/// The space of the file system of `path`: not known on this system.
#[cfg(not(unix))]
pub fn disk_space(_path: &Path) -> Option<DiskSpace> {
    None
}

/// The free space that a cache leaves on a disk of `total` bytes when the user set no reserve:
/// 1/50 of the disk, at least 8 GiB.
pub fn default_reserve(total: u64) -> u64 {
    (total / 50).max(MIN_RESERVE)
}

/// The limit of a cache on its disk (module text, "Sized from its disk"): of `room`, what the
/// disk could give it (its `own` entries and the free space, less `reserve`), the user's `limit`
/// or else half; never more than `room`.
pub fn disk_limit(limit: Option<u64>, own: u64, disk: DiskSpace, reserve: u64) -> u64 {
    let room = own.saturating_add(disk.free).saturating_sub(reserve);
    limit.unwrap_or(room / 2).min(room)
}

/// The disk rule of a cache: how it reads the space of its disk, and the reserve it keeps free.
struct DiskRule {
    probe: DiskProbe,
    reserve: u64,
}

impl std::fmt::Debug for DiskRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskRule").field("reserve", &self.reserve).finish_non_exhaustive()
    }
}

/// What the cache did, for reports and tests (this process only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchStats {
    pub hits: u64,
    pub misses: u64,
    /// Entries written.
    pub puts: u64,
    /// Entries found damaged and removed.
    pub discarded: u64,
    /// Entries removed by the size limit.
    pub evicted: u64,
}

#[derive(Debug, Default)]
struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    puts: AtomicU64,
    discarded: AtomicU64,
    evicted: AtomicU64,
}

/// The scratch cache in one folder (module text).
#[derive(Debug)]
pub struct ScratchCache {
    path: PathBuf,
    entries: Dir,
    tmp: Dir,
    locks: Dir,
    limit: u64,
    /// With a disk that tells its space: the reserve kept free while the cache writes.
    disk: Option<DiskRule>,
    counters: Counters,
}

/// The file name of an entry under `entries/`.
fn entry_path(key: &ContentHash) -> PathBuf {
    let hex = key.to_hex();
    Path::new(&hex[..2]).join(&hex)
}

impl ScratchCache {
    /// Opens (and makes) the cache in `path` with a size limit in bytes.
    pub fn open(path: &Path, limit: u64) -> io::Result<Self> {
        std::fs::create_dir_all(path.join(VERSION_DIR).join("entries"))?;
        std::fs::create_dir_all(path.join(VERSION_DIR).join("tmp"))?;
        std::fs::create_dir_all(path.join(VERSION_DIR).join("locks"))?;
        let root = Dir::open_ambient_dir(path.join(VERSION_DIR), ambient_authority())?;
        let cache = Self {
            path: path.to_path_buf(),
            entries: root.open_dir("entries")?,
            tmp: root.open_dir("tmp")?,
            locks: root.open_dir("locks")?,
            limit,
            disk: None,
            counters: Counters::default(),
        };
        cache.remove_stale_tmp();
        Ok(cache)
    }

    /// Opens (and makes) the cache in `path`, sized from its disk (module text, "Sized from its
    /// disk"): `limit` and `reserve` are the user's settings in bytes, `None` for the defaults.
    pub fn open_on_disk(path: &Path, limit: Option<u64>, reserve: Option<u64>) -> io::Result<Self> {
        std::fs::create_dir_all(path)?;
        let folder = path.to_path_buf();
        Self::open_with_probe(path, limit, reserve, Box::new(move || disk_space(&folder)))
    }

    /// [`ScratchCache::open_on_disk`] with the space of the disk read by `probe`.
    pub fn open_with_probe(
        path: &Path,
        limit: Option<u64>,
        reserve: Option<u64>,
        probe: DiskProbe,
    ) -> io::Result<Self> {
        let mut cache = Self::open(path, limit.unwrap_or(FALLBACK_LIMIT))?;
        if let Some(disk) = probe() {
            let reserve = reserve.unwrap_or_else(|| default_reserve(disk.total));
            let own = cache.entry_files().iter().map(|(_, len, _)| len).sum();
            cache.limit = disk_limit(limit, own, disk, reserve);
            cache.disk = Some(DiskRule { probe, reserve });
        }
        Ok(cache)
    }

    /// The folder of the cache.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The size limit in bytes.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// What this process's cache object did so far.
    pub fn stats(&self) -> ScratchStats {
        let c = &self.counters;
        ScratchStats {
            hits: c.hits.load(Ordering::Relaxed),
            misses: c.misses.load(Ordering::Relaxed),
            puts: c.puts.load(Ordering::Relaxed),
            discarded: c.discarded.load(Ordering::Relaxed),
            evicted: c.evicted.load(Ordering::Relaxed),
        }
    }

    /// The payload of the entry of `key`, checked whole; `None` for no entry or a damaged one
    /// (which is removed).
    pub fn get(&self, key: &ContentHash) -> Option<Vec<u8>> {
        let path = entry_path(key);
        // Windows sets a file's time only through a handle with write access, so the use of an
        // entry (the order of the eviction) would stay the write time with a read-only handle.
        let mut options = OpenOptions::new();
        options.read(true).write(cfg!(windows));
        let got = match io_counts::timed(Op::Read, || self.entries.open_with(&path, &options)) {
            Ok(file) => read_entry(file, key),
            Err(_) => Err(Miss::Absent),
        };
        match got {
            Ok(payload) => {
                self.counters.hits.fetch_add(1, Ordering::Relaxed);
                Some(payload)
            }
            Err(miss) => {
                if miss == Miss::Damaged {
                    // Only this entry file; a reader that held it keeps its bytes.
                    let _ = self.entries.remove_file(&path);
                    self.counters.discarded.fetch_add(1, Ordering::Relaxed);
                }
                self.counters.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Keeps `payload` as the entry of `key`, then applies the size limit. A failure keeps
    /// nothing (the next read is a miss).
    pub fn put(&self, key: &ContentHash, payload: &[u8]) {
        let size = (HEADER + payload.len()) as u64;
        if size > self.limit {
            return;
        }
        // The write must leave the disk's reserve free: room is made first where it would not.
        if let Some(d) = &self.disk {
            let short = |d: &DiskRule| (d.probe)().is_some_and(|s| s.free < d.reserve.saturating_add(size));
            if short(d) {
                self.evict(None, size);
                if short(d) {
                    return;
                }
            }
        }
        if self.write_entry(key, payload).is_ok() {
            self.counters.puts.fetch_add(1, Ordering::Relaxed);
            self.evict(Some(key), 0);
        }
    }

    fn write_entry(&self, key: &ContentHash, payload: &[u8]) -> io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tmp_name = format!(
            "{}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            &key.to_hex()[..16]
        );
        let mut header = Vec::with_capacity(HEADER);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(key.as_bytes());
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        header.extend_from_slice(payload_hash(payload).as_bytes());
        let written = (|| {
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            let mut file = io_counts::timed(Op::Create, || self.tmp.open_with(&tmp_name, &options))?;
            io_counts::timed(Op::Write, || -> io::Result<()> {
                file.write_all(&header)?;
                file.write_all(payload)?;
                drop(file);
                Ok(())
            })?;
            let path = entry_path(key);
            io_counts::timed(Op::Folders, || {
                if let Some(parent) = path.parent() {
                    self.entries.create_dir_all(parent)?;
                }
                self.tmp.rename(&tmp_name, &self.entries, &path)
            })
        })();
        if written.is_err() {
            let _ = self.tmp.remove_file(&tmp_name);
        }
        written
    }

    /// Every entry file: its time of use, length, and path under `entries/`.
    fn entry_files(&self) -> Vec<(SystemTime, u64, PathBuf)> {
        let mut all = Vec::new();
        let Ok(groups) = self.entries.entries() else { return all };
        for group in groups.flatten() {
            let Ok(dir) = group.open_dir() else { continue };
            let name = PathBuf::from(group.file_name());
            let Ok(files) = dir.entries() else { continue };
            for file in files.flatten() {
                let Ok(meta) = file.metadata() else { continue };
                let used = meta.modified().map(|t| t.into_std()).unwrap_or(SystemTime::UNIX_EPOCH);
                all.push((used, meta.len(), name.join(file.file_name())));
            }
        }
        all
    }

    /// Removes the least recently used entries until the cache, with `incoming` bytes more, is
    /// within its limit and leaves its disk's reserve free; never the entry `kept` that was just
    /// written.
    fn evict(&self, kept: Option<&ContentHash>, incoming: u64) {
        let kept = kept.map(entry_path);
        let mut all = self.entry_files();
        let mut total: u64 = all.iter().map(|(_, len, _)| len).sum::<u64>().saturating_add(incoming);
        let mut target = self.limit;
        if let Some(space) = self.disk.as_ref().and_then(|d| Some(((d.probe)()?, d.reserve))) {
            // The disk holds `total` less what is not yet written, and `free` beside it.
            let (disk, reserve) = space;
            let room = (total - incoming).saturating_add(disk.free).saturating_sub(reserve);
            target = target.min(room);
        }
        if total <= target {
            return;
        }
        all.sort();
        for (_, len, path) in all {
            if total <= target {
                break;
            }
            if kept.as_ref() == Some(&path) {
                continue;
            }
            // Another process may have removed it first: then it is gone either way.
            if self.entries.remove_file(&path).is_ok() {
                self.counters.evicted.fetch_add(1, Ordering::Relaxed);
            }
            total = total.saturating_sub(len);
        }
    }

    /// Holds the entry of `key` for its making, across the processes that share the cache
    /// (module text, "One maker"): waits while another holder has it, then holds it until the
    /// hold is dropped. The caller reads the entry again under the hold: the holder before may
    /// have written it. `None` when the lock file cannot be opened or locked (then the caller
    /// makes the entry without a hold) or when `cancel` is set while it waits.
    pub fn hold(&self, key: &ContentHash, cancel: &AtomicBool) -> Option<EntryHold> {
        let mut options = OpenOptions::new();
        options.create(true).truncate(false).write(true);
        let file = self.locks.open_with(key.to_hex(), &options).ok()?;
        while !craft_atomic_publish::try_lock_exclusive(&file).ok()? {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            std::thread::sleep(HOLD_POLL);
        }
        Some(EntryHold { _file: file })
    }

    /// Removes the temporary files that a stopped writer left and the lock files (older than a
    /// day). A lock file removed while a process holds it gives at most a second maker.
    fn remove_stale_tmp(&self) {
        let now = SystemTime::now();
        for dir in [&self.tmp, &self.locks] {
            let Ok(files) = dir.entries() else { continue };
            for file in files.flatten() {
                let old = file
                    .metadata()
                    .and_then(|m| m.modified())
                    .is_ok_and(|t| now.duration_since(t.into_std()).is_ok_and(|age| age > STALE_TMP));
                if old {
                    let _ = dir.remove_file(file.file_name());
                }
            }
        }
    }
}

/// The hold of an entry ([`ScratchCache::hold`]): closing its lock file ends it.
#[derive(Debug)]
pub struct EntryHold {
    _file: File,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Miss {
    Absent,
    Damaged,
}

fn payload_hash(payload: &[u8]) -> ContentHash {
    let mut h = PlainHasher::new();
    h.update(payload);
    h.finish()
}

/// Reads and checks a whole entry file; on success marks it as used now (best effort: a file
/// system that refuses the time keeps the write time, so the order is by write).
fn read_entry(file: cap_std::fs::File, key: &ContentHash) -> Result<Vec<u8>, Miss> {
    let len = file.metadata().map_err(|_| Miss::Absent)?.len();
    if len < HEADER as u64 {
        return Err(Miss::Damaged);
    }
    let file = file.into_std();
    // The header and the payload each into its own buffer: a payload is tens of megabytes (a
    // view of a photo), and moving it down past the header cost as much as reading it.
    let mut header = [0u8; HEADER];
    let size = len - HEADER as u64;
    let mut payload = Vec::with_capacity(usize::try_from(size).map_err(|_| Miss::Damaged)?);
    io_counts::timed(Op::Read, || {
        (&file).read_exact(&mut header).map_err(|e| match e.kind() {
            io::ErrorKind::UnexpectedEof => Miss::Damaged,
            _ => Miss::Absent,
        })?;
        (&file).take(size + 1).read_to_end(&mut payload).map_err(|_| Miss::Absent)
    })?;
    if payload.len() as u64 != size {
        return Err(Miss::Damaged);
    }
    let declared = header[40..48].try_into().map(u64::from_le_bytes).map_err(|_| Miss::Damaged)?;
    let ok = &header[..8] == MAGIC
        && header[8..40] == *key.as_bytes()
        && declared == size
        && header[48..80] == *payload_hash(&payload).as_bytes();
    if !ok {
        return Err(Miss::Damaged);
    }
    let _ = file.set_modified(SystemTime::now());
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_artifact::derive_hash;

    fn key(n: u8) -> ContentHash {
        derive_hash("parallaxcraft scratch test", &[&[n]])
    }

    /// The contract of the cache: a second read is a hit with the same bytes; a damaged entry
    /// is removed and is a miss, and a new write makes it again; a payload over the limit is
    /// not kept.
    #[test]
    fn hit_damage_and_limit() {
        let dir = tempfile::tempdir().unwrap();
        let cache = ScratchCache::open(dir.path(), 1 << 20).unwrap();
        assert_eq!(cache.get(&key(1)), None);
        cache.put(&key(1), b"pixels");
        assert_eq!(cache.get(&key(1)).as_deref(), Some(&b"pixels"[..]));
        // A flipped payload byte, then a cut file: each is a miss and removes the entry.
        let file = dir.path().join(VERSION_DIR).join("entries").join(entry_path(&key(1)));
        let mut bytes = std::fs::read(&file).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&file, &bytes).unwrap();
        assert_eq!(cache.get(&key(1)), None);
        assert!(!file.exists());
        cache.put(&key(1), b"pixels");
        std::fs::write(&file, &bytes[..HEADER - 1]).unwrap();
        assert_eq!(cache.get(&key(1)), None);
        // An entry under another key's name is not that key's entry.
        cache.put(&key(2), b"other");
        let other = dir.path().join(VERSION_DIR).join("entries").join(entry_path(&key(2)));
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::copy(&other, &file).unwrap();
        assert_eq!(cache.get(&key(1)), None);
        cache.put(&key(3), &vec![0; 2 << 20]);
        assert_eq!(cache.get(&key(3)), None);
        let s = cache.stats();
        assert_eq!((s.hits, s.discarded), (1, 3));
    }

    /// The size limit removes the least recently used entries first; a read counts as a use.
    #[test]
    fn eviction_is_least_recently_used() {
        let dir = tempfile::tempdir().unwrap();
        let entry = (HEADER + 1000) as u64;
        let cache = ScratchCache::open(dir.path(), 3 * entry).unwrap();
        let file = |k: u8| dir.path().join(VERSION_DIR).join("entries").join(entry_path(&key(k)));
        for k in 1..=3 {
            cache.put(&key(k), &[k; 1000]);
            // Distinct times without sleeping: set them.
            let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 + u64::from(k));
            std::fs::File::options().write(true).open(file(k)).unwrap().set_modified(t).unwrap();
        }
        // Key 1 is read (now the most recent), so the fourth write evicts key 2.
        assert!(cache.get(&key(1)).is_some());
        cache.put(&key(4), &[4; 1000]);
        assert!(file(1).exists() && !file(2).exists() && file(3).exists() && file(4).exists());
        assert_eq!(cache.stats().evicted, 1);
    }

    /// Sized from its disk: a small disk gives a small cache, and a write never takes the disk's
    /// free space under the reserve, also when other files (the run's products) fill the disk
    /// meanwhile; a user's limit over what the disk could give is cut to it.
    #[test]
    fn a_small_disk_gives_a_small_cache_that_keeps_the_reserve() {
        use std::sync::Arc;
        fn bytes_under(p: &Path) -> u64 {
            std::fs::read_dir(p).map_or(0, |d| {
                d.flatten()
                    .map(|e| match e.metadata() {
                        Ok(m) if m.is_dir() => bytes_under(&e.path()),
                        Ok(m) => m.len(),
                        Err(_) => 0,
                    })
                    .sum()
            })
        }
        let dir = tempfile::tempdir().unwrap();
        let entry = (HEADER + 1000) as u64;
        let (total, reserve) = (100 * entry, 20 * entry);
        let others = Arc::new(AtomicU64::new(0));
        let free = {
            let (path, others) = (dir.path().to_path_buf(), others.clone());
            move || total.saturating_sub(bytes_under(&path) + others.load(Ordering::Relaxed))
        };
        let probe = {
            let free = free.clone();
            move || Some(DiskSpace { free: free(), total })
        };
        let cache = ScratchCache::open_with_probe(dir.path(), None, Some(reserve), Box::new(probe)).unwrap();
        assert_eq!(cache.limit(), 40 * entry, "half of the disk less the reserve");
        let files = || cache.entry_files().len() as u64;
        for k in 0..60u8 {
            cache.put(&key(k), &[k; 1000]);
            assert!(free() >= reserve, "entry {k}");
        }
        assert_eq!(files(), 40);
        others.store(50 * entry, Ordering::Relaxed);
        cache.put(&key(60), &[0; 1000]);
        assert!(free() >= reserve);
        assert_eq!(files(), 30, "the products took the cache's room");
        // The user's limit is kept where the disk holds it, cut where it does not.
        let probe = move || Some(DiskSpace { free: free(), total });
        let wide = ScratchCache::open_with_probe(dir.path(), Some(1 << 40), Some(reserve), Box::new(probe));
        assert_eq!(wide.unwrap().limit(), 30 * entry);
    }

    /// Two writers of one entry, in two cache objects as in two runner processes, at the same
    /// time: every read in between sees no entry or the whole entry, never a part of it.
    #[test]
    fn two_writers_of_one_entry() {
        let dir = tempfile::tempdir().unwrap();
        let payload: Vec<u8> = (0..4u32 << 20).map(|i| (i % 251) as u8).collect();
        let a = ScratchCache::open(dir.path(), 1 << 30).unwrap();
        let b = ScratchCache::open(dir.path(), 1 << 30).unwrap();
        std::thread::scope(|s| {
            let writers: Vec<_> = [&a, &b]
                .into_iter()
                .map(|c| {
                    s.spawn(|| {
                        for _ in 0..8 {
                            c.put(&key(9), &payload);
                        }
                    })
                })
                .collect();
            for _ in 0..64 {
                if let Some(got) = a.get(&key(9)) {
                    assert!(got == payload);
                }
            }
            for w in writers {
                w.join().unwrap();
            }
        });
        assert_eq!(b.get(&key(9)).as_deref(), Some(&payload[..]));
        assert_eq!(a.stats().discarded + b.stats().discarded, 0);
        let tmp = std::fs::read_dir(dir.path().join(VERSION_DIR).join("tmp")).unwrap().count();
        assert_eq!(tmp, 0, "no temporary file is left");
    }

    /// One maker: the hold of an entry, taken in one cache object, keeps a second cache object
    /// of the folder (another runner process) waiting until it is dropped, and the waiter then
    /// reads what the holder wrote; a cancel ends a wait without a hold. Other entries are free.
    #[test]
    fn one_maker_of_an_entry() {
        let dir = tempfile::tempdir().unwrap();
        let a = ScratchCache::open(dir.path(), 1 << 30).unwrap();
        let b = ScratchCache::open(dir.path(), 1 << 30).unwrap();
        let (go, cancel) = (AtomicBool::new(false), AtomicBool::new(true));
        let held = a.hold(&key(1), &go).unwrap();
        assert!(b.hold(&key(1), &cancel).is_none(), "a cancel ends the wait");
        assert!(b.hold(&key(2), &go).is_some(), "another entry is free");
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let _held = b.hold(&key(1), &go).unwrap();
                b.get(&key(1))
            });
            std::thread::sleep(Duration::from_millis(20));
            a.put(&key(1), b"made once");
            drop(held);
            assert_eq!(waiter.join().unwrap().as_deref(), Some(&b"made once"[..]));
        });
    }
}
