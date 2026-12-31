//! The `LocalFolder` backend.

use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use cap_std::fs::{Dir, File, OpenOptions};
use craft_atomic_publish::{PublishError, publish_no_replace, sync, sync_dir};
use parallaxcraft_artifact::container::{
    ChunkCoder, ChunkEntry, Codec, Container, HEADER_LEN, Head, HeadWriter, Outline, REFERENCES_CHUNK,
    ReadBudget, ReadError, ReferenceKind, StoredChunk, decode_references,
};
use parallaxcraft_artifact::pack::{self, PackEntry};
use parallaxcraft_artifact::{Integrity, NameRule, PlainHasher, check_whole, plain_hash};
use parallaxcraft_types::ContentHash;

use crate::io_counts::{self, Op};
use crate::{
    ARTIFACTS, ArtifactStore, ContainerRead, ContainerWrite, Damage, Existence, LOCATED, PACKS, PlainWriter,
    Put, QUARANTINE, Quarantined, StoreError, TMP, TempScope,
};

/// The checked head and index of a pack.
type PackIndex = Arc<(Head, Vec<PackEntry>)>;

/// The pack indexes a handle keeps at most: a task reads the items of a few packs.
const KEPT_INDEXES: usize = 64;

/// The first bytes of a quarantine record of a damaged packed item's location (the pack stays:
/// its other items are still read there).
const LOCATION_MARK: &str = "damaged-location";

/// The most bytes of one part of [`ArtifactStore::read_parts`]: enough to hash on some threads.
const READ_PART: usize = 16 << 20;

/// A put of a container of at least this many bytes checks its chunks while its temporary file is
/// written, on a thread of its own; a smaller one checks before it writes.
const OVERLAPPED_PUT: usize = 1 << 20;

/// The most bytes one read of chunks near each other takes ([`read_runs`]).
const READ_RUN: u64 = 4 << 20;

/// The most bytes between two chunks that one read passes over: less time on any disk than an
/// access of its own.
const READ_GAP: u64 = 64 << 10;

/// A store in a local folder. Every access goes through the handle of the opened root.
#[derive(Debug)]
pub struct LocalFolder {
    root: Dir,
    unique: AtomicU64,
    /// The folders under `products/artifacts/` (and that folder itself) whose entry in their parent this
    /// handle has made durable or found durable (jobs §4.5 rule 2: a publication flushes the
    /// parents only up to a folder that was already durable). A folder this handle has to create
    /// again leaves the set.
    durable: Mutex<HashSet<String>>,
    /// Opened read-only: it writes nothing, not even the location index.
    read_only: bool,
    /// The checked indexes of the packs this handle read last.
    indexes: Mutex<HashMap<ContentHash, PackIndex>>,
    /// The packs of each item by the registry, read once by the first lookup that the location
    /// index could not answer; packs this handle publishes later join it.
    registry: Mutex<Option<HashMap<ContentHash, Vec<ContentHash>>>>,
    /// The packed item locations (item, pack) of the quarantine records, read once.
    damaged: Mutex<Option<HashSet<(ContentHash, ContentHash)>>>,
}

/// Where the bytes of a name are: its own file, or its range in a pack.
struct Place {
    file: File,
    /// The start of the bytes in `file`, and their length.
    base: u64,
    len: u64,
    /// The pack and the item's entry in it, for a packed item.
    packed: Option<(ContentHash, PackEntry)>,
}

/// The folder and file name of an artifact: `<ARTIFACTS>/ab/cd` and the hex name.
fn location(name: &ContentHash) -> ([String; 3], String) {
    fanned(ARTIFACTS, name)
}

/// The folders `<top>/ab/cd`, `<top>/ab`, `<top>` and the hex file name of `name` under `top`.
fn fanned(top: &str, name: &ContentHash) -> ([String; 3], String) {
    let hex = name.to_hex();
    let a = format!("{top}/{}", hex.get(0..2).unwrap_or("00"));
    let b = format!("{a}/{}", hex.get(2..4).unwrap_or("00"));
    ([b, a, top.to_string()], hex)
}

/// Locks a mutex whose holder may have stopped: the data is a cache, still whole.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Reads `len` bytes at `at` of `file`.
fn read_range(file: &mut File, at: u64, len: u64) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(at))?;
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    Read::by_ref(file).take(len).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != len {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the bytes are cut short"));
    }
    Ok(bytes)
}

/// Reads the `len` bytes at `at` of `file` in order, in parts of at most [`READ_PART`], and gives
/// the plain hash and the count of the bytes read (fewer than `len` where the file ends before).
fn stream(
    file: &mut File,
    at: u64,
    len: u64,
    part: &mut dyn FnMut(&[u8]) -> io::Result<()>,
) -> Result<(ContentHash, u64), StoreError> {
    file.seek(SeekFrom::Start(at)).map_err(StoreError::storage("read an artifact"))?;
    let mut file = Read::by_ref(file).take(len);
    let size = usize::try_from(len).unwrap_or(READ_PART).clamp(1 << 16, READ_PART);
    let mut buf = vec![0u8; size];
    let (mut hasher, mut total) = (PlainHasher::new(), 0u64);
    loop {
        let n = io_counts::timed(Op::Read, || file.read(&mut buf))
            .map_err(StoreError::storage("read an artifact"))?;
        if n == 0 {
            break;
        }
        let bytes = buf.get(..n).unwrap_or_default();
        hasher.update(bytes);
        part(bytes).map_err(StoreError::storage("use a part of an artifact"))?;
        total += n as u64;
    }
    Ok((hasher.finish(), total))
}

/// The check of whole bytes read at a place: a packed item also against its indexed kind.
fn check_at(name: &ContentHash, place: &Place, bytes: &[u8]) -> Integrity {
    match &place.packed {
        Some((_, entry)) => pack::check_item(entry, bytes),
        None => check_whole(name, bytes),
    }
}

/// Makes `path` (`/`-separated) and its missing parents; `true` when this call made `path`.
fn ensure_dir(root: &Dir, path: &str) -> Result<bool, StoreError> {
    io_counts::timed(Op::Folders, || ensure_dir_untimed(root, path))
}

fn ensure_dir_untimed(root: &Dir, path: &str) -> Result<bool, StoreError> {
    let mut made = false;
    let mut end = 0;
    while end < path.len() {
        end = path[end..].find('/').map_or(path.len(), |i| end + i);
        made = match root.create_dir(&path[..end]) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
            Err(e) => return Err(StoreError::storage("create folder")(e)),
        };
        end += 1;
    }
    Ok(made)
}

/// Flushes the folder of `path` and each folder above it up to the root, so the entries of a
/// folder chain that [`ensure_dir`] made are durable.
fn sync_parents(root: &Dir, path: &str) -> Result<(), StoreError> {
    let mut rest = path;
    while let Some(i) = rest.rfind('/') {
        rest = &rest[..i];
        let dir = root.open_dir(rest).map_err(StoreError::storage("open a store folder"))?;
        sync_dir(&dir).map_err(StoreError::storage("flush a store folder"))?;
    }
    sync_dir(root).map_err(StoreError::storage("flush the store root"))
}

fn integrity_error(name: &ContentHash, e: ReadError) -> StoreError {
    match e {
        ReadError::UnsupportedVersion(detail) => StoreError::UnsupportedVersion { name: *name, detail },
        ReadError::OverBudget { needed, budget } => StoreError::OverBudget { needed, budget },
        ReadError::NoChunk(id) => StoreError::NotAContainer(format!("no chunk {id}")),
        other => StoreError::Damaged { name: *name, detail: other.to_string() },
    }
}

impl LocalFolder {
    /// The store in `root`. Makes [`ARTIFACTS`], [`PACKS`] and [`TMP`] when they are missing
    /// and makes their entries durable up to the root (the host, at each open of a project).
    pub fn open(root: Dir) -> Result<Self, StoreError> {
        for path in [ARTIFACTS, PACKS, TMP] {
            ensure_dir(&root, path)?;
            sync_parents(&root, path)?;
        }
        Ok(Self::with(root, false))
    }

    /// The store in `root` of a worker of the project's host: the host made [`ARTIFACTS`],
    /// [`PACKS`] and [`TMP`] durable when it opened the project, so only a folder this call
    /// makes is flushed (a task does not flush them again).
    pub fn open_worker(root: Dir) -> Result<Self, StoreError> {
        for path in [ARTIFACTS, PACKS, TMP] {
            if ensure_dir(&root, path)? {
                sync_parents(&root, path)?;
            }
        }
        Ok(Self::with(root, false))
    }

    fn with(root: Dir, read_only: bool) -> Self {
        let durable =
            if read_only { HashSet::new() } else { HashSet::from([ARTIFACTS.into(), PACKS.into()]) };
        Self {
            root,
            unique: AtomicU64::new(0),
            durable: Mutex::new(durable),
            read_only,
            indexes: Mutex::default(),
            registry: Mutex::default(),
            damaged: Mutex::default(),
        }
    }

    /// The store in `root` for a read-only process: it makes no folder and writes nothing (not
    /// even the location index); a missing `products/artifacts/` reads as absent artifacts.
    pub fn open_read_only(root: Dir) -> Self {
        Self::with(root, true)
    }

    /// The root folder.
    pub fn root(&self) -> &Dir {
        &self.root
    }

    /// Checks on this file system the operations that the store needs (plans/fv/platform.md
    /// §3.4): a file and a folder are published with no replacement (an existing name, also an
    /// empty folder, is kept and refused; a new name is taken), and a file and a folder are
    /// flushed. The check runs in a folder of its own under `run/tmp/` and removes it.
    /// [`StoreError::Unsupported`]: an operation is missing or replaced a name; the caller
    /// opens read-only.
    pub fn check_operations(&self) -> Result<(), StoreError> {
        let n = self.unique.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let name = format!("{TMP}/check-{}-{n}-{nanos}", std::process::id());
        ensure_dir(&self.root, TMP)?;
        self.root.create_dir(&name).map_err(StoreError::storage("create the check folder"))?;
        let result =
            self.root.open_dir(&name).map_err(StoreError::storage("open the check folder")).and_then(|dir| {
                let checked = Self::check_in(&dir);
                drop(dir);
                checked
            });
        let _ = self.root.remove_dir_all(&name);
        result
    }

    fn check_in(dir: &Dir) -> Result<(), StoreError> {
        let io = StoreError::storage;
        let mut a = dir
            .open_with("a", OpenOptions::new().write(true).create_new(true))
            .map_err(io("check the store operations"))?;
        a.write_all(b"a").map_err(io("check the store operations"))?;
        sync(&a).map_err(io("check the file flush"))?;
        drop(a);
        dir.write("b", b"b").map_err(io("check the store operations"))?;
        for d in ["d1", "d2"] {
            dir.create_dir(d).map_err(io("check the store operations"))?;
        }
        for (from, existing, new) in [("a", "b", "c"), ("d1", "d2", "d3")] {
            match publish_no_replace(dir, from, dir, existing) {
                Err(PublishError::Exists) => {}
                Ok(()) | Err(PublishError::Unsupported) => return Err(StoreError::Unsupported),
                Err(PublishError::Io(e)) => return Err(io("check the publication")(e)),
            }
            match publish_no_replace(dir, from, dir, new) {
                Ok(()) => {}
                Err(PublishError::Exists | PublishError::Unsupported) => return Err(StoreError::Unsupported),
                Err(PublishError::Io(e)) => return Err(io("check the publication")(e)),
            }
        }
        let kept = dir.read("b").map_err(io("check the publication"))?;
        if kept != b"b" || !dir.is_dir("d3") || dir.exists("a") || dir.exists("d1") {
            return Err(StoreError::Unsupported);
        }
        sync_dir(dir).map_err(io("check the folder flush"))
    }

    fn open_artifact(&self, name: &ContentHash) -> io::Result<File> {
        let (dirs, file) = location(name);
        io_counts::timed(Op::Open, || self.root.open(format!("{}/{file}", dirs[0])))
    }

    fn is_durable(&self, folder: &str) -> bool {
        self.durable.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(folder)
    }

    fn set_durable(&self, folder: &str, durable: bool) {
        let mut set = self.durable.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if durable {
            set.insert(folder.to_string());
        } else {
            set.remove(folder);
        }
    }

    /// Flushes the final folder of a name (its entry), then each parent up to a folder whose
    /// own entry is known durable (jobs §4.5 rule 2). A folder is known durable only after a
    /// flush of its parent that followed its creation succeeded, so a failed or stopped flush
    /// leaves the next call to flush it again.
    fn sync_chain(&self, name: &ContentHash) -> Result<(), StoreError> {
        let (dirs, _) = location(name);
        for (i, d) in dirs.iter().enumerate() {
            if i > 0 && self.is_durable(&dirs[i - 1]) {
                break;
            }
            let dir = self.root.open_dir(d).map_err(StoreError::storage("open a store folder"))?;
            sync_dir(&dir).map_err(StoreError::storage("flush a store folder"))?;
            if i > 0 {
                self.set_durable(&dirs[i - 1], true);
            }
        }
        Ok(())
    }

    /// Makes the folders of a name when they are missing. A folder this call makes is new, so
    /// its entry is not durable whatever this handle knew before (someone removed it).
    fn ensure_folders(&self, dirs: &[String; 3]) -> Result<(), StoreError> {
        for d in [&dirs[1], &dirs[0]] {
            if ensure_dir(&self.root, d)? {
                self.set_durable(d, false);
            }
        }
        Ok(())
    }

    // Packed items (plans/fv/platform.md §3.4 "Pack files").

    /// Where the bytes of `name` are: its own file, else its range in a pack that holds it;
    /// `None`: absent. Damage of the pack that holds it is damage of the item there.
    fn place(&self, name: &ContentHash) -> Result<Option<Place>, StoreError> {
        self.place_raw(name).map_err(|e| match e {
            StoreError::Damaged { name: pack, detail } if pack != *name => {
                StoreError::Damaged { name: *name, detail: format!("its pack {pack}: {detail}") }
            }
            other => other,
        })
    }

    /// [`Self::place`], with a damaged pack named as itself.
    fn place_raw(&self, name: &ContentHash) -> Result<Option<Place>, StoreError> {
        match self.open_artifact(name) {
            Ok(file) => {
                let len = file.metadata().map_err(StoreError::storage("read an artifact"))?.len();
                return Ok(Some(Place { file, base: 0, len, packed: None }));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(StoreError::storage("open an artifact")(e)),
        }
        // The pack the location index names, then the other packs of the registry; a damaged
        // pack counts only when no other location holds the item.
        let indexed = self.read_located(name);
        let mut damage = None;
        let mut tried = Vec::new();
        if let Some(pack) = indexed {
            tried.push(pack);
            match self.place_in(name, &pack) {
                Ok(Some(place)) => return Ok(Some(place)),
                Ok(None) => {}
                Err(e @ StoreError::Damaged { .. }) => damage = Some(e),
                Err(e) => return Err(e),
            }
        }
        for pack in self.registered(name)? {
            if tried.contains(&pack) {
                continue;
            }
            tried.push(pack);
            match self.place_in(name, &pack) {
                Ok(Some(place)) => {
                    let _ = self.write_located(name, &pack, true);
                    return Ok(Some(place));
                }
                Ok(None) => {}
                Err(e @ StoreError::Damaged { .. }) => damage = damage.or(Some(e)),
                Err(e) => return Err(e),
            }
        }
        damage.map_or(Ok(None), Err)
    }

    /// The range of `name` in `pack`: `None` when the pack is gone, is not a pack, does not
    /// hold it, or holds it at a location that a quarantine record marks damaged. A pack whose
    /// head or index fails its check: [`StoreError::Damaged`] named by the pack.
    fn place_in(&self, name: &ContentHash, pack: &ContentHash) -> Result<Option<Place>, StoreError> {
        if self.damaged_location(name, pack)? {
            return Ok(None);
        }
        let mut file = match self.open_artifact(pack) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StoreError::storage("open a pack")(e)),
        };
        let Some(index) = self.pack_index(pack, &mut file)? else { return Ok(None) };
        let (head, entries) = &*index;
        let Some(entry) = pack::find(entries, name) else { return Ok(None) };
        // `pack::index` checked that each item's chunk is in the table.
        let Some(range) = head.entry(entry.chunk) else { return Ok(None) };
        let (base, len) = (range.offset, range.stored_len);
        Ok(Some(Place { file, base, len, packed: Some((*pack, entry.clone())) }))
    }

    /// The checked head and index of the container `pack` (open in `file`); `None` when it
    /// carries no items.
    fn pack_index(&self, pack: &ContentHash, file: &mut File) -> Result<Option<PackIndex>, StoreError> {
        if let Some(index) = lock(&self.indexes).get(pack) {
            return Ok(Some(Arc::clone(index)));
        }
        let budget: &ReadBudget = &crate::READ_BUDGET;
        let len = file.metadata().map_err(StoreError::storage("read a pack"))?.len();
        let head = read_head(pack, file, 0, len, budget)?;
        if !pack::has_items(&head) {
            return Ok(None);
        }
        let range = *head.entry_within(pack::INDEX_CHUNK, budget).map_err(|e| integrity_error(pack, e))?;
        let stored = read_range(file, range.offset, range.stored_len)
            .map_err(StoreError::storage("read a pack index"))?;
        let bytes = head.take_chunk(pack::INDEX_CHUNK, stored).map_err(|e| integrity_error(pack, e))?;
        let entries = pack::index(&head, &bytes).map_err(|e| integrity_error(pack, e))?;
        let index = Arc::new((head, entries));
        let mut kept = lock(&self.indexes);
        if kept.len() >= KEPT_INDEXES {
            kept.clear();
        }
        kept.insert(*pack, Arc::clone(&index));
        Ok(Some(index))
    }

    /// The path of the location index entry of `name`: its folder and its path.
    fn located_path(name: &ContentHash) -> (String, String) {
        let (dirs, file) = fanned(LOCATED, name);
        let path = format!("{}/{file}", dirs[0]);
        (dirs[0].clone(), path)
    }

    /// The pack that the location index names for `name`, when it names one.
    fn read_located(&self, name: &ContentHash) -> Option<ContentHash> {
        let (_, path) = Self::located_path(name);
        io_counts::timed(Op::Open, || self.root.read_to_string(path)).ok()?.trim().parse().ok()
    }

    /// Notes in the location index that `pack` holds `name`, with no flush (a help). An entry
    /// that names another pack stays, unless `replace` (it named a pack that does not hold it).
    /// A lookup mends the index and passes over a failure; a publication fails with it, so that
    /// within one boot a confirmed pack has its entries.
    fn write_located(&self, name: &ContentHash, pack: &ContentHash, replace: bool) -> Result<(), StoreError> {
        if self.read_only {
            return Ok(());
        }
        let failed = StoreError::storage("write the location index");
        let (dir, path) = Self::located_path(name);
        ensure_dir_untimed(&self.root, &dir)?;
        let text = format!("{}\n", pack.to_hex());
        if replace {
            let n = self.unique.fetch_add(1, Ordering::Relaxed);
            let temp = format!("{path}.{}-{n}", std::process::id());
            self.root.write(&temp, &text).map_err(StoreError::storage("write the location index"))?;
            if let Err(e) = self.root.rename(&temp, &self.root, &path) {
                let _ = self.root.remove_file(&temp);
                return Err(failed(e));
            }
            return Ok(());
        }
        match self.root.open_with(&path, OpenOptions::new().write(true).create_new(true)) {
            Ok(mut f) => f.write_all(text.as_bytes()).map_err(failed),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
            Err(e) => Err(failed(e)),
        }
    }

    /// The packs that hold `name` by the registry, read once by this handle.
    fn registered(&self, name: &ContentHash) -> Result<Vec<ContentHash>, StoreError> {
        let mut registry = lock(&self.registry);
        if registry.is_none() {
            *registry = Some(self.read_registry()?);
        }
        Ok(registry.as_ref().and_then(|r| r.get(name)).cloned().unwrap_or_default())
    }

    /// The items of every pack of the registry. A pack that is gone, carries no items, or fails
    /// its check is passed over (its items are found nowhere here). Entries that the location
    /// index lacks are written again.
    fn read_registry(&self) -> Result<HashMap<ContentHash, Vec<ContentHash>>, StoreError> {
        let mut out: HashMap<ContentHash, Vec<ContentHash>> = HashMap::new();
        let dir = match self.root.open_dir(PACKS) {
            Ok(d) => d,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(out),
            Err(e) => return Err(StoreError::storage("open the pack registry")(e)),
        };
        for entry in dir.entries().map_err(StoreError::storage("list the pack registry"))? {
            let entry = entry.map_err(StoreError::storage("list the pack registry"))?;
            let Some(pack) = entry.file_name().to_str().and_then(|n| n.parse::<ContentHash>().ok()) else {
                continue;
            };
            let mut file = match self.open_artifact(&pack) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(StoreError::storage("open a pack")(e)),
            };
            let index = match self.pack_index(&pack, &mut file) {
                Ok(Some(index)) => index,
                Ok(None) | Err(StoreError::Damaged { .. }) => continue,
                Err(e) => return Err(e),
            };
            for e in &index.1 {
                if self.damaged_location(&e.name, &pack)? {
                    continue;
                }
                let packs = out.entry(e.name).or_default();
                if packs.is_empty() && self.read_located(&e.name).is_none() {
                    let _ = self.write_located(&e.name, &pack, false);
                }
                packs.push(pack);
            }
        }
        Ok(out)
    }

    /// Whether a quarantine record marks the location of `name` in `pack` damaged.
    fn damaged_location(&self, name: &ContentHash, pack: &ContentHash) -> Result<bool, StoreError> {
        let mut damaged = lock(&self.damaged);
        if damaged.is_none() {
            *damaged = Some(self.read_damaged()?);
        }
        Ok(damaged.as_ref().is_some_and(|d| d.contains(&(*name, *pack))))
    }

    /// The damaged packed item locations that the quarantine records name.
    fn read_damaged(&self) -> Result<HashSet<(ContentHash, ContentHash)>, StoreError> {
        let mut out = HashSet::new();
        let dir = match self.root.open_dir(QUARANTINE) {
            Ok(d) => d,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(out),
            Err(e) => return Err(StoreError::storage("open the quarantine folder")(e)),
        };
        for entry in dir.entries().map_err(StoreError::storage("list the quarantine folder"))? {
            let entry = entry.map_err(StoreError::storage("list the quarantine folder"))?;
            // A record is one short line; moved artifacts are other files.
            if entry.metadata().map_or(true, |m| !m.is_file() || m.len() > 256) {
                continue;
            }
            let Ok(text) = dir.read_to_string(entry.file_name()) else { continue };
            let mut words = text.split_whitespace();
            if words.next() != Some(LOCATION_MARK) {
                continue;
            }
            if let (Some(Ok(item)), Some(Ok(pack))) =
                (words.next().map(str::parse), words.next().map(str::parse))
            {
                out.insert((item, pack));
            }
        }
        Ok(out)
    }

    /// Names a published container that carries items in the registry, durable before the
    /// container is confirmed, and notes its items in the location index.
    fn register(&self, pack: &ContentHash, entries: &[PackEntry]) -> Result<(), StoreError> {
        if ensure_dir(&self.root, PACKS)? {
            sync_parents(&self.root, PACKS)?;
        }
        let dir = self.root.open_dir(PACKS).map_err(StoreError::storage("open the pack registry"))?;
        match dir.open_with(pack.to_hex(), OpenOptions::new().write(true).create_new(true)) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(StoreError::storage("name a pack")(e)),
        }
        // Also when the name was there: its writer can have stopped before this flush.
        sync_dir(&dir).map_err(StoreError::storage("flush the pack registry"))?;
        for e in entries {
            self.write_located(&e.name, pack, false)?;
        }
        if let Some(registry) = lock(&self.registry).as_mut() {
            for e in entries {
                let packs = registry.entry(e.name).or_default();
                if !packs.contains(pack) {
                    packs.push(*pack);
                }
            }
        }
        Ok(())
    }

    /// The pack that holds `name` when it has no file of its own.
    fn holder(&self, name: &ContentHash) -> Result<Option<ContentHash>, StoreError> {
        Ok(self.place_raw(name)?.and_then(|p| p.packed).map(|(pack, _)| pack))
    }

    /// Checks an existing final name and makes it durable before it is used (rule 2: another
    /// writer can have published it and not yet flushed it).
    fn confirm_existing(&self, name: &ContentHash, mut file: File) -> Result<Put, StoreError> {
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(StoreError::storage("read an existing artifact"))?;
        match check_whole(name, &bytes) {
            Integrity::Valid(_) => {
                sync(&file).map_err(StoreError::storage("flush an existing artifact"))?;
                self.sync_chain(name)?;
                Ok(Put { name: *name, existed: true })
            }
            Integrity::Damaged(detail) => Err(StoreError::CorruptExisting { name: *name, detail }),
            Integrity::UnsupportedVersion(detail) => {
                Err(StoreError::UnsupportedVersion { name: *name, detail })
            }
        }
    }

    /// The confirmed damage at the location of `name` (host only, plans/fv/jobs.md §4.5 rule
    /// 5): `None` when the bytes there are valid or the name is absent. A read that fails is
    /// "not known" (a storage error), never damage; an unsupported version is its typed error.
    ///
    /// A packed item's location is its range in the pack; when the pack's own head or index
    /// fails its check, no range of it is trusted and the location is the whole pack.
    pub fn damage(&self, name: &ContentHash) -> Result<Option<Damage>, StoreError> {
        let mut place = match self.place_raw(name) {
            Ok(Some(place)) => place,
            Ok(None) => return Ok(None),
            Err(StoreError::Damaged { name: pack, detail }) if pack != *name => {
                let bytes = self.whole_file(&pack)?;
                let detail = format!("its pack {pack}: {detail}");
                return Ok(Some(Damage { detail, bytes: plain_hash(&bytes), len: bytes.len() as u64 }));
            }
            Err(e) => return Err(e),
        };
        let bytes = read_range(&mut place.file, place.base, place.len)
            .map_err(StoreError::storage("read an artifact"))?;
        match check_at(name, &place, &bytes) {
            Integrity::Valid(_) => Ok(None),
            Integrity::Damaged(detail) => {
                Ok(Some(Damage { detail, bytes: plain_hash(&bytes), len: bytes.len() as u64 }))
            }
            Integrity::UnsupportedVersion(detail) => {
                Err(StoreError::UnsupportedVersion { name: *name, detail })
            }
        }
    }

    /// Moves the damaged bytes of a quarantine record (`damaged`: their plain hash) from the
    /// location of `name` to `run/quarantine/<target>`, with no replacement, and makes both folders
    /// durable (host only; the record is durable before this call). Before the move, also on
    /// replay, it checks that the location still holds those bytes: a valid restoration or
    /// other bytes are never moved.
    ///
    /// A packed item's damaged range stays in its pack (the other items are read there): a
    /// one-line record `run/quarantine/<target>` marks that location damaged, and lookups pass
    /// over it. A pack whose own head or index is damaged moves whole.
    pub fn quarantine(
        &self,
        name: &ContentHash,
        damaged: &ContentHash,
        target: &str,
    ) -> Result<Quarantined, StoreError> {
        if target.is_empty() || target.contains(['/', '\\']) || target.starts_with('.') {
            return Err(StoreError::BadName(target.to_string()));
        }
        ensure_dir(&self.root, QUARANTINE)?;
        let quarantine =
            self.root.open_dir(QUARANTINE).map_err(StoreError::storage("open the quarantine folder"))?;
        let gone = || match quarantine.symlink_metadata(target) {
            Ok(_) => Ok(Quarantined::AlreadyMoved),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Quarantined::Gone),
            Err(e) => Err(StoreError::storage("check the quarantine folder")(e)),
        };
        let mut place = match self.place_raw(name) {
            Ok(Some(place)) => place,
            Ok(None) => return gone(),
            Err(StoreError::Damaged { name: pack, .. }) if pack != *name => {
                let bytes = self.whole_file(&pack)?;
                if plain_hash(&bytes) != *damaged {
                    return Ok(Quarantined::Other);
                }
                return self.move_to_quarantine(&pack, &quarantine, target);
            }
            Err(e) => return Err(e),
        };
        let bytes = read_range(&mut place.file, place.base, place.len)
            .map_err(StoreError::storage("read an artifact"))?;
        if plain_hash(&bytes) != *damaged {
            return Ok(match check_at(name, &place, &bytes) {
                Integrity::Valid(_) => Quarantined::Valid,
                _ => Quarantined::Other,
            });
        }
        let packed = place.packed.map(|(pack, _)| pack);
        drop(place.file);
        let Some(pack) = packed else { return self.move_to_quarantine(name, &quarantine, target) };
        let record = format!("{LOCATION_MARK} {} {}\n", name.to_hex(), pack.to_hex());
        let mut file = match quarantine.open_with(target, OpenOptions::new().write(true).create_new(true)) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(StoreError::Storage {
                    op: "quarantine an artifact",
                    source: io::Error::other(format!("the quarantine name {target} is taken")),
                });
            }
            Err(e) => return Err(StoreError::storage("quarantine an artifact")(e)),
        };
        file.write_all(record.as_bytes()).map_err(StoreError::storage("quarantine an artifact"))?;
        sync(&file).map_err(StoreError::storage("flush a quarantine record"))?;
        sync_dir(&quarantine).map_err(StoreError::storage("flush the quarantine folder"))?;
        if let Some(set) = lock(&self.damaged).as_mut() {
            set.insert((*name, pack));
        }
        if self.read_located(name) == Some(pack) {
            let _ = self.root.remove_file(Self::located_path(name).1);
        }
        Ok(Quarantined::Moved)
    }

    /// The whole file of `name`.
    fn whole_file(&self, name: &ContentHash) -> Result<Vec<u8>, StoreError> {
        let mut file = self.open_artifact(name).map_err(StoreError::storage("open an artifact"))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(StoreError::storage("read an artifact"))?;
        Ok(bytes)
    }

    /// Moves the file of `name` to `run/quarantine/<target>` with no replacement and flushes
    /// both folders.
    fn move_to_quarantine(
        &self,
        name: &ContentHash,
        quarantine: &Dir,
        target: &str,
    ) -> Result<Quarantined, StoreError> {
        // Workers only create names, and this one exists: nobody can change the bytes between
        // the check and the move.
        lock(&self.indexes).remove(name);
        let (dirs, file_name) = location(name);
        let folder = self.root.open_dir(&dirs[0]).map_err(StoreError::storage("open a store folder"))?;
        match publish_no_replace(&folder, &file_name, quarantine, target) {
            Ok(()) => {}
            Err(PublishError::Exists) => {
                return Err(StoreError::Storage {
                    op: "quarantine an artifact",
                    source: io::Error::other(format!("the quarantine name {target} is taken")),
                });
            }
            Err(PublishError::Unsupported) => return Err(StoreError::Unsupported),
            Err(PublishError::Io(e)) => return Err(StoreError::storage("quarantine an artifact")(e)),
        }
        sync_dir(quarantine).map_err(StoreError::storage("flush the quarantine folder"))?;
        sync_dir(&folder).map_err(StoreError::storage("flush a store folder"))?;
        Ok(Quarantined::Moved)
    }

    /// The length of the stored file of `name`; `None` when it is absent (a packed item has no
    /// file: its pack is removed as a whole).
    pub fn size(&self, name: &ContentHash) -> Result<Option<u64>, StoreError> {
        let (dirs, file) = location(name);
        match self.root.symlink_metadata(format!("{}/{file}", dirs[0])) {
            Ok(m) => Ok(Some(m.len())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(StoreError::storage("read the size of an artifact")(e)),
        }
    }

    /// Removes the stored file of `name` (host only, in a clean-up batch whose record is
    /// durable: plans/fv/jobs.md §4.5 "Lifetime and clean-up"); gives its length, or `None` when
    /// it was absent. The removal is not flushed: a removal that a crash undoes leaves an
    /// unreferenced artifact for the next clean-up, never a missing referenced one.
    ///
    /// A pack takes its registry name and the location entries that name it with it.
    pub fn remove(&self, name: &ContentHash) -> Result<Option<u64>, StoreError> {
        let Some(len) = self.size(name)? else { return Ok(None) };
        // Read before the removal: a pack whose index does not read leaves stale entries, which
        // lookups pass over.
        let items = match self.open_artifact(name) {
            Ok(mut file) => self.pack_index(name, &mut file).ok().flatten(),
            Err(_) => None,
        };
        let (dirs, file) = location(name);
        match self.root.remove_file(format!("{}/{file}", dirs[0])) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StoreError::storage("remove an artifact")(e)),
        }
        if let Some(index) = items {
            lock(&self.indexes).remove(name);
            let _ = self.root.remove_file(format!("{PACKS}/{}", name.to_hex()));
            let mut registry = lock(&self.registry);
            for e in &index.1 {
                if self.read_located(&e.name) == Some(*name) {
                    let _ = self.root.remove_file(Self::located_path(&e.name).1);
                }
                if let Some(packs) = registry.as_mut().and_then(|r| r.get_mut(&e.name)) {
                    packs.retain(|p| p != name);
                }
            }
        }
        Ok(Some(len))
    }

    /// The artifacts whose bytes `name` needs: the targets of its `needs bytes` references (a
    /// provenance reference keeps nothing), read from the reference list of a container; none
    /// for a plain artifact. An error when the list cannot be read: absent, damaged, or of an
    /// unsupported version. A container with no reference list names nothing (plans/fv/
    /// platform.md §3.4: every artifact that refers to others lists its references).
    ///
    /// A packed item with no file of its own also needs the pack that holds it: its bytes are
    /// there, so a mark that keeps the item keeps the pack.
    pub fn needs(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Vec<ContentHash>, StoreError> {
        let mut targets = self.references_needed(name, budget)?;
        if let Some(pack) = self.holder(name)? {
            targets.push(pack);
        }
        Ok(targets)
    }

    /// The `needs bytes` targets of the reference list of `name` ([`Self::needs`]).
    fn references_needed(
        &self,
        name: &ContentHash,
        budget: &ReadBudget,
    ) -> Result<Vec<ContentHash>, StoreError> {
        let head = match self.head(name, budget) {
            Ok(head) => head,
            Err(StoreError::Damaged { .. } | StoreError::NotAContainer(_)) => {
                // Not a container of this name: a plain artifact has no references.
                return match self.check(name)? {
                    Existence::Present(NameRule::Plain) => Ok(Vec::new()),
                    Existence::Present(NameRule::Container) => Err(StoreError::Damaged {
                        name: *name,
                        detail: "its container head does not read".into(),
                    }),
                    Existence::Absent => Err(StoreError::Absent(*name)),
                    Existence::Damaged(detail) => Err(StoreError::Damaged { name: *name, detail }),
                    Existence::NotKnown(detail) => {
                        Err(StoreError::Storage { op: "check an artifact", source: io::Error::other(detail) })
                    }
                };
            }
            Err(e) => return Err(e),
        };
        let Some(entry) = head.entry(REFERENCES_CHUNK) else { return Ok(Vec::new()) };
        let count = entry.element_count;
        let bytes = self.chunk(name, &head, REFERENCES_CHUNK, budget)?;
        let references = decode_references(&bytes, count).map_err(|e| integrity_error(name, e))?;
        Ok(references.into_iter().filter(|r| r.kind == ReferenceKind::NeedsBytes).map(|r| r.target).collect())
    }

    fn temp_name(&self, scope: &TempScope) -> String {
        let n = self.unique.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        format!("{}-{}-{n}-{nanos}", scope.attempt(), std::process::id())
    }

    /// Creates a new temporary file of `scope` (rule 2: a unique name under `run/tmp/<node>/`).
    fn create_temp(&self, scope: &TempScope) -> Result<(Dir, String, File), StoreError> {
        let tmp_path = format!("{TMP}/{}", scope.node());
        ensure_dir(&self.root, &tmp_path)?;
        let tmp_dir =
            self.root.open_dir(&tmp_path).map_err(StoreError::storage("open the temporary folder"))?;
        let tmp_name = self.temp_name(scope);
        let file = io_counts::timed(Op::Create, || {
            tmp_dir.open_with(&tmp_name, OpenOptions::new().write(true).create_new(true))
        })
        .map_err(StoreError::storage("create a temporary file"))?;
        Ok((tmp_dir, tmp_name, file))
    }

    /// Flushes a written temporary file, checks its length, and flushes its folder.
    fn seal_temp(tmp_dir: &Dir, file: &File, expected: u64) -> Result<(), StoreError> {
        sync(file).map_err(StoreError::storage("flush a temporary file"))?;
        let len = file.metadata().map_err(StoreError::storage("check a temporary file"))?.len();
        if len != expected {
            return Err(StoreError::Storage {
                op: "check a temporary file",
                source: io::Error::other(format!("{len} bytes written, {expected} expected")),
            });
        }
        sync_dir(tmp_dir).map_err(StoreError::storage("flush the temporary folder"))
    }

    /// Writes the temporary file, checks its length, and flushes it and its folder.
    fn write_temp(&self, scope: &TempScope, bytes: &[u8]) -> Result<(Dir, String), StoreError> {
        let (tmp_dir, tmp_name, mut file) = self.create_temp(scope)?;
        io_counts::timed(Op::Write, || file.write_all(bytes))
            .map_err(StoreError::storage("write a temporary file"))?;
        Self::seal_temp(&tmp_dir, &file, bytes.len() as u64)?;
        Ok((tmp_dir, tmp_name))
    }

    /// Publishes a sealed temporary file under `name` with no replacement, and flushes the final
    /// folder chain; an existing final name is checked (`confirm`) and the temporary file
    /// removed.
    fn publish_temp(
        &self,
        tmp_dir: &Dir,
        tmp_name: &str,
        name: &ContentHash,
        confirm: impl FnOnce(&Self, File) -> Result<Put, StoreError>,
    ) -> Result<Put, StoreError> {
        let (dirs, file) = location(name);
        self.ensure_folders(&dirs)?;
        let final_dir = self.root.open_dir(&dirs[0]).map_err(StoreError::storage("open the final folder"))?;
        match publish_no_replace(tmp_dir, tmp_name, &final_dir, &file) {
            Ok(()) => {
                self.sync_chain(name)?;
                Ok(Put { name: *name, existed: false })
            }
            Err(PublishError::Exists) => {
                // A worker removes its own temporary file (rule 9); a failed removal leaves it
                // to the clean-up of tmp/.
                let _ = tmp_dir.remove_file(tmp_name);
                let existing = self.open_artifact(name).map_err(StoreError::storage("open an artifact"))?;
                confirm(self, existing)
            }
            Err(PublishError::Unsupported) => {
                let _ = tmp_dir.remove_file(tmp_name);
                Err(StoreError::Unsupported)
            }
            Err(PublishError::Io(e)) => Err(StoreError::storage("publish an artifact")(e)),
        }
    }

    /// Seals the temporary file `file` of a writer, of `len` bytes, and publishes it under `name`; a
    /// name that exists is checked (`confirm`). Nothing is published from a file that fails: it is
    /// removed, and a failed removal leaves it to the clean-up of tmp/.
    fn publish_written(
        &self,
        tmp_dir: &Dir,
        tmp_name: &str,
        file: File,
        len: u64,
        name: &ContentHash,
        confirm: impl Fn(&Self, File) -> Result<Put, StoreError>,
    ) -> Result<Put, StoreError> {
        let result = (|| {
            Self::seal_temp(tmp_dir, &file, len)?;
            drop(file);
            match self.open_artifact(name) {
                Ok(existing) => {
                    let _ = tmp_dir.remove_file(tmp_name);
                    return confirm(self, existing);
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(StoreError::storage("open an artifact")(e)),
            }
            self.publish_temp(tmp_dir, tmp_name, name, &confirm)
        })();
        if result.is_err() {
            let _ = tmp_dir.remove_file(tmp_name);
        }
        result
    }

    /// [`Self::confirm_existing`] of a plain artifact of any size: its bytes are hashed in
    /// bounded parts, never held whole.
    fn confirm_existing_plain(&self, name: &ContentHash, file: File) -> Result<Put, StoreError> {
        match self.read_parts(name, &mut |_| Ok(())) {
            Ok(_) => {}
            Err(StoreError::Damaged { name, detail }) => {
                return Err(StoreError::CorruptExisting { name, detail });
            }
            Err(e) => return Err(e),
        }
        sync(&file).map_err(StoreError::storage("flush an existing artifact"))?;
        self.sync_chain(name)?;
        Ok(Put { name: *name, existed: true })
    }

    /// [`ArtifactStore::head`] without its timing.
    fn head_untimed(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Head, StoreError> {
        self.head_and_place(name, budget).map(|(head, _)| head)
    }

    /// The checked head of the container `name` and its place, open.
    fn head_and_place(&self, name: &ContentHash, budget: &ReadBudget) -> Result<(Head, Place), StoreError> {
        let Some(mut place) = self.place(name)? else { return Err(StoreError::Absent(*name)) };
        let head = read_head(name, &mut place.file, place.base, place.len, budget)?;
        if let Some((_, entry)) = &place.packed {
            pack::check_item_head(entry, &head).map_err(|e| integrity_error(name, e))?;
        }
        Ok((head, place))
    }

    /// The place of `name` for a read of chunks by its checked head: its length must be the
    /// head's.
    fn place_of_head(&self, name: &ContentHash, head: &Head) -> Result<Place, StoreError> {
        let Some(place) = self.place(name)? else { return Err(StoreError::Absent(*name)) };
        if place.len != head.total_len() {
            return Err(StoreError::Damaged { name: *name, detail: "the file length changed".into() });
        }
        Ok(place)
    }

    /// The stored bytes of one chunk, read and not yet checked ([`ArtifactStore::chunk`]
    /// checks them, outside its read time).
    fn chunk_untimed(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
    ) -> Result<Vec<u8>, StoreError> {
        let entry = *head.entry_within(id, budget).map_err(|e| integrity_error(name, e))?;
        let mut place = self.place_of_head(name, head)?;
        read_range(&mut place.file, place.base + entry.offset, entry.stored_len)
            .map_err(StoreError::storage("read a chunk"))
    }
}

/// The runs of `entries` (by position) that one read takes each: chunks asked one after the other
/// whose bytes lie one after the other in the file, at most [`READ_GAP`] apart, up to `most` bytes
/// a run (a longer chunk is a run of its own).
fn read_runs(entries: &[ChunkEntry], most: u64) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut start, mut end) = (0, 0);
    for (k, e) in entries.iter().enumerate() {
        let last = e.offset.saturating_add(e.stored_len);
        match runs.last_mut() {
            Some(run) if e.offset >= end && e.offset - end <= READ_GAP && last - start <= most => {
                run.end = k + 1;
            }
            _ => {
                start = e.offset;
                runs.push(k..k + 1);
            }
        }
        end = last;
    }
    runs
}

/// Reads the chunks `ids` of the container `name` at `place`, whose checked head is `head`, each
/// checked. Chunks near each other in the file come with one read ([`read_runs`]): the tiles of a
/// depth map's window are hundreds of chunks of ~14 KB side by side, and one read each costs a
/// disk access each once the system has dropped the file from its cache (pxc-wzx3).
fn read_chunks(
    name: &ContentHash,
    head: &Head,
    place: &mut Place,
    ids: &[u32],
    budget: &ReadBudget,
) -> Result<Vec<Vec<u8>>, StoreError> {
    let entries: Vec<_> = ids
        .iter()
        .map(|id| head.entry_within(*id, budget).copied().map_err(|e| integrity_error(name, e)))
        .collect::<Result<_, _>>()?;
    let (file, base) = (&mut place.file, place.base);
    let cut_short = |e: io::Error| match e.kind() {
        io::ErrorKind::UnexpectedEof => {
            StoreError::Damaged { name: *name, detail: "a chunk is cut short".into() }
        }
        _ => StoreError::storage("read a chunk")(e),
    };
    let mut out = Vec::with_capacity(entries.len());
    let mut buffer = Vec::new();
    for run in read_runs(&entries, READ_RUN.min(budget.bytes)) {
        let (ids, entries) = (&ids[run.clone()], &entries[run]);
        let ([first, ..], [.., last]) = (entries, entries) else { continue };
        if let [id] = ids {
            // The chunk's own buffer goes on to the caller.
            let stored =
                io_counts::timed(Op::Read, || read_range(file, base + first.offset, first.stored_len))
                    .map_err(cut_short)?;
            out.push(head.take_chunk(*id, stored).map_err(|err| integrity_error(name, err))?);
            continue;
        }
        let len = usize::try_from(last.offset + last.stored_len - first.offset).unwrap_or(usize::MAX);
        if buffer.len() < len {
            buffer.resize(len, 0);
        }
        let bytes = &mut buffer[..len];
        io_counts::timed(Op::Read, || {
            file.seek(SeekFrom::Start(base + first.offset))?;
            file.read_exact(bytes)
        })
        .map_err(cut_short)?;
        for (id, e) in ids.iter().zip(entries) {
            // Within the run's bytes: a run's length is at most READ_RUN.
            let at = (e.offset - first.offset) as usize;
            let stored = &bytes[at..at + e.stored_len as usize];
            out.push(head.check_chunk(*id, stored).map_err(|err| integrity_error(name, err))?.into_owned());
        }
    }
    Ok(out)
}

/// A container of a [`LocalFolder`] open for ranged reads: its file stays open from the read of
/// the head to the last chunk read ([`ArtifactStore::open_container`]).
struct OpenContainer {
    name: ContentHash,
    head: Head,
    place: Place,
}

impl ContainerRead for OpenContainer {
    fn head(&self) -> &Head {
        &self.head
    }

    fn chunks(&mut self, ids: &[u32], budget: &ReadBudget) -> Result<Vec<Vec<u8>>, StoreError> {
        read_chunks(&self.name, &self.head, &mut self.place, ids, budget)
    }

    fn stored(&mut self, id: u32, budget: &ReadBudget) -> Result<StoredChunk, StoreError> {
        let entry = *self.head.entry_within(id, budget).map_err(|e| integrity_error(&self.name, e))?;
        let (file, at) = (&mut self.place.file, self.place.base + entry.offset);
        let bytes = io_counts::timed(Op::Read, || read_range(file, at, entry.stored_len))
            .map_err(StoreError::storage("read a chunk"))?;
        self.head.stored_chunk(id, bytes).map_err(|e| integrity_error(&self.name, e))
    }
}

/// Reads and checks the header and table of the container `name` whose bytes are the `len`
/// bytes at `base` of `file` (its own file, or its range in a pack).
fn read_head(
    name: &ContentHash,
    file: &mut File,
    base: u64,
    len: u64,
    budget: &ReadBudget,
) -> Result<Head, StoreError> {
    let mut prefix = vec![0u8; HEADER_LEN];
    if len < HEADER_LEN as u64 {
        return Err(StoreError::Damaged { name: *name, detail: "shorter than a container header".into() });
    }
    file.seek(SeekFrom::Start(base)).map_err(StoreError::storage("read a container header"))?;
    file.read_exact(&mut prefix).map_err(StoreError::storage("read a container header"))?;
    let head_len = Head::header_and_table_len(&prefix).map_err(|e| integrity_error(name, e))?;
    if head_len - HEADER_LEN as u64 > budget.bytes {
        return Err(StoreError::OverBudget { needed: head_len - HEADER_LEN as u64, budget: budget.bytes });
    }
    if head_len > len {
        return Err(StoreError::Damaged { name: *name, detail: "the table is cut short".into() });
    }
    prefix.resize(usize::try_from(head_len).unwrap_or(HEADER_LEN), 0);
    file.read_exact(prefix.get_mut(HEADER_LEN..).unwrap_or_default())
        .map_err(StoreError::storage("read a container table"))?;
    Head::parse(&prefix, len, Some(name), budget).map_err(|e| integrity_error(name, e))
}

/// Checks every chunk of a container that is to be published and, when it carries items, its
/// index and each item against its name; gives the items for [`LocalFolder::register`].
fn check_for_put(c: &Container<'_>) -> Result<Option<Vec<PackEntry>>, StoreError> {
    let refused = |e: ReadError| StoreError::NotAContainer(e.to_string());
    c.check_all_chunks().map_err(refused)?;
    if !pack::has_items(c.head()) {
        return Ok(None);
    }
    let budget = ReadBudget::unlimited();
    let entries =
        pack::index(c.head(), &c.chunk(pack::INDEX_CHUNK, &budget).map_err(refused)?).map_err(refused)?;
    for e in &entries {
        let bytes = c.chunk(e.chunk, &budget).map_err(refused)?;
        if let Integrity::Damaged(d) | Integrity::UnsupportedVersion(d) = pack::check_item(e, &bytes) {
            return Err(StoreError::NotAContainer(format!("packed item {}: {d}", e.name)));
        }
    }
    Ok(Some(entries))
}

/// The buffer of a [`LocalWriter`]: writes of block groups pass it whole.
const WRITE_BUFFER: usize = 1 << 20;

/// The [`PlainWriter`] of a [`LocalFolder`].
struct LocalWriter<'a> {
    store: &'a LocalFolder,
    tmp_dir: Dir,
    tmp_name: String,
    /// `None` once finished.
    file: Option<io::BufWriter<File>>,
    hasher: PlainHasher,
    len: u64,
}

impl Write for LocalWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let file = self.file.as_mut().ok_or_else(|| io::Error::other("the writer is finished"))?;
        // Only a write that reaches the file is timed: one that fits the buffer is a copy.
        let n = if buf.len() > file.capacity() - file.buffer().len() {
            io_counts::timed(Op::Write, || file.write(buf))?
        } else {
            file.write(buf)?
        };
        self.hasher.update(buf.get(..n).unwrap_or_default());
        self.len += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.as_mut().map_or(Ok(()), Write::flush)
    }
}

impl PlainWriter for LocalWriter<'_> {
    fn written(&self) -> u64 {
        self.len
    }

    fn finish(mut self: Box<Self>) -> Result<Put, StoreError> {
        let buffered = self.file.take().ok_or_else(|| StoreError::Storage {
            op: "finish a writer",
            source: io::Error::other("the writer is finished"),
        })?;
        let file = io_counts::timed(Op::Write, || buffered.into_inner())
            .map_err(|e| StoreError::storage("write a temporary file")(e.into_error()))?;
        let name = self.hasher.finish();
        self.store.publish_written(&self.tmp_dir, &self.tmp_name, file, self.len, &name, |s, f| {
            s.confirm_existing_plain(&name, f)
        })
    }
}

impl Drop for LocalWriter<'_> {
    /// A writer dropped before `finish` publishes nothing and removes its temporary file.
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = self.tmp_dir.remove_file(&self.tmp_name);
        }
    }
}

/// The [`ContainerWrite`] of a [`LocalFolder`]: the chunks go to their places in the temporary
/// file, after the room of the header and table, which are written last.
struct LocalContainer<'a> {
    store: &'a LocalFolder,
    tmp_dir: Dir,
    tmp_name: String,
    /// `None` once finished.
    file: Option<File>,
    coder: ChunkCoder,
    head: Option<HeadWriter>,
    /// The bytes written: the start of the zero bytes before the next chunk.
    end: u64,
}

impl LocalContainer<'_> {
    fn finished() -> StoreError {
        let source = io::Error::other("the writer is finished, or a chunk of it failed");
        StoreError::Storage { op: "write a container", source }
    }
}

impl ContainerWrite for LocalContainer<'_> {
    fn coder(&self) -> ChunkCoder {
        self.coder
    }

    fn stored(&mut self, chunk: StoredChunk) -> Result<(), StoreError> {
        // The head comes back once the chunk is written: a writer that failed publishes nothing.
        let (Some(file), Some(mut head)) = (&mut self.file, self.head.take()) else {
            return Err(Self::finished());
        };
        if chunk.id() == pack::INDEX_CHUNK {
            // Its items would not be in the registry ([`LocalFolder::register`]).
            return Err(StoreError::NotAContainer("a container with packed items is put whole".into()));
        }
        chunk.check().map_err(|e| StoreError::NotAContainer(e.to_string()))?;
        let at = head.place(&chunk).map_err(|e| StoreError::NotAContainer(e.to_string()))?;
        // The first gap is the room of the header and table.
        let gap = vec![0u8; usize::try_from(at - self.end).unwrap_or(0)];
        io_counts::timed(Op::Write, || file.write_all(&gap).and_then(|()| file.write_all(chunk.bytes())))
            .map_err(StoreError::storage("write a temporary file"))?;
        self.end = at + chunk.bytes().len() as u64;
        self.head = Some(head);
        Ok(())
    }

    fn finish(mut self: Box<Self>) -> Result<Put, StoreError> {
        let head = self.head.take().ok_or_else(Self::finished)?;
        let (name, start, len) = head.finish().map_err(|e| StoreError::NotAContainer(e.to_string()))?;
        if let Some(file) = &mut self.file {
            io_counts::timed(Op::Write, || {
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&start)
            })
            .map_err(StoreError::storage("write a temporary file"))?;
        }
        // An error above leaves the file to the drop.
        let file = self.file.take().ok_or_else(Self::finished)?;
        self.store.publish_written(&self.tmp_dir, &self.tmp_name, file, len, &name, |s, f| {
            s.confirm_existing(&name, f)
        })
    }
}

impl Drop for LocalContainer<'_> {
    /// A writer dropped before `finish` publishes nothing and removes its temporary file.
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = self.tmp_dir.remove_file(&self.tmp_name);
        }
    }
}

impl ArtifactStore for LocalFolder {
    fn put(&self, scope: &TempScope, bytes: &[u8], rule: NameRule) -> Result<Put, StoreError> {
        let not_a_container =
            |e: parallaxcraft_artifact::container::ReadError| StoreError::NotAContainer(e.to_string());
        let (name, container) = match rule {
            NameRule::Plain => (plain_hash(bytes), None),
            NameRule::Container => {
                let c = Container::parse(bytes, None, &ReadBudget::unlimited()).map_err(not_a_container)?;
                (c.name(), Some(c))
            }
        };
        let existing = match self.open_artifact(&name) {
            Ok(existing) => Some(existing),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(StoreError::storage("open an artifact")(e)),
        };
        // A container that carries items is named in the registry once it is durable, before
        // it is confirmed.
        let registered = |put: Put, items: Option<Vec<PackEntry>>| -> Result<Put, StoreError> {
            if let Some(items) = items {
                self.register(&name, &items)?;
            }
            Ok(put)
        };
        if let Some(existing) = existing {
            let items = container.as_ref().map_or(Ok(None), check_for_put)?;
            return registered(self.confirm_existing(&name, existing)?, items);
        }
        if container.is_none() || bytes.len() < OVERLAPPED_PUT {
            let items = container.as_ref().map_or(Ok(None), check_for_put)?;
            let (tmp_dir, tmp_name) = self.write_temp(scope, bytes)?;
            let put = self.publish_temp(&tmp_dir, &tmp_name, &name, |s, f| s.confirm_existing(&name, f))?;
            return registered(put, items);
        }
        // The chunks of a large container are checked while its temporary file is written and
        // flushed (pxc-aroh): the check on the caller's threads, the write on one of its own.
        // Nothing is published before both are done, and a container that fails its check is
        // never published.
        let (checked, written) = std::thread::scope(|s| {
            let write = s.spawn(|| self.write_temp(scope, bytes));
            let checked = container.as_ref().map_or(Ok(None), check_for_put);
            let written = write.join().unwrap_or_else(|_| {
                Err(StoreError::Storage {
                    op: "write a temporary file",
                    source: io::Error::other("the writing thread stopped"),
                })
            });
            (checked, written)
        });
        let items = match checked {
            Ok(items) => items,
            Err(e) => {
                if let Ok((tmp_dir, tmp_name)) = written {
                    let _ = tmp_dir.remove_file(&tmp_name);
                }
                return Err(e);
            }
        };
        let (tmp_dir, tmp_name) = written?;
        let put = self.publish_temp(&tmp_dir, &tmp_name, &name, |s, f| s.confirm_existing(&name, f))?;
        registered(put, items)
    }

    fn writer<'a>(&'a self, scope: &TempScope) -> Result<Box<dyn PlainWriter + 'a>, StoreError> {
        let (tmp_dir, tmp_name, file) = self.create_temp(scope)?;
        Ok(Box::new(LocalWriter {
            store: self,
            tmp_dir,
            tmp_name,
            file: Some(io::BufWriter::with_capacity(WRITE_BUFFER, file)),
            hasher: PlainHasher::new(),
            len: 0,
        }))
    }

    fn create_container<'a>(
        &'a self,
        scope: &TempScope,
        outline: Outline,
    ) -> Result<Box<dyn ContainerWrite + 'a>, StoreError> {
        let (references, coder, head) =
            outline.start().map_err(|e| StoreError::NotAContainer(e.to_string()))?;
        let (tmp_dir, tmp_name, file) = self.create_temp(scope)?;
        let mut writer = LocalContainer {
            store: self,
            tmp_dir,
            tmp_name,
            file: Some(file),
            coder,
            head: Some(head),
            end: 0,
        };
        writer.stored(references)?;
        Ok(Box::new(writer))
    }

    fn get(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Vec<u8>, StoreError> {
        let (bytes, place) = io_counts::timed(Op::Read, || {
            let Some(mut place) = self.place(name)? else { return Err(StoreError::Absent(*name)) };
            if place.len > budget.bytes {
                return Err(StoreError::OverBudget { needed: place.len, budget: budget.bytes });
            }
            let bytes = read_range(&mut place.file, place.base, place.len)
                .map_err(StoreError::storage("read an artifact"))?;
            Ok((bytes, place))
        })?;
        match check_at(name, &place, &bytes) {
            Integrity::Valid(_) => Ok(bytes),
            Integrity::Damaged(detail) => Err(StoreError::Damaged { name: *name, detail }),
            Integrity::UnsupportedVersion(detail) => {
                Err(StoreError::UnsupportedVersion { name: *name, detail })
            }
        }
    }

    fn read_parts(
        &self,
        name: &ContentHash,
        part: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<u64, StoreError> {
        let Some(mut place) = io_counts::timed(Op::Read, || self.place(name))? else {
            return Err(StoreError::Absent(*name));
        };
        if place.packed.as_ref().is_some_and(|(_, e)| e.kind.is_some()) {
            let detail = "a container, not a plain artifact".into();
            return Err(StoreError::Damaged { name: *name, detail });
        }
        let (hash, total) = stream(&mut place.file, place.base, place.len, part)?;
        if hash != *name {
            let detail = "the bytes do not hash to their name".into();
            return Err(StoreError::Damaged { name: *name, detail });
        }
        Ok(total)
    }

    fn chunk_parts(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
        part: &mut dyn FnMut(&[u8]) -> io::Result<()>,
    ) -> Result<u64, StoreError> {
        let Some(entry) = head.entry(id).copied().filter(|e| e.codec == Codec::None) else {
            // A coded chunk is one block: unpacked whole, within the budget.
            let bytes = self.chunk(name, head, id, budget)?;
            part(&bytes).map_err(StoreError::storage("use a part of a chunk"))?;
            return Ok(bytes.len() as u64);
        };
        let mut place = io_counts::timed(Op::Read, || self.place_of_head(name, head))?;
        let (hash, total) = stream(&mut place.file, place.base + entry.offset, entry.stored_len, part)?;
        if hash != entry.hash {
            return Err(integrity_error(name, ReadError::ChunkDamaged(id)));
        }
        Ok(total)
    }

    fn head(&self, name: &ContentHash, budget: &ReadBudget) -> Result<Head, StoreError> {
        io_counts::timed(Op::Read, || self.head_untimed(name, budget))
    }

    fn chunk(
        &self,
        name: &ContentHash,
        head: &Head,
        id: u32,
        budget: &ReadBudget,
    ) -> Result<Vec<u8>, StoreError> {
        let stored = io_counts::timed(Op::Read, || self.chunk_untimed(name, head, id, budget))?;
        head.take_chunk(id, stored).map_err(|e| integrity_error(name, e))
    }

    /// One open of the file for all the chunks ([`read_chunks`]).
    fn chunks(
        &self,
        name: &ContentHash,
        head: &Head,
        ids: &[u32],
        budget: &ReadBudget,
    ) -> Result<Vec<Vec<u8>>, StoreError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut place = io_counts::timed(Op::Read, || self.place_of_head(name, head))?;
        read_chunks(name, head, &mut place, ids, budget)
    }

    /// One open of the file for the head and every chunk read after it.
    fn open_container<'a>(
        &'a self,
        name: &ContentHash,
        budget: &ReadBudget,
    ) -> Result<Box<dyn ContainerRead + 'a>, StoreError> {
        let (head, place) = io_counts::timed(Op::Read, || self.head_and_place(name, budget))?;
        Ok(Box::new(OpenContainer { name: *name, head, place }))
    }

    fn check(&self, name: &ContentHash) -> Result<Existence, StoreError> {
        let read = io_counts::timed(Op::Read, || -> Result<(Vec<u8>, Place), Existence> {
            let mut place = match self.place(name) {
                Ok(Some(p)) => p,
                Ok(None) => return Err(Existence::Absent),
                Err(StoreError::Damaged { detail, .. }) => return Err(Existence::Damaged(detail)),
                Err(e) => return Err(Existence::NotKnown(e.to_string())),
            };
            let bytes = read_range(&mut place.file, place.base, place.len)
                .map_err(|e| Existence::NotKnown(e.to_string()))?;
            Ok((bytes, place))
        });
        let (bytes, place) = match read {
            Ok(b) => b,
            Err(existence) => return Ok(existence),
        };
        match check_at(name, &place, &bytes) {
            Integrity::Valid(rule) => Ok(Existence::Present(rule)),
            Integrity::Damaged(detail) => Ok(Existence::Damaged(detail)),
            Integrity::UnsupportedVersion(detail) => {
                Err(StoreError::UnsupportedVersion { name: *name, detail })
            }
        }
    }

    fn list(&self) -> Result<Vec<ContentHash>, StoreError> {
        let two_hex =
            |s: &str| s.len() == 2 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        let mut out = Vec::new();
        let names = |dir: &Dir| -> Result<Vec<String>, StoreError> {
            let mut v = Vec::new();
            for entry in dir.entries().map_err(StoreError::storage("list the store"))? {
                let entry = entry.map_err(StoreError::storage("list the store"))?;
                if let Ok(n) = entry.file_name().into_string() {
                    v.push(n);
                }
            }
            Ok(v)
        };
        let artifacts = self.root.open_dir(ARTIFACTS).map_err(StoreError::storage("open the store"))?;
        for a in names(&artifacts)?.into_iter().filter(|a| two_hex(a)) {
            let da = artifacts.open_dir(&a).map_err(StoreError::storage("list the store"))?;
            for b in names(&da)?.into_iter().filter(|b| two_hex(b)) {
                let db = da.open_dir(&b).map_err(StoreError::storage("list the store"))?;
                for f in names(&db)? {
                    if let Ok(h) = f.parse::<ContentHash>()
                        && f.starts_with(&format!("{a}{b}"))
                    {
                        out.push(h);
                    }
                }
            }
        }
        out.sort();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles side by side in the file come with one read, not one read each (pxc-wzx3: C8 at
    /// 20 MB/s from the disk); a wide gap, a step back and a full run each start a new one.
    #[test]
    fn near_chunks_come_with_one_read() {
        let entry = |(offset, stored_len): (u64, u64)| ChunkEntry {
            id: 1,
            codec: parallaxcraft_artifact::container::Codec::None,
            element_count: 1,
            offset,
            stored_len,
            unpacked_len: stored_len,
            hash: plain_hash(b""),
        };
        let runs = |chunks: &[(u64, u64)], most| {
            read_runs(&chunks.iter().copied().map(entry).collect::<Vec<_>>(), most)
        };
        let tiles: Vec<(u64, u64)> = (0..100).map(|k| (1000 + k * 14_000, 14_000)).collect();
        assert_eq!(runs(&tiles, READ_RUN), vec![0..100; 1]);
        assert_eq!(runs(&tiles, 700_000), [0..50, 50..100]);
        assert_eq!(runs(&[(0, 10), (10 + READ_GAP, 10), (21 + 2 * READ_GAP, 10)], READ_RUN), [0..2, 2..3]);
        assert_eq!(runs(&[(100, 10), (50, 10), (60, 10)], READ_RUN), [0..1, 1..3]);
        assert_eq!(runs(&[(0, 2 * READ_RUN), (2 * READ_RUN, 10)], READ_RUN), [0..1, 1..2]);
    }
}
