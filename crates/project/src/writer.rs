//! Written-once files and sequenced records in one project folder.

use std::collections::{BTreeSet, VecDeque};
use std::io::{self, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cap_std::fs::{Dir, OpenOptions};
use craft_atomic_publish::{PublishError, publish_no_replace, sync, sync_dir};
use serde::Serialize;

use crate::ProjectError;
use crate::layout::{MARKS, Stream, TMP, record_file_name};
use crate::record;

/// The outcome of a written-once file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Written {
    /// The file was published and is durable.
    Published,
    /// The final name existed with the same bytes; it is now durable.
    AlreadyThere,
}

/// Writes in one folder handle: every file is published whole with no replacement and made
/// durable with its folder chain.
#[derive(Debug)]
pub(crate) struct Writer {
    folder: Dir,
    node: String,
    unique: AtomicU64,
    /// The folders whose entry this writer made durable in their parent, with every folder
    /// above them (plans/fv/jobs.md §4.5 rule 2: a new folder is made durable in its parent
    /// "up to a folder that was already durable"). A folder that this writer makes again
    /// leaves the set with the folders in it.
    durable: Mutex<BTreeSet<String>>,
}

impl Writer {
    pub(crate) fn new(folder: Dir, node: &str) -> Self {
        Self { folder, node: node.to_string(), unique: AtomicU64::new(0), durable: Mutex::default() }
    }

    pub(crate) fn folder(&self) -> &Dir {
        &self.folder
    }

    /// Makes a folder and its missing parents (relative, `/`-separated).
    pub(crate) fn ensure_folder(&self, path: &str) -> Result<(), ProjectError> {
        let mut prefix = String::new();
        for part in path.split('/').filter(|p| !p.is_empty() && *p != ".") {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(part);
            match self.folder.create_dir(&prefix) {
                Ok(()) => {
                    if let Ok(mut durable) = self.durable.lock() {
                        let inside = format!("{prefix}/");
                        durable.retain(|f| *f != prefix && !f.starts_with(&inside));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(ProjectError::storage("create a folder")(e)),
            }
        }
        Ok(())
    }

    /// Flushes `path` (its new entries), then the entry of each folder of the chain in its
    /// parent, up to a folder that this writer made durable already, or up to and with the
    /// project folder. A record in a folder that is durable costs one folder flush, not one
    /// for each folder above it.
    pub(crate) fn sync_chain(&self, path: &str) -> Result<(), ProjectError> {
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
        self.sync_folder(&parts)?;
        let known = |n: usize| self.durable.lock().is_ok_and(|d| d.contains(&parts[..n].join("/")));
        let mut n = parts.len();
        while n > 0 && !known(n) {
            self.sync_folder(&parts[..n - 1])?;
            if let Ok(mut durable) = self.durable.lock() {
                durable.insert(parts[..n].join("/"));
            }
            n -= 1;
        }
        Ok(())
    }

    /// Flushes one folder of the project (the project folder for no parts).
    fn sync_folder(&self, parts: &[&str]) -> Result<(), ProjectError> {
        if parts.is_empty() {
            return sync_dir(&self.folder).map_err(ProjectError::storage("flush the project folder"));
        }
        let dir = self.folder.open_dir(parts.join("/")).map_err(ProjectError::storage("open a folder"))?;
        sync_dir(&dir).map_err(ProjectError::storage("flush a folder"))
    }

    /// Writes `bytes` once as `folder/name`: to a temporary file, flushed, published with no
    /// replacement, then the folder chain flushed. An existing name with the same bytes is
    /// flushed and reported; one with other bytes is [`ProjectError::NameUsed`].
    pub(crate) fn write_once(&self, folder: &str, name: &str, bytes: &[u8]) -> Result<Written, ProjectError> {
        let staged = self.stage(&[(folder, bytes)])?;
        self.publish(&staged, 0, folder, name, bytes)
    }

    /// Writes files that go to `(folder, bytes)`, each under a temporary name, and flushes
    /// them, then the temporary folder once. Nothing has a final name yet. The flushes run at
    /// the same time: a file system with a journal then makes the files durable in one commit,
    /// not one for each (a commit waits for the data that other writers have pending).
    fn stage(&self, files: &[(&str, &[u8])]) -> Result<Staged, ProjectError> {
        for (folder, _) in files {
            self.ensure_folder(folder)?;
        }
        let tmp_path = format!("{TMP}/{}", self.node);
        self.ensure_folder(&tmp_path)?;
        let tmp =
            self.folder.open_dir(&tmp_path).map_err(ProjectError::storage("open the temporary folder"))?;
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let mut names = Vec::with_capacity(files.len());
        let mut open = Vec::with_capacity(files.len());
        for (_, bytes) in files {
            let n = self.unique.fetch_add(1, Ordering::Relaxed);
            let name = format!("record-{}-{n}-{nanos}", std::process::id());
            let mut file = tmp
                .open_with(&name, OpenOptions::new().write(true).create_new(true))
                .map_err(ProjectError::storage("create a temporary file"))?;
            file.write_all(bytes).map_err(ProjectError::storage("write a temporary file"))?;
            names.push(name);
            open.push(file);
        }
        // Every flush ends before the result is decided (the scope joins the threads).
        std::thread::scope(|scope| {
            let mut files = open.iter();
            let first = files.next();
            let others: Vec<_> = files.map(|file| scope.spawn(move || sync(file))).collect();
            let mut flushed = first.map_or(Ok(()), sync);
            for other in others {
                let done = other.join().unwrap_or_else(|_| Err(io::Error::other("a flush panicked")));
                flushed = flushed.and(done);
            }
            flushed
        })
        .map_err(ProjectError::storage("flush a temporary file"))?;
        drop(open);
        sync_dir(&tmp).map_err(ProjectError::storage("flush the temporary folder"))?;
        Ok(Staged { tmp, names })
    }

    /// Publishes file `n` of `staged`, with these `bytes`, as `folder/name` with no replacement
    /// and makes the name durable.
    fn publish(
        &self,
        staged: &Staged,
        n: usize,
        folder: &str,
        name: &str,
        bytes: &[u8],
    ) -> Result<Written, ProjectError> {
        let tmp = &staged.tmp;
        let Some(tmp_name) = staged.names.get(n) else {
            return Err(ProjectError::Record(format!("{folder}/{name} has no temporary file")));
        };
        let target = self.folder.open_dir(folder).map_err(ProjectError::storage("open a folder"))?;
        match publish_no_replace(tmp, tmp_name, &target, name) {
            Ok(()) => {
                self.sync_chain(folder)?;
                Ok(Written::Published)
            }
            Err(PublishError::Exists) => {
                let _ = tmp.remove_file(tmp_name);
                let path = format!("{folder}/{name}");
                let existing =
                    self.folder.read(&path).map_err(ProjectError::storage("read an existing record"))?;
                if existing != bytes {
                    return Err(ProjectError::NameUsed(path));
                }
                let file =
                    self.folder.open(&path).map_err(ProjectError::storage("open an existing record"))?;
                sync(&file).map_err(ProjectError::storage("flush an existing record"))?;
                self.sync_chain(folder)?;
                Ok(Written::AlreadyThere)
            }
            Err(PublishError::Unsupported) => {
                let _ = tmp.remove_file(tmp_name);
                Err(ProjectError::Unsupported("the file system cannot publish with no replacement".into()))
            }
            Err(PublishError::Io(e)) => Err(ProjectError::storage("publish a record")(e)),
        }
    }
}

/// Files that are durable under their temporary names ([`Writer::stage`]).
#[derive(Debug)]
struct Staged {
    tmp: Dir,
    names: Vec<String>,
}

/// Record files that become durable as one step ([`crate::Project::append_group`]): each file
/// holds adjacent records of one stream, and the files follow one another in the project order.
#[derive(Debug, Default)]
pub struct RecordGroup {
    pub(crate) files: Vec<(Stream, Vec<toml::Table>)>,
}

impl RecordGroup {
    /// Adds one record file of `stream` with `items` after the files that the group has.
    pub fn add<T: Serialize>(&mut self, stream: Stream, items: &[T]) -> Result<(), ProjectError> {
        if items.is_empty() {
            return Err(ProjectError::Record("a record file holds at least one record".into()));
        }
        let mut tables = Vec::with_capacity(items.len());
        for item in items {
            tables.push(toml::Table::try_from(item).map_err(|e| ProjectError::Record(e.to_string()))?);
        }
        self.files.push((stream, tables));
        Ok(())
    }
}

/// The position of a record in the project-wide order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RecordId {
    pub epoch: u64,
    pub seq: u64,
}

/// The state of the sequencer of one epoch.
#[derive(Debug)]
pub(crate) struct Sequencer {
    pub(crate) epoch: u64,
    /// The next sequence number to give out.
    pub(crate) next: u64,
    /// The files whose numbers were given out and whose publication is not resolved, in order.
    /// Nothing goes on past them until the same bytes are published.
    pending: VecDeque<RecordFile>,
}

/// A record file with its numbers: the bytes that go to `folder/name`.
#[derive(Debug)]
struct RecordFile {
    folder: String,
    name: String,
    bytes: Vec<u8>,
    /// Its last sequence number.
    last: u64,
}

impl Sequencer {
    pub(crate) fn new(epoch: u64, next: u64) -> Self {
        Self { epoch, next, pending: VecDeque::new() }
    }

    /// Publishes one record file with `items` as adjacent sequence numbers, then a durable
    /// mark that covers it. The record is confirmed (durable, and every record before it too)
    /// when this returns `Ok`.
    pub(crate) fn append<T: Serialize>(
        &mut self,
        writer: &Writer,
        stream: &Stream,
        items: &[T],
    ) -> Result<RecordId, ProjectError> {
        let mut group = RecordGroup::default();
        group.add(*stream, items)?;
        let (_, done) = self.append_group(writer, group, true);
        done?;
        Ok(RecordId { epoch: self.epoch, seq: self.next.saturating_sub(items.len() as u64) })
    }

    /// Publishes the record files of a group in their order, each durable before the next one
    /// gets its final name, then (`mark`) the durable mark that confirms them and every record
    /// before them (plans/fv/jobs.md §4.6: one mark can cover a batch of adjacent records).
    /// With no mark nothing may act on them. The temporary files of all of them, the mark's
    /// too, are written and made durable together before the first publication (the same
    /// section: temporary record files can be written at the same time). Gives how many files
    /// of the group are durable, also with an error: the numbers of the others, once one of
    /// the group has its final name, are published first by the next append.
    pub(crate) fn append_group(
        &mut self,
        writer: &Writer,
        group: RecordGroup,
        mark: bool,
    ) -> (usize, Result<(), ProjectError>) {
        let mut durable = 0;
        let done = self.append_files(writer, group, mark, &mut durable);
        (durable, done)
    }

    fn append_files(
        &mut self,
        writer: &Writer,
        group: RecordGroup,
        mark: bool,
        durable: &mut usize,
    ) -> Result<(), ProjectError> {
        self.resolve(writer)?;
        let mut next = self.next;
        let mut files = VecDeque::with_capacity(group.files.len());
        for (stream, items) in group.files {
            let file = self.record_file(&stream, items, next)?;
            next = file.last + 1;
            files.push_back(file);
        }
        let count = files.len();
        if count == 0 {
            return Ok(());
        }
        let (mark_name, mark_bytes) = self.mark(next - 1);
        let mut parts: Vec<(&str, &[u8])> =
            files.iter().map(|f| (f.folder.as_str(), f.bytes.as_slice())).collect();
        if mark {
            parts.push((MARKS, &mark_bytes));
        }
        // The numbers are given out after this: with a failure here no file has a final name.
        let staged = writer.stage(&parts)?;
        self.next = next;
        self.pending = files;
        while let Some(file) = self.pending.front() {
            writer.publish(&staged, *durable, &file.folder, &file.name, &file.bytes)?;
            self.pending.pop_front();
            *durable += 1;
        }
        if mark {
            writer.publish(&staged, count, MARKS, &mark_name, &mark_bytes)?;
        }
        Ok(())
    }

    /// Publishes again the files whose numbers were given out and whose publication is not
    /// resolved: the same bytes under the same names, in order.
    fn resolve(&mut self, writer: &Writer) -> Result<(), ProjectError> {
        while let Some(file) = self.pending.front() {
            writer.write_once(&file.folder, &file.name, &file.bytes)?;
            self.pending.pop_front();
        }
        Ok(())
    }

    /// The record file with `items` as adjacent sequence numbers from `first`.
    fn record_file(
        &self,
        stream: &Stream,
        items: Vec<toml::Table>,
        first: u64,
    ) -> Result<RecordFile, ProjectError> {
        let count = items.len() as u64;
        let mut table = toml::Table::new();
        table.insert("epoch".into(), toml::Value::String(self.epoch.to_string()));
        table.insert("first".into(), toml::Value::String(first.to_string()));
        table.insert("count".into(), toml::Value::String(count.to_string()));
        table.insert("items".into(), toml::Value::Array(items.into_iter().map(Into::into).collect()));
        // The text of `toml::to_string`, which moves the rest of the text once for each table that
        // has keys after a table of its own: each batch of a plan, so its time grows with the
        // square of the plan (35 s for 80 MB; pxc-kw3w). The buffer's `Display` writes it in one
        // pass.
        let mut text = toml::ser::Buffer::new();
        table.serialize(toml::Serializer::new(&mut text)).map_err(|e| ProjectError::Record(e.to_string()))?;
        let body = text.to_string();
        Ok(RecordFile {
            folder: stream.folder(),
            name: record_file_name(self.epoch, first, count),
            bytes: record::encode(&body),
            last: first + count - 1,
        })
    }

    /// The name and the bytes of the durable mark of this epoch through `through`.
    fn mark(&self, through: u64) -> (String, Vec<u8>) {
        let body = format!("epoch = \"{}\"\nthrough = \"{through}\"\n", self.epoch);
        (format!("{}-{through}.toml", self.epoch), record::encode(&body))
    }
}
