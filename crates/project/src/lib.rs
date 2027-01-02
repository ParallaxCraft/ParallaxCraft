#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The native project folder (plans/fv/platform.md §3.4 "Proposal", "One writer"; plans/fv/jobs.md
//! §4.6 "Publish a durable prefix, in order", "A restart is a new epoch"). `docs/project-format.md`
//! is the normative layout.
//!
//! - A project is a head file `<name>.pxc` (the format family line and the project id, written
//!   one time) beside its data folder `<name>.files/` (D20). A project path is one of the two,
//!   nothing else ([`layout::ProjectPaths`]). The app identifies a head file by its content.
//! - One writer: the process that holds the operating-system lock on the fixed lock file, on a
//!   local file system, has write authority. Any other process, and any project on a network
//!   or unknown file system, opens read-only with the reason.
//! - Each start of a writer is a new epoch: a new lease, published whole with no replacement,
//!   with the line at the end of the accepted prefix.
//! - One sequencer orders every state change as (epoch, sequence). A record is confirmed only
//!   when it and every record before it are durable; a durable mark records that.
//! - The state is a chain of revisions; the newest accepted head names the current one.
//! - Creation is crash-safe: the data folder is built in a temporary folder beside the
//!   destination with its request record, made durable, published with no replacement, locked,
//!   and flushed in the parent; the head file is published last, so a visible head file means
//!   a confirmed project. A folder with no head file is a half-made project: it does not open,
//!   and a retry of the same request finishes it.

pub mod layout;
pub mod record;
pub mod replay;
pub mod revision;
#[cfg(feature = "native")]
mod writer;

use std::io;

use parallaxcraft_store::StoreError;
use serde::{Deserialize, Serialize};

#[cfg(feature = "native")]
use std::io::Write;
#[cfg(feature = "native")]
use std::path::{Path, PathBuf};
#[cfg(feature = "native")]
use std::sync::Mutex;
#[cfg(feature = "native")]
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(feature = "native")]
use cap_std::ambient_authority;
#[cfg(feature = "native")]
use cap_std::fs::{Dir, File, OpenOptions};
#[cfg(feature = "native")]
use craft_atomic_publish::{
    FileSystem, PublishError, publish_no_replace, sync, sync_dir, try_lock_exclusive,
};
#[cfg(feature = "native")]
use parallaxcraft_artifact::{derive_hash, plain_hash};
#[cfg(feature = "native")]
use parallaxcraft_store::LocalFolder;
#[cfg(feature = "native")]
use parallaxcraft_types::ContentHash;

pub use layout::{JobPart, Stream};
#[cfg(feature = "native")]
pub use replay::Log;
pub use replay::{Entry, EpochState, Lease, Line, Replay};
pub use revision::{HeadRecord, Revision};
#[cfg(feature = "native")]
pub use writer::{RecordGroup, RecordId};

#[cfg(feature = "native")]
use layout::{
    ARTIFACTS, FOLDERS, HEAD_COPY, LEASES, LOCK_FILE, PRODUCT_INDEX, PRODUCTS, ProjectPaths, RESERVE_FILE,
    RUN, RUN_FOLDERS, TMP, lease_file_name, revision_path,
};
#[cfg(feature = "native")]
use writer::{Sequencer, Writer};

/// The format family of the head file. A rename of the project never changes it.
pub const FAMILY: &str = "parallaxcraft-project";
/// The project format this build writes and reads.
pub const FORMAT: u32 = 1;
/// The size of the allocated recovery reserve.
pub const RESERVE_BYTES: u64 = 16 << 20;

/// A project that cannot be made, opened, or written.
#[derive(Debug, thiserror::Error)]
pub enum ProjectError {
    /// A storage operation failed (also a failed flush): nothing is confirmed.
    #[error("storage error during {op}: {source}")]
    Storage {
        op: &'static str,
        #[source]
        source: io::Error,
    },
    /// Not a ParallaxCraft project (for example a `.pxc` file of another program).
    #[error("not a ParallaxCraft project: {0}")]
    NotAProject(String),
    /// A path or a name that the project path rule refuses ([`layout::ProjectPaths`]).
    #[error("{0}")]
    PathRule(String),
    /// A project of a newer format.
    #[error("the project format is not supported: {0}")]
    UnsupportedFormat(String),
    /// A storage operation that this file system does not give.
    #[error("not supported here: {0}")]
    Unsupported(String),
    /// The project is open read-only.
    #[error("the project is open read-only: {0}")]
    ReadOnly(ReadOnlyReason),
    /// The destination of a new project holds another project or another request.
    #[error("the destination is in use: {0}")]
    DestinationInUse(String),
    /// A written-once name holds other bytes.
    #[error("the name {0} holds other content")]
    NameUsed(String),
    /// Recorded state that recovery cannot accept: a damaged record, a gap below a durable
    /// record or mark. Recovery stops; nothing is repaired or removed.
    #[error("the project records are damaged: {0}")]
    Damaged(String),
    /// A whole record above the read budget of this machine (`parallaxcraft_store::READ_BUDGET`):
    /// not damage.
    #[error("{path} needs {needed} bytes of memory; the budget of this machine is {budget}")]
    TooLarge { path: String, needed: u64, budget: u64 },
    /// A record that cannot be written or read in its schema.
    #[error("record schema: {0}")]
    Record(String),
    /// Another process took the lock of the new project after its publication.
    #[error("another process holds the project lock")]
    LockHeld,
    #[error(transparent)]
    Store(#[from] StoreError),
}

#[cfg(feature = "native")]
impl ProjectError {
    pub(crate) fn storage(op: &'static str) -> impl FnOnce(io::Error) -> ProjectError {
        move |source| ProjectError::Storage { op, source }
    }
}

/// Why a project is open read-only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadOnlyReason {
    /// The caller asked for it.
    Requested,
    /// Another process holds the single-instance lock.
    LockHeld,
    /// The lock file cannot be opened or locked.
    NoLock(String),
    /// The project is on a network file system: the lock proves nothing there.
    NetworkFileSystem(String),
    /// The file system is not known to be local.
    UnknownFileSystem(String),
    /// The file system lacks an operation that the store needs (publication with no
    /// replacement, a flush): a defect on the normal local file systems, else another file
    /// system.
    MissingOperation(String),
    /// Another node took the next epoch first.
    EpochTaken,
}

impl std::fmt::Display for ReadOnlyReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadOnlyReason::Requested => f.write_str("read-only was asked for"),
            ReadOnlyReason::LockHeld => f.write_str("another process has the project open for writing"),
            ReadOnlyReason::NoLock(e) => write!(f, "the project lock cannot be taken: {e}"),
            ReadOnlyReason::NetworkFileSystem(fs) => {
                write!(
                    f,
                    "the project is on a network file system ({fs}); it is written only on a local disk"
                )
            }
            ReadOnlyReason::UnknownFileSystem(fs) => {
                write!(f, "the file system ({fs}) is not known to be local")
            }
            ReadOnlyReason::MissingOperation(e) => {
                write!(f, "the file system lacks an operation that the project store needs: {e}")
            }
            ReadOnlyReason::EpochTaken => f.write_str("another node took the project first"),
        }
    }
}

/// How to open a project.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenMode {
    /// Write when this process can take write authority, else read-only with the reason.
    Write,
    ReadOnly,
}

/// The content of the head file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadFile {
    pub family: String,
    pub format: u32,
    /// The project id: 32 lower-case hex digits.
    pub project: String,
}

impl HeadFile {
    #[cfg(feature = "native")]
    fn text(&self) -> Result<String, ProjectError> {
        let body = toml::to_string(self).map_err(|e| ProjectError::Record(e.to_string()))?;
        Ok(format!("# ParallaxCraft project. Open this file with ParallaxCraft.\n{body}"))
    }

    /// Reads a head file by its content: the family line, then the format.
    pub fn parse(bytes: &[u8]) -> Result<Self, ProjectError> {
        let foreign = || ProjectError::NotAProject("the file is not a ParallaxCraft head file".into());
        let text = std::str::from_utf8(bytes).map_err(|_| foreign())?;
        let table: toml::Table = toml::from_str(text).map_err(|_| foreign())?;
        if table.get("family").and_then(toml::Value::as_str) != Some(FAMILY) {
            return Err(foreign());
        }
        let head: HeadFile =
            toml::from_str(text).map_err(|e| ProjectError::UnsupportedFormat(e.to_string()))?;
        if head.format != FORMAT {
            return Err(ProjectError::UnsupportedFormat(format!(
                "format {} (this build reads {FORMAT})",
                head.format
            )));
        }
        Ok(head)
    }
}

#[cfg(feature = "native")]
/// The write authority of an open project.
#[derive(Debug)]
struct Authority {
    /// The open lock file: the lock ends when it is closed.
    _lock: File,
    sequencer: Mutex<Sequencer>,
}

#[cfg(feature = "native")]
/// An open project.
#[derive(Debug)]
pub struct Project {
    /// The data folder `<name>.files`.
    path: PathBuf,
    /// The head file `<name>.pxc`.
    head_path: PathBuf,
    head: HeadFile,
    writer: Writer,
    store: LocalFolder,
    node: String,
    authority: Option<Authority>,
    read_only: Option<ReadOnlyReason>,
    /// A dry project ([`Project::open_dry`]): its writes, held in memory.
    overlay: Option<Mutex<Overlay>>,
    /// The listing that the writer's open checked, until [`Project::take_open_log`] gives it.
    open_log: Mutex<Option<Log>>,
}

#[cfg(feature = "native")]
/// The writes of a dry project: records, written-once files and revisions, seen by its own
/// reads and never written to the folder.
#[derive(Debug, Default)]
struct Overlay {
    records: Vec<(Stream, toml::Table)>,
    files: std::collections::BTreeMap<String, Vec<u8>>,
}

/// The result of a creation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Created {
    /// The project was made by this call.
    New,
    /// A retry found the project that an earlier attempt of the same request made.
    Again,
}

#[cfg(feature = "native")]
fn unique_suffix() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{}-{nanos}", std::process::id())
}

#[cfg(feature = "native")]
/// Reads the head file of a project and checks that the data folder is its folder: the copy of
/// the head file in the folder names the same project.
fn read_head_file(parent: &Dir, paths: &ProjectPaths, folder: &Dir) -> Result<HeadFile, ProjectError> {
    let head_name = paths.head_file_name();
    let bytes = parent.read(&head_name).map_err(|e| {
        ProjectError::NotAProject(if e.kind() == io::ErrorKind::NotFound {
            format!(
                "{} has no head file {head_name}: a half-made project, or not a project",
                paths.folder().display()
            )
        } else {
            format!("{head_name}: {e}")
        })
    })?;
    let head = HeadFile::parse(&bytes)?;
    let copy = folder.read(HEAD_COPY).map_err(|e| {
        ProjectError::NotAProject(format!("{} has no {HEAD_COPY}: {e}", paths.folder().display()))
    })?;
    if HeadFile::parse(&copy)? != head {
        return Err(ProjectError::NotAProject(format!(
            "{head_name} and {} belong to different projects",
            paths.folder_name()
        )));
    }
    Ok(head)
}

#[cfg(feature = "native")]
/// Opens the parent folder and the data folder of a project path, with its head file.
fn open_paths(path: &Path) -> Result<(ProjectPaths, Dir, Dir, HeadFile), ProjectError> {
    let paths = ProjectPaths::of(path).map_err(ProjectError::PathRule)?;
    let parent_dir = Dir::open_ambient_dir(&paths.parent, ambient_authority())
        .map_err(ProjectError::storage("open the parent folder"))?;
    let folder = match parent_dir.open_dir(paths.folder_name()) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound && parent_dir.is_file(paths.head_file_name()) => {
            // A head file of another program is refused by its content first.
            let bytes = parent_dir
                .read(paths.head_file_name())
                .map_err(ProjectError::storage("read the head file"))?;
            HeadFile::parse(&bytes)?;
            return Err(ProjectError::NotAProject(format!(
                "{} has no data folder {}",
                paths.head_file().display(),
                paths.folder_name()
            )));
        }
        Err(e) => return Err(ProjectError::NotAProject(format!("{}: {e}", paths.folder().display()))),
    };
    let head = read_head_file(&parent_dir, &paths, &folder)?;
    Ok((paths, parent_dir, folder, head))
}

#[cfg(feature = "native")]
/// The request id of a request record.
fn request_id_of(item: &toml::Table) -> Option<&str> {
    item.get("request_id").and_then(toml::Value::as_str)
}

#[cfg(feature = "native")]
impl Project {
    /// Makes a new project `<parent>/<name>.pxc` with its data folder `<parent>/<name>.files`
    /// for the request `request` (a table with a string field `request_id`; it becomes the first
    /// record). The name is given without `.pxc` ([`layout::check_project_name`]). A retry of the
    /// same request finds the project, finishes it when its head file is missing, and confirms it
    /// again; a destination that holds anything else is refused.
    pub fn create(
        parent: &Path,
        name: &str,
        node: &str,
        request: &toml::Table,
    ) -> Result<(Self, Created), ProjectError> {
        layout::check_project_name(name).map_err(ProjectError::PathRule)?;
        let paths = ProjectPaths::named(parent, name);
        let request_id = request_id_of(request)
            .ok_or_else(|| ProjectError::Record("the request has no request_id".into()))?;
        let parent_dir = Dir::open_ambient_dir(parent, ambient_authority())
            .map_err(ProjectError::storage("open the parent folder"))?;
        if parent_dir.exists(paths.folder_name()) || parent_dir.exists(paths.head_file_name()) {
            return Self::confirm_retry(&paths, &parent_dir, node, request_id);
        }
        // A project is written only on a local disk (the lock proves nothing elsewhere).
        match craft_atomic_publish::file_system(&parent_dir) {
            Ok(FileSystem::Local(_)) => {}
            Ok(fs) => {
                return Err(ProjectError::Unsupported(format!(
                    "{} is on {fs:?}: a project is made only on a local disk",
                    parent.display()
                )));
            }
            Err(e) => return Err(ProjectError::storage("check the file system of the parent folder")(e)),
        }

        // Build the whole data folder in a temporary folder beside the destination.
        let folder_name = paths.folder_name();
        let temp_name = format!(".{folder_name}.creating-{}", unique_suffix());
        parent_dir
            .create_dir(&temp_name)
            .map_err(ProjectError::storage("create the temporary project folder"))?;
        let temp = parent_dir
            .open_dir(&temp_name)
            .map_err(ProjectError::storage("open the temporary project folder"))?;
        let built = Self::build(&temp, name, node, request);
        // No handle stays open in the folder that is published (Windows refuses to move a
        // folder that a handle without delete sharing holds).
        drop(temp);
        let head_text = match built {
            Ok(text) => text,
            Err(e) => {
                let _ = parent_dir.remove_dir_all(&temp_name);
                return Err(e);
            }
        };
        sync_dir(&parent_dir).map_err(ProjectError::storage("flush the parent folder"))?;
        match publish_no_replace(&parent_dir, &temp_name, &parent_dir, &folder_name) {
            Ok(()) => {}
            Err(PublishError::Exists) => {
                let _ = parent_dir.remove_dir_all(&temp_name);
                return Self::confirm_retry(&paths, &parent_dir, node, request_id);
            }
            Err(PublishError::Unsupported) => {
                let _ = parent_dir.remove_dir_all(&temp_name);
                return Err(ProjectError::Unsupported(
                    "the file system cannot publish a folder with no replacement".into(),
                ));
            }
            Err(PublishError::Io(e)) => return Err(ProjectError::storage("publish the project folder")(e)),
        }
        // The lock at the final place first; then the flush of the folder's entry in the parent;
        // then the head file, last.
        let folder =
            parent_dir.open_dir(&folder_name).map_err(ProjectError::storage("open the project folder"))?;
        let lock = Self::take_lock(&folder)?.ok_or(ProjectError::LockHeld)?;
        sync_dir(&parent_dir).map_err(ProjectError::storage("flush the parent folder"))?;
        Self::publish_head_file(&parent_dir, &paths, head_text.as_bytes())?;
        let head = read_head_file(&parent_dir, &paths, &folder)?;
        let replay = replay::replay(&folder)?;
        let next = replay.epochs.get(&1).map(|e| e.accepted_through).unwrap_or(0) + 1;
        let project =
            Self::assemble(&paths, head, folder, node, Some((lock, Sequencer::new(1, next))), None)?;
        Ok((project, Created::New))
    }

    /// Publishes the head file of a new project with no replacement and flushes the parent.
    /// A head file that is there with the same bytes is kept (a retry); other bytes are refused.
    fn publish_head_file(parent_dir: &Dir, paths: &ProjectPaths, bytes: &[u8]) -> Result<(), ProjectError> {
        let head_name = paths.head_file_name();
        let temp_name = format!(".{head_name}.creating-{}", unique_suffix());
        let mut file = parent_dir
            .open_with(&temp_name, OpenOptions::new().write(true).create_new(true))
            .map_err(ProjectError::storage("create the temporary head file"))?;
        let written = file.write_all(bytes).and_then(|()| sync(&file));
        drop(file);
        if let Err(e) = written {
            let _ = parent_dir.remove_file(&temp_name);
            return Err(ProjectError::storage("write the head file")(e));
        }
        match publish_no_replace(parent_dir, &temp_name, parent_dir, &head_name) {
            Ok(()) => {}
            Err(PublishError::Exists) => {
                let _ = parent_dir.remove_file(&temp_name);
                if parent_dir.read(&head_name).ok().as_deref() != Some(bytes) {
                    return Err(ProjectError::DestinationInUse(format!(
                        "{} holds something else",
                        paths.head_file().display()
                    )));
                }
            }
            Err(PublishError::Unsupported) => {
                let _ = parent_dir.remove_file(&temp_name);
                return Err(ProjectError::Unsupported(
                    "the file system cannot publish a file with no replacement".into(),
                ));
            }
            Err(PublishError::Io(e)) => return Err(ProjectError::storage("publish the head file")(e)),
        }
        let file = parent_dir.open(&head_name).map_err(ProjectError::storage("open the head file"))?;
        sync(&file).map_err(ProjectError::storage("flush the head file"))?;
        sync_dir(parent_dir).map_err(ProjectError::storage("flush the parent folder"))
    }

    /// Writes the content of a new data folder into `folder` (epoch 1): folders, the lock file,
    /// the copy of the head file, the reserve, the lease, the request record, the first revision
    /// and its head, every file and folder entry durable. Gives the text of the head file.
    fn build(folder: &Dir, name: &str, node: &str, request: &toml::Table) -> Result<String, ProjectError> {
        let writer =
            Writer::new(folder.try_clone().map_err(ProjectError::storage("open the project folder"))?, node);
        for f in FOLDERS {
            writer.ensure_folder(f)?;
        }
        LocalFolder::open(folder.try_clone().map_err(ProjectError::storage("open the project folder"))?)?;
        let lock = folder
            .open_with(LOCK_FILE, OpenOptions::new().write(true).create_new(true))
            .map_err(ProjectError::storage("create the lock file"))?;
        sync(&lock).map_err(ProjectError::storage("flush the lock file"))?;
        Self::make_reserve(folder)?;
        let request_id = request_id_of(request).unwrap_or_default();
        let project_id = derive_hash(
            "ParallaxCraft project id v1",
            &[name.as_bytes(), request_id.as_bytes(), unique_suffix().as_bytes()],
        );
        let head = HeadFile { family: FAMILY.into(), format: FORMAT, project: project_id.hex_prefix(32) };
        let head_text = head.text()?;
        let (copy_folder, copy_name) = HEAD_COPY.rsplit_once('/').unwrap_or((".", HEAD_COPY));
        writer.write_once(copy_folder, copy_name, head_text.as_bytes())?;
        let lease = Lease { epoch: 1, node: node.to_string(), line: None, run_reset: false };
        Self::write_lease(&writer, &lease)?;
        let mut sequencer = Sequencer::new(1, 1);
        sequencer.append(&writer, &Stream::Requests, std::slice::from_ref(request))?;
        let revision = Revision::initial(request_id);
        let hash = Self::write_revision_with(&writer, &revision)?;
        sequencer.append(
            &writer,
            &Stream::Heads,
            &[HeadRecord { revision: Some(hash), decision: toml::Table::new() }],
        )?;
        for f in FOLDERS {
            writer.sync_chain(f)?;
        }
        Ok(head_text)
    }

    /// A destination that exists: the same request finds its project, publishes its head file
    /// when a stop left it out, and confirms it again (with the final flushes); anything else is
    /// refused.
    fn confirm_retry(
        paths: &ProjectPaths,
        parent_dir: &Dir,
        node: &str,
        request_id: &str,
    ) -> Result<(Self, Created), ProjectError> {
        let in_use =
            || ProjectError::DestinationInUse(format!("{} holds something else", paths.folder().display()));
        let folder = parent_dir.open_dir(paths.folder_name()).map_err(|_| in_use())?;
        let copy = folder.read(HEAD_COPY).map_err(|_| in_use())?;
        HeadFile::parse(&copy).map_err(|_| in_use())?;
        let replay = replay::replay(&folder)?;
        let first = replay.entries.first().filter(|e| e.stream == Stream::Requests);
        if first.and_then(|e| request_id_of(&e.item)) != Some(request_id) {
            return Err(ProjectError::DestinationInUse(format!(
                "{} is a project of another request",
                paths.folder().display()
            )));
        }
        // A visible folder does not show that the first attempt finished its final flushes.
        sync_dir(&folder).map_err(ProjectError::storage("flush the project folder"))?;
        sync_dir(parent_dir).map_err(ProjectError::storage("flush the parent folder"))?;
        drop(folder);
        Self::publish_head_file(parent_dir, paths, &copy)?;
        let project = Self::open(&paths.head_file(), OpenMode::Write, node)?;
        Ok((project, Created::Again))
    }

    /// Opens a project by its head file `<name>.pxc` or its data folder `<name>.files`. With
    /// [`OpenMode::Write`] it takes write authority when it can (lock, local file system, the
    /// next epoch), else it opens read-only and [`Project::read_only`] gives the reason. A
    /// missing `run/` (deleted while no job ran) is made again; the new epoch records that the
    /// working state of the epochs before it is gone ([`Lease::run_reset`]).
    pub fn open(path: &Path, mode: OpenMode, node: &str) -> Result<Self, ProjectError> {
        let (paths, parent_dir, folder, head) = open_paths(path)?;
        let read_only =
            |reason| Self::assemble(&paths, head.clone(), folder.try_clone()?, node, None, Some(reason));

        if mode == OpenMode::ReadOnly {
            return read_only(ReadOnlyReason::Requested);
        }
        match craft_atomic_publish::file_system(&folder) {
            Ok(FileSystem::Local(_)) => {}
            Ok(FileSystem::Network(fs)) => return read_only(ReadOnlyReason::NetworkFileSystem(fs.into())),
            Ok(FileSystem::Unknown(fs)) => return read_only(ReadOnlyReason::UnknownFileSystem(fs)),
            Err(e) => return read_only(ReadOnlyReason::UnknownFileSystem(e.to_string())),
        }
        // Before the store makes its folders in run/ again.
        let run_reset = !folder.is_dir(RUN);
        let lock = match Self::take_lock(&folder) {
            Ok(Some(lock)) => lock,
            Ok(None) => return read_only(ReadOnlyReason::LockHeld),
            Err(e) => return read_only(ReadOnlyReason::NoLock(e.to_string())),
        };
        // Before recovery or any write: the final flush of the creation, again.
        sync_dir(&parent_dir).map_err(ProjectError::storage("flush the parent folder"))?;
        // The operations of the store exist on this file system (the check writes in tmp/).
        let store =
            LocalFolder::open(folder.try_clone().map_err(ProjectError::storage("open the project folder"))?)?;
        match store.check_operations() {
            Ok(()) => {}
            Err(StoreError::Unsupported) => {
                return read_only(ReadOnlyReason::MissingOperation("publication with no replacement".into()));
            }
            Err(StoreError::Storage { op, source }) if source.kind() == io::ErrorKind::Unsupported => {
                return read_only(ReadOnlyReason::MissingOperation(format!("{op}: {source}")));
            }
            Err(e) => return Err(e.into()),
        }
        let writer =
            Writer::new(folder.try_clone().map_err(ProjectError::storage("open the project folder"))?, node);
        let log = replay::log(&folder, run_reset, true)?;
        // The accepted prefix is durable before the new lease.
        for stream in log.streams() {
            writer.sync_chain(&stream.folder())?;
        }
        let epoch = log.last_epoch() + 1;
        let line = log.end().map(|(epoch, seq)| Line { epoch, seq });
        match Self::write_lease(&writer, &Lease { epoch, node: node.to_string(), line, run_reset }) {
            Ok(()) => {}
            Err(ProjectError::NameUsed(_)) => return read_only(ReadOnlyReason::EpochTaken),
            Err(e) => return Err(e),
        }
        for f in RUN_FOLDERS {
            writer.ensure_folder(f)?;
            writer.sync_chain(f)?;
        }
        Self::make_reserve(&folder)?;
        let project =
            Self::assemble(&paths, head, folder, node, Some((lock, Sequencer::new(epoch, 1))), None)?;
        // The index by kind is derived: made again from the current revision at each open.
        let heads = log.replay(project.writer.folder(), &[Stream::Heads])?;
        if let Ok((_, revision)) = project.current_revision(&heads) {
            project.index_products(&revision);
        }
        *project.open_log.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(log);
        Ok(project)
    }

    /// The listing of the recovery set as the writer's open checked it, once: for the first
    /// reader that rebuilds its state from the records (the coordinator). The open checks the
    /// bytes of every body and keeps none; the records are parsed once, by that reader. They are
    /// those of right after the open, which writes none; the confirmations and epochs are those
    /// of before the open's lease. `None` after the first call, and for a read-only, dry or new
    /// project.
    pub fn take_open_log(&self) -> Option<Log> {
        self.open_log.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()
    }

    fn assemble(
        paths: &ProjectPaths,
        head: HeadFile,
        folder: Dir,
        node: &str,
        authority: Option<(File, Sequencer)>,
        read_only: Option<ReadOnlyReason>,
    ) -> Result<Self, ProjectError> {
        // A read-only process never writes: it reads the store without making its folders.
        let root = folder.try_clone().map_err(ProjectError::storage("open the project folder"))?;
        let store = match &read_only {
            None => LocalFolder::open(root)?,
            Some(_) => LocalFolder::open_read_only(root),
        };
        Ok(Self {
            path: paths.folder(),
            head_path: paths.head_file(),
            head,
            writer: Writer::new(folder, node),
            store,
            node: node.to_string(),
            authority: authority
                .map(|(lock, sequencer)| Authority { _lock: lock, sequencer: Mutex::new(sequencer) }),
            read_only,
            overlay: None,
            open_log: Mutex::new(None),
        })
    }

    /// Opens a project dry (plans/fv/jobs.md §4.12 "Preflight": an estimate plans a request
    /// with the code of a run and edits nothing): it reads as a read-only process does (the
    /// confirmed records), takes no lock and no epoch, and accepts writes, which it keeps in
    /// memory: its own reads see them, and nothing reaches the folder. Its store is the
    /// read-only store, which a dry caller must not write.
    pub fn open_dry(path: &Path, node: &str) -> Result<Self, ProjectError> {
        let mut project = Self::open(path, OpenMode::ReadOnly, node)?;
        project.read_only = None;
        project.overlay = Some(Mutex::new(Overlay::default()));
        Ok(project)
    }

    /// Whether it is a dry project ([`Project::open_dry`]).
    pub fn is_dry(&self) -> bool {
        self.overlay.is_some()
    }

    fn overlay(&self) -> Option<std::sync::MutexGuard<'_, Overlay>> {
        self.overlay.as_ref().map(|o| o.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    /// A dry write of records: kept in memory, in the order written.
    fn dry_append<T: Serialize>(
        overlay: &mut Overlay,
        stream: &Stream,
        items: &[T],
    ) -> Result<RecordId, ProjectError> {
        for item in items {
            let table = toml::Table::try_from(item).map_err(|e| ProjectError::Record(e.to_string()))?;
            overlay.records.push((*stream, table));
        }
        Ok(RecordId { epoch: 0, seq: overlay.records.len() as u64 })
    }

    /// Opens the lock file (never creates, removes, or replaces it) and takes the lock with no
    /// wait. `None`: another process holds it.
    /// Why a write open of the project at `path` would be read-only now, if it would: another
    /// process holds the lock, or the folder is not on a local file system. It takes no
    /// authority and writes nothing (the lock is tried and given back at once), so a front end
    /// can show the reason before any command (app subplan §2.10, W10).
    pub fn write_refusal(path: &Path) -> Result<Option<ReadOnlyReason>, ProjectError> {
        let (_, _, folder, _) = open_paths(path)?;
        Ok(match craft_atomic_publish::file_system(&folder) {
            Ok(FileSystem::Local(_)) => match Self::take_lock(&folder) {
                Ok(Some(_released_on_drop)) => None,
                Ok(None) => Some(ReadOnlyReason::LockHeld),
                Err(e) => Some(ReadOnlyReason::NoLock(e.to_string())),
            },
            Ok(FileSystem::Network(fs)) => Some(ReadOnlyReason::NetworkFileSystem(fs.into())),
            Ok(FileSystem::Unknown(fs)) => Some(ReadOnlyReason::UnknownFileSystem(fs)),
            Err(e) => Some(ReadOnlyReason::UnknownFileSystem(e.to_string())),
        })
    }

    fn take_lock(folder: &Dir) -> Result<Option<File>, ProjectError> {
        let file = folder
            .open_with(LOCK_FILE, OpenOptions::new().read(true).write(true))
            .map_err(ProjectError::storage("open the lock file"))?;
        if try_lock_exclusive(&file).map_err(ProjectError::storage("take the lock"))? {
            Ok(Some(file))
        } else {
            Ok(None)
        }
    }

    fn write_lease(writer: &Writer, lease: &Lease) -> Result<(), ProjectError> {
        let body = toml::to_string(lease).map_err(|e| ProjectError::Record(e.to_string()))?;
        match writer.write_once(LEASES, &lease_file_name(lease.epoch), &record::encode(&body)) {
            Ok(writer::Written::Published) => Ok(()),
            // A lease is never taken twice, also with equal bytes.
            Ok(writer::Written::AlreadyThere) => Err(ProjectError::NameUsed(lease_file_name(lease.epoch))),
            Err(e) => Err(e),
        }
    }

    /// Allocates the recovery reserve when it is missing or short (real storage, not sparse).
    fn make_reserve(folder: &Dir) -> Result<(), ProjectError> {
        let file = folder
            .open_with(RESERVE_FILE, OpenOptions::new().write(true).create(true).truncate(false))
            .map_err(ProjectError::storage("open the reserve"))?;
        craft_atomic_publish::allocate(&file, RESERVE_BYTES)
            .map_err(ProjectError::storage("allocate the reserve"))?;
        sync(&file).map_err(ProjectError::storage("flush the reserve"))
    }

    /// Frees the recovery reserve, so that recovery can write its records on a full disk. The
    /// reserve is made again by [`Project::restore_reserve`] before processing starts again.
    pub fn release_reserve(&self) -> Result<(), ProjectError> {
        self.require_writer()?;
        let mut file = self
            .writer
            .folder()
            .open_with(RESERVE_FILE, OpenOptions::new().write(true))
            .map_err(ProjectError::storage("open the reserve"))?;
        file.flush().map_err(ProjectError::storage("flush the reserve"))?;
        file.set_len(0).map_err(ProjectError::storage("free the reserve"))?;
        sync(&file).map_err(ProjectError::storage("flush the reserve"))
    }

    /// Makes the recovery reserve again.
    pub fn restore_reserve(&self) -> Result<(), ProjectError> {
        self.require_writer()?;
        Self::make_reserve(self.writer.folder())
    }

    fn require_writer(&self) -> Result<&Authority, ProjectError> {
        match (&self.authority, &self.read_only) {
            (Some(a), _) => Ok(a),
            (None, Some(reason)) => Err(ProjectError::ReadOnly(reason.clone())),
            (None, None) => Err(ProjectError::ReadOnly(ReadOnlyReason::Requested)),
        }
    }

    /// The data folder `<name>.files`: every path of `docs/project-format.md` is relative to it.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The head file `<name>.pxc`.
    pub fn head_path(&self) -> &Path {
        &self.head_path
    }

    /// The head file content.
    pub fn head_file(&self) -> &HeadFile {
        &self.head
    }

    /// The node name of this process.
    pub fn node(&self) -> &str {
        &self.node
    }

    /// Why the project is read-only; `None` when this process has write authority.
    pub fn read_only(&self) -> Option<&ReadOnlyReason> {
        self.read_only.as_ref()
    }

    /// The epoch of this writer.
    pub fn epoch(&self) -> Option<u64> {
        let a = self.authority.as_ref()?;
        a.sequencer.lock().ok().map(|s| s.epoch)
    }

    /// The artifact store of the project.
    pub fn store(&self) -> &LocalFolder {
        &self.store
    }

    /// Appends records to a stream as adjacent sequence numbers. They are confirmed (durable,
    /// with every record before them) when this returns.
    pub fn append<T: Serialize>(&self, stream: &Stream, items: &[T]) -> Result<RecordId, ProjectError> {
        if let Some(mut overlay) = self.overlay() {
            return Self::dry_append(&mut overlay, stream, items);
        }
        let authority = self.require_writer()?;
        let mut sequencer = authority
            .sequencer
            .lock()
            .map_err(|_| ProjectError::Record("the sequencer was poisoned by a panic".into()))?;
        let id = sequencer.append(&self.writer, stream, items)?;
        drop(sequencer);
        if *stream == Stream::Heads {
            let newest = items.iter().rev().find_map(|item| {
                let table = toml::Table::try_from(item).ok()?;
                toml::Value::Table(table).try_into::<HeadRecord>().ok()?.revision
            });
            if let Some(revision) = newest.and_then(|hash| self.read_revision(&hash).ok()) {
                self.index_products(&revision);
            }
        }
        Ok(id)
    }

    /// Writes the index of the products by kind (`products/<kind>/products.toml`) for the
    /// current revision `revision`: each product of the kind with its header's place in the
    /// store. The index is derived, not a record: it is replaced, made again at each open, and
    /// a failure to write it is not an error of the publication (the revision is the truth).
    /// A kind that the revision no longer has loses its index file.
    fn index_products(&self, revision: &Revision) {
        let mut kinds: std::collections::BTreeMap<&str, Vec<toml::Table>> = Default::default();
        for block in &revision.blocks {
            for p in &block.products {
                let hex = p.header.to_hex();
                let mut t = toml::Table::new();
                t.insert("id".into(), p.id.to_string().into());
                t.insert("block".into(), block.id.to_string().into());
                t.insert("scope".into(), p.scope.clone().into());
                t.insert("current".into(), p.current.into());
                t.insert("job".into(), p.job.to_string().into());
                t.insert("header".into(), hex.clone().into());
                let store = ARTIFACTS.strip_prefix(&format!("{PRODUCTS}/")).unwrap_or(ARTIFACTS);
                t.insert(
                    "file".into(),
                    format!(
                        "{store}/{}/{}/{hex}",
                        hex.get(..2).unwrap_or("00"),
                        hex.get(2..4).unwrap_or("00")
                    )
                    .into(),
                );
                kinds.entry(p.kind.as_str()).or_default().push(t);
            }
        }
        let folder = self.writer.folder();
        let safe = |kind: &str| {
            !kind.is_empty()
                && !kind.starts_with('.')
                && !kind.contains(['/', '\\', '\0', ':'])
                && !ARTIFACTS.ends_with(&format!("/{kind}"))
                && !parallaxcraft_store::PACKS.ends_with(&format!("/{kind}"))
        };
        for (kind, products) in &kinds {
            if !safe(kind) {
                continue;
            }
            let mut table = toml::Table::new();
            table.insert(
                "product".into(),
                toml::Value::Array(products.iter().cloned().map(toml::Value::Table).collect()),
            );
            let Ok(body) = toml::to_string(&table) else { continue };
            let text = format!(
                "# The products of kind {kind} in the current revision: derived from it, made again at\n\
                 # each publication. `file` is relative to {PRODUCTS}/.\n{body}"
            );
            let dir = format!("{PRODUCTS}/{kind}");
            let temp = format!("{TMP}/index-{}-{kind}", unique_suffix());
            let _ = self.writer.ensure_folder(&dir).and_then(|()| self.writer.ensure_folder(TMP));
            if folder.write(&temp, text.as_bytes()).is_ok()
                && folder.rename(&temp, folder, format!("{dir}/{PRODUCT_INDEX}")).is_err()
            {
                let _ = folder.remove_file(&temp);
            }
        }
        let Ok(entries) = folder.read_dir(PRODUCTS) else { return };
        for entry in entries.flatten() {
            let Ok(name) = entry.file_name().into_string() else { continue };
            if safe(&name) && !kinds.contains_key(name.as_str()) {
                let _ = folder.remove_file(format!("{PRODUCTS}/{name}/{PRODUCT_INDEX}"));
                let _ = folder.remove_dir(format!("{PRODUCTS}/{name}"));
            }
        }
    }

    /// Appends the record files of one step, in their order, as adjacent sequence numbers, and
    /// confirms them with one durable mark: nothing may grant or act on any of them before this
    /// returns `Ok` (plans/fv/jobs.md §4.6). It costs far fewer flushes than one
    /// [`Project::append`] for each file. Gives how many files are durable, also with an error
    /// (they are in the project order then, not confirmed). Not for heads: it does not make the
    /// index of the products.
    pub fn append_group(&self, group: RecordGroup) -> (usize, Result<(), ProjectError>) {
        self.group(group, true)
    }

    /// [`Project::append_group`] with no durable mark: the state that a process stop before the
    /// mark leaves (the crash-point tests).
    pub fn append_group_unmarked(&self, group: RecordGroup) -> (usize, Result<(), ProjectError>) {
        self.group(group, false)
    }

    fn group(&self, group: RecordGroup, mark: bool) -> (usize, Result<(), ProjectError>) {
        if let Some(mut overlay) = self.overlay() {
            let files = group.files.len();
            for (stream, items) in group.files {
                overlay.records.extend(items.into_iter().map(|item| (stream, item)));
            }
            return (files, Ok(()));
        }
        match self.sequencer() {
            Ok(mut sequencer) => sequencer.append_group(&self.writer, group, mark),
            Err(e) => (0, Err(e)),
        }
    }

    fn sequencer(&self) -> Result<std::sync::MutexGuard<'_, Sequencer>, ProjectError> {
        self.require_writer()?
            .sequencer
            .lock()
            .map_err(|_| ProjectError::Record("the sequencer was poisoned by a panic".into()))
    }

    /// Writes a file once under `folder/name` of the project (for example `run/jobs/<id>/job.toml`).
    pub fn write_once(&self, folder: &str, name: &str, bytes: &[u8]) -> Result<(), ProjectError> {
        if let Some(mut overlay) = self.overlay() {
            let path = format!("{folder}/{name}");
            if overlay.files.contains_key(&path) || self.writer.folder().exists(&path) {
                return Err(ProjectError::NameUsed(path));
            }
            overlay.files.insert(path, bytes.to_vec());
            return Ok(());
        }
        self.require_writer()?;
        self.writer.write_once(folder, name, bytes).map(|_| ())
    }

    /// Reads a file of the project folder.
    pub fn read_file(&self, path: &str) -> Result<Vec<u8>, ProjectError> {
        if let Some(bytes) = self.overlay().and_then(|o| o.files.get(path).cloned()) {
            return Ok(bytes);
        }
        self.writer.folder().read(path).map_err(ProjectError::storage("read a project file"))
    }

    fn write_revision_with(writer: &Writer, revision: &Revision) -> Result<ContentHash, ProjectError> {
        let text = toml::to_string(revision).map_err(|e| ProjectError::Record(e.to_string()))?;
        let hash = plain_hash(text.as_bytes());
        let (folder, name) = revision_path(&hash);
        writer.write_once(&folder, &name, text.as_bytes())?;
        Ok(hash)
    }

    /// Writes a revision manifest (durable before any head names it) and gives its name.
    pub fn write_revision(&self, revision: &Revision) -> Result<ContentHash, ProjectError> {
        if let Some(mut overlay) = self.overlay() {
            let text = toml::to_string(revision).map_err(|e| ProjectError::Record(e.to_string()))?;
            let hash = plain_hash(text.as_bytes());
            let (folder, name) = revision_path(&hash);
            overlay.files.insert(format!("{folder}/{name}"), text.into_bytes());
            return Ok(hash);
        }
        self.require_writer()?;
        Self::write_revision_with(&self.writer, revision)
    }

    /// Reads a revision manifest, checked against its name.
    pub fn read_revision(&self, hash: &ContentHash) -> Result<Revision, ProjectError> {
        let (folder, name) = revision_path(hash);
        let bytes = self.read_file(&format!("{folder}/{name}"))?;
        if plain_hash(&bytes) != *hash {
            return Err(ProjectError::Damaged(format!("revision {hash} does not match its name")));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| ProjectError::Damaged(format!("revision {hash} is not UTF-8")))?;
        Revision::parse(text).map_err(|e| ProjectError::Record(format!("revision {hash}: {e}")))
    }

    /// Reads the recovery set.
    pub fn replay(&self) -> Result<Replay, ProjectError> {
        let mut replay = replay::replay(self.writer.folder())?;
        self.add_dry_records(&mut replay, &|_| true);
        Ok(replay)
    }

    /// The records of `streams` alone, in the project-wide order, with the same accepted prefix
    /// and confirmation as [`Project::replay`] gives them: the order of every stream is checked
    /// from the names, and only the bodies of `streams` are read (pxc-pxo4: a page of a query
    /// reads the heads, not the whole log). A dry project adds its own records of `streams`
    /// (pxc-44s2: it read the whole log for each, four times in the estimate before a run).
    pub fn replay_of(&self, streams: &[Stream]) -> Result<Replay, ProjectError> {
        let mut replay = replay::replay_streams(self.writer.folder(), streams)?;
        self.add_dry_records(&mut replay, &|s| streams.contains(s));
        Ok(replay)
    }

    /// The listing of the recovery set ([`Log`]): its order is checked from the names, and no
    /// record body is read.
    pub fn log(&self) -> Result<Log, ProjectError> {
        let folder = self.writer.folder();
        replay::log(folder, !folder.is_dir(RUN), false)
    }

    /// The records of `streams` that `log` lists, in the project-wide order, each typed from the
    /// text of its file and given to `visit`; a few files are in memory at a time, never the
    /// whole stream. A dry project gives its own records of `streams` after them.
    pub fn read_log<T, E>(
        &self,
        log: &Log,
        streams: &[Stream],
        visit: &mut dyn FnMut(Stream, T) -> Result<(), E>,
    ) -> Result<(), E>
    where
        T: serde::de::DeserializeOwned + Send,
        E: From<ProjectError>,
    {
        log.read(self.writer.folder(), streams, visit)?;
        let own: Vec<(Stream, toml::Table)> = self.overlay().map_or_else(Vec::new, |o| {
            o.records.iter().filter(|(s, _)| streams.contains(s)).cloned().collect()
        });
        for (stream, item) in own {
            let record =
                toml::Value::Table(item).try_into().map_err(|e| ProjectError::Record(e.to_string()))?;
            visit(stream, record)?;
        }
        Ok(())
    }

    /// The records of a dry project ([`Project::open_dry`]) of the streams `wanted` takes, after
    /// the accepted ones, in the newest epoch, confirmed: numbered from the end of the accepted
    /// prefix of that epoch, so every read numbers them alike.
    fn add_dry_records(&self, replay: &mut Replay, wanted: &dyn Fn(&Stream) -> bool) {
        let Some(overlay) = self.overlay() else { return };
        let epoch = replay.last_epoch();
        let last = replay.epochs.get(&epoch).map_or(0, |e| e.accepted_through);
        for (seq, (stream, item)) in (last + 1..).zip(&overlay.records) {
            if wanted(stream) {
                replay.entries.push(replay::Entry {
                    epoch,
                    seq,
                    stream: *stream,
                    item: item.clone(),
                    confirmed: true,
                });
            }
        }
    }

    /// The current revision ([`Project::current_revision`]) from a read of the heads alone.
    pub fn current_head(&self) -> Result<(ContentHash, Revision), ProjectError> {
        self.current_revision(&self.replay_of(&[Stream::Heads])?)
    }

    /// The current revision: the one of the newest accepted head with a revision. A read-only
    /// process takes only confirmed heads.
    pub fn current_revision(&self, replay: &Replay) -> Result<(ContentHash, Revision), ProjectError> {
        // A dry project's own records are confirmed in its replay.
        let confirmed_only = self.authority.is_none() && self.overlay.is_none();
        let head = replay
            .entries
            .iter()
            .rev()
            .filter(|e| e.stream == Stream::Heads && (e.confirmed || !confirmed_only))
            .find_map(|e| {
                let head: HeadRecord = toml::Value::Table(e.item.clone()).try_into().ok()?;
                head.revision
            })
            .ok_or_else(|| ProjectError::Damaged("the project has no head".into()))?;
        Ok((head, self.read_revision(&head)?))
    }
}

impl ProjectError {
    fn from_io(e: io::Error) -> Self {
        ProjectError::Storage { op: "open the project folder", source: e }
    }
}

impl From<io::Error> for ProjectError {
    fn from(e: io::Error) -> Self {
        ProjectError::from_io(e)
    }
}
