//! Export publication to user paths and the recovery of an open export intent (plans/fv/jobs.md
//! §4.6 "Export publication"; plans/plan.md §3.4 "Exports to user paths"; the protected paths
//! of plans/fv/platform.md §3.4). An export is written to the disk once (owner, pxc-j5t6 choice
//! B): its tasks write the files at a staging name beside the destination, and only the host
//! moves them into place. The store keeps no copy.
//!
//! One operation `<job>/<step id>/<n>` publishes the files of one export step:
//!
//! 1. Before the first task of the step ([`Coordinator::open_export`]), the checks before any
//!    write: the destination is an absolute path, not a link; its folder is on a local file
//!    system; the destination, staging, and backup names are no protected path (internal project
//!    storage, a source file or folder of a revision, a name that another open intent reserves,
//!    the output of another export of the job); an existing destination needs the replace
//!    permission, and an existing output folder may be replaced only when it holds exactly the
//!    files of an earlier export of this project to it.
//! 2. `intent`: the destination and its folder's identity, the replace permission, the old
//!    output that may be replaced (identity, files, checked hashes), and the staging and backup
//!    names, unique to the operation. Every task of the step gets the staging path
//!    ([`parallaxcraft_types::EXPORT_STAGING_PARAM`]) and writes its files there: a single file at
//!    the staging name, or the files of a folder at that name, each under a name of its attempt
//!    first, flushed, then under its own name.
//! 3. When the step's tasks have their ends and the set passed its check ([`Coordinator::
//!    publish_export`]): what the tasks left beside the set (the partial files of attempts that
//!    stopped) is removed, the staged object is read back and checked against the hashes of the
//!    checked set, and its folder is flushed.
//! 4. `staged`: the identity of the staged object, its files with their checked hashes, and the
//!    limits of its input, before any move.
//! 5. [`Coordinator::resolve_export`], the same code for the live host and for recovery: the
//!    old output moves to the backup name with no replacement and is checked; the staged
//!    object is checked again and published with no replacement; the folder is flushed;
//!    `published`; then the checked backup is removed. A cancel that is durable before the
//!    publication undoes the replacement and publishes nothing; after it, the export stays.
//!
//! Recovery: an intent with no `staged` record published nothing. While its job goes on, it stays
//! open: its tasks write again under new attempts, and step 3 removes what the stopped ones left.
//! When its job is cancelled or ended, or its step ended with no publication, the files at its
//! staging name are removed (the name is reserved for this operation, and only its tasks write
//! there) and it ends `refused`. With a `staged` record the files decide: the staged object still
//! at its name (not published: go on, or undo after a cancel); gone, with the destination holding
//! its identity and hashes and the backup as the intent says (published: flush again and record
//! the outcome); anything else pauses the job and keeps every file. Equal bytes prove nothing:
//! only identities and checked hashes do. An intent with a `staged` record and no outcome gives the
//! job no final result. The destination is never half-written: only a whole, checked object is
//! moved to its name.
//!
//! Choices where the plan is silent (MVP): the names are `.<name>.pxc-staging-<op>` and
//! `.<name>.pxc-backup-<op>` (`/` in the op written as `-`) in the destination's folder; the
//! partial file of an attempt is `<staging>.part-<attempt>` (a single file) or
//! `.<file>.part-<attempt>` in the staging folder; the replace permission of a single file covers
//! any regular file that is not protected; a staged set whose files are not those of the checked
//! set when the host reads them back ends the step with no publication (its files are removed);
//! a run of the step again writes them again.
//!
//! A job that keeps a client's rights (the `rights` table of its request, app subplan §3.5 "The
//! engine checks access too") writes only through the handle of the kept write root that holds
//! the destination folder, the host and its tasks alike: the root must still be the directory
//! that the job was given, by its stored identity, and the rest of the path is resolved inside
//! it, so a link that changed after the plan cannot lead a write out of the root. Every write is
//! a move of a new object to a free name in that folder, never a write into an existing file: a
//! replaced destination that has a hard link outside the root keeps the bytes of that link. A job
//! with the rights of the user opens the folder by its path.

use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use cap_std::fs::Dir;
use craft_atomic_publish::{PublishError, publish_no_replace, sync_dir};
use parallaxcraft_artifact::PlainHasher;
use parallaxcraft_jobs::{JobId, PauseReason, StageOutcome};
use parallaxcraft_project::revision::PathText;
use parallaxcraft_project::{Stream, layout};
use parallaxcraft_proto::KeptRoot;
use parallaxcraft_proto::confine::{open_in_roots, resolved};
use parallaxcraft_types::ContentHash;
use serde::{Deserialize, Serialize};

use crate::{CoordError, Coordinator};

/// The identity of a file or folder (volume and file id): stable across a move on one volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectId {
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub volume: u64,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub file: u64,
}

impl From<craft_atomic_publish::Identity> for ObjectId {
    fn from(i: craft_atomic_publish::Identity) -> Self {
        Self { volume: i.volume, file: i.file }
    }
}

/// A file of an export: its name in the output folder (empty for a single-file export) and its
/// checked hash.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportEntry {
    pub name: String,
    pub hash: ContentHash,
}

/// The old output that an intent may replace, as it was checked before the intent: a file (one
/// entry with the empty name) or a folder of files.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OldOutput {
    pub id: ObjectId,
    pub files: Vec<ExportEntry>,
}

/// An export intent: durable before the first task of the step, so before any write.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportIntent {
    pub op: String,
    pub job: JobId,
    pub stage: String,
    pub destination: PathText,
    pub replace: bool,
    /// The identity of the destination's folder.
    pub parent: ObjectId,
    /// The old output that the replacement moves to the backup name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old: Option<OldOutput>,
    pub staging: String,
    pub backup: String,
}

impl ExportIntent {
    fn destination_path(&self) -> Option<PathBuf> {
        self.destination.to_os().map(PathBuf::from)
    }

    /// The staging path that the tasks of the step write at.
    pub fn staging_path(&self) -> Option<PathBuf> {
        Some(self.destination_path()?.parent()?.join(&self.staging))
    }
}

/// The checked staged set of an operation, as its `staged` record gives it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedSet {
    /// The identity of the staged object (the file, or the folder of the files).
    pub id: ObjectId,
    /// A multi-file export into an output folder of its own.
    pub folder: bool,
    /// The checked files, sorted by name (one file with the empty name for a single file).
    pub files: Vec<ExportEntry>,
    /// The limits of a partial input: the stage ends `partial` after the publication.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limits: Vec<String>,
}

/// An export record (`exports/`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub enum ExportRecord {
    Intent(Box<ExportIntent>),
    /// The staged set, checked, before any move.
    Staged {
        op: String,
        set: Box<StagedSet>,
    },
    /// The publication took place (only after this record).
    Published {
        op: String,
    },
    /// The operation ended with nothing published (a cancel, a step that ended with no
    /// publication, a staged set that failed its check, or a job that ended).
    Refused {
        op: String,
        reason: String,
    },
}

impl ExportRecord {
    fn op(&self) -> &str {
        match self {
            ExportRecord::Intent(i) => &i.op,
            ExportRecord::Staged { op, .. }
            | ExportRecord::Published { op }
            | ExportRecord::Refused { op, .. } => op,
        }
    }
}

/// The end of an export operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExportOutcome {
    Published,
    Refused(String),
}

/// One export operation, as its records give it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportOp {
    pub intent: ExportIntent,
    pub staged: Option<StagedSet>,
    pub outcome: Option<ExportOutcome>,
}

impl ExportOp {
    /// The stage end of a published export: `ok`, or `partial` with the limits of its input.
    pub fn stage_outcome(&self) -> StageOutcome {
        let published = self.result();
        match self.staged.as_ref().map(|s| s.limits.as_slice()) {
            Some([]) | None => StageOutcome::Ok { published },
            Some(limits) => StageOutcome::Partial { published, limits: limits.to_vec() },
        }
    }

    /// The real output paths, in name order: the destination for a single file, else each
    /// file in the destination folder (a fallback name included, as the stage wrote it).
    pub fn paths(&self) -> Vec<PathBuf> {
        let (Some(destination), Some(staged)) = (self.intent.destination_path(), &self.staged) else {
            return Vec::new();
        };
        if !staged.folder {
            return vec![destination];
        }
        staged.files.iter().map(|f| destination.join(&f.name)).collect()
    }

    /// The published result: the hash of a single file, or of the file list of a folder.
    pub fn result(&self) -> Option<ContentHash> {
        let staged = self.staged.as_ref()?;
        Some(match staged.files.as_slice() {
            [single] if !staged.folder => single.hash,
            files => {
                let mut h = PlainHasher::new();
                for f in files {
                    h.update(f.name.as_bytes());
                    h.update(&[0]);
                    h.update(f.hash.to_hex().as_bytes());
                    h.update(b"\n");
                }
                h.finish()
            }
        })
    }
}

/// The fold of the `exports/` stream.
#[derive(Clone, Debug, Default)]
pub struct Exports {
    ops: Vec<ExportOp>,
}

impl Exports {
    /// Applies one durable record; a record that does not follow is a storage error.
    pub fn apply(&mut self, record: &ExportRecord) -> Result<(), String> {
        if let ExportRecord::Intent(i) = record {
            if self.op(&i.op).is_some() {
                return Err(format!("a second intent of export {}", i.op));
            }
            self.ops.push(ExportOp { intent: (**i).clone(), staged: None, outcome: None });
            return Ok(());
        }
        let op = record.op().to_string();
        let o = self.ops.iter_mut().find(|o| o.intent.op == op).ok_or(format!("no intent of export {op}"))?;
        if o.outcome.is_some() {
            return Err(format!("export {op} has its outcome"));
        }
        match record {
            ExportRecord::Intent(_) => {}
            ExportRecord::Staged { set, .. } if o.staged.is_none() => o.staged = Some((**set).clone()),
            ExportRecord::Staged { .. } => return Err(format!("export {op} is staged twice")),
            ExportRecord::Published { .. } if o.staged.is_some() => {
                o.outcome = Some(ExportOutcome::Published)
            }
            ExportRecord::Published { .. } => {
                return Err(format!("export {op} is published with no staging"));
            }
            ExportRecord::Refused { reason, .. } => o.outcome = Some(ExportOutcome::Refused(reason.clone())),
        }
        Ok(())
    }

    pub fn ops(&self) -> &[ExportOp] {
        &self.ops
    }

    pub fn op(&self, op: &str) -> Option<&ExportOp> {
        self.ops.iter().find(|o| o.intent.op == op)
    }

    /// The operations of a job with no outcome.
    pub fn open_of(&self, job: JobId) -> impl Iterator<Item = &ExportOp> {
        self.ops.iter().filter(move |o| o.intent.job == job && o.outcome.is_none())
    }

    /// The open operation of a step, if there is one.
    pub fn open_step(&self, job: JobId, stage: &str) -> Option<&ExportOp> {
        self.open_of(job).find(|o| o.intent.stage == stage)
    }
}

/// What opening the export operation of a step gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Opened {
    /// The staging path that the tasks of the step write at.
    Staging(PathBuf),
    /// Refused before any write: the step ends with no publication.
    Refused(String),
}

/// What an export step ends with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Exported {
    /// Published: the stage end it gives (`ok`, or `partial` with the limits of its input).
    Published(StageOutcome),
    /// Nothing published, and the operation has its outcome.
    Refused(String),
    /// The job pauses; the intent may stay open (no final result).
    Paused(PauseReason, String),
    /// An intent with no staged set while its step goes on: nothing to do yet.
    Open,
}

/// What is at a name of the destination's folder.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Found {
    Absent,
    /// A regular file or a folder of regular files: identity and checked files.
    Object(ObjectId, Vec<ExportEntry>),
    /// Something else (a link, a folder with another kind of entry, an unreadable entry).
    Other(String),
}

/// The most bytes of a file that one step of its hash holds: enough to split over the threads.
const HASH_PART: usize = 16 << 20;

fn hash_file(dir: &Dir, name: &str) -> io::Result<(ObjectId, ContentHash)> {
    let mut file = dir.open(name)?;
    let id = craft_atomic_publish::identity(&file)?.into();
    let mut hasher = PlainHasher::new();
    let len = usize::try_from(file.metadata()?.len()).unwrap_or(HASH_PART);
    let mut buf = vec![0u8; len.clamp(1 << 16, HASH_PART)];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(buf.get(..n).unwrap_or_default());
    }
    Ok((id, hasher.finish()))
}

/// Inspects `name` in `dir` with no link followed: a file (one entry with the empty name) or a
/// folder of regular files, with the identity and the hash of each file.
fn inspect(dir: &Dir, name: &str) -> Found {
    let _check = tracing::info_span!("export.check", name).entered();
    let meta = match dir.symlink_metadata(name) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Found::Absent,
        Err(e) => return Found::Other(format!("cannot be read: {e}")),
    };
    if meta.file_type().is_symlink() {
        return Found::Other("a link".into());
    }
    if meta.is_file() {
        return match hash_file(dir, name) {
            Ok((id, hash)) => Found::Object(id, vec![ExportEntry { name: String::new(), hash }]),
            Err(e) => Found::Other(format!("cannot be read: {e}")),
        };
    }
    if !meta.is_dir() {
        return Found::Other("neither a regular file nor a folder".into());
    }
    let read = || -> io::Result<Result<(ObjectId, Vec<ExportEntry>), String>> {
        let sub = dir.open_dir(name)?;
        let id = craft_atomic_publish::identity(&sub)?.into();
        let mut names = Vec::new();
        for entry in sub.entries()? {
            let entry = entry?;
            let Ok(file) = entry.file_name().into_string() else {
                return Ok(Err("holds a name that is not UTF-8".into()));
            };
            let meta = sub.symlink_metadata(&file)?;
            if !meta.is_file() {
                return Ok(Err(format!("holds {file}, which is not a regular file")));
            }
            names.push(file);
        }
        // The files of a large set are hashed side by side (a camera export with its photos).
        use rayon::prelude::*;
        let mut files = names
            .into_par_iter()
            .map(|file| hash_file(&sub, &file).map(|(_, hash)| ExportEntry { name: file, hash }))
            .collect::<io::Result<Vec<_>>>()?;
        files.sort();
        Ok(Ok((id, files)))
    };
    match read() {
        Ok(Ok((id, files))) => Found::Object(id, files),
        Ok(Err(why)) => Found::Other(why),
        Err(e) => Found::Other(format!("cannot be read: {e}")),
    }
}

/// Removes an object of ours (a staged object or a backup): a file, or a folder of files.
fn remove_object(dir: &Dir, name: &str) -> io::Result<()> {
    let meta = dir.symlink_metadata(name)?;
    if !meta.is_dir() {
        return dir.remove_file(name);
    }
    let sub = dir.open_dir(name)?;
    for entry in sub.entries()? {
        sub.remove_file(entry?.file_name())?;
    }
    drop(sub);
    dir.remove_dir(name)
}

/// The names in `dir` of the partial files that attempts left beside the single staged file
/// `staging` (`<staging>.part-<attempt>`).
fn partial_files(dir: &Dir, staging: &str) -> io::Result<Vec<String>> {
    let prefix = format!("{staging}.part-");
    let mut names = Vec::new();
    for entry in dir.entries()? {
        if let Ok(name) = entry?.file_name().into_string()
            && name.starts_with(&prefix)
        {
            names.push(name);
        }
    }
    Ok(names)
}

/// Removes what the tasks of an operation left at its staging names: the partial files of
/// attempts beside a single staged file, and with `keep`, every file of a staging folder whose
/// name is not one of `keep` (partial files and scratch parts); without `keep`, the staged object
/// itself too. Only regular files and a folder of regular files are removed; anything else at the
/// staging name is left and reported.
fn remove_leftovers(dir: &Dir, staging: &str, keep: Option<&[ExportEntry]>) -> Result<(), String> {
    let failed = |e: io::Error| format!("{staging}: {e}");
    for name in partial_files(dir, staging).map_err(failed)? {
        dir.remove_file(&name).map_err(failed)?;
    }
    let meta = match dir.symlink_metadata(staging) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(failed(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(format!("{staging} is a link, which no task of the export made"));
    }
    match keep {
        None => match remove_object(dir, staging) {
            Ok(()) => Ok(()),
            Err(e) => Err(failed(e)),
        },
        Some(keep) if meta.is_dir() => {
            let sub = dir.open_dir(staging).map_err(failed)?;
            for entry in sub.entries().map_err(failed)? {
                let name = entry.map_err(failed)?.file_name();
                let wanted = name.to_str().is_some_and(|n| keep.iter().any(|f| f.name == n));
                if !wanted && sub.symlink_metadata(&name).map_err(failed)?.is_file() {
                    sub.remove_file(&name).map_err(failed)?;
                }
            }
            Ok(())
        }
        Some(_) => Ok(()),
    }
}

/// One of the two paths is the other or inside it.
fn overlaps(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// The protected paths of an export (plans/fv/platform.md §3.4), canonical.
struct Protected {
    project: PathBuf,
    /// Internal project storage.
    internal: Vec<PathBuf>,
    /// Whole source folders, and listed source files.
    sources: Vec<PathBuf>,
    /// Names that other open intents reserve, and the outputs of other exports of the job.
    reserved: Vec<(PathBuf, String)>,
}

impl Protected {
    fn conflict(&self, path: &Path) -> Option<String> {
        let path = resolved(path);
        if self.project.starts_with(&path) {
            return Some(format!("{} holds the project", path.display()));
        }
        if let Some(i) = self.internal.iter().find(|i| path.starts_with(i)) {
            return Some(format!("{} is internal project storage ({})", path.display(), i.display()));
        }
        if let Some(s) = self.sources.iter().find(|s| overlaps(&path, s)) {
            return Some(format!(
                "{} is or holds a source file of the project ({})",
                path.display(),
                s.display()
            ));
        }
        if let Some((_, why)) = self.reserved.iter().find(|(r, _)| overlaps(&path, r)) {
            return Some(format!("{} is {why}", path.display()));
        }
        None
    }
}

fn names_of(destination: &Path, op: &str) -> Option<(String, String)> {
    let name = destination.file_name()?.to_str()?;
    let tag = op.replace('/', "-");
    Some((format!(".{name}.pxc-staging-{tag}"), format!(".{name}.pxc-backup-{tag}")))
}

/// A path names a plain place: absolute, with no `.` or `..` part.
fn plain_absolute(path: &Path) -> bool {
    path.is_absolute()
        && path
            .components()
            .all(|c| matches!(c, Component::RootDir | Component::Normal(_) | Component::Prefix(_)))
}

impl Coordinator {
    /// Makes an export record durable (a durable step of the stop hook) and applies it.
    fn write_export(&mut self, label: &str, record: ExportRecord) -> Result<(), CoordError> {
        self.step(label)?;
        self.project.append(&Stream::Exports, std::slice::from_ref(&record))?;
        self.exports.apply(&record).map_err(CoordError::Record)
    }

    /// The protected paths for an export of `job`, besides the operation `op` itself.
    fn protected(&self, job: JobId, op: &str) -> Result<Protected, CoordError> {
        // The data folder `<name>.files` and the head file `<name>.pxc` beside it (D20).
        let project = resolved(self.project.path());
        let mut internal: Vec<PathBuf> = layout::FOLDERS.iter().map(|f| project.join(f)).collect();
        for f in [
            layout::ARTIFACTS,
            layout::TMP,
            layout::QUARANTINE,
            layout::LOCK_FILE,
            layout::RESERVE_FILE,
            layout::HEAD_COPY,
        ] {
            internal.push(project.join(f));
        }
        internal.push(resolved(self.project.head_path()));
        // Source files of every revision that a head names (retained and newer revisions; the
        // pinned revisions of active and paused jobs are among them).
        let mut sources = Vec::new();
        for hash in self.retained_revisions()? {
            let revision = self.project.read_revision(&hash)?;
            for source in revision.blocks.iter().flat_map(|b| &b.sources) {
                let Some(root) = revision.folder_path(source).and_then(|p| p.to_os()).map(PathBuf::from)
                else {
                    continue;
                };
                let root = resolved(&root);
                if source.files.is_empty() {
                    sources.push(root);
                } else {
                    sources.extend(source.files.iter().filter_map(|f| f.to_os()).map(|f| root.join(f)));
                }
            }
        }
        sources.sort();
        sources.dedup();
        let mut reserved = Vec::new();
        for o in self.exports.ops().iter().filter(|o| o.intent.op != op) {
            let Some(dest) = o.intent.destination_path() else { continue };
            let dest = resolved(&dest);
            if o.outcome.is_none() {
                let parent = dest.parent().map(Path::to_path_buf).unwrap_or_default();
                let why = format!("reserved by the open export {}", o.intent.op);
                reserved.push((parent.join(&o.intent.staging), why.clone()));
                reserved.push((parent.join(&o.intent.backup), why.clone()));
                reserved.push((dest, why));
            } else if o.intent.job == job && o.outcome == Some(ExportOutcome::Published) {
                reserved
                    .push((dest, format!("the output of another export of this job ({})", o.intent.stage)));
            }
        }
        Ok(Protected { project, internal, sources, reserved })
    }

    /// The staging path of the open export operation of a step, if it has one: what the tasks of
    /// its plan rounds write at.
    pub(crate) fn export_staging(&self, job: JobId, stage: &str) -> Option<PathBuf> {
        self.exports
            .open_step(job, stage)
            .filter(|o| o.staged.is_none())
            .and_then(|o| o.intent.staging_path())
    }

    /// Opens the export operation of a step before its first task (steps 1 and 2 of the module
    /// text): the checks before any write, then the intent. An open intent of the step with no
    /// staged set is kept (a restart before its tasks ended). `dry`: a plan with no write (the
    /// preflight): the checks run and the staging path is given, with no intent and no folder made.
    pub(crate) fn open_export(
        &mut self,
        job: JobId,
        stage: &str,
        destination: &Path,
        replace: bool,
        dry: bool,
    ) -> Result<Opened, CoordError> {
        if let Some(path) = self.export_staging(job, stage) {
            return Ok(Opened::Staging(path));
        }
        let refuse = |reason: String| Ok(Opened::Refused(reason));
        if !plain_absolute(destination) {
            return refuse(format!("{} is not an absolute path", destination.display()));
        }
        let (Some(parent), Some(name)) =
            (destination.parent(), destination.file_name().and_then(|n| n.to_str()))
        else {
            return refuse(format!("{} is not a file path", destination.display()));
        };
        let count =
            self.exports.ops().iter().filter(|o| o.intent.job == job && o.intent.stage == stage).count();
        let op = format!("{job}/{stage}/{}", count + 1);
        let Some((staging, backup)) = names_of(destination, &op) else {
            return refuse(format!("{} has no usable file name", destination.display()));
        };
        // The protected paths before any write, also before the destination folder is made.
        let protected = self.protected(job, &op)?;
        for path in [destination.to_path_buf(), parent.join(&staging), parent.join(&backup)] {
            if let Some(why) = protected.conflict(&path) {
                return refuse(format!("protected path: {why}"));
            }
        }
        if dry {
            return Ok(Opened::Staging(parent.join(&staging)));
        }
        let dir = match self.destination_folder(job, parent, true) {
            Ok(d) => d,
            Err(why) => return refuse(why),
        };
        let parent_id: ObjectId = match craft_atomic_publish::identity(&dir) {
            Ok(i) => i.into(),
            Err(e) => return refuse(format!("the destination folder {}: {e}", parent.display())),
        };
        match craft_atomic_publish::file_system(&dir) {
            Ok(fs) if fs.is_local() => {}
            Ok(fs) => {
                return refuse(format!(
                    "the destination folder {} is on {fs:?}: an export is published only on a local file system",
                    parent.display()
                ));
            }
            Err(e) => return refuse(format!("the destination folder {}: {e}", parent.display())),
        }
        for n in [&staging, &backup] {
            if !matches!(dir.symlink_metadata(n), Err(e) if e.kind() == io::ErrorKind::NotFound) {
                return refuse(format!("the name {n} in {} is in use", parent.display()));
            }
        }
        let old = match inspect(&dir, name) {
            Found::Absent => None,
            Found::Other(why) => return refuse(format!("{} exists and is {why}", destination.display())),
            Found::Object(..) if !replace => {
                return refuse(format!(
                    "{} exists and its replacement is not allowed",
                    destination.display()
                ));
            }
            Found::Object(id, old_files) => {
                let folder = !matches!(old_files.as_slice(), [f] if f.name.is_empty());
                if let Some(f) = old_files.iter().find_map(|f| {
                    protected.conflict(&if folder {
                        destination.join(&f.name)
                    } else {
                        destination.to_path_buf()
                    })
                }) {
                    return refuse(format!("protected path: {f}"));
                }
                if folder && !self.earlier_export(destination, &old_files) {
                    return refuse(format!(
                        "{} holds files that are not the output of an earlier export of this project",
                        destination.display()
                    ));
                }
                Some(OldOutput { id, files: old_files })
            }
        };
        let intent = ExportIntent {
            op,
            job,
            stage: stage.to_string(),
            destination: PathText::from_os(destination.as_os_str()),
            replace,
            parent: parent_id,
            old,
            staging: staging.clone(),
            backup,
        };
        self.write_export("export intent", ExportRecord::Intent(Box::new(intent)))?;
        Ok(Opened::Staging(parent.join(staging)))
    }

    /// Publishes the checked files of an export step (`files`: name and hash; one file with an
    /// empty name is a single-file export), which its tasks wrote at the staging name of its open
    /// intent (steps 3 to 5 of the module text). A publication that took place is not made again.
    pub(crate) fn publish_export(
        &mut self,
        job: JobId,
        stage: &str,
        files: &[(String, ContentHash)],
        limits: &[String],
    ) -> Result<Exported, CoordError> {
        // A durable outcome ends the operation: replay never encodes or publishes again.
        if let Some(done) = self.exports.ops().iter().find(|o| {
            o.intent.job == job && o.intent.stage == stage && o.outcome == Some(ExportOutcome::Published)
        }) {
            return Ok(Exported::Published(done.stage_outcome()));
        }
        let Some(o) = self.exports.open_step(job, stage).cloned() else {
            return Ok(Exported::Refused("the export has no open intent: run the step again".into()));
        };
        let op = o.intent.op.clone();
        if o.staged.is_some() {
            return self.resolve_export(&op);
        }
        let mut checked: Vec<ExportEntry> =
            files.iter().map(|(name, hash)| ExportEntry { name: name.clone(), hash: *hash }).collect();
        checked.sort();
        let folder = !matches!(checked.as_slice(), [f] if f.name.is_empty());
        if folder {
            let valid = |n: &str| !n.is_empty() && n != "." && n != ".." && !n.contains(['/', '\\', '\0']);
            if checked.is_empty()
                || !checked.iter().all(|f| valid(&f.name))
                || checked.windows(2).any(|w| w[0].name == w[1].name)
            {
                return self.discard_export(&op, "the export files have no valid, unique names");
            }
        }
        let intent = o.intent;
        let Some(destination) = intent.destination_path() else {
            return self.discard_export(&op, "the destination path cannot be read");
        };
        let Some(parent) = destination.parent() else {
            return self.discard_export(&op, "the destination is not a file path");
        };
        // 3. What the attempts left beside the set goes; the staged object is read back, checked
        // against the checked set, and made durable.
        self.step("export stage")?;
        let dir = match self.destination_folder(job, parent, false) {
            Ok(d) => d,
            Err(why) => return Ok(Exported::Paused(PauseReason::Storage, format!("staging of {op}: {why}"))),
        };
        if craft_atomic_publish::identity(&dir).ok().map(ObjectId::from) != Some(intent.parent) {
            let why = format!("the destination folder {} is not the one of the intent", parent.display());
            return self.discard_export(&op, &why);
        }
        if let Err(why) = remove_leftovers(&dir, &intent.staging, Some(&checked)) {
            return Ok(Exported::Paused(PauseReason::Storage, format!("staging of {op}: {why}")));
        }
        let id = match inspect(&dir, &intent.staging) {
            Found::Object(id, found) if found == checked => id,
            other => {
                let why = format!("the staged files are not those of the checked set: {other:?}");
                return self.discard_export(&op, &why);
            }
        };
        let durable = (|| -> io::Result<()> {
            if folder {
                sync_dir(&dir.open_dir(&intent.staging)?)?;
            }
            sync_dir(&dir)
        })();
        if let Err(e) = durable {
            return Ok(Exported::Paused(PauseReason::Storage, format!("staging of {op}: {e}")));
        }
        // 4. The staging record, before any move.
        let set = StagedSet { id, folder, files: checked, limits: limits.to_vec() };
        self.write_export("export staged", ExportRecord::Staged { op: op.clone(), set: Box::new(set) })?;
        // 5. Publication, as recovery does it.
        self.resolve_export(&op)
    }

    /// Ends an operation with no staged set and nothing published: the files that its tasks
    /// wrote at its staging name are removed (the name is reserved for it, and only its tasks
    /// write there), then `refused` with `reason`.
    pub(crate) fn discard_export(&mut self, op: &str, reason: &str) -> Result<Exported, CoordError> {
        let Some(o) = self.exports.op(op).cloned() else {
            return Err(CoordError::Record(format!("no export {op}")));
        };
        if o.outcome.is_some() || o.staged.is_some() {
            return self.resolve_export(op);
        }
        let mut reason = reason.to_string();
        let parent = o.intent.destination_path().and_then(|d| d.parent().map(Path::to_path_buf));
        if let Some(parent) = parent {
            let staging = parent.join(&o.intent.staging);
            let removed = match self.destination_folder(o.intent.job, &parent, false) {
                Ok(dir)
                    if craft_atomic_publish::identity(&dir).ok().map(ObjectId::from)
                        == Some(o.intent.parent) =>
                {
                    if self.protected(o.intent.job, op)?.conflict(&staging).is_some() {
                        Err("it is a protected path now".to_string())
                    } else {
                        self.step("export discard")?;
                        remove_leftovers(&dir, &o.intent.staging, None)
                            .and_then(|()| sync_dir(&dir).map_err(|e| e.to_string()))
                    }
                }
                Ok(_) => Err("the destination folder is not the one of the intent".into()),
                // A folder that is gone holds nothing of the export.
                Err(_) if !parent.exists() => Ok(()),
                Err(why) => Err(why),
            };
            if let Err(why) = removed {
                reason.push_str(&format!("; {} is left as it is ({why})", staging.display()));
            }
        }
        self.write_export("export outcome", ExportRecord::Refused { op: op.into(), reason: reason.clone() })?;
        Ok(Exported::Refused(reason))
    }

    /// Ends the open operations of `job` that have no staged set and can have none any more: those
    /// of a step that ended, and all of them when `all` (the job ends or was cancelled).
    pub(crate) fn discard_unstaged(&mut self, job: JobId, all: bool) -> Result<(), CoordError> {
        let ended = |c: &Self, stage: &str| {
            c.jobs.get(&job).and_then(|j| j.stage(stage)).is_none_or(|s| s.end.is_some())
        };
        let open: Vec<(String, String)> = self
            .exports
            .open_of(job)
            .filter(|o| o.staged.is_none())
            .map(|o| (o.intent.op.clone(), o.intent.stage.clone()))
            .collect();
        for (op, stage) in open {
            let cancelled = self.jobs.get(&job).is_some_and(|j| j.cancelled);
            if all || cancelled || ended(self, &stage) {
                let reason = if cancelled {
                    "the job was cancelled before publication"
                } else {
                    "the step ended with no publication"
                };
                self.discard_export(&op, reason)?;
            }
        }
        Ok(())
    }

    /// The write roots that `job` keeps (the `rights` table of `jobs/<id>/job.toml`, as the engine
    /// writes it): `None` for a job with the rights of the user. A request that cannot be read
    /// gives no rights.
    fn write_roots(&self, job: JobId) -> Result<Option<Vec<KeptRoot>>, String> {
        #[derive(Deserialize)]
        struct Kept {
            #[serde(default)]
            write: Vec<KeptRoot>,
        }
        let text = self.request(job).map_err(|e| format!("the request of job {job}: {e}"))?;
        let table: toml::Table = toml::from_str(&String::from_utf8_lossy(&text))
            .map_err(|e| format!("the request of job {job}: {e}"))?;
        let Some(rights) = table.get("rights") else { return Ok(None) };
        let kept = Kept::deserialize(rights.clone()).map_err(|e| format!("the rights of job {job}: {e}"))?;
        Ok(Some(kept.write))
    }

    /// Opens the destination folder `parent` of an export of `job` (with `create`, missing
    /// folders are made): through the kept write root that holds it when the job keeps a
    /// client's rights, else by its path.
    fn destination_folder(&self, job: JobId, parent: &Path, create: bool) -> Result<Dir, String> {
        if let Some(roots) = self.write_roots(job)? {
            return open_in_roots(&roots, &resolved(parent), "the destination folder", create);
        }
        let failed = |e: io::Error| format!("the destination folder {}: {e}", parent.display());
        if create {
            std::fs::create_dir_all(parent).map_err(failed)?;
        }
        Dir::open_ambient_dir(parent, cap_std::ambient_authority()).map_err(failed)
    }

    /// The last published export of this project to `destination` holds exactly `files`.
    fn earlier_export(&self, destination: &Path, files: &[ExportEntry]) -> bool {
        let dest = resolved(destination);
        self.exports
            .ops()
            .iter()
            .rev()
            .filter(|o| o.outcome == Some(ExportOutcome::Published))
            .filter_map(|o| Some((o, o.staged.as_ref().filter(|s| s.folder)?)))
            .find(|(o, _)| o.intent.destination_path().is_some_and(|d| resolved(&d) == dest))
            .is_some_and(|(_, staged)| staged.files == files)
    }

    /// Resolves an export operation from its records and the files it finds (the live host
    /// after the staging record, and recovery): see the module text.
    pub(crate) fn resolve_export(&mut self, op: &str) -> Result<Exported, CoordError> {
        let Some(o) = self.exports.op(op).cloned() else {
            return Err(CoordError::Record(format!("no export {op}")));
        };
        let intent = &o.intent;
        match &o.outcome {
            Some(ExportOutcome::Published) => return Ok(Exported::Published(o.stage_outcome())),
            Some(ExportOutcome::Refused(reason)) => return Ok(Exported::Refused(reason.clone())),
            None => {}
        }
        let pause = |why: String| {
            Ok(Exported::Paused(PauseReason::Export, format!("export {op}: {why}; every file is kept")))
        };
        let Some(staged) = o.staged.clone() else {
            // No staging record: nothing was published. While the job and its step go on, the
            // tasks write on; else the files at the staging name are removed.
            let job = self.jobs.get(&intent.job);
            let step_ended = job.and_then(|j| j.stage(&intent.stage)).is_none_or(|s| s.end.is_some());
            if job.is_some_and(|j| j.cancelled) {
                return self.discard_export(op, "the job was cancelled before publication");
            }
            if job.is_none_or(|j| j.ended) || step_ended {
                return self.discard_export(op, "the step ended with no publication");
            }
            return Ok(Exported::Open);
        };
        let staged_id = staged.id;
        let cancelled = self.jobs.get(&intent.job).is_some_and(|j| j.cancelled);
        let Some(destination) = intent.destination_path() else {
            return pause("the destination path cannot be read".into());
        };
        let (Some(parent), Some(name)) =
            (destination.parent(), destination.file_name().and_then(|n| n.to_str()))
        else {
            return pause("the destination is not a file path".into());
        };
        let dir = match self.destination_folder(intent.job, parent, false) {
            Ok(d) => d,
            Err(why) => return pause(why),
        };
        if craft_atomic_publish::identity(&dir).ok().map(ObjectId::from) != Some(intent.parent) {
            return pause(format!(
                "the destination folder {} is not the one of the intent",
                parent.display()
            ));
        }
        let protected = self.protected(intent.job, op)?;
        for path in [destination.clone(), parent.join(&intent.staging), parent.join(&intent.backup)] {
            if let Some(why) = protected.conflict(&path) {
                return pause(format!("protected path: {why}"));
            }
        }
        #[derive(PartialEq)]
        enum State {
            Absent,
            Staged,
            Old,
            Other(String),
        }
        let classify = |found: Found| match found {
            Found::Absent => State::Absent,
            Found::Object(id, files) if id == staged_id && files == staged.files => State::Staged,
            Found::Object(id, files)
                if intent.old.as_ref().is_some_and(|old| old.id == id && old.files == files) =>
            {
                State::Old
            }
            Found::Object(..) => State::Other("an object that is not ours".into()),
            Found::Other(why) => State::Other(why),
        };
        let s = classify(inspect(&dir, &intent.staging));
        let mut d = classify(inspect(&dir, name));
        let mut b = classify(inspect(&dir, &intent.backup));
        let has_old = intent.old.is_some();
        let describe = |s: &State| match s {
            State::Absent => "absent".to_string(),
            State::Staged => "the staged output".into(),
            State::Old => "the old output".into(),
            State::Other(why) => why.clone(),
        };
        let states = |d: &State, b: &State| {
            format!("staging: {}, destination: {}, backup: {}", describe(&s), describe(d), describe(b))
        };
        let published = s == State::Absent && d == State::Staged && (!has_old || b == State::Old);
        if !published {
            if s != State::Staged || !matches!(d, State::Absent | State::Old) {
                return pause(format!("the files cannot be explained ({})", states(&d, &b)));
            }
            if cancelled {
                // A durable cancel before the publication: undo the replacement, publish
                // nothing, and remove the staged object (checked: ours).
                if d == State::Absent && b == State::Old {
                    self.step("export restore")?;
                    match publish_no_replace(&dir, &intent.backup, &dir, name) {
                        Ok(()) => {}
                        Err(PublishError::Exists) => {
                            return pause("the destination appeared during the restore".into());
                        }
                        Err(e) => {
                            return Ok(Exported::Paused(
                                PauseReason::Storage,
                                format!("restore of {op}: {e}"),
                            ));
                        }
                    }
                    d = classify(inspect(&dir, name));
                    if d != State::Old {
                        return pause(format!(
                            "the restored output does not match the intent ({})",
                            describe(&d)
                        ));
                    }
                } else if !(d == State::Old && b == State::Absent) && has_old {
                    return pause(format!("the old output cannot be restored ({})", states(&d, &b)));
                }
                if let Err(e) = remove_object(&dir, &intent.staging).and_then(|()| sync_dir(&dir)) {
                    return Ok(Exported::Paused(PauseReason::Storage, format!("cancel of {op}: {e}")));
                }
                let reason = "the job was cancelled before publication".to_string();
                self.write_export(
                    "export outcome",
                    ExportRecord::Refused { op: op.into(), reason: reason.clone() },
                )?;
                return Ok(Exported::Refused(reason));
            }
            if has_old && d == State::Old && b == State::Absent {
                // The preparation: the old output moves to the backup name and is checked.
                self.step("export backup")?;
                match publish_no_replace(&dir, name, &dir, &intent.backup) {
                    Ok(()) => {}
                    Err(PublishError::Exists) => return pause("the backup name is in use".into()),
                    Err(e) => {
                        return Ok(Exported::Paused(PauseReason::Storage, format!("backup of {op}: {e}")));
                    }
                }
                b = classify(inspect(&dir, &intent.backup));
                d = classify(inspect(&dir, name));
                if b != State::Old {
                    // Not the old output of the intent: move it back if the name is free.
                    if d == State::Absent {
                        let _ = publish_no_replace(&dir, &intent.backup, &dir, name);
                    }
                    return pause(format!("the old output changed ({})", states(&d, &b)));
                }
                if let Err(e) = sync_dir(&dir) {
                    return Ok(Exported::Paused(PauseReason::Storage, format!("backup of {op}: {e}")));
                }
            }
            if d != State::Absent || (has_old && b != State::Old) {
                return pause(format!("the destination is not ready for publication ({})", states(&d, &b)));
            }
            // The last checks, the publication, and the outcome: one step of the coordinator.
            if self.jobs.get(&intent.job).is_some_and(|j| j.cancelled) {
                return pause("a cancel came during the publication".into());
            }
            // With an old output its checks and its move came after the check of the staged object,
            // which is then made again; with none, nothing came between (both names are free).
            if has_old && classify(inspect(&dir, &intent.staging)) != State::Staged {
                return pause("the staged object changed before publication".into());
            }
            self.step("export publish")?;
            match publish_no_replace(&dir, &intent.staging, &dir, name) {
                Ok(()) => {}
                Err(PublishError::Exists) => {
                    return pause("the destination appeared during the export".into());
                }
                Err(e) => {
                    return Ok(Exported::Paused(PauseReason::Storage, format!("publication of {op}: {e}")));
                }
            }
        }
        // The publication took place: its durability, then the outcome.
        self.step("export flush")?;
        if let Err(e) = self.fault("export flush").and_then(|()| sync_dir(&dir)) {
            // A failed flush is a storage error, never a confirmed write (plans/fv/platform.md
            // §3.4): the intent stays open, with no outcome and no final result of the job.
            return Ok(Exported::Paused(PauseReason::Storage, format!("flush of {}: {e}", parent.display())));
        }
        self.write_export("export outcome", ExportRecord::Published { op: op.into() })?;
        self.remove_backup(op)?;
        Ok(Exported::Published(o.stage_outcome()))
    }

    /// Removes the backup of a published replacement, only after the outcome is durable and
    /// only while it is the checked old output and no protected path; a backup that changed or
    /// became protected is kept. Recovery runs it again for a stop before the removal.
    pub(crate) fn remove_backup(&mut self, op: &str) -> Result<(), CoordError> {
        let Some(o) = self.exports.op(op) else { return Ok(()) };
        let (Some(old), Some(ExportOutcome::Published)) = (&o.intent.old, &o.outcome) else { return Ok(()) };
        let (intent, old) = (o.intent.clone(), old.clone());
        let Some(destination) = intent.destination_path() else { return Ok(()) };
        let Some(parent) = destination.parent() else { return Ok(()) };
        let Ok(dir) = self.destination_folder(intent.job, parent, false) else { return Ok(()) };
        if craft_atomic_publish::identity(&dir).ok().map(ObjectId::from) != Some(intent.parent) {
            return Ok(());
        }
        match inspect(&dir, &intent.backup) {
            Found::Object(id, files) if id == old.id && files == old.files => {}
            _ => return Ok(()),
        }
        if self.protected(intent.job, op)?.conflict(&parent.join(&intent.backup)).is_some() {
            return Ok(());
        }
        self.step("export remove backup")?;
        // A failed removal keeps a backup that nothing names: a later recovery tries again.
        let _ = remove_object(&dir, &intent.backup).and_then(|()| sync_dir(&dir));
        Ok(())
    }
}
