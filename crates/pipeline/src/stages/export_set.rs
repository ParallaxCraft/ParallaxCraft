//! The code that the export stages share (MVP-C11, C12, C13; plans/fv/formats.md §7.2 "Staged
//! export", "Export stage contract"): the outcome that an export task gives the engine, the
//! check and the writing of the staged files, the export transform of the bound model frame, and
//! small helpers. It exists once.
//!
//! **One task per export step** (owner decision 2026-12-10, pxc-rzv9): the task [`EXPORT_TASK`]
//! plans the file set, encodes every file and checks the set in memory, and writes the files at
//! the staging place of the step beside the destination ([`Staging`]; an export is written to the
//! disk once, owner decision 2026-12-13, pxc-j5t6): the store keeps no copy of them. Its output is an [`ExportOutcome`]; [`assemble`] turns it into
//! the end of the stage. The ends stay apart: a refusal of the plan, a failed check, the declared
//! outcome `unrepresentable` ([`export_failure`]), and an attempt failure, which the job system
//! retries. The undistorted-images mode of C12 splits its work by photo, and its last task gives
//! the same outcome.
//!
//! A stage of an export writes only at the staging place that the host reserved for it, never at
//! the destination: the engine checks the staged set and publishes it (jobs §4.6 "Export
//! publication").

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::Ordering;

use cap_std::fs::{Dir, OpenOptions};
use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::product::ProductContent;
use parallaxcraft_artifact::{NameRule, PlainHasher};
use parallaxcraft_formats::encode::StagedFile;
use parallaxcraft_formats::{ExportError, ExportTransform};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
pub use parallaxcraft_types::EXPORT_STAGING_PARAM as PARAM_STAGING;
use parallaxcraft_types::{ContentHash, ImageId, Resources};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::c04_model_frame::ModelFrameState;
use crate::stage::{Assembled, ExportFile, ExportSummary, PlannedTask, StageError, StageInputs, get_json};
use crate::task::{TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The name of the task whose output is the [`ExportOutcome`] of the step.
pub const EXPORT_TASK: &str = "export";
/// The container kind of an [`ExportOutcome`].
const OUTCOME_KIND: &str = "export.outcome";

/// The reservation of an export task: the threads that encode, check and write its few files
/// side by side, and the files with their source in memory. The memory is the floor; a kind
/// that knows its size from the plan declares it in [`PARAM_MEMORY`].
pub const EXPORT_RESOURCES: Resources = Resources { cpu: 4, memory: 1 << 30, ..Resources::TASK_DEFAULT };

/// The task parameter that holds the peak memory of an export task, in bytes, from the sizes of
/// its bound products (pxc-xbq1: points × record bytes, pixels × codec bytes, vertices and faces):
/// what admission reserves, and what makes the coordinator pause the job with the shortfall
/// before any grant when the node cannot hold it.
pub const PARAM_MEMORY: &str = "memory";

/// The declared memory of an export task ([`PARAM_MEMORY`]).
pub fn declared_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_MEMORY)?.parse().ok()
}

/// The header of a bound product, read in the plan step of an export to size its task.
pub fn product_header(store: &dyn ArtifactStore, name: &ContentHash) -> Result<ProductContent, StageError> {
    let bytes = store.get(name, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    ProductContent::decode(name, &bytes).map_err(|e| StageError::Invalid(format!("the product {name}: {e}")))
}

/// A usable count of a product header; 0 when the header does not state it.
pub fn usable(content: &ProductContent, key: &str) -> u64 {
    content.usable.get(key).and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// The staging place of an export step beside its destination (plans/fv/jobs.md §4.6 "Export
/// publication"; owner, pxc-j5t6 choice B): an export is written to the disk once. The host
/// reserved the staging name in the step's export intent and gave its path to every task of the
/// step ([`PARAM_STAGING`]); each task writes its files there, under a name of its attempt first,
/// flushed, then under the file's own name. A single-file export is the file at the staging name;
/// a multi-file export is the folder at the staging name with its files. The store keeps no copy:
/// the outcome names each file with the hash of its bytes, and the host checks the files there,
/// records their identity, and moves them into place.
pub struct Staging {
    dir: Dir,
    name: String,
    attempt: String,
    /// The scratch parts of a bounded encoder that this task made ([`EncoderStaging`]): their
    /// names by the hash of their bytes. Removed when the staging place is dropped.
    parts: std::sync::Mutex<Vec<(ContentHash, String)>>,
}

impl std::fmt::Debug for Staging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Staging").field("name", &self.name).finish()
    }
}

/// A storage error of the staging place.
fn staging_error(what: &str, e: std::io::Error) -> TaskFailure {
    TaskFailure::Storage(format!("the export staging place, {what}: {e}"))
}

impl Staging {
    /// The staging place of the task's step, from its [`PARAM_STAGING`].
    pub fn open(input: &TaskInput, env: &dyn TaskEnv) -> Result<Self, TaskFailure> {
        let bad = |detail: &str| TaskFailure::Error { code: "bad_task".into(), detail: detail.into() };
        let path =
            input.params.get(PARAM_STAGING).ok_or_else(|| bad("the task has no export staging place"))?;
        let path = Path::new(path);
        let (Some(folder), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else {
            return Err(bad("the export staging place is not a file path"));
        };
        Ok(Self {
            dir: env.export_folder(folder)?,
            name: name.to_string(),
            attempt: env.scope().attempt().to_string(),
            parts: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// The folder of a multi-file export, made by its first writer.
    fn folder(&self) -> Result<Dir, TaskFailure> {
        match self.dir.create_dir(&self.name) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(staging_error(&self.name, e)),
        }
        // The name is reserved for this export: a link there is not ours and is never followed.
        let meta = self.dir.symlink_metadata(&self.name).map_err(|e| staging_error(&self.name, e))?;
        if !meta.is_dir() {
            return Err(TaskFailure::Storage(format!(
                "the export staging place {} is not a folder",
                self.name
            )));
        }
        self.dir.open_dir(&self.name).map_err(|e| staging_error(&self.name, e))
    }

    /// A writer of the export file `name`; the empty name is the one file of a single-file export.
    pub fn file(&self, name: &str) -> Result<StagedWriter, TaskFailure> {
        let (dir, temporary, last) = if name.is_empty() {
            let dir = self.dir.try_clone().map_err(|e| staging_error("the destination folder", e))?;
            (dir, format!("{}.part-{}", self.name, self.attempt), self.name.clone())
        } else {
            (self.folder()?, format!(".{name}.part-{}", self.attempt), name.to_string())
        };
        let file = dir
            .open_with(&temporary, OpenOptions::new().write(true).create_new(true))
            .map_err(|e| staging_error(&temporary, e))?;
        Ok(StagedWriter {
            file: Some(std::io::BufWriter::with_capacity(STAGED_BUFFER, file)),
            hasher: PlainHasher::new(),
            written: 0,
            flushed_at: 0,
            writeback: None,
            dir,
            temporary,
            name: last,
        })
    }

    /// Writes the whole file `name` and gives the hash of its bytes.
    pub fn write(&self, name: &str, bytes: &[u8]) -> Result<ContentHash, TaskFailure> {
        let mut file = self.file(name)?;
        file.write(bytes)?;
        file.finish()
    }

    /// Reads the written file `name` of a multi-file export back, checked against `hash` (the
    /// check of a split export).
    pub fn read(&self, name: &str, hash: &ContentHash) -> Result<Vec<u8>, TaskFailure> {
        let folder = self.folder()?;
        let bytes = folder.read(name).map_err(|e| staging_error(name, e))?;
        if parallaxcraft_artifact::plain_hash(&bytes) != *hash {
            return Err(TaskFailure::Storage(format!(
                "the staged file {name} is not the one its task wrote"
            )));
        }
        Ok(bytes)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let parts = std::mem::take(self.parts.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner));
        if parts.is_empty() {
            return;
        }
        if let Ok(folder) = self.folder() {
            for (_, name) in parts {
                let _ = folder.remove_file(name);
            }
        }
    }
}

/// A scratch part of a bounded encoder in the staging folder: bytes that a file of the set is
/// assembled from and that are read back once. It is never flushed (it is not an output); the task
/// removes it when it ends, and the host removes any that an attempt that stopped left.
struct PartWriter<'a> {
    staging: &'a Staging,
    file: std::io::BufWriter<cap_std::fs::File>,
    hasher: PlainHasher,
    name: String,
}

impl Write for PartWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(buf)?;
        self.hasher.update(buf.get(..n).unwrap_or_default());
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

impl parallaxcraft_formats::encode::StagingWriter for PartWriter<'_> {
    fn finish(mut self: Box<Self>) -> std::io::Result<ContentHash> {
        self.file.flush()?;
        let hash = self.hasher.finish();
        let mut parts = self.staging.parts.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        parts.push((hash, std::mem::take(&mut self.name)));
        Ok(hash)
    }
}

impl Write for StagedWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        StagedWriter::write(self, buf).map_err(std::io::Error::other)?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl parallaxcraft_formats::encode::StagingWriter for StagedWriter {
    fn finish(self: Box<Self>) -> std::io::Result<ContentHash> {
        StagedWriter::finish(*self).map_err(std::io::Error::other)
    }
}

impl parallaxcraft_formats::encode::Staging for Staging {
    fn create(&self) -> std::io::Result<Box<dyn parallaxcraft_formats::encode::StagingWriter + '_>> {
        let folder = self.folder().map_err(std::io::Error::other)?;
        let name = format!(".scratch-{}-{}", self.attempt, PARTS_OPEN.fetch_add(1, Ordering::Relaxed));
        let file = folder.open_with(&name, OpenOptions::new().write(true).create_new(true))?;
        Ok(Box::new(PartWriter {
            staging: self,
            file: std::io::BufWriter::with_capacity(STAGED_BUFFER, file),
            hasher: PlainHasher::new(),
            name,
        }))
    }

    fn create_file(
        &self,
        name: &str,
    ) -> std::io::Result<Box<dyn parallaxcraft_formats::encode::StagingWriter + '_>> {
        Ok(Box::new(self.file(name).map_err(std::io::Error::other)?))
    }

    fn read(
        &self,
        name: &ContentHash,
        part: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let file = {
            let parts = self.parts.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            parts.iter().find(|(h, _)| h == name).map(|(_, f)| f.clone())
        };
        let file = file.ok_or_else(|| std::io::Error::other(format!("no scratch part {name}")))?;
        let mut file = self.folder().map_err(std::io::Error::other)?.open(file)?;
        let mut hasher = PlainHasher::new();
        let mut buf = vec![0u8; STAGED_BUFFER];
        loop {
            let n = std::io::Read::read(&mut file, &mut buf)?;
            if n == 0 {
                break;
            }
            let bytes = buf.get(..n).unwrap_or_default();
            hasher.update(bytes);
            part(bytes)?;
        }
        if hasher.finish() != *name {
            return Err(std::io::Error::other(format!("the scratch part {name} changed")));
        }
        Ok(())
    }
}

/// A count that keeps the names of the scratch parts of one attempt apart.
static PARTS_OPEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The write buffer of a staged file: few large writes.
const STAGED_BUFFER: usize = 1 << 20;

/// The bytes of a staged file written since the last writeback that start the next one
/// (pxc-3za1). The page cache holds a large export whole until its flush (the kernel's own
/// writeback starts at a tenth of the memory), so the disk wrote nothing while the file was
/// encoded and the whole file at the end: on gopro-415 the encode took 7 s and the flush 14 s
/// after it. A background flush of what was written meanwhile keeps the disk busy while the
/// encoder works, and the last flush waits for the tail only. Large enough that its journal
/// commits are few, small enough that the tail is short.
const WRITEBACK_STEP: u64 = 64 << 20;

/// A file of an export being written at its staging place: hashed as it is written, flushed,
/// and then put under its name (a file that an earlier attempt left there is replaced: the name
/// is reserved for this export, and the host checks every file against the outcome). Dropped
/// before [`StagedWriter::finish`], it removes its partial file.
///
/// A file of more than [`WRITEBACK_STEP`] bytes is flushed in the background as it grows: one
/// flush at a time, on a thread of its own, of what was written before it started. The flush of
/// [`StagedWriter::finish`] is the one that makes the file durable.
pub struct StagedWriter {
    file: Option<std::io::BufWriter<cap_std::fs::File>>,
    hasher: PlainHasher,
    written: u64,
    /// The bytes written when the last background flush started.
    flushed_at: u64,
    /// The background flush in progress.
    writeback: Option<std::thread::JoinHandle<std::io::Result<()>>>,
    dir: Dir,
    temporary: String,
    name: String,
}

impl std::fmt::Debug for StagedWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagedWriter").field("name", &self.name).field("written", &self.written).finish()
    }
}

impl StagedWriter {
    /// Writes the next bytes of the file.
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), TaskFailure> {
        let file = self.file.as_mut().ok_or_else(|| TaskFailure::Storage("a finished staged file".into()))?;
        file.write_all(bytes).map_err(|e| staging_error(&self.temporary, e))?;
        self.hasher.update(bytes);
        self.written += bytes.len() as u64;
        if self.written - self.flushed_at >= WRITEBACK_STEP {
            self.write_back()?;
        }
        Ok(())
    }

    /// Starts a background flush of the bytes written so far, unless one is still running.
    fn write_back(&mut self) -> Result<(), TaskFailure> {
        if self.writeback.as_ref().is_some_and(|w| !w.is_finished()) {
            return Ok(());
        }
        self.join_writeback()?;
        let file = self.file.as_mut().ok_or_else(|| TaskFailure::Storage("a finished staged file".into()))?;
        file.flush().map_err(|e| staging_error(&self.temporary, e))?;
        let handle = file.get_ref().try_clone().map_err(|e| staging_error(&self.temporary, e))?;
        let span = tracing::info_span!("export.writeback", at = self.written);
        self.writeback = Some(std::thread::spawn(move || span.in_scope(|| handle.sync_data())));
        self.flushed_at = self.written;
        Ok(())
    }

    /// Waits for the background flush, if one runs, and gives its error.
    fn join_writeback(&mut self) -> Result<(), TaskFailure> {
        let Some(writeback) = self.writeback.take() else { return Ok(()) };
        let done =
            writeback.join().unwrap_or_else(|_| Err(std::io::Error::other("the flush thread panicked")));
        done.map_err(|e| staging_error(&self.temporary, e))
    }

    /// The bytes written so far.
    pub fn written(&self) -> u64 {
        self.written
    }

    /// Flushes the file, puts it under its name, and gives the hash of its bytes.
    pub fn finish(mut self) -> Result<ContentHash, TaskFailure> {
        self.join_writeback()?;
        let file = self.file.take().ok_or_else(|| TaskFailure::Storage("a finished staged file".into()))?;
        let file = file.into_inner().map_err(|e| staging_error(&self.temporary, e.into_error()))?;
        {
            let _flush = tracing::info_span!("export.flush").entered();
            file.sync_all().map_err(|e| staging_error(&self.temporary, e))?;
        }
        drop(file);
        self.dir.rename(&self.temporary, &self.dir, &self.name).map_err(|e| staging_error(&self.name, e))?;
        self.temporary.clear();
        Ok(self.hasher.finish())
    }
}

impl Drop for StagedWriter {
    fn drop(&mut self) {
        if !self.temporary.is_empty() {
            self.file = None;
            let _ = self.dir.remove_file(&self.temporary);
        }
    }
}

/// The output of the export task of a step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum ExportOutcome {
    /// The plan refused the request: no file was made.
    Refused {
        reason: String,
    },
    /// The source has no content for a file, or the staged set failed its check.
    CheckFailed {
        reason: String,
    },
    Checked(Box<CheckedExport>),
}

/// A checked staged set.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckedExport {
    /// The checked files, with what the result object says about them.
    pub summary: ExportSummary,
    /// The limits of a `partial` input; empty for a complete one.
    pub limits: Vec<String>,
    /// The photos that the files name: checked against their pinned hashes before publication.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub photos: Vec<PhotoLink>,
}

/// A photo that the export links to: where it is and the hash that the orientation pinned.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhotoLink {
    pub image: ImageId,
    pub root: String,
    pub path: String,
    pub hash: ContentHash,
}

/// An input that the task cannot use (the declared stable input error of the export kinds).
pub fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

/// How a failed plan, encoder or check ends the task: a limit of a format is the declared
/// terminal outcome `unrepresentable` (no retry, nothing published); memory that could not be
/// had is a resource end of the attempt (pxc-xbq1: never `wrong_input`); any other end is an
/// input error.
pub fn export_failure(e: ExportError) -> TaskFailure {
    match e {
        ExportError::Unrepresentable(m) => TaskFailure::Unrepresentable(m),
        ExportError::Resource(m) => TaskFailure::Resource(m),
        ExportError::Storage(m) => TaskFailure::Storage(m),
        other => wrong_input(other.to_string()),
    }
}

/// The one task of an export step.
pub fn export_task(
    kind: &'static dyn TaskKind,
    inputs: Vec<ContentHash>,
    params: BTreeMap<String, String>,
) -> PlannedTask {
    PlannedTask {
        name: EXPORT_TASK.into(),
        kind,
        items: vec![],
        item_specs: vec![],
        inputs,
        after: vec![],
        after_items: vec![],
        params,
    }
}

/// Runs `check` on the staged files and writes them at the staging place of the step meanwhile:
/// the check reads the bytes in memory, and the hashes that the writes give are those of the same
/// bytes. Gives what the check gave and the files with their hashes in the order of `staged`. The
/// files of a set that fails its check are named by no outcome, so they are never published; the
/// host removes them with the export operation.
pub fn check_and_write<T: Send>(
    staging: &Staging,
    staged: &[StagedFile],
    check: impl FnOnce() -> T + Send,
) -> Result<(T, Vec<(String, ContentHash)>), TaskFailure> {
    let write = |f: &StagedFile| -> Result<(String, ContentHash), TaskFailure> {
        Ok((f.name.clone(), staging.write(&f.name, &f.bytes)?))
    };
    let (checked, files) = rayon::join(
        || tracing::info_span!("check").in_scope(check),
        || {
            let _write = tracing::info_span!("export.write").entered();
            staged.par_iter().map(write).collect::<Vec<_>>()
        },
    );
    Ok((checked, files.into_iter().collect::<Result<_, _>>()?))
}

/// Publishes the outcome of an export task: its output. Its files are at the staging place, not
/// in the store, so it references none.
pub fn put_outcome(env: &dyn TaskEnv, outcome: &ExportOutcome) -> Result<ContentHash, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let json =
        parallaxcraft_types::canonical::to_canonical_json(outcome).map_err(|e| encode(e.to_string()))?;
    let mut writer = ContainerWriter::new(OUTCOME_KIND, 1).map_err(|e| encode(e.to_string()))?;
    writer.chunk(1, 1, json).map_err(|e| encode(e.to_string()))?;
    let (_, bytes) = writer.finish().map_err(|e| encode(e.to_string()))?;
    Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
}

/// Reads the outcome of an export task, checked.
pub fn read_outcome(store: &dyn ArtifactStore, name: &ContentHash) -> Result<ExportOutcome, TaskFailure> {
    get_json(store, name, OUTCOME_KIND)
}

/// The end of an export stage from the outcome of its export task. `before`: the checks that
/// belong right before the publication, also when the outcome is of an earlier run.
pub fn assemble(
    inputs: &StageInputs<'_>,
    before: impl FnOnce(&CheckedExport) -> Result<(), StageError>,
) -> Result<Assembled, StageError> {
    let output = inputs
        .tasks
        .iter()
        .find(|t| t.name == EXPORT_TASK)
        .and_then(|t| t.output)
        .ok_or_else(|| StageError::Invalid("the export task has no output".into()))?;
    let export = match read_outcome(inputs.store, &output)? {
        ExportOutcome::Refused { reason } => return Ok(Assembled::NoValidSolution { reason }),
        ExportOutcome::CheckFailed { reason } => {
            return Ok(Assembled::NoValidSolution { reason: format!("export check failed: {reason}") });
        }
        ExportOutcome::Checked(export) => export,
    };
    if export.summary.files.is_empty() {
        return Ok(Assembled::NoValidSolution { reason: "the checked set has no file".into() });
    }
    before(&export)?;
    Ok(Assembled::Export {
        files: export.summary.files.into_iter().map(|(name, hash)| ExportFile { name, hash }).collect(),
        limits: export.limits,
    })
}

/// The export transform of the bound model frame (formats §3.8): the model frame, `s = 1`,
/// `d = 0`, and `Q` the rotation that maps the internal frame of the component to the model
/// frame, `Qᵀ` of the work volume (the **Q trap**: `Q_formats = Qᵀ_sparse`).
pub fn model_frame_transform(state: &ModelFrameState) -> Result<ExportTransform, TaskFailure> {
    let rotation = state.frame.rotation().to_rotation_matrix();
    let m = rotation.matrix();
    let transform = ExportTransform {
        scale: 1.0,
        rotation: [
            [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
            [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
            [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
        ],
        shift: [0.0; 3],
    };
    transform.validate_proper().map_err(|e| wrong_input(e.to_string()))?;
    Ok(transform)
}
