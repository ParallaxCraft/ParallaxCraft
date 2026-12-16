//! The layout of a project (`docs/project-format.md` is the normative text; D20).
//!
//! A project is two entries side by side: the head file `<name>.pxc` and the data folder
//! `<name>.files/`. The data folder holds the document (`project/`), the products
//! (`products/`), the completion records (`cache/`), reports and export records, the job
//! system's working state (`run/`), and the lock. Paths below are relative to the data folder.

use std::fmt;

pub use parallaxcraft_types::project_path::{
    DATA_FOLDER_EXTENSION, HEAD_FILE_EXTENSION, ProjectPaths, check_project_name, path_rule,
};
/// The fixed name of the single-instance lock file. It is never removed or replaced.
pub const LOCK_FILE: &str = "lock";
/// The document: heads, revisions, leases and the copy of the head file.
pub const DOCUMENT: &str = "project";
/// The copy of the head file in the data folder: it ties the folder to its head file, and a
/// retry of the creation writes the head file from it.
pub const HEAD_COPY: &str = "project/head.toml";
/// Heads: `project/heads/<epoch>-<seq>.toml`.
pub const HEADS: &str = "project/heads";
/// Revision manifests, named by their content: `project/revisions/ab/<hash>.toml`.
pub const REVISIONS: &str = "project/revisions";
/// Leases, one for each epoch: `project/leases/<epoch>.toml`.
pub const LEASES: &str = "project/leases";
/// The products: the content-hash store (`products/artifacts/`) and the index by kind
/// (`products/<kind>/products.toml`).
pub const PRODUCTS: &str = "products";
/// The index of the products of one kind in the current revision, in `products/<kind>/`.
pub const PRODUCT_INDEX: &str = "products.toml";
/// Completion and repair records, retirements of bindings.
pub const CACHE: &str = "cache";
/// Export intents, staging records, outcomes.
pub const EXPORTS: &str = "exports";
/// Quality reports.
pub const REPORTS: &str = "reports";
/// The job system's working state. Deletable when no job runs or is paused.
pub const RUN: &str = "run";
/// The job folders: `run/jobs/<job id>/`.
pub const JOBS: &str = "run/jobs";
/// Request records.
pub const REQUESTS: &str = "run/requests";
/// Durable marks: `run/marks/<epoch>-<seq>.toml`.
pub const MARKS: &str = "run/marks";
/// Clean-up batches and quarantine decisions.
pub const CLEANUP: &str = "run/cleanup";
/// The allocated recovery reserve.
pub const RESERVE_FILE: &str = "run/reserve";
/// Temporary files before publication (the store's and the writer's).
pub const TMP: &str = parallaxcraft_store::TMP;
/// Damaged files that the host moved out of the store.
pub const QUARANTINE: &str = parallaxcraft_store::QUARANTINE;
/// The content-hash store of the artifacts.
pub const ARTIFACTS: &str = parallaxcraft_store::ARTIFACTS;

/// The folders that a new project has (the store adds its own).
pub const FOLDERS: &[&str] = &[
    DOCUMENT, HEADS, REVISIONS, LEASES, PRODUCTS, CACHE, EXPORTS, REPORTS, RUN, JOBS, REQUESTS, MARKS,
    CLEANUP,
];

/// The folders of `run/` that an open for writing makes again when they are missing.
pub const RUN_FOLDERS: &[&str] = &[RUN, JOBS, REQUESTS, MARKS, CLEANUP];

/// A part of the folder of one job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum JobPart {
    /// Stage plan records.
    Plans,
    /// The attempt ledger: grants, retirements, attempt ends, task ends.
    Attempts,
    /// Job decisions: created, pause, resume, cancel, stage done, end.
    State,
}

impl JobPart {
    #[cfg(feature = "native")]
    const ALL: [JobPart; 3] = [JobPart::Plans, JobPart::Attempts, JobPart::State];

    fn folder(self) -> &'static str {
        match self {
            JobPart::Plans => "plans",
            JobPart::Attempts => "attempts",
            JobPart::State => "state",
        }
    }
}

/// A stream of sequenced records. Each record file of a stream is named by its epoch and
/// its first sequence number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stream {
    /// Request records (also of requests that end before a job is created).
    Requests,
    /// Heads: the publication decisions, each with its new revision or with none.
    Heads,
    /// Completion and repair records, and retirements of bindings.
    Cache,
    /// Export intents, staging records, and outcomes.
    Exports,
    /// Clean-up batches and quarantine decisions.
    Cleanup,
    /// A part of the folder of one job.
    Job { job: u64, part: JobPart },
}

impl Stream {
    /// The folder of the stream, relative to the data folder.
    pub fn folder(&self) -> String {
        match self {
            Stream::Requests => REQUESTS.into(),
            Stream::Heads => HEADS.into(),
            Stream::Cache => CACHE.into(),
            Stream::Exports => EXPORTS.into(),
            Stream::Cleanup => CLEANUP.into(),
            Stream::Job { job, part } => format!("{JOBS}/{job}/{}", part.folder()),
        }
    }

    #[cfg(feature = "native")]
    pub(crate) fn fixed() -> [Stream; 5] {
        [Stream::Requests, Stream::Heads, Stream::Cache, Stream::Exports, Stream::Cleanup]
    }

    /// Whether the stream is part of the job system's working state (`run/`), which can be
    /// deleted when no job runs or is paused.
    pub fn in_run(&self) -> bool {
        matches!(self, Stream::Requests | Stream::Cleanup | Stream::Job { .. })
    }

    #[cfg(feature = "native")]
    pub(crate) fn of_job(job: u64) -> impl Iterator<Item = Stream> {
        JobPart::ALL.into_iter().map(move |part| Stream::Job { job, part })
    }
}

impl fmt::Display for Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.folder())
    }
}

/// The name of a record file: `<epoch>-<first>.toml`, or `<epoch>-<first>-<count>.toml` for a
/// batch of more than one record.
pub fn record_file_name(epoch: u64, first: u64, count: u64) -> String {
    if count == 1 { format!("{epoch}-{first}.toml") } else { format!("{epoch}-{first}-{count}.toml") }
}

/// Parses a record file name into (epoch, first, count). Numbers are canonical decimals; the
/// epoch and the first number start at 1, and a batch has a count of 2 or more.
pub fn parse_record_file_name(name: &str) -> Option<(u64, u64, u64)> {
    let stem = name.strip_suffix(".toml")?;
    let mut parts = stem.split('-');
    let epoch = parallaxcraft_types::u64_text::parse(parts.next()?)?;
    let first = parallaxcraft_types::u64_text::parse(parts.next()?)?;
    let count = match parts.next() {
        None => 1,
        Some(c) => parallaxcraft_types::u64_text::parse(c).filter(|c| *c >= 2)?,
    };
    if parts.next().is_some() || epoch == 0 || first == 0 {
        return None;
    }
    Some((epoch, first, count))
}

/// The name of a lease file.
pub fn lease_file_name(epoch: u64) -> String {
    format!("{epoch}.toml")
}

/// The folder and file name of a revision manifest.
pub fn revision_path(hash: &parallaxcraft_types::ContentHash) -> (String, String) {
    let hex = hash.to_hex();
    (format!("{REVISIONS}/{}", hex.get(..2).unwrap_or("00")), format!("{hex}.toml"))
}
