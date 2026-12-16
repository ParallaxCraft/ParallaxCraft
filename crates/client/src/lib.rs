#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The client interface of the engine (plans/fv/platform.md §3.3 row `parallaxcraft-client`):
//! execute a command and get its result object. FV uses the in-process implementation in
//! `parallaxcraft-engine`; the remote one over a transport comes with the node process (M2).
//! It does not depend on the engine.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub use parallaxcraft_commands::WorkflowSource;
pub use parallaxcraft_commands::{
    CloudPoint, CloudSpread, Command, CommandResult, FileRow, ImageQuality, ImageRow, ImageSort, JobRow,
    MAX_REGION_PIXELS, OrientedCamera, ProductRow, Query, QueryResult, RasterInfo, RasterRegion, RegionAsk,
    SensorRow, SensorSetupRow, Status, StatusView, SupportCounts, SurfaceFace, Switch, TermRow,
    ThresholdChoice, UpView, VolumeNumbers, WorkVolumeView, component_frame,
};

/// A client of the engine.
pub trait EngineClient {
    /// Executes a command. Every outcome, also a refusal, is a result object.
    fn execute(&mut self, command: Command) -> CommandResult;

    /// Answers a read-only query, in bounded pages where it can return many items. Every
    /// outcome, also a refusal, is a result object.
    fn query(&mut self, query: Query) -> QueryResult;
}

/// A status snapshot of the job that runs, with its place in the order of the job system
/// (app subplan §3.5 "Job state shown"): the host epoch and a sequence number in that epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub epoch: u64,
    pub seq: u64,
    /// The job state as a result object (status `running` before its end).
    pub result: CommandResult,
}

impl Snapshot {
    /// Whether this snapshot is newer than `other`. A new epoch is newer; numbers of
    /// different epochs are never compared.
    pub fn newer_than(&self, other: &Snapshot) -> bool {
        self.epoch > other.epoch || (self.epoch == other.epoch && self.seq > other.seq)
    }
}

/// The control of the job that runs in this process: a front end that waits for a command
/// in one thread pauses or cancels it from another, and reads its progress (app subplan §3.5
/// "Job control in the first version"). A pause or a cancel answers in the command's result,
/// when the job system has made it durable.
#[derive(Debug, Default)]
pub struct JobControl {
    /// Set: the run cancels its job.
    pub cancel: Arc<AtomicBool>,
    /// Set: the run pauses its job.
    pub pause: Arc<AtomicBool>,
    latest: Mutex<Option<Snapshot>>,
}

impl JobControl {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Clears the requests and the snapshot before a new command.
    pub fn reset(&self) {
        self.cancel.store(false, Ordering::SeqCst);
        self.pause.store(false, Ordering::SeqCst);
        if let Ok(mut latest) = self.latest.lock() {
            *latest = None;
        }
    }

    pub fn request_pause(&self) {
        self.pause.store(true, Ordering::SeqCst);
    }

    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Keeps a snapshot unless a newer one is kept already.
    pub fn publish(&self, snapshot: Snapshot) {
        if let Ok(mut latest) = self.latest.lock()
            && latest.as_ref().is_none_or(|l| snapshot.newer_than(l))
        {
            *latest = Some(snapshot);
        }
    }

    /// The newest snapshot.
    pub fn latest(&self) -> Option<Snapshot> {
        self.latest.lock().ok().and_then(|l| l.clone())
    }
}
