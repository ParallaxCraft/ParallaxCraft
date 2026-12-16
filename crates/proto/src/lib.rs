#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Protocol envelopes (plans/fv/platform.md §3.3 row `parallaxcraft-proto`, §3.9). In MVP-00:
//! the messages between a worker and its runner processes, one JSON object per line on the
//! runner's standard input and output. The worker checks the protocol and build version of a
//! runner before it gives it a task. The `Transport` trait between client and engine comes
//! with the node process (M2); FV uses the in-process client.

#[cfg(not(target_family = "wasm"))]
pub mod confine;

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

use parallaxcraft_types::{ChainStatus, ItemResult, ItemSpec};
use serde::{Deserialize, Serialize};

/// The version of the runner protocol.
pub const RUNNER_PROTOCOL: u32 = 1;

/// The longest line of a runner's answer (the results of a batch stay far below it). The line of
/// a task has no fixed limit: a task can name every pair of the photo set, so the runner takes
/// what the machine holds.
pub const MAX_LINE: u64 = 16 << 20;

/// A message from the worker to a runner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "msg", rename_all = "snake_case", deny_unknown_fields)]
pub enum ToRunner {
    /// The first message: the runner answers with its own versions.
    Hello { protocol: u32, build: String },
    /// Run one task.
    Task(Box<TaskMessage>),
    /// Stop the task of this attempt (a cancel or a retirement).
    Cancel { attempt: String },
}

/// A task for a runner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskMessage {
    /// A name of the attempt, unique in the project (`<job>-<attempt>`).
    pub attempt: String,
    /// The node, for temporary names.
    pub node: String,
    /// The project folder whose store the task uses (the runner never writes records).
    pub store: String,
    pub kind: String,
    pub kind_version: u32,
    pub items: Vec<String>,
    /// Of a batch with item specs: the spec of each item; the runner reads the batch's item
    /// manifest back from its output and reports the item results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub item_specs: Vec<ItemSpec>,
    /// Input artifact names (64 hex digits).
    pub inputs: Vec<String>,
    pub params: BTreeMap<String, String>,
    /// For a segment of a chain, its index (from 1): the runner reads the chain status from
    /// the output state and reports it.
    #[serde(default)]
    pub segment: Option<u32>,
    /// The read roots of a job that keeps a client's rights: the task opens a source folder
    /// only through the handle of the root that holds it. Empty: the job has the rights of the
    /// user who runs the app.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub confine: Vec<KeptRoot>,
    /// The write roots of a job that keeps a client's rights: an export task opens the folder of
    /// its staging place only through the handle of the root that holds it. `None`: the job has
    /// the rights of the user who runs the app.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confine_write: Option<Vec<KeptRoot>>,
    /// The CPU slots of the attempt's reservation: the size of the thread pool the task runs
    /// in (plans/fv/platform.md §3.10 rule 4). No result depends on it.
    #[serde(default = "one_thread")]
    pub threads: u32,
    /// The execution profile of the attempt's variant (`cpu`, `gpu:gpu`).
    #[serde(default = "cpu_profile")]
    pub profile: String,
    /// The place of the attempt's variant among the variants of its profile, from 0
    /// (`TaskSpec::profile_index`).
    #[serde(default)]
    pub variant: u32,
    /// The `gpu` setting of the attempt (`auto`, `off`, a device; on a node with several GPUs the
    /// one device of its GPU slot): a GPU variant opens this device.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub gpu: String,
    /// The lock file of the device that a GPU variant holds for its device part (plans/speed.md
    /// §S3 "Who holds the GPU when"). Empty: the runner holds the flag of its own process only.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub gpu_lock: String,
    /// The scratch cache of the worker (plans/fv/platform.md §3.10 rule 6). None: no cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scratch: Option<Scratch>,
}

/// The scratch cache of a worker: its folder and the user's settings of its size limit and of
/// the free space it leaves on its disk, in bytes (`None`: sized from the disk,
/// `parallaxcraft_store::scratch::ScratchCache::open_on_disk`). A saved computation only: no
/// result depends on it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scratch {
    pub path: String,
    #[serde(default)]
    pub limit: Option<u64>,
    #[serde(default)]
    pub reserve: Option<u64>,
}

fn one_thread() -> u32 {
    1
}

fn cpu_profile() -> String {
    "cpu".into()
}

/// A root of a client's rights as a job keeps it (app subplan §3.5 "The engine checks access
/// too"): the canonical path and the stored identity of the directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeptRoot {
    pub path: String,
    /// `<device>:<file id>:<creation time in ns>` in hex, `-` for a part the file system does
    /// not give.
    pub identity: String,
}

/// A message from a runner to its worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "msg", rename_all = "snake_case", deny_unknown_fields)]
#[expect(
    clippy::large_enum_variant,
    reason = "one message a task end, made and written to the pipe at once: its size in memory costs nothing"
)]
pub enum FromRunner {
    Hello {
        protocol: u32,
        build: String,
    },
    /// The end of a task.
    End {
        attempt: String,
        /// Boxed: an output with its item results is far larger than the other messages.
        outcome: Box<Outcome>,
        /// The wall time of the task, in milliseconds (a run report, plans/speed.md §S7).
        #[serde(default)]
        wall_ms: u64,
        /// The CPU time of the runner process during the task, in milliseconds; absent where
        /// the platform gives no process clock.
        #[serde(default)]
        cpu_ms: Option<u64>,
        /// The GPU time of the task, in milliseconds: the device's time of its GPU passes in
        /// the warm runner where the device timed them, else their pass time; absent for a task
        /// that ran no GPU variant.
        #[serde(default)]
        gpu_ms: Option<u64>,
        /// Of `gpu_ms`, the pass time of the loops the device did not time (an upper bound of
        /// their device time); 0 where it timed every loop.
        #[serde(default)]
        gpu_pass_ms: Option<u64>,
        /// The execution profile of the variant that ran (`cpu`, `gpu:gpu`), from the task.
        #[serde(default)]
        variant: Option<String>,
        /// Bytes read from the store and the sources, and bytes published (plans/fv/jobs.md §4.9).
        #[serde(default)]
        read_bytes: u64,
        #[serde(default)]
        written_bytes: u64,
        /// The runner's peak resident memory during the task (its high-water mark reset at the
        /// task's start); absent where it cannot be reset.
        #[serde(default)]
        peak_memory_bytes: Option<u64>,
        /// The runner's resident memory at the task's start (its high-water mark just after the
        /// reset); absent with no peak.
        #[serde(default)]
        base_memory_bytes: Option<u64>,
        /// The device opening and first pipeline compilations the task paid, in milliseconds.
        #[serde(default)]
        startup_ms: Option<u64>,
        /// The task's file work: files created, flushes and their time, and all its time in file
        /// work, in milliseconds summed over its threads (a run report).
        #[serde(default)]
        files_created: u64,
        #[serde(default)]
        syncs: u64,
        #[serde(default)]
        sync_ms: u64,
        #[serde(default)]
        io_ms: u64,
        /// The time the task waited for the device and held it, in milliseconds; 0 for a task
        /// that never took the device.
        #[serde(default)]
        device_wait_ms: u64,
        #[serde(default)]
        device_ms: u64,
        /// The device bytes the runner keeps after the task for a later one (a kind's kept
        /// device index, plans/fv/platform.md §3.6 "Warm runners"): counted against the node's
        /// GPU memory while the runner is idle.
        #[serde(default)]
        kept_gpu_bytes: u64,
    },
}

/// The outcome of a task in a runner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    /// The name of the published output artifact; for a segment, the chain status that its
    /// state carries.
    Output {
        output: String,
        #[serde(default)]
        chain: Option<ChainStatus>,
        /// The statistics of the attempt: counters by name, beside the output, never in it
        /// (`parallaxcraft_jobs::TaskStats`).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        stats: BTreeMap<String, u64>,
        /// Of a batch with item specs: the result of each item, from its item manifest.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        items: Vec<ItemResult>,
    },
    /// A failure: `class` is one of `error`, `resource`, `source_changed`,
    /// `source_unreadable`, `storage`, `damaged_output` (`code` is the damaged name),
    /// `unrepresentable`, `cancelled`, `unknown_kind`.
    Failure { class: String, code: String, detail: String },
}

/// Writes one message as a line and flushes it.
pub fn write_line<T: Serialize>(out: &mut impl Write, message: &T) -> io::Result<()> {
    let mut line = serde_json::to_vec(message).map_err(io::Error::other)?;
    line.push(b'\n');
    out.write_all(&line)?;
    out.flush()
}

/// Reads one message line; `Ok(None)` at end of input. A line longer than `limit` bytes or a
/// message that does not parse is an error.
pub fn read_line<T: for<'de> Deserialize<'de>>(
    input: &mut impl BufRead,
    limit: u64,
) -> io::Result<Option<T>> {
    let mut line = Vec::new();
    let mut limited = io::Read::take(&mut *input, limit.saturating_add(1));
    let n = limited.read_until(b'\n', &mut line)?;
    if n == 0 {
        return Ok(None);
    }
    if line.len() as u64 > limit {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a protocol line is too long"));
    }
    serde_json::from_slice(&line).map(Some).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
