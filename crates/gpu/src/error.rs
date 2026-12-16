//! The typed errors of GPU work (plans/fv/platform.md §3.6, the last bullet; plans/fv/jobs.md
//! §4.3, the rule for resource errors): out of memory moves a task to its next variant, a lost
//! device runs the same variant again on a new device, a cancel ends the attempt.

/// Why GPU work gave no result.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GpuError {
    /// The device could not allocate the memory of the work: a resource error of the task's
    /// size (the next variant).
    #[error("the GPU ran out of memory: {0}")]
    OutOfMemory(String),
    /// The work does not fit a limit of the baseline profile (a buffer or a dispatch): a
    /// resource error of the task's size, like out of memory.
    #[error("the work does not fit the GPU limits: {0}")]
    TooLarge(String),
    /// The device was lost, or stopped answering within the deadline of a pass: a node-side
    /// error (the same variant again, after the runner made a new device).
    #[error("the GPU device was lost: {0}")]
    DeviceLost(String),
    /// A cancel came; submitted work finished before this was returned.
    #[error("cancelled")]
    Cancelled,
    /// The kernel is wrong for the device: a shader that does not compile, a binding that does
    /// not validate. A bug, never retried as a resource error.
    #[error("GPU kernel error: {0}")]
    Kernel(String),
}
