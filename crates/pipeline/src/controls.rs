//! The internal GPU concurrency controls of the depth work (plans/fv/jobs.md §4.7 "GPU slots",
//! the decision rule; row M4-10). They are not user settings (owner, row 1 of pxc-m8j: work
//! splitting and memory controls are not offered): the depth trial of M4-DEPTH sets them per
//! run through the environment, and its measurements set the defaults.
//!
//! - Items in flight per depth task (`PARALLAXCRAFT_DEPTH_ITEMS_IN_FLIGHT`, 1 or 2): the items of
//!   a depth task group that run at the same time, each on its own stream of submissions, so the
//!   transfers and CPU steps of one overlap the compute of the other (plans/fv/platform.md §3.10
//!   rule 5); two only when the GPU memory of the task holds both items. Not built yet: no task
//!   reads [`DepthControls::items_in_flight`], and a group task runs its items one after another.
//! - Depth tasks per GPU (`PARALLAXCRAFT_DEPTH_TASKS_PER_GPU`, 1 or 2): the leases of the device
//!   that depth tasks ([`crate::task::TaskKind::shares_device`]) may hold at the same time. GPU
//!   tasks in flight already overlap their CPU parts (pxc-87j: the lease covers the device part
//!   only), so a second depth task per GPU means two device leases at once. Any other GPU task
//!   holds the device alone.
//!
//! Both keep the execution profile: they change scheduling and transfers, never the arithmetic,
//! the precision, the reduction order or the tile plan (plans/plan.md §4.3 "Execution profile"),
//! so they are not in any key. The concurrency cases of `gpu_kernels_match_cpu_reference` check
//! that on each depth kernel; a mode becomes a default only after they pass on the device class.
//! Default: one and one. The M4-03 benchmark of two depth tasks per GPU (pxc-diy0, plans/fv/jobs.md
//! §4.7) showed the same GPU busy time with two leases as with one, so one stays.

/// The environment variable of the items in flight per depth task.
pub const ITEMS_IN_FLIGHT_VAR: &str = "PARALLAXCRAFT_DEPTH_ITEMS_IN_FLIGHT";
/// The environment variable of the depth tasks per GPU.
pub const TASKS_PER_GPU_VAR: &str = "PARALLAXCRAFT_DEPTH_TASKS_PER_GPU";

/// The controls of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthControls {
    /// 1 or 2.
    pub items_in_flight: u32,
    /// 1 or 2.
    pub tasks_per_gpu: u32,
}

impl Default for DepthControls {
    fn default() -> Self {
        Self { items_in_flight: 1, tasks_per_gpu: 1 }
    }
}

impl DepthControls {
    /// The controls from the environment of this process (a runner inherits its worker's). An
    /// absent or unreadable value is the default: a control is never a reason for a run to fail.
    pub fn from_env() -> Self {
        let read = |var: &str| match std::env::var(var).ok().as_deref().map(str::trim) {
            Some("2") => 2,
            _ => 1,
        };
        Self { items_in_flight: read(ITEMS_IN_FLIGHT_VAR), tasks_per_gpu: read(TASKS_PER_GPU_VAR) }
    }
}
