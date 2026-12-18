//! The memory budget of a view (app subplan §6.6; owner ruling 2026-12-08: no fixed count of
//! points, faces or tie points): how many vertices a view holds follows the machine, both the
//! GPU memory its vertex buffers fill and the CPU memory its layers keep. Where a product does
//! not fit, the view shows an even sample of it and says so (`crate::products`).
//!
//! wgpu reports no device memory, so the GPU part is the GPU memory budget of the node (the
//! Preferences setting, else the table by device type; plans/fv/jobs.md §4.7 "GPU slots"), given
//! by the host that opened the device. The CPU part is read from the system each time a product
//! starts to be read: half of what it could give then, so the app and the jobs beside it keep
//! room.

use crate::render::FACE_VERTEX_BYTES;

/// What a vertex costs the CPU side of a view: the vertex in `f64` with its colour (32 bytes),
/// the id of its item (8 bytes, a cloud point's key) and the normal of a face vertex (4 bytes).
pub const CPU_VERTEX_BYTES: u64 = 44;

/// The GPU memory of a device the host knows nothing about: the table's value for a device that
/// is not discrete (`parallaxcraft_gpu::device::memory_budget`).
pub const UNKNOWN_GPU_BYTES: u64 = 2 << 30;

/// The memory a view may fill.
#[derive(Clone, Copy, Debug)]
pub struct ViewMemory {
    /// The GPU bytes its vertex buffers may take.
    pub gpu: u64,
    /// The CPU memory the system could give now, where it says (read when a product starts to
    /// be read).
    pub available: fn() -> Option<u64>,
}

impl Default for ViewMemory {
    fn default() -> Self {
        Self { gpu: UNKNOWN_GPU_BYTES, available: available_memory }
    }
}

impl ViewMemory {
    /// The vertices a view may hold now, of all its products together: what the GPU budget
    /// holds at [`FACE_VERTEX_BYTES`] a vertex (the largest), and half the available CPU memory at
    /// [`CPU_VERTEX_BYTES`] a vertex; with no reading of the CPU memory, the GPU part alone.
    pub fn vertices(&self) -> u64 {
        let gpu = self.gpu / FACE_VERTEX_BYTES;
        (self.available)().map_or(gpu, |free| gpu.min(free / 2 / CPU_VERTEX_BYTES))
    }
}

/// The memory the system could give now (Linux: `MemAvailable` of `/proc/meminfo`).
#[cfg(target_os = "linux")]
pub fn available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// The memory the system could give now (macOS, Windows, FreeBSD: through `sysinfo`).
#[cfg(all(not(target_os = "linux"), not(target_arch = "wasm32")))]
pub fn available_memory() -> Option<u64> {
    use sysinfo::{MemoryRefreshKind, RefreshKind, System};
    if !sysinfo::IS_SUPPORTED_SYSTEM {
        return None;
    }
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    Some(system.available_memory()).filter(|&free| free > 0)
}

/// The web build reads no system memory: the GPU budget alone.
#[cfg(target_arch = "wasm32")]
pub fn available_memory() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The budget follows the memory it is given, GPU or CPU, whichever holds fewer vertices;
    /// it is no constant.
    #[test]
    fn the_vertex_budget_follows_the_gpu_and_cpu_memory() {
        let gpu_only = ViewMemory { gpu: 160 << 20, available: || None };
        assert_eq!(gpu_only.vertices(), (160 << 20) / FACE_VERTEX_BYTES);
        let roomy = ViewMemory { gpu: 160 << 20, available: || Some(64 << 30) };
        assert_eq!(roomy.vertices(), (160 << 20) / FACE_VERTEX_BYTES, "the GPU holds fewer");
        let tight = ViewMemory { gpu: 16 << 30, available: || Some(800 << 20) };
        assert_eq!(tight.vertices(), (400 << 20) / CPU_VERTEX_BYTES, "half the free CPU memory");
    }
}
