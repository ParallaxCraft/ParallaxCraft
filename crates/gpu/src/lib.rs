#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The GPU base of ParallaxCraft (plans/speed.md §S3; plans/fv/platform.md §3.6; plans/plan.md
//! §4.3 "Numeric class", "Execution profile", "Deterministic mode").
//!
//! - The kernel registry (this file): each stage package registers its kernels (through
//!   `parallaxcraft-pipeline`) with kernel id, version, numeric class, variants with their
//!   execution profiles, and resource requests.
//! - [`setting`]: the `gpu` run setting, `auto`, `off`, a device or a list of devices; the node
//!   setting whether the CPU may take a GPU step's task beside the GPUs.
//! - With the feature `device` (not in the wasm build): [`device`] (the adapter list, the choice,
//!   a device opened without a window), [`baseline`] (the limits every kernel fits), [`runner`]
//!   (pipelines by name, a buffer pool, transfers, the pass loop), [`check`] (the check table and
//!   the self-test), and [`reduce`], the first kernel, with its CPU reference.
//!
//! Rules that the registry keeps:
//!
//! - Each GPU kernel has a CPU kernel with the same interface (checked when a GPU variant is
//!   registered: an entry needs a CPU variant). The CPU kernel is the reference in the tests
//!   and the path of a node with no usable GPU.
//! - The execution profile (backend, variant, tile plan, arithmetic policy) is part of the
//!   cache key ([`ExecutionProfile::key`]): a fallback variant is a different task with a
//!   different key. The plain CPU profile keeps the key text `cpu` it always had.
//! - A kernel starts as [`NumericClass::Tolerant`]; `exact` needs a cross-platform test that
//!   does not exist yet (plans/plan.md §4.3).
//! - The CPU path is deterministic by default ([`CpuPolicy`]).
//!
//! # Adding a GPU variant to a stage
//!
//! A kernel package adds one WGSL file and its driver in the method crate of its stage (using
//! [`runner::Runner`]), the GPU variant in its registry entry (`gpu` before `cpu`), and one row of
//! the check table (a [`check::KernelCheck`] listed in `parallaxcraft_pipeline::stages::
//! kernel_checks`). [`reduce`] is the example of all three. The task kind names its GPU kernel
//! (`TaskKind::gpu_kernel`); the planner, the keys, the self-test and the report do the rest.
//!
//! # The form of every kernel (plans/speed.md §S3)
//!
//! 1. `f32`, `i32` and `u32` only: WGSL has no 64-bit floats. Geometry is relative to a local
//!    origin (a camera centre, a tile corner); the subtraction is done in `f64` on the CPU
//!    before the conversion.
//! 2. No NaN or infinity carries a meaning: WGSL lets an implementation assume there are none.
//!    A mask is its own channel or buffer.
//! 3. No result depends on the order of atomic operations or on scheduling. A reduction has a
//!    fixed order. A list is compacted by a prefix sum in a stated key order, or sorted by its
//!    key afterwards. So every kernel is the deterministic variant of itself (D24).
//! 4. Bilinear sampling is four texel reads and the same interpolation formula as the CPU
//!    kernel, not the sampler of the device (filtering of 32-bit float textures is optional,
//!    and its rounding differs between devices).
//! 5. A pass covers a bounded part of the work (a tile, a batch of items), short enough that the
//!    system never stops it and a cancel is answered within a second ([`runner::Runner::
//!    run_passes`]). Where the items are independent the pass size is scheduling only, and the
//!    check shows the same bytes for two pass sizes.
//! 6. The WGSL compiles in the gate (tier 0, wgpu's noop device, no GPU), so a shader that does
//!    not compile never lands.
//!
//! A kernel fits the [`baseline::BASELINE`] limits (the device is opened with exactly those), and
//! returns [`error::GpuError::TooLarge`] for work past them, which moves the task to its next
//! variant like out of memory.

use std::collections::BTreeMap;

use parallaxcraft_types::u64_text;
use serde::{Deserialize, Serialize};

#[cfg(feature = "device")]
pub mod baseline;
#[cfg(feature = "device")]
pub mod budget;
#[cfg(feature = "device")]
pub mod check;
#[cfg(feature = "device")]
pub mod device;
pub mod error;
pub mod reduce;
#[cfg(feature = "device")]
pub mod runner;
pub mod setting;

pub use error::GpuError;
pub use setting::GpuSetting;

/// A kernel id: lower-case words separated by dots, for example `c2.features.detect`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct KernelId(pub String);

impl KernelId {
    /// A kernel id; the text must be lower-case ASCII letters, digits, `_`, and `.`.
    pub fn new(id: &str) -> Result<Self, RegistryError> {
        let valid = !id.is_empty()
            && id.len() <= 64
            && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.')
            && !id.starts_with('.')
            && !id.ends_with('.');
        if valid { Ok(Self(id.to_string())) } else { Err(RegistryError::BadId(id.to_string())) }
    }
}

/// The numeric class of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericClass {
    /// The same bits on every node of the stated platform list (needs the cross-platform test).
    Exact,
    /// Results inside a stated and tested tolerance, with stated semantic invariants.
    Tolerant,
}

/// A compute backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// The CPU kernels: the reference, and the path of a node with no usable GPU.
    Cpu,
    /// The GPU kernels, through wgpu (Vulkan, Metal, DirectX 12).
    Gpu,
    /// The null backend: dispatch and interface only, for tests; it computes nothing.
    Null,
}

/// The arithmetic and reduction policy of CPU kernels (D24): the order of reductions does not
/// depend on the thread count, and no fused multiply-add is used unless the kernel states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuPolicy {
    /// Reductions in a fixed order, independent of the thread count.
    pub fixed_reduction_order: bool,
    /// Fused multiply-add allowed.
    pub fused_multiply_add: bool,
}

impl Default for CpuPolicy {
    fn default() -> Self {
        Self { fixed_reduction_order: true, fused_multiply_add: false }
    }
}

/// The execution profile of a kernel variant: what can change the arithmetic of a result. It
/// is part of the cache key; scheduling and transfers are not.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionProfile {
    pub backend: Backend,
    /// The variant name, unique within a kernel (for example `cpu`, `gpu`, `gpu_small_tiles`).
    pub variant: String,
    /// The tile plan id, when the tile plan changes the result; empty when it does not apply.
    pub tile_plan: String,
    /// Whether this is the deterministic variant of a GPU kernel (D24). CPU variants are
    /// deterministic by default.
    pub deterministic: bool,
    pub cpu: CpuPolicy,
}

impl ExecutionProfile {
    /// The profile of the plain CPU variant.
    pub fn cpu() -> Self {
        Self {
            backend: Backend::Cpu,
            variant: "cpu".into(),
            tile_plan: String::new(),
            deterministic: true,
            cpu: CpuPolicy::default(),
        }
    }

    /// The profile of the plain GPU variant. Every kernel keeps the form of this crate's rule
    /// 3, so it is its own deterministic variant (on one device, driver and backend).
    pub fn gpu() -> Self {
        Self {
            backend: Backend::Gpu,
            variant: "gpu".into(),
            tile_plan: String::new(),
            deterministic: true,
            cpu: CpuPolicy::default(),
        }
    }

    /// The canonical text of the profile in a cache key: the variant name, then each part that
    /// differs from the plain profile of its backend. The plain CPU profile is `cpu`, the key
    /// text of every task before GPU variants existed, so CPU keys do not change.
    pub fn key(&self) -> String {
        let mut text = match self.backend {
            Backend::Cpu if self.variant == "cpu" => "cpu".to_string(),
            Backend::Cpu => format!("cpu:{}", self.variant),
            Backend::Gpu => format!("gpu:{}", self.variant),
            Backend::Null => format!("null:{}", self.variant),
        };
        if !self.tile_plan.is_empty() {
            text.push_str(&format!(";tiles={}", self.tile_plan));
        }
        if !self.deterministic {
            text.push_str(";nondeterministic");
        }
        if self.cpu != CpuPolicy::default() {
            text.push_str(&format!(
                ";order={};fma={}",
                if self.cpu.fixed_reduction_order { "fixed" } else { "free" },
                self.cpu.fused_multiply_add
            ));
        }
        text
    }
}

/// The resources one task of a variant asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceRequest {
    /// CPU slots (threads that the task keeps busy).
    pub cpu_slots: u32,
    /// Host memory, bytes.
    #[serde(with = "u64_text")]
    pub memory_bytes: u64,
    /// GPU memory, bytes.
    #[serde(with = "u64_text")]
    pub gpu_memory_bytes: u64,
    /// Scratch space, bytes.
    #[serde(with = "u64_text")]
    pub scratch_bytes: u64,
}

impl ResourceRequest {
    /// One CPU slot and `memory_bytes` of host memory.
    pub fn cpu(memory_bytes: u64) -> Self {
        Self { cpu_slots: 1, memory_bytes, gpu_memory_bytes: 0, scratch_bytes: 0 }
    }

    /// A GPU variant: `gpu_memory_bytes` on the device, one CPU slot for its transfers, and
    /// `memory_bytes` of host memory (staging and the CPU parts).
    pub fn gpu(gpu_memory_bytes: u64, memory_bytes: u64) -> Self {
        Self { cpu_slots: 1, memory_bytes, gpu_memory_bytes, scratch_bytes: 0 }
    }
}

/// One variant of a kernel.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelVariant {
    pub profile: ExecutionProfile,
    /// The resource request of a task of this variant, before the plan task scales it to the
    /// task's work size.
    pub resources: ResourceRequest,
}

/// One registry entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelEntry {
    pub id: KernelId,
    /// The kernel version: it covers the method, the random-number generator, and the output
    /// meaning. A change gives new cache keys.
    pub version: u32,
    pub class: NumericClass,
    /// The variants, in the order of preference of the planner.
    pub variants: Vec<KernelVariant>,
}

impl KernelEntry {
    /// The variant with this name.
    pub fn variant(&self, name: &str) -> Option<&KernelVariant> {
        self.variants.iter().find(|v| v.profile.variant == name)
    }

    /// The CPU variant (every entry has one).
    pub fn cpu_variant(&self) -> Option<&KernelVariant> {
        self.variants.iter().find(|v| v.profile.backend == Backend::Cpu)
    }

    /// The first GPU variant, if the kernel has one.
    pub fn gpu_variant(&self) -> Option<&KernelVariant> {
        self.variants.iter().find(|v| v.profile.backend == Backend::Gpu)
    }
}

/// A registration or lookup that cannot be done.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    #[error("not a kernel id: {0:?}")]
    BadId(String),
    #[error("the kernel {0} is registered twice")]
    Duplicate(String),
    #[error("the kernel {0} has no CPU variant")]
    NoCpuVariant(String),
    #[error("the kernel {0} has two variants named {1}")]
    DuplicateVariant(String, String),
    #[error("the kernel {0} is not registered")]
    Unknown(String),
}

/// The kernel registry of one build.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelRegistry {
    entries: BTreeMap<KernelId, KernelEntry>,
}

impl KernelRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an entry. It needs a CPU variant and unique variant names.
    pub fn register(&mut self, entry: KernelEntry) -> Result<(), RegistryError> {
        if self.entries.contains_key(&entry.id) {
            return Err(RegistryError::Duplicate(entry.id.0));
        }
        if entry.cpu_variant().is_none() {
            return Err(RegistryError::NoCpuVariant(entry.id.0));
        }
        for (i, v) in entry.variants.iter().enumerate() {
            if entry.variants[..i].iter().any(|w| w.profile.variant == v.profile.variant) {
                return Err(RegistryError::DuplicateVariant(entry.id.0.clone(), v.profile.variant.clone()));
            }
        }
        self.entries.insert(entry.id.clone(), entry);
        Ok(())
    }

    /// The entry of a kernel.
    pub fn get(&self, id: &KernelId) -> Result<&KernelEntry, RegistryError> {
        self.entries.get(id).ok_or_else(|| RegistryError::Unknown(id.0.clone()))
    }

    /// All entries, in id order.
    pub fn entries(&self) -> impl Iterator<Item = &KernelEntry> {
        self.entries.values()
    }
}
