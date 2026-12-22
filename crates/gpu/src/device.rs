//! The GPU device of a node (plans/speed.md §S3 "Device"; plans/fv/platform.md §3.6 "No silent
//! CPU path", "Physical device identity"): the adapter list, the choice for the `gpu` setting,
//! and a device opened without a window. The listing, the driver corrections of the choice,
//! the capabilities and the health watch are `craft-gpu-device`'s; the rules of this file are
//! ours and stricter:
//!
//! - A software adapter (llvmpipe, lavapipe, WARP, SwiftShader) is never a GPU. With no real GPU
//!   the node has "no usable GPU" and names the adapters it saw; it never falls back to a
//!   software device (`craft_gpu_device::open` would).
//! - `auto` takes a discrete GPU before an integrated one (`craft_gpu_device::choose`, high
//!   performance, with its corrections for drivers that crash).
//! - A named device that is not present, or a name that two devices share, is refused with the
//!   device list; never the automatic choice instead.
//! - One physical GPU seen through two backends (Vulkan and DirectX 12) is one device with one
//!   id: the PCI bus id where the driver gives one.
//! - The device is opened with the limits of the baseline profile ([`crate::baseline`]).

use std::time::{Duration, Instant};

use craft_gpu_device::{Candidate, DeviceHealth};
use serde::{Deserialize, Serialize};
use wgpu::{DeviceType, PowerPreference};

use crate::baseline::{BASELINE, Baseline};
use crate::setting::{GpuSetting, pinned_backend};

/// The optional features a device is opened with where its adapter has both: timestamp
/// queries, and timestamps written between the commands of an encoder (the runner stamps the
/// commands a kernel records, whatever passes they are). Apple GPUs have only the first; there
/// the runner keeps the pass time.
pub const TIMESTAMPS: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

/// The optional features a device is opened with where its adapter has both: 64-bit integers in
/// shaders and their atomic maximum and minimum in storage buffers. A kernel that uses them keeps
/// a path without them with the same results (the re-filter draws in one pass with them, in two
/// without: pxc-kjcq).
pub const INT64_ATOMICS: wgpu::Features =
    wgpu::Features::SHADER_INT64.union(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX);

/// One adapter as plain data, for `doctor`, the report and the device list of a refusal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterInfo {
    /// The physical identity: `pci:<bus id>` where the driver reports a bus, else
    /// `<vendor>:<device>` in hexadecimal, else the name. Two entries with one id are one GPU.
    pub id: String,
    pub name: String,
    /// `vulkan`, `metal`, `dx12` or `gl`.
    pub backend: String,
    /// `discrete`, `integrated`, `virtual`, `software` or `other`.
    pub kind: String,
    pub vendor: u32,
    pub device: u32,
    /// The driver's name (Vulkan) or version (DirectX 12), and more about it.
    pub driver: String,
}

impl AdapterInfo {
    /// The plain data of a listed adapter.
    pub fn of(c: &Candidate) -> Self {
        let id = if !c.pci_bus_id.is_empty() {
            format!("pci:{}", c.pci_bus_id)
        } else if c.vendor != 0 || c.device != 0 {
            format!("{:04x}:{:04x}", c.vendor, c.device)
        } else {
            c.name.clone()
        };
        let kind = match c.device_type {
            DeviceType::DiscreteGpu => "discrete",
            DeviceType::IntegratedGpu => "integrated",
            DeviceType::VirtualGpu => "virtual",
            DeviceType::Cpu => "software",
            DeviceType::Other => "other",
        };
        let driver = format!("{} {}", c.driver, c.driver_info).trim().to_string();
        Self {
            id,
            name: c.name.clone(),
            backend: c.backend.to_str().to_string(),
            kind: kind.to_string(),
            vendor: c.vendor,
            device: c.device,
            driver,
        }
    }

    /// Whether this is a software adapter (never a GPU).
    pub fn is_software(&self) -> bool {
        self.kind == "software"
    }

    /// Whether the kernels may run on it: a real GPU through Vulkan, Metal or DirectX 12 (the
    /// OpenGL entry of a GPU is the same GPU through a backend the kernels do not use).
    pub fn is_compute_gpu(&self) -> bool {
        !self.is_software() && matches!(self.backend.as_str(), "vulkan" | "metal" | "dx12")
    }

    /// The device name that opens this adapter alone: its id with its backend pinned
    /// (`pci:0000:01:00.0@vulkan`, [`pinned_backend`]).
    pub fn pinned(&self) -> String {
        format!("{}@{}", self.id, self.backend)
    }

    /// One line for a list: `NVIDIA GeForce RTX 4090 [pci:0000:01:00.0] (vulkan, discrete)`.
    pub fn line(&self) -> String {
        format!("{} [{}] ({}, {})", self.name, self.id, self.backend, self.kind)
    }
}

/// What the `gpu` setting gives on a node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    /// `gpu = off`.
    Off,
    /// This adapter (an index into the list that was chosen from).
    Device(usize),
    /// A list of devices: one adapter each, in the order the setting names them, each a
    /// different physical GPU.
    Devices(Vec<usize>),
    /// `auto` found no real GPU: the adapters that were seen (software ones included).
    NoUsableGpu { seen: Vec<String> },
    /// A named device that is not present, or a name that two devices share; the list of the
    /// devices that are.
    Refused { asked: String, reason: String, devices: Vec<String> },
}

/// The device lines of a list: every GPU the kernels can use (one line per physical device and
/// backend), then the software adapters, marked.
pub fn device_lines(adapters: &[AdapterInfo]) -> Vec<String> {
    let mut lines: Vec<String> =
        adapters.iter().filter(|a| a.is_compute_gpu()).map(AdapterInfo::line).collect();
    lines.extend(
        adapters.iter().filter(|a| a.is_software()).map(|a| format!("{} (software: not a GPU)", a.line())),
    );
    lines.dedup();
    lines
}

/// The adapter for `setting` among `candidates` (pure: tests give lists from real machines).
pub fn choose(candidates: &[Candidate], setting: &GpuSetting) -> Choice {
    let infos: Vec<AdapterInfo> = candidates.iter().map(AdapterInfo::of).collect();
    // A software adapter is never a GPU, and OpenGL is no compute backend: neither takes part
    // in any choice.
    let real: Vec<Candidate> = candidates
        .iter()
        .zip(&infos)
        .map(|(c, info)| {
            let mut c = c.clone();
            c.usable &= info.is_compute_gpu();
            c
        })
        .collect();
    match setting {
        GpuSetting::Off => Choice::Off,
        GpuSetting::Auto => match craft_gpu_device::choose(&real, PowerPreference::HighPerformance) {
            Some(index) => Choice::Device(index),
            None => Choice::NoUsableGpu { seen: infos.iter().map(AdapterInfo::line).collect() },
        },
        GpuSetting::Device(asked) => {
            let refused = |reason: &str| Choice::Refused {
                asked: asked.clone(),
                reason: reason.to_string(),
                devices: device_lines(&infos),
            };
            // A name, or a name with its backend pinned (`<id>@dx12`): only that backend's entry.
            let (device, backend) = pinned_backend(asked);
            let names = |a: &AdapterInfo| {
                a.id == *asked
                    || a.name == *asked
                    || (backend == Some(a.backend.as_str()) && (a.id == device || a.name == device))
            };
            let named: Vec<usize> = (0..real.len()).filter(|&i| real[i].usable && names(&infos[i])).collect();
            let mut ids: Vec<&str> = named.iter().map(|&i| infos[i].id.as_str()).collect();
            ids.sort_unstable();
            ids.dedup();
            match ids.len() {
                0 if infos.iter().any(|a| a.is_software() && names(a)) => {
                    refused("it is a software adapter, not a GPU")
                }
                0 => refused("no such device"),
                1 => {
                    // The backends of that one device: the corrections choose among them.
                    let only: Vec<Candidate> = real
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let mut c = c.clone();
                            c.usable &= named.contains(&i);
                            c
                        })
                        .collect();
                    match craft_gpu_device::choose(&only, PowerPreference::HighPerformance) {
                        Some(index) => Choice::Device(index),
                        None => refused("its driver can end the process; update the graphics driver"),
                    }
                }
                _ => refused("two devices have this name; give the id"),
            }
        }
        GpuSetting::Devices(_) => {
            let mut chosen: Vec<usize> = Vec::new();
            for one in setting.each() {
                let index = match choose(candidates, &one) {
                    Choice::Device(index) => index,
                    other => return other,
                };
                let asked = one.as_text().into_owned();
                let refused = |reason: &str| Choice::Refused {
                    asked: asked.clone(),
                    reason: reason.to_string(),
                    devices: device_lines(&infos),
                };
                // An integrated GPU shares the system memory: its budget is a part of the one
                // pool (plans/fv/jobs.md §4.7 "no memory is counted twice"), which a list of
                // slots with their own budgets cannot keep.
                if infos[index].kind == "integrated" {
                    return refused("an integrated GPU shares the system memory; name it alone");
                }
                if chosen.iter().any(|&c| infos[c].id == infos[index].id) {
                    return refused("the list names this GPU twice");
                }
                chosen.push(index);
            }
            Choice::Devices(chosen)
        }
    }
}

/// Why no device is open.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DeviceError {
    #[error("the GPU is off")]
    Off,
    #[error("no usable GPU (adapters seen: {})", if seen.is_empty() { "none".to_string() } else { seen.join("; ") })]
    NoUsableGpu { seen: Vec<String> },
    #[error("the GPU {asked:?} cannot be used: {reason}; devices: {}", devices.join("; "))]
    Refused { asked: String, reason: String, devices: Vec<String> },
    #[error("the GPU {device} is below the baseline profile: {}", shortfalls.join(", "))]
    BelowBaseline { device: String, shortfalls: Vec<String> },
    #[error("the GPU {device} could not be opened: {error}")]
    Open { device: String, error: String },
}

/// A device opened for compute.
#[derive(Debug)]
pub struct Opened {
    pub info: AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Records a device loss and uncaptured errors instead of a panic.
    pub health: DeviceHealth,
    /// The limits of the created device (the baseline profile).
    pub limits: wgpu::Limits,
    /// How long listing the adapters and opening the device took.
    pub open_time: Duration,
    /// The notice of a fallback: the chosen backend of the device could not be opened and this
    /// one was ([`open_first`]); `None` when the chosen one opened.
    pub fallback: Option<String>,
}

/// The adapters of this node, as `wgpu` adapters and as plain data. A backend whose device
/// failed to open earlier in this process is not enumerated again: its entries are the ones
/// listed when it failed ([`Quarantine`]).
pub fn list() -> Result<(Vec<wgpu::Adapter>, Vec<Candidate>), DeviceError> {
    list_of(wgpu::Backends::all())
}

/// [`list`] through `backends` only: the drivers of the others are not asked for their adapters.
/// DirectX 12 is enumerated before the others, once per process ([`enumeration_passes`],
/// [`DX12_LISTED`]).
fn list_of(backends: wgpu::Backends) -> Result<(Vec<wgpu::Adapter>, Vec<Candidate>), DeviceError> {
    let instance = craft_gpu_device::native_instance()
        .map_err(|e| DeviceError::Open { device: "the GPU instance".into(), error: e.to_string() })?;
    let enumerate = |pass: wgpu::Backends| -> Vec<(wgpu::Adapter, Candidate)> {
        pollster::block_on(instance.enumerate_adapters(pass))
            .into_iter()
            .map(|a| {
                let c = Candidate::of(&a, None);
                (a, c)
            })
            .collect()
    };
    let mut fresh = Vec::new();
    for pass in enumeration_passes(quarantine().enumerated(backends)) {
        if pass == wgpu::Backends::DX12 {
            fresh.extend(DX12_LISTED.get_or_init(|| enumerate(pass)).iter().cloned());
        } else {
            fresh.extend(enumerate(pass));
        }
    }
    Ok(quarantine().listing(fresh))
}

/// The calls a listing of `backends` makes into the drivers, in order: DirectX 12 first, then
/// the others (pxc-krvt). wgpu lists a DirectX 12 adapter only after a test device on it opens;
/// on the Windows station, with NVIDIA's Vulkan driver in its lost state, that test fails once
/// Vulkan has listed its adapters in the process (**inferred**: a listing of both had no DirectX
/// 12 entry for the GPU, a DirectX 12 listing alone had it), and the fallback of [`open_order`]
/// had nothing to open. The listing's order, and so the choice, stays wgpu's
/// ([`Quarantine::listing`]).
pub fn enumeration_passes(backends: wgpu::Backends) -> Vec<wgpu::Backends> {
    [backends & wgpu::Backends::DX12, backends.difference(wgpu::Backends::DX12)]
        .into_iter()
        .filter(|pass| !pass.is_empty())
        .collect()
}

/// This process's DirectX 12 adapters, listed by its first listing that asks for them and kept
/// for the rest of the process. Each holds the device of wgpu's listing test, which its open
/// uses, so a later listing or open does not need a new device after Vulkan has been called
/// (see [`enumeration_passes`]). A process lists the adapters it starts with: a device lost on
/// one fails its open ([`Quarantine`]), and a new process lists again (pxc-i42u).
static DX12_LISTED: std::sync::OnceLock<Vec<(wgpu::Adapter, Candidate)>> = std::sync::OnceLock::new();

/// The backends whose device failed to open in this process, and the adapters they listed then
/// (pxc-9bxl). After a driver reset on Windows, NVIDIA's Vulkan driver fails every device open
/// with "Parent device is lost"; after the fallback to DirectX 12 the process ended inside that
/// Vulkan driver (`nvoglv64.dll`, 0xc0000005), where no Rust error handling runs. The likeliest
/// call into it: doctor's second look at the adapter list, which enumerated Vulkan again (the
/// release before the fallback never called the driver after the failed open, and ended
/// cleanly). So once a backend fails to open a device, this
/// process never calls its driver again: listings do not enumerate it, an open on it is refused
/// with the first error, and its adapters are kept rather than dropped.
///
/// The whole backend, not only the device that failed: the driver of a backend is one library
/// for all its GPUs, and its state after the failure is unknown. Any open failure counts, not
/// only a lost device: the adapter met the baseline before the open, so the driver itself failed
/// (wgpu gives the reason only as text). The process cannot recover a backend in place; a new
/// process lists it again.
#[derive(Debug)]
pub struct Quarantine<A> {
    /// Each failed backend and the first error of its open.
    failed: Vec<(wgpu::Backend, String)>,
    /// The adapters the failed backends listed when they failed, in their listed order.
    kept: Vec<(A, Candidate)>,
}

impl<A> Quarantine<A> {
    /// No backend failed.
    pub const fn new() -> Self {
        Self { failed: Vec::new(), kept: Vec::new() }
    }

    /// The backends of `all` that a listing enumerates: all but the failed ones.
    pub fn enumerated(&self, all: wgpu::Backends) -> wgpu::Backends {
        self.failed.iter().fold(all, |b, (f, _)| b.difference(wgpu::Backends::from(*f)))
    }

    /// Why an open through `backend` is refused without calling its driver; `None` when it has
    /// not failed.
    pub fn refused(&self, backend: wgpu::Backend) -> Option<&str> {
        self.failed.iter().find(|(f, _)| *f == backend).map(|(_, why)| why.as_str())
    }

    /// Records that `backend` failed to open a device, with `why`, and keeps the entries of
    /// that backend from `listed` (the listing the open was chosen from) for the rest of the
    /// process. A backend already failed keeps its first error and entries.
    pub fn fail(
        &mut self,
        backend: wgpu::Backend,
        why: String,
        listed: impl IntoIterator<Item = (A, Candidate)>,
    ) {
        if self.refused(backend).is_some() {
            return;
        }
        self.failed.push((backend, why));
        self.kept.extend(listed.into_iter().filter(|(_, c)| c.backend == backend));
    }

    /// A listing from the entries `fresh` just enumerated and the kept entries of the failed
    /// backends, in wgpu's order of backends (Vulkan, Metal, DirectX 12, OpenGL), each backend's
    /// entries in their listed order: the same list, and so the same choice, as before the
    /// failure. A fresh entry of a failed backend (it failed while the listing ran) gives way to
    /// the kept ones.
    pub fn listing(&self, fresh: Vec<(A, Candidate)>) -> (Vec<A>, Vec<Candidate>)
    where
        A: Clone,
    {
        let rank = |b: wgpu::Backend| match b {
            wgpu::Backend::Vulkan => 0,
            wgpu::Backend::Metal => 1,
            wgpu::Backend::Dx12 => 2,
            wgpu::Backend::Gl => 3,
            _ => 4,
        };
        let mut all: Vec<(A, Candidate)> =
            fresh.into_iter().filter(|(_, c)| self.refused(c.backend).is_none()).collect();
        all.extend(self.kept.iter().cloned());
        all.sort_by_key(|(_, c)| rank(c.backend));
        all.into_iter().unzip()
    }

    /// Opens entry `index` of the listing (`adapters`, `candidates`) with `open`, unless its
    /// backend has failed: then the open is refused with the first error, and `open` (the call
    /// into the driver) is not made. When `open` fails, the backend is recorded as failed with
    /// the listing's entries of it. A device below the baseline is not a driver failure.
    pub fn guarded<T>(
        lock: &std::sync::Mutex<Self>,
        adapters: &[A],
        candidates: &[Candidate],
        index: usize,
        open: impl FnOnce(&A, &Candidate) -> Result<T, DeviceError>,
    ) -> Result<T, DeviceError>
    where
        A: Clone,
    {
        let held = || lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (Some(adapter), Some(candidate)) = (adapters.get(index), candidates.get(index)) else {
            return Err(DeviceError::NoUsableGpu { seen: Vec::new() });
        };
        let device = AdapterInfo::of(candidate).line();
        if let Some(why) = held().refused(candidate.backend) {
            return Err(DeviceError::Open {
                device,
                error: format!(
                    "{why} (an earlier open in this process; its driver is not called again until a new process)"
                ),
            });
        }
        // The lock is not held while the driver opens the device, which can take seconds.
        let opened = open(adapter, candidate);
        if let Err(DeviceError::Open { error, .. }) = &opened {
            held().fail(
                candidate.backend,
                error.clone(),
                adapters.iter().cloned().zip(candidates.iter().cloned()),
            );
        }
        opened
    }
}

impl<A> Default for Quarantine<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// This process's [`Quarantine`]. A static is never dropped, so the kept adapters of a failed
/// backend live until the process ends: on purpose, no call into that driver to release them.
static QUARANTINE: std::sync::Mutex<Quarantine<wgpu::Adapter>> = std::sync::Mutex::new(Quarantine::new());

fn quarantine() -> std::sync::MutexGuard<'static, Quarantine<wgpu::Adapter>> {
    QUARANTINE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Opens the device that `setting` names on this node.
pub fn open(setting: &GpuSetting) -> Result<Opened, DeviceError> {
    let start = Instant::now();
    if !setting.allows_gpu() {
        return Err(DeviceError::Off);
    }
    // A setting that pins a backend lists that backend alone (pxc-i42u): every runner process of
    // a run opens its slot's device so, and never asks another driver (on the Windows station the
    // Vulkan driver of the GPU fails while DirectX 12 works).
    let (adapters, candidates) = list_of(listed_backends(setting))?;
    let index = match choose(&candidates, setting) {
        Choice::Device(index) => index,
        Choice::Devices(_) => {
            return Err(DeviceError::Refused {
                asked: setting.to_string(),
                reason: "a list of devices opens one device at a time".into(),
                devices: device_lines(&candidates.iter().map(AdapterInfo::of).collect::<Vec<_>>()),
            });
        }
        Choice::Off => return Err(DeviceError::Off),
        Choice::NoUsableGpu { seen } => return Err(DeviceError::NoUsableGpu { seen }),
        Choice::Refused { asked, reason, devices } => {
            return Err(DeviceError::Refused { asked, reason, devices });
        }
    };
    let infos: Vec<AdapterInfo> = candidates.iter().map(AdapterInfo::of).collect();
    let order = open_order(&candidates, setting, index);
    // A backend that fails is not called again in this process (pxc-9bxl): the next entry of
    // the order opens with nothing of it used again.
    let (mut opened, fallback) = open_first(&infos, &order, |i| {
        Quarantine::guarded(&QUARANTINE, &adapters, &candidates, i, |adapter, candidate| {
            open_on(adapter, AdapterInfo::of(candidate), start)
        })
    })?;
    opened.fallback = fallback;
    Ok(opened)
}

/// The backends [`open`] lists for `setting`: the one a device name pins (`<device>@dx12`), else
/// all of them.
pub fn listed_backends(setting: &GpuSetting) -> wgpu::Backends {
    let pinned = match setting {
        GpuSetting::Device(name) => pinned_backend(name).1,
        _ => None,
    };
    match pinned {
        Some("vulkan") => wgpu::Backends::VULKAN,
        Some("dx12") => wgpu::Backends::DX12,
        Some("metal") => wgpu::Backends::METAL,
        _ => wgpu::Backends::all(),
    }
}

/// The adapters [`open`] tries for the choice `index`, in order: the chosen one, then one entry
/// of each other compute backend of the same physical device, as the driver corrections choose
/// it (pxc-7xw2: after a driver reset on Windows every Vulkan open of a GPU can fail, "Parent
/// device is lost", while its DirectX 12 entry opens). Never another device, never a software
/// adapter, never an entry the corrections refuse, and never another version of a backend that
/// was tried (an older driver version of one GPU can end the process). A setting that pins a
/// backend (`<device>@<backend>`) has only the chosen entry.
pub fn open_order(candidates: &[Candidate], setting: &GpuSetting, index: usize) -> Vec<usize> {
    let mut order = vec![index];
    if matches!(setting, GpuSetting::Device(name) if pinned_backend(name).1.is_some()) {
        return order;
    }
    let infos: Vec<AdapterInfo> = candidates.iter().map(AdapterInfo::of).collect();
    let Some(first) = infos.get(index) else {
        return order;
    };
    loop {
        let others: Vec<Candidate> = candidates
            .iter()
            .zip(&infos)
            .map(|(c, info)| {
                let mut c = c.clone();
                c.usable &= info.is_compute_gpu()
                    && info.id == first.id
                    && order.iter().all(|&o| infos[o].backend != info.backend);
                c
            })
            .collect();
        match craft_gpu_device::choose(&others, PowerPreference::HighPerformance) {
            Some(next) if others.get(next).is_some_and(|c| c.usable) => order.push(next),
            _ => return order,
        }
    }
}

/// Opens the first adapter of `order` ([`open_order`]) that `open_one` opens, with the notice
/// of a fallback when it is not the first: the backends that failed and why, and the one that
/// opened, which the run keeps (its GPU slots pin it, [`AdapterInfo::pinned`]). When none opens:
/// the error of the one adapter, or the error of each backend.
pub fn open_first<T>(
    infos: &[AdapterInfo],
    order: &[usize],
    mut open_one: impl FnMut(usize) -> Result<T, DeviceError>,
) -> Result<(T, Option<String>), DeviceError> {
    let why = |e: &DeviceError| match e {
        DeviceError::Open { error, .. } => error.clone(),
        other => other.to_string(),
    };
    let backend = |i: usize| infos.get(i).map_or("?", |a| a.backend.as_str());
    let mut failed: Vec<(usize, DeviceError)> = Vec::new();
    for &i in order {
        match open_one(i) {
            Ok(opened) => {
                let notice = (!failed.is_empty()).then(|| {
                    let tried: Vec<String> =
                        failed.iter().map(|(f, e)| format!("through {}: {}", backend(*f), why(e))).collect();
                    format!(
                        "the GPU {} could not be opened ({}); it is opened through {} for the rest of the run",
                        infos.get(order[0]).map_or_else(String::new, AdapterInfo::line),
                        tried.join("; "),
                        backend(i),
                    )
                });
                return Ok((opened, notice));
            }
            Err(e) => failed.push((i, e)),
        }
    }
    if failed.len() == 1 {
        return Err(failed.remove(0).1);
    }
    Err(DeviceError::Open {
        device: order.first().and_then(|&i| infos.get(i)).map_or_else(String::new, AdapterInfo::line),
        error: failed
            .iter()
            .map(|(f, e)| format!("through {}: {}", backend(*f), why(e)))
            .collect::<Vec<_>>()
            .join("; "),
    })
}

/// Opens a device on `adapter` with the baseline limits.
pub fn open_on(adapter: &wgpu::Adapter, info: AdapterInfo, start: Instant) -> Result<Opened, DeviceError> {
    let shortfalls = BASELINE.shortfalls(&Baseline::of(&adapter.limits()));
    if !shortfalls.is_empty() {
        return Err(DeviceError::BelowBaseline { device: info.line(), shortfalls });
    }
    // Timestamp queries are optional: where the adapter has them the runner reads the device's
    // own time of each pass (plans/fv/platform.md §3.10 rule 7); they change no limit. So are
    // 64-bit atomics: a kernel reads the created device's features (§3.6 `DeviceCaps`).
    let optional =
        |f: wgpu::Features| if adapter.features().contains(f) { f } else { wgpu::Features::empty() };
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("parallaxcraft-gpu"),
        required_features: optional(TIMESTAMPS) | optional(INT64_ATOMICS),
        required_limits: BASELINE.limits(),
        ..Default::default()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&descriptor))
        .map_err(|e| DeviceError::Open { device: info.line(), error: e.to_string() })?;
    let health = DeviceHealth::watch(&device);
    let limits = device.limits();
    Ok(Opened { info, device, queue, health, limits, open_time: start.elapsed(), fallback: None })
}

/// The adapters of this node as plain data (`doctor`); empty when the instance cannot be made.
pub fn adapters() -> Vec<AdapterInfo> {
    list().map(|(_, c)| c.iter().map(AdapterInfo::of).collect()).unwrap_or_default()
}

/// The device that `setting` chooses on this node and the adapter's own limits, without opening
/// it: the check of a run's setting before its job starts (a named device that is not here is
/// refused with the list), and `doctor`.
/// For a list, the first device it names ([`chosen_all`] gives each).
pub fn chosen(setting: &GpuSetting) -> Result<(AdapterInfo, Baseline), DeviceError> {
    chosen_all(setting)?.into_iter().next().ok_or(DeviceError::Off)
}

/// Every device that `setting` chooses on this node (one, or each of a list, in its order) and
/// the adapters' own limits, without opening them: a list is refused as a whole when one of its
/// devices is (plans/fv/jobs.md §4.7 "GPU slots").
pub fn chosen_all(setting: &GpuSetting) -> Result<Vec<(AdapterInfo, Baseline)>, DeviceError> {
    if !setting.allows_gpu() {
        return Err(DeviceError::Off);
    }
    let (adapters, candidates) = list()?;
    let indices = match choose(&candidates, setting) {
        Choice::Device(index) => vec![index],
        Choice::Devices(indices) => indices,
        Choice::Off => return Err(DeviceError::Off),
        Choice::NoUsableGpu { seen } => return Err(DeviceError::NoUsableGpu { seen }),
        Choice::Refused { asked, reason, devices } => {
            return Err(DeviceError::Refused { asked, reason, devices });
        }
    };
    indices
        .into_iter()
        .map(|index| match (adapters.get(index), candidates.get(index)) {
            (Some(a), Some(c)) => Ok((AdapterInfo::of(c), Baseline::of(&a.limits()))),
            _ => Err(DeviceError::Open {
                device: setting.to_string(),
                error: "the adapter list changed".into(),
            }),
        })
        .collect()
}

/// The GPU-memory budget of a device for admission when no probe ran (plans/fv/jobs.md §4.7
/// "GPU slots": the conservative table by device type): wgpu does not report device memory. A
/// discrete GPU of the smallest workstation has 4 GB (D14.8): 3 GiB, its margin kept. An
/// integrated one shares the system memory, `system` (the machine's memory budget): a quarter of
/// it, at least 1 GiB (pxc-divi; it scales with the machine, and the pool is shared by use). Any
/// other: 1 GiB.
pub fn memory_budget(info: &AdapterInfo, system: u64) -> u64 {
    match info.kind.as_str() {
        "discrete" => 3 << 30,
        "integrated" => (system / 4).max(1 << 30),
        _ => 1 << 30,
    }
}

/// The device-choice cases of the named test `gpu_kernels_match_cpu_reference` (plans/fv/
/// platform.md §3.6; plans/fv/jobs.md row M4-10): candidate lists from real machines, no GPU
/// needed, so they run in the tier-0 part of the test (`parallaxcraft-pipeline`, beside the
/// dispatch on the noop device). Each case panics on a broken rule.
#[cfg(any(test, feature = "noop"))]
pub mod cases {
    use super::{
        AdapterInfo, Candidate, Choice, DeviceError, DeviceType, GpuSetting, Quarantine, choose,
        enumeration_passes, listed_backends, open_first, open_order,
    };
    use wgpu::Backend as WgpuBackend;

    fn candidate(
        name: &str,
        backend: WgpuBackend,
        device_type: DeviceType,
        vendor: u32,
        bus: &str,
    ) -> Candidate {
        Candidate {
            name: name.into(),
            backend,
            device_type,
            vendor,
            device: if vendor == 0 { 0 } else { 0x2684 },
            pci_bus_id: bus.into(),
            driver: "driver".into(),
            driver_info: String::new(),
            features: 40,
            usable: true,
        }
    }

    /// A workstation like the development host: a software adapter listed before the GPU.
    fn host() -> Vec<Candidate> {
        vec![
            candidate("llvmpipe (LLVM 20.1.2, 256 bits)", WgpuBackend::Vulkan, DeviceType::Cpu, 0x10005, ""),
            candidate(
                "NVIDIA GeForce RTX 4090",
                WgpuBackend::Vulkan,
                DeviceType::DiscreteGpu,
                0x10de,
                "0000:01:00.0",
            ),
            candidate("NVIDIA GeForce RTX 4090", WgpuBackend::Gl, DeviceType::DiscreteGpu, 0, ""),
        ]
    }

    /// `auto` takes the discrete GPU, never the first adapter and never a software one: a
    /// software adapter is not a GPU, and a node with only one has no usable GPU and names it.
    pub fn auto_takes_a_real_gpu_discrete_first() {
        assert_eq!(choose(&host(), &GpuSetting::Auto), Choice::Device(1));
        let laptop = vec![
            candidate(
                "Intel(R) Graphics",
                WgpuBackend::Vulkan,
                DeviceType::IntegratedGpu,
                0x8086,
                "0000:00:02.0",
            ),
            candidate(
                "AMD Radeon RX 7600S",
                WgpuBackend::Vulkan,
                DeviceType::DiscreteGpu,
                0x1002,
                "0000:03:00.0",
            ),
        ];
        assert_eq!(choose(&laptop, &GpuSetting::Auto), Choice::Device(1));
        let software = vec![candidate("llvmpipe", WgpuBackend::Vulkan, DeviceType::Cpu, 0x10005, "")];
        let none = choose(&software, &GpuSetting::Auto);
        assert!(
            matches!(&none, Choice::NoUsableGpu { seen } if seen[0].contains("llvmpipe") && seen[0].contains("software")),
            "{none:?}"
        );
        assert_eq!(choose(&host(), &GpuSetting::Off), Choice::Off);
    }

    /// A named device: by id or by a name only one device has; absent, ambiguous or software
    /// is refused with the device list, never the automatic choice.
    pub fn a_named_device_is_found_or_refused_with_the_list() {
        let by_id = GpuSetting::Device("pci:0000:01:00.0".into());
        assert_eq!(choose(&host(), &by_id), Choice::Device(1));
        assert_eq!(choose(&host(), &GpuSetting::Device("NVIDIA GeForce RTX 4090".into())), Choice::Device(1));
        let absent = choose(&host(), &GpuSetting::Device("Radeon".into()));
        assert!(
            matches!(&absent, Choice::Refused { reason, devices, .. } if reason == "no such device"
                && devices.iter().any(|d| d.contains("RTX 4090") && d.contains("pci:0000:01:00.0"))
                && devices.last().is_some_and(|d| d.contains("not a GPU"))),
            "{absent:?}"
        );
        let soft = GpuSetting::Device("llvmpipe (LLVM 20.1.2, 256 bits)".into());
        assert!(
            matches!(choose(&host(), &soft), Choice::Refused { reason, .. } if reason.contains("software"))
        );
        let mut two = host();
        two.push(candidate(
            "NVIDIA GeForce RTX 4090",
            WgpuBackend::Vulkan,
            DeviceType::DiscreteGpu,
            0x10de,
            "0000:02:00.0",
        ));
        let name = GpuSetting::Device("NVIDIA GeForce RTX 4090".into());
        assert!(matches!(choose(&two, &name), Choice::Refused { reason, .. } if reason.contains("id")));
        assert_eq!(choose(&two, &GpuSetting::Device("pci:0000:02:00.0".into())), Choice::Device(3));
    }

    /// A list of devices (plans/fv/jobs.md §4.7 "GPU slots"; row M4-10): two discrete GPUs are
    /// both chosen, in the list's order; one absent, one named twice (by id and by a name only
    /// it has) or an integrated GPU refuses the whole list with the device list.
    pub fn a_device_list_chooses_each_or_is_refused() {
        let mut two = host();
        two.push(candidate(
            "AMD Radeon PRO W7800",
            WgpuBackend::Vulkan,
            DeviceType::DiscreteGpu,
            0x1002,
            "0000:02:00.0",
        ));
        let list = |t: &str| t.parse::<GpuSetting>().unwrap_or(GpuSetting::Off);
        assert_eq!(
            choose(&two, &list("pci:0000:02:00.0, NVIDIA GeForce RTX 4090")),
            Choice::Devices(vec![3, 1])
        );
        let absent = choose(&two, &list("pci:0000:01:00.0, pci:0000:09:00.0"));
        assert!(
            matches!(&absent, Choice::Refused { asked, reason, devices } if asked == "pci:0000:09:00.0"
                && reason == "no such device" && devices.iter().any(|d| d.contains("W7800"))),
            "{absent:?}"
        );
        let twice = choose(&two, &list("pci:0000:01:00.0, NVIDIA GeForce RTX 4090"));
        assert!(matches!(&twice, Choice::Refused { reason, .. } if reason.contains("twice")), "{twice:?}");
        two.push(candidate(
            "Intel(R) Graphics",
            WgpuBackend::Vulkan,
            DeviceType::IntegratedGpu,
            0x8086,
            "0000:00:02.0",
        ));
        let shared = choose(&two, &list("pci:0000:01:00.0, pci:0000:00:02.0"));
        assert!(
            matches!(&shared, Choice::Refused { reason, .. } if reason.contains("integrated")),
            "{shared:?}"
        );
    }

    /// The Windows station of pxc-7xw2: WARP, the 5070 Ti through Vulkan, DirectX 12 and OpenGL,
    /// and a second GPU with Vulkan only.
    fn station() -> Vec<Candidate> {
        vec![
            candidate("Microsoft Basic Render Driver", WgpuBackend::Dx12, DeviceType::Cpu, 0x1414, ""),
            candidate(
                "NVIDIA GeForce RTX 5070 Ti",
                WgpuBackend::Vulkan,
                DeviceType::DiscreteGpu,
                0x10de,
                "0000:01:00.0",
            ),
            candidate(
                "NVIDIA GeForce RTX 5070 Ti",
                WgpuBackend::Dx12,
                DeviceType::DiscreteGpu,
                0x10de,
                "0000:01:00.0",
            ),
            candidate("NVIDIA GeForce RTX 5070 Ti", WgpuBackend::Gl, DeviceType::DiscreteGpu, 0x10de, ""),
            candidate(
                "NVIDIA GeForce RTX 4060",
                WgpuBackend::Vulkan,
                DeviceType::DiscreteGpu,
                0x10de,
                "0000:02:00.0",
            ),
        ]
    }

    /// A backend of the chosen device that fails to open (pxc-7xw2: on the Windows station,
    /// after a driver reset, every Vulkan open fails with "Parent device is lost" while DirectX
    /// 12 works): the open goes on to the same GPU's other backend, never to another GPU or a
    /// software adapter, and says so; the run's slot pins the backend that opened, and a pinned
    /// setting chooses that backend alone and has no fallback. When every backend fails, the
    /// error names each.
    pub fn a_backend_that_fails_to_open_falls_back_to_the_other() {
        let station = station();
        let infos: Vec<AdapterInfo> = station.iter().map(AdapterInfo::of).collect();
        // The station's case: the 5070 Ti through Vulkan is chosen, then its DirectX 12 entry.
        assert_eq!(choose(&station, &GpuSetting::Auto), Choice::Device(1));
        assert_eq!(open_order(&station, &GpuSetting::Auto, 1), vec![1, 2]);

        let lost =
            |i: usize| DeviceError::Open { device: infos[i].line(), error: "Parent device is lost".into() };
        let only_dx12 = |i: usize| if infos[i].backend == "dx12" { Ok(i) } else { Err(lost(i)) };
        let vulkan_first = [1, 2];
        let fell_back = open_first(&infos, &vulkan_first, only_dx12);
        assert!(
            matches!(&fell_back, Ok((2, Some(notice))) if notice.contains("through vulkan: Parent device is lost")
                && notice.contains("opened through dx12")),
            "{fell_back:?}"
        );
        assert_eq!(open_first(&infos, &vulkan_first, Ok), Ok((1, None)));
        let none = open_first(&infos, &vulkan_first, |i| Err::<usize, _>(lost(i)));
        assert!(
            matches!(&none, Err(DeviceError::Open { error, .. }) if error.contains("through vulkan") && error.contains("through dx12")),
            "{none:?}"
        );

        // The slot's setting: that backend alone, no fallback; the device by id keeps it.
        let pinned = GpuSetting::Device(infos[2].pinned());
        assert_eq!(choose(&station, &pinned), Choice::Device(2));
        assert_eq!(open_order(&station, &pinned, 2), vec![2]);
        // Its open lists that backend alone (pxc-i42u: a runner never asks the other driver) and
        // chooses the same entry there.
        assert_eq!(listed_backends(&pinned), wgpu::Backends::DX12);
        // A listing of every backend asks DirectX 12 before Vulkan (pxc-krvt: after the Vulkan
        // listing the GPU's DirectX 12 entry was missing).
        let passes = enumeration_passes(wgpu::Backends::all());
        assert_eq!(passes.first(), Some(&wgpu::Backends::DX12), "{passes:?}");
        assert_eq!(passes.iter().fold(wgpu::Backends::empty(), |a, &p| a | p), wgpu::Backends::all());
        assert_eq!(enumeration_passes(wgpu::Backends::VULKAN), vec![wgpu::Backends::VULKAN]);
        let dx12: Vec<Candidate> =
            station.iter().filter(|c| c.backend == WgpuBackend::Dx12).cloned().collect();
        assert!(
            matches!(choose(&dx12, &pinned), Choice::Device(i) if AdapterInfo::of(&dx12[i]) == infos[2]),
            "{:?}",
            choose(&dx12, &pinned)
        );
        let vulkan = GpuSetting::Device("NVIDIA GeForce RTX 5070 Ti@vulkan".into());
        assert_eq!(choose(&station, &vulkan), Choice::Device(1));
        let by_id = GpuSetting::Device("pci:0000:01:00.0".into());
        assert_eq!(listed_backends(&by_id), wgpu::Backends::all());
        assert_eq!(choose(&station, &by_id), Choice::Device(1));
        assert_eq!(open_order(&station, &by_id, 1), vec![1, 2]);
        // A GPU with one compute backend has nothing to fall back to.
        assert_eq!(open_order(&station, &GpuSetting::Device("pci:0000:02:00.0".into()), 4), vec![4]);
    }

    /// A backend that failed to open a device is not called again in this process (pxc-9bxl:
    /// on the Windows station, after the Vulkan open failed and DirectX 12 opened, doctor listed
    /// the adapters again and the process ended inside the Vulkan driver). After the failure a
    /// listing does not enumerate that backend and still gives the same entries (its kept
    /// ones), so the choice is the same; opening again refuses that backend without calling its
    /// driver and opens the other. A device below the baseline is no driver failure.
    pub fn a_backend_that_failed_is_not_called_again() {
        use std::cell::RefCell;
        use std::sync::Mutex;
        // The adapters are the entries' places in the station's own list.
        let station = station();
        let enumerate = |q: &Mutex<Quarantine<usize>>| {
            let backends = q.lock().map_or(wgpu::Backends::empty(), |q| q.enumerated(wgpu::Backends::all()));
            let fresh: Vec<(usize, Candidate)> = station
                .iter()
                .cloned()
                .enumerate()
                .filter(|(_, c)| backends.contains(wgpu::Backends::from(c.backend)))
                .collect();
            (backends, q.lock().map(|q| q.listing(fresh)).unwrap_or_default())
        };
        let quarantine = Mutex::new(Quarantine::new());
        let calls = RefCell::new(Vec::new());
        let driver = |adapter: &usize, c: &Candidate| {
            calls.borrow_mut().push(*adapter);
            if c.backend == WgpuBackend::Vulkan {
                Err(DeviceError::Open { device: c.name.clone(), error: "Parent device is lost".into() })
            } else {
                Ok(*adapter)
            }
        };
        let open = |q: &Mutex<Quarantine<usize>>| {
            let (_, (adapters, candidates)) = enumerate(q);
            let infos: Vec<AdapterInfo> = candidates.iter().map(AdapterInfo::of).collect();
            let Choice::Device(index) = choose(&candidates, &GpuSetting::Auto) else {
                return (candidates, Err(DeviceError::Off));
            };
            let order = open_order(&candidates, &GpuSetting::Auto, index);
            let opened =
                open_first(&infos, &order, |i| Quarantine::guarded(q, &adapters, &candidates, i, driver));
            (candidates, opened)
        };

        let (before, first) = open(&quarantine);
        // The 5070 Ti through Vulkan (place 1) failed, through DirectX 12 (place 2) it opened.
        assert!(
            matches!(&first, Ok((2, Some(notice))) if notice.contains("through vulkan: Parent device is lost")),
            "{first:?}"
        );
        assert_eq!(*calls.borrow(), vec![1, 2]);
        let (backends, _) = enumerate(&quarantine);
        assert!(!backends.contains(wgpu::Backends::VULKAN), "{backends:?}");
        assert!(backends.contains(wgpu::Backends::DX12 | wgpu::Backends::GL), "{backends:?}");

        // Doctor's second look and a second open: the same list, Vulkan refused unopened.
        let (after, second) = open(&quarantine);
        assert_eq!(after, before);
        assert!(
            matches!(&second, Ok((2, Some(notice))) if notice.contains("Parent device is lost (an earlier open in this process")),
            "{second:?}"
        );
        assert_eq!(*calls.borrow(), vec![1, 2, 2], "the Vulkan driver was called again");
        // The other GPU's Vulkan entry is refused too: one driver for all GPUs of the backend.
        let (adapters, candidates) = enumerate(&quarantine).1;
        let other = candidates.iter().position(|c| c.name.contains("4060")).unwrap_or(usize::MAX);
        assert!(Quarantine::guarded(&quarantine, &adapters, &candidates, other, driver).is_err());
        assert_eq!(calls.borrow().len(), 3);

        let below = Mutex::new(Quarantine::new());
        let short = |_: &usize, c: &Candidate| {
            Err::<usize, _>(DeviceError::BelowBaseline { device: c.name.clone(), shortfalls: Vec::new() })
        };
        assert!(Quarantine::guarded(&below, &adapters, &candidates, 0, short).is_err());
        assert!(below.lock().is_ok_and(|q| q.enumerated(wgpu::Backends::all()) == wgpu::Backends::all()));
    }
}
