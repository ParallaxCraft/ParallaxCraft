//! The depth maps of C5 on the GPU (plans/speed.md §S4 "C5 depth maps"; the kernel form of
//! §S3). Three kernels, one method: the CPU kernel `mvs.cpu_sweep/1` ([`crate::sweep`],
//! [`crate::filter`]) is the reference, and a map from the GPU has the same header, the same
//! schema, and values within the band of [`check`].
//!
//! - **Kernel 1, the sweep** (`sweep.wgsl`, entry `sweep`): per pixel of the reference view,
//!   the admissible interval, the hypotheses by projected shift with the same widening and
//!   budget, the same cost and support rules, the best accepted hypothesis with the nearer one
//!   on equal ranks, and its refinement. Out: the swept depth and half the hypothesis spacing.
//! - **Kernel 2, the normal pass** (`sweep.wgsl`, entry `slanted`): the plane fit of each swept
//!   pixel from the swept depths of its window, the slanted refinement, the final score. Out:
//!   depth, normal code, and per pixel the inliers with the flags swept, with a normal, valid.
//! - **Kernel 3, the filter's evidence** (`evidence.wgsl` on `maps.wgsl`): the geometric
//!   evidence test of each valid sample against each planned neighbour map, with the reprojection
//!   and the triangulation angle. Out: per sample the [`Votes`] bits. The vote (integer weights
//!   summed in neighbour order), small-region removal, the levels and the footprint summary stay
//!   on the CPU ([`crate::filter::finish`]): the same bytes whichever kernel gave the evidence.
//!
//! `maps.wgsl` is the device form of [`crate::filter::SampleMap`], [`crate::filter::lookup`] and
//! [`crate::filter::evidence`], for every kernel that reads depth maps (C6 fusion and C8 put it
//! before their own WGSL and bind group 1 as [`MapSet`] does).
//!
//! **Data.** The grey views are one `rg32uint` texture array (grey bits, mask: the mask is a
//! channel of its own, rule 2), layer 0 the reference and layer j + 1 planned neighbour j, each
//! written once per task; a bilinear read is four texel loads and the CPU formula (rule 4). The
//! maps of the filter are an `rg32uint` array (depth bits, normal code) and an `r8uint` array of
//! their validity. All geometry is relative to the reference camera, formed in `f64` on the CPU
//! and cast once (rule 1): poses, the projection rows K·R and K·t of each neighbour, the work
//! volume as slabs relative to the camera centre.
//!
//! **Passes.** A pass is a band of whole rows (rule 5): no result depends on the band, so two
//! pass sizes give the same bytes (the check holds it). Kernel 2 runs after every band of
//! kernel 1, as it reads the swept depths of the window.
//!
//! **Memory and limits.** At full size of a 12 MP photo (4000 × 3000) with 16 neighbours: the
//! views 17 × 12 MP × 8 bytes = 1.63 GB, the five pixel buffers 0.24 GB; the filter's maps 17 ×
//! 12 MP × 9 bytes = 1.84 GB and its votes 0.1 GB. The registry asks [`GPU_MEMORY`] for each. A
//! view past the baseline (a side above 8192, a pixel buffer above the 128 MiB storage binding:
//! more than 33.5 MP) is [`GpuError::TooLarge`], and the task runs its CPU variant at the same
//! size: the GPU never lowers the resolution. The propagation cuts its atlas into pieces within
//! the side and its pixel buffers into row regions within one binding and one buffer
//! ([`propagate`]), so its limit is its memory, not the size of a map.

use std::sync::atomic::AtomicBool;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthMap, DepthView, MAX_NEIGHBOURS, MapOutcome, encode_normal,
};
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelRegistry, KernelVariant, NumericClass,
    RegistryError, ResourceRequest,
};

use crate::filter::{FilterCounts, SampleMap, Votes, finish};
use crate::params::DepthParams;
use crate::plan::{DepthPlan, ViewPlan};
use crate::sweep::{Cancelled, SweepCounts, header};
use crate::view::GreyView;

pub mod check;
pub mod propagate;
pub mod vote;

/// The kernel of pass A (kernels 1 and 2).
pub const SWEEP_KERNEL: &str = "mvs.sweep";
/// The kernel of the filter's evidence (kernel 3).
pub const FILTER_KERNEL: &str = "mvs.filter";
/// The version of both kernels: the method of `mvs.cpu_sweep/1` and the output meaning.
pub const KERNEL_VERSION: u32 = 1;
/// The GPU memory each kernel asks for: its working set at full size of a 12 MP photo with 16
/// neighbours (the module text), rounded up.
pub const GPU_MEMORY: u64 = 2 << 30;
/// The pixels of the 12 MP photo (4000 × 3000) that [`GPU_MEMORY`] is sized for.
pub const PIXELS_12MP: u64 = 12_000_000;

/// The GPU memory of a sweep or filter task whose largest view has `map_pixels` pixels at the
/// map size: [`GPU_MEMORY`] for 12 MP, in proportion (the views and maps are per pixel; a
/// 24 MP photo needs twice as much, pxc-bojt).
pub fn gpu_memory(map_pixels: u64) -> u64 {
    GPU_MEMORY.div_ceil(PIXELS_12MP).saturating_mul(map_pixels)
}

/// The device bytes of one pixel of a [`MapSet`]: depth and normal code (8), validity (1).
pub const MAP_BYTES: u64 = 9;
/// The CPU slots of the GPU variant of pass A: the photos of a task are read and undistorted in
/// parallel on them before it holds the GPU, and its map is assembled on them after. Four, not
/// more: four pass A tasks in flight then fit a node of 16 slots, eight of 32. The stage plans
/// every pass A task before any filter, so a filter never takes the slots of a pass A task that
/// waits for them.
pub const SWEEP_CPU_SLOTS: u32 = 4;
/// The CPU slots of the GPU variant of the propagation (pass A and pass B). Three: a task keeps
/// about 1.5 cores busy over its time, and eight of them then leave a node of 32 slots room for
/// a filter task, which else waits until the last pass A task has its slots (on `phone-28` at
/// 1/2 every filter ran after them, 6 s with the device idle: pxc-1scd).
pub const PROPAGATE_CPU_SLOTS: u32 = 3;
/// The CPU slots of the GPU variant of the filter: it reads its maps, packs them, finishes the
/// votes and reduces the stored levels in parallel on them; the device has about a twentieth of
/// its time. With one slot, the filters after the last pass A task took 7 s of C5's 18 s on
/// `phone-28` at 1/2 with the device idle; with four the stage took 2 s less (pxc-wygw).
pub const FILTER_CPU_SLOTS: u32 = 4;
/// Pixels of one pass, at most (whole rows; at least one row): well under a second of the
/// sweep on a small GPU. The first pass of a paced loop ([`Passes::Paced`]).
pub const PASS_PIXELS: u64 = 1 << 15;

/// How the pass loops of a kernel size their passes (plans/speed.md §S3 rule 5: the pixels of
/// a pass are independent, so the pass size is scheduling only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Passes {
    /// Passes of at most this many pixels (whole rows): the check's two pass sizes.
    Pixels(u64),
    /// Passes sized from the device's own throughput, each about
    /// [`parallaxcraft_gpu::runner::PASS_TARGET`] ([`Runner::run_paced_passes`]), the first of
    /// [`PASS_PIXELS`]: the stage's tasks.
    Paced,
}

/// The matching window radius and the fit radius of the WGSL (`R`): other values are work for
/// the CPU kernel.
const RADIUS: i32 = 2;
/// The workgroup side of the kernels (8 × 8).
const GROUP: u32 = 8;
const SWEPT: u32 = 0x40000;
const WITH_NORMAL: u32 = 0x20000;
const VALID: u32 = 0x10000;

/// The WGSL of kernels 1 and 2.
pub const SWEEP_WGSL: &str = include_str!("sweep.wgsl");
/// The shared depth-map module (bind group 1): to be put before a kernel's own WGSL.
pub const MAPS_WGSL: &str = include_str!("maps.wgsl");
/// The WGSL of kernel 3.
pub const EVIDENCE_WGSL: &str = concat!(include_str!("maps.wgsl"), include_str!("evidence.wgsl"));

/// The host memory that the kernels' GPU variants declare, sized for a typical task (a task
/// that knows its size declares its own, `TaskKind::memory`).
pub const HOST_MEMORY: u64 = 2 << 30;

/// Registers the kernels (pass A by sweep and by propagation, pass B, the filter's evidence, the
/// sum vote): the GPU variant first, then the CPU variant.
pub fn register(registry: &mut KernelRegistry) -> Result<(), RegistryError> {
    for (id, cpu_slots) in [
        (SWEEP_KERNEL, SWEEP_CPU_SLOTS),
        (propagate::PROPAGATE_KERNEL, PROPAGATE_CPU_SLOTS),
        (propagate::PASS_B_KERNEL, PROPAGATE_CPU_SLOTS),
        (FILTER_KERNEL, FILTER_CPU_SLOTS),
        (vote::VOTE_KERNEL, FILTER_CPU_SLOTS),
    ] {
        registry.register(KernelEntry {
            id: KernelId::new(id)?,
            version: KERNEL_VERSION,
            class: NumericClass::Tolerant,
            variants: vec![
                KernelVariant {
                    profile: ExecutionProfile::gpu(),
                    resources: ResourceRequest { cpu_slots, ..ResourceRequest::gpu(GPU_MEMORY, HOST_MEMORY) },
                },
                KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(2 << 30) },
            ],
        })?;
    }
    Ok(())
}

/// A compute pipeline of the kernels: its name (the runner's key), its WGSL and its entry point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pipeline {
    name: &'static str,
    wgsl: &'static str,
    pub(crate) entry: &'static str,
}

impl Pipeline {
    /// The pipeline on `runner`, compiled on first use.
    pub(crate) fn on(&self, runner: &Runner) -> Result<wgpu::ComputePipeline, GpuError> {
        runner.pipeline(self.name, self.wgsl, self.entry)
    }
}

/// Kernel 1, the sweep.
const SWEEP: Pipeline = Pipeline { name: "mvs.sweep.sweep", wgsl: SWEEP_WGSL, entry: "sweep" };
/// Kernel 2, the normal pass (also the propagation's last pass).
pub(crate) const SLANTED: Pipeline =
    Pipeline { name: "mvs.sweep.slanted", wgsl: SWEEP_WGSL, entry: "slanted" };
/// Kernel 3, the filter's evidence.
const EVIDENCE: Pipeline = Pipeline { name: "mvs.filter.evidence", wgsl: EVIDENCE_WGSL, entry: "evidence" };

/// Compiles the pipelines of `kernel` on `runner` before its first call: a task does it while
/// it reads, before it holds the device (plans/speed.md §S3 "Who holds the GPU when"), so its
/// hold has no compile. The kernel's calls then find them compiled.
pub fn prepare(runner: &Runner, kernel: &str) -> Result<(), GpuError> {
    let list: &[Pipeline] = match kernel {
        SWEEP_KERNEL => &[SWEEP, SLANTED],
        propagate::PROPAGATE_KERNEL | propagate::PASS_B_KERNEL => &propagate::PIPELINES,
        FILTER_KERNEL => &[EVIDENCE],
        vote::VOTE_KERNEL => &vote::PIPELINES,
        vote::BY_IMAGE_WARM_UP => &vote::BY_IMAGE_PIPELINES,
        _ => &[],
    };
    for p in list {
        p.on(runner)?;
    }
    Ok(())
}

/// Little-endian 32-bit words of a uniform or storage struct, in WGSL layout order (the kernels
/// of the stages that read depth maps write theirs with it too).
#[derive(Debug, Default)]
pub struct Words(pub Vec<u8>);

impl Words {
    /// Values cast to `f32` once.
    pub fn f(&mut self, values: &[f64]) -> &mut Self {
        for v in values {
            self.0.extend((*v as f32).to_le_bytes());
        }
        self
    }

    pub fn u(&mut self, values: &[u32]) -> &mut Self {
        for v in values {
            self.0.extend(v.to_le_bytes());
        }
        self
    }

    /// A vec4 of three values and a fourth.
    pub fn v4(&mut self, v: &Vector3<f64>, w: f64) -> &mut Self {
        self.f(&[v.x, v.y, v.z, w])
    }
}

fn too_large(what: String) -> GpuError {
    GpuError::TooLarge(what)
}

/// The rotation of a pose as a matrix (scene to camera).
fn rotation(pose_rotation: &UnitQuaternion<f64>) -> Matrix3<f64> {
    pose_rotation.to_rotation_matrix().into_inner()
}

/// Checks a raster against the baseline: its side, its pixel buffers, its dispatch width.
fn check_raster(runner: &Runner, kernel: &str, w: u32, h: u32, bytes_per_pixel: u64) -> Result<(), GpuError> {
    let limits = runner.limits();
    let side = limits.max_texture_dimension_2d;
    let pixels = u64::from(w) * u64::from(h);
    if w == 0 || h == 0 {
        return Err(GpuError::Kernel(format!("{kernel}: an empty view")));
    }
    if w > side || h > side {
        return Err(too_large(format!(
            "{kernel}: a {w} × {h} view, where the baseline allows {side} × {side}"
        )));
    }
    if pixels * bytes_per_pixel > limits.max_storage_buffer_binding_size {
        return Err(too_large(format!(
            "{kernel}: {pixels} pixels of {bytes_per_pixel} bytes, where the baseline binds {} bytes",
            limits.max_storage_buffer_binding_size
        )));
    }
    if w.div_ceil(GROUP) > limits.max_compute_workgroups_per_dimension {
        return Err(too_large(format!("{kernel}: a {w} wide view")));
    }
    Ok(())
}

/// Whole rows of a pass of at most `pass_pixels`: at least one, in eights where the band holds
/// eight (the workgroup height), and within one dispatch.
fn pass_rows(runner: &Runner, w: u32, pass_pixels: u64) -> u64 {
    let rows = (pass_pixels / u64::from(w)).max(1);
    let rows = if rows >= u64::from(GROUP) { rows / u64::from(GROUP) * u64::from(GROUP) } else { rows };
    rows.min(u64::from(runner.limits().max_compute_workgroups_per_dimension) * u64::from(GROUP))
}

/// The pass loop `label` over the `h` rows of a raster `w` pixels wide, with passes as `passes`
/// says: `record` records the commands of a band of rows.
fn row_passes(
    runner: &Runner,
    label: &str,
    (w, h): (u32, u32),
    passes: Passes,
    cancel: &AtomicBool,
    record: impl FnMut(&mut wgpu::CommandEncoder, std::ops::Range<u64>) -> Result<(), GpuError>,
) -> Result<PassStats, GpuError> {
    match passes {
        Passes::Pixels(pixels) => {
            runner.run_passes(u64::from(h), pass_rows(runner, w, pixels), cancel, record, |_, _| {})
        }
        Passes::Paced => {
            let range = (pass_rows(runner, w, PASS_PIXELS), pass_rows(runner, w, u64::MAX));
            runner.run_paced_passes(label, u64::from(h), range, cancel, record, |_, _| {})
        }
    }
}

/// The pass loop of one kernel over the rows of a `w × h` raster.
#[allow(clippy::too_many_arguments)]
fn rows_kernel(
    runner: &Runner,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind: &[&wgpu::BindGroup],
    pass: &Buffer,
    (w, h): (u32, u32),
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<PassStats, GpuError> {
    let groups_x = w.div_ceil(GROUP);
    row_passes(runner, label, (w, h), passes, cancel, |encoder, rows| {
        let (row0, n) = (rows.start as u32, (rows.end - rows.start) as u32);
        // Written on the queue before this pass's commands, after the earlier passes.
        runner.queue().write_buffer(pass.wgpu(), 0, &Words::default().u(&[row0, n, 0, 0]).0);
        let mut cp = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        cp.set_pipeline(pipeline);
        for (g, b) in bind.iter().enumerate() {
            cp.set_bind_group(g as u32, *b, &[]);
        }
        cp.dispatch_workgroups(groups_x, n.div_ceil(GROUP), 1);
        Ok(())
    })
}

/// A bind group of `group` of a pipeline from `(binding, resource)` pairs, in the runner's error
/// scope.
pub fn bind_group(
    runner: &Runner,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    group: u32,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> Result<wgpu::BindGroup, GpuError> {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
        .collect();
    runner.scoped(|| {
        runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(group),
            entries: &entries,
        })
    })
}

/// The little-endian 32-bit words of downloaded bytes.
pub fn words_of(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
}

/// The intrinsics of a view as the first two vec4 of a WGSL view: (fx, fy, skew, cx), (cy, a, b, c).
fn intrinsics(words: &mut Words, v: &DepthView, rest: [f64; 3]) {
    words.f(&[v.fx, v.fy, v.skew, v.cx, v.cy, rest[0], rest[1], rest[2]]);
}

/// The mask bit of a view word (sweep.wgsl `MASKED`): set where the pixel is not valid.
const MASKED: u32 = 0x8000_0000;

/// The texel bytes of a grey view: one word per pixel, the bits of its grey value with the mask
/// in the sign bit. A grey value is never negative, so the other 31 bits hold it exactly (a
/// negative zero becomes zero).
fn view_texels(g: &GreyView) -> Vec<u8> {
    let mut out = Vec::with_capacity(g.grey.len() * 4);
    for (v, m) in g.grey.iter().zip(&g.mask) {
        debug_assert!(!*m || *v >= 0.0, "a valid grey value below zero: {v}");
        let word = if *m { v.to_bits() & !MASKED } else { MASKED };
        out.extend(word.to_le_bytes());
    }
    out
}

/// What the GPU pass A gives besides the estimate: for the check.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepExtra {
    /// The swept depth of kernel 1, per pixel (0: not swept); empty unless asked for.
    pub swept: Vec<f32>,
    /// Half the hypothesis spacing at the swept depth, per pixel (0: not swept); empty unless
    /// asked for.
    pub half_spacing: Vec<f32>,
    /// The flags word of each pixel (inliers, valid, with a normal, swept).
    pub flags: Vec<u32>,
}

/// Pass A of one reference image on the GPU: the same inputs and the same result as
/// [`crate::sweep::pass_a`], within the band of [`check`]. `passes`: how its loops size their
/// passes. A raster or a parameter the WGSL does not hold (window or fit radius other
/// than 2, more than 16 neighbours) is [`GpuError::TooLarge`]: the CPU variant takes the task.
#[allow(clippy::too_many_arguments)]
pub fn pass_a<R: std::ops::Deref<Target = Runner>>(
    runner: R,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthEstimate, SweepCounts, PassStats), GpuError> {
    pass_a_with(runner, plan, view_plan, reference, neighbours, absent, params, passes, cancel, false)
        .map(|(e, c, s, _)| (e, c, s))
}

/// [`pass_a`] and its [`SweepExtra`]; the swept depths and the spacing are downloaded only
/// `with_extra` (the check).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pass_a_with<R: std::ops::Deref<Target = Runner>>(
    lease: R,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
    with_extra: bool,
) -> Result<(DepthEstimate, SweepCounts, PassStats, SweepExtra), GpuError> {
    let n = reference.view.pixels();
    let rotation_ok = plan.volume.rotation();
    if !neighbours.iter().any(Option::is_some) || rotation_ok.is_err() {
        // Nothing to sweep: the CPU kernel only writes the empty map.
        let flag = || cancel.load(std::sync::atomic::Ordering::Relaxed);
        let (e, c) = crate::sweep::pass_a(plan, view_plan, reference, neighbours, absent, params, &flag)
            .map_err(|Cancelled| GpuError::Cancelled)?;
        let extra = SweepExtra { swept: vec![0.0; n], half_spacing: vec![0.0; n], flags: vec![0; n] };
        return Ok((e, c, PassStats::default(), extra));
    }
    let (stats, swept, half_spacing, outputs) = sweep_on_device(
        &lease,
        (plan, view_plan, reference, neighbours),
        params,
        passes,
        cancel,
        with_extra,
    )?;
    // The device's part has ended (its buffers went back with the helper's locals): the map is
    // assembled without it.
    drop(lease);
    let (estimate, counts, flags) = normal_pass_map((plan, view_plan, reference), absent, params, outputs);
    Ok((estimate, counts, stats, SweepExtra { swept, half_spacing, flags }))
}

/// The device part of [`pass_a_with`]: kernels 1 and 2 and the downloads.
fn sweep_on_device(
    runner: &Runner,
    (plan, view_plan, reference, neighbours): (&DepthPlan, &ViewPlan, &GreyView, &[Option<&GreyView>]),
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
    with_extra: bool,
) -> Result<(PassStats, Vec<f32>, Vec<f32>, Outputs), GpuError> {
    let view = reference.view;
    let (w, h) = (view.width, view.height);
    let n = view.pixels();
    check_inputs(runner, SWEEP_KERNEL, reference, neighbours, params)?;

    let u = sweep_uniform(plan, view_plan, reference, neighbours, params);
    let sweep = SWEEP.on(runner)?;
    let slanted = SLANTED.on(runner)?;
    let uniform = wgpu::BufferUsages::UNIFORM;
    let params_buf = runner.upload("mvs.sweep.params", &u, uniform)?;
    let pass = runner.buffer("mvs.sweep.pass", 16, uniform | wgpu::BufferUsages::COPY_DST)?;
    let views = upload_views(runner, reference, neighbours)?;
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let bytes = n as u64 * 4;
    let sweep_depth = runner.buffer("mvs.sweep.depth0", bytes, storage)?;
    let sweep_half = runner.buffer("mvs.sweep.half", bytes, storage)?;
    let out_depth = runner.buffer("mvs.sweep.depth", bytes, storage)?;
    let out_normal = runner.buffer("mvs.sweep.normal", bytes, storage)?;
    let out_flags = runner.buffer("mvs.sweep.flags", bytes, storage)?;
    let mut common = vec![(0, params_buf.binding()), (1, pass.binding())];
    common.extend(views.bindings());
    common.extend([(3, sweep_depth.binding()), (4, sweep_half.binding())]);
    let bind_sweep = bind_group(runner, "mvs.sweep.sweep", &sweep, 0, &common)?;
    let mut all = common.clone();
    all.extend([(5, out_depth.binding()), (6, out_normal.binding()), (7, out_flags.binding())]);
    let bind_slanted = bind_group(runner, "mvs.sweep.slanted", &slanted, 0, &all)?;
    let s1 = rows_kernel(runner, "mvs.sweep.sweep", &sweep, &[&bind_sweep], &pass, (w, h), passes, cancel)?;
    let s2 =
        rows_kernel(runner, "mvs.sweep.slanted", &slanted, &[&bind_slanted], &pass, (w, h), passes, cancel)?;
    let stats = s1 + s2;

    let (swept, half_spacing): (Vec<f32>, Vec<f32>) = if with_extra {
        (
            words_of(&runner.download(&sweep_depth)?).map(f32::from_bits).collect(),
            words_of(&runner.download(&sweep_half)?).map(f32::from_bits).collect(),
        )
    } else {
        (vec![0.0; n], vec![0.0; n])
    };
    if swept.len() != n || half_spacing.len() != n {
        return Err(GpuError::Kernel(format!("{SWEEP_KERNEL}: outputs of another size than {n}")));
    }
    let outputs = Outputs::download(runner, SWEEP_KERNEL, n, (&out_depth, &out_normal, &out_flags))?;
    Ok((stats, swept, half_spacing, outputs))
}

/// The checks of the inputs of a pass A kernel: the window and fit radius of the WGSL, at most
/// 16 neighbours, every view within the baseline and of its own size.
fn check_inputs(
    runner: &Runner,
    kernel: &str,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    params: &DepthParams,
) -> Result<(), GpuError> {
    if params.window_radius != RADIUS || params.fit_radius != RADIUS {
        return Err(too_large(format!(
            "{kernel}: a window radius {} and fit radius {}, where the kernel has {RADIUS}",
            params.window_radius, params.fit_radius
        )));
    }
    if neighbours.len() > MAX_NEIGHBOURS {
        return Err(too_large(format!("{kernel}: {} neighbours", neighbours.len())));
    }
    for g in std::iter::once(reference).chain(neighbours.iter().flatten().copied()) {
        let (gw, gh) = (g.view.width, g.view.height);
        if g.grey.len() != g.view.pixels() || g.mask.len() != g.view.pixels() {
            return Err(GpuError::Kernel(format!("{kernel}: a {gw} × {gh} view with other lengths")));
        }
        check_raster(runner, kernel, gw, gh, 4)?;
    }
    Ok(())
}

/// The grey views of a pass A kernel on the device: the texture array (binding 2) and the
/// sampler of its gathers (binding 14).
struct Views {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    corner: wgpu::Sampler,
}

impl Views {
    /// The two bindings of the views, for a bind group of an entry that reads them.
    fn bindings(&self) -> [(u32, wgpu::BindingResource<'_>); 2] {
        [
            (2, wgpu::BindingResource::TextureView(&self.view)),
            (14, wgpu::BindingResource::Sampler(&self.corner)),
        ]
    }
}

/// The grey views of a pass A kernel as one texture array: layer 0 the reference, layer j + 1
/// planned neighbour j (1 × 1 for an absent one). The sampler only addresses the 2 × 2 texels of
/// a gather (nearest, clamped to the edge): the kernel interpolates them itself (rule 4).
fn upload_views(
    runner: &Runner,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
) -> Result<Views, GpuError> {
    use rayon::prelude::*;
    let mut sizes = vec![(reference.view.width, reference.view.height)];
    sizes.extend(neighbours.iter().map(|g| g.map_or((1, 1), |g| (g.view.width, g.view.height))));
    // The layers are packed side by side first (on the task's CPU slots), then uploaded in order.
    let layers: Vec<Option<&GreyView>> =
        std::iter::once(Some(reference)).chain(neighbours.iter().copied()).collect();
    let mut packed: Vec<Option<Vec<u8>>> = layers.par_iter().map(|g| g.map(view_texels)).collect();
    let (texture, view) =
        runner.texture_array("mvs.sweep.views", wgpu::TextureFormat::R32Uint, &sizes, |z| {
            packed.get_mut(z).and_then(Option::take)
        })?;
    let corner = corner_sampler(runner)?;
    Ok(Views { _texture: texture, view, corner })
}

/// The sampler of a kernel's gathers: it only addresses the 2 × 2 texels (nearest, clamped).
fn corner_sampler(runner: &Runner) -> Result<wgpu::Sampler, GpuError> {
    runner.scoped(|| {
        runner
            .device()
            .create_sampler(&wgpu::SamplerDescriptor { label: Some("mvs.corner"), ..Default::default() })
    })
}

/// The map of a GPU pass A from the outputs of kernel 2 (depth, normal code, flags per pixel),
/// with its counts and the flags.
fn normal_pass_map(
    (plan, view_plan, reference): (&DepthPlan, &ViewPlan, &GreyView),
    absent: Vec<Absent>,
    params: &DepthParams,
    Outputs { depth, codes, flags }: Outputs,
) -> (DepthEstimate, SweepCounts, Vec<u32>) {
    let view = reference.view;
    let n = view.pixels();
    let mut counts = SweepCounts {
        in_view: reference.mask.iter().filter(|m| **m).count() as u64,
        ..SweepCounts::default()
    };
    let mut estimate_depth = vec![0.0f32; n];
    let mut normal = vec![[0i16; 2]; n];
    let mut inliers = vec![0u16; n];
    let mut valid = vec![false; n];
    for i in 0..n {
        let f = flags[i];
        counts.swept += u64::from(f & SWEPT != 0);
        counts.with_normal += u64::from(f & WITH_NORMAL != 0);
        if f & VALID != 0 && depth[i].is_finite() && depth[i] > 0.0 {
            counts.valid += 1;
            estimate_depth[i] = depth[i];
            normal[i] = [(codes[i] & 0xffff) as u16 as i16, (codes[i] >> 16) as u16 as i16];
            inliers[i] = (f & 0xffff) as u16;
            valid[i] = true;
        }
    }
    let outcome = if counts.valid > 0 {
        MapOutcome::Depth
    } else {
        let reason = if counts.in_view == 0 { "no_image_data" } else { "no_support" };
        MapOutcome::Empty { reason: reason.into() }
    };
    let header =
        header(plan, view_plan, view, absent, params, outcome, counts.valid, &estimate_depth, &valid, None);
    let estimate = DepthEstimate {
        header,
        view_mask: reference.mask.clone(),
        depth: estimate_depth,
        normal,
        inliers,
        valid,
        coarse: Vec::new(),
    };
    (estimate, counts, flags)
}

/// The outputs of kernel 2 on the host: depth, normal code and flags per pixel.
struct Outputs {
    depth: Vec<f32>,
    codes: Vec<u32>,
    flags: Vec<u32>,
}

impl Outputs {
    /// Downloads the outputs of kernel 2 of a view of `n` pixels.
    fn download(
        runner: &Runner,
        kernel: &str,
        n: usize,
        (out_depth, out_normal, out_flags): (&Buffer, &Buffer, &Buffer),
    ) -> Result<Self, GpuError> {
        let [depth, codes, flags]: [Vec<u8>; 3] = runner
            .download_all(&[out_depth, out_normal, out_flags])?
            .try_into()
            .map_err(|_| GpuError::Kernel(format!("{kernel}: not three outputs")))?;
        let depth: Vec<f32> = words_of(&depth).map(f32::from_bits).collect();
        let codes: Vec<u32> = words_of(&codes).collect();
        let flags: Vec<u32> = words_of(&flags).collect();
        if depth.len() != n || codes.len() != n || flags.len() != n {
            return Err(GpuError::Kernel(format!("{kernel}: outputs of another size than {n}")));
        }
        Ok(Self { depth, codes, flags })
    }
}

/// The uniform of kernels 1 and 2 (`Params` of sweep.wgsl): every value in the frame of the
/// reference camera, formed in `f64` and cast once. `neighbours` holds at most 16.
fn sweep_uniform(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    params: &DepthParams,
) -> Vec<u8> {
    let view = reference.view;
    let (w, h) = (view.width, view.height);
    let rr = rotation(&view.pose.rotation);
    let tr = view.pose.translation;
    let vol_rot = plan.volume.rotation().unwrap_or_else(|_| UnitQuaternion::identity());
    let m = rotation(&vol_rot) * rr.transpose();
    let origin = vol_rot * view.centre();
    let (lo, hi): (Vec<f64>, Vec<f64>) =
        (0..3).map(|a| (plan.volume.min[a] - origin[a], plan.volume.max[a] - origin[a])).unzip();
    let samples = ((2 * RADIUS + 1) * (2 * RADIUS + 1)) as f64;
    let max_invalid = (params.max_invalid_share * samples).floor().clamp(0.0, samples) as u32;
    let flat = |range: f32| params.flat_sigma * (f64::from(range) + 1.0) / 256.0;
    let cos_incidence = params.max_incidence_deg.to_radians().cos();
    let budget = params.hypothesis_budget as f64;
    let mut present = 0u32;
    for (j, g) in neighbours.iter().enumerate() {
        if g.is_some() {
            present |= 1 << j;
        }
    }
    let mut u = Words::default();
    intrinsics(&mut u, &view, [flat(reference.range), cos_incidence, 0.0]);
    u.u(&[w, h, max_invalid, params.min_valid_samples as u32]);
    for (a, low) in lo.iter().enumerate() {
        u.v4(&m.row(a).transpose(), *low);
    }
    u.f(&[hi[0], hi[1], hi[2], 0.0]);
    match view_plan.proposal {
        Some([a, b]) => u.f(&[a, b, 1.0, 0.0]),
        None => u.f(&[0.0; 4]),
    };
    u.f(&[
        1.0 / (2.0 * params.sigma_space * params.sigma_space),
        1.0 / (2.0 * params.sigma_grey * params.sigma_grey),
        0.0,
        0.0,
    ]);
    u.f(&[params.relative_factor, params.relative_floor, params.absolute_bound, params.rejection_cost]);
    u.f(&[params.shift_step_in, params.shift_step_out, budget, (params.outside_share * budget).floor()]);
    u.f(&[params.fit_residual, params.fit_distance, params.radius_cap, params.fit_min_points as f64]);
    u.u(&[
        neighbours.len() as u32,
        present,
        params.best_k.min(u32::MAX as usize) as u32,
        params.refine_rounds,
    ]);
    u.u(&[params.fit_rounds, 0, 0, 0]);
    let step_x = Vector3::new(1.0 / view.fx, 0.0, 0.0);
    let step_y = Vector3::new(-view.skew / (view.fx * view.fy), 1.0 / view.fy, 0.0);
    for j in 0..MAX_NEIGHBOURS {
        let Some(g) = neighbours.get(j).copied().flatten() else {
            u.f(&[0.0; 28]).u(&[0; 4]);
            continue;
        };
        let v = &g.view;
        let r = rotation(&v.pose.rotation) * rr.transpose();
        let t = v.pose.translation - r * tr;
        let k = Matrix3::new(v.fx, v.skew, v.cx, 0.0, v.fy, v.cy, 0.0, 0.0, 1.0);
        let (kr, kt) = (k * r, k * t);
        for a in 0..3 {
            u.v4(&r.row(a).transpose(), t[a]);
        }
        u.v4(&kr.row(0).transpose(), kt.x);
        u.v4(&kr.row(1).transpose(), kt.y);
        u.v4(&(kr * step_x), flat(g.range));
        u.v4(&(kr * step_y), 0.0);
        u.u(&[v.width, v.height, j as u32 + 1, 0]);
    }
    u.0
}

/// One map of a [`MapSet`]: a level of a depth view (arrays over a region of the view), the
/// window of its pixels to put on the device, and the linear map from the query frame of the
/// kernel to the view frame (`x_map = from_query.0 · x + from_query.1`, formed in `f64` and cast
/// once).
#[derive(Clone, Copy, Debug)]
pub struct MapLevel<'a> {
    pub view: DepthView,
    /// The pixels `[x0, y0, width, height]` of the view that the arrays below cover, row by row
    /// (the whole view, or the region of a ranged read). A pixel of the window outside it has no
    /// sample on the device.
    pub region: [u32; 4],
    pub depth: &'a [f32],
    pub normal: &'a [[i16; 2]],
    pub valid: &'a [bool],
    /// The confidence of each sample, put in the validity texture of a valid sample (at least
    /// 1: `map_mark` of `maps.wgsl`); None: 1.
    pub confidence: Option<&'a [u8]>,
    /// The pixels `[x0, y0, width, height]` on the device, clipped to the view; a pixel outside
    /// has no sample.
    pub window: [u32; 4],
    pub from_query: (Matrix3<f64>, Vector3<f64>),
}

impl<'a> MapLevel<'a> {
    /// Level 0 of an estimate, whole, with its pose relative to the camera `frame` of the query
    /// frame.
    pub fn of_estimate(e: &'a DepthEstimate, frame: &DepthView) -> Self {
        let v = e.header.view;
        let r = rotation(&v.pose.rotation) * rotation(&frame.pose.rotation).transpose();
        let t = v.pose.translation - r * frame.pose.translation;
        Self {
            view: v,
            region: [0, 0, v.width, v.height],
            depth: &e.depth,
            normal: &e.normal,
            valid: &e.valid,
            confidence: None,
            window: [0, 0, v.width, v.height],
            from_query: (r, t),
        }
    }

    /// The window clipped to the view: `[x0, y0, width, height]`, at least one pixel.
    fn clipped(&self) -> [u32; 4] {
        let (w, h) = (self.view.width, self.view.height);
        let x0 = self.window[0].min(w.saturating_sub(1));
        let y0 = self.window[1].min(h.saturating_sub(1));
        [x0, y0, self.window[2].min(w - x0).max(1), self.window[3].min(h - y0).max(1)]
    }
}

/// Depth maps on the device for kernels that read them (bind group 1 of `maps.wgsl`): map 0 and
/// the rest, each with its view, the window of its pixels on the device, and the linear map from
/// the query frame (`x_map = R·x + t`).
#[derive(Debug)]
pub struct MapSet {
    _data: wgpu::Texture,
    data: wgpu::TextureView,
    _valid: wgpu::Texture,
    valid: wgpu::TextureView,
    maps: Buffer,
    rules: Buffer,
    /// The maps of the set: map 0 and the rest.
    layers: usize,
}

impl MapSet {
    /// Uploads the windows of `maps` (None: absent, its layer empty): [`MAP_BYTES`] for each
    /// pixel of a window, one layer on the host at a time.
    pub fn of_levels(
        runner: &Runner,
        maps: &[Option<MapLevel<'_>>],
        params: &DepthParams,
    ) -> Result<Self, GpuError> {
        let (sizes, words) = map_layout(maps)?;
        Self::put(
            runner,
            (&sizes, &words),
            params,
            |z| maps[z].as_ref().map(map_texels),
            |z| maps[z].as_ref().map(map_marks),
            true,
        )
    }

    /// Writes maps packed on the host ([`PackedMaps`]) to staging on the device of `runner`,
    /// for a task that does it before it holds the device: the copies run with the task's first
    /// pass once it holds it ([`Runner::stage_texture_array`]), so its hold has the transfer
    /// and not the host's copy into staging (plans/speed.md §S3 "Who holds the GPU when").
    pub fn of_packed(runner: &Runner, packed: PackedMaps, params: &DepthParams) -> Result<Self, GpuError> {
        let PackedMaps { sizes, words, mut data, mut valid } = packed;
        Self::put(
            runner,
            (&sizes, &words),
            params,
            |z| data.get_mut(z).and_then(Option::take),
            |z| valid.get_mut(z).and_then(Option::take),
            false,
        )
    }

    /// Writes the layers; `wait`: the upload waits for its copies ([`Runner::texture_array`]),
    /// else they run with the next submission ([`Runner::stage_texture_array`]).
    fn put(
        runner: &Runner,
        (sizes, words): (&[(u32, u32)], &Words),
        params: &DepthParams,
        data: impl FnMut(usize) -> Option<Vec<u8>>,
        valid: impl FnMut(usize) -> Option<Vec<u8>>,
        wait: bool,
    ) -> Result<Self, GpuError> {
        for (w, h) in sizes {
            check_raster(runner, FILTER_KERNEL, *w, *h, 8)?;
        }
        let ((_data, data), (_valid, valid)) = if wait {
            (
                runner.texture_array("mvs.maps.data", wgpu::TextureFormat::Rg32Uint, sizes, data)?,
                runner.texture_array("mvs.maps.valid", wgpu::TextureFormat::R8Uint, sizes, valid)?,
            )
        } else {
            (
                runner.stage_texture_array("mvs.maps.data", wgpu::TextureFormat::Rg32Uint, sizes, data)?,
                runner.stage_texture_array("mvs.maps.valid", wgpu::TextureFormat::R8Uint, sizes, valid)?,
            )
        };
        let maps = runner.upload("mvs.maps.views", &words.0, wgpu::BufferUsages::STORAGE)?;
        let cos = |deg: f64| deg.to_radians().cos();
        let mut r = Words::default();
        r.f(&[
            cos(params.max_incidence_deg),
            params.continuity,
            cos(params.continuity_normal_deg),
            params.radius_cap,
            params.agreement,
            cos(params.normal_agreement_deg),
            0.0,
            0.0,
        ]);
        let rules = runner.upload("mvs.maps.rules", &r.0, wgpu::BufferUsages::UNIFORM)?;
        Ok(Self { _data, data, _valid, valid, maps, rules, layers: sizes.len() })
    }

    /// Bind group 1 of a pipeline whose WGSL starts with [`MAPS_WGSL`].
    pub fn bind(
        &self,
        runner: &Runner,
        pipeline: &wgpu::ComputePipeline,
    ) -> Result<wgpu::BindGroup, GpuError> {
        bind_group(
            runner,
            "mvs.maps",
            pipeline,
            1,
            &[
                (0, self.maps.binding()),
                (1, wgpu::BindingResource::TextureView(&self.data)),
                (2, wgpu::BindingResource::TextureView(&self.valid)),
                (3, self.rules.binding()),
            ],
        )
    }
}

/// The depth (its point's z: its ray has z = 1) and the normal code of each sample of a sample
/// map (the octahedral code decodes and encodes to the same unit vector).
fn sample_codes(s: &SampleMap) -> (Vec<f32>, Vec<[i16; 2]>) {
    use rayon::prelude::*;
    let depth: Vec<f32> = s.points.par_iter().map(|p| p.z as f32).collect();
    let normal: Vec<[i16; 2]> = s.normals.par_iter().map(|n| encode_normal([n.x, n.y, n.z])).collect();
    (depth, normal)
}

/// A sample map as a level of a [`MapSet`]: whole, in its own view frame (`R = I`, `t = 0`).
fn sample_level<'a>(s: &'a SampleMap, depth: &'a [f32], normal: &'a [[i16; 2]]) -> MapLevel<'a> {
    MapLevel {
        view: s.view,
        region: s.window,
        depth,
        normal,
        valid: &s.valid,
        confidence: None,
        window: [0, 0, s.view.width, s.view.height],
        from_query: (Matrix3::identity(), Vector3::zeros()),
    }
}

/// The words of one layer of a [`MapSet`]'s view table (`map_layout`), and the word that holds
/// its layer.
const LAYER_WORDS: usize = 28;
const LAYER_Z_WORD: usize = 23;

/// The view words of an absent map at layer `z`: its layer is one empty texel.
fn absent_layer(words: &mut Words, z: usize) {
    words.f(&[0.0; 20]).u(&[1, 1, 0, z as u32]).u(&[0, 0, 1, 1]);
}

/// The layer sizes and the view words of a [`MapSet`] of `maps` (None: absent, its layer one
/// empty texel).
fn map_layout(maps: &[Option<MapLevel<'_>>]) -> Result<(Vec<(u32, u32)>, Words), GpuError> {
    let mut sizes = Vec::with_capacity(maps.len());
    let mut words = Words::default();
    for (z, m) in maps.iter().enumerate() {
        let Some(m) = m else {
            sizes.push((1, 1));
            absent_layer(&mut words, z);
            continue;
        };
        let v = &m.view;
        let [rx, ry, rw, rh] = m.region.map(u64::from);
        let n = (rw * rh) as usize;
        if rx + rw > u64::from(v.width)
            || ry + rh > u64::from(v.height)
            || m.depth.len() != n
            || m.normal.len() != n
            || m.valid.len() != n
            || m.confidence.is_some_and(|c| c.len() != n)
        {
            return Err(GpuError::Kernel(format!(
                "{FILTER_KERNEL}: a map of another size than its region of the view"
            )));
        }
        let window = m.clipped();
        sizes.push((window[2], window[3]));
        intrinsics(&mut words, v, [0.0; 3]);
        let (r, t) = &m.from_query;
        for a in 0..3 {
            words.v4(&r.row(a).transpose(), t[a]);
        }
        words.u(&[v.width, v.height, 1, z as u32]).u(&window);
    }
    Ok((sizes, words))
}

/// The pixels of a map's window, row by row, `B` bytes each from `f(index in the arrays)`, None
/// outside the region (a generic function, so `f` is inlined into the loop over the pixels).
fn window_bytes<const B: usize>(m: &MapLevel<'_>, f: impl Fn(Option<usize>) -> [u8; B]) -> Vec<u8> {
    let [x0, y0, ww, wh] = m.clipped().map(|v| v as usize);
    let [rx, ry, rw, rh] = m.region.map(|v| v as usize);
    let mut out = Vec::with_capacity(ww * wh * B);
    for y in y0..y0 + wh {
        let row = (ry..ry + rh).contains(&y);
        for x in x0..x0 + ww {
            let inside = row && (rx..rx + rw).contains(&x);
            out.extend_from_slice(&f(inside.then(|| (y - ry) * rw + (x - rx))));
        }
    }
    out
}

/// The data layer of a map: the depth's bits and the normal code of each pixel of its window.
fn map_texels(m: &MapLevel<'_>) -> Vec<u8> {
    window_bytes(m, |i| {
        let (d, c) = i.map_or((0.0, [0, 0]), |i| (m.depth[i], m.normal[i]));
        let code = u32::from(c[0] as u16) | (u32::from(c[1] as u16) << 16);
        let mut b = [0u8; 8];
        b[..4].copy_from_slice(&d.to_bits().to_le_bytes());
        b[4..].copy_from_slice(&code.to_le_bytes());
        b
    })
}

/// The validity layer of a map: 0, or the confidence of a valid sample (at least 1).
fn map_marks(m: &MapLevel<'_>) -> Vec<u8> {
    window_bytes(m, |i| match i.filter(|i| m.valid[*i]) {
        Some(i) => [m.confidence.map_or(1, |c| c[i].max(1))],
        None => [0],
    })
}

/// The layers of a [`MapSet`] packed on the host, for a task that packs them before it holds
/// the device and only uploads them while it does (plans/speed.md §S3 "Who holds the GPU
/// when"): all layers at once, so it holds them all until the upload.
#[derive(Debug)]
pub struct PackedMaps {
    sizes: Vec<(u32, u32)>,
    words: Words,
    data: Vec<Option<Vec<u8>>>,
    valid: Vec<Option<Vec<u8>>>,
}

impl PackedMaps {
    /// The maps of the filter's evidence of `estimate`: the estimate, then its planned neighbour
    /// maps (None: absent), each whole at level 0 in the estimate's camera frame.
    pub fn of_filter(
        estimate: &DepthEstimate,
        neighbours: &[Option<&DepthEstimate>],
    ) -> Result<Self, GpuError> {
        if neighbours.len() > MAX_NEIGHBOURS {
            return Err(too_large(format!("{FILTER_KERNEL}: {} neighbours", neighbours.len())));
        }
        use rayon::prelude::*;
        let view = estimate.header.view;
        let maps: Vec<Option<MapLevel<'_>>> = std::iter::once(Some(estimate))
            .chain(neighbours.iter().copied())
            .map(|m| m.map(|e| MapLevel::of_estimate(e, &view)))
            .collect();
        let (sizes, words) = map_layout(&maps)?;
        // The maps are packed in parallel, on the task's slots.
        let (data, valid) =
            maps.par_iter().map(|m| (m.as_ref().map(map_texels), m.as_ref().map(map_marks))).unzip();
        Ok(Self { sizes, words, data, valid })
    }

    /// Any maps (None: absent), packed in parallel on the task's slots: the host part of
    /// [`MapSet::of_levels`], for a task that packs them before it holds the device.
    pub fn of_levels(maps: &[Option<MapLevel<'_>>]) -> Result<Self, GpuError> {
        use rayon::prelude::*;
        let (sizes, words) = map_layout(maps)?;
        let (data, valid) =
            maps.par_iter().map(|m| (m.as_ref().map(map_texels), m.as_ref().map(map_marks))).unzip();
        Ok(Self { sizes, words, data, valid })
    }

    /// One sample map packed whole, in its own view frame (`R = I`, `t = 0`), for a kernel whose
    /// query points are already in the frame of the map they ask (C6 fusion forms them on the
    /// CPU): packed ahead of its batch, on the thread that read it, beside the device's work;
    /// [`PackedMaps::join`] makes the layers of a set of such maps ([`MapSet::of_packed`]). It
    /// holds 9 bytes a pixel of the view, the sample map far more.
    pub fn of_sample(s: &SampleMap) -> Result<Self, GpuError> {
        let (depth, normal) = sample_codes(s);
        Self::of_levels(&[Some(sample_level(s, &depth, &normal))])
    }

    /// Maps packed one by one ([`PackedMaps::of_sample`]; None: absent, its layer empty) as the
    /// layers of one set, in order: the layers [`PackedMaps::of_levels`] packs of the same maps
    /// at once.
    pub fn join(parts: Vec<Option<PackedMaps>>) -> Result<Self, GpuError> {
        let mut out = Self {
            sizes: Vec::with_capacity(parts.len()),
            words: Words::default(),
            data: Vec::with_capacity(parts.len()),
            valid: Vec::with_capacity(parts.len()),
        };
        for (z, part) in parts.into_iter().enumerate() {
            let Some(p) = part else {
                out.sizes.push((1, 1));
                absent_layer(&mut out.words, z);
                out.data.push(None);
                out.valid.push(None);
                continue;
            };
            let Self { sizes, words, data, valid } = p;
            if sizes.len() != 1 || words.0.len() != 4 * LAYER_WORDS {
                return Err(GpuError::Kernel(format!(
                    "{FILTER_KERNEL}: a joined part of {} layers",
                    sizes.len()
                )));
            }
            let mut words = words.0;
            words[4 * LAYER_Z_WORD..4 * (LAYER_Z_WORD + 1)].copy_from_slice(&(z as u32).to_le_bytes());
            out.sizes.extend(sizes);
            out.words.0.extend(words);
            out.data.extend(data);
            out.valid.extend(valid);
        }
        Ok(out)
    }

    /// The bytes of the packed layers.
    pub fn bytes(&self) -> u64 {
        self.data.iter().chain(&self.valid).flatten().map(|d| d.len() as u64).sum()
    }
}

/// The filter's evidence on the GPU (kernel 3): the [`Votes`] of every sample of `estimate`
/// against the planned neighbour maps, as [`crate::filter::votes`] gives them, within the band
/// of [`check`].
pub fn votes(
    runner: &Runner,
    estimate: &DepthEstimate,
    neighbours: &[Option<&DepthEstimate>],
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(Vec<Votes>, PassStats), GpuError> {
    let maps = MapSet::of_packed(runner, PackedMaps::of_filter(estimate, neighbours)?, params)?;
    votes_of(runner, estimate, &maps, params, passes, cancel)
}

/// [`votes`] with the maps on the device already: `set` is [`MapSet::of_packed`] of
/// [`PackedMaps::of_filter`] of `estimate`.
fn votes_of(
    runner: &Runner,
    estimate: &DepthEstimate,
    set: &MapSet,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(Vec<Votes>, PassStats), GpuError> {
    let view = estimate.header.view;
    let (w, h) = (view.width, view.height);
    let n = view.pixels();
    check_raster(runner, FILTER_KERNEL, w, h, 8)?;
    let neighbours = set.layers.saturating_sub(1);
    let pipeline = EVIDENCE.on(runner)?;
    let mut q = Words::default();
    intrinsics(&mut q, &view, [params.reprojection_px, params.min_triangulation_deg.to_radians().cos(), 0.0]);
    q.u(&[w, h, neighbours as u32, 0]);
    let query = runner.upload("mvs.filter.query", &q.0, wgpu::BufferUsages::UNIFORM)?;
    let pass =
        runner.buffer("mvs.filter.pass", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
    let out = runner.buffer(
        "mvs.filter.votes",
        n as u64 * 8,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )?;
    let group0 = bind_group(
        runner,
        "mvs.filter.evidence",
        &pipeline,
        0,
        &[(0, query.binding()), (1, pass.binding()), (2, out.binding())],
    )?;
    let group1 = set.bind(runner, &pipeline)?;
    let stats = rows_kernel(
        runner,
        "mvs.filter.evidence",
        &pipeline,
        &[&group0, &group1],
        &pass,
        (w, h),
        passes,
        cancel,
    )?;
    let words: Vec<u32> = words_of(&runner.download(&out)?).collect();
    if words.len() != 2 * n {
        return Err(GpuError::Kernel(format!("{FILTER_KERNEL}: {} words for {n} samples", words.len())));
    }
    let votes = words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| Votes {
            support: (a & 0xffff) as u16,
            contradiction: (a >> 16) as u16,
            angle: (b & 0xffff) as u16,
        })
        .collect();
    Ok((votes, stats))
}

/// The filter of variant A with its evidence on the GPU: the same inputs and the same map as
/// [`crate::filter::filter`], the vote and the rest on the CPU ([`finish`]). `maps` is
/// [`MapSet::of_packed`] of [`PackedMaps::of_filter`] of `estimate` and its neighbour maps,
/// packed and staged before the device was held; `runner` is the device as the task holds it (a
/// lease, or `&Runner`): it is dropped once the votes are downloaded, so the CPU steps run
/// without the device (plans/speed.md §S3 "Who holds the GPU when").
#[allow(clippy::too_many_arguments)]
pub fn filter<R: std::ops::Deref<Target = Runner>>(
    runner: R,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    maps: MapSet,
    absent: Vec<Absent>,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthMap, FilterCounts, PassStats), GpuError> {
    let (votes, stats) = votes_of(&runner, estimate, &maps, params, passes, cancel)?;
    drop(maps);
    drop(runner);
    let reference = SampleMap::of_estimate(estimate, params);
    let (map, counts) = finish(plan, view_plan, estimate, &reference, &votes, absent, params);
    Ok((map, counts, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::plan::plan;
    use crate::testkit::{image_id, index_of, plane_scene};

    fn word(bytes: &[u8], at: usize) -> u32 {
        words_of(bytes).nth(at).unwrap_or(u32::MAX)
    }

    /// Sample maps packed one by one and joined are the layers packed of them at once (an absent
    /// map between them; the view words name each map's layer), so the fusion's support may pack
    /// each map as it reads it.
    #[test]
    fn joined_sample_maps_are_the_layers_of_the_whole_set() -> Result<(), String> {
        let p = DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail);
        let scene = plane_scene(3, 3.0, 10.0, 0.2, (19, 13), 19.0);
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let maps: Vec<SampleMap> = [0, 2]
            .iter()
            .map(|i| scene.truth_estimate(&plan, *i, &p).map(|e| SampleMap::of_estimate(&e, &p)))
            .collect::<Option<_>>()
            .ok_or("no truth map")?;
        let all = [Some(&maps[0]), None, Some(&maps[1])];
        let coded: Vec<_> = all.iter().map(|m| m.map(sample_codes)).collect();
        let levels: Vec<Option<MapLevel<'_>>> = all
            .iter()
            .zip(&coded)
            .map(|(m, c)| Some(sample_level(m.as_ref()?, &c.as_ref()?.0, &c.as_ref()?.1)))
            .collect();
        let whole = PackedMaps::of_levels(&levels).map_err(|e| e.to_string())?;
        let parts = all.iter().map(|m| m.map(PackedMaps::of_sample).transpose()).collect::<Result<_, _>>();
        let joined = PackedMaps::join(parts.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        assert_eq!(joined.sizes, whole.sizes);
        assert_eq!(joined.words.0, whole.words.0);
        assert_eq!((joined.data, joined.valid), (whole.data, whole.valid));
        assert_eq!(word(&whole.words.0, 2 * LAYER_WORDS + LAYER_Z_WORD), 2);
        Ok(())
    }

    /// Tier 0, no GPU: on wgpu's noop device the WGSL of the three kernels compiles, their
    /// bindings validate, and the dispatches run in bands of whole rows; the outputs have the
    /// view's size.
    #[test]
    fn the_kernels_compile_and_dispatch_on_the_noop_device() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        let p = DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail);
        let scene = plane_scene(3, 3.0, 10.0, 0.2, (19, 13), 19.0);
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let greys: Vec<GreyView> = (0..3)
            .map(|i| scene.grey(i, plan.size_level))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let neighbours: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let cancel = AtomicBool::new(false);
        // Four rows a pass: 4 bands of 13 rows, for each of the two kernels.
        let (e, _, stats) = pass_a(
            &runner,
            &plan,
            vp,
            &greys[1],
            &neighbours,
            Vec::new(),
            &p,
            Passes::Pixels(4 * 19),
            &cancel,
        )
        .map_err(|e| e.to_string())?;
        assert_eq!((e.depth.len(), stats.passes, stats.items), (19 * 13, 8, 26));
        let truth: Vec<DepthEstimate> = (0..3)
            .map(|i| scene.truth_estimate(&plan, i, &p).ok_or("no true map"))
            .collect::<Result<_, _>>()?;
        let maps: Vec<Option<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| truth.get(index_of(n))).collect();
        let (v, stats) = votes(&runner, &truth[1], &maps, &p, Passes::Pixels(PASS_PIXELS), &cancel)
            .map_err(|e| e.to_string())?;
        assert_eq!((v.len(), stats.passes), (19 * 13, 1));
        Ok(())
    }

    /// The settings reach the kernel: the size is the reference view's (the plan's level), the
    /// neighbour count the planned list with its absent ones; the filter strength acts in the
    /// shared [`finish`].
    #[test]
    fn the_size_and_the_neighbours_reach_the_uniform() -> Result<(), String> {
        let scene = plane_scene(4, 2.0, 10.0, 0.2, (32, 24), 32.0);
        for (size, side) in [(DepthSize::Full, 32), (DepthSize::Half, 16)] {
            for k in [1, 3] {
                let p = DepthParams {
                    neighbours_tried: k,
                    ..DepthParams::with_settings(size, FilterStrength::KeepDetail)
                };
                let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
                let greys: Vec<GreyView> = (0..4)
                    .map(|i| scene.grey(i, plan.size_level))
                    .collect::<Result<_, _>>()
                    .map_err(|e| e.to_string())?;
                let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
                let mut nb: Vec<Option<&GreyView>> =
                    vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
                nb[0] = None;
                let u = sweep_uniform(&plan, vp, &greys[1], &nb, &p);
                assert_eq!(u.len(), (56 + 16 * 32) * 4);
                assert_eq!((word(&u, 8), word(&u, 9)), (side, side * 3 / 4), "{size:?}");
                let planned = vp.neighbours.len() as u32;
                assert_eq!(planned, k as u32);
                assert_eq!((word(&u, 48), word(&u, 49)), (planned, ((1 << planned) - 1) & !1));
            }
        }
        Ok(())
    }
}
