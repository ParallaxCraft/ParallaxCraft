//! The GPU variant of `c2.features.sift` (plans/speed.md §S4 "C2 features"; the CPU kernel,
//! the reference, is [`crate::sift`]). The same detector on the device, in f32:
//!
//! | Step | Where |
//! | --- | --- |
//! | With a mask (sparse §5.2 row "Masks"), by the rules of [`crate::taint`]: the excluded samples of the start image, filled from their nearest valid samples; then the excluded samples of every octave and the margin of each scale around them (a word per octave pixel) | GPU |
//! | Grey, and the reduction to the detection size (grey and the first 2 × 2 mean in one pass: the full-size grey image is never stored); double size | GPU |
//! | The Gaussian scale space: separable blur, borders replicated, the CPU's taps and order of sums; the next octave by point sampling | GPU |
//! | The 26-neighbour extremum test at every pixel and scale | GPU |
//! | The candidates as a list in the order scale, row, column (row counts and their prefix sum; no atomics) | GPU |
//! | The refinement steps and the edge test, in f32 (the CPU kernel works in f64) | GPU |
//! | Dropping a second extremum that settled at the same sample point, and the border margin ([`crate::sift::place`]) | CPU, on the refined list |
//! | With a mask: the margin at the extremum test and at each refinement step (in those kernels) | GPU |
//! | The orientation histogram, its smoothings and peaks, for every placed extremum | GPU |
//! | With a mask: the invalid share of each descriptor support (GPU), and the drop of a key point past [`crate::sift::MAX_INVALID_SUPPORT`] before the limit (CPU) | GPU, CPU |
//! | The feature limit with its grid quota ([`crate::limit`]): it reads positions and responses only | CPU |
//! | The descriptor and its bytes, for the kept key points only | GPU |
//!
//! So the GPU path applies the limit before the descriptors; the CPU kernel still describes
//! every candidate (its bytes are kept: plans/speed.md §S2 rule 2). A masked detection gives an
//! invalid gradient weight zero in the orientations and the descriptors, as the CPU kernel does;
//! the taint is exact (integer), so a key point is dropped by the mask on both paths alike except
//! where an f32 window edge falls the other way. Every step keeps the CPU's
//! order of operations; the results differ where f32 and f64, a fused multiply-add or a
//! transcendental function differ, so the check is tolerant ([`CHECK`]).
//!
//! The images of an octave are storage buffers, one per Gaussian level, read by index (rule 4 of
//! the form of every kernel: no sampler): a level is limited by the baseline's storage binding
//! (128 MiB, 33.5 million pixels), not by its side. The source samples are bound in row bands
//! within that binding, one grey dispatch each ([`source_bands`], pxc-f6oz: a 53.5 MP RGB photo
//! has 160 MB of them). A photo whose largest level does not fit is refused as
//! [`GpuError::TooLarge`] (the task's CPU variant runs, and the report says why), never reduced. One task is one image (the task structure
//! and the CPU variant's key stay as they were). Within the image each step is one submission
//! with its read-back, and the host waits once for both ([`Runner::submit_and_read`]): the start
//! image and its first blur; per octave its levels, extrema and candidate count, then the
//! candidate list and its refinement, then the orientations; and the descriptors of all octaves.
//! The source samples go up from a staging that the task fills before it holds the device
//! ([`stage`]), or through the queue.
//!
//! The arithmetic that differs from the CPU kernel, and why:
//! - the angle of a gradient is the classical single-precision arctangent (argument reduction
//!   and an odd polynomial, a few ulp) rather than WGSL's `atan2`, whose stated accuracy
//!   (4096 ulp) is looser than the CPU's libm and differs between devices;
//! - `round` is half away from zero, as Rust's (WGSL's rounds half to even);
//! - the window radii, the rounded centres and the cosine and sine of an orientation are
//!   computed on the CPU, by the CPU kernel's expressions, and passed to the device.

use std::collections::HashSet;
use std::sync::atomic::AtomicBool;

use parallaxcraft_artifact::matches::{DESCRIPTOR_LEN, KeyPoint};
use parallaxcraft_gpu::error::GpuError;
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError, ResourceRequest,
};
use parallaxcraft_image::mask::ValidMask;
use parallaxcraft_image::{DecodedImage, Samples};

use crate::grey::REC601;
use crate::sift::{
    Candidate, DESCRIPTOR_BINS, DESCRIPTOR_CELLS, KERNEL_ID, KERNEL_VERSION, MAX_INVALID_SUPPORT, Refined,
    Settings, descriptor_radius, gaussian_kernel, keypoint, place,
};
use crate::taint::{flood_steps, margin_radius};

/// The WGSL of the GPU variant.
pub const WGSL: &str = include_str!("sift.wgsl");

/// The items (candidates, key points) of one pass of the per-item kernels, by default.
pub const PASS_ITEMS: u64 = 1 << 16;

/// The GPU memory a task of the GPU variant reserves where its plan gives none: a 12-megapixel
/// photo at full size holds its source samples, eight levels of 48 MB, and the kept levels of
/// its octaves, well inside. A features batch declares its own ([`staged_bytes`] and
/// [`device_bytes`] of its photos).
pub const GPU_MEMORY: u64 = 1 << 30;

/// The CPU slots of a task of the GPU variant: its photos decode side by side before it takes
/// the device and their sets are stored side by side after it. On one slot the decodes of a
/// batch ran one after the other, and the device waited for them (pxc-f246).
pub const GPU_CPU_SLOTS: u32 = 4;

/// The registry entry of `c2.features.sift`: the GPU variant first, then the CPU kernel.
pub fn entry(cpu_memory: u64) -> Result<KernelEntry, RegistryError> {
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: ResourceRequest {
                    cpu_slots: GPU_CPU_SLOTS,
                    ..ResourceRequest::gpu(GPU_MEMORY, cpu_memory)
                },
            },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(cpu_memory) },
        ],
    })
}

/// The workgroup side of the image kernels (16 × 16) and the size of the item kernels (64).
const SIDE: u32 = 16;
const LINE: u32 = 64;
/// Words of one record: refined extremum, orientation site and output, descriptor site.
const REFINED_WORDS: u64 = 8;
const OSITE_WORDS: u64 = 8;
const ANGLE_WORDS: usize = 20;
const DSITE_WORDS: u64 = 12;

/// The uniform block of the kernels (sift.wgsl `Params`); the meaning of each field is given at
/// the entry point that reads it.
#[derive(Clone, Copy, Debug, Default)]
struct Params {
    w: u32,
    h: u32,
    ow: u32,
    oh: u32,
    first: u32,
    count: u32,
    a: u32,
    b: u32,
    f: [f32; 8],
    /// 1: the taint rules of a masked detection act.
    mask: u32,
    /// `grey`: the first source row in the bound row band, and the first output row it writes.
    src_row: u32,
    out_row: u32,
}

impl Params {
    fn dims(w: usize, h: usize, ow: usize, oh: usize) -> Self {
        Self { w: w as u32, h: h as u32, ow: ow as u32, oh: oh as u32, ..Self::default() }
    }

    fn bytes(&self) -> Vec<u8> {
        let words = [self.w, self.h, self.ow, self.oh, self.first, self.count, self.a, self.b];
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .chain(self.f.iter().flat_map(|v| v.to_le_bytes()))
            .chain([self.mask, self.src_row, self.out_row, 0].iter().flat_map(|w| w.to_le_bytes()))
            .collect()
    }
}

/// The compiled pipelines.
struct Kernels {
    grey: wgpu::ComputePipeline,
    halve: wgpu::ComputePipeline,
    double_size: wgpu::ComputePipeline,
    blur_v: wgpu::ComputePipeline,
    blur_h: wgpu::ComputePipeline,
    downsample: wgpu::ComputePipeline,
    extrema: wgpu::ComputePipeline,
    count_rows: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    refine: wgpu::ComputePipeline,
    orient: wgpu::ComputePipeline,
    describe: wgpu::ComputePipeline,
    taint_start: wgpu::ComputePipeline,
    flood_start: wgpu::ComputePipeline,
    flood_step: wgpu::ComputePipeline,
    fill: wgpu::ComputePipeline,
    taint_v: wgpu::ComputePipeline,
    taint_h: wgpu::ComputePipeline,
    taint_down: wgpu::ComputePipeline,
    support: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(runner: &Runner) -> Result<Self, GpuError> {
        let p = |entry: &str| runner.pipeline(&format!("{KERNEL_ID}/{KERNEL_VERSION}.{entry}"), WGSL, entry);
        Ok(Self {
            grey: p("grey")?,
            halve: p("halve")?,
            double_size: p("double_size")?,
            blur_v: p("blur_v")?,
            blur_h: p("blur_h")?,
            downsample: p("downsample")?,
            extrema: p("extrema")?,
            count_rows: p("count_rows")?,
            scan: p("scan")?,
            emit: p("emit")?,
            refine: p("refine")?,
            orient: p("orient")?,
            describe: p("describe")?,
            taint_start: p("taint_start")?,
            flood_start: p("flood_start")?,
            flood_step: p("flood_step")?,
            fill: p("fill")?,
            taint_v: p("taint_v")?,
            taint_h: p("taint_h")?,
            taint_down: p("taint_down")?,
            support: p("support")?,
        })
    }
}

/// One dispatch of whole-image work: its pipeline, its parameters, its buffers by binding, and
/// its workgroup counts.
struct Step<'a> {
    pipeline: wgpu::ComputePipeline,
    params: Buffer,
    bind: Vec<(u32, &'a Buffer)>,
    groups: [u32; 3],
}

fn bind_group(
    runner: &Runner,
    pipeline: &wgpu::ComputePipeline,
    params: &Buffer,
    bind: &[(u32, &Buffer)],
) -> wgpu::BindGroup {
    let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: params.binding() }];
    entries.extend(
        bind.iter().map(|(b, buffer)| wgpu::BindGroupEntry { binding: *b, resource: buffer.binding() }),
    );
    runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(KERNEL_ID),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn record(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind: &wgpu::BindGroup,
    g: [u32; 3],
) {
    let mut pass = encoder
        .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(KERNEL_ID), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.dispatch_workgroups(g[0], g[1], g[2]);
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
}

/// The device side of one detection: the runner, the pipelines, the pass loop's totals.
struct Device<'r> {
    runner: &'r Runner,
    k: Kernels,
    cancel: &'r AtomicBool,
    pass_items: u64,
    stats: PassStats,
}

impl<'r> Device<'r> {
    fn too_large(what: String) -> GpuError {
        GpuError::TooLarge(format!("{KERNEL_ID}: {what}"))
    }

    fn uniform(&self, p: &Params) -> Result<Buffer, GpuError> {
        self.runner.upload("sift.params", &p.bytes(), wgpu::BufferUsages::UNIFORM)
    }

    /// A storage buffer of `len` bytes, refused past the baseline's storage binding.
    fn storage(&self, label: &str, len: u64) -> Result<Buffer, GpuError> {
        let limit = self.runner.limits().max_storage_buffer_binding_size;
        if len > limit {
            return Err(Self::too_large(format!("{label} needs {len} bytes, the baseline binds {limit}")));
        }
        self.runner.buffer(label, len.max(4), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)
    }

    fn upload(&self, label: &str, bytes: &[u8]) -> Result<Buffer, GpuError> {
        let limit = self.runner.limits().max_storage_buffer_binding_size;
        if bytes.len() as u64 > limit {
            return Err(Self::too_large(format!(
                "{label} has {} bytes, the baseline binds {limit}",
                bytes.len()
            )));
        }
        let padded;
        let bytes = if bytes.is_empty() {
            padded = vec![0u8; 4];
            &padded[..]
        } else {
            bytes
        };
        self.runner.upload(label, bytes, wgpu::BufferUsages::STORAGE)
    }

    fn image_groups(w: usize, h: usize) -> Result<[u32; 3], GpuError> {
        let g = |n: usize| u32::try_from(n.div_ceil(SIDE as usize)).ok().filter(|g| *g <= 65_535);
        match (g(w), g(h)) {
            (Some(x), Some(y)) => Ok([x, y, 1]),
            _ => Err(Self::too_large(format!("a {w} × {h} image is past the dispatch limit"))),
        }
    }

    fn line_groups(n: usize) -> Result<[u32; 3], GpuError> {
        u32::try_from(n.div_ceil(LINE as usize))
            .ok()
            .filter(|g| *g <= 65_535)
            .map(|g| [g.max(1), 1, 1])
            .ok_or_else(|| Self::too_large(format!("{n} rows are past the dispatch limit")))
    }

    fn add(&mut self, s: PassStats) {
        self.stats.passes += s.passes;
        self.stats.items += s.items;
        self.stats.time += s.time;
    }

    /// Steps in one submission, without a read-back.
    fn submit(&mut self, steps: &[Step<'_>]) -> Result<(), GpuError> {
        self.run(steps, &[]).map(drop)
    }

    /// Steps in one submission, then the bytes of `reads`: one wait ([`Runner::submit_and_read`]).
    fn run(&mut self, steps: &[Step<'_>], reads: &[&Buffer]) -> Result<Vec<Vec<u8>>, GpuError> {
        self.run_with(&[], steps, reads)
    }

    /// [`Device::run`] after the copies `copies` (from, to, bytes).
    fn run_with(
        &mut self,
        copies: &[(&Buffer, &Buffer, u64)],
        steps: &[Step<'_>],
        reads: &[&Buffer],
    ) -> Result<Vec<Vec<u8>>, GpuError> {
        let runner = self.runner;
        let (stats, parts) = runner.submit_and_read(
            self.cancel,
            |encoder| {
                for (from, to, bytes) in copies {
                    encoder.copy_buffer_to_buffer(from.wgpu(), 0, to.wgpu(), 0, *bytes);
                }
                for s in steps {
                    let bind = bind_group(runner, &s.pipeline, &s.params, &s.bind);
                    record(encoder, &s.pipeline, &bind, s.groups);
                }
                Ok(())
            },
            reads,
        )?;
        self.add(stats);
        Ok(parts)
    }

    /// The steps of an item kernel over `total` items, a dispatch for each `pass_items` of them:
    /// `p.first` is each dispatch's first item, `p.count` the total.
    fn item_steps<'a>(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        total: usize,
        base: Params,
        bind: &[(u32, &'a Buffer)],
    ) -> Result<Vec<Step<'a>>, GpuError> {
        let total32 = u32::try_from(total).map_err(|_| Self::too_large(format!("{total} items")))?;
        let per = usize::try_from(self.pass_items.clamp(1, 65_535 * u64::from(LINE))).unwrap_or(usize::MAX);
        let mut steps = Vec::with_capacity(total.div_ceil(per));
        let mut first = 0;
        while first < total {
            let n = per.min(total - first);
            let p = Params { first: first as u32, count: total32, ..base };
            steps.push(Step {
                pipeline: pipeline.clone(),
                params: self.uniform(&p)?,
                bind: bind.to_vec(),
                groups: [(n as u32).div_ceil(LINE), 1, 1],
            });
            first += n;
        }
        self.stats.items += total as u64;
        Ok(steps)
    }

    /// The steps of the separable blur of `src` (w × h) into `dst`, through `tmp`, with the taps
    /// at `first` of radius `radius`.
    fn blur<'a>(
        &self,
        src: &'a Buffer,
        tmp: &'a Buffer,
        dst: &'a Buffer,
        taps: &'a Buffer,
        (first, radius): (u32, u32),
        (w, h): (usize, usize),
    ) -> Result<[Step<'a>; 2], GpuError> {
        let p = Params { first, count: radius, ..Params::dims(w, h, w, h) };
        let groups = Self::image_groups(w, h)?;
        Ok([
            Step {
                pipeline: self.k.blur_v.clone(),
                params: self.uniform(&p)?,
                bind: vec![(2, src), (3, tmp), (4, taps)],
                groups,
            },
            Step {
                pipeline: self.k.blur_h.clone(),
                params: self.uniform(&p)?,
                bind: vec![(2, tmp), (3, dst), (4, taps)],
                groups,
            },
        ])
    }
}

impl Device<'_> {
    /// The steps of the dilation (taint.rs `dilate`) of bit 0 of the octave's taint words `words`
    /// by radius `radius` into their bit `to`, through `tmp` (one word per pixel).
    fn dilate<'a>(
        &self,
        words: &'a Buffer,
        tmp: &'a Buffer,
        (to, radius): (u32, u32),
        (w, h): (usize, usize),
    ) -> Result<[Step<'a>; 2], GpuError> {
        let groups = Self::image_groups(w, h)?;
        let p = Params { b: to, count: radius, ..Params::dims(w, h, w, h) };
        Ok([
            Step {
                pipeline: self.k.taint_v.clone(),
                params: self.uniform(&p)?,
                bind: vec![(25, words), (26, tmp)],
                groups,
            },
            Step {
                pipeline: self.k.taint_h.clone(),
                params: self.uniform(&p)?,
                bind: vec![(25, tmp), (26, words)],
                groups,
            },
        ])
    }

    /// The excluded samples of the start image (w × h, bit 0 of the first octave's taint words)
    /// from the mask of the full image (w0 × h0), and the nearest valid sample of every sample
    /// (taint.rs `nearest`).
    fn start_taint(
        &mut self,
        mask: &ValidMask,
        reduction: i32,
        (w0, h0): (usize, usize),
        (w, h): (usize, usize),
    ) -> Result<(Buffer, Buffer), GpuError> {
        let mut bytes = mask.bits().to_vec();
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        let bits = self.upload("sift.mask", &bytes)?;
        drop(bytes);
        let size = (w * h * 4) as u64;
        let words = self.storage("sift.taint", size)?;
        let (mut known, mut next) =
            (self.storage("sift.nearest", size)?, self.storage("sift.nearest", size)?);
        let groups = Self::image_groups(w, h)?;
        let start =
            Params { a: reduction as u32, count: w0.div_ceil(8) as u32, ..Params::dims(w0, h0, w, h) };
        let dims = Params::dims(w, h, w, h);
        let flood: Vec<usize> = flood_steps(w, h).collect();
        let mut steps = vec![
            Step {
                pipeline: self.k.taint_start.clone(),
                params: self.uniform(&start)?,
                bind: vec![(1, &bits), (26, &words)],
                groups,
            },
            Step {
                pipeline: self.k.flood_start.clone(),
                params: self.uniform(&dims)?,
                bind: vec![(25, &words), (26, &known)],
                groups,
            },
        ];
        for (i, step) in flood.iter().enumerate() {
            let (from, to) = if i % 2 == 0 { (&known, &next) } else { (&next, &known) };
            steps.push(Step {
                pipeline: self.k.flood_step.clone(),
                params: self.uniform(&Params { count: *step as u32, ..dims })?,
                bind: vec![(25, from), (26, to)],
                groups,
            });
        }
        self.submit(&steps)?;
        drop(steps);
        if flood.len() % 2 == 1 {
            std::mem::swap(&mut known, &mut next);
        }
        Ok((words, known))
    }
}

/// The record of a descriptor site (sift.wgsl `DSite`): the window radius, the rounded centre and
/// the cosine and sine of the orientation by the CPU kernel's expressions.
fn dsite(s: &Settings, site: &Site) -> [u32; 12] {
    let hw = s.magnification * site.sigma_o;
    let radius = descriptor_radius(s, site.sigma_o).round() as i32;
    let theta = site.orientation;
    [
        site.xo.to_bits(),
        site.yo.to_bits(),
        hw.to_bits(),
        theta.cos().to_bits(),
        theta.sin().to_bits(),
        theta.to_bits(),
        site.level as u32,
        site.xo.round() as i32 as u32,
        site.yo.round() as i32 as u32,
        radius as u32,
        0,
        0,
    ]
}

/// The levels 1..3 of an octave, kept for the descriptors, and its taint words with a mask.
struct Kept {
    w: usize,
    h: usize,
    levels: [Buffer; 3],
    taint: Option<Buffer>,
}

/// Where a candidate's descriptor is computed: its octave, level, position, σ and orientation
/// in octave pixels.
#[derive(Clone, Copy, Debug)]
struct Site {
    octave: usize,
    level: usize,
    xo: f32,
    yo: f32,
    sigma_o: f32,
    orientation: f32,
}

/// The detection of one image on the GPU, before the limit.
struct Detection<'r> {
    device: Device<'r>,
    octaves: Vec<Option<Kept>>,
    candidates: Vec<Candidate>,
    sites: Vec<Site>,
    /// Bound where a kernel's taint is not read (no mask).
    no_taint: Buffer,
    masked: bool,
}

/// The size of the detection image (the CPU kernel's checks, in its order): `None` when the
/// image is too small to detect anything.
fn start_size(w: usize, h: usize, reduction: i32) -> Option<(usize, usize)> {
    let (mut w, mut h) = (w, h);
    if reduction < 0 {
        if w < 2 || h < 2 {
            return None;
        }
        (w, h) = (2 * w - 1, 2 * h - 1);
    }
    for _ in 0..reduction.max(0) {
        if w < 6 || h < 6 {
            return None;
        }
        (w, h) = (w / 2, h / 2);
    }
    (w >= 3 && h >= 3).then_some((w, h))
}

/// The device bytes that the detection of one image of `width` × `height` with `samples` bytes
/// of source samples holds at most, at detection size reduction `reduction` (with the taint
/// words of a mask, `masked`): the source and the grey images up to the start image, and the
/// levels, temporaries and flags of the first octave together with the kept levels of every
/// octave (each octave a quarter of the one before). An upper bound, with the pool's size
/// classes: what lets several images of a batch be on the device at once within the batch's
/// GPU memory. The staging of its samples ([`stage`]) is counted apart ([`staged_bytes`]).
pub fn device_bytes(width: u32, height: u32, samples: u64, reduction: i32, masked: bool) -> u64 {
    let (w0, h0) = (u64::from(width), u64::from(height));
    let Some((w, h)) = start_size(width as usize, height as usize, reduction) else { return samples };
    let start = (w * h * 4) as u64;
    let chain = if reduction <= 0 { w0 * h0 * 4 + start } else { 2 * (w0 / 2) * (h0 / 2) * 4 };
    // Six levels, the blur's temporary and the flags of an octave, the kept levels of all
    // octaves (three levels of 4/3 of the first octave), and with a mask the taint words.
    let per_pixel = 8 + 4 + if masked { 4 } else { 0 };
    let size_classes = 16 << 20;
    samples + chain + per_pixel * start + size_classes
}

/// The settings the WGSL was written for: the scale count, the bins and the descriptor layout
/// are constants of the kernel.
fn supported(s: &Settings) -> bool {
    s.scales_per_octave == 3
        && s.orientation_bins == 36
        && DESCRIPTOR_CELLS == 4
        && DESCRIPTOR_BINS == 8
        && (-1..=8).contains(&s.reduction)
}

impl<'r> Detection<'r> {
    /// `excluded`: the mask of the image's grid when it excludes a pixel (its size checked).
    #[allow(clippy::too_many_arguments)]
    fn run(
        runner: &'r Runner,
        image: &DecodedImage,
        staged: Option<Staged>,
        excluded: Option<&ValidMask>,
        bands: usize,
        s: &Settings,
        pass_items: u64,
        cancel: &'r AtomicBool,
    ) -> Result<Self, GpuError> {
        if !supported(s) {
            return Err(GpuError::Kernel(format!(
                "{KERNEL_ID}: settings the GPU kernel was not written for"
            )));
        }
        let device =
            Device { runner, k: Kernels::new(runner)?, cancel, pass_items, stats: PassStats::default() };
        let no_taint = device.storage("sift.no_taint", 4)?;
        let mut d = Detection {
            device,
            octaves: Vec::new(),
            candidates: Vec::new(),
            sites: Vec::new(),
            no_taint,
            masked: excluded.is_some(),
        };
        let mask = u32::from(d.masked);
        let (w0, h0) = (image.width as usize, image.height as usize);
        let Some((mut w, mut h)) = start_size(w0, h0, s.reduction) else { return Ok(d) };
        let dev = &mut d.device;

        // The taps of the first blur, then of the five increments of an octave.
        let count = s.scales_per_octave + 3;
        let sigmas: Vec<f32> =
            (0..count).map(|i| s.base_sigma * 2f32.powf(i as f32 / s.scales_per_octave as f32)).collect();
        let camera_blur = if s.reduction < 0 { s.camera_blur * 2.0 } else { s.camera_blur };
        let first = (s.base_sigma * s.base_sigma - camera_blur * camera_blur).max(0.01).sqrt();
        let mut kernels = vec![gaussian_kernel(first, s.kernel_radius_sigmas)];
        for i in 1..count {
            let inc = (sigmas[i].powi(2) - sigmas[i - 1].powi(2)).sqrt();
            kernels.push(gaussian_kernel(inc, s.kernel_radius_sigmas));
        }
        let mut tap_at = Vec::new();
        let mut taps: Vec<u8> = Vec::new();
        for k in &kernels {
            tap_at.push(((taps.len() / 4) as u32, (k.len() / 2) as u32));
            taps.extend(k.iter().flat_map(|v| v.to_le_bytes()));
        }
        let taps = dev.upload("sift.taps", &taps)?;

        // With a mask: the excluded samples of the start image, and the nearest valid sample that
        // each is filled from before the first blur.
        let taint = excluded.map(|m| dev.start_taint(m, s.reduction, (w0, h0), (w, h))).transpose()?;

        // The source samples on the device, in row bands within the storage binding
        // ([`source_bands`]): copied from their staging ([`stage`], written before the hold) with
        // the first submission, else written through the queue.
        let sixteen = matches!(image.samples, Samples::U16(_));
        let (rows, source, copy) = match staged {
            Some(st) => {
                let source = st
                    .bands
                    .iter()
                    .map(|(_, len)| {
                        dev.runner.buffer(
                            "sift.source",
                            (*len).max(4),
                            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (st.rows.clone(), source, Some(st))
            }
            None => {
                let bytes = source_bytes(image);
                let rows = bands_of(image, bytes.len(), dev.runner.limits().max_storage_buffer_binding_size)?;
                let row_bytes = bytes.len() / h0.max(1);
                let source = rows
                    .iter()
                    .map(|&(a, b)| dev.upload("sift.source", &bytes[a * row_bytes..b * row_bytes]))
                    .collect::<Result<Vec<_>, _>>()?;
                (rows, source, None)
            }
        };
        let grey_params = |ow: usize, oh: usize, half: bool| Params {
            first: u32::from(half),
            a: bands as u32,
            b: u32::from(sixteen),
            f: [
                if sixteen { 1.0 / 65535.0 } else { 1.0 / 255.0 },
                REC601[0],
                REC601[1],
                REC601[2],
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            ..Params::dims(w0, h0, ow, oh)
        };
        let px = |w: usize, h: usize| (w * h * 4) as u64;
        // The grey image at the start size (the reductions or the doubling after it) and its
        // first blur: one submission.
        let mut chain: Vec<(Buffer, usize, usize)> = Vec::new();
        if s.reduction <= 0 {
            chain.push((dev.storage("sift.grey", px(w0, h0))?, w0, h0));
            if s.reduction < 0 {
                chain.push((dev.storage("sift.level", px(w, h))?, w, h));
            }
        } else {
            let (mut cw, mut ch) = (w0 / 2, h0 / 2);
            chain.push((dev.storage("sift.level", px(cw, ch))?, cw, ch));
            for _ in 1..s.reduction {
                (cw, ch) = (cw / 2, ch / 2);
                chain.push((dev.storage("sift.level", px(cw, ch))?, cw, ch));
            }
        }
        debug_assert_eq!(chain.last().map(|c| (c.1, c.2)), Some((w, h)));
        let tmp = dev.storage("sift.tmp", px(w, h))?;
        let mut base = dev.storage("sift.level", px(w, h))?;
        {
            let (grey, gw, gh) = &chain[0];
            // One grey dispatch per row band: band starts are multiples of 4 rows, so a 2 × 2
            // mean reads one band.
            let half = s.reduction > 0;
            let mut steps = Vec::with_capacity(rows.len() + chain.len() + 2);
            for (&(a, b), band) in rows.iter().zip(&source) {
                let (o0, o1) = if half { (a / 2, (b / 2).min(*gh)) } else { (a, b) };
                if o1 <= o0 {
                    continue;
                }
                steps.push(Step {
                    pipeline: dev.k.grey.clone(),
                    params: dev.uniform(&Params {
                        src_row: a as u32,
                        out_row: o0 as u32,
                        ..grey_params(*gw, o1, half)
                    })?,
                    bind: vec![(1, band), (3, grey)],
                    groups: Device::image_groups(*gw, o1 - o0)?,
                });
            }
            for pair in chain.windows(2) {
                let ((from, fw, fh), (to, tw, th)) = (&pair[0], &pair[1]);
                let pipeline = if s.reduction < 0 { dev.k.double_size.clone() } else { dev.k.halve.clone() };
                steps.push(Step {
                    pipeline,
                    params: dev.uniform(&Params::dims(*fw, *fh, *tw, *th))?,
                    bind: vec![(2, from), (3, to)],
                    groups: Device::image_groups(*tw, *th)?,
                });
            }
            let start = chain.last().map(|c| &c.0).unwrap_or(grey);
            if let Some((_, nearest)) = &taint {
                steps.push(Step {
                    pipeline: dev.k.fill.clone(),
                    params: dev.uniform(&Params::dims(w, h, w, h))?,
                    bind: vec![(3, start), (25, nearest)],
                    groups: Device::image_groups(w, h)?,
                });
            }
            steps.extend(dev.blur(start, &tmp, &base, &taps, tap_at[0], (w, h))?);
            let copies: Vec<(&Buffer, &Buffer, u64)> = copy
                .iter()
                .flat_map(|c| {
                    c.bands
                        .iter()
                        .zip(&source)
                        .map(|((st, len), to)| (st, to, (*len).max(4).next_multiple_of(4)))
                })
                .collect();
            dev.run_with(&copies, &steps, &[])?;
        }
        drop((chain, source, tmp, copy));
        let mut taint = taint.map(|(words, _)| words);

        // Full-image pixels per detection pixel, and where detection pixel 0 is.
        let reduction = 2f32.powi(s.reduction);
        let offset = if s.reduction > 0 { (reduction - 1.0) * 0.5 } else { 0.0 };
        let mut location = 0u32;
        let mut octave = 0usize;
        loop {
            let dev = &mut d.device;
            let factor = (1u64 << octave) as f32 * reduction;
            // The levels 0..5 of the octave, its extrema, the count of candidates, and the next
            // octave from level 3 (with a mask, its taint words): one submission, so the device
            // runs them back to back and the host waits once (pxc-rrb0; the passes of one
            // encoder run in order, each reading what the one before wrote).
            let tmp = dev.storage("sift.tmp", px(w, h))?;
            let mut levels = vec![base];
            for _ in 1..count {
                levels.push(dev.storage("sift.level", px(w, h))?);
            }
            let taint_words = taint.as_ref().unwrap_or(&d.no_taint);
            let flags = dev.storage("sift.flags", px(w, h))?;
            let counts = dev.storage("sift.counts", (3 * h * 4 + 4) as u64)?;
            let total = dev.storage("sift.total", 4)?;
            let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
            let deeper = nw.min(nh) >= s.min_octave_size;
            let next = if deeper { Some(dev.storage("sift.level", px(nw, nh))?) } else { None };
            let next_taint = match (&taint, deeper) {
                (Some(_), true) => Some(dev.storage("sift.taint", px(nw, nh))?),
                _ => None,
            };
            let lv: Vec<(u32, &Buffer)> =
                levels.iter().enumerate().map(|(i, b)| (10 + i as u32, b)).collect();
            let mut ex = Params { mask, ..Params::dims(w, h, w, h) };
            ex.f[0] = s.prefilter * s.contrast;
            let rows = Device::line_groups(3 * h)?;
            // The count of candidates comes back with the same submission.
            let n = {
                let mut steps = Vec::new();
                for i in 1..count {
                    steps.extend(dev.blur(&levels[i - 1], &tmp, &levels[i], &taps, tap_at[i], (w, h))?);
                }
                if let Some(t) = &taint {
                    for (i, sigma) in sigmas.iter().enumerate().take(s.scales_per_octave + 1).skip(1) {
                        let to = (i as u32, margin_radius(s.mask_margin_sigmas, *sigma) as u32);
                        steps.extend(dev.dilate(t, &tmp, to, (w, h))?);
                    }
                }
                let mut extrema_bind = lv.clone();
                extrema_bind.extend([(16, &flags), (27, taint_words)]);
                steps.extend([
                    Step {
                        pipeline: dev.k.extrema.clone(),
                        params: dev.uniform(&ex)?,
                        bind: extrema_bind,
                        groups: Device::image_groups(w, h)?,
                    },
                    Step {
                        pipeline: dev.k.count_rows.clone(),
                        params: dev.uniform(&ex)?,
                        bind: vec![(16, &flags), (17, &counts)],
                        groups: rows,
                    },
                    Step {
                        pipeline: dev.k.scan.clone(),
                        params: dev.uniform(&ex)?,
                        bind: vec![(17, &counts), (18, &total)],
                        groups: [1, 1, 1],
                    },
                ]);
                if let Some(next) = &next {
                    let groups = Device::image_groups(nw, nh)?;
                    steps.push(Step {
                        pipeline: dev.k.downsample.clone(),
                        params: dev.uniform(&Params::dims(w, h, nw, nh))?,
                        bind: vec![(2, &levels[3]), (3, next)],
                        groups,
                    });
                    if let (Some(t), Some(words)) = (&taint, &next_taint) {
                        steps.push(Step {
                            pipeline: dev.k.taint_down.clone(),
                            params: dev.uniform(&Params::dims(w, h, nw, nh))?,
                            bind: vec![(25, t), (26, words)],
                            groups,
                        });
                    }
                }
                let got = dev.run(&steps, &[&total])?;
                got.first().and_then(|b| words(b).next()).unwrap_or(0) as usize
            };
            drop(tmp);

            // The candidates, refined.
            let mut placed: Vec<(Refined, f32, usize)> = Vec::new();
            if n > 0 {
                let refined = dev.storage("sift.refined", n as u64 * REFINED_WORDS * 4)?;
                // The list, its refinement and its read-back: one submission.
                let mut steps = vec![Step {
                    pipeline: dev.k.emit.clone(),
                    params: dev.uniform(&ex)?,
                    bind: vec![(16, &flags), (17, &counts), (20, &refined)],
                    groups: rows,
                }];
                let mut rp = Params { mask, ..Params::dims(w, h, w, h) };
                (rp.a, rp.b, rp.f[0]) = (s.refine_steps, s.scales_per_octave as u32, s.edge_ratio);
                let mut bind = lv.clone();
                bind.extend([(20, &refined), (27, taint_words)]);
                steps.extend(dev.item_steps(&dev.k.refine.clone(), n, rp, &bind)?);
                let bytes = dev.run(&steps, &[&refined])?.pop().unwrap_or_default();
                let mut seen = HashSet::new();
                for rec in bytes.as_chunks::<32>().0 {
                    let wd: Vec<u32> = words(rec).collect();
                    if wd[7] == 0 {
                        continue;
                    }
                    let r = Refined {
                        x: f32::from_bits(wd[0]),
                        y: f32::from_bits(wd[1]),
                        scale: f32::from_bits(wd[2]),
                        value: f32::from_bits(wd[3]),
                        at: (wd[4] as usize, wd[5] as usize, wd[6] as usize),
                    };
                    let Some((sigma_o, level)) = place(s, w, h, &r, &mut seen) else { continue };
                    placed.push((r, sigma_o, level));
                }
            }
            drop(flags);
            drop(counts);
            drop(total);

            // Their orientations, and the candidates of the octave in the CPU's order.
            if !placed.is_empty() {
                let mut sites = Vec::with_capacity(placed.len() * OSITE_WORDS as usize * 4);
                for (r, sigma_o, level) in &placed {
                    let sw = s.orientation_sigma * sigma_o;
                    let rad = (3.0 * sw).round() as i32;
                    let (xi, yi) = (r.x.round() as i32, r.y.round() as i32);
                    let rec: [u32; 8] = [
                        r.x.to_bits(),
                        r.y.to_bits(),
                        (2.0 * sw * sw).to_bits(),
                        *level as u32,
                        xi as u32,
                        yi as u32,
                        rad as u32,
                        0,
                    ];
                    sites.extend(rec.iter().flat_map(|v| v.to_le_bytes()));
                }
                let osites = dev.upload("sift.osites", &sites)?;
                let out = dev.storage("sift.angles", (placed.len() * ANGLE_WORDS * 4) as u64)?;
                let mut op = Params { mask, ..Params::dims(w, h, w, h) };
                (op.a, op.f[0]) = (s.orientation_smoothing, s.orientation_peak);
                let bind = [
                    (11, &levels[1]),
                    (12, &levels[2]),
                    (13, &levels[3]),
                    (21, &osites),
                    (22, &out),
                    (27, taint_words),
                ];
                let steps = dev.item_steps(&dev.k.orient.clone(), placed.len(), op, &bind)?;
                let angles: Vec<u32> = words(&dev.run(&steps, &[&out])?.pop().unwrap_or_default()).collect();
                // Each placed extremum's sites, one per orientation.
                let mut found: Vec<(usize, Site)> = Vec::new();
                for (k, (r, sigma_o, level)) in placed.iter().enumerate() {
                    let rec = &angles[k * ANGLE_WORDS..(k + 1) * ANGLE_WORDS];
                    let count = (rec[0] as usize).min(ANGLE_WORDS - 2);
                    for &bits in &rec[1..=count] {
                        let orientation = f32::from_bits(bits);
                        let site =
                            Site { octave, level: *level, xo: r.x, yo: r.y, sigma_o: *sigma_o, orientation };
                        found.push((k, site));
                    }
                }
                // With a mask, a site whose descriptor support has more than the stated share
                // of invalid gradients gives no key point (before the limit).
                let keep: Vec<bool> = match &taint {
                    Some(t) if !found.is_empty() => {
                        let bytes: Vec<u8> = found
                            .iter()
                            .flat_map(|(_, site)| dsite(s, site))
                            .flat_map(u32::to_le_bytes)
                            .collect();
                        let dsites = dev.upload("sift.dsites", &bytes)?;
                        let shares = dev.storage("sift.shares", (found.len() * 8) as u64)?;
                        let sp = Params::dims(w, h, w, h);
                        let steps = dev.item_steps(
                            &dev.k.support.clone(),
                            found.len(),
                            sp,
                            &[(23, &dsites), (27, t), (28, &shares)],
                        )?;
                        let counts: Vec<u32> =
                            words(&dev.run(&steps, &[&shares])?.pop().unwrap_or_default()).collect();
                        counts
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|[samples, invalid]| {
                                let share =
                                    if *samples == 0 { 0.0 } else { *invalid as f32 / *samples as f32 };
                                share <= MAX_INVALID_SUPPORT
                            })
                            .collect()
                    }
                    _ => vec![true; found.len()],
                };
                let mut last: Option<usize> = None;
                for ((k, site), kept) in found.into_iter().zip(keep) {
                    if !kept {
                        continue;
                    }
                    if last.is_some_and(|l| l != k) {
                        location += 1;
                    }
                    last = Some(k);
                    let (r, sigma_o, _) = &placed[k];
                    d.candidates.push(Candidate {
                        point: keypoint(r, *sigma_o, site.orientation, location, factor, offset),
                        descriptor: [0; DESCRIPTOR_LEN],
                    });
                    d.sites.push(site);
                }
                if last.is_some() {
                    location += 1;
                }
            }

            // Levels 1..3 kept for the descriptors.
            let has_sites = d.sites.last().is_some_and(|site| site.octave == octave);
            let mut it = levels.into_iter();
            let (_, l1, l2, l3) = (it.next(), it.next(), it.next(), it.next());
            let kept_taint = std::mem::replace(&mut taint, next_taint);
            d.octaves.push(match (has_sites, l1, l2, l3) {
                (true, Some(a), Some(b), Some(c)) => {
                    Some(Kept { w, h, levels: [a, b, c], taint: kept_taint })
                }
                _ => None,
            });
            let Some(next) = next else { break };
            (base, w, h) = (next, nw, nh);
            octave += 1;
        }
        Ok(d)
    }

    /// The descriptors of the candidates `kept` (ascending), into their candidates: every
    /// octave's in one submission, read back together.
    fn describe(&mut self, s: &Settings, kept: &[usize]) -> Result<(), GpuError> {
        // Per octave with kept candidates: its kept ones, their sites and their descriptors.
        let mut work = Vec::new();
        for (o, k) in self.octaves.iter().enumerate() {
            let Some(k) = k else { continue };
            let ids: Vec<usize> = kept.iter().copied().filter(|&i| self.sites[i].octave == o).collect();
            if ids.is_empty() {
                continue;
            }
            let mut bytes = Vec::with_capacity(ids.len() * DSITE_WORDS as usize * 4);
            for &i in &ids {
                bytes.extend(dsite(s, &self.sites[i]).iter().flat_map(|v| v.to_le_bytes()));
            }
            let dsites = self.device.upload("sift.dsites", &bytes)?;
            let out = self.device.storage("sift.descriptors", (ids.len() * DESCRIPTOR_LEN) as u64)?;
            let mut p = Params { mask: u32::from(self.masked), ..Params::dims(k.w, k.h, k.w, k.h) };
            (p.f[0], p.f[1]) = (s.clip, s.quantisation);
            work.push((o, ids, dsites, out, p));
        }
        if work.is_empty() {
            return Ok(());
        }
        let dev = &mut self.device;
        let mut steps = Vec::new();
        for (o, ids, dsites, out, p) in &work {
            let Some(k) = &self.octaves[*o] else { continue };
            let bind = [
                (11, &k.levels[0]),
                (12, &k.levels[1]),
                (13, &k.levels[2]),
                (23, dsites),
                (24, out),
                (27, k.taint.as_ref().unwrap_or(&self.no_taint)),
            ];
            steps.extend(dev.item_steps(&dev.k.describe.clone(), ids.len(), *p, &bind)?);
        }
        let outs: Vec<&Buffer> = work.iter().map(|w| &w.3).collect();
        let got = dev.run(&steps, &outs)?;
        for ((_, ids, ..), got) in work.iter().zip(&got) {
            for (&i, d) in ids.iter().zip(got.as_chunks::<DESCRIPTOR_LEN>().0) {
                self.candidates[i].descriptor = *d;
            }
        }
        Ok(())
    }
}

/// The source samples of an image in staging buffers of a runner, one per row band
/// ([`source_bands`]), written before the task holds the device: the host's copy into the mapped
/// memory runs outside the hold, and the copy to the device with the first submission under it.
#[derive(Debug)]
pub struct Staged {
    /// Each band's staging and its bytes.
    bands: Vec<(Buffer, u64)>,
    /// Each band's source rows.
    rows: Vec<(usize, usize)>,
}

/// The row bands of a source of `height` rows of `row_bytes` bytes each, every band at most
/// `limit` bytes (the storage binding: pxc-f6oz, a 53.5 MP RGB photo has 160 MB of samples
/// where the baseline binds 128 MiB). The whole source when it fits; else bands of a multiple of
/// 4 rows, so each band starts on a word for any sample width and a 2 × 2 mean of the grey pass
/// reads within one band. None when 4 rows do not fit. Where the bands fall does not change a
/// sample the kernels read, so the result does not depend on the device's limit.
fn source_bands(height: usize, row_bytes: u64, limit: u64) -> Option<Vec<(usize, usize)>> {
    if height as u64 * row_bytes <= limit {
        return Some(vec![(0, height)]);
    }
    let rows = (limit / row_bytes.max(1)) as usize / 4 * 4;
    (rows > 0).then(|| (0..height).step_by(rows).map(|a| (a, (a + rows).min(height))).collect())
}

/// [`source_bands`] of `image` with `len` bytes of samples, refused past the dispatch limit.
fn bands_of(image: &DecodedImage, len: usize, limit: u64) -> Result<Vec<(usize, usize)>, GpuError> {
    let height = image.height as usize;
    let row_bytes = (len / height.max(1)) as u64;
    source_bands(height, row_bytes, limit).ok_or_else(|| {
        Device::too_large(format!("a sift.source row has {row_bytes} bytes, the baseline binds {limit}"))
    })
}

/// The source samples of `image` as the kernels read them (16-bit samples little-endian).
fn source_bytes(image: &DecodedImage) -> std::borrow::Cow<'_, [u8]> {
    match &image.samples {
        Samples::U8(v) => std::borrow::Cow::Borrowed(v.as_slice()),
        Samples::U16(v) => std::borrow::Cow::Owned(v.iter().flat_map(|s| s.to_le_bytes()).collect()),
    }
}

/// The device bytes of [`Staged`] samples of `samples` bytes (the pool's size classes): one
/// band's rounding for each 64 MiB, the least a band of the baseline's 128 MiB binding holds
/// unless 4 rows are over 64 MiB.
pub fn staged_bytes(samples: u64) -> u64 {
    samples.max(4).next_multiple_of(1 << 16) + (samples >> 26 << 16)
}

/// [`Staged`] of `image` on `runner`, in row bands within its storage binding
/// ([`source_bands`]).
pub fn stage(runner: &Runner, image: &DecodedImage) -> Result<Staged, GpuError> {
    stage_within(runner, image, runner.limits().max_storage_buffer_binding_size)
}

/// [`stage`] in bands of at most `limit` bytes.
fn stage_within(runner: &Runner, image: &DecodedImage, limit: u64) -> Result<Staged, GpuError> {
    let bytes = source_bytes(image);
    let rows = bands_of(image, bytes.len(), limit)?;
    let row_bytes = bytes.len() / (image.height as usize).max(1);
    let bands = rows
        .iter()
        .map(|&(a, b)| {
            let band = &bytes[a * row_bytes..b * row_bytes];
            Ok((runner.staging_with("sift.source", band)?, band.len() as u64))
        })
        .collect::<Result<Vec<_>, GpuError>>()?;
    Ok(Staged { bands, rows })
}

/// Compiles the pipelines of the GPU variant on `runner` (kept while it lives), before a task
/// holds the device: a runner's first batch held the device 1.0-1.5 s for the compilation on
/// gopro-415, against 0.3 s for the others (pxc-r4ie).
pub fn prepare(runner: &Runner) -> Result<(), GpuError> {
    Kernels::new(runner).map(drop)
}

/// What the GPU path gives before the limit: the candidates (descriptors not yet made) and a
/// function that describes the kept ones.
pub(crate) struct Detected<'r> {
    detection: Detection<'r>,
}

impl<'r> Detected<'r> {
    /// Detects on the device (everything up to the orientations).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        runner: &'r Runner,
        image: &DecodedImage,
        staged: Option<Staged>,
        excluded: Option<&ValidMask>,
        bands: usize,
        s: &Settings,
        pass_items: u64,
        cancel: &'r AtomicBool,
    ) -> Result<Self, GpuError> {
        Ok(Self { detection: Detection::run(runner, image, staged, excluded, bands, s, pass_items, cancel)? })
    }

    /// The key points before the limit, in detection order.
    pub(crate) fn points(&self) -> impl Iterator<Item = &KeyPoint> {
        self.detection.candidates.iter().map(|c| &c.point)
    }

    /// The candidates with the descriptors of `kept` made (others stay zero), and the pass
    /// loop's totals.
    pub(crate) fn describe(
        mut self,
        s: &Settings,
        kept: &[usize],
    ) -> Result<(Vec<Candidate>, PassStats), GpuError> {
        self.detection.describe(s, kept)?;
        Ok((self.detection.candidates, self.detection.device.stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DetectionSize, FeatureLimit, Options, check, extract_gpu};

    /// Tier 0, no GPU: on wgpu's noop device every pipeline of the WGSL compiles, the whole path
    /// runs at each start size with the samples written through the queue and staged (the noop
    /// device computes nothing, so no candidate comes back), and the bindings of the per-item
    /// kernels validate on a one-item dispatch.
    #[test]
    fn every_kernel_compiles_and_validates_on_the_noop_device() {
        let runner = parallaxcraft_gpu::runner::noop();
        assert!(runner.is_some(), "wgpu's noop device opens");
        let Some(runner) = runner else { return };
        let cancel = AtomicBool::new(false);
        let hash = parallaxcraft_types::ContentHash::from_bytes([1; 32]);
        for (bands, size) in
            [(3, DetectionSize::Double), (1, DetectionSize::Full), (3, DetectionSize::Quarter)]
        {
            let image = check::synthetic(83, 67, bands, 1);
            let limit = FeatureLimit::Count(10);
            let mask = check::synthetic_mask(83, 67);
            for options in [Options::default(), Options { mask: Some(&mask), local_contrast: false }] {
                // The samples written through the queue, staged before the hold, and staged in
                // row bands.
                let row = (source_bytes(&image).len() / 67) as u64;
                let banded = stage_within(&runner, &image, row * 8).unwrap();
                assert_eq!(banded.rows.len(), 9);
                for staged in [None, Some(stage(&runner, &image).unwrap()), Some(banded)] {
                    let (set, stats) =
                        extract_gpu(&runner, &image, staged, hash, hash, limit, size, &options, 7, &cancel)
                            .unwrap();
                    assert!(set.keypoints.is_empty() && stats.passes > 0, "{size:?}: {stats:?}");
                }
            }
        }
        let mut dev = Device {
            runner: &runner,
            k: Kernels::new(&runner).unwrap(),
            cancel: &cancel,
            pass_items: 7,
            stats: PassStats::default(),
        };
        let (w, h) = (9, 7);
        let levels: Vec<Buffer> = (0..6).map(|_| dev.storage("l", (w * h * 4) as u64).unwrap()).collect();
        let taint = dev.storage("t", (w * h * 4) as u64).unwrap();
        let refined = dev.storage("r", REFINED_WORDS * 4).unwrap();
        let osites = dev.storage("o", OSITE_WORDS * 4).unwrap();
        let angles = dev.storage("a", ANGLE_WORDS as u64 * 4).unwrap();
        let dsites = dev.storage("d", DSITE_WORDS * 4).unwrap();
        let descs = dev.storage("x", DESCRIPTOR_LEN as u64).unwrap();
        let shares = dev.storage("s", 8).unwrap();
        let p = Params { mask: 1, ..Params::dims(w, h, w, h) };
        let mut bind: Vec<(u32, &Buffer)> =
            levels.iter().enumerate().map(|(i, b)| (10 + i as u32, b)).collect();
        bind.extend([(20, &refined), (27, &taint)]);
        let g = [(11, &levels[1]), (12, &levels[2]), (13, &levels[3]), (27, &taint)];
        let kernels = [
            (dev.k.refine.clone(), bind),
            (dev.k.orient.clone(), vec![g[0], g[1], g[2], g[3], (21, &osites), (22, &angles)]),
            (dev.k.describe.clone(), vec![g[0], g[1], g[2], g[3], (23, &dsites), (24, &descs)]),
            (dev.k.support.clone(), vec![(23, &dsites), (27, &taint), (28, &shares)]),
        ];
        for (kernel, bind) in &kernels {
            let steps = dev.item_steps(kernel, 1, p, bind).unwrap();
            dev.submit(&steps).unwrap();
        }
        assert_eq!(dev.stats.passes, 4);
    }

    /// The row bands of the source cover every row once, each within the limit, each start a
    /// multiple of 4 rows (a word for any sample width, and an even row for the 2 × 2 mean).
    #[test]
    fn source_bands_cover_the_rows_within_the_limit() {
        assert_eq!(source_bands(6336, 8448 * 3, 160_579_584), Some(vec![(0, 6336)]));
        let bands = source_bands(6336, 8448 * 3, 128 << 20).unwrap();
        assert_eq!(bands.len(), 2);
        for (rows, row_bytes, limit) in [(6336, 8448 * 3, 128u64 << 20), (67, 83, 83 * 8), (13, 5, 21)] {
            let bands = source_bands(rows, row_bytes, limit).unwrap();
            assert_eq!(bands.first().map(|b| b.0), Some(0));
            assert_eq!(bands.last().map(|b| b.1), Some(rows));
            for w in bands.windows(2) {
                assert_eq!(w[0].1, w[1].0);
            }
            for &(a, b) in &bands {
                assert!(a % 4 == 0 && a < b && (b - a) as u64 * row_bytes <= limit, "{a}..{b}");
            }
        }
        assert_eq!(source_bands(13, 6, 21), None);
    }

    /// Tier 1, a real GPU: the features of a photo whose source is bound in row bands equal,
    /// to the byte, those of the same photo bound whole (8 and 16 bit, grey and RGB, the start
    /// image at full size and at 1/2 and 1/4, with a mask).
    #[test]
    #[ignore = "tier 1: a real GPU"]
    fn banded_source_gives_the_whole_sources_features() {
        let runner = Runner::open(&parallaxcraft_gpu::GpuSetting::Auto).unwrap();
        let cancel = AtomicBool::new(false);
        let hash = parallaxcraft_types::ContentHash::from_bytes([1; 32]);
        let (w, h) = (1203, 901);
        let mask = check::synthetic_mask(w, h);
        // RGB 8 bit, grey 16 bit, and RGB 16 bit.
        for (bands, sixteen) in [(3u8, false), (1, true), (3, true)] {
            let mut image = check::synthetic(w, h, bands, 5);
            if let (true, Samples::U8(v)) = (sixteen, &image.samples) {
                image.samples = Samples::U16(v.iter().map(|&s| u16::from(s) * 257 + 3).collect());
            }
            let row = (source_bytes(&image).len() / h as usize) as u64;
            for size in [DetectionSize::Full, DetectionSize::Half, DetectionSize::Quarter] {
                for options in [Options::default(), Options { mask: Some(&mask), local_contrast: false }] {
                    let run = |staged| {
                        extract_gpu(
                            &runner,
                            &image,
                            Some(staged),
                            hash,
                            hash,
                            FeatureLimit::Count(0),
                            size,
                            &options,
                            97,
                            &cancel,
                        )
                        .unwrap()
                        .0
                    };
                    let whole = run(stage(&runner, &image).unwrap());
                    let banded = stage_within(&runner, &image, row * 100).unwrap();
                    assert!(banded.rows.len() > 8);
                    let banded = run(banded);
                    assert!(whole.keypoints.len() > 20, "{size:?}: {}", whole.keypoints.len());
                    assert!(
                        whole.keypoints == banded.keypoints && whole.descriptors == banded.descriptors,
                        "{bands} bands, 16 bit {sixteen}, {size:?}: {} against {} key points",
                        whole.keypoints.len(),
                        banded.keypoints.len()
                    );
                }
            }
        }
    }

    /// The start size follows the CPU kernel's checks: double gives 2n − 1, each reduction
    /// halves (an odd side drops its last pixel), and too small an image detects nothing.
    #[test]
    fn the_start_size_is_the_cpu_kernels() {
        assert_eq!(start_size(4032, 3024, 1), Some((2016, 1512)));
        assert_eq!(start_size(101, 77, -1), Some((201, 153)));
        assert_eq!(start_size(101, 77, 2), Some((25, 19)));
        assert_eq!(start_size(11, 11, 2), None);
        assert_eq!(start_size(1, 9, -1), None);
    }
}
