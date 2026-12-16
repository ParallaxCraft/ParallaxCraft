//! The first kernel (plans/speed.md §S3 "First kernel"; T-GPU-0 of plans/fv/platform.md row
//! M0-10): the 2 × 2 mean reduction of one band with its validity mask, the step of an image
//! pyramid (C2 half-size detection, C5 depth views, thumbnails). It proves the whole path:
//! device, transfers, a shader run, short passes, and the check against the CPU kernel.
//!
//! The rule is that of the depth views of C5 (`parallaxcraft_mvs::view::reduce`): an output
//! pixel is the mean of its four source pixels, valid only when all four are inside the image
//! and valid; the output is `max(w / 2, 1)` × `max(h / 2, 1)`. A stage adopts the GPU variant in
//! its own package (SP-C5 for the depth views).

#[cfg(feature = "device")]
use std::sync::atomic::AtomicBool;

#[cfg(feature = "device")]
use crate::check::{KernelCheck, Output, Run, Tolerance, Values};
#[cfg(feature = "device")]
use crate::error::GpuError;
#[cfg(feature = "device")]
use crate::runner::{PassStats, Runner};
use crate::{
    ExecutionProfile, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError, ResourceRequest,
};

/// The kernel id.
pub const KERNEL_ID: &str = "image.reduce2";

/// The kernel version: the rule, the order of additions, and the output meaning.
pub const KERNEL_VERSION: u32 = 1;

/// A reduced band: values, validity, width, height.
pub type Reduced = (Vec<f32>, Vec<bool>, usize, usize);

/// The registry entry: the GPU variant first, then the CPU variant.
pub fn entry() -> Result<KernelEntry, RegistryError> {
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: ResourceRequest::gpu(256 << 20, 512 << 20),
            },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(512 << 20) },
        ],
    })
}

/// The CPU kernel, the reference.
pub fn cpu(grey: &[f32], mask: &[bool], w: usize, h: usize) -> Reduced {
    if w == 0 || h == 0 {
        return (Vec::new(), Vec::new(), 0, 0);
    }
    let (rw, rh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = vec![0.0; rw * rh];
    let mut valid = vec![false; rw * rh];
    for y in 0..rh {
        for x in 0..rw {
            let mut sum = 0.0;
            let mut ok = true;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                let i = sy * w + sx;
                ok &= mask[i] && 2 * x + dx < w && 2 * y + dy < h;
                sum += grey[i];
            }
            if ok {
                out[y * rw + x] = sum / 4.0;
                valid[y * rw + x] = true;
            }
        }
    }
    (out, valid, rw, rh)
}

/// The WGSL of the GPU kernel.
#[cfg(feature = "device")]
pub const WGSL: &str = include_str!("reduce.wgsl");

/// The workgroup side of the kernel (8 × 8).
#[cfg(feature = "device")]
const GROUP: u32 = 8;

#[cfg(feature = "device")]
fn bytes_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(feature = "device")]
fn bytes_u32(values: impl Iterator<Item = u32>) -> Vec<u8> {
    values.flat_map(u32::to_le_bytes).collect()
}

#[cfg(feature = "device")]
fn words(bytes: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
    bytes.as_chunks::<4>().0.iter().copied()
}

/// The GPU kernel: the same result as [`cpu`], in passes of `pass_rows` output rows.
#[cfg(feature = "device")]
pub fn gpu(
    runner: &Runner,
    grey: &[f32],
    mask: &[bool],
    w: usize,
    h: usize,
    pass_rows: u64,
    cancel: &AtomicBool,
) -> Result<(Reduced, PassStats), GpuError> {
    if w == 0 || h == 0 {
        return Ok(((Vec::new(), Vec::new(), 0, 0), PassStats::default()));
    }
    let (rw, rh) = ((w / 2).max(1), (h / 2).max(1));
    let too_large = |what: &str| GpuError::TooLarge(format!("{KERNEL_ID}: {what} of a {w} × {h} band"));
    let limits = runner.limits();
    let binding = limits.max_storage_buffer_binding_size;
    let (w32, h32) = (
        u32::try_from(w).map_err(|_| too_large("the width"))?,
        u32::try_from(h).map_err(|_| too_large("the height"))?,
    );
    let source_bytes = (w as u64).saturating_mul(h as u64).saturating_mul(4);
    if source_bytes > binding || grey.len() != w * h || mask.len() != w * h {
        return Err(too_large("the source"));
    }
    let groups_x = u32::try_from(rw.div_ceil(GROUP as usize)).map_err(|_| too_large("the width"))?;
    if groups_x > limits.max_compute_workgroups_per_dimension {
        return Err(too_large("the width"));
    }
    // A pass covers whole rows of output, at most as many as one dispatch can hold.
    let max_rows = u64::from(limits.max_compute_workgroups_per_dimension) * u64::from(GROUP);
    let pass_rows = pass_rows.clamp(1, max_rows);

    let pipeline = runner.pipeline(KERNEL_ID, WGSL, "reduce")?;
    let storage = wgpu::BufferUsages::STORAGE;
    let src = runner.upload("reduce.grey", &bytes_f32(grey), storage)?;
    let src_mask = runner.upload("reduce.mask", &bytes_u32(mask.iter().map(|&m| u32::from(m))), storage)?;
    let out_len = (rw * rh * 4) as u64;
    let out = runner.buffer("reduce.out", out_len, storage | wgpu::BufferUsages::COPY_SRC)?;
    let out_mask = runner.buffer("reduce.out_mask", out_len, storage | wgpu::BufferUsages::COPY_SRC)?;
    let params =
        runner.buffer("reduce.params", 32, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
    let bind = runner.scoped(|| {
        runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reduce"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.binding() },
                wgpu::BindGroupEntry { binding: 2, resource: src_mask.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out.binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_mask.binding() },
            ],
        })
    })?;
    let (rw32, rh32) = (rw as u32, rh as u32);
    let stats = runner.run_passes(
        rh as u64,
        pass_rows,
        cancel,
        |encoder, rows| {
            let (row0, n) = (rows.start as u32, (rows.end - rows.start) as u32);
            // Written on the queue before this pass's commands, after the earlier passes.
            runner.queue().write_buffer(
                params.wgpu(),
                0,
                &bytes_u32([w32, h32, rw32, rh32, row0, n, 0, 0].into_iter()),
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups_x, n.div_ceil(GROUP), 1);
            Ok(())
        },
        |_, _| {},
    )?;
    let values: Vec<f32> = words(&runner.download(&out)?).map(f32::from_le_bytes).collect();
    let valid: Vec<bool> = words(&runner.download(&out_mask)?).map(|b| u32::from_le_bytes(b) != 0).collect();
    Ok(((values, valid, rw, rh), stats))
}

/// The check row of the kernel.
#[cfg(feature = "device")]
#[derive(Debug)]
pub struct Check;

/// The check row of the kernel, for the table.
#[cfg(feature = "device")]
pub static CHECK: Check = Check;

/// A test band: values in ±1000 with fractional parts (no subnormals), from a fixed generator,
/// and its mask with an invalid block and single invalid pixels.
#[cfg(feature = "device")]
fn band(w: usize, h: usize, seed: u64) -> (Vec<f32>, Vec<bool>) {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let grey = (0..w * h).map(|_| (next() % 2_000_000) as f32 / 1000.0 - 1000.0).collect();
    let mask = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let block = (2..4).contains(&x) && (1..3).contains(&y);
            !block && next() % 17 != 0
        })
        .collect();
    (grey, mask)
}

#[cfg(feature = "device")]
impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        KERNEL_ID
    }

    /// A mean of four values of magnitude at most 1000 in `f32`: three roundings of the sum,
    /// each at most half an ulp of a partial sum below 4000, so at most 3 · 2⁻²⁴ · 4000 / 4
    /// apart from any other order of additions; one ulp for a value that is exact on both.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 3.0 * 4000.0 / 4.0 / 16_777_216.0, ulps: 1 }
    }

    fn invariants(&self) -> &'static str {
        "the output size is max(w/2,1) × max(h/2,1); the validity is equal exactly: an output is \
         valid only when its four source pixels are inside the image and valid"
    }

    fn cases(&self) -> &'static [&'static str] {
        &["odd 7 x 5 with an invalid block", "one column 1 x 9", "wide 1031 x 3", "640 x 480"]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [1, 4096]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let (w, h) = match case {
            0 => (7, 5),
            1 => (1, 9),
            2 => (1031, 3),
            _ => (640, 480),
        };
        let (grey, mask) = band(w, h, case as u64 + 1);
        let (c, cv, cw, ch) = cpu(&grey, &mask, w, h);
        let ((g, gv, gw, gh), stats) = gpu(runner, &grey, &mask, w, h, pass_items, &AtomicBool::new(false))?;
        if (cw, ch) != (gw, gh) {
            return Err(GpuError::Kernel(format!(
                "{KERNEL_ID}: size {gw} × {gh}, the CPU gives {cw} × {ch}"
            )));
        }
        Ok(Run {
            outputs: vec![Output {
                name: "grey",
                values: Values::F32 { cpu: c, gpu: g },
                valid: Some((cv, gv)),
            }],
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule at the borders: an odd last column or row is dropped, a band one pixel wide
    /// reduces to invalid pixels, and an invalid source pixel makes its output invalid.
    #[test]
    fn the_cpu_rule_at_borders_and_holes() {
        let grey: Vec<f32> = (0..15).map(|v| v as f32).collect();
        let mut mask = vec![true; 15];
        let (out, valid, w, h) = cpu(&grey, &mask, 5, 3);
        assert_eq!((w, h), (2, 1));
        assert_eq!(out, vec![3.0, 5.0]);
        assert_eq!(valid, vec![true, true]);
        mask[7] = false;
        assert_eq!(cpu(&grey, &mask, 5, 3).1, vec![true, false]);
        let (_, valid, w, h) = cpu(&[1.0; 3], &[true; 3], 1, 3);
        assert_eq!((w, h, valid), (1, 1, vec![false]));
    }

    /// Tier 0, no GPU: on wgpu's noop device the WGSL compiles, the bindings validate, the
    /// dispatch runs in the asked number of passes, and the download has the output size.
    #[cfg(feature = "device")]
    #[test]
    fn the_kernel_compiles_and_dispatches_on_the_noop_device() {
        let runner = crate::runner::noop();
        assert!(runner.is_some(), "wgpu's noop device opens");
        let Some(runner) = runner else { return };
        let (grey, mask) = band(37, 21, 3);
        let cancel = AtomicBool::new(false);
        let ((values, valid, w, h), stats) = gpu(&runner, &grey, &mask, 37, 21, 4, &cancel).unwrap();
        assert_eq!((w, h, values.len(), valid.len()), (18, 10, 180, 180));
        assert_eq!((stats.passes, stats.items), (3, 10));
        // The noop device offers timestamp queries, so the stamp commands are validated here, but
        // it writes no stamps: the loop keeps its pass time.
        assert!(runner.has_timestamps());
        assert_eq!((stats.device, stats.gpu_time()), (None, stats.time));
        // Warm: the pipeline is kept, the buffers come back from the pool.
        let again = gpu(&runner, &grey, &mask, 37, 21, 100, &cancel).unwrap().1;
        assert_eq!(again.passes, 1);
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(gpu(&runner, &grey, &mask, 37, 21, 4, &cancel).unwrap_err(), GpuError::Cancelled);
    }
}
