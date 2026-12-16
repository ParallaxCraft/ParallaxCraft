//! The warp of a photo through a pinhole view on the GPU (plans/speed.md §S3 the form of every
//! kernel; M1-08): kernel `image.warp`, the rules and mapping of [`super::cpu`] in `f32`
//! (`warp.wgsl`). A tolerant kernel: positions in `f32` move a value by a stated band and may
//! flip the validity of a pixel at the edge of the valid region or of the usable mask, so the
//! check row compares the values where both paths are valid and allows a stated share of
//! validity decisions to differ.
//!
//! The output rows go in chunks whose output buffers fit the device's storage binding; each chunk
//! runs in passes of rows.

use std::sync::atomic::AtomicBool;

use parallaxcraft_camera::{Camera, CameraModel as _, PinholeView};
use parallaxcraft_gpu::check::{Decisions, KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::{PassStats, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};
use parallaxcraft_types::sensor::CameraModelKind;

use super::{Photo, Warped};
use crate::warp;

/// The kernel id.
pub const KERNEL_ID: &str = "image.warp";
/// The kernel version: the rules, the mapping, the output meaning.
pub const KERNEL_VERSION: u32 = 2;
/// The WGSL of the kernel.
pub const WGSL: &str = include_str!("warp.wgsl");
/// The workgroup side (8 × 8).
const GROUP: u32 = 8;
/// The bytes of the uniform parameters.
const PARAMS_BYTES: u64 = 160;
/// Output rows per pass of a real run.
pub const PASS_ROWS: u64 = 256;

/// The registry entry: the GPU variant first, then the CPU variant.
pub fn entry() -> Result<KernelEntry, RegistryError> {
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: ResourceRequest::gpu(512 << 20, 1 << 30),
            },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: ResourceRequest::cpu(1 << 30) },
        ],
    })
}

fn words(bytes: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
    bytes.as_chunks::<4>().0.iter().copied()
}

/// The uniform parameters of one pass.
fn params(
    photo: &Photo<'_>,
    physical: &Camera,
    view: &PinholeView,
    row0: u32,
    rows: u32,
    base: u32,
) -> Vec<u8> {
    let (ow, oh) = view.camera.size();
    let model = u32::from(physical.model() == CameraModelKind::Fisheye);
    let t = physical.terms();
    let pp = physical.principal_point();
    let vt = view.camera.terms();
    let vpp = view.camera.principal_point();
    let at = view.rotation.inverse().into_inner();
    let mut b: Vec<u8> = [photo.width, photo.height, ow, oh, row0, rows, model, base]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let floats = [
        t.f,
        t.b1,
        t.b2,
        physical.valid_radius(),
        pp.x,
        pp.y,
        t.k1,
        t.k2,
        t.k3,
        t.k4,
        t.p1,
        t.p2,
        t.p3,
        t.p4,
        0.0,
        0.0,
        vt.f + vt.b1,
        vt.f,
        vpp.x,
        vpp.y,
        at[(0, 0)],
        at[(0, 1)],
        at[(0, 2)],
        0.0,
        at[(1, 0)],
        at[(1, 1)],
        at[(1, 2)],
        0.0,
        at[(2, 0)],
        at[(2, 1)],
        at[(2, 2)],
        0.0,
    ];
    b.extend(floats.iter().flat_map(|v| (*v as f32).to_le_bytes()));
    debug_assert_eq!(b.len() as u64, PARAMS_BYTES);
    b
}

/// The GPU kernel: the result of [`super::cpu`] within the kernel's band, in passes of
/// `pass_rows` output rows.
pub fn gpu(
    runner: &Runner,
    photo: &Photo<'_>,
    physical: &Camera,
    view: &PinholeView,
    pass_rows: u64,
    cancel: &AtomicBool,
) -> Result<(Warped, PassStats), GpuError> {
    let (ow, oh) = view.camera.size();
    let too_large = |what: &str| GpuError::TooLarge(format!("{KERNEL_ID}: {what}"));
    if photo.rgba.len() as u64 != u64::from(photo.width) * u64::from(photo.height) * 4 {
        return Err(GpuError::Kernel(format!(
            "{KERNEL_ID}: the photo is not {} × {} RGBA8",
            photo.width, photo.height
        )));
    }
    if physical.size() != (photo.width, photo.height) {
        return Err(GpuError::Kernel(format!("{KERNEL_ID}: the photo is not the size of its camera")));
    }
    let limits = runner.limits();
    let binding = limits.max_storage_buffer_binding_size;
    if photo.rgba.len() as u64 > binding {
        return Err(too_large(&format!("a {} × {} photo", photo.width, photo.height)));
    }
    let groups_x = ow.div_ceil(GROUP);
    if groups_x > limits.max_compute_workgroups_per_dimension {
        return Err(too_large(&format!("a view {ow} wide")));
    }
    // Output rows per chunk: its value buffer (16 bytes a pixel) fits one binding.
    let chunk_rows = (binding / (16 * u64::from(ow.max(1)))).min(u64::from(oh.max(1)));
    if chunk_rows == 0 {
        return Err(too_large(&format!("a view {ow} wide")));
    }
    let max_rows = u64::from(limits.max_compute_workgroups_per_dimension) * u64::from(GROUP);
    let pass_rows = pass_rows.clamp(1, max_rows);

    let pipeline = runner.pipeline(KERNEL_ID, WGSL, "warp")?;
    let storage = wgpu::BufferUsages::STORAGE;
    let src = runner.upload("warp.photo", photo.rgba, storage)?;
    let table: Vec<u8> = warp::srgb_to_linear().iter().flat_map(|v| v.to_le_bytes()).collect();
    let table = runner.upload("warp.table", &table, storage)?;
    let n = (ow as usize) * (oh as usize);
    let mut out = Warped {
        width: ow,
        height: oh,
        values: Vec::with_capacity(n * 3),
        valid: Vec::with_capacity(n),
        low_support: 0,
        subdivided: 0,
    };
    let mut stats = PassStats::default();
    let mut base = 0u32;
    while base < oh {
        let rows = (chunk_rows as u32).min(oh - base);
        let pixels = u64::from(ow) * u64::from(rows);
        let values = runner.buffer("warp.values", pixels * 16, storage | wgpu::BufferUsages::COPY_SRC)?;
        let flags = runner.buffer("warp.flags", pixels * 4, storage | wgpu::BufferUsages::COPY_SRC)?;
        let uniform = runner.buffer(
            "warp.params",
            PARAMS_BYTES,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let bind = runner.scoped(|| {
            runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("warp"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: table.binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: values.binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: flags.binding() },
                ],
            })
        })?;
        let s = runner.run_passes(
            u64::from(rows),
            pass_rows,
            cancel,
            |encoder, r| {
                let (row0, n) = (base + r.start as u32, (r.end - r.start) as u32);
                runner.queue().write_buffer(uniform.wgpu(), 0, &params(photo, physical, view, row0, n, base));
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("warp"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(groups_x, n.div_ceil(GROUP), 1);
                Ok(())
            },
            |_, _| {},
        )?;
        stats = stats + s;
        let v: Vec<f32> = words(&runner.download(&values)?).map(f32::from_le_bytes).collect();
        for px in v.as_chunks::<4>().0 {
            out.values.extend(&px[..3]);
        }
        for w in words(&runner.download(&flags)?).map(u32::from_le_bytes) {
            out.valid.push(w & 1 != 0);
            out.low_support += u64::from(w & 2 != 0);
            out.subdivided += u64::from(w & 4 != 0);
        }
        base += rows;
    }
    Ok((out, stats))
}

/// The check row of the kernel.
#[derive(Debug)]
pub struct Check;

/// The check row of the kernel, for the table.
pub static CHECK: Check = Check;

/// A case: a photo with smooth colours, a hole in its usable mask and invalid single pixels;
/// its camera; one view of it.
fn case(case: usize) -> Result<(Vec<u8>, Camera, PinholeView), GpuError> {
    use parallaxcraft_camera::pinhole::Pixels;
    use parallaxcraft_camera::{Extent, PinholeOutcome, PinholeRequest, PrincipalPoint, ViewRequest};
    use parallaxcraft_types::ImageId;
    use parallaxcraft_types::sensor::FrameTerms;
    let (model, w, h, terms) = match case {
        0 => (
            CameraModelKind::Frame,
            37,
            29,
            FrameTerms {
                cx: 1.5,
                cy: -0.5,
                k1: -0.1,
                p1: 1e-3,
                b1: 0.7,
                b2: 0.2,
                ..FrameTerms::pinhole(30.0)
            },
        ),
        1 => (
            CameraModelKind::Fisheye,
            96,
            72,
            FrameTerms { cx: 0.5, cy: -1.0, k1: 0.01, b1: 0.3, ..FrameTerms::pinhole(30.0) },
        ),
        _ => (
            CameraModelKind::Frame,
            640,
            480,
            FrameTerms {
                cx: 4.0,
                cy: -3.0,
                k1: -0.08,
                k2: 0.01,
                p2: 5e-4,
                b1: 1.5,
                ..FrameTerms::pinhole(520.0)
            },
        ),
    };
    let bad = |e: String| GpuError::Kernel(format!("{KERNEL_ID} check case {case}: {e}"));
    let camera = Camera::new(model, w, h, terms).map_err(|e| bad(e.to_string()))?;
    let usable = |x: u32, y: u32| {
        !((x * 7 + y * 3) % 41 == 0 || ((w / 2..w / 2 + 5).contains(&x) && (h / 3..h / 3 + 3).contains(&y)))
    };
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (f64::from(x) / f64::from(w), f64::from(y) / f64::from(h));
            let band = |t: f64| (127.5 + 120.0 * t).round() as u8;
            rgba.extend([
                band((6.0 * u).sin()),
                band((5.0 * v + 1.0).cos()),
                band(u - v),
                if usable(x, y) { 255 } else { 0 },
            ]);
        }
    }
    let view = if model == CameraModelKind::Fisheye {
        // The view to the right of the axis: a shrink and a curved mapping to the outer field.
        let request = ViewRequest {
            image: ImageId(1),
            scale: 1.0,
            overlap: 0.03,
            max_pixels: 1 << 20,
            max_views: 64,
            stride: 2,
            sampling_bound: None,
        };
        let views = parallaxcraft_camera::virtual_views(&camera, &usable, &request)
            .map_err(|e| bad(e.to_string()))?
            .views;
        let v = views
            .iter()
            .find(|v| v.id.face != parallaxcraft_camera::ViewFace::Forward)
            .ok_or_else(|| bad("no side view".into()))?;
        PinholeView { camera: v.camera, rotation: v.rotation }
    } else {
        let request = PinholeRequest {
            principal_point: PrincipalPoint::Kept,
            pixels: Pixels::Kept,
            extent: Extent::Cover,
            stride: 2,
            max_pixels: 1 << 24,
        };
        match parallaxcraft_camera::undistorted_pinhole(&camera, &usable, &request)
            .map_err(|e| bad(e.to_string()))?
        {
            PinholeOutcome::Pinhole(c) => {
                PinholeView { camera: c, rotation: nalgebra::Rotation3::identity() }
            }
            PinholeOutcome::TooWide(why) => return Err(bad(why)),
        }
    };
    Ok((rgba, camera, view))
}

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        KERNEL_ID
    }

    /// Linear values in [0, 1]: the f32 sums of at most 16 × 16 × 4 weighted reads and a
    /// position moved by the f32 mapping (about 1e-4 px of a 640-pixel photo) times a gradient of
    /// at most 0.05 a pixel, within 1e-3; a mapping that moves across a usable or valid edge
    /// changes the set of reads, counted by the validity share.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 1e-3, ulps: 0 }
    }

    /// At most 1 % of the validity decisions differ (pixels at the edge of the valid region or
    /// of the usable mask, decided in f32).
    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: 0.01 }
    }

    fn invariants(&self) -> &'static str {
        "the output is the view's size; a pixel valid on one side only is a decision of the \
         validity output; values compare where both sides are valid"
    }

    fn cases(&self) -> &'static [&'static str] {
        &["frame 37 x 29 with a hole, cover pinhole", "fisheye 96 x 72, a side view", "frame 640 x 480"]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [3, 4096]
    }

    fn run(&self, runner: &Runner, case_no: usize, pass_items: u64) -> Result<Run, GpuError> {
        let (rgba, camera, view) = case(case_no)?;
        let (w, h) = camera.size();
        let photo = Photo { width: w, height: h, rgba: &rgba };
        let c = super::cpu(&photo, &camera, &view);
        let (g, stats) = gpu(runner, &photo, &camera, &view, pass_items, &AtomicBool::new(false))?;
        if (c.width, c.height) != (g.width, g.height) {
            return Err(GpuError::Kernel(format!(
                "{KERNEL_ID}: size {} × {}, the CPU gives {} × {}",
                g.width, g.height, c.width, c.height
            )));
        }
        let both: Vec<bool> = c.valid.iter().zip(&g.valid).map(|(a, b)| *a && *b).collect();
        let both3: Vec<bool> = both.iter().flat_map(|v| [*v; 3]).collect();
        let decision = |v: &[bool]| v.iter().map(|b| u32::from(*b)).collect::<Vec<u32>>();
        Ok(Run {
            outputs: vec![
                Output {
                    name: "values",
                    values: Values::F32 { cpu: c.values, gpu: g.values },
                    valid: Some((both3.clone(), both3)),
                },
                Output {
                    name: "valid",
                    values: Values::Decision { cpu: decision(&c.valid), gpu: decision(&g.valid) },
                    valid: None,
                },
            ],
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tier 0, no GPU: on wgpu's noop device the WGSL compiles, the bindings validate, the
    /// dispatch runs in the asked number of passes, and the download has the view's size.
    #[test]
    fn the_kernel_compiles_and_dispatches_on_the_noop_device() {
        let runner = parallaxcraft_gpu::runner::noop();
        assert!(runner.is_some(), "wgpu's noop device opens");
        let Some(runner) = runner else { return };
        let (rgba, camera, view) = case(0).unwrap();
        let (w, h) = camera.size();
        let photo = Photo { width: w, height: h, rgba: &rgba };
        let (out, stats) = gpu(&runner, &photo, &camera, &view, 4, &AtomicBool::new(false)).unwrap();
        let (vw, vh) = view.camera.size();
        assert_eq!(
            (out.width, out.height, out.values.len(), out.valid.len()),
            (vw, vh, (vw * vh * 3) as usize, (vw * vh) as usize)
        );
        assert_eq!(stats.items, u64::from(vh));
        assert_eq!(stats.passes, vh.div_ceil(4));
    }
}
