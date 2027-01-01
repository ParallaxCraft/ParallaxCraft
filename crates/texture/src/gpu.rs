//! The colour pass with its ray tests on the device (plans/speed.md §S4 "Vertex colours"): the
//! kernel `texture.vertex_colour`, the GPU variant of the C8 and C9 colour task, its registry
//! entry and its check row. The pass itself is [`crate::colour::observe`] with
//! [`crate::colour::Rays::Device`]: the device answers the ray tests of each image in batches
//! (`parallaxcraft_visibility::gpu`), the CPU decides the close ones and does everything else in
//! `f64`, so the colours equal the CPU path's bit for bit. For the images of a shared camera the
//! task uses [`GpuTaps`] ([`crate::colour::Rays::Taps`], kernels `texel_rays` and `decide` of
//! `taps.wgsl`): the device also makes the texel rays from the camera's ray table and decides
//! their nearness (pxc-q4vb, [`crate::taps`]).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, PoisonError};

use nalgebra::{UnitQuaternion, Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel, FisheyeCamera, FrameCamera};
use parallaxcraft_fusion::colour::{ColourImage, WindowBounds};
use parallaxcraft_gpu::check::{KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::{Buffer, Chained, PassChain, Runner};
use parallaxcraft_gpu::{
    ExecutionProfile, GpuError, KernelEntry, KernelId, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_visibility::SurfaceIndex;
use parallaxcraft_visibility::gpu::GpuRays;
use parallaxcraft_visibility::rays::{FIRST_WORDS, RayService, Segment};

use crate::colour::{
    ColourError, ColourParams, ColourSource, Observed, PixelRays, RAY_BLOCK, RangeVertices, Rays, observe,
};
use crate::index::HidingIndex;
use crate::taps::{
    PIXEL_BYTES, PRESENT, RayTable, TapImage, TapVertex, Taps, rotation_rows, texel_bits, vertex_input,
};

/// The kernel id of the GPU variant of the colour task.
pub const KERNEL_ID: &str = "texture.vertex_colour";
/// The kernel version. 2: the texel rays made and decided on the device ([`crate::taps`]); 3: the
/// level of each vertex that fits its footprint, and the fisheye model (M5-07).
pub const KERNEL_VERSION: u32 = 3;

/// The CPU slots of both variants: the photos are read and sampled in parallel on the GPU
/// variant too (the C8 colour task's `COLOUR_THREADS`). A grant is at most the node's budget.
pub const CPU_SLOTS: u32 = 32;
/// The memory of both variants: the surface and its index, and one decoded photo per slot.
pub const MEMORY: u64 = 2 << 30;

/// The registry entry: the GPU variant (the surface index on the device, its queries, the
/// queries of one image's batch of vertices in one round trip; under 300 MB on the device for a
/// surface of six million faces) and the CPU variant.
pub fn entry() -> Result<KernelEntry, RegistryError> {
    let gpu = ResourceRequest { cpu_slots: CPU_SLOTS, ..ResourceRequest::gpu(MEMORY, 1 << 30) };
    let cpu = ResourceRequest { cpu_slots: CPU_SLOTS, ..ResourceRequest::cpu(MEMORY) };
    Ok(KernelEntry {
        id: KernelId::new(KERNEL_ID)?,
        version: KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant { profile: ExecutionProfile::gpu(), resources: gpu },
            KernelVariant { profile: ExecutionProfile::cpu(), resources: cpu },
        ],
    })
}

/// A test scene of the colour pass: a front square hides the middle of a larger back square;
/// the photo of each camera is red where its ray first meets the true front square, blue where
/// it meets the back one (or, with [`Paint::Checker`], a fine red and blue checker there), green
/// elsewhere. The surface's front square ends short of the true one by less than a voxel (0.48
/// against 0.56, voxel 0.1), as an extraction ends at an open border; the hiding index has its
/// border fins. Each photo comes with its pyramid levels, each pixel the mean of 2 × 2 pixels of
/// the level below in linear light, as the store's levels are.
pub(crate) struct Scene {
    /// The front square's vertices (z = 0), then the back square's (z = 1).
    pub positions: Vec<Vector3<f64>>,
    pub faces: Vec<[u32; 3]>,
    pub hiding: HidingIndex,
    pub resolution: f64,
    pub views: Vec<SceneView>,
}

/// A camera of a [`Scene`]: its pose, and its photo at each level (with the lens model there).
pub(crate) struct SceneView {
    pub pose: Pose,
    pub levels: Vec<ColourImage>,
}

/// A camera of [`scene_of`]: its centre, its rotation as roll, pitch, yaw, its lens model at
/// level 0, and the levels of its photo.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shot {
    pub centre: [f64; 3],
    pub turn: [f64; 3],
    pub camera: Camera,
    pub levels: u32,
}

/// What the back square looks like in the photos.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Paint {
    Plain,
    /// Red and blue squares of this side, finer than the vertex spacing.
    Checker(f64),
}

/// A square grid in the plane z = `z`, facing −z (towards the cameras).
fn grid(half: f64, step: usize, z: f64, positions: &mut Vec<[f64; 3]>, faces: &mut Vec<[u32; 3]>) {
    let base = positions.len() as u32;
    let n = step + 1;
    for j in 0..n {
        for i in 0..n {
            let s = |k: usize| -half + 2.0 * half * k as f64 / step as f64;
            positions.push([s(i), s(j), z]);
        }
    }
    let at = |i: usize, j: usize| base + (j * n + i) as u32;
    for j in 0..step {
        for i in 0..step {
            faces.push([at(i, j), at(i, j + 1), at(i + 1, j)]);
            faces.push([at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)]);
        }
    }
}

/// The frame camera of the plain scenes: 200 × 200 pixels, f = 100 px, no distortion.
pub(crate) fn plain_camera() -> Result<Camera, String> {
    FrameCamera::new(200, 200, FrameTerms::pinhole(100.0)).map(Camera::Frame).map_err(|e| e.to_string())
}

/// The plain scene with a photo of one level for each camera: its centre, and its rotation as
/// roll, pitch, yaw.
pub(crate) fn scene(cameras: &[([f64; 3], [f64; 3])]) -> Result<Scene, String> {
    let camera = plain_camera()?;
    let shots: Vec<Shot> = cameras
        .iter()
        .map(|(centre, turn)| Shot { centre: *centre, turn: *turn, camera, levels: 1 })
        .collect();
    scene_of(&shots, Paint::Plain)
}

/// The scene with the photos of `shots`, painted with `paint`.
pub(crate) fn scene_of(shots: &[Shot], paint: Paint) -> Result<Scene, String> {
    let (mut truth, mut truth_faces) = (Vec::new(), Vec::new());
    grid(0.56, 10, 0.0, &mut truth, &mut truth_faces);
    let front_faces = truth_faces.len() as u32;
    grid(2.0, 20, 1.0, &mut truth, &mut truth_faces);
    let truth = SurfaceIndex::new(&truth, &truth_faces).map_err(|e| e.to_string())?;
    let (mut positions, mut faces) = (Vec::new(), Vec::new());
    grid(0.48, 10, 0.0, &mut positions, &mut faces);
    grid(2.0, 20, 1.0, &mut positions, &mut faces);
    let resolution = 0.1;
    let hiding = HidingIndex::new(&positions, &faces, ColourParams::default().border_cells * resolution)
        .map_err(|e| e.to_string())?;
    let mut views = Vec::new();
    for shot in shots {
        let camera = shot.camera;
        let (w, h) = camera.size();
        let rotation = UnitQuaternion::from_euler_angles(shot.turn[0], shot.turn[1], shot.turn[2]);
        let pose = Pose::from_centre(rotation, &Vector3::from(shot.centre));
        let mut rgb = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let Ok(ray) = camera.back_project(&Vector2::new(f64::from(x), f64::from(y))) else {
                    rgb.push([0.0, 0.0, 0.0]);
                    continue;
                };
                let o = pose.camera_to_scene(&ray.origin);
                let d = pose.rotation.inverse() * ray.direction.into_inner();
                rgb.push(match truth.first_hit(&o, &d, f64::MIN_POSITIVE, f64::INFINITY) {
                    Some(hit) if hit.face < front_faces => [1.0, 0.0, 0.0],
                    Some(hit) => match paint {
                        Paint::Plain => [0.0, 0.0, 1.0],
                        Paint::Checker(side) => {
                            let q = o + d * hit.t;
                            let odd = ((q.x / side).floor() + (q.y / side).floor()).rem_euclid(2.0) == 1.0;
                            if odd { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] }
                        }
                    },
                    None => [0.0, 1.0, 0.0],
                });
            }
        }
        let mut levels = vec![ColourImage::whole(camera, pose, w, h, rgb)];
        for l in 1..shot.levels.max(1) {
            let below = &levels[levels.len() - 1];
            let (bw, bh) = (below.width as usize, below.height as usize);
            let (nw, nh) = ((bw / 2).max(1), (bh / 2).max(1));
            let mut next = Vec::with_capacity(nw * nh);
            for y in 0..nh {
                for x in 0..nw {
                    let mut sum = [0f32; 3];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let p = below.rgb[(2 * y + dy).min(bh - 1) * bw + (2 * x + dx).min(bw - 1)];
                        for c in 0..3 {
                            sum[c] += p[c] / 4.0;
                        }
                    }
                    next.push(sum);
                }
            }
            let at = camera.at_level(l, nw as u32, nh as u32).map_err(|e| e.to_string())?;
            levels.push(ColourImage::whole(at, pose, nw as u32, nh as u32, next));
        }
        views.push(SceneView { pose, levels });
    }
    let positions = positions.iter().map(|p| Vector3::from(*p)).collect();
    Ok(Scene { positions, faces, hiding, resolution, views })
}

impl ColourSource for Scene {
    type Error = String;
    fn images(&self) -> usize {
        self.views.len()
    }
    fn levels(&self, i: usize) -> std::ops::RangeInclusive<u32> {
        0..=self.views.get(i).map_or(0, |v| v.levels.len().saturating_sub(1) as u32)
    }
    fn view(&self, i: usize, level: u32) -> Result<(Camera, Pose), String> {
        let v = self.views.get(i).ok_or_else(|| format!("no image {i}"))?;
        let at = v.levels.get(level as usize).ok_or_else(|| format!("no level {level} of image {i}"))?;
        Ok((at.camera, v.pose))
    }
    fn photos(&self, i: usize, seen: &[(u32, WindowBounds)]) -> Result<Option<Vec<ColourImage>>, String> {
        let v = self.views.get(i).ok_or_else(|| format!("no image {i}"))?;
        seen.iter()
            .map(|(l, _)| {
                v.levels.get(*l as usize).cloned().ok_or_else(|| format!("no level {l} of image {i}"))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }
    fn cancelled(&self) -> bool {
        false
    }
}

impl Scene {
    /// The colours of all vertices with the ray tests of `rays`.
    pub(crate) fn observe(&self, rays: Rays<'_>) -> Result<Observed, ColourError<String>> {
        self.observe_with(self, rays, 0..self.positions.len())
    }

    /// The colours of the vertices in `range`, with the photos of `source`.
    pub(crate) fn observe_with<S: ColourSource<Error = String> + Sync>(
        &self,
        source: &S,
        rays: Rays<'_>,
        range: std::ops::Range<usize>,
    ) -> Result<Observed, ColourError<String>> {
        observe(
            &self.hiding,
            RangeVertices::new(&self.positions, &self.faces, range),
            self.resolution,
            &ColourParams::default(),
            source,
            rays,
        )
    }
}

/// The cameras of the check cases.
const CASES: &[&str] = &[
    "the known scene: a front square over a back square, the border fins, one camera",
    "the known scene from three cameras: turned, closer, and one that sees part of it",
    "a fine checker on the back square through photo pyramids, with a fisheye that sees past 90°",
];

/// A fisheye camera of 200 × 200 pixels, f = 60 px a radian (equidistant), whose valid region
/// passes 90° from its axis (the image circle's edge at about 95°, the corners further).
pub(crate) fn wide_fisheye() -> Result<Camera, String> {
    FisheyeCamera::new(200, 200, FrameTerms::pinhole(60.0), 1.9)
        .map(Camera::Fisheye)
        .map_err(|e| e.to_string())
}

/// The shots of the third check case and of the level tests: a frame camera close to the
/// checker and one twice as far, three levels each, and the fisheye turned 90° about y at the
/// side of the scene, so the front square's near half lies past 90° from its axis.
pub(crate) fn level_shots() -> Result<Vec<Shot>, String> {
    let frame = plain_camera()?;
    Ok(vec![
        Shot { centre: [0.1, -0.1, -1.0], turn: [0.0; 3], camera: frame, levels: 4 },
        Shot { centre: [-0.2, 0.1, -3.0], turn: [0.0; 3], camera: frame, levels: 4 },
        Shot {
            centre: [0.35, 0.05, -0.7],
            turn: [0.0, std::f64::consts::FRAC_PI_2, 0.0],
            camera: wide_fisheye()?,
            levels: 2,
        },
    ])
}

/// The checker of the third case: squares of 0.03, finer than the back square's vertex spacing of
/// 0.2.
pub(crate) const CHECKER: f64 = 0.03;

fn case_scene(case: usize) -> Result<Scene, String> {
    match case {
        2 => scene_of(&level_shots()?, Paint::Checker(CHECKER)),
        _ => scene(&cameras(case)),
    }
}

fn cameras(case: usize) -> Vec<([f64; 3], [f64; 3])> {
    match case {
        0 => vec![([0.0, 0.0, -5.0], [0.0; 3])],
        _ => vec![
            ([0.6, 0.4, -4.5], [0.1, -0.15, 0.05]),
            ([-0.3, 0.2, -3.0], [0.0, 0.05, 0.3]),
            ([2.0, 1.0, -1.5], [0.0; 3]),
        ],
    }
}

/// The check row of the kernel.
#[derive(Debug)]
pub struct Check;

/// The check row of the kernel, for the table.
pub static CHECK: Check = Check;

/// The linear colours as words (`f64` bits, high and low) and the observed marks.
fn words(o: &Observed) -> (Vec<u32>, Vec<bool>) {
    let mut w = Vec::new();
    for c in &o.colours {
        for v in c.unwrap_or([0.0; 3]) {
            let b = v.to_bits();
            w.extend([(b >> 32) as u32, b as u32]);
        }
    }
    let valid = o.colours.iter().flat_map(|c| [c.is_some(); 6]).collect();
    (w, valid)
}

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        KERNEL_ID
    }

    /// The colours of the GPU path are those of the CPU path bit for bit: the device answers
    /// ray tests only, confirmed on the CPU.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn invariants(&self) -> &'static str {
        "the observed vertices are equal, and the linear colour of each (f64 bits) is equal: every \
         ray test of the device is the CPU operation's answer (visibility.rays), also of texel rays \
         made on the device and its nearness decisions (texture taps), and the sampling and the \
         sums are the CPU's; a phone-28 surface is checked by the C8 test with the GPU on"
    }

    fn cases(&self) -> &'static [&'static str] {
        CASES
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [7, 4096]
    }

    /// The colours of the case, after the ray queries of the visibility check's case of the same
    /// number: the kernel is those queries, so a device whose ray answers fail their check does
    /// not offer it either.
    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let queries = parallaxcraft_visibility::gpu::CHECK.run(runner, case, pass_items)?;
        let s = case_scene(case).map_err(GpuError::Kernel)?;
        let cancel = AtomicBool::new(false);
        let rays = GpuRays::new(runner, s.hiding.index(), pass_items, &cancel)?;
        let fail = |e: ColourError<String>| match e {
            ColourError::Gpu(e) => e,
            e => GpuError::Kernel(format!("{KERNEL_ID}: {e:?}")),
        };
        let cpu = s.observe(Rays::Cpu).map_err(fail)?;
        let gpu = s.observe(Rays::Device(&rays)).map_err(fail)?;
        let taps = GpuTaps::new(&rays, s.hiding.first_fin());
        let tapped = s.observe(Rays::Taps(&taps)).map_err(fail)?;
        let ((cw, cv), (gw, gv), (tw, tv)) = (words(&cpu), words(&gpu), words(&tapped));
        let counts = rays.counts();
        let mut outputs = queries.outputs;
        outputs.push(Output {
            name: "linear colours",
            values: Values::U32 { cpu: cw.clone(), gpu: gw },
            valid: Some((cv.clone(), gv)),
        });
        outputs.push(Output {
            name: "linear colours, texel rays made on the device",
            values: Values::U32 { cpu: cw, gpu: tw },
            valid: Some((cv, tv)),
        });
        outputs.push(Output {
            name: "images",
            values: Values::U32 {
                cpu: vec![cpu.images as u32, cpu.undecodable as u32],
                gpu: vec![gpu.images as u32, gpu.undecodable as u32],
            },
            valid: None,
        });
        let q = queries.stats;
        Ok(Run { outputs, stats: counts.stats.map_or(q, |c| q + c) })
    }
}

/// The kernels of the tap path ([`crate::taps`]).
pub(crate) const TAPS_WGSL: &str = include_str!("taps.wgsl");
/// The invocations of a workgroup of the tap kernels.
const TAPS_GROUP: u64 = 64;
/// The bytes of the uniform of the tap kernels.
const TAPS_PARAMS: u64 = 96;
/// The most bytes of a band of rows of a ray table written at once.
const TABLE_BAND: u64 = 64 << 20;

/// A camera's ray table on the device, its size, and the bound of a direction made from it.
#[derive(Debug)]
struct DeviceTable {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
    dir_err: f32,
}

/// The tap path on the device ([`crate::taps`]): the ray tables of the shared cameras as
/// textures, the segments and first hits of `rays`, and the kernels `texel_rays` and `decide` between
/// them; one download a batch.
#[derive(Debug)]
pub struct GpuTaps<'a> {
    rays: &'a GpuRays<'a>,
    fins: u32,
    tables: Mutex<Vec<Arc<DeviceTable>>>,
}

impl<'a> GpuTaps<'a> {
    /// The tap path over the index of `rays`, whose faces from `fins` on are fins.
    pub fn new(rays: &'a GpuRays<'a>, fins: u32) -> Self {
        Self { rays, fins, tables: Mutex::default() }
    }

    fn table(&self, k: usize) -> Option<Arc<DeviceTable>> {
        self.tables.lock().unwrap_or_else(PoisonError::into_inner).get(k).cloned()
    }

    fn bind(
        &self,
        pipeline: &wgpu::ComputePipeline,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> Result<wgpu::BindGroup, GpuError> {
        let runner = self.rays.runner();
        let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
            .iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() })
            .collect();
        runner.scoped(|| {
            runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(KERNEL_ID),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        })
    }

    /// One pass of `entry` on `chain` over the `count` vertices of a batch, with the uniform
    /// `params` written first (and the list's count cleared, for `decide`).
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        chain: &mut PassChain<'_>,
        entry: &str,
        bind: &wgpu::BindGroup,
        pipeline: &wgpu::ComputePipeline,
        params: &Buffer,
        words: &[u32],
        clear: Option<&Buffer>,
        count: usize,
    ) -> Result<(), GpuError> {
        let runner = self.rays.runner();
        let max_pass = u64::from(runner.limits().max_compute_workgroups_per_dimension) * TAPS_GROUP;
        chain.run_passes(count as u64, max_pass, self.rays.cancel(), |encoder, range| {
            if let (Some(c), 0) = (clear, range.start) {
                encoder.clear_buffer(c.wgpu(), 0, None);
            }
            let mut w = words.to_vec();
            w[3] = (range.end - range.start) as u32;
            w[19] = range.start as u32;
            let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
            runner.queue().write_buffer(params.wgpu(), 0, &bytes);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups((range.end - range.start).div_ceil(TAPS_GROUP) as u32, 1, 1);
            Ok(())
        })
    }
}

/// The filler of an upload of eight words an item, `words(i)` those of item `i`.
fn fill(words: impl Fn(usize) -> [u32; 8]) -> impl FnMut(usize, &mut [u8]) {
    move |at, block| {
        for (j, bytes) in block.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            for (b, w) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words(at / 32 + j)) {
                *b = w.to_le_bytes();
            }
        }
    }
}

impl Taps for GpuTaps<'_> {
    fn rays(&self) -> &dyn RayService {
        self.rays
    }

    /// The tables of the cameras whose raster fits the device's texture side, on an index on the
    /// device; each built once, its rows in parallel, and uploaded.
    fn tables(&self, cameras: &[&PixelRays]) -> Result<Vec<Option<usize>>, GpuError> {
        let runner = self.rays.runner();
        let side = runner.limits().max_texture_dimension_2d;
        let mut out = Vec::with_capacity(cameras.len());
        for pixels in cameras {
            let (w, h) = pixels.camera().size();
            if !self.rays.on_device() || w == 0 || h == 0 || w > side || h > side {
                out.push(None);
                continue;
            }
            // In bands of rows of about TABLE_BAND bytes, whole blocks of the pixels' table, each
            // made as it is written: the host never holds the device's words of the whole table.
            let rows = TABLE_BAND / (u64::from(w) * PIXEL_BYTES as u64);
            let band = (rows.min(u64::from(h)) as u32).next_multiple_of(RAY_BLOCK).max(RAY_BLOCK);
            let rects: Vec<[u32; 5]> =
                (0..h).step_by(band as usize).map(|y| [0, 0, y, w, band.min(h - y)]).collect();
            let mut sum = 0f32;
            let (texture, view) = runner.texture_atlas(
                "texture.taps.table",
                wgpu::TextureFormat::Rgba32Uint,
                (w, h, 1),
                &rects,
                |k| {
                    let [_, _, y, _, rows] = rects[k];
                    let (bytes, s) = RayTable::rows(pixels, y..y + rows);
                    sum = sum.max(s);
                    Some(bytes)
                },
            )?;
            let dir_err = RayTable::dir_err_of(sum);
            let mut tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
            tables.push(Arc::new(DeviceTable { _texture: texture, view, size: (w, h), dir_err }));
            out.push(Some(tables.len() - 1));
        }
        Ok(out)
    }

    fn table_size(&self, table: usize) -> (u32, u32) {
        self.table(table).map_or((0, 0), |t| t.size)
    }

    fn most_vertices(&self) -> usize {
        (self.rays.most_queries() / 4).clamp(1, 1 << 16)
    }

    fn batch(
        &self,
        image: &TapImage,
        segments: &[Segment],
        vertices: &[TapVertex],
        words: &mut Vec<u32>,
        listed: &mut Vec<(u32, [u32; FIRST_WORDS])>,
    ) -> Result<(), GpuError> {
        if vertices.is_empty() {
            return Ok(());
        }
        let staged = self.stage(image, segments, vertices)?;
        let answered = self.run(&staged)?;
        self.read(answered, words, listed)
    }

    fn decided_on_cpu(&self, n: u64) {
        self.rays.add_counts(0, n, None);
    }
}

/// A batch of taps whose words are written to the staging of its buffers ([`GpuTaps::stage`]).
#[derive(Debug)]
pub struct StagedTaps {
    n: usize,
    table: Arc<DeviceTable>,
    queries: Buffer,
    inputs: Buffer,
    /// The origin words, and the uniform of the tap kernels.
    origin: [f32; 3],
    uniform: Vec<u32>,
    /// The texels that the list holds.
    capacity: usize,
}

/// A batch of taps that the device answered, not read yet ([`GpuTaps::run`]).
#[derive(Debug)]
#[must_use]
pub struct AnsweredTaps {
    n: usize,
    capacity: usize,
    chained: Chained,
}

/// The parts of a batch ([`Taps::batch`]): only [`GpuTaps::run`] needs the device, so a task that
/// holds it a batch at a time encodes and reads without it (plans/speed.md §S3 "Who holds the GPU
/// when").
impl GpuTaps<'_> {
    /// The words of a batch, at least one vertex, written to the staging of its buffers: runs no
    /// pass.
    pub fn stage(
        &self,
        image: &TapImage,
        segments: &[Segment],
        vertices: &[TapVertex],
    ) -> Result<StagedTaps, GpuError> {
        let n = vertices.len();
        if n == 0 || n > self.most_vertices() || segments.len() != n {
            return Err(GpuError::Kernel(format!("{KERNEL_ID}: a tap batch of {n} vertices")));
        }
        let table =
            self.table(image.table).ok_or_else(|| GpuError::Kernel(format!("{KERNEL_ID}: no ray table")))?;
        let (rays, runner) = (self.rays, self.rays.runner());
        let storage = wgpu::BufferUsages::STORAGE;
        let queries = runner.upload_with(
            "texture.taps.segments",
            (n * 32) as u64,
            storage,
            fill(|i| rays.segment_words(&segments[i])),
        )?;
        let inputs = runner.upload_with(
            "texture.taps.vertices",
            (n * 32) as u64,
            storage,
            fill(|i| vertex_input(rays.origin_words(&vertices[i].p), &vertices[i])),
        )?;
        let o = rays.origin_words(&image.origin);
        let rows = rotation_rows(&image.to_scene);
        let capacity = n / 8 + 64;
        let mut uniform = vec![o[0].to_bits(), o[1].to_bits(), o[2].to_bits(), 0];
        for r in rows {
            uniform.extend([r[0].to_bits(), r[1].to_bits(), r[2].to_bits(), 0]);
        }
        uniform.extend([
            table.dir_err.to_bits(),
            self.fins,
            capacity as u32,
            0,
            table.size.0,
            table.size.1,
            0,
            0,
        ]);
        Ok(StagedTaps { n, table, queries, inputs, origin: o, uniform, capacity })
    }

    /// The device part of a batch: its passes, and its answers copied for their download.
    pub fn run(&self, staged: &StagedTaps) -> Result<AnsweredTaps, GpuError> {
        let StagedTaps { n, table, queries, inputs, origin, uniform, capacity } = staged;
        let (n, capacity) = (*n, *capacity);
        let (rays, runner) = (self.rays, self.rays.runner());
        let storage = wgpu::BufferUsages::STORAGE;
        let read = storage | wgpu::BufferUsages::COPY_SRC;
        let mut chain = runner.chain();
        let seg = rays.segments_on_device(&mut chain, n, queries)?;
        let beams = runner.buffer("texture.taps.beams", (4 * n * 16) as u64, storage)?;
        let params = runner.buffer(
            "texture.taps.params",
            TAPS_PARAMS,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let make = runner.pipeline(&format!("{KERNEL_ID}/texel_rays"), TAPS_WGSL, "texel_rays")?;
        let bind = self.bind(
            &make,
            &[
                (0, wgpu::BindingResource::TextureView(&table.view)),
                (1, inputs.binding()),
                (2, seg.binding()),
                (3, beams.binding()),
                (4, params.binding()),
            ],
        )?;
        self.pass(&mut chain, "texel_rays", &bind, &make, &params, uniform, None, n)?;
        let firsts = rays.first_hits_on_device(&mut chain, 4 * n, *origin, &beams, table.dir_err)?;
        let out = runner.buffer("texture.taps.words", (4 * n) as u64, read)?;
        let count = runner.buffer("texture.taps.listed_count", 4, read | wgpu::BufferUsages::COPY_DST)?;
        let list = runner.buffer("texture.taps.listed", (capacity * 28) as u64, read)?;
        let decide = runner.pipeline(&format!("{KERNEL_ID}/decide"), TAPS_WGSL, "decide")?;
        let bind = self.bind(
            &decide,
            &[
                (1, inputs.binding()),
                (2, seg.binding()),
                (4, params.binding()),
                (5, beams.binding()),
                (6, firsts.binding()),
                (7, out.binding()),
                (8, count.binding()),
                (9, list.binding()),
            ],
        )?;
        self.pass(&mut chain, "decide", &bind, &decide, &params, uniform, Some(&count), n)?;
        let chained = chain.finish(&[&out, &count, &list])?;
        Ok(AnsweredTaps { n, capacity, chained })
    }

    /// The words and the undecided texels of an answered batch ([`Taps::batch`]), on the host.
    pub fn read(
        &self,
        answered: AnsweredTaps,
        words: &mut Vec<u32>,
        listed: &mut Vec<(u32, [u32; FIRST_WORDS])>,
    ) -> Result<(), GpuError> {
        let AnsweredTaps { n, capacity, chained } = answered;
        let word = |b: &[u8], k: usize| -> u32 {
            b.get(4 * k..4 * k + 4).map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        };
        let (texels, stats) = self.rays.runner().read_chained_with(chained, |parts| {
            let &[w, c, l] = parts else {
                return Err(GpuError::Kernel(format!("{KERNEL_ID}: a short download")));
            };
            let mut texels = 0u64;
            for k in 0..n {
                let v = word(w, k);
                texels += (0..4).filter(|c| texel_bits(v, *c) & PRESENT != 0).count() as u64;
                words.push(v);
            }
            let in_list = (word(c, 0) as usize).min(capacity);
            for e in 0..in_list {
                let mut a = [0u32; FIRST_WORDS];
                for (j, x) in a.iter_mut().enumerate() {
                    *x = word(l, 7 * e + 1 + j);
                }
                listed.push((word(l, 7 * e), a));
            }
            Ok(texels)
        })?;
        self.rays.add_counts((n as u64) + texels, 0, Some(stats));
        Ok(())
    }
}
