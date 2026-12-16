//! The wgpu renderer (plans/fv/evaluation.md §8.3 "Renderer"; plans/speed.md §S3): the scene
//! of [`crate::scene`] traced and shaded on the GPU in `f32`, beside the CPU path of
//! [`crate::render`] (no GPU-against-CPU test: owner, 2026-12-09).
//!
//! The camera rays come from the CPU (the camera crate's back-projection, the same rays as the
//! CPU path), so the two paths differ only by the `f32` trace and shade; texture lattices use the
//! same 32-bit hash ([`crate::texture`]). Pixels may differ by device, so fixtures are always
//! written by the CPU path; this path is for large renders and their timing.
//!
//! The kernel follows the form of S3: `f32`/`u32` only, no NaN (the depth carries a validity
//! bit), passes of a bounded number of pixels with independent results.

use std::sync::atomic::AtomicBool;

use nalgebra::Vector2;
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_gpu::error::GpuError;
use parallaxcraft_gpu::runner::Runner;
use parallaxcraft_types::Pose;
use rayon::prelude::*;

use crate::render::{Rays, Render, samples};
use crate::scene::{Ground, Lighting, Piece, Scene};
use crate::texture::{Texture, TextureKind};

/// The shader.
pub const WGSL: &str = include_str!("render.wgsl");

/// The pipeline's name in the runner.
pub const KERNEL: &str = "synth.render";

/// Pixels per pass.
pub const PASS_PIXELS: u64 = 32_768;

/// The words of the header; the arrays follow.
const HEADER: usize = 56;

fn bits(v: u32) -> f32 {
    f32::from_bits(v)
}

fn texture_words(t: &Texture) -> [f32; 4] {
    let (kind, period) = match t.kind {
        TextureKind::Value => (0, 0),
        TextureKind::Repeated { period_cells } => (1, period_cells),
        TextureKind::Rock => (2, 0),
    };
    [bits(kind), t.cell as f32, bits(t.seed), bits(period)]
}

/// The scene buffer of the shader for a photo at `pose`: the header (offsets in
/// `render.wgsl`) and the arrays of waves, boxes, tube pieces, water discs and targets.
pub fn pack(scene: &Scene, pose: &Pose, width: u32, height: u32, samples: u32, shot: u32) -> Vec<f32> {
    let mut w = vec![0.0f32; HEADER];
    let eye = pose.centre();
    let forward = pose.rotation.to_rotation_matrix().into_inner().row(2).transpose();
    for k in 0..3 {
        w[k] = eye[k] as f32;
        w[3 + k] = forward[k] as f32;
    }
    w[6] = bits(width);
    w[7] = bits(height);
    w[8] = bits(samples * samples);
    w[9] = bits(shot);
    let mut arrays: Vec<f32> = Vec::new();
    let mut place = |words: Vec<f32>| -> u32 {
        let at = (HEADER + arrays.len()) as u32;
        arrays.extend(words);
        at
    };
    match &scene.ground {
        Ground::None => w[10] = bits(0),
        Ground::Plane { half: Some(h) } => {
            w[10] = bits(1);
            w[11] = *h as f32;
        }
        Ground::Plane { half: None } => w[10] = bits(2),
        Ground::Terrain { half, waves } => {
            w[10] = bits(3);
            w[11] = *half as f32;
            w[12] = bits(waves.len() as u32);
            w[13] = bits(place(
                waves
                    .iter()
                    .flat_map(|v| [v.amplitude as f32, v.k[0] as f32, v.k[1] as f32, v.phase as f32])
                    .collect(),
            ));
        }
    }
    w[14] = bits(scene.boxes.len() as u32);
    w[15] = bits(place(
        scene
            .boxes
            .iter()
            .flat_map(|b| {
                [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z, b.tint[0], b.tint[1], b.tint[2]]
                    .map(|v| v as f32)
            })
            .collect(),
    ));
    if let Some(r) = &scene.room {
        w[16] = bits(1);
        for k in 0..3 {
            w[17 + k] = r.min[k] as f32;
            w[20 + k] = r.max[k] as f32;
        }
    }
    if let Some(t) = &scene.tube {
        w[23] = bits(t.pieces.len() as u32);
        w[24] = bits(place(
            t.pieces
                .iter()
                .flat_map(|p| match *p {
                    Piece::Segment { a, b } => [0.0, a[0] as f32, a[1] as f32, b[0] as f32, b[1] as f32, 0.0],
                    Piece::Arc { centre, radius, start, sweep } => [
                        bits(1),
                        centre[0] as f32,
                        centre[1] as f32,
                        radius as f32,
                        start as f32,
                        sweep as f32,
                    ],
                })
                .collect(),
        ));
        w[25] = t.radius as f32;
        w[26] = t.rough as f32;
        w[27] = t.rough_cell as f32;
        w[28] = bits(t.rough_seed);
        w[29] = bits(1);
    }
    w[30] = bits(scene.water.len() as u32);
    w[31] = bits(place(
        scene
            .water
            .iter()
            .flat_map(|d| [d.centre[0], d.centre[1], d.radius, d.level].map(|v| v as f32))
            .collect(),
    ));
    if let Some(b) = &scene.backdrop {
        w[32] = bits(1);
        w[33] = b.radius as f32;
        w[34] = b.low as f32;
        w[35] = b.high as f32;
    }
    w[36] = bits(scene.targets.len() as u32);
    w[37] = bits(place(
        scene
            .targets
            .iter()
            .flat_map(|t| {
                [t.centre.x, t.centre.y, t.centre.z, t.normal.x, t.normal.y, t.normal.z, t.radius, 0.0]
                    .map(|v| v as f32)
            })
            .collect(),
    ));
    w[38..42].copy_from_slice(&texture_words(&scene.texture));
    w[42..46].copy_from_slice(&texture_words(&scene.wall_texture));
    for k in 0..3 {
        w[46 + k] = scene.ground_tint[k] as f32;
        w[49 + k] = scene.wall_tint[k] as f32;
    }
    match scene.lighting {
        Lighting::Sun => w[52] = bits(0),
        Lighting::Lamp { range } => {
            w[52] = bits(1);
            w[53] = range as f32;
        }
    }
    w.extend(arrays);
    w
}

fn to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Renders like [`crate::render::render`] on the GPU of `runner`.
pub fn render(
    runner: &Runner,
    scene: &Scene,
    camera: &Camera,
    pose: &Pose,
    shot: u32,
    samples_per_axis: u32,
    cancel: &AtomicBool,
) -> Result<Render, GpuError> {
    let (width, height) = camera.size();
    let n = samples_per_axis.max(1);
    let pixels = width as usize * height as usize;
    let rays_of = Rays::new(*camera);
    // The rays relative to the camera centre: S samples, then the pixel centre.
    let rays: Vec<f32> = (0..pixels)
        .into_par_iter()
        .flat_map_iter(|i| {
            let (x, y) = ((i % width as usize) as u32, (i / width as usize) as u32);
            samples(x, y, n)
                .chain(std::iter::once(Vector2::new(f64::from(x), f64::from(y))))
                .flat_map(|s| match rays_of.ray(pose, s) {
                    Some(d) => [d.x as f32, d.y as f32, d.z as f32, 1.0],
                    None => [0.0, 0.0, 1.0, 0.0],
                })
                .collect::<Vec<f32>>()
        })
        .collect();
    let words = pack(scene, pose, width, height, n, shot);
    let pipeline = runner.pipeline(KERNEL, WGSL, "render")?;
    let storage = wgpu::BufferUsages::STORAGE;
    let scene_buf = runner.upload("synth.scene", &to_bytes(&words), storage)?;
    let ray_buf = runner.upload("synth.rays", &to_bytes(&rays), storage)?;
    let out_rgb = runner.buffer("synth.rgb", (pixels * 12) as u64, storage | wgpu::BufferUsages::COPY_SRC)?;
    let out_depth =
        runner.buffer("synth.depth", (pixels * 4) as u64, storage | wgpu::BufferUsages::COPY_SRC)?;
    let out_usable =
        runner.buffer("synth.usable", (pixels * 4) as u64, storage | wgpu::BufferUsages::COPY_SRC)?;
    let range =
        runner.buffer("synth.range", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
    let bind = runner.scoped(|| {
        runner.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(KERNEL),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: scene_buf.binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ray_buf.binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_rgb.binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_depth.binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_usable.binding() },
                wgpu::BindGroupEntry { binding: 5, resource: range.binding() },
            ],
        })
    })?;
    runner.run_passes(
        pixels as u64,
        PASS_PIXELS,
        cancel,
        |encoder, part| {
            let (first, count) = (part.start as u32, (part.end - part.start) as u32);
            let words: Vec<u8> = [first, count, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            runner.queue().write_buffer(range.wgpu(), 0, &words);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(KERNEL),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
            Ok(())
        },
        |_, _| {},
    )?;
    let f32s =
        |b: Vec<u8>| -> Vec<f32> { b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect() };
    let rgb = f32s(runner.download(&out_rgb)?);
    let depth_raw = f32s(runner.download(&out_depth)?);
    let flags: Vec<u32> =
        runner.download(&out_usable)?.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let depth = depth_raw.iter().zip(&flags).map(|(d, f)| if f & 2 != 0 { *d } else { f32::NAN }).collect();
    let usable = flags.iter().map(|f| f & 1 != 0).collect();
    Ok(Render { width, height, rgb, depth, usable })
}
