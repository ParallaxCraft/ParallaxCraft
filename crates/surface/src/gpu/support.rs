//! The support vote of the candidate patches on the GPU, the kernel `surface.support`
//! (plans/speed.md §S4 "C8 surface", "The support vote"): for each patch and each image, the
//! evidence class of each sample of the patch by the depth stage's test (`map_evidence` of
//! `maps.wgsl`, the device form of [`parallaxcraft_mvs::filter::evidence`]) with the voxel size as
//! the radius, and the vote of [`crate::support::vote`] on the classes; the tallies add the votes
//! in image order on the CPU (integers, as [`crate::support::count`]). The samples are uploaded
//! as voxel offsets inside the tile (§S3 rule 1).
//!
//! **Band.** A class is a decision against a bound in `f32` (the distances along the ray within
//! the agreement tolerance, the normals within their angle, the lookup's own tests): tolerant
//! (§S3 rule 7). A patch's vote can differ only where one of its samples lies at a bound of the
//! test; [`super::check`] holds the share.

use std::sync::atomic::AtomicBool;

use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{PassStats, Runner};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::gpu::{MapLevel, MapSet, PackedMaps, Words, bind_group, words_of};

use super::volume::{Staged, TileMap, batches, view_maps};
use crate::support::{PatchSamples, Tally};

/// The kernel id of the support vote.
pub const SUPPORT_KERNEL_ID: &str = "surface.support";
/// Patches of one pass, at most.
pub const PASS_PATCHES: u64 = 1 << 14;
/// The votes: neither, supports, contradicts.
pub const NEITHER: u32 = 0;
pub const SUPPORTS: u32 = 1;
pub const CONTRADICTS: u32 = 2;

/// The WGSL of the kernel: `maps.wgsl`, then `support.wgsl`.
pub fn wgsl() -> String {
    format!("{}{}", parallaxcraft_mvs::gpu::MAPS_WGSL, include_str!("support.wgsl"))
}

/// The votes of the patches of the tile that starts at voxel `lo` (`samples`, in the internal
/// frame; None: a patch with no area, no vote) against `images`, on the GPU: per patch and image
/// (image fastest) [`NEITHER`], [`SUPPORTS`] or [`CONTRADICTS`], as [`crate::support::vote`]
/// gives them within the band of [`super::check`]. The maps of `images` are on the device
/// together (the caller batches them); `pass_patches` is scheduling only.
#[allow(clippy::too_many_arguments)]
pub fn votes(
    runner: &Runner,
    lattice: &Lattice,
    lo: [u64; 3],
    samples: &[Option<PatchSamples>],
    images: &[TileMap<'_>],
    depth: &DepthParams,
    pass_patches: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<u32>, PassStats), GpuError> {
    let set = stage(runner, lattice, lo, images, depth)?;
    votes_staged(runner, lattice, lo, samples, images, set, pass_patches, cancel)
}

/// The maps of `images` for the votes of the tile that starts at voxel `lo`, packed on the host
/// and written to the runner's staging with no submission: the part of [`votes`] that needs no
/// hold of the device (plans/speed.md §S3 "Who holds the GPU when").
pub fn stage(
    runner: &Runner,
    lattice: &Lattice,
    lo: [u64; 3],
    images: &[TileMap<'_>],
    depth: &DepthParams,
) -> Result<MapSet, GpuError> {
    let levels: Vec<Option<MapLevel<'_>>> = images
        .iter()
        .map(|v| {
            let (from_query, _) = view_maps(lattice, lo, &v.view);
            Some(MapLevel {
                view: v.view,
                region: v.region,
                depth: v.depth,
                normal: v.normal,
                valid: v.valid,
                confidence: None,
                window: v.window,
                from_query,
            })
        })
        .collect();
    MapSet::of_packed(runner, PackedMaps::of_levels(&levels)?, depth)
}

/// [`votes`] with the maps of `images` staged already ([`stage`]).
#[allow(clippy::too_many_arguments)]
pub fn votes_staged(
    runner: &Runner,
    lattice: &Lattice,
    lo: [u64; 3],
    samples: &[Option<PatchSamples>],
    images: &[TileMap<'_>],
    set: MapSet,
    pass_patches: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<u32>, PassStats), GpuError> {
    let (patches, n) = (samples.len(), images.len());
    if patches == 0 || n == 0 {
        return Ok((vec![NEITHER; patches * n], PassStats::default()));
    }
    // The samples as voxel offsets in the tile, with each patch's range and normal.
    let origin = nalgebra::Vector3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64);
    let (mut ranges, mut normals, mut points) = (Words::default(), Words::default(), Words::default());
    let mut first = 0u32;
    for s in samples {
        match s {
            Some(s) => {
                let count = s.points.len() as u32;
                ranges.u(&[first, count]);
                normals.v4(&s.normal, 0.0);
                for p in &s.points {
                    points.v4(&(lattice.to_lattice(p) - origin), 0.0);
                }
                first += count;
            }
            None => {
                ranges.u(&[first, 0]);
                normals.f(&[0.0; 4]);
            }
        }
    }
    if first == 0 {
        points.f(&[0.0; 4]);
    }
    let mut rotations = Words::default();
    for v in images {
        let r = v.view.pose.rotation.to_rotation_matrix().into_inner();
        for a in 0..3 {
            rotations.v4(&r.row(a).transpose(), 0.0);
        }
    }
    let storage = wgpu::BufferUsages::STORAGE;
    let pipeline = runner.pipeline("surface.support.vote", &wgsl(), "vote")?;
    let mut u = Words::default();
    u.u(&[patches as u32, n as u32, 0, 0]).f(&[lattice.cell, 0.0, 0.0, 0.0]);
    let uniform = runner.upload("surface.support.rules", &u.0, wgpu::BufferUsages::UNIFORM)?;
    let pass = runner.buffer(
        "surface.support.pass",
        16,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )?;
    let ranges = runner.upload("surface.support.ranges", &ranges.0, storage)?;
    let normals = runner.upload("surface.support.normals", &normals.0, storage)?;
    let points = runner.upload("surface.support.samples", &points.0, storage)?;
    let rotations = runner.upload("surface.support.rotations", &rotations.0, storage)?;
    let votes = runner.buffer(
        "surface.support.votes",
        (patches * n) as u64 * 4,
        storage | wgpu::BufferUsages::COPY_SRC,
    )?;
    let group0 = bind_group(
        runner,
        "surface.support.vote",
        &pipeline,
        0,
        &[
            (0, uniform.binding()),
            (1, pass.binding()),
            (2, ranges.binding()),
            (3, normals.binding()),
            (4, points.binding()),
            (5, rotations.binding()),
            (6, votes.binding()),
        ],
    )?;
    let group1 = set.bind(runner, &pipeline)?;
    let stats = runner.run_passes(
        patches as u64,
        pass_patches.max(1),
        cancel,
        |encoder, items| {
            let (first, count) = (items.start as u32, (items.end - items.start) as u32);
            runner.queue().write_buffer(pass.wgpu(), 0, &Words::default().u(&[first, count, 0, 0]).0);
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("surface.support.vote"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, &group0, &[]);
            cp.set_bind_group(1, &group1, &[]);
            cp.dispatch_workgroups(count.div_ceil(64), n as u32, 1);
            Ok(())
        },
        |_, _| {},
    )?;
    let words: Vec<u32> = words_of(&runner.download(&votes)?).collect();
    if words.len() != patches * n {
        return Err(GpuError::Kernel(format!("{SUPPORT_KERNEL_ID}: votes of another size")));
    }
    Ok((words, stats))
}

/// Adds the votes of `images` images (per patch, image fastest) to the tallies of the patches.
pub fn add_votes(tallies: &mut [Tally], votes: &[u32], images: usize) {
    for (t, v) in tallies.iter_mut().zip(votes.chunks(images.max(1))) {
        t.support += v.iter().filter(|x| **x == SUPPORTS).count() as u32;
        t.contradict += v.iter().filter(|x| **x == CONTRADICTS).count() as u32;
    }
}

/// The tallies of the patches over `images` in their order, on the GPU in batches of at most
/// `batch_bytes` of maps: [`votes`] and [`add_votes`].
#[allow(clippy::too_many_arguments)]
pub fn tallies(
    runner: &Runner,
    lattice: &Lattice,
    lo: [u64; 3],
    samples: &[Option<PatchSamples>],
    images: &[TileMap<'_>],
    depth: &DepthParams,
    batch_bytes: u64,
    pass_patches: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<Tally>, PassStats), GpuError> {
    let staged = stage_all(runner, lattice, lo, images, depth, batch_bytes)?;
    tallies_staged(runner, lattice, lo, samples, images, staged, pass_patches, cancel)
}

/// Every batch of `images` for [`tallies`] (at most `batch_bytes` of maps each) staged
/// ([`stage`]): what a task makes before it holds the device.
pub fn stage_all(
    runner: &Runner,
    lattice: &Lattice,
    lo: [u64; 3],
    images: &[TileMap<'_>],
    depth: &DepthParams,
    batch_bytes: u64,
) -> Result<Staged, GpuError> {
    let layers = runner.limits().max_texture_array_layers as usize;
    let mut out = Vec::new();
    for range in batches(images, batch_bytes, layers) {
        let set = stage(runner, lattice, lo, &images[range.clone()], depth)?;
        out.push((range, set));
    }
    Ok(Staged(out))
}

/// The device part of [`tallies`]: the votes of the staged batches in their order.
#[allow(clippy::too_many_arguments)]
pub fn tallies_staged(
    runner: &Runner,
    lattice: &Lattice,
    lo: [u64; 3],
    samples: &[Option<PatchSamples>],
    images: &[TileMap<'_>],
    staged: Staged,
    pass_patches: u64,
    cancel: &AtomicBool,
) -> Result<(Vec<Tally>, PassStats), GpuError> {
    let mut out = vec![Tally::default(); samples.len()];
    let mut stats = PassStats::default();
    for (range, set) in staged.0 {
        let n = range.len();
        let (v, s) = votes_staged(runner, lattice, lo, samples, &images[range], set, pass_patches, cancel)?;
        add_votes(&mut out, &v, n);
        stats = stats + s;
    }
    Ok((out, stats))
}
