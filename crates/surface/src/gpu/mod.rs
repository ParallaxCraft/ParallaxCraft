//! The surface of C8 on the GPU (plans/speed.md §S4 "C8 surface"; the kernel form of §S3).
//! `surface.octree` ([`octree`]) is the votes and the solve of method D, the default. Two
//! kernels are of method A, one each: the CPU kernels `fusion.cpu_volume/4`
//! ([`parallaxcraft_fusion::volume::Accumulator`]) and the support of `surface.cpu_extract/1`
//! ([`crate::support`]) are the references; the GPU gives the same products within the band of
//! [`check`], the robust value of a voxel whose images disagree in distance included (pxc-qojm,
//! pxc-eb10). The GPU path of method A is off (`C8_ON_GPU`).
//!
//! - **`surface.octree`** ([`octree`]): the votes of the maps in the cells of every solve level
//!   and the primal-dual solve; the octree, the dual marching cubes and the trimming stay on the
//!   CPU.
//! - **`fusion.volume`** ([`volume`]): the integration of the filtered maps into the voxels of a
//!   tile: the bricks each view can reach, then per voxel the measurements of the views in image
//!   order, then the state, distance and weight of each voxel.
//! - **`surface.support`** ([`support`]): per candidate patch and physical image the evidence of
//!   each sample and the image's vote; the tallies are added on the CPU in image order.
//!
//! The extraction (marching cubes with the face rule and the asymptotic decider), the clipping,
//! the join and the selection stay on the CPU: integer logic over identities, where the GPU wins
//! nothing that the transfer does not take back.
//!
//! The two of method A read the filtered maps through `maps.wgsl` of [`parallaxcraft_mvs::gpu`]
//! (bind group 1, [`parallaxcraft_mvs::gpu::MapSet`]): the same lookup and evidence test as C5's
//! filter, with the query frame the voxel offsets of the tile. A map is on the device as its window of
//! [`parallaxcraft_mvs::gpu::MAP_BYTES`] a pixel.

use parallaxcraft_gpu::{
    ExecutionProfile, KernelEntry, KernelId, KernelRegistry, KernelVariant, NumericClass, RegistryError,
    ResourceRequest,
};

pub mod check;
pub mod octree;
pub mod support;
pub mod volume;

pub use octree::OCTREE_KERNEL_ID;
pub use support::SUPPORT_KERNEL_ID;
pub use volume::VOLUME_KERNEL_ID;

/// The version of both kernels: the methods of `fusion.cpu_volume/4` and `surface.cpu_extract/1`
/// and the output meaning.
pub const KERNEL_VERSION: u32 = 4;
/// The version of `surface.octree`: the votes and solve of `surface.cpu_octree/5` (4: the maps
/// agreeing with each leaf and seeing through it, pxc-g952; 5: a view of a fisheye or very wide
/// photo votes only where it owns the ray, pxc-gn4q).
pub const OCTREE_KERNEL_VERSION: u32 = 5;
/// The GPU memory each kernel asks for: a batch of maps ([`volume::BATCH_BYTES`]), the state and
/// outputs of a tile at 128 voxels a side (280 MiB), the staging of the download; rounded up.
pub const GPU_MEMORY: u64 = 1 << 30;
/// The host memory of a GPU task: level 0 of the maps of the tile, decoded, and the downloads.
pub const HOST_MEMORY: u64 = 2 << 30;
/// The CPU slots of a GPU task: level 0 of the maps of its tile is read, checked and packed in
/// parallel on them while another task holds the GPU. Reading the maps is most of a C8 task, so
/// one slot each would leave most cores idle; with 8 GPU tasks in flight (one GPU place each),
/// four each fill the cores of a workstation.
pub const CPU_SLOTS: u32 = 4;

/// Registers the kernels: the GPU variant first, then the CPU variant.
pub fn register(registry: &mut KernelRegistry) -> Result<(), RegistryError> {
    for id in [VOLUME_KERNEL_ID, SUPPORT_KERNEL_ID] {
        registry.register(KernelEntry {
            id: KernelId::new(id)?,
            version: KERNEL_VERSION,
            class: NumericClass::Tolerant,
            variants: vec![
                KernelVariant {
                    profile: ExecutionProfile::gpu(),
                    resources: ResourceRequest {
                        cpu_slots: CPU_SLOTS,
                        ..ResourceRequest::gpu(GPU_MEMORY, HOST_MEMORY)
                    },
                },
                KernelVariant {
                    profile: ExecutionProfile::cpu(),
                    resources: ResourceRequest::cpu(HOST_MEMORY),
                },
            ],
        })?;
    }
    // One task per component on both paths: the octree before the solve and the surface after it
    // run on every slot of the node; the task declares its memory from its samples.
    let slots = |r: ResourceRequest| ResourceRequest { cpu_slots: u32::MAX, ..r };
    registry.register(KernelEntry {
        id: KernelId::new(OCTREE_KERNEL_ID)?,
        version: OCTREE_KERNEL_VERSION,
        class: NumericClass::Tolerant,
        variants: vec![
            KernelVariant {
                profile: ExecutionProfile::gpu(),
                resources: slots(ResourceRequest::gpu(GPU_MEMORY, HOST_MEMORY)),
            },
            KernelVariant {
                profile: ExecutionProfile::cpu(),
                resources: slots(ResourceRequest::cpu(HOST_MEMORY)),
            },
        ],
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use nalgebra::Vector3;
    use parallaxcraft_artifact::surface::{BRICK, BRICK_VOXELS, VoxelState, VoxelTile};

    use super::check::{Case, case_maps};
    use super::volume::{Integration, TileMap, batches};

    /// Tier 0, no GPU: on wgpu's noop device the WGSL of both kernels compiles (the three entries
    /// of the volume, the vote), the marks of a tile dispatch in one batch per view and the vote
    /// once, their bindings valid, and the votes have one value per patch and image. (The noop
    /// device computes nothing, so no brick is marked: the sums and the finish are the check
    /// rows' on a real device.)
    #[test]
    fn the_kernels_compile_and_dispatch_on_the_noop_device() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        let case = Case::new(0)?;
        let maps = case_maps(&case)?;
        let t = [0, 0, 0];
        let views: Vec<TileMap<'_>> = maps.iter().map(|m| m.tile_map(&case, t)).collect();
        let cancel = AtomicBool::new(false);
        let mut job = Integration::new(&runner, &case.lattice, &case.volume, &case.depth, t)
            .map_err(|e| e.to_string())?;
        let split = batches(&views, views[0].bytes(), 256);
        assert_eq!(split.len(), views.len(), "one view a batch");
        for range in split {
            job.add(&views[range], &cancel).map_err(|e| e.to_string())?;
        }
        job.finish(&cancel).map_err(|e| e.to_string())?;
        let samples = case.patch_samples(t)?;
        let (votes, _) = super::support::votes(
            &runner,
            &case.lattice,
            case.lo(t),
            &samples,
            &views,
            &case.depth,
            7,
            &cancel,
        )
        .map_err(|e| e.to_string())?;
        assert_eq!(votes.len(), samples.len() * views.len());
        Ok(())
    }

    /// The voxels of case 4 of the volume row (five images of the plane z = 4, the first one
    /// [`Case::far`] too far) against the truth, for voxels whose measurements are clearly inside
    /// or outside the band: each is known, with the true normal distance of the majority (the
    /// robust value where the far image is in the band) and the weight of the images in the band
    /// (support 2 of the cap 4 times the facing cosine). Gives the number of voxels checked.
    fn meets_the_far_minority_truth(case: &Case, voxels: &[VoxelTile]) -> Result<usize, String> {
        let band = case.volume.truncation * case.lattice.cell;
        let margin = 0.01 * case.lattice.cell;
        let support = 2.0 / f64::from(case.volume.confidence_cap);
        let mut checked = 0;
        for tile in voxels {
            for (i, brick) in tile.bricks.iter().enumerate() {
                for k in 0..BRICK_VOXELS {
                    let local = [k % 8, (k / 8) % 8, k / 64].map(|v| v as u32);
                    let v = [0, 1, 2].map(|a| u64::from(brick[a] * BRICK + local[a]));
                    if (0..3).any(|a| v[a] < tile.header.lo[a] || v[a] >= tile.header.hi[a]) {
                        continue;
                    }
                    let g = v.map(|c| c as f64);
                    let x = case.lattice.to_internal(&Vector3::new(g[0], g[1], g[2]));
                    // Seen by every image well inside the maps and the work volume.
                    if x.x.abs() > 0.8 || x.y.abs() > 0.6 {
                        continue;
                    }
                    let (mut weight, mut true_in, mut clear) = (0.0, 0, true);
                    for (c, cam) in case.scene.cameras.iter().enumerate() {
                        let plane = 4.0 + if c == 0 { case.far } else { 0.0 };
                        let ray = x - cam.pose.centre();
                        // Cameras at z = 0 looking along +z, the plane's normal towards them.
                        let along = ray.norm() * (plane / ray.z - 1.0);
                        if (along.abs() - band).abs() < margin {
                            clear = false;
                        } else if along.abs() < band {
                            weight += support * ray.z / ray.norm();
                            true_in += usize::from(c != 0);
                        }
                    }
                    if !clear || true_in < 3 {
                        continue;
                    }
                    let j = i * BRICK_VOXELS + k;
                    let (state, d, w) =
                        (tile.states[j], f64::from(tile.distances[j]), f64::from(tile.weights[j]));
                    let at = format!("voxel {g:?} at {x:?}");
                    if state != VoxelState::Known as u8 {
                        return Err(format!("{at}: state {state}, not known"));
                    }
                    let truth = 4.0 - x.z;
                    if (d - truth).abs() > 0.01 * case.lattice.cell {
                        return Err(format!("{at}: distance {d}, true {truth}"));
                    }
                    if (w - weight).abs() > 1e-4 * weight {
                        return Err(format!("{at}: weight {w}, true {weight}"));
                    }
                    checked += 1;
                }
            }
        }
        Ok(checked)
    }

    /// Tier 1 (pxc-eb10, pxc-h0yp): the GPU volume against the truth on images that disagree in
    /// distance: the robust value, the state and the weight of each voxel, both batch sizes; the
    /// CPU kernel meets the same truth. `Swarm/jobs.py run --gpu -- cargo test -p
    /// parallaxcraft-surface --features gpu --lib gpu_volume -- --ignored --nocapture`
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_volume_meets_the_truth_of_disagreeing_images() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let case = Case::new(4)?;
        let maps = case_maps(&case)?;
        let cpu: Vec<VoxelTile> = case.cpu_voxels(&maps).into_values().collect();
        let n = meets_the_far_minority_truth(&case, &cpu).map_err(|e| format!("cpu: {e}"))?;
        assert!(n >= 200, "cpu: {n} voxels checked");
        let cancel = AtomicBool::new(false);
        for batch in [1, 1 << 40] {
            let mut gpu = Vec::new();
            for t in case.tiles() {
                let views: Vec<TileMap<'_>> = maps.iter().map(|m| m.tile_map(&case, t)).collect();
                let (tile, _) = super::volume::integrate(
                    &runner,
                    &case.lattice,
                    &case.volume,
                    &case.depth,
                    t,
                    &views,
                    batch,
                    &cancel,
                )
                .map_err(|e| e.to_string())?;
                gpu.push(tile);
            }
            let g =
                meets_the_far_minority_truth(&case, &gpu).map_err(|e| format!("gpu, batch {batch}: {e}"))?;
            eprintln!("batch {batch}: {g} voxels meet the truth (cpu {n})");
            assert_eq!(g, n, "gpu, batch {batch}: voxels checked");
        }
        Ok(())
    }

    /// Tier 1, on this node's GPU: every case of the octree row within its band, at both pass
    /// sizes (the node's self-test runs one case of it), the owner rule of a photo's virtual views
    /// in f32 among them (pxc-gn4q). `Swarm/jobs.py run --gpu -- cargo test -p
    /// parallaxcraft-surface --features gpu --lib octree_row -- --ignored --nocapture`
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn the_octree_row_passes_on_this_gpu() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let mut ok = true;
        for r in parallaxcraft_gpu::check::check_row(&super::check::OCTREE_CHECK, &runner) {
            eprintln!("{}", r.line());
            ok &= r.passed();
        }
        assert!(ok);
        Ok(())
    }

    /// Tier 0, no GPU: the votes and the solve of method D compile and dispatch on the noop
    /// device with their bindings valid, for one chunk and for many with exchange lists, and with
    /// the maps of a photo's virtual views (the owner rule's other views in the map's view).
    #[test]
    fn the_octree_kernel_dispatches_on_the_noop_device() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        for (case, chunk) in [(0, 64), (0, 1 << 20), (4, 1 << 20)] {
            let (maps, header) = super::check::octree_input(case)?;
            let params = super::check::octree_params_of(&maps);
            let prepared =
                crate::octree::Prepared::new(&maps, header, &params, &|| false).map_err(|e| e.to_string())?;
            let job = super::octree::Job::new(&prepared, chunk).map_err(|e| e.to_string())?;
            let (solved, _) =
                job.run(&runner, &prepared, Some(100), &AtomicBool::new(false)).map_err(|e| e.to_string())?;
            assert_eq!(solved.u.len(), prepared.fine.len());
        }
        Ok(())
    }
}
