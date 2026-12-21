//! The 13 stage packages of the MVP (plans/plan.md §10, MVP-C1 to MVP-C13), and the optional image
//! quality step. Each package is its own module; the list below has one entry per line, so that packages that land in
//! parallel merge cleanly.

pub mod c01_ingest;
pub mod c01q_image_quality;
pub mod c02_match;
pub mod c03_orient;
pub mod c04_model_frame;
pub mod c05_depth;
pub mod c06_dense_cloud;
pub mod c07_confidence;
pub mod c08_mesh;
pub mod c09_decimate;
pub mod c10_orthomosaic;
pub mod c11_export_points;
pub mod c12_export_cameras;
pub mod c13_export_raster;
pub mod c13s_export_surface;
pub mod depth_storage;
pub mod export_set;
pub(crate) mod stub;
#[cfg(feature = "test-stages")]
pub mod test_stages;

use std::collections::BTreeMap;

use crate::stage::StagePackage;
use crate::task::TaskKind;

/// Every stage package, in plan order.
pub static STAGES: &[&dyn StagePackage] = &[
    &c01_ingest::STAGE,
    &c01q_image_quality::STAGE,
    &c02_match::STAGE,
    &c03_orient::STAGE,
    &c04_model_frame::STAGE,
    &c05_depth::STAGE,
    &c06_dense_cloud::STAGE,
    &c07_confidence::STAGE,
    &c08_mesh::STAGE,
    &c09_decimate::STAGE,
    &c10_orthomosaic::STAGE,
    &c11_export_points::STAGE,
    &c12_export_cameras::STAGE,
    &c13_export_raster::STAGE,
    &c13s_export_surface::STAGE,
];

/// A stage package by its id (`c06`) or its step kind name (`dense_cloud`).
pub fn stage(key: &str) -> Option<&'static dyn StagePackage> {
    all_stages().find(|s| s.info().id == key || s.info().name == key)
}

/// The values of a task kind for [`TaskKind::method`]: each named set of parameters in its
/// `Debug` text, which names every field, so a new or changed value cannot be left out.
pub(crate) fn method_values(sets: &[(&str, &dyn std::fmt::Debug)]) -> BTreeMap<String, String> {
    sets.iter().map(|(name, set)| ((*name).to_string(), format!("{set:?}"))).collect()
}

/// The stages of [`STAGES`], and with the feature `test-stages` the test stages of the job
/// system (never in a product build).
fn all_stages() -> impl Iterator<Item = &'static dyn StagePackage> {
    #[cfg(feature = "test-stages")]
    let test: &[&dyn StagePackage] = test_stages::STAGES;
    #[cfg(not(feature = "test-stages"))]
    let test: &[&dyn StagePackage] = &[];
    STAGES.iter().chain(test).copied()
}

/// The kernel registry of this build: the kernels of the stage packages and their variants
/// (plans/fv/platform.md §3.6), one line per package that has kernels.
pub fn kernel_registry() -> Result<parallaxcraft_gpu::KernelRegistry, parallaxcraft_gpu::RegistryError> {
    let mut registry = parallaxcraft_gpu::KernelRegistry::new();
    registry.register(parallaxcraft_gpu::reduce::entry()?)?;
    registry.register(parallaxcraft_image::view_warp::gpu::entry()?)?;
    c02_match::register_kernels(&mut registry)?;
    parallaxcraft_mvs::gpu::register(&mut registry)?;
    registry.register(parallaxcraft_visibility::gpu::entry()?)?;
    registry.register(parallaxcraft_texture::gpu::entry()?)?;
    parallaxcraft_surface::gpu::register(&mut registry)?;
    registry.register(parallaxcraft_raster::gpu::entry()?)?;
    parallaxcraft_fusion::gpu::register(&mut registry)?;
    parallaxcraft_fusion::refilter::gpu::register(&mut registry)?;
    Ok(registry)
}

/// The check table (plans/speed.md §S3 "Check, self-test, report"): one row for each GPU variant
/// of the registry, one line per row. The self-test of a node runs each row's small case; the
/// tier-1 test `gpu_kernels_match_cpu_reference` runs every case.
pub fn kernel_checks() -> Vec<&'static dyn parallaxcraft_gpu::check::KernelCheck> {
    vec![
        &parallaxcraft_gpu::reduce::CHECK,
        &parallaxcraft_image::view_warp::gpu::CHECK,
        &parallaxcraft_match::search_gpu::CHECK,
        &parallaxcraft_match::rescue::CHECK,
        &parallaxcraft_features::check::CHECK,
        &parallaxcraft_mvs::gpu::check::SWEEP_CHECK,
        &parallaxcraft_mvs::gpu::check::PROPAGATION_CHECK,
        &parallaxcraft_mvs::gpu::check::PASS_B_CHECK,
        &parallaxcraft_mvs::gpu::check::FILTER_CHECK,
        &parallaxcraft_mvs::gpu::check::VOTE_CHECK,
        &parallaxcraft_visibility::gpu::CHECK,
        &parallaxcraft_texture::gpu::CHECK,
        &parallaxcraft_surface::gpu::check::VOLUME_CHECK,
        &parallaxcraft_surface::gpu::check::SUPPORT_CHECK,
        &parallaxcraft_surface::gpu::check::OCTREE_CHECK,
        &parallaxcraft_raster::gpu::CHECK,
        &parallaxcraft_fusion::gpu::check::POINTS_CHECK,
        &parallaxcraft_fusion::refilter::gpu::REFILTER_CHECK,
    ]
}

/// A task kind by id: the kinds compiled into this binary. A runner refuses any other.
pub fn task_kind(id: &str) -> Option<&'static dyn TaskKind> {
    all_stages().flat_map(|s| s.kinds().iter().copied()).find(|k| k.info().id == id)
}

/// Called by a runner before each attempt with its task kind: what kinds keep in the process
/// for their next task of the same kind (C5's decoded maps, C10's scene) goes unless this
/// attempt is of that kind, so a runner that goes on to other work keeps none.
pub fn before_attempt(kind: &str) {
    c05_depth::before_attempt(kind);
    c10_orthomosaic::before_attempt(kind);
}

/// Drops what kinds keep in the process for their next task (a lost or replaced device, a
/// panicked attempt).
pub fn forget_kept() {
    c05_depth::before_attempt("");
    c10_orthomosaic::forget_kept();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind of the dense stages declares the values it computes with, so that a changed
    /// default is a new key (pxc-neoe: C8 published the surface of the old `lambda_tgv` again).
    /// `c08.finish` joins colour ranges and the stub kinds compute with none.
    #[test]
    fn the_dense_kinds_declare_their_values() {
        for id in ["c05", "c06", "c08"] {
            for kind in stage(id).unwrap().kinds() {
                let kind = (kind.info().id, kind.method(&BTreeMap::new()));
                let none = kind.0.starts_with("stub.") || kind.0 == "c08.finish";
                assert_eq!(kind.1.is_empty(), none, "{}", kind.0);
            }
        }
        let octree = format!("{:?}", parallaxcraft_surface::octree::OctreeParams::default());
        assert_eq!(task_kind("c08.plan").unwrap().method(&BTreeMap::new())["octree"], octree);
    }

    /// The registry and the check table agree: every GPU variant has a row (so the self-test
    /// covers it), every row checks a registered GPU variant, and every kernel has a CPU
    /// variant.
    #[test]
    fn every_gpu_variant_has_a_check_row() {
        let registry = kernel_registry().unwrap();
        let mut gpu: Vec<String> = registry
            .entries()
            .flat_map(|e| {
                e.variants
                    .iter()
                    .filter(|v| v.profile.backend == parallaxcraft_gpu::Backend::Gpu)
                    .map(|v| format!("{}/{}", e.id.0, v.profile.variant))
            })
            .collect();
        let mut rows: Vec<String> =
            kernel_checks().iter().map(|r| format!("{}/{}", r.kernel(), r.variant())).collect();
        gpu.sort();
        rows.sort();
        assert_eq!(gpu, rows);
        assert!(registry.entries().all(|e| e.cpu_variant().is_some()));
        // The GPU kernel of every task kind is registered with a GPU variant, whose profile (a
        // part of the task key) is not that of any CPU variant.
        for kind in all_stages().flat_map(|s| s.kinds().iter()) {
            let Some(id) = kind.gpu_kernel() else { continue };
            let entry = registry.get(&parallaxcraft_gpu::KernelId::new(id).unwrap());
            let keys = |b: parallaxcraft_gpu::Backend| -> Vec<String> {
                entry
                    .iter()
                    .flat_map(|e| &e.variants)
                    .filter(|v| v.profile.backend == b)
                    .map(|v| v.profile.key())
                    .collect()
            };
            let (gpu, cpu) = (keys(parallaxcraft_gpu::Backend::Gpu), keys(parallaxcraft_gpu::Backend::Cpu));
            assert!(!gpu.is_empty() && gpu.iter().all(|k| !cpu.contains(k)), "{}: {id}", kind.info().id);
        }
    }
}

/// The named test of plans/fv/platform.md §3.6 (row M4-10 of plans/fv/jobs.md): every GPU kernel
/// against its CPU path, the device-choice cases, and the concurrency modes of the depth kernels.
/// The tier-0 part runs in the gate on wgpu's noop device (no GPU: the choice rules, the dispatch
/// and the interface). The tier-1 part (the same kernels on a real GPU against the CPU path) is
/// out of the test set (owner, 2026-12-09): the bar is the GPU result against truth and the
/// reference, in the kernel packages' truth tests.
#[cfg(test)]
mod gpu_kernels_match_cpu_reference {
    use super::*;
    use parallaxcraft_gpu::check::KernelCheck;

    /// The rows of the kernels of the depth task kinds that may share the device
    /// ([`crate::task::TaskKind::shares_device`]): the rows of the concurrency cases.
    fn depth_rows() -> Vec<&'static dyn KernelCheck> {
        let kernels: Vec<&str> = all_stages()
            .flat_map(|s| s.kinds().iter())
            .filter(|k| k.shares_device())
            .filter_map(|k| k.gpu_kernel())
            .collect();
        kernel_checks().into_iter().filter(|r| kernels.contains(&r.kernel())).collect()
    }

    /// The device cases: a named device that is not present is refused with the device list, a
    /// software adapter is not a GPU, `auto` takes a discrete GPU first, a list chooses each of
    /// its devices or is refused, a backend that fails to open falls back to the same GPU's other
    /// and is not called again in the process.
    #[test]
    fn device_choice() {
        parallaxcraft_gpu::device::cases::a_named_device_is_found_or_refused_with_the_list();
        parallaxcraft_gpu::device::cases::auto_takes_a_real_gpu_discrete_first();
        parallaxcraft_gpu::device::cases::a_device_list_chooses_each_or_is_refused();
        parallaxcraft_gpu::device::cases::a_backend_that_fails_to_open_falls_back_to_the_other();
        parallaxcraft_gpu::device::cases::a_backend_that_failed_is_not_called_again();
    }

    /// Every depth kernel dispatches on the noop device in each concurrency mode: one runner with
    /// two streams (two items in flight, or two leases in one runner process) and two runners
    /// (two runner processes on one device). The noop device computes nothing: this is the
    /// dispatch and the interface; the values are the tier-1 part's. (Each kernel crate
    /// dispatches its own kernels alone on the noop device.)
    #[test]
    fn concurrency_modes_on_the_noop_device() {
        let (Some(one), Some(two)) = (parallaxcraft_gpu::runner::noop(), parallaxcraft_gpu::runner::noop())
        else {
            panic!("wgpu's noop device opens");
        };
        let depth = depth_rows();
        // Pass A's sweep and propagation (the filter's sum vote runs on the CPU, pxc-i7nj).
        assert!(depth.len() >= 2, "the depth kinds name their kernels: {depth:?}");
        // Both modes at once, every row at once, on the first case: three runs of a row side by
        // side, two on one runner and one on the other.
        let failed: Vec<String> = std::thread::scope(|s| {
            let runs: Vec<_> = depth
                .iter()
                .flat_map(|row| {
                    [&one, &one, &two].map(|r| (row, s.spawn(move || row.run(r, 0, row.pass_sizes()[0]))))
                })
                .collect();
            runs.into_iter()
                .filter_map(|(row, h)| match h.join() {
                    Ok(Ok(_)) => None,
                    Ok(Err(e)) => Some(format!("{}: {e}", row.kernel())),
                    Err(_) => Some(format!("{}: the run panicked", row.kernel())),
                })
                .collect()
        });
        assert!(failed.is_empty(), "{failed:#?}");
    }
}
