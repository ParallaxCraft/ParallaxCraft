//! Tier 1 of `parallaxcraft-gpu`: the device of this node (plans/speed.md §S3, §S7). Every test
//! needs a real GPU and is `#[ignore]`d; on the development host they run through the heavy-run
//! turns, one GPU job at a time:
//!
//! `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-gpu --test it -- --ignored --nocapture`
//!
//! A run on a software adapter or on the noop device is no evidence for a GPU kernel
//! (plans/speed.md §S2 rule 5): these tests fail without a real GPU.

use std::time::Instant;

use parallaxcraft_gpu::baseline::{BASELINE, Baseline};
use parallaxcraft_gpu::device;
use parallaxcraft_gpu::reduce;
use parallaxcraft_gpu::runner::Runner;
use parallaxcraft_gpu::{GpuError, GpuSetting};

fn open() -> Runner {
    let runner = Runner::open(&GpuSetting::Auto);
    assert!(runner.is_ok(), "no GPU on this node: {runner:?}; adapters: {:#?}", device::adapters());
    runner.unwrap()
}

/// `auto` opens a real GPU (never the software adapter beside it), with exactly the limits of
/// the baseline profile; the same device by its id opens too, and by its id with its backend
/// pinned (a run's GPU slot, pxc-7xw2), with no fallback.
#[test]
#[ignore = "needs a real GPU: run through jobs.py --gpu"]
fn auto_opens_a_real_gpu_with_the_baseline_limits() {
    for a in device::adapters() {
        eprintln!("adapter: {}", a.line());
    }
    let runner = open();
    let info = runner.info().clone();
    eprintln!("chosen: {} driver {:?}, opened in {:?}", info.line(), info.driver, runner.open_time());
    assert!(info.is_compute_gpu(), "{info:?}");
    assert_eq!(Baseline::of(runner.limits()), BASELINE);
    drop(runner);
    let by_id = Runner::open(&GpuSetting::Device(info.id.clone())).map(|r| r.info().clone());
    assert_eq!(by_id.as_ref(), Ok(&info));
    let pinned = Runner::open(&GpuSetting::Device(info.pinned()));
    assert!(matches!(&pinned, Ok(r) if *r.info() == info && r.fallback().is_none()), "{pinned:?}");
}

/// Out of memory is [`GpuError::OutOfMemory`], and the runner still works after it; a device
/// that is gone is [`GpuError::DeviceLost`], for every later call.
#[test]
#[ignore = "needs a real GPU: run through jobs.py --gpu"]
fn out_of_memory_and_a_lost_device_are_typed() {
    let runner = open();
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let size = runner.limits().max_buffer_size;
    let start = Instant::now();
    let mut held = Vec::new();
    let mut error = None;
    // At most 1 TiB in buffers of the baseline's largest size: every GPU runs out before.
    for _ in 0..4096 {
        match runner.buffer("fill", size, usage) {
            Ok(b) => {
                // Touch it, so a driver that commits lazily commits now.
                let touched = runner.scoped(|| runner.queue().write_buffer(b.wgpu(), 0, &[1, 2, 3, 4]));
                assert_eq!(touched, Ok(()));
                held.push(b);
            }
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }
    let filled = held.len() as u64 * size;
    eprintln!(
        "out of memory after {} buffers ({} MiB) in {:?}: {error:?}",
        held.len(),
        filled >> 20,
        start.elapsed()
    );
    assert!(matches!(error, Some(GpuError::OutOfMemory(_))), "{error:?}");
    assert!(runner.usable(), "out of memory in a scope keeps the runner");
    drop(held);
    runner.trim();
    let after = runner
        .upload("after", &[0; 64], usage | wgpu::BufferUsages::COPY_SRC)
        .and_then(|b| runner.download(&b));
    assert_eq!(after, Ok(vec![0; 64]), "the runner works after out of memory");

    runner.device().destroy();
    let lost = runner.upload("lost", &[0; 64], usage);
    assert!(matches!(lost, Err(GpuError::DeviceLost(_))), "{lost:?}");
    assert!(matches!(runner.status(), Err(GpuError::DeviceLost(_))));
    assert!(!runner.usable());
}

/// A call outside a scope that the device refuses is a bug of the caller, not a lost device:
/// [`GpuError::Kernel`], and the runner is made again.
#[test]
#[ignore = "needs a real GPU: run through jobs.py --gpu"]
fn an_error_outside_a_scope_is_a_kernel_error() {
    let runner = open();
    let b = runner.buffer("no copy", 64, wgpu::BufferUsages::STORAGE);
    assert!(b.is_ok(), "{b:?}");
    let Ok(b) = b else { return };
    // No COPY_DST: the device refuses the write, outside any scope.
    runner.queue().write_buffer(b.wgpu(), 0, &[0; 4]);
    let after = runner.upload("after", &[0; 4], wgpu::BufferUsages::STORAGE);
    assert!(matches!(after, Err(GpuError::Kernel(_))), "{after:?}");
    assert!(!runner.usable());
}

/// Where the device has timestamp queries (Vulkan, DX12; not Apple GPUs) a pass loop reports
/// the device's own time, and it is at most the pass time that bounds it from above
/// (plans/fv/platform.md §3.10 rule 7).
#[test]
#[ignore = "needs a real GPU: run through jobs.py --gpu"]
fn a_pass_loop_reports_the_device_time() {
    let runner = open();
    eprintln!("{}: timestamps {}", runner.info().line(), runner.has_timestamps());
    if !runner.has_timestamps() {
        return;
    }
    let (w, h) = (4096, 2048);
    let grey: Vec<f32> = (0..w * h).map(|i| (i % 251) as f32).collect();
    let mask = vec![true; w * h];
    let cancel = std::sync::atomic::AtomicBool::new(false);
    for pass_rows in [16, 1024] {
        let (_, stats) = reduce::gpu(&runner, &grey, &mask, w, h, pass_rows, &cancel).unwrap();
        eprintln!("{} passes: device {:?}, pass time {:?}", stats.passes, stats.device, stats.time);
        let device = stats.device.unwrap();
        assert!(device > std::time::Duration::ZERO && device <= stats.time, "{stats:?}");
    }
    // Loops on several threads of one runner at once (the photos of a C2 features batch,
    // pxc-rrb0) each time their own passes: no loop's stamps are another's.
    let stats: Vec<_> = std::thread::scope(|s| {
        let loops: Vec<_> = (0..4)
            .map(|_| s.spawn(|| reduce::gpu(&runner, &grey, &mask, w, h, 64, &cancel).unwrap().1))
            .collect();
        loops.into_iter().map(|l| l.join().unwrap()).collect()
    });
    for stats in stats {
        eprintln!(
            "side by side, {} passes: device {:?}, pass time {:?}",
            stats.passes, stats.device, stats.time
        );
        let device = stats.device.unwrap();
        assert!(device > std::time::Duration::ZERO && device <= stats.time, "{stats:?}");
    }
}

/// The micro-benchmark of `image.reduce2` for `cargo xtask bench` (plans/fv/platform.md §3.10
/// rules 7 and 8): the warm-up (opening the device and the first pass, which compiles the
/// pipeline) apart from the work (the best of five passes over a 4096 × 2048 image on the warm
/// runner, device time where the device has timestamps). It prints `BENCH` lines that the task
/// reads; the same output as the CPU is asserted so a fast wrong kernel never times well.
#[test]
#[ignore = "timing: cargo xtask bench, on a real GPU"]
fn reduce2_bench() {
    let (w, h) = (4096, 2048);
    let grey: Vec<f32> = (0..w * h).map(|i| (i % 251) as f32).collect();
    let mask = vec![true; w * h];
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let started = Instant::now();
    let runner = open();
    let (first, _) = reduce::gpu(&runner, &grey, &mask, w, h, 2048, &cancel).unwrap();
    let warmup_ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(first, reduce::cpu(&grey, &mask, w, h));
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let (_, stats) = reduce::gpu(&runner, &grey, &mask, w, h, 2048, &cancel).unwrap();
        best = best.min(stats.device.unwrap_or(stats.time).as_secs_f64() * 1e3);
    }
    println!(
        "BENCH {{\"id\":\"gpu.reduce2\",\"value\":{best:.4},\"unit\":\"ms\",\"warmup_ms\":{warmup_ms:.1},\"device\":\"{}\"}}",
        runner.info().line().replace('"', "'")
    );
}
