//! The GPU-memory budget of a node for admission (plans/fv/jobs.md §4.7 "GPU slots";
//! plans/speed.md §S3 "Who holds the GPU when"). wgpu reports no device memory, so the budget is
//! never read from the driver. It is a node setting ([`SETTING_VARIABLE`], in GiB); without one,
//! a bounded allocation probe in the self-test gives it; without a probe, the conservative table
//! by device type ([`crate::device::memory_budget`]).
//!
//! **The probe.** It allocates device buffers of the device's largest size and never writes them,
//! until the device refuses one or it holds the machine's memory budget (pxc-divi: no fixed cap;
//! a GPU budget beyond what the host can stage for it is of no use, and on unified memory that
//! is the shared pool), then frees them at once. Device-local memory is never replaced by host
//! memory when it runs out (the allocator has no such fallback for a device buffer), so a
//! refusal is the device's. It holds the workstation's device lock, so no task of ours is on the
//! device meanwhile (`parallaxcraft_engine::gpu`). Its result is a budget for admission, not a
//! measure of free memory: what the runner processes keep beside their tasks' declared memory
//! (each its own device, pipelines and pools: [`RUNNER_KEEP`], for up to
//! [`Resources::GPU_PLACES`] runners) and a margin of an eighth are taken from what it held, so
//! the tasks never fill the device.

use serde::Serialize;

use parallaxcraft_types::Resources;

use crate::device::AdapterInfo;
use crate::runner::Runner;

/// The node setting of the budget: GiB of GPU memory for the GPU tasks in flight.
pub const SETTING_VARIABLE: &str = "PARALLAXCRAFT_GPU_MEMORY_GIB";
/// What a runner process keeps on the device beside its task's declared memory.
pub const RUNNER_KEEP: u64 = 256 << 20;

/// Where a budget comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// The node setting.
    Setting,
    /// The allocation probe of the self-test.
    Probe,
    /// The table by device type.
    Table,
}

/// The GPU-memory budget of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Budget {
    pub bytes: u64,
    pub source: Source,
    /// What the probe held, when it ran.
    pub probed: Option<u64>,
}

/// The budget given by `setting` (bytes), else by the probe on `runner`, else by the table.
/// `system`: the machine's memory budget, the most the probe holds and what the table shares
/// with an integrated GPU.
pub fn budget(setting: Option<u64>, runner: Option<&Runner>, info: &AdapterInfo, system: u64) -> Budget {
    if let Some(bytes) = setting {
        return Budget { bytes, source: Source::Setting, probed: None };
    }
    match runner.map(|r| probe(r, system)) {
        Some(held) if of_probe(held) > 0 => {
            Budget { bytes: of_probe(held), source: Source::Probe, probed: Some(held) }
        }
        probed => Budget { bytes: crate::device::memory_budget(info, system), source: Source::Table, probed },
    }
}

/// The budget of a probe that held `held` bytes: an eighth for the margin, and what the runners
/// keep, at most a quarter of it (a small device runs fewer tasks at once: their declared memory
/// bounds them).
pub fn of_probe(held: u64) -> u64 {
    let runners = (u64::from(Resources::GPU_PLACES) * RUNNER_KEEP).min(held / 4);
    (held - held / 8).saturating_sub(runners)
}

/// The node setting that this process was given (the app's preferences), over the variable.
static GIVEN: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

/// Gives this process the node setting in bytes (the Preferences GPU page): it holds over
/// [`SETTING_VARIABLE`]; `None`: the variable decides again, else the probe.
pub fn set_setting(bytes: Option<u64>) {
    *GIVEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = bytes;
}

/// The node setting in bytes: the one this process was given ([`set_setting`]), else
/// [`parse_setting`] of [`SETTING_VARIABLE`].
pub fn setting() -> Result<Option<u64>, String> {
    if let Some(bytes) = *GIVEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Ok(Some(bytes));
    }
    std::env::var(SETTING_VARIABLE).map_or(Ok(None), |text| parse_setting(&text))
}

/// A budget setting in bytes: `None` for empty or `auto` (the probe decides); a number of GiB
/// otherwise (a fraction allowed). Anything else is an error that names the setting, so a typo
/// is never taken for the probe's value.
pub fn parse_setting(text: &str) -> Result<Option<u64>, String> {
    let text = text.trim();
    if text.is_empty() || text == "auto" {
        return Ok(None);
    }
    match text.parse::<f64>() {
        Ok(g) if g.is_finite() && g >= 0.0 => Ok(Some((g * f64::from(1u32 << 30)) as u64)),
        _ => Err(format!("{SETTING_VARIABLE}={text}: not a number of GiB or auto")),
    }
}

/// The bounded allocation probe: device buffers of the device's largest size, never written,
/// until the first the device refuses or `ceiling` bytes; all freed before it returns. Gives the
/// bytes it held.
pub fn probe(runner: &Runner, ceiling: u64) -> u64 {
    probe_with(runner.limits().max_buffer_size, ceiling, |size| {
        runner
            .scoped(|| {
                runner.device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu memory probe"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            })
            .ok()
            .map(Destroyed)
    })
}

/// A probe buffer, destroyed when dropped: its memory is the device's again at once, not at the
/// device's next poll.
struct Destroyed(wgpu::Buffer);

impl Drop for Destroyed {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// The probe's steps: buffers of `max_buffer` bytes (the device's limit on one buffer), each
/// made by `make` (`None`: refused), until a refusal or `ceiling`; all dropped before it
/// returns (a device buffer is freed when it drops). Gives the bytes held.
fn probe_with<B>(max_buffer: u64, ceiling: u64, mut make: impl FnMut(u64) -> Option<B>) -> u64 {
    let step = max_buffer.min(ceiling).max(1);
    let mut held = Vec::new();
    let mut total = 0u64;
    while total.saturating_add(step) <= ceiling {
        match make(step) {
            Some(b) => {
                held.push(b);
                total += step;
            }
            None => break,
        }
    }
    drop(held);
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::setting::GpuSetting;

    #[test]
    fn a_budget_setting_is_gib_or_auto_and_a_typo_is_an_error() {
        assert_eq!(parse_setting(" auto "), Ok(None));
        assert_eq!(parse_setting(""), Ok(None));
        assert_eq!(parse_setting("12"), Ok(Some(12 << 30)));
        assert_eq!(parse_setting("1.5"), Ok(Some(3 << 29)));
        for bad in ["12GB", "-1", "NaN", "inf"] {
            assert!(parse_setting(bad).is_err(), "{bad}");
        }
    }

    /// The probe has no fixed cap (pxc-divi: 16 GiB budgeted a 24 GB card at 12 GiB): on a
    /// device that refuses at N it holds up to N, in steps of the device's buffer limit, and the
    /// budget keeps the margin below N, for small and large devices alike; the machine's memory
    /// bounds it; what it held is freed before it returns.
    #[test]
    fn the_probe_follows_the_device_with_a_margin_and_no_cap() {
        let gib = |g: u64| g << 30;
        for n in [gib(2), gib(8), gib(24), gib(80)] {
            let live = std::cell::Cell::new(0u64);
            let make = |size: u64| {
                (live.get() + size <= n).then(|| {
                    live.set(live.get() + size);
                    Held(&live, size)
                })
            };
            let held = probe_with(256 << 20, gib(1024), make);
            assert_eq!(held, n, "held up to the refusal");
            assert_eq!(live.get(), 0, "all freed");
            let budget = of_probe(held);
            assert!(budget <= n - n / 8 && budget >= n / 2, "{n}: {budget}");
            if n >= gib(24) {
                assert!(
                    budget > gib(18),
                    "a large device is budgeted near its size, not a fixed cap: {budget}"
                );
            }
            // The machine's memory bounds it.
            assert_eq!(probe_with(256 << 20, gib(6), |_| Some(())), gib(6));
        }
    }

    /// A buffer of the fake device: gives its bytes back when dropped.
    struct Held<'a>(&'a std::cell::Cell<u64>, u64);

    impl Drop for Held<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() - self.1);
        }
    }

    /// The probe on this node's GPU: what it holds, what a second runner process's device costs
    /// it (the measure behind [`RUNNER_KEEP`]), and its time. Run by hand on a GPU machine.
    #[test]
    #[ignore = "needs a GPU; measures"]
    fn probe_on_this_gpu() {
        let Ok(a) = Runner::open(&GpuSetting::Auto) else { return };
        let ceiling = 1 << 40;
        let t = std::time::Instant::now();
        let first = probe(&a, ceiling);
        let spent = t.elapsed();
        let again = probe(&a, ceiling);
        let second = Runner::open(&GpuSetting::Auto).ok();
        let with_second = probe(&a, ceiling);
        eprintln!(
            "device {}: held {first} B in {spent:?}; again {again} B; with a second device open {with_second} B \
             ({} B less); budget {} B ({:.2} GiB)",
            a.info().line(),
            first.saturating_sub(with_second),
            of_probe(first),
            of_probe(first) as f64 / f64::from(1u32 << 30)
        );
        drop(second);
        assert_eq!(first, again, "the probe frees what it held");
    }
}
