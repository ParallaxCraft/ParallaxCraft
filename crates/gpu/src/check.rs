//! The check of a GPU kernel against its CPU kernel (plans/speed.md §S3 "Check, self-test,
//! report", §S7; plans/fv/platform.md §3.6 "Self-test" and the test
//! `gpu_kernels_match_cpu_reference`; plans/plan.md §8.7 "Threshold before result").
//!
//! A kernel package adds one row to the check table: a [`KernelCheck`] (its CPU function, its
//! GPU function, its cases, its tolerance and invariants, two pass sizes) listed in
//! `parallaxcraft_pipeline::stages::kernel_checks`. The same rows give the self-test of a node
//! ([`self_test`]) and the tier-1 check on a real GPU ([`check_row`]).

use std::collections::BTreeSet;
use std::fmt;
use std::time::{Duration, Instant};

use crate::device::AdapterInfo;
use crate::error::GpuError;
use crate::runner::{PassStats, Runner};

/// How close a GPU value must be to its CPU value: from the error budget of the method, fixed
/// before the comparison runs. A value is inside when it is within `abs` or within `ulps` units
/// in the last place of the CPU value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance {
    pub abs: f32,
    pub ulps: u32,
}

/// The values of one output, from both paths. Integer outputs compare exactly; decisions
/// compare by the row's [`Decisions`].
#[derive(Clone, Debug, PartialEq)]
pub enum Values {
    F32 {
        cpu: Vec<f32>,
        gpu: Vec<f32>,
    },
    U32 {
        cpu: Vec<u32>,
        gpu: Vec<u32>,
    },
    /// Decisions against a bound (inlier or not, a hit, inside a raster; a class number).
    Decision {
        cpu: Vec<u32>,
        gpu: Vec<u32>,
    },
    /// A statistic that the row computes over the two paths (a share of values more than a
    /// stated band apart, a median difference), with its bar from the error budget: inside when
    /// `value <= bar`. For a tolerant kernel whose band is a share or a median, not a bound on
    /// every value.
    Measure {
        value: f64,
        bar: f64,
    },
    /// GPU bytes that the row's measures compare: only the check of the two pass sizes reads
    /// them (the same bytes for both).
    GpuBytes(Vec<u32>),
}

/// The form of a kernel whose output is a decision against a bound (plans/speed.md §S3, the
/// form of every kernel, rule 7): the row says which.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decisions {
    /// A guard band with CPU confirmation: the kernel decides the clear items, the CPU kernel
    /// the close ones in `f64`; every decision equals the CPU path.
    GuardBand,
    /// Decided in `f32`: at most `max_share` of the decisions of an output may differ from the
    /// CPU path (the band of the values is the row's tolerance).
    Tolerant { max_share: f64 },
}

/// One output of a case.
#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    pub name: &'static str,
    pub values: Values,
    /// The validity of each value on the CPU and on the GPU; `None`: every value is valid. The
    /// validity must be equal; only values valid on both sides are compared.
    pub valid: Option<(Vec<bool>, Vec<bool>)>,
}

/// What one run of a case gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub outputs: Vec<Output>,
    /// The GPU pass loop of the run.
    pub stats: PassStats,
}

/// A row of the check table: one GPU variant of a kernel against its CPU kernel.
pub trait KernelCheck: Sync + fmt::Debug {
    /// The kernel id of the registry.
    fn kernel(&self) -> &'static str;
    /// The GPU variant that the row checks.
    fn variant(&self) -> &'static str {
        "gpu"
    }
    /// The tolerance, stated before any comparison.
    fn tolerance(&self) -> Tolerance;
    /// How its [`Values::Decision`] outputs compare. The default, a guard band, is exact.
    fn decisions(&self) -> Decisions {
        Decisions::GuardBand
    }
    /// The invariants that the comparison holds besides the tolerance, in words.
    fn invariants(&self) -> &'static str;
    /// The cases: the small inputs of the stage tests, an odd size, a border, an invalid region.
    fn cases(&self) -> &'static [&'static str];
    /// The case of the self-test at node start: small, with its border and validity cases.
    fn self_test_case(&self) -> usize {
        0
    }
    /// Two pass sizes, in the kernel's items. The pass size is scheduling only: the GPU result
    /// must be the same bytes for both.
    fn pass_sizes(&self) -> [u64; 2];
    /// Runs case `case` on the CPU and on the GPU, the GPU in passes of `pass_items`.
    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError>;
}

/// The comparison of the outputs of one run with the tolerance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Difference {
    /// Values compared (valid on both sides).
    pub values: u64,
    /// The largest absolute difference.
    pub max_abs: f64,
    /// The largest difference in units in the last place.
    pub max_ulps: u64,
    /// Values outside the tolerance (an integer that differs; a NaN).
    pub outside: u64,
    /// Values whose validity differs.
    pub validity: u64,
    /// Decisions that differ (within the row's share for a tolerant row; else also counted
    /// in `outside`).
    pub decisions: u64,
    /// An output whose length or kind differs between the paths.
    pub shape: bool,
    /// The measures ([`Values::Measure`]) by output name: the value and the bar.
    pub measures: Vec<(&'static str, f64, f64)>,
}

impl Difference {
    pub fn passed(&self) -> bool {
        !self.shape && self.outside == 0 && self.validity == 0
    }

    fn worst(self, other: &Difference) -> Difference {
        Difference {
            values: self.values.max(other.values),
            max_abs: self.max_abs.max(other.max_abs),
            max_ulps: self.max_ulps.max(other.max_ulps),
            outside: self.outside.max(other.outside),
            validity: self.validity.max(other.validity),
            decisions: self.decisions.max(other.decisions),
            shape: self.shape || other.shape,
            measures: {
                // The larger value of each measure (a NaN stays).
                let mut m = self.measures;
                for &(name, value, bar) in &other.measures {
                    match m.iter_mut().find(|(n, ..)| *n == name) {
                        Some(mine) if mine.1.is_nan() || mine.1 >= value => {}
                        Some(mine) => *mine = (name, value, bar),
                        None => m.push((name, value, bar)),
                    }
                }
                m
            },
        }
    }
}

/// The distance of two finite floats in units in the last place.
fn ulps(a: f32, b: f32) -> u64 {
    let ordered = |x: f32| -> i64 {
        let bits = i64::from(x.to_bits());
        if bits & 0x8000_0000 != 0 { -(bits & 0x7fff_ffff) } else { bits }
    };
    ordered(a).abs_diff(ordered(b))
}

/// Compares the CPU and GPU values of `outputs` with `tol` and the decision form `form`.
pub fn compare(outputs: &[Output], tol: Tolerance, form: Decisions) -> Difference {
    let mut d = Difference::default();
    for o in outputs {
        let n = match &o.values {
            Values::F32 { cpu, gpu } => (cpu.len() == gpu.len()).then_some(cpu.len()),
            Values::U32 { cpu, gpu } | Values::Decision { cpu, gpu } => {
                (cpu.len() == gpu.len()).then_some(cpu.len())
            }
            Values::Measure { value, bar } => {
                d.measures.push((o.name, *value, *bar));
                // A NaN is outside.
                if value.is_nan() || value > bar {
                    d.outside += 1;
                }
                continue;
            }
            Values::GpuBytes(_) => continue,
        };
        let Some(n) = n else {
            d.shape = true;
            continue;
        };
        let valid = |i: usize| -> (bool, bool) {
            match &o.valid {
                None => (true, true),
                Some((c, g)) => (c.get(i).copied().unwrap_or(false), g.get(i).copied().unwrap_or(false)),
            }
        };
        if o.valid.as_ref().is_some_and(|(c, g)| c.len() != n || g.len() != n) {
            d.shape = true;
            continue;
        }
        let (mut decided, mut differ) = (0u64, 0u64);
        for i in 0..n {
            let (vc, vg) = valid(i);
            if vc != vg {
                d.validity += 1;
                continue;
            }
            if !vc {
                continue;
            }
            d.values += 1;
            match &o.values {
                Values::F32 { cpu, gpu } => {
                    let (a, b) = (cpu[i], gpu[i]);
                    if !a.is_finite() || !b.is_finite() {
                        d.outside += 1;
                        continue;
                    }
                    let abs = (f64::from(a) - f64::from(b)).abs();
                    let u = ulps(a, b);
                    d.max_abs = d.max_abs.max(abs);
                    d.max_ulps = d.max_ulps.max(u);
                    if abs > f64::from(tol.abs) && u > u64::from(tol.ulps) {
                        d.outside += 1;
                    }
                }
                Values::U32 { cpu, gpu } => {
                    if cpu[i] != gpu[i] {
                        d.outside += 1;
                        d.max_abs = d.max_abs.max(f64::from(cpu[i].abs_diff(gpu[i])));
                    }
                }
                Values::Decision { cpu, gpu } => {
                    decided += 1;
                    differ += u64::from(cpu[i] != gpu[i]);
                }
                Values::Measure { .. } | Values::GpuBytes(_) => {}
            }
        }
        d.decisions += differ;
        let allowed = match form {
            Decisions::GuardBand => 0.0,
            Decisions::Tolerant { max_share } => max_share,
        };
        if differ > 0 && differ as f64 > allowed * decided as f64 {
            d.outside += differ;
        }
    }
    d
}

/// Whether the GPU outputs of two runs are the same bytes and the same validity.
fn same_gpu_bytes(a: &[Output], b: &[Output]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            let values = match (&x.values, &y.values) {
                (Values::F32 { gpu: p, .. }, Values::F32 { gpu: q, .. }) => {
                    p.len() == q.len() && p.iter().zip(q).all(|(u, v)| u.to_bits() == v.to_bits())
                }
                (Values::U32 { gpu: p, .. }, Values::U32 { gpu: q, .. })
                | (Values::Decision { gpu: p, .. }, Values::Decision { gpu: q, .. })
                | (Values::GpuBytes(p), Values::GpuBytes(q)) => p == q,
                (Values::Measure { value: p, .. }, Values::Measure { value: q, .. }) => {
                    p.to_bits() == q.to_bits()
                }
                _ => false,
            };
            values && x.valid.as_ref().map(|v| &v.1) == y.valid.as_ref().map(|v| &v.1)
        })
}

/// The result of one case of a row, over its two pass sizes.
#[derive(Clone, Debug, PartialEq)]
pub struct CaseResult {
    pub kernel: &'static str,
    pub variant: &'static str,
    pub case: &'static str,
    pub tolerance: Tolerance,
    pub decisions: Decisions,
    pub pass_sizes: [u64; 2],
    /// The worse comparison of the two pass sizes.
    pub difference: Difference,
    /// The GPU gave the same bytes for both pass sizes.
    pub same_for_pass_sizes: bool,
    pub passes: [u32; 2],
    /// The wall time of each run (CPU and GPU path, transfers included).
    pub time: [Duration; 2],
    /// The GPU time of each pass loop (first submission to last finished pass).
    pub gpu_time: [Duration; 2],
    /// The error that stopped a run.
    pub error: Option<String>,
}

impl CaseResult {
    pub fn passed(&self) -> bool {
        self.error.is_none() && self.difference.passed() && self.same_for_pass_sizes
    }

    /// One line for `doctor`, a close reason, or a test's output.
    pub fn line(&self) -> String {
        let verdict = if self.passed() { "pass" } else { "FAIL" };
        let measures = if self.difference.measures.is_empty() {
            String::new()
        } else {
            let each: Vec<String> = self
                .difference
                .measures
                .iter()
                .map(|(name, value, bar)| format!("{name} {value:.3e} (bar {bar:.0e})"))
                .collect();
            format!("measures: {}; ", each.join(", "))
        };
        match &self.error {
            Some(e) => format!("{} {} [{}]: {verdict}: {e}", self.kernel, self.variant, self.case),
            None => format!(
                "{} {} [{}]: {verdict}: {} values, max |d| {:.3e}, max {} ulp (tolerance {:.3e} or {} ulp), \
                 {} outside, {} validity, {} decisions differ ({:?}), {measures}\
                 pass sizes {:?} same bytes {}, passes {:?}, gpu {:?}",
                self.kernel,
                self.variant,
                self.case,
                self.difference.values,
                self.difference.max_abs,
                self.difference.max_ulps,
                self.tolerance.abs,
                self.tolerance.ulps,
                self.difference.outside,
                self.difference.validity,
                self.difference.decisions,
                self.decisions,
                self.pass_sizes,
                self.same_for_pass_sizes,
                self.passes,
                self.gpu_time,
            ),
        }
    }
}

/// Runs case `case` of `row` with both pass sizes and compares.
pub fn check_case(row: &dyn KernelCheck, runner: &Runner, case: usize) -> CaseResult {
    let tolerance = row.tolerance();
    let decisions = row.decisions();
    let pass_sizes = row.pass_sizes();
    let name = row.cases().get(case).copied().unwrap_or("?");
    let mut result = CaseResult {
        kernel: row.kernel(),
        variant: row.variant(),
        case: name,
        tolerance,
        decisions,
        pass_sizes,
        difference: Difference::default(),
        same_for_pass_sizes: false,
        passes: [0; 2],
        time: [Duration::ZERO; 2],
        gpu_time: [Duration::ZERO; 2],
        error: None,
    };
    let mut runs = Vec::new();
    for (k, &size) in pass_sizes.iter().enumerate() {
        let start = Instant::now();
        match row.run(runner, case, size) {
            Ok(run) => {
                result.time[k] = start.elapsed();
                result.passes[k] = run.stats.passes;
                result.gpu_time[k] = run.stats.gpu_time();
                let d = compare(&run.outputs, tolerance, decisions);
                result.difference = std::mem::take(&mut result.difference).worst(&d);
                runs.push(run);
            }
            Err(e) => {
                result.error = Some(e.to_string());
                return result;
            }
        }
    }
    result.same_for_pass_sizes = matches!(runs.as_slice(), [a, b] if same_gpu_bytes(&a.outputs, &b.outputs));
    result
}

/// Every case of `row`: the tier-1 check on a real GPU (`gpu_kernels_match_cpu_reference`).
pub fn check_row(row: &dyn KernelCheck, runner: &Runner) -> Vec<CaseResult> {
    (0..row.cases().len()).map(|case| check_case(row, runner, case)).collect()
}

/// One concurrency case of a row (plans/fv/jobs.md §4.7 "GPU slots"; plans/plan.md §4.3
/// "Execution profile"): a case run twice at the same time, with the result of each run.
#[derive(Clone, Debug, PartialEq)]
pub struct SideBySide {
    pub kernel: &'static str,
    pub case: &'static str,
    /// The mode: `one runner` (two items in flight in one task, or two leases in one runner
    /// process) or `two runners` (two runner processes on one device).
    pub mode: &'static str,
    /// The worst difference of the two runs to the CPU path.
    pub difference: Difference,
    /// Each run gave the GPU bytes of the same case run alone: the mode changed scheduling and
    /// transfers, never the arithmetic, the reduction order or the tile plan.
    pub same_as_alone: bool,
    pub error: Option<String>,
}

impl SideBySide {
    pub fn passed(&self) -> bool {
        self.error.is_none() && self.difference.passed() && self.same_as_alone
    }

    pub fn line(&self) -> String {
        let verdict = if self.passed() { "pass" } else { "FAIL" };
        match &self.error {
            Some(e) => format!("{}/{} side by side, {}: {verdict}: {e}", self.kernel, self.case, self.mode),
            None => format!(
                "{}/{} side by side, {}: {verdict}: worst {:?}, same bytes as alone: {}",
                self.kernel, self.case, self.mode, self.difference, self.same_as_alone
            ),
        }
    }
}

/// Case `case` of `row` run alone on `runners[0]`, then twice at the same time, one run on each
/// of `runners` (the same runner twice: two streams of one runner process): each run is compared
/// with the CPU path, and its GPU bytes with those of the run alone. A concurrency mode becomes
/// a default only after its cases pass (plans/fv/jobs.md §4.7 "Decision rule"). On the noop
/// device only the error matters (the dispatch and the interface).
pub fn check_side_by_side(row: &dyn KernelCheck, runners: [&Runner; 2], case: usize) -> SideBySide {
    let size = row.pass_sizes()[0];
    let mut out = SideBySide {
        kernel: row.kernel(),
        case: row.cases().get(case).copied().unwrap_or("?"),
        mode: if std::ptr::eq(runners[0], runners[1]) { "one runner" } else { "two runners" },
        difference: Difference::default(),
        same_as_alone: false,
        error: None,
    };
    let alone = match row.run(runners[0], case, size) {
        Ok(run) => run,
        Err(e) => {
            out.error = Some(format!("alone: {e}"));
            return out;
        }
    };
    let runs = std::thread::scope(|s| {
        let both = runners.map(|r| s.spawn(move || row.run(r, case, size)));
        both.map(|h| h.join().unwrap_or_else(|_| Err(GpuError::Kernel("the run panicked".into()))))
    });
    out.same_as_alone = true;
    for run in runs {
        match run {
            Ok(run) => {
                let d = compare(&run.outputs, row.tolerance(), row.decisions());
                out.difference = std::mem::take(&mut out.difference).worst(&d);
                out.same_as_alone &= same_gpu_bytes(&alone.outputs, &run.outputs);
            }
            Err(e) => {
                out.error = Some(e.to_string());
                out.same_as_alone = false;
            }
        }
    }
    out
}

/// The self-test of a node: each row's self-test case on the chosen device, and the cold and
/// warm start of the runner.
#[derive(Clone, Debug, PartialEq)]
pub struct SelfTest {
    pub device: AdapterInfo,
    /// Opening the device plus the first run of the first row (its pipelines compile).
    pub cold_start: Duration,
    /// The same run again, with the pipelines warm.
    pub warm_start: Duration,
    pub results: Vec<CaseResult>,
}

impl SelfTest {
    /// The `kernel/variant` names that passed: the GPU variants this node offers.
    pub fn available(&self) -> BTreeSet<String> {
        let failed: BTreeSet<String> = self
            .results
            .iter()
            .filter(|r| !r.passed())
            .map(|r| format!("{}/{}", r.kernel, r.variant))
            .collect();
        self.results
            .iter()
            .map(|r| format!("{}/{}", r.kernel, r.variant))
            .filter(|k| !failed.contains(k))
            .collect()
    }
}

/// Runs the self-test of `rows` on `runner`.
pub fn self_test(rows: &[&dyn KernelCheck], runner: &Runner) -> SelfTest {
    let mut cold_start = runner.open_time();
    let mut warm_start = Duration::ZERO;
    if let Some(first) = rows.first() {
        let size = first.pass_sizes()[0];
        let start = Instant::now();
        let cold = first.run(runner, first.self_test_case(), size);
        cold_start += start.elapsed();
        let start = Instant::now();
        let warm = first.run(runner, first.self_test_case(), size);
        if cold.is_ok() && warm.is_ok() {
            warm_start = start.elapsed();
        }
    }
    let results = rows.iter().map(|row| check_case(*row, runner, row.self_test_case())).collect();
    SelfTest { device: runner.info().clone(), cold_start, warm_start, results }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_output(cpu: Vec<f32>, gpu: Vec<f32>, valid: Option<(Vec<bool>, Vec<bool>)>) -> Output {
        Output { name: "v", values: Values::F32 { cpu, gpu }, valid }
    }

    /// The tolerance takes either bound; a validity difference, a NaN, or a length difference
    /// fails whatever the values; an invalid value on both sides is not compared.
    #[test]
    fn the_comparison_holds_the_tolerance_and_the_validity() {
        let tol = Tolerance { abs: 1e-3, ulps: 1 };
        let exact = Decisions::GuardBand;
        let by_abs = f32_output(vec![1.0, 3.0], vec![1.0005, 3.0], None);
        let by_ulps = f32_output(vec![1e6], vec![1e6 + 0.0625], None);
        let d = compare(&[by_abs, by_ulps], tol, exact);
        assert!(d.passed(), "{d:?}");
        assert_eq!(d.values, 3);
        let far = f32_output(vec![1.0], vec![1.01], None);
        assert_eq!(compare(&[far], tol, exact).outside, 1);
        let masked = f32_output(vec![1.0, 7.0], vec![9.0, 7.0], Some((vec![false, true], vec![false, true])));
        assert!(compare(&[masked], tol, exact).passed());
        let validity =
            f32_output(vec![1.0, 7.0], vec![1.0, 7.0], Some((vec![true, true], vec![true, false])));
        assert_eq!(compare(&[validity], tol, exact).validity, 1);
        let nan = f32_output(vec![f32::NAN], vec![f32::NAN], None);
        assert!(!compare(&[nan], tol, exact).passed());
        let short = f32_output(vec![1.0, 2.0], vec![1.0], None);
        assert!(compare(&[short], tol, exact).shape);
        let ints =
            Output { name: "i", values: Values::U32 { cpu: vec![3, 4], gpu: vec![3, 5] }, valid: None };
        assert_eq!(compare(&[ints], tol, exact).outside, 1);
    }

    /// Rule 7 of the kernel form: a guard-band row allows no differing decision; a tolerant
    /// row allows its stated share and no more.
    #[test]
    fn decisions_differ_only_within_the_stated_share() {
        let tol = Tolerance { abs: 0.0, ulps: 0 };
        let one_in_ten = || {
            let cpu = vec![1; 10];
            let mut gpu = cpu.clone();
            gpu[3] = 0;
            Output { name: "inlier", values: Values::Decision { cpu, gpu }, valid: None }
        };
        let d = compare(&[one_in_ten()], tol, Decisions::GuardBand);
        assert!(!d.passed() && d.decisions == 1, "{d:?}");
        assert!(compare(&[one_in_ten()], tol, Decisions::Tolerant { max_share: 0.1 }).passed());
        assert!(!compare(&[one_in_ten()], tol, Decisions::Tolerant { max_share: 0.05 }).passed());
    }

    /// A measure is inside at its bar and outside above it or when it is NaN; GPU bytes take
    /// part only in the comparison of the two pass sizes.
    #[test]
    fn measures_hold_their_bar_and_gpu_bytes_only_the_pass_sizes() {
        let tol = Tolerance { abs: 0.0, ulps: 0 };
        let m = |value: f64| Output { name: "m", values: Values::Measure { value, bar: 0.01 }, valid: None };
        let bytes = |b: Vec<u32>| Output { name: "b", values: Values::GpuBytes(b), valid: None };
        let d = compare(&[m(0.01), bytes(vec![1, 2])], tol, Decisions::GuardBand);
        assert!(d.passed() && d.measures == [("m", 0.01, 0.01)] && d.values == 0, "{d:?}");
        assert!(!compare(&[m(0.011)], tol, Decisions::GuardBand).passed());
        assert!(!compare(&[m(f64::NAN)], tol, Decisions::GuardBand).passed());
        assert!(same_gpu_bytes(&[bytes(vec![1, 2])], &[bytes(vec![1, 2])]));
        assert!(!same_gpu_bytes(&[bytes(vec![1, 2])], &[bytes(vec![1, 3])]));
    }
}
