//! The check of the GPU variant of `c2.features.sift` against the CPU kernel (plans/speed.md
//! §S3 "Check, self-test, report", §S4 "C2 features"): the row of the check table, and the
//! comparison of two feature sets that it and the tier-1 tests use.
//!
//! The check is tolerant: the refinement is f64 on the CPU and f32 on the GPU, a blur sum can
//! differ in the last bits (a fused multiply-add), and with contrast 0 a near-tie in the
//! extremum test, the edge test or the limit can fall the other way. The bars, fixed before any
//! comparison (plans/plan.md §8.7), from the error budget of the method:
//!
//! | Measure | Bar |
//! | --- | --- |
//! | CPU key points with a GPU key point at the same place, scale and orientation (within [`SAME_PLACE`] px, [`SAME_SCALE`] of σ, [`SAME_ANGLE`] rad), and the other way | ≥ 99 % |
//! | Of those pairs: position within [`POSITION`] px, σ within [`SCALE`] of σ, orientation within [`ANGLE`] rad | ≥ 99 % |
//! | Of their descriptor bytes: within [`BYTE`] of 255 | ≥ 99 % |
//!
//! Position and σ differ by the refinement's f32 rounding, a few 10⁻⁶ of an octave pixel, and an
//! orientation by the arctangent's few ulp: the bars leave two orders of magnitude for a blur
//! sum in another order. A descriptor byte is round(512 √v): a relative change of 10⁻⁴ in v moves
//! it by at most one step near the top of its range, so 2 holds for the bytes of key points
//! whose differences are inside the bars. Every measure is a share with the same bound, so the
//! row is a tolerant decision row with `max_share` 0.01: each output is a list of decisions
//! (1 = outside its bar), the CPU side all zero.

use std::sync::atomic::AtomicBool;

use parallaxcraft_artifact::matches::FeatureSet;
use parallaxcraft_gpu::check::{Decisions, KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::error::GpuError;
use parallaxcraft_gpu::runner::Runner;
use parallaxcraft_image::mask::ValidMask;
use parallaxcraft_image::{DecodedImage, Samples};
use parallaxcraft_types::ContentHash;

use crate::{DetectionSize, FeatureError, FeatureLimit, Options, extract_gpu, extract_with, sift};

/// Two key points are at the same place within this distance (full-image pixels) ...
pub const SAME_PLACE: f32 = 0.5;
/// ... and the same scale within this share of σ ...
pub const SAME_SCALE: f32 = 0.05;
/// ... and the same orientation within this angle (radians).
pub const SAME_ANGLE: f32 = 0.1;
/// The bars of a shared pair: position (full-image pixels), σ (share), orientation (radians).
pub const POSITION: f32 = 0.05;
pub const SCALE: f32 = 0.01;
pub const ANGLE: f32 = 0.01;
/// The bar of a descriptor byte.
pub const BYTE: u8 = 2;
/// The share of each measure that may be outside its bar.
pub const MAX_SHARE: f64 = 0.01;

/// The comparison of a GPU feature set with the CPU feature set of the same image.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Comparison {
    pub cpu_points: usize,
    pub gpu_points: usize,
    /// For each CPU key point, the GPU key point paired with it.
    pub pairs: Vec<Option<usize>>,
    /// GPU key points with no CPU key point.
    pub gpu_unpaired: usize,
    /// Pairs outside a bar of position, σ or orientation.
    pub outside: usize,
    /// The largest position (px), σ (share) and orientation (rad) differences of the pairs.
    pub max_position: f32,
    pub max_scale: f32,
    pub max_angle: f32,
    /// Descriptor bytes compared, outside the bar, and the largest byte difference.
    pub bytes: usize,
    pub bytes_outside: usize,
    pub max_byte: u8,
}

fn angle_difference(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % std::f32::consts::TAU;
    d.min(std::f32::consts::TAU - d)
}

impl Comparison {
    /// Pairs each CPU key point with the nearest unpaired GPU key point at the same place, scale
    /// and orientation, in CPU order.
    pub fn of(cpu: &FeatureSet, gpu: &FeatureSet) -> Self {
        use std::collections::HashMap;
        let cell = |x: f32, y: f32| ((x / SAME_PLACE).floor() as i64, (y / SAME_PLACE).floor() as i64);
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (i, k) in gpu.keypoints.iter().enumerate() {
            grid.entry(cell(k.x, k.y)).or_default().push(i);
        }
        let mut used = vec![false; gpu.keypoints.len()];
        let mut c = Comparison {
            cpu_points: cpu.keypoints.len(),
            gpu_points: gpu.keypoints.len(),
            ..Self::default()
        };
        for (ci, k) in cpu.keypoints.iter().enumerate() {
            let (cx, cy) = cell(k.x, k.y);
            let mut best: Option<(f32, usize)> = None;
            for gx in cx - 1..=cx + 1 {
                for gy in cy - 1..=cy + 1 {
                    for &g in grid.get(&(gx, gy)).map_or(&[][..], Vec::as_slice) {
                        let q = &gpu.keypoints[g];
                        let d = (q.x - k.x).hypot(q.y - k.y);
                        let same = !used[g]
                            && d <= SAME_PLACE
                            && (q.sigma - k.sigma).abs() <= SAME_SCALE * k.sigma
                            && angle_difference(q.orientation, k.orientation) <= SAME_ANGLE;
                        if same && best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, g));
                        }
                    }
                }
            }
            c.pairs.push(best.map(|(_, g)| g));
            let Some((d, g)) = best else { continue };
            used[g] = true;
            let q = &gpu.keypoints[g];
            let (ds, da) =
                ((q.sigma - k.sigma).abs() / k.sigma, angle_difference(q.orientation, k.orientation));
            c.max_position = c.max_position.max(d);
            c.max_scale = c.max_scale.max(ds);
            c.max_angle = c.max_angle.max(da);
            c.outside += usize::from(d > POSITION || ds > SCALE || da > ANGLE);
            for (a, b) in cpu.descriptors[ci].iter().zip(&gpu.descriptors[g]) {
                let diff = a.abs_diff(*b);
                c.bytes += 1;
                c.bytes_outside += usize::from(diff > BYTE);
                c.max_byte = c.max_byte.max(diff);
            }
        }
        c.gpu_unpaired = used.iter().filter(|u| !**u).count();
        c
    }

    /// The pairs found.
    pub fn paired(&self) -> usize {
        self.pairs.iter().flatten().count()
    }

    /// Whether every measure is inside its bar for at least 1 − [`MAX_SHARE`] of its items.
    pub fn passed(&self) -> bool {
        let within = |bad: usize, of: usize| bad as f64 <= MAX_SHARE * of as f64;
        within(self.cpu_points - self.paired(), self.cpu_points)
            && within(self.gpu_unpaired, self.gpu_points)
            && within(self.outside, self.paired())
            && within(self.bytes_outside, self.bytes)
    }

    /// One line for a test's output or a close reason.
    pub fn line(&self) -> String {
        let share = |n: usize, of: usize| if of == 0 { 100.0 } else { 100.0 * n as f64 / of as f64 };
        format!(
            "{} cpu / {} gpu key points, {:.2} % of cpu and {:.2} % of gpu shared; of the pairs {:.2} % \
             inside the bars (max {:.2e} px, {:.2e} of sigma, {:.2e} rad); descriptor bytes {:.3} % within {} \
             (max {})",
            self.cpu_points,
            self.gpu_points,
            share(self.paired(), self.cpu_points),
            share(self.gpu_points - self.gpu_unpaired, self.gpu_points),
            share(self.paired() - self.outside, self.paired()),
            self.max_position,
            self.max_scale,
            self.max_angle,
            share(self.bytes - self.bytes_outside, self.bytes),
            BYTE,
            self.max_byte,
        )
    }

    /// The decisions of the check row: each list holds one decision per item, 1 when it is
    /// outside its bar; the CPU side is all zero.
    pub fn outputs(&self) -> Vec<Output> {
        let decisions = |name: &'static str, gpu: Vec<u32>| Output {
            name,
            values: Values::Decision { cpu: vec![0; gpu.len()], gpu },
            valid: None,
        };
        let paired: Vec<u32> = self.pairs.iter().map(|p| u32::from(p.is_none())).collect();
        let mut gpu_side = vec![0u32; self.gpu_points];
        gpu_side.iter_mut().take(self.gpu_unpaired).for_each(|v| *v = 1);
        let mut inside = vec![0u32; self.paired()];
        inside.iter_mut().take(self.outside).for_each(|v| *v = 1);
        let mut bytes = vec![0u32; self.bytes];
        bytes.iter_mut().take(self.bytes_outside).for_each(|v| *v = 1);
        vec![
            decisions("cpu key points without a gpu key point", paired),
            decisions("gpu key points without a cpu key point", gpu_side),
            decisions("pairs outside the bars", inside),
            decisions("descriptor bytes outside the bar", bytes),
        ]
    }
}

/// A synthetic photo for the check: a smooth gradient, Gaussian blobs of many sizes and both
/// signs, rectangles (edges and corners), and fine texture, from a fixed generator. `bands` 3
/// gives 8-bit RGB with a colour cast per band; 1 gives 16-bit grey.
pub fn synthetic(w: u32, h: u32, bands: u8, seed: u64) -> DecodedImage {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as u32) as f32 / 4_294_967_296.0 * 2.0
    };
    let (wf, hf) = (w as f32, h as f32);
    let blobs: Vec<[f32; 4]> = (0..(w * h / 150).max(12))
        .map(|_| [next() * wf, next() * hf, 1.5 + 10.0 * next() * next(), (next() - 1.0) * 90.0])
        .collect();
    let rects: Vec<[f32; 5]> = (0..6)
        .map(|_| {
            let (x, y) = (next() * wf * 0.5, next() * hf * 0.5);
            [x, y, x + 8.0 + next() * wf * 0.2, y + 8.0 + next() * hf * 0.2, (next() - 1.0) * 60.0]
        })
        .collect();
    let mut values = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f32, y as f32);
            let mut v = 110.0 + 30.0 * xf / wf - 20.0 * yf / hf;
            for b in &blobs {
                let d2 = (xf - b[0]).powi(2) + (yf - b[1]).powi(2);
                if d2 < 16.0 * b[2] * b[2] {
                    v += b[3] * (-d2 / (2.0 * b[2] * b[2])).exp();
                }
            }
            for r in &rects {
                if xf >= r[0] && xf < r[2] && yf >= r[1] && yf < r[3] {
                    v += r[4];
                }
            }
            v += (next() - 1.0) * 12.0;
            values.push(v.clamp(0.0, 255.0));
        }
    }
    let samples = if bands >= 3 {
        Samples::U8(
            values.iter().flat_map(|v| [(v * 1.05).min(255.0) as u8, *v as u8, (v * 0.9) as u8]).collect(),
        )
    } else {
        Samples::U16(values.iter().map(|v| (v * 257.0) as u16).collect())
    };
    DecodedImage { width: w, height: h, bands: if bands >= 3 { 3 } else { 1 }, samples }
}

/// A mask for the check's masked cases (sparse §5.2 row "Masks"): the outside of an ellipse (as
/// a fitted image circle), a disc and a slanted strip excluded, so mask edges cross texture,
/// blobs and the rectangles at many angles.
pub fn synthetic_mask(w: u32, h: u32) -> ValidMask {
    let (wf, hf) = (w as f32, h as f32);
    let valid = |x: u32, y: u32| {
        let (u, v) = ((x as f32 - 0.5 * wf) / (0.52 * wf), (y as f32 - 0.5 * hf) / (0.55 * hf));
        let in_ellipse = u * u + v * v <= 1.0;
        let disc = (x as f32 - 0.3 * wf).hypot(y as f32 - 0.4 * hf) < 0.12 * wf.min(hf);
        let strip = (x as f32 - 0.7 * wf + 0.3 * (y as f32 - 0.5 * hf)).abs() < 4.5;
        in_ellipse && !disc && !strip
    };
    let stride = (w as usize).div_ceil(8);
    let mut bytes = b"PXCVALID".to_vec();
    bytes.extend_from_slice(&w.to_le_bytes());
    bytes.extend_from_slice(&h.to_le_bytes());
    let mut bits = vec![0u8; stride * h as usize];
    for y in 0..h {
        for x in 0..w {
            if valid(x, y) {
                bits[y as usize * stride + x as usize / 8] |= 1 << (x % 8);
            }
        }
    }
    bytes.extend_from_slice(&bits);
    // The encoded form of a mask built here is always well formed.
    ValidMask::decode(&bytes).unwrap_or_else(|_| ValidMask::all_valid(w, h))
}

/// The check row of `c2.features.sift`'s GPU variant.
#[derive(Debug)]
pub struct Check;

/// The row, for the table (`parallaxcraft_pipeline::stages::kernel_checks`).
pub static CHECK: Check = Check;

/// The cases: (name, width, height, bands, detection size, limit, masked by [`synthetic_mask`]).
const CASES: [(&str, u32, u32, u8, DetectionSize, u64, bool); 8] = [
    ("rgb 8 bit 257 x 193, full size, all key points", 257, 193, 3, DetectionSize::Full, 0, false),
    ("rgb 8 bit 661 x 497, 1/2 (the default), limit 400", 661, 497, 3, DetectionSize::Half, 400, false),
    ("grey 16 bit 353 x 271, full size, limit 600", 353, 271, 1, DetectionSize::Full, 600, false),
    ("rgb 8 bit 181 x 137, double size, all key points", 181, 137, 3, DetectionSize::Double, 0, false),
    ("rgb 8 bit 1283 x 967, 1/4, limit 300", 1283, 967, 3, DetectionSize::Quarter, 300, false),
    ("masked rgb 8 bit 661 x 497, 1/2 (the default), limit 400", 661, 497, 3, DetectionSize::Half, 400, true),
    ("masked grey 16 bit 353 x 271, full size, all key points", 353, 271, 1, DetectionSize::Full, 0, true),
    ("masked rgb 8 bit 181 x 137, double size, all key points", 181, 137, 3, DetectionSize::Double, 0, true),
];

const NAMES: [&str; 8] =
    [CASES[0].0, CASES[1].0, CASES[2].0, CASES[3].0, CASES[4].0, CASES[5].0, CASES[6].0, CASES[7].0];

/// The CPU and GPU feature sets of one image with `options`, and the GPU pass loop's totals.
pub fn both(
    runner: &Runner,
    image: &DecodedImage,
    limit: FeatureLimit,
    size: DetectionSize,
    options: &Options<'_>,
    pass_items: u64,
) -> Result<(FeatureSet, FeatureSet, parallaxcraft_gpu::runner::PassStats), GpuError> {
    let hash = ContentHash::from_bytes([7; 32]);
    let to_gpu = |e: FeatureError| match e {
        FeatureError::Gpu(e) => e,
        FeatureError::Cancelled => GpuError::Cancelled,
        e => GpuError::Kernel(format!("{}: {e}", sift::KERNEL_ID)),
    };
    let cpu = extract_with(image, hash, hash, limit, size, options, &|| false).map_err(to_gpu)?;
    let (gpu, stats) = extract_gpu(
        runner,
        image,
        None,
        hash,
        hash,
        limit,
        size,
        options,
        pass_items,
        &AtomicBool::new(false),
    )
    .map_err(to_gpu)?;
    Ok((cpu, gpu, stats))
}

impl KernelCheck for Check {
    fn kernel(&self) -> &'static str {
        sift::KERNEL_ID
    }

    /// The row's outputs are decisions only (the bars are in [`Comparison`]); the tolerance
    /// of values does not apply.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: MAX_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "the limit is exact (min(limit, detected) key points on both paths); key points are paired at the \
         same place, scale and orientation; at most 1 % of the key points of either path unpaired, of the \
         pairs outside 0.05 px, 1 % of sigma or 0.01 rad, and of their descriptor bytes outside 2 of 255; \
         with a mask, no GPU key point on an excluded pixel and the method names the mask on both paths"
    }

    fn cases(&self) -> &'static [&'static str] {
        &NAMES
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [97, crate::gpu::PASS_ITEMS]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let (_, w, h, bands, size, limit, masked) = CASES[case.min(CASES.len() - 1)];
        let image = synthetic(w, h, bands, case as u64 + 1);
        let limit = FeatureLimit::Count(limit);
        let mask = masked.then(|| synthetic_mask(w, h));
        let options = Options { mask: mask.as_ref(), local_contrast: false };
        let (cpu, gpu, stats) = both(runner, &image, limit, size, &options, pass_items)?;
        if let Some(m) = &mask {
            let on_excluded = |s: &FeatureSet| {
                s.keypoints.iter().any(|k| {
                    !m.get(
                        crate::grey::pixel_index(k.x, w as usize) as u32,
                        crate::grey::pixel_index(k.y, h as usize) as u32,
                    )
                })
            };
            if on_excluded(&gpu) || gpu.header.method != cpu.header.method {
                return Err(GpuError::Kernel(format!(
                    "{}: a GPU key point is on an excluded pixel, or the method {:?} is not the CPU's {:?}",
                    sift::KERNEL_ID,
                    gpu.header.method,
                    cpu.header.method
                )));
            }
        }
        let n = limit.of(w, h);
        let exact = |s: &FeatureSet| {
            s.keypoints.len() as u64 == if n == 0 { s.header.detected } else { n.min(s.header.detected) }
        };
        if !exact(&cpu) || !exact(&gpu) {
            return Err(GpuError::Kernel(format!(
                "{}: the limit {n} is not exact: cpu {} of {}, gpu {} of {}",
                sift::KERNEL_ID,
                cpu.keypoints.len(),
                cpu.header.detected,
                gpu.keypoints.len(),
                gpu.header.detected
            )));
        }
        Ok(Run { outputs: Comparison::of(&cpu, &gpu).outputs(), stats })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The comparison pairs equal sets completely, and counts a moved key point, a changed
    /// scale and a changed descriptor byte against their bars.
    #[test]
    fn the_comparison_holds_its_bars() {
        let image = synthetic(193, 151, 3, 1);
        let hash = ContentHash::from_bytes([7; 32]);
        let set = crate::extract(&image, hash, hash, FeatureLimit::Count(0), DetectionSize::Full, &|| false)
            .unwrap();
        assert!(set.keypoints.len() > 30, "{}", set.keypoints.len());
        let same = Comparison::of(&set, &set);
        assert!(
            same.passed() && same.paired() == set.keypoints.len() && same.max_byte == 0,
            "{}",
            same.line()
        );
        let mut moved = set.clone();
        moved.keypoints[0].x += 0.2;
        moved.keypoints[1].sigma *= 1.02;
        moved.descriptors[2][5] = moved.descriptors[2][5].wrapping_add(9);
        let c = Comparison::of(&set, &moved);
        assert_eq!((c.paired(), c.outside, c.bytes_outside), (set.keypoints.len(), 2, 1), "{}", c.line());
        moved.keypoints[3].x += 3.0;
        let c = Comparison::of(&set, &moved);
        assert_eq!((c.cpu_points - c.paired(), c.gpu_unpaired), (1, 1), "{}", c.line());
    }
}
