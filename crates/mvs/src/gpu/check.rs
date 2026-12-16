//! The check rows of the C5 kernels (plans/speed.md §S3 "Check, self-test, report"; §S4 "C5
//! depth maps"): each runs its cases on the CPU kernel and on the GPU and compares.
//!
//! **The band of pass A** (kernels 1 and 2; from the error budget of `f32` in the method). The
//! sweep decides by comparisons of costs: where two hypotheses are within the rounding of `f32`
//! (about 1e-6 of a cost), the GPU may take the other one, and the refinement then ends up to a
//! bracket step elsewhere. So the band is on shares and medians, not on every pixel. Validity is
//! equal outside the cost margin, and that is held for each kernel on its own inputs: the fit of
//! kernel 2 reads the swept depths of its 5 × 5 window, so one swept depth that a tie moved can
//! change the fit of the pixels around it, and the validity end to end differs more than either
//! kernel's (first measured on the synthetic cases: 1.7 % of a 32 × 24 view with cameras inside
//! the volume, every such pixel one whose fit was decided differently).
//!
//! - **Kernel 1**, the CPU sweep against the GPU's: the swept validity differs on at most 1 % of
//!   the pixels in view; at most 1 % of the pixels swept on both lie more than one hypothesis step
//!   apart (half the spacing of the neighbouring hypotheses at the swept depth:
//!   [`super::SweepExtra`]); the median relative difference of the swept depths is at most 1e-5.
//! - **Kernel 2**, the CPU's second pass run on the GPU's swept depths against the GPU's map: the
//!   validity differs on at most 1 % of the pixels in view (a final cost on the support bounds);
//!   the median relative depth difference is at most 1e-5, the median normal difference at most
//!   0.5°; the inlier sets differ on at most 5 % of the pixels valid on both (an inlier is a cost
//!   at most the absolute bound: a decision against a bound, in `f32`).
//! - **End to end**, the CPU map against the GPU map: at most 1 % of the pixels valid on both more
//!   than one hypothesis step apart, the medians and the inlier share as for kernel 2, and the
//!   validity differs on at most 3 % of the pixels in view.
//!
//! **The band of the evidence** (kernel 3): its decisions (support, contradiction, angle per
//! neighbour) differ on at most 1 % of the samples; the vote, islands and levels after it are the
//! CPU's own code.
//!
//! **The band of the sum vote** ([`super::vote`]; tolerant: its ballots, the mean depth and the
//! keep bound are decided in `f32`). Over the pixels of all levels of the pass A map: the kept
//! state differs on at most 1 %; over those kept on both, the confidence (one plus the supporting
//! neighbours) differs on at most 1 %, the median relative depth difference is at most 1e-5 (the
//! rounding of `f32` in the mean, about 1e-7, with a margin), and at most 1 % lie more than 1e-4
//! of their depth apart (a mean over another set of supporters: one ballot on the other side of
//! its tolerance moves it by up to the tolerance).

use std::sync::atomic::AtomicBool;

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{DepthEstimate, decode_normal};
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::check::{Decisions, KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::Runner;

use super::propagate::{PROPAGATE_KERNEL, PackedView};
use super::vote::{ByImage, VOTE_KERNEL, VoteMaps, level_votes, votes_by_image};
use super::{FILTER_KERNEL, Passes, SWEEP_KERNEL, SweepExtra, pass_a_with};
use crate::filter::{SampleMap, Votes, finish, votes};
use crate::params::{DepthMethod, DepthParams, DepthSize, FilterStrength, Propagation};
use crate::plan::{DepthPlan, ViewPlan, plan};
use crate::sweep::{Scorer, Slanted, pass_a_swept, slanted};
use crate::testkit::{Quad, TestCamera, TestScene, axis_box, image_id, index_of, plane_scene};
use crate::view::GreyView;

/// The bars of the band of pass A (module text).
pub const VALIDITY_SHARE: f64 = 0.01;
pub const FAR_SHARE: f64 = 0.01;
pub const MEDIAN_RELATIVE_DEPTH: f64 = 1e-5;
pub const MEDIAN_NORMAL_DEG: f64 = 0.5;
pub const INLIER_SHARE: f64 = 0.05;
/// The validity end to end (module text: the fit's window carries a moved swept depth).
pub const END_VALIDITY_SHARE: f64 = 0.03;
/// The share of evidence decisions that may differ.
pub const EVIDENCE_SHARE: f64 = 0.01;

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::INFINITY;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn measure(name: &'static str, value: f64, bar: f64) -> Output {
    Output { name, values: Values::Measure { value, bar }, valid: None }
}

/// The samples of a pass A map, from the CPU or the GPU.
struct Samples<'a> {
    depth: &'a [f32],
    normal: &'a [[i16; 2]],
    inliers: &'a [u16],
    valid: &'a [bool],
}

impl<'a> Samples<'a> {
    fn of(e: &'a DepthEstimate) -> Self {
        Self { depth: &e.depth, normal: &e.normal, inliers: &e.inliers, valid: &e.valid }
    }

    fn of_slanted(s: &'a Slanted) -> Self {
        Self { depth: &s.depth, normal: &s.normal, inliers: &s.inliers, valid: &s.valid }
    }
}

/// The differences of map `b` from map `a`: the share of the pixels in view whose validity
/// differs, then over the pixels valid on both the share more than `step` apart, the median
/// relative depth difference, the median normal difference in degrees, the share whose inlier
/// sets differ (infinite when none is valid on both).
fn differences(a: &Samples, b: &Samples, step: &[f32], in_view: f64) -> [f64; 5] {
    let n = a.valid.len().min(b.valid.len());
    let validity = (0..n).filter(|&i| a.valid[i] != b.valid[i]).count() as f64 / in_view;
    let both: Vec<usize> = (0..n).filter(|&i| a.valid[i] && b.valid[i]).collect();
    let (mut far, mut inliers) = (0usize, 0usize);
    let mut relative = Vec::with_capacity(both.len());
    let mut angles = Vec::with_capacity(both.len());
    for &i in &both {
        let (za, zb) = (f64::from(a.depth[i]), f64::from(b.depth[i]));
        far += usize::from((zb - za).abs() > step.get(i).map_or(0.0, |h| f64::from(*h)));
        relative.push((zb - za).abs() / za);
        let (u, v) = (Vector3::from(decode_normal(a.normal[i])), Vector3::from(decode_normal(b.normal[i])));
        angles.push(u.dot(&v).clamp(-1.0, 1.0).acos().to_degrees());
        inliers += usize::from(a.inliers[i] != b.inliers[i]);
    }
    let share = |k: usize| if both.is_empty() { f64::INFINITY } else { k as f64 / both.len() as f64 };
    [validity, share(far), median(relative), median(angles), share(inliers)]
}

/// The comparison of a GPU pass A with the CPU's on the same inputs (the band of the module
/// text): kernel 1 by the swept depths, kernel 2 by the CPU's second pass on the GPU's swept
/// depths (`cross`), and the maps end to end; then the GPU bytes for the check of the pass sizes.
fn compare_pass_a(
    cpu: &DepthEstimate,
    cpu_swept: &[f64],
    gpu: &DepthEstimate,
    extra: &SweepExtra,
    cross: &Slanted,
) -> Vec<Output> {
    let in_view = cpu.view_mask.iter().filter(|m| **m).count().max(1) as f64;
    // Kernel 1: the swept depths.
    let n = cpu_swept.len().min(extra.swept.len());
    let swept = |z: f64| z > 0.0;
    let validity = (0..n).filter(|&i| swept(cpu_swept[i]) != swept(f64::from(extra.swept[i]))).count();
    let both: Vec<usize> =
        (0..n).filter(|&i| swept(cpu_swept[i]) && swept(f64::from(extra.swept[i]))).collect();
    let far = both
        .iter()
        .filter(|&&i| (f64::from(extra.swept[i]) - cpu_swept[i]).abs() > f64::from(extra.half_spacing[i]))
        .count();
    let relative =
        both.iter().map(|&i| (f64::from(extra.swept[i]) - cpu_swept[i]).abs() / cpu_swept[i]).collect();
    let far = if both.is_empty() { f64::INFINITY } else { far as f64 / both.len() as f64 };
    let k2 = differences(&Samples::of_slanted(cross), &Samples::of(gpu), &extra.half_spacing, in_view);
    let end = differences(&Samples::of(cpu), &Samples::of(gpu), &extra.half_spacing, in_view);
    let mut bytes: Vec<u32> = gpu.depth.iter().map(|d| d.to_bits()).collect();
    bytes.extend(gpu.normal.iter().map(|c| u32::from(c[0] as u16) | (u32::from(c[1] as u16) << 16)));
    bytes.extend(&extra.flags);
    bytes.extend(extra.swept.iter().map(|z| z.to_bits()));
    vec![
        measure(
            "kernel 1: swept validity differs (share in view)",
            validity as f64 / in_view,
            VALIDITY_SHARE,
        ),
        measure("kernel 1: more than one step apart (share)", far, FAR_SHARE),
        measure("kernel 1: median relative depth difference", median(relative), MEDIAN_RELATIVE_DEPTH),
        measure("kernel 2: validity differs (share in view)", k2[0], VALIDITY_SHARE),
        measure("kernel 2: median relative depth difference", k2[2], MEDIAN_RELATIVE_DEPTH),
        measure("kernel 2: median normal difference (degrees)", k2[3], MEDIAN_NORMAL_DEG),
        measure("kernel 2: inlier sets differ (share)", k2[4], INLIER_SHARE),
        measure("end to end: validity differs (share in view)", end[0], END_VALIDITY_SHARE),
        measure("end to end: more than one step apart (share)", end[1], FAR_SHARE),
        measure("end to end: median relative depth difference", end[2], MEDIAN_RELATIVE_DEPTH),
        measure("end to end: median normal difference (degrees)", end[3], MEDIAN_NORMAL_DEG),
        measure("end to end: inlier sets differ (share)", end[4], INLIER_SHARE),
        Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
    ]
}

fn params() -> DepthParams {
    DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail)
}

fn kernel_error(e: impl std::fmt::Display) -> GpuError {
    GpuError::Kernel(format!("a check case cannot be built: {e}"))
}

/// A box in front of a plane: a depth edge in every view.
fn occluded(n: usize, size: (u32, u32)) -> TestScene {
    let mut scene = plane_scene(n, 1.5, 10.0, 0.0, size, f64::from(size.0));
    scene.quads.push(Quad {
        origin: Vector3::new(-2.0, -2.5, 7.0),
        u: Vector3::new(3.0, 0.0, 0.0),
        v: Vector3::new(0.0, 3.5, 0.0),
        seed: 5,
        cell: 14.0 / f64::from(size.0),
    });
    scene
}

/// Masked blocks of a case: (camera, x0, y0, x1, y1), half-open.
type Block = (usize, u32, u32, u32, u32);

/// The scene of a pass A case, its reference camera, and its masked blocks.
fn sweep_case(case: usize) -> (TestScene, usize, Vec<Block>) {
    match case {
        0 => (plane_scene(3, 3.0, 10.0, 0.4, (32, 24), 32.0), 1, Vec::new()),
        1 => {
            (plane_scene(3, 3.0, 10.0, 0.2, (37, 29), 37.0), 1, vec![(1, 9, 6, 15, 10), (0, 20, 12, 26, 18)])
        }
        2 => {
            // The cameras inside the work volume, a near oblique plane (the interval starts at 0).
            let mut scene = plane_scene(3, 0.6, 2.0, 50f64.to_radians(), (32, 24), 32.0);
            scene.volume = axis_box([-40.0, -40.0, -5.0], [40.0, 40.0, 60.0]);
            for c in &mut scene.cameras {
                *c = TestCamera::look_at(
                    c.pose.centre(),
                    c.pose.centre() + Vector3::z(),
                    -Vector3::y(),
                    c.f,
                    c.width,
                    c.height,
                );
            }
            (scene, 1, Vec::new())
        }
        _ => (occluded(5, (41, 31)), 2, vec![(2, 0, 0, 6, 5)]),
    }
}

/// The plan and the grey views of a case, with its blocks masked: at the plan's size, or at the
/// propagation's image level (`fine`: twice the map size below the photo's size).
fn views(
    scene: &TestScene,
    blocks: &[Block],
    p: &DepthParams,
    fine: bool,
) -> Result<(DepthPlan, Vec<GreyView>), GpuError> {
    let plan = plan(&scene.scene(2), p).map_err(kernel_error)?;
    let level = if fine { crate::propagate::image_level(plan.size_level) } else { plan.size_level };
    let mut greys: Vec<GreyView> = (0..scene.cameras.len())
        .map(|i| scene.grey(i, level))
        .collect::<Result<_, _>>()
        .map_err(kernel_error)?;
    for &(c, x0, y0, x1, y1) in blocks {
        let g = &mut greys[c];
        let w = g.view.width;
        for y in y0..y1.min(g.view.height) {
            for x in x0..x1.min(w) {
                let i = (y * w + x) as usize;
                g.mask[i] = false;
                g.grey[i] = 0.0;
            }
        }
    }
    Ok((plan, greys))
}

/// The check row of pass A (kernels 1 and 2).
#[derive(Debug)]
pub struct SweepCheck;

/// The row for the table.
pub static SWEEP_CHECK: SweepCheck = SweepCheck;

impl KernelCheck for SweepCheck {
    fn kernel(&self) -> &'static str {
        SWEEP_KERNEL
    }

    /// No value is compared one by one: the band is the measures of the module text.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: VALIDITY_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "the same header and schema; validity differs on at most 1 % of the pixels in view; at most \
         1 % of the pixels valid on both more than one hypothesis step apart; median relative depth \
         difference at most 1e-5, median normal difference at most 0.5°; inlier sets differ on at \
         most 5 %; the same GPU bytes for both pass sizes"
    }

    fn cases(&self) -> &'static [&'static str] {
        &[
            "tilted plane 32 x 24, two neighbours",
            "odd 37 x 29, masked blocks in the reference and a neighbour, the border",
            "cameras inside the volume, oblique plane at 50°",
            "box in front of a plane, 41 x 31, four neighbours, a masked corner",
        ]
    }

    /// Pixels: one row per pass, and the whole view in one pass.
    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 20]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let p = params();
        let (scene, image, blocks) = sweep_case(case);
        let (plan, greys) = views(&scene, &blocks, &p, false)?;
        let vp = plan.view_of(image_id(image).image).ok_or_else(|| kernel_error("no view plan"))?;
        let neighbours: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        sweep_run(runner, &plan, vp, &greys[image], &neighbours, &p, pass_items)
    }
}

/// Pass A of one reference on the CPU and on the GPU with `pass_items` pixels a pass, compared
/// (the band of the module text): the run of the sweep row, and of the tier-1 check on photos.
pub fn sweep_run(
    runner: &Runner,
    plan: &DepthPlan,
    vp: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    p: &DepthParams,
    pass_items: u64,
) -> Result<Run, GpuError> {
    let (cpu, _, cpu_swept) =
        pass_a_swept(plan, vp, reference, neighbours, Vec::new(), p, &|| false).map_err(kernel_error)?;
    let cancel = AtomicBool::new(false);
    let (gpu, _, stats, extra) = pass_a_with(
        runner,
        plan,
        vp,
        reference,
        neighbours,
        Vec::new(),
        p,
        Passes::Pixels(pass_items),
        &cancel,
        true,
    )?;
    if gpu.header.kernel != cpu.header.kernel || gpu.header.params != cpu.header.params {
        return Err(GpuError::Kernel(format!(
            "{SWEEP_KERNEL}: the GPU map has another kernel or parameters"
        )));
    }
    // The CPU's second pass on the GPU's first: kernel 2 on the same inputs.
    let scorer = Scorer::new(reference, neighbours, p);
    let gpu_swept: Vec<f64> = extra.swept.iter().map(|z| f64::from(*z)).collect();
    let gpu_half: Vec<f64> = extra.half_spacing.iter().map(|h| f64::from(*h)).collect();
    let cross =
        slanted(&reference.view, &scorer, &gpu_swept, &gpu_half, p, &|| false).map_err(kernel_error)?;
    Ok(Run { outputs: compare_pass_a(&cpu, &cpu_swept, &gpu, &extra, &cross), stats })
}

/// The scene of an evidence case, its reference camera, and whether its maps are pass A maps
/// (else the true maps).
fn filter_case(case: usize) -> (TestScene, usize, bool) {
    match case {
        0 => (plane_scene(3, 3.0, 10.0, 0.0, (32, 24), 32.0), 1, false),
        1 => (occluded(5, (41, 31)), 2, false),
        _ => (plane_scene(3, 3.0, 10.0, 0.4, (32, 24), 32.0), 1, true),
    }
}

/// The votes of the evidence as two decision words per sample.
fn decision_words(votes: &[Votes]) -> (Vec<u32>, Vec<u32>) {
    votes
        .iter()
        .map(|v| (u32::from(v.support) | (u32::from(v.contradiction) << 16), u32::from(v.angle)))
        .unzip()
}

/// The check row of the filter's evidence (kernel 3).
#[derive(Debug)]
pub struct FilterCheck;

/// The row for the table.
pub static FILTER_CHECK: FilterCheck = FilterCheck;

impl KernelCheck for FilterCheck {
    fn kernel(&self) -> &'static str {
        FILTER_KERNEL
    }

    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: EVIDENCE_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "support, contradiction and angle per neighbour differ on at most 1 % of the samples, and so \
         do the kept samples after the CPU vote; the same validity; the same GPU bytes for both \
         pass sizes"
    }

    fn cases(&self) -> &'static [&'static str] {
        &[
            "true maps of a plane 32 x 24, two neighbours",
            "true maps of a box in front of a plane, 41 x 31, four neighbours",
            "pass A maps of a tilted plane 32 x 24",
        ]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 20]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let p = params();
        let (scene, image, swept) = filter_case(case);
        let plan = plan(&scene.scene(2), &p).map_err(kernel_error)?;
        let maps: Vec<DepthEstimate> = if swept {
            let (_, greys) = views(&scene, &[], &p, false)?;
            (0..scene.cameras.len())
                .map(|i| -> Result<DepthEstimate, GpuError> {
                    let vp = plan.view_of(image_id(i).image).ok_or_else(|| kernel_error("no view plan"))?;
                    let nb: Vec<Option<&GreyView>> =
                        vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
                    crate::sweep::pass_a(&plan, vp, &greys[i], &nb, Vec::new(), &p, &|| false)
                        .map(|(e, _)| e)
                        .map_err(kernel_error)
                })
                .collect::<Result<_, _>>()?
        } else {
            (0..scene.cameras.len())
                .map(|i| scene.truth_estimate(&plan, i, &p).ok_or_else(|| kernel_error("no true map")))
                .collect::<Result<_, _>>()?
        };
        let vp = plan.view_of(image_id(image).image).ok_or_else(|| kernel_error("no view plan"))?;
        let neighbours: Vec<Option<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n))).collect();
        filter_run(runner, &plan, vp, &maps[image], &neighbours, &p, pass_items)
    }
}

/// The evidence of one estimate against its neighbours' on the CPU and on the GPU with
/// `pass_items` samples a pass, compared, and the samples the CPU vote keeps from each: the run
/// of the evidence row, and of the tier-1 check on photos.
pub fn filter_run(
    runner: &Runner,
    plan: &DepthPlan,
    vp: &ViewPlan,
    estimate: &DepthEstimate,
    neighbours: &[Option<&DepthEstimate>],
    p: &DepthParams,
    pass_items: u64,
) -> Result<Run, GpuError> {
    let reference = SampleMap::of_estimate(estimate, p);
    let samples: Vec<Option<SampleMap>> =
        neighbours.iter().map(|n| n.map(|e| SampleMap::of_estimate(e, p))).collect();
    let cpu = votes(&reference, &samples, p);
    let cancel = AtomicBool::new(false);
    let (gpu, stats) = super::votes(runner, estimate, neighbours, p, Passes::Pixels(pass_items), &cancel)?;
    let kept = |v: &[Votes]| -> Vec<u32> {
        let (map, _) = finish(plan, vp, estimate, &reference, v, Vec::new(), p);
        map.levels[0].valid.iter().map(|k| u32::from(*k)).collect()
    };
    let (kept_cpu, kept_gpu) = (kept(&cpu), kept(&gpu));
    let ((cv, ca), (gv, ga)) = (decision_words(&cpu), decision_words(&gpu));
    let valid = || Some((estimate.valid.clone(), estimate.valid.clone()));
    let mut bytes = gv.clone();
    bytes.extend(&ga);
    Ok(Run {
        outputs: vec![
            Output {
                name: "support and contradiction",
                values: Values::Decision { cpu: cv, gpu: gv },
                valid: valid(),
            },
            Output { name: "angle", values: Values::Decision { cpu: ca, gpu: ga }, valid: valid() },
            Output { name: "kept", values: Values::Decision { cpu: kept_cpu, gpu: kept_gpu }, valid: None },
            Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
        ],
        stats,
    })
}

/// The bars of the band of pass A by propagation (module text of [`super::propagate`]): the
/// GPU agrees with the CPU reference at most as far as the CPU reference agrees with itself under
/// another seed, with a margin. Measured on the four cases of the row (pxc-i8p, RTX 4090): the
/// CPU against itself under another seed differs in validity on up to 2.7 % of the pixels, has
/// up to 24.7 % of its pixels more than 1 % apart (the cameras inside the volume, at 50°), median
/// relative depth differences up to 4.3e-3 and median normal differences up to 2.7°. The method
/// of pxc-07qz on the GPU against the CPU (RTX 4090): validity at most 0.8 %, at most 5.7 % more
/// than 1 % apart, median relative depth differences at most 1.2e-3 and median normal
/// differences at most 2.7° (the multi-scale case, whose 9 × 7 level has few pixels per plane).
/// With the joint view selection (pxc-mod5, cases 0 to 4; case 5 is the K-best rule): validity at
/// most 0.97 %, at most 9.0 % more than 1 % apart (the cameras inside the volume), median relative
/// depth differences at most 1.2e-3 and median normal differences at most 2.3°. On real photos the method spreads more: on the `phone-28` corner crop at 1/8 of the C5 GPU
/// check (pxc-zzy4) the CPU against itself under three other seeds differs in validity on 11.0 to
/// 11.9 % of the pixels in view (5.9 to 6.7 % of those valid on both more than 1 % apart), the GPU
/// against the CPU on 6.3 % (1.0 % apart, median relative depth difference 1.2e-4): the validity
/// bar is that self-spread.
pub const PROPAGATION_VALIDITY_SHARE: f64 = 0.12;
pub const PROPAGATION_APART_SHARE: f64 = 0.3;
pub const PROPAGATION_MEDIAN_RELATIVE_DEPTH: f64 = 5e-3;
pub const PROPAGATION_MEDIAN_NORMAL_DEG: f64 = 3.0;

/// The measures of two pass A maps of one view: the share of the pixels in view whose validity
/// differs; of the pixels valid on both, the share more than 1 % apart in depth, the median
/// relative depth difference, and the median normal difference in degrees.
fn spread(a: &DepthEstimate, b: &DepthEstimate) -> [f64; 4] {
    let n = a.valid.len().min(b.valid.len());
    let in_view = a.view_mask.iter().filter(|m| **m).count().max(1) as f64;
    let validity = (0..n).filter(|&i| a.valid[i] != b.valid[i]).count() as f64 / in_view;
    let both: Vec<usize> = (0..n).filter(|&i| a.valid[i] && b.valid[i]).collect();
    if both.is_empty() {
        return [validity, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    }
    let relative: Vec<f64> = both
        .iter()
        .map(|&i| (f64::from(a.depth[i]) - f64::from(b.depth[i])).abs() / f64::from(a.depth[i]))
        .collect();
    let apart = relative.iter().filter(|r| **r > 0.01).count() as f64 / both.len() as f64;
    let angles: Vec<f64> = both
        .iter()
        .map(|&i| {
            let (u, v) =
                (Vector3::from(decode_normal(a.normal[i])), Vector3::from(decode_normal(b.normal[i])));
            u.dot(&v).clamp(-1.0, 1.0).acos().to_degrees()
        })
        .collect();
    [validity, apart, median(relative), median(angles)]
}

/// The parameters of the propagation cases: the start values of the method.
fn propagation_params() -> DepthParams {
    DepthParams { method: DepthMethod::Propagation(Propagation::default()), ..params() }
}

/// The check row of pass A by propagation.
#[derive(Debug)]
pub struct PropagationCheck;

/// The row for the table.
pub static PROPAGATION_CHECK: PropagationCheck = PropagationCheck;

impl KernelCheck for PropagationCheck {
    fn kernel(&self) -> &'static str {
        PROPAGATE_KERNEL
    }

    /// No value is compared one by one: the band is the measures of the module text.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: PROPAGATION_VALIDITY_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "the same header and schema; validity differs on at most 12 % of the pixels in view; at most \
         30 % of the pixels valid on both more than 1 % apart in depth; median relative depth \
         difference at most 5e-3, median normal difference at most 3°; the same GPU bytes for both \
         pass sizes"
    }

    /// The cases of the sweep's row (one level), then its second case with the multi-scale start
    /// (two coarser levels, the reductions of odd sizes and masked blocks).
    fn cases(&self) -> &'static [&'static str] {
        &[
            "tilted plane 32 x 24, two neighbours",
            "odd 37 x 29, masked blocks in the reference and a neighbour, the border",
            "cameras inside the volume, oblique plane at 50°",
            "box in front of a plane, 41 x 31, four neighbours, a masked corner",
            "odd 37 x 29 with masked blocks, multi-scale start from 18 x 14 and 9 x 7",
            "box in front of a plane, 41 x 31, four neighbours, a masked corner, the K-best rule (no joint view selection)",
            "the same as case 5 at 1/2: images of 37 x 29 at twice the maps of 18 x 14 and 9 x 7",
        ]
    }

    /// Pixels: one row per pass, and the whole view in one pass.
    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 20]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let mut p = propagation_params();
        let case = match case {
            4 => {
                p.method = DepthMethod::Propagation(Propagation { min_side: 9, ..Propagation::default() });
                1
            }
            5 => {
                p.method =
                    DepthMethod::Propagation(Propagation { joint_views: false, ..Propagation::default() });
                3
            }
            6 => {
                p.method = DepthMethod::Propagation(Propagation { min_side: 9, ..Propagation::default() });
                p.size = DepthSize::Half;
                1
            }
            c => c,
        };
        let (scene, image, blocks) = sweep_case(case);
        let (plan, greys) = views(&scene, &blocks, &p, true)?;
        let vp = plan.view_of(image_id(image).image).ok_or_else(|| kernel_error("no view plan"))?;
        let neighbours: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        propagation_run(runner, &plan, vp, &greys[image], &neighbours, &p, pass_items)
    }
}

/// The check row of pass B (variant A+B): the propagation with the geometric term, on the CPU's
/// pass A maps of the case, CPU against GPU. The band is the propagation's: pass B is its steps on
/// one level with one more term in the cost, read from the same maps on both.
#[derive(Debug)]
pub struct PassBCheck;

/// The row for the table.
pub static PASS_B_CHECK: PassBCheck = PassBCheck;

impl KernelCheck for PassBCheck {
    fn kernel(&self) -> &'static str {
        super::propagate::PASS_B_KERNEL
    }

    /// No value is compared one by one: the band is the measures of the propagation's row.
    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: PROPAGATION_VALIDITY_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "the same header and schema; the band of the propagation's row (validity, depth, normals) \
         on the pass B maps; the same GPU bytes for both pass sizes"
    }

    /// The sweep's cases: odd size and masked blocks, cameras inside the volume, a depth edge
    /// with occlusion (the box in front of the plane, whose neighbours see the plane past it).
    fn cases(&self) -> &'static [&'static str] {
        &[
            "tilted plane 32 x 24, two neighbours",
            "odd 37 x 29, masked blocks in the reference and a neighbour, the border",
            "cameras inside the volume, oblique plane at 50°",
            "box in front of a plane, 41 x 31, four neighbours, a masked corner",
        ]
    }

    /// Pixels: one row per pass, and the whole view in one pass.
    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 20]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let p = DepthParams { pass_b: Some(crate::params::PassB::default()), ..propagation_params() };
        let (scene, image, blocks) = sweep_case(case);
        let (plan, greys) = views(&scene, &blocks, &p, true)?;
        pass_b_run(runner, &plan, &greys, image, &p, pass_items)
    }
}

/// The images of a pass as the GPU reads them.
pub(crate) fn packed(
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
) -> (PackedView, Vec<Option<PackedView>>) {
    (PackedView::of(reference), neighbours.iter().map(|n| n.map(PackedView::of)).collect())
}

/// Pass B of view `image` of a case on the CPU and on the GPU with `pass_items` pixels a pass,
/// both on the CPU's pass A maps of every view, compared (the band of [`PASS_B_CHECK`]).
pub fn pass_b_run(
    runner: &Runner,
    plan: &DepthPlan,
    greys: &[GreyView],
    image: usize,
    p: &DepthParams,
    pass_items: u64,
) -> Result<Run, GpuError> {
    let pass_a = |i: usize| -> Result<DepthEstimate, GpuError> {
        let vp = plan.view_of(image_id(i).image).ok_or_else(|| kernel_error("no view plan"))?;
        let nbs: Vec<Option<&GreyView>> = vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let a = DepthParams { pass_b: None, ..*p };
        Ok(crate::propagate::pass_a(plan, vp, &greys[i], &nbs, Vec::new(), &a, &|| false)
            .map_err(kernel_error)?
            .0)
    };
    let vp = plan.view_of(image_id(image).image).ok_or_else(|| kernel_error("no view plan"))?;
    let own = pass_a(image)?;
    let theirs: Vec<DepthEstimate> =
        vp.neighbours.iter().map(|n| pass_a(index_of(n))).collect::<Result<_, _>>()?;
    let resolved = |e: &DepthEstimate| crate::pass_b::resolve(&vp.view, e, p);
    let nbs: Vec<Option<&GreyView>> = vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
    let maps = theirs.iter().map(|e| vec![resolved(e)]).collect();
    let (cpu, _) = crate::pass_b::pass_b(
        plan,
        vp,
        &greys[image],
        &nbs,
        Vec::new(),
        &own,
        maps,
        p,
        crate::propagate::Tiles::Whole,
        &|| false,
    )
    .map_err(kernel_error)?;
    let cancel = AtomicBool::new(false);
    let (packed, packed_nbs) = packed(&greys[image], &nbs);
    let images = super::propagate::DeviceImages::of(
        runner,
        &packed,
        &packed_nbs.iter().map(Option::as_ref).collect::<Vec<_>>(),
    )?;
    let (gpu, _, stats) = super::propagate::pass_b(
        runner,
        &mut || Ok::<_, GpuError>(runner),
        plan,
        vp,
        &images,
        Vec::new(),
        &own,
        &mut |j| Ok::<_, GpuError>(theirs.get(j).map(|e| vec![resolved(e)]).unwrap_or_default()),
        p,
        crate::propagate::Tiles::Whole,
        Passes::Pixels(pass_items),
        &cancel,
    )?;
    compared(&cpu, gpu, stats, super::propagate::PASS_B_KERNEL)
}

/// Pass A by propagation of one reference on the CPU and on the GPU with `pass_items` pixels a
/// pass, compared (the band of [`PROPAGATION_CHECK`]).
pub fn propagation_run(
    runner: &Runner,
    plan: &DepthPlan,
    vp: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    p: &DepthParams,
    pass_items: u64,
) -> Result<Run, GpuError> {
    let (cpu, _) = crate::propagate::pass_a(plan, vp, reference, neighbours, Vec::new(), p, &|| false)
        .map_err(kernel_error)?;
    let cancel = AtomicBool::new(false);
    let (packed, packed_nbs) = packed(reference, neighbours);
    let images = super::propagate::DeviceImages::of(
        runner,
        &packed,
        &packed_nbs.iter().map(Option::as_ref).collect::<Vec<_>>(),
    )?;
    let (gpu, _, stats) = super::propagate::pass_a(
        runner,
        &mut || Ok::<_, GpuError>(runner),
        plan,
        vp,
        &images,
        Vec::new(),
        p,
        Passes::Pixels(pass_items),
        &cancel,
    )?;
    compared(&cpu, gpu, stats, PROPAGATE_KERNEL)
}

/// The measures of a GPU map of the propagation against the CPU's (the band of
/// [`PROPAGATION_CHECK`]), and the GPU bytes.
fn compared(
    cpu: &DepthEstimate,
    gpu: DepthEstimate,
    stats: parallaxcraft_gpu::runner::PassStats,
    kernel: &str,
) -> Result<Run, GpuError> {
    if gpu.header.kernel != cpu.header.kernel
        || gpu.header.params != cpu.header.params
        || gpu.header.variant != cpu.header.variant
    {
        return Err(GpuError::Kernel(format!("{kernel}: the GPU map has another kernel or parameters")));
    }
    let [validity, apart, relative, normal] = spread(cpu, &gpu);
    let mut bytes: Vec<u32> = gpu.depth.iter().map(|d| d.to_bits()).collect();
    bytes.extend(gpu.normal.iter().map(|c| u32::from(c[0] as u16) | (u32::from(c[1] as u16) << 16)));
    bytes.extend(gpu.inliers.iter().map(|i| u32::from(*i)));
    Ok(Run {
        outputs: vec![
            measure("validity differs (share of pixels in view)", validity, PROPAGATION_VALIDITY_SHARE),
            measure("more than 1 % apart in depth (share)", apart, PROPAGATION_APART_SHARE),
            measure("median relative depth difference", relative, PROPAGATION_MEDIAN_RELATIVE_DEPTH),
            measure("median normal difference (degrees)", normal, PROPAGATION_MEDIAN_NORMAL_DEG),
            Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
        ],
        stats,
    })
}

/// The bars of the band of the sum vote (module text).
pub const VOTE_KEPT_SHARE: f64 = 0.01;
pub const VOTE_MEDIAN_RELATIVE_DEPTH: f64 = 1e-5;
pub const VOTE_APART: f64 = 1e-4;
pub const VOTE_APART_SHARE: f64 = 0.01;

/// The pass A maps of a vote case with their coarse levels, its plan, and the reference camera:
/// true maps of a plane; noisy maps of a tilted plane with holes and random inlier bits (every
/// class of ballot, the occlusion and islands occur); true maps of a box in front of a plane.
fn vote_case(case: usize, p: &DepthParams) -> Result<(DepthPlan, Vec<DepthEstimate>, usize), GpuError> {
    let (scene, image, noisy) = match case {
        0 => (plane_scene(3, 3.0, 10.0, 0.0, (32, 24), 32.0), 1, false),
        1 => (plane_scene(4, 2.0, 10.0, 0.2, (75, 53), 60.0), 1, true),
        _ => (occluded(5, (41, 31)), 2, false),
    };
    let mut scene = scene;
    if noisy {
        // The cameras at heights a fraction of a pixel apart. On one height a pixel lands on a
        // row of the others exactly, where the rounding of its place (f32 or f64) picks the row
        // pair the mean reads, and a hole in a row of no weight changes its depth.
        for (i, c) in scene.cameras.iter_mut().enumerate() {
            let centre = c.pose.centre() + Vector3::new(0.0, 0.037 * i as f64, 0.0);
            *c = TestCamera::look_at(centre, centre + Vector3::z(), -Vector3::y(), c.f, c.width, c.height);
        }
    }
    let plan = plan(&scene.scene(2), p).map_err(kernel_error)?;
    let mut maps = (0..scene.cameras.len())
        .map(|i| {
            let mut e = scene.truth_estimate(&plan, i, p).ok_or_else(|| kernel_error("no true map"))?;
            scene.truth_coarse(&mut e, 2);
            Ok(e)
        })
        .collect::<Result<Vec<_>, GpuError>>()?;
    if noisy {
        // Noise of up to 15 % of the depth on some pixels, holes, random inlier bits.
        let noise = |m: u32, depth: &mut [f32], valid: &mut [bool], inliers: &mut [u16]| {
            for (i, d) in depth.iter_mut().enumerate() {
                let at = |proposal| crate::propagate::uniform(m, i as u32, 0, 0, proposal);
                *d *= 1.0 + (0.3 * (at(0) - 0.5) * at(1) * at(1)) as f32;
                inliers[i] = (at(2) * 16.0) as u16;
                if at(3) < 0.3 {
                    (*d, valid[i]) = (0.0, false);
                }
            }
        };
        for (m, map) in maps.iter_mut().enumerate() {
            let m = 10 * m as u32;
            noise(m, &mut map.depth, &mut map.valid, &mut map.inliers);
            for (c, m) in map.coarse.iter_mut().zip(m + 1..) {
                noise(m, &mut c.depth, &mut c.valid, &mut c.inliers);
            }
        }
    }
    Ok((plan, maps, image))
}

/// The check row of the sum vote.
#[derive(Debug)]
pub struct VoteCheck;

/// The row for the table.
pub static VOTE_CHECK: VoteCheck = VoteCheck;

impl KernelCheck for VoteCheck {
    fn kernel(&self) -> &'static str {
        VOTE_KERNEL
    }

    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: VOTE_KEPT_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "over the pixels of the levels, the kept state differs on at most 1 %; of those kept on both, \
         the confidence differs on at most 1 %, the median relative depth difference is at most 1e-5 \
         and at most 1 % lie more than 1e-4 of their depth apart; the same GPU bytes for both pass \
         sizes"
    }

    /// The three scenes with every neighbour on the device at once, then with one at a time
    /// (the filter's smaller GPU variant, [`ByImage`]).
    fn cases(&self) -> &'static [&'static str] {
        &[
            "true maps of a plane 32 x 24 with their coarse levels, two neighbours",
            "noisy maps of a tilted plane 75 x 53 with holes and random inlier bits, three neighbours",
            "true maps of a box in front of a plane, 41 x 31, four neighbours",
            "the plane of case 0, one neighbour at a time on the device",
            "the noisy plane of case 1, one neighbour at a time on the device",
            "the box of case 2, one neighbour at a time on the device",
        ]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 20]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let p = params();
        let (plan, maps, image) = vote_case(case % 3, &p)?;
        let vp = plan.view_of(image_id(image).image).ok_or_else(|| kernel_error("no view plan"))?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        vote_run(runner, &maps[image], &neighbours, &p, pass_items, case >= 3)
    }
}

/// The votes of `estimate` on the GPU before step 6 with one neighbour image at a time
/// ([`ByImage`], [`votes_by_image`]), the device held throughout, the images given from memory.
pub fn votes_one_at_a_time(
    runner: &Runner,
    estimate: &DepthEstimate,
    neighbours: &[Vec<&DepthEstimate>],
    p: &DepthParams,
    passes: Passes,
) -> Result<(Vec<crate::vote::LevelVote>, parallaxcraft_gpu::runner::PassStats), GpuError> {
    let rule = p.vote.ok_or_else(|| kernel_error("no sum vote"))?;
    let sizes: Vec<Vec<(u32, u32)>> = neighbours
        .iter()
        .map(|n| n.iter().map(|e| (e.header.view.width, e.header.view.height)).collect())
        .collect();
    let staged = ByImage::stage(runner, estimate, &sizes, 1, &rule, p)?;
    let read = |j: usize| -> Result<Vec<DepthEstimate>, GpuError> {
        Ok(neighbours.get(j).map(|n| n.iter().map(|e| (*e).clone()).collect()).unwrap_or_default())
    };
    let cancel = AtomicBool::new(false);
    votes_by_image(runner, || Ok::<_, GpuError>(runner), &staged, &read, passes, &cancel)
}

/// How the vote with one neighbour image at a time differs from the vote with every neighbour on
/// the device at once, over the pixels of the levels of one scene.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FormsDiffer {
    /// The pixels of the levels.
    pub pixels: usize,
    /// Pixels kept by one form only.
    pub kept: usize,
    /// Pixels kept by both with another confidence.
    pub confidence: usize,
    /// Pixels kept by both with other depth bits.
    pub depth: usize,
    /// Pixels kept by both more than [`VOTE_APART`] of their depth apart.
    pub apart: usize,
    /// The largest relative depth difference of a pixel kept by both.
    pub max_relative: f64,
}

impl FormsDiffer {
    /// Within the bars of the vote's row ([`VOTE_CHECK`]), which judges each form against the CPU:
    /// the kept state and the confidence differ on at most [`VOTE_KEPT_SHARE`] of the pixels, and at
    /// most that share of the pixels kept by both lie more than [`VOTE_APART`] apart.
    pub fn within_the_row(&self) -> bool {
        let most = (self.pixels as f64 * VOTE_KEPT_SHARE).floor() as usize;
        self.kept <= most && self.confidence <= most && self.apart <= most
    }
}

/// Of each scene of the vote's row with the mean rule `average`, how the GPU vote with every
/// neighbour on the device at once and the one with one neighbour at a time differ. The two forms
/// take the same steps on the same numbers in `f32` (the module text of `vote.wgsl`), so they differ
/// only where the device's compiler rounds the two shaders differently (fused multiply-adds): none
/// on lavapipe and on the RTX 4090. (With the whole vote written as calls of the per-neighbour
/// functions, the 4090 put the mean depth of 13 pixels of the noisy scene, whose pixels lie on the
/// rows of the others on purpose, one unit in the last place apart.)
pub fn vote_forms_differ(
    runner: &Runner,
    average: crate::params::Average,
) -> Result<[FormsDiffer; 3], GpuError> {
    let mut out = [FormsDiffer::default(); 3];
    for (case, differ) in out.iter_mut().enumerate() {
        let mut p = params();
        let rule = p.vote.ok_or_else(|| kernel_error("no sum vote"))?;
        let rule = crate::params::SumVote { average, ..rule };
        p.vote = Some(rule);
        let (plan, maps, image) = vote_case(case, &p)?;
        let vp = plan.view_of(image_id(image).image).ok_or_else(|| kernel_error("no view plan"))?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        let passes = Passes::Pixels(1 << 20);
        let staged = VoteMaps::stage(runner, &maps[image], &neighbours, 1, &rule, &p)?;
        let cancel = AtomicBool::new(false);
        let (whole, _) = super::vote::votes(runner, &staged, passes, &cancel)?;
        let (one, _) = votes_one_at_a_time(runner, &maps[image], &neighbours, &p, passes)?;
        if whole.len() != one.len() || whole.iter().zip(&one).any(|(a, b)| a.keep.len() != b.keep.len()) {
            return Err(kernel_error("the two forms voted on other levels"));
        }
        for (a, b) in whole.iter().zip(&one) {
            differ.pixels += a.keep.len();
            for i in 0..a.keep.len() {
                if a.keep[i] != b.keep[i] {
                    differ.kept += 1;
                } else if a.keep[i] {
                    differ.confidence += usize::from(a.confidence[i] != b.confidence[i]);
                    if a.depth[i].to_bits() != b.depth[i].to_bits() {
                        differ.depth += 1;
                        let relative = f64::from(
                            (a.depth[i] - b.depth[i]).abs() / a.depth[i].abs().max(f32::MIN_POSITIVE),
                        );
                        differ.apart += usize::from(relative > VOTE_APART);
                        differ.max_relative = differ.max_relative.max(relative);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The sum vote of one estimate against its neighbours' on the CPU and on the GPU with
/// `pass_items` pixels a pass, compared over all its levels (the band of the module text); on the
/// GPU with every neighbour on the device at once, or `one_at_a_time` ([`ByImage`]).
pub fn vote_run(
    runner: &Runner,
    estimate: &DepthEstimate,
    neighbours: &[Vec<&DepthEstimate>],
    p: &DepthParams,
    pass_items: u64,
    one_at_a_time: bool,
) -> Result<Run, GpuError> {
    let rule = p.vote.ok_or_else(|| kernel_error("no sum vote"))?;
    let cap = p.radius_cap;
    let mut reference = crate::vote::levels(estimate, cap, true);
    reference.truncate(parallaxcraft_artifact::depth::STORED_LEVELS);
    let others: Vec<crate::vote::Image<'_>> =
        neighbours.iter().map(|n| n.iter().map(|e| crate::vote::levels(e, cap, false)).collect()).collect();
    let cpu = crate::vote::vote(&reference, &others, None, &rule, p.island_size());
    let passes = Passes::Pixels(pass_items);
    let (gpu, stats) = if one_at_a_time {
        let (mut votes, stats) = votes_one_at_a_time(runner, estimate, neighbours, p, passes)?;
        for (vote, l) in votes.iter_mut().zip(&reference) {
            crate::vote::remove_islands(vote, l.view.width as usize, p.island_size());
        }
        (votes, stats)
    } else {
        let maps = VoteMaps::stage(runner, estimate, neighbours, 1, &rule, p)?;
        let cancel = AtomicBool::new(false);
        level_votes(runner, &maps, passes, &cancel)?
    };
    if gpu.len() != cpu.len() || gpu.iter().zip(&cpu).any(|(g, c)| g.counts.estimated != c.counts.estimated) {
        return Err(GpuError::Kernel(format!("{VOTE_KERNEL}: other levels or other estimated pixels")));
    }
    let all = |v: &[crate::vote::LevelVote], f: &dyn Fn(&crate::vote::LevelVote, usize) -> u32| -> Vec<u32> {
        v.iter().flat_map(|l| (0..l.keep.len()).map(move |i| f(l, i))).collect()
    };
    let kept = |l: &crate::vote::LevelVote, i: usize| u32::from(l.keep[i]);
    let (kept_cpu, kept_gpu) = (all(&cpu, &kept), all(&gpu, &kept));
    let both: Vec<bool> = kept_cpu.iter().zip(&kept_gpu).map(|(a, b)| *a == 1 && *b == 1).collect();
    let confidence = |v: &[crate::vote::LevelVote]| -> Vec<u32> {
        let c = all(v, &|l, i| u32::from(l.confidence[i]));
        c.iter().zip(&both).map(|(c, b)| if *b { *c } else { 0 }).collect()
    };
    let depth = |v: &[crate::vote::LevelVote]| -> Vec<f64> {
        v.iter().flat_map(|l| l.depth.iter().map(|d| f64::from(*d))).collect()
    };
    let (dc, dg) = (depth(&cpu), depth(&gpu));
    let relative: Vec<f64> =
        (0..both.len()).filter(|i| both[*i]).map(|i| (dg[i] - dc[i]).abs() / dc[i]).collect();
    let apart = if relative.is_empty() {
        f64::INFINITY
    } else {
        relative.iter().filter(|r| **r > VOTE_APART).count() as f64 / relative.len() as f64
    };
    let mut bytes = all(&gpu, &|l, i| u32::from(l.keep[i]) | (u32::from(l.confidence[i]) << 8));
    bytes.extend(gpu.iter().flat_map(|l| l.depth.iter().map(|d| d.to_bits())));
    Ok(Run {
        outputs: vec![
            Output { name: "kept", values: Values::Decision { cpu: kept_cpu, gpu: kept_gpu }, valid: None },
            Output {
                name: "confidence where kept on both",
                values: Values::Decision { cpu: confidence(&cpu), gpu: confidence(&gpu) },
                valid: None,
            },
            measure(
                "median relative depth difference (kept on both)",
                median(relative),
                VOTE_MEDIAN_RELATIVE_DEPTH,
            ),
            measure("more than 1e-4 apart in depth (share of kept on both)", apart, VOTE_APART_SHARE),
            Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
        ],
        stats,
    })
}
