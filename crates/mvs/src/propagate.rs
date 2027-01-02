//! Pass A by propagation: the PatchMatch-style depth method (dense §5.10 rows "Depth and normal
//! per pixel" and "Weak texture"; M4-03, DP-011 to DP-013). This is the CPU reference of the
//! method; the GPU kernel computes the same steps in the same order. The values follow the facts
//! of the reference run (D10, pxc-07qz); the code is ours.
//!
//! The state of a pixel is a plane: a positive camera-z depth of the pixel centre and a unit
//! normal in the reference view frame facing the camera, with its combined cost and its inlier
//! neighbours ([`crate::cost`]: the patch, the cost of a neighbour, the combination). A lower
//! cost wins; an equal one keeps the incumbent; no cost loses to any cost.
//!
//! 1. **Images and levels.** The patches are read from the images at twice the map size below
//!    the photo's size ([`crate::cost`], [`image_level`]). Level 0 is the chosen size; level j + 1 halves level j while both sides
//!    of the map stay at least [`Propagation::min_side`] pixels (`phone-28` at 1/2: 2016 × 1512
//!    down to 126 × 94, five levels); each level's image is the 2 × 2 reduction of the one
//!    finer. The coarsest level runs first.
//! 2. **A pass** of a grid (every pixel, or the half grid: every second pixel both ways):
//!    (a) the refinement of every pixel of the grid, then (b) the propagation of the red pixels
//!    (grid x + y even), then of the black ones. Each step reads the state as it was before the
//!    step (pixels of its own grid colour included), so the result does not depend on the
//!    order, the threads, or the device. Pass k evaluates the neighbours at list positions 0,
//!    1, 2 and 3 + (k mod 4) + 4i ([`crate::cost::evaluated`]; the list is ordered by shared tie
//!    points, most first) and, beside them, the inliers of the pixel's current plane; the
//!    propagation adds those of the cheapest plane it offers. So a surface that one late
//!    neighbour alone sees too is scored with that neighbour in every pass. The current plane is
//!    scored again under that set in (a).
//!    - **Refinement**, eight hypotheses about the current plane (z, n): a random plane; a
//!      random depth with a turned normal; z with the turned normal; z with the normal of the
//!      plane through this pixel's point and the points of the pixels right and below (left and
//!      above where those have none); a moved depth with a random normal; the moved depth with
//!      n; the mean of the planes above and below, and of those left and right, on this ray. A
//!      turned normal adds [`Propagation::perturb_normal`] times a random unit vector; a moved
//!      depth moves by up to [`Propagation::depth_step`] times the mean distance to the
//!      neighbouring points of the grid. Random depths are uniform in inverse depth over the
//!      search interval, random normals uniform in the cone of [`Propagation::init_cone_deg`]
//!      about the ray towards the camera.
//!    - **Propagation**: of 24 fixed positions around the pixel (4 at distance 1, 4 at 5 on the
//!      axes, 8 at 17 on the axes and diagonals, 8 knight moves (2, 3); in grid steps), the 8 with
//!      the lowest costs offer their planes, intersected with this pixel's ray. With
//!      [`Propagation::joint_views`] (the default) the offered planes are ranked by the joint
//!      view selection (Xu and Tao 2019): each is scored in every evaluated neighbour, a
//!      neighbour in which several of them have a low cost (and few a high one) gets a weight
//!      from those costs ([`joint_weights`]), and the lowest weighted mean wins, the current
//!      plane's included; the winner keeps its K-best cost. With no neighbour weighted, and with
//!      the selection off, each offered plane competes by its K-best cost.
//!
//!    A hypothesis is admitted when its depth is finite, inside the search interval of the ray
//!    (its ray inside the work volume joined with the proposal interval, [`intervals`]) and its
//!    plane faces the camera; on a flat patch with a coarse prior, also within three prior
//!    tolerances of it.
//! 3. **The schedule** (× [`Propagation::passes`]): the coarsest level 6 passes on the full grid,
//!    starting from a random plane per pixel; the middle levels 6 on the half grid from the
//!    level's seed, then the fill of the other pixels (each scores its seeded plane, the plane of
//!    its 2 × 2 block's half-grid pixel, and the mean plane of the surrounding half-grid pixels
//!    with a cost below 0.15), then 2 passes on the full grid; the finest 1, the fill and 1. On
//!    the three finest levels a final refinement scores 8 depths evenly spaced within one
//!    neighbour distance about the current one, normal kept (none on flat patches). The last
//!    evaluation of the finest level uses every neighbour: its inliers are the stored ones.
//! 4. **Checks** after every level ([`crate::checks::check`]): no cost, a cost above 0.15, few or
//!    disagreeing surrounding depths, an inconsistent normal, small islands (30 pixels on the
//!    finest level and 6 on the others at keep detail; the filter strength scales them). The
//!    finest level's kept pixels inside the work volume are the estimate; the counts per reason
//!    are reported, and those outside the volume. The kept pixels inside the volume of the
//!    levels at 1/2 and 1/4 of the map, with the inliers of their last
//!    evaluation, are stored beside it ([`DepthEstimate::coarse`]): the vote filter looks a
//!    neighbour's depth up there where the finest level has a hole.
//! 5. **The next level's seed** ([`crate::checks::seed`]): the kept pixels smoothed edge-aware,
//!    upsampled ×2; the upsampled depth is also the coarse prior, which multiplies a cost within
//!    three tolerances of it by `1 − 0.25 (1 − |z − prior| / 3 tol)` and lowers the flat
//!    threshold there tenfold.
//!
//! **Bands** ([`Tiles::Bands`], pxc-mg9v; dense §5.10 row "Tiles"). The finest level can run in
//! bands of rows, each its core and a border above and below it, with the same result bit for
//! bit and the memory of a band in place of the level's. A step reads the states of other pixels
//! only within its reach of rows ([`Step::reach`]: g for the refinement on grid g, 17 g for the
//! propagation of one colour, 2 for the fill, 1 for the final refinement): each step of a band
//! computes the rows of the one before less its reach at each cut side ([`windows`]), so every row
//! it reads holds what the whole level would hold there, and the rows at the last step's reach
//! from a cut side hold the whole level's states. The border holds that reach of the level's
//! schedule (108 rows at one pass) and the row that checks 1 to 5 read past the core
//! ([`checks::local`]): the core's checks then decide as the whole level's. The islands of check 6
//! link pixels across any number of rows (up to one more than an island's pixels, 483 at the
//! strongest filter), so they run once on the whole level after its bands ([`checks::islands`]),
//! over its depths and what checks 1 to 5 kept, 9 bytes a pixel. No state goes between bands.
//! The coarser levels run whole (a quarter of the pixels and less); the band's seed and prior
//! come from the whole level before ([`checks::seed_rows`]). The random numbers of a pixel do not
//! depend on its band (below).
//!
//! **Random numbers** depend only on the proposal identity: the physical image, the view id,
//! the level, the pixel, the step (the pass and its part), and the proposal number; never on a
//! thread or a device ([`uniform`]: a counter-based hash, the same integer arithmetic on the CPU
//! and the GPU).
//!
//! **History.** Version 1 (pxc-i8p, pxc-8q4y, pxc-r0pu) had one cost of 5 × 5 bilateral samples
//! at the map size, eight propagation areas, five shrinking refinement hypotheses, a plane fit
//! for the stored normal and no checks or prior; `phone-28` at 1/2 kept a valid share of 0.179
//! after the filter.

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthView, EstimateLevel, MAX_NEIGHBOURS, MapOutcome, PhysicalImage,
    STORED_LEVELS, encode_normal,
};
use rayon::prelude::*;

use crate::checks::{self, BAD_COST, Field, Reason, check, islands, local, seed_rows};
use crate::cost::{Image, Mips, Neighbour, Patch, combine, evaluated, patch, prior_factor, texture_scale};
use crate::params::{DepthMethod, DepthParams, Propagation};
use crate::plan::{DepthPlan, ViewPlan, admissible};
use crate::sweep::{Cancelled, SweepCounts, header};
use crate::view::{GreyView, reduce_mask};

/// The 24 propagation positions, in grid steps.
pub const POSITIONS: [(i32, i32); 24] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (5, 0),
    (-5, 0),
    (0, 5),
    (0, -5),
    (17, 0),
    (-17, 0),
    (0, 17),
    (0, -17),
    (17, 17),
    (-17, 17),
    (17, -17),
    (-17, -17),
    (2, 3),
    (-2, 3),
    (2, -3),
    (-2, -3),
    (3, 2),
    (-3, 2),
    (3, -2),
    (-3, -2),
];

/// The propagation offers the planes of this many lowest-cost positions.
pub const OFFERED: usize = 8;

/// The joint view selection (Xu and Tao 2019, the multi-hypothesis view selection; their values
/// in our cost convention, half of theirs): a cost is good below `JOINT_GOOD · e^(−k²/JOINT_DECAY)`
/// in pass `k` of a level, bad above [`JOINT_BAD`] or missing; a view is selected when more than
/// [`JOINT_GOOD_COUNT`] of the offered planes are good in it and fewer than [`JOINT_BAD_COUNT`]
/// bad; its weight is the mean over its good costs of `e^(−c²/(2 JOINT_WIDTH²))`. A missing cost
/// counts as [`JOINT_MISSING`] in the weighted mean.
pub const JOINT_GOOD: f64 = 0.4;
pub const JOINT_DECAY: f64 = 90.0;
pub const JOINT_BAD: f64 = 0.6;
pub const JOINT_WIDTH: f64 = 0.15;
pub const JOINT_GOOD_COUNT: usize = 2;
pub const JOINT_BAD_COUNT: usize = 3;
pub const JOINT_MISSING: f64 = 1.0;

/// The weights of the neighbours of `subset` from the costs of the offered planes (one row per
/// plane) in pass `k`; None when no view is selected.
pub(crate) fn joint_weights(
    rows: &[[Option<f64>; MAX_NEIGHBOURS]],
    subset: u16,
    k: u32,
) -> Option<[f64; MAX_NEIGHBOURS]> {
    let good = JOINT_GOOD * (-f64::from(k * k) / JOINT_DECAY).exp();
    let mut w = [0.0; MAX_NEIGHBOURS];
    let mut any = false;
    for (j, wj) in w.iter_mut().enumerate() {
        if subset & (1 << j) == 0 {
            continue;
        }
        let (mut n_good, mut n_bad, mut confidence) = (0usize, 0usize, 0.0);
        for row in rows {
            match row[j] {
                Some(c) if c < good => {
                    n_good += 1;
                    confidence += (-c * c / (2.0 * JOINT_WIDTH * JOINT_WIDTH)).exp();
                }
                Some(c) if c <= JOINT_BAD => {}
                _ => n_bad += 1,
            }
        }
        if n_good > JOINT_GOOD_COUNT && n_bad < JOINT_BAD_COUNT {
            *wj = confidence / n_good as f64;
            any = true;
        }
    }
    any.then_some(w)
}

/// The proposal numbers of one refinement: the random depth, the random normal (2), the turn
/// (3), the depth move.
const P_DEPTH: u32 = 0;
const P_NORMAL: u32 = 1;
const P_TURN: u32 = 3;
const P_MOVE: u32 = 6;

/// The parts of a pass in the step number: refinement, fill, final refinement (the propagation
/// draws no number).
const PART_REFINE: u32 = 0;
const PART_START: u32 = 3;

/// A 32-bit integer hash with good avalanche (Wellons, "Prospecting for hash functions",
/// lowbias32): the same wrapping integer arithmetic on every device.
pub fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// The seed of a reference depth view: its physical image, its view id, and its level.
pub fn view_seed(image: &PhysicalImage, view: u32, level: u32) -> u32 {
    let id = image.image.0;
    let h = mix(id as u32 ^ 0x9e37_79b9);
    let h = mix(h ^ (id >> 32) as u32);
    mix(mix(h ^ view) ^ level)
}

/// A number in [0, 1) with 24 bits, of the proposal identity: the view's seed, the pixel, the
/// step, and the proposal number (below 256).
pub fn uniform(seed: u32, x: u32, y: u32, step: u32, proposal: u32) -> f64 {
    let h = mix(mix(mix(seed ^ x) ^ y) ^ ((step << 8) | proposal));
    f64::from(h >> 8) * (1.0 / 16_777_216.0)
}

/// A unit vector in the cap about the unit `axis` whose half-angle has the cosine `cos_max`,
/// uniform in solid angle, from two numbers in [0, 1).
fn in_cap(axis: &Vector3<f64>, cos_max: f64, u: f64, v: f64) -> Vector3<f64> {
    let c = 1.0 - u * (1.0 - cos_max);
    let s = (1.0 - c * c).max(0.0).sqrt();
    let phi = std::f64::consts::TAU * v;
    let helper = if axis.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
    let b1 = axis.cross(&helper).normalize();
    let b2 = axis.cross(&b1);
    axis * c + (b1 * phi.cos() + b2 * phi.sin()) * s
}

/// The intervals of one pixel ([`intervals`]): where its hypotheses may lie (`za`, `zb`), where
/// its random depths go (`lo`, `hi`), and its admissible interval (`ia`, `ib`: its ray inside
/// the work volume), which bounds the depths it stores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Interval {
    pub za: f64,
    pub zb: f64,
    pub lo: f64,
    pub hi: f64,
    pub ia: f64,
    pub ib: f64,
}

impl Interval {
    /// Depth `z` lies on the ray inside the work volume.
    pub fn inside(&self, z: f64) -> bool {
        self.ia <= z && z <= self.ib
    }
}

/// The kept pixels of a level whose depth lies inside the work volume ([`Interval::inside`]),
/// and how many kept ones lie outside it.
pub(crate) fn inside_volume(
    kept: &[bool],
    state: &[Hyp],
    intervals: &[Option<Interval>],
) -> (Vec<bool>, u64) {
    let inside: Vec<bool> = kept
        .par_iter()
        .zip(state.par_iter().zip(intervals.par_iter()))
        .map(|(k, (h, iv))| *k && iv.is_some_and(|iv| iv.inside(h.z)))
        .collect();
    let outside = kept.iter().zip(&inside).filter(|(k, i)| **k && !**i).count() as u64;
    (inside, outside)
}

/// The state of a pixel: its plane (depth 0: none), its cost (infinite: none), its inliers, and
/// its photometric cost: the combined cost of the neighbours with the prior, which the checks
/// read. In pass A the cost is the photometric cost; in pass B ([`crate::pass_b`]) it also holds
/// the geometric term, which ranks the hypotheses only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hyp {
    pub z: f64,
    pub n: Vector3<f64>,
    pub cost: f64,
    pub inliers: u16,
    pub photo: f64,
}

pub(crate) const NONE: Hyp =
    Hyp { z: 0.0, n: Vector3::new(0.0, 0.0, 0.0), cost: f64::INFINITY, inliers: 0, photo: f64::INFINITY };

/// The score of a plane at a pixel: its cost, its inliers and its photometric cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Scored {
    pub cost: f64,
    pub inliers: u16,
    pub photo: f64,
}

impl Scored {
    /// The pixel's state with plane (z, n) and this score.
    fn hyp(self, z: f64, n: Vector3<f64>) -> Hyp {
        Hyp { z, n, cost: self.cost, inliers: self.inliers, photo: self.photo }
    }
}

impl Hyp {
    fn has(&self) -> bool {
        self.z > 0.0
    }
}

/// The image level of a chosen size level: one finer (twice the map size), the photo itself at
/// full size.
pub fn image_level(size_level: u32) -> u32 {
    size_level.saturating_sub(1)
}

/// The image pixels of a map pixel at depth size `size_level`: 2 below the photo's size, 1 at it.
pub fn image_scale(size_level: u32) -> u32 {
    1 << (size_level - image_level(size_level))
}

/// The view of the image the patches of a map view read at a size below the photo's: the same
/// view at twice its size (the pyramid convention, one level finer).
pub fn image_view(map: &DepthView) -> DepthView {
    DepthView {
        width: 2 * map.width,
        height: 2 * map.height,
        fx: 2.0 * map.fx,
        fy: 2.0 * map.fy,
        skew: 2.0 * map.skew,
        cx: (map.cx + 0.5) * 2.0 - 0.5,
        cy: (map.cy + 0.5) * 2.0 - 0.5,
        ..*map
    }
}

/// One level of a reference view: its map view and mask, the mip of the reference image its
/// patches read (`j`) with that mip's view, and the image pixels per map pixel.
pub(crate) struct Level {
    pub map: DepthView,
    pub mask: Vec<bool>,
    pub j: usize,
    pub image_view: DepthView,
    pub s: u32,
}

/// The levels of a reference view, the finest first: as many as the reference image's mips
/// hold, while both map sides stay at least `min_side`.
fn levels(map: DepthView, image: &impl Image, mips: &Mips, s: u32, min_side: u32) -> Vec<Level> {
    let (view, mut mask) = (image.view(), image.mask());
    if s >= 2 {
        mask = reduce_mask(&mask, view.width as usize, view.height as usize);
    }
    let mut out = vec![Level { map, mask, j: 0, image_view: view, s }];
    while let Some(last) = out.last() {
        let (w, h) = (last.map.width / 2, last.map.height / 2);
        let j = last.j + 1;
        let Some((_, iw, ih)) = mips.levels.get(j) else { break };
        if w < min_side || h < min_side {
            break;
        }
        let next = Level {
            map: last.map.at_level(1, w, h),
            mask: reduce_mask(&last.mask, last.map.width as usize, last.map.height as usize),
            j,
            image_view: view.at_level(j as u32, *iw, *ih),
            s,
        };
        out.push(next);
    }
    out
}

/// The schedule of one level: the random start, half-grid passes, full-grid passes, and the
/// final refinement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Schedule {
    /// The level starts from random hypotheses: the coarsest level of pass A, which has no seed.
    /// Every other level starts from its seed (pass B from its pass A map), also in a band of it
    /// whose rows hold none ([`Tiles::Bands`]): the whole level does not start at random there.
    pub start: bool,
    pub half: u32,
    pub full: u32,
    pub final_refine: bool,
    pub finest: bool,
}

/// The schedule of level `j` of `count` (0 the finest), times `m`.
pub(crate) fn schedule(j: usize, count: usize, m: u32) -> Schedule {
    let coarsest = j + 1 == count;
    let (half, full) = if coarsest {
        (0, 6)
    } else if j == 0 {
        (1, 1)
    } else {
        (6, 2)
    };
    Schedule { start: coarsest && m > 0, half: half * m, full: full * m, final_refine: j < 3, finest: j == 0 }
}

/// A step of a level's schedule ([`Work::run`], and the GPU's in the same order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// The random start of a level with no seed.
    Start,
    /// The refinement on grid g.
    Refine(u32),
    /// The propagation of one colour on grid g.
    Propagate(u32),
    /// The fill of the pixels off the half grid.
    Fill,
    /// The final refinement.
    Final,
}

/// The farthest row of a propagation position, in grid steps ([`POSITIONS`]).
const FARTHEST_ROW: u32 = {
    let (mut i, mut most) = (0, 0);
    while i < POSITIONS.len() {
        let dy = POSITIONS[i].1.unsigned_abs();
        if dy > most {
            most = dy;
        }
        i += 1;
    }
    most
};

impl Step {
    /// The rows above and below a pixel it computes in which the step reads the state of other
    /// pixels ([`Work::at`]): the refinement its four grid neighbours (the spacing, the side
    /// normals, the mean planes), the propagation its positions, the fill the half-grid pixels
    /// of its 2 × 2 block and the next block's, the final refinement the spacing on the full
    /// grid. Its own pixel's intervals, prior and image patch are its own.
    pub(crate) fn reach(self) -> u32 {
        match self {
            Step::Start => 0,
            Step::Refine(g) => g,
            Step::Propagate(g) => FARTHEST_ROW * g,
            Step::Fill => 2,
            Step::Final => 1,
        }
    }
}

/// The steps of `sched` in order, the random start first when `random_start`.
pub(crate) fn steps(sched: Schedule, random_start: bool) -> Vec<Step> {
    let mut out = Vec::new();
    if random_start {
        out.push(Step::Start);
    }
    let pass = |out: &mut Vec<Step>, g: u32| {
        out.extend([Step::Refine(g), Step::Propagate(g), Step::Propagate(g)]);
    };
    for _ in 0..sched.half {
        pass(&mut out, 2);
    }
    if sched.half > 0 {
        out.push(Step::Fill);
    }
    for _ in 0..sched.full {
        pass(&mut out, 1);
    }
    if sched.final_refine {
        out.push(Step::Final);
    }
    out
}

/// The rows of a level `height` rows high that each of `steps` computes in a band of rows
/// `rows` (from-to): the band's rows less the reach of that step and of all before it at each
/// side where the band is cut from the level (the bands paragraph of the module text). The
/// whole level is computed whole.
pub(crate) fn windows(steps: &[Step], (lo, hi): (u32, u32), height: u32) -> Vec<(u32, u32)> {
    let mut reach = 0u32;
    steps
        .iter()
        .map(|step| {
            reach = reach.saturating_add(step.reach());
            let from = if lo > 0 { lo.saturating_add(reach) } else { lo };
            let to = if hi < height { hi.saturating_sub(reach) } else { hi };
            (from, to.max(from))
        })
        .collect()
}

/// How the finest level of the propagation runs (dense §5.10 row "Tiles"; the bands paragraph of
/// the module text): the same result either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tiles {
    /// The level at once.
    #[default]
    Whole,
    /// In bands whose cores have this many rows (at least 1).
    Bands(u32),
}

impl Tiles {
    /// The bands of the depth tasks' smaller variants on a map `height` rows high: four cores of
    /// a quarter of the rows, so a band holds about the pixels of the level before, which runs
    /// whole. With its border ([`border`]: 109 rows at the default one pass, wider with more) a
    /// band holds at most 2/5 of a map of 1460 rows or more.
    pub fn quarters(height: u32) -> Self {
        Tiles::Bands(height.div_ceil(4).max(1))
    }
}

/// One band of a level: its core, whose result it gives, and its rows, the core with its border
/// (from-to).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Band {
    pub core: (u32, u32),
    pub rows: (u32, u32),
}

/// The rows past a band's core that a level with schedule `sched` reads: the reach of its steps
/// and of checks 1 to 5.
pub(crate) fn border(sched: Schedule) -> u32 {
    steps(sched, true).iter().map(|s| s.reach()).sum::<u32>().saturating_add(checks::LOCAL_REACH)
}

/// The bands of a level `height` rows high: one for [`Tiles::Whole`] (and a level no taller than
/// a core), else cores of `core` rows, each with `border` rows above and below.
pub(crate) fn bands(height: u32, tiles: Tiles, border: u32) -> Vec<Band> {
    match tiles {
        Tiles::Bands(core) if core.max(1) < height => {
            let core = core.max(1);
            (0..height.div_ceil(core))
                .map(|k| {
                    let (from, to) = (k * core, ((k + 1) * core).min(height));
                    Band {
                        core: (from, to),
                        rows: (from.saturating_sub(border), to.saturating_add(border).min(height)),
                    }
                })
                .collect()
        }
        _ => vec![Band { core: (0, height), rows: (0, height) }],
    }
}

/// The method's work on one level.
pub(crate) struct Work<'a> {
    pub level: &'a Level,
    pub ref_mips: &'a Mips,
    pub neighbours: &'a [Option<Neighbour<'a>>],
    pub planned: usize,
    pub ref_scale: f64,
    pub prop: Propagation,
    pub intervals: Vec<Option<Interval>>,
    pub seed: u32,
    /// The coarse prior (depth 0: none) and its tolerance; empty on the coarsest level.
    pub prior: Vec<f64>,
    pub tol: Vec<f64>,
    pub cos_init: f64,
    /// Pass B's geometric term ([`crate::pass_b`]); none in pass A.
    pub geometry: Option<&'a crate::pass_b::Geometry>,
    /// The rows of the level whose states, intervals and prior the work holds (from-to): the
    /// whole level, or a band of it ([`Tiles::Bands`]).
    pub rows: (u32, u32),
}

/// What a pixel's step reads besides the state: its index in the work's rows, interval and
/// patch.
struct Pixel {
    i: usize,
    x: u32,
    y: u32,
    iv: Interval,
    patch: Patch,
    /// A flat patch with a prior: hypotheses stay within three tolerances of it.
    held: bool,
}

impl Work<'_> {
    /// The neighbours pass `k` evaluates at a pixel whose plane has the inliers `kept`: those of
    /// the pass and these. A surface that only one neighbour sees too then keeps that neighbour
    /// in every pass; without it, the plane would be scored again by neighbours that do not see
    /// it, and lost, in three passes of four (pxc-vdui).
    fn subset(&self, k: u32, all: bool, kept: u16) -> u16 {
        evaluated(k, self.planned, all) | kept
    }

    fn width(&self) -> u32 {
        self.level.map.width
    }

    /// The pixels of the work's rows.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fn pixels(&self) -> usize {
        (self.rows.1 - self.rows.0) as usize * self.width() as usize
    }

    /// The index of pixel `(x, y)` of the level in the work's rows (`y` among them).
    fn local(&self, x: u32, y: u32) -> usize {
        (y - self.rows.0) as usize * self.width() as usize + x as usize
    }

    fn pixel(&self, x: u32, y: u32) -> Option<Pixel> {
        if !self.level.mask[y as usize * self.width() as usize + x as usize] {
            return None;
        }
        let i = self.local(x, y);
        let iv = self.intervals[i]?;
        let patch = patch(self.ref_mips, self.level.j, &self.level.image_view, self.level.s, x, y)?;
        let (prior, tol) = self.prior_of(i);
        let held = prior > 0.0 && tol > 0.0 && patch.sigma < self.prop.flat * self.ref_scale;
        Some(Pixel { i, x, y, iv, patch, held })
    }

    fn prior_of(&self, i: usize) -> (f64, f64) {
        if self.prior.is_empty() { (0.0, 0.0) } else { (self.prior[i], self.tol[i]) }
    }

    /// The score of plane (z, n) at the pixel: the combined cost over the neighbours of `subset`
    /// with the prior, and in pass B its geometric term added (only to a pixel with a
    /// photometric cost: the term never gives a pixel a cost).
    fn eval(&self, p: &Pixel, z: f64, n: &Vector3<f64>, subset: u16) -> Scored {
        self.scored(p, z, n, &self.costs(p, z, n, subset))
    }

    /// The cost of plane (z, n) at the pixel in each neighbour of `subset` (None: no cost).
    fn costs(&self, p: &Pixel, z: f64, n: &Vector3<f64>, subset: u16) -> [Option<f64>; MAX_NEIGHBOURS] {
        let (prior, tol) = self.prior_of(p.i);
        let near = prior > 0.0 && tol > 0.0 && (z - prior).abs() < 3.0 * tol;
        let flat = if near { 0.1 * self.prop.flat } else { self.prop.flat };
        let mut costs = [None; MAX_NEIGHBOURS];
        for (j, nb) in self.neighbours.iter().enumerate() {
            if subset & (1 << j) == 0 {
                continue;
            }
            let Some(nb) = nb else { continue };
            costs[j] = crate::cost::cost(&p.patch, nb, z, n, self.ref_scale, flat);
        }
        costs
    }

    /// [`Work::eval`] from the neighbours' costs of the plane.
    fn scored(&self, p: &Pixel, z: f64, n: &Vector3<f64>, costs: &[Option<f64>; MAX_NEIGHBOURS]) -> Scored {
        match combine(costs) {
            Some((c, inliers)) => {
                let photo = c * self.prior_factor_at(p, z);
                Scored { cost: photo + self.term(p, z, n), inliers, photo }
            }
            None => Scored { cost: f64::INFINITY, inliers: 0, photo: f64::INFINITY },
        }
    }

    fn prior_factor_at(&self, p: &Pixel, z: f64) -> f64 {
        let (prior, tol) = self.prior_of(p.i);
        prior_factor(z, prior, tol)
    }

    /// Pass B's geometric term of plane (z, n) at the pixel (0 in pass A).
    fn term(&self, p: &Pixel, z: f64, n: &Vector3<f64>) -> f64 {
        self.geometry.map_or(0.0, |g| g.term(f64::from(p.x), f64::from(p.y), z, n))
    }

    fn admitted(&self, p: &Pixel, z: f64, n: &Vector3<f64>) -> bool {
        if !(z.is_finite() && z > 0.0 && p.iv.za <= z && z <= p.iv.zb && n.dot(&p.patch.centre) < 0.0) {
            return false;
        }
        if p.held {
            let (prior, tol) = self.prior_of(p.i);
            return (z - prior).abs() <= 3.0 * tol;
        }
        true
    }

    /// Scores (z, n) and keeps it in `best` when admitted and strictly better.
    fn offer(&self, p: &Pixel, z: f64, n: &Vector3<f64>, subset: u16, best: &mut Hyp) {
        if !self.admitted(p, z, n) {
            return;
        }
        let s = self.eval(p, z, n, subset);
        if s.cost < best.cost {
            *best = s.hyp(z, *n);
        }
    }

    /// The depth of the plane of state `q` at pixel `(qx, qy)` on this pixel's ray.
    fn on_ray(&self, qx: u32, qy: u32, q: &Hyp, ray: &Vector3<f64>) -> f64 {
        let point = self.level.map.point(f64::from(qx), f64::from(qy), q.z);
        q.n.dot(&point) / q.n.dot(ray)
    }

    fn random_depth(&self, p: &Pixel, step: u32) -> f64 {
        let u = uniform(self.seed, p.x, p.y, step, P_DEPTH);
        if p.held {
            let (prior, tol) = self.prior_of(p.i);
            return prior + 3.0 * tol * (2.0 * u - 1.0);
        }
        1.0 / (1.0 / p.iv.hi + u * (1.0 / p.iv.lo - 1.0 / p.iv.hi))
    }

    fn random_normal(&self, p: &Pixel, step: u32) -> Vector3<f64> {
        let u = uniform(self.seed, p.x, p.y, step, P_NORMAL);
        let v = uniform(self.seed, p.x, p.y, step, P_NORMAL + 1);
        in_cap(&(-p.patch.centre.normalize()), self.cos_init, u, v)
    }

    /// The state at grid neighbour `(x + dx·g, y + dy·g)`, with its pixel, when it has a plane.
    /// A step reads only rows of the work ([`windows`]); one outside them has none.
    fn at(&self, state: &[Hyp], x: u32, y: u32, dx: i32, dy: i32, g: u32) -> Option<(u32, u32, Hyp)> {
        let (qx, qy) = (i64::from(x) + i64::from(dx * g as i32), i64::from(y) + i64::from(dy * g as i32));
        if qx < 0
            || qy < i64::from(self.rows.0)
            || qx >= i64::from(self.width())
            || qy >= i64::from(self.rows.1)
        {
            return None;
        }
        let q = state[self.local(qx as u32, qy as u32)];
        q.has().then_some((qx as u32, qy as u32, q))
    }

    /// The mean distance from the point of `h` at the pixel to the points of its four grid
    /// neighbours with a plane; the lateral footprint of the grid step without one.
    fn spacing(&self, state: &[Hyp], p: &Pixel, h: &Hyp, g: u32) -> f64 {
        let pt = self.level.map.point(f64::from(p.x), f64::from(p.y), h.z);
        let (mut sum, mut count) = (0.0, 0u32);
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            if let Some((qx, qy, q)) = self.at(state, p.x, p.y, dx, dy, g) {
                sum += (self.level.map.point(f64::from(qx), f64::from(qy), q.z) - pt).norm();
                count += 1;
            }
        }
        if count > 0 {
            sum / f64::from(count)
        } else {
            h.z * f64::from(g) / self.level.map.fx.abs().max(1e-12)
        }
    }

    /// Part (a) of pass `k` at pixel `(x, y)` of grid `g`.
    fn refine(&self, state: &[Hyp], x: u32, y: u32, g: u32, k: u32) -> Hyp {
        let i = self.local(x, y);
        let cur = state[i];
        let Some(p) = self.pixel(x, y) else { return NONE };
        let subset = self.subset(k, false, cur.inliers);
        let step = k * 4 + PART_REFINE;
        let mut best = NONE;
        if cur.has() {
            best = self.eval(&p, cur.z, &cur.n, subset).hyp(cur.z, cur.n);
        }
        let zr = self.random_depth(&p, step);
        let nr = self.random_normal(&p, step);
        self.offer(&p, zr, &nr, subset, &mut best);
        let ray = p.patch.centre;
        if cur.has() {
            let turn = Vector3::new(
                2.0 * uniform(self.seed, x, y, step, P_TURN) - 1.0,
                2.0 * uniform(self.seed, x, y, step, P_TURN + 1) - 1.0,
                2.0 * uniform(self.seed, x, y, step, P_TURN + 2) - 1.0,
            );
            let nt = (cur.n
                + turn.try_normalize(1e-12).unwrap_or_else(Vector3::zeros) * self.prop.perturb_normal)
                .try_normalize(1e-12)
                .unwrap_or(cur.n);
            self.offer(&p, zr, &nt, subset, &mut best);
            self.offer(&p, cur.z, &nt, subset, &mut best);
            // The normal of the points of this pixel and two adjacent ones.
            let pt = self.level.map.point(f64::from(x), f64::from(y), cur.z);
            let side = |a: (i32, i32), b: (i32, i32)| {
                self.at(state, x, y, a.0, a.1, g).or_else(|| self.at(state, x, y, b.0, b.1, g))
            };
            if let (Some((ax, ay, qa)), Some((bx, by, qb))) = (side((1, 0), (-1, 0)), side((0, 1), (0, -1))) {
                let a = self.level.map.point(f64::from(ax), f64::from(ay), qa.z) - pt;
                let b = self.level.map.point(f64::from(bx), f64::from(by), qb.z) - pt;
                if let Some(mut np) = a.cross(&b).try_normalize(1e-12) {
                    if np.dot(&ray) > 0.0 {
                        np = -np;
                    }
                    self.offer(&p, cur.z, &np, subset, &mut best);
                }
            }
            let d = self.spacing(state, &p, &cur, g);
            let zm = cur.z + self.prop.depth_step * d * (2.0 * uniform(self.seed, x, y, step, P_MOVE) - 1.0);
            self.offer(&p, zm, &nr, subset, &mut best);
            self.offer(&p, zm, &cur.n, subset, &mut best);
        }
        // The mean planes of the vertical and of the horizontal pair.
        for (a, b) in [((0, -1), (0, 1)), ((-1, 0), (1, 0))] {
            if let (Some((ax, ay, qa)), Some((bx, by, qb))) =
                (self.at(state, x, y, a.0, a.1, g), self.at(state, x, y, b.0, b.1, g))
            {
                let z = 0.5 * (self.on_ray(ax, ay, &qa, &ray) + self.on_ray(bx, by, &qb, &ray));
                if let Some(n) = (qa.n + qb.n).try_normalize(1e-12) {
                    self.offer(&p, z, &n, subset, &mut best);
                }
            }
        }
        best
    }

    /// The current plane scored again under `subset`, to be compared with planes scored under it.
    fn again(&self, p: &Pixel, cur: Hyp, subset: u16) -> Hyp {
        if cur.has() { self.eval(p, cur.z, &cur.n, subset).hyp(cur.z, cur.n) } else { cur }
    }

    /// Part (b) of pass `k`: the propagation at pixel `(x, y)` of grid `g`.
    fn propagate(&self, state: &[Hyp], x: u32, y: u32, g: u32, k: u32) -> Hyp {
        let i = self.local(x, y);
        let mut best = state[i];
        let Some(p) = self.pixel(x, y) else { return best };
        let mut subset = self.subset(k, false, best.inliers);
        let mut offered: [(f64, u8); POSITIONS.len()] = [(f64::INFINITY, 0); POSITIONS.len()];
        let mut count = 0;
        for (m, (dx, dy)) in POSITIONS.iter().enumerate() {
            if let Some((_, _, q)) = self.at(state, x, y, *dx, *dy, g)
                && q.cost.is_finite()
            {
                offered[count] = (q.cost, m as u8);
                count += 1;
            }
        }
        let offered = &mut offered[..count];
        offered.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // The planes are compared on one set: also the inliers of the cheapest offered plane.
        if let Some((_, m)) = offered.first()
            && let Some((_, _, q)) =
                self.at(state, x, y, POSITIONS[*m as usize].0, POSITIONS[*m as usize].1, g)
        {
            subset |= q.inliers;
        }
        if self.prop.joint_views {
            return self.propagate_joint(state, &p, offered, best, g, k, subset);
        }
        best = self.again(&p, best, subset);
        for (_, m) in offered.iter().take(OFFERED) {
            let (dx, dy) = POSITIONS[*m as usize];
            let Some((qx, qy, q)) = self.at(state, x, y, dx, dy, g) else { continue };
            let z = self.on_ray(qx, qy, &q, &p.patch.centre);
            self.offer(&p, z, &q.n, subset, &mut best);
        }
        best
    }

    /// The propagation step with the joint view selection (step 2 of the method): the offered
    /// planes that are admitted, each scored in every neighbour of `subset`; the views on which
    /// several of them agree get weights ([`joint_weights`]), and the plane with the lowest
    /// weighted mean (with the prior and pass B's term), the incumbent's included, wins. The winner
    /// keeps the K-best rule's cost and inliers (the stored ones, which the checks and the filter
    /// read). With no view selected the K-best rule ranks, as without the selection.
    #[allow(clippy::too_many_arguments)]
    fn propagate_joint(
        &self,
        state: &[Hyp],
        p: &Pixel,
        offered: &[(f64, u8)],
        mut best: Hyp,
        g: u32,
        k: u32,
        subset: u16,
    ) -> Hyp {
        let mut planes = [(0.0, Vector3::zeros()); OFFERED];
        let mut rows = [[None; MAX_NEIGHBOURS]; OFFERED];
        let mut n = 0;
        for (_, m) in offered.iter().take(OFFERED) {
            let (dx, dy) = POSITIONS[*m as usize];
            let Some((qx, qy, q)) = self.at(state, p.x, p.y, dx, dy, g) else { continue };
            let z = self.on_ray(qx, qy, &q, &p.patch.centre);
            if self.admitted(p, z, &q.n) {
                planes[n] = (z, q.n);
                rows[n] = self.costs(p, z, &q.n, subset);
                n += 1;
            }
        }
        let Some(w) = joint_weights(&rows[..n], subset, k) else {
            best = self.again(p, best, subset);
            for (row, (z, nrm)) in rows[..n].iter().zip(&planes) {
                let s = self.scored(p, *z, nrm, row);
                if s.cost < best.cost {
                    best = s.hyp(*z, *nrm);
                }
            }
            return best;
        };
        let weighted = |row: &[Option<f64>; MAX_NEIGHBOURS], z: f64, nrm: &Vector3<f64>| {
            let (mut sum, mut total) = (0.0, 0.0);
            for (c, w) in row.iter().zip(&w) {
                if *w > 0.0 {
                    sum += w * c.unwrap_or(JOINT_MISSING);
                    total += w;
                }
            }
            sum / total * self.prior_factor_at(p, z) + self.term(p, z, nrm)
        };
        let mut key = if best.has() {
            weighted(&self.costs(p, best.z, &best.n, subset), best.z, &best.n)
        } else {
            f64::INFINITY
        };
        let mut winner = None;
        for (c, (row, (z, nrm))) in rows[..n].iter().zip(&planes).enumerate() {
            let v = weighted(row, *z, nrm);
            if v < key {
                (key, winner) = (v, Some(c));
            }
        }
        if let Some(c) = winner {
            let (z, nrm) = planes[c];
            let s = self.scored(p, z, &nrm, &rows[c]);
            if s.cost.is_finite() {
                best = s.hyp(z, nrm);
            }
        }
        best
    }

    /// The fill of pixel `(x, y)` off the half grid before the full-grid passes, scored under
    /// pass `k`'s neighbours: its seeded plane, the plane of its block's half-grid pixel, and
    /// the mean plane of the surrounding half-grid pixels with a cost below 0.15.
    fn fill(&self, state: &[Hyp], x: u32, y: u32, k: u32) -> Hyp {
        let i = self.local(x, y);
        let cur = state[i];
        let Some(p) = self.pixel(x, y) else { return NONE };
        let subset = self.subset(k, false, cur.inliers);
        let ray = p.patch.centre;
        let mut best = NONE;
        if cur.has() {
            self.offer(&p, cur.z, &cur.n, subset, &mut best);
        }
        let (bx, by) = (x & !1, y & !1);
        if let Some((qx, qy, q)) = self.at(state, bx, by, 0, 0, 1) {
            let z = self.on_ray(qx, qy, &q, &ray);
            self.offer(&p, z, &q.n, subset, &mut best);
        }
        let (mut zs, mut ns, mut count) = (0.0, Vector3::zeros(), 0u32);
        for (dx, dy) in [(0, 0), (2, 0), (0, 2), (2, 2)] {
            if let Some((qx, qy, q)) = self.at(state, bx, by, dx, dy, 1)
                && q.cost < BAD_COST
            {
                zs += self.on_ray(qx, qy, &q, &ray);
                ns += q.n;
                count += 1;
            }
        }
        if count > 0
            && let Some(n) = ns.try_normalize(1e-12)
        {
            self.offer(&p, zs / f64::from(count), &n, subset, &mut best);
        }
        best
    }

    /// The final refinement of a level at pixel `(x, y)`: the current plane scored again, then
    /// eight depths about it with its normal (none on a flat patch); every neighbour on the
    /// finest level.
    fn final_refine(&self, state: &[Hyp], x: u32, y: u32, k: u32, all: bool) -> Hyp {
        let i = self.local(x, y);
        let cur = state[i];
        let Some(p) = self.pixel(x, y) else { return NONE };
        if !cur.has() {
            return cur;
        }
        let subset = self.subset(k, all, cur.inliers);
        let mut best = self.eval(&p, cur.z, &cur.n, subset).hyp(cur.z, cur.n);
        if p.patch.sigma < self.prop.flat * self.ref_scale {
            return best;
        }
        let d = self.spacing(state, &p, &cur, 1);
        for m in 0..8 {
            let z = cur.z + d * (f64::from(m) - 3.5) / 3.5;
            self.offer(&p, z, &cur.n, subset, &mut best);
        }
        best
    }

    /// The random start of a pixel of the coarsest level.
    fn start(&self, x: u32, y: u32) -> Hyp {
        let Some(p) = self.pixel(x, y) else { return NONE };
        let z = self.random_depth(&p, PART_START);
        let n = self.random_normal(&p, PART_START);
        if self.admitted(&p, z, &n) { Hyp { z, n, ..NONE } } else { NONE }
    }

    /// Runs the level's schedule from `state` (the coarsest level: none, so the random start) on
    /// the work's rows, each step on its window of them ([`windows`]).
    pub(crate) fn run(
        &self,
        mut state: Vec<Hyp>,
        sched: Schedule,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<Hyp>, Cancelled> {
        let w = self.width();
        let steps = steps(sched, sched.start);
        let windows = windows(&steps, self.rows, self.level.map.height);
        // The pass of the steps (it chooses the neighbours evaluated), and the colour of the
        // next propagation step.
        let (mut k, mut colour) = (0u32, 0u32);
        for (step, window) in steps.iter().zip(windows) {
            let snap = &*state;
            let pass = k;
            let done = match *step {
                Step::Start => {
                    rows(window, 1, cancelled, &|y| (0..w).map(|x| (x, self.start(x, y))).collect())?
                }
                Step::Refine(g) => rows(window, g, cancelled, &|y| {
                    (0..w).step_by(g as usize).map(|x| (x, self.refine(snap, x, y, g, pass))).collect()
                })?,
                Step::Propagate(g) => {
                    let c = colour;
                    let done = rows(window, g, cancelled, &|y| {
                        (0..w)
                            .step_by(g as usize)
                            .filter(|x| (x / g + y / g) % 2 == c)
                            .map(|x| (x, self.propagate(snap, x, y, g, pass)))
                            .collect()
                    })?;
                    colour = 1 - colour;
                    if colour == 0 {
                        k += 1;
                    }
                    done
                }
                Step::Fill => rows(window, 1, cancelled, &|y| {
                    (0..w)
                        .filter(|x| x % 2 == 1 || y % 2 == 1)
                        .map(|x| (x, self.fill(snap, x, y, pass)))
                        .collect()
                })?,
                Step::Final => rows(window, 1, cancelled, &|y| {
                    (0..w).map(|x| (x, self.final_refine(snap, x, y, pass, sched.finest))).collect()
                })?,
            };
            apply(&mut state, w, self.rows.0, done);
        }
        Ok(state)
    }
}

/// Runs pass A by propagation for one reference image of the plan. `reference` and `neighbours`
/// are the images at [`image_level`] of the plan's size (twice the map size; the map size at full
/// size, [`image_view`]), the neighbours in the plan's order (None: absent, with its
/// reason in `absent`). The values of the method are those of `params.method`, or its start
/// values when `params` names the sweep (the header always names the propagation). `cancelled`
/// is checked between rows.
pub fn pass_a(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    params: &DepthParams,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(DepthEstimate, SweepCounts), Cancelled> {
    pass_a_in(plan, view_plan, reference, neighbours, absent, params, Tiles::Whole, cancelled)
}

/// [`pass_a`] with the finest level run as `tiles` says (the bands paragraph of the module
/// text): the same estimate.
#[allow(clippy::too_many_arguments)]
pub fn pass_a_in(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    params: &DepthParams,
    tiles: Tiles,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(DepthEstimate, SweepCounts), Cancelled> {
    pass_a_with(plan, view_plan, reference, neighbours, absent, params, tiles, &mut |work, start, sched| {
        work.run(start, sched, cancelled)
    })
}

/// Solves one level, or a band of it, from its start: the CPU's [`Work::run`], or the GPU's.
/// It gives the states of the work's rows.
pub(crate) type Solve<'s, E> = dyn FnMut(&Work<'_>, Vec<Hyp>, Schedule) -> Result<Vec<Hyp>, E> + 's;

/// The kept states of a level that seed the next finer one: its view, the depths and normals of
/// its pixels (those of the pixels not kept are never read) and which are kept.
struct Before {
    view: DepthView,
    z: Vec<f64>,
    n: Vec<Vector3<f64>>,
    kept: Vec<bool>,
}

/// The stored layers of a level: depth, normal code, inlier bits and validity.
pub(crate) type Layers = (Vec<f32>, Vec<[i16; 2]>, Vec<u16>, Vec<bool>);

/// The stored layers of some pixels of a level, to write.
pub(crate) type LayersOf<'a> = (&'a mut [f32], &'a mut [[i16; 2]], &'a mut [u16], &'a mut [bool]);

/// The stored layers of `n` pixels with no depth.
pub(crate) fn layers(n: usize) -> Layers {
    (vec![0.0; n], vec![[0; 2]; n], vec![0; n], vec![false; n])
}

/// [`pass_a`] with the levels solved by `solve`, the finest one as `tiles` says: the levels,
/// their checks and seeds, and the estimate, the same for every device and every band.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pass_a_with<I: Image, E>(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &I,
    neighbours: &[Option<&I>],
    absent: Vec<Absent>,
    params: &DepthParams,
    tiles: Tiles,
    solve: &mut Solve<'_, E>,
) -> Result<(DepthEstimate, SweepCounts), E> {
    let prep = tracing::info_span!("pa.prep").entered();
    let (params, prop) = propagation_params(params);
    let map = view_plan.view;
    let images = Images::new(reference, neighbours, map, image_scale(plan.size_level), prop.min_side);
    let levels = &images.levels;
    let n = map.pixels();
    let mut counts = SweepCounts {
        in_view: levels[0].mask.iter().filter(|m| **m).count() as u64,
        ..SweepCounts::default()
    };
    let rotation = plan.volume.rotation();
    let usable = images.fits && neighbours.iter().any(Option::is_some) && rotation.is_ok();
    let rotation = rotation.unwrap_or_else(|_| UnitQuaternion::identity());
    let nbs = images.neighbours(reference, neighbours);
    let ref_scale = texture_scale(reference);
    let (finest_island, island) = params.filter.level_islands();
    drop(prep);
    // The finest level's stored layers, written band by band, and for its islands its depths and
    // what checks 1 to 5 kept of it: 0 not kept, 1 kept inside the work volume, 2 kept outside.
    let (mut depth, mut normal, mut inliers, mut valid) = layers(n);
    let (mut finest_z, mut finest_kept) = (Vec::new(), Vec::new());
    let mut coarse: [Option<EstimateLevel>; STORED_LEVELS - 1] = Default::default();
    if usable {
        let mut before: Option<Before> = None;
        for j in (0..levels.len()).rev() {
            let level = &levels[j];
            let w = level.map.width as usize;
            let sched = schedule(j, levels.len(), prop.passes);
            let bands = bands(level.map.height, if j == 0 { tiles } else { Tiles::Whole }, border(sched));
            if j == 0 {
                (finest_z, finest_kept) = (vec![0.0; n], vec![0u8; n]);
            }
            // The states that seed the next level, and the stored layers of a coarser level.
            let px = level.map.pixels();
            let mut next = (j > 0).then(|| Before {
                view: level.map,
                z: vec![0.0; px],
                n: vec![Vector3::zeros(); px],
                kept: vec![false; px],
            });
            let mut kept_layers = (j > 0 && j < STORED_LEVELS).then(|| layers(px));
            for band in bands {
                let rows = band.rows;
                let (st, prior, tol) = match &before {
                    Some(b) => {
                        let sd = tracing::info_span!("pa.seed").in_scope(|| {
                            seed_rows(&Field::whole(&b.view, &b.z, &b.n, &[]), &b.kept, &level.map, rows)
                        });
                        let st: Vec<Hyp> =
                            sd.z.iter()
                                .zip(&sd.n)
                                .map(|(z, n)| if *z > 0.0 { Hyp { z: *z, n: *n, ..NONE } } else { NONE })
                                .collect();
                        (st, sd.z, sd.tol)
                    }
                    None => (vec![NONE; (rows.1 - rows.0) as usize * w], Vec::new(), Vec::new()),
                };
                let work = Work {
                    level,
                    ref_mips: &images.ref_mips,
                    neighbours: &nbs,
                    planned: neighbours.len(),
                    ref_scale,
                    prop,
                    intervals: tracing::info_span!("pa.intervals")
                        .in_scope(|| intervals(plan, view_plan, &level.map, &rotation, rows)),
                    seed: view_seed(&view_plan.image, map.view, plan.size_level + j as u32),
                    prior,
                    tol,
                    cos_init: prop.init_cone_deg.to_radians().cos(),
                    geometry: None,
                    rows,
                };
                let out = solve(&work, st, sched)?;
                let fields = tracing::info_span!("pa.fields").entered();
                let z: Vec<f64> = out.par_iter().map(|h| h.z).collect();
                let nm: Vec<Vector3<f64>> = out.par_iter().map(|h| h.n).collect();
                let cost: Vec<f64> = out.par_iter().map(|h| h.cost).collect();
                let field = Field { view: &level.map, rows, z: &z, n: &nm, cost: &cost };
                drop(fields);
                // The core's states, in the band and in the level.
                let at = |row: u32| (row - rows.0) as usize * w;
                let (a, b) = (at(band.core.0), at(band.core.1));
                let core = &out[a..b];
                let to = band.core.0 as usize * w..band.core.1 as usize * w;
                if j == 0 {
                    let (kept, reasons) = tracing::info_span!("pa.check")
                        .in_scope(|| local(&field, &level.mask, prop.normal_deg, band.core));
                    let (inside, _) = inside_volume(&kept, core, &work.intervals[a..b]);
                    counts.swept += core.iter().filter(|h| h.cost.is_finite()).count() as u64;
                    for (c, r) in counts.checks.iter_mut().zip(reasons) {
                        *c += r;
                    }
                    finest_z[to.clone()].copy_from_slice(&z[a..b]);
                    for (f, (k, i)) in finest_kept[to.clone()].iter_mut().zip(kept.iter().zip(&inside)) {
                        *f = u8::from(*k) + u8::from(*k && !*i);
                    }
                    let _out = tracing::info_span!("pa.out").entered();
                    stored_into(
                        core,
                        &inside,
                        (
                            &mut depth[to.clone()],
                            &mut normal[to.clone()],
                            &mut inliers[to.clone()],
                            &mut valid[to],
                        ),
                    );
                    continue;
                }
                let (kept, _) = tracing::info_span!("pa.check")
                    .in_scope(|| check(&field, &level.mask, island, prop.normal_deg));
                let (inside, _) = inside_volume(&kept, core, &work.intervals[a..b]);
                // The stored levels hold the depths inside the work volume; the seed of the next
                // level keeps those outside it, so the finer level finds the same surface there.
                if let Some((d, nn, i, v)) = &mut kept_layers {
                    let _out = tracing::info_span!("pa.out").entered();
                    stored_into(
                        core,
                        &inside,
                        (&mut d[to.clone()], &mut nn[to.clone()], &mut i[to.clone()], &mut v[to.clone()]),
                    );
                }
                if let Some(next) = &mut next {
                    next.z[to.clone()].copy_from_slice(&z[a..b]);
                    next.n[to.clone()].copy_from_slice(&nm[a..b]);
                    next.kept[to].copy_from_slice(&kept);
                }
            }
            if let Some((depth, normal, inliers, valid)) = kept_layers {
                coarse[j - 1] = Some(EstimateLevel {
                    width: level.map.width,
                    height: level.map.height,
                    depth,
                    normal,
                    inliers,
                    valid,
                });
            }
            before = next;
        }
        // Check 6 of the finest level on the whole level, after its bands: the islands lose their
        // stored depth.
        let _islands = tracing::info_span!("pa.islands").entered();
        let mut keep: Vec<bool> = finest_kept.par_iter().map(|k| *k > 0).collect();
        let field = Field::whole(&levels[0].map, &finest_z, &[], &[]);
        counts.checks[Reason::Speckle as usize] += islands(&field, &mut keep, finest_island);
        (&mut depth, &mut normal, &mut inliers, &mut valid, &keep).into_par_iter().for_each(
            |(depth, normal, inliers, valid, keep)| {
                if !keep {
                    (*depth, *normal, *inliers, *valid) = (0.0, [0; 2], 0, false);
                }
            },
        );
        counts.outside = keep.iter().zip(&finest_kept).filter(|(k, f)| **k && **f == 2).count() as u64;
    }
    let _out = tracing::info_span!("pa.out").entered();
    // The coarser levels in order, up to the first the method did not solve.
    let coarse: Vec<EstimateLevel> = coarse.into_iter().map_while(|c| c).collect();
    counts.valid = valid.iter().filter(|v| **v).count() as u64;
    counts.with_normal = counts.valid;
    let outcome = if counts.valid > 0 {
        MapOutcome::Depth
    } else {
        let reason = if counts.in_view == 0 {
            "no_image_data"
        } else if !usable {
            "no_neighbour"
        } else {
            "no_support"
        };
        MapOutcome::Empty { reason: reason.into() }
    };
    let header = header(plan, view_plan, map, absent, &params, outcome, counts.valid, &depth, &valid, None);
    let view_mask = levels[0].mask.clone();
    Ok((DepthEstimate { header, view_mask, depth, normal, inliers, valid, coarse }, counts))
}

/// The images of a reference view as the method reads them: the mip pyramids of the reference
/// and of its neighbours (None: absent), and the levels of the map.
pub(crate) struct Images {
    pub ref_mips: Mips,
    pub mips: Vec<Option<Mips>>,
    pub levels: Vec<Level>,
    /// The reference image has `s` times the map's size.
    pub fits: bool,
}

impl Images {
    /// `s`: the image pixels of a map pixel ([`image_scale`]).
    pub fn new<I: Image>(
        reference: &I,
        neighbours: &[Option<&I>],
        map: DepthView,
        s: u32,
        min_side: u32,
    ) -> Self {
        // The pyramids of the reference and the neighbours side by side.
        let (ref_mips, mips): (Mips, Vec<Option<Mips>>) =
            rayon::join(|| reference.mips(), || neighbours.par_iter().map(|n| n.map(Image::mips)).collect());
        let levels = levels(map, reference, &ref_mips, s, min_side);
        let view = reference.view();
        let fits = (view.width / s, view.height / s) == (map.width, map.height);
        Self { ref_mips, mips, levels, fits }
    }

    /// The neighbours seen from the reference, in the plan's order (None: absent).
    pub fn neighbours<'m, I: Image>(
        &'m self,
        reference: &I,
        neighbours: &[Option<&I>],
    ) -> Vec<Option<Neighbour<'m>>> {
        neighbours
            .iter()
            .zip(&self.mips)
            .map(|(g, m)| {
                let g: &I = (*g)?;
                Some(Neighbour::new(&reference.view(), g.view(), m.as_ref()?, texture_scale(g)))
            })
            .collect()
    }
}

/// Writes the stored layers of a level's planes into the layers of the same pixels: depth,
/// normal code, inlier bits and validity of each kept pixel with a finite positive depth and at
/// least one inlier (a kept pixel always has a cost, so it has one); the others stay as they are.
pub(crate) fn stored_into(state: &[Hyp], keep: &[bool], (depth, normal, inliers, valid): LayersOf<'_>) {
    (depth, normal, inliers, valid).into_par_iter().zip(state.par_iter().zip(keep)).for_each(
        |((depth, normal, inliers, valid), (h, keep))| {
            let z = h.z as f32;
            if *keep && z.is_finite() && z > 0.0 && h.inliers != 0 {
                *depth = z;
                *normal = encode_normal([h.n.x, h.n.y, h.n.z]);
                *inliers = h.inliers;
                *valid = true;
            }
        },
    );
}

/// The intervals of every pixel of a level's map view. A ray that does not meet the work volume
/// has none. Else its admissible interval (the ray inside the work volume) bounds the depths it
/// stores, and its hypotheses may lie in that interval joined with the plan's proposal interval
/// (where the view's sparse points are, with the margin), where its random depths go (the
/// admissible interval when there is no proposal; the near end at least a thousandth of the far
/// end).
///
/// Why the search reaches past the work volume (pxc-sxa3): a pixel that sees a surface outside
/// the volume, with the search held inside it, takes the depth where the volume's face crosses
/// its ray, because the cost falls towards the surface beyond. Its neighbours do the same, so
/// the maps agree on a false surface on the face, the vote keeps it, and the cloud holds it. On
/// `gopro-415` (same input) the dim far passages past the region box made such a layer: 1.78 %
/// of the cloud's points inside the volume (pxc-jeyr), a median 0.05 units from a face of a
/// box 26 to 33 units wide, 1 to 15 % in front of the wall that the tie points and the
/// reference's maps hold behind it. Found past the volume, those pixels store no depth.
/// The pixels of the rows `rows` (from-to) only.
pub(crate) fn intervals(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    view: &DepthView,
    rotation: &UnitQuaternion<f64>,
    (from, to): (u32, u32),
) -> Vec<Option<Interval>> {
    use rayon::prelude::*;
    let w = view.width as usize;
    let first = from as usize * w;
    (first..to.min(view.height) as usize * w)
        .into_par_iter()
        .map(|i| {
            let d = view.ray((i % w) as f64, (i / w) as f64);
            let (ia, ib) = admissible(view, rotation, &plan.volume, &d)?;
            let (lo, hi) = view_plan.proposal.map(|[a, b]| (a, b)).filter(|(a, b)| a < b).unwrap_or((ia, ib));
            let (za, zb) = (ia.min(lo), ib.max(hi));
            Some(Interval { za, zb, lo: lo.max(hi * 1e-3), hi, ia, ib })
        })
        .collect()
}

/// The parameters of a propagation run: `params` with the propagation as its method (its start
/// values when `params` names the sweep), and the method's values.
pub fn propagation_params(params: &DepthParams) -> (DepthParams, Propagation) {
    let prop = match params.method {
        DepthMethod::Propagation(p) => p,
        DepthMethod::Sweep => Propagation::default(),
    };
    (DepthParams { method: DepthMethod::Propagation(prop), ..*params }, prop)
}

/// The updates of the rows of a grid (every `g`-th row), computed in parallel and given in row
/// order with their row.
type Rows = Vec<(u32, Vec<(u32, Hyp)>)>;

fn rows(
    (from, to): (u32, u32),
    g: u32,
    cancelled: &(dyn Fn() -> bool + Sync),
    row: &(dyn Fn(u32) -> Vec<(u32, Hyp)> + Sync),
) -> Result<Rows, Cancelled> {
    (from..to)
        .into_par_iter()
        .filter(|y| y % g == 0)
        .map(|y| if cancelled() { Err(Cancelled) } else { Ok((y, row(y))) })
        .collect()
}

/// Writes the updates of whole rows into the state of the rows from `first`.
fn apply(state: &mut [Hyp], w: u32, first: u32, rows: Rows) {
    for (y, row) in rows {
        for (x, s) in row {
            state[(y - first) as usize * w as usize + x as usize] = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::plan::plan;
    use crate::testkit::{TestCamera, TestScene, axis_box, image_id, index_of, plane_scene};

    fn params(size: DepthSize) -> DepthParams {
        DepthParams {
            method: DepthMethod::Propagation(Propagation::default()),
            ..DepthParams::with_settings(size, FilterStrength::KeepDetail)
        }
    }

    /// A pass A by propagation: the CPU's, or the GPU's in the tier-1 test.
    type PassA<'a> = &'a dyn Fn(
        &DepthPlan,
        &ViewPlan,
        &GreyView,
        &[Option<&GreyView>],
        &DepthParams,
    ) -> Result<(DepthEstimate, SweepCounts), String>;

    fn cpu(
        plan: &DepthPlan,
        vp: &ViewPlan,
        reference: &GreyView,
        neighbours: &[Option<&GreyView>],
        p: &DepthParams,
    ) -> Result<(DepthEstimate, SweepCounts), String> {
        pass_a(plan, vp, reference, neighbours, Vec::new(), p, &|| false).map_err(|e| e.to_string())
    }

    /// Runs pass A on view `image` and returns the estimate with (valid share of the pixels
    /// that see a surface, median relative depth error, 90th percentile, median normal error
    /// in degrees).
    fn run(
        scene: &TestScene,
        p: &DepthParams,
        image: usize,
        pass: PassA,
    ) -> Result<(DepthEstimate, [f64; 4]), String> {
        let plan = plan(&scene.scene(2), p).map_err(|e| e.to_string())?;
        let vp = plan.view_of(image_id(image).image).ok_or("no view plan")?;
        let greys: Vec<GreyView> = (0..scene.cameras.len())
            .map(|i| scene.grey(i, image_level(plan.size_level)))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let neighbours: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let (e, counts) = pass(&plan, vp, &greys[image], &neighbours, p)?;
        e.check().map_err(|e| e.to_string())?;
        let view = e.header.view;
        let (mut seen, mut errs, mut nerrs) = (0usize, Vec::new(), Vec::new());
        for i in 0..view.pixels() {
            let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
            let Some((z, n)) = scene.surface(&view, u, v) else { continue };
            seen += 1;
            if e.valid[i] {
                errs.push((f64::from(e.depth[i]) - z).abs() / z);
                let m = Vector3::from(parallaxcraft_artifact::depth::decode_normal(e.normal[i]));
                nerrs.push(m.dot(&n).clamp(-1.0, 1.0).acos().to_degrees());
            }
        }
        if errs.is_empty() {
            return Err(format!("no valid depth: {counts:?}"));
        }
        errs.sort_by(f64::total_cmp);
        nerrs.sort_by(f64::total_cmp);
        let at = |v: &[f64], q: f64| v[((v.len() - 1) as f64 * q) as usize];
        let stats = [errs.len() as f64 / seen as f64, at(&errs, 0.5), at(&errs, 0.9), at(&nerrs, 0.5)];
        Ok((e, stats))
    }

    /// The propagation converges to the true plane from random starts: share, depth and normal
    /// errors against the truth, and the header names the propagation.
    fn tilted_plane(pass: PassA) -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.4, (64, 48), 64.0);
        let (e, [share, med, p90, normal]) = run(&scene, &params(DepthSize::Full), 1, pass)?;
        eprintln!("tilted plane: share {share:.3} median {med:.4} p90 {p90:.4} normal {normal:.1}°");
        assert!(share > 0.6 && med < 0.01 && p90 < 0.03 && normal < 10.0);
        assert_eq!(e.header.kernel, crate::params::PROPAGATION_KERNEL);
        assert_eq!(DepthParams::from_canonical(&e.header.params), Ok(params(DepthSize::Full)));
        Ok(())
    }

    /// A surface past the work volume stores no depth, and none lands on the volume's face
    /// (pxc-sxa3: with the search held inside the volume, those pixels took the face's depth, a
    /// false surface that their neighbours agreed on). The plane's half inside the volume keeps
    /// its true depth.
    #[test]
    fn a_surface_past_the_work_volume_stores_no_depth() -> Result<(), String> {
        let mut scene = plane_scene(3, 3.0, 10.0, 0.4, (64, 48), 64.0);
        // The far face of the volume crosses the tilted plane at about its middle.
        scene.volume = axis_box([-20.0, -20.0, 5.0], [20.0, 20.0, 10.0]);
        let p = params(DepthSize::Full);
        let (e, _) = run(&scene, &p, 1, &cpu)?;
        let view = e.header.view;
        let w = view.width as usize;
        let rotation = scene.volume.rotation().map_err(|e| e.to_string())?;
        let (mut outside, mut stored_outside, mut on_face) = (0, 0, 0);
        let (mut inside, mut errs) = (0, Vec::new());
        for i in 0..view.pixels() {
            let (u, v) = ((i % w) as f64, (i / w) as f64);
            let Some((z, _)) = scene.surface(&view, u, v) else { continue };
            let Some((_, ib)) = admissible(&view, &rotation, &scene.volume, &view.ray(u, v)) else {
                continue;
            };
            let d = f64::from(e.depth[i]);
            if e.valid[i] && (d - ib).abs() < 0.01 * ib && (z - ib).abs() > 0.03 * ib {
                on_face += 1;
            }
            if z > ib * 1.03 {
                outside += 1;
                stored_outside += usize::from(e.valid[i]);
            } else if z < ib * 0.97 {
                inside += 1;
                if e.valid[i] {
                    errs.push((d - z).abs() / z);
                }
            }
        }
        errs.sort_by(f64::total_cmp);
        eprintln!(
            "outside {outside} stored {stored_outside}, on the face {on_face}; inside {inside} kept {} median {:.4}",
            errs.len(),
            errs.get(errs.len() / 2).copied().unwrap_or(f64::NAN)
        );
        assert!(outside > 300 && inside > 300, "the face cuts the plane: {outside} {inside}");
        assert_eq!(on_face, 0, "no depth on the face where the surface lies past it");
        assert!(stored_outside * 50 < outside, "past the volume: {stored_outside} of {outside} stored");
        assert!(errs.len() * 2 > inside && errs[errs.len() / 2] < 0.01, "inside: {} of {inside}", errs.len());
        Ok(())
    }

    #[test]
    fn propagation_recovers_a_tilted_plane() -> Result<(), String> {
        tilted_plane(&cpu)
    }

    /// A surface that one neighbour alone sees too, the last of the planned list, gets its depth
    /// where the other neighbours see something else (pxc-vdui: evaluated in one pass of four, the
    /// true plane lost to false matches in the others).
    fn one_late_neighbour(pass: PassA) -> Result<(), String> {
        let scene = plane_scene(7, 1.0, 10.0, 0.4, (64, 48), 64.0);
        let mut other = plane_scene(7, 1.0, 10.0, 0.4, (64, 48), 64.0);
        other.quads[0].seed = 12;
        let level = image_level(params(DepthSize::Full).size.level());
        let elsewhere: Vec<GreyView> =
            (0..7).map(|i| other.grey(i, level)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
        let last_alone = |plan: &DepthPlan,
                          vp: &ViewPlan,
                          reference: &GreyView,
                          neighbours: &[Option<&GreyView>],
                          p: &DepthParams| {
            let mut alone: Vec<Option<&GreyView>> =
                vp.neighbours.iter().map(|n| elsewhere.get(index_of(n))).collect();
            assert!(alone.len() > 4, "a neighbour past the three of every pass");
            if let (Some(to), Some(from)) = (alone.last_mut(), neighbours.last()) {
                *to = *from;
            }
            pass(plan, vp, reference, &alone, p)
        };
        let (_, [share, med, p90, _]) = run(&scene, &params(DepthSize::Full), 3, &last_alone)?;
        eprintln!("one late neighbour: share {share:.3} median {med:.4} p90 {p90:.4}");
        assert!(share > 0.5 && med < 0.01 && p90 < 0.03, "share {share} median {med} p90 {p90}");
        Ok(())
    }

    #[test]
    fn a_surface_one_late_neighbour_sees_keeps_its_depth() -> Result<(), String> {
        one_late_neighbour(&cpu)
    }

    /// The tall narrow scene of the bands test: an oblique plane with a nearer quad in front of
    /// part of it (a depth edge on rows and columns), seen by two cameras side by side, with levels
    /// down to 12 pixels (two levels).
    fn tall_scene() -> (TestScene, DepthParams) {
        let mut scene = plane_scene(2, 0.25, 10.0, 0.3, (24, 470), 300.0);
        scene.quads.push(crate::testkit::Quad {
            origin: Vector3::new(-0.15, -2.0, 6.0),
            u: Vector3::new(0.3, 0.0, 0.0),
            v: Vector3::new(0.0, 4.5, 0.0),
            seed: 31,
            cell: 0.04,
        });
        let p = DepthParams {
            method: DepthMethod::Propagation(Propagation { min_side: 12, ..Propagation::default() }),
            ..params(DepthSize::Full)
        };
        (scene, p)
    }

    /// The finest level in bands gives the whole level's estimate and counts bit for bit (dense
    /// §5.10 row "Tiles"; the bands paragraph of the module text), with the border of the level's
    /// schedule and of checks 1 to 5 and the islands on the whole level: three bands, the middle
    /// one cut above and below, the seams across the plane, the quad and its edges.
    #[test]
    fn tiled_depth_matches_whole_image_depth() -> Result<(), String> {
        let (scene, p) = tall_scene();
        let core = 160;
        let border = border(schedule(0, 2, 1));
        let cut = bands(470, Tiles::Bands(core), border);
        assert!(cut.len() == 3 && cut[1].rows.0 > 0 && cut[1].rows.1 < 470, "{cut:?}");
        let run_tiles = |tiles: Tiles| {
            let counts = std::cell::Cell::new(SweepCounts::default());
            let pass = |plan: &DepthPlan,
                        vp: &ViewPlan,
                        reference: &GreyView,
                        neighbours: &[Option<&GreyView>],
                        p: &DepthParams| {
                let out = pass_a_in(plan, vp, reference, neighbours, Vec::new(), p, tiles, &|| false)
                    .map_err(|e| e.to_string())?;
                counts.set(out.1);
                Ok(out)
            };
            run(&scene, &p, 0, &pass).map(|(e, stats)| (e, stats, counts.get()))
        };
        let (whole, [share, ..], counts) = run_tiles(Tiles::Whole)?;
        let (banded, _, banded_counts) = run_tiles(Tiles::Bands(core))?;
        // Two cameras overlap on about half of this narrow view.
        assert!(share > 0.2, "the whole level finds the surfaces: {share}");
        assert!(whole == banded, "the bands give another estimate");
        assert_eq!(counts, banded_counts);
        Ok(())
    }

    /// At half size the patches come from the images at twice the map size (the photo here) and
    /// the levels go down to the smallest side: the plane comes out as at full size. The estimate keeps the two
    /// coarser levels on the stored levels' grid, on the plane too, and they survive its
    /// container (the vote filter reads them).
    #[test]
    fn half_size_recovers_the_plane() -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.4, (256, 192), 256.0);
        let p = DepthParams {
            method: DepthMethod::Propagation(Propagation { min_side: 24, ..Propagation::default() }),
            ..params(DepthSize::Half)
        };
        let (e, [share, med, p90, normal]) = run(&scene, &p, 1, &cpu)?;
        eprintln!("half size: share {share:.3} median {med:.4} p90 {p90:.4} normal {normal:.1}°");
        assert_eq!((e.header.view.width, e.header.view.height), (128, 96));
        assert!(share > 0.6 && med < 0.01 && p90 < 0.03 && normal < 10.0);
        let sizes: Vec<(u32, u32)> = e.coarse.iter().map(|c| (c.width, c.height)).collect();
        assert_eq!(sizes, [(64, 48), (32, 24)]);
        for (k, c) in e.coarse.iter().enumerate() {
            let view = e.header.view.at_level(k as u32 + 1, c.width, c.height);
            let mut errs: Vec<f64> = (0..c.depth.len())
                .filter(|i| c.valid[*i])
                .filter_map(|i| {
                    let (u, v) = ((i % c.width as usize) as f64, (i / c.width as usize) as f64);
                    let (z, _) = scene.surface(&view, u, v)?;
                    Some((f64::from(c.depth[i]) - z).abs() / z)
                })
                .collect();
            errs.sort_by(f64::total_cmp);
            assert!(errs.len() * 2 > c.depth.len() && errs[errs.len() / 2] < 0.01, "level {}", k + 1);
        }
        let (name, bytes) = e.encode().map_err(|e| e.to_string())?;
        assert_eq!(DepthEstimate::decode(&name, &bytes).map_err(|e| e.to_string())?, e);
        Ok(())
    }

    /// The steps read only the state before them, and the random numbers depend on the proposal
    /// identity alone: the same bytes on one thread and on several.
    #[test]
    fn the_result_does_not_depend_on_the_threads() -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.4, (64, 48), 64.0);
        let p = params(DepthSize::Full);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e| e.to_string())?;
        let four = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|e| e.to_string())?;
        let (a, _) = one.install(|| run(&scene, &p, 1, &cpu))?;
        let (b, _) = four.install(|| run(&scene, &p, 1, &cpu))?;
        assert_eq!(a, b);
        Ok(())
    }

    /// The propagation with levels down to `min_side` pixels a side, normals checked within 60°:
    /// the tests on it are about the levels, and the default 32° also removes correct pixels of
    /// the weak-texture plane whose normals are off (valid 0.79 there, 0.94 at 60°).
    fn levels_to(min_side: u32) -> DepthParams {
        DepthParams {
            method: DepthMethod::Propagation(Propagation {
                min_side,
                normal_deg: 60.0,
                ..Propagation::default()
            }),
            ..params(DepthSize::Full)
        }
    }

    /// Weak texture (row "Weak texture", DP-012): on a plane whose texture cells are 32 pixels at
    /// the map size, a 5 × 5 patch is nearly a ramp that matches at many depths. One level finds
    /// the plane on less of the view, with depths and normals off (measured: valid 0.83, p90 of
    /// the relative error 0.071, normals 15° off); the levels down to 8 pixels, where the texture
    /// is fine, converge through the start and the prior of each finer level (0.94, 0.024, 7°).
    /// A prior or start that does nothing leaves the second like the first.
    #[test]
    fn the_multi_scale_start_converges_on_weak_texture() -> Result<(), String> {
        let mut scene = plane_scene(3, 3.0, 10.0, 0.4, (64, 48), 64.0);
        scene.quads[0].cell *= 16.0;
        let failed = [0.0, 1.0, 1.0, 90.0];
        let one = run(&scene, &levels_to(64), 1, &cpu).map(|(_, s)| s).unwrap_or(failed);
        let (_, many) = run(&scene, &levels_to(8), 1, &cpu)?;
        eprintln!("weak texture: one level {one:.4?}, levels {many:.4?}");
        assert!(many[0] > 0.9 && many[2] < 0.035 && many[3] < 10.0, "{many:?}");
        assert!(one[0] < many[0] - 0.08 && one[2] > 2.0 * many[2], "one level found the plane: {one:?}");
        Ok(())
    }

    /// The prior never gives depth to a pixel with no photometric cost: in a block painted flat in
    /// the reference photo no pixel whose patch lies inside it has a depth, though the coarser
    /// levels' prior lies about it; the pixels away from it keep theirs.
    #[test]
    fn the_prior_gives_no_depth_to_a_flat_patch() -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.4, (64, 48), 64.0);
        let p = levels_to(16);
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let greys: Vec<GreyView> =
            (0..3).map(|i| scene.grey(i, 0)).collect::<Result<_, _>>().map_err(|e| e.to_string())?;
        let mut reference = greys[1].clone();
        let inside = |x: usize, y: usize| (24..40).contains(&x) && (16..32).contains(&y);
        for (i, g) in reference.grey.iter_mut().enumerate() {
            if inside(i % 64, i / 64) {
                *g = 120.0;
            }
        }
        let neighbours: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let (e, _) = cpu(&plan, vp, &reference, &neighbours, &p)?;
        let (mut flat, mut around, mut kept) = (0, 0, 0);
        for (i, valid) in e.valid.iter().enumerate() {
            let (x, y) = (i % 64, i / 64);
            // The patch (5 × 5, or 6 × 6 of image pixels) lies inside the block.
            if x >= 3 && y >= 3 && (x - 3..=x + 3).all(|a| (y - 3..=y + 3).all(|b| inside(a, b))) {
                flat += usize::from(*valid);
            } else if !(20..44).contains(&x) || !(12..36).contains(&y) {
                around += 1;
                kept += usize::from(*valid);
            }
        }
        assert_eq!(flat, 0, "a flat patch got depth");
        assert!(kept * 10 > around * 6, "{kept} of {around} around the block");
        Ok(())
    }

    #[test]
    fn camera_inside_the_volume_finds_a_near_oblique_surface() -> Result<(), String> {
        inside(&cpu)
    }

    fn inside(pass: PassA) -> Result<(), String> {
        // The sweep's case: the cameras inside the work volume, the plane tilted 50° near them.
        let mut scene = plane_scene(3, 0.6, 2.0, 50f64.to_radians(), (64, 48), 64.0);
        scene.volume = axis_box([-40.0, -40.0, -5.0], [40.0, 40.0, 60.0]);
        scene.cameras.iter_mut().for_each(|c| {
            *c = TestCamera::look_at(
                c.pose.centre(),
                c.pose.centre() + Vector3::z(),
                -Vector3::y(),
                c.f,
                c.width,
                c.height,
            )
        });
        let (_, [share, med, p90, _]) = run(&scene, &params(DepthSize::Full), 1, pass)?;
        eprintln!("inside: share {share:.3} median {med:.4} p90 {p90:.4}");
        assert!(share > 0.5 && med < 0.02 && p90 < 0.06);
        Ok(())
    }

    #[test]
    fn a_wide_neighbour_gives_depth_all_around_a_fisheye() -> Result<(), String> {
        wide_neighbour(&cpu)
    }

    /// An outer virtual view of one fisheye of the room matched against the other fisheye alone, read
    /// through its stereographic view ([`crate::view::WIDE_VIEW`]): the true depth, ahead of the
    /// photo's image plane and behind it (pxc-irnb).
    fn wide_neighbour(pass: PassA) -> Result<(), String> {
        let text = |e: crate::view::ViewError| e.to_string();
        let scene = crate::testkit::fisheye_room();
        let p = params(DepthSize::Full);
        let plan = plan(&scene.scene(4), &p).map_err(|e| e.to_string())?;
        let level = image_level(plan.size_level);
        // The view that looks farthest back.
        let ahead = |v: &DepthView| (crate::view::from_physical(v).inverse() * Vector3::z()).z;
        let vp = plan
            .views_of(image_id(0).image)
            .min_by(|a, b| ahead(&a.view).total_cmp(&ahead(&b.view)).then(a.view.view.cmp(&b.view.view)))
            .ok_or("no view plan")?;
        let reference = scene.grey_in(0, &vp.view, level).map_err(text)?;
        let other = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let pose = crate::view::physical_pose(&other.view);
        let wide = crate::view::neighbour_view(
            &vp.view,
            vp.proposal,
            &plan.volume,
            &other.camera,
            pose,
            level,
            true,
        )
        .map_err(text)?;
        let grey = scene.grey_in(1, &wide, level).map_err(text)?;
        let views: Vec<Option<&GreyView>> =
            vp.neighbours.iter().map(|n| (index_of(n) == 1).then_some(&grey)).collect();
        let (e, _) = pass(&plan, vp, &reference, &views, &p)?;
        let truth = scene.truth_estimate_of(&plan, vp, &p).ok_or("no truth map")?;
        let w = vp.view.width as usize;
        let (mut seen, mut errs, mut behind) = (0usize, Vec::new(), 0usize);
        for i in (0..truth.valid.len()).filter(|i| truth.valid[*i]) {
            seen += 1;
            if e.valid[i] {
                errs.push((e.depth[i] - truth.depth[i]).abs() / truth.depth[i]);
                let ray = crate::view::physical_ray(&vp.view, (i % w) as f64, (i / w) as f64);
                behind += usize::from(ray.z < 0.0);
            }
        }
        errs.sort_by(f32::total_cmp);
        let share = errs.len() as f64 / seen as f64;
        let median = errs.get(errs.len() / 2).copied().unwrap_or(f32::MAX);
        eprintln!("wide neighbour: share {share:.3} of {seen}, median {median:.4}, {behind} behind");
        assert!(share > 0.4 && median < 0.03 && behind > 1000);
        Ok(())
    }

    /// Tier 1 (plans/speed.md §S4 "C5 depth maps"): the truth thresholds of the cases above with
    /// the propagation on the GPU of the node. `Swarm/jobs.py run --gpu -- cargo test -p
    /// parallaxcraft-mvs --features gpu --lib gpu_propagation -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_propagation_meets_the_truth_thresholds() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let gpu = |plan: &DepthPlan,
                   vp: &ViewPlan,
                   reference: &GreyView,
                   nb: &[Option<&GreyView>],
                   p: &DepthParams| {
            let (reference, nb) = crate::gpu::check::packed(reference, nb);
            let images = crate::gpu::propagate::DeviceImages::of(
                &runner,
                &reference,
                &nb.iter().map(Option::as_ref).collect::<Vec<_>>(),
            )
            .map_err(|e| e.to_string())?;
            crate::gpu::propagate::pass_a(
                &runner,
                &mut || Ok::<_, parallaxcraft_gpu::GpuError>(&runner),
                plan,
                vp,
                &images,
                Vec::new(),
                p,
                crate::gpu::Passes::Paced,
                &cancel,
            )
            .map(|(e, c, _)| (e, c))
            .map_err(|e| e.to_string())
        };
        tilted_plane(&gpu)?;
        one_late_neighbour(&gpu)?;
        wide_neighbour(&gpu)?;
        inside(&gpu)
    }

    /// Tier 1 (pxc-diy0): an atlas cut into pieces and pixel buffers in row regions of their own
    /// give the same estimate, bit for bit, as the whole atlas and buffers: the cuts that keep a 53
    /// MP photo at 1/2, or a 24 MP one at full size, within the baseline's texture side, binding
    /// and buffer change nothing but the layout. So do the slots of a depth task group, whole or
    /// cut.
    /// `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-mvs --features gpu --lib
    /// gpu_propagation -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_propagation_cut_to_small_limits_gives_the_same_estimate() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        let cancel = std::sync::atomic::AtomicBool::new(false);
        // The images at 1/2 are 256 × 192 (atlases of 256 × 288: 3 × 3 pieces of a side of 100);
        // the finest map is 128 × 96, whose states pass a buffer of 20 rows and their reach: five
        // regions, each with halos from its neighbours.
        let fits = [
            crate::gpu::propagate::Fit::of(&runner),
            crate::gpu::propagate::Fit { side: 100, binding: (20 + 2 * 34) * 128 * 16 + 512 },
        ];
        let scene = plane_scene(3, 3.0, 10.0, 0.4, (256, 192), 256.0);
        let p = DepthParams {
            method: DepthMethod::Propagation(Propagation { min_side: 24, ..Propagation::default() }),
            ..params(DepthSize::Half)
        };
        let mut out = Vec::new();
        for fit in fits {
            let gpu = |plan: &DepthPlan,
                       vp: &ViewPlan,
                       reference: &GreyView,
                       nb: &[Option<&GreyView>],
                       p: &DepthParams| {
                let (reference, nb) = crate::gpu::check::packed(reference, nb);
                let mut all = vec![Some(reference)];
                all.extend(nb);
                let views: Vec<_> = all.iter().map(|v| v.as_ref().map(crate::cost::Image::view)).collect();
                let images = crate::gpu::propagate::DeviceImages::read_within(
                    &runner,
                    &views,
                    |z| Ok::<_, parallaxcraft_gpu::GpuError>(all[z].clone()),
                    fit,
                )
                .map_err(|e| e.to_string())?;
                crate::gpu::propagate::pass_a(
                    &runner,
                    &mut || Ok::<_, parallaxcraft_gpu::GpuError>(&runner),
                    plan,
                    vp,
                    &images,
                    Vec::new(),
                    p,
                    crate::gpu::Passes::Paced,
                    &cancel,
                )
                .map(|(e, c, _)| (e, c))
                .map_err(|e| e.to_string())
            };
            let (e, [share, med, _, _]) = run(&scene, &p, 1, &gpu)?;
            eprintln!("{fit:?}: share {share:.3} median {med:.4}");
            out.push(e);
        }
        assert!(out[0] == out[1], "the cut estimate differs from the whole one");
        // A depth task group (pxc-diy0): the images in slots of one atlas of 17, written over
        // what earlier views left there, each image's atlas at its slot's first layer.
        for fit in fits {
            let group: std::cell::RefCell<Option<crate::gpu::propagate::GroupImages>> = Default::default();
            let gpu = |plan: &DepthPlan,
                       vp: &ViewPlan,
                       reference: &GreyView,
                       nb: &[Option<&GreyView>],
                       p: &DepthParams| {
                let (reference, nb) = crate::gpu::check::packed(reference, nb);
                let mut all = vec![Some(reference)];
                all.extend(nb);
                let views: Vec<_> = all.iter().flatten().map(crate::cost::Image::view).collect();
                let mut group = group.borrow_mut();
                // A first group of images that fills every slot, then this view's in the
                // slots from the last down: none at layer 0, the reference past the first.
                let images = group.get_or_insert_with(|| {
                    crate::gpu::propagate::GroupImages::new_within(&runner, 17, &views, fit).unwrap()
                });
                for slot in 0..17 {
                    images
                        .put(&runner, slot, 100 + slot, all[slot % 2].as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                }
                let mut slots = Vec::new();
                for (z, image) in all.iter().enumerate() {
                    slots.push(match image {
                        Some(image) => {
                            images.put(&runner, 16 - z, z, image).map_err(|e| e.to_string())?;
                            Some((z, 16 - z))
                        }
                        None => None,
                    });
                }
                let mask = crate::cost::Image::mask(all[0].as_ref().unwrap());
                let device = images.images(&slots, mask).map_err(|e| e.to_string())?;
                crate::gpu::propagate::pass_a(
                    &runner,
                    &mut || Ok::<_, parallaxcraft_gpu::GpuError>(&runner),
                    plan,
                    vp,
                    &device,
                    Vec::new(),
                    p,
                    crate::gpu::Passes::Paced,
                    &cancel,
                )
                .map(|(e, c, _)| (e, c))
                .map_err(|e| e.to_string())
            };
            let (e, _) = run(&scene, &p, 1, &gpu)?;
            assert!(e == out[0], "the estimate of a group in {fit:?} differs from the view's own");
        }
        Ok(())
    }

    /// Tier 1: the finest level in bands on the GPU gives the whole level's estimate and counts
    /// bit for bit, with each band's states in one buffer and cut into row regions of 20 rows
    /// with their halos (the CPU's case, [`tiled_depth_matches_whole_image_depth`]). `Swarm/jobs.py
    /// run --gpu -- cargo test -p parallaxcraft-mvs --features gpu --lib gpu_tiled_depth --
    /// --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_tiled_depth_matches_whole_image_depth() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let (scene, p) = tall_scene();
        let whole = crate::gpu::propagate::Fit::of(&runner);
        let fits = [whole, crate::gpu::propagate::Fit { binding: (20 + 2 * 34) * 24 * 16 + 512, ..whole }];
        let mut out = Vec::new();
        for fit in fits {
            for tiles in [Tiles::Whole, Tiles::Bands(160)] {
                let counts = std::cell::Cell::new(SweepCounts::default());
                let gpu = |plan: &DepthPlan,
                           vp: &ViewPlan,
                           reference: &GreyView,
                           nb: &[Option<&GreyView>],
                           p: &DepthParams| {
                    let (reference, nb) = crate::gpu::check::packed(reference, nb);
                    let mut all = vec![Some(reference)];
                    all.extend(nb);
                    let views: Vec<_> =
                        all.iter().map(|v| v.as_ref().map(crate::cost::Image::view)).collect();
                    let images = crate::gpu::propagate::DeviceImages::read_within(
                        &runner,
                        &views,
                        |z| Ok::<_, parallaxcraft_gpu::GpuError>(all[z].clone()),
                        fit,
                    )
                    .map_err(|e| e.to_string())?;
                    let (e, c, _) = crate::gpu::propagate::pass_a_in(
                        &runner,
                        &mut || Ok::<_, parallaxcraft_gpu::GpuError>(&runner),
                        plan,
                        vp,
                        &images,
                        Vec::new(),
                        p,
                        tiles,
                        crate::gpu::Passes::Paced,
                        &cancel,
                    )
                    .map_err(|e| e.to_string())?;
                    counts.set(c);
                    Ok((e, c))
                };
                let (e, [share, ..]) = run(&scene, &p, 0, &gpu)?;
                eprintln!("{fit:?} {tiles:?}: share {share:.3}");
                out.push((fit, tiles, e, counts.get()));
            }
        }
        let (_, _, e, c) = &out[0];
        for (fit, tiles, e2, c2) in &out[1..] {
            assert!(e2 == e && c2 == c, "{fit:?} {tiles:?}: another estimate than the whole level's");
        }
        Ok(())
    }

    /// Tier 1 (pxc-bojt): a 24 MP photo at 1/2 with 16 neighbours holds no more device memory
    /// on the GPU than its task reserves ([`crate::gpu::propagate::gpu_memory`]), so the tasks
    /// that admission lets in flight stay within the node's budget. Release:
    /// `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-mvs --features gpu --release --lib
    /// gpu_propagation_at_24_mp -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_propagation_at_24_mp_fits_its_reservation() -> Result<(), String> {
        gpu_propagation_fits_its_reservation((5712, 4284), 4600.0, DepthSize::Half, Tiles::Whole)
    }

    /// Tier 1 (pxc-diy0): a 24 MP photo at full size runs on the GPU of the baseline: its map of
    /// 24.5 MP has states of 391 MB, past one buffer of the baseline (256 MiB), so the level runs
    /// in row regions with buffers of their own, and it holds no more device memory than its task
    /// reserves. Before, the task ran its CPU variant. Release, alone in its GPU job: `Swarm/jobs.py
    /// run --gpu -- cargo test -p parallaxcraft-mvs --features gpu --release --lib
    /// gpu_propagation_at_24_mp_full -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_propagation_at_24_mp_full_runs_past_one_buffer() -> Result<(), String> {
        gpu_propagation_fits_its_reservation((5712, 4284), 4600.0, DepthSize::Full, Tiles::Whole)
    }

    /// Tier 1 (pxc-mg9v): the same map with its finest level in bands, as the smaller GPU variant
    /// of a depth task runs it, holds no more device memory than that variant reserves
    /// ([`crate::gpu::propagate::gpu_memory_in_bands`]). Release, alone in its GPU job:
    /// `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-mvs --features gpu --release --lib
    /// gpu_propagation_at_24_mp_full -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_propagation_at_24_mp_full_in_bands_fits_its_reservation() -> Result<(), String> {
        gpu_propagation_fits_its_reservation((5712, 4284), 4600.0, DepthSize::Full, Tiles::quarters(4284))
    }

    /// Tier 1 (pxc-diy0): a 53.5 MP photo (8448 × 6336, as `fullframe-2047`'s) at 1/2 runs on the
    /// GPU of the baseline: its atlas of 8448 × 9504 texels is cut into pieces within the texture
    /// side, its 13.4 MP states (214 MB) are in row regions within the storage binding, and
    /// it holds no more device memory than its task reserves. Before, the task ran its CPU
    /// variant. Release, alone in its GPU job (about ten minutes): `Swarm/jobs.py run --gpu --
    /// cargo test -p parallaxcraft-mvs --features gpu --release --lib gpu_propagation_at_53_mp --
    /// --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_propagation_at_53_mp_runs_within_the_baseline() -> Result<(), String> {
        gpu_propagation_fits_its_reservation((8448, 6336), 6800.0, DepthSize::Half, Tiles::Whole)
    }

    /// The propagation on the GPU of the middle one of 17 cameras of `size` pixels and `focal`
    /// in a row before a tilted plane (every one sees the others: 16 neighbours) at `depth`, its
    /// finest level as `tiles` says: the device's peak within the task's reservation, and a map
    /// with valid pixels.
    #[cfg(feature = "gpu")]
    fn gpu_propagation_fits_its_reservation(
        size: (u32, u32),
        focal: f64,
        depth: DepthSize,
        tiles: Tiles,
    ) -> Result<(), String> {
        // pxc-hvyo: the scene and the packing run on the CPU, which takes hours at opt-level 0
        // (the Mac run stopped after 2 h); release takes 90 s. These cases are release-only.
        if cfg!(debug_assertions) {
            eprintln!("SKIPPED: a 24 MP case on the CPU part is release-only; add --release");
            return Ok(());
        }
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let scene = plane_scene(17, 0.25, 10.0, 0.3, size, focal);
        let p = params(depth);
        let plan = plan(&scene.scene(256), &p).map_err(|e| e.to_string())?;
        let image = 8;
        let vp = plan.view_of(image_id(image).image).ok_or("no view plan")?;
        assert_eq!(vp.neighbours.len(), 16, "the reservation's case: 16 neighbours");
        let mut images = vec![image];
        images.extend(vp.neighbours.iter().map(index_of));
        let greys: Vec<(usize, GreyView)> = images
            .iter()
            .map(|&i| scene.grey(i, image_level(plan.size_level)).map(|g| (i, g)))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let grey = |i: usize| greys.iter().find(|(j, _)| *j == i).map(|(_, g)| g);
        let neighbours: Vec<Option<&GreyView>> = vp.neighbours.iter().map(|n| grey(index_of(n))).collect();
        let (reference, neighbours) =
            crate::gpu::check::packed(grey(image).ok_or("no reference")?, &neighbours);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        runner.reset_peak();
        let images = crate::gpu::propagate::DeviceImages::of(
            &runner,
            &reference,
            &neighbours.iter().map(Option::as_ref).collect::<Vec<_>>(),
        )
        .map_err(|e| e.to_string())?;
        let (e, _, _) = crate::gpu::propagate::pass_a_in(
            &runner,
            &mut || Ok::<_, parallaxcraft_gpu::GpuError>(&runner),
            &plan,
            vp,
            &images,
            Vec::new(),
            &p,
            tiles,
            crate::gpu::Passes::Paced,
            &cancel,
        )
        .map_err(|e| e.to_string())?;
        let map = u64::from(vp.view.width) * u64::from(vp.view.height);
        let s = image_scale(plan.size_level);
        let reserved = match tiles {
            Tiles::Whole => crate::gpu::propagate::gpu_memory(map, s),
            Tiles::Bands(_) => crate::gpu::propagate::gpu_memory_in_bands(map, s),
        };
        let peak = runner.peak_bytes();
        let valid = e.valid.iter().filter(|v| **v).count() as f64 / e.valid.len() as f64;
        eprintln!(
            "map {} x {}: device peak {:.2} GB, reserved {:.2} GB; valid {valid:.3}",
            vp.view.width,
            vp.view.height,
            peak as f64 / 1e9,
            reserved as f64 / 1e9
        );
        assert!(peak <= reserved, "the task held {peak} bytes on the device and reserved {reserved}");
        assert!(valid > 0.3, "the propagation ran: {valid}");
        Ok(())
    }
}
