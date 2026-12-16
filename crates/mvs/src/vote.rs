//! The sum vote of the filter (dense §5.10 row "Filter"; pxc-i7nj): every stored level of a pass
//! A map is voted on by its planned neighbours' maps, and a pixel stays when the sum of the votes
//! reaches [`SumVote::keep`].
//!
//! # Method
//!
//! A pass A map by propagation holds three levels: the map size and the propagation's own results
//! at 1/2 and 1/4 of it ([`DepthEstimate::coarse`]), each with the inlier bits of its last
//! evaluation. Each of these levels L of the reference is voted on alone:
//!
//! 1. **Sample radius** r of a valid pixel: the largest 3D distance to its 4 valid side pixels,
//!    at least one lateral footprint (z / √(fx fy)) and at most [`DepthParams::radius_cap`] of
//!    them (√10).
//! 2. **Votes.** The pixel's point P goes into each neighbour j. Behind j or outside its raster:
//!    no vote. Else j's depth D at the nearest pixel is taken from j's finest level down, the
//!    first level with a depth there, with its radius r_j scaled to level L (× 2^(L − l)).
//!    With Z the depth of P in j and t = [`SumVote::tolerance`] × max(r, r_j) ([`SumVote::radius`]
//!    can take the smaller instead: then a noisy pixel, whose radius is large, needs a neighbour
//!    depth close to its own): D > Z + t *intersects* (j sees past P), D ≥ Z − t *supports*,
//!    else *short* (j's surface lies in front of P); no level with a depth there: *no depth*.
//! 3. **Weights** by the pixel's inlier bit of j on level L: a strong vote when set, a weak one
//!    otherwise ([`SumVote`]: +100/+15, −50/−15, −50/−5, −50/0).
//! 4. **Occlusion.** Every valid pixel of every level of j goes into the reference at level L;
//!    each of the 2 × 2 reference pixels around where it lands whose depth lies more than
//!    t = tolerance × max(r, r_q) behind it gets [`SumVote::occlusion`] (−12 when j is an inlier
//!    of that pixel, else −4): j saw a surface in front of the reference's depth on its ray.
//! 5. **Decision**: a sum below [`SumVote::keep`] (1) deletes the pixel.
//! 6. **Islands**: 4-connected islands of at most [`FilterStrength::vote_islands`] kept pixels
//!    (6 at keep detail) are deleted on every level; no depth test.
//! 7. **Mean depth** ([`SumVote::average`]; [`Average::First`], the default, below). A kept
//!    pixel takes the mean of its depth and the depths of the neighbours that support it, each
//!    weighted by one over its sample radius ([`Average::Kept`]). The
//!    neighbour's depth is read between the four pixels around the place (inverse depth; on the
//!    tangent plane of the nearest one where they are not all of one surface), and its point
//!    comes to the pixel's ray along the pixel's tangent plane. The normal, the confidence and
//!    which pixels stay do not change.
//!
//!    The maps of two images have independent noise, and the vote has already found where they
//!    agree, so the mean costs one more lookup. Measured (pxc-pl30, the C5 judge; single depth →
//!    mean): `synthetic-ring24` against exact truth, error median 0.0189 → 0.0114 % and 90 %
//!    0.101 → 0.070 % at 1/2, 0.0204 → 0.0139 % and 0.142 → 0.099 % at 1/4; `phone-28` at 1/2
//!    against the reference's mesh, far share 8.51 → 5.02 % (the reference 8.44), median 0.60 →
//!    0.39 cells, coverage 64.5 → 65.1 %. Variants not kept, offline on the same maps (far
//!    share; the method there 5.08 %): the neighbour's nearest pixel (5.30 %, but the ring's
//!    median 0.0142 → 0.0337 % at 1/4: off by the slope over half a pixel); inlier neighbours
//!    only (6.07 %); neighbours with a normal within 37° only (5.81 %); equal weights (5.09 %,
//!    ring median 0.0160 % at 1/4). With the mean a tolerance of 2.5 radii gives coverage 67.5 %
//!    at a far share of 5.83 % and slightly higher ring errors: 1.8 stays, accuracy first.
//!    The mean does not shift the surface: on the board of `phone-42-checker` the maps lie
//!    0.072 mm behind it with single depths and 0.068 mm with the mean (pxc-d33j). Also not kept,
//!    offline on the same board: the median of the samples (0.015 mm less deep, but the 90 % error
//!    0.571 → 0.585 mm, and no gain on the globe) and a Huber mean (0.012 mm, the same).
//!
//! **The vote at the mean depth** ([`Average::First`], pxc-561t). Steps 2 and 3 run three times on
//! a pixel. First at its own depth, as above: that sum and the number of neighbours with no depth at
//! its place decide whether the pixel may be kept at all ([`SumVote::own_least`],
//! [`SumVote::empty_least`]). Then with the wider tolerance [`SumVote::mean_tolerance`], whose
//! supporting neighbours give the pixel its mean depth as in step 7. Last at that mean depth, with
//! the tolerance [`SumVote::mean_vote_tolerance`]: its sum, with the occlusion sum of step 4 (made
//! at the pixel's own depth), decides step 5, and a kept pixel keeps the mean depth.
//!
//! Why: on `gopro-415` the coverage of the reference's mesh trailed the reference's on surfaces
//! that few maps see (far from the cameras, at grazing angles), where the maps' depths scatter
//! more than a sample radius: the true neighbours of such a pixel vote "intersects" or "short",
//! and the vote deleted it. Every change of the keep rule alone (a wider tolerance, one side of
//! it, the occlusion's tolerance, the weights) traded coverage against far pixels at the same rate
//! on `gopro-415` and on `phone-28`, and the pixels it gained looked alike near and far by their
//! ballots, angles, radii and islands. Averaging first brings a noisy pixel to the surface its
//! neighbours agree on before it is judged; the vote at its own depth keeps out what its
//! neighbours strongly contradict there, unless at least [`SumVote::empty_least`] of them have no
//! depth at the place, which on `gopro-415` marks the surfaces few maps see and on `phone-28` is
//! rare. The measured gains are at [`SumVote::mean_vote_tolerance`].
//!
//! A neighbour image with several views (virtual views of a fisheye or a wide image) votes
//! through the owner view of the point, and only its owner view's pixels occlude; a pixel of a
//! reference view whose place another view of its image owns is not kept (dense §5.10 "Virtual
//! views"). Normals take no part. The votes read the neighbours' unfiltered maps, so a map's result does
//! not depend on the order the maps are filtered in (the reference reads a neighbour that may be
//! filtered already, and two of its runs differ: clean spec of C5 §3); the sums are integers, so
//! the parallel scatter of step 4 gives the same bytes on every run.
//!
//! Why the levels and the lookup down them: a neighbour's finest level has holes where its
//! coarser levels still hold the surface; a pixel that projects into such a hole found no
//! evidence in the evidence vote of level 0 (35–47 % of the sample-neighbour pairs on
//! `phone-28`, pxc-07qz).
//!
//! [`FilterStrength::vote_islands`]: crate::params::FilterStrength::vote_islands
//! [`DepthParams::radius_cap`]: crate::params::DepthParams::radius_cap

use std::sync::atomic::{AtomicI32, Ordering};

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthMap, DepthView, STORED_LEVELS, decode_normal,
};
use rayon::prelude::*;

use crate::filter::{FilterCounts, assemble, kept_level};
use crate::params::{Average, DepthParams, SumVote};
use crate::plan::{DepthPlan, ViewPlan};

mod wide;

/// One level of a pass A map as the vote reads it: arrays row by row over the level's view. A
/// reference level holds the sample radius of each valid pixel (step 1 of the method); a
/// neighbour level makes the radius of a pixel when a test needs it.
#[derive(Clone, Debug)]
pub struct Level<'a> {
    pub view: DepthView,
    pub depth: &'a [f32],
    /// The normal codes ([`decode_normal`]), in the view frame.
    pub normal: &'a [[i16; 2]],
    pub inliers: &'a [u16],
    pub valid: &'a [bool],
    /// The radius cap, in lateral footprints.
    pub cap: f64,
    /// √(fx fy): a depth over it is the pixel's lateral footprint.
    focal: f64,
    /// The depth and the sample radius of each pixel of a reference level (0 and 0 where not
    /// valid), side by side: the occlusion reads both at places all over the level. Empty for a
    /// neighbour level.
    pub samples: Vec<[f32; 2]>,
}

impl<'a> Level<'a> {
    /// The level of these arrays; `reference`: with the radius of every valid pixel.
    pub fn new(
        view: DepthView,
        depth: &'a [f32],
        normal: &'a [[i16; 2]],
        inliers: &'a [u16],
        valid: &'a [bool],
        cap: f64,
        reference: bool,
    ) -> Self {
        let focal = (view.fx * view.fy).sqrt();
        let mut level = Self { view, depth, normal, inliers, valid, cap, focal, samples: Vec::new() };
        if reference {
            let mut samples = vec![[0f32; 2]; view.pixels()];
            samples.par_chunks_mut(level.width().max(1)).enumerate().for_each(|(y, out)| {
                for (x, o) in out.iter_mut().enumerate() {
                    if let Some(z) = level.depth_at(x, y) {
                        *o = [z as f32, level.sample_radius(x, y, z) as f32];
                    }
                }
            });
            level.samples = samples;
        }
        level
    }

    fn width(&self) -> usize {
        self.view.width as usize
    }

    /// The valid depth at pixel `(x, y)`, if any (`(x, y)` inside the level).
    fn depth_at(&self, x: usize, y: usize) -> Option<f64> {
        let i = y * self.width() + x;
        (self.valid[i] && self.depth[i] > 0.0).then(|| f64::from(self.depth[i]))
    }

    /// The sample radius of the valid pixel `(x, y)` at depth `z`: the largest 3D distance to its
    /// valid side pixels, at least one lateral footprint and at most `cap` of them.
    fn sample_radius(&self, x: usize, y: usize, z: f64) -> f64 {
        let p = self.view.point(x as f64, y as f64, z);
        let footprint = z / self.focal;
        let (w, h) = (self.width(), self.view.height as usize);
        let mut far: f64 = 0.0;
        for (ax, ay) in [(x + 1, y), (x.wrapping_sub(1), y), (x, y + 1), (x, y.wrapping_sub(1))] {
            if ax < w
                && ay < h
                && let Some(d) = self.depth_at(ax, ay)
            {
                far = far.max((self.view.point(ax as f64, ay as f64, d) - p).norm_squared());
            }
        }
        far.sqrt().max(footprint).min(self.cap * footprint)
    }

    /// The smallest and the largest [`Self::sample_radius`] a pixel at depth `z` can have: where
    /// both decide a test alike, the test needs no radius (most of the votes).
    fn radius_bounds(&self, z: f64) -> (f64, f64) {
        let footprint = z / self.focal;
        let most = self.cap * footprint;
        (footprint.min(most), most)
    }
}

/// The largest whole number at most `v` (`f64::floor` is a library call on the baseline x86-64
/// target, and this runs for every neighbour pixel and level).
fn floor(v: f64) -> i64 {
    let t = v as i64;
    t - i64::from(t as f64 > v)
}

/// The levels of a pass A map: the map size, then [`DepthEstimate::coarse`] (none for a sweep).
/// Level l + 1 is the view of [`DepthView::at_level`], so its pixel of a position `(u, v)` of
/// the map size is `⌊(u + 0.5) / 2^l⌋` (the pyramid convention, exact).
/// `reference`: the levels of the map voted on, with their radii.
pub fn levels(e: &DepthEstimate, cap: f64, reference: bool) -> Vec<Level<'_>> {
    let view = e.header.view;
    let mut out = vec![Level::new(view, &e.depth, &e.normal, &e.inliers, &e.valid, cap, reference)];
    for (k, c) in e.coarse.iter().enumerate() {
        let lv = view.at_level(k as u32 + 1, c.width, c.height);
        out.push(Level::new(lv, &c.depth, &c.normal, &c.inliers, &c.valid, cap, reference));
    }
    out
}

/// The outcome of the vote on one level, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelCounts {
    /// Valid pixels of the pass A level.
    pub estimated: u64,
    /// Pixels with a sum of at least 200 (two strong supports' worth): a report class only.
    pub good: u64,
    /// Other pixels with a sum that keeps them.
    pub norm: u64,
    /// Pixels the sum deletes.
    pub bad: u64,
    /// Kept pixels deleted as islands.
    pub islands: u64,
    /// Pixels kept.
    pub kept: u64,
}

impl LevelCounts {
    /// The vote's counts of two parts of a level (before step 6: no islands, none kept yet).
    fn add(self, b: Self) -> Self {
        Self {
            estimated: self.estimated + b.estimated,
            good: self.good + b.good,
            norm: self.norm + b.norm,
            bad: self.bad + b.bad,
            islands: 0,
            kept: 0,
        }
    }
}

/// The vote of one level: which pixels stay, the confidence of each (1 + the supporting
/// neighbours, 0 where not kept), its depth (0 where not kept), and the counts.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelVote {
    pub keep: Vec<bool>,
    pub confidence: Vec<u8>,
    pub depth: Vec<f32>,
    pub counts: LevelCounts,
}

/// The transform of points from the camera frame of `from` to that of `to`: `R x + t`.
pub(crate) fn relative(from: &DepthView, to: &DepthView) -> (Matrix3<f64>, Vector3<f64>) {
    let r = (to.pose.rotation * from.pose.rotation.inverse()).to_rotation_matrix().into_inner();
    (r, to.pose.translation - r * from.pose.translation)
}

/// The pixel of level `l` at the position `(u, v)` of the map size, if inside the level.
fn pixel_at(level: &Level<'_>, l: usize, u: f64, v: f64) -> Option<usize> {
    let s = f64::from(1u32 << l);
    let (x, y) = ((u + 0.5) / s, (v + 0.5) / s);
    // The cast of a value not below 0 is its floor.
    (x >= 0.0 && y >= 0.0 && x < f64::from(level.view.width) && y < f64::from(level.view.height))
        .then(|| y as usize * level.width() + x as usize)
}

/// The maps of one neighbour image: per view, its [`levels`] (empty: absent). A photo has one
/// view; a fisheye or a wide image its virtual views, of which the owner of a point gives the
/// image's vote ([`crate::view::owner_view`]: one vote per physical image).
pub type Image<'a> = Vec<Vec<Level<'a>>>;

/// The owner view of a scene point among the views of an image, with the point in its frame: the
/// one view of a photo (no raster test here), else [`crate::view::owner_view`].
fn owner(views: &[DepthView], x: &Vector3<f64>) -> Option<(usize, Vector3<f64>)> {
    match views {
        [one] => Some((0, one.pose.scene_to_camera(x))),
        _ => crate::view::owner_view(views, x),
    }
}

/// The sum vote of every level of `reference` (its [`levels`]) against the planned neighbour
/// images (plan order, the order of the inlier bits), with island removal of at most `islands`
/// pixels (0: none). `own`: the views of the reference image when it has several (the reference
/// is view `own.1`); a pixel whose place another view owns is not kept, so one physical pixel
/// never gives two depths. One vote per level of the reference.
pub fn vote(
    reference: &[Level<'_>],
    neighbours: &[Image<'_>],
    own: Option<(&[DepthView], usize)>,
    vote: &SumVote,
    islands: usize,
) -> Vec<LevelVote> {
    vote_on(wide::simd(), reference, neighbours, own, vote, islands)
}

/// [`vote`] with this vector unit (None: the scalar rule alone; the same bytes).
fn vote_on(
    simd: Option<wide::Simd>,
    reference: &[Level<'_>],
    neighbours: &[Image<'_>],
    own: Option<(&[DepthView], usize)>,
    vote: &SumVote,
    islands: usize,
) -> Vec<LevelVote> {
    let Some(r0) = reference.first() else { return Vec::new() };
    let views: Vec<Vec<DepthView>> =
        neighbours.iter().map(|nb| nb.iter().map(|v| v[0].view).collect()).collect();
    // Step 4: the occlusion scatter of every level of every neighbour into every level of the
    // reference: each neighbour pixel is moved once, to its position at the map size.
    let occlusion_span = tracing::info_span!("vote.occlusion").entered();
    let occlusion: Vec<Vec<AtomicI32>> =
        reference.iter().map(|r| (0..r.view.pixels()).map(|_| AtomicI32::new(0)).collect()).collect();
    let front = simd.map(|simd| (simd, wide::Front::new(reference, vote.tolerance)));
    for (j, nb) in neighbours.iter().enumerate() {
        scatter_image(front.as_ref(), reference, &occlusion, vote, j, nb, &views[j]);
    }
    drop(occlusion_span);
    let _levels = tracing::info_span!("vote.levels").entered();
    // The transform into a neighbour with one view; one with several goes by the owner rule.
    let rel: Vec<Option<(Matrix3<f64>, Vector3<f64>)>> =
        neighbours.iter().map(|nb| (nb.len() == 1).then(|| relative(&r0.view, &nb[0][0].view))).collect();
    let ctx = Context { simd, neighbours, views: &views, rel: &rel, own, vote, islands };
    reference.iter().zip(&occlusion).enumerate().map(|(l, (r, occ))| vote_level(r, l, occ, &ctx)).collect()
}

/// Step 4 for neighbour image `j` (its views' [`levels`] `nb`, the views `views`): every valid
/// pixel of every level of each view that owns its point, into every level of the reference.
fn scatter_image(
    front: Option<&(wide::Simd, wide::Front)>,
    reference: &[Level<'_>],
    occlusion: &[Vec<AtomicI32>],
    vote: &SumVote,
    j: usize,
    nb: &[Vec<Level<'_>>],
    views: &[DepthView],
) {
    let Some(r0) = reference.first() else { return };
    for (k, q) in nb.iter().enumerate().flat_map(|(k, levels)| levels.iter().map(move |q| (k, q))) {
        let to = relative(&q.view, &r0.view);
        let scatter = Scatter { reference, occlusion, vote, q, to, bit: 1 << j };
        (0..q.view.height as usize).into_par_iter().for_each_init(
            || (Vec::new(), Vec::new()),
            |(valid, some), y| {
                valid.clear();
                valid.extend((0..q.width()).filter(|x| q.depth_at(*x, y).is_some()).map(|x| x as u32));
                // Of an image with several views, only the owner view of the point speaks.
                if views.len() > 1 {
                    valid.retain(|x| {
                        let x = *x as usize;
                        q.depth_at(x, y).is_some_and(|d| {
                            let p = q.view.pose.camera_to_scene(&q.view.point(x as f64, y as f64, d));
                            owner(views, &p).map(|o| o.0) == Some(k)
                        })
                    });
                }
                let may = match front {
                    Some((simd, front)) => {
                        some.clear();
                        front.candidates(*simd, q, y, &scatter.to, &r0.view, valid, some);
                        &*some
                    }
                    None => &*valid,
                };
                for x in may {
                    scatter.pixel(*x as usize, y);
                }
            },
        );
    }
}

/// What gives the maps of neighbour image `j` (plan order) to a vote that holds one image at a
/// time ([`vote_by_image`]): the maps of its views in the plan's order of its views, empty when
/// the image is absent.
pub type ReadImage<'r, E> = dyn Fn(usize) -> Result<Vec<DepthEstimate>, E> + Sync + 'r;

/// Calls `f` with each image `0..images` in order, as `read` gives it, until `f` or a read
/// fails. The next image is read on a thread of its own while `f` runs, so the reads overlap the
/// votes and at most two images are held at once (the GPU form, [`crate::gpu::vote`], too).
pub(crate) fn each_image<E: Send>(
    images: usize,
    read: &ReadImage<'_, E>,
    mut f: impl FnMut(usize, Vec<DepthEstimate>) -> Result<(), E>,
) -> Result<(), E> {
    std::thread::scope(|s| {
        let spawn = |j: usize| s.spawn(move || read(j));
        let mut next = (images > 0).then(|| spawn(0));
        for j in 0..images {
            let Some(reading) = next.take() else { break };
            let maps = reading.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
            next = (j + 1 < images).then(|| spawn(j + 1));
            f(j, maps)?;
        }
        Ok(())
    })
}

/// What the vote gathers for a reference pixel while the neighbour images come one at a time
/// ([`vote_by_image`]): the sum of its ballots (without the occlusion), the neighbours that
/// support it, those with no depth at its place, whether the vote at its own depth leaves it to
/// the vote at its mean depth ([`Average::First`]), and the sum and the weight of its mean
/// (step 7).
#[derive(Clone, Copy, Debug)]
struct Tally {
    sum: i32,
    supports: u16,
    empty: u8,
    open: bool,
    mean: [f64; 2],
}

impl Tally {
    /// Before any neighbour: the mean's weight starts at the pixel's own, 1.
    const START: Self = Self { sum: 0, supports: 0, empty: 0, open: false, mean: [0.0, 1.0] };
}

/// [`vote`] with the neighbour images read one at a time by `read` (`images` of them, plan
/// order): the same votes with at most two neighbour images in memory in place of all of them
/// (the filter's smaller variant, pxc-mg9v; dense §5.10 row "Tiles": a neighbour is read whole,
/// in bounded parts). In place of a row's ballots it keeps a [`Tally`] of each reference pixel
/// (24 bytes) between the images. Each pixel takes the same steps on the same numbers in the
/// same order as in [`vote`], each neighbour's part of its mean added in plan order; only its
/// integer sums gather in another order. With [`Average::First`] each image is read twice: the
/// vote at the mean depth needs the mean over every neighbour first.
pub fn vote_by_image<E: Send>(
    reference: &[Level<'_>],
    images: usize,
    read: &ReadImage<'_, E>,
    own: Option<(&[DepthView], usize)>,
    vote: &SumVote,
    islands: usize,
) -> Result<Vec<LevelVote>, E> {
    by_image_on(wide::simd(), reference, images, read, own, vote, islands)
}

/// The [`levels`] of the maps of a neighbour image's views, the views, and the transform into the
/// image from the reference's level `r0` when it has one view.
type ImageLevels<'a> = (Vec<Vec<Level<'a>>>, Vec<DepthView>, Option<(Matrix3<f64>, Vector3<f64>)>);

fn image_of<'a>(maps: &'a [DepthEstimate], r0: &Level<'_>) -> ImageLevels<'a> {
    let levels: Vec<Vec<Level<'a>>> = maps.iter().map(|e| levels(e, r0.cap, false)).collect();
    let views: Vec<DepthView> = levels.iter().map(|v| v[0].view).collect();
    let rel = (levels.len() == 1).then(|| relative(&r0.view, &levels[0][0].view));
    (levels, views, rel)
}

/// [`vote_by_image`] with this vector unit (None: the scalar rule alone; the same bytes).
fn by_image_on<E: Send>(
    simd: Option<wide::Simd>,
    reference: &[Level<'_>],
    images: usize,
    read: &ReadImage<'_, E>,
    own: Option<(&[DepthView], usize)>,
    vote: &SumVote,
    islands: usize,
) -> Result<Vec<LevelVote>, E> {
    let Some(r0) = reference.first() else { return Ok(Vec::new()) };
    let occlusion: Vec<Vec<AtomicI32>> =
        reference.iter().map(|r| (0..r.view.pixels()).map(|_| AtomicI32::new(0)).collect()).collect();
    let mut tally: Vec<Vec<Tally>> = reference.iter().map(|r| vec![Tally::START; r.view.pixels()]).collect();
    let front = simd.map(|simd| (simd, wide::Front::new(reference, vote.tolerance)));
    // The tolerance of the supports the mean is over: the vote's own with [`Average::Kept`] (the
    // supports that keep the pixel), the wider one with [`Average::First`].
    let mean = match vote.average {
        Average::Off => None,
        Average::Kept => Some(vote.tolerance),
        Average::First => Some(vote.mean_tolerance),
    };
    // The first pass: the occlusion, the vote at the pixel's own depth, and each neighbour's part
    // of the mean.
    each_image(images, read, |j, maps| {
        let (levels, views, rel) = image_of(&maps, r0);
        if levels.is_empty() {
            return Ok(());
        }
        let nb = Neighbour { levels: &levels, views: &views, rel: rel.as_ref() };
        scatter_image(front.as_ref(), reference, &occlusion, vote, j, &levels, &views);
        for (l, (r, tally)) in reference.iter().zip(&mut tally).enumerate() {
            tally.par_chunks_mut(r.width().max(1)).enumerate().for_each_init(
                Ballots::default,
                |on, (y, row)| {
                    fill_row(r, y, own, on, |x| (row[x].sum, row[x].supports, row[x].empty));
                    nb.cast(simd, r, l, j, on, vote);
                    for n in 0..on.column.len() {
                        let t = &mut row[on.column[n] as usize];
                        (t.sum, t.supports, t.empty) = (on.sum[n], on.supports[n], on.empty[n]);
                    }
                    let Some(tolerance) = mean else { return };
                    if vote.average == Average::First {
                        // The supports of the wider tolerance, this neighbour's alone.
                        on.sum.fill(0);
                        on.supports.fill(0);
                        nb.cast(simd, r, l, j, on, &SumVote { tolerance, ..*vote });
                    }
                    for n in (0..on.column.len()).filter(|n| on.supports[*n] & (1 << j) != 0) {
                        let x = on.column[n] as usize;
                        let p = Vector3::new(on.x[n], on.y[n], on.z[n]);
                        if let Some((w, step)) =
                            nb.mean_term(r, l, &Tangent::of(r, x, y), &p, on.radius[n], tolerance)
                        {
                            let m = &mut row[x].mean;
                            m[0] += w * step;
                            m[1] += w;
                        }
                    }
                },
            );
        }
        Ok(())
    })?;
    if vote.average == Average::First {
        // Whether the vote at the own depth leaves the pixel open; the sums start again.
        for (tally, occlusion) in tally.iter_mut().zip(&occlusion) {
            tally.par_iter_mut().zip(occlusion.par_iter()).for_each(|(t, o)| {
                let sum = o.load(Ordering::Relaxed) + t.sum;
                t.open = sum >= vote.own_least || u32::from(t.empty) >= vote.empty_least;
                (t.sum, t.supports) = (0, 0);
            });
        }
        // The second pass: the vote at the mean depth.
        let at_mean = SumVote { tolerance: vote.mean_vote_tolerance, ..*vote };
        each_image(images, read, |j, maps| {
            let (levels, views, rel) = image_of(&maps, r0);
            if levels.is_empty() {
                return Ok(());
            }
            let nb = Neighbour { levels: &levels, views: &views, rel: rel.as_ref() };
            for (l, (r, tally)) in reference.iter().zip(&mut tally).enumerate() {
                tally.par_chunks_mut(r.width().max(1)).enumerate().for_each_init(
                    Ballots::default,
                    |on, (y, row)| {
                        fill_row(r, y, own, on, |x| (row[x].sum, row[x].supports, row[x].empty));
                        for n in 0..on.column.len() {
                            let [sum, weight] = row[on.column[n] as usize].mean;
                            let m = on.z[n] + sum / weight;
                            let s = m / on.z[n];
                            (on.x[n], on.y[n], on.z[n]) = (on.x[n] * s, on.y[n] * s, m);
                        }
                        nb.cast(simd, r, l, j, on, &at_mean);
                        for n in 0..on.column.len() {
                            let t = &mut row[on.column[n] as usize];
                            (t.sum, t.supports) = (on.sum[n], on.supports[n]);
                        }
                    },
                );
            }
            Ok(())
        })?;
    }
    Ok(reference
        .iter()
        .zip(&tally)
        .zip(&occlusion)
        .map(|((r, tally), occlusion)| decide(r, tally, occlusion, own, vote, islands))
        .collect())
}

/// Steps 5 and 6 on reference level `r` from the [`Tally`] and the occlusion sum of each pixel,
/// as [`vote_level`] decides.
fn decide(
    r: &Level<'_>,
    tally: &[Tally],
    occlusion: &[AtomicI32],
    own: Option<(&[DepthView], usize)>,
    vote: &SumVote,
    islands: usize,
) -> LevelVote {
    let (w, h) = (r.width(), r.view.height as usize);
    let row = w.max(1);
    let mut keep = vec![false; w * h];
    let mut confidence = vec![0u8; w * h];
    let mut depth = vec![0f32; w * h];
    let counts = (keep.par_chunks_mut(row), confidence.par_chunks_mut(row), depth.par_chunks_mut(row))
        .into_par_iter()
        .enumerate()
        .map_init(Ballots::default, |on, (y, (keep, confidence, depth))| {
            let tally = &tally[y * w..(y + 1) * w];
            let mut c = LevelCounts {
                estimated: fill_row(r, y, own, on, |x| (tally[x].sum, tally[x].supports, tally[x].empty)),
                ..LevelCounts::default()
            };
            for n in 0..on.column.len() {
                let x = on.column[n] as usize;
                let t = &tally[x];
                let sum = occlusion[y * w + x].load(Ordering::Relaxed) + t.sum;
                if sum >= vote.keep && (vote.average != Average::First || t.open) {
                    keep[x] = true;
                    confidence[x] = 1 + t.supports.count_ones() as u8;
                    depth[x] = match vote.average {
                        Average::Off => r.depth[y * w + x],
                        Average::Kept | Average::First => (on.z[n] + t.mean[0] / t.mean[1]) as f32,
                    };
                    if sum >= 200 {
                        c.good += 1;
                    } else {
                        c.norm += 1;
                    }
                } else {
                    c.bad += 1;
                }
            }
            c
        })
        .reduce(LevelCounts::default, LevelCounts::add);
    let mut v = LevelVote { keep, confidence, depth, counts };
    remove_islands(&mut v, row, islands);
    v
}

/// Step 4 for the pixels of one level `q` of a neighbour.
struct Scatter<'c, 'a> {
    reference: &'c [Level<'a>],
    occlusion: &'c [Vec<AtomicI32>],
    vote: &'c SumVote,
    q: &'c Level<'a>,
    /// The transform into the reference's frame.
    to: (Matrix3<f64>, Vector3<f64>),
    /// The inlier bit of the neighbour.
    bit: u16,
}

impl Scatter<'_, '_> {
    /// The occlusion votes of the pixel `(qx, qy)` of the neighbour level.
    fn pixel(&self, qx: usize, qy: usize) {
        let Scatter { reference, occlusion, vote, q, to: (rot, t), bit } = self;
        let Some(d) = q.depth_at(qx, qy) else { return };
        let Some(r0) = reference.first() else { return };
        let p = rot * q.view.point(qx as f64, qy as f64, d) + t;
        let Some((u, v)) = r0.view.project(&p) else { return };
        // The neighbour's radius, made only for a test that the reference radius and the bounds
        // of the neighbour's leave open.
        let mut rq = None;
        let (least, most) = q.radius_bounds(d);
        for (l, (r, occ)) in reference.iter().zip(*occlusion).enumerate() {
            // The position at level l, then its 2 × 2 pixels.
            let s = f64::from(1u32 << l);
            let (x, y) = ((u + 0.5) / s - 0.5, (v + 0.5) / s - 0.5);
            let (rw, rh) = (i64::from(r.view.width), i64::from(r.view.height));
            if !(x >= -1.0 && y >= -1.0 && x < rw as f64 && y < rh as f64) {
                continue;
            }
            let (bx, by) = (floor(x), floor(y));
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (px, py) = (bx + dx, by + dy);
                if px < 0 || py < 0 || px >= rw || py >= rh {
                    continue;
                }
                let i = py as usize * r.width() + px as usize;
                // A pixel that is not valid has depth 0, never behind the point.
                let [dp, rp] = r.samples[i].map(f64::from);
                if dp <= p.z + vote.tolerance * rp.max(least) {
                    continue;
                }
                if dp > p.z + vote.tolerance * rp.max(most)
                    || dp
                        > p.z + vote.tolerance * rp.max(*rq.get_or_insert_with(|| q.sample_radius(qx, qy, d)))
                {
                    let wgt = if r.inliers[i] & bit != 0 { vote.occlusion.0 } else { vote.occlusion.1 };
                    occ[i].fetch_add(wgt, Ordering::Relaxed);
                }
            }
        }
    }
}

/// The pixels of a row of a reference level that are voted on, and what their votes give: one
/// entry per pixel in each list.
#[derive(Default)]
struct Ballots {
    /// The column of the pixel.
    column: Vec<u32>,
    /// Its point in the frame of the reference view.
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    radius: Vec<f64>,
    inliers: Vec<u16>,
    sum: Vec<i32>,
    /// The neighbours that support it: bit j is neighbour j.
    supports: Vec<u16>,
    /// Its mean depth ([`Average::First`]).
    mean: Vec<f64>,
    /// The neighbours that have no depth at its place.
    empty: Vec<u8>,
    /// Whether the vote at its own depth leaves it to the vote at its mean depth
    /// ([`Average::First`]).
    open: Vec<bool>,
}

impl Ballots {
    fn clear(&mut self) {
        let Ballots { column, x, y, z, radius, inliers, sum, supports, mean, empty, open } = self;
        mean.clear();
        empty.clear();
        open.clear();
        column.clear();
        inliers.clear();
        sum.clear();
        supports.clear();
        [x, y, z, radius].into_iter().for_each(Vec::clear);
    }
}

/// What the vote of each reference level reads.
struct Context<'c, 'a> {
    simd: Option<wide::Simd>,
    neighbours: &'c [Image<'a>],
    views: &'c [Vec<DepthView>],
    rel: &'c [Option<(Matrix3<f64>, Vector3<f64>)>],
    own: Option<(&'c [DepthView], usize)>,
    vote: &'c SumVote,
    islands: usize,
}

/// The vote of one neighbour view (its levels `nb`) on a pixel of reference level `l` with the
/// sample radius `radius`, whose point is `p` in the neighbour's frame: the weights of its class and
/// whether it supports the pixel; None for a point behind the neighbour or outside its raster.
fn ballot(
    nb: &[Level<'_>],
    p: &Vector3<f64>,
    l: usize,
    radius: f64,
    vote: &SumVote,
) -> Option<((i32, i32), bool, bool)> {
    let view = &nb.first()?.view;
    let (u, v) = view.project(p)?;
    if !view.in_raster(u, v) {
        return None;
    }
    // The neighbour's depth from its finest level down.
    let found = nb.iter().enumerate().find_map(|(m, q)| {
        let k = pixel_at(q, m, u, v)?;
        let d = f64::from(q.depth[k]);
        (q.valid[k] && d > 0.0).then_some((d, m, k))
    });
    let Some((d, m, k)) = found else { return Some((vote.no_depth, false, true)) };
    // A neighbour radius of its level m, scaled to level l.
    let (q, s) = (&nb[m], 2f64.powi(l as i32 - m as i32));
    let tolerance = |rj: f64| vote.tolerance * vote.radius.of(radius, rj * s);
    // The neighbour's radius, made only where its bounds leave the class open.
    let (least, most) = q.radius_bounds(d);
    let (least, most) = (tolerance(least), tolerance(most));
    let tol = if d > p.z + most || d < p.z - most {
        most
    } else if d <= p.z + least && d >= p.z - least {
        least
    } else {
        tolerance(q.sample_radius(k % q.width(), k / q.width(), d))
    };
    Some(if d > p.z + tol {
        (vote.intersects, false, false)
    } else if d >= p.z - tol {
        (vote.support, true, false)
    } else {
        (vote.short, false, false)
    })
}

/// The surface that a supporting neighbour view (its levels `nb`) measures at the point `p` of its
/// frame: the point on the view's ray at the depth read between the pixels around the place, and
/// its sample radius scaled to reference level `l`. The depth comes from the level the vote read.
/// Read at the nearest pixel alone it would be off by the slope times half a pixel.
fn measured(nb: &[Level<'_>], p: &Vector3<f64>, l: usize) -> Option<(Vector3<f64>, f64)> {
    let view = &nb.first()?.view;
    let (u, v) = view.project(p)?;
    let (m, q, k) = nb.iter().enumerate().find_map(|(m, q)| {
        let k = pixel_at(q, m, u, v)?;
        (q.valid[k] && q.depth[k] > 0.0).then_some((m, q, k))
    })?;
    let nearest = f64::from(q.depth[k]);
    let radius = q.sample_radius(k % q.width(), k / q.width(), nearest);
    let s = f64::from(1u32 << m);
    let (x, y) = ((u + 0.5) / s - 0.5, (v + 0.5) / s - 0.5);
    let (x0, y0) = (floor(x), floor(y));
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let ray = view.ray(u, v);
    // Inverse depth is linear over the pixels of a plane.
    let (mut inverse, mut whole) = (0.0, true);
    for (dx, dy, w) in
        [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)]
    {
        let (ax, ay) = (x0 + dx, y0 + dy);
        let inside = ax >= 0 && ay >= 0 && ax < i64::from(q.view.width) && ay < i64::from(q.view.height);
        // Only pixels of the surface of the nearest one.
        match inside.then(|| q.depth_at(ax as usize, ay as usize)).flatten() {
            Some(d) if (d - nearest).abs() <= 2.0 * radius => inverse += w / d,
            _ => whole = false,
        }
    }
    let depth = if whole {
        1.0 / inverse
    } else {
        // A pixel is missing: the tangent plane of the nearest one, a mean of the others alone
        // would be the depth of another place.
        let (kx, ky) = ((k % q.width()) as f64, (k / q.width()) as f64);
        let normal = Vector3::from(decode_normal(q.normal[k]));
        let d = normal.dot(&q.view.point(kx, ky, nearest)) / normal.dot(&ray);
        if (d - nearest).abs() <= 2.0 * radius { d } else { nearest }
    };
    Some((ray * depth, radius * 2f64.powi(l as i32 - m as i32)))
}

/// Step 7 for the kept pixel `(x, y)` of reference level `l`, entry `n` of its row's ballots: the
/// mean of its depth and those of its supporting neighbours, each weighted by one over its sample
/// radius. A neighbour's point comes to the pixel's ray along the pixel's tangent plane; one that
/// lands more than twice the vote's tolerance away (a plane seen at a grazing angle) is left out.
fn mean_depth(
    r: &Level<'_>,
    l: usize,
    (x, y): (usize, usize),
    on: &Ballots,
    n: usize,
    ctx: &Context<'_, '_>,
    tolerance: f64,
) -> f64 {
    let (z, own) = (on.z[n], on.radius[n]);
    let p = Vector3::new(on.x[n], on.y[n], z);
    let tangent = Tangent::of(r, x, y);
    let (mut sum, mut weight) = (0.0, 1.0);
    let mut left = on.supports[n];
    while left != 0 {
        let j = left.trailing_zeros() as usize;
        left &= left - 1;
        let nb = Neighbour { levels: &ctx.neighbours[j], views: &ctx.views[j], rel: ctx.rel[j].as_ref() };
        if let Some((w, step)) = nb.mean_term(r, l, &tangent, &p, own, tolerance) {
            sum += w * step;
            weight += w;
        }
    }
    z + sum / weight
}

/// The tangent plane of a reference pixel, as step 7 moves a neighbour's point along it: its
/// normal and the normal's component along the pixel's ray.
struct Tangent {
    normal: Vector3<f64>,
    along: f64,
}

impl Tangent {
    fn of(r: &Level<'_>, x: usize, y: usize) -> Self {
        let normal = Vector3::from(decode_normal(r.normal[y * r.width() + x]));
        Self { along: normal.dot(&r.view.ray(x as f64, y as f64)), normal }
    }
}

/// One neighbour image as the ballots and the mean read it: the [`levels`] of its views, the
/// views, and the transform into it when it has one view (one with several goes by the owner
/// rule).
#[derive(Clone, Copy)]
struct Neighbour<'c, 'a> {
    levels: &'c [Vec<Level<'a>>],
    views: &'c [DepthView],
    rel: Option<&'c (Matrix3<f64>, Vector3<f64>)>,
}

impl Neighbour<'_, '_> {
    /// Its part of step 7 for the point `p` of a pixel of reference level `l` (its frame) with
    /// the tangent plane `tangent` and the sample radius `own`, when it supports the pixel: the
    /// weight and the step along the ray to its surface; None when it lands more than twice the
    /// `tolerance` away or measures nothing there.
    fn mean_term(
        &self,
        r: &Level<'_>,
        l: usize,
        tangent: &Tangent,
        p: &Vector3<f64>,
        own: f64,
        tolerance: f64,
    ) -> Option<(f64, f64)> {
        let (k, pj) = match self.rel {
            Some((rot, t)) => Some((0, rot * p + t)),
            None => owner(self.views, &r.view.pose.camera_to_scene(p)),
        }?;
        let (q, radius) = measured(&self.levels[k], &pj, l)?;
        let (rot, t) = match self.rel {
            Some(to) => *to,
            None => relative(&r.view, &self.views[k]),
        };
        // From the pixel's depth, so that the sum loses no digits.
        let step = tangent.normal.dot(&(rot.tr_mul(&(q - t)) - p)) / tangent.along;
        (step.abs() <= 2.0 * tolerance * own.max(radius)).then_some((own / radius, step))
    }

    /// Steps 2 and 3 of this neighbour, the `j`th, on the ballots `on` of a row of reference level
    /// `r` (level `l`), by `vote`: added to their sums, their supports and their counts of
    /// neighbours with no depth.
    fn cast(
        &self,
        simd: Option<wide::Simd>,
        r: &Level<'_>,
        l: usize,
        j: usize,
        on: &mut Ballots,
        vote: &SumVote,
    ) {
        let done = match (simd, self.rel) {
            (Some(simd), Some(to)) => wide::ballots(simd, &self.levels[0], to, l, 1 << j, vote, on),
            _ => 0,
        };
        for n in done..on.column.len() {
            let p = Vector3::new(on.x[n], on.y[n], on.z[n]);
            let seen = match self.rel {
                Some((rot, t)) => Some((0, rot * p + t)),
                None => owner(self.views, &r.view.pose.camera_to_scene(&p)),
            };
            let Some((weight, supports, empty)) =
                seen.and_then(|(k, p)| ballot(self.levels.get(k)?, &p, l, on.radius[n], vote))
            else {
                continue;
            };
            on.empty[n] += u8::from(empty);
            on.sum[n] += if on.inliers[n] & (1 << j) != 0 { weight.0 } else { weight.1 };
            on.supports[n] |= u16::from(supports) << j;
        }
    }
}

/// The ballots of row `y` of reference level `r`: every pixel with a depth that its view owns,
/// with its point, radius and inlier bits, and the sum, supports and no-depth count that `start`
/// gives for its column. The valid pixels of the row, owned or not (the level's estimated count).
fn fill_row(
    r: &Level<'_>,
    y: usize,
    own: Option<(&[DepthView], usize)>,
    on: &mut Ballots,
    start: impl Fn(usize) -> (i32, u16, u8),
) -> u64 {
    let w = r.width();
    let mut estimated = 0;
    on.clear();
    for x in 0..w {
        let Some(z) = r.depth_at(x, y) else { continue };
        let i = y * w + x;
        estimated += 1;
        let p = r.view.point(x as f64, y as f64, z);
        // A place that another view of the reference image owns is that view's to give.
        if let Some((own, me)) = own
            && owner(own, &r.view.pose.camera_to_scene(&p)).map(|o| o.0) != Some(me)
        {
            continue;
        }
        let (sum, supports, empty) = start(x);
        on.column.push(x as u32);
        on.x.push(p.x);
        on.y.push(p.y);
        on.z.push(p.z);
        on.radius.push(f64::from(r.samples[i][1]));
        on.inliers.push(r.inliers[i]);
        on.sum.push(sum);
        on.supports.push(supports);
        on.empty.push(empty);
    }
    estimated
}

/// Steps 2, 3, 5, 6 and 7 on level `l` of the reference, with its occlusion sums.
fn vote_level(r: &Level<'_>, l: usize, occlusion: &[AtomicI32], ctx: &Context<'_, '_>) -> LevelVote {
    let Context { simd, neighbours, views, rel, own, vote, islands } = *ctx;
    let (w, h) = (r.width(), r.view.height as usize);
    let row = w.max(1);
    let mut keep = vec![false; w * h];
    let mut confidence = vec![0u8; w * h];
    let mut depth = vec![0f32; w * h];
    let counts = (keep.par_chunks_mut(row), confidence.par_chunks_mut(row), depth.par_chunks_mut(row))
        .into_par_iter()
        .enumerate()
        .map_init(Ballots::default, |on, (y, (keep, confidence, depth))| {
            // Steps 2 and 3: the ballots of every neighbour on the row's pixels, by `vote`.
            let cast = |on: &mut Ballots, vote: &SumVote| {
                for (j, levels) in neighbours.iter().enumerate() {
                    let nb = Neighbour { levels, views: &views[j], rel: rel[j].as_ref() };
                    nb.cast(simd, r, l, j, on, vote);
                }
            };
            let mut c = LevelCounts {
                estimated: fill_row(r, y, own, on, |x| (occlusion[y * w + x].load(Ordering::Relaxed), 0, 0)),
                ..LevelCounts::default()
            };
            cast(on, vote);
            if vote.average == Average::First {
                // The vote at the pixel's own depth decides whether the vote at its mean depth
                // may keep it: not when its sum is low, unless many neighbours have no depth at
                // its place (a surface few maps see).
                for n in 0..on.column.len() {
                    on.open.push(on.sum[n] >= vote.own_least || u32::from(on.empty[n]) >= vote.empty_least);
                }
                // Step 7 first: the mean over the neighbours within the wider tolerance, then the
                // vote at its own tolerance on the point at that depth (its sums start again from
                // the occlusion).
                let restart = |on: &mut Ballots| {
                    for n in 0..on.column.len() {
                        on.sum[n] = occlusion[y * w + on.column[n] as usize].load(Ordering::Relaxed);
                        on.supports[n] = 0;
                    }
                };
                restart(on);
                cast(on, &SumVote { tolerance: vote.mean_tolerance, ..*vote });
                for n in 0..on.column.len() {
                    let m = mean_depth(r, l, (on.column[n] as usize, y), on, n, ctx, vote.mean_tolerance);
                    on.mean.push(m);
                }
                for n in 0..on.column.len() {
                    let s = on.mean[n] / on.z[n];
                    (on.x[n], on.y[n], on.z[n]) = (on.x[n] * s, on.y[n] * s, on.mean[n]);
                }
                restart(on);
                cast(on, &SumVote { tolerance: vote.mean_vote_tolerance, ..*vote });
            }
            for (n, (x, sum)) in on.column.iter().zip(&on.sum).enumerate() {
                if *sum >= vote.keep && on.open.get(n).is_none_or(|o| *o) {
                    let x = *x as usize;
                    keep[x] = true;
                    confidence[x] = 1 + on.supports[n].count_ones() as u8;
                    depth[x] = match vote.average {
                        Average::Off => r.depth[y * w + x],
                        Average::Kept => mean_depth(r, l, (x, y), on, n, ctx, vote.tolerance) as f32,
                        Average::First => on.z[n] as f32,
                    };
                    if *sum >= 200 {
                        c.good += 1;
                    } else {
                        c.norm += 1;
                    }
                } else {
                    c.bad += 1;
                }
            }
            c
        })
        .reduce(LevelCounts::default, LevelCounts::add);
    let mut v = LevelVote { keep, confidence, depth, counts };
    remove_islands(&mut v, row, islands);
    v
}

/// Step 6 on the vote of a level whose rows are `w` pixels: 4-connected islands of at most
/// `islands` kept pixels (0: none) are deleted; then the kept pixels are counted.
pub(crate) fn remove_islands(v: &mut LevelVote, w: usize, islands: usize) {
    if islands > 0 {
        for (y, x) in islands_of(&v.keep, w, islands) {
            for i in y * w + x.start..y * w + x.end {
                v.keep[i] = false;
                (v.confidence[i], v.depth[i]) = (0, 0.0);
                v.counts.islands += 1;
            }
        }
    }
    v.counts.kept = v.keep.par_iter().filter(|k| **k).count() as u64;
}

/// The runs of set pixels (row, columns) of the 4-connected regions of at most `most` set pixels
/// in a raster of rows of `w` pixels: the runs of each row joined to those of the row before that
/// share a column with them.
fn islands_of(set: &[bool], w: usize, most: usize) -> Vec<(usize, std::ops::Range<usize>)> {
    /// The region of a run: the first run of its tree, with the path to it halved.
    fn root(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            let up = parent[parent[i as usize] as usize];
            parent[i as usize] = up;
            i = up;
        }
        i
    }
    let mut runs: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
    let (mut parent, mut size): (Vec<u32>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut before = 0..0;
    for (y, row) in set.chunks(w.max(1)).enumerate() {
        let first = runs.len();
        let mut above = before.start;
        let mut x = 0;
        while let Some(skip) = row[x..].iter().position(|s| *s) {
            let from = x + skip;
            let to = row[from..].iter().position(|s| !*s).map_or(row.len(), |n| from + n);
            let me = runs.len() as u32;
            runs.push((y, from..to));
            parent.push(me);
            size.push(to - from);
            while above < before.end && runs[above].1.end <= from {
                above += 1;
            }
            let mut k = above;
            while k < before.end && runs[k].1.start < to {
                let (a, b) = (root(&mut parent, k as u32), root(&mut parent, me));
                if a != b {
                    let (low, high) = (a.min(b), a.max(b));
                    parent[high as usize] = low;
                    size[low as usize] += size[high as usize];
                }
                k += 1;
            }
            x = to;
        }
        before = first..runs.len();
    }
    let small: Vec<bool> =
        (0..runs.len() as u32).map(|i| size[root(&mut parent, i) as usize] <= most).collect();
    runs.into_iter().zip(small).filter_map(|(run, small)| small.then_some(run)).collect()
}

/// The filter by the sum vote for one reference image: each level of `estimate` (at most
/// [`STORED_LEVELS`]) voted on by the planned neighbours' pass A maps (plan order, each with the
/// maps of its views; empty: absent, with its reason in `absent`), the kept pixels as the stored levels (the levels a sweep does not
/// have are reductions of the finer one), the footprint summary and the header. The counts are
/// those of level 0.
pub fn filter(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    neighbours: &[Vec<&DepthEstimate>],
    absent: Vec<Absent>,
    vote: &SumVote,
    params: &DepthParams,
) -> (DepthMap, FilterCounts) {
    let cap = params.radius_cap;
    let mut reference = levels(estimate, cap, true);
    reference.truncate(STORED_LEVELS);
    let others: Vec<Image<'_>> =
        neighbours.iter().map(|n| n.iter().map(|e| levels(e, cap, false)).collect()).collect();
    let (own_views, me) = own_views(plan, view_plan, estimate);
    let own = me.map(|me| (own_views.as_slice(), me));
    let votes = self::vote(&reference, &others, own, vote, params.island_size());
    filtered(plan, view_plan, estimate, votes, absent, params)
}

/// [`filter`] with the neighbour images read one at a time ([`vote_by_image`]: `images` of them
/// in plan order, `read` gives the maps of image `j`'s views, empty when absent): the same map
/// with at most two neighbour images in memory. The filter's smaller variant (pxc-mg9v).
#[allow(clippy::too_many_arguments)]
pub fn filter_by_image<E: Send>(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    images: usize,
    read: &ReadImage<'_, E>,
    absent: Vec<Absent>,
    vote: &SumVote,
    params: &DepthParams,
) -> Result<(DepthMap, FilterCounts), E> {
    let mut reference = levels(estimate, params.radius_cap, true);
    reference.truncate(STORED_LEVELS);
    let (own_views, me) = own_views(plan, view_plan, estimate);
    let own = me.map(|me| (own_views.as_slice(), me));
    let votes = vote_by_image(&reference, images, read, own, vote, params.island_size())?;
    // The samples of the reference's levels go before the map is made.
    drop(reference);
    Ok(filtered(plan, view_plan, estimate, votes, absent, params))
}

/// The views of the reference image and the place of `estimate`'s among them, when it has
/// several: a pixel whose place another of them owns is not kept.
fn own_views(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
) -> (Vec<DepthView>, Option<usize>) {
    let views: Vec<DepthView> = plan.views_of(view_plan.image.image).map(|v| v.view).collect();
    let me = views.iter().position(|v| v.view == estimate.header.view.view).filter(|_| views.len() > 1);
    (views, me)
}

/// The filtered map of `estimate` from the votes of its levels (at most [`STORED_LEVELS`], after
/// step 6), as [`filter`] makes it; the counts are those of level 0. The GPU form of the vote
/// ([`crate::gpu::vote`]) ends here too.
pub(crate) fn filtered(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    votes: Vec<LevelVote>,
    absent: Vec<Absent>,
    params: &DepthParams,
) -> (DepthMap, FilterCounts) {
    let reference = levels(estimate, params.radius_cap, false);
    let mut stored = Vec::new();
    let mut counts = FilterCounts::default();
    for (l, v) in votes.into_iter().enumerate().take(STORED_LEVELS) {
        let Level { view, normal, .. } = reference[l];
        stored.push(kept_level(view.width, view.height, &v.depth, normal, &v.keep, &v.confidence));
        if l == 0 {
            counts = FilterCounts {
                estimated: v.counts.estimated,
                voted: v.counts.good + v.counts.norm,
                islands: v.counts.islands,
                kept: v.counts.kept,
            };
        }
        tracing::debug!(level = l, ?v.counts, "vote");
    }
    (assemble(plan, view_plan, estimate, stored, counts.kept, absent, params), counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::plan::plan;
    use crate::testkit::{TestScene, image_id, index_of, plane_scene};

    fn params() -> DepthParams {
        DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail)
    }

    /// The plan and the true pass A maps of every view, with their true coarse levels.
    fn truth(scene: &TestScene, p: &DepthParams) -> Result<(DepthPlan, Vec<DepthEstimate>), String> {
        let plan = plan(&scene.scene(2), p).map_err(|e| e.to_string())?;
        let maps = (0..scene.cameras.len())
            .map(|i| {
                let mut e = scene.truth_estimate(&plan, i, p).ok_or(format!("no map of {i}"))?;
                scene.truth_coarse(&mut e, 2);
                Ok(e)
            })
            .collect::<Result<_, String>>()?;
        Ok((plan, maps))
    }

    fn run(
        plan: &DepthPlan,
        maps: &[DepthEstimate],
        image: usize,
    ) -> Result<(DepthMap, FilterCounts), String> {
        let p = params();
        let vp = plan.view_of(image_id(image).image).ok_or("no view plan")?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        let vote = p.vote.ok_or("no sum vote")?;
        let (map, counts) = filter(plan, vp, &maps[image], &neighbours, Vec::new(), &vote, &p);
        map.check().map_err(|e| e.to_string())?;
        Ok((map, counts))
    }

    /// A pixel that projects into a hole of the neighbour's finest level is voted on by its
    /// coarser level (else the one neighbour's "no depth" deletes it), and the stored coarse
    /// levels are the voted coarse levels of the map, not reductions of its finest.
    #[test]
    fn a_hole_in_the_finest_level_reads_the_coarser_ones() -> Result<(), String> {
        // Two cameras 3 apart at depth 10, f = 32: a point moves 9.6 pixels between them.
        let scene = plane_scene(2, 3.0, 10.0, 0.0, (32, 24), 32.0);
        let (plan, mut maps) = truth(&scene, &params())?;
        let hole = |x: usize, y: usize| (12..20).contains(&x) && (8..16).contains(&y);
        let n = &mut maps[0];
        for i in 0..n.valid.len() {
            if hole(i % 32, i / 32) {
                (n.valid[i], n.depth[i]) = (false, 0.0);
            }
        }
        // The reference's level 1 keeps only its left half.
        let r = &mut maps[1].coarse[0];
        for i in 0..r.valid.len() {
            if i % 16 >= 8 {
                (r.valid[i], r.depth[i]) = (false, 0.0);
            }
        }
        // The reference pixels that land well inside the hole.
        let inside: Vec<usize> =
            (0..32 * 24).filter(|i| (4..8).contains(&(i % 32)) && (10..14).contains(&(i / 32))).collect();
        let (map, counts) = run(&plan, &maps, 1)?;
        assert!(inside.iter().all(|i| map.levels[0].valid[*i]), "{counts:?}");
        let l1 = &map.levels[1];
        assert!(l1.valid.iter().any(|v| *v), "the voted level 1 keeps pixels");
        assert!(
            (0..l1.valid.len()).all(|i| !l1.valid[i] || maps[1].coarse[0].valid[i]),
            "level 1 is the map's own"
        );
        // Without the neighbour's coarse levels the hole is "no depth" from its one inlier.
        maps[0].coarse.clear();
        let (map, _) = run(&plan, &maps, 1)?;
        assert!(inside.iter().all(|i| !map.levels[0].valid[*i]));
        Ok(())
    }

    /// The vector form gives the scalar rule's votes, on maps with noise of several radii, holes,
    /// and points that leave the rasters: every class of vote and the occlusion occur.
    /// The true maps of `scene` with noise of several radii, holes, and random inlier bits.
    fn noisy_maps(scene: &TestScene, p: &DepthParams) -> Result<Vec<DepthEstimate>, String> {
        let (_, mut maps) = truth(scene, p)?;
        let noisy = |m: u32, depth: &mut [f32], valid: &mut [bool], inliers: &mut [u16]| {
            for (i, d) in depth.iter_mut().enumerate() {
                let at = |proposal| crate::propagate::uniform(m, i as u32, 0, 0, proposal);
                *d *= 1.0 + (0.3 * (at(0) - 0.5) * at(1) * at(1)) as f32;
                inliers[i] = (at(2) * 8.0) as u16;
                if at(3) < 0.3 {
                    (*d, valid[i]) = (0.0, false);
                }
            }
        };
        for (m, map) in maps.iter_mut().enumerate() {
            let m = 10 * m as u32;
            noisy(m, &mut map.depth, &mut map.valid, &mut map.inliers);
            for (c, m) in map.coarse.iter_mut().zip(m + 1..) {
                noisy(m, &mut c.depth, &mut c.valid, &mut c.inliers);
            }
        }
        Ok(maps)
    }

    /// The vote with the neighbour images read one at a time gives the votes of the vote with all
    /// of them in memory (the filter's smaller variant, pxc-mg9v), by each mean rule, in the scalar
    /// and the vector form: on noisy maps where every class of vote, the occlusion and islands
    /// occur, with an absent neighbour between two others (no bit of its own moves theirs).
    #[test]
    fn the_vote_by_image_gives_the_votes_of_the_whole_vote() -> Result<(), String> {
        let scene = plane_scene(5, 2.0, 10.0, 0.2, (75, 53), 60.0);
        let p = params();
        let maps = noisy_maps(&scene, &p)?;
        let reference = levels(&maps[1], p.radius_cap, true);
        let images: Vec<Vec<DepthEstimate>> = [Some(0), Some(2), None, Some(3), Some(4)]
            .iter()
            .map(|i| i.map(|i| maps[i].clone()).into_iter().collect())
            .collect();
        let others: Vec<Image<'_>> =
            images.iter().map(|maps| maps.iter().map(|e| levels(e, p.radius_cap, false)).collect()).collect();
        let read = |j: usize| -> Result<Vec<DepthEstimate>, String> { Ok(images[j].clone()) };
        let mut depths = Vec::new();
        for average in [Average::Off, Average::Kept, Average::First] {
            let rule = SumVote { average, ..p.vote.ok_or("no sum vote")? };
            let whole = vote_on(wide::simd(), &reference, &others, None, &rule, 6);
            let c = whole[0].counts;
            assert!(c.good > 100 && c.norm > 100 && c.bad > 100 && c.islands > 0, "{average:?} {c:?}");
            for simd in [None, wide::simd()] {
                let by_image = by_image_on(simd, &reference, images.len(), &read, None, &rule, 6)?;
                assert!(whole == by_image, "{average:?}, vector form {}", simd.is_some());
            }
            depths.push(whole[0].depth.clone());
        }
        // The means move the depths, each rule its own way.
        assert!(depths[0] != depths[1] && depths[1] != depths[2]);
        Ok(())
    }

    #[test]
    fn the_vector_form_gives_the_scalar_votes() -> Result<(), String> {
        let scene = plane_scene(4, 2.0, 10.0, 0.2, (75, 53), 60.0);
        let p = params();
        let maps = noisy_maps(&scene, &p)?;
        let reference = levels(&maps[1], p.radius_cap, true);
        let others: Vec<Image<'_>> =
            [0, 2, 3].iter().map(|i| vec![levels(&maps[*i], p.radius_cap, false)]).collect();
        for radius in [crate::params::VoteRadius::Larger, crate::params::VoteRadius::Smaller] {
            let rule = SumVote { radius, ..p.vote.ok_or("no sum vote")? };
            let scalar = vote_on(None, &reference, &others, None, &rule, 6);
            let c = scalar[0].counts;
            assert!(c.good > 100 && c.norm > 100 && c.bad > 100 && c.islands > 0, "{c:?}");
            assert!(scalar == vote_on(wide::simd(), &reference, &others, None, &rule, 6));
        }
        Ok(())
    }

    /// The small regions by runs are those of a flood fill over the pixels.
    #[test]
    fn small_regions_by_runs_are_those_of_a_flood_fill() {
        let (w, h) = (61usize, 47usize);
        for (seed, share) in [(1, 0.3), (2, 0.5), (3, 0.6)] {
            let set: Vec<bool> =
                (0..w * h).map(|i| crate::propagate::uniform(seed, i as u32, 0, 0, 0) < share).collect();
            let (mut small, mut seen) = (vec![false; w * h], vec![false; w * h]);
            for s in (0..w * h).filter(|s| set[*s]) {
                let mut region = if seen[s] { continue } else { vec![s] };
                seen[s] = true;
                let mut k = 0;
                while let Some(&c) = region.get(k) {
                    k += 1;
                    for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let (x, y) = ((c % w) as i64 + dx, (c / w) as i64 + dy);
                        let i = (y * w as i64 + x) as usize;
                        if (0..w as i64).contains(&x) && (0..h as i64).contains(&y) && set[i] && !seen[i] {
                            seen[i] = true;
                            region.push(i);
                        }
                    }
                }
                if region.len() <= 6 {
                    region.iter().for_each(|i| small[*i] = true);
                }
            }
            let mut by_runs = vec![false; w * h];
            for (y, x) in islands_of(&set, w, 6) {
                by_runs[y * w + x.start..y * w + x.end].fill(true);
            }
            assert!(small.iter().any(|s| *s) && small == by_runs);
        }
    }

    /// Step 7 takes the noise of the single maps down and adds no bias of its own: on a tilted
    /// plane the exact maps stay exact (a neighbour read at its nearest pixel would be off by the
    /// slope times up to half a pixel), and independent noise falls by at least a third.
    #[test]
    fn the_mean_depth_has_less_noise_and_no_bias() -> Result<(), String> {
        let scene = plane_scene(5, 1.0, 10.0, 0.5, (64, 48), 64.0);
        let (plan, maps) = truth(&scene, &params())?;
        let error = |maps: &[DepthEstimate], true_depth: &[f32]| -> Result<f64, String> {
            let (map, _) = run(&plan, maps, 2)?;
            let l = &map.levels[0];
            let e: Vec<f64> = (0..l.valid.len())
                .filter(|i| l.valid[*i])
                .map(|i| f64::from(l.depth[i] / true_depth[i] - 1.0).powi(2))
                .collect();
            assert!(e.len() > 64 * 48 / 2, "{} pixels kept", e.len());
            Ok((e.iter().sum::<f64>() / e.len() as f64).sqrt())
        };
        let exact = error(&maps, &maps[2].depth)?;
        assert!(exact < 1e-5, "{exact}");
        // Independent noise of 0.2 % at most: an eighth of a pixel's footprint.
        let mut noisy = maps.clone();
        let mut own = (0.0, 0.0);
        for (m, map) in noisy.iter_mut().enumerate() {
            for (i, d) in map.depth.iter_mut().enumerate() {
                let e = 0.004 * (crate::propagate::uniform(m as u32, i as u32, 0, 0, 0) - 0.5);
                *d *= 1.0 + e as f32;
                own = (own.0 + e * e, own.1 + 1.0);
            }
        }
        let (own, mean) = ((own.0 / own.1).sqrt(), error(&noisy, &maps[2].depth)?);
        assert!(mean < own / 1.5, "{mean} of {own}");
        Ok(())
    }

    /// The vote at the mean depth keeps a pixel only when the vote at its own depth leaves it open:
    /// the inner pixels of a block 3 footprints in front of the surface, which its neighbours
    /// strongly contradict, are deleted, though the mean over the neighbours within the wider tolerance would bring it
    /// near the surface (and keeps it with no least own sum).
    #[test]
    fn a_strongly_contradicted_pixel_stays_deleted_at_its_mean_depth() -> Result<(), String> {
        let scene = plane_scene(5, 1.0, 10.0, 0.0, (64, 48), 64.0);
        let (plan, mut maps) = truth(&scene, &params())?;
        let block: Vec<usize> = (20..28).flat_map(|y| (28..36).map(move |x| y * 64 + x)).collect();
        for i in &block {
            maps[2].depth[*i] *= 1.0 - 3.0 / 64.0;
        }
        let kept = |own_least: i32| -> Result<usize, String> {
            let p = params();
            let vote = SumVote { own_least, ..p.vote.ok_or("no sum vote")? };
            let vp = plan.view_of(image_id(2).image).ok_or("no view plan")?;
            let neighbours: Vec<Vec<&DepthEstimate>> =
                vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
            let (map, _) = filter(&plan, vp, &maps[2], &neighbours, Vec::new(), &vote, &p);
            // The inner pixels: those on the block's rim have the step in their radius.
            let inner = (21..27).flat_map(|y| (29..35).map(move |x| y * 64 + x));
            Ok(inner.filter(|i| map.levels[0].valid[*i]).count())
        };
        assert_eq!(kept(SumVote::default().own_least)?, 0);
        assert_eq!(kept(i32::MIN)?, 36);
        Ok(())
    }

    /// Strong contradictions delete a pixel in front of the surface (the neighbours see past it)
    /// and one behind it (their surface is short of it, and occludes it); weak votes keep a
    /// pixel with two weak supports and delete one with two weak contradictions.
    #[test]
    fn the_sum_deletes_contradicted_pixels_and_weighs_by_the_inlier_bits() -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.0, (32, 24), 32.0);
        let (plan, mut maps) = truth(&scene, &params())?;
        let at = |x: usize, y: usize| y * 32 + x;
        let (front, behind, weak, weak_front) = (at(15, 11), at(16, 5), at(13, 17), at(18, 14));
        let r = &mut maps[1];
        r.depth[front] *= 0.7;
        r.depth[behind] *= 1.3;
        r.depth[weak_front] *= 0.7;
        r.inliers[weak] = 0;
        r.inliers[weak_front] = 0;
        let (map, counts) = run(&plan, &maps, 1)?;
        let valid = &map.levels[0].valid;
        assert!(!valid[front] && !valid[behind] && !valid[weak_front], "{counts:?}");
        assert!(valid[weak], "two weak supports keep a pixel");
        assert!(counts.kept as f64 > 0.5 * counts.estimated as f64, "{counts:?}");
        Ok(())
    }
}
