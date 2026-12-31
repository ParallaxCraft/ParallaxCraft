//! The sum vote of the C5 filter on the GPU (M4-03, the "Filter" row of dense §5.10; plans/speed.md
//! §S4 "C5 depth maps", "The filter is the tail of the stage"; pxc-a45x). The CPU kernel is
//! [`crate::vote`], whose module text is the method; `vote.wgsl` is its device form in `f32`:
//!
//! - `samples`: the sample radius of every pixel of the reference's levels (step 1);
//! - `occlude`: step 4, every pixel of every level of every neighbour into the 2 × 2 pixels of
//!   every reference level, by integer atomic adds (the same sums in any order);
//! - `vote`: steps 2, 3, 5 and 7 per pixel of each reference level, with the rule of
//!   [`SumVote::average`] (by default three ballots: at the pixel's depth, within the mean's wider
//!   tolerance, at the mean depth).
//!
//! The host then removes the islands (step 6, [`crate::vote`]'s labelling by runs over the whole
//! level) and makes the stored levels and the map as the CPU filter does: the same code from the
//! votes on.
//!
//! **Data.** The levels of the maps are three `rg32uint` texture arrays, one per level (the map
//! size, 1/2, 1/4), layer 0 the reference and layer 1 + j planned neighbour j: per pixel the bits of
//! its depth (0 where it has none: no valid depth is 0, rule 2) and its normal code. The
//! reference's inlier bits, its radii, its occlusion sums and the outputs are buffers of 4 bytes a
//! pixel over its levels one after the other. Geometry is relative to the reference camera, formed
//! in `f64` and cast once (rule 1). The textures, the inliers and the geometry are packed and
//! staged before the task holds the device; the other buffers are made under the lease.
//!
//! **One neighbour at a time** ([`ByImage`], [`votes_by_image`]; the filter's smaller GPU
//! variant, pxc-mg9v): the same entries' arithmetic with the arrays holding the reference and one
//! neighbour, each neighbour image read, packed and copied in turn, and a tally of each reference
//! pixel kept on the device between them (`vote.wgsl`, "One neighbour at a time"). Its device
//! memory does not grow with the count of neighbours ([`BY_IMAGE_BYTES_PER_PIXEL`]), it holds two
//! neighbour images in host memory, and its pixel buffers hold one level each. The task holds the
//! device for each neighbour's step only.
//!
//! **Limits.** An image of several views (a fisheye's virtual views), as the reference or as a
//! neighbour, more than [`MAX_NEIGHBOURS`] neighbours, a level past the texture side or the pixel
//! buffers past one binding are [`GpuError::TooLarge`]: the task runs the next variant, the CPU
//! kernel, which has the owner-view rule. The pixel buffers of every level in one binding stop the
//! vote with every neighbour at about 25 MP maps; those of one level stop the vote one neighbour at
//! a time at about 33 MP (the baseline binds 128 MiB).
//!
//! **The band** (tolerant, plans/speed.md §S3 rule 7): the decisions are made in `f32`, so a
//! ballot whose depth difference is within the rounding of its tolerance, a point at a pixel's or
//! the raster's edge, or a mean depth near the keep bound can go the other way. So can the mean of
//! a neighbour whose place falls on a pixel row or column exactly: the rounding of its place picks
//! the pixel pair it reads, and a missing pixel of no weight there switches its depth from the
//! pixels around to the tangent plane (the check's noisy case keeps its cameras off one height for
//! that reason; on real maps such places are rare). [`super::check`] states the bars: the share of the
//! pixels of the pass A levels whose kept state differs, and over the pixels kept on both, the
//! median relative depth difference and the share more than 1e-4 of their depth apart.

use std::sync::atomic::AtomicBool;

use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthMap, DepthView, EstimateLevel, MAX_NEIGHBOURS, STORED_LEVELS,
};
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner, STAGING_BYTES};

use super::{GROUP, Passes, Pipeline, Words, bind_group, row_passes, too_large, words_of};
use crate::filter::FilterCounts;
use crate::params::{Average, DepthParams, SumVote, VoteRadius};
use crate::plan::{DepthPlan, ViewPlan};
use crate::vote::{LevelCounts, LevelVote, filtered, relative, remove_islands};

/// The kernel of the sum vote.
pub const VOTE_KERNEL: &str = "mvs.vote";
/// The WGSL of the kernel's three entries.
pub const VOTE_WGSL: &str = include_str!("vote.wgsl");

const SAMPLES: Pipeline = Pipeline { name: "mvs.vote.samples", wgsl: VOTE_WGSL, entry: "samples" };
const OCCLUSION: Pipeline = Pipeline { name: "mvs.vote.occlusion", wgsl: VOTE_WGSL, entry: "occlude" };
const VOTE: Pipeline = Pipeline { name: "mvs.vote.vote", wgsl: VOTE_WGSL, entry: "vote" };
const START: Pipeline = Pipeline { name: "mvs.vote.start", wgsl: VOTE_WGSL, entry: "start" };
const AT_OWN: Pipeline = Pipeline { name: "mvs.vote.at_own", wgsl: VOTE_WGSL, entry: "at_own" };
const REOPEN: Pipeline = Pipeline { name: "mvs.vote.reopen", wgsl: VOTE_WGSL, entry: "reopen" };
const AT_MEAN: Pipeline = Pipeline { name: "mvs.vote.at_mean", wgsl: VOTE_WGSL, entry: "at_mean" };
const DECIDE: Pipeline = Pipeline { name: "mvs.vote.decide", wgsl: VOTE_WGSL, entry: "decide" };
/// The pipelines of [`VOTE_KERNEL`]'s vote with every neighbour on the device at once.
pub(crate) const PIPELINES: [Pipeline; 3] = [SAMPLES, OCCLUSION, VOTE];
/// The warm-up key ([`super::prepare`]) of the vote with one neighbour image at a time
/// ([`ByImage`]): its pipelines compile while its task reads, and the whole vote's task compiles
/// only its own (a fresh runner compiles every pipeline it warms).
pub const BY_IMAGE_WARM_UP: &str = "mvs.vote.by_image";
/// The pipelines of [`BY_IMAGE_WARM_UP`].
pub(crate) const BY_IMAGE_PIPELINES: [Pipeline; 6] = [START, OCCLUSION, AT_OWN, REOPEN, AT_MEAN, DECIDE];

/// The device bytes of one map pixel of a vote with `planned` planned neighbours: a layer of 8
/// bytes in each level's texture array for the reference and each planned neighbour (an absent one
/// keeps its layer), the five buffers of the reference (4 bytes each) and the staging of the
/// download of two of them, all over the levels: 21/16 of the map size (1 + 1/4 + 1/16). At the
/// most neighbours ([`MAX_NEIGHBOURS`]) 216 bytes. Sized by the plan's count, not the most
/// (pxc-ztk5): on `phone-28` the views have 1 to 16 planned neighbours, 10.2 on average, so at full
/// size about 8 filters fit the GPU memory where the 224 bytes of 16 let 6 in flight.
pub fn bytes_per_pixel(planned: usize) -> u64 {
    let layers = 1 + planned.min(MAX_NEIGHBOURS) as u64;
    (layers * 8 + 5 * 4 + 2 * 4) * 21 / 16 + 1
}

/// The GPU memory of a filter on the GPU whose largest map has `map_pixels` pixels and whose view
/// has `planned` planned neighbours: [`bytes_per_pixel`], or its textures with what
/// [`VoteMaps::stage`] holds beside them where that is more: the staging of a level's layers (all of
/// them, or less than [`STAGING_BYTES`] and one more layer), and the inliers with theirs. The
/// staging is device memory too on a GPU whose memory the host maps whole (resizable BAR,
/// pxc-dmci); it is free before the task holds the device and makes its other buffers.
pub fn gpu_memory(map_pixels: u64, planned: usize) -> u64 {
    let layers = 1 + planned.min(MAX_NEIGHBOURS) as u64;
    let of = |bytes: u64| bytes.saturating_mul(map_pixels);
    let staged = of(layers * 8).min(STAGING_BYTES.saturating_add(of(8)));
    let staging = of((layers * 8 + 2 * 4) * 21 / 16 + 1).saturating_add(staged);
    of(bytes_per_pixel(planned)).max(staging).saturating_add(16 << 20)
}

/// The host bytes of the GPU vote per map pixel beyond the decoded maps: the packed texels of
/// one level being staged and the staging of all (on a discrete GPU, host memory), the inliers,
/// and the downloaded votes with the levels made from them.
pub const HOST_BYTES_PER_PIXEL: u64 = 340;

/// The word of a pixel of the vote's output: its class (bits 8-10).
const CLASS_SHIFT: u32 = 8;
const DELETED: u32 = 1;
const KEPT: u32 = 2;
const GOOD: u32 = 3;

/// The inputs of the vote of one reference map on the device: its levels and its planned
/// neighbours' in three texture arrays, its inlier bits, the geometry and the rules, staged on the
/// runner before the task holds the device ([`VoteMaps::stage`]).
#[derive(Debug)]
pub struct VoteMaps {
    _textures: Vec<wgpu::Texture>,
    views: Vec<wgpu::TextureView>,
    params: Buffer,
    neighbours: Buffer,
    inliers: Buffer,
    /// The reference's levels (at most [`STORED_LEVELS`]): their sizes, and the first pixel of
    /// each in the pixel buffers.
    levels: Vec<(u32, u32)>,
    offsets: Vec<u32>,
    /// The largest size of each level among the neighbours (0 × 0: none has it).
    neighbour_levels: [(u32, u32); STORED_LEVELS],
    planned: u32,
    islands: usize,
}

/// One level of an estimate, as the vote packs it.
#[derive(Clone, Copy)]
struct LevelOf<'a> {
    width: u32,
    height: u32,
    depth: &'a [f32],
    normal: &'a [[i16; 2]],
    inliers: &'a [u16],
    valid: &'a [bool],
}

/// The levels of an estimate: the map size, then its coarser levels, at most [`STORED_LEVELS`].
fn estimate_levels(e: &DepthEstimate) -> Vec<LevelOf<'_>> {
    let (width, height) = (e.header.view.width, e.header.view.height);
    let mut out = vec![LevelOf {
        width,
        height,
        depth: &e.depth,
        normal: &e.normal,
        inliers: &e.inliers,
        valid: &e.valid,
    }];
    out.extend(e.coarse.iter().map(|c: &EstimateLevel| LevelOf {
        width: c.width,
        height: c.height,
        depth: &c.depth,
        normal: &c.normal,
        inliers: &c.inliers,
        valid: &c.valid,
    }));
    out.truncate(STORED_LEVELS);
    out
}

/// The texels of a level: per pixel the bits of its depth (0 where it has none) and its normal
/// code; packed in parallel.
fn level_texels(depth: &[f32], normal: &[[i16; 2]], valid: &[bool]) -> Vec<u8> {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 14;
    let mut out = vec![0u8; depth.len() * 8];
    out.par_chunks_mut(CHUNK * 8).enumerate().for_each(|(c, chunk)| {
        let at = c * CHUNK;
        for (k, texel) in chunk.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let (d, n, v) = (depth[at + k], normal[at + k], valid[at + k]);
            let bits = if v && d > 0.0 { d.to_bits() } else { 0 };
            let code = u32::from(n[0] as u16) | (u32::from(n[1] as u16) << 16);
            texel[..4].copy_from_slice(&bits.to_le_bytes());
            texel[4..].copy_from_slice(&code.to_le_bytes());
        }
    });
    out
}

/// A camera as the WGSL's `Cam`: (fx, fy, skew, cx), (cy, √(fx fy), 0, 0).
fn camera(words: &mut Words, v: &DepthView) {
    words.f(&[v.fx, v.fy, v.skew, v.cx, v.cy, (v.fx * v.fy).sqrt(), 0.0, 0.0]);
}

/// The rows of a transform `x' = R x + t` as three vec4.
fn transform(words: &mut Words, (r, t): &(nalgebra::Matrix3<f64>, nalgebra::Vector3<f64>)) {
    for k in 0..3 {
        words.f(&[r[(k, 0)], r[(k, 1)], r[(k, 2)], t[k]]);
    }
}

fn weights(words: &mut Words, pairs: [(i32, i32); 2]) {
    let [(a, b), (c, d)] = pairs;
    words.u(&[a as u32, b as u32, c as u32, d as u32]);
}

/// The words of the WGSL's `Params`: the reference camera `view`, the sizes of its levels and
/// their first pixels in the pixel buffers, the count of planned neighbours, and the rules;
/// `by_image`: one neighbour at a time ([`ByImage`]).
fn params_words(
    view: &DepthView,
    reference: &[LevelOf<'_>],
    offsets: &[u32],
    planned: usize,
    vote: &SumVote,
    params: &DepthParams,
    by_image: bool,
) -> Words {
    let mut p = Words::default();
    camera(&mut p, view);
    let size = |l: usize| reference.get(l).map_or((0, 0), |l| (l.width, l.height));
    p.u(&[size(0).0, size(0).1, reference.len() as u32, planned as u32]);
    p.u(&[size(1).0, size(1).1, size(2).0, size(2).1]);
    p.u(&[offsets.first().copied().unwrap_or(0), offsets.get(1).copied().unwrap_or(0)]);
    p.u(&[offsets.get(2).copied().unwrap_or(0), 0]);
    p.f(&[vote.tolerance, vote.mean_tolerance, vote.mean_vote_tolerance, params.radius_cap]);
    weights(&mut p, [vote.support, vote.intersects]);
    weights(&mut p, [vote.short, vote.no_depth]);
    weights(&mut p, [vote.occlusion, (vote.keep, vote.own_least)]);
    let average = match vote.average {
        Average::Off => 0,
        Average::Kept => 1,
        Average::First => 2,
    };
    let radius = match vote.radius {
        VoteRadius::Larger => 0,
        VoteRadius::Smaller => 1,
    };
    p.u(&[vote.empty_least, average, radius, u32::from(by_image)]);
    p
}

/// The words of the WGSL's `Neighbour` (40, [`RECORD_WORDS`]).
const RECORD_WORDS: usize = 40;

/// The `Neighbour` of a neighbour view `theirs` of the reference `view`, its `levels`: the
/// transforms both ways, its camera, the sizes of its levels.
fn neighbour_record(words: &mut Words, view: &DepthView, theirs: &DepthView, levels: &[LevelOf<'_>]) {
    transform(words, &relative(view, theirs));
    transform(words, &relative(theirs, view));
    camera(words, theirs);
    let size = |m: usize| levels.get(m).map_or((0, 0), |l| (l.width, l.height));
    words.u(&[size(0).0, size(0).1, levels.len() as u32, 0]);
    words.u(&[size(1).0, size(1).1, size(2).0, size(2).1]);
}

impl VoteMaps {
    /// Packs and stages the vote of `estimate` against its planned neighbour images (plan order;
    /// each the maps of its views, empty: absent) on `runner`, without holding the device: the
    /// texels are packed in parallel on the task's slots. `own_views`: the views of the
    /// reference's image. Work the kernel does not take (module text, "Limits") is
    /// [`GpuError::TooLarge`].
    pub fn stage(
        runner: &Runner,
        estimate: &DepthEstimate,
        neighbours: &[Vec<&DepthEstimate>],
        own_views: usize,
        vote: &SumVote,
        params: &DepthParams,
    ) -> Result<Self, GpuError> {
        use rayon::prelude::*;
        if neighbours.len() > MAX_NEIGHBOURS {
            return Err(too_large(format!("{VOTE_KERNEL}: {} neighbours", neighbours.len())));
        }
        if own_views > 1 || neighbours.iter().any(|n| n.len() > 1) {
            return Err(too_large(format!("{VOTE_KERNEL}: an image of several views")));
        }
        let view = estimate.header.view;
        let reference = estimate_levels(estimate);
        let theirs: Vec<Option<(&DepthEstimate, Vec<_>)>> =
            neighbours.iter().map(|n| n.first().map(|e| (*e, estimate_levels(e)))).collect();
        // The pixel buffers: the reference's levels one after the other, within one binding.
        let mut offsets = Vec::with_capacity(reference.len());
        let mut pixels = 0u64;
        for LevelOf { width: w, height: h, .. } in &reference {
            offsets.push(
                u32::try_from(pixels).map_err(|_| too_large(format!("{VOTE_KERNEL}: {pixels} pixels")))?,
            );
            pixels += u64::from(*w) * u64::from(*h);
        }
        let binding = runner.limits().max_storage_buffer_binding_size;
        if pixels * 4 > binding {
            return Err(too_large(format!(
                "{VOTE_KERNEL}: {pixels} pixels of 4 bytes, where the baseline binds {binding} bytes"
            )));
        }
        if view.width.div_ceil(GROUP) > runner.limits().max_compute_workgroups_per_dimension {
            return Err(too_large(format!("{VOTE_KERNEL}: a {} wide view", view.width)));
        }
        // The geometry and the rules.
        let p = params_words(&view, &reference, &offsets, neighbours.len(), vote, params, false);
        let mut nb = Words::default();
        let mut neighbour_levels = [(0u32, 0u32); STORED_LEVELS];
        for n in &theirs {
            match n {
                Some((e, levels)) => {
                    neighbour_record(&mut nb, &view, &e.header.view, levels);
                    for (m, most) in neighbour_levels.iter_mut().enumerate() {
                        let size = levels.get(m).map_or((0, 0), |l| (l.width, l.height));
                        *most = (most.0.max(size.0), most.1.max(size.1));
                    }
                }
                None => {
                    nb.u(&[0; RECORD_WORDS]);
                }
            }
        }
        if theirs.is_empty() {
            nb.u(&[0; RECORD_WORDS]);
        }
        let inliers = runner.upload_with("mvs.vote.inliers", pixels * 4, wgpu::BufferUsages::STORAGE, {
            let words: Vec<u16> = reference.iter().flat_map(|l| l.inliers.iter().copied()).collect();
            move |at, block| {
                for (k, out) in block.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *out = u32::from(words[at / 4 + k]).to_le_bytes();
                }
            }
        })?;
        let params_buffer = runner.upload("mvs.vote.params", &p.0, wgpu::BufferUsages::UNIFORM)?;
        let neighbours_buffer = runner.upload("mvs.vote.neighbours", &nb.0, wgpu::BufferUsages::STORAGE)?;
        // One texture array per level: the reference, then each neighbour; packed in parallel, a
        // level at a time. Their copies run now, not with the first pass: a filter whose texels all
        // stayed staged until then held them twice on the device (pxc-dmci).
        let (mut textures, mut views) =
            (Vec::with_capacity(STORED_LEVELS), Vec::with_capacity(STORED_LEVELS));
        for m in 0..STORED_LEVELS {
            let layers: Vec<Option<LevelOf<'_>>> = std::iter::once(reference.get(m).copied())
                .chain(theirs.iter().map(|n| n.as_ref().and_then(|(_, levels)| levels.get(m).copied())))
                .collect();
            let sizes: Vec<(u32, u32)> =
                layers.iter().map(|l| l.map_or((1, 1), |l| (l.width, l.height))).collect();
            let mut texels: Vec<Option<Vec<u8>>> =
                layers.par_iter().map(|l| l.map(|l| level_texels(l.depth, l.normal, l.valid))).collect();
            let (texture, view) =
                runner.texture_array("mvs.vote.levels", wgpu::TextureFormat::Rg32Uint, &sizes, |z| {
                    Some(texels.get_mut(z).and_then(Option::take).unwrap_or_else(|| vec![0; 8]))
                })?;
            textures.push(texture);
            views.push(view);
        }
        Ok(Self {
            _textures: textures,
            views,
            params: params_buffer,
            neighbours: neighbours_buffer,
            inliers,
            levels: reference.iter().map(|l| (l.width, l.height)).collect(),
            offsets,
            neighbour_levels,
            planned: neighbours.len() as u32,
            islands: params.island_size(),
        })
    }

    /// The bindings of the level textures (3 to 5).
    fn textures(&self) -> impl Iterator<Item = (u32, wgpu::BindingResource<'_>)> {
        (3..).zip(self.views.iter().map(wgpu::BindingResource::TextureView))
    }

    /// The pixels of the reference's levels.
    fn pixels(&self) -> u64 {
        self.levels.iter().map(|(w, h)| u64::from(*w) * u64::from(*h)).sum()
    }
}

/// What a pass loop of an entry works on (the WGSL's `Pass` beside its rows): the level of the
/// rows, the neighbour of the step (one neighbour at a time; else 0), and the reference level that
/// `occlude` votes onto ([`ALL_LEVELS`]: each of them).
#[derive(Clone, Copy, Debug)]
struct At {
    level: u32,
    neighbour: u32,
    onto: u32,
}

/// The `onto` of an [`At`] of every reference level.
const ALL_LEVELS: u32 = u32::MAX;
/// The bytes of the WGSL's `Pass`.
const PASS_BYTES: u64 = 32;

impl At {
    /// The rows of `level`, of no neighbour of its own, onto every reference level.
    fn level(level: usize) -> Self {
        Self { level: level as u32, neighbour: 0, onto: ALL_LEVELS }
    }
}

/// The pass loop of one entry over the rows of a `w × h` raster, `z` workgroups deep, `at` in
/// the pass uniform.
#[allow(clippy::too_many_arguments)]
fn entry_passes(
    runner: &Runner,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind: &wgpu::BindGroup,
    pass: &Buffer,
    (w, h, z): (u32, u32, u32),
    at: At,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<PassStats, GpuError> {
    let groups_x = w.div_ceil(GROUP);
    row_passes(runner, label, (w, h), passes, cancel, |encoder, rows| {
        let (row0, n) = (rows.start as u32, (rows.end - rows.start) as u32);
        let words = [row0, n, at.level, at.neighbour, at.onto, 0, 0, 0];
        runner.queue().write_buffer(pass.wgpu(), 0, &Words::default().u(&words).0);
        let mut cp = encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        cp.set_pipeline(pipeline);
        cp.set_bind_group(0, bind, &[]);
        cp.dispatch_workgroups(groups_x, n.div_ceil(GROUP), z.max(1));
        Ok(())
    })
}

/// The vote of every level of the staged reference on the device: per level its votes before
/// step 6 (the counts of the classes; no islands removed, none counted kept).
pub fn votes(
    runner: &Runner,
    maps: &VoteMaps,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(Vec<LevelVote>, PassStats), GpuError> {
    let pixels = maps.pixels().max(1);
    let storage = wgpu::BufferUsages::STORAGE;
    let out = storage | wgpu::BufferUsages::COPY_SRC;
    let radius = runner.buffer("mvs.vote.radius", pixels * 4, storage)?;
    let occlusion = runner.buffer("mvs.vote.occlusion", pixels * 4, storage)?;
    let depth = runner.buffer("mvs.vote.depth", pixels * 4, out)?;
    let word = runner.buffer("mvs.vote.word", pixels * 4, out)?;
    let pass = runner.buffer(
        "mvs.vote.pass",
        PASS_BYTES,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )?;
    let mut stats = PassStats::default();
    // Step 1 on every level, then step 4 from every neighbour level, then the vote.
    let samples = SAMPLES.on(runner)?;
    let mut entries = vec![(0, maps.params.binding()), (1, pass.binding())];
    entries.extend(maps.textures());
    entries.extend([(6, radius.binding()), (8, occlusion.binding())]);
    let bind = bind_group(runner, "mvs.vote.samples", &samples, 0, &entries)?;
    for (l, (w, h)) in maps.levels.iter().enumerate() {
        stats = stats
            + entry_passes(
                runner,
                "mvs.vote.samples",
                &samples,
                &bind,
                &pass,
                (*w, *h, 1),
                At::level(l),
                passes,
                cancel,
            )?;
    }
    let occluding = OCCLUSION.on(runner)?;
    let mut entries = vec![(0, maps.params.binding()), (1, pass.binding()), (2, maps.neighbours.binding())];
    entries.extend(maps.textures());
    entries.extend([(6, radius.binding()), (7, maps.inliers.binding()), (8, occlusion.binding())]);
    let bind = bind_group(runner, "mvs.vote.occlusion", &occluding, 0, &entries)?;
    for (m, (w, h)) in maps.neighbour_levels.iter().enumerate() {
        if *w == 0 || maps.planned == 0 {
            continue;
        }
        let size = (*w, *h, maps.planned);
        stats = stats
            + entry_passes(
                runner,
                "mvs.vote.occlusion",
                &occluding,
                &bind,
                &pass,
                size,
                At::level(m),
                passes,
                cancel,
            )?;
    }
    let voting = VOTE.on(runner)?;
    let mut entries = vec![(0, maps.params.binding()), (1, pass.binding()), (2, maps.neighbours.binding())];
    entries.extend(maps.textures());
    entries.extend([
        (6, radius.binding()),
        (7, maps.inliers.binding()),
        (8, occlusion.binding()),
        (9, depth.binding()),
        (10, word.binding()),
    ]);
    let bind = bind_group(runner, "mvs.vote.vote", &voting, 0, &entries)?;
    for (l, (w, h)) in maps.levels.iter().enumerate() {
        stats = stats
            + entry_passes(
                runner,
                "mvs.vote.vote",
                &voting,
                &bind,
                &pass,
                (*w, *h, 1),
                At::level(l),
                passes,
                cancel,
            )?;
    }
    let parts = runner.download_all(&[&depth, &word])?;
    let [depths, words] = parts.as_slice() else {
        return Err(GpuError::Kernel(format!("{VOTE_KERNEL}: a short download")));
    };
    let mut out = Vec::with_capacity(maps.levels.len());
    for (&(w, h), &at) in maps.levels.iter().zip(&maps.offsets) {
        let n = w as usize * h as usize;
        let range = at as usize * 4..(at as usize + n) * 4;
        let (Some(d), Some(c)) = (depths.get(range.clone()), words.get(range)) else {
            return Err(GpuError::Kernel(format!(
                "{VOTE_KERNEL}: {} words for {pixels} pixels",
                words.len() / 4
            )));
        };
        out.push(level_vote(d, c));
    }
    Ok((out, stats))
}

/// The votes of a level from the kernel's output (the bytes of its words): the depth each pixel
/// keeps and its word.
fn level_vote(depth: &[u8], word: &[u8]) -> LevelVote {
    let mut counts = LevelCounts::default();
    let n = word.len() / 4;
    let mut keep = Vec::with_capacity(n);
    let mut confidence = Vec::with_capacity(n);
    for w in words_of(word) {
        let class = w >> CLASS_SHIFT;
        counts.estimated += u64::from(class != 0);
        counts.bad += u64::from(class == DELETED);
        counts.norm += u64::from(class == KEPT);
        counts.good += u64::from(class == GOOD);
        keep.push(class >= KEPT);
        confidence.push((w & 0xff) as u8);
    }
    LevelVote { keep, confidence, depth: words_of(depth).map(f32::from_bits).collect(), counts }
}

/// The votes of the staged reference with step 6: the islands removed on every level, as the CPU
/// vote gives them ([`crate::vote::vote`]).
pub fn level_votes(
    runner: &Runner,
    maps: &VoteMaps,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(Vec<LevelVote>, PassStats), GpuError> {
    let (mut v, stats) = votes(runner, maps, passes, cancel)?;
    for (vote, (w, _)) in v.iter_mut().zip(&maps.levels) {
        remove_islands(vote, *w as usize, maps.islands);
    }
    Ok((v, stats))
}

/// The filter by the sum vote with the vote on the GPU: the same inputs and the same map as
/// [`crate::vote::filter`] within the band of [`super::check`]. `maps` is [`VoteMaps::stage`] of
/// `estimate` and its neighbour maps, staged before the device was held; `runner` is the device as
/// the task holds it (a lease, or `&Runner`): it is dropped once the votes are downloaded, so the
/// islands, the levels and the map are made without the device (plans/speed.md §S3 "Who holds the
/// GPU when").
#[allow(clippy::too_many_arguments)]
pub fn filter<R: std::ops::Deref<Target = Runner>>(
    runner: R,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    maps: VoteMaps,
    absent: Vec<Absent>,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthMap, FilterCounts, PassStats), GpuError> {
    let (mut votes, stats) = votes(&runner, &maps, passes, cancel)?;
    let islands = maps.islands;
    let levels = maps.levels.clone();
    drop(maps);
    drop(runner);
    for (vote, (w, _)) in votes.iter_mut().zip(&levels) {
        remove_islands(vote, *w as usize, islands);
    }
    let (map, counts) = filtered(plan, view_plan, estimate, votes, absent, params);
    Ok((map, counts, stats))
}

/// The device bytes of one map pixel of the vote with one neighbour image at a time
/// ([`ByImage`]): two layers of 8 bytes in each level's texture array (the reference and the
/// neighbour of the step), the staging of each (the reference's until the first step copies it),
/// the reference's inliers, radius and occlusion sums, its tally (the sum, the word, the mean's sum
/// and weight), its two outputs and their download's staging, 4 bytes each, over the levels: 21/16
/// of the map size. Not the count of neighbours: 100 bytes where [`bytes_per_pixel`] gives 216 at
/// 16 neighbours.
pub const BY_IMAGE_BYTES_PER_PIXEL: u64 = (2 * 8 + 2 * 8 + 3 * 4 + 4 * 4 + 2 * 4 + 2 * 4) * 21 / 16 + 1;

/// The GPU memory of a filter on the GPU with one neighbour image at a time ([`ByImage`]) whose
/// largest map has `map_pixels` pixels.
pub fn gpu_memory_by_image(map_pixels: u64) -> u64 {
    BY_IMAGE_BYTES_PER_PIXEL.saturating_mul(map_pixels).saturating_add(16 << 20)
}

/// The buffers of one reference level of a [`ByImage`], 4 bytes a pixel each: its inlier bits,
/// its sample radius and occlusion sums, its tally (the sum of its ballots, the word of its
/// supports, its neighbours with no depth and whether it is open, the sum and the weight of its
/// mean) and the two outputs.
#[derive(Debug)]
struct LevelBuffers {
    inliers: Buffer,
    radius: Buffer,
    occlusion: Buffer,
    sum: Buffer,
    word: Buffer,
    mean: Buffer,
    weight: Buffer,
    depth: Buffer,
    out: Buffer,
}

/// The bind groups of one reference level of a [`ByImage`], one per entry.
#[derive(Debug)]
struct LevelBinds {
    start: wgpu::BindGroup,
    occlude: wgpu::BindGroup,
    at_own: wgpu::BindGroup,
    reopen: wgpu::BindGroup,
    at_mean: wgpu::BindGroup,
    decide: wgpu::BindGroup,
}

/// The pipelines of a [`ByImage`].
#[derive(Debug)]
struct ByImagePipelines {
    start: wgpu::ComputePipeline,
    occlude: wgpu::ComputePipeline,
    at_own: wgpu::ComputePipeline,
    reopen: wgpu::ComputePipeline,
    at_mean: wgpu::ComputePipeline,
    decide: wgpu::ComputePipeline,
}

/// The sum vote of one reference map with one neighbour image on the device at a time: the
/// filter's smaller GPU variant (pxc-mg9v; dense §5.10 row "Tiles", row M4-10), the device form
/// of [`crate::vote::vote_by_image`] (`vote.wgsl`, "One neighbour at a time"). The reference's
/// levels are the first layer of three texture arrays whose second layer takes each neighbour in
/// turn; the reference's pixel buffers, one set per level, keep the tally of each pixel between
/// the neighbours. So its device memory does not grow with the count of neighbours
/// ([`BY_IMAGE_BYTES_PER_PIXEL`]), and its pixel buffers bind one level at a time, which takes
/// maps of up to about 33 MP where the whole vote ([`VoteMaps`]) binds every level in one buffer
/// and stops at about 25 MP. [`votes_by_image`] runs it.
#[derive(Debug)]
pub struct ByImage {
    textures: Vec<wgpu::Texture>,
    /// The staging of a neighbour's layer of each level.
    staging: Vec<Buffer>,
    /// The neighbour records: one per planned neighbour, written at its step.
    neighbours: Buffer,
    pass: Buffer,
    buffers: Vec<LevelBuffers>,
    binds: Vec<LevelBinds>,
    pipelines: ByImagePipelines,
    /// The reference's levels (at most [`STORED_LEVELS`]).
    levels: Vec<(u32, u32)>,
    /// The largest size of each level that the planned neighbours have.
    neighbour_levels: [(u32, u32); STORED_LEVELS],
    view: DepthView,
    planned: usize,
    average: Average,
    islands: usize,
    // Bound by the bind groups.
    _views: Vec<wgpu::TextureView>,
    _params: Buffer,
}

/// The entries of a bind group of a [`ByImage`] entry: the uniforms (0, 1), the neighbour
/// records (2), the level textures (3 to 5), and the entry's own buffers, `extra`.
fn entries<'a>(
    params: &'a Buffer,
    pass: &'a Buffer,
    neighbours: Option<&'a Buffer>,
    textures: Option<&'a [wgpu::TextureView]>,
    extra: &[(u32, wgpu::BindingResource<'a>)],
) -> Vec<(u32, wgpu::BindingResource<'a>)> {
    let mut e = vec![(0, params.binding()), (1, pass.binding())];
    e.extend(neighbours.map(|n| (2, n.binding())));
    e.extend((3..).zip(textures.unwrap_or_default().iter().map(wgpu::BindingResource::TextureView)));
    e.extend(extra.iter().cloned());
    e
}

/// A neighbour image of a [`ByImage`] staged for its step: its record, its levels' sizes, and
/// its texels in the staging of each level.
#[derive(Debug)]
pub struct StagedNeighbour {
    record: Words,
    levels: Vec<(u32, u32)>,
    staged: Vec<parallaxcraft_gpu::runner::Staged>,
}

impl ByImage {
    /// Stages the vote of `estimate` with one neighbour image at a time on `runner`, without
    /// holding the device: its levels in the first layer of the texture arrays, its inlier bits,
    /// the geometry and the rules, and the device memory that stays between the neighbours.
    /// `neighbours`: the sizes of the views of each planned neighbour image (plan order; empty:
    /// absent), which the arrays' second layer holds in turn; `own_views`: the views of the
    /// reference's image. An image of several views, more than [`MAX_NEIGHBOURS`] neighbours, a
    /// level past the texture side or a level's pixels past one binding are
    /// [`GpuError::TooLarge`] (the module text, "Limits").
    pub fn stage(
        runner: &Runner,
        estimate: &DepthEstimate,
        neighbours: &[Vec<(u32, u32)>],
        own_views: usize,
        vote: &SumVote,
        params: &DepthParams,
    ) -> Result<Self, GpuError> {
        if neighbours.len() > MAX_NEIGHBOURS {
            return Err(too_large(format!("{VOTE_KERNEL}: {} neighbours", neighbours.len())));
        }
        if own_views > 1 || neighbours.iter().any(|n| n.len() > 1) {
            return Err(too_large(format!("{VOTE_KERNEL}: an image of several views")));
        }
        let view = estimate.header.view;
        let reference = estimate_levels(estimate);
        let limits = runner.limits();
        let mut neighbour_levels = [(0u32, 0u32); STORED_LEVELS];
        for &(w, h) in neighbours.iter().flatten() {
            for (m, most) in neighbour_levels.iter_mut().enumerate() {
                let (lw, lh) = parallaxcraft_artifact::depth::level_size(w, h, m as u32);
                *most = (most.0.max(lw), most.1.max(lh));
            }
        }
        for (w, h) in reference.iter().map(|l| (l.width, l.height)).chain(neighbour_levels) {
            if u64::from(w) * u64::from(h) * 4 > limits.max_storage_buffer_binding_size {
                return Err(too_large(format!(
                    "{VOTE_KERNEL}: a level of {w} × {h} pixels of 4 bytes, where the baseline binds {} bytes",
                    limits.max_storage_buffer_binding_size
                )));
            }
            if w.div_ceil(GROUP) > limits.max_compute_workgroups_per_dimension {
                return Err(too_large(format!("{VOTE_KERNEL}: a {w} wide level")));
            }
        }
        // The pixel buffers hold one level each: every level starts at pixel 0.
        let offsets = vec![0; reference.len()];
        let p = params_words(&view, &reference, &offsets, neighbours.len(), vote, params, true);
        let params_buffer = runner.upload("mvs.vote.params", &p.0, wgpu::BufferUsages::UNIFORM)?;
        let records = (neighbours.len().max(1) * RECORD_WORDS * 4) as u64;
        let neighbours_buffer = runner.buffer(
            "mvs.vote.neighbours",
            records,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let pass = runner.buffer(
            "mvs.vote.pass",
            PASS_BYTES,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        // Per level the reference's layer, written with the first submission, and the
        // neighbours' layer with its staging.
        let (mut textures, mut views, mut staging) = (Vec::new(), Vec::new(), Vec::new());
        for (m, theirs) in neighbour_levels.iter().enumerate() {
            let own = reference.get(m).copied();
            let sizes = [own.map_or((1, 1), |l| (l.width, l.height)), (theirs.0.max(1), theirs.1.max(1))];
            let (texture, view) = runner.stage_texture_array(
                "mvs.vote.levels",
                wgpu::TextureFormat::Rg32Uint,
                &sizes,
                |z| own.filter(|_| z == 0).map(|l| level_texels(l.depth, l.normal, l.valid)),
            )?;
            let len = Runner::staged_len(8, &[[1, 0, 0, sizes[1].0, sizes[1].1]]);
            staging.push(runner.buffer(
                "mvs.vote.staging",
                len,
                wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            )?);
            textures.push(texture);
            views.push(view);
        }
        let storage = wgpu::BufferUsages::STORAGE;
        let out = storage | wgpu::BufferUsages::COPY_SRC;
        let mut buffers = Vec::with_capacity(reference.len());
        for l in &reference {
            let n = u64::from(l.width) * u64::from(l.height) * 4;
            let inliers = runner.upload_with("mvs.vote.inliers", n, storage, {
                let words = l.inliers;
                move |at, block| {
                    for (k, out) in block.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *out = u32::from(words[at / 4 + k]).to_le_bytes();
                    }
                }
            })?;
            buffers.push(LevelBuffers {
                inliers,
                radius: runner.buffer("mvs.vote.radius", n, storage)?,
                occlusion: runner.buffer("mvs.vote.occlusion", n, storage)?,
                sum: runner.buffer("mvs.vote.sum", n, storage)?,
                word: runner.buffer("mvs.vote.tally", n, storage)?,
                mean: runner.buffer("mvs.vote.mean", n, storage)?,
                weight: runner.buffer("mvs.vote.weight", n, storage)?,
                depth: runner.buffer("mvs.vote.depth", n, out)?,
                out: runner.buffer("mvs.vote.word", n, out)?,
            });
        }
        let pipelines = ByImagePipelines {
            start: START.on(runner)?,
            occlude: OCCLUSION.on(runner)?,
            at_own: AT_OWN.on(runner)?,
            reopen: REOPEN.on(runner)?,
            at_mean: AT_MEAN.on(runner)?,
            decide: DECIDE.on(runner)?,
        };
        let mut binds = Vec::with_capacity(buffers.len());
        for b in &buffers {
            let (p, n, t) = (&params_buffer, Some(&neighbours_buffer), Some(views.as_slice()));
            let tally = [
                (11, b.sum.binding()),
                (12, b.word.binding()),
                (13, b.mean.binding()),
                (14, b.weight.binding()),
            ];
            let mut start = vec![(6, b.radius.binding()), (8, b.occlusion.binding())];
            start.extend(tally.iter().cloned());
            let occlude = [(6, b.radius.binding()), (7, b.inliers.binding()), (8, b.occlusion.binding())];
            let mut ballots = vec![(6, b.radius.binding()), (7, b.inliers.binding())];
            ballots.extend(tally.iter().cloned());
            let reopen = [(8, b.occlusion.binding()), (11, b.sum.binding()), (12, b.word.binding())];
            let mut decide = vec![(8, b.occlusion.binding()), (9, b.depth.binding()), (10, b.out.binding())];
            decide.extend(tally.iter().cloned());
            let group = |label: &str,
                         pipeline: &wgpu::ComputePipeline,
                         entries: &[(u32, wgpu::BindingResource<'_>)]| {
                bind_group(runner, label, pipeline, 0, entries)
            };
            binds.push(LevelBinds {
                start: group("mvs.vote.start", &pipelines.start, &entries(p, &pass, None, t, &start))?,
                occlude: group("mvs.vote.occlusion", &pipelines.occlude, &entries(p, &pass, n, t, &occlude))?,
                at_own: group("mvs.vote.at_own", &pipelines.at_own, &entries(p, &pass, n, t, &ballots))?,
                reopen: group("mvs.vote.reopen", &pipelines.reopen, &entries(p, &pass, None, None, &reopen))?,
                at_mean: group("mvs.vote.at_mean", &pipelines.at_mean, &entries(p, &pass, n, t, &ballots))?,
                decide: group("mvs.vote.decide", &pipelines.decide, &entries(p, &pass, None, t, &decide))?,
            });
        }
        Ok(Self {
            textures,
            staging,
            neighbours: neighbours_buffer,
            pass,
            buffers,
            binds,
            pipelines,
            levels: reference.iter().map(|l| (l.width, l.height)).collect(),
            neighbour_levels,
            view,
            planned: neighbours.len(),
            average: vote.average,
            islands: params.island_size(),
            _views: views,
            _params: params_buffer,
        })
    }

    /// The pass loop of `pipeline` with `bind` over the rows of every reference level (each with
    /// the bind group of its level), `neighbour` the neighbour of the step.
    #[allow(clippy::too_many_arguments)]
    fn per_level(
        &self,
        runner: &Runner,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bind: impl Fn(&LevelBinds) -> &wgpu::BindGroup,
        neighbour: usize,
        passes: Passes,
        cancel: &AtomicBool,
    ) -> Result<PassStats, GpuError> {
        let mut stats = PassStats::default();
        for (l, ((w, h), binds)) in self.levels.iter().zip(&self.binds).enumerate() {
            let at = At { level: l as u32, neighbour: neighbour as u32, onto: ALL_LEVELS };
            stats = stats
                + entry_passes(
                    runner,
                    label,
                    pipeline,
                    bind(binds),
                    &self.pass,
                    (*w, *h, 1),
                    at,
                    passes,
                    cancel,
                )?;
        }
        Ok(stats)
    }

    /// The start, on the device: step 1 and the tallies at their start.
    pub fn start(&self, runner: &Runner, passes: Passes, cancel: &AtomicBool) -> Result<PassStats, GpuError> {
        self.per_level(runner, "mvs.vote.start", &self.pipelines.start, |b| &b.start, 0, passes, cancel)
    }

    /// Packs the levels of `estimate`, the map of a neighbour image, into the staging of the
    /// arrays' second layer, without the device: the staging is free once the step before ran.
    pub fn stage_neighbour(
        &self,
        runner: &Runner,
        estimate: &DepthEstimate,
    ) -> Result<StagedNeighbour, GpuError> {
        let levels = estimate_levels(estimate);
        for (m, l) in levels.iter().enumerate() {
            let (w, h) = self.neighbour_levels[m];
            if l.width > w || l.height > h {
                return Err(GpuError::Kernel(format!(
                    "{VOTE_KERNEL}: a neighbour level of {} × {} where its view was {w} × {h}",
                    l.width, l.height
                )));
            }
        }
        let mut record = Words::default();
        neighbour_record(&mut record, &self.view, &estimate.header.view, &levels);
        let mut staged = Vec::with_capacity(levels.len());
        for (m, l) in levels.iter().enumerate() {
            let texels = level_texels(l.depth, l.normal, l.valid);
            let rect = [[1, 0, 0, l.width, l.height]];
            staged.push(runner.fill_staging(
                "mvs.vote.levels",
                &self.staging[m],
                &self.textures[m],
                &rect,
                |_| Some(&texels),
            )?);
        }
        Ok(StagedNeighbour { record, levels: levels.iter().map(|l| (l.width, l.height)).collect(), staged })
    }

    /// The step of planned neighbour `j` (staged by [`ByImage::stage_neighbour`]) on the device:
    /// its layer copied and its record written, then its occlusion of every reference level and
    /// its ballot on each reference pixel at the pixel's own depth with its part of the mean
    /// (`second` false), or its ballot at the mean depth (`second`, after [`ByImage::reopen`]).
    pub fn neighbour(
        &self,
        runner: &Runner,
        j: usize,
        n: &StagedNeighbour,
        second: bool,
        passes: Passes,
        cancel: &AtomicBool,
    ) -> Result<PassStats, GpuError> {
        if j >= self.planned {
            return Err(GpuError::Kernel(format!("{VOTE_KERNEL}: neighbour {j} of {}", self.planned)));
        }
        runner.queue().write_buffer(self.neighbours.wgpu(), (j * RECORD_WORDS * 4) as u64, &n.record.0);
        for (m, staged) in n.staged.iter().enumerate() {
            runner.copy_staged("mvs.vote.levels", &self.staging[m], &self.textures[m], staged)?;
        }
        if second {
            return self.per_level(
                runner,
                "mvs.vote.at_mean",
                &self.pipelines.at_mean,
                |b| &b.at_mean,
                j,
                passes,
                cancel,
            );
        }
        let mut stats = PassStats::default();
        for (l, binds) in self.binds.iter().enumerate() {
            for (m, (w, h)) in n.levels.iter().enumerate() {
                let at = At { level: m as u32, neighbour: j as u32, onto: l as u32 };
                stats = stats
                    + entry_passes(
                        runner,
                        "mvs.vote.occlusion",
                        &self.pipelines.occlude,
                        &binds.occlude,
                        &self.pass,
                        (*w, *h, 1),
                        at,
                        passes,
                        cancel,
                    )?;
            }
        }
        Ok(stats
            + self.per_level(
                runner,
                "mvs.vote.at_own",
                &self.pipelines.at_own,
                |b| &b.at_own,
                j,
                passes,
                cancel,
            )?)
    }

    /// With the vote at the mean depth ([`Average::First`]), after every neighbour's first step:
    /// whether the vote at each pixel's own depth leaves it open; the sums start again.
    pub fn reopen(
        &self,
        runner: &Runner,
        passes: Passes,
        cancel: &AtomicBool,
    ) -> Result<PassStats, GpuError> {
        self.per_level(runner, "mvs.vote.reopen", &self.pipelines.reopen, |b| &b.reopen, 0, passes, cancel)
    }

    /// The decisions of every level on the device, copied for their download: read them with
    /// [`ByImage::read`] after the device is dropped.
    pub fn decide(
        &self,
        runner: &Runner,
        passes: Passes,
        cancel: &AtomicBool,
    ) -> Result<(Vec<parallaxcraft_gpu::runner::Downloads>, PassStats), GpuError> {
        let stats = self.per_level(
            runner,
            "mvs.vote.decide",
            &self.pipelines.decide,
            |b| &b.decide,
            0,
            passes,
            cancel,
        )?;
        // A level at a time: the staging of all of them can pass the largest buffer.
        let copied = self
            .buffers
            .iter()
            .map(|b| runner.copy_for_download(&[&b.depth, &b.out]))
            .collect::<Result<_, _>>()?;
        Ok((copied, stats))
    }

    /// The votes of every level before step 6 from the downloads of [`ByImage::decide`].
    pub fn read(
        &self,
        runner: &Runner,
        copied: Vec<parallaxcraft_gpu::runner::Downloads>,
    ) -> Result<Vec<LevelVote>, GpuError> {
        copied
            .into_iter()
            .zip(&self.levels)
            .map(|(c, (w, h))| {
                runner.read_downloads_with(c, |parts| {
                    let n = *w as usize * *h as usize * 4;
                    match parts {
                        [d, c] if d.len() == n && c.len() == n => Ok(level_vote(d, c)),
                        _ => Err(GpuError::Kernel(format!("{VOTE_KERNEL}: a short download"))),
                    }
                })
            })
            .collect()
    }

    /// The reference's levels.
    pub fn levels(&self) -> &[(u32, u32)] {
        &self.levels
    }
}

/// The votes of the reference of `staged` before step 6 (no islands removed), with each
/// planned neighbour image on the device in turn, plan order, as `read` gives its maps (one per
/// view; none: absent). The next image is read on a thread while the device and the host take the
/// image before ([`crate::vote::each_image`]); its texels are packed and staged on `runner`
/// without the device, and `hold` gives the device for each step only (a lease: plans/speed.md
/// §S3 "Who holds the GPU when"), so the reads and the packing of a step run while other tasks
/// hold it. With [`Average::First`] every image is read and staged twice, as the CPU's
/// [`crate::vote::vote_by_image`] reads it: the vote at the mean depth needs every neighbour's
/// part of the mean first.
pub fn votes_by_image<R, E>(
    runner: &Runner,
    hold: impl Fn() -> Result<R, E>,
    staged: &ByImage,
    read: &crate::vote::ReadImage<'_, E>,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(Vec<LevelVote>, PassStats), E>
where
    R: std::ops::Deref<Target = Runner>,
    E: From<GpuError> + Send,
{
    let step = |second: bool| {
        let mut stats = PassStats::default();
        crate::vote::each_image(staged.planned, read, |j, maps| {
            let Some(map) = maps.first() else { return Ok(()) };
            if maps.len() > 1 {
                return Err(too_large(format!("{VOTE_KERNEL}: an image of several views")).into());
            }
            let n = staged.stage_neighbour(runner, map)?;
            drop(maps);
            stats = stats + staged.neighbour(&*hold()?, j, &n, second, passes, cancel)?;
            Ok(())
        })?;
        Ok::<_, E>(stats)
    };
    let mut stats = staged.start(&*hold()?, passes, cancel)?;
    stats = stats + step(false)?;
    if staged.average == Average::First {
        stats = stats + staged.reopen(&*hold()?, passes, cancel)?;
        stats = stats + step(true)?;
    }
    let (copied, decided) = staged.decide(&*hold()?, passes, cancel)?;
    let votes = staged.read(runner, copied)?;
    Ok((votes, stats + decided))
}

/// The filter by the sum vote on the GPU with one neighbour image at a time: the map of
/// [`filter`] (the same votes: the module text of `vote.wgsl`) in device memory that does not grow
/// with the count of neighbours and in host memory that holds two neighbour images, not all of
/// them. `staged` is [`ByImage::stage`] of `estimate`; the rest as [`votes_by_image`], and the
/// islands, the levels and the map are made without the device.
#[allow(clippy::too_many_arguments)]
pub fn filter_by_image<R, E>(
    runner: &Runner,
    hold: impl Fn() -> Result<R, E>,
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    staged: ByImage,
    read: &crate::vote::ReadImage<'_, E>,
    absent: Vec<Absent>,
    params: &DepthParams,
    passes: Passes,
    cancel: &AtomicBool,
) -> Result<(DepthMap, FilterCounts, PassStats), E>
where
    R: std::ops::Deref<Target = Runner>,
    E: From<GpuError> + Send,
{
    let (mut votes, stats) = votes_by_image(runner, hold, &staged, read, passes, cancel)?;
    let (islands, levels) = (staged.islands, staged.levels.clone());
    drop(staged);
    for (vote, (w, _)) in votes.iter_mut().zip(&levels) {
        remove_islands(vote, *w as usize, islands);
    }
    let (map, counts) = filtered(plan, view_plan, estimate, votes, absent, params);
    Ok((map, counts, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::plan::plan;
    use crate::testkit::{image_id, index_of, plane_scene};

    /// Tier 0, no GPU: on wgpu's noop device the vote's WGSL compiles, the bindings of its
    /// entries validate, and its passes run over every level of the reference and of its
    /// neighbours, with every neighbour on the device at once and with one at a time (each rule of
    /// the mean); the votes have the levels' sizes.
    #[test]
    fn the_vote_compiles_and_dispatches_on_the_noop_device() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        let p = DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail);
        let scene = plane_scene(3, 3.0, 10.0, 0.2, (19, 13), 19.0);
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let maps: Vec<DepthEstimate> = (0..3)
            .map(|i| {
                let mut e = scene.truth_estimate(&plan, i, &p).ok_or("no true map")?;
                scene.truth_coarse(&mut e, 2);
                Ok(e)
            })
            .collect::<Result<_, String>>()?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        let rule = p.vote.ok_or("no sum vote")?;
        let staged =
            VoteMaps::stage(&runner, &maps[1], &neighbours, 1, &rule, &p).map_err(|e| e.to_string())?;
        let cancel = AtomicBool::new(false);
        let (v, stats) =
            votes(&runner, &staged, Passes::Pixels(4 * 19), &cancel).map_err(|e| e.to_string())?;
        let sizes: Vec<usize> = v.iter().map(|l| l.keep.len()).collect();
        assert_eq!(sizes, [19 * 13, 9 * 6, 4 * 3]);
        assert!(stats.passes >= 9, "{stats:?}");
        // An image of several views is the CPU kernel's.
        let two = vec![vec![&maps[0], &maps[2]]];
        assert!(matches!(VoteMaps::stage(&runner, &maps[1], &two, 1, &rule, &p), Err(GpuError::TooLarge(_))));
        for average in [Average::First, Average::Kept, Average::Off] {
            let p = DepthParams { vote: Some(SumVote { average, ..rule }), ..p };
            let (v, stats) = crate::gpu::check::votes_one_at_a_time(
                &runner,
                &maps[1],
                &neighbours,
                &p,
                Passes::Pixels(4 * 19),
            )
            .map_err(|e| e.to_string())?;
            let sizes: Vec<usize> = v.iter().map(|l| l.keep.len()).collect();
            assert_eq!(sizes, [19 * 13, 9 * 6, 4 * 3], "{average:?}");
            assert!(stats.passes >= 9, "{stats:?}");
        }
        let two = [vec![(19, 13), (19, 13)]];
        assert!(matches!(ByImage::stage(&runner, &maps[1], &two, 1, &rule, &p), Err(GpuError::TooLarge(_))));
        Ok(())
    }

    /// A filter with the most neighbours holds no more device memory than it reserves, its staged
    /// texels counted (pxc-dmci: they stayed staged until the first pass, each held twice, and a
    /// 12 MP filter took 5.2 GB of 2.6 reserved). No GPU: the runner's own count on the noop
    /// device, which runs the staging and the passes.
    #[test]
    fn a_filter_stays_within_its_reservation() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::noop().ok_or("wgpu's noop device opens")?;
        let size = (240, 180);
        let p = DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail);
        let scene = plane_scene(3, 1.0, 10.0, 0.2, size, 210.0);
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let mut map = scene.truth_estimate(&plan, 1, &p).ok_or("no true map")?;
        scene.truth_coarse(&mut map, 2);
        let neighbours = vec![vec![&map]; MAX_NEIGHBOURS];
        let rule = p.vote.ok_or("no sum vote")?;
        runner.reset_peak();
        let staged = VoteMaps::stage(&runner, &map, &neighbours, 1, &rule, &p).map_err(|e| e.to_string())?;
        votes(&runner, &staged, Passes::Paced, &AtomicBool::new(false)).map_err(|e| e.to_string())?;
        // Of the 16 MiB for the buffers' size classes, the 1 that so small a map can need: the
        // whole would hide the texels staged twice.
        let reserved = gpu_memory(u64::from(size.0 * size.1), MAX_NEIGHBOURS) - (15 << 20);
        assert!(runner.peak_bytes() <= reserved, "{} > {reserved}", runner.peak_bytes());
        Ok(())
    }

    /// Tier 1, on this node's GPU: every case of the row within its band, at both pass sizes
    /// (the row the node's self-test runs one case of). `Swarm/jobs.py run --gpu -- cargo test
    /// -p parallaxcraft-mvs --features gpu --lib vote_row -- --ignored --nocapture`
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn the_vote_row_passes_on_this_gpu() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let mut ok = true;
        for r in parallaxcraft_gpu::check::check_row(&super::super::check::VOTE_CHECK, &runner) {
            eprintln!("{}", r.line());
            ok &= r.passed();
        }
        assert!(ok);
        Ok(())
    }

    /// Tier 1 (pxc-mg9v): a 27 MP map (5568 × 4872, `gopro-415`'s at full size), whose three
    /// levels pass one binding of the baseline, so that the vote with every neighbour on the device
    /// is the CPU's, votes on the GPU one neighbour at a time within the device memory its variant
    /// reserves ([`gpu_memory_by_image`]), and keeps the true maps of the plane. Release-only (the
    /// maps are made on the CPU), alone in its GPU job: `Swarm/jobs.py run --gpu -- cargo test -p
    /// parallaxcraft-mvs --features gpu --release --lib vote_at_27_mp -- --ignored --nocapture`
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn the_vote_at_27_mp_runs_one_neighbour_at_a_time_within_its_reservation() -> Result<(), String> {
        if cfg!(debug_assertions) {
            eprintln!("SKIPPED: a 27 MP case on the CPU part is release-only; add --release");
            return Ok(());
        }
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let size = (5568, 4872);
        let p = DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail);
        let scene = plane_scene(3, 0.25, 10.0, 0.2, size, 4600.0);
        let plan = plan(&scene.scene(256), &p).map_err(|e| e.to_string())?;
        let maps: Vec<DepthEstimate> = (0..3)
            .map(|i| {
                let mut e = scene.truth_estimate(&plan, i, &p).ok_or("no true map")?;
                scene.truth_coarse(&mut e, 2);
                Ok(e)
            })
            .collect::<Result<_, String>>()?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        let rule = p.vote.ok_or("no sum vote")?;
        assert!(matches!(
            VoteMaps::stage(&runner, &maps[1], &neighbours, 1, &rule, &p),
            Err(GpuError::TooLarge(_))
        ));
        runner.reset_peak();
        let started = std::time::Instant::now();
        let (votes, stats) =
            crate::gpu::check::votes_one_at_a_time(&runner, &maps[1], &neighbours, &p, Passes::Paced)
                .map_err(|e| e.to_string())?;
        let (peak, declared) = (runner.peak_bytes(), gpu_memory_by_image(u64::from(size.0 * size.1)));
        let c = votes.first().ok_or("no level")?.counts;
        eprintln!(
            "{} neighbours, {:.1} s ({} passes): device peak {peak} B of {declared} declared; level 0: {c:?}",
            neighbours.len(),
            started.elapsed().as_secs_f64(),
            stats.passes
        );
        assert!(peak <= declared, "{peak} > {declared}");
        assert!(c.good + c.norm > c.estimated * 9 / 10, "{c:?}");
        Ok(())
    }

    /// Tier 1, on this node's GPU: the vote with one neighbour image at a time ([`ByImage`])
    /// gives the votes of the vote with every neighbour on the device at once within the bars of
    /// the vote's row, on each scene of the row with each rule of the mean (the row judges the
    /// default rule against the CPU), so the filter's GPU variants give one map up to the rounding
    /// of the device's compiler. `Swarm/jobs.py run --gpu -- cargo test -p parallaxcraft-mvs
    /// --features gpu --lib vote_forms -- --ignored --nocapture`
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn the_vote_forms_give_the_same_votes_on_this_gpu() -> Result<(), String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        let mut ok = true;
        for average in [Average::First, Average::Kept, Average::Off] {
            for d in super::super::check::vote_forms_differ(&runner, average).map_err(|e| e.to_string())? {
                eprintln!("{average:?}: {d:?}");
                ok &= d.within_the_row();
            }
        }
        assert!(ok, "the forms differ past the row's bars");
        Ok(())
    }
}
