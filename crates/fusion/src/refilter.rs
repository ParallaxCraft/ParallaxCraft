//! The second depth filter of the dense cloud (pxc-fkfz; always on, `refilter` is an internal
//! control of C6, not a setting): every filtered map is checked again against the maps of its
//! neighbours before the point fusion, and each depth it keeps moves to the weighted mean of the
//! maps that agree with it.
//!
//! The depth stage's vote keeps a sample that enough neighbours support; a sample that only its
//! own map holds (weak texture, a single view) passes it, and the fusion keeps it as a point of
//! support 1. The re-filter judges every pixel from its own camera's line of sight instead: the
//! neighbours' surfaces drawn into the reference view say where the first surface on the ray
//! lies, and a pixel whose depth is far from it (behind a surface the others see, or floating in
//! front of the surfaces that other cameras see through it) is dropped.
//!
//! # Method
//!
//! With `t` the footprint per unit depth of the reference view (1 / √(fx fy)) and `D` a depth,
//! `2tD` is about two pixel footprints there.
//!
//! 0. **Fill** (pxc-4qze). The holes of each map are filled from its coarser stored levels (the
//!    depth stage's voted levels at 1/2 and 1/4 of the size), the coarsest first: level 2 into
//!    level 1, then the filled level 1 into the map. A pixel without a depth takes the depth
//!    where its ray meets the coarser level's mesh: the cell of 4 pixel centres around its
//!    position, cut along the diagonal whose two ends have a depth and differ less (a tie: the
//!    one from the top left), the half that holds the position, with all three corners and
//!    facing the camera within about 78°. It takes that triangle's normal. The filled maps are
//!    the input of every later step, as reference and as neighbour (their hole weights
//!    included).
//! 1. **Neighbours.** Of every view of another physical image, the share of its valid pixels
//!    (on a grid of every 8th pixel) that fall in front of the reference camera inside its
//!    raster; views with at least 1 % are neighbours, best first, at most
//!    [`FusionParams::refilter_neighbours`].
//! 2. **Weights.** Each map gets a weight per pixel that rises from 0 at a hole to 1 at 2 % of
//!    the map width from it (the exact Euclidean distance to the nearest pixel without depth;
//!    the image border is not a hole): samples at the edge of a map count less.
//! 3. **Drawing.** Each neighbour map is drawn into the reference view as a mesh: the 2 × 2
//!    pixel quads of its pixels that land in the reference raster in front of the camera, cut
//!    along the diagonal of the smaller depth difference (three such pixels: the one triangle).
//!    A triangle is drawn only when it faces its own camera within about 87° (the grazing ones
//!    join two surfaces), faces the reference camera (its winding in the reference raster), and
//!    spans at most a quarter of the reference raster each way. Depth and weight are linear in
//!    the raster; the nearer fragment wins.
//! 4. **Samples.** At a reference pixel each layer (the reference map, then each drawn
//!    neighbour) with a depth there gives a sample: its depth, its weight, and the normal of the
//!    points that the reference rays meet at that layer's depths, across the pixel on each axis
//!    (from the two adjacent pixels, or one-sided from the pixel and one of them). A layer with
//!    no adjacent depth on an axis gives no sample; a pixel whose own map gives none becomes
//!    empty.
//! 5. **The surface on the ray.** The samples sorted by depth; for each candidate depth `D` in
//!    turn: the support is the weight of the samples nearer than `D + 2tD`; the conflict is the
//!    weight of the cameras (the reference and each neighbour) that see the candidate point in
//!    front of their own surface: by more than `2tD`, or within it with a surface normal that
//!    differs from the candidate's (dot ≤ 0.9; a camera whose map gives no normal there
//!    conflicts whenever the point is in front). A camera whose surface is much coarser than
//!    the candidate (more than 2.5 × `2tD` behind it) counts less, divided by its footprint
//!    ratio. The first candidate whose support is at least its conflict is the surface. The
//!    search stops at the first candidate deeper than the keep reach of step 6 (the pixel is
//!    dropped whatever lies beyond), so a candidate deeper is never tested.
//! 6. **Keep or drop.** A pixel stays when its depth is within `10 t d` of the surface. A filled
//!    pixel is an interpolation, so it must already lie on the surface: within `t d` of it, with
//!    a normal within about 26° of the surface sample's, and at least [`NEIGHBOURS`]
//!    neighbour's sample within `±2tD` of it. A depth of the map's own needs no neighbour's
//!    sample (pxc-q2ba; the depth stage's vote asked for its support already): on gopro-415 the
//!    rule for every pixel (pxc-fsyc) dropped whole far regions that no drawn neighbour holds,
//!    and still did with more neighbours or with support found by projection. The depth
//!    of a pixel that stays becomes the weighted mean of the samples within `±5tD` of the
//!    surface that are next to it in depth order. Its stored normal stays.
//!
//! The rule follows the clean spec of the reference run's dense-cloud step (the second filter
//! that our cloud lacked; `Swarm/` notes, never the reference's code), with our own pixel
//! convention (pixel centres at integer positions). Ours differs in the fill's tie (the
//! reference fills nothing there, which leaves a hole in a plane tilted along one image axis)
//! and its step 6 (the reference judges filled and own depths alike: within `10 t d`, the
//! one-pixel normal within about 26°, no support rule).
//!
//! **Measured** (pxc-fkfz, `phone-28` at 1/2, main 5b72201's C5 maps, `xtask measure c6 --input
//! ours`; distances in the reference's cloud cells to its surface: median / 90 % / share within
//! 2; coverage: the reference's points within 2 cells of ours). Off: 19.1 M points, 0.722 /
//! 3.09 / 81.2 %, coverage 92.4 %. On: 14.0 M points, 0.564 / 2.36 / 86.9 %, coverage 89.7 %;
//! the reference's own cloud 11.8 M, 0.597 / 2.55 / 85.4 % (and our C6 on its maps covers
//! 89.8 %). Variants not kept, same input: the normals of step 4 only from both adjacent pixels
//! (the reference's rule; 38 % of our pixels have a hole beside them: 6.5 M points, coverage
//! 79.4 %); the pixel's own normal within 26° of the surface's as a further keep test (it drops
//! 9.3 M pixels on the noise of one-pixel normals: 9.3 M points, coverage 88.5 %; at 0.7: 11.1 M,
//! 89.0 %); normals over 2 or 3 pixels (more accurate, 0.50 / 2.05, but coverage 87.3 %).
//!
//! **Measured** (pxc-4qze, the fill; same command on a kept project of main 1c917b7's C5; the
//! ruler coverage: the share of the reference mesh's area that a point within 2.5 cells lands
//! on).
//! Without the fill: 10.2 M points, 0.490 / 2.01 / 89.9 %, coverage 85.6 %, ruler coverage
//! 0.476. With it (17.1 M of 35.3 M pixels filled): 19.9 M points, 0.555 / 2.08 / 89.1 %,
//! coverage 92.5 %, ruler coverage 0.632; the reference's cloud 0.597 / 2.55 / 85.4 %, ruler
//! coverage 0.615. Variants not kept, same input: every filled pixel that passes step 6 (the
//! reference's rule: 22.0 M points, 0.599 / 2.36 / 86.5 %, coverage 93.8 %); one supporting
//! neighbour (21.2 M, 0.578 / 2.21 / 87.9 %, 93.4 %); the fill from level 1 only (16.1 M,
//! 0.546 / 2.20 / 88.2 %, 91.6 %; with one supporting neighbour 15.3 M, 0.525 / 2.05 / 89.5 %,
//! 89.9 %); pixels with no adjacent depth judged with their stored normal instead of dropped
//! (11.2 M, 0.513 / 2.12 / 88.9 %, coverage 87.4 %). The fill doubles the samples the fusion
//! holds and about doubles its time (C6 30 -> 66 s in the measure run).
//!
//! **Measured** (pxc-ui7z, the keep rules of step 6; same command, main e4299d8's C5; correct:
//! points of support 2 or more within 2.5 cells of the reference mesh; far: the share of them
//! beyond it). Before (every pixel within `10 t d`, a filled one with 2 supporting neighbours):
//! correct 10.4 M, far 4.68 %, their median distance 0.473, coverage 92.5 %, ruler coverage
//! 0.632. Now: 7.78 M, 3.66 %, 0.401, 92.7 %, 0.644. The reference's cloud: 6.92 M, 2.69 %,
//! 0.417, ruler coverage 0.615. On the reference's own maps: 10.8 M, 1.66 %, ruler coverage
//! 0.600 before, 6.99 M, 1.19 %, 0.598 now, so the rest of the gap comes from our maps.
//! Variants not kept, on our maps (correct M / far % / coverage %):
//! - one rule alone, filled pixels: normal 8.55 / 3.79 / 92.1; within `2 t d` 9.23 / 3.86 /
//!   92.2; support within `2 t D` 9.95 / 4.20 / 92.2; 3 neighbours 9.75 / 4.12 / 91.5; only
//!   neighbours with a depth of their own 7.45 / 2.85 / 88.6; holes of at most 4 pixels 9.40 /
//!   3.75 / 91.3; filled samples at a lower weight 10.3 / 5.33 / 92.8;
//! - filled within `0.7 t d` 7.57 / 3.55 / 92.7, but 6.81 M correct on the reference's maps;
//! - a rule for own depths too, the stored normal against the weighted mean normal of the
//!   samples within `±5tD`: within 26° 6.56 / 2.96 / 92.1 (with `0.7 t d` 6.35 / 2.82 / 92.0),
//!   fewer correct points than the reference; within 46° (with `0.7 t d`) 7.29 / 3.34 / 92.4,
//!   but 5.98 M correct on the reference's maps;
//! - half the depth tolerance of the cloud's support count: no change (the far points are where
//!   maps agree on a wrong depth).
//!
//! **Measured** (pxc-fsyc, the support rule for every pixel; `xtask measure c6`, main 784a232's
//! C5, whose depths are means already; far / correct / ruler coverage in the reference's own
//! cell). Before (a neighbour's sample within `±5tD`, asked of filled pixels only): 2.37 %,
//! 9.10 M, 0.650; the reference's cloud 2.25 %, 7.06 M, 0.594. Now, with `see_behind` 1.5 (the crate
//! document, step 7): 2.20 %, 9.00 M, 0.641. On the reference's maps 0.50 %, 6.54 M, 0.559 before,
//! 0.38 %, 6.26 M, 0.533 now. Variants not kept, on our maps, `see_behind` still 2:
//! - one value alone: keep within `5 t d` 2.35 / 9.06 / 0.650, `3 t d` 2.32 / 8.96 / 0.648; the
//!   weighted median of the band 2.43 / 9.07 / 0.649; the support band of step 5 at `1.5tD`
//!   2.40 / 9.21 / 0.652;
//! - the mean over `±2tD` 2.51 / 9.02 / 0.645, `±3tD` 2.41 / 9.08 / 0.648, `±8tD` 2.35 / 9.10 /
//!   0.651, `±12tD` 2.34 / 9.10 / 0.651: a wider mean gains little and takes in the drawn
//!   triangles that bridge a depth step, so a pixel beside the step moves by 2 footprints (the
//!   test of this module);
//! - an own depth with a neighbour's sample within `±5tD` 2.27 / 9.08 / 0.646, `±3tD` 2.26 /
//!   9.07 / 0.645, `±2tD` (filled pixels still `±5tD`) 2.23 / 9.04 / 0.644; two neighbours within
//!   `±5tD` 1.94 / 8.84 / 0.622 (it would drop what two photos alone see); the rule not asked
//!   where no neighbour draws anything on the ray 2.33 / 9.09 / 0.649 (those pixels hold most of
//!   the gain).
//!
//! Each reference map is computed alone from the input maps (never from another's result), so
//! the result does not depend on the order or the thread count.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::{DepthView, LevelRaster, canonical_normal, encode_normal};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use rayon::prelude::*;

use crate::cloud::{FuseError, FusionSource};
use crate::colour::{ColourFrame, ColourImage, Window as PhotoWindow};
use crate::params::FusionParams;

/// The support band: samples nearer than `D + SUPPORT × t D` support the candidate depth `D`,
/// and a camera whose surface lies more than this behind the candidate point sees through it.
const SUPPORT: f64 = 2.0;
/// A pixel stays when its own depth `d` is within `KEEP × t d` of the surface on its ray.
const KEEP: f64 = 10.0;
/// The new depth is the weighted mean of the samples within `MEAN × t D` of the surface.
const MEAN: f64 = 5.0;
/// Normals agree when their dot product is above this (about 26°).
const NORMAL_DOT: f64 = 0.9;
/// A conflicting camera whose surface lies more than `COARSE × SUPPORT × t D` behind the
/// candidate counts less: its weight divided by its footprint ratio.
const COARSE: f64 = 2.5;
/// The weight of a sample reaches 1 at this share of the map width from a hole.
const RAMP: f64 = 0.02;
/// The least weight of a sample with a depth.
const MIN_WEIGHT: f64 = 1e-6;
/// A drawn triangle faces its own camera when the cosine between its normal and the line of
/// sight is at least this (about 87°).
const FACING: f64 = 0.05;
/// A drawn triangle spans at most this share of the reference raster each way.
const SPAN: f64 = 0.25;
/// Neighbours are found on a grid of every `GRID`-th pixel each way.
const GRID: usize = 8;
/// A view is a neighbour when at least this share of its grid pixels falls in the reference.
const MIN_OVERLAP: f64 = 0.01;
/// A triangle of a coarser level fills a hole when the cosine between its normal and the line
/// of sight is at least this (about 78°).
const FILL_FACING: f64 = 0.2;
/// A filled pixel stays only when at least this many neighbour samples lie within the support band
/// around the surface on its ray (a depth of the map's own needs none: pxc-q2ba).
const NEIGHBOURS: usize = 1;
/// [`KEEP`] of a filled pixel: a coarse depth stays only where it already lies on the surface.
const FILL_KEEP: f64 = 1.0;
/// Runs of fill cells ([`cell_runs`]) at most this many columns apart are tried as one: the pixels
/// between find no triangle, and a bisection costs as much as trying a few of them.
const CELL_GAP: usize = 4;
/// A row of hole weights takes the nearest hole of each pixel by a scan out from it while the scans
/// read fewer than this many column distances per pixel of the row, else the distance transform.
const SCAN_ROW: u64 = 4;
/// Whether the support rule of step 6 is asked of every pixel, as pxc-fsyc wrote it (an internal trial
/// switch of pxc-q2ba: `PXC_REFILTER_SUPPORT=all`), not of filled pixels only.
pub(crate) fn support_for_all() -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALL.get_or_init(|| std::env::var("PXC_REFILTER_SUPPORT").is_ok_and(|v| v == "all"))
}

/// What the re-filter did, over all maps, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefilterCounts {
    /// Pixels with a depth in the input maps (after the fill).
    pub input: u64,
    /// Pixels without a depth in the finest level that the fill gave one.
    pub filled: u64,
    /// Pixels kept (with a new depth).
    pub kept: u64,
    /// Dropped: the map has no depth at an adjacent pixel (no sample of its own).
    pub edge: u64,
    /// Dropped: no candidate depth has support at least its conflict (and none lies deeper than
    /// the keep reach of the own depth).
    pub no_surface: u64,
    /// Dropped: the own depth is too far from the surface (or no candidate within its keep reach
    /// has support at least its conflict, and one lies deeper).
    pub depth: u64,
    /// Dropped: a filled pixel whose normal disagrees with the surface's.
    pub normal: u64,
    /// Dropped: a pixel that no neighbour holds.
    pub unsupported: u64,
    /// Neighbours over all views.
    pub neighbours: u64,
}

impl RefilterCounts {
    /// Every count of `c` added to these.
    pub fn add(&mut self, c: &RefilterCounts) {
        self.input += c.input;
        self.filled += c.filled;
        self.kept += c.kept;
        self.edge += c.edge;
        self.no_surface += c.no_surface;
        self.depth += c.depth;
        self.normal += c.normal;
        self.unsupported += c.unsupported;
        self.neighbours += c.neighbours;
    }
}

/// A reference layer and the rectangle of its cut raster that a round decides, its rows then its
/// columns (all of them: `0..usize::MAX`): a tile of a map whose neighbours' parts do not fit a
/// task's memory at once (pxc-j87w).
pub type Unit = (usize, Rect);

/// Rows, then columns, of a raster.
pub type Rect = [std::ops::Range<usize>; 2];

/// Every row and column of a raster.
pub const ALL: Rect = [0..usize::MAX, 0..usize::MAX];

/// One map of the re-filter input: a view of a physical image, over the region of its raster
/// that its role keeps ([`Cut`]).
///
/// Every ray and projection of a layer is made in its whole view, and its arrays' pixels move by
/// the region's integer corner (as on the GPU since pxc-jrrw): no rounding depends on the cut, so
/// a map is the same whether a task holds a neighbour whole, cut to its depths, or only the part
/// of it that a tile of the reference reads (pxc-j87w). The reference's own raster positions
/// (drawing) are those of its cut, which is the same in every task ([`Cut::Own`]).
struct Layer {
    /// The map's view, and the pixels `[x0, y0, width, height]` of it that the arrays cover.
    whole: DepthView,
    region: [u32; 4],
    /// The width and height of the rectangle the device keeps for its arrays: for a layer it
    /// filters the plan's bound of its region ([`Probe::own`], which holds it), so a round
    /// takes on the device what its plan counted (`gpu::round_fits`); else its region.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    slot: [u32; 2],
    image: usize,
    /// Camera z of each pixel, 0 where none.
    depth: Vec<f32>,
    /// The hole weight of each pixel (step 2), coded ([`WeightCode`]), and the weights of the
    /// codes ([`weight_table`] of its view's width).
    code: Vec<WeightCode>,
    weights: Arc<[f32]>,
    /// The stored normal codes.
    normal: Vec<[i16; 2]>,
    /// Whether the fill gave the pixel its depth.
    filled: Vec<bool>,
    /// The triangles of the quad right and below each pixel that face the camera of the map
    /// (step 3), one bit for each entry of [`quad`].
    facing: Vec<u8>,
    /// What the image sees ([`seen`]); empty without the see-through vote.
    seen: Vec<f32>,
}

impl Layer {
    /// The width and height of its arrays.
    fn width(&self) -> usize {
        self.region[2] as usize
    }

    fn height(&self) -> usize {
        self.region[3] as usize
    }

    fn pixels(&self) -> usize {
        self.width() * self.height()
    }

    /// The hole weight of pixel `i` of its arrays (step 2).
    fn weight(&self, i: usize) -> f32 {
        self.weights[self.code[i] as usize]
    }

    /// The ray of pixel `(x, y)` of its arrays, in its view frame (z = 1).
    fn ray(&self, x: usize, y: usize) -> Vector3<f64> {
        let [x0, y0, _, _] = self.region;
        self.whole.ray((x + x0 as usize) as f64, (y + y0 as usize) as f64)
    }

    /// The pixel of its arrays that holds the position `(u, v)` of the whole view (pixel centres
    /// at integers); None outside them.
    fn pixel(&self, u: f64, v: f64) -> Option<usize> {
        let [x0, y0, w, h] = self.region.map(f64::from);
        let (x, y) = ((u + 0.5).floor() - x0, (v + 0.5).floor() - y0);
        (x >= 0.0 && y >= 0.0 && x < w && y < h).then(|| y as usize * self.width() + x as usize)
    }
}

/// A map after the re-filter, over the region of its view that holds its depths and what it saw
/// (none outside): a map of a few pixels of a large view holds a few pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct CleanMap {
    pub view: DepthView,
    /// The pixels `[x0, y0, width, height]` of the view that the arrays below cover, row by row:
    /// the smallest rectangle with every depth and seen depth (the pixel `[0, 0, 1, 1]`, empty,
    /// where it has none); a part of it for a map read in part (a C6 fuse tile reads only the
    /// pixels around its box).
    pub region: [u32; 4],
    /// Camera z of each pixel of the region, 0 where none.
    pub depth: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
    /// What the image saw before it ([`seen`]); empty without the see-through vote.
    pub seen: Vec<f32>,
}

impl CleanMap {
    /// The map of `view` from arrays over its pixels `region` (`seen` empty, or as large):
    /// cut to the smallest rectangle that holds its depths and seen depths, so one map has one
    /// value whatever region it was made in.
    pub fn of_region(
        view: DepthView,
        region: [u32; 4],
        depth: &[f32],
        normal: &[[i16; 2]],
        seen: &[f32],
    ) -> Self {
        let [rx, ry, rw, rh] = region;
        let local = [depth_extent(rw, rh, depth), depth_extent(rw, rh, seen)];
        let Some([x0, y0, x1, y1]) = local
            .into_iter()
            .flatten()
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
        else {
            // Nothing at all: one empty pixel, which keeps whether it has a seen layer.
            let seen = if seen.is_empty() { Vec::new() } else { vec![0.0] };
            return Self { view, region: [0, 0, 1, 1], depth: vec![0.0], normal: vec![[0, 0]], seen };
        };
        let (rw, width) = (rw as usize, (x1 - x0 + 1) as usize);
        let rows = |y: u32| y as usize * rw + x0 as usize..y as usize * rw + x0 as usize + width;
        let seen = if seen.is_empty() {
            Vec::new()
        } else {
            (y0..=y1).flat_map(|y| seen[rows(y)].iter().copied()).collect()
        };
        Self {
            view,
            region: [rx + x0, ry + y0, x1 - x0 + 1, y1 - y0 + 1],
            depth: (y0..=y1).flat_map(|y| depth[rows(y)].iter().copied()).collect(),
            normal: (y0..=y1).flat_map(|y| normal[rows(y)].iter().copied()).collect(),
            seen,
        }
    }

    /// Its samples, as the fusion reads them.
    pub fn sample_map(&self, dp: &DepthParams) -> SampleMap {
        let valid: Vec<bool> = self.depth.iter().map(|d| *d > 0.0).collect();
        let w = self.window();
        SampleMap::of_region(
            self.view,
            self.region,
            &self.depth,
            &self.normal,
            &valid,
            dp,
            [w.x0, w.y0, w.width, w.height],
        )
    }

    /// Its samples over the pixels `[x0, x1) × [y0, y1)` of the view (`part`, a part of its window
    /// as [`Window::part_within`] gives it): the same samples as [`CleanMap::sample_map`] there
    /// when the map holds `part` and the ring of one pixel around it (or the region ends there),
    /// so a map read in part gives them too. A lookup whose owner pixel and bilinear neighbours
    /// lie at least two pixels inside `within` (their radius reads the ring around them) finds
    /// what it finds in the whole map, for the work of the part.
    pub fn sample_map_part(&self, dp: &DepthParams, part: [u32; 4]) -> SampleMap {
        let valid: Vec<bool> = self.depth.iter().map(|d| *d > 0.0).collect();
        let [x0, y0, x1, y1] = part;
        SampleMap::of_region(
            self.view,
            self.region,
            &self.depth,
            &self.normal,
            &valid,
            dp,
            [x0, y0, x1 - x0, y1 - y0],
        )
    }

    /// The window of its depths ([`depth_window`]) in the view: what its sample map holds.
    pub fn window(&self) -> Window {
        let [rx, ry, rw, rh] = self.region;
        match depth_extent(rw, rh, &self.depth) {
            Some([x0, y0, x1, y1]) => {
                Window { x0: rx + x0, y0: ry + y0, width: x1 - x0 + 1, height: y1 - y0 + 1 }
            }
            None => Window { x0: 0, y0: 0, width: 1, height: 1 },
        }
    }

    /// What the image saw, over the whole view (0 outside the region); empty without the vote.
    pub fn seen_whole(&self) -> Vec<f32> {
        if self.seen.is_empty() {
            return Vec::new();
        }
        let (w, h) = (self.view.width as usize, self.view.height as usize);
        let [rx, ry, rw, _] = self.region.map(|v| v as usize);
        let mut out = vec![0f32; w * h];
        for (y, row) in self.seen.chunks(rw.max(1)).enumerate() {
            out[(ry + y) * w + rx..][..row.len()].copy_from_slice(row);
        }
        out
    }
}

/// The first and last column and row `[x0, y0, x1, y1]` with a value above 0 of a raster `w` ×
/// `h`; None: none (or an empty raster). The first and last rows with a value are found from the
/// top and the bottom; of the rows between, only the columns outside the extent so far are read.
fn depth_extent(w: u32, h: u32, values: &[f32]) -> Option<[u32; 4]> {
    depth_extent_in(Boxed::whole(values, w as usize, h as usize), [0, 0, w, h])
}

/// [`depth_extent`] of a raster whose values over a box of it are `values`, all those above 0
/// lying in its pixels `[x0, x1) × [y0, y1)` (`within`): only those are read.
fn depth_extent_in(values: Boxed<'_, f32>, within: [u32; 4]) -> Option<[u32; 4]> {
    let has = |d: &f32| *d > 0.0;
    let [bx0, by0, bx1, by1] = values.part(within.map(|v| v as usize));
    if bx0 >= bx1 || by0 >= by1 {
        return None;
    }
    let rows: Vec<&[f32]> = (by0..by1).map(|y| values.slice(y, bx0..bx1)).collect();
    let y0 = rows.iter().position(|r| r.iter().any(has))?;
    let y1 = rows.iter().rposition(|r| r.iter().any(has)).unwrap_or(y0);
    let (mut x0, mut x1) = (usize::MAX, 0);
    for row in &rows[y0..=y1] {
        if let Some(first) = row[..x0.min(row.len())].iter().position(has) {
            x0 = first;
        }
        if let Some(last) = row.get(x1 + 1..).and_then(|r| r.iter().rposition(has)) {
            x1 += 1 + last;
        }
    }
    Some([(bx0 + x0) as u32, (by0 + y0) as u32, (bx0 + x1) as u32, (by0 + y1) as u32])
}

/// The values of a raster over a box of it, its pixels `[x0, x1) × [y0, y1)` (`b`), row by row:
/// the pixels outside the box have the default value (no depth, no normal, no mark).
#[derive(Clone, Copy, Debug)]
struct Boxed<'a, T> {
    v: &'a [T],
    b: [usize; 4],
}

impl<'a, T: Copy + Default> Boxed<'a, T> {
    /// The values of a whole `w` × `h` raster.
    fn whole(v: &'a [T], w: usize, h: usize) -> Self {
        Self { v, b: [0, 0, w, h] }
    }

    fn width(&self) -> usize {
        self.b[2] - self.b[0]
    }

    /// The part of the pixels `[x0, y0, x1, y1)` in the box (empty: none).
    fn part(&self, r: [usize; 4]) -> [usize; 4] {
        let [x0, y0, x1, y1] = self.b;
        [r[0].max(x0), r[1].max(y0), r[2].min(x1), r[3].min(y1)]
    }

    /// The values of the pixels `xs` of row `y`, all of them in the box.
    #[inline]
    fn slice(&self, y: usize, xs: std::ops::Range<usize>) -> &'a [T] {
        let at = (y - self.b[1]) * self.width();
        &self.v[at + xs.start - self.b[0]..at + xs.end - self.b[0]]
    }

    /// The value of pixel `(x, y)` (the default outside the box).
    #[inline]
    fn at(&self, x: usize, y: usize) -> T {
        let [x0, y0, x1, y1] = self.b;
        if x >= x0 && y >= y0 && x < x1 && y < y1 {
            self.v[(y - y0) * (x1 - x0) + x - x0]
        } else {
            T::default()
        }
    }
}

/// The union of two boxes `[x0, y0, x1, y1)` (an empty one adds nothing).
fn union(a: [usize; 4], b: [usize; 4]) -> [usize; 4] {
    let empty = |r: [usize; 4]| r[0] >= r[2] || r[1] >= r[3];
    match (empty(a), empty(b)) {
        (true, _) => b,
        (_, true) => a,
        _ => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
    }
}

/// A fusion source whose maps are those of another source after the re-filter. The maps are
/// computed once when it is made; colour comes from the other source.
#[allow(missing_debug_implementations)]
pub struct Refiltered<'a, S> {
    source: &'a S,
    dp: DepthParams,
    maps: Vec<Vec<CleanMap>>,
    pub counts: RefilterCounts,
    pub time: Duration,
}

impl<'a, S: FusionSource + Sync> Refiltered<'a, S>
where
    S::Error: Send,
{
    /// Reads every map of `source` and re-filters it against its neighbours.
    pub fn new(source: &'a S, params: &FusionParams, dp: &DepthParams) -> Result<Self, FuseError<S::Error>> {
        let start = Instant::now();
        let (layers, filled) = read(source, params.see_through)?;
        let probes: Vec<Probe> = layers.iter().map(Probe::of_layer).collect();
        let neighbours = neighbour_lists(&probes, params.refilter_neighbours as usize);
        let units: Vec<Unit> = (0..layers.len()).map(|k| (k, ALL)).collect();
        let times = RefilterTimes::default();
        let held: Vec<&Layer> = layers.iter().collect();
        let (out, mut counts) = refilter_some(source, &held, &units, &neighbours, &times, Pace::default())?;
        counts.filled = filled;
        counts.neighbours = neighbours.iter().map(|l| l.len() as u64).sum();
        let mut maps: Vec<Vec<CleanMap>> = (0..source.images()).map(|_| Vec::new()).collect();
        for (l, depth) in layers.iter().zip(out) {
            maps[l.image].push(CleanMap::of_region(l.whole, l.region, &depth, &l.normal, &l.seen));
        }
        Ok(Self { source, dp: *dp, maps, counts, time: start.elapsed() })
    }
}

/// The new depths of some layers, and their counts.
type Depths = (Vec<Vec<f32>>, RefilterCounts);

/// How much of the re-filter's transient work is held at once, so that its memory follows the
/// task's budget (plans/fv/jobs.md §4.3 "Memory bound"): the maps read (and made into layers)
/// at once, and the reference rasters of neighbour maps drawn at once on the CPU (a reference
/// with more neighbours than that has them drawn into bands of its rows). Scheduling only: the
/// maps do not depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pace {
    pub reads: usize,
    pub drawn: usize,
}

impl Default for Pace {
    /// A map read per thread; about two drawings waiting for each thread.
    fn default() -> Self {
        let threads = rayon::current_num_threads().max(1);
        Self { reads: threads, drawn: 2 * threads }
    }
}

/// Steps 4 to 6 for the units `units` (layers as indices into `layers`, each with a rectangle),
/// each with its neighbour list (indices into `layers`): the new depth of each over its layer's
/// raster (0 outside its rectangle), and the counts (the fill's and the neighbours' not among them).
/// Several maps at a time, so that about two drawings wait for each thread: the slowest drawing
/// of one map leaves no thread idle, and few drawn maps are held at once.
fn refilter_some<S: FusionSource>(
    source: &S,
    layers: &[&Layer],
    units: &[Unit],
    lists: &[Vec<usize>],
    times: &RefilterTimes,
    pace: Pace,
) -> Result<Depths, FuseError<S::Error>> {
    let mut counts = RefilterCounts::default();
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(units.len());
    let longest = lists.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let wave = (pace.drawn / longest).max(1);
    // Where a whole list does not fit the drawings held at once, one map at a time in bands of
    // the share of its rows that does (at least one).
    let band = |k: usize| {
        let h = layers[k].height();
        if pace.drawn >= longest { h } else { (h * pace.drawn / longest).saturating_sub(2).max(1) }
    };
    for (us, lists) in units.chunks(wave).zip(lists.chunks(wave)) {
        if source.cancelled() {
            return Err(FuseError::Fusion(crate::FusionError::Cancelled));
        }
        let done: Vec<_> = us
            .par_iter()
            .zip(lists)
            .map(|((k, rect), list)| refilter_one(layers, *k, list, rect.clone(), band(*k), times))
            .collect();
        for (depth, c) in done {
            counts.add(&c);
            out.push(depth);
        }
    }
    Ok((out, counts))
}

/// What the choice of neighbours (step 1) reads of one map: its view, its physical image, and
/// its pixels with a depth after the fill on the grid of every [`GRID`]-th pixel, as points of
/// its view frame.
#[derive(Clone, Debug)]
pub struct Probe {
    pub image: usize,
    pub view: DepthView,
    /// The rectangle of the pixels with a depth after the fill ([`depth_window`]): what the
    /// re-filter holds of the map where it only draws it into others.
    pub window: Window,
    /// A rectangle that holds what the re-filter holds of the map where it filters it
    /// ([`Cut::Own`]): the window, a pixel around it, and where the coarser levels can give
    /// what the image saw.
    pub own: Window,
    /// The depth range of each block of its raster: what a tile of a map reads of it
    /// ([`parts`]).
    pub blocks: parts::DepthBlocks,
    points: Vec<Vector3<f64>>,
}

impl Probe {
    /// What [`parts::row_parts`] knows of the map.
    pub fn geometry(&self) -> parts::Geometry<'_> {
        parts::Geometry { view: &self.view, window: self.window, blocks: &self.blocks }
    }
}

impl Probe {
    /// The probe of a layer that holds every depth of its map (cut to its own window or whole).
    fn of_layer(l: &Layer) -> Self {
        let [x0, y0, w, h] = l.region.map(|v| v as usize);
        let depth = Boxed { v: &l.depth, b: [x0, y0, x0 + w, y0 + h] };
        Self::of_fine(l.image, l.whole, depth, depth_extent_in(depth, [0, 0, l.whole.width, l.whole.height]))
    }

    /// The probe of a map's filled finest level `fine`, `coarser` its coarser levels.
    fn of_grids(image: usize, fine: &Grid, coarser: &[Grid]) -> Self {
        Self {
            own: Self::own_of(fine, coarser),
            ..Self::of_fine(image, fine.view, fine.depths(), fine.extent)
        }
    }

    /// [`Probe::own`] of a map's filled finest level `fine`, `coarser` its coarser levels.
    fn own_of(fine: &Grid, coarser: &[Grid]) -> Window {
        let (w, h) = (fine.view.width, fine.view.height);
        let mut near: Vec<[u32; 4]> = fine
            .extent
            .map(|[x0, y0, x1, y1]| [x0.saturating_sub(1), y0.saturating_sub(1), x1 + 1, y1 + 1])
            .into_iter()
            .collect();
        // A pixel of level k covers 2^k × 2^k pixels of the finest, its last column and row
        // the rest of them ([`seen`] clamps to them).
        for (k, g) in (1..).zip(coarser) {
            let (gw, gh) = (g.view.width, g.view.height);
            if let Some([x0, y0, x1, y1]) = g.extent {
                let x1 = if x1 + 1 >= gw { w.saturating_sub(1) } else { ((x1 + 1) << k) - 1 };
                let y1 = if y1 + 1 >= gh { h.saturating_sub(1) } else { ((y1 + 1) << k) - 1 };
                near.push([x0 << k, y0 << k, x1, y1]);
            }
        }
        near.into_iter()
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
            .map_or(Window { x0: 0, y0: 0, width: 1, height: 1 }, |[x0, y0, x1, y1]| {
                let (x1, y1) = (x1.min(w.saturating_sub(1)), y1.min(h.saturating_sub(1)));
                Window { x0, y0, width: x1.saturating_sub(x0) + 1, height: y1.saturating_sub(y0) + 1 }
            })
    }

    /// The probe of a map's filled finest level `depth`, `extent` its [`depth_extent`].
    fn of_fine(image: usize, view: DepthView, depth: Boxed<'_, f32>, extent: Option<[u32; 4]>) -> Self {
        let mut points = Vec::new();
        // The pixels of the grid of every GRID-th pixel in the box, which holds every depth.
        let [x0, y0, x1, y1] = depth.b;
        let (x0, y0) = (x0.next_multiple_of(GRID), y0.next_multiple_of(GRID));
        for y in (y0..y1).step_by(GRID) {
            let row = depth.slice(y, x0.min(x1)..x1);
            for (k, d) in row.iter().step_by(GRID).enumerate() {
                let (x, d) = (x0 + k * GRID, *d);
                if d > 0.0 {
                    points.push(view.point(x as f64, y as f64, f64::from(d)));
                }
            }
        }
        let window = window_of(extent);
        let blocks = parts::DepthBlocks::of(&view, depth);
        Self { image, view, window, own: window, blocks, points }
    }
}

/// A rectangle of a raster: its first column and row, its width and height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub x0: u32,
    pub y0: u32,
    pub width: u32,
    pub height: u32,
}

impl Window {
    pub fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    /// The pixels of both; None where they do not meet.
    pub fn meet(&self, other: &Window) -> Option<Window> {
        let (x0, y0) = (self.x0.max(other.x0), self.y0.max(other.y0));
        let x1 = (self.x0 + self.width).min(other.x0 + other.width);
        let y1 = (self.y0 + self.height).min(other.y0 + other.height);
        (x0 < x1 && y0 < y1).then(|| Window { x0, y0, width: x1 - x0, height: y1 - y0 })
    }

    /// The smallest window that holds both.
    pub fn join(&self, other: &Window) -> Window {
        let (x0, y0) = (self.x0.min(other.x0), self.y0.min(other.y0));
        let x1 = (self.x0 + self.width).max(other.x0 + other.width);
        let y1 = (self.y0 + self.height).max(other.y0 + other.height);
        Window { x0, y0, width: x1 - x0, height: y1 - y0 }
    }

    /// The part `[x0, y0, x1, y1)` of the window inside the pixels `[x0, x1) × [y0, y1)` of the
    /// view (`within`); where they do not meet, the window's one pixel nearest `within`.
    pub fn part_within(&self, within: [u32; 4]) -> [u32; 4] {
        let (wx1, wy1) = (self.x0 + self.width, self.y0 + self.height);
        let x0 = within[0].clamp(self.x0, wx1 - 1);
        let y0 = within[1].clamp(self.y0, wy1 - 1);
        let x1 = within[2].min(wx1).max(x0 + 1);
        let y1 = within[3].min(wy1).max(y0 + 1);
        [x0, y0, x1, y1]
    }
}

/// The smallest rectangle of a `w` × `h` raster that holds every pixel with a depth; one pixel
/// at the corner where none has one.
pub fn depth_window(w: u32, h: u32, depth: &[f32]) -> Window {
    window_of(depth_extent(w, h, depth))
}

/// The window of a [`depth_extent`]: [`depth_window`] of the depths it is the extent of.
fn window_of(extent: Option<[u32; 4]>) -> Window {
    match extent {
        Some([x0, y0, x1, y1]) => Window { x0, y0, width: x1 - x0 + 1, height: y1 - y0 + 1 },
        None => Window { x0: 0, y0: 0, width: 1, height: 1 },
    }
}

/// How much of its raster a layer keeps ([`layer`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The whole raster (the tests' measure of the others).
    #[cfg(test)]
    Whole,
    /// A layer whose depths are re-filtered: what the steps read of it, the window of its depths
    /// and a pixel around it (the normal of a pixel at its edge reads the drawings of its
    /// neighbours a pixel further), and the window of what it saw; the whole raster where it has
    /// neither.
    Own,
    /// A layer only drawn into others: the window of its depths, without its normals and fill
    /// marks (drawing and the conflict test read its depth, weight and facing triangles). The
    /// quads at the window's edges face nothing, as they did (a corner outside has no depth).
    Drawn,
    /// A layer only drawn into some rows of others: [`Cut::Drawn`] over a box of its raster within
    /// the window of its depths ([`parts`]: what those rows read of it, met with that window). Its
    /// weights and facing marks are those of the whole map; its grids need hold only the pixels
    /// of [`part_reads`].
    Part(Window),
}

/// The pixels of `win` of a raster, row by row, from its values over a box of it.
fn cut<T: Copy + Default>(v: Boxed<'_, T>, win: &Window) -> Vec<T> {
    let (x0, x1) = (win.x0 as usize, (win.x0 + win.width) as usize);
    let [a, by0, b, by1] = v.part([x0, 0, x1, usize::MAX]);
    let mut out = Vec::with_capacity(win.pixels() as usize);
    for y in win.y0 as usize..(win.y0 + win.height) as usize {
        if y < by0 || y >= by1 || a >= b {
            out.resize(out.len() + (x1 - x0), T::default());
            continue;
        }
        out.resize(out.len() + (a - x0), T::default());
        out.extend_from_slice(v.slice(y, a..b));
        out.resize(out.len() + (x1 - b), T::default());
    }
    out
}

/// The maps of a source in the layer order of the re-filter (each image's non-empty views, by
/// view id, in image order): their probes. At most `reads` images are read at once.
pub fn probes<S: FusionSource + Sync>(source: &S, reads: usize) -> Result<Vec<Probe>, FuseError<S::Error>>
where
    S::Error: Send,
{
    let images: Vec<usize> = (0..source.images()).collect();
    let reading = Reading::start();
    let (done, cancelled) = in_flight(
        &images,
        reads,
        || source.cancelled(),
        |i| {
            source.grids(i, false).map(|views| {
                views
                    .into_iter()
                    .filter(|m| !m.is_empty())
                    .map(|m| {
                        let (fine, coarser, _) = filled_levels(m);
                        Probe::of_grids(i, &fine, &coarser)
                    })
                    .collect::<Vec<_>>()
            })
        },
    );
    drop(reading);
    let mut out = Vec::new();
    for result in done.into_iter().map_while(|r| r) {
        out.extend(result.map_err(FuseError::Source)?);
    }
    if cancelled {
        return Err(FuseError::Fusion(crate::FusionError::Cancelled));
    }
    Ok(out)
}

/// The maps of some layers after the re-filter, with the counts of their pixels (the fill's
/// included).
#[derive(Clone, Debug)]
pub struct Refilter {
    /// The maps of the layers asked for, in their order.
    pub maps: Vec<CleanMap>,
    pub counts: RefilterCounts,
    /// The thread time of each part.
    pub times: RefilterTimes,
}

/// The thread time of each part of the re-filter (summed over the threads, so a part's share of
/// the work shows; not a wall time): the reading of the maps from the source, the layers made
/// from them (step 0 and 2, the facing marks), the drawings (step 3), the pixels (steps 4 to 6).
/// With them, the pixels of the parts that the rounds held: those a round kept of the layer the
/// round before made ([`round_layers`]), and those it read and made.
#[derive(Debug, Default)]
pub struct RefilterTimes {
    pub read_ns: AtomicU64,
    pub layer_ns: AtomicU64,
    pub draw_ns: AtomicU64,
    pub pixel_ns: AtomicU64,
    pub parts_kept: AtomicU64,
    pub parts_made: AtomicU64,
}

impl Clone for RefilterTimes {
    fn clone(&self) -> Self {
        let c = |a: &AtomicU64| AtomicU64::new(a.load(Ordering::Relaxed));
        Self {
            read_ns: c(&self.read_ns),
            layer_ns: c(&self.layer_ns),
            draw_ns: c(&self.draw_ns),
            pixel_ns: c(&self.pixel_ns),
            parts_kept: c(&self.parts_kept),
            parts_made: c(&self.parts_made),
        }
    }
}

impl RefilterTimes {
    fn add(slot: &AtomicU64, since: Instant) {
        slot.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Milliseconds of each part: read, layer, draw, pixel.
    pub fn ms(&self) -> [u64; 4] {
        [&self.read_ns, &self.layer_ns, &self.draw_ns, &self.pixel_ns]
            .map(|a| a.load(Ordering::Relaxed) / 1_000_000)
    }

    /// The pixels of the parts kept from the round before, and read and made.
    pub fn parts(&self) -> [u64; 2] {
        [&self.parts_kept, &self.parts_made].map(|a| a.load(Ordering::Relaxed))
    }
}

/// One round of a re-filter task ([`refilter_layers`]): the units it decides (each a layer of
/// the task, as its index in `wanted`, with rows of its whole raster: `0..usize::MAX` all), and
/// each other layer it reads (an index into the layer order, ascending) with what it holds of it:
/// a box of its raster ([`Cut::Part`]: what the units' rectangles read of it, [`parts`]), or
/// None: the window of its depths ([`Cut::Drawn`]). The task's own layers are held whole through
/// every round; a neighbour of a unit that the round does not hold is one it reads nothing of.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Round {
    pub units: Vec<Unit>,
    pub parts: Vec<(usize, Option<Window>)>,
}

impl Round {
    /// One round of every layer `wanted` whole, with each other layer of their lists `lists`
    /// held as the window of its depths.
    pub fn whole(wanted: &[usize], lists: &[Vec<usize>]) -> Self {
        let mut others: Vec<usize> =
            lists.iter().flatten().copied().filter(|l| wanted.binary_search(l).is_err()).collect();
        others.sort_unstable();
        others.dedup();
        Self {
            units: (0..wanted.len()).map(|w| (w, ALL)).collect(),
            parts: others.into_iter().map(|l| (l, None)).collect(),
        }
    }
}

/// The re-filter of the layers `wanted` (indices into the layer order of [`probes`], ascending,
/// with `images` the physical image of each layer of that order) against their neighbour lists
/// `lists` (from [`neighbour_lists`]), in `rounds` (each layer's rows decided once in all, its
/// neighbours held in each round that decides some of them): every layer is computed from the
/// input maps alone, so the maps are those that [`Refiltered`] gives for these layers, whatever
/// the rounds. It reads only the images of these layers and of the layers of each round, holds
/// these layers through the rounds, and the layers of one round at a time. `see`: also what each
/// image sees, for the see-through vote.
pub fn refilter_layers<S: FusionSource + Sync>(
    source: &S,
    see: bool,
    images: &[usize],
    (wanted, lists): (&[usize], &[Vec<usize>]),
    rounds: &[Round],
    pace: Pace,
) -> Result<Refilter, FuseError<S::Error>>
where
    S::Error: Send,
{
    refilter_layers_with(
        source,
        see,
        images,
        (wanted, lists),
        rounds,
        pace.reads,
        |layers, units, lists, times| refilter_some(source, layers, units, lists, times, pace),
    )
}

/// [`refilter_layers`] with steps 3 to 6 on the GPU within `budget` device bytes ([`gpu`]);
/// where the device cannot hold a map with its neighbours, the CPU kernel. `device` gives the
/// device (a lease of it) once the layers of a round are read and made, and the lease ends with
/// the round: the reads and layers of a round run without the device, beside another task's
/// passes (plans/speed.md §S3 "Who holds the GPU when").
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub fn refilter_layers_gpu<S, L>(
    source: &S,
    see: bool,
    images: &[usize],
    (wanted, lists): (&[usize], &[Vec<usize>]),
    rounds: &[Round],
    pace: Pace,
    device: impl Fn() -> Result<L, S::Error>,
    budget: u64,
    pass_items: u64,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<Refilter, crate::gpu::GpuFuseError<S::Error>>
where
    S: FusionSource + Sync,
    S::Error: Send,
    L: std::ops::Deref<Target = parallaxcraft_gpu::runner::Runner>,
{
    use crate::gpu::GpuFuseError;
    let failed: std::cell::Cell<Option<parallaxcraft_gpu::GpuError>> = std::cell::Cell::new(None);
    let result = refilter_layers_with(
        source,
        see,
        images,
        (wanted, lists),
        rounds,
        pace.reads,
        |layers, units, lists, times| {
            let runner = device().map_err(FuseError::Source)?;
            let t = Instant::now();
            let done = gpu::refilter(&runner, layers, units, lists, budget, pass_items, cancel);
            // The device goes before the CPU kernel of a batch past it.
            drop(runner);
            match done {
                Ok(done) => {
                    RefilterTimes::add(&times.pixel_ns, t);
                    Ok(done)
                }
                Err(parallaxcraft_gpu::GpuError::TooLarge(_)) => {
                    refilter_some(source, layers, units, lists, times, pace)
                }
                Err(e) => {
                    failed.set(Some(e));
                    Err(FuseError::Fusion(crate::FusionError::Cancelled))
                }
            }
        },
    );
    let failed = failed.into_inner();
    match (result, failed) {
        (_, Some(e)) => Err(GpuFuseError::Gpu(e)),
        (Ok(r), None) => Ok(r),
        (Err(e), None) => Err(GpuFuseError::Fuse(e)),
    }
}

/// The layers `cuts` (indices into the layer order, ascending, each with its cut), read and
/// made, at most `reads` images at once, `images` the physical image of each layer of the order:
/// each with the pixels the fill gave a depth. `normals`: the images whose normals are read.
fn read_layers<S: FusionSource + Sync>(
    source: &S,
    see: bool,
    images: &[usize],
    cuts: &[(usize, Cut)],
    normals: impl Fn(usize) -> bool + Sync,
    (reads, times): (usize, &RefilterTimes),
) -> Result<Vec<(Layer, u64)>, FuseError<S::Error>>
where
    S::Error: Send,
{
    let input = |e: String| FuseError::Fusion(crate::FusionError::Input(e));
    if cuts.last().is_some_and(|(l, _)| *l >= images.len()) {
        return Err(input("a layer past the layer order".into()));
    }
    let mut read_images: Vec<usize> = cuts.iter().map(|(l, _)| images[*l]).collect();
    read_images.dedup();
    let cut_of = |l: usize| cuts.binary_search_by_key(&l, |(c, _)| *c).ok().map(|k| cuts[k].1);
    let one = |i: usize| image_layers(source, see, images, i, &cut_of, normals(i), times);
    let reading = Reading::start();
    let (done, cancelled) = in_flight(&read_images, reads, || source.cancelled(), one);
    drop(reading);
    let mut layers: Vec<(Layer, u64)> = Vec::with_capacity(cuts.len());
    for result in done.into_iter().map_while(|r| r) {
        for (at, made) in result.map_err(FuseError::Source)? {
            if cuts.get(layers.len()).map(|c| c.0) != Some(at) {
                return Err(input(format!("image {} has other maps than its layers", made.0.image)));
            }
            layers.push(made);
        }
    }
    if cancelled {
        return Err(FuseError::Fusion(crate::FusionError::Cancelled));
    }
    if layers.len() != cuts.len() {
        return Err(input("an image has fewer maps than its layers".into()));
    }
    Ok(layers)
}

/// A layer made from its map, and the pixels the fill gave a depth.
type Made = (Layer, u64);

/// The layers of image `i` that `cut_of` gives a cut (by their index in the layer order, of which
/// `images` gives each layer's image), read and made, each with the pixels the fill gave a depth:
/// a layer held as a part reads only what it reads of the map (pxc-a0nl). `normals`: whether the
/// image's normals are read.
fn image_layers<S: FusionSource>(
    source: &S,
    see: bool,
    images: &[usize],
    i: usize,
    cut_of: &dyn Fn(usize) -> Option<Cut>,
    normals: bool,
    times: &RefilterTimes,
) -> Result<Vec<(usize, Made)>, S::Error> {
    // The first layer of the image in the layer order, and the part of each of its layers that a
    // round holds as a part, by its view.
    let first = images.partition_point(|m| *m < i);
    let n = images[first..].iter().take_while(|m| **m == i).count();
    let parts: Vec<Option<Window>> = (first..first + n)
        .map(|l| match cut_of(l) {
            Some(Cut::Part(part)) => Some(part),
            _ => None,
        })
        .collect();
    let t = Instant::now();
    let grids = if parts.iter().any(Option::is_some) {
        // The parts are by layer, the grids by view: a source that gives an empty view (no layer
        // of it) is read again whole.
        source.grids_within(i, normals, &parts).and_then(|views| {
            if views.iter().any(Vec::is_empty) { source.grids(i, normals) } else { Ok(views) }
        })
    } else {
        source.grids(i, normals)
    };
    RefilterTimes::add(&times.read_ns, t);
    let t = Instant::now();
    let made = grids?
        .into_iter()
        .filter(|m| !m.is_empty())
        .enumerate()
        .filter_map(|(k, m)| {
            let cut = cut_of(first + k)?;
            if let Cut::Part(part) = cut {
                times.parts_made.fetch_add(part.pixels(), Ordering::Relaxed);
            }
            Some((first + k, layer(m, i, see && cut == Cut::Own, cut)))
        })
        .collect();
    RefilterTimes::add(&times.layer_ns, t);
    Ok(made)
}

/// A layer a round holds that is not one of the task's own: its index in the layer order, its
/// cut ([`Cut::Drawn`] or [`Cut::Part`]) and the layer.
type Held = (usize, Cut, Layer);

/// The pixels a layer's arrays cover.
fn region_window(l: &Layer) -> Window {
    let [x0, y0, width, height] = l.region;
    Window { x0, y0, width, height }
}

/// The bands of the part `new` of a raster `size` (width, height) outside the part `old`: the rows
/// above and below `old`, as wide as `new`, and the columns left and right of it in its rows. None
/// where they do not meet, or where the bands read about as much of the map as `new` does (each
/// read reaches [`weight_reach`] past its part, [`part_reads`]); none where `old` holds `new`.
fn bands_outside(new: &Window, old: &Window, (w, h): (u32, u32)) -> Option<Vec<Window>> {
    let meet = new.meet(old)?;
    let (nx1, ny1) = (new.x0 + new.width, new.y0 + new.height);
    let (mx1, my1) = (meet.x0 + meet.width, meet.y0 + meet.height);
    let mut bands = Vec::with_capacity(4);
    if meet.y0 > new.y0 {
        bands.push(Window { x0: new.x0, y0: new.y0, width: new.width, height: meet.y0 - new.y0 });
    }
    if my1 < ny1 {
        bands.push(Window { x0: new.x0, y0: my1, width: new.width, height: ny1 - my1 });
    }
    if meet.x0 > new.x0 {
        bands.push(Window { x0: new.x0, y0: meet.y0, width: meet.x0 - new.x0, height: meet.height });
    }
    if mx1 < nx1 {
        bands.push(Window { x0: mx1, y0: meet.y0, width: nx1 - mx1, height: meet.height });
    }
    let far = u32::try_from(weight_reach(w as usize)).unwrap_or(u32::MAX);
    // The pixels of the finest level that a part's read holds (the coarser levels hold a quarter
    // of the level before).
    let reads = |p: &Window| {
        let (x0, y0) = (p.x0.saturating_sub(far), p.y0.saturating_sub(far));
        let x1 = p.x0.saturating_add(p.width).saturating_add(far).min(w);
        let y1 = p.y0.saturating_add(p.height).saturating_add(far).min(h);
        u64::from(x1.saturating_sub(x0)) * u64::from(y1.saturating_sub(y0))
    };
    // A band read decodes its tiles again and opens the map again: only where the bands read
    // at most three quarters of what the whole part reads.
    (4 * bands.iter().map(reads).sum::<u64>() <= 3 * reads(new)).then_some(bands)
}

/// The layer over `region` from `from` (the layer of the round before first, then the layers of
/// the bands): each pixel of `region` from the first of them that covers it. Every pixel of a
/// layer cut to a part is that of the whole map's layer ([`Cut::Part`]), so where they cover it the
/// layer is the one made over `region`.
fn stitched(from: &[&Layer], region: Window) -> Layer {
    let n = region.pixels() as usize;
    let (mut depth, mut code, mut facing) = (vec![0f32; n], vec![0; n], vec![0u8; n]);
    let mut done: Vec<Window> = Vec::with_capacity(from.len());
    for src in from {
        let sw = region_window(src);
        let Some(m) = sw.meet(&region) else { continue };
        if done.iter().any(|d| d.meet(&m) == Some(m)) {
            continue;
        }
        done.push(m);
        copy_rows(src, &mut (&mut depth, &mut code, &mut facing), region);
    }
    let first = from[0];
    Layer {
        whole: first.whole,
        region: [region.x0, region.y0, region.width, region.height],
        slot: [region.width, region.height],
        image: first.image,
        depth,
        code,
        weights: Arc::clone(&first.weights),
        normal: Vec::new(),
        filled: Vec::new(),
        facing,
        seen: Vec::new(),
    }
}

/// The arrays a part keeps of a layer: depth, weight code, facing marks.
type PartArrays<'a> = (&'a mut Vec<f32>, &'a mut Vec<WeightCode>, &'a mut Vec<u8>);

/// The pixels of `src` within `region` copied into the arrays over `region`.
fn copy_rows(src: &Layer, (depth, code, facing): &mut PartArrays<'_>, region: Window) {
    let sw = region_window(src);
    let Some(m) = sw.meet(&region) else { return };
    let (len, sx, dx) = (m.width as usize, (m.x0 - sw.x0) as usize, (m.x0 - region.x0) as usize);
    for y in m.y0..m.y0 + m.height {
        let s = (y - sw.y0) as usize * sw.width as usize + sx;
        let d = (y - region.y0) as usize * region.width as usize + dx;
        depth[d..d + len].copy_from_slice(&src.depth[s..s + len]);
        code[d..d + len].copy_from_slice(&src.code[s..s + len]);
        facing[d..d + len].copy_from_slice(&src.facing[s..s + len]);
    }
}

/// The order in which the rows of the pixels of both `from` and `to` move within one buffer, from
/// the rows of `from` to those of `to`, so that no row is written over before it moves: the rows
/// that move up the buffer, from the last, then those that move down, from the first. A row moves
/// at most its width and lies within both, so a row moved up lands past every row below it that is
/// still to move, and a row moved down before every row above it. Where `to` is narrower than
/// `from` and rows move both ways, a row moved one way can land on one still to move the other:
/// None. None also where they do not meet.
fn row_order(from: &Window, to: &Window) -> Option<Vec<u32>> {
    let m = from.meet(to)?;
    let at = |w: &Window, y: u32| i64::from(y - w.y0) * i64::from(w.width) + i64::from(m.x0 - w.x0);
    let (up, down): (Vec<u32>, Vec<u32>) = (m.y0..m.y0 + m.height).partition(|y| at(to, *y) > at(from, *y));
    if !up.is_empty() && !down.is_empty() && to.width < from.width {
        return None;
    }
    Some(up.into_iter().rev().chain(down).collect())
}

/// The pixels of `v` over `from` moved to their places over `to`, in `order` ([`row_order`]): `v`
/// holds `to` after, the pixels outside `from` anything.
fn reframe<T: Copy + Default>(v: &mut Vec<T>, (from, to): (&Window, &Window), order: &[u32]) {
    let n = to.pixels() as usize;
    if v.len() < n {
        v.resize(n, T::default());
    }
    if let Some(m) = from.meet(to) {
        let at = |w: &Window, y: u32| (y - w.y0) as usize * w.width as usize + (m.x0 - w.x0) as usize;
        let len = m.width as usize;
        for y in order {
            let s = at(from, *y);
            v.copy_within(s..s + len, at(to, *y));
        }
    }
    v.truncate(n);
    // A part that shrinks gives back what it no longer holds.
    if v.capacity() - n > n / 4 {
        v.shrink_to_fit();
    }
}

/// The layer over `region` from `before` (the layer of the round before) and `bands` (layers that
/// hold the pixels of `region` outside it, [`bands_outside`]), as [`stitched`] makes it, in the
/// arrays of `before` where its pixels can move within them ([`row_order`]): a round that holds
/// its parts again allocates no new arrays for them, so the memory of the layers of the round
/// before is the memory of the next, not a heap of freed arrays below the new ones (which the
/// allocator keeps: on gopro-415 a task's peak grew by about 0.65 GiB a round).
fn restitched(mut before: Layer, bands: &[Layer], region: Window) -> Layer {
    let from = region_window(&before);
    let Some(order) = row_order(&from, &region) else {
        return stitched(&std::iter::once(&before).chain(bands).collect::<Vec<_>>(), region);
    };
    reframe(&mut before.depth, (&from, &region), &order);
    reframe(&mut before.code, (&from, &region), &order);
    reframe(&mut before.facing, (&from, &region), &order);
    for band in bands {
        copy_rows(band, &mut (&mut before.depth, &mut before.code, &mut before.facing), region);
    }
    before.region = [region.x0, region.y0, region.width, region.height];
    before.slot = [region.width, region.height];
    before
}

/// The layers `cuts` of a round ([`read_layers`] without normals or what an image sees), from
/// those the round before held (`held`) where they serve (pxc-i5zu): a layer held again whole
/// ([`Cut::Drawn`]) is the same layer; a layer of an image of one view held again as a part keeps
/// what the round before made of it within its new part, and reads and makes only the bands of the
/// new part outside the old ([`bands_outside`]). Every pixel of a layer cut to a part is one of the
/// whole map's layer, so the layer is the one read and made over the part. The layers held before
/// and not again go first, then the layers held again are made, each giving back the one before as
/// it is made, then the others: the round holds the layers of either round and those in flight.
fn round_layers<S: FusionSource + Sync>(
    source: &S,
    images: &[usize],
    cuts: &[(usize, Cut)],
    held: Vec<Held>,
    (reads, times): (usize, &RefilterTimes),
) -> Result<Vec<Held>, FuseError<S::Error>>
where
    S::Error: Send,
{
    let input = |e: String| FuseError::Fusion(crate::FusionError::Input(e));
    if cuts.last().is_some_and(|(l, _)| *l >= images.len()) {
        return Err(input("a layer past the layer order".into()));
    }
    let cut_of = |l: usize| cuts.binary_search_by_key(&l, |(c, _)| *c).ok().map(|k| cuts[k].1);
    // Whether the layer's image has no other layer in the order.
    let alone = |l: usize| {
        (l == 0 || images[l - 1] != images[l]) && images.get(l + 1).is_none_or(|i| *i != images[l])
    };
    // The layers held again: each with its new region, the layer before and the bands to read.
    type Again = (usize, Window, Mutex<Option<Layer>>, Vec<Window>);
    let mut again: Vec<(i64, Again)> = Vec::new();
    for (l, was, layer) in held {
        let old = region_window(&layer);
        let size = (layer.whole.width, layer.whole.height);
        let kept = match cut_of(l) {
            Some(Cut::Drawn) if was == Cut::Drawn => Some((old, Vec::new())),
            Some(Cut::Part(new)) if alone(l) => bands_outside(&new, &old, size).map(|b| (new, b)),
            _ => None,
        };
        if let Some((region, bands)) = kept {
            let grows = region.pixels() as i64 - old.pixels() as i64;
            again.push((grows, (l, region, Mutex::new(Some(layer)), bands)));
        }
    }
    // The layers that shrink first: the layers held then never pass those of either round.
    again.sort_by_key(|(grows, _)| *grows);
    let again: Vec<Again> = again.into_iter().map(|(_, a)| a).collect();
    let again_of = |l: usize| again.iter().any(|(a, ..)| *a == l);
    let mut read_images: Vec<usize> =
        cuts.iter().filter(|(l, _)| !again_of(*l)).map(|(l, _)| images[*l]).collect();
    read_images.dedup();
    // The jobs: the layers held again (by their place in `again`), then the images read.
    let jobs: Vec<usize> = (0..again.len() + read_images.len()).collect();
    let one = |k: usize| -> Result<Vec<(usize, Layer)>, S::Error> {
        let Some((l, region, before, bands)) = again.get(k) else {
            let i = read_images[k - again.len()];
            let cut = |l: usize| cut_of(l).filter(|_| !again_of(l));
            return Ok(image_layers(source, false, images, i, &cut, false, times)?
                .into_iter()
                .map(|(l, (layer, _))| (l, layer))
                .collect());
        };
        let Some(before) = before.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return Ok(Vec::new());
        };
        if bands.is_empty() && region_window(&before) == *region {
            times.parts_kept.fetch_add(region.pixels(), Ordering::Relaxed);
            return Ok(vec![(*l, before)]);
        }
        let i = images[*l];
        let mut from = Vec::with_capacity(bands.len());
        for band in bands {
            let t = Instant::now();
            let views = source.grids_within(i, false, &[Some(*band)]).and_then(|views| {
                if views.iter().any(Vec::is_empty) { source.grids(i, false) } else { Ok(views) }
            })?;
            RefilterTimes::add(&times.read_ns, t);
            let t = Instant::now();
            // The image's one view with a depth: the layer.
            let Some(m) = views.into_iter().find(|m| !m.is_empty()) else { return Ok(Vec::new()) };
            from.push(layer(m, i, false, Cut::Part(*band)).0);
            times.parts_made.fetch_add(band.pixels(), Ordering::Relaxed);
            RefilterTimes::add(&times.layer_ns, t);
        }
        let t = Instant::now();
        let kept = region_window(&before).meet(region).map_or(0, |m| m.pixels());
        times.parts_kept.fetch_add(kept, Ordering::Relaxed);
        let made = restitched(before, &from, *region);
        drop(from);
        RefilterTimes::add(&times.layer_ns, t);
        Ok(vec![(*l, made)])
    };
    let reading = Reading::start();
    let (done, cancelled) = in_flight(&jobs, reads, || source.cancelled(), one);
    drop(reading);
    let mut layers: Vec<(usize, Layer)> = Vec::with_capacity(cuts.len());
    for result in done.into_iter().map_while(|r| r) {
        layers.extend(result.map_err(FuseError::Source)?);
    }
    if cancelled {
        return Err(FuseError::Fusion(crate::FusionError::Cancelled));
    }
    layers.sort_unstable_by_key(|(l, _)| *l);
    if layers.len() != cuts.len() || layers.iter().zip(cuts).any(|((l, _), (c, _))| l != c) {
        return Err(input("an image has other maps than its layers".into()));
    }
    Ok(layers.into_iter().zip(cuts).map(|((l, layer), (_, cut))| (l, *cut, layer)).collect())
}

/// The reading of the layers, then `compute` (steps 3 to 6) on the units of each round.
fn refilter_layers_with<S: FusionSource + Sync>(
    source: &S,
    see: bool,
    images: &[usize],
    (wanted, lists): (&[usize], &[Vec<usize>]),
    rounds: &[Round],
    reads: usize,
    mut compute: impl FnMut(
        &[&Layer],
        &[Unit],
        &[Vec<usize>],
        &RefilterTimes,
    ) -> Result<Depths, FuseError<S::Error>>,
) -> Result<Refilter, FuseError<S::Error>>
where
    S::Error: Send,
{
    let input = |e: String| FuseError::Fusion(crate::FusionError::Input(e));
    if wanted.len() != lists.len() || !wanted.is_sorted_by(|a, b| a < b) {
        return Err(input("the layers asked for and their neighbour lists do not match".into()));
    }
    let times = RefilterTimes::default();
    // The task's own layers, held through the rounds; only theirs keep their normals.
    let cuts: Vec<(usize, Cut)> = wanted.iter().map(|l| (*l, Cut::Own)).collect();
    let with_normals = |i: usize| wanted.iter().any(|l| images[*l] == i);
    let own = tracing::info_span!("refilter.reads", maps = cuts.len())
        .in_scope(|| read_layers(source, see, images, &cuts, with_normals, (reads, &times)))?;
    let filled = own.iter().map(|(_, n)| n).sum();
    let own: Vec<Layer> = own.into_iter().map(|(l, _)| l).collect();
    let mut depths: Vec<Option<Vec<f32>>> = vec![None; wanted.len()];
    let mut counts = RefilterCounts::default();
    // The layers of the round before that are not the task's own.
    let mut held: Vec<Held> = Vec::new();
    for round in rounds {
        if round.units.iter().any(|(w, _)| *w >= wanted.len())
            || !round.parts.is_sorted_by(|a, b| a.0 < b.0)
            || round.parts.iter().any(|(l, _)| wanted.binary_search(l).is_ok())
        {
            return Err(input("a round's units or parts do not match the layers asked for".into()));
        }
        let cuts: Vec<(usize, Cut)> =
            round.parts.iter().map(|(l, part)| (*l, part.map_or(Cut::Drawn, Cut::Part))).collect();
        let before = std::mem::take(&mut held);
        held = tracing::info_span!("refilter.reads", maps = cuts.len())
            .in_scope(|| round_layers(source, images, &cuts, before, (reads, &times)))?;
        // The layers of the round: the task's own, then the parts, each found by its index. A
        // neighbour the round does not hold has nothing its units read ([`parts`]): it draws no
        // fragment into their rows and the conflict test reads none of its pixels, so it is left
        // out of their lists.
        let layers: Vec<&Layer> = own.iter().chain(held.iter().map(|(_, _, l)| l)).collect();
        let local = |l: usize| match wanted.binary_search(&l) {
            Ok(k) => Some(k),
            Err(_) => round.parts.binary_search_by_key(&l, |(p, _)| *p).ok().map(|k| wanted.len() + k),
        };
        // Each unit's rectangle of its cut raster.
        let units: Vec<Unit> = round
            .units
            .iter()
            .map(|(w, [rows, cols])| {
                let [x0, y0, cw, ch] = own[*w].region.map(|v| v as usize);
                let cut = |r: &std::ops::Range<usize>, o: usize, n: usize| {
                    r.start.saturating_sub(o).min(n)..r.end.saturating_sub(o).min(n)
                };
                (*w, [cut(rows, y0, ch), cut(cols, x0, cw)])
            })
            .collect();
        let unit_lists: Vec<Vec<usize>> =
            round.units.iter().map(|(w, _)| lists[*w].iter().filter_map(|l| local(*l)).collect()).collect();
        let (out, c) = compute(&layers, &units, &unit_lists, &times)?;
        counts.add(&c);
        // Each unit's rectangle into its layer's depths.
        for ((w, [rows, cols]), depth) in units.iter().zip(out) {
            let width = own[*w].width();
            match &mut depths[*w] {
                None => depths[*w] = Some(depth),
                Some(held) => {
                    for y in rows.clone() {
                        let at = y * width + cols.start..y * width + cols.end;
                        held[at.clone()].copy_from_slice(&depth[at]);
                    }
                }
            }
        }
    }
    counts.filled = filled;
    counts.neighbours = lists.iter().map(|l| l.len() as u64).sum();
    let maps = own
        .iter()
        .zip(depths)
        .map(|(l, depth)| {
            let depth = depth.unwrap_or_else(|| vec![0.0; l.pixels()]);
            CleanMap::of_region(l.whole, l.region, &depth, &l.normal, &l.seen)
        })
        .collect();
    Ok(Refilter { maps, counts, times })
}

/// `one` of each of `items`, at most `n` at once: each item done starts the next, so none waits
/// for the slowest of a wave (the work of an item is parallel in itself, and a thread waiting in
/// it may take another item, never more than one). The results in the order of the items; after a
/// failure, or once `cancelled` holds before an item starts, no item starts, so the results end
/// with the first failure or a gap (and true: cancelled).
fn in_flight<T: Send, E: Send>(
    items: &[usize],
    n: usize,
    cancelled: impl Fn() -> bool + Sync,
    one: impl Fn(usize) -> Result<T, E> + Sync,
) -> (Vec<Option<Result<T, E>>>, bool) {
    struct Feed<'a, T, E, C, O> {
        items: &'a [usize],
        done: Vec<Mutex<Option<Result<T, E>>>>,
        next: AtomicUsize,
        stop: AtomicBool,
        cancelled: AtomicBool,
        is_cancelled: C,
        one: O,
    }
    impl<T: Send, E: Send, C: Fn() -> bool + Sync, O: Fn(usize) -> Result<T, E> + Sync> Feed<'_, T, E, C, O> {
        fn start<'s>(&'s self, s: &rayon::Scope<'s>) {
            if self.stop.load(Ordering::Relaxed) {
                return;
            }
            let k = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = self.items.get(k) else { return };
            s.spawn(move |s| {
                if (self.is_cancelled)() {
                    self.cancelled.store(true, Ordering::Relaxed);
                    self.stop.store(true, Ordering::Relaxed);
                    return;
                }
                let made = (self.one)(*item);
                if made.is_err() {
                    self.stop.store(true, Ordering::Relaxed);
                }
                *self.done[k].lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
                self.start(s);
            });
        }
    }
    let feed = Feed {
        items,
        done: items.iter().map(|_| Mutex::new(None)).collect(),
        next: AtomicUsize::new(0),
        stop: AtomicBool::new(false),
        cancelled: AtomicBool::new(false),
        is_cancelled: cancelled,
        one,
    };
    rayon::scope(|s| {
        for _ in 0..n.max(1) {
            feed.start(s);
        }
    });
    let cancelled = feed.cancelled.load(Ordering::Relaxed);
    (feed.done.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect(), cancelled)
}

impl<S: FusionSource> FusionSource for Refiltered<'_, S> {
    type Error = S::Error;
    fn images(&self) -> usize {
        self.maps.len()
    }
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, S::Error> {
        Ok(self.maps[i].iter().map(|m| m.sample_map(&self.dp)).collect())
    }
    fn seen(&self, i: usize) -> Result<Option<Vec<Vec<f32>>>, S::Error> {
        Ok(self.maps[i].iter().map(|m| (!m.seen.is_empty()).then(|| m.seen_whole())).collect())
    }
    fn colour(&self, i: usize) -> Result<ColourImage, S::Error> {
        self.source.colour(i)
    }
    fn colour_frame(&self, i: usize) -> Result<Option<ColourFrame>, S::Error> {
        self.source.colour_frame(i)
    }
    fn colour_in(&self, i: usize, window: PhotoWindow) -> Result<ColourImage, S::Error> {
        self.source.colour_in(i, window)
    }
    fn colour_loads(&self) -> Option<usize> {
        self.source.colour_loads()
    }
    fn cancelled(&self) -> bool {
        self.source.cancelled()
    }
}

/// Every view of every image of the source, in image then view order, each over the window of
/// its depths with a pixel around ([`Cut::Own`]).
fn read<S: FusionSource + Sync>(source: &S, see: bool) -> Result<(Vec<Layer>, u64), FuseError<S::Error>>
where
    S::Error: Send,
{
    let images: Vec<usize> = (0..source.images()).collect();
    let reading = Reading::start();
    let (done, cancelled) = in_flight(
        &images,
        rayon::current_num_threads(),
        || source.cancelled(),
        |i| {
            source.grids(i, true).map(|views| {
                views
                    .into_iter()
                    .filter(|m| !m.is_empty())
                    // Cut as a task cuts the maps it re-filters: the same bytes (pxc-j87w).
                    .map(|m| layer(m, i, see, Cut::Own))
                    .collect::<Vec<_>>()
            })
        },
    );
    drop(reading);
    let (mut layers, mut filled) = (Vec::new(), 0);
    for result in done.into_iter().map_while(|r| r) {
        for (layer, n) in result.map_err(FuseError::Source)? {
            layers.push(layer);
            filled += n;
        }
    }
    if cancelled {
        return Err(FuseError::Fusion(crate::FusionError::Cancelled));
    }
    Ok((layers, filled))
}

/// A stored level over a box of its raster: camera z (0: none) and the normal code of each pixel
/// of the box (pixels outside it, as outside the map's window, have no depth): what the re-filter
/// reads of a map. The normals are not held where the re-filter does not read them
/// ([`FusionSource::grids`]).
#[derive(Clone, Debug)]
pub struct LevelGrid {
    pub view: DepthView,
    /// The pixels `[x0, y0, x1, y1)` of the raster that `depth` and `normal` cover, row by row. It
    /// holds the extent and a pixel around it (within the raster): what the steps read of the
    /// depths.
    area: [usize; 4],
    depth: Vec<f32>,
    /// Empty where `normals` is false.
    normal: Vec<[i16; 2]>,
    normals: bool,
    /// The [`depth_extent`] of `depth`, found once: the steps look for depths only there.
    extent: Option<[u32; 4]>,
}

type Grid = LevelGrid;

/// The box [`LevelGrid::of_raster`] wants of each stored level of a map, the finest first, `read`
/// the box of the tiles read of each (`[x0, y0, x1, y1)`, all 0: none) and `sizes` the size of
/// each: those tiles and a pixel around them, and where the fill from the next coarser level can
/// give a depth (step 0: that level's box at this level, whose pixels are half the size, with two
/// pixels to spare). A grid short of what the fill gives grows to it, so the boxes change no
/// result, only what is allocated.
pub fn grid_areas(read: &[[u32; 4]], sizes: &[(u32, u32)]) -> Vec<[u32; 4]> {
    let mut out = vec![[0u32; 4]; read.len()];
    let mut coarser = [0usize; 4];
    for l in (0..read.len().min(sizes.len())).rev() {
        let (w, h) = (sizes[l].0 as usize, sizes[l].1 as usize);
        let [x0, y0, x1, y1] = read[l].map(|v| v as usize);
        let mut area = if x0 < x1 && y0 < y1 {
            [x0.saturating_sub(1), y0.saturating_sub(1), x1 + 1, y1 + 1]
        } else {
            [0; 4]
        };
        let [cx0, cy0, cx1, cy1] = coarser;
        if cx0 < cx1 && cy0 < cy1 {
            area = union(
                area,
                [(2 * cx0).saturating_sub(2), (2 * cy0).saturating_sub(2), 2 * cx1 + 2, 2 * cy1 + 2],
            );
        }
        let area = [area[0].min(w), area[1].min(h), area[2].min(w), area[3].min(h)];
        out[l] = area.map(|v| v as u32);
        coarser = area;
    }
    out
}

/// The buffers of grids given back while the re-filter reads ([`Reading`]): the grids of a map
/// take those the grids of the maps done before gave back ([`grid_buffers`]), so its levels land
/// in memory already in use rather than in fresh pages, each faulted in (at many threads, in
/// heaps of their own that the allocator gives back between maps).
struct Pool {
    /// The readings under way.
    readings: usize,
    depth: Vec<Vec<f32>>,
    normal: Vec<Vec<[i16; 2]>>,
}

static POOL: Mutex<Pool> = Mutex::new(Pool { readings: 0, depth: Vec::new(), normal: Vec::new() });

/// The most buffers of each kind the pool keeps: more than the grids of the maps read at once.
const POOL_KEEP: usize = 64;

/// A reading of maps by the re-filter: while one is under way, grids dropped give their buffers to
/// the pool; when the last ends, the pool is emptied, so nothing is kept past the reads.
struct Reading;

impl Reading {
    fn start() -> Self {
        POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).readings += 1;
        Reading
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        let freed = {
            let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.readings -= 1;
            (pool.readings == 0).then(|| (std::mem::take(&mut pool.depth), std::mem::take(&mut pool.normal)))
        };
        drop(freed);
    }
}

/// Of the buffers `list`, the smallest that holds `n` values. Where none does, the largest is
/// let go (returned second, to be dropped outside the lock) and the grid takes a new one: so the
/// buffers kept are never more than the grids alive at once were.
fn best_fit<T>(list: &mut Vec<Vec<T>>, n: usize) -> (Option<Vec<T>>, Option<Vec<T>>) {
    let fits = list.iter().enumerate().filter(|(_, v)| v.capacity() >= n).min_by_key(|(_, v)| v.capacity());
    if let Some((k, _)) = fits {
        return (Some(list.swap_remove(k)), None);
    }
    let largest = list.iter().enumerate().max_by_key(|(_, v)| v.capacity()).map(|(k, _)| k);
    (None, largest.map(|k| list.swap_remove(k)))
}

/// Buffers for the grid of a level of `pixels` pixels ([`MapChunks::raster`]), with one for its
/// normals where `normals` asks for them: buffers given back while the re-filter reads where one
/// is large enough, else new ones with room for `room` values (`pixels` or more: the whole level,
/// so that the grids of the level read later fit in them; the pages never written take no memory).
/// Their contents are anything.
///
/// [`MapChunks::raster`]: parallaxcraft_artifact::depth::MapChunks::raster
pub fn grid_buffers(pixels: usize, room: usize, normals: bool) -> (Vec<f32>, Option<Vec<[i16; 2]>>) {
    let ((depth, normal), freed) = {
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (depth, freed_depth) = best_fit(&mut pool.depth, pixels);
        let (normal, freed_normal) = if normals { best_fit(&mut pool.normal, pixels) } else { (None, None) };
        ((depth, normal), (freed_depth, freed_normal))
    };
    drop(freed);
    let room = room.max(pixels);
    let depth = depth.unwrap_or_else(|| Vec::with_capacity(room));
    let normal = normals.then(|| normal.unwrap_or_else(|| Vec::with_capacity(room)));
    (depth, normal)
}

impl Drop for LevelGrid {
    /// Its buffers go to the pool while the re-filter reads.
    fn drop(&mut self) {
        let (depth, normal) = (std::mem::take(&mut self.depth), std::mem::take(&mut self.normal));
        let mut pool = POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if pool.readings == 0 {
            return;
        }
        if depth.capacity() > 0 && pool.depth.len() < POOL_KEEP {
            pool.depth.push(depth);
        }
        if normal.capacity() > 0 && pool.normal.len() < POOL_KEEP {
            pool.normal.push(normal);
        }
    }
}

impl LevelGrid {
    /// The grid of a stored level, `view` its view at that level, from its raster: the grid of
    /// its [`SampleMap`] without making it (the depth of a valid pixel, the code of its decoded
    /// normal), without normals where the raster has none. The raster's area must hold the tiles
    /// read and a pixel around them ([`grid_areas`]).
    pub fn of_raster(view: DepthView, raster: LevelRaster) -> Self {
        let LevelRaster { depth, normal, read, area, .. } = raster;
        let area = area.map(|v| v as usize);
        let extent = depth_extent_in(Boxed { v: &depth, b: area }, read);
        let normals = normal.is_some();
        let mut normal = normal.unwrap_or_default();
        if let Some([x0, y0, x1, y1]) = extent.map(|e| e.map(|v| v as usize))
            && normals
        {
            let aw = area[2] - area[0];
            let rows = (y0 - area[1]) * aw..(y1 + 1 - area[1]) * aw;
            let (x0, x1) = (x0 - area[0], x1 - area[0]);
            normal[rows.clone()].par_chunks_mut(aw).zip(depth[rows].par_chunks(aw)).for_each(|(n, d)| {
                for (n, d) in n[x0..=x1].iter_mut().zip(&d[x0..=x1]) {
                    if *d > 0.0 {
                        *n = canonical_normal(*n);
                    }
                }
            });
        }
        Self { view, area, depth, normal, normals, extent }
    }

    /// The grid of a level from its depths and normal codes over its whole raster.
    pub fn new(view: DepthView, depth: Vec<f32>, normal: Vec<[i16; 2]>) -> Self {
        let extent = depth_extent(view.width, view.height, &depth);
        let area = [0, 0, view.width as usize, view.height as usize];
        Self { view, area, depth, normals: !normal.is_empty(), normal, extent }
    }

    /// The grid of a sample map.
    pub fn of(m: &SampleMap) -> Self {
        let (w, h) = (m.view.width as usize, m.view.height as usize);
        let mut depth = vec![0f32; w * h];
        let mut normal = vec![[0i16; 2]; w * h];
        for y in 0..h {
            for x in 0..w {
                if let Some(i) = m.index(x as i64, y as i64)
                    && m.valid[i]
                {
                    depth[y * w + x] = m.points[i].z as f32;
                    let n = m.normals[i];
                    normal[y * w + x] = encode_normal([n.x, n.y, n.z]);
                }
            }
        }
        Self::new(m.view, depth, normal)
    }

    /// The depths over the grid's box.
    fn depths(&self) -> Boxed<'_, f32> {
        Boxed { v: &self.depth, b: self.area }
    }

    /// The pixels `[x0, y0, x1, y1)` of the raster added to the box (with their values of
    /// none): the depths and normals moved to the box of both.
    fn grow(&mut self, to: [usize; 4]) {
        let area = union(self.area, to);
        if area == self.area {
            return;
        }
        let aw = area[2] - area[0];
        let n = aw * (area[3] - area[1]);
        let [x0, y0, x1, y1] = self.area;
        let mut depth = vec![0f32; n];
        let mut normal = if self.normals { vec![[0i16; 2]; n] } else { Vec::new() };
        let ow = x1 - x0;
        for y in y0..y1 {
            let (from, to) = ((y - y0) * ow, (y - area[1]) * aw + x0 - area[0]);
            depth[to..to + ow].copy_from_slice(&self.depth[from..from + ow]);
            if self.normals {
                normal[to..to + ow].copy_from_slice(&self.normal[from..from + ow]);
            }
        }
        (self.area, self.depth, self.normal) = (area, depth, normal);
    }
}

/// The layer of a view from its stored levels, the finest first (step 0: the holes of each
/// level filled from the next coarser one, itself filled first), cut to what `cut_to` keeps of
/// its raster, and the pixels the fill gave a depth at the finest level. `see`: also what the image
/// sees ([`seen`]). The weights and facing marks are those of the whole raster: each is made
/// only over the window of the depths, outside which it is 0 ([`hole_weight`], [`facing`]).
fn layer(levels: Vec<LevelGrid>, image: usize, see: bool, cut_to: Cut) -> (Layer, u64) {
    let (fine, grids, filled_at) = filled_levels(levels);
    let (view, near, depth) = (fine.view, fine.extent, fine.depths());
    let (w, h) = (view.width as usize, view.height as usize);
    let seen = see.then(|| seen(&fine, &grids));
    let seen_holes = seen.as_ref().and_then(|s| s.extent);
    let whole = Window { x0: 0, y0: 0, width: view.width, height: view.height };
    // [`depth_window`] of the depths, without reading them again.
    let drawn = near.map_or(Window { x0: 0, y0: 0, width: 1, height: 1 }, |[x0, y0, x1, y1]| Window {
        x0,
        y0,
        width: x1 - x0 + 1,
        height: y1 - y0 + 1,
    });
    let win = match cut_to {
        #[cfg(test)]
        Cut::Whole => whole,
        Cut::Drawn => drawn,
        // Within the window of the depths of the whole map (the plan's parts are met with it), so
        // the window of the depths that a grid of [`part_reads`] holds does not cut it.
        Cut::Part(part) => part,
        // The window of what it saw: its depths and the holes `seen` gave one.
        Cut::Own => [near, seen_holes]
            .into_iter()
            .flatten()
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
            .map_or(whole, |[x0, y0, x1, y1]| {
                let (x0, y0) = (x0.saturating_sub(1), y0.saturating_sub(1));
                let (x1, y1) = ((x1 + 1).min(view.width - 1), (y1 + 1).min(view.height - 1));
                Window { x0, y0, width: x1 - x0 + 1, height: y1 - y0 + 1 }
            }),
    };
    let (normal, filled) = if matches!(cut_to, Cut::Drawn | Cut::Part(_)) {
        (Vec::new(), Vec::new())
    } else {
        let mut filled = vec![false; win.pixels() as usize];
        let (x0, y0, ww) = (win.x0 as usize, win.y0 as usize, win.width as usize);
        for i in &filled_at {
            let (x, y) = (i % w, i / w);
            if x >= x0 && y >= y0 && x < x0 + ww && y < y0 + win.height as usize {
                filled[(y - y0) * ww + x - x0] = true;
            }
        }
        let normal =
            if fine.normals { cut(Boxed { v: &fine.normal, b: fine.area }, &win) } else { Vec::new() };
        (normal, filled)
    };
    let slot = match cut_to {
        Cut::Own => Probe::own_of(&fine, &grids).join(&win),
        _ => win,
    };
    let made = Layer {
        whole: view,
        region: [win.x0, win.y0, win.width, win.height],
        slot: [slot.width, slot.height],
        image,
        code: hole_weight(depth, w, h, near, &win),
        weights: weight_table(w),
        facing: facing(&view, depth, near, &win),
        depth: cut(depth, &win),
        normal,
        filled,
        seen: seen.map_or_else(Vec::new, |s| s.cut(depth, &win)),
    };
    (made, filled_at.len() as u64)
}

/// Step 0 on the stored levels of a view, the finest first: the finest level filled, the coarser
/// levels (each filled from the next), and the pixels of the finest that the fill gave a depth,
/// ascending.
fn filled_levels(mut grids: Vec<LevelGrid>) -> (Grid, Vec<Grid>, Vec<usize>) {
    let mut filled = Vec::new();
    for l in (0..grids.len().saturating_sub(1)).rev() {
        let (fine, coarse) = grids.split_at_mut(l + 1);
        filled = fill(&mut fine[l], &coarse[0]);
    }
    let fine = grids.remove(0);
    (fine, grids, filled)
}

/// What an image sees, for the see-through vote on the cloud ([`FusionSource::seen`]): its filled
/// depth, and in each hole that the fill leaves (no whole triangle, or a grazing one) the depth of
/// the nearest pixel of the finest of the coarser levels that has one. The vote asks for a depth
/// within footprints, not for a surface to put a point on. [`seen`] gives the depths of the holes
/// over the box of the rows' spans; [`Seen::cut`] the whole of it over a window.
struct Seen {
    /// The pixels `[x0, y0, x1, y1)` of the raster that `holes` covers, row by row.
    span: [usize; 4],
    /// The depth given to each hole of the box (0: none, or not a hole).
    holes: Vec<f32>,
    /// The first and last column and row `[x0, y0, x1, y1]` of the holes given a depth (None:
    /// none).
    extent: Option<[u32; 4]>,
}

impl Seen {
    /// What the image sees over the pixels of `win` of the raster whose filled depth is `depth`.
    fn cut(&self, depth: Boxed<'_, f32>, win: &Window) -> Vec<f32> {
        let (x0, width) = (win.x0 as usize, win.width as usize);
        let [sx0, sy0, sx1, sy1] = self.span;
        let sw = sx1 - sx0;
        let mut out = cut(depth, win);
        for (r, row) in out.chunks_mut(width.max(1)).enumerate() {
            row.iter_mut().for_each(|z| *z = if *z > 0.0 { *z } else { 0.0 });
            let y = win.y0 as usize + r;
            if y < sy0 || y >= sy1 {
                continue;
            }
            // The holes of the row in the box.
            let (a, b) = (x0.max(sx0), (x0 + width).min(sx1));
            for x in a..b {
                if row[x - x0] > 0.0 {
                    continue;
                }
                row[x - x0] = self.holes[(y - sy0) * sw + x - sx0];
            }
        }
        out
    }
}

/// The holes of what an image sees ([`Seen`]), `fine` its filled finest level, `coarser` its
/// coarser levels. A hole is looked up only in the columns of a row that some coarser level's
/// window of depths covers.
fn seen(fine: &Grid, coarser: &[Grid]) -> Seen {
    let none = Seen { span: [0; 4], holes: Vec::new(), extent: None };
    let (w, h) = (fine.view.width as usize, fine.view.height as usize);
    if w == 0 {
        return none;
    }
    let depth = fine.depths();
    let nearest = |x: usize, y: usize| {
        (1..).zip(coarser).find_map(|(k, g)| {
            let (gw, gh) = (g.view.width as usize, g.view.height as usize);
            let (x, y) = ((x >> k).min(gw.saturating_sub(1)), (y >> k).min(gh.saturating_sub(1)));
            Some(g.depths().at(x, y)).filter(|z| *z > 0.0)
        })
    };
    // The columns of row `y` whose pixel of some level (`x >> k`, the last one past its width)
    // lies in that level's window of depths, in the level's row of `y`.
    let span = |y: usize| {
        let mut span: Option<(usize, usize)> = None;
        for (k, g) in (1..).zip(coarser) {
            let Some([x0, y0, x1, y1]) = g.extent.map(|b| b.map(|v| v as usize)) else { continue };
            let (gw, gh) = (g.view.width as usize, g.view.height as usize);
            let gy = (y >> k).min(gh.saturating_sub(1));
            if gy < y0 || gy > y1 {
                continue;
            }
            let lo = (x0 << k).min(w);
            let hi = if x1 + 1 >= gw { w } else { ((x1 + 1) << k).min(w) };
            span = Some(span.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
        }
        span.filter(|(lo, hi)| lo < hi)
    };
    let spans: Vec<Option<(usize, usize)>> = (0..h).map(span).collect();
    let Some(sy0) = spans.iter().position(Option::is_some) else { return none };
    let sy1 = spans.iter().rposition(Option::is_some).unwrap_or(sy0) + 1;
    let (sx0, sx1) =
        spans.iter().flatten().fold((usize::MAX, 0), |(a, b), (lo, hi)| (a.min(*lo), b.max(*hi)));
    let sw = sx1 - sx0;
    let mut holes = vec![0f32; sw * (sy1 - sy0)];
    let rows: Vec<Option<[usize; 3]>> = holes
        .par_chunks_mut(sw)
        .enumerate()
        .map(|(r, row)| {
            let y = sy0 + r;
            let (lo, hi) = spans[y]?;
            // The first and last column given a depth.
            let mut given: Option<[usize; 3]> = None;
            // The depths of the row's columns in the grid's box.
            let [ax0, ay0, ax1, ay1] = depth.b;
            let held = if y >= ay0 && y < ay1 { depth.slice(y, ax0..ax1) } else { &[] };
            for x in lo..hi {
                if x >= ax0 && held.get(x - ax0).is_some_and(|z| *z > 0.0) {
                    continue;
                }
                let z = nearest(x, y).unwrap_or(0.0);
                row[x - sx0] = z;
                if z > 0.0 {
                    given = Some(given.map_or([x, x, y], |[a, _, _]| [a, x, y]));
                }
            }
            given
        })
        .collect();
    let extent = rows.into_iter().flatten().fold(None, |e: Option<[u32; 4]>, [a, b, y]| {
        let [a, b, y] = [a, b, y].map(|v| v as u32);
        Some(e.map_or([a, y, b, y], |[x0, y0, x1, _]| [x0.min(a), y0, x1.max(b), y]))
    });
    Seen { span: [sx0, sy0, sx1, sy1], holes, extent }
}

/// The four triangles that the quad of pixel `i` (its top left) of a raster `w` wide can be cut
/// into, the first two along one diagonal, the last two along the other. The order of the
/// corners is the winding.
fn quad(i: usize, w: usize) -> [[usize; 3]; 4] {
    let (a, b, c, d) = (i, i + 1, i + w, i + w + 1);
    [[a, c, b], [b, c, d], [a, d, b], [a, c, d]]
}

/// The triangles of each quad that face their own camera (counter to the line of sight) and
/// are not grazing (step 3), over the pixels of `win` of the raster. They depend on the map
/// alone, and every reference view it is drawn into asks for them. Only a quad whose top left
/// pixel lies in the window of the depths (`near`) has a triangle with three depths: each
/// triangle holds the pixel below or right of that corner.
fn facing(view: &DepthView, depth: Boxed<'_, f32>, near: Option<[u32; 4]>, win: &Window) -> Vec<u8> {
    let (w, h) = (view.width as usize, view.height as usize);
    let mut out = vec![0u8; win.pixels() as usize];
    let Some([x0, y0, x1, y1]) = near.map(|b| b.map(|v| v as usize)) else { return out };
    if w < 2 || h < 2 {
        return out;
    }
    // The last top left corners of a quad; the columns of the window's (each quad's marks are
    // its four corners', the vector form's those of the scalar one).
    let (wx0, wy0, ww) = (win.x0 as usize, win.y0 as usize, win.width.max(1) as usize);
    let (x0, x1, y1) = (x0.max(wx0), x1.min(w - 2).min(wx0 + ww - 1), y1.min(h - 2));
    if x0 > x1 {
        return out;
    }
    let simd = wide::simd();
    // The points of the corners `x0..=x1 + 1` of row `y`.
    let row_points = |y: usize, into: &mut Corners| {
        into.of_row(simd, view, ray_y(view, y as f64), x0, depth.slice(y, x0..x1 + 2));
    };
    // Rows of quads in chunks: in a chunk each pixel's point is made once, the lower corners of
    // a row of quads being the upper ones of the next.
    const ROWS: usize = 16;
    out.par_chunks_mut(ww * ROWS).enumerate().for_each(|(c, chunk)| {
        let (mut upper, mut lower) = (Corners::default(), Corners::default());
        // The row whose points `lower` holds.
        let mut held = usize::MAX;
        for (r, row) in chunk.chunks_mut(ww).enumerate() {
            let y = wy0 + c * ROWS + r;
            if y < y0 || y > y1 {
                continue;
            }
            if held == y {
                std::mem::swap(&mut upper, &mut lower);
            } else {
                row_points(y, &mut upper);
            }
            row_points(y + 1, &mut lower);
            held = y + 1;
            let quads = &mut row[x0 - wx0..=x1 - wx0];
            let done = simd.map_or(0, |s| wide::quads(s, &upper, &lower, FACING, quads));
            for (k, q) in quads.iter_mut().enumerate().skip(done) {
                *q = quad_facing(&upper, &lower, k);
            }
        }
    });
    out
}

/// The points of a row of corners in the view frame, in columns for the vector form of the facing
/// marks ([`wide`]): a corner has a depth where its `z` is above 0 (its point is that of
/// [`DepthView::point`]; the others are no point).
#[derive(Default)]
struct Corners {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

impl Corners {
    /// The corners of pixels `x0..` of a row whose [`ray_y`] is `ry`, `depth` their depths.
    fn of_row(&mut self, simd: Option<wide::Simd>, view: &DepthView, ry: f64, x0: usize, depth: &[f32]) {
        let n = depth.len();
        for v in [&mut self.x, &mut self.y, &mut self.z] {
            v.clear();
            v.resize(n, 0.0);
        }
        let done = simd.map_or(0, |s| wide::corners(s, view, ry, x0, depth, self));
        for (k, d) in depth.iter().enumerate().skip(done) {
            let p = row_ray(view, (x0 + k) as f64, ry) * f64::from(*d);
            (self.x[k], self.y[k], self.z[k]) = (p.x, p.y, p.z);
        }
    }

    fn at(&self, k: usize) -> Option<Vector3<f64>> {
        (self.z[k] > 0.0).then(|| Vector3::new(self.x[k], self.y[k], self.z[k]))
    }
}

/// The facing marks of quad `k` between the corner rows `upper` and `lower` ([`facing`]).
fn quad_facing(upper: &Corners, lower: &Corners, k: usize) -> u8 {
    // The triangles of [`quad`], by the corners a, b, c, d.
    const TRIANGLES: [[usize; 3]; 4] = [[0, 2, 1], [1, 2, 3], [0, 3, 1], [0, 2, 3]];
    let points = [upper.at(k), upper.at(k + 1), lower.at(k), lower.at(k + 1)];
    let mut bits = 0u8;
    for (k, t) in TRIANGLES.iter().enumerate() {
        let (Some(p0), Some(p1), Some(p2)) = (points[t[0]], points[t[1]], points[t[2]]) else {
            continue;
        };
        let n = (p1 - p0).cross(&(p2 - p0));
        let g = (p0 + p1 + p2) / 3.0;
        let gn = g.dot(&n);
        if -gn < 0.0 || gn * gn < FACING * FACING * g.norm_squared() * n.norm_squared() {
            continue;
        }
        bits |= 1 << k;
    }
    bits
}

/// Step 0: every pixel of `fine` without a depth takes the depth where its ray meets the mesh of
/// `coarse` (a coarser level of the same view), with that triangle's normal where `fine` has
/// normals; the pixels filled, ascending. Along a row of `fine` the position's row in `coarse` is
/// the same and its column rises with the pixel's, so the pixels to try are ranges found by
/// bisection: those whose position lies in a cell with three corners of depth ([`cell_runs`]),
/// the only cells with a triangle of the mesh. The pixels of a triangle meet the same plane
/// ([`Plane`]), made once for those a worker takes.
fn fill(fine: &mut Grid, coarse: &Grid) -> Vec<usize> {
    let (w, h) = (fine.view.width as usize, fine.view.height as usize);
    let Some(extent) = coarse.extent else {
        return Vec::new();
    };
    if w == 0 {
        return Vec::new();
    }
    let [_, y0, _, y1] = extent;
    let view = fine.view;
    // A triangle has three corners of its cell `[fu, fu + 1] × [fv, fv + 1]`, so both of its rows:
    // fv ∈ [y0, y1 − 1], so v ∈ [y0, y1).
    let (lo_v, hi_v) = (f64::from(y0), f64::from(y1));
    let monotone = view.fx > 0.0 && coarse.view.fx > 0.0;
    let normals = fine.normals;
    let cells = cell_runs(coarse, extent);
    // The pixels of each row to try, as ranges of columns, ascending.
    let tries: Vec<Vec<(usize, usize)>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let ry = ray_y(&view, y as f64);
            let at = |x: usize| coarse.view.project(&row_ray(&view, x as f64, ry));
            let mut tries = Vec::new();
            match (at(0), at(w - 1)) {
                (Some((u0, v)), Some((u1, _))) if monotone => {
                    if v >= lo_v && v < hi_v {
                        // The first pixel from `from` whose position's column is `bound` or more,
                        // searched from where the row's columns, nearly linear in the pixel, reach
                        // it.
                        let slope = (u1 - u0) / (w - 1).max(1) as f64;
                        let before = |from: usize, bound: f64| {
                            let guess = ((bound - u0) / slope).ceil();
                            let guess = if guess.is_finite() && guess > 0.0 { guess as usize } else { 0 };
                            first_near(from, w, guess, |x| !at(x).is_some_and(|(u, _)| u < bound))
                        };
                        let mut from = 0;
                        for (c0, c1) in &cells[v.floor() as usize] {
                            let a = before(from, *c0 as f64);
                            from = before(a, (*c1 + 1) as f64);
                            if a < from {
                                tries.push((a, from));
                            }
                        }
                    }
                }
                _ => tries.push((0, w)),
            }
            tries
        })
        .collect();
    // The pixels it may fill and a pixel around them go into the box of `fine`.
    let Some(span) = tries
        .iter()
        .enumerate()
        .filter_map(|(y, t)| Some([t.first()?.0, y, t.last()?.1, y + 1]))
        .reduce(union)
    else {
        return Vec::new();
    };
    fine.grow([
        span[0].saturating_sub(1),
        span[1].saturating_sub(1),
        (span[2] + 1).min(w),
        (span[3] + 1).min(h),
    ]);
    let [ax0, ay0, ax1, _] = fine.area;
    let aw = ax1 - ax0;
    // The planes of the triangles met, by their place ([`mesh_triangle`]): the pixels of a
    // triangle lie in a row or two, which one worker mostly takes one after the other.
    let places = 2 * coarse.view.width as usize;
    let stamp = FILLS.fetch_add(1, Ordering::Relaxed);
    let rows: Vec<Vec<(usize, [i16; 2])>> = fine
        .depth
        .par_chunks_mut(aw)
        .enumerate()
        .map(|(r, depth)| {
            let y = ay0 + r;
            if tries[y].is_empty() {
                return Vec::new();
            }
            PLANES.with_borrow_mut(|planes| {
                if planes.len() < places {
                    planes.resize(places, (0, [0; 3], None));
                }
                let mut filled = Vec::new();
                let ry = ray_y(&view, y as f64);
                for x in tries[y].iter().flat_map(|(a, b)| *a..*b) {
                    let d = &mut depth[x - ax0];
                    if *d > 0.0 {
                        continue;
                    }
                    let ray = row_ray(&view, x as f64, ry);
                    let Some((t, place, cell)) =
                        coarse.view.project(&ray).and_then(|(u, v)| mesh_triangle(coarse, u, v))
                    else {
                        continue;
                    };
                    let plane = match planes[place] {
                        (s, c, p) if s == stamp && c == t => p,
                        _ => {
                            let p = Plane::facing(coarse, t, cell, normals);
                            planes[place] = (stamp, t, p);
                            p
                        }
                    };
                    if let Some((z, nrm)) = plane.and_then(|p| p.meet(&ray)) {
                        *d = z;
                        let code = if normals { encode_normal([nrm.x, nrm.y, nrm.z]) } else { [0, 0] };
                        filled.push((y * w + x, code));
                    }
                }
                filled
            })
        })
        .collect();
    let filled = rows.concat();
    if normals {
        for (i, code) in &filled {
            fine.normal[(i / w - ay0) * aw + i % w - ax0] = *code;
        }
    }
    // The extent grows by the pixels filled (ascending, so by rows).
    if let (Some((first, _)), Some((last, _))) = (filled.first(), filled.last()) {
        let (a, b) = filled.iter().fold((usize::MAX, 0), |(a, b), (i, _)| (a.min(i % w), b.max(i % w)));
        let add = [a, first / w, b, last / w].map(|v| v as u32);
        fine.extent = Some(
            fine.extent
                .map_or(add, |e| [e[0].min(add[0]), e[1].min(add[1]), e[2].max(add[2]), e[3].max(add[3])]),
        );
    }
    filled.into_iter().map(|(i, _)| i).collect()
}

/// The fills made so far: each [`fill`] stamps the planes it makes with its own number.
static FILLS: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// A worker's planes of the fills ([`fill`]), by place, each with its fill's stamp and its
    /// triangle's corners: kept between fills, so a worker that splits its rows (as idle workers
    /// take a part of them) makes no new table and clears none; a stamp of another fill is no plane.
    #[allow(clippy::type_complexity)]
    static PLANES: std::cell::RefCell<Vec<(u64, [usize; 3], Option<Plane>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Of each row `r` of cells of a level (those between its pixel rows `r` and `r + 1`), the cells
/// with at least three corners of depth, as runs `(c0, c1)` of their columns, ascending; runs at
/// most [`CELL_GAP`] columns apart are one. `extent`: the window of its depths.
fn cell_runs(level: &Grid, extent: [u32; 4]) -> Vec<Vec<(usize, usize)>> {
    let [x0, y0, x1, y1] = extent.map(|v| v as usize);
    let h = level.view.height as usize;
    let depth = level.depths();
    (0..h.saturating_sub(1))
        .into_par_iter()
        .map(|r| {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            if r < y0 || r >= y1 {
                return runs;
            }
            // Columns `x0..=x1` of rows `r` and `r + 1`, in the extent.
            let (a, b) = (depth.slice(r, x0..x1 + 1), depth.slice(r + 1, x0..x1 + 1));
            let has = |z: f32| u8::from(z > 0.0);
            for c in x0..x1 {
                let k = c - x0;
                if has(a[k]) + has(a[k + 1]) + has(b[k]) + has(b[k + 1]) < 3 {
                    continue;
                }
                match runs.last_mut() {
                    Some((_, end)) if c - *end <= CELL_GAP => *end = c,
                    _ => runs.push((c, c)),
                }
            }
            runs
        })
        .collect()
}

/// The first of `from..n` where `past` holds, `past` false up to some point and true from there
/// on (`n` where it never holds).
fn first(from: usize, n: usize, past: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (from, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if past(mid) { hi = mid } else { lo = mid + 1 }
    }
    lo
}

/// [`first`], searched out from `guess` by steps that double, then by bisection: a few tests
/// where the guess is near.
fn first_near(from: usize, n: usize, guess: usize, past: impl Fn(usize) -> bool) -> usize {
    let g = guess.clamp(from, n);
    if g < n && !past(g) {
        // Not yet at `g`: the first past it.
        let (mut lo, mut step) = (g + 1, 1);
        loop {
            let probe = lo + step - 1;
            if probe >= n {
                return first(lo, n, &past);
            }
            if past(probe) {
                return first(lo, probe, &past);
            }
            (lo, step) = (probe + 1, 2 * step);
        }
    }
    // At `g` already (or `g` is `n`): the first at or before it.
    let (mut hi, mut step) = (g, 1);
    loop {
        if hi <= from {
            return from;
        }
        let probe = hi.saturating_sub(step).max(from);
        if !past(probe) {
            return first(probe + 1, hi, &past);
        }
        (hi, step) = (probe, 2 * step);
    }
}

/// The `y` of the ray of each pixel of row `v` of a view ([`DepthView::ray`]).
#[inline]
fn ray_y(view: &DepthView, v: f64) -> f64 {
    (v - view.cy) / view.fy
}

/// [`DepthView::ray`] of pixel `(u, v)`, `ry` the [`ray_y`] of its row: the same ray, a division
/// fewer.
#[inline]
fn row_ray(view: &DepthView, u: f64, ry: f64) -> Vector3<f64> {
    Vector3::new((u - view.cx - view.skew * ry) / view.fx, ry, 1.0)
}

/// The triangle of the mesh of a level that holds position `(u, v)`, by its corners: the cell of
/// 4 pixel centres around it cut along the diagonal whose two ends have a depth and differ less
/// in depth (a tie: the one from the top left; the reference gives no value on a tie, which
/// leaves holes in a plane tilted along one image axis), the half of the cell that holds the
/// position, when its third corner has a depth too; its place among the triangles of its row of
/// cells, `2 × column + half`; and the cell's top left pixel. The corners are indices of the
/// level's box: a cell with three corners of depth lies in the extent, so in the box.
fn mesh_triangle(level: &Grid, u: f64, v: f64) -> Option<([usize; 3], usize, [usize; 2])> {
    let (w, h) = (level.view.width as usize, level.view.height as usize);
    let (fu, fv) = (u.floor(), v.floor());
    if fu < 0.0 || fv < 0.0 || fu + 1.0 >= w as f64 || fv + 1.0 >= h as f64 {
        return None;
    }
    let (x, y) = (fu as usize, fv as usize);
    let [ax0, ay0, ax1, ay1] = level.area;
    if x < ax0 || y < ay0 || x + 1 >= ax1 || y + 1 >= ay1 {
        return None;
    }
    let (fx, fy) = (u - fu, v - fv);
    let aw = ax1 - ax0;
    let a = (y - ay0) * aw + x - ax0;
    let (b, c, d) = (a + 1, a + aw, a + aw + 1);
    let z = |i: usize| f64::from(level.depth[i]);
    let has = |i: usize| level.depth[i] > 0.0;
    let bc = (has(b) && has(c)).then(|| (z(b) - z(c)).abs());
    let ad = (has(a) && has(d)).then(|| (z(a) - z(d)).abs());
    let cut_bc = match (bc, ad) {
        (Some(p), Some(q)) => p < q,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => return None,
    };
    let (t, half) = match (cut_bc, fx + fy <= 1.0, fx <= fy) {
        (true, true, _) => ([a, c, b], 0),
        (true, false, _) => ([b, c, d], 1),
        (false, _, true) => ([a, c, d], 0),
        (false, _, false) => ([b, a, d], 1),
    };
    t.iter().all(|i| has(*i)).then_some((t, 2 * x + half, [x, y]))
}

/// The plane of a triangle of a level's mesh: its normal `n` (by the winding of the corners),
/// `n`'s length and unit vector, and `p0 · n` of its first corner.
#[derive(Clone, Copy)]
struct Plane {
    n: Vector3<f64>,
    len: f64,
    unit: Vector3<f64>,
    p0n: f64,
}

impl Plane {
    /// The plane of triangle `t` (its corners, of the cell whose top left pixel is `cell`) of
    /// `level`'s mesh, when the triangle faces the camera within about 78°; its unit normal only
    /// when `unit` asks for it (else 0).
    fn facing(level: &Grid, t: [usize; 3], cell: [usize; 2], unit: bool) -> Option<Self> {
        let [ax0, ay0, ax1, _] = level.area;
        let aw = ax1 - ax0;
        let [x, y] = cell;
        let (bx, by) = (x - ax0, y - ay0);
        let rows = [ray_y(&level.view, y as f64), ray_y(&level.view, (y + 1) as f64)];
        // A corner of the cell, as an index of the box: `by · aw + bx` plus 0, 1, `aw` or `aw + 1`.
        let p = t.map(|i| {
            let below = usize::from(i >= (by + 1) * aw);
            let right = i - (by + below) * aw - bx;
            row_ray(&level.view, (x + right) as f64, rows[below]) * f64::from(level.depth[i])
        });
        let n = (p[1] - p[0]).cross(&(p[2] - p[0]));
        let g = (p[0] + p[1] + p[2]) / 3.0;
        let gn = g.dot(&n);
        if -gn < 0.0 || gn * gn < FILL_FACING * FILL_FACING * g.norm_squared() * n.norm_squared() {
            return None;
        }
        let len = n.norm();
        let unit = if unit { n / len } else { Vector3::zeros() };
        Some(Self { n, len, unit, p0n: p[0].dot(&n) })
    }

    /// Where a ray of the view frame (z = 1) meets it: the camera z of the point and the plane's
    /// unit normal (facing the camera; 0 where [`Plane::facing`] was not asked for it).
    fn meet(&self, ray: &Vector3<f64>) -> Option<(f32, Vector3<f64>)> {
        let depth = self.p0n / ray.dot(&self.n);
        (depth.is_finite() && depth > 0.0 && self.len > 0.0).then_some((depth as f32, self.unit))
    }
}

/// Step 2: the weight of each pixel with a depth, from its exact Euclidean distance `e` in
/// pixels to the nearest pixel without one: `clamp(e / (RAMP × width), MIN_WEIGHT, 1)`; 1
/// everywhere when the map has no hole. Over the pixels of `win` of the `w` × `h` raster, whose
/// depths lie in `near` (0 outside it), as codes ([`WeightCode`]).
///
/// The distances are those of the box of `near` and a pixel around it (inside the raster): a
/// hole outside the box is no nearer to a pixel of `near` than the pixel of the box's rim
/// nearest to it, which is a hole too. In the box, the distances along each column come from a
/// sweep down and one up, row by row. A row's distances come from a scan out from each pixel
/// ([`nearest_hole`]) that ends at the distance from which the weight is 1, or, where its holes
/// are so far apart that the scans would read more, from the transform of the row
/// ([`Envelope`]); both give the exact distance below that one.
fn hole_weight(
    depth: Boxed<'_, f32>,
    w: usize,
    h: usize,
    near: Option<[u32; 4]>,
    win: &Window,
) -> Vec<WeightCode> {
    let mut out: Vec<WeightCode> = vec![0; win.pixels() as usize];
    let Some([x0, y0, x1, y1]) = near.map(|b| b.map(|v| v as usize)) else { return out };
    let (bx0, by0) = (x0.saturating_sub(1), y0.saturating_sub(1));
    let (bw, bh) = ((x1 + 1).min(w - 1) + 1 - bx0, (y1 + 1).min(h - 1) + 1 - by0);
    // Rows from the nearest hole in the column, up or down; FAR: none.
    const FAR: u32 = u32::MAX;
    // Every entry is set below (zeroed memory is the cheapest to get).
    let mut d = vec![0u32; bw * bh];
    let mut any = false;
    // Without a branch on each pixel (whether a pixel has a depth is as good as random).
    for r in 0..bh {
        let src = depth.slice(by0 + r, bx0..bx0 + bw);
        let (done, rest) = d.split_at_mut(r * bw);
        let row = &mut rest[..bw];
        if r == 0 {
            for (v, z) in row.iter_mut().zip(src) {
                *v = if *z > 0.0 { FAR } else { 0 };
            }
        } else {
            for ((v, z), a) in row.iter_mut().zip(src).zip(&done[(r - 1) * bw..]) {
                *v = if *z > 0.0 { a.saturating_add(1) } else { 0 };
            }
        }
        any |= row.contains(&0);
    }
    let far = weight_reach(w);
    let one = full_code(far);
    if !any {
        // No hole in the box, so none in the raster (the codes in the depths' allocation).
        return cut(depth, win).into_iter().map(|z| if z > 0.0 { one } else { 0 }).collect();
    }
    for r in (0..bh - 1).rev() {
        let (upper, lower) = d.split_at_mut((r + 1) * bw);
        for (v, b) in upper[r * bw..].iter_mut().zip(&lower[..bw]) {
            *v = (*v).min(b.saturating_add(1));
        }
    }
    let ww = win.width.max(1) as usize;
    // Distances of `far` or more give a weight of 1 whatever they are.
    let capped = u32::try_from(far).unwrap_or(u32::MAX);
    // The columns of the window with a depth (both ways below give the exact distance).
    let xs = x0.max(win.x0 as usize)..=x1.min(win.x0 as usize + ww - 1);
    out.par_chunks_mut(ww).enumerate().for_each(|(r, row)| {
        let y = win.y0 as usize + r;
        if y < y0 || y > y1 {
            return;
        }
        // The squared distance of each column of the box row to its nearest hole.
        let col = &d[(y - by0) * bw..][..bw];
        let held = depth.slice(y, x0..x1 + 1);
        let at = |x: usize| (held[x - x0] > 0.0).then_some(x - bx0);
        // A scan out from a pixel ends at its column's distance, or at `far`: the scans of the row
        // read at most SCAN_ROW times its width (counted until they pass it).
        let mut scans = 0u64;
        let budget = SCAN_ROW * bw as u64;
        if xs.clone().filter_map(at).all(|c| {
            scans += u64::from(col[c]).min(far);
            scans <= budget
        }) {
            for c in xs.clone().filter_map(at) {
                let e2 = nearest_hole(col, c, far);
                row[c + bx0 - win.x0 as usize] = if e2 >= far * far { one } else { e2 as WeightCode + 1 };
            }
        } else {
            ROW_TRANSFORM.with_borrow_mut(|envelope| {
                envelope.make(col, capped);
                let mut from = 0;
                for c in xs.clone().filter_map(at) {
                    let e2 = envelope.at(c, &mut from);
                    row[c + bx0 - win.x0 as usize] = if e2 >= far * far { one } else { e2 as WeightCode + 1 };
                }
            });
        }
    });
    out
}

/// The hole weight ([`hole_weight`]) of a pixel at squared distance `e2` from its nearest hole, in
/// a map `w` pixels wide.
fn weight_of_distance(w: usize) -> impl Fn(f64) -> f32 {
    let scale = 1.0 / (RAMP * w as f64);
    move |e2: f64| (e2.sqrt() * scale).clamp(MIN_WEIGHT, 1.0) as f32
}

/// A hole weight ([`hole_weight`]) as its place in the table of the map's width
/// ([`weight_table`]): 0 a pixel without a depth (weight 0), `1 + e2` one at the integer squared
/// distance `e2 < far²` from its nearest hole ([`weight_reach`]), `far² + 1` ([`full_code`]) one
/// whose weight is 1. The weights of the CPU kernel and of the device are those of the table, and
/// the device gets 2 bytes a pixel of codes where a map's table holds at most 65 536 weights (a map
/// up to about 12 800 pixels wide), not 4 of weights (pxc-hwr5).
pub(crate) type WeightCode = u32;

/// The code of a weight of 1 in a map whose [`weight_reach`] is `far`.
fn full_code(far: u64) -> WeightCode {
    WeightCode::try_from(far * far + 1).unwrap_or(WeightCode::MAX)
}

/// The weights of the codes ([`WeightCode`]) of a map `w` pixels wide: `weight_of_distance(w)`
/// of each squared distance below its reach, as the CPU computed each weight before. One table
/// for each width, shared by its layers (a few for a job).
fn weight_table(w: usize) -> Arc<[f32]> {
    static TABLES: Mutex<Vec<(usize, Arc<[f32]>)>> = Mutex::new(Vec::new());
    let mut tables = TABLES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, t)) = tables.iter().find(|(tw, _)| *tw == w) {
        return Arc::clone(t);
    }
    let (weight, far) = (weight_of_distance(w), weight_reach(w));
    let table: Arc<[f32]> = std::iter::once(0.0)
        .chain((0..far * far).map(|e2| weight(e2 as f64)))
        .chain(std::iter::once(1.0))
        .collect();
    debug_assert_eq!(table.len() as u64, u64::from(full_code(far)) + 1);
    tables.push((w, Arc::clone(&table)));
    table
}

/// The largest weight code ([`WeightCode`]) of a map `w` pixels wide.
pub fn largest_code(w: u32) -> u64 {
    u64::from(full_code(weight_reach(w as usize)))
}

/// The least distance from a hole at which the weight of a map `w` pixels wide is 1, as it is at
/// every distance past it: a hole that far or farther does not change a weight.
fn weight_reach(w: usize) -> u64 {
    let weight = weight_of_distance(w);
    let mut far = 1u64;
    while weight((far * far) as f64) < 1.0 {
        far += 1;
    }
    far
}

/// The pixels `[x0, y0, x1, y1)` of each stored level of a map (`sizes` their sizes, the finest
/// first) that its layer cut to `part` reads ([`Cut::Part`], [`FusionSource::grids_within`]):
/// where the steps read the depths after the fill. At the finest level the part and every pixel
/// whose hole can change a weight in it ([`weight_reach`]; the facing marks read a pixel past it,
/// within that). At each coarser level the cells whose mesh the fill of those pixels of the finer
/// level reads (step 0: a pixel at `u` of the finer level lies at `(u + 1/2)/2 − 1/2` of the
/// coarser one, [`DepthView::at_level`], in the cell from its floor to a pixel past it), a pixel
/// to spare on each side; and so on down the levels. Pixels outside give the same layer over the
/// part whatever their depths, so a source may read none of them.
pub fn part_reads(part: &Window, sizes: &[(u32, u32)]) -> Vec<[u32; 4]> {
    let Some((w, h)) = sizes.first().copied() else { return Vec::new() };
    let far = u32::try_from(weight_reach(w as usize)).unwrap_or(u32::MAX);
    let clip = |[x0, y0, x1, y1]: [u32; 4], (w, h): (u32, u32)| {
        let (x1, y1) = (x1.min(w), y1.min(h));
        [x0.min(x1), y0.min(y1), x1, y1]
    };
    let mut at = clip(
        [
            part.x0.saturating_sub(far),
            part.y0.saturating_sub(far),
            part.x0.saturating_add(part.width).saturating_add(far),
            part.y0.saturating_add(part.height).saturating_add(far),
        ],
        (w, h),
    );
    let mut out = vec![at];
    for size in &sizes[1..] {
        let [x0, y0, x1, y1] = at;
        // The cells of pixels `x0..x1`: from the floor of the first's position, at least x0/2 − 1,
        // to a pixel past the last's, below (x1 + 1)/2 + 1.
        at = clip(
            [(x0 / 2).saturating_sub(2), (y0 / 2).saturating_sub(2), x1.div_ceil(2) + 2, y1.div_ceil(2) + 2],
            *size,
        );
        out.push(at);
    }
    out
}

/// The squared distance `dx² + g²` of the box column `c` of a row to the nearest hole, `col` the
/// distance `g` of each column of the row to its nearest hole in the column; `far²` where none
/// is nearer than `far`. A scan out from `c` both ways, while `dx²` is below the nearest so far.
fn nearest_hole(col: &[u32], c: usize, far: u64) -> u64 {
    let mut best = far * far;
    let mut dx = 0;
    while (dx * dx) < best && (dx as usize <= c || c + (dx as usize) < col.len()) {
        let k = dx as usize;
        for g in [c.checked_sub(k).map(|j| col[j]), col.get(c + k).copied()].into_iter().flatten() {
            let g = u64::from(g);
            if g < far {
                best = best.min(dx * dx + g * g);
            }
        }
        dx += 1;
    }
    best
}

/// The lower envelope of the parabolas `(x − q)² + g_q²` of the columns `q` of a box row, `g_q`
/// the distance of column `q` to its nearest hole along the column (Felzenszwalb and
/// Huttenlocher), of the columns with `g_q` below a bound `far` only: a column farther gives no
/// distance below `far`, from which every weight is 1. So the envelope gives each pixel's exact
/// squared distance to its nearest hole where that is below `far²`, and `far²` or more where not.
/// In integers: where two parabolas cross is compared as a fraction, with no division. A worker
/// keeps one between rows: each row writes the entries it reads, so none is cleared.
#[derive(Default)]
struct Envelope {
    /// The parabolas, by column and `g²`, in order.
    v: Vec<(u32, u64)>,
    /// Where each parabola starts to be the lowest, as a fraction `(n, d)`, `d > 0` (the first
    /// from the start).
    z: Vec<(i64, i64)>,
    len: usize,
    far: u64,
}

thread_local! {
    static ROW_TRANSFORM: std::cell::RefCell<Envelope> = std::cell::RefCell::new(Envelope::default());
}

impl Envelope {
    /// The envelope of the columns `col` of a row (their distance along the column to the nearest
    /// hole) nearer than `far`.
    fn make(&mut self, col: &[u32], far: u32) {
        if self.v.len() < col.len() {
            self.v.resize(col.len(), (0, 0));
            self.z.resize(col.len(), (0, 1));
        }
        self.far = u64::from(far);
        let (v, z) = (&mut self.v, &mut self.z);
        let mut len = 0;
        for (q, g) in col.iter().enumerate().filter(|(_, g)| **g < far) {
            let fq = u64::from(*g).pow(2);
            // The parabolas of columns p and q cross at x = ((f_q + q²) − (f_p + p²)) / (2q − 2p).
            let cross = |(p, fp): (u32, u64)| {
                let p = p as usize;
                ((fq + (q * q) as u64) as i64 - (fp + (p * p) as u64) as i64, 2 * (q - p) as i64)
            };
            loop {
                if len == 0 {
                    v[0] = (q as u32, fq);
                    len = 1;
                    break;
                }
                let s = cross(v[len - 1]);
                // At or before where the last parabola starts: that one is never the lowest.
                if len > 1
                    && i128::from(s.0) * i128::from(z[len - 1].1)
                        <= i128::from(z[len - 1].0) * i128::from(s.1)
                {
                    len -= 1;
                    continue;
                }
                v[len] = (q as u32, fq);
                z[len] = s;
                len += 1;
                break;
            }
        }
        self.len = len;
    }

    /// The squared distance at column `x` (`far²` where none is nearer); `from` the parabola to
    /// look from, for columns asked for in rising order.
    fn at(&self, x: usize, from: &mut usize) -> u64 {
        if self.len == 0 {
            return self.far * self.far;
        }
        let k = from;
        while *k + 1 < self.len && self.z[*k + 1].0 < x as i64 * self.z[*k + 1].1 {
            *k += 1;
        }
        let (p, fp) = self.v[*k];
        (x.abs_diff(p as usize) as u64).pow(2) + fp
    }
}

/// The rigid map from the frame of view `from` to that of view `to`: `x_to = m · x_from + t`.
#[derive(Clone, Copy)]
struct Rel {
    m: Matrix3<f64>,
    t: Vector3<f64>,
}

impl Rel {
    fn between(from: &DepthView, to: &DepthView) -> Self {
        let m = (to.pose.rotation * from.pose.rotation.inverse()).to_rotation_matrix().into_inner();
        Self { m, t: to.pose.translation - m * from.pose.translation }
    }
    fn apply(&self, x: &Vector3<f64>) -> Vector3<f64> {
        self.m * x + self.t
    }
}

/// The footprint per unit depth of a view.
fn per_depth(v: &DepthView) -> f64 {
    1.0 / (v.fx * v.fy).sqrt()
}

/// Step 1: the neighbours of each layer (of their probes, [`probes`]), best first, at most
/// `cap`.
pub fn neighbour_lists(layers: &[Probe], cap: usize) -> Vec<Vec<usize>> {
    (0..layers.len())
        .into_par_iter()
        .map(|k| {
            let reference = &layers[k];
            let mut scored: Vec<(u64, usize)> = layers
                .iter()
                .enumerate()
                .filter(|(_, l)| l.image != reference.image)
                .filter_map(|(j, l)| {
                    let rel = Rel::between(&l.view, &reference.view);
                    let all = l.points.len() as u64;
                    let inside = l
                        .points
                        .iter()
                        .filter(|p| {
                            let p = rel.apply(p);
                            reference.view.project(&p).is_some_and(|(u, v)| reference.view.in_raster(u, v))
                        })
                        .count() as u64;
                    (inside > 0 && inside as f64 >= MIN_OVERLAP * all as f64).then_some((inside, j))
                })
                .collect();
            scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            scored.into_iter().take(cap).map(|(_, j)| j).collect()
        })
        .collect()
}

/// A neighbour map drawn into rows of a reference view: depth (0: none) and weight per pixel,
/// from pixel `first` of the raster on.
struct Drawn {
    depth: Vec<f32>,
    weight: Vec<f32>,
    first: usize,
}

/// Step 3: `src` drawn into the rows `rows` of the raster of `dst` (the reference layer). A
/// pixel's depth test sees the same triangles in the same order whatever rows are drawn, so
/// bands of rows give the bytes of the whole raster; and so does any part of `src` that holds
/// every quad the box of whose corners' places meets those rows ([`parts`]): of a quad cut at the
/// part's edge, no triangle of the corners it keeps reaches them.
fn draw(src: &Layer, dst: &Layer, rows: std::ops::Range<usize>) -> Drawn {
    let rel = Rel::between(&src.whole, &dst.whole);
    let (w, h) = (src.width(), src.height());
    let (dw, dh) = (dst.width(), dst.height());
    let (ox, oy) = (f64::from(dst.region[0]), f64::from(dst.region[1]));
    // Each source pixel's place in the reference raster (NaN: none), 12 bytes a pixel.
    let mut at: Vec<[f32; 3]> = vec![[f32::NAN; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let d = src.depth[i];
            if d > 0.0 {
                let q = rel.apply(&(src.ray(x, y) * f64::from(d)));
                if let Some((u, v)) = dst.whole.project(&q).map(|(u, v)| (u - ox, v - oy))
                    && (-0.5..=dw as f64 - 0.5).contains(&u)
                    && (-0.5..=dh as f64 - 0.5).contains(&v)
                {
                    at[i] = [u as f32, v as f32, q.z as f32];
                }
            }
        }
    }
    let held = rows.len() * dw;
    let mut depth = vec![f32::INFINITY; held];
    let mut weight = vec![0f32; held];
    let span = (SPAN * dw as f64, SPAN * dh as f64);
    for y in 0..h.saturating_sub(1) {
        for x in 0..w.saturating_sub(1) {
            let i = y * w + x;
            if src.facing[i] == 0 {
                continue;
            }
            let (a, b, c, d) = (i, i + 1, i + w, i + w + 1);
            let kept = [a, b, c, d].map(|i| !at[i][0].is_nan());
            // The triangles of `quad` that are drawn, one bit each.
            let cut: u8 = match kept {
                [true, true, true, true] => {
                    let z = |i: usize| f64::from(src.depth[i]);
                    if (z(b) - z(c)).abs() < (z(a) - z(d)).abs() { 0b0011 } else { 0b1100 }
                }
                [false, true, true, true] => 0b0010,
                [true, false, true, true] => 0b1000,
                [true, true, false, true] => 0b0100,
                [true, true, true, false] => 0b0001,
                _ => 0,
            };
            let drawn = cut & src.facing[i];
            for (_, t) in quad(i, w).into_iter().enumerate().filter(|(k, _)| drawn >> k & 1 == 1) {
                let v = t.map(|i| at[i].map(f64::from));
                let wt = t.map(|i| f64::from(src.weight(i)));
                raster(&v, &wt, (dw, rows.clone()), span, &mut depth, &mut weight);
            }
        }
    }
    for d in depth.iter_mut() {
        if !d.is_finite() {
            *d = 0.0;
        }
    }
    Drawn { depth, weight, first: rows.start * dw }
}

/// Draws one triangle (`(u, v, z)` per corner, a weight per corner) into the rows `rows` of a
/// raster `w` wide with a depth test: only with the winding of the source raster (negative
/// signed area: faces the reference camera) and within the span.
fn raster(
    v: &[[f64; 3]; 3],
    wt: &[f64; 3],
    (w, rows): (usize, std::ops::Range<usize>),
    span: (f64, f64),
    depth: &mut [f32],
    weight: &mut [f32],
) {
    let area = (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[1][1] - v[0][1]) * (v[2][0] - v[0][0]);
    if area.is_nan() || area >= 0.0 {
        return;
    }
    let (umin, umax) = (v[0][0].min(v[1][0]).min(v[2][0]), v[0][0].max(v[1][0]).max(v[2][0]));
    let (vmin, vmax) = (v[0][1].min(v[1][1]).min(v[2][1]), v[0][1].max(v[1][1]).max(v[2][1]));
    if umax - umin > span.0 || vmax - vmin > span.1 {
        return;
    }
    let x0 = umin.ceil().max(0.0) as usize;
    let y0 = (vmin.ceil().max(0.0) as usize).max(rows.start);
    let x1 = (umax.floor() as i64).min(w as i64 - 1);
    let y1 = (vmax.floor() as i64).min(rows.end as i64 - 1);
    if x1 < x0 as i64 || y1 < y0 as i64 {
        return;
    }
    let inv = 1.0 / area;
    for py in y0..=y1 as usize {
        let yf = py as f64;
        for px in x0..=x1 as usize {
            let xf = px as f64;
            let b0 = ((v[1][0] - xf) * (v[2][1] - yf) - (v[1][1] - yf) * (v[2][0] - xf)) * inv;
            let b1 = ((v[2][0] - xf) * (v[0][1] - yf) - (v[2][1] - yf) * (v[0][0] - xf)) * inv;
            let b2 = 1.0 - b0 - b1;
            if b0 < 0.0 || b1 < 0.0 || b2 < 0.0 {
                continue;
            }
            let z = b0 * v[0][2] + b1 * v[1][2] + b2 * v[2][2];
            let i = (py - rows.start) * w + px;
            if z > 0.0 && (z as f32) < depth[i] {
                depth[i] = z as f32;
                weight[i] = (b0 * wt[0] + b1 * wt[1] + b2 * wt[2]) as f32;
            }
        }
    }
}

/// The normal at pixel `(x, y)` of a raster from the points that its rays meet at the depths
/// of `depth` (a layer in that raster): across the pixel from the adjacent pixels on each axis,
/// or one-sided from the pixel itself where one of them has no depth (our maps have many small
/// holes); facing the camera. None where the pixel, or both adjacent pixels of an axis, have no
/// depth.
fn normal_at(layer: &Layer, x: usize, y: usize) -> Option<Vector3<f64>> {
    Around::of(layer, x, y).normal(&layer.depth, 0)
}

/// A pixel and the four adjacent to it, for the normals of several layers in one raster: the
/// place and the ray of each, None outside the raster.
struct Around {
    centre: (usize, Vector3<f64>),
    right: Option<(usize, Vector3<f64>)>,
    left: Option<(usize, Vector3<f64>)>,
    up: Option<(usize, Vector3<f64>)>,
    down: Option<(usize, Vector3<f64>)>,
}

impl Around {
    /// Pixel `(x, y)` of a layer's arrays and the four adjacent to it in them.
    fn of(layer: &Layer, x: usize, y: usize) -> Self {
        let (w, h) = (layer.width(), layer.height());
        let at = |x: usize, y: usize| (y * w + x, layer.ray(x, y));
        Self {
            centre: at(x, y),
            right: (x + 1 < w).then(|| at(x + 1, y)),
            left: (x > 0).then(|| at(x - 1, y)),
            up: (y > 0).then(|| at(x, y - 1)),
            down: (y + 1 < h).then(|| at(x, y + 1)),
        }
    }

    /// The normal of [`normal_at`] in the layer `depth` of the raster, which holds its pixels
    /// from pixel `first` on (a band of rows: those it lacks have no depth).
    fn normal(&self, depth: &[f32], first: usize) -> Option<Vector3<f64>> {
        let at = |p: Option<(usize, Vector3<f64>)>| {
            p.and_then(|(i, ray)| {
                let d = depth.get(i.checked_sub(first)?).copied()?;
                (d > 0.0).then(|| ray * f64::from(d))
            })
        };
        let c = at(Some(self.centre))?;
        let step = |a: Option<Vector3<f64>>, b: Option<Vector3<f64>>| match (a, b) {
            (Some(a), Some(b)) => Some(a - b),
            (Some(a), None) => Some(a - c),
            (None, Some(b)) => Some(c - b),
            (None, None) => None,
        };
        let right = step(at(self.right), at(self.left))?;
        let up = step(at(self.up), at(self.down))?;
        let n = right.cross(&up);
        let len = n.norm();
        (len > 0.0 && len.is_finite()).then(|| n / len)
    }
}

/// One sample of a reference pixel.
#[derive(Clone, Copy)]
struct Sample {
    d: f64,
    w: f64,
    n: Vector3<f64>,
}

/// What one pixel's decision was.
enum Outcome {
    Kept(f32),
    Edge,
    NoSurface,
    Depth,
    Normal,
    Unsupported,
}

/// Steps 4 to 6 for the rectangle `rows` × `cols` of layer `k` (of its cut raster) with its
/// neighbours: the new depth of each pixel of the raster (0 outside the rectangle) and the counts. The neighbours
/// are drawn into bands of `band` rows of the reference (each with a row on either side, for the
/// normals), one band at a time: the bytes of the whole raster in the memory of a band.
fn refilter_one(
    layers: &[&Layer],
    k: usize,
    list: &[usize],
    [rows, cols]: Rect,
    band: usize,
    times: &RefilterTimes,
) -> (Vec<f32>, RefilterCounts) {
    let reference = layers[k];
    let (w, h) = (reference.width(), reference.height());
    // The cameras of the conflict test: the reference, then the neighbours.
    let cameras: Vec<(&Layer, Rel)> = std::iter::once(k)
        .chain(list.iter().copied())
        .map(|j| (layers[j], Rel::between(&reference.whole, &layers[j].whole)))
        .collect();
    // Only the rows with a depth of the reference are decided: the rest stay empty.
    let mut depth = vec![0f32; reference.pixels()];
    let mut counts = RefilterCounts::default();
    let own = own_rows(reference);
    let own = own.start.max(rows.start)..own.end.min(rows.end);
    for y0 in own.clone().step_by(band.max(1)) {
        let y1 = (y0 + band.max(1)).min(own.end);
        let held = y0.saturating_sub(1)..(y1 + 1).min(h);
        let drawn: Vec<Drawn> = list
            .par_iter()
            .map(|j| {
                let t = Instant::now();
                let d = draw(layers[*j], reference, held.clone());
                RefilterTimes::add(&times.draw_ns, t);
                d
            })
            .collect();
        let (d, c) = refilter_rows(reference, &drawn, &cameras, [y0..y1, cols.clone()], times);
        depth[y0 * w..y1 * w].copy_from_slice(&d);
        counts.add(&c);
    }
    (depth, counts)
}

/// The rows of a layer from its first with a depth to its last (empty: none has one).
fn own_rows(layer: &Layer) -> std::ops::Range<usize> {
    let w = layer.width().max(1);
    let has = |row: &[f32]| row.iter().any(|d| *d > 0.0);
    let first = layer.depth.chunks(w).position(has);
    let last = layer.depth.chunks(w).rposition(has);
    match (first, last) {
        (Some(a), Some(b)) => a..b + 1,
        _ => 0..0,
    }
}

/// Steps 4 to 6 for the columns `cols` of the rows `rows` of `reference` with its neighbours
/// drawn around them: each row whole, 0 outside the columns.
fn refilter_rows(
    reference: &Layer,
    drawn: &[Drawn],
    cameras: &[(&Layer, Rel)],
    [rows, cols]: Rect,
    times: &RefilterTimes,
) -> (Vec<f32>, RefilterCounts) {
    let w = reference.width();
    let cols = cols.start.min(w)..cols.end.min(w);
    let t = per_depth(&reference.whole);
    let rows: Vec<(Vec<f32>, RefilterCounts)> = rows
        .into_par_iter()
        .map(|y| {
            let started = Instant::now();
            let mut out = vec![0f32; w];
            let mut counts = RefilterCounts::default();
            let mut samples: Vec<Sample> = Vec::with_capacity(drawn.len() + 1);
            for (x, slot) in out.iter_mut().enumerate().take(cols.end).skip(cols.start) {
                let i = y * w + x;
                let own = reference.depth[i];
                if own <= 0.0 {
                    continue;
                }
                counts.input += 1;
                match pixel_outcome(reference, drawn, cameras, t, x, y, &mut samples) {
                    Outcome::Kept(d) => {
                        *slot = d;
                        counts.kept += 1;
                    }
                    Outcome::Edge => counts.edge += 1,
                    Outcome::NoSurface => counts.no_surface += 1,
                    Outcome::Depth => counts.depth += 1,
                    Outcome::Normal => counts.normal += 1,
                    Outcome::Unsupported => counts.unsupported += 1,
                }
            }
            RefilterTimes::add(&times.pixel_ns, started);
            (out, counts)
        })
        .collect();
    let mut depth = Vec::with_capacity(w * rows.len());
    let mut counts = RefilterCounts::default();
    for (row, c) in rows {
        depth.extend(row);
        counts.add(&c);
    }
    (depth, counts)
}

fn pixel_outcome(
    reference: &Layer,
    drawn: &[Drawn],
    cameras: &[(&Layer, Rel)],
    t: f64,
    x: usize,
    y: usize,
    samples: &mut Vec<Sample>,
) -> Outcome {
    let i = y * reference.width() + x;
    // One set of rays for the reference map and every layer drawn into its raster.
    let around = Around::of(reference, x, y);
    let Some(own_n) = around.normal(&reference.depth, 0) else { return Outcome::Edge };
    let own = Sample { d: f64::from(reference.depth[i]), w: f64::from(reference.weight(i)), n: own_n };
    samples.clear();
    samples.push(own);
    for layer in drawn {
        let d = layer.depth[i - layer.first];
        if d > 0.0
            && let Some(n) = around.normal(&layer.depth, layer.first)
        {
            samples.push(Sample { d: f64::from(d), w: f64::from(layer.weight[i - layer.first]), n });
        }
    }
    // Stable: equal depths keep the reference first.
    samples.sort_by(|a, b| a.d.total_cmp(&b.d));
    let ray = reference.ray(x, y);
    let filled = reference.filled[i];
    let reach = if filled { FILL_KEEP } else { KEEP } * t * own.d;
    let mut support = 0.0;
    let mut lead = 0usize;
    let mut surface = None;
    for (ci, cand) in samples.iter().enumerate() {
        // Past the keep reach of the own depth no surface keeps the pixel: the search stops (and
        // no candidate deeper is tested, nor read in the neighbours: [`parts`]).
        if cand.d > own.d && (own.d - cand.d).abs() > reach {
            return Outcome::Depth;
        }
        let tol = SUPPORT * t * cand.d;
        while lead < samples.len() && samples[lead].d < cand.d + tol {
            support += samples[lead].w;
            lead += 1;
        }
        let conflict = conflict(cameras, &ray, cand, tol, reference, own);
        if support - conflict >= 0.0 {
            surface = Some(ci);
            break;
        }
    }
    let Some(ci) = surface else { return Outcome::NoSurface };
    let s = samples[ci];
    if (own.d - s.d).abs() > reach {
        return Outcome::Depth;
    }
    if filled && own.n.dot(&s.n) < NORMAL_DOT {
        return Outcome::Normal;
    }
    // A filled pixel: the neighbours' samples within the support band (the own one left out).
    let held = |o: &Sample| (o.d - s.d).abs() < SUPPORT * t * s.d;
    let near = samples.iter().filter(|o| held(o)).count() - usize::from(held(&own));
    if (filled || support_for_all()) && near < NEIGHBOURS {
        return Outcome::Unsupported;
    }
    let band = MEAN * t * s.d;
    let (mut sum, mut sw) = (s.w * s.d, s.w);
    for o in samples[..ci].iter().rev().take_while(|o| (o.d - s.d).abs() < band) {
        sum += o.w * o.d;
        sw += o.w;
    }
    for o in samples[ci + 1..].iter().take_while(|o| (o.d - s.d).abs() < band) {
        sum += o.w * o.d;
        sw += o.w;
    }
    Outcome::Kept((sum / sw) as f32)
}

/// The weight of the cameras that see the candidate point in front of their own surface.
fn conflict(
    cameras: &[(&Layer, Rel)],
    ray: &Vector3<f64>,
    cand: &Sample,
    tol: f64,
    reference: &Layer,
    own: Sample,
) -> f64 {
    let x = ray * cand.d;
    let mut sum = 0.0;
    for (c, (layer, rel)) in cameras.iter().enumerate() {
        // The reference itself: its own pixel, depth and normal.
        let (z, s, wc, at, tc) = if c == 0 {
            (cand.d, own.d, own.w, None, per_depth(&reference.whole))
        } else {
            // A pixel outside the layer's arrays has no depth (or lies outside the raster).
            let q = rel.apply(&x);
            let Some((u, v)) = layer.whole.project(&q) else { continue };
            let Some(p) = layer.pixel(u, v) else { continue };
            let s = layer.depth[p];
            if s <= 0.0 {
                continue;
            }
            (q.z, f64::from(s), f64::from(layer.weight(p)), Some(p), per_depth(&layer.whole))
        };
        if z > s {
            continue;
        }
        // The normal is made only where the depths do not decide.
        if z > s - tol {
            let normal = match at {
                None => Some(own.n),
                // Its surface normal, turned into the reference frame.
                Some(p) => {
                    let cw = layer.width();
                    normal_at(layer, p % cw, p / cw).map(|n| rel.m.transpose() * n)
                }
            };
            if normal.is_some_and(|n| n.dot(&cand.n) > NORMAL_DOT) {
                continue;
            }
        }
        let mut weight = wc;
        if s - z > COARSE * tol {
            let r = 2.0 * (SUPPORT * tc * s) / tol - 1.0;
            if r > 1.0 {
                weight /= r;
            }
        }
        sum += weight;
    }
    sum
}

#[cfg(feature = "gpu")]
pub mod gpu;
pub mod parts;
#[cfg(test)]
mod tests;
mod wide;
