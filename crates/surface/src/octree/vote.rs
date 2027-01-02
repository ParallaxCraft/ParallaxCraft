//! The sample cubes and the signed-distance histograms of method D.
//!
//! **Cubes.** Every valid sample of every map whose point lies in the work volume makes a cube at
//! the level whose edge is at most `cube_factor` × its sample radius (the 3D spacing to its
//! neighbours), `plane_factor` times more when its 3 × 3 block lies on a plane, at the place of
//! the point. A cube that the samples of fewer than `min_cameras` physical images made is dropped.
//!
//! **Votes.** Every map votes in every cell it sees: the cell centre is projected into the map
//! and read in its depth pyramid, and the distance along the ray from the cell to the measured
//! depth is divided by the band. A cell between the camera and the band votes free space (the
//! last bin, +1); in the band the vote is split between the two nearest of [`BINS`] bin centres
//! over [−1, +1]; behind the band it votes inside (the first bin) down to `inside` cell edges
//! and 1.5 bands, or not at all (`inside` 0), and down to `inside_seen` edges in a cell that a map
//! sees through, whose first bin holds `inside_backed` of nearer inside votes, or where the deeper
//! votes weigh `inside_many` together (the deeper votes held apart until every map voted).
//! Weights: `front_weight` down to `front_until` bands behind the surface, `behind_weight` deeper,
//! each × the map's distance weight in the histogram (its pixel at the cell times its precision
//! factor against the scene's median footprint, `distance_weight`: a nearer map measures more
//! precisely, unless it errs more of its pixels; not on the deeper inside votes, which count maps).
//! Counts saturate. The maps vote in their stable order, so the sums do not depend on threads.
//! Each cell also counts the maps that agree with it, whose surface lies within its reach (the
//! band, or the cell's edge where that is more) of its centre along the ray, and the maps that see
//! through it, whose surface lies further behind; a map whose pixel is too coarse to vote in the
//! cell (faded out) counts too: the trimming keeps a vertex by them ([`OctreeParams::agrees`]).
//! Two rules (`vote_rule`):
//!
//! - **0**: the pyramid holds the nearest depth of the valid pixels below (a coarse cell is never
//!   called empty in front of a near surface), read at the nearest pixel at the level whose pixel
//!   is at most the cell's edge; the band is `sigma` × the sample radius at level 0 and the pixel
//!   footprint above; the vote fades out from 0.71 pixel at `fade[0]` to `fade[1]` × the cell's
//!   circumradius.
//! - **1**, after the reference's description (clean spec c08-surface-differences §1.2-1.3): the
//!   pyramid holds the weight-averaged depth of the valid pixels below, with twice their mean
//!   radius; a cell's vote radius R is `vote_radius` half edges; the level is the first whose
//!   pixel half-diagonal s reaches R / 4, read bilinear over the valid pixels; the band is
//!   `sigma` fine sample radii at every level; the vote fades from s = `fade[0]` R to `fade[1]`
//!   R; the front weight grows with the level (× min(4, 2^l): a coarse pixel stands for more).
//!
//! **Virtual views** (dense §5.10 "Virtual views", D19; pxc-gn4q). A fisheye or very wide photo
//! comes as the maps of several perspective views of one camera centre. Its views give one
//! sample, one vote and one count of a place, from the view that owns the place's ray ([`Owner`]:
//! a view whose raster holds the ray, then the view whose axis is closest to it, then the lower
//! view id). A map of such a view makes cubes only from the samples it owns and votes only in the
//! cells whose ray it owns, and its cubes count as its physical image's; so the counts of a cell
//! (in the band, agreeing, seeing through) and `min_cameras` are counts of physical images.

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_mvs::filter::{DepthRadius, SampleMap};
use rayon::prelude::*;

use super::tree::{Grid, corner, key, level_of};
use super::{BINS, OctreeParams};
use crate::Cancelled;

/// What method D reads of one filtered map: its view, the depth of each pixel (0: no sample)
/// and the sample radius (the 3D spacing to the adjacent samples, [`SampleMap::radius`]); for a
/// virtual view, the other views of its physical image ([`Owner`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DepthImage {
    pub view: DepthView,
    pub depth: Vec<f32>,
    pub radius: Vec<f32>,
    /// None: the one view of a photo.
    pub owner: Option<Owner>,
    /// The map's matching precision against the median map's ([`super::precision`]): its pixel
    /// counts this many times in the distance weight, at that pixel (1: the median map, and the
    /// default).
    pub precision: super::precision::Precision,
}

/// A map's place among the views of its physical image (see the module): the image's number and
/// its other views, for the owner rule.
#[derive(Clone, Debug, PartialEq)]
pub struct Owner {
    /// The number the cubes of every view of the image carry, so `min_cameras` counts the image
    /// once: the number its first view has among the maps (a photo of one view has its own).
    pub image: u32,
    pub others: Vec<OtherView>,
}

/// Another view of a map's physical image.
#[derive(Clone, Debug, PartialEq)]
pub struct OtherView {
    /// The rotation from the map's camera frame to the view's (the views share the centre).
    pub turn: Matrix3<f64>,
    /// The view at the size of its map: its calibration and its raster (its pose is not read).
    pub view: DepthView,
    /// Whether it comes before the map's view in the image's order: it owns a ray of the same
    /// axis angle.
    pub before: bool,
}

impl Owner {
    /// The owner rule of view `k` of the views of one physical image (`views`, at the size of
    /// their maps, in view order), whose first view is map number `image`; None for an image of
    /// one view.
    pub fn of_views(views: &[DepthView], k: usize, image: u32) -> Option<Self> {
        if views.len() < 2 {
            return None;
        }
        let back = parallaxcraft_mvs::view::from_physical(views.get(k)?).inverse();
        let others = views
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != k)
            .map(|(j, v)| OtherView {
                turn: (parallaxcraft_mvs::view::from_physical(v) * back).to_rotation_matrix().into_inner(),
                view: *v,
                before: j < k,
            })
            .collect();
        Some(Self { image, others })
    }

    /// Whether the map owns the ray of `p` (in its camera frame, in its raster) among the views
    /// of its image: no other view whose raster holds the ray has its axis closer to it, or as
    /// close and comes before it. The rule of `parallaxcraft_mvs::view::owner_view`, whose axis
    /// `p.z / |p|` compares here by `p.z` (the views turn `p` about the shared centre).
    pub fn owns(&self, p: &Vector3<f64>) -> bool {
        self.others.iter().all(|o| {
            let q = o.turn * p;
            let Some((u, v)) = o.view.project(&q) else { return true };
            !o.view.in_raster(u, v) || q.z < p.z || (q.z == p.z && !o.before)
        })
    }
}

impl DepthImage {
    /// The image number of this map's cubes, map number `index` among the maps: its physical
    /// image's ([`Owner::image`]), else its own.
    pub fn image(&self, index: u32) -> u32 {
        self.owner.as_ref().map_or(index, |o| o.image)
    }

    /// The map with the owner rule of its physical image's views.
    pub fn with_owner(self, owner: Option<Owner>) -> Self {
        Self { owner, ..self }
    }

    /// Whether the map owns the place of its pixel `i` (see the module): always for a photo of
    /// one view.
    fn owns_pixel(&self, i: usize) -> bool {
        let Some(o) = &self.owner else { return true };
        let w = self.view.width as usize;
        o.owns(&self.view.ray((i % w) as f64, (i / w) as f64))
    }
    /// The layers of a sample map over its whole view (pixels outside its window have none).
    pub fn of_samples(map: &SampleMap) -> Self {
        let (w, h) = (map.view.width as usize, map.view.height as usize);
        let mut depth = vec![0f32; w * h];
        let mut radius = vec![0f32; w * h];
        let [x0, y0, ww, _] = map.window.map(|v| v as usize);
        for (i, ok) in map.valid.iter().enumerate() {
            if *ok {
                let at = (y0 + i / ww) * w + x0 + i % ww;
                depth[at] = map.points[i].z as f32;
                radius[at] = map.radius[i] as f32;
            }
        }
        Self { view: map.view, depth, radius, owner: None, precision: Default::default() }
    }

    /// The layers of the window `[x0, y0, width, height]` of this image, as a view of the
    /// window's size ([`DepthImage::of_window`]).
    pub fn cropped(&self, window: [u32; 4]) -> Self {
        let [x0, y0, w, h] = window;
        let full = self.view.width as usize;
        let view = DepthView {
            width: w,
            height: h,
            cx: self.view.cx - f64::from(x0),
            cy: self.view.cy - f64::from(y0),
            ..self.view
        };
        let rows = |layer: &[f32]| -> Vec<f32> {
            (y0 as usize..(y0 + h) as usize)
                .flat_map(|y| layer[y * full + x0 as usize..][..w as usize].iter().copied())
                .collect()
        };
        Self {
            view,
            depth: rows(&self.depth),
            radius: rows(&self.radius),
            owner: self.owner.clone(),
            precision: self.precision,
        }
    }

    /// The layers of a sample map over its window only, as a view of the window's size (its
    /// principal point moved by the window's corner): a block reads the part of a map that sees
    /// it ([`super::block`]).
    pub fn of_window(map: &SampleMap) -> Self {
        let depth =
            map.points.iter().zip(&map.valid).map(|(p, ok)| if *ok { p.z as f32 } else { 0.0 }).collect();
        let radius =
            map.radius.iter().zip(&map.valid).map(|(r, ok)| if *ok { *r as f32 } else { 0.0 }).collect();
        Self::of_layers(&map.view, DepthRadius { window: map.window, depth, radius })
    }

    /// The depth and radius of a window of `view` ([`SampleMap::depth_radius`]), as a view of the
    /// window's size: [`DepthImage::of_window`] of that sample map, without making it.
    pub fn of_layers(view: &DepthView, layers: DepthRadius) -> Self {
        let [x0, y0, w, h] = layers.window;
        let view = DepthView {
            width: w,
            height: h,
            cx: view.cx - f64::from(x0),
            cy: view.cy - f64::from(y0),
            ..*view
        };
        Self { view, depth: layers.depth, radius: layers.radius, owner: None, precision: Default::default() }
    }

    /// Whether the 3 × 3 block of pixel `i` lies on a plane: all nine have a depth and the
    /// second-largest distance of the eight around it to the plane through it (its normal from
    /// the four next to it) is below half their mean distance to it.
    fn planar(&self, i: usize) -> bool {
        let w = self.view.width as usize;
        let h = self.depth.len() / w.max(1);
        let (x, y) = (i % w, i / w);
        if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
            return false;
        }
        let mut around = [Vector3::zeros(); 8];
        let mut k = 0;
        for dy in 0..3 {
            for dx in 0..3 {
                if dx == 1 && dy == 1 {
                    continue;
                }
                let j = (y + dy - 1) * w + x + dx - 1;
                if self.depth[j] <= 0.0 {
                    return false;
                }
                around[k] = self.point(j);
                k += 1;
            }
        }
        let c = self.point(i);
        // around: 0 1 2 / 3 _ 4 / 5 6 7.
        let n = (around[4] - around[3]).cross(&(around[6] - around[1]));
        let norm = n.norm();
        if norm.is_nan() || norm <= 0.0 {
            return false;
        }
        let n = n / norm;
        let mut dist = around.map(|p| n.dot(&(p - c)).abs());
        dist.sort_unstable_by(f64::total_cmp);
        let mean = around.iter().map(|p| (p - c).norm()).sum::<f64>() / 8.0;
        dist[6] < 0.5 * mean
    }

    /// The cube edge of pixel `i`: `cube_factor` × its sample radius, × `plane_factor` when its
    /// block is planar.
    fn cube_edge(&self, i: usize, params: &OctreeParams) -> f64 {
        let edge = params.cube_factor * f64::from(self.radius[i]);
        if params.plane_factor != 1.0 && self.planar(i) { edge * params.plane_factor } else { edge }
    }

    /// The point of pixel `i` in the internal frame.
    fn point(&self, i: usize) -> Vector3<f64> {
        let w = self.view.width as usize;
        let p = self.view.point((i % w) as f64, (i / w) as f64, f64::from(self.depth[i]));
        self.view.pose.camera_to_scene(&p)
    }
}

/// The cubes of one map's samples. Neighbouring samples mostly lie in the same cube (its edge is
/// one to two sample radii, twice that on a plane), so each cube is held once, not once a sample
/// (pxc-q3eb: 0.45 cubes a sample on gopro-415).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapCubes {
    /// The physical image of the map ([`DepthImage::image`]).
    pub image: u32,
    /// The distinct cube keys, sorted.
    pub keys: Vec<u64>,
    /// The samples that made them.
    pub samples: u64,
    /// The deepest level of the cubes (0: none).
    pub deepest: u32,
}

impl MapCubes {
    /// The `(key, image)` pairs.
    pub fn pairs(self) -> impl Iterator<Item = (u64, u32)> {
        let image = self.image;
        self.keys.into_iter().map(move |k| (k, image))
    }
}

/// The distinct cubes of the in-volume samples of one map: `(key, image)` pairs.
pub fn cubes(
    map: &DepthImage,
    image: u32,
    lattice: &Lattice,
    depth: u32,
    root: f64,
    extent: [u32; 3],
    params: &OctreeParams,
) -> impl Iterator<Item = (u64, u32)> + use<> {
    cubes_where(map, image, lattice, depth, root, extent, params, &|_| true).pairs()
}

/// [`cubes`] of the samples whose finest cell (coordinates at `depth`) passes `keep`.
#[allow(clippy::too_many_arguments)]
pub fn cubes_where(
    map: &DepthImage,
    image: u32,
    lattice: &Lattice,
    depth: u32,
    root: f64,
    extent: [u32; 3],
    params: &OctreeParams,
    keep: &(dyn Fn([u32; 3]) -> bool + Sync),
) -> MapCubes {
    let (mut keys, mut samples, mut deepest) = (Vec::new(), 0u64, 0);
    let scale = f64::from(1u32 << depth);
    for i in (0..map.depth.len()).filter(|i| map.depth[*i] > 0.0 && map.owns_pixel(*i)) {
        let g = lattice.to_lattice(&map.point(i));
        if (0..3).any(|a| !(g[a] >= 0.0 && g[a] < f64::from(extent[a]))) {
            continue;
        }
        let fine = [0, 1, 2].map(|a| (g[a] as u32).min((scale as u32).saturating_sub(1)));
        if !keep(fine) {
            continue;
        }
        let l = cube_level(map.cube_edge(i, params), root, depth);
        deepest = deepest.max(l);
        let s = depth - l;
        samples += 1;
        // The next pixel is mostly in the same cube: fewer keys to sort.
        let k = key(l, fine.map(|v| v >> s));
        if keys.last() != Some(&k) {
            keys.push(k);
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys.shrink_to_fit();
    MapCubes { image, keys, samples, deepest }
}

/// The level of a cube whose edge is at most `edge` (model units) under a root of `root`.
pub fn cube_level(edge: f64, root: f64, depth: u32) -> u32 {
    if !(edge.is_finite() && edge > 0.0) {
        return depth;
    }
    let l = (root / edge).log2().ceil();
    if l.is_finite() { (l.max(0.0) as u32).min(depth) } else { depth }
}

/// The deepest level the samples of a map ask for.
pub fn deepest(map: &DepthImage, lattice: &Lattice, root: f64, cap: u32, params: &OctreeParams) -> u32 {
    let mut deepest = 0;
    for i in (0..map.depth.len()).filter(|i| map.depth[*i] > 0.0 && map.owns_pixel(*i)) {
        if lattice.inside(&map.point(i)) {
            deepest = deepest.max(cube_level(map.cube_edge(i, params), root, cap));
        }
    }
    deepest
}

/// The depth pyramid of one map. Level 0 is the map itself (its layers are not copied). With the
/// reference rule ([`OctreeParams::vote_rule`] 1) a pixel above holds the weight-averaged mean of
/// the valid depths of its 2 × 2 pixels, its radius twice their mean radius and its weight their
/// sum; else the nearest valid depth (so a coarse cell is never called empty in front of a near
/// surface) and no radius. 0: no depth.
#[derive(Clone, Debug)]
pub struct Pyramid {
    pub levels: Vec<PyramidLevel>,
}

/// One level of a [`Pyramid`].
#[derive(Clone, Debug, Default)]
pub struct PyramidLevel {
    pub width: u32,
    pub height: u32,
    pub depth: Vec<f32>,
    pub radius: Vec<f32>,
}

impl Pyramid {
    pub fn new(map: &DepthImage, mean: bool) -> Self {
        let (w, h) = (map.view.width, map.view.height);
        let mut levels = vec![PyramidLevel { width: w, height: h, ..PyramidLevel::default() }];
        let mut weight: Vec<f32> =
            if mean { map.depth.iter().map(|d| f32::from(*d > 0.0)).collect() } else { vec![] };
        while let Some(top) = levels.last()
            && (top.width > 1 || top.height > 1)
        {
            let (pw, ph) = (top.width, top.height);
            let (depth, radius): (&[f32], &[f32]) =
                if levels.len() == 1 { (&map.depth, &map.radius) } else { (&top.depth, &top.radius) };
            let (nw, nh) = (pw.div_ceil(2), ph.div_ceil(2));
            let n = (nw * nh) as usize;
            let mut next = PyramidLevel {
                width: nw,
                height: nh,
                depth: vec![0f32; n],
                radius: if mean { vec![0f32; n] } else { vec![] },
            };
            let mut next_weight = if mean { vec![0f32; n] } else { vec![] };
            for y in 0..nh {
                for x in 0..nw {
                    let at = (y * nw + x) as usize;
                    let (mut best, mut sw, mut sd, mut sr) = (0f32, 0f32, 0f32, 0f32);
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = (2 * x + dx, 2 * y + dy);
                        if sx < pw && sy < ph {
                            let i = (sy * pw + sx) as usize;
                            let v = depth[i];
                            if v > 0.0 {
                                if best == 0.0 || v < best {
                                    best = v;
                                }
                                if mean {
                                    sw += weight[i];
                                    sd += weight[i] * v;
                                    sr += weight[i] * radius[i];
                                }
                            }
                        }
                    }
                    if mean {
                        if sw > 0.0 {
                            next.depth[at] = sd / sw;
                            next.radius[at] = 2.0 * sr / sw;
                            next_weight[at] = sw.min(255.0);
                        }
                    } else {
                        next.depth[at] = best;
                    }
                }
            }
            weight = next_weight;
            levels.push(next);
        }
        Self { levels }
    }

    /// The depth and radius at level `l` (`map`: the map of level 0), bilinear over the valid
    /// pixels among the four around `(x, y)` (pixel centres on whole numbers); none valid: `None`.
    fn bilinear(&self, map: &DepthImage, l: usize, x: f64, y: f64) -> Option<(f64, f64)> {
        let lv = &self.levels[l];
        let (depth, radius): (&[f32], &[f32]) =
            if l == 0 { (&map.depth, &map.radius) } else { (&lv.depth, &lv.radius) };
        let (w, h) = (i64::from(lv.width), i64::from(lv.height));
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (mut sw, mut sd, mut sr) = (0.0, 0.0, 0.0);
        for (dx, dy, wt) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let (px, py) = (x0 + dx, y0 + dy);
            if px < 0 || py < 0 || px >= w || py >= h || wt <= 0.0 {
                continue;
            }
            let i = (py * w + px) as usize;
            let d = f64::from(depth[i]);
            if d > 0.0 {
                sw += wt;
                sd += wt * d;
                sr += wt * f64::from(radius[i]);
            }
        }
        (sw > 0.0).then_some((sd / sw, sr / sw))
    }
}

/// The votes of every cell of the finest grid.
#[derive(Clone, Debug, Default)]
pub struct Votes {
    pub hist: Vec<[f32; BINS]>,
    /// The maps that voted in the band (not free space), saturating.
    pub band: Vec<u8>,
    /// The maps that agree with the cell and that see through it ([`Seen`]), saturating.
    pub agree: Vec<u8>,
    pub through: Vec<u8>,
}

/// What the maps say of one cell beside its histogram, each a count of maps, saturating: in the
/// band; agreeing (their surface within the cell's reach, the band or its edge where that is
/// more, of its centre along the ray); seeing through it (their surface further behind).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seen {
    pub band: u8,
    pub agree: u8,
    pub through: u8,
}

impl Seen {
    /// Counts one map whose surface lies `along` behind the cell's centre on the ray (negative: in
    /// front), with the band `band` and the cell's edge `edge` (model units).
    fn count(&mut self, along: f64, band: f64, edge: f64) {
        let reach = band.max(edge);
        if along.abs() <= reach {
            self.agree = self.agree.saturating_add(1);
        } else if along > reach {
            self.through = self.through.saturating_add(1);
        }
    }
}

/// The bin centres, evenly over [−1, +1] with both ends.
pub fn centres() -> [f32; BINS] {
    std::array::from_fn(|i| -1.0 + 2.0 * i as f32 / (BINS - 1) as f32)
}

/// The votes of all maps in every cell of `grid`.
pub fn vote(
    grid: &Grid,
    lattice: &Lattice,
    maps: &[DepthImage],
    pyramids: &[Pyramid],
    params: &OctreeParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Votes, Cancelled> {
    vote_keys(&grid.keys, grid.depth, lattice, maps, pyramids, params, cancel)
}

/// The votes of all maps in each cell of `keys` (of a tree of `depth` levels).
pub fn vote_keys(
    keys: &[u64],
    depth: u32,
    lattice: &Lattice,
    maps: &[DepthImage],
    pyramids: &[Pyramid],
    params: &OctreeParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Votes, Cancelled> {
    const CHUNK: usize = 1 << 14;
    let n = keys.len();
    let mut hist = vec![[0f32; BINS]; n];
    let mut seen = vec![Seen::default(); n];
    hist.par_chunks_mut(CHUNK).zip(seen.par_chunks_mut(CHUNK)).enumerate().try_for_each(|(ci, (h, b))| {
        if cancel() {
            return Err(Cancelled);
        }
        for (k, (hc, bc)) in h.iter_mut().zip(b.iter_mut()).enumerate() {
            let key = keys[ci * CHUNK + k];
            let size = 1u32 << (depth - level_of(key));
            let half = f64::from(size) / 2.0;
            let g = corner(key, depth).map(|v| f64::from(v) + half);
            let x = lattice.to_internal(&Vector3::from(g));
            let edge = lattice.cell * f64::from(size);
            let mut deep = 0f32;
            for (map, pyr) in maps.iter().zip(pyramids) {
                if params.vote_rule == 1 {
                    vote_reference(map, pyr, &x, edge, params, hc, bc, &mut deep);
                } else {
                    vote_one(map, pyr, &x, edge, edge * 3f64.sqrt() / 2.0, params, hc, bc, &mut deep);
                }
            }
            // The deeper inside votes count where a map sees through the cell, where near inside
            // votes back them, or where many maps put the cell behind their surface.
            if deep > 0.0 && (bc.through > 0 || backed(hc[0], params) || many(deep, params)) {
                hc[0] = (hc[0] + deep).min(params.saturation);
            }
        }
        Ok(())
    })?;
    let band = seen.iter().map(|s| s.band).collect();
    let agree = seen.iter().map(|s| s.agree).collect();
    let through = seen.iter().map(|s| s.through).collect();
    Ok(Votes { hist, band, agree, through })
}

/// Whether a cell's first bin, `first`, backs the deeper inside votes ([`OctreeParams::inside_backed`]).
fn backed(first: f32, params: &OctreeParams) -> bool {
    params.inside_backed > 0.0 && f64::from(first) >= params.inside_backed
}

/// Whether the deeper inside votes of a cell, `deep`, are many ([`OctreeParams::inside_many`]).
fn many(deep: f32, params: &OctreeParams) -> bool {
    params.inside_many > 0.0 && f64::from(deep) >= params.inside_many
}

/// Adds a vote at `t` (the distance in bands, + in front) of `weight`: the last bin in front of
/// the band, split between the two nearest bins in it, the first behind it.
fn add_vote(hist: &mut [f32; BINS], t: f64, weight: f32, sat: f32) {
    let pos = ((t.clamp(-1.0, 1.0) + 1.0) / 2.0 * (BINS - 1) as f64) as f32;
    let lo = (pos.floor() as usize).min(BINS - 1);
    let hi = (lo + 1).min(BINS - 1);
    let frac = pos - lo as f32;
    hist[lo] = (hist[lo] + weight * (1.0 - frac)).min(sat);
    if hi != lo {
        hist[hi] = (hist[hi] + weight * frac).min(sat);
    }
}

/// One map's vote in one cell by the reference rule ([`OctreeParams::vote_rule`] 1): the cell's
/// vote radius R is `vote_radius` half edges; the map is read at the first pyramid level whose
/// pixel half-diagonal s reaches a quarter of R, bilinear over the valid pixels; the band is
/// `sigma` fine sample radii at every level; no vote when s passes `fade[1]` × R, a full vote up
/// to `fade[0]` × R; the front weight holds down to `front_until` bands behind the surface and
/// grows with the level (× min(4, 2^l)); behind the band the cell votes inside down to `inside`
/// cell edges and 1.5 bands, and to `inside_seen` edges into `deep` (counted when a map sees
/// through the cell).
#[allow(clippy::too_many_arguments)]
fn vote_reference(
    map: &DepthImage,
    pyr: &Pyramid,
    x: &Vector3<f64>,
    edge: f64,
    params: &OctreeParams,
    hist: &mut [f32; BINS],
    seen: &mut Seen,
    deep: &mut f32,
) {
    let view = &map.view;
    let xc = view.pose.scene_to_camera(x);
    let Some((u, v)) = view.project(&xc) else { return };
    if !view.in_raster(u, v) || xc.z <= 0.0 || map.owner.as_ref().is_some_and(|o| !o.owns(&xc)) {
        return;
    }
    let focal = (view.fx * view.fy).sqrt();
    let r = params.vote_radius * edge / 2.0;
    let top = pyr.levels.len() - 1;
    let mut level = 0usize;
    let mut s = std::f64::consts::FRAC_1_SQRT_2 * xc.z / focal;
    while level < top && 4.0 * s < r {
        level += 1;
        s *= 2.0;
    }
    let ratio = s / r;
    let fade = ((params.fade[1] - ratio) / (params.fade[1] - params.fade[0])).clamp(0.0, 1.0);
    let scale = f64::from(1u32 << level);
    let Some((d, rho)) = pyr.bilinear(map, level, (u + 0.5) / scale - 0.5, (v + 0.5) / scale - 0.5) else {
        return;
    };
    let band = params.sigma * rho / scale;
    if band.is_nan() || band <= 0.0 {
        return;
    }
    let ray = view.ray(u, v).norm();
    let t = (d - xc.z) * ray / band;
    // A map whose pixel is too coarse to vote in the cell still agrees with it or sees through it.
    seen.count(t * band, band, edge);
    if fade <= 0.0 {
        return;
    }
    let behind = Behind::of(params, t, band, edge);
    if behind == Behind::Out {
        return;
    }
    let fade = fade as f32;
    if behind == Behind::Deep {
        *deep += params.behind_weight * fade;
        return;
    }
    let weight = if t > -params.front_until {
        params.front_weight * (1u32 << level.min(2)) as f32
    } else {
        params.behind_weight
    } * fade
        * distance_factor(params, precise_pixel(map, xc.z / focal));
    add_vote(hist, t, weight, params.saturation);
    if t.abs() <= 1.0 {
        seen.band = seen.band.saturating_add(1);
    }
}

/// The median over `maps` of each map's median pixel (its median depth over its focal length):
/// a footprint for [`OctreeParams::footprint`] where no plan gives one (tests and trials).
pub fn median_pixel(maps: &[DepthImage]) -> f64 {
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    median(
        maps.iter()
            .map(|m| {
                let depth = median(m.depth.iter().filter(|d| **d > 0.0).map(|d| f64::from(*d)).collect());
                depth / (m.view.fx * m.view.fy).sqrt()
            })
            .collect(),
    )
}

/// The distance weight of a map's vote whose pixel at the cell is `pixel` (model units):
/// (footprint / pixel)^`distance_weight`, clamped to [1/8, 8] ([`OctreeParams::distance_weight`]).
/// A map's pixel at a cell times its precision factor there ([`DepthImage::precision`]).
fn precise_pixel(map: &DepthImage, pixel: f64) -> f64 {
    pixel * f64::from(map.precision.at(pixel as f32))
}

fn distance_factor(params: &OctreeParams, pixel: f64) -> f32 {
    if params.distance_weight <= 0.0 || params.footprint <= 0.0 || pixel <= 0.0 {
        return 1.0;
    }
    (params.footprint / pixel).powf(params.distance_weight).clamp(0.125, 8.0) as f32
}

/// Where a cell lies for a map's inside vote, at `t` bands of `band` in front of the map's surface:
/// in front of the surface or within `inside` edges and 1.5 bands behind it (`Near`), down to
/// `inside_seen` edges and 1.5 bands (`Deep`: counted only where a map sees through the cell), or
/// further (`Out`: no vote).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Behind {
    Near,
    Deep,
    Out,
}

impl Behind {
    fn of(params: &OctreeParams, t: f64, band: f64, edge: f64) -> Self {
        if t >= -1.0 {
            return Self::Near;
        }
        if params.inside <= 0.0 {
            return Self::Out;
        }
        let depth = -(t + 1.5) * band;
        if depth <= params.inside * edge {
            Self::Near
        } else if depth <= params.inside_seen * edge {
            Self::Deep
        } else {
            Self::Out
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vote_one(
    map: &DepthImage,
    pyr: &Pyramid,
    x: &Vector3<f64>,
    edge: f64,
    rv: f64,
    params: &OctreeParams,
    hist: &mut [f32; BINS],
    seen: &mut Seen,
    deep: &mut f32,
) {
    let view = &map.view;
    let xc = view.pose.scene_to_camera(x);
    let Some((u, v)) = view.project(&xc) else { return };
    if !view.in_raster(u, v) || map.owner.as_ref().is_some_and(|o| !o.owns(&xc)) {
        return;
    }
    let focal = (view.fx * view.fy).sqrt();
    let f0 = xc.z / focal;
    let top = pyr.levels.len() - 1;
    let level = if edge > f0 { ((edge / f0).log2().floor() as usize).min(top) } else { 0 };
    let s = f64::from(1u32 << level);
    let lv = &pyr.levels[level];
    let (w, h) = (lv.width, lv.height);
    let depth: &[f32] = if level == 0 { &map.depth } else { &lv.depth };
    let px = (((u + 0.5) / s - 0.5).round().max(0.0) as u32).min(w - 1);
    let py = (((v + 0.5) / s - 0.5).round().max(0.0) as u32).min(h - 1);
    let d = f64::from(depth[(py * w + px) as usize]);
    if d <= 0.0 {
        return;
    }
    let pixel = d / focal * s;
    let ratio = 0.71 * pixel / rv;
    let fade = ((params.fade[1] - ratio) / (params.fade[1] - params.fade[0])).clamp(0.0, 1.0);
    let radius = if level == 0 { f64::from(map.radius[(py * w + px) as usize]).max(pixel) } else { pixel };
    let ray = view.ray(u, v).norm();
    let t = (d - xc.z) * ray / (params.sigma * radius);
    // A map whose pixel is too coarse to vote in the cell still agrees with it or sees through it.
    seen.count((d - xc.z) * ray, params.sigma * radius, edge);
    if fade <= 0.0 {
        return;
    }
    let fade = fade as f32;
    let dw = distance_factor(params, precise_pixel(map, f0));
    let sat = params.saturation;
    if t > 1.0 {
        let last = &mut hist[BINS - 1];
        *last = (*last + params.front_weight * fade * dw).min(sat);
        return;
    }
    // Behind the band: inside, down to `inside` cell edges and 1.5 bands (none when 0).
    match Behind::of(params, t, params.sigma * radius, edge) {
        Behind::Near => {}
        Behind::Deep => {
            *deep += params.behind_weight * fade;
            return;
        }
        Behind::Out => return,
    }
    let weight =
        if t >= -params.front_until { params.front_weight } else { params.behind_weight } * fade * dw;
    let in_band = t >= -1.0;
    add_vote(hist, t, weight, sat);
    if in_band {
        seen.band = seen.band.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use parallaxcraft_artifact::depth::VolumeBox;
    use parallaxcraft_artifact::surface::CandidatesHeader;
    use parallaxcraft_mvs::DepthParams;

    use super::*;
    use crate::octree::Prepared;
    use crate::tests::{frame, maps, plane};

    /// A map agrees with a cell its surface passes within the cell's reach of (the band, or the
    /// edge of a coarse cell), sees through a cell its surface lies further behind, and neither
    /// for a cell behind its surface: the evidence by which the trimming leaves a hole open
    /// (pxc-g952). Five cameras at z = 0 see a plane at z = 4; the volume reaches far in front of
    /// it.
    #[test]
    fn maps_agree_at_their_surface_and_see_through_the_cells_in_front_of_it() -> Result<(), String> {
        let mut scene = plane(4.0, 0.0, 5);
        scene.volume = VolumeBox::axis_aligned([-1.5, -1.0, 1.5], [1.5, 1.0, 4.75]);
        let truths = maps(&scene, &DepthParams::default())?;
        let images: Vec<DepthImage> = truths.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        let params = OctreeParams::default();
        let header = CandidatesHeader {
            frame: frame(),
            work_volume: scene.volume,
            resolution: 0.05,
            kernel: "test".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let p = Prepared::new(&images, header, &params, &|| false).map_err(|e| e.to_string())?;
        let pyramids: Vec<Pyramid> = images.iter().map(|m| Pyramid::new(m, params.vote_rule == 1)).collect();
        let votes =
            vote(&p.fine, &p.lattice, &images, &pyramids, &params, &|| false).map_err(|_| "cancelled")?;
        // No band is wider than sigma of the largest sample radius.
        let band =
            params.sigma * f64::from(images.iter().flat_map(|m| &m.radius).fold(0f32, |a, r| a.max(*r)));
        let (mut on, mut on_agreed, mut front, mut front_seen) = (0, 0, 0, 0);
        for (i, k) in p.fine.keys.iter().enumerate() {
            let size = 1u32 << (p.fine.depth - level_of(*k));
            let g = corner(*k, p.fine.depth).map(|c| f64::from(c) + f64::from(size) / 2.0);
            let z = p.lattice.to_internal(&Vector3::from(g)).z;
            let edge = p.lattice.cell * f64::from(size);
            let (agree, through) = (votes.agree[i], votes.through[i]);
            if (z - 4.0).abs() < 0.05 {
                on += 1;
                on_agreed += usize::from(agree >= 3);
                assert_eq!(through, 0, "a cell on the surface seen through at z {z}");
            } else if z < 4.0 - band.max(edge) - 0.05 {
                front += 1;
                assert_eq!(agree, 0, "a cell {} in front of the surface agreed at z {z}", 4.0 - z);
                // Every map that votes in it votes free space and sees through it.
                if votes.hist[i].iter().any(|c| *c > 0.0) {
                    front_seen += 1;
                    assert!(
                        through > 0 && !params.agrees(agree, through),
                        "z {z}: {through} maps saw through"
                    );
                }
            } else if z > 4.05 {
                assert_eq!(through, 0, "a cell behind the surface seen through at z {z}");
            }
        }
        assert!(on > 50 && front > 10, "cells on the plane {on}, in front {front}");
        assert!(on_agreed as f64 > 0.9 * on as f64, "{on_agreed} of {on} cells on the plane agreed");
        assert!(front_seen > 10, "{front_seen} of {front} cells in front voted in");
        Ok(())
    }

    /// The views of one photo count as one image (dense §5.10 "Virtual views"; pxc-gn4q): the
    /// first of three cameras over a plane comes as two views turned 15° to each side about its
    /// centre, each with the true depth of all its pixels, so both have depth where they overlap.
    /// With the owner rule no cell counts more maps in the band, agreeing or seeing through than
    /// the three photos, and the two views alone keep no cube (`min_cameras` 2); without it the
    /// overlap counts the photo twice. Catches a view that votes or makes cubes as an image.
    #[test]
    fn the_views_of_one_photo_vote_and_make_cubes_as_one_image() -> Result<(), String> {
        use nalgebra::UnitQuaternion;

        use crate::tests::{truth_of_view, turned_views};

        let scene = plane(4.0, 0.0, 3);
        let dp = DepthParams::default();
        let turns =
            [-15f64, 15.0].map(|a| UnitQuaternion::from_axis_angle(&Vector3::y_axis(), a.to_radians()));
        let views = turned_views(&scene.cameras[0], &turns)?;
        let mut plain = Vec::new();
        for v in &views {
            plain.push(DepthImage::of_samples(&truth_of_view(&scene, *v, &dp)?.map));
        }
        plain.extend(maps(&scene, &dp)?[1..].iter().map(|t| DepthImage::of_samples(&t.map)));
        let owned: Vec<DepthImage> = plain
            .iter()
            .enumerate()
            .map(|(k, m)| m.clone().with_owner(Owner::of_views(&views, k, 0).filter(|_| k < 2)))
            .collect();
        let params = OctreeParams::default();
        let header = CandidatesHeader {
            frame: frame(),
            work_volume: scene.volume,
            resolution: 0.05,
            kernel: "test".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let never = || false;
        let p = Prepared::new(&plain, header.clone(), &params, &never).map_err(|e| e.to_string())?;
        let most = |maps: &[DepthImage]| -> Result<[u8; 3], String> {
            let pyramids: Vec<Pyramid> =
                maps.iter().map(|m| Pyramid::new(m, params.vote_rule == 1)).collect();
            let v = vote(&p.fine, &p.lattice, maps, &pyramids, &params, &never).map_err(|_| "cancelled")?;
            let top = |c: &[u8]| c.iter().copied().max().unwrap_or(0);
            Ok([top(&v.band), top(&v.agree), top(&v.through)])
        };
        assert_eq!(most(&owned)?, [3, 3, 0], "the most maps of a cell, by the owner rule");
        assert_eq!(most(&plain)?[..2], [4, 4], "the most maps of a cell, each view an image");
        let kept = |maps: &[DepthImage]| -> Result<u64, String> {
            let p = Prepared::new(maps, header.clone(), &params, &never).map_err(|e| e.to_string())?;
            Ok(p.report().cubes_kept)
        };
        assert_eq!(kept(&owned[..2])?, 0, "the views of one photo kept cubes");
        assert!(kept(&plain[..2])? > 0, "two views as two images keep cubes");
        Ok(())
    }

    /// The inside votes deeper than `inside` edges (down to `inside_seen`) count only in a cell that
    /// a map sees through (pxc-j862): behind a plane that every map sees they change nothing; with
    /// one more map whose surface lies far behind (seeing through the space behind the plane) they
    /// add to the first bin of cells it sees through, and of no other cell.
    #[test]
    fn deeper_inside_votes_count_only_where_a_map_sees_through() -> Result<(), String> {
        let mut near = plane(4.0, 0.0, 5);
        near.volume = VolumeBox::axis_aligned([-1.5, -1.0, 3.25], [1.5, 1.0, 5.75]);
        let mut images: Vec<DepthImage> =
            maps(&near, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        // Half an edge of plain inside votes, so the deeper ones start within the volume's coarse cells.
        let base = OctreeParams {
            inside: 0.5,
            inside_seen: 0.0,
            inside_backed: 0.0,
            inside_many: 0.0,
            ..OctreeParams::default()
        };
        let deeper = OctreeParams { inside_seen: 8.0, ..base };
        let header = CandidatesHeader {
            frame: frame(),
            work_volume: near.volume,
            resolution: 0.05,
            kernel: "test".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let votes_of = |images: &[DepthImage], params: &OctreeParams| -> Result<(Votes, usize), String> {
            let p = Prepared::new(images, header.clone(), params, &|| false).map_err(|e| e.to_string())?;
            let pyramids: Vec<Pyramid> = images.iter().map(|m| Pyramid::new(m, true)).collect();
            let v =
                vote(&p.fine, &p.lattice, images, &pyramids, params, &|| false).map_err(|_| "cancelled")?;
            Ok((v, p.fine.len()))
        };
        let (a, _) = votes_of(&images, &base)?;
        let (b, _) = votes_of(&images, &deeper)?;
        assert_eq!(a.hist, b.hist, "deeper inside votes counted behind a plane no map sees through");
        let far = plane(9.0, 0.0, 1);
        images.extend(maps(&far, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)));
        let (a, n) = votes_of(&images, &base)?;
        let (b, _) = votes_of(&images, &deeper)?;
        let mut more = 0;
        for i in 0..n {
            if a.hist[i] != b.hist[i] {
                assert!(b.through[i] > 0, "cell {i}: deeper inside votes where no map sees through");
                assert!(
                    b.hist[i][0] > a.hist[i][0] && b.hist[i][1..] == a.hist[i][1..],
                    "cell {i}: not the first bin"
                );
                more += 1;
            }
        }
        assert!(more > 0, "no cell seen through took the deeper inside votes");
        Ok(())
    }

    /// Behind two planes a little apart that no map sees through, the deeper inside votes count with
    /// `inside_backed` (pxc-ybwq) only in cells whose first bin nearer inside votes already fill to
    /// it: the inside they back grows, the space behind it that only deep votes reach stays empty.
    #[test]
    fn deeper_inside_votes_count_where_nearer_inside_votes_back_them() -> Result<(), String> {
        let mut near = plane(4.0, 0.0, 5);
        near.volume = VolumeBox::axis_aligned([-1.5, -1.0, 3.25], [1.5, 1.0, 5.75]);
        let mut images: Vec<DepthImage> =
            maps(&near, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        // Two maps read the surface a little further back: their nearer inside votes back the
        // deeper ones of the others behind it; no map sees through that space.
        let back = plane(4.5, 0.0, 2);
        images.extend(maps(&back, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)));
        let seen = OctreeParams {
            inside: 0.5,
            inside_seen: 8.0,
            inside_backed: 0.0,
            inside_many: 0.0,
            ..OctreeParams::default()
        };
        let backed = OctreeParams { inside_backed: 0.5, ..seen };
        let header = CandidatesHeader {
            frame: frame(),
            work_volume: near.volume,
            resolution: 0.05,
            kernel: "test".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let p = Prepared::new(&images, header, &seen, &|| false).map_err(|e| e.to_string())?;
        let pyramids: Vec<Pyramid> = images.iter().map(|m| Pyramid::new(m, true)).collect();
        let votes = |params: &OctreeParams| {
            vote(&p.fine, &p.lattice, &images, &pyramids, params, &|| false)
                .map_err(|_| "cancelled".to_string())
        };
        let (a, b) = (votes(&seen)?, votes(&backed)?);
        let (mut more, mut deep_only) = (0, 0);
        for i in 0..p.fine.len() {
            if a.hist[i] != b.hist[i] {
                assert!(
                    a.hist[i][0] >= 0.5,
                    "cell {i}: deeper inside votes without nearer ones backing them"
                );
                assert!(
                    b.hist[i][0] > a.hist[i][0] && b.hist[i][1..] == a.hist[i][1..],
                    "cell {i}: not the first bin"
                );
                more += 1;
            } else if a.hist[i].iter().all(|v| *v == 0.0) && a.through[i] == 0 && a.agree[i] == 0 {
                deep_only += 1;
            }
        }
        assert!(more > 0, "no backed cell took the deeper inside votes");
        assert!(deep_only > 0, "no cell behind the inside that only deeper votes reach");
        Ok(())
    }

    /// With `inside_many` (pxc-ljw9) the deeper inside votes count also in cells no map sees through
    /// and no nearer vote backs, where they weigh that much together: behind a plane that five maps
    /// see, a threshold of three counts them in the first bin, one above the five maps counts none.
    #[test]
    fn deeper_inside_votes_count_where_many_maps_cast_them() -> Result<(), String> {
        let mut near = plane(4.0, 0.0, 5);
        near.volume = VolumeBox::axis_aligned([-1.5, -1.0, 3.25], [1.5, 1.0, 5.75]);
        let images: Vec<DepthImage> =
            maps(&near, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        let off = OctreeParams {
            inside: 0.5,
            inside_seen: 8.0,
            inside_backed: 0.0,
            inside_many: 0.0,
            ..OctreeParams::default()
        };
        let header = CandidatesHeader {
            frame: frame(),
            work_volume: near.volume,
            resolution: 0.05,
            kernel: "test".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let p = Prepared::new(&images, header, &off, &|| false).map_err(|e| e.to_string())?;
        let pyramids: Vec<Pyramid> = images.iter().map(|m| Pyramid::new(m, true)).collect();
        let votes = |params: &OctreeParams| {
            vote(&p.fine, &p.lattice, &images, &pyramids, params, &|| false)
                .map_err(|_| "cancelled".to_string())
        };
        let a = votes(&off)?;
        let few = votes(&OctreeParams { inside_many: 6.0, ..off })?;
        assert_eq!(a.hist, few.hist, "deeper inside votes of five maps counted at a threshold of six");
        let b = votes(&OctreeParams { inside_many: 3.0, ..off })?;
        let mut more = 0;
        for i in 0..p.fine.len() {
            if a.hist[i] != b.hist[i] {
                assert_eq!(b.through[i], 0, "cell {i}: a map sees through the plane");
                assert!(
                    b.hist[i][0] > a.hist[i][0] && b.hist[i][1..] == a.hist[i][1..],
                    "cell {i}: not the first bin"
                );
                more += 1;
            }
        }
        assert!(more > 0, "no cell took the deeper inside votes of many maps");
        Ok(())
    }

    /// The distance weight (pxc-vnaz): three cameras at z = 0 measure a plane at z = 4 0.3 too deep
    /// (within their band), one at z = 2.5 measures it right. With every map alike the far maps pull
    /// the zero level toward their depth; with the weight on, the near map's finer pixels hold it at
    /// the plane. The zero level is read on a column of cells of 4 finest edges (where the far maps'
    /// pixels vote) through the plane's centre, from the weighted mean of each cell's bins. Catches
    /// a weight that does not follow the pixel.
    #[test]
    fn nearer_maps_outweigh_far_maps_with_the_distance_weight() -> Result<(), String> {
        use parallaxcraft_mvs::testkit::TestCamera;

        use crate::tests::truth_map;

        let mut scene = plane(4.0, 0.0, 3);
        scene.volume = VolumeBox::axis_aligned([-0.5, -0.5, 3.5], [0.5, 0.5, 4.5]);
        let dp = DepthParams::default();
        let mut images: Vec<DepthImage> =
            maps(&scene, &dp)?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        for m in &mut images {
            m.depth.iter_mut().filter(|d| **d > 0.0).for_each(|d| *d += 0.3);
        }
        {
            let c = Vector3::new(0.0, 0.0, 2.5);
            let cam = TestCamera::look_at(c, c + Vector3::z(), Vector3::new(0.0, -1.0, 0.0), 40.0, 48, 36);
            images.push(DepthImage::of_samples(&truth_map(&scene, &cam, &dp)?.map));
        }
        let off = OctreeParams { distance_weight: 0.0, footprint: 0.06, ..OctreeParams::default() };
        let header = CandidatesHeader {
            frame: frame(),
            work_volume: scene.volume,
            resolution: 0.05,
            kernel: "test".into(),
            params: BTreeMap::new(),
            rejected: 0,
            voxels: None,
            pieces: None,
        };
        let p = Prepared::new(&images, header, &off, &|| false).map_err(|e| e.to_string())?;
        let pyramids: Vec<Pyramid> = images.iter().map(|m| Pyramid::new(m, true)).collect();
        let centres = centres();
        // A column of cells of 4 finest edges through the plane's centre, from z = 3.6 to 4.6.
        let level = p.fine.depth - 2;
        let g0 = p.lattice.to_lattice(&Vector3::new(0.0, 0.0, 3.6)) / 4.0;
        let steps = (1.0 / (4.0 * p.lattice.cell)).ceil() as u32;
        let keys: Vec<u64> =
            (0..steps).map(|i| key(level, [g0.x as u32, g0.y as u32, g0.z as u32 + i])).collect();
        let zero = |maps: &[DepthImage], params: &OctreeParams| -> Result<f64, String> {
            let votes = vote_keys(&keys, p.fine.depth, &p.lattice, maps, &pyramids, params, &|| false)
                .map_err(|_| "cancelled".to_string())?;
            let column: Vec<(f64, f64)> = keys
                .iter()
                .zip(&votes.hist)
                .filter_map(|(k, h)| {
                    let g = corner(*k, p.fine.depth).map(|c| f64::from(c) + 2.0);
                    let total: f32 = h.iter().sum();
                    let mean = h.iter().zip(&centres).map(|(c, t)| c * t).sum::<f32>() / total;
                    (total > 0.0).then(|| (p.lattice.to_internal(&Vector3::from(g)).z, f64::from(mean)))
                })
                .collect();
            column
                .windows(2)
                .find(|w| w[0].1 > 0.0 && w[1].1 <= 0.0)
                .map(|w| w[0].0 + (w[1].0 - w[0].0) * w[0].1 / (w[0].1 - w[1].1))
                .ok_or_else(|| format!("no zero level on the column {column:?}"))
        };
        let alike = zero(&images, &off)?;
        let on = OctreeParams { distance_weight: 2.0, ..off };
        let weighted = zero(&images, &on)?;
        assert!(
            alike > 4.15 && (weighted - 4.0).abs() < 0.7 * (alike - 4.0).abs(),
            "zero level {weighted} with the distance weight, {alike} with every map alike (plane at 4)"
        );
        // The near map's precision factor 4 / 2.5 (pxc-9nb9: it errs that many more of its pixels)
        // makes its pixel count as the far maps' at the plane: the zero level goes most of the way
        // back to where every map is alike (not all: the weight still follows each cell's depth along
        // the column). Catches a factor that the vote leaves out.
        let mut near = images.clone();
        near.last_mut().ok_or("no near map")?.precision = crate::octree::precision::Precision::whole(1.6);
        let even = zero(&near, &on)?;
        assert!(
            even - weighted > 0.4 * (alike - weighted),
            "zero level {even} with the near map's factor, {alike} alike, {weighted} weighted"
        );
        Ok(())
    }
}
