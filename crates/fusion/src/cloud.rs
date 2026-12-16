//! The point fusion of one tile (the whole component in the MVP): filtered depth samples to
//! cloud cells, groups of one local surface, the support count, thinning, and colour (dense
//! §5.11 "Grid", "Point confidence", "Colours"). The method is described in the crate
//! document.

use std::time::{Duration, Instant};

use nalgebra::{Vector2, Vector3};
use parallaxcraft_artifact::dense_cloud::FusionCounts;
use parallaxcraft_artifact::depth::{decode_normal, encode_normal};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::{Evidence, SampleMap, continuous, evidence, judge};
use parallaxcraft_pointcloud::block::Point;
use parallaxcraft_types::Pose;
use rayon::prelude::*;

use crate::FusionError;
use crate::colour::{ColourFrame, ColourImage, Window, linear_to_srgb8};
use crate::lattice::{HALO, Lattice, Tile};
use crate::params::{FusionParams, MAX_CHECK_IMAGES, SeeGap};
use crate::refilter::LevelGrid;

/// What the fusion reads: the physical images of the component in the stable physical-image
/// order, each with its depth views (the stored level at the chosen size; one view in the MVP)
/// and its photo for colour. The kernel reads each image at most three times, as many at a
/// time as its thread pool has threads (the CPU slots of its task): the memory holds the
/// samples and those images, never every map. The results never depend on the thread count:
/// each image is computed alone, and its results join the others in image order.
pub trait FusionSource {
    type Error;
    /// The number of physical images (planned depth items that have a map).
    fn images(&self) -> usize;
    /// The depth views of physical image `i`, by view id.
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, Self::Error>;
    /// The stored levels of each depth view of physical image `i`, by view id: the map of
    /// [`FusionSource::views`] first, then its coarser levels (1/2 and 1/4 of its size) where
    /// the source holds them. The second depth filter fills a map's holes from them.
    fn levels(&self, i: usize) -> Result<Vec<Vec<SampleMap>>, Self::Error> {
        Ok(self.views(i)?.into_iter().map(|m| vec![m]).collect())
    }
    /// The stored levels of each depth view of physical image `i` as the second depth filter
    /// reads them: [`FusionSource::levels`] as grids (a source that holds the levels gives them
    /// without making their sample maps). The filter reads the normals of the finest levels
    /// only, and only with `normals`: a source may leave the others empty.
    fn grids(&self, i: usize, _normals: bool) -> Result<Vec<Vec<LevelGrid>>, Self::Error> {
        Ok(self.levels(i)?.iter().map(|v| v.iter().map(LevelGrid::of).collect()).collect())
    }
    /// [`FusionSource::grids`] where the filter holds only a part of some maps: `parts[k]` of the
    /// `k`-th map (None, or a map past `parts`: the whole map). The grids of a map with a part
    /// need hold only the pixels of [`crate::refilter::part_reads`] of it (a store source reads
    /// only the tiles under them); their other pixels may have no depth. The default reads every
    /// map whole.
    fn grids_within(
        &self,
        i: usize,
        normals: bool,
        _parts: &[Option<crate::refilter::Window>],
    ) -> Result<Vec<Vec<LevelGrid>>, Self::Error> {
        self.grids(i, normals)
    }
    /// What physical image `i` sees, for the see-through vote (step 7): the depth of each map of
    /// [`FusionSource::views`] (camera z of each pixel, row by row, 0 where none) before a filter
    /// took away the pixels that disagree with the other images. None: the maps themselves.
    fn seen(&self, _i: usize) -> Result<Option<Vec<Vec<f32>>>, Self::Error> {
        Ok(None)
    }
    /// [`FusionSource::views`] and [`FusionSource::seen`] of image `i` together: a source that
    /// reads both from one stored map reads it once.
    #[allow(clippy::type_complexity)]
    fn views_seen(&self, i: usize) -> Result<(Vec<SampleMap>, Option<Vec<Vec<f32>>>), Self::Error> {
        Ok((self.views(i)?, self.seen(i)?))
    }
    /// The photo of physical image `i` at the depth-map size, in linear light.
    fn colour(&self, i: usize) -> Result<ColourImage, Self::Error>;
    /// What [`FusionSource::colour`] reads image `i` with, without its pixels: the level camera,
    /// the pose and the size of the level raster. None: the source cannot tell before it reads
    /// the photo (then the fusion reads it whole).
    fn colour_frame(&self, _i: usize) -> Result<Option<ColourFrame>, Self::Error> {
        Ok(None)
    }
    /// [`FusionSource::colour`] with at least the pixels of `window` (of the raster of
    /// [`FusionSource::colour_frame`]): a tile reads only the part of a photo its points fall
    /// in. The default reads the whole photo.
    fn colour_in(&self, i: usize, _window: Window) -> Result<ColourImage, Self::Error> {
        self.colour(i)
    }
    /// How many photos the colour step may decode at once, each on a thread of its own; None:
    /// as many as the pool has threads. A photo for colour holds far less than a map: a task
    /// whose map reads its memory paces can colour with more threads.
    fn colour_loads(&self) -> Option<usize> {
        None
    }
    /// A cancel came: the kernel stops between images.
    fn cancelled(&self) -> bool {
        false
    }
}

/// A pool for the photo loads of the colour step, where the source may load more photos at once
/// than the current pool has threads (None: the current pool; also where a pool cannot be made).
pub(crate) fn colour_pool<S: FusionSource + ?Sized>(source: &S) -> Option<rayon::ThreadPool> {
    let n = source.colour_loads()?;
    (n > rayon::current_num_threads()).then(|| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok())?
}

/// Some images of a source, in their order: what a tile reads. The fusion of a tile over the
/// images whose views can see its read box ([`view_sees_box`]) gives the points of the fusion
/// over every image: an image that sees none of it adds no sample, support, colour or vote.
#[derive(Debug)]
pub struct Subset<'a, S> {
    pub source: &'a S,
    /// The images of `source`, increasing.
    pub images: Vec<usize>,
}

impl<S: FusionSource> FusionSource for Subset<'_, S> {
    type Error = S::Error;
    fn images(&self) -> usize {
        self.images.len()
    }
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, S::Error> {
        self.source.views(self.images[i])
    }
    fn levels(&self, i: usize) -> Result<Vec<Vec<SampleMap>>, S::Error> {
        self.source.levels(self.images[i])
    }
    fn grids(&self, i: usize, normals: bool) -> Result<Vec<Vec<LevelGrid>>, S::Error> {
        self.source.grids(self.images[i], normals)
    }
    fn grids_within(
        &self,
        i: usize,
        normals: bool,
        parts: &[Option<crate::refilter::Window>],
    ) -> Result<Vec<Vec<LevelGrid>>, S::Error> {
        self.source.grids_within(self.images[i], normals, parts)
    }
    fn seen(&self, i: usize) -> Result<Option<Vec<Vec<f32>>>, S::Error> {
        self.source.seen(self.images[i])
    }
    #[allow(clippy::type_complexity)]
    fn views_seen(&self, i: usize) -> Result<(Vec<SampleMap>, Option<Vec<Vec<f32>>>), S::Error> {
        self.source.views_seen(self.images[i])
    }
    fn colour(&self, i: usize) -> Result<ColourImage, S::Error> {
        self.source.colour(self.images[i])
    }
    fn colour_frame(&self, i: usize) -> Result<Option<ColourFrame>, S::Error> {
        self.source.colour_frame(self.images[i])
    }
    fn colour_in(&self, i: usize, window: Window) -> Result<ColourImage, S::Error> {
        self.source.colour_in(self.images[i], window)
    }

    fn colour_loads(&self) -> Option<usize> {
        self.source.colour_loads()
    }
    fn cancelled(&self) -> bool {
        self.source.cancelled()
    }
}

/// The images that a tile reads: those with a view that can see its read box.
pub fn seeing<'v>(
    views: impl IntoIterator<Item = impl IntoIterator<Item = &'v parallaxcraft_artifact::depth::DepthView>>,
    lattice: &Lattice,
    tile: &Tile,
) -> Vec<usize> {
    let corners = tile.corners(lattice);
    views
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| v.into_iter().any(|v| view_sees_box(v, &corners)).then_some(i))
        .collect()
}

/// A fusion that gave no result.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FuseError<E> {
    #[error(transparent)]
    Fusion(#[from] FusionError),
    #[error("a fusion input cannot be read: {0}")]
    Source(E),
}

/// The fused points in canonical order, with the counts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fused {
    pub points: Vec<Point>,
    pub counts: FusionCounts,
}

/// One valid owner sample, in lattice coordinates (32 bytes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sample {
    pub cube: u64,
    pub g: [f32; 3],
    /// The unit normal in the lattice axes, octahedral code.
    pub n: [i16; 2],
    /// The hole weight.
    pub w: f32,
    pub image: u32,
}

/// A candidate group of a cell: one local surface.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub node: u64,
    /// Lattice coordinates.
    pub p: Vector3<f64>,
    /// Unit normal, lattice axes.
    pub n: Vector3<f32>,
    pub weight: f32,
    /// The images of the group: `flat[first .. first + count]`, ascending.
    pub first: u32,
    pub count: u16,
    pub support: u8,
}

/// Sums of a sample set.
#[derive(Clone, Copy, Debug)]
struct Sums {
    image: u32,
    seed_p: Vector3<f64>,
    seed_n: Vector3<f64>,
    sw: f64,
    swp: Vector3<f64>,
    swn: Vector3<f64>,
    max_w: f64,
}

impl Sums {
    fn new(image: u32, p: Vector3<f64>, n: Vector3<f64>, w: f64) -> Self {
        Self { image, seed_p: p, seed_n: n, sw: w, swp: p * w, swn: n * w, max_w: w }
    }

    fn add(&mut self, p: &Vector3<f64>, n: &Vector3<f64>, w: f64) {
        self.sw += w;
        self.swp += p * w;
        self.swn += n * w;
        self.max_w = self.max_w.max(w);
    }

    fn merge(&mut self, o: &Sums) {
        self.sw += o.sw;
        self.swp += o.swp;
        self.swn += o.swn;
        self.max_w = self.max_w.max(o.max_w);
    }

    fn mean(&self) -> Option<(Vector3<f64>, Vector3<f64>)> {
        let n = self.swn.try_normalize(1e-12)?;
        (self.sw > 0.0).then(|| (self.swp / self.sw, n))
    }
}

/// The seed test of a group: plane distances both ways and the normal angle. A sample is
/// compared with the seed only, never with the last member, so a chain of agreeing samples
/// does not join them.
fn joins(
    seed_p: &Vector3<f64>,
    seed_n: &Vector3<f64>,
    p: &Vector3<f64>,
    n: &Vector3<f64>,
    tol: f64,
    cos: f64,
) -> bool {
    let d = p - seed_p;
    n.dot(seed_n) >= cos && seed_n.dot(&d).abs() <= tol && n.dot(&d).abs() <= tol
}

/// The owner view of a scene point among the views of one physical image (dense §5.10
/// "Virtual views"): a view whose raster holds the projection, then the view whose axis is
/// closest to the ray, then the lower view id. Gives the view index and the point in its frame.
fn owner_view(views: &[SampleMap], x: &Vector3<f64>) -> Option<(usize, Vector3<f64>)> {
    let mut best: Option<(usize, f64, Vector3<f64>)> = None;
    for (k, m) in views.iter().enumerate() {
        let p = m.view.pose.scene_to_camera(x);
        let Some((u, v)) = m.view.project(&p) else { continue };
        if !m.view.in_raster(u, v) {
            continue;
        }
        let cos = p.z / p.norm();
        if best.as_ref().is_none_or(|b| cos > b.1) {
            best = Some((k, cos, p));
        }
    }
    best.map(|(k, _, p)| (k, p))
}

/// For every pixel of the window of a map, its 8 neighbours that are valid and continuous with
/// it (a pixel outside the window is not valid). The continuity rule is symmetric to the bit,
/// so each pair of adjacent pixels is tested once, from its first pixel in row order, and counts
/// for both. The rows run in parallel.
fn continuous_neighbours(map: &SampleMap, dp: &DepthParams) -> Vec<u8> {
    let (w, h) = (map.window[2] as usize, map.window[3] as usize);
    // The links of a pixel to the right, below left, below, and below right: one bit each.
    let mut links = vec![0u8; w * h];
    links.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        for (x, bits) in row.iter_mut().enumerate().filter(|(x, _)| map.valid[y * w + x]) {
            let i = y * w + x;
            let below = y + 1 < h;
            let near = [
                (x + 1 < w, i + 1),
                (below && x > 0, (i + w).wrapping_sub(1)),
                (below, i + w),
                (below && x + 1 < w, i + w + 1),
            ];
            for (k, (inside, j)) in near.into_iter().enumerate() {
                if inside && continuous(map, i, j, dp) {
                    *bits |= 1 << k;
                }
            }
        }
    });
    let mut out = vec![0u8; w * h];
    out.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        for (x, n) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let back = |inside: bool, j: usize, k: u8| if inside { (links[j] >> k) & 1 } else { 0 };
            let above = y > 0;
            *n = links[i].count_ones() as u8
                + back(x > 0, i.wrapping_sub(1), 0)
                + back(above && x + 1 < w, (i + 1).wrapping_sub(w), 1)
                + back(above, i.wrapping_sub(w), 2)
                + back(above && x > 0, i.wrapping_sub(w + 1), 3);
        }
    });
    out
}

/// The time of each step of a fusion (plans/speed.md §S7), beside its result, never in it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepTimes {
    /// Step 1: the samples, the sort by cube (on the GPU path also the cube table and the node
    /// list).
    pub gather: Duration,
    pub group: Duration,
    pub support: Duration,
    pub thin: Duration,
    pub colour: Duration,
    /// Steps 6 and 7, the consensus position of the points and the see-through vote.
    pub refine: Duration,
}

/// The results of the steps, before the points: the candidates in node order with their images,
/// the support decision of each image, the thinning marks and the colours (the GPU check row
/// compares them step by step).
pub(crate) struct Steps {
    pub candidates: Vec<Candidate>,
    pub flat: Vec<u32>,
    pub supported: Vec<bool>,
    pub keep: Vec<bool>,
    pub colours: Option<Vec<[u8; 3]>>,
    pub counts: FusionCounts,
    pub times: StepTimes,
}

/// Fuses the filtered depth of `source` into points on `lattice` (one tile).
pub fn fuse<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    params: &FusionParams,
    dp: &DepthParams,
) -> Result<Fused, FuseError<S::Error>>
where
    S::Error: Send,
{
    fuse_timed(source, lattice, params, dp).map(|(fused, _)| fused)
}

/// [`fuse`], with the time of each step.
pub fn fuse_timed<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    params: &FusionParams,
    dp: &DepthParams,
) -> Result<(Fused, StepTimes), FuseError<S::Error>>
where
    S::Error: Send,
{
    fuse_tile(source, lattice, &Tile::whole(lattice), params, dp)
}

/// The points of one tile of the lattice ([`Tile`]): those of [`fuse_timed`] at the nodes it
/// owns, in node order. Its counts are those of its own nodes, but for the samples
/// ([`FusionCounts::samples`], [`FusionCounts::samples_outside`]), which count every sample of
/// the images of `source`.
pub fn fuse_tile<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
) -> Result<(Fused, StepTimes), FuseError<S::Error>>
where
    S::Error: Send,
{
    let s = steps(source, lattice, tile, params, dp)?;
    let mut points = Vec::new();
    for (c, cand) in s.candidates.iter().enumerate().filter(|(c, _)| s.keep[*c]) {
        let x = lattice.to_internal(&cand.p);
        let n = lattice.dir_to_internal(&cand.n.cast::<f64>()).normalize().cast::<f32>();
        points.push(Point {
            position: [x.x, x.y, x.z],
            normal: [n.x, n.y, n.z],
            colour: s.colours.as_ref().map(|all| all[c]),
            support: cand.support,
        });
    }
    let mut times = s.times;
    let t = Instant::now();
    let mut counts = s.counts;
    counts.seen_through = refine(source, lattice, params, dp, &mut points)?;
    times.refine = t.elapsed();
    Ok((Fused { points, counts }, times))
}

/// Steps 1 to 5 of the fusion of a tile: the groups of its nodes and of those around that its
/// thinning reads; only its own groups are kept.
pub(crate) fn steps<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
) -> Result<Steps, FuseError<S::Error>>
where
    S::Error: Send,
{
    params.check().map_err(FusionError::Input)?;
    let mut counts = FusionCounts::default();
    let mut times = StepTimes::default();
    let t = Instant::now();
    let samples = gather(source, lattice, tile, params, dp, &mut counts)?;
    times.gather = t.elapsed();
    let t = Instant::now();
    let (mut candidates, flat) = group(&samples, lattice, tile, params, &mut counts);
    drop(samples);
    times.group = t.elapsed();
    let t = Instant::now();
    let (owner, index) = invert(&candidates, &flat, source.images());
    let supported = support(source, lattice, params, dp, &candidates, &flat, &owner, &index)?;
    for cand in candidates.iter_mut() {
        let r = cand.first as usize..cand.first as usize + usize::from(cand.count);
        let n = supported[r].iter().filter(|s| **s).count();
        cand.support = n.min(255) as u8;
        if n == 0 && tile.owns(lattice.node_at(cand.node)) {
            counts.rejected_unsupported += 1;
        }
    }
    times.support = t.elapsed();
    let t = Instant::now();
    let keep = thin(&candidates, lattice, tile, params, &mut counts);
    times.thin = t.elapsed();
    let t = Instant::now();
    let colours = if params.colours {
        // The photos decode on threads of their own where the source may load more at once.
        let mut run = || colour(source, lattice, &candidates, &owner, &index, &supported, &keep, &mut counts);
        Some(match colour_pool(source) {
            Some(pool) => pool.install(run)?,
            None => run()?,
        })
    } else {
        None
    };
    times.colour = t.elapsed();
    Ok(Steps { candidates, flat, supported, keep, colours, counts, times })
}

fn cancelled<S: FusionSource>(source: &S) -> Result<(), FuseError<S::Error>> {
    if source.cancelled() { Err(FuseError::Fusion(FusionError::Cancelled)) } else { Ok(()) }
}

/// Step 1: the valid owner samples of every image inside the work volume, sorted by cube
/// (then image, then pixel: the stable order). Images run in parallel in waves of the pool's
/// size, joined in image order, so the samples of at most one wave wait beside the others.
pub(crate) fn gather<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
    counts: &mut FusionCounts,
) -> Result<Vec<Sample>, FuseError<S::Error>>
where
    S::Error: Send,
{
    let too_large = || {
        FuseError::Fusion(FusionError::TooLarge(format!(
            "more than {} depth samples in one fusion task (choose a smaller work volume or a smaller depth-map size)",
            params.max_samples
        )))
    };
    let images: Vec<usize> = (0..source.images()).collect();
    let mut samples: Vec<Sample> = Vec::new();
    for wave in images.chunks(rayon::current_num_threads().max(1)) {
        let results: Vec<_> = wave
            .par_iter()
            .map(|i| image_samples(source, *i, lattice, tile, params, dp, &too_large))
            .collect();
        // In image order: the first failure is the one a serial run meets first.
        for result in results {
            let (own, seen, outside) = result?;
            counts.samples += seen;
            counts.samples_outside += outside;
            if samples.len() as u64 + own.len() as u64 > params.max_samples {
                return Err(too_large());
            }
            samples.extend(own);
        }
    }
    // Stable, as the serial sort.
    samples.par_sort_by_key(|s| s.cube);
    Ok(samples)
}

/// The owner samples of image `i` inside the work volume in pixel order (of them, those in the
/// cubes that `tile` reads), with the counts of valid samples and of those outside.
fn image_samples<S: FusionSource>(
    source: &S,
    i: usize,
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    dp: &DepthParams,
    too_large: &dyn Fn() -> FuseError<S::Error>,
) -> Result<(Vec<Sample>, u64, u64), FuseError<S::Error>> {
    cancelled(source)?;
    let views = source.views(i).map_err(FuseError::Source)?;
    let lens = if views.len() > 1 { source.colour_frame(i).map_err(FuseError::Source)? } else { None };
    let _span = tracing::info_span!("gather.samples").entered();
    let mut outside = 0u64;
    let mut samples = Vec::new();
    let mut full = false;
    let cubes = tile.reads_cubes(lattice);
    let seen = owner_samples(&views, lens.as_ref().map(|f| &f.camera), dp, |k, point, normal, hole| {
        if full {
            return;
        }
        let map = &views[k];
        let x = map.view.pose.camera_to_scene(point);
        if !lattice.inside(&x) {
            outside += 1;
            return;
        }
        let g = lattice.to_lattice(&x);
        let cube = lattice.cube_of(&g);
        if (0..3).any(|a| cube[a] < cubes[a][0] || cube[a] >= cubes[a][1]) {
            return;
        }
        if samples.len() as u64 >= params.max_samples {
            full = true;
            return;
        }
        let n_int = map.view.pose.rotation.inverse() * normal;
        let n = lattice.dir_to_lattice(&n_int);
        samples.push(Sample {
            cube: lattice.cube_key(cube),
            g: [g.x as f32, g.y as f32, g.z as f32],
            n: encode_normal([n.x, n.y, n.z]),
            w: hole,
            image: i as u32,
        });
    });
    if full {
        return Err(too_large());
    }
    Ok((samples, seen, outside))
}

/// The owner samples of the depth views of one physical image (dense §5.10 "Virtual views"):
/// gives each to `each` as its view, its point and unit normal in the view frame, and its hole
/// weight, and returns the samples seen. One view: its valid pixels. Several views with the lens
/// of the image at the depth-map size (`lens`, the colour frame's camera): the places of the
/// physical image grid, each read from its owner view (the view whose raster holds its ray, then
/// the axis closest to it, then the lower view id) by the local-plane lookup, so more or smaller
/// views never give more samples or support; the seen samples are the places with depth. Several
/// views without the lens: each view's valid pixels that it owns.
pub fn owner_samples(
    views: &[SampleMap],
    lens: Option<&Camera>,
    dp: &DepthParams,
    mut each: impl FnMut(usize, &Vector3<f64>, &Vector3<f64>, f32),
) -> u64 {
    let near: Vec<Vec<u8>> = views.iter().map(|m| continuous_neighbours(m, dp)).collect();
    let hole = |k: usize, idx: usize| f32::from(1 + near[k][idx]) / 9.0;
    let mut seen = 0u64;
    let Some(lens) = lens.filter(|_| views.len() > 1) else {
        for (k, map) in views.iter().enumerate() {
            for idx in (0..map.valid.len()).filter(|j| map.valid[*j]) {
                seen += 1;
                if views.len() > 1 {
                    let x = map.view.pose.camera_to_scene(&map.points[idx]);
                    if owner_view(views, &x).map(|o| o.0) != Some(k) {
                        continue;
                    }
                }
                each(k, &map.points[idx], &map.normals[idx], hole(k, idx));
            }
        }
        return seen;
    };
    let turns: Vec<_> = views.iter().map(|m| parallaxcraft_mvs::view::from_physical(&m.view)).collect();
    let (w, h) = lens.size();
    for y in 0..h {
        for x in 0..w {
            let Ok(ray) = lens.back_project(&Vector2::new(f64::from(x), f64::from(y))) else { continue };
            let d = ray.direction.into_inner();
            // The owner view by the ray alone: the views share the camera centre.
            let mut best: Option<(usize, f64, f64, f64)> = None;
            for (k, m) in views.iter().enumerate() {
                let p = turns[k] * d;
                let Some((u, v)) = m.view.project(&p) else { continue };
                if !m.view.in_raster(u, v) {
                    continue;
                }
                let cos = p.z / p.norm();
                if best.is_none_or(|b| cos > b.1) {
                    best = Some((k, cos, u, v));
                }
            }
            let Some((k, _, u, v)) = best else { continue };
            let map = &views[k];
            let Some(measured) = parallaxcraft_mvs::filter::lookup(map, u, v, dp) else { continue };
            let Some(idx) = map.index(u.round() as i64, v.round() as i64) else { continue };
            seen += 1;
            each(k, &measured.point, &measured.normal, hole(k, idx));
        }
    }
    seen
}

/// Where the samples of one image lie (the plan of the tiles reads it): its valid samples, those
/// outside the work volume, and its owner samples inside by block of the lattice (`block` cubes
/// a side, at least [`HALO`] + 1; key `x + nx·(y + ny·z)` over the blocks), counted as
/// [`gather`] counts them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub samples: u64,
    pub outside: u64,
    pub blocks: std::collections::BTreeMap<u64, BlockCount>,
}

/// The samples of a census block: all of them, and along each axis those in the cube layers
/// that a tile beside the block reads of it ([`Tile::reads_cubes`]). A tile that ends where the
/// block begins reads its first [`HALO`] layers (`low`), a tile that begins where it ends its
/// last [`HALO`] + 1 (`high`). A tile beside it along two or three axes reads where those
/// layers cross: at most the fewest of them. And the cubes with samples ([`CubeSketch`]): what a
/// fusion's groups follow (pxc-ora2), which the samples do not count, as a cube seen from several
/// images or batches has samples in each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCount {
    pub samples: u64,
    pub low: [u64; 3],
    pub high: [u64; 3],
    pub cubes: CubeSketch,
}

impl BlockCount {
    /// Counts a sample of the cube `cube`, in a block of `block` cubes a side.
    pub fn add(&mut self, cube: [u64; 3], block: u64) {
        self.samples += 1;
        self.cubes.add(cube);
        for a in 0..3 {
            let layer = cube[a] % block;
            self.low[a] += u64::from(layer < HALO);
            self.high[a] += u64::from(layer + HALO + 1 >= block);
        }
    }

    /// Adds the counts of `other` (of the same block).
    pub fn merge(&mut self, other: &BlockCount) {
        self.samples += other.samples;
        self.cubes.merge(other.cubes);
        for a in 0..3 {
            self.low[a] += other.low[a];
            self.high[a] += other.high[a];
        }
    }
}

/// The distinct cubes of a census block, estimated by a HyperLogLog sketch of 16 registers of 4
/// bits in one word (Flajolet et al. 2007): a register holds the most leading zeros, plus one, of
/// the hashes of the cubes that fall to it, so a cube counted again changes nothing and the
/// sketches of the batches merge by the largest of each register. Up to two cubes a register it
/// counts by the empty registers (linear counting, inverted exactly). About 26 % from the truth
/// for one block, within 3 % on average at any count (simulated): a tile sums the estimates of
/// hundreds of blocks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CubeSketch(pub u64);

impl CubeSketch {
    const REGISTERS: u32 = 16;

    /// Counts the cube `cube` (lattice coordinates).
    pub fn add(&mut self, cube: [u64; 3]) {
        let mut h = cube[0] ^ cube[1].rotate_left(21) ^ cube[2].rotate_left(42);
        // splitmix64's finalizer: every bit of the coordinates reaches every bit of the hash.
        h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        let register = (h >> 60) as u32;
        let rank = ((h << 4).leading_zeros() + 1).min(15);
        self.raise(register, u64::from(rank));
    }

    fn get(self, register: u32) -> u64 {
        (self.0 >> (4 * register)) & 0xf
    }

    fn raise(&mut self, register: u32, rank: u64) {
        if rank > self.get(register) {
            self.0 = (self.0 & !(0xf << (4 * register))) | (rank << (4 * register));
        }
    }

    /// Adds the cubes of `other`.
    pub fn merge(&mut self, other: CubeSketch) {
        for r in 0..Self::REGISTERS {
            self.raise(r, other.get(r));
        }
    }

    /// The estimated number of distinct cubes counted.
    pub fn count(self) -> f64 {
        let m = f64::from(Self::REGISTERS);
        let (mut sum, mut empty) = (0.0, 0u32);
        for r in 0..Self::REGISTERS {
            let rank = self.get(r);
            sum += (-(rank as f64)).exp2();
            empty += u32::from(rank == 0);
        }
        // Linear counting: the cubes that leave `empty` registers of `m` empty on average.
        let linear = (f64::from(empty) / m).ln() / (1.0 - 1.0 / m).ln();
        if empty > 0 && linear <= 2.0 * m { linear } else { 0.673 * m * m / sum }
    }
}

/// The blocks of `block` cubes a side along each axis of a lattice.
pub fn blocks_of(lattice: &Lattice, block: u64) -> [u64; 3] {
    lattice.cubes.map(|c| c.div_ceil(block.max(1)))
}

/// The census of the views of one physical image ([`Census`]), over the samples of
/// [`owner_samples`] (`lens`: the image's colour-frame camera, for virtual views).
pub fn census(
    views: &[SampleMap],
    lens: Option<&Camera>,
    dp: &DepthParams,
    lattice: &Lattice,
    block: u64,
) -> Census {
    let block = block.max(1);
    let [nx, ny, _] = blocks_of(lattice, block);
    let mut out = Census::default();
    let samples = owner_samples(views, lens, dp, |k, point, _, _| {
        let x = views[k].view.pose.camera_to_scene(point);
        if !lattice.inside(&x) {
            out.outside += 1;
            return;
        }
        let cube = lattice.cube_of(&lattice.to_lattice(&x));
        let c = cube.map(|c| c / block);
        out.blocks.entry(c[0] + nx * (c[1] + ny * c[2])).or_default().add(cube, block);
    });
    out.samples = samples;
    out
}

/// The pixels around a raster that [`view_sees_box`] counts as seen.
pub const SEES_MARGIN: f64 = 2.0;

/// Whether a view can see a place of a box (its 8 corners, internal frame): false only when the
/// box lies wholly behind the camera or beyond one edge of the raster widened by
/// [`SEES_MARGIN`] pixels (a plane through the camera centre), so a view that projects a point
/// of the box into its raster, or next to it, is never left out.
pub fn view_sees_box(view: &parallaxcraft_artifact::depth::DepthView, corners: &[Vector3<f64>; 8]) -> bool {
    let p = corners.map(|x| view.pose.scene_to_camera(&x));
    if p.iter().all(|q| q.z <= 0.0) {
        return false;
    }
    let m = 0.5 + SEES_MARGIN;
    let (w, h) = (f64::from(view.width), f64::from(view.height));
    // u = cx + (fx x + skew y) / z within [-m, w - 1 + m], v = cy + fy y / z within
    // [-m, h - 1 + m]: for each edge, a linear form of the camera point that is positive inside.
    let forms = |q: &Vector3<f64>| -> [[f64; 2]; 4] {
        let u = view.fx * q.x + view.skew * q.y;
        let v = view.fy * q.y;
        [
            [u, (view.cx + m) * q.z],
            [-u, (w - 1.0 + m - view.cx) * q.z],
            [v, (view.cy + m) * q.z],
            [-v, (h - 1.0 + m - view.cy) * q.z],
        ]
    };
    let at: Vec<[[f64; 2]; 4]> = p.iter().map(forms).collect();
    !(0..4).any(|edge| {
        at.iter().all(|f| {
            let [a, b] = f[edge];
            a + b < -1e-9 * (a.abs() + b.abs())
        })
    })
}

/// The cube table of the samples sorted by cube (key, sample range) and the nodes that have
/// samples (the corners of the occupied cubes) whose groups `tile` makes, in key order.
pub(crate) fn cubes_and_nodes(
    samples: &[Sample],
    lattice: &Lattice,
    tile: &Tile,
) -> (Vec<(u64, usize, usize)>, Vec<u64>) {
    let reads = tile.reads_nodes(lattice);
    let mut cubes: Vec<(u64, usize, usize)> = Vec::new();
    for (i, s) in samples.iter().enumerate() {
        match cubes.last_mut() {
            Some(last) if last.0 == s.cube => last.2 = i + 1,
            _ => cubes.push((s.cube, i, i + 1)),
        }
    }
    let mut nodes: Vec<u64> = Vec::with_capacity(cubes.len() * 2);
    for (key, _, _) in &cubes {
        let c = lattice.cube_at(*key);
        for d in 0..8u64 {
            let n = [c[0] + (d & 1), c[1] + ((d >> 1) & 1), c[2] + ((d >> 2) & 1)];
            if (0..3).all(|a| n[a] >= reads[a][0] && n[a] < reads[a][1]) {
                nodes.push(lattice.node_key(n));
            }
        }
    }
    nodes.sort_unstable();
    nodes.dedup();
    (cubes, nodes)
}

/// Step 2: per cell node, the samples of the 8 cubes around it with trilinear weights, in
/// groups of one local surface: per physical image first, then across images ([`group_node`]).
/// Gives the candidate groups in node order and the flat list of their images.
fn group(
    samples: &[Sample],
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    counts: &mut FusionCounts,
) -> (Vec<Candidate>, Vec<u32>) {
    let (cubes, nodes) = cubes_and_nodes(samples, lattice, tile);
    // The nodes are independent: ranges of them run in parallel and join in node order, so
    // the candidates, their image lists and the counts are those of the serial loop.
    let chunk = (nodes.len() / (rayon::current_num_threads().max(1) * 8)).max(256);
    let parts: Vec<NodeGroups> = nodes
        .par_chunks(chunk)
        .map(|keys| {
            let mut out = NodeGroups::default();
            let mut gathered = Vec::new();
            for key in keys {
                let owned = tile.owns(lattice.node_at(*key));
                group_node(*key, samples, &cubes, lattice, params, owned, &mut gathered, &mut out);
            }
            out
        })
        .collect();
    let mut candidates = Vec::with_capacity(parts.iter().map(|p| p.candidates.len()).sum());
    let mut flat: Vec<u32> = Vec::with_capacity(parts.iter().map(|p| p.flat.len()).sum());
    for part in parts {
        let base = flat.len() as u32;
        candidates.extend(part.candidates.into_iter().map(|c| Candidate { first: c.first + base, ..c }));
        flat.extend(part.flat);
        counts.groups += part.groups;
        counts.rejected_inseparable += part.rejected_inseparable;
        counts.rejected_outside += part.rejected_outside;
    }
    (candidates, flat)
}

/// The candidate groups of a range of nodes, with their image lists (`first` counts from the
/// range's own list) and counts.
#[derive(Default)]
pub(crate) struct NodeGroups {
    pub candidates: Vec<Candidate>,
    pub flat: Vec<u32>,
    pub groups: u64,
    pub rejected_inseparable: u64,
    pub rejected_outside: u64,
}

/// A sample gathered at a node: image, lattice position, normal, weight.
pub(crate) type Gathered = (u32, Vector3<f64>, Vector3<f64>, f64);

/// The candidate groups of one node (step 2), appended to `out`; counted when the node is
/// `owned` by the tile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn group_node(
    node_key: u64,
    samples: &[Sample],
    cubes: &[(u64, usize, usize)],
    lattice: &Lattice,
    params: &FusionParams,
    owned: bool,
    gathered: &mut Vec<Gathered>,
    out: &mut NodeGroups,
) {
    let count = u64::from(owned);
    let tol = params.group_plane;
    let cos = params.group_normal_deg.to_radians().cos();
    let node = lattice.node_at(node_key);
    let nd = Vector3::new(node[0] as f64, node[1] as f64, node[2] as f64);
    gathered.clear();
    // The 8 cubes around the node, in key order (z, then y, then x).
    for dz in 0..2u64 {
        for dy in 0..2u64 {
            for dx in 0..2u64 {
                let c = [
                    node[0].wrapping_sub(1 - dx),
                    node[1].wrapping_sub(1 - dy),
                    node[2].wrapping_sub(1 - dz),
                ];
                if (0..3).any(|a| c[a] >= lattice.cubes[a]) {
                    continue;
                }
                let key = lattice.cube_key(c);
                let Ok(at) = cubes.binary_search_by_key(&key, |e| e.0) else { continue };
                let (_, a, b) = cubes[at];
                for s in &samples[a..b] {
                    let g = Vector3::new(f64::from(s.g[0]), f64::from(s.g[1]), f64::from(s.g[2]));
                    let t: f64 = (0..3).map(|k| (1.0 - (g[k] - nd[k]).abs()).max(0.0)).product();
                    if t < params.min_trilinear || t <= 0.0 {
                        continue;
                    }
                    let n = Vector3::from(decode_normal(s.n));
                    gathered.push((s.image, g, n, t * f64::from(s.w)));
                }
            }
        }
    }
    if gathered.is_empty() {
        return;
    }
    // Stable: image, then the cube and pixel order.
    gathered.sort_by_key(|e| e.0);
    // Per physical image: groups by the seed test, seeds in falling weight.
    let mut parts: Vec<Sums> = Vec::new();
    let mut start = 0;
    while start < gathered.len() {
        let image = gathered[start].0;
        let end = start + gathered[start..].iter().take_while(|e| e.0 == image).count();
        let mut own: Vec<&Gathered> = gathered[start..end].iter().collect();
        own.sort_by(|a, b| b.3.total_cmp(&a.3));
        let first = parts.len();
        for (_, p, n, w) in own {
            match parts[first..].iter_mut().find(|s| joins(&s.seed_p, &s.seed_n, p, n, tol, cos)) {
                Some(s) => s.add(p, n, *w),
                None => parts.push(Sums::new(image, *p, *n, *w)),
            }
        }
        start = end;
    }
    // Each image part becomes one sample: its weighted mean, with the weight of its sample
    // nearest to the node (so a densely sampled image gets no more weight).
    let mut image_parts: Vec<(Sums, Vector3<f64>, Vector3<f64>)> =
        parts.iter().filter_map(|s| s.mean().map(|(p, n)| (*s, p, n))).collect();
    image_parts.sort_by(|a, b| b.0.max_w.total_cmp(&a.0.max_w).then(a.0.image.cmp(&b.0.image)));
    // Across images: groups by the seed test on the image means.
    let mut groups: Vec<(Vector3<f64>, Vector3<f64>, Vec<Sums>)> = Vec::new();
    for (s, p, n) in image_parts {
        match groups.iter_mut().find(|g| joins(&g.0, &g.1, &p, &n, tol, cos)) {
            Some(g) => match g.2.iter_mut().find(|e| e.image == s.image) {
                Some(e) => e.merge(&s),
                None => g.2.push(s),
            },
            None => groups.push((p, n, vec![s])),
        }
    }
    for (_, _, members) in groups {
        out.groups += count;
        let mut sw = 0.0;
        let mut sp = Vector3::zeros();
        let mut sn = Vector3::zeros();
        let mut means = Vec::with_capacity(members.len());
        for m in &members {
            let Some((p, n)) = m.mean() else { continue };
            let w = m.max_w;
            sw += w;
            sp += p * w;
            sn += n * w;
            means.push(p);
        }
        if sw <= 0.0 || sn.norm() / sw < cos {
            out.rejected_inseparable += count;
            continue;
        }
        let p = sp / sw;
        let n = sn.normalize();
        if means.iter().any(|q| n.dot(&(q - p)).abs() > tol) {
            out.rejected_inseparable += count;
            continue;
        }
        if !p.iter().all(|v| v.is_finite()) || !lattice.inside(&lattice.to_internal(&p)) {
            out.rejected_outside += count;
            continue;
        }
        // The members are one per image. Under a cap: the images of largest weight.
        let mut ranked: Vec<&Sums> = members.iter().collect();
        if let Some(cap) = params.max_check_images {
            ranked.sort_by(|a, b| b.max_w.total_cmp(&a.max_w).then(a.image.cmp(&b.image)));
            ranked.truncate(cap as usize);
        }
        let mut images: Vec<u32> = ranked.iter().map(|m| m.image).collect();
        images.sort_unstable();
        images.dedup();
        let count = images.len().min(usize::from(u16::MAX));
        out.candidates.push(Candidate {
            node: node_key,
            p,
            n: n.cast::<f32>(),
            weight: sw as f32,
            first: out.flat.len() as u32,
            count: count as u16,
            support: 0,
        });
        out.flat.extend_from_slice(&images[..count]);
    }
}

/// The candidate of each flat entry, and per image the flat entries of its candidates.
fn invert(candidates: &[Candidate], flat: &[u32], images: usize) -> (Vec<u32>, Vec<Vec<u32>>) {
    let mut owner = vec![0u32; flat.len()];
    for (c, cand) in candidates.iter().enumerate() {
        for e in owner.iter_mut().skip(cand.first as usize).take(usize::from(cand.count)) {
            *e = c as u32;
        }
    }
    let mut index = vec![Vec::new(); images];
    for (pos, image) in flat.iter().enumerate() {
        if let Some(list) = index.get_mut(*image as usize) {
            list.push(pos as u32);
        }
    }
    (owner, index)
}

/// Step 3: the support test of each group's final point against each physical image of the
/// group, with the local-plane lookup and the geometric evidence test at the cloud's
/// resolution (distances and normals decide: a cloud point has no reference view). Each flat
/// entry belongs to one image: the images run in parallel.
#[allow(clippy::too_many_arguments)]
fn support<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    params: &FusionParams,
    dp: &DepthParams,
    candidates: &[Candidate],
    flat: &[u32],
    owner: &[u32],
    index: &[Vec<u32>],
) -> Result<Vec<bool>, FuseError<S::Error>>
where
    S::Error: Send,
{
    let radius = params.support_radius * lattice.cell;
    let per_image: Vec<Result<Vec<bool>, FuseError<S::Error>>> = index
        .par_iter()
        .enumerate()
        .map(|(i, entries)| {
            if entries.is_empty() {
                return Ok(Vec::new());
            }
            cancelled(source)?;
            let views = source.views(i).map_err(FuseError::Source)?;
            Ok(entries
                .iter()
                .map(|pos| {
                    let cand = &candidates[owner[*pos as usize] as usize];
                    let x = lattice.to_internal(&cand.p);
                    let n = lattice.dir_to_internal(&cand.n.cast::<f64>());
                    let Some((k, pv)) = owner_view(&views, &x) else { return false };
                    let nv = views[k].view.pose.rotation * n;
                    let (e, _) = evidence(&views[k], &pv, Some(&nv), radius, None, dp);
                    e == Evidence::Support
                })
                .collect())
        })
        .collect();
    let mut supported = vec![false; flat.len()];
    for (entries, result) in index.iter().zip(per_image) {
        for (pos, s) in entries.iter().zip(result?) {
            supported[*pos as usize] = s;
        }
    }
    Ok(supported)
}

/// Step 6: the consensus position of each point (pxc-5x1m). Every physical image whose owner view
/// sees the point is asked by the geometric evidence test (as in step 3, here against every
/// image, not only the group's, with the radius [`FusionParams::refine_radius`]): where its
/// local surface on the point's ray supports the point, and the lookup holds no neighbour across
/// a depth edge (its sample radius at most [`FusionParams::refine_edge_ratio`] × its spread),
/// the offset to that surface along the point normal is one term. The point moves along its
/// normal by the mean of the terms; with none, or when the move would leave the work volume, it
/// stays. Normals, colours and support counts do not change. The images run in
/// parallel, their terms are summed in image order, so the bytes do not depend on threads.
///
/// Step 6b, in the same pass: each of those images is asked the test of step 3 on the same lookup,
/// and the support count becomes at least the images that support the point less
/// [`SUPPORT_LESS`] (at most the cap of the images that check a point).
///
/// Step 7, in the same pass over the images: the see-through vote ([`vote`], on the position
/// before the move, of the points of support 2 or more after step 6b). Returns how many points
/// it dropped.
pub(crate) fn refine<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    params: &FusionParams,
    dp: &DepthParams,
    points: &mut Vec<Point>,
) -> Result<u64, FuseError<S::Error>>
where
    S::Error: Send,
{
    let radius = params.refine_radius * lattice.cell;
    let support = params.support_radius * lattice.cell;
    let normal = |p: &Point| p.normal.map(f64::from).into();
    // The box of each block of points (they are in node order, so a block is a small place): an
    // image passes over a block that none of its views can see, whose points would have no
    // owner view.
    let boxes: Vec<[Vector3<f64>; 8]> = points.par_chunks(CULL_BLOCK).map(box_corners).collect();
    // The terms of one image on chunk `c` of the points.
    type Terms = Vec<Term>;
    let terms_of = |views: &[SampleMap], seen: Option<&[&[f32]]>, c: usize, points: &[Point]| -> Terms {
        let mut terms = Vec::new();
        let first_block = c * (REFINE_CHUNK / CULL_BLOCK);
        let seen_blocks: Vec<bool> = (0..points.len().div_ceil(CULL_BLOCK))
            .map(|b| views.iter().any(|m| view_sees_box(&m.view, &boxes[first_block + b])))
            .collect();
        for (k, p) in points.iter().enumerate() {
            if !seen_blocks[k / CULL_BLOCK] {
                continue;
            }
            let x = Vector3::from(p.position);
            let Some((v, pv)) = owner_view(views, &x) else { continue };
            let n: Vector3<f64> = normal(p);
            let nv = views[v].view.pose.rotation * n;
            let mut offset = None;
            let (e, m) = evidence(&views[v], &pv, Some(&nv), radius, None, dp);
            if let (Evidence::Support, Some(m)) = (e, m) {
                // A lookup across a depth edge blends two surfaces, and the blend can pass
                // the evidence tolerance: it gives no term, so no mean is taken across a step.
                if m.radius <= params.refine_edge_ratio * m.spread {
                    offset = Some(nv.dot(&(m.point - pv)));
                }
            }
            // The support test of step 3 on the same lookup, for every image (step 6b).
            let supports =
                m.is_some_and(|m| judge(&m, &pv, Some(&nv), support, None, dp) == Evidence::Support);
            let vote = match params.see_through {
                true => vote(&views[v], seen.map(|s| s[v]), &pv, &nv, params),
                false => Vote::None,
            };
            if offset.is_some() || vote != Vote::None || supports {
                terms.push(Term { offset: offset.unwrap_or(f64::NAN), point: k as u32, vote, supports });
            }
        }
        terms
    };
    // As many images at a time as threads (their maps are held), each over chunks of the points;
    // the sums of a chunk take the images in order.
    let mut sums = vec![Consensus::default(); points.len()];
    let images: Vec<usize> = (0..source.images()).collect();
    for wave in images.chunks(rayon::current_num_threads().max(1)) {
        let results: Vec<Result<Vec<Terms>, FuseError<S::Error>>> = wave
            .par_iter()
            .map(|i| {
                cancelled(source)?;
                let (views, seen) = source.views_seen(*i).map_err(FuseError::Source)?;
                let seen: Option<Vec<&[f32]>> = seen.as_ref().map(|s| s.iter().map(Vec::as_slice).collect());
                let _span = tracing::info_span!("refine.terms").entered();
                Ok(points
                    .par_chunks(REFINE_CHUNK)
                    .enumerate()
                    .map(|(c, chunk)| terms_of(&views, seen.as_deref(), c, chunk))
                    .collect())
            })
            .collect();
        let per_image = results.into_iter().collect::<Result<Vec<_>, _>>()?;
        let _span = tracing::info_span!("refine.sums").entered();
        sums.par_chunks_mut(REFINE_CHUNK).enumerate().for_each(|(c, sums)| {
            for t in per_image.iter().flat_map(|chunks| &chunks[c]) {
                let s = &mut sums[t.point as usize];
                if !t.offset.is_nan() {
                    s.offset += t.offset;
                    s.terms += 1;
                }
                s.agree += u32::from(t.vote == Vote::Agrees);
                s.through += u32::from(t.vote == Vote::Through);
                s.supporters += u32::from(t.supports);
            }
        });
    }
    points.par_iter_mut().zip(&sums).filter(|(_, s)| s.terms > 0).for_each(|(p, s)| {
        let direction: Vector3<f64> = normal(p);
        let moved = Vector3::from(p.position) + direction * (s.offset / f64::from(s.terms));
        if moved.iter().all(|v| v.is_finite()) && lattice.inside(&moved) {
            p.position = [moved.x, moved.y, moved.z];
        }
    });
    // Step 6b: the support count of every image that supports the point.
    if !group_support_only() {
        let cap = params.max_check_images.unwrap_or(MAX_CHECK_IMAGES);
        points.par_iter_mut().zip(&sums).for_each(|(p, s)| {
            let all = s.supporters.saturating_sub(SUPPORT_LESS).min(cap) as u8;
            p.support = p.support.max(all);
        });
    }
    if !params.see_through {
        return Ok(0);
    }
    // Step 6c: a point of one image's group that many images agree with, more than the vote's
    // ratio × those that see through it, counts as supported by two.
    points.par_iter_mut().zip(&sums).for_each(|(p, s)| {
        if p.support < 2
            && s.agree >= params.see_support
            && f64::from(s.agree) > params.see_ratio * f64::from(s.through)
        {
            p.support = 2;
        }
    });
    // Step 7: a point that no image sees through stays, also when no image agrees, and so does
    // a point that many images agree with. The points of one image stay: the confidence
    // threshold of each use decides on them.
    let before = points.len();
    let mut sums = sums.iter();
    points.retain(|p| {
        sums.next().is_none_or(|s| {
            p.support < 2
                || s.through == 0
                || s.agree >= params.see_keep
                || f64::from(s.agree) > params.see_ratio * f64::from(s.through)
        })
    });
    Ok((before - points.len()) as u64)
}

/// What an image says about a point: its surface lies at the point, or so far behind it that
/// the image sees through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vote {
    None,
    Agrees,
    Through,
}

/// The vote of a map on the point `p` (normal `n`) of its view: its depth at the nearest pixel
/// (of `seen` where given, else of the map itself) against the point's, in pixel footprints. It
/// sees through the point only where every depth of the 3 × 3 pixels around lies behind the
/// point: at a depth edge the nearest pixel may show the background beside the point's own
/// surface. A nearer depth (the point is hidden) and a hole say nothing. Under
/// [`SeeGap::Normal`] the gap is the part of the depth gap along the point's normal: a depth
/// gap `d` along the axis is `d · |p| / z` along the ray and `d · |p| / z · cos` along the normal,
/// the cosine at least [`FusionParams::see_cos_floor`].
fn vote(
    map: &SampleMap,
    seen: Option<&[f32]>,
    p: &Vector3<f64>,
    n: &Vector3<f64>,
    params: &FusionParams,
) -> Vote {
    let view = &map.view;
    let Some((u, v)) = view.project(p) else { return Vote::None };
    let (x, y) = ((u + 0.5).floor() as i64, (v + 0.5).floor() as i64);
    let slant = match params.see_gap {
        SeeGap::Depth => 1.0,
        SeeGap::Normal => {
            let length = p.norm();
            (n.dot(p).abs() / length).max(params.see_cos_floor) * length / p.z
        }
    };
    let scale = slant * (view.fx * view.fy).sqrt() / p.z;
    // How far the surface at a pixel lies behind the point; None where the map has no depth.
    let behind = |x: i64, y: i64| -> Option<f64> {
        if x < 0 || y < 0 || x >= i64::from(view.width) || y >= i64::from(view.height) {
            return None;
        }
        let depth = match seen {
            Some(d) => f64::from(d[y as usize * view.width as usize + x as usize]),
            None => map.index(x, y).filter(|i| map.valid[*i]).map_or(0.0, |i| map.points[i].z),
        };
        (depth > 0.0).then(|| (depth - p.z) * scale)
    };
    let Some(at) = behind(x, y) else { return Vote::None };
    if at.abs() <= params.see_agree {
        return Vote::Agrees;
    }
    let through = at > params.see_behind
        && (-1..=1).all(|dy| (-1..=1).all(|dx| behind(x + dx, y + dy).is_none_or(|b| b > params.see_behind)));
    if through { Vote::Through } else { Vote::None }
}

/// What one image gives to one point of a chunk: its offset (step 6; not a number: none) and
/// its vote (step 7).
struct Term {
    offset: f64,
    point: u32,
    vote: Vote,
    /// The image supports the point by the test of step 3 (step 6b).
    supports: bool,
}

/// The sums of steps 6 and 7 at one point: the offsets with their count, and the votes.
#[derive(Clone, Copy, Default)]
struct Consensus {
    offset: f64,
    terms: u32,
    agree: u32,
    through: u32,
    supporters: u32,
}

/// Step 6b: a point's support count is at least the images that support it among all whose
/// owner view sees it, less this many. A lookup in a map that gave the point no sample is a looser
/// test than a sample in the point's group: on `phone-28` points of one image's group that 2 or 3
/// images support lie as far from the surface as points of group support 1 (pxc-d09j).
const SUPPORT_LESS: u32 = 2;

/// Whether the support count is that of the group alone (step 3), as before pxc-d09j: an internal
/// trial switch, `PXC_SUPPORT_COUNT=group`.
fn group_support_only() -> bool {
    static GROUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GROUP.get_or_init(|| std::env::var("PXC_SUPPORT_COUNT").is_ok_and(|v| v == "group"))
}

/// The points of one parallel piece of the consensus step.
const REFINE_CHUNK: usize = 1 << 16;
/// The points of a block that an image passes over whole when it cannot see the block's box (a
/// divisor of [`REFINE_CHUNK`]).
const CULL_BLOCK: usize = 1 << 10;
const _: () = assert!(REFINE_CHUNK.is_multiple_of(CULL_BLOCK));

/// The 8 corners of the box of `points` (at least one).
fn box_corners(points: &[Point]) -> [Vector3<f64>; 8] {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for a in 0..3 {
            lo[a] = lo[a].min(p.position[a]);
            hi[a] = hi[a].max(p.position[a]);
        }
    }
    std::array::from_fn(|d| {
        Vector3::new(
            if d & 1 == 0 { lo[0] } else { hi[0] },
            if d & 2 == 0 { lo[1] } else { hi[1] },
            if d & 4 == 0 { lo[2] } else { hi[2] },
        )
    })
}

/// The thinning priority: support count, weight, then the stable group id (lower first).
fn before(a: usize, b: usize, c: &[Candidate]) -> bool {
    c[a].support.cmp(&c[b].support).then(c[a].weight.total_cmp(&c[b].weight)).then(b.cmp(&a)).is_gt()
}

/// The symmetric thinning test: normals within the angle (never opposed), each within the band
/// of the other's tangent plane, and the offset along the surface within the footprint.
fn compatible(a: &Candidate, b: &Candidate, params: &FusionParams) -> bool {
    let (na, nb) = (a.n.cast::<f64>(), b.n.cast::<f64>());
    if na.dot(&nb) < params.thin_normal_deg.to_radians().cos() {
        return false;
    }
    let d = b.p - a.p;
    if na.dot(&d).abs() > params.thin_band || nb.dot(&d).abs() > params.thin_band {
        return false;
    }
    let Some(m) = (na + nb).try_normalize(1e-12) else { return false };
    (d - m * m.dot(&d)).norm() <= params.thin_tangent
}

/// A group's place in the thinning rounds ([`thin`]).
pub(crate) const THIN_UNDECIDED: u8 = 0;
pub(crate) const THIN_KEPT: u8 = 1;
pub(crate) const THIN_REMOVED: u8 = 2;

/// One thinning round of a group from the states of the round before (`state`, by group): a
/// decided group stays; an undecided one is removed when a compatible group of higher priority
/// is kept, kept when every compatible group of higher priority is removed (or there is none),
/// and stays undecided otherwise.
fn thin_round(
    c: usize,
    others: &[usize],
    candidates: &[Candidate],
    params: &FusionParams,
    state: &[u8],
) -> u8 {
    if state[c] != THIN_UNDECIDED {
        return state[c];
    }
    let mut open = false;
    for &o in others {
        if before(o, c, candidates) && compatible(&candidates[c], &candidates[o], params) {
            match state[o] {
                THIN_KEPT => return THIN_REMOVED,
                THIN_UNDECIDED => open = true,
                _ => {}
            }
        }
    }
    if open { THIN_UNDECIDED } else { THIN_KEPT }
}

/// Whether a group lies in its node's own cell (within half a cell of the node along each
/// lattice axis), where no other node's group could hold its place more closely.
fn own_cell(c: &Candidate, lattice: &Lattice) -> bool {
    let n = lattice.node_at(c.node);
    (0..3).all(|a| (c.p[a] - n[a] as f64).abs() <= 0.5)
}

/// Step 4: thinning to one layer along the normal and to one point a place along the surface, in
/// [`FusionParams::thin_rounds`] rounds over the groups of the 27 nodes around each node
/// ([`thin_round`]). A group outside its node's own cell ([`own_cell`]) is removed first: the
/// trilinear spread gives a surface a group at every node within a cell of it, and the nodes whose
/// groups lie in their own cell form a layer at least one cell thick along any normal (half a
/// cell over the largest lattice-axis share of the normal on each side), so they still cover it.
/// The first round keeps the winners (no compatible group of higher priority), the second removes
/// the groups a winner replaces, and each further round decides the groups whose compatible
/// groups of higher priority the round before decided: the greedy choice in priority order, along
/// chains of as many groups as there are rounds. A group still undecided after the last round is
/// kept: a group is removed only when a compatible group that is kept replaces it, so the rounds
/// never make a hole. Only the groups of the tile's own nodes are kept
/// (and counted); the groups of [`crate::lattice::HALO`] node layers around them are enough, as a
/// round reads the rounds before it one node layer further out.
fn thin(
    candidates: &[Candidate],
    lattice: &Lattice,
    tile: &Tile,
    params: &FusionParams,
    counts: &mut FusionCounts,
) -> Vec<bool> {
    let alive: Vec<bool> = candidates.iter().map(|c| c.support > 0).collect();
    let nodes = lattice.nodes();
    let neighbours = |c: usize| -> Vec<usize> {
        let n = lattice.node_at(candidates[c].node);
        let mut out = Vec::new();
        for dz in -1i64..=1 {
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let m = [n[0] as i64 + dx, n[1] as i64 + dy, n[2] as i64 + dz];
                    if (0..3).any(|a| m[a] < 0 || m[a] >= nodes[a] as i64) {
                        continue;
                    }
                    let key = lattice.node_key([m[0] as u64, m[1] as u64, m[2] as u64]);
                    let lo = candidates.partition_point(|x| x.node < key);
                    let hi = candidates.partition_point(|x| x.node <= key);
                    out.extend((lo..hi).filter(|o| *o != c && alive[*o]));
                }
            }
        }
        out
    };
    let mut state: Vec<u8> = candidates
        .iter()
        .zip(&alive)
        .map(|(c, a)| if *a && own_cell(c, lattice) { THIN_UNDECIDED } else { THIN_REMOVED })
        .collect();
    for _ in 0..params.thin_rounds {
        // Each round reads only the round before it: the groups run in parallel.
        let next: Vec<u8> = (0..candidates.len())
            .into_par_iter()
            .map(|c| {
                if state[c] != THIN_UNDECIDED {
                    return state[c];
                }
                thin_round(c, &neighbours(c), candidates, params, &state)
            })
            .collect();
        // A round that decides nothing more ends them: the later ones would change nothing.
        let settled = next == state;
        state = next;
        if settled {
            break;
        }
    }
    let owned: Vec<bool> = candidates.par_iter().map(|c| tile.owns(lattice.node_at(c.node))).collect();
    let keep: Vec<bool> = state.iter().map(|s| *s != THIN_REMOVED).collect();
    counts.thinned +=
        keep.iter().zip(&alive).zip(&owned).filter(|((k, a), o)| **a && **o && !**k).count() as u64;
    keep.into_iter().zip(owned).map(|(k, o)| k && o).collect()
}

/// Step 5: the colour of each kept point: the mean in linear light over the images that
/// support it, weighted by the facing angle, stored sRGB-encoded. The images run in parallel;
/// their terms are summed in image order.
#[allow(clippy::too_many_arguments)]
fn colour<S: FusionSource + Sync>(
    source: &S,
    lattice: &Lattice,
    candidates: &[Candidate],
    owner: &[u32],
    index: &[Vec<u32>],
    supported: &[bool],
    keep: &[bool],
    counts: &mut FusionCounts,
) -> Result<Vec<[u8; 3]>, FuseError<S::Error>>
where
    S::Error: Send,
{
    // The terms of each image: (candidate, facing × rgb, facing), in its entry order.
    type Terms = Vec<(usize, [f64; 4])>;
    let per_image: Vec<Result<Terms, FuseError<S::Error>>> = index
        .par_iter()
        .enumerate()
        .map(|(i, entries)| {
            let used: Vec<usize> = entries
                .iter()
                .filter(|p| supported[**p as usize] && keep[owner[**p as usize] as usize])
                .map(|p| owner[*p as usize] as usize)
                .collect();
            if used.is_empty() {
                return Ok(Vec::new());
            }
            cancelled(source)?;
            // The facing weight and the raster position of each point the image colours.
            let read = |camera: &Camera, pose: &Pose| -> Vec<(usize, f64, Vector2<f64>)> {
                let centre = pose.centre();
                used.iter()
                    .filter_map(|&c| {
                        let x = lattice.to_internal(&candidates[c].p);
                        let n = lattice.dir_to_internal(&candidates[c].n.cast::<f64>());
                        let v = (centre - x).try_normalize(1e-12)?;
                        let facing = n.dot(&v);
                        if facing <= 0.0 {
                            return None;
                        }
                        match camera.project(&pose.scene_to_camera(&x)) {
                            Projection::InRaster(p) => Some((c, facing, p)),
                            _ => None,
                        }
                    })
                    .collect()
            };
            // Only the part of the photo the points fall in, where the source can tell it.
            let (img, reads) = match source.colour_frame(i).map_err(FuseError::Source)? {
                Some(f) => {
                    let reads = read(&f.camera, &f.pose);
                    let Some(window) = Window::around(reads.iter().map(|r| r.2), f.width, f.height, 0) else {
                        return Ok(Vec::new());
                    };
                    let img = tracing::info_span!("colour.read")
                        .in_scope(|| source.colour_in(i, window))
                        .map_err(FuseError::Source)?;
                    (img, reads)
                }
                None => {
                    let img = tracing::info_span!("colour.read")
                        .in_scope(|| source.colour(i))
                        .map_err(FuseError::Source)?;
                    let reads = read(&img.camera, &img.pose);
                    (img, reads)
                }
            };
            let _terms = tracing::info_span!("colour.terms", points = reads.len()).entered();
            let mut terms = Vec::with_capacity(reads.len());
            for (c, facing, px) in reads {
                let Some(rgb) = img.sample(&px) else { continue };
                terms.push((c, [facing * rgb[0], facing * rgb[1], facing * rgb[2], facing]));
            }
            Ok(terms)
        })
        .collect();
    let mut sums = vec![[0f64; 4]; candidates.len()];
    for terms in per_image {
        for (c, t) in terms? {
            let s = &mut sums[c];
            for k in 0..4 {
                s[k] += t[k];
            }
        }
    }
    let mut out = vec![[0u8; 3]; candidates.len()];
    for c in (0..candidates.len()).filter(|c| keep[*c]) {
        let s = sums[c];
        out[c] = if s[3] > 0.0 {
            [linear_to_srgb8(s[0] / s[3]), linear_to_srgb8(s[1] / s[3]), linear_to_srgb8(s[2] / s[3])]
        } else {
            counts.uncoloured += 1;
            [128, 128, 128]
        };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::analytic;
    use parallaxcraft_artifact::depth::VolumeBox;
    use parallaxcraft_mvs::testkit::plane_scene;

    fn candidate(node: u64, x: f64, support: u8) -> Candidate {
        Candidate {
            node,
            p: Vector3::new(x, 0.5, 0.5),
            n: Vector3::new(0.0, 0.0, 1.0),
            weight: 1.0,
            first: 0,
            count: 1,
            support,
        }
    }

    /// The cubes of a census block are counted once however many images or batches count them
    /// (the sketches merge as a union), and the estimates of many blocks sum to near the truth
    /// at any count a block holds: what the plan of the tiles sums over a tile's blocks.
    #[test]
    fn cube_sketches_count_distinct_cubes_across_merges() {
        for n in [3u64, 30, 300, 3000] {
            let (mut estimate, blocks) = (0.0, 200u64);
            for b in 0..blocks {
                // Three images see each cube of the block, each with its own sketch, merged.
                let mut merged = CubeSketch::default();
                for _image in 0..3 {
                    let mut own = CubeSketch::default();
                    for c in 0..n {
                        let cube = [b * 28 + c % 28, (c / 28) % 28, c / 784 + 1000 * b];
                        own.add(cube);
                        own.add(cube);
                    }
                    merged.merge(own);
                }
                estimate += merged.count();
            }
            let truth = (n * blocks) as f64;
            assert!((estimate / truth - 1.0).abs() < 0.06, "{n} cubes a block: {estimate} for {truth}");
        }
        assert_eq!(CubeSketch::default().count(), 0.0);
    }

    /// A block of points that a view cannot see by its box ([`view_sees_box`] over
    /// [`box_corners`]) holds no point that projects into the view's raster: the refine step
    /// passes over such blocks, and the tiles leave out such images, without losing a point.
    #[test]
    fn a_box_no_view_sees_holds_no_point_in_its_raster() -> Result<(), String> {
        let dp = DepthParams::default();
        let source = analytic(&plane_scene(5, 0.4, 4.0, 0.3, (64, 48), 60.0), &[[0.5; 3]], &dp)?;
        // Short runs of points scattered over a space much wider than the views see.
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let points: Vec<Point> = (0..4096)
            .map(|k| {
                let base = (k / 16) as f64;
                let x = [(base * 0.37).sin() * 6.0, (base * 0.71).cos() * 6.0, 1.0 + (base * 0.13) % 8.0];
                Point {
                    position: std::array::from_fn(|a| x[a] + 0.3 * next()),
                    normal: [0.0, 0.0, -1.0],
                    colour: None,
                    support: 1,
                }
            })
            .collect();
        let (mut culled, mut kept) = (0, 0);
        for views in &source.views {
            for block in points.chunks(16) {
                let corners = box_corners(block);
                if views.iter().any(|m| view_sees_box(&m.view, &corners)) {
                    kept += 1;
                    continue;
                }
                culled += 1;
                for p in block {
                    assert!(
                        owner_view(views, &Vector3::from(p.position)).is_none(),
                        "a point of a culled block"
                    );
                }
            }
        }
        assert!(culled > 0 && kept > 0, "{culled} culled, {kept} kept");
        Ok(())
    }

    #[test]
    fn thinning_keeps_the_end_of_a_chain() -> Result<(), FusionError> {
        // A replaces B, B would replace C, A and C are not compatible (0.8 cell apart along the
        // surface): the second pass removes only B.
        let lattice = Lattice::new(VolumeBox::axis_aligned([0.0; 3], [4.0; 3]), 1.0, 16)?;
        let params = FusionParams::default();
        let c = [candidate(0, 0.0, 3), candidate(0, 0.4, 2), candidate(1, 0.8, 1)];
        let mut counts = FusionCounts::default();
        let tile = Tile::whole(&lattice);
        assert_eq!(thin(&c, &lattice, &tile, &params, &mut counts), vec![true, false, true]);
        assert_eq!(counts.thinned, 1);
        Ok(())
    }

    /// Two images that agree on a depth in front of the surface do not keep it against the
    /// three that look past it; four against one do at the default ratio 3, not at 4 (then the
    /// point of one image's group that the four support goes too: step 6b made it support 2). The
    /// two keep it when two agreeing images are enough to keep a point (`see_keep`). A point of
    /// one image, a point on the surface and one hidden behind it stay, and with the vote off
    /// every point does.
    #[test]
    fn a_point_that_the_other_images_see_through_goes() -> Result<(), String> {
        let dp = DepthParams::default();
        let grey = [[0.5; 3]];
        let maps = |z: f64| analytic(&plane_scene(5, 0.4, z, 0.0, (64, 48), 60.0), &grey, &dp);
        let lattice =
            Lattice::new(VolumeBox::axis_aligned([-4.0, -4.0, 2.0], [4.0, 4.0, 6.0]), 0.07, 1 << 20)
                .map_err(|e| e.to_string())?;
        let point =
            |z, support| Point { position: [0.01, 0.01, z], normal: [0.0, 0.0, -1.0], colour: None, support };
        let cloud = [point(3.5, 2), point(3.5, 1), point(4.0, 2), point(4.5, 2)];
        let run = |wrong: usize,
                   see_through: bool,
                   see_ratio: f64,
                   see_keep: u32|
         -> Result<(u64, Vec<u8>, usize), String> {
            let mut source = maps(4.0)?;
            source.views.splice(..wrong, maps(3.5)?.views.drain(..wrong));
            let params = FusionParams { see_through, see_ratio, see_keep, ..FusionParams::default() };
            let mut points = cloud.to_vec();
            let dropped =
                refine(&source, &lattice, &params, &dp, &mut points).map_err(|e| format!("{e:?}"))?;
            Ok((dropped, points.iter().map(|p| p.support).collect(), points.len()))
        };
        let FusionParams { see_ratio: ratio, see_keep: keep, .. } = FusionParams::default();
        assert_eq!(run(2, true, ratio, keep)?, (1, vec![1, 2, 2], 3));
        assert_eq!(run(2, true, ratio, 2)?.0, 0);
        assert_eq!(run(4, true, ratio, keep)?, (0, vec![2, 2, 2, 2], 4));
        assert_eq!(run(4, true, 4.0, keep)?.0, 2);
        assert_eq!(run(2, false, ratio, keep)?.0, 0);
        Ok(())
    }

    /// Step 6b: a point of one image's group that more images support counts them less two
    /// ([`SUPPORT_LESS`]); a larger group count stays, and a point that only two or three images
    /// support, or none, keeps its group count.
    #[test]
    fn a_point_counts_every_image_that_supports_it_less_two() -> Result<(), String> {
        let dp = DepthParams::default();
        let grey = [[0.5; 3]];
        let maps = |z: f64| analytic(&plane_scene(5, 0.4, z, 0.0, (64, 48), 60.0), &grey, &dp);
        let lattice =
            Lattice::new(VolumeBox::axis_aligned([-4.0, -4.0, 2.0], [4.0, 4.0, 6.0]), 0.07, 1 << 20)
                .map_err(|e| e.to_string())?;
        let point =
            |z, support| Point { position: [0.01, 0.01, z], normal: [0.0, 0.0, -1.0], colour: None, support };
        let cloud = [point(4.0, 1), point(4.0, 4), point(3.0, 1)];
        let params = FusionParams { see_through: false, ..FusionParams::default() };
        let support = |wrong: usize| -> Result<Vec<u8>, String> {
            let mut source = maps(4.0)?;
            source.views.splice(..wrong, maps(3.5)?.views.drain(..wrong));
            let mut points = cloud.to_vec();
            refine(&source, &lattice, &params, &dp, &mut points).map_err(|e| format!("{e:?}"))?;
            Ok(points.iter().map(|p| p.support).collect())
        };
        assert_eq!(support(0)?, vec![3, 4, 1]);
        assert_eq!(support(2)?, vec![1, 4, 1]);
        Ok(())
    }

    /// Step 6c: a point of one image's group whose normal no image's test accepts (so step 6b
    /// gives it no support) counts as supported by two when at least `see_support` images agree
    /// with its depth, more than `see_ratio` (3) × those that see through it; too few that agree,
    /// or too many that see through, leave it at one.
    #[test]
    fn a_point_that_many_images_agree_with_counts_two() -> Result<(), String> {
        let dp = DepthParams::default();
        let grey = [[0.5; 3]];
        let maps = |z: f64| analytic(&plane_scene(5, 0.4, z, 0.0, (64, 48), 60.0), &grey, &dp);
        let lattice =
            Lattice::new(VolumeBox::axis_aligned([-4.0, -4.0, 2.0], [4.0, 4.0, 6.0]), 0.07, 1 << 20)
                .map_err(|e| e.to_string())?;
        // 60° from the maps' normals: past the normal tolerance of the support test.
        let tilted = [0.866, 0.0, -0.5];
        let cloud = [Point { position: [0.01, 0.01, 4.0], normal: tilted, colour: None, support: 1 }];
        let support = |through: usize, see_support: u32| -> Result<u8, String> {
            let mut source = maps(4.0)?;
            source.views.splice(..through, maps(4.5)?.views.drain(..through));
            let params = FusionParams { see_support, ..FusionParams::default() };
            let mut points = cloud.to_vec();
            refine(&source, &lattice, &params, &dp, &mut points).map_err(|e| format!("{e:?}"))?;
            Ok(points[0].support)
        };
        assert_eq!(support(0, 5)?, 2);
        assert_eq!(support(0, 6)?, 1);
        assert_eq!(support(1, 4)?, 2);
        assert_eq!(support(2, 3)?, 1);
        Ok(())
    }

    /// The vote of one image: a pixel beside the nearest one that shows the point's own surface
    /// (a depth edge) takes the see-through vote away; a hole and a nearer surface give none.
    #[test]
    fn an_image_sees_through_a_point_only_where_the_whole_window_lies_behind() -> Result<(), String> {
        let (dp, params) = (DepthParams::default(), FusionParams::default());
        let source = analytic(&plane_scene(2, 0.4, 4.0, 0.0, (64, 48), 60.0), &[[0.5; 3]], &dp)?;
        let map = &source.views[0][0];
        let (x, y) = (30usize, 20usize);
        let at = y * 64 + x;
        let p = map.view.point(x as f64, y as f64, 3.5);
        let facing = -p.normalize();
        let with = |changes: &[(usize, f32)]| {
            let mut seen = vec![4.0f32; 64 * 48];
            changes.iter().for_each(|(i, z)| seen[*i] = *z);
            vote(map, Some(&seen), &p, &facing, &params)
        };
        assert_eq!(with(&[]), Vote::Through);
        assert_eq!(vote(map, None, &p, &facing, &params), Vote::Through, "the map itself");
        assert_eq!(with(&[(at + 65, 3.5)]), Vote::None, "a depth edge");
        assert_eq!(with(&[(at + 65, 0.0)]), Vote::Through, "a hole beside it says nothing");
        assert_eq!(with(&[(at, 3.52)]), Vote::Agrees);
        assert_eq!(with(&[(at, 0.0)]), Vote::None, "a hole");
        assert_eq!(with(&[(at, 3.0)]), Vote::None, "hidden");
        Ok(())
    }

    /// pxc-hogd: an image that sees the surface at a slant reads a small offset of a point from
    /// the surface as a long gap along its ray. Measured along the normal, the gap of a point on
    /// the surface stays within `see_agree`; along the depth axis it was a see-through vote. A
    /// ray along the surface still counts the floor share of its gap.
    #[test]
    fn a_slanted_view_measures_the_gap_along_the_normal() -> Result<(), String> {
        let dp = DepthParams::default();
        let source = analytic(&plane_scene(2, 0.4, 4.0, 0.0, (64, 48), 60.0), &[[0.5; 3]], &dp)?;
        let map = &source.views[0][0];
        let p = map.view.point(30.0, 20.0, 3.5);
        let ray = p.normalize();
        let across = ray.cross(&Vector3::x()).normalize();
        // A normal at cosine 0.2 to the ray (78° from it), and one across the ray.
        let slanted = -(ray * 0.2 + across * 0.96f64.sqrt());
        let footprint = p.z / (map.view.fx * map.view.fy).sqrt();
        let behind_by = |footprints: f64| vec![(p.z + footprints * footprint) as f32; 64 * 48];
        let on = |gap: SeeGap, n: &Vector3<f64>, footprints: f64| {
            let params = FusionParams { see_gap: gap, ..FusionParams::default() };
            vote(map, Some(&behind_by(footprints)), &p, n, &params)
        };
        assert_eq!(
            on(SeeGap::Normal, &slanted, 4.0),
            Vote::Agrees,
            "4 footprints along the ray, 0.8 along the normal"
        );
        assert_eq!(on(SeeGap::Depth, &slanted, 4.0), Vote::Through);
        assert_eq!(
            on(SeeGap::Normal, &-ray, 4.0),
            Vote::Through,
            "a facing view sees the same gap either way"
        );
        assert_eq!(on(SeeGap::Normal, &-across, 4.0), Vote::Agrees, "the floor: 0.4 of a footprint");
        assert_eq!(on(SeeGap::Normal, &-across, 20.0), Vote::Through, "the floor: 2 footprints");
        Ok(())
    }
}
