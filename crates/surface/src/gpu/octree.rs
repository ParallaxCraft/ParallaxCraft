//! The votes and the TGV-L1 solve of method D on the GPU, the kernel `surface.octree`
//! (plans/speed.md §S4 "C8 surface", "Method D"): the device form of the reference vote rule of
//! [`crate::octree::vote`] and of [`crate::octree::solve`], between the octree
//! ([`Prepared`], made on the CPU) and the surface ([`Prepared::surface`], on the CPU).
//!
//! **Cells.** The cells of each cut are put in the Morton order of their lower corners and split
//! into chunks of [`CHUNK_CELLS`], each with its own buffers, so no binding passes the baseline
//! and the number of cells is bounded by the device's memory only. A chunk is compact in space, so
//! few of its cells have a neighbour in another one; those are copied after each half-step to two
//! exchange buffers that every chunk reads. Every half-step reads only what the one before wrote,
//! as on the CPU, so the result does not depend on the chunks or on the pass size.
//!
//! **Neighbours.** Per cell six links (along ±x, ±y, ±z): none, one cell of weight 1, or a list
//! of at most four cells with their weights: the rows of the gradient and of its transpose
//! ([`Grid::neighbours`], [`Grid::backward`]).
//!
//! **Votes.** Every map votes in every cell of every cut in the maps' stable order, one map on the
//! device at a time: its depth and radius as layer 0 of an `rg32float` array, the levels of its
//! pyramid side by side in layer 1. A cell votes for itself in each cut; a leaf that two cuts
//! hold gets the same votes in both, as on the CPU. The position of a cell in a view is the
//! whole-number offset of its centre from the camera centre (doubled finest units, so centres
//! are whole), then one matrix made in `f64` (§S3 rule 1).
//!
//! **Virtual views.** A map of a view of a fisheye or very wide photo holds the other views of
//! its physical image (their turns from its frame, calibrations and rasters): it votes only in the
//! cells whose ray it owns, as on the CPU ([`crate::octree::vote::Owner`]).
//!
//! **Band.** `f32` where the CPU votes in `f64` (the solve is `f32` on both): a sample at a bound
//! (the raster, a pyramid level) can fall the other way. [`super::check`] holds the share.
//!
//! **Memory.** [`gpu_memory`]: 52 bytes a cell of every cut (its key, votes and band count; 56
//! with the slot of the deeper inside votes, `inside_seen`), and about 130 bytes a cell of the cut
//! being solved.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::runner::{Buffer, PassStats, Runner, Staged};
use parallaxcraft_mvs::gpu::{Words, bind_group, words_of};
use rayon::prelude::*;

use crate::octree::tree::{Grid, corner};
use crate::octree::vote::{DepthImage, Pyramid, centres};
use crate::octree::{BINS, Cut, NO_PARENT, OctreeParams, Prepared, Solved};

/// The kernel id of the votes and the solve.
pub const OCTREE_KERNEL_ID: &str = "surface.octree";
/// The cells of a chunk: 48 MiB for its largest buffer (the duals).
pub const CHUNK_CELLS: usize = 1 << 20;
/// Cell steps of the first pass of a solve loop (the next ones are paced).
const FIRST_PASS_CELLS: u64 = 1 << 24;
/// The maps whose pyramids are made and packed together on the host.
const MAPS_AT_ONCE: usize = 8;
/// The pyramid levels a [`Words`] map view holds.
const MAX_LEVELS: usize = 32;
/// The other views of a map's physical image a [`Words`] map view holds (`octree.wgsl`).
const MAX_OTHERS: usize = 63;
const _: () = assert!(MAX_OTHERS + 1 >= parallaxcraft_mvs::view::MAX_VIEWS);
/// The 16-byte rows of a map view: 8 of the view, its levels, the count of the other views and 5
/// rows each.
const VIEW_ROWS: usize = 8 + MAX_LEVELS + 1 + 5 * MAX_OTHERS;

const NONE: u32 = u32::MAX;
const LIST: u32 = 1 << 31;
const EXCHANGE: u32 = 1 << 30;
const WGSL: &str = include_str!("octree.wgsl");
const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE;
const WRITTEN: wgpu::BufferUsages = STORAGE.union(wgpu::BufferUsages::COPY_DST);

/// The GPU memory of a task over maps of `pixels` pixels in all, the largest of `largest`, with
/// `samples` valid samples. The octree has about one leaf per two samples at most (0.35 and 0.48
/// on phone-28's two inputs), and its cuts 1.8 cells per leaf. A pixel of the largest map: 16
/// bytes of the texture (two layers of `rg32float`) and about 11 in each of the two stagings
/// (its level 0 and the levels above, rows aligned).
pub fn gpu_memory(samples: u64, largest: u64) -> u64 {
    (256 << 20) + 40 * largest + 128 * samples
}

/// One chunk of a cut on the host.
#[derive(Debug, Default)]
struct HostChunk {
    /// The cells, as their numbers in the grid.
    cells: Vec<u32>,
    links: Vec<u32>,
    /// Pairs of a cell and the bits of its weight.
    lists: Vec<u32>,
    /// The cells another chunk reads, as their places in the chunk.
    exported: Vec<u32>,
    export_first: u32,
}

/// A cut packed for the device: its chunks, with the links between their cells. Made on the
/// host before the task holds the device.
#[derive(Debug)]
struct HostCut {
    cells: usize,
    exports: u32,
    chunks: Vec<HostChunk>,
}

/// The bits of a coordinate spread to every third bit (19 bits).
fn spread(v: u32) -> u64 {
    let mut x = u64::from(v) & 0x1f_ffff;
    x = (x | x << 32) & 0x1f_0000_0000_ffff;
    x = (x | x << 16) & 0x1f_0000_ff00_00ff;
    x = (x | x << 8) & 0x100f_00f0_0f00_f00f;
    x = (x | x << 4) & 0x10c3_0c30_c30c_30c3;
    (x | x << 2) & 0x1249_2492_4924_9249
}

impl HostCut {
    fn new(grid: &Grid, chunk_cells: usize) -> Self {
        let n = grid.len();
        let mut order: Vec<(u64, u32)> = grid
            .keys
            .par_iter()
            .enumerate()
            .map(|(c, k)| {
                let p = corner(*k, grid.depth);
                (spread(p[0]) | spread(p[1]) << 1 | spread(p[2]) << 2, c as u32)
            })
            .collect();
        order.par_sort_unstable();
        // Where each cell went: its chunk and its place in it.
        let mut place = vec![0u32; n];
        for (at, (_, c)) in order.iter().enumerate() {
            place[*c as usize] = at as u32;
        }
        let chunk_of = |at: u32| at as usize / chunk_cells;
        // The cells that another chunk reads: both ends of a neighbour pair across two chunks
        // (the primal step reads the pairs the other way).
        let shared: Vec<AtomicU8> = (0..n).into_par_iter().map(|_| AtomicU8::new(0)).collect();
        if n > chunk_cells {
            (0..n).into_par_iter().for_each(|c| {
                for j in (0..3).flat_map(|a| grid.neighbours(c, a)) {
                    if chunk_of(place[c]) != chunk_of(place[*j as usize]) {
                        shared[c].store(1, Ordering::Relaxed);
                        shared[*j as usize].store(1, Ordering::Relaxed);
                    }
                }
            });
        }
        let mut chunks: Vec<HostChunk> = Vec::new();
        // The exchange slot of each shared cell.
        let mut slot = vec![NONE; if n > chunk_cells { n } else { 0 }];
        let mut exports = 0u32;
        for part in order.chunks(chunk_cells) {
            let mut chunk = HostChunk {
                cells: part.iter().map(|o| o.1).collect(),
                export_first: exports,
                ..HostChunk::default()
            };
            if n > chunk_cells {
                for (i, c) in chunk.cells.iter().enumerate() {
                    if shared[*c as usize].load(Ordering::Relaxed) != 0 {
                        slot[*c as usize] = exports;
                        exports += 1;
                        chunk.exported.push(i as u32);
                    }
                }
            }
            chunks.push(chunk);
        }
        drop(order);
        const PART: usize = 1 << 13;
        for (ci, chunk) in chunks.iter_mut().enumerate() {
            let name = |c: u32| {
                let at = place[c as usize];
                if chunk_of(at) == ci { at % chunk_cells as u32 } else { slot[c as usize] | EXCHANGE }
            };
            let parts: Vec<(Vec<u32>, Vec<u32>)> = chunk
                .cells
                .par_chunks(PART)
                .map(|cells| {
                    let (mut links, mut lists) = (Vec::with_capacity(6 * cells.len()), Vec::new());
                    let mut side: Vec<(u32, f32)> = Vec::new();
                    for c in cells {
                        for a in 0..6 {
                            side.clear();
                            if a < 3 {
                                let list = grid.neighbours(*c as usize, a);
                                side.extend(list.iter().map(|j| (*j, 1.0 / list.len() as f32)));
                            } else {
                                grid.backward(*c as usize, a - 3, &mut side);
                            }
                            links.push(match side.as_slice() {
                                [] => NONE,
                                [(j, 1.0)] => name(*j),
                                list => {
                                    // The place in the part's lists; moved below.
                                    let first = lists.len() as u32 / 2;
                                    lists.extend(list.iter().flat_map(|(j, w)| [name(*j), w.to_bits()]));
                                    LIST | (list.len() as u32 - 1) << 29 | first
                                }
                            });
                        }
                    }
                    (links, lists)
                })
                .collect();
            chunk.links.reserve_exact(6 * chunk.cells.len());
            chunk.lists.reserve_exact(parts.iter().map(|p| p.1.len()).sum());
            for (links, lists) in parts {
                let first = chunk.lists.len() as u32 / 2;
                let moved = |l: u32| if l != NONE && l & LIST != 0 { l + first } else { l };
                chunk.links.extend(links.into_iter().map(moved));
                chunk.lists.extend(lists);
            }
        }
        Self { cells: n, exports, chunks }
    }
}

/// The little-endian bytes of words.
fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// One map packed for the device: its levels 0 and the rest as two layers of (depth, radius),
/// and its view. A task packs each map as it reads it, in the place of the map
/// ([`Job::with_maps`]), so the device waits for no packing and the host never holds a map twice
/// (pxc-ylfr).
#[derive(Debug)]
pub struct PackedMap {
    sizes: [(u32, u32); 2],
    layers: [Vec<u8>; 2],
    view: Vec<u8>,
}

fn texels(depth: &[f32], radius: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; 8 * depth.len()];
    for ((t, d), r) in out.as_chunks_mut::<8>().0.iter_mut().zip(depth).zip(radius) {
        t[..4].copy_from_slice(&d.to_le_bytes());
        t[4..].copy_from_slice(&r.to_le_bytes());
    }
    out
}

impl PackedMap {
    /// The rectangles of its two layers in the map texture: each at the corner of its layer.
    fn rects(&self) -> [[u32; 5]; 2] {
        [0u32, 1].map(|z| [z, 0, 0, self.sizes[z as usize].0, self.sizes[z as usize].1])
    }

    /// `map` packed for the votes of `prepared` (its lattice and depth; not its maps).
    pub fn new(prepared: &Prepared<'_>, map: &DepthImage) -> Result<Self, GpuError> {
        let (lattice, v) = (&prepared.lattice, &map.view);
        let pyramid = Pyramid::new(map, true);
        let upper = &pyramid.levels[1..];
        if pyramid.levels.len() > MAX_LEVELS {
            return Err(GpuError::TooLarge(format!("{OCTREE_KERNEL_ID}: a pyramid of too many levels")));
        }
        // Level 1 at the corner, the smaller ones below each other beside it.
        let beside = upper.first().map_or(0, |l| l.width);
        let mut at = Vec::with_capacity(upper.len());
        let mut below = 0;
        for (i, _) in upper.iter().enumerate() {
            at.push(if i == 0 { (0, 0) } else { (beside, below) });
            below += if i == 0 { 0 } else { upper[i].height };
        }
        let width = (beside + upper.get(1).map_or(0, |l| l.width)).max(1);
        let height = upper.first().map_or(1, |l| l.height).max(below).max(1);
        let mut layer = vec![0u8; 8 * width as usize * height as usize];
        for (l, (x, y)) in upper.iter().zip(&at) {
            let w = l.width as usize;
            let rows = texels(&l.depth, &l.radius);
            for (r, row) in rows.chunks_exact(8 * w).enumerate() {
                let to = 8 * ((*y as usize + r) * width as usize + *x as usize);
                layer[to..to + 8 * w].copy_from_slice(row);
            }
        }
        // x_view = M (2 c − k − f): the rotation times half a finest cell, and the camera centre
        // in doubled finest units as a whole part and a rest.
        let half = lattice.cell / 2.0;
        let centre = lattice.to_lattice(&v.pose.centre()) * 2.0;
        if centre.iter().any(|c| c.is_nan() || c.abs() > f64::from(1 << 29)) {
            return Err(GpuError::TooLarge(format!("{OCTREE_KERNEL_ID}: a camera too far from the volume")));
        }
        let step = |a: usize| {
            let mut e = nalgebra::Vector3::zeros();
            e[a] = half;
            v.pose.rotation * lattice.dir_to_internal(&e)
        };
        let m = nalgebra::Matrix3::from_columns(&[step(0), step(1), step(2)]);
        let mut w = Words::default();
        for r in 0..3 {
            w.v4(&m.row(r).transpose(), 0.0);
        }
        let whole = centre.map(f64::floor);
        w.u(&[whole.x as i32 as u32, whole.y as i32 as u32, whole.z as i32 as u32, 0]);
        w.v4(&(centre - whole), 0.0);
        w.f(&[v.fx, v.fy, v.skew, (v.fx * v.fy).sqrt()]);
        w.f(&[v.cx, v.cy, f64::from(v.width), f64::from(v.height)]);
        let pr = &map.precision;
        w.u(&[pyramid.levels.len() as u32 - 1, prepared.fine.depth, pr.k.to_bits(), pr.slope.to_bits()]);
        w.u(&[0, 0, v.width, v.height]);
        for (l, (x, y)) in upper.iter().zip(&at) {
            w.u(&[*x, *y, l.width, l.height]);
        }
        for _ in pyramid.levels.len()..MAX_LEVELS {
            w.u(&[0; 4]);
        }
        // The other views of its physical image, for the owner rule.
        let others = map.owner.as_ref().map_or(&[][..], |o| o.others.as_slice());
        if others.len() > MAX_OTHERS {
            return Err(GpuError::TooLarge(format!("{OCTREE_KERNEL_ID}: an image of too many views")));
        }
        w.u(&[others.len() as u32, pr.lo.to_bits(), pr.hi.to_bits(), 0]);
        for o in others {
            for r in 0..3 {
                w.v4(&o.turn.row(r).transpose(), if r == 0 && o.before { 1.0 } else { 0.0 });
            }
            let v = &o.view;
            w.f(&[v.fx, v.fy, v.skew, 0.0]);
            w.f(&[v.cx, v.cy, f64::from(v.width), f64::from(v.height)]);
        }
        w.0.resize(16 * VIEW_ROWS, 0);
        Ok(Self {
            sizes: [(v.width, v.height), (width, height)],
            layers: [texels(&map.depth, &map.radius), layer],
            view: w.0,
        })
    }
}

/// The texture that the maps of a job are written into one after another, and the bind groups
/// of the votes that read it.
struct HeldMaps {
    extent: (u32, u32),
    texture: wgpu::Texture,
    groups: Vec<wgpu::BindGroup>,
}

/// The buffers of a chunk that live from the votes to the end of its cut's solve.
struct Votes {
    cells: u32,
    chunk: Buffer,
    counts: Buffer,
    band: Buffer,
}

/// The device time of the parts of a job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OctreeStats {
    pub votes: PassStats,
    pub solve: PassStats,
}

/// The votes and the solve of one octree, packed for the device.
#[derive(Debug)]
pub struct Job {
    cuts: Vec<HostCut>,
    /// The maps packed before the device is held ([`Job::with_maps`]); `None`: the job packs the
    /// maps of the octree, [`MAPS_AT_ONCE`] at a time, as it votes.
    maps: Option<Vec<PackedMap>>,
}

impl Job {
    /// Packs the cuts of `prepared` on the host: what a task does before it holds the device. A
    /// method the kernel does not have (the trial vote rule 0, summed votes) is
    /// [`GpuError::TooLarge`]: the CPU variant takes it.
    pub fn new(prepared: &Prepared<'_>, chunk_cells: usize) -> Result<Self, GpuError> {
        let p = &prepared.params;
        if p.vote_rule != 1 || !p.own_votes || !p.start_zero {
            return Err(GpuError::TooLarge(format!(
                "{OCTREE_KERNEL_ID}: only the reference vote rule with own votes from 0"
            )));
        }
        let chunk_cells = chunk_cells.clamp(1, CHUNK_CELLS);
        let cuts = prepared.cuts.iter().map(|c| HostCut::new(prepared.grid(c), chunk_cells)).collect();
        Ok(Self { cuts, maps: None })
    }

    /// The job with its maps packed beforehand ([`PackedMap::new`]), in the maps' stable order:
    /// it votes with these and not with the octree's maps, which may be none.
    pub fn with_maps(self, maps: Vec<PackedMap>) -> Self {
        Self { maps: Some(maps), ..self }
    }

    /// The votes and the solve on the device, in passes of at most `pass_steps` iterations
    /// (`None`: paced); the solved field as [`Prepared::solve`] gives it, within the band of
    /// [`super::check`].
    pub fn run(
        mut self,
        runner: &Runner,
        prepared: &Prepared<'_>,
        pass_steps: Option<u64>,
        cancel: &AtomicBool,
    ) -> Result<(Solved, OctreeStats), GpuError> {
        let mut stats = OctreeStats::default();
        if self.cuts.is_empty() {
            return Ok((Solved::default(), stats));
        }
        let packed = self.maps.take();
        let (mut votes, spent) = self.votes(runner, prepared, packed, cancel)?;
        stats.votes = spent;
        let rules = runner.upload(
            "surface.octree.rules",
            &solve_rules(&prepared.params),
            wgpu::BufferUsages::UNIFORM,
        )?;
        // The fields (v, u) of the cut before, by its grid's cells.
        let mut before: Vec<[f32; 4]> = Vec::new();
        let mut solved = Solved::default();
        let last = self.cuts.len() - 1;
        for (i, (cut, host)) in prepared.cuts.iter().zip(self.cuts).enumerate() {
            let solve = Solve::new(runner, &rules, cut, host, votes.remove(0), &before)?;
            stats.solve =
                stats.solve + solve.iterate(u64::from(prepared.params.iterations), pass_steps, cancel)?;
            if i == last {
                solved = solve.result(cancel)?;
            } else {
                before = solve.fields()?;
            }
        }
        Ok((solved, stats))
    }

    /// The votes of every map in every chunk of every cut.
    fn votes(
        &self,
        runner: &Runner,
        prepared: &Prepared<'_>,
        packed: Option<Vec<PackedMap>>,
        cancel: &AtomicBool,
    ) -> Result<(Vec<Vec<Votes>>, PassStats), GpuError> {
        let p = &prepared.params;
        let pipeline = runner.pipeline("surface.octree.vote", WGSL, "vote")?;
        let mut w = Words::default();
        w.f(&[p.vote_radius * prepared.lattice.cell / 2.0, prepared.lattice.cell, p.sigma, p.inside]);
        w.f(&[f64::from(p.front_weight), f64::from(p.behind_weight), p.front_until, f64::from(p.saturation)]);
        w.f(&[p.fade[0], p.fade[1], p.inside_seen, p.inside_backed]);
        w.f(&[p.inside_many, p.distance_weight, p.footprint, 0.0]);
        let rules = runner.upload("surface.octree.vote.rules", &w.0, wgpu::BufferUsages::UNIFORM)?;
        let view = runner.buffer(
            "surface.octree.view",
            16 * VIEW_ROWS as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        // Deeper inside votes wait in one more slot a cell until every map voted ([`fold`]).
        let deep = p.inside > 0.0 && p.inside_seen > p.inside;
        let slots = BINS as u64 + u64::from(deep);
        let mut out = Vec::with_capacity(self.cuts.len());
        let mut keys = Vec::new();
        for (cut, host) in prepared.cuts.iter().zip(&self.cuts) {
            let grid = prepared.grid(cut);
            let mut chunks = Vec::with_capacity(host.chunks.len());
            for c in &host.chunks {
                let bytes: Vec<u8> =
                    c.cells.iter().flat_map(|i| grid.keys[*i as usize].to_le_bytes()).collect();
                keys.push(runner.upload("surface.octree.keys", &bytes, STORAGE)?);
                let cells = c.cells.len() as u32;
                let words = [cells, c.export_first, c.exported.len() as u32, 0];
                chunks.push(Votes {
                    cells,
                    chunk: runner.upload(
                        "surface.octree.chunk",
                        &bytes_of(&words),
                        wgpu::BufferUsages::UNIFORM,
                    )?,
                    counts: zeroed(runner, "surface.octree.counts", u64::from(cells) * 4 * slots)?,
                    band: zeroed(runner, "surface.octree.band", u64::from(cells) * 4)?,
                });
            }
            out.push(chunks);
        }
        let all: Vec<&Votes> = out.iter().flatten().collect();
        let mut stats = PassStats { device: Some(std::time::Duration::ZERO), ..PassStats::default() };
        // One texture for every map, as large as the largest map's layers (known ahead for maps
        // packed beforehand, else grown as a larger map comes): each map writes its rectangles
        // into it, and the votes read only those (the view's level rectangles), so the texture
        // and the votes' bind groups are made once a job, not once a map (pxc-ylfr).
        let make_held = |need: (u32, u32)| -> Result<HeldMaps, GpuError> {
            let (texture, pyramid) = runner.empty_texture_array(
                "surface.octree.map",
                wgpu::TextureFormat::Rg32Float,
                (need.0, need.1, 2),
            )?;
            let groups: Vec<wgpu::BindGroup> = all
                .iter()
                .zip(&keys)
                .map(|(v, k)| {
                    bind_group(
                        runner,
                        "surface.octree.vote",
                        &pipeline,
                        0,
                        &[
                            (1, v.chunk.binding()),
                            (11, view.binding()),
                            (12, rules.binding()),
                            (13, k.binding()),
                            (14, v.counts.binding()),
                            (15, v.band.binding()),
                            (16, wgpu::BindingResource::TextureView(&pyramid)),
                        ],
                    )
                })
                .collect::<Result<_, _>>()?;
            Ok(HeldMaps { extent: need, texture, groups })
        };
        // The votes of the map in the texture (its view written), in every chunk.
        let vote_passes = |groups: &[wgpu::BindGroup]| -> Result<PassStats, GpuError> {
            runner.run_paced_passes(
                "surface.octree.vote",
                all.len() as u64,
                (4, 1 << 10),
                cancel,
                |encoder, items| {
                    let mut cp = compute(encoder, "surface.octree.vote");
                    cp.set_pipeline(&pipeline);
                    for i in items {
                        cp.set_bind_group(0, &groups[i as usize], &[]);
                        cp.dispatch_workgroups(all[i as usize].cells.div_ceil(64), 1, 1);
                    }
                    Ok(())
                },
                |_, _| {},
            )
        };
        match packed {
            // Two stagings in turn: the next map is copied into one while the device copies the
            // map before from the other and votes with it (pxc-ay14: one map after another, the
            // device waited for each copy into the staging, 6-10 s of a block's device time
            // whatever its leaves). The copy to the texture is submitted after the votes before
            // it ran, so each map's votes read that map, in the maps' order.
            Some(packed) => {
                if packed.is_empty() {
                    return Ok((out, stats));
                }
                let need = packed.iter().fold((1, 1), |(w, h), m| {
                    (w.max(m.sizes[0].0).max(m.sizes[1].0), h.max(m.sizes[0].1).max(m.sizes[1].1))
                });
                let largest = packed.iter().map(|m| Runner::staged_len(8, &m.rects())).max().unwrap_or(0);
                let held = make_held(need)?;
                let usage = wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC;
                let stagings = [
                    runner.buffer("surface.octree.staging", largest, usage)?,
                    runner.buffer("surface.octree.staging", largest, usage)?,
                ];
                let fill =
                    |map: Option<PackedMap>, b: &Buffer| -> Result<Option<(Staged, Vec<u8>)>, GpuError> {
                        let Some(mut map) = map else { return Ok(None) };
                        let rects = map.rects();
                        let staged =
                            runner.fill_staging("surface.octree.map", b, &held.texture, &rects, |z| {
                                Some(std::mem::take(&mut map.layers[z]))
                            })?;
                        Ok(Some((staged, map.view)))
                    };
                let mut maps = packed.into_iter();
                let mut next = fill(maps.next(), &stagings[0])?;
                let mut k = 0;
                while let Some((staged, map_view)) = next.take() {
                    runner.copy_staged("surface.octree.map", &stagings[k % 2], &held.texture, &staged)?;
                    runner.scoped(|| runner.queue().write_buffer(view.wgpu(), 0, &map_view))?;
                    let (upcoming, other) = (maps.next(), &stagings[(k + 1) % 2]);
                    let (filled, ran) = rayon::join(|| fill(upcoming, other), || vote_passes(&held.groups));
                    stats = stats + ran?;
                    next = filled?;
                    k += 1;
                }
            }
            None => {
                let mut held: Option<HeldMaps> = None;
                // The staging that each map's layers go through to the texture, grown as a
                // larger map comes.
                let mut staging: Option<Buffer> = None;
                let mut fits = (1, 1);
                for maps in prepared.maps.chunks(MAPS_AT_ONCE) {
                    let packed: Vec<PackedMap> =
                        maps.par_iter().map(|m| PackedMap::new(prepared, m)).collect::<Result<_, _>>()?;
                    for mut map in packed {
                        let need = map.sizes.iter().fold(fits, |(w, h), s| (w.max(s.0), h.max(s.1)));
                        if held.as_ref().is_none_or(|h| h.extent != need) {
                            fits = need;
                            held = Some(make_held(need)?);
                        }
                        let rects = map.rects();
                        let need = Runner::staged_len(8, &rects);
                        if staging.as_ref().is_none_or(|b: &Buffer| b.len() < need) {
                            staging = Some(runner.buffer(
                                "surface.octree.staging",
                                need,
                                wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                            )?);
                        }
                        let (Some(h), Some(b)) = (held.as_ref(), staging.as_ref()) else {
                            return Err(GpuError::Kernel("no map texture".into()));
                        };
                        runner.write_texture_layers_through(
                            "surface.octree.map",
                            b,
                            &h.texture,
                            &rects,
                            |z| Some(std::mem::take(&mut map.layers[z])),
                        )?;
                        runner.scoped(|| runner.queue().write_buffer(view.wgpu(), 0, &map.view))?;
                        stats = stats + vote_passes(&h.groups)?;
                    }
                }
            }
        }
        if deep {
            stats = stats + fold(runner, &all, &rules, cancel)?;
        }
        Ok((out, stats))
    }
}

/// The deeper inside votes of every chunk's cells into their first bin where a map sees through
/// the cell (the `fold` entry), after every map voted.
fn fold(runner: &Runner, all: &[&Votes], rules: &Buffer, cancel: &AtomicBool) -> Result<PassStats, GpuError> {
    let pipeline = runner.pipeline("surface.octree.fold", WGSL, "fold")?;
    let groups: Vec<wgpu::BindGroup> = all
        .iter()
        .map(|v| {
            bind_group(
                runner,
                "surface.octree.fold",
                &pipeline,
                0,
                &[
                    (1, v.chunk.binding()),
                    (12, rules.binding()),
                    (14, v.counts.binding()),
                    (15, v.band.binding()),
                ],
            )
        })
        .collect::<Result<_, _>>()?;
    runner.run_paced_passes(
        "surface.octree.fold",
        all.len() as u64,
        (4, 1 << 10),
        cancel,
        |encoder, items| {
            let mut cp = compute(encoder, "surface.octree.fold");
            cp.set_pipeline(&pipeline);
            for i in items {
                cp.set_bind_group(0, &groups[i as usize], &[]);
                cp.dispatch_workgroups(all[i as usize].cells.div_ceil(64), 1, 1);
            }
            Ok(())
        },
        |_, _| {},
    )
}

fn compute<'e>(encoder: &'e mut wgpu::CommandEncoder, label: &str) -> wgpu::ComputePass<'e> {
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None })
}

/// A storage buffer of `len` zero bytes (a pooled buffer keeps the bytes of its last use).
fn zeroed(runner: &Runner, label: &str, len: u64) -> Result<Buffer, GpuError> {
    let limit = runner.limits().max_storage_buffer_binding_size;
    if len > limit {
        return Err(GpuError::TooLarge(format!("{label}: {len} bytes, where the baseline binds {limit}")));
    }
    let buffer = runner.buffer(label, len, WRITTEN | wgpu::BufferUsages::COPY_SRC)?;
    runner.scoped(|| {
        let mut encoder =
            runner.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        encoder.clear_buffer(buffer.wgpu(), 0, None);
        runner.queue().submit([encoder.finish()]);
    })?;
    Ok(buffer)
}

fn solve_rules(p: &OctreeParams) -> Vec<u8> {
    let mut w = Words::default();
    w.f(&[p.lambda_tv, p.lambda_tgv, p.lambda_data, p.normalise].map(f64::from));
    w.f(&[f64::from(if p.tgv { 1.0f32 / 3.0 } else { 0.5 }), 0.5]).u(&[u32::from(p.tgv), 0]);
    w.f(&centres().map(f64::from)).f(&[0.0; 2]);
    w.0
}

/// A chunk of the cut being solved.
struct Chunk {
    cells: u32,
    exports: u32,
    votes: Votes,
    fields: Buffer,
    /// The bind groups of the four entries, in the order they run.
    groups: [wgpu::BindGroup; 4],
    _held: Vec<Buffer>,
}

/// The solve of one cut on the device.
struct Solve<'r> {
    runner: &'r Runner,
    cells: usize,
    /// The grid cell of each cell of each chunk.
    places: Vec<Vec<u32>>,
    chunks: Vec<Chunk>,
    pipelines: [wgpu::ComputePipeline; 4],
    _exchange: [Buffer; 2],
}

/// The entries of a step in the order they run.
const ENTRIES: [(&str, &str); 4] = [
    ("surface.octree.dual", "dual_step"),
    ("surface.octree.export_dual", "export_dual"),
    ("surface.octree.primal", "primal_step"),
    ("surface.octree.export_bar", "export_bar"),
];

impl<'r> Solve<'r> {
    fn new(
        runner: &'r Runner,
        rules: &Buffer,
        cut: &Cut,
        host: HostCut,
        votes: Vec<Votes>,
        before: &[[f32; 4]],
    ) -> Result<Self, GpuError> {
        let [a, b, c, d] = ENTRIES;
        let pipelines = [
            runner.pipeline(a.0, WGSL, a.1)?,
            runner.pipeline(b.0, WGSL, b.1)?,
            runner.pipeline(c.0, WGSL, c.1)?,
            runner.pipeline(d.0, WGSL, d.1)?,
        ];
        let exports = u64::from(host.exports.max(1));
        let dual_x = zeroed(runner, "surface.octree.dual_x", 48 * exports)?;
        // The fields each shared cell starts from (the first dual step reads them).
        let start = |c: u32| -> [f32; 4] {
            match cut.parent.get(c as usize) {
                Some(p) if *p != NO_PARENT => before[*p as usize],
                _ => [0.0; 4],
            }
        };
        let fields_bytes = |cells: &mut dyn Iterator<Item = u32>| -> Vec<u8> {
            cells.flat_map(&start).flat_map(f32::to_le_bytes).collect()
        };
        let mut shared = host.chunks.iter().flat_map(|c| c.exported.iter().map(|i| c.cells[*i as usize]));
        let mut bytes = fields_bytes(&mut shared);
        bytes.resize(16 * exports as usize, 0);
        check_binding(runner, bytes.len())?;
        let bar_x = runner.upload("surface.octree.bar_x", &bytes, STORAGE)?;
        let mut chunks = Vec::with_capacity(host.chunks.len());
        let mut places = Vec::with_capacity(host.chunks.len());
        for (c, votes) in host.chunks.into_iter().zip(votes) {
            let bytes = fields_bytes(&mut c.cells.iter().copied());
            let fields =
                runner.upload("surface.octree.fields", &bytes, WRITTEN | wgpu::BufferUsages::COPY_SRC)?;
            let bar = runner.upload("surface.octree.bar", &bytes, STORAGE)?;
            let dual = zeroed(runner, "surface.octree.dual", 48 * u64::from(votes.cells))?;
            let some = |words: Vec<u32>| if words.is_empty() { vec![0; 2] } else { words };
            let links = runner.upload("surface.octree.links", &bytes_of(&c.links), STORAGE)?;
            let lists = some(c.lists);
            check_binding(runner, 4 * lists.len())?;
            let lists = runner.upload("surface.octree.lists", &bytes_of(&lists), STORAGE)?;
            let exports = c.exported.len() as u32;
            let exported = runner.upload("surface.octree.exported", &bytes_of(&some(c.exported)), STORAGE)?;
            let group = |i: usize, entries: &[(u32, wgpu::BindingResource<'_>)]| {
                bind_group(runner, ENTRIES[i].0, &pipelines[i], 0, entries)
            };
            let groups = [
                group(
                    0,
                    &[
                        (0, rules.binding()),
                        (1, votes.chunk.binding()),
                        (2, links.binding()),
                        (3, lists.binding()),
                        (4, bar.binding()),
                        (5, dual.binding()),
                        (6, bar_x.binding()),
                    ],
                )?,
                group(
                    1,
                    &[
                        (1, votes.chunk.binding()),
                        (5, dual.binding()),
                        (7, dual_x.binding()),
                        (10, exported.binding()),
                    ],
                )?,
                group(
                    2,
                    &[
                        (0, rules.binding()),
                        (1, votes.chunk.binding()),
                        (2, links.binding()),
                        (3, lists.binding()),
                        (4, bar.binding()),
                        (5, dual.binding()),
                        (7, dual_x.binding()),
                        (8, votes.counts.binding()),
                        (9, fields.binding()),
                    ],
                )?,
                group(
                    3,
                    &[
                        (1, votes.chunk.binding()),
                        (4, bar.binding()),
                        (6, bar_x.binding()),
                        (10, exported.binding()),
                    ],
                )?,
            ];
            chunks.push(Chunk {
                cells: votes.cells,
                exports,
                votes,
                fields,
                groups,
                _held: vec![bar, dual, links, lists, exported],
            });
            places.push(c.cells);
        }
        Ok(Self { runner, cells: host.cells, places, chunks, pipelines, _exchange: [bar_x, dual_x] })
    }

    /// `steps` iterations.
    fn iterate(
        &self,
        steps: u64,
        pass_steps: Option<u64>,
        cancel: &AtomicBool,
    ) -> Result<PassStats, GpuError> {
        let record = |encoder: &mut wgpu::CommandEncoder, items: std::ops::Range<u64>| {
            let mut cp = compute(encoder, "surface.octree.solve");
            for _ in items {
                for (e, pipeline) in self.pipelines.iter().enumerate() {
                    let export = e % 2 == 1;
                    cp.set_pipeline(pipeline);
                    for c in self.chunks.iter().filter(|c| !export || c.exports > 0) {
                        cp.set_bind_group(0, &c.groups[e], &[]);
                        cp.dispatch_workgroups(if export { c.exports } else { c.cells }.div_ceil(64), 1, 1);
                    }
                }
            }
            Ok(())
        };
        match pass_steps {
            Some(n) => self.runner.run_passes(steps, n, cancel, record, |_, _| {}),
            None => {
                // The steps of cuts of about one size are alike.
                let label = format!("surface.octree.solve.{}", self.cells.max(1).ilog2());
                let first = (FIRST_PASS_CELLS / self.cells.max(1) as u64).max(1);
                self.runner.run_paced_passes(&label, steps, (first, steps), cancel, record, |_, _| {})
            }
        }
    }

    /// The fields (v, u) by grid cell.
    fn fields(&self) -> Result<Vec<[f32; 4]>, GpuError> {
        let mut out = vec![[0f32; 4]; self.cells];
        for (c, cells) in self.chunks.iter().zip(&self.places) {
            let bytes = self.runner.download(&c.fields)?;
            for (f, i) in bytes.as_chunks::<16>().0.iter().zip(cells) {
                let w = f.as_chunks::<4>().0;
                out[*i as usize] = std::array::from_fn(|k| f32::from_le_bytes(w[k]));
            }
        }
        Ok(out)
    }

    /// The solved field of the leaves with their votes.
    fn result(&self, cancel: &AtomicBool) -> Result<Solved, GpuError> {
        let mut out = Solved {
            u: vec![0f32; self.cells],
            band: vec![0u8; self.cells],
            agree: vec![0u8; self.cells],
            through: vec![0u8; self.cells],
            voted: 0,
            voted_at: vec![false; self.cells],
        };
        let pipeline = self.runner.pipeline("surface.octree.gather", WGSL, "gather")?;
        for (c, cells) in self.chunks.iter().zip(&self.places) {
            let result = self.runner.buffer(
                "surface.octree.result",
                8 * u64::from(c.cells),
                STORAGE | wgpu::BufferUsages::COPY_SRC,
            )?;
            let group = bind_group(
                self.runner,
                "surface.octree.gather",
                &pipeline,
                0,
                &[
                    (1, c.votes.chunk.binding()),
                    (8, c.votes.counts.binding()),
                    (9, c.fields.binding()),
                    (15, c.votes.band.binding()),
                    (17, result.binding()),
                ],
            )?;
            self.runner.run_passes(
                1,
                1,
                cancel,
                |encoder, _| {
                    let mut cp = compute(encoder, "surface.octree.gather");
                    cp.set_pipeline(&pipeline);
                    cp.set_bind_group(0, &group, &[]);
                    cp.dispatch_workgroups(c.cells.div_ceil(64), 1, 1);
                    Ok(())
                },
                |_, _| {},
            )?;
            let words: Vec<u32> = words_of(&self.runner.download(&result)?).collect();
            for (w, i) in words.as_chunks::<2>().0.iter().zip(cells) {
                out.u[*i as usize] = f32::from_bits(w[0]);
                out.band[*i as usize] = (w[1] & 255) as u8;
                out.agree[*i as usize] = (w[1] >> 16 & 255) as u8;
                out.through[*i as usize] = (w[1] >> 24) as u8;
                out.voted += u64::from(w[1] >> 8 & 1);
                out.voted_at[*i as usize] = w[1] >> 8 & 1 != 0;
            }
        }
        Ok(out)
    }
}

fn check_binding(runner: &Runner, len: usize) -> Result<(), GpuError> {
    let limit = runner.limits().max_storage_buffer_binding_size;
    if len as u64 > limit {
        return Err(GpuError::TooLarge(format!(
            "{OCTREE_KERNEL_ID}: a list of {len} bytes, where the baseline binds {limit}"
        )));
    }
    Ok(())
}
