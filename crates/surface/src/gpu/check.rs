//! The check rows of the C8 kernels (plans/speed.md §S3 "Check, self-test, report"): the GPU
//! volume and the GPU support vote against their CPU kernels on the tiny scenes of the surface
//! tests (true depth of planes from the test kit of `parallaxcraft-mvs`), every tile of each.
//! The GPU reads each map in the window of the tile, as the stage uploads it; the CPU reads the
//! whole map.
//!
//! **The band.** The GPU computes in `f32` what the CPU computes in `f64`; a voxel's state is a
//! decision against bounds (the band, the grazing limit, the compatibility of distances and
//! normals) and a vote is one too, so a value at a bound can fall the other way (tolerant, §S3
//! rule 7). The bars, from the error budget of the surface (plans/speed.md §S4 "C8 surface"): the
//! voxels whose state differs are at most [`STATE_SHARE`] of the voxels the CPU knows (of the
//! measured ones where it knows none: opposed observations); the distance of a voxel
//! known on both is within [`DISTANCE_VOXELS`] of a voxel (the extraction interpolates the zero
//! crossing from two of them: the vertex moves by about as much); the weight within
//! [`WEIGHT_RELATIVE`]; the votes and the patches kept differ on at most [`SUPPORT_SHARE`].
//!
//! The row of `surface.octree` (method D) solves the same scenes on both paths from one octree,
//! and one more where a photo comes as two overlapping virtual views (the owner rule): its bars
//! are [`OCTREE_SHARE`] of the leaves and [`VERTEX_SHARE`] of the vertices.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{DepthView, VolumeBox, encode_normal};
use parallaxcraft_artifact::surface::{BRICK_VOXELS, Candidates, CandidatesHeader, VoxelState, VoxelTile};
use parallaxcraft_fusion::lattice::Lattice;
use parallaxcraft_fusion::volume::{Accumulator, View, VolumeParams, tile_voxels, tile_window, tiles};
use parallaxcraft_gpu::GpuError;
use parallaxcraft_gpu::check::{Decisions, KernelCheck, Output, Run, Tolerance, Values};
use parallaxcraft_gpu::runner::{PassStats, Runner};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_mvs::testkit::{TestCamera, TestScene, plane_scene};
use parallaxcraft_mvs::view::view_geometry;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, Pose};

use super::SUPPORT_KERNEL_ID;
use super::octree::{CHUNK_CELLS, Job, OCTREE_KERNEL_ID};
use super::support::{CONTRADICTS, NEITHER, SUPPORTS, add_votes, votes};
use super::volume::{TileMap, VOLUME_KERNEL_ID, integrate};
use crate::extract::{Field, extract};
use crate::octree::vote::{DepthImage, Owner};
use crate::octree::{OctreeParams, Prepared, Solved};
use crate::select::patch_samples;
use crate::support::{ImageVote, PatchSamples, Tally, vote};

/// The voxels whose state may differ, as a share of the voxels the CPU knows.
pub const STATE_SHARE: f64 = 0.005;
/// The largest distance difference of a voxel known on both paths, in voxels.
pub const DISTANCE_VOXELS: f64 = 0.01;
/// The largest relative weight difference of a voxel known on both paths.
pub const WEIGHT_RELATIVE: f64 = 1e-4;
/// The share of the votes (patch and image), and of the patches kept, that may differ.
pub const SUPPORT_SHARE: f64 = 0.01;

fn kernel_error(e: impl std::fmt::Display) -> GpuError {
    GpuError::Kernel(e.to_string())
}

fn measure(name: &'static str, value: f64, bar: f64) -> Output {
    Output { name, values: Values::Measure { value, bar }, valid: None }
}

/// The true filtered map of one camera of a test scene: the true depth of every pixel whose
/// surface point is in the work volume, with confidence 3 (two supporting neighbours).
#[derive(Clone, Debug)]
pub struct TruthMap {
    pub view: DepthView,
    pub depth: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
    pub valid: Vec<bool>,
    pub confidence: Vec<u8>,
}

impl TruthMap {
    fn new(scene: &TestScene, cam: &TestCamera) -> Result<Self, String> {
        let view = view_geometry(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?;
        Self::of_view(scene, view)
    }

    /// The true map of `view`, a photo's or a virtual view of one.
    fn of_view(scene: &TestScene, view: DepthView) -> Result<Self, String> {
        let rotation = scene.volume.rotation()?;
        let n = view.pixels();
        let (mut depth, mut normal, mut valid) = (vec![0f32; n], vec![[0i16; 2]; n], vec![false; n]);
        for i in 0..n {
            let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
            if let Some((z, nrm)) = scene.surface(&view, u, v) {
                let b = rotation * view.pose.camera_to_scene(&view.point(u, v, z));
                if (0..3).all(|a| scene.volume.min[a] <= b[a] && b[a] <= scene.volume.max[a]) {
                    depth[i] = z as f32;
                    normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
                    valid[i] = true;
                }
            }
        }
        let confidence = valid.iter().map(|v| if *v { 3 } else { 0 }).collect();
        Ok(Self { view, depth, normal, valid, confidence })
    }

    /// The map on the device for tile `t` of a case: its window of the tile, as the stage
    /// uploads it ([`tile_window`]; the CPU side of the rows reads the whole map).
    pub fn tile_map(&self, case: &Case, t: [u64; 3]) -> TileMap<'_> {
        let deepest = self
            .depth
            .iter()
            .zip(&self.valid)
            .filter(|(_, v)| **v)
            .fold(0.0f64, |m, (d, _)| m.max(f64::from(*d)));
        TileMap {
            view: self.view,
            region: [0, 0, self.view.width, self.view.height],
            depth: &self.depth,
            normal: &self.normal,
            valid: &self.valid,
            confidence: &self.confidence,
            window: tile_window(&case.lattice, &case.volume, &case.depth, t, &self.view, deepest),
        }
    }

    /// The map on the CPU.
    pub fn sample_map(&self, depth: &DepthParams) -> SampleMap {
        SampleMap::new(self.view, &self.depth, &self.normal, &self.valid, depth)
    }
}

/// A case of the rows: a scene, its lattice and its tiles.
#[derive(Clone, Debug)]
pub struct Case {
    pub scene: TestScene,
    pub lattice: Lattice,
    pub volume: VolumeParams,
    pub depth: DepthParams,
    /// The depth added to every valid sample of the first map (an image that measures the
    /// surface too far), in scene units.
    pub far: f64,
}

/// The cases of the rows.
const CASES: &[&str] = &[
    "true maps of a tilted plane, three views, voxel 0.15, tiles of 8 cells",
    "true maps of a plane through a layer of lattice corners, voxel 1/8, tiles of 16 cells",
    "true maps of a plane across the boundary of a rotated work volume, voxel 0.15, tiles of 8 cells",
    "opposed observations of a plane (ambiguous voxels), voxel 0.15, one tile",
];

/// The cases of the volume row: [`CASES`] and images that disagree in distance (the robust value).
const VOLUME_CASES: &[&str] = &[
    CASES[0],
    CASES[1],
    CASES[2],
    CASES[3],
    "true maps of a plane, the first of five images 2 voxels too far (the robust value), voxel 0.15, tiles of 8 cells",
];

fn plane(depth: f64, tilt: f64, n: usize) -> TestScene {
    let mut s = plane_scene(n, 0.5, depth, tilt, (48, 36), 40.0);
    s.volume = VolumeBox::axis_aligned([-1.5, -1.0, depth - 0.75], [1.5, 1.0, depth + 0.75]);
    s
}

impl Case {
    /// Case `case` of [`VOLUME_CASES`] (the first ones are [`CASES`]).
    pub fn new(case: usize) -> Result<Self, String> {
        if case == 4 {
            // One image of five measures the plane 2 voxels too far; a tolerance of half a
            // sample radius makes that a conflict in every voxel it and the others see.
            let voxel = 0.15;
            let mut c = Self::new(0)?;
            c.scene = plane(4.0, 0.0, 5);
            c.lattice = Lattice::new(c.scene.volume, voxel, (1 << 19) - 1).map_err(|e| e.to_string())?;
            c.volume.compat_smooth = 0.5;
            c.far = 2.0 * voxel;
            return Ok(c);
        }
        let (scene, voxel, tile_cells) = match case {
            0 => (plane(4.0, 0.3, 3), 0.15, 8),
            1 => {
                // z = 4 is a layer of lattice corners at a voxel of 1/8 from z = 3.25. The cameras
                // sit 0.03 off the voxel grid in x and y, so that no voxel projects onto a pixel
                // tie (a coordinate at k + 1/2): there the owner pixel is a matter of the last
                // rounding bit, and where the tie is the edge of a map's valid region one device
                // counts the view and another does not (pxc-h0yp: on Metal, whose shaders build
                // with fast math, the voxels of the volume's edge x = -1.5 lost the view at
                // x = 0.5, a third of their weight).
                let mut s = plane(4.0, 0.0, 3);
                s.volume = VolumeBox::axis_aligned([-1.5, -1.0, 3.25], [1.5, 1.0, 4.75]);
                for cam in &mut s.cameras {
                    let c = cam.pose.centre() + Vector3::new(0.03, 0.03, 0.0);
                    *cam =
                        TestCamera::look_at(c, c + Vector3::z(), Vector3::new(0.0, -1.0, 0.0), 40.0, 48, 36);
                }
                (s, 0.125, 16)
            }
            2 => {
                let mut s = plane(4.0, 0.15, 3);
                let q = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 20f64.to_radians()).into_inner();
                s.volume = VolumeBox {
                    rotation: [q.w, q.i, q.j, q.k],
                    min: [-1.0, -0.6, 3.25],
                    max: [1.0, 0.6, 4.75],
                };
                (s, 0.15, 8)
            }
            _ => {
                let mut s = plane(4.0, 0.0, 2);
                for x in [-0.25, 0.25] {
                    let c = Vector3::new(x, 0.0, 8.0);
                    s.cameras.push(TestCamera::look_at(
                        c,
                        c - Vector3::z(),
                        Vector3::new(0.0, -1.0, 0.0),
                        40.0,
                        48,
                        36,
                    ));
                }
                (s, 0.15, 1024)
            }
        };
        let volume = VolumeParams { tile_cells, ..VolumeParams::default() };
        let lattice = Lattice::new(scene.volume, voxel, (1 << 19) - 1).map_err(|e| e.to_string())?;
        Ok(Self { scene, lattice, volume, depth: DepthParams::default(), far: 0.0 })
    }

    /// The tiles of the lattice, in order.
    pub fn tiles(&self) -> Vec<[u64; 3]> {
        let n = tiles(&self.lattice, &self.volume);
        let mut out = Vec::new();
        for z in 0..n[2] {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    out.push([x, y, z]);
                }
            }
        }
        out
    }

    /// The first voxel of tile `t`.
    pub fn lo(&self, t: [u64; 3]) -> [u64; 3] {
        tile_voxels(&self.lattice, &self.volume, t).0
    }

    /// The voxels of every tile on the CPU, the maps in their order.
    pub fn cpu_voxels(&self, maps: &[TruthMap]) -> BTreeMap<[u64; 3], VoxelTile> {
        let samples: Vec<SampleMap> = maps.iter().map(|m| m.sample_map(&self.depth)).collect();
        self.tiles()
            .into_iter()
            .map(|t| {
                let mut acc = Accumulator::new(&self.lattice, &self.volume, t);
                for (s, m) in samples.iter().zip(maps) {
                    let view = View { map: s, confidence: &m.confidence };
                    let _ = acc.integrate(&view, &self.lattice, &self.volume, &self.depth, &|| false);
                }
                (t, acc.finish(&self.volume))
            })
            .collect()
    }

    /// The samples of the patches that the CPU extracts in tile `t` from the CPU voxels.
    pub fn patch_samples(&self, t: [u64; 3]) -> Result<Vec<Option<PatchSamples>>, String> {
        let maps = case_maps(self)?;
        let voxels = self.cpu_voxels(&maps);
        self.samples_of(&voxels, t)
    }

    fn samples_of(
        &self,
        voxels: &BTreeMap<[u64; 3], VoxelTile>,
        t: [u64; 3],
    ) -> Result<Vec<Option<PatchSamples>>, String> {
        let mut field = Field::default();
        for d in 0..8u64 {
            let n = [t[0] + (d & 1), t[1] + ((d >> 1) & 1), t[2] + ((d >> 2) & 1)];
            if let Some(v) = voxels.get(&n) {
                field.add(v)?;
            }
        }
        let (lo, hi) = tile_voxels(&self.lattice, &self.volume, t);
        let cells = [0, 1, 2].map(|a| hi[a].min(self.lattice.cubes[a]));
        let v = &self.scene.volume;
        let bound = [0, 1, 2].map(|a| (v.max[a] - v.min[a]) / self.lattice.cell);
        let ex = extract(&field, lo, cells, bound, &|| false).map_err(|_| "cancelled".to_string())?;
        Ok(patch_samples(&ex, &self.lattice).map_err(|e| e.to_string())?.1)
    }
}

/// The true maps of the cameras of a case, in image order.
pub fn case_maps(case: &Case) -> Result<Vec<TruthMap>, String> {
    let mut maps: Vec<TruthMap> =
        case.scene.cameras.iter().map(|c| TruthMap::new(&case.scene, c)).collect::<Result<_, _>>()?;
    if let Some(first) = maps.first_mut()
        && case.far != 0.0
    {
        for (d, v) in first.depth.iter_mut().zip(&first.valid) {
            if *v {
                *d += case.far as f32;
            }
        }
    }
    Ok(maps)
}

/// The voxels of one tile by brick: per voxel (state, distance, weight).
fn by_brick(t: &VoxelTile) -> BTreeMap<[u32; 3], usize> {
    t.bricks.iter().enumerate().map(|(i, b)| (*b, i)).collect()
}

/// The comparison of the CPU and GPU voxels of a tile, added to the totals: the voxels whose
/// state differs and the voxels the CPU knows, and the largest distance (in voxels) and relative
/// weight difference of the voxels known on both.
#[derive(Default)]
struct VoxelDiff {
    differ: u64,
    cpu_known: u64,
    measured: u64,
    distance: f64,
    weight: f64,
}

impl VoxelDiff {
    fn add(&mut self, cpu: &VoxelTile, gpu: &VoxelTile, cell: f64) {
        let (c, g) = (by_brick(cpu), by_brick(gpu));
        let mut bricks: Vec<[u32; 3]> = c.keys().chain(g.keys()).copied().collect();
        bricks.sort_unstable_by_key(|b| (b[2], b[1], b[0]));
        bricks.dedup();
        let unknown = VoxelState::Unknown as u8;
        let at = |t: &VoxelTile, i: Option<&usize>, k: usize| -> (u8, f32, f32) {
            i.map_or((unknown, 0.0, 0.0), |i| {
                let j = i * BRICK_VOXELS + k;
                (t.states[j], t.distances[j], t.weights[j])
            })
        };
        for b in bricks {
            for k in 0..BRICK_VOXELS {
                let (sc, dc, wc) = at(cpu, c.get(&b), k);
                let (sg, dg, wg) = at(gpu, g.get(&b), k);
                let known = VoxelState::Known as u8;
                self.differ += u64::from(sc != sg);
                self.cpu_known += u64::from(sc == known);
                self.measured += u64::from(sc != unknown || sg != unknown);
                if sc == known && sg == known {
                    self.distance = self.distance.max((f64::from(dc) - f64::from(dg)).abs() / cell);
                    let w = f64::from(wc).abs().max(f64::MIN_POSITIVE);
                    self.weight = self.weight.max((f64::from(wc) - f64::from(wg)).abs() / w);
                }
            }
        }
    }
}

/// The bytes of the GPU voxels of a tile: its bricks, states, distance and weight bits.
fn tile_bytes(t: &VoxelTile, out: &mut Vec<u32>) {
    out.extend(t.bricks.iter().flatten());
    out.extend(t.states.iter().map(|s| u32::from(*s)));
    out.extend(t.distances.iter().map(|d| d.to_bits()));
    out.extend(t.weights.iter().map(|w| w.to_bits()));
}

/// The check row of the volume integration.
#[derive(Debug)]
pub struct VolumeCheck;

/// The row for the table.
pub static VOLUME_CHECK: VolumeCheck = VolumeCheck;

impl KernelCheck for VolumeCheck {
    fn kernel(&self) -> &'static str {
        VOLUME_KERNEL_ID
    }

    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: STATE_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "the voxels whose state differs are at most 0.5 % of the voxels the CPU knows; a voxel known \
         on both paths is within 0.01 voxel in distance and 1e-4 relative in weight; the same GPU bytes \
         for one view a batch and all views in one batch"
    }

    fn cases(&self) -> &'static [&'static str] {
        VOLUME_CASES
    }

    /// Bytes of maps a batch: one view a batch, all views in one.
    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 40]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let c = Case::new(case).map_err(kernel_error)?;
        let maps = case_maps(&c).map_err(kernel_error)?;
        let cpu = c.cpu_voxels(&maps);
        let cancel = AtomicBool::new(false);
        let (mut diff, mut bytes, mut stats) = (VoxelDiff::default(), Vec::new(), PassStats::default());
        for (t, cpu_tile) in &cpu {
            let views: Vec<TileMap<'_>> = maps.iter().map(|m| m.tile_map(&c, *t)).collect();
            let (gpu_tile, s) =
                integrate(runner, &c.lattice, &c.volume, &c.depth, *t, &views, pass_items, &cancel)?;
            diff.add(cpu_tile, &gpu_tile, c.lattice.cell);
            tile_bytes(&gpu_tile, &mut bytes);
            stats = stats + s.total();
        }
        // Opposed observations have no known voxel: there every measured voxel counts.
        let base = if diff.cpu_known > 0 { diff.cpu_known } else { diff.measured };
        if base == 0 {
            return Err(kernel_error("a case with no measured voxel"));
        }
        Ok(Run {
            outputs: vec![
                measure("state differs (share)", diff.differ as f64 / base as f64, STATE_SHARE),
                measure("distance (voxels)", diff.distance, DISTANCE_VOXELS),
                measure("weight (relative)", diff.weight, WEIGHT_RELATIVE),
                Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
            ],
            stats,
        })
    }
}

fn vote_code(v: ImageVote) -> u32 {
    match v {
        ImageVote::Supports => SUPPORTS,
        ImageVote::Contradicts => CONTRADICTS,
        ImageVote::Neither => NEITHER,
    }
}

/// The check row of the support vote.
#[derive(Debug)]
pub struct SupportCheck;

/// The row for the table.
pub static SUPPORT_CHECK: SupportCheck = SupportCheck;

impl KernelCheck for SupportCheck {
    fn kernel(&self) -> &'static str {
        SUPPORT_KERNEL_ID
    }

    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: SUPPORT_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "the vote of an image for a patch differs on at most 1 % of the (patch, image) pairs, and so \
         do the patches kept by the geometric rule; the same GPU bytes for both pass sizes"
    }

    /// The cases with a surface (opposed observations give none).
    fn cases(&self) -> &'static [&'static str] {
        &CASES[..3]
    }

    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 14]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let c = Case::new(case).map_err(kernel_error)?;
        let maps = case_maps(&c).map_err(kernel_error)?;
        let samples_cpu: Vec<SampleMap> = maps.iter().map(|m| m.sample_map(&c.depth)).collect();
        let voxels = c.cpu_voxels(&maps);
        let cancel = AtomicBool::new(false);
        let (mut cpu_votes, mut gpu_votes, mut cpu_kept, mut gpu_kept) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut stats = PassStats::default();
        for t in voxels.keys() {
            let views: Vec<TileMap<'_>> = maps.iter().map(|m| m.tile_map(&c, *t)).collect();
            let samples = c.samples_of(&voxels, *t).map_err(kernel_error)?;
            let (g, s) =
                votes(runner, &c.lattice, c.lo(*t), &samples, &views, &c.depth, pass_items, &cancel)?;
            stats = stats + s;
            let mut tallies = vec![Tally::default(); samples.len()];
            add_votes(&mut tallies, &g, views.len());
            for (p, s) in samples.iter().enumerate() {
                let mut tally = Tally::default();
                for m in &samples_cpu {
                    let v = s.as_ref().map_or(ImageVote::Neither, |s| vote(s, m, c.lattice.cell, &c.depth));
                    cpu_votes.push(vote_code(v));
                    tally.support += u32::from(v == ImageVote::Supports);
                    tally.contradict += u32::from(v == ImageVote::Contradicts);
                }
                cpu_kept.push(u32::from(s.is_some() && tally.passes()));
                gpu_kept.push(u32::from(s.is_some() && tallies[p].passes()));
            }
            gpu_votes.extend(&g);
        }
        if cpu_kept.is_empty() {
            return Err(kernel_error("a case with no patch"));
        }
        let bytes = gpu_votes.clone();
        Ok(Run {
            outputs: vec![
                Output {
                    name: "votes",
                    values: Values::Decision { cpu: cpu_votes, gpu: gpu_votes },
                    valid: None,
                },
                Output {
                    name: "kept",
                    values: Values::Decision { cpu: cpu_kept, gpu: gpu_kept },
                    valid: None,
                },
                Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
            ],
            stats,
        })
    }
}

/// The cells of the leaves whose solved value, counts of maps or voted state may differ, as a share
/// (the value by more than [`FIELD_BAND`]).
pub const OCTREE_SHARE: f64 = 0.005;
/// The difference of a solved value (in −1 to 1 over the band of four sample radii) that counts: a
/// zero crossing between two cells moves by about that over their difference in value.
pub const FIELD_BAND: f32 = 0.01;
/// The share of the surface's vertices that only one path makes, or that lie further than
/// [`VERTEX_CELLS`] of the finest cell apart.
pub const VERTEX_SHARE: f64 = 0.005;
pub const VERTEX_CELLS: f64 = 0.02;

/// The check row of the votes and the solve of method D.
#[derive(Debug)]
pub struct OctreeCheck;

/// The row for the table.
pub static OCTREE_CHECK: OctreeCheck = OctreeCheck;

/// The values of method D for the small scenes of the row: cuts from level 2, so each solves more
/// than one.
pub fn octree_params() -> OctreeParams {
    OctreeParams { coarsest: 2, ..OctreeParams::default() }
}

/// [`octree_params`] with the distance weight on (1), the footprint from the maps
/// ([`crate::octree::vote::median_pixel`]), so the row checks its kernel path too.
pub fn octree_params_of(maps: &[DepthImage]) -> OctreeParams {
    OctreeParams {
        distance_weight: 1.0,
        footprint: crate::octree::vote::median_pixel(maps),
        ..octree_params()
    }
}

/// The cases of the octree row: [`CASES`], and a photo seen through virtual views.
const OCTREE_CASES: &[&str] = &[
    CASES[0],
    CASES[1],
    CASES[2],
    CASES[3],
    "true maps of a plane and three photos, the first as two views turned 15 degrees to each side that \
     overlap (one image by the owner rule of virtual views), voxel 0.15",
];
/// The case of the opposed observations: a field but no surface.
const OPPOSED: usize = 3;
/// The case of the virtual views.
const VIEWS: usize = 4;

/// The views of a camera turned by `turns` about its centre, as the virtual views of one photo:
/// its calibration and raster, its pose turned, view ids from 1.
fn turned_views(cam: &TestCamera, turns: &[UnitQuaternion<f64>]) -> Result<Vec<DepthView>, String> {
    let view = view_geometry(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?;
    Ok(turns
        .iter()
        .enumerate()
        .map(|(k, q)| DepthView {
            view: k as u32 + 1,
            pose: Pose { rotation: q * view.pose.rotation, translation: q * view.pose.translation },
            from_physical: [q.w, q.i, q.j, q.k],
            ..view
        })
        .collect())
}

/// The maps of case `case` of the octree row as method D reads them, and the header of its
/// candidates.
pub fn octree_input(case: usize) -> Result<(Vec<DepthImage>, CandidatesHeader), String> {
    let (c, mut maps) = if case == VIEWS {
        // Every view holds the true depth of all its pixels, also where the other view owns them.
        let mut c = Case::new(0)?;
        c.scene = plane(4.0, 0.0, 3);
        let turns =
            [-15f64, 15.0].map(|a| UnitQuaternion::from_axis_angle(&Vector3::y_axis(), a.to_radians()));
        let views = turned_views(&c.scene.cameras[0], &turns)?;
        let mut maps = Vec::new();
        for (k, v) in views.iter().enumerate() {
            let m = TruthMap::of_view(&c.scene, *v)?.sample_map(&c.depth);
            maps.push(DepthImage::of_samples(&m).with_owner(Owner::of_views(&views, k, 0)));
        }
        for cam in &c.scene.cameras[1..] {
            maps.push(DepthImage::of_samples(&TruthMap::new(&c.scene, cam)?.sample_map(&c.depth)));
        }
        (c, maps)
    } else {
        let c = Case::new(case)?;
        let maps = case_maps(&c)?.iter().map(|m| DepthImage::of_samples(&m.sample_map(&c.depth))).collect();
        (c, maps)
    };
    // Maps of other precisions (pxc-9nb9), some with a slope over the pixels around their middle
    // (pxc-s94y), so the row checks the factor's path in the distance weight too.
    for (k, m) in maps.iter_mut().enumerate() {
        let mid = crate::octree::vote::median_pixel(std::slice::from_ref(m)) as f32;
        m.precision = crate::octree::precision::Precision {
            k: [1.0, 1.5, 0.75][k % 3],
            slope: [0.0, 0.6, -0.8][k % 3],
            lo: 0.9 * mid,
            hi: 1.2 * mid,
        };
    }
    let header = CandidatesHeader {
        frame: ContentRef { payload: ContentHash::from_bytes([0; 32]), local: LocalId(0) },
        work_volume: c.scene.volume,
        resolution: c.lattice.cell,
        kernel: OCTREE_KERNEL_ID.into(),
        params: BTreeMap::new(),
        rejected: 0,
        voxels: None,
        pieces: None,
    };
    Ok((maps, header))
}

/// The share of the vertices of `a` and `b` that one of them lacks or that lie apart.
fn vertices_apart(a: &Candidates, b: &Candidates, bar: f64) -> f64 {
    let of = |c: &Candidates| -> BTreeMap<u128, [f64; 3]> {
        c.identities.iter().copied().zip(c.positions.iter().copied()).collect()
    };
    let (va, vb) = (of(a), of(b));
    let near = |p: &[f64; 3], q: &[f64; 3]| (Vector3::from(*p) - Vector3::from(*q)).norm() <= bar;
    let same = va.iter().filter(|(id, p)| vb.get(id).is_some_and(|q| near(p, q))).count();
    let all = va.len() + vb.keys().filter(|id| !va.contains_key(id)).count();
    (all - same) as f64 / all.max(1) as f64
}

impl KernelCheck for OctreeCheck {
    fn kernel(&self) -> &'static str {
        OCTREE_KERNEL_ID
    }

    fn tolerance(&self) -> Tolerance {
        Tolerance { abs: 0.0, ulps: 0 }
    }

    fn decisions(&self) -> Decisions {
        Decisions::Tolerant { max_share: OCTREE_SHARE }
    }

    fn invariants(&self) -> &'static str {
        "on at most 0.5 % of the leaves the solved value differs by more than 0.01 or a count of the \
         maps (in the band, agreeing, seeing through) differs; at most 0.5 % of the vertices of the surface are made by one path \
         only or lie more than 0.02 finest cells apart; the same GPU bytes for one step a pass with \
         chunks of 64 cells and for all steps in one pass with one chunk"
    }

    fn cases(&self) -> &'static [&'static str] {
        OCTREE_CASES
    }

    /// Steps of the solve a pass; a pass of one step also splits the cells into small chunks.
    fn pass_sizes(&self) -> [u64; 2] {
        [1, 1 << 10]
    }

    fn run(&self, runner: &Runner, case: usize, pass_items: u64) -> Result<Run, GpuError> {
        let (maps, header) = octree_input(case).map_err(kernel_error)?;
        let never = || false;
        let mut prepared =
            Prepared::new(&maps, header.clone(), &octree_params_of(&maps), &never).map_err(kernel_error)?;
        if prepared.cuts.len() < 2 {
            return Err(kernel_error("a case with one solve level"));
        }
        let chunk = if pass_items == 1 { 64 } else { CHUNK_CELLS };
        let (gpu, stats) =
            Job::new(&prepared, chunk)?.run(runner, &prepared, Some(pass_items), &AtomicBool::new(false))?;
        let cpu = prepared.solve(&never).map_err(|_| GpuError::Cancelled)?;
        let apart = |d: f32| d.is_nan() || d.abs() > FIELD_BAND;
        let field = cpu.u.iter().zip(&gpu.u).filter(|(a, b)| apart(*a - *b)).count();
        // The three counts of each leaf in one number: one decision a leaf.
        let decision = |s: &Solved| -> Vec<u32> {
            (0..s.band.len())
                .map(|i| u32::from(s.band[i]) | u32::from(s.agree[i]) << 8 | u32::from(s.through[i]) << 16)
                .collect()
        };
        let bytes = gpu.u.iter().map(|u| u.to_bits()).chain(decision(&gpu)).collect();
        let (cpu_band, gpu_band) = (decision(&cpu), decision(&gpu));
        let (leaves, voted) = (cpu.u.len() as f64, cpu.voted.abs_diff(gpu.voted) as f64);
        let cell = prepared.lattice.cell;
        let (gpu, _) = prepared.surface(&gpu, &never).map_err(kernel_error)?;
        let again = Prepared::new(&maps, header, &octree_params_of(&maps), &never).map_err(kernel_error)?;
        let (cpu, _) = again.surface(&cpu, &never).map_err(kernel_error)?;
        // Opposed observations (the last case) give a field but no surface.
        if cpu.identities.is_empty() && case != OPPOSED {
            return Err(kernel_error("a case with no surface"));
        }
        Ok(Run {
            outputs: vec![
                measure("field over 0.01 apart (share)", field as f64 / leaves, OCTREE_SHARE),
                measure("leaves voted (difference, share)", voted / leaves, OCTREE_SHARE),
                measure(
                    "vertices apart (share)",
                    vertices_apart(&cpu, &gpu, VERTEX_CELLS * cell),
                    VERTEX_SHARE,
                ),
                Output {
                    name: "maps in the band, agreeing, seeing through",
                    values: Values::Decision { cpu: cpu_band, gpu: gpu_band },
                    valid: None,
                },
                Output { name: "gpu bytes", values: Values::GpuBytes(bytes), valid: None },
            ],
            stats: stats.votes + stats.solve,
        })
    }
}
