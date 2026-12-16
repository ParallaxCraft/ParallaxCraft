//! The signed distance volume of the surface (MVP-C8; plans/fv/dense.md §5.11 option A, "FV
//! and R1 details for option A": "Signed distance", the lattice, voxel-driven integration,
//! "Opposed observations", "Unknown is not empty"). CPU, one lattice per component, in tiles
//! with one owner per voxel.
//!
//! # Lattice and tiles
//!
//! The lattice is [`crate::lattice::Lattice`]: origin at the lower corner of the work volume,
//! axes along the box axes, spacing the voxel size; its nodes are the voxels, its cubes the
//! cells. A tile owns the voxels `t·T ≤ v < min((t + 1)·T, nodes)` on each axis
//! ([`tile_voxels`]; T = [`VolumeParams::tile_cells`]). Inside a tile, voxels are kept in
//! bricks of 8³ ([`parallaxcraft_artifact::surface::BRICK`]) that a sample can reach, so memory
//! follows the surface, not the volume.
//!
//! # Integration
//!
//! Voxel-driven: for each physical image (one owner view, the filtered map at the chosen size),
//! first the bricks that its samples can reach are marked (a conservative bound: the truncation
//! distance plus four sample radii around each sample point), then each voxel of those bricks
//! is projected into the view and reads one measurement with the local-plane lookup of
//! `parallaxcraft-mvs` ([`parallaxcraft_mvs::filter::lookup`]): one contribution per physical
//! image, never a scattered pixel. The voxel and the measured point lie on the same ray; the
//! measurement counts only when their distance along the ray is within the truncation distance
//! (the band is along the ray). A measurement at a grazing angle (the angle between the ray and
//! the measured normal above [`VolumeParams::max_incidence_deg`]) is rejected. The value is the
//! normal distance `n · (V − P)` (n the measured normal towards the camera, P the measured
//! point), positive in front of the surface. The weight is the facing cosine times the support
//! of the sample, bounded: `min(support, cap) / cap` with `support = confidence − 1`, so images
//! that agreed in the depth filter are not counted again as independent images.
//!
//! # Compatibility
//!
//! A voxel keeps, apart from its weighted sum, the range of the normal distances, the smallest
//! compatibility tolerance ([`tolerance`]: `compat_smooth` sample radii away from a depth edge,
//! where the radius and the disagreement of the images carry the depth noise; at a depth edge
//! `compat_distance` × the spread, because there the radius is the jump to the other surface and
//! let the distances of a ledge and of the floor below it be summed into a false ramp; T-SURF-0
//! phase 1), and the
//! box of the unit normals in the internal frame: a bounded state whose result does not depend
//! on the order of the images or of batches (minimum, maximum). The voxel is ambiguous when the
//! diagonal of the normal box exceeds the chord of [`VolumeParams::compat_normal_deg`]: a
//! conservative bound of "every pair of normals within the angle" (dense §5.11 "Opposed
//! observations": a check against a running mean is not enough; a conservative bound is
//! permitted). An ambiguous voxel stays ambiguous; extraction treats it as unknown. A voxel whose
//! normals agree but whose range exceeds the tolerance (the images disagree in distance about
//! one surface) takes the robust value instead (owner, 2026-12-08; pxc-qojm): each measurement
//! also goes into a histogram of [`BINS`] bins of the normal distance over the band; the value
//! is the weighted mean of the measurements in the bin of the weighted median and its two
//! neighbours, so a minority of far measurements does not move it. Left unknown, these voxels
//! broke the surface into thousands of pieces: on the reference's depth maps of `phone-28` the
//! largest part held 12 % of the faces, with the robust value 37 %, completeness 44 % → 48 %
//! and the median error unchanged (same-input bench). A measurement at a depth edge keeps its
//! narrow tolerance, so a ledge 4 voxels above a floor is not bridged (3 before; T-SURF-0
//! states 4). A voxel with no measurement is unknown, never empty. The sums run in the stable
//! physical-image order, in `f64` (the histogram in `f32`).
//!
//! # Values
//!
//! The start values are this package's own, set on the synthetic scenes (dense §10: the MVP
//! package that first needs a value sets a working start value). T-SURF-0 phase 1 (M4-08,
//! exact analytic depth; `crates/surface/src/trial.rs`, the manifest
//! `crates/surface/tests/fixtures/t-surf-0.toml`) confirmed them; phase 2 (M5-06) repeats it
//! with filtered depth. The truncation factor and the grazing limit are set together: at the
//! limit the normal half-width of the band, `truncation × cos(max_incidence)`, is at least √3
//! voxel sizes, so an oblique plane inside the accepted angles keeps the known corners of its
//! cells ([`VolumeParams::check`]).
//!
//! | Value | Value | Reason |
//! | --- | --- | --- |
//! | voxel_factor | 1.5 | The voxel is 1.5 footprints: below one footprint the lattice samples the depth noise. On exact depth 1, 1.5 and 2 all put the surface on oblique planes to 10⁻⁴ voxel; the factor sets memory (∝ 1/factor²) and the absolute wall and gap limits (∝ factor); phase 2 weighs it against noise |
//! | truncation | 3.5 voxels | √3 / cos 60° = 3.46. Trial (truncation with its grazing limit 2.5/46°, 3/54°, 3.5/60°, 5/69°): the box on a floor is most complete at 3.5 (0.90 to 0.92 at 2 voxels; 0.55 to 0.64 at 2.5, 0.61 to 0.68 at 5, where wider bands meet more opposed views); the thinnest wall kept grows with it (4, 5, 5, 7 voxels) |
//! | max_incidence_deg | 60° | Beyond it a depth sample is mostly a measure of its neighbours. Trial: inside the limit an oblique plane is complete (1.000 within 0.5 voxel); a plane at 65° keeps about half of what two cameras see |
//! | compat_distance | 2 | At a depth edge, × the spread: the depth stage's agreement factor (DP-020). Trial: a ledge 4 voxels or more above a floor is not bridged (3 before the robust value; on exact depth 1 gave no bridge at any gap from 1 voxel at no cost on the box) |
//! | compat_smooth | 8 sample radii | Away from a depth edge. Filtered depth of different images of one surface disagrees by several footprints (phone-28, pxc-7385, same-input bench): at 2 radii the range of a voxel's measurements made 17 to 21 % of the known voxels ambiguous, right at the surface, and the surface kept 14 % of the reference mesh on the reference's own maps and 28 % on ours. 4 radii: 38 and 58 %; 8: 44 and 68 %; 16: 69 % on ours; no distance check at all: 48 and 71 %. A measurement at a depth edge keeps the narrow tolerance, so the ledge limit stays (T-SURF-0 passes up to 16) |
//! | compat_normal_deg | 150° | Opposed normals are incompatible; a sharp edge is not. The box bound flags normals much closer than the angle (from about 25° off their mean at 90°). With the distance check off, the surface on the reference's maps kept 32 % of its mesh at 90°, 45 % at 120°, 48 % at 150° and 49 % with no normal check. Opposed normals (180°) exceed the chord of 150°: the thin walls of T-SURF-0 stay apart |
//! | confidence_cap | 4 | A sample that 4 neighbours supported has the full weight |
//! | tile_cells | 128 | A tile holds at most 4913 bricks, 382 MB of sums ([`VOXEL_SUM_BYTES`]: 152 bytes a voxel with the histogram); in practice only the bricks near the surface |
//! | max_voxels_per_axis | 2¹⁹ | Lattice keys fit in 59 bits |
//! | max_surface_cells | 12 million | The join and the selection hold the whole surface: measured 879 and 1228 bytes per surface cell at their peaks (a plane of 393 216 cells), so 12 million cells is 14.7 GB, inside the stage's 16 GiB surface budget |
//!
//! **Stated limits** (phase 1, exact depth, every orientation and lattice offset of the trial):
//! a wall seen from both sides keeps both sides from 5 voxels thick (thinner walls give no
//! surface, never a false sheet); a ledge 4 voxels above a floor gives no false bridge (3
//! before the robust value); the integration state is 152 bytes per voxel (a tile of 128 cells:
//! at most 4913 bricks, 382 MB).
//!
//! The method is written from the plan and the papers (D7, D10): Curless and Levoy 1996
//! (volumetric integration of range images), Nießner et al. 2013 (voxel blocks).

use std::collections::BTreeMap;

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::DepthView;
use parallaxcraft_artifact::surface::{BRICK, BRICK_VOXELS, VoxelState, VoxelTile, VoxelTileHeader};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::{Measured, SampleMap, lookup};
use parallaxcraft_types::canonical::format_es_number;

use crate::FusionError;
use crate::lattice::Lattice;

/// The id and version of the volume kernel: raise it when what it computes, or its checks,
/// change.
pub const VOLUME_KERNEL: &str = "fusion.cpu_volume/4";

/// The default limit of the surface cells of one lattice (T-SURF-0 phase 1: the selection peaks
/// at 1228 bytes per surface cell).
pub const MAX_SURFACE_CELLS: u64 = 12_000_000;

/// The computation inputs of the volume. Lengths are in voxels unless stated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeParams {
    /// The voxel size is this × the footprint of the footprint summaries.
    pub voxel_factor: f64,
    /// The half-width of the band along the ray, in voxels.
    pub truncation: f64,
    /// The largest angle, degrees, between a ray and the measured normal.
    pub max_incidence_deg: f64,
    /// At a depth edge, two measurements are compatible only within this × the spread of the
    /// measurement in normal distance ([`tolerance`]).
    pub compat_distance: f64,
    /// Away from a depth edge, within this × the sample radius.
    pub compat_smooth: f64,
    /// ... and with normals within this angle, degrees.
    pub compat_normal_deg: f64,
    /// The support count at which a sample has its full weight.
    pub confidence_cap: u32,
    /// The cells along one side of a tile.
    pub tile_cells: u64,
    /// The most voxels along one axis of the lattice.
    pub max_voxels_per_axis: u64,
    /// The most surface cells of one lattice, by the estimate of [`volume_lattice`]: the join
    /// and the selection hold the whole surface of a component in memory.
    pub max_surface_cells: u64,
}

impl Default for VolumeParams {
    fn default() -> Self {
        Self {
            voxel_factor: 1.5,
            truncation: 3.5,
            max_incidence_deg: 60.0,
            compat_distance: 2.0,
            compat_smooth: 8.0,
            compat_normal_deg: 150.0,
            confidence_cap: 4,
            tile_cells: 128,
            max_voxels_per_axis: 1 << 19,
            max_surface_cells: MAX_SURFACE_CELLS,
        }
    }
}

impl VolumeParams {
    /// The checks of the values, also the rule that ties the band to the grazing limit.
    pub fn check(&self) -> Result<(), String> {
        let positive = [self.voxel_factor, self.truncation, self.compat_distance, self.compat_smooth];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("a factor of the volume is not finite and positive".into());
        }
        if !(self.max_incidence_deg > 0.0 && self.max_incidence_deg < 90.0) {
            return Err("the grazing limit is not in (0°, 90°)".into());
        }
        if !(self.compat_normal_deg > 0.0 && self.compat_normal_deg <= 180.0) {
            return Err("the normal compatibility angle is not in (0°, 180°]".into());
        }
        if self.truncation * self.max_incidence_deg.to_radians().cos() < 3f64.sqrt() - 1e-3 {
            return Err("at the grazing limit the band is narrower than √3 voxels".into());
        }
        if self.confidence_cap == 0
            || self.tile_cells < u64::from(BRICK)
            || !self.tile_cells.is_multiple_of(u64::from(BRICK))
        {
            return Err("the confidence cap is zero or the tile is not a whole number of bricks".into());
        }
        if self.max_voxels_per_axis == 0 || self.max_voxels_per_axis > 1 << 19 {
            return Err("the voxel limit per axis is not in 1 to 2^19".into());
        }
        if self.max_surface_cells == 0 {
            return Err("the surface cell limit is zero".into());
        }
        Ok(())
    }

    /// The values in canonical text, with the kernel. The tile size is not among them: it is how
    /// the work is split, and the voxel values do not depend on it.
    pub fn canonical(&self) -> BTreeMap<String, String> {
        let num = |v: f64| format_es_number(v).unwrap_or_else(|_| "NaN".into());
        let mut m = BTreeMap::new();
        m.insert("volume.kernel".into(), VOLUME_KERNEL.into());
        m.insert("volume.voxel_factor".into(), num(self.voxel_factor));
        m.insert("volume.truncation".into(), num(self.truncation));
        m.insert("volume.max_incidence_deg".into(), num(self.max_incidence_deg));
        m.insert("volume.compat_distance".into(), num(self.compat_distance));
        m.insert("volume.compat_smooth".into(), num(self.compat_smooth));
        m.insert("volume.compat_normal_deg".into(), num(self.compat_normal_deg));
        m.insert("volume.confidence_cap".into(), self.confidence_cap.to_string());
        m.insert("volume.max_voxels_per_axis".into(), self.max_voxels_per_axis.to_string());
        m.insert("volume.max_surface_cells".into(), self.max_surface_cells.to_string());
        m
    }
}

/// The bins of a voxel's histogram of normal distances over the band, `[-truncation,
/// +truncation]` voxels: the robust choice of a voxel whose measurements disagree
/// ([`Accumulator::finish`]).
pub const BINS: usize = 10;

/// A measurement is at a depth edge when its sample radius (the largest spacing to an adjacent
/// sample) is more than this × its spread (the second largest): one neighbour is across a jump.
/// Noise spaces all neighbours alike. T-SURF-0 phase 1: 3 keeps the surface of `phone-28` (2 lost
/// 2.6 % of the faces, the spread alone 10 %) and separates a ledge from the floor as the
/// footprint does on exact depth.
pub const EDGE_RATIO: f64 = 3.0;

/// The compatibility tolerance of a measurement in normal distance: at a depth edge
/// ([`EDGE_RATIO`]) `compat_distance` × its spread, else `compat_smooth` × its sample radius.
pub fn tolerance(m: &Measured, params: &VolumeParams) -> f64 {
    if m.radius > EDGE_RATIO * m.spread {
        params.compat_distance * m.spread
    } else {
        params.compat_smooth * m.radius
    }
}

/// The tiles along each lattice axis.
pub fn tiles(lattice: &Lattice, params: &VolumeParams) -> [u64; 3] {
    lattice.nodes().map(|n| n.div_ceil(params.tile_cells))
}

/// The voxels that tile `t` owns: `lo ≤ v < hi` on each axis.
pub fn tile_voxels(lattice: &Lattice, params: &VolumeParams, t: [u64; 3]) -> ([u64; 3], [u64; 3]) {
    let nodes = lattice.nodes();
    let lo = [0, 1, 2].map(|a| (t[a] * params.tile_cells).min(nodes[a]));
    let hi = [0, 1, 2].map(|a| ((t[a] + 1) * params.tile_cells).min(nodes[a]));
    (lo, hi)
}

/// The sample radii around a sample point that bound the voxels it can reach, beside the
/// truncation distance (the brick marks of [`Accumulator::integrate`]).
const REACH_RADII: f64 = 4.0;

/// The pixel window, `[x0, y0, width, height]`, of a depth view that holds every sample that
/// tile `t` uses from it, for [`SampleMap::windowed`]: the samples that can reach a voxel of the
/// tile (the bound of the brick marks), and the places that the lookups of the tile's voxels
/// and of points in its cells read. It is the projection of the tile's box widened by the
/// largest reach of such a sample and one voxel, with two pixels to spare; the whole view when
/// a corner of that box is not in front of the camera. A sample outside it can reach no voxel
/// of the tile, so the windowed map gives the tile the same bytes as the map of the whole view.
///
/// The reach of a sample is the truncation distance plus four sample radii, and a radius is at
/// most [`DepthParams::radius_cap`] lateral footprints, so it grows with the depth z of the
/// sample: `trunc + k·z`. A sample that reaches the box lies in the box widened by its reach,
/// so its depth is at most `Z + √3·(trunc + k·z)` (Z the largest depth of a corner of the box),
/// that is `z ≤ (Z + √3·trunc) / (1 − √3·k)`; and at most `max_depth`, the largest depth of a
/// valid sample of the map.
pub fn tile_window(
    lattice: &Lattice,
    params: &VolumeParams,
    depth: &DepthParams,
    t: [u64; 3],
    view: &DepthView,
    max_depth: f64,
) -> [u32; 4] {
    let full = [0, 0, view.width, view.height];
    let (lo, hi) = tile_voxels(lattice, params, t);
    let corners = |widen: f64| {
        (0..8).map(move |corner: u32| {
            let g =
                Vector3::from([0, 1, 2].map(|a| {
                    if corner & (1 << a) == 0 { lo[a] as f64 - widen } else { hi[a] as f64 + widen }
                }));
            view.pose.scene_to_camera(&lattice.to_internal(&g))
        })
    };
    let trunc = params.truncation * lattice.cell;
    let k = REACH_RADII * depth.radius_cap.max(1.0) / (view.fx * view.fy).sqrt();
    let deepest = corners(0.0).map(|c| c.z).fold(f64::NEG_INFINITY, f64::max);
    let sqrt3 = 3f64.sqrt();
    let mut z = max_depth.max(0.0);
    if sqrt3 * k < 1.0 {
        z = z.min((deepest + sqrt3 * trunc) / (1.0 - sqrt3 * k) * (1.0 + 1e-6));
    }
    let widen = (trunc + k * z.max(0.0)) / lattice.cell + 1.0;
    if !widen.is_finite() {
        return full;
    }
    let (mut u_min, mut u_max, mut v_min, mut v_max) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for c in corners(widen) {
        let Some((u, v)) = view.project(&c) else { return full };
        (u_min, u_max, v_min, v_max) = (u_min.min(u), u_max.max(u), v_min.min(v), v_max.max(v));
    }
    let span = |min: f64, max: f64, size: u32| {
        let size = f64::from(size);
        let first = (min.floor() - 2.0).clamp(0.0, size);
        let end = (max.ceil() + 3.0).clamp(first, size);
        (first as u32, (end - first) as u32)
    };
    let (x0, w) = span(u_min, u_max, view.width);
    let (y0, h) = span(v_min, v_max, view.height);
    [x0, y0, w, h]
}

/// One physical image: its owner view (a filtered map at the chosen size, lifted) with the
/// confidence of each sample.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub map: &'a SampleMap,
    /// In the order of the vectors of `map` (row by row over its window; [`SampleMap::index`]).
    pub confidence: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
struct Sum {
    n: u32,
    w: f64,
    wd: f64,
    nd_min: f64,
    nd_max: f64,
    tol: f64,
    n_min: [f32; 3],
    n_max: [f32; 3],
    /// The weight and the weighted normal distance of the measurements in each bin.
    bins_w: [f32; BINS],
    bins_wd: [f32; BINS],
}

/// The bytes of the integration state of one voxel (the sums, the ranges and the histogram).
pub const VOXEL_SUM_BYTES: u64 = std::mem::size_of::<Sum>() as u64;

const EMPTY: Sum = Sum {
    n: 0,
    w: 0.0,
    wd: 0.0,
    nd_min: f64::INFINITY,
    nd_max: f64::NEG_INFINITY,
    tol: f64::INFINITY,
    n_min: [f32::INFINITY; 3],
    n_max: [f32::NEG_INFINITY; 3],
    bins_w: [0.0; BINS],
    bins_wd: [0.0; BINS],
};

impl Sum {
    /// One measurement into its bin of the band `[-band, +band]`.
    fn bin(&mut self, nd: f64, w: f64, band: f64) {
        let k = (((nd + band) / (2.0 * band)) * BINS as f64).floor().clamp(0.0, (BINS - 1) as f64) as usize;
        self.bins_w[k] += w as f32;
        self.bins_wd[k] += (w * nd) as f32;
    }

    /// The robust value of disagreeing measurements: the bin of the weighted median, and the
    /// weighted mean of the measurements in it and its two neighbours.
    fn robust_value(&self) -> Option<f64> {
        let total: f64 = self.bins_w.iter().map(|w| f64::from(*w)).sum();
        if total <= 0.0 {
            return None;
        }
        let mut cum = 0.0;
        let mut k = BINS - 1;
        for (i, w) in self.bins_w.iter().enumerate() {
            cum += f64::from(*w);
            if cum >= total / 2.0 {
                k = i;
                break;
            }
        }
        let range = k.saturating_sub(1)..(k + 2).min(BINS);
        let w: f64 = self.bins_w[range.clone()].iter().map(|v| f64::from(*v)).sum();
        let wd: f64 = self.bins_wd[range].iter().map(|v| f64::from(*v)).sum();
        (w > 0.0).then_some(wd / w)
    }
}

/// The integration state of one tile.
#[derive(Debug)]
pub struct Accumulator {
    tile: [u32; 3],
    lo: [u64; 3],
    hi: [u64; 3],
    /// The first brick and the bricks along each axis.
    first: [u64; 3],
    dims: [u64; 3],
    bricks: Vec<Option<Box<[Sum]>>>,
}

/// The integration stopped on a cancel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

impl Accumulator {
    /// The empty state of tile `t`.
    pub fn new(lattice: &Lattice, params: &VolumeParams, t: [u64; 3]) -> Self {
        let (lo, hi) = tile_voxels(lattice, params, t);
        let b = u64::from(BRICK);
        let first = lo.map(|v| v / b);
        let dims = [0, 1, 2].map(|a| if hi[a] > lo[a] { (hi[a] - 1) / b - first[a] + 1 } else { 0 });
        let count = (dims[0] * dims[1] * dims[2]) as usize;
        Self { tile: t.map(|v| v as u32), lo, hi, first, dims, bricks: (0..count).map(|_| None).collect() }
    }

    fn brick_index(&self, b: [u64; 3]) -> usize {
        let l = [0, 1, 2].map(|a| b[a] - self.first[a]);
        (l[0] + self.dims[0] * (l[1] + self.dims[1] * l[2])) as usize
    }

    /// The bricks of this tile that the samples of a view can reach, in brick order.
    fn reached(&self, view: &View<'_>, lattice: &Lattice, trunc_len: f64) -> Vec<usize> {
        let mut seen = vec![false; self.bricks.len()];
        if self.bricks.is_empty() {
            return vec![];
        }
        let map = view.map;
        let b = f64::from(BRICK);
        for i in (0..map.valid.len()).filter(|i| map.valid[*i]) {
            let p = map.view.pose.camera_to_scene(&map.points[i]);
            let g = lattice.to_lattice(&p);
            let r = (trunc_len + REACH_RADII * map.radius[i]) / lattice.cell;
            let mut lo = [0u64; 3];
            let mut hi = [0u64; 3];
            let mut empty = false;
            for a in 0..3 {
                let (min_v, max_v) = (g[a] - r, g[a] + r);
                let (tile_lo, tile_hi) = (self.lo[a] as f64, (self.hi[a] - 1) as f64);
                if !(max_v >= tile_lo && min_v <= tile_hi) || !(min_v.is_finite() && max_v.is_finite()) {
                    empty = true;
                    break;
                }
                lo[a] = (min_v.max(tile_lo) / b).floor() as u64;
                hi[a] = (max_v.min(tile_hi) / b).floor() as u64;
            }
            if empty {
                continue;
            }
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        seen[self.brick_index([x, y, z])] = true;
                    }
                }
            }
        }
        (0..seen.len()).filter(|i| seen[*i]).collect()
    }

    /// Integrates one physical image into the voxels of this tile. Call it in the stable
    /// physical-image order; batches of images are a matter of memory only.
    pub fn integrate(
        &mut self,
        view: &View<'_>,
        lattice: &Lattice,
        params: &VolumeParams,
        depth: &DepthParams,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(), Cancelled> {
        let trunc_len = params.truncation * lattice.cell;
        let cos_max = params.max_incidence_deg.to_radians().cos();
        let map = view.map;
        let from_view = map.view.pose.rotation.inverse();
        let cap = f64::from(params.confidence_cap);
        let b = u64::from(BRICK);
        for index in self.reached(view, lattice, trunc_len) {
            if cancel() {
                return Err(Cancelled);
            }
            let bz = index as u64 / (self.dims[0] * self.dims[1]);
            let by = (index as u64 / self.dims[0]) % self.dims[1];
            let bx = index as u64 % self.dims[0];
            let brick = [bx + self.first[0], by + self.first[1], bz + self.first[2]];
            let sums = self.bricks[index].get_or_insert_with(|| vec![EMPTY; BRICK_VOXELS].into_boxed_slice());
            for (k, sum) in sums.iter_mut().enumerate() {
                let local = [k as u64 % b, (k as u64 / b) % b, k as u64 / (b * b)];
                let g = [0, 1, 2].map(|a| brick[a] * b + local[a]);
                if (0..3).any(|a| g[a] < self.lo[a] || g[a] >= self.hi[a]) {
                    continue;
                }
                let x = lattice.to_internal(&Vector3::new(g[0] as f64, g[1] as f64, g[2] as f64));
                let v = map.view.pose.scene_to_camera(&x);
                let Some((u, vv)) = map.view.project(&v) else { continue };
                let Some(m) = lookup(map, u, vv, depth) else { continue };
                let dist = v.norm();
                if dist.is_nan() || dist <= 0.0 {
                    continue;
                }
                let along = m.point.norm() - dist;
                if along.abs() > trunc_len {
                    continue;
                }
                let facing = m.normal.dot(&(v / dist)).abs();
                if facing < cos_max {
                    continue;
                }
                let owner = map.index(u.round() as i64, vv.round() as i64);
                let confidence = owner.and_then(|o| view.confidence.get(o)).copied().unwrap_or(1);
                let support = f64::from(confidence.saturating_sub(1));
                let weight = support.clamp(1.0, cap) / cap * facing;
                let nd = m.normal.dot(&(v - m.point));
                sum.bin(nd, weight, trunc_len);
                let normal = from_view * m.normal;
                sum.n += 1;
                sum.w += weight;
                sum.wd += weight * nd;
                sum.nd_min = sum.nd_min.min(nd);
                sum.nd_max = sum.nd_max.max(nd);
                sum.tol = sum.tol.min(tolerance(&m, params));
                for a in 0..3 {
                    sum.n_min[a] = sum.n_min[a].min(normal[a] as f32);
                    sum.n_max[a] = sum.n_max[a].max(normal[a] as f32);
                }
            }
        }
        Ok(())
    }

    /// The voxel values of the tile: the bricks with a known or ambiguous voxel.
    pub fn finish(self, params: &VolumeParams) -> VoxelTile {
        let half = (params.compat_normal_deg.to_radians() / 2.0).sin();
        let chord2 = (2.0 * half) * (2.0 * half);
        let mut out = VoxelTile {
            header: VoxelTileHeader {
                tile: self.tile,
                lo: self.lo,
                hi: self.hi,
                kernel: VOLUME_KERNEL.into(),
                params: params.canonical(),
                known: 0,
                ambiguous: 0,
            },
            bricks: vec![],
            states: vec![],
            distances: vec![],
            weights: vec![],
        };
        for (index, sums) in self.bricks.iter().enumerate() {
            let Some(sums) = sums else { continue };
            if sums.iter().all(|s| s.n == 0) {
                continue;
            }
            let i = index as u64;
            let brick = [
                i % self.dims[0] + self.first[0],
                (i / self.dims[0]) % self.dims[1] + self.first[1],
                i / (self.dims[0] * self.dims[1]) + self.first[2],
            ];
            out.bricks.push(brick.map(|v| v as u32));
            for s in sums.iter() {
                let diag2: f64 = (0..3).map(|a| f64::from(s.n_max[a] - s.n_min[a]).powi(2)).sum();
                let distance_conflict = s.nd_max - s.nd_min > s.tol;
                let normal_conflict = diag2 > chord2;
                let (state, d, w) = if s.n == 0 || s.w.is_nan() || s.w <= 0.0 {
                    (VoxelState::Unknown, 0.0, 0.0)
                } else if distance_conflict
                    && !normal_conflict
                    && let Some(v) = s.robust_value()
                {
                    // Measurements that disagree in distance, with compatible normals: the robust
                    // choice (owner, 2026-12-08; pxc-qojm), not unknown.
                    out.header.known += 1;
                    (VoxelState::Known, v as f32, s.w as f32)
                } else if distance_conflict || normal_conflict {
                    out.header.ambiguous += 1;
                    (VoxelState::Ambiguous, 0.0, 0.0)
                } else {
                    out.header.known += 1;
                    (VoxelState::Known, (s.wd / s.w) as f32, s.w as f32)
                };
                out.states.push(state as u8);
                out.distances.push(d);
                out.weights.push(w);
            }
        }
        out
    }
}

/// The spread of the footprint summaries (dense §5.11: "the plan task looks at the spread of
/// the footprints, not only the median"): per bin the lower median over the physical images,
/// then the 10 %, 50 % (lower median), and 90 % values over the occupied bins, so a bin that
/// many cameras see has no more weight. None when no bin is occupied.
pub fn footprint_spread(items: &[&[parallaxcraft_artifact::depth::FootprintBin]]) -> Option<[f64; 3]> {
    let mut bins: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for item in items {
        for b in item.iter().filter(|b| b.samples > 0 && b.median.is_finite() && b.median > 0.0) {
            bins.entry(b.bin).or_default().push(b.median);
        }
    }
    let mut per_bin: Vec<f64> = bins
        .into_values()
        .map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[(v.len() - 1) / 2]
        })
        .collect();
    if per_bin.is_empty() {
        return None;
    }
    per_bin.sort_by(f64::total_cmp);
    let at = |q: f64| per_bin[((per_bin.len() - 1) as f64 * q).floor() as usize];
    Some([at(0.1), per_bin[(per_bin.len() - 1) / 2], at(0.9)])
}

/// The surface cells per voxel² of surface area in the estimate of [`volume_lattice`]: a plane
/// with the unit normal n crosses about |n_x| + |n_y| + |n_z| cells per voxel² of its area, at
/// most √3 (T-SURF-0 phase 1 measured 1.00 to 1.43 on its planes).
pub const CELLS_PER_AREA: f64 = 1.732_050_807_568_877_2;

/// The surface area in the work volume that the footprint summaries show, in units² of the
/// internal frame: per bin the largest area that one physical image covers there (its samples ×
/// its median footprint²), summed over the bins. An estimate for the resource limits: where the
/// images of a bin see different parts of it, the area is larger.
pub fn covered_area(items: &[&[parallaxcraft_artifact::depth::FootprintBin]]) -> f64 {
    let mut bins: BTreeMap<u32, f64> = BTreeMap::new();
    for item in items {
        for b in item.iter().filter(|b| b.samples > 0 && b.median.is_finite() && b.median > 0.0) {
            let area = b.samples as f64 * b.median * b.median;
            let best = bins.entry(b.bin).or_insert(0.0);
            *best = best.max(area);
        }
    }
    bins.values().sum()
}

/// The finest voxel size that [`volume_lattice`] accepts for a work volume and a covered area.
pub fn finest_voxel(
    volume: &parallaxcraft_artifact::depth::VolumeBox,
    area: f64,
    params: &VolumeParams,
) -> f64 {
    let longest = (0..3).map(|a| volume.max[a] - volume.min[a]).fold(0.0, f64::max);
    let per_axis = longest / (params.max_voxels_per_axis - 1) as f64;
    let surface = (area.max(0.0) * CELLS_PER_AREA / params.max_surface_cells as f64).sqrt();
    per_axis.max(surface)
}

/// The lattice of a component: the voxel size from the footprint, inside the limits (never made
/// coarser to fit: a lattice that does not fit is refused with the voxel size that would fit).
/// The limits are the voxels per axis and the surface cells: the estimate `area` / voxel² ×
/// [`CELLS_PER_AREA`] (`area` from [`covered_area`]) is at most
/// [`VolumeParams::max_surface_cells`], because the join and the selection hold the whole
/// surface of the component.
pub fn volume_lattice(
    volume: parallaxcraft_artifact::depth::VolumeBox,
    footprint: f64,
    area: f64,
    params: &VolumeParams,
) -> Result<Lattice, FusionError> {
    let voxel = footprint * params.voxel_factor;
    let max_cells = params.max_voxels_per_axis - 1;
    let finest_axis = finest_voxel(&volume, 0.0, params);
    let lattice = Lattice::new(volume, voxel, max_cells).map_err(|e| match e {
        FusionError::TooLarge(_) => FusionError::TooLarge(format!(
            "the voxel size {voxel:e} gives more than {max_cells} cells along the work volume; the finest voxel that fits is {finest_axis:e} (choose a smaller work volume)"
        )),
        other => other,
    })?;
    let cells = area.max(0.0) / (voxel * voxel) * CELLS_PER_AREA;
    let limit = params.max_surface_cells as f64;
    if cells.is_nan() || cells > limit {
        let finest = finest_voxel(&volume, area, params);
        return Err(FusionError::TooLarge(format!(
            "the voxel size {voxel:e} gives a surface of about {cells:.3e} cells, more than {limit:e}; the finest voxel that fits is {finest:e} (choose a smaller work volume or a coarser result)"
        )));
    }
    Ok(lattice)
}
