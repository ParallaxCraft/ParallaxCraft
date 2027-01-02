//! Method D in blocks (pxc-jltt; plans/fv/dense.md §5.11 option D, "blocks need a padding rule";
//! plans/fv/jobs.md §4.3 "Memory bound"): the same octree, votes, solve and surface as one task
//! over the whole work volume ([`super::Prepared::new`]), cut into blocks that each fit a node.
//!
//! A **block** is a node of the octree (its key; keys do not depend on the tree's depth). Blocks
//! do not overlap. A block's tree has no leaf coarser than the block ([`Region`]: the nodes above
//! it are split whatever the cubes), so each block owns the leaves inside its box, the blocks'
//! leaves tile the volume, and each owns the dual cells whose corner it holds.
//!
//! 1. **Cubes** ([`block_cubes`]). A block makes the cubes of the samples that lie in it, from the
//!    part of each map that sees it, keyed as the whole volume keys them; it keeps those at its
//!    level or finer that enough images made (they lie in it alone) and passes the coarser ones on
//!    as `(key, image)` pairs, which [`Global`] counts across blocks. The deepest level of the
//!    samples and the kept cubes of each level give the tree's depth and its lifted deepest level
//!    ([`super::deepest_level`]) exactly as the whole volume does.
//! 2. **Solve.** A block builds the tree from the kept cubes around it ([`tree_box`]), keeps the
//!    leaves that meet its box widened by [`padding`] (the padding rule, [`Region`]), and votes and solves
//!    there ([`super::Prepared::of_cubes`]); the field of the leaves it owns is its output
//!    ([`super::Prepared::field`]). The padding is a fixed width in cells of the second-finest
//!    solve level, so the result depends on the scene and not on the layout of the blocks, up to
//!    the boundary effect of the solve at the padding's edge and the leaves the block level splits
//!    (phone-28 in 57 blocks: 0.06 % of the vertices more than a cell from the one-task surface's,
//!    the selected faces within 17 of 7.4 million; pxc-jltt).
//! 3. **Mesh** ([`mesh_block`]). A block's dual cells read the fields of its own leaves and of the
//!    leaves of other blocks that touch it: every leaf has one value, from its owner, so two
//!    blocks make a shared crossing from the same leaves and values (no seam, no duplicate).
//! 4. **Join** ([`super::mesh::join_parts`], then [`super::candidates_of`]): the parts by vertex
//!    identity, the trimming over the whole surface, the candidates.
//!
//! Each map is read over the window where it sees the block's box ([`box_window`]); the window's
//! corner is a multiple of [`WINDOW_ALIGN`] pixels so the pyramid's pixels of the levels up to it
//! are those of the whole map.

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{DepthView, VolumeBox};
use parallaxcraft_fusion::lattice::Lattice;
use rayon::prelude::*;

use super::mesh::{self, Dual};
use super::tree::{self, Grid, ancestor, coords_of, corner, key, level_of};
use super::vote::{self, DepthImage, MapCubes};
use super::{OctreeParams, kept_cubes, level_counts, root_side};
use crate::{Cancelled, SurfaceError};

/// The padding of a block: cells of the second-finest solve level (`level_step` levels above the
/// deepest).
pub const PAD_CELLS: u64 = 16;
/// The sub-cells of a block on each axis in its kept-cube counts: `2^SUB_LEVELS`.
pub const SUB_LEVELS: u32 = 3;
/// The tree depths a block counts its leaves for ([`BlockCubes::leaves`]): the deepest level of its
/// kept cubes and the levels above it, down to which the whole volume's depth rule may lift them.
pub const LEAF_DEPTHS: u32 = 3;
/// The pixels a map window's corner is a multiple of (the pyramid's levels up to 2^5 are those of
/// the whole map).
pub const WINDOW_ALIGN: u32 = 32;

/// A box `[lo, hi)` in finest units of a tree.
pub type UnitBox = ([u64; 3], [u64; 3]);

/// The box of an octree node in finest units of a tree `depth` levels deep (a node deeper than
/// that: the box of its ancestor at `depth`).
pub fn node_box(node: u64, depth: u32) -> UnitBox {
    let n = ancestor(node, depth);
    let s = depth - level_of(n);
    let c = coords_of(n).map(|v| u64::from(v) << s);
    (c, c.map(|v| v + (1u64 << s)))
}

/// The padding of a block in finest units of a tree `depth` levels deep.
pub fn padding(depth: u32, params: &OctreeParams) -> u64 {
    PAD_CELLS << params.level_step.min(depth)
}

/// A box widened by `pad` on every side (not below 0).
pub fn widened(b: UnitBox, pad: u64) -> UnitBox {
    (b.0.map(|v| v.saturating_sub(pad)), b.1.map(|v| v + pad))
}

/// The box whose cubes a block's tree is made from: its solve box ([`padding`]) widened by the
/// padding again, so the 2:1 balance near the solve box's border sees the cubes beyond it.
pub fn tree_box(node: u64, depth: u32, params: &OctreeParams) -> UnitBox {
    widened(node_box(node, depth), 2 * padding(depth, params))
}

/// The part of the volume a block's tree is made for ([`super::Prepared::of_cubes`]): the box
/// whose leaves it keeps (its own box and the padding), and the nodes coarser than the block that
/// meet its tree box, which the tree splits whatever its cubes are. No leaf of the tree is then
/// coarser than the block, so each block owns the leaves inside its own box and the blocks' leaves
/// tile the volume: no leaf of one block's tree overlaps another's (pxc-jltt).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub padded: UnitBox,
    pub split: Vec<u64>,
}

impl Region {
    pub fn of(node: u64, depth: u32, params: &OctreeParams) -> Self {
        Self::with_padding(node, depth, padding(depth, params))
    }

    /// With the padding `pad` (finest units) in place of [`padding`].
    pub fn with_padding(node: u64, depth: u32, pad: u64) -> Self {
        let own = node_box(node, depth);
        let tree = widened(own, 2 * pad);
        let mut split = Vec::new();
        for l in 0..level_of(node).min(depth) {
            let size = 1u64 << (depth - l);
            let side = 1u64 << l;
            let lo = tree.0.map(|v| v / size);
            let hi = tree.1.map(|v| v.div_ceil(size).min(side));
            for z in lo[2]..hi[2] {
                for y in lo[1]..hi[1] {
                    for x in lo[0]..hi[0] {
                        split.push(key(l, [x as u32, y as u32, z as u32]));
                    }
                }
            }
        }
        split.sort_unstable();
        Self { padded: widened(own, pad), split }
    }
}

/// Whether two boxes meet (share volume).
pub fn meets(a: &UnitBox, b: &UnitBox) -> bool {
    (0..3).all(|i| a.0[i] < b.1[i] && b.0[i] < a.1[i])
}

/// Whether the cell of key `k` in a tree `depth` levels deep meets box `b`.
pub fn cell_meets(k: u64, depth: u32, b: &UnitBox) -> bool {
    let k = ancestor(k, depth);
    let c = corner(k, depth).map(u64::from);
    let size = 1u64 << (depth - level_of(k));
    meets(&(c, c.map(|v| v + size)), b)
}

/// The finest units of the blocks' cubes: the cells of level `max_depth`.
fn unit_depth(params: &OctreeParams) -> u32 {
    params.max_depth.min(tree::COORD_BITS)
}

/// What a block's cubes give ([`block_cubes`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockCubes {
    /// The block.
    pub node: u64,
    /// The deepest level its samples ask for (0: no sample).
    pub deepest: u32,
    /// The samples in it.
    pub samples: u64,
    /// The distinct cubes at its level or finer.
    pub cubes: u64,
    /// The kept cubes of each level, `0..=max_depth`.
    pub levels: Vec<u64>,
    /// The kept cubes of each sub-cell (`2^SUB_LEVELS` on an axis, x fastest; a cube coarser than
    /// a sub-cell in the one of its lower corner).
    pub cells: Vec<u64>,
    /// The `(key, image)` pairs of the cubes coarser than the block, sorted.
    pub shared: Vec<(u64, u32)>,
    /// The kept cubes at its level or finer, sorted.
    pub kept: Vec<u64>,
    /// The deepest level of its kept cubes (0: none): the first depth of [`BlockCubes::leaves`].
    pub leaves_depth: u32,
    /// The leaves that its kept cubes make in its box, per sub-cell (as [`BlockCubes::cells`]; a
    /// leaf coarser than a sub-cell in the one of its lower corner), for up to [`LEAF_DEPTHS`]
    /// tree depths from `leaves_depth` up, one row of sub-cells each: the tree of its own cubes
    /// alone, so the leaves that the 2:1 balance makes near its border for the cubes beyond it
    /// are not counted.
    pub leaves: Vec<u64>,
}

impl BlockCubes {
    /// Its leaves per sub-cell in a tree `depth` levels deep: the row of that depth, of the
    /// deepest counted when `depth` is deeper (its cubes are not lifted there), of the shallowest
    /// counted when it is shallower (more leaves than the tree has: its cubes lifted further
    /// merge). Empty with no leaf counted.
    pub fn leaves_at(&self, depth: u32) -> &[u64] {
        let n = 1usize << (3 * SUB_LEVELS);
        let rows = self.leaves.len() / n;
        if rows == 0 {
            return &[];
        }
        let row = (self.leaves_depth.saturating_sub(depth) as usize).min(rows - 1);
        &self.leaves[row * n..(row + 1) * n]
    }
}

/// The frame of a block's cubes: the lattice of the finest cells of `max_depth` levels (the
/// cubes' keys are those of the whole volume at any depth) and the block's box in it.
#[derive(Clone, Debug)]
pub struct CubeFrame {
    pub lattice: Lattice,
    volume: VolumeBox,
    root: f64,
    depth: u32,
    extent: [u32; 3],
    node: u64,
    owned: UnitBox,
}

impl CubeFrame {
    pub fn new(volume: &VolumeBox, params: &OctreeParams, node: u64) -> Result<Self, SurfaceError> {
        params.check().map_err(SurfaceError::Input)?;
        let depth = unit_depth(params);
        let root = root_side(volume);
        let lattice = Lattice::new(*volume, root / f64::from(1u32 << depth), 1 << tree::COORD_BITS)
            .map_err(|e| SurfaceError::Input(e.to_string()))?;
        let level = level_of(node);
        if level > depth {
            return Err(SurfaceError::Input(format!(
                "a block of level {level} is finer than the octree's cells"
            )));
        }
        let extent = lattice.cubes.map(|c| c as u32);
        Ok(Self { lattice, volume: *volume, root, depth, extent, node, owned: node_box(node, depth) })
    }

    /// The block's box in lattice coordinates.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.owned.0.map(|v| v as f64), self.owned.1.map(|v| v as f64))
    }

    /// The cubes of the samples of one map that lie in the block. `image` is the map's number among
    /// the maps; the cubes carry its physical image's ([`DepthImage::image`]).
    pub fn map_cubes(&self, map: &DepthImage, image: u32, params: &OctreeParams) -> MapCubes {
        let (lo, hi) = self.owned;
        let inside = |c: [u32; 3]| (0..3).all(|a| u64::from(c[a]) >= lo[a] && u64::from(c[a]) < hi[a]);
        let image = map.image(image);
        vote::cubes_where(map, image, &self.lattice, self.depth, self.root, self.extent, params, &inside)
    }

    /// The block's cubes from those of its maps ([`CubeFrame::map_cubes`]).
    pub fn finish(&self, made: Vec<MapCubes>, params: &OctreeParams) -> BlockCubes {
        let (node, level) = (self.node, level_of(self.node));
        let deepest = made.iter().map(|m| m.deepest).max().unwrap_or(0);
        let samples = made.iter().map(|m| m.samples).sum();
        let (shared, kept, cubes) = counted(&made, level, params.min_cameras, PART_KEYS);
        drop(made);
        let mut cells = vec![0u64; 1 << (3 * SUB_LEVELS)];
        for k in &kept {
            cells[sub_cell_of(node, *k)] += 1;
        }
        let leaves_depth = kept.iter().map(|k| level_of(*k)).max().unwrap_or(0);
        let mut leaves = Vec::new();
        if !kept.is_empty() {
            for d in (leaves_depth.saturating_sub(LEAF_DEPTHS - 1).max(level).max(1)..=leaves_depth).rev() {
                leaves.extend(self.sub_cell_leaves(&kept, d));
            }
        }
        BlockCubes {
            node,
            deepest,
            samples,
            cubes,
            levels: level_counts(&kept, self.depth),
            cells,
            shared,
            kept,
            leaves_depth,
            leaves,
        }
    }

    /// The leaves per sub-cell that the block's kept cubes make in its box, lifted to a tree
    /// `depth` levels deep: the tree a solve block makes ([`super::Prepared::of_cubes`]), of these
    /// cubes alone, its nodes above the block split ([`Region`]).
    fn sub_cell_leaves(&self, kept: &[u64], depth: u32) -> Vec<u64> {
        let node = self.node;
        let level = level_of(node);
        let extent = Lattice::new(self.volume, self.root / f64::from(1u32 << depth), 1 << tree::COORD_BITS)
            .map(|l| l.cubes.map(|c| c as u32))
            .unwrap_or_else(|_| self.extent.map(|e| e.div_ceil(1 << (self.depth - depth))));
        let split = Region::with_padding(node, depth, 0).split;
        let lifted = super::lifted(kept.to_vec(), depth);
        let mut out = vec![0u64; 1 << (3 * SUB_LEVELS)];
        // Only counted: no sort, and not which of them a cube holds (pxc-q3eb).
        let Ok(leaves) = tree::leaf_keys(&lifted, depth, extent, &split, &|| false) else {
            return out;
        };
        for k in leaves {
            if level_of(k) >= level && ancestor(k, level) == node {
                out[sub_cell_of(node, k)] += 1;
            }
        }
        out
    }
}

/// The cubes of the maps that one part of [`counted`] gathers, about: 4 MiB of pairs a thread.
const PART_KEYS: usize = 1 << 18;

/// The cubes of a block of `level` from those of its maps: the `(key, image)` pairs of the coarser
/// ones, sorted; the keys at its level or finer that at least `min_cameras` images made, sorted;
/// and the count of the distinct ones of these. Counted in parts of the key range of about `part`
/// cubes, so beside the maps' keys only the parts in work hold pairs (pxc-q3eb: the pairs of all
/// the maps at once were most of a cubes task's memory).
fn counted(made: &[MapCubes], level: u32, min_cameras: u32, part: usize) -> (Vec<(u64, u32)>, Vec<u64>, u64) {
    let total: usize = made.iter().map(|m| m.keys.len()).sum();
    let parts = total.div_ceil(part.max(1)).max(1);
    // The first key of each part: even steps through every n-th key of the maps, sorted.
    let step = (part / 1024).max(1);
    let mut picked: Vec<u64> = made.iter().flat_map(|m| m.keys.iter().step_by(step).copied()).collect();
    picked.par_sort_unstable();
    let mut firsts: Vec<u64> =
        (1..parts).filter_map(|p| picked.get(p * picked.len() / parts).copied()).collect();
    firsts.dedup();
    drop(picked);
    let counts: Vec<_> = (0..=firsts.len())
        .into_par_iter()
        .map(|p| {
            // All the pairs of a key are in one part.
            let of_map: Vec<&[u64]> = made
                .iter()
                .map(|m| {
                    let from = p.checked_sub(1).map_or(0, |q| m.keys.partition_point(|k| *k < firsts[q]));
                    let to = firsts.get(p).map_or(m.keys.len(), |f| m.keys.partition_point(|k| k < f));
                    &m.keys[from..to]
                })
                .collect();
            let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(of_map.iter().map(|k| k.len()).sum());
            for (m, keys) in made.iter().zip(of_map) {
                pairs.extend(keys.iter().map(|k| (*k, m.image)));
            }
            pairs.sort_unstable();
            // The maps of one physical image can make the same cube.
            pairs.dedup();
            let split = pairs.partition_point(|(k, _)| level_of(*k) < level);
            let (kept, cubes) = kept_cubes(&pairs[split..], min_cameras);
            pairs.truncate(split);
            pairs.shrink_to_fit();
            (pairs, kept, cubes)
        })
        .collect();
    let (mut shared, mut cubes) = (Vec::new(), 0);
    let mut kept = Vec::with_capacity(counts.iter().map(|c| c.1.len()).sum());
    for (s, k, n) in counts {
        shared.extend(s);
        kept.extend(k);
        cubes += n;
    }
    (shared, kept, cubes)
}

/// The cubes of the samples that lie in block `node`, from the maps that see it (`maps`: the
/// image number of each, and its layers over a window that holds the block).
pub fn block_cubes(
    maps: &[(u32, DepthImage)],
    volume: &VolumeBox,
    params: &OctreeParams,
    node: u64,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<BlockCubes, SurfaceError> {
    let frame = CubeFrame::new(volume, params, node)?;
    let made = maps
        .par_iter()
        .map(|(image, m)| if cancel() { Err(Cancelled) } else { Ok(frame.map_cubes(m, *image, params)) })
        .collect::<Result<_, _>>()?;
    Ok(frame.finish(made, params))
}

/// What every block's solve needs of all the blocks' cubes: the tree's depth (the whole volume's
/// rule), the kept cubes coarser than the blocks, and the counts of the report.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Global {
    /// The deepest level the samples ask for.
    pub asked: u32,
    /// The tree's depth: `asked`, or the level that holds `depth_quantile` of the kept cubes.
    pub depth: u32,
    /// The kept cubes coarser than their blocks, sorted (lifted to `depth`).
    pub coarse: Vec<u64>,
    pub cubes: u64,
    pub kept: u64,
}

/// [`Global`] from every block's cubes (their `kept` lists are not read).
pub fn global<'b>(blocks: impl IntoIterator<Item = &'b BlockCubes>, params: &OctreeParams) -> Global {
    let unit = unit_depth(params);
    let (mut asked, mut cubes) = (0u32, 0u64);
    let mut counts = vec![0u64; unit as usize + 1];
    let mut shared = Vec::new();
    for b in blocks {
        asked = asked.max(b.deepest);
        cubes += b.cubes;
        for (c, n) in counts.iter_mut().zip(&b.levels) {
            *c += n;
        }
        shared.extend_from_slice(&b.shared);
    }
    shared.sort_unstable();
    shared.dedup();
    let (coarse, coarse_cubes) = kept_cubes(&shared, params.min_cameras);
    for (c, n) in counts.iter_mut().zip(level_counts(&coarse, unit)) {
        *c += n;
    }
    let asked = asked.max(1);
    let depth = super::deepest_level(&counts[..=asked as usize], asked, params);
    Global {
        asked,
        depth,
        kept: counts.iter().sum(),
        coarse: super::lifted(coarse, depth),
        cubes: cubes + coarse_cubes,
    }
}

/// The leaves of a block and what its solve gives them: the field of a block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Field {
    /// Sorted leaf keys.
    pub keys: Vec<u64>,
    pub u: Vec<f32>,
    pub band: Vec<u8>,
    /// The maps that agree with each leaf and that see through it ([`super::vote::Seen`]).
    pub agree: Vec<u8>,
    pub through: Vec<u8>,
    pub supported: Vec<bool>,
}

impl Field {
    /// The leaves of the field that meet box `b` (closed: a leaf that only touches it is in).
    pub fn touching(&self, depth: u32, b: &UnitBox) -> Self {
        let closed = (b.0.map(|v| v.saturating_sub(1)), b.1.map(|v| v + 1));
        let mut out = Self::default();
        for (i, k) in self.keys.iter().enumerate() {
            if cell_meets(*k, depth, &closed) {
                out.keys.push(*k);
                out.u.push(self.u[i]);
                out.band.push(self.band[i]);
                out.agree.push(self.agree[i]);
                out.through.push(self.through[i]);
                out.supported.push(self.supported[i]);
            }
        }
        out
    }
}

/// The dual cells of block `owned` (finest units of a tree `depth` levels deep) from the fields of
/// its leaves and of every other leaf that touches its box ([`Field::touching`]).
pub fn mesh_block(
    fields: Vec<Field>,
    depth: u32,
    volume: &VolumeBox,
    owned: UnitBox,
    params: &OctreeParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Dual, SurfaceError> {
    let n: usize = fields.iter().map(|f| f.keys.len()).sum();
    let mut order: Vec<(u64, u32, u32)> = Vec::with_capacity(n);
    for (b, f) in fields.iter().enumerate() {
        order.extend(f.keys.iter().enumerate().map(|(i, k)| (*k, b as u32, i as u32)));
    }
    order.par_sort_unstable();
    if order.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(SurfaceError::Input("two blocks hold the same leaf".into()));
    }
    let keys = order.iter().map(|o| o.0).collect();
    let u: Vec<f32> = order.iter().map(|(_, b, i)| fields[*b as usize].u[*i as usize]).collect();
    let band: Vec<u8> = order.iter().map(|(_, b, i)| fields[*b as usize].band[*i as usize]).collect();
    let supported: Vec<bool> =
        order.iter().map(|(_, b, i)| fields[*b as usize].supported[*i as usize]).collect();
    let agreed: Vec<bool> = order
        .iter()
        .map(|(_, b, i)| {
            let f = &fields[*b as usize];
            params.agrees(f.agree[*i as usize], f.through[*i as usize])
        })
        .collect();
    drop(order);
    drop(fields);
    if cancel() {
        return Err(Cancelled.into());
    }
    let grid = Grid::new(keys, depth);
    let cell = root_side(volume) / f64::from(1u32 << depth);
    let box_extent: [f64; 3] = std::array::from_fn(|a| (volume.max[a] - volume.min[a]) / cell);
    let extract = if params.extraction == 1 { super::corner::corner } else { mesh::dual };
    let leaves = mesh::Leaves { band: &band, supported: &supported, agreed: &agreed };
    extract(&grid, &u, &leaves, box_extent, params.support_floor, Some(owned), cancel)
}

/// The window `[x0, y0, width, height]` of `view` that sees the part of the box `[lo, hi]`
/// (lattice coordinates of `lattice`) at least `near` in front of the camera (camera z), with
/// `margin` pixels around it, its corner a multiple of [`WINDOW_ALIGN`] and its far edge too or at
/// the view's edge; `None` when no part of the box is that far in front or it is outside the view.
/// `near` above 0 keeps a camera inside the work volume from reading its whole view for every
/// block near it.
pub fn box_window(
    view: &DepthView,
    lattice: &Lattice,
    lo: [f64; 3],
    hi: [f64; 3],
    margin: f64,
    near: f64,
) -> Option<[u32; 4]> {
    let near = near.max(1e-9);
    let corner = |c: usize| {
        let g = Vector3::from([0, 1, 2].map(|a| if c & (1 << a) == 0 { lo[a] } else { hi[a] }));
        view.pose.scene_to_camera(&lattice.to_internal(&g))
    };
    let corners: [Vector3<f64>; 8] = std::array::from_fn(corner);
    // The box clipped to z >= near: its corners in front, and where its edges cross the plane.
    let mut points: Vec<Vector3<f64>> = corners.iter().filter(|x| x.z >= near).copied().collect();
    for a in 0..8usize {
        for axis in 0..3 {
            let b = a | (1 << axis);
            if b == a {
                continue;
            }
            let (p, q) = (corners[a], corners[b]);
            if (p.z - near) * (q.z - near) < 0.0 {
                points.push(p + (q - p) * ((near - p.z) / (q.z - p.z)));
            }
        }
    }
    if points.is_empty() {
        return None;
    }
    let (mut u0, mut u1, mut v0, mut v1) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for x in &points {
        let (u, v) = view.project(x)?;
        (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
    }
    let span = |min: f64, max: f64, size: u32| -> Option<(u32, u32)> {
        let first = (min - margin).floor();
        let end = (max + margin).ceil() + 1.0;
        if !(first.is_finite() && end.is_finite()) || end <= 0.0 || first >= f64::from(size) {
            return None;
        }
        let first = (first.max(0.0) as u32) / WINDOW_ALIGN * WINDOW_ALIGN;
        let end = ((end.min(f64::from(size)) as u32).div_ceil(WINDOW_ALIGN) * WINDOW_ALIGN).min(size);
        (end > first).then_some((first, end - first))
    };
    let (x, w) = span(u0, u1, view.width)?;
    let (y, h) = span(v0, v1, view.height)?;
    Some([x, y, w, h])
}

/// The place in [`BlockCubes::cells`] of the sub-cell of block `node` that holds cell `k` (a cell
/// of the block's level or finer; one coarser than a sub-cell: the sub-cell of its lower corner).
fn sub_cell_of(node: u64, k: u64) -> usize {
    let side = 1usize << SUB_LEVELS;
    let sub = level_of(node) + SUB_LEVELS;
    let origin = coords_of(node).map(|v| v << SUB_LEVELS);
    let c = if level_of(k) >= sub {
        coords_of(ancestor(k, sub))
    } else {
        coords_of(k).map(|v| v << (sub - level_of(k)))
    };
    let at = [0, 1, 2].map(|a| (c[a] - origin[a]) as usize);
    at[0] + side * (at[1] + side * at[2])
}

/// The sub-cell keys of a block (level `level_of(node) + SUB_LEVELS`) in the order of
/// [`BlockCubes::cells`].
pub fn sub_cells(node: u64) -> impl Iterator<Item = u64> {
    let side = 1u32 << SUB_LEVELS;
    let origin = coords_of(node).map(|v| v << SUB_LEVELS);
    let level = level_of(node) + SUB_LEVELS;
    (0..side * side * side).map(move |i| {
        key(level, [origin[0] + i % side, origin[1] + (i / side) % side, origin[2] + i / (side * side)])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counting the cubes part by part gives what one sort of all the pairs gives: no cube is cut
    /// between two parts, and the maps of one physical image count once.
    #[test]
    fn cubes_counted_in_parts_are_those_of_one_sort() {
        let mut state = 7u64;
        let mut next = |n: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        // 12 maps of 9 images; levels 2 to 5 in a few places, so that most cubes have many maps.
        let made: Vec<MapCubes> = (0..12u32)
            .map(|i| {
                let mut keys: Vec<u64> = (0..400)
                    .map(|_| {
                        let l = 2 + next(4) as u32;
                        key(l, [0; 3].map(|_: u32| next(4) as u32))
                    })
                    .collect();
                keys.sort_unstable();
                keys.dedup();
                MapCubes { image: i % 9, samples: 400, deepest: 5, keys }
            })
            .collect();
        let mut pairs: Vec<(u64, u32)> = made.iter().cloned().flat_map(MapCubes::pairs).collect();
        pairs.sort_unstable();
        pairs.dedup();
        let split = pairs.partition_point(|(k, _)| level_of(*k) < 3);
        let (kept, cubes) = kept_cubes(&pairs[split..], 8);
        assert!(split > 0 && !kept.is_empty() && (kept.len() as u64) < cubes, "the case has every kind");
        for part in [1, 7, 100, 1 << 20] {
            assert_eq!(counted(&made, 3, 8, part), (pairs[..split].to_vec(), kept.clone(), cubes), "{part}");
        }
    }
}
