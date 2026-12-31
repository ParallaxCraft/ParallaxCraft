//! The octree with levels of detail of a dense cloud (plans/fv/dense.md §5.11 "Point cloud
//! output"; plans/fv/platform.md §3.3 row `parallaxcraft-pointcloud`; M4-04), for display only:
//! exports, point counts, the histogram and the share a threshold marks come from the blocks of
//! the full cloud ([`crate::cloud`]).
//!
//! # The octree
//!
//! The root is a cube around the cloud ([`Cube::around`] its bounds). A node whose cube holds at
//! most [`BuildParams::node_points`] points is a leaf and holds each of them; a larger node is
//! inner, and its children are the octants that hold a point. Leaves at [`max_depth`] hold their
//! points whatever their number (points closer than 2⁻²³ of the root, in practice a few). So the
//! leaves partition the cloud: every point is in exactly one leaf.
//!
//! An inner node holds a sample of the points in its cube (Schütz et al. 2020: one point per
//! cell of a grid over the node, which looks even at every level): the grid has 2^`grid_bits`
//! cells along each axis, and a cell's point is the one of least priority, a fixed hash of the
//! point's bytes. Where those are more than `node_points`, the grid is halved until they fit.
//! Every point of a node is a point of the cloud, with the same bytes. A node's points are in the
//! order of their priority, so any first part of a node is an even sample of it. The octree
//! depends on the cloud's points only, not on their order: clouds fused in other tiles have the
//! same levels. (Two points of one cell or node with the same 64-bit priority but other bytes,
//! about 2⁻⁶⁴ a pair, would make the choice follow the cloud's order.)
//!
//! Least priority is decided cell by cell, and a cell of a node is the union of eight cells of
//! the grid of one child: so a node's sample is the merge of its children's, and the octree does
//! not depend on how its build is split. A cloud larger than the build's memory is counted on a
//! coarse grid, cut into chunk subtrees that each fit ([`BuildParams::chunk_points`]), built in
//! batches of chunks with one read of the blocks each ([`BuildParams::batch_points`]); the nodes
//! above the chunks come from the chunks' samples. The bytes are those of one build in memory
//! (D24), by test.
//!
//! # Stored form
//!
//! Each node is a point block ([`crate::block::PointBlock`], kind `pxc.cloud.block`) on the
//! cloud's position step, so a point has the bytes it has in the cloud's blocks, and every reader
//! of blocks reads a node. The hierarchy is a container of kind [`LEVELS_KIND`] ([`Levels`]): the
//! root cube, the node budget, and for each node its key, its number of points and its block.
//! In a `dense_cloud` product the hierarchy has the role [`LEVELS_ROLE`] and each node the role
//! [`NodeKey::role`] (`level:r` and the octants from the root), so the store keeps them with the
//! product.

use std::sync::Mutex;

use parallaxcraft_artifact::container::{ContainerWriter, ReadBudget};
use parallaxcraft_artifact::schema::{ChunkSpec, Schema};
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;

use crate::CloudError;
use crate::block::{Point, PointBlock};

/// The container kind of the hierarchy.
pub const LEVELS_KIND: &str = "pxc.cloud.levels";
/// The product role of the hierarchy.
pub const LEVELS_ROLE: &str = "levels";
/// The product role prefix of a node.
pub const LEVEL_ROLE_PREFIX: &str = "level:";
/// The most points of a node, but for a leaf at [`max_depth`]: the size of a C6 block.
pub const NODE_POINTS: usize = 1 << 16;
/// The cells of the sample grid of a node along each axis, as a power of two (128).
pub const GRID_BITS: u32 = 7;
/// The integer coordinates of a point in the root cube, bits per axis.
const COORD_BITS: u32 = 30;
/// The depth of the counting grid of a build in chunks.
const COUNT_DEPTH: u32 = 10;
/// The most nodes of a hierarchy.
pub const MAX_NODES: u64 = 1 << 24;
/// The nodes below which a node's children are built one after the other.
const PARALLEL_POINTS: usize = 1 << 18;

const CUBE_CHUNK: u32 = 1;
const NODE_CHUNK: u32 = 2;
const HASH_CHUNK: u32 = 3;
const CUBE_BYTES: u64 = 4 * 8 + 4 + 4;
const NODE_BYTES: u64 = 1 + 3 * 4 + 4;

/// The schema of the hierarchy.
pub const LEVELS_SCHEMA: Schema = Schema {
    kind: LEVELS_KIND,
    version: 1,
    chunks: &[
        ChunkSpec {
            id: CUBE_CHUNK,
            name: "cube",
            required: true,
            max_elements: 1,
            max_bytes: CUBE_BYTES,
            element_size: Some(CUBE_BYTES),
        },
        ChunkSpec {
            id: NODE_CHUNK,
            name: "node",
            required: true,
            max_elements: MAX_NODES,
            max_bytes: MAX_NODES * NODE_BYTES,
            element_size: Some(NODE_BYTES),
        },
        ChunkSpec {
            id: HASH_CHUNK,
            name: "hash",
            required: true,
            max_elements: MAX_NODES,
            max_bytes: MAX_NODES * 32,
            element_size: Some(32),
        },
    ],
    max_references: 0,
    record_order: "cube: the root's least corner (3 x f64), its side (f64), the node budget (u32) and the grid bits (u32); \
                   node: depth (u8), x, y, z (u32 each), points (u32); hash: the node's block; \
                   nodes by depth, then x, y, z",
};

/// The most bytes one read of a hierarchy may hold.
pub const READ_BUDGET: ReadBudget = ReadBudget { bytes: 3 * MAX_NODES * (NODE_BYTES + 32) + (1 << 20) };

/// The deepest node of an octree with sample grids of `grid_bits`.
pub fn max_depth(grid_bits: u32) -> u32 {
    COORD_BITS.saturating_sub(grid_bits)
}

/// The root cube of the octree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cube {
    /// The least corner.
    pub min: [f64; 3],
    /// The side, more than 0.
    pub side: f64,
}

impl Cube {
    /// The cube from the least corner of `bounds` whose side is their largest extent (a point
    /// on the far faces is in the last cell).
    pub fn around(bounds: [[f64; 3]; 2]) -> Self {
        let side = (0..3).map(|a| bounds[1][a] - bounds[0][a]).fold(0.0, f64::max);
        let side = if side.is_finite() && side > 0.0 { side } else { 1.0 };
        Self { min: bounds[0], side }
    }

    /// The cube of a node.
    pub fn of(&self, key: &NodeKey) -> Self {
        let side = self.side / f64::from(1u32 << key.depth.min(31));
        Self { min: [0, 1, 2].map(|a| self.min[a] + f64::from(key.xyz[a]) * side), side }
    }

    /// The integer coordinates of a position, [`COORD_BITS`] per axis, held to the cube.
    fn coords(&self, p: &[f64; 3]) -> [u32; 3] {
        let scale = f64::from(1u32 << COORD_BITS) / self.side;
        let top = f64::from((1u32 << COORD_BITS) - 1);
        [0, 1, 2].map(|a| ((p[a] - self.min[a]) * scale).floor().clamp(0.0, top) as u32)
    }
}

/// A node: its depth and its cube's place among the cubes of that depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeKey {
    pub depth: u8,
    pub xyz: [u32; 3],
}

impl NodeKey {
    pub const ROOT: Self = Self { depth: 0, xyz: [0; 3] };

    /// The child in `octant` (bit 0 x, bit 1 y, bit 2 z).
    pub fn child(&self, octant: u8) -> Self {
        Self { depth: self.depth + 1, xyz: [0, 1, 2].map(|a| self.xyz[a] << 1 | u32::from(octant >> a & 1)) }
    }

    /// The parent, none for the root.
    pub fn parent(&self) -> Option<Self> {
        (self.depth > 0).then(|| Self { depth: self.depth - 1, xyz: self.xyz.map(|v| v >> 1) })
    }

    /// The octant of the node in its parent.
    pub fn octant(&self) -> u8 {
        (0..3).map(|a| ((self.xyz[a] & 1) as u8) << a).sum()
    }

    /// The node of a point at `depth` (its coordinates).
    fn of_coords(c: &[u32; 3], depth: u32) -> Self {
        Self { depth: depth as u8, xyz: c.map(|v| v.checked_shr(COORD_BITS - depth).unwrap_or(0)) }
    }

    /// `r` and the octant of each depth from the root.
    pub fn path(&self) -> String {
        let mut s = String::with_capacity(1 + usize::from(self.depth));
        s.push('r');
        for l in (0..self.depth).rev() {
            let o: u32 = (0..3).map(|a| (self.xyz[a] >> l & 1) << a).sum();
            s.push(char::from(b'0' + o as u8));
        }
        s
    }

    /// The product role of the node.
    pub fn role(&self) -> String {
        format!("{LEVEL_ROLE_PREFIX}{}", self.path())
    }
}

/// A node of the hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelNode {
    pub key: NodeKey,
    pub points: u32,
    /// Its block.
    pub hash: ContentHash,
}

/// The hierarchy of an octree.
#[derive(Clone, Debug, PartialEq)]
pub struct Levels {
    pub cube: Cube,
    pub node_points: u32,
    pub grid_bits: u32,
    /// By key: depth, then x, y, z.
    pub nodes: Vec<LevelNode>,
}

impl Levels {
    /// The node of `key`.
    pub fn node(&self, key: &NodeKey) -> Option<&LevelNode> {
        self.nodes.binary_search_by(|n| n.key.cmp(key)).ok().and_then(|i| self.nodes.get(i))
    }

    /// The children of a node that the octree has, in octant order.
    pub fn children(&self, key: &NodeKey) -> impl Iterator<Item = &LevelNode> {
        (0..8).filter_map(|o| self.node(&key.child(o)))
    }

    /// Whether a node is a leaf (it has no child).
    pub fn is_leaf(&self, key: &NodeKey) -> bool {
        self.children(key).next().is_none()
    }

    /// Checks the hierarchy of a cloud of `points` points: keys in order and within their depth,
    /// a root, every other node's parent in it, each node within the budget (a leaf at the
    /// deepest depth excepted) and the leaves holding `points` together.
    pub fn check(&self, points: u64) -> Result<(), CloudError> {
        let bad = |m: String| Err(CloudError::Invalid(format!("the levels: {m}")));
        if self.node_points == 0 || self.grid_bits == 0 || self.grid_bits >= COORD_BITS {
            return bad(format!("budget {} and grid bits {}", self.node_points, self.grid_bits));
        }
        if !(self.cube.side.is_finite()
            && self.cube.side > 0.0
            && self.cube.min.iter().all(|v| v.is_finite()))
        {
            return bad("the cube is not a finite cube".into());
        }
        if self.nodes.windows(2).any(|w| w[0].key >= w[1].key) {
            return bad("the nodes are not in key order".into());
        }
        let deepest = max_depth(self.grid_bits);
        let mut leaves = 0u64;
        for n in &self.nodes {
            let k = &n.key;
            if u32::from(k.depth) > deepest || k.xyz.iter().any(|v| u64::from(*v) >= 1u64 << k.depth) {
                return bad(format!("node {k:?} is outside the octree"));
            }
            if k.parent().is_some_and(|p| self.node(&p).is_none()) || (k.depth == 0 && *k != NodeKey::ROOT) {
                return bad(format!("node {} has no parent", k.path()));
            }
            let leaf = self.is_leaf(k);
            if n.points == 0 || (n.points > self.node_points && !(leaf && u32::from(k.depth) == deepest)) {
                return bad(format!(
                    "node {} holds {} points (budget {})",
                    k.path(),
                    n.points,
                    self.node_points
                ));
            }
            if leaf {
                leaves += u64::from(n.points);
            }
        }
        if self.nodes.first().is_some_and(|n| n.key != NodeKey::ROOT) || (self.nodes.is_empty() && points > 0)
        {
            return bad("no root".into());
        }
        if leaves != points {
            return bad(format!("the leaves hold {leaves} points, the cloud {points}"));
        }
        Ok(())
    }

    /// The name and bytes of the container.
    pub fn encode(&self) -> Result<(ContentHash, Vec<u8>), CloudError> {
        let bad = |e: parallaxcraft_artifact::container::WriteError| CloudError::Invalid(e.to_string());
        let n = self.nodes.len() as u64;
        let mut cube: Vec<u8> =
            self.cube.min.iter().chain([&self.cube.side]).flat_map(|v| v.to_le_bytes()).collect();
        cube.extend(self.node_points.to_le_bytes());
        cube.extend(self.grid_bits.to_le_bytes());
        let mut nodes = Vec::with_capacity(self.nodes.len() * NODE_BYTES as usize);
        for node in &self.nodes {
            nodes.push(node.key.depth);
            node.key.xyz.iter().for_each(|v| nodes.extend(v.to_le_bytes()));
            nodes.extend(node.points.to_le_bytes());
        }
        let hashes = self.nodes.iter().flat_map(|n| *n.hash.as_bytes()).collect();
        let mut w = ContainerWriter::new(LEVELS_KIND, LEVELS_SCHEMA.version).map_err(bad)?;
        w.chunk(CUBE_CHUNK, 1, cube).map_err(bad)?;
        w.chunk(NODE_CHUNK, n, nodes).map_err(bad)?;
        w.chunk(HASH_CHUNK, n, hashes).map_err(bad)?;
        w.finish().map_err(bad)
    }

    /// Reads a hierarchy, checked against its name and its schema (not against a cloud:
    /// [`Self::check`]).
    pub fn decode(name: &ContentHash, bytes: &[u8]) -> Result<Self, CloudError> {
        let damaged = |e: parallaxcraft_artifact::container::ReadError| CloudError::Damaged(e.to_string());
        let c = LEVELS_SCHEMA.open(bytes, name, &READ_BUDGET).map_err(damaged)?;
        let read = |id: u32| c.chunk(id, &READ_BUDGET).map_err(damaged);
        let (cube, nodes, hashes) = (read(CUBE_CHUNK)?, read(NODE_CHUNK)?, read(HASH_CHUNK)?);
        let f = |i: usize| cube.get(8 * i..8 * i + 8).and_then(|b| b.try_into().ok()).map(f64::from_le_bytes);
        let u =
            |b: &[u8], at: usize| b.get(at..at + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
        let damaged = || CloudError::Damaged("the levels' columns do not hold their elements".into());
        let (min, side) = ([f(0), f(1), f(2)], f(3));
        let (Some(x), Some(y), Some(z), Some(side), Some(node_points), Some(grid_bits)) =
            (min[0], min[1], min[2], side, u(&cube, 32), u(&cube, 36))
        else {
            return Err(damaged());
        };
        let (nodes, rest) = nodes.as_chunks::<{ NODE_BYTES as usize }>();
        let (hashes, rest_hashes) = hashes.as_chunks::<32>();
        if !rest.is_empty() || !rest_hashes.is_empty() || nodes.len() != hashes.len() {
            return Err(damaged());
        }
        let nodes = nodes
            .iter()
            .zip(hashes)
            .map(|(n, h)| {
                let (Some(x), Some(y), Some(z), Some(points)) = (u(n, 1), u(n, 5), u(n, 9), u(n, 13)) else {
                    return Err(damaged());
                };
                Ok(LevelNode {
                    key: NodeKey { depth: n[0], xyz: [x, y, z] },
                    points,
                    hash: ContentHash::from_bytes(*h),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { cube: Cube { min: [x, y, z], side }, node_points, grid_bits, nodes })
    }
}

/// How an octree is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildParams {
    /// The most points of a node ([`NODE_POINTS`]).
    pub node_points: usize,
    /// The sample grid of an inner node, cells along each axis as a power of two ([`GRID_BITS`]).
    pub grid_bits: u32,
    /// The most points of a subtree built in memory: a larger cloud is built in chunks (at
    /// least `node_points`). Work splitting only: the octree is the same.
    pub chunk_points: u64,
    /// The most points of the chunks built after one read of the blocks. Work splitting only.
    pub batch_points: u64,
}

impl Default for BuildParams {
    fn default() -> Self {
        Self {
            node_points: NODE_POINTS,
            grid_bits: GRID_BITS,
            chunk_points: u64::MAX,
            batch_points: u64::MAX,
        }
    }
}

/// The memory of a build for each point it holds: the point and its coordinates, the order of
/// the subtree and its copy, the samples of the nodes being merged, and a node block encoded.
pub const BUILD_BYTES_PER_POINT: u64 = 160;

/// The blocks of a cloud, in point order.
pub trait BlockSource: Sync {
    type Error: Send;
    fn blocks(&self) -> usize;
    fn block(&self, index: usize) -> Result<PointBlock, Self::Error>;
}

/// Why a build gave no octree.
#[derive(Debug, thiserror::Error)]
pub enum LevelsError<E> {
    #[error(transparent)]
    Cloud(#[from] CloudError),
    /// The source or the store.
    #[error("the source")]
    Source(E),
}

/// Builds the octree of the cloud of `source` (`points` points; positions on `step`, the step
/// of the cloud's blocks) in `cube`, and gives each node's block to `put` (its name and bytes,
/// from any thread). The hierarchy is not stored: the caller encodes it.
pub fn build<S, F>(
    source: &S,
    points: u64,
    cube: Cube,
    step: f64,
    params: &BuildParams,
    put: F,
) -> Result<Levels, LevelsError<S::Error>>
where
    S: BlockSource,
    F: Fn(&ContentHash, Vec<u8>) -> Result<(), S::Error> + Sync,
{
    if params.node_points == 0 || params.grid_bits == 0 || params.grid_bits > 10 {
        return Err(CloudError::Invalid(format!(
            "an octree of {} points a node and {} grid bits",
            params.node_points, params.grid_bits
        ))
        .into());
    }
    let cx = Cx {
        step,
        node_points: params.node_points,
        grid_bits: params.grid_bits,
        deepest: max_depth(params.grid_bits),
        put: &put,
        nodes: Mutex::new(Vec::new()),
    };
    let chunk_points = params.chunk_points.max(params.node_points as u64);
    // The chunks, from a count of the points on a coarse grid when they do not fit one.
    let count_depth = COUNT_DEPTH.min(cx.deepest);
    let (chunks, sizes): (Vec<NodeKey>, Vec<u64>) = if points <= chunk_points {
        (vec![NodeKey::ROOT], vec![points])
    } else {
        let cells = count(source, &cube, count_depth)?;
        let mut chunks = Vec::new();
        cut(&cells, NodeKey::ROOT, count_depth, chunk_points, &mut chunks);
        let sizes = chunks.iter().map(|k| cell_points(&cells, k, count_depth)).collect();
        (chunks, sizes)
    };
    // Batches of chunks in key order, each read once.
    let mut tops: Vec<(NodeKey, Vec<Rep<Point>>)> = Vec::new();
    let mut first = 0;
    while first < chunks.len() {
        let mut end = first + 1;
        let mut held = sizes.get(first).copied().unwrap_or(0);
        while let Some(s) = sizes.get(end) {
            if held + s > params.batch_points {
                break;
            }
            held += s;
            end += 1;
        }
        let batch = chunks.get(first..end).unwrap_or_default();
        let gathered = gather(source, &cube, batch, count_depth)?;
        let built: Vec<(NodeKey, Vec<Rep<Point>>)> = gathered
            .into_par_iter()
            .zip(batch.par_iter())
            .map(|(pts, key)| {
                let mut ids: Vec<u32> = (0..pts.prio.len() as u32).collect();
                let reps = cx.node(&pts, &mut ids, *key)?;
                let owned = reps
                    .into_iter()
                    .map(|r| {
                        let point = pts.point(r.item as usize)?;
                        Ok(Rep { code: r.code, prio: r.prio, item: point })
                    })
                    .collect::<Result<Vec<_>, CloudError>>()?;
                Ok((*key, owned))
            })
            .collect::<Result<_, LevelsError<S::Error>>>()?;
        tops.extend(built);
        first = end;
    }
    // The nodes above the chunks, deepest first, from their children's samples.
    let mut above: Vec<NodeKey> =
        chunks.iter().flat_map(|k| std::iter::successors(k.parent(), NodeKey::parent)).collect();
    above.sort_unstable_by(|a, b| b.cmp(a));
    above.dedup();
    let mut samples: std::collections::BTreeMap<NodeKey, Vec<Rep<Point>>> = tops.into_iter().collect();
    for key in above {
        let children: Vec<(u8, Vec<Rep<Point>>)> =
            (0..8).filter_map(|o| samples.remove(&key.child(o)).map(|r| (o, r))).collect();
        let reps = merge(children, cx.grid_bits);
        let mut chosen = sample(&reps, cx.node_points);
        chosen.sort_unstable_by_key(|r| r.prio);
        let mut block = PointBlock::default();
        for r in &chosen {
            push(&mut block, &r.item);
        }
        cx.emit(key, &block)?;
        samples.insert(key, reps);
    }
    let mut nodes = cx.nodes.into_inner().map_err(|_| CloudError::Invalid("a build thread failed".into()))?;
    nodes.sort_unstable_by_key(|n| n.key);
    Ok(Levels {
        cube,
        node_points: u32::try_from(params.node_points).unwrap_or(u32::MAX),
        grid_bits: params.grid_bits,
        nodes,
    })
}

/// A cell of a node's sample grid and the point of least priority in it.
#[derive(Clone, Debug)]
struct Rep<T> {
    /// The cell, Morton order (x in the lowest bit), relative to the node.
    code: u64,
    prio: u64,
    item: T,
}

/// A bijective mix of a word (the SplitMix64 finaliser).
fn mix(z: u64) -> u64 {
    let mut z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The priority of a point: a hash of its stored bytes. A node holds its points as the cloud's
/// blocks do, so it also names a point in every node that holds it.
pub fn priority(p: &Point) -> u64 {
    let n = p.normal.map(f32::to_bits);
    let c = p.colour.map_or(1 << 24, |c| u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16);
    let words = [
        p.position[0].to_bits(),
        p.position[1].to_bits(),
        p.position[2].to_bits(),
        u64::from(n[0]) | u64::from(n[1]) << 32,
        u64::from(n[2]) | u64::from(c) << 32,
        u64::from(p.support),
    ];
    words.iter().fold(0, |h, w| mix(h ^ w))
}

/// The Morton code of cell coordinates of `bits` bits each.
fn morton(c: [u32; 3], bits: u32) -> u64 {
    let mut m = 0u64;
    for b in 0..bits {
        for (a, v) in c.iter().enumerate() {
            m |= u64::from(v >> b & 1) << (3 * b + a as u32);
        }
    }
    m
}

/// Keeps the point of least priority of a cell, the cells in order.
fn push_min<T>(out: &mut Vec<Rep<T>>, r: Rep<T>) {
    match out.last_mut() {
        Some(last) if last.code == r.code => {
            if r.prio < last.prio {
                *last = r;
            }
        }
        _ => out.push(r),
    }
}

/// A node's sample grid from its children's (in octant order): a node's cell holds eight
/// cells of one child.
fn merge<T>(children: Vec<(u8, Vec<Rep<T>>)>, grid_bits: u32) -> Vec<Rep<T>> {
    let mut out = Vec::with_capacity(children.iter().map(|(_, r)| r.len()).sum());
    for (o, reps) in children {
        for r in reps {
            push_min(&mut out, Rep { code: (u64::from(o) << (3 * grid_bits) | r.code) >> 3, ..r });
        }
    }
    out
}

/// The sample of a node within `budget` points: the grid halved until its points fit.
fn sample<T: Clone>(reps: &[Rep<T>], budget: usize) -> Vec<Rep<T>> {
    let mut s = reps.to_vec();
    while s.len() > budget {
        let mut next = Vec::with_capacity(s.len() / 2);
        for r in s {
            push_min(&mut next, Rep { code: r.code >> 3, ..r });
        }
        s = next;
    }
    s
}

fn push(block: &mut PointBlock, p: &Point) {
    block.position.push(p.position);
    block.normal.push(p.normal);
    if let Some(c) = p.colour {
        block.colour.push(c);
    }
    block.support.push(p.support);
}

/// The points of a chunk, in cloud order.
#[derive(Default)]
struct Pts {
    prio: Vec<u64>,
    coords: Vec<[u32; 3]>,
    block: PointBlock,
}

impl Pts {
    fn point(&self, i: usize) -> Result<Point, CloudError> {
        self.block.point(i).ok_or_else(|| CloudError::Invalid("a point of no chunk".into()))
    }

    /// The parts one after the other, each column joined on its own thread.
    fn join(parts: Vec<Pts>) -> Pts {
        fn column<T: Copy + Send>(parts: Vec<Vec<T>>) -> Vec<T> {
            let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
            parts.into_iter().for_each(|p| out.extend_from_slice(&p));
            out
        }
        let (mut prio, mut coords, mut position, mut normal, mut colour, mut support) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for p in parts {
            prio.push(p.prio);
            coords.push(p.coords);
            position.push(p.block.position);
            normal.push(p.block.normal);
            colour.push(p.block.colour);
            support.push(p.block.support);
        }
        let ((prio, coords), ((position, normal), (colour, support))) = rayon::join(
            || rayon::join(|| column(prio), || column(coords)),
            || {
                rayon::join(
                    || rayon::join(|| column(position), || column(normal)),
                    || rayon::join(|| column(colour), || column(support)),
                )
            },
        );
        Pts { prio, coords, block: PointBlock { position, normal, colour, support } }
    }
}

struct Cx<'a, F> {
    step: f64,
    node_points: usize,
    grid_bits: u32,
    deepest: u32,
    put: &'a F,
    nodes: Mutex<Vec<LevelNode>>,
}

impl<F> Cx<'_, F> {
    fn emit<E>(&self, key: NodeKey, block: &PointBlock) -> Result<(), LevelsError<E>>
    where
        F: Fn(&ContentHash, Vec<u8>) -> Result<(), E>,
    {
        let (hash, bytes) = block.encode_on(self.step)?;
        (self.put)(&hash, bytes).map_err(LevelsError::Source)?;
        let points =
            u32::try_from(block.len()).map_err(|_| CloudError::Invalid("a node of 2³² points".into()))?;
        self.nodes.lock().map_err(|_| CloudError::Invalid("a build thread failed".into()))?.push(LevelNode {
            key,
            points,
            hash,
        });
        Ok(())
    }

    /// Builds the subtree of `key` over the points `ids` of `pts` (reordered by octant), and
    /// gives its sample grid.
    fn node<E: Send>(&self, pts: &Pts, ids: &mut [u32], key: NodeKey) -> Result<Vec<Rep<u32>>, LevelsError<E>>
    where
        F: Fn(&ContentHash, Vec<u8>) -> Result<(), E> + Sync,
    {
        let depth = u32::from(key.depth);
        let g = self.grid_bits;
        if ids.len() <= self.node_points || depth >= self.deepest {
            ids.sort_unstable_by_key(|i| pts.prio.get(*i as usize).copied().unwrap_or_default());
            let mut block = PointBlock::default();
            for i in ids.iter() {
                push(&mut block, &pts.point(*i as usize)?);
            }
            self.emit(key, &block)?;
            let shift = COORD_BITS - depth - g;
            let mask = (1u32 << g) - 1;
            let mut reps: Vec<Rep<u32>> = ids
                .iter()
                .map(|i| {
                    let c = pts.coords.get(*i as usize).copied().unwrap_or_default();
                    let prio = pts.prio.get(*i as usize).copied().unwrap_or_default();
                    Rep { code: morton(c.map(|v| v >> shift & mask), g), prio, item: *i }
                })
                .collect();
            reps.sort_unstable_by_key(|r| (r.code, r.prio));
            reps.dedup_by_key(|r| r.code);
            return Ok(reps);
        }
        // Into octants.
        let bit = COORD_BITS - 1 - depth;
        let octant = |i: &u32| -> usize {
            let c = pts.coords.get(*i as usize).copied().unwrap_or_default();
            (0..3).map(|a| ((c[a] >> bit & 1) as usize) << a).sum()
        };
        let mut starts = [0usize; 9];
        for i in ids.iter() {
            starts[octant(i) + 1] += 1;
        }
        for o in 0..8 {
            starts[o + 1] += starts[o];
        }
        let mut sorted = vec![0u32; ids.len()];
        let mut at = starts;
        for i in ids.iter() {
            let o = octant(i);
            sorted[at[o]] = *i;
            at[o] += 1;
        }
        ids.copy_from_slice(&sorted);
        drop(sorted);
        let mut parts: Vec<(u8, &mut [u32])> = Vec::with_capacity(8);
        let mut rest = ids;
        for o in 0..8u8 {
            let (part, tail) = rest.split_at_mut(starts[usize::from(o) + 1] - starts[usize::from(o)]);
            rest = tail;
            if !part.is_empty() {
                parts.push((o, part));
            }
        }
        let parallel = parts.iter().map(|(_, p)| p.len()).sum::<usize>() > PARALLEL_POINTS;
        let run = |(o, part): (u8, &mut [u32])| self.node(pts, part, key.child(o)).map(|r| (o, r));
        let children: Vec<(u8, Vec<Rep<u32>>)> = if parallel {
            parts.into_par_iter().map(run).collect::<Result<_, _>>()?
        } else {
            parts.into_iter().map(run).collect::<Result<_, _>>()?
        };
        let reps = merge(children, g);
        let mut chosen = sample(&reps, self.node_points);
        chosen.sort_unstable_by_key(|r| r.prio);
        let chosen: Vec<u32> = chosen.into_iter().map(|r| r.item).collect();
        let mut block = PointBlock::default();
        for i in chosen {
            push(&mut block, &pts.point(i as usize)?);
        }
        self.emit(key, &block)?;
        Ok(reps)
    }
}

/// The points of each cell of the counting grid at `depth`, by Morton code.
fn count<S: BlockSource>(
    source: &S,
    cube: &Cube,
    depth: u32,
) -> Result<Vec<(u64, u64)>, LevelsError<S::Error>> {
    let per_block: Vec<Vec<(u64, u64)>> = (0..source.blocks())
        .into_par_iter()
        .map(|b| {
            let block = source.block(b).map_err(LevelsError::Source)?;
            let mut codes: Vec<u64> = block
                .position
                .iter()
                .map(|p| morton(NodeKey::of_coords(&cube.coords(p), depth).xyz, depth))
                .collect();
            codes.sort_unstable();
            let mut out: Vec<(u64, u64)> = Vec::new();
            for c in codes {
                match out.last_mut() {
                    Some((k, n)) if *k == c => *n += 1,
                    _ => out.push((c, 1)),
                }
            }
            Ok(out)
        })
        .collect::<Result<_, LevelsError<S::Error>>>()?;
    let mut all: Vec<(u64, u64)> = per_block.into_iter().flatten().collect();
    all.sort_unstable_by_key(|(k, _)| *k);
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(all.len());
    for (c, n) in all {
        match out.last_mut() {
            Some((k, m)) if *k == c => *m += n,
            _ => out.push((c, n)),
        }
    }
    Ok(out)
}

/// The Morton range at `depth` of the cells of a node.
fn range(key: &NodeKey, depth: u32) -> (u64, u64) {
    let shift = 3 * (depth - u32::from(key.depth));
    let first = morton(key.xyz, u32::from(key.depth)) << shift;
    (first, first + (1u64 << shift))
}

/// The chunks under `key`: the nodes of at most `chunk_points` points (or of the counting
/// depth) whose parent has more, in key order of a depth-first walk.
fn cut(cells: &[(u64, u64)], key: NodeKey, depth: u32, chunk_points: u64, out: &mut Vec<NodeKey>) {
    let n = cell_points(cells, &key, depth);
    if n == 0 {
        return;
    }
    if n <= chunk_points || u32::from(key.depth) >= depth {
        out.push(key);
        return;
    }
    for o in 0..8 {
        cut(cells, key.child(o), depth, chunk_points, out);
    }
}

/// The chunk of a cell of the counting grid: chunks in depth-first order have increasing ranges.
fn chunk_of(ranges: &[(u64, u64)], code: u64) -> Option<usize> {
    let i = ranges.partition_point(|(_, hi)| *hi <= code);
    ranges.get(i).filter(|(lo, _)| *lo <= code).map(|_| i)
}

/// The points of the cells of a node.
fn cell_points(cells: &[(u64, u64)], key: &NodeKey, depth: u32) -> u64 {
    let (lo, hi) = range(key, depth);
    let (a, b) = (cells.partition_point(|(c, _)| *c < lo), cells.partition_point(|(c, _)| *c < hi));
    cells.get(a..b).unwrap_or_default().iter().map(|(_, n)| n).sum()
}

/// One read of the blocks: the points of each chunk of `chunks`, in cloud order.
fn gather<S: BlockSource>(
    source: &S,
    cube: &Cube,
    chunks: &[NodeKey],
    depth: u32,
) -> Result<Vec<Pts>, LevelsError<S::Error>> {
    let ranges: Vec<(u64, u64)> = chunks.iter().map(|k| range(k, depth)).collect();
    let whole = chunks == [NodeKey::ROOT];
    let per_block: Vec<Vec<Pts>> = (0..source.blocks())
        .into_par_iter()
        .map(|b| {
            let block = source.block(b).map_err(LevelsError::Source)?;
            block.validate()?;
            let mut parts: Vec<Pts> = (0..chunks.len()).map(|_| Pts::default()).collect();
            for i in 0..block.len() {
                let p = block.point(i).ok_or_else(|| CloudError::Invalid("a short block".into()))?;
                let c = cube.coords(&p.position);
                let chunk = if whole {
                    Some(0)
                } else {
                    chunk_of(&ranges, morton(NodeKey::of_coords(&c, depth).xyz, depth))
                };
                if let Some(part) = chunk.and_then(|k| parts.get_mut(k)) {
                    part.prio.push(priority(&p));
                    part.coords.push(c);
                    push(&mut part.block, &p);
                }
            }
            Ok(parts)
        })
        .collect::<Result<_, LevelsError<S::Error>>>()?;
    let mut by_chunk: Vec<Vec<Pts>> =
        (0..chunks.len()).map(|_| Vec::with_capacity(per_block.len())).collect();
    for parts in per_block {
        for (o, p) in by_chunk.iter_mut().zip(parts) {
            o.push(p);
        }
    }
    Ok(by_chunk.into_par_iter().map(Pts::join).collect())
}

#[cfg(test)]
mod tests;
