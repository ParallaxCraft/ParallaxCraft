#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The CPU visibility operation of the colour products (plans/fv/dense.md §5.13, "Surface
//! visibility for colour products"): one index over the faces of the one surface that a stage
//! binds, and the queries that vertex colours, the orthomosaic, and the texture share. MVP-C10
//! made it (its bead binds the C8 operation, which did not exist yet); MVP-C8 binds it for the
//! vertex colours, so there is one implementation.
//!
//! Layer 2: no file or network access, no clock, no random numbers.
//!
//! # The index
//!
//! [`SurfaceIndex`] is a bounding volume hierarchy over the triangles, in the frame of the
//! positions it is given (the internal frame of the component). The build splits the faces at
//! the median of their centroids along the longest axis of the centroid bounds, with ties
//! broken by the face id, down to leaves of at most [`LEAF_FACES`] faces. The build and every
//! query are deterministic: a result never depends on the order in which the tree is walked.
//! The index holds all faces of the bound surface, so occluders outside a tile of the caller
//! are in it ("all geometry of the component" means the one bound surface, never the union of
//! the stored surfaces, so a full surface never hides its decimated copy).
//!
//! The index is our own (M5-07, T-IDX-0 of plans/fv/platform.md §3.2.6, 2026-12-17): the `bvh`
//! crate (0.11.0) as the broad phase gave the same hits with this crate's triangle test and tie
//! rule, its first-hit queries 1.2 to 1.6 times faster (an SAH tree) at 3.4 to 4.2 times the
//! build's peak memory, and it was not adopted: it does not build for the web target, and it
//! brings a second `nalgebra` and `rand`. The node layout here is also the device's
//! ([`gpu`]).
//!
//! # The broad test
//!
//! [`reach`] is the conservative test of which cameras may see a part of the surface, from the
//! part's ball and normal cone and the camera's valid region (a fisheye's passes 90°): the vertex
//! colours cull their tiles and blocks with it, the orthomosaic its rectangles (dense §5.13
//! "Visibility budget").
//!
//! # Ray tests
//!
//! A face is tested from both sides (Möller and Trumbore 1997, the ray–triangle test with
//! barycentric coordinates): an occluder hides from either side, so a back face still hides
//! what is behind it. The facing rule, which surface may take a colour, is the caller's.
//! A ray that meets a shared edge or vertex exactly may report each face that holds it: the
//! barycentric bounds are closed with a margin of [`BARYCENTRIC_MARGIN`], so a ray never passes
//! between two faces that share an edge. Callers that count layers merge hits at one place.
//!
//! # Visibility of a point on a face
//!
//! [`SurfaceIndex::face_point_visible`] tests the segment from the camera centre to the point,
//! with the ray parameter `t` running from 0 (the centre) to 1 (the point):
//!
//! - a hit with `t ≤ 1 − SELF_HIT_SHARE` on any face hides the point ([`Seen::Occluded`]);
//! - a hit with `|t − 1| < SELF_HIT_SHARE` on the target face, or on a face that shares a vertex
//!   with it, is a self-hit and is ignored;
//! - a hit there on another face cannot be told from the target within the numerical bounds:
//!   the sample is not observed ([`Seen::Undecided`]);
//! - else the point is seen ([`Seen::Visible`]).
//!
//! The tolerance [`SELF_HIT_SHARE`] is a share of the length of the segment, never a fixed value
//! in model units, and it covers only the rounding of the target's own depth: it never lets a
//! different surface in front of the target count as the target.
//!
//! [`SurfaceIndex::point_visible`] is the occlusion-only query for a point on no face (the gap
//! fill of the orthomosaic): the same rules with no target face.
//!
//! The values above are versioned with [`KERNEL_VERSION`]; a change of any of them or of a rule
//! raises it (plans/plan.md §4.3 "Cache key").
//!
//! # On the device
//!
//! [`rays`] asks the queries in batches, in three forms (a segment to a point on the surface or
//! to a free point, the first hit of a ray, the front hits of a ray), of a [`rays::RayService`]:
//! the kernel `visibility.rays` ([`gpu`]: the index in `f32` on the device, one walk, the three
//! queries), or its `f32` mirror on the CPU. Each answer is clear only when the `f32` arithmetic,
//! under every rounding the WGSL rules allow, cannot give another answer than this crate's `f64`
//! operation; else it is close and [`SurfaceIndex::confirm_segment`] and the other confirmations
//! ask the operation above. A face the device names gets its `t` from the CPU's own test. So
//! the answers after confirmation are this operation's answers, on every device (the bounds and
//! their proof are in the document of [`rays`]).

use nalgebra::Vector3;
use rayon::prelude::*;

/// The version of the index and the queries (part of the cache key of every task kind that uses
/// them).
pub const KERNEL_VERSION: u32 = 1;
/// The most faces in a leaf of the tree.
pub const LEAF_FACES: usize = 4;
/// The closed margin of the barycentric bounds of a hit, so that a ray through a shared edge
/// never passes between the two faces (dimensionless).
pub const BARYCENTRIC_MARGIN: f64 = 1e-10;
/// The share of the segment length within which a hit near the target is a self-hit (on the
/// target face or a face that shares a vertex with it) or undecided (on another face).
pub const SELF_HIT_SHARE: f64 = 1e-7;
/// The share of a box's size and coordinates by which each node box is made larger (rounding
/// only; it changes no result).
const BOX_PAD_SHARE: f64 = 1e-9;
/// The bytes of one node in [`SurfaceIndex::tree_bytes`]: two corners and three numbers.
const NODE_BYTES: usize = 6 * 8 + 3 * 4;

/// A surface that cannot be indexed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum IndexError {
    /// A position is not finite.
    #[error("vertex {0} has a coordinate that is not finite")]
    NotFinite(u32),
    /// A face names a vertex that does not exist.
    #[error("face {face} names vertex {vertex}, but the surface has {vertices} vertices")]
    VertexOutOfRange { face: u32, vertex: u32, vertices: u32 },
    /// More faces or vertices than the index can name.
    #[error("the surface is too large for the index")]
    TooLarge,
}

/// A hit of a ray on a face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The face id (its index in the triangle list).
    pub face: u32,
    /// The ray parameter: the hit is `origin + t · direction`.
    pub t: f64,
}

/// Whether a point is seen from a camera centre.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    Visible,
    /// Another surface is in front of the point.
    Occluded,
    /// Another face is at the point within the numerical bounds: the sample is not observed.
    Undecided,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    min: [f64; 3],
    max: [f64; 3],
    /// A leaf: the first index in `order`; an inner node: the index of the left child (the
    /// right child follows the whole left subtree, at `right`).
    first: u32,
    /// The face count of a leaf; 0 for an inner node.
    count: u32,
    /// The right child of an inner node.
    right: u32,
}

/// The index over the faces of one surface (see the crate document).
#[derive(Clone, Debug)]
pub struct SurfaceIndex {
    vertices: Vec<Vector3<f64>>,
    triangles: Vec<[u32; 3]>,
    order: Vec<u32>,
    nodes: Vec<Node>,
}

fn aabb_of(points: impl Iterator<Item = Vector3<f64>>) -> ([f64; 3], [f64; 3]) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for p in points {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    (min, max)
}

/// The nodes under a node of `n` faces, and under one of `n + 1`: a split halves the faces, so the
/// shape of the tree is known from their number.
fn nodes_below(n: usize) -> (usize, usize) {
    if n < LEAF_FACES {
        return (0, 0);
    }
    let (half, more) = nodes_below(n / 2);
    // n + 1 faces: of an even n, the halves n/2 and n/2 + 1; of an odd n, twice n/2 + 1.
    let (even, odd, next) = (2 + 2 * half, 2 + half + more, 2 + 2 * more);
    let (here, above) = if n.is_multiple_of(2) { (even, odd) } else { (odd, next) };
    (if n <= LEAF_FACES { 0 } else { here }, above)
}

/// The faces from which the two sides of a split are built in parallel.
const PARALLEL_FACES: usize = 1 << 12;

/// The build of the tree: the same tree on any number of threads, each subtree in its own part
/// of the nodes and of the order.
struct Build<'a> {
    vertices: &'a [Vector3<f64>],
    triangles: &'a [[u32; 3]],
    centroids: &'a [Vector3<f64>],
}

impl Build<'_> {
    /// Makes `node` over the faces `order` (from place `start` of the whole order) and the nodes
    /// `below` it (from place `base` of the nodes): its two children, all nodes under the left
    /// one, then those under the right one. Each step halves the faces, so the recursion is as
    /// deep as the tree: 32 at most.
    fn node(&self, node: &mut Node, below: &mut [Node], base: usize, order: &mut [u32], start: usize) {
        let (min, max) = aabb_of(
            order.iter().flat_map(|&f| self.triangles[f as usize].map(|v| self.vertices[v as usize])),
        );
        let (min, max) = pad(min, max);
        let n = order.len();
        debug_assert_eq!(below.len(), nodes_below(n).0, "the nodes under a node of {n} faces");
        let [left, right, below @ ..] = below else {
            *node = Node { min, max, first: start as u32, count: n as u32, right: 0 };
            return;
        };
        let (cmin, cmax) = aabb_of(order.iter().map(|&f| self.centroids[f as usize]));
        let extent = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
            0
        } else if extent[1] >= extent[2] {
            1
        } else {
            2
        };
        let mid = n / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            self.centroids[a as usize][axis].total_cmp(&self.centroids[b as usize][axis]).then(a.cmp(&b))
        });
        *node = Node { min, max, first: base as u32, count: 0, right: base as u32 + 1 };
        let (order_left, order_right) = order.split_at_mut(mid);
        let under_left = nodes_below(mid).0;
        let (below_left, below_right) = below.split_at_mut(under_left);
        let base = base + 2;
        let mut first = || self.node(left, below_left, base, order_left, start);
        let mut second = || self.node(right, below_right, base + under_left, order_right, start + mid);
        if n < PARALLEL_FACES {
            first();
            second();
        } else {
            rayon::join(first, second);
        }
    }
}

impl SurfaceIndex {
    /// Builds the index over the faces of a surface, in the frame of its positions.
    pub fn new(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Self, IndexError> {
        let mut index = Self::unbuilt(positions, triangles)?;
        index.build();
        Ok(index)
    }

    /// The index over these positions and faces with the tree that [`SurfaceIndex::tree_bytes`]
    /// gave for the same positions and faces: the index that [`SurfaceIndex::new`] builds,
    /// without the build (a reader keeps the tree in its scratch cache, keyed by the positions
    /// and faces and [`KERNEL_VERSION`]). `Ok(None)` when the tree does not fit them.
    pub fn with_tree(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        tree: &[u8],
    ) -> Result<Option<Self>, IndexError> {
        let mut index = Self::unbuilt(positions, triangles)?;
        Ok(index.read_tree(tree).map(|()| index))
    }

    /// The tree of the index: the face order and the nodes, little-endian.
    pub fn tree_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 4 * self.order.len() + NODE_BYTES * self.nodes.len());
        out.extend_from_slice(&(self.order.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for f in &self.order {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for n in &self.nodes {
            for v in n.min.iter().chain(&n.max) {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in [n.first, n.count, n.right] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Reads a tree and checks that it fits the faces: every face once in the order, every
    /// leaf range inside it, every child after its parent and inside the nodes.
    fn read_tree(&mut self, tree: &[u8]) -> Option<()> {
        let n = self.triangles.len();
        let u32_at = |at: usize| tree.get(at..at + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes);
        let f64_at = |at: usize| tree.get(at..at + 8).and_then(|b| b.try_into().ok()).map(f64::from_le_bytes);
        let (orders, nodes) = (u32_at(0)? as usize, u32_at(4)? as usize);
        if orders != n || tree.len() != 8 + 4 * orders + NODE_BYTES * nodes || (n > 0) != (nodes > 0) {
            return None;
        }
        let mut seen = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for k in 0..n {
            let f = u32_at(8 + 4 * k)?;
            if std::mem::replace(seen.get_mut(f as usize)?, true) {
                return None;
            }
            order.push(f);
        }
        let mut out = Vec::with_capacity(nodes);
        for k in 0..nodes {
            let at = 8 + 4 * n + NODE_BYTES * k;
            let v = |i: usize| f64_at(at + 8 * i);
            let node = Node {
                min: [v(0)?, v(1)?, v(2)?],
                max: [v(3)?, v(4)?, v(5)?],
                first: u32_at(at + 48)?,
                count: u32_at(at + 52)?,
                right: u32_at(at + 56)?,
            };
            // A child after its parent: the walk of a query always ends.
            let child = |c: u32| (c as usize) > k && (c as usize) < nodes;
            let fits = if node.count > 0 {
                node.first as usize + node.count as usize <= n
            } else {
                child(node.first) && child(node.right)
            };
            if !fits {
                return None;
            }
            out.push(node);
        }
        self.order = order;
        self.nodes = out;
        Some(())
    }

    /// The checked vertices and faces, with no tree yet.
    fn unbuilt(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Self, IndexError> {
        let vertices_len = u32::try_from(positions.len()).map_err(|_| IndexError::TooLarge)?;
        if u32::try_from(triangles.len()).is_err() {
            return Err(IndexError::TooLarge);
        }
        let mut vertices = Vec::with_capacity(positions.len());
        for (i, p) in positions.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(IndexError::NotFinite(i as u32));
            }
            vertices.push(Vector3::new(p[0], p[1], p[2]));
        }
        for (f, t) in triangles.iter().enumerate() {
            if let Some(&v) = t.iter().find(|&&v| v >= vertices_len) {
                return Err(IndexError::VertexOutOfRange {
                    face: f as u32,
                    vertex: v,
                    vertices: vertices_len,
                });
            }
        }
        Ok(SurfaceIndex { vertices, triangles: triangles.to_vec(), order: Vec::new(), nodes: Vec::new() })
    }

    /// The number of faces.
    pub fn faces(&self) -> usize {
        self.triangles.len()
    }

    /// The three corners of a face.
    pub fn corners(&self, face: u32) -> Option<[Vector3<f64>; 3]> {
        let t = self.triangles.get(face as usize)?;
        Some([self.vertices[t[0] as usize], self.vertices[t[1] as usize], self.vertices[t[2] as usize]])
    }

    /// The normal of a face by its winding (`(b − a) × (c − a)`), not normalised; zero for a
    /// face with no area.
    pub fn face_normal(&self, face: u32) -> Option<Vector3<f64>> {
        let [a, b, c] = self.corners(face)?;
        Some((b - a).cross(&(c - a)))
    }

    /// Whether two faces share a vertex (or are the same face).
    pub fn adjacent(&self, a: u32, b: u32) -> bool {
        match (self.triangles.get(a as usize), self.triangles.get(b as usize)) {
            (Some(ta), Some(tb)) => ta.iter().any(|v| tb.contains(v)),
            _ => false,
        }
    }

    fn build(&mut self) {
        let n = self.triangles.len();
        self.order = (0..n as u32).collect();
        if n == 0 {
            return;
        }
        let (vertices, triangles) = (&self.vertices, &self.triangles);
        let centroids: Vec<Vector3<f64>> = triangles
            .par_iter()
            .map(|t| (vertices[t[0] as usize] + vertices[t[1] as usize] + vertices[t[2] as usize]) / 3.0)
            .collect();
        self.nodes =
            vec![Node { min: [0.0; 3], max: [0.0; 3], first: 0, count: 0, right: 0 }; 1 + nodes_below(n).0];
        if let Some((root, below)) = self.nodes.split_first_mut() {
            Build { vertices, triangles, centroids: &centroids }.node(root, below, 1, &mut self.order, 0);
        }
    }

    /// The ray–triangle test of one face, both sides: the `t` of the hit in units of the
    /// direction's length, with no range test. The queries use it; a reader that knows the face
    /// of a hit (an answer of the device, [`rays`]) gets the `t` of the CPU operation from it.
    pub fn intersect_face(&self, face: u32, origin: &Vector3<f64>, dir: &Vector3<f64>) -> Option<f64> {
        self.intersect(face, origin, dir)
    }

    /// The ray–triangle test, both sides. `t` is in units of the direction's length.
    fn intersect(&self, face: u32, origin: &Vector3<f64>, dir: &Vector3<f64>) -> Option<f64> {
        let [a, b, c] = self.corners(face)?;
        let e1 = b - a;
        let e2 = c - a;
        let p = dir.cross(&e2);
        let det = e1.dot(&p);
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let inv = 1.0 / det;
        let s = origin - a;
        let u = s.dot(&p) * inv;
        if u < -BARYCENTRIC_MARGIN || u > 1.0 + BARYCENTRIC_MARGIN {
            return None;
        }
        let q = s.cross(&e1);
        let v = dir.dot(&q) * inv;
        if v < -BARYCENTRIC_MARGIN || u + v > 1.0 + BARYCENTRIC_MARGIN {
            return None;
        }
        let t = e2.dot(&q) * inv;
        t.is_finite().then_some(t)
    }

    /// Calls `visit` with every hit whose `t` is in `[t_min, t_max]`, until it returns `false`.
    /// The order of the calls is not defined; a caller's result must not depend on it.
    pub fn for_each_hit(
        &self,
        origin: &Vector3<f64>,
        dir: &Vector3<f64>,
        t_min: f64,
        t_max: f64,
        mut visit: impl FnMut(Hit) -> bool,
    ) {
        if self.nodes.is_empty() || t_min.partial_cmp(&t_max).is_none_or(|o| o.is_gt()) {
            return;
        }
        let inv = dir.map(|d| 1.0 / d);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = self.nodes[i];
            if !slab(&node, origin, &inv, t_min, t_max) {
                continue;
            }
            if node.count == 0 {
                stack.push(node.right as usize);
                stack.push(node.first as usize);
                continue;
            }
            for &f in &self.order[node.first as usize..(node.first + node.count) as usize] {
                if let Some(t) = self.intersect(f, origin, dir)
                    && t >= t_min
                    && t <= t_max
                    && !visit(Hit { face: f, t })
                {
                    return;
                }
            }
        }
    }

    /// The nearest hit with `t` in `[t_min, t_max]`; of hits at the same `t`, the lowest face id.
    pub fn first_hit(
        &self,
        origin: &Vector3<f64>,
        dir: &Vector3<f64>,
        t_min: f64,
        t_max: f64,
    ) -> Option<Hit> {
        if self.nodes.is_empty() || t_min.partial_cmp(&t_max).is_none_or(|o| o.is_gt()) {
            return None;
        }
        // The same hit as the visit of every hit: the least `t`, of equal `t` the lowest face. The
        // range shrinks to the best `t` found (a box that holds only `t` above it, or a face
        // there, cannot change the result; the tests are inclusive, so equal `t` is kept), and the
        // child whose box centre is nearer along the ray goes first (pxc-oj58).
        let mut best: Option<Hit> = None;
        let mut reach = t_max;
        let inv = dir.map(|d| 1.0 / d);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = self.nodes[i];
            if !slab(&node, origin, &inv, t_min, reach) {
                continue;
            }
            if node.count == 0 {
                let (l, r) = (node.first as usize, node.right as usize);
                let along = |n: &Node| (0..3).map(|k| (n.min[k] + n.max[k]) * dir[k]).sum::<f64>();
                if along(&self.nodes[l]) <= along(&self.nodes[r]) {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
                continue;
            }
            for &f in &self.order[node.first as usize..(node.first + node.count) as usize] {
                if let Some(t) = self.intersect(f, origin, dir)
                    && t >= t_min
                    && t <= reach
                    && best.is_none_or(|b| t < b.t || (t == b.t && f < b.face))
                {
                    best = Some(Hit { face: f, t });
                    reach = t;
                }
            }
        }
        best
    }

    /// Whether the point on `face` is seen from `centre` (see the crate document).
    pub fn face_point_visible(&self, centre: &Vector3<f64>, point: &Vector3<f64>, face: u32) -> Seen {
        self.segment(centre, point, Some(face))
    }

    /// The occlusion-only query: whether a point on no face is seen from `centre`.
    pub fn point_visible(&self, centre: &Vector3<f64>, point: &Vector3<f64>) -> Seen {
        self.segment(centre, point, None)
    }

    fn segment(&self, centre: &Vector3<f64>, point: &Vector3<f64>, target: Option<u32>) -> Seen {
        let dir = point - centre;
        if !dir.iter().all(|v| v.is_finite()) || dir.norm_squared() == 0.0 {
            return Seen::Undecided;
        }
        let mut seen = Seen::Visible;
        // t > 0 only: the camera centre is not on the surface; a hit behind it hides nothing.
        self.for_each_hit(centre, &dir, f64::MIN_POSITIVE, 1.0 + SELF_HIT_SHARE, |h| {
            if h.t <= 1.0 - SELF_HIT_SHARE {
                seen = Seen::Occluded;
                return false;
            }
            let own = target.is_some_and(|t| self.adjacent(t, h.face));
            if !own {
                seen = Seen::Undecided;
            }
            true
        });
        seen
    }
}

/// A node box made larger by [`BOX_PAD_SHARE`] of its size and coordinates, so that rounding in
/// the slab test never drops a face that lies on the border of its box.
fn pad(min: [f64; 3], max: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut scale = 0.0f64;
    for k in 0..3 {
        scale = scale.max(max[k] - min[k]).max(min[k].abs()).max(max[k].abs());
    }
    let d = scale * BOX_PAD_SHARE + f64::MIN_POSITIVE;
    (min.map(|v| v - d), max.map(|v| v + d))
}

/// The slab test of a ray against a node's box, for `t` in `[t_min, t_max]`.
fn slab(node: &Node, origin: &Vector3<f64>, inv: &Vector3<f64>, t_min: f64, t_max: f64) -> bool {
    let (mut lo, mut hi) = (t_min, t_max);
    for k in 0..3 {
        let a = (node.min[k] - origin[k]) * inv[k];
        let b = (node.max[k] - origin[k]) * inv[k];
        // A zero direction gives ±inf, or NaN when the origin is on the slab plane: NaN keeps
        // the box (min/max ignore it), which is conservative.
        let (near, far) = if a <= b { (a, b) } else { (b, a) };
        lo = lo.max(near);
        hi = hi.min(far);
        if lo > hi {
            return false;
        }
    }
    true
}

pub mod gpu;
pub mod rays;
pub mod reach;

#[cfg(test)]
mod tests;
