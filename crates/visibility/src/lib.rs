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
//! positions it is given (the internal frame of the component). The build splits the faces where
//! the surface area heuristic costs least (Wald 2007, binned; [`split`]), with ties broken by the
//! axis, the place and the face id, down to leaves of [`LEAF_FACES`] faces. The build and every
//! query are deterministic: a result never depends on the order in which the tree is walked.
//! The index holds all faces of the bound surface, so occluders outside a tile of the caller
//! are in it ("all geometry of the component" means the one bound surface, never the union of
//! the stored surfaces, so a full surface never hides its decimated copy).
//!
//! The index is our own (M5-07, T-IDX-0 of plans/fv/platform.md §3.2.6, 2026-12-17): the `bvh`
//! crate (0.11.0) as the broad phase gave the same hits with this crate's triangle test and tie
//! rule, its first-hit queries 1.2 to 1.6 times faster (an SAH tree) at 3.4 to 4.2 times the
//! build's peak memory, and it was not adopted: it does not build for the web target, and it
//! brings a second `nalgebra` and `rand`. The build here has such a tree since pxc-oxbn. The node
//! layout is also the device's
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
/// them). 2: the splits of the tree by the surface area heuristic, and with them the chunks
/// ([`chunks`]) that a reader stores; the answers are those of version 1.
pub const KERNEL_VERSION: u32 = 2;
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

/// A node of the tree, in 32 bytes. Its box is relative to the centre of the index and rounded
/// outward to `f32`, as on the device ([`rays`]): it holds what the box in `f64` holds, so a walk
/// meets every face it met there, and the boxes decide no answer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Node {
    min: [f32; 3],
    /// A leaf: the first index in `order`; an inner node: the index of the left child, with the
    /// right child next to it.
    first: u32,
    max: [f32; 3],
    /// The face count of a leaf; 0 for an inner node.
    count: u32,
}

impl Node {
    /// The children of an inner node.
    fn children(&self) -> [usize; 2] {
        [self.first as usize, self.first as usize + 1]
    }
}

/// The index over the faces of one surface (see the crate document).
#[derive(Clone, Debug)]
pub struct SurfaceIndex {
    vertices: Vec<Vector3<f64>>,
    triangles: Vec<[u32; 3]>,
    order: Vec<u32>,
    nodes: Vec<Node>,
    /// The centre of the box of the faces, which the boxes of the nodes are relative to.
    centre: Vector3<f64>,
    /// The largest coordinate of the box of the faces.
    scale: f64,
}

/// A box: its least and its greatest corner.
type Bounds = ([f64; 3], [f64; 3]);

/// The box of nothing.
const NO_BOUNDS: Bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);

/// The box of two boxes.
fn union(a: Bounds, b: Bounds) -> Bounds {
    ([0, 1, 2].map(|k| a.0[k].min(b.0[k])), [0, 1, 2].map(|k| a.1[k].max(b.1[k])))
}

fn aabb_of(points: impl Iterator<Item = Vector3<f64>>) -> Bounds {
    let (mut min, mut max) = NO_BOUNDS;
    for p in points {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    (min, max)
}

/// Checks that a surface can be indexed: its numbers fit, its vertices are finite, and its faces
/// name vertices it has.
fn check(vertices: &[Vector3<f64>], triangles: &[[u32; 3]]) -> Result<(), IndexError> {
    let count = u32::try_from(vertices.len()).map_err(|_| IndexError::TooLarge)?;
    if u32::try_from(triangles.len()).is_err() {
        return Err(IndexError::TooLarge);
    }
    if let Some(i) = vertices.iter().position(|p| !p.iter().all(|v| v.is_finite())) {
        return Err(IndexError::NotFinite(i as u32));
    }
    for (f, t) in triangles.iter().enumerate() {
        if let Some(&vertex) = t.iter().find(|&&v| v >= count) {
            return Err(IndexError::VertexOutOfRange { face: f as u32, vertex, vertices: count });
        }
    }
    Ok(())
}

/// The nodes under a node of `n` faces: its leaves are full but the last (see [`split`]), so
/// their number is known from that of the faces, and a tree of `k` leaves has `k − 1` inner nodes.
fn nodes_below(n: usize) -> usize {
    (2 * split::leaves(n)).saturating_sub(2)
}

/// The faces from which the two sides of a split are built in parallel.
const PARALLEL_FACES: usize = 1 << 12;

/// The nodes of the tree over faces in its order, each subtree in its own part of the nodes.
struct Nodes<'a> {
    index: &'a SurfaceIndex,
}

impl Nodes<'_> {
    /// Makes `node`, at `depth`, over the faces `order` (from place `start` of the whole order)
    /// with the borders `cuts` between its leaves, and the nodes `below` it (from place `base` of
    /// the nodes): its two children, all nodes under the left one, then those under the right
    /// one. Gives the bounds of the faces, before their padding: a node's are those of its
    /// children's.
    fn node(
        &self,
        node: &mut Node,
        below: &mut [Node],
        base: usize,
        (order, start): (&[u32], usize),
        (cuts, depth): (&[u8], u8),
    ) -> Bounds {
        let n = order.len();
        debug_assert_eq!(below.len(), nodes_below(n), "the nodes under a node of {n} faces");
        let ([left, right, below @ ..], Some(at)) = (below, split::cut_at(cuts, depth)) else {
            let own = self.index.bounds(order);
            *node = self.boxed(own, start, n);
            return own;
        };
        let mid = (at + 1) * LEAF_FACES;
        let (order_left, order_right) = order.split_at(mid);
        let (cuts_left, cuts_right) = (&cuts[..at], &cuts[at + 1..]);
        let under_left = nodes_below(mid);
        let (below_left, below_right) = below.split_at_mut(under_left);
        let under = base + 2;
        let mut first = || self.node(left, below_left, under, (order_left, start), (cuts_left, depth + 1));
        let mut second = || {
            let faces = (order_right, start + mid);
            self.node(right, below_right, under + under_left, faces, (cuts_right, depth + 1))
        };
        let (a, b) = if n < PARALLEL_FACES { (first(), second()) } else { rayon::join(first, second) };
        let own = union(a, b);
        *node = self.boxed(own, base, 0);
        own
    }

    /// The node with the box of `own`, padded, relative to the centre and rounded outward.
    fn boxed(&self, own: Bounds, first: usize, count: usize) -> Node {
        let (min, max) = pad(own);
        let centre = &self.index.centre;
        Node {
            min: [0, 1, 2].map(|k| down(min[k] - centre[k])),
            first: first as u32,
            max: [0, 1, 2].map(|k| up(max[k] - centre[k])),
            count: count as u32,
        }
    }
}

/// The `f32` at or below `x`.
fn down(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) > x { f.next_down() } else { f }
}

/// The `f32` at or above `x`.
fn up(x: f64) -> f32 {
    let f = x as f32;
    if f64::from(f) < x { f.next_up() } else { f }
}

/// The face order and the shape in `bytes` ([`SurfaceIndex::order_bytes`]), when it has each of
/// `faces` faces once and its shape is one of a tree.
fn read_order(bytes: &[u8], faces: usize) -> Option<(Vec<u32>, Vec<u8>)> {
    let (order, cuts) = bytes.split_at_checked(faces.checked_mul(4)?)?;
    if cuts.len() != split::leaves(faces).saturating_sub(1) || !split::is_shape(cuts, 0) {
        return None;
    }
    let order: Vec<u32> = order.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let mut seen = vec![false; faces];
    let once = |f: &u32| seen.get_mut(*f as usize).is_some_and(|s| !std::mem::replace(s, true));
    order.iter().all(once).then(|| (order, cuts.to_vec()))
}

impl SurfaceIndex {
    /// Builds the index over the faces of a surface, in the frame of its positions.
    pub fn new(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Self, IndexError> {
        Self::of(positions.iter().map(|p| Vector3::from(*p)).collect(), triangles.to_vec())
    }

    /// The index over a surface it takes over ([`SurfaceIndex::of`]) with the `order` that
    /// [`SurfaceIndex::order_bytes`] gave for the same positions and faces: the same index
    /// without the splits of the build (a reader keeps the order in its scratch cache, keyed by
    /// the positions and faces and [`KERNEL_VERSION`]). An order that does not have each face once
    /// is not used: the index is built. Also gives whether the order was used.
    pub fn with_order(
        vertices: Vec<Vector3<f64>>,
        triangles: Vec<[u32; 3]>,
        order: &[u8],
    ) -> Result<(Self, bool), IndexError> {
        let mut index = Self::unbuilt(vertices, triangles)?;
        let kept = read_order(order, index.triangles.len());
        let used = kept.is_some();
        match kept {
            Some((order, cuts)) => index.fill(order, &cuts),
            None => index.build(),
        }
        Ok((index, used))
    }

    /// The faces in the order of the tree, little-endian, then its shape, a byte a border between
    /// two leaves (the depth of the node that splits there): all of the tree that its build finds
    /// (its boxes follow from the faces under them), in 4.25 bytes a face, where the nodes take 16
    /// (pxc-vy2k: their bytes beside the index were the most a colour task held).
    pub fn order_bytes(&self) -> Vec<u8> {
        let faces = self.order.len();
        let mut out = Vec::with_capacity(4 * faces + split::leaves(faces));
        out.extend(self.order.iter().flat_map(|f| f.to_le_bytes()));
        let borders = out.len();
        out.resize(borders + split::leaves(faces).saturating_sub(1), 0);
        let mut todo = vec![(0usize, 0u8)];
        while let Some((node, depth)) = todo.pop() {
            let Some(n) = self.nodes.get(node).filter(|n| n.count == 0) else { continue };
            let [l, r] = n.children();
            out[borders + self.first_face(r) / LEAF_FACES - 1] = depth;
            todo.extend([(l, depth + 1), (r, depth + 1)]);
        }
        out
    }

    /// The place in the face order of the first face under a node.
    fn first_face(&self, mut node: usize) -> usize {
        while self.nodes[node].count == 0 {
            node = self.nodes[node].first as usize;
        }
        self.nodes[node].first as usize
    }

    /// The checked vertices and faces in the frame of their box, with no tree yet.
    fn unbuilt(vertices: Vec<Vector3<f64>>, triangles: Vec<[u32; 3]>) -> Result<Self, IndexError> {
        check(&vertices, &triangles)?;
        let (order, nodes) = (Vec::new(), Vec::new());
        let mut index =
            SurfaceIndex { vertices, triangles, order, nodes, centre: Vector3::zeros(), scale: 0.0 };
        if !index.triangles.is_empty() {
            let corners = |t: &[u32; 3]| t.map(|v| index.vertices[v as usize]);
            let bounds = |t: &[[u32; 3]]| aabb_of(t.iter().flat_map(corners));
            let whole = index.triangles.par_chunks(PARALLEL_FACES).map(bounds).reduce(|| NO_BOUNDS, union);
            let (min, max) = pad(whole);
            index.centre = Vector3::from_fn(|k, _| 0.5 * (min[k] + max[k]));
            index.scale = min.iter().chain(&max).fold(0.0, |m, v| v.abs().max(m));
        }
        Ok(index)
    }

    /// The index over a surface it takes over, so no second copy of it is held.
    pub fn of(vertices: Vec<Vector3<f64>>, triangles: Vec<[u32; 3]>) -> Result<Self, IndexError> {
        let mut index = Self::unbuilt(vertices, triangles)?;
        index.build();
        Ok(index)
    }

    /// The bytes of an index of so many vertices and faces, and those that its build holds past
    /// them: the shape of the tree, and the boxes of the faces, let go before the nodes are made,
    /// where they are the larger (the order takes the place of its records).
    pub fn memory(vertices: u64, faces: u64) -> (u64, u64) {
        let point = size_of::<Vector3<f64>>() as u64;
        let nodes = Self::node_count(faces) * size_of::<Node>() as u64;
        let boxes = faces * (size_of::<split::Boxed>() as u64 - 4);
        let shape = faces.div_ceil(LEAF_FACES as u64);
        (vertices * point + faces * (12 + 4) + nodes, shape + boxes.saturating_sub(nodes))
    }

    /// The nodes of the tree over so many faces.
    pub fn node_count(faces: u64) -> u64 {
        (2 * faces.div_ceil(LEAF_FACES as u64)).saturating_sub(1).max(1)
    }

    /// The vertices of the surface.
    pub fn vertices(&self) -> &[Vector3<f64>] {
        &self.vertices
    }

    /// The faces of the surface, each its three vertices.
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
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
        // Every split before the first node: the boxes of the faces are never held beside the nodes
        // (pxc-29kb).
        let mut boxed: Vec<split::Boxed> = self
            .triangles
            .par_iter()
            .zip(0..self.triangles.len() as u32)
            .map(|(t, f)| split::Boxed::of(f, t.map(|v| self.vertices[v as usize]), &self.centre))
            .collect();
        let mut cuts = vec![0u8; split::leaves(boxed.len()).saturating_sub(1)];
        let held = boxed.par_iter().map(|b| b.held).reduce(split::Held::default, |a, b| a.with(&b));
        split::arrange(&mut boxed, &mut cuts, &held, 0);
        // `collect` puts the order in the memory of the records, and does not give back the rest.
        let mut order: Vec<u32> = boxed.into_iter().map(|b| b.face).collect();
        order.shrink_to_fit();
        self.fill(order, &cuts);
    }

    /// The box of `faces`.
    fn bounds(&self, faces: &[u32]) -> Bounds {
        aabb_of(faces.iter().flat_map(|&f| self.triangles[f as usize].map(|v| self.vertices[v as usize])))
    }

    /// Makes the nodes of the tree over the faces in its `order`, with the shape `cuts`.
    fn fill(&mut self, order: Vec<u32>, cuts: &[u8]) {
        if order.is_empty() {
            return;
        }
        let mut nodes = vec![Node::default(); 1 + nodes_below(order.len())];
        if let Some((root, below)) = nodes.split_first_mut() {
            Nodes { index: self }.node(root, below, 1, (&order, 0), (cuts, 0));
        }
        (self.order, self.nodes) = (order, nodes);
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
        let (from, inv) = (origin - self.centre, dir.map(|d| 1.0 / d));
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = self.nodes[i];
            if !slab(&node, &from, &inv, t_min, t_max) {
                continue;
            }
            if node.count == 0 {
                let [l, r] = node.children();
                stack.push(r);
                stack.push(l);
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
        let (from, inv) = (origin - self.centre, dir.map(|d| 1.0 / d));
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = self.nodes[i];
            if !slab(&node, &from, &inv, t_min, reach) {
                continue;
            }
            if node.count == 0 {
                let [l, r] = node.children();
                let along = |n: &Node| (0..3).map(|k| f64::from(n.min[k] + n.max[k]) * dir[k]).sum::<f64>();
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
fn pad((min, max): Bounds) -> Bounds {
    let mut scale = 0.0f64;
    for k in 0..3 {
        scale = scale.max(max[k] - min[k]).max(min[k].abs()).max(max[k].abs());
    }
    let d = scale * BOX_PAD_SHARE + f64::MIN_POSITIVE;
    (min.map(|v| v - d), max.map(|v| v + d))
}

/// The slab test of a ray against a node's box, for `t` in `[t_min, t_max]`; `from` is the
/// ray's origin relative to the centre of the index.
fn slab(node: &Node, from: &Vector3<f64>, inv: &Vector3<f64>, t_min: f64, t_max: f64) -> bool {
    let (mut lo, mut hi) = (t_min, t_max);
    for k in 0..3 {
        let a = (f64::from(node.min[k]) - from[k]) * inv[k];
        let b = (f64::from(node.max[k]) - from[k]) * inv[k];
        // A zero direction gives ±inf, or NaN when the origin is on the slab plane: NaN keeps
        // the box (it is neither above `lo` nor below `hi`), which is conservative.
        let (near, far) = if a <= b { (a, b) } else { (b, a) };
        lo = if near > lo { near } else { lo };
        hi = if far < hi { far } else { hi };
    }
    // No axis ends the test early: three at once cost less than the branches (pxc-29kb).
    lo <= hi
}

pub mod chunks;
pub mod gpu;
pub mod rays;
pub mod reach;
mod split;

#[cfg(test)]
mod tests;
