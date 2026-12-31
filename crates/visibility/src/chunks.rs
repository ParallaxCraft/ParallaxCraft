//! The index cut into chunks, and which of them a bundle of segments can meet: what a reader
//! needs to hold only the part of a surface that its rays can reach (the orthomosaic's tiles,
//! plans/fv/dense.md §5.14a "The part of the surface a task holds").
//!
//! A chunk is a subtree of the index ([`SurfaceIndex::chunks`]): its faces are one run of the
//! face order, and its box holds them. The queries of this crate give the same answers on a part
//! of the surface as on the whole when the part holds every face whose box a query's segment
//! meets, its faces in the order of the whole surface and its corners shared as there: the walk's
//! order never decides, ties go to the lower face id, and a self-hit is a shared vertex.
//!
//! [`Chunks::between`] is exact for its boxes: a point of a segment from `c` to a point of the box
//! `B` at parameter `t` is anywhere in `c + t (B − c)`, a box whose sides are linear in `t`, so
//! the bundle meets a box `N` when the intervals of `t` in which they overlap along each axis have
//! a common value in `[0, 1]`.

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::{Bounds, IndexError, NO_BOUNDS, SurfaceIndex, pad, union};

/// The share of the coordinates and lengths of a bundle by which its box grows: past the
/// parameter that a segment's test reaches beyond its end ([`crate::SELF_HIT_SHARE`]) and the
/// rounding of the test.
const BUNDLE_PAD: f64 = 1e-6;

/// A node over the chunks: a chunk (its number) or two nodes.
#[derive(Clone, Copy, Debug)]
enum Below {
    Chunk(u32),
    Two(u32, u32),
}

/// The chunks of an index, with the top of its tree over them.
#[derive(Clone, Debug)]
pub struct Chunks {
    /// The top of the tree, the root first (none for an index with no face).
    nodes: Vec<([f64; 3], [f64; 3], Below)>,
    /// Per chunk, its run of the face order: `[first, end)`.
    runs: Vec<[usize; 2]>,
}

impl SurfaceIndex {
    /// The index cut into subtrees of at most `most` faces (at least a leaf's), in the order of
    /// the tree.
    pub fn chunks(&self, most: usize) -> Chunks {
        let most = most.max(crate::LEAF_FACES);
        let mut out = Chunks { nodes: Vec::new(), runs: Vec::new() };
        if self.nodes.is_empty() {
            return out;
        }
        // The run of a node ends where that of its right neighbour starts.
        out.nodes.push(([0.0; 3], [0.0; 3], Below::Chunk(0)));
        let mut todo = vec![(0usize, 0usize, [0, self.order.len()])];
        while let Some((at, k, [first, end])) = todo.pop() {
            let n = &self.nodes[k];
            let below = if n.count > 0 || end - first <= most {
                out.runs.push([first, end]);
                Below::Chunk(out.runs.len() as u32 - 1)
            } else {
                let left = out.nodes.len();
                out.nodes.extend([([0.0; 3], [0.0; 3], Below::Chunk(0)); 2]);
                let [l, r] = n.children();
                let mid = self.first_face(r);
                todo.push((left + 1, r, [mid, end]));
                todo.push((left, l, [first, mid]));
                Below::Two(left as u32, left as u32 + 1)
            };
            out.nodes[at].2 = below;
        }
        // The boxes from the faces, as the index keeps its own rounded outward to `f32`: the parts
        // that a reader stores do not depend on its rounding. Children come after their parent.
        let runs: Vec<Bounds> = out.runs.par_iter().map(|&[a, b]| self.bounds(&self.order[a..b])).collect();
        let mut own = vec![NO_BOUNDS; out.nodes.len()];
        for at in (0..own.len()).rev() {
            let (min, max, below) = &mut out.nodes[at];
            own[at] = match *below {
                Below::Chunk(c) => runs[c as usize],
                Below::Two(a, b) => union(own[a as usize], own[b as usize]),
            };
            (*min, *max) = pad(own[at]);
        }
        out
    }

    /// The faces of a chunk, in the order of the tree.
    pub fn chunk_faces(&self, chunks: &Chunks, chunk: usize) -> &[u32] {
        chunks.runs.get(chunk).and_then(|&[a, b]| self.order.get(a..b)).unwrap_or(&[])
    }

    /// The faces of a chunk as a surface of their own.
    pub fn piece(&self, chunks: &Chunks, chunk: usize) -> Piece {
        let mut faces = self.chunk_faces(chunks, chunk).to_vec();
        faces.sort_unstable();
        let corners = faces.iter().map(|&f| self.triangles[f as usize]);
        let mut ids: Vec<u32> = corners.clone().flatten().collect();
        ids.sort_unstable();
        ids.dedup();
        let place = |v: u32| ids.partition_point(|&i| i < v) as u32;
        let triangles = corners.map(|t| t.map(place)).collect();
        let vertices = ids.iter().map(|&v| self.vertices[v as usize]).collect();
        Piece { faces, ids, triangles, vertices }
    }

    /// The index over the faces of `pieces` (each chunk once), in the order of the whole surface
    /// and with its shared vertices; the faces are numbered from 0 in that order.
    pub fn of_pieces(pieces: Vec<Piece>) -> Result<Self, IndexError> {
        let mut ids: Vec<u32> = pieces.iter().flat_map(|p| &p.ids).copied().collect();
        ids.sort_unstable();
        ids.dedup();
        let mut vertices = vec![Vector3::zeros(); ids.len()];
        let mut faces = Vec::with_capacity(pieces.iter().map(|p| p.faces.len()).sum());
        for p in pieces {
            let place: Vec<u32> = p.ids.iter().map(|&v| ids.partition_point(|&i| i < v) as u32).collect();
            for (&k, v) in place.iter().zip(&p.vertices) {
                vertices[k as usize] = *v;
            }
            for (&f, t) in p.faces.iter().zip(&p.triangles) {
                // A corner past the piece's vertices stays past those of the whole: refused below.
                faces.push((f, t.map(|v| place.get(v as usize).copied().unwrap_or(u32::MAX))));
            }
        }
        drop(ids);
        faces.sort_unstable_by_key(|(f, _)| *f);
        Self::of(vertices, faces.into_iter().map(|(_, t)| t).collect())
    }
}

/// The faces of one chunk as a surface of their own, with their places in the whole surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Piece {
    /// The faces, by their number in the whole surface, ascending.
    pub faces: Vec<u32>,
    /// The vertices, by their number in the whole surface, ascending.
    pub ids: Vec<u32>,
    /// Per face, the places of its corners in `ids`.
    pub triangles: Vec<[u32; 3]>,
    /// Per vertex, its position.
    pub vertices: Vec<Vector3<f64>>,
}

impl Chunks {
    /// The number of chunks.
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// No chunk met yet.
    pub fn none_met(&self) -> Met {
        Met(vec![false; self.nodes.len()])
    }

    /// Adds to `met` each chunk whose box a segment from `centre` to a point of the box `lo..hi`
    /// can meet. The parts of the tree that `met` holds whole are not walked again.
    pub fn between(&self, centre: &Vector3<f64>, lo: &Vector3<f64>, hi: &Vector3<f64>, met: &mut Met) {
        let size = centre.abs().max().max(lo.abs().max()).max(hi.abs().max());
        let pad = BUNDLE_PAD * size;
        let (lo, hi) = (lo.map(|v| v - pad), hi.map(|v| v + pad));
        // A box that is not finite reaches everything.
        let finite = lo.iter().chain(hi.iter()).chain(centre.iter()).all(|v| v.is_finite());
        if !self.nodes.is_empty() {
            self.walk(0, &|min, max| !finite || meets(centre, &lo, &hi, min, max), met);
        }
    }

    fn walk(&self, node: u32, meets: &impl Fn(&[f64; 3], &[f64; 3]) -> bool, met: &mut Met) {
        let k = node as usize;
        let (min, max, below) = &self.nodes[k];
        if met.0[k] || !meets(min, max) {
            return;
        }
        met.0[k] = match *below {
            Below::Chunk(_) => true,
            Below::Two(a, b) => {
                self.walk(a, meets, met);
                self.walk(b, meets, met);
                met.0[a as usize] && met.0[b as usize]
            }
        };
    }

    /// The chunks of `met`.
    pub fn met<'a>(&'a self, met: &'a Met) -> impl Iterator<Item = usize> + 'a {
        self.nodes.iter().zip(&met.0).filter_map(|((_, _, below), met)| match below {
            Below::Chunk(c) if *met => Some(*c as usize),
            _ => None,
        })
    }
}

/// The chunks that some bundles can meet ([`Chunks::between`]): per node of the tree over them
/// whether every chunk under it is met.
#[derive(Clone, Debug)]
pub struct Met(Vec<bool>);

/// Whether a segment from `c` to a point of the box `lo..hi` can meet the box `min..max`.
fn meets(c: &Vector3<f64>, lo: &Vector3<f64>, hi: &Vector3<f64>, min: &[f64; 3], max: &[f64; 3]) -> bool {
    let (mut t0, mut t1) = (0f64, 1f64);
    for k in 0..3 {
        // At `t` the bundle spans c + t (lo − c) to c + t (hi − c): its lower side at or below
        // `max`, its upper side at or above `min`, each `t · slope ≤ room`.
        for (slope, room) in [(lo[k] - c[k], max[k] - c[k]), (c[k] - hi[k], c[k] - min[k])] {
            if slope > 0.0 {
                t1 = t1.min(room / slope);
            } else if slope < 0.0 {
                t0 = t0.max(room / slope);
            } else if room < 0.0 {
                return false;
            }
        }
        if t0 > t1 {
            return false;
        }
    }
    true
}
