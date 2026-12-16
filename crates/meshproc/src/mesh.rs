//! The surface on plain arrays, and its topology check (plans/fv/dense.md §5.11 "Topology").

use rayon::prelude::*;

use crate::volume::ConvexVolume;

/// A triangle surface of one component, in the internal frame of the component.
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// Vertex positions.
    pub positions: Vec<[f64; 3]>,
    /// Triangles as vertex indices; the winding gives the front side.
    pub triangles: Vec<[u32; 3]>,
    /// The stable id of each vertex: unique in the surface.
    pub ids: Vec<u64>,
    /// The support count of each vertex (physical images), before saturation.
    pub support: Vec<u32>,
}

/// Why a surface is not a valid input or output.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MeshError {
    #[error("the vertex arrays have different lengths")]
    LengthMismatch,
    #[error("the surface has {0} vertices; the limit is 2^32 - 1")]
    TooLarge(usize),
    #[error("triangle {0} names a vertex that is not there")]
    IndexOutOfRange(usize),
    #[error("vertex {0} has a coordinate that is not finite")]
    NotFinite(usize),
    #[error("the stable vertex id {0} is used twice")]
    DuplicateId(u64),
    #[error("vertex {0} is in no triangle")]
    UnusedVertex(usize),
    #[error("triangle {0} has a repeated vertex or zero area")]
    DegenerateTriangle(usize),
    #[error("triangle {0} has the vertices of another triangle")]
    DuplicateTriangle(usize),
    #[error("the edge between the vertices with ids {0} and {1} has more than two triangles")]
    NonManifoldEdge(u64, u64),
    #[error(
        "the two triangles of the edge between the vertices with ids {0} and {1} do not go along it in opposite directions"
    )]
    InconsistentWinding(u64, u64),
    #[error("vertex {0} is outside the work volume")]
    OutsideWorkVolume(usize),
}

/// The topology summary of a valid surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    /// The connected part of each triangle (parts are joined through shared edges only),
    /// numbered from 0 in the order of their first triangle.
    pub part_of_face: Vec<u32>,
    /// The number of parts.
    pub parts: u32,
    /// The vertices where separate triangle fans meet.
    pub fan_vertices: Vec<bool>,
    /// The number of edges with one triangle (open boundary edges).
    pub boundary_edges: u64,
}

/// The canonical key of an undirected edge.
pub(crate) fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Disjoint sets of `0..n`, each named by its smallest member.
pub(crate) struct Dsu(Vec<u32>);

impl Dsu {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }

    pub(crate) fn find(&mut self, mut x: u32) -> u32 {
        while self.0[x as usize] != x {
            let up = self.0[self.0[x as usize] as usize];
            self.0[x as usize] = up;
            x = up;
        }
        x
    }

    pub(crate) fn join(&mut self, a: u32, b: u32) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.0[hi as usize] = lo;
        }
    }
}

impl Mesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn face_count(&self) -> usize {
        self.triangles.len()
    }

    /// Checks that the surface is valid (plans/fv/dense.md §5.11 "Topology"): finite positions,
    /// unique ids, every vertex used, no repeated vertex or zero area, no duplicate triangle,
    /// one or two triangles per edge, opposite directions on an interior edge, and every vertex
    /// inside `volume` (within its rounding tolerance). Gives the topology summary.
    pub fn check(&self, volume: Option<&ConvexVolume>) -> Result<Topology, MeshError> {
        // On the threads of the current rayon pool, with the result and the first error of one
        // pass in order: vertices, ids, triangles, then edges in the order of their keys.
        let n = self.positions.len();
        if self.ids.len() != n || self.support.len() != n {
            return Err(MeshError::LengthMismatch);
        }
        if n >= u32::MAX as usize {
            return Err(MeshError::TooLarge(n));
        }
        let outside = |p: &[f64; 3]| volume.is_some_and(|v| !v.contains(*p));
        if let Some(i) =
            self.positions.par_iter().position_first(|p| !p.iter().all(|c| c.is_finite()) || outside(p))
        {
            return Err(if self.positions[i].iter().all(|c| c.is_finite()) {
                MeshError::OutsideWorkVolume(i)
            } else {
                MeshError::NotFinite(i)
            });
        }
        // The id used twice whose second use comes first.
        let mut ids: Vec<(u64, u32)> =
            self.ids.par_iter().enumerate().map(|(i, id)| (*id, i as u32)).collect();
        ids.par_sort_unstable();
        if let Some((id, _)) =
            ids.par_windows(2).filter(|w| w[0].0 == w[1].0).map(|w| (w[0].0, w[1].1)).min_by_key(|d| d.1)
        {
            return Err(MeshError::DuplicateId(id));
        }
        drop(ids);
        // The first triangle out of range, degenerate, or with the vertices of an earlier one.
        let bad = |f: usize| -> Option<MeshError> {
            let t = self.triangles[f];
            if t.iter().any(|&v| v as usize >= n) {
                return Some(MeshError::IndexOutOfRange(f));
            }
            let [a, b, c] = t;
            let area2 = cross(
                sub(self.positions[b as usize], self.positions[a as usize]),
                sub(self.positions[c as usize], self.positions[a as usize]),
            );
            (a == b || b == c || a == c || area2 == [0.0; 3]).then_some(MeshError::DegenerateTriangle(f))
        };
        let first_bad = (0..self.triangles.len()).into_par_iter().find_first(|f| bad(*f).is_some());
        let mut sorted: Vec<([u32; 3], u32)> = self
            .triangles
            .par_iter()
            .enumerate()
            .map(|(f, t)| {
                let mut k = *t;
                k.sort_unstable();
                (k, f as u32)
            })
            .collect();
        sorted.par_sort_unstable();
        let first_duplicate =
            sorted.par_windows(2).filter(|w| w[0].0 == w[1].0).map(|w| w[1].1 as usize).min();
        drop(sorted);
        match (first_bad, first_duplicate) {
            (Some(f), d) if d.is_none_or(|d| f <= d) => {
                return Err(bad(f).unwrap_or(MeshError::DegenerateTriangle(f)));
            }
            (_, Some(d)) => return Err(MeshError::DuplicateTriangle(d)),
            _ => {}
        }
        let mut used = vec![false; n];
        for t in &self.triangles {
            for v in t {
                used[*v as usize] = true;
            }
        }
        if let Some(v) = used.par_iter().position_first(|u| !u) {
            return Err(MeshError::UnusedVertex(v));
        }
        drop(used);
        // Per undirected edge, in the order of its key: its faces and whether each goes along it
        // from low to high.
        let mut sides: Vec<(u64, u32, bool)> = self
            .triangles
            .par_iter()
            .enumerate()
            .flat_map_iter(|(f, &[a, b, c])| {
                [(a, b), (b, c), (c, a)].map(|(x, y)| {
                    let (lo, hi) = edge_key(x, y);
                    (u64::from(lo) << 32 | u64::from(hi), f as u32, x < y)
                })
            })
            .collect();
        sides.par_sort_unstable_by_key(|s| s.0);
        let mut parts = Dsu::new(self.triangles.len());
        let mut boundary_edges = 0;
        for run in sides.chunk_by(|a, b| a.0 == b.0) {
            let ids = || (self.ids[(run[0].0 >> 32) as usize], self.ids[(run[0].0 & 0xffff_ffff) as usize]);
            match run {
                [_] => boundary_edges += 1,
                [(_, f, d), (_, g, e)] => {
                    if d == e {
                        let (a, b) = ids();
                        return Err(MeshError::InconsistentWinding(a, b));
                    }
                    parts.join(*f, *g);
                }
                _ => {
                    let (a, b) = ids();
                    return Err(MeshError::NonManifoldEdge(a, b));
                }
            }
        }
        drop(sides);
        // Parts numbered in the order of their first triangle: the root of a set is its smallest
        // member.
        let mut number = vec![u32::MAX; self.triangles.len()];
        let mut part_of_face = Vec::with_capacity(self.triangles.len());
        let mut count = 0u32;
        for f in 0..self.triangles.len() as u32 {
            let root = parts.find(f) as usize;
            if number[root] == u32::MAX {
                number[root] = count;
                count += 1;
            }
            part_of_face.push(number[root]);
        }
        let fan_vertices = fan_vertices(n, &self.triangles);
        Ok(Topology { part_of_face, parts: count, fan_vertices, boundary_edges })
    }
}

/// For each vertex: whether its triangles form more than one fan (fans joined through the edges
/// at the vertex that two of its triangles share).
fn fan_vertices(n: usize, triangles: &[[u32; 3]]) -> Vec<bool> {
    // The triangles at each vertex, in ascending order.
    let mut start = vec![0u32; n + 1];
    for v in triangles.iter().flatten() {
        start[*v as usize + 1] += 1;
    }
    for v in 0..n {
        start[v + 1] += start[v];
    }
    let mut next = start.clone();
    let mut around = vec![0u32; 3 * triangles.len()];
    for (f, t) in triangles.iter().enumerate() {
        for v in t {
            around[next[*v as usize] as usize] = f as u32;
            next[*v as usize] += 1;
        }
    }
    drop(next);
    (0..n)
        .into_par_iter()
        .map_init(Vec::new, |sides: &mut Vec<(u32, u32)>, v| {
            let faces = &around[start[v] as usize..start[v + 1] as usize];
            // The other two vertices of each triangle at v; faces sharing one are in one fan.
            sides.clear();
            for (i, &f) in faces.iter().enumerate() {
                sides.extend(
                    triangles[f as usize].iter().filter(|w| **w as usize != v).map(|w| (*w, i as u32)),
                );
            }
            sides.sort_unstable();
            let mut dsu = Dsu::new(faces.len());
            let mut fans = faces.len();
            for w in sides.windows(2).filter(|w| w[0].0 == w[1].0) {
                if dsu.find(w[0].1) != dsu.find(w[1].1) {
                    dsu.join(w[0].1, w[1].1);
                    fans -= 1;
                }
            }
            fans > 1
        })
        .collect()
}
