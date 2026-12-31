//! The hiding geometry of the colour pass: the faces of the bound surface and its border fins,
//! in one index of the shared visibility operation ([`parallaxcraft_visibility`], dense §5.13
//! "Surface visibility for colour products"; its ray tests, self-hit rule, and tolerance are
//! used as they are).
//!
//! **Border fins.** A cell gives surface only when its eight corners are known
//! (`parallaxcraft-surface`), and a voxel with no sample stays unknown (dense §5.11), so an
//! open border of the surface can stop up to a cell short of the measured surface: at a depth
//! edge the near surface ends inside its true outline, and a ray through the gap would see the
//! far surface where the photo shows the near one, so the near surface's colour would enter the
//! far surface's footprint (§5.13: "at a silhouette or a depth edge the samples of the occluder
//! never enter it"). Each open edge (an edge of one face) therefore carries a fin: the edge
//! moved by the border width in the plane of its face, away from the face, as two triangles.
//! Fins only hide: they come after the surface's faces in the index, a footprint sample that
//! meets a fin first is not on the target surface, and no colour is taken from a fin. The fins
//! are made from the bound surface alone, so the index still names one surface.

use nalgebra::Vector3;
use parallaxcraft_visibility::{IndexError, SurfaceIndex};
use rayon::prelude::*;

/// The index of a surface with its border fins.
#[derive(Clone, Debug)]
pub struct HidingIndex {
    index: SurfaceIndex,
    /// The surface's own vertices; the corners of the fins come after them.
    vertices: usize,
    /// The surface's own faces; face numbers from here on are fins.
    faces: usize,
}

/// The faces of a surface per range of the vertices whose edges [`fins`] lists at once: 75 MB of
/// edges, where those of a whole surface took more than the surface.
const EDGE_FACES: usize = 1 << 21;

/// The fins of the open edges (module text): the outer corners, numbered from
/// `positions.len()`, and the triangles. The edges are taken in order, those whose lower vertex
/// is in one of `ranges` equal ranges of the vertices at a time.
pub(crate) fn fins(
    positions: &[Vector3<f64>],
    faces: &[[u32; 3]],
    border: f64,
    ranges: usize,
) -> (Vec<Vector3<f64>>, Vec<[u32; 3]>) {
    let (mut corners, mut triangles) = (Vec::new(), Vec::new());
    if border <= 0.0 {
        return (corners, triangles);
    }
    let at = |i: u32| positions.get(i as usize).copied();
    let step = positions.len().div_ceil(ranges.max(1)).max(1);
    // An edge: its lower and its higher vertex, and the face.
    let mut edges: Vec<(u32, u32, u32)> = Vec::new();
    for first in (0..positions.len()).step_by(step) {
        let lower = first..first + step;
        edges.clear();
        edges.par_extend(faces.par_iter().enumerate().flat_map_iter(|(f, t)| {
            let lower = lower.clone();
            (0..3).filter_map(move |j| {
                let (a, b) = (t[j], t[(j + 1) % 3]);
                lower.contains(&(a.min(b) as usize)).then_some((a.min(b), a.max(b), f as u32))
            })
        }));
        edges.par_sort_unstable();
        for run in edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            // An edge of one face.
            let [(a, b, f)] = *run else { continue };
            let Some(&c) = faces[f as usize].iter().find(|v| **v != a && **v != b) else { continue };
            let (Some(pa), Some(pb), Some(pc)) = (at(a), at(b), at(c)) else { continue };
            let e = pb - pa;
            let len2 = e.norm_squared();
            let towards = (pc - pa) - e * ((pc - pa).dot(&e) / len2);
            let n = towards.norm();
            if !(len2 > 0.0 && n > 0.0) {
                continue;
            }
            let w = -towards * (border / n);
            let k = (positions.len() + corners.len()) as u32;
            corners.extend([pa + w, pb + w]);
            triangles.extend([[a, b, k + 1], [a, k + 1, k]]);
        }
    }
    (corners, triangles)
}

impl HidingIndex {
    /// The index of a surface with fins of width `border` (none at 0) at its open edges.
    pub fn new(positions: &[[f64; 3]], faces: &[[u32; 3]], border: f64) -> Result<Self, IndexError> {
        let positions = positions.iter().map(|p| Vector3::from(*p)).collect();
        Self::of(positions, faces.to_vec(), border, SurfaceIndex::of)
    }

    /// As [`HidingIndex::new`], of a surface it takes over, so the index holds the only copy of it
    /// ([`HidingIndex::surface`]). `index` makes the index over the vertices and triangles of the
    /// faces and the fins: a reader that keeps the tree of the index in its scratch cache gives it
    /// back here.
    pub fn of(
        mut positions: Vec<Vector3<f64>>,
        mut faces: Vec<[u32; 3]>,
        border: f64,
        index: impl FnOnce(Vec<Vector3<f64>>, Vec<[u32; 3]>) -> Result<SurfaceIndex, IndexError>,
    ) -> Result<Self, IndexError> {
        let own = (positions.len(), faces.len());
        let (corners, triangles) = fins(&positions, &faces, border, faces.len().div_ceil(EDGE_FACES));
        positions.reserve_exact(corners.len());
        positions.extend(corners);
        faces.reserve_exact(triangles.len());
        faces.extend(triangles);
        Ok(Self { index: index(positions, faces)?, vertices: own.0, faces: own.1 })
    }

    /// The index of the shared visibility operation over the faces and the fins.
    pub fn index(&self) -> &SurfaceIndex {
        &self.index
    }

    /// The vertices and the faces of the surface itself, without the fins.
    pub fn surface(&self) -> (&[Vector3<f64>], &[[u32; 3]]) {
        (&self.index.vertices()[..self.vertices], &self.index.triangles()[..self.faces])
    }

    /// Whether a face number of the index is a fin.
    pub fn is_fin(&self, face: u32) -> bool {
        face as usize >= self.faces
    }

    /// The number of the first fin: every face number from it on is a fin.
    pub fn first_fin(&self) -> u32 {
        u32::try_from(self.faces).unwrap_or(u32::MAX)
    }
}
