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
    /// The surface's own faces; face numbers from here on are fins.
    faces: usize,
}

/// The fins of the open edges (module text): the outer corners, numbered from
/// `positions.len()`, and the triangles.
fn fins(positions: &[[f64; 3]], faces: &[[u32; 3]], border: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let (mut corners, mut triangles) = (Vec::new(), Vec::new());
    if border <= 0.0 {
        return (corners, triangles);
    }
    let mut edges: Vec<((u32, u32), usize)> = faces
        .par_iter()
        .enumerate()
        .flat_map_iter(|(f, t)| {
            (0..3).map(move |j| {
                let (a, b) = (t[j], t[(j + 1) % 3]);
                ((a.min(b), a.max(b)), f)
            })
        })
        .collect();
    edges.par_sort_unstable();
    let at = |i: u32| positions.get(i as usize).map(|p| Vector3::from(*p));
    for run in edges.chunk_by(|x, y| x.0 == y.0) {
        // An edge of one face.
        let [((a, b), f)] = *run else { continue };
        let Some(&c) = faces[f].iter().find(|v| **v != a && **v != b) else { continue };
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
        let (qa, qb) = (pa + w, pb + w);
        corners.extend([[qa.x, qa.y, qa.z], [qb.x, qb.y, qb.z]]);
        triangles.extend([[a, b, k + 1], [a, k + 1, k]]);
    }
    (corners, triangles)
}

impl HidingIndex {
    /// The index of a surface with fins of width `border` (none at 0) at its open edges.
    pub fn new(positions: &[[f64; 3]], faces: &[[u32; 3]], border: f64) -> Result<Self, IndexError> {
        Self::new_with(positions, faces, border, SurfaceIndex::new)
    }

    /// As [`HidingIndex::new`], with the index over the faces and fins made by `index` (from
    /// the positions and triangles of the faces and the fins): a reader that keeps the tree of
    /// the index in its scratch cache gives it back here.
    pub fn new_with(
        positions: &[[f64; 3]],
        faces: &[[u32; 3]],
        border: f64,
        index: impl FnOnce(&[[f64; 3]], &[[u32; 3]]) -> Result<SurfaceIndex, IndexError>,
    ) -> Result<Self, IndexError> {
        let (corners, triangles) = fins(positions, faces, border);
        let all: Vec<[f64; 3]> = positions.iter().copied().chain(corners).collect();
        let tris: Vec<[u32; 3]> = faces.iter().copied().chain(triangles).collect();
        Ok(Self { index: index(&all, &tris)?, faces: faces.len() })
    }

    /// The index of the shared visibility operation over the faces and the fins.
    pub fn index(&self) -> &SurfaceIndex {
        &self.index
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
