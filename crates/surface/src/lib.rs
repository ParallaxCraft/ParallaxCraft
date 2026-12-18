#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The surface of MVP-C8 (plans/fv/dense.md §5.11 options A and D, "FV and R1 details for option A";
//! plans/fv/platform.md §3.3): extraction of candidate patches from the signed distance volume
//! of `parallaxcraft-fusion` ([`parallaxcraft_fusion::volume`]), clipping at the work volume,
//! the support of each patch, the selection by the confidence threshold, and the topology
//! check. No file, artifact, or network access: the task adapter in `parallaxcraft-pipeline`
//! reads and writes the artifacts.
//!
//! # Method
//!
//! **Extraction** ([`extract`]). A cell (named by its lowest voxel) gives surface only when all
//! eight corners are known; an unknown or ambiguous corner is never treated as empty. The
//! zero set is traced face by face: each of the six faces decides alone from its four values
//! (zero counts as positive), so the two cells of a face always agree and the surface has no
//! cracks. On a face with four crossings the asymptotic decider joins the positive corners when
//! the product of their values is at least the product of the negative ones (exact products of
//! the stored values). The segments of the faces join into loops; each loop is one candidate
//! patch. A crossing has the identity of its lattice edge (lower voxel and axis) and lies on
//! the edge by linear interpolation; a crossing at a corner with the value exactly zero takes
//! the identity of that corner. A loop of three vertices is one triangle, of four two
//! triangles along the shorter diagonal, longer loops a fan from their first vertex; repeated
//! vertices and triangles of zero area are removed. The triangles face towards positive
//! distance, the side the cameras saw. No vertex inside a cell is made.
//!
//! **Work volume.** Extraction works in lattice coordinates, where the work volume (the
//! oriented box in the component frame) is `[0, L]` on each axis. A triangle that crosses a
//! face of the volume is clipped before support is counted; the cut on a mesh edge is computed
//! on the original edge in the order of its vertex identities and has the identity of that
//! edge and its end, so the cells and tiles on both sides make the same vertex; a cut at an
//! end keeps that vertex; a vertex where an edge or corner of the volume pierces a triangle
//! belongs to that triangle. The winding is kept; no cap is made.
//!
//! **Support** ([`support`]). Per physical image, with the geometric evidence test of the
//! depth stage at the voxel size; the rule "at least [`support::MIN_SUPPORT`] supporting
//! images and more supporting than contradicting" keeps a patch as a candidate. The counts are
//! stored with each candidate patch, before saturation; they do not depend on the threshold.
//!
//! **T-SURF-0 phase 1** (M4-08; the tests of `src/trial.rs`, the manifest
//! `tests/fixtures/t-surf-0.toml`). On exact analytic depth: an oblique plane comes out on the
//! plane (within 10⁻⁴ voxel) and complete inside the grazing limit at every lattice offset; a
//! box on a floor has every vertex within 2 voxels of the truth and 0.90 to 0.92 of what two
//! cameras see covered; a wall seen from both sides keeps both sides from 5 voxels thick and
//! gives no false sheet when thinner; a ledge 4 voxels above a floor is not bridged (3 before the
//! robust value of disagreeing voxels, pxc-qojm). The support
//! rule with 2 and with 3 images gave the same surfaces (the box is seen by 10 cameras, every
//! patch kept had at least 5).
//!
//! **T-SURF-0 phase 2** (M5-06, pxc-romm, 2026-12-18; the trial `t_surf_0_phase2` of
//! `parallaxcraft-eval`, the manifest's `[phase2.*]` tables). The same scenes rendered as photos,
//! through our depth stage with its defaults (and with exact depth through the same filter), meshed
//! by the default method D and judged by an evaluator that never calls this crate. A wall keeps
//! both sides from 4 target voxels (1.5 footprints each) at every orientation and lattice offset.
//! Method D bridges the ledge at every gap tried, 2.5 to 8 voxels: a sheet hangs from the ledge's
//! depth edge to the floor, mostly in space that two or more cameras see through (pxc-6lm2). On
//! the box, D's finest cell is 1.2 target voxels. Option A's support rule was not compared again:
//! the trial judges the product's method.
//!
//! **Selection and topology** ([`select`]). The threshold (1 to 255, inclusive) keeps the
//! candidate patches whose support reaches it. The kept faces are checked: an edge has at most
//! two faces, the two faces of an edge use it in opposite directions, and no triangle is there
//! twice. The patches at a failing edge or triangle are removed (all of them: the check does not
//! choose), with their count and area in the topology summary; removing faces cannot make a new
//! failing edge, so one pass is enough. A vertex carries the smallest support of the kept
//! patches that hold it.
//!
//! **Tiles.** One integration task owns the voxels of a tile; one extraction task owns its
//! cells and reads the voxels of the adjacent tiles above it from their owners. A crossing on a
//! tile border is computed by both tiles from the same committed voxel values with the same
//! formula, so its position is the same bit for bit; the join ([`select::join`]) refuses two
//! positions for one identity instead of welding near vertices.
//!
//! **Method D** ([`octree`]; dense §5.11 option D, the step setting `method = "d"`): histogram
//! fusion of the depth maps with free space on an adaptive octree, a TGV-L1 solve coarse to fine,
//! dual marching cubes and trimming. It gives the same candidate patches (one per loop of a dual
//! cell), so the selection, the topology check and the colours are shared. T-SURF-1 (the tests of
//! `src/trial.rs`, pxc-b7i0) compares it with option A.
//!
//! The method is written from the plan and the papers (D7, D10): Lorensen and Cline 1987
//! (marching cubes), Nielson and Hamann 1991 (the asymptotic decider), Sutherland and Hodgman
//! 1974 (polygon clipping), Liang and Barsky 1984 (line clipping).

use std::collections::BTreeMap;

pub mod extract;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod height;
pub mod octree;
pub mod pieces;
pub mod select;
pub mod support;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod trial;

/// The id and version of the extraction, clipping, and support kernel: raise it when what it
/// computes, or its checks, change.
pub const EXTRACT_KERNEL: &str = "surface.cpu_extract/1";

/// The work stopped on a cancel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

/// The computation inputs of extraction and support in canonical text.
pub fn canonical() -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    m.insert("surface.kernel".into(), EXTRACT_KERNEL.into());
    m.insert("surface.min_support".into(), support::MIN_SUPPORT.to_string());
    m.insert("surface.evidence_radius".into(), "1".into());
    m
}

/// A surface input that the kernel cannot use.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SurfaceError {
    #[error("the surface cannot use its input: {0}")]
    Input(String),
    #[error("cancelled")]
    Cancelled,
}

impl From<Cancelled> for SurfaceError {
    fn from(_: Cancelled) -> Self {
        SurfaceError::Cancelled
    }
}
