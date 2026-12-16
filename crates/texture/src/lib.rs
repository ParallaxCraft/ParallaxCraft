#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The colours of a surface (plans/fv/platform.md §3.3; plans/fv/dense.md §5.13). This version
//! has what MVP-C8 needs: the hiding geometry of the colour pass ([`index`]: the surface and its
//! border fins in an index of the shared visibility operation, `parallaxcraft-visibility`, which
//! MVP-C10 made and C8 binds, so there is one implementation) and the vertex colours
//! ([`colour`]). The texture atlas (charts, packing, texel colours) comes later behind the same
//! interface.
//!
//! No file, artifact, or network access: the task adapter in `parallaxcraft-pipeline` reads the
//! surface and the photos and gives typed data.
//!
//! # The interface for C9 and C10
//!
//! The decimation (C9) and the orthomosaic (C10) see the surface through the C8 product and the
//! shared visibility operation, and through nothing else:
//!
//! - **Which surface.** Visibility is always tested against the one bound surface of the
//!   step (the product that the step reads), never against a mix of surfaces or the candidate
//!   patches: what the colours saw is what a reader sees. The surface product of C8
//!   (`parallaxcraft_pipeline::stages::c08_mesh::read_surface`) gives its geometry in the
//!   internal frame of its component with the resolution (voxel size), the vertex ids, and the
//!   faces, and names the cameras of its orientation (its `plan` payload): a step that tests
//!   visibility uses those cameras and refuses a camera of another orientation.
//! - **The index.** `parallaxcraft_visibility::SurfaceIndex` over the positions and faces of
//!   the checked surface (C10 builds it so); the colour pass adds the border fins
//!   ([`index::HidingIndex`], one voxel wide: an open border can stop a cell short of the
//!   measured surface, so without them a depth edge leaves a halo of the near surface's colour
//!   on the far one). The tree depends only on the surface and the width, so the same surface
//!   gives the same answers on every machine (D24).
//! - **The visibility rule.** A point of the surface is seen from a camera when it faces the
//!   camera within the facing limit, projects into the raster through the full lens model, and
//!   the shared operation finds it visible (only the target face and the faces that share a
//!   vertex with it are self-hits). C10 uses the same operation for the occluding geometry of
//!   an orthomosaic tile (as it landed, without the fins: [`index::HidingIndex`] is the way to
//!   add them); C9 does not re-test visibility, it keeps the vertex colours and the "not
//!   observed" marks of the vertices it keeps.
//! - **Indices.** Vertex ids are unique and stable in one surface: the lattice key of a lattice
//!   vertex, or a flag bit with a rank for a vertex that clipping made. Faces are three vertex
//!   indices facing the side the cameras saw. A decimated surface keeps the ids of the vertices
//!   it keeps; it does not keep lattice edge keys.

pub mod colour;
pub mod gpu;
pub mod index;
pub mod taps;

#[cfg(test)]
mod tests;
