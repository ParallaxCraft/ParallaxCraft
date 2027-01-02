#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Surface processing on plain arrays (plans/fv/dense.md §5.12; plans/fv/platform.md §3.3, row
//! `parallaxcraft-meshproc`). Layer 2: no file or network access, no clock, no random numbers.
//! The first method is decimation to a face budget (MVP-C9, D12.1); M5-04 adds the detail
//! reduction, tile passes, and the small-part step with the same collapse code.
//!
//! # Decimation to a face budget
//!
//! [`decimate`] reduces a valid surface ([`Mesh::check`]) to at most a face budget in **one
//! ordered pass** over the whole surface of one component, on the CPU:
//!
//! - **Quadrics** (Garland and Heckbert 1997): each vertex starts with the sum of the planes of
//!   its triangles, each weighted by the triangle's area, and an area weight (a third of the
//!   area of each triangle at the vertex). An open boundary edge adds the plane through the
//!   edge perpendicular to its triangle, with the weight [`BORDER_WEIGHT`] times the squared
//!   edge length (a cost term only). A collapse adds the quadrics and the area weights of its
//!   ends: the error is always measured against the source surface, never fresh quadrics.
//! - **Placement:** the position of least error. When that system is singular or
//!   ill-conditioned (the eigenvalue ratio [`ILL_CONDITIONED_RATIO`]; a flat region), the
//!   candidates are the two ends and the midpoint, the first of least cost in that order.
//!   **Open boundaries are hard constraints:** an interior edge whose two ends are on a
//!   boundary is never collapsed; an interior edge with one boundary end collapses to that
//!   end; a boundary edge collapses to the point of least error on the edge (Lindstrom 2000
//!   for the boundary planes).
//! - **Order:** the candidate queue is ordered by the raw quadric cost, then by the stable ids
//!   of the edge ends (smaller pair first): a fixed total order (D24). A queue entry is placed
//!   again when it is taken; a stale entry goes back with its current cost.
//! - **Checks on the current surface, before each collapse:** an end that is a fan vertex
//!   (separate fans meet there) is locked; the link condition with a virtual vertex joined to
//!   the boundary (Dey, Edelsbrunner, Guha and Nekhayev 1999), which refuses a non-manifold
//!   edge, two boundary arcs joined, a boundary loop removed, or a part split; the last face of
//!   a connected part is never removed; the new vertex stays in the work volume (the volume
//!   itself, [`ConvexVolume`]; containment of the vertices is containment of the triangles in
//!   a convex volume); no changed triangle turns over ([`TURN_OVER_COS`]) or becomes
//!   degenerate ([`DEGENERATE_SHAPE`]); and no changed triangle intersects another changed
//!   triangle or any other triangle of the surface nearby ([`intersect`]: only a shared vertex
//!   or a shared edge itself is free; coplanar overlap and contact count), found through a
//!   grid index that always holds the current surface.
//! - **"None left":** a refused candidate is kept for a later scan. When the queue is empty and
//!   the budget is not reached, a new ordered scan of all remaining edges of the current
//!   surface starts, as long as the scan before applied a collapse. A scan that applies none
//!   proves that no permitted collapse is left: then the end is [`Outcome::BudgetNotReached`]
//!   with the achieved count. No part is ever removed to meet a budget.
//! - **Carried support:** the new vertex takes the minimum support count of the merged
//!   vertices. A face carries the minimum of its vertices (the reader computes it). The value
//!   is carried from the source surface, never a measurement at the new position.
//! - **Id rule:** the new vertex keeps the stable id of the end it sits at, else the smaller id
//!   of the two ends. Ids stay unique.
//! - **Output checks:** the topology of [`Mesh::check`], the budget, the work volume, and the
//!   same number of parts.
//!
//! # Speed (pxc-t3q), with the same result
//!
//! The pass is one ordered sequence and stays on one core; the speed work keeps every
//! collapse, refusal and byte (checked by a hash of the output on the `phone-28` surface and on
//! a 193k-face terrain):
//!
//! - The queue is our own binary heap of 32-byte keys (the cost and the ids) with the entries
//!   beside it, so each step moves a key and not the whole entry. Its moves are fixed in
//!   `queue.rs`: which of two equal keys comes out first no longer depends on the toolchain's
//!   heap (D24).
//! - A queue entry keeps its placement with a version of each end. A collapse gives its
//!   surviving vertex and all of that vertex's neighbours a new version (everything a placement
//!   reads: positions, quadrics, ids, the faces at a vertex and their boundary status). An
//!   entry whose ends have their old versions is not placed again when it is taken.
//! - The neighbour and boundary queries use sorted lists on the stack or in reused buffers,
//!   not ordered maps and sets; the edge-face counts allocate nothing; the intersection test
//!   uses arrays and no vectors.
//! - The intersection candidates of the grid are cut by their boxes first: two triangles whose
//!   boxes are apart by more than the contact tolerance have no common point and no contact,
//!   so the rule says "no intersection" without the exact test (the grid's cells make the same
//!   cut more coarsely). The grid hashes its cells with a fast word hash, not the standard
//!   hasher built against hostile keys.
//! - The placement asks the eigenvalues only whether the system is well conditioned. Cheap
//!   bounds answer that first when they can with a wide margin (`det/t³` from below, a
//!   Rayleigh quotient across the dominant normal from above, a factor of 4 on each side of
//!   [`ILL_CONDITIONED_RATIO`]); the eigenvalues are computed only near the threshold. A
//!   property test checks that the bounds never decide against the eigenvalues.
//!
//! Measured on one core, release, best of three, on the `phone-28` surface at depth 1/8 (40,931
//! faces to a budget of 4,093): 1.12 s before, 0.72 s after; on a 193k-face terrain to a tenth:
//! 7.55 s before, 4.76 s after. What is left is the work of the method itself, in about equal
//! parts: the placements, the queue (about 13 pops per collapse, most of them stale entries),
//! and the intersection checks.
//!
//! # The method `parallel` (pxc-vrp)
//!
//! [`decimate_parallel`] keeps every rule above and changes only the order: rounds of
//! collapses whose keys are the smallest at every vertex of the closed rings of both ends, from
//! the cheapest [`ROUND_SHARE`] of the candidates, checked on the threads of the current rayon
//! pool and applied in key order ([`parallel`] has the round and what it changes from the
//! paper). It shares the ordered pass's state, placement, checks, collapse and output checks
//! (`decimate.rs`), and gives the same bytes for any number of threads. On one thread it is
//! about as fast as the ordered pass (0.81–0.87 s against 0.67–0.70 s on the surface above;
//! 4.8–6.1 s against 5.5–6.4 s on the terrain), with three quarters of its time in parallel
//! sections; its quadric error is within 2 % (plans/speed.md S4, "C9 decimation").
//!
//! # The method `tiled` (pxc-f5tv, pxc-4owg, pxc-24vl)
//!
//! [`decimate_tiled`] keeps every rule above and the plan's order of work for a face budget
//! (plans/fv/dense.md §5.12 "Decimation to a face budget"): tile passes, each tile with a share
//! of the budget, then the rest to the budget in bounded blocks. The tiles are those of the
//! detail reduction below, in parallel; a tile makes the permitted collapses under a cost limit
//! that each pass takes from the costs of the whole current surface, so its share follows the
//! cost as the ordered pass's order does. The tiles leave a tenth of the budget more faces, or a
//! tenth of the faces over it when those are fewer ([`TILE_SLACK`]). Quota rounds take that
//! reserve: the surface cut again each round, each tile given a share of the faces still over in
//! proportion to the globally cheapest edges it holds, collapsing in its own cost order to its
//! share, and what they leave open shared out again on the same cut. Only when no tile of three cuts
//! can collapse anything do the ordered scans of the whole surface run, the proof of "none left".
//! The same bytes for any number of threads. [`tiled`] has the passes and how the limits and the
//! shares are chosen. Measured (pxc-4owg, against the last pass over the whole surface, the same
//! input in one job on a loaded host): `gopro-415`'s 12.4 M faces to 10.0 M, the method's own
//! peak 1.83 GiB against 5.88, CPU time 131 s against 103, the same distances of the source to
//! the result (p99 0.042 mean edges, the largest 0.27); to a tenth 0.76 GiB against 1.57, CPU
//! 244 s against 221, p99 0.51 against 0.49. Since a quota round shares out what its tiles leave
//! open on its own cut, and the tile passes end sooner (pxc-24vl; both versions at the same time on
//! a loaded host): CPU 98 s against 178 to 10.0 M, 241 against 263 to a tenth, with the same peak
//! and p99 0.0423 against 0.0420, 0.501 against 0.508.
//!
//! # The detail reduction of a full surface (pxc-j5h6)
//!
//! [`reduce()`] makes the collapses of the ordered pass, with every rule above, as long as their
//! cost is within a tolerance: no face target. The full surface then has few faces where it is
//! flat and many where it bends, instead of the even density of marching cubes.
//!
//! - **Cost:** the quadric error over the source area of the quadric, each plane's distance
//!   relative to the local sample size at its triangle: the square of an RMS distance in sample
//!   sizes, so the tolerance has no unit. The border planes are scaled the same way. The local
//!   sample size is given per source vertex by the caller (C8: the edge of the cells the vertex
//!   was made from); a triangle takes the mean square of its corners. The queue is ordered by
//!   this cost.
//! - **Tiles:** the surface is cut into boxes of at most [`TILE_FACES`] faces, each an ordered
//!   pass of its own, in parallel. The faces not wholly inside a box stay as they are, with their
//!   vertices; a new vertex outside the box is refused. So the tiles of a pass change disjoint
//!   boxes of space, and no triangle can meet one that another tile makes. A part that reaches
//!   out of its tile keeps a fixed face there, so the count of its faces in the tile is enough
//!   to keep the last face of every part.
//! - **Passes:** three, with the planes between the tiles at other places ([`PASS_SPLITS`]): the
//!   rims of one pass are inside the tiles of the next, and the quadrics go along, so the error
//!   is always measured against the source surface. The later passes are also the second look at
//!   what a pass refused. They take the place of the plan's one pass over the joined borders.
//! - The result is the same for any number of threads: the tiles come from a total order of the
//!   faces, and each is one ordered pass.
//!
//! All the limits above are ours (D14.4): the plan gives no values. M5-04 tests them against
//! truth. The method is written from the papers named, not from another implementation (D7).

pub mod decimate;
pub mod detail;
pub mod display;
mod index;
pub mod intersect;
pub mod mesh;
pub mod parallel;
pub mod quadric;
mod queue;
pub mod tiled;
pub mod volume;

pub use decimate::{
    BORDER_WEIGHT, DEGENERATE_SHAPE, DecimateError, Decimated, Outcome, Refusal, Report, TURN_OVER_COS,
    decimate, decimate_locked,
};
pub use detail::{
    Carried, DetailReport, PASS_SPLITS, Region, TILE_FACES, VertexStates, reduce, reduce_carried,
    reduce_in_parts,
};
pub use mesh::{Mesh, MeshError, Topology};
pub use parallel::{ROUND_SHARE, decimate_parallel};
pub use quadric::ILL_CONDITIONED_RATIO;
pub use tiled::{TILE_SLACK, decimate_tiled, decimate_tiled_owned};
pub use volume::{ConvexVolume, VolumeError};

#[cfg(test)]
mod tests;
