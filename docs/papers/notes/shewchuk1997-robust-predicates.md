# Shewchuk, Adaptive precision floating-point arithmetic and fast robust geometric predicates (Discrete & Computational Geometry 1997)

- **DOI:** 10.1007/PL00009321 · **Link:** https://doi.org/10.1007/PL00009321 · **Open copy:** https://people.eecs.berkeley.edu/~jrs/papers/robustr.pdf (author's page)
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option C: Delaunay tetrahedra needs robust predicates) and the Delaunay triangulation of §5.11 · **Reference facts:** none
- **Reference code:** Shewchuk's `predicates.c`, placed in the public domain by its author. Rust ports exist (the `robust` crate). Not "Paper only".

## What it does

Gives exact signs for the geometric predicates that triangulation code depends on (orientation of points in 2D and 3D, in-circle and in-sphere tests) while keeping the speed of plain floating point in the usual case, by evaluating in stages of growing precision only when the quick estimate is not safe.

## Method

1. Evaluate the determinant in ordinary doubles together with a bound on its rounding error (a "filter"). If the magnitude exceeds the bound, the sign is certain and it is returned.
2. Otherwise compute with floating-point expansions: a number is an exact sum of non-overlapping doubles, built from exact two-sum and two-product operations; sums and products of expansions are exact.
3. Staged adaptive evaluation reuses the work of earlier stages and refines only the terms that can change the sign; the final stage is the exact value.

## What we take

Robust predicates for any Delaunay triangulation in the plan: the 2D triangulation of the height field uses the `spade` crate (which carries them), and a 3D Delaunay for the graph-cut surface option needs the 3D orientation and in-sphere predicates (§5.11, option C, not in R1). We use a crate port, not our own code, unless the licence check says otherwise.

## Pitfalls

- Needs IEEE double arithmetic in round-to-nearest with no extended-precision intermediates; fused multiply-add and compiler reordering of the error-free transformations break it, so build flags matter.
- Underflow and overflow at extreme coordinates are not covered by the bounds; scale input into a safe range.
