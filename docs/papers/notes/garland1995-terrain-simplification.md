# Garland, Heckbert, Fast polygonal approximation of terrains and height fields (Technical report CMU-CS-95-181, Carnegie Mellon University 1995)

- **DOI:** none · **Link:** https://www.cs.cmu.edu/~garland/scape/ · **Open copy:** https://www.cs.cmu.edu/~garland/scape/scape.pdf
- **Areas:** mesh, dense · **Used by:** `plans/fv/dense.md` §5.11 (height-field mode; later: a simplified triangulation by greedy insertion) · **Reference facts:** DP-060 (the reference's height field ends in greedy point insertion into a triangulation, inferred to follow this report)
- **Reference code:** the authors' Scape program; licence not checked; not read.

## What it does

Builds a triangulated approximation of a height field (a grid of heights) with few triangles and a bounded vertical error, by greedy insertion into a Delaunay triangulation: start coarse, repeatedly add the sample that is worst approximated.

## Method

1. Start with two triangles covering the grid's corners.
2. For every triangle, scan-convert the grid points inside it, find the one with the largest vertical error against the triangle plane, and record it as the triangle's candidate.
3. Keep the candidates in a priority queue by error. Take the worst; insert its point into the triangulation (a Delaunay insertion, with edge flips); update the candidates of the changed triangles.
4. Stop when the largest error is below a tolerance or the number of points or triangles reaches a target.

Cost: about O(n log n) for n grid points with a good implementation, since each point is rescanned only when its triangle changes.

## What we take

The simplified triangulation of the height-field mode: 2D Delaunay (the `spade` crate) with greedy insertion to a height tolerance or a face target, with a rule that keeps it from bridging large gaps. Later; not in R1.

## Pitfalls

Vertical error only; it is blind to steep slopes in the horizontal sense. Gaps (no data) must be masked or the insertion bridges them. The report number "CMU-CS-95-181" is as given in the plan; the document's own front page shows only the date (19 September 1995).
