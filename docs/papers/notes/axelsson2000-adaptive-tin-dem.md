# Axelsson, DEM generation from laser scanner data using adaptive TIN models (Int. Arch. Photogrammetry and Remote Sensing XXXIII-B4, 2000)

- **DOI:** none · **Link:** https://www.isprs.org/proceedings/XXXIII/congress/part4/111_XXXIII-part4.pdf · **Open copy:** same URL (pages 110 to 117)
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.14 (ground classes, trial in M10) · **Reference facts:** DP-046
- **Reference code:** none known from the author; commercial implementations are closed.

## What it does

Ground filtering of an airborne laser scan by progressive densification of a triangulated irregular network (TIN). Start with a sparse set of points that are certainly ground, build a TIN, and add further points that are close to the TIN surface in both height and angle; repeat until nothing more is added. The remaining points are non-ground (buildings, vegetation).

## Method (our reading; the scanned pages have no text layer, so the constants below were not re-checked against the paper)

1. Seed points: divide the area into square cells larger than the largest object that is not ground (a building), and take the lowest point of each cell.
2. Build a Delaunay TIN of the seeds (with the cell corners or a bounding frame so that every point lies inside a triangle).
3. For each candidate point inside a triangle, compute its distance d to the triangle's plane and the angles between the plane and the lines from the point to the three triangle vertices.
4. Accept the point as ground when d is below an iteration distance and all three angles are below an iteration angle. Where a triangle is large (sparse data), the thresholds act on the points that are near a vertex; the paper discusses limits for steep terrain.
5. Insert accepted points into the TIN incrementally, and repeat from step 3 until a pass accepts no new points.
6. The paper's adaptive variant derives the iteration parameters from the data (statistics of the point heights in the area) instead of fixed values. The exact rule is not restated here; read the paper for it.

## What we take

DP-046 says the reference app uses a method of this family: lowest point per seed cell, an incremental triangulation in plan, passes that accept points by distance and angle, plus a mirror test, low-point and noise searches first and erosion last. Those extras are not in this paper. We keep a cloth simulation filter as the primary method (Zhang 2016) and this method as the trial option in M10 (`synthetic-aerial` truth set). Our result must be independent of thread count; the reference differs by up to 0.61 % of points with threads (DP-046).

## Pitfalls

- Results depend on the seed cell size relative to the largest building and on the angle limit in steep terrain; both must be inputs, not constants.
- Low outliers (below-ground noise) become seeds unless removed first; this is why DP-046 puts a low-point search before the densification.
- Incremental Delaunay in plan needs robust predicates for collinear and duplicate points.
