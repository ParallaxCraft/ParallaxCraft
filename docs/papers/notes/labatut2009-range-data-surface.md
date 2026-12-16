# Labatut, Pons, Keriven, Robust and efficient surface reconstruction from range data (Computer Graphics Forum 2009)

- **DOI:** 10.1111/j.1467-8659.2009.01530.x · **Link:** https://doi.org/10.1111/j.1467-8659.2009.01530.x · **Open copy:** none
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option C) · **Reference facts:** DP-055, DP-057 (context)
- **Reference code:** Authors' code not known to be released; a reimplementation (OpenMVS) is AGPL-3.0. Paper only.

## What it does

Reconstructs a surface from points with the camera or scanner position known for each point. It builds the Delaunay tetrahedralisation of the points and labels each tetrahedron inside or outside by a minimum s-t graph cut, with weights from visibility (a line from the sensor to each point must cross only empty space) and a term that favours a smooth, well-shaped surface; the surface is the set of facets between the two labels.

## Method (outline; weights not restated)

1. Delaunay tetrahedralisation of the points, optionally after merging points that are close together.
2. For each sensor-to-point line, find the tetrahedra it crosses; raise the weight of the facets crossed (so the cut avoids them) and the weight towards the "outside" for the tetrahedron just before the point and towards "inside" for the one just behind it.
3. Add a surface-quality weight on facets from the angle between neighbouring tetrahedra's circumspheres, which penalises ragged surfaces.
4. Solve the min-cut; extract the label boundary; clean small components.

## What we take

Option C of the fusion table (dense plan §5.11): Delaunay with graph cut and visibility. The reference app keeps this family only behind a hidden switch, with no accuracy gain on its test scene (DP-055, DP-057). Jancosek and Pajdla 2011 build on it. Not in R1.

## Pitfalls

Needs robust 3D Delaunay and a max-flow solver (Boykov and Kolmogorov 2004, paper only); weights and constants are in the paper and were not read for this note.
