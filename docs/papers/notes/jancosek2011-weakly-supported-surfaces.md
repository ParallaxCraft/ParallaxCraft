# Jancosek, Pajdla, Multi-view reconstruction preserving weakly-supported surfaces (CVPR 2011)

- **DOI:** 10.1109/CVPR.2011.5995693 · **Link:** https://doi.org/10.1109/CVPR.2011.5995693 · **Open copy:** none
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option C) · **Reference facts:** DP-055, DP-057 (the reference app's hidden switch for this family)
- **Reference code:** The authors' tool (CMPMVS) is source-available under terms not checked here; OpenMVS reimplements the family under AGPL-3.0. Paper only.

## What it does

Surface extraction from a dense point cloud with camera visibility, as in Labatut et al. 2009 (Delaunay tetrahedra and an s-t graph cut that labels each tetrahedron inside or outside), with a change to the graph weights that keeps surfaces which few points support, such as thin or low-texture parts that Labatut's method tends to cut away.

## Method (outline; weights not restated)

1. Build the Delaunay tetrahedralisation of the points; add extra points for regions that are visible only weakly.
2. Build the graph: tetrahedra are nodes, shared facets are edges; visibility weights come from lines of sight from camera centres through points.
3. Add the paper's change: raise the weights towards the sink for tetrahedra in space that no ray has crossed but that a visual-hull style argument says is probably occupied, so that weakly-supported surfaces survive the cut. The exact formulae and parameters are in the paper.
4. Solve the min-cut and take the label boundary as the surface; then smooth and filter.

The journal extension (PubMed Central, PMC4897344, 2014) is open access and is the better source for the details; it was not read for this note.

## What we take

Option C of the fusion table (dense plan, §5.11): a high-quality mode for later (M11), chosen by trial. The reference app keeps this family only behind a hidden switch, and on one synthetic scene it was no more accurate than its default and gave 18 times the faces (DP-055, DP-057).

## Pitfalls

Needs a robust 3D Delaunay triangulation and a max-flow solver in pure Rust, both large. The method needs camera-to-point visibility lists for every point.
