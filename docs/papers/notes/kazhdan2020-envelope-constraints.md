# Kazhdan, Chuang, Rusinkiewicz, Hoppe, Poisson surface reconstruction with envelope constraints (Computer Graphics Forum / SGP 2020)

- **DOI:** 10.1111/cgf.14077 · **Link:** https://doi.org/10.1111/cgf.14077 · **Open copy:** https://www.cs.jhu.edu/~misha/MyPapers/SGP20.pdf
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.11 (the closing solve of the closed surface by extrapolation: seen-through space as a hard limit; "Unknown is not empty", "Work-volume boundary", option B), `plans/settings.md` C8 row "Interpolation: off, on, extrapolate", bead pxc-b2q · **Reference facts:** DP-059 (the reference's two trim modes, as the note on screened Poisson states them)
- **Reference code:** the authors' reconstruction code is MIT; nobody works from its source (D7)

## What it does

Poisson reconstruction closes the surface where data are missing, and where it closes it is decided only by smoothness: the fill often bulges outward into space that the scanner saw to be empty. This paper gives the solver that knowledge. An envelope, a closed surface that is known to contain the object (for example the visual hull, or the hull implied by the depth maps: space in front of every measured depth is empty), is rasterised into the octree, and the indicator function is forced to be zero ("outside") everywhere beyond the envelope. The fill then stays inside the envelope, and missing regions are closed in a plausible place.

## Method

1. Inputs: oriented points, and an envelope mesh that encloses the space where the surface may lie.
2. Build the adaptive octree as in screened Poisson reconstruction (`kazhdan2013-screened-poisson`).
3. Rasterise the envelope into the tree and flood-fill from outside to mark the leaf nodes that lie outside the envelope.
4. Restrict the function space: basis functions whose support reaches the outside nodes are removed, so the indicator vanishes there by construction (a Dirichlet condition on a general boundary, where earlier versions could only put conditions on the bounding box).
5. Solve the screened Poisson system on the restricted space with the same multigrid solver; extract the iso-surface.
6. Envelopes from depth: for RGB-D or depth-map input, the "depth hull" is the union of the space behind the depth maps; its complement is seen-empty space.

## What we take

For the design of pxc-b2q:

- **Extrapolation needs a hard free-space constraint, and this is how one is imposed on an octree solve.** The plan's rule "Unknown is not empty" has a counterpart that the closed-surface function depends on: "seen empty is empty". Every depth map gives free-space rays; cells crossed by enough rays are outside. Fixing u to "outside" in those cells (removing them from the unknowns) lets the regulariser extrapolate only through space nobody saw through. This is the same construction as the paper's, with u a signed distance instead of an indicator.
- **The paper names the difficulty for signed distance.** For an indicator, "outside" is the value zero and a Dirichlet constraint is exact. For a signed distance the correct outside value depends on the distance to the yet unknown surface, so a fixed value is wrong; the paper notes that inequality constraints would be the principled form. For method D that is natural: its solver is a primal-dual scheme, and a one-sided constraint (u ≥ a small positive bound in seen-empty cells) is a projection step. That is our improvement on the paper's remark, and the design should state it as an inequality, not as a fixed value.
- **Two published behaviours, one setting.** Trimming by sample density (surface only where data are) and closing everywhere inside a box are the two modes the plan's C8 row inherits from the reference's choice. With the envelope constraint and a limit on the distance from observed surface (see the note on Davis et al.) they become the two ends of one range.
- **Envelope from our products.** The work volume (C4) bounds the solve; the depth hull comes from the C5 maps at fusion time, as a per-cell free-space count that C6/C8 already accumulate for the see-through votes.

## Pitfalls

- A wrong envelope removes true surface: free-space evidence from wrong depths (a mismatch that places a far depth where the surface is near) carves holes. Require agreement of several rays, robustly, before a cell counts as seen empty.
- Depth hulls are conservative only if depth maps are complete; a missing depth gives no evidence (unknown), not emptiness.
- Thin structures narrower than a cell are carved away by rays on both sides; the constraint must be at the resolution of the data, not coarser.

_Written from the open copy (sections 1 to 4)._
