# Jancosek, Pajdla, Exploiting visibility information in surface reconstruction to preserve weakly supported surfaces (International Scholarly Research Notices 2014)

- **DOI:** 10.1155/2014/798595 · **Link:** https://doi.org/10.1155/2014/798595 · **Open copy:** none recorded (the article is open access at the publisher, which refuses automated downloads; get it by hand)
- **Areas:** mesh, dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (option C; "Support of a candidate patch", "Opposed observations"), beads pxc-hogd and pxc-b2q · **Reference facts:** none
- **Reference code:** an open-source pipeline implements the method; its licence was not checked here: **Paper only**

## What it does

The journal version of `jancosek2011-weakly-supported-surfaces`, with the method described in full. Surfaces that few points support (seen at grazing angles, far away, low in texture, or hidden behind better-sampled surfaces) are lost by reconstructions that need dense points. The paper keeps them by using what the cameras saw through: a place where strong free-space evidence ends, even with few points there, is evidence of a surface. It works on the Delaunay tetrahedra of the points and labels tetrahedra inside or outside by a minimum cut, as `labatut2009-range-data-surface` does, and changes the weights so that the end of well-supported free space attracts the surface.

## Method

1. Delaunay tetrahedralisation of the points, each with the cameras that see it.
2. Graph: one node per tetrahedron, edges across faces, source = outside, sink = inside.
3. For each camera-point ray: tetrahedra crossed before the point get evidence for outside (face weights along the ray), the tetrahedron just behind the point gets evidence for inside.
4. **Weak support.** Along each ray compare the accumulated free-space support just in front of a point with that just behind it. A large drop (strong free space that stops) marks a surface even where the point density is low; the tetrahedron behind receives an additional inside weight that grows with that drop.
5. Minimum cut; the surface is the set of faces between outside and inside tetrahedra.
6. Refinement and a scalable variant are discussed in the paper.

## What we take

Nothing adopted (the plan's surface is method D; option C is not built). Two ideas transfer to our volumetric fusion without the Delaunay machinery:

- **For pxc-hogd: support relative to free space.** Our cloud is cleaner than the reference's and covers half the surface. The lost half is weakly supported by definition (few agreeing views). This paper's test does not ask "how many views support this point" but "does well-observed free space end here": a point with two supporters at the end of a corridor that twenty rays saw to be empty is a surface with high confidence; the same two supporters in the middle of unobserved space are not. A vote rule that scales the needed support with the free-space evidence in front of the candidate is the per-region adaptive threshold the bead asks for, with a published rationale. It needs the per-cell free-space count that the see-through votes already use.
- **For pxc-b2q: the same jump locates extrapolated surface.** Where free space ends without any points (the far side of a seen-through gap), a closed surface must lie beyond that end. This bounds extrapolation from the outside, as the envelope of `kazhdan2020-envelope-constraints` does.

## Pitfalls

- The free-space jump also appears at the far end of every camera's depth range and at the work-volume boundary, where it means nothing. Bound the rays by measured depths only.
- A wrong depth creates false free space behind true surface and removes it; free-space evidence must be robust (several rays from different cameras).

_Short note. No copy was read for it (the publisher refused the download): the DOI and title were checked at Crossref, and the method is given as the 2011 note and general descriptions have it._
