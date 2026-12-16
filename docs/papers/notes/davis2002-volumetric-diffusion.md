# Davis, Marschner, Garr, Levoy, Filling holes in complex surfaces using volumetric diffusion (3DPVT 2002)

- **DOI:** 10.1109/TDPVT.2002.1024098 · **Link:** https://doi.org/10.1109/TDPVT.2002.1024098 · **Open copy:** https://graphics.stanford.edu/papers/holefill-3dpvt02/hole.pdf
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.11 (the closing solve of the closed surface by extrapolation: closing in the volume with a line-of-sight limit; "Unknown is not empty", "Work-volume boundary"), §5.12 (row "Close holes", M9), `plans/settings.md` C8 row "Interpolation: off, on, extrapolate", bead pxc-b2q · **Reference facts:** none
- **Reference code:** none known

## What it does

Closes the holes of a surface that was reconstructed from range data as the zero set of a signed distance function known only near the observed surface. Instead of patching the mesh hole by hole (which fails for holes with complicated borders or islands), it extends the function itself: the known values are diffused outward into the undefined region, and the zero set spreads with them until it closes. The method needs no hole detection, handles any topology, and can use line-of-sight knowledge (space seen to be empty) to keep the new surface out of places where it cannot be.

## Method

1. **Start.** A volume with the signed distance d_s and a weight (confidence) near the observed surface, as volumetric range fusion gives it (`curless1996-volumetric-range`); undefined elsewhere.
2. **Diffuse.** Convolve the current function with a small low-pass filter (a few voxels wide); cells next to defined cells become defined.
3. **Composite.** Put the original observed values back wherever they exist (the observed data act as a source that is never changed), blending by their weight so that the transition from observed to filled is smooth.
4. **Repeat** 2 and 3. The defined region grows by the filter's radius per iteration; the zero set advances from the hole's border inward and joins. Stop when the zero set near the holes no longer changes.
5. **Locality.** Only a band of voxels around the hole borders is processed; the volume far from holes is untouched, so the work is proportional to the hole area, a small share of the surface.
6. **Line of sight.** Where scanner rays passed through a voxel it is known to be empty; these voxels are held at "outside" (a source of positive distance) so that the filled surface cannot cross them.
7. Extract the zero set as usual.

The surface that results is smooth across the hole (diffusion minimises a membrane-like energy), and it is marked as filled by the missing weight.

## What we take

For the design of pxc-b2q (closed surface by extrapolation, on method D):

- **Method D already holds the extended function.** Its TGV solve gives u on every leaf of the work volume; the trimming decides how much of u = 0 is kept (review comment on pxc-b2q). Extrapolation is therefore not a new solve but a rule about where the regulariser's continuation of u may be shown. This paper is the precedent for exactly that reading: the fill is the zero set of the diffused function, and what distinguishes filled from observed is the weight, which stays zero in the fill. That is the plan's "extrapolated faces are marked not observed".
- **What we would do better.** (a) Diffusion (a first-order membrane) pulls the fill flat and shrinks convex shapes; the TGV regulariser of method D continues slopes (second order), so an extrapolated roof edge or a round object closes with its curvature trend, not with a flat cap. State that as the reason to extrapolate with the existing regulariser and not add a diffusion pass. (b) Line-of-sight is richer for us: every depth map gives free-space rays. Free-space evidence should bound the extrapolated surface as a hard "outside" source, as in step 6, with the plan's rule "Unknown is not empty" for the rest: where nothing was seen, u is free; where rays passed, the fill is forbidden. (c) Distance from data as a setting: the fill grows from the hole border; keeping u = 0 only within a given distance (in cells, relative to the hole's size) of observed surface gives a continuous range from "small holes only" (the M9 "Close holes" behaviour, `liepa2003-filling-holes`) to "closed everywhere inside the work volume". One mechanism, one setting, so the two functions are not built twice.
- **Where it stops.** At the work-volume boundary the function has no data and no far side; closing there means inventing a bottom or a back. The design must say whether "closed" means closed inside the volume with the boundary as an open edge, or capped at the boundary (dense §5.11 "Work-volume boundary").

## Pitfalls

- Space carving bridges: unseen pockets next to the surface (an armpit, the gap under a bridge) are unknown, not empty, and a fill joins across them. The paper shows this failure for plain space carving and avoids part of it by diffusing from the surface only; with many views the free-space evidence removes most of it.
- Thin structures seen from one side close as slabs with an invented back face; mark it not observed.
- The fill's faces are large and low in confidence; texture and orthomosaic must not treat them as observed surface (they would project colour onto invented geometry).

_Written from the open copy (sections 3 and 4)._
