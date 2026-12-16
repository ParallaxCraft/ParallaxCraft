# Lempitsky, Ivanov, Seamless mosaicing of image-based texture maps (CVPR 2007)

- **DOI:** 10.1109/CVPR.2007.383078 · **Link:** https://doi.org/10.1109/CVPR.2007.383078 · **Open copy:** https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Lempitsky07.pdf (a reading-seminar copy; the authors' own page was not found)
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 (View per face, Seams) · **Reference facts:** DP-079
- **Reference code:** a library that implements it (MVS-Texturing) exists with a BSD-3 licence as far as known; not read. We work from the paper.

## What it does

Given a triangle mesh and many photographs that cover it, the paper picks one photograph per face by a labelling on a Markov random field, so that each face is sharp and neighbouring faces prefer the same photograph (fewer seams). Remaining colour steps across seams are then removed by a per-vertex colour correction that is smooth inside each patch.

## Method

1. Label problem: every face `f` takes a label `l_f` = an image that sees it. Energy `E(l) = Σ_f D_f(l_f) + Σ_{(f,g) shared edge} V_fg(l_f, l_g)`.
2. Data term `D_f`: it is low for a photograph that shows the face large and sharp. The paper uses the integral of the gradient magnitude of the image over the projection of the face (as the quality measure; it rises with resolution and with sharpness, then is turned into a cost). Photographs that do not see the face (occluded, out of frame) are not candidates. I take the exact form of the cost (a decreasing function of this measure) from the paper's section on the data term; check there.
3. Smoothness term `V_fg`: zero when the labels are equal; when they differ, a penalty. The paper's main choice is a constant (Potts); a form that measures the colour difference along the shared edge is also discussed. The reference app makes the penalty depend on the shared edge length in pixels (DP-079).
4. Minimise by alpha-expansion (graph-cut moves), as in Boykov, Veksler, Zabih 2001.
5. Seam levelling: for every vertex on a seam, one correction `g` (additive colour) per side. Solve a sparse least squares: make the corrected colours on both sides of each seam vertex equal, while the corrections of neighbouring vertices in one patch keep the image gradient (a second term of weight λ). Interpolate the correction over the faces with barycentric weights, and for a texture map add a Poisson-style blending so detail is not lost.
6. Complexity: the graph cut grows with the faces; the levelling is one sparse solve per channel.

## What we take

Labelling by alpha-expansion with a data term that scales per face and a smoothness cost with the edge length (`plans/fv/dense.md` §5.13, DP-079). Local relabelling passes with a fixed tie rule replace the full alpha-expansion where the plan needs repeatable results (the reference does one random-order sweep, not repeatable). Seam levelling is per (vertex, patch) near seams only, per connected seam component, in linear light (we depart: the paper works on image colours as given). Multi-band blending is kept as an option, since the reference's default blend is multi-band (DP-080).

## Pitfalls

- Plain gradient integral favours large faces with texture; flat but correct views lose to noisy ones. The plan scales per face to cope.
- The levelling system is singular without a reference per connected component; fix one correction.
- Blending in non-linear (gamma) values shifts colours; do it in linear light.
