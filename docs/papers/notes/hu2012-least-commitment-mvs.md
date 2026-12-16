# Hu, Mordohai, Least commitment, viewpoint-based, multi-view stereo (3DIMPVT 2012)

- **DOI:** 10.1109/3DIMPVT.2012.60 · **Link:** https://doi.org/10.1109/3DIMPVT.2012.60 · **Open copy:** none recorded
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (fusion), bead pxc-hogd · **Reference facts:** none
- **Reference code:** none known

## What it does

Fuses depth maps in the image space of a reference view, like `merrell2007-depth-fusion`, but defers decisions: each depth map keeps several depth candidates per pixel with their likelihoods, all candidates of all nearby views are rendered into the reference view, and the choice is made there, from the accumulated support and the visibility conflicts of each candidate. A candidate that is second best in its own view can win when other views support it. The paper also uses confidence measures of the stereo cost curve to weight candidates.

## Method

1. Per view, plane-sweep stereo; keep the few best depths per pixel with a likelihood from the shape of the cost curve.
2. For a reference view, project the candidates of the neighbouring views into it.
3. For each candidate along a reference pixel's ray, add up support (candidates of other views near it, weighted by likelihood) and subtract conflicts: free-space violations (another view sees through it) and occlusions (it would hide what another view sees).
4. Choose the candidate with the best total, if it passes a threshold; else leave the pixel empty.
5. Repeat for each reference view and merge.

## What we take

Nothing adopted. With `campbell2008-multiple-hypotheses` it is the reference for the "second candidate" option of pxc-hogd: coverage can be raised without lowering the support a point needs, by giving fusion more candidates to support. The paper's support minus conflict total is the form to compare our vote rules against: a single score where support and see-through evidence trade off, instead of two separate thresholds. In our C6 trials the see-through votes were the delicate part; a likelihood-weighted total is the published alternative to a count.

## Pitfalls

- Likelihoods from different views are comparable only if the cost curves are; with different numbers of neighbours per view they are not, without normalisation.
- Rendering all candidates of all neighbours multiplies the fusion work by the number of candidates kept.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
