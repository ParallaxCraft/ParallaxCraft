# Campbell, Vogiatzis, Hernández, Cipolla, Using multiple hypotheses to improve depth-maps for multi-view stereo (ECCV 2008)

- **DOI:** 10.1007/978-3-540-88682-2_58 · **Link:** https://doi.org/10.1007/978-3-540-88682-2_58 · **Open copy:** none recorded
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (the depth filter) and §5.11 (fusion), bead pxc-hogd · **Reference facts:** none
- **Reference code:** none known

## What it does

The best photometric score along a pixel's ray is often not the true depth: repeated texture, occlusion and low texture give several peaks, and the true one may be second or third. Instead of taking the best peak and filtering later, the paper keeps the few best peaks of each pixel as hypotheses, adds one more label, "unknown", and lets a discrete optimisation over the image choose per pixel the hypothesis that agrees with its neighbours, or unknown when none does. The depth maps that result have very few outliers, and their holes are in the places where the data really do not decide.

## Method

1. For each pixel sample the depth range and compute the matching score (NCC against neighbour images) at each sample.
2. Keep the K best local maxima of the score as depth hypotheses (K small, for example 9).
3. Labels per pixel: the K hypotheses and "unknown".
4. Energy: a data term that prefers peaks with a high score, with a constant cost for unknown; a smoothness term between neighbouring pixels that is small when their chosen depths are close, larger when they differ, and a constant when either is unknown.
5. Minimise over the image with a message-passing solver (the paper uses tree-reweighted message passing).
6. Fuse the depth maps into a surface as usual; the unknown pixels contribute nothing.

## What we take

Nothing adopted; it is the classical statement of an option for pxc-hogd's question (coverage against cleanliness):

- **Keep the alternatives until neighbours or other views decide.** Our C5 keeps one depth per pixel and filters it by a vote; a pixel whose best candidate fails the vote is lost even if its second candidate would have passed. PatchMatch does not enumerate peaks, but it does see runner-up candidates during propagation. Keeping the best rejected-but-distinct candidate per pixel as a second layer (one more depth and score per pixel) would let C6 test it when the first fails the vote. This is a least-commitment fusion input (`hu2012-least-commitment-mvs`). Coverage gained this way is evidence-backed: the second candidate enters the cloud only with the same support the first would have needed.
- **Unknown as a label with a price.** The plan's "Unknown is not empty" (dense §5.11) is the same stance at the surface stage. The price of unknown is the tuning point between coverage and cleanliness: here it is one constant, and it could follow the region (texture strength, number of views).
- **What we would not take.** The image-wide discrete optimisation: it is the expensive part, it does not tile without care, and our cross-view vote does the job of the smoothness term with better evidence (other views, not neighbouring pixels).

## Pitfalls

- A second layer doubles the depth storage of the estimation layers (preflight, M4-10) unless it is stored sparsely, only where the first candidate is weak.
- Two hypotheses close in depth are one hypothesis; require a minimum separation in units of the depth uncertainty.
- The smoothness term favours fronto-parallel surfaces unless depths are compared along the local plane.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described (K and the solver from memory)._
