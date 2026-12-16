# Li, Yao, Shi, Yuan, Zhang, Li, Superpixel-based optimal seamline detection in the gradient domain via graph cuts for orthoimage mosaicking (International Journal of Remote Sensing 2018)

- **DOI:** 10.1080/01431161.2018.1447164 · **Link:** https://doi.org/10.1080/01431161.2018.1447164 · **Open copy:** none
- **Areas:** ortho · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (plan-view orthomosaic, seamlines) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Finds the seamlines of an orthomosaic by a graph cut whose nodes are superpixels of the overlap area rather than pixels, with a cost computed in the gradient domain from the overlapping orthoimages. Fewer nodes make the cut cheap for large overlaps.

## Where it would help

A candidate for seamline placement in §5.14a; superpixels keep the graph small for large blocks. Written from the publisher's record only (title, authors, venue; the abstract is withheld and there is no open copy): read the paper before relying on any detail.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
