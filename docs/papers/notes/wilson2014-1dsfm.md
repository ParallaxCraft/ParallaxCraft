# Wilson, Snavely, Robust global translations with 1DSfM (ECCV 2014)

- **DOI:** 10.1007/978-3-319-10578-9_5 · **Link:** https://doi.org/10.1007/978-3-319-10578-9_5 · **Open copy:** https://research.cs.cornell.edu/1dsfm/docs/1dsfm_eccv14.pdf
- **Areas:** sparse, eval · **Used by:** `plans/fv/sparse.md` §5.5 (global engine, trial M1-18), `plans/fv/evaluation.md` §8.4 (1DSfM datasets) · **Reference facts:** none
- **Reference code:** author's code (wilsonkl/SfM_Init) with an unclear licence; **Paper only**.

## What it does

Global SfM needs camera positions from pairwise relative translation directions, which are contaminated by
outliers. The paper filters the directions before solving: it projects them onto random one-dimensional directions and checks that the implied order of the cameras along that line is consistent. It also publishes the 1DSfM data sets, Internet photo collections with reference reconstructions.

## Method

1. Input: global camera rotations and, for each pair (i, j), a unit direction d_ij of the baseline in the world frame.
2. Repeat for many random unit vectors u: for each pair, the sign of uᵀ d_ij says which camera is first along u, giving a directed graph. Cycles contradict a line order. Remove a minimum set of edges that breaks all cycles (minimum feedback arc set, solved approximately).
3. Count, per pair, how often it was removed over all projections; drop pairs removed more than a threshold share of the time (the paper also uses a consistency check of the pair's distance ordering with its neighbours; details in the paper, not read here).
4. Solve positions from the surviving directions with a robust (least unsquared deviation, L1-like) objective on the chordal distance between the measured and the current direction, started from random positions and refined.

## What we take

The idea of a pre-filter of outlier directions (plan §5.5, "removal of outlier directions"), as a candidate in the M1-18 trial against the incremental start. The data sets are for the local comparison only (evaluation §8.4).

## Pitfalls

Results depend on rotation errors; the filter assumes the rotations are good. Baselines near zero make a direction meaningless (see Zhuang et al. 2018 for the baseline problem).
