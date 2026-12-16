# Cai, Zhang, Wu, Yu, Hu, A pose-only solution to visual reconstruction and navigation (IEEE TPAMI 2023)

- **DOI:** 10.1109/TPAMI.2021.3139681 · **Link:** https://doi.org/10.1109/TPAMI.2021.3139681 · **Open copy:** https://arxiv.org/pdf/2103.01530
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** openMVG holds an implementation of the linear global translation step (LiGT, added 2022) under MPL 2.0 (copyleft at file level; checked on GitHub, not read). Paper only.

## What it does

Removes the 3D points from the unknowns. For each track it picks a base pair of views (the pair with the widest parallax); with the rotations known, the depth of the point in a base view is a closed-form expression of the rotations and the base pair's translation. Putting that depth into every other observation of the track gives constraints that are linear in the global translations of the views involved (the LiGT constraint). All tracks together form one sparse homogeneous linear system; the translations come from its null space, and the points are then recovered in closed form from the poses. The paper also gives a pose-only adjustment that refines the poses without points as variables.

## Where it would help

A linear, track-based start for the positions of the global engine: because every constraint comes from a track rather than from a pairwise direction, it does not degenerate on collinear motion (corridors) or on low parallax, where direction-only averaging fails. It could seed or replace the position step that follows GLOMAP.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
