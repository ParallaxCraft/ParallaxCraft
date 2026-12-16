# Manam, Govindu, Leveraging camera triplets for efficient and accurate structure-from-motion (CVPR 2024)

- **DOI:** 10.1109/CVPR52733.2024.00474 · **Link:** https://doi.org/10.1109/CVPR52733.2024.00474 · **Open copy:** https://openaccess.thecvf.com/content/CVPR2024/papers/Manam_Leveraging_Camera_Triplets_for_Efficient_and_Accurate_Structure-from-Motion_CVPR_2024_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** none from the authors found; an unofficial reimplementation on GitHub (Dawars/camera_triplets) has no licence file and is not read.

## What it does

Scores every edge of the view graph by the camera triplets (triangles) it belongs to. The same score flags two kinds of edges: false ones, from wrong retrieval or a repeated structure, that do not agree with their triangles, and redundant ones, whose information the rest of the graph already carries. Choosing the edges to keep is posed as an optimisation that a plain threshold on the scores solves exactly, so the method is a cheap pre-step before any SfM. On ordinary sets it thins the graph and cuts the run time with little loss of accuracy; on symmetric scenes it removes the false edges that cause ghosted, superimposed reconstructions.

## Where it would help

A pre-step before rotation averaging in M1-18: outlier filtering of edges by triplets (repeated façades in a corridor, wrong pairs from retrieval) and thinning of the dense pair sets of large blocks, which shortens both averaging steps.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
