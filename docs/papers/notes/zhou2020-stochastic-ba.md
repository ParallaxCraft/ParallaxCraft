# Zhou, Zhu, Shen, Zhang, Fang, Quan, Stochastic bundle adjustment for efficient and scalable 3D reconstruction (ECCV 2020)

- **DOI:** 10.1007/978-3-030-58555-6_22 · **Link:** https://doi.org/10.1007/978-3-030-58555-6_22 · **Open copy:** https://arxiv.org/pdf/2008.00446
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.6 (many nodes, not in R1) · **Reference facts:** none
- **Reference code:** STBA (zlthinker/STBA), MIT per its repository metadata.

## What it does

Splits the reduced camera system of each Levenberg-Marquardt step into independent sub-problems. The cameras are clustered by the visibility graph; the coupling between clusters is relaxed to a chance constraint that is handled by sampling, so each cluster is solved alone, and the clusters can sit on different machines.

## Method (short; details not checked)

1. Cluster cameras by the covisibility graph.
2. In each LM iteration, solve the cluster problems independently with a relaxed coupling term; then combine the steps.
3. Accept or reject the step by the real cost, as in LM.

## What we take

Nothing in R1; a candidate for the distributed adjustment.
