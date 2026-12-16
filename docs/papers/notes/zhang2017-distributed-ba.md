# Zhang, Zhu, Fang, Quan, Distributed very large scale bundle adjustment by global camera consensus (ICCV 2017)

- **DOI:** 10.1109/ICCV.2017.13 · **Link:** https://doi.org/10.1109/ICCV.2017.13 · **Open copy:** https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhang_Distributed_Very_Large_ICCV_2017_paper.pdf
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.6 (many nodes, not in R1) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Splits a very large bundle adjustment over several machines. The cameras are partitioned into groups; each group adjusts its own cameras and the points it sees, and the shared cameras are tied
together by a consensus constraint solved with an alternating-direction (ADMM-type) scheme, so the nodes exchange only camera parameters. A journal version (TPAMI 2020) exists.

## Method (as we understand it; details not checked)

1. Partition the cameras by the visibility graph into balanced groups; a camera seen by several groups has one copy in each.
2. Each node minimises its reprojection error with a proximal or augmented term that pulls its camera copies to the shared consensus value.
3. The consensus value is updated from the copies, dual variables are updated, and the loop repeats until the copies agree.

## What we take

Nothing in R1: the plan keeps distributed adjustment ("Many nodes: not in R1") and lists this paper with Eriksson et al. 2016 and Zhou et al. 2020 as candidates.

## Pitfalls

Convergence of the consensus can be slow; the final result may differ from a single-node solve. Read the paper in full before any use.
