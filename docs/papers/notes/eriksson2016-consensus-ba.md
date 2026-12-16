# Eriksson, Bastian, Chin, Isaksson, A consensus-based framework for distributed bundle adjustment (CVPR 2016)

- **DOI:** 10.1109/CVPR.2016.194 · **Link:** https://openaccess.thecvf.com/content_cvpr_2016/html/Eriksson_A_Consensus-Based_Framework_CVPR_2016_paper.html · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2016/papers/Eriksson_A_Consensus-Based_Framework_CVPR_2016_paper.pdf
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.6 ("Many nodes", not in R1) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Bundle adjustment for very large problems is split over machines. Cameras are partitioned into groups; each group has its own copy of the points it sees; a consensus constraint forces the copies of shared points to agree. The problem is solved by alternating local solves with an averaging step on the shared points (an alternating-direction method of multipliers scheme), so no machine needs the whole problem.

## Method

1. Partition the cameras into K groups; give each group the points its cameras see, with copies of points shared with other groups.
2. Local step per group: minimise the group's reprojection cost plus a penalty and a dual-variable term that pulls its point copies towards the current consensus values (a few Levenberg-Marquardt iterations).
3. Consensus step: set each shared point to the average of its copies; update the dual variables by the disagreement.
4. Repeat until the disagreement and the cost change are small.

Details not checked here: the exact penalty update, convergence conditions, and whether the paper also handles gauge freedom per group. Read the paper before implementing.

## What we take

Nothing in R1 (the plan has distributed adjustment as later work: `plans/fv/sparse.md` §5.6, "Many nodes"). It is one of four candidates there (Agarwal et al. 2010, Eriksson et al. 2016, Zhang et al. 2017, Zhou et al. 2020). The partition-and-merge scheme of M2 is the first step for large blocks.

## Pitfalls

Each group has its own gauge freedom; the groups must share enough points or fixed cameras to fix scale and frame. Consensus converges slowly when the penalty is badly chosen.
