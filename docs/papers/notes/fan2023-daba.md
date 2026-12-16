# Fan, Ortiz, Hsiao, Monge, Dong, Murphey, Mukadam, Decentralization and acceleration enables large-scale bundle adjustment (RSS 2023)

- **DOI:** 10.15607/RSS.2023.XIX.111 · **Link:** https://doi.org/10.15607/RSS.2023.XIX.111 · **Open copy:** https://arxiv.org/pdf/2305.07026
- **Areas:** sparse, cluster · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 (bundle adjustment at scale) and the cluster work of M2 · **Reference facts:** none
- **Reference code:** facebookresearch/DABA, MIT (checked on GitHub).

## What it does

Splits a bundle adjustment across devices with a surrogate of the reprojection error that decouples each device's variables, so each iteration is a set of independent subproblems (majorisation-minimisation), accelerated by Nesterov momentum with adaptive restart. Scales past problems that a central solver can hold, with convergence guarantees.

## Where it would help

A design for bundle adjustment over several GPUs or cluster nodes (plan M2), next to the distributed BA of `zhang2017-distributed-ba`.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
