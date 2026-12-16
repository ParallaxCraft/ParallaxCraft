# Segal, Haehnel, Thrun, Generalized-ICP (Robotics: Science and Systems 2009)

- **DOI:** 10.15607/RSS.2009.V.021 · **Link:** https://doi.org/10.15607/RSS.2009.V.021 · **Open copy:** https://www.roboticsproceedings.org/rss05/p21.pdf
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.14 "Laser scans" (Later, M14, last) · **Reference facts:** DP-106, DP-107 (the reference app's alignment of scans has no ICP step; centimetre to decimetre offsets)
- **Reference code:** authors' code exists (avsegal/gicp on GitHub); its licence was not checked. Treat as **Paper only**.

## What it does

Aligns two point clouds by an iterative closest point method that uses a local surface model at each point on both sides (plane-to-plane), so that it covers both point-to-point and point-to-plane ICP as special cases and is more robust to a poor start.

## Method

Inputs: clouds A and B, a start transform T. Output: the transform that aligns A to B.

1. For each point, estimate a covariance from its k nearest neighbours' scatter (the paper uses k about 20). Replace its eigenvalues by (e, 1, 1) with a small e (the paper uses 0.001), so the point is a thin disc: certain along the normal, free in the plane.
2. Find, for each point a_i of A, the closest point b_i in B after applying T; discard pairs farther than a maximum distance.
3. With d_i = b_i - T a_i, minimise over T the sum of d_iᵀ (C_B,i + R C_A,i Rᵀ)^-1 d_i, where C_A,i and C_B,i are the covariances and R is the rotation of T. (The paper uses a quasi-Newton method; Gauss-Newton on the manifold works as well.)
4. Repeat from step 2 until the change in T is below a limit.

## What we take

For later laser-scan work (M14, after the photo products, D11): a feature-based start, then ICP. The reference app has no ICP step after its start (DP-106, DP-107), so we keep one and use the plane-to-plane form. Step 3's solver is our own, using rotation updates on the group (Solà et al. 2018).

## Pitfalls

- The result depends on the max-distance schedule; shrink it across iterations.
- Overlap must be partial but real; with too little overlap the fit drifts along planes.
- Covariance from neighbours needs a stable neighbour search, and the same k on both clouds of different density gives a bias.
