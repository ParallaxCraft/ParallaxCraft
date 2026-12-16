# Chen, Medioni, Object modelling by registration of multiple range images (Image and Vision Computing 1992)

- **DOI:** 10.1016/0262-8856(92)90066-C · **Link:** https://doi.org/10.1016/0262-8856(92)90066-C (vol. 10, no. 3, pp. 145 to 155; an earlier version was at ICRA 1991) · **Open copy:** none
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.14 (laser scans: iterative closest point, Later) · **Reference facts:** DP-106, DP-107
- **Reference code:** none.

## What it does

An ICP variant that measures the distance from a point of one scan to the tangent plane of the other (point-to-plane), not to the closest point. The residual is n_iᵀ(R p_i + t − q_i) with q_i the closest target point and n_i its surface normal. This lets a surface slide along itself and usually converges in fewer iterations than point-to-point ICP (Besl and McKay 1992). With small rotation angles, the problem is linear in the six motion parameters and is solved in one least-squares step per iteration; the paper also handles several range images in a registration chain.
