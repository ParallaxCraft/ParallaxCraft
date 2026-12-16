# Solà, Deray, Atchuthan, A micro Lie theory for state estimation in robotics (arXiv 2018)

- **DOI:** 10.48550/arXiv.1812.01537 (arXiv's own DOI) · **Link:** https://arxiv.org/abs/1812.01537 · **Open copy:** https://arxiv.org/pdf/1812.01537
- **Areas:** sparse, general · **Used by:** `plans/fv/sparse.md` §5.6 "Rotations" (local updates on the rotation group) · **Reference facts:** none
- **Reference code:** the authors' C++ library `manif` (MIT licence, as far as we know; not re-read). Not "Paper only".

## What it does

A short tutorial of Lie groups for state estimation: how to represent and perturb rotations and rigid motions with a minimal tangent-space vector, with exp and log maps, the "plus" and "minus" operators, adjoints, and Jacobians of these operations.

## Method

1. For a group element X (for us a rotation R in SO(3), or a pose in SE(3)), a perturbation is a vector tau in the tangent space (3 or 6 numbers), mapped to the group by the exponential map Exp(tau).
2. Right update: X (+) tau = X Exp(tau); the difference is Y (-) X = Log(X^-1 Y). Left updates (Exp(tau) X) are the same with the adjoint.
3. For SO(3), Exp is the Rodrigues formula; use a Taylor series near zero angle.
4. Chain rule for Jacobians through the plus operator uses the right Jacobian J_r(tau); at tau = 0 it is the identity.
5. Optimise by solving for tau in the tangent space and applying the update, so the parameters stay on the manifold and the normal equations have minimum size (3 per rotation, not 4 or 9).

## What we take

In bundle adjustment (§5.6) each camera rotation is updated as R <- R Exp(delta) with a 3-vector delta, not by the parameters of a quaternion or matrix. This avoids a constraint and a singular normal matrix. The plan states local updates on the rotation group; the choice of right or left perturbation is ours and must match the analytic Jacobians.

## Pitfalls

- Mixing left and right perturbation between the Jacobian code and the update code gives silent wrong steps; check with finite differences.
- Exp and Log need a stable series near zero and a guard near pi.
- Covariances of rotations are defined in the tangent space at the current estimate and change meaning if the perturbation side changes.
