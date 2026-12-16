# Albl, Kukelova, Pajdla, R6P: rolling shutter absolute camera pose (CVPR 2015)

- **DOI:** 10.1109/CVPR.2015.7298842 · **Link:** https://doi.org/10.1109/CVPR.2015.7298842 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2015/papers/Albl_R6P_-_Rolling_2015_CVPR_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (rolling shutter row of the camera models, Later M12) ·
  **Reference facts:** none (LC-035 and LC-036 describe the reference app's own rolling shutter model, not this paper)
- **Reference code:** authors' MATLAB solver on the CMP (Prague) site; licence not checked. **Paper only.**

## What it does

A minimal solver for the pose of a rolling-shutter camera from six 2D-to-3D matches. The camera pose changes linearly with the image row; the paper linearises the rotation twice (once for the start orientation, once for the in-frame motion) so that the equations become low-degree polynomials solved by a Gröbner-basis solver.

## Method

1. Model (the double-linearised one): for a point X_i seen at row r_i, λ_i [r_i, c_i, 1]ᵀ = (I + (r_i − r₀)[w]ₓ)(I + [v]ₓ) X_i + C + (r_i − r₀) t, with v the small initial rotation, w the in-frame angular velocity, C the camera position term, t the translational velocity.
2. Eliminate the depths λ_i by multiplying with the skew matrix of the image point; of the 18 equations 12 are independent and linear in C and t, so C and t are eliminated. A system of six equations in the six rotation unknowns (w, v) remains, with 20 solutions.
3. Solve by Gröbner basis with an elimination template found offline (a 196 × 216 matrix in the paper); online, one Gauss–Jordan elimination and an eigen-decomposition.
4. Keep v small: first get an approximate rotation R_a with a standard P3P solver (it tolerates a rolling-shutter motion up to about 30°/frame, the paper reports), rotate the 3D points by R_a, then solve; the final rotation is R_l R_a.
5. Reject solutions with ‖w‖ above 0.2 (the linear model is accurate only below roughly 0.05); this removes 90 to 95 % of the roots before the RANSAC check.

## What we take

Listed as the minimal solver to try when rolling shutter moves from "Later (M12)" to a decision. The plan's model (a rotation and translation for half the read-out, linear in the row) is the same linear-in-row idea, but it is not this paper's parameterisation; the paper gives velocities per frame row, the plan stores the motion between the middle and bottom rows. Conversion needs the row range.

## Pitfalls

Only valid near the linearisation point (small rotation speed and small in-frame rotation); needs the P3P pre-step. The solver was reported at 1.7 ms in MATLAB; the elimination template must be regenerated or taken from the paper's method description, since we do not read its code.
