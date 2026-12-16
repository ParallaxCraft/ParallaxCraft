# Horn, Closed-form solution of absolute orientation using unit quaternions (JOSA A 1987)

- **DOI:** 10.1364/JOSAA.4.000629 · **Link:** https://doi.org/10.1364/JOSAA.4.000629 · **Open copy:** none
- **Areas:** sparse, georef · **Used by:** `plans/fv/sparse.md` §5.7 (fit to camera positions; similarity fit), §5.5 (merge of sub-models) · **Reference facts:** SB-101
- **Reference code:** none known (the method is short enough to implement from the paper)

## What it does

Finds the rotation, translation and (optionally) scale that best map one set of 3D points onto another, in the least-squares sense, in closed form and without a start value. The rotation is a unit quaternion obtained as the dominant eigenvector of a 4 x 4 symmetric matrix.

## Method

Inputs: matched points a_i (source) and b_i (target), i = 1..n, n >= 3 and not collinear.

1. Centroids: ca = mean(a_i), cb = mean(b_i). Centred points a'_i = a_i - ca, b'_i = b_i - cb.
2. Cross-covariance M = sum_i a'_i b'_i^T (3 x 3, entries S_xx, S_xy, ...).
3. Form the 4 x 4 symmetric matrix N from M: its trace is zero, its first row and column hold the antisymmetric parts (S_yz - S_zy, S_zx - S_xz, S_xy - S_yx), and its lower 3 x 3 block is M + M^T - trace(M) I. (The exact arrangement is in section 2 of the paper; check it against the paper when implementing.)
4. The unit quaternion q of the rotation R is the eigenvector of N for its largest eigenvalue. Convert q to R.
5. Scale. Least squares with scale applied to the source: s = sum_i b'_i . (R a'_i) / sum_i |a'_i|^2. The paper also gives the symmetric scale, in which the roles of the two sets are interchangeable: s = sqrt( sum_i |b'_i|^2 / sum_i |a'_i|^2 ). It does not depend on R and needs no correspondence quality.
6. Translation t = cb - s R ca.

The 4 x 4 eigenproblem is tiny: use a Jacobi eigensolver or the closed form quartic; iteration caps apply (D7, craft.md).

## What we take

The reference behaviour (SB-101): the reference app's camera and marker alignment uses Horn's rotation and the symmetric scale with equal weights and no outlier rejection, and skips silently with fewer than three pairs. The plan's own fit to camera positions is better: robust and weighted, started from the closed form of Umeyama 1991 with scalar weights, then iterative least squares. We use Horn's symmetric scale only where we must reproduce the reference (a compatibility mode), and state in the report which scale estimator ran.

## Pitfalls

Collinear points give a rank-deficient M and an undefined rotation about the line. Coplanar points are fine for the rotation but a reflection can win in other methods; the eigenvector method always gives a proper rotation. The symmetric scale is biased when one set is much noisier than the other, which is why Umeyama's least-squares scale is the better default. Horn 1987 and Umeyama 1991 give the same rotation; they differ in the scale and in whether a reflection is handled.
