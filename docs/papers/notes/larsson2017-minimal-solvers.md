# Larsson, Kukelova, Zheng, Making minimal solvers for absolute pose estimation compact and robust (ICCV 2017)

- **DOI:** 10.1109/ICCV.2017.254 · **Link:** https://doi.org/10.1109/ICCV.2017.254 · **Open copy:** https://openaccess.thecvf.com/content_ICCV_2017/papers/Larsson_Making_Minimal_Solvers_ICCV_2017_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (Incremental: P4Pf for a frame sensor with unknown focal length) · **Reference facts:** none
- **Reference code:** the authors' generator and solvers are on the author's GitHub; the licence was not checked. Do not read it until checked. Paper only until then.

## What it does

The paper deals with minimal absolute-pose problems that also solve for an unknown camera parameter: a focal length (P4Pf, four 2D-3D matches) or focal length with radial distortion (P4Pfr). These are solved with the Gröbner-basis / elimination-template method: a polynomial system is reduced to an eigenvalue problem through a fixed sparse template. The contribution is a way to make the templates much smaller and the solvers numerically more robust than earlier ones, so that they are fast enough inside RANSAC.

## Method

I read the abstract and the structure of the paper, not the derivations. Details below that are not marked as sure must be checked against the paper before coding.

1. Inputs: four 2D points in normalised pixel coordinates with the principal point known and no (or one-parameter) distortion, and four 3D points. Output: pose (R, t) and focal length f, up to a small finite set of solutions.
2. Model: `λ_i [u_i; f] ∝ R X_i + t`, the 2D point scaled by f in the third coordinate. Eliminating the depth and the translation reduces the problem to a system in a few unknowns (rotation parametrisation and f).
3. The system is solved by an elimination template: the coefficients enter a fixed-size matrix that is eliminated to give an action matrix, whose eigenvectors are the solutions.
4. The paper's point: choose the monomial basis and remove unused template rows and columns by an automatic procedure, so the template is compact (smaller than earlier ones for the same problem) and well conditioned. The exact criteria are in the paper (not copied here).
5. Complexity: a template of a few tens of rows; the eigenproblem is small and can run in microseconds per sample.

## What we take

The plan uses a four-point pose-and-focal-length solver (P4Pf) only for a frame-model sensor whose focal length is unknown, and only under the assumptions known principal point, b1 = b2 = 0, no distortion (`plans/fv/sparse.md` §5.5). Other frame calibrations use P3P with candidate calibrations. We write the solver from the paper; the template generation may be done offline by our own derivation, and only the final template and the root solver go into the code. Whether the P4Pf solver is built in R1 depends on the §5.5 decision (a Proposal row).

## Pitfalls

- P4Pf is unstable when the focal length is near the true value only weakly constrained: nearly coplanar points or points close to the optical axis. Test with such configurations.
- Distortion terms in normalised coordinates depend on f, which is why the plan allows P4Pf only without distortion.
- The solver may return several (f, R, t) triples; RANSAC must score all of them.
- The paper's numerical stability claims are on its test set; check on ours.
