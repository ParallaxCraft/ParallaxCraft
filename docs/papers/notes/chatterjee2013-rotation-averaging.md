# Chatterjee, Govindu, Efficient and robust large-scale rotation averaging (ICCV 2013)

- **DOI:** 10.1109/ICCV.2013.70 · **Link:** https://doi.org/10.1109/ICCV.2013.70 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2013/papers/Chatterjee_Efficient_and_Robust_2013_ICCV_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (global engine: rotation averaging, trial in M1-18) · **Reference facts:** none
- **Reference code:** authors' MATLAB code on the author's page; licence not checked. **Paper only.**

## What it does

Averages relative rotations over a large view graph robustly. For each edge (i, j) we have a measured relative rotation R_ij; we want absolute rotations R_i with R_j ≈ R_ij R_i. The method has two stages: an ℓ1 stage that moves all rotations at once in the tangent space and survives many outliers (it gives a start), then iteratively reweighted least squares (IRLS) with a robust loss, which refines it. A 2018 TPAMI follow-up (Chatterjee and Govindu, "Robust relative rotation averaging") extends it.

## Method

1. Initialise R_global from a spanning tree of the view graph (a random one in the paper).
2. L1RA step: at the current estimate, each edge gives a residual rotation; its rotation vector (axis-angle, from the matrix logarithm) is b_e. Linearising, a change of absolute rotations by tangent vectors Δω gives the linear system A Δω ≈ b with A the graph incidence matrix (±I per edge, 3 × 3 blocks). Solve min ‖A Δω − b‖₁ (the paper uses an ℓ1 solver of the ADMM type), then update every R_i ← exp(Δω_i) R_i, all at once. Repeat. The paper runs L1RA until the change in the rotations is below 10⁻³, or in the combined method for only 5 iterations.
3. IRLS step, from the L1RA result: minimise Σ_e ρ(‖e_e‖) where e_e is the residual rotation vector and ρ(x) = x² / (x² + σ²) (a robust loss that is quadratic for small x and flat for large x; σ is a tuning parameter). Each iteration solves a weighted least-squares problem A Δω ≈ b with weights Φ_ee = σ² / (e² + σ²)², updates the rotations, and repeats until the change is small.
4. One rotation is held fixed (the gauge).
5. Outcome: absolute rotations, and the edges with the largest residuals are the outlier relative rotations.

## What we take

The plan treats global rotation averaging as a trial in M1-18 and a start for the incremental engine and for loop checks (`plans/fv/sparse.md` §5.5, D23.3). This is the first candidate method. The ℓ1 step needs a sparse ℓ1 solver in Rust, or a robust IRLS with Huber weights as a stand-in; this is for M1-18 to decide. The tuning σ and the number of iterations are versioned inputs; the paper's σ is in radians, check the unit.

## Pitfalls

- Linearisation is only valid near the solution; the spanning-tree start can be far off on large loops, so the ℓ1 stage is what makes the IRLS stage work.
- A view graph with several components needs a separate gauge for each.
- Edges whose relative rotation is nearly 180° have an unstable logarithm.
- The convergence in the paper is empirical; no global optimum is claimed.
