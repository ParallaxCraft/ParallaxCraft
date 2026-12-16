# Zach, Robust bundle adjustment revisited (ECCV 2014)

- **DOI:** 10.1007/978-3-319-10602-1_50 · **Link:** https://doi.org/10.1007/978-3-319-10602-1_50 · **Open copy:** none found
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "Robust loss and outliers" · **Reference facts:** none
- **Reference code:** none known.

## What it does

Revisits robust losses in bundle adjustment and proposes the lifted formulation: each residual gets
an extra confidence variable, and the robust cost is the minimum over these variables of a weighted
square plus a penalty on the weight. The lifted problem is again a nonlinear least-squares problem,
so a standard Levenberg–Marquardt solver with the Schur complement handles it, and it escapes poor
local minima of the robust cost better than reweighting alone when many observations are outliers.
(Short note from the paper's published summary and its follow-up, Zach and Bourmaud 2018; no open
copy was available to check the details.)
