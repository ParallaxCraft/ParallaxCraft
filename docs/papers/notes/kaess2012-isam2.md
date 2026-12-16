# Kaess, Johannsson, Roberts, Ila, Leonard, Dellaert, iSAM2: incremental smoothing and mapping using the Bayes tree (International Journal of Robotics Research 2012)

- **DOI:** 10.1177/0278364911430419 · **Link:** https://doi.org/10.1177/0278364911430419 · **Open copy:** https://www.cs.cmu.edu/~kaess/pub/Kaess12ijrr.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 "Continuing an orientation", "Growth and adjustment", bead pxc-i26p · **Reference facts:** SB-091 (the reference app's fixed mode when images are added, as the plan states it)
- **Reference code:** GTSAM (BSD); nobody works from its source (D7)

## What it does

Keeps a large nonlinear least-squares solution up to date as measurements and variables arrive, without solving from scratch. The square-root factor of the problem is stored as a tree of cliques (the Bayes tree). A new measurement touches only the cliques between its variables and the root; only those are re-eliminated. Variables are relinearised one by one, when their estimate has moved more than a threshold, and the variable order is repaired locally. The result tracks the batch solution at a fraction of its cost.

## Method

1. **Bayes tree.** Eliminating the variables of the linearised problem in some order gives a chordal Bayes net; its cliques form a tree. Each clique stores the conditional of its frontal variables given its separator: the rows of the factor R for those variables.
2. **Incremental update.** New factors affect the cliques that contain their variables and every clique on the path to the root. Remove that top part of the tree, turn it back into factors, add the new factors, and eliminate again; the subtrees below are reattached unchanged.
3. **Incremental reordering.** The removed part is reordered by a constrained minimum-degree heuristic (constrained COLAMD) that forces the newest variables to the end, so that the next update again touches a small top.
4. **Fluid relinearisation.** A variable is relinearised only when its accumulated change exceeds a threshold β (0.1 in the paper's runs); the cliques containing it are redone. In the paper relinearisation is checked every 10 steps.
5. **Partial solve.** Back-substitution starts at the root and stops descending where the change of the solution falls below a threshold α (0.001), the "wildfire" rule.

## What we take

Nothing adopted; the plan's design for adding images is its own (sparse §5.5 "Continuing an orientation"). The paper is the reference for three of its rules, and it suggests one improvement:

- **`base` = `keep`** is the limit β → ∞ for base variables: they are never relinearised and never re-eliminated. iSAM2 shows that the kept part then enters the new solve only through the factors on the border (the points seen by both kept and added images). That is why the plan's working set under `keep` follows the added part, not the block.
- **`base` = `adjust`** starts from the base and runs the ordinary end sequence. The fluid rule gives the cheaper middle: relinearise only the base cameras whose estimate moves more than a threshold. We do not take it as it stands, because the plan promises that `adjust` is one ordinary end sequence with the same convergence rules, and a thresholded relinearisation converges to a slightly different point than the batch solve. It would be a third value of `base` (for example `adjust near`), a setting with a measured default, and a proposal for the owner, not part of pxc-i26p.
- **Ordering.** Our block-sparse Cholesky uses a minimum-degree order per solve. During growth, where each batch adds a few cameras, forcing the new cameras last (the constrained order of step 3) would let the factor of the unchanged leading part be reused between growth adjustments. Whether that pays depends on how often growth relinearises everything (it does at each global step). A measurement for the refine work on C3 time, not for pxc-i26p.
- **The kept-base check** of the plan (does the added part agree with the base?) has no counterpart here: iSAM2 trusts its past. The plan's check is the part that goes beyond the paper, and it is the part the reference's fixed mode lacks (SB-091).

## Pitfalls

- The thresholds trade accuracy for time silently. Any use must report what was not relinearised, or the result looks converged when it is not (plan: a small step that comes only from large damping is not convergence; the same holds for a step that is small because variables were frozen).
- The Bayes tree is a factorisation of the full system (cameras and points). Our solver eliminates points first; the tree would be over the reduced camera system, whose factors change with every point that gains an observation.
- Gauge: SLAM anchors the first pose. A continued orientation with kept images has its gauge fixed by them (sparse §5.6 "Two-frame gauge rule"); with none, the new component has a free similarity.

_Written from the open copy (sections 3 to 5 and the experiments for the thresholds)._
