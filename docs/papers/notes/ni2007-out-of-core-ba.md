# Ni, Steedly, Dellaert, Out-of-core bundle adjustment for large-scale 3D reconstruction (ICCV 2007)

- **DOI:** 10.1109/ICCV.2007.4409085 · **Link:** https://doi.org/10.1109/ICCV.2007.4409085 · **Open copy:** none
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (partition and merge, "Merge with care", "Scale and partition") and §5.6, beads pxc-1mk5, pxc-773z, pxc-i26p · **Reference facts:** none
- **Reference code:** none known

## What it does

Bundle adjustment by domain decomposition. The problem is cut into submaps; in each, the variables seen only inside it (interior) are separated from those shared with other submaps (the separator). Each submap is optimised alone, in its own local frame; then the separator variables are optimised globally with the interiors eliminated. Because a submap's interior is expressed relative to a base frame of the submap, moving the submap as a whole does not change its linearisation, so the interior work is done once and reused. Only one submap needs to be in memory at a time.

## Method

1. Partition the cameras and points (graph partitioning of the camera-point graph) into submaps with small separators.
2. In each submap choose a base node and express its variables relative to it. Optimise the submap alone (interior and its copy of the separator) to convergence.
3. Linearise each submap at its optimum and eliminate its interior variables: what remains is a factor on its separator variables and base frame. Cache it (on disk).
4. Optimise the separator variables and the submap base frames with the cached factors: a much smaller problem.
5. Back-substitute the interiors. Relinearise a submap only if its internal relative variables moved more than a threshold; a rigid motion of the whole submap needs no relinearisation.
6. Iterate 4 and 5.

The result equals the full adjustment at convergence when the relinearisation threshold goes to zero.

## What we take

- **The exact counterpart of the plan's merge.** The plan merges sub-models by a joint robust similarity fit and then runs one global adjustment (sparse §5.5). This paper shows the step in between: keeping each sub-model's interior as a cached factor on its border makes the merge solve a real bundle adjustment of the borders, not only a seven-parameter fit per sub-model. For pxc-1mk5 that is a measurable alternative for blocks whose global adjustment does not fit in memory: border adjustment with cached interiors, then the large-problem solver only if the border solve leaves a residual above the bar. It needs no second fit method (the similarity fit stays the start value and the check).
- **A scale freedom is missing in the paper's submaps** (they come from one metric problem). Ours are reconstructed apart and have free scale: the base frame of a sub-model is a similarity, seven parameters, as in the plan's rank test on the seven degrees of freedom.
- **Continue an orientation (pxc-i26p).** A kept base is a submap whose interior is never relinearised and whose frame is held at the identity: sparse §5.5 "Scale and partition" says the same in other words.
- **The stronger preconditioner.** The same decomposition, applied once per linearisation instead of to convergence, is an additive Schwarz preconditioner for PCG; see `byrod2009-multiscale-preconditioning` for the coarse part.

## Pitfalls

- The cached factor is valid only near its linearisation point; with a robust loss the weights are part of that point. Outliers that cross submaps sit in the separator and must be judged there.
- Separator size decides everything: a dense view graph (a looped aerial block with high overlap) has large separators, and the border problem is then nearly the whole problem. The partition must minimise the border, which the plan's overlap rule works against (overlap is wanted for the merge fit). Measure both.
- A calibration shared across submaps is a separator variable of every submap; it cannot be eliminated inside one.

_No open copy was read for this note: the DOI and title were checked at Crossref; the method is given as it is generally described. Check details against the paper before coding._
