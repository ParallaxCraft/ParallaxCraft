# Besag, On the statistical analysis of dirty pictures (Journal of the Royal Statistical Society, Series B, 1986)

- **DOI:** 10.1111/j.2517-6161.1986.tb01412.x · **Link:** https://doi.org/10.1111/j.2517-6161.1986.tb01412.x (vol. 48, no. 3, pp. 259 to 302; read with discussion) · **Open copy:** none
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 (view per face: local relabelling) · **Reference facts:** none
- **Reference code:** none.

## What it does

Restoration of a noisy image as a Markov random field (a prior that neighbouring pixels tend to share a label, plus a noise model). Besag proposes iterated conditional modes (ICM): a cheap, deterministic alternative to simulated annealing. Visit the sites one at a time and give each the label that is most probable given the data at that site and the current labels of its neighbours; repeat until nothing changes. It reaches a local maximum of the posterior, a good one when it starts from a good guess.

## Method

1. Start with a labelling from the data alone (for each site, the label of the lowest data cost).
2. For one sweep, visit the sites in a fixed order (or, for parallel work, in colour classes of sites with no shared neighbours: a "coding" scheme, like a checkerboard on a grid).
3. At each site s with current neighbour labels fixed, set the label to the one that minimises D_s(l) + β Σ_{t ∈ N(s)} [l ≠ f_t] (data cost plus a Potts-type smoothness cost; any pairwise cost works).
4. Stop when a sweep changes no label, or after a set number of sweeps (a handful is usual).

## What we take

`plans/fv/dense.md` §5.13 uses local relabelling of this kind in the "view per face" step, after the first choice, as the R1 method, with graph-cut labelling (Boykov et al. 2001) as the Later option. Faces take the place of sites, the data cost is the relative per-face view score, and the pairwise cost is the seam cost along shared edges. The order of visits (fixed, by face id, in colour classes) is a versioned input so that the result is repeatable.

## Pitfalls

- ICM depends on the start and the visit order, and it can stall in a poor local optimum where an expansion move would not. Measure the energy gap against alpha-expansion on the development scenes.
- With colour classes the result differs from a pure sequential sweep; choose one and keep it.
- In a face adjacency graph, classes need a proper graph colouring, not a checkerboard.
