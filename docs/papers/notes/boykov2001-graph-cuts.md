# Boykov, Veksler, Zabih, Fast approximate energy minimization via graph cuts (IEEE TPAMI 2001)

- **DOI:** 10.1109/34.969114 · **Link:** https://doi.org/10.1109/34.969114 · **Open copy:** https://www.csd.uwo.ca/~yuri/Papers/pami01.pdf
- **Areas:** texture, dense · **Used by:** `plans/fv/dense.md` §5.13 (seam labelling; Later option) · **Reference facts:** DP-079
- **Reference code:** authors' code on the Western Ontario page; licence not checked.

## What it does

Minimises labelling energies E(f) = Σ_p D_p(f_p) + Σ_{(p,q)} V(f_p, f_q) over many labels with large moves instead of single-pixel moves. Two move types: alpha-expansion (any set of pixels may switch to label α) and alpha-beta swap (pixels labelled α or β may exchange). Each move is solved exactly by one min-cut. For a metric V the result of alpha-expansion is within a constant factor (2 for the Potts model) of the global optimum.

## Method

1. Start from any labelling f.
2. One cycle: for each label α in some order, build the graph of the current f: nodes are the pixels (plus auxiliary nodes on edges between pixels of different labels, which the cut needs for the smoothness term); terminal edges carry the data costs of "keep f_p" and "switch to α"; neighbour edges carry the smoothness costs.
3. Compute the min cut; set f_p = α for the pixels on the α side.
4. Accept the move if the energy fell, else keep f.
5. Repeat cycles until a cycle gives no improvement. The paper reports that a few cycles suffice in practice.
6. Requirement: V must be a metric (semi-metric for swaps), that is V(α, β) = 0 only for α = β, symmetric, and with the triangle inequality, so that each expansion move is representable as a cut.

## What we take

DP-079: the reference app labels face views with alpha-expansion, with a seam cost that grows with the shared edge length (capped) times a factor falling where photos agree. `plans/fv/dense.md` §5.13 gives the R1 method (a data cost per face plus local relabelling after Besag 1986) and lists alpha-expansion as the Later option, to be written from this paper with the BK max-flow of Boykov and Kolmogorov 2004. A fixed label order replaces the random order of the reference so that runs repeat.

## Pitfalls

- The smoothness term must be a metric for the guarantee; seam costs that fall where photos agree are fine, but a negative or asymmetric cost breaks the move.
- On large meshes the graph is cut into sub-parts that run in parallel (as the reference does, DP-079); the borders between parts are fixed during a move, so the result depends on the cut.
- A move that is accepted only when the energy falls makes the result depend on the label order.
