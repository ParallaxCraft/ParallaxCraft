# Strandmark, Kahl, Parallel and distributed graph cuts by dual decomposition (CVPR 2010)

- **DOI:** 10.1109/CVPR.2010.5539886 · **Link:** https://doi.org/10.1109/CVPR.2010.5539886 · **Open copy:** none recorded
- **Areas:** ortho, texture · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (max-flow on tiles larger than memory, tile borders), bead pxc-czfy · **Reference facts:** none
- **Reference code:** none that we use

## What it does

Splits one large minimum-cut problem into overlapping parts that are solved separately, each with an ordinary in-memory max-flow, and makes the parts agree on their overlap by adjusting prices (Lagrange multipliers) on the shared nodes. When the parts agree, the joined solution is the exact minimum cut of the whole graph. The parts can be on different threads or different machines; only the labels and prices of the overlap nodes are exchanged. Each re-solve after a price change reuses the previous search trees, so later rounds are cheap.

## Method

1. Split the node set into two (or more) parts that share a strip of nodes. Edges inside the strip are divided between the parts (half the weight each).
2. Each part minimises its own cut energy plus a linear term λ_i x_i on each shared node i (sign opposite in the two parts), where x_i is the node's label.
3. Solve both parts. Where their labels on a shared node differ, move λ_i by a step in the direction that makes the disagreeing choice dearer in the part that is "wrong" relative to the other (a subgradient step on the dual).
4. Re-solve (with reuse of the flow and trees) and repeat until all shared nodes agree. Then the union of the two solutions is a global optimum.
5. Integer steps keep the capacities integral; the step size is reduced over the rounds. Agreement is usually reached in a few rounds; if it is not, the paper falls back to solving the remaining disagreement region directly.

## What we take

Nothing adopted. For pxc-czfy it is the alternative to `delong2008-scalable-graph-cut` for an overlap component larger than memory, and the comparison should be made in the design:

- **Fits distribution better, determinism worse.** Parts are whole max-flow tasks with a small message (the strip); that matches independent tasks on several workstations. But the number of rounds is data-dependent, the final labelling among equal-cost optima depends on the price path, and the fallback when agreement is not reached is a further solve of unbounded size. Region push-relabel ends in a maximum flow whatever the schedule, and a canonical minimum cut (for example the one with the smallest sink side, which is unique) can be read from it.
- **Our recommendation for the design:** components that fit are solved whole (see the note on Delong and Boykov); for the rest, region discharge on one workstation. Dual decomposition is the option to revisit for the cluster (R1), where a shared in-memory state is not available.

## Pitfalls

- Optimality is certified only when the parts agree; a stopped run without agreement is not a minimum cut and must not be published as one.
- The overlap strip must be wide enough that every edge belongs to some part whole; for a 4- or 8-connected grid one or two pixel rows.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
