# Oh, Yuan, Wei, Shi, Xiang, Liu, Su, PaMO: parallel mesh optimization for intersection-free low-poly modeling on the GPU (Computer Graphics Forum, Pacific Graphics 2025)

- **DOI:** 10.1111/cgf.70267 · **Link:** https://doi.org/10.1111/cgf.70267 · **Open copy:** https://arxiv.org/pdf/2509.05595
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (decimation, the method `parallel` of C9), `plans/speed.md` S4 "C9 decimation" · **Reference facts:** none
- **Reference code:** the authors' repository (github.com/SarahWeiii/pamo) is under the AGPL-3.0. **Paper only.**

## What it does

A GPU pipeline that turns an arbitrary mesh into a low-poly, manifold mesh without
self-intersections, in three stages: remeshing through a distance field, simplification, and a
projection back to the input. The simplification stage (section 5 of the paper) is the part we
use: quadric edge collapse in rounds, where each round collapses, in parallel, every edge that is
the cheapest in its own neighbourhood, and intersections that a round makes are found on the GPU
and undone. It reports the reduction of a two-million-face mesh to 2000 faces in under three
seconds on one GPU, with all outputs free of self-intersections.

## Method

Simplification, one round (the paper's Algorithm 1):

1. For every edge `e = (a, b)`, a cost `C_e`: the quadric error of the collapse (Garland and
   Heckbert 1997) plus a small edge-length term and a small term against thin triangles (weights
   0.001 and 0.005 in the paper).
2. The cost is packed into a 64-bit key: the cost as a 32-bit float in the high word, a unique
   edge number in the low word. Equal costs then still have a strict order, and the key can be
   compared with an integer atomic minimum.
3. Cost propagation: every triangle `t` gets `C_t`, the smallest key of all edges whose 1-ring
   holds `t`. The 1-ring of an edge is every triangle at either of its ends.
4. Independent regions: an edge whose key equals `C_t` for every triangle `t` of its 1-ring owns
   that region. Two owners have disjoint 1-rings, so their collapses touch disjoint triangles and
   can run at the same time. The cheapest edge of the whole mesh always owns its region, so a
   round never stalls.
5. Every owner is collapsed (with the link condition of Dey et al. 1999 for manifoldness).
6. A self-intersection check of the new mesh (a linear BVH built on the GPU, a triangle pair
   test after Devillers and Guigue, with care for pairs that share a vertex or an edge, double
   precision in its critical steps). Every collapse that made an intersecting triangle is undone;
   the check repeats until none is left (one or two repeats in their tests). An edge undone in a
   round is held out of the next round, and out of later rounds while rounds collapse nothing.
7. Repeat until the face count reaches the target.

## What we take

The round structure and the independence rule for the C9 method `parallel` (a second value of the
C9 method setting beside the ordered collapse of D24): the cost key with a strict total order, an
edge collapses in a round only when its key is the smallest of every candidate edge that touches
its 1-ring, and the cheapest candidate is always taken. We compute the same rule with two minimum
passes over vertices instead of atomic minima over triangles (an edge touches a triangle of the
1-ring of `a`–`b` exactly when it has an end in the closed rings of `a` or `b`); the result is the
same and it needs no atomic operations on the CPU.

What we change: the cost is our quadric cost alone, with the placement and the hard rules of the
ordered method (no length or shape term: the ordered and the parallel method compare on the same
cost). Intersections are not undone after the fact: every selected collapse runs the full check
of the ordered method against the round's surface before anything is applied, and two collapses
of one round whose new triangles meet are resolved by the key (the larger waits for a later round).
So no collapse is ever applied and then reverted, and the result is a pure function of the input.
A round takes only the cheapest share of the candidates (ours), which keeps the order closer to the
ordered method's on strong reductions.

## Pitfalls

- A local minimum is not the global order: a region whose cheapest edge is expensive collapses in
  the same round as cheap regions elsewhere. Without a cap on the share of candidates per round,
  the quality on large reductions falls behind the ordered collapse.
- Ties: a key without the unique tie-breaker lets two neighbouring edges of equal cost both believe
  they own their region.
- The link condition alone does not prevent self-intersections (the paper's figures show them for
  plain QEM); the check before applying is needed.
- An intersection test in 32-bit floats misses or invents contacts; the paper moves its critical
  steps to 64 bits. On wgpu there are no 64-bit floats, so a GPU form needs a guard band with
  confirmation in 64 bits on the CPU (plans/speed.md S3, rule 7).
