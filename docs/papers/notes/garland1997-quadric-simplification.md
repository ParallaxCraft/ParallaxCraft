# Garland, Heckbert, Surface simplification using quadric error metrics (SIGGRAPH 1997)

- **DOI:** 10.1145/258734.258849 · **Link:** https://doi.org/10.1145/258734.258849 · **Open copy:** https://www.cs.cmu.edu/~garland/Papers/quadrics.pdf
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (decimate; MVP-C9 edge collapse for a face budget; detail setting) · **Reference facts:** DP-069 (`decimateModel` is edge collapse by quadric error with face quadrics weighted by area and a weighted border plane), DP-062, DP-067
- **Reference code:** QSlim from the authors is released under the GPL (and its own MixKit/SlimKit licences). **Paper only.**

## What it does

Simplifies a triangle mesh by contracting vertex pairs. Each vertex carries a quadric: a symmetric 4×4 matrix that gives the sum of squared distances from a point to the planes of the faces around the vertex. The cost of a contraction is the quadric evaluated at the new position, and the cheapest is done first.

## Method

1. For each face with unit normal n and plane n·x + d = 0, define p = (n, d) and the fundamental quadric K = p pᵀ. The squared distance of a point v (homogeneous) to the plane is vᵀ K v.
2. Vertex quadric Q = sum of K over the faces that meet at the vertex. (Our plan weights each K by the face area; see DP-069. The paper's method is the unweighted sum; the area weighting is from later work.)
3. Candidate pairs: all edges, and optionally pairs closer than a distance t (this joins disconnected parts; we do not use it).
4. For a pair (v1, v2): Q' = Q1 + Q2. The best new position v̄ minimises vᵀ Q' v: solve the linear system formed from the top three rows of Q' with the last row set to (0 0 0 1). When the system is singular or ill-conditioned, choose the best of the two ends and the midpoint.
5. Cost of a pair = v̄ᵀ Q' v̄. Keep all candidate pairs in a priority queue.
6. Contract the cheapest pair: replace both vertices with v̄ and quadric Q'; update the costs of pairs that touch the new vertex; repeat until the face count target or an error limit is reached.
7. Reject a contraction that flips a face normal by more than a limit (the paper mentions a check for this).

Boundary: for each open boundary edge, add a plane through the edge and perpendicular to its face, with a large weight (the plan: 1000 times the squared edge length; DP-069), so that borders stay put.

## What we take

The collapse for the face budget (MVP-C9) and for the detail setting, per tile with fixed borders, then one pass over borders after the merge. The plan adds: area-weighted quadrics; a border weight; refusal of a collapse that flips a face, makes it degenerate, breaks the link condition, or makes a new triangle cross other geometry; the accumulated quadric and area carried through passes and tile merges; a ceiling on position change. The detail setting is a limit on the quadric cost.

## Pitfalls

- Singular systems (flat regions) give arbitrary minimisers; the fallback to the ends or midpoint is needed.
- A quadric measures distance to planes, not to the original surface, so errors accumulate over many collapses; keeping the accumulated quadrics (not rebuilding per pass) bounds this.
- Attributes (colour, UV) are not in the cost; the plan carries support counts by a stated rule (DP-067).
