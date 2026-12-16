# Tarjan, Efficiency of a good but not linear set union algorithm (Journal of the ACM 1975)

- **DOI:** 10.1145/321879.321884 · **Link:** https://doi.org/10.1145/321879.321884 · **Open copy:** none
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 "Tracks" (union-find over accepted matches) · **Reference facts:** none
- **Reference code:** none (textbook structure).

## What it does

Analyses the disjoint-set (union-find) structure with union by rank and path compression, and proves that m operations on n elements cost O(m alpha(m, n)) time, where alpha is the inverse Ackermann function (at most 4 for any practical size). It also proves that this bound cannot be improved for this class of algorithms.

## Method

1. Each element has a parent pointer and a rank (an upper bound of its tree height); a root points to itself.
2. find(x): follow parents to the root, then repoint every node on the path directly to the root (path compression; a halving variant works as well).
3. union(a, b): find both roots; if equal, stop; else attach the root of lower rank under the root of higher rank; if ranks are equal, attach either and raise the other's rank by one.

## What we take

Tracks are built by union-find over accepted matches between feature locations (§5.4). The plan adds three things beyond the paper: matches are joined in a stated total quality order, a join is made only if the merged track keeps at most one location per image (so we keep per-root image membership and test it before the union), and the structure runs out of core for large jobs. The ordering and membership test are ours; the bound holds for the plain structure and the membership check adds cost proportional to the smaller track.

## Pitfalls

- Path compression writes during find; a parallel or read-only caller must not share a structure without a lock.
- Merge order changes the track result when conflicts reject joins; sorting the matches is what makes the result deterministic.
