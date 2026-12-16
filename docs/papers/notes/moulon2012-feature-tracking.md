# Moulon, Monasse, Unordered feature tracking made fast and easy (CVMP 2012)

- **DOI:** none known (the CVMP 2012 record on HAL has none) · **Link:** https://hal.science/hal-00769267 · **Open copy:** https://hal.science/hal-00769267/document (HAL, the authors' deposit); also http://imagine.enpc.fr/~moulonp/publis/featureTracking_CVMP12.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (Tracks) · **Reference facts:** FE-073, FE-074 (the reference app's track building observed)
- **Reference code:** openMVG implements it under MPL 2.0 (copyleft at file level); not read. Paper only.

## What it does

The paper builds feature tracks (one 3D point seen as one feature in several images) from pairwise matches in any order, with a union-find structure. Its cost is nearly linear in the number of matches, so it is fast on large sets, and it needs no ordering of the images.

## Method

1. Nodes: every feature `(image, feature id)`. Edges: every verified pairwise match.
2. Process the matches one by one with union-find (disjoint sets with path compression and union by rank): `union(a, b)` for the two features of a match.
3. Each final set is a track.
4. A track that holds two different features of one image is inconsistent. The paper rejects such a track (it drops the whole track, or the conflicting features, in a clean-up pass; check the paper for which).
5. Keep tracks with at least two images (the plan may require more).
6. Cost: O(m α(m)) for m matches, with α the inverse Ackermann function.

## What we take

Union-find over accepted matches between locations (not features), out of core for large jobs, per `plans/fv/sparse.md` §5.4. We depart in the handling of conflicts: matches are joined in a stated total order (ratio, then pair inlier count, then location ids), and a join is made only if the result keeps at most one location per image; a conflicting match is rejected, so one bad match does not delete a good track. The reference app deletes conflicting observations instead, and the case is common (FE-074). Adding pairs later gives the same tracks as one pass over all pairs (FE-073 shows the reference app does not).

## Pitfalls

- Plain union-find gives a result that depends on the order of the matches when a conflict rule is added; a stated order is needed for repeatability.
- One wrong match can join two true tracks into one; the check of one location per image is the only guard. A track-level residual check after triangulation is a second one.
- Memory for billions of features needs a disk-backed structure.
