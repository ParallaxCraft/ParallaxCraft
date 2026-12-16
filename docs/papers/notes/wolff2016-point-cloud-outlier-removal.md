# Wolff, Kim, Zimmer, Schroers, Botsch, Sorkine-Hornung, Sorkine-Hornung, Point cloud noise and outlier removal for image-based 3D reconstruction (3DV 2016)

- **DOI:** 10.1109/3DV.2016.20 · **Link:** https://doi.org/10.1109/3DV.2016.20 · **Open copy:** none recorded
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (fusion: the consistency and support rules, "Support of a candidate patch", "Opposed observations"), bead pxc-hogd and the C6 work · **Reference facts:** none
- **Reference code:** none known

## What it does

Cleans the point cloud that a set of depth maps gives, before any meshing. Each point is tested against all the other depth maps, not against other points: the depth maps are treated as surfaces (triangulated in image space), and a point is kept when it lies close to the surfaces of enough other views (geometric consistency) and has a similar colour in them (photometric consistency). Because the test is per point against per-view surfaces, it is linear in points × views, needs no spatial index, and keeps fine structures that a neighbourhood-based filter would remove.

## Method

1. For a point p from the depth map of view i and another view j: project p into j, find the triangle of j's depth map it falls in, and intersect the ray from j's centre through p with that triangle. The signed distance d_j(p) is the gap along that ray between p and j's surface (negative in front, positive behind).
2. Truncate: only views with −σ < d_j(p) < σ count as seeing the same surface; a view whose surface is far behind p is a free-space conflict candidate, one far in front says p is occluded there and gives no evidence.
3. Weight each view's distance by a factor that falls with the angle between the two viewing rays and vanishes at grazing triangles (depth discontinuities in j are not surfaces).
4. Geometric test: the weighted mean of the truncated distances must be below a threshold t_d (a fraction of σ).
5. Visibility test: the number of views that count in step 2 must be at least t_v.
6. Photometric test: the spread of p's colour over those views must be below t_p.
7. Keep p if all three hold. σ is set relative to the scene size (about one percent of the bounding-box diagonal in the paper's runs).

## What we take

Our C6 has its own vote rules; this paper is the closest published filter of the same family, and it frames the coverage problem of pxc-hogd precisely.

- **The three thresholds are the three ways to lose coverage.** t_v (how many views must agree) removes surface seen by few views: borders of the block, occluded sides, the ground under oblique views. t_d against a σ fixed for the scene removes distant and obliquely seen surface, where depth noise grows with the square of the distance. t_p removes surface with view-dependent colour. A fixed σ and t_v for the whole scene is the per-scene threshold that pxc-hogd wants to replace by per-region rules.
- **What we would do better.** (a) Scale the band with the point: σ and t_d as multiples of the depth uncertainty of the point (baseline, distance, pixel size), which C6 knows per point, so that a far point is judged in its own noise and a near one strictly. (b) Make t_v depend on how many views could see the point at all (the count of views whose frustum and depth range contain it and whose surface there is not in front): two of two is stronger evidence than two of twelve. The reference's cloud keeps points at low confidence and marks them (its confidence 1 class, pxc-hogd's table); a visible-count-relative rule reproduces that behaviour with a stated meaning. (c) Free-space conflicts are counted, not only ignored: a point that many views see through is removed even with support (the paper drops such views from the mean, which lets through-seen points survive on few supporters).
- **Surfaces, not points, as the reference.** Testing against the triangulated depth map of view j, with grazing triangles excluded, avoids the hole a point-to-point test gets where j's samples are sparse (oblique views). If our vote reads single depth samples of j, an interpolated read with a discontinuity guard is the cheap equivalent.

## Pitfalls

- The photometric test assumes comparable exposure across views; without the radiometric alignment of `goldman2010-vignette-exposure` it removes surface in sets with exposure changes. Coverage-critical data should run with it off or after exposure alignment.
- The cost is points × views unless views are pre-selected per point; pre-selection by frustum is exact and cheap.
- Consistency among depth maps does not catch an error they share (a repeated-texture mismatch that several views make alike).

_No open copy was read for this note: the DOI and title were checked at Crossref; the method is given as it is generally described, and the value of σ is from memory. Check against the paper before using its constants._
