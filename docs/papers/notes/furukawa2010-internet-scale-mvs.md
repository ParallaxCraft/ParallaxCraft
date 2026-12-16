# Furukawa, Curless, Seitz, Szeliski, Towards Internet-scale multi-view stereo (CVPR 2010)

- **DOI:** 10.1109/CVPR.2010.5539802 · **Link:** https://doi.org/10.1109/CVPR.2010.5539802 · **Open copy:** https://grail.cs.washington.edu/wp-content/uploads/2015/08/furukawa2010tim.pdf
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (task groups, neighbour working sets; the fact about the reference's groups of at most 50 cameras), rows M4-03 and M4-10, bead pxc-diy0 · **Reference facts:** the fact cited in dense §5.10 on camera groups cut by a graph cut of the neighbour graph
- **Reference code:** the authors' clustering code is GPL; **Paper only**

## What it does

Makes multi-view stereo run on tens of thousands of photos by cutting the image set into overlapping clusters, each small enough for one stereo run in memory, reconstructing the clusters independently and in parallel, and merging the results with filters that work out of core. The clustering is stated as an optimisation with three explicit requirements, which is what makes it reusable: few images in total, a hard size limit per cluster, and no loss of what the full set could reconstruct.

## Method

1. **Inputs.** Cameras and the sparse points with their visibility lists, from structure from motion.
2. **Point merge.** Merge nearby sparse points (their visibility lists are joined) so that the later steps work on fewer, better conditioned points.
3. **Redundant image removal.** Drop images, lowest resolution first, as long as every point stays covered (see 5). Dense, repetitive collections shrink a lot here.
4. **Size constraint.** While a cluster has more than α images, split it with normalised cuts on the image graph (edge weight: how much two images contribute together to the points they share). α comes from the memory of the machine.
5. **Coverage constraint.** A point is covered if at least one cluster contains enough of its images: the accuracy expected from the images of the point inside that cluster must be at least λ times the accuracy expected from all its images (λ = 0.7 in the paper). The accuracy measure uses the baselines and the image resolutions at the point. Add images to clusters until the required share of points is covered; this makes clusters overlap.
6. Repeat 4 and 5 until both hold (adding can break the size limit).
7. Run stereo per cluster. Merge with two out-of-core filters: a quality filter (keep, among duplicates of a surface from several clusters, the points from the cluster that sees it best) and a visibility filter (remove points that conflict with the depth of other clusters).

## What we take

Our depth maps are per reference image, not per cluster, so the stereo itself needs no clustering. The grouping question of pxc-diy0 is the same one, though: which images are held together in one depth task, under a memory limit, without losing neighbours.

- **State the grouping as constraints, like the paper.** Size: a group's working set (reference images, their neighbours' pyramids, the depth layers) fits the task's memory share. Coverage: every reference image has, inside its group, the neighbours it would have chosen from the whole block, or enough of them. Compactness: neighbours shared by many reference images are loaded once. The plan's "neighbour working sets (up to 16 tried)" is the size side; the coverage side should be checked and reported per image (how many of its preferred neighbours the group held), or a group border silently costs depth quality.
- **Where we would do better.** (a) The paper's coverage test uses the sparse points; we have, after C4, the work volume and per-image neighbour scores, which is a finer measure. (b) Normalised cuts need an eigen-solve (`shi2000-normalized-cuts`); multilevel partitioning (`karypis1998-multilevel-partitioning`, already used for the view graph) gives balanced parts faster and deterministically. (c) The paper lets clusters overlap by copying images; for depth tasks the overlap is only in the neighbour role (an image is reference in exactly one group and may be neighbour in several), which costs reads, not results.
- **The fixed limit is a symptom.** The reference's groups of at most 50 cameras are a fixed count (dense §5.10). By the project's rule the limit follows the machine: α is computed from the memory estimate, and a test uses a small α.

## Pitfalls

- Results at cluster borders differ from the single-run result unless every pixel's neighbours are all present; the coverage ratio λ < 1 accepts a loss by design. Our gate row `tiled_depth_matches_whole_image_depth` is about tiles of one image; grouping needs its own statement (same neighbours, same result).
- The accuracy measure assumes points; in areas with no sparse points (textureless, water) nothing constrains the clustering, and images that only see such areas can be dropped as redundant.
- The merge filters are specific to patch-based stereo output.

_Written from the open copy (section 3 for the clustering, section 4 for the filters)._
