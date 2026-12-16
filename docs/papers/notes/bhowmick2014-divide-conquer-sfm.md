# Bhowmick, Patra, Chatterjee, Govindu, Banerjee, Divide and conquer: efficient large-scale structure from motion using graph partitioning (ACCV 2014)

- **DOI:** 10.1007/978-3-319-16808-1_19 · **Link:** https://doi.org/10.1007/978-3-319-16808-1_19 (LNCS 9004, pp. 273 to 287; the volume carries the year 2015) · **Open copy:** https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/ACCV_2014/pages/PDF/741.pdf (conference CD copy)
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.5 (partition-and-merge row, R1) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Splits a big image set into well-connected groups by cutting the match graph, reconstructs each group independently (so in parallel), and then registers the group reconstructions into one frame by using the few images that join groups. The registration uses pairwise epipolar geometry between connecting images and the group cameras, not 3D point correspondences, which makes it work when two groups share few points.

## Method

1. Match graph: nodes are images; edge weights are visual similarity scores from a vocabulary tree (the paper keeps the 80 most similar images per image). For organised captures the split can be planned by hand.
2. Partition with the multi-way normalised cut. The image pairs on cut edges are candidate connecting images.
3. Choose connecting images: for each candidate, drop outgoing edges whose epipolar geometry is weak (see the test in step 6); if fewer than T (typically 60 %) of its original out-edges remain, drop the image as a connector; compute the mean similarity of its remaining out-edges; keep it as a connector where the cut edge's similarity exceeds the means of the two images it joins.
4. Reconstruct each group with a standard incremental pipeline and bundle adjustment.
5. Relative scale between two groups A and B: for each connecting camera k, estimate its pose in A's frame and in B's frame from epipolar relations with the group cameras that see common features. For one camera i of A, the relations are R_ik = R_Ak R_Ai^T... (relative rotation from the essential matrix) and a translation direction t_ik ∝ T_Ak − R_ik T_Ai. Average rotations by the geodesic mean; solve T_Ak by least squares on the cross-product constraints (normalised by the distance). With the camera centres of the connectors in both frames, the scale is the median over pairs of connectors of (distance in B) / (distance in A).
6. Reject an essential matrix, and its translation direction, if the ratio σ2 / σ1 of its two non-zero singular values is below 0.95 (a good essential matrix has equal singular values).
7. After scaling A, the rest is a rigid transform: R_AB = mean over k of R̂_Bk^T R̂_Ak; T_AB = a robust (L1) average over k of the difference of the translations (equation 13 of the paper), scaled by the relative scale.
8. Register globally starting from the largest group as the seed, adding connected groups one by one; the paper then refines with bundle adjustment.

## What we take

The partition-and-merge engine of `plans/fv/sparse.md` §5.5: cut the view graph weighted by shared tracks (not vocabulary-tree scores; we have tracks), a size limit chosen by trial T-SFM-0, overlapping sub-models, similarity transforms from shared cameras and points, solved together (not one by one from a seed, to avoid accumulating error), then track merging, re-triangulation, global adjustment. From this paper we take the idea of using epipolar constraints of connecting images where point overlap is thin, and the σ2/σ1 test for an unreliable essential matrix. Chen et al. 2020 and Zhu et al. 2018 refine the same idea.

## Pitfalls

- The equal-singular-value test needs a calibrated essential matrix; with a wrong focal length it rejects good pairs.
- Sequential registration from a seed accumulates scale and rotation error along chains; the plan solves all transforms together.
- Scale from camera-centre distances fails when the connectors are nearly collinear or few (needs at least two connectors; three or more for a robust median).
