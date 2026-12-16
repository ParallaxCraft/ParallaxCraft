#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Fusion of filtered depth maps (plans/fv/platform.md §3.3 row `parallaxcraft-fusion`;
//! plans/fv/dense.md §5.11). It has the dense cloud of MVP-C6: point fusion driven by the depth
//! samples, with the M4-04 parts behind the same interface and the same product schema
//! (`parallaxcraft_artifact::dense_cloud`): tiles with border zones, cross-tile thinning, the
//! GPU kernel. MVP-C8 adds the volume fusion and the surface here.
//!
//! The crate does no file, artifact, or network access and builds for `wasm32`: the task
//! adapter in `parallaxcraft-pipeline` reads the filtered maps and the photos and gives typed
//! data through [`cloud::FusionSource`].
//!
//! # Inputs
//!
//! The published interface of the depth stage only (dense §5 "Interfaces"): the filtered maps
//! at the chosen size with their view headers and physical-image ids.
//! The depth of a sample is camera z of its view; each sample is lifted through the view of its
//! header ([`parallaxcraft_mvs::filter::SampleMap`]). The local-plane lookup and the geometric
//! evidence test are those of `parallaxcraft-mvs` ([`parallaxcraft_mvs::filter::evidence`]),
//! with the depth stage's own rules; fusion has no second lookup. With the C6 step setting
//! `refilter` (the default) the maps pass the second depth filter ([`refilter`]) first.
//!
//! # Method
//!
//! **Cell size** ([`lattice`]; "Grid"). The footprint is the mean axial pixel footprint (depth ÷
//! the focal length in pixels) of the valid samples of every planned map at the chosen size whose
//! point lies in the work volume; the cell is that footprint ÷ √(density/100) (DP-035), and it is
//! the stated point spacing of the cloud. Measured on `phone-28` (pxc-5x1m, the reference run's
//! own maps): the former cell, the median over the volume bins of the per-bin median footprint
//! with the slant term, was 1.74 × this one; this one gives 42 % more points and lies closer to
//! the reference's surface (median 0.78 against 0.93 of its cells). The lattice has its origin at
//! the lower corner of the work volume and its axes along the box axes; the cells are its nodes.
//!
//! **Samples** ([`cloud`], step 1). Every valid owner sample of every physical image, in the
//! stable physical-image order, is lifted to the internal frame. A sample outside the work
//! volume gives nothing. Its hole weight is (1 + its valid 8-neighbours that are continuous with
//! it by the depth stage's continuity rule) / 9, so a sample near a hole has less weight. With
//! several views of one physical image, a place counts only from its owner view (dense §5.10
//! "Virtual views").
//!
//! **Groups** (step 2). Each sample is spread into the 8 cells (nodes) around it with trilinear
//! weights (DP-036); a weight below [`FusionParams::min_trilinear`] gives nothing. In a cell the
//! samples of one physical image are put in groups first, then the image groups across images.
//! A member joins a group only by the seed test: within [`FusionParams::group_plane`] cells of
//! the seed's tangent plane, the seed within as much of the member's, and the normals within
//! [`FusionParams::group_normal_deg`]. The seed is the first member (highest weight; then the
//! lower image), so a chain of samples that each agree with the next is not joined, and no mean
//! is taken across a depth edge or opposed normals. The spatial extent is bounded by the cell's
//! 2 × 2 × 2 cube support. An image group is one sample of the cross-image group: its weighted
//! mean position and normal, with the weight of its sample nearest to the node (so a densely
//! sampled image, or two views of one image, get no more weight). A group whose mean normal is
//! shorter than cos(group_normal_deg), or with an image mean farther than group_plane from the
//! mean plane, cannot be separated at the cell size: it is rejected and counted. Groups are
//! made in a fixed order (node key, then seed order).
//!
//! **Support count** (step 3; "Point confidence"). Each physical image of a group is tested
//! again at the group's final position and normal: the owner view of the point, the local-plane
//! lookup on its ray, and the geometric evidence test with the radius
//! [`FusionParams::support_radius`] cells (the tolerance at the cloud's resolution: the
//! distances along the ray agree within the depth stage's agreement factor × the larger of this
//! radius and the measured sample radius, and the normals within its normal tolerance). A cloud
//! point has no reference view, so distances and normals decide (as for a surface patch). The
//! support count is the number of distinct physical images whose result is "support", 1 to
//! 255, saturating; contributing images that do not support the final point do not count. A
//! group with none gives no point and is counted. Step 6b raises the count by the images outside
//! the group that support the point, step 6c to two where many images agree with it. Under the cap
//! [`FusionParams::max_check_images`] (the C6 step setting `max_check_images`; none by default)
//! a group keeps only that many images, those with the largest sample weight (ties: the lower
//! image index): only they are tested and give colour.
//!
//! **Thinning** (step 4). Over the groups of the 27 nodes around each node. Two groups are
//! compatible (a symmetric test) when their normals are within
//! [`FusionParams::thin_normal_deg`], each lies within [`FusionParams::thin_band`] cells of
//! the other's tangent plane, and their offset along the mean tangent plane is at most
//! [`FusionParams::thin_tangent`] cells. Priority: support count, weight, then the lower group
//! id. A group outside its node's own cell (more than half a cell from the node along a lattice
//! axis) goes first: the trilinear spread gives a surface a group at every node within a cell of
//! it, and the nodes whose groups lie in their own cell still form a layer at least a cell thick
//! along any normal, so they cover it. Then [`FusionParams::thin_rounds`] rounds: round 1 keeps
//! each group with no compatible group of higher priority (a winner), round 2 removes the groups
//! a winner replaces, and each further round decides the groups whose compatible groups of
//! higher priority are decided: the greedy choice in priority order, along chains of as many
//! groups as there are rounds. A group still undecided after the last round is kept; a group is
//! removed only when a compatible group that is kept replaces it. So a chain (A replaces B, B
//! would replace C, A and C not compatible) keeps C; the rule can keep a few extra points, never
//! a hole. Two rounds and no own-cell rule (the rule before pxc-ergc) left noisy surfaces several
//! points a cell² (below).
//!
//! **Colour** (step 5; "Colours"). For each kept point, the mean in linear light over the images
//! that support it (and only those), weighted by the cosine between the point normal and the
//! ray to the camera centre, read bilinearly from the photo reduced to the depth-map size by
//! 2 × 2 box means in linear light ([`colour::linear_level`]) through the physical lens model at
//! that level; stored as 8-bit sRGB. A point with no colour sample is stored grey and counted.
//!
//! **Consensus position** (step 6; pxc-5x1m). Each kept point is tested by the geometric
//! evidence test against every physical image whose owner view sees it, not only the images of
//! its group, with the radius [`FusionParams::refine_radius`]. Each image that supports it gives
//! the offset, along the point normal, from the point to that image's local surface on the
//! point's ray; the point moves by the mean offset (it stays where no image gives one, or where
//! the move would leave the work volume). A lookup that holds a neighbour across a depth edge
//! (sample radius above [`FusionParams::refine_edge_ratio`] × its spread: the radius counts the
//! largest neighbour spacing, the spread leaves it out) gives no offset: it blends two surfaces,
//! and the blend can pass the tolerance, so a point at a step would move between them. Normal,
//! colour and support count stay. A point of one map thus moves to the consensus of the maps that
//! agree with it, the role of a second depth filter, for one evidence test per point and image,
//! on the CPU after either variant of steps 1 to 5.
//!
//! Measured on `phone-28` with the reference run's own depth maps (pxc-5x1m; distances to the
//! reference's surface in its cloud cells): without step 6 our points lie at 0.78 (median), 2.38
//! (90 %), 85 % within 2; with it 0.55, 1.91, 91 % (the reference's own cloud: 0.55, 2.34, 87 %).
//! Variants not kept: no edge test (0.52, 1.84, 92 %, but points between the two faces of a step);
//! a band of one cell with the point's own estimate as a term (0.71); every supporting image as
//! the support count (2.6 × more points of support 2 or more, less accurate); a window of 1 cell
//! (0.56, 1.96, 90 %).
//!
//! **Support of every image** (step 6b; pxc-d09j). Step 3 tests only the images of a point's group,
//! and a surface that the images see with normals or depths a little apart falls into groups of
//! one image each: on `gopro-415` more than half the points had support 1, though 20 images on
//! average supported them by the test of step 3. So in the pass of step 6 each image whose owner
//! view sees the point is also asked the test of step 3 (radius [`FusionParams::support_radius`],
//! the same lookup as step 6), and the support count becomes at least the images that support the
//! point less two (at most the cap `max_check_images`). A lookup in a map that gave the point no sample is a looser test than a sample
//! in its group: on `phone-28`, our maps, points of one image's group that 2 or 3 images support
//! lie 10.9 and 5.7 % far, those of group support 2 and 3 6.4 and 2.7 %; less two, the promoted
//! points lie no farther than the group's of the same count (4 to 5 images: 2.6 %; 6 to 9: 0.8 %,
//! against 1.0 % for group support 4 and 5). The old count is an internal trial switch
//! (`PXC_SUPPORT_COUNT=group`).
//!
//! Measured offline from one run's points (exact distances to the reference's mesh, the share of
//! its area that points of support 2 or more land on, after the vote; far share in brackets; the
//! reference's cloud: 0.625 (34.7 %) on the box of `gopro-415`, 0.601 (2.28 %) on `phone-28`):
//!
//! | Support count, vote ratio | `gopro-415` 4-unit box, the reference's maps | the box, our maps | `phone-28`, our maps | `phone-28`, the reference's maps |
//! | --- | --- | --- | --- | --- |
//! | The group's, 4 (before) | 0.479 (19.0 %) | 0.498 (28.7 %) | 0.647 (2.42 %) | 0.548 (0.46 %) |
//! | Every image's, 4 | 0.551 (21.1 %) | 0.547 (29.5 %) | 0.668 (3.05 %) | 0.604 (0.75 %) |
//! | Every image's less one, 4 | 0.533 (21.1 %) | 0.539 (29.4 %) | 0.651 (2.44 %) | 0.562 (0.48 %) |
//! | Every image's less two, 4 | 0.524 (21.1 %) | 0.534 (29.5 %) | 0.648 (2.26 %) | 0.551 (0.41 %) |
//! | **Every image's less two, 3** | 0.544 (22.0 %) | 0.551 (30.3 %) | 0.650 (2.30 %) | 0.556 (0.46 %) |
//! | Every image's less two, 2 | 0.566 (23.1 %) | 0.571 (31.3 %) | 0.653 (2.36 %) | 0.562 (0.55 %) |
//!
//! The runs of the method give the same as these rows: `phone-28` coverage 0.651 (2.30 %) on our
//! maps and 0.556 (0.46 %) on the reference's, the box 0.544 (22.0 %).
//!
//! Less two at the vote ratio 3 is level or better on both `phone-28` inputs and gains 6.5 points
//! of each box; counting every image gains more on the box but adds far points on `phone-28`.
//!
//! **See-through vote** (step 7; pxc-rb6k; always on, `see_through` is an internal C6 control). Two
//! or three images can agree on a wrong depth, and then every test of steps 2 to 6 holds. The
//! other images still look past such a point to the surface behind it. So each point of support
//! 2 or more asks every physical image whose owner view sees it for its depth at the nearest
//! pixel: within [`FusionParams::see_agree`] of its pixel footprints of the point the image
//! agrees; more than [`FusionParams::see_behind`] footprints behind it, there and at every depth
//! of the 3 × 3 pixels around, the image sees through the point (at a depth edge one pixel alone
//! may show the background beside the point's own surface). The gap is measured along the point's
//! normal ([`FusionParams::see_gap`], below). A point that images see through stays only when
//! those that agree are more than [`FusionParams::see_ratio`] × them, or when at least
//! [`FusionParams::see_keep`] images agree (below). A nearer depth or a hole says nothing. The images' depth is that from before the second depth filter, its holes
//! filled from the coarser levels: the filter takes away the pixels that disagree, and with them
//! the votes.
//!
//! Measured on `phone-28` at 1/2 (pxc-rb6k; `xtask measure c6`, main bd7b283; points of support
//! 2 or more: the share farther than 2.5 of the reference's cells from its surface, the rest in
//! millions, the share of that surface they land on; then the share of the reference's points
//! within 2 cells of ours):
//!
//! | Input, rule | Far | Correct | Ruler coverage | Coverage |
//! | --- | --- | --- | --- | --- |
//! | The reference's cloud | 2.69 % | 6.92 M | 0.615 | |
//! | Our maps, no vote | 3.60 % | 7.79 M | 0.643 | 92.7 % |
//! | Our maps, the vote | 2.63 % | 7.27 M | 0.625 | 92.6 % |
//! | Our maps, ratio 2 | 2.69 % | 7.34 M | 0.627 | 92.6 % |
//! | Our maps, ratio 3 | 2.48 % | 7.01 M | 0.615 | 92.5 % |
//! | Our maps, the nearest pixel alone (1.5, 3, ratio 2), points of one image too | 2.75 % | 7.05 M | 0.625 | 91.3 % |
//! | Our maps, the filtered maps vote (2, 3, ratio 2) | 3.54 % | 7.77 M | 0.643 | 92.7 % |
//! | The reference's maps, no vote | 1.19 % | 6.99 M | 0.598 | 98.1 % |
//! | The reference's maps, ratio 2 | 0.70 % | 6.57 M | 0.582 | 98.1 % |
//! | The reference's maps, ratio 3 | 0.63 % | 6.25 M | 0.570 | 98.1 % |
//!
//! These rows divide by the cell of another project of the reference (0.0017957). With its own
//! cell (0.0019415, pxc-9i0e) the default reads 2.93 -> 2.11 %, 7.84 -> 7.31 M, 0.648 -> 0.629 and
//! 93.8 -> 93.7 %; the reference's cloud 2.14 %, 6.96 M and 0.617.
//!
//! `see_behind` went from 2 to 1.5 footprints when the depth maps got less noisy (pxc-fsyc). Far,
//! correct and ruler coverage on the maps of main 784a232 with every pixel of the second filter
//! supported within `±5tD` (a trial of [`refilter`]'s rule, its mean over `±10tD`); the reference's
//! cloud 2.25 %, 7.06 M, 0.594. Behind by 2: 2.25 %, 9.07 M, 0.646; by 1.5: 2.22 %, 9.03 M, 0.644.
//! Not kept: agree within 1: 2.21 %, 8.99 M, 0.644, but it costs almost twice the correct points on
//! the reference's maps; ratio 3: 2.19 %, 8.96 M, 0.642; the points with at most 2 agreeing images
//! that step 6 moves by more than 0.15 cells dropped too: 2.16 %, 9.00 M, 0.642 (one more rule,
//! and its length in cells would fall on far, coarse surface).
//!
//! The vote costs near points too, five to six for each far one. Not kept: the points of support 2
//! or more in pieces of fewer than 300 (touching cubes of 1.5 cells) dropped instead: 2.78 %,
//! 7.63 M, but ruler coverage 0.564, since thin surface lies in small pieces too. The reference's
//! share is low in part because its own maps made the surface it is measured on: a second run of
//! it at the same settings has 3.3 % on that surface.
//!
//! **The gap along the normal** (pxc-hogd; method values, not settings: owner, 2026-12-12). The
//! vote first measured the gap along the image's depth axis. An image that sees the surface at a
//! slant then reads a small offset of a point from its surface as a long gap along its ray (an
//! offset `e` along the normal is `e / cos` along the ray) and sees through points that lie on the
//! surface. On `gopro-415`, walked past ground and walls at a slant, the vote took 75 M of 125 M
//! points of support 2 or more on the reference's maps, and the share of images that see through a
//! point hardly told far points from near ones (far 13 to 40 % in every band). Now the gap is the
//! part of the depth gap along the point's normal, the cosine at least
//! [`FusionParams::see_cos_floor`]; on a facing view the two agree. Measured offline on a 4-unit
//! box of `gopro-415` on the reference's maps and on `phone-28` on both maps (points of support 2
//! or more: far share and ruler coverage; the reference's cloud 34.7 %, 0.625 on the box and
//! 2.28 %, 0.601 on `phone-28`):
//!
//! | Rule | `gopro-415` box | `phone-28`, our maps | `phone-28`, the reference's maps |
//! | --- | --- | --- | --- |
//! | Along the axis, ratio 2.5 (the first rule) | 14.9 %, 0.198 | 2.32 %, 0.643 | 0.39 %, 0.538 |
//! | Along the axis, ratio 1 | 22.6 %, 0.364 | 2.47 %, 0.648 | |
//! | Along the normal, ratio 2.5 | 23.0 %, 0.429 | 2.40 %, 0.646 | 0.51 %, 0.551 |
//! | **Along the normal, ratio 4** | 21.3 %, 0.397 | 2.32 %, 0.641 | 0.42 %, 0.540 |
//! | Along the normal, ratio 6 | 19.7 %, 0.359 | 2.27 %, 0.637 | 0.40 %, 0.531 |
//! | Cosine at least 0.3, ratio 4 | 19.4 %, 0.328 | 2.29 %, 0.640 | 0.41 %, 0.537 |
//! | Along the axis, no see-through past 60° from the normal, ratio 6 | 19.5 %, 0.397 | 2.32 %, 0.642 | 0.41 %, 0.531 |
//!
//! On `phone-28` every rule lies on one line of far share against coverage; on `gopro-415` the
//! gap along the normal moves the line. The default keeps `phone-28`'s far share on our maps (level
//! with the reference's) and its coverage on the reference's maps, and doubles the box's coverage.
//! With step 6b the ratio is 3 (its table).
//! [`SeeGap::Depth`] keeps the first rule for trials; no step setting reaches it.
//!
//! **Many images that agree** (pxc-l8wd). The vote guards against a few images that agree on a
//! wrong depth. A set of many photos close together (`gopro-415`, a walk with a video camera)
//! sees one place in hundreds of images: a point there has some 45 images that agree with it,
//! and some 37 others that see through it, most of them (68 %) at a pixel whose depth the image
//! did not measure but filled from its coarser levels, which skip thin parts. The ratio then took
//! points that lie as close to the surface as those it kept. So a point that at least
//! [`FusionParams::see_keep`] images agree with stays. On the 4-unit box of `gopro-415` (one run
//! of the vote with every image's details, scored offline against the reference's mesh: the
//! points the ratio drops, by how many images agree), the share of them past 10 cells is 1 to 2 %
//! below 16 agreeing images on the reference's maps (4 to 6 % on ours) and 0.0 to 0.8 % from 16
//! on (0.1 to 2.5 % on ours, falling as more images agree; the points the vote keeps: 0.4 %,
//! 1.0 %). `phone-28` has no point that 16 images agree
//! with: its clouds do not change. Measured offline as the table of step 6b (points of support 2
//! or more; the reference's cloud 0.625 (34.7 %) on the box):
//!
//! | Rule (ratio 3) | Box, the reference's maps | Box, our maps | `phone-28`, both maps |
//! | --- | --- | --- | --- |
//! | No vote | 0.867 (26.2 %) | 0.859 (33.7 %) | 0.894 (0.78 %), 0.934 (2.52 %) |
//! | The ratio alone (before) | 0.800 (22.0 %) | 0.779 (30.3 %) | 0.878 (0.46 %), 0.929 (2.30 %) |
//! | **At least 16 agree stay** | 0.846 (26.2 %) | 0.844 (33.3 %) | unchanged |
//! | At least 8 agree stay | 0.853 (26.4 %) | 0.851 (33.6 %) | 0.879 (0.46 %), 0.929 (2.31 %) |
//! | At least 32 agree stay | 0.833 (25.2 %) | 0.827 (32.3 %) | unchanged |
//! | No see-through from a filled pixel at the nearest one | 0.855 (24.3 %) | 0.824 (31.9 %) | 0.892 (0.60 %), 0.933 (2.43 %) |
//!
//! The whole of `gopro-415` (`xtask measure c6`; ruler coverage and far share in the reference's
//! cloud cell): the reference's maps 0.517 (10.0 %) -> 0.543 (16.3 %), our maps 0.541 (19.3 %) ->
//! 0.568 (25.8 %); the reference's cloud 0.571 (33.8 %). The stage's time does not change (our
//! maps 2,029 -> 2,019 s).
//!
//! Not kept either (all on the ratio's line of far share against coverage, or below it): the
//! bands of agree and behind at least 1, 2 or 3 cells wide, behind by 3 or 5 footprints, no votes
//! from images that see the point at a graze or from its back side, no votes from images much
//! finer than the cell. Filled pixels that see through are not dropped: on `phone-28` they take
//! far points too.
//!
//! **Many images that agree support a point** (step 6c; pxc-8nnu). Uses consume points of support
//! 2 or more, and the ruler counts only them, as the reference's cloud leaves out its points of
//! one view. On the whole of `gopro-415` (the reference's maps) the reference's cloud covers 7.6 %
//! of its surface's area that our points of support 2 or more do not, and on 5.2 of those our
//! points of support 1 lie near: points of one image's group that the test of step 3 rejects in
//! the other images (their normals a little apart) though many of them agree with the depth. Our
//! points of support 1 there lie 72.3 % near the reference's surface (its own cloud 66.2 %), on
//! `phone-28` 96.1 % (the reference's maps) and 88.8 % (ours) against 99.5 % and 97.7 % of
//! support 2 or more: few images that agree mark the far ones there. So in step 7's pass a point
//! of support 1 that at least [`FusionParams::see_support`] images agree with, more than
//! [`FusionParams::see_ratio`] × those that see through it, counts as supported by two. Measured
//! offline on one run's points of every tile, the vote's counts of each (ruler coverage, far
//! share; the whole set: the ruler of `xtask measure c6`, which this run's judge gives to the
//! digit before the rule; the box and `phone-28`: the share of the reference's area of support 2 or
//! more that near points land on, as the tables above):
//!
//! | Agree at least, ratio | `gopro-415` whole, the reference's maps | Box, the reference's maps | Box, our maps | `phone-28`, the reference's maps | `phone-28`, our maps |
//! | --- | --- | --- | --- | --- | --- |
//! | None (before) | 0.5434 (16.34 %) | 0.8457 (26.20 %) | 0.8440 (33.25 %) | 0.87844 (0.458 %) | 0.92873 (2.302 %) |
//! | 8, 3 | 0.5779 | 0.8611 (26.10 %) | 0.8514 (33.00 %) | 0.88118 (0.482 %) | 0.92924 (2.320 %) |
//! | 9, 3 | 0.5738 | | | 0.87945 (0.467 %) | 0.92892 (2.304 %) |
//! | **10, 3** | 0.5708 (16.36 %) | 0.8582 (26.13 %) | 0.8503 (33.05 %) | 0.87879 (0.461 %) | 0.92880 (2.297 %) |
//! | 10, 6 | 0.5625 | 0.8548 (26.14 %) | 0.8488 (33.06 %) | 0.87874 (0.459 %) | 0.92879 (2.296 %) |
//! | 8, none sees through | 0.5563 | 0.8529 (26.15 %) | 0.8482 (33.07 %) | 0.8804 (0.46 %) | 0.9291 (2.30 %) |
//! | Every point of support 1 | 0.6612 | 0.9267 (26.27 %) | 0.8855 (33.52 %) | 0.9898 (1.91 %) | 0.9631 (4.27 %) |
//!
//! The reference's cloud: 0.5711 (33.8 %) on the whole set, 0.625 (34.7 %) on the box. At 10
//! images and the vote's ratio the whole set rises to the reference's level (9.2 M points, 83.2 %
//! of them near) and `phone-28` is level on both maps; 8 or 9 images gain more on `gopro-415` but
//! add far points on `phone-28`.
//!
//! **Order and bytes** (D24). Samples are sorted by cube with a stable sort, groups are made by
//! node key, and every sum runs in that fixed order, so the bytes do not depend on threads or on
//! the order in which images are read. The points are in node order, then group order. The
//! threads of the task take images (samples, support, colour), ranges of nodes (groups, joined
//! in node order) and candidates (each thinning round reads only the round before it).
//!
//! **Resolution of the support count.** The count is tested at the cloud cell: support needs
//! the distances along the ray within the depth stage's agreement factor (2, DP-020) × max(one
//! cell, the measured sample radius), and normals within its normal tolerance (45°).
//!
//! # Start values
//!
//! The subplan gives no numbers for these (dense §10: the MVP package sets a working start value
//! of its own on the synthetic scenes; M4 confirms or replaces it against truth). All are
//! computation inputs in [`FusionParams::canonical`]:
//!
//! | Value | Start | Reason |
//! | --- | --- | --- |
//! | density | 100 % | Our default (D14.4): the cell is the mean axial footprint, about one point per depth sample footprint |
//! | group_plane | 1.5 cells | Above the depth noise of the synthetic plane scenes at the cell size; a step of 1.5 cells or more is two surfaces |
//! | group_normal_deg | 30° | Normals of one surface from different maps agree within ~10° on the synthetic scenes; opposed and crossing surfaces are far apart |
//! | min_trilinear | 0.01 | A sample in the far corner of the support adds nothing but noise |
//! | support_radius | 1 cell | The resolution of the cloud |
//! | thin_band | 1.5 cells | As group_plane: the two layers of cells that a surface crosses |
//! | thin_tangent | 0.75 cell | Points closer than a cell along a surface are one place. Points a cell² of synthetic planes turned against the lattice (pxc-ergc): 1.0 to 1.63 at 0.5, 0.86 to 1.0 at 0.75, 0.52 to 0.67 at 1 (with holes) |
//! | thin_rounds | 6 | The longest chain the greedy choice follows (2 to [`lattice::HALO`]; a tile reads that many node layers around it). Points a cell² of the noisy plane test (depth noise ±1.5 % of the depth, turned) and of planes with a footprint of depth noise and 10° of normal noise: 2 rounds 1.75 and 3.2–3.8; 6 rounds with the own-cell rule 0.92 and 1.45–1.75; 4 rounds 1.51–1.77; mean distance to the plane 0.25 cell against 0.28 |
//! | thin_normal_deg | 45° | The depth stage's normal agreement |
//! | max_samples | 120 million | About 4 GB for one task; more is refused with the reason, never made coarser without notice |
//! | max_cells_per_axis | 2²⁰ | Lattice keys fit in 64 bits |
//! | colours | on | The C6 step setting: off skips step 5 (no photo is read; the points have no colour); written in the canonical form only when off |
//! | max_check_images | none | The C6 step setting: the most images that check one point (1 to 255); written in the canonical form only when set |
//! | refine_radius | 2.5 cells | Step 6: a window of ±5 cells along the ray at the agreement factor 2, the width over which the reference run averages its maps; measured better than 1 cell on `phone-28` (pxc-5x1m) |
//! | refine_edge_ratio | 1.5 | Step 6: a 2-cell step gives a ratio of about 2.2 at the cell size; noise and slant, which space every neighbour, about 1; 2.0 let a point fall between the faces of a step |
//! | see_through | on | The C6 step setting: step 7; this and its three values are written in the canonical form only when on |
//! | see_agree, see_behind | 1.5, 1.5 footprints | Step 7: measured on `phone-28` (above; 2 footprints behind until pxc-fsyc); 3 footprints behind: 2.70 % far, 7.26 M at ratio 3; agree within 2: 2.57 %, 7.19 M at ratio 3 |
//! | see_keep | 16 images | Step 7: a point that this many images agree with stays (the table of many images that agree) |
//! | see_support | 10 images | Step 6c: a point of support 1 that this many images agree with, more than `see_ratio` × those that see through it, counts as supported by two (its table) |
//! | see_ratio | 3 | Step 7: the table of step 6b (4 with the support of the group alone, the table of the gap along the normal; 2.5 with the gap along the axis, between the values 2 and 3 of the first table) |
//! | see_gap | normal | Step 7 measures the gap along the point's normal (`depth`: along the image's axis, the first rule, for trials); written in the canonical form with the vote |
//! | see_cos_floor | 0.1 | Step 7 under `see_gap = normal`: the least cosine of a ray to the normal, so a ray along the surface still counts a tenth of its gap; 0.3 in the table above |
//!
//! The method is written from the plan and these papers, not from any implementation (D7, D10):
//! Curless and Levoy 1996 (weighted integration of range samples), Merrell et al. 2007
//! (visibility-based fusion of depth maps), Schönberger et al. 2016 (geometric consistency).
//!
//! # Not in this version
//!
//! Fusion while depth runs: a tile waits for every batch of the second depth filter, since the
//! tiles are sized from their census (M4-04). Tiles with cross-tile thinning are in
//! [`lattice::Tile`]; the octree with levels of detail is in `parallaxcraft-pointcloud`.
//!
//! # On the GPU
//!
//! The point fusion has a GPU variant, the kernel `fusion.points` ([`gpu`], feature `gpu`;
//! plans/speed.md §S4 "C6 dense cloud"): the same method within the band of its check row, with
//! the global order on the CPU.

pub mod cloud;
pub mod colour;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod lattice;
pub mod params;
pub mod refilter;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;
pub mod volume;

pub use params::{FusionParams, KERNEL, SeeGap};

/// A fusion input or request that cannot give a result.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FusionError {
    /// An input the kernel cannot use.
    #[error("the fusion cannot use its input: {0}")]
    Input(String),
    /// The request does not fit the resource limits: the reason says what to change.
    #[error("the request is too large: {0}")]
    TooLarge(String),
    #[error("cancelled")]
    Cancelled,
}

#[cfg(test)]
mod tests;
