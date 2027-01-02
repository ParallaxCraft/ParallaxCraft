# Scoreboard: each function against the reference run on `phone-28`

Each function against the reference run, by `cargo xtask scoreboard` (bead pxc-mvkw; do not edit above the kept line): 6 of 12 compared rows ahead. How to read the numbers: [About these numbers](#about-these-numbers), below the tables.

- Reference: two runs on NVIDIA GeForce RTX 4090, 192.6 s in total with 32 CPU threads and 260.1 s with 6.
- Ours, gpu: linux 32 cores, 1-minute load average 3.82 at the start, 0.1.0 release, status ok, scratch empty.

## Time

| Function | Reference, 32 threads (the bar) | Ours, gpu | Verdict | Reference, 6 threads (shown) |
| --- | --- | --- | --- | --- |
| C1 ingest | 0.40 s | 0.70 s, ×1.7; CPU | behind on time (×1.7) | 0.40 s |
| C2 features and matching + C3 orientation at 1/4 | 52.1 s (19 s of it the first GPU use) | 7.36 s (match 4.58 s, orient 2.78 s), ×0.1; GPU+CPU | ahead | 45.4 s (38 s of it the first GPU use) |
| C4 model frame | 0.20 s | 0.06 s, ×0.3; CPU | ahead | 0.20 s |
| C5 depth maps | 47.2 s (one of its 27 maps made on the CPU held it up) | 14.8 s, ×0.3; GPU | ahead | 23.8 s (all maps on the GPU) |
| C6 dense cloud | 26.9 s (inferred) | 27.7 s, ×1.03; GPU | behind on time (×1.03) | 66.4 s (inferred) |
| C7 confidence threshold | 0.40 s | a saved value | ahead (a saved value: no stage, no time of its own) | 1.00 s |
| C8 surface | 42.8 s | 47.7 s, ×1.1; GPU | behind on time (×1.1) | 87.1 s |
| C9 decimation | 1.31 s | 0.01 s | not compared (no face to remove on either side at this budget) | 2.26 s |
| C10 orthomosaic | 18.2 s | 14.3 s, ×0.8; GPU | ahead | 27.6 s |
| C11 points export | 1.40 s | 4.16 s, ×3.0; CPU | behind on time (×3.0) | 3.21 s |
| C12 cameras export | 0.21 s | 0.35 s, ×1.7 | behind on time (×1.7) | 0.21 s |
| C13 raster export | 0.56 s | 1.09 s, ×1.9; CPU | behind on time (×1.9) | 1.36 s |
| C13 surface export | — | 4.50 s; CPU | no reference step | — |
| Whole workflow | 192.6 s | 89.6 s, ×0.5 | ahead | 260.1 s |

## Result

| Function | Measure | Reference | Ours, gpu |
| --- | --- | --- | --- |
| C1 ingest | eligible images | 28 | 28 (+0 %) |
| C2 features and matching + C3 orientation at 1/4 | oriented images | 27 | 28 (+4 %) |
| C2 features and matching + C3 orientation at 1/4 | tie points | 9,825 | 10,611 (+8 %) |
| C2 features and matching + C3 orientation at 1/4 | pair 5370-5372 verified (1: yes; ours only) | — | 1 |
| C2 features and matching + C3 orientation at 1/4 | adjusted f (px) | 6102.0 | 6114.9 (+0 %) |
| C2 features and matching + C3 orientation at 1/4 | reprojection RMS (px, ours only) | — | 2.9441 |
| C2 features and matching + C3 orientation at 1/4 | camera centres vs the reference, RMS share of the extent | — | 0.052 % |
| C2 features and matching + C3 orientation at 1/4 | camera rotations vs the reference, RMS (°; information) | — | 0.1518 |
| C2 features and matching + C3 orientation at 1/4 | photos whose rotation differs from the reference's beyond our own uncertainty (ours only) | — | 0 |
| C2 features and matching + C3 orientation at 1/4 | rotation difference in units of our own sigma, median over photos (ours only; 1.54 if the reference had no error) | — | 2.2409 |
| C2 features and matching + C3 orientation at 1/4 | weakly tied photos: rotation sigma over 4 × the median (ours only) | — | 2 |
| C5 depth maps | correct depth samples | 14,721,444 | 17,389,508 (+18 %) |
| C5 depth maps | reference surface covered by correct samples | 64.2 % | 65.1 % |
| C5 depth maps | share of the depth samples that are correct | 91.6 % | 95.0 % |
| C5 depth maps | depth maps | 27 | 28 (+4 %) |
| C5 depth maps | valid share of a depth map (mean) | 19.7 % | 23.1 % |
| C6 dense cloud | correct points of two or more views | 7,056,077 | 8,997,401 (+28 %) |
| C6 dense cloud | reference surface covered by correct points | 59.4 % | 64.1 % |
| C6 dense cloud | share of the points of two or more views that are correct | 97.7 % | 97.8 % |
| C6 dense cloud | dense points that two or more views support | 7,262,555 | 8,009,879 (+10 %) |
| C6 dense cloud | dense points, all | 11,831,705 | 14,326,531 (+21 %) |
| C6 dense cloud | dense points per valid depth sample | 0.7305 | 0.7260 (-1 %) |
| C6 dense cloud | cloud groups rejected as inseparable (ours only) | — | 85 |
| C6 dense cloud | cloud groups rejected as unsupported (ours only) | — | 569,770 |
| C6 dense cloud | cloud groups thinned away (ours only) | — | 27,994,079 |
| C8 surface | on its maps: our vertices within 2 cells of its surface (bar 95 %) | — | 95.7 % |
| C8 surface | on its maps: surface area (its project's units²; bar 90 % of its) | 56.6824 | 52.1899 (-8 %) |
| C8 surface | on its maps: share of the faces in the largest part (bar 95 %) | 99.7 % | 99.7 % |
| C8 surface | on its maps: its vertices within 2 cells of our surface (no bar) | — | 96.5 % |
| C8 surface | on its maps: share of our surface's area within 2 cells of its surface (no bar) | — | 83.3 % |
| C8 surface | on its maps: share of its surface's area within 2 cells of ours (no bar) | — | 76.0 % |
| C8 surface | on our maps: surface area (its project's units²; bar 90 % of its) | 56.6824 | 54.3150 (-4 %) |
| C8 surface | on our maps: share of the faces in the largest part (bar 95 %) | 99.7 % | 99.2 % |
| C8 surface | on our maps: our vertices within 2 cells of its surface (shown: its surface is made from its own maps) | — | 89.5 % |
| C8 surface | on our maps: its vertices within 2 cells of our surface (no bar) | — | 93.0 % |
| C8 surface | on our maps: share of our surface's area within 2 cells of its surface (no bar) | — | 74.4 % |
| C8 surface | on our maps: share of its surface's area within 2 cells of ours (no bar) | — | 70.8 % |
| C8 surface | surface area of the full run inside the reference's region (reference units²; bar 90 % of its) | 48.3300 | 45.7701 (-5 %) |
| C8 surface | share of the faces in the largest part (ours only; bar 95 %) | — | 99.4 % |
| C8 surface | surface area of the full run, whole (reference units²) | 48.3300 | 48.7629 (+1 %) |
| C8 surface | surface faces (no quality measure) | 1,319,240 | 1,904,792 (+44 %) |
| C8 surface | surface parts (ours only) | — | 296 |
| C8 surface | voxels known (ours only) | — | 8,719,280 |
| C8 surface | voxels unknown in stored bricks (ours only) | — | 692,934 |
| C8 surface | voxels ambiguous (ours only) | — | 0 |
| C9 decimation | faces after decimation (the surface's own) | 1,319,240 | 1,904,792 (+44 %) |
| C10 orthomosaic | on its surface and pixel: pixels coloured from a photo | 14,639,251 | 14,594,822 (-0 %) |
| C10 orthomosaic | on its surface and pixel: pixels coloured from the same photo as its | — | 86.1 % |
| C10 orthomosaic | on its surface and pixel: colour difference to its, median (of 255) | — | 10.3333 |
| C10 orthomosaic | on its surface and pixel: colour difference to its, 90 % (of 255) | — | 34.3333 |
| C10 orthomosaic | orthomosaic frame width (px; another plan direction than its) | 4,870 | 4,747 (-3 %) |
| C10 orthomosaic | orthomosaic frame height (px; another plan direction than its) | 6,258 | 4,917 (-21 %) |
| C10 orthomosaic | orthomosaic pixel size (reference units; another plan direction than its) | 0.000897867 | 0.001233739 (+37 %) |
| C10 orthomosaic | orthomosaic observed area (reference units²) | — | 24.0090 |
| C10 orthomosaic | orthomosaic covered share (ours only) | — | 67.6 % |

## The second set: `phone-42-checker` against the board's truth

The same workflow on the 42 photos of `fixtures/phone-42-checker` (24 MP), judged against its printed board of known geometry (9 × 6 inner corners, 25.0 mm squares, flat): the corners measured in 18 photos and an independent OpenCV calibration on them (`fixtures/phone-42-checker/README.md`; `crates/eval/src/board.rs`). The board plane and the scale come from the corners triangulated in our own C3 product. There is no reference run of this set yet, so no verdict (`cargo xtask scoreboard --checker`, bead pxc-5vuf).

- Ours, gpu-phone-42-checker: linux 32 cores, 1-minute load average 5.55 at the start, 0.1.0 release, status partial, scratch empty.

Partial run (gpu-phone-42-checker), judged: every step gave its result; limits: below_tie_point_limit, observation_set_not_settled.

**Upper bound, not idle (gpu-phone-42-checker): load average 5.55 at the start. No row is ahead.**

| Function | Our time | Measure | Ours |
| --- | --- | --- | --- |
| C2 features and matching + C3 orientation | 88.3 s | photos with the whole board, oriented | 18 |
|  |  | board corners, reprojection RMS (px) | 2.1101 |
|  |  | f against the OpenCV calibration | 1.2 % |
|  |  | principal point against OpenCV's (px) | 7.5591 |
|  |  | camera model against OpenCV's in the board's image region, largest (px) | 20.8676 |
|  |  | board corners, RMS from their plane (mm) | 0.1681 |
|  |  | board corners, RMS from the fitted grid (mm) | 0.2357 |
|  |  | board spacing, rows over columns (1 is right) | 0.9954 |
|  |  | board axes, off the right angle (°) | -0.2098 |
| C5 depth maps | 72.9 s | valid share of a depth map (all maps) | 13.4 % |
|  |  | valid share on the board | 45.0 % |
|  |  | valid share on the board, weakest map | 23.6 % |
|  |  | depth error on the board, median (mm) | 0.2302 |
|  |  | depth error on the board, 90 % (mm) | 0.6356 |
|  |  | depth error on the board, 99 % (mm) | 1.2207 |
|  |  | disparity error on the board, median (px at the map size) | 0.2331 |
|  |  | disparity error on the board, 90 % (px) | 0.7138 |
| C6 dense cloud | 116.8 s | points | 18,763,258 |
|  |  | points on the board per cm² | 2049.0 |
|  |  | board points, RMS from the plane (mm) | 0.2950 |
|  |  | board points, 95 % from the plane (mm) | 0.5875 |
|  |  | globe points, RMS from the fitted sphere (mm) | 0.3893 |
|  |  | globe radius, fitted (mm) | 150.4 |
|  |  | globe radius without the equator ring (mm) | 150.4 |
|  |  | that radius minus the measured 151.2 (mm) | -0.8353 |
|  |  | the same, of the measured radius | -0.6 % |
|  |  | inside the tape's band, 149.6 to 151.5 (1 yes) | 1 |
| C8 surface | 42.7 s | board vertices, RMS from the plane (mm) | 0.3876 |
|  |  | board vertices, 95 % from the plane (mm) | 0.7575 |
|  |  | globe vertices, RMS from the fitted sphere (mm) | 0.3885 |
|  |  | globe radius without the equator ring (mm) | 150.4 |
|  |  | that radius minus the measured 151.2 (mm) | -0.8215 |
|  |  | inside the tape's band (1 yes) | 1 |
| Whole workflow | 376.5 s | | |

## C5 depth maps judged as the reference's were

The minimum gate of every C5 change (bead pxc-8jlz): until it passes, no C5 change is judged by valid share or point counts. `cargo xtask scoreboard --c5` (`xtask/src/c5_judge.rs`).

**Exact truth, `synthetic-ring24`** (the scene the reference was measured on). C1 to C5 through the CLI on the GPU, matched at full size with 40,000 features and 4,000 tie points, the depth maps at 1/2 and at 1/4. Per map, a 64 × 48 grid of pixels: the true depth on the ray of the true camera at the map's size, our depth divided by the scale of the camera centres' spread; the relative error pooled over all maps (`crates/eval/src/depth_judge.rs`). The valid share counts every pixel of a map, mean over the 24 maps. The work volume holds every tie point (`box_points = "all"`), because the reference does not cut its maps at its region. The default box (`most`) leaves out the far ground of this scene, which runs to the horizon: with it the valid share is 80.9 % at 1/2 and 80.7 % at 1/4, under the bar (pxc-dl14). The reference's values are AV-026 (`plans/reference-facts/accuracy-verification.md`). It passes when our valid share is at most 1 point under the reference's and our error median and 90 % value are at most 25 % above its.

| Size | Measure | Reference | Ours |
| --- | --- | --- | --- |
| 1/2 | valid share (mean over maps) | 93.6 % | 93.9 % |
|  | relative error, median | 0.047 % | 0.011 % |
|  | relative error, 90 % | 0.180 % | 0.070 % |
|  | relative error, 99 % | — | 0.383 % |
|  | within 1 % | 99.75 % | 99.68 % |
|  | within 5 % | — | 99.83 % |
|  | maps | 24 | 24 |
| | C5 time (s) | | 9.2 |
| | **verdict** | | **passes** |
| 1/4 | valid share (mean over maps) | 94.3 % | 93.9 % |
|  | relative error, median | 0.062 % | 0.014 % |
|  | relative error, 90 % | 0.220 % | 0.099 % |
|  | relative error, 99 % | — | 0.832 % |
|  | within 1 % | 99.20 % | 99.19 % |
|  | within 5 % | — | 99.71 % |
|  | maps | 24 | 24 |
| | C5 time (s) | | 4.7 |
| | **verdict** | | **passes** |

Our pixels lost, as shares of all pixels of the maps (pass A's checks at the finest level, the rest of pass A, the vote, small islands; from the run's counters):

| Loss | 1/2 | 1/4 |
| --- | --- | --- |
| bad_matched | 3.47 % | 3.35 % |
| inconsistent_normal | 0.53 % | 0.48 % |
| islands | 0.08 % | 0.06 % |
| no_cost_neighbours | 0.19 % | 0.19 % |
| no_neighbours | 0.27 % | 0.21 % |
| not_matched | 0.01 % | 0.06 % |
| out_of_view | 0.25 % | 0.50 % |
| pass_a_other | 0.00 % | 0.00 % |
| speckle | 0.36 % | 0.33 % |
| vote | 0.98 % | 0.92 % |

**One ruler, `phone-28`.** Our C5 at 1/2 on the reference run's own orientation and region (so the orientation's error stays out), and the reference's stored maps (level 0, read into our grid): every valid pixel inside the work volume lifted, its distance to the reference's mesh in the reference's cloud cell; far is over 2.5 cells. Coverage is the share of the mesh's area that a near pixel lands on. Level when our far share is not above the reference's and our coverage not below it. The median by confidence is ours only (the reference stores none).

| Measure | Reference maps | Our maps |
| --- | --- | --- |
| valid share at level 0 (mean over maps) | 19.8 % | 22.2 % |
| pixels inside the work volume | 16078138 | 18308079 |
| share of valid pixels outside the work volume | 1.37 % | 0.00 % |
| far share (over 2.5 cells) | 8.44 % | 5.02 % |
| coverage of the mesh by near pixels | 64.17 % | 65.08 % |
| distance, median (cells) | 0.65 | 0.39 |
| distance, 90 % (cells) | 2.35 | 1.86 |
| near pixels | 14721444 | 17389508 |
| distance median by our confidence (cells) | — | 2 0.61, 3 0.40, 4 0.37, 5 0.43, 6+ 0.30 |
| our C5 time (s) | | 25.1 |
| **verdict** | | **level** |

## C8 surface and C10 orthomosaic on the reference's input

From the same run, after the one ruler: the values that judge the C8 and C10 rows above. C8 runs on the reference's depth maps, like for like with its mesh, and on our own maps of its orientation; accuracy is the share of our vertices within 2 of its cloud cells of its mesh, completeness the share of its vertices within 2 cells of ours. The bar (owner, pxc-b7i0) is set for its maps: largest part and area hold on our maps too, accuracy there is shown only, because its mesh is made from its own maps and the C5 row judges the difference of the maps. The rows by area take points spread evenly over each surface, so they do not depend on how many faces a mesh has where it is flat; they are lower because the coarse parts that close space few photos saw hold much area and few vertices, and the two surfaces close it in different places. C10 runs on its mesh, plane and pixel size, with our default top surface.

| C8 | Reference | Ours on its maps | Ours on our maps | Bar |
| --- | --- | --- | --- | --- |
| faces | 1339060 | 1536279 | 1992443 |  |
| parts | 78 | 200 | 451 |  |
| share of the faces in the largest part | 99.66 % | 99.65 % | 99.18 % | at least 95 % |
| area (units² of its project) | 56.68 | 52.19 | 54.31 | at least 90 % of the reference's |
| accuracy: within 2 cells | — | 95.66 % | 89.48 % | at least 95 %, on its maps |
| accuracy, median (cells) | — | 0.34 | 0.41 |  |
| accuracy, 90 % (cells) | — | 1.22 | 2.09 |  |
| completeness: within 2 cells | — | 96.52 % | 92.97 % |  |
| completeness, 90 % (cells) | — | 1.15 | 1.58 |  |
| accuracy by area: within 2 cells | — | 83.26 % | 74.40 % |  |
| accuracy by area, median (cells) | — | 0.53 | 0.72 |  |
| completeness by area: within 2 cells | — | 75.95 % | 70.78 % |  |
| completeness by area, median (cells) | — | 0.61 | 0.78 |  |
| time in this run (s) | | 19.8 | 26.4 | |

| C10 | Reference | Ours |
| --- | --- | --- |
| pixel size (units of its project) | 0.000970729 | 0.000970729 |
| observed pixels | 14639251 | 14594822 |
| pixels that both observe | — | 14585780 |
| pixels that only the reference observes | — | 53471 |
| same photo, share of the pixels of both | — | 86.1 % |
| colour difference, median (of 255, mean of the channels) | — | 10.3 |
| colour difference, 90 % | — | 34.3 |
| time in this run (s) | | 18.8 |

## About these numbers

Written by `cargo xtask scoreboard` (bead pxc-mvkw) from the reference run in `fixtures/phone-28/reference-run/` and our run files; do not edit above the kept line. The refine phase (`plans/plan.md` §10, epic pxc-e7b) ends when every row is ahead. The reference run is a comparison, never a truth (D18): a different value shows where to look, not an error. Reference settings: `fixtures/phone-28/README.md`.

### The reference's two runs

- The reference ran twice with the same settings on the same hardware as our development host.
- Every time is judged against its run with 32 CPU threads, as many as our runs have (`fixtures/phone-28/reference-run/threads-32/run.log`; owner, 2026-12-10, pxc-p1f7). Its run with 6 threads (`fixtures/phone-28/reference-run/run.log`) is the last column of the time table and judges nothing.
- The values in the result table are those of the run with 6 threads, except the correct samples and points, the mesh covered and the rows "on its maps", "on our maps" and "on its surface and pixel": those are measured on the project of the run with 32, where the same length is 1.083 times the number (an area 1.173 times). Nothing is converted between the two.
- Its summary times the depth maps and the dense cloud as one step: the log times the making and the filtering of the maps, which is the C5 row, and the C6 row is the rest of the step (inferred).
- Its depth maps' valid share (19.7 %) is measured from its stored maps, because the log counts samples before its last filter.
- Its dense cloud used downstream is the points that two or more views support, as ours below.

### Our run

- Our run: the `phone-28` workflow of `cargo xtask speed` with our defaults on the GPU (`--gpu auto`), cold, from the photos to the exports, through the CLI in release, alone on the machine.
- Our stages run side by side where their inputs allow it: a row's time is the time in which its stage worked, without its waits for other stages. Stages that overlap still share the cores and the GPU, so it is an upper bound of the stage alone.
- The C5 size is our default 1/2, the confidence threshold is 2 (the reference run's split) and the C9 face budget is the reference run's 10,000,000.
- Both sides match at the reference run's detection size 1/4 (our run sets it; our product default is 1/2, a setting of its own) and make the depth maps at 1/2, like for like.
- Lengths and areas in reference units are ours times the scale of the camera fit.
- The CPU path is the fallback of a node without a GPU and has no column: the bar is with the GPU.

### How the verdicts are decided

- The verdict is on our first run: behind on time when our time for the same steps is longer, behind on result when a compared value is worse than the reference's by more than 2 %.
- The result of the C5 and C6 rows is their correct depth samples and points, within 2.5 of the reference's cloud cells of its mesh, then the share of that mesh they cover; the share that is correct and the raw counts are shown. Both sides are measured by `cargo xtask scoreboard --c5` (our C5 and C6 on the reference's orientation, not the run below), and a row without them is not judged.
- A row's time is judged only after its result is level or better. A row behind on result has no verdict on time, and every later row is not comparable.
- The camera rotations of C2+C3 are judged in units of the uncertainty of their difference (owner, 2026-12-09): each photo's rotation difference to the reference's, after a similarity fit weighted by our rotation information (1/σ²), as a Mahalanobis distance under our 3 × 3 rotation covariance (scaled by σ0²) times k², where k (at least 1) takes in the reference's own pose error, taken as proportional to ours and set by the median distance over the photos. The row is behind when a photo lies beyond the chi-square bound of 3 degrees of freedom that 99 % of correct runs keep (per run, not per photo: 4.29 for 28 photos). The plain-angle RMS is information; weakly tied photos (sigma over 4 × the median) are named, still judged.
- A run that is partial only because a photo is not oriented or has few tie points, with every step's result, is judged; any other run that did not complete gives no verdicts, and one that did not start idle gives no row as ahead.
- A row whose values judge nothing yet is not ahead.
- C8 and C10 are judged on the reference's own input, in the `--c5` run: C8 on its depth maps against its mesh by the owner's bar (pxc-b7i0: accuracy at least 95 % of our vertices within 2 of its cloud cells of its mesh, area at least 90 % of its, largest part at least 95 % of the faces), and by the bar's area and largest part on our own maps and in the full run (there inside its region); C10 on its mesh, plane and pixel size, by the pixels coloured from a photo.
- A step that changes nothing on either side (C9 at this face budget) is not compared.

<!-- Kept by hand below this line: cargo xtask scoreboard keeps it. -->

## The scale card of `gopro-415` (truth: its 8 cm bar, pxc-x2ph)

A scale card lies on the floor of `gopro-415`: a bar of 2 × 8 squares, 8 cm end to end, so its 7
inner corners are 1 cm apart. Triangulated from the photos that see it (72 of 82 in each model, the
corners found per photo; kit `/data/pxc-bench/kit-x2ph`, `triang.py`), the bar is straight to
0.07 mm and its 1 cm steps agree within 0.4 % in both models: 1 cm is 0.139024 of our units and
0.144599 of the reference's (1.0401 apart; the orthomosaics' own registration says 1.0398). The
rows measure the bar in each orthomosaic against its own model's bar (`orthopos.py`): the scale
of 1 cm, the spread of the six 1 cm steps, the straightness, the corners' position error (ours
absolute through the grid, and for all after a fitted shift, the reference's grid not being
kept), the width of the squares' edges (10–90 % on green) and the colour fringe (red against
blue). Ours are C10 on the card's region of the kept project with its JPEG export (kit
`/data/pxc-bench/kit-hu23`, `region.sh`, `card.py`), with the default seams and with `seams` =
`content`.

| Card bar | Reference | Ours, main ad02c15a | `seams` = `content` |
| --- | --- | --- | --- |
| pixel at the card (mm) | 0.144 | 0.133 | 0.133 |
| 1 cm scale error | −0.07 % | +1.17 % | −0.48 % |
| 1 cm steps, spread | 5.0 % (a smooth trend) | 15.2 % | 14.7 % |
| straightness, max (mm) | 0.51 | 0.69 | 0.33 |
| corner position error, rms / max (mm) | – | 0.69 / 1.08 | 0.61 / 1.16 |
| the same after a fitted shift (mm) | 0.36 / 0.54 | 0.54 / 0.74 | 0.46 / 0.75 |
| edge width, median / 90 % (mm) | 1.00 / 1.20 | 0.81 / 1.22 | 0.80 / 1.13 |
| fringe, red against blue (mm); coloured share of the bar | 1.21; 29 % | 1.48; 36 % | 1.54; 37 % |
| photos at the 7 corners (G00200..) | – | 26, 178 ×3, 165, 324, 323 | 178 ×3, 179 ×2, 166, 324 |

Why ours was long and uneven (pxc-hu23). Not the surface: under the bar it is within 0.6 mm in
height of the triangulated corners, at most 0.3 mm in plan at the photos' angles. Each photo
places the corners with its own registration error: over 858 corners seen in 179 photos the
squared plan error goes as a² + (b · t)², a = 0.74 mm (about 5 photo pixels), b = 0.46 mm, t the source
score's tangent, and a single photo's own 1 cm steps vary by 1–2 %. The bar goes uneven where
seams cut it between photos that place it up to 1 mm apart (G0020026 at the first corner).
Replayed on these corners, the reference's rule (the plan distance to the nadir point) takes
five corners from one close, low photo (G0020284) and gives −0.27 % and 6.1 %, as the
reference's own orthomosaic; our score gives +1.20 % and 11.5 %. `seams` = `content` moves the
seams off G0020026 but still cuts the bar at G0020166's corner (the fifth and sixth steps 9.46
and 10.93 mm). A trial term in the content seams that charges an image for disagreeing with
the others at a seam pixel gave −0.40 %, 5.0 %, 0.27 and 0.44 / 0.64 mm here (five corners from G0020179),
but cost phone-42-checker its board and sharpness, so it was not taken (dense §5.14a, "Seams
moved by image content"). The fringe is the photos' lateral chromatic aberration
(a flat port: red inward, blue outward, 5 and 13 px at 2,200 px from the frame's centre). The
reference keeps it; ours takes it out since pxc-nwxq: red against blue fell from 1.47 to 0.32 mm and
the coloured share of the bar from 38 to 31 %, with the edges as wide as before. The 1 mm jog of the
bar at the seam of G0020026 and G0020178 is G0020026's registration there (8.6 px against the
triangulated corner); at 2000–2400 px from the frame's centre the bar's corners reproject at 4.1 px
rms in our model, 5.3 px in the reference's.

## How to make it again

Build first, then measure the built binaries alone on the machine (on the development host
through the heavy-run queue, `Swarm/jobs.py run --gpu --exclusive`, which freezes all other work
for the run; a time taken beside other work is an upper bound only):

```sh
cargo build --release --locked -p parallaxcraft-cli && cargo build -p xtask
# the run (about 7 to 8 minutes), alone on the machine: --gpu auto, our defaults, cold
Swarm/jobs.py run --gpu --exclusive -- target/debug/xtask scoreboard --cli target/release/parallaxcraft-cli --run
# the document alone, from the run file in target/scoreboard/ (seconds)
cargo xtask scoreboard
```

The run writes `target/scoreboard/gpu/run.json` (the speed record and the product check values)
next to its project. Another machine's run file joins as a column with `--machine mac=<run.json>`;
there, `cargo xtask scoreboard --run` makes it. The CPU path has no column: it is the fallback of
a node without a GPU, and the bar is with the GPU.

The two judging sections (beads pxc-8jlz, pxc-9i0e), the correct values of the C5 and C6 rows and
the values that judge C8 and C10 have a run of their own, about 8 minutes on the GPU, not counted
as a time: `cargo build --release -p parallaxcraft-cli -p xtask`, then `Swarm/jobs.py run --gpu --
target/release/xtask scoreboard --c5 --cli target/release/parallaxcraft-cli --psx <the reference
project's .files folder>`, which writes `target/scoreboard/c5/run.json` (xtask in release: its
`phone-28` part runs in the task's own process). Run it for every C5 change before judging the
change by anything else.

## Where the tables above come from

- The reference's times: the logs of its two runs; the bar is the one with 32 CPU threads (owner,
  2026-12-10, pxc-p1f7; carried out in pxc-ia7r). Its values keep the run they were measured
  against before: nothing is converted.
- Our times and the values of the full run: the nightly run of 2026-12-09 at 21:56 UTC on main
  9f3ce73, idle at its start (load 3.8). It was made before own times (pxc-7ktw), so each of its
  times is a wall time: **the 47.7 s of C8 hold its wait for C6**. Its tasks ran 19.8 s, and
  pxc-7ktw measured 16.8 and 17.3 s of own time beside C6. Two full runs of
  2026-12-10 show 25.1 and 24.2 s of own time (pxc-lxhb). Both ran beside other work, so they are
  upper bounds; the table takes a new time from the next idle run.
- The correct values of C5 and C6, the values of C8 and C10 on the reference's input ("on its
  maps", "on our maps", "on its surface"), and the two judging sections: a `--c5` run of
  2026-12-10 at 01:01 UTC with pxc-fsyc (below). It was an ordinary GPU job beside other work (load
  27), so its times are upper bounds and judge nothing.
- The second set: a full run of 2026-12-10 at 01:26 UTC on main d829dfd, an ordinary GPU job that
  began with a load of 5.6.

**The cell changed (pxc-9i0e).** Distances in cells on the judging project were divided by the cell
of the other reference run, whose units differ by 8.3 %: "2 cells" was 1.85. Now each project gives
its own cell, 0.0019415 here. Values in cells and near or far counts from before 2026-12-09 19:00
UTC read a little worse on both sides and do not compare with these; the reference's own cloud
moved from 2.69 to 2.14 % far, its maps from 9.89 to 8.44 %.

**The box on the reference's input changed (pxc-7l5l).** The bench read the rotation of the
reference's region transposed and checked only the box's side lengths, so C5 to C10 "on its input"
ran in a wrongly turned box: 4.33 of the 56.68 units² of its surface lay outside it, and 0.71 of
our 51.23 outside its region. The stored region now equals the one of the reference's own export
(a test), and the run stops when its mesh does not lie in the box. The same maps and method (main
9f3ce73) in both boxes; the rows above also hold the new TGV weight of C8:

| On the reference's input | Wrong box | Its box | Its box, TGV weight 0.03 |
| --- | --- | --- | --- |
| C5 far share, the reference's 8.44 % | 8.35 % | 8.51 % | |
| C8 area on its maps, of 56.68 | 51.23 | 52.85 | 52.19 |
| C8 accuracy by vertex, by area | 95.5 %, 83.1 % | 95.3 %, 82.6 % | 95.7 %, 83.3 % |
| C8 completeness by vertex, by area | 95.5 %, 74.0 % | 96.5 %, 75.9 % | 96.5 %, 76.0 % |
| C8 area on our maps | 53.09 | 55.04 | 54.30 |
| C8 accuracy on our maps by vertex, by area | 88.6 %, 72.6 % | 88.3 %, 73.0 % | 88.5 %, 73.9 % |

C5 was level by 0.09 points and fell behind by 0.07 in the right box, until pxc-pl30 (below). Values
"on its input" from before that run do not compare with these. The full run's area inside the
reference's region reads the export and was right.

**The mean depth of C5 (pxc-pl30).** Most of our far samples were noise just over the line: 61 % of
them lay 2.5 to 4 cells from the surface, 64 % where the reference has no depth. A kept pixel now
takes the mean of its depth and those of the neighbours that support it; which pixels stay does not
change. The same `--c5` run before (main 9f3ce73 with pxc-7l5l) and after:

| | Reference | Before | After |
| --- | --- | --- | --- |
| C5 far share | 8.44 % | 8.51 % | 5.02 % |
| C5 coverage by near pixels | 64.17 % | 64.48 % | 65.08 % |
| C5 distance, median (cells) | 0.65 | 0.60 | 0.39 |
| Ring at 1/2, error median, 90 % | 0.047 %, 0.180 % | 0.019 %, 0.101 % | 0.011 %, 0.070 % |
| Ring at 1/4, error median, 90 % | 0.062 %, 0.220 % | 0.020 %, 0.142 % | 0.014 %, 0.099 % |
| C6 correct points (two or more views) | 7.06 M | 7.32 M | 9.10 M |
| C6 far share of those points | 2.25 % | 2.07 % | 2.37 % |
| C8 accuracy on our maps by vertex, by area | — | 88.5 %, 73.9 % | 89.5 %, 74.4 % |

C6 has more correct points and covers more, but its far share rose above the reference's, until
pxc-fsyc (next).

**The second filter of C6 asks every pixel for a neighbour (pxc-fsyc).** The far points lie where few
maps agree. A depth now stays only where a neighbour's drawn map lies within 2 footprints of the
surface on its ray (a filled pixel needed one within 5, an own depth none), and an image sees
through a point from 1.5 footprints behind it (2 before). The same `--c5` run before (pxc-pl30) and
after:

| C6, points of two or more views | Reference | Before | After |
| --- | --- | --- | --- |
| Far share | 2.25 % | 2.37 % | 2.20 % |
| Correct points | 7.06 M | 9.10 M | 9.00 M |
| Surface covered | 59.4 % | 65.0 % | 64.1 % |
| Distance, median, 90 % (cells) | 0.39, 1.36 | 0.36, 1.40 | 0.36, 1.40 |
| On the reference's maps: far share, correct points, covered | — | 0.50 %, 6.54 M, 55.9 % | 0.38 %, 6.26 M, 53.3 % |

On the reference's own maps we keep fewer points of two or more views than its cloud, before and
more so now. The last row compares the CPU fusion before with the GPU fusion after.

**Accuracy by vertex and by area (pxc-7l5l).** The detail reduction of pxc-j5h6 took accuracy by
vertex from 97.0 to 95.5 % on its maps and from 92.4 to 88.6 % on ours; by area it did not move
(83.08 to 83.09 %, 72.58 to 72.60 %, wrong box). It removes vertices where the surface is flat and
accurate, so only the count fell. By area the share is lower because faces with sides over 12 cells
hold 21 % of our area but few vertices, and half of that area lies away from its surface: both
surfaces close space that few photos saw, in different places (6.2 of the 13.7 units² of its
surface that ours misses have no camera's support in its own mesh).

## The automatic box since pxc-dl14

The tables above were made with a box that holds every tie point. The C4 setting `box_points` now
leaves the few far ones out (`most`, the default; `all` is the box of before). The same project
and binary with both settings (`phone-28`, 2026-12-09, not idle):

| | `all` | `most` | Reference |
| --- | --- | --- | --- |
| surface area, whole (reference units²) | 112.6 | 48.8 | 48.3 |
| surface area inside the reference's region (bar 43.5) | 50.1 | 45.8 | 48.3 |
| of it within 10 cells of the reference's dense cloud | 35.5 | 35.1 | |
| reference's dense cloud covered within 4 cells | 93.0 % | 93.0 % | |
| automatic orthomosaic pixel (reference units) | 0.00219 | 0.00123 | 0.00090 |

The area that the region lost lies where the reference's cloud has no point within 10 cells; 0.6
of the 4.3 lies outside the new box. A scene whose ground runs to the horizon loses its far ground
with `most`: 13 points of the valid share of `synthetic-ring24` (the C5 section above). The result
says how many tie points lie outside the box.

**A wider rim since pxc-clf2k.** The box now widens the range of its points by 40 % on each side
along X and Y, no longer 25 %: the old one ended inside a side wall of `gopro-415`, so the wall had
no depth at its foot and hung loose from the surface. The v0.2.5 run's cameras, C4, C5 and C8 again
(2027-01-01; units of the reference):

| `gopro-415` | 25 % | 40 % | Reference |
| --- | --- | --- | --- |
| missing points of the wall with a depth in one map or more | 0 % | 48.0 % | 40.9 % |
| depth maps: coverage against the reference | 66.9 % | 70.4 % | 70.9 % |
| depth maps: far share, median error (cells) | 21.5 %, 0.97 | 21.5 %, 0.97 | 26.0 %, 1.22 |
| the wall's area that belongs to the largest part | 19 % | 98 % | |
| inside the reference's region: area | 1,102 | 1,203 | 1,236 |
| inside it: open border | 384 | 346 | 260 |
| inside it: largest part by area | 0.951 | 0.944 | 0.950 |
| whole mesh: area | 1,265 | 1,755 | 1,236 |
| whole mesh: open border | 679 | 992 | 260 |
| whole mesh: largest part by area | 0.898 | 0.808 | 0.950 |
| whole mesh: area within 2 cells of the reference's surface | 46.6 % | 35.0 % | |
| the reference's area within 2 cells of ours | 47.1 % | 48.9 % | |

The whole mesh gets worse by its shape and its accuracy, because the box now also holds surroundings
that the reference's region leaves out: 552 units² of surface there (163 before), rough and in loose parts.
It follows what the photos saw: of the well-seen tie points that only the new box holds, 75 % have
surface within 0.12 units (2 % before), 10 cells off it at the median against 2.3 inside the region.

The other sets, 25 to 40 %: `blendedmvs-dev` (truth) surface F 0.9764 to 0.9792, false depth 1.12 %
both; tie points on the surface 97.4 to 97.9 % on `phone-28` and 96.9 to 98.1 % on
`phone-42-checker`, with a finer orthomosaic pixel on both. The five held-out sets, run once on the
final rule, show no clear loss: village (truth) surface F 0.781 to 0.782, carving 0.109 to 0.111. The
observed share of an orthomosaic falls where the frame round the scene gets larger.

The board of `phone-42-checker` does not move (C4 to C8 again with `all` on the project of the
second set's run of 2026-12-09, 20:20 UTC, before the changes after pxc-dl14): depth error median 0.359 mm both ways, valid share on the board 45.1 % (`all`) and 45.0 %
(`most`), cloud RMS from the board 0.310 and 0.308 mm, surface RMS 0.412 and 0.420 mm, globe surface
RMS 0.393 and 0.387 mm. C8 took 265 s with `all` and 177 s with `most`, neither run idle.

## The changes of 2026-12-09 on the second set (pxc-sxi3)

The values of C5, C6 and C8 were chosen on `phone-28`. On `phone-42-checker` they hold: nothing was
tuned there. C1 to C4 once, then C5 to C8 on that one project with the build after each change:

| `phone-42-checker` (mm) | before | + see-through vote, detail reduction | + mean depth (pxc-pl30) | + a neighbour's map holds it (pxc-fsyc) |
| --- | --- | --- | --- | --- |
| C5 depth error on the board, median | 0.359 | 0.359 | 0.230 | 0.230 |
| C5 depth error on the board, 90 % | 0.978 | 0.978 | 0.636 | 0.636 |
| C5 signed median (positive: behind the board) | 0.043 | 0.043 | 0.062 | 0.062 |
| C6 board points, RMS | 0.308 | 0.305 | 0.295 | 0.295 |
| C6 board points, mean height | 0.018 | 0.015 | -0.056 | -0.056 |
| C6 globe points, RMS | 0.402 | 0.403 | 0.399 | 0.389 |
| C6 globe radius minus the tape's | -0.763 | -0.764 | -0.815 | -0.835 |
| C8 board, RMS by vertex | 0.413 | 0.482 | 0.388 | 0.388 |
| C8 board, RMS by area | 0.490 | 0.489 | 0.414 | 0.414 |
| C8 globe, RMS by vertex | 0.381 | 0.417 | 0.389 | 0.389 |

- The mean depth gives nearly all of the gain. The cloud lies about 0.07 mm deeper with it, but the
  mean does not move the depth maps (pxc-d33j): against the board as its corners bend it, without
  the objects in front, their mean height is -0.072 mm with single depths and -0.068 mm with the
  mean. The cloud now lies where the maps lie (-0.071 mm). With single depths C6 put the points
  0.075 mm above the maps, at every support count, and the two errors cancelled. Open: why C6 does
  that on noisy maps, and where the maps' own -0.07 mm comes from; the squares of one colour lie
  0.07 mm deeper than the others, with and without the mean. The corners of the board lie 0.17 mm
  RMS from their own plane, so this is at the limit of what the truth shows.
- The detail reduction raises the values by vertex, not the one by area: flat parts keep few
  vertices. The globe has no value by area yet (bead pxc-m1xz).
- The smoothing weight of C8 (pxc-7l5l) is 0.03 in every column, so its own effect is not shown.
  Between the run of 2026-12-09, 20:20 UTC (0.025) and the first column the surface's RMS by vertex
  is 0.420 against 0.413 mm on the board and 0.387 against 0.381 mm on the globe.
- C10 gives its image: 7,823 × 8,127 pixels. On an older main its grid was over the pixel budget.

## Two numbers that looked wrong (pxc-9i0e)

With the box of before (`all`):

**Surface area, 112.6 against 48.3 for the reference.** It is real surface outside the
reference's region, not a fault of C8. Inside that region ours is 50.1 (104 %). Our automatic work
volume (C4) holds every sparse point, and a few far ones stretch it to 5 times the volume of the
reference's region, which holds 92 % of the same points: the extra is floor around the scene. The
53.5 (now 54.3) and 56.7 of the measure on our maps are in the units of the other reference
project, where every area is 1.17 times larger: 56.7 there is 48.3 here.

**Orthomosaic pixel, 0.00219 against 0.00090.** Two causes:

- The automatic pixel is the median over the whole plan, so the same far floor sets it. Over the
  plan rectangle of the reference's region our rule gives 0.00139, over the globe alone 0.00076,
  finer than the reference's. This is a real gap: the object is drawn 2.9 times coarser than its
  photos allow (pxc-dl14).
- The two mosaics are different views. The reference's plan direction is about 100° from ours (its
  script set it): ours looks down on the floor, its looks at floor and globe from the side. So
  frame size and pixel count do not compare at all, and the pixel only roughly. On the reference's
  mesh and plane our automatic pixel is 1.10 times its own.

## Reading the rows

- **The reference times matching and alignment as one step**, so they are one row; our time is
  split in brackets. Its depth maps and dense cloud are one step too, but two rows: its log times
  the making and the filtering of the maps (44.8 + 2.4 s with 32 threads, 16.6 + 7.2 s with 6), and
  the cloud is the rest of the step (inferred). Other runs of it with 6 cores took 18.0 to 19.5 s
  for the maps and 40.5 to 44.3 s for the cloud, the numbers of this table until pxc-ia7r.
- **The bar of C5 is an easy one.** With 32 threads the reference also used the CPU for its maps:
  one map of 27 took 24.7 s there while the GPU made the rest at 0.2 to 0.4 s each, so its 47.2 s
  is twice the 23.8 s of its run with 6. Ours is ahead of both.
- **C5 and C6 are judged by what is correct, not by counts.** Correct samples and points come
  first, then the mesh covered, then the time (owner, 2026-12-08). The share that is correct is
  shown, not judged: the C5 section below has its own rule on the far share, so the C5 row can be
  ahead while that section says behind.
- **The C2+C3 verdict is on the 1/4 row, like for like.** The reference matched at 1/4 of the
  photo side (its alignment downscale 4); our default detection size is 1/2, four times the
  pixels (D33, D34). The 1/2 row is the default, whose result feeds C4 onwards: it is shown, not
  judged. The 1/4 row is a second run of C2 and C3 alone on the same photos and feeds nothing.
- **C1 against adding photos is not the same work.** The reference reads the photo headers when it
  adds them and decodes in its matching step; our ingest hashes every photo and decodes it at 1/8
  for the thumbnail. The sharpness score is the optional step `image_quality`, with a row of its
  own when a run holds it (pxc-g0zu, pxc-0pxo).
- **A result gap upstream carries down.** C8 makes its surface from the depth maps, C9 decimates
  that surface and C10 projects onto it, so those rows are not comparable while an earlier row is
  behind. Each stage on the reference's own input is in "Same input" below.
- **Faces and frame pixels are shown, not judged.** The reference decimates its surface inside its
  mesher, and the orthomosaic frame is the surface's bounding box, which a stray part widens.
- **C8 is judged by the bar set for it** (owner, pxc-b7i0): accuracy at least 95 %, area at least
  90 % of the reference's, largest part at least 95 %, on the reference's own maps. On our chain
  area and largest part are held to the same bar. Accuracy there is shown only (88.5 %): the
  reference's mesh is made from its own maps, so part of that distance is the difference of the
  maps, which the C5 row judges. The full run has no distance to its mesh, because the two
  orientations differ by more than a cell.
- **C10 is judged by the pixels it colours from a photo** on the reference's mesh, plane and pixel.
  Colour difference and the choice of photo are shown: the reference is no truth for either.
- **C9 is not compared.** At this face budget neither side removes a face, so our 0.01 s is no
  work, and the reference's 1.31 s is not decimation either. Decimation that does work is in
  "Same input" below (pxc-f5tv).
- **The reference has two times for every row**, from a run with 32 CPU threads, this host's number,
  and one with 6. The first is the bar (owner, 2026-12-10, pxc-p1f7): our runs use all 32 threads.
- **The verdict is a comparison, not a gate** (D18): the bar is one run, in a container on
  the same hardware as the development host (one RTX 4090); its times are those its log records.

## Same input

Each of our stages run on the reference's own input to that stage, its result measured against
the reference's output of the same stage (pxc-ybtu, D39: measured against, never fitted to). The
reference project is read by `craft-psx` (crates/shared/psx); its products become stage snapshots
in our forms (`crates/eval/src/same_input`, which says how each is made). Run of 2026-12-08 at
01:09 UTC, an ordinary GPU job beside other work (32 task slots, `--gpu auto`): the times are
upper bounds and are not counted. The reference's times in this section are of its runs with 6
CPU threads.

```sh
cargo test --release -p parallaxcraft-eval --test it --no-run
PXC_PSX_FILES=<reference project>.files PXC_SAME_INPUT_OUT=<folder> \
  Swarm/jobs.py run --gpu -- <the test binary> same_input --ignored --nocapture   # about 4.5 min
```

**The reader.** Every product of the reference project reads, and agrees with the reference's own
exports: 27 posed cameras whose poses and calibration equal its camera export (largest
difference 0), 9,825 tie points, 27 depth maps of 2016 × 1512, a surface of 1,319,240 faces and
659,967 vertices, 11,831,705 dense points (the leaves of its octree), an orthomosaic of 4870 ×
6258 at 0.000898; its surface fills the orthomosaic's extent to 0.3 mm. The reference's region is
our work volume (since pxc-7l5l; in the rows below the box was turned wrongly).

| Stage | Its input | Measure | Reference | Ours | Verdict |
| --- | --- | --- | --- | --- | --- |
| C5 depth maps, 1/2 | its orientation | valid share of a map (mean) | 19.7 % | 18.5 % | as the reference: the depths agree (median 0.03 %, 99.9 % within 1 % where both have depth); the pixels differ (both 48 % of the union, ours only 24 %, its only 28 %) |
| C6 dense cloud | its depth maps | points; per valid sample | 11,831,705; 0.73 | 15,858,646 (+34 %); 0.98 | as the reference or better on accuracy (pxc-5x1m, run of 2026-12-08 at 21:15 UTC): our points lie 0.55 of its cells from its surface (median; 1.91 at 90 %, 91 % within 2), its own cloud 0.55 (2.34, 87 %); of support 2 or more 0.38 (1.19, 97 %) against its confidence 2 or more 0.39 (1.36, 96 %); our cell 0.00179 against its 0.00180; 90 % of its points of confidence 2 or more have one of ours within 2 cells. Slower: 64 to 77 s in ordinary GPU jobs (upper bounds) against its 40.5 to 44.3 s (pxc-lpwt) |
| C8 surface | its depth maps | faces; area | 1,319,240; 48.3 | 134,022; 0.95 | behind on completeness: our vertices lie 0.31 of its cells from its surface (median, 99 % within 2), but 11 % of its vertices are within 2 cells of ours. Its maps hold no normals and no support per sample: ours are made from its depths (the module says how), so C8 also ran on our own maps of its orientation: 850,035 faces, 0.44 cells, 34 % of its vertices covered, area 5.7. At threshold 2: 185,390 faces, 15 % (pxc-7385) |
| C9 decimation | its surface (1,300,121 faces in the work volume) | faces at 1/2, 1/10, 1/100 | — | 650,059, 130,012, 13,000 | as asked, slow: every budget met, its 78 parts kept, the result within 0.13 of a mean source edge of the source (median at 1/100). 17.8, 22.9 and 25.6 s; the reference decimates inside its mesher in 2.3 s, not the same work (pxc-f5tv) |
| C10 orthomosaic | its surface and cameras, its plane and pixel size | covered area | 11.7 | 4.9 | behind on coverage: we colour a top surface only where its front faces up, it colours the topmost surface whichever way it faces (of its surface, 5.6 projected faces up and 12.9 down; 24.2 M of our pixels are empty as surface gap). The frame is its own (4871 × 6259 against 4870 × 6258); where both have a colour the mean channel difference is 10.7 of 255 (median; 36.7 at 90 %). 19.8 s against 27.6 s (pxc-8bys) |
| C11 points export | its dense cloud | points in the file | — | 4,244,892 | as the setting says: exactly its points of confidence 3 or more (our saved threshold); 1.3 s |
| C12 cameras export | its orientation | — | — | not run | not measured: the plan refuses an orientation that names no C2 matches (`wrong_input`), and the reference's tie points have none in our forms; the reader's check above is its cameras against its own export |
| C13 surface export | its surface | faces in the file | 1,300,121 | 1,300,121 | complete; 1.1 s |
| C13 raster export | our mosaic of its surface | files | — | 3 (10.3 MB) | complete; 0.9 s against 1.36 s |

Areas are in reference units squared; a cell is the reference's dense-cloud cell (0.0018).

## Same input: verdicts of 2026-12-09

Landed today after the table above (each bead's close reason has its command and numbers). These
were measured with the old cell; the judging sections have the values of today with the right one:

- **C5 level** (pxc-ipci): sum-vote tolerance 1.8 sample radii; one ruler on `phone-28`: far share 9.64 % against 9.89 %, coverage 66.60 % against 66.49 %; the ring passes at 1/2 and 1/4.
- **C5 speed** (pxc-1scd): C5 alone on `phone-28` at 1/2 in one ordinary GPU job 22.5, 21.9 and 24.9 s against main's 55.4 s (41.0 and 46.4 s in an earlier job); the time in the first table is the nightly run before it. Still level: far share 9.62 %, coverage 66.71 %; the ring passes at 1/2 and 1/4. The rest of the gap: pxc-qvx0, pxc-3kgo.
- **C6 second filter** (pxc-fkfz, step setting `refilter`, default on) on our own C5 maps: mesh median 0.722 to 0.564 of its cells, p90 3.089 to 2.358, within 2 cells 81.2 to 86.9 % (reference cloud 0.597 / 2.548 / 85.4 %); coverage 92.4 to 89.7 %. More accurate than the reference's cloud; coverage still behind (pxc-4qze).
- **C6 see-through vote** (pxc-rb6k, step setting `see_through`, default on) on our own C5 maps, with the right cell: points of two or more views off the reference's surface 2.93 to 2.11 % (the reference 2.14 %); correct points 7.84 to 7.31 M (6.96 M), surface covered 64.8 to 62.9 % (61.7 %).
- **C8 method D** (pxc-trop) on the reference's maps: area 45.02 to 51.23 of 56.68 (90.4 %, bar met), largest part 0.9983, parts 480 to 275; 5.87 M faces against the reference's 1.32 M (pxc-j5h6). Since pxc-7l5l in the right box and with TGV weight 0.03: 52.19 (92.1 %), 200 parts, 1.54 M faces.
- **C10 top surface** (pxc-u8oq, setting `top_surface`, default `topmost`): on the reference's mesh and plane the observed area 6.04 M to 14.50 M pixels (reference 14.54 M), reference-only 8.51 M to 0.05 M.

## The beads that close the gaps

From the tables above (full run of 2026-12-09, 21:56 UTC, against the reference run with 32
threads). No row is behind on result, and the C5 section's own rule on the far share holds again
since pxc-pl30.

| Row | Gap | Beads |
| --- | --- | --- |
| C1 ingest | 0.70 s against 0.40 s | pxc-0pxo |
| C4 model frame | ahead on time; its automatic box was 5 times the reference's region and is 0.9 times since pxc-dl14 | |
| C6 dense cloud | 27.7 s against 26.9 s (inferred); ahead with 6 threads (66.4 s). Ahead by correct points, coverage and far share: 2.20 % against 2.25 % since pxc-fsyc | pxc-yncf |
| C8 surface | ahead: own time at most 25.1 s against 42.8 s (the 47.7 s above hold the wait for C6) | |
| C10 orthomosaic | 14.3 s against 18.2 s: ahead | |
| C11 points export | 4.16 s against 1.40 s; 1.34 s in the full run an hour before: the flushes vary | pxc-0pxo, pxc-xxuo |
| C12 cameras export | 0.35 s against 0.21 s | pxc-0pxo |
| C13 raster export | 1.09 s against 0.56 s; ahead with 6 threads (1.36 s) | pxc-0pxo |
