# Kneip, Scaramuzza, Siegwart, A novel parametrization of the perspective-three-point problem for a direct computation of absolute camera position and orientation (CVPR 2011)

- **DOI:** 10.1109/CVPR.2011.5995464 · **Link:** https://doi.org/10.1109/CVPR.2011.5995464 · **Open copy:** none
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (incremental: absolute pose by P3P in RANSAC) · **Reference facts:** none
- **Reference code:** OpenGV (BSD-3-Clause, per its repository; not read for this note)

## What it does

Computes the pose of a calibrated camera from three 3D points and their three image rays (perspective-three-point, P3P), directly and without first recovering the distances to the points. It gives up to four poses. It works on unit bearing vectors, so it is valid for any central camera, fisheye included.

## Method

Inputs: world points P1, P2, P3 and unit rays f1, f2, f3.

1. Build an intermediate camera frame from the rays (x axis along f1, z along f1 x f2, y completing), and an intermediate world frame from the points (x along P2 - P1, z along (P2 - P1) x (P3 - P1)). Express f3 in the first frame and P3 in the second. If the z component of the transformed f3 is positive, swap the roles of points 1 and 2 (and their rays).
2. The unknown is the angle theta between the world frame's x axis and the camera-to-point-1 direction in a plane; with the angle between f1 and f2 and the ratio of their distances, everything reduces to a quartic polynomial in cos(theta). The coefficients are given in the paper (they are lengthy and not retyped here).
3. Solve the quartic (closed form or companion matrix with an iteration cap); each real root with a valid sign gives one candidate: the camera centre and the rotation follow from the intermediate frames.
4. Choose among up to four candidates with a fourth point, or by RANSAC consensus over many samples.

## What we take

The plan uses P3P on unit rays inside RANSAC for adding images in the incremental engine, for every central model. Where a frame-model sensor has an unknown focal length, a four-point pose-and-focal solver is used under stated assumptions instead (other papers). A refinement of the pose follows (nonlinear least squares).

## Pitfalls

Three collinear points, or a camera centre on the circle through the three points, are degenerate. Roots from the quartic need polishing (one Newton step) and a sign check against the rays. Points far apart in depth degrade conditioning. Later work (Persson and Nordberg 2018) gives a more stable solver, cited in the plan.
