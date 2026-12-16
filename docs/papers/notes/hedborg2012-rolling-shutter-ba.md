# Hedborg, Forssén, Felsberg, Ringaby, Rolling shutter bundle adjustment (CVPR 2012)

- **DOI:** 10.1109/CVPR.2012.6247831 · **Link:** https://doi.org/10.1109/CVPR.2012.6247831 · **Open copy:** https://people.isy.liu.se/cvl/perfo/papers/hedborg_cvpr12.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (Rolling shutter row), work package M12 · **Reference facts:** LC-035, LC-036, LC-037, LC-054 (the reference app's model, for contrast)
- **Reference code:** none known

## What it does

Bundle adjustment for a camera whose image rows are exposed at different times. The camera pose is not one per image any more but a function of the row, so a moving camera bends straight lines in the image. The paper adds a small number of extra unknowns per image to ordinary bundle adjustment and so keeps the problem close to its classical size.

## Method

1. Each image has a reference pose (rotation R, centre c). The pose of row v is R(v) and c(v), obtained by moving from the reference pose with a constant velocity over the read-out time, with the time fraction taken from the row number. As we read the paper, this is six extra unknowns per image (three angular and three linear velocity); check the paper for the exact interpolation of the rotation, which may be a spherical interpolation between neighbouring images in the sequence and so differs from a single-image velocity.
2. A point X projects through the pose that belongs to the row where it lands, so the row appears on both sides of the projection equation. Solve this by iterating: project with the current row estimate, read the row of the result, project again; or include the row as an implicit unknown in the Jacobian.
3. Minimise the reprojection error over poses, velocities and points by Levenberg-Marquardt, as in ordinary bundle adjustment, starting from a global-shutter solution.

## What we take

The plan lists rolling shutter as Later (M12). The plan's model is different in one point: the reference app and the plan use the pose of the middle row and a rotation and a translation from the middle row to the bottom row, linear in the row fraction (v - h/2)/(h/2). That is the same family (linear motion in the row) with the reference placed at the middle row, and a prior on the translation. The paper has no such prior; the reference app's prior (LC-035, LC-036) grows steeply with block scale and we do not copy it: ours is stated in metric units or relative to a stated internal length. The unit of the read-out direction is a sensor setting in the plan.

## Pitfalls

With a nadir block over flat ground the translation velocity is nearly unobservable against the rotation; the plan needs the prior there (LC-054). The velocity model is first-order; fast rotation over the read-out may need a higher order. Check the paper's treatment of video versus still images: the interpolation across neighbouring frames only makes sense for video.

## Unchecked

The DOI was checked against Crossref. The PDF link comes from a search result and could not be fetched from this machine; check it.
