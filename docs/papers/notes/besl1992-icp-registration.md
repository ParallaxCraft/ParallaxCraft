# Besl, McKay, A method for registration of 3-D shapes (IEEE TPAMI 1992)

- **DOI:** 10.1109/34.121791 · **Link:** https://doi.org/10.1109/34.121791 · **Open copy:** none
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.14 (laser scans: alignment by iterative closest point, Later) · **Reference facts:** DP-106 (the reference app's alignment has no ICP step after its feature start)
- **Reference code:** none from the authors; many open implementations exist, none consulted.

## What it does

The original iterative closest point (ICP) algorithm. Given a data shape and a model shape, repeat: for each data point find the closest model point, compute the rigid transform that best maps the data points to those points in the least-squares sense (closed form with a unit quaternion), apply it, and stop when the mean squared error changes by less than a tolerance. It converges monotonically to a local minimum, so it needs a start that is close; the paper also gives an accelerated step along the direction of the last updates. Chen and Medioni 1992 is the point-to-plane variant.
