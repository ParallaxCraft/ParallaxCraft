# Worley, A cellular texture basis function (SIGGRAPH 1996)

- **DOI:** 10.1145/237170.237267 · **Link:** https://doi.org/10.1145/237170.237267 · **Open copy:** none known
- **Areas:** eval · **Used by:** `plans/fv/evaluation.md` §8.3 (procedural textures of synthetic scenes) · **Reference facts:** none
- **Reference code:** none known; short in any case.

## What it does

A procedural noise from distances to scattered feature points. Space is split into cells; each cell holds a pseudo-random
number of points (Poisson distributed) from a hash of the cell index; the function value at x is the distance to the n-th nearest point, F_n(x), or a combination such as F2 − F1. It gives cell, crack and blob patterns, a complement to Perlin noise, so that synthetic scenes have texture for feature detectors.

Evaluate by visiting the cell of x and its neighbours (3 × 3 or 3 × 3 × 3, more for large n); keep the n smallest distances. The same seed and hash must give the same value on every platform (needed for repeatable fixtures).
