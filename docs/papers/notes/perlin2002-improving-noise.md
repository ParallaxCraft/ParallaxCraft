# Perlin, Improving noise (ACM Transactions on Graphics 2002; SIGGRAPH 2002)

- **DOI:** 10.1145/566654.566636 · **Link:** https://doi.org/10.1145/566654.566636 · **Open copy:** https://mrl.cs.nyu.edu/~perlin/paper445.pdf (author's page)
- **Areas:** eval · **Used by:** `plans/fv/evaluation.md` §8.3 "Synthetic data" (procedural textures, so that features exist) · **Reference facts:** none
- **Reference code:** the author's reference implementation (Java) is on his page; licence not stated. Treat as **Paper only**; the plan needs only the idea.

## What it does

Revises classic gradient noise: replaces the cubic fade curve with a quintic whose first and second derivatives vanish at the lattice points, and replaces the random gradients with a fixed set of 12 edge-direction vectors. The result has no visible grid artefacts and a continuous second derivative.

## Method

1. For a point p, find the lattice cell and the offsets to its corners.
2. Per corner, pick a gradient from a permutation-table hash of the integer corner position (12 fixed directions); take the dot product with the offset.
3. Smooth the offsets with f(t) = 6t^5 - 15t^4 + 10t^3.
4. Interpolate the corner values along each axis with the faded weights.
5. Sum octaves at doubling frequency and halving amplitude to get a rich texture.

## What we take

Procedural textures for synthetic scenes (§8.3), with Worley 1996 noise. They give image features a feature detector can find, so that a synthetic reconstruction has something to match. The hash table must be seeded so the scene is reproducible; our generator is our own.
