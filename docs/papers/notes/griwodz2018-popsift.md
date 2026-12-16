# Griwodz, Calvet, Halvorsen, PopSift: a faithful SIFT implementation for real-time applications (ACM MMSys 2018)

- **DOI:** 10.1145/3204949.3208136 · **Link:** https://doi.org/10.1145/3204949.3208136 · **Open copy:** https://home.simula.no/~paalh/publications/files/mmsys2018-popsift.pdf (author's copy; may differ from the final text)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.2 (feature detection: "for the structure of a GPU version") · **Reference facts:** none
- **Reference code:** PopSift (AliceVision) is MPL-2.0, which the plan marks with its **Paper only** rule. Nobody reads it.

## What it does

A CUDA implementation of SIFT that keeps the algorithm of Lowe's paper (the Gaussian scale space with octaves, difference-of-Gaussian extrema, sub-pixel and scale refinement, an orientation per key point, the 4×4×8 descriptor) while arranging the work to fit the GPU: separable filtering, one pass for extrema across the pyramid, and descriptors computed per key point on the device. The paper reports results close to the CPU reference and large speed gains on a consumer GPU.

## What we take

The structure of a GPU SIFT: Gaussian pyramid in image-resolution octaves, DoG, extremum search and refinement, orientation and descriptor kernels. The plan's detector is written from Lowe 2004 and the Arandjelović and Zisserman descriptor normalisation, not from this paper; the paper is read only for the work split on the GPU. Details of its kernels, constants and thresholds are not recorded here.
