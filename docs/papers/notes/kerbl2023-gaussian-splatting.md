# Kerbl, Kopanas, Leimkühler, Drettakis, 3D Gaussian splatting for real-time radiance field rendering (ACM TOG / SIGGRAPH 2023)

- **DOI:** 10.1145/3592433 · **Link:** https://doi.org/10.1145/3592433 · **Open copy:** https://arxiv.org/pdf/2308.04079
- **Areas:** dense, general · **Used by:** `plans/fv/dense.md` §5.14 (radiance-field views, proposal, M13+) · **Reference facts:** none
- **Reference code:** Authors' code (Inria) has a non-commercial licence. Paper only.

## What it does

Represents a scene as a set of 3D Gaussians, each with a position, an anisotropic scale and rotation (a covariance), an opacity, and a colour that depends on view direction (spherical harmonics). Training from oriented photos optimises the Gaussians; a tile-based rasteriser draws them sorted by depth, in real time.

## Method (outline)

1. Start from the sparse points of the structure-from-motion step, one Gaussian each.
2. Render by projecting each Gaussian to a 2D Gaussian, sort by depth per screen tile, blend front to back.
3. Loss: L1 on colour plus a structural term (D-SSIM) with a weight (0.2 in the paper, to be checked); gradient descent with Adam.
4. Adaptive density control during training: clone small Gaussians in under-reconstructed areas, split large ones, remove nearly transparent ones, periodically reset opacity.

## What we take

Proposal only, not in the reference scope (ID-024, question Q37): a radiance-field view from the oriented cameras for M13 and later. The plan notes a wgpu path exists in the `brush` project (Apache-2.0).

## Pitfalls

Appearance, not geometry: Gaussians do not give a measurable surface; surface variants exist (2D Gaussian splats) as research options. Do not read the reference code (non-commercial).
