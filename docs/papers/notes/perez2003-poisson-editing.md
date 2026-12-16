# Pérez, Gangnet, Blake, Poisson image editing (SIGGRAPH 2003; ACM Transactions on Graphics 22(3))

- **DOI:** 10.1145/882262.882269 · **Link:** https://doi.org/10.1145/882262.882269 · **Open copy:** https://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03.pdf (a course copy hosted at a university)
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 "Seams" (local blending at seams) · **Reference facts:** none (DP-080 gives the reference app's default blend, multi-band)
- **Reference code:** none known.

## What it does

Edits an image region by solving a Poisson equation: the new values inside a region keep the image gradients of a guidance field and match the target image on the region's border. Seams vanish because the border values fit and only the gradient detail is copied.

## Method

Region Omega with border dOmega; target image f* outside; guidance vector field v inside.

1. Find f inside Omega that minimises the integral of |grad f - v|^2 over Omega, with f = f* on dOmega.
2. The minimiser solves the Poisson equation lap f = div v inside Omega, with the same border condition.
3. Seamless cloning uses v = grad g, the gradient of the source image g. Mixed gradients use, at every point, whichever of grad f* and grad g is larger in magnitude, to keep texture of the target.
4. Discrete form on the pixel grid, for every p in Omega with neighbour set N_p: |N_p| f_p - sum over q in N_p inside Omega of f_q = sum over q in N_p on the border of f*_q + sum over q in N_p of v_pq, where v_pq is the guidance difference between p and q. This is a sparse, symmetric positive definite system per channel.
5. Solve with conjugate gradients, Gauss-Seidel with over-relaxation, multigrid, or a fast Poisson solver.

## What we take

Gradient-domain blending is the model for the seam step: after per-patch colour corrections, a local blend at the seams, in linear light, with the seam as the region and the neighbouring patch colours as the border (§5.13). The plan names Pérez et al. beside Lempitsky and Ivanov 2007 and Burt and Adelson 1983; the reference's default is multi-band (DP-080), so a multi-band option stays, and the Poisson blend is the alternative to measure.

## Pitfalls

- A solve over a large region is costly; work only near seams, per connected seam component in chunks.
- Colour bleeding: the region border takes the neighbour's colour, so brightness drifts across long seams; limit the region width.
- Do the solve in linear light, per channel; clamp afterwards.
