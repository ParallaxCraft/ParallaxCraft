# Lewiner, Lopes, Vieira, Tavares, Efficient implementation of marching cubes' cases with topological guarantees (Journal of Graphics Tools 2003)

- **DOI:** 10.1080/10867651.2003.10487582 · **Link:** https://doi.org/10.1080/10867651.2003.10487582 · **Open copy:** http://thomas.lewiner.org/pdfs/marching_cubes_jgt.pdf (the author's page)
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (marching cubes with face and interior rules) · **Reference facts:** none
- **Reference code:** the authors' C++ implementation is on the author's page; its licence was not checked (to be taken as unclear). Paper only.

## What it does

The paper completes the case table of marching cubes so that the extracted surface is always a closed manifold that is topologically equal to the level set of the trilinear interpolant of the cell. It builds on Chernyaev's "marching cubes 33" (1995), which had the right case analysis but gave no complete, tested implementation. The tables and the tests are given in a form that a program can use directly.

## Method

I have not re-derived the tables; the paper gives them. What an implementer takes:

1. Compute the 8-bit case index of a cell from the corner signs, as in `lorensen1987-marching-cubes`. Reduce by symmetry to the canonical cases (there are more sub-cases than the original 15: the ambiguous canonical cases are split).
2. For the ambiguous cases, run a test that decides the topology. The tests use the field values at the corners:
   - a face test (does a shared face have its two inside corners joined or separated, from the sign of the bilinear interpolant's saddle value), and
   - an interior test (is there a tunnel through the cell, from the trilinear interpolant at its critical points).
3. The result of a test selects one of the sub-case triangulations in the tables.
4. A decision on a shared face depends only on the data of that face, so the two cells that share it agree, and the mesh closes across cells.
5. Merge vertices by edge id as before.

## What we take

The plan names this as the rule set for the extraction step (`plans/fv/dense.md` §5.11): topology-consistent cases, a face decision that uses only the values on the face, and an interior decision from the cell. We write the tables ourselves from the paper (and Chernyaev's report in `plans/sources.md`) and test them by comparing, over random fields, the mesh topology with the topology of the trilinear level set (closed, manifold, Euler characteristic).

## Pitfalls

- A test written in floating point can disagree between two cells at an exactly flat face; use a fixed rule at ties and the same expression in both cells.
- Table errors are easy to make; check every case index for a closed manifold in a unit test (each edge appears in exactly two triangles).
- Topology-correct does not mean smooth; it does not change the geometry beyond the interpolation.
