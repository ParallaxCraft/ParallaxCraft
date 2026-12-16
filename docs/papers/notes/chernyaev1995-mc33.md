# Chernyaev, Marching cubes 33: construction of topologically correct isosurfaces (CERN report CN/95-17, 1995)

- **DOI:** none · **Link:** https://cds.cern.ch/record/292771 · **Open copy:** https://cds.cern.ch/record/292771/files/cn-95-017.pdf (the CERN server put a bot check in front of an automated download; open it in a browser)
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (surface from fused depth: option A, marching cubes rule) · **Reference facts:** none (DP-062 and ID-003 name marching cubes only as a step)
- **Reference code:** none from the author known. Third-party tables and code exist (Lewiner et al. 2003 is the usual one); their licences were not checked, so nobody reads them here; we write the case tables from the paper and from our own derivation.

## What it does

The first marching cubes tables (Lorensen and Cline) can join the wrong sides of a cell face or of the cell interior, so neighbouring cells disagree and the surface has holes or the wrong topology. Chernyaev works out every sign pattern of the eight corners for a trilinear interpolant and shows that, up to rotation, mirror and sign swap, there are 33 cases (the original had 15). For each ambiguous case he gives a rule that decides the connection from the values themselves.

## Method

1. Classify a cell by the 8-bit sign pattern of its corner values (inside or outside). Reduce it to one of the 33 base cases by cube symmetries and sign inversion; keep the transform so the tables can be stored once.
2. Cases without ambiguity use the classical triangle list.
3. A cube face is ambiguous when its four corners alternate in sign. Decide the face with the sign of the bilinear function at its saddle point: with a and c the values on one diagonal of the face and b and d the values on the other, the saddle value is (a·c − b·d)/(a + c − b − d). If the saddle value has the sign of the diagonal pair that is "inside", those two corners are joined across the face; otherwise they are separated (check the sign convention against the geometry when you build it).
4. A case with an interior ambiguity (the trilinear function can make a tunnel or two separate bubbles) is decided by a test on the interior: compare the signs of the trilinear function at the interior critical points, using the values at the cube edges and the face decisions already made. The paper gives the test for each of the ambiguous classes.
5. Emit the triangles from the chosen sub-table. The vertices lie on cell edges by linear interpolation of the corner values, as in the plain algorithm.

Cost: the same as plain marching cubes per cell plus a few multiplications for the ambiguous cells.

## What we take

`plans/fv/dense.md` §5.11 (option A, volume fusion then marching cubes) uses a topology-consistent variant. The plan's rule is the key property: a decision on a shared face reads only the four values of that face and one fixed tie rule, so two tiles that share the face decide alike. A voxel value of exactly zero counts as positive in all tiles. The face rule above has that property because it reads only face data. The interior test reads the whole cell, which is local to one cell and so also tile-safe, provided the tile border keeps all cells whole.

We take the table structure and the decision rules as ideas and rebuild the tables ourselves from the symmetry classes; we test them against a brute-force check (every one of the 256 sign patterns gives a closed, consistent surface across a shared face with its neighbour).

## Pitfalls

- The interior tests of the 1995 report are incomplete or wrong in some cases; Lewiner et al. 2003 (in `plans/sources.md`) completed and corrected the tables, and Custódio et al. (Computers and Graphics 2013) examined remaining errors. Treat the report as the starting point and test the result; do not trust a table copied from it unchecked.
- Floating-point noise near a saddle value of zero or near a zero denominator must go to the fixed rule, so tiles agree.
- Not checked in this note: the exact interior tests, and the sign convention of the face rule. Rebuild them from the geometry (the bilinear function on a face has one saddle point) rather than from the text above.
