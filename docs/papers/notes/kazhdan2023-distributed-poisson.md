# Kazhdan, Hoppe, Distributed Poisson surface reconstruction (Computer Graphics Forum 2023)

- **DOI:** 10.1111/cgf.14925 · **Link:** https://doi.org/10.1111/cgf.14925 · **Open copy:** https://www.hhoppe.com/distribpoisson.pdf
- **Areas:** mesh, cluster · **Used by:** `plans/fv/dense.md` §5.11 (option B, distributed) · **Reference facts:** none
- **Reference code:** PoissonRecon, MIT licence; the distributed version's code location was not checked

## What it does

Runs screened Poisson reconstruction over many machines for very large point sets: space is cut along one axis into slabs with balanced numbers of points, each machine solves its slab with a margin, and the solutions are made to agree at the borders. The authors report a 700-million-vertex surface from a billion points in under 20 minutes on 65 nodes.

## What we take

Cited with the screened Poisson paper as the scalable form of option B. The plan flagged the venue for checking: Crossref gives Computer Graphics Forum 42(6), 2023, DOI 10.1111/cgf.14925, authors Kazhdan and Hoppe, which settles the venue. The hhoppe.com PDF is the August 2023 submitted version; the published PDF is at the Eurographics digital library.

(Short note: the method is not restated; read the paper if option B is chosen.)
