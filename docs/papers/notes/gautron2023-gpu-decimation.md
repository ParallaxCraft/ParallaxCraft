# Gautron, Kubisch, Interactive GPU-based decimation of large meshes (SIGGRAPH Talks 2023)

- **DOI:** 10.1145/3587421.3595422 · **Link:** https://doi.org/10.1145/3587421.3595422 · **Open copy:** https://dl.acm.org/doi/pdf/10.1145/3587421.3595422 (open access at the publisher; its site refused the scripted download, so the PDF is fetched by hand)
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (the C9 method `parallel`, through oh2025-parallel-mesh-optimization) · **Reference facts:** none
- **Reference code:** none known

## What it does

A short talk on edge-collapse decimation on the GPU without locks, for interactive remeshing and
level of detail of very large meshes. Each edge gets a collapse cost; the costs are propagated to
the neighbourhood that a collapse would change, and an edge collapses in a pass only where its
cost is the smallest there, so the collapses of one pass never share data and need no lock. Oh et
al. 2025 take their independence rule from this talk and note that it does not prevent
self-intersections.

_Short note: the talk was not read (no copy downloaded here); the method is as the abstract and
oh2025-parallel-mesh-optimization describe it._
