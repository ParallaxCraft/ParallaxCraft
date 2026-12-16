# Johnson, Douze, Jégou, Billion-scale similarity search with GPUs (IEEE Transactions on Big Data 2021)

- **DOI:** 10.1109/TBDATA.2019.2921572 · **Link:** https://doi.org/10.1109/TBDATA.2019.2921572 · **Open copy:** https://arxiv.org/pdf/1702.08734
- **Areas:** sparse, jobs · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.3 (VLAD search) and §5.4 (exact descriptor matching); `plans/speed.md` S4, C2 descriptor matching · **Reference facts:** none
- **Reference code:** facebookresearch/faiss, MIT (checked on GitHub).

## What it does

Describes how to do exact and compressed nearest-neighbour search on a GPU at the speed of its memory: a k-selection in registers (WarpSelect, odd-size merging networks in each warp's registers, no shared-memory sort), brute-force distances by matrix multiplication, and product-quantised inverted files for very large sets.

## Where it would help

The exact top-two matching of `plans/speed.md` (C2 descriptor matching) is the brute-force case: the paper's in-register top-k selection per query row is the part to take, adapted to integer distances and our tie rule (ties to the lower id), which FAISS does not promise. For the VLAD search of §5.3 at our sizes (thousands of images) a brute-force GPU scan is likely faster than HNSW and exact (inferred).

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
