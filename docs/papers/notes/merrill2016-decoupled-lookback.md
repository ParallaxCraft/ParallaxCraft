# Merrill, Garland, Single-pass parallel prefix scan with decoupled look-back (NVIDIA Technical Report NVR-2016-002, 2016)

- **DOI:** none · **Link:** https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back · **Open copy:** https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf
- **Areas:** jobs · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/speed.md` S3 (the GPU base: compaction by prefix sum) and S4 (C6, C8 allocation by prefix sum) · **Reference facts:** none
- **Reference code:** the method is in NVIDIA CUB (Apache-2.0 with LLVM exception, from memory; GitHub shows NOASSERTION); not read.

## What it does

A prefix sum in one pass over memory: each tile publishes its local aggregate, then looks back at its predecessors' published values (aggregate or inclusive prefix) to get its exclusive prefix, without waiting for the whole chain. Reads and writes each element once, the minimum.

## Where it would help

The scan that every compaction of `plans/speed.md` needs. It assumes that a waiting workgroup's predecessor makes progress, which Vulkan, Metal and DX12 do not promise; see `smith2025-decoupled-fallback` for the portable form.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
