# Smith, Levien, Owens, Decoupled fallback: a portable single-pass GPU scan (SPAA 2025)

- **DOI:** 10.1145/3694906.3743326 · **Link:** https://doi.org/10.1145/3694906.3743326 · **Open copy:** none
- **Areas:** jobs · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/speed.md` S3 (the GPU base on wgpu), for every scan and sort · **Reference facts:** none
- **Reference code:** licence not checked here; Paper only until read.

## What it does

Makes the single-pass chained scan run on GPUs that give no forward-progress guarantee between workgroups: a workgroup whose predecessor has not yet published its value steals that work and computes the predecessor's tile aggregate itself (the fallback) instead of spinning, so no workgroup starves. It also gives a tile-state encoding that needs no 64-bit atomics or memory barriers for correctness, and a workgroup-level scan that does not depend on the subgroup size. On Apple M1 Max and M3 under WebGPU (Dawn) it reached near memory-copy speed and beat reduce-then-scan even with simulated unfair scheduling.

## Where it would help

The scan to build on wgpu for Vulkan, Metal and DX12 (`plans/speed.md` S3): it keeps one pass without relying on behaviour that our backends do not promise. Written from the paper's record and abstract: the copy is open (CC BY) at the ACM Digital Library, but the site refuses scripted downloads, so get it by hand before implementing.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
