# Koh, Zhang, Zheng, Cai, GPU-based multiple-choice scheme for mesh simplification (CGI 2018)

- **DOI:** 10.1145/3208159.3208195 · **Link:** https://doi.org/10.1145/3208159.3208195 · **Open copy:** https://dr.ntu.edu.sg/server/api/core/bitstreams/bddbe664-bb49-4ee9-9dfb-03a7eb4762ec/content
- **Areas:** mesh · **Used by:** none (watch list `docs/papers/newer.md`); relevant plan area: `plans/fv/dense.md` §5.12 · **Reference facts:** none
- **Reference code:** none known

## What it does

Quadric edge collapse in parallel rounds on the GPU, with the multiple-choice idea of Wu and
Kobbelt 2002: groups of threads each sample about eight random edges and keep the cheapest as a
candidate; each candidate marks the triangles of its 1-ring, and a candidate whose marks all
survive is collapsed. On their test models it is about 17 times faster than a greedy CPU
implementation, with a geometric error between the greedy one and an earlier GPU method.

## Why we do not take it

The marking keeps whichever candidate wrote last, so the result depends on the scheduling of the
GPU threads, and the sample is random: neither fits deterministic mode (D24). The parallel C9 method
uses the order-independent rule of Oh et al. 2025 instead.

_Short note._
