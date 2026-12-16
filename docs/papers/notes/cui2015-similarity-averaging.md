# Cui, Tan, Global structure-from-motion by similarity averaging (ICCV 2015)

- **DOI:** 10.1109/ICCV.2015.105 · **Link:** https://doi.org/10.1109/ICCV.2015.105 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2015/papers/Cui_Global_Structure-From-Motion_by_ICCV_2015_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (global SfM, translation step) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Global SfM that solves translation and scale together by averaging similarity transforms: each pair's local reconstruction gives a relative similarity, and depths of the shared points fix the relative scales. Avoids the weak conditioning of translation averaging from directions alone, notably on near-collinear motion such as a strip of aerial images.

## Where it would help

Relevant to strips and corridors (UAV lines), where direction-only translation averaging degrades; a candidate translation step of a global path in §5.5.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
