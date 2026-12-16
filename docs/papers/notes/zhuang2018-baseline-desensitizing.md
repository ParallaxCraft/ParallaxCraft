# Zhuang, Cheong, Lee, Baseline desensitizing in translation averaging (CVPR 2018)

- **DOI:** 10.1109/CVPR.2018.00477 · **Link:** https://doi.org/10.1109/CVPR.2018.00477 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhuang_Baseline_Desensitizing_in_CVPR_2018_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (global engine, trial M1-18) · **Reference facts:** none
- **Reference code:** none known.

## What it does

A cross-product style translation averaging cost grows with the baseline length, so pairs with short baselines are given too little weight. The paper makes the cost independent of the baseline (its remedy, in our reading: reweight each pair by the current estimate of its baseline, so each pair contributes an angular error); details not checked for this note.

## What we take

A candidate for the translation step of the global trial (M1-18).
