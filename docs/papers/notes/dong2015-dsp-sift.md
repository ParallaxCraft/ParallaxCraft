# Dong, Soatto, Domain-size pooling in local descriptors: DSP-SIFT (CVPR 2015)

- **DOI:** 10.1109/CVPR.2015.7299145 · **Link:** https://doi.org/10.1109/CVPR.2015.7299145 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2015/papers/Dong_Domain-Size_Pooling_in_2015_CVPR_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.2 (detector and descriptor), as a variant of the descriptor · **Reference facts:** none
- **Reference code:** the authors' code builds on VLFeat (BSD-2); its own licence not checked here, so Paper only until read.

## What it does

Pools SIFT gradient histograms over several sizes of the support region around the detected scale, instead of the one size the detector gives, and averages them. The pooled descriptor is less sensitive to scale error and to the exact support size and matched better than plain SIFT in the paper's wide-baseline tests, at the cost of computing the histogram at a handful of sizes.

## Where it would help

A drop-in change to the descriptor of §5.2 that keeps the 128 bins, so the matcher, the 8-bit storage and RootSIFT are unchanged. Worth a measured trial on `phone-28` match counts before any decision; the GPU kernel would sample the extra sizes from the same pyramid levels.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
