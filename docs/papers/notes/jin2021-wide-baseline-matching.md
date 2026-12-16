# Jin et al., Image matching across wide baselines: from paper to practice (IJCV 2021)

- **DOI:** 10.1007/s11263-020-01385-0 · **Link:** https://doi.org/10.1007/s11263-020-01385-0 · **Open copy:** https://arxiv.org/pdf/2003.01587
- **Areas:** eval, sparse · **Used by:** `plans/fv/evaluation.md` §8.4 (orientation measures) · **Reference facts:** none
- **Reference code:** The benchmark code is published by the authors; its licence was not checked here.

## What it does

A benchmark for local features and matchers judged by the end result: the accuracy of the camera poses that come out of two-view and multi-view reconstruction, not the number of matches. It also shows that the choice of robust estimator and of matching rules changes the result as much as the descriptor does.

## What we take

The plan uses the measure of pose accuracy and the idea of judging features by orientation quality: angular errors of relative rotation and translation direction, accumulated as the share of pairs below each of a set of thresholds and averaged over thresholds (a mean average accuracy). The exact thresholds and the tracks used are in the paper and are not restated here.

(Short note: the paper is a passing reference in the evaluation plan.)
