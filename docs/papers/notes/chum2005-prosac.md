# Chum, Matas, Matching with PROSAC: progressive sample consensus (CVPR 2005)

- **DOI:** 10.1109/CVPR.2005.221 · **Link:** https://doi.org/10.1109/CVPR.2005.221 · **Open copy:** http://cmp.felk.cvut.cz/~matas/papers/chum-prosac-cvpr05.pdf
- **Areas:** sparse · **Used by:** `plans/fv/platform.md` §3.10 (cost table, matching and verification row) · **Reference facts:** none
- **Reference code:** none known from the authors; PROSAC appears in other libraries under their own licences, not read.

## What it does

RANSAC draws minimal samples uniformly. PROSAC draws them first from the best-ranked correspondences (for example the lowest ratio-test score) and widens the pool step by step towards all of them, so that good samples come early when the ranking is informative and the method falls back to RANSAC when it is not.

## Method

1. Sort the N correspondences by a quality score, best first.
2. Keep a pool size n, starting at the minimal sample size m. Follow a fixed schedule that sets how many samples T_n are drawn while the pool has size n; the schedule is the one that RANSAC would give if it drew T_N samples from all N, spread over the growing pools (the recursion is T_{n+1} = T_n · (n+1)/(n+1−m)).
3. A sample draws m−1 points from the pool of size n−1 and always includes the newest point n.
4. Fit the model, count inliers, keep the best, as in RANSAC.
5. Stop when two conditions hold: the model is unlikely to have arisen by chance (a non-randomness test on the inlier count in the pool) and the chance that a better model exists in the unseen part is below a limit.

## What we take

The plan only names it in the cost table. It is a possible way to cut RANSAC samples when the ratio-test score ranks matches well; the first version uses the baseline of `plans/fv/sparse.md` §5.4 (LO-RANSAC). Not in MVP unless a trial asks for it.

## Pitfalls

- The ranking must correlate with correctness; an uninformative score gives plain RANSAC with a little overhead.
- The stopping conditions are subtle; the paper gives the exact tests. The constants (significance levels) were not copied here and should be taken from the paper when implemented.
