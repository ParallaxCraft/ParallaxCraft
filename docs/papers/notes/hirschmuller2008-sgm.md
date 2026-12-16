# Hirschmüller, Stereo processing by semiglobal matching and mutual information (IEEE TPAMI 2008)

- **DOI:** 10.1109/TPAMI.2007.1166 · **Link:** https://doi.org/10.1109/TPAMI.2007.1166 · **Open copy:** none
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (later option for vertical aerial images) · **Reference facts:** none
- **Reference code:** No official code known; the method has several open implementations under various licences (not checked). Treat as paper only until a licence is checked.; Paper only

## What it does

A stereo method that approximates a global smoothness energy on the whole image by summing 1-D dynamic-programming costs along many straight paths through each pixel. It sits between local window matching (fast, noisy) and full 2-D optimisation (slow), and is the common choice for dense matching of rectified pairs.

## Method

1. Rectify the pair so that matches lie on the same row. Choose a disparity range D.
2. Build a cost volume C(p, d): the matching cost of pixel p at disparity d. The paper uses mutual information (a hierarchical, iterated estimate of the joint intensity histogram) and notes that simpler costs also work.
3. For each of 8 or 16 path directions r, compute the path cost L_r(p, d) = C(p, d) + min( L_r(p - r, d), L_r(p - r, d - 1) + P1, L_r(p - r, d + 1) + P1, min_i L_r(p - r, i) + P2 ) - min_k L_r(p - r, k). P1 is a small penalty for a one-step disparity change, P2 a larger penalty for a jump; the paper lowers P2 where the image gradient is large. The last term only stops the values growing.
4. Sum the path costs: S(p, d) = sum_r L_r(p, d); choose the d that minimises S for each pixel.
5. Check left-right consistency to remove occlusions and mismatches, fill small gaps, and optionally refine to sub-pixel by fitting a parabola.

Complexity is O(W H D) time and memory per path set.

## What we take

The plan lists it only as a later option for vertical aerial images (rectified pairs). It is not in the MVP. The default dense stage is multi-view depth-map estimation, not rectified stereo.

## Pitfalls

The cost volume is large (W H D values); tile it. Path sums need the paths to cross tile borders, so tiles must overlap. The values of P1 and P2 are scene dependent; the paper's values are not restated here. The patent position of the method was not checked: check it before any use.
