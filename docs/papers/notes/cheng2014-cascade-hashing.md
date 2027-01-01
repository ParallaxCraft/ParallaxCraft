# Cheng, Leng, Wu, Cui, Lu, Fast and accurate image matching with cascade hashing for 3D reconstruction (CVPR 2014)

- **DOI:** 10.1109/CVPR.2014.8 · **Link:** https://doi.org/10.1109/CVPR.2014.8 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2014/papers/Cheng_Fast_and_Accurate_2014_CVPR_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (descriptor matching: approximate candidate search, for example cascade hashing), `plans/fv/platform.md` §3.10 (matching and verification) · **Reference facts:** FE-059 (the reference app: exact all-against-all search on the GPU, Hamming distance), as the alternative
- **Reference code:** authors' code (CasHash) on the authors' page; licence not checked. **Paper only.**

## What it does

Fast matching of SIFT descriptors between two images with a three-stage cascade of locality-sensitive hashing (LSH), so that the exact distance is computed for only a few candidates per query. It targets image matching for 3D reconstruction, where matching all pairs of many images dominates the time.

## Method

1. Project each descriptor with random hyperplanes (the sign of a random projection gives one bit), giving short binary codes of m bits (m = 8 or 10 in the paper) for L independent hash tables (L = 6 in the paper), and a long binary code of 128 bits.
2. Preprocessing, per image: compute the L short codes and the 128-bit code of each descriptor; build for the target image a table of buckets keyed by each short code.
3. For a query descriptor of the other image:
   a. Hashing lookup: collect the target descriptors that fall into the query's bucket in any of the L tables (the union).
   b. Hashing remapping and ranking: compute the Hamming distance between the 128-bit codes of the query and each candidate, and keep the top k (k up to about 10; the paper says L and k are generally no more than 10), using a table keyed by Hamming distance so that no sort is needed.
   c. Exact search: compute the Euclidean distance to the k candidates, take the nearest two, and apply Lowe's ratio test.
4. Cost: the hashes cost O(d m L N) for N descriptors of dimension d; the lookup stage per query costs about O(T_H L N / 2^m) Hamming distances, plus k exact distances.

## What we take

The plan calls for an approximate candidate search with a bounded shortlist, "for example cascade hashing or a k-d forest", then exact distances inside the shortlist, the ratio test and the mutual check (§5.4), and T-MATCH-0 chooses between it and the exact blocked search per device class. If cascade hashing is chosen, we write it from this paper. Departures: the shortlist distances are exact integers on the stored 8-bit RootSIFT, the ratio test is integer (25 d1² < 16 d2², for 0.8), the hash projections and tie rules are fixed inputs of the computation key so the result is repeatable.

Built (pxc-psbs, 2026-12-31, `parallaxcraft_match::shortlist`; numbers in sparse §5.4): three changes to the paper. The projections are orthogonal ±1 ones, from two Walsh-Hadamard transforms with fixed signs. Each key point looks in five buckets of a table, those across its weakest key bits, as in Lv et al. 2007 (Multi-probe LSH, VLDB): the recall on `phone-28` rose from 88 % to 98 %. The shortlist only proposes: the locations that pass the ratio test in it are searched exactly, so a missed second neighbour never accepts a wrong match.

## Pitfalls

- Recall depends on m, L and k; a missed true neighbour is not recovered. Measure recall against the exact search for the verified matches and view-graph links.
- Bucket-order dependence: with multi-threading the candidate set must be sorted by descriptor id before ranking so ties do not depend on scheduling.
- Hash projections are random; the seed is part of the version.
