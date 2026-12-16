# Ozaki, Uchino, Imamura, Ozaki Scheme II: a GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique (International Journal of High Performance Computing Applications 2026)

- **DOI:** 10.1177/10943420261467787 · **arXiv:** 2504.08009 · **Link:** https://doi.org/10.1177/10943420261467787 · **Open copy:** https://arxiv.org/pdf/2504.08009
- **Areas:** sparse, speed · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 and §5.6 (the adjustment's reduced camera system on large sets) and `plans/speed.md` (pxc-8qf8) · **Reference facts:** none
- **Reference code:** the authors released a CUDA implementation; its licence was not checked, and we do not need it (our GPU code is WGSL)

## What it does

Computes a double-precision matrix product on hardware whose fast matrix units are low-precision, by turning it into a number of exact small-integer matrix products. The earlier Ozaki scheme splits each matrix into slices of a few bits and multiplies all slice pairs: k slices cost k(k + 1)/2 products. Scheme II scales the matrices to integers and multiplies their residues modulo several small coprime numbers: s moduli cost s products, and the exact integer result is rebuilt by the Chinese remainder theorem. Each residue fits in 8 bits, so the products run on INT8 tensor cores without error. The accuracy grows by a fixed number of bits per added product, where the old scheme needed ever more products per added slice. This is the base method that `mazumder2026-ozaki-low-precision` generalises to other formats.

## Method

1. **Scale to integers.** Choose diagonal matrices D and E of powers of two (one per row of A, one per column of B) and truncate: A′ = trunc(D A), B′ = trunc(B E), with entries below 2^k_A and 2^k_B in magnitude.
2. **Choose s moduli** m₁ … m_s, pairwise coprime, as large as the format holds (for INT8: at most 256; for s = 16 the paper's table starts 256, 255, 253, 251, 247, 239, …). Let M be their product.
3. **Uniqueness condition.** The result is recovered uniquely if twice the largest possible entry of |A′||B′| is below M. With inner dimension q this bounds the usable bits: k_A + k_B ≈ log₂((M/2 − 1)/q). More moduli give more bits; the growth is linear in s.
4. **Residue products.** For each modulus: reduce A′ and B′ modulo m_t to the symmetric range (which fits INT8), multiply with the integer matrix unit (exact in INT32 accumulation for q < 2^17; block the product beyond), and reduce the product modulo m_t.
5. **Reconstruct.** Sum the residue products with the precomputed CRT weights, reduce modulo M to the symmetric range, and undo the scaling. This accumulation needs more than double precision (the implementation uses a double-double style sum).
6. **Two ways to set the scaling.** "Fast": bound the entries of |A||B| by the Cauchy–Schwarz inequality from row and column norms (cheap, overestimates, so fewer bits are kept). "Accurate": bound them by one extra low-precision product of magnitude matrices (one more product, tighter, more bits kept).
7. Special values (NaN, infinities, signed zeros) are not handled; detect them and fall back.

**Measured in the paper** (version 4 on arXiv): 14 or 15 moduli reach the accuracy of a native double-precision product on its test matrices; 16 are expected to give the full 53 bits when the entries of a row do not differ much in magnitude. On an RTX 4090 the native double-precision product runs at about 0.6 TFLOPS and the emulation with 14 moduli (fast variant) at 3.7, 6.9 and 9.8 TFLOPS for n = 2048, 4096 and 8192; the accurate variant at 3.5, 6.5 and 9.2. On a GH200 the emulation passes the native rate from n = 8192 (72 against 62 TFLOPS). At small sizes the conversion and kernel-launch overhead dominate and the emulation is slower than native.

## What we take

Nothing adopted; watch list, for the question of pxc-8qf8 (the dense blocks of the reduced camera system on large sets).

- **It is the one result of this family measured on our GPU model.** The 4090 has slow double precision (about 1/64 of its single-precision rate) and fast INT8 tensor cores, and the paper shows a gain of 6 to 16 times over the native double-precision product there, from n = 2048 up. The companion paper (`mazumder2026-ozaki-low-precision`) has no 4090 numbers.
- **What transfers to WGSL and what does not.** The tensor cores are reached through the vendor's matrix library, not through a portable shader. In WGSL we have 32-bit integers and the packed 8-bit dot product on ordinary cores; steps 1 to 5 are expressible, but the product rate would be that of ordinary integer arithmetic, not of the tensor cores. The paper's speed-ups are therefore an upper bound for a vendor-specific path and say little about a portable one. A portable variant should not copy the INT8 choice: with 32-bit integer accumulation on ordinary cores, larger moduli (for example 15- or 16-bit residues in 32-bit products, blocked so that sums stay exact) need fewer products for the same bits. That trade is ours to measure, not in the paper.
- **Where it could matter for us.** Dense products of at least a few thousand rows: the dense Cholesky updates of a large reduced camera system, not the small per-camera and per-point blocks, where the overhead dominates (the paper's small-size results). Our large-problem path is matrix-free PCG (sparse §5.6), which has no large dense product at all; the candidate is only the direct path on thousands of cameras with a dense separator.
- **Accuracy caveat for adjustment matrices.** The truncation in step 1 keeps a fixed number of bits relative to the largest entry of each row and column. A reduced camera system after Jacobi scaling has entries of similar size, which is the favourable case; without scaling (focal lengths in pixels beside rotations in radians) the small entries lose bits. Scale first, and compare against the CPU double-precision result in the kernel check.

## Pitfalls

- The result is "double-precision-like", not bit-identical to an IEEE product: sums are exact and rounded once, which is more accurate than a native product, so comparisons with the CPU path need a tolerance (the plan's numeric class `tolerant` for adjustment).
- The uniqueness condition depends on q; a product with a longer inner dimension needs more moduli or blocking.
- Fast variant: the Cauchy–Schwarz bound is loose for rows with one dominant entry, and bits are lost exactly there.
- The numbers above are from the paper's table for one implementation and driver; they are not measurements of ours.

_Written from the open copy (arXiv version 4; sections 2 to 4, tables 3 and 4). No stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
