# Mazumder, Calotoiu, Hoefler, FP64 is all you want, INT8 is all you need, FP4/6/8 is all you have (arXiv 2026)

- **arXiv:** 2609.37693 · **Link:** https://arxiv.org/abs/2609.37693 · **Open copy:** https://arxiv.org/pdf/2609.37693
- **Areas:** sparse, speed · **Used by:** `crates/ba/src/ozaki.rs` and `crates/ba/src/gpu/` (pxc-8qf8: built and measured, not the default; `plans/speed.md` C3 decision 5) · **Reference facts:** none
- **Reference code:** a CUDA library built on cuBLASLt and CUTLASS; licence not checked. We do not need it: our GPU code is WGSL.

## What it does

Treats the Ozaki II emulations of a double-precision matrix product as one family and picks, for
a given low-precision format, accumulator and inner dimension, the scheme that needs the fewest
low-precision matrix products. On the Blackwell GPUs it times (B200, B300, RTX PRO 6000), the
INT8, FP8 and FP4 schemes run faster than the GPU's own FP64 products wherever both were timed,
up to 83 times on B300.

## Method

1. Scale each row of A and each column of B by a power of two so its largest entry fits 53 bits,
   and truncate to integers (exact apart from the truncation of small entries).
2. Pick a set of pairwise coprime moduli whose product is larger than twice K times the largest
   possible product of two entries (the range of the exact integer result).
3. For each modulus, write every entry's residue as a combination of values the low-precision
   format holds ("limbs" at a base), and issue the products of those planes as ordinary
   low-precision matrix products. With INT8 and INT32 accumulation every modulus up to 256 needs
   one product; 16 coprime moduli cover FP64 at inner dimensions up to about 2^17. FP8 and FP4
   need two or more limbs per modulus, and Toom-style or searched combinations lower the count.
4. Reduce each accumulated sum modulo its modulus, rebuild the integer product by the Chinese
   remainder theorem, round once, undo the scaling.
5. The best scheme for a format comes from an exact search over candidate forms (an integer
   program over the moduli and their forms); lower bounds show it is close to the least possible
   count. Counts at K = 2^14: INT8 16, FP8 30, FP4 59.

## What we take

- The integer route (INT8 residues, 16 products) is the simplest and is exact under INT32
  accumulation. Our portable GPU code (WGSL) has no tensor cores and no f64, but it has the packed
  4 x 8-bit integer dot product (`dot4I8Packed`), which is enough for the residue products on the
  ordinary cores. Whether that beats the 4090's native FP64 rate (about 1/64 of FP32) and the CPU
  is the measurement of pxc-8qf8, for the reduced camera system of large sets only.
- The paper's numbers are for Blackwell GPUs; it does not test the RTX 4090 or any Ada GPU.
- CUDA 13's cuBLAS ships an FP64 emulation of this family (the paper's baseline); a CUDA-only
  path would not run on our other backends.

## Pitfalls

- Truncation in step 1 loses the low bits of entries far below the largest in their row or
  column: on rows with a large spread the result can be less accurate than native FP64 unless the
  scheme keeps more bits (more moduli, more products).
- The FP8 and FP4 schemes rely on the matrix unit adding integers up to 2^24 without rounding; the
  paper notes that Ada's FP8 units keep only about 13 to 14 fractional bits in accumulation, which
  breaks that, so on a 4090 only the integer route is exact.
- The gain is for large dense products; the scaling, residue and reconstruction passes dominate at
  small sizes.

## What we measured (pxc-8qf8, RTX 4090 through Vulkan, i9-14900K, the shared host)

- **Our form.** The 16 moduli up to 256 of the integer route, with two changes of our own: rows
  are rounded to their integers, not truncated (half a unit less error, same cost), and the
  scaling width follows the inner dimension (59 bits at K = 64 down to 53 at 2^17) instead of a
  fixed 53, so short products keep more bits. Reconstruction in 128-bit integers with one
  rounding to nearest even. The CPU and the GPU give the same bits (exact integer arithmetic: no
  order dependence, so the deterministic mode keeps it).
- **Accuracy.** On rows of similar scale the emulated product is within one unit of the exact
  sum (plain f64: 1.6 units); on rows spread over 11 decades it is within its proven bound
  (11.4 units against 7.9 for plain f64): the pitfall above is real but bounded.
- **Rate.** The residue products (`dot4I8Packed` on the ordinary cores, 64 × 64 tiles) run at
  2.3–2.5 TFLOP/s equivalent from K = 2048 up, about 20 times the CPU's f64 products (117–162
  GFLOP/s on 32 threads, register-blocked). With the scaling, transfer, residues and read-back
  around it the whole product is 78 GFLOP/s at 512³, 265 at 2048³ and 463 at 4096³: worth it
  only from about 1024³.
- **In the adjustment.** The reduced camera system of a real set is sparse enough that the
  block-sparse CPU factorisation wins: gopro-415 at 1/4 (2,491 unknowns, 78 % of the blocks)
  162 ms sparse, 197 ms dense on the CPU, 206 ms dense with GPU products; a nadir block of 1,000
  images (10 %) 57 ms sparse against 1.5–1.7 s dense. Only a fully coupled system gains: 12,000
  unknowns (2,000 images) 25.6 s sparse, 11.9 s dense CPU, 7.6 s dense GPU, the solutions within
  10⁻¹² of each other.

_The paper's GPUs have matrix units for INT8; a 4090 through WGSL does not reach them. The method stays in the library for a large dense front (a later milestone's merged blocks), not in the default path._
