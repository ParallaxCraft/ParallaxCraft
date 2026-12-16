# Adinets, Merrill, Onesweep: a faster least significant digit radix sort for GPUs (arXiv 2022)

- **DOI:** none · **Link:** https://arxiv.org/abs/2206.01784 · **Open copy:** https://arxiv.org/pdf/2206.01784
- **Areas:** jobs · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/speed.md` S3 (sort by key) and S4 (C6 stable sort by cube key) · **Reference facts:** none
- **Reference code:** in NVIDIA CUB (Apache-2.0 with LLVM exception, from memory); not read.

## What it does

An LSD radix sort that does each digit pass with the single-pass scan of decoupled look-back, so a pass reads and writes the keys about twice instead of three times; about 1.5 times faster than the earlier CUB sort on large inputs. Stable, as LSD radix sorts are.

## Where it would help

The stable key sort of C6 and C8 on the device; same forward-progress caveat as `merrill2016-decoupled-lookback`.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
