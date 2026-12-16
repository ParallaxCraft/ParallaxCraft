# Mytkowicz, Diwan, Hauswirth, Sweeney, Producing wrong data without doing anything obviously wrong! (ASPLOS 2009)

- **DOI:** 10.1145/1508244.1508275 · **Link:** https://doi.org/10.1145/1508244.1508275 · **Open copy:** none found
- **Areas:** general · **Used by:** `plans/fv/platform.md` §3.10 rules 7 and 8 (`cargo xtask bench`) · **Reference facts:** none
- **Reference code:** none known

## What it does

It shows that changes to the setup of an experiment that look irrelevant (the size of the
environment variables of the process, the order in which object files are linked) move run times
by amounts as large as the effects that papers report, and can turn a speed-up into a slowdown. The
cause is where code and stack land in memory (alignment against cache lines and branch predictors).
A measurement on one fixed setup can therefore be biased, not only noisy.

## Method

1. Measure the same program under many variants of a setup factor that should not matter (for
   example environment sizes from empty to a few kilobytes, or many link orders).
2. Compare the spread across these variants with the effect under study; if it is of the same size,
   one setup gives no conclusion.
3. Remedies: randomise the setup across the repetitions so that the bias becomes part of the
   measured spread, and confirm a claimed cause by intervening on it (causal analysis).

## What we take

`cargo xtask bench` gives every sample process another environment size (the variable
`PARALLAXCRAFT_BENCH_PAD`), so a stack-alignment bias of one setup shows up as spread instead of a
fixed offset in both the baseline and the run under test. Link order is fixed by the build; it is
not varied.

## Pitfalls

Randomising the setup widens the spread, so more samples are needed to see a small change; that is
the honest price of the measurement.

_Open copy: none found; worked from the published abstract and our reading of the method._
