# Kalibera, Jones, Rigorous benchmarking in reasonable time (ISMM 2013)

- **DOI:** 10.1145/2464157.2464160 · **Link:** https://doi.org/10.1145/2464157.2464160 · **Open copy:** https://kar.kent.ac.uk/id/document/3127886 (the university repository)
- **Areas:** general · **Used by:** `plans/fv/platform.md` §3.10 rules 7 and 8 (`cargo xtask bench`, the spread of a baseline) · **Reference facts:** none
- **Reference code:** none known
- **Also:** the same paper has a SIGPLAN Notices DOI, 10.1145/2491894.2464160; the open copy (the authors' accepted manuscript) names the ISMM one as its version of record.

## What it does

A benchmark result varies at several levels at once: between the rounds inside one process,
between processes, between builds. The paper measures how much variation each level adds and
spends the repetitions where the variation is, which gives a given precision in much less time than
repeating everything at the deepest level. It also says how to report a speed change: a ratio of
means with a confidence interval, not a single difference.

## Method

1. Pick the levels of repetition of the experiment (the paper's: the measured iteration, the
   process execution, the compilation of the system). Run a pilot experiment with several repetitions at every level.
2. Decide by inspection which first rounds of a process are warm-up (not in a steady state) and
   drop them; the rest are taken as independent and identically distributed within a process.
3. From the pilot, estimate the variance that each level adds (a random-effects split of the
   total variance) and the cost of one repetition at each level.
4. Choose the repetition count of each level so that the variance of the overall mean is least
   for the time available: a level that adds little variation, relative to its cost, gets one
   repetition; the expensive level that varies most gets the repetitions.
5. Report the effect size as the ratio of the mean times of the two systems with its confidence
   interval (by bootstrap over the hierarchy, or a closed form), and call a change only when the
   interval excludes 1.

## What we take

`cargo xtask bench` repeats at the process level (a new process per sample) because the variation
between processes is the larger one for compiled code with no JIT, and keeps every sample. The
verdict of a row asks that a slowdown be above both the margin of rule 8 and every baseline
sample: a cheap, conservative stand-in for the interval of step 5 with three to five samples. A
change of method (a confidence interval by bootstrap) is a follow-up when rows have more samples.

## Pitfalls

Too few samples at the level that varies most make any interval meaningless; a run under host
load breaks the identical-distribution assumption, so such rows are upper bounds and not compared.
