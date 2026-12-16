# Georges, Buytaert, Eeckhout, Statistically rigorous Java performance evaluation (OOPSLA 2007)

- **DOI:** 10.1145/1297027.1297033 · **Link:** https://doi.org/10.1145/1297027.1297033 · **Open copy:** https://dri.es/files/oopsla07-georges.pdf (an author's page)
- **Areas:** general · **Used by:** `plans/fv/platform.md` §3.10 rule 7 (the warm-up apart from the work) · **Reference facts:** none
- **Reference code:** the authors' JavaStats tool; not used

## What it does

It shows that the common ways of reporting performance (best of n, mean of n without an interval)
lead to wrong conclusions, and gives a method: separate start-up performance from steady-state
performance, repeat at the right level, and compare with confidence intervals or analysis of
variance.

## Method

1. **Start-up performance:** start a new process for each sample and time its first run; the mean
   over processes with its confidence interval (Student's t for few samples) is the result.
2. **Steady state:** in each of several processes, run rounds until the coefficient of variation
   of the last few rounds falls below a threshold; the mean of those rounds is that process's
   sample; then the interval across processes.
3. **Compare two systems:** a difference counts only when the confidence intervals do not overlap
   (or by a t-test / ANOVA for several systems).

## What we take

The split of step 1 and step 2: a GPU kernel row of `cargo xtask bench` reports its warm-up (opening
the device, the first pass that compiles the pipeline) apart from its steady-state time, and the
speed record reports the runner start-up of a stage apart from its compute time
(platform §3.10 rule 7). Samples are new processes.

## Pitfalls

Best-of-n hides the spread and is biased low; the kernel rows use the best of a few rounds inside a
process only as that process's steady-state sample, and the comparison is across processes.
