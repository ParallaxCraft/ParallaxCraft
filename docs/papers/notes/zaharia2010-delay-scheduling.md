# Zaharia et al., Delay scheduling: a simple technique for achieving locality and fairness in cluster scheduling (EuroSys 2010)

- **DOI:** 10.1145/1755913.1755940 · **Link:** https://doi.org/10.1145/1755913.1755940 · **Open copy:** https://cs.stanford.edu/~matei/papers/2010/eurosys_delay_scheduling.pdf
- **Areas:** jobs, cluster · **Used by:** `plans/fv/jobs.md` §4.3 (sources of the model), §4.7 (locality wait) · **Reference facts:** CR-070
- **Reference code:** implemented in Hadoop (Apache-2.0); not needed.

## What it does

A fair scheduler would run the next job in line on a free node even if that job's data is elsewhere, losing locality. Delay scheduling lets that job wait for a short time for a local slot, and in the meantime lets a later job that does have local data use it. A little waiting gives nearly full locality with little loss of fairness.

## Method

1. When a node frees a slot, take the job with the lowest share first.
2. If it has a task whose input is on that node, run it, and reset its wait.
3. Otherwise skip it and offer the slot to the next job; record that it was skipped (wait counter, in time or in skipped offers).
4. A job that has waited longer than a bound D may launch a non-local task. The paper extends this to several levels (node, rack) with a bound for each; it shows that a wait of a few seconds is enough in its workloads.

## What we take

Plan §4.7: if a task fits a worker but its inputs are in another worker's cache, wait a short time (Proposal: at most 2 s) before giving it away. The reference app's scheduler ignores locality (CR-070), so this is an improvement we keep.

## Pitfalls

The wait must be shorter than a typical task; if tasks are very long relative to D the effect is small. Starvation is bounded by D, which must stay a stated constant.
