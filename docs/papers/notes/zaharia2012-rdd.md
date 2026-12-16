# Zaharia et al., Resilient distributed datasets: a fault-tolerant abstraction for in-memory cluster computing (NSDI 2012)

- **DOI:** none (USENIX paper) · **Link:** https://www.usenix.org/conference/nsdi12/technical-sessions/presentation/zaharia · **Open copy:** https://www.usenix.org/system/files/conference/nsdi12/nsdi12-final138.pdf
- **Areas:** jobs, cluster · **Used by:** `plans/fv/jobs.md` §4.3 (rule: recompute a lost output from its inputs) · **Reference facts:** none
- **Reference code:** Apache Spark (Apache-2.0); not used.

## What it does

Datasets are immutable and partitioned, and are produced by coarse-grained transformations of other datasets. The system records the lineage (the transformation graph), so a lost
partition is recomputed from its inputs instead of being replicated or logged. The plan takes only this principle: lost outputs are recomputed from the recorded inputs.
