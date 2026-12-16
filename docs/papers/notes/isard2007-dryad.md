# Isard, Budiu, Yu, Birrell, Fetterly, Dryad: distributed data-parallel programs from sequential building blocks (EuroSys 2007)

- **DOI:** 10.1145/1272996.1273005 · **Link:** https://doi.org/10.1145/1272996.1273005 · **Open copy:** https://www.microsoft.com/en-us/research/wp-content/uploads/2007/03/eurosys07.pdf
- **Areas:** jobs, cluster · **Used by:** `plans/fv/jobs.md` §4.3 (sources for the job-graph model) · **Reference facts:** none
- **Reference code:** none known (system internal to Microsoft)

## What it does

A runtime for distributed jobs written as a directed acyclic graph: each vertex is a sequential program, each edge is a channel (file, pipe, or in-memory FIFO) that carries data between vertices. A job manager places vertices on machines, runs them when their inputs exist, and re-runs vertices that fail.

## Method (as we use it)

1. The job is a graph of stages; a stage is a set of identical vertices, and edges connect stages by pointwise or all-to-all patterns.
2. A vertex runs when all its inputs are complete, so scheduling follows data availability and can use locality.
3. Failed or slow vertices are re-executed; this is safe because vertices are deterministic functions of their inputs.
4. The graph can be rewritten at run time (for example adding aggregation vertices when the data sizes are known).

## What we take

The plan takes the idea of a graph of stages whose vertices are deterministic functions of committed inputs, so that a lost output is recomputed from its inputs and a duplicate attempt can be discarded. The plan adds its own commit and retirement records (logical task, variant, seed, attempt, output hashes), which this paper does not have.

## Pitfalls

Re-execution is only correct with determinism; the plan's deterministic mode (D24) is the condition. The paper predates later systems (Spark's resilient distributed datasets, delay scheduling) which the plan cites together with it.
