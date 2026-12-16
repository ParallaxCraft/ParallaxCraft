# Dean, Ghemawat, MapReduce: simplified data processing on large clusters (OSDI 2004)

- **DOI:** none for the OSDI paper (the 2008 Communications of the ACM reprint has its own DOI and is a different publication) · **Link:** https://www.usenix.org/legacy/publications/library/proceedings/osdi04/tech/dean.html · **Open copy:** https://static.usenix.org/event/osdi04/tech/full_papers/dean/dean.pdf
- **Areas:** cluster, jobs · **Used by:** `plans/fv/jobs.md` §4.3 (sources for the job model: task split and backup tasks) · **Reference facts:** none directly (the cluster runtime facts CR-* are observations of the reference app)
- **Reference code:** none (the system was not released).

## What it does

A job is split into map tasks that turn input pieces into intermediate key-value pairs, and reduce tasks that merge all values of a key. A master assigns tasks to workers, re-runs tasks that failed, and uses spare workers to repeat the slowest tasks.

## Method

1. Split the input into pieces; schedule one map task per piece, preferring a worker that holds the piece (locality).
2. Map outputs are partitioned by key into R parts on the worker's local disk; the master tells reduce tasks where they are.
3. A reduce task fetches its part from every map output, sorts by key, applies the reduce function.
4. Failure: a failed worker's tasks are scheduled again; map tasks it completed are scheduled again too because their output lived on its disk. Reduce outputs are written under a temporary name and renamed on completion, so a repeated task commits once.
5. Stragglers: when the job is near the end, the master starts duplicate (backup) executions of the tasks still running; the first to finish wins.
6. Deterministic functions give the same result however tasks are repeated.

## What we take

The task model of `plans/fv/jobs.md` §4.3: map and reduce tasks per stage (§4.4), backup tasks for slow tasks, and the rule that a committed completion closes the door for other attempts of the same logical task. We differ in that tasks are identified by stable item keys with computation keys over the inputs (a lost output is recomputed from its inputs, as in RDDs, Zaharia et al. 2012) and results are checked by hashes.

## Pitfalls

Backup tasks double the work near the end; limit them to stragglers by a measured threshold. The atomic rename is a property of the file system; our commit is a record in the job log, not a rename.
