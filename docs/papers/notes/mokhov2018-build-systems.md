# Mokhov, Mitchell, Peyton Jones, Build Systems à la Carte (ICFP 2018)

- **DOI:** 10.1145/3236774 · **Link:** https://doi.org/10.1145/3236774 · **Open copy:** https://www.microsoft.com/en-us/research/uploads/prod/2018/03/build-systems.pdf
- **Areas:** jobs · **Used by:** `plans/fv/jobs.md` §4.3 "Item keys inside batches", "Lookup over variants"; §4.5 rule 5 (the task cache and its repair); `plans/plan.md` §4.3 "Cache key" · **Reference facts:** none
- **Reference code:** the paper's executable Haskell models, published by the authors; nothing of it is read or used.
- **Not verified:** the publisher's page refused an automated read; the open copy's first page has this title and these authors.

## What it does

The paper takes build systems apart into two independent choices: a **scheduler**, which decides
in what order tasks run, and a **rebuilder**, which decides whether a task's stored result can be
used again or it must run. Make, Excel, Shake, Bazel, CloudBuild, Nix and others are then points in
one design space, and new combinations follow. It names the properties that matter: a build is
*minimal* when it runs each task at most once and only when an input changed, and it has *early
cutoff* when a task whose new result equals the old one stops its dependants from running again.

## Method

1. A task computes the value of one key from the values of other keys; a build system brings a
   store of values up to date for a target key.
2. Dependencies are static when they are known before the task runs and dynamic when the task
   asks for them while it runs. Static dependencies allow a precomputed topological order;
   dynamic ones need a *restarting* scheduler (abort a task whose dependency is not ready, run it
   again later) or a *suspending* one (pause the task, build the dependency, resume).
3. Rebuilders, from least to most information kept between builds:
   - a *dirty bit* per key (Make's file times are one form): minimal, but no early cutoff;
   - *verifying traces*: for each key, the hashes of the dependency values it was built from; a
     key is up to date when its dependencies still hash the same; gives early cutoff;
   - *constructive traces*: a verifying trace plus the result value itself, possibly many per key
     and shared between machines; a key can take a result that some other build made (a cloud
     cache);
   - *deep constructive traces*: the result keyed by the hashes of the terminal inputs only (not
     of the intermediate dependency values); cheap to check, but early cutoff is lost, because an
     intermediate value that came out the same is never compared.
4. Every combination of a scheduler and a rebuilder that fits the dependency kind is a correct
   build system; the paper shows each known system as such a pair.

## What we take

Our task cache is a constructive-trace rebuilder with a restarting-like scheduler: a task key hashes
the kernel, its version, the numeric class, the execution profile, the parameters and the hashes of
the **bound** inputs, that is, the committed outputs of the tasks it reads (`crates/coord/src/cache.rs`
`task_key`). Because the key uses the dependency outputs and not the terminal inputs, an upstream
task that computes the same bytes again keeps every downstream key: early cutoff. Item keys
(pxc-9zrq) apply the same trace to each independent item of a batch, without the batch's membership
in the key, so a rebatched plan finds the items again. We differ from the paper's model in two
ways: a stored result is never trusted on its trace alone (the bytes pass the store's checks before
a hit, and an unavailable result is retired and repaired by a record, jobs §4.5 rule 5), and the
first committed result of a key stays its binding (a later equal key never replaces it), so replay
derives the same choice.

## Pitfalls

A deep trace (keys over terminal inputs only) is tempting because it needs no intermediate hashes,
but it loses early cutoff; keep the bound outputs in the key. A key must hold every value the task
reads: batch-local context that the key leaves out makes the trace wrong, which is why a kind turns
item reuse on only after a test shows that membership and order do not change an item's bytes.
Non-deterministic tasks break the verifying-trace assumption; a `tolerant` kind keys its numeric
class and profile so that results of different profiles are never mixed.
