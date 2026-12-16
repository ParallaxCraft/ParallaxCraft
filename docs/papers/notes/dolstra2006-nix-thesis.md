# Dolstra, The Purely Functional Software Deployment Model (PhD thesis, Utrecht University 2006)

- **DOI:** none · **Link:** https://edolstra.github.io/pubs/phd-thesis.pdf · **Open copy:** https://edolstra.github.io/pubs/phd-thesis.pdf
- **Areas:** jobs · **Used by:** `plans/fv/jobs.md` §4.5 "Lifetime and clean-up" (mark from roots, follow only references that need bytes, delete in batches with a durable record, never during a publication) · **Reference facts:** none
- **Reference code:** Nix (LGPL 2.1, copyleft): **Paper only**; nobody reads its code.
- **Not verified:** the university repository refused an automated read; the open copy's title page has this title, author, university and year (defended 18 January 2006).

## What it does

The thesis describes Nix: every built component lives in a store under a name derived from a hash
(of its build inputs, or in the intensional model of chapter 6, of its content), components never
change once made, and the dependency graph between store objects is known. This makes deployment
safe and makes unused components removable by a garbage collector over the store (section 5.6).

## Method

The collector of section 5.6, as we use its ideas:

1. **Roots.** A registered set of root objects: user environment generations (every generation the
   user has not deleted), explicit root registrations, and *temporary roots* that running
   processes log for the objects they are about to read or create.
2. **Live set.** The closure of the roots under the references relation. References come from
   scanning a component's files for the hashes of other store objects (conservative, as in a
   conservative memory collector); options can also keep the build-time inputs or the outputs of
   live derivations.
3. **Dead set.** Every store object not in the live set.
4. **Deletion order.** Dead objects are deleted in topological order, referrers before the objects
   they refer to, so an interrupted collection never leaves a valid object whose references are
   gone (the closure invariant).
5. **Concurrency.** A stop-the-world collector takes an exclusive lock that every other operation
   shares; the concurrent collector instead reads each process's log of temporary roots under a
   lock that keeps that process from adding new ones while the collector decides, and so allows
   builds to run while it collects.

## What we take

The mark-and-delete clean-up of `crates/coord/src/cleanup.rs` (pxc-9zrq): the roots are the
revisions that a head names (the accepted history, which undo reaches) and the pinned revisions of
jobs that are not ended (Nix's generations), the user's pins (registered roots), and what an open
job may still read or commit (temporary roots). We do not scan bytes: every artifact declares its
references in its container's chunk 0, and only a reference that needs its target's bytes keeps it;
a provenance reference keeps nothing, and a reference list that cannot be read stops the clean-up
before it removes anything. We delete in Nix's order, referrers first, so a stop between two
removals leaves no kept artifact with a removed target. Instead of locks, the coordinator is the
project's one sequencer: a batch is decided, recorded durably, and removed with no grant or commit
in between, and its reachability is checked again right before (and after a stop, before it goes
on). Because a host cannot know an artifact that a worker has not reported yet, an unreferenced
artifact also waits a grace period from the first scan that listed it (jobs §4.5), which Nix does
with temporary roots instead.

## Pitfalls

Conservative scanning can keep garbage (a hash string that only looks like a reference) and can
miss a hidden reference; declared references avoid both but must be complete, so a kind whose
artifact needs another's bytes must declare it. Deleting in an arbitrary order breaks the closure
invariant on interruption. A root registered after the collector decided, but before the object is
used, is the race that the lock (Nix) or the sequencer and the re-check (ours) closes.
