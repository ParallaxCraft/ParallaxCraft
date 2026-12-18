# Project format

This document fixes the native project of ParallaxCraft (format family
`parallaxcraft-project`, format 1; revision manifests format 2). The design is in `plans/fv/platform.md` §3.4 and
`plans/fv/jobs.md` §4.5 and §4.6. The code is `parallaxcraft-project` and `parallaxcraft-store`.

## Layout

A project is two entries side by side (D20): the head file `<name>.pxc` and its data folder
`<name>.files/`. The data folder keeps the document apart from the job system's working state.

```text
<name>.pxc                           head file: format family, format, project id. Written once.
<name>.files/                        the data folder; the paths below are relative to it
  lock                               the single-instance lock file. Fixed name; never removed or replaced.
  project/                           the document
    head.toml                        a copy of the head file (it ties the folder to its head file)
    leases/<epoch>.toml              one lease for each epoch (each start of a writer)
    heads/<epoch>-<seq>.toml         heads: publication decisions with their new revision, or none
    revisions/ab/<hash>.toml         revision manifests, named by the plain BLAKE3 of their bytes
  products/
    artifacts/ab/cd/<hash>           artifacts (docs/artifact-format.md), named by content
    packs/<hash>                     an empty file for each published container that carries items, durable before it is confirmed
    <kind>/products.toml             the products of one kind in the current revision (an index)
  cache/<epoch>-<seq>.toml           completion and repair records, retirements of bindings (also of item bindings)
  exports/<epoch>-<seq>.toml         export intents, staging records, outcomes
  reports/                           quality reports
  view/surface-<header>-r<rule>.tiles  the display tree of a published surface (levels of detail of the 3D view,
                                     `surface.tiles`): a cache, never a product; made on the first view
  run/                               the job system's working state
    requests/<epoch>-<seq>.toml      request records
    marks/<epoch>-<seq>.toml         durable marks
    jobs/<job id>/job.toml           the job request (written once)
    jobs/<job id>/plans/<epoch>-<seq>.toml      stage plan records
    jobs/<job id>/attempts/<epoch>-<seq>.toml   the attempt ledger
    jobs/<job id>/state/<epoch>-<seq>.toml      job decisions
    cleanup/<epoch>-<seq>.toml       quarantine decisions, pins, delete batches and their ends
    reserve                          the allocated recovery reserve (16 MiB, real storage)
    tmp/<node>/                      temporary files before publication; never listed as artifacts
    located/ab/cd/<hash>             the pack that holds a packed item: a help, never flushed, rebuilt from products/packs/
    quarantine/                      damaged files that the host moved out of products/artifacts/, and one-line
                                     records `damaged-location <item> <pack>` of damaged packed items, which stay in their pack
```

**Packed items.** An item that a pack carries (docs/artifact-format.md "Packed items") is read from
its range in the pack. A lookup tries the item's own file, then the pack that `run/located/` names,
then the packs that `products/packs/` names (each index read once a handle, and the missing entries
written again). A location that a quarantine record names is passed over, so another pack or a
recomputation can hold the item again.

**Project paths.** A project path is the head file `<name>.pxc` or the data folder `<name>.files`,
nothing else, in every front end (the GUI, the CLI, MCP and the pipeline file's `project.path`);
the CLI's `project create` and a pipeline file in `create` mode name the new project the same way.
Where a front end asks for a name (`Project::create`, the GUI's dialog), it is given without
`.pxc`; a name that ends in `.pxc` or `.files` is refused with a message that says so. The head
file and the folder must belong together: the copy `project/head.toml` names the same project as
the head file, or the open is refused. A folder with no head file is a half-made project (see
"Creation") and does not open.

**The index by kind.** `products/<kind>/products.toml` lists the products of one kind in the
current revision (`[[product]]` with `id`, `block`, `scope`, `current`, `job`, `header` and
`file`, the header's place relative to `products/`). It is derived from the current revision, not
a record: it is replaced at each publication of a revision and made again at each open for
writing; a kind that the revision no longer has loses its file. The revision stays the truth.

**What can be deleted.**
- `run/`, when no job runs or is paused (a paused job resumes from its records there). The project
  opens: the request records, job folders, clean-up records (pins and quarantine decisions too)
  and marks are gone, and a writer that finds `run/` missing makes it again and records the reset
  in its lease (`run_reset = true`; "Replay"). New job ids stay above every job that the records
  of the document name.
- `cache/`, at the cost of recomputation: no step is skipped as unchanged until its results are
  made again, and the clean-up keeps nothing for those records.
- `products/<kind>/` index files (made again at the next open for writing).
- `view/`, the display caches of the 3D view: made again when a surface is shown (the view draws
  an even sample of it meanwhile). A file of a surface no longer published, or of an older level
  rule, is never read.

A record file with more than one record is `<epoch>-<first>-<count>.toml`. Numbers in names are
canonical decimals; epochs and sequence numbers start at 1.

## Head file

The app identifies a head file by its content, never by the extension alone: other programs use
`.pxc` too. A rename of the project does not change the head file.

```toml
# ParallaxCraft project. Open this file with ParallaxCraft.
family = "parallaxcraft-project"
format = 1
project = "<32 lower-case hex digits>"
```

A file whose `family` is not `parallaxcraft-project` is refused as "not a ParallaxCraft project". A
`format` other than 1 is refused as unsupported.

## Record files

Every record, lease, and mark is published whole with no replacement (a temporary file, flushed,
then a publication that fails when the final name exists, then the folder chain flushed). It carries
its length and checksum:

```text
pxc-record 1 <body length, decimal> <BLAKE3 of the body, 64 lower-case hex>\n
<body: exactly that many bytes of TOML>
```

A body has no size limit of its own: a plan record grows with the photo set. A reader reads the header
line first. A file whose length is not the one its header states is damaged, and is not read further;
a whole file above the read budget of the machine (three quarters of its memory) is refused with its
size and the budget, and is not damage. A file under a final name that fails its length and checksum
is a storage error, never an incomplete tail: publication with no replacement never leaves a short
file under a final name.

A sequenced record file holds adjacent sequence numbers:

```toml
epoch = "<epoch>"
first = "<first sequence number>"
count = "<number of records>"

[[items]]
# one table for each record, in the schema of its stream
```

The epoch, first, and count must agree with the file name.

## One writer, epochs, and the order

- **Write authority.** A process has write authority only when (1) the operating system reports
  that the project folder is on a local file system (the list is in "Native operations" below),
  (2) it holds the exclusive operating-system lock on `lock`, and (3) the operations of the store
  work there: right after the lock and the flush of the parent entry, a check in
  `run/tmp/check-<unique>/` publishes a file and a folder onto an existing name (a file, an empty
  folder; both must be kept) and onto a new one, and flushes a file and the folder. Otherwise it
  opens the project read-only, with the reason: another process holds the lock, a network file
  system, a file system not known to be local, a missing operation, or the next epoch was taken.
  A new project is made only on a local file system.
- **Epochs.** Each start of a writer takes the next epoch: before it writes anything else, it
  flushes the entry of the project folder in its parent, reads the recovery set, makes the accepted
  prefix durable, and publishes `project/leases/<epoch>.toml`:

  ```toml
  epoch = "<epoch>"
  node = "<node name>"
  [line]            # absent when there are no records yet
  epoch = "<epoch of the last accepted record>"
  seq = "<its sequence number>"
  ```

  The line is the end of the accepted prefix. Records of an earlier epoch after the line are
  delayed writes of an old writer and are ignored.
- **Sequence.** One sequencer orders every state change of the project by (epoch, sequence). Sequence
  numbers start at 1 in each epoch. The sequencer publishes a record only after the record before it
  is durable, and confirms it only when it is durable. A number whose publication is not resolved is
  published again with the same bytes before any later number.
- **Durable marks.** After a record is durable, the writer publishes `run/marks/<epoch>-<seq>.toml`:

  ```toml
  epoch = "<epoch>"
  through = "<highest durable sequence number>"
  ```

  A read-only process shows a record as confirmed only when a mark (or the line of a later lease)
  covers it, and takes the current revision only from confirmed heads. The record files of one step
  share one mark: their temporary files and the mark's are flushed together, then the final names
  are published in order, each durable before the next, and the mark last.

## Replay (the recovery set)

For each epoch, in order:

1. Every epoch with records has a lease.
2. The records start at 1 and are adjacent. A missing number with a later record after it, an
   overlap, a damaged record, or a mark above the last record is a storage error: recovery stops and
   reports it; nothing is repaired or removed. Exception: the records of an epoch whose working
   state was deleted (`run/` is missing, or a later lease has `run_reset = true`) may have gaps,
   where its records in `run/` were; the records that remain must still not overlap or cross the
   line, and they count as confirmed.
3. An epoch that a later lease closes is accepted up to its line; every record up to the line must
   be there; later records of that epoch are ignored.
4. The newest epoch is accepted up to its incomplete tail (numbers with no published record).

The accepted records, in (epoch, sequence) order, are the recovery set.

## Revisions and heads

A revision manifest is TOML, stored once as `project/revisions/ab/<hash>.toml`, where `<hash>` is the
plain BLAKE3 of its bytes. It names its parent and lists the source roots and the blocks: their
source folders, saved settings, project-state results (by artifact hash), and products (by product
header hash, with the current flag and the job that published them).

### Source roots (revision format 2)

A revision of `format = 2` has a table of source roots, and each source folder of a block names
its root by id:

```toml
format = 2

[[roots]]
id = "1"                              # decimal text; ids are never reused within a project
path = "/data/photos/shoot-2026"      # absolute; or a [roots.path] table with the raw bytes
identity = "fd01:2a3b4c:1764000000000000000"  # volume hex : file hex : creation ns (or "-")

[[blocks]]
id = 1
[[blocks.sources]]
root = "1"
files = []                            # empty: the whole folder; else paths relative to the root
```

The `identity` is the stored identity of the directory that was opened when the root was added
or relinked (`images.add`, `images.relink`). Before a job reads a root it is probed: a folder that
cannot be reached (not mounted, not there) is a wait for storage, not a failure; a folder that is
reached but whose identity differs (another disk at the same path) or that cannot be read is
refused with the hint to locate the photos again. With no creation time the identity cannot
confirm a folder, so such a root is refused when it is checked. Every root has an identity.

`images.relink` ("Locate photos") adds a root for the searched folder (or reuses the root with the
same path and identity) and moves the source folders of the found images to it. The old roots
stay in the table; revisions that name them keep their meaning.

**No migration before the alpha.** A revision of any format other than 2 is refused with its
format number; there is no reader of an older one.

**Source locations are not keys.** The image list of C1 (product version 4) holds two payloads:
the inventory (`inventory`: per image its content hash, size, metadata, sensor and outcome, with
no root or path) and the source map (`sources`, kind `c01.sources`: the roots with their
identity, each image's root and relative path, the per-file report, and `not_found`, the images
whose bytes the last ingest or relink did not find, shown with the mark "source not found"). A
reader of the image list binds its inventory payload, so a task key never covers a location; a
task that needs the bytes of a photo gets the image list header as the parameter `loc.sources`
(parameters with the prefix `loc.` are not in the task key) and opens the photo by hash. A relink
writes a new image list with the same inventory payload, so no computed product is made again.
An export that writes source paths (the camera export) binds the whole header. An older image
list (one payload) is read as both parts. The saved settings are in block 1: the confidence
threshold of C7 is `dense.confidence_threshold`, canonical decimal text of 1 to 255 (not set means
the default, `docs/conventions.md`). A head record is:

```toml
revision = "<hash>"   # absent for a publication into the job result only
[decision]            # the publication decision, in the schema of the job system
```

The current revision is the one of the newest accepted head with a revision. A revision is durable
before a head names it.

## Stream items

Each item of a record file is one TOML table. Integers that can pass 2^53 (job, attempt and
product ids) are decimal text.

- `run/requests/`: `request_id`, `command` (`project.create`, `images.add`, `images.relink`,
  `pipeline.run`), `hash`
  (the plain BLAKE3 of the canonical JSON of the validated request; empty for a creation). A
  request id is accepted once; the same id with another hash is refused.
- `project/heads/`, `[decision]` of a publication: `job`, `stage` (the step id), `commit`
  (`<job>/<step id>`), `result` (the product header or the state value), `product_id`, `current`.
  The decision of a setup edit is `op = "<request id>/<step id>"`; an operation id that has a
  head is not applied again.
- `exports/`, by `record`, one operation `op` = `<job>/<step id>/<n>` for each try of an export
  step:
  - `intent`, durable before any write: `op`, `job`, `stage`, `destination` (absolute),
    `folder` (an output folder of files, else one file), `files` (each `name`, empty for one
    file, and its checked `hash`), `replace`, `parent` (the identity, `volume` and `file`, of
    the destination's folder), `old` (the old output that the replacement may move: its
    identity and checked `files`), `staging`, `backup`, `limits` (the limits of a partial
    input; with any, the published stage ends `partial`, not `ok`);
  - `staged` (`op`, `id`: the identity of the staged file or folder, after its check);
  - `published` (`op`): the publication took place and is durable;
  - `refused` (`op`, `reason`): the operation ended with nothing published.

  The staged object is `.<name>.pxc-staging-<op>` and the backup of the old output
  `.<name>.pxc-backup-<op>` (`/` in the op written as `-`) in the destination folder. The
  staged object is made with no replacement and checked; after `staged`, the old output moves
  to the backup name, the staged object is published under the destination name with no
  replacement, the folder is flushed, `published` is recorded, and only then the checked
  backup is removed. Recovery resolves each open intent from the files: with no `staged`, an
  object at the staging name is left as it is and the operation is `refused` (the step stages
  again under a new `op`); with `staged`, only identities and checked hashes prove a
  publication; a state it cannot explain pauses the job (`export`) and keeps every file. A
  durable `published` ends the stage also with no `stage_end`. An export never writes a
  protected path: project storage, a source file or folder of a retained revision, a name that
  another open intent reserves, or the output of another export of the job.
- `run/jobs/<job id>/job.toml`: the job request, written once with no replacement: `request_id`, the
  enabled `steps` (each `id`, `stage`, `enabled`, `inputs` from stage package id to step id, and
  for an export `output` with `path` and `replace`), and `pinned` (stage package id to artifact).
  Job ids count from 1; a taken id is skipped.
- `cache/`, by `record`: `completion` (`key`, `seed`, `job`, `task`, `attempt`, `variant`, `kind`,
  `kind_version`, `items`, `inputs`, `outputs`, and `chain`, the status of a segment), one for
  each committed task, written after the `end` that commits it (a stop between the two: written
  on load). A task of a stage that reads the source folders (`reads_sources` in its plan,
  ingest) adds none. The task key is the hash of the kind and its version, the numeric class
  (`tolerant`), the execution profile (`cpu` and the variant), the parameters, the bound inputs,
  and the items; the seed is the hash of `task-seed-v1` and that base; the key covers both. The
  task id and the attempt are not in it (`parallaxcraft-coord`, `cache`). Each key has one
  binding, a record named by its `job` and `attempt`: the first completion of the key. A
  binding is a candidate, never a hit, until every output passes the whole check of the store.
  `retirement` (`key`, `binding`: `job` and `attempt`, `decision`) ends a binding whose output
  is confirmed unavailable; `decision` is `cause = "absent"` (`output`: the store found it
  missing) or `cause = "quarantined"` (`output`, `quarantine`: the decision of `run/cleanup/` that
  moved its damaged bytes). A retired key has no binding, also when bytes with its hash come
  back; its next completion is a `repair` (`replaces`: the retired binding, `decision`, and the
  `completion` table), which becomes the binding. A record against these rules binds nothing.
  A batch with item specs adds `item_results` to its completion: each item with its item `key`
  and its result (`item`, and `output` or the declared `error`). Each item key has its own
  binding, the first committed batch record that holds it, whatever its membership or order.
  `item_retirement` (`key`, `binding`, `decision`) ends an item binding whose output is
  confirmed unavailable; `item_repair` (`key`, `replaces`: the retired batch record,
  `decision`, `binding`: the batch record whose item binds the key now, another committed batch
  that passes its check, or the next batch that computes the item) binds it again. A retired
  item binding is not valid again when its bytes come back; a stop before the retirement
  leaves it valid. No batch record or manifest changes.
- Item keys inside batches: a task of a stage plan may carry `item_specs`, one for each of its
  `items`: the item's `inputs` (positions in the task's inputs), its `params` (part of the
  key), and `access` (how a worker reaches source bytes whose hash `params` pins; never in a
  key). The item key is the hash of the kind and its version, the numeric class, the profile
  and the variant, the item's parameters and its inputs: no batch identity, membership, or
  order (`parallaxcraft-coord`, `cache::item_key`). The output of such a batch is its item
  manifest, a container of kind `batch.items` whose JSON `items` lists each item with its
  `output` or `error`, with a `needs bytes` reference to each output. A task reads one item of
  a batch through `after_items` (`task`, `item`): the item's own output, never the manifest. A
  one-item batch whose item key has a binding is looked up like a task: a checked result gives
  `item_hit` (`task`, `variant`, `key`, `source_job`, `source_attempt`, `result`), which closes
  it with no attempt and adds no cache record.
- Keep rules: a task of a stage plan may carry `keep = "until_consumers_end"` (absent: kept as
  cache). Such a task's committed output, a layer, is released when the planning of its stage
  is complete and every task that reads it (through `after` or `after_items`, also of a task it
  replaced or that redoes it) has ended or was superseded; a released layer goes in the next
  delete batch with no grace period, while its job runs.
- `run/cleanup/`, by `record`: `quarantine` (`id`, counting from 1; `artifact`; `damage`, what the
  check found; `bytes` and `len`, the plain BLAKE3 and the length of the damaged bytes), durable
  before the move of those bytes from `products/artifacts/` to `run/quarantine/<id>-<artifact>`. The move
  checks the location again and acts only on the bytes that the record names; a stop before it
  is finished on load, and a valid restoration at the location is never moved. A live reference
  to the artifact does not stop a quarantine. `pin` (`artifact`, `pinned`: `false` takes the
  pin away): a pinned artifact and what it needs stay through every clean-up. `delete`
  (`batch`, counting from 1; `artifacts`, in removal order: each before every one of them that
  it needs; `bytes`, their size when the batch was decided; `released = true` for released
  layers) is durable before the first removal of its batch; `deleted` (`batch`, `removed`,
  `freed`) ends it. A `delete` with no `deleted` is pending: the next clean-up marks again and
  removes only what is still unmarked, then writes its `deleted`.
- Clean-up (`project clean`; the `delete` records): the mark starts from the products and state
  values of every revision that a head or a job names (no undo limit yet: every published
  revision is retained), the pins, and for each job that has not ended the inputs of its open
  tasks, the committed outputs of its stages that have not published (less its released
  layers), its reused results, the results its request pins, and the staged files of each open
  export intent. It follows the `needs bytes` references of each container's reference list,
  never a provenance reference. A stage's JSON output declares the stored artifacts its JSON
  names in its reference list (`put_json` with its `Names`): those its readers read as `needs
  bytes`, those it names for provenance only (a source product, a depth product a plan was made
  from, a continued orientation's base) as provenance; the clean-up never reads the JSON
  itself. A reference list that cannot be read where a retained revision
  reaches it (damaged, of a newer version, or absent) stops the clean-up: nothing is removed.
  An unmarked artifact goes once the grace period (24 hours; `--grace`) has passed since this
  process first listed it, on the monotonic clock, never a file time: a restart starts it
  again. Delete batches hold at most 256 artifacts, each marked again directly before it; no
  reference, grant, or commit is written during a batch. When the `delete` record cannot be
  written, the root's reserve is freed, the record written again, and the reserve made again
  after the batch. The files of a published export, the inputs of finished tasks, and completion
  records keep nothing: a removed artifact is a miss for the cache, whose recomputation adds a
  `repair` or `item_repair`. Matches and depth maps that a retained product holds stay (Q29).
- `run/jobs/<job id>/<part>/`, by `record`: `plans` holds `stage_plan`, `segment_added`, and
  `reuse`; `attempts` holds `grant`, `hit`, `lost`, `end`, `retire`, `skip`; `state` holds
  `created`, `pause`, `resume`, `cancel`, `stage_end`, `job_end`. The job state is the fold of
  the records in the project order. A decision that an attempt end or a hit calls for (a retry,
  a split, a skip, a pause, a segment addition, a rebinding) is derived again on replay when a
  stop came between the end and the decision; an attempt that an earlier epoch left open gets a
  `lost` record. A `grant` of a GPU variant names the `device` of the run that granted it (one
  line of text), which the job's report shows.
- Task lookup: before the first attempt of a task, the host looks up the key of each variant in
  order; a binding whose outputs pass their checks gives `hit` (`task`, `variant`, `key`,
  `source_job`, `source_attempt`, `output`, and `chain` for a segment), the task's one result,
  with no attempt. An output confirmed unavailable retires its binding and the lookup goes on;
  a check that cannot decide pauses the job (`storage`, or `unsupported_version`) and records
  nothing else. The commit of an `end` looks the key up again: a binding made meanwhile that
  passes its checks is the result (a `hit`, and the attempt is retired).
- Repair in a job: an `end` blocked by a storage error makes the host check the task's bound
  inputs. A confirmed unavailable output of an unpublished task of the job gets a `stage_plan`
  that supersedes that task and plans it again, whole, as `<first task id>.r<n>` with
  `redo_of` (the superseded task); the reader's `end` becomes `blocked` with the reason
  `input_unavailable`, and it runs again after the repair. A pinned or published result is
  restored only by bytes with its hash: the job pauses (`unavailable`). When the repair's output
  has another hash, a `stage_plan` with `rebinds` (the repairing task; one rebinding, also on
  replay) supersedes the later segments of a repaired segment and plans again, with `redo_of`,
  each consumer that has an attempt or a result; a consumer in a stage that has its end pauses
  the job (`unavailable`). With nothing to supersede it is a plan with no tasks.
- Chains of segments: a task of a stage plan with a `segment` table (`chain`, `index`, `max`)
  is a segment; the plan names segment 1. The `end` of a committed segment carries `chain`, its
  chain status (`continue`, `converged`, `no_more_images`, `maximum_length`, `stalled`,
  `singular`). `segment_added` (`stage`, `after`: segment k, `attempt`: its completion, absent
  when segment k is a hit, `task`: segment k + 1 with the id `<segment 1 id>/<k + 1>`, or
  `<segment 1 id>/<k + 1>.<n>` when that id is taken) adds one task to the active plan
  generation, only after a committed `continue` below `max`, at most once.
- A task of a stage plan may carry `terminal_outcomes` (the declared codes, `unrepresentable`)
  and `resources` (one table for each variant: `cpu` slots, `memory` and `scratch` bytes as
  decimal text; absent: one slot and 512 MiB). An `end` of `no_fit` (`detail`: the resource,
  the amount asked for, the amount free) is a grant that the worker gave back before the task
  started; it is not counted. The reservations themselves are not project records: they are
  in the workstation record of the user's app data (`parallaxcraft-worker`, `admission`).
- Stage reuse: the first `stage_plan` of a stage that may be reused carries its stage `key`:
  the hash of the package id, its task kinds and versions, the bound reads (product headers,
  state values, pinned artifacts), the settings and step parameters with their defaults written
  out, and the scope (`block`). Ingest and setup edits have none. Before that plan, a published
  result of another stage with the same key whose result and payloads pass their checks gives
  `reuse` (`stage`, `key`, `source_job` and `source_stage`: the stage that computed it, `result`,
  `payloads`) in place of the plan; no task runs, and the stage publishes the result again for
  this job by the normal protocol (an export publishes the files of the source's intent to this
  step's output). The check is made again before the publication; when it fails (after a
  restart), a `stage_plan` follows and drops the reuse: the stage computes.

## Creation

A request that makes a new project `<name>`:

1. builds the whole data folder in a temporary folder `.<name>.files.creating-<unique>` beside the
   destination: folders, `lock`, `run/reserve`, the copy of the head file `project/head.toml`,
   `project/leases/1.toml`, the request record (epoch 1, sequence 1), the first revision and its
   head (sequence 2), and the marks, with every file and folder entry durable;
2. publishes the folder under `<name>.files` with no replacement;
3. takes the lock at the final place (if another process holds it, it writes nothing more and
   reports the reason);
4. flushes the entry of `<name>.files` in the parent;
5. publishes the head file `<name>.pxc` (a temporary file `.<name>.pxc.creating-<unique>`,
   flushed, published with no replacement) and flushes the parent again, and only then confirms
   the creation.

The head file comes last, so a visible head file means a confirmed project, and no other process
can open the project before its creator holds the lock. A stop before step 5 leaves a half-made
project, which does not open. A retry of the same request (the same `request_id` in the first
record) that finds the folder flushes the entries again, publishes the head file from the copy if
it is missing, and confirms it. A destination that holds anything else is refused.
No handle stays open in the temporary folder when it is published (Windows refuses to move a
folder that a handle holds).

## Native operations

The store and the project use these operations of `craft-atomic-publish` (the extension of
`craft-atomic`, `crates/shared/atomic-publish`), with no `unsafe`: each system call comes from
`std`, `rustix` (Unix), or `winx` and `winsafe` (Windows). Names are one path component relative
to an open folder handle.

| Operation | Linux | macOS | FreeBSD | Windows |
| --- | --- | --- | --- | --- |
| Publication with no replacement, file | `renameat2(RENAME_NOREPLACE)` | `renameatx_np(RENAME_EXCL)` | `linkat` (fails with `EEXIST`), then `unlinkat` of the temporary name | `MoveFileW` with no flags on the final paths of the folder handles (`\\?\` form), retried 7 times from 10 ms on a sharing or lock violation |
| Publication with no replacement, folder | as for a file | as for a file | `mkdirat` of the final name (fails with `EEXIST`), then `renameat` over that empty folder of its own (fails if anything was put in it); a stop between leaves an empty folder | as for a file |
| Flush of file content | `fsync` | `F_FULLFSYNC` (`fsync` only where the file system refuses it) | `fsync` | `FlushFileBuffers`; a handle with no write access is opened again with it (`ReOpenFile`) |
| Flush of a folder entry | `fsync` of the folder opened again for reading | `F_FULLFSYNC` of the folder | `fsync` of the folder | `FlushFileBuffers` on the folder opened again with write access and backup semantics |
| Single-instance lock | `flock` (`File::try_lock`) | `flock` | `flock` | `LockFileEx` (`File::try_lock`) |
| Live object identity | `st_dev`, `st_ino` | `st_dev`, `st_ino` | `st_dev`, `st_ino` | volume serial number, file index (`GetFileInformationByHandle`) |
| Stored directory identity | the live identity and the birth time (`statx`); none on a file system with no birth time | and `st_birthtime` | and `st_birthtime` | and the creation time |
| Local file system | `fstatfs` magic: ext4, xfs, btrfs, tmpfs, f2fs, zfs, bcachefs, jfs, overlayfs | `fstatfs` type name with `MNT_LOCAL`: apfs, hfs | as macOS: ufs, zfs, tmpfs | the volume of the final path: drive type fixed, removable or RAM disk, and file system NTFS or ReFS |
| Allocated reserve | `fallocate`; where the file system refuses it, written bytes | written bytes | written bytes | written bytes |

- **Network.** Linux: nfs, smb, cifs, smb2, coda, afs, ceph, 9p, gfs2, ocfs2, lustre. macOS and
  FreeBSD: nfs, smbfs, afpfs, webdav, cifs, ftp, p9fs. Windows: a remote drive (a mapped drive or
  a UNC path). Every other type (FUSE, FAT, exFAT, a read-only medium) is not known to be local.
- **Written bytes** are pseudo-random (xorshift64*, seeded per file), so no compression or
  deduplication stores them in less space; `posix_fallocate` is refused by ZFS, and on a
  copy-on-write or compressing file system a plain length is no allocation.
- **Paths.** A source path is kept exactly in the form of its platform: UTF-8 text when it is
  valid, else `{ unix_bytes_hex = "..." }` (Unix bytes) or `{ windows_utf16_hex = "..." }` (UTF-16
  units, four hex digits each). A path in the form of another platform is not opened; the caller
  reports it. A Windows final path that is not valid Unicode cannot be published by `MoveFileW`
  through `winsafe` (an error, never a replacement).
- **Tested.** The native cases (`craft-atomic-publish` tests `publication_never_replaces_a_file_or_a_folder`,
  `the_lock_excludes_another_path_and_another_process`, `the_reserve_is_allocated_storage_not_a_sparse_length`),
  the store and creation crash-point cases, and the real-runner case run on Linux in every landing
  gate, on ext4 (the test folder of the gate host). The FreeBSD publication form also runs
  on Linux (`the_freebsd_form_never_replaces_a_file_or_a_folder`). `cargo xtask native-check`
  (`docs/native-check.md`) runs these cases on one machine, plus a project exchanged between
  systems, and writes one log. Passed on (2026-12-07):
  - **macOS**, APFS, aarch64: all five steps (`docs/native-check-logs/native-check-macos-aarch64.log`).
  - **Windows 11**, NTFS, x86_64 (the owner's machine): the native, project, store and CLI cases,
    the runner crash-point case included (record: bead `pxc-0xv`, comment of 2026-12-07). Two
    cases failed in that first run (a folder in place of a source file, and a source folder under
    an MCP root kept in the `\\?\` form); both are fixed in `pxc-gqd` and pass in the Windows
    re-run of the store and CLI test programs
    (`docs/native-check-logs/native-check-windows-x86_64.log`).
  - **The exchange:** a project made on each of Linux, Windows and macOS opens on each of the
    others, read-only and then for a write (epochs 2 to 3): all six directions.

  FreeBSD (UFS, ZFS) is built, not tested, until after the MVP (owner, `pxc-yvl`).
