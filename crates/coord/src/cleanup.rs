//! Clean-up of the project store (plans/fv/jobs.md §4.5 "Lifetime and clean-up"): the user's
//! pins, the mark of what is live, the grace period, the sequenced delete batches with their
//! records, and the early release of layers whose closed consumer set has ended.
//!
//! - **Mark.** The roots are the products and state values of every revision that a head names
//!   (every published revision is retained: there is no undo limit yet) and the pinned revision
//!   of each job; for each job that has not ended, what [`JobState::live_artifacts`] names and
//!   the results that its request pins ([`Coordinator::set_request_roots`]); the staged files
//!   of each open export intent; and the pins. From the roots the mark follows the `needs bytes`
//!   references of each container through the whole graph. A provenance reference, a completion
//!   record, and the inputs of a finished task keep nothing. A reference list that cannot be
//!   read (damaged, of a newer version, or absent where a retained revision reaches it) stops
//!   the clean-up: it removes nothing.
//! - **Grace.** An unmarked artifact goes only when the grace period has passed since this
//!   process first listed it in a scan (the monotonic clock: a restart starts it again; never a
//!   file time). A released layer goes in the next batch, with no grace period.
//! - **Batches.** Each batch of at most [`BATCH`] artifacts is marked again directly before it;
//!   its `delete` record is durable before its first removal, and a `deleted` record ends it.
//!   The coordinator is the project's sequencer: no reference, grant, or commit is written
//!   during a batch. Referrers go before what they need, so a stop never leaves an artifact that
//!   needs a removed one. A batch that a stop left pending is marked again before the next
//!   clean-up goes on and removes only what is still unmarked.
//! - **A full store.** When the `delete` record cannot be written, the reserve of the root is
//!   freed and the record written again; the reserve is made again after the batch, before
//!   processing goes on. A second failure is a storage error.
//! - **Repair after removal.** A removed artifact is a cache miss, never a false hit: the
//!   lookup finds it absent, retires the binding, and a recomputation adds a repair record
//!   ([`crate::cache`]), also for an item binding.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use parallaxcraft_jobs::JobId;
use parallaxcraft_project::{HeadRecord, ProjectError, Stream};
use parallaxcraft_store::{ArtifactStore, LocalFolder, READ_BUDGET, StoreError};
use parallaxcraft_types::ContentHash;
use serde::{Deserialize, Serialize};

use crate::kept::Kept;
use crate::repair::Quarantine;
use crate::{CoordError, Coordinator};

/// The most artifacts of one delete batch.
pub const BATCH: usize = 256;

/// The default grace period (plans/fv/jobs.md §4.5: 24 hours).
pub const GRACE: Duration = Duration::from_secs(24 * 60 * 60);

/// One record of `cleanup/`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case", deny_unknown_fields)]
pub enum CleanupRecord {
    /// The quarantine of confirmed damaged bytes.
    Quarantine(Quarantine),
    /// A pin of the user, or its removal.
    Pin(Pin),
    /// A delete batch: durable before its first removal.
    Delete(DeleteBatch),
    /// The end of a delete batch.
    Deleted(BatchDone),
}

/// A pin: the artifact, and what it needs, stays through every clean-up while it is pinned.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    pub artifact: ContentHash,
    /// `false`: the pin is taken away.
    pub pinned: bool,
}

/// A delete batch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeleteBatch {
    pub batch: u64,
    /// In removal order: an artifact before every one of them it needs.
    pub artifacts: Vec<ContentHash>,
    /// Their size when the batch was decided.
    pub bytes: u64,
    /// Released layers (no grace period).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub released: bool,
}

/// The end of a delete batch: what it removed. It does not prove that the bytes are gone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchDone {
    pub batch: u64,
    pub removed: u64,
    pub freed: u64,
}

/// What a scan found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CleanupScan {
    /// What a clean-up would remove now, in removal order, with their sizes.
    pub removable: Vec<(ContentHash, u64)>,
    /// What that frees.
    pub bytes: u64,
    /// Unmarked artifacts in their grace period, and their size.
    pub waiting: u64,
    pub waiting_bytes: u64,
    /// Marked artifacts in the store.
    pub kept: u64,
    /// Why nothing can be removed: a reference list that cannot be read.
    pub blocked: Option<String>,
}

/// What a clean-up did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cleaned {
    /// The scan that decided it.
    pub scan: CleanupScan,
    pub removed: u64,
    pub freed: u64,
    pub batches: u64,
}

/// Reads the pinned results of a job's request (the engine's request format).
pub type RequestRoots = Box<dyn Fn(&[u8]) -> Result<Vec<ContentHash>, String> + Send>;

/// The clean-up state of the coordinator.
#[derive(Default)]
pub(crate) struct CleanupState {
    pins: BTreeSet<ContentHash>,
    batches: Vec<DeleteBatch>,
    done: BTreeSet<u64>,
    /// The released layers of each job that this coordinator has decided: removed by a batch,
    /// or found live. A later job that makes the same bytes again releases them again; after a
    /// restart a layer is decided again (an absent one makes no batch).
    considered: BTreeSet<(JobId, ContentHash)>,
    request_roots: Option<RequestRoots>,
    /// The estimation layers are not released early ([`Coordinator::set_keep_layers`]).
    keep_layers: bool,
    /// The `needs bytes` targets of each artifact whose reference list this coordinator read
    /// (pxc-oaxu). A name is its content, so the list never changes while the bytes are there:
    /// a mark reads only what it has not seen, not every live artifact again (a whole read of
    /// each plain one, a head and a list of each container: tens of thousands of files for a
    /// large set, 5-160 s a release on NTFS). An entry goes when this coordinator removes or
    /// quarantines the artifact, so an absent one is found absent as before; one that another
    /// process removed keeps what it needed (the mark keeps more, never less).
    needs: BTreeMap<ContentHash, Vec<ContentHash>>,
    /// The roots of each retained revision this coordinator read (a revision is named by its
    /// content too).
    revision_roots: BTreeMap<ContentHash, Vec<ContentHash>>,
}

/// The grace clock of one project in the host: when the host first listed each unmarked
/// artifact in a scan. It lives as long as the host process, longer than one opened coordinator
/// (a front end opens the project for each command); a restart starts it again.
#[derive(Clone, Debug, Default)]
pub struct GraceClock {
    first_seen: BTreeMap<ContentHash, Instant>,
}

impl CleanupState {
    /// Whether this coordinator decided the release of the layer `artifact` of `job`: its
    /// bytes can be gone.
    pub(crate) fn released(&self, job: JobId, artifact: &ContentHash) -> bool {
        self.considered.contains(&(job, *artifact))
    }

    /// Forgets the reference list of an artifact whose bytes this coordinator removed or
    /// moved: the next mark reads it again (and finds it absent).
    pub(crate) fn forget(&mut self, artifact: &ContentHash) {
        self.needs.remove(artifact);
    }

    /// Applies a record of `cleanup/` other than a quarantine.
    pub(crate) fn apply(&mut self, record: &CleanupRecord) {
        match record {
            CleanupRecord::Quarantine(_) => {}
            CleanupRecord::Pin(p) => {
                if p.pinned {
                    self.pins.insert(p.artifact);
                } else {
                    self.pins.remove(&p.artifact);
                }
            }
            CleanupRecord::Delete(b) => self.batches.push(b.clone()),
            CleanupRecord::Deleted(d) => {
                self.done.insert(d.batch);
            }
        }
    }
}

/// What is live.
struct Mark {
    live: BTreeSet<ContentHash>,
    blocked: Option<String>,
}

impl Coordinator {
    /// The pinned artifacts.
    pub fn pins(&self) -> &BTreeSet<ContentHash> {
        &self.cleanup.pins
    }

    /// Pins an artifact (`pinned`) or takes its pin away; durable before the answer.
    pub fn pin(&mut self, artifact: ContentHash, pinned: bool) -> Result<(), CoordError> {
        if self.cleanup.pins.contains(&artifact) == pinned {
            return Ok(());
        }
        self.step("pin")?;
        let record = CleanupRecord::Pin(Pin { artifact, pinned });
        self.project.append(&Stream::Cleanup, std::slice::from_ref(&record))?;
        self.cleanup.apply(&record);
        Ok(())
    }

    /// Sets how the pinned results of a request are read: the mark keeps them while the job
    /// has not ended.
    pub fn set_request_roots(&mut self, roots: RequestRoots) {
        self.cleanup.request_roots = Some(roots);
    }

    /// Keeps the estimation layers (keep rule [`parallaxcraft_types::KeepRule::UntilConsumersEnd`])
    /// as a cache: no early release, the grace period of the clean-up as for any other
    /// intermediate output. For the tools that replay a stage's later tasks on a kept project
    /// (a depth filter on the pass A maps of a run); a product never needs it.
    pub fn set_keep_layers(&mut self, keep: bool) {
        self.cleanup.keep_layers = keep;
    }

    /// Every revision that a head names, and the pinned revision of each job.
    pub(crate) fn retained_revisions(&self) -> Result<Vec<ContentHash>, CoordError> {
        let replay = self.project.replay_of(&[Stream::Heads])?;
        let mut revisions: Vec<ContentHash> = replay
            .entries
            .iter()
            .filter(|e| e.stream == Stream::Heads)
            .filter_map(|e| toml::Value::Table(e.item.clone()).try_into::<HeadRecord>().ok()?.revision)
            .collect();
        revisions.extend(self.jobs.values().map(Kept::revision));
        revisions.sort();
        revisions.dedup();
        Ok(revisions)
    }

    /// The mark: the roots, then every artifact that a marked one needs. A retained revision's
    /// part is strict: an artifact there whose references cannot be read, also an absent one,
    /// blocks. Elsewhere an absent artifact keeps nothing (a job repairs it before it reads it).
    /// Reference lists already read come from [`CleanupState::needs`]; the others are read in
    /// parallel, one level of the graph at a time.
    fn mark(&mut self) -> Result<Mark, CoordError> {
        let _mark = tracing::info_span!("coord.mark").entered();
        let blocked = |live, why: String| Ok(Mark { live, blocked: Some(why) });
        let mut strict = Vec::new();
        for hash in self.retained_revisions()? {
            if let Some(roots) = self.cleanup.revision_roots.get(&hash) {
                strict.extend_from_slice(roots);
                continue;
            }
            let revision = match self.project.read_revision(&hash) {
                Ok(r) => r,
                Err(e) => {
                    return blocked(BTreeSet::new(), format!("the revision {hash} cannot be read: {e}"));
                }
            };
            let mut roots = Vec::new();
            for block in &revision.blocks {
                roots.extend(block.products.iter().map(|p| p.header));
                roots.extend(block.state.values().map(|s| s.value));
            }
            strict.extend_from_slice(&roots);
            self.cleanup.revision_roots.insert(hash, roots);
        }
        let mut loose: Vec<ContentHash> = self.cleanup.pins.iter().copied().collect();
        for (id, job) in self.jobs.iter().filter(|(_, j)| !j.ended()) {
            loose.extend(job.live_artifacts().iter());
            if let Some(read) = &self.cleanup.request_roots {
                match self.request(*id).map_err(|e| e.to_string()).and_then(|bytes| read(&bytes)) {
                    Ok(pinned) => loose.extend(pinned),
                    Err(e) => {
                        return blocked(
                            BTreeSet::new(),
                            format!("the request of job {id} cannot be read: {e}"),
                        );
                    }
                }
            }
        }
        let store = self.project.store();
        let known = &mut self.cleanup.needs;
        let mut live = BTreeSet::new();
        let mut read = 0;
        for (roots, strict) in [(strict, true), (loose, false)] {
            let mut level = roots;
            while !level.is_empty() {
                level.sort_unstable();
                level.dedup();
                level.retain(|n| !live.contains(n));
                let unread: Vec<ContentHash> =
                    level.iter().filter(|n| !known.contains_key(n)).copied().collect();
                read += unread.len();
                let mut failed = BTreeMap::new();
                for (name, result) in read_needs(store, &unread) {
                    match result {
                        Ok(targets) => {
                            known.insert(name, targets);
                        }
                        Err(e) => {
                            failed.insert(name, e);
                        }
                    }
                }
                let mut next = Vec::new();
                for name in level {
                    if let Some(targets) = known.get(&name) {
                        live.insert(name);
                        next.extend(targets.iter().filter(|t| !live.contains(*t)).copied());
                        continue;
                    }
                    match failed.remove(&name) {
                        Some(StoreError::Absent(_)) if !strict => {}
                        Some(e) => {
                            return blocked(live, format!("the references of {name} cannot be read: {e}"));
                        }
                        None => {}
                    }
                }
                level = next;
            }
        }
        tracing::info!(mark = "coord.mark", read, live = live.len());
        Ok(Mark { live, blocked: None })
    }

    /// Scans the store: marks, lists, starts the grace period of each unmarked artifact that
    /// `clock` has not seen, and gives what a clean-up would remove now and its size. The scan
    /// reads every reference list again, as the user's clean-up checks the whole store: a list
    /// damaged since an early release read it blocks here.
    pub fn cleanup_scan(
        &mut self,
        grace: Duration,
        clock: &mut GraceClock,
    ) -> Result<CleanupScan, CoordError> {
        self.cleanup.needs.clear();
        self.cleanup.revision_roots.clear();
        let mark = self.mark()?;
        let store = self.project.store();
        let listed = store.list().map_err(ProjectError::from)?;
        let now = Instant::now();
        let layers: BTreeSet<ContentHash> = if self.cleanup.keep_layers {
            BTreeSet::new()
        } else {
            self.jobs.values().flat_map(|j| j.released_layers().into_owned()).collect()
        };
        let listed_set: BTreeSet<ContentHash> = listed.iter().copied().collect();
        clock.first_seen.retain(|name, _| listed_set.contains(name));
        let mut scan = CleanupScan::default();
        let mut doomed = Vec::new();
        for name in listed {
            if mark.live.contains(&name) {
                scan.kept += 1;
                continue;
            }
            let first = *clock.first_seen.entry(name).or_insert(now);
            let size = store.size(&name).map_err(ProjectError::from)?.unwrap_or(0);
            if layers.contains(&name) || now.duration_since(first) >= grace {
                doomed.push((name, size));
            } else {
                scan.waiting += 1;
                scan.waiting_bytes += size;
            }
        }
        if mark.blocked.is_some() {
            scan.blocked = mark.blocked;
            return Ok(scan);
        }
        scan.removable = referrers_first(store, &self.cleanup.needs, doomed);
        scan.bytes = scan.removable.iter().map(|(_, s)| s).sum();
        Ok(scan)
    }

    /// The clean-up command: finishes a batch that a stop left pending, scans, and removes what
    /// the scan found removable in sequenced batches, each marked again directly before it.
    pub fn clean(&mut self, grace: Duration, clock: &mut GraceClock) -> Result<Cleaned, CoordError> {
        let mut cleaned = Cleaned::default();
        let (removed, freed) = self.finish_batches()?;
        cleaned.removed += removed;
        cleaned.freed += freed;
        let scan = self.cleanup_scan(grace, clock)?;
        if scan.blocked.is_none() {
            let names: Vec<ContentHash> = scan.removable.iter().map(|(n, _)| *n).collect();
            for chunk in names.chunks(BATCH) {
                let (removed, freed) = self.delete_batch(chunk.to_vec(), false)?;
                cleaned.removed += removed;
                cleaned.freed += freed;
                cleaned.batches += 1;
            }
        }
        cleaned.scan = scan;
        Ok(cleaned)
    }

    /// The early release of a job's layers whose closed consumer set has ended: each one that is
    /// not live goes in the next batch, with no grace period.
    pub(crate) fn release_layers(&mut self, job: JobId) -> Result<(), CoordError> {
        if self.project.read_only().is_some() || self.cleanup.keep_layers {
            return Ok(());
        }
        let Some(state) = self.jobs.get(&job).and_then(Kept::whole) else { return Ok(()) };
        let fresh: Vec<ContentHash> = state
            .released_layers()
            .into_iter()
            .filter(|h| !self.cleanup.considered.contains(&(job, *h)))
            .collect();
        if fresh.is_empty() {
            return Ok(());
        }
        // Its mark reads the references of what is live: the cost of a release in the loop.
        let _release = tracing::info_span!("coord.release", n = fresh.len()).entered();
        self.cleanup.considered.extend(fresh.iter().map(|h| (job, *h)));
        self.finish_batches()?;
        let store = self.project.store();
        let mut present = Vec::with_capacity(fresh.len());
        for name in fresh {
            if let Some(size) = store.size(&name).map_err(ProjectError::from)? {
                present.push((name, size));
            }
        }
        let ordered: Vec<ContentHash> =
            referrers_first(store, &self.cleanup.needs, present).into_iter().map(|(n, _)| n).collect();
        for chunk in ordered.chunks(BATCH) {
            self.delete_batch(chunk.to_vec(), true)?;
        }
        Ok(())
    }

    /// A replacement plan that needs a released layer again (plans/fv/jobs.md §4.5 "Lifetime and
    /// clean-up", row M4-10): a task with no end that binds an output this coordinator released
    /// (a repair or a rebind of a reader, after its layer went) gets the layer made again before
    /// any grant: the producer runs again as a new plan generation (`JobState::repair`), and the
    /// reader binds the remade output, never the removed bytes. A released output whose bytes are
    /// still there (a batch found it live) needs nothing. The remade outputs are released again
    /// when their new consumer set ends. After a restart the coordinator knows no release: the
    /// reader's attempt finds its input lost and the same repair runs ([`Self::lost_inputs`]).
    /// Gives whether it wrote records.
    pub(crate) fn remake_released(&mut self, job: JobId) -> Result<bool, CoordError> {
        let released: BTreeSet<ContentHash> =
            self.cleanup.considered.iter().filter(|(j, _)| *j == job).map(|(_, h)| *h).collect();
        if released.is_empty() {
            return Ok(false);
        }
        let Some(state) = self.jobs.get(&job).and_then(Kept::whole) else { return Ok(false) };
        let mut needed = BTreeSet::new();
        for t in state.tasks.values().filter(|t| !t.superseded && !t.closed()) {
            needed.extend(state.bound_inputs(&t.spec).into_iter().filter(|h| released.contains(h)));
        }
        if needed.is_empty() {
            return Ok(false);
        }
        let mut after = state.clone();
        let store = self.project.store();
        let mut records = Vec::new();
        let mut remade = BTreeSet::new();
        for input in &needed {
            if remade.contains(input) {
                continue;
            }
            if store.size(input).map_err(ProjectError::from)?.is_some() {
                remade.insert(*input);
                continue;
            }
            let producer = after.tasks.values().find(|t| {
                !t.superseded
                    && (t.commit.is_some_and(|c| c.output == *input)
                        || t.items.iter().any(|r| r.output == Some(*input)))
            });
            let Some(producer) = producer else { continue };
            remade.extend(producer.commit.map(|c| c.output));
            remade.extend(producer.items.iter().filter_map(|r| r.output));
            let id = producer.spec.id.clone();
            if let Some(plan) = after.repair(&id) {
                after.apply(&plan)?;
                records.push(plan);
            }
        }
        self.cleanup.considered.retain(|(j, h)| *j != job || !remade.contains(h));
        if records.is_empty() {
            return Ok(false);
        }
        self.write(records)?;
        Ok(true)
    }

    /// One batch: marked again, its record, the removals, and its end record. Gives what it
    /// removed and freed.
    fn delete_batch(&mut self, names: Vec<ContentHash>, released: bool) -> Result<(u64, u64), CoordError> {
        self.step("cleanup mark")?;
        let mark = self.mark()?;
        if mark.blocked.is_some() {
            return Ok((0, 0));
        }
        let names: Vec<ContentHash> = names.into_iter().filter(|n| !mark.live.contains(n)).collect();
        if names.is_empty() {
            return Ok((0, 0));
        }
        let store = self.project.store();
        let mut bytes = 0;
        for name in &names {
            bytes += store.size(name).map_err(ProjectError::from)?.unwrap_or(0);
        }
        let id = self.cleanup.batches.last().map_or(1, |b| b.batch + 1);
        let batch = DeleteBatch { batch: id, artifacts: names, bytes, released };
        let record = CleanupRecord::Delete(batch.clone());
        self.step("cleanup batch")?;
        let reserve = self.append_cleanup(&record)?;
        self.cleanup.apply(&record);
        let out = self.remove_batch(&batch, &mark.live);
        if reserve {
            // The reserve is made again before processing goes on, also after a failed removal.
            self.project.restore_reserve()?;
        }
        out
    }

    /// The removals of a batch whose record is durable, skipping what is live, then its end
    /// record.
    fn remove_batch(
        &mut self,
        batch: &DeleteBatch,
        live: &BTreeSet<ContentHash>,
    ) -> Result<(u64, u64), CoordError> {
        let _remove = tracing::info_span!("coord.remove", n = batch.artifacts.len()).entered();
        let (mut removed, mut freed) = (0, 0);
        for name in batch.artifacts.iter().filter(|n| !live.contains(n)) {
            self.step("cleanup remove")?;
            let gone = self.project.store().remove(name).map_err(ProjectError::from)?;
            self.cleanup.forget(name);
            if let Some(len) = gone {
                removed += 1;
                freed += len;
            }
        }
        self.step("cleanup done")?;
        let done = CleanupRecord::Deleted(BatchDone { batch: batch.batch, removed, freed });
        self.project.append(&Stream::Cleanup, std::slice::from_ref(&done))?;
        self.cleanup.apply(&done);
        Ok((removed, freed))
    }

    /// The batches that a stop left pending (a `delete` record with no `deleted`): each is
    /// marked again and removes only what is still unmarked; while the mark is blocked they stay
    /// pending.
    fn finish_batches(&mut self) -> Result<(u64, u64), CoordError> {
        let pending: Vec<DeleteBatch> =
            self.cleanup.batches.iter().filter(|b| !self.cleanup.done.contains(&b.batch)).cloned().collect();
        if pending.is_empty() {
            return Ok((0, 0));
        }
        self.step("cleanup mark")?;
        let mark = self.mark()?;
        if mark.blocked.is_some() {
            return Ok((0, 0));
        }
        let (mut removed, mut freed) = (0, 0);
        for batch in pending {
            let (r, f) = self.remove_batch(&batch, &mark.live)?;
            removed += r;
            freed += f;
        }
        Ok((removed, freed))
    }

    /// Writes the `delete` record of a batch. A storage error (a full store) frees the reserve
    /// of the root and writes the record again: `true` when the reserve was freed. A second
    /// failure is a storage error (the reserve is made again first, where it can be).
    fn append_cleanup(&mut self, record: &CleanupRecord) -> Result<bool, CoordError> {
        let first = self
            .fault("cleanup record")
            .map_err(|source| ProjectError::Storage { op: "write a clean-up record", source })
            .and_then(|()| self.project.append(&Stream::Cleanup, std::slice::from_ref(record)));
        match first {
            Ok(_) => Ok(false),
            Err(ProjectError::Storage { .. }) => {
                self.project.release_reserve()?;
                if let Err(e) = self.project.append(&Stream::Cleanup, std::slice::from_ref(record)) {
                    let _ = self.project.restore_reserve();
                    return Err(e.into());
                }
                Ok(true)
            }
            Err(e) => Err(e.into()),
        }
    }
}

/// `names` in an order where each comes before every one of them that it needs (the `needs
/// bytes` references among them; an artifact whose list cannot be read needs none of them).
fn referrers_first(
    store: &LocalFolder,
    known: &BTreeMap<ContentHash, Vec<ContentHash>>,
    names: Vec<(ContentHash, u64)>,
) -> Vec<(ContentHash, u64)> {
    let sizes: BTreeMap<ContentHash, u64> = names.into_iter().collect();
    let needs: BTreeMap<ContentHash, Vec<ContentHash>> = sizes
        .keys()
        .map(|n| {
            let targets = match known.get(n) {
                Some(t) => t.clone(),
                None => store.needs(n, &READ_BUDGET).unwrap_or_default(),
            };
            (*n, targets.into_iter().filter(|t| t != n && sizes.contains_key(t)).collect())
        })
        .collect();
    let mut referrers: BTreeMap<ContentHash, usize> = sizes.keys().map(|n| (*n, 0)).collect();
    for t in needs.values().flatten() {
        *referrers.entry(*t).or_default() += 1;
    }
    let mut ready: Vec<ContentHash> = referrers.iter().filter(|(_, c)| **c == 0).map(|(n, _)| *n).collect();
    let mut out = Vec::with_capacity(sizes.len());
    let mut placed = BTreeSet::new();
    while let Some(n) = ready.pop() {
        out.push(n);
        placed.insert(n);
        for t in needs.get(&n).into_iter().flatten() {
            if let Some(c) = referrers.get_mut(t) {
                *c -= 1;
                if *c == 0 {
                    ready.push(*t);
                }
            }
        }
    }
    // Content names make no cycle; anything left still goes, last.
    out.extend(sizes.keys().filter(|n| !placed.contains(*n)));
    out.into_iter().map(|n| (n, sizes.get(&n).copied().unwrap_or(0))).collect()
}

/// The reference lists of `names` ([`LocalFolder::needs`]), read on several threads when there
/// are many: each read opens a file, and on some file systems an open costs a millisecond.
fn read_needs(
    store: &LocalFolder,
    names: &[ContentHash],
) -> Vec<(ContentHash, Result<Vec<ContentHash>, StoreError>)> {
    /// Reads below this many stay on the calling thread.
    const PER_THREAD: usize = 64;
    let one =
        |part: &[ContentHash]| part.iter().map(|n| (*n, store.needs(n, &READ_BUDGET))).collect::<Vec<_>>();
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16)
        .min(names.len() / PER_THREAD);
    if threads <= 1 {
        return one(names);
    }
    std::thread::scope(|s| {
        let parts: Vec<_> =
            names.chunks(names.len().div_ceil(threads)).map(|part| s.spawn(move || one(part))).collect();
        parts.into_iter().flat_map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).collect()
    })
}
