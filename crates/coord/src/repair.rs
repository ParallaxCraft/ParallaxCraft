//! Checked cache hits and the repair of unavailable results (plans/fv/jobs.md §4.3 "Lookup
//! over variants"; §4.5 rule 5; plans/plan.md §4.3 "Repair of an unavailable completion";
//! plans/fv/platform.md §3.4 "Integrity outcomes").
//!
//! - A binding is a candidate, not a hit: each output passes the whole check of the store
//!   before a task binds it ([`Coordinator::lookups`], before the first attempt of a task, over
//!   its variants in order). The sequenced step checks again that the binding is still active
//!   and the task still open with the same inputs, and writes the `hit`.
//! - Only confirmed damage or authoritative absence starts a repair. A check that cannot finish
//!   ("not known") or a version this build does not know pauses the job and records nothing.
//! - Confirmed damage at the one location of an artifact goes to quarantine: the `quarantine`
//!   record of `cleanup/` is durable before the move, and the move acts only on the damaged
//!   bytes that the record names (checked again before the move, also on load). A live
//!   reference does not stop it.
//! - Restore first: the project store is the one location of an artifact on one workstation,
//!   so there is no other copy to restore from; bytes with the original hash that come back
//!   before the retirement make the binding available again. Else the binding gets a durable
//!   retirement; no lookup uses it again, and the next completion of its key is a repair record
//!   ([`Coordinator::record_completions`]).
//! - The commit step looks the key up again ([`Coordinator::settle_commit`]): when another
//!   record binds it, that record is checked and bound and the attempt is retired; when the
//!   binding is unavailable it is retired and the commit becomes its repair.
//! - In a job: an attempt that ends with a storage error makes the host check the task's bound
//!   inputs ([`Coordinator::lost_inputs`]); a confirmed unavailable output of an unpublished task
//!   of the job is computed again by a new plan generation (`JobState::repair`), and a repair
//!   with another hash supersedes the consumers that bound the old one. A pinned or published
//!   result is restored only by bytes with its hash: the job pauses. An attempt that found
//!   damaged bytes at a name it publishes names it; the host confirms and quarantines them
//!   ([`Coordinator::damaged_output`]) and the task runs again, with no pause.

use parallaxcraft_jobs::{AttemptEnd, AttemptId, BlockReason, JobId, JobRecord, Named, PauseReason, TaskId};
use parallaxcraft_project::Stream;
use parallaxcraft_store::{ArtifactStore, Existence, QUARANTINE, Quarantined, StoreError};
use parallaxcraft_types::ContentHash;
use serde::{Deserialize, Serialize};

use crate::cache::{self, CacheRecord, Completion, Retirement, Unavailable};
use crate::{CleanupRecord, CoordError, Coordinator};

/// The most deferred hits in one durable step of a lookup round: a resumed stage of tens of
/// thousands of hits writes them in steps of this many, not one step each and not one file of
/// all of them. Not tunable: only the count of durable steps depends on it, never a result.
const HIT_GROUP: usize = 1024;

/// A quarantine decision: confirmed damaged bytes at the location of an artifact in the project
/// store move to `quarantine/<id>-<artifact>`. Durable before the move.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quarantine {
    /// The number of the decision in the project, from 1.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub id: u64,
    /// The artifact whose bytes at this location are damaged.
    pub artifact: ContentHash,
    /// What the check found.
    pub damage: String,
    /// The plain BLAKE3 and the length of the damaged bytes: the move acts only on these.
    pub bytes: ContentHash,
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub len: u64,
}

impl Quarantine {
    /// The name in `quarantine/`.
    pub fn target(&self) -> String {
        format!("{}-{}", self.id, self.artifact.to_hex())
    }
}

/// What the lookup of a task found.
enum Found {
    /// A hit, or a lookup that decided nothing.
    Hit,
    /// No binding gave the task its result: it will run.
    Miss,
    /// A check could not decide: the job paused.
    Paused,
}

/// What the checks of an artifact, or of all outputs of a binding, found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Availability {
    /// Present, and every byte passed its check.
    Present,
    /// Confirmed unavailable: absent, or damaged and now in quarantine.
    Unavailable(Unavailable),
    /// No decision: a check that did not finish, or an unsupported version (the pause reason).
    Unknown(PauseReason, String),
}

impl Coordinator {
    /// Applies one record of `cache/` read or written.
    pub(crate) fn apply_cache(&mut self, record: CacheRecord) {
        self.bindings.apply(&record);
        self.cache.push(record);
    }

    /// The decision that made an absent artifact unavailable: its quarantine when a quarantine
    /// record of it moved its bytes, else the absence that the store confirmed.
    fn absence(&self, name: &ContentHash) -> Unavailable {
        let root = self.project.store().root();
        let moved = self
            .quarantines
            .iter()
            .rev()
            .filter(|q| q.artifact == *name)
            .find(|q| root.symlink_metadata(format!("{QUARANTINE}/{}", q.target())).is_ok());
        match moved {
            Some(q) => Unavailable::Quarantined { output: *name, quarantine: q.id },
            None => Unavailable::Absent { output: *name },
        }
    }

    /// The authoritative check of one artifact. Confirmed damage goes to quarantine first.
    pub(crate) fn check_artifact(&mut self, name: &ContentHash) -> Result<Availability, CoordError> {
        let store = self.project.store();
        Ok(match store.check(name) {
            Ok(Existence::Present(_)) => Availability::Present,
            Ok(Existence::Absent) => Availability::Unavailable(self.absence(name)),
            Ok(Existence::Damaged(_)) => self.quarantine(name)?,
            Ok(Existence::NotKnown(detail)) => Availability::Unknown(
                PauseReason::Storage,
                format!("the check of {name} did not finish: {detail}"),
            ),
            Err(e) => unknown(name, &e),
        })
    }

    /// The checks of every output of a binding: the first that is not present decides.
    fn check_binding(&mut self, record: &Completion) -> Result<Availability, CoordError> {
        for output in &record.outputs {
            match self.check_artifact(output)? {
                Availability::Present => {}
                other => return Ok(other),
            }
        }
        Ok(Availability::Present)
    }

    /// The quarantine of confirmed damaged bytes: the record, then the move.
    fn quarantine(&mut self, name: &ContentHash) -> Result<Availability, CoordError> {
        let damage = match self.project.store().damage(name) {
            Ok(Some(d)) => d,
            // Valid again, or gone, since the check: no damage to quarantine.
            Ok(None) => {
                return Ok(match self.project.store().check(name) {
                    Ok(Existence::Present(_)) => Availability::Present,
                    Ok(Existence::Absent) => Availability::Unavailable(self.absence(name)),
                    Ok(other) => {
                        Availability::Unknown(PauseReason::Storage, format!("the check of {name}: {other:?}"))
                    }
                    Err(e) => unknown(name, &e),
                });
            }
            Err(e) => return Ok(unknown(name, &e)),
        };
        let record = Quarantine {
            id: self.quarantines.len() as u64 + 1,
            artifact: *name,
            damage: damage.detail,
            bytes: damage.bytes,
            len: damage.len,
        };
        self.step("quarantine")?;
        self.project.append(&Stream::Cleanup, &[CleanupRecord::Quarantine(record.clone())])?;
        self.quarantines.push(record.clone());
        self.cleanup.forget(name);
        self.step("quarantine move")?;
        Ok(match self.project.store().quarantine(name, &record.bytes, &record.target()) {
            Ok(Quarantined::Moved | Quarantined::AlreadyMoved | Quarantined::Gone) => {
                Availability::Unavailable(Unavailable::Quarantined { output: *name, quarantine: record.id })
            }
            Ok(Quarantined::Valid) => Availability::Present,
            Ok(Quarantined::Other) => Availability::Unknown(
                PauseReason::Storage,
                format!("the bytes of {name} changed during their quarantine; nothing was moved"),
            ),
            Err(e) => unknown(name, &e),
        })
    }

    /// The moves of quarantine records that a stop left out (on load): each checks again that
    /// the location still holds the damaged bytes of its record, so a valid restoration is
    /// never moved. A move that fails stays pending for the next load.
    pub(crate) fn finish_quarantines(&self) {
        let store = self.project.store();
        for q in &self.quarantines {
            if store.root().symlink_metadata(format!("{QUARANTINE}/{}", q.target())).is_ok() {
                continue;
            }
            let _ = store.quarantine(&q.artifact, &q.bytes, &q.target());
        }
    }

    /// The quarantine of names that a reuse check found damaged (a stage result is not a task
    /// output, so no binding check reaches it): each is confirmed again and moved, so the stage
    /// can publish its new result under the name. True when a check could not decide and the
    /// job paused.
    pub(crate) fn quarantine_all(&mut self, job: JobId, names: &[ContentHash]) -> Result<bool, CoordError> {
        for name in names {
            if let Availability::Unknown(reason, detail) = self.check_artifact(name)? {
                self.write(vec![JobRecord::Pause { job, reason, task: None, detail }])?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The durable retirement of a binding whose output is unavailable.
    fn retire(&mut self, record: &Completion, decision: Unavailable) -> Result<(), CoordError> {
        let retirement =
            CacheRecord::Retirement(Retirement { key: record.key, binding: record.binding(), decision });
        self.step("retirement")?;
        self.project.append(&Stream::Cache, std::slice::from_ref(&retirement))?;
        self.apply_cache(retirement);
        Ok(())
    }

    /// The task lookup over variants for every task of the job that is ready for its first
    /// attempt and not yet looked up by this process, until none is left (a hit can make the
    /// next segment or a consumer ready). True when the job paused.
    pub(crate) fn lookups(&mut self, job: JobId) -> Result<bool, CoordError> {
        let paused = self.lookup_rounds(job);
        if paused.is_err() {
            // Hits that never became durable: their tasks are looked up again.
            for hit in std::mem::take(&mut self.hits) {
                if let (JobRecord::Hit { task, .. } | JobRecord::ItemHit { task, .. }, Some(l)) =
                    (&hit, self.looked.get_mut(&job))
                {
                    l.remove(task);
                }
            }
        }
        paused
    }

    /// The rounds of [`Self::lookups`]: each looks up the tasks that were ready at its start, in
    /// stage and plan order, and makes its hits durable at its end (in groups of
    /// [`HIT_GROUP`]); the next round finds the tasks that they made ready.
    fn lookup_rounds(&mut self, job: JobId) -> Result<bool, CoordError> {
        loop {
            let looked = self.looked.get(&job);
            let ready: Vec<TaskId> = self
                .state(job)?
                .lookup_ready_ids()
                .filter(|t| looked.is_none_or(|l| !l.contains(*t)))
                .cloned()
                .collect();
            if ready.is_empty() {
                return Ok(false);
            }
            for task in ready {
                // A lookup that paused the job runs again after the resume.
                if self.lookup_task(job, &task)? {
                    return Ok(true);
                }
                self.looked.entry(job).or_default().insert(task);
                if self.hits.len() >= HIT_GROUP {
                    self.write(Vec::new())?;
                }
            }
            self.write(Vec::new())?;
        }
    }

    /// The records of a checked hit: a hit alone waits for the end of its round (or the next
    /// write), one with decisions is written now.
    fn hit_records(&mut self, records: Vec<JobRecord>) -> Result<(), CoordError> {
        match <[JobRecord; 1]>::try_from(records) {
            Ok([hit]) => {
                self.hits.push(hit);
                Ok(())
            }
            Err(records) => self.write(records),
        }
    }

    /// Whether the lookup of a ready task before its first attempt could change anything, with
    /// the records `new` added: a binding of its task key or of its item key exists, active or
    /// retired. A task that this process looked up, that had an attempt, or that reads the
    /// source folders has no lookup.
    pub(crate) fn may_hit(
        &self,
        job: JobId,
        task: &parallaxcraft_jobs::TaskState,
        inputs: &[ContentHash],
        new: &[CacheRecord],
    ) -> bool {
        let spec = &task.spec;
        if !task.attempts.is_empty()
            || spec.reads_sources
            || self.looked.get(&job).is_some_and(|l| l.contains(&spec.id))
        {
            return false;
        }
        let added: Vec<&Completion> = new
            .iter()
            .filter_map(|r| match r {
                CacheRecord::Completion(c) => Some(c),
                CacheRecord::Repair(r) => Some(&r.completion),
                _ => None,
            })
            .collect();
        (0..spec.variants).any(|variant| {
            let key = cache::task_key(spec, variant, inputs).key;
            if self.bindings.active(&key).is_some() || added.iter().any(|c| c.key == key) {
                return true;
            }
            let item =
                if spec.item_specs.len() == 1 { cache::item_key(spec, variant, 0, inputs) } else { None };
            item.is_some_and(|key| {
                self.bindings.item_active(&key).is_some()
                    || self.bindings.item_retired(&key).is_some()
                    || added.iter().any(|c| c.item_results.iter().any(|i| i.key == key))
            })
        })
    }

    /// The lookup of one task: the active binding of each variant's key, in order; the first
    /// whose outputs pass the checks is the task's result. An unavailable one is retired and
    /// the lookup goes on, unless the task is a layer whose readers would all be hits with its
    /// name (plans/fv/jobs.md §4.5 "A released layer in a later job"): it then binds that name.
    /// A check that cannot decide pauses the job. A task that misses will run: a released layer
    /// that it binds is made again first ([`Coordinator::remake_named`]). True when it paused.
    fn lookup_task(&mut self, job: JobId, task: &TaskId) -> Result<bool, CoordError> {
        match self.lookup_bindings(job, task)? {
            Found::Paused => Ok(true),
            Found::Hit => Ok(false),
            Found::Miss => {
                self.remake_named(job, task)?;
                Ok(false)
            }
        }
    }

    /// The lookups of [`Self::lookup_task`]: its task key, then its item key.
    fn lookup_bindings(&mut self, job: JobId, task: &TaskId) -> Result<Found, CoordError> {
        let (spec, inputs) = {
            let state = self.state(job)?;
            let Some(t) = state.tasks.get(task) else { return Ok(Found::Hit) };
            (t.spec.clone(), state.bound_inputs(&t.spec))
        };
        // The decisions after the result of a segment or a repair read the other tasks' results
        // (rebindings, additions): the hits before it are applied first.
        if spec.segment.is_some() || spec.redo_of.is_some() {
            self.write(Vec::new())?;
        }
        for variant in 0..spec.variants {
            let key = cache::task_key(&spec, variant, &inputs).key;
            let Some(record) = self.bindings.active(&key).cloned() else { continue };
            let Some(output) = record.outputs.first().copied().filter(|_| record.outputs.len() == 1) else {
                continue;
            };
            let released = match self.check_binding(&record)? {
                Availability::Present => false,
                Availability::Unavailable(decision) => {
                    let named = Named { output: Some(output), items: item_results_of(&record) };
                    if !self.readers_would_hit(job, task, named)? {
                        self.retire(&record, decision)?;
                        continue;
                    }
                    true
                }
                Availability::Unknown(reason, detail) => {
                    self.write(vec![JobRecord::Pause { job, reason, task: Some(task.clone()), detail }])?;
                    return Ok(Found::Paused);
                }
            };
            // The sequenced step: the binding is still the active one, and the task is still
            // ready for its first attempt with the inputs that were checked.
            let state = self.state(job)?;
            let same = self.bindings.active(&key).map(Completion::binding) == Some(record.binding())
                && state.tasks.get(task).is_some_and(|t| t.spec == spec)
                && state.bound_inputs(&spec) == inputs
                && state.lookup_ready_has(task);
            let source = (record.job, record.attempt);
            let items = item_results_of(&record);
            if let Some(records) =
                state.hit(task, variant, key, source, output, record.chain, items, released).filter(|_| same)
            {
                self.hit_records(records)?;
            }
            return Ok(Found::Hit);
        }
        if spec.item_specs.len() == 1 {
            return self.lookup_item(job, task, &spec, &inputs);
        }
        Ok(Found::Miss)
    }

    /// Item reuse for a one-item batch with no task hit (plans/fv/jobs.md §4.3 "Item keys inside
    /// batches"): the active binding of the item key of each variant, in order; its output
    /// passes the store's checks before it is the task's result. An unavailable binding is
    /// retired, and the item of another committed batch that holds the key, checked, repairs it
    /// (an `item_repair` record); with none, the next variant, and then the task computes. A
    /// cached item error is reused only when the kind declares it a stable item error. An
    /// unavailable output of a layer whose readers would all be hits with it is bound by its
    /// name, as in [`Self::lookup_task`]. A check that cannot decide pauses the job.
    fn lookup_item(
        &mut self,
        job: JobId,
        task: &TaskId,
        spec: &parallaxcraft_jobs::TaskSpec,
        inputs: &[ContentHash],
    ) -> Result<Found, CoordError> {
        let item = spec.items.first().cloned().unwrap_or_default();
        for variant in 0..spec.variants {
            let Some(key) = cache::item_key(spec, variant, 0, inputs) else { continue };
            // The candidates of a repair that failed their checks in this lookup.
            let mut failed: Vec<cache::BindingRef> = Vec::new();
            // Each pass binds, retires, or repairs once: at most one pass for each record.
            for _ in 0..=self.bindings.item_candidates(&key).len() + 1 {
                if let Some((binding, entry)) = self.bindings.item_active(&key) {
                    let entry = entry.clone();
                    let available = match (entry.output, &entry.error) {
                        (Some(output), _) => self.check_artifact(&output)?,
                        (None, Some(code)) if spec.stable_item_error(code) => Availability::Present,
                        // An error that the kind no longer declares stable: the item computes.
                        _ => break,
                    };
                    let released = match available {
                        Availability::Present => false,
                        Availability::Unavailable(decision) => {
                            let result = entry.result_as(&item);
                            let named = Named { output: result.output, items: vec![result] };
                            if !self.readers_would_hit(job, task, named)? {
                                self.retire_item(key, binding, decision)?;
                                continue;
                            }
                            true
                        }
                        Availability::Unknown(reason, detail) => {
                            self.write(vec![JobRecord::Pause {
                                job,
                                reason,
                                task: Some(task.clone()),
                                detail,
                            }])?;
                            return Ok(Found::Paused);
                        }
                    };
                    let state = self.state(job)?;
                    let same = self.bindings.item_active(&key).map(|(b, _)| b) == Some(binding)
                        && state.tasks.get(task).is_some_and(|t| t.spec == *spec)
                        && state.bound_inputs(spec) == inputs
                        && state.lookup_ready_has(task);
                    let source = (binding.job, binding.attempt);
                    if let Some(records) = state
                        .item_hit(task, variant, key, source, entry.result_as(&item), released)
                        .filter(|_| same)
                    {
                        self.hit_records(records)?;
                    }
                    return Ok(Found::Hit);
                }
                let Some((replaces, decision)) =
                    self.bindings.item_retired(&key).map(|(b, d)| (b, d.clone()))
                else {
                    break;
                };
                // The first other committed batch, in the project order, whose item passes its
                // check repairs the binding.
                let candidate = self
                    .bindings
                    .item_candidates(&key)
                    .into_iter()
                    .find(|(b, _)| !failed.contains(b))
                    .map(|(b, e)| (b, e.output, e.error.clone()));
                let Some((source, output, error)) = candidate else { break };
                let available = match (output, error) {
                    (Some(output), _) => self.check_artifact(&output)?,
                    (None, Some(code)) if spec.stable_item_error(&code) => Availability::Present,
                    _ => {
                        failed.push(source);
                        continue;
                    }
                };
                match available {
                    Availability::Present => {
                        let repair = cache::CacheRecord::ItemRepair(cache::ItemRepair {
                            key,
                            replaces,
                            decision,
                            binding: source,
                        });
                        self.step("item repair")?;
                        self.project.append(&Stream::Cache, std::slice::from_ref(&repair))?;
                        self.apply_cache(repair);
                    }
                    Availability::Unavailable(_) => failed.push(source),
                    Availability::Unknown(reason, detail) => {
                        self.write(vec![JobRecord::Pause { job, reason, task: Some(task.clone()), detail }])?;
                        return Ok(Found::Paused);
                    }
                }
            }
        }
        Ok(Found::Miss)
    }

    /// The durable retirement of an item binding whose output is unavailable.
    fn retire_item(
        &mut self,
        key: ContentHash,
        binding: cache::BindingRef,
        decision: Unavailable,
    ) -> Result<(), CoordError> {
        let retirement = CacheRecord::ItemRetirement(cache::ItemRetirement { key, binding, decision });
        self.step("item retirement")?;
        self.project.append(&Stream::Cache, std::slice::from_ref(&retirement))?;
        self.apply_cache(retirement);
        Ok(())
    }

    /// The commit step of a reported result (`records`: the accepted end and its decisions):
    /// the key is looked up again before the result commits. Another record that binds it and
    /// passes its checks is the task's result, and the attempt is retired; an unavailable one is
    /// retired, and the result commits as its repair; a check that cannot decide makes the end a
    /// storage block, which pauses the job.
    /// The task key that a commit of `attempt` binds, on `state`; none for a task that reads
    /// the source folders (it adds no completion record).
    pub(crate) fn commit_key(
        &self,
        state: &parallaxcraft_jobs::JobState,
        attempt: AttemptId,
    ) -> Option<ContentHash> {
        let a = state.attempts.get(&attempt)?;
        let t = state.tasks.get(&a.task).filter(|t| !t.spec.reads_sources)?;
        Some(cache::task_key(&t.spec, a.variant, &state.bound_inputs(&t.spec)).key)
    }

    pub(crate) fn settle_commit(
        &mut self,
        job: JobId,
        attempt: AttemptId,
        records: Vec<JobRecord>,
    ) -> Result<Vec<JobRecord>, CoordError> {
        if !matches!(records.first(), Some(JobRecord::End { end: AttemptEnd::Committed { .. }, .. })) {
            return Ok(records);
        }
        let Some(key) = self.commit_key(self.state(job)?, attempt) else { return Ok(records) };
        let Some(record) = self.bindings.active(&key).cloned() else { return Ok(records) };
        let Some(output) = record.outputs.first().copied().filter(|_| record.outputs.len() == 1) else {
            return Ok(records);
        };
        match self.check_binding(&record)? {
            Availability::Present => {
                // The first committed result is the only one used: this attempt, and every other
                // open attempt of the task, ends as retired, and the task binds that record.
                let state = self.state(job)?;
                let Some(a) = state.attempts.get(&attempt) else { return Ok(records) };
                let retire: Vec<JobRecord> = state
                    .attempts
                    .iter()
                    .filter(|(_, o)| o.task == a.task && o.open())
                    .map(|(n, _)| JobRecord::Retire { job, attempt: *n })
                    .collect();
                let mut after = state.clone();
                for r in &retire {
                    after.apply(r)?;
                }
                let source = (record.job, record.attempt);
                match after.hit(
                    &a.task,
                    a.variant,
                    key,
                    source,
                    output,
                    record.chain,
                    item_results_of(&record),
                    false,
                ) {
                    Some(hit) => Ok(retire.into_iter().chain(hit).collect()),
                    None => Ok(records),
                }
            }
            Availability::Unavailable(decision) => {
                self.retire(&record, decision)?;
                Ok(records)
            }
            Availability::Unknown(_, detail) => {
                let end = AttemptEnd::Blocked { reason: BlockReason::Storage, detail, damaged: None };
                Ok(match self.state(job)?.report(attempt, end) {
                    parallaxcraft_jobs::Report::Accept(blocked) => blocked,
                    _ => Vec::new(),
                })
            }
        }
    }

    /// The host's check after an attempt ended with a storage error: the authoritative checks
    /// of the task's bound inputs. `None` when every input is present or a check cannot decide
    /// (the storage error stands). Else the records that repair each lost input (a plan
    /// generation for an output of an unpublished task of the job, or a pause for a pinned or
    /// published result) and the end that replaces the storage error.
    pub(crate) fn lost_inputs(
        &mut self,
        job: JobId,
        attempt: AttemptId,
    ) -> Result<Option<(Vec<JobRecord>, AttemptEnd)>, CoordError> {
        let (task, mut inputs) = {
            let state = self.state(job)?;
            let Some(a) = state.attempts.get(&attempt) else { return Ok(None) };
            let Some(t) = state.tasks.get(&a.task) else { return Ok(None) };
            (t.spec.id.clone(), state.bound_inputs(&t.spec))
        };
        inputs.sort_unstable();
        inputs.dedup();
        let mut lost = Vec::new();
        for input in &inputs {
            match self.check_artifact(input)? {
                Availability::Present => {}
                Availability::Unavailable(_) => lost.push(*input),
                Availability::Unknown(..) => return Ok(None),
            }
        }
        if lost.is_empty() {
            return Ok(None);
        }
        let mut records = Vec::new();
        let mut after = self.state(job)?.clone();
        for input in &lost {
            // The task that committed it: as its output, or as the output of one of its items.
            let producer = after
                .tasks
                .values()
                .find(|t| {
                    !t.superseded
                        && t.commit.is_some()
                        && (t.commit.is_some_and(|c| c.output == *input)
                            || t.items.iter().any(|r| r.output == Some(*input)))
                })
                .map(|t| t.spec.id.clone());
            match producer.as_ref().and_then(|p| after.repair(p)) {
                Some(plan) => {
                    after.apply(&plan)?;
                    records.push(plan);
                }
                None if after.pause.is_none() => {
                    let what = match &producer {
                        Some(p) => format!("the result of {p}, published by its stage"),
                        None => "a pinned or published result".to_string(),
                    };
                    let pause = JobRecord::Pause {
                        job,
                        reason: PauseReason::Unavailable,
                        task: Some(task.clone()),
                        detail: format!(
                            "the input {input} of {task} ({what}) is unavailable; only bytes with this hash restore it"
                        ),
                    };
                    after.apply(&pause)?;
                    records.push(pause);
                }
                None => {}
            }
        }
        let names: Vec<String> = lost.iter().map(ToString::to_string).collect();
        let end = AttemptEnd::Blocked {
            reason: BlockReason::InputUnavailable,
            detail: format!("unavailable inputs: {}", names.join(", ")),
            damaged: None,
        };
        Ok(Some((records, end)))
    }

    /// The host's check of a name that an attempt could not publish because its bytes failed
    /// their check (plans/fv/jobs.md §4.5 rules 2 and 5): confirmed damage goes to quarantine
    /// through the sequenced step, and the end that frees the task to run again replaces the
    /// storage error. `None` when the name holds checked bytes or a check cannot decide (the
    /// storage error stands).
    pub(crate) fn damaged_output(&mut self, name: &ContentHash) -> Result<Option<AttemptEnd>, CoordError> {
        let detail = match self.check_artifact(name)? {
            Availability::Unavailable(Unavailable::Quarantined { quarantine, .. }) => {
                format!("the damaged bytes at {name} are in quarantine {quarantine}")
            }
            Availability::Unavailable(Unavailable::Absent { .. }) => format!("{name} is free again"),
            Availability::Present | Availability::Unknown(..) => return Ok(None),
        };
        Ok(Some(AttemptEnd::Blocked { reason: BlockReason::DamagedOutput, detail, damaged: Some(*name) }))
    }
}

/// The item results of a batch's completion record, as a cache hit of the same task gives them.
fn item_results_of(record: &Completion) -> Vec<parallaxcraft_types::ItemResult> {
    record.item_results.iter().map(|e| e.result_as(&e.item)).collect()
}

/// A check that gives no decision: an unsupported version is its own typed pause; anything
/// else is a storage failure.
fn unknown(name: &ContentHash, e: &StoreError) -> Availability {
    match e {
        StoreError::UnsupportedVersion { .. } => {
            Availability::Unknown(PauseReason::UnsupportedVersion, e.to_string())
        }
        _ => Availability::Unknown(PauseReason::Storage, format!("the check of {name}: {e}")),
    }
}
