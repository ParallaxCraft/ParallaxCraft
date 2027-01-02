//! A released layer in a later job (plans/fv/jobs.md §4.5 "A released layer in a later job";
//! pxc-k5on).
//!
//! The estimation layers of a job (pass A and pass B depth maps, the refiltered maps of the
//! dense cloud) are released while their stage runs, but their bindings stay: a consumer's key
//! binds the layer's name, never its bytes. When the lookup of a layer task in a later job finds
//! its binding unavailable, it asks first whether every reader of the task in the plan would be a
//! hit with that name bound ([`Guess`]). If so, the task takes a hit that binds the name only
//! (`released` in the record): nothing reads the bytes, and the binding is not retired. Else the
//! binding is retired and the layer computes, as for any unavailable binding.
//!
//! The guess is a hint, never a result: each reader then takes its own checked hit. A reader
//! whose lookup misses while it binds such a name has the layer made again first, as the repair
//! of a task of the job, before it gets a grant ([`Coordinator::remake_named`]); a remade layer
//! with other bytes supersedes the readers that bound the old name (`JobState::rebinds`).

use std::collections::BTreeMap;

use parallaxcraft_jobs::{JobId, JobState, Named, TaskId, TaskSpec, TaskState};
use parallaxcraft_store::LocalFolder;
use parallaxcraft_types::{ContentHash, KeepRule};

use crate::cache::{Bindings, Completion, item_key, task_key};
use crate::{CoordError, Coordinator};

/// The longest chain of layers and producers that a guess follows: a filter reads pass B maps,
/// which read pass A maps; a pass A item reads only its plan. Not tunable: a longer chain is
/// taken as a miss, which only computes a layer that a deeper guess might have spared.
const DEPTH: usize = 6;

/// The guess of one layer task's readers, on the job's state and the cache's bindings, with the
/// result of each open task and the verdict of each reader that it has made.
struct Guess<'a> {
    state: &'a JobState,
    bindings: &'a Bindings,
    store: &'a LocalFolder,
    /// The result that each open task is taken to give; `None`: not known.
    names: BTreeMap<TaskId, Option<Named>>,
    /// Whether each reader would be a hit.
    hits: BTreeMap<TaskId, bool>,
}

/// What the guesses of a lookup round found, for the next layer of the round: the layers of a stage
/// have the same readers (each window of C10 reads every colour task), so a guess of its own for
/// each layer costs the square of their links. It holds while the job has no new record. A
/// retirement does not end it: a retired binding gives the same name ([`Guess::name_of`]), and a
/// reader is looked up only after the round of its layers.
#[derive(Debug)]
pub(crate) struct Guessed {
    /// The job, and the batches written when they were made.
    at: (JobId, u64),
    names: BTreeMap<TaskId, Option<Named>>,
    hits: BTreeMap<TaskId, bool>,
}

impl Guess<'_> {
    /// The inputs that `spec` would bind, each open task it reads named by [`Self::named`].
    fn inputs(&mut self, spec: &TaskSpec, depth: usize) -> Option<Vec<ContentHash>> {
        let state = self.state;
        state.predicted_inputs(spec, &mut |t| self.named(t, depth))
    }

    fn named(&mut self, t: &TaskState, depth: usize) -> Option<Named> {
        if let Some(n) = self.names.get(&t.spec.id) {
            return n.clone();
        }
        let n = self.name_of(t, depth);
        self.names.insert(t.spec.id.clone(), n.clone());
        n
    }

    /// The result an open task is taken to give: that of the binding its lookup would find (its
    /// task key, then its item key, over its variants in order), also a retired one. A task that
    /// computes again is taken to give the bytes of its binding: the depth kinds give the same
    /// bytes for a key on one workstation. `None` for a running task or one with no binding.
    fn name_of(&mut self, t: &TaskState, depth: usize) -> Option<Named> {
        if !t.attempts.is_empty() || depth > DEPTH {
            return None;
        }
        let spec = &t.spec;
        let inputs = self.inputs(spec, depth + 1)?;
        let bindings = self.bindings;
        for variant in 0..spec.variants {
            let key = task_key(spec, variant, &inputs).key;
            let record = bindings
                .active(&key)
                .or_else(|| bindings.retired(&key).and_then(|(b, _)| bindings.record(&b)));
            if let Some(r) = record.filter(|r| r.outputs.len() == 1) {
                return Some(Named { output: r.outputs.first().copied(), items: item_results(r) });
            }
        }
        let item = spec.items.first().filter(|_| spec.item_specs.len() == 1)?;
        for variant in 0..spec.variants {
            let Some(key) = item_key(spec, variant, 0, &inputs) else { continue };
            let entry = bindings
                .item_active(&key)
                .map(|(_, e)| e)
                .or_else(|| bindings.item_candidates(&key).first().map(|(_, e)| *e))
                .or_else(|| bindings.item_retired(&key).and_then(|(b, _)| bindings.item_entry(&b, &key)));
            if let Some(e) = entry {
                // An error that the kind no longer declares stable: the item computes.
                if e.output.is_none() && !e.error.as_ref().is_some_and(|c| spec.stable_item_error(c)) {
                    return None;
                }
                let result = e.result_as(item);
                return Some(Named { output: result.output, items: vec![result] });
            }
        }
        None
    }

    /// Whether every output is in the store: a guess, not the check of a lookup.
    fn present(&self, names: &[ContentHash]) -> bool {
        names.iter().all(|n| self.store.size(n).is_ok_and(|s| s.is_some()))
    }

    /// Whether every reader of `task` would be a hit; its stage's planning must be complete, so
    /// that no plan task can add a reader.
    fn readers_hit(&mut self, task: &TaskState, depth: usize) -> bool {
        if depth > DEPTH || !self.state.stage(&task.stage).is_some_and(|s| s.complete) {
            return false;
        }
        let state = self.state;
        let readers: Vec<&TaskState> = state.readers(task).collect();
        readers.into_iter().all(|r| self.would_hit(r, depth))
    }

    fn would_hit(&mut self, reader: &TaskState, depth: usize) -> bool {
        if let Some(h) = self.hits.get(&reader.spec.id) {
            return *h;
        }
        let h = self.hit_of(reader, depth);
        self.hits.insert(reader.spec.id.clone(), h);
        h
    }

    /// Whether a reader would be a hit: it has a result already, or its key with the guessed
    /// inputs has an active binding whose outputs are there. A reader that is itself a layer
    /// whose binding names absent bytes counts when its own readers would all be hits.
    fn hit_of(&mut self, reader: &TaskState, depth: usize) -> bool {
        if reader.commit.is_some() || reader.skip.is_some() {
            return true;
        }
        if reader.closed() || !reader.attempts.is_empty() || depth > DEPTH {
            return false;
        }
        let spec = &reader.spec;
        let Some(inputs) = self.inputs(spec, depth + 1) else { return false };
        let bindings = self.bindings;
        let mut absent = false;
        for variant in 0..spec.variants {
            let key = task_key(spec, variant, &inputs).key;
            if let Some(r) = bindings.active(&key).filter(|r| r.outputs.len() == 1) {
                if self.present(&r.outputs) {
                    return true;
                }
                absent = true;
            }
        }
        if spec.item_specs.len() == 1 {
            for variant in 0..spec.variants {
                let Some(key) = item_key(spec, variant, 0, &inputs) else { continue };
                let entries = bindings.item_active(&key).into_iter().chain(bindings.item_candidates(&key));
                for (_, e) in entries {
                    match (e.output, &e.error) {
                        (Some(o), _) if self.present(&[o]) => return true,
                        (None, Some(code)) if spec.stable_item_error(code) => return true,
                        _ => absent = true,
                    }
                }
            }
        }
        absent && spec.keep == KeepRule::UntilConsumersEnd && self.readers_hit(reader, depth + 1)
    }
}

/// The item results of a record, as a hit of the same task gives them.
fn item_results(record: &Completion) -> Vec<parallaxcraft_types::ItemResult> {
    record.item_results.iter().map(|e| e.result_as(&e.item)).collect()
}

impl Coordinator {
    /// Whether a layer task whose binding is unavailable binds the binding's result `named`
    /// by name instead of computing: its kind releases its output when its readers end, and every
    /// reader in the plan would be a hit with that result bound.
    pub(crate) fn readers_would_hit(
        &mut self,
        job: JobId,
        task: &TaskId,
        named: Named,
    ) -> Result<bool, CoordError> {
        let at = (job, self.written);
        let (mut names, hits) =
            self.guessed.take().filter(|g| g.at == at).map(|g| (g.names, g.hits)).unwrap_or_default();
        let state = self.state(job)?;
        let Some(t) = state.tasks.get(task) else { return Ok(false) };
        if t.spec.keep != KeepRule::UntilConsumersEnd || !t.attempts.is_empty() {
            return Ok(false);
        }
        let _guess = tracing::info_span!("coord.released_guess", task = %task).entered();
        names.insert(task.clone(), Some(named));
        let mut guess = Guess { state, bindings: &self.bindings, store: self.project.store(), names, hits };
        let hit = guess.readers_hit(t, 0);
        let Guess { names, hits, .. } = guess;
        self.guessed = Some(Guessed { at, names, hits });
        Ok(hit)
    }

    /// A task that will run binds the name of a released layer: each such layer is made again
    /// first, as the repair of a task of the job (plans/fv/jobs.md §4.5 rule 5), and the task
    /// waits for it. Nothing when the task binds none.
    pub(crate) fn remake_named(&mut self, job: JobId, task: &TaskId) -> Result<(), CoordError> {
        let state = self.state(job)?;
        let Some(t) = state.tasks.get(task) else { return Ok(()) };
        let producers = state.released_producers(&t.spec);
        if producers.is_empty() {
            return Ok(());
        }
        let mut after = state.clone();
        let mut records = Vec::new();
        for p in &producers {
            if let Some(plan) = after.repair(p) {
                after.apply(&plan)?;
                records.push(plan);
            }
        }
        tracing::info!(mark = "coord.remake_named", task = %task, layers = producers.len());
        self.write(records)
    }
}
