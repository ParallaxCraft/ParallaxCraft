//! Cache keys and the records of `cache/` (plans/plan.md §4.3 "Cache key", "Stage reuse";
//! plans/fv/jobs.md §4.3 "Lookup over variants", "Stage reuse", "Logical task, variant,
//! attempt"; §4.6 "Commit protocol").
//!
//! - [`task_key`]: the base key of a task, `hash(kernel id, kernel version, numeric class,
//!   execution profile, parameters, input hashes, shard identity)`; its seed,
//!   `hash("task-seed-v1", base key)`; and the cache key, which covers both. The task id and
//!   the attempt are not part of it: two jobs that ask for the same computation get the same
//!   key and seed. The values compiled into a kind are parameters too ([`method_hash`]).
//! - [`stage_key`]: the identity of a stage result for stage reuse: the stage package, the
//!   kinds of its tasks with their versions and values (its method), the bound input results
//!   (their canonical headers carry the solution states and frames), the effective settings and step
//!   parameters with every default written out, and the output scope. The task split and the
//!   measured speeds are not part of it.
//! - [`CacheRecord`]: the records of `cache/`. The host writes one completion record for each
//!   committed task, after its commit in the attempt ledger and before it acts on the commit;
//!   recovery writes a record that a stop left out ([`crate::Coordinator::load`]). The first
//!   completion of a key is its cache entry. A binding whose output the store confirms absent
//!   or damaged gets a durable retirement; the next completion of that key is a repair record,
//!   the only record that can add a second binding for a key (plans/fv/jobs.md §4.5 rule 5).
//! - [`Bindings`]: the active binding of each key, derived from these records in their order:
//!   the first completion, or the newest accepted repair of a retired binding.
//!
//! Every hash here is BLAKE3 in key-derivation mode with a context of its own
//! ([`parallaxcraft_artifact::derive_hash`]), each part length-prefixed and each list with its
//! count, so a key of one kind never equals a content name or a key of another kind.

use std::collections::BTreeMap;

use parallaxcraft_artifact::derive_hash;
use parallaxcraft_jobs::{AttemptId, JobId, TaskId, TaskSpec};
use parallaxcraft_types::{ChainStatus, ContentHash, ItemResult};
use serde::{Deserialize, Serialize};

const TASK_BASE_CONTEXT: &str = "ParallaxCraft 2026-12 task base key v1";
const TASK_SEED_CONTEXT: &str = "ParallaxCraft 2026-12 task-seed-v1";
const TASK_KEY_CONTEXT: &str = "ParallaxCraft 2026-12 task cache key v1";
const STAGE_KEY_CONTEXT: &str = "ParallaxCraft 2026-12 stage key v1";
const ITEM_KEY_CONTEXT: &str = "ParallaxCraft 2026-12 item key v1";
const METHOD_CONTEXT: &str = "ParallaxCraft 2026-12 method values v1";

/// The numeric class of every kernel until the cross-platform test exists (plans/plan.md §4.3
/// "Numeric class").
pub const NUMERIC_CLASS: &str = "tolerant";

/// The parts of a key: tagged, length-prefixed by [`derive_hash`], lists with their counts.
#[derive(Default)]
struct Parts(Vec<Vec<u8>>);

impl Parts {
    fn text(&mut self, tag: &str, value: &str) -> &mut Self {
        self.0.push(tag.as_bytes().to_vec());
        self.0.push(value.as_bytes().to_vec());
        self
    }

    fn number(&mut self, tag: &str, value: u64) -> &mut Self {
        self.0.push(tag.as_bytes().to_vec());
        self.0.push(value.to_le_bytes().to_vec());
        self
    }

    fn positions(&mut self, tag: &str, values: &[u32]) -> &mut Self {
        self.number(tag, values.len() as u64);
        self.0.extend(values.iter().map(|v| v.to_le_bytes().to_vec()));
        self
    }

    fn hashes(&mut self, tag: &str, values: &[ContentHash]) -> &mut Self {
        self.number(tag, values.len() as u64);
        self.0.extend(values.iter().map(|h| h.as_bytes().to_vec()));
        self
    }

    fn texts<'a>(&mut self, tag: &str, values: impl ExactSizeIterator<Item = &'a str>) -> &mut Self {
        self.number(tag, values.len() as u64);
        self.0.extend(values.map(|v| v.as_bytes().to_vec()));
        self
    }

    fn map<'a>(
        &mut self,
        tag: &str,
        values: impl ExactSizeIterator<Item = (&'a str, &'a [u8])>,
    ) -> &mut Self {
        self.number(tag, values.len() as u64);
        for (k, v) in values {
            self.0.push(k.as_bytes().to_vec());
            self.0.push(v.to_vec());
        }
        self
    }

    fn hash(&self, context: &str) -> ContentHash {
        let parts: Vec<&[u8]> = self.0.iter().map(Vec::as_slice).collect();
        derive_hash(context, &parts)
    }
}

/// The hash of the values that a task kind computes with and that no parameter names
/// ([`TaskSpec::method`]); `None` when it declares none.
pub fn method_hash(values: &BTreeMap<String, String>) -> Option<ContentHash> {
    if values.is_empty() {
        return None;
    }
    let mut parts = Parts::default();
    parts.map("values", values.iter().map(|(k, v)| (k.as_str(), v.as_bytes())));
    Some(parts.hash(METHOD_CONTEXT))
}

/// The keys of one task variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskKey {
    /// The stable base key.
    pub base: ContentHash,
    /// The seed of the task's random choices: `hash("task-seed-v1", base)`.
    pub seed: ContentHash,
    /// The cache key: covers the base key and the seed.
    pub key: ContentHash,
}

/// The parameters of an item that its key covers: all but the source locations, as for a task.
fn item_params(item: &parallaxcraft_types::ItemSpec) -> impl ExactSizeIterator<Item = (&str, &[u8])> {
    let keyed: Vec<(&str, &[u8])> = item
        .params
        .iter()
        .filter(|(k, _)| !k.starts_with(parallaxcraft_types::LOCATION_PARAM_PREFIX))
        .map(|(k, v)| (k.as_str(), v.as_bytes()))
        .collect();
    keyed.into_iter()
}

/// The parameters of a task that its key covers: all but the source locations
/// ([`parallaxcraft_types::LOCATION_PARAM_PREFIX`]), which are access data.
fn keyed_params(spec: &TaskSpec) -> impl ExactSizeIterator<Item = (&str, &[u8])> {
    let keyed: Vec<(&str, &[u8])> = spec
        .params
        .iter()
        .filter(|(k, _)| !k.starts_with(parallaxcraft_types::LOCATION_PARAM_PREFIX))
        .map(|(k, v)| (k.as_str(), v.as_bytes()))
        .collect();
    keyed.into_iter()
}

/// The keys of a task with `variant` and its bound `inputs` (the plan-time inputs, then the
/// outputs of the tasks it reads, in order). The execution profile is the variant's profile
/// and its place among the variants of that profile ([`TaskSpec::profile_index`]): the CPU
/// variants after a GPU variant have the keys of a task without one. The shard identity is the
/// list of items the task owns. A batch with item specs adds them, with their parameters and
/// never their access data; a task with none keeps the key it had before item specs existed.
pub fn task_key(spec: &TaskSpec, variant: u32, inputs: &[ContentHash]) -> TaskKey {
    let mut parts = Parts::default();
    parts
        .text("kernel", &spec.kind)
        .number("kernel_version", u64::from(spec.kind_version))
        .text("numeric_class", NUMERIC_CLASS)
        .text("profile", spec.profile_of(variant))
        .number("variant", u64::from(spec.profile_index(variant)))
        .map("params", keyed_params(spec))
        .hashes("inputs", inputs)
        .texts("shard", spec.items.iter().map(String::as_str));
    if !spec.item_specs.is_empty() {
        parts.number("item_specs", spec.item_specs.len() as u64);
        for item in &spec.item_specs {
            parts
                .positions("item_inputs", &item.inputs)
                .map("item_params", item.params.iter().map(|(k, v)| (k.as_str(), v.as_bytes())));
        }
    }
    if let Some(method) = spec.method {
        parts.hashes("method", &[method]);
    }
    let base = parts.hash(TASK_BASE_CONTEXT);
    let seed = derive_hash(TASK_SEED_CONTEXT, &[base.as_bytes()]);
    let key = derive_hash(TASK_KEY_CONTEXT, &[base.as_bytes(), seed.as_bytes()]);
    TaskKey { base, seed, key }
}

/// The item key of item `index` of a batch with `variant` (plans/fv/jobs.md §4.3 "Item keys
/// inside batches"): the kernel and its version, the numeric class, the execution profile and
/// the variant's place in it, the item's parameters, and its declared inputs. No batch identity,
/// membership, order, access data, or measured value is part of it, so another batch with the
/// same item gives the same key. `bound` are the task's bound inputs, as for [`task_key`].
/// `None` for a task with no item spec at `index` (or one that names an input the task does not
/// have), and for an item that names an item of another batch when one of those that the task
/// reads gave no output: the places after it are then not those of the plan.
pub fn item_key(spec: &TaskSpec, variant: u32, index: usize, bound: &[ContentHash]) -> Option<ContentHash> {
    let item = spec.item_specs.get(index)?;
    let planned = spec.inputs.len();
    let whole = bound.len() == spec.item_input_count();
    let inputs: Vec<ContentHash> = item
        .inputs
        .iter()
        .map(|p| usize::try_from(*p).ok().filter(|p| *p < planned || whole).and_then(|p| bound.get(p)))
        .map(Option::<&ContentHash>::copied)
        .collect::<Option<_>>()?;
    let mut parts = Parts::default();
    parts
        .text("kernel", &spec.kind)
        .number("kernel_version", u64::from(spec.kind_version))
        .text("numeric_class", NUMERIC_CLASS)
        .text("profile", spec.profile_of(variant))
        .number("variant", u64::from(spec.profile_index(variant)))
        .map("params", item_params(item))
        .hashes("inputs", &inputs);
    if let Some(method) = spec.method {
        parts.hashes("method", &[method]);
    }
    Some(parts.hash(ITEM_KEY_CONTEXT))
}

/// What a stage key covers.
#[derive(Clone, Debug)]
pub struct StageKeyInput<'a> {
    /// The stage package id (`c05`).
    pub stage: &'a str,
    /// The task kinds of the package with their versions and the hashes of their values
    /// ([`method_hash`]): the method and its output checks.
    pub kinds: Vec<(&'a str, u32, Option<ContentHash>)>,
    /// The bound result of each stage it reads, by package id.
    pub reads: &'a BTreeMap<String, ContentHash>,
    /// The effective saved settings and step parameters, in canonical text, with every default
    /// written out.
    pub settings: &'a BTreeMap<String, String>,
    /// The output scope (`block`).
    pub scope: &'a str,
}

/// The stage key of [`StageKeyInput`].
pub fn stage_key(input: &StageKeyInput<'_>) -> ContentHash {
    let mut kinds = input.kinds.clone();
    kinds.sort_unstable();
    kinds.dedup();
    // The version, then the hash of the values if the kind declares any.
    let methods: Vec<Vec<u8>> = kinds
        .iter()
        .map(|(_, version, values)| {
            let mut m = version.to_le_bytes().to_vec();
            m.extend(values.iter().flat_map(|h| h.as_bytes().iter().copied()));
            m
        })
        .collect();
    let mut parts = Parts::default();
    parts
        .text("stage", input.stage)
        .map("kinds", kinds.iter().zip(&methods).map(|((k, _, _), m)| (*k, m.as_slice())))
        .map("reads", input.reads.iter().map(|(k, h)| (k.as_str(), h.as_bytes().as_slice())))
        .map("settings", input.settings.iter().map(|(k, v)| (k.as_str(), v.as_bytes())))
        .text("scope", input.scope);
    parts.hash(STAGE_KEY_CONTEXT)
}

/// A completion record: the commit of one logical task as the cache index has it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completion {
    /// The cache key of the task variant.
    pub key: ContentHash,
    /// The seed that the key gives.
    pub seed: ContentHash,
    pub job: JobId,
    pub task: TaskId,
    /// The committed attempt and its variant (execution profile).
    pub attempt: AttemptId,
    pub variant: u32,
    /// The task kind and its version: the version covers the output checks of the kind, which
    /// the committed output passed (a kind declares no separate check results yet).
    pub kind: String,
    pub kind_version: u32,
    /// The items the task owns: its output domain.
    #[serde(default)]
    pub items: Vec<String>,
    /// The bound input hashes, in order.
    #[serde(default)]
    pub inputs: Vec<ContentHash>,
    /// All output hashes of the task.
    pub outputs: Vec<ContentHash>,
    /// Of a segment: the chain status that its output state carries, so a cache hit continues
    /// the chain like the commit did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<ChainStatus>,
    /// Of a batch with item specs: each item with its item key and its result, the committed
    /// item manifest as the index holds it (plans/fv/jobs.md §4.3 "Item keys inside batches").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub item_results: Vec<ItemEntry>,
}

/// One item of a committed batch: its item key and its result (an output, or a declared stable
/// item error).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemEntry {
    pub key: ContentHash,
    pub item: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<ContentHash>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ItemEntry {
    fn of(key: ContentHash, r: &ItemResult) -> Self {
        Self { key, item: r.item.clone(), output: r.output, error: r.error.clone() }
    }

    /// The result, under the name that a task of another batch gives the item.
    pub fn result_as(&self, item: &str) -> ItemResult {
        ItemResult { item: item.to_string(), output: self.output, error: self.error.clone() }
    }
}

impl Completion {
    /// The completion record of a committed task, with the item results of a batch.
    #[expect(clippy::too_many_arguments, reason = "the fields of a committed task")]
    pub fn of(
        job: JobId,
        attempt: AttemptId,
        variant: u32,
        spec: &TaskSpec,
        inputs: Vec<ContentHash>,
        output: ContentHash,
        chain: Option<ChainStatus>,
        items: &[ItemResult],
    ) -> Self {
        let keys = task_key(spec, variant, &inputs);
        let item_results = items
            .iter()
            .enumerate()
            .filter_map(|(n, r)| Some(ItemEntry::of(item_key(spec, variant, n, &inputs)?, r)))
            .collect();
        Self {
            key: keys.key,
            seed: keys.seed,
            job,
            task: spec.id.clone(),
            attempt,
            variant,
            kind: spec.kind.clone(),
            kind_version: spec.kind_version,
            items: spec.items.clone(),
            inputs,
            outputs: vec![output],
            chain,
            item_results,
        }
    }

    /// The reference of this record.
    pub fn binding(&self) -> BindingRef {
        BindingRef { job: self.job, attempt: self.attempt }
    }
}

/// A completion or repair record of `cache/`, named by its job and committed attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BindingRef {
    pub job: JobId,
    pub attempt: AttemptId,
}

/// The decision that made an output of a binding unavailable (plans/fv/jobs.md §4.5 rule 5).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cause", rename_all = "snake_case", deny_unknown_fields)]
pub enum Unavailable {
    /// The authoritative check of the store found the output missing, with no removal record
    /// (another program deleted it).
    Absent { output: ContentHash },
    /// The output was confirmed damaged and moved to quarantine by the `quarantine` record
    /// `quarantine` of `cleanup/`.
    Quarantined {
        output: ContentHash,
        #[serde(with = "parallaxcraft_types::u64_text")]
        quarantine: u64,
    },
}

/// The durable retirement of the active binding of a key: no lookup uses it again, also when
/// bytes with its hashes come back; only a repair record makes a new binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retirement {
    pub key: ContentHash,
    pub binding: BindingRef,
    pub decision: Unavailable,
}

/// A repair record: the completion of a task whose key had a retired binding. It names that
/// binding and the decision that made it unavailable, and becomes the active binding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Repair {
    pub replaces: BindingRef,
    pub decision: Unavailable,
    pub completion: Completion,
}

/// The durable retirement of the active binding of an item key: the item of the batch record
/// `binding` is unavailable; no lookup uses it again, also when its bytes come back.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemRetirement {
    pub key: ContentHash,
    pub binding: BindingRef,
    pub decision: Unavailable,
}

/// The repair of a retired item binding: the item key binds the checked result that the batch
/// record `binding` holds for it (another committed batch, or a new computation of the item),
/// in place of the retired one. No batch or consumer manifest changes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemRepair {
    pub key: ContentHash,
    pub replaces: BindingRef,
    pub decision: Unavailable,
    pub binding: BindingRef,
}

/// One record of `cache/`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case", deny_unknown_fields)]
pub enum CacheRecord {
    /// The completion of a task.
    Completion(Completion),
    /// The retirement of a binding.
    Retirement(Retirement),
    /// The completion of a task that repairs a retired binding.
    Repair(Repair),
    /// The retirement of an item binding.
    ItemRetirement(ItemRetirement),
    /// The rebinding of a retired item key to the result of another batch record.
    ItemRepair(ItemRepair),
}

/// The binding of one key.
#[derive(Clone, Debug, PartialEq, Eq)]
struct KeyBinding {
    record: BindingRef,
    /// Its retirement, if any: the key then has no active binding.
    retired: Option<Unavailable>,
}

/// The bindings of the cache keys, derived from the records of `cache/` in the project order
/// (plans/fv/jobs.md §4.5 rule 5): one binding for each key, the first completion or the newest
/// accepted repair; a retirement leaves the key with no active binding until a repair. A record
/// that does not follow these rules (a second completion of a key, a repair of a binding that is
/// not the retired one) binds nothing.
///
/// Item keys (plans/fv/jobs.md §4.3 "Item keys inside batches") have bindings of their own, by
/// the same rules: the first committed batch in the project order that holds an item key binds
/// it, a later batch never changes an available binding, a retirement leaves the key unbound, and
/// only an item repair binds it again, to the item of another committed batch record (never one
/// whose binding was retired, also when its bytes came back).
#[derive(Clone, Debug, Default)]
pub struct Bindings {
    records: BTreeMap<BindingRef, Completion>,
    keys: BTreeMap<ContentHash, KeyBinding>,
    /// Each item key with the batch records that hold it, in the project order.
    item_sources: BTreeMap<ContentHash, Vec<BindingRef>>,
    items: BTreeMap<ContentHash, KeyBinding>,
    /// The item bindings that were ever retired: never bound again.
    item_retired: std::collections::BTreeSet<(ContentHash, BindingRef)>,
}

impl Bindings {
    /// Whether a record follows the rules, so applying it changes a binding.
    pub fn accepts(&self, record: &CacheRecord) -> bool {
        match record {
            CacheRecord::Completion(c) => {
                !self.keys.contains_key(&c.key) && !self.records.contains_key(&c.binding())
            }
            CacheRecord::Retirement(r) => {
                self.keys.get(&r.key).is_some_and(|k| k.record == r.binding && k.retired.is_none())
            }
            CacheRecord::Repair(r) => {
                let c = &r.completion;
                self.keys.get(&c.key).is_some_and(|k| k.record == r.replaces && k.retired.is_some())
                    && !self.records.contains_key(&c.binding())
            }
            CacheRecord::ItemRetirement(r) => {
                self.items.get(&r.key).is_some_and(|k| k.record == r.binding && k.retired.is_none())
            }
            CacheRecord::ItemRepair(r) => {
                self.items.get(&r.key).is_some_and(|k| k.record == r.replaces && k.retired.is_some())
                    && !self.item_retired.contains(&(r.key, r.binding))
                    && self.item_entry(&r.binding, &r.key).is_some()
            }
        }
    }

    /// Applies one record; `false` when it binds nothing.
    pub fn apply(&mut self, record: &CacheRecord) -> bool {
        if !self.accepts(record) {
            return false;
        }
        match record {
            CacheRecord::Completion(c) | CacheRecord::Repair(Repair { completion: c, .. }) => {
                self.keys.insert(c.key, KeyBinding { record: c.binding(), retired: None });
                self.records.insert(c.binding(), c.clone());
                for entry in &c.item_results {
                    self.item_sources.entry(entry.key).or_default().push(c.binding());
                    self.items.entry(entry.key).or_insert(KeyBinding { record: c.binding(), retired: None });
                }
            }
            CacheRecord::Retirement(r) => {
                if let Some(k) = self.keys.get_mut(&r.key) {
                    k.retired = Some(r.decision.clone());
                }
            }
            CacheRecord::ItemRetirement(r) => {
                if let Some(k) = self.items.get_mut(&r.key) {
                    k.retired = Some(r.decision.clone());
                }
                self.item_retired.insert((r.key, r.binding));
            }
            CacheRecord::ItemRepair(r) => {
                self.items.insert(r.key, KeyBinding { record: r.binding, retired: None });
            }
        }
        true
    }

    /// The entry of an item key in a batch record.
    pub(crate) fn item_entry(&self, record: &BindingRef, key: &ContentHash) -> Option<&ItemEntry> {
        self.records.get(record)?.item_results.iter().find(|e| e.key == *key)
    }

    /// The active binding of an item key, with its entry: a candidate for item reuse, not yet a
    /// hit (its output passes the store's checks first).
    pub fn item_active(&self, key: &ContentHash) -> Option<(BindingRef, &ItemEntry)> {
        let k = self.items.get(key).filter(|k| k.retired.is_none())?;
        Some((k.record, self.item_entry(&k.record, key)?))
    }

    /// The retired binding of an item key that no repair has replaced yet, with its decision.
    pub fn item_retired(&self, key: &ContentHash) -> Option<(BindingRef, &Unavailable)> {
        let k = self.items.get(key)?;
        k.retired.as_ref().map(|d| (k.record, d))
    }

    /// Whether a lookup of the item key for `spec` may find a result: an active binding (an
    /// output, or a stable item error of the task), or a retired binding that another committed
    /// batch may repair. A hint for planning; the lookup checks the bytes.
    pub fn item_reusable(&self, key: &ContentHash, spec: &TaskSpec) -> bool {
        let usable =
            |e: &ItemEntry| e.output.is_some() || e.error.as_ref().is_some_and(|c| spec.stable_item_error(c));
        match self.item_active(key) {
            Some((_, entry)) => usable(entry),
            None => {
                self.item_retired(key).is_some() && self.item_candidates(key).iter().any(|(_, e)| usable(e))
            }
        }
    }

    /// The other committed batch records that hold an item key and whose binding of it was
    /// never retired, in the project order: the candidates of an item repair.
    pub fn item_candidates(&self, key: &ContentHash) -> Vec<(BindingRef, &ItemEntry)> {
        self.item_sources
            .get(key)
            .into_iter()
            .flatten()
            .filter(|b| !self.item_retired.contains(&(*key, **b)))
            .filter_map(|b| Some((*b, self.item_entry(b, key)?)))
            .collect()
    }

    /// The active binding of a key: a candidate for a lookup, not yet a hit.
    pub fn active(&self, key: &ContentHash) -> Option<&Completion> {
        let k = self.keys.get(key).filter(|k| k.retired.is_none())?;
        self.records.get(&k.record)
    }

    /// The retired binding of a key that no repair has replaced yet, with its decision.
    pub fn retired(&self, key: &ContentHash) -> Option<(BindingRef, &Unavailable)> {
        let k = self.keys.get(key)?;
        k.retired.as_ref().map(|d| (k.record, d))
    }

    /// A completion or repair record that bound a key.
    pub fn record(&self, binding: &BindingRef) -> Option<&Completion> {
        self.records.get(binding)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> TaskSpec {
        let text = r#"
            id = "c05/depth-0001"
            kind = "mvs.sweep"
            kind_version = 3
            required = true
            items = ["img-0001", "img-0002"]
            params = { size = "1/2", filter = "strict" }
            variants = 2
        "#;
        toml::from_str(text).unwrap()
    }

    /// The keys of a task with the GPU off are the keys every earlier run made (a cache built
    /// before GPU variants stays valid); a GPU variant first gives its own key, and the CPU
    /// variants after it keep theirs, so a fallback and a run with the GPU off share an entry.
    #[test]
    fn gpu_variants_keep_the_cpu_keys() {
        let inputs = [ContentHash::from_bytes([7; 32]), ContentHash::from_bytes([9; 32])];
        let off = spec();
        let cpu0 = task_key(&off, 0, &inputs).key;
        let cpu1 = task_key(&off, 1, &inputs).key;
        // Pinned before GPU variants existed (the code of 2026-12-07).
        assert_eq!(cpu0.to_hex(), "cd3856525dde8ec038133d464af611167f20c51fd37b2bf53665ce3af486f4d8");
        assert_eq!(cpu1.to_hex(), "baeacef182b9ff26277d6f31ad1b9535714b34b77847acd43b8aa3e124ae80b1");
        let on = TaskSpec {
            variants: 3,
            profiles: vec!["gpu:gpu".into(), "cpu".into(), "cpu".into()],
            ..off.clone()
        };
        let gpu = task_key(&on, 0, &inputs).key;
        assert_eq!((task_key(&on, 1, &inputs).key, task_key(&on, 2, &inputs).key), (cpu0, cpu1));
        assert!(gpu != cpu0 && gpu != cpu1);
        let other = TaskSpec { profiles: vec!["gpu:tiles".into(), "cpu".into(), "cpu".into()], ..on };
        assert_ne!(task_key(&other, 0, &inputs).key, gpu);
    }

    /// An item that reads an item of another batch has the key of its bytes, in any batch: a
    /// pair verified in a group binds its result again when it is planned alone (pxc-kao0). When
    /// a read item gave no output, the ones after it move up, and no key is made: a false hit
    /// would give one pair the result of another.
    #[test]
    fn an_item_that_reads_another_batch_keeps_its_key() {
        let hash = |n: u8| ContentHash::from_bytes([n; 32]);
        let item =
            |inputs: &[u32]| parallaxcraft_types::ItemSpec { inputs: inputs.to_vec(), ..Default::default() };
        let read = |item: &str| parallaxcraft_jobs::ItemRef {
            task: parallaxcraft_jobs::TaskId::new("c05/other").unwrap(),
            item: item.into(),
        };
        let group = TaskSpec {
            inputs: vec![hash(1), hash(2)],
            item_specs: vec![item(&[0, 2]), item(&[1, 3])],
            after_items: vec![read("a"), read("b")],
            ..spec()
        };
        let alone = TaskSpec {
            items: vec!["img-0002".into()],
            inputs: vec![hash(2), hash(4)],
            item_specs: vec![item(&[0, 1])],
            ..spec()
        };
        let bound = [hash(1), hash(2), hash(3), hash(4)];
        let key = item_key(&group, 0, 1, &bound);
        assert!(key.is_some());
        assert_eq!(key, item_key(&alone, 0, 0, &alone.inputs));
        assert_ne!(key, item_key(&group, 0, 0, &bound));
        assert_eq!(item_key(&group, 0, 0, &bound[..3]), None);
    }
}
