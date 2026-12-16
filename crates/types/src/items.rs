//! Items of a batch (plans/fv/jobs.md §4.3 "Item keys inside batches"): a task kind can declare
//! that the items of its batches are independent computations (the features of one image, the
//! matching of one pair). Each such item has its own key, from what is declared here and never
//! from the batch, and its own result in the batch's committed item manifest.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ContentHash;

/// What one item of a batch computes from: the key material of the item. The batch stays the
/// unit of scheduling and commit; another batch membership or item order never changes this.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemSpec {
    /// The positions of the item's immutable inputs, in order: in the task's plan-time inputs,
    /// then, in a task that reads items of other batches and no whole task, in those items.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<u32>,
    /// The item's parameters, in canonical text: part of its computation and of its key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, String>,
    /// Access data only (the root and path of a source whose content hash `params` pins): how a
    /// worker reaches the bytes, never part of a key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub access: BTreeMap<String, String>,
}

/// The result of one item in a committed item manifest: its output artifact, or a stable item
/// error that the kind declares (one of its input errors). A storage, resource, or lost error is
/// never an item result: it ends the whole attempt.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemResult {
    /// The item, as the batch names it.
    pub item: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<ContentHash>,
    /// The declared error code, when there is no output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ItemResult {
    /// An item with its output.
    pub fn output(item: &str, output: ContentHash) -> Self {
        Self { item: item.to_string(), output: Some(output), error: None }
    }

    /// An item with a declared error.
    pub fn error(item: &str, code: &str) -> Self {
        Self { item: item.to_string(), output: None, error: Some(code.to_string()) }
    }

    /// Exactly one of an output and an error.
    pub fn well_formed(&self) -> bool {
        self.output.is_some() != self.error.is_some()
    }
}

/// The keep rule of a task kind's outputs (plans/fv/jobs.md §4.5 "Lifetime and clean-up"). A
/// product, and what its header needs, is kept by its reachability from a retained revision,
/// never by this rule; the rule decides what happens to a committed output that no product needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeepRule {
    /// It can be made again: kept while its stage has not ended, a task that may still run reads
    /// it, or something live needs its bytes; then a clean-up after the grace period removes it.
    #[default]
    Cache,
    /// An estimation layer (pass A and pass B depth maps): only the tasks that bind it read it,
    /// never the stage check. Once the planning of its stage is complete (its consumer set is
    /// closed) and each of those tasks has a durable end, the host releases it during the stage,
    /// with no grace period, unless something live or a pin still needs it.
    UntilConsumersEnd,
}

impl KeepRule {
    pub fn is_cache(&self) -> bool {
        *self == KeepRule::Cache
    }
}
