//! The image quality step (plans/fv/sparse.md §5.1 row "Sharpness score"; owner decision
//! 2026-12-10, pxc-g0zu): the sharpness score and the blur width of every eligible photo, for the
//! review. An optional step with the package id `c01q`: no default workflow holds it, and no stage
//! reads its product. It informs; it never removes an image. `images.list` shows the scores, and
//! `images.exclude` with a sharpness limit needs them: an image with no score is "not measured",
//! never a score of 0.
//!
//! # Tasks
//!
//! | Kind | Split | Failure kind | Output |
//! | --- | --- | --- | --- |
//! | `c01q.score` | batches of up to [`BATCH`] eligible photos, each photo an item with its own key (its content hash, the decoder and the kernel version) | skippable; stable item error `decode_refused` | the [`Sharpness`] of each photo, and the item manifest |
//!
//! A photo whose score another batch holds is bound, not measured again, so a run after new
//! photos were added measures only those. The photos are decoded at full size through the worker's
//! scratch cache ([`crate::photo::decoded`]), so a match step after it finds the pixels there.
//!
//! # Product
//!
//! `image_quality`: the payload [`SCORES_ROLE`] is the [`QualityTable`], in image order. A photo
//! with no score is in its `failed` list with the reason, and the product is then partial.

use std::collections::BTreeMap;

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
use parallaxcraft_image::DECODER_VERSION;
use parallaxcraft_image::review;
pub use parallaxcraft_image::review::Sharpness;
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{ContentHash, ImageId, ItemResult, ItemSpec, Resources, SolutionStatus};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::c01_ingest::{DECODE_LIMITS, ImageRecord, MAX_FILE_BYTES, PHOTO_TASK_BASE, read_inventory};
use crate::info::C01Q as INFO;
use crate::photo::{self, PhotoError};
use crate::stage::{
    Assembled, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage, get_json,
    put_items, put_json,
};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The most photos of one task: they are measured side by side.
pub const BATCH: usize = 8;

const SCORE_KIND: &str = "c01q.sharpness";
/// The parameter of a task's memory, from its photos.
const MEMORY_PARAM: &str = "memory";

/// The memory of a score task of `photos` with `threads` CPU slots: the largest photos side by
/// side, each its bytes, its full-size decode, its grey image (4 bytes a pixel) and its score's
/// rows (pxc-80g9).
fn score_memory(photos: &[&ImageRecord], threads: u32) -> u64 {
    let mut peaks: Vec<u64> = photos
        .iter()
        .map(|i| {
            let pixels = u64::from(i.content.width) * u64::from(i.content.height);
            i.bytes + i.content.decode_profile().peak(0) + 4 * pixels + (16 << 20)
        })
        .collect();
    peaks.sort_unstable_by(|a, b| b.cmp(a));
    PHOTO_TASK_BASE + peaks.iter().take(threads.max(1) as usize).sum::<u64>()
}
const TABLE_KIND: &str = "c01q.table";
/// The payload role of the [`QualityTable`] in the product.
pub const SCORES_ROLE: &str = "scores";
const PRODUCT_VERSION: u32 = 1;
/// The stable item error: the pinned bytes do not decode at full size with this decoder.
const DECODE_REFUSED: &str = "decode_refused";

/// The score of one photo.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageScore {
    pub image: ImageId,
    /// The content hash of the photo: the score belongs to these bytes.
    pub hash: ContentHash,
    pub sharpness: Sharpness,
}

/// A photo with no score.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoScore {
    pub image: ImageId,
    pub hash: ContentHash,
    pub code: String,
}

/// The payload of the product: every eligible photo of the image list once, in image order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityTable {
    pub scores: Vec<ImageScore>,
    pub failed: Vec<NoScore>,
}

/// The table of a published `image_quality` product.
pub fn read_quality(store: &dyn ArtifactStore, product: &ContentHash) -> Result<QualityTable, TaskFailure> {
    let wrong = |detail: String| TaskFailure::Error { code: "wrong_input".into(), detail };
    let bytes = store.get(product, &READ_BUDGET)?;
    let content = ProductContent::decode(product, &bytes).map_err(|e| wrong(e.to_string()))?;
    let table = content
        .payloads
        .iter()
        .find(|p| content.product == INFO.output && p.role == SCORES_ROLE)
        .ok_or_else(|| wrong(format!("{product} is a {} with no {SCORES_ROLE}", content.product)))?;
    get_json(store, &table.hash, TABLE_KIND)
}

#[derive(Debug)]
struct Score;

static SCORE: Score = Score;
static KINDS: [&dyn TaskKind; 1] = [&SCORE];

/// The item of a photo: everything its score is computed from.
fn item_of(image: &ImageRecord) -> ItemSpec {
    ItemSpec {
        inputs: vec![],
        params: BTreeMap::from([
            ("hash".to_string(), image.content.hash.to_hex()),
            ("decoder".to_string(), DECODER_VERSION.to_string()),
            ("kernel".to_string(), review::SHARPNESS_VERSION.to_string()),
        ]),
        access: BTreeMap::new(),
    }
}

/// The score artifact of one photo, or `None` when its bytes do not decode.
fn score(env: &dyn TaskEnv, input: &TaskInput, spec: &ItemSpec) -> Result<Option<ContentHash>, TaskFailure> {
    env.check_cancel()?;
    let hash: ContentHash = spec.params.get("hash").and_then(|h| h.parse().ok()).ok_or_else(|| {
        TaskFailure::Error { code: "bad_task".into(), detail: "an item names no photo hash".into() }
    })?;
    let at = photo::locate(env, input, hash)?;
    let image = match photo::decoded(env, &at.pinned(hash, MAX_FILE_BYTES), &DECODE_LIMITS) {
        Ok(i) => i,
        Err(PhotoError::Failure(f)) => return Err(f),
        Err(PhotoError::Decode(_)) => return Ok(None),
    };
    env.check_cancel()?;
    let sharpness = review::sharpness(&review::luma(&image), image.width, image.height);
    put_json(env.store(), env.scope(), SCORE_KIND, &sharpness, &Names::NONE).map(Some)
}

impl TaskKind for Score {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c01q.score",
            version: 1,
            required: false,
            input_errors: &[DECODE_REFUSED],
            variants: 1,
        }
    }

    /// One CPU slot per photo of the batch.
    fn resources(&self, items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources { cpu: items.len().clamp(1, BATCH) as u32, ..Resources::TASK_DEFAULT }]
    }

    /// The photos of the batch decoded at full size side by side, each with its grey image
    /// ([`score_memory`]).
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(MEMORY_PARAM)?.parse().ok()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let specs = input.batch_items()?;
        let scores: Vec<_> = specs.par_iter().map(|i| score(env, input, i.spec)).collect();
        let mut items = Vec::with_capacity(scores.len());
        for (item, score) in input.items.iter().zip(scores) {
            items.push(match score? {
                Some(name) => ItemResult::output(item, name),
                None => ItemResult::error(item, DECODE_REFUSED),
            });
        }
        put_items(env.store(), env.scope(), items)
    }
}

/// The image quality package.
#[derive(Debug)]
pub struct ImageQuality;

pub static STAGE: ImageQuality = ImageQuality;

fn image_list(inputs: &StageInputs<'_>) -> Result<ContentHash, StageError> {
    inputs
        .reads
        .get("c01")
        .copied()
        .ok_or_else(|| StageError::Invalid("the inventory (c01) is not bound".into()))
}

impl StagePackage for ImageQuality {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let inventory = read_inventory(inputs.store, &image_list(inputs)?)?;
        let (held, new): (Vec<&ImageRecord>, Vec<&ImageRecord>) =
            inventory.eligible().partition(|i| inputs.items.reusable(&SCORE, &item_of(i), &[]));
        let tasks = held
            .chunks(1)
            .chain(new.chunks(BATCH))
            .filter_map(|batch| {
                let first = batch.first()?;
                Some(PlannedTask {
                    name: format!("score-{}", first.id),
                    kind: &SCORE,
                    items: batch.iter().map(|i| i.id.to_string()).collect(),
                    item_specs: batch.iter().map(|i| item_of(i)).collect(),
                    inputs: vec![],
                    after: vec![],
                    after_items: vec![],
                    params: BTreeMap::from([(
                        MEMORY_PARAM.to_string(),
                        score_memory(batch, (batch.len() as u32).min(inputs.budget.cpu)).to_string(),
                    )]),
                })
            })
            .collect();
        Ok(Planned { tasks, complete: true })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let list = image_list(inputs)?;
        let inventory = read_inventory(inputs.store, &list)?;
        // A half of a split batch has its own name, so an item is found by its photo.
        let mut results: BTreeMap<&str, Result<ContentHash, String>> = BTreeMap::new();
        for task in inputs.tasks {
            for item in &task.items {
                results.insert(item.as_str(), task.item(item));
            }
        }
        let mut table = QualityTable::default();
        for image in inventory.eligible() {
            let (id, hash) = (image.id, image.content.hash);
            let result = results.remove(id.to_string().as_str()).unwrap_or(Err("no_result".into()));
            match result {
                Ok(name) => table.scores.push(ImageScore {
                    image: id,
                    hash,
                    sharpness: get_json(inputs.store, &name, SCORE_KIND)?,
                }),
                Err(code) => table.failed.push(NoScore { image: id, hash, code }),
            }
        }
        let (scored, failed) = (table.scores.len(), table.failed.len());
        if scored == 0 {
            return Ok(Assembled::NoValidSolution {
                reason: if failed == 0 {
                    "no_eligible_images: the image list has no image that can be used".into()
                } else {
                    format!("no_score: none of the {failed} images could be measured")
                },
            });
        }
        let mut missing: BTreeMap<String, u64> = BTreeMap::new();
        for f in &table.failed {
            *missing.entry(f.code.clone()).or_default() += 1;
        }
        let table = put_json(inputs.store, scope, TABLE_KIND, &table, &Names::NONE)?;
        let mut content = ProductContent {
            product: INFO.output.into(),
            product_version: PRODUCT_VERSION,
            payloads: vec![RoleHash { role: SCORES_ROLE.into(), hash: table }],
            inputs: vec![RoleHash { role: "c01".into(), hash: list }],
            frame: None,
            defines: vec![],
            solution_status: if failed > 0 { SolutionStatus::Partial } else { SolutionStatus::Complete },
            usable: BTreeMap::from([("scored_images".to_string(), scored.to_string())]),
            items: ItemTally {
                planned: (scored + failed) as u64,
                with_result: scored as u64,
                missing: missing.into_iter().map(|(code, n)| (code, n.to_string())).collect(),
            },
            limits: vec![],
        };
        content.normalise();
        let (_, bytes) = content.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
        let header = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        Ok(Assembled::Product { header, content: Box::new(content) })
    }
}
