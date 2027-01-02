//! "Use the changed photos" (plans/fv/app.md §2.10 W10; plans/fv/platform.md §5.16 row "The bytes
//! at a source location differ from the stored hash"; plans/plan.md §3.4 "Jobs pin source bytes"):
//! the user accepts the other bytes that an ingest found at the path of a known image.
//!
//! A setup edit, as the sensor edits are: it saves the accepted bytes of each image (its label and
//! the content hash the ingest saw there, [`UseChanged`]) in block 1, and marks every current
//! product of the block out of date: each came from the image list, which the next ingest makes
//! with the new bytes, so everything that came from those images runs again by its keys. Nothing
//! is computed here, and nothing else changes:
//!
//! - an old revision keeps the old hash, and a running or paused job keeps its pinned revision
//!   and bytes (it pauses on the changed photo; only a new run uses the new bytes);
//! - the next ingest takes exactly the accepted bytes at the image's path as its bytes, with its
//!   id and label; other bytes there stay "source changed" (never a new identity in silence).
//!
//! It is not "Locate photos" ([`crate::relink`]): that finds the same bytes elsewhere and
//! computes nothing again; this accepts other bytes, and what came from them runs again.

use std::sync::atomic::AtomicBool;

use parallaxcraft_jobs::{FailurePolicy, JobId};
use parallaxcraft_pipeline::stages::c01_ingest::ImageOutcome;
use parallaxcraft_project::Stream;
use parallaxcraft_project::revision::Revision;
use parallaxcraft_types::{ContentHash, USE_CHANGED_KEY, UseChanged};

use crate::{Engine, EngineError};

/// What the edit did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsedChanged {
    /// The revision that holds the choice (the head when nothing changed).
    pub revision: ContentHash,
    pub changed: bool,
    /// The images whose new bytes are accepted now: label and new hash.
    pub images: Vec<(String, ContentHash)>,
    /// The current products that became out of date.
    pub out_of_date: usize,
}

/// The saved choice of a block (none saved: none). A saved value that is not canonical is an
/// error: the revision is damaged.
fn saved(revision: &Revision) -> Result<UseChanged, EngineError> {
    match revision.block(Revision::SETTINGS_BLOCK).and_then(|b| b.settings.get(USE_CHANGED_KEY)) {
        None => Ok(UseChanged::default()),
        Some(toml::Value::String(text)) => UseChanged::from_text(text)
            .map_err(|e| EngineError::Refused(format!("the saved changed photos are damaged: {e}"))),
        Some(_) => Err(EngineError::Refused("the saved changed photos are damaged".into())),
    }
}

/// The header of the current image list of a revision, if it has one.
fn image_list(revision: &Revision) -> Option<ContentHash> {
    revision
        .block(Revision::SETTINGS_BLOCK)
        .and_then(|b| b.current_product(parallaxcraft_pipeline::info::C01.output, "block"))
        .map(|p| p.header)
}

impl Engine {
    /// Accepts the new bytes of the images named by label, or with none named of every image
    /// that the current image list marks "source changed" (module text). `expected` is the
    /// revision the caller saw: an image list that changed since then is a conflict, as the
    /// caller chose from another list. Refused when a named image is not marked changed.
    pub fn use_changed(
        &mut self,
        labels: &[String],
        expected: Option<&ContentHash>,
        op: &str,
    ) -> Result<UsedChanged, EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            let revision = made.unwrap_or(head_hash);
            return Ok(UsedChanged { revision, changed: true, images: Vec::new(), out_of_date: 0 });
        }
        if let Some(expected) = expected.filter(|e| **e != head_hash) {
            let seen = self.revision_in_history(&head, expected)?;
            if image_list(&seen) != image_list(&head) {
                return Err(EngineError::Conflict(format!(
                    "the image list changed since revision {expected}: look at the changed photos again"
                )));
            }
        }
        let inventory = self.head_inventory()?.ok_or_else(|| {
            EngineError::Refused("the block has no image list: run the ingest first".into())
        })?;
        let changed: Vec<(&str, ContentHash)> = inventory
            .images
            .iter()
            .filter_map(|i| match i.outcome {
                ImageOutcome::SourceChanged { now } => Some((i.label.as_str(), now)),
                _ => None,
            })
            .collect();
        let chosen: Vec<(String, ContentHash)> = if labels.is_empty() {
            changed.iter().map(|(l, h)| (l.to_string(), *h)).collect()
        } else {
            labels
                .iter()
                .map(|l| {
                    let hash = changed.iter().find(|(c, _)| c == l).map(|(_, h)| *h);
                    hash.map(|h| (l.clone(), h)).ok_or_else(|| {
                        let known = inventory.images.iter().any(|i| i.label == *l);
                        EngineError::Refused(if known {
                            format!("{l:?} is not marked \"source changed\": its bytes are the stored ones")
                        } else {
                            format!("{l:?} is not an image of the image list")
                        })
                    })
                })
                .collect::<Result<_, _>>()?
        };
        let mut setting = saved(&head)?;
        let mut new = false;
        for (label, hash) in &chosen {
            new |= setting.accept(label, *hash);
        }
        if !new {
            return Ok(UsedChanged { revision: head_hash, changed: false, images: chosen, out_of_date: 0 });
        }
        let names: Vec<&str> = chosen.iter().map(|(l, _)| l.as_str()).collect();
        let why = match names.as_slice() {
            [one] => format!("photo {one} changed: the next run uses its new bytes"),
            many => format!("{} photos changed: the next run uses their new bytes", many.len()),
        };
        let text = setting.to_text();
        let mut out_of_date = 0;
        let revision = self.setup_edit(op, |block| {
            block.settings.insert(USE_CHANGED_KEY.into(), toml::Value::String(text));
            for p in block.products.iter_mut().filter(|p| p.current) {
                p.out_of_date = Some(why.clone());
                out_of_date += 1;
            }
        })?;
        Ok(UsedChanged { revision, changed: true, images: chosen, out_of_date })
    }

    /// How much work the accepted photos make (plans/fv/app.md §2.10: the app shows it first):
    /// on a dry engine after the edit, the request of the newest job that ran the ingest,
    /// planned again under a new request id as `job.again` plans it. `None`: no job ran the
    /// ingest yet, so no run is known to run again.
    pub(crate) fn plan_ingest_again(&mut self) -> Result<Option<JobId>, EngineError> {
        let jobs: Vec<JobId> = self.coord.jobs().map(|j| j.job).collect();
        for earlier in jobs.into_iter().rev() {
            let text = String::from_utf8_lossy(&self.coord.request(earlier)?).into_owned();
            let Ok((mut request, _)) = crate::rights::parse_request(&text) else { continue };
            if !request.steps.iter().any(|s| s.stage == parallaxcraft_pipeline::info::C01.id) {
                continue;
            }
            request.request_id = format!("{}#again", request.request_id);
            self.again = Some(earlier);
            let policy = self.coord.head(earlier).map(|j| j.policy).unwrap_or(FailurePolicy::Stop);
            let new = self.start_job(&request, policy)?;
            self.run_job(new, &AtomicBool::new(false))?;
            return Ok(Some(new));
        }
        Ok(None)
    }

    /// The revision `wanted` in the history of `head` (its parents), or refused.
    fn revision_in_history(&self, head: &Revision, wanted: &ContentHash) -> Result<Revision, EngineError> {
        let mut at = head.parent;
        loop {
            let Some(hash) = at else {
                return Err(EngineError::Refused(format!(
                    "revision {wanted} is not in the history of this project"
                )));
            };
            let revision = self.project().read_revision(&hash)?;
            if hash == *wanted {
                return Ok(revision);
            }
            at = revision.parent;
        }
    }
}
