//! The sensor edits and the mask import of the block (M1-01; plans/fv/sparse.md §5.1 "Edit
//! sensor groups (first version)", "Usable source region"): setup edits that save a setting of
//! block 1, which the next ingest applies. An edit that changes the setting marks the current
//! image inventory and orientation out of date (the next ingest and orientation use it); an edit
//! that changes nothing makes no revision.

use parallaxcraft_commands::{CommandResult, EditReport, Status};
use parallaxcraft_pipeline::stages::c01_ingest::edits;
use parallaxcraft_project::Stream;
use parallaxcraft_project::revision::Block;
use parallaxcraft_types::{
    ContentHash, MASKS_KEY, MaskImport, SENSOR_EDITS_KEY, SensorEdit, SensorEdits, SetupArgs, SplitBy,
};

use crate::{Engine, EngineError};

/// The products that a sensor edit or a mask import makes out of date.
const OUT_OF_DATE: &[&str] = &["image_list", "orientation"];

/// The saved sensor edits of a block (none saved: none). A saved value that is not canonical
/// sensor edits is an error: the revision is damaged.
pub(crate) fn saved_edits(block: &Block) -> Result<SensorEdits, EngineError> {
    match block.settings.get(SENSOR_EDITS_KEY) {
        None => Ok(SensorEdits::default()),
        Some(toml::Value::String(text)) => SensorEdits::from_text(text)
            .map_err(|e| EngineError::Refused(format!("the saved sensor edits are damaged: {e}"))),
        Some(_) => Err(EngineError::Refused("the saved sensor edits are damaged".into())),
    }
}

/// The saved mask import of a block, if any.
pub(crate) fn saved_masks(block: &Block) -> Result<Option<MaskImport>, EngineError> {
    match block.settings.get(MASKS_KEY) {
        None => Ok(None),
        Some(toml::Value::String(text)) => MaskImport::from_text(text)
            .map(Some)
            .map_err(|e| EngineError::Refused(format!("the saved mask import is damaged: {e}"))),
        Some(_) => Err(EngineError::Refused("the saved mask import is damaged".into())),
    }
}

/// Saves a setting of text (removed when `None`) and marks the products out of date.
fn save(block: &mut Block, key: &str, text: Option<String>, why: &str) {
    match text {
        Some(t) => block.settings.insert(key.into(), toml::Value::String(t)),
        None => block.settings.remove(key),
    };
    for p in block.products.iter_mut().filter(|p| p.current && OUT_OF_DATE.contains(&p.kind.as_str())) {
        p.out_of_date = Some(why.to_string());
    }
}

/// The edit kind of a sensor edit, as a setup step names it.
pub(crate) fn edit_kind(edit: &SensorEdit) -> &'static str {
    match edit {
        SensorEdit::Split { .. } => "split_sensor",
        SensorEdit::Merge { .. } => "merge_sensors",
        SensorEdit::Assign { .. } => "assign_images",
        SensorEdit::Set { .. } => "set_sensor",
    }
}

impl Engine {
    /// Applies a sensor edit to the saved sensor edits of block 1, checked against the image
    /// inventory of the head ([`edits::apply`]): refused when there is none yet, or when the
    /// edit names an unknown sensor or image or breaks a rule. Gives the revision that holds
    /// the edits and whether they changed.
    pub fn edit_sensors(&mut self, edit: &SensorEdit, op: &str) -> Result<(ContentHash, bool), EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        let block = head
            .block(crate::Revision::SETTINGS_BLOCK)
            .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
        let saved = saved_edits(block)?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            return Ok((made.unwrap_or(head_hash), true));
        }
        let inventory = self.head_inventory()?.ok_or_else(|| {
            EngineError::Refused("the block has no image inventory: run images ingest first".into())
        })?;
        let new = edits::apply(&inventory, &saved, edit).map_err(EngineError::Refused)?;
        if new == saved {
            return Ok((head_hash, false));
        }
        let text = (!new.is_empty()).then(|| new.to_text());
        let revision =
            self.setup_edit(op, |block| save(block, SENSOR_EDITS_KEY, text, "the sensors were edited"))?;
        Ok((revision, true))
    }

    /// Saves the mask import of block 1, or removes it (`None`). Gives the revision and whether
    /// it changed.
    pub fn import_masks(
        &mut self,
        import: Option<&MaskImport>,
        op: &str,
    ) -> Result<(ContentHash, bool), EngineError> {
        self.writable()?;
        let replay = self.project().replay_of(&[Stream::Heads])?;
        let (head_hash, head) = self.project().current_revision(&replay)?;
        let block = head
            .block(crate::Revision::SETTINGS_BLOCK)
            .ok_or_else(|| EngineError::Refused("the project has no block 1".into()))?;
        let saved = saved_masks(block)?;
        if let Some(made) = Self::head_of_op(&replay, op) {
            return Ok((made.unwrap_or(head_hash), true));
        }
        if saved.as_ref() == import {
            return Ok((head_hash, false));
        }
        let text = import.map(MaskImport::to_text);
        let revision = self.setup_edit(op, |block| save(block, MASKS_KEY, text, "the masks changed"))?;
        Ok((revision, true))
    }

    /// The user setup of a sensor after `args`, from the saved one. With no sensor named, of the
    /// block's only sensor ([`edits::only_sensor`]): refused with several, or with no inventory.
    pub(crate) fn sensor_setup_edit(
        &self,
        sensor: Option<&str>,
        args: &SetupArgs,
    ) -> Result<SensorEdit, EngineError> {
        let (_, head) = self.project().current_head()?;
        let saved =
            head.block(crate::Revision::SETTINGS_BLOCK).map(saved_edits).transpose()?.unwrap_or_default();
        let only;
        let sensor = match sensor {
            Some(s) => s,
            None => {
                let inventory = self.head_inventory()?.ok_or_else(|| {
                    EngineError::Refused("the block has no image inventory: run images ingest first".into())
                })?;
                only = edits::only_sensor(&inventory, &saved).map_err(EngineError::Refused)?;
                &only
            }
        };
        let current = saved.setup.get(sensor).cloned().unwrap_or_default();
        let setup =
            args.apply(&current).map_err(|e| EngineError::Refused(format!("sensor {sensor:?}: {e}")))?;
        Ok(SensorEdit::Set { sensor: sensor.to_string(), setup })
    }

    /// The edit report of a sensor or mask setup step of a pipeline file.
    pub(crate) fn setup_report(
        step: &str,
        kind: &str,
        (revision, changed): (ContentHash, bool),
    ) -> EditReport {
        EditReport {
            step: step.into(),
            kind: kind.into(),
            revision: revision.to_hex(),
            changed,
            value: None,
            max: None,
        }
    }

    /// The result of a sensor edit or a mask import: its edit report, and the warning that
    /// the next ingest applies it.
    pub(crate) fn setup_result(
        command: &str,
        kind: &str,
        request_id: String,
        (revision, changed): (ContentHash, bool),
    ) -> CommandResult {
        let mut r = CommandResult::new(command, Status::Ok);
        r.request_id = Some(request_id);
        r.artifacts.push(revision.to_hex());
        if changed {
            r.warnings.push(
                "the image inventory and the orientation are out of date: the next ingest applies the edit"
                    .into(),
            );
        }
        r.edits.push(Self::setup_report(command, kind, (revision, changed)));
        r
    }
}

/// A sensor command: accepts the request (`key` is its content), makes the edit, and applies it.
pub(crate) fn command(
    engine: &mut Engine,
    command: &str,
    key: &str,
    request_id: String,
    edit: impl FnOnce(&Engine) -> Result<SensorEdit, EngineError>,
) -> Result<CommandResult, EngineError> {
    let hash = parallaxcraft_artifact::plain_hash(format!("{command}\n{key}").as_bytes()).to_hex();
    engine.accept_request(&request_id, command, &hash)?;
    let edit = edit(engine)?;
    let made = engine.edit_sensors(&edit, &format!("{request_id}/edit"))?;
    Ok(Engine::setup_result(command, edit_kind(&edit), request_id, made))
}

/// The split of a command: `by` or the images.
pub(crate) fn split(sensor: String, by: Option<&str>, images: &[String]) -> Result<SensorEdit, EngineError> {
    let by = SplitBy::of(by, images).map_err(EngineError::Refused)?;
    Ok(SensorEdit::Split { sensor, by })
}
