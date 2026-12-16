//! A sensor edit against the inventory (M1-01; plans/fv/sparse.md §5.1 "Edit sensor groups
//! (first version)"): the commands and the pipeline file make a [`SensorEdit`], and [`apply`]
//! checks it against the current inventory and gives the new [`SensorEdits`] of the block. The
//! index of the next ingest applies them.
//!
//! - **Split** a sensor by folder, by a key field, or by a list of images. The group of the
//!   sensor's first image (by id) stays on it; each other group gets a made sensor, which starts
//!   with the start values and term states of the sensor it was made from (and its user setup),
//!   never an adjusted calibration. A split that leaves one group is refused.
//! - **Merge** sensors into a target: refused for another camera model or another image size.
//!   The target keeps its own start and term states.
//! - **Assign** images to a sensor: refused for another image size or camera model.
//! - **Set** the user setup of a sensor (camera model, start values and term states, pixel
//!   size, lens preset); an empty setup clears it.
//!
//! An edit that changes nothing is reported as such by the caller (the edits are equal).

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_types::sensor::CameraModelKind;
use parallaxcraft_types::{ImageId, SensorEdit, SensorEdits, SplitBy};

use super::inventory::record_key;
use super::{ImageRecord, Inventory, SensorRecord};

/// The key fields that a split can use.
pub const KEY_FIELDS: &[&str] = parallaxcraft_types::SPLIT_KEY_FIELDS;

/// The label of the block's only sensor that images can go to (not merged into another; a
/// sensor that a saved split made counts), for a sensor edit that names none. Refused when the
/// block has several, or none.
pub fn only_sensor(inventory: &Inventory, edits: &SensorEdits) -> Result<String, String> {
    let live: BTreeSet<&str> = (inventory.sensors.iter())
        .filter(|s| s.merged_into.is_none())
        .map(|s| s.sensor.label.as_str())
        .chain(edits.made.keys().map(String::as_str))
        .filter(|l| !edits.merged.contains_key(*l))
        .collect();
    match live.into_iter().collect::<Vec<_>>()[..] {
        [one] => Ok(one.to_string()),
        [] => Err("the inventory has no sensor".into()),
        ref many => Err(format!("the block has {} sensors ({}): name one", many.len(), many.join(", "))),
    }
}

fn sensor<'a>(inventory: &'a Inventory, label: &str) -> Result<&'a SensorRecord, String> {
    inventory
        .sensors
        .iter()
        .find(|s| s.sensor.label == label)
        .ok_or_else(|| format!("the inventory has no sensor {label:?}"))
}

/// The sensor that images go to: not merged into another.
fn live<'a>(inventory: &'a Inventory, edits: &SensorEdits, label: &str) -> Result<&'a SensorRecord, String> {
    let s = sensor(inventory, label)?;
    if edits.merged.contains_key(label) || s.merged_into.is_some() {
        return Err(format!("the sensor {label:?} is merged into another"));
    }
    Ok(s)
}

fn model(edits: &SensorEdits, s: &SensorRecord) -> CameraModelKind {
    edits.setup.get(&s.sensor.label).and_then(|x| x.model).unwrap_or(s.sensor.model)
}

/// Refused when two sensors cannot hold the same images: another image size or camera model.
fn compatible(edits: &SensorEdits, a: &SensorRecord, b: &SensorRecord) -> Result<(), String> {
    let (ka, kb) = (&a.sensor.key, &b.sensor.key);
    if (ka.width, ka.height) != (kb.width, kb.height) {
        return Err(format!(
            "the sensor {:?} has images of {} × {} pixels, {:?} of {} × {}: one calibration cannot hold both",
            a.sensor.label, ka.width, ka.height, b.sensor.label, kb.width, kb.height
        ));
    }
    if model(edits, a) != model(edits, b) {
        return Err(format!(
            "the sensors {:?} and {:?} have other camera models",
            a.sensor.label, b.sensor.label
        ));
    }
    Ok(())
}

/// A label for a made sensor, not taken by a sensor of the inventory or of the edits.
fn free_label(inventory: &Inventory, edits: &SensorEdits, base: &str) -> String {
    let taken: BTreeSet<&str> = inventory
        .sensors
        .iter()
        .map(|s| s.sensor.label.as_str())
        .chain(edits.made.keys().map(String::as_str))
        .collect();
    if !taken.contains(base) {
        return base.to_string();
    }
    (2u64..).map(|n| format!("{base} ~{n}")).find(|c| !taken.contains(c.as_str())).unwrap_or_default()
}

/// The value of a key field of an image, as text.
fn field_value(record: &ImageRecord, field: &str) -> String {
    serde_json::to_value(record_key(record))
        .ok()
        .and_then(|v| v.get(field).cloned())
        .map_or_else(|| "null".into(), |v| v.to_string())
}

/// The folder of an image: its source folder and the folders of its path.
fn folder(record: &ImageRecord) -> String {
    match record.source.path.rsplit_once('/') {
        Some((dir, _)) => format!("{}/{dir}", record.source.root),
        None => record.source.root.clone(),
    }
}

/// The edits after `edit`, checked against `inventory`; an error says why it is refused.
pub fn apply(inventory: &Inventory, edits: &SensorEdits, edit: &SensorEdit) -> Result<SensorEdits, String> {
    let mut out = edits.clone();
    match edit {
        SensorEdit::Split { sensor: label, by } => {
            let s = live(inventory, edits, label)?;
            let members: Vec<&ImageRecord> =
                inventory.images.iter().filter(|i| i.sensor == s.sensor.id).collect();
            let groups: Vec<(String, Vec<&ImageRecord>)> = match by {
                SplitBy::Images(labels) => {
                    let wanted: BTreeSet<&str> = labels.iter().map(String::as_str).collect();
                    for l in &wanted {
                        if !members.iter().any(|i| i.label == *l) {
                            return Err(format!("{l:?} is not an image of the sensor {label:?}"));
                        }
                    }
                    let (picked, rest): (Vec<&ImageRecord>, Vec<&ImageRecord>) =
                        members.iter().partition(|i| wanted.contains(i.label.as_str()));
                    if rest.is_empty() {
                        return Err(format!("the split would move every image of the sensor {label:?}"));
                    }
                    vec![(String::new(), rest), ("part".into(), picked)]
                }
                SplitBy::Folder | SplitBy::Field(_) => {
                    let value = |i: &ImageRecord| match by {
                        SplitBy::Field(f) => field_value(i, f),
                        _ => folder(i),
                    };
                    if let SplitBy::Field(f) = by
                        && !KEY_FIELDS.contains(&f.as_str())
                    {
                        return Err(format!(
                            "unknown key field {f:?}: the fields are {}",
                            KEY_FIELDS.join(", ")
                        ));
                    }
                    let mut by_value: BTreeMap<String, Vec<&ImageRecord>> = BTreeMap::new();
                    for i in &members {
                        by_value.entry(value(i)).or_default().push(i);
                    }
                    // The group of the first image stays; the others in the order of their first id.
                    let mut groups: Vec<(String, Vec<&ImageRecord>)> = by_value.into_iter().collect();
                    groups.sort_by_key(|(_, g)| g.iter().map(|i| i.id).min().unwrap_or(ImageId(u64::MAX)));
                    groups
                }
            };
            if groups.len() < 2 {
                return Err(format!(
                    "the images of the sensor {label:?} do not differ by that: nothing to split"
                ));
            }
            for (value, group) in groups.into_iter().skip(1) {
                let name = match by {
                    SplitBy::Images(_) => format!("{label} / part"),
                    SplitBy::Folder => format!("{label} / {}", value.rsplit('/').next().unwrap_or(&value)),
                    SplitBy::Field(f) => format!("{label} / {f} {value}"),
                };
                let made = free_label(inventory, &out, &name);
                out.made.insert(made.clone(), label.clone());
                if let Some(setup) = edits.setup.get(label) {
                    out.setup.insert(made.clone(), setup.clone());
                }
                for i in group {
                    out.assigned.insert(i.label.clone(), made.clone());
                }
            }
        }
        SensorEdit::Merge { sensors, into } => {
            let target = live(inventory, edits, into)?;
            if sensors.is_empty() {
                return Err("no sensor to merge".into());
            }
            for label in sensors {
                if label == into {
                    return Err(format!("the sensor {label:?} cannot be merged into itself"));
                }
                let s = live(inventory, edits, label)?;
                compatible(edits, s, target)?;
                out.merged.insert(label.clone(), into.clone());
            }
        }
        SensorEdit::Assign { images, sensor: label } => {
            let target = live(inventory, edits, label)?;
            if images.is_empty() {
                return Err("no image to assign".into());
            }
            for image in images {
                let record = inventory
                    .images
                    .iter()
                    .find(|i| i.label == *image)
                    .ok_or_else(|| format!("the inventory has no image {image:?}"))?;
                let (w, h) = (record.content.width, record.content.height);
                if (w, h) != (target.sensor.key.width, target.sensor.key.height) {
                    return Err(format!(
                        "the image {image:?} is {w} × {h} pixels, the sensor {label:?} {} × {}",
                        target.sensor.key.width, target.sensor.key.height
                    ));
                }
                if let Some(now) = inventory.sensor(record.sensor) {
                    compatible(edits, now, target)?;
                }
                // An image assigned back to its automatic sensor has no assignment: one state,
                // one text.
                let key = record_key(record);
                let automatic =
                    inventory.sensors.iter().find(|s| s.made_from.is_none() && s.sensor.key == key);
                if automatic.is_some_and(|s| s.sensor.label == *label) {
                    out.assigned.remove(image);
                } else {
                    out.assigned.insert(image.clone(), label.clone());
                }
            }
        }
        SensorEdit::Set { sensor: label, setup } => {
            live(inventory, edits, label)?;
            setup.check().map_err(|e| format!("sensor {label:?}: {e}"))?;
            if setup.is_empty() {
                out.setup.remove(label);
            } else {
                out.setup.insert(label.clone(), setup.clone());
            }
        }
    }
    out.check()?;
    Ok(out)
}
