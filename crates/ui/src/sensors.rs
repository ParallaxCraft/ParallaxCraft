//! The sensors dialog (app subplan §6.5 "Sensors dialog", §2.5 W5 step 1, §2.1 W1 step 2;
//! plans/fv/sparse.md §5.1, LC-023): Tools, "Sensors…", and "Edit sensors…" in the Sensors part
//! of the Images pane.
//!
//! It shows the sensors of the current image inventory (`images.sensors`) and edits them with
//! the commands of the CLI and MCP: the user setup of a sensor (`sensors.set`: the camera model,
//! and per term a start value and its state, free or fixed, with the source of each value; the
//! focal length and pixel size in millimetres; a lens preset), a split by folder or a key field
//! or of named images (`sensors.split`), a merge into the sensor shown (`sensors.merge`), and the
//! images assigned to it (`sensors.assign`). Each action is a setup edit: a recorded revision
//! that marks the image inventory and the orientation out of date; the next ingest applies it.
//! A model the user set is never replaced: the setup is sent whole, with every value the dialog
//! shows (no value is taken from a remembered form).

use std::collections::BTreeSet;
use std::path::Path;

use egui::Ui;
use parallaxcraft_client::{Command, SensorRow};
use parallaxcraft_types::SPLIT_KEY_FIELDS as KEY_FIELDS;

use crate::tr::Tr;

/// The part of the dialog shown for the selected sensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SensorPart {
    /// The camera model, start values and term states.
    #[default]
    Setup,
    Split,
    Merge,
    Assign,
}

impl SensorPart {
    pub const ALL: [SensorPart; 4] =
        [SensorPart::Setup, SensorPart::Split, SensorPart::Merge, SensorPart::Assign];

    pub fn title(self) -> &'static str {
        match self {
            SensorPart::Setup => "Calibration",
            SensorPart::Split => "Split",
            SensorPart::Merge => "Merge",
            SensorPart::Assign => "Assign images",
        }
    }
}

/// What the user sets for one term: its state (`default`: the saved rules decide; `free`;
/// `fixed`) and a start value (empty: none given).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TermEdit {
    pub term: String,
    pub state: String,
    pub value: String,
}

/// The states a term can be given in the dialog.
pub const TERM_STATES: [&str; 3] = ["default", "free", "fixed"];

/// The split rules: by folder, by a key field, or the images named.
pub const BY_IMAGES: &str = "images";

/// The open sensors dialog.
#[derive(Clone, Debug, Default)]
pub struct SensorsDialog {
    /// The label of the sensor shown.
    pub sensor: Option<String>,
    pub part: SensorPart,
    /// The camera model of the setup (`frame` or `fisheye`).
    pub model: String,
    pub terms: Vec<TermEdit>,
    pub focal_mm: String,
    pub pixel_mm: String,
    pub lens_preset: String,
    pub lens_fov: String,
    /// The split rule: `folder`, a key field, or [`BY_IMAGES`].
    pub split_by: String,
    /// Image labels, one per line or separated by commas (a split of named images, an assign).
    pub images: String,
    /// The sensors to merge into the one shown, by label.
    pub merge: BTreeSet<String>,
}

/// A number of the form as text (`1.5`), or none when the value is not set.
fn number_text(v: Option<f64>) -> String {
    v.map(|v| v.to_string()).unwrap_or_default()
}

/// The image labels of a text: separated by commas or line breaks, trimmed, empty ones dropped.
pub fn labels(text: &str) -> Vec<String> {
    text.split([',', '\n']).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

impl SensorsDialog {
    /// The dialog on a sensor (the first not merged into another when `label` is none), its
    /// form filled from the user setup the engine saved for it.
    pub fn new(sensors: &[SensorRow], label: Option<&str>) -> Self {
        let mut d = Self { split_by: "folder".into(), ..Self::default() };
        let row = label
            .and_then(|l| sensors.iter().find(|s| s.label == l))
            .or_else(|| sensors.iter().find(|s| s.merged_into.is_none()))
            .or(sensors.first());
        if let Some(row) = row {
            d.select(row);
        }
        d
    }

    /// Shows a sensor: the form takes its saved user setup.
    pub fn select(&mut self, row: &SensorRow) {
        self.sensor = Some(row.label.clone());
        self.model = row.setup.model.clone().unwrap_or_else(|| row.model.clone());
        if self.model.is_empty() {
            self.model = "frame".into();
        }
        self.terms = row
            .terms
            .iter()
            .map(|t| TermEdit {
                term: t.term.clone(),
                state: t.user_state.clone().unwrap_or_else(|| "default".into()),
                value: number_text(t.user_value),
            })
            .collect();
        self.focal_mm = number_text(row.setup.focal_mm);
        self.pixel_mm = row
            .setup
            .pixel_mm
            .map(|[x, y]| if x == y { x.to_string() } else { format!("{x},{y}") })
            .unwrap_or_default();
        self.lens_preset = row.setup.lens_preset.clone().unwrap_or_default();
        self.lens_fov = number_text(row.setup.lens_fov);
        self.merge.clear();
    }

    fn row<'a>(&self, sensors: &'a [SensorRow]) -> Option<&'a SensorRow> {
        let label = self.sensor.as_deref()?;
        sensors.iter().find(|s| s.label == label)
    }

    /// `sensors.set` with the whole setup of the form: it starts from none (`clear`), so the
    /// saved setup becomes exactly what the dialog shows. Refused with the reason of a value
    /// that is not a number.
    pub fn set_command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        let sensor = self.sensor.clone().ok_or("No sensor is chosen.")?;
        let number = |name: &str, text: &str| -> Result<Option<String>, String> {
            let text = text.trim();
            if text.is_empty() {
                return Ok(None);
            }
            match text.parse::<f64>() {
                Ok(v) if v.is_finite() => Ok(Some(text.to_string())),
                _ => Err(format!("{name}: {text:?} is not a number")),
            }
        };
        let mut values = Vec::new();
        let (mut fixed, mut free) = (Vec::new(), Vec::new());
        for t in &self.terms {
            if let Some(v) = number(&t.term, &t.value)? {
                values.push(format!("{}={v}", t.term));
            }
            match t.state.as_str() {
                "fixed" => fixed.push(t.term.clone()),
                "free" => free.push(t.term.clone()),
                _ => {}
            }
        }
        let pixel_mm = {
            let parts: Vec<&str> =
                self.pixel_mm.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
            for p in &parts {
                number("pixel size", p)?;
            }
            (!parts.is_empty()).then(|| parts.join(","))
        };
        let lens_preset = Some(self.lens_preset.trim().to_string()).filter(|s| !s.is_empty());
        let lens_fov = number("field of view", &self.lens_fov)?;
        if lens_preset.is_some() != lens_fov.is_some() {
            return Err("A lens preset needs both its name and its field of view.".into());
        }
        Ok(Command::SensorsSet {
            project: project.to_path_buf(),
            sensor,
            clear: true,
            model: Some(self.model.clone()),
            values,
            fixed,
            free,
            focal_mm: number("focal length", &self.focal_mm)?,
            pixel_mm,
            lens_preset,
            lens_fov,
            request_id,
        })
    }

    /// `sensors.split` of the sensor shown: by folder or a key field, or the images named.
    pub fn split_command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        let sensor = self.sensor.clone().ok_or("No sensor is chosen.")?;
        let (by, images) = if self.split_by == BY_IMAGES {
            let images = labels(&self.images);
            if images.is_empty() {
                return Err("Name the images that go to the new sensor.".into());
            }
            (None, images)
        } else {
            (Some(self.split_by.clone()), Vec::new())
        };
        Ok(Command::SensorsSplit { project: project.to_path_buf(), sensor, by, images, request_id })
    }

    /// Why the chosen sensors cannot merge into the one shown: another camera model or another
    /// image size (the engine refuses them for the same reasons).
    pub fn merge_refusal(&self, sensors: &[SensorRow]) -> Option<String> {
        let into = self.row(sensors)?;
        if self.merge.is_empty() {
            return Some("Choose the sensors to merge into this one.".into());
        }
        for label in &self.merge {
            let Some(other) = sensors.iter().find(|s| &s.label == label) else {
                return Some(format!("{label}: no such sensor"));
            };
            if other.model != into.model {
                return Some(format!(
                    "{label} has the camera model {}, {} has {}: sensors of two models do not merge.",
                    other.model, into.label, into.model
                ));
            }
            if (other.width, other.height) != (into.width, into.height) {
                return Some(format!(
                    "{label} has images of {} × {}, {} of {} × {}: sensors of two image sizes do not merge.",
                    other.width, other.height, into.label, into.width, into.height
                ));
            }
        }
        None
    }

    /// `sensors.merge` of the chosen sensors into the one shown, or why not.
    pub fn merge_command(
        &self,
        project: &Path,
        sensors: &[SensorRow],
        request_id: String,
    ) -> Result<Command, String> {
        if let Some(why) = self.merge_refusal(sensors) {
            return Err(why);
        }
        let into = self.sensor.clone().ok_or("No sensor is chosen.")?;
        Ok(Command::SensorsMerge {
            project: project.to_path_buf(),
            sensors: self.merge.iter().cloned().collect(),
            into,
            request_id,
        })
    }

    /// `sensors.assign` of the images named to the sensor shown.
    pub fn assign_command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        let sensor = self.sensor.clone().ok_or("No sensor is chosen.")?;
        let images = labels(&self.images);
        if images.is_empty() {
            return Err("Name the images to assign to this sensor.".into());
        }
        Ok(Command::SensorsAssign { project: project.to_path_buf(), images, sensor, request_id })
    }

    /// The command of the part shown, or why it cannot run.
    pub fn command(
        &self,
        project: &Path,
        sensors: &[SensorRow],
        request_id: String,
    ) -> Result<Command, String> {
        match self.part {
            SensorPart::Setup => self.set_command(project, request_id),
            SensorPart::Split => self.split_command(project, request_id),
            SensorPart::Merge => self.merge_command(project, sensors, request_id),
            SensorPart::Assign => self.assign_command(project, request_id),
        }
    }

    /// The label of the action button of the part shown.
    pub fn action(&self) -> &'static str {
        match self.part {
            SensorPart::Setup => "Save the calibration setup",
            SensorPart::Split => "Split",
            SensorPart::Merge => "Merge",
            SensorPart::Assign => "Assign",
        }
    }

    /// Shows the dialog body: the sensor list, then the part chosen for the sensor shown.
    /// Returns true when the action button was pressed.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr, sensors: &[SensorRow], blocked: Option<&str>) -> bool {
        ui.label(tr.t(
            "Each change is saved in the project and marks the image inventory and the orientation out of \
             date; the next ingest applies it.",
        ));
        let mut chosen = None;
        egui::Grid::new("pxc-sensors-list").striped(true).show(ui, |ui| {
            for h in ["Sensor", "Images", "Size", "Camera model", "Start"] {
                ui.label(egui::RichText::new(tr.t(h)).strong());
            }
            ui.end_row();
            for s in sensors {
                let shown = self.sensor.as_deref() == Some(s.label.as_str());
                if ui.selectable_label(shown, &s.label).clicked() {
                    chosen = Some(s.clone());
                }
                match &s.merged_into {
                    Some(into) => ui.label(format!("{} {into}", tr.t("merged into"))),
                    None => ui.label(s.images.to_string()),
                };
                ui.label(format!("{} × {}", s.width, s.height));
                ui.label(&s.model);
                ui.label(&s.start_source);
                ui.end_row();
            }
        });
        if let Some(row) = chosen {
            self.select(&row);
        }
        let Some(row) = self.row(sensors).cloned() else {
            ui.label(tr.t("The inventory has no sensors: ingest the photos first."));
            return false;
        };
        ui.separator();
        ui.horizontal(|ui| {
            for part in SensorPart::ALL {
                if ui.selectable_label(self.part == part, tr.t(part.title())).clicked() {
                    self.part = part;
                }
            }
        });
        match self.part {
            SensorPart::Setup => self.setup_part(ui, tr, &row),
            SensorPart::Split => self.split_part(ui, tr),
            SensorPart::Merge => self.merge_part(ui, tr, sensors, &row),
            SensorPart::Assign => self.assign_part(ui, tr),
        }
        if let Some(reason) = blocked {
            ui.colored_label(ui.visuals().error_fg_color, tr.t(reason));
        }
        let button = ui.add_enabled(blocked.is_none(), egui::Button::new(tr.t(self.action())));
        button.clicked()
    }

    fn setup_part(&mut self, ui: &mut Ui, tr: &Tr, row: &SensorRow) {
        ui.horizontal(|ui| {
            let name = tr.t("Camera model");
            let label = ui.label(name);
            let combo = egui::ComboBox::from_id_salt("pxc-sensor-model")
                .selected_text(self.model.clone())
                .show_ui(ui, |ui| {
                    for m in ["frame", "fisheye"] {
                        ui.selectable_value(&mut self.model, m.to_string(), m);
                    }
                })
                .response;
            crate::panes::name_field(combo, &label, name);
        });
        if row.setup.model.is_some() {
            ui.label(tr.t("The camera model was set by the user; no rule replaces it."));
        }
        ui.label(tr.t(
            "Per term: the start value of the last ingest with its state and source; a value given here is \
             the start of the term (free from it unless fixed); fixed keeps the value exactly.",
        ));
        egui::Grid::new("pxc-sensor-terms").striped(true).show(ui, |ui| {
            for h in ["Term", "Start value", "State", "Source", "Value given", "Set state"] {
                ui.label(egui::RichText::new(tr.t(h)).strong());
            }
            ui.end_row();
            for edit in &mut self.terms {
                let Some(t) = row.terms.iter().find(|t| t.term == edit.term) else { continue };
                ui.label(&t.term);
                ui.label(format!("{:.6}", t.value));
                ui.label(tr.t(&t.state.replace('_', " ")));
                ui.label(tr.t(&t.source));
                let name = format!("{} {}", tr.t("Value given for"), t.term);
                ui.add(egui::TextEdit::singleline(&mut edit.value).desired_width(90.0)).accessible_name(name);
                let name = format!("{} {}", tr.t("State of"), t.term);
                egui::ComboBox::from_id_salt(("pxc-sensor-term-state", t.term.as_str()))
                    .selected_text(tr.t(&edit.state))
                    .show_ui(ui, |ui| {
                        for s in TERM_STATES {
                            ui.selectable_value(&mut edit.state, s.to_string(), tr.t(s));
                        }
                    })
                    .response
                    .accessible_name(name);
                ui.end_row();
            }
        });
        for (caption, text) in [
            ("Focal length (mm)", &mut self.focal_mm),
            ("Pixel size (mm, x,y or one value)", &mut self.pixel_mm),
            ("Lens preset", &mut self.lens_preset),
            ("Lens field of view (degrees, diagonal)", &mut self.lens_fov),
        ] {
            ui.horizontal(|ui| {
                let name = tr.t(caption);
                let label = ui.label(name);
                let field = ui.text_edit_singleline(text);
                crate::panes::name_field(field, &label, name);
            });
        }
    }

    fn split_part(&mut self, ui: &mut Ui, tr: &Tr) {
        ui.label(tr.t(
            "Split by the folder of the photos, by a key field (the values that differ go to new sensors), \
             or move the images named to a new sensor. New sensors start with this sensor's setup.",
        ));
        ui.horizontal(|ui| {
            let name = tr.t("Split by");
            let label = ui.label(name);
            let combo = egui::ComboBox::from_id_salt("pxc-sensor-split")
                .selected_text(self.split_by.replace('_', " "))
                .show_ui(ui, |ui| {
                    for by in std::iter::once("folder").chain(KEY_FIELDS.iter().copied()).chain([BY_IMAGES]) {
                        ui.selectable_value(&mut self.split_by, by.to_string(), by.replace('_', " "));
                    }
                })
                .response;
            crate::panes::name_field(combo, &label, name);
        });
        if self.split_by == BY_IMAGES {
            self.images_field(ui, tr);
        }
    }

    fn merge_part(&mut self, ui: &mut Ui, tr: &Tr, sensors: &[SensorRow], row: &SensorRow) {
        ui.label(format!("{} {}", tr.t("Merge into"), row.label));
        for s in sensors.iter().filter(|s| s.label != row.label && s.merged_into.is_none()) {
            let mut on = self.merge.contains(&s.label);
            if ui.checkbox(&mut on, &s.label).changed() {
                if on {
                    self.merge.insert(s.label.clone());
                } else {
                    self.merge.remove(&s.label);
                }
            }
        }
    }

    fn assign_part(&mut self, ui: &mut Ui, tr: &Tr) {
        ui.label(tr.t("Assign the images named to this sensor (same image size and camera model)."));
        self.images_field(ui, tr);
    }

    fn images_field(&mut self, ui: &mut Ui, tr: &Tr) {
        let name = tr.t("Images (labels, separated by commas or lines)");
        let label = ui.label(name);
        let field = ui.text_edit_multiline(&mut self.images);
        crate::panes::name_field(field, &label, name);
    }
}

/// The open mask import dialog (`images.masks`): a folder of mask files, one per photo by a
/// name pattern with `{filename}`.
#[derive(Clone, Debug)]
pub struct MasksDialog {
    pub folder: String,
    pub pattern: String,
}

/// The name pattern of a mask file when the user gives none (the command's default).
pub const DEFAULT_MASK_PATTERN: &str = "{filename}_mask.png";

impl Default for MasksDialog {
    fn default() -> Self {
        Self { folder: String::new(), pattern: DEFAULT_MASK_PATTERN.into() }
    }
}

impl MasksDialog {
    /// Why the import cannot run: no folder, or a pattern without `{filename}`.
    pub fn blocked(&self) -> Option<&'static str> {
        if self.folder.trim().is_empty() {
            return Some("Choose the folder of the masks.");
        }
        if !self.pattern.contains("{filename}") {
            return Some("The name pattern needs {filename}.");
        }
        None
    }

    /// The import with the folder and the pattern explicit.
    pub fn command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        if let Some(why) = self.blocked() {
            return Err(why.into());
        }
        let folder = std::path::absolute(self.folder.trim()).map_err(|e| e.to_string())?;
        Ok(Command::ImagesMasks {
            project: project.to_path_buf(),
            folder: Some(folder),
            pattern: Some(self.pattern.clone()),
            clear: false,
            request_id,
        })
    }

    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        ui.label(tr.t(
            "One mask file per photo, in the stored pixel frame of its photo: a pixel above 128 is valid. \
             {filename} is the file name of the photo without its extension. The next ingest reads them.",
        ));
        let name = tr.t("Mask folder");
        let request = craft_host::PickRequest::folder("masks").title(name);
        crate::paths::path_field(ui, name, &mut self.folder, request);
        ui.horizontal(|ui| {
            let name = tr.t("Name pattern");
            let label = ui.label(name);
            let field = ui.text_edit_singleline(&mut self.pattern);
            crate::panes::name_field(field, &label, name);
        });
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_client::{SensorSetupRow, TermRow};

    use super::*;

    fn sensor(label: &str, model: &str, size: (u32, u32)) -> SensorRow {
        let term = |t: &str, state: &str| TermRow {
            term: t.into(),
            value: 0.0,
            state: state.into(),
            source: "the default".into(),
            user_value: None,
            user_state: None,
        };
        SensorRow {
            id: "1".into(),
            name: "Acme".into(),
            images: 3,
            start_source: "35 mm equivalent (rule 2)".into(),
            f_px: Some(1000.0),
            pixel_mm: None,
            no_focal: None,
            notes: Vec::new(),
            split_by: Vec::new(),
            label: label.into(),
            model: model.into(),
            given: Vec::new(),
            made_from: None,
            merged_into: None,
            circle: None,
            width: size.0,
            height: size.1,
            terms: vec![term("f", "free"), term("k1", "free"), term("b1", "fixed_by_default")],
            setup: SensorSetupRow::default(),
        }
    }

    /// The setup is sent whole from the form: the model, each given value, each state, and the
    /// millimetre values, starting from none; a value the user saved before fills the form.
    #[test]
    fn the_setup_request_carries_every_value_of_the_form() {
        let mut row = sensor("Acme", "frame", (4000, 3000));
        row.terms[1].user_value = Some(-0.1);
        row.setup.focal_mm = Some(4.25);
        let mut d = SensorsDialog::new(&[row], None);
        assert_eq!((d.terms[1].value.as_str(), d.focal_mm.as_str()), ("-0.1", "4.25"));
        d.terms[0].value = "1400".into();
        d.terms[0].state = "fixed".into();
        d.terms[2].state = "free".into();
        d.pixel_mm = "0.0015".into();
        let cmd = d.set_command(Path::new("/p/p.pxc"), "r".into()).unwrap();
        let Command::SensorsSet {
            sensor,
            clear,
            model,
            values,
            fixed,
            free,
            focal_mm,
            pixel_mm,
            lens_preset,
            lens_fov,
            ..
        } = cmd
        else {
            panic!("{cmd:?}")
        };
        assert_eq!((sensor.as_str(), clear, model.as_deref()), ("Acme", true, Some("frame")));
        assert_eq!(values, ["f=1400", "k1=-0.1"]);
        assert_eq!((fixed, free), (vec!["f".to_string()], vec!["b1".to_string()]));
        assert_eq!((focal_mm.as_deref(), pixel_mm.as_deref()), (Some("4.25"), Some("0.0015")));
        assert_eq!((lens_preset, lens_fov), (None, None));
        d.terms[1].value = "x".into();
        assert!(d.set_command(Path::new("/p/p.pxc"), "r".into()).unwrap_err().contains("k1"));
    }

    /// A merge of another camera model or image size is refused with the reason before any
    /// request; a merge of a like sensor sends the chosen sensors into the one shown.
    #[test]
    fn a_merge_of_two_models_or_sizes_is_refused_with_the_reason() {
        let rows = [
            sensor("A", "frame", (4000, 3000)),
            sensor("B", "fisheye", (4000, 3000)),
            sensor("C", "frame", (4000, 3000)),
        ];
        let mut d = SensorsDialog::new(&rows, Some("A"));
        d.part = SensorPart::Merge;
        d.merge.insert("B".into());
        let why = d.command(Path::new("/p"), &rows, "r".into()).unwrap_err();
        assert!(why.contains("fisheye") && why.contains("two models"), "{why}");
        d.merge = ["C".to_string()].into();
        let cmd = d.command(Path::new("/p"), &rows, "r".into()).unwrap();
        assert!(
            matches!(&cmd, Command::SensorsMerge { sensors, into, .. } if sensors == &["C"] && into == "A"),
            "{cmd:?}"
        );
        let rows = [sensor("A", "frame", (4000, 3000)), sensor("D", "frame", (1920, 1080))];
        d.merge = ["D".to_string()].into();
        assert!(d.merge_refusal(&rows).unwrap().contains("image sizes"));
    }

    /// A split by a key field or of named images, an assign of named images, and the mask
    /// import with its folder and pattern explicit.
    #[test]
    fn split_assign_and_masks_send_their_values() {
        let rows = [sensor("A", "frame", (4000, 3000))];
        let mut d = SensorsDialog::new(&rows, None);
        d.split_by = "lens_serial".into();
        let cmd = d.split_command(Path::new("/p"), "r".into()).unwrap();
        assert!(
            matches!(&cmd, Command::SensorsSplit { by: Some(b), images, .. } if b == "lens_serial" && images.is_empty())
        );
        d.split_by = BY_IMAGES.into();
        d.images = "IMG_1, IMG_2\nIMG_3".into();
        let cmd = d.split_command(Path::new("/p"), "r".into()).unwrap();
        assert!(matches!(&cmd, Command::SensorsSplit { by: None, images, .. } if images.len() == 3));
        let cmd = d.assign_command(Path::new("/p"), "r".into()).unwrap();
        assert!(
            matches!(&cmd, Command::SensorsAssign { images, sensor, .. } if images[2] == "IMG_3" && sensor == "A")
        );

        let mut m = MasksDialog::default();
        assert!(m.command(Path::new("/p"), "r".into()).is_err());
        m.folder = "/masks".into();
        let cmd = m.command(Path::new("/p"), "r".into()).unwrap();
        assert!(
            matches!(&cmd, Command::ImagesMasks { folder: Some(f), pattern: Some(p), clear: false, .. } if *f == std::path::absolute("/masks").unwrap() && p == DEFAULT_MASK_PATTERN),
            "{cmd:?}"
        );
        m.pattern = "mask.png".into();
        assert!(m.blocked().is_some());
    }
}
