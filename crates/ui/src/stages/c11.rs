//! The GUI entry of C11, the point export (app subplan §2.7, §3.5, §6.5 "Dialogs for steps",
//! §6.6, §6.9).
//!
//! Its inputs are the dense cloud, a destination folder and the replace choice, which are not
//! typed step parameters but the output of the step. So it does not use the shared dialog host:
//! it adds a Process menu item and its own dialog, as C7 does. The dialog also shows the step
//! parameters of the schema (`parallaxcraft_pipeline::info::C11`): the format, the PLY encoding
//! (disabled for text, with the reason), the normals, colours and confidence switches, the
//! shift, and the source: the dense cloud or the tie points (of the orientation that the model
//! frame belongs to; no cloud is named then, and normals and confidence have no effect, with
//! the reason). The dialog names the cloud (a choice among the dense
//! clouds of the project, the current one first), asks for the destination folder (an absolute
//! path; the engine makes it, and refuses one that exists unless "Replace" is chosen) and shows
//! the saved confidence threshold, which the export applies. The threshold is shown here, not
//! set: C7's dialog sets it. The run is the registered command `points.export` with every value
//! explicit; the job runs in the Jobs pane, and its result names the files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use egui::Ui;
use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{C11, POINT_SOURCE, ParamKind, TIE_POINTS_SOURCE};

use super::StageUi;
use crate::tr::Tr;

/// The names of the files of the export folder (the stage's `PLY_NAME` and `SIDE_NAME`; the
/// stage module is not in the wasm build of this crate).
const PLY_NAME: &str = "points.ply";
const TEXT_NAME: &str = "points.txt";
const SIDE_NAME: &str = "points.json";

/// The entries of this stage: none; the export has its own dialog ([`ExportDialog`]), opened by
/// the Process menu item of the shell.
pub static ENTRIES: &[StageUi] = &[];

/// The command of the Process menu item and the label it shows.
pub const COMMAND: &str = "points.export";
pub const LABEL: &str = "Export points…";

/// What the export dialog shows and what the user chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportDialog {
    /// The dense clouds to choose from: product header and scope; the current ones first.
    pub clouds: Vec<(String, String)>,
    /// The chosen cloud, an index of `clouds`.
    pub chosen: usize,
    /// The destination folder as typed.
    pub destination: String,
    pub replace: bool,
    /// The saved threshold, once the engine has answered; none is "not known".
    pub threshold: Option<u8>,
    /// The saved maximum, when there is one.
    pub threshold_max: Option<u8>,
    /// Why the engine refused the threshold query, if it did.
    pub refusal: Option<String>,
    /// The step parameters as shown, by key: every parameter of C11, its default at first.
    pub values: BTreeMap<String, String>,
}

impl ExportDialog {
    /// A dialog on the dense clouds of the products list, the current ones first.
    pub fn new(products: &[ProductRow]) -> Self {
        let mut rows: Vec<&ProductRow> = products.iter().filter(|p| p.kind == "dense_cloud").collect();
        rows.sort_by_key(|p| !p.current);
        let clouds = rows.into_iter().map(|p| (p.header.clone(), p.scope.clone())).collect();
        Self {
            clouds,
            chosen: 0,
            destination: String::new(),
            replace: false,
            threshold: None,
            threshold_max: None,
            refusal: None,
            values: C11.params.iter().map(|p| (p.key.to_string(), p.default.to_string())).collect(),
        }
    }

    fn value(&self, key: &str) -> &str {
        self.values.get(key).map_or("", String::as_str)
    }

    /// Whether the export reads the tie points (no cloud is chosen then).
    pub fn tie_points(&self) -> bool {
        self.value(POINT_SOURCE) == TIE_POINTS_SOURCE
    }

    /// The parameters that have no effect with the others, with the reason.
    pub fn inert(&self) -> Vec<(&'static str, &'static str)> {
        let mut out = Vec::new();
        if self.value("format") != "ply" {
            out.push(("ply_encoding", "only for the ply format"));
        }
        if self.tie_points() {
            out.push(("normals", "tie points have no normals"));
            out.push(("confidence", "tie points have no confidence"));
        }
        out
    }

    /// The step parameters that the run sends: every value, defaults included, but not one that
    /// has no effect; each checked by its spec.
    pub fn params(&self) -> Result<BTreeMap<String, String>, String> {
        let inert = self.inert();
        let mut out = BTreeMap::new();
        for spec in C11.params.iter().filter(|p| !inert.iter().any(|(k, _)| *k == p.key)) {
            out.insert(spec.key.to_string(), spec.check(self.value(spec.key).trim())?);
        }
        Ok(out)
    }

    /// The header of the chosen cloud; none for the tie points.
    pub fn cloud(&self) -> Option<&str> {
        if self.tie_points() {
            return None;
        }
        self.clouds.get(self.chosen).map(|(h, _)| h.as_str())
    }

    /// The destination as a path: an absolute folder, or why not.
    pub fn destination_path(&self) -> Result<PathBuf, String> {
        let text = self.destination.trim();
        if text.is_empty() {
            return Err("Name the folder the files go to.".into());
        }
        let path = Path::new(text);
        if !path.is_absolute() {
            return Err("The folder must be an absolute path.".into());
        }
        Ok(path.to_path_buf())
    }

    /// Why the run cannot start yet, if it cannot.
    pub fn blocked(&self) -> Option<String> {
        if self.cloud().is_none() && !self.tie_points() {
            return Some("The project has no dense cloud yet.".into());
        }
        self.destination_path().err().or_else(|| self.params().err())
    }

    /// The command with every value explicit (the cloud is named, never left to "the current
    /// one"), or why it cannot run.
    pub fn command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        if let Some(reason) = self.blocked() {
            return Err(reason);
        }
        let mut params = self.params()?;
        let mut take = |key: &str| params.remove(key);
        Ok(Command::PointsExport {
            project: project.to_path_buf(),
            cloud: self.cloud().map(str::to_owned),
            output: self.destination_path()?,
            replace: self.replace,
            format: take("format"),
            ply_encoding: take("ply_encoding"),
            normals: take("normals"),
            colours: take("colours"),
            confidence: take("confidence"),
            shift: take("shift"),
            source: take(POINT_SOURCE),
            request_id,
        })
    }

    /// The files an export of `format` (`ply` when not given) to the destination writes.
    pub fn files(destination: &Path, format: Option<&str>) -> Vec<PathBuf> {
        let points = if format == Some("text") { TEXT_NAME } else { PLY_NAME };
        vec![destination.join(points), destination.join(SIDE_NAME)]
    }

    /// The line of the saved threshold.
    pub fn threshold_text(&self, tr: &Tr) -> String {
        let value = self.threshold.map_or_else(|| tr.t("not known").to_string(), |t| t.to_string());
        match self.threshold_max {
            Some(max) => format!("{} {value} {} {max}", tr.t("Saved confidence threshold:"), tr.t("to")),
            None => format!("{} {value}", tr.t("Saved confidence threshold:")),
        }
    }

    /// Shows the dialog body; the window's footer has Export and Cancel.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        let tie_points = self.tie_points();
        ui.add_enabled_ui(!tie_points, |ui| {
            ui.horizontal(|ui| {
                let name = tr.t("Dense cloud");
                let caption = ui.label(name);
                let shown = match self.clouds.get(self.chosen) {
                    Some((h, scope)) => format!("{scope} {}", h.get(..12).unwrap_or(h)),
                    None => tr.t("none yet").to_string(),
                };
                let combo =
                    egui::ComboBox::from_id_salt("pxc-export-cloud").selected_text(shown).show_ui(ui, |ui| {
                        for (i, (h, scope)) in self.clouds.iter().enumerate() {
                            let text = format!("{scope} {}", h.get(..12).unwrap_or(h));
                            ui.selectable_value(&mut self.chosen, i, text);
                        }
                    });
                crate::panes::name_field(combo.response, &caption, name);
            })
        });
        let name = tr.t("Folder for the files (absolute path)");
        ui.label(name);
        let request = crate::paths::export_request(tr.t("Export points"), "points");
        crate::paths::path_field(ui, name, &mut self.destination, request);
        ui.checkbox(&mut self.replace, tr.t("Replace the folder if it exists"));
        let inert = self.inert();
        for spec in C11.params {
            let reason = inert.iter().find(|(k, _)| *k == spec.key).map(|(_, r)| *r);
            let mut text = self.value(spec.key).to_string();
            ui.add_enabled_ui(reason.is_none(), |ui| {
                ui.horizontal(|ui| {
                    let name = tr.t(spec.key);
                    let caption = ui.label(name);
                    let field = match spec.kind {
                        ParamKind::Choice(words) => {
                            egui::ComboBox::from_id_salt(("pxc-export-points", spec.key))
                                .selected_text(text.clone())
                                .show_ui(ui, |ui| {
                                    for w in words {
                                        ui.selectable_value(&mut text, (*w).to_string(), *w);
                                    }
                                })
                                .response
                        }
                        _ => ui.text_edit_singleline(&mut text),
                    };
                    crate::panes::name_field(field, &caption, name);
                });
            });
            if let Some(reason) = reason {
                ui.label(format!("{} {}", tr.t("No effect:"), tr.t(reason)));
            } else if let Err(e) = spec.check(text.trim()) {
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            self.values.insert(spec.key.to_string(), text);
        }
        if let Err(reason) = self.destination_path()
            && !self.destination.trim().is_empty()
        {
            ui.colored_label(ui.visuals().error_fg_color, tr.t(&reason));
        }
        if tie_points {
            ui.label(tr.t("Tie points are not filtered by the saved confidence threshold."));
        } else {
            ui.label(self.threshold_text(tr));
        }
        ui.label(tr.t("Points below the saved threshold (or above the saved maximum) are not written. The cloud is not changed. \
             The files are points.ply (or points.txt for text) and points.json (the frame, the \
             shift, the transform and the columns). Normals, colours and confidence are written \
             when the cloud has them; the shift (x,y,z) is subtracted from every coordinate."));
        if let Some(reason) = &self.refusal {
            ui.colored_label(ui.visuals().error_fg_color, reason.as_str());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cloud(header: &str, current: bool) -> ProductRow {
        ProductRow {
            header: header.into(),
            kind: "dense_cloud".into(),
            scope: "component:1".into(),
            current,
            out_of_date: None,
            job: "1".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// The run names its cloud and its folder explicitly: a relative or empty folder and a
    /// project with no dense cloud send nothing, and the current cloud is the first choice.
    #[test]
    fn the_export_command_is_explicit_and_refuses_what_the_engine_would() {
        let mut d = ExportDialog::new(&[cloud("old", false), cloud("new", true)]);
        assert_eq!(d.cloud(), Some("new"), "the current cloud first");
        let project = Path::new("/p/p");
        assert!(d.command(project, "r".into()).is_err(), "no folder");
        d.destination = "out/pts".into();
        assert!(d.command(project, "r".into()).is_err(), "a relative folder");
        let out = std::path::absolute("/data/out").unwrap();
        d.destination = format!(" {} ", out.display());
        d.replace = true;
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::PointsExport { cloud: Some(c), output, replace: true, .. })
                if c == "new" && *output == out),
            "{cmd:?}"
        );
        assert!(ExportDialog::new(&[]).command(project, "r".into()).is_err(), "no dense cloud");

        // The settings: every value sent, defaults included; the PLY encoding not for text; a
        // shift that is not three numbers blocks the run with its reason.
        let sent = |d: &ExportDialog| match d.command(project, "r".into()) {
            Ok(Command::PointsExport {
                format, ply_encoding, normals, colours, confidence, shift, ..
            }) => Ok([format, ply_encoding, normals, colours, confidence, shift]),
            other => Err(format!("{other:?}")),
        };
        let all = |v: [&str; 6]| Ok(v.map(|w| (!w.is_empty()).then(|| w.to_string())));
        assert_eq!(sent(&d), all(["ply", "binary", "on", "on", "on", "0,0,0"]));
        d.values.insert("format".into(), "text".into());
        d.values.insert("normals".into(), "off".into());
        d.values.insert("shift".into(), "-1000, 2.5,0".into());
        assert_eq!(sent(&d), all(["text", "", "off", "on", "on", "-1000,2.5,0"]));
        // The tie points: no cloud named (none is needed), no normals or confidence sent.
        let mut t = ExportDialog::new(&[]);
        t.destination = out.display().to_string();
        t.values.insert(POINT_SOURCE.into(), TIE_POINTS_SOURCE.into());
        let cmd = t.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::PointsExport { cloud: None, normals: None, confidence: None, source: Some(s), .. })
                if s == TIE_POINTS_SOURCE),
            "{cmd:?}"
        );
        assert_eq!(ExportDialog::files(Path::new("/o"), Some("text"))[0], Path::new("/o/points.txt"));
        d.values.insert("shift".into(), "1,2".into());
        assert!(d.blocked().is_some_and(|r| r.contains("shift")), "{:?}", d.blocked());
    }
}
