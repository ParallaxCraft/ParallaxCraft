//! "Run pipeline file" (app subplan §3.5 and W7; FV-07): the file opens in a dialog that reads
//! and checks it, lists its steps with their switches and shows the estimate of the run; OK runs
//! it on the one path of `pipeline.run`, as the CLI and MCP do. With the file's own switches the
//! request names the file; with others it carries the file's text with those switches set
//! ([`set_switches`]), which the engine reads and checks as it does the file. What the engine
//! refuses shows the registry's reason, in the estimate before OK and in the log after it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use egui::Ui;
use parallaxcraft_client::WorkflowSource;
use parallaxcraft_pipeline::text::decode_text;
use parallaxcraft_pipeline::workflow::{StepSwitch, parse_json, parse_toml, set_switches, step_switches};

use crate::dialog::{Preflight, show_preflight};
use crate::tr::Tr;

/// The open "Run pipeline file" dialog.
#[derive(Clone, Debug)]
pub struct PipelineDialog {
    /// The file, absolute.
    pub path: PathBuf,
    /// The file is the JSON form (its name ends in `.json`).
    json: bool,
    /// The text of the file, or why it could not be read.
    text: Result<String, String>,
    /// The steps with the switches the file gives them, in file order.
    pub steps: Vec<StepSwitch>,
    /// The switches as the user set them, one per step.
    pub switches: Vec<bool>,
    /// Why the file with these switches is refused, when it is.
    pub invalid: Option<String>,
    /// The project the run makes or opens: the window opens it when the run starts.
    pub project: Option<PathBuf>,
    /// The estimate of the run with these switches; None while it is asked.
    pub preflight: Option<Preflight>,
    /// The switches the estimate was asked for; other switches ask again.
    pub estimated: Option<Vec<bool>>,
}

impl PipelineDialog {
    /// Reads and checks the file (a relative path is made absolute, as the CLI does).
    pub fn open(file: &Path) -> Self {
        let path = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
        let json = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let text = std::fs::read(&path)
            .and_then(|bytes| decode_text(&bytes))
            .map_err(|e| format!("{}: {e}", path.display()));
        let steps = match &text {
            Ok(t) => step_switches(t, json).unwrap_or_default(),
            Err(_) => Vec::new(),
        };
        let switches = steps.iter().map(|s| s.enabled).collect();
        let mut dialog = Self {
            path,
            json,
            text,
            steps,
            switches,
            invalid: None,
            project: None,
            preflight: None,
            estimated: None,
        };
        dialog.check();
        dialog
    }

    /// The folder its relative paths are relative to.
    fn base(&self) -> PathBuf {
        self.path.parent().map(Path::to_path_buf).unwrap_or_default()
    }

    /// The switches that differ from the file's, by step id.
    fn changed(&self) -> BTreeMap<String, bool> {
        self.steps
            .iter()
            .zip(&self.switches)
            .filter(|(s, on)| s.enabled != **on)
            .map(|(s, on)| (s.id.clone(), *on))
            .collect()
    }

    /// The workflow of the request: the file itself with its own switches, else its text with
    /// the switches set.
    pub fn source(&self) -> Result<WorkflowSource, String> {
        let changed = self.changed();
        if changed.is_empty() {
            return Ok(WorkflowSource::File { path: self.path.clone() });
        }
        let text = self.text.as_ref().map_err(Clone::clone)?;
        let text = set_switches(text, self.json, &changed).map_err(|e| e.to_string())?;
        let base = self.base();
        Ok(if self.json { WorkflowSource::Json { text, base } } else { WorkflowSource::Toml { text, base } })
    }

    /// Checks the file with the switches as they are now: why it is refused, and its project.
    fn check(&mut self) {
        let checked = self.source().and_then(|source| {
            let (text, base) = match source {
                WorkflowSource::File { .. } => (self.text.clone()?, self.base()),
                WorkflowSource::Toml { text, base } | WorkflowSource::Json { text, base } => (text, base),
            };
            let parsed = if self.json { parse_json(&text, &base) } else { parse_toml(&text, &base) };
            parsed.map_err(|e| e.to_string())
        });
        match checked {
            Ok(workflow) => {
                self.invalid = None;
                self.project = Some(workflow.project.path);
            }
            Err(why) => {
                self.invalid = Some(why);
                self.project = None;
            }
        }
    }

    /// Sets the switch of the step at `index` and checks the file again.
    pub fn set_switch(&mut self, index: usize, on: bool) {
        if let Some(switch) = self.switches.get_mut(index) {
            *switch = on;
            self.check();
        }
    }

    /// Whether the estimate shown is not for the switches of now.
    pub fn estimate_stale(&self) -> bool {
        self.estimated.as_ref() != Some(&self.switches)
    }

    /// Why OK cannot run, if it cannot: the file is refused, or the estimate says the start
    /// would be. OK never waits for the estimate.
    pub fn blocked(&self) -> Option<String> {
        self.invalid.clone().or_else(|| self.preflight.as_ref().and_then(Preflight::refusal))
    }

    /// The dialog body: the file, its steps with their switches, why it is refused, and the
    /// estimate.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        ui.label(format!("{} {}", tr.t("File:"), self.path.display()));
        if let Some(project) = &self.project {
            ui.label(format!("{} {}", tr.t("Project:"), project.display()));
        }
        if !self.steps.is_empty() {
            ui.label(egui::RichText::new(tr.t("Steps")).strong());
            let mut edited = None;
            ui.group(|ui| {
                for (index, (step, on)) in self.steps.iter().zip(&self.switches).enumerate() {
                    let mut now = *on;
                    if ui.checkbox(&mut now, format!("{} ({})", step.id, step.kind)).changed() {
                        edited = Some((index, now));
                    }
                }
            });
            if let Some((index, on)) = edited {
                self.set_switch(index, on);
            }
        }
        if let Some(why) = &self.invalid {
            ui.colored_label(ui.visuals().error_fg_color, why);
        }
        show_preflight(ui, tr, self.preflight.as_ref());
    }
}
