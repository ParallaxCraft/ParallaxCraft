//! The dialog host: one dialog for every stage, from its parameter schema (app subplan §6.5
//! "Dialogs for steps", "Settings with no effect").
//!
//! A stage gives only its schema ([`StageUi`]). The host shows a basic part and an "Advanced"
//! part; each setting with no effect in the chosen combination is disabled, and the dialog says
//! why; the run action sends every value explicitly, so the command never takes a default the
//! user did not see. A required parameter (no default, D14.4) starts empty and blocks the run
//! until it is given. A stage that reads one product of a kind ([`StageUi::input`]) shows the
//! input it reads: the one current product of that kind, or a choice when there are several
//! (app subplan §2.1 step 10). The host is a choice of this package (`pxc-oo1`), not a plan rule: the plan
//! asks each stage for its dialog from its schema and names no shared code.
//!
//! The form follows the reference's step dialogs (UI-015, UI-016; `pxc-hw4`): a "General" group
//! and a collapsed "Advanced" group; a control with no effect stays in its place, disabled; the
//! dialog opens with the values last run in this project, marks each value that is not the
//! default and gives it a reset; OK starts the job and the progress window opens.

use std::collections::BTreeMap;
use std::path::Path;

use craft_host::PickRequest;
use egui::Ui;
use parallaxcraft_client::{Command, ProductRow, QueryResult, Status};
use parallaxcraft_commands::estimate::{Amount, EstimateReport, StepPlan, clock};
use parallaxcraft_pipeline::info::{ADVANCED, ParamKind, ParamSpec};

use crate::stages::{StageUi, Values};
use crate::tr::Tr;

/// What a dialog shows before OK (plans/fv/jobs.md §4.12 "Preflight"; app subplan §6.5
/// "Dialogs for steps"): the engine's estimate of the command, or why there is none. The same
/// `estimate` query as the CLI's; the UI makes no estimate of its own.
#[derive(Clone, Debug, PartialEq)]
pub enum Preflight {
    Report(Box<EstimateReport>),
    /// The estimate was refused: the reasons.
    NotKnown(String),
}

/// How a preflight line reads: plain, a warning, or a reason the start is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineKind {
    Plain,
    Warning,
    Refused,
}

impl Preflight {
    /// The answer to an `estimate` query.
    pub fn of(result: &QueryResult) -> Self {
        match (&result.estimate, result.status) {
            (Some(e), Status::Ok) => Self::Report(e.clone()),
            _ => Self::NotKnown(result.reasons.join("; ")),
        }
    }

    /// The lines of the summary: tasks, time, each storage root against its free space, memory
    /// and GPU memory per task class against the node, what is missing, the shortfalls with
    /// what can be done, and the warnings. A value that is not known says so, never 0; a time
    /// is a range, not a promise.
    pub fn lines(&self) -> Vec<(LineKind, String)> {
        let e = match self {
            Self::Report(e) => e,
            Self::NotKnown(why) => return vec![(LineKind::Warning, format!("Estimate not known: {why}"))],
        };
        let count = |a: &Option<Amount>| a.as_ref().map_or("not known".into(), |a| a.text(|v| v.to_string()));
        // Every task runs (the same amount, or not known for the same reason): say it once.
        let (runs, tasks) = (count(&e.runs), count(&e.tasks));
        let runs = if runs == tasks { runs } else { format!("{runs} of {tasks}") };
        let mut lines = vec![(LineKind::Plain, format!("Tasks: {runs} to run, {} reused", e.hits))];
        let time = e.time.as_ref().map_or_else(
            || "not known".to_string(),
            |t| [t.left_text()].into_iter().chain(t.notes()).collect::<Vec<_>>().join("; "),
        );
        lines.push((LineKind::Plain, format!("Time: {time}")));
        for s in &e.storage {
            let more = s.additional_bytes.text(gb);
            let free = s.free_bytes.map_or("free space not known".into(), |f| format!("{} free", gb(f)));
            let tight =
                matches!((s.additional_bytes.bounds(), s.free_bytes), (Some((_, high)), Some(f)) if high > f);
            let note = s.note.as_deref().map(|n| format!(" ({n})")).unwrap_or_default();
            let kind = if tight { LineKind::Warning } else { LineKind::Plain };
            lines.push((kind, format!("Storage {}: {more} more, {free}{note}", s.roots.join(", "))));
        }
        for c in &e.classes {
            let mut line = format!(
                "{}: {} tasks, memory {} of {}",
                c.class,
                c.tasks,
                gb(c.memory_bytes),
                gb(c.node_memory_bytes)
            );
            if c.gpu_memory_bytes > 0 {
                line.push_str(&format!(
                    ", GPU memory {} of {}",
                    gb(c.gpu_memory_bytes),
                    gb(c.node_gpu_memory_bytes)
                ));
            }
            let kind = if c.shortfall { LineKind::Refused } else { LineKind::Plain };
            lines.push((kind, line));
        }
        lines.extend(e.missing.iter().map(|m| (LineKind::Refused, format!("Missing: {m}"))));
        lines.extend(e.shortfalls.iter().map(|s| (LineKind::Refused, format!("Cannot start: {s}"))));
        lines.extend(e.options.iter().map(|o| (LineKind::Plain, format!("You can: {o}"))));
        lines.extend(e.warnings.iter().map(|w| (LineKind::Warning, w.clone())));
        lines
    }

    /// One line per step: reused (and from where), or the tasks it runs with their time, the
    /// bytes they write and where they run.
    pub fn steps(&self) -> Vec<String> {
        let Self::Report(e) = self else { return Vec::new() };
        e.steps
            .iter()
            .map(|s| {
                let why = s.reason.as_deref().map(|r| format!(" ({r})")).unwrap_or_default();
                match s.plan {
                    StepPlan::Reused => format!("{}: reused{why}", s.step),
                    StepPlan::None => format!("{}: nothing to run{why}", s.step),
                    StepPlan::Planned | StepPlan::AfterEarlier => {
                        let on = s.runs_on.as_deref().map(|o| format!(", on {o}")).unwrap_or_default();
                        format!(
                            "{}: {} of {} tasks run, time {}, writes {}{on}{why}",
                            s.step,
                            s.runs.text(|v| v.to_string()),
                            s.tasks.text(|v| v.to_string()),
                            s.time_ms.text(clock),
                            s.written_bytes.text(gb),
                        )
                    }
                }
            })
            .collect()
    }

    /// Why the start is refused, when the estimate knows it will be: OK says so.
    pub fn refusal(&self) -> Option<String> {
        let Self::Report(e) = self else { return None };
        let reasons: Vec<&str> = e.missing.iter().chain(&e.shortfalls).map(String::as_str).collect();
        (!reasons.is_empty()).then(|| format!("cannot start: {}", reasons.join("; ")))
    }
}

/// Bytes for a person, in GB.
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Shows a preflight under a dialog's fields: the summary lines, then the steps folded. None
/// while it is asked: "not known", never 0.
pub fn show_preflight(ui: &mut Ui, tr: &Tr, preflight: Option<&Preflight>) {
    ui.label(egui::RichText::new(tr.t("Estimate")).strong());
    let Some(preflight) = preflight else {
        ui.label(tr.t("not known yet: the estimate is on its way"));
        return;
    };
    ui.group(|ui| {
        for (kind, line) in preflight.lines() {
            match kind {
                LineKind::Plain => ui.label(line),
                LineKind::Warning => ui.colored_label(ui.visuals().warn_fg_color, line),
                LineKind::Refused => ui.colored_label(ui.visuals().error_fg_color, line),
            };
        }
        let steps = preflight.steps();
        if !steps.is_empty() {
            egui::CollapsingHeader::new(tr.t("Steps")).id_salt("pxc-preflight-steps").show(ui, |ui| {
                for line in steps {
                    ui.label(line);
                }
            });
        }
    });
}

/// An open stage dialog.
#[derive(Clone, Debug)]
pub struct Dialog {
    pub entry: &'static StageUi,
    /// The text of each value as the user typed or chose it.
    pub values: Values,
    /// Why a typed value is refused, by key.
    pub errors: BTreeMap<String, String>,
    pub advanced_open: bool,
    /// The chosen input product (its header), when [`StageUi::input`] has several current ones.
    pub input: Option<String>,
    /// The preflight of the job system for [`Dialog::estimated`] (plans/fv/jobs.md §4.12): the
    /// UI makes no estimate of its own. None while it is asked.
    pub estimate: Option<Preflight>,
    /// The values and input that the estimate was asked for; another value asks again.
    pub estimated: Option<(Values, Option<String>)>,
}

/// The key under which the command of a stage gets the header of its input product.
pub const INPUT_KEY: &str = "input";

impl Dialog {
    /// A dialog with the default of every parameter.
    pub fn new(entry: &'static StageUi) -> Self {
        let values = entry.params().map(|p| (p.key.to_string(), p.default.to_string())).collect();
        Self {
            entry,
            values,
            errors: BTreeMap::new(),
            advanced_open: false,
            input: None,
            estimate: None,
            estimated: None,
        }
    }

    /// A dialog with the values last run (UI-016), each checked again by its spec; a key the
    /// schema no longer has is dropped, and a value it now refuses shows its reason.
    pub fn with_values(entry: &'static StageUi, last: Option<&Values>) -> Self {
        let mut dialog = Self::new(entry);
        for (key, value) in last.into_iter().flatten() {
            if entry.param(key).is_some() && dialog.values.get(key) != Some(value) {
                dialog.set(key, value);
            }
        }
        dialog.advanced_open =
            entry.params().any(|p| entry.group_of(p.key) == Some(ADVANCED) && !dialog.is_default(p.key));
        dialog
    }

    /// Whether the value of `key` is its default.
    pub fn is_default(&self, key: &str) -> bool {
        let Some(spec) = self.entry.param(key) else { return true };
        self.values.get(key).is_none_or(|v| v == spec.default)
    }

    /// Sets a value, checked by its spec.
    pub fn set(&mut self, key: &str, text: &str) {
        let Some(spec) = self.entry.param(key) else { return };
        // A parameter whose default is empty (`component`) is optional: empty leaves the choice
        // to the stage.
        let checked =
            if text.is_empty() && spec.default.is_empty() { Ok(String::new()) } else { spec.check(text) };
        match checked {
            Ok(canonical) => {
                self.errors.remove(key);
                self.values.insert(key.into(), canonical);
            }
            Err(reason) => {
                self.errors.insert(key.into(), reason);
                self.values.insert(key.into(), text.into());
            }
        }
    }

    /// The settings with no effect now, with the reason of each.
    pub fn inert(&self) -> Vec<(&'static str, String)> {
        (self.entry.inert)(&self.values)
    }

    /// The command with every value explicit, or the reasons it cannot run.
    pub fn command(
        &self,
        project: &Path,
        products: &[ProductRow],
        request_id: String,
    ) -> Result<Command, Vec<String>> {
        let blocked = self.blocked(products);
        if !blocked.is_empty() {
            return Err(blocked);
        }
        let mut values = self.values.clone();
        if let Ok(Some(input)) = self.chosen_input(products) {
            values.insert(INPUT_KEY.into(), input.header.clone());
        }
        Ok((self.entry.command_of)(project, &values, products, request_id))
    }

    /// Why the run cannot start now: a refused value, a required value not given, or no input
    /// product to read.
    pub fn blocked(&self, products: &[ProductRow]) -> Vec<String> {
        let mut reasons: Vec<String> = self.errors.values().cloned().collect();
        for spec in self.entry.params().filter(|p| p.required()) {
            if self.values.get(spec.key).is_none_or(String::is_empty) {
                reasons.push(format!("{}: required, give a value", spec.key));
            }
        }
        if let Err(reason) = self.chosen_input(products) {
            reasons.push(reason);
        }
        reasons
    }

    /// The current products the stage can read.
    pub fn inputs<'a>(&self, products: &'a [ProductRow]) -> Vec<&'a ProductRow> {
        let Some(kind) = self.entry.input else { return Vec::new() };
        products.iter().filter(|p| p.kind == kind && p.current).collect()
    }

    /// The input product the run reads: the chosen one, or the only current one. None for a
    /// stage with no input kind.
    fn chosen_input<'a>(&self, products: &'a [ProductRow]) -> Result<Option<&'a ProductRow>, String> {
        let Some(kind) = self.entry.input else { return Ok(None) };
        let inputs = self.inputs(products);
        if let Some(chosen) = inputs.iter().find(|p| self.input.as_deref() == Some(p.header.as_str())) {
            return Ok(Some(chosen));
        }
        match inputs.as_slice() {
            [] => Err(format!("no current {kind}: make one first")),
            [one] => Ok(Some(one)),
            _ => Err(format!("several current {kind} products: choose the input")),
        }
    }

    /// Shows the dialog body: the notes of the stage on the project's products, then the
    /// fields; the window's footer has Run and Cancel.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr, products: &[ProductRow]) {
        self.input_field(ui, tr, products);
        for note in (self.entry.notes)(&self.values, products) {
            ui.label(note);
        }
        let inert = self.inert();
        // The parts in the order of the schema's groups: the basic part ("General") first,
        // then each named group, then the folded "Advanced" part.
        let mut parts: Vec<(Option<&'static str>, Vec<&'static ParamSpec>)> = Vec::new();
        for spec in self.entry.params() {
            let group = self.entry.group_of(spec.key);
            match parts.iter_mut().find(|(g, _)| *g == group) {
                Some((_, specs)) => specs.push(spec),
                None => parts.push((group, vec![spec])),
            }
        }
        parts.sort_by_key(|(g, _)| match *g {
            None => 0,
            Some(ADVANCED) => 2,
            Some(_) => 1,
        });
        let mut advanced = Vec::new();
        for (group, specs) in parts {
            let title = match group {
                None => "General".to_string(),
                Some(ADVANCED) => {
                    advanced = specs;
                    continue;
                }
                Some(name) => param_label(name),
            };
            ui.label(egui::RichText::new(tr.t(&title)).strong());
            ui.group(|ui| {
                for spec in specs {
                    self.field(ui, tr, spec, &inert);
                }
            });
        }
        if !advanced.is_empty() {
            let header = egui::CollapsingHeader::new(tr.t("Advanced")).default_open(self.advanced_open);
            let shown = header.show(ui, |ui| {
                for spec in advanced {
                    self.field(ui, tr, spec, &inert);
                }
            });
            self.advanced_open = shown.openness > 0.5;
        }
        show_preflight(ui, tr, self.estimate.as_ref());
    }

    /// Whether the estimate shown is not for the values and input of now.
    pub fn estimate_stale(&self) -> bool {
        self.estimated.as_ref().is_none_or(|(values, input)| *values != self.values || *input != self.input)
    }

    /// The input product the run reads: shown when there is one, chosen when there are several.
    fn input_field(&mut self, ui: &mut Ui, tr: &Tr, products: &[ProductRow]) {
        if self.entry.input.is_none() {
            return;
        }
        let inputs = self.inputs(products);
        let shown = |p: &ProductRow| format!("{} {}, job {} ({:.8})", p.kind, p.scope, p.job, p.header);
        match inputs.as_slice() {
            [] => {
                if let Err(reason) = self.chosen_input(products) {
                    ui.colored_label(ui.visuals().error_fg_color, reason);
                }
            }
            [one] => {
                ui.label(format!("{} {}", tr.t("Input:"), shown(one)));
            }
            many => {
                let selected = self
                    .chosen_input(products)
                    .ok()
                    .flatten()
                    .map_or_else(|| tr.t("choose").to_string(), shown);
                let mut chosen = self.input.clone();
                ui.horizontal(|ui| {
                    let name = tr.t("Input:");
                    let label = ui.label(name);
                    let combo = egui::ComboBox::from_id_salt("pxc-dialog-input")
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            for p in many {
                                ui.selectable_value(&mut chosen, Some(p.header.clone()), shown(p));
                            }
                        })
                        .response;
                    crate::panes::name_field(combo, &label, name);
                });
                self.input = chosen;
            }
        }
    }

    fn field(&mut self, ui: &mut Ui, tr: &Tr, spec: &ParamSpec, inert: &[(&'static str, String)]) {
        let reason = inert.iter().find(|(k, _)| *k == spec.key).map(|(_, r)| r.clone());
        let mut text = self.values.get(spec.key).cloned().unwrap_or_default();
        let before = text.clone();
        let caption = param_label(spec.key);
        let changed = !self.is_default(spec.key);
        let mut reset = false;
        ui.add_enabled_ui(reason.is_none(), |ui| {
            ui.horizontal(|ui| {
                let name = tr.t(&caption);
                let label = ui.label(name);
                let field = match spec.kind {
                    // A choice reads in words (`keep_detail` → "keep detail", `2x` → "2x
                    // (upscale)"); its value stays the word of the pipeline file, the CLI and MCP.
                    ParamKind::Choice(words) => Some(
                        egui::ComboBox::from_id_salt(("param", spec.key))
                            .selected_text(choice_label(&text))
                            .show_ui(ui, |ui| {
                                for w in words {
                                    ui.selectable_value(&mut text, (*w).to_string(), choice_label(w));
                                }
                            })
                            .response,
                    ),
                    // A file the step reads: an Open picker beside the field, which the row
                    // names itself.
                    ParamKind::Path => {
                        let request = PickRequest::open(spec.key).title(name);
                        crate::paths::path_field(ui, name, &mut text, request);
                        None
                    }
                    // A folder the step reads or writes (the image root of a camera export).
                    ParamKind::Folder => {
                        let request = PickRequest::folder(spec.key).title(name);
                        crate::paths::path_field(ui, name, &mut text, request);
                        None
                    }
                    ParamKind::Integer { .. }
                    | ParamKind::IntegerOrAuto { .. }
                    | ParamKind::IntegerOrLargest { .. }
                    | ParamKind::IntegerOrNone { .. }
                    | ParamKind::DecimalOrAuto
                    | ParamKind::DecimalOrNone
                    | ParamKind::Decimal
                    | ParamKind::Number { .. }
                    | ParamKind::Region
                    | ParamKind::Vector3
                    | ParamKind::Rotation
                    | ParamKind::WordSet(_) => Some(ui.text_edit_singleline(&mut text)),
                };
                if let Some(field) = field {
                    crate::panes::name_field(field, &label, name);
                }
                if changed {
                    // The mark has a shape and a text; the reset names its setting.
                    crate::icons::Mark::Changed.show(ui);
                    ui.label(tr.t("changed"));
                    let reset_name = format!("{} {name}", tr.t("Reset to the default:"));
                    reset = ui.button(tr.t("Default")).accessible_name(reset_name).clicked();
                }
            });
        });
        if let Some(reason) = reason {
            ui.label(format!("{} {reason}", tr.t("No effect:")));
        }
        if let Some(error) = self.errors.get(spec.key) {
            ui.colored_label(ui.visuals().error_fg_color, error.as_str());
        }
        if reset {
            text = spec.default.to_string();
        }
        if text != before {
            self.set(spec.key, &text);
        }
    }
}

/// The caption of a parameter: its key in words (`detection_size` → "Detection size"). The key
/// stays the name in the pipeline file, the CLI and MCP.
pub fn param_label(key: &str) -> String {
    let words = key.replace('_', " ");
    let mut chars = words.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

/// The words a choice shows: the upscale value `2x` reads "2x (upscale)" (owner 2026-12-07),
/// any other value its word with spaces for underscores.
fn choice_label(word: &str) -> String {
    if word == "2x" { "2x (upscale)".into() } else { word.replace('_', " ") }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::stub;

    /// The run sends every value explicitly, defaults included; a refused value blocks the run
    /// with its reason.
    #[test]
    fn the_run_sends_every_value_explicitly() {
        let mut d = Dialog::new(&stub::ENTRY);
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(cmd, Ok(Command::DenseCloudMake { density: Some(100), partial_input: false, .. })),
            "the defaults, sent explicitly: {cmd:?}"
        );
        d.set("density", "0");
        assert!(d.command(Path::new("/p/p"), &[], "r".into()).is_err());
        d.set("density", "50");
        d.set("partial_input", "true");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(cmd, Ok(Command::DenseCloudMake { density: Some(50), partial_input: true, .. })),
            "{cmd:?}"
        );
    }

    /// A dialog opens with the values last run (UI-016): a value of a key the schema does not
    /// have is dropped, a remembered value is marked as not the default, and the reset gives the
    /// default back.
    #[test]
    fn a_dialog_opens_with_the_values_last_run() {
        let last: Values =
            [("density".to_string(), "50".to_string()), ("gone".to_string(), "1".to_string())].into();
        let mut d = Dialog::with_values(&stub::ENTRY, Some(&last));
        assert_eq!(d.values.get("density").map(String::as_str), Some("50"));
        assert!(!d.values.contains_key("gone"));
        assert!(!d.is_default("density") && d.is_default("partial_input"));
        d.set("density", "100");
        assert!(d.is_default("density"));
        assert_eq!(param_label("partial_input"), "Partial input");
    }

    /// A setting with no effect is named with its reason.
    #[test]
    fn an_inert_setting_has_its_reason() {
        let mut d = Dialog::new(&stub::ENTRY);
        assert!(d.inert().is_empty());
        d.set("partial_input", "true");
        assert_eq!(d.inert().first().map(|(k, _)| *k), Some("density"));
    }
}
