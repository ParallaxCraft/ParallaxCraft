//! The Preferences dialog (Tools > Preferences…), as in the reference's own preferences: the
//! appearance, the GPU (plans/speed.md §S3 "Check, self-test, report"; D34) and the 3D view.
//!
//! **Appearance.** The Craft suite's own page over the shared theme selection
//! ([`crate::appearance`]), with one choice of ours: whether mode, theme and size are for this
//! app only. OK puts it in force at once; Cancel keeps what is in force.
//!
//! **The GPU page.** The `gpu` setting of the GUI: `auto`, `off`, one device of the node, or
//! several at once (one GPU slot each, plans/fv/jobs.md §4.7 "GPU slots"), with
//! the device list, the chosen device's limits against the baseline, the self-test lines and the
//! cold and warm start of the runner, all from `parallaxcraft doctor`. The app keeps the setting
//! in its preferences and gives it to the engine client that runs the commands, before each
//! command: a change applies to the next job, without a restart. The GUI's setting holds over the
//! `gpu` of a pipeline file it runs, as the CLI's `--gpu` does.
//!
//! This crate never depends on the engine (the web build), so the app gives the report as a
//! [`GpuProbe`]; it opens the device and runs the self-test, which takes seconds, so it runs on
//! a thread of its own and the page shows its result when it comes. A build without a probe (the
//! web shell) says that it runs no GPU.
//!
//! The GPU-memory budget of the GPU tasks in flight is on the page too: measured (the self-test's
//! allocation probe, else the table by device type), or the user's value, with its source.
//!
//! Whether the CPU may take a GPU step's task in place of a busy GPU is a choice of the page too
//! (D34.1; on by default: the speed rule decides, plans/fv/jobs.md §4.7); the app gives it to the
//! engine as the node setting `parallaxcraft_gpu::setting::cpu_in_gpu_steps`.
//!
//! **General** (app subplan §6.5 "Preferences", UI-037): the units, which are the units of the
//! frame while no scale is known (no markers or scale bars yet: metres need one), and the digits
//! of the coordinates and lengths the window shows.
//!
//! **Storage and cache** (UI-038), in a build with local storage (not the web shell): "keep
//! intermediate data" (the estimation layers stay as a cache, off by default), the folder and
//! size limit of the scratch cache (empty: the platform cache folder, and a limit that follows
//! its disk; no result depends on it), and the clean-up of the project.
//!
//! **Keyboard**: the shortcuts dialog of craft-menu over the app's command catalog; the app
//! keeps the user's keys.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::thread::JoinHandle;

use craft_theme::Mode;
use craft_theme_store::SelectionChange;
use craft_theme_store::ui::AppearancePage;
use craft_ui::contract::Bind;
use egui::Ui;
use parallaxcraft_gpu::GpuSetting;

use crate::appearance::Appearance;
use crate::tr::Tr;

/// One device the setting may name: its id (what the setting keeps) and its line for the list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuDevice {
    pub id: String,
    pub line: String,
}

/// What `doctor` says of the node's GPUs for one setting, as plain text for the page.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuReport {
    /// The setting it answers.
    pub setting: GpuSetting,
    /// The devices the setting may name: the GPUs the kernels can use, one per physical device.
    pub devices: Vec<GpuDevice>,
    /// Every adapter of the node, one line each (software adapters marked), as `doctor` lists.
    pub lines: Vec<String>,
    /// The device the setting chooses, as a line.
    pub chosen: Option<String>,
    /// Why the setting chooses none.
    pub no_gpu: Option<String>,
    /// The chosen device's limits against the baseline, one line each.
    pub limits: Vec<String>,
    /// One line for each kernel of the self-test.
    pub self_test: Vec<String>,
    pub cold_start_ms: f64,
    pub warm_start_ms: f64,
    pub notices: Vec<String>,
    /// The GPU-memory budget of admission and its source (`8.0 GiB from the probe, which held
    /// 9.6 GiB`), when a GPU is chosen.
    pub gpu_memory: Option<String>,
    /// The system-memory budget of the tasks and its source (the setting, or this computer's
    /// memory less the room for the system).
    pub memory: Option<String>,
    /// The CPU slots of the tasks and their source.
    pub slots: Option<String>,
}

/// Makes the report for a setting (the app's: `parallaxcraft_engine::gpu::doctor`). It may take
/// seconds; it runs off the UI thread.
pub type GpuProbe = Arc<dyn Fn(&GpuSetting) -> GpuReport + Send + Sync>;

/// A report on its way.
struct Pending {
    answer: Receiver<GpuReport>,
    thread: Option<JoinHandle<()>>,
}

/// The preferences of the shell and their dialog.
#[derive(Default)]
pub struct Preferences {
    /// The look in force: the suite's selection and this app's own choice, which the app saves.
    pub appearance: Appearance,
    /// The `gpu` setting in force; the app saves it and gives it to the command client.
    pub gpu: GpuSetting,
    /// Draw every point while the 3D view moves (the 3D view page); off: while it moves the view
    /// draws an even sample of the points, at the density that keeps its frame time on this
    /// machine, and every point once it stops.
    pub every_point: bool,
    /// The GPU-memory budget setting in force, in bytes; `None`: measured (the probe of the
    /// self-test, else the table by device type). The app saves it and gives it to the engine.
    pub gpu_memory: Option<u64>,
    /// GPU steps on the GPU only: the CPU never takes a GPU step's task in place of a busy GPU.
    /// The app saves it and gives it to the engine.
    pub gpu_only: bool,
    /// The system-memory budget of the tasks in force, in bytes, and the CPU slots; `None`: the
    /// machine's (plans/fv/jobs.md §4.7: the user can lower the budgets of a workstation). The app
    /// saves them and gives them to the engine; the next job runs within them.
    pub memory: Option<u64>,
    pub slots: Option<usize>,
    /// Digits after the point of the coordinates and lengths shown in the units of the frame
    /// (General); `None`: 3.
    pub precision: Option<u8>,
    /// Keep intermediate data (Storage and cache): the estimation layers stay as a cache. The
    /// app saves it and gives it to the engine.
    pub keep_intermediate: bool,
    /// The folder of the scratch cache and its size limit in bytes (Storage and cache); `None`:
    /// the platform cache folder, and a limit that follows its disk. The app saves them and gives
    /// them to the engine.
    pub cache_folder: Option<std::path::PathBuf>,
    pub cache_limit: Option<u64>,
    /// This build stores projects and a cache on this computer (not the web shell): the page
    /// "Storage and cache" shows.
    pub local_storage: bool,
    /// How the page gets its report; `None`: this build runs no GPU.
    pub probe: Option<GpuProbe>,
    /// The dialog, while it is open.
    pub dialog: Option<PrefsDialog>,
    /// The last report, kept while the app runs (opening the device again takes seconds).
    report: Option<GpuReport>,
    pending: Option<Pending>,
}

impl std::fmt::Debug for Preferences {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Preferences").field("gpu", &self.gpu).finish_non_exhaustive()
    }
}

/// The values the dialog edits; OK puts them in force.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefsDialog {
    /// The appearance fields the user changed.
    pub look: SelectionChange,
    /// Mode, theme and size are for this app only.
    pub own_look: bool,
    pub gpu: GpuSetting,
    pub every_point: bool,
    /// The GPU-memory budget in GiB as typed; empty or `auto`: measured.
    pub gpu_memory: String,
    /// The CPU may take a GPU step's task in place of a busy GPU (not [`Preferences::gpu_only`]).
    pub cpu_in_gpu_steps: bool,
    /// The system-memory budget in GiB and the CPU slots, as typed; empty or `auto`: the
    /// machine's.
    pub memory: String,
    pub slots: String,
    /// The digits of coordinates and lengths, as typed; empty or `auto`: 3.
    pub precision: String,
    pub keep_intermediate: bool,
    /// The cache folder and its limit in GiB, as typed; empty: the default.
    pub cache_folder: String,
    pub cache_limit: String,
    /// A dialog to open once OK has put the values in force (the clean-up, the keys).
    pub next: Option<PrefsNext>,
}

/// A dialog the Preferences open after OK.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefsNext {
    CleanUp,
    Shortcuts,
}

/// The digits of coordinates and lengths as typed: `None` for empty or `auto`, else 0 to 12.
pub fn parse_precision(text: &str) -> Result<Option<u8>, String> {
    let text = text.trim();
    if text.is_empty() || text == "auto" {
        return Ok(None);
    }
    match text.parse::<u8>() {
        Ok(n) if n <= 12 => Ok(Some(n)),
        _ => Err(format!("{text}: not a count of digits 0 to 12, or auto")),
    }
}

/// The cache folder as typed: `None` for empty, else an absolute folder.
pub fn parse_cache_folder(text: &str) -> Result<Option<std::path::PathBuf>, String> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(None);
    }
    let path = std::path::PathBuf::from(text);
    if path.is_absolute() { Ok(Some(path)) } else { Err(format!("{text}: not an absolute folder")) }
}

/// A GPU-memory budget as typed: `None` for empty or `auto`, else GiB (a fraction allowed).
pub fn parse_gpu_memory(text: &str) -> Result<Option<u64>, String> {
    let text = text.trim();
    if text.is_empty() || text == "auto" {
        return Ok(None);
    }
    match text.parse::<f64>() {
        Ok(g) if g.is_finite() && g > 0.0 => Ok(Some((g * f64::from(1u32 << 30)) as u64)),
        _ => Err(format!("{text}: not a number of GiB above 0, or auto")),
    }
}

/// A system-memory budget as typed: as [`parse_gpu_memory`].
pub fn parse_memory(text: &str) -> Result<Option<u64>, String> {
    parse_gpu_memory(text)
}

/// A CPU slots setting as typed: `None` for empty or `auto`, else a count above 0.
pub fn parse_slots(text: &str) -> Result<Option<usize>, String> {
    let text = text.trim();
    if text.is_empty() || text == "auto" {
        return Ok(None);
    }
    match text.parse::<usize>() {
        Ok(n) if n > 0 => Ok(Some(n)),
        _ => Err(format!("{text}: not a count above 0, or auto")),
    }
}

fn gib_text(bytes: Option<u64>) -> String {
    bytes.map_or(String::new(), |b| format!("{}", b as f64 / f64::from(1u32 << 30)))
}

impl Preferences {
    /// Opens the dialog on the settings in force, and asks for a report when there is none.
    pub fn open(&mut self) {
        self.dialog = Some(PrefsDialog {
            look: SelectionChange::default(),
            own_look: self.appearance.is_own(),
            gpu: self.gpu.clone(),
            every_point: self.every_point,
            gpu_memory: gib_text(self.gpu_memory),
            cpu_in_gpu_steps: !self.gpu_only,
            memory: gib_text(self.memory),
            slots: self.slots.map_or(String::new(), |n| n.to_string()),
            precision: self.precision.map_or(String::new(), |n| n.to_string()),
            keep_intermediate: self.keep_intermediate,
            cache_folder: self.cache_folder.as_ref().map_or(String::new(), |f| f.display().to_string()),
            cache_limit: gib_text(self.cache_limit),
            next: None,
        });
        if self.report.is_none() {
            let setting = self.gpu.clone();
            self.test(&setting);
        }
    }

    /// Puts the dialog's values in force and closes it; whether a GPU setting changed. A typed
    /// budget that is not valid keeps the dialog open ([`Preferences::refusal`]).
    pub fn accept(&mut self) -> bool {
        let Some(dialog) = self.dialog.take() else { return false };
        let (Ok(memory), Ok(system), Ok(slots)) =
            (parse_gpu_memory(&dialog.gpu_memory), parse_memory(&dialog.memory), parse_slots(&dialog.slots))
        else {
            self.dialog = Some(dialog);
            return false;
        };
        let (Ok(precision), Ok(cache_folder), Ok(cache_limit)) = (
            parse_precision(&dialog.precision),
            parse_cache_folder(&dialog.cache_folder),
            parse_gpu_memory(&dialog.cache_limit),
        ) else {
            self.dialog = Some(dialog);
            return false;
        };
        self.precision = precision;
        self.keep_intermediate = dialog.keep_intermediate;
        self.cache_folder = cache_folder;
        self.cache_limit = cache_limit;
        let changed = dialog.gpu != self.gpu || memory != self.gpu_memory;
        if !dialog.look.is_empty() || dialog.own_look != self.appearance.is_own() {
            self.appearance.accept(&dialog.look, dialog.own_look);
        }
        self.gpu = dialog.gpu;
        self.every_point = dialog.every_point;
        self.gpu_memory = memory;
        self.gpu_only = !dialog.cpu_in_gpu_steps;
        self.memory = system;
        self.slots = slots;
        changed
    }

    /// Why the dialog's values cannot be put in force (OK is off), if they cannot.
    pub fn refusal(&self) -> Option<String> {
        let d = self.dialog.as_ref()?;
        parse_gpu_memory(&d.gpu_memory)
            .err()
            .or_else(|| parse_memory(&d.memory).err())
            .or_else(|| parse_slots(&d.slots).err())
            .or_else(|| parse_precision(&d.precision).err())
            .or_else(|| parse_cache_folder(&d.cache_folder).err())
            .or_else(|| parse_gpu_memory(&d.cache_limit).err())
    }

    /// Whether a report is on its way.
    pub fn testing(&self) -> bool {
        self.pending.is_some()
    }

    /// The last report that came.
    pub fn report(&self) -> Option<&GpuReport> {
        self.report.as_ref()
    }

    /// Asks the probe for the report of `setting`, unless one is on its way already.
    pub fn test(&mut self, setting: &GpuSetting) {
        let Some(probe) = self.probe.clone() else { return };
        if self.pending.is_some() {
            return;
        }
        let (send, answer) = channel();
        let setting = setting.clone();
        let thread = std::thread::spawn(move || {
            let _ = send.send(probe(&setting));
        });
        self.pending = Some(Pending { answer, thread: Some(thread) });
    }

    /// Takes the report when it has come.
    pub fn poll(&mut self) {
        let Some(pending) = &mut self.pending else { return };
        let report = match pending.answer.try_recv() {
            Ok(report) => Some(report),
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => None,
        };
        // The thread has sent or ended: joining it does not wait.
        if let Some(thread) = pending.thread.take() {
            let _ = thread.join();
        }
        self.pending = None;
        if let Some(report) = report {
            self.report = Some(report);
        }
    }

    /// The body of the dialog: general, the appearance, the GPU, storage and cache (in a build
    /// with local storage), the 3D view and the keyboard.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        let Some(mut dialog) = self.dialog.take() else { return };
        general_page(&mut dialog, ui, tr);
        ui.separator();
        self.look_page(&mut dialog, ui, tr);
        ui.separator();
        self.gpu_page(&mut dialog, ui, tr);
        ui.separator();
        if self.local_storage {
            storage_page(&mut dialog, ui, tr);
            ui.separator();
        }
        view_page(&mut dialog, ui, tr);
        ui.separator();
        keyboard_page(&mut dialog, ui, tr);
        self.dialog = Some(dialog);
    }

    /// The text of a coordinate or a length in the units of the frame, with the digits of
    /// [`Preferences::precision`].
    pub fn length_text(&self, value: f64) -> String {
        format!("{value:.*}", usize::from(self.precision.unwrap_or(3)))
    }

    /// The suite's appearance page, this app's own choice, and what the suite could not do.
    fn look_page(&mut self, dialog: &mut PrefsDialog, ui: &mut Ui, tr: &Tr) {
        ui.checkbox(&mut dialog.own_look, tr.t("Mode, theme and size for this app only"))
            .on_hover_text(tr.t("Off: the choice is the same in every Craft app on this computer."));
        let view = self.appearance.view(dialog.own_look);
        let system = craft_ui::runtime::env::system_appearance(ui.ctx()).appearance.mode;
        AppearancePage::new(&view, Bind::bound(&mut dialog.look))
            .can_favorite(false)
            .system_dark(system != Some(Mode::Light))
            .show(ui);
        if self.appearance.system_silent() {
            ui.label(tr.t("The system gives no light or dark preference: the window is dark."));
        }
        let suite = &mut self.appearance.suite;
        for problem in suite.problems() {
            ui.colored_label(ui.visuals().warn_fg_color, problem.to_string());
        }
        if suite.conflict().is_some() {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                tr.t("Another Craft app changed the appearance first: your choice was not saved."),
            );
            if ui.button(tr.t("Apply mine")).clicked() {
                suite.apply_mine();
            }
        }
        if let Some(reason) = suite.failure().map(|(_, e)| e.to_string()) {
            ui.colored_label(ui.visuals().error_fg_color, reason);
            if ui.button(tr.t("Retry")).clicked() {
                suite.retry();
            }
        }
    }

    /// The GPU page: the choice, the device list and the report.
    fn gpu_page(&mut self, dialog: &mut PrefsDialog, ui: &mut Ui, tr: &Tr) {
        ui.heading(tr.t("GPU"));
        if self.probe.is_none() {
            ui.label(tr.t("This build runs no GPU: every step runs on the CPU."));
            return;
        }
        ui.label(tr.t(
            "The GPU that the steps with a GPU kernel use. It applies to the next job and holds over the \
             gpu of a pipeline file.",
        ));
        let auto = ui.radio_value(&mut dialog.gpu, GpuSetting::Auto, tr.t("Auto"));
        auto.on_hover_text(
            tr.t("The best GPU that passes the self-test: a discrete GPU before an integrated one."),
        );
        let off = ui.radio_value(&mut dialog.gpu, GpuSetting::Off, tr.t("Off (CPU only)"));
        off.on_hover_text(tr.t("Every step runs its CPU kernel."));
        let devices = self.report.as_ref().map(|r| r.devices.clone()).unwrap_or_default();
        for device in &devices {
            ui.radio_value(&mut dialog.gpu, GpuSetting::Device(device.id.clone()), &device.line);
        }
        // Several GPUs at once: one slot each, its own memory budget and tasks.
        if devices.len() > 1 {
            ui.label(tr.t("Or several GPUs at once:"));
            let mut ticked: Vec<String> = match &dialog.gpu {
                GpuSetting::Devices(ids) => ids.clone(),
                _ => Vec::new(),
            };
            let mut changed = false;
            for device in &devices {
                let mut on = ticked.contains(&device.id);
                let line = format!("{} ({})", device.line, tr.t("together"));
                if ui.checkbox(&mut on, line).changed() {
                    changed = true;
                    ticked.retain(|id| id != &device.id);
                    if on {
                        ticked.push(device.id.clone());
                    }
                }
            }
            if changed {
                dialog.gpu = several(ticked);
            }
        }
        // A device kept in the preferences that this node does not have now.
        let named = match &dialog.gpu {
            GpuSetting::Device(id) => vec![id.clone()],
            GpuSetting::Devices(ids) => ids.clone(),
            _ => Vec::new(),
        };
        for id in named.iter().filter(|id| self.report.is_some() && !devices.iter().any(|d| &d.id == *id)) {
            let missing = format!("{id} ({})", tr.t("not present: a job with it is refused"));
            ui.colored_label(ui.visuals().error_fg_color, missing);
        }
        let beside =
            ui.checkbox(&mut dialog.cpu_in_gpu_steps, tr.t("Use the CPU beside the GPU in GPU steps"));
        beside.on_hover_text(tr.t(
            "On: a task of a step with a GPU kernel runs on the CPU while the GPUs are busy, when its measured \
             speed says it ends first. Off: such tasks wait for a GPU. It applies to the next job.",
        ));
        ui.separator();
        let testing = self.pending.is_some();
        ui.horizontal(|ui| {
            let button = ui.add_enabled(!testing, egui::Button::new(tr.t("Self-test this choice")));
            let button = button.on_disabled_hover_text(tr.t("The self-test runs."));
            if button.clicked() {
                let setting = dialog.gpu.clone();
                self.test(&setting);
            }
            if self.pending.is_some() {
                ui.spinner();
                ui.label(tr.t("Opening the device and running the self-test…"));
            }
        });
        ui.separator();
        // The budgets of this workstation's tasks (plans/fv/jobs.md §4.7: the user can lower
        // them): a run at a small budget behaves as the small machine would.
        ui.horizontal(|ui| {
            let name = tr.t("System memory for the tasks (GiB):");
            let label = ui.label(name);
            let field = ui.add(egui::TextEdit::singleline(&mut dialog.memory).hint_text(tr.t("auto")));
            let field = field.on_hover_text(tr.t(
                "Empty or auto: this computer's memory, less room for the system. A smaller value never \
                 lets the tasks use more. It applies to the next job.",
            ));
            crate::panes::name_field(field, &label, name);
        });
        if let Err(reason) = parse_memory(&dialog.memory) {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        if let Some(line) = self.report.as_ref().and_then(|r| r.memory.as_ref()) {
            ui.label(format!("{} {line}", tr.t("In force now:")));
        }
        ui.horizontal(|ui| {
            let name = tr.t("CPU slots for the tasks:");
            let label = ui.label(name);
            let field = ui.add(egui::TextEdit::singleline(&mut dialog.slots).hint_text(tr.t("auto")));
            let field = field.on_hover_text(
                tr.t("Empty or auto: every core of this computer. The threads of the tasks together keep \
                 within this count. It applies to the next job."),
            );
            crate::panes::name_field(field, &label, name);
        });
        if let Err(reason) = parse_slots(&dialog.slots) {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        if let Some(line) = self.report.as_ref().and_then(|r| r.slots.as_ref()) {
            ui.label(format!("{} {line}", tr.t("In force now:")));
        }
        // The budget of the GPU tasks in flight (plans/fv/jobs.md §4.7 "GPU slots"): measured,
        // or the user's value for a device whose probe holds too little or too much.
        ui.horizontal(|ui| {
            let name = tr.t("GPU memory for the GPU tasks (GiB):");
            let label = ui.label(name);
            let field = ui.add(egui::TextEdit::singleline(&mut dialog.gpu_memory).hint_text(tr.t("auto")));
            let field = field.on_hover_text(tr.t(
                "Empty or auto: measured by the self-test's allocation probe (else a table by device type). \
                 It applies to the next job.",
            ));
            crate::panes::name_field(field, &label, name);
        });
        if let Err(reason) = parse_gpu_memory(&dialog.gpu_memory) {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        if let Some(line) = self.report.as_ref().and_then(|r| r.gpu_memory.as_ref()) {
            ui.label(format!("{} {line}", tr.t("In force now:")));
        }
        if let Some(report) = &self.report {
            report_body(report, ui, tr);
        }
    }
}

/// The setting of the ticked devices: none is `auto`, one is that device, more are a list.
fn several(ticked: Vec<String>) -> GpuSetting {
    GpuSetting::of_devices(ticked).unwrap_or(GpuSetting::Auto)
}

/// The 3D view page: whether the view draws every point while it moves.
/// A labelled text field of a page, with its error under it.
fn text_row(
    ui: &mut Ui,
    tr: &Tr,
    name: &str,
    text: &mut String,
    hint: &str,
    help: &str,
    error: Option<String>,
) {
    ui.horizontal(|ui| {
        let name = tr.t(name);
        let label = ui.label(name);
        let field = ui.add(egui::TextEdit::singleline(text).hint_text(tr.t(hint))).on_hover_text(tr.t(help));
        crate::panes::name_field(field, &label, name);
    });
    if let Some(reason) = error {
        ui.colored_label(ui.visuals().error_fg_color, reason);
    }
}

/// General: the units and the digits of coordinates and lengths.
fn general_page(dialog: &mut PrefsDialog, ui: &mut Ui, tr: &Tr) {
    ui.heading(tr.t("General"));
    ui.label(
        tr.t("Units: the units of the frame. No scale is known yet (markers or scale bars give one), so \
         coordinates and lengths are not in metres."),
    );
    let error = parse_precision(&dialog.precision).err();
    text_row(
        ui,
        tr,
        "Digits of coordinates and lengths:",
        &mut dialog.precision,
        "auto",
        "Digits after the point, 0 to 12. Empty or auto: 3.",
        error,
    );
}

/// Storage and cache: keep intermediate data, the scratch cache, the clean-up.
fn storage_page(dialog: &mut PrefsDialog, ui: &mut Ui, tr: &Tr) {
    ui.heading(tr.t("Storage and cache"));
    ui.checkbox(&mut dialog.keep_intermediate, tr.t("Keep intermediate data")).on_hover_text(tr.t(
        "The depth maps of the passes before the filter stay in the project as a cache instead of going \
         when the steps that read them end: they take disk space, and the clean-up removes them later.",
    ));
    let error = parse_cache_folder(&dialog.cache_folder).err();
    text_row(
        ui,
        tr,
        "Cache folder:",
        &mut dialog.cache_folder,
        "the platform cache folder",
        "Where the tasks keep what they can compute again (the scratch cache). No result depends on it. \
         It applies to the next job.",
        error,
    );
    let error = parse_gpu_memory(&dialog.cache_limit).err();
    text_row(
        ui,
        tr,
        "Cache size limit (GiB):",
        &mut dialog.cache_limit,
        "auto",
        "Empty or auto: the cache follows the free space of its disk.",
        error,
    );
    if ui.button(tr.t("OK and clean up project…")).clicked() {
        dialog.next = Some(PrefsNext::CleanUp);
    }
}

/// Keyboard: the shortcuts dialog over the app's commands.
fn keyboard_page(dialog: &mut PrefsDialog, ui: &mut Ui, tr: &Tr) {
    ui.heading(tr.t("Keyboard"));
    ui.label(tr.t("Every menu command can have keys of your own; the 3D view's keys are among them."));
    if ui.button(tr.t("OK and edit keyboard shortcuts…")).clicked() {
        dialog.next = Some(PrefsNext::Shortcuts);
    }
}

fn view_page(dialog: &mut PrefsDialog, ui: &mut Ui, tr: &Tr) {
    ui.heading(tr.t("3D view"));
    ui.label(
        tr.t("The view holds every point of a product while this computer's memory holds them; a larger \
         product is shown as an even sample of the whole object, and the view says how much it shows."),
    );
    ui.checkbox(&mut dialog.every_point, tr.t("Draw every point while the view moves"));
    ui.label(
        tr.t(
            "Off: while the view moves, it draws an even sample of the points at the density that keeps it \
         smooth on this computer (measured as it draws), and every point once it stops.",
        ),
    );
}

/// The report of `doctor` on the page.
fn report_body(report: &GpuReport, ui: &mut Ui, tr: &Tr) {
    ui.label(format!("{} {}", tr.t("Self-test of the choice:"), report.setting));
    match (&report.chosen, &report.no_gpu) {
        (Some(chosen), _) => ui.label(format!("{} {chosen}", tr.t("Chosen device:"))),
        (None, Some(why)) => ui.label(format!("{} {why}", tr.t("No GPU:"))),
        (None, None) => ui.label(tr.t("No GPU.")),
    };
    egui::CollapsingHeader::new(tr.t("Devices of this computer")).default_open(true).show(ui, |ui| {
        if report.lines.is_empty() {
            ui.label(tr.t("No adapter was found."));
        }
        for line in &report.lines {
            ui.label(line);
        }
    });
    if !report.limits.is_empty() {
        egui::CollapsingHeader::new(tr.t("Limits against the baseline")).show(ui, |ui| {
            for line in &report.limits {
                ui.label(line);
            }
        });
    }
    if !report.self_test.is_empty() {
        egui::CollapsingHeader::new(tr.t("Self-test")).default_open(true).show(ui, |ui| {
            for line in &report.self_test {
                ui.label(line);
            }
            ui.label(format!(
                "{} {:.0} ms, {} {:.1} ms",
                tr.t("Cold start:"),
                report.cold_start_ms,
                tr.t("warm start:"),
                report.warm_start_ms
            ));
        });
    }
    for notice in &report.notices {
        ui.colored_label(ui.visuals().warn_fg_color, notice);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    fn probe() -> GpuProbe {
        Arc::new(|setting: &GpuSetting| GpuReport {
            setting: setting.clone(),
            devices: vec![GpuDevice { id: "pci:1".into(), line: "GPU [pci:1] (vulkan, discrete)".into() }],
            ..GpuReport::default()
        })
    }

    /// Waits for the probe's thread; the report lands on the page.
    fn settle(p: &mut Preferences) {
        for _ in 0..500 {
            p.poll();
            if !p.testing() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("the probe did not answer");
    }

    /// Opening asks the probe off the UI thread; OK puts the chosen device (and the 3D view
    /// choice) in force, Cancel (closing without OK) keeps the setting in force.
    #[test]
    fn ok_applies_the_gpu_choice_and_cancel_keeps_it() {
        let mut p = Preferences { probe: Some(probe()), ..Preferences::default() };
        p.open();
        settle(&mut p);
        let device = p.report().expect("a report").devices[0].id.clone();
        p.dialog.as_mut().unwrap().gpu = GpuSetting::Device(device.clone());
        p.dialog.as_mut().unwrap().every_point = true;
        p.dialog.as_mut().unwrap().look.mode = Some(craft_theme::ModeChoice::Light);
        assert!(p.accept(), "the setting changed");
        assert_eq!(p.appearance.selection().mode, craft_theme::ModeChoice::Light, "the look too");
        assert_eq!(p.gpu, GpuSetting::Device(device.clone()));
        assert!(p.every_point, "the 3D view choice too");
        p.open();
        p.dialog.as_mut().unwrap().gpu = GpuSetting::Off;
        p.dialog = None;
        assert!(!p.accept(), "nothing to accept after a cancel");
        assert_eq!(p.gpu, GpuSetting::Device(device));
    }

    /// The GPU-memory budget: a typed value that is not a number of GiB keeps OK off and
    /// changes nothing; a valid one is put in force in bytes; empty is measured again.
    #[test]
    fn the_gpu_memory_budget_is_a_checked_setting() {
        let mut p = Preferences::default();
        p.open();
        p.dialog.as_mut().unwrap().gpu_memory = "lots".into();
        assert!(p.refusal().is_some());
        assert!(!p.accept() && p.dialog.is_some() && p.gpu_memory.is_none());
        p.dialog.as_mut().unwrap().gpu_memory = "6.5".into();
        assert!(p.accept());
        assert_eq!(p.gpu_memory, Some(13 << 29));
        p.open();
        assert_eq!(p.dialog.as_ref().unwrap().gpu_memory, "6.5", "the dialog opens on the value in force");
        p.dialog.as_mut().unwrap().gpu_memory = String::new();
        assert!(p.accept());
        assert_eq!(p.gpu_memory, None);
        // The workstation's own budgets alike (pxc-76jb): a typo keeps the dialog open.
        p.open();
        p.dialog.as_mut().unwrap().slots = "0".into();
        assert!(p.refusal().is_some() && !p.accept());
        let dialog = p.dialog.as_mut().unwrap();
        (dialog.slots, dialog.memory) = ("8".into(), "12".into());
        p.accept();
        assert_eq!((p.memory, p.slots), (Some(12 << 30), Some(8)));
    }

    /// General and Storage and cache: a typed value that is not valid keeps OK off; valid ones
    /// are put in force and the dialog opens on them; empty is the default again.
    #[test]
    fn the_general_and_storage_pages_are_checked_settings() {
        // Absolute on every platform (`/data/cache` is not absolute on Windows).
        let cache = std::env::temp_dir().join("cache");
        let cache_text = cache.to_string_lossy().into_owned();
        let mut p = Preferences { local_storage: true, ..Preferences::default() };
        p.open();
        let d = p.dialog.as_mut().unwrap();
        (d.precision, d.cache_folder) = ("13".into(), "relative/cache".into());
        assert!(p.refusal().is_some() && !p.accept());
        let d = p.dialog.as_mut().unwrap();
        (d.precision, d.cache_folder, d.cache_limit, d.keep_intermediate) =
            ("5".into(), cache_text.clone(), "20".into(), true);
        p.accept();
        assert_eq!(p.precision, Some(5));
        assert_eq!(p.length_text(1.0), "1.00000", "coordinates and lengths take the digits");
        assert_eq!((p.cache_folder.as_deref(), p.cache_limit), (Some(cache.as_path()), Some(20 << 30)));
        assert!(p.keep_intermediate);
        p.open();
        let d = p.dialog.as_ref().unwrap();
        assert_eq!(
            (d.precision.as_str(), d.cache_folder.as_str(), d.cache_limit.as_str()),
            ("5", cache_text.as_str(), "20")
        );
        let d = p.dialog.as_mut().unwrap();
        (d.precision, d.cache_folder, d.cache_limit) = (String::new(), String::new(), String::new());
        p.accept();
        assert_eq!((p.precision, p.cache_folder.clone(), p.cache_limit), (None, None, None));
        assert_eq!(p.length_text(1.0), "1.000");
    }
}
