//! The window of the shell (app subplan §6.5): the menu bar and the toolbar ([`crate::menus`]),
//! the dock panes, the status area, the dialogs, the progress window, and the close question.
//! All regions are dock panes of craft-ui's `DockArea`; the arrangement is a `Workspace` that the
//! app saves and restores. The default arrangement follows the reference's main window (UI-001):
//! the project tree with the Properties pane under it at the left, the views as tabs in the
//! middle, and the Images, Log and Jobs panes as tabs below them.

use std::sync::Arc;

use craft_behavior::Axis;
use craft_behavior::dock::{Layout, Node, SplitSize, Workspace};
use craft_host::Picked;
use craft_ui::contract::{
    Bind, BodyCx, PlainData, ShowCollection as _, ShowContainer as _, Tracked, WordSetCx as _,
};
use craft_ui::dialog::Dialog as CraftDialog;
use craft_ui::docking::{DockConfig, DockPanels, PanelSpec, PanelSpecs};
use craft_ui::patterns::dock::DockArea;
use craft_ui::patterns::form_dialogs::PathRow;
use craft_ui::sections::{DialogRole, FooterButton};
use egui::Ui;
use parallaxcraft_client::ProductRow;
use parallaxcraft_client::StatusView;
use serde::{Deserialize, Serialize};

use craft_menu::{CommandRef, LayoutOptions, MenuBar, MenuBarUi, Target};
use craft_ui::layout_components::Stack;
use craft_ui::runtime::commands::{AppCatalog, CommandStates};

use crate::dialog::Preflight;
use crate::icons::Mark;
use crate::inventory::InventoryTab;
use crate::jobs::{CloseChoice, CloseState, count_text};
use crate::log::Level;
use crate::menus::{Action, HelpPage};
use crate::prefs::PrefsNext;
use crate::shell::{PathAsk, PathPick, Shell};
use crate::stages::StageUi;
use craft_ui::list::{EventList, EventListLayout, EventLog, EventWords, ListRow};

/// The panes of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pane {
    ProjectTree,
    View3d,
    ImageList,
    Jobs,
    Log,
    /// The plan-view orthomosaic (C10).
    Raster,
    /// The properties of the item selected in the project tree (UI-001).
    Properties,
    /// The review of the current orientation (M1-10, D9): calibration, cameras, tie points.
    Review,
}

impl Pane {
    /// Every pane, in the order of the View menu.
    pub const ALL: [Pane; 8] = [
        Pane::ProjectTree,
        Pane::Properties,
        Pane::View3d,
        Pane::Raster,
        Pane::ImageList,
        Pane::Review,
        Pane::Log,
        Pane::Jobs,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Pane::ProjectTree => "Project",
            Pane::View3d => "3D view",
            Pane::ImageList => "Images",
            Pane::Jobs => "Jobs",
            Pane::Log => "Log",
            Pane::Raster => "Raster view",
            Pane::Properties => "Properties",
            Pane::Review => "Review",
        }
    }
}

/// The version of the default arrangement. The app restores a saved arrangement only when it
/// was saved for this version, so a new default reaches every user once.
pub const LAYOUT_VERSION: u32 = 3;

/// The specs of the panes.
#[derive(PlainData)]
struct Specs;

impl PanelSpecs<Pane> for Specs {
    fn spec(&self, panel: &Pane) -> PanelSpec {
        PanelSpec::new(panel.title()).icon(crate::icons::spec(crate::icons::of_pane(*panel))).host_body()
    }
}

/// The default arrangement (UI-001): at the left the project tree, with the Properties pane under
/// it; in the middle the views as tabs (3D view, Raster view); below the views the Images, Log
/// and Jobs panes as tabs.
pub fn default_workspace() -> Workspace<Pane> {
    let left = Node::split(
        Axis::Y,
        SplitSize::Ratio(0.62),
        Node::tabs(vec![Pane::ProjectTree], 0),
        Node::tabs(vec![Pane::Properties], 0),
    );
    let right = Node::split(
        Axis::Y,
        SplitSize::Ratio(0.68),
        Node::tabs(vec![Pane::View3d, Pane::Raster], 0),
        Node::tabs(vec![Pane::ImageList, Pane::Review, Pane::Log, Pane::Jobs], 0),
    );
    let root = Node::split(Axis::X, SplitSize::Ratio(0.22), left, right);
    Workspace::new(Layout::new(Some(root), Vec::new()))
}

/// The window: the shell, its dock and its menus.
pub struct Window {
    pub shell: Shell,
    workspace: Arc<Workspace<Pane>>,
    specs: Tracked<Specs>,
    /// The menu model of the last frame ([`crate::menus::bar`]); it changes only when an item does.
    menu: Tracked<MenuBar>,
    /// The menus laid out for this platform, for the in-window bar.
    laid_out: Tracked<MenuBar>,
    /// The states of the toolbar's commands, as the runtime last got them
    /// ([`Window::command_states`]).
    states: Tracked<CommandStates>,
    /// The app shows the menus in the system's menu bar (macOS): no in-window bar.
    pub system_menu: bool,
    /// The Help page shown, if any.
    help: Option<HelpPage>,
}

impl std::fmt::Debug for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Window").field("shell", &self.shell).finish_non_exhaustive()
    }
}

impl Window {
    pub fn new(shell: Shell) -> Self {
        // The drawn icons, before the first frame looks one up.
        crate::icons::register();
        // Empty until the first update lays the menus out.
        let mut window = Self {
            shell,
            workspace: Arc::new(default_workspace()),
            specs: Tracked::new(Specs),
            menu: Tracked::new(MenuBar::new(Vec::new())),
            laid_out: Tracked::new(MenuBar::new(Vec::new())),
            states: Tracked::new(CommandStates::new()),
            system_menu: false,
            help: None,
        };
        window.update_menu();
        window
    }

    /// The menu model as this frame shows it: the app lays it out for the system's menu bar.
    pub fn menu(&self) -> &Tracked<MenuBar> {
        &self.menu
    }

    /// The app's command catalog: the menu actions and the keys of the 3D view (craft-keymap).
    pub fn catalog(&self) -> Option<AppCatalog> {
        crate::menus::catalog(&self.shell)
    }

    /// The states of the toolbar's commands as the shell is now (which can run, why not, which
    /// switch is on), for the runtime's input of the coming frame: the app asks before every
    /// frame, after it ran the fired commands. The tracked value changes only when a state did.
    pub fn command_states(&mut self) -> &Tracked<CommandStates> {
        let states = self.states_now();
        if *self.states != states {
            self.states.edit(|s| *s = states);
        }
        &self.states
    }

    fn states_now(&self) -> CommandStates {
        let workspace = &self.workspace;
        crate::menus::states(&self.shell, |p| shown_in(workspace, p))
    }

    /// Rebuilds the menu model from the shell's state; the tracked model changes only when an
    /// item did, so the bar and the system menu redo their work only then.
    fn update_menu(&mut self) {
        let workspace = &self.workspace;
        let bar = crate::menus::bar(&self.shell, |p| shown_in(workspace, p));
        if *self.menu != bar {
            let laid_out = craft_menu::layout(
                &bar,
                Target::current(),
                &LayoutOptions::new(parallaxcraft_types::APP_NAME),
            )
            .bar;
            self.menu.edit(|m| *m = bar);
            self.laid_out.edit(|m| *m = laid_out);
        }
    }

    /// Runs the commands that the menus and the keys fired (the frame output's `fired`, or the
    /// system menu's clicks). A command no item has is left alone; an action that is not
    /// enabled now (a key pressed while its item is greyed) does nothing.
    pub fn run_commands<'a>(&mut self, commands: impl IntoIterator<Item = &'a CommandRef>) {
        for command in commands {
            let Some(action) = crate::menus::action_of(&self.shell, command) else { continue };
            if action.enabled(&self.shell).is_err() {
                continue;
            }
            self.run(action);
        }
    }

    fn run(&mut self, action: Action) {
        let shell = &mut self.shell;
        match action {
            Action::Path(ask) => shell.ask_path(ask),
            Action::Entry(entry) => shell.open_dialog(entry),
            Action::PointExport => shell.open_export(),
            Action::FileExport(export) => shell.open_file_export(export),
            Action::Ortho => shell.open_ortho(),
            Action::Threshold => shell.open_threshold(),
            Action::WorkVolume => shell.open_work_volume(),
            Action::Sensors => shell.open_sensors(None),
            Action::Masks => shell.open_masks(),
            Action::VolumeBox => shell.volumes.show_box = !shell.volumes.show_box,
            Action::EditBox => shell.toggle_box_edit(),
            Action::OrientFrame => shell.open_orient(),
            Action::FrameFromView(view) => shell.frame_from_view(view),
            Action::TurnFrame => shell.toggle_frame_turn(),
            Action::PointColour(by) => shell.set_point_colour(by),
            Action::SurfaceDisplay(by) => shell.set_surface_display(by),
            Action::Cut => shell.toggle_cut(),
            Action::CutToView => shell.cut_to_view(),
            Action::Inside => shell.toggle_inside(),
            Action::Pane(pane) => {
                let shown = self.pane_shown(pane);
                self.set_pane_shown(pane, !shown);
            }
            Action::DefaultLayout => self.reset_layout(),
            Action::ShowAll => shell.reset_view(),
            Action::Axis(axis) => shell.axis_view(axis),
            Action::ShowSelected | Action::AddSelected => {
                let selected = shell
                    .selected
                    .clone()
                    .and_then(|h| shell.products.iter().find(|p| p.header == h).cloned());
                if let Some(row) = selected {
                    shell.show_any(&row, matches!(action, Action::AddSelected));
                }
            }
            Action::Navigation(mode) => {
                shell.navigation = mode;
                shell.view_drag = None;
            }
            Action::Help(page) => self.help = Some(page),
            Action::Preferences => shell.preferences.open(),
            Action::Pin => shell.toggle_pin(),
            Action::MakeCurrent => shell.make_current(),
            Action::CleanUp => shell.open_cleanup(),
            Action::UseChanged => shell.open_use_changed(Vec::new()),
            Action::Doctor => shell.ask_doctor(None),
        }
    }

    /// The arrangement of the panes, to save.
    pub fn workspace_json(&self) -> Option<String> {
        serde_json::to_string(self.workspace.as_ref()).ok()
    }

    /// Restores a saved arrangement. One that does not read or validate is left aside, and the
    /// default stays.
    pub fn restore_workspace(&mut self, json: &str) -> bool {
        let Ok(mut saved) = serde_json::from_str::<Workspace<Pane>>(json) else { return false };
        if saved.validate().is_err() {
            return false;
        }
        saved.reconcile(
            |p| Pane::ALL.contains(p),
            |_| craft_behavior::dock::Permissions::ALL,
            &default_workspace(),
        );
        self.workspace = Arc::new(saved);
        true
    }

    /// Whether a pane is shown (docked or floating).
    pub fn pane_shown(&self, pane: Pane) -> bool {
        shown_in(&self.workspace, &pane)
    }

    /// Shows or hides a pane (the View menu). A shown pane comes back where it was.
    pub fn set_pane_shown(&mut self, pane: Pane, shown: bool) {
        let fallback = Some(if pane == Pane::Raster { Pane::View3d } else { Pane::ProjectTree });
        let workspace = Arc::make_mut(&mut self.workspace);
        if let Err(e) =
            workspace.set_visible(pane, shown, fallback, false, |_| craft_behavior::dock::Permissions::ALL)
        {
            self.shell.log.push(Level::Error, format!("{}: {e:?}", pane.title()));
        }
    }

    /// Whether a modal dialog of the window is open: the menus leave the keys to it, and the
    /// system menu greys its items.
    pub fn modal_open(&self) -> bool {
        let s = &self.shell;
        self.help.is_some()
            || s.path_ask.is_some()
            || s.dialog.is_some()
            || s.threshold.is_some()
            || s.export.is_some()
            || s.ortho.is_some()
            || s.file_export.is_some()
            || s.volume_dialog.is_some()
            || s.orient_dialog.is_some()
            || s.sensors_dialog.is_some()
            || s.masks_dialog.is_some()
            || s.relink.is_some()
            || s.cleanup.is_some()
            || s.use_changed.is_some()
            || s.pipeline.is_some()
            || s.shortcuts.is_some()
            || s.job.as_ref().is_some_and(|j| j.running && !s.progress_hidden)
            || matches!(s.close.state, CloseState::Asking | CloseState::Pausing | CloseState::Cancelling)
    }

    /// Puts back the default arrangement of the panes.
    pub fn reset_layout(&mut self) {
        self.workspace = Arc::new(default_workspace());
    }

    /// Shows the window for one frame.
    pub fn ui(&mut self, ui: &mut Ui) {
        // egui's fills follow the theme the tokens resolve in (pxc-qvzt).
        if crate::ink::follow_tokens(ui.ctx()) {
            ui.set_style(ui.ctx().global_style());
        }
        // Text is not selectable: a selectable label is a control with no name and no keyboard
        // path. The Log pane copies its messages with a button.
        if ui.style().interaction.selectable_labels {
            ui.ctx().all_styles_mut(|s| s.interaction.selectable_labels = false);
            ui.style_mut().interaction.selectable_labels = false;
        }
        self.shell.poll();
        self.update_menu();
        // The toolbar shows the command states the runtime got before this frame. When the poll
        // changed one (a job ended, a product came), the next frame shows it.
        if *self.states != self.states_now() {
            ui.ctx().request_repaint();
        }
        let modal = self.modal_open();
        egui::Panel::top("pxc-menu").show(ui, |ui| {
            if !self.system_menu {
                Stack::new().show(ui, |ui, _| {
                    MenuBarUi::new(&self.laid_out).keyboard(!modal).show(ui);
                });
            }
            crate::menus::toolbar(&self.shell, ui);
        });
        egui::Panel::bottom("pxc-status").show(ui, |ui| status_area(&self.shell, ui));
        egui::CentralPanel::default().show(ui, |ui| {
            let mut bodies = Bodies { shell: &mut self.shell };
            DockArea::new(
                "pxc-dock",
                Bind::bound(&mut self.workspace),
                &self.specs,
                &mut bodies,
                DockConfig::default(),
            )
            .show(ui);
        });
        path_window(&mut self.shell, ui);
        dialog_window(&mut self.shell, ui);
        threshold_window(&mut self.shell, ui);
        volume_window(&mut self.shell, ui);
        orient_window(&mut self.shell, ui);
        sensors_window(&mut self.shell, ui);
        masks_window(&mut self.shell, ui);
        export_window(&mut self.shell, ui);
        file_export_window(&mut self.shell, ui);
        ortho_window(&mut self.shell, ui);
        cleanup_window(&mut self.shell, ui);
        use_changed_window(&mut self.shell, ui);
        pipeline_window(&mut self.shell, ui);
        prefs_window(&mut self.shell, ui);
        shortcuts_window(&mut self.shell, ui);
        crate::progress::window(&mut self.shell, ui);
        relink_window(&mut self.shell, ui);
        if let Some(entry) = help_window(&self.shell, &mut self.help, ui) {
            self.help = None;
            self.shell.open_dialog(entry);
        }
        close_window(&mut self.shell, ui);
        if self.shell.busy() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
}

/// Whether a pane is docked or floating in `workspace`.
fn shown_in(workspace: &Workspace<Pane>, pane: &Pane) -> bool {
    workspace.layout().contains(pane) || workspace.floated().iter().any(|(p, _)| p == pane)
}

struct Bodies<'a> {
    shell: &'a mut Shell,
}

impl DockPanels<Pane> for Bodies<'_> {
    fn body(&mut self, panel: &Pane, ui: &mut Ui, _cx: &mut BodyCx<'_>) {
        match panel {
            Pane::ProjectTree => crate::tree::project_tree(self.shell, ui),
            Pane::Properties => crate::tree::properties(self.shell, ui),
            Pane::View3d => view_pane(self.shell, ui),
            Pane::ImageList => image_list(self.shell, ui),
            Pane::Jobs => jobs_pane(self.shell, ui),
            Pane::Log => log_pane(self.shell, ui),
            Pane::Raster => crate::raster_pane::show(self.shell, ui),
            Pane::Review => crate::review::pane(self.shell, ui),
        }
    }
}

/// Names a field after its caption: the caption labels it, and the field carries the caption's
/// text as its own name (egui keeps a label's text as its value, which names nothing).
/// `labelled_by` clears the field's own name, so the name is set after it.
pub(crate) fn name_field(field: egui::Response, caption: &egui::Response, name: &str) -> egui::Response {
    field.labelled_by(caption.id).accessible_name(name)
}

/// A menu item of a registered command: enabled by the registry's rule, with the reason when
/// it is not.
pub(crate) fn command_item(shell: &Shell, ui: &mut Ui, id: &str, label: &str) -> bool {
    let rule = shell.enabled(id);
    let response = ui.add_enabled(rule.is_ok(), egui::Button::new(shell.tr.t(label)));
    let response = match &rule {
        Err(reason) => response.on_disabled_hover_text(shell.tr.t(reason)),
        Ok(()) => response,
    };
    response.clicked()
}

/// The icon button of a registered command in a pane: the rule of [`command_item`], the icon of
/// the command ([`crate::icons::of_command`]), and `label` as its name and tooltip.
fn command_button(shell: &Shell, ui: &mut Ui, id: &str, label: &str) -> bool {
    let Some(icon) = crate::icons::of_command(id) else { return command_item(shell, ui, id, label) };
    let rule = shell.enabled(id);
    let rule = rule.as_ref().copied().map_err(|reason| shell.tr.t(reason));
    crate::icons::button(ui, icon, id, shell.tr.t(label), rule)
}

/// The status area (app subplan §6.5 "Status area"): the frame status with its limit on
/// metric use, the solution status, the current component, the revision state and the length
/// unit are always visible; the engine gives them with the products, and a value it has not
/// given is "not known". When the 3D view shows an older orientation, its frame, solution and
/// component are that product's, from its own row.
fn status_area(shell: &Shell, ui: &mut Ui) {
    let t = |s| shell.tr.t(s);
    ui.horizontal_wrapped(|ui| {
        match &shell.project {
            Some(p) => ui.label(format!("{} {}", t("Project:"), p.display())),
            None => ui.label(t("No project is open.")),
        };
        if let Some(reason) = &shell.read_only {
            Mark::ReadOnly.show(ui);
            ui.label(format!("{} {reason}", t("Read-only:")));
        }
        let (status, older) = shown_status(shell);
        if let Some(p) = older {
            ui.separator();
            ui.label(format!(
                "{} {} ({} {})",
                t("The view shows an older product:"),
                p.kind,
                t("job"),
                p.job
            ));
        }
        let frame = status.frame.as_ref().map(|f| match &status.limit {
            Some(limit) => format!("{f} ({limit})"),
            None => f.clone(),
        });
        for (name, value) in [
            ("Frame:", frame.as_deref()),
            ("Solution:", status.solution.as_deref()),
            ("Component:", status.component.as_deref()),
            ("Revision:", status.revision.as_deref()),
            ("Unit:", status.unit.as_deref()),
        ] {
            ui.separator();
            ui.label(format!("{} {}", t(name), value.unwrap_or(t("not known"))));
        }
        if let Some(c) = shell.component {
            ui.separator();
            ui.label(format!("{} {c}", t("Working on component")));
        }
        if shell.job_running() {
            ui.separator();
            ui.label(t("A job runs."));
        }
    });
}

/// The status the area shows: the head's, from the engine; with an older orientation shown in
/// the 3D view, that orientation's own frame, solution and component (and the head's revision
/// and unit), with the product named.
pub(crate) fn shown_status(shell: &Shell) -> (StatusView, Option<&ProductRow>) {
    let head = shell.status.clone().unwrap_or_default();
    let older = shell.layers.iter().find_map(|l| {
        let shown = l.product();
        shell.products.iter().find(|p| p.header == shown.header && !p.current && p.kind == "orientation")
    });
    match older {
        Some(p) => {
            let own = StatusView::of(None, Some(p), &shell.products);
            (StatusView { revision: head.revision, unit: head.unit, ..own }, Some(p))
        }
        None => (head, None),
    }
}

/// The Images pane: the inventory of the block (C1), in three parts: the images, the sensors,
/// and the file report.
fn image_list(shell: &mut Shell, ui: &mut Ui) {
    if shell.project.is_none() {
        ui.label(shell.tr.t("No project is open."));
        return;
    }
    ui.horizontal(|ui| {
        for tab in InventoryTab::ALL {
            let selected = shell.inventory_tab == tab;
            if ui.selectable_label(selected, shell.tr.t(tab.title())).clicked() {
                shell.inventory_tab = tab;
            }
        }
    });
    ui.separator();
    match shell.inventory_tab {
        InventoryTab::Images => crate::image_table::images_part(shell, ui),
        InventoryTab::Sensors => sensors_part(shell, ui),
        InventoryTab::Files => files_part(shell, ui),
    }
}

fn sensors_part(shell: &mut Shell, ui: &mut Ui) {
    let t = |s| shell.tr.t(s);
    if let Some(problem) = &shell.sensors_problem {
        ui.label(problem.as_str());
        return;
    }
    let Some(sensors) = &shell.sensors else {
        ui.label(format!("{} {}", t("Sensors:"), t("not known")));
        return;
    };
    ui.label(format!("{} {}", t("Sensors:"), sensors.len()));
    if command_item(shell, ui, "sensors.set", "Edit sensors…") {
        shell.open_sensors(None);
        return;
    }
    let Some(sensors) = &shell.sensors else { return };
    let t = |s| shell.tr.t(s);
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        for s in sensors {
            ui.separator();
            ui.label(format!("{} ({}), {} {}", s.name, s.id, s.images, t("images")));
            ui.label(format!("{} {}", t("Start:"), s.start_source));
            let f = s.f_px.map_or_else(|| t("no focal length").to_string(), |f| format!("{f:.1} px"));
            ui.label(format!("{} {f}", t("f:")));
            let pixel = s
                .pixel_mm
                .map_or_else(|| t("not known").to_string(), |p| format!("{:.5} × {:.5} mm", p[0], p[1]));
            ui.label(format!("{} {pixel}", t("Pixel size:")));
            if let Some(why) = &s.no_focal {
                Mark::Info.line(ui, format!("{} {why}", t("No focal length:")));
            }
            for note in &s.notes {
                ui.label(format!("{} {note}", t("Note:")));
            }
            if !s.split_by.is_empty() {
                ui.label(format!("{} {}", t("Split by:"), s.split_by.join(", ")));
            }
        }
    });
}

fn files_part(shell: &mut Shell, ui: &mut Ui) {
    let total = shell.files.total;
    ui.label(format!("{} {}", shell.tr.t("Files:"), count_text(total)));
    if let Some(problem) = &shell.files.problem {
        ui.label(problem.as_str());
    }
    let rows = usize::try_from(total.unwrap_or(0)).unwrap_or(usize::MAX);
    let row_height = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
    let mut visible = 0..0;
    egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, row_height, rows, |ui, range| {
        visible = range.clone();
        for i in range {
            let Some(f) = shell.files.row(i as u64) else {
                ui.add_sized([ui.available_width(), row_height], egui::Label::new(shell.tr.t("…")));
                continue;
            };
            // The outcome is in the text too; the mark tells the images and the errors at a glance.
            let mark = match f.outcome.as_str() {
                "image" => Mark::Used,
                "error" => Mark::NotUsable,
                _ => Mark::SetAside,
            };
            let text = format!("{}  {}  {}: {}", f.root, f.path, shell.tr.t(&f.outcome), f.detail);
            ui.horizontal(|ui| {
                ui.set_height(row_height);
                mark.show(ui);
                ui.add(egui::Label::new(text).truncate());
            });
        }
    });
    if total.is_none() {
        visible = 0..1;
    }
    shell.want_files(visible.start as u64..visible.end as u64);
}

fn jobs_pane(shell: &mut Shell, ui: &mut Ui) {
    let Some(job) = shell.job.clone() else {
        ui.label(shell.tr.t("No job in this session."));
        return;
    };
    let id = job.job.clone().unwrap_or_else(|| shell.tr.t("not known").to_string());
    ui.label(format!("{} {id} ({})", shell.tr.t("Job"), job.command));
    match job.shown() {
        Some(r) => {
            let state = if job.running && job.result.is_none() {
                "running".to_string()
            } else {
                format!("{:?}", r.status).to_lowercase()
            };
            ui.label(format!("{} {state}", shell.tr.t("State:")));
            if job.result.is_none() {
                // The time of the whole run first, as in the progress window: "not known yet"
                // where there is no basis, never 0 (app subplan §6.5).
                let time = r.time.as_deref();
                let step = crate::progress::running_step(&r.stages, time);
                crate::progress::times(shell, ui, time.map_or(0, |t| t.used_ms), time, step.as_ref());
                if let Some(w) = &r.waiting {
                    ui.label(w.as_str());
                }
            }
            egui::Grid::new("pxc-stages").striped(true).show(ui, |ui| {
                for h in [
                    "Step",
                    "Outcome",
                    "Tasks",
                    "Committed",
                    "From the cache",
                    "Skipped",
                    "With failed attempts",
                    "Device",
                    "Reason",
                ] {
                    ui.label(shell.tr.t(h));
                }
                ui.end_row();
                for s in &r.stages {
                    ui.label(&s.step);
                    ui.label(&s.outcome);
                    ui.label(s.tasks.to_string());
                    ui.label(s.committed.to_string());
                    ui.label(s.hits.to_string());
                    ui.label(s.skipped.to_string());
                    ui.label(s.with_failed_attempts.to_string());
                    // Where the stage's tasks ran (`ran_on`: the CPU, a GPU device, or both).
                    ui.label(s.ran_on.as_deref().unwrap_or(""));
                    ui.label(s.reason.as_deref().unwrap_or(""));
                    ui.end_row();
                }
            });
            // The usable counts of the published products (`dense_cloud.points`, ...).
            let counts: Vec<String> =
                r.counts.iter().filter(|(k, _)| k.contains('.')).map(|(k, n)| format!("{k} {n}")).collect();
            if !counts.is_empty() {
                ui.label(format!("{} {}", shell.tr.t("Products:"), counts.join(", ")));
            }
            for reason in &r.reasons {
                ui.label(reason.as_str());
            }
            // An export's result names each file it published, with its real format.
            let raster = job.command == crate::stages::c13::RASTER_ENTRY.command;
            let asked = shell.export_format.as_deref().filter(|_| raster);
            for s in r.stages.iter().filter(|s| !s.files.is_empty()) {
                for line in crate::stages::c13::result_lines(asked, &s.files) {
                    ui.label(line);
                }
            }
            // The facts of each export (frame, shift, component, a part written or refused) and
            // the warnings of the job.
            for e in &r.exports {
                for (key, value) in &e.facts {
                    ui.label(format!("{}: {key}: {value}", e.step));
                }
            }
            for w in &r.warnings {
                ui.label(format!("{} {w}", shell.tr.t("Warning:")));
            }
        }
        None => {
            ui.label(format!("{} {}", shell.tr.t("State:"), shell.tr.t("not known")));
        }
    }
    ui.horizontal(|ui| {
        for (id, label) in [("job.pause", "Pause"), ("job.resume", "Continue"), ("job.cancel", "Cancel")] {
            if command_button(shell, ui, id, label) {
                shell.job_action(id);
            }
        }
        // What the next run of this job would run again, and why (plans/fv/platform.md
        // §5.16); it explains, it decides nothing.
        if command_item(shell, ui, "job.again", "What runs again") {
            shell.job_again();
        }
    });
    if let Some((job, line)) = &shell.again {
        ui.label(format!("{} {job}: {line}", shell.tr.t("Runs again:")));
    }
}

fn log_pane(shell: &mut Shell, ui: &mut Ui) {
    let word = |level| crate::log::word(level);
    ui.horizontal(|ui| {
        let level_name = shell.tr.t("Show from:");
        let label = ui.label(level_name);
        let level = egui::ComboBox::from_id_salt("pxc-log-level")
            .selected_text(shell.tr.t(word(shell.log.state.min_level)))
            .show_ui(ui, |ui| {
                for level in [Level::Info, Level::Warning, Level::Error] {
                    ui.selectable_value(&mut shell.log.state.min_level, level, shell.tr.t(word(level)));
                }
            })
            .response;
        name_field(level, &label, level_name);
        let filter_name = shell.tr.t("Filter:");
        let filter = ui.label(filter_name);
        let field = ui.text_edit_singleline(&mut shell.log.filter);
        name_field(field, &filter, filter_name);
        if ui.button(shell.tr.t("Copy shown messages")).clicked() {
            let text: Vec<String> =
                shell.log.shown().map(|m| format!("{}: {}", shell.tr.t(word(m.level)), m.message)).collect();
            ui.ctx().copy_text(text.join("\n"));
        }
    });
    // A console: oldest first, each message in its level's tone, following the newest.
    let events = shell.log.matching();
    let log = EventLog::new(&events, &shell.log.state).oldest_first();
    EventList::new(shell.tr.t("Messages").to_owned()).layout(EventListLayout::Console).show_items(
        ui,
        &log,
        &mut |_, icx| match log.event(icx.at) {
            Some(event) => event.console_row(&icx.words::<EventWords>(), icx.format()),
            None => ListRow::spacer(),
        },
    );
}

fn view_pane(shell: &mut Shell, ui: &mut Ui) {
    crate::view::show(shell, ui);
}

/// The dialogs are craft-ui's modal `Dialog`: a focus trap, Escape for Cancel, Enter for the
/// accept button.
fn modal<'a>(title: &str, buttons: impl IntoIterator<Item = FooterButton>) -> CraftDialog<'a> {
    CraftDialog::new(title.to_owned()).buttons(buttons)
}

/// The path of a File or Process menu action. The system's picker is the action's one dialog:
/// nothing is drawn while it is on its way, a chosen path runs, and Cancel cancels the action.
/// The typed-path dialog shows only when no picker can open (logged with its cause); there a
/// Browse that is cancelled leaves the dialog for a typed path.
fn path_window(shell: &mut Shell, ui: &mut Ui) {
    let Some((ask, mut text)) = shell.path_ask.take() else { return };
    if let Some(answer) = take_path_pick(shell, ui, ask) {
        shell.path_pick = None;
        let chosen = answer.paths();
        if !chosen.is_empty() {
            shell.path_typed = false;
            shell.paths_given(ask, chosen);
            return;
        }
        if let Picked::Unavailable(_) | Picked::Failed(_) = answer {
            shell.path_typed = true;
        } else if !shell.path_typed {
            return;
        }
    }
    if shell.path_pick.is_some() && !shell.path_typed {
        shell.path_ask = Some((ask, text));
        return;
    }
    shell.path_typed = true;
    let mut open = true;
    let tr = &shell.tr;
    let buttons = [
        FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept),
        FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel),
    ];
    let mut browse = false;
    let shown = modal(tr.t(ask.title()), buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        let prompt = tr.t(ask.prompt());
        ui.label(prompt);
        // The row reports Browse; the shell files the picker itself, so a pick of several
        // photo files keeps every path (the row would keep the first).
        browse = PathRow::new(prompt.to_owned(), Bind::bound(&mut text)).show(ui).browse;
    });
    if browse && shell.path_pick.is_none() {
        shell.path_pick = Some(PathPick::Wanted);
    }
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.path_pick = None;
            shell.path_typed = false;
            shell.path_given(ask, &text);
        }
        (_, true) => {
            shell.path_pick = None;
            shell.path_typed = false;
        }
        (_, false) => shell.path_ask = Some((ask, text)),
    }
}

/// Files the picker of the path asked for when it is wanted, and takes its answer when it has
/// come. A picker that cannot open is logged with its cause. A window with no file service
/// drops the pick, so the typed-path dialog shows.
fn take_path_pick(shell: &mut Shell, ui: &Ui, ask: PathAsk) -> Option<Picked> {
    let Some(host) = crate::paths::host(ui) else {
        shell.path_pick = None;
        return None;
    };
    let files = host.files();
    match shell.path_pick? {
        PathPick::Wanted => {
            shell.path_pick = Some(PathPick::Waiting(files.pick(ask.request())));
            None
        }
        PathPick::Waiting(id) => {
            let answer = files.take_answer(id)?;
            if let Picked::Unavailable(cause) | Picked::Failed(cause) = &answer {
                let reason = format!("No file dialog can open ({cause}): type or paste the path.");
                shell.log.push(Level::Warning, format!("{}: {reason}", ask.command()));
            }
            Some(answer)
        }
    }
}

fn dialog_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.dialog.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let blocked = dialog.blocked(&shell.products);
    let run = if !dialog.errors.is_empty() {
        run.disabled_reason(tr.t("A value is not valid; the field says why.").to_owned())
    } else if let Some(reason) = blocked.first() {
        run.disabled_reason(reason.clone())
    } else if let Some(reason) = dialog.estimate.as_ref().and_then(Preflight::refusal) {
        // The job system would refuse the start (a shortfall, a missing capability).
        run.disabled_reason(reason)
    } else {
        run
    };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t(dialog.entry.label), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr, &shell.products));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.dialog = Some(dialog);
            shell.run_dialog();
        }
        (_, true) => {}
        (_, false) => {
            shell.dialog = Some(dialog);
            shell.refresh_estimate();
        }
    }
}

/// The confidence threshold dialog (C7): Save sends `threshold.save` at the revision the dialog
/// read; a value that the rule refuses disables Save with its reason.
fn threshold_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.threshold.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let save = FooterButton::new(tr.t("Save").to_owned(), DialogRole::Accept);
    let save = match dialog.value() {
        Ok(_) => save,
        Err(reason) => save.disabled_reason(reason),
    };
    let buttons = [save, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t("Confidence threshold"), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.threshold = Some(dialog);
            shell.save_threshold();
        }
        (_, true) => {}
        (_, false) => {
            shell.threshold = Some(dialog);
            shell.threshold_edited();
        }
    }
}

/// "Clean up project": the size that a clean-up frees, from a dry run, before Remove confirms
/// it; Remove is disabled with its reason while the scan runs or when nothing can go.
fn cleanup_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(dialog) = shell.cleanup.take() else { return };
    if dialog.counts.is_none() && dialog.refusal.is_none() {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    }
    let mut open = true;
    let tr = &shell.tr;
    let remove = FooterButton::new(tr.t("Remove").to_owned(), DialogRole::Accept);
    let remove = match dialog.blocked() {
        Some(why) => remove.disabled_reason(tr.t(&why).to_owned()),
        None => remove,
    };
    let buttons = [remove, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t("Clean up project"), buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        for line in dialog.lines() {
            ui.label(tr.t(&line));
        }
    });
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => shell.run_cleanup(),
        (_, true) => {}
        (_, false) => shell.cleanup = Some(dialog),
    }
}

/// "Use the changed photos": the photos it takes and the estimate of what computes again, read
/// before OK; OK is disabled, with its reason, until both are read, and when the engine would
/// refuse.
fn use_changed_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(dialog) = shell.use_changed.take() else { return };
    if dialog.preflight.is_none() {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    }
    let mut open = true;
    let tr = &shell.tr;
    let ok = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let ok = match dialog.blocked() {
        Some(why) => ok.disabled_reason(tr.t(&why).to_owned()),
        None => ok,
    };
    let buttons = [ok, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t("Use the changed photos"), buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        ui.label(tr.t(
            "The photos marked \"source changed\" have other bytes at their path now. OK takes the new bytes: \
             the next run computes again what came from them. A running job keeps the bytes it read.",
        ));
        let which = if dialog.images.is_empty() {
            tr.t("Photos: every photo marked \"source changed\"").to_string()
        } else {
            format!("{} {}", tr.t("Photos:"), dialog.images.join(", "))
        };
        ui.label(which);
        for note in &dialog.notes {
            ui.label(note);
        }
        crate::dialog::show_preflight(ui, tr, dialog.preflight.as_ref());
    });
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.use_changed = Some(dialog);
            shell.run_use_changed();
        }
        (_, true) => {}
        (_, false) => shell.use_changed = Some(dialog),
    }
}

/// "Run pipeline file": the file's steps with their switches and the estimate of the run; Run is
/// disabled, with its reason, when the file is refused or the estimate says the start would be.
fn pipeline_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.pipeline.take() else { return };
    if dialog.preflight.is_none() {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    }
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("Run").to_owned(), DialogRole::Accept);
    let run = match dialog.blocked() {
        Some(why) => run.disabled_reason(why),
        None => run,
    };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t("Run pipeline file"), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.pipeline = Some(dialog);
            shell.run_pipeline();
        }
        (_, true) => {}
        (_, false) => {
            shell.pipeline = Some(dialog);
            shell.refresh_pipeline_estimate();
        }
    }
}

/// The Preferences dialog: OK puts its values in force (a GPU setting applies to the next job),
/// Cancel keeps the ones in force. A report on its way is taken also while it is closed.
fn prefs_window(shell: &mut Shell, ui: &mut Ui) {
    shell.preferences.poll();
    if let Some(notice) = shell.preferences.appearance.take_notice() {
        let text = shell.tr.t(&notice).to_string();
        shell.log.push(Level::Warning, text);
    }
    if shell.preferences.testing() {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
    }
    if shell.preferences.dialog.is_none() {
        return;
    }
    let mut open = true;
    let tr = &shell.tr;
    let ok = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let ok = match shell.preferences.refusal() {
        Some(reason) => ok.disabled_reason(reason),
        None => ok,
    };
    let buttons = [ok, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let preferences = &mut shell.preferences;
    let shown = modal(tr.t("Preferences"), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| preferences.show(ui, tr));
    // "OK and clean up project…", "OK and edit keyboard shortcuts…": OK, then that dialog.
    let next = shell.preferences.dialog.as_mut().and_then(|d| d.next.take());
    if shown.picked == Some(0) || (next.is_some() && shell.preferences.refusal().is_none()) {
        if shell.preferences.accept() {
            let memory = shell.preferences.gpu_memory.map_or_else(
                || shell.tr.t("measured").to_string(),
                |b| format!("{:.1} GiB", b as f64 / f64::from(1u32 << 30)),
            );
            let text = format!(
                "{} {}, {} {memory} ({})",
                shell.tr.t("GPU setting:"),
                shell.preferences.gpu,
                shell.tr.t("GPU memory:"),
                shell.tr.t("applies to the next job")
            );
            shell.log.push(Level::Info, text);
        }
        // A value that is not valid keeps the dialog open, and no other opens.
        if shell.preferences.dialog.is_none() {
            match next {
                Some(PrefsNext::CleanUp) => shell.open_cleanup(),
                Some(PrefsNext::Shortcuts) => {
                    if let Some(keymap) = craft_ui::runtime::commands::keymap(ui.ctx()) {
                        let state = craft_menu::shortcuts::DialogState::new();
                        shell.shortcuts = Some(((*keymap).clone(), state));
                    }
                }
                None => {}
            }
        }
    } else if shown.closed.is_some() || !open {
        shell.preferences.dialog = None;
    }
}

/// The keyboard shortcuts dialog (craft-menu) over a copy of the window's keymap: OK keeps the
/// user's keys, which the app saves and gives the runtime; Cancel keeps those in force.
fn shortcuts_window(shell: &mut Shell, ui: &mut Ui) {
    let Some((mut keymap, mut state)) = shell.shortcuts.take() else { return };
    let shown = craft_menu::shortcuts::ShortcutsDialog::new(&mut keymap).show(ui, &mut state);
    if matches!(shown.outcome, Some(craft_menu::shortcuts::Outcome::Ok)) {
        shell.key_overrides = Arc::new(keymap.overrides().clone());
    }
    if state.is_open() {
        shell.shortcuts = Some((keymap, state));
    }
}

/// The dialog of the work volume numbers (C4): OK sends `work_volume.set`; it is disabled, with
/// its reason, until the numbers are read and complete.
fn volume_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.volume_dialog.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let run = match dialog.blocked() {
        None => run,
        Some(reason) => run.disabled_reason(tr.t(&reason).to_owned()),
    };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t(crate::stages::c04::VOLUME_LABEL), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.volume_dialog = Some(dialog);
            shell.run_work_volume();
        }
        (_, true) => {}
        (_, false) => {
            let ask = dialog.ask.take();
            shell.volume_dialog = Some(dialog);
            if ask.is_some() {
                shell.ask_volume_dialog(ask);
            }
        }
    }
}

/// The dialog "Turn model frame by numbers" (C4): OK sends `model_frame.orient`; it is disabled,
/// with its reason, until an angle changed or the reset is chosen.
fn orient_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.orient_dialog.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let run = match dialog.blocked() {
        None => run,
        Some(reason) => run.disabled_reason(tr.t(&reason).to_owned()),
    };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t(crate::stages::c04::ORIENT_LABEL), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.orient_dialog = Some(dialog);
            shell.run_orient();
        }
        (_, true) => {}
        (_, false) => shell.orient_dialog = Some(dialog),
    }
}

/// The sensors dialog: its action button sends the command of the part shown, enabled by the
/// command's rule and the dialog's own checks (a merge of two models or image sizes is
/// refused with the reason); Close closes it.
fn sensors_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.sensors_dialog.take() else { return };
    let mut open = true;
    let sensors = shell.sensors.clone().unwrap_or_default();
    let id = match dialog.part {
        crate::sensors::SensorPart::Setup => "sensors.set",
        crate::sensors::SensorPart::Split => "sensors.split",
        crate::sensors::SensorPart::Merge => "sensors.merge",
        crate::sensors::SensorPart::Assign => "sensors.assign",
    };
    let project = shell.project.clone().unwrap_or_default();
    let blocked = shell.enabled(id).err().or_else(|| dialog.command(&project, &sensors, String::new()).err());
    let tr = &shell.tr;
    let buttons = [FooterButton::new(tr.t("Close").to_owned(), DialogRole::Cancel)];
    let mut act = false;
    let shown = modal(tr.t("Sensors"), buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        act = dialog.show(ui, tr, &sensors, blocked.as_deref());
    });
    if shown.picked.is_some() || shown.closed.is_some() || !open {
        return;
    }
    shell.sensors_dialog = Some(dialog);
    if act {
        shell.run_sensors();
    }
}

/// The mask import dialog: Import sends `images.masks` with the folder and the pattern; "Clear
/// masks" removes the import.
fn masks_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.masks_dialog.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("Import").to_owned(), DialogRole::Accept);
    let rule = shell.enabled("images.masks").err();
    let run = match rule.as_deref().or(dialog.blocked()) {
        None => run,
        Some(reason) => run.disabled_reason(tr.t(reason).to_owned()),
    };
    let clear = FooterButton::new(tr.t("Clear masks").to_owned(), DialogRole::Other);
    let clear = match rule.as_deref() {
        None => clear,
        Some(reason) => clear.disabled_reason(tr.t(reason).to_owned()),
    };
    let buttons = [run, clear, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t("Import masks"), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.masks_dialog = Some(dialog);
            shell.run_masks(false);
        }
        (Some(1), _) => {
            shell.masks_dialog = Some(dialog);
            shell.run_masks(true);
        }
        (_, true) => {}
        (_, false) => shell.masks_dialog = Some(dialog),
    }
}

/// The point export dialog (C11): Export sends `points.export`; it is disabled, with its reason,
/// while there is no dense cloud or no valid folder.
fn export_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.export.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let run = match dialog.blocked() {
        None => run,
        Some(reason) => run.disabled_reason(tr.t(&reason).to_owned()),
    };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t(crate::stages::c11::LABEL), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.export = Some(dialog);
            shell.run_export();
        }
        (_, true) => {}
        (_, false) => shell.export = Some(dialog),
    }
}

/// The plan-view orthomosaic dialog (C10): Run sends `orthomosaic.make`; it is disabled, with
/// its reason, while there is no surface or the pixel size is not valid.
fn ortho_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.ortho.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let run = match dialog.blocked() {
        None => run,
        Some(reason) => run.disabled_reason(tr.t(&reason).to_owned()),
    };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t(crate::stages::c10::LABEL), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.ortho = Some(dialog);
            shell.run_ortho();
        }
        (_, true) => {}
        (_, false) => shell.ortho = Some(dialog),
    }
}

/// The export dialog of C13: Export sends its command; it is disabled, with its reasons, while
/// a value is refused, the input is missing, or the folder is not valid.
fn file_export_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(mut dialog) = shell.file_export.take() else { return };
    let mut open = true;
    let tr = &shell.tr;
    let run = FooterButton::new(tr.t("OK").to_owned(), DialogRole::Accept);
    let blocked = dialog.blocked(&shell.products);
    let run = if blocked.is_empty() { run } else { run.disabled_reason(blocked.join("; ")) };
    let buttons = [run, FooterButton::new(tr.t("Cancel").to_owned(), DialogRole::Cancel)];
    let products = &shell.products;
    let shown = modal(tr.t(dialog.export.entry.label), buttons)
        .opened(Bind::bound(&mut open))
        .show(ui, |ui, _| dialog.show(ui, tr, products));
    match (shown.picked, shown.closed.is_some() || !open) {
        (Some(0), _) => {
            shell.file_export = Some(dialog);
            shell.run_file_export();
        }
        (_, true) => {}
        (_, false) => shell.file_export = Some(dialog),
    }
}

/// The close question during a job: keep the window open, pause the job and close, or cancel
/// the job and close. The window closes only when the pause or the cancel is durable.
/// A Help page ([`crate::menus::HelpPage`]): lines of text, closed with its button or Escape.
/// The result of "Locate photos" (`images.relink`): the images found with their new place, those
/// not found (no file in the folder has their content), and those not checked with the reason.
/// The project already points at the found ones; Close closes the window.
fn relink_window(shell: &mut Shell, ui: &mut Ui) {
    let Some(report) = shell.relink.clone() else { return };
    let tr = &shell.tr;
    let mut open = true;
    let buttons = [FooterButton::new(tr.t("Close").to_owned(), DialogRole::Cancel)];
    let shown = modal(tr.t("Locate photos"), buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        ui.label(format!("{} {}", tr.t("Folder:"), report.folder));
        let lists: [(&str, Vec<String>); 3] = [
            ("Found", report.found.iter().map(|(l, p)| format!("{l}: {p}")).collect()),
            ("Not found", report.not_found.clone()),
            ("Not checked", report.not_checked.iter().map(|(l, why)| format!("{l}: {why}")).collect()),
        ];
        for (title, lines) in lists {
            egui::CollapsingHeader::new(format!("{} ({})", tr.t(title), lines.len()))
                .default_open(!lines.is_empty())
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().id_salt(title).max_height(160.0).show(ui, |ui| {
                        for line in &lines {
                            ui.label(line.as_str());
                        }
                    });
                });
        }
    });
    if shown.picked.is_some() || shown.closed.is_some() || !open {
        shell.relink = None;
    }
}

/// A Help page. The Commands page is the command list: every registered command with its
/// summary, and "Open…" on a command whose dialog has no menu item (matching or orientation
/// alone), which gives the entry to open.
fn help_window(shell: &Shell, help: &mut Option<HelpPage>, ui: &mut Ui) -> Option<&'static StageUi> {
    let page = (*help)?;
    let mut open_entry = None;
    let tr = &shell.tr;
    let title = match page {
        HelpPage::Navigation => tr.t("Mouse and keys of the 3D view"),
        HelpPage::Commands => tr.t("Commands"),
    };
    let mut open = true;
    let buttons = [FooterButton::new(tr.t("Close").to_owned(), DialogRole::Cancel)];
    let shown = modal(title, buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        for (line, summary) in crate::menus::help_lines(page, shell.navigation) {
            if summary.is_empty() {
                ui.label(tr.t(&line));
                continue;
            }
            let listed = (page == HelpPage::Commands)
                .then(|| crate::menus::command_list_entry(shell, &line))
                .flatten();
            ui.horizontal_wrapped(|ui| {
                if let Some(entry) = listed {
                    let label = format!("{}…", tr.t(entry.label));
                    if command_item(shell, ui, entry.command, &label) {
                        open_entry = Some(entry);
                    }
                }
                ui.label(format!("{line}: {}", tr.t(&summary)));
            });
        }
    });
    if shown.picked.is_some() || shown.closed.is_some() || !open {
        *help = None;
    }
    open_entry
}

fn close_window(shell: &mut Shell, ui: &mut Ui) {
    let state = shell.close.state;
    if !matches!(state, CloseState::Asking | CloseState::Pausing | CloseState::Cancelling) {
        return;
    }
    let tr = &shell.tr;
    let mut open = true;
    let choice = if state == CloseState::Asking {
        let buttons = [
            FooterButton::new(tr.t("Keep the window open").to_owned(), DialogRole::Cancel),
            FooterButton::new(tr.t("Pause the job and close").to_owned(), DialogRole::Other),
            FooterButton::new(tr.t("Cancel the job and close").to_owned(), DialogRole::Other),
        ];
        let shown =
            modal(tr.t("Close the window"), buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
                ui.label(tr.t("A job runs. The window can close only when the job is paused or cancelled."));
            });
        match shown.picked {
            Some(1) => Some(CloseChoice::PauseAndClose),
            Some(2) => Some(CloseChoice::CancelAndClose),
            _ if shown.closed.is_some() || !open => Some(CloseChoice::KeepOpen),
            _ => None,
        }
    } else {
        // No button: the window waits for the durable record, and Escape does not undo it.
        modal(tr.t("Close the window"), []).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
            ui.label(tr.t("Waiting until the job system has recorded it…"));
        });
        None
    };
    if let Some(choice) = choice {
        shell.close.choose(choice);
        match choice {
            CloseChoice::PauseAndClose => shell.job_action("job.pause"),
            CloseChoice::CancelAndClose => shell.job_action("job.cancel"),
            CloseChoice::KeepOpen => {}
        }
    }
}
