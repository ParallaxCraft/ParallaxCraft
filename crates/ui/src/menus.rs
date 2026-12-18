//! The menu bar, its keys and the toolbar (app subplan §6.5 "Menus", §6.5 "Keymap"; facts UI-001,
//! UI-013, UI-039, UI-064).
//!
//! The menus are a craft-menu model ([`bar`]): craft-menu lays them out per platform (the macOS
//! system bar, the in-window bar of Windows, Linux and the web, mnemonics) and shows the
//! shortcuts that craft-keymap gives each command. Every item and key is an [`Action`] with one
//! command id ([`Action::command`]); a chosen item or a pressed key comes back as that command,
//! and [`crate::Window::run_commands`] runs it. The same actions make the app's key catalog
//! ([`catalog`]): the default keys of the 3D view, which the user can change.
//!
//! The menus follow the reference's order and places, in our own words:
//!
//! - **File**: the project actions, then **Export** with one item per export step (every stage
//!   entry whose command ends in `.export`, and the export dialogs of C11 and C13).
//! - **View**: one switch per pane (UI-001: a view menu toggles each), the default arrangement,
//!   the view actions of the 3D view with their keys, and its navigation mode (Classic or Craft).
//! - **Process**: adding photos first, then every step that makes a product, in processing order
//!   (UI-013), then running a pipeline file (the reference keeps its batch run in this menu too).
//! - **Tools**: the steps that change a product that exists (the confidence threshold of a dense
//!   cloud, the decimation of a surface), as in the reference; then what the store keeps: the
//!   pin of the selected product (also in the tree's context menu) and "Clean up project…",
//!   which shows the size it frees before it removes anything.
//! - **Help**: the mouse and keys of the 3D view, and the commands with their summaries.
//!
//! A menu with no finished item is not shown (D12.2): there is no Edit menu until an edit
//! command exists. Each item is enabled by the registry's rule and gives the reason as its
//! tooltip when it is not (the reference does not say why; we do, app subplan §6.5 "Enabled
//! state").

use craft_keymap::{Binding, CommandDef, CommandRef, Scope};
use craft_menu::{Item, MenuBar, MenuRole, Node};
use craft_ui::bars::{Bar, BarItem, BarItems, BarKind};
use craft_ui::contract::{Props as _, Show as _, ShowContainer as _};
use craft_ui::runtime::commands::{AppCatalog, CommandState, CommandStates};
use craft_ui::style::GlyphRole;
use egui::Ui;

use crate::navigate::AxisView;
use crate::panes::Pane;
use crate::shell::{PathAsk, Shell};
use crate::stages::StageUi;
use crate::stages::c13::Export;
use parallaxcraft_commands::view::{PointColour, SurfaceDisplay};

/// The commands of stage entries that go in the Tools menu: they change a product that exists.
/// A new stage entry of that kind adds its command here.
pub const TOOLS: &[&str] = &["surface.decimate"];

/// The commands of stage entries that have no menu item: the command list (Help, "Commands…")
/// opens their dialogs. Matching and orientation alone are there, since "Orient images" in the
/// Process menu runs both (app subplan §2.1 W1 step 4, D36).
pub const COMMAND_LIST: &[&str] = &["images.match", "images.orient"];

/// The stage entry of a command that the command list opens: one with no menu item.
pub fn command_list_entry(shell: &Shell, id: &str) -> Option<&'static StageUi> {
    shell.entries.iter().copied().find(|e| e.command == id && menu_of(e) == Menu::CommandList)
}

/// The menu of a stage entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Menu {
    Export,
    Process,
    Tools,
    /// No menu item: the command list only.
    CommandList,
}

/// Where the menu bar puts a stage entry.
pub fn menu_of(entry: &StageUi) -> Menu {
    if entry.command.ends_with(".export") {
        Menu::Export
    } else if TOOLS.contains(&entry.command) {
        Menu::Tools
    } else if COMMAND_LIST.contains(&entry.command) {
        Menu::CommandList
    } else {
        Menu::Process
    }
}

/// A page of the Help menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpPage {
    /// The mouse and keys of the 3D view.
    Navigation,
    /// The registered commands with their summaries.
    Commands,
}

/// What a menu item or a key does.
#[derive(Clone, Copy)]
pub enum Action {
    /// A path action of the File or Process menu: the system's picker opens.
    Path(PathAsk),
    /// The dialog of a stage entry.
    Entry(&'static StageUi),
    /// The point export dialog (C11).
    PointExport,
    /// A file export dialog (C12, C13).
    FileExport(&'static Export),
    /// The orthomosaic dialog (C10).
    Ortho,
    /// The confidence threshold dialog (C7).
    Threshold,
    /// The work volume of C4 by its numbers: a box that exists, not step parameters.
    WorkVolume,
    /// The sensors dialog: split, merge, assign, and the calibration setup of a sensor.
    Sensors,
    /// The mask import dialog.
    Masks,
    /// Show or hide the work volume box in the 3D view.
    VolumeBox,
    /// Edit the work volume box with handles in the 3D view (a switch).
    EditBox,
    /// The turn of the model frame by angles (C4, `model_frame.orient`): its dialog.
    OrientFrame,
    /// Make the current view this axis view of the model frame (`model_frame.orient`).
    FrameFromView(AxisView),
    /// The rotate tool of the model frame in the 3D view (a switch).
    TurnFrame,
    /// Colour the points of the shown dense clouds by a display mode (a choice).
    PointColour(PointColour),
    /// Draw the faces of the shown surfaces in a display mode (a choice).
    SurfaceDisplay(SurfaceDisplay),
    /// The section cut of the 3D view, through its target facing the view (a switch).
    Cut,
    /// Move the section cut to the target, facing the view as it is now.
    CutToView,
    /// The inside view of the 3D view (a switch).
    Inside,
    /// Show or hide a pane.
    Pane(Pane),
    /// Put back the default arrangement of the panes.
    DefaultLayout,
    /// Frame every shown product in the 3D view.
    ShowAll,
    /// An axis view of the 3D view.
    Axis(AxisView),
    /// Show the product selected in the project tree, alone in its view.
    ShowSelected,
    /// Add the product selected in the project tree to the 3D view, beside the products shown.
    AddSelected,
    /// The navigation mode of the 3D view (a choice: the item of the mode in use is checked).
    Navigation(crate::navigate::Mode),
    /// A Help page.
    Help(HelpPage),
    /// The Preferences dialog (the GPU page, [`crate::prefs`]).
    Preferences,
    /// Pin the product selected in the project tree, or take its pin away (a switch).
    Pin,
    /// Make the product selected in the project tree current for its kind
    /// (`products.make_current`, an edit).
    MakeCurrent,
    /// The dialog "Clean up project".
    CleanUp,
    /// The dialog "Use the changed photos" (`images.use_changed`): every photo marked "source
    /// changed".
    UseChanged,
    /// "Check this workstation" (`doctor`; its report goes to the log).
    Doctor,
}

impl std::fmt::Debug for Action {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Action({})", self.command().key())
    }
}

impl Action {
    /// The command the item fires and the key runs. A step's dialog has its registered command;
    /// the window's own actions have ids of their own.
    pub fn command(self) -> CommandRef {
        let id = match self {
            Action::Path(PathAsk::NewProject) => "file.new_project",
            Action::Path(PathAsk::OpenProject) => "file.open_project",
            Action::Path(PathAsk::AddPhotos) => "process.add_photos",
            Action::Path(PathAsk::AddPhotoFiles) => "process.add_photo_files",
            Action::Path(PathAsk::LocatePhotos) => "process.locate_photos",
            Action::Path(PathAsk::RunPipeline) => "process.run_pipeline",
            Action::Path(PathAsk::DoctorBundle) => "help.doctor_bundle",
            Action::Entry(entry) => entry.command,
            Action::PointExport => crate::stages::c11::COMMAND,
            Action::FileExport(export) => export.entry.command,
            Action::Ortho => crate::stages::c10::COMMAND,
            Action::Threshold => crate::stages::c07::COMMAND,
            Action::WorkVolume => crate::stages::c04::VOLUME_COMMAND,
            Action::Sensors => "tools.sensors",
            Action::Masks => "file.import_masks",
            Action::VolumeBox => "view.work_volume_box",
            Action::EditBox => "view.edit_work_volume",
            Action::OrientFrame => crate::stages::c04::ORIENT_COMMAND,
            Action::FrameFromView(AxisView::Front) => "tools.frame_from_view.front",
            Action::FrameFromView(AxisView::Back) => "tools.frame_from_view.back",
            Action::FrameFromView(AxisView::Right) => "tools.frame_from_view.right",
            Action::FrameFromView(AxisView::Left) => "tools.frame_from_view.left",
            Action::FrameFromView(AxisView::Top) => "tools.frame_from_view.top",
            Action::FrameFromView(AxisView::Bottom) => "tools.frame_from_view.bottom",
            Action::TurnFrame => "view.turn_model_frame",
            Action::PointColour(PointColour::Colour) => "view.points_by_colour",
            Action::PointColour(PointColour::Confidence) => "view.points_by_confidence",
            Action::PointColour(PointColour::Height) => "view.points_by_height",
            Action::SurfaceDisplay(SurfaceDisplay::Plain) => "view.surface_plain",
            Action::SurfaceDisplay(SurfaceDisplay::Shaded) => "view.surface_shaded",
            Action::SurfaceDisplay(SurfaceDisplay::Wire) => "view.surface_wire",
            Action::Cut => "view.section_cut",
            Action::CutToView => "view.section_cut_to_view",
            Action::Inside => "view.inside",
            Action::Pane(pane) => {
                return CommandRef::with_params("view.pane", serde_json::json!({ "pane": pane }));
            }
            Action::DefaultLayout => "view.default_layout",
            Action::ShowAll => "view.show_all",
            Action::Axis(AxisView::Front) => "view.front",
            Action::Axis(AxisView::Back) => "view.back",
            Action::Axis(AxisView::Right) => "view.right",
            Action::Axis(AxisView::Left) => "view.left",
            Action::Axis(AxisView::Top) => "view.top",
            Action::Axis(AxisView::Bottom) => "view.bottom",
            Action::ShowSelected => "view.show_selected",
            Action::AddSelected => "view.add_selected",
            Action::Navigation(crate::navigate::Mode::Classic) => "view.navigation.classic",
            Action::Navigation(crate::navigate::Mode::Craft) => "view.navigation.craft",
            Action::Help(HelpPage::Navigation) => "help.navigation",
            Action::Help(HelpPage::Commands) => "help.commands",
            Action::Preferences => "tools.preferences",
            Action::Pin => "products.pin",
            Action::MakeCurrent => "products.make_current",
            Action::CleanUp => "project.clean",
            Action::UseChanged => "process.use_changed_photos",
            Action::Doctor => "help.doctor",
        };
        CommandRef::new(id)
    }

    /// The item's label, in English (the menus translate it).
    fn label(self) -> String {
        match self {
            Action::Path(ask) => format!("{}…", ask.title()),
            Action::Entry(entry) => dialog_label(entry.label),
            Action::PointExport => crate::stages::c11::LABEL.into(),
            Action::FileExport(export) => export.entry.label.into(),
            Action::Ortho => crate::stages::c10::LABEL.into(),
            Action::Threshold => crate::stages::c07::LABEL.into(),
            Action::WorkVolume => dialog_label(crate::stages::c04::VOLUME_LABEL),
            Action::Sensors => "Sensors…".into(),
            Action::Masks => "Import masks…".into(),
            Action::VolumeBox => "Work volume box".into(),
            Action::EditBox => "Edit work volume box".into(),
            Action::OrientFrame => dialog_label(crate::stages::c04::ORIENT_LABEL),
            Action::FrameFromView(AxisView::Front) => "Current view as front".into(),
            Action::FrameFromView(AxisView::Back) => "Current view as back".into(),
            Action::FrameFromView(AxisView::Right) => "Current view as right".into(),
            Action::FrameFromView(AxisView::Left) => "Current view as left".into(),
            Action::FrameFromView(AxisView::Top) => "Current view as top".into(),
            Action::FrameFromView(AxisView::Bottom) => "Current view as bottom".into(),
            Action::TurnFrame => "Turn model frame".into(),
            Action::PointColour(PointColour::Colour) => "Colour".into(),
            Action::PointColour(PointColour::Confidence) => "Confidence".into(),
            Action::PointColour(PointColour::Height) => "Height".into(),
            Action::SurfaceDisplay(SurfaceDisplay::Plain) => "Plain".into(),
            Action::SurfaceDisplay(SurfaceDisplay::Shaded) => "Shaded".into(),
            Action::SurfaceDisplay(SurfaceDisplay::Wire) => "Wire".into(),
            Action::Cut => "Section cut".into(),
            Action::CutToView => "Move section cut to the view".into(),
            Action::Inside => "Inside view".into(),
            Action::Pane(pane) => pane.title().into(),
            Action::DefaultLayout => "Default pane layout".into(),
            Action::ShowAll => "Show all".into(),
            Action::Axis(AxisView::Front) => "Front view".into(),
            Action::Axis(AxisView::Back) => "Back view".into(),
            Action::Axis(AxisView::Right) => "Right view".into(),
            Action::Axis(AxisView::Left) => "Left view".into(),
            Action::Axis(AxisView::Top) => "Top view".into(),
            Action::Axis(AxisView::Bottom) => "Bottom view".into(),
            Action::ShowSelected => "Show the selected product".into(),
            Action::AddSelected => "Add the selected product to the view".into(),
            Action::Navigation(mode) => mode.label().into(),
            Action::Help(HelpPage::Navigation) => "Mouse and keys of the 3D view…".into(),
            Action::Help(HelpPage::Commands) => "Commands…".into(),
            Action::Preferences => "Preferences…".into(),
            Action::Pin => "Pin the selected product".into(),
            Action::MakeCurrent => "Make the selected product current".into(),
            Action::CleanUp => "Clean up project…".into(),
            Action::UseChanged => "Use the changed photos…".into(),
            Action::Doctor => "Check this workstation".into(),
        }
    }

    /// The icon of the action ([`crate::icons`]): its menu item, its toolbar button and its row
    /// in a context menu show it. A pane switch has the pane's icon; a navigation mode has none
    /// (only the menu lists the modes, and it marks the one in use).
    pub fn icon(self) -> Option<&'static str> {
        match self {
            Action::Pane(pane) => Some(crate::icons::of_pane(pane)),
            _ => crate::icons::of_command(&self.command().key_text()),
        }
    }

    /// The default key (app subplan §6.5 "Keymap": the 3D view's keys follow UI-006; Cmd is Ctrl
    /// off macOS).
    fn default_key(self) -> Option<&'static str> {
        match self {
            Action::ShowAll => Some("0"),
            Action::Axis(AxisView::Front) => Some("1"),
            Action::Axis(AxisView::Back) => Some("Cmd+1"),
            Action::Axis(AxisView::Right) => Some("3"),
            Action::Axis(AxisView::Left) => Some("Cmd+3"),
            Action::Axis(AxisView::Top) => Some("7"),
            Action::Axis(AxisView::Bottom) => Some("Cmd+7"),
            Action::EditBox => Some("B"),
            Action::TurnFrame => Some("R"),
            Action::Cut => Some("C"),
            Action::Inside => Some("I"),
            _ => None,
        }
    }

    /// The registered command whose enabled rule the item follows, if any.
    fn registered(self) -> Option<&'static str> {
        match self {
            Action::Path(ask) => Some(ask.command()),
            Action::Entry(entry) => Some(entry.command),
            Action::PointExport => Some(crate::stages::c11::COMMAND),
            Action::FileExport(export) => Some(export.entry.command),
            Action::Ortho => Some(crate::stages::c10::COMMAND),
            Action::Threshold => Some(crate::stages::c07::COMMAND),
            Action::WorkVolume => Some(crate::stages::c04::VOLUME_COMMAND),
            Action::Sensors => Some("sensors.set"),
            Action::Masks => Some("images.masks"),
            Action::Pin => Some("products.pin"),
            Action::MakeCurrent => Some("products.make_current"),
            Action::CleanUp => Some("project.clean"),
            Action::UseChanged => Some("images.use_changed"),
            Action::Doctor => Some("doctor"),
            _ => None,
        }
    }

    /// Whether the action can run now, or the reason it cannot (in English).
    pub fn enabled(self, shell: &Shell) -> Result<(), String> {
        if let Some(id) = self.registered() {
            shell.enabled(id)?;
            if matches!(self, Action::Pin) && shell.selected.is_none() {
                return Err("Select a product in the project tree.".into());
            }
            if matches!(self, Action::MakeCurrent)
                && let Some(why) = shell.make_current_refusal()
            {
                return Err(why);
            }
            return Ok(());
        }
        match self {
            Action::ShowAll | Action::Axis(_) | Action::Cut | Action::Inside if shell.layers.is_empty() => {
                Err("No product is shown in the 3D view.".into())
            }
            Action::CutToView if shell.view.cut.is_none() => Err("The view has no section cut.".into()),
            Action::PointColour(by) => shell.point_mode_refusal(by).map_or(Ok(()), Err),
            Action::SurfaceDisplay(_) => shell.surface_mode_refusal().map_or(Ok(()), Err),
            Action::OrientFrame | Action::FrameFromView(_) | Action::TurnFrame => {
                shell.orient_refusal().map_or(Ok(()), Err)
            }
            Action::EditBox => {
                shell.enabled(crate::stages::c04::VOLUME_COMMAND)?;
                match shell.view_box() {
                    Some(_) => Ok(()),
                    None => Err("The 3D view shows no work volume box.".into()),
                }
            }
            Action::ShowSelected | Action::AddSelected if !selected_can_show(shell) => {
                Err("Select a product with a view in the project tree.".into())
            }
            _ => Ok(()),
        }
    }

    /// Whether a switch, or a choice among modes, is on; `None` for an action that is neither.
    /// `shown` says whether a pane is shown.
    fn checked(self, shell: &Shell, shown: &dyn Fn(&Pane) -> bool) -> Option<bool> {
        Some(match self {
            Action::Pane(pane) => shown(&pane),
            Action::VolumeBox => shell.volumes.show_box,
            Action::EditBox => shell.box_edit,
            Action::TurnFrame => shell.frame_turn,
            Action::PointColour(by) => shell.view.point_colour == by,
            Action::SurfaceDisplay(by) => shell.view.surface == by,
            Action::Cut => shell.view.cut.is_some(),
            Action::Inside => shell.view.inside,
            Action::Navigation(mode) => shell.navigation == mode,
            Action::Pin => shell.selected.as_ref().is_some_and(|h| shell.pinned.contains(h)),
            _ => return None,
        })
    }
}

/// Whether the product selected in the project tree has a view.
fn selected_can_show(shell: &Shell) -> bool {
    let selected = shell.selected.as_ref().and_then(|h| shell.products.iter().find(|p| &p.header == h));
    selected.is_some_and(|p| shell.can_show(p))
}

/// The text of a menu item that opens a dialog: the label with "…".
fn dialog_label(label: &str) -> String {
    if label.ends_with('…') { label.to_string() } else { format!("{label}…") }
}

/// The predefined views of the 3D view, in the order of their submenu.
const AXES: [AxisView; 6] =
    [AxisView::Front, AxisView::Back, AxisView::Right, AxisView::Left, AxisView::Top, AxisView::Bottom];

/// The menus as titles and actions (`None`: a separator), with the stage entries of the build.
/// The Export and Predefined views submenus are the second level.
fn menus(shell: &Shell) -> Vec<(&'static str, Vec<Entry>)> {
    let entries = |menu: Menu| -> Vec<Entry> {
        shell
            .entries
            .iter()
            .copied()
            .filter(|e| menu_of(e) == menu)
            .map(|e| Entry::Do(Action::Entry(e)))
            .collect()
    };
    let mut export = entries(Menu::Export);
    // C11, C12 and C13 have their own dialogs: a product and a folder, not step parameters.
    export.push(Entry::Do(Action::PointExport));
    for e in [&crate::stages::c12::CAMERAS, &crate::stages::c13s::SURFACE, &crate::stages::c13::RASTER] {
        export.push(Entry::Do(Action::FileExport(e)));
    }
    let file = vec![
        Entry::Do(Action::Path(PathAsk::NewProject)),
        Entry::Do(Action::Path(PathAsk::OpenProject)),
        Entry::Separator,
        Entry::Do(Action::Masks),
        Entry::Submenu("Export", export),
    ];
    let mut view: Vec<Entry> = Pane::ALL.into_iter().map(|p| Entry::Do(Action::Pane(p))).collect();
    view.push(Entry::Do(Action::DefaultLayout));
    view.push(Entry::Separator);
    view.push(Entry::Do(Action::VolumeBox));
    view.push(Entry::Do(Action::EditBox));
    view.push(Entry::Do(Action::TurnFrame));
    view.push(Entry::Do(Action::ShowAll));
    view.push(Entry::Submenu(
        "Predefined views",
        AXES.into_iter().map(|a| Entry::Do(Action::Axis(a))).collect(),
    ));
    view.push(Entry::Do(Action::ShowSelected));
    view.push(Entry::Do(Action::AddSelected));
    view.push(Entry::Separator);
    view.push(Entry::Submenu(
        "Colour points by",
        PointColour::ALL.into_iter().map(|m| Entry::Do(Action::PointColour(m))).collect(),
    ));
    view.push(Entry::Submenu(
        "Surface display",
        SurfaceDisplay::ALL.into_iter().map(|m| Entry::Do(Action::SurfaceDisplay(m))).collect(),
    ));
    view.push(Entry::Do(Action::Cut));
    view.push(Entry::Do(Action::CutToView));
    view.push(Entry::Do(Action::Inside));
    view.push(Entry::Separator);
    view.push(Entry::Submenu(
        "Navigation",
        crate::navigate::Mode::ALL.into_iter().map(|m| Entry::Do(Action::Navigation(m))).collect(),
    ));
    let mut process = vec![
        Entry::Do(Action::Path(PathAsk::AddPhotos)),
        Entry::Do(Action::Path(PathAsk::AddPhotoFiles)),
        Entry::Do(Action::Path(PathAsk::LocatePhotos)),
        Entry::Do(Action::UseChanged),
        Entry::Separator,
    ];
    process.extend(entries(Menu::Process));
    // C10 has its own dialog: the surface it reads is a choice of input.
    process.push(Entry::Do(Action::Ortho));
    process.push(Entry::Separator);
    process.push(Entry::Do(Action::Path(PathAsk::RunPipeline)));
    // C7 has a saved value, not a stage with parameters: its own dialog.
    let mut tools = vec![
        Entry::Do(Action::Sensors),
        Entry::Do(Action::Threshold),
        Entry::Do(Action::WorkVolume),
        // The model frame by hand: by angles, or the view seen now as an axis view.
        Entry::Do(Action::OrientFrame),
        Entry::Submenu(
            "Model frame from the view",
            AXES.into_iter().map(|a| Entry::Do(Action::FrameFromView(a))).collect(),
        ),
    ];
    tools.extend(entries(Menu::Tools));
    // What the store keeps: the pin of a product, and the clean-up of what nothing needs.
    tools.push(Entry::Separator);
    tools.push(Entry::Do(Action::MakeCurrent));
    tools.push(Entry::Do(Action::Pin));
    tools.push(Entry::Do(Action::CleanUp));
    // The reference keeps its preferences at the end of Tools.
    tools.push(Entry::Separator);
    tools.push(Entry::Do(Action::Preferences));
    let help = vec![
        Entry::Do(Action::Help(HelpPage::Navigation)),
        Entry::Do(Action::Help(HelpPage::Commands)),
        Entry::Separator,
        Entry::Do(Action::Doctor),
        Entry::Do(Action::Path(PathAsk::DoctorBundle)),
    ];
    vec![("File", file), ("View", view), ("Process", process), ("Tools", tools), ("Help", help)]
}

/// One row of a menu.
enum Entry {
    Do(Action),
    Separator,
    Submenu(&'static str, Vec<Entry>),
}

/// Every action of the menus, depth first.
pub fn actions(shell: &Shell) -> Vec<Action> {
    fn walk(entries: &[Entry], out: &mut Vec<Action>) {
        for e in entries {
            match e {
                Entry::Do(a) => out.push(*a),
                Entry::Separator => {}
                Entry::Submenu(_, children) => walk(children, out),
            }
        }
    }
    let mut out = Vec::new();
    for (_, entries) in menus(shell) {
        walk(&entries, &mut out);
    }
    out
}

/// The action of a fired command: the menus' item or key.
pub fn action_of(shell: &Shell, command: &CommandRef) -> Option<Action> {
    actions(shell).into_iter().find(|a| &a.command() == command)
}

/// The menu bar of this frame: labels in the shell's language, each item enabled by its rule
/// (with the reason as its tooltip when it is not), the panes' switches checked when shown.
pub fn bar(shell: &Shell, shown: impl Fn(&Pane) -> bool) -> MenuBar {
    let t = |s: &str| shell.tr.t(s).to_owned();
    let item = |a: Action| item(shell, a, &shown);
    fn nodes(entries: Vec<Entry>, item: &dyn Fn(Action) -> Node, t: &dyn Fn(&str) -> String) -> Vec<Node> {
        entries
            .into_iter()
            .map(|e| match e {
                Entry::Do(a) => item(a),
                Entry::Separator => Node::Separator,
                Entry::Submenu(title, children) => {
                    Node::submenu(t(title), nodes(children, item, t)).english(title)
                }
            })
            .collect()
    }
    let menus = menus(shell)
        .into_iter()
        .map(|(title, entries)| {
            let role = match title {
                "File" => MenuRole::File,
                "View" => MenuRole::View,
                "Help" => MenuRole::Help,
                _ => MenuRole::Other,
            };
            craft_menu::Menu::new(t(title), nodes(entries, &item, &t)).english(title).role(role)
        })
        .collect();
    MenuBar::new(menus)
}

/// The row of one action: its label in the shell's language, enabled by its rule (with the
/// reason as its tooltip when it is not), its default key, and checked when it is a switch.
fn item(shell: &Shell, a: Action, shown: &dyn Fn(&Pane) -> bool) -> Node {
    let t = |s: &str| shell.tr.t(s).to_owned();
    let label = a.label();
    let rule = a.enabled(shell);
    let mut item = Item::new(a.command(), t(&label)).enabled(rule.is_ok());
    if let Err(reason) = rule {
        item = item.tooltip(t(&reason));
    }
    if let Some(key) = a.default_key().and_then(|k| craft_keymap::Chord::parse(k).ok()) {
        item = item.shortcut(key);
    }
    if let Some(on) = a.checked(shell, shown) {
        item = item.check(on);
    }
    Node::from(item).english(label)
}

/// The rows of a context menu: the same actions, and so the same commands, as the main menus
/// (GUI convention 4: every action of a context menu is in a main menu too).
pub fn context_rows(shell: &Shell, actions: &[Action]) -> Vec<Node> {
    actions.iter().map(|a| item(shell, *a, &|_| true)).collect()
}

/// The app's command catalog (craft-keymap): every menu action with its label and menu path, and
/// the default keys of the 3D view. The runtime fires a bound key as the action's command; the
/// user's own keys override the defaults. `None` only for a catalog the keymap refuses (two
/// actions with one command), which the tests rule out.
pub fn catalog(shell: &Shell) -> Option<AppCatalog> {
    let mut defs = Vec::new();
    for (title, entries) in menus(shell) {
        add_defs(shell, &[title], &entries, &mut defs);
    }
    AppCatalog::new(defs, 1).ok()
}

fn add_defs(shell: &Shell, path: &[&str], entries: &[Entry], defs: &mut Vec<CommandDef>) {
    let t = |s: &str| shell.tr.t(s).to_owned();
    for e in entries {
        match e {
            Entry::Do(a) => {
                let label = t(&a.label());
                let mut def = CommandDef::new(a.command(), label.clone(), Scope::app());
                def.paths = vec![path.iter().map(|p| t(p)).chain([label]).collect()];
                if let Some(binding) = a.default_key().and_then(|k| Binding::parse(k).ok()) {
                    def = def.with_default(binding);
                }
                if matches!(
                    a,
                    Action::Pane(_)
                        | Action::VolumeBox
                        | Action::EditBox
                        | Action::TurnFrame
                        | Action::Cut
                        | Action::Inside
                        | Action::Pin
                ) {
                    def = def.toggle();
                }
                // The rows of the menus and of the context menus show the icon of their command.
                if let Some(icon) = a.icon() {
                    def = def.with_icon(icon);
                }
                defs.push(def);
            }
            Entry::Separator => {}
            Entry::Submenu(title, children) => {
                let path: Vec<&str> = path.iter().copied().chain([*title]).collect();
                add_defs(shell, &path, children, defs);
            }
        }
    }
}

/// The lines of a Help page, in English (the window translates them).
pub fn help_lines(page: HelpPage, mode: crate::navigate::Mode) -> Vec<(String, String)> {
    match page {
        HelpPage::Navigation => {
            mode.help().iter().chain(NAVIGATION_KEYS).map(|l| ((*l).to_owned(), String::new())).collect()
        }
        HelpPage::Commands => {
            parallaxcraft_commands::COMMANDS.iter().map(|c| (c.id.to_owned(), c.summary.to_owned())).collect()
        }
    }
}

/// The keys of the 3D view, the same in both navigation modes, for the Help page (after the
/// mouse lines of the mode, [`crate::navigate::Mode::help`]).
pub const NAVIGATION_KEYS: &[&str] = &[
    "Left click: select the point or camera under the pointer (Shift adds, Ctrl takes out); Escape clears the selection.",
    "Double click: centre the view on the point.",
    "1, 3, 7: front, right and top view; with Ctrl: back, left and bottom.",
    "0: show all shown products.",
    "The keys can be changed; the View menu shows the keys in use.",
];

/// The toolbar: craft-ui's tool bar with one icon button per action of [`TOOLBAR`], a rule
/// between its groups, and a "More" menu for the groups a narrow window has no room for. A
/// button is a face of its menu item's command: it shows the command's icon, with the label and
/// the key as its tooltip, and fires the command ([`crate::Window::run_commands`] runs it).
/// Whether a switch is on comes from [`states`].
pub fn toolbar(shell: &Shell, ui: &mut Ui) {
    let items: Vec<BarItem> = TOOLBAR
        .iter()
        .zip(0u16..)
        .flat_map(|(group, section)| group.iter().map(move |a| (*a, section)))
        .map(|(a, section)| {
            let rule = a.enabled(shell);
            let label = shell.tr.t(&a.label()).trim_end_matches('…').to_owned();
            // The strip shows an item's name as its tooltip and nothing of the command's hint:
            // a button that cannot run says why in its name, as its menu item does in its
            // tooltip.
            let label = match &rule {
                Ok(()) => label,
                Err(reason) => format!("{label}: {}", shell.tr.t(reason)),
            };
            BarItem::new(a.command()).section(section).label(label).enabled(rule.is_ok())
        })
        .collect();
    Bar::new(shell.tr.t("Toolbar").to_owned(), BarKind::Tool).show(ui, |ui, _| {
        // Tool icons at the standard icon size, which the drawings are made for; a strip's
        // own default is the smaller glyph of a control.
        BarItems::new(items.clone()).glyphs(GlyphRole::Tool).show(ui);
    });
}

/// The actions of the toolbar, in its groups: the project, the photos, the view of the 3D view,
/// how it colours the points, its switches, and the work volume. Each is a menu action too.
const TOOLBAR: &[&[Action]] = &[
    &[Action::Path(PathAsk::NewProject), Action::Path(PathAsk::OpenProject)],
    &[Action::Path(PathAsk::AddPhotos), Action::Path(PathAsk::AddPhotoFiles)],
    &[
        Action::ShowAll,
        Action::Axis(AxisView::Front),
        Action::Axis(AxisView::Right),
        Action::Axis(AxisView::Top),
    ],
    &[
        Action::PointColour(PointColour::Colour),
        Action::PointColour(PointColour::Confidence),
        Action::PointColour(PointColour::Height),
    ],
    &[
        Action::SurfaceDisplay(SurfaceDisplay::Plain),
        Action::SurfaceDisplay(SurfaceDisplay::Shaded),
        Action::SurfaceDisplay(SurfaceDisplay::Wire),
    ],
    &[Action::Cut, Action::Inside],
    &[Action::VolumeBox, Action::EditBox, Action::TurnFrame, Action::WorkVolume],
];

/// The state of each toolbar command for craft-ui's command runtime: on or off for a switch and
/// for a choice among modes, which the button shows; and refused, with the reason as its hint,
/// when its rule refuses it, so its key does not fire and its row in the "More" menu is off.
/// The window gives the states to the runtime before every frame.
pub fn states(shell: &Shell, shown: impl Fn(&Pane) -> bool) -> CommandStates {
    let mut states = CommandStates::new();
    for a in TOOLBAR.iter().flat_map(|group| group.iter().copied()) {
        let mut state = CommandState::new();
        if let Err(reason) = a.enabled(shell) {
            state = state.enabled(false).hint(shell.tr.t(&reason).to_owned());
        }
        if let Some(on) = a.checked(shell, &shown) {
            state = state.checked(on);
        }
        states.set(a.command(), state);
    }
    states
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every stage entry of the build has its menu by the reference's places: an export in File,
    /// Export; a change of an existing product in Tools; any other step in Process, in
    /// processing order.
    #[test]
    fn stage_entries_go_to_the_reference_menus() {
        let entries = crate::stages::entries();
        let process: Vec<&str> =
            entries.iter().filter(|e| menu_of(e) == Menu::Process).map(|e| e.command).collect();
        assert_eq!(process.first(), Some(&"images.ingest"), "{process:?}");
        let order = |id: &str| process.iter().position(|c| *c == id);
        // "Orient images" (matching and orientation in one run) is in Process; each alone is in
        // the command list.
        assert!(
            order("pipeline.run").is_some() && order("pipeline.run") < order("dense_cloud.make"),
            "{process:?}"
        );
        for id in COMMAND_LIST {
            assert!(entries.iter().any(|e| e.command == *id && menu_of(e) == Menu::CommandList), "{id}");
        }
        assert!(order("dense_cloud.make") < order("surface.make"), "{process:?}");
        assert!(
            entries.iter().filter(|e| e.command.ends_with(".export")).all(|e| menu_of(e) == Menu::Export)
        );
        let decimate = entries.iter().find(|e| e.command == "surface.decimate").expect("the C9 entry");
        assert_eq!(menu_of(decimate), Menu::Tools);
    }

    /// The keymap takes the catalog of the full build: every action has a command of its own
    /// (the keymap refuses two with one id), every default key parses, and every command finds
    /// its action again (a fired item or key runs what its row says).
    #[test]
    fn every_action_has_its_own_command_and_its_keys_parse() {
        let shell = Shell::new(Box::new(crate::backend::NoEngine::default()), crate::stages::entries());
        assert!(catalog(&shell).is_some(), "the keymap refuses the catalog");
        for a in actions(&shell) {
            if let Some(key) = a.default_key() {
                assert!(Binding::parse(key).is_ok(), "{key}");
            }
            let back = action_of(&shell, &a.command()).map(Action::command);
            assert_eq!(back, Some(a.command()));
        }
    }
}
