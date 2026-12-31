#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The panels of the ParallaxCraft GUI (plans/fv/platform.md §3.3 row `parallaxcraft-ui`; app
//! subplan §6.5, §10 row M0-07): docking, menus, the status area, the project tree, the image
//! list, the Jobs and Log panes, the 3D view pane, the Raster view, the dialog host, and the close
//! rule.
//!
//! **One way to the engine.** The panels call commands and queries only through
//! `EngineClient`, by way of a [`backend::Backend`]; the GUI holds no project state (platform
//! §3.9). This crate never depends on `parallaxcraft-engine`, so `parallaxcraft-web` compiles it
//! for wasm32.
//!
//! **How a stage adds its GUI entry** (MVP-C1 to MVP-C13). A stage package edits only its own
//! file `src/stages/cNN.rs`, where it puts a [`stages::StageUi`] in `ENTRIES`:
//!
//! - the **menu item**: `command` (its registered command) and `label`; the menu bar puts it in
//!   Process, Tools or File > Export ([`menus`]), lists the entries in processing order, and
//!   enables each by the registry's enabled rule, with the reason when it is disabled;
//! - the **dialog**: `stage` (its `StageInfo` with the parameter schema), `advanced` (the keys of
//!   the "Advanced" part), `inert` (the settings with no effect, each with its reason) and
//!   `command_of` (the command with every value explicit); the one dialog host shows it;
//! - the **product row**: `product.kind`, `product.label` and `product.row` (the text of a
//!   product of that kind in the project tree);
//! - the **viewer layer**: `product.layer`, which makes a `parallaxcraft_view3d::layer::Layer`
//!   for a product row.
//!
//! `src/stages/stub.rs` (tests only) does all four for one stub product.
//!
//! **Choices of this package** (the plan is silent):
//! - Docking is craft-ui's `DockArea`; the app saves the arrangement as JSON and restores it
//!   when it was saved for the current [`panes::LAYOUT_VERSION`].
//! - There is no Save: every edit is a durable revision when its command answers.
//! - "Run pipeline file" is in the File menu; a command with no menu item (`job.status`, the
//!   queries) is listed under Help with its summary.
//! - A path is chosen in the system's file picker (the host's file service, [`paths`]): the
//!   File and Process menu actions open it at once; every path field has a Browse button and
//!   takes a typed or pasted path too.
//! - The first renderer draws points and lines with a colour per vertex. A layer that reads its
//!   product in parts uses `parallaxcraft_view3d::reader::Reader` and sets its budget.
//! - The Log pane holds the result of each command (its status, reasons and warnings) and the
//!   refusals of the enabled rule, with a level filter and a text filter.
//!
//! ## The reference layout (`pxc-hw4`; DECISIONS.md D36)
//!
//! The owner pulled the layout part of FV-07 and M6-03 into the MVP: a user of the reference
//! (commercial photogrammetry software) finds the same panes in the same places, the same order
//! of steps, the same dialog form and the same mouse and keys. Labels, help texts, icons, colours
//! and fonts stay our own (app subplan §6.2, §6.4; `craft.md` clean room). The facts are the
//! UI rows of `plans/reference-facts/ui-api-workflow.md`. What differed before this package, and
//! what it changed:
//!
//! | Area | Facts | Before | Now |
//! | --- | --- | --- | --- |
//! | Main window | UI-001 | Project tree alone at the left; Images beside Jobs and Log | Project tree over a new Properties pane at the left; 3D view and Raster view as tabs in the middle; Images, Log and Jobs as tabs below them ([`panes::default_workspace`]) |
//! | Pane switches | UI-001 | A closed pane could not come back | View menu: one switch per pane, and the default layout |
//! | Menus | UI-013, UI-039 | File; Process with every step and every export; Help | File (project, Export), View, Process (add photos, the steps in processing order, run a pipeline file), Tools (confidence threshold, decimation), Help ([`menus`]); a craft-menu model: the macOS system bar, the in-window bar elsewhere, F10 and Alt mnemonics, shortcuts shown |
//! | Toolbar | §6.5 sketch | None | Icon buttons in groups: the project, the photos, the views of the 3D view, how it colours the points, its section cut and inside view, the work volume box ([`menus::toolbar`]); each is the face of a menu command |
//! | Icons | §6.5 "Icons" | None | Our own drawn set for the steps, products, views and panes beside craft-ui's catalogue for the generic actions ([`icons`]): menu items, toolbar, tree nodes with their state mark, panes, and the marks and buttons inside the panes |
//! | Project tree | UI-002, UI-003 | A flat list of multi-line product texts with a Show button | Project, block (bold, with its image count), one node per product in processing order with its counts and key settings and its state mark ([`tree`]) |
//! | Tree actions | UI-004 | Show button | Click selects (Properties pane), double click shows, context menu with Show and Export, each also in a main menu |
//! | Step dialogs | UI-015 | Fields named by their keys; a Run button | "General" group and a collapsed "Advanced" group; captions in words; a control with no effect stays, disabled, with its reason; OK and Cancel ([`dialog`]) |
//! | Dialog values | UI-016 | Always the defaults | The values last run in the project; each changed value marked, with a reset; kept between runs of the app; scripted runs never read them |
//! | Progress | UI-027 | Only the Jobs pane | A progress window: step bar, whole-job bar, time used and left, newest log lines, Pause, Cancel, "Run in the background" ([`progress`]) |
//! | 3D view | UI-006, UI-039, UI-067 | No mouse or key input | Trackball (left), pan (right or middle), wheel zoom to the pointer, double click re-centres ([`navigate`]); keys 1, 3, 7 (Ctrl: opposite) and 0 are craft-keymap commands the user can change ([`menus::catalog`]) |
//! | Image list | UI-001, UI-065 | Thumbnails or text rows | A details table (`pxc-mlr`): a caption per column (id, thumbnail, label, size, sensor, sharpness, blur, use, state, outcome); a click on a caption the engine sorts by (id, sharpness) orders the list; only the visible rows are drawn ([`image_table`]) |
//! | Preflight | §6.5 "Dialogs for steps"; jobs §4.12 | One estimate line | The engine's whole estimate under every step dialog, "Use the changed photos" and "Run pipeline file" (`pxc-7q75`): the tasks (a range where an earlier step decides), the time, each storage root against its free space, memory and GPU memory per task class against the node, what is missing, the shortfalls with what can be done (OK off with the reason), the warnings, and the steps folded ([`dialog::show_preflight`]) |
//! | Sources | W10 | "Locate photos" only | "Use the changed photos" (Process menu, and the row menu of a photo marked "source changed"): the photos it takes and what computes again before OK, sent at the revision of the image list it read |
//! | Run pipeline | §3.5, W7 | The chosen file ran at once | A dialog: the file checked, its steps with their switches, the estimate; Run sends `pipeline.run` with the file, or with its text and the switches set ([`pipeline`]) |
//! | Preferences | UI-037, UI-038 | Appearance, GPU, 3D view | Also general (the units of the frame while no scale is known; the digits of coordinates and lengths), storage and cache (keep intermediate data, the folder and limit of the scratch cache, the clean-up), and keyboard (craft-menu's shortcuts dialog; the app keeps the user's keys) ([`prefs`]) |
//!
//! Still different on purpose: a disabled item says why (UI-013: the reference does not), the
//! wheel zooms to the pointer (UI-006), there is no depth-map switch inside later steps (UI-014:
//! our depth step is its own and reuse comes from cache keys), and there is no Save (every edit
//! is a durable revision, UI-053).
//!
//! ## GUI conventions (for every GUI entry bead: `pxc-n6q`, `pxc-hxl`, `pxc-9y7`, `pxc-4hb`, ...)
//!
//! 1. **Menu place.** A step that makes a product is a [`stages::StageUi`] in its `cNN.rs`; it
//!    appears in Process in processing order. A step that changes a product that exists goes in
//!    Tools: add its command to [`menus::TOOLS`]. An export (a command ending in `.export`) goes
//!    in File > Export by itself. Never add a top menu for one item.
//! 2. **Dialog.** Use the dialog host: the schema's parameters are the fields, `advanced` names
//!    the "Advanced" part (what a user seldom changes), `inert` disables a setting with no effect
//!    and says why, `notes` gives what the run will do. The caption is the key in words; keep keys
//!    readable. OK runs, Cancel closes. A stage with an input choice uses `input`. Only a step
//!    whose input is not a parameter (a product and a folder) has its own dialog, with OK and
//!    Cancel too.
//! 3. **Product node.** Give `product.label` (the name of the kind) and `product.row` (all it
//!    holds, for the Properties pane). Add the counts the node shows to `tree::COUNTS` and its
//!    key settings to `tree::SETTINGS` (UI-002). A product with a layer can be shown by a double
//!    click and from View.
//! 4. **Context menu.** Every action in a context menu is in a main menu too.
//! 5. **3D view.** A new layer gets the navigation for free; tools that need the mouse (work
//!    volume handles, picking) keep these buttons: left turns, right or middle pans, wheel zooms,
//!    so a tool uses a modifier or a mode from the toolbar.
//! 6. **Words.** Our own words (app subplan §6.4 table): "Process", "Orient images", "Work
//!    volume", "Make surface", never a label of the reference.
//! 7. **Menu items and keys.** A window action that is not a stage entry is a variant of
//!    [`menus::Action`] with its command id, label and place; [`Window::run_commands`] runs it,
//!    from the in-window bar, the macOS system bar or a key. A key is a default binding of the
//!    action in [`menus::catalog`] (craft-keymap), never a `key_pressed` check in a pane, so the
//!    menus show it and the user can change it.
//! 8. **Shared crates first.** Before writing UI, file-format or platform code, see
//!    `docs/shared-crates.md`: the craft-libs crate that covers the need, or why we keep our own.
//! 9. **Icons.** A new step names the icon of its command and of its product kind in [`icons`]
//!    (a test refuses a stage entry without one). Take a catalogue icon for a generic action;
//!    draw a new one only for what is photogrammetry, by the rules of `brand/icons/README.md`.
//!    No colour in a drawing or in a pane: the ink and the accent come from the theme.

pub mod appearance;
pub mod backend;
pub mod dialog;
pub mod icons;
pub mod image_table;
pub mod images;
mod ink;
pub mod inventory;
pub mod jobs;
pub mod log;
pub mod menus;
pub mod navigate;
pub mod panes;
pub mod paths;
pub mod pipeline;
pub mod prefs;
pub mod progress;
pub mod raster;
mod raster_pane;
pub mod review;
pub mod sensors;
pub mod shell;
pub mod stages;
pub mod tr;
pub mod tree;
pub mod view;

#[cfg(test)]
mod tests;

pub use panes::{Pane, Window};
pub use shell::Shell;
