//! Tier-0 tests of the shell on craft-ui's test fixture: no window, no GPU, no engine (a
//! backend that records what the shell sends).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use craft_ui::runtime::access::Role;
use craft_ui::runtime::commands::CommandInput;
use craft_ui::testing::access::{AccessTree, NodeKey, is_interactive, violations};
use craft_ui::testing::{Fixture, pointer};
use egui::{Key, Modifiers, Vec2};
use parallaxcraft_client::{
    CloudPoint, Command, CommandResult, FileRow, ImageRow, JobControl, OrientedCamera, ProductRow, Query,
    QueryResult, SensorRow, Status, SupportCounts, SurfaceFace, ThresholdChoice, WorkflowSource,
};
use parallaxcraft_commands::review::PhotoColours;
use parallaxcraft_commands::{COMMANDS, CloudLevelNode, CloudLevels, ImageQuality, ImageSort};
use parallaxcraft_view3d::layer::{Topology, compose};
use parallaxcraft_view3d::memory::ViewMemory;
use parallaxcraft_view3d::render::FACE_VERTEX_BYTES;

use crate::backend::{Answer, Backend, Request};
use crate::jobs::{CloseState, JobView};
use crate::shell::{PathAsk, Shell};
use crate::stages::c07::ThresholdDialog;
use crate::stages::c11::ExportDialog;
use crate::stages::{StageUi, stub};
use crate::{Window, dialog::Dialog};

/// Records what the shell sends; answers nothing.
#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<Request>>>);

impl Backend for Recorder {
    fn submit(&mut self, _ticket: u64, request: Request) {
        if let Ok(mut sent) = self.0.lock() {
            sent.push(request);
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        Vec::new()
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

fn window(recorder: &Recorder) -> Rc<RefCell<Window>> {
    let mut shell = Shell::new(Box::new(recorder.clone()), vec![&stub::ENTRY]);
    shell.project = Some(PathBuf::from("/data/p"));
    shell.products = vec![ProductRow {
        header: "ab".repeat(32),
        kind: "stub_cloud".into(),
        scope: "block".into(),
        current: true,
        out_of_date: None,
        job: "1".into(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: Default::default(),
    }];
    let mut paused = CommandResult::new("pipeline.run", Status::Paused);
    paused.job = Some("1".into());
    let mut job = JobView::started("pipeline.run");
    job.apply_final(paused);
    shell.job = Some(job);
    Rc::new(RefCell::new(Window::new(shell)))
}

/// The fixture of a window, with a Linux shell. Each pass first runs what the menus fired in the
/// last one, as the app does with the frame output.
fn fixture(w: &Rc<RefCell<Window>>) -> Fixture {
    let shown = Rc::clone(w);
    let mut f = Fixture::new(move |ui| {
        let fired = craft_ui::runtime::frame::take_output(ui.ctx()).fired;
        let mut w = shown.borrow_mut();
        w.run_commands(fired.iter().map(|f| &f.command));
        w.ui(ui);
    });
    // The in-window menu bar on every host: on a Mac the shell leaves the menus to the system's
    // bar (the app installs it from the same model), which the harness cannot click.
    f.os(craft_host::target::Os::Linux);
    give_commands(&mut f, w);
    f.room(Vec2::new(1400.0, 900.0)).settle();
    f
}

/// Gives the runtime the command catalog and the states of the toolbar's commands as the window
/// is now. The app does it before every frame; a test does it again after it changed what a
/// toolbar button shows.
fn give_commands(f: &mut Fixture, w: &Rc<RefCell<Window>>) {
    let mut w = w.borrow_mut();
    let commands = CommandInput::new().states(w.command_states());
    f.commands(match w.catalog() {
        Some(catalog) => commands.catalog(catalog),
        None => commands,
    });
}

/// The roving group a control is one stop of: the tab list of a tab, the menu bar of a menu
/// title, the list (a tree) of a row and of its open and close button, the toolbar of a button.
/// Tab reaches one member and the arrow keys the others (craft-ui's roving focus).
fn group_of(tree: &AccessTree, k: NodeKey) -> Option<NodeKey> {
    let mut up = tree.parent_of_key(k);
    while let Some(a) = up {
        if matches!(tree.role_of(a), Some(Role::LIST | Role::TREE | Role::TOOLBAR)) {
            return Some(a);
        }
        up = tree.parent_of_key(a);
    }
    let parent = tree.parent_of_key(k)?;
    match (tree.role_of(k), tree.role_of(parent)) {
        (Some(Role::TAB), _) | (_, Some(Role::MENU_BAR)) => Some(parent),
        _ => None,
    }
}

/// The enabled controls that Tab never reaches in `presses`. A tab list and the menu bar are
/// one stop each ([`group_of`]): a member counts as reached when one of its group is. A disabled control is no stop; it shows its
/// reason instead. While a modal dialog is open, only its controls are stops.
fn not_reached(f: &mut Fixture, presses: usize) -> Vec<String> {
    let tree = f.tree();
    let modal = tree.keys().into_iter().find(|k| tree.is_modal(*k));
    let inside = |mut k| loop {
        match modal {
            None => break true,
            Some(m) if m == k => break true,
            Some(_) => match tree.parent_of_key(k) {
                Some(p) => k = p,
                None => break false,
            },
        }
    };
    let stop = |k| group_of(tree, k).unwrap_or(k);
    let wanted: Vec<_> = tree
        .keys()
        .into_iter()
        .filter(|k| !tree.is_hidden(*k) && !tree.is_disabled_key(*k) && is_interactive(tree, *k))
        .filter(|k| tree.role_of(*k) != Some(Role::TAB_LIST) && inside(*k))
        .map(|k| (stop(k), format!("{:?} {:?}", tree.role_of(k), tree.name_of(k))))
        .collect();
    let mut reached = HashSet::new();
    // At most `presses`, and no more once every wanted control has had the focus.
    for _ in 0..presses {
        f.key(Key::Tab, Modifiers::NONE).idle(1);
        let tree = f.tree();
        let focused = tree.focused_key();
        reached.insert(group_of(tree, focused).unwrap_or(focused));
        if wanted.iter().all(|(k, _)| reached.contains(k)) {
            break;
        }
    }
    wanted.into_iter().filter(|(k, _)| !reached.contains(k)).map(|(_, what)| what).collect()
}

/// The shown texts with a character the app's font does not have, which draws as an empty box
/// (pxc-owsc: the state marks were such characters; a mark is an icon, [`crate::icons::Mark`]).
fn undrawable(f: &Fixture) -> Vec<String> {
    let tree = f.tree();
    let font = egui::FontId::proportional(13.0);
    tree.keys()
        .into_iter()
        .flat_map(|k| [tree.value_of(k), tree.name_of(k), tree.description_of(k)])
        .flatten()
        .filter(|text| {
            let drawn = text.replace('\n', "");
            !f.ctx().fonts_mut(|fonts| fonts.has_glyphs(&font, &drawn))
        })
        .map(str::to_string)
        .collect()
}

/// Every pane and dialog of the shell, and the dialog host with a stub schema: each control has
/// a name and a keyboard path (app subplan §6.7, §6.9).
#[test]
fn ui_is_keyboard_reachable() {
    let recorder = Recorder::default();
    let w = window(&recorder);
    type Case = (&'static str, fn(&mut Window));
    let cases: &[Case] = &[
        ("the panes", |_| {}),
        ("the panes with a product selected", |w| {
            w.shell.selected = w.shell.products.first().map(|p| p.header.clone());
        }),
        ("the progress window", |w| {
            let mut job = JobView::started("pipeline.run");
            let mut r = CommandResult::new("pipeline.run", Status::Running);
            r.job = Some("1".into());
            job.apply_snapshot(parallaxcraft_client::Snapshot { epoch: 1, seq: 1, result: r });
            w.shell.job = Some(job);
        }),
        ("a path dialog", |w| w.shell.path_ask = Some((PathAsk::OpenProject, String::new()))),
        ("the dialog host", |w| {
            let mut d = Dialog::new(&stub::ENTRY);
            d.advanced_open = true;
            w.shell.dialog = Some(d);
        }),
        ("the dialog host with its estimate", |w| {
            let mut d = Dialog::new(&stub::ENTRY);
            d.estimate = Some(crate::dialog::Preflight::Report(Box::new(preflight_report(1))));
            w.shell.dialog = Some(d);
        }),
        ("the dialog of the changed photos", |w| {
            w.shell.use_changed = Some(crate::shell::UseChangedDialog {
                images: vec!["IMG_0001".into()],
                revision: Some("r1".into()),
                notes: vec![
                    "2 current products are out of date: the next run reads the new bytes of IMG_0001".into(),
                ],
                preflight: Some(crate::dialog::Preflight::Report(Box::new(preflight_report(1)))),
            });
        }),
        ("the run pipeline dialog", |w| {
            let file = std::path::Path::new("../../examples/stub-run.toml");
            w.shell.pipeline = Some(crate::pipeline::PipelineDialog::open(file));
        }),
        ("the confidence threshold dialog", |w| {
            let mut d = ThresholdDialog::new(Some("ab".repeat(32)));
            d.histogram = Some((0..255u64).map(|i| i % 7).collect());
            d.counts = Some(SupportCounts { total: 10, kept: 4, below: 6, above: 0 });
            d.counted_for = Some(3);
            w.shell.threshold = Some(d);
        }),
        ("the match dialog", |w| w.shell.dialog = Some(Dialog::new(&crate::stages::c02::MATCH))),
        ("the orient dialog", |w| w.shell.dialog = Some(Dialog::new(&crate::stages::c03::ORIENT))),
        ("the orient images dialog", |w| {
            let mut d = Dialog::new(&crate::stages::c03::ALIGN);
            d.advanced_open = true;
            w.shell.dialog = Some(d);
        }),
        ("the sensors dialog", |w| {
            w.shell.sensors = Some(vec![stub_sensor()]);
            w.shell.open_sensors(None);
        }),
        ("the sensors dialog, split part", |w| {
            w.shell.sensors = Some(vec![stub_sensor()]);
            w.shell.open_sensors(None);
            if let Some(d) = w.shell.sensors_dialog.as_mut() {
                d.part = crate::sensors::SensorPart::Split;
                d.split_by = crate::sensors::BY_IMAGES.into();
            }
        }),
        ("the mask import dialog", |w| w.shell.open_masks()),
        ("the point export dialog", |w| {
            let mut d = ExportDialog::new(&[ProductRow {
                header: "cd".repeat(32),
                kind: "dense_cloud".into(),
                scope: "component:1".into(),
                current: true,
                out_of_date: None,
                job: "2".into(),
                counts: Default::default(),
                limits: Vec::new(),
                settings: Default::default(),
            }]);
            d.destination = "/data/out".into();
            d.threshold = Some(5);
            w.shell.export = Some(d);
        }),
        ("the depth maps dialog", |w| {
            let mut d = Dialog::new(&crate::stages::c05::DEPTH_MAPS);
            d.advanced_open = true;
            w.shell.dialog = Some(d);
        }),
        ("the dense cloud dialog", |w| {
            let mut d = Dialog::new(&crate::stages::c06::DENSE_CLOUD);
            d.advanced_open = true;
            w.shell.dialog = Some(d);
        }),
        ("the surface dialog", |w| {
            let mut d = Dialog::new(&crate::stages::c08::SURFACE);
            d.advanced_open = true;
            w.shell.dialog = Some(d);
        }),
        ("the decimate dialog", |w| w.shell.dialog = Some(Dialog::new(&crate::stages::c09::DECIMATE))),
        ("the orthomosaic export dialog", |w| {
            let mut d = crate::stages::c13::ExportDialog::new(&crate::stages::c13::RASTER, &[]);
            d.destination = "/data/out".into();
            d.params.advanced_open = true;
            w.shell.file_export = Some(d);
        }),
        ("the surface export dialog", |w| {
            let full = ProductRow {
                header: "ef".repeat(32),
                kind: crate::stages::c08::KIND.into(),
                scope: "block".into(),
                current: true,
                out_of_date: None,
                job: "3".into(),
                counts: Default::default(),
                limits: Vec::new(),
                settings: Default::default(),
            };
            let mut d = crate::stages::c13::ExportDialog::new(&crate::stages::c13s::SURFACE, &[full]);
            d.params.set("format", "gltf");
            w.shell.file_export = Some(d);
        }),
        ("the camera export dialog", |w| {
            let mut d = crate::stages::c13::ExportDialog::new(&crate::stages::c12::CAMERAS, &[]);
            d.destination = "/data/out".into();
            w.shell.file_export = Some(d);
        }),
        ("the model frame dialog", |w| {
            w.shell.dialog = Some(Dialog::new(&crate::stages::c04::MODEL_FRAME));
        }),
        ("the work volume dialog", |w| {
            let mut d = crate::stages::c04::VolumeDialog {
                component: Some(0),
                centre: "0,0,0".into(),
                extents: "1,1,1".into(),
                rotation: "1,0,0,0".into(),
                ..Default::default()
            };
            d.view = Some(Box::new(parallaxcraft_client::WorkVolumeView {
                frame: "f".into(),
                components: vec![0, 1],
                volume: None,
                no_box: None,
                by_numbers: false,
                box_points: "most".into(),
                points: 10_611,
                points_outside: 775,
                user_box_stale: false,
                model_axes: None,
                frame_of_other_box: false,
                up: None,
                frame_by_hand: false,
                hand_frame_stale: false,
                box_axes: None,
            }));
            w.shell.volume_dialog = Some(d);
        }),
        ("the close question", |w| w.shell.close.state = CloseState::Asking),
        // Last: nothing below closes it.
        ("a Help page", |w| {
            w.run_commands([&crate::menus::Action::Help(crate::menus::HelpPage::Commands).command()]);
        }),
    ];
    for &(case, set) in cases {
        set(&mut w.borrow_mut());
        let mut f = fixture(&w);
        let found = violations(f.ctx(), f.tree());
        assert!(found.is_empty(), "{case}: {found:?}");
        let missed = not_reached(&mut f, 120);
        assert!(missed.is_empty(), "{case}: controls with no keyboard path: {missed:?}");
        let mut w = w.borrow_mut();
        w.shell.path_ask = None;
        w.shell.dialog = None;
        w.shell.threshold = None;
        w.shell.export = None;
        w.shell.volume_dialog = None;
        w.shell.sensors_dialog = None;
        w.shell.masks_dialog = None;
        w.shell.file_export = None;
        w.shell.close.state = CloseState::Open;
        w.shell.selected = None;
        let mut paused = CommandResult::new("pipeline.run", Status::Paused);
        paused.job = Some("1".into());
        let mut job = JobView::started("pipeline.run");
        job.apply_final(paused);
        w.shell.job = Some(job);
    }
}

/// One stub module adds its Process menu item, its dialog, its product row, and its viewer
/// layer; showing the product does not make it current.
#[test]
fn a_stub_stage_adds_its_four_parts_from_one_module() {
    let recorder = Recorder::default();
    let w = window(&recorder);
    let mut f = fixture(&w);
    let tree = f.tree();
    let row = tree
        .keys()
        .into_iter()
        .find(|k| tree.value_of(*k).or(tree.name_of(*k)) == Some("Stub cloud (job 1)"))
        .expect("the product row");
    // The state mark is an icon; its words are in the row's description.
    let state = tree.description_of(row).unwrap_or_default();
    assert!(state.contains("current") && !state.contains("not current"), "the state mark: {state:?}");
    let process = f.by_label("Process").expect("the Process menu");
    f.click(&process).idle(2);
    let item = f.by_label("Make stub cloud…").expect("the menu item");
    f.click(&item).idle(2);
    assert!(w.borrow().shell.dialog.is_some(), "the dialog from the schema");
    let cancel = f.by_label("Cancel").expect("the Cancel of the dialog");
    f.click(&cancel).settle();
    assert!(w.borrow().shell.dialog.is_none(), "Cancel closes the dialog");
    let node = f.by_label("Stub cloud (job 1)").expect("the product node");
    f.click(&node).idle(2);
    assert_eq!(w.borrow().shell.selected.as_deref(), Some("ab".repeat(32).as_str()), "a click selects");
    // The context menu holds the main menu's own command: the same label, the same action.
    let at = node.center();
    f.frame(vec![pointer::moved(at)]).frame(vec![pointer::secondary(at, true)]);
    f.frame(vec![pointer::secondary(at, false)]).idle(2);
    let show = f.by_label("Show the selected product").expect("Show in the context menu");
    f.click(&show).idle(2);
    let shell = &w.borrow().shell;
    assert_eq!(shell.layers.len(), 1, "the viewer layer");
    assert_eq!(shell.view.products.len(), 1);
    assert!(shell.products[0].current, "a view action changes no product state");
    let sent = recorder.0.lock().map(|s| s.clone()).unwrap_or_default();
    let commands: Vec<_> = sent.iter().filter(|r| matches!(r, Request::Command(_))).collect();
    assert!(commands.is_empty(), "showing a product sends no command: {commands:?}");
}

/// A step run again with the same inputs reuses its product, and the block then lists the product
/// in two records with one header (pxc-qvkd): the tree shows it once, as its current record,
/// instead of stopping the first frame on two rows with one key.
#[test]
fn a_product_listed_by_two_jobs_is_one_tree_row() {
    let recorder = Recorder::default();
    let w = window(&recorder);
    {
        let shell = &mut w.borrow_mut().shell;
        let current = shell.products[0].clone();
        let first = ProductRow { current: false, job: "1".into(), ..current.clone() };
        shell.products = vec![first, ProductRow { job: "2".into(), ..current }];
    }
    let f = fixture(&w);
    let tree = f.tree();
    let named = |text: &str| {
        tree.keys().into_iter().filter(|k| tree.value_of(*k).or(tree.name_of(*k)) == Some(text)).count()
    };
    assert_eq!(named("Stub cloud (job 2)"), 1, "the current record, once");
    assert_eq!(named("Stub cloud (job 1)"), 0, "the earlier record of the same product");
}

/// A toolbar button is a face of its menu item's command. It is off, with the reason, while the
/// command cannot run (no product is shown: no view to set); a switch shows whether it is on; a
/// click runs the action of the menu item.
#[test]
fn a_toolbar_button_is_a_face_of_its_menu_command() {
    let recorder = Recorder::default();
    let w = window(&recorder);
    let mut f = fixture(&w);
    let front = f.by_label("Front view: No product is shown in the 3D view.").expect("the view button");
    assert!(f.tree().is_disabled_key(front.node), "no product is shown");

    let on = w.borrow().shell.volumes.show_box;
    // A switch that is off reads as a plain button.
    let shown = |f: &Fixture| {
        let button = f.by_label("Work volume box").expect("the switch");
        f.tree().toggled_of(button.node).and_then(|on| on.same().copied()).unwrap_or(false)
    };
    assert_eq!(shown(&f), on, "the switch shows the state of the shell");
    let button = f.by_label("Work volume box").expect("the switch");
    f.click(&button).idle(2);
    assert_eq!(w.borrow().shell.volumes.show_box, !on, "the action of View, Work volume box");
    give_commands(&mut f, &w);
    f.idle(2);
    assert_eq!(shown(&f), !on, "the switch follows the shell");

    let open = f.by_label("Open project").expect("the toolbar button");
    f.click(&open).idle(2);
    let asked = w.borrow().shell.path_ask.as_ref().map(|(ask, _)| *ask);
    assert_eq!(asked, Some(PathAsk::OpenProject), "the action of File, Open project");
}

/// Every pane is in the default layout, and a pane that the user closed comes back from the View
/// menu (UI-001): a pane missing from both would never be seen again.
#[test]
fn every_pane_is_in_the_default_layout_and_comes_back_from_the_view_menu() {
    let recorder = Recorder::default();
    let w = window(&recorder);
    let mut w = w.borrow_mut();
    for pane in crate::Pane::ALL {
        assert!(w.pane_shown(pane), "{pane:?} is not in the default layout");
        w.set_pane_shown(pane, false);
        assert!(!w.pane_shown(pane), "{pane:?} is hidden");
        w.set_pane_shown(pane, true);
        assert!(w.pane_shown(pane), "{pane:?} comes back");
    }
}

/// A dialog run in one project opens with those values next time in that project only; the
/// command it sends has every value (UI-016). Scripted runs never see them: the pipeline file,
/// the CLI and MCP do not read the shell.
#[test]
fn a_dialog_remembers_the_values_last_run_in_its_project() {
    let recorder = Recorder::default();
    let mut s = Shell::new(Box::new(recorder.clone()), vec![&stub::ENTRY]);
    s.project = Some(PathBuf::from("/data/p"));
    s.open_dialog(&stub::ENTRY);
    if let Some(d) = s.dialog.as_mut() {
        d.set("density", "50");
    }
    s.run_dialog();
    s.open_dialog(&stub::ENTRY);
    assert_eq!(s.dialog.as_ref().and_then(|d| d.values.get("density")).map(String::as_str), Some("50"));
    s.project = Some(PathBuf::from("/data/other"));
    s.open_dialog(&stub::ENTRY);
    assert_eq!(s.dialog.as_ref().and_then(|d| d.values.get("density")).map(String::as_str), Some("100"));
}

/// The GUI leg of `every_command_has_gui_cli_and_mcp_path` (app subplan §3.5 "Parity test"):
/// each registered command has a GUI path, from the shell or a stage entry; the stage commands
/// whose GUI entry is a follow-up bead are named with it. The MCP leg waits for the MCP adapter
/// (`pxc-a5c`).
#[test]
fn every_command_has_gui_cli_and_mcp_path() {
    // The shell's own paths: the File menu, the Jobs pane, and the panes' queries.
    let shell: BTreeSet<&str> = [
        "project.create",
        "project.open",
        "images.add",
        // "Locate photos" (M1-17, pxc-cqah): the Process menu item and the image list's
        // context menu.
        "images.relink",
        // "Use the changed photos" (pxc-7q75): the Process menu item and the image list's
        // context menu of a photo marked "source changed".
        "images.use_changed",
        "pipeline.run",
        "job.status",
        "job.pause",
        "job.resume",
        "job.cancel",
        "images.list",
        "images.sensors",
        "images.files",
        "images.thumbnail",
        // The image list (the C1 settings, pxc-4pf): the check box of a row, and the
        // sharpness exclusion with its "Include all".
        "images.exclude",
        "images.include",
        "products.list",
        // The confidence threshold dialog (C7, pxc-zzd): the Process menu item and its histogram.
        "threshold.save",
        "cloud.histogram",
        // The point export dialog (C11, pxc-zz6): the Process menu item.
        "points.export",
        // The point layer of a shown dense cloud (C6, pxc-7mb) reads its pages.
        "cloud.points",
        // ... and the nodes of its octree by level of detail, when it has one (M4-05).
        "cloud.levels",
        // The surface layer of a shown surface (C8, pxc-lhw) reads its pages.
        "surface.mesh",
        // ... and its tiles by level of detail, once the engine has made its display tree (M5-08).
        "surface.tiles",
        // The plan-view orthomosaic dialog and the Raster view (C10, pxc-7od).
        "orthomosaic.make",
        "orthomosaic.region",
        // The export dialogs of C13 (pxc-2zz): two Process menu items.
        "orthomosaic.export",
        "surface.export",
        // The camera and tie point layer of a shown orientation (C3, pxc-n6q) reads its pages.
        "orientation.points",
        // The camera export dialog (C12, pxc-4hb): File, Export and the orientation row.
        "cameras.export",
        // The Review pane (M1-10, pxc-ruj0): its calibration, camera table and tie-point parts.
        "orientation.review",
        "orientation.cameras",
        "orientation.quality",
        // The work volume (C4, pxc-hxl): the Tools dialog of its numbers, and the box of the 3D
        // view reads it. The model frame is the Process menu item of the C4 entry.
        "work_volume.set",
        "work_volume.show",
        // The model frame by hand (pxc-gx1b): Tools, "Turn model frame by numbers…" and "Model
        // frame from the view"; the rotate tool of the 3D view (View, "Turn model frame", R).
        "model_frame.orient",
        // The store (pxc-9zrq): Tools, "Pin the selected product" (also the tree's context
        // menu) and "Clean up project…".
        "products.pin",
        "project.clean",
        // Tools, "Make the selected product current" (also the tree's context menu of a product
        // that is not current; pxc-2fno).
        "products.make_current",
        // The view actions (pxc-i9nc): double-click or View, Show the selected product; Hide on
        // the row of a shown product; the mouse moves the camera (turn, wheel zoom) and the keys
        // give the axis views and `0` frames the products; the rows above the view are its
        // state; the 3D view pane draws it with the same renderer as `view.render`.
        "view.show",
        "view.hide",
        "view.camera",
        "view.orbit",
        "view.zoom",
        "view.axis",
        "view.fit",
        "view.state",
        "view.render",
        // The preflight estimate line of every stage dialog, and "What runs again" of the Jobs
        // pane (M1-07, pxc-8zgg).
        "estimate",
        "job.again",
        // Help, "Check this workstation" and "Save a diagnostic bundle…" (pxc-8zgg).
        "doctor",
        // The selection in the 3D view (pxc-fugc): a left click on a point or a camera, a left
        // drag's rectangle in the Craft mode, Escape to clear.
        "view.select",
        // The display modes, the section cut and the inside view (pxc-k4f4): the toolbar's
        // switches and the View menu's items and keys ("Colour points by", C, I); the box
        // handles end in `work_volume.set` (B switches them on).
        "view.mode",
        "view.cut",
        "view.inside",
        // The sensors dialog (Tools, "Sensors…", and the Sensors part of the Images pane): its
        // parts Calibration, Split, Merge and Assign images (pxc-985s).
        "sensors.set",
        "sensors.split",
        "sensors.merge",
        "sensors.assign",
        // File, "Import masks…" (pxc-985s).
        "images.masks",
    ]
    .into();
    // A stage entry is a menu item, or a row of the command list (Help, "Commands…") that
    // opens its dialog.
    let entries: BTreeSet<&str> = crate::stages::entries().iter().map(|e| e.command).collect();
    let missing: Vec<&str> =
        COMMANDS.iter().map(|c| c.id).filter(|id| !shell.contains(id) && !entries.contains(id)).collect();
    assert!(missing.is_empty(), "registered commands with no GUI path: {missing:?}");
    for id in &shell {
        assert!(COMMANDS.iter().any(|c| c.id == *id), "{id} is not registered");
    }

    // `pipeline run` from the GUI gives the request of the CLI: the file by its absolute path
    // (a relative one made absolute, as the CLI does), and a request id.
    let recorder = Recorder::default();
    let mut s = Shell::new(Box::new(recorder.clone()), Vec::new());
    let file = "../../examples/stub-run.toml";
    s.open_pipeline(std::path::Path::new(file));
    s.run_pipeline();
    let sent = recorder.0.lock().map(|s| s.clone()).unwrap_or_default();
    let commands: Vec<&Command> = sent
        .iter()
        .filter_map(|r| match r {
            Request::Command(c) => Some(c),
            Request::Query(_) => None,
        })
        .collect();
    let expected = std::path::absolute(file).ok();
    assert!(
        matches!(&commands[..], [Command::PipelineRun { workflow: WorkflowSource::File { path }, request_id }]
            if Some(path) == expected.as_ref() && !request_id.is_empty()),
        "{sent:?}"
    );
}

/// Answers `work_volume.show` like the engine: a box, and a model frame whose Z is +X of the
/// component.
#[derive(Clone, Default)]
struct VolumeEngine(Arc<Mutex<Vec<(u64, Answer)>>>);

impl Backend for VolumeEngine {
    fn submit(&mut self, ticket: u64, request: Request) {
        let Request::Query(Query::WorkVolumeShow { component, .. }) = request else { return };
        let mut r = QueryResult::new("work_volume.show", Status::Ok);
        r.component = component;
        r.work_volume = Some(Box::new(parallaxcraft_client::WorkVolumeView {
            frame: parallaxcraft_client::component_frame(&"ab".repeat(32), 0),
            components: vec![0],
            volume: Some(parallaxcraft_client::VolumeNumbers {
                centre: [0.0; 3],
                axes: [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                half_extents: [1.0; 3],
                world_centre: [0.0; 3],
                world_extents: [2.0; 3],
                world_rotation: [1.0, 0.0, 0.0, 0.0],
                world_scale: 1.0,
                world_frame_rotation: [1.0, 0.0, 0.0, 0.0],
                world_translation: [0.0; 3],
            }),
            no_box: None,
            by_numbers: false,
            box_points: "most".into(),
            points: 8,
            points_outside: 0,
            user_box_stale: false,
            model_axes: Some([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            frame_of_other_box: false,
            up: None,
            frame_by_hand: false,
            hand_frame_stale: false,
            box_axes: None,
        }));
        if let Ok(mut answers) = self.0.lock() {
            answers.push((ticket, Answer::Query(r)));
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        self.0.lock().map(|mut a| std::mem::take(&mut *a)).unwrap_or_default()
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

/// Showing a product of a component brings its work volume into the 3D view and turns the
/// standard views to the model frame; a product of another frame does not take them over.
#[test]
fn a_shown_product_brings_the_work_volume_and_model_frame_of_its_component() {
    let frame = parallaxcraft_client::component_frame(&"ab".repeat(32), 0);
    let surface = ProductRow {
        header: "cd".repeat(32),
        kind: crate::stages::c08::KIND.into(),
        scope: "block".into(),
        current: true,
        out_of_date: None,
        job: "3".into(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: [("component".to_string(), "0".to_string()), ("frame".to_string(), frame.clone())].into(),
    };
    let mut s = Shell::new(Box::new(VolumeEngine::default()), crate::stages::entries());
    s.project = Some(PathBuf::from("/data/p"));
    s.show_product(&surface);
    s.poll();
    assert!(s.volumes.layer(&frame).is_some(), "the box, in the frame of the surface");
    s.axis_view(crate::navigate::AxisView::Top);
    let camera = s.view.camera;
    assert!(
        camera.eye[0] > camera.target[0] + 1.0 && (camera.eye[2] - camera.target[2]).abs() < 1e-9,
        "the top view looks down the model Z, here +X: {camera:?}"
    );
}

/// Answers a histogram query like the engine: the saved value 5 at revision `r7`, and counts for
/// the value asked.
#[derive(Clone, Default)]
struct HistogramEngine {
    sent: Arc<Mutex<Vec<Request>>>,
    answers: Arc<Mutex<Vec<(u64, Answer)>>>,
}

impl Backend for HistogramEngine {
    fn submit(&mut self, ticket: u64, request: Request) {
        if let Request::Query(Query::CloudHistogram { threshold, .. }) = &request {
            let mut r = QueryResult::new("cloud.histogram", Status::Ok);
            let (value, max, revision) = match threshold {
                ThresholdChoice::Saved { .. } => (5u8, None, Some("r7".to_string())),
                ThresholdChoice::Value { value } => (*value as u8, None, None),
                ThresholdChoice::Range { min, max } => (*min as u8, Some(*max as u8), None),
            };
            r.threshold = Some(value);
            r.threshold_max = max;
            r.revision = revision;
            r.histogram = Some(vec![1; 255]);
            let below = u64::from(value - 1);
            let above = max.map_or(0, |m| 255 - u64::from(m));
            r.counts = Some(SupportCounts { total: 255, kept: 255 - below - above, below, above });
            if let Ok(mut a) = self.answers.lock() {
                a.push((ticket, Answer::Query(r)));
            }
        }
        // The dry run of "Clean up project": three artifacts, 1.5 MB.
        if let Request::Command(Command::ProjectClean { dry_run: true, .. }) = &request {
            let mut r = CommandResult::new("project.clean", Status::Ok);
            r.counts = [("clean.removable", 3), ("clean.removable_bytes", 1_500_000), ("clean.kept", 9)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            if let Ok(mut a) = self.answers.lock() {
                a.push((ticket, Answer::Command(r)));
            }
        }
        if let Ok(mut sent) = self.sent.lock() {
            sent.push(request);
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        self.answers.lock().map(|mut a| std::mem::take(&mut *a)).unwrap_or_default()
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

/// "Clean up project" removes nothing before the user has seen the size it frees
/// (plans/fv/jobs.md §4.5): it opens with a dry run, Remove waits for its answer, and only Remove
/// sends the clean-up itself.
#[test]
fn the_cleanup_dialog_shows_the_size_before_it_removes() {
    let engine = HistogramEngine::default();
    let mut shell = Shell::new(Box::new(engine.clone()), Vec::new());
    shell.project = Some(PathBuf::from("/data/p"));
    let sent = |e: &HistogramEngine| e.sent.lock().map(|s| s.clone()).unwrap_or_default();
    shell.open_cleanup();
    assert!(matches!(
        sent(&engine).as_slice(),
        [Request::Command(Command::ProjectClean { dry_run: true, .. })]
    ));
    let blocked = shell.cleanup.as_ref().and_then(crate::shell::CleanupDialog::blocked);
    assert!(blocked.is_some(), "no Remove before the scan answers");
    shell.poll();
    let d = shell.cleanup.clone().expect("the dialog is open");
    assert_eq!(d.blocked(), None);
    assert!(d.lines()[0].contains("3 items, 1.5 MB"), "{:?}", d.lines());
    shell.run_cleanup();
    assert!(matches!(
        sent(&engine).last(),
        Some(Request::Command(Command::ProjectClean { dry_run: false, grace: None, .. }))
    ));
    assert!(shell.cleanup.is_none());
}

/// The dialog opens on the saved value of the engine, a typed value is counted by the engine
/// only when the rule accepts it, and Save sends the value with the revision that the dialog
/// read (so a value changed meanwhile is refused by the engine, not overwritten).
#[test]
fn the_threshold_dialog_counts_by_the_engine_and_saves_at_the_revision_it_read() {
    let engine = HistogramEngine::default();
    let mut shell = Shell::new(Box::new(engine.clone()), Vec::new());
    shell.project = Some(PathBuf::from("/data/p"));
    shell.products = vec![ProductRow {
        header: "cd".repeat(32),
        kind: "dense_cloud".into(),
        scope: "block".into(),
        current: true,
        out_of_date: None,
        job: "1".into(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: Default::default(),
    }];
    shell.open_threshold();
    shell.poll();
    let d = shell.threshold.clone().expect("the dialog is open");
    assert_eq!((d.saved, d.revision.as_deref(), d.text.as_str()), (Some(5), Some("r7"), "5"));
    assert_eq!(d.share_below(), Some(100.0 * 4.0 / 255.0));

    let asked = |engine: &HistogramEngine| engine.sent.lock().map(|s| s.len()).unwrap_or(0);
    let before = asked(&engine);
    if let Some(d) = shell.threshold.as_mut() {
        d.text = "256".into();
    }
    shell.threshold_edited();
    assert_eq!(asked(&engine), before, "a value the rule refuses is not asked");
    if let Some(d) = shell.threshold.as_mut() {
        d.text = "9".into();
    }
    shell.threshold_edited();
    shell.threshold_edited();
    assert_eq!(asked(&engine), before + 1, "one query for a new value, none for the same value");
    shell.poll();
    assert_eq!(shell.threshold.as_ref().and_then(|d| d.counts).map(|c| c.below), Some(8));
    // A maximum is asked as a range and saved with the value.
    if let Some(d) = shell.threshold.as_mut() {
        d.max_text = "20".into();
    }
    shell.threshold_edited();
    shell.poll();
    assert_eq!(shell.threshold.as_ref().and_then(|d| d.counts).map(|c| c.above), Some(235));

    shell.save_threshold();
    let sent = engine.sent.lock().map(|s| s.clone()).unwrap_or_default();
    assert!(
        matches!(sent.last(), Some(Request::Command(Command::ConfidenceThresholdSave {
            value: 9, max: Some(20), expected_revision: Some(r), ..
        })) if r == "r7"),
        "{:?}",
        sent.last()
    );
}

/// The export dialog shows the saved threshold that the engine gives (it does not set it), and
/// its run sends `points.export` with the cloud and folder named, as a job of this process; the
/// folder is kept for the files that the result names.
#[test]
fn the_export_dialog_shows_the_saved_threshold_and_runs_the_registered_command() {
    let engine = HistogramEngine::default();
    let mut shell = Shell::new(Box::new(engine.clone()), Vec::new());
    shell.project = Some(PathBuf::from("/data/p"));
    shell.products = vec![ProductRow {
        header: "cd".repeat(32),
        kind: "dense_cloud".into(),
        scope: "component:1".into(),
        current: true,
        out_of_date: None,
        job: "1".into(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: Default::default(),
    }];
    shell.open_export();
    shell.poll();
    assert_eq!(shell.export.as_ref().and_then(|d| d.threshold), Some(5));
    let out = std::path::absolute("/data/out").unwrap();

    if let Some(d) = shell.export.as_mut() {
        d.destination = out.display().to_string();
    }
    shell.run_export();
    let sent = engine.sent.lock().map(|s| s.clone()).unwrap_or_default();
    assert!(
        matches!(sent.last(), Some(Request::Command(Command::PointsExport {
            cloud: Some(c), output, replace: false, ..
        })) if *c == "cd".repeat(32) && output == &out),
        "{:?}",
        sent.last()
    );
    assert_eq!(shell.job.as_ref().map(|j| (j.command.as_str(), j.running)), Some(("points.export", true)));
    assert_eq!(shell.exported_to, Some(out));
}

/// Answers the inventory queries as an engine would after C1, and records what is sent.
#[derive(Clone, Default)]
struct Inventory {
    sent: Arc<Mutex<Vec<Request>>>,
    answers: Arc<Mutex<Vec<(u64, Answer)>>>,
}

impl Inventory {
    fn answer(query: &Query) -> QueryResult {
        let image = |id: &str, eligible: bool, blur_px: Option<f64>| ImageRow {
            id: id.into(),
            label: format!("IMG_{id}"),
            path: format!("IMG_{id}.JPG"),
            width: 4000,
            height: 3000,
            eligible,
            excluded: false,
            source_missing: false,
            outcome: if eligible { "ok".into() } else { "source changed".into() },
            sensor: "1".into(),
            quality: if eligible { ImageQuality::Measured } else { ImageQuality::NotMeasured },
            sharpness: eligible.then_some(12.5),
            blur_px,
            thumbnail: format!("hash{id}"),
        };
        match query {
            Query::ImagesList { .. } => {
                let mut r = QueryResult::new("images.list", Status::Ok);
                r.image_total = Some(2);
                r.images = vec![image("0", true, Some(1.25)), image("1", false, None)];
                r
            }
            Query::ImagesSensors { .. } => {
                let mut r = QueryResult::new("images.sensors", Status::Ok);
                r.sensors = vec![stub_sensor()];
                r
            }
            Query::ImagesFiles { .. } => {
                let mut r = QueryResult::new("images.files", Status::Ok);
                r.file_total = Some(2);
                r.files = vec![
                    FileRow {
                        root: "/s".into(),
                        path: "IMG_0.JPG".into(),
                        outcome: "image".into(),
                        detail: "IMG_0".into(),
                    },
                    FileRow {
                        root: "/s".into(),
                        path: "copy.JPG".into(),
                        outcome: "duplicate".into(),
                        detail: "the same bytes as IMG_0".into(),
                    },
                ];
                r
            }
            Query::ImagesThumbnail { .. } => {
                let mut r = QueryResult::new("images.thumbnail", Status::Ok);
                let rgb = vec![200u8; 16 * 12 * 3];
                r.thumbnail = craft_jpeg::encode_baseline(
                    &rgb,
                    16,
                    12,
                    3,
                    90,
                    craft_jpeg::ChromaSubsampling::S420,
                    &[],
                )
                .ok();
                r
            }
            _ => QueryResult::new("products.list", Status::Ok),
        }
    }
}

impl Backend for Inventory {
    fn submit(&mut self, ticket: u64, request: Request) {
        if let Request::Query(q) = &request
            && let Ok(mut a) = self.answers.lock()
        {
            a.push((ticket, Answer::Query(Self::answer(q))));
        }
        if let Ok(mut sent) = self.sent.lock() {
            sent.push(request);
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        self.answers.lock().map(|mut a| std::mem::take(&mut *a)).unwrap_or_default()
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

/// The C1 entry (MVP-C1 GUI part): the Images pane shows what C1 gives for each image (with
/// its thumbnail), each sensor (with the reason it has no focal length), and each file of the
/// report; "Ingest images" in the Process menu sends `images.ingest` for the open project.
#[test]
fn the_inventory_view_shows_what_c1_gives_and_ingest_runs_from_the_process_menu() {
    let backend = Inventory::default();
    let mut shell = Shell::new(Box::new(backend.clone()), crate::stages::entries());
    shell.open_project(PathBuf::from("/data/p"));
    let w = Rc::new(RefCell::new(Window::new(shell)));
    let mut f = fixture(&w);
    f.idle(4);
    let texts = |f: &mut Fixture| -> Vec<String> {
        let tree = f.tree();
        tree.keys()
            .into_iter()
            .filter_map(|k| tree.value_of(k).or(tree.name_of(k)).map(str::to_string))
            .collect()
    };
    let has = |texts: &[String], part: &str| texts.iter().any(|t| t.contains(part));

    let shown = texts(&mut f);
    // The table (pxc-mlr): a caption per column, a cell per value.
    for part in [
        "Label",
        "Outcome",
        "IMG_0",
        "4000×3000",
        "Acme One (1)",
        "12.5",
        "1.25 px",
        "eligible",
        "not measured",
        "not eligible",
        "source changed",
        "Thumbnail of IMG_0",
    ] {
        assert!(shown.iter().any(|t| t == part), "{part:?} is not shown: {shown:?}");
    }
    assert_eq!(w.borrow().shell.thumbnails.len(), 2, "the thumbnails of the visible rows");
    assert_eq!(undrawable(&f), Vec::<String>::new());

    // A click on the caption of a column the engine sorts by asks for the list in that order.
    let sharpness = f.by_label("Sharpness").expect("the Sharpness caption");
    f.click(&sharpness).idle(3);
    let sent = backend.sent.lock().map(|s| s.clone()).unwrap_or_default();
    assert!(
        matches!(sent.last(), Some(Request::Query(Query::ImagesList { sort: ImageSort::Sharpness, .. }))),
        "{:?}",
        sent.last()
    );
    let marks = texts(&mut f).iter().filter(|t| *t == "sorted, lowest first").count();
    assert_eq!(marks, 1, "one caption has the mark of the order");

    let sensors = f.by_label("Sensors").expect("the Sensors part");
    f.click(&sensors).idle(2);
    let shown = texts(&mut f);
    assert!(has(&shown, "No focal length: the images have no focal length"), "{shown:?}");
    assert!(has(&shown, "Split by: lens_model"), "{shown:?}");
    assert_eq!(undrawable(&f), Vec::<String>::new());

    let report = f.by_label("File report").expect("the file report part");
    f.click(&report).idle(3);
    let shown = texts(&mut f);
    assert!(has(&shown, "/s  copy.JPG  duplicate: the same bytes as IMG_0"), "{shown:?}");
    assert_eq!(undrawable(&f), Vec::<String>::new());

    let process = f.by_label("Process").expect("the Process menu");
    f.click(&process).idle(2);
    let item = f.by_label("Ingest images…").expect("the C1 menu item");
    f.click(&item).idle(2);
    let run = f.by_label("OK").expect("the OK of the dialog");
    f.click(&run).idle(2);
    let sent = backend.sent.lock().map(|s| s.clone()).unwrap_or_default();
    assert!(
        sent.iter().any(|r| matches!(r, Request::Command(Command::ImagesIngest { project, request_id, .. })
            if project == &PathBuf::from("/data/p") && !request_id.is_empty())),
        "{sent:?}"
    );
}

/// The points of one block of the engine's clouds.
const BLOCK: u64 = 1 << 16;

/// Answers `cloud.points` like the engine, in pages of at most `limit` points, from a cloud of
/// `total` points in blocks of [`BLOCK`] (point `i` lies at x = `i`): all of them in order, or
/// the even sample of a `spread` (the bit-reversed rank of the index in its block). Answers
/// `cloud.levels` with a root of 16 of them over two leaves of a half each.
#[derive(Clone)]
struct PointsEngine {
    total: u64,
    asked: Arc<Mutex<Vec<Query>>>,
    answers: Arc<Mutex<Vec<(u64, Answer)>>>,
}

impl Backend for PointsEngine {
    fn submit(&mut self, ticket: u64, request: Request) {
        let Request::Query(query) = request else { return };
        let point = |i: u64| CloudPoint {
            key: format!("point:{i:016x}"),
            position: [i as f64, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            colour: Some([1, 2, 3]),
            support: 1,
        };
        if let Query::CloudLevels { node, .. } = &query {
            let half = self.total / 2;
            let mut r = QueryResult::new("cloud.levels", Status::Ok);
            let node_of = |from: u64, to: u64, children: Vec<u32>, points: u64| CloudLevelNode {
                lo: [from as f64, -1.0, -1.0],
                hi: [to as f64, 1.0, 1.0],
                error: if children.is_empty() { 0.0 } else { self.total as f64 / 16.0 },
                children,
                points,
            };
            match node {
                None => {
                    let nodes = vec![
                        node_of(0, self.total, vec![1, 2], 16),
                        node_of(0, half, vec![], half),
                        node_of(half, self.total, vec![], self.total - half),
                    ];
                    r.cloud_levels = Some(Box::new(CloudLevels { stored_points: self.total, nodes }));
                }
                Some(0) => r.points = (0..16).map(|i| point(i * (self.total - 1) / 15)).collect(),
                Some(1) => r.points = (0..half).map(point).collect(),
                Some(_) => r.points = (half..self.total).map(point).collect(),
            }
            if let Ok(mut a) = self.answers.lock() {
                a.push((ticket, Answer::Query(r)));
            }
        }
        if let Query::CloudPoints { from, limit, spread, .. } = &query {
            let keeps = |i: u64| match spread {
                None => true,
                Some(s) => {
                    let bits = s.stride.trailing_zeros();
                    let offset = (i % BLOCK) & (s.stride - 1);
                    let rank = if bits == 0 { 0 } else { offset.reverse_bits() >> (64 - bits) };
                    (s.first_rank..s.end_rank).contains(&rank)
                }
            };
            let start = from.as_deref().and_then(|f| f.parse::<u64>().ok()).unwrap_or(0);
            let mut kept = (start..self.total).filter(|&i| keeps(i));
            let page: Vec<u64> = kept.by_ref().take(*limit as usize).collect();
            let mut r = QueryResult::new("cloud.points", Status::Ok);
            r.points = page.iter().map(|&i| CloudPoint { key: i.to_string(), ..point(i) }).collect();
            r.next = kept.next().map(|i| i.to_string());
            if let Ok(mut a) = self.answers.lock() {
                a.push((ticket, Answer::Query(r)));
            }
        }
        if let Ok(mut asked) = self.asked.lock() {
            asked.push(query);
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        self.answers.lock().map(|mut a| std::mem::take(&mut *a)).unwrap_or_default()
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

/// A shell showing a dense cloud of `total` points from the fake engine.
fn cloud_shell(total: u64) -> (PointsEngine, Shell, ProductRow) {
    let engine = PointsEngine { total, asked: Arc::default(), answers: Arc::default() };
    let entry: &'static StageUi = &crate::stages::c06::DENSE_CLOUD;
    let mut shell = Shell::new(Box::new(engine.clone()), vec![entry]);
    shell.project = Some(PathBuf::from("/data/p"));
    let row = ProductRow {
        header: "cd".repeat(32),
        kind: "dense_cloud".into(),
        scope: "component:0".into(),
        current: true,
        out_of_date: None,
        job: "1".into(),
        counts: [("points".to_string(), total)].into(),
        limits: Vec::new(),
        settings: Default::default(),
    };
    (engine, shell, row)
}

/// The x of the drawn points of the shell's one layer.
fn drawn_x(shell: &Shell) -> Vec<u64> {
    shell.layers[0].geometry().iter().flat_map(|g| &g.vertices).map(|v| v.position[0] as u64).collect()
}

/// Showing a dense cloud reads all its points page by page through `cloud.points` (threshold 1:
/// the view does not filter), never past the end, and draws them; nothing is sent as a command.
#[test]
fn a_shown_dense_cloud_is_read_page_by_page() {
    let (engine, mut shell, row) = cloud_shell(25_001);
    shell.show_product(&row);
    shell.show_product(&row);
    for _ in 0..5 {
        shell.poll();
    }
    let asked = engine.asked.lock().map(|a| a.clone()).unwrap_or_default();
    assert_eq!(asked.len(), 1, "one page of at most 262,144 points, asked once: {asked:?}");
    assert!(asked.iter().all(|q| matches!(
        q,
        Query::CloudPoints { threshold: ThresholdChoice::Value { value: 1 }, spread: None, .. }
    )));
    assert_eq!(shell.layers.len(), 1);
    assert_eq!(drawn_x(&shell).len(), 25_001, "every point drawn");
    assert_eq!(shell.layers[0].shows_less(), None, "the whole cloud fits the view budget");
}

/// A dense cloud with an octree is drawn by its nodes and never read page by page: its root comes
/// first and frames the whole cloud, then the nodes the camera needs; an answer for the layer
/// before (hidden and shown again) is dropped; with room for the root and a leaf only, the view
/// stays at the root and says that it draws a coarser level.
#[test]
fn a_shown_cloud_with_an_octree_is_drawn_by_its_levels() {
    let (engine, mut shell, mut row) = cloud_shell(20_000);
    row.counts.insert(parallaxcraft_commands::LEVEL_NODES.into(), 3);
    let viewport = [800.0, 600.0];
    shell.show_product(&row);
    let mut now = 0.0;
    let mut step = |shell: &mut Shell| {
        now += 1.0;
        shell.read_tiles(now, viewport);
    };
    step(&mut shell);
    shell.poll();
    step(&mut shell);
    // The root is on its way: the product is hidden and shown again.
    shell.hide_product(&row.header);
    shell.show_product(&row);
    shell.poll();
    assert!(drawn_x(&shell).is_empty() && shell.layers[0].outline().next().is_none(), "a late root");
    step(&mut shell);
    shell.poll();
    step(&mut shell);
    shell.poll();
    assert!(!shell.view_fitted, "the root frames the view");
    shell.frame_products();
    let camera = shell.view.camera;
    assert!((camera.target[0] - 19_999.0 / 2.0).abs() < 1.0, "{camera:?}");
    for _ in 0..3 {
        step(&mut shell);
        shell.poll();
    }
    step(&mut shell);
    assert_eq!(drawn_x(&shell).len(), 20_000, "every point the screen needs");
    assert_eq!(shell.layers[0].shows_less(), None);
    assert!(shell.view_fitted && shell.view.camera == camera, "the leaves do not move the camera");
    let asked = engine.asked.lock().map(|a| a.clone()).unwrap_or_default();
    assert!(asked.iter().all(|q| matches!(q, Query::CloudLevels { .. })), "{asked:?}");

    shell.view_memory = ViewMemory { gpu: 15_000 * FACE_VERTEX_BYTES, available: || None };
    step(&mut shell);
    assert_eq!(drawn_x(&shell).len(), 16);
    let less = shell.layers[0].shows_less().unwrap_or_default();
    assert!(less.contains("coarser") && less.contains("16 of 20000 points"), "{less}");
}

/// Answers `orientation.points` and `surface.mesh` like the engine, in pages of at most `limit`
/// items: two cameras, then `tie_points` tie points; `faces` faces, face `i` at x = `i` × `spread`,
/// its first vertex coloured and the others with no colour sample. A surface whose header starts
/// with `ee` is refused. The photo colours of the tie points are made for the first
/// `colour_asks` pages that ask for them.
#[derive(Clone, Default)]
struct ViewEngine {
    tie_points: u64,
    faces: u64,
    spread: f64,
    colour_asks: u64,
    answers: Arc<Mutex<Vec<(u64, Answer)>>>,
}

impl Backend for ViewEngine {
    fn submit(&mut self, ticket: u64, request: Request) {
        let Request::Query(query) = request else { return };
        let page = |from: &Option<String>, limit: u64, total: u64| {
            let start = from.as_deref().and_then(|f| f.parse::<u64>().ok()).unwrap_or(0);
            (start, (start + limit).min(total))
        };
        let r = match &query {
            Query::OrientationPoints { from: None, .. } => {
                let mut r = QueryResult::new("orientation.points", Status::Ok);
                let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                r.cameras = (0..2)
                    .map(|i| OrientedCamera {
                        image: i,
                        centre: [i as f64, 0.0, -5.0],
                        axes,
                        half_extent: Some([0.5, 0.4]),
                    })
                    .collect();
                r.next = Some("0".into());
                r
            }
            Query::OrientationPoints { from, limit, colouring, .. } => {
                let (start, end) = page(from, *limit, self.tie_points);
                let mut r = QueryResult::new("orientation.points", Status::Ok);
                r.tie_points = (start..end).map(|i| [i as f64, 1.0, 0.0]).collect();
                if *colouring == Some(parallaxcraft_commands::review::PointColouring::photo()) {
                    let making = self.colour_asks > 0;
                    self.colour_asks = self.colour_asks.saturating_sub(1);
                    if !making {
                        r.tie_point_colours = (start..end).map(|i| [i as u8, 7, 9]).collect();
                    }
                    r.photo_colours = Some(if making { PhotoColours::Making } else { PhotoColours::Ready });
                }
                r.next = (end < self.tie_points).then(|| end.to_string());
                r
            }
            Query::SurfaceMesh { surface, .. } if surface.starts_with("ee") => QueryResult::refused(
                "surface.mesh",
                Status::Refused,
                "not a published surface of this project",
            ),
            Query::SurfaceMesh { from, limit, spread, .. } => {
                // A sample lists the faces whose rank (the bit-reversed index mod the stride) is
                // in its range; `from` counts them.
                let faces: Vec<u64> = match spread {
                    None => (0..self.faces).collect(),
                    Some(s) => {
                        let bits = s.stride.trailing_zeros();
                        let rank =
                            |i: u64| if bits == 0 { 0 } else { (i % s.stride).reverse_bits() >> (64 - bits) };
                        (0..self.faces).filter(|i| (s.first_rank..s.end_rank).contains(&rank(*i))).collect()
                    }
                };
                let (start, end) = page(from, *limit, faces.len() as u64);
                let mut r = QueryResult::new("surface.mesh", Status::Ok);
                r.faces = faces[start as usize..end as usize]
                    .iter()
                    .map(|&i| {
                        let x = i as f64 * self.spread;
                        SurfaceFace {
                            positions: [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 1.0, 0.0]],
                            colours: [Some([9, 9, 9]), None, None],
                        }
                    })
                    .collect();
                r.next = (end < faces.len() as u64).then(|| end.to_string());
                r
            }
            _ => return,
        };
        if let Ok(mut a) = self.answers.lock() {
            a.push((ticket, Answer::Query(r)));
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        self.answers.lock().map(|mut a| std::mem::take(&mut *a)).unwrap_or_default()
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

/// A current product row of `kind` in the frame `f`.
fn shown_row(kind: &str, header: &str) -> ProductRow {
    ProductRow {
        header: header.into(),
        kind: kind.into(),
        scope: "block".into(),
        current: true,
        out_of_date: None,
        job: "1".into(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: [("frame".to_string(), "f".to_string())].into(),
    }
}

/// The vertices of each topology of the layer of `header`.
fn vertices_of(shell: &Shell, header: &str, topology: Topology) -> usize {
    let layer = shell.layers.iter().find(|l| l.product().header == header);
    layer
        .map_or(0, |l| l.geometry().iter().filter(|g| g.topology == topology).map(|g| g.vertices.len()).sum())
}

/// The orientation and the surface are drawn through their page reads, together in one frame:
/// the cameras as frusta, every tie point over two pages, and the faces as triangles with a
/// vertex of no colour sample in the not-observed colour. A refused page says its reason on the
/// row of its product (pxc-sfo5).
#[test]
fn a_shown_orientation_and_surface_hold_their_cameras_tie_points_and_triangles() {
    let engine = ViewEngine { tie_points: 100_001, faces: 7, spread: 1.0, ..Default::default() };
    let mut shell = Shell::new(Box::new(engine), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    let (orientation, surface, refused) = ("ab".repeat(32), "cd".repeat(32), "ee".repeat(32));
    shell.show_product(&shown_row(crate::stages::c03::KIND, &orientation));
    shell.add_product(&shown_row(crate::stages::c08::KIND, &surface));
    shell.add_product(&shown_row(crate::stages::c09::KIND, &refused));
    for _ in 0..5 {
        shell.poll();
    }
    // Each camera: four edges to the corners, the image rectangle, and the two lines of its up mark.
    assert_eq!(vertices_of(&shell, &orientation, Topology::Lines), 2 * 10 * 2, "the frusta");
    assert_eq!(vertices_of(&shell, &orientation, Topology::Points), 100_001, "every tie point");
    assert_eq!(vertices_of(&shell, &surface, Topology::Triangles), 7 * 3, "every face");
    let layer = shell.layers.iter().find(|l| l.product().header == surface).unwrap();
    let colours: Vec<[u8; 4]> = layer.geometry()[0].vertices[..3].iter().map(|v| v.colour).collect();
    let unobserved = parallaxcraft_view3d::products::NOT_OBSERVED;
    assert_eq!(colours, [[9, 9, 9, 255], unobserved, unobserved]);
    assert_eq!(layer.geometry()[0].normals.len(), 7 * 3, "the normals the shaded mode lights");
    let composition = compose(&shell.layers, |a, b| a == b);
    assert_eq!((composition.drawn.len(), composition.held_back.len()), (3, 0));
    let rows = crate::view::layer_rows(&shell);
    let row = rows.iter().find(|(h, _)| h == &refused).map(|(_, text)| text.as_str()).unwrap_or("");
    assert!(row.contains("not a published surface of this project"), "{row}");
}

/// A shown orientation draws its tie points at once and takes their photo colours when the engine
/// has made them, in place: the view asks again after a while, not at every frame, and no page is
/// read twice for them.
#[test]
fn shown_tie_points_take_their_photo_colours_once_the_engine_has_made_them() {
    let engine = ViewEngine { tie_points: 3, colour_asks: 2, ..Default::default() };
    let mut shell = Shell::new(Box::new(engine), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    shell.show_product(&shown_row(crate::stages::c03::KIND, &"ab".repeat(32)));
    for _ in 0..3 {
        shell.poll();
    }
    let drawn = |shell: &Shell| -> Vec<[u8; 4]> {
        let points = shell.layers[0].geometry().iter().filter(|g| g.topology == Topology::Points);
        points.flat_map(|g| &g.vertices).map(|v| v.colour).collect()
    };
    let plain = drawn(&shell);
    assert_eq!(plain.len(), 3, "the points do not wait for their colours");
    // The first ask was the page; the second, at the first frame, still finds them being made.
    assert!(shell.read_tiles(0.0, [100.0, 100.0]), "the view draws again to ask");
    shell.poll();
    shell.read_tiles(0.1, [100.0, 100.0]);
    shell.poll();
    assert_eq!(drawn(&shell), plain, "not asked again at the next frame");
    shell.read_tiles(1.0, [100.0, 100.0]);
    shell.poll();
    assert_eq!(drawn(&shell), [[0, 7, 9, 255], [1, 7, 9, 255], [2, 7, 9, 255]]);
    assert!(!shell.read_tiles(2.0, [100.0, 100.0]), "nothing is waited for");
}

/// The view frames its products again as later pages and products come, until the user moves
/// the camera: the first page alone does not decide the view (pxc-sfo5: a dense cloud framed on
/// its first page left the cameras and the surface out of view).
#[test]
fn the_view_frames_later_pages_and_products_until_the_camera_is_moved() {
    // Two pages of faces (100,000 and 50,000) along x from 0 to 1,500.
    let engine = ViewEngine { tie_points: 1, faces: 150_000, spread: 0.01, ..Default::default() };
    let mut shell = Shell::new(Box::new(engine), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    shell.show_product(&shown_row(crate::stages::c08::KIND, &"cd".repeat(32)));
    shell.poll();
    shell.frame_products();
    let first = shell.view.camera.target[0];
    shell.poll();
    assert!(!shell.view_fitted, "the second page frames the view again");
    shell.frame_products();
    let second = shell.view.camera.target[0];
    assert!(second > first + 100.0, "the view takes the second page in: {first} then {second}");
    // The user moves the camera: a new product does not move it back.
    let mut moved = shell.view.camera;
    moved.eye[2] += 10.0;
    shell.view.apply(parallaxcraft_commands::view::ViewAction::Camera { camera: moved });
    shell.add_product(&shown_row(crate::stages::c03::KIND, &"ab".repeat(32)));
    for _ in 0..3 {
        shell.poll();
    }
    assert!(shell.view_fitted && shell.view.camera == moved, "the camera stays where the user put it");
}

/// A shown product can be hidden: its layer goes, and a page asked before the hide never lands
/// in the product shown again, which holds each face once (pxc-sfo5).
#[test]
fn a_hidden_product_drops_its_pages_and_is_read_again_when_shown() {
    let engine = ViewEngine { faces: 7, spread: 1.0, ..Default::default() };
    let mut shell = Shell::new(Box::new(engine), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    let surface = "cd".repeat(32);
    let row = shown_row(crate::stages::c08::KIND, &surface);
    shell.show_product(&row);
    shell.hide_product(&surface);
    assert!(shell.layers.is_empty() && shell.view.products.is_empty());
    shell.show_product(&row);
    for _ in 0..3 {
        shell.poll();
    }
    assert_eq!(vertices_of(&shell, &surface, Topology::Triangles), 7 * 3, "each face once");
}

/// Showing a product shows it alone, in both orders: the product shown before is hidden, the
/// new one is read and framed while the camera is the view's own, and a camera the user moved
/// stays for a product of the same frame. Adding keeps both (pxc-sfo5: a dense cloud shown first
/// covered a surface or the tie points shown after it, so they seemed not drawn).
#[test]
fn showing_a_product_shows_it_alone_and_adding_keeps_the_others() {
    let engine = ViewEngine { tie_points: 50, faces: 7, spread: 100.0, ..Default::default() };
    let mut shell = Shell::new(Box::new(engine), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    let (orientation, surface) = ("ab".repeat(32), "cd".repeat(32));
    let shown =
        |shell: &Shell| -> Vec<String> { shell.layers.iter().map(|l| l.product().header.clone()).collect() };
    for (a, b, kind_b) in [
        (&orientation, &surface, crate::stages::c08::KIND),
        (&surface, &orientation, crate::stages::c03::KIND),
    ] {
        let kind_a = if a == &orientation { crate::stages::c03::KIND } else { crate::stages::c08::KIND };
        shell.show_product(&shown_row(kind_a, a));
        for _ in 0..3 {
            shell.poll();
        }
        shell.frame_products();
        let framed_a = shell.view.camera;
        shell.show_product(&shown_row(kind_b, b));
        for _ in 0..3 {
            shell.poll();
        }
        assert_eq!(shown(&shell), std::slice::from_ref(b), "only the product shown last");
        assert_eq!(shell.view.products.len(), 1);
        assert!(vertices_of(&shell, b, Topology::Points) + vertices_of(&shell, b, Topology::Triangles) > 0);
        assert!(!shell.view_fitted, "the view frames the new product");
        shell.frame_products();
        assert_ne!(shell.view.camera, framed_a, "framed on the product shown, not the one before");
    }
    // A camera the user moved stays when the product shown is in the frame of the view.
    let mut moved = shell.view.camera;
    moved.eye[2] += 10.0;
    shell.view.apply(parallaxcraft_commands::view::ViewAction::Camera { camera: moved });
    shell.show_product(&shown_row(crate::stages::c08::KIND, &surface));
    assert!(shell.view_fitted && shell.view.camera == moved, "the user's camera stays");
    shell.add_product(&shown_row(crate::stages::c03::KIND, &orientation));
    assert_eq!(shown(&shell), [surface.clone(), orientation.clone()], "added beside");
}

/// A cloud over the view budget is shown as an even sample of the whole object: its first page
/// alone holds points of every block (the first view shows all of it, not its first region),
/// the levels fill it to within one page of the budget and never past it, no point comes twice, and the view
/// says it shows a sample. The reads stay a few per level: the page count follows the points
/// drawn, not the size of the cloud.
#[test]
fn a_cloud_over_the_budget_is_shown_as_an_even_sample_of_every_block() {
    let total: u64 = 1_000_000;
    let blocks = total.div_ceil(BLOCK);
    let (engine, mut shell, row) = cloud_shell(total);
    let budget = 300_000;
    shell.view_memory = ViewMemory { gpu: budget * FACE_VERTEX_BYTES, available: || None };
    shell.show_product(&row);
    shell.poll();
    let first: BTreeSet<u64> = drawn_x(&shell).iter().map(|x| x / BLOCK).collect();
    assert_eq!(first.len() as u64, blocks, "the first page holds every block");
    for _ in 0..100 {
        shell.poll();
    }
    let x = drawn_x(&shell);
    let unique: BTreeSet<u64> = x.iter().copied().collect();
    assert_eq!(unique.len(), x.len(), "no point twice");
    // Within one rank of the budget: a rank holds at most one page of points.
    assert!(x.len() as u64 <= budget && x.len() as u64 + BLOCK > budget, "{} of {budget}", x.len());
    // Even: every block holds its share of the sample, within one point per rank.
    let mut per_block = vec![0u64; blocks as usize];
    for p in &x {
        per_block[(p / BLOCK) as usize] += 1;
    }
    let full_share = BLOCK * x.len() as u64 / total;
    assert!(
        per_block[..per_block.len() - 1].iter().all(|n| n.abs_diff(full_share) * 50 < full_share),
        "{per_block:?}"
    );
    let less = shell.layers[0].shows_less().unwrap_or_default();
    assert!(less.contains("even sample") && less.contains("1000000"), "{less}");
    let asked = engine.asked.lock().map(|a| a.len()).unwrap_or_default();
    assert!(asked as u64 <= 2 * budget.div_ceil(BLOCK) + 8, "{asked} pages");
    // A machine whose memory holds it takes the whole cloud, still by levels.
    let (_, mut shell, row) = cloud_shell(total);
    shell.view_memory = ViewMemory { gpu: 2_000_000 * FACE_VERTEX_BYTES, available: || None };
    shell.show_product(&row);
    for _ in 0..200 {
        shell.poll();
    }
    assert_eq!(drawn_x(&shell).len() as u64, total);
    assert_eq!(shell.layers[0].shows_less(), None);
}

/// A surface over the view budget is shown as an even sample of its faces (pxc-1xyl), as a
/// cloud is: the first page spans the whole surface, the layer holds whole faces within the
/// budget, each face once, and its row says how many faces of how many it shows.
#[test]
fn a_surface_over_the_budget_is_shown_as_an_even_sample_of_its_faces() {
    let total = 400_000u64;
    let engine = ViewEngine { faces: total, spread: 1.0, ..Default::default() };
    let mut shell = Shell::new(Box::new(engine), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    let budget = 3 * 100_000 + 2;
    shell.view_memory = ViewMemory { gpu: budget * FACE_VERTEX_BYTES, available: || None };
    let surface = "cd".repeat(32);
    let mut row = shown_row(crate::stages::c08::KIND, &surface);
    row.counts.insert("faces".into(), total);
    shell.show_product(&row);
    shell.poll();
    let first = drawn_x(&shell);
    let (lo, hi) = (first.iter().min().copied(), first.iter().max().copied());
    assert!(lo < Some(total / 100) && hi > Some(total - total / 100), "the first page spans the surface");
    for _ in 0..20 {
        shell.poll();
    }
    let x = drawn_x(&shell);
    assert!(x.len() % 3 == 0 && x.len() as u64 <= budget && x.len() as u64 > budget / 2, "{}", x.len());
    let faces: BTreeSet<u64> = x.iter().step_by(3).copied().collect();
    assert_eq!(faces.len() * 3, x.len(), "each face once");
    let rows = crate::view::layer_rows(&shell);
    let text = rows.iter().find(|(h, _)| h == &surface).map(|(_, t)| t.as_str()).unwrap_or("");
    assert!(text.contains(&format!("even sample of {} of {total} faces", faces.len())), "{text}");
}

/// A host whose file service is `files`, as the app installs craft-dialogs' native one.
fn host_with(files: &Arc<craft_host::ScriptedFiles>) -> Arc<craft_host::Host> {
    let app = craft_host::AppInfo { id: "parallaxcraft", name: parallaxcraft_types::APP_NAME, version: "0" };
    let files: Arc<dyn craft_host::Files> = files.clone();
    Arc::new(craft_host::Host::builder(app).files(files).build())
}

/// Each File and Process menu path action opens the system's picker of its kind (open, several,
/// folder or save) with its file types, and runs its command on the answer: a new project is its
/// head file `site.pxc`, an open of its `.files` folder opens its head file, and several photo
/// files keep every path. A pipeline file opens its dialog first.
#[test]
fn a_path_action_opens_its_picker_and_runs_the_chosen_path() {
    use craft_host::{PickKind, Picked};
    // The shell makes a chosen path absolute (on Windows a drive is added).
    let p = |text: &str| std::path::absolute(text).unwrap();
    let cases: [(PathAsk, PickKind, &str, Picked); 6] = [
        (
            PathAsk::NewProject,
            PickKind::Save,
            "pxc",
            Picked::Saved { path: p("/d/site.pxc"), file_type: Some(0) },
        ),
        (PathAsk::OpenProject, PickKind::Open, "pxc", Picked::Paths(vec![p("/d/site.pxc")])),
        (PathAsk::AddPhotos, PickKind::Folder, "", Picked::Paths(vec![p("/d/shoot")])),
        (
            PathAsk::AddPhotoFiles,
            PickKind::OpenMany,
            "jpg",
            Picked::Paths(vec![p("/d/s/a.jpg"), p("/d/s/b.JPG")]),
        ),
        (PathAsk::RunPipeline, PickKind::Open, "toml", Picked::Paths(vec![p("/d/run.toml")])),
        (PathAsk::LocatePhotos, PickKind::Folder, "", Picked::Paths(vec![p("/d/moved")])),
    ];
    for (ask, kind, extension, picked) in cases {
        let recorder = Recorder::default();
        let w = window(&recorder);
        w.borrow_mut().shell.job = None;
        let files = Arc::new(craft_host::ScriptedFiles::answering([picked]));
        let mut f = fixture(&w);
        f.host(host_with(&files));
        w.borrow_mut().shell.ask_path(ask);
        f.idle(3);
        let asked = files.requests();
        assert_eq!(asked.len(), 1, "{ask:?}: one picker");
        assert_eq!(asked[0].kind, kind, "{ask:?}");
        let offered = asked[0].filters.iter().flat_map(|f| f.extensions.iter()).any(|e| e == extension);
        assert!(extension.is_empty() || offered, "{ask:?}: the picker offers .{extension}");
        assert!(w.borrow().shell.path_ask.is_none(), "{ask:?}: the chosen path runs at once");
        if ask == PathAsk::RunPipeline {
            // A pipeline file opens in its dialog (switches, estimate) before it runs.
            let shown = w.borrow().shell.pipeline.as_ref().map(|d| d.path.clone());
            assert_eq!(shown, Some(p("/d/run.toml")), "{ask:?}");
            continue;
        }
        let sent = recorder.0.lock().map(|s| s.clone()).unwrap_or_default();
        let command = sent.iter().find_map(|r| match r {
            Request::Command(c) => Some(c.clone()),
            Request::Query(_) => None,
        });
        let ran = match (ask, command) {
            (PathAsk::NewProject, Some(Command::ProjectCreate { path, .. })) => path == p("/d/site.pxc"),
            (PathAsk::OpenProject, Some(Command::ProjectOpen { path })) => path == p("/d/site.pxc"),
            (PathAsk::AddPhotos, Some(Command::ImagesAdd { folder, files, .. })) => {
                folder == p("/d/shoot") && files.is_empty()
            }
            (PathAsk::AddPhotoFiles, Some(Command::ImagesAdd { folder, files, .. })) => {
                folder == p("/d/s") && files.len() == 2
            }
            (PathAsk::LocatePhotos, Some(Command::ImagesRelink { folder, images, .. })) => {
                folder == p("/d/moved") && images.is_empty()
            }
            _ => false,
        };
        assert!(ran, "{ask:?}: {sent:?}");
    }
}

/// The picker is a path action's one dialog (owner report on pxc-nyu): no typed-path dialog
/// behind it while it is open, and Cancel cancels the action. Only a picker that cannot open
/// brings the typed-path dialog, whose Browse tries the picker again and whose dialog stays
/// when that one is cancelled.
#[test]
fn a_path_action_shows_one_dialog_and_types_only_without_a_picker() {
    use craft_host::Picked;
    let recorder = Recorder::default();
    let w = window(&recorder);
    w.borrow_mut().shell.job = None;
    let files = Arc::new(craft_host::ScriptedFiles::held());
    let mut f = fixture(&w);
    f.host(host_with(&files));
    w.borrow_mut().shell.ask_path(PathAsk::OpenProject);
    f.idle(3);
    assert_eq!(files.open(), 1, "the picker is open");
    assert!(f.by_label("Browse…").is_none(), "no typed-path dialog behind the picker");
    files.answer(Picked::Cancelled);
    f.idle(3);
    assert!(w.borrow().shell.path_ask.is_none(), "Cancel in the picker cancels the action");
    assert!(f.by_label("Browse…").is_none());
    let sent = recorder.0.lock().map(|s| s.clone()).unwrap_or_default();
    assert!(!sent.iter().any(|r| matches!(r, Request::Command(Command::ProjectOpen { .. }))), "{sent:?}");

    w.borrow_mut().shell.ask_path(PathAsk::OpenProject);
    f.idle(3);
    files.answer(Picked::Unavailable("no portal".into()));
    f.idle(3);
    assert!(w.borrow().shell.path_ask.is_some(), "a picker that cannot open leaves the typed path");
    let browse = f.by_label("Browse…").expect("the Browse button of the typed-path dialog");
    f.click(&browse).idle(3);
    assert_eq!(files.requests().len(), 3, "Browse opens the picker again");
    assert!(f.by_label("Browse…").is_some(), "the typed-path dialog stays under its Browse");
    files.answer(Picked::Cancelled);
    f.idle(3);
    assert!(w.borrow().shell.path_ask.is_some(), "a cancelled Browse keeps the typed-path dialog");
}

/// The destination of a point export has a Browse button: a Save picker of the export purpose,
/// whose answer fills the field.
#[test]
fn an_export_destination_is_chosen_in_a_save_picker() {
    let engine = HistogramEngine::default();
    let mut shell = Shell::new(Box::new(engine), Vec::new());
    shell.project = Some(PathBuf::from("/data/p"));
    shell.products = vec![ProductRow {
        header: "cd".repeat(32),
        kind: "dense_cloud".into(),
        scope: "component:1".into(),
        current: true,
        out_of_date: None,
        job: "1".into(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: Default::default(),
    }];
    shell.open_export();
    let w = Rc::new(RefCell::new(Window::new(shell)));
    let picked = craft_host::Picked::Saved { path: PathBuf::from("/data/out/points"), file_type: None };
    let files = Arc::new(craft_host::ScriptedFiles::answering([picked]));
    let mut f = fixture(&w);
    f.host(host_with(&files));
    f.idle(2);
    let browse = f.by_label("Browse…").expect("the Browse button of the destination");
    f.click(&browse).idle(3);
    let asked = files.requests();
    assert_eq!(asked.len(), 1);
    assert_eq!(
        (asked[0].kind, asked[0].purpose.as_str()),
        (craft_host::PickKind::Save, crate::paths::EXPORT)
    );
    let destination = w.borrow().shell.export.as_ref().map(|d| d.destination.clone());
    assert_eq!(destination.as_deref(), Some("/data/out/points"));
}

/// pxc-qvzt, pxc-lu1v: the fills egui paints and the ink of craft-ui's widgets come from one
/// theme. With no answer from the OS (Xvfb) the tokens resolved light while egui fell back to
/// dark, and the menu titles and tree rows drew dark text on a dark panel. In both modes egui's
/// theme is the tokens' one, its colours are the theme's, and every ink stands out from every
/// fill it is drawn on.
#[test]
fn egui_fills_follow_the_token_mode() {
    use craft_theme::{Contrast, Mode};
    fn luminance(c: egui::Color32) -> f32 {
        let lin = |v: u8| {
            let v = f32::from(v) / 255.0;
            if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    }
    let recorder = Recorder::default();
    let w = window(&recorder);
    let mut f = fixture(&w);
    for (mode, theme) in [
        (None, egui::Theme::Light),
        (Some(Mode::Dark), egui::Theme::Dark),
        (Some(Mode::Light), egui::Theme::Light),
    ] {
        if let Some(mode) = mode {
            f.theme(mode, Contrast::Standard).settle();
        }
        let ctx = f.ctx().clone();
        assert_eq!(ctx.theme(), theme, "{mode:?}: egui's theme is the tokens' mode");
        let v = ctx.global_style().visuals.clone();
        let text = crate::ink::ink(&ctx).text;
        assert_eq!(
            v.widgets.noninteractive.fg_stroke.color, text,
            "{mode:?}: egui writes in the theme's ink"
        );
        let weak = v.weak_text_color.expect("the theme's muted ink");
        let (selected, on_selected) = (v.selection.bg_fill, v.selection.stroke.color);
        for (what, ink, fill) in [
            ("text on a panel", text, v.panel_fill),
            ("text on a window or menu", text, v.window_fill),
            ("text in a field or chart", text, v.extreme_bg_color),
            ("text on a control", text, v.widgets.inactive.bg_fill),
            ("text on a hovered control", text, v.widgets.hovered.bg_fill),
            ("text on a pressed control", text, v.widgets.active.bg_fill),
            ("a weak note on a panel", weak, v.panel_fill),
            ("a selected row", on_selected, selected),
            ("an error on a panel", v.error_fg_color, v.panel_fill),
            ("an error in a window", v.error_fg_color, v.window_fill),
            ("a warning on a panel", v.warn_fg_color, v.panel_fill),
            ("a warning in a window", v.warn_fg_color, v.window_fill),
        ] {
            let (a, b) = (luminance(ink), luminance(fill));
            let ratio = (a.max(b) + 0.05) / (a.min(b) + 0.05);
            assert!(ratio >= 4.5, "{mode:?}: {what}: {ink:?} on {fill:?}, contrast {ratio:.2}");
        }
    }
}

/// The Review pane (M1-10, pxc-ruj0) on a review as the engine gives it: each part has a
/// keyboard path to every control, and a value the records lack reads "not available", never 0.
#[test]
fn the_review_pane_is_keyboard_reachable_and_never_shows_a_guess() {
    use parallaxcraft_commands::review::{
        CameraRow, ErrorNumbers, QualityView, RadialRow, ReviewView, SensorReview, TermRow,
    };

    use crate::review::ReviewTab;
    let recorder = Recorder::default();
    let w = window(&recorder);
    let header = "cd".repeat(32);
    {
        let mut w = w.borrow_mut();
        w.shell.products.push(ProductRow {
            header: header.clone(),
            kind: crate::stages::c03::KIND.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "2".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        });
        let term = |term: &str, group: &str, sigma| TermRow {
            term: term.into(),
            value: 1.0,
            unit: "px".into(),
            saved: "free".into(),
            state: "estimated".into(),
            group: group.into(),
            sigma,
        };
        let r = &mut w.shell.review;
        r.started = true;
        r.orientation = Some(header.clone());
        r.view = Some(ReviewView {
            orientation: header.clone(),
            component: 0,
            components: vec![0, 1],
            frame: "component 0 (scale not known)".into(),
            cameras: 2,
            tie_points: 10,
            sensors: vec![SensorReview {
                sensor: "1".into(),
                model: "frame".into(),
                width: 40,
                height: 30,
                terms: vec![
                    term("f", "free", Some(0.5)),
                    term("k1", "free", Some(0.01)),
                    term("k4", "fixed", None),
                ],
                estimated: vec!["f".into(), "k1".into()],
                correlation: vec![1.0, 0.95, 0.95, 1.0],
                strong: vec![("f".into(), "k1".into(), 0.95)],
                position_sigma_px: None,
                grid_columns: 2,
                grid_rows: 1,
                grid: vec![[0.1, 0.0, 3.0], [0.0, 0.0, 0.0]],
                radial: vec![RadialRow {
                    radius_px: 10.0,
                    mean_px: 0.2,
                    standard_error_px: 0.01,
                    rms_px: 0.3,
                    tangential_rms_px: 0.2,
                    count: 40,
                }],
                radial_warning: Some("The residuals show a radial pattern.".into()),
                distortion_columns: 2,
                distortion_rows: 1,
                distortion: vec![Some([1.0, 0.0]), None],
                distortion_profile: vec![[0.0, 0.0], [25.0, -2.0]],
                ..Default::default()
            }],
            ..Default::default()
        });
        r.cameras = vec![
            CameraRow {
                image: 2,
                tie_points: 5,
                errors: ErrorNumbers { rms_px: 1.5, ..Default::default() },
                position_sigma: None,
                rotation_sigma_deg: None,
            },
            CameraRow {
                image: 1,
                tie_points: 5,
                errors: ErrorNumbers { rms_px: 0.3, ..Default::default() },
                position_sigma: Some(0.1),
                rotation_sigma_deg: Some(0.01),
            },
        ];
        r.camera_total = Some(2);
        r.quality = Some(QualityView {
            total: 10,
            with_value: 10,
            low: Some(1.0),
            high: Some(10.0),
            bins: vec![1, 2, 3],
            percentiles: vec![("p50".into(), 5.0)],
            scale: Some([1.0, 9.0]),
            shown: 10,
            unit: "px".into(),
            ..Default::default()
        });
    }
    let mut f = fixture(&w);
    // Room for the whole pane: an egui scroll bar has no name (the other panes' tests do not
    // overflow either).
    f.room(Vec2::new(1400.0, 9000.0)).settle();
    let tab = f.by_label("Review").expect("the Review tab");
    f.click(&tab).idle(2);
    for part in ReviewTab::ALL {
        w.borrow_mut().shell.review.tab = part;
        f.settle();
        let found = violations(f.ctx(), f.tree());
        assert!(found.is_empty(), "{part:?}: {found:?}");
        let missed = not_reached(&mut f, 200);
        assert!(missed.is_empty(), "{part:?}: controls with no keyboard path: {missed:?}");
        assert_eq!(undrawable(&f), Vec::<String>::new(), "{part:?}");
        let tree = f.tree();
        let texts: Vec<&str> =
            tree.keys().into_iter().filter_map(|k| tree.value_of(k).or(tree.name_of(k))).collect();
        match part {
            ReviewTab::Calibration => {
                assert!(
                    texts.iter().any(|t| t.starts_with("Image position precision: not available")),
                    "{texts:?}"
                );
                assert!(texts.contains(&"+0.95"), "{texts:?}");
                assert!(texts.contains(&"strong"), "the strong correlation is marked: {texts:?}");
            }
            ReviewTab::Cameras => {
                assert!(texts.contains(&"not available"), "a missing precision: {texts:?}");
            }
            ReviewTab::TiePoints => {
                assert!(texts.iter().any(|t| t.starts_with("Shown: 10 of 10")), "{texts:?}");
            }
        }
    }
    // Nothing was asked again: the pane shows what it holds.
    let sent = recorder.0.lock().map(|s| s.clone()).unwrap_or_default();
    assert!(!sent.iter().any(|r| matches!(r, Request::Query(Query::OrientationReview { .. }))), "{sent:?}");
}

/// The sensor the stub engine gives (`images.sensors`): no focal length, two terms.
fn stub_sensor() -> SensorRow {
    let term = |t: &str, state: &str| parallaxcraft_client::TermRow {
        term: t.into(),
        value: 0.0,
        state: state.into(),
        source: "the default".into(),
        user_value: None,
        user_state: None,
    };
    SensorRow {
        id: "1".into(),
        name: "Acme One".into(),
        images: 2,
        start_source: "no focal length".into(),
        f_px: None,
        pixel_mm: None,
        no_focal: Some("the images have no focal length".into()),
        notes: Vec::new(),
        split_by: vec!["lens_model".into()],
        label: "Acme One".into(),
        model: "frame".into(),
        given: Vec::new(),
        made_from: None,
        merged_into: None,
        circle: None,
        width: 64,
        height: 48,
        terms: vec![term("f", "free"), term("k4", "fixed_by_default")],
        setup: Default::default(),
    }
}

/// The status area shows the five values of the engine's status, and "not known" for one it
/// does not give; an older orientation shown in the 3D view gives its own solution and names
/// itself.
#[test]
fn the_status_area_shows_the_engine_status_and_not_known() {
    use parallaxcraft_client::StatusView;
    let recorder = Recorder::default();
    let w = window(&recorder);
    {
        let mut w = w.borrow_mut();
        w.shell.status = Some(StatusView {
            frame: Some("the internal frame of each component; scale not known".into()),
            limit: Some("no scale".into()),
            solution: Some("partial, 25 of 27 images oriented, 2 components".into()),
            component: None,
            revision: Some("0123456789ab, up to date".into()),
            unit: Some("model units".into()),
        });
    }
    let f = fixture(&w);
    let tree = f.tree();
    for text in [
        "Frame: the internal frame of each component; scale not known (no scale)",
        "Solution: partial, 25 of 27 images oriented, 2 components",
        "Component: not known",
        "Revision: 0123456789ab, up to date",
        "Unit: model units",
    ] {
        let shown = tree.keys().into_iter().any(|k| tree.value_of(k).or(tree.name_of(k)) == Some(text));
        assert!(shown, "{text}");
    }
    let older = ProductRow {
        header: "aa".repeat(32),
        kind: "orientation".into(),
        scope: "block".into(),
        current: false,
        out_of_date: None,
        job: "4".into(),
        counts: [("oriented_images".to_string(), 20), ("not_oriented".to_string(), 7)].into(),
        limits: Vec::new(),
        settings: [
            ("status".to_string(), "partial".to_string()),
            ("shown_component".to_string(), "0".to_string()),
        ]
        .into(),
    };
    {
        let mut w = w.borrow_mut();
        w.shell.products.push(older.clone());
        w.shell.layers.push(crate::stages::view_layer(&older));
        let (status, shown) = crate::panes::shown_status(&w.shell);
        assert_eq!(shown.map(|p| p.job.as_str()), Some("4"));
        assert_eq!(status.solution.as_deref(), Some("partial, 20 of 27 images oriented"));
        assert_eq!((status.component.as_deref(), status.unit.as_deref()), (Some("0"), Some("model units")));
    }
}

/// Answers like the engine, last asked first (so a stale answer comes after the fresh one):
/// `images.list` at the revision `r1`, and each estimate with [`preflight_report`] numbered by
/// its ask. Records what the shell sends.
#[derive(Clone, Default)]
struct Preflights {
    sent: Arc<Mutex<Vec<Request>>>,
    held: Arc<Mutex<Vec<(u64, Answer)>>>,
    estimates: Arc<Mutex<u64>>,
}

impl Backend for Preflights {
    fn submit(&mut self, ticket: u64, request: Request) {
        let answer = match &request {
            Request::Query(Query::ImagesList { .. }) => {
                let mut r = QueryResult::new("images.list", Status::Ok);
                r.revision = Some("r1".into());
                Some(r)
            }
            Request::Query(Query::Estimate { .. }) => {
                let n = self.estimates.lock().map(|mut n| {
                    *n += 1;
                    *n
                });
                let mut r = QueryResult::new("estimate", Status::Ok);
                r.estimate = Some(Box::new(preflight_report(n.unwrap_or(0))));
                Some(r)
            }
            _ => None,
        };
        if let Ok(mut sent) = self.sent.lock() {
            sent.push(request);
        }
        if let (Some(r), Ok(mut held)) = (answer, self.held.lock()) {
            held.push((ticket, Answer::Query(r)));
        }
    }
    fn poll(&mut self) -> Vec<(u64, Answer)> {
        let mut answers = self.held.lock().map(|mut a| std::mem::take(&mut *a)).unwrap_or_default();
        answers.reverse();
        answers
    }
    fn control(&self) -> Option<Arc<JobControl>> {
        None
    }
}

/// An estimate with a range, values not known and a GPU task class; `hits` tells the asks apart.
fn preflight_report(hits: u64) -> parallaxcraft_commands::estimate::EstimateReport {
    use parallaxcraft_commands::estimate::{Amount, EstimateReport, StorageEstimate, TaskClassEstimate};
    EstimateReport {
        tasks: Some(Amount::Range { low: 10, high: 14, reason: "after matching".into() }),
        runs: Some(Amount::not_known("the match decides")),
        hits,
        storage: vec![StorageEstimate {
            roots: vec!["project /data/p".into()],
            additional_bytes: Amount::not_known("no history"),
            free_bytes: Some(5_000_000_000),
            note: None,
        }],
        classes: vec![TaskClassEstimate {
            class: "depth (gpu)".into(),
            tasks: 3,
            cpu: 1,
            memory_bytes: 2_000_000_000,
            gpu_memory_bytes: 1_000_000_000,
            scratch_bytes: 0,
            node_cpu: 8,
            node_memory_bytes: 16_000_000_000,
            node_gpu_memory_bytes: 8_000_000_000,
            shortfall: false,
        }],
        ..EstimateReport::default()
    }
}

fn hits(p: Option<&crate::dialog::Preflight>) -> Option<u64> {
    match p {
        Some(crate::dialog::Preflight::Report(e)) => Some(e.hits),
        _ => None,
    }
}

/// The preflight of a step dialog is the engine's estimate (jobs §4.12; app §6.5): tasks as a
/// range, a value not known as "not known", never 0, each storage root against its free space
/// and the GPU memory of a task class against the node; an answer for values no longer shown is
/// dropped, and a known shortfall disables the start with its reason.
#[test]
fn a_step_dialog_shows_the_engine_estimate_and_drops_a_stale_one() {
    use crate::dialog::{LineKind, Preflight};
    let engine = Preflights::default();
    let mut s = Shell::new(Box::new(engine.clone()), vec![&stub::ENTRY]);
    s.project = Some(PathBuf::from("/data/p"));
    s.products = window(&Recorder::default()).borrow().shell.products.clone();
    s.open_dialog(&stub::ENTRY);
    s.refresh_estimate();
    if let Some(d) = s.dialog.as_mut() {
        d.set("density", "50");
    }
    s.refresh_estimate();
    s.poll();
    let shown = s.dialog.as_ref().and_then(|d| d.estimate.clone());
    assert_eq!(hits(shown.as_ref()), Some(2), "the answer for the values shown, not the stale one");

    let lines: Vec<String> = shown.iter().flat_map(Preflight::lines).map(|(_, l)| l).collect();
    let text = lines.join("\n");
    assert!(
        text.contains("10 to 14 (after matching)") && text.contains("not known (the match decides)"),
        "{text}"
    );
    assert!(text.contains("Time: not known"), "{text}");
    assert!(text.contains("not known (no history) more, 5.0 GB free"), "{text}");
    assert!(text.contains("GPU memory 1.0 GB of 8.0 GB"), "{text}");
    assert!(!text.contains(" 0 ") && !text.contains("0.0 GB"), "nothing not known reads as zero: {text}");

    let mut short = preflight_report(3);
    short.shortfalls.push("depth (gpu) needs 9.0 GB of GPU memory, the node has 8.0 GB".into());
    let short = Preflight::Report(Box::new(short));
    assert!(short.lines().iter().any(|(k, l)| *k == LineKind::Refused && l.contains("needs 9.0 GB")));
    assert!(short.refusal().is_some_and(|r| r.contains("needs 9.0 GB")), "OK says why it cannot start");
}

/// "Use the changed photos" estimates and sends `images.use_changed` at the revision of the image
/// list it read (plans/plan.md §3.4: a list changed in between is refused, not taken). "Run
/// pipeline file" with a step switched off estimates and runs the file's text with that switch,
/// on the one path of `pipeline.run`, and drops the estimate of the switches before.
#[test]
fn use_changed_and_a_switched_pipeline_send_their_commands() {
    let engine = Preflights::default();
    let mut s = Shell::new(Box::new(engine.clone()), Vec::new());
    s.project = Some(PathBuf::from("/data/p"));
    s.open_use_changed(Vec::new());
    assert!(s.use_changed.as_ref().is_some_and(|d| d.blocked().is_some()), "OK waits for the list");
    s.poll();
    s.poll();
    assert!(s.use_changed.as_ref().is_some_and(|d| d.blocked().is_none()), "read and estimated");
    s.run_use_changed();
    let sent = engine.sent.lock().map(|s| s.clone()).unwrap_or_default();
    let at_r1 = |c: &Command| matches!(c, Command::ImagesUseChanged { images, expected_revision: Some(r), .. } if images.is_empty() && r == "r1");
    assert!(
        sent.iter().any(|r| matches!(r, Request::Query(Query::Estimate { command }) if at_r1(command))),
        "the estimate at the revision read: {sent:?}"
    );
    assert!(matches!(sent.last(), Some(Request::Command(c)) if at_r1(c)), "{sent:?}");

    s.open_pipeline(std::path::Path::new("../../examples/stub-run.toml"));
    let Some(d) = s.pipeline.as_mut() else { panic!("the dialog opens") };
    assert!(d.invalid.is_none(), "{:?}", d.invalid);
    let last = d.steps.len() - 1;
    let id = d.steps[last].id.clone();
    d.set_switch(last, false);
    s.refresh_pipeline_estimate();
    s.poll();
    let asked = engine.estimates.lock().map(|n| *n).unwrap_or(0);
    assert_eq!(
        hits(s.pipeline.as_ref().and_then(|d| d.preflight.as_ref())),
        Some(asked),
        "the estimate of the switches shown"
    );
    s.run_pipeline();
    let sent = engine.sent.lock().map(|s| s.clone()).unwrap_or_default();
    let switched = |c: &Command| match c {
        Command::PipelineRun { workflow: WorkflowSource::Toml { text, base }, .. } => {
            parallaxcraft_pipeline::workflow::parse_toml(text, base)
                .is_ok_and(|w| w.steps.iter().any(|st| st.id == id && !st.enabled))
        }
        _ => false,
    };
    assert!(
        sent.iter().any(|r| matches!(r, Request::Query(Query::Estimate { command }) if switched(command))),
        "the estimate of the switched file: {sent:?}"
    );
    assert!(matches!(sent.last(), Some(Request::Command(c)) if switched(c)), "{sent:?}");
}

/// "Run pipeline file" opens a file that `>` of Windows PowerShell 5.1 wrote (UTF-16 with a byte
/// order mark) as it opens the plain one.
#[test]
fn a_pipeline_file_saved_by_windows_powershell_opens() {
    use crate::pipeline::PipelineDialog;
    let example = std::path::Path::new("../../examples/stub-run.toml");
    let text = std::fs::read_to_string(example).unwrap();
    let utf16 = text.encode_utf16().flat_map(u16::to_le_bytes);
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("p.toml");
    std::fs::write(&file, [0xFF, 0xFE].into_iter().chain(utf16).collect::<Vec<u8>>()).unwrap();
    let opened = PipelineDialog::open(&file);
    assert_eq!((opened.invalid, opened.steps), (None, PipelineDialog::open(example).steps));
}

/// The surface display modes (app subplan §6.6): the View menu's modes are refused with no
/// surface shown; with one shown, each choice changes the view state only, and no command goes to
/// the engine (a view action makes no revision and does not enter undo).
#[test]
fn surface_display_modes_are_view_state() {
    use crate::menus::Action;
    use parallaxcraft_commands::view::SurfaceDisplay;
    let recorder = Recorder::default();
    let w = window(&recorder);
    let wire = Action::SurfaceDisplay(SurfaceDisplay::Wire);
    assert!(wire.enabled(&w.borrow().shell).is_err(), "no surface is shown");
    let row = shown_row(crate::stages::c08::KIND, &"cd".repeat(32));
    w.borrow_mut().shell.layers.push(parallaxcraft_view3d::products::layer(&row));
    assert_eq!(wire.enabled(&w.borrow().shell), Ok(()));
    let commands = |r: &Recorder| {
        r.0.lock().map(|s| s.iter().filter(|q| matches!(q, Request::Command(_))).count()).unwrap_or(0)
    };
    let before = commands(&recorder);
    for mode in SurfaceDisplay::ALL.into_iter().rev() {
        w.borrow_mut().run_commands([&Action::SurfaceDisplay(mode).command()]);
        assert_eq!(w.borrow().shell.view.surface, mode);
    }
    assert_eq!(commands(&recorder), before, "a view action sends no command");
}

/// "Make the selected product current" (Tools, and the tree's context menu of a product that is
/// not current) sends `products.make_current` with the revision the tree was read on, and the
/// chosen component for a product that names one; for the current product it is refused (app
/// subplan §3.5: an edit with the expected revision, never a view action).
#[test]
fn make_current_sends_the_expected_revision() {
    use crate::menus::Action;
    let recorder = Recorder::default();
    let w = window(&recorder);
    let (full, older) = ("aa".repeat(32), "bb".repeat(32));
    {
        let s = &mut w.borrow_mut().shell;
        let mut old = shown_row(crate::stages::c08::KIND, &older);
        old.current = false;
        old.settings.insert("component".into(), "1".into());
        s.products = vec![shown_row(crate::stages::c08::KIND, &full), old];
        s.revision = Some("r9".into());
        s.component = Some(1);
        s.selected = Some(full.clone());
    }
    assert!(Action::MakeCurrent.enabled(&w.borrow().shell).is_err(), "current already");
    w.borrow_mut().shell.selected = Some(older.clone());
    assert_eq!(Action::MakeCurrent.enabled(&w.borrow().shell), Ok(()));
    w.borrow_mut().run_commands([&Action::MakeCurrent.command()]);
    let last = recorder.0.lock().ok().and_then(|s| s.last().cloned());
    assert!(
        matches!(&last, Some(Request::Command(Command::ProductsMakeCurrent {
            product, expected_revision, component: Some(1), ..
        })) if *product == older && expected_revision == "r9"),
        "{last:?}"
    );
}

/// The components of the current orientation (W10): the shell reads them with their images from
/// the orientation row, and the one chosen fills the `component` of the next step dialog; the
/// choice is view state and sends nothing.
#[test]
fn the_chosen_component_fills_the_next_dialog() {
    let recorder = Recorder::default();
    let mut shell = Shell::new(Box::new(recorder.clone()), crate::stages::entries());
    shell.project = Some(PathBuf::from("/data/p"));
    let mut orientation = shown_row(crate::stages::c03::KIND, &"ab".repeat(32));
    orientation.settings.insert("component_images".into(), "0:25,1:3".into());
    shell.products = vec![orientation];
    assert_eq!(shell.components(), [(0, 25), (1, 3)]);
    shell.choose_component(Some(1));
    shell.open_dialog(&crate::stages::c06::DENSE_CLOUD);
    let value = shell.dialog.as_ref().and_then(|d| d.values.get("component").cloned());
    assert_eq!(value.as_deref(), Some("1"));
    assert!(recorder.0.lock().map(|s| s.is_empty()).unwrap_or(false), "no request");
}
