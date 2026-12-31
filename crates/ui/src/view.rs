//! The 3D view pane: it hosts the renderer of `parallaxcraft-view3d` (app subplan §6.6).
//!
//! The pane composes the shown layers (drawn together only when their frames agree), says
//! which are held back and which show less than their product holds, and on the desktop gives
//! the renderer an egui-wgpu paint callback. Showing a product does not make it current.
//!
//! The renderer holds each product's pages in vertex buffers of its own: the pane makes the
//! bytes of a page once, sends them until the renderer holds them ([`Renderer::held`]), and then
//! only the camera. While the camera moves, the pane draws an even sample of the points at the
//! density that keeps the frame time it measures on this machine ([`Pace`]), and every point
//! once the camera stops (or always, with the preference "Draw every point while the view
//! moves").
//!
//! [`Renderer::held`]: parallaxcraft_view3d::render::Renderer::held

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};

use egui::Ui;
use parallaxcraft_commands::view::{CutPlane, ViewAction, ViewCamera};
use parallaxcraft_view3d::camera::RenderCamera;
use parallaxcraft_view3d::layer::Layer;
use parallaxcraft_view3d::layer::Topology;
use parallaxcraft_view3d::layer::{Composition, compose};
use parallaxcraft_view3d::render::{
    DrawList, Held, VertexBytes, batch_bytes, draw_list, vertex_bytes, view_anchor,
};
use parallaxcraft_view3d::select::{self, Highlight};

use crate::navigate::{self, Button, Gesture, Keys};
use crate::shell::Shell;

/// The near and far planes as parts of the distance from the eye to the target: the view keeps
/// its depth precision at any scale of the frame.
pub(crate) const NEAR_PART: f64 = 1.0e-3;
pub(crate) const FAR_PART: f64 = 1.0e3;

/// How far from the pointer (screen pixels) a click finds the item to select, and a double click
/// the point to re-centre on.
const PICK_PX: f32 = 8.0;

pub(crate) fn show(shell: &mut Shell, ui: &mut Ui) {
    shown_products(shell, ui);
    forget_hidden(shell, ui);
    if !shell.view.selection.is_empty() {
        let n = shell.view.selection.len();
        ui.label(format!("{n} {}", shell.tr.t("selected (Escape clears the selection)")));
    }
    if shell.layers.is_empty() {
        ui.label(shell.tr.t("No product is shown. Double-click a product in the project tree, or select it and use View, Show the selected product."));
        return;
    }
    if !shell.view_fitted {
        shell.frame_products();
    }
    shell.colour_layers();
    legends(shell, ui);
    if shell.view.cut.is_some() {
        ui.label(shell.tr.t(
            "Section cut: what lies between the eye and the cut plane is hidden, and picks take the first surface behind it.",
        ));
    }
    if shell.view.inside {
        ui.label(
            shell.tr.t("Inside view: a turn looks around from where the camera stands; the wheel walks."),
        );
    }
    // The engine gives the frames; until it gives a relation between frames, only equal frame
    // ids agree. The first layer sets the frame of the view.
    let axes = shell.model_axes();
    let frame = shell.layers.first().map(|l| l.product().frame.clone());
    if let Some(frame) = &frame {
        if axes.is_some() {
            ui.label(shell.tr.t(
                "The standard views follow the model frame: up is the photos' gravity, else the cameras held level, else the ground plane, else the work volume's points, or your own turn.",
            ));
        }
        if shell.volumes.view(frame).is_some_and(|v| v.frame_of_other_box) {
            ui.label(shell.tr.t(
                "The model frame was set from another box than the one shown: set it again to take this box.",
            ));
        }
    }
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
    // The surfaces drawn by levels of detail ask for the tiles this view needs (off this thread).
    if shell.read_tiles(ui.input(|i| i.time), [rect.width(), rect.height()]) {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }
    let response = response.accessible_name(shell.tr.t("3D view"));
    let aspect = f64::from(rect.width() / rect.height().max(1.0));
    // The handles of the work volume box, or the rings of the model frame's rotate tool, take
    // the drag that starts on one of them.
    let handles = frame.as_deref().and_then(|f| {
        box_handles(shell, ui, rect, &response, f).or_else(|| frame_rings(shell, ui, rect, &response, f))
    });
    let mut composition = compose(&shell.layers, |a, b| a == b);
    // The product layers come first; the work volume, its handles and the selection after them.
    let products = composition.drawn.len();
    if let Some(frame) = &frame
        && let Some(layer) = shell.volumes.layer(frame)
    {
        composition.drawn.push(layer);
    }
    if let Some(h) = &handles {
        composition.drawn.push(h);
    }
    let dragging_box = shell.box_drag.is_some() || shell.frame_drag.is_some();
    let moved = if dragging_box {
        None
    } else {
        let now = ui.input(|i| i.time);
        // A double click that waited for stored tiles of a surface (picks read the stored faces):
        // done when they are held, dropped when the camera moved or it waited too long.
        let resumed = shell.pending_pick.take().and_then(|p| {
            if p.camera != shell.view.camera || now > p.until {
                return None;
            }
            match pick(rect, p.at, &p.camera, &composition, shell.view.cut.as_ref()) {
                Ok(point) => point.map(|point| navigate::recentre(&p.camera, point)),
                Err(needs) => {
                    shell.pending_pick = Some(PendingPick { needs, ..p });
                    None
                }
            }
        });
        resumed.or_else(|| {
            navigation(
                ui,
                rect,
                &response,
                &shell.view.camera,
                (&mut shell.view_drag, &mut shell.pending_pick, now),
                &composition,
                axes,
                shell.navigation,
                (shell.view.inside, shell.view.cut.as_ref()),
            )
        })
    };
    if let Some(camera) = moved {
        shell.view.apply(ViewAction::Camera { camera });
    }
    let distance = {
        let c = &shell.view.camera;
        let d = [c.target[0] - c.eye[0], c.target[1] - c.eye[1], c.target[2] - c.eye[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    };
    let Some(camera) =
        RenderCamera::new(&shell.view.camera, aspect, distance * NEAR_PART, distance * FAR_PART)
    else {
        ui.label(shell.tr.t("The camera of the view is not valid."));
        return;
    };
    if !dragging_box
        && let Some(keys) = selection(
            ui,
            rect,
            &response,
            &camera,
            &composition,
            shell.navigation,
            &shell.view.selection,
            shell.view.cut.as_ref(),
        )
    {
        shell.view.apply(ViewAction::Select { keys });
    }
    // The selected items are drawn over the products; made again only when what is drawn or
    // the selection changed.
    let key = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        geometry_key(&composition).hash(&mut h);
        selection_key(&shell.view.selection, &mut h);
        h.finish()
    };
    let highlight_id = egui::Id::unique("parallaxcraft_view3d_selection");
    let highlight = match ui.data(|d| d.get_temp::<(u64, Option<Highlight>)>(highlight_id)) {
        Some((k, highlight)) if k == key => highlight,
        _ => {
            let highlight = Highlight::of(&composition, &shell.view.selection);
            ui.data_mut(|d| d.insert_temp(highlight_id, (key, highlight.clone())));
            highlight
        }
    };
    if let Some(h) = &highlight {
        composition.drawn.push(h);
    }
    // With a renderer (the desktop app), what it draws: the pages it does not hold yet, made
    // into bytes once, and the small geometry when it changed.
    if let Some(held) = ui.data(|d| d.get_temp::<Held>(egui::Id::unique(HELD_ID))) {
        let (products, small) = composition.drawn.split_at(products);
        let mut list = draw_of(ui, &held, products, small, &shell.view.selection);
        list.cut = shell.view.cut;
        list.surface = shell.view.surface;
        let fraction = pace(ui, moved.is_some(), shell.preferences.every_point, &list);
        paint(ui, rect, camera, Arc::new(list), fraction);
    }
    if let Some(from) = ui.data(|d| d.get_temp::<egui::Pos2>(egui::Id::unique(RECT_ID)))
        && let Some(to) = ui.input(|i| i.pointer.interact_pos())
    {
        let stroke = egui::Stroke::new(1.0, crate::ink::ink(ui.ctx()).marquee);
        ui.painter().rect_stroke(egui::Rect::from_two_pos(from, to), 0.0, stroke, egui::StrokeKind::Inside);
    }
}

/// The legend of each shown layer coloured by a scale: its title, the value at each end with its
/// unit, and the scale between them.
fn legends(shell: &Shell, ui: &mut Ui) {
    for legend in shell.layers.iter().filter_map(|l| l.legend()) {
        // A coordinate takes the digits of the preferences; another scale keeps 3.
        let number = |v: f64| match legend.unit.as_str() {
            "units of the frame" => shell.preferences.length_text(v),
            _ => format!("{v:.3}"),
        };
        ui.horizontal(|ui| {
            ui.label(format!("{}: {}", shell.tr.t(&legend.title), number(legend.low)));
            let (rect, _) = ui.allocate_exact_size(egui::vec2(120.0, 12.0), egui::Sense::hover());
            let steps = 24;
            for i in 0..steps {
                let t = f64::from(i) / f64::from(steps - 1);
                let [r, g, b, _] = parallaxcraft_view3d::products::ramp(t);
                let x0 = rect.min.x + rect.width() * i as f32 / steps as f32;
                let x1 = rect.min.x + rect.width() * (i + 1) as f32 / steps as f32;
                let part = egui::Rect::from_min_max(egui::pos2(x0, rect.min.y), egui::pos2(x1, rect.max.y));
                ui.painter().rect_filled(part, 0.0, egui::Color32::from_rgb(r, g, b));
            }
            ui.label(format!("{} {}", number(legend.high), shell.tr.t(&legend.unit)));
        });
    }
}

/// The handles of the work volume box of `frame` while box editing is on (app subplan §6.6
/// "Work volume editing"; [`parallaxcraft_view3d::gizmo`]), as a layer to draw. A primary drag
/// that starts on a handle starts a drag of the box (none starts where the handle gives no stable
/// point: an edge-on face, the pivot); each frame of the drag shows the box of the pointer's ray
/// from the stored reference; the release sends one `work_volume.set`; Escape drops it.
fn box_handles(
    shell: &mut Shell,
    ui: &Ui,
    rect: egui::Rect,
    response: &egui::Response,
    frame: &str,
) -> Option<HandleLayer> {
    use parallaxcraft_view3d::gizmo::{BoxDrag, handle_lines, pick_handle, ray_at};
    if !shell.box_edit {
        return None;
    }
    let stored = shell.volumes.shape(frame)?;
    let viewport = [rect.width(), rect.height()];
    let local = |p: egui::Pos2| [p.x - rect.min.x, p.y - rect.min.y];
    let (pointer, press, primary, escape) = ui.input(|i| {
        (
            i.pointer.interact_pos(),
            i.pointer.press_origin(),
            i.pointer.button_down(egui::PointerButton::Primary),
            i.key_pressed(egui::Key::Escape),
        )
    });
    let camera = shell.view.camera;
    if response.drag_started()
        && primary
        && shell.box_drag.is_none()
        && let Some(at) = press.or(pointer)
        && let Some(handle) = pick_handle(&stored, &camera, viewport, local(at), HANDLE_PX)
        && let Some(ray) = ray_at(&camera, viewport, local(at))
        && let Some(drag) = BoxDrag::start(stored, handle, ray)
    {
        shell.box_drag = Some(crate::stages::c04::BoxEdit { frame: frame.to_string(), drag, shown: None });
    }
    if escape && shell.box_drag.is_some() {
        shell.cancel_box_drag();
    }
    if let Some(edit) = shell.box_drag.as_mut()
        && let Some(at) = pointer
        && let Some(ray) = ray_at(&camera, viewport, local(at))
        && let Some(shape) = edit.drag.preview(&ray)
    {
        edit.shown = Some(shape);
        let frame = edit.frame.clone();
        shell.volumes.set_preview(&frame, Some(&shape));
    }
    if shell.box_drag.is_some() && (response.drag_stopped() || !primary) {
        shell.finish_box_drag();
    }
    let (shape, active) = match &shell.box_drag {
        Some(edit) => (edit.shown.unwrap_or(edit.drag.reference), Some(edit.drag.handle)),
        None => {
            let hovered = pointer
                .filter(|p| rect.contains(*p))
                .and_then(|p| pick_handle(&stored, &camera, viewport, local(p), HANDLE_PX));
            (stored, hovered.filter(|h| !matches!(h, parallaxcraft_view3d::gizmo::BoxHandle::Move { .. })))
        }
    };
    let shown = parallaxcraft_commands::view::ShownProduct {
        header: String::new(),
        kind: "work_volume_handles".into(),
        frame: frame.to_string(),
    };
    Some(HandleLayer { shown, geometry: vec![handle_lines(&shape, active)] })
}

/// The rotate tool of the model frame of `frame` while it is on (pxc-gx1b): a ring about each
/// model axis round the box, and the axes. A primary drag that starts on a ring turns the axes
/// with the pointer about its axis (none starts on a ring seen edge-on); the release sends one
/// `model_frame.orient`; Escape drops it.
fn frame_rings(
    shell: &mut Shell,
    ui: &Ui,
    rect: egui::Rect,
    response: &egui::Response,
    frame: &str,
) -> Option<HandleLayer> {
    use parallaxcraft_view3d::gizmo::{RingDrag, ray_at};
    if !shell.frame_turn {
        return None;
    }
    let stored = shell.volumes.rings(frame)?;
    let viewport = [rect.width(), rect.height()];
    let local = |p: egui::Pos2| [p.x - rect.min.x, p.y - rect.min.y];
    let (pointer, press, primary, escape) = ui.input(|i| {
        (
            i.pointer.interact_pos(),
            i.pointer.press_origin(),
            i.pointer.button_down(egui::PointerButton::Primary),
            i.key_pressed(egui::Key::Escape),
        )
    });
    let camera = shell.view.camera;
    if response.drag_started()
        && primary
        && shell.frame_drag.is_none()
        && let Some(at) = press.or(pointer)
        && let Some(axis) = stored.pick(&camera, viewport, local(at), HANDLE_PX)
        && let Some(ray) = ray_at(&camera, viewport, local(at))
        && let Some(drag) = RingDrag::start(stored, axis, ray)
    {
        shell.frame_drag =
            Some(crate::stages::c04::FrameDrag { frame: frame.to_string(), drag, shown: None });
    }
    if escape {
        shell.frame_drag = None;
    }
    if let Some(edit) = shell.frame_drag.as_mut()
        && let Some(at) = pointer
        && let Some(ray) = ray_at(&camera, viewport, local(at))
        && let Some(rings) = edit.drag.preview(&ray)
    {
        edit.shown = Some(rings);
    }
    if shell.frame_drag.is_some() && (response.drag_stopped() || !primary) {
        shell.finish_frame_drag();
    }
    let (rings, active) = match &shell.frame_drag {
        Some(edit) => (edit.shown.unwrap_or(edit.drag.reference), Some(edit.drag.axis)),
        None => {
            let hovered = pointer
                .filter(|p| rect.contains(*p))
                .and_then(|p| stored.pick(&camera, viewport, local(p), HANDLE_PX));
            (stored, hovered)
        }
    };
    let shown = parallaxcraft_commands::view::ShownProduct {
        header: String::new(),
        kind: "model_frame_rings".into(),
        frame: frame.to_string(),
    };
    Some(HandleLayer { shown, geometry: vec![rings.lines(active)] })
}

/// How far from the pointer (screen pixels) a handle of the box is found.
const HANDLE_PX: f32 = 8.0;

/// The handles of the work volume box, drawn with the small geometry (never cut).
struct HandleLayer {
    shown: parallaxcraft_commands::view::ShownProduct,
    geometry: Vec<parallaxcraft_view3d::layer::Geometry>,
}

impl Layer for HandleLayer {
    fn product(&self) -> &parallaxcraft_commands::view::ShownProduct {
        &self.shown
    }
    fn geometry(&self) -> &[parallaxcraft_view3d::layer::Geometry] {
        &self.geometry
    }
}

/// Hashes a selection into a key of what is drawn: a small one whole; a large one (a rectangle
/// over a cloud) by its length, its ends and its buffer, so that a frame does not hash a million
/// keys. Each selection is a new vector (a view action replaces it), and the old buffer is still
/// held when the new one is made.
fn selection_key(selection: &[String], h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    if selection.len() <= KEYED_VERTICES {
        selection.hash(h);
    } else {
        (selection.len(), selection.as_ptr() as usize, selection.first(), selection.last()).hash(h);
    }
}

/// The temp data of the press point of a selection rectangle being dragged.
const RECT_ID: &str = "parallaxcraft_view3d_select_rect";

/// The selection after this frame's mouse and keys, if they changed it (the view action
/// `view.select`). A left click selects the item under the pointer, a point or a camera (none:
/// the selection is cleared); in the Craft mode, where the left button alone is the tool's, a
/// left drag selects the items in its rectangle. Shift adds to the selection, Ctrl takes out of
/// it. Escape over the view clears it. What the section `cut` hides is not selected.
#[allow(clippy::too_many_arguments)]
fn selection(
    ui: &Ui,
    rect: egui::Rect,
    response: &egui::Response,
    camera: &RenderCamera,
    composition: &Composition<'_>,
    mode: navigate::Mode,
    selected: &[String],
    cut: Option<&CutPlane>,
) -> Option<Vec<String>> {
    let viewport = [rect.width(), rect.height()];
    let local = |p: egui::Pos2| [p.x - rect.min.x, p.y - rect.min.y];
    let (pointer, press, modifiers, escape, left) = ui.input(|i| {
        (
            i.pointer.interact_pos(),
            i.pointer.press_origin(),
            i.modifiers,
            i.key_pressed(egui::Key::Escape),
            i.pointer.button_down(egui::PointerButton::Primary),
        )
    });
    let (add, remove) = (modifiers.shift, modifiers.command);
    let rect_id = egui::Id::unique(RECT_ID);
    if response.drag_started()
        && left
        && mode == navigate::Mode::Craft
        && !modifiers.alt
        && let Some(at) = press.or(pointer)
    {
        ui.data_mut(|d| d.insert_temp(rect_id, at));
    }
    if response.drag_stopped()
        && let Some(from) = ui.data_mut(|d| d.remove_temp::<egui::Pos2>(rect_id))
    {
        let to = pointer.unwrap_or(from);
        let keys = select::in_rect(composition, camera, viewport, local(from), local(to), cut);
        return Some(select::combine(selected, keys, add, remove));
    }
    if response.clicked()
        && let Some(at) = pointer
    {
        response.request_focus();
        let key = select::pick(composition, camera, viewport, local(at), PICK_PX, cut).and_then(|h| h.key);
        let changed = match key {
            Some(key) => select::combine(selected, vec![key], add, remove),
            None if add || remove => return None,
            None => Vec::new(),
        };
        return (changed != selected).then_some(changed);
    }
    if escape && !selected.is_empty() && (response.hovered() || response.has_focus()) {
        return Some(Vec::new());
    }
    None
}

/// Clears the selection when a product it may name is no longer shown: the keys name items of
/// the shown products only.
fn forget_hidden(shell: &mut Shell, ui: &Ui) {
    let id = egui::Id::unique("parallaxcraft_view3d_shown");
    let now: Vec<String> = shell.layers.iter().map(|l| l.product().header.clone()).collect();
    let before = ui.data(|d| d.get_temp::<Vec<String>>(id)).unwrap_or_default();
    if before != now {
        if before.iter().any(|h| !now.contains(h)) && !shell.view.selection.is_empty() {
            shell.view.apply(ViewAction::Select { keys: Vec::new() });
        }
        ui.data_mut(|d| d.insert_temp(id, now));
    }
}

/// One row for each product the view shows: its name, what the view holds of it (the vertices
/// read so far, a page on its way, less than the product holds, or why it is not drawn), and
/// Hide. A product drawn under another (a surface under its dense cloud) is seen by hiding the
/// other.
fn shown_products(shell: &mut Shell, ui: &mut Ui) {
    let rows = layer_rows(shell);
    let mut hide = None;
    for (header, text) in rows {
        ui.horizontal(|ui| {
            let label = shell.tr.t("Hide");
            if crate::icons::button(ui, crate::icons::HIDE, &header, label, Ok(())) {
                hide = Some(header);
            }
            ui.label(text);
        });
    }
    if let Some(header) = hide {
        shell.hide_product(&header);
    }
}

/// The header and the text of the row of each shown product, in the order they were shown.
pub(crate) fn layer_rows(shell: &Shell) -> Vec<(String, String)> {
    let composition = compose(&shell.layers, |a, b| a == b);
    let t = |s| shell.tr.t(s);
    shell
        .layers
        .iter()
        .map(|layer| {
            let p = layer.product();
            let name =
                crate::tree::product_ui(shell, &p.kind).map_or(p.kind.clone(), |u| t(u.label).to_string());
            let vertices: usize = layer.geometry().iter().map(|g| g.vertices.len()).sum();
            let mut text = format!("{name}: {vertices} {}", t("vertices"));
            if let Some((_, reason)) = composition.held_back.iter().find(|(s, _)| s.header == p.header) {
                text.push_str(&format!("; {} {reason}", t("not drawn:")));
            }
            if shell.layer_reads.get(&p.header).is_some_and(|r| r.reading) {
                text.push_str(&format!("; {}", t("reading more")));
            }
            if let Some(less) = layer.shows_less() {
                text.push_str(&format!("; {} {less}", t("shows less:")));
            }
            (p.header.clone(), text)
        })
        .collect()
}

/// The most vertices of one batch whose positions the key reads; a larger batch is named by its
/// length (a batch filled from pages is never changed, only more batches come).
const KEYED_VERTICES: usize = 4096;

/// A key of what a composition draws: its layers, their batches and lengths, and the vertices
/// of the small batches (a work volume box may move without changing its length).
fn geometry_key(composition: &Composition<'_>) -> u64 {
    layers_key(&composition.drawn)
}

/// A key of what `layers` draw (see [`geometry_key`]).
fn layers_key(layers: &[&dyn Layer]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for layer in layers {
        layer.product().header.hash(&mut h);
        layer.colour_key().hash(&mut h);
        for g in layer.geometry() {
            let topology = match g.topology {
                Topology::Points => 0u8,
                Topology::Lines => 1,
                Topology::Triangles => 2,
            };
            (topology, g.vertices.len()).hash(&mut h);
            if g.vertices.len() <= KEYED_VERTICES {
                for v in &g.vertices {
                    v.position.map(f64::to_bits).hash(&mut h);
                    v.colour.hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

/// The camera after this frame's mouse, if it changed it. The mouse follows the navigation mode
/// (see [`crate::navigate`] and its [`navigate::move_of`] table); in both modes a double click
/// re-centres on the point under the pointer (the first surface after the section cut, else the
/// nearest drawn point). The keys (`1`, `3`, `7`, with Ctrl the opposite side, and `0`) are
/// commands of the app's keymap ([`crate::menus::catalog`]), which the user can change. In the
/// inside view a turn looks around and the wheel walks ([`navigate::navigate`]).
#[allow(clippy::too_many_arguments)]
fn navigation(
    ui: &Ui,
    rect: egui::Rect,
    response: &egui::Response,
    camera: &ViewCamera,
    (drag, waiting, now): (&mut Option<(ViewCamera, egui::Pos2)>, &mut Option<PendingPick>, f64),
    composition: &Composition<'_>,
    axes: Option<[[f64; 3]; 3]>,
    mode: navigate::Mode,
    (inside, cut): (bool, Option<&CutPlane>),
) -> Option<ViewCamera> {
    let height = f64::from(rect.height());
    let (pointer, delta, scroll, button, modifiers) = ui.input(|i| {
        let down = |b| i.pointer.button_down(b);
        let button = if down(egui::PointerButton::Primary) {
            Some(Button::Left)
        } else if down(egui::PointerButton::Secondary) {
            Some(Button::Right)
        } else if down(egui::PointerButton::Middle) {
            Some(Button::Middle)
        } else {
            None
        };
        (i.pointer.interact_pos(), i.pointer.delta(), i.smooth_scroll_delta.y, button, i.modifiers)
    });
    let keys = Keys { alt: modifiers.alt, ctrl: modifiers.command, shift: modifiers.shift };
    if response.drag_started()
        && let Some(at) = pointer
    {
        *drag = Some((*camera, at));
    }
    if button.is_none() {
        *drag = None;
    }
    // The fixed up axis of the turntable: the model frame's Z when there is one.
    let up_axis = axes.map_or([0.0, 0.0, 1.0], |a| a[2]);
    if response.dragged()
        && let (Some((at_press, from)), Some(at), Some(button)) = (drag.as_ref(), pointer, button)
    {
        let d = at - *from;
        let gesture = Gesture::Drag {
            button,
            keys,
            from_press: (f64::from(d.x), f64::from(d.y)),
            delta: (f64::from(delta.x), f64::from(delta.y)),
        };
        if let Some(moved) = navigate::navigate(mode, &gesture, at_press, camera, height, up_axis, inside) {
            return (moved != *camera).then_some(moved);
        }
    }
    if response.hovered() && scroll != 0.0 {
        let at = pointer.unwrap_or(rect.center()) - rect.center();
        let gesture =
            Gesture::Wheel { keys, points: f64::from(scroll), at: (f64::from(at.x), f64::from(at.y)) };
        return navigate::navigate(mode, &gesture, camera, camera, height, up_axis, inside);
    }
    if response.double_clicked()
        && let Some(at) = pointer
    {
        match pick(rect, at, camera, composition, cut) {
            Ok(Some(point)) => return Some(navigate::recentre(camera, point)),
            Ok(None) => {}
            Err(needs) => {
                *waiting = Some(PendingPick { camera: *camera, at, until: now + PICK_WAIT_S, needs })
            }
        }
    }
    None
}

/// The longest a double click waits for the stored tiles of a surface under the pointer.
const PICK_WAIT_S: f64 = 10.0;

/// A double click on a surface drawn by levels of detail whose ray passes through stored tiles
/// the view does not hold: the camera and pointer it was made with, the tiles it needs (the shell
/// reads them first) and until when it waits.
pub(crate) struct PendingPick {
    camera: ViewCamera,
    at: egui::Pos2,
    until: f64,
    pub(crate) needs: select::Needs,
}

/// The point under the pointer: the first surface the pointer's ray meets after the section cut
/// (on the stored faces: [`select::first_hit`]), or the drawn point nearest to the pointer within
/// [`PICK_PX`] (on a line, its nearest point), whichever is nearer the eye; none when there is
/// neither; the stored tiles to read first when the surface's are not all held.
fn pick(
    rect: egui::Rect,
    at: egui::Pos2,
    camera: &ViewCamera,
    composition: &Composition<'_>,
    cut: Option<&CutPlane>,
) -> Result<Option<[f64; 3]>, select::Needs> {
    let aspect = f64::from(rect.width() / rect.height().max(1.0));
    let d = [
        camera.target[0] - camera.eye[0],
        camera.target[1] - camera.eye[1],
        camera.target[2] - camera.eye[2],
    ];
    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let Some(render) = RenderCamera::new(camera, aspect, distance * NEAR_PART, distance * FAR_PART) else {
        return Ok(None);
    };
    let at = [at.x - rect.min.x, at.y - rect.min.y];
    let viewport = [rect.width(), rect.height()];
    let point = select::pick(composition, &render, viewport, at, PICK_PX, cut).map(|h| h.position);
    let Some(ray) = parallaxcraft_view3d::gizmo::ray_at(camera, viewport, at) else { return Ok(point) };
    let surface = select::first_hit(composition, &ray, cut)?;
    let along = |p: &[f64; 3]| (0..3).map(|i| (p[i] - ray.origin[i]) * ray.dir[i]).sum::<f64>();
    Ok(match (point, surface) {
        (Some(p), Some(s)) => Some(if along(&p) <= along(&s) { p } else { s }),
        (p, s) => p.or(s),
    })
}

/// The temp data of the renderer's held batch keys ([`install_renderer`] puts them there).
const HELD_ID: &str = "parallaxcraft_view3d_held";

/// The bytes of pages made and not yet held by the renderer, by batch key.
type Unsent = Arc<Mutex<HashMap<u64, Arc<Vec<u8>>>>>;

/// What the renderer draws this frame: the product layers batch by batch, with the bytes of the
/// batches it does not hold (made once, kept until it holds them), and the small geometry (the
/// work volume, the selection), made again only when it or the anchor changed.
fn draw_of(
    ui: &Ui,
    held: &Held,
    products: &[&dyn Layer],
    small: &[&dyn Layer],
    selection: &[String],
) -> DrawList {
    use std::hash::{Hash, Hasher};
    let anchor = view_anchor(products, small);
    let small_key = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        layers_key(small).hash(&mut h);
        selection_key(selection, &mut h);
        anchor.map(f64::to_bits).hash(&mut h);
        h.finish()
    };
    let small_id = egui::Id::unique("parallaxcraft_view3d_small");
    let small_bytes = match ui.data(|d| d.get_temp::<Arc<VertexBytes>>(small_id)) {
        Some(bytes) if bytes.key == small_key => bytes,
        _ => {
            let bytes = Arc::new(vertex_bytes(small_key, anchor, small));
            ui.data_mut(|d| d.insert_temp(small_id, bytes.clone()));
            bytes
        }
    };
    let unsent = ui.data_mut(|d| d.get_temp_mut_or_default::<Unsent>(egui::Id::unique(UNSENT_ID)).clone());
    let mut unsent = unsent.lock().unwrap_or_else(PoisonError::into_inner);
    let held = held.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let mut wanted = HashSet::new();
    let list = draw_list(anchor, products, small_bytes, &mut |key, g| {
        if held.contains(&key) {
            return None;
        }
        wanted.insert(key);
        Some(unsent.entry(key).or_insert_with(|| Arc::new(batch_bytes(g, anchor))).clone())
    });
    unsent.retain(|key, _| wanted.contains(key));
    list
}

/// The temp data of [`Unsent`].
const UNSENT_ID: &str = "parallaxcraft_view3d_unsent";

/// The frame interval the view keeps while it moves.
const FRAME_TARGET: f32 = 1.0 / 60.0;
/// The fewest points drawn while the view moves (one first page of a cloud).
const FEWEST_MOVING: f64 = 65_536.0;
/// How long after its last move the camera counts as moving.
const SETTLE_S: f64 = 0.15;

/// How the view draws while its camera moves: how many points keep the frame interval near
/// [`FRAME_TARGET`] on this machine, measured frame by frame (infinite until a frame is slow).
#[derive(Clone, Copy, Debug)]
struct Pace {
    /// The points drawn while it moves.
    allowed: f64,
    /// When the camera last moved (egui time, s).
    moved_at: f64,
    /// The last frame was drawn while moving.
    moving: bool,
    /// Fast moving frames in a row.
    fast: u32,
}

impl Default for Pace {
    fn default() -> Self {
        Self { allowed: f64::INFINITY, moved_at: f64::NEG_INFINITY, moving: false, fast: 0 }
    }
}

impl Pace {
    /// Takes the interval `dt` of a moving frame after a moving frame that drew `drawn` points
    /// of `points`: a slow frame lowers the points drawn in proportion (at most by half), eight
    /// fast frames in a row raise them by a quarter.
    fn take(&mut self, dt: f32, drawn: f64, points: f64) {
        if dt > 1.5 * FRAME_TARGET {
            let scale = f64::from((FRAME_TARGET / dt).clamp(0.5, 0.9));
            self.allowed = (drawn * scale).max(FEWEST_MOVING);
            self.fast = 0;
        } else if dt < 1.2 * FRAME_TARGET {
            self.fast += 1;
            if self.fast >= 8 && self.allowed < points {
                self.allowed = (self.allowed * 1.25).min(points);
                self.fast = 0;
            }
        } else {
            self.fast = 0;
        }
    }
}

/// The part of each point batch drawn this frame: all of it while the camera stands (or with
/// `every_point`), and while it moves the part that keeps the measured frame time ([`Pace`]).
/// A frame that uploads pages is not measured: its time is the upload's.
fn pace(ui: &Ui, moved: bool, every_point: bool, list: &DrawList) -> f32 {
    let id = egui::Id::unique("parallaxcraft_view3d_pace");
    let mut pace = ui.data(|d| d.get_temp::<Pace>(id)).unwrap_or_default();
    let (now, dt) = ui.input(|i| (i.time, i.unstable_dt));
    if moved {
        pace.moved_at = now;
    }
    let moving = !every_point && now - pace.moved_at < SETTLE_S;
    let points = list.points() as f64;
    let uploads = list.layers.iter().flat_map(|l| &l.batches).any(|b| b.bytes.is_some());
    if moving && pace.moving && !uploads && points > 0.0 {
        pace.take(dt, pace.allowed.min(points), points);
    }
    pace.moving = moving;
    ui.data_mut(|d| d.insert_temp(id, pace));
    if !moving || pace.allowed >= points {
        return 1.0;
    }
    // The whole cloud is drawn once the camera stands.
    ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(SETTLE_S));
    (pace.allowed / points) as f32
}

#[cfg(not(target_arch = "wasm32"))]
fn paint(ui: &mut Ui, rect: egui::Rect, camera: RenderCamera, list: Arc<DrawList>, fraction: f32) {
    ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, Paint { camera, list, fraction }));
}

#[cfg(target_arch = "wasm32")]
fn paint(_: &mut Ui, _: egui::Rect, _: RenderCamera, _: Arc<DrawList>, _: f32) {}

/// The renderer of the view, kept in the callback resources of egui-wgpu. The app installs it
/// once ([`install_renderer`]).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct ViewRenderer(pub parallaxcraft_view3d::render::Renderer);

/// The bits of the depth buffer that the app asks of egui-wgpu (`NativeOptions::depth_buffer`):
/// the 3D view tests depth in it, so a surface hides what lies behind it.
pub const DEPTH_BITS: u8 = 32;

/// Installs the renderer of the 3D view in egui-wgpu's resources, for targets of `format` with
/// the depth buffer of [`DEPTH_BITS`]; the set of the pages it holds goes to `ctx`'s data, so
/// the pane sends the bytes of a page until it is held.
#[cfg(not(target_arch = "wasm32"))]
pub fn install_renderer(ctx: &egui::Context, state: &egui_wgpu::RenderState) {
    let depth = egui_wgpu::depth_format_from_bits(DEPTH_BITS, 0);
    let renderer = parallaxcraft_view3d::render::Renderer::new(&state.device, state.target_format, depth);
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique(HELD_ID), renderer.held()));
    state.renderer.write().callback_resources.insert(ViewRenderer(renderer));
}

#[cfg(not(target_arch = "wasm32"))]
struct Paint {
    camera: RenderCamera,
    list: Arc<DrawList>,
    /// The part of each point batch drawn ([`pace`]).
    fraction: f32,
}

#[cfg(not(target_arch = "wasm32"))]
impl egui_wgpu::CallbackTrait for Paint {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(ViewRenderer(r)) = resources.get_mut::<ViewRenderer>() {
            r.prepare(device, queue, &self.camera, &self.list);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(ViewRenderer(r)) = resources.get::<ViewRenderer>() {
            r.paint(pass, self.fraction);
        }
    }
}
