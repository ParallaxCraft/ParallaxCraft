//! The Raster view pane: draws the tiles of [`crate::raster::RasterView`] (the rules are there).
//! Drag pans, the wheel zooms; the buttons do the same from the keyboard.

use egui::{Color32, Rect, Ui, pos2, vec2};

use crate::icons;
use crate::shell::Shell;

pub(crate) fn show(shell: &mut Shell, ui: &mut Ui) {
    let t = |s: &str| shell.tr.t(s).to_string();
    if shell.raster.header.is_none() {
        ui.label(t("No orthomosaic is shown. Use Show on an orthomosaic in the project tree."));
        return;
    }
    let Some(info) = shell.raster.info.clone() else {
        match &shell.raster.problem {
            Some(reason) => ui.colored_label(ui.visuals().error_fg_color, reason.as_str()),
            None => ui.label(t("Reading the grid of the orthomosaic…")),
        };
        return;
    };
    let Some([w0, h0]) = info.levels.first().copied() else {
        ui.label(t("The orthomosaic has no pixels."));
        return;
    };
    let mut fit = false;
    let mut factor = 1.0f32;
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut shell.raster.show_filled, t("Show filled pixels (tinted)"));
        fit = icons::button(ui, icons::RASTER_FIT, "raster", &t("Fit"), Ok(()));
        if icons::button(ui, icons::ZOOM_IN, "raster", &t("Zoom in"), Ok(())) {
            factor = 2.0;
        }
        if icons::button(ui, icons::ZOOM_OUT, "raster", &t("Zoom out"), Ok(())) {
            factor = 0.5;
        }
    });
    ui.label(format!(
        "{} {w0} × {h0} px, {} {} {}; {} {}, {} {}, {} {}",
        t("Grid:"),
        t("pixel"),
        info.pixel_size,
        info.unit,
        info.observed,
        t("observed"),
        info.filled,
        t("filled (not observed)"),
        info.empty,
        t("empty"),
    ));
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
    let fit_zoom = (rect.width() / w0 as f32).min(rect.height() / h0 as f32).max(1e-6);
    let mut zoom = match shell.raster.zoom {
        Some(z) if !fit => z,
        _ => {
            shell.raster.centre = [w0 as f32 / 2.0, h0 as f32 / 2.0];
            fit_zoom
        }
    };
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            factor *= (scroll / 200.0).exp();
        }
    }
    zoom = (zoom * factor).clamp(fit_zoom.min(1.0) / 4.0, 64.0);
    if response.dragged() {
        let d = response.drag_delta();
        shell.raster.centre[0] -= d.x / zoom;
        shell.raster.centre[1] -= d.y / zoom;
    }
    shell.raster.zoom = Some(zoom);

    // The part of level 0 in the pane.
    let [cx, cy] = shell.raster.centre;
    let to_screen =
        |x: f32, y: f32| pos2(rect.center().x + (x - cx) * zoom, rect.center().y + (y - cy) * zoom);
    let half = vec2(rect.width(), rect.height()) / (2.0 * zoom);
    let view = [
        (cx - half.x).max(0.0),
        (cy - half.y).max(0.0),
        (cx + half.x).min(w0 as f32),
        (cy + half.y).min(h0 as f32),
    ];
    let painter = ui.painter_at(rect);
    // The canvas colour: empty pixels and the area outside the raster show it.
    let ink = crate::ink::ink(ui.ctx());
    painter.rect_filled(rect, 0.0, ink.canvas);
    let level = shell.raster.level_for(zoom);
    let mut tiles = Vec::new();
    if view[0] < view[2] && view[1] < view[3] {
        tiles = shell.raster.tiles_for(level, view);
        let scale = (1u32 << level) as f32;
        for ask in &tiles {
            let Some(texture) = shell.raster.texture(ui.ctx(), ask) else { continue };
            let (x, y) = (ask.x0 as f32 * scale, ask.y0 as f32 * scale);
            // The last tile of a coarser level may reach past level 0 by less than a pixel.
            let (x1, y1) = (
                ((ask.x0 + ask.w) as f32 * scale).min(w0 as f32),
                ((ask.y0 + ask.h) as f32 * scale).min(h0 as f32),
            );
            let uv = Rect::from_min_max(
                pos2(0.0, 0.0),
                pos2((x1 - x) / (ask.w as f32 * scale), (y1 - y) / (ask.h as f32 * scale)),
            );
            painter.image(
                texture.id(),
                Rect::from_min_max(to_screen(x, y), to_screen(x1, y1)),
                uv,
                Color32::WHITE,
            );
        }
    }
    painter.rect_stroke(
        Rect::from_min_max(to_screen(0.0, 0.0), to_screen(w0 as f32, h0 as f32)),
        0.0,
        egui::Stroke::new(1.0, ink.frame),
        egui::StrokeKind::Outside,
    );
    let mut notes = Vec::new();
    if let Some(note) = shell.raster.detail_note(level) {
        notes.push(t(&note));
    }
    if let Some(reason) = &shell.raster.problem {
        notes.push(reason.clone());
    }
    notes.push(t("Filled pixels are tinted magenta and part transparent: they are interpolated, not observed. Empty pixels show the background."));
    let mut y = rect.top() + 4.0;
    for note in notes {
        painter.text(
            pos2(rect.left() + 4.0, y),
            egui::Align2::LEFT_TOP,
            note,
            egui::FontId::proportional(12.0),
            ink.text,
        );
        y += 16.0;
    }
    // After the last use of the translations: the read borrows the whole shell.
    shell.want_raster(&tiles);
}
