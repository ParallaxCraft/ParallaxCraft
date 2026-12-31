//! The images part of the Images pane as a details table (app subplan §6.5 row "Image list";
//! UI-001): one row per image, under a header with one caption per column. A click on the caption
//! of a column the engine sorts by (`images.list` `sort`: the image id and the sharpness) orders
//! the list; the other captions say they do not sort. The table draws only the rows on the screen
//! and asks for only their pages ([`crate::images`]).

use egui::Ui;
use parallaxcraft_client::ImageRow;
use parallaxcraft_commands::{ImageQuality, ImageSort};

use parallaxcraft_pipeline::info::C01Q;

use crate::icons::{self, Mark};
use crate::jobs::count_text;
use crate::panes::name_field;
use crate::shell::Shell;

/// The side of a thumbnail in the table.
const THUMB_SIDE: f32 = 64.0;

/// A column of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Column {
    Id,
    Thumbnail,
    Label,
    Size,
    Sensor,
    Sharpness,
    Blur,
    Use,
    State,
    Outcome,
}

impl Column {
    const ALL: [Self; 10] = [
        Self::Id,
        Self::Thumbnail,
        Self::Label,
        Self::Size,
        Self::Sensor,
        Self::Sharpness,
        Self::Blur,
        Self::Use,
        Self::State,
        Self::Outcome,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Id => "Id",
            Self::Thumbnail => "Thumbnail",
            Self::Label => "Label",
            Self::Size => "Size",
            Self::Sensor => "Sensor",
            Self::Sharpness => "Sharpness",
            Self::Blur => "Blur",
            Self::Use => "Use",
            Self::State => "State",
            Self::Outcome => "Outcome",
        }
    }

    fn width(self) -> f32 {
        match self {
            Self::Id | Self::Use => 48.0,
            Self::Thumbnail => THUMB_SIDE + 8.0,
            Self::Label => 140.0,
            Self::Size => 90.0,
            Self::Sensor => 150.0,
            // Room for the sort arrow after the caption.
            Self::Sharpness => 96.0,
            Self::Blur => 80.0,
            // Room for the state mark before "source not found".
            Self::State => 126.0,
            Self::Outcome => 140.0,
        }
    }

    /// The order of `images.list` that a click on the caption asks for, if the engine sorts by
    /// this column.
    pub(crate) fn sort(self) -> Option<ImageSort> {
        match self {
            Self::Id => Some(ImageSort::Id),
            Self::Sharpness => Some(ImageSort::Sharpness),
            _ => None,
        }
    }
}

/// A sharpness score with three significant digits: the score is a variance of values from 0 to 1,
/// so it is often far below 1, and the user types a limit between two of them.
fn score_text(score: f64) -> String {
    let digits = if score > 0.0 { (2.0 - score.log10().floor()).clamp(0.0, 12.0) as usize } else { 0 };
    format!("{score:.digits$}")
}

/// The mark before the words of the State column.
fn state_mark(r: &ImageRow) -> Mark {
    match (r.source_missing, r.eligible, r.excluded) {
        (true, ..) => Mark::SourceMissing,
        (_, true, false) => Mark::Used,
        (_, true, true) => Mark::SetAside,
        (_, false, _) => Mark::NotUsable,
    }
}

/// The text of a cell (none for the cells that are widgets: the thumbnail and the check box).
pub(crate) fn cell_text(shell: &Shell, column: Column, r: &ImageRow) -> Option<String> {
    let t = |s| shell.tr.t(s).to_string();
    Some(match column {
        Column::Id => r.id.clone(),
        Column::Label => r.label.clone(),
        Column::Size => format!("{}×{}", r.width, r.height),
        Column::Sensor => shell.sensor_name(&r.sensor),
        Column::Sharpness | Column::Blur if r.quality == ImageQuality::NotRun => t("not run"),
        Column::Sharpness | Column::Blur if r.quality == ImageQuality::NotMeasured => t("not measured"),
        Column::Sharpness => r.sharpness.map_or_else(|| t("not known"), score_text),
        Column::Blur => r.blur_px.map_or_else(|| t("not known"), |b| format!("{b:.2} px")),
        Column::State if r.source_missing => t("source not found"),
        Column::State => match (r.eligible, r.excluded) {
            (true, false) => t("eligible"),
            (true, true) => t("excluded"),
            (false, _) => t("not eligible"),
        },
        Column::Outcome => r.outcome.clone(),
        Column::Thumbnail | Column::Use => return None,
    })
}

pub(crate) fn images_part(shell: &mut Shell, ui: &mut Ui) {
    let total = shell.images.total;
    ui.horizontal(|ui| {
        ui.label(format!("{} {}", shell.tr.t("Images:"), count_text(total)));
        ui.checkbox(&mut shell.show_thumbnails, shell.tr.t("Thumbnails"));
    });
    exclusion_bar(shell, ui);
    if let Some(problem) = &shell.images.problem {
        ui.label(problem.as_str());
    }
    let thumbs = shell.show_thumbnails;
    let columns: Vec<Column> =
        Column::ALL.into_iter().filter(|c| thumbs || *c != Column::Thumbnail).collect();
    let text_height = ui.text_style_height(&egui::TextStyle::Body);
    let row_height = if thumbs { THUMB_SIDE + 4.0 } else { text_height + 4.0 };
    let rows = usize::try_from(total.unwrap_or(0)).unwrap_or(usize::MAX);
    let mut visible = 0..0;
    // The header scrolls sideways with the rows and stays on top when they scroll down.
    egui::ScrollArea::horizontal().auto_shrink(false).show(ui, |ui| {
        header(shell, ui, &columns, text_height + 6.0);
        ui.separator();
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(ui, row_height, rows, |ui, range| {
            visible = range.clone();
            for i in range {
                match shell.images.row(i as u64).cloned() {
                    Some(r) => row(shell, ui, &columns, row_height, &r),
                    None => {
                        ui.add_sized([ui.available_width(), row_height], egui::Label::new(shell.tr.t("…")));
                    }
                }
            }
        });
    });
    if total.is_none() {
        visible = 0..1;
    }
    shell.want_images(visible.start as u64..visible.end as u64);
}

/// Exclusion: every image below a sharpness score (the check box of a row is in the table). The
/// sharpness has no default value: the user sorts by it, reads the list and picks it. Without a
/// run of the image quality step there is no score to compare, and the bar says so.
fn exclusion_bar(shell: &mut Shell, ui: &mut Ui) {
    let editable = shell.enabled("images.exclude");
    let measured = shell.products.iter().any(|p| p.current && p.kind == C01Q.output);
    ui.horizontal(|ui| {
        ui.add_enabled_ui(editable.is_ok(), |ui| {
            let caption = shell.tr.t("Exclude images with sharpness below");
            let label = ui.label(caption);
            let field = ui.add(egui::TextEdit::singleline(&mut shell.sharpness_below).desired_width(60.0));
            name_field(field, &label, caption);
            let value_ok =
                shell.sharpness_below.trim().parse::<f64>().is_ok_and(|v| v.is_finite() && v > 0.0);
            let exclude = ui.add_enabled(value_ok && measured, egui::Button::new(shell.tr.t("Exclude")));
            let exclude = if !measured {
                exclude.on_disabled_hover_text(shell.tr.t(
                    "The image quality step has not run: no image has a sharpness score. Run Measure image quality first.",
                ))
            } else if value_ok {
                exclude
            } else {
                exclude.on_disabled_hover_text(shell.tr.t("Type a positive sharpness value."))
            };
            if exclude.clicked() {
                shell.exclude_below_sharpness();
            }
            if ui.button(shell.tr.t("Include all")).clicked() {
                shell.include_all_images();
            }
        })
        .response
        .on_disabled_hover_text(editable.err().unwrap_or_default());
    });
}

/// The captions. A column the engine sorts by is a button, with the sort arrow while the list is
/// in its order (lowest first); the others are plain captions.
fn header(shell: &mut Shell, ui: &mut Ui, columns: &[Column], height: f32) {
    ui.horizontal(|ui| {
        for &column in columns {
            let title = shell.tr.t(column.title());
            let size = [column.width(), height];
            match column.sort() {
                Some(sort) => {
                    let sorted =
                        (shell.image_sort == sort).then(|| (false, shell.tr.t("sorted, lowest first")));
                    let tip = shell.tr.t("Sort by this column, lowest first");
                    if icons::sort_caption(ui, size, title, tip, sorted) {
                        shell.sort_images(sort);
                    }
                }
                None => {
                    ui.add_sized(size, egui::Label::new(egui::RichText::new(title).strong()).truncate());
                }
            }
        }
    });
}

fn row(shell: &mut Shell, ui: &mut Ui, columns: &[Column], height: f32, r: &ImageRow) {
    let line = ui.horizontal(|ui| {
        ui.set_height(height);
        for &column in columns {
            let size = [column.width(), height];
            match column {
                Column::Thumbnail => {
                    shell.want_thumbnail(r);
                    ui.allocate_ui(size.into(), |ui| {
                        ui.set_min_width(column.width());
                        thumbnail(shell, ui, &r.thumbnail, &r.label);
                    });
                }
                Column::Use => {
                    ui.allocate_ui(size.into(), |ui| {
                        ui.set_min_width(column.width());
                        use_box(shell, ui, r);
                    });
                }
                Column::State => {
                    let text = cell_text(shell, column, r).unwrap_or_default();
                    let cell = egui::Layout::left_to_right(egui::Align::Center);
                    ui.allocate_ui_with_layout(size.into(), cell, |ui| {
                        ui.set_min_size(size.into());
                        state_mark(r).show(ui);
                        ui.add(egui::Label::new(text).truncate());
                    });
                }
                _ => {
                    let text = cell_text(shell, column, r).unwrap_or_default();
                    ui.add_sized(size, egui::Label::new(text).truncate());
                }
            }
        }
    });
    // The context menu of a row: "Locate photos", the item of the Process menu too.
    let ask = crate::shell::PathAsk::LocatePhotos;
    line.response.interact(egui::Sense::click()).context_menu(|ui| {
        let enabled = shell.enabled(ask.command());
        let item =
            ui.add_enabled(enabled.is_ok(), egui::Button::new(format!("{}…", shell.tr.t(ask.title()))));
        let item = item.on_disabled_hover_text(enabled.err().unwrap_or_default());
        if item.clicked() {
            shell.ask_path(ask);
            ui.close();
        }
        // "Use the changed photos" for this photo alone, when its bytes changed.
        if r.outcome == "source changed" {
            let enabled = shell.enabled("images.use_changed");
            let label = format!("{}…", shell.tr.t("Use the changed photo"));
            let item = ui.add_enabled(enabled.is_ok(), egui::Button::new(label));
            let item = item.on_disabled_hover_text(enabled.err().unwrap_or_default());
            if item.clicked() {
                shell.open_use_changed(vec![r.label.clone()]);
                ui.close();
            }
        }
    });
}

/// The check box of a row. On: the image takes part in the steps after ingest. An image that
/// ingest could not use has nothing to switch.
fn use_box(shell: &mut Shell, ui: &mut Ui, r: &ImageRow) {
    let mut used = !r.excluded;
    let reason = if r.eligible {
        shell.enabled("images.exclude").err()
    } else {
        Some(shell.tr.t("Ingest could not use this image.").to_string())
    };
    let check = ui.add_enabled(reason.is_none(), egui::Checkbox::without_text(&mut used));
    let name = format!("{} {}", shell.tr.t("Use"), r.label);
    let check = check.accessible_name(&name);
    let check = match reason {
        Some(reason) => check.on_disabled_hover_text(reason),
        None => check.on_hover_text(shell.tr.t("Use this image in the steps after ingest")),
    };
    if check.changed() {
        shell.set_image_used(&r.label, used);
    }
}

/// A thumbnail, or a box of its size with what is known about it.
fn thumbnail(shell: &mut Shell, ui: &mut Ui, hash: &str, label: &str) {
    let size = egui::vec2(THUMB_SIDE, THUMB_SIDE);
    match shell.thumbnails.texture(ui.ctx(), hash) {
        Ok(Some(texture)) => {
            let [w, h] = texture.size();
            let scale = THUMB_SIDE / (w.max(h).max(1) as f32);
            let shown = egui::vec2(w as f32 * scale, h as f32 * scale);
            let alt = format!("{} {label}", shell.tr.t("Thumbnail of"));
            ui.allocate_ui(size, |ui| ui.add(egui::Image::new((texture.id(), shown)).alt_text(alt)));
        }
        Ok(None) => {
            ui.add_sized(size, egui::Label::new(shell.tr.t("…")));
        }
        Err(why) => {
            let column = egui::Layout::top_down(egui::Align::Center);
            ui.allocate_ui_with_layout(size, column, |ui| {
                Mark::NoThumbnail.show(ui);
                ui.label(shell.tr.t("no thumbnail"));
            })
            .response
            .on_hover_text(why);
        }
    }
}
