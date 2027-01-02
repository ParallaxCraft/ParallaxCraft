//! The Review pane (app subplan §6.5 "Review panes (D9)", "Quality values"; row M1-10;
//! plans/fv/dense.md §5.15 "Review data (D9)"): the read-only review of the current orientation,
//! one component at a time (each is in its own frame).
//!
//! - Calibration: per sensor, the terms (estimated with their standard deviation, fixed with
//!   their value and source, held at their start because the data does not fix them, with the
//!   reason), the correlations with the strong ones marked, the valid region, the residual
//!   vectors over the image, the distortion of the terms and the radial profiles, and the warning
//!   of a radial pattern that the model does not explain.
//! - Cameras: the camera error table, sorted by the engine; a row selects its camera in the 3D
//!   view.
//! - Tie points: one value's histogram with percentiles, and the colouring of the tie points of
//!   the 3D view by it with a legend and a shown range, which changes only what is drawn.
//!
//! The numbers come from the engine (`orientation.review`, `orientation.cameras`,
//! `orientation.quality`): the CLI and MCP give the same. This module holds what the pane shows
//! and draws it; the shell asks.

use egui::{Color32, Sense, Stroke, Ui, Vec2, pos2, vec2};
use parallaxcraft_client::{ProductRow, QueryResult, Status};
use parallaxcraft_commands::review::{
    CameraRow, CameraSort, PointColouring, PointValue, QualityView, ReviewView, STRONG_CORRELATION,
    SensorReview,
};

use crate::icons::{self, Mark};
use crate::panes::name_field;
use crate::shell::Shell;
use crate::tr::Tr;

/// The rows of one camera-table page the pane asks for.
pub const CAMERA_PAGE: u64 = 10_000;

/// A part of the pane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReviewTab {
    #[default]
    Calibration,
    Cameras,
    TiePoints,
}

impl ReviewTab {
    pub const ALL: [ReviewTab; 3] = [ReviewTab::Calibration, ReviewTab::Cameras, ReviewTab::TiePoints];

    pub fn title(self) -> &'static str {
        match self {
            ReviewTab::Calibration => "Calibration",
            ReviewTab::Cameras => "Cameras",
            ReviewTab::TiePoints => "Tie points",
        }
    }
}

/// What the Review pane shows.
#[derive(Clone, Debug, Default)]
pub struct ReviewState {
    pub tab: ReviewTab,
    /// The pane asked for the orientation it reviews (none: there is no current orientation).
    pub started: bool,
    /// The orientation reviewed (its header) and the component asked for (none: the one with the
    /// most cameras, which the answer names).
    pub orientation: Option<String>,
    pub component: Option<u32>,
    pub view: Option<ReviewView>,
    pub problem: Option<String>,
    /// The sensor shown, by its place in the review.
    pub sensor: usize,
    /// The camera table so far, its number of rows, its order.
    pub cameras: Vec<CameraRow>,
    pub camera_total: Option<u64>,
    pub cameras_problem: Option<String>,
    pub sort: CameraSort,
    pub descending: bool,
    /// The tie-point value, its typed range (empty: open), its histogram.
    pub value: PointValue,
    pub min: String,
    pub max: String,
    pub quality: Option<QualityView>,
    pub quality_problem: Option<String>,
    /// The colouring of the tie points of the 3D view by a value; none: their colours in the
    /// photos.
    pub colouring: Option<PointColouring>,
    pub(crate) generation: u64,
    pub(crate) camera_generation: u64,
    pub(crate) quality_generation: u64,
}

/// The orientation the pane reviews: the current one of the block.
pub fn target(products: &[ProductRow]) -> Option<String> {
    products
        .iter()
        .find(|p| p.kind == crate::stages::c03::KIND && p.current && p.scope == "block")
        .map(|p| p.header.clone())
}

/// A typed bound, none when empty.
pub fn bound(text: &str) -> Option<String> {
    let t = text.trim();
    (!t.is_empty()).then(|| t.to_string())
}

impl ReviewState {
    /// Starts the review of `orientation` (component `component`): what was shown goes, and an
    /// answer for an earlier ask is dropped.
    pub(crate) fn start(&mut self, orientation: Option<String>, component: Option<u32>) {
        if self.orientation != orientation {
            self.colouring = None;
            self.min.clear();
            self.max.clear();
        }
        self.started = true;
        self.orientation = orientation;
        self.component = component;
        self.generation += 1;
        self.view = None;
        self.problem = None;
        self.sensor = 0;
        self.quality = None;
        self.quality_problem = None;
        self.restart_cameras();
    }

    pub(crate) fn restart_cameras(&mut self) {
        self.camera_generation += 1;
        self.cameras.clear();
        self.camera_total = None;
        self.cameras_problem = None;
    }

    /// Whether the pane colours the tie points of `orientation`.
    pub fn colours(&self, orientation: &str) -> bool {
        self.colouring.is_some() && self.orientation.as_deref() == Some(orientation)
    }

    pub(crate) fn take_review(&mut self, result: QueryResult) {
        match result.review.filter(|_| result.status == Status::Ok) {
            Some(view) => {
                self.component = Some(view.component);
                self.view = Some(*view);
            }
            None => self.problem = Some(result.reasons.join("; ")),
        }
    }

    /// Takes a page of the camera table; the start of the next page when there is one.
    pub(crate) fn take_cameras(&mut self, result: QueryResult) -> Option<String> {
        if result.status != Status::Ok {
            self.cameras_problem = Some(result.reasons.join("; "));
            return None;
        }
        self.camera_total = result.camera_total;
        self.cameras.extend(result.camera_rows);
        result.next
    }

    pub(crate) fn take_quality(&mut self, result: QueryResult) {
        match result.quality.filter(|_| result.status == Status::Ok) {
            Some(q) => {
                self.quality = Some(*q);
                self.quality_problem = None;
            }
            None => self.quality_problem = Some(result.reasons.join("; ")),
        }
    }
}

/// The text of `source` in the user's language, owned (so the shell can change after it).
fn w(shell: &Shell, source: &str) -> String {
    shell.tr.t(source).to_string()
}

/// A number with its unit, or "not available".
fn value_text(tr: &Tr, value: Option<f64>, unit: &str) -> String {
    match value {
        Some(v) if unit.is_empty() => format!("{v:.4}"),
        Some(v) => format!("{v:.4} {unit}"),
        None => tr.t("not available").to_string(),
    }
}

/// The pane.
pub(crate) fn pane(shell: &mut Shell, ui: &mut Ui) {
    if shell.project.is_none() {
        ui.label(shell.tr.t("No project is open."));
        return;
    }
    let target = target(&shell.products);
    if !shell.review.started || target != shell.review.orientation {
        shell.ask_review(None);
    }
    if shell.review.orientation.is_none() {
        ui.label(shell.tr.t("No current orientation: run Orient images first."));
        return;
    }
    ui.horizontal(|ui| {
        for tab in ReviewTab::ALL {
            let on = shell.review.tab == tab;
            if ui.selectable_label(on, shell.tr.t(tab.title())).clicked() {
                shell.review.tab = tab;
            }
        }
    });
    if let Some(problem) = shell.review.problem.clone() {
        ui.label(format!("{} {problem}", shell.tr.t("The review cannot be read:")));
        return;
    }
    let Some(view) = shell.review.view.clone() else {
        ui.label(shell.tr.t("Reading the review…"));
        return;
    };
    component_bar(shell, ui, &view);
    ui.separator();
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| match shell.review.tab {
        ReviewTab::Calibration => calibration(shell, ui, &view),
        ReviewTab::Cameras => cameras(shell, ui, &view),
        ReviewTab::TiePoints => tie_points(shell, ui),
    });
}

/// The component shown, the others to choose, and the frame.
fn component_bar(shell: &mut Shell, ui: &mut Ui, view: &ReviewView) {
    ui.horizontal_wrapped(|ui| {
        ui.label(format!(
            "{} {} · {} {} · {} {} · {} {}",
            w(shell, "Component"),
            view.component,
            view.cameras,
            w(shell, "cameras"),
            view.tie_points,
            w(shell, "tie points"),
            view.not_oriented,
            w(shell, "images not oriented"),
        ));
        if view.components.len() > 1 {
            let mut chosen = None;
            for &c in &view.components {
                let label = format!("{} {c}", w(shell, "Component"));
                if ui.selectable_label(c == view.component, label).clicked() && c != view.component {
                    chosen = Some(c);
                }
            }
            if let Some(c) = chosen {
                shell.ask_review(Some(c));
            }
        }
    });
    ui.label(format!("{} {}", w(shell, "Frame:"), view.frame));
    let e = &view.errors;
    ui.label(format!(
        "{} {:.3} px RMS, {:.3} px p95, {:.3} px max; {} {:.3} RMS ({} {})",
        w(shell, "Reprojection error:"),
        e.rms_px,
        e.p95_px,
        e.max_px,
        w(shell, "normalised"),
        e.rms_normalised,
        e.count,
        w(shell, "projections"),
    ));
    match &view.solve {
        Some(s) => {
            let sigma0 = s.sigma0_squared.map_or_else(
                || w(shell, "not available"),
                |v| {
                    format!(
                        "{v:.4}{}",
                        if s.sigma0_approximate {
                            format!(" ({})", w(shell, "approximate"))
                        } else {
                            String::new()
                        }
                    )
                },
            );
            ui.label(format!(
                "{} {} {} {}, {}, {} σ0² {sigma0}, {} {}",
                w(shell, "Last solve:"),
                s.iterations,
                w(shell, "iterations,"),
                s.stop,
                s.loss,
                w(shell, "redundancy"),
                s.degrees_of_freedom,
                if view.settled {
                    w(shell, "observations settled")
                } else {
                    w(shell, "observations not settled")
                },
            ));
        }
        None => {
            ui.label(format!("{} {}", w(shell, "Last solve:"), w(shell, "not available")));
        }
    }
    // An adjustment whose whole tie-point set did not fit the node's memory (plans/fv/sparse.md
    // §5.6 "Fewer tie points for the large problem").
    if let Some(t) = &view.tie_point_reduction {
        ui.label(format!(
            "{} {} {}: {} {} {} {}; {} {} {}; {} {} MiB ({} {} MiB)",
            w(shell, "Fewer tie points:"),
            t.limit,
            w(shell, "per image"),
            t.adjusted_points,
            w(shell, "of"),
            t.all_points,
            w(shell, "points adjusted"),
            t.triangulated_points,
            w(shell, "triangulated after it, of"),
            t.deferred_tracks,
            w(shell, "memory"),
            t.memory_reduced_mib,
            w(shell, "whole set"),
            t.memory_whole_mib,
        ));
    }
}

fn calibration(shell: &mut Shell, ui: &mut Ui, view: &ReviewView) {
    let t = |s| shell.tr.t(s).to_string();
    if view.sensors.is_empty() {
        ui.label(t("No calibration review is stored for this component."));
        return;
    }
    if view.sensors.len() > 1 {
        ui.horizontal_wrapped(|ui| {
            for (k, s) in view.sensors.iter().enumerate() {
                let label = format!("{} {}", t("Sensor"), s.sensor);
                if ui.selectable_label(shell.review.sensor == k, label).clicked() {
                    shell.review.sensor = k;
                }
            }
        });
    }
    let Some(s) = view.sensors.get(shell.review.sensor).or(view.sensors.first()) else { return };
    let start = shell
        .sensors
        .as_ref()
        .and_then(|rows| rows.iter().find(|r| r.id == s.sensor))
        .map_or_else(|| t("not known"), |r| r.start_source.clone());
    ui.label(format!(
        "{} {} · {} {} · {}×{} px · {} {start}",
        t("Sensor"),
        s.sensor,
        t("model"),
        s.model,
        s.width,
        s.height,
        t("start values:"),
    ));
    for warning in [&s.model_warning, &s.radial_warning].into_iter().flatten() {
        let text = egui::RichText::new(shell.tr.t(warning)).color(ui.visuals().warn_fg_color);
        Mark::Warning.line(ui, text);
    }
    ui.label(format!("{} {}", t("Precision:"), s.sigma_label));
    ui.label(t("Precision is not accuracy: it does not show the effect of the settings."));
    terms_part(&shell.tr, ui, s);
    correlations(&shell.tr, ui, s);
    ui.label(format!(
        "{} {} · {} {:.1} px · {}",
        t("Image position precision:"),
        value_text(&shell.tr, s.position_sigma_px, "px"),
        t("valid region radius"),
        s.valid_radius_px,
        if s.covers_image {
            t("the valid region covers the image")
        } else {
            format!(
                "{:.1} % {}",
                100.0 * s.outside_share,
                t("of the image is outside the valid region and not used")
            )
        },
    ));
    ui.separator();
    ui.label(t("Residuals over the image (mean vector per cell, weights one over the feature scale):"));
    residual_plot(&shell.tr, ui, s);
    ui.label(t("Distortion of the terms over the image (from the same model with no distortion terms):"));
    distortion_plot(&shell.tr, ui, s);
    ui.label(t("Radial profiles: the distortion of the terms, and the mean radial residual per ring with its standard error:"));
    radial_plot(&shell.tr, ui, s);
    for r in &s.radial {
        if r.count > 0 {
            ui.label(format!(
                "{:.0} px: {:+.3} ± {:.3} px ({} RMS {:.3} px, {} {})",
                r.radius_px,
                r.mean_px,
                r.standard_error_px,
                t("radial"),
                r.rms_px,
                r.count,
                t("observations"),
            ));
        }
    }
}

/// The terms, in three groups: estimated, fixed, held at the start value.
fn terms_part(tr: &Tr, ui: &mut Ui, s: &SensorReview) {
    let groups = [
        ("free", "Estimated (standard deviation as stored):"),
        ("fixed", "Fixed (value and saved state):"),
        ("held", "Held at the start value because the data does not fix them (reason):"),
    ];
    for (group, caption) in groups {
        let rows: Vec<_> = s.terms.iter().filter(|r| r.group == group).collect();
        if rows.is_empty() {
            continue;
        }
        ui.label(egui::RichText::new(tr.t(caption)).strong());
        egui::Grid::new(format!("pxc-review-terms-{}-{group}", s.sensor)).striped(true).show(ui, |ui| {
            for r in rows {
                ui.label(&r.term);
                ui.label(format!("{:.6} {}", r.value, r.unit));
                match group {
                    "free" => ui.label(format!("± {}", value_text(tr, r.sigma, &r.unit))),
                    "fixed" => ui.label(tr.t(&r.saved)),
                    _ => ui.label(tr.t(&r.state)),
                };
                ui.end_row();
            }
        });
    }
}

fn correlations(tr: &Tr, ui: &mut Ui, s: &SensorReview) {
    let n = s.estimated.len();
    if n == 0 || s.correlation.len() != n * n {
        ui.label(format!("{} {}", tr.t("Correlations:"), tr.t("not available")));
        return;
    }
    ui.label(tr.t("Correlations of the estimated terms"));
    // The legend of the mark in the cells.
    let strong = tr.t("strong");
    Mark::Strong.line(
        ui,
        format!("{strong}: |ρ| ≥ {STRONG_CORRELATION}; {} {}", s.strong.len(), tr.t("strong pairs")),
    );
    egui::Grid::new(format!("pxc-review-correlation-{}", s.sensor)).striped(true).show(ui, |ui| {
        ui.label("");
        for name in &s.estimated {
            ui.label(name);
        }
        ui.end_row();
        for a in 0..n {
            ui.label(&s.estimated[a]);
            for b in 0..n {
                let rho = s.correlation[a * n + b];
                ui.horizontal(|ui| {
                    ui.label(format!("{rho:+.2}"));
                    if a != b && rho.abs() >= STRONG_CORRELATION {
                        Mark::Strong.show_named(ui, strong);
                    }
                });
            }
            ui.end_row();
        }
    });
}

/// A plot area of the image's shape, at most `width` wide, and the map from pixels into it.
fn image_area(ui: &mut Ui, width: u32, height: u32) -> (egui::Rect, egui::Painter, f32) {
    let w = ui.available_width().clamp(200.0, 480.0);
    let aspect = if width > 0 { height as f32 / width as f32 } else { 0.75 };
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, (w * aspect).max(40.0)), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
    let per_px = if width > 0 { w / width as f32 } else { 1.0 };
    (rect, painter, per_px)
}

/// Arrows on a grid of cells over the image, scaled so the longest is about a cell, with the
/// legend of the scale.
fn arrows(
    tr: &Tr,
    ui: &mut Ui,
    s: &SensorReview,
    columns: u32,
    rows: u32,
    vectors: &[Option<[f64; 2]>],
    colour: Color32,
) {
    if columns == 0 || rows == 0 || vectors.len() != (columns * rows) as usize {
        ui.label(tr.t("not available"));
        return;
    }
    let longest = vectors.iter().flatten().map(|v| v[0].hypot(v[1])).fold(0.0, f64::max);
    let (rect, painter, _) = image_area(ui, s.width, s.height);
    let cell = vec2(rect.width() / columns as f32, rect.height() / rows as f32);
    let gain = if longest > 0.0 { 0.9 * cell.x.min(cell.y) / longest as f32 } else { 0.0 };
    let ink = crate::ink::ink(ui.ctx());
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0, ink.frame), egui::StrokeKind::Inside);
    for j in 0..rows {
        for i in 0..columns {
            let Some([dx, dy]) = vectors[(j * columns + i) as usize] else { continue };
            let centre = rect.min + vec2((i as f32 + 0.5) * cell.x, (j as f32 + 0.5) * cell.y);
            painter.arrow(centre, vec2(dx as f32, dy as f32) * gain, Stroke::new(1.0, colour));
        }
    }
    ui.label(format!(
        "{} {} px ({} {:.0} px)",
        tr.t("Longest arrow:"),
        if longest > 0.0 { format!("{longest:.3}") } else { "0".into() },
        tr.t("drawn"),
        0.9 * cell.x.min(cell.y),
    ));
}

fn residual_plot(tr: &Tr, ui: &mut Ui, s: &SensorReview) {
    let vectors: Vec<Option<[f64; 2]>> =
        s.grid.iter().map(|c| (c[2] > 0.0).then_some([c[0], c[1]])).collect();
    let colour = crate::ink::ink(ui.ctx()).low;
    arrows(tr, ui, s, s.grid_columns, s.grid_rows, &vectors, colour);
}

fn distortion_plot(tr: &Tr, ui: &mut Ui, s: &SensorReview) {
    let colour = crate::ink::ink(ui.ctx()).high;
    arrows(tr, ui, s, s.distortion_columns, s.distortion_rows, &s.distortion, colour);
}

/// The two radial profiles against the radius: the distortion of the terms (line, its own
/// scale) and the mean radial residual per ring with its standard error (marks, their scale).
fn radial_plot(tr: &Tr, ui: &mut Ui, s: &SensorReview) {
    let reach = s
        .distortion_profile
        .iter()
        .map(|p| p[0])
        .chain(s.radial.iter().map(|r| r.radius_px + r.radius_px / (2.0 * s.radial.len().max(1) as f64)))
        .fold(0.0, f64::max);
    if reach <= 0.0 {
        ui.label(tr.t("not available"));
        return;
    }
    let size = Vec2::new(ui.available_width().clamp(200.0, 480.0), 110.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
    let ink = crate::ink::ink(ui.ctx());
    let mid = rect.center().y;
    painter.hline(rect.x_range(), mid, Stroke::new(1.0, ink.frame));
    let x = |r: f64| rect.left() + (r / reach) as f32 * rect.width();
    let half = rect.height() * 0.45;
    let d_scale = s.distortion_profile.iter().map(|p| p[1].abs()).fold(0.0, f64::max);
    if d_scale > 0.0 {
        let line: Vec<egui::Pos2> = s
            .distortion_profile
            .iter()
            .map(|p| pos2(x(p[0]), mid - (p[1] / d_scale) as f32 * half))
            .collect();
        painter.add(egui::Shape::line(line, Stroke::new(1.5, ink.high)));
    }
    let r_scale = s.radial.iter().map(|r| r.mean_px.abs() + r.standard_error_px).fold(0.0, f64::max);
    if r_scale > 0.0 {
        for r in s.radial.iter().filter(|r| r.count > 0) {
            let px = x(r.radius_px);
            let y = |v: f64| mid - (v / r_scale) as f32 * half;
            painter.vline(
                px,
                egui::Rangef::new(y(r.mean_px + r.standard_error_px), y(r.mean_px - r.standard_error_px)),
                Stroke::new(1.0, ink.low),
            );
            painter.circle_filled(pos2(px, y(r.mean_px)), 3.0, ink.low);
        }
    }
    ui.label(format!(
        "{} {:.0} px · {} ±{d_scale:.2} px · {} ±{r_scale:.3} px",
        tr.t("Radius to"),
        reach,
        tr.t("distortion (line) to"),
        tr.t("radial residual (marks) to"),
    ));
}

/// A column of the camera table.
#[derive(Clone, Copy)]
struct Column {
    title: &'static str,
    sort: CameraSort,
    width: f32,
}

/// Each width has room for the sort arrow after the title.
const COLUMNS: [Column; 10] = [
    Column { title: "Image", sort: CameraSort::Image, width: 68.0 },
    Column { title: "Projections", sort: CameraSort::Projections, width: 98.0 },
    Column { title: "RMS (px)", sort: CameraSort::RmsPx, width: 86.0 },
    Column { title: "Mean (px)", sort: CameraSort::MeanPx, width: 92.0 },
    Column { title: "p95 (px)", sort: CameraSort::P95Px, width: 86.0 },
    Column { title: "Max (px)", sort: CameraSort::MaxPx, width: 86.0 },
    Column { title: "RMS (normalised)", sort: CameraSort::RmsNormalised, width: 134.0 },
    Column { title: "Max (normalised)", sort: CameraSort::MaxNormalised, width: 134.0 },
    Column { title: "Position σ", sort: CameraSort::PositionSigma, width: 92.0 },
    Column { title: "Rotation σ (°)", sort: CameraSort::RotationSigma, width: 112.0 },
];

fn cell(tr: &Tr, sort: CameraSort, r: &CameraRow) -> String {
    let e = &r.errors;
    match sort {
        CameraSort::Image => r.image.to_string(),
        CameraSort::Projections => e.count.to_string(),
        CameraSort::RmsPx => format!("{:.3}", e.rms_px),
        CameraSort::MeanPx => format!("{:.3}", e.mean_px),
        CameraSort::P95Px => format!("{:.3}", e.p95_px),
        CameraSort::MaxPx => format!("{:.3}", e.max_px),
        CameraSort::RmsNormalised => format!("{:.3}", e.rms_normalised),
        CameraSort::MaxNormalised => format!("{:.3}", e.max_normalised),
        CameraSort::PositionSigma => {
            r.position_sigma.map_or_else(|| tr.t("not available").into(), |v| format!("{v:.2e}"))
        }
        CameraSort::RotationSigma => {
            r.rotation_sigma_deg.map_or_else(|| tr.t("not available").into(), |v| format!("{v:.4}"))
        }
    }
}

fn cameras(shell: &mut Shell, ui: &mut Ui, view: &ReviewView) {
    let t = |s| shell.tr.t(s).to_string();
    ui.label(format!(
        "{} {}",
        t("Camera precision:"),
        view.covariance_datum.as_ref().map_or_else(
            || view.covariance_note.clone(),
            |d| format!("{} {d}; {}", t("datum"), view.covariance_note)
        ),
    ));
    ui.label(t("Pixels are not weighted, with the full camera model; the normalised columns are divided by the feature scale. Click a row to select its camera in the 3D view."));
    if let Some(problem) = shell.review.cameras_problem.clone() {
        ui.label(problem);
        return;
    }
    let total = shell.review.camera_total;
    ui.label(format!("{} {}", t("Cameras:"), crate::jobs::count_text(total)));
    let height = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
    egui::ScrollArea::horizontal().id_salt("pxc-review-cameras").auto_shrink(false).show(ui, |ui| {
        ui.horizontal(|ui| {
            for c in COLUMNS {
                let descending = shell.review.descending;
                let words = if descending { "sorted, highest first" } else { "sorted, lowest first" };
                let sorted = (shell.review.sort == c.sort).then(|| (descending, shell.tr.t(words)));
                let tip = shell.tr.t("Sort by this column; click again to turn the order");
                if icons::sort_caption(ui, [c.width, height], shell.tr.t(c.title), tip, sorted) {
                    shell.sort_review_cameras(c.sort);
                }
            }
        });
        ui.separator();
        let rows = shell.review.cameras.clone();
        let mut chosen = None;
        egui::ScrollArea::vertical().id_salt("pxc-review-camera-rows").auto_shrink(false).show_rows(
            ui,
            height,
            rows.len(),
            |ui, range| {
                for r in &rows[range] {
                    let selected = shell.view.selection.iter().any(|k| *k == r.image.to_string());
                    // The image cell is the row's button: it selects the camera in the 3D view.
                    let name = format!("{} {}", shell.tr.t("Select camera"), r.image);
                    let mut response = None;
                    ui.horizontal(|ui| {
                        for c in COLUMNS {
                            let text = cell(&shell.tr, c.sort, r);
                            if c.sort == CameraSort::Image {
                                let button = egui::Button::new(text).frame(false).selected(selected);
                                let b = ui.add_sized([c.width, height], button).on_hover_text(&name);
                                response = Some(b.accessible_name(&name));
                            } else {
                                ui.add_sized([c.width, height], egui::Label::new(text).truncate());
                            }
                        }
                    });
                    let Some(response) = response else { continue };
                    if response.clicked() {
                        chosen = Some(r.image);
                    }
                }
            },
        );
        if let Some(image) = chosen {
            shell.select_review_camera(image);
        }
    });
}

fn tie_points(shell: &mut Shell, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.label(w(shell, "Value:"));
        let mut chosen = None;
        for v in PointValue::ALL {
            if ui.selectable_label(shell.review.value == v, shell.tr.t(v.label())).clicked() {
                chosen = Some(v);
            }
        }
        if let Some(v) = chosen {
            shell.set_review_value(v);
        }
    });
    ui.label(shell.tr.t(shell.review.value.filter_note()));
    if let Some(problem) = shell.review.quality_problem.clone() {
        ui.label(problem);
    }
    let Some(q) = shell.review.quality.clone() else {
        ui.label(w(shell, "Reading the values…"));
        return;
    };
    ui.label(format!(
        "{} {} · {} {} · {} {}",
        q.total,
        w(shell, "tie points"),
        q.with_value,
        w(shell, "with the value"),
        q.not_available,
        w(shell, "not available"),
    ));
    if let Some(why) = &q.not_available_reason {
        ui.label(format!("{} {why}", w(shell, "Not available:")));
    }
    if q.capped > 0 {
        ui.label(format!(
            "{} {}",
            q.capped,
            w(shell, "at the cap (the point's position is not determined in one direction)")
        ));
    }
    histogram(&shell.tr, ui, &q, (&shell.review.min, &shell.review.max));
    if !q.percentiles.is_empty() {
        let unit = if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) };
        let parts: Vec<String> = q.percentiles.iter().map(|(n, v)| format!("{n} {v:.3}")).collect();
        ui.label(format!(
            "{}{unit}: {}",
            w(shell, "Percentiles (over every point, not a sample)"),
            parts.join(", ")
        ));
    }
    legend(&shell.tr, ui, &q);
    // The count a typed range keeps is asked when a field is left.
    let mut edited = false;
    ui.horizontal(|ui| {
        let caption = shell.tr.t("Show from");
        let label = ui.label(caption);
        let field = ui.add(egui::TextEdit::singleline(&mut shell.review.min).desired_width(70.0));
        edited |= name_field(field, &label, caption).lost_focus();
        let caption = shell.tr.t("to");
        let label = ui.label(caption);
        let field = ui.add(egui::TextEdit::singleline(&mut shell.review.max).desired_width(70.0));
        edited |= name_field(field, &label, shell.tr.t("Show to")).lost_focus();
    });
    if edited {
        shell.ask_review_quality();
    }
    ui.horizontal(|ui| {
        if ui.button(shell.tr.t("Colour the tie points in the 3D view")).clicked() {
            shell.colour_tie_points(true);
        }
        let plain =
            ui.add_enabled(shell.review.colouring.is_some(), egui::Button::new(shell.tr.t("Photo colours")));
        if plain.clicked() {
            shell.colour_tie_points(false);
        }
    });
    ui.label(format!(
        "{} {} {} {} ({})",
        w(shell, "Shown:"),
        q.shown,
        w(shell, "of"),
        q.total,
        w(shell, "a range changes only what the 3D view draws, never the totals; a point with no value is shown only with no range"),
    ));
}

/// The histogram bars with the typed range marked.
fn histogram(tr: &Tr, ui: &mut Ui, q: &QualityView, (from, to): (&str, &str)) {
    let (Some(low), Some(high)) = (q.low, q.high) else {
        ui.label(format!("{} {}", tr.t("Histogram:"), tr.t("not available")));
        return;
    };
    let size = Vec2::new(ui.available_width().clamp(240.0, 480.0), 90.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
    let ink = crate::ink::ink(ui.ctx());
    let max = q.bins.iter().copied().max().unwrap_or(0).max(1) as f32;
    let bar = rect.width() / q.bins.len().max(1) as f32;
    for (i, n) in q.bins.iter().enumerate() {
        let h = rect.height() * (*n as f32 / max);
        let x = rect.left() + bar * i as f32;
        painter.rect_filled(
            egui::Rect::from_min_max(pos2(x, rect.bottom() - h), pos2(x + bar.max(1.0), rect.bottom())),
            0.0,
            ink.bars,
        );
    }
    let span = high - low;
    let at = |v: f64| rect.left() + if span > 0.0 { ((v - low) / span) as f32 * rect.width() } else { 0.0 };
    for (text, colour) in [(bound(from), ink.low), (bound(to), ink.high)] {
        if let Some(v) = text.and_then(|t| t.parse::<f64>().ok()) {
            painter.vline(at(v).clamp(rect.left(), rect.right()), rect.y_range(), Stroke::new(2.0, colour));
        }
    }
    let unit = if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) };
    ui.label(format!("{} {low:.3} … {high:.3}{unit}, {} {}", tr.t("Histogram:"), q.bins.len(), tr.t("bins")));
}

/// The colour scale of the 3D view with its end values.
fn legend(tr: &Tr, ui: &mut Ui, q: &QualityView) {
    let Some([lo, hi]) = q.scale else { return };
    let size = Vec2::new(ui.available_width().clamp(240.0, 480.0), 14.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let painter = ui.painter_at(rect);
    let steps = 64;
    let w = rect.width() / steps as f32;
    for k in 0..steps {
        let [r, g, b, _] = parallaxcraft_view3d::products::ramp(k as f64 / (steps - 1) as f64);
        let x = rect.left() + w * k as f32;
        painter.rect_filled(
            egui::Rect::from_min_max(pos2(x, rect.top()), pos2(x + w + 0.5, rect.bottom())),
            0.0,
            Color32::from_rgb(r, g, b),
        );
    }
    let unit = if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) };
    ui.label(format!(
        "{} {lo:.3}{unit} … {hi:.3}{unit} ({})",
        tr.t("Colours of the 3D view:"),
        tr.t("the smallest value to the 99th percentile; a larger value takes the last colour; a point with no value is drawn plain"),
    ));
}
