//! The GUI entry of C10, the plan-view orthomosaic (app subplan §2.1 W1 steps 10 and 11, §6.5
//! "Dialogs for steps" and row "Raster view", §6.6; MVP-Cn).
//!
//! The step reads one of two surfaces (the full mesh of C8 or the decimated one of C9), which
//! is a choice of input, not a typed step parameter. So it has its own dialog, as C7 and C11
//! have: the dialog shows the surface the step reads and, when both exist, lets the user
//! choose. Its schema parameters (plans/settings.md "C10"): the pixel, as a size (`auto` or a
//! number in model units) or as the largest side in pixels (the two exclude each other, so the
//! field of the other one is disabled); a plan region (default: the whole work volume); the top
//! surface (front-facing or topmost); the hole fill (holes, gaps or off); the blend (a
//! pyramid, the default, or off); and the side the raster is seen
//! from (above the model frame, one of its other sides, or the direction of the 3D view when the
//! dialog opened, pxc-gx1b); and the colour enhancement (off by default) with its four strengths
//! (FV-09); and the ghosting filter (off by default) with its size, tolerance and voters (FV-08).
//! Each value is checked by the stage's own spec. The run is the registered
//! command `orthomosaic.make` with every value explicit (the surface is named, never left to
//! the engine's default). The product is shown in the Raster view ([`crate::raster`]).

use std::path::Path;

use egui::Ui;
use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{
    BLEND, BLEND_OFF, C10, COLOUR_ENHANCEMENT, CONTENT, ENHANCEMENT_STRENGTHS, FILL, FILLS, FRONT_FACING,
    GHOSTING_FILTER, GHOSTING_SIZE, GHOSTING_SIZES, GHOSTING_TOLERANCE, GHOSTING_VIEWS, LONG_SIDE,
    PROJECTION, PROJECTIONS, PYRAMID, REGION, SCORE, SEAM_SCALE, SEAM_SCALES, SEAM_STAY, SEAMS, TOP_SURFACE,
    TOPMOST, VIEW,
};
use parallaxcraft_pipeline::workflow::PIXEL_SIZE;

use super::{ProductUi, StageUi};
use crate::tr::Tr;

/// The entries of this stage: none; the orthomosaic has its own dialog ([`OrthoDialog`]),
/// opened by the Process menu item of the shell.
pub static ENTRIES: &[StageUi] = &[];

/// The command of the Process menu item and the label it shows.
pub const COMMAND: &str = "orthomosaic.make";
pub const LABEL: &str = "Make plan-view orthomosaic…";

/// The product kind of the step.
pub const KIND: &str = "orthomosaic";

/// The surfaces the step can read: the product kind and the word of the command.
const SURFACES: [(&str, &str); 2] = [("decimated_surface", "decimated"), ("surface", "full")];

/// How the project tree shows an orthomosaic: drawn in the Raster view, not the 3D view.
pub static PRODUCT: ProductUi = ProductUi { kind: KIND, label: "Orthomosaic", row: row_text, layer: None };

fn row_text(row: &ProductRow) -> String {
    let n = |k: &str| row.counts.get(k).map_or_else(|| "not known".to_string(), u64::to_string);
    format!(
        "Orthomosaic {} × {} px: {} observed, {} filled, {} empty",
        n("width"),
        n("height"),
        n("observed_pixels"),
        n("filled_pixels"),
        n("empty_pixels"),
    )
}

/// What the orthomosaic dialog shows and what the user chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthoDialog {
    /// The current surfaces of the block: the word of the command (`decimated`, `full`) and the
    /// product header; the decimated one first (the engine's own default).
    pub surfaces: Vec<(&'static str, String)>,
    /// The chosen surface, an index of `surfaces`.
    pub chosen: usize,
    /// The pixel size as typed: `auto` or a number in model units.
    pub pixel_size: String,
    /// The pixel is given by the largest side instead of the pixel size.
    pub by_long_side: bool,
    /// The largest side in pixels as typed.
    pub long_side: String,
    /// A region is given (else the whole work volume).
    pub use_region: bool,
    /// The region as typed: min x, min y, max x, max y in model units.
    pub region: [String; 4],
    /// The hole fill: an index of [`FILLS`].
    pub fill: usize,
    /// The blend is on (`pyramid`; else `off`).
    pub blend: bool,
    /// The seams move by image content (`content`; else `score`).
    pub seams_by_content: bool,
    /// With them: the map they move on, an index of [`SEAM_SCALES`], and how strongly a pixel
    /// stays with its best photo, as typed.
    pub seam_scale: usize,
    pub seam_stay: String,
    /// The top surface is the highest face whatever its facing (else the highest that faces up).
    pub topmost: bool,
    /// The side the raster is seen from: an index of [`PROJECTIONS`].
    pub projection: usize,
    /// The direction of the 3D view when the dialog opened, in canonical text (the projection
    /// `view`); none when the view shows no model frame.
    pub view: Option<String>,
    /// The colour enhancement is on.
    pub enhance: bool,
    /// Its strengths as typed, in the order of [`ENHANCEMENT_STRENGTHS`]: contrast, brightness,
    /// shadows, saturation.
    pub strengths: [String; 4],
    /// The ghosting filter is on.
    pub ghosting: bool,
    /// Its size: an index of [`GHOSTING_SIZES`].
    pub ghosting_size: usize,
    /// Its tolerance and voters as typed.
    pub ghosting_tolerance: String,
    pub ghosting_views: String,
}

/// The names of [`ENHANCEMENT_STRENGTHS`] in the dialog.
const STRENGTH_NAMES: [&str; 4] = [
    "Contrast (0 to 1)",
    "Brightness (auto, keep, or 0.2 to 0.8)",
    "Shadows (0 to 1)",
    "Saturation (0 to 1)",
];

/// The names of [`FILLS`] in the dialog.
const FILL_NAMES: [&str; 3] = ["holes", "gaps of the surface", "off"];

/// The names of [`PROJECTIONS`] in the dialog.
const PROJECTION_NAMES: [&str; 7] = ["Top", "Bottom", "Front", "Back", "Left", "Right", "Current view"];

/// The canonical text of a typed value by the spec of a C10 parameter.
fn checked(key: &str, text: &str) -> Result<String, String> {
    let spec = C10.param(key).ok_or_else(|| format!("the step has no parameter {key}"))?;
    spec.check(text.trim())
}

impl OrthoDialog {
    /// A dialog on the current surfaces of the products list; `view` is the rotation of the 3D
    /// view in the model frame (`w, x, y, z`), when it shows one.
    pub fn new(products: &[ProductRow], view: Option<[f64; 4]>) -> Self {
        let surfaces = SURFACES
            .iter()
            .filter_map(|(kind, word)| {
                products.iter().find(|p| p.kind == *kind && p.current).map(|p| (*word, p.header.clone()))
            })
            .collect();
        let default = |key: &str| C10.param(key).map_or("", |p| p.default).to_string();
        Self {
            surfaces,
            chosen: 0,
            pixel_size: default(PIXEL_SIZE),
            by_long_side: false,
            long_side: "4096".into(),
            use_region: false,
            region: Default::default(),
            fill: FILLS.iter().position(|f| *f == default(FILL)).unwrap_or(0),
            blend: default(BLEND) != BLEND_OFF,
            seams_by_content: default(SEAMS) == CONTENT,
            seam_scale: SEAM_SCALES.iter().position(|s| *s == default(SEAM_SCALE)).unwrap_or(0),
            seam_stay: default(SEAM_STAY),
            topmost: default(TOP_SURFACE) == TOPMOST,
            projection: PROJECTIONS.iter().position(|p| *p == default(PROJECTION)).unwrap_or(0),
            view: view.and_then(|q| checked(VIEW, &q.map(|v| v.to_string()).join(",")).ok()),
            enhance: default(COLOUR_ENHANCEMENT) == "on",
            strengths: ENHANCEMENT_STRENGTHS.map(default),
            ghosting: default(GHOSTING_FILTER) == "on",
            ghosting_size: GHOSTING_SIZES.iter().position(|s| *s == default(GHOSTING_SIZE)).unwrap_or(0),
            ghosting_tolerance: default(GHOSTING_TOLERANCE),
            ghosting_views: default(GHOSTING_VIEWS),
        }
    }

    /// The filter's size, tolerance and voters in canonical text, or why one is refused.
    pub fn ghosting_settings(&self) -> Result<[String; 3], String> {
        let size = GHOSTING_SIZES.get(self.ghosting_size).copied().unwrap_or(GHOSTING_SIZES[0]);
        Ok([
            checked(GHOSTING_SIZE, size)?,
            checked(GHOSTING_TOLERANCE, &self.ghosting_tolerance)?,
            checked(GHOSTING_VIEWS, &self.ghosting_views)?,
        ])
    }

    /// The strengths of the enhancement in canonical text, or why one is refused.
    pub fn enhancement(&self) -> Result<[String; 4], String> {
        let mut out: [String; 4] = Default::default();
        for ((o, key), text) in out.iter_mut().zip(ENHANCEMENT_STRENGTHS).zip(&self.strengths) {
            *o = checked(key, text)?;
        }
        Ok(out)
    }

    /// The word of the chosen projection.
    fn projection_word(&self) -> &'static str {
        PROJECTIONS.get(self.projection).copied().unwrap_or("top")
    }

    /// The pixel size in canonical text, or why it is refused (the stage's own spec).
    pub fn pixel(&self) -> Result<String, String> {
        checked(PIXEL_SIZE, &self.pixel_size)
    }

    /// The largest side in canonical text, or why it is refused.
    pub fn side(&self) -> Result<String, String> {
        checked(LONG_SIDE, &self.long_side)
    }

    /// The region in canonical text, or why it is refused.
    pub fn plan_region(&self) -> Result<String, String> {
        let parts: Vec<&str> = self.region.iter().map(|t| t.trim()).collect();
        checked(REGION, &parts.join(","))
    }

    /// Why the run cannot start yet, if it cannot.
    pub fn blocked(&self) -> Option<String> {
        if self.surfaces.is_empty() {
            return Some("The project has no surface yet: make one first.".into());
        }
        if self.projection_word() == "view" && self.view.is_none() {
            return Some("The 3D view shows no model frame to take the direction from.".into());
        }
        let pixel = if self.by_long_side { self.side() } else { self.pixel() };
        pixel
            .err()
            .or_else(|| self.use_region.then(|| self.plan_region().err()).flatten())
            .or_else(|| self.enhance.then(|| self.enhancement().err()).flatten())
            .or_else(|| self.ghosting.then(|| self.ghosting_settings().err()).flatten())
            .or_else(|| self.seams_by_content.then(|| checked(SEAM_STAY, &self.seam_stay).err()).flatten())
    }

    /// The command with every value explicit, or why it cannot run.
    pub fn command(&self, project: &Path, request_id: String) -> Result<Command, String> {
        if let Some(reason) = self.blocked() {
            return Err(reason);
        }
        let surface = self.surfaces.get(self.chosen).map(|(w, _)| (*w).to_string());
        let (pixel_size, long_side) = if self.by_long_side {
            (None, Some(self.side()?.parse::<u64>().map_err(|e| e.to_string())?))
        } else {
            (Some(self.pixel()?), None)
        };
        // The strengths go with the enhancement on only (the stage refuses them otherwise).
        let [contrast, brightness, shadows, saturation] =
            if self.enhance { self.enhancement()?.map(Some) } else { Default::default() };
        // The filter's settings likewise go with the filter on only.
        let [ghosting_size, ghosting_tolerance, ghosting_views] =
            if self.ghosting { self.ghosting_settings()?.map(Some) } else { Default::default() };
        Ok(Command::OrthomosaicMake {
            project: project.to_path_buf(),
            surface,
            pixel_size,
            long_side,
            region: if self.use_region { Some(self.plan_region()?) } else { None },
            fill: Some(FILLS.get(self.fill).copied().unwrap_or(FILLS[0]).to_string()),
            blend: Some(if self.blend { PYRAMID } else { BLEND_OFF }.to_string()),
            seams: Some(if self.seams_by_content { CONTENT } else { SCORE }.to_string()),
            // The two settings go with seams by content only (the stage refuses them otherwise).
            seam_scale: self
                .seams_by_content
                .then(|| SEAM_SCALES.get(self.seam_scale).copied().unwrap_or("1/4").to_string()),
            seam_stay: if self.seams_by_content { Some(checked(SEAM_STAY, &self.seam_stay)?) } else { None },
            top_surface: Some(if self.topmost { TOPMOST } else { FRONT_FACING }.to_string()),
            projection: Some(self.projection_word().to_string()),
            view: if self.projection_word() == "view" { self.view.clone() } else { None },
            colour_enhancement: Some(if self.enhance { "on" } else { "off" }.to_string()),
            enhancement_contrast: contrast,
            enhancement_brightness: brightness,
            enhancement_shadows: shadows,
            enhancement_saturation: saturation,
            ghosting_filter: Some(if self.ghosting { "on" } else { "off" }.to_string()),
            ghosting_size,
            ghosting_tolerance,
            ghosting_views,
            request_id,
        })
    }

    /// Shows the dialog body; the window's footer has Run and Cancel.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr) {
        let shown = |(word, header): &(&str, String)| {
            let name = if *word == "full" { tr.t("full surface") } else { tr.t("decimated surface") };
            format!("{name} {}", header.get(..12).unwrap_or(header))
        };
        match self.surfaces.len() {
            0 => {
                ui.colored_label(ui.visuals().error_fg_color, tr.t("The project has no surface yet."));
            }
            1 => {
                let text = self.surfaces.first().map(shown).unwrap_or_default();
                ui.label(format!("{} {text}", tr.t("Surface read:")));
            }
            _ => {
                ui.horizontal(|ui| {
                    let name = tr.t("Surface read");
                    let caption = ui.label(name);
                    let selected = self.surfaces.get(self.chosen).map(shown).unwrap_or_default();
                    let combo = egui::ComboBox::from_id_salt("pxc-ortho-surface")
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            for (i, s) in self.surfaces.iter().enumerate() {
                                ui.selectable_value(&mut self.chosen, i, shown(s));
                            }
                        });
                    crate::panes::name_field(combo.response, &caption, name);
                });
            }
        }
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.by_long_side, false, tr.t("Pixel size"));
            ui.radio_value(&mut self.by_long_side, true, tr.t("Largest side"));
        });
        let off = tr.t("Not used: the other way of giving the pixel is chosen.");
        ui.horizontal(|ui| {
            let name = tr.t("Pixel size (auto, or model units)");
            let caption = ui.label(name);
            let field = ui
                .add_enabled(!self.by_long_side, egui::TextEdit::singleline(&mut self.pixel_size))
                .on_disabled_hover_text(off);
            crate::panes::name_field(field, &caption, name);
        });
        ui.horizontal(|ui| {
            let name = tr.t("Largest side (pixels)");
            let caption = ui.label(name);
            let field = ui
                .add_enabled(self.by_long_side, egui::TextEdit::singleline(&mut self.long_side))
                .on_disabled_hover_text(off);
            crate::panes::name_field(field, &caption, name);
        });
        let pixel = if self.by_long_side { self.side() } else { self.pixel() };
        if let Err(reason) = pixel {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        ui.checkbox(&mut self.use_region, tr.t("Region of the plan (else the whole work volume)"));
        ui.add_enabled_ui(self.use_region, |ui| {
            ui.horizontal(|ui| {
                let names = ["min x", "min y", "max x", "max y"];
                for (text, name) in self.region.iter_mut().zip(names) {
                    let name = tr.t(name);
                    let caption = ui.label(name);
                    let field = ui.add(egui::TextEdit::singleline(text).desired_width(60.0));
                    crate::panes::name_field(field, &caption, name);
                }
            });
        });
        if self.use_region
            && let Err(reason) = self.plan_region()
        {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        ui.horizontal(|ui| {
            ui.label(tr.t("Top surface"));
            ui.radio_value(&mut self.topmost, false, tr.t("faces up")).on_hover_text(
                tr.t("The highest face that faces up; a ceiling seen from above is cut away."),
            );
            ui.radio_value(&mut self.topmost, true, tr.t("topmost")).on_hover_text(
                tr.t("The highest face whatever its facing, coloured from the side it faces."),
            );
        });
        ui.horizontal(|ui| {
            ui.label(tr.t("Fill holes"));
            let hints = [
                "Small enclosed holes are filled from their edges: gaps of the surface and parts \
                 that no photo sees.",
                "Only small enclosed gaps of the surface, where a photo sees the plane of their edge.",
                "No hole is filled.",
            ];
            for (i, (name, hint)) in FILL_NAMES.iter().zip(hints).enumerate() {
                ui.radio_value(&mut self.fill, i, tr.t(name)).on_hover_text(tr.t(hint));
            }
        });
        ui.horizontal(|ui| {
            let name = tr.t("Blending");
            let caption = ui.label(name);
            let words = [tr.t("Pyramid"), tr.t("Off")];
            let combo = egui::ComboBox::from_id_salt("pxc-ortho-blend")
                .selected_text(if self.blend { words[0] } else { words[1] })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.blend, true, words[0])
                        .on_hover_text(tr.t("The photos' colours mixed across the seams, fine detail kept."));
                    ui.selectable_value(&mut self.blend, false, words[1]).on_hover_text(
                        tr.t("Each pixel from one photo alone: steps of exposure show at the seams."),
                    );
                });
            crate::panes::name_field(combo.response, &caption, name);
        });
        ui.horizontal(|ui| {
            let name = tr.t("Seams");
            let caption = ui.label(name);
            let words = [tr.t("Best photo"), tr.t("By image content")];
            let combo = egui::ComboBox::from_id_salt("pxc-ortho-seams")
                .selected_text(if self.seams_by_content { words[1] } else { words[0] })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.seams_by_content, false, words[0])
                        .on_hover_text(tr.t("Each pixel from the photo that sees it best."));
                    ui.selectable_value(&mut self.seams_by_content, true, words[1]).on_hover_text(tr.t(
                        "The seams move to where the photos agree, round things that differ between them.",
                    ));
                });
            crate::panes::name_field(combo.response, &caption, name);
        });
        ui.add_enabled_ui(self.seams_by_content, |ui| {
            ui.horizontal(|ui| {
                let name = tr.t("Seam map");
                let caption = ui.label(name);
                let selected = SEAM_SCALES.get(self.seam_scale).copied().unwrap_or("1/4");
                let combo = egui::ComboBox::from_id_salt("pxc-ortho-seam-scale")
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        for (i, word) in SEAM_SCALES.iter().enumerate() {
                            ui.selectable_value(&mut self.seam_scale, i, *word);
                        }
                    });
                crate::panes::name_field(combo.response, &caption, name);
            });
            ui.horizontal(|ui| {
                let name = tr.t("Stay with the best photo (0 or more)");
                let caption = ui.label(name);
                let field = ui.add(egui::TextEdit::singleline(&mut self.seam_stay).desired_width(60.0));
                crate::panes::name_field(field, &caption, name);
            });
        });
        if self.seams_by_content
            && let Err(reason) = checked(SEAM_STAY, &self.seam_stay)
        {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        ui.horizontal(|ui| {
            let name = tr.t("Seen from");
            let caption = ui.label(name);
            let selected = tr.t(PROJECTION_NAMES.get(self.projection).copied().unwrap_or("Top"));
            let combo = egui::ComboBox::from_id_salt("pxc-ortho-projection").selected_text(selected).show_ui(
                ui,
                |ui| {
                    for (i, label) in PROJECTION_NAMES.iter().enumerate() {
                        let usable = PROJECTIONS.get(i) != Some(&"view") || self.view.is_some();
                        ui.add_enabled_ui(usable, |ui| {
                            ui.selectable_value(&mut self.projection, i, tr.t(label))
                        });
                    }
                },
            );
            crate::panes::name_field(combo.response, &caption, name);
        });
        if let Some(reason) = (self.projection_word() == "view" && self.view.is_none())
            .then(|| tr.t("The 3D view shows no model frame to take the direction from."))
        {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        ui.checkbox(
            &mut self.enhance,
            tr.t("Enhance colours (lift dark parts, use the range, stronger colours)"),
        )
        .on_hover_text(
            tr.t("Changes the look, not the content: the raster is then no source of colour measurements."),
        );
        ui.add_enabled_ui(self.enhance, |ui| {
            for (text, name) in self.strengths.iter_mut().zip(STRENGTH_NAMES) {
                ui.horizontal(|ui| {
                    let name = tr.t(name);
                    let caption = ui.label(name);
                    let field = ui.add(egui::TextEdit::singleline(text).desired_width(60.0));
                    crate::panes::name_field(field, &caption, name);
                });
            }
        });
        if self.enhance
            && let Err(reason) = self.enhancement()
        {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        ui.checkbox(&mut self.ghosting, tr.t("Ghosting filter (leave out what only some photos show)"))
            .on_hover_text(
                tr.t("A car, a person or a shadow in only some photos is left out of the seams and the \
                 blend where most of the best photos agree without it."),
            );
        ui.add_enabled_ui(self.ghosting, |ui| {
            ui.horizontal(|ui| {
                let name = tr.t("Compared at");
                let caption = ui.label(name);
                let selected = GHOSTING_SIZES.get(self.ghosting_size).copied().unwrap_or("1/4");
                let combo = egui::ComboBox::from_id_salt("pxc-ortho-ghosting-size")
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        for (i, size) in GHOSTING_SIZES.iter().enumerate() {
                            ui.selectable_value(&mut self.ghosting_size, i, *size);
                        }
                    });
                crate::panes::name_field(combo.response, &caption, name);
            });
            for (text, name) in [
                (&mut self.ghosting_tolerance, "Tolerance (0.01 to 5)"),
                (&mut self.ghosting_views, "Photos that vote (3 or more)"),
            ] {
                ui.horizontal(|ui| {
                    let name = tr.t(name);
                    let caption = ui.label(name);
                    let field = ui.add(egui::TextEdit::singleline(text).desired_width(60.0));
                    crate::panes::name_field(field, &caption, name);
                });
            }
        });
        if self.ghosting
            && let Err(reason) = self.ghosting_settings()
        {
            ui.colored_label(ui.visuals().error_fg_color, reason);
        }
        ui.label(tr.t("auto: the pixel from the photo resolution on the surface. The frame has no \
             scale, so a number is in model units, never metres. The raster is seen from the side \
             of the model frame chosen (from the top: down its up axis), or along the 3D view as it \
             was when this dialog opened; filled holes take the colours of their edges and are kept \
             apart in the fill mask."));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn product(kind: &str, header: &str, current: bool) -> ProductRow {
        ProductRow {
            header: header.into(),
            kind: kind.into(),
            scope: "component:1".into(),
            current,
            out_of_date: None,
            job: "1".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// The run names its surface and its pixel size explicitly; with both surfaces the decimated
    /// one is first (the engine's default) and the full one can be chosen; a pixel size the
    /// stage's spec refuses, or a project with no surface, sends nothing.
    #[test]
    fn the_orthomosaic_command_is_explicit() {
        let project = Path::new("/p/p");
        let products = [
            product("surface", "full-h", true),
            product("decimated_surface", "old-dec", false),
            product("decimated_surface", "dec-h", true),
        ];
        let mut d = OrthoDialog::new(&products, None);
        assert_eq!(d.surfaces, vec![("decimated", "dec-h".to_string()), ("full", "full-h".to_string())]);
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake { surface: Some(s), pixel_size: Some(p), .. })
                if s == "decimated" && p == "auto"),
            "{cmd:?}"
        );
        d.chosen = 1;
        d.pixel_size = "0".into();
        assert!(d.command(project, "r".into()).is_err(), "a pixel size of 0");
        d.pixel_size = " 0.25 ".into();
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake { surface: Some(s), pixel_size: Some(p), .. })
                if s == "full" && p.parse::<f64>().ok() == Some(0.25)),
            "{cmd:?}"
        );
        // The largest side replaces the pixel size (never both); a region is sent only when
        // chosen and valid; the fill switch is always explicit.
        d.by_long_side = true;
        d.long_side = "1".into();
        assert!(d.command(project, "r".into()).is_err(), "a largest side of 1");
        d.long_side = "2000".into();
        d.use_region = true;
        d.region = ["-1".into(), "2".into(), "-3".into(), "4".into()];
        assert!(d.command(project, "r".into()).is_err(), "a region with min x above max x");
        d.region[2] = " 3.5".into();
        d.fill = 2;
        d.topmost = true; // the default; the other value is checked below
        assert!(d.blend, "the blend is on by default");
        d.blend = false;
        assert!(!d.seams_by_content, "the seams follow the score by default");
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake { seams: Some(s), seam_scale: None, seam_stay: None, .. })
                if s == "score"),
            "{cmd:?}"
        );
        d.seams_by_content = true;
        d.seam_scale = 1;
        d.seam_stay = "0.5".into();
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake { seams: Some(s), seam_scale: Some(c), seam_stay: Some(t), .. })
                if s == "content" && c == "1/2" && t == "0.5"),
            "{cmd:?}"
        );
        d.seam_stay = "-1".into();
        assert!(d.command(project, "r".into()).is_err(), "a negative stay is refused");
        d.seams_by_content = false;
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake {
                pixel_size: None, long_side: Some(2000), region: Some(r), fill: Some(f),
                blend: Some(b), top_surface: Some(t), ..
            }) if r == "-1,2,3.5,4" && t == "topmost" && f == "off" && b == "off"),
            "{cmd:?}"
        );
        let none = OrthoDialog::new(&[product("dense_cloud", "c", true)], None);
        assert!(none.command(project, "r".into()).is_err(), "no surface");
        // The projection is always explicit; the view goes with the projection `view` only, and
        // that one needs a view.
        d.projection = PROJECTIONS.iter().position(|p| *p == "front").unwrap();
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake { projection: Some(p), view: None, .. }) if p == "front"),
            "{cmd:?}"
        );
        d.projection = PROJECTIONS.iter().position(|p| *p == "view").unwrap();
        assert!(d.command(project, "r".into()).is_err(), "no view to take");
        // The enhancement: off by default with no strengths sent; on, the strengths are checked
        // and sent.
        assert!(matches!(&cmd, Ok(Command::OrthomosaicMake {
            colour_enhancement: Some(c), enhancement_shadows: None, ..
        }) if c == "off"));
        d.projection = 0;
        d.enhance = true;
        d.strengths[2] = "1.5".into();
        assert!(d.command(project, "r".into()).is_err(), "shadows of 1.5");
        d.strengths[2] = "0.75".into();
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake {
                colour_enhancement: Some(c), enhancement_brightness: Some(b), enhancement_shadows: Some(s), ..
            }) if c == "on" && b == "auto" && s == "0.75"),
            "{cmd:?}"
        );
        // The ghosting filter: off by default with no settings sent; on, they are checked and sent.
        assert!(matches!(&cmd, Ok(Command::OrthomosaicMake {
            ghosting_filter: Some(g), ghosting_views: None, ..
        }) if g == "off"));
        d.ghosting = true;
        d.ghosting_views = "2".into();
        assert!(d.command(project, "r".into()).is_err(), "two voters");
        d.ghosting_views = "7".into();
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake {
                ghosting_filter: Some(g), ghosting_size: Some(z), ghosting_views: Some(v), ..
            }) if g == "on" && z == "1/4" && v == "7"),
            "{cmd:?}"
        );
        let mut d = OrthoDialog::new(&products, Some([-0.5, 0.5, 0.5, 0.5]));
        d.projection = PROJECTIONS.iter().position(|p| *p == "view").unwrap();
        let cmd = d.command(project, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicMake { projection: Some(p), view: Some(v), .. })
                if p == "view" && v == "0.5,-0.5,-0.5,-0.5"),
            "{cmd:?}"
        );
    }
}
