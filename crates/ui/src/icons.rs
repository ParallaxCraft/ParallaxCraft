//! The app's icons (app subplan §6.5 "Icons").
//!
//! There are two sources and one look. What is photogrammetry (the steps and their products, the
//! work volume, the views and tools of the 3D view, the panes) is our own drawn set, the files of
//! `brand/icons/svg` (`brand/icons/README.md` has the drawing rules). It is an app icon set of
//! craft-ui, registered beside the catalogue ([`register`]) and drawn on the catalogue's grid with
//! its stroke, so a row that mixes both reads as one set. What every app has (new, open, settings,
//! pin, a warning) is the catalogue's icon, which follows the icon pack of the theme.
//!
//! A drawing has two inks: its geometry in the ink of the place, and at most one part in the
//! accent colour (the measured point or the product). craft-ui gives both from the theme tokens;
//! no drawing holds a colour.
//!
//! Each icon is named once, here, by what it stands for: a command ([`of_command`]: its menu
//! item, its toolbar button and its context-menu row show it), a product kind ([`of_kind`]: its
//! node in the project tree), a pane ([`of_pane`]), a product state ([`State`]) and a mark inside
//! a pane ([`Mark`]). A new step adds its command and its kind to these tables; the tests refuse a
//! stage entry with no icon and a name that neither the set nor the catalogue has.

use craft_behavior::IconId;
use craft_theme::variant::Tone;
use craft_ui::buttons::IconButton;
use craft_ui::contract::{Props as _, Show as _, TooltipSpec};
use craft_ui::display::Icon;
use craft_ui::primitives::{AppIcons, IconSpec, register_app_icons};
use craft_ui::style::GlyphRole;
use egui::Ui;

use crate::panes::Pane;

/// The drawn set: each name with its file in `brand/icons/svg`. The names carry `pxc_`, so none
/// is a name the catalogue has (craft-ui refuses such a name).
macro_rules! drawn {
    ($($name:literal),* $(,)?) => {
        &[$((
            concat!("pxc_", $name),
            include_bytes!(concat!("../../../brand/icons/svg/", $name, ".svg")).as_slice(),
        )),*]
    };
}

/// The stroke width the drawings are made with, in units of their 24-unit grid: craft-ui draws
/// them at the icon stroke of the theme, as it draws the catalogue's.
const STROKE: f32 = 2.0;

static DRAWN: AppIcons = AppIcons::new(
    "parallaxcraft",
    Some(STROKE),
    drawn![
        "axes",
        "block",
        "current",
        "decimate",
        "dense",
        "depth",
        "export_cameras",
        "export_ortho",
        "export_points",
        "export_surface",
        "inside",
        "marker",
        "masks",
        "match",
        "measure",
        "model_frame",
        "not_current",
        "orbit",
        "orient",
        "ortho",
        "photo",
        "photo_add",
        "photos_add",
        "photos_locate",
        "pick",
        "pipeline",
        "points_confidence",
        "points_height",
        "project",
        "quality",
        "raster",
        "scale_bar",
        "section_cut",
        "section_cut_to_view",
        "sensors",
        "surface",
        "threshold",
        "view_back",
        "view_bottom",
        "view_fit",
        "view_front",
        "view_left",
        "view_right",
        "view_top",
        "volume",
        "volume_edit",
        "volume_rotate",
        "volume_set",
    ],
);

/// Registers the drawn set with craft-ui. The window does it when it is made, before the first
/// frame; a second call changes nothing.
pub fn register() {
    register_app_icons(&DRAWN);
}

/// The names of the drawn set.
pub fn drawn() -> impl Iterator<Item = &'static str> {
    DRAWN.icons.iter().map(|(name, _)| *name)
}

/// The icon named `name`, as a component takes it.
pub fn spec(name: &'static str) -> IconSpec<'static> {
    IconSpec::svg(IconId::new(name))
}

/// The project in the tree: the mark of the app.
pub const PROJECT: &str = "pxc_project";
/// The block of images in the tree.
pub const BLOCK: &str = "pxc_block";
/// A component of the orientation in the tree.
pub const COMPONENT: &str = "layers";
/// The buttons of the Raster view: the whole raster in the pane (the drawing of "Show all" in the
/// 3D view), nearer, farther.
pub const RASTER_FIT: &str = "pxc_view_fit";
pub const ZOOM_IN: &str = "zoom_in";
pub const ZOOM_OUT: &str = "zoom_out";
/// Takes a product out of the 3D view.
pub const HIDE: &str = "eye_off";
/// The sort arrow of a column caption: lowest first, highest first.
const SORTED: [&str; 2] = ["arrow_up", "arrow_down"];

/// The icon of each command, by its id: a step has the icon of its product, an export the
/// product with the arrow out, a view the box with the face it looks at. A command that is not
/// here has no icon (the navigation modes, which only the menu lists and marks).
const COMMANDS: &[(&str, &str)] = &[
    ("file.new_project", "new_file"),
    ("file.open_project", "folder_open"),
    ("file.import_masks", "pxc_masks"),
    ("process.add_photos", "pxc_photos_add"),
    ("process.add_photo_files", "pxc_photo_add"),
    ("process.locate_photos", "pxc_photos_locate"),
    ("process.use_changed_photos", "refresh"),
    ("process.run_pipeline", "pxc_pipeline"),
    ("images.ingest", "pxc_photo"),
    ("images.quality", "pxc_quality"),
    ("images.match", "pxc_match"),
    ("images.orient", "pxc_orient"),
    ("pipeline.run", "pxc_orient"),
    ("model_frame.set", "pxc_model_frame"),
    ("model_frame.orient", "pxc_model_frame"),
    ("tools.frame_from_view.front", "pxc_view_front"),
    ("tools.frame_from_view.back", "pxc_view_back"),
    ("tools.frame_from_view.right", "pxc_view_right"),
    ("tools.frame_from_view.left", "pxc_view_left"),
    ("tools.frame_from_view.top", "pxc_view_top"),
    ("tools.frame_from_view.bottom", "pxc_view_bottom"),
    ("work_volume.set", "pxc_volume_set"),
    ("depth_maps.build", "pxc_depth"),
    ("dense_cloud.make", "pxc_dense"),
    ("threshold.save", "pxc_threshold"),
    ("surface.make", "pxc_surface"),
    ("surface.decimate", "pxc_decimate"),
    ("orthomosaic.make", "pxc_ortho"),
    ("points.export", "pxc_export_points"),
    ("cameras.export", "pxc_export_cameras"),
    ("surface.export", "pxc_export_surface"),
    ("orthomosaic.export", "pxc_export_ortho"),
    ("tools.sensors", "pxc_sensors"),
    ("tools.preferences", "settings"),
    ("products.pin", "pin"),
    ("products.make_current", "pxc_current"),
    ("project.clean", "brush_cleaning"),
    ("job.pause", "pause"),
    ("job.resume", "play"),
    ("job.cancel", "square"),
    ("view.work_volume_box", "pxc_volume"),
    ("view.edit_work_volume", "pxc_volume_edit"),
    ("view.turn_model_frame", "pxc_volume_rotate"),
    ("view.points_by_colour", "palette"),
    ("view.points_by_confidence", "pxc_points_confidence"),
    ("view.points_by_height", "pxc_points_height"),
    ("view.surface_plain", "square"),
    ("view.surface_shaded", "sun"),
    ("view.surface_wire", "grid"),
    ("view.section_cut", "pxc_section_cut"),
    ("view.section_cut_to_view", "pxc_section_cut_to_view"),
    ("view.inside", "pxc_inside"),
    ("view.default_layout", "panels_top_left"),
    ("view.show_all", "pxc_view_fit"),
    ("view.front", "pxc_view_front"),
    ("view.back", "pxc_view_back"),
    ("view.right", "pxc_view_right"),
    ("view.left", "pxc_view_left"),
    ("view.top", "pxc_view_top"),
    ("view.bottom", "pxc_view_bottom"),
    ("view.show_selected", "eye"),
    ("view.add_selected", "new_layer"),
    ("help.navigation", "pxc_orbit"),
    ("help.commands", "list"),
    ("help.doctor", "monitor"),
    ("help.doctor_bundle", "bug"),
];

/// The icon of each product kind: its node in the project tree.
const KINDS: &[(&str, &str)] = &[
    ("image_list", "pxc_photo"),
    ("image_quality", "pxc_quality"),
    ("matches", "pxc_match"),
    ("orientation", "pxc_orient"),
    ("work_volume", "pxc_volume"),
    ("depth_maps", "pxc_depth"),
    ("dense_cloud", "pxc_dense"),
    ("surface", "pxc_surface"),
    ("decimated_surface", "pxc_decimate"),
    ("orthomosaic", "pxc_ortho"),
];

fn find(table: &[(&str, &'static str)], key: &str) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, icon)| *icon)
}

/// The icon of a command, by its id; `None` for a command with no icon.
pub fn of_command(id: &str) -> Option<&'static str> {
    find(COMMANDS, id)
}

/// The icon of a product kind; `None` for a kind the set does not know (its node has no icon).
pub fn of_kind(kind: &str) -> Option<&'static str> {
    find(KINDS, kind)
}

/// The icon of a pane: its row in a window menu and its cell when its dock column shows icons.
pub fn of_pane(pane: Pane) -> &'static str {
    match pane {
        Pane::ProjectTree => PROJECT,
        Pane::Properties => "adjustments",
        Pane::View3d => "pxc_axes",
        Pane::Raster => "pxc_raster",
        Pane::ImageList => "pxc_photo",
        Pane::Review => "chart_line",
        Pane::Log => "note",
        Pane::Jobs => "stopwatch",
    }
}

/// The state of a product in its block (the project tree shows it at the end of the node).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// The product the next steps read.
    Current,
    /// An older product of its kind.
    NotCurrent,
    /// Its inputs changed after it was made.
    OutOfDate,
}

impl State {
    /// The states differ by shape, not by colour alone, and the usual one is the quietest: a
    /// small point in the accent for the product in use, a small ring for an older one, and the
    /// catalogue's warning diamond, at the full size, for the one that needs a new run.
    pub fn icon(self) -> &'static str {
        match self {
            State::Current => "pxc_current",
            State::NotCurrent => "pxc_not_current",
            State::OutOfDate => "warning_diamond",
        }
    }

    /// The tone of the icon: only a state that asks for an action has one.
    pub fn tone(self) -> Tone {
        match self {
            State::Current | State::NotCurrent => Tone::Neutral,
            State::OutOfDate => Tone::Warn,
        }
    }

    /// The state in words, in English (the tree translates them).
    pub fn words(self) -> &'static str {
        match self {
            State::Current => "current",
            State::NotCurrent => "not current",
            State::OutOfDate => "out of date",
        }
    }
}

/// A mark inside a pane: what the icon before a line, a cell or a value says about it. The words
/// stand beside the icon, which is then decoration for a screen reader; [`Mark::show_named`] is
/// for a place with no words. No text of a pane has a character that stands for a picture: the
/// app's font has no geometric shapes, so such a character draws as an empty box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// An image that takes part in the steps; a file that became an image.
    Used,
    /// An image the user excluded; a file that became no image.
    SetAside,
    /// An image or a file that ingest could not use.
    NotUsable,
    /// A photo that is not at its path: it asks to be located.
    SourceMissing,
    /// An image with no thumbnail.
    NoThumbnail,
    /// A project that takes no change.
    ReadOnly,
    /// Why a value is not there.
    Info,
    /// A warning about a result.
    Warning,
    /// A strong correlation of two terms.
    Strong,
    /// A value that is not the default.
    Changed,
}

impl Mark {
    /// The rule of [`State::icon`]: a shape of its own for each, the usual one the quietest.
    pub fn icon(self) -> &'static str {
        match self {
            Mark::Used => "pxc_current",
            Mark::SetAside => "pxc_not_current",
            Mark::NotUsable => "ban",
            Mark::SourceMissing => "warning_diamond",
            Mark::NoThumbnail => "image",
            Mark::ReadOnly => "lock",
            Mark::Info => "info",
            Mark::Warning => "warning",
            Mark::Strong => "diamond",
            Mark::Changed => "pencil",
        }
    }

    /// Only a mark that asks for an action or for care has a tone.
    pub fn tone(self) -> Tone {
        match self {
            Mark::SourceMissing | Mark::Warning => Tone::Warn,
            _ => Tone::Neutral,
        }
    }

    fn face(self) -> Icon<'static> {
        Icon::new(spec(self.icon())).tone(self.tone())
    }

    /// The icon in the flow of `ui`; the caller writes the words beside it.
    pub fn show(self, ui: &mut Ui) {
        self.face().show(ui);
    }

    /// The icon with `name` as its name and its tooltip, for a mark with no words beside it.
    pub fn show_named(self, ui: &mut Ui, name: &str) {
        self.face().label(name.to_owned()).show(ui);
    }

    /// A line of text after the icon; a long text wraps beside it.
    pub fn line(self, ui: &mut Ui, text: impl Into<egui::WidgetText>) {
        ui.horizontal_top(|ui| {
            self.show(ui);
            ui.add(egui::Label::new(text).wrap());
        });
    }
}

/// An icon button inside a pane. `label` is its name and its tooltip; a button that cannot run
/// says why in its tooltip, as a menu item does. `salt` tells apart the buttons of one icon.
pub fn button(ui: &mut Ui, icon: &'static str, salt: &str, label: &str, rule: Result<(), &str>) -> bool {
    let mut tip = TooltipSpec::new(label.to_owned());
    if let Err(reason) = rule {
        tip = tip.disabled_text(format!("{label}: {reason}"));
    }
    IconButton::new(spec(icon))
        .id_salt((icon, salt))
        .label(label.to_owned())
        .tooltip(tip)
        .enabled(rule.is_ok())
        .glyphs(GlyphRole::Tool)
        .show(ui)
        .clicked()
}

/// The caption of a column the list can be sorted by: a button of `size` with `tip`. While the
/// list is in its order, `sorted` is whether it is descending and the order in words: the arrow
/// that craft-ui's tables show then stands after the caption, with the words as its name. The
/// text is egui's, as that of the captions beside it that do not sort.
pub fn sort_caption(
    ui: &mut Ui,
    size: [f32; 2],
    title: &str,
    tip: &str,
    sorted: Option<(bool, &str)>,
) -> bool {
    let text = egui::RichText::new(title).strong();
    let button = egui::Button::new(text).frame(false).selected(sorted.is_some());
    let caption = ui.add_sized(size, button).on_hover_text(tip);
    if let Some((descending, words)) = sorted {
        let font = egui::TextStyle::Button.resolve(ui.style());
        let side = font.size;
        let width = ui.painter().layout_no_wrap(title.to_owned(), font, egui::Color32::WHITE).size().x;
        let rect = caption.rect;
        let left = (rect.center().x + width / 2.0 + 2.0).min(rect.right() - side);
        let place = egui::Rect::from_min_size(
            egui::pos2(left, rect.center().y - side / 2.0),
            egui::Vec2::splat(side),
        );
        Icon::new(spec(SORTED[usize::from(descending)])).label(words.to_owned()).show_at(ui, place);
    }
    caption.clicked()
}

#[cfg(test)]
mod tests {
    use craft_ui::primitives::has_icon;

    use super::*;

    /// Every drawing of the set is a document craft-ui takes (it refuses a bad one only when the
    /// icon is first looked up, with a log line and an empty place in the window), and every icon
    /// the tables name exists, in the set or in the catalogue.
    #[test]
    fn every_named_icon_exists() {
        register();
        for name in drawn() {
            assert!(has_icon(&IconId::new(name)), "the drawing {name} is refused");
        }
        let named = COMMANDS
            .iter()
            .chain(KINDS)
            .map(|(_, icon)| *icon)
            .chain(Pane::ALL.into_iter().map(of_pane))
            .chain([State::Current, State::NotCurrent, State::OutOfDate].map(State::icon))
            .chain(MARKS.map(Mark::icon))
            .chain([PROJECT, BLOCK, COMPONENT, RASTER_FIT, ZOOM_IN, ZOOM_OUT, HIDE])
            .chain(SORTED);
        for name in named {
            assert!(has_icon(&IconId::new(name)), "no icon is named {name}");
        }
    }

    const MARKS: [Mark; 10] = [
        Mark::Used,
        Mark::SetAside,
        Mark::NotUsable,
        Mark::SourceMissing,
        Mark::NoThumbnail,
        Mark::ReadOnly,
        Mark::Info,
        Mark::Warning,
        Mark::Strong,
        Mark::Changed,
    ];

    /// Every stage entry of the build has an icon for its command and for the product it makes,
    /// and each of the two tables gives one drawing to one thing: two steps or two products with
    /// one icon cannot be told apart in a menu or in the tree. (The matching and the orientation
    /// alone share the icon of "Orient images", which runs both.)
    #[test]
    fn every_step_and_product_has_its_own_icon() {
        let entries = crate::stages::entries();
        let mut commands: Vec<(&str, &str)> = Vec::new();
        let mut kinds: Vec<(&str, &str)> = Vec::new();
        for e in &entries {
            let icon = of_command(e.command).unwrap_or_else(|| panic!("{} has no icon", e.command));
            commands.push((e.command, icon));
            if let Some(p) = e.product {
                let icon = of_kind(p.kind).unwrap_or_else(|| panic!("the kind {} has no icon", p.kind));
                kinds.push((p.kind, icon));
            }
        }
        commands.retain(|(id, _)| *id != "images.orient");
        for table in [&mut commands, &mut kinds] {
            table.sort();
            table.dedup();
            for (i, (a, icon)) in table.iter().enumerate() {
                let twin = table[i + 1..].iter().find(|(_, other)| other == icon);
                assert!(twin.is_none(), "{a} and {twin:?} share the icon {icon}");
            }
        }
    }
}
