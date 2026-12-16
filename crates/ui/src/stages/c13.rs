//! The GUI entries of C13, the MVP exports (app subplan §2.7, §3.5, §6.5 "Dialogs for steps",
//! §6.6, §6.9; formats §7.2 rows "Plan-view orthomosaic" and "Surface with vertex colours").
//!
//! C13 has two export steps: the raster export of an orthomosaic (here) and the surface export
//! (`c13s.rs`). Both write a new folder, which is the output of the step and not a typed step
//! parameter, so neither uses the dialog host alone, as C11 does not: each has a Process menu
//! item and an [`ExportDialog`], which holds the schema fields in the shared host
//! ([`Dialog`]: settings with no effect disabled with their reason, every value sent
//! explicitly) and adds the destination folder, the replace choice and the check before the
//! run. The run is the registered command (`orthomosaic.export`, `surface.export`); the job runs
//! in the Jobs pane, and its result names each file that the export published, with its real
//! format ([`result_lines`]): a JPEG too large is written as TIFF, and the result says so.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use egui::Ui;
use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::C13;

use super::{StageUi, Values, no_notes};
use crate::dialog::{Dialog, INPUT_KEY};
use crate::tr::Tr;

/// The entries of this stage: none; each export has its own dialog ([`ExportDialog`]), opened
/// by its Process menu item.
pub static ENTRIES: &[StageUi] = &[];

/// The value keys under which the dialog gives the command its folder and replace choice (not
/// step parameters: the host never shows them as fields).
pub(super) const OUTPUT_KEY: &str = "output";
pub(super) const REPLACE_KEY: &str = "replace";

/// One export of the package: its schema entry, the step parameters its run sends, and the
/// choice of the surface it reads (the surface export only).
#[derive(Debug)]
pub struct Export {
    pub entry: &'static StageUi,
    /// The step parameters the run sends: only the settings that have an effect (the engine
    /// refuses a setting of another format, D12.2), each explicit.
    pub sent: fn(&Values) -> BTreeMap<String, String>,
    /// The surfaces the step can read, by the word of the command, from the current products.
    pub surfaces: fn(&[ProductRow]) -> Vec<&'static str>,
    /// Why the run cannot start, from the values and the products, beyond the host's checks
    /// (C12: no orientation, or several components and none named).
    pub check: fn(&Values, &[ProductRow]) -> Vec<String>,
    /// What the folder will hold.
    pub files_note: &'static str,
}

/// The raster export: the orthomosaic it reads is the input of the host (the one current
/// orthomosaic, or the chosen one).
pub static RASTER: Export = Export {
    entry: &RASTER_ENTRY,
    sent: raster_params,
    surfaces: |_| Vec::new(),
    check: |_, _| Vec::new(),
    files_note: "The folder gets orthomosaic.png, .jpg or .tif (the image), orthomosaic.mask.png \
                 (observed, filled, empty), orthomosaic.grid.json (the frame of the pixels), and \
                 the same with .small for a smaller copy, and on request a world file \
                 (orthomosaic.pgw, .jgw or .tfw). A JPEG side is at most 65,500 px: a larger \
                 image is written as TIFF with the default TIFF settings, and the result says so.",
};

/// The settings of the `tiff` format only.
const TIFF_KEYS: [&str; 3] = ["tiff_compression", "tiff_layout", "bigtiff"];

pub(crate) static RASTER_ENTRY: StageUi = StageUi {
    command: "orthomosaic.export",
    label: "Export orthomosaic…",
    stage: &C13,
    advanced: &["copy_long_side", "tiff_layout", "bigtiff"],
    inert: raster_inert,
    command_of: raster_command,
    notes: no_notes,
    product: None,
    input: Some(super::c10::KIND),
    before: &[],
};

/// Whether the values code JPEG: the jpeg format, or a TIFF with JPEG compression.
fn jpeg_coded(values: &Values) -> bool {
    match values.get("format").map(String::as_str) {
        Some("jpeg") => true,
        Some("tiff") => values.get("tiff_compression").is_some_and(|c| c == "jpeg"),
        _ => false,
    }
}

/// The JPEG quality is a setting of JPEG coding only, the TIFF settings of TIFF only.
fn raster_inert(values: &Values) -> Vec<(&'static str, String)> {
    let format = values.get("format").map(String::as_str);
    let mut inert = Vec::new();
    if !jpeg_coded(values) {
        inert.push(("jpeg_quality", "only for the jpeg format and for tiff with jpeg compression".into()));
    }
    if format != Some("tiff") {
        inert.extend(TIFF_KEYS.map(|k| (k, "only for the tiff format".to_string())));
    }
    inert
}

fn raster_params(values: &Values) -> BTreeMap<String, String> {
    let mut params = BTreeMap::new();
    for key in ["format", "background", "world_file"] {
        params.extend(values.get(key).map(|v| (key.to_string(), v.clone())));
    }
    let format = values.get("format").map(String::as_str);
    if jpeg_coded(values) {
        params.extend(values.get("jpeg_quality").map(|v| ("jpeg_quality".to_string(), v.clone())));
    }
    if format == Some("tiff") {
        for key in TIFF_KEYS {
            params.extend(values.get(key).map(|v| (key.to_string(), v.clone())));
        }
    }
    params.extend(
        values.get("copy_long_side").filter(|v| !v.is_empty()).map(|v| ("copy_long_side".into(), v.clone())),
    );
    params
}

fn raster_command(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    let params = raster_params(values);
    let number = |key: &str| params.get(key).and_then(|v| v.parse().ok());
    Command::OrthomosaicExport {
        project: project.to_path_buf(),
        orthomosaic: values.get(INPUT_KEY).cloned(),
        output: values.get(OUTPUT_KEY).map(PathBuf::from).unwrap_or_default(),
        replace: values.get(REPLACE_KEY).is_some_and(|v| v == "true"),
        format: params.get("format").cloned(),
        jpeg_quality: number("jpeg_quality"),
        background: params.get("background").cloned(),
        copy_long_side: number("copy_long_side"),
        tiff_compression: params.get("tiff_compression").cloned(),
        tiff_layout: params.get("tiff_layout").cloned(),
        bigtiff: params.get("bigtiff").cloned(),
        world_file: params.get("world_file").cloned(),
        request_id,
    }
}

/// An open export dialog: the schema fields, the surface read (surface export), the folder.
#[derive(Clone, Debug)]
pub struct ExportDialog {
    pub export: &'static Export,
    pub params: Dialog,
    /// The surfaces the step can read (`decimated` first, the engine's own default) and the
    /// chosen one.
    pub surfaces: Vec<&'static str>,
    pub surface: usize,
    /// The destination folder as typed.
    pub destination: String,
    pub replace: bool,
}

impl ExportDialog {
    pub fn new(export: &'static Export, products: &[ProductRow]) -> Self {
        Self {
            export,
            params: Dialog::new(export.entry),
            surfaces: (export.surfaces)(products),
            surface: 0,
            destination: String::new(),
            replace: false,
        }
    }

    /// The destination as a path: an absolute folder whose parent exists, new unless Replace
    /// is chosen; or why not. The engine checks again, with every name a fallback can take.
    pub fn destination_path(&self) -> Result<PathBuf, String> {
        let text = self.destination.trim();
        if text.is_empty() {
            return Err("Name the folder the files go to.".into());
        }
        let path = Path::new(text);
        if !path.is_absolute() {
            return Err("The folder must be an absolute path.".into());
        }
        // The file system of this machine is seen only by the desktop build.
        #[cfg(not(target_arch = "wasm32"))]
        {
            if !path.parent().is_some_and(Path::is_dir) {
                return Err("The folder that holds it does not exist.".into());
            }
            if path.exists() && !self.replace {
                return Err("The folder exists: choose another, or Replace.".into());
            }
        }
        Ok(path.to_path_buf())
    }

    /// Why the run cannot start now: the host's reasons (a refused value, no orthomosaic), no
    /// surface, the folder, and the rules between the parameters, checked by the stage's own
    /// schema as the engine checks them.
    pub fn blocked(&self, products: &[ProductRow]) -> Vec<String> {
        let mut reasons = self.params.blocked(products);
        if self.export.entry.stage.id == "c13s" && self.surfaces.is_empty() {
            reasons.push("no current surface: make one first".into());
        }
        reasons.extend((self.export.check)(&self.params.values, products));
        if reasons.is_empty()
            && let Err(reason) =
                self.export.entry.stage.checked_params((self.export.sent)(&self.params.values))
        {
            reasons.push(reason);
        }
        if let Err(reason) = self.destination_path() {
            reasons.push(reason);
        }
        reasons
    }

    /// The command with every value explicit (the input named, never left to the engine), or
    /// the reasons it cannot run.
    pub fn command(
        &self,
        project: &Path,
        products: &[ProductRow],
        request_id: String,
    ) -> Result<Command, Vec<String>> {
        let blocked = self.blocked(products);
        if !blocked.is_empty() {
            return Err(blocked);
        }
        let mut params = self.params.clone();
        params.values.insert(OUTPUT_KEY.into(), self.destination.trim().into());
        params.values.insert(REPLACE_KEY.into(), self.replace.to_string());
        if let Some(surface) = self.surfaces.get(self.surface) {
            params.values.insert(super::c13s::SURFACE_KEY.into(), (*surface).into());
        }
        params.command(project, products, request_id)
    }

    /// The asked format, for the result's note on a fallback.
    pub fn format(&self) -> Option<String> {
        self.params.values.get("format").cloned()
    }

    /// Shows the dialog body; the window's footer has Export and Cancel.
    pub fn show(&mut self, ui: &mut Ui, tr: &Tr, products: &[ProductRow]) {
        if !self.surfaces.is_empty() {
            ui.horizontal(|ui| {
                let name = tr.t("Surface");
                let caption = ui.label(name);
                let shown = self.surfaces.get(self.surface).copied().unwrap_or_default();
                let combo = egui::ComboBox::from_id_salt("pxc-export-surface")
                    .selected_text(tr.t(shown))
                    .show_ui(ui, |ui| {
                        for (i, s) in self.surfaces.iter().enumerate() {
                            ui.selectable_value(&mut self.surface, i, tr.t(s));
                        }
                    });
                crate::panes::name_field(combo.response, &caption, name);
            });
        }
        self.params.show(ui, tr, products);
        let name = tr.t("Folder for the files (absolute path, new)");
        ui.label(name);
        // The folder's first name is the product's (`orthomosaic`, `surface`).
        let suggested = self.export.entry.command.split('.').next().unwrap_or("export");
        let title = self.export.entry.label.trim_end_matches('…');
        let request = crate::paths::export_request(tr.t(title), suggested);
        crate::paths::path_field(ui, name, &mut self.destination, request);
        ui.checkbox(&mut self.replace, tr.t("Replace the folder if it exists"));
        if let Err(reason) = self.destination_path()
            && !self.destination.trim().is_empty()
        {
            ui.colored_label(ui.visuals().error_fg_color, tr.t(&reason));
        }
        ui.label(tr.t(self.export.files_note));
    }
}

/// The lines of an export's result: each published file with its real format, and a note when
/// the format is not the one asked (a JPEG too large, written as TIFF).
pub fn result_lines(asked: Option<&str>, files: &[String]) -> Vec<String> {
    let mut lines: Vec<String> = files.iter().map(|f| format!("{f} ({})", file_format(f))).collect();
    let image = |ext: &str| files.iter().any(|f| f.ends_with(ext) && !f.ends_with(&format!(".mask{ext}")));
    if asked == Some("jpeg") && image(".tif") && !image(".jpg") {
        lines.push("Written as TIFF, not JPEG: a side is larger than the 65,500 px of JPEG.".into());
    }
    lines
}

/// The format of a published file, from its name.
fn file_format(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    let ext = lower.rsplit('.').next().unwrap_or("");
    match ext {
        "png" if lower.ends_with(".mask.png") => "PNG mask",
        "png" => "PNG",
        "jpg" | "jpeg" => "JPEG",
        "tif" | "tiff" => "TIFF",
        "json" if lower.ends_with("cameras.json") => "camera JSON",
        "json" => "JSON side file",
        "txt" if ["cameras.txt", "images.txt", "points3d.txt"].iter().any(|n| lower.ends_with(n)) => {
            "COLMAP text"
        }
        "txt" => "text",
        "ply" => "PLY",
        "obj" => "OBJ",
        "mtl" => "OBJ material",
        "gltf" => "glTF",
        "glb" => "GLB",
        "bin" => "glTF buffer",
        "pgw" | "jgw" | "tfw" => "world file",
        _ => "file",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ortho(header: &str) -> ProductRow {
        ProductRow {
            header: header.into(),
            kind: super::super::c10::KIND.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "1".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// The run names its orthomosaic and folder and sends only the settings that have an
    /// effect: the JPEG quality only with JPEG, the copy only when asked; a copy side of 0 and
    /// a relative folder are refused before anything is sent, as the engine would refuse them.
    #[test]
    fn the_raster_export_sends_only_what_has_an_effect() {
        let products = [ortho("ab")];
        let project = Path::new("/p/p");
        let mut d = ExportDialog::new(&RASTER, &products);
        d.destination = "out".into();
        assert!(d.command(project, &products, "r".into()).is_err(), "a relative folder");
        d.destination = "/nonexistent-pxc-parent/out".into();
        assert!(d.command(project, &products, "r".into()).is_err(), "a parent that does not exist");
        let dir = std::env::temp_dir().join("pxc-2zz-not-made");
        d.destination = dir.display().to_string();
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicExport {
                orthomosaic: Some(o), format: Some(f), jpeg_quality: None, copy_long_side: None,
                background: Some(b), replace: false, output, ..
            }) if o == "ab" && f == "png" && b == "black" && *output == dir),
            "{cmd:?}"
        );
        d.params.set("copy_long_side", "0");
        assert!(d.command(project, &products, "r".into()).is_err(), "a copy side of 0");
        d.params.set("copy_long_side", "512");
        d.params.set("format", "jpeg");
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicExport {
                format: Some(f), jpeg_quality: Some(90), copy_long_side: Some(512),
                tiff_compression: None, tiff_layout: None, bigtiff: None, world_file: Some(w), ..
            }) if f == "jpeg" && w == "off"),
            "{cmd:?}"
        );
        // The TIFF settings are disabled with their reason, and sent, only with TIFF.
        assert!(raster_inert(&d.params.values).iter().any(|(k, r)| *k == "bigtiff" && r.contains("tiff")));
        d.params.set("format", "tiff");
        d.params.set("tiff_compression", "deflate");
        d.params.set("tiff_layout", "strips");
        d.params.set("world_file", "on");
        assert!(raster_inert(&d.params.values).iter().all(|(k, _)| !TIFF_KEYS.contains(k)));
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::OrthomosaicExport {
                jpeg_quality: None, tiff_compression: Some(c), tiff_layout: Some(l), bigtiff: Some(b),
                world_file: Some(w), ..
            }) if c == "deflate" && l == "strips" && b == "auto" && w == "on"),
            "{cmd:?}"
        );
        assert!(ExportDialog::new(&RASTER, &[]).command(project, &[], "r".into()).is_err(), "no orthomosaic");
    }

    /// A JPEG asked for and a TIFF written: the result names the real file and says why.
    #[test]
    fn a_jpeg_fallback_shows_as_tiff_with_its_reason() {
        let files =
            ["/o/orthomosaic.grid.json", "/o/orthomosaic.mask.png", "/o/orthomosaic.tif"].map(String::from);
        let lines = result_lines(Some("jpeg"), &files);
        assert_eq!(lines[2], "/o/orthomosaic.tif (TIFF)");
        assert!(lines.get(3).is_some_and(|l| l.contains("not JPEG")), "{lines:?}");
        assert_eq!(result_lines(Some("tiff"), &files).len(), 3, "TIFF asked: no note");
    }
}
