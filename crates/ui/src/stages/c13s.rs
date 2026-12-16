//! The GUI entry of the surface export of C13 (`c13s`, formats §7.2 row "Surface with vertex
//! colours"; see `c13.rs` for the dialog both exports share): the surface it reads (full or
//! decimated, chosen among the current ones), the format (PLY, OBJ, glTF, GLB), the PLY encoding
//! for PLY only, the glTF scale, required for glTF and GLB (an assumed scale, for viewing only),
//! one switch per vertex attribute (normals, colours, confidence), and the digits of a position
//! for the text formats only (OBJ, ASCII PLY). The run is the registered command
//! `surface.export`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::C13S;

use super::c13::{Export, OUTPUT_KEY, REPLACE_KEY};
use super::{StageUi, Values};

/// The entries of this stage: none; the export has its own dialog (`c13::ExportDialog`).
pub static ENTRIES: &[StageUi] = &[];

/// The value key under which the dialog gives the command the surface it reads.
pub(super) const SURFACE_KEY: &str = "surface";

pub static SURFACE: Export = Export {
    entry: &SURFACE_ENTRY,
    sent: surface_params,
    surfaces,
    check: |_, _| Vec::new(),
    files_note: "The folder gets surface.ply, surface.obj, surface.gltf with surface.bin, or \
                 surface.glb, and surface.surface.json (the frame and the transform).",
};

pub(crate) static SURFACE_ENTRY: StageUi = StageUi {
    command: "surface.export",
    label: "Export surface…",
    stage: &C13S,
    advanced: &["precision"],
    inert: surface_inert,
    command_of: surface_command,
    notes: surface_notes,
    product: None,
    input: None,
    before: &[],
};

/// The current surfaces, by the word of the command: the decimated one first (the engine's own
/// default when both exist).
fn surfaces(products: &[ProductRow]) -> Vec<&'static str> {
    [(super::c09::KIND, "decimated"), (super::c08::KIND, "full")]
        .into_iter()
        .filter(|(kind, _)| products.iter().any(|p| p.kind == *kind && p.current))
        .map(|(_, word)| word)
        .collect()
}

fn surface_inert(values: &Values) -> Vec<(&'static str, String)> {
    let format = values.get("format").map(String::as_str);
    let mut inert = Vec::new();
    if format != Some("ply") {
        inert.push(("ply_encoding", "only for the ply format".to_string()));
    }
    if !matches!(format, Some("gltf" | "glb")) {
        inert.push(("gltf_scale", "only for the gltf and glb formats".to_string()));
    }
    if !is_text(values) {
        inert.push((
            "precision",
            "only for the text formats: obj, and ply with the ascii encoding".to_string(),
        ));
    }
    inert
}

/// OBJ and ASCII PLY: the formats that write a position as text.
fn is_text(values: &Values) -> bool {
    match values.get("format").map(String::as_str) {
        Some("obj") => true,
        Some("ply") => values.get("ply_encoding").map(String::as_str) == Some("ascii"),
        _ => false,
    }
}

/// The glTF scale is not a measured scale.
fn surface_notes(values: &Values, _: &[ProductRow]) -> Vec<String> {
    let mut notes = Vec::new();
    if matches!(values.get("format").map(String::as_str), Some("gltf" | "glb")) {
        notes.push(
            "gltf_scale: required, a positive number (1 keeps the model units). The scale is \
             assumed, for viewing only."
                .into(),
        );
    }
    notes
}

fn surface_params(values: &Values) -> BTreeMap<String, String> {
    let format = values.get("format").cloned();
    let mut params = BTreeMap::new();
    match format.as_deref() {
        Some("ply") => {
            params.extend(values.get("ply_encoding").map(|v| ("ply_encoding".to_string(), v.clone())))
        }
        Some("gltf" | "glb") => {
            params.extend(
                values.get("gltf_scale").filter(|v| !v.is_empty()).map(|v| ("gltf_scale".into(), v.clone())),
            );
        }
        _ => {}
    }
    for key in ["normals", "colours", "confidence", "shift"] {
        params.extend(values.get(key).map(|v| (key.to_string(), v.clone())));
    }
    if is_text(values) {
        params.extend(values.get("precision").map(|v| ("precision".to_string(), v.clone())));
    }
    params.extend(format.map(|f| ("format".to_string(), f)));
    params
}

fn surface_command(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    let params = surface_params(values);
    Command::SurfaceExport {
        project: project.to_path_buf(),
        surface: values.get(SURFACE_KEY).cloned(),
        output: values.get(OUTPUT_KEY).map(PathBuf::from).unwrap_or_default(),
        replace: values.get(REPLACE_KEY).is_some_and(|v| v == "true"),
        format: params.get("format").cloned(),
        ply_encoding: params.get("ply_encoding").cloned(),
        gltf_scale: params.get("gltf_scale").cloned(),
        normals: params.get("normals").cloned(),
        colours: params.get("colours").cloned(),
        confidence: params.get("confidence").cloned(),
        precision: params.get("precision").cloned(),
        shift: params.get("shift").cloned(),
        request_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::c13::ExportDialog;

    fn surface(kind: &str) -> ProductRow {
        ProductRow {
            header: "ab".into(),
            kind: kind.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "1".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// The surface is named (the decimated one first), the PLY encoding goes with PLY only, and
    /// a glTF is refused until its scale is given, then sent with it.
    #[test]
    fn the_surface_export_names_its_surface_and_needs_a_gltf_scale() {
        let products = [surface(crate::stages::c08::KIND), surface(crate::stages::c09::KIND)];
        let project = Path::new("/p/p");
        let mut d = ExportDialog::new(&SURFACE, &products);
        assert_eq!(d.surfaces, ["decimated", "full"]);
        let dir = std::env::temp_dir().join("pxc-2zz-not-made");
        d.destination = dir.display().to_string();
        d.surface = 1;
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::SurfaceExport {
                surface: Some(s), format: Some(f), ply_encoding: Some(e), gltf_scale: None,
                normals: Some(n), colours: Some(c), confidence: Some(k), precision: None, shift: Some(t), ..
            }) if s == "full" && f == "ply" && e == "binary" && n == "off" && c == "on" && k == "on"
                && t == "0,0,0"),
            "{cmd:?}"
        );
        // The precision is disabled with its reason, and not sent, but for a text format.
        assert!(surface_inert(&d.params.values).iter().any(|(k, _)| *k == "precision"));
        d.params.set("ply_encoding", "ascii");
        d.params.set("precision", "4");
        d.params.set("colours", "off");
        d.params.set("shift", "1000, -2000, 5");
        assert!(surface_inert(&d.params.values).iter().all(|(k, _)| *k != "precision"));
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::SurfaceExport { colours: Some(c), precision: Some(p), shift: Some(t), .. })
                if c == "off" && p == "4" && t == "1000,-2000,5"),
            "{cmd:?}"
        );
        d.params.set("format", "glb");
        assert!(d.command(project, &products, "r".into()).is_err(), "a GLB with no scale");
        d.params.set("format", "gltf");
        assert!(d.command(project, &products, "r".into()).is_err(), "a glTF with no scale");
        d.params.set("gltf_scale", "2.5");
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::SurfaceExport {
                format: Some(f), ply_encoding: None, gltf_scale: Some(g), precision: None, ..
            }) if f == "gltf" && g == "2.5"),
            "{cmd:?}"
        );
        assert!(ExportDialog::new(&SURFACE, &[]).command(project, &[], "r".into()).is_err(), "no surface");
    }
}
