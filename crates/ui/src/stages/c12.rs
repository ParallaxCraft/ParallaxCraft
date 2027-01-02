//! The GUI entry of C12, the camera export (app subplan §2.7, §3.5, §6.5 "Dialogs for steps",
//! §6.6, §6.9; formats §7.2 row "Cameras and sparse model").
//!
//! The export writes a new folder, the output of the step and not a typed step parameter, so it
//! shares the export dialog of C13 (`c13::ExportDialog`): the schema fields of
//! `parallaxcraft_pipeline::info::C12` in the shared host, the destination folder, the replace
//! choice and the check before the run. The mode has no default; COLMAP names the images by file
//! (the default: the image root, which has no default, is then needed) or by label (the image
//! root has no effect and is disabled with its reason): the run is refused until they are given.
//! The undistorted-images mode writes the photos again as pinhole images: there the names and the
//! image root have no effect, and the settings of that mode (principal point, pixels, views,
//! image format, JPEG quality) none in the original-photos mode; each is disabled with its reason.
//! The format `xml` writes, beside cameras.json, the camera XML that the reference app imports
//! (original photos only): the COLMAP settings have no effect there and are disabled with their
//! reason. The tie points are written with the cameras unless switched off. The component is asked for only when the orientation
//! has several (the notes list them, and the run is refused until one is named); with one, the
//! field has no effect. The run is the registered command `cameras.export` with every value
//! explicit; the job runs in the Jobs pane, and its result names each file, the facts of the
//! export (frame, shift, component, COLMAP written or refused) and its warnings.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{C12, COLMAP_PARAMS, FORMAT_XML, MODE_UNDISTORTED, UNDISTORTED_PARAMS};

use super::c13::{Export, OUTPUT_KEY, REPLACE_KEY};
use super::{StageUi, Values};

/// The entries of this stage: none; the export has its own dialog (`c13::ExportDialog`), opened
/// by its menu item.
pub static ENTRIES: &[StageUi] = &[];

pub static CAMERAS: Export = Export {
    entry: &CAMERAS_ENTRY,
    sent: cameras_params,
    surfaces: |_| Vec::new(),
    check: cameras_check,
    files_note: "Original photos: the folder gets cameras.json (every image: its calibration, its \
                 pose in the model frame, or why it has none; photo paths relative to this folder) \
                 and, when every camera model maps exactly, the COLMAP model (text or binary; \
                 image names relative to the image root), or with format xml the camera XML \
                 that the reference app imports (cameras by label, no tie points). Undistorted images: every oriented \
                 photo as pinhole images with mask files, views.json (each written image to its \
                 photo) and the COLMAP model of the written images. The shift (x,y,z) is \
                 subtracted from every position.",
};

pub(crate) static CAMERAS_ENTRY: StageUi = StageUi {
    command: "cameras.export",
    label: "Export cameras…",
    stage: &C12,
    advanced: &[],
    inert: cameras_inert,
    command_of: cameras_command,
    notes: cameras_notes,
    product: None,
    input: None,
    before: &[],
};

/// The current orientation of the block, if there is one.
fn orientation(products: &[ProductRow]) -> Option<&ProductRow> {
    products.iter().find(|p| p.kind == super::c03::KIND && p.current)
}

/// The component ids of the current orientation, from its row (`1: 20 images, ...; 2: ...`).
fn components(products: &[ProductRow]) -> Vec<String> {
    let Some(list) = orientation(products).and_then(|p| p.settings.get("component_list")) else {
        return Vec::new();
    };
    list.split("; ").filter_map(|c| c.split(':').next()).map(|id| id.trim().to_string()).collect()
}

/// COLMAP names the images by label: the image root has no effect.
fn by_label(values: &Values) -> bool {
    values.get("names").is_some_and(|n| n == "label")
}

/// The undistorted-images mode.
fn undistorted(values: &Values) -> bool {
    values.get("mode").is_some_and(|m| m == MODE_UNDISTORTED)
}

/// The camera XML in place of the COLMAP model.
fn xml(values: &Values) -> bool {
    values.get("format").is_some_and(|f| f == FORMAT_XML)
}

fn cameras_inert(values: &Values) -> Vec<(&'static str, String)> {
    if xml(values) && !undistorted(values) {
        let mut v: Vec<(&'static str, String)> = COLMAP_PARAMS
            .iter()
            .map(|k| (*k, "a setting of the COLMAP model (format = colmap) only".to_string()))
            .collect();
        v.extend(
            UNDISTORTED_PARAMS
                .iter()
                .map(|k| (*k, "a setting of the undistorted-images mode only".to_string())),
        );
        return v;
    }
    if undistorted(values) {
        let why = "the undistorted-images mode names the images it writes";
        vec![("names", why.into()), ("image_root", why.into())]
    } else {
        let why = || "a setting of the undistorted-images mode only".to_string();
        let mut v: Vec<(&'static str, String)> = UNDISTORTED_PARAMS.iter().map(|k| (*k, why())).collect();
        if by_label(values) {
            v.push(("image_root", "COLMAP names the images by their labels (names = label)".into()));
        }
        v
    }
}

fn chosen_component(values: &Values) -> Option<&str> {
    values.get("component").map(String::as_str).filter(|c| !c.is_empty() && *c != "largest")
}

/// What the run will export: the component, and what the mode and the image root mean.
fn cameras_notes(values: &Values, products: &[ProductRow]) -> Vec<String> {
    let mut notes = vec![
        "Mode: original_photos links the cameras to the photos as they are (no undistortion); \
         undistorted_images writes each oriented photo again as one pinhole image, or as several \
         pinhole views when one cannot hold it (a wide fisheye)."
            .to_string(),
        "Names: file names each COLMAP image by its photo path under the image root (every photo \
         must be inside it); label names it by the image label (each label once). Camera JSON \
         paths are relative to the export folder: choose one on the same drive as the photos."
            .to_string(),
        "Tie points: on writes them with the cameras (points3D.txt, in their photo colours, \
         and the observations); off writes the COLMAP model with no point."
            .to_string(),
    ];
    let ids = components(products);
    let list = orientation(products).and_then(|p| p.settings.get("component_list"));
    match (ids.as_slice(), chosen_component(values), list) {
        ([], _, _) => {}
        ([one], _, _) => {
            notes.push(format!("Component: the orientation has one component ({one}); it is exported."))
        }
        (_, Some(c), _) => notes.push(format!("Component: {c} is exported.")),
        (_, None, Some(list)) => {
            notes.push(format!("Components: {list}. Name the component to export, else the run is refused."));
        }
        (_, None, None) => {}
    }
    notes
}

/// Refused before the run, as the engine would refuse it: no orientation, and several
/// components with none or an unknown one named.
fn cameras_check(values: &Values, products: &[ProductRow]) -> Vec<String> {
    if orientation(products).is_none() {
        return vec!["no current orientation: orient the images first".into()];
    }
    let mut reasons = Vec::new();
    if xml(values) && undistorted(values) {
        reasons.push("format = xml writes the cameras of the original photos only".into());
    }
    if !undistorted(values)
        && !xml(values)
        && !by_label(values)
        && values.get("image_root").is_none_or(String::is_empty)
    {
        reasons.push("image_root: give the folder that the COLMAP image names are relative to".into());
    }
    let ids = components(products);
    match chosen_component(values) {
        Some(c) if !ids.is_empty() && !ids.iter().any(|id| id == c) => {
            reasons.push(format!("component {c} is not in the orientation (components: {})", ids.join(", ")))
        }
        _ => {}
    }
    reasons
}

/// Every step parameter, explicit; the image root only for names by file, the component only
/// when one is named.
fn cameras_params(values: &Values) -> BTreeMap<String, String> {
    let mut params = BTreeMap::new();
    if xml(values) && !undistorted(values) {
        for key in ["mode", "shift", "format"] {
            params.extend(values.get(key).map(|v| (key.to_string(), v.clone())));
        }
        params.extend(chosen_component(values).map(|c| ("component".to_string(), c.to_string())));
        return params;
    }
    for key in ["mode", "tie_points", "shift", "colmap_encoding"] {
        params.extend(values.get(key).map(|v| (key.to_string(), v.clone())));
    }
    if undistorted(values) {
        for key in UNDISTORTED_PARAMS {
            params.extend(values.get(key).map(|v| (key.to_string(), v.clone())));
        }
    } else {
        params.extend(values.get("names").map(|v| ("names".to_string(), v.clone())));
        if !by_label(values) {
            params.extend(values.get("image_root").map(|v| ("image_root".to_string(), v.clone())));
        }
    }
    params.extend(chosen_component(values).map(|c| ("component".to_string(), c.to_string())));
    params
}

fn cameras_command(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    let params = cameras_params(values);
    Command::CamerasExport {
        project: project.to_path_buf(),
        output: values.get(OUTPUT_KEY).map(PathBuf::from).unwrap_or_default(),
        replace: values.get(REPLACE_KEY).is_some_and(|v| v == "true"),
        mode: params.get("mode").cloned(),
        names: params.get("names").cloned(),
        image_root: params.get("image_root").map(PathBuf::from),
        tie_points: params.get("tie_points").cloned(),
        shift: params.get("shift").cloned(),
        component: params.get("component").and_then(|c| c.parse().ok()),
        settings: ["colmap_encoding", "format"]
            .into_iter()
            .chain(UNDISTORTED_PARAMS)
            .filter_map(|k| params.get(k).map(|v| (k.to_string(), v.clone())))
            .collect(),
        request_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::c13::ExportDialog;

    fn orientation_row(list: &str) -> ProductRow {
        ProductRow {
            header: "ab".repeat(32),
            kind: crate::stages::c03::KIND.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "1".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: [("component_list".to_string(), list.to_string())].into(),
        }
    }

    /// The run is refused before anything is sent while the mode or the image root (no default)
    /// is missing, or with no orientation; then it
    /// sends every value explicitly.
    #[test]
    fn the_camera_export_is_refused_until_its_choices_are_given() {
        let project = Path::new("/p/p");
        let dir = std::env::temp_dir();
        let out = dir.join("pxc-c12-dialog-out-never-made");
        let products = [orientation_row("1: 20 images, 900 tie points; 2: 3 images, 40 tie points")];
        let mut d = ExportDialog::new(&CAMERAS, &products);
        d.destination = out.display().to_string();
        let blocked = d.blocked(&products);
        for want in ["mode", "image_root"] {
            assert!(blocked.iter().any(|r| r.contains(want)), "{want}: {blocked:?}");
        }
        assert!(ExportDialog::new(&CAMERAS, &[]).blocked(&[]).iter().any(|r| r.contains("orientation")));
        d.params.set("mode", "original_photos");
        d.params.set("image_root", "photos");
        assert!(d.blocked(&products).iter().any(|r| r.contains("image_root")), "a relative root");
        let root_dir = std::path::absolute("/data/photos").unwrap();
        d.params.set("image_root", root_dir.to_str().unwrap());
        d.params.set("component", "3");
        assert!(d.blocked(&products).iter().any(|r| r.contains("component 3")), "{:?}", d.blocked(&products));
        d.params.set("component", "2");
        let cmd = d.command(project, &products, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::CamerasExport { mode: Some(m), image_root: Some(root), shift: Some(s), component: Some(2), output, replace: false, .. })
                if m == "original_photos" && *root == root_dir && s == "0,0,0" && *output == out),
            "{cmd:?}"
        );
        // `largest` (the default) names none, with one component or several.
        let one = [orientation_row("1: 20 images, 900 tie points")];
        d.params.set("component", "largest");
        let cmd = d.command(project, &one, "r".into());
        assert!(matches!(&cmd, Ok(Command::CamerasExport { component: None, .. })), "{cmd:?}");
        // Names by label (pxc-nqf): the image root is disabled with its reason and not sent;
        // tie_points is sent as set.
        d.params.set("names", "label");
        d.params.set("tie_points", "off");
        assert!(cameras_inert(&d.params.values).iter().any(|(k, _)| *k == "image_root"));
        let cmd = d.command(project, &one, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::CamerasExport { names: Some(n), image_root: None, tie_points: Some(t), .. })
                if n == "label" && t == "off"),
            "{cmd:?}"
        );
        // Undistorted images (M1-08): names and the image root are disabled and not sent, the
        // settings of the mode are; in the original-photos mode those are disabled.
        assert!(cameras_inert(&d.params.values).iter().any(|(k, _)| *k == "views"));
        d.params.set("mode", "undistorted_images");
        d.params.set("views", "one_cropped");
        d.params.set("image_format", "tiff");
        let inert = cameras_inert(&d.params.values);
        assert!(inert.iter().any(|(k, _)| *k == "names") && !inert.iter().any(|(k, _)| *k == "views"));
        let cmd = d.command(project, &one, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::CamerasExport { names: None, image_root: None, settings, .. })
                if settings.get("views").is_some_and(|v| v == "one_cropped")
                    && settings.get("image_format").is_some_and(|v| v == "tiff")),
            "{cmd:?}"
        );
    }
}
