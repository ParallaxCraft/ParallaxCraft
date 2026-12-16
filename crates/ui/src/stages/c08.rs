//! The GUI entry of C8, surface (app subplan §10 row `MVP-Cn`, §6.5 "Dialogs for steps"; see
//! `super`): the Process menu item "Make surface", its dialog from the C8 parameter schema
//! (threshold, partial input, vertex colours, method, detail tolerance, component; the surface
//! type with the cell rule and the cell size of a height field, for vertical aerial blocks, whose
//! settings of the surface of any shape are greyed and back) with the size and filter of the depth
//! product the run reads (set in the depth step, shown here), the product row of `surface` with its usable faces and
//! vertices, voxel size, threshold, topology summary and colour coverage, and its first view: the
//! coloured surface in the 3D view, read page by page through the engine's `surface.mesh`.
//!
//! A vertex with no valid colour sample is drawn in [`NOT_OBSERVED`], a colour the row names,
//! never in a colour that could pass for a measured one (dense §5.13 "Vertex colours").

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{ANY_SURFACE_ONLY, C06, C08, CELL_RULE, CELL_SIZE, height_field};

use super::c06::{chosen_depth, current_depth, depth_note};
use super::{ProductUi, StageUi, Values};

/// The product kind of C8.
pub const KIND: &str = "surface";

/// The current dense cloud of the chosen component: what a height field reads. With no component
/// chosen, none: the engine takes the one current dense cloud and refuses when there are several.
fn chosen_cloud(values: &Values, products: &[ProductRow]) -> Option<String> {
    let chosen = values.get("component").map(String::as_str).filter(|c| !c.is_empty())?;
    products
        .iter()
        .filter(|p| p.kind == C06.output && p.current)
        .find(|p| p.settings.get("component").map(String::as_str) == Some(chosen))
        .map(|p| p.header.clone())
}

fn command_of(project: &Path, values: &Values, products: &[ProductRow], request_id: String) -> Command {
    let hf = height_field(values);
    // The settings of the other surface type are inert: not sent.
    let any = |key: &str| values.get(key).cloned().filter(|_| !hf);
    let field = |key: &str| values.get(key).cloned().filter(|_| hf);
    Command::SurfaceMake {
        project: project.to_path_buf(),
        depth: if hf { None } else { chosen_depth(values, products) },
        cloud: if hf { chosen_cloud(values, products) } else { None },
        surface_type: values.get("surface_type").cloned(),
        cell_rule: field(CELL_RULE),
        cell_size: field(CELL_SIZE),
        // "auto": the saved threshold (the engine's default when none is sent).
        threshold: values.get("threshold").and_then(|v| v.parse().ok()),
        partial_input: values.get("partial_input").map(String::as_str) == Some("true"),
        colours: values.get("colours").cloned(),
        method: any("method"),
        detail_tolerance: any("detail_tolerance"),
        specks: any("specks"),
        component: values.get("component").and_then(|v| v.parse().ok()),
        request_id,
    }
}

/// The settings of the other surface type do nothing: the method, the detail and the specks of
/// the surface of any shape with a height field, the cell rule and size without one.
fn inert(values: &Values) -> Vec<(&'static str, String)> {
    if height_field(values) {
        ANY_SURFACE_ONLY.iter().map(|k| (*k, "not for the height field".to_string())).collect()
    } else {
        [CELL_RULE, CELL_SIZE].map(|k| (k, "only for the height field".to_string())).into()
    }
}

/// The size and filter of the depth product the run reads: that of the chosen component, else
/// the one current depth product. The mesh step makes no depth maps of its own: these are set in
/// the depth step.
fn depth_settings_note(values: &Values, products: &[ProductRow]) -> Option<String> {
    let current = current_depth(products);
    let header = match chosen_depth(values, products) {
        Some(h) => h,
        None if current.len() == 1 && values.get("component").is_none_or(|c| c.is_empty()) => {
            current[0].1.to_string()
        }
        None => return None,
    };
    let row = products.iter().find(|p| p.header == header)?;
    let (size, filter) = (row.settings.get("size")?, row.settings.get("filter")?);
    Some(format!(
        "Depth maps of that product: size {size}, filter {filter} (set in the depth step; the mesh step reads them as they are)."
    ))
}

/// A height field: what it is for, what it reads, its cell rule and size.
fn height_field_notes(values: &Values) -> Vec<String> {
    let mut notes = vec![
        "Surface type: height field, for vertical aerial (nadir) blocks and terrain: one height per \
         cell of a plan grid along the model frame's up axis, from the dense cloud. Not for objects, \
         facades or caves, and not a terrain model (that needs ground classes)."
            .to_string(),
        match values.get("threshold").map(String::as_str) {
            Some("auto") | None => {
                "Threshold: auto, the saved confidence threshold: a point below it is never a cell height."
                    .into()
            }
            Some(t) => format!("Threshold: {t} for this run: a point below it is never a cell height."),
        },
        if values.get(CELL_RULE).map(String::as_str) == Some("highest") {
            "Cell rule: highest, the highest point of each cell (roofs and canopy).".into()
        } else {
            "Cell rule: robust, the middle point of each cell by height (never a mean of two layers).".into()
        },
        match values.get(CELL_SIZE).map(String::as_str) {
            Some("auto") | None => "Cell size: auto, the spacing of the dense cloud.".into(),
            Some(c) => format!("Cell size: {c} model units."),
        },
        "Cells with no point stay open (no gap filling); an edge with a step of more than 4 cells \
         stays open, so a roof is not joined to the ground. The support of each vertex is carried \
         from the cloud."
            .into(),
    ];
    if values.get("partial_input").map(String::as_str) == Some("true") {
        notes.push("Partial input: a partial dense cloud is used, and the surface is then partial.".into());
    }
    notes
}

/// What the threshold does, which depth product the run takes and its size and filter, the
/// partial-input rule, and the vertex colours.
fn notes(values: &Values, products: &[ProductRow]) -> Vec<String> {
    if height_field(values) {
        return height_field_notes(values);
    }
    let octree = values.get("method").map(String::as_str) == Some("d");
    let threshold = match values.get("threshold").map(String::as_str) {
        Some("auto") | None if octree => "Threshold: auto, 1 for method d (a part is kept where one \
             depth map saw it near the surface)."
            .to_string(),
        Some("auto") | None => {
            "Threshold: auto, the saved confidence threshold (3 when none is saved).".to_string()
        }
        Some(t) => format!("Threshold: {t} for this run; the saved confidence threshold is not changed."),
    };
    let mut notes = vec![
        threshold,
        "A change of the threshold or the detail tolerance alone selects again from the stored \
         candidates of the current surface (selection, topology, detail and colours only)."
            .to_string(),
        depth_note(values, products),
    ];
    notes.extend(depth_settings_note(values, products));
    notes.push(if values.get("partial_input").map(String::as_str) == Some("true") {
        "Partial input: a partial depth product is used, and the surface is then partial.".into()
    } else {
        "Partial input: off; a partial depth product is refused (partial_input_not_permitted).".into()
    });
    notes.push(if values.get("method").map(String::as_str) == Some("d") {
        "Method d: the depth maps are fused on an adaptive octree with free space and a smoothing \
         regulariser; the surface is closed where the photos saw it, and the threshold counts the \
         maps that saw each part near the surface."
            .into()
    } else {
        "Method a: signed distance on a regular voxel grid; a part is kept where enough photos \
         support it, and parts no photo saw stay open."
            .into()
    });
    notes.push(match values.get("detail_tolerance").map(String::as_str) {
        Some("none") => "Detail: every face of the extracted surface is kept.".into(),
        Some(t) => format!(
            "Detail: faces are joined where the surface stays within {t} of the local sample size (RMS) \
             of the extracted one; smaller keeps more faces, none keeps all."
        ),
        None => "Detail: the default tolerance.".into(),
    });
    if values.get("method").map(String::as_str) != Some("a") {
        notes.push(if values.get("specks").map(String::as_str) == Some("off") {
            "Specks: off; the small pockets of the solved field stay as solved (more small parts).".into()
        } else {
            "Specks: on; method d joins the small pockets of its solved field to the larger \
             component beside them (fewer small parts)."
                .into()
        });
    }
    notes.push(
        "Surface type: any shape, from the depth maps; height field is for vertical aerial blocks.".into(),
    );
    if values.get("colours").map(String::as_str) == Some("off") {
        notes.push(
            "Vertex colours: off; the surface has no colours (the view shows it in the not-observed \
             colour, a surface export writes no colour, the orthomosaic still colours from the photos)."
                .into(),
        );
    }
    notes
}

/// The row of a surface: its faces and vertices, the settings of its surface header, and its
/// limits.
fn row(p: &ProductRow) -> String {
    let mut text = format!("Surface (job {})", p.job);
    let s = |key: &str| p.settings.get(key).map(String::as_str);
    let count = |key: &str| p.counts.get(key).map_or_else(|| "not known".to_string(), u64::to_string);
    text.push_str(&format!("\n{} faces, {} vertices", count("faces"), count("vertices")));
    let height_field = s("surface_type") == Some("height_field");
    if let (Some(resolution), Some(threshold)) = (s("resolution"), s("threshold")) {
        let unit = s("unit").unwrap_or("");
        let size = if height_field { "cell" } else { "voxel" };
        text.push_str(&format!(", {size} {resolution} {unit}, threshold {threshold}"));
    }
    if height_field {
        text.push_str(&format!(
            "\nHeight field, cell rule {}: not a terrain model; {} cells with no data in {} regions; support carried from the cloud",
            s("cell_rule").unwrap_or("?"),
            s("empty_cells").unwrap_or("?"),
            s("empty_regions").unwrap_or("?"),
        ));
    }
    match s("detail_tolerance") {
        Some("none") => text.push_str("\nDetail: every extracted face"),
        Some(t) => text.push_str(&format!(
            "\nDetail: reduced within {t} of the local sample size; the support is carried, not measured again"
        )),
        None => {}
    }
    if let Some(parts) = s("parts") {
        text.push_str(&format!(
            "\nTopology: {parts} parts, {} boundary edges, {} fan vertices; {} patches rejected",
            s("boundary_edges").unwrap_or("?"),
            s("fan_vertices").unwrap_or("?"),
            s("rejected_patches").unwrap_or("?"),
        ));
    }
    match (s("observed"), s("not_observed")) {
        (Some(o), Some(n)) => {
            text.push_str(&format!("\nColour: {o} vertices observed, {n} not observed (shown magenta)"));
        }
        _ => text.push_str("\nColour: none, made with the vertex colours off (shown magenta)"),
    }
    for limit in &p.limits {
        text.push_str(&format!("\nLimit {limit}"));
    }
    text
}

pub(crate) static SURFACE: StageUi = StageUi {
    command: "surface.make",
    label: "Make surface",
    stage: &C08,
    advanced: &["partial_input"],
    inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: KIND, label: "Surface", row, layer: Some(super::view_layer) }),
    input: None,
    before: &[],
};

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[SURFACE];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialog::Dialog;
    use parallaxcraft_pipeline::info::C05;

    fn depth(component: &str, header: &str) -> ProductRow {
        ProductRow {
            header: header.into(),
            kind: C05.output.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "2".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: [("component".to_string(), component.to_string())].into(),
        }
    }

    /// The dialog runs `surface.make` with the C8 values: "auto" sends no threshold (the saved
    /// one), a number overrides it for the run, a value out of 1 to 255 blocks the run, and a
    /// chosen component names its depth product (the engine refuses several unnamed) and shows
    /// its size and filter; the vertex colours are sent as chosen.
    #[test]
    fn the_surface_dialog_sends_the_c8_values_and_names_the_depth() {
        let mut bb = depth("3", "bb");
        bb.settings.insert("size".into(), "1/4".into());
        bb.settings.insert("filter".into(), "balanced".into());
        let products = [depth("0", "aa"), bb];
        let mut d = Dialog::new(&SURFACE);
        let cmd = d.command(Path::new("/p/p"), &products, "r".into());
        assert!(
            matches!(
                &cmd,
                Ok(Command::SurfaceMake {
                    threshold: None,
                    partial_input: false,
                    component: None,
                    depth: None,
                    ..
                })
            ),
            "{cmd:?}"
        );
        assert!(notes(&d.values, &products)[2].contains("name the component"));
        assert!(!notes(&d.values, &products).iter().any(|n| n.contains("Depth maps of that product")));
        d.set("threshold", "0");
        assert!(d.command(Path::new("/p/p"), &products, "r".into()).is_err());
        d.set("threshold", "7");
        d.set("partial_input", "true");
        d.set("component", "3");
        d.set("colours", "off");
        d.set("detail_tolerance", "none");
        let cmd = d.command(Path::new("/p/p"), &products, "r".into());
        assert!(
            matches!(
                &cmd,
                Ok(Command::SurfaceMake {
                    threshold: Some(7),
                    partial_input: true,
                    colours: Some(c),
                    detail_tolerance: Some(t),
                    component: Some(3),
                    depth: Some(h),
                    ..
                }) if h == "bb" && c == "off" && t == "none"
            ),
            "{cmd:?}"
        );
        let shown = notes(&d.values, &products);
        assert!(shown.iter().any(|n| n.contains("size 1/4, filter balanced")), "{shown:?}");
        assert!(shown.iter().any(|n| n.starts_with("Vertex colours: off")), "{shown:?}");

        // A height field greys the settings of the surface of any shape and sends none of them;
        // it names the dense cloud of the chosen component, not its depth product.
        assert_eq!(d.inert().iter().map(|i| i.0).collect::<Vec<_>>(), [CELL_RULE, CELL_SIZE]);
        let mut cloud = depth("3", "cloud-3");
        cloud.kind = C06.output.into();
        let products = [products[0].clone(), products[1].clone(), cloud];
        d.set("surface_type", "height_field");
        d.set("cell_rule", "highest");
        assert_eq!(d.inert().iter().map(|i| i.0).collect::<Vec<_>>(), ANY_SURFACE_ONLY);
        let cmd = d.command(Path::new("/p/p"), &products, "r".into());
        assert!(
            matches!(
                &cmd,
                Ok(Command::SurfaceMake {
                    depth: None,
                    cloud: Some(c),
                    surface_type: Some(t),
                    cell_rule: Some(r),
                    method: None,
                    detail_tolerance: None,
                    specks: None,
                    ..
                }) if c == "cloud-3" && t == "height_field" && r == "highest"
            ),
            "{cmd:?}"
        );
        assert!(notes(&d.values, &products)[0].contains("not a terrain model"));
    }
}
