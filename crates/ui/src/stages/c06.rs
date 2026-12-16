//! The GUI entry of C6, dense cloud (app subplan §10 row `MVP-Cn`, §6.5 "Dialogs for steps";
//! see `super`): the Process menu item "Make dense cloud", its dialog from the C6 parameter
//! schema (density, point colours, the cap on the images that check a point, partial input, component), the product row of `dense_cloud` with its usable
//! points, its limits and the settings of its cloud header, and its first view: the points in
//! the 3D view, read page by page through the engine's `cloud.points` (the shell holds no
//! project state and reads no artifact itself). A cloud over one page is read as an even sample
//! by levels (`cloud.points` with `spread`, pxc-9i48): the first page shows the whole object and
//! each level fills it in, up to the setting "points of a dense cloud in the view". The view does
//! not filter by the saved threshold: that display filter is C7's.

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{C05, C06};

use super::{ProductUi, StageUi, Values, none_inert};

/// The product kind of C6.
pub const KIND: &str = "dense_cloud";

fn command_of(project: &Path, values: &Values, products: &[ProductRow], request_id: String) -> Command {
    Command::DenseCloudMake {
        project: project.to_path_buf(),
        depth: chosen_depth(values, products),
        density: values.get("density").and_then(|v| v.parse().ok()),
        partial_input: values.get("partial_input").map(String::as_str) == Some("true"),
        colours: values.get("colours").cloned(),
        max_check_images: values.get("max_check_images").cloned(),
        component: values.get("component").and_then(|v| v.parse().ok()),
        request_id,
    }
}

/// The component of a product row, as the engine states it (the scope of every product is the
/// block).
fn component_of(p: &ProductRow) -> Option<&str> {
    p.settings.get("component").map(String::as_str)
}

/// The spacing the density gives, the partial-input rule, and the preflight: the components
/// with a current depth product, and what the run takes.
fn notes(values: &Values, products: &[ProductRow]) -> Vec<String> {
    let mut notes = Vec::new();
    let density = values.get("density").and_then(|v| v.parse::<u32>().ok());
    match density {
        Some(d) => {
            let factor = 1.0 / (f64::from(d) / 100.0).sqrt();
            let mut text =
                format!("Point spacing: the depth footprint ÷ √(density/100) = the footprint × {factor:.3}.");
            let footprint = products
                .iter()
                .find(|p| p.kind == KIND && p.current)
                .and_then(|p| p.settings.get("footprint"))
                .and_then(|f| f.parse::<f64>().ok());
            if let Some(f) = footprint {
                text.push_str(&format!(
                    " With the footprint of the current cloud ({f:.4}): about {:.4}.",
                    f * factor
                ));
            }
            notes.push(text);
        }
        None => {
            notes.push("Point spacing: not known until the density is a whole number from 1 to 400.".into())
        }
    }
    if values.get("colours").map(String::as_str) == Some("off") {
        notes.push(
            "Colours: off; no photo is read (faster), the points and their export have no colour, and the \
             view draws them by confidence. The surface takes its colours from the photos and does not change."
                .into(),
        );
    }
    if let Some(cap) = values.get("max_check_images").filter(|v| *v != "none") {
        notes.push(format!(
            "Images that check a point: at most {cap}, those with the largest sample weight; the confidence of a \
             point is then at most {cap}."
        ));
    }
    notes.push(depth_note(values, products));
    notes.push(if values.get("partial_input").map(String::as_str) == Some("true") {
        "Partial input: a partial depth product is fused, and the cloud is then partial.".into()
    } else {
        "Partial input: off; a partial depth product is refused (partial_input_not_permitted).".into()
    });
    notes
}

/// The current depth products of the block: component and header.
pub(crate) fn current_depth(products: &[ProductRow]) -> Vec<(&str, &str)> {
    products
        .iter()
        .filter(|p| p.kind == C05.output && p.current)
        .filter_map(|p| Some((component_of(p)?, p.header.as_str())))
        .collect()
}

/// The depth product that a run of a step on depth (C6, C8) names: that of the chosen
/// component. With no component chosen, none: the engine takes the one current depth product
/// and refuses when there are several.
pub(crate) fn chosen_depth(values: &Values, products: &[ProductRow]) -> Option<String> {
    let chosen = values.get("component").map(String::as_str).filter(|c| !c.is_empty())?;
    current_depth(products).into_iter().find(|(c, _)| *c == chosen).map(|(_, h)| h.to_string())
}

/// Which depth product a run of a step on depth (C6, C8) takes, from the components with a
/// current depth product and the chosen component.
pub(crate) fn depth_note(values: &Values, products: &[ProductRow]) -> String {
    let depth: Vec<&str> = current_depth(products).into_iter().map(|(c, _)| c).collect();
    let chosen = values.get("component").map(String::as_str).filter(|c| !c.is_empty());
    match (depth.as_slice(), chosen) {
        ([], _) => "Depth: no current depth product; the run ends with no_depth.".into(),
        (_, Some(c)) if !depth.contains(&c) => {
            format!(
                "Depth: component {c} has no current depth product (components with one: {}).",
                depth.join(", ")
            )
        }
        (_, Some(c)) => format!("Depth: the current depth product of component {c}."),
        ([one], None) => format!("Depth: the current depth product of component {one}."),
        (many, None) => format!(
            "Depth: components {} each have a depth product; name the component, else the run is refused.",
            many.join(", ")
        ),
    }
}

/// The row of a dense cloud: its points, the settings of its cloud header, and its limits.
fn row(p: &ProductRow) -> String {
    let mut text = format!("Dense cloud (job {})", p.job);
    let s = |key: &str| p.settings.get(key).map(String::as_str);
    let points = p.counts.get("points").map_or_else(|| "not known".to_string(), u64::to_string);
    text.push_str(&format!("\n{points} points"));
    if let (Some(spacing), Some(density)) = (s("spacing"), s("density")) {
        text.push_str(&format!(", spacing {spacing}, density {density} %"));
    }
    if let (Some(lower), Some(upper)) = (s("bounds_lower"), s("bounds_upper")) {
        text.push_str(&format!("\nBounds ({lower}) to ({upper})"));
    }
    if let (Some(samples), Some(groups)) = (s("samples"), s("groups")) {
        text.push_str(&format!(
            "\nFusion: {samples} samples, {groups} groups; rejected {} inseparable, {} unsupported, {} outside",
            s("rejected_inseparable").unwrap_or("?"),
            s("rejected_unsupported").unwrap_or("?"),
            s("rejected_outside").unwrap_or("?"),
        ));
    }
    for limit in &p.limits {
        text.push_str(&format!("\nLimit {limit}"));
    }
    text
}

pub(crate) static DENSE_CLOUD: StageUi = StageUi {
    command: "dense_cloud.make",
    label: "Make dense cloud",
    stage: &C06,
    advanced: &["partial_input"],
    inert: none_inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: KIND, label: "Dense cloud", row, layer: Some(super::view_layer) }),
    input: None,
    before: &[],
};

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[DENSE_CLOUD];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialog::Dialog;

    /// A row as the engine gives it: the scope of the block, the component in the settings.
    fn product(kind: &str, component: &str) -> ProductRow {
        ProductRow {
            header: "ab".repeat(32),
            kind: kind.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "2".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: [("component".to_string(), component.to_string())].into(),
        }
    }

    /// The dialog runs `dense_cloud.make` with every value of the C6 rules explicit, an empty
    /// component leaves the choice to the stage, and a value the rule refuses blocks the run.
    #[test]
    fn the_dense_cloud_dialog_sends_the_c6_values() {
        let mut d = Dialog::new(&DENSE_CLOUD);
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(
                cmd,
                Ok(Command::DenseCloudMake { density: Some(100), partial_input: false, component: None, .. })
            ),
            "{cmd:?}"
        );
        d.set("density", "401");
        assert!(d.command(Path::new("/p/p"), &[], "r".into()).is_err());
        d.set("density", "400");
        d.set("partial_input", "true");
        d.set("component", "2");
        d.set("component", "");
        assert!(d.errors.is_empty(), "an emptied component is the stage's choice: {:?}", d.errors);
        d.set("component", "2");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(
                cmd,
                Ok(Command::DenseCloudMake {
                    density: Some(400),
                    partial_input: true,
                    component: Some(2),
                    ..
                })
            ),
            "{cmd:?}"
        );
    }

    /// The preflight states the spacing factor (and the spacing, from the footprint of the
    /// current cloud) and which depth product the run takes.
    #[test]
    fn the_preflight_states_spacing_and_depth() {
        let mut d = Dialog::new(&DENSE_CLOUD);
        d.set("density", "400");
        let mut cloud = product(KIND, "0");
        cloud.settings.insert("footprint".into(), "0.02".into());
        let products = [product(C05.output, "0"), product(C05.output, "3"), cloud];
        let n = notes(&d.values, &products);
        assert!(n[0].contains("× 0.500") && n[0].contains("about 0.0100"), "{n:?}");
        assert!(n[1].contains("0, 3") && n[1].contains("name the component"), "{n:?}");
        d.set("component", "7");
        assert!(notes(&d.values, &products)[1].contains("component 7 has no"));
        assert!(notes(&d.values, &[])[1].contains("no_depth"));
    }
}
