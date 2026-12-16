//! The GUI entry of C5, depth maps (app subplan §2.1 step 10, §6.5; see `super`): the Process
//! menu item "Compute depth maps", enabled when the current orientation has a model frame
//! ([`block_inputs`]), its dialog from the C5 parameter schema (size, filter, neighbours, method) with
//! the preflight, and the product row of `depth_maps` with its maps, valid samples, settings and
//! limits (the engine names the images with no map and why). A run with no supported pixel ends
//! with `no_valid_solution` and `no_depth`, which the Jobs and Log panes show like every
//! result. A depth map is a picture of one photo and there is no Image view yet, so the product
//! has no layer.

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_commands::enabled::{BlockInputs, MODEL_FRAME_SETTING};
use parallaxcraft_pipeline::info::{C03, C05};

use super::{ProductUi, StageUi, Values, none_inert};

/// The current orientation of the block, as the engine listed it.
fn orientation(products: &[ProductRow]) -> Option<&ProductRow> {
    products.iter().find(|p| p.kind == C03.output && p.current && p.scope == "block")
}

/// What the block holds of the inputs of the depth step: the enabled rule reads it.
pub(crate) fn block_inputs(products: &[ProductRow]) -> BlockInputs {
    let orientation = orientation(products);
    BlockInputs {
        orientation: orientation.is_some(),
        model_frame: orientation.is_some_and(|p| p.settings.contains_key(MODEL_FRAME_SETTING)),
    }
}

fn command_of(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    Command::DepthMapsBuild {
        project: project.to_path_buf(),
        size: values.get("size").cloned(),
        filter: values.get("filter").cloned(),
        neighbours: values.get("neighbours").and_then(|v| v.parse().ok()),
        method: values.get("method").cloned(),
        passes: values.get("passes").and_then(|v| v.parse().ok()),
        variant: values.get("variant").cloned(),
        masks: values.get("masks").cloned(),
        expected_revision: None,
        request_id,
    }
}

/// The preflight (which component the run takes, and where depth maps are computed), then what
/// the settings mean.
fn notes(_: &Values, products: &[ProductRow]) -> Vec<String> {
    let input = match orientation(products).map(|p| p.settings.get(MODEL_FRAME_SETTING)) {
        Some(Some(component)) => format!(
            "Maps: the images of component {component}, which has the model frame, inside its work volume."
        ),
        Some(None) => "Model frame: the current orientation has none; the run is refused.".into(),
        None => "Orientation: no current orientation; the run is refused.".into(),
    };
    vec![
        input,
        // App subplan §2.10: the preflight warns that depth maps on the CPU are much slower. C5
        // has GPU kernels (plans/speed.md §S4); the dialog does not know the device of the run,
        // so the warning names the case it applies to.
        "Depth maps are computed on the GPU when the run has a usable one (the GPU setting, \
         automatic by default). Without one they run on the CPU: much slower, and the longest \
         step of most projects."
            .into(),
        "Size: the side of a depth map as a fraction of the photo side; a smaller size is much faster and \
         gives less detail."
            .into(),
        "Filter: isolated patches of depth are removed, smaller than 10 samples (keep detail, the default), \
         40 (balanced) or 160 (remove more); \"off\" removes none."
            .into(),
        "Neighbours: the most images that each depth map is compared with.".into(),
        "Method: \"sweep\" tests every depth of each pixel; \"propagation\" tests a few, spread from \
         the pixels around it, is faster and the default."
            .into(),
        "Variant: \"a\" estimates each depth map once; \"a_b\" estimates it a second time, also \
         checking each depth against the neighbours' maps: fewer wrong depths, about twice the time \
         (needs the propagation)."
            .into(),
        "Masks: with \"on\" (the default) the imported masks and image circles act: a masked pixel \
         gets no depth and gives no support; \"off\" ignores them."
            .into(),
    ]
}

/// The row of a product `depth_maps`: its component, counts and settings, then its limits.
fn row(p: &ProductRow) -> String {
    let mut text = format!("Depth maps (job {})", p.job);
    // The scope of every published product is "block": the component is a setting of the row,
    // when the engine gives it.
    if let Some(component) = p.settings.get("component") {
        text.push_str(&format!(", component {component}"));
    }
    let counts: Vec<String> =
        [("maps", "maps"), ("valid_samples", "valid samples"), ("excluded_images", "images excluded")]
            .iter()
            .filter_map(|(key, words)| p.counts.get(*key).map(|n| format!("{n} {words}")))
            .collect();
    if !counts.is_empty() {
        text.push_str(&format!("\n{}", counts.join(", ")));
    }
    let settings: Vec<String> = ["size", "filter", "neighbours", "method", "passes", "variant", "masks"]
        .iter()
        .filter_map(|key| p.settings.get(*key).map(|v| format!("{key} {}", v.replace('_', " "))))
        .collect();
    if !settings.is_empty() {
        text.push_str(&format!("\n{}", settings.join(", ")));
    }
    for limit in &p.limits {
        text.push_str(&format!("\nLimit {limit}"));
    }
    text
}

pub(crate) static DEPTH_MAPS: StageUi = StageUi {
    command: "depth_maps.build",
    label: "Compute depth maps",
    stage: &C05,
    advanced: &["neighbours", "method", "passes", "variant", "masks"],
    inert: none_inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: "depth_maps", label: "Depth maps", row, layer: None }),
    input: None,
    before: &[],
};

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[DEPTH_MAPS];

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::enabled::{EnabledContext, enabled};

    use super::*;
    use crate::dialog::Dialog;

    fn product(kind: &str, scope: &str, settings: &[(&str, &str)]) -> ProductRow {
        ProductRow {
            header: "ab".repeat(32),
            kind: kind.into(),
            scope: scope.into(),
            current: true,
            out_of_date: None,
            job: "5".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: settings.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
        }
    }

    /// The menu item is enabled only with a model frame on the current orientation, and says
    /// which step is missing; the dialog sends every setting explicitly.
    #[test]
    fn the_depth_step_needs_a_model_frame_and_sends_each_setting() {
        let why = |products: &[ProductRow]| {
            let cx =
                EnabledContext { project: true, block: block_inputs(products), ..EnabledContext::default() };
            enabled("depth_maps.build", &cx).err().unwrap_or_default()
        };
        assert!(why(&[]).contains("orient the images first"));
        let bare = product("orientation", "block", &[]);
        assert!(why(std::slice::from_ref(&bare)).contains("set the model frame first"));
        assert!(notes(&Values::new(), &[bare])[0].contains("has none"));
        let framed = [product("orientation", "block", &[(MODEL_FRAME_SETTING, "0")])];
        assert_eq!(why(&framed), "");
        assert!(notes(&Values::new(), &framed)[0].contains("component 0"));
        // An orientation that was replaced does not count.
        let old = ProductRow { current: false, ..framed[0].clone() };
        assert!(why(&[old]).contains("orient the images first"));
        // A depth row as the engine gives it: scope "block", the component a setting.
        assert!(row(&product("depth_maps", "block", &[("component", "1")])).contains("component 1"));

        let mut d = Dialog::new(&DEPTH_MAPS);
        let cmd = d.command(Path::new("/p/p"), &framed, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::DepthMapsBuild { size: Some(s), filter: Some(f), neighbours: Some(16), .. })
                if s == "1/2" && f == "keep_detail"),
            "{cmd:?}"
        );
        d.set("size", "1/8");
        d.set("filter", "off");
        d.set("neighbours", "4");
        d.set("method", "propagation");
        let cmd = d.command(Path::new("/p/p"), &framed, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::DepthMapsBuild { size: Some(s), filter: Some(f), neighbours: Some(4), method: Some(m), .. })
                if s == "1/8" && f == "off" && m == "propagation"),
            "{cmd:?}"
        );
    }
}
