//! The GUI entry of C3, orient (app subplan §10 row `MVP-Cn`, §6.5 "Dialogs for steps"; see
//! `super`): the Process menu item "Orient images", its dialog from the C3 parameter
//! schema (the calibration terms to adjust, the automatic choice of terms, the minimum track
//! length) with what the run reads (the current image inventory and matches of the block), the
//! product row of `orientation` with its solution status, usable counts, components
//! and limits (the images not oriented with their reasons), and its view: the cameras (frusta)
//! and tie points of one component in its internal frame, read through the engine's
//! `orientation.points`. Each component is in its own frame ("scale not known"), so the view
//! shows the one the engine names (the most cameras) and says that there are others.

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow, WorkflowSource};
use parallaxcraft_commands::enabled::OUTSIDE_COUNT;
use parallaxcraft_pipeline::info::{
    AUTO_TERMS, BASE, C01, C02, C03, FOCAL_LENGTH, FOCAL_LENGTH_PRIOR, GLOBAL_ADJUSTMENT, MIN_TRACK_LENGTH,
    PARTITION, PRINCIPAL_POINT, START, START_CONTINUE, SUBMODEL_SIZE, TERMS,
};

use super::{ProductUi, StageUi, Values};

/// The product kind of C3.
pub const KIND: &str = "orientation";

/// The usable counts of an orientation, in the order the row shows them, with their words.
const COUNTS: &[(&str, &str)] = &[
    ("oriented_images", "images oriented"),
    ("not_oriented", "not oriented"),
    ("components", "components"),
    ("tie_points", "tie points"),
    (OUTSIDE_COUNT, "of them outside the work volume"),
];

/// Whether the terms are the schema default: the dialog then sends none, so each sensor keeps
/// its saved states (an explicit list applies to every sensor).
fn terms_unchanged(values: &Values) -> bool {
    values.get(TERMS).is_none_or(|t| C03.param(TERMS).is_some_and(|s| s.default == t))
}

/// The command with the automatic terms and the minimum track length explicit, and the terms
/// when the user changed them.
fn command_of(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    Command::ImagesOrient {
        project: project.to_path_buf(),
        terms: values.get(TERMS).filter(|_| !terms_unchanged(values)).cloned(),
        auto_terms: values.get(AUTO_TERMS).cloned(),
        min_track_length: values.get(MIN_TRACK_LENGTH).and_then(|v| v.parse().ok()),
        principal_point: values.get(PRINCIPAL_POINT).cloned(),
        focal_length: values.get(FOCAL_LENGTH).cloned(),
        focal_length_prior: values.get(FOCAL_LENGTH_PRIOR).filter(|_| focal_per_photo(values)).cloned(),
        start: values.get(START).cloned(),
        base: values.get(BASE).filter(|_| continued(values)).cloned(),
        partition: values.get(PARTITION).cloned(),
        submodel_size: values.get(SUBMODEL_SIZE).cloned(),
        global_adjustment: values.get(GLOBAL_ADJUSTMENT).cloned(),
        request_id,
    }
}

fn continued(values: &Values) -> bool {
    values.get(START).is_some_and(|s| s == START_CONTINUE)
}

fn focal_per_photo(values: &Values) -> bool {
    values.get(FOCAL_LENGTH).is_some_and(|s| s == "photo")
}

/// What to do with the base is a setting of a continued orientation only; the sub-model size
/// has no effect with the partition off.
fn orient_inert(values: &Values) -> Vec<(&'static str, String)> {
    let mut inert = vec![];
    if !continued(values) {
        inert.push((BASE, "a setting of a continued orientation only".into()));
    }
    if values.get(PARTITION).is_some_and(|p| p == "off") {
        inert.push((SUBMODEL_SIZE, "no effect with partition off".into()));
    }
    if !focal_per_photo(values) {
        inert.push((FOCAL_LENGTH_PRIOR, "a setting of a focal length per photo only".into()));
    }
    inert
}

fn current<'a>(products: &'a [ProductRow], kind: &str) -> Option<&'a ProductRow> {
    products.iter().find(|p| p.kind == kind && p.current && p.scope == "block")
}

/// What the run reads (the current image inventory and matches of the block, with their
/// counts), and what the settings mean.
fn notes(values: &Values, products: &[ProductRow]) -> Vec<String> {
    let count = |p: &ProductRow, key: &str| p.counts.get(key).map_or_else(|| "?".to_string(), u64::to_string);
    let inventory = match current(products, C01.output) {
        Some(p) => {
            format!("Images: the current image inventory, {} eligible images.", count(p, "eligible_images"))
        }
        None => "Images: no current image inventory; the run is refused.".into(),
    };
    let matches = match current(products, C02.output) {
        Some(p) => format!(
            "Matches: the current matches, {} verified pairs, {} selected tracks.",
            count(p, "verified_pairs"),
            count(p, "selected_tracks")
        ),
        None => "Matches: no current matches; the run is refused.".into(),
    };
    let terms = if terms_unchanged(values) {
        "Calibration terms: as saved for each sensor (by default f, cx, cy, k1 to k3, p1, p2); a changed list \
         (words joined by commas, or none) is adjusted for every sensor and the other terms are held."
            .to_string()
    } else {
        format!(
            "Calibration terms: {} adjusted for every sensor; the other terms are held.",
            values.get(TERMS).map_or("?", String::as_str)
        )
    };
    vec![
        inventory,
        matches,
        terms,
        "Automatic terms: on holds a term that the images cannot determine; off adjusts every listed term."
            .into(),
        "Minimum track length: the fewest images that must see a tie point for it to be kept.".into(),
        "Principal point: one per sensor, or one per photo with the focal length and distortion shared (for \
         phones whose stabilisation moves the sensor between photos)."
            .into(),
        "Focal length: one per sensor, or one per photo held near its sensor's by the prior (percent of it), \
         the principal point and distortion shared (for photos taken at another focus: a phone lens changes \
         its focal length with the focus)."
            .into(),
        if continued(values) {
            "Start: continue orients the images that the current orientation has no pose for on it, and keeps \
             its cameras whose photo, features and sensor did not change; with no current orientation it \
             orients all. Base: keep holds the kept cameras, calibrations and points (the product says it \
             converged on a kept base); adjust adjusts every image from them."
                .into()
        } else {
            "Start: new orients every image again from the start calibrations.".into()
        },
        "Each connected part of the images is a component in its own frame, with no scale yet.".into(),
    ]
}

/// The component the engine names for the view, if known.
fn shown_component(p: &ProductRow) -> Option<&str> {
    p.settings.get("shown_component").map(String::as_str)
}

/// The row of an orientation: status, counts, components, the one the view shows, and limits.
fn row(p: &ProductRow) -> String {
    let mut text = format!("Orientation (job {})", p.job);
    if let Some(status) = p.settings.get("status") {
        text.push_str(&format!("\nStatus {status}"));
    }
    let counts: Vec<String> =
        COUNTS.iter().filter_map(|(key, words)| p.counts.get(*key).map(|n| format!("{n} {words}"))).collect();
    if !counts.is_empty() {
        text.push_str(&format!("\n{}", counts.join(", ")));
    }
    if let Some(list) = p.settings.get("component_list") {
        text.push_str(&format!("\nComponents: {list}"));
    }
    if let Some(c) = shown_component(p) {
        text.push_str(&format!("\nThe view shows component {c} (each component is in its own frame)"));
    }
    for limit in &p.limits {
        text.push_str(&format!("\nLimit {limit}"));
    }
    text
}

pub(crate) static ORIENT: StageUi = StageUi {
    command: "images.orient",
    label: "Orient matched images",
    stage: &C03,
    advanced: &[AUTO_TERMS, PRINCIPAL_POINT, FOCAL_LENGTH, FOCAL_LENGTH_PRIOR],
    inert: orient_inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: KIND, label: "Orientation", row, layer: Some(super::view_layer) }),
    input: None,
    before: &[],
};

/// The step ids of the request that "Orient images" sends.
const ALIGN_STEPS: [&str; 3] = ["ingest", "match", "orient"];

/// The request of "Orient images" (app subplan §2.1 W1 step 4, D36): a pipeline run on the open
/// project that matches (C2) and orients (C3) the current image inventory, with every value of
/// the dialog explicit. The ingest step is switched off: the steps read the current inventory
/// and make no new one. A C2 setting with no effect in the chosen pair selection is left out
/// (the step refuses it), and so are untouched terms (each sensor keeps its saved states).
fn align_command(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    let inert: Vec<&str> = super::c02::inert(values).into_iter().map(|(k, _)| k).collect();
    let params =
        |stage: &parallaxcraft_pipeline::info::StageInfo| -> serde_json::Map<String, serde_json::Value> {
            stage
                .params
                .iter()
                .filter(|p| !inert.contains(&p.key))
                .filter(|p| p.key != TERMS || !terms_unchanged(values))
                .filter_map(|p| {
                    values.get(p.key).filter(|v| !v.is_empty()).map(|v| (p.key.to_string(), v.clone().into()))
                })
                .collect()
        };
    let [ingest, matching, orient] = ALIGN_STEPS;
    let workflow = serde_json::json!({
        "version": 1,
        "project": { "path": project.to_string_lossy(), "mode": "open" },
        "step": [
            { "id": ingest, "kind": C01.name, "enabled": false },
            { "id": matching, "kind": C02.name, "inputs": [ingest], "params": params(&C02) },
            { "id": orient, "kind": C03.name, "inputs": [ingest, matching], "params": params(&C03) },
        ],
    });
    let base = project.parent().map(Path::to_path_buf).unwrap_or_default();
    Command::PipelineRun { workflow: WorkflowSource::Json { text: workflow.to_string(), base }, request_id }
}

/// What "Orient images" reads and does: the preflight of the pairs and the meaning of the C2
/// settings, the tie-point minimum (a minimum with a bounded surplus that keeps whole tracks;
/// the result names the images that cannot reach it), and the calibration terms of C3.
fn align_notes(values: &Values, products: &[ProductRow]) -> Vec<String> {
    let mut out = match current(products, C01.output) {
        Some(p) => vec![format!(
            "Images: the current image inventory, {} eligible images; matching, then orientation, in one job.",
            p.counts.get("eligible_images").map_or_else(|| "?".to_string(), u64::to_string)
        )],
        None => vec!["Images: no current image inventory; the run is refused.".into()],
    };
    out.extend(super::c02::notes(values, products));
    out.push(
        "Tie points: the minimum per image is kept with a bounded surplus, so that whole tracks stay; the \
         result names the images whose tracks cannot reach it."
            .into(),
    );
    out.extend(notes(values, products).into_iter().skip(2));
    out
}

/// "Orient images" in the Process menu: matching and orientation as one step (D36), in the
/// groups of the schema (detection, pair selection, tie points; C3 under Advanced).
pub(crate) static ALIGN: StageUi = StageUi {
    command: "pipeline.run",
    label: "Orient images",
    stage: &C03,
    advanced: &[],
    inert: super::c02::inert,
    command_of: align_command,
    notes: align_notes,
    product: None,
    input: None,
    before: &[&C02],
};

/// The entries of this stage: "Orient images" (matching and orientation), and orientation
/// alone (`images.orient`, from the command list).
pub static ENTRIES: &[StageUi] = &[ALIGN, ORIENT];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialog::Dialog;

    fn product(kind: &str, counts: &[(&str, u64)], settings: &[(&str, &str)]) -> ProductRow {
        ProductRow {
            header: "ab".repeat(32),
            kind: kind.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "3".into(),
            counts: counts.iter().map(|(k, n)| ((*k).to_string(), *n)).collect(),
            limits: vec![
                "images_not_oriented: 2 eligible images are not oriented: image 4 (no_verified_pairs)".into(),
            ],
            settings: settings.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect(),
        }
    }

    /// The dialog runs `images.orient` on the project, and says what it reads, or that the run
    /// is refused without an inventory or matches.
    #[test]
    fn the_orient_dialog_runs_the_step_and_names_its_inputs() {
        let mut d = Dialog::new(&ORIENT);
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        // Untouched terms are not sent (each sensor keeps its saved states); the rest are.
        assert!(
            matches!(&cmd, Ok(Command::ImagesOrient { project, terms: None, auto_terms: Some(a), min_track_length: Some(2), principal_point: Some(pp), focal_length: Some(fl), focal_length_prior: None, start: Some(st), base: None, partition: Some(p), submodel_size: Some(n), global_adjustment: Some(g), request_id })
                if project == Path::new("/p/p") && request_id == "r" && a == "on" && pp == "sensor" && fl == "sensor" && st == "new" && p == "auto" && n == "auto" && g == "on"),
            "{cmd:?}"
        );
        // The base is sent with a continued orientation only.
        d.set(START, START_CONTINUE);
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(matches!(&cmd, Ok(Command::ImagesOrient { base: Some(b), .. }) if b == "keep"), "{cmd:?}");
        d.set(START, "new");
        // The prior of a focal length per photo is sent with a focal length per photo only.
        d.set(FOCAL_LENGTH, "photo");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(&cmd, Ok(Command::ImagesOrient { focal_length_prior: Some(p), .. }) if p == "0.1"),
            "{cmd:?}"
        );
        d.set(FOCAL_LENGTH, "sensor");
        d.set(TERMS, "f,k1");
        d.set(MIN_TRACK_LENGTH, "3");
        let cmd = d.command(Path::new("/p/p"), &[], "r".into());
        assert!(
            matches!(&cmd, Ok(Command::ImagesOrient { terms: Some(t), min_track_length: Some(3), .. }) if t == "f,k1"),
            "{cmd:?}"
        );
        assert!(notes(&d.values, &[])[2].contains("f,k1 adjusted"));
        d.set(MIN_TRACK_LENGTH, "1");
        assert!(d.command(Path::new("/p/p"), &[], "r".into()).is_err());
        d.set(MIN_TRACK_LENGTH, "2");
        let inputs = [
            product("image_list", &[("eligible_images", 28)], &[]),
            product("matches", &[("verified_pairs", 300), ("selected_tracks", 9000)], &[]),
        ];
        let shown = notes(&d.values, &inputs);
        assert!(shown[0].contains("28 eligible") && shown[1].contains("300 verified pairs"), "{shown:?}");
        let shown = notes(&d.values, &[]);
        assert!(shown[0].contains("refused") && shown[1].contains("refused"), "{shown:?}");
    }

    /// "Orient images" sends one pipeline run on the open project that the pipeline file's
    /// reader takes: the ingest switched off, matching with every C2 value of the dialog that
    /// has an effect (the same set the C2 step checks), and orientation with the C3 values,
    /// untouched terms left to each sensor's saved states.
    #[test]
    fn orient_images_sends_matching_and_orientation_as_one_pipeline_run() {
        use parallaxcraft_pipeline::workflow::{PAIR_BUDGET, PAIR_NEIGHBOURS, PAIR_SELECTION, parse_json};
        let dir = std::env::temp_dir();
        let project = dir.join("p.pxc");
        let mut d = Dialog::new(&ALIGN);
        d.set(PAIR_SELECTION, "all");
        d.set(MIN_TRACK_LENGTH, "3");
        let cmd = d.command(&project, &[], "r".into()).unwrap();
        let Command::PipelineRun { workflow: WorkflowSource::Json { text, base }, request_id } = cmd else {
            panic!("{cmd:?}")
        };
        assert_eq!((base.as_path(), request_id.as_str()), (dir.as_path(), "r"));
        let w = parse_json(&text, &base).unwrap();
        assert_eq!(w.project.path, project);
        let steps: Vec<(&str, &str, bool)> =
            w.steps.iter().map(|s| (s.id.as_str(), s.stage.as_str(), s.enabled)).collect();
        assert_eq!(steps, [("ingest", "c01", false), ("match", "c02", true), ("orient", "c03", true)]);
        let sent: Values = d
            .values
            .iter()
            .filter(|(k, _)| {
                C02.param(k).is_some() && !crate::stages::c02::inert(&d.values).iter().any(|(i, _)| i == *k)
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(w.steps[1].params, C02.checked_params(sent).unwrap());
        assert!(
            !w.steps[1].params.contains_key(PAIR_NEIGHBOURS) && !w.steps[1].params.contains_key(PAIR_BUDGET)
        );
        assert_eq!(w.steps[2].params.get(MIN_TRACK_LENGTH).map(String::as_str), Some("3"));
        assert!(!w.steps[2].params.contains_key(TERMS));
        d.set(TERMS, "f,k1");
        let Ok(Command::PipelineRun { workflow: WorkflowSource::Json { text, base }, .. }) =
            d.command(&project, &[], "r".into())
        else {
            panic!()
        };
        assert_eq!(
            parse_json(&text, &base).unwrap().steps[2].params.get(TERMS).map(String::as_str),
            Some("f,k1")
        );
    }

    /// The row gives the status, the counts, the components and the images not oriented; the
    /// layer is in the internal frame of the component the engine names and says that the
    /// others are not drawn.
    #[test]
    fn the_orientation_row_and_layer_name_the_component() {
        let p = product(
            KIND,
            &[("oriented_images", 25), ("not_oriented", 2), ("components", 2), ("tie_points", 9000)],
            &[
                ("status", "partial"),
                ("component_list", "0: 22 images, 8000 tie points; 1: 3 images, 1000 tie points"),
                ("shown_component", "0"),
            ],
        );
        let text = row(&p);
        for part in [
            "Status partial",
            "25 images oriented",
            "1: 3 images",
            "component 0",
            "image 4 (no_verified_pairs)",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
    }
}
