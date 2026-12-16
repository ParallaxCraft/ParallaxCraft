//! The GUI entry of C9, decimate (app subplan §10 row `MVP-Cn`, §2.1 step 10; see `super`): the
//! Process menu item "Decimate surface", its dialog from the C9 parameter schema (the face
//! budget, required, with no default: the dialog starts empty and refuses Run until it is
//! given), the input surface it reads (the one current surface, or the chosen one), the product
//! row of `decimated_surface`, and its view: the same coloured surface layer as C8, read through
//! the engine's `surface.mesh`. Showing a surface does not make it current (app §3.5); the
//! product list marks which of the full and the decimated surface is current.
//!
//! The result object is the job's answer in the Jobs pane: the counts `decimate.faces`,
//! `.vertices`, `.source_faces`, `.budget`, `.parts_before`, `.parts_after`, and the reason "no
//! reduction was necessary" when the surface met the budget, or `budget_not_reached` with the
//! requested and the achieved count.

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::C09;

use super::{ProductUi, StageUi, Values, none_inert};
use crate::dialog::INPUT_KEY;

/// The product kind of C9.
pub const KIND: &str = "decimated_surface";

/// The command with the budget and the input surface named. An empty budget never reaches
/// here: the dialog refuses Run until the required value is given.
fn command_of(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    Command::SurfaceDecimate {
        project: project.to_path_buf(),
        surface: values.get(INPUT_KEY).cloned(),
        budget: values.get("budget").and_then(|v| v.parse().ok()).unwrap_or(0),
        method: values.get("method").cloned(),
        request_id,
    }
}

/// What the budget and the method do.
fn notes(_: &Values, _: &[ProductRow]) -> Vec<String> {
    vec![
        "Budget: the most faces of the decimated surface. A surface already at or below it is \
         given back unchanged (no reduction was necessary); the full surface is never changed."
            .into(),
        "Method: ordered collapses the cheapest edge of the whole surface each time; parallel \
         collapses many edges at once, each the cheapest around it, on every CPU thread. Both keep \
         the same rules (boundaries, parts, no intersections); their surfaces differ."
            .into(),
    ]
}

/// The row of a decimated surface: its faces against the budget, its source surface, and the
/// label of its support counts.
fn row(p: &ProductRow) -> String {
    let s = |key: &str| p.settings.get(key).map(String::as_str);
    let count = |key: &str| p.counts.get(key).map_or_else(|| "not known".to_string(), u64::to_string);
    let mut text = format!("Decimated surface (job {})", p.job);
    text.push_str(&format!(
        "\n{} faces of budget {} (source {} faces), {} vertices",
        count("faces"),
        count("budget"),
        count("source_faces"),
        count("vertices")
    ));
    if s("outcome") == Some("unchanged") {
        text.push_str("\nNo reduction was necessary: the full surface, given back");
    }
    text.push_str(&format!("\nParts: {} before, {} after", count("parts_before"), count("parts_after")));
    if let Some(source) = s("source") {
        text.push_str(&format!("\nSource surface {:.8}", source));
    }
    match s("support") {
        Some("carried") => text.push_str("\nSupport: carried from the full surface, not measured again"),
        Some(other) => text.push_str(&format!("\nSupport: {other}")),
        None => {}
    }
    match (s("observed"), s("not_observed")) {
        (Some(o), Some(n)) => {
            text.push_str(&format!("\nColour: {o} vertices observed, {n} not observed (shown magenta)"));
        }
        _ => text.push_str("\nColour: none (shown magenta)"),
    }
    for limit in &p.limits {
        text.push_str(&format!("\nLimit {limit}"));
    }
    text
}

pub(crate) static DECIMATE: StageUi = StageUi {
    command: "surface.decimate",
    label: "Decimate surface",
    stage: &C09,
    advanced: &["method"],
    inert: none_inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: KIND, label: "Decimated surface", row, layer: Some(super::view_layer) }),
    input: Some(super::c08::KIND),
    before: &[],
};

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[DECIMATE];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialog::Dialog;

    fn surface(header: &str, scope: &str) -> ProductRow {
        ProductRow {
            header: header.into(),
            kind: "surface".into(),
            scope: scope.into(),
            current: true,
            out_of_date: None,
            job: "4".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// The budget has no default: the dialog starts empty and refuses Run until it is given,
    /// and refuses a value out of 1 to 2^31. With one current surface the run names it; with
    /// several, the run waits for the choice and then names the chosen one.
    #[test]
    fn the_decimate_dialog_requires_the_budget_and_names_its_surface() {
        let one = [surface("aa", "component:0")];
        let mut d = Dialog::new(&DECIMATE);
        assert!(d.command(Path::new("/p"), &one, "r".into()).is_err(), "no budget given");
        d.set("budget", "0");
        assert!(d.command(Path::new("/p"), &one, "r".into()).is_err());
        d.set("budget", "5000");
        let cmd = d.command(Path::new("/p"), &one, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::SurfaceDecimate { budget: 5000, surface: Some(s), .. }) if s == "aa"),
            "{cmd:?}"
        );
        assert!(d.command(Path::new("/p"), &[], "r".into()).is_err(), "no surface to read");
        let two = [surface("aa", "component:0"), surface("bb", "component:1")];
        assert!(d.command(Path::new("/p"), &two, "r".into()).is_err(), "several: choose");
        d.input = Some("bb".into());
        let cmd = d.command(Path::new("/p"), &two, "r".into());
        assert!(
            matches!(&cmd, Ok(Command::SurfaceDecimate { surface: Some(s), .. }) if s == "bb"),
            "{cmd:?}"
        );
    }
}
