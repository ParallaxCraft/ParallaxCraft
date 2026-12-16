//! The GUI entry of the optional image quality step (pxc-0pxo; see `super`).
//!
//! - Process menu item: "Measure image quality" runs `images.quality` on the image inventory.
//! - Dialog: the step has no parameter; the dialog says what it measures and what uses it.
//! - Product row: the image quality. It is no geometry, so it has no viewer layer: the Images pane
//!   shows the values (`crate::image_table`).

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{C01, C01Q};

use super::{ProductUi, StageUi, Values, none_inert};

fn notes(_: &Values, products: &[ProductRow]) -> Vec<String> {
    let mut lines = vec![
        "Measures the sharpness and the blur width of every photo, for the image list.".to_string(),
        "Optional: no other step needs it, and it excludes no image.".to_string(),
    ];
    if !products.iter().any(|p| p.kind == C01.output && p.current) {
        lines.push("The block has no image inventory: ingest the images first.".into());
    }
    lines
}

fn command_of(project: &Path, _: &Values, _: &[ProductRow], request_id: String) -> Command {
    Command::ImagesQuality { project: project.to_path_buf(), request_id }
}

fn row(p: &ProductRow) -> String {
    format!("Image quality (job {})", p.job)
}

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[StageUi {
    command: "images.quality",
    label: "Measure image quality",
    stage: &C01Q,
    advanced: &[],
    inert: none_inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: "image_quality", label: "Image quality", row, layer: None }),
    input: None,
    before: &[],
}];
