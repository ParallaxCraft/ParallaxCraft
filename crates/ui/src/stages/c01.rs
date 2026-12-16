//! The GUI entry of C1, ingest (MVP-C1, pxc-2tl; see `super`).
//!
//! - Process menu item: "Ingest images" runs `images.ingest` on the source folders of the block.
//!   Adding the photos is in the File menu ("Add photos…" for a folder, "Add photo files…" for
//!   chosen files: `images.add`).
//! - Dialog: C1 has no parameter; the dialog says what the step reads and runs it.
//! - Product row: the image inventory. It is no geometry, so it has no viewer layer: the Images
//!   pane shows it (`crate::inventory`).

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::C01;

use super::{ProductUi, StageUi, Values, none_inert};

/// What the run reads, and what it keeps of an inventory before it.
fn notes(_: &Values, products: &[ProductRow]) -> Vec<String> {
    let mut lines =
        vec!["Reads the photos of the source folders of the block (File, Add photos).".to_string()];
    if products.iter().any(|p| p.kind == C01.output && p.current) {
        lines.push(
            "The new inventory keeps the id and label of each image already there; unchanged files add nothing."
                .into(),
        );
    }
    lines
}

fn command_of(project: &Path, _: &Values, _: &[ProductRow], request_id: String) -> Command {
    // The XMP switches keep their defaults here; their GUI is the M1 front end (pxc-985s).
    Command::ImagesIngest {
        project: project.to_path_buf(),
        xmp_calibration: None,
        xmp_accuracy: None,
        request_id,
    }
}

fn row(p: &ProductRow) -> String {
    format!("Image inventory (job {})", p.job)
}

/// The entries of this stage.
pub static ENTRIES: &[StageUi] = &[StageUi {
    command: "images.ingest",
    label: "Ingest images",
    stage: &C01,
    advanced: &[],
    inert: none_inert,
    command_of,
    notes,
    product: Some(ProductUi { kind: "image_list", label: "Image inventory", row, layer: None }),
    input: None,
    before: &[],
}];
