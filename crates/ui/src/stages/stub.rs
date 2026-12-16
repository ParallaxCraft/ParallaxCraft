//! A stub stage entry (tests only) that proves the four extension points from one module: a
//! Process menu item, a dialog from a parameter schema, a product row, and a viewer layer. It
//! runs `dense_cloud.make`, a registered command, so the menu's enabled rule applies to it.

use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_commands::view::ShownProduct;
use parallaxcraft_pipeline::info::{ParamKind, ParamSpec, StageInfo, StepKind};
use parallaxcraft_view3d::layer::{Geometry, Layer, Topology, Vertex};

use super::{ProductUi, StageUi, Values};

const PARAMS: &[ParamSpec] = &[
    ParamSpec {
        key: "density",
        kind: ParamKind::Integer { min: 1, max: 400 },
        default: "100",
        written: false,
    },
    ParamSpec {
        key: "partial_input",
        kind: ParamKind::Choice(&["false", "true"]),
        default: "false",
        written: false,
    },
];

static STAGE: StageInfo = StageInfo {
    id: "stub",
    name: "stub",
    step: StepKind::Product,
    reads: &[],
    output: "stub_cloud",
    settings: &[],
    one_of: &[],
    params: PARAMS,
    groups: &[],
};

fn inert(values: &Values) -> Vec<(&'static str, String)> {
    if values.get("partial_input").map(String::as_str) == Some("true") {
        vec![("density", "a stub reason: partial input keeps the density of its source".into())]
    } else {
        Vec::new()
    }
}

fn command_of(project: &Path, values: &Values, _: &[ProductRow], request_id: String) -> Command {
    Command::DenseCloudMake {
        project: project.to_path_buf(),
        depth: None,
        density: values.get("density").and_then(|v| v.parse().ok()),
        partial_input: values.get("partial_input").map(String::as_str) == Some("true"),
        colours: None,
        max_check_images: None,
        component: None,
        request_id,
    }
}

fn row(p: &ProductRow) -> String {
    format!("Stub cloud (job {})", p.job)
}

struct StubLayer(ShownProduct, Vec<Geometry>);

impl Layer for StubLayer {
    fn product(&self) -> &ShownProduct {
        &self.0
    }
    fn geometry(&self) -> &[Geometry] {
        &self.1
    }
}

fn layer(p: &ProductRow) -> Box<dyn Layer> {
    let shown = ShownProduct { header: p.header.clone(), kind: p.kind.clone(), frame: p.scope.clone() };
    let vertices = vec![Vertex { position: [0.0; 3], colour: [255, 255, 255, 255] }];
    Box::new(StubLayer(shown, vec![Geometry::plain(Topology::Points, vertices)]))
}

pub(crate) static ENTRY: StageUi = StageUi {
    command: "dense_cloud.make",
    label: "Make stub cloud",
    stage: &STAGE,
    advanced: &["partial_input"],
    inert,
    command_of,
    notes: super::no_notes,
    product: Some(ProductUi { kind: "stub_cloud", label: "Stub cloud", row, layer: Some(layer) }),
    input: None,
    before: &[],
};
