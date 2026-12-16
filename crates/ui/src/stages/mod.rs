//! The GUI entries of the stages: how a stage package adds its parts to the shell.
//!
//! Each stage has its own file here (`c01.rs` to `c13.rs`, and `c13s.rs` for the second export step of C13), and its package edits only that
//! file. An entry ([`StageUi`]) gives the four parts of app subplan §10 row `MVP-Cn`:
//!
//! 1. **Process menu item**: [`StageUi::command`] names the registered command; the menu shows
//!    [`StageUi::label`] in processing order, enabled by the registry's enabled rule.
//! 2. **Dialog**: from the stage parameter schema ([`StageUi::stage`]`.params`), shown by the
//!    one dialog host ([`crate::dialog`]): the basic part, the "Advanced" part
//!    ([`StageUi::advanced`]), each setting with no effect disabled with its reason
//!    ([`StageUi::inert`]), and a run action that sends every value explicitly
//!    ([`StageUi::command_of`]); above the fields, the notes of the stage and its preflight
//!    ([`StageUi::notes`]).
//! 3. **Product row**: [`ProductUi`] for the product kind of the stage: its label and the text
//!    of its row in the project tree.
//! 4. **Viewer layer**: [`ProductUi::layer`] makes the layer of `parallaxcraft-view3d` that
//!    draws the product. A layer too large for one answer is filled page by page by the shell
//!    from the bounded query of its kind ([`Pages`], named in [`pages_of`]).
//!
//! A stage adds nothing until its method is there (D12.2): a file with no entry adds no menu
//! item. `stub.rs` (tests only) proves all four parts with one stub product.

use std::collections::BTreeMap;
use std::path::Path;

use parallaxcraft_client::{Command, ProductRow};
use parallaxcraft_pipeline::info::{ADVANCED, ParamSpec, StageInfo};
use parallaxcraft_view3d::layer::Layer;

mod c01;
mod c01q;
pub(crate) mod c02;
pub(crate) mod c03;
pub mod c04;
pub(crate) mod c05;
pub(crate) mod c06;
pub mod c07;
pub(crate) mod c08;
pub(crate) mod c09;
pub mod c10;
pub mod c11;
pub mod c12;
pub mod c13;
pub mod c13s;
#[cfg(test)]
pub(crate) mod stub;

/// The values of a dialog, by parameter key, in canonical text.
pub type Values = BTreeMap<String, String>;

/// The GUI entry of one stage.
#[derive(Clone, Copy)]
pub struct StageUi {
    /// The registered command the entry runs (`dense_cloud.make`).
    pub command: &'static str,
    /// The menu item and dialog title.
    pub label: &'static str,
    /// The stage, with its parameter schema.
    pub stage: &'static StageInfo,
    /// The keys of the "Advanced" part; the others are basic.
    pub advanced: &'static [&'static str],
    /// The settings that have no effect with these values, each with its reason.
    pub inert: fn(&Values) -> Vec<(&'static str, String)>,
    /// The command with every value of the dialog given explicitly.
    /// The products of the project let it name its input (the depth product of the chosen
    /// component).
    pub command_of:
        fn(project: &Path, values: &Values, products: &[ProductRow], request_id: String) -> Command,
    /// Lines the dialog shows above its fields: what a setting means and the preflight (what
    /// the run will do with these values on the products of the project).
    pub notes: fn(&Values, &[ProductRow]) -> Vec<String>,
    /// The product the stage makes, if it makes one.
    pub product: Option<ProductUi>,
    /// The kind of the one product the step reads, when the dialog shows it and lets the user
    /// choose among several current ones (C9: `surface`). Its header reaches
    /// [`StageUi::command_of`] under [`crate::dialog::INPUT_KEY`].
    pub input: Option<&'static str>,
    /// The stages the entry runs before [`StageUi::stage`] in the same request, whose
    /// parameters the dialog shows first ("Orient images" runs C2 and C3). A key belongs to one
    /// stage only.
    pub before: &'static [&'static StageInfo],
}

impl StageUi {
    /// The stages whose parameters the dialog shows, in order.
    pub fn stages(&self) -> impl Iterator<Item = &'static StageInfo> + '_ {
        self.before.iter().copied().chain(std::iter::once(self.stage))
    }

    /// Every parameter of the dialog, in order.
    pub fn params(&self) -> impl Iterator<Item = &'static ParamSpec> + '_ {
        self.stages().flat_map(|s| s.params.iter())
    }

    /// The parameter of a key.
    pub fn param(&self, key: &str) -> Option<&'static ParamSpec> {
        self.stages().find_map(|s| s.param(key))
    }

    /// The group a parameter is shown in: the stage's group, else [`ADVANCED`] when the entry
    /// lists it in [`StageUi::advanced`], else none (the basic part).
    pub fn group_of(&self, key: &str) -> Option<&'static str> {
        self.stages()
            .find_map(|s| s.group_of(key))
            .or_else(|| self.advanced.contains(&key).then_some(ADVANCED))
    }
}

/// How the shell shows a product kind.
#[derive(Clone, Copy)]
pub struct ProductUi {
    /// The product kind (`dense_cloud`).
    pub kind: &'static str,
    /// The name of the kind in the project tree.
    pub label: &'static str,
    /// The text of a product row (counts and key settings).
    pub row: fn(&ProductRow) -> String,
    /// The viewer layer of a product, if the kind is drawn in the 3D view.
    pub layer: Option<MakeLayer>,
}

/// Makes the viewer layer of a product row.
pub type MakeLayer = fn(&ProductRow) -> Box<dyn Layer>;

/// The paged reads of the product kinds the view draws (the orientation, the dense cloud and
/// both surfaces): `parallaxcraft-view3d` holds them, so that the view commands of the CLI and
/// MCP read and draw the same.
pub use parallaxcraft_view3d::products::{
    CLOUD_PAGE, Pages, SPREAD_PAGE, SpreadQuery, pages_of, spread_levels,
};

/// The layer of a product the view draws page by page ([`pages_of`]).
pub fn view_layer(p: &ProductRow) -> Box<dyn Layer> {
    parallaxcraft_view3d::products::layer(p)
}

impl std::fmt::Debug for StageUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageUi").field("command", &self.command).finish_non_exhaustive()
    }
}

impl std::fmt::Debug for ProductUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProductUi").field("kind", &self.kind).finish_non_exhaustive()
    }
}

/// No note.
pub fn no_notes(_: &Values, _: &[ProductRow]) -> Vec<String> {
    Vec::new()
}

/// No setting is inert.
pub fn none_inert(_: &Values) -> Vec<(&'static str, String)> {
    Vec::new()
}

/// How the project tree shows a product kind of a stage with its own dialog (no [`StageUi`]).
pub fn own_dialog_product(kind: &str) -> Option<&'static ProductUi> {
    [&c10::PRODUCT].into_iter().find(|p| p.kind == kind)
}

/// Every stage entry, in processing order.
pub fn entries() -> Vec<&'static StageUi> {
    [c01::ENTRIES, c01q::ENTRIES, c02::ENTRIES, c03::ENTRIES, c04::ENTRIES, c05::ENTRIES, c06::ENTRIES]
        .into_iter()
        .chain([
            c07::ENTRIES,
            c08::ENTRIES,
            c09::ENTRIES,
            c10::ENTRIES,
            c11::ENTRIES,
            c12::ENTRIES,
            c13::ENTRIES,
            c13s::ENTRIES,
        ])
        .flatten()
        .collect()
}
