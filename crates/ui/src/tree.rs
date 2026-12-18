//! The project tree and the Properties pane (app subplan §6.5 "Panes"; facts UI-001 to UI-004).
//!
//! As in the reference, the tree has the project, its block in bold, and under the block one node
//! per product in processing order. A node starts with the icon of its kind ([`crate::icons`]);
//! its text carries the product's counts and key settings (UI-002: "Dense cloud (11,831,705
//! points, spacing 0.002)"); its state mark is at its end, an icon and the state in words. A
//! block can hold several products of one kind; the current one has the mark "current" (UI-003). A click
//! selects a node and the Properties pane under the tree shows all it holds; a double click shows
//! the product alone in its view. The context menu of a node (UI-004) has only actions that are
//! also in a main menu: Show (View, "Show the selected product"), Add (View, "Add the selected
//! product to the view": beside the products shown), the export of its kind (File, Export), and
//! its pin (Tools, "Pin the selected product": no clean-up removes a pinned product) and, for a
//! product that is not current, "Make the selected product current" (Tools too: an edit with the
//! revision the tree was read on, never a view action).
//!
//! When the orientation has several components, the block lists them first, each with its
//! oriented images (W10 "The result has several components"). Selecting one chooses the
//! component to work on: the next step dialogs take it as their `component`, and the status area
//! names it. It is view state, not a revision; selecting it again clears the choice.

use std::borrow::Cow;

use craft_behavior::{DisplayOrder, ItemSource, Selection};
use craft_ui::contract::overlay::Anchor;
use craft_ui::contract::{
    Bind, CollectionEvent, PlainData, SelectMode, ShowCollection as _, ShowContainer as _, Trigger,
};
use craft_ui::list::{List, ListRow, OpenSet, RowInk};
use craft_ui::menu::Menu;
use egui::Ui;
use parallaxcraft_client::ProductRow;

use crate::icons::State;
use crate::jobs::count_text;
use crate::menus::Action;
use crate::shell::Shell;
use crate::stages::ProductUi;

/// The counts a node gives, by product kind: the count key and its words. A stage whose product
/// should show its counts in the tree adds a line here.
const COUNTS: &[(&str, &[(&str, &str)])] = &[
    ("image_list", &[("eligible_images", "images eligible"), ("sensors", "sensors")]),
    ("matches", &[("selected_tracks", "tie points"), ("verified_pairs", "image pairs")]),
    ("orientation", &[("oriented_images", "images oriented"), ("tie_points", "tie points")]),
    ("depth_maps", &[("maps", "maps")]),
    ("dense_cloud", &[("points", "points")]),
    ("surface", &[("faces", "faces")]),
    ("decimated_surface", &[("faces", "faces")]),
];

/// The key settings a node gives, by product kind: the setting key and its words.
const SETTINGS: &[(&str, &str, &str)] = &[
    ("depth_maps", "size", "size"),
    ("depth_maps", "filter", "filter"),
    ("dense_cloud", "spacing", "spacing"),
    ("surface", "resolution", "voxel"),
];

/// A count with groups of three digits, as the reference's tree shows it (11,831,705).
pub fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// What a node says in brackets: the counts and key settings of the product, or its job when
/// the tree knows no count of its kind.
pub fn summary(row: &ProductRow) -> String {
    let mut parts: Vec<String> = Vec::new();
    if row.kind == crate::stages::c10::KIND
        && let (Some(w), Some(h)) = (row.counts.get("width"), row.counts.get("height"))
    {
        parts.push(format!("{} × {} px", grouped(*w), grouped(*h)));
    }
    for (kind, counts) in COUNTS {
        if *kind == row.kind {
            parts.extend(
                counts.iter().filter_map(|(key, words)| {
                    row.counts.get(*key).map(|n| format!("{} {words}", grouped(*n)))
                }),
            );
        }
    }
    for (kind, key, words) in SETTINGS {
        if *kind == row.kind
            && let Some(value) = row.settings.get(*key)
        {
            parts.push(format!("{words} {}", value.replace('_', " ")));
        }
    }
    if parts.is_empty() { format!("job {}", row.job) } else { parts.join(", ") }
}

/// How the shell shows a product kind: from a stage entry, or from a stage with its own dialog.
pub fn product_ui(shell: &Shell, kind: &str) -> Option<ProductUi> {
    shell
        .entries
        .iter()
        .filter_map(|e| e.product)
        .find(|p| p.kind == kind)
        .or_else(|| crate::stages::own_dialog_product(kind).copied())
}

/// The text of a node: the name of its kind and its summary.
pub fn node_text(shell: &Shell, row: &ProductRow) -> String {
    let name =
        product_ui(shell, &row.kind).map_or_else(|| row.kind.clone(), |k| shell.tr.t(k.label).to_string());
    format!("{name} ({})", summary(row))
}

/// The state of a product in its block.
pub fn state_of(row: &ProductRow) -> State {
    match (&row.out_of_date, row.current) {
        (Some(_), _) => State::OutOfDate,
        (None, true) => State::Current,
        (None, false) => State::NotCurrent,
    }
}

/// The state mark of a node, at its end: the icon of the state (a shape of its own for each
/// state) and its words. The words leave a narrow pane before the node text is cut; the icon
/// stays, and its name, which is its tooltip and a part of the row's description, is the state
/// in full: an out-of-date product says why.
struct StateMark {
    state: State,
    words: String,
    full: String,
}

fn state_mark(shell: &Shell, row: &ProductRow) -> StateMark {
    let state = state_of(row);
    let words = shell.tr.t(state.words()).to_owned();
    let full = match &row.out_of_date {
        Some(why) => format!("{words} ({why})"),
        None => words.clone(),
    };
    StateMark { state, words, full }
}

/// The products of the block in processing order: the kinds of the stage entries first (the
/// order of the Process menu), then the orthomosaic, then any other kind.
fn in_processing_order(shell: &Shell) -> Vec<ProductRow> {
    let mut order: Vec<&str> = shell.entries.iter().filter_map(|e| e.product).map(|p| p.kind).collect();
    // The orthomosaic is made from the surface: after it, whatever the order of the entries.
    order.push(crate::stages::c10::KIND);
    let rank = |kind: &str| order.iter().position(|k| *k == kind).unwrap_or(order.len());
    let mut rows = one_row_per_product(shell.products.clone());
    rows.sort_by_key(|r| (rank(&r.kind), !r.current));
    rows
}

/// One row per product: a product is its header, and a step run again with the same inputs and
/// settings reuses it, so the block can list it in more than one record (one per job that
/// published it). The current record carries its state; with none current, the last one listed.
/// The tree keys its rows by the header and every lookup finds a product by it, so a second row
/// of one header would be two tree rows with one key (pxc-qvkd).
pub(crate) fn one_row_per_product(rows: Vec<ProductRow>) -> Vec<ProductRow> {
    let mut out: Vec<ProductRow> = Vec::with_capacity(rows.len());
    let mut at: std::collections::HashMap<String, usize> =
        std::collections::HashMap::with_capacity(rows.len());
    for row in rows {
        match at.get(&row.header) {
            Some(&i) => {
                if row.current || !out[i].current {
                    out[i] = row;
                }
            }
            None => {
                at.insert(row.header.clone(), out.len());
                out.push(row);
            }
        }
    }
    out
}

/// A row of the project tree.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PlainData)]
pub enum TreeKey {
    Project,
    Block,
    /// A product, by its header.
    Product(String),
    /// A component of the current orientation, by its local id.
    Component(u32),
    /// The line that says the block has no product yet.
    Empty,
}

/// What the tree keeps between frames: its open groups (the project and the block open at the
/// start) and the node whose context menu is open, with where it opens.
#[derive(Clone, Debug)]
pub struct TreeState {
    pub open: OpenSet<TreeKey>,
    menu: Option<(String, egui::Pos2)>,
}

impl Default for TreeState {
    fn default() -> Self {
        let mut open = OpenSet::new();
        open.set(&TreeKey::Project, true);
        open.set(&TreeKey::Block, true);
        TreeState { open, menu: None }
    }
}

struct Node {
    key: TreeKey,
    label: String,
    depth: usize,
    group: bool,
    open: bool,
    /// The icon before the text: the mark of the project, the block, the kind of a product.
    icon: Option<&'static str>,
    /// The state mark of a product.
    state: Option<StateMark>,
}

/// The shown rows of the tree, in order, as craft-ui's list reads them.
struct Nodes<'a>(&'a [Node]);

impl DisplayOrder<TreeKey> for Nodes<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn key(&self, at: usize) -> TreeKey {
        self.0[at].key.clone()
    }
    fn depth(&self, at: usize) -> usize {
        self.0[at].depth
    }
    fn has_children(&self, at: usize) -> bool {
        self.0[at].group
    }
    fn open(&self, at: usize) -> bool {
        self.0[at].open
    }
    fn text(&self, at: usize) -> Option<Cow<'_, str>> {
        Some(Cow::Borrowed(self.0[at].label.as_str()))
    }
}

impl ItemSource<TreeKey> for Nodes<'_> {}

/// The shown nodes: the project, its block, and the block's products when each is open.
fn nodes(shell: &Shell, name: &str, rows: &[ProductRow]) -> Vec<Node> {
    let t = |s| shell.tr.t(s);
    let open = |k| shell.tree.open.is_open(&k);
    let mut out = vec![Node {
        key: TreeKey::Project,
        label: format!("{} {name}", t("Project")),
        depth: 0,
        group: true,
        open: open(TreeKey::Project),
        icon: Some(crate::icons::PROJECT),
        state: None,
    }];
    if !open(TreeKey::Project) {
        return out;
    }
    out.push(Node {
        key: TreeKey::Block,
        label: format!("{} ({} {})", t("Block"), count_text(shell.images.total), t("images")),
        depth: 1,
        group: true,
        open: open(TreeKey::Block),
        icon: Some(crate::icons::BLOCK),
        state: None,
    });
    if !open(TreeKey::Block) {
        return out;
    }
    let components = shell.components();
    if components.len() > 1 {
        out.extend(components.into_iter().map(|(id, images)| {
            let mut label = format!("{} {id} ({} {})", t("Component"), count_text(Some(images)), t("images"));
            if shell.component == Some(id) {
                label.push_str(&format!(", {}", t("chosen")));
            }
            Node {
                key: TreeKey::Component(id),
                label,
                depth: 2,
                group: false,
                open: false,
                icon: Some(crate::icons::COMPONENT),
                state: None,
            }
        }));
    }
    if rows.is_empty() {
        out.push(Node {
            key: TreeKey::Empty,
            label: t("No finished product yet.").to_owned(),
            depth: 2,
            group: false,
            open: false,
            icon: None,
            state: None,
        });
    }
    out.extend(rows.iter().map(|row| Node {
        key: TreeKey::Product(row.header.clone()),
        label: node_text(shell, row),
        depth: 2,
        group: false,
        open: false,
        icon: crate::icons::of_kind(&row.kind),
        state: Some(state_mark(shell, row)),
    }));
    out
}

/// The project tree: craft-ui's list as a tree (keyboard tree navigation, its rows named for
/// accessibility). A click selects a product, Enter or a double click shows it alone, and its
/// context menu has its actions: Show, Add and the export of its kind, the main menus' own
/// commands (a right click selects first).
pub fn project_tree(shell: &mut Shell, ui: &mut Ui) {
    let Some(project) = shell.project.clone() else {
        ui.label(shell.tr.t("No project is open."));
        return;
    };
    let name = project.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let rows = in_processing_order(shell);
    let shown = nodes(shell, &name, &rows);
    let groups = [TreeKey::Project, TreeKey::Block];
    let mut selection =
        shell.selected.clone().map(|h| Selection::single(TreeKey::Product(h))).unwrap_or_default();
    let before = selection.clone();
    let listed = List::<TreeKey>::new(shell.tr.t("Project tree").to_owned())
        .select(SelectMode::Single)
        .tree(true)
        .selection(Bind::bound(&mut selection))
        .show_items(ui, &Nodes(&shown), &mut |key, _| {
            let Some(node) = shown.iter().find(|n| &n.key == key) else { return ListRow::spacer() };
            let mut row = ListRow::new(node.label.clone()).depth(node.depth);
            if let Some(icon) = node.icon {
                row = row.icon(crate::icons::spec(icon));
            }
            if let Some(mark) = &node.state {
                // The first item added is the outermost: the words, then the icon before them.
                row = row
                    .optional(mark.words.clone())
                    .trailing_icon(crate::icons::spec(mark.state.icon()), mark.full.clone())
                    .trailing_tone(mark.state.tone());
            }
            match key {
                TreeKey::Project | TreeKey::Block => row.group(node.open),
                TreeKey::Empty => row.ink(RowInk::Dimmed),
                TreeKey::Product(_) | TreeKey::Component(_) => row,
            }
        });
    // A component row selected (a click, or the keys) chooses it, or clears a choice of it;
    // the product selection stays as it was.
    let component = selection.items.iter().find_map(|k| match k {
        TreeKey::Component(c) => Some(*c),
        _ => None,
    });
    if let Some(c) = component {
        if selection != before {
            let chosen = if shell.component == Some(c) { None } else { Some(c) };
            shell.choose_component(chosen);
        }
    } else {
        shell.selected = selection.items.iter().find_map(|k| match k {
            TreeKey::Product(h) => Some(h.clone()),
            _ => None,
        });
    }
    let product = |shell: &Shell, h: &str| shell.products.iter().find(|p| p.header == h).cloned();
    for event in listed.events {
        match event {
            CollectionEvent::Open(change) => {
                shell.tree.open.apply(&change.key, change.open, change.all, groups.iter());
            }
            CollectionEvent::Activate(TreeKey::Product(h)) => {
                if let Some(row) = product(shell, &h) {
                    shell.selected = Some(h);
                    shell.show_any(&row, false);
                }
            }
            CollectionEvent::ContextMenu(request) => {
                if let TreeKey::Product(h) = request.key {
                    shell.selected = Some(h.clone());
                    shell.tree.menu = Some((h, request.at));
                }
            }
            _ => {}
        }
    }
    let Some((header, at)) = shell.tree.menu.clone() else { return };
    let actions = product(shell, &header).map(|row| actions_of(shell, &row)).unwrap_or_default();
    if actions.is_empty() {
        shell.tree.menu = None;
        return;
    }
    let menu_rows = crate::menus::context_rows(shell, &actions);
    let mut open = true;
    let menu = Menu::new(shell.tr.t("Product").to_owned())
        .opened_by(&listed.response, Trigger::Manual)
        .anchor(Anchor::Point(at))
        .open(Bind::bound(&mut open))
        .show(ui, |ui, _| craft_menu::context::rows(ui, &menu_rows));
    if menu.output.closed.is_some() || !open {
        shell.tree.menu = None;
    }
}

/// The actions of a product node's context menu: Show, the export of its kind, and its pin.
fn actions_of(shell: &Shell, row: &ProductRow) -> Vec<Action> {
    let mut actions = Vec::new();
    if shell.can_show(row) {
        actions.push(Action::ShowSelected);
        if row.kind != crate::stages::c10::KIND {
            actions.push(Action::AddSelected);
        }
    }
    actions.extend(export_of(&row.kind));
    if !row.current {
        actions.push(Action::MakeCurrent);
    }
    actions.push(Action::Pin);
    actions
}

/// The export of a product kind, as in File, Export.
fn export_of(kind: &str) -> Option<Action> {
    match kind {
        crate::stages::c03::KIND => Some(Action::FileExport(&crate::stages::c12::CAMERAS)),
        crate::stages::c06::KIND => Some(Action::PointExport),
        crate::stages::c08::KIND | crate::stages::c09::KIND => {
            Some(Action::FileExport(&crate::stages::c13s::SURFACE))
        }
        crate::stages::c10::KIND => Some(Action::FileExport(&crate::stages::c13::RASTER)),
        _ => None,
    }
}

/// The Properties pane: every value of the product selected in the tree.
pub fn properties(shell: &mut Shell, ui: &mut Ui) {
    let t = |s| shell.tr.t(s);
    let Some(row) = shell.selected.as_ref().and_then(|h| shell.products.iter().find(|p| &p.header == h))
    else {
        ui.label(t("Select a product in the project tree."));
        return;
    };
    let kind = product_ui(shell, &row.kind);
    // The state in words, as the tooltip of the tree's state icon has it.
    let state = state_mark(shell, row).full;
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        egui::Grid::new("pxc-properties").num_columns(2).striped(true).show(ui, |ui| {
            let mut line = |name: &str, value: String| {
                ui.label(name);
                ui.label(value);
                ui.end_row();
            };
            line(t("Product"), kind.map_or_else(|| row.kind.clone(), |k| t(k.label).to_string()));
            line(t("State"), state);
            line(t("Scope"), row.scope.clone());
            line(t("Job"), row.job.clone());
            line(t("Header"), row.header.clone());
            for (key, n) in &row.counts {
                line(&crate::dialog::param_label(key), grouped(*n));
            }
            for (key, value) in &row.settings {
                line(&crate::dialog::param_label(key), value.clone());
            }
            for limit in &row.limits {
                line(t("Limit"), limit.clone());
            }
        });
        if let Some(k) = kind {
            ui.separator();
            for text in (k.row)(row).lines() {
                ui.label(text);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: &str, counts: &[(&str, u64)]) -> ProductRow {
        ProductRow {
            header: "ab".repeat(32),
            kind: kind.into(),
            scope: "block".into(),
            current: true,
            out_of_date: None,
            job: "4".into(),
            counts: counts.iter().map(|(k, n)| ((*k).to_string(), *n)).collect(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// A node gives the counts of its product in the reference's form (UI-002), and its job when
    /// the tree knows no count of the kind: never a count of zero for one it was not given.
    #[test]
    fn a_node_gives_its_counts() {
        assert_eq!(summary(&row("dense_cloud", &[("points", 11_831_705)])), "11,831,705 points");
        assert_eq!(summary(&row("orthomosaic", &[("width", 4870), ("height", 6258)])), "4,870 × 6,258 px");
        assert_eq!(summary(&row("dense_cloud", &[])), "job 4");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1000), "1,000");
    }
}
