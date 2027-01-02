//! The drawn forms of the products a view can show (app subplan §6.6 "Products in one view"):
//! for each product kind, the page query that reads it, the geometry of a page, and the most
//! vertices a view holds of it; one layer type filled page by page; and the step that takes a
//! page. The GUI's 3D view reads the pages off its UI thread and the view commands of the CLI and
//! MCP read them in turn ([`read_layer`]); both take each page through [`take_page`], so both
//! draw the same. How many vertices a view holds is no fixed count: the budget a read is given
//! follows the machine's memory ([`crate::memory`]); a dense cloud or a surface over it is shown as
//! an even sample ([`spread_levels`]) and the view says so. A dense cloud with an octree, and a
//! surface once it has its display tree, are drawn by levels of detail instead ([`crate::lod`]).
//!
//! - `orientation` (C3): the cameras as frusta (lines), then the tie points, of the component
//!   the engine names, in its internal frame (each component is in its own frame). The tie points
//!   take their colours in the photos; the first view of an orientation draws them in one colour
//!   until the engine has made those ([`colours_query`]).
//! - `dense_cloud` (C6): the points in their colour, or by support count without colour.
//! - `surface` (C8) and `decimated_surface` (C9): the faces, each vertex in its colour or in
//!   [`NOT_OBSERVED`].

use std::path::Path;

use parallaxcraft_commands::review::{PhotoColours, PointColouring};
use parallaxcraft_commands::view::ShownProduct;
use parallaxcraft_commands::{
    CloudSpread, OrientedCamera, ProductRow, Query, QueryResult, Status, ThresholdChoice,
};

use parallaxcraft_commands::view::PointColour;

use crate::layer::{Geometry, ItemKind, Items, Layer, Legend, PointValues, Topology, Vertex};

/// The product kind of an orientation (C3).
pub const ORIENTATION: &str = "orientation";
/// The product kind of a dense cloud (C6).
pub const DENSE_CLOUD: &str = "dense_cloud";
/// The product kind of a surface (C8).
pub const SURFACE: &str = "surface";
/// The product kind of a decimated surface (C9).
pub const DECIMATED_SURFACE: &str = "decimated_surface";

/// The colour of a surface vertex with no valid colour sample: magenta, which no measured
/// surface colour in this view is taken for.
pub const NOT_OBSERVED: [u8; 4] = [255, 0, 255, 255];

/// The colour of the camera frusta, and of a tie point with no colour of its own (yet).
const CAMERA: [u8; 4] = [80, 140, 235, 255];
const TIE_POINT: [u8; 4] = [225, 225, 225, 255];

/// The most tie points of one `orientation.points` page (the engine's page limit).
const ORIENTATION_PAGE: u64 = 100_000;
/// The most points of one `cloud.points` page (the engine's page limit), the page of the later
/// level of a spread read.
pub const CLOUD_PAGE: u64 = 1 << 18;
/// The most points of the first level of a spread read: one page, read fast, that shows the
/// whole object.
pub const SPREAD_PAGE: u64 = 1 << 16;
/// The largest spread stride of the engine.
const MAX_STRIDE: u64 = 1 << 16;
/// The most faces of one `surface.mesh` page (the engine's page limit).
const SURFACE_PAGE: u64 = 100_000;

/// How a view reads a product kind page by page.
#[derive(Clone, Copy)]
pub struct Pages {
    /// The query of the page that starts at `from` (none: the first), with at most `limit`
    /// vertices.
    pub query: fn(project: &Path, product: &str, from: Option<String>, limit: u64) -> Query,
    /// The geometry of a page.
    pub geometry: fn(&QueryResult) -> Geometry,
    /// The query of a page of an even sample of the product (a dense cloud, a surface): when the
    /// product holds more than one page, it is read by [`spread_levels`], so the first page shows
    /// the whole object and the later level fills it in, within the budget.
    pub spread: Option<SpreadQuery>,
    /// The items a sample counts: the count of the product row that numbers them, and the
    /// vertices each is drawn with (a point 1, a face 3).
    pub items: (&'static str, u64),
}

impl Pages {
    /// The items of the product, when its row counts them.
    pub fn total(&self, p: &ProductRow) -> Option<u64> {
        p.counts.get(self.items.0).copied()
    }

    /// The sample levels of the product within `budget` vertices ([`spread_levels`] in items);
    /// none for a kind read in plain order.
    pub fn levels(&self, total: Option<u64>, budget: u64) -> Option<Vec<CloudSpread>> {
        self.spread.and_then(|_| spread_levels(total, budget / self.items.1.max(1)))
    }

    /// The most whole items of `room` vertices, in vertices: a cut page never cuts a face.
    pub fn whole(&self, room: u64) -> usize {
        let per = self.items.1.max(1);
        usize::try_from(room - room % per).unwrap_or(usize::MAX)
    }

    /// What a layer holding `shown` vertices of a sample of `total` items says.
    pub fn sample_less(&self, shown: u64, total: Option<u64>) -> String {
        let total = total.map_or_else(|| "?".to_string(), |t| t.to_string());
        format!(
            "the view holds an even sample of {} of {total} {} (the memory of this machine)",
            shown / self.items.1.max(1),
            self.items.0
        )
    }
}

/// The query of the page of an even sample of `product`: [`Pages::query`] with the level.
pub type SpreadQuery =
    fn(project: &Path, product: &str, from: Option<String>, limit: u64, spread: CloudSpread) -> Query;

/// How a product of `total` points is read with at most `budget` of them in the view: the
/// sample levels, each a rank range of one stride (`cloud.points` with `spread`), in the order
/// they are read. The stride is the smallest power of two that makes the first level fit one
/// page ([`SPREAD_PAGE`]), so the first answer is an even sample of the whole object; the second
/// level holds the other ranks that the budget holds, read in large pages. Two levels, not one
/// per doubling: each level reads every block of the cloud, and on phone-42-checker (12.2 M
/// points, 187 blocks) six doubling levels took 5.8 s to 1 M points and two 1.7 s (pxc-9i48).
/// None: one page holds it all, or the total is not known: read in plain pages.
pub fn spread_levels(total: Option<u64>, budget: u64) -> Option<Vec<CloudSpread>> {
    let total = total.filter(|t| *t > SPREAD_PAGE)?;
    let stride = total.div_ceil(SPREAD_PAGE).next_power_of_two().min(MAX_STRIDE);
    // The ranks the budget holds: each rank is an even 1/stride of the points.
    let ranks = if total <= budget {
        stride
    } else {
        u64::try_from(u128::from(budget) * u128::from(stride) / u128::from(total))
            .unwrap_or(stride)
            .clamp(1, stride)
    };
    let mut levels = vec![CloudSpread { stride, first_rank: 0, end_rank: 1 }];
    if ranks > 1 {
        levels.push(CloudSpread { stride, first_rank: 1, end_rank: ranks });
    }
    Some(levels)
}

impl std::fmt::Debug for Pages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pages").field("spread", &self.spread.is_some()).finish_non_exhaustive()
    }
}

static ORIENTATION_PAGES: Pages = Pages {
    query: orientation_query,
    geometry: orientation_geometry,
    spread: None,
    items: ("tie_points", 1),
};
static CLOUD_PAGES: Pages = Pages {
    query: cloud_query,
    geometry: cloud_geometry,
    spread: Some(cloud_spread_query),
    items: ("points", 1),
};
static SURFACE_PAGES: Pages = Pages {
    query: surface_query,
    geometry: surface_geometry,
    spread: Some(surface_spread_query),
    items: ("faces", 3),
};

/// A product kind drawn as faces: the display modes of a surface apply to it.
pub fn is_surface(kind: &str) -> bool {
    kind == SURFACE || kind == DECIMATED_SURFACE
}

/// How a view reads a product of `kind`; none for a kind it does not draw.
pub fn pages_of(kind: &str) -> Option<&'static Pages> {
    match kind {
        ORIENTATION => Some(&ORIENTATION_PAGES),
        DENSE_CLOUD => Some(&CLOUD_PAGES),
        SURFACE | DECIMATED_SURFACE => Some(&SURFACE_PAGES),
        _ => None,
    }
}

/// The component of an orientation that the engine names for the view, if known.
fn shown_component(p: &ProductRow) -> Option<&str> {
    p.settings.get("shown_component").map(String::as_str)
}

/// The product as a view shows it: its header, its kind and the frame of its coordinates, from
/// the engine's row (`frame` in its settings; else, for an orientation, the internal frame of the
/// component it names, and for another kind its scope).
pub fn shown(p: &ProductRow) -> ShownProduct {
    let frame = p.settings.get("frame").cloned().unwrap_or_else(|| {
        if p.kind == ORIENTATION {
            format!("component:{}/internal", shown_component(p).unwrap_or("?"))
        } else {
            p.scope.clone()
        }
    });
    ShownProduct { header: p.header.clone(), kind: p.kind.clone(), frame }
}

/// A product filled page by page.
struct PagedLayer {
    shown: ShownProduct,
    geometry: Vec<Geometry>,
    /// Why the view shows a part of the product whatever its budget (one component of several).
    part: Option<String>,
    /// Why the reads stopped before the product's end.
    less: Option<String>,
    /// The numbered items taken so far (the tie points come in track order, page after page:
    /// a page numbers its own from 0).
    numbered: u64,
    /// How its points are coloured.
    colouring: Colouring,
}

impl PagedLayer {
    /// Takes the height scale from the points held now, when the mode needs one: the first page
    /// is an even sample of the whole cloud.
    fn scale(&mut self) {
        if self.colouring.wants_heights() {
            let points = self.geometry.iter().filter(|g| g.values.is_some()).flat_map(|g| &g.vertices);
            self.colouring.scale_by(points.map(|v| v.position));
        }
    }
}

impl Layer for PagedLayer {
    fn product(&self) -> &ShownProduct {
        &self.shown
    }
    fn geometry(&self) -> &[Geometry] {
        &self.geometry
    }
    fn shows_less(&self) -> Option<String> {
        match (&self.part, &self.less) {
            (Some(a), Some(b)) => Some(format!("{a}; {b}")),
            (a, b) => a.clone().or_else(|| b.clone()),
        }
    }
    fn extend(&mut self, mut geometry: Geometry, less: Option<String>) {
        if let Items::Numbered { first, .. } = &mut geometry.items {
            *first = self.numbered;
            self.numbered += geometry.vertices.len() as u64;
        }
        if let Some(values) = &mut geometry.values {
            let n = geometry.vertices.len();
            values.support.truncate(n);
            if let Some(c) = &mut values.colours {
                c.truncate(n);
            }
        }
        if !geometry.vertices.is_empty() {
            let again = self.colouring.note(&geometry);
            self.geometry.push(geometry);
            self.scale();
            let new = if again { 0 } else { self.geometry.len() - 1 };
            self.geometry[new..].iter_mut().for_each(|g| self.colouring.paint(g));
        }
        if less.is_some() {
            self.less = less;
        }
    }

    fn point_modes(&self) -> Vec<(PointColour, Option<String>)> {
        self.colouring.modes()
    }

    fn colour_points(&mut self, by: PointColour, up: [f64; 3]) {
        if self.colouring.set(by, up) {
            self.scale();
            self.geometry.iter_mut().for_each(|g| self.colouring.paint(g));
        }
    }

    fn colour_key(&self) -> u64 {
        self.colouring.epoch
    }

    fn legend(&self) -> Option<Legend> {
        self.colouring.legend()
    }

    fn colours_wanted(&self) -> Option<(u64, u64)> {
        if !matches!(self.colouring.points, Points::Tie { refused: None }) {
            return None;
        }
        self.geometry.iter().find_map(uncoloured)
    }

    fn take_colours(&mut self, first: u64, result: &QueryResult) {
        let batch = self.geometry.iter_mut().find(|g| uncoloured(g).is_some_and(|(f, _)| f == first));
        let Some(batch) = batch else { return };
        let refused = match &result.photo_colours {
            _ if result.status != Status::Ok => result.reasons.join("; "),
            Some(PhotoColours::Making) => return,
            Some(PhotoColours::NotAvailable(why)) => why.clone(),
            Some(PhotoColours::Ready) if result.tie_point_colours.len() == batch.vertices.len() => {
                batch.values = Some(PointValues {
                    colours: Some(result.tie_point_colours.clone()),
                    support: Vec::new(),
                });
                self.colouring.paint(batch);
                self.colouring.epoch += 1;
                return;
            }
            _ => "the engine gave no colours for these points".into(),
        };
        self.colouring.points = Points::Tie { refused: Some(refused) };
    }
}

/// The tie points of a batch that waits for their colours in the photos: the first and the count.
fn uncoloured(g: &Geometry) -> Option<(u64, u64)> {
    let Items::Numbered { kind: ItemKind::TiePoint, first } = g.items else { return None };
    let waits = g.values.as_ref().is_some_and(|v| v.colours.is_none());
    waits.then_some((first, g.vertices.len() as u64))
}

/// The query of the colours that `layer` still wants ([`Layer::colours_wanted`]), with the index
/// of their first tie point, which [`Layer::take_colours`] takes with the answer.
pub fn colours_query(layer: &dyn Layer, project: &Path) -> Option<(u64, Query)> {
    let (first, count) = layer.colours_wanted()?;
    Some((first, orientation_query(project, &layer.product().header, Some(first.to_string()), count)))
}

/// Reads through `ask` the colours in the photos of the tie points of `layer` (a client with no
/// window: the CLI, MCP), waiting while the engine makes them.
fn read_colours(layer: &mut dyn Layer, project: &Path, ask: &mut dyn FnMut(Query) -> QueryResult) {
    while let Some((first, query)) = colours_query(layer, project) {
        let result = ask(query);
        if result.photo_colours == Some(PhotoColours::Making) {
            std::thread::sleep(crate::lod::TREE_WAIT);
            continue;
        }
        layer.take_colours(first, &result);
    }
}

/// An empty layer of a product, to fill from its pages (a kind with no pages stays empty). A
/// surface draws by the levels of detail of its display tree ([`crate::lod`]), filled from the
/// pages of its even sample until it has the tree; a dense cloud with an octree draws by its
/// levels alone, never from pages.
pub fn layer(p: &ProductRow) -> Box<dyn Layer> {
    if is_surface(&p.kind) {
        return Box::new(crate::lod::Tiled::surface(shown(p)));
    }
    if p.kind == DENSE_CLOUD && p.counts.contains_key(parallaxcraft_commands::LEVEL_NODES) {
        return Box::new(crate::lod::Tiled::cloud(shown(p)));
    }
    let part =
        (p.kind == ORIENTATION).then(|| p.counts.get("components").filter(|n| **n > 1)).flatten().map(|n| {
            let component = shown_component(p).unwrap_or("?");
            format!(
                "component {component} of {n}; each component is in its own frame and is not drawn with it"
            )
        });
    Box::new(PagedLayer {
        shown: shown(p),
        geometry: Vec::new(),
        part,
        less: None,
        numbered: 0,
        colouring: if p.kind == ORIENTATION { Colouring::tie_points() } else { Colouring::default() },
    })
}

/// Takes a page of `layer`, after `shown` vertices of at most `budget`: its geometry, or why it
/// cannot be read. The answer is where the next page starts and the vertices held then, while
/// the product holds more and the budget has room; a full budget is said by the layer.
pub fn take_page(
    layer: &mut dyn Layer,
    shown: u64,
    budget: u64,
    result: QueryResult,
) -> Option<(String, u64)> {
    let pages = pages_of(&layer.product().kind)?;
    if result.status != Status::Ok {
        let reason = format!("a page cannot be read: {}", result.reasons.join("; "));
        layer.extend(Geometry::plain(Topology::Points, Vec::new()), Some(reason));
        return None;
    }
    let geometry = (pages.geometry)(&result);
    let shown = shown + geometry.vertices.len() as u64;
    let full = shown >= budget;
    let less = (full && result.next.is_some())
        .then(|| format!("the view holds the first {shown} vertices (the memory of this machine)"));
    layer.extend(geometry, less);
    result.next.filter(|_| !full).map(|next| (next, shown))
}

/// The query of the next page of `layer` after `shown` vertices of at most `budget`, from `from`.
pub fn page_query(
    layer: &dyn Layer,
    project: &Path,
    from: Option<String>,
    shown: u64,
    budget: u64,
) -> Option<Query> {
    let p = layer.product();
    let pages = pages_of(&p.kind)?;
    Some((pages.query)(project, &p.header, from, budget.saturating_sub(shown)))
}

/// The layer of a product, read page after page through `ask` within `budget` vertices (the
/// memory of the machine, [`crate::memory`]): a cloud or a surface over one page by its sample
/// levels ([`spread_levels`]), so the view holds an even sample of the whole object when the budget
/// does not hold it all, as the GUI's view reads it; none for a kind a view does not draw. Of a
/// cloud drawn by its octree, the tree and its root, an even sample of the whole cloud: the nodes
/// that a camera needs come when it draws ([`crate::lod::read_view`]).
pub fn read_layer(
    p: &ProductRow,
    project: &Path,
    budget: u64,
    ask: &mut dyn FnMut(Query) -> QueryResult,
) -> Option<Box<dyn Layer>> {
    let pages = pages_of(&p.kind)?;
    let mut layer = layer(p);
    if let Some(t) = layer.tiles().filter(|t| t.is_cloud()) {
        crate::lod::read_tree(t, project, ask);
        crate::lod::read_root(t, project, budget, ask);
        return Some(layer);
    }
    let total = pages.total(p);
    let levels = pages.spread.zip(pages.levels(total, budget));
    let Some((spread_query, levels)) = levels else {
        let (mut from, mut shown) = (None, 0);
        while let Some(query) = page_query(layer.as_ref(), project, from.take(), shown, budget) {
            match take_page(layer.as_mut(), shown, budget, ask(query)) {
                Some((next, now)) => (from, shown) = (Some(next), now),
                None => break,
            }
        }
        read_colours(layer.as_mut(), project, ask);
        return Some(layer);
    };
    let all_ranks = levels.last().is_some_and(|l| l.end_rank == l.stride);
    let mut shown = 0u64;
    'levels: for level in levels {
        let limit = if level.first_rank == 0 { SPREAD_PAGE } else { CLOUD_PAGE };
        let mut from = None;
        loop {
            let result = ask(spread_query(project, &p.header, from.take(), limit, level));
            if result.status != Status::Ok {
                let reason = format!("a page cannot be read: {}", result.reasons.join("; "));
                layer.extend(Geometry::plain(Topology::Points, Vec::new()), Some(reason));
                return Some(layer);
            }
            let mut geometry = (pages.geometry)(&result);
            let room = budget.saturating_sub(shown);
            geometry.vertices.truncate(pages.whole(room));
            shown += geometry.vertices.len() as u64;
            layer.extend(geometry, None);
            if budget.saturating_sub(shown) < pages.items.1 {
                break 'levels;
            }
            match result.next {
                Some(next) => from = Some(next),
                None => break,
            }
        }
    }
    if !all_ranks || total.is_some_and(|t| shown < t * pages.items.1) {
        let less = pages.sample_less(shown, total);
        layer.extend(Geometry::plain(Topology::Points, Vec::new()), Some(less));
    }
    Some(layer)
}

/// A page of the component the engine names: the cameras first, then the tie points, with their
/// colours in the photos when the engine has them.
fn orientation_query(project: &Path, orientation: &str, from: Option<String>, limit: u64) -> Query {
    Query::OrientationPoints {
        project: project.to_path_buf(),
        orientation: orientation.to_string(),
        component: None,
        from,
        limit: limit.clamp(1, ORIENTATION_PAGE),
        colouring: Some(PointColouring::photo()),
    }
}

/// A page as geometry: the cameras as frusta (lines), each by its image id, or the tie points
/// (points), numbered in track order by the layer.
fn orientation_geometry(result: &QueryResult) -> Geometry {
    if !result.cameras.is_empty() {
        let (vertices, runs) = frusta(&result.cameras);
        return Geometry::of_items(Topology::Lines, vertices, Items::Runs { kind: ItemKind::Image, runs });
    }
    // A coloured page: each shown point in the colour of its value, by its index.
    if let Some(scale) = result.colour_scale {
        let vertices = result
            .tie_points
            .iter()
            .zip(&result.point_values)
            .map(|(x, v)| Vertex { position: *x, colour: value_colour(*v, scale) })
            .collect();
        let items = Items::Each { kind: ItemKind::TiePoint, ids: result.tie_point_ids.clone() };
        return Geometry::of_items(Topology::Points, vertices, items);
    }
    let vertices = result.tie_points.iter().map(|x| Vertex { position: *x, colour: TIE_POINT }).collect();
    let mut geometry = Geometry::of_items(
        Topology::Points,
        vertices,
        Items::Numbered { kind: ItemKind::TiePoint, first: 0 },
    );
    // Coloured by the photos: the layer paints the colours, or asks for them again.
    if let Some(state) = &result.photo_colours {
        let ready =
            *state == PhotoColours::Ready && result.tie_point_colours.len() == geometry.vertices.len();
        let colours = ready.then(|| result.tie_point_colours.clone());
        geometry.values = Some(PointValues { colours, support: Vec::new() });
    }
    geometry
}

/// The stops of the colour scale of a tie-point value, low to high: blue, cyan, green, yellow,
/// red (the high end is the weak side of an error).
const RAMP: [[u8; 3]; 5] = [[48, 72, 200], [40, 180, 220], [70, 190, 80], [235, 210, 50], [220, 50, 40]];

/// The colour at `t` in 0..=1 of the scale (clamped).
pub fn ramp(t: f64) -> [u8; 4] {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let x = t * (RAMP.len() - 1) as f64;
    let k = (x.floor() as usize).min(RAMP.len() - 2);
    let f = x - k as f64;
    let mix = |a: u8, b: u8| (f64::from(a) + (f64::from(b) - f64::from(a)) * f).round() as u8;
    let (a, b) = (RAMP[k], RAMP[k + 1]);
    [mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2]), 255]
}

/// The colour of a tie-point value on the scale `[low, high]` (a value past an end takes the
/// end's colour); a point with no value keeps the plain tie-point colour.
pub fn value_colour(value: Option<f64>, [low, high]: [f64; 2]) -> [u8; 4] {
    match value {
        Some(v) if high > low => ramp((v - low) / (high - low)),
        Some(_) => ramp(0.0),
        None => TIE_POINT,
    }
}

/// The depth of the drawn frusta: half the median distance from a camera to its nearest
/// neighbour, so that the frusta of neighbours do not cross in a frame of any scale; 1 with a
/// single camera.
fn frustum_depth(cameras: &[OrientedCamera]) -> f64 {
    let dist = |a: [f64; 3], b: [f64; 3]| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    let mut nearest: Vec<f64> = cameras
        .iter()
        .enumerate()
        .filter_map(|(i, a)| {
            cameras
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| dist(a.centre, b.centre))
                .filter(|d| d.is_finite() && *d > 0.0)
                .min_by(f64::total_cmp)
        })
        .collect();
    if nearest.is_empty() {
        return 1.0;
    }
    nearest.sort_by(f64::total_cmp);
    0.5 * nearest[nearest.len() / 2]
}

/// Each camera as line pairs: the four edges from the centre to the image corners at the
/// frustum depth, the image rectangle, and a mark on its top edge (the image's up). A camera
/// with no focal length is a line along its viewing direction. With the vertices, the run of
/// each camera: its image id and its vertex count.
fn frusta(cameras: &[OrientedCamera]) -> (Vec<Vertex>, Vec<(u64, u32)>) {
    let d = frustum_depth(cameras);
    let mut out = Vec::new();
    let mut runs = Vec::with_capacity(cameras.len());
    for cam in cameras {
        let before = out.len();
        frustum(cam, d, &mut out);
        runs.push((cam.image, u32::try_from(out.len() - before).unwrap_or(u32::MAX)));
    }
    (out, runs)
}

/// The lines of one camera's frustum at depth `d`.
fn frustum(cam: &OrientedCamera, d: f64, out: &mut Vec<Vertex>) {
    let [x, y, z] = cam.axes;
    let at = |a: f64, b: f64, c: f64| -> [f64; 3] {
        std::array::from_fn(|k| cam.centre[k] + d * (a * x[k] + b * y[k] + c * z[k]))
    };
    let mut line = |a: [f64; 3], b: [f64; 3]| {
        out.push(Vertex { position: a, colour: CAMERA });
        out.push(Vertex { position: b, colour: CAMERA });
    };
    let Some([hx, hy]) = cam.half_extent else {
        line(cam.centre, at(0.0, 0.0, 1.0));
        return;
    };
    // Image y points down: the top edge is at −hy.
    let corners = [at(-hx, -hy, 1.0), at(hx, -hy, 1.0), at(hx, hy, 1.0), at(-hx, hy, 1.0)];
    for k in 0..4 {
        line(cam.centre, corners[k]);
        line(corners[k], corners[(k + 1) % 4]);
    }
    line(at(-0.3 * hx, -hy, 1.0), at(0.0, -1.3 * hy, 1.0));
    line(at(0.0, -1.3 * hy, 1.0), at(0.3 * hx, -hy, 1.0));
}

/// A page of the points of the cloud, all of them (threshold 1 keeps every point: the view
/// does not filter).
fn cloud_query(project: &Path, cloud: &str, from: Option<String>, limit: u64) -> Query {
    Query::CloudPoints {
        project: project.to_path_buf(),
        cloud: cloud.to_string(),
        threshold: ThresholdChoice::Value { value: 1 },
        from,
        limit: limit.clamp(1, CLOUD_PAGE),
        spread: None,
    }
}

/// A page of an even sample of the cloud, all points (threshold 1).
fn cloud_spread_query(
    project: &Path,
    cloud: &str,
    from: Option<String>,
    limit: u64,
    spread: CloudSpread,
) -> Query {
    Query::CloudPoints {
        project: project.to_path_buf(),
        cloud: cloud.to_string(),
        threshold: ThresholdChoice::Value { value: 1 },
        from,
        limit: limit.clamp(1, CLOUD_PAGE),
        spread: Some(spread),
    }
}

/// The points of a page, in their sRGB colour; a cloud made without colours by confidence (the
/// layer colours them again by its display mode, [`Layer::colour_points`]). Each is its item by
/// its key (`block:index`); a point whose key does not read is drawn, and not selectable. With
/// them, the values a display mode colours them by.
fn cloud_geometry(result: &QueryResult) -> Geometry {
    points_geometry(result, ItemKind::CloudPoint)
}

/// The points of an answer, each the item of `kind` that its key names (see [`cloud_geometry`]).
pub(crate) fn points_geometry(result: &QueryResult, kind: ItemKind) -> Geometry {
    let (vertices, ids): (Vec<Vertex>, Vec<u64>) = result
        .points
        .iter()
        .map(|p| {
            let [r, g, b] = p.colour.unwrap_or_else(|| confidence_colour(p.support));
            let id = kind.parse(&p.key).unwrap_or(u64::MAX);
            (Vertex { position: p.position, colour: [r, g, b, 255] }, id)
        })
        .unzip();
    let colours = result.points.iter().map(|p| p.colour).collect::<Option<Vec<_>>>();
    let support = result.points.iter().map(|p| p.support).collect();
    let mut g = Geometry::of_items(Topology::Points, vertices, Items::Each { kind, ids });
    g.values = Some(PointValues { colours, support });
    g
}

/// The support count at the high end of the confidence scale.
const CONFIDENCE_HIGH: u8 = 16;

/// The lower and upper part of the heights a height scale spans: the few highest and lowest
/// points (a stray point far off) do not stretch it.
const HEIGHT_PARTS: (f64, f64) = (0.02, 0.98);

/// The height scale of `heights`: the values at [`HEIGHT_PARTS`] of them; none with no finite
/// height.
fn height_range(mut heights: Vec<f64>) -> Option<[f64; 2]> {
    heights.retain(|h| h.is_finite());
    if heights.is_empty() {
        return None;
    }
    let n = heights.len();
    let at = |part: f64| ((n - 1) as f64 * part).round() as usize;
    let (lo, hi) = (at(HEIGHT_PARTS.0), at(HEIGHT_PARTS.1));
    let low = *heights.select_nth_unstable_by(lo, f64::total_cmp).1;
    let high = *heights.select_nth_unstable_by(hi, f64::total_cmp).1;
    Some([low, high])
}

/// The points a [`Colouring`] colours.
#[derive(Clone, Debug, PartialEq)]
enum Points {
    /// A dense cloud's: by every mode.
    Cloud,
    /// Tie points: by their colours in the photos whatever the mode of the clouds beside them, or
    /// in [`TIE_POINT`] while those are made and when they were refused, with the reason.
    Tie { refused: Option<String> },
}

/// How a layer colours its points, read page by page or by levels of detail: the mode it was
/// asked for, the up direction of the heights, and the height scale taken from an even sample of
/// the whole cloud.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Colouring {
    points: Points,
    by: PointColour,
    up: [f64; 3],
    heights: Option<[f64; 2]>,
    /// Every point taken has its colour; none before the layer has taken points with values.
    coloured: Option<bool>,
    /// Counts the colourings, for [`Layer::colour_key`].
    pub(crate) epoch: u64,
}

impl Default for Colouring {
    fn default() -> Self {
        Self {
            points: Points::Cloud,
            by: PointColour::Colour,
            up: [0.0, 0.0, 1.0],
            heights: None,
            coloured: None,
            epoch: 0,
        }
    }
}

impl Colouring {
    /// The colouring of the tie points of an orientation.
    fn tie_points() -> Self {
        Self { points: Points::Tie { refused: None }, ..Self::default() }
    }

    /// Takes note of a new batch `g`. Gives whether the points taken before are to be painted
    /// again (the first batch with no colours: the colour mode becomes confidence for all).
    pub(crate) fn note(&mut self, g: &Geometry) -> bool {
        let Some(values) = &g.values else { return false };
        let has = values.colours.is_some();
        let before = self.coloured;
        self.coloured = Some(before.unwrap_or(true) && has);
        let again =
            self.points == Points::Cloud && before == Some(true) && !has && self.by == PointColour::Colour;
        self.epoch += u64::from(again);
        again
    }

    /// Whether the mode is by height and has no scale yet.
    pub(crate) fn wants_heights(&self) -> bool {
        self.by == PointColour::Height && self.heights.is_none()
    }

    /// Takes the height scale from `positions`, an even sample of the whole cloud.
    pub(crate) fn scale_by(&mut self, positions: impl Iterator<Item = [f64; 3]>) {
        let up = self.up;
        self.heights = height_range(positions.map(|p| height(p, up)).collect());
    }

    /// Takes the mode `by` with the heights along `up`; a height scale is taken anew
    /// ([`Colouring::wants_heights`]). Gives whether every point is to be painted again.
    pub(crate) fn set(&mut self, by: PointColour, up: [f64; 3]) -> bool {
        if self.points != Points::Cloud || (self.by == by && self.up == up) {
            return false;
        }
        (self.by, self.up, self.heights) = (by, up, None);
        self.epoch += 1;
        true
    }

    /// The mode it colours by: the one asked for, or confidence for colour with no colours.
    fn effective(&self) -> PointColour {
        match self.by {
            PointColour::Colour if self.coloured == Some(false) => PointColour::Confidence,
            by => by,
        }
    }

    /// Colours the points of `g`.
    pub(crate) fn paint(&self, g: &mut Geometry) {
        if let (Points::Tie { .. }, Some(values)) = (&self.points, &g.values) {
            for (i, v) in g.vertices.iter_mut().enumerate() {
                let colour = values.colours.as_ref().and_then(|c| c.get(i));
                v.colour = colour.map_or(TIE_POINT, |&[r, g, b]| [r, g, b, 255]);
            }
            return;
        }
        colour_geometry(g, self.effective(), self.up, self.heights);
    }

    /// The modes its points can be coloured by ([`Layer::point_modes`]).
    pub(crate) fn modes(&self) -> Vec<(PointColour, Option<String>)> {
        let Some(coloured) = self.coloured else { return Vec::new() };
        if let Points::Tie { refused } = &self.points {
            return vec![(PointColour::Colour, refused.clone())];
        }
        let no_colours =
            (!coloured).then(|| "the dense cloud was made without colours (point colours off)".to_string());
        PointColour::ALL
            .iter()
            .map(|m| (*m, if *m == PointColour::Colour { no_colours.clone() } else { None }))
            .collect()
    }

    /// The legend of its scale ([`Layer::legend`]).
    pub(crate) fn legend(&self) -> Option<Legend> {
        self.coloured?;
        if self.points != Points::Cloud {
            return None;
        }
        match self.effective() {
            PointColour::Colour => None,
            PointColour::Confidence => Some(Legend {
                title: "Confidence (support count)".into(),
                low: 1.0,
                high: f64::from(CONFIDENCE_HIGH),
                unit: "depth maps".into(),
            }),
            PointColour::Height => self.heights.map(|[low, high]| Legend {
                title: "Height".into(),
                low,
                high,
                unit: "units of the frame".into(),
            }),
        }
    }
}

/// The height of `p` along the unit `up`.
fn height(p: [f64; 3], up: [f64; 3]) -> f64 {
    p[0] * up[0] + p[1] * up[1] + p[2] * up[2]
}

/// Colours the points of `g` by `by` (a cloud with no colours by confidence where `by` is
/// colour); geometry with no point values keeps its colours.
fn colour_geometry(g: &mut Geometry, by: PointColour, up: [f64; 3], heights: Option<[f64; 2]>) {
    let Some(values) = &g.values else { return };
    for (i, v) in g.vertices.iter_mut().enumerate() {
        let support = values.support.get(i).copied().unwrap_or(1);
        let [r, gr, b] = match by {
            PointColour::Colour => match values.colours.as_ref().and_then(|c| c.get(i)) {
                Some(c) => *c,
                None => confidence_colour(support),
            },
            PointColour::Confidence => confidence_colour(support),
            PointColour::Height => {
                let [low, high] = heights.unwrap_or([0.0, 1.0]);
                let t = if high > low { (height(v.position, up) - low) / (high - low) } else { 0.5 };
                let [r, gr, b, _] = ramp(t);
                [r, gr, b]
            }
        };
        v.colour = [r, gr, b, 255];
    }
}

/// The colour of a point without colour: its support count on a ramp from dark blue (1) to
/// yellow (16 or more), so the weak points stand out.
pub fn confidence_colour(support: u8) -> [u8; 3] {
    let t = f32::from(support.clamp(1, CONFIDENCE_HIGH) - 1) / f32::from(CONFIDENCE_HIGH - 1);
    let mix = |a: f32, b: f32| (a + (b - a) * t).round() as u8;
    [mix(30.0, 250.0), mix(40.0, 220.0), mix(140.0, 40.0)]
}

/// A page of the faces of the surface; `limit` is in vertices (the budget of the view), three a
/// face.
fn surface_query(project: &Path, surface: &str, from: Option<String>, limit: u64) -> Query {
    Query::SurfaceMesh {
        project: project.to_path_buf(),
        surface: surface.to_string(),
        from,
        limit: limit.div_ceil(3).clamp(1, SURFACE_PAGE),
        spread: None,
    }
}

/// A page of an even sample of the faces of the surface; `limit` is in faces.
fn surface_spread_query(
    project: &Path,
    surface: &str,
    from: Option<String>,
    limit: u64,
    spread: CloudSpread,
) -> Query {
    Query::SurfaceMesh {
        project: project.to_path_buf(),
        surface: surface.to_string(),
        from,
        limit: limit.clamp(1, SURFACE_PAGE),
        spread: Some(spread),
    }
}

/// The faces of a page as triangles, each vertex in its sRGB colour or in [`NOT_OBSERVED`].
fn surface_geometry(result: &QueryResult) -> Geometry {
    let vertices = result
        .faces
        .iter()
        .flat_map(|f| {
            (0..3).map(|i| Vertex {
                position: f.positions[i],
                colour: f.colours[i].map_or(NOT_OBSERVED, |[r, g, b]| [r, g, b, 255]),
            })
        })
        .collect();
    // The normals of this page's faces: the shaded mode lights the faces drawn.
    Geometry::plain(Topology::Triangles, vertices).with_normals()
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::{CloudPoint, SurfaceFace};

    use super::*;

    fn row(kind: &str) -> ProductRow {
        ProductRow {
            header: "ab".into(),
            kind: kind.into(),
            scope: "component:0".into(),
            current: true,
            out_of_date: None,
            job: "1".into(),
            counts: Default::default(),
            limits: Vec::new(),
            settings: Default::default(),
        }
    }

    /// The camera page draws a frustum per camera (10 lines; one line with no focal length),
    /// opening along the viewing direction, at half the median nearest-neighbour spacing; the
    /// tie point pages draw points. An orientation of several components shows one, in its
    /// internal frame, and says so. Each frustum is its camera's item (the image id), and the tie
    /// points are numbered in track order across pages, so a selection names the same tie point
    /// whichever page drew it.
    #[test]
    fn an_orientation_draws_frusta_and_tie_points_of_one_component() {
        let cam = |x: f64, half: Option<[f64; 2]>| OrientedCamera {
            image: 10 + x as u64,
            centre: [x, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            half_extent: half,
        };
        let mut result = QueryResult::new("orientation.points", Status::Ok);
        result.cameras = vec![cam(0.0, Some([0.5, 0.25])), cam(4.0, None)];
        let g = orientation_geometry(&result);
        assert_eq!(g.topology, Topology::Lines);
        assert_eq!(g.vertices.len(), 2 * 10 + 2);
        // Depth 2 (half of 4): every frustum vertex of the first camera is at z = 0 or z = 2.
        assert!(g.vertices[..20].iter().all(|v| v.position[2] == 0.0 || v.position[2] == 2.0));
        assert_eq!(g.vertices[21].position, [4.0, 0.0, 2.0]);
        assert_eq!((g.items.id(19), g.items.id(20)), (Some(10), Some(14)));
        let mut points = QueryResult::new("orientation.points", Status::Ok);
        points.tie_points = vec![[1.0, 2.0, 3.0]];
        let g = orientation_geometry(&points);
        assert_eq!((g.topology, g.vertices.len()), (Topology::Points, 1));
        assert!(matches!(
            orientation_query(Path::new("/p"), "o", None, u64::MAX),
            Query::OrientationPoints { limit: ORIENTATION_PAGE, component: None, .. }
        ));
        let mut p = row(ORIENTATION);
        p.settings.insert("shown_component".into(), "0".into());
        p.counts.insert("components".into(), 2);
        let mut l = layer(&p);
        assert_eq!(l.product().frame, "component:0/internal");
        assert!(l.shows_less().is_some_and(|s| s.contains("of 2")));
        points.tie_points = vec![[1.0, 2.0, 3.0]; 3];
        for _ in 0..2 {
            l.extend(orientation_geometry(&points), None);
        }
        let second = &l.geometry()[1];
        assert_eq!(second.items.kind().map(|k| k.key(second.items.id(2).unwrap_or(0))), Some("tie:5".into()));
    }

    /// The tie points take their colours in the photos: read while the engine still makes them, they
    /// are drawn plain and each page asks for its own until it has them, whatever the budget left
    /// of it; a dense cloud's mode leaves them as they are. Colours that cannot be had disable
    /// the mode with the reason, and nothing is asked again.
    #[test]
    fn tie_points_take_their_photo_colours_when_the_engine_has_them() {
        let colour = |i: u64| [i as u8, 7, 9];
        let page = |query: &Query, state: PhotoColours| {
            let Query::OrientationPoints { from: Some(from), limit, colouring: Some(c), .. } = query else {
                panic!("not a page of coloured tie points: {query:?}");
            };
            assert_eq!(*c, PointColouring::photo());
            let first: u64 = from.parse().unwrap();
            let ids = first..(first + limit.min(&3)).min(5);
            let mut r = QueryResult::new("orientation.points", Status::Ok);
            r.tie_points = ids.clone().map(|i| [i as f64, 0.0, 0.0]).collect();
            if state == PhotoColours::Ready {
                r.tie_point_colours = ids.clone().map(colour).collect();
            }
            r.next = (ids.end < 5).then(|| ids.end.to_string());
            r.photo_colours = Some(state);
            r
        };
        let p = Path::new("/p");
        let filled = || {
            let mut l = layer(&row(ORIENTATION));
            let (mut from, mut shown) = (Some("0".to_string()), 0);
            while let Some(f) = from.take() {
                let query = orientation_query(p, "ab", Some(f), 100);
                if let Some((next, now)) =
                    take_page(l.as_mut(), shown, 100, page(&query, PhotoColours::Making))
                {
                    (from, shown) = (Some(next), now);
                }
            }
            l
        };
        let drawn = |l: &dyn Layer| -> Vec<[u8; 4]> {
            l.geometry().iter().flat_map(|g| &g.vertices).map(|v| v.colour).collect()
        };
        let mut l = filled();
        assert_eq!(drawn(l.as_ref()), [TIE_POINT; 5]);
        let key = l.colour_key();
        let (first, query) = colours_query(l.as_ref(), p).unwrap();
        l.take_colours(first, &page(&query, PhotoColours::Making));
        assert_eq!(colours_query(l.as_ref(), p).map(|(f, _)| f), Some(first), "asked again");
        for _ in 0..2 {
            let (first, query) = colours_query(l.as_ref(), p).unwrap();
            l.take_colours(first, &page(&query, PhotoColours::Ready));
        }
        assert!(colours_query(l.as_ref(), p).is_none());
        assert_ne!(l.colour_key(), key, "uploaded again");
        l.colour_points(PointColour::Height, [0.0, 0.0, 1.0]);
        let expected: Vec<[u8; 4]> = (0..5).map(|i| [i, 7, 9, 255]).collect();
        assert_eq!(drawn(l.as_ref()), expected);
        let layers = [l];
        assert_eq!(crate::layer::point_mode_refusal(&layers, PointColour::Colour), None);
        assert!(crate::layer::point_mode_refusal(&layers, PointColour::Height).is_some());

        let mut l = filled();
        let (first, query) = colours_query(l.as_ref(), p).unwrap();
        l.take_colours(first, &page(&query, PhotoColours::NotAvailable("no features".into())));
        assert!(colours_query(l.as_ref(), p).is_none());
        let refusal = crate::layer::point_mode_refusal(&[l], PointColour::Colour);
        assert_eq!(refusal.as_deref(), Some("no features"));
    }

    /// A cloud page draws every point in its colour, a cloud without colours by confidence (weak
    /// and strong points apart); the view does not filter by threshold.
    #[test]
    fn a_cloud_page_draws_its_points_in_colour_or_by_confidence() {
        let mut result = QueryResult::new("cloud.points", Status::Ok);
        result.points = vec![CloudPoint {
            key: "0:0".into(),
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 0.0, 1.0],
            colour: Some([10, 20, 30]),
            support: 1,
        }];
        assert_eq!(cloud_geometry(&result).vertices[0].colour, [10, 20, 30, 255]);
        result.points[0].colour = None;
        let weak = cloud_geometry(&result).vertices[0].colour;
        result.points[0].support = 30;
        assert_ne!(weak, cloud_geometry(&result).vertices[0].colour);
        assert!(matches!(
            cloud_query(Path::new("/p"), "c", None, 300_000),
            Query::CloudPoints { threshold: ThresholdChoice::Value { value: 1 }, limit: CLOUD_PAGE, .. }
        ));
    }

    /// The display modes of a cloud: a cloud made without colours offers no colour mode and says
    /// why (its points are drawn by confidence); by height, the low points are at the blue end
    /// and the high ones at the red end of a scale whose legend gives its ends, a stray point
    /// does not stretch it, and a later page is coloured by the same mode and scale; each new
    /// colouring changes the key the renderer uploads by.
    #[test]
    fn a_cloud_layer_colours_its_points_by_its_display_mode() {
        let page = |colour: Option<[u8; 3]>, from: usize| {
            let mut r = QueryResult::new("cloud.points", Status::Ok);
            r.points = (from..from + 100)
                .map(|i| CloudPoint {
                    key: format!("0:{i}"),
                    position: [0.0, 0.0, if i == 99 { 1.0e6 } else { i as f64 }],
                    normal: [0.0; 3],
                    colour,
                    support: (i % 20) as u8 + 1,
                })
                .collect();
            cloud_geometry(&r)
        };
        let mut layer = layer(&row(DENSE_CLOUD));
        layer.extend(page(None, 0), None);
        let modes = layer.point_modes();
        let colour = modes.iter().find(|(m, _)| *m == PointColour::Colour);
        assert!(colour.is_some_and(|(_, why)| why.as_deref().is_some_and(|w| w.contains("without colours"))));
        assert!(modes.iter().filter(|(m, _)| *m != PointColour::Colour).all(|(_, why)| why.is_none()));
        let key = layer.colour_key();
        layer.colour_points(PointColour::Height, [0.0, 0.0, 1.0]);
        assert_ne!(layer.colour_key(), key);
        let legend = layer.legend().unwrap_or_else(|| panic!("a height scale"));
        assert!(legend.low <= 2.0 && (96.0..=98.0).contains(&legend.high), "{legend:?}");
        let v = &layer.geometry()[0].vertices;
        assert_eq!(v[0].colour, ramp(0.0));
        assert_eq!(v[98].colour, ramp(1.0));
        layer.extend(page(None, 100), None);
        assert_eq!(layer.geometry()[1].vertices[0].colour, ramp(1.0), "the same scale for a later page");
        layer.colour_points(PointColour::Confidence, [0.0, 0.0, 1.0]);
        let [r, g, b] = confidence_colour(1);
        assert_eq!(layer.geometry()[0].vertices[0].colour, [r, g, b, 255]);

        let mut coloured = self::layer(&row(DENSE_CLOUD));
        coloured.extend(page(Some([10, 20, 30]), 0), None);
        assert!(coloured.point_modes().iter().all(|(_, why)| why.is_none()));
        coloured.colour_points(PointColour::Colour, [0.0, 0.0, 1.0]);
        assert_eq!(coloured.geometry()[0].vertices[5].colour, [10, 20, 30, 255]);
        assert_eq!(coloured.legend(), None);
        assert!(self::layer(&row(SURFACE)).point_modes().is_empty(), "a surface has no point modes");
    }

    /// The view draws each face as a triangle in its vertex colours; an unobserved vertex is
    /// drawn in the not-observed colour, never as a measured colour; the page limit counts faces.
    #[test]
    fn a_surface_page_draws_faces_and_marks_unobserved_vertices() {
        let mut result = QueryResult::new("surface.mesh", Status::Ok);
        result.faces = vec![SurfaceFace {
            positions: [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            colours: [Some([10, 20, 30]), None, Some([0, 0, 0])],
        }];
        let g = surface_geometry(&result);
        assert_eq!(g.topology, Topology::Triangles);
        let colours: Vec<[u8; 4]> = g.vertices.iter().map(|v| v.colour).collect();
        assert_eq!(colours, vec![[10, 20, 30, 255], NOT_OBSERVED, [0, 0, 0, 255]]);
        assert!(matches!(surface_query(Path::new("/p"), "s", None, 7), Query::SurfaceMesh { limit: 3, .. }));
        assert!(matches!(
            surface_query(Path::new("/p"), "s", None, u64::MAX),
            Query::SurfaceMesh { limit: SURFACE_PAGE, .. }
        ));
    }

    /// The reader takes the pages until the product's end or the budget, and says when the budget
    /// stopped it or a page could not be read.
    #[test]
    fn a_layer_is_read_page_by_page_to_its_end_or_its_budget() {
        let page = |from: Option<String>, n: usize, next: Option<&str>| {
            let mut r = QueryResult::new("cloud.points", Status::Ok);
            let at = from.map_or(0, |f| f.parse::<usize>().unwrap_or(0));
            r.points = (at..at + n)
                .map(|i| CloudPoint {
                    key: format!("0:{i}"),
                    position: [i as f64, 0.0, 0.0],
                    normal: [0.0; 3],
                    colour: None,
                    support: 1,
                })
                .collect();
            r.next = next.map(str::to_string);
            r
        };
        let mut asked = 0;
        let mut ask = |q: Query| {
            asked += 1;
            let Query::CloudPoints { from, .. } = q else { return QueryResult::new("x", Status::Refused) };
            match from.as_deref() {
                None => page(from, 10_000, Some("10000")),
                Some(_) => page(from, 5, None),
            }
        };
        let budget = 5_000_000;
        let l = read_layer(&row(DENSE_CLOUD), Path::new("/p"), budget, &mut ask);
        let n: usize = l.as_ref().map_or(0, |l| l.geometry().iter().map(|g| g.vertices.len()).sum());
        assert_eq!((n, asked), (10_005, 2));
        assert!(l.is_some_and(|l| l.shows_less().is_none()));

        // A cloud over one page is read by its sample levels, as the GUI reads it: first an even
        // sample of the whole object in one small page, then the other ranks the budget holds;
        // a sample short of the cloud says so.
        let mut big = row(DENSE_CLOUD);
        big.counts.insert("points".into(), 100 * budget);
        let mut levels = Vec::new();
        let mut ask = |q: Query| {
            let Query::CloudPoints { from, limit, spread: Some(s), .. } = q else {
                return QueryResult::new("x", Status::Refused);
            };
            levels.push((s.first_rank, s.end_rank, limit, from.is_some()));
            page(None, 3, from.is_none().then_some("more"))
        };
        let l = read_layer(&big, Path::new("/p"), budget, &mut ask);
        // 500 M points: stride 8,192 (the power of two that fits rank 0 in one 65,536 page);
        // 5 M of them is 81 ranks.
        let ranks = 81;
        assert_eq!(
            levels,
            [
                (0, 1, SPREAD_PAGE, false),
                (0, 1, SPREAD_PAGE, true),
                (1, ranks, CLOUD_PAGE, false),
                (1, ranks, CLOUD_PAGE, true)
            ]
        );
        assert!(l.is_some_and(|l| l.shows_less().is_some_and(|s| s.contains("even sample of 12 of"))));

        let mut refuse = |_: Query| {
            let mut r = QueryResult::new("surface.mesh", Status::Refused);
            r.reasons = vec!["not a surface".into()];
            r
        };
        let l = read_layer(&row(SURFACE), Path::new("/p"), budget, &mut refuse);
        assert!(l.is_some_and(|l| l.shows_less().is_some_and(|s| s.contains("not a surface"))));
        assert!(read_layer(&row("image_list"), Path::new("/p"), budget, &mut refuse).is_none());
    }

    /// A surface over the budget is read as an even sample of its faces (pxc-1xyl), as a cloud
    /// is: rank 0 of the faces in one page, then the ranks the budget holds; whole faces only,
    /// and the layer says how many faces of how many it shows. One that fits is read in order.
    #[test]
    fn a_surface_over_the_budget_is_read_as_an_even_sample_of_its_faces() {
        let face =
            SurfaceFace { positions: [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], colours: [None; 3] };
        let mut asked = Vec::new();
        let mut ask = |q: Query| {
            let Query::SurfaceMesh { from, limit, spread, .. } = q else {
                return QueryResult::new("x", Status::Refused);
            };
            asked.push((spread.map(|s| (s.stride, s.first_rank, s.end_rank)), limit, from.is_some()));
            let mut r = QueryResult::new("surface.mesh", Status::Ok);
            r.faces = vec![face.clone(); limit.min(1000) as usize];
            r
        };
        let mut big = row(SURFACE);
        big.counts.insert("faces".into(), 10_000_000);
        // 3,000,001 vertices hold 1,000,000 faces: stride 256 (rank 0 is 39,063 faces), 25 ranks.
        let l = read_layer(&big, Path::new("/p"), 3_000_001, &mut ask);
        assert_eq!(
            asked,
            [(Some((256, 0, 1)), SPREAD_PAGE, false), (Some((256, 1, 25)), SURFACE_PAGE, false)]
        );
        let shown: usize = l.as_ref().map_or(0, |l| l.geometry().iter().map(|g| g.vertices.len()).sum());
        assert_eq!(shown, 6000);
        let less = l.and_then(|l| l.shows_less()).unwrap_or_default();
        assert!(less.contains("even sample of 2000 of 10000000 faces"), "{less}");

        // A budget cut inside a page keeps whole faces.
        let mut ask = |_: Query| {
            let mut r = QueryResult::new("surface.mesh", Status::Ok);
            r.faces = vec![face.clone(); 10];
            r.next = Some("10".into());
            r
        };
        // 7,000 pages of 30 vertices, then 17 vertices of room: 5 faces.
        let l = read_layer(&big, Path::new("/p"), 210_017, &mut ask);
        let sizes: Vec<usize> =
            l.map(|l| l.geometry().iter().map(|g| g.vertices.len()).collect()).unwrap_or_default();
        assert_eq!((sizes.len(), sizes.last()), (7001, Some(&15)));

        let mut small = row(SURFACE);
        small.counts.insert("faces".into(), 1000);
        let mut plain = 0;
        let mut ask = |q: Query| {
            plain += usize::from(matches!(q, Query::SurfaceMesh { spread: None, .. }));
            let mut r = QueryResult::new("surface.mesh", Status::Ok);
            r.faces = vec![face.clone(); 1000];
            r
        };
        let l = read_layer(&small, Path::new("/p"), 3_000_001, &mut ask);
        assert_eq!(plain, 1);
        // Whole, it says only that its levels of detail are not there yet (`crate::lod`).
        let less = l.and_then(|l| l.shows_less()).unwrap_or_default();
        assert!(!less.contains("sample") && less.contains("levels of detail"), "{less}");
    }
}
