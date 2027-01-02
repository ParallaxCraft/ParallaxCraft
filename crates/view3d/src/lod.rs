//! Levels of detail in the view (app subplan §6.6, the level-of-detail item): of a surface (row
//! M5-08), the tiles of its display tree (`surface.tiles`; `parallaxcraft_meshproc::display`), and
//! of a dense cloud (row M4-05), the nodes of its octree (`cloud.levels`;
//! `parallaxcraft_pointcloud::levels`), that the screen needs, within the view's memory budget. In
//! both trees a node stands for the whole of its part and a leaf holds the stored items, so one
//! layer ([`Tiled`]) draws both.
//!
//! **The level rule** (ours; written here, the plan names none). A node of the tree is drawn when
//! its error (the size of the detail it shows, in model units: for a cloud the cell of its sample
//! grid, one point a cell) seen from the eye spans at most [`PIXEL_ERROR`] pixels, for a cloud
//! [`POINT_SPACING`], at the nearest point of its box; else its children are looked at.
//! A node whose box is outside the view frustum, or wholly on the hidden side of the section cut,
//! is not drawn (in the inside view the tiles behind the eye go). Since a parent's error is at
//! least its children's and its box holds theirs, the cut is consistent: a nearer or finer view
//! only refines it. When the cut at that limit holds more vertices than the budget, the limit
//! is raised until it fits (a coarser level of detail) and the layer says so; when not even the
//! root fits, nothing is drawn and the layer says so. The view never goes past its budget.
//!
//! **Reads.** The layer asks for the items of the chosen nodes it does not hold, a few at a time
//! ([`Tiled::plan`]): the root first (a coarse picture of the whole at once), then a surface's
//! nearest first, a cloud's coarser first and of one level nearest first. The host runs the reads
//! off its UI thread and gives the answers back ([`Tiled::take`]). While a node is on its way the
//! layer draws what it holds of that part: the node's children when it holds them (finer, from a
//! nearer view; such a node is read last), else its nearest held ancestor (coarser). Of a surface
//! it never draws both a node and one of its ancestors; the points of a node are points of the nodes
//! below it, so a cloud draws the held parts over the coarser level. A tile the view no longer
//! draws stays held while the budget has room, so turning back draws it at once; the tiles held
//! longest unused go first when the budget is full. A late answer (for a tree the layer no longer shows,
//! [`Tiled::generation`]) is dropped, and an answer for a node the view no longer wants never
//! replaces what the view draws now.
//!
//! **Picks** of a surface read the stored faces, never the level drawn: a leaf of the tree holds its
//! stored faces as stored. A pick meets the held leaves along its ray ([`Tiled::stored_hit`]); the
//! leaves before its hit that the layer does not hold are read first ([`Tiled::want_for_pick`]),
//! held until the pick ends beside what the view draws. A pick on a cloud takes a drawn point,
//! which is a stored point at every level ([`ItemKind::LevelPoint`]).
//!
//! **Colours.** The display mode colours the nodes of a cloud as they come; a height scale is that
//! of the root, an even sample of the whole cloud, so it does not change with the camera.
//!
//! **The GPU** holds the drawn tiles only, each in a buffer of its own keyed by its node
//! ([`Layer::batch_key`]), so a change of the cut uploads the new tiles and frees the old ones. Their
//! anchor is the middle of the tree ([`Layer::anchor`]), so a tile once uploaded stays good.
//!
//! Until the engine has made the tree (the first view of a surface), the layer holds the even
//! sample of the stored faces that the paged read gives (`crate::products`), and says so. A cloud
//! has its octree from its stage; one made without it is not drawn by this layer.

use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::path::Path;

use parallaxcraft_commands::view::{CutPlane, PointColour, ShownProduct, ViewCamera};
use parallaxcraft_commands::{CloudLevels, Query, QueryResult, Status, SurfaceTiles};

use crate::layer::{Geometry, ItemKind, Layer, Legend, Topology, Vertex};
use crate::products::{Colouring, NOT_OBSERVED, points_geometry};

/// The most pixels the error of a drawn node of a surface may span on the screen (see the module
/// document).
pub const PIXEL_ERROR: f64 = 2.0;

/// The most pixels between the points of a drawn node of a cloud: the cell of its sample grid on
/// the screen (see the module document). Measured on the phone-28 cloud at 1/2 (8.2 million points,
/// 1600 by 1000, four views from far to inside; `cloud_levels_phone28`): at 1 px the view covers
/// 99.7 to 100 % of the pixels that all the points cover, at 2 px 91 to 100 %, and 0.5 px draws up
/// to 3.6 times the points of 1 px for at most 0.3 % more.
pub const POINT_SPACING: f64 = 1.0;

/// The reads a layer keeps in flight.
pub const READS_IN_FLIGHT: usize = 4;

/// The generations of the trees of all layers: unique in the process, so an answer for a layer
/// that was hidden and shown again, or for its tree before, is never taken.
static GENERATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let n = dot(a, a).sqrt();
    (n.is_finite() && n > 0.0).then(|| [a[0] / n, a[1] / n, a[2] / n])
}

/// What the eye sees: the view frustum in the frame of the layers, in `f64`, the pixels a unit
/// spans at unit distance, and the section cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight {
    pub eye: [f64; 3],
    /// The planes of the frustum: a point `p` is inside when `dot(p - eye, n) >= d` for each.
    planes: [([f64; 3], f64); 6],
    /// Pixels per unit of length at distance 1.
    pixels: f64,
    near: f64,
    cut: Option<CutPlane>,
}

impl Sight {
    /// The sight of `camera` in a viewport of `viewport` pixels (width, height), with its near
    /// and far distances and the section cut; none for a degenerate camera or viewport.
    pub fn new(
        camera: &ViewCamera,
        viewport: [f32; 2],
        near: f64,
        far: f64,
        cut: Option<&CutPlane>,
    ) -> Option<Self> {
        let forward = unit(sub(camera.target, camera.eye))?;
        let right = unit(cross(forward, camera.up))?;
        let up = cross(right, forward);
        let (w, h) = (f64::from(viewport[0]), f64::from(viewport[1]));
        let tan_v = (camera.fov_deg.to_radians() / 2.0).tan();
        if !(tan_v.is_finite() && tan_v > 0.0 && w > 0.0 && h > 0.0 && near > 0.0 && far > near) {
            return None;
        }
        let tan_h = tan_v * w / h;
        let side = |axis: [f64; 3], tan: f64, sign: f64| {
            (std::array::from_fn(|k| forward[k] * tan + sign * axis[k]), 0.0)
        };
        let planes = [
            (forward, near),
            (forward.map(|v| -v), -far),
            side(up, tan_v, -1.0),
            side(up, tan_v, 1.0),
            side(right, tan_h, -1.0),
            side(right, tan_h, 1.0),
        ];
        let cut = cut.and_then(|c| c.checked());
        Some(Self { eye: camera.eye, planes, pixels: h / (2.0 * tan_v), near, cut })
    }

    /// Whether any part of the box from `lo` to `hi` can be seen: not wholly outside one plane of
    /// the frustum, nor wholly on the hidden side of the cut.
    pub fn sees(&self, lo: [f64; 3], hi: [f64; 3]) -> bool {
        let corners: [[f64; 3]; 8] = std::array::from_fn(|i| {
            [
                if i & 1 == 0 { lo[0] } else { hi[0] },
                if i & 2 == 0 { lo[1] } else { hi[1] },
                if i & 4 == 0 { lo[2] } else { hi[2] },
            ]
        });
        let outside = |(n, d): &([f64; 3], f64)| corners.iter().all(|c| dot(sub(*c, self.eye), *n) < *d);
        if self.planes.iter().any(outside) {
            return false;
        }
        self.cut.is_none_or(|cut| corners.iter().any(|c| cut.keeps(*c)))
    }

    /// The distance from the eye to the nearest point of the box (0 inside it).
    pub fn distance(&self, lo: [f64; 3], hi: [f64; 3]) -> f64 {
        let d: [f64; 3] = std::array::from_fn(|k| (lo[k] - self.eye[k]).max(self.eye[k] - hi[k]).max(0.0));
        dot(d, d).sqrt()
    }

    /// The pixels a length `size` spans at `distance` (at least the near distance).
    pub fn span(&self, size: f64, distance: f64) -> f64 {
        size * self.pixels / distance.max(self.near)
    }
}

/// The `t` (at least 0) where `ray` enters the box `lo`–`hi`; none when it misses the box.
fn box_entry(ray: &crate::gizmo::Ray, lo: [f64; 3], hi: [f64; 3]) -> Option<f64> {
    let (mut near, mut far) = (0.0f64, f64::INFINITY);
    for k in 0..3 {
        if ray.dir[k] == 0.0 {
            if ray.origin[k] < lo[k] || ray.origin[k] > hi[k] {
                return None;
            }
            continue;
        }
        let (a, b) = ((lo[k] - ray.origin[k]) / ray.dir[k], (hi[k] - ray.origin[k]) / ray.dir[k]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    (near <= far).then_some(near)
}

/// A node of a tree of levels of detail, as the level rule sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// A box that holds what it draws and its descendants' boxes.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// The finer nodes of its part, each a later node; none for a leaf (the stored items).
    pub children: Vec<u32>,
    /// The size of the detail it shows, in model units: 0 for a leaf, else at least its children's.
    pub error: f64,
    /// The vertices it is drawn with.
    pub vertices: u64,
}

/// The tree of levels of detail of a product: node 0 is the root.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub nodes: Vec<Node>,
    /// The items of the stored product (faces, points).
    pub stored: u64,
}

impl From<SurfaceTiles> for Tree {
    fn from(t: SurfaceTiles) -> Self {
        let nodes = t.nodes.into_iter().map(|n| Node {
            lo: n.lo,
            hi: n.hi,
            children: n.children.map_or_else(Vec::new, |c| c.to_vec()),
            error: n.error,
            vertices: n.faces.saturating_mul(3),
        });
        Self { nodes: nodes.collect(), stored: t.stored_faces }
    }
}

impl From<CloudLevels> for Tree {
    fn from(t: CloudLevels) -> Self {
        let nodes = t.nodes.into_iter().map(|n| Node {
            lo: n.lo,
            hi: n.hi,
            children: n.children,
            error: n.error,
            vertices: n.points,
        });
        Self { nodes: nodes.collect(), stored: t.stored_points }
    }
}

/// What a tree holds the levels of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Surface,
    Cloud,
}

impl Kind {
    /// The most pixels the error of a drawn node may span.
    fn pixels(self) -> f64 {
        match self {
            Kind::Surface => PIXEL_ERROR,
            Kind::Cloud => POINT_SPACING,
        }
    }

    /// The vertices an item is drawn with.
    fn per_item(self) -> u64 {
        match self {
            Kind::Surface => 3,
            Kind::Cloud => 1,
        }
    }

    /// The product and its items, in the words of the view.
    fn words(self) -> [&'static str; 2] {
        match self {
            Kind::Surface => ["surface", "faces"],
            Kind::Cloud => ["dense cloud", "points"],
        }
    }
}

/// The nodes a view draws of a tree ([`choose`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// The nodes, nearest first.
    pub nodes: Vec<u32>,
    pub vertices: u64,
    /// The pixel limit of the cut.
    pub limit: f64,
    /// The limit was raised above the one asked for, to fit the budget.
    pub coarser: bool,
    /// Not even the coarsest cut, the root, fits: nothing is drawn.
    pub short: bool,
}

/// The nodes of a tree that `sight` needs at the pixel limit `pixels` within `budget` vertices (see
/// the module document).
pub fn choose(nodes: &[Node], sight: &Sight, pixels: f64, budget: u64) -> Choice {
    let seen = |i: u32| {
        let n = nodes.get(i as usize).filter(|n| sight.sees(n.lo, n.hi))?;
        let distance = sight.distance(n.lo, n.hi);
        let span = if n.children.is_empty() { 0.0 } else { sight.span(n.error, distance) };
        Some(Seen { span, distance, node: i, vertices: n.vertices })
    };
    let mut choice = Choice { limit: pixels, ..Choice::default() };
    let Some(root) = seen(0) else { return choice };
    if root.vertices > budget {
        return Choice { limit: f64::INFINITY, coarser: true, short: true, ..choice };
    }
    choice.vertices = root.vertices;
    // The node whose error spans the most pixels opens first, so the cut reached at any moment is
    // the cut at the span of the next one: the first that has no room sets the limit.
    let mut open = BinaryHeap::from([root]);
    while let Some(top) = open.peek().filter(|top| top.span > pixels) {
        let below = &nodes[top.node as usize].children;
        let children: Vec<Seen> = below.iter().filter(|c| **c > top.node).filter_map(|c| seen(*c)).collect();
        let added = children.iter().fold(0u64, |sum, c| sum.saturating_add(c.vertices));
        let vertices = (choice.vertices - top.vertices).saturating_add(added);
        if vertices > budget {
            choice.limit = top.span;
            choice.coarser = true;
            break;
        }
        choice.vertices = vertices;
        open.pop();
        open.extend(children);
    }
    let mut found = open.into_vec();
    found.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.node.cmp(&b.node)));
    choice.nodes = found.into_iter().map(|s| s.node).collect();
    choice
}

/// A node that [`choose`] sees: in the order of the pixels its error spans, then the earlier node.
struct Seen {
    span: f64,
    distance: f64,
    node: u32,
    vertices: u64,
}

impl Ord for Seen {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.span.total_cmp(&other.span).then(other.node.cmp(&self.node))
    }
}

impl PartialOrd for Seen {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Seen {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Seen {}

/// The faces of a node's answer as triangles, each vertex in its colour or in [`NOT_OBSERVED`].
pub fn node_geometry(result: &QueryResult) -> Geometry {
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
    // The normals of this node's faces: the shaded mode lights the level drawn.
    Geometry::plain(Topology::Triangles, vertices).with_normals()
}

/// What a tiled layer draws now, for reports and tests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TileReport {
    /// The items (faces, points) of the stored product.
    pub stored: u64,
    /// The items drawn, of the tiles drawn.
    pub drawn: u64,
    pub drawn_vertices: u64,
    /// The vertices the layer holds (drawn or kept).
    pub held_vertices: u64,
    /// The drawn tiles and their items by their depth in the tree (0: the root).
    pub depths: BTreeMap<u32, (u32, u64)>,
    /// The drawn tiles that are leaves (the stored items).
    pub leaves: u32,
    /// The chosen tiles not held yet.
    pub missing: u32,
    pub coarser: bool,
    pub short: bool,
}

/// A tile held and not drawn.
struct Kept {
    geometry: Geometry,
    /// When it was last drawn, or read (plan count).
    used: u64,
}

/// What an answer about the tree of a layer gave ([`Tiled::take_tree`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeAnswer {
    /// The engine is still making it: ask again soon.
    Making,
    /// The layer draws by it from now on.
    Taken,
    /// There is none, and why; the layer says so.
    Refused(String),
}

/// A product drawn by its tree of levels of detail: a surface or a dense cloud.
pub struct Tiled {
    kind: Kind,
    shown: ShownProduct,
    /// The tree, once the engine has given it.
    tree: Option<Tree>,
    parent: Vec<u32>,
    depth: Vec<u32>,
    /// New at each tree, unique in the process: an answer of another generation is dropped.
    generation: u64,
    /// The even sample of a surface's stored faces, drawn until the tree is there.
    sample: Vec<Geometry>,
    sample_less: Option<String>,
    /// The positions of the root of a cloud, an even sample of all of it: they frame the cloud and
    /// give its height scale, whatever the view draws.
    root: Vec<[f64; 3]>,
    /// How the points of a cloud are coloured.
    colouring: Colouring,
    /// The drawn tiles and their nodes, and the place of each node in them.
    drawn: Vec<Geometry>,
    drawn_nodes: Vec<u32>,
    drawn_at: HashMap<u32, usize>,
    /// The tiles held and not drawn.
    kept: HashMap<u32, Kept>,
    plans: u64,
    asked: HashSet<u32>,
    /// The nodes that could not be read: not asked again.
    refused: HashSet<u32>,
    /// The leaves a pick waits for (read first, never let go while it waits).
    picks: Vec<u32>,
    /// The chosen nodes of the last plan, also as a set, and its budget.
    choice: Choice,
    chosen: HashSet<u32>,
    budget: u64,
    /// Why a read failed.
    failed: Option<String>,
}

impl std::fmt::Debug for Tiled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tiled")
            .field("product", &self.shown)
            .field("generation", &self.generation)
            .field("drawn", &self.drawn_nodes.len())
            .finish_non_exhaustive()
    }
}

impl Tiled {
    /// A surface drawn by its display tree (`surface.tiles`).
    pub fn surface(shown: ShownProduct) -> Self {
        Self::new(Kind::Surface, shown)
    }

    /// A dense cloud drawn by its octree (`cloud.levels`).
    pub fn cloud(shown: ShownProduct) -> Self {
        Self::new(Kind::Cloud, shown)
    }

    fn new(kind: Kind, shown: ShownProduct) -> Self {
        Self {
            kind,
            shown,
            tree: None,
            parent: Vec::new(),
            depth: Vec::new(),
            generation: 0,
            sample: Vec::new(),
            sample_less: None,
            root: Vec::new(),
            colouring: Colouring::default(),
            drawn: Vec::new(),
            drawn_nodes: Vec::new(),
            drawn_at: HashMap::new(),
            kept: HashMap::new(),
            plans: 0,
            asked: HashSet::new(),
            refused: HashSet::new(),
            picks: Vec::new(),
            choice: Choice::default(),
            chosen: HashSet::new(),
            budget: 0,
            failed: None,
        }
    }

    /// The layer draws a dense cloud.
    pub fn is_cloud(&self) -> bool {
        self.kind == Kind::Cloud
    }

    /// The query of its tree (no `node`), or of the items of one node of it.
    pub fn query(&self, project: &Path, node: Option<u32>) -> Query {
        let (project, product) = (project.to_path_buf(), self.shown.header.clone());
        match self.kind {
            Kind::Surface => Query::SurfaceTiles { project, surface: product, node },
            Kind::Cloud => Query::CloudLevels { project, cloud: product, node },
        }
    }

    /// Takes the answer about its tree ([`Tiled::query`] with no node); a tree that cannot be had
    /// is said by the layer.
    pub fn take_tree(&mut self, result: QueryResult) -> TreeAnswer {
        let tree = match (self.kind, result.surface_tiles, result.cloud_levels) {
            _ if result.status != Status::Ok => None,
            (Kind::Surface, Some(t), _) if t.making => return TreeAnswer::Making,
            (Kind::Surface, Some(t), _) => Some(Tree::from(*t)),
            (Kind::Cloud, _, Some(t)) => Some(Tree::from(*t)),
            _ => None,
        };
        if tree.is_some_and(|t| self.set_tree(t)) {
            return TreeAnswer::Taken;
        }
        let why = if result.reasons.is_empty() { "no levels".into() } else { result.reasons.join("; ") };
        self.failed = Some(format!("the levels of detail cannot be read: {why}"));
        TreeAnswer::Refused(why)
    }

    /// The layer has its tree.
    pub fn has_tree(&self) -> bool {
        self.tree.is_some()
    }

    /// The generation of its tree: an answer is given back with the generation it was asked in.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Takes the tree `tree`; an empty one is not taken. Whatever the layer held of another tree
    /// goes.
    fn set_tree(&mut self, tree: Tree) -> bool {
        if tree.nodes.is_empty() {
            return false;
        }
        let n = tree.nodes.len();
        let mut parent = vec![u32::MAX; n];
        for (i, node) in tree.nodes.iter().enumerate() {
            for c in &node.children {
                if let Some(p) = parent.get_mut(*c as usize) {
                    *p = i as u32;
                }
            }
        }
        let mut depth = vec![0u32; n];
        for i in 0..n {
            // Children come after their parent: its depth is known.
            if let Some(p) = parent.get(i).filter(|p| (**p as usize) < i) {
                depth[i] = depth[*p as usize] + 1;
            }
        }
        self.tree = Some(tree);
        self.parent = parent;
        self.depth = depth;
        self.generation = GENERATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.root.clear();
        self.drawn.clear();
        self.drawn_nodes.clear();
        self.drawn_at.clear();
        self.kept.clear();
        self.asked.clear();
        self.refused.clear();
        self.choice = Choice::default();
        self.chosen.clear();
        self.failed = None;
        true
    }

    fn nodes(&self) -> &[Node] {
        self.tree.as_ref().map_or(&[], |t| t.nodes.as_slice())
    }

    fn held(&self, i: u32) -> bool {
        self.kept.contains_key(&i) || self.drawn_at.contains_key(&i)
    }

    fn held_cost(&self, i: u32) -> u64 {
        self.held_geometry(i).map_or(0, |g| g.vertices.len() as u64)
    }

    /// The ancestors of node `i`, its parent first.
    fn ancestors(&self, i: u32) -> impl Iterator<Item = u32> + '_ {
        let parent = |n: u32| self.parent.get(n as usize).copied().filter(|p| *p != u32::MAX);
        std::iter::successors(parent(i), move |n| parent(*n))
    }

    /// Adds to `out` the held nodes that draw the part of node `i`: itself, else those of its
    /// children (`levels` levels at most). Gives whether they draw all of it.
    fn cover(&self, i: u32, levels: u32, out: &mut Vec<u32>) -> bool {
        if self.held(i) {
            out.push(i);
            return true;
        }
        let Some(n) = self.nodes().get(i as usize).filter(|n| levels > 0 && !n.children.is_empty()) else {
            return false;
        };
        // Every child adds what it holds, also after one that is not held.
        let mut whole = true;
        for c in &n.children {
            whole &= self.cover(*c, levels - 1, out);
        }
        whole
    }

    /// Chooses what the view draws of the tree for `sight` within `budget` vertices, draws what
    /// it holds of it, and gives the nodes to read next (at most `reads` in flight with those
    /// already asked; see the module document for their order). Before the tree is there it gives
    /// none.
    pub fn plan(&mut self, sight: &Sight, budget: u64, reads: usize) -> Vec<u32> {
        if self.tree.is_none() {
            return Vec::new();
        }
        self.plans += 1;
        self.budget = budget;
        let choice = choose(self.nodes(), sight, self.kind.pixels(), budget);
        let mut drawn: Vec<u32> = Vec::new();
        let mut used = 0u64;
        let mut missing = Vec::new();
        // The nodes whose finer nodes, held from a nearer view, draw their part meanwhile.
        let mut finer = Vec::new();
        let mut cover = Vec::new();
        for &w in &choice.nodes {
            cover.clear();
            let whole = self.cover(w, 2, &mut cover);
            let c: u64 = cover.iter().map(|n| self.held_cost(*n)).sum();
            // The points held of a part can be drawn over a coarser level of it; faces cannot.
            let fits = (whole || self.is_cloud()) && used.saturating_add(c) <= budget;
            if fits {
                used += c;
                drawn.extend(&cover);
            }
            if !(whole && fits) {
                missing.push(w);
            } else if !self.held(w) {
                finer.push(w);
            }
        }
        // A part on its way is drawn by its nearest held ancestor while the budget has room. An
        // ancestor's faces draw the whole of its part, so what it covers is not drawn twice.
        let mut on: HashSet<u32> = drawn.iter().copied().collect();
        for &w in &missing {
            let Some(a) = self.ancestors(w).find(|a| self.held(*a)).filter(|a| !on.contains(a)) else {
                continue;
            };
            let covered = |d: u32| !self.is_cloud() && self.ancestors(d).any(|b| b == a);
            if !self.is_cloud() && self.ancestors(a).any(|b| on.contains(&b)) {
                continue;
            }
            let freed: u64 = drawn.iter().filter(|d| covered(**d)).map(|d| self.held_cost(*d)).sum();
            let c = self.held_cost(a);
            if (used - freed).saturating_add(c) <= budget {
                if freed > 0 {
                    drawn.retain(|d| !covered(*d));
                    on = drawn.iter().copied().collect();
                }
                used = used - freed + c;
                drawn.push(a);
                on.insert(a);
            }
        }
        self.set_drawn(drawn);
        if self.choice.nodes != choice.nodes {
            self.chosen = choice.nodes.iter().copied().collect();
        }
        self.choice = choice;
        self.trim();
        // The leaves a pick waits for first, then the root while nothing is held (it draws the
        // whole product at once, and a cloud takes its height scale from it, so there it comes
        // alone), then the missing nodes, last those that finer nodes draw meanwhile: a view that
        // goes away comes down to what the screen needs.
        let open = |n: &u32| !self.asked.contains(n) && !self.refused.contains(n);
        let mut asks: Vec<u32> = self.picks.iter().copied().filter(|n| !self.held(*n) && open(n)).collect();
        let nothing = self.kept.is_empty() && self.drawn.is_empty();
        if nothing && self.nodes()[0].vertices <= budget && open(&0) && !asks.contains(&0) {
            asks.push(0);
        }
        if !(nothing && self.is_cloud()) {
            if self.is_cloud() {
                missing.sort_by_key(|n| self.depth[*n as usize]);
            }
            let more: Vec<u32> =
                missing.into_iter().chain(finer).filter(|w| open(w) && !asks.contains(w)).collect();
            asks.extend(more);
        }
        asks.truncate(reads.saturating_sub(self.asked.len()));
        self.asked.extend(asks.iter().copied());
        asks
    }

    /// Makes `nodes` the drawn tiles (moving their geometry; the others are kept).
    fn set_drawn(&mut self, nodes: Vec<u32>) {
        if nodes == self.drawn_nodes {
            return;
        }
        for (n, geometry) in self.drawn_nodes.drain(..).zip(self.drawn.drain(..)) {
            self.kept.insert(n, Kept { geometry, used: self.plans });
        }
        for n in nodes {
            if let Some(k) = self.kept.remove(&n) {
                self.drawn.push(k.geometry);
                self.drawn_nodes.push(n);
            }
        }
        self.place();
        if !self.drawn.is_empty() {
            self.sample.clear();
        }
    }

    /// Notes the place of each drawn node.
    fn place(&mut self) {
        self.drawn_at = self.drawn_nodes.iter().copied().zip(0..).collect();
    }

    /// Takes the height scale of a cloud from its root when the mode needs one.
    fn scale(&mut self) {
        if self.colouring.wants_heights() && !self.root.is_empty() {
            self.colouring.scale_by(self.root.iter().copied());
        }
    }

    /// Colours every point held again.
    fn paint(&mut self) {
        let kept = self.kept.values_mut().map(|k| &mut k.geometry);
        self.drawn.iter_mut().chain(kept).for_each(|g| self.colouring.paint(g));
    }

    /// Takes the answer for node `node` asked in `generation`. An answer of another generation is
    /// dropped; one the layer has no room for without letting go of a drawn tile is dropped unless
    /// the view wants the node now. Gives whether the layer took it (the host draws again).
    pub fn take(&mut self, generation: u64, node: u32, result: &QueryResult) -> bool {
        if generation != self.generation {
            return false;
        }
        self.asked.remove(&node);
        if result.status != Status::Ok {
            let [product, _] = self.kind.words();
            self.failed =
                Some(format!("a part of the {product} cannot be read: {}", result.reasons.join("; ")));
            self.refused.insert(node);
            return false;
        }
        if self.held(node) || self.nodes().get(node as usize).is_none() {
            return false;
        }
        let mut geometry = match self.kind {
            Kind::Surface => node_geometry(result),
            Kind::Cloud => points_geometry(result, ItemKind::LevelPoint),
        };
        let again = self.colouring.note(&geometry);
        if node == 0 && self.is_cloud() {
            self.root = geometry.vertices.iter().map(|v| v.position).collect();
            self.scale();
        }
        self.colouring.paint(&mut geometry);
        self.kept.insert(node, Kept { geometry, used: self.plans });
        if again {
            self.paint();
        }
        self.trim();
        self.held(node) || !self.wants(node)
    }

    /// Whether the view draws node `n` now, or a pick waits for it.
    fn wants(&self, n: u32) -> bool {
        self.chosen.contains(&n) || self.picks.contains(&n)
    }

    /// The vertices held, drawn or kept.
    fn held_vertices(&self) -> u64 {
        let kept = self.kept.values().map(|k| &k.geometry);
        self.drawn.iter().chain(kept).map(|g| g.vertices.len() as u64).sum()
    }

    /// Lets tiles go until the layer holds at most its budget: first the kept tiles the view does
    /// not want now, those unused longest first; then the drawn stand-ins; never a tile the view
    /// wants (what it wants fits the budget).
    fn trim(&mut self) {
        let mut over = self.held_vertices().saturating_sub(self.budget);
        if over == 0 {
            return;
        }
        let mut old: Vec<(u64, u32)> =
            self.kept.iter().filter(|(n, _)| !self.wants(**n)).map(|(n, k)| (k.used, *n)).collect();
        old.sort_unstable();
        for (_, n) in old {
            if over == 0 {
                return;
            }
            if let Some(k) = self.kept.remove(&n) {
                over = over.saturating_sub(k.geometry.vertices.len() as u64);
            }
        }
        let mut k = self.drawn_nodes.len();
        while over > 0 && k > 0 {
            k -= 1;
            if !self.wants(self.drawn_nodes[k]) {
                let g = self.drawn.remove(k);
                self.drawn_nodes.remove(k);
                over = over.saturating_sub(g.vertices.len() as u64);
            }
        }
        self.place();
    }

    /// The leaves `leaves` a pick needs, read first and held until the next call (an empty list
    /// ends the pick).
    pub fn want_for_pick(&mut self, leaves: Vec<u32>) {
        self.picks = leaves;
    }

    /// The leaves a pick waits for.
    pub fn picks(&self) -> &[u32] {
        &self.picks
    }

    /// Where `ray` meets the stored faces, on the kept side of the section `cut`: the nearest `t`
    /// on the held leaves its ray passes through, and the leaves it passes through that the layer
    /// does not hold, each with the `t` where the ray enters its box. Before the tree, the faces
    /// of the even sample.
    pub fn stored_hit(
        &self,
        ray: &crate::gizmo::Ray,
        cut: Option<&CutPlane>,
    ) -> (Option<f64>, Vec<(f64, u32)>) {
        if self.tree.is_none() {
            let hit = self
                .sample
                .iter()
                .filter_map(|g| crate::select::ray_faces(&g.vertices, ray, cut))
                .reduce(f64::min);
            return (hit, Vec::new());
        }
        let nodes = self.nodes();
        let mut best: Option<f64> = None;
        let mut missing = Vec::new();
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            let Some(n) = nodes.get(i as usize) else { continue };
            let Some(enter) = box_entry(ray, n.lo, n.hi) else { continue };
            if best.is_some_and(|b| enter > b) {
                continue;
            }
            if !n.children.is_empty() {
                stack.extend(&n.children);
                continue;
            }
            match self.held_geometry(i) {
                Some(g) => {
                    if let Some(t) = crate::select::ray_faces(&g.vertices, ray, cut) {
                        best = Some(best.map_or(t, |b| b.min(t)));
                    }
                }
                None => missing.push((enter, i)),
            }
        }
        missing.retain(|(t, _)| best.is_none_or(|b| *t <= b));
        missing.sort_by(|a, b| a.0.total_cmp(&b.0));
        (best, missing)
    }

    fn held_geometry(&self, i: u32) -> Option<&Geometry> {
        self.kept.get(&i).map(|k| &k.geometry).or_else(|| self.drawn.get(*self.drawn_at.get(&i)?))
    }

    /// The drawn nodes.
    pub fn drawn_nodes(&self) -> &[u32] {
        &self.drawn_nodes
    }

    /// What the layer draws now.
    pub fn report(&self) -> TileReport {
        let mut depths: BTreeMap<u32, (u32, u64)> = BTreeMap::new();
        let mut leaves = 0;
        let mut drawn_vertices = 0;
        for (n, g) in self.drawn_nodes.iter().zip(&self.drawn) {
            let vertices = g.vertices.len() as u64;
            let at = depths.entry(self.depth.get(*n as usize).copied().unwrap_or(0)).or_default();
            *at = (at.0 + 1, at.1 + vertices / self.kind.per_item());
            leaves += u32::from(self.nodes().get(*n as usize).is_some_and(|n| n.children.is_empty()));
            drawn_vertices += vertices;
        }
        TileReport {
            stored: self.tree.as_ref().map_or(0, |t| t.stored),
            drawn: drawn_vertices / self.kind.per_item(),
            drawn_vertices,
            held_vertices: self.held_vertices(),
            depths,
            leaves,
            missing: self.choice.nodes.iter().filter(|n| !self.drawn_at.contains_key(n)).count() as u32,
            coarser: self.choice.coarser,
            short: self.choice.short,
        }
    }
}

impl Layer for Tiled {
    fn product(&self) -> &ShownProduct {
        &self.shown
    }

    fn geometry(&self) -> &[Geometry] {
        if self.drawn.is_empty() { &self.sample } else { &self.drawn }
    }

    /// The box of the whole product, whatever the view draws of it: the root's box of a surface,
    /// the points of the root of a cloud (its box is a cube, wider than the cloud).
    fn outline(&self) -> Box<dyn Iterator<Item = [f64; 3]> + '_> {
        match self.nodes().first() {
            Some(root) if !self.is_cloud() => Box::new([root.lo, root.hi].into_iter()),
            Some(_) => Box::new(self.root.iter().copied()),
            None => Box::new(self.sample.iter().flat_map(|g| &g.vertices).map(|v| v.position)),
        }
    }

    /// The middle of the root's box: it stays while the drawn tiles change.
    fn anchor(&self) -> Option<[f64; 3]> {
        match self.nodes().first() {
            Some(root) => Some(std::array::from_fn(|k| (root.lo[k] + root.hi[k]) / 2.0)),
            None => self.sample.iter().find_map(|g| g.vertices.first()).map(|v| v.position),
        }
    }

    fn shows_less(&self) -> Option<String> {
        let [product, items] = self.kind.words();
        let Some(tree) = &self.tree else {
            let why = self.failed.clone().unwrap_or_else(|| match self.kind {
                Kind::Surface => "the levels of detail of this surface are being made".into(),
                Kind::Cloud => "the levels of detail of this dense cloud are being read".into(),
            });
            return Some(match &self.sample_less {
                Some(less) => format!("{less}; {why}"),
                None => why,
            });
        };
        if let Some(failed) = &self.failed {
            return Some(failed.clone());
        }
        let drawn = || self.drawn.iter().map(|g| g.vertices.len() as u64).sum::<u64>() / self.kind.per_item();
        if self.choice.short {
            Some(format!(
                "the {product} is not drawn: its coarsest level of detail needs more than the memory of this machine has free"
            ))
        } else if self.choice.coarser {
            Some(format!(
                "the view draws a coarser level of detail than the screen needs: {} of {} {items} (the memory of this machine)",
                drawn(),
                tree.stored
            ))
        } else {
            None
        }
    }

    fn point_modes(&self) -> Vec<(PointColour, Option<String>)> {
        self.colouring.modes()
    }

    fn colour_points(&mut self, by: PointColour, up: [f64; 3]) {
        if self.colouring.set(by, up) {
            self.scale();
            self.paint();
        }
    }

    fn colour_key(&self) -> u64 {
        self.colouring.epoch
    }

    fn legend(&self) -> Option<Legend> {
        self.colouring.legend()
    }

    fn extend(&mut self, geometry: Geometry, less: Option<String>) {
        if self.tree.is_some() || self.is_cloud() {
            return;
        }
        if !geometry.vertices.is_empty() {
            self.sample.push(geometry);
        }
        if less.is_some() {
            self.sample_less = less;
        }
    }

    fn batch_key(&self, i: usize) -> Option<u64> {
        if self.drawn.is_empty() {
            return None;
        }
        self.drawn_nodes.get(i).map(|n| (self.generation << 32) | u64::from(*n))
    }

    fn tiles(&mut self) -> Option<&mut Tiled> {
        Some(self)
    }

    fn tiles_ref(&self) -> Option<&Tiled> {
        Some(self)
    }
}

/// How long a client with no window waits between two asks for what the engine is making.
pub(crate) const TREE_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// Reads the tree of `layer` through `ask` (a client with no window: the CLI, MCP), waiting while
/// the engine makes it; a tree that cannot be had is said by the layer, a surface keeping its even
/// sample.
pub fn read_tree(layer: &mut Tiled, project: &Path, ask: &mut dyn FnMut(Query) -> QueryResult) {
    while layer.take_tree(ask(layer.query(project, None))) == TreeAnswer::Making {
        std::thread::sleep(TREE_WAIT);
    }
}

/// Reads the root of the tree of `layer` through `ask` and draws it until a camera asks for more
/// ([`read_view`]): the whole product at its coarsest level, when `budget` vertices hold it.
pub fn read_root(layer: &mut Tiled, project: &Path, budget: u64, ask: &mut dyn FnMut(Query) -> QueryResult) {
    if layer.nodes().first().is_some_and(|root| root.vertices <= budget) {
        layer.budget = budget;
        layer.take(layer.generation(), 0, &ask(layer.query(project, Some(0))));
        layer.set_drawn(vec![0]);
    }
}

/// Reads through `ask` the tiles of `layer` that `sight` needs within `budget` vertices, until it
/// holds them all (a client with no window draws one finished frame); a read that fails ends the
/// reads, and the layer says so.
pub fn read_view(
    layer: &mut Tiled,
    project: &Path,
    sight: &Sight,
    budget: u64,
    ask: &mut dyn FnMut(Query) -> QueryResult,
) {
    let rounds = 2 * layer.nodes().len() + 8;
    for _ in 0..rounds {
        let asks = layer.plan(sight, budget, READS_IN_FLIGHT);
        if asks.is_empty() || layer.failed.is_some() {
            break;
        }
        let generation = layer.generation();
        for node in asks {
            layer.take(generation, node, &ask(layer.query(project, Some(node))));
        }
    }
    layer.plan(sight, budget, READS_IN_FLIGHT);
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::{CloudLevelNode, CloudPoint, SurfaceFace};

    use super::*;

    /// A flat display tree over the square from 0 to `size` in x and y at z 0: a complete binary
    /// tree of `depth` levels, split along x then y; a leaf holds `faces` faces, a parent half of
    /// its children's, with errors doubling toward the root.
    fn tree(size: f64, depth: u32, faces: u64) -> Tree {
        let mut nodes = Vec::new();
        fn add(nodes: &mut Vec<Node>, lo: [f64; 3], hi: [f64; 3], level: u32, depth: u32, faces: u64) {
            let me = nodes.len();
            let leaf = level == depth;
            nodes.push(Node {
                lo,
                hi,
                children: Vec::new(),
                error: if leaf { 0.0 } else { 0.1 * f64::from(1u32 << (depth - level)) },
                vertices: 3 * faces,
            });
            if !leaf {
                let axis = (level % 2) as usize;
                let mid = (lo[axis] + hi[axis]) / 2.0;
                let (mut h1, mut l2) = (hi, lo);
                h1[axis] = mid;
                l2[axis] = mid;
                let a = nodes.len() as u32;
                add(nodes, lo, h1, level + 1, depth, faces);
                let b = nodes.len() as u32;
                add(nodes, l2, hi, level + 1, depth, faces);
                nodes[me].children = vec![a, b];
            }
        }
        add(&mut nodes, [0.0, 0.0, 0.0], [size, size, 0.0], 0, depth, faces);
        Tree { nodes, stored: faces << depth }
    }

    /// The octree of a flat cloud over the square from 0 to 64: a node of level `l` is one of
    /// `2^l` by `2^l` squares and holds 16 points of a 4 by 4 grid over it; the leaves, at level
    /// `depth`, hold the stored points.
    fn octree(depth: u32) -> CloudLevels {
        let mut nodes = Vec::new();
        let start = |level: u32| ((1u32 << (2 * level)) - 1) / 3;
        for level in 0..=depth {
            let (n, side) = (1u32 << level, 64.0 / f64::from(1u32 << level));
            for (j, i) in (0..n).flat_map(|j| (0..n).map(move |i| (j, i))) {
                let lo = [f64::from(i) * side, f64::from(j) * side, -side / 2.0];
                let below = |a: u32, b: u32| start(level + 1) + (2 * j + b) * 2 * n + 2 * i + a;
                let leaf = level == depth;
                nodes.push(CloudLevelNode {
                    lo,
                    hi: lo.map(|v| v + side),
                    children: if leaf {
                        Vec::new()
                    } else {
                        vec![below(0, 0), below(1, 0), below(0, 1), below(1, 1)]
                    },
                    error: if leaf { 0.0 } else { side / 4.0 },
                    points: 16,
                });
            }
        }
        CloudLevels { stored_points: 16 << (2 * depth), nodes }
    }

    /// The points of node `n` of [`octree`], as high as they are far along x.
    fn points(tree: &CloudLevels, n: u32) -> QueryResult {
        let node = &tree.nodes[n as usize];
        let step = (node.hi[0] - node.lo[0]) / 4.0;
        let mut r = QueryResult::new("cloud.levels", Status::Ok);
        r.points = (0..16)
            .map(|k| {
                let x = node.lo[0] + f64::from(k % 4) * step;
                let y = node.lo[1] + f64::from(k / 4) * step;
                CloudPoint {
                    key: ItemKind::LevelPoint.key((x * 64.0) as u64 * 4096 + (y * 64.0) as u64),
                    position: [x, y, x],
                    normal: [0.0, 0.0, 1.0],
                    colour: Some([1, 2, 3]),
                    support: 3,
                }
            })
            .collect();
        r
    }

    /// The answer about the whole of `tree`.
    fn levels(tree: &CloudLevels) -> QueryResult {
        let mut r = QueryResult::new("cloud.levels", Status::Ok);
        r.cloud_levels = Some(Box::new(tree.clone()));
        r
    }

    fn above(x: f64, y: f64, height: f64) -> Sight {
        let camera = ViewCamera {
            eye: [x, y, height],
            target: [x, y + 1e-3, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 60.0,
        };
        Sight::new(&camera, [800.0, 600.0], height * 1e-3, height * 1e3, None).unwrap_or_else(|| panic!())
    }

    fn answer(faces: u64) -> QueryResult {
        let mut r = QueryResult::new("surface.tiles", Status::Ok);
        let face =
            SurfaceFace { positions: [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], colours: [None; 3] };
        r.faces = vec![face; faces as usize];
        r
    }

    /// Serves every read of a plan at once, as the host would over a few frames.
    fn settle(layer: &mut Tiled, sight: &Sight, budget: u64) {
        for _ in 0..64 {
            let asks = layer.plan(sight, budget, READS_IN_FLIGHT);
            if asks.is_empty() {
                break;
            }
            let generation = layer.generation();
            for n in asks {
                let faces = layer.nodes()[n as usize].vertices / 3;
                layer.take(generation, n, &answer(faces));
            }
        }
        layer.plan(sight, budget, READS_IN_FLIGHT);
    }

    fn shown() -> ShownProduct {
        ShownProduct { header: "ab".into(), kind: "surface".into(), frame: "component:0/internal".into() }
    }

    /// Over a surface of many tiles, from near and far and while the view moves, the layer never
    /// holds or draws more than its budget; a near view draws the stored faces under the eye and
    /// coarser tiles far off, with no note, and a budget too small for what the screen needs makes
    /// it draw a coarser level and say so.
    #[test]
    fn a_tiled_surface_stays_within_its_budget_and_says_when_it_draws_less() {
        let tiles = tree(100.0, 10, 1000);
        let mut layer = Tiled::surface(shown());
        assert!(layer.shows_less().is_some_and(|s| s.contains("being made")));
        assert!(layer.set_tree(tiles.clone()));
        let budget = 300_000;
        for (x, y, h) in [(50.0, 50.0, 2.0), (10.0, 90.0, 0.5), (50.0, 50.0, 400.0), (90.0, 5.0, 1.0)] {
            settle(&mut layer, &above(x, y, h), budget);
            let r = layer.report();
            assert!(r.held_vertices <= budget && r.drawn_vertices <= budget, "{r:?}");
            assert_eq!(r.missing, 0, "{r:?}");
        }
        // Looking over the surface toward its far corner: leaves near, coarser tiles far off.
        let camera = ViewCamera {
            eye: [5.0, 5.0, 1.0],
            target: [60.0, 60.0, 0.0],
            up: [0.0, 0.0, 1.0],
            fov_deg: 60.0,
        };
        let over = Sight::new(&camera, [800.0, 600.0], 0.01, 1000.0, None).unwrap_or_else(|| panic!());
        settle(&mut layer, &over, 10 * budget);
        let r = layer.report();
        assert!(r.leaves > 0 && r.depths.len() > 1 && !r.coarser, "{r:?}");
        assert_eq!(layer.shows_less(), None);
        // A wide view of the whole surface close up needs every leaf: past a small budget.
        let low = 3 * 1000 * 40;
        let wide = above(50.0, 50.0, 30.0);
        assert!(choose(&tiles.nodes, &wide, PIXEL_ERROR, u64::MAX).vertices > low);
        settle(&mut layer, &wide, low);
        let r = layer.report();
        assert!(r.coarser && r.drawn_vertices <= low && r.held_vertices <= low, "{r:?}");
        assert!(layer.shows_less().is_some_and(|s| s.contains("coarser level of detail")));
        // A budget below the root: nothing fits, and the layer says so.
        let c = choose(&tiles.nodes, &wide, PIXEL_ERROR, 10);
        assert!(c.short && c.nodes.is_empty());
    }

    /// A cloud of 1,048,576 points in a view that holds fewer: the root comes first and alone,
    /// then coarser nodes before finer ones; every level stays within the budget, the layer says
    /// when it draws a coarser level than the screen needs, and with room for what the screen needs
    /// it says nothing and draws stored points under the eye.
    #[test]
    fn a_tiled_cloud_stays_within_its_budget_and_says_when_it_draws_less() {
        let tree = octree(8);
        let mut layer = Tiled::cloud(shown());
        assert!(layer.shows_less().is_some_and(|s| s.contains("being read")));
        assert_eq!(layer.take_tree(levels(&tree)), TreeAnswer::Taken);
        let near = above(20.0, 20.0, 0.5);
        assert_eq!(layer.plan(&near, 100_000, READS_IN_FLIGHT), [0], "the root alone");
        assert!(layer.take(layer.generation(), 0, &points(&tree, 0)));
        let mut order = Vec::new();
        for budget in [100_000, 80, 200] {
            loop {
                let asks = layer.plan(&near, budget, READS_IN_FLIGHT);
                let r = layer.report();
                assert!(r.drawn_vertices <= budget && r.held_vertices <= budget, "{budget}: {r:?}");
                assert!(r.drawn > 0, "{budget}: a part on its way is drawn coarser");
                if asks.is_empty() {
                    break;
                }
                order.extend(asks.iter().map(|n| layer.depth[*n as usize]));
                let generation = layer.generation();
                for n in asks {
                    layer.take(generation, n, &points(&tree, n));
                    assert!(layer.report().held_vertices <= budget);
                }
            }
            let r = layer.report();
            assert_eq!(r.missing, 0, "{budget}: {r:?}");
            if budget == 100_000 {
                assert!(order.is_sorted(), "coarser nodes first: {order:?}");
                assert!(!r.coarser && r.leaves > 0, "{r:?}");
                assert_eq!(layer.shows_less(), None);
            } else {
                assert!(r.coarser, "{budget}: {r:?}");
                let less = layer.shows_less().unwrap_or_default();
                assert!(less.contains("coarser level of detail") && less.contains("of 1048576 points"));
            }
        }
    }

    /// A view that goes away from a cloud draws the finer nodes it holds only until the coarser
    /// ones the screen needs are read, not for as long as the budget holds them.
    #[test]
    fn a_view_that_goes_away_comes_down_to_what_the_screen_needs() {
        let tree = octree(5);
        let after = |heights: &[f64]| {
            let mut layer = Tiled::cloud(shown());
            layer.take_tree(levels(&tree));
            for height in heights {
                let sight = above(32.0, 32.0, *height);
                read_view(&mut layer, Path::new("p"), &sight, 1_000_000, &mut |q| match q {
                    Query::CloudLevels { node: Some(n), .. } => points(&tree, n),
                    _ => QueryResult::new("cloud.levels", Status::Refused),
                });
            }
            layer.report()
        };
        let (near, far, away) = (after(&[100.0]), after(&[2_000.0]), after(&[100.0, 2_000.0]));
        assert!(near.drawn > 2 * far.drawn, "{near:?} {far:?}");
        assert_eq!((away.drawn, away.missing), (far.drawn, 0), "{away:?}");
    }

    /// The nodes of a cloud take the display mode as they come, on the height scale of the whole
    /// cloud and not of the part drawn; a point has one key at every level; a node asked for an
    /// earlier tree or shown product is dropped, and one that cannot be read is said and not asked
    /// again.
    #[test]
    fn the_nodes_of_a_cloud_are_coloured_as_they_come_and_a_late_one_is_dropped() {
        let tree = octree(5);
        let mut layer = Tiled::cloud(shown());
        layer.colour_points(PointColour::Height, [0.0, 0.0, 1.0]);
        layer.take_tree(levels(&tree));
        let near = above(1.0, 1.0, 1.0);
        let old = layer.generation();
        layer.plan(&near, 10_000, READS_IN_FLIGHT);
        layer.take_tree(levels(&tree));
        assert!(!layer.take(old, 0, &points(&tree, 0)) && !layer.held(0), "a node of the tree before");
        for _ in 0..64 {
            let generation = layer.generation();
            for n in layer.plan(&near, 10_000, READS_IN_FLIGHT) {
                layer.take(generation, n, &points(&tree, n));
            }
        }
        assert!(!layer.drawn_nodes().contains(&0));
        let legend = layer.legend().unwrap_or_else(|| panic!());
        assert!(legend.low == 0.0 && legend.high == 48.0, "the heights of the root: {legend:?}");
        assert_eq!(layer.outline().map(|p| p[0]).fold(0.0, f64::max), 48.0, "the outline of the whole");
        let (anchor, epoch) = (layer.anchor(), layer.colour_key());
        let colours = |l: &Tiled| -> HashSet<[u8; 4]> {
            l.geometry().iter().flat_map(|g| &g.vertices).map(|v| v.colour).collect()
        };
        assert!(!colours(&layer).contains(&[1, 2, 3, 255]), "coloured by height");
        layer.colour_points(PointColour::Colour, [0.0, 0.0, 1.0]);
        assert_eq!(colours(&layer), HashSet::from([[1, 2, 3, 255]]));
        assert!(layer.colour_key() != epoch && layer.anchor() == anchor);
        // The corner point of the root is the corner point of the leaf there, by the same key.
        let key = |l: &Tiled, n: u32| l.held_geometry(n).and_then(|g| g.items.id(0));
        let leaf = layer.drawn_nodes().iter().copied().find(|n| tree.nodes[*n as usize].lo[..2] == [0.0; 2]);
        assert!(key(&layer, 0).is_some() && key(&layer, 0) == leaf.and_then(|n| key(&layer, n)));

        let far = above(50.0, 50.0, 1.0);
        let asks = layer.plan(&far, 10_000, READS_IN_FLIGHT);
        let mut broken = QueryResult::new("cloud.levels", Status::Failed);
        broken.reasons.push("no such block".into());
        layer.take(layer.generation(), asks[0], &broken);
        assert!(layer.shows_less().is_some_and(|s| s.contains("no such block")));
        assert!(!layer.plan(&far, 10_000, 64).contains(&asks[0]));
    }

    /// An answer asked for an earlier tree is dropped; an answer for a node the view no longer
    /// draws is kept aside, never drawn in place of what the view wants now; the tiles behind the
    /// eye or on the hidden side of the cut are not chosen.
    #[test]
    fn a_stale_answer_is_dropped_and_hidden_tiles_are_not_drawn() {
        let tiles = tree(100.0, 6, 1000);
        let mut layer = Tiled::surface(shown());
        layer.set_tree(tiles.clone());
        let sight = above(20.0, 20.0, 1.0);
        let asks = layer.plan(&sight, u64::MAX, READS_IN_FLIGHT);
        let old = layer.generation();
        layer.set_tree(tiles.clone());
        assert!(!layer.take(old, asks[0], &answer(1000)), "an answer of the tree before");
        settle(&mut layer, &sight, u64::MAX);
        let near = layer.drawn_nodes().to_vec();
        // The view moves away; a late answer for a node of the old view comes.
        let far = above(80.0, 80.0, 1.0);
        let asks = layer.plan(&far, u64::MAX, READS_IN_FLIGHT);
        let late = (0..tiles.nodes.len() as u32)
            .find(|n| !layer.held(*n) && !layer.choice.nodes.contains(n) && !asks.contains(n));
        if let Some(late) = late {
            layer.take(layer.generation(), late, &answer(1000));
            layer.plan(&far, u64::MAX, READS_IN_FLIGHT);
            assert!(!layer.drawn_nodes().contains(&late));
        }
        assert!(near.iter().all(|n| !layer.choice.nodes.contains(n) || layer.drawn_nodes().contains(n)));
        // The inside view looking along +x from the middle: the tiles behind it are not chosen.
        let camera = ViewCamera {
            eye: [50.0, 50.0, 0.5],
            target: [60.0, 50.0, 0.0],
            up: [0.0, 0.0, 1.0],
            fov_deg: 60.0,
        };
        let sight = Sight::new(&camera, [800.0, 600.0], 0.01, 1000.0, None).unwrap_or_else(|| panic!());
        let c = choose(&tiles.nodes, &sight, PIXEL_ERROR, u64::MAX);
        assert!(!c.nodes.is_empty() && c.nodes.iter().all(|n| tiles.nodes[*n as usize].hi[0] > 50.0));
        let cut = CutPlane { point: [70.0, 0.0, 0.0], normal: [1.0, 0.0, 0.0] };
        let sight = Sight::new(&camera, [800.0, 600.0], 0.01, 1000.0, Some(&cut)).unwrap_or_else(|| panic!());
        let c = choose(&tiles.nodes, &sight, PIXEL_ERROR, u64::MAX);
        assert!(!c.nodes.is_empty() && c.nodes.iter().all(|n| tiles.nodes[*n as usize].hi[0] >= 70.0));
    }

    /// The stored faces of a node of [`tree`]: its box at z 0 for a leaf; a coarse node draws it at
    /// z 1 (a level that is not the stored surface).
    fn square(tiles: &Tree, n: u32) -> QueryResult {
        let node = &tiles.nodes[n as usize];
        let z = if node.children.is_empty() { 0.0 } else { 1.0 };
        let [a, b] = [node.lo, node.hi];
        let p = |x: f64, y: f64| [x, y, z];
        let mut r = QueryResult::new("surface.tiles", Status::Ok);
        r.faces =
            [[p(a[0], a[1]), p(b[0], a[1]), p(b[0], b[1])], [p(a[0], a[1]), p(b[0], b[1]), p(a[0], b[1])]]
                .into_iter()
                .map(|positions| SurfaceFace { positions, colours: [None; 3] })
                .collect();
        r
    }

    /// A pick on a surface drawn by a coarse level meets the stored faces, never the level drawn:
    /// it first names the leaf under the pointer that the layer does not hold; once read, the hit
    /// is on the stored surface; a leaf held for a pick is not let go while the pick waits.
    #[test]
    fn a_pick_meets_the_stored_faces_not_the_level_drawn() {
        let tiles = tree(100.0, 4, 2);
        let mut layer = Tiled::surface(shown());
        layer.set_tree(tiles.clone());
        let far = above(50.0, 50.0, 1.0e5);
        for _ in 0..8 {
            let generation = layer.generation();
            for n in layer.plan(&far, u64::MAX, READS_IN_FLIGHT) {
                layer.take(generation, n, &square(&tiles, n));
            }
        }
        assert_eq!(layer.drawn_nodes(), [0], "far off, the root draws the surface");
        let ray = crate::gizmo::Ray { origin: [30.0, 70.0, 10.0], dir: [0.0, 0.0, -1.0] };
        let layers: Vec<Box<dyn Layer>> = vec![Box::new(layer)];
        let composition = crate::layer::compose(&layers, |a, b| a == b);
        let needs = crate::select::first_hit(&composition, &ray, None).unwrap_err();
        let leaf = (0..tiles.nodes.len() as u32)
            .find(|n| {
                let t = &tiles.nodes[*n as usize];
                t.children.is_empty()
                    && (t.lo[0]..=t.hi[0]).contains(&30.0)
                    && (t.lo[1]..=t.hi[1]).contains(&70.0)
            })
            .unwrap_or_else(|| panic!());
        assert_eq!(needs, [("ab".to_string(), vec![leaf])]);
        drop(composition);
        let mut layer = layers.into_iter().next().unwrap_or_else(|| panic!());
        let t = layer.tiles().unwrap_or_else(|| panic!());
        t.want_for_pick(vec![leaf]);
        let generation = t.generation();
        let asks = t.plan(&far, 3 * 2, READS_IN_FLIGHT);
        assert_eq!(asks.first(), Some(&leaf), "the pick's leaf is read first");
        t.take(generation, leaf, &square(&tiles, leaf));
        t.plan(&far, 3 * 2, READS_IN_FLIGHT);
        assert!(t.held(leaf), "held for the pick over a budget of the root alone");
        let layers = vec![layer];
        let composition = crate::layer::compose(&layers, |a, b| a == b);
        assert_eq!(crate::select::first_hit(&composition, &ray, None), Ok(Some([30.0, 70.0, 0.0])));
    }
}
