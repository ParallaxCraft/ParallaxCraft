//! Levels of detail of a surface in the view (app subplan §6.6, the level-of-detail item; row
//! M5-08): the tiles of the surface's display tree (`surface.tiles`;
//! `parallaxcraft_meshproc::display`) that the screen needs, within the view's memory budget.
//!
//! **The level rule** (ours; written here, the plan names none). A node of the tree is drawn when
//! its error (the size of the detail it shows, in model units) seen from the eye spans at most
//! [`PIXEL_ERROR`] pixels at the nearest point of its box; else its two children are looked at.
//! A node whose box is outside the view frustum, or wholly on the hidden side of the section cut,
//! is not drawn (in the inside view the tiles behind the eye go). Since a parent's error is at
//! least its children's and its box holds theirs, the cut is consistent: a nearer or finer view
//! only refines it. When the cut at [`PIXEL_ERROR`] holds more vertices than the budget, the limit
//! is raised until it fits (a coarser level of detail) and the layer says so; when even the
//! coarsest cut does not fit, the nearest tiles that fit are drawn and the layer says so. The
//! view never goes past its budget.
//!
//! **Reads.** The layer asks for the faces of the chosen nodes it does not hold, nearest first, a
//! few at a time ([`TiledSurface::plan`]); the host runs the reads off its UI thread and gives the
//! answers back ([`TiledSurface::take`]). While a node is on its way the layer draws what it holds
//! of that part: the node's children when it holds both (finer, from a nearer view), else its
//! nearest held ancestor (coarser), never both a node and one of its ancestors. A tile the view no
//! longer draws stays held while the budget has room, so turning back draws it at once; the tiles
//! held longest unused go first when the budget is full. A late answer (for a tree the layer no
//! longer shows, [`TiledSurface::generation`]) is dropped, and an answer for a node the view no
//! longer wants never replaces what the view draws now.
//!
//! **Picks** read the stored faces, never the level drawn: a leaf of the tree holds its stored
//! faces as stored. A pick meets the held leaves along its ray ([`TiledSurface::stored_hit`]); the
//! leaves before its hit that the layer does not hold are read first
//! ([`TiledSurface::want_for_pick`]), held until the pick ends beside what the view draws.
//!
//! **The GPU** holds the drawn tiles only, each in a buffer of its own keyed by its node
//! ([`Layer::batch_key`]), so a change of the cut uploads the new tiles and frees the old ones.
//!
//! Until the engine has made the tree (the first view of a surface), the layer holds the even
//! sample of the stored faces that the paged read gives (`crate::products`), and says so.

use std::collections::{BTreeMap, HashMap, HashSet};

use parallaxcraft_commands::view::{CutPlane, ShownProduct, ViewCamera};
use std::path::Path;

use parallaxcraft_commands::{Query, QueryResult, Status, SurfaceTileNode, SurfaceTiles};

use crate::layer::{Geometry, Layer, Topology, Vertex};
use crate::products::NOT_OBSERVED;

/// The most pixels the error of a drawn node may span on the screen (see the module document).
pub const PIXEL_ERROR: f64 = 2.0;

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
        let corners = (0..8).map(|i| {
            [
                if i & 1 == 0 { lo[0] } else { hi[0] },
                if i & 2 == 0 { lo[1] } else { hi[1] },
                if i & 4 == 0 { lo[2] } else { hi[2] },
            ]
        });
        let corners: Vec<[f64; 3]> = corners.collect();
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

/// The vertices a node is drawn with (three a face).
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

fn cost(n: &SurfaceTileNode) -> u64 {
    n.faces.saturating_mul(3)
}

/// The nodes a view draws of a tree ([`choose`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choice {
    /// The nodes, nearest first.
    pub nodes: Vec<u32>,
    pub vertices: u64,
    /// The pixel limit of the cut.
    pub limit: f64,
    /// The limit was raised above [`PIXEL_ERROR`] to fit the budget.
    pub coarser: bool,
    /// Even the coarsest cut did not fit: only the nearest of its nodes are drawn.
    pub short: bool,
}

/// The cut of `nodes` seen by `sight` at the pixel limit `limit`: the nodes, with their
/// distances, and their vertices.
fn cut(nodes: &[SurfaceTileNode], sight: &Sight, limit: f64) -> (Vec<(f64, u32)>, u64) {
    let mut out = Vec::new();
    let mut vertices = 0u64;
    let mut stack = if nodes.is_empty() { Vec::new() } else { vec![0u32] };
    while let Some(i) = stack.pop() {
        let Some(n) = nodes.get(i as usize) else { continue };
        if !sight.sees(n.lo, n.hi) {
            continue;
        }
        let distance = sight.distance(n.lo, n.hi);
        match n.children {
            Some(children) if sight.span(n.error, distance) > limit => stack.extend(children),
            _ => {
                out.push((distance, i));
                vertices = vertices.saturating_add(cost(n));
            }
        }
    }
    (out, vertices)
}

/// The nodes of a display tree that `sight` needs within `budget` vertices (see the module
/// document).
pub fn choose(nodes: &[SurfaceTileNode], sight: &Sight, budget: u64) -> Choice {
    let finish = |mut found: Vec<(f64, u32)>, vertices, limit, coarser, short| {
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        Choice { nodes: found.into_iter().map(|(_, i)| i).collect(), vertices, limit, coarser, short }
    };
    let (found, vertices) = cut(nodes, sight, PIXEL_ERROR);
    if vertices <= budget {
        return finish(found, vertices, PIXEL_ERROR, false, false);
    }
    // The smallest limit (by doubling, then by halving the step in the log) whose cut fits.
    let mut low = PIXEL_ERROR;
    let mut high = None;
    let mut limit = PIXEL_ERROR;
    for _ in 0..64 {
        limit *= 2.0;
        if cut(nodes, sight, limit).1 <= budget {
            high = Some(limit);
            break;
        }
        low = limit;
    }
    let Some(mut high) = high else {
        // Not even the coarsest cut fits: its nearest nodes that do.
        let (mut found, _) = cut(nodes, sight, f64::INFINITY);
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut kept = Vec::new();
        let mut used = 0u64;
        for (d, i) in found {
            let c = cost(&nodes[i as usize]);
            if used.saturating_add(c) <= budget {
                used += c;
                kept.push((d, i));
            }
        }
        return finish(kept, used, f64::INFINITY, true, true);
    };
    for _ in 0..24 {
        let mid = (low * high).sqrt();
        if cut(nodes, sight, mid).1 <= budget {
            high = mid;
        } else {
            low = mid;
        }
    }
    let (found, vertices) = cut(nodes, sight, high);
    finish(found, vertices, high, true, false)
}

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
    /// The faces of the stored surface.
    pub stored_faces: u64,
    /// The faces drawn, of the tiles drawn.
    pub drawn_faces: u64,
    pub drawn_vertices: u64,
    /// The vertices the layer holds (drawn or kept).
    pub held_vertices: u64,
    /// The drawn tiles by their depth in the tree (0: the root).
    pub depths: BTreeMap<u32, u32>,
    /// The drawn tiles that are leaves (the stored faces).
    pub leaves: u32,
    /// The chosen tiles not held yet.
    pub missing: u32,
    pub coarser: bool,
    pub short: bool,
}

/// A surface drawn by its display tree.
pub struct TiledSurface {
    shown: ShownProduct,
    /// The tree, once the engine has made it.
    tree: Option<SurfaceTiles>,
    parent: Vec<u32>,
    depth: Vec<u32>,
    /// New at each tree, unique in the process: an answer of another generation is dropped.
    generation: u64,
    /// The even sample of the stored faces, drawn until the tree is there.
    sample: Vec<Geometry>,
    sample_less: Option<String>,
    /// The drawn tiles and their nodes, nearest first.
    drawn: Vec<Geometry>,
    drawn_nodes: Vec<u32>,
    /// The tiles held and not drawn.
    kept: HashMap<u32, Geometry>,
    /// When each held tile was last drawn (plan count).
    used: HashMap<u32, u64>,
    plans: u64,
    asked: HashSet<u32>,
    /// The leaves a pick waits for (read first, never let go while it waits).
    picks: Vec<u32>,
    /// The chosen nodes of the last plan, and its budget.
    choice: Choice,
    budget: u64,
    /// Why a read failed.
    failed: Option<String>,
}

impl std::fmt::Debug for TiledSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TiledSurface")
            .field("product", &self.shown)
            .field("generation", &self.generation)
            .field("drawn", &self.drawn_nodes.len())
            .finish_non_exhaustive()
    }
}

impl TiledSurface {
    pub fn new(shown: ShownProduct) -> Self {
        Self {
            shown,
            tree: None,
            parent: Vec::new(),
            depth: Vec::new(),
            generation: 0,
            sample: Vec::new(),
            sample_less: None,
            drawn: Vec::new(),
            drawn_nodes: Vec::new(),
            kept: HashMap::new(),
            used: HashMap::new(),
            plans: 0,
            asked: HashSet::new(),
            picks: Vec::new(),
            choice: Choice::default(),
            budget: 0,
            failed: None,
        }
    }

    /// The layer has its tree.
    pub fn has_tree(&self) -> bool {
        self.tree.is_some()
    }

    /// The generation of its tree: an answer is given back with the generation it was asked in.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Takes the tree of the surface (`surface.tiles` with no node); one the engine is still
    /// making is not taken. Whatever the layer held of another tree goes.
    pub fn set_tree(&mut self, tiles: SurfaceTiles) -> bool {
        if tiles.making || tiles.nodes.is_empty() {
            return false;
        }
        let n = tiles.nodes.len();
        let mut parent = vec![u32::MAX; n];
        for (i, node) in tiles.nodes.iter().enumerate() {
            for c in node.children.into_iter().flatten() {
                if let Some(p) = parent.get_mut(c as usize) {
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
        self.tree = Some(tiles);
        self.parent = parent;
        self.depth = depth;
        self.generation = GENERATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.drawn.clear();
        self.drawn_nodes.clear();
        self.kept.clear();
        self.used.clear();
        self.asked.clear();
        self.failed = None;
        true
    }

    fn nodes(&self) -> &[SurfaceTileNode] {
        self.tree.as_ref().map_or(&[], |t| t.nodes.as_slice())
    }

    fn held(&self, i: u32) -> bool {
        self.kept.contains_key(&i) || self.drawn_nodes.contains(&i)
    }

    fn held_cost(&self, i: u32) -> u64 {
        self.held_geometry(i).map_or(0, |g| g.vertices.len() as u64)
    }

    /// Whether `a` is `b` or an ancestor of it.
    fn covers(&self, a: u32, mut b: u32) -> bool {
        loop {
            if a == b {
                return true;
            }
            match self.parent.get(b as usize) {
                Some(p) if *p != u32::MAX => b = *p,
                _ => return false,
            }
        }
    }

    /// The held nodes that draw the part of node `i`: itself, else its two children's (two levels
    /// at most).
    fn cover(&self, i: u32, levels: u32) -> Option<Vec<u32>> {
        if self.held(i) {
            return Some(vec![i]);
        }
        let children = self.nodes().get(i as usize)?.children?;
        if levels == 0 {
            return None;
        }
        let a = self.cover(children[0], levels - 1)?;
        let b = self.cover(children[1], levels - 1)?;
        Some(a.into_iter().chain(b).collect())
    }

    /// Chooses what the view draws of the tree for `sight` within `budget` vertices, draws what
    /// it holds of it, and gives the nodes to read next (nearest first, at most `reads` in flight
    /// with those already asked). Before the tree is there it gives none.
    pub fn plan(&mut self, sight: &Sight, budget: u64, reads: usize) -> Vec<u32> {
        if self.tree.is_none() {
            return Vec::new();
        }
        self.plans += 1;
        self.budget = budget;
        let choice = choose(self.nodes(), sight, budget);
        let mut drawn: Vec<u32> = Vec::new();
        let mut used = 0u64;
        let mut missing = Vec::new();
        for &w in &choice.nodes {
            match self.cover(w, 2) {
                Some(cover) => {
                    let c: u64 = cover.iter().map(|n| self.held_cost(*n)).sum();
                    if used.saturating_add(c) <= budget {
                        used += c;
                        drawn.extend(cover);
                    } else {
                        missing.push(w);
                    }
                }
                None => missing.push(w),
            }
        }
        // A part on its way is drawn by its nearest held ancestor while the budget has room; the
        // ancestor draws the whole of its part, so what it covers is not drawn twice.
        for &w in &missing {
            let mut a = w;
            let ancestor = loop {
                match self.parent.get(a as usize) {
                    Some(p) if *p != u32::MAX => a = *p,
                    _ => break None,
                }
                if self.held(a) {
                    break Some(a);
                }
            };
            let Some(a) = ancestor else { continue };
            if drawn.iter().any(|d| self.covers(*d, a)) {
                continue;
            }
            let freed: u64 = drawn.iter().filter(|d| self.covers(a, **d)).map(|d| self.held_cost(*d)).sum();
            let c = self.held_cost(a);
            if (used - freed).saturating_add(c) <= budget {
                drawn.retain(|d| !self.covers(a, *d));
                used = used - freed + c;
                drawn.push(a);
            }
        }
        self.set_drawn(drawn);
        self.choice = choice;
        self.trim();
        // The leaves a pick waits for first, then the root while nothing is held (it draws the
        // whole surface at once).
        let mut asks: Vec<u32> =
            self.picks.iter().copied().filter(|n| !self.held(*n) && !self.asked.contains(n)).collect();
        if self.kept.is_empty()
            && self.drawn_nodes.is_empty()
            && !self.asked.contains(&0)
            && !asks.contains(&0)
        {
            asks.push(0);
        }
        for w in missing {
            if !self.asked.contains(&w) && !asks.contains(&w) {
                asks.push(w);
            }
        }
        let room = reads.saturating_sub(self.asked.len());
        asks.truncate(room);
        self.asked.extend(asks.iter().copied());
        asks
    }

    /// Makes `nodes` the drawn tiles (moving their geometry; the others are kept).
    fn set_drawn(&mut self, nodes: Vec<u32>) {
        for (n, g) in self.drawn_nodes.drain(..).zip(self.drawn.drain(..)) {
            self.kept.insert(n, g);
        }
        for n in nodes {
            if let Some(g) = self.kept.remove(&n) {
                self.drawn.push(g);
                self.drawn_nodes.push(n);
                self.used.insert(n, self.plans);
            }
        }
        if !self.drawn.is_empty() {
            self.sample.clear();
        }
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
            self.failed = Some(format!("a tile cannot be read: {}", result.reasons.join("; ")));
            return false;
        }
        if self.held(node) || self.nodes().get(node as usize).is_none() {
            return false;
        }
        let wanted = self.choice.nodes.contains(&node) || self.picks.contains(&node);
        let geometry = node_geometry(result);
        self.kept.insert(node, geometry);
        self.used.insert(node, self.plans);
        self.trim();
        self.held(node) || !wanted
    }

    /// The vertices held, drawn or kept.
    fn held_vertices(&self) -> u64 {
        self.drawn.iter().chain(self.kept.values()).map(|g| g.vertices.len() as u64).sum()
    }

    /// Lets tiles go until the layer holds at most its budget: first the kept tiles the view does
    /// not want now, those unused longest first; then the drawn stand-ins; never a tile the view
    /// wants (what it wants fits the budget).
    fn trim(&mut self) {
        let mut over = self.held_vertices().saturating_sub(self.budget);
        if over == 0 {
            return;
        }
        let mut old: Vec<(u64, u32)> = self
            .kept
            .keys()
            .filter(|n| !self.choice.nodes.contains(n) && !self.picks.contains(n))
            .map(|n| (self.used.get(n).copied().unwrap_or(0), *n))
            .collect();
        old.sort_unstable();
        for (_, n) in old {
            if over == 0 {
                return;
            }
            if let Some(g) = self.kept.remove(&n) {
                self.used.remove(&n);
                over = over.saturating_sub(g.vertices.len() as u64);
            }
        }
        let mut k = self.drawn_nodes.len();
        while over > 0 && k > 0 {
            k -= 1;
            if !self.choice.nodes.contains(&self.drawn_nodes[k]) {
                let g = self.drawn.remove(k);
                self.drawn_nodes.remove(k);
                over = over.saturating_sub(g.vertices.len() as u64);
            }
        }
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
            match n.children {
                Some(c) => stack.extend(c),
                None => match self.held_geometry(i) {
                    Some(g) => {
                        if let Some(t) = crate::select::ray_faces(&g.vertices, ray, cut) {
                            best = Some(best.map_or(t, |b| b.min(t)));
                        }
                    }
                    None => missing.push((enter, i)),
                },
            }
        }
        missing.retain(|(t, _)| best.is_none_or(|b| *t <= b));
        missing.sort_by(|a, b| a.0.total_cmp(&b.0));
        (best, missing)
    }

    fn held_geometry(&self, i: u32) -> Option<&Geometry> {
        self.kept.get(&i).or_else(|| self.drawn_nodes.iter().position(|n| *n == i).map(|k| &self.drawn[k]))
    }

    /// Says that the tree or a tile cannot be read, and why.
    pub fn fail(&mut self, why: String) {
        self.failed = Some(why);
    }

    /// The drawn nodes, nearest first.
    pub fn drawn_nodes(&self) -> &[u32] {
        &self.drawn_nodes
    }

    /// What the layer draws now.
    pub fn report(&self) -> TileReport {
        let mut depths = BTreeMap::new();
        let mut leaves = 0;
        for n in &self.drawn_nodes {
            *depths.entry(self.depth.get(*n as usize).copied().unwrap_or(0)).or_insert(0) += 1;
            leaves += u32::from(self.nodes().get(*n as usize).is_some_and(|n| n.children.is_none()));
        }
        let drawn_vertices: u64 = self.drawn.iter().map(|g| g.vertices.len() as u64).sum();
        TileReport {
            stored_faces: self.tree.as_ref().map_or(0, |t| t.stored_faces),
            drawn_faces: drawn_vertices / 3,
            drawn_vertices,
            held_vertices: drawn_vertices + self.kept.values().map(|g| g.vertices.len() as u64).sum::<u64>(),
            depths,
            leaves,
            missing: self.choice.nodes.iter().filter(|n| !self.drawn_nodes.contains(n)).count() as u32,
            coarser: self.choice.coarser,
            short: self.choice.short,
        }
    }
}

impl Layer for TiledSurface {
    fn product(&self) -> &ShownProduct {
        &self.shown
    }

    fn geometry(&self) -> &[Geometry] {
        if self.drawn.is_empty() { &self.sample } else { &self.drawn }
    }

    fn shows_less(&self) -> Option<String> {
        if let Some(failed) = &self.failed {
            return Some(failed.clone());
        }
        let Some(tree) = &self.tree else {
            let making = "the levels of detail of this surface are being made";
            return Some(match &self.sample_less {
                Some(less) => format!("{less}; {making}"),
                None => making.into(),
            });
        };
        let r = self.report();
        if self.choice.short {
            Some(format!(
                "the view draws the nearest tiles of the surface only, at its coarsest level: {} of {} faces (the memory of this machine)",
                r.drawn_faces, tree.stored_faces
            ))
        } else if self.choice.coarser {
            Some(format!(
                "the view draws a coarser level of detail than the screen needs: {} of {} faces (the memory of this machine)",
                r.drawn_faces, tree.stored_faces
            ))
        } else {
            None
        }
    }

    fn extend(&mut self, geometry: Geometry, less: Option<String>) {
        if self.tree.is_some() {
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

    fn tiles(&mut self) -> Option<&mut TiledSurface> {
        Some(self)
    }

    fn tiles_ref(&self) -> Option<&TiledSurface> {
        Some(self)
    }
}

/// How long a client with no window waits between two asks for a tree the engine is making.
const TREE_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// Reads the display tree of `layer`'s surface through `ask` (a client with no window: the CLI,
/// MCP), waiting while the engine makes it; a tree that cannot be made is said by the layer,
/// which keeps its even sample.
pub fn read_tree(layer: &mut TiledSurface, project: &Path, ask: &mut dyn FnMut(Query) -> QueryResult) {
    let surface = layer.product().header.clone();
    loop {
        let r =
            ask(Query::SurfaceTiles { project: project.to_path_buf(), surface: surface.clone(), node: None });
        match r.surface_tiles {
            Some(t) if r.status == Status::Ok && t.making => std::thread::sleep(TREE_WAIT),
            Some(t) if r.status == Status::Ok => {
                layer.set_tree(*t);
                return;
            }
            _ => {
                layer.fail(format!("the levels of detail cannot be made: {}", r.reasons.join("; ")));
                return;
            }
        }
    }
}

/// Reads through `ask` the tiles of `layer` that `sight` needs within `budget` vertices, until it
/// holds them all (a client with no window draws one finished frame); a read that fails ends the
/// reads, and the layer says so.
pub fn read_view(
    layer: &mut TiledSurface,
    project: &Path,
    sight: &Sight,
    budget: u64,
    ask: &mut dyn FnMut(Query) -> QueryResult,
) {
    let surface = layer.product().header.clone();
    let rounds = 2 * layer.nodes().len() + 8;
    for _ in 0..rounds {
        let asks = layer.plan(sight, budget, READS_IN_FLIGHT);
        if asks.is_empty() || layer.failed.is_some() {
            break;
        }
        let generation = layer.generation();
        for node in asks {
            let query = Query::SurfaceTiles {
                project: project.to_path_buf(),
                surface: surface.clone(),
                node: Some(node),
            };
            layer.take(generation, node, &ask(query));
        }
    }
    layer.plan(sight, budget, READS_IN_FLIGHT);
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::SurfaceFace;

    use super::*;

    /// A flat display tree over the square from 0 to `size` in x and y at z 0: a complete binary
    /// tree of `depth` levels, split along x then y; a leaf holds `faces` faces, a parent half of
    /// its children's, with errors doubling toward the root.
    fn tree(size: f64, depth: u32, faces: u64) -> SurfaceTiles {
        let mut nodes = Vec::new();
        fn add(
            nodes: &mut Vec<SurfaceTileNode>,
            lo: [f64; 3],
            hi: [f64; 3],
            level: u32,
            depth: u32,
            faces: u64,
        ) {
            let me = nodes.len();
            let leaf = level == depth;
            nodes.push(SurfaceTileNode {
                lo,
                hi,
                children: None,
                error: if leaf { 0.0 } else { 0.1 * f64::from(1u32 << (depth - level)) },
                faces: if leaf { faces } else { faces.max(2) },
                vertices: faces,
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
                nodes[me].children = Some([a, b]);
            }
        }
        add(&mut nodes, [0.0, 0.0, 0.0], [size, size, 0.0], 0, depth, faces);
        SurfaceTiles { making: false, stored_faces: faces << depth, rule: 1, nodes }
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
    fn settle(layer: &mut TiledSurface, sight: &Sight, budget: u64) {
        for _ in 0..64 {
            let asks = layer.plan(sight, budget, READS_IN_FLIGHT);
            if asks.is_empty() {
                break;
            }
            let generation = layer.generation();
            for n in asks {
                let faces = layer.nodes()[n as usize].faces;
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
        let mut layer = TiledSurface::new(shown());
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
        assert!(choose(&tiles.nodes, &wide, u64::MAX).vertices > low);
        settle(&mut layer, &wide, low);
        let r = layer.report();
        assert!(r.coarser && r.drawn_vertices <= low && r.held_vertices <= low, "{r:?}");
        assert!(layer.shows_less().is_some_and(|s| s.contains("coarser level of detail")));
        // A budget below the root: nothing fits, and the layer says so.
        let c = choose(&tiles.nodes, &wide, 10);
        assert!(c.short && c.nodes.is_empty());
    }

    /// An answer asked for an earlier tree is dropped; an answer for a node the view no longer
    /// draws is kept aside, never drawn in place of what the view wants now; the tiles behind the
    /// eye or on the hidden side of the cut are not chosen.
    #[test]
    fn a_stale_answer_is_dropped_and_hidden_tiles_are_not_drawn() {
        let tiles = tree(100.0, 6, 1000);
        let mut layer = TiledSurface::new(shown());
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
        let c = choose(&tiles.nodes, &sight, u64::MAX);
        assert!(!c.nodes.is_empty() && c.nodes.iter().all(|n| tiles.nodes[*n as usize].hi[0] > 50.0));
        let cut = CutPlane { point: [70.0, 0.0, 0.0], normal: [1.0, 0.0, 0.0] };
        let sight = Sight::new(&camera, [800.0, 600.0], 0.01, 1000.0, Some(&cut)).unwrap_or_else(|| panic!());
        let c = choose(&tiles.nodes, &sight, u64::MAX);
        assert!(!c.nodes.is_empty() && c.nodes.iter().all(|n| tiles.nodes[*n as usize].hi[0] >= 70.0));
    }

    /// The stored faces of a node of [`tree`]: its box at z 0 for a leaf; a coarse node draws it at
    /// z 1 (a level that is not the stored surface).
    fn square(tiles: &SurfaceTiles, n: u32) -> QueryResult {
        let node = &tiles.nodes[n as usize];
        let z = if node.children.is_none() { 0.0 } else { 1.0 };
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
        let mut layer = TiledSurface::new(shown());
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
                t.children.is_none()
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
