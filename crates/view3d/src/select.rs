//! Selection in a view (app subplan §3.5 "Each view action has a command": `view.select`): which
//! item of the drawn products is under a screen point or in a screen rectangle, and the drawn
//! form of a selection. The items and their keys are those of [`crate::layer::Items`]: the points
//! of a dense cloud (`point:<hash>` of one drawn by levels of detail, the same at every level;
//! `block:index` of one read page by page), the tie points of an orientation (`tie:<index>`) and its
//! cameras (the image id). Screen positions are in pixels from the viewport's top left corner.

use std::collections::HashSet;
use std::sync::Arc;

use parallaxcraft_commands::view::{CutPlane, ShownProduct};

use crate::camera::RenderCamera;
use crate::gizmo::Ray;
use crate::layer::{Composition, Geometry, ItemKind, Layer, Topology, Vertex};

/// The colour of a selected item.
pub const SELECTED: [u8; 4] = [255, 140, 0, 255];

/// The header of the layer that draws a selection.
pub const SELECTION_HEADER: &str = "selection";

/// What a screen point finds: the drawn position nearest to it, and the key of the item drawn
/// there, if it is an item.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub position: [f64; 3],
    pub key: Option<String>,
}

/// The screen position (pixels) and depth of a frame position, none behind the eye.
fn screen(camera: &RenderCamera, viewport: [f32; 2], p: [f64; 3]) -> Option<([f32; 2], f32)> {
    let c = camera.clip(p);
    if c[3] <= 0.0 {
        return None;
    }
    let (x, y) = (c[0] / c[3], c[1] / c[3]);
    Some(([(x + 1.0) * viewport[0] / 2.0, (1.0 - y) * viewport[1] / 2.0], c[2] / c[3]))
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// The drawn item nearest to `at` within `radius` pixels, the nearest to the eye among equals: a
/// point by its position, a line by its nearest point (a camera's frustum is found along its
/// edges); what the section `cut` hides is not found. Faces are found by [`first_hit`], not here.
/// None when nothing drawn is that close.
pub fn pick(
    composition: &Composition<'_>,
    camera: &RenderCamera,
    viewport: [f32; 2],
    at: [f32; 2],
    radius: f32,
    cut: Option<&CutPlane>,
) -> Option<Hit> {
    let kept = |p: [f64; 3]| cut.is_none_or(|c| c.keeps(p));
    let mut best: Option<(f32, f32, [f64; 3], Option<String>)> = None;
    let mut offer = |off: f32, depth: f32, position: [f64; 3], kind: Option<ItemKind>, id: Option<u64>| {
        if off <= radius && best.as_ref().is_none_or(|(o, z, ..)| (off, depth) < (*o, *z)) {
            let key = kind.zip(id.filter(|id| *id != u64::MAX)).map(|(k, id)| k.key(id));
            best = Some((off, depth, position, key));
        }
    };
    for g in composition.drawn.iter().flat_map(|l| l.geometry()) {
        let kind = g.items.kind();
        if g.topology == Topology::Lines {
            for (pair, i) in g.vertices.as_chunks::<2>().0.iter().zip((0..).step_by(2)) {
                let (Some((a, za)), Some((b, zb))) =
                    (screen(camera, viewport, pair[0].position), screen(camera, viewport, pair[1].position))
                else {
                    continue;
                };
                let ab = [b[0] - a[0], b[1] - a[1]];
                let len2 = ab[0] * ab[0] + ab[1] * ab[1];
                let t = if len2 > 0.0 {
                    (((at[0] - a[0]) * ab[0] + (at[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let on = [a[0] + t * ab[0], a[1] + t * ab[1]];
                let (p, q) = (pair[0].position, pair[1].position);
                let t64 = f64::from(t);
                let position = std::array::from_fn(|k| p[k] + t64 * (q[k] - p[k]));
                if kept(position) {
                    offer(distance(on, at), za + t * (zb - za), position, kind, g.items.id(i));
                }
            }
        } else if g.topology == Topology::Points {
            for (v, id) in g.vertices.iter().zip(g.items.ids(g.vertices.len())) {
                if !kept(v.position) {
                    continue;
                }
                if let Some((s, z)) = screen(camera, viewport, v.position) {
                    offer(distance(s, at), z, v.position, kind, id);
                }
            }
        }
    }
    best.map(|(_, _, position, key)| Hit { position, key })
}

/// The leaves of a surface's display tree that a pick needs and the view does not hold: by the
/// header of the surface (`crate::lod::Tiled::want_for_pick`).
pub type Needs = Vec<(String, Vec<u32>)>;

/// The first point where `ray` meets a face of a shown product, after the section `cut` (a face
/// the cut hides is passed through), in `f64`; none when it meets none. The surface of a measure or
/// of a double click is this point, never a depth buffer. A surface drawn by levels of detail is
/// met on its stored faces, never on the level drawn (app §6.6, picking): when the ray passes
/// through stored tiles the layer does not hold before the nearest hit, the answer is the leaves
/// to read first.
pub fn first_hit(
    composition: &Composition<'_>,
    ray: &Ray,
    cut: Option<&CutPlane>,
) -> Result<Option<[f64; 3]>, Needs> {
    let mut best: Option<f64> = None;
    let mut unheld: Vec<(&str, Vec<(f64, u32)>)> = Vec::new();
    for layer in &composition.drawn {
        if let Some(t) = layer.tiles_ref().filter(|t| t.has_tree() && !t.is_cloud()) {
            let (hit, missing) = t.stored_hit(ray, cut);
            best = nearer(best, hit);
            unheld.push((&layer.product().header, missing));
            continue;
        }
        let faces = layer.geometry().iter().filter(|g| g.topology == Topology::Triangles);
        best = nearer(best, faces.filter_map(|g| ray_faces(&g.vertices, ray, cut)).reduce(f64::min));
    }
    let needs: Needs = unheld
        .into_iter()
        .map(|(h, m)| {
            (
                h.to_owned(),
                m.into_iter()
                    .filter(|(t, _)| best.is_none_or(|b| *t < b))
                    .map(|(_, n)| n)
                    .collect::<Vec<_>>(),
            )
        })
        .filter(|(_, m)| !m.is_empty())
        .collect();
    if needs.is_empty() { Ok(best.map(|t| ray.at(t))) } else { Err(needs) }
}

fn nearer(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// The nearest `t` (> 0) where `ray` meets one of the triangles `vertices` (three a face) on the
/// kept side of the section `cut`.
pub(crate) fn ray_faces(vertices: &[Vertex], ray: &Ray, cut: Option<&CutPlane>) -> Option<f64> {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let mut best: Option<f64> = None;
    for face in vertices.as_chunks::<3>().0 {
        // Möller–Trumbore, both sides.
        let (a, b, c) = (face[0].position, face[1].position, face[2].position);
        let (e1, e2) = (sub(b, a), sub(c, a));
        let p = cross(ray.dir, e2);
        let det = dot(e1, p);
        if det.abs() < f64::MIN_POSITIVE {
            continue;
        }
        let s = sub(ray.origin, a);
        let u = dot(s, p) / det;
        let q = cross(s, e1);
        let v = dot(ray.dir, q) / det;
        if !(0.0..=1.0).contains(&u) || v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = dot(e2, q) / det;
        if t > 0.0 && best.is_none_or(|b| t < b) && cut.is_none_or(|c| c.keeps(ray.at(t))) {
            best = Some(t);
        }
    }
    best
}

/// The keys of the items with a drawn vertex inside the screen rectangle between the corners `a`
/// and `b`, each once, in drawing order. Items behind others are taken too: the rectangle selects
/// through the model, but not what the section `cut` hides.
pub fn in_rect(
    composition: &Composition<'_>,
    camera: &RenderCamera,
    viewport: [f32; 2],
    a: [f32; 2],
    b: [f32; 2],
    cut: Option<&CutPlane>,
) -> Vec<String> {
    let (lo, hi) = ([a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])]);
    let mut seen = HashSet::new();
    let mut keys = Vec::new();
    for g in composition.drawn.iter().flat_map(|l| l.geometry()) {
        let Some(kind) = g.items.kind() else { continue };
        for (v, id) in g.vertices.iter().zip(g.items.ids(g.vertices.len())) {
            let Some(id) = id.filter(|id| *id != u64::MAX) else { continue };
            if seen.contains(&(kind, id)) || cut.is_some_and(|c| !c.keeps(v.position)) {
                continue;
            }
            let Some((s, _)) = screen(camera, viewport, v.position) else { continue };
            if (lo[0]..=hi[0]).contains(&s[0]) && (lo[1]..=hi[1]).contains(&s[1]) {
                seen.insert((kind, id));
                keys.push(kind.key(id));
            }
        }
    }
    keys
}

/// The keys of `selection` that `keys` changes: `add` puts the new keys after those selected,
/// `remove` takes them out; neither replaces the selection by them.
pub fn combine(selection: &[String], keys: Vec<String>, add: bool, remove: bool) -> Vec<String> {
    if remove {
        let gone: HashSet<&String> = keys.iter().collect();
        return selection.iter().filter(|k| !gone.contains(k)).cloned().collect();
    }
    if add {
        let mut out = selection.to_vec();
        let have: HashSet<String> = out.iter().cloned().collect();
        out.extend(keys.into_iter().filter(|k| !have.contains(k)));
        return out;
    }
    keys
}

/// The drawn form of a selection: the selected items of the drawn layers again, in
/// [`SELECTED`], drawn after them so that they show over their own drawing.
#[derive(Clone, Debug)]
pub struct Highlight {
    shown: ShownProduct,
    geometry: Arc<[Geometry]>,
}

impl Highlight {
    /// The selected items of `composition`, none when no drawn item is selected.
    pub fn of(composition: &Composition<'_>, selection: &[String]) -> Option<Self> {
        if selection.is_empty() {
            return None;
        }
        let kinds = [ItemKind::CloudPoint, ItemKind::LevelPoint, ItemKind::TiePoint, ItemKind::Image];
        let wanted: HashSet<(ItemKind, u64)> = selection
            .iter()
            .flat_map(|key| kinds.iter().filter_map(move |k| Some((*k, k.parse(key)?))))
            .collect();
        let mut geometry = Vec::new();
        for g in composition.drawn.iter().flat_map(|l| l.geometry()) {
            let Some(kind) = g.items.kind() else { continue };
            let vertices: Vec<Vertex> = g
                .vertices
                .iter()
                .zip(g.items.ids(g.vertices.len()))
                .filter(|(_, id)| id.is_some_and(|id| wanted.contains(&(kind, id))))
                .map(|(v, _)| Vertex { position: v.position, colour: SELECTED })
                .collect();
            if !vertices.is_empty() {
                geometry.push(Geometry::plain(g.topology, vertices));
            }
        }
        let frame = composition.drawn.first()?.product().frame.clone();
        (!geometry.is_empty()).then(|| Self {
            shown: ShownProduct { header: SELECTION_HEADER.into(), kind: SELECTION_HEADER.into(), frame },
            geometry: geometry.into(),
        })
    }

    /// The selected vertices drawn.
    pub fn vertices(&self) -> usize {
        self.geometry.iter().map(|g| g.vertices.len()).sum()
    }
}

impl Layer for Highlight {
    fn product(&self) -> &ShownProduct {
        &self.shown
    }
    fn geometry(&self) -> &[Geometry] {
        &self.geometry
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::view::ViewCamera;

    use super::*;
    use crate::layer::Items;

    struct Fixed(ShownProduct, Vec<Geometry>);

    impl Layer for Fixed {
        fn product(&self) -> &ShownProduct {
            &self.0
        }
        fn geometry(&self) -> &[Geometry] {
            &self.1
        }
    }

    const VIEWPORT: [f32; 2] = [200.0, 100.0];

    fn v(position: [f64; 3]) -> Vertex {
        Vertex { position, colour: [1, 2, 3, 255] }
    }

    /// A camera at (0, -10, 0) looking along +y with z up: x goes right on screen, z up.
    fn camera() -> RenderCamera {
        let c = ViewCamera { eye: [0.0, -10.0, 0.0], target: [0.0; 3], up: [0.0, 0.0, 1.0], fov_deg: 50.0 };
        RenderCamera::new(&c, f64::from(VIEWPORT[0] / VIEWPORT[1]), 0.01, 100.0).unwrap_or_else(|| panic!())
    }

    /// Cloud points (two on one ray: the front one is found), tie points numbered from 7, and a
    /// camera drawn as one line from (2, 0, 1) to (2, 0, -1) with image id 42.
    fn layers() -> Vec<Box<dyn Layer>> {
        let shown = ShownProduct { header: "a".into(), kind: "k".into(), frame: "f".into() };
        let cloud = Geometry {
            topology: Topology::Points,
            vertices: vec![v([0.0, 0.0, 0.0]), v([0.0, 5.0, 0.0]), v([-2.0, 0.0, 0.0])],
            items: Items::Each { kind: ItemKind::CloudPoint, ids: vec![3 << 32 | 9, 3 << 32 | 10, 0] },
            values: None,
            normals: Vec::new(),
        };
        let ties = Geometry {
            topology: Topology::Points,
            vertices: vec![v([-1.0, 0.0, 1.0]), v([-1.0, 0.0, -1.0])],
            items: Items::Numbered { kind: ItemKind::TiePoint, first: 7 },
            values: None,
            normals: Vec::new(),
        };
        let frustum = Geometry {
            topology: Topology::Lines,
            vertices: vec![v([2.0, 0.0, 1.0]), v([2.0, 0.0, -1.0])],
            items: Items::Runs { kind: ItemKind::Image, runs: vec![(42, 2)] },
            values: None,
            normals: Vec::new(),
        };
        let plain = Geometry::plain(Topology::Points, vec![v([3.0, 0.0, 0.0])]);
        vec![Box::new(Fixed(shown, vec![cloud, ties, frustum, plain]))]
    }

    fn at(camera: &RenderCamera, p: [f64; 3]) -> [f32; 2] {
        screen(camera, VIEWPORT, p).map(|(s, _)| s).unwrap_or_else(|| panic!())
    }

    fn key_at(layers: &[Box<dyn Layer>], at: [f32; 2]) -> Option<Option<String>> {
        let c = crate::layer::compose(layers, |a, b| a == b);
        pick(&c, &camera(), VIEWPORT, at, 8.0, None).map(|h| h.key)
    }

    /// A click finds the item drawn under it by its key: the front point of two on one ray, a
    /// tie point by its track index, a camera anywhere along its frustum line (not only at its
    /// ends), nothing in empty space, and a drawn vertex with no item gives no key.
    #[test]
    fn a_click_finds_the_key_of_the_item_under_it() {
        let (l, c) = (layers(), camera());
        assert_eq!(key_at(&l, at(&c, [0.0, 0.0, 0.0])), Some(Some("3:9".into())));
        assert_eq!(key_at(&l, at(&c, [-1.0, 0.0, -1.0])), Some(Some("tie:8".into())));
        assert_eq!(key_at(&l, at(&c, [2.0, 0.0, 0.3])), Some(Some("42".into())));
        assert_eq!(key_at(&l, at(&c, [3.0, 0.0, 0.0])), Some(None));
        assert_eq!(key_at(&l, [5.0, 5.0]), None);
    }

    /// A rectangle takes every item with a vertex inside it, each once, also behind others; the
    /// highlight draws exactly the selected items, whatever kind of key names them.
    #[test]
    fn a_rectangle_selects_the_items_inside_and_the_highlight_draws_them() {
        let (l, c) = (layers(), camera());
        let comp = crate::layer::compose(&l, |a, b| a == b);
        let keys = in_rect(&comp, &c, VIEWPORT, at(&c, [-0.5, 0.0, 1.5]), at(&c, [2.5, 0.0, -1.5]), None);
        assert_eq!(keys, ["3:9", "3:10", "42"]);
        let h = Highlight::of(&comp, &["3:10".into(), "tie:7".into(), "42".into(), "nonsense".into()])
            .unwrap_or_else(|| panic!());
        let drawn: Vec<(Topology, usize)> =
            h.geometry().iter().map(|g| (g.topology, g.vertices.len())).collect();
        assert_eq!(drawn, [(Topology::Points, 1), (Topology::Points, 1), (Topology::Lines, 2)]);
        assert!(h.geometry().iter().flat_map(|g| &g.vertices).all(|v| v.colour == SELECTED));
        assert_eq!(h.geometry()[0].vertices[0].position, [0.0, 5.0, 0.0]);
        assert!(Highlight::of(&comp, &["9:9".into()]).is_none());
    }

    /// Shift adds the new keys after the selected ones, Ctrl takes them out, neither replaces.
    #[test]
    fn modifiers_add_to_or_take_from_the_selection() {
        let sel: Vec<String> = vec!["1:1".into(), "42".into()];
        assert_eq!(combine(&sel, vec!["42".into(), "tie:3".into()], true, false), ["1:1", "42", "tie:3"]);
        assert_eq!(combine(&sel, vec!["42".into()], false, true), ["1:1"]);
        assert_eq!(combine(&sel, vec!["tie:3".into()], false, false), ["tie:3"]);
    }

    /// A closed cube of faces (±1) with a cloud point on its front face: a ray through it meets
    /// the front face first; with a section cut that hides the front half, the first hit is the
    /// back face (the first surface after the cut), and the point the cut hides is not picked.
    #[test]
    fn a_pick_after_a_section_cut_takes_the_first_surface_behind_it() {
        let corner = |m: u32| [1, 2, 4].map(|bit| if m & bit == 0 { -1.0 } else { 1.0 });
        let faces: [[u32; 4]; 6] =
            [[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]];
        let mut vertices = Vec::new();
        for f in faces {
            for i in [0, 1, 2, 0, 2, 3] {
                vertices.push(v(corner(f[i])));
            }
        }
        let shown = ShownProduct { header: "s".into(), kind: "surface".into(), frame: "f".into() };
        let point = Geometry::of_items(
            Topology::Points,
            vec![v([0.1, -1.0, 0.1])],
            Items::Each { kind: ItemKind::CloudPoint, ids: vec![5] },
        );
        let layers: Vec<Box<dyn Layer>> =
            vec![Box::new(Fixed(shown, vec![Geometry::plain(Topology::Triangles, vertices), point]))];
        let comp = crate::layer::compose(&layers, |a, b| a == b);
        let ray = Ray { origin: [0.1, -10.0, 0.1], dir: [0.0, 1.0, 0.0] };
        assert_eq!(first_hit(&comp, &ray, None), Ok(Some([0.1, -1.0, 0.1])));
        let cut = CutPlane { point: [0.0, -0.5, 0.0], normal: [0.0, 1.0, 0.0] };
        assert_eq!(first_hit(&comp, &ray, Some(&cut)), Ok(Some([0.1, 1.0, 0.1])));
        let c = camera();
        let at_point = at(&c, [0.1, -1.0, 0.1]);
        assert!(pick(&comp, &c, VIEWPORT, at_point, 8.0, None).is_some_and(|h| h.key.is_some()));
        assert_eq!(pick(&comp, &c, VIEWPORT, at_point, 8.0, Some(&cut)), None);
    }
}
