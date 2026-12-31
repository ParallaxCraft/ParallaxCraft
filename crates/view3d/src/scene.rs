//! The view commands of a client with no window (app subplan §3.5 "Each view action has a
//! command"): the CLI and the MCP session run them here, on a [`Scene`] that holds the layers of
//! the products the view shows, read through the engine's queries.
//!
//! The view actions change the [`ViewState`] as the GUI's mouse and keys do (the same
//! [`ViewAction`]s and camera moves); the layers are read page by page as the GUI's 3D view reads
//! them ([`crate::products`]), composed by frame as it composes them, and drawn by the same
//! renderer ([`crate::offscreen`]). The MCP session keeps its scene between calls, so a product
//! is read once while it is shown; a CLI call makes a new one.

use std::path::{Path, PathBuf};

use parallaxcraft_commands::moves;
use parallaxcraft_commands::view::{
    ImageReport, LayerReport, ViewAction, ViewCommand, ViewResult, ViewState,
};
use parallaxcraft_commands::{ProductRow, Query, QueryResult, Status};

use crate::layer::{Layer, compose};
use crate::products;

/// The layers of the products one view shows, by product header, in the order shown.
#[derive(Default)]
pub struct Scene {
    /// Draw on a software adapter: the GPU is off.
    pub software: bool,
    /// The memory the layers may fill (the vertices they hold follow it).
    pub memory: crate::memory::ViewMemory,
    project: Option<PathBuf>,
    layers: Vec<Box<dyn Layer>>,
    /// The shown products that are not drawable products of the project, with the reason.
    missing: Vec<(String, String)>,
    /// The up direction of the heights of a frame (Z of its model frame, else of the frame).
    up: Vec<(String, [f64; 3])>,
}

impl std::fmt::Debug for Scene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene").field("project", &self.project).field("layers", &self.layers.len()).finish()
    }
}

/// The products of the project, through `ask`.
fn product_rows(
    project: &Path,
    ask: &mut dyn FnMut(Query) -> QueryResult,
) -> Result<Vec<ProductRow>, String> {
    let result = ask(Query::ProductsList { project: project.to_path_buf() });
    if result.status == Status::Ok {
        Ok(result.products)
    } else {
        Err(format!("the products of the project cannot be read: {}", result.reasons.join("; ")))
    }
}

/// The one item of `items` whose key is `given` or starts with it.
fn by_prefix<'a, T>(items: &'a [T], key: impl Fn(&T) -> &str, given: &str) -> Result<&'a T, String> {
    if let Some(exact) = items.iter().find(|i| key(i) == given) {
        return Ok(exact);
    }
    let found: Vec<&T> = items.iter().filter(|i| !given.is_empty() && key(i).starts_with(given)).collect();
    match found.as_slice() {
        [one] => Ok(one),
        [] => Err(format!("{given} is not a product here")),
        _ => Err(format!("{given} names {} products: give more of the header", found.len())),
    }
}

impl Scene {
    /// The vertices a product read now may hold: what the memory holds less what the scene's
    /// layers hold.
    fn budget(&self) -> u64 {
        let held: usize = self.layers.iter().flat_map(|l| l.geometry()).map(|g| g.vertices.len()).sum();
        self.memory.vertices().saturating_sub(held as u64)
    }

    /// Keeps the layers in step with `state`: drops those of the products it no longer shows and
    /// reads those it shows and the scene has not read.
    fn sync(
        &mut self,
        project: &Path,
        state: &ViewState,
        ask: &mut dyn FnMut(Query) -> QueryResult,
    ) -> Result<(), String> {
        if self.project.as_deref() != Some(project) {
            *self = Scene {
                software: self.software,
                memory: self.memory,
                project: Some(project.to_path_buf()),
                ..Scene::default()
            };
        }
        let shown = |h: &str| state.products.iter().any(|p| p.header == h);
        self.layers.retain(|l| shown(&l.product().header));
        self.missing.retain(|(h, _)| shown(h));
        let unread: Vec<&str> = state
            .products
            .iter()
            .map(|p| p.header.as_str())
            .filter(|h| {
                !self.layers.iter().any(|l| l.product().header == *h)
                    && !self.missing.iter().any(|m| m.0 == *h)
            })
            .collect();
        if !unread.is_empty() {
            let rows = product_rows(project, ask)?;
            for header in unread {
                match rows.iter().find(|r| r.header == header) {
                    Some(row) => match products::read_layer(row, project, self.budget(), ask) {
                        Some(layer) => self.layers.push(layer),
                        None => self
                            .missing
                            .push((header.into(), format!("a {} is not drawn in a view", row.kind))),
                    },
                    None => self.missing.push((header.into(), "not a product of this project".into())),
                }
            }
        }
        // The order of the state: the first shown product sets the frame of the view.
        let order = |h: &str| state.products.iter().position(|p| p.header == h).unwrap_or(usize::MAX);
        self.layers.sort_by_key(|l| order(&l.product().header));
        Ok(())
    }

    /// The up direction of the heights in `frame`: Z of the model frame of the component of
    /// `row` when the engine gives one for that frame, else Z of the frame. Asked once a frame.
    fn up_of(
        &mut self,
        project: &Path,
        frame: &str,
        component: Option<u32>,
        ask: &mut dyn FnMut(Query) -> QueryResult,
    ) -> [f64; 3] {
        if let Some((_, up)) = self.up.iter().find(|(f, _)| f == frame) {
            return *up;
        }
        let up = component
            .map(|c| ask(Query::WorkVolumeShow { project: project.to_path_buf(), component: Some(c) }))
            .filter(|r| r.status == Status::Ok)
            .and_then(|r| r.work_volume)
            .filter(|v| v.frame == frame)
            .and_then(|v| v.model_axes)
            .map_or([0.0, 0.0, 1.0], |axes| axes[2]);
        self.up.push((frame.to_string(), up));
        up
    }

    /// Colours the points of the layers by the display mode of `state`.
    fn colour(&mut self, project: &Path, state: &ViewState, ask: &mut dyn FnMut(Query) -> QueryResult) {
        let Some(first) = self.layers.first().map(|l| l.product().clone()) else { return };
        if !self.layers.iter().any(|l| !l.point_modes().is_empty()) {
            return;
        }
        let component = first
            .frame
            .split('/')
            .find_map(|part| part.strip_prefix("component:"))
            .and_then(|c| c.parse().ok());
        let up = self.up_of(project, &first.frame, component, ask);
        for layer in &mut self.layers {
            layer.colour_points(state.point_colour, up);
        }
    }

    /// Why a shown layer cannot take the display mode `by`.
    fn refusal(&self, by: parallaxcraft_commands::view::PointColour) -> Option<String> {
        let modes: Vec<_> = self.layers.iter().flat_map(|l| l.point_modes()).collect();
        if modes.is_empty() {
            return Some("the view shows no dense cloud to colour".into());
        }
        modes.into_iter().find(|(m, why)| *m == by && why.is_some()).and_then(|(_, why)| why)
    }

    /// The surfaces and dense clouds drawn by levels of detail: their trees (waiting while the
    /// engine makes one) and the nodes the camera of `state` needs in a viewport of `viewport`
    /// pixels, within what the memory holds less what the other layers hold, shared by them.
    fn read_tiles(
        &mut self,
        project: &Path,
        state: &ViewState,
        viewport: [f32; 2],
        ask: &mut dyn FnMut(Query) -> QueryResult,
    ) {
        let tiled = self.layers.iter().filter(|l| l.tiles_ref().is_some()).count() as u64;
        if tiled == 0 {
            return;
        }
        let others: u64 = self
            .layers
            .iter()
            .filter(|l| l.tiles_ref().is_none())
            .flat_map(|l| l.geometry())
            .map(|g| g.vertices.len() as u64)
            .sum();
        let budget = self.memory.vertices().saturating_sub(others) / tiled;
        let camera = &state.camera;
        let d: f64 = (0..3).map(|i| (camera.target[i] - camera.eye[i]).powi(2)).sum::<f64>().sqrt();
        let (near, far) = (d * crate::camera::NEAR_PART, d * crate::camera::FAR_PART);
        let sight = crate::lod::Sight::new(camera, viewport, near, far, state.cut.as_ref());
        for layer in &mut self.layers {
            let Some(t) = layer.tiles() else { continue };
            if !t.has_tree() {
                crate::lod::read_tree(t, project, ask);
            }
            if let Some(sight) = &sight
                && t.has_tree()
            {
                crate::lod::read_view(t, project, sight, budget, ask);
            }
        }
    }

    /// What the view draws of each shown product, in the order shown.
    fn reports(&self, state: &ViewState) -> Vec<LayerReport> {
        let composition = compose(&self.layers, |a, b| a == b);
        state
            .products
            .iter()
            .map(|p| {
                let layer = self.layers.iter().find(|l| l.product().header == p.header);
                let held =
                    composition.held_back.iter().find(|(s, _)| s.header == p.header).map(|(_, r)| r.clone());
                let missing = self.missing.iter().find(|m| m.0 == p.header).map(|m| m.1.clone());
                let vertices =
                    layer.map_or(0, |l| l.geometry().iter().map(|g| g.vertices.len() as u64).sum());
                LayerReport {
                    header: p.header.clone(),
                    kind: p.kind.clone(),
                    frame: p.frame.clone(),
                    vertices,
                    drawn: layer.is_some() && held.is_none(),
                    note: missing.or(held).or_else(|| layer.and_then(|l| l.shows_less())),
                    colours: layer.filter(|l| !l.point_modes().is_empty()).map(|l| match l.legend() {
                        Some(g) => format!("{}: {} to {} {}", g.title, g.low, g.high, g.unit),
                        None => "Colour of each point".into(),
                    }),
                }
            })
            .collect()
    }

    /// The camera that frames the drawn products from the direction of `state`'s camera.
    fn fitted(&self, state: &ViewState) -> Option<parallaxcraft_commands::view::ViewCamera> {
        let composition = compose(&self.layers, |a, b| a == b);
        moves::fit(&state.camera, composition.drawn.iter().flat_map(|l| l.outline()))
    }
}

/// Runs a view command on the view `state` of its project, with the layers of `scene`, reading
/// through `ask`. The answer has the new state; a refused command leaves it as it was. The
/// caller has taken the command's own state out ([`ViewCommand::take_state`]) and chosen the
/// state to start from, and has checked that it may write the image of `view.render`.
pub fn run(
    command: &ViewCommand,
    state: ViewState,
    scene: &mut Scene,
    ask: &mut dyn FnMut(Query) -> QueryResult,
) -> ViewResult {
    let id = command.id();
    let refuse = |state: ViewState, status: Status, reason: String| {
        let mut r = ViewResult::new(id, status, state);
        r.reasons.push(reason);
        r
    };
    let project = command.project().to_path_buf();
    let mut next = state.clone();
    match command {
        ViewCommand::ViewZoom { factor, .. } if !(factor.is_finite() && *factor > 0.0) => {
            return refuse(state, Status::Refused, format!("the zoom factor must be above 0, not {factor}"));
        }
        ViewCommand::ViewOrbit { right_deg, up_deg, .. }
            if !(right_deg.is_finite() && up_deg.is_finite()) =>
        {
            return refuse(state, Status::Refused, "the turn must be finite degrees".into());
        }
        ViewCommand::ViewHide { product, .. } => {
            match by_prefix(&state.products, |p| p.header.as_str(), product) {
                Ok(p) => next.apply(ViewAction::Hide { header: p.header.clone() }),
                Err(_) => {
                    return refuse(state, Status::Refused, format!("{product} is not shown in the view"));
                }
            }
            return ViewResult::new(id, Status::Ok, next);
        }
        ViewCommand::ViewShow { product, alone, .. } => {
            let rows = match product_rows(&project, ask) {
                Ok(rows) => rows,
                Err(e) => return refuse(state, Status::Failed, e),
            };
            let row = match by_prefix(&rows, |r| r.header.as_str(), product) {
                Ok(row) => row,
                Err(e) => return refuse(state, Status::Refused, e),
            };
            if products::pages_of(&row.kind).is_none() {
                return refuse(state, Status::Refused, format!("a {} is not drawn in a view", row.kind));
            }
            let first = next.products.is_empty() || *alone;
            next.apply(ViewAction::Show { product: products::shown(row), alone: *alone });
            if let Err(e) = scene.sync(&project, &next, ask) {
                return refuse(state, Status::Failed, e);
            }
            // A view showing its first products frames them, as the GUI's view does.
            if first && let Some(camera) = scene.fitted(&next) {
                next.apply(ViewAction::Camera { camera });
            }
        }
        ViewCommand::ViewCut { .. } => {
            let action = command.action(&state.camera);
            if let Some(ViewAction::Cut { cut: Some(cut) }) = &action
                && cut.checked().is_none()
            {
                return refuse(
                    state,
                    Status::Refused,
                    "the cut plane needs a finite point and a normal that is not zero".into(),
                );
            }
            if let Some(action) = action {
                next.apply(action);
            }
            return ViewResult::new(id, Status::Ok, next);
        }
        ViewCommand::ViewMode { points, surface, .. } => {
            if points.is_none() && surface.is_none() {
                return refuse(
                    state,
                    Status::Refused,
                    "give the mode of the points, of the surfaces, or both".into(),
                );
            }
            if let Err(e) = scene.sync(&project, &next, ask) {
                return refuse(state, Status::Failed, e);
            }
            let why = match (points, surface) {
                (Some(p), _) if let Some(why) = scene.refusal(*p) => {
                    Some(format!("{} is not shown: {why}", p.word()))
                }
                (_, Some(s)) if !scene.layers.iter().any(|l| products::is_surface(&l.product().kind)) => {
                    Some(format!("{} is not shown: the view shows no surface to draw", s.word()))
                }
                _ => None,
            };
            if let Some(why) = why {
                let mut r = refuse(state, Status::Refused, why);
                r.layers = scene.reports(&r.state);
                return r;
            }
            if let Some(by) = points {
                next.apply(ViewAction::PointColour { by: *by });
            }
            if let Some(by) = surface {
                next.apply(ViewAction::SurfaceDisplay { by: *by });
            }
        }
        _ => {
            if let Some(action) = command.action(&state.camera) {
                next.apply(action);
                return ViewResult::new(id, Status::Ok, next);
            }
            if let Err(e) = scene.sync(&project, &next, ask) {
                return refuse(state, Status::Failed, e);
            }
        }
    }
    scene.colour(&project, &next, ask);
    let mut result = ViewResult::new(id, Status::Ok, next);
    match command {
        ViewCommand::ViewFit { .. } => match scene.fitted(&result.state) {
            Some(camera) => result.state.apply(ViewAction::Camera { camera }),
            None => {
                result.status = Status::Refused;
                result.reasons.push("the view draws nothing to frame".into());
            }
        },
        ViewCommand::ViewRender { out, width, height, .. } => {
            scene.read_tiles(&project, &result.state, [*width as f32, *height as f32], ask);
            match draw(scene, &result.state, out, *width, *height) {
                Ok(image) => result.image = Some(image),
                Err(e) => {
                    result.status = Status::Failed;
                    result.reasons.push(e);
                }
            }
        }
        _ => {}
    }
    result.layers = scene.reports(&result.state);
    result
}

/// Draws the drawn layers of `scene` seen by the camera of `state`, its selection over them, cut
/// by its cut, into the PNG file `out`.
#[cfg(not(target_arch = "wasm32"))]
fn draw(
    scene: &Scene,
    state: &ViewState,
    out: &Path,
    width: u32,
    height: u32,
) -> Result<ImageReport, String> {
    let (camera, cut) = (&state.camera, state.cut);
    let mut composition = compose(&scene.layers, |a, b| a == b);
    let highlight = crate::select::Highlight::of(&composition, &state.selection);
    if let Some(h) = &highlight {
        composition.drawn.push(h);
    }
    let image =
        crate::offscreen::render(&composition, camera, (cut, state.surface), width, height, scene.software)?;
    image.write_png(out)?;
    Ok(ImageReport {
        path: out.to_path_buf(),
        width: image.width,
        height: image.height,
        drawn_pixels: image.drawn_pixels(),
        adapter: image.adapter,
    })
}

/// The web build draws its view in its page; it writes no image file.
#[cfg(target_arch = "wasm32")]
fn draw(_: &Scene, _: &ViewState, _: &Path, _: u32, _: u32) -> Result<ImageReport, String> {
    Err("the web build draws the view in its page, not to an image file".into())
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::{CloudLevelNode, CloudLevels, CloudPoint, LEVEL_NODES};

    use super::*;
    use crate::memory::ViewMemory;
    use crate::render::FACE_VERTEX_BYTES;

    /// Answers like the engine for one dense cloud of 200 points along x, with an octree of a root
    /// of 10 of them over two leaves.
    fn engine(query: Query) -> QueryResult {
        let node = |lo: f64, hi: f64, children: Vec<u32>, points| CloudLevelNode {
            lo: [lo, -1.0, -1.0],
            hi: [hi, 1.0, 1.0],
            error: if children.is_empty() { 0.0 } else { 20.0 },
            children,
            points,
        };
        let points = |from: u32, to: u32, step: usize| {
            let at = |i: u32| CloudPoint {
                key: format!("point:{i:016x}"),
                position: [f64::from(i), 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                colour: Some([200, 10, 10]),
                support: 3,
            };
            (from..to).step_by(step).map(at).collect()
        };
        let mut r = QueryResult::new("answer", Status::Ok);
        match query {
            Query::ProductsList { .. } => r.products.push(ProductRow {
                header: "ab".repeat(32),
                kind: products::DENSE_CLOUD.into(),
                scope: "component:0".into(),
                current: true,
                out_of_date: None,
                job: "1".into(),
                counts: [("points".to_string(), 200), (LEVEL_NODES.to_string(), 3)].into(),
                limits: Vec::new(),
                settings: Default::default(),
            }),
            Query::CloudLevels { node: None, .. } => {
                let nodes = vec![
                    node(0.0, 200.0, vec![1, 2], 10),
                    node(0.0, 100.0, vec![], 100),
                    node(100.0, 200.0, vec![], 100),
                ];
                r.cloud_levels = Some(Box::new(CloudLevels { stored_points: 200, nodes }));
            }
            Query::CloudLevels { node: Some(0), .. } => r.points = points(0, 200, 20),
            Query::CloudLevels { node: Some(1), .. } => r.points = points(0, 100, 1),
            Query::CloudLevels { .. } => r.points = points(100, 200, 1),
            _ => r.status = Status::Refused,
        }
        r
    }

    /// The CLI and MCP show a cloud with an octree by its levels, as the GUI does: `view.show` reads
    /// its root and frames the whole cloud, and a frame reads the nodes its camera needs; with
    /// memory for less than that, the frame is coarser and its note says so.
    #[test]
    fn a_cloud_over_the_memory_is_shown_by_its_levels_with_the_notice() {
        let show = ViewCommand::ViewShow {
            project: "p.pxc".into(),
            product: "ab".into(),
            alone: false,
            state: None,
        };
        for (vertices, drawn, note) in [(1_000, 200, false), (150, 10, true)] {
            let memory = ViewMemory { gpu: vertices * FACE_VERTEX_BYTES, available: || None };
            let mut scene = Scene { memory, ..Scene::default() };
            let r = run(&show, ViewState::default(), &mut scene, &mut engine);
            assert_eq!((r.status, r.layers[0].vertices), (Status::Ok, 10), "{:?}", r.reasons);
            assert_eq!(r.state.camera.target, [90.0, 0.0, 0.0], "the middle of the cloud");
            scene.read_tiles(Path::new("p.pxc"), &r.state, [800.0, 600.0], &mut engine);
            let layer = &scene.reports(&r.state)[0];
            assert_eq!((layer.vertices, layer.note.is_some()), (drawn, note), "{:?}", layer.note);
            assert!(!note || layer.note.as_ref().is_some_and(|n| n.contains("10 of 200 points")));
        }
    }
}
