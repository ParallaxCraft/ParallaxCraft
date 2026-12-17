//! The height field of C8 (`surface_type = height_field`; plans/fv/dense.md §5.11 "Height-field
//! surface", M5-03): one height per cell of a plan grid along the model frame's up axis, from the
//! points of the dense cloud (C6). The method is [`parallaxcraft_surface::height`]; this module
//! has its tasks, its planning rounds and its product checks.
//!
//! | Kind | Split | Input | Output |
//! | --- | --- | --- | --- |
//! | `c08.height_plan` | one CPU task | the cloud header; the model frame state | [`HeightOutcome`]: the frame, the grid, the tiles with the cloud blocks that hold their points, the colour cameras of the depth product the cloud was made from; or a typed refusal |
//! | `c08.height_cells` | one per tile of the grid that holds a point | the plan | the cells the tile owns ([`CELLS_KIND`]) |
//! | `c08.heights` | one (reduce) | the plan; every tile's cells | `pxc.surface` without colours: the triangles of every tile (the border cells read from their owners) |
//! | `c08.colour`, `c08.finish` | as the surface of any shape | the geometry; the colour cameras | the coloured surface |
//!
//! The plan reads the cloud once to count the points of each tile, so a tile task reads only the
//! blocks that hold its points and declares the memory they need. The product is a `surface`
//! like any other (C9, C10 and C13 read it), with the payloads `surface`, `cameras` and `plan`
//! and no candidate patches; its header names the surface type, the cell rule, the carried
//! support and the cells with no data ([`HeightField`]).
//!
//! Inputs: the dense cloud (`c06`) and the model frame (`c04`, with the frame set by hand). The
//! cloud's component must be the frame's (`frame_of_other_orientation`); a partial cloud needs
//! `partial_input`. The colour cameras are those of the depth product that the cloud names as its
//! input, so the colours, C9 and C10 see the same cameras as for the surface of any shape.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, UnitQuaternion};
use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::depth::{PhysicalImage, VolumeBox};
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::{
    CARRIED_SUPPORT, HeightField, MODEL_UNITS, SurfaceHeader, SurfaceMesh, Topology,
};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_surface::height::{
    CellBuilder, CellRule, HEIGHT_KERNEL, HeightFrame, HeightGrid, STEP_LIMIT, TILE_CELLS, TileCells, Window,
    empty_regions, mesh, triangulate,
};
use parallaxcraft_surface::select::{faces_area, topology};
use parallaxcraft_types::{ContentHash, ContentRef, Resources, SolutionStatus};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::super::c04_model_frame::{put_hand_param, read_state, task_frame};
use super::super::c05_depth::{ItemOutcome, read_product};
use super::super::c06_dense_cloud::{read_block, read_dense_cloud};
use super::{
    INFO, PARAM_COMPONENT, PARAM_MEMORY, PARAM_PARTIAL, PARAM_THRESHOLD, PRODUCT, PRODUCT_VERSION,
    ROLE_CAMERAS, ROLE_PLAN, ROLE_SURFACE, UNDECODABLE, USABLE_FACES, USABLE_VERTICES, colour_tasks,
    colours_on, effective_threshold, other_lens_limit, output_of, put, put_colour_cameras, read_cameras,
    read_surface_mesh, step_params, surface_header, wrong_input,
};
use crate::info::{CELL_RULE, CELL_SIZE};
use crate::stage::{Assembled, Names, Planned, PlannedTask, StageError, StageInputs, get_json, put_json};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The container kinds of the plan and of a tile's cells.
const PLAN_KIND: &str = "c08.height_plan";
pub(super) const CELLS_KIND: &str = "c08.height_cells";
/// The version of the height-field kinds: their method, outputs and checks.
const KIND_VERSION: u32 = 1;
/// The task parameter of a cells task: its tile, `x,y`.
const PARAM_TILE: &str = "tile";
/// The base memory of a height-field task (the runner, one decoded block of points).
const MEMORY_BASE: u64 = 256 << 20;
/// Bytes a kept point of a tile holds in its cells task (the robust rule sorts them all).
const BYTES_PER_POINT: u64 = 32;
/// Bytes a cell of the grid holds in the join (its cell and presence, the triangles and the
/// vertex layers of the mesh, the encoded surface).
const BYTES_PER_CELL: u64 = 200;

/// The frozen plan of a height field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightPlan {
    /// The dense cloud product (its header) and the depth product it was made from.
    pub cloud: ContentHash,
    pub depth: ContentHash,
    pub frame: ContentRef,
    pub volume: VolumeBox,
    /// The model axes in the internal frame (columns): the plan frame.
    pub axes: [[f64; 3]; 3],
    pub grid: HeightGrid,
    pub rule: CellRule,
    pub threshold: u8,
    /// The cloud's spacing.
    pub spacing: f64,
    /// The blocks of the cloud in point order, and the id of the first point of each.
    pub blocks: Vec<ContentHash>,
    pub firsts: Vec<u64>,
    /// The tiles that hold a point at or above the threshold, in row order.
    pub tiles: Vec<HeightTile>,
    /// Points of the cloud below the threshold.
    pub below_threshold: u64,
    /// The [`super::ColourCameras`] artifact.
    pub cameras: ContentHash,
    /// The computation inputs (kernel, step limit, rule, cell, threshold, tile, step settings).
    pub params: BTreeMap<String, String>,
    pub status: SolutionStatus,
    pub items: ItemTally,
    pub limits: Vec<Limit>,
}

/// A tile of the grid with its kept points and the blocks of the cloud that hold them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeightTile {
    pub tile: [u32; 2],
    pub points: u64,
    pub blocks: Vec<u32>,
}

/// The output of the plan task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum HeightOutcome {
    Plan(HeightPlan),
    Refused { code: String, detail: String },
}

impl HeightOutcome {
    /// The tasks read the blocks and the colour cameras; the cloud, the depth product and the
    /// frame's payload are named for provenance.
    fn names(&self) -> Names {
        match self {
            HeightOutcome::Plan(p) => Names::needs(p.blocks.iter().copied().chain([p.cameras]))
                .and_provenance([p.cloud, p.depth, p.frame.payload]),
            HeightOutcome::Refused { .. } => Names::NONE,
        }
    }
}

fn refused(code: &str, detail: impl Into<String>) -> HeightOutcome {
    HeightOutcome::Refused { code: code.into(), detail: detail.into() }
}

/// The values of the method that no parameter names, which every height-field kind declares: a
/// changed one is a new stage key.
fn method_values() -> BTreeMap<String, String> {
    [
        ("height.kernel".to_string(), HEIGHT_KERNEL.to_string()),
        ("height.step_limit".to_string(), STEP_LIMIT.to_string()),
        ("height.tile_cells".to_string(), TILE_CELLS.to_string()),
    ]
    .into()
}

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo { id, version: KIND_VERSION, required: true, input_errors: &["wrong_input"], variants: 1 }
}

#[derive(Debug)]
pub(super) struct PlanTask;
#[derive(Debug)]
pub(super) struct CellsTask;
#[derive(Debug)]
pub(super) struct HeightsTask;

pub(super) static PLAN: PlanTask = PlanTask;
pub(super) static CELLS: CellsTask = CellsTask;
pub(super) static HEIGHTS: HeightsTask = HeightsTask;

/// The cell rule of the step's settings (its default when not set).
fn cell_rule(params: &BTreeMap<String, String>) -> Result<CellRule, String> {
    let spec = INFO.param(CELL_RULE).ok_or("the mesh step declares no parameter cell_rule")?;
    let text = params.get(CELL_RULE).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))?;
    CellRule::from_word(&text).ok_or_else(|| format!("{text:?} is not a cell rule"))
}

/// The cell size of the step's settings: `None` for `auto` (the cloud's spacing).
fn cell_size(params: &BTreeMap<String, String>) -> Result<Option<f64>, String> {
    let spec = INFO.param(CELL_SIZE).ok_or("the mesh step declares no parameter cell_size")?;
    let text = params.get(CELL_SIZE).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))?;
    if text == "auto" {
        Ok(None)
    } else {
        text.parse().map(Some).map_err(|_| format!("{text:?} is not a size"))
    }
}

/// The tile side for a cell size: [`TILE_CELLS`] at the cloud's spacing, smaller for a larger
/// cell (more points to a cell), so a tile holds about as many points.
fn tile_side(cell: f64, spacing: f64) -> u32 {
    let side = f64::from(TILE_CELLS) * (spacing / cell).min(1.0);
    (side.floor() as u32).max(8)
}

/// The plan: binds the cloud and the model frame, checks them, fixes the grid, counts the points
/// of each tile, and writes the colour cameras.
pub(super) fn plan_height(
    env: &dyn TaskEnv,
    cloud: &ContentHash,
    frame_state: &ContentHash,
    params: &BTreeMap<String, String>,
) -> Result<HeightOutcome, TaskFailure> {
    let store = env.store();
    let (partial_ok, component) = match step_params(params) {
        Ok(p) => p,
        Err(e) => return Ok(refused("bad_parameter", e)),
    };
    let (rule, size) = match cell_rule(params).and_then(|r| Ok((r, cell_size(params)?))) {
        Ok(v) => v,
        Err(e) => return Ok(refused("bad_parameter", e)),
    };
    let threshold: u8 = params
        .get(PARAM_THRESHOLD)
        .and_then(|t| t.parse().ok())
        .filter(|t| *t >= 1)
        .ok_or_else(|| wrong_input("no threshold"))?;
    let dense = read_dense_cloud(store, cloud)?;
    let Some(frame) = dense.content.frame else {
        return Ok(refused("no_frame", "the dense cloud names no component frame"));
    };
    if let Some(c) = component
        && c != frame.local.0
    {
        return Ok(refused(
            "component_mismatch",
            format!("the dense cloud is of component {}, the step names {c}", frame.local.0),
        ));
    }
    match dense.content.solution_status {
        SolutionStatus::Complete => {}
        SolutionStatus::Partial if partial_ok => {}
        SolutionStatus::Partial => {
            return Ok(refused(
                "partial_input_not_permitted",
                "the dense cloud is partial; permit partial input to use it",
            ));
        }
        other => return Ok(refused("input_not_usable", format!("the dense cloud has the status {other:?}"))),
    }
    let state = read_state(store, frame_state)?;
    if state.frame_ref() != frame {
        return Ok(refused(
            "frame_of_other_orientation",
            format!(
                "the dense cloud is in component {} of {}, the model frame belongs to component {} of {}",
                frame.local.0, frame.payload, state.component, state.orientation
            ),
        ));
    }
    // The model frame is X_model = Qᵀ X_internal: Q is the inverse of its rotation.
    let model = task_frame(&state, params)?;
    let r = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
        model.rotation[0],
        model.rotation[1],
        model.rotation[2],
        model.rotation[3],
    ));
    let q: Matrix3<f64> = r.inverse().to_rotation_matrix().into_inner();
    let header = &dense.header;
    let volume = header.work_volume;
    let plan_frame = HeightFrame::new(q, &volume)?;
    // The colour cameras: of the depth product the cloud was made from.
    let depth = dense
        .content
        .inputs
        .iter()
        .find(|i| i.role == "c05")
        .map(|i| i.hash)
        .ok_or_else(|| wrong_input("the dense cloud names no depth product"))?;
    let product = read_product(store, &depth)?;
    if product.plan.plan.frame != frame {
        return Ok(refused("frame_mismatch", "the depth product of the cloud is in another frame"));
    }
    let undecodable: Vec<PhysicalImage> = product
        .items
        .items
        .iter()
        .filter(|e| matches!(&e.outcome, ItemOutcome::Missing { code } if code == UNDECODABLE))
        .map(|e| e.image)
        .collect();
    let cameras = put_colour_cameras(store, env.scope(), &product.plan, frame, undecodable)?;
    // The grid over the plan box of the cloud inside the volume.
    let cell = size.unwrap_or(header.spacing);
    let (a, b) = (plan_frame.volume_plan_box(), plan_frame.plan_box_of(&header.bounds));
    let plan_box = [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])];
    let grid = match HeightGrid::new(plan_box, cell, tile_side(cell, header.spacing)) {
        Ok(g) => g,
        Err(e) => return Ok(refused("too_large", e.to_string())),
    };
    // One pass over the cloud: the kept points of each tile and the blocks that hold them.
    let mut tiles: BTreeMap<(u32, u32), (u64, BTreeSet<u32>)> = BTreeMap::new();
    let (mut firsts, mut first, mut below) = (Vec::new(), 0u64, 0u64);
    for (b, hash) in dense.refs.blocks.iter().enumerate() {
        env.check_cancel()?;
        let block = read_block(store, hash)?;
        firsts.push(first);
        first += block.len() as u64;
        for (p, s) in block.position.iter().zip(&block.support) {
            if *s < threshold {
                below += 1;
                continue;
            }
            let m = plan_frame.to_model(p);
            if let Some(c) = grid.cell_of(m[0], m[1]) {
                let t = grid.owner(c);
                let e = tiles.entry((t[1], t[0])).or_default();
                e.0 += 1;
                e.1.insert(b as u32);
            }
        }
    }
    if tiles.is_empty() {
        return Ok(refused(
            "no_points",
            format!("no point of the dense cloud reaches the threshold {threshold} in the work volume"),
        ));
    }
    let tiles = tiles
        .into_iter()
        .map(|((y, x), (points, blocks))| HeightTile {
            tile: [x, y],
            points,
            blocks: blocks.into_iter().collect(),
        })
        .collect();
    let mut computation = BTreeMap::new();
    computation.insert("surface.kernel".to_string(), HEIGHT_KERNEL.to_string());
    computation.insert("height.step_limit".to_string(), STEP_LIMIT.to_string());
    computation.insert("height.cell_rule".to_string(), rule.word().to_string());
    computation.insert("height.cell_size".to_string(), cell.to_string());
    computation.insert("height.tile".to_string(), grid.tile.to_string());
    computation.insert("step.partial_input".to_string(), partial_ok.to_string());
    computation
        .insert("step.component".to_string(), component.map_or_else(|| "any".into(), |c| c.to_string()));
    let qa = |c: usize| [q[(0, c)], q[(1, c)], q[(2, c)]];
    Ok(HeightOutcome::Plan(HeightPlan {
        cloud: *cloud,
        depth,
        frame,
        volume,
        axes: [qa(0), qa(1), qa(2)],
        grid,
        rule,
        threshold,
        spacing: header.spacing,
        blocks: dense.refs.blocks.clone(),
        firsts,
        tiles,
        below_threshold: below,
        cameras,
        params: computation,
        status: dense.content.solution_status,
        items: dense.content.items.clone(),
        limits: dense.content.limits.clone(),
    }))
}

impl HeightPlan {
    fn frame(&self) -> Result<HeightFrame, TaskFailure> {
        let q = Matrix3::from_columns(&self.axes.map(nalgebra::Vector3::from));
        Ok(HeightFrame::new(q, &self.volume)?)
    }
}

fn load_plan(store: &dyn ArtifactStore, name: &ContentHash) -> Result<HeightPlan, TaskFailure> {
    match get_json::<HeightOutcome>(store, name, PLAN_KIND)? {
        HeightOutcome::Plan(p) => Ok(p),
        HeightOutcome::Refused { .. } => Err(wrong_input("the height-field plan refused the input")),
    }
}

fn tile_text(t: [u32; 2]) -> String {
    format!("{},{}", t[0], t[1])
}

fn tile_of(params: &BTreeMap<String, String>) -> Result<[u32; 2], TaskFailure> {
    let text = params.get(PARAM_TILE).ok_or_else(|| wrong_input("no tile"))?;
    let v: Vec<u32> = text.split(',').filter_map(|w| w.parse().ok()).collect();
    <[u32; 2]>::try_from(v).map_err(|_| wrong_input(format!("tile {text:?}")))
}

/// The header chunk of a tile's cells.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CellsHeader {
    window: Window,
    kept_points: u64,
    outside: u64,
}

fn encode_cells(cells: &TileCells) -> Result<Vec<u8>, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let header = CellsHeader { window: cells.window, kept_points: cells.kept_points, outside: cells.outside };
    let json =
        parallaxcraft_types::canonical::to_canonical_json(&header).map_err(|e| encode(e.to_string()))?;
    let mut w = ContainerWriter::new(CELLS_KIND, 1).map_err(|e| encode(e.to_string()))?;
    w.chunk(1, 1, json).map_err(|e| encode(e.to_string()))?;
    w.chunk(2, cells.window.cells() as u64, cells.encode_cells()).map_err(|e| encode(e.to_string()))?;
    Ok(w.finish().map_err(|e| encode(e.to_string()))?.1)
}

fn decode_cells(store: &dyn ArtifactStore, name: &ContentHash) -> Result<TileCells, TaskFailure> {
    let mut read = store.open_container(name, &READ_BUDGET)?;
    if read.head().kind() != CELLS_KIND {
        return Err(wrong_input(format!("{name} is a {}, not a {CELLS_KIND}", read.head().kind())));
    }
    let header: CellsHeader = serde_json::from_slice(&read.chunk(1, &READ_BUDGET)?)
        .map_err(|e| wrong_input(format!("the cells {name}: {e}")))?;
    let cells = TileCells::decode_cells(header.window, &read.chunk(2, &READ_BUDGET)?)?;
    Ok(TileCells {
        window: header.window,
        cells,
        kept_points: header.kept_points,
        below_threshold: 0,
        outside: header.outside,
    })
}

impl TaskKind for PlanTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.height_plan")
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [cloud, frame] = input.inputs.as_slice() else {
            return Err(wrong_input("two inputs: the dense cloud header and the model frame state"));
        };
        let outcome = plan_height(env, cloud, frame, &input.params)?;
        put_json(env.store(), env.scope(), PLAN_KIND, &outcome, &outcome.names())
    }
}

impl TaskKind for CellsTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.height_cells")
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values()
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan] = input.inputs.as_slice() else {
            return Err(wrong_input("one input: the height-field plan"));
        };
        let plan = load_plan(env.store(), plan)?;
        let t = tile_of(&input.params)?;
        let tile =
            plan.tiles.iter().find(|p| p.tile == t).ok_or_else(|| wrong_input("a tile not planned"))?;
        let frame = plan.frame()?;
        let mut builder = CellBuilder::new(plan.grid, t, plan.rule, plan.threshold);
        for b in &tile.blocks {
            env.check_cancel()?;
            let (hash, first) = plan
                .blocks
                .get(*b as usize)
                .zip(plan.firsts.get(*b as usize))
                .ok_or_else(|| wrong_input("a block not in the plan"))?;
            let block = read_block(env.store(), hash)?;
            for (i, (p, s)) in block.position.iter().zip(&block.support).enumerate() {
                builder.add(frame.to_model(p), *s, first + i as u64);
            }
        }
        let cells = builder.finish(&frame);
        put(env, &encode_cells(&cells)?)
    }
}

impl TaskKind for HeightsTask {
    fn info(&self) -> KindInfo {
        kind_info("c08.heights")
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        method_values()
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_MEMORY)?.parse().ok()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan_hash, tiles)) = input.inputs.split_first() else {
            return Err(wrong_input("the inputs: the height-field plan, then the cells of each tile"));
        };
        let store = env.store();
        let plan = load_plan(store, plan_hash)?;
        if tiles.len() != plan.tiles.len() {
            return Err(wrong_input("not one cells input per planned tile"));
        }
        let cells: BTreeMap<[u32; 2], TileCells> = plan
            .tiles
            .iter()
            .zip(tiles)
            .map(|(t, h)| Ok((t.tile, decode_cells(store, h)?)))
            .collect::<Result<_, TaskFailure>>()?;
        env.check_cancel()?;
        let grid = plan.grid;
        let cell = |c: [u32; 2]| cells.get(&grid.owner(c)).and_then(|t| t.get(c));
        let triangles: Vec<_> =
            plan.tiles.par_iter().flat_map_iter(|t| triangulate(&grid, t.tile, cell)).collect();
        env.check_cancel()?;
        let frame = plan.frame()?;
        let m = mesh(&grid, &frame, triangles, cell)?;
        // The cells with no data, over the whole grid.
        let (w, h) = (grid.size[0] as usize, grid.size[1] as usize);
        let mut present = vec![false; w * h];
        let mut outside = 0u64;
        for t in cells.values() {
            outside += t.outside;
            let Window { x0, y0, w: tw, .. } = t.window;
            for (i, c) in t.cells.iter().enumerate() {
                if c.is_some() {
                    let (x, y) = (x0 as usize + i % tw as usize, y0 as usize + i / tw as usize);
                    present[y * w + x] = true;
                }
            }
        }
        let (empty, regions) = empty_regions(w, &present);
        drop(present);
        let topology = if m.faces.is_empty() { Topology::default() } else { topology(&m.faces)? };
        let q = Matrix3::from_columns(&plan.axes.map(nalgebra::Vector3::from));
        let header = SurfaceHeader {
            frame: plan.frame,
            work_volume: plan.volume,
            resolution: grid.cell,
            unit: MODEL_UNITS.into(),
            kernel: HEIGHT_KERNEL.into(),
            params: plan.params.clone(),
            threshold: plan.threshold,
            vertices: m.positions.len() as u64,
            faces: m.faces.len() as u64,
            supported_area: faces_area(&m.positions, &m.faces),
            topology,
            colour: None,
            decimation: None,
            height_field: Some(HeightField {
                cell_rule: plan.rule.word().into(),
                cell_size: grid.cell,
                origin: grid.origin,
                size: grid.size,
                up: [q[(0, 2)], q[(1, 2)], q[(2, 2)]],
                step_limit: STEP_LIMIT * grid.cell,
                source_cloud: plan.cloud,
                source_spacing: plan.spacing,
                support: CARRIED_SUPPORT.into(),
                cells: (w * h) as u64 - empty,
                empty_cells: empty,
                empty_regions: regions,
                outside_cells: outside,
                below_threshold: plan.below_threshold,
            }),
        };
        let surface = SurfaceMesh {
            header,
            positions: m.positions,
            ids: m.ids,
            faces: m.faces,
            vertex_support: m.vertex_support,
            face_support: m.face_support,
            colours: None,
            observed: None,
            needs: Vec::new(),
        };
        let (_, bytes) = surface.into_encoded().map_err(|e| wrong_input(e.to_string()))?;
        put(env, &bytes)
    }
}

/// The planning rounds of a height field: the plan; the tiles and the join; the colours.
pub(super) fn plan(inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
    let threshold = effective_threshold(inputs.settings).map_err(StageError::Invalid)?;
    let colours = colours_on(inputs.settings).map_err(StageError::Invalid)?;
    let names: BTreeSet<&str> = inputs.tasks.iter().map(|t| t.name.as_str()).collect();
    if names.is_empty() {
        let read = |r: &str| {
            inputs
                .reads
                .get(r)
                .copied()
                .ok_or_else(|| StageError::Invalid(format!("the {r} result is not bound")))
        };
        let mut params: BTreeMap<String, String> = BTreeMap::new();
        params.insert(PARAM_THRESHOLD.into(), threshold.to_string());
        for key in [PARAM_PARTIAL, PARAM_COMPONENT] {
            if let Some(v) = inputs.settings.get(key) {
                params.insert(key.into(), v.clone());
            }
        }
        // The rule and the cell size always as resolved: a changed default is another task.
        for key in [CELL_RULE, CELL_SIZE] {
            let spec = INFO.param(key).ok_or_else(|| StageError::Invalid(format!("no parameter {key}")))?;
            let value = inputs.settings.get(key).map_or(spec.default, String::as_str);
            params.insert(key.into(), spec.check(value).map_err(StageError::Invalid)?);
        }
        put_hand_param(inputs, &mut params)?;
        let task = PlannedTask {
            name: "height_plan".into(),
            kind: &PLAN,
            items: vec![],
            item_specs: vec![],
            inputs: vec![read("c06")?, read("c04")?],
            after: vec![],
            after_items: vec![],
            params,
        };
        return Ok(Planned { tasks: vec![task], complete: false });
    }
    if names.contains("heights") {
        if !colours {
            return Ok(Planned { tasks: vec![], complete: true });
        }
        let geometry = output_of(inputs, "heights")?;
        let header = surface_header(inputs.store, &geometry)?;
        if header.faces == 0 {
            return Ok(Planned { tasks: vec![], complete: true });
        }
        let plan = load_plan(inputs.store, &output_of(inputs, "height_plan")?)?;
        return Ok(Planned {
            tasks: colour_tasks(inputs.store, geometry, plan.cameras, &header, &inputs.budget)?,
            complete: true,
        });
    }
    let plan_out = output_of(inputs, "height_plan")?;
    let plan = match get_json::<HeightOutcome>(inputs.store, &plan_out, PLAN_KIND)? {
        HeightOutcome::Plan(p) => p,
        HeightOutcome::Refused { .. } => return Ok(Planned { tasks: vec![], complete: true }),
    };
    let mut tasks = Vec::new();
    for t in &plan.tiles {
        let w = plan.grid.window(t.tile);
        let memory = MEMORY_BASE + BYTES_PER_POINT * t.points + 32 * w.cells() as u64;
        tasks.push(PlannedTask {
            name: format!("cells-{}-{}", t.tile[0], t.tile[1]),
            kind: &CELLS,
            items: vec![],
            item_specs: vec![],
            inputs: vec![plan_out],
            after: vec![],
            after_items: vec![],
            params: [
                (PARAM_TILE.to_string(), tile_text(t.tile)),
                (PARAM_MEMORY.to_string(), memory.to_string()),
            ]
            .into(),
        });
    }
    let cells = u64::from(plan.grid.size[0]) * u64::from(plan.grid.size[1]);
    tasks.push(PlannedTask {
        name: "heights".into(),
        kind: &HEIGHTS,
        items: vec![],
        item_specs: vec![],
        inputs: vec![plan_out],
        after: plan.tiles.iter().map(|t| format!("cells-{}-{}", t.tile[0], t.tile[1])).collect(),
        after_items: vec![],
        params: [(PARAM_MEMORY.to_string(), (MEMORY_BASE + BYTES_PER_CELL * cells).to_string())].into(),
    });
    Ok(Planned { tasks, complete: false })
}

/// The product of a height field, checked: the frame and the volume of the plan, every vertex
/// inside the volume, the colours as the step asks.
pub(super) fn assemble(inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
    let plan_hash = output_of(inputs, "height_plan")?;
    let plan = match get_json::<HeightOutcome>(inputs.store, &plan_hash, PLAN_KIND)? {
        HeightOutcome::Plan(p) => p,
        HeightOutcome::Refused { code, detail } => {
            return Ok(Assembled::NoValidSolution { reason: format!("{code}: {detail}") });
        }
    };
    let geometry = output_of(inputs, "heights")?;
    let header = surface_header(inputs.store, &geometry)?;
    if header.faces == 0 {
        let hf = header.height_field.as_ref();
        return Ok(Assembled::NoValidSolution {
            reason: format!(
                "empty_surface: no triangle of three adjacent cells with a height ({} cells with a height, {} without)",
                hf.map_or(0, |h| h.cells),
                hf.map_or(0, |h| h.empty_cells)
            ),
        });
    }
    let colours = colours_on(inputs.settings).map_err(StageError::Invalid)?;
    let surface_hash = if colours { output_of(inputs, "finish")? } else { geometry };
    let surface = read_surface_mesh(inputs.store, &surface_hash)?;
    if surface.header.frame != plan.frame || surface.header.work_volume != plan.volume {
        return Err(StageError::Invalid(
            "the height field is not in the frame and work volume of its plan".into(),
        ));
    }
    if surface.header.height_field.is_none() {
        return Err(StageError::Invalid("the surface does not say it is a height field".into()));
    }
    match (colours, surface.colours.is_some() && surface.header.colour.is_some()) {
        (true, false) => return Err(StageError::Invalid("the surface has no colours".into())),
        (false, true) => {
            return Err(StageError::Invalid(
                "the surface has colours, and the step's colours are off".into(),
            ));
        }
        _ => {}
    }
    let tolerance = super::CONTAINMENT_TOLERANCE * plan.grid.cell;
    let grown = VolumeBox {
        min: plan.volume.min.map(|v| v - tolerance),
        max: plan.volume.max.map(|v| v + tolerance),
        ..plan.volume
    };
    let check = HeightFrame::new(Matrix3::from_columns(&plan.axes.map(nalgebra::Vector3::from)), &grown)
        .map_err(|e| StageError::Invalid(e.to_string()))?;
    if let Some(p) = surface.positions.iter().find(|p| !check.inside(p)) {
        return Err(StageError::Invalid(format!("a vertex {p:?} is outside the work volume")));
    }
    let mut usable = BTreeMap::new();
    usable.insert(USABLE_FACES.to_string(), surface.faces.len().to_string());
    usable.insert(USABLE_VERTICES.to_string(), surface.positions.len().to_string());
    if let Some(h) = &surface.header.height_field {
        usable.insert("diag_cells_empty".to_string(), h.empty_cells.to_string());
        usable.insert("diag_regions_empty".to_string(), h.empty_regions.to_string());
    }
    let state =
        inputs.reads.get("c04").copied().ok_or_else(|| StageError::Invalid("c04 is not bound".into()))?;
    let mut content = ProductContent {
        product: PRODUCT.into(),
        product_version: PRODUCT_VERSION,
        payloads: vec![
            RoleHash { role: ROLE_SURFACE.into(), hash: surface_hash },
            RoleHash { role: ROLE_CAMERAS.into(), hash: plan.cameras },
            RoleHash { role: ROLE_PLAN.into(), hash: plan_hash },
        ],
        inputs: vec![
            RoleHash { role: "c06".into(), hash: plan.cloud },
            RoleHash { role: "c04".into(), hash: state },
        ],
        frame: Some(plan.frame),
        defines: vec![],
        solution_status: plan.status,
        usable,
        items: plan.items.clone(),
        limits: plan.limits.clone(),
    };
    if colours {
        let cameras = read_cameras(inputs.store, &plan.cameras, &plan.frame)?;
        content.limits.extend(other_lens_limit(&cameras));
    }
    content.normalise();
    let (_, bytes) = content.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
    let header = inputs
        .store
        .put(scope, &bytes, parallaxcraft_artifact::NameRule::Container)
        .map_err(|e| StageError::Unavailable(e.to_string()))?
        .name;
    Ok(Assembled::Product { header, content: Box::new(content) })
}
