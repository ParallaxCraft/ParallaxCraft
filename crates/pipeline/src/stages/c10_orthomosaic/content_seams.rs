//! The seam tasks of C10 (FV-01; plans/fv/dense.md §5.14a, "Seams moved by image content"; the
//! method is `parallaxcraft_raster::content_seams`). With the step setting `seams` = `content` the colour
//! tasks walk up to [`SEAM_SOURCES`] valid sources of each pixel with their scores, the windows
//! colour them all, and these tasks take the place of the merges:
//!
//! | Kind | Split | Output |
//! | --- | --- | --- |
//! | `c10.stack` | one per colour task (`stack-k`), after it and every window | its tiles with every valid source of each pixel and its colour ([`StackTile`]), and per tile the inputs of its seam pixels ([`SeamInputs`]) |
//! | `c10.seam_pass` | per pass (4 · [`SEAM_SWEEPS`]), one per square of the pass that holds an occupied tile ([`squares`]), after the stack tasks whose tiles meet its window and the squares of the pass before that meet its labels | the square's labels after the pass ([`SquareOut`]); the first pass also gives the sums of the start labels, the last the sums of the final labels |
//! | `c10.seam_apply` | one per colour task, named `merge-k` so that the blend, the enhancement and the fill read it as a merge, after its stack task and the last pass's squares that meet its tiles and the margin of their targets | its tiles: each observed pixel from the image of its seam pixel where that image has a valid sample on it, else from its first source; with the blend, the second source is the image across the nearest seam of the labels where it has a valid sample, else the first other valid one in score order ([`Tiles`]) |
//!
//! A square's solve reads only its square, the next lines and the inputs within the mean's reach
//! of them, so its memory follows [`SEAM_BLOCK`], not the raster. From the second sweep on, a
//! square whose labels read are those it read one sweep before gives that sweep's result again,
//! so it copies it and does not solve (the early stop of the design, per block). The labels of the whole lattice
//! do not depend on the tile size, the tasks or their order. With `seams` = `score` (the default)
//! none of this is planned and the colour, window and merge tasks keep their keys.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_raster::blend::Second;
use parallaxcraft_raster::content_seams::{
    Labels, Prepared, SEAM_BLOCK, SEAM_CELLS, SEAM_SOURCES, SEAM_SWEEPS, SeamInputs, SeamRect, SeamSettings,
    SeamSums, SolveStats, Stack, StackTile, choose, label_margin, solve_square, square_labels_rect,
    square_sums, square_window, squares,
};
use parallaxcraft_raster::grid::{Pixels, Reason, State};
use parallaxcraft_raster::product::{TileEntry, TileHeader, TileOutcome};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{
    BLOCK_SIDE, Encoded, GEOMETRY_KIND, Geometry, MEMORY_BASE, PARAM_MEMORY, PARAM_TASK, Payload, RasterPlan,
    TILES_KIND, Tiles, WINDOW_KIND, Window, declared_memory, encoded_layers, get_json, index_param,
    kind_info, payload_chunk, payload_container, plan_of, put_packed, put_tiles, read_colours, wrong_input,
};
use crate::info::{BLEND, BLEND_OFF, CONTENT, SEAM_SCALE, SEAM_STAY, SEAMS};
use crate::stage::{Names, PlannedTask};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

const STACKED_KIND: &str = "c10.stacked";
const STACK_TILE_KIND: &str = "c10.stack_tile";
const INPUTS_KIND: &str = "c10.seam_inputs";
const SQUARE_KIND: &str = "c10.seam_square";
const LABELS_KIND: &str = "c10.seam_labels";
/// The parameters of a pass task: its pass, its square, and how many of its inputs after the plan
/// are stack outputs (the rest are the squares of the pass before, and from the second sweep on,
/// last, its own square one sweep before).
const PARAM_PASS: &str = "pass";
const PARAM_SQUARE: &str = "square";
const PARAM_STACKS: &str = "stacks";

/// The memory of a stack task per pixel of its tiles: each source's stack entry as read (15) and
/// written (7), the colours (3), and the inputs of the seam pixels (a cell of 44 per source).
const STACK_PER_SOURCE: u64 = 15 + 7 + 3 + 44;
/// The memory of a pass task per seam pixel of its inputs, as read (the chunks of the tiles that
/// meet its window) and assembled (its window): the count and place (8) and up to [`SEAM_CELLS`]
/// cells of 40.
const PASS_PER_INPUT_PIXEL: u64 = 8 + SEAM_CELLS as u64 * 40;
/// Per seam pixel of its window: one image's table of the mean at a time (32; an image's box is
/// within the window).
const PASS_PER_WINDOW_PIXEL: u64 = 32;
/// Per seam pixel of its labels: the start label and place (8), the prepared cells (32 each) and
/// those with a feature (16 each), the labels read, solved and kept (12), and the block's graph
/// and max-flow (about 80).
const PASS_PER_LABEL_PIXEL: u64 = 8 + SEAM_CELLS as u64 * (32 + 16) + 12 + 80;
/// The memory of an apply task per pixel of its tiles: the stack read, the tile and its second
/// sources, and the encoded tile.
const APPLY_PER_PIXEL: u64 = (SEAM_SOURCES as u64) * 7 + 64;
/// The memory of an apply task per square it reads (its labels, decoded and as read: 8 per seam
/// pixel), and per seam pixel of a tile's labels with their margin (the assembled label, 4, and
/// the targets' window over them, at most 32 per lattice point).
const APPLY_PER_SQUARE: u64 = (SEAM_BLOCK as u64) * (SEAM_BLOCK as u64) * 8;
const APPLY_PER_LABEL_PIXEL: u64 = 4 + 32;

/// The seam settings of a step: `None` with `seams` = `score` (the default).
pub(super) fn settings_of(settings: &BTreeMap<String, String>) -> Result<Option<SeamSettings>, String> {
    if settings.get(SEAMS).is_none_or(|v| v != CONTENT) {
        return Ok(None);
    }
    let mut out = SeamSettings::default();
    if let Some(v) = settings.get(SEAM_SCALE) {
        out.level = SeamSettings::level_of(v)
            .ok_or_else(|| format!("{SEAM_SCALE}: {v} is not full, 1/2, 1/4 or 1/8"))?;
    }
    if let Some(v) = settings.get(SEAM_STAY) {
        out.stay = v
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s >= 0.0)
            .ok_or_else(|| format!("{SEAM_STAY}: {v} is not a number of at least 0"))?;
    }
    Ok(Some(out))
}

/// The task parameters of the seam settings (on the colour, stack, pass and apply tasks).
pub(super) fn params_of(s: &SeamSettings) -> BTreeMap<String, String> {
    BTreeMap::from([
        (SEAMS.to_string(), CONTENT.to_string()),
        (SEAM_SCALE.to_string(), SeamSettings::scale_word(s.level).to_string()),
        (SEAM_STAY.to_string(), s.stay.to_string()),
    ])
}

/// Whether a task's parameters ask for the seam step.
pub(super) fn content(params: &BTreeMap<String, String>) -> bool {
    params.get(SEAMS).is_some_and(|v| v == CONTENT)
}

fn task_settings(params: &BTreeMap<String, String>) -> Result<SeamSettings, TaskFailure> {
    settings_of(params)
        .map_err(wrong_input)?
        .ok_or_else(|| wrong_input("a seam task without seams = content"))
}

/// The output of a stack task.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stacked {
    /// Each tile's outcome: a [`StackTile`] payload, or valid empty.
    pub tiles: Vec<TileEntry>,
    /// The inputs of each tile with an observed pixel: `(tx, ty, payload)`.
    pub inputs: Vec<(u32, u32, ContentHash)>,
    pub layered: u64,
    /// The observed pixels of its tiles.
    pub observed: u64,
    /// With the ghosting filter, the counts of its observed pixels ([`Tiles::ghost`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ghost: Option<parallaxcraft_raster::ghost::PixelCounts>,
}

/// The output of a pass task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SquareOut {
    pub pass: u32,
    pub square: SeamRect,
    pub labels: ContentHash,
    /// The digest of the labels it read (the encoded labels' container name); none in the first
    /// pass, which reads the start labels.
    pub read: Option<ContentHash>,
    pub stats: SolveStats,
    /// Of the first pass: the sums of the start labels over the square.
    pub before: Option<SeamSums>,
    /// Of the last pass: the sums of the final labels over the square.
    pub after: Option<SeamSums>,
}

/// The seam rectangle of a tile.
fn tile_seams(plan: &RasterPlan, level: u32, tx: u32, ty: u32) -> SeamRect {
    let r = plan.grid.tile_rect(plan.tile_size, tx, ty);
    let side = 1u32 << level;
    SeamRect { x0: r.x0 >> level, y0: r.y0 >> level, w: r.w.div_ceil(side), h: r.h.div_ceil(side) }
}

/// The seam pixels whose labels an apply task reads for a tile: the tile's and those of the
/// targets of its blend's second sources around it ([`label_margin`]).
fn apply_labels(plan: &RasterPlan, level: u32, tx: u32, ty: u32) -> SeamRect {
    let side = 1u32 << level;
    let size = (plan.grid.width.div_ceil(side), plan.grid.height.div_ceil(side));
    tile_seams(plan, level, tx, ty).grown(label_margin(level), size)
}

/// The tiles whose seam pixels meet a seam rectangle.
fn tiles_meeting(plan: &RasterPlan, level: u32, r: &SeamRect) -> Vec<(u32, u32)> {
    if r.is_empty() {
        return Vec::new();
    }
    let t = u64::from(plan.tile_size);
    let (nx, ny) = plan.grid.tiles(plan.tile_size);
    let lo = |v: u32| ((u64::from(v) << level) / t) as u32;
    let hi = |v: u32| (u64::from(v) << level).div_ceil(t) as u32;
    let (x0, x1) = (lo(r.x0), hi(r.x0 + r.w).min(nx));
    let (y0, y1) = (lo(r.y0), hi(r.y0 + r.h).min(ny));
    (y0..y1).flat_map(|ty| (x0..x1).map(move |tx| (tx, ty))).collect()
}

fn square_param(r: &SeamRect) -> String {
    format!("{},{},{},{}", r.x0, r.y0, r.w, r.h)
}

fn parse_square(v: &str) -> Option<SeamRect> {
    let n: Vec<u32> = v.split(',').map(|s| s.parse().ok()).collect::<Option<_>>()?;
    match n[..] {
        [x0, y0, w, h] => Some(SeamRect { x0, y0, w, h }),
        _ => None,
    }
}

/// The seam tasks of a planned raster with the seam step (module document): the stack, pass and
/// apply tasks, for the colour tasks of `order` (`BLOCK_SIDE²` tiles each, `colour-k`) and the
/// windows `windows`. `params` are the step's seam parameters and the blend's when off.
pub(super) fn plan_tasks(
    plan: &RasterPlan,
    output: ContentHash,
    order: &[(u32, u32)],
    settings: &SeamSettings,
    params: &BTreeMap<String, String>,
    windows: &[String],
) -> Vec<PlannedTask> {
    let per_task = (BLOCK_SIDE * BLOCK_SIDE) as usize;
    let task_of: BTreeMap<(u32, u32), usize> =
        order.iter().enumerate().map(|(i, &k)| (k, i / per_task)).collect();
    let tile_px = u64::from(plan.tile_size) * u64::from(plan.tile_size);
    let mut tasks = Vec::new();
    for (k, group) in order.chunks(per_task).enumerate() {
        let mut after = vec![format!("colour-{k}")];
        after.extend(windows.iter().cloned());
        let mut p = params.clone();
        p.insert(PARAM_TASK.to_string(), k.to_string());
        let memory =
            MEMORY_BASE + group.len() as u64 * tile_px * (32 + u64::from(SEAM_SOURCES) * STACK_PER_SOURCE);
        p.insert(PARAM_MEMORY.to_string(), memory.to_string());
        tasks.push(PlannedTask {
            name: format!("stack-{k}"),
            kind: &STACK,
            items: vec![],
            item_specs: vec![],
            inputs: vec![output],
            after,
            after_items: vec![],
            params: p,
        });
    }
    let level = settings.level;
    let size = settings.lattice((plan.grid.width, plan.grid.height));
    // The passes: a square is planned when it holds a pixel of an occupied tile.
    let occupied: BTreeSet<(u32, u32)> = task_of.keys().copied().collect();
    let holds = |r: &SeamRect| tiles_meeting(plan, level, r).iter().any(|t| occupied.contains(t));
    let mut before: Vec<(String, SeamRect)> = Vec::new();
    for pass in 0..4 * SEAM_SWEEPS {
        let mut this = Vec::new();
        for (i, (_, sq)) in squares(size, pass, SEAM_BLOCK).into_iter().enumerate() {
            if !holds(&sq) {
                continue;
            }
            let name = format!("seam-{pass}-{i}");
            let window = square_window(&sq, size, level);
            let stacks: BTreeSet<usize> =
                tiles_meeting(plan, level, &window).iter().filter_map(|t| task_of.get(t).copied()).collect();
            let labels = square_labels_rect(&sq, size);
            let mut after: Vec<String> = stacks.iter().map(|k| format!("stack-{k}")).collect();
            after.extend(before.iter().filter(|(_, r)| !r.meet(&labels).is_empty()).map(|(n, _)| n.clone()));
            if pass >= 4 {
                after.push(format!("seam-{}-{i}", pass - 4));
            }
            let mut p = params.clone();
            p.remove(BLEND);
            p.insert(PARAM_PASS.to_string(), pass.to_string());
            p.insert(PARAM_SQUARE.to_string(), square_param(&sq));
            p.insert(PARAM_STACKS.to_string(), stacks.len().to_string());
            let read: u64 = tiles_meeting(plan, level, &window)
                .iter()
                .filter(|t| task_of.contains_key(t))
                .map(|&(tx, ty)| tile_seams(plan, level, tx, ty).len() as u64)
                .sum();
            let memory = MEMORY_BASE
                + read * PASS_PER_INPUT_PIXEL
                + window.len() as u64 * (PASS_PER_INPUT_PIXEL + PASS_PER_WINDOW_PIXEL)
                + labels.len() as u64 * PASS_PER_LABEL_PIXEL;
            p.insert(PARAM_MEMORY.to_string(), memory.to_string());
            tasks.push(PlannedTask {
                name: name.clone(),
                kind: &PASS,
                items: vec![],
                item_specs: vec![],
                inputs: vec![output],
                after,
                after_items: vec![],
                params: p,
            });
            this.push((name, sq));
        }
        before = this;
    }
    for (k, group) in order.chunks(per_task).enumerate() {
        let mut after = vec![format!("stack-{k}")];
        let mut read = BTreeSet::new();
        for &(tx, ty) in group {
            let r = apply_labels(plan, level, tx, ty);
            read.extend(before.iter().filter(|(_, s)| !s.meet(&r).is_empty()).map(|(n, _)| n.clone()));
        }
        let squares = read.len() as u64;
        after.extend(read);
        let labels: u64 = group.iter().map(|&(tx, ty)| apply_labels(plan, level, tx, ty).len() as u64).sum();
        let memory = MEMORY_BASE
            + group.len() as u64 * tile_px * APPLY_PER_PIXEL
            + squares * APPLY_PER_SQUARE
            + labels * APPLY_PER_LABEL_PIXEL;
        let mut p = params.clone();
        p.insert(PARAM_MEMORY.to_string(), memory.to_string());
        tasks.push(PlannedTask {
            name: format!("merge-{k}"),
            kind: &APPLY,
            items: vec![],
            item_specs: vec![],
            inputs: vec![output],
            after,
            after_items: vec![],
            params: p,
        });
    }
    tasks
}

/// An apply task's tile: its entry, its payload, and its pixels whose image changed.
type Applied = (TileEntry, Option<Payload>, u64);

#[derive(Debug)]
pub(super) struct StackTask;
#[derive(Debug)]
pub(super) struct PassTask;
#[derive(Debug)]
pub(super) struct ApplyTask;

pub(super) static STACK: StackTask = StackTask;
pub(super) static PASS: PassTask = PassTask;
pub(super) static APPLY: ApplyTask = ApplyTask;

/// A colour task's tile with the seam step: its stack with the scores, or its uniform empty
/// outcome.
pub(super) fn encoded_stack(tx: u32, ty: u32, px: &Pixels, stack: Stack) -> Result<Encoded, TaskFailure> {
    if let Some(reason) = px.uniform_empty() {
        return Ok((TileEntry { tx, ty, outcome: TileOutcome::Empty { reason } }, None));
    }
    let tile = StackTile { tx, ty, state: px.state.clone(), reason: px.reason.clone(), stack };
    let (hash, bytes) = payload_container(STACK_TILE_KIND, tile.encode(true))?;
    Ok((TileEntry { tx, ty, outcome: TileOutcome::Payload { hash } }, Some((hash, bytes))))
}

fn read_stack_tile(store: &dyn ArtifactStore, hash: &ContentHash) -> Result<StackTile, TaskFailure> {
    let bytes = payload_chunk(store, STACK_TILE_KIND, hash)?;
    StackTile::decode(&bytes).map_err(|e| wrong_input(format!("{hash}: {e}")))
}

impl TaskKind for StackTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.stack")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let task = index_param(&input.params, PARAM_TASK)?;
        let settings = task_settings(&input.params)?;
        let [plan, geometry, windows @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a stack task reads the plan, its geometry and the windows"));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let g: Geometry = get_json(store, geometry, GEOMETRY_KIND)?;
        // The colours of each photo for this task's pixels, in the order they were asked: pixel
        // order, and each pixel's sources in score order.
        let mut streams: BTreeMap<u64, std::vec::IntoIter<[u8; 3]>> = BTreeMap::new();
        for name in windows {
            let w: Window = get_json(store, name, WINDOW_KIND)?;
            let Some(hash) = w.colours.get(&task) else { continue };
            for (image, colours) in read_colours(store, hash)? {
                if streams.insert(image, colours.into_iter()).is_some() {
                    return Err(wrong_input(format!("two windows coloured image {image}")));
                }
            }
        }
        let mut out = Stacked { layered: g.layered, ghost: g.ghost, ..Stacked::default() };
        let mut packed: Vec<Payload> = Vec::new();
        for e in g.tiles {
            let TileOutcome::Payload { hash } = e.outcome else {
                out.tiles.push(e);
                continue;
            };
            let mut tile = read_stack_tile(store, &hash)?;
            if (tile.tx, tile.ty) != (e.tx, e.ty) {
                return Err(wrong_input(format!("{hash} is not tile {}:{}", e.tx, e.ty)));
            }
            for s in &mut tile.stack.sources {
                s.rgb = streams.get_mut(&u64::from(s.image)).and_then(Iterator::next).ok_or_else(|| {
                    wrong_input(format!("no colour of image {} for a pixel's source", s.image))
                })?;
            }
            let rect = plan.grid.tile_rect(plan.tile_size, e.tx, e.ty);
            let inputs = SeamInputs::of_stack(&tile.stack, (rect.x0, rect.y0), settings.level);
            out.observed += inputs.observed.iter().map(|&o| u64::from(o)).sum::<u64>();
            let (ih, ib) = payload_container(INPUTS_KIND, inputs.encode())?;
            out.inputs.push((e.tx, e.ty, ih));
            packed.push((ih, ib));
            let (sh, sb) = payload_container(STACK_TILE_KIND, tile.encode(false))?;
            out.tiles.push(TileEntry { tx: e.tx, ty: e.ty, outcome: TileOutcome::Payload { hash: sh } });
            packed.push((sh, sb));
        }
        if let Some((image, _)) = streams.iter().find(|(_, s)| s.len() > 0) {
            return Err(wrong_input(format!("colours of image {image} that no pixel took")));
        }
        let names = Names::needs(
            out.tiles
                .iter()
                .filter_map(|t| match t.outcome {
                    TileOutcome::Payload { hash } => Some(hash),
                    TileOutcome::Empty { .. } => None,
                })
                .chain(out.inputs.iter().map(|i| i.2)),
        );
        put_packed(env, STACKED_KIND, &out, &names, packed)
    }
}

impl TaskKind for PassTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.seam_pass")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let settings = task_settings(&input.params)?;
        let pass = index_param(&input.params, PARAM_PASS)?;
        let stacks = index_param(&input.params, PARAM_STACKS)? as usize;
        let square = input
            .params
            .get(PARAM_SQUARE)
            .and_then(|v| parse_square(v))
            .ok_or_else(|| wrong_input("no square of a pass task"))?;
        let [plan, rest @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a pass task reads the plan"));
        };
        if rest.len() < stacks {
            return Err(wrong_input("a pass task reads fewer stack outputs than it names"));
        }
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let size = settings.lattice((plan.grid.width, plan.grid.height));
        let window = square_window(&square, size, settings.level);
        let labels_rect = square_labels_rect(&square, size);
        // The inputs of the window's seam pixels, read on the task's threads.
        // The labels of the pass before (none in the first pass: the start labels) and, from the
        // second sweep on, the square's output one sweep before.
        let (squares_before, again) = match &rest[stacks..] {
            all if pass < 4 => (all, None),
            [b @ .., last] => (b, Some(get_json::<SquareOut>(store, last, SQUARE_KIND)?)),
            [] => return Err(wrong_input("a pass task of the second sweep reads no square")),
        };
        let read = if pass == 0 {
            None
        } else {
            let mut parts = Vec::new();
            for name in squares_before {
                let o: SquareOut = get_json(store, name, SQUARE_KIND)?;
                if o.pass + 1 != pass {
                    return Err(wrong_input(format!("a square of pass {} read by pass {pass}", o.pass)));
                }
                let bytes = payload_chunk(store, LABELS_KIND, &o.labels)?;
                parts.push(Labels::decode(&bytes).map_err(|e| wrong_input(format!("{}: {e}", o.labels)))?);
            }
            let labels = Labels::assemble(labels_rect, &parts);
            let digest = payload_container(LABELS_KIND, labels.encode())?.0;
            Some((labels, digest))
        };
        let last = pass + 1 == 4 * SEAM_SWEEPS;
        if let (Some(a), Some((_, digest))) = (&again, &read)
            && a.square == square
            && a.read == Some(*digest)
            && !last
        {
            // The same labels read as one sweep before: the same result, copied.
            let stats = SolveStats { cuts: 0, ..a.stats };
            let out =
                SquareOut { pass, square, labels: a.labels, read: a.read, stats, before: None, after: None };
            return put_packed(env, SQUARE_KIND, &out, &Names::needs([a.labels]), vec![]);
        }
        let mut wanted: Vec<ContentHash> = Vec::new();
        for name in &rest[..stacks] {
            let s: Stacked = get_json(store, name, STACKED_KIND)?;
            for (tx, ty, hash) in s.inputs {
                if !tile_seams(&plan, settings.level, tx, ty).meet(&window).is_empty() {
                    wanted.push(hash);
                }
            }
        }
        let chunks: Vec<SeamInputs> = wanted
            .par_iter()
            .map(|h| {
                let bytes = payload_chunk(store, INPUTS_KIND, h)?;
                SeamInputs::decode(&bytes).map_err(|e| wrong_input(format!("{h}: {e}")))
            })
            .collect::<Result<_, _>>()?;
        let inputs = SeamInputs::assemble(window, &chunks);
        drop(chunks);
        let prepared = Prepared::new(&settings, &inputs, labels_rect, size);
        drop(inputs);
        let (labels, digest) = match read {
            Some((labels, digest)) => (labels, Some(digest)),
            None => (prepared.start_labels(), None),
        };
        env.check_cancel()?;
        let (solved, stats) = match (&again, digest) {
            // The last pass with the same labels read: the result copied, the sums made.
            (Some(a), Some(d)) if a.square == square && a.read == Some(d) => {
                let bytes = payload_chunk(store, LABELS_KIND, &a.labels)?;
                let solved = Labels::decode(&bytes).map_err(|e| wrong_input(format!("{}: {e}", a.labels)))?;
                (solved, SolveStats { cuts: 0, ..a.stats })
            }
            _ => solve_square(&prepared, &labels, &square, pass, SEAM_BLOCK),
        };
        let before = (pass == 0).then(|| square_sums(&prepared, &labels, &square));
        let after = (pass + 1 == 4 * SEAM_SWEEPS)
            .then(|| square_sums(&prepared, &Labels::assemble(labels_rect, [&labels, &solved]), &square));
        let (lh, lb) = payload_container(LABELS_KIND, solved.encode())?;
        let out = SquareOut { pass, square, labels: lh, read: digest, stats, before, after };
        put_packed(env, SQUARE_KIND, &out, &Names::needs([lh]), vec![(lh, lb)])
    }
}

impl TaskKind for ApplyTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.seam_apply")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let settings = task_settings(&input.params)?;
        let blend = input.params.get(BLEND).is_none_or(|v| v != BLEND_OFF);
        let [plan, stacked, squares_out @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("an apply task reads the plan, its stack task and the last pass"));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let stacked: Stacked = get_json(store, stacked, STACKED_KIND)?;
        let mut parts = Vec::new();
        for name in squares_out {
            let o: SquareOut = get_json(store, name, SQUARE_KIND)?;
            if o.pass + 1 != 4 * SEAM_SWEEPS {
                return Err(wrong_input("an apply task reads a square of another pass than the last"));
            }
            let bytes = payload_chunk(store, LABELS_KIND, &o.labels)?;
            parts.push(Labels::decode(&bytes).map_err(|e| wrong_input(format!("{}: {e}", o.labels)))?);
        }
        let level = settings.level;
        let results: Vec<Result<Applied, TaskFailure>> = stacked
            .tiles
            .par_iter()
            .map(|e| {
                let TileOutcome::Payload { hash } = e.outcome else { return Ok((e.clone(), None, 0)) };
                let tile = read_stack_tile(store, &hash)?;
                let rect = plan.grid.tile_rect(plan.tile_size, e.tx, e.ty);
                let labels = Labels::assemble(apply_labels(&plan, level, e.tx, e.ty), &parts);
                let chosen = choose(&tile.stack, &plan.grid, &rect, level, &labels);
                let n = chosen.len();
                let mut px = Pixels::empty(rect.w, rect.h, Reason::SurfaceGap);
                px.state.copy_from_slice(&tile.state);
                px.reason.copy_from_slice(&tile.reason);
                let mut second = Second::none(n);
                let mut changed = 0u64;
                for (p, c) in chosen.into_iter().enumerate() {
                    let Some((first, other)) = c else { continue };
                    let sources = tile.stack.of(p);
                    px.state[p] = State::Observed as u8;
                    px.source[p] = sources[first].image;
                    px.rgb[3 * p..3 * p + 3].copy_from_slice(&sources[first].rgb);
                    changed += u64::from(first != 0);
                    if let Some(o) = other.filter(|_| blend) {
                        second.source[p] = sources[o].image;
                        second.rgb[3 * p..3 * p + 3].copy_from_slice(&sources[o].rgb);
                    }
                }
                let header = TileHeader { level: 0, tx: e.tx, ty: e.ty, width: rect.w, height: rect.h };
                let (entry, payload) = encoded_layers(header, &px, blend.then_some(&second))?;
                Ok((entry, payload, changed))
            })
            .collect();
        let mut out = Tiles { layered: stacked.layered, ghost: stacked.ghost, ..Tiles::default() };
        let mut packed = Vec::new();
        let mut changed = 0;
        for r in results {
            let (entry, payload, c) = r?;
            out.tiles.push(entry);
            packed.extend(payload);
            changed += c;
        }
        out.seam_changed = Some(changed);
        put_tiles(env, &out, packed)
    }
}

/// The report of the seam step from the outputs of its tasks (dense §5.14a, "Report"): the
/// product's usable values. `outputs` gives the stored output of a task of the stage by name.
pub(super) fn report(
    store: &dyn ArtifactStore,
    settings: &SeamSettings,
    outputs: &[(String, ContentHash)],
) -> Result<BTreeMap<String, String>, TaskFailure> {
    let (mut before, mut after) = (SeamSums::default(), SeamSums::default());
    let (mut blocks, mut cuts, mut changed, mut observed) = (0u64, 0u64, 0u64, 0u64);
    for (name, hash) in outputs {
        if name.starts_with("seam-") {
            let o: SquareOut = get_json(store, hash, SQUARE_KIND)?;
            blocks += u64::from(o.stats.free > 0);
            cuts += o.stats.cuts;
            if let Some(b) = &o.before {
                before.add(b);
            }
            if let Some(a) = &o.after {
                after.add(a);
            }
        } else if name.starts_with("merge-") {
            let t: Tiles = get_json(store, hash, TILES_KIND)?;
            changed += t.seam_changed.unwrap_or(0);
        }
    }
    for (name, hash) in outputs {
        if name.starts_with("stack-") {
            observed += get_json::<Stacked>(store, hash, STACKED_KIND)?.observed;
        }
    }
    let unit = f64::from(1u32 << settings.level);
    let stops = |v: i64| v as f64 / parallaxcraft_raster::content_seams::UNIT as f64;
    let mean = |s: &SeamSums| {
        if s.compared_pairs == 0 { 0.0 } else { stops(s.difference) / s.compared_pairs as f64 }
    };
    let share = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let mut u = BTreeMap::new();
    u.insert("seam_length_before".into(), format!("{}", before.seam_pairs as f64 * unit));
    u.insert("seam_length_after".into(), format!("{}", after.seam_pairs as f64 * unit));
    u.insert("seam_sum_before".into(), format!("{:.3}", stops(before.energy)));
    u.insert("seam_sum_after".into(), format!("{:.3}", stops(after.energy)));
    u.insert("seam_difference_before".into(), format!("{:.4}", mean(&before)));
    u.insert("seam_difference_after".into(), format!("{:.4}", mean(&after)));
    u.insert(
        "seam_uncompared_share".into(),
        format!(
            "{:.4}",
            share(after.seam_pairs - after.compared_pairs.min(after.seam_pairs), after.seam_pairs)
        ),
    );
    u.insert("seam_changed_share".into(), format!("{:.4}", share(changed, observed)));
    u.insert("seam_blocks".into(), blocks.to_string());
    u.insert("seam_cuts".into(), cuts.to_string());
    Ok(u)
}
