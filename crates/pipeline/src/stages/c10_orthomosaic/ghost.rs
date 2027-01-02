//! The ghosting filter tasks of C10 (FV-08; plans/fv/dense.md §5.14a "Ghosting filter", "Order
//! of the colour steps"; the method is `parallaxcraft_raster::ghost`). With the step setting
//! `ghosting_filter` = `on` they run before the colour tasks, which then skip the rejected
//! samples:
//!
//! | Kind | Split | Output |
//! | --- | --- | --- |
//! | `c10.ghost_cells` | one per colour task, the same tiles | per tile the windows of each cell in score order ([`encode_lists`]), and per window task the footprints its photos are asked for ([`encode_footprints`]) |
//! | `c10.ghost_window` | one per [`WINDOW_PHOTOS`] photos, after every cells task: each photo decoded once (the part under all its footprints) | per cells task, the box mean of each footprint ([`Window`]) |
//! | `c10.ghost` | one per colour task, the same tiles, after the windows and the cells tasks whose tiles meet the halo of its blocks | per tile the class and the rejected images of each cell ([`encode_masks`]), and per image its judged and rejected cells |
//!
//! The colour task of the same tiles reads the masks of its `c10.ghost` task. The cells and
//! window tasks take only the size (`ghosting_size`), so a change of the tolerance or the voters
//! reuses them and the photos are not read again. A block of tiles is judged from the cells of
//! its tiles and of [`Settings::halo`] cells about them, so the masks do not depend on the split
//! or the task order (`parallaxcraft_raster::ghost`, "The window and the split"). With the filter
//! off none of these tasks is planned and no key changes.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_raster::ghost::{
    self, Cells, Footprint, ImageCounts, MaskPart, Masks, Settings, cell_geometry, judge, lattice,
};
use parallaxcraft_raster::grid::Rect;
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{
    BLOCK_SIDE, Bytes, FORMAT_VERSION, Image, MEMORY_BASE, PARAM_MEMORY, PARAM_WINDOW, PARAM_WINDOW_PHOTOS,
    Parts, Payload, Photo, RasterPlan, TILES_KIND, Tiles, WINDOW_KIND, WINDOW_PHOTOS, Window,
    declared_memory, encode_colours, get_json, index_param, load_part, parse_tile, payload_chunk,
    payload_container, plan_of, put_packed, read_colours, read_photo, tile_name, window_photos, wrong_input,
};
use crate::info::{C10 as INFO, GHOSTING_FILTER, GHOSTING_SIZE, GHOSTING_TOLERANCE, GHOSTING_VIEWS};
use crate::stage::{Names, PlannedTask};
use crate::task::{KindInfo, STAT_RAY_QUERIES, TaskEnv, TaskFailure, TaskInput, TaskKind};

const CELLS_KIND: &str = "c10.ghost_cells";
const GHOST_WINDOW_KIND: &str = "c10.ghost_window";
const GHOST_KIND: &str = "c10.ghost";
const LISTS_KIND: &str = "c10.ghost_lists";
const FOOTPRINTS_KIND: &str = "c10.ghost_footprints";
const MASKS_KIND: &str = "c10.ghost_masks";
/// The parameters of a judge task: the indices of the cells tasks it reads (in its inputs after
/// the windows), and the count of its window inputs.
const PARAM_CELLS: &str = "cells";
const PARAM_WINDOWS: &str = "windows";
/// The parameter of a cells task: the windows of a cell that are judged
/// ([`Settings::windows`]).
const PARAM_JUDGED: &str = "judged";
/// The parameters of the index with the filter on: the count of judge inputs after the fill (the
/// colour tasks' outputs follow, as many), and the settings for the report.
pub(super) const PARAM_GHOST: &str = "ghost";

/// The memory of a cells task per window of a cell: its footprint, its place in the lists and
/// in the requests, and its share of the walk (ours).
const CELLS_PER_WINDOW: u64 = 64;
/// The memory of a judge task per window of a cell of its window: the window's colour and id,
/// its signal, and its share of the per-image planes and their reductions (ours).
const JUDGE_PER_WINDOW: u64 = 64;
/// The memory of a judge task of several blocks per window of a cell that waits for its block: the
/// window's colour and id, and its share of the cell's list (ours).
const KEPT_PER_WINDOW: u64 = 16;
/// The memory of a window task per footprint of its photos (the footprint and its colour).
const WINDOW_PER_FOOTPRINT: u64 = 32;

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo {
        id,
        version: FORMAT_VERSION * 1_000_000
            + parallaxcraft_raster::KERNEL_VERSION * 1000
            + parallaxcraft_visibility::KERNEL_VERSION * 100
            + ghost::VERSION,
        required: true,
        input_errors: &["wrong_input"],
        variants: 1,
    }
}

/// The level of the cells of a `ghosting_size` word.
fn level_of(size: &str) -> Option<u32> {
    match size {
        "full" => Some(0),
        "1/2" => Some(1),
        "1/4" => Some(2),
        "1/8" => Some(3),
        _ => None,
    }
}

/// The filter's settings and their canonical texts.
pub(super) type Filter = (Settings, BTreeMap<String, String>);

/// The filter of a step: none unless `ghosting_filter` is `on`; else its settings and their
/// canonical texts (the defaults where the step sets none).
pub(super) fn settings_of(settings: &BTreeMap<String, String>) -> Result<Option<Filter>, String> {
    if settings.get(GHOSTING_FILTER).is_none_or(|v| v != "on") {
        return Ok(None);
    }
    let mut texts = BTreeMap::new();
    for key in [GHOSTING_SIZE, GHOSTING_TOLERANCE, GHOSTING_VIEWS] {
        let spec = INFO.param(key).ok_or_else(|| format!("no parameter {key}"))?;
        let text = match settings.get(key) {
            Some(v) => spec.check(v)?,
            None => spec.default.to_string(),
        };
        texts.insert(key.to_string(), text);
    }
    parse(&texts).map(|s| Some((s, texts)))
}

/// The settings from their canonical texts.
fn parse(texts: &BTreeMap<String, String>) -> Result<Settings, String> {
    let get = |k: &str| texts.get(k).ok_or_else(|| format!("no {k}"));
    let size = get(GHOSTING_SIZE)?;
    let level = level_of(size).ok_or_else(|| format!("{GHOSTING_SIZE} {size:?}"))?;
    let tolerance = get(GHOSTING_TOLERANCE)?.parse().map_err(|_| GHOSTING_TOLERANCE.to_string())?;
    let views: u32 = get(GHOSTING_VIEWS)?.parse().map_err(|_| GHOSTING_VIEWS.to_string())?;
    if views < ghost::MIN_VIEWS {
        return Err(format!("{GHOSTING_VIEWS} is at least {}", ghost::MIN_VIEWS));
    }
    Ok(Settings { level, tolerance, views, ..Settings::default() })
}

/// The level of a task's `ghosting_size`.
fn task_level(params: &BTreeMap<String, String>) -> Result<u32, TaskFailure> {
    params
        .get(GHOSTING_SIZE)
        .and_then(|s| level_of(s))
        .ok_or_else(|| wrong_input("a ghosting task has no ghosting_size"))
}

/// The filter's report for the index ([`index_params`]): none when the filter was off; else from
/// its inputs after the fill, the judges and then as many merges.
pub(super) fn report(
    store: &dyn ArtifactStore,
    params: &BTreeMap<String, String>,
    inputs: &[ContentHash],
) -> Result<Option<ghost::Report>, TaskFailure> {
    let Some(judges) = params.get(PARAM_GHOST) else {
        return if inputs.is_empty() {
            Ok(None)
        } else {
            Err(wrong_input("the index reads only the plan and the fill"))
        };
    };
    let judges: usize = judges.parse().map_err(|_| wrong_input("the judge count of the index"))?;
    if inputs.len() != 2 * judges {
        return Err(wrong_input("the index's inputs are not the judges and the merges"));
    }
    let s = parse(params).map_err(wrong_input)?;
    let (judged, merges) = inputs.split_at(judges);
    let mut images: BTreeMap<u32, ImageCounts> = BTreeMap::new();
    for name in judged {
        for (image, c) in image_counts(store, name)? {
            let o = images.entry(image).or_default();
            o.judged += c.judged;
            o.rejected += c.rejected;
        }
    }
    let mut pixels = ghost::PixelCounts::default();
    for name in merges {
        if let Some(c) = get_json::<Tiles>(store, name, TILES_KIND)?.ghost {
            pixels.join(&c);
        }
    }
    let size = params.get(GHOSTING_SIZE).map_or("", String::as_str);
    Ok(Some(ghost::Report::new(size, &s, pixels, &images)))
}

/// The cells of a tile: the cells whose first pixel lies in it (a tile's side is a multiple of
/// a cell's).
fn tile_cells(plan: &RasterPlan, level: u32, tx: u32, ty: u32) -> Rect {
    let r = plan.grid.tile_rect(plan.tile_size, tx, ty);
    let side = 1u32 << level;
    let (x0, y0) = (r.x0 >> level, r.y0 >> level);
    Rect { x0, y0, w: (r.x0 + r.w).div_ceil(side) - x0, h: (r.y0 + r.h).div_ceil(side) - y0 }
}

/// The block of a tile.
fn block_of((tx, ty): (u32, u32)) -> (u32, u32) {
    (tx / BLOCK_SIDE, ty / BLOCK_SIDE)
}

/// The cell box of some tiles.
fn bounds(plan: &RasterPlan, level: u32, tiles: &[(u32, u32)]) -> Rect {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for &(tx, ty) in tiles {
        let r = tile_cells(plan, level, tx, ty);
        (x0, y0, x1, y1) = (x0.min(r.x0), y0.min(r.y0), x1.max(r.x0 + r.w), y1.max(r.y0 + r.h));
    }
    Rect { x0, y0, w: x1.saturating_sub(x0), h: y1.saturating_sub(y0) }
}

/// The window of a block: its cell box grown by the halo, within the lattice.
fn window_of(plan: &RasterPlan, s: &Settings, tiles: &[(u32, u32)]) -> Rect {
    let n = lattice((plan.grid.width, plan.grid.height), s.level);
    let b = bounds(plan, s.level, tiles);
    let h = s.halo();
    let (x0, y0) = (b.x0.saturating_sub(h), b.y0.saturating_sub(h));
    let (x1, y1) = ((b.x0 + b.w).saturating_add(h).min(n.0), (b.y0 + b.h).saturating_add(h).min(n.1));
    Rect { x0, y0, w: x1 - x0, h: y1 - y0 }
}

/// The tiles whose cells meet a cell rectangle.
fn tiles_meeting(plan: &RasterPlan, level: u32, r: &Rect) -> impl Iterator<Item = (u32, u32)> {
    let t = plan.tile_size >> level;
    let (tx0, ty0, tx1, ty1) = (r.x0 / t, r.y0 / t, (r.x0 + r.w).div_ceil(t), (r.y0 + r.h).div_ceil(t));
    (ty0..ty1).flat_map(move |ty| (tx0..tx1).map(move |tx| (tx, ty)))
}

/// The tasks of the filter for a planned raster, and the name of the judge task of each colour
/// task (in colour order). `geometry` are the inputs of a colour task, `shared` the parameters of
/// the tasks that cast rays, `photos` the photos of the component and the largest one's pixels.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_tasks(
    plan: &RasterPlan,
    output: ContentHash,
    geometry: &[ContentHash],
    order: &[(u32, u32)],
    shared: &BTreeMap<String, String>,
    filter: &Filter,
    (photos, photo_pixels): (usize, u64),
    parts: &Parts,
) -> (Vec<PlannedTask>, Vec<String>) {
    let (s, texts) = filter;
    let s = &s.fitted(lattice((plan.grid.width, plan.grid.height), s.level));
    let per_task = (BLOCK_SIDE * BLOCK_SIDE) as usize;
    let size = (GHOSTING_SIZE.to_string(), texts.get(GHOSTING_SIZE).cloned().unwrap_or_default());
    // A cell has at most the judged windows, and at most the photos of the component.
    let windows_per_cell = u64::from(s.windows()).min(photos as u64).max(1);
    let cells_of_tile = u64::from(plan.tile_size >> s.level).pow(2);
    let mut tasks = Vec::new();
    let groups: Vec<&[(u32, u32)]> = order.chunks(per_task).collect();
    for (k, group) in groups.iter().enumerate() {
        let mut params = shared.clone();
        params.insert(size.0.clone(), size.1.clone());
        params.insert(PARAM_JUDGED.to_string(), s.windows().to_string());
        params.insert(PARAM_WINDOW_PHOTOS.to_string(), WINDOW_PHOTOS.to_string());
        let lists = group.len() as u64 * cells_of_tile * windows_per_cell * CELLS_PER_WINDOW;
        let memory = MEMORY_BASE + parts.size(group).with(lists);
        params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        tasks.push(PlannedTask {
            name: format!("ghost-cells-{k}"),
            kind: &CELLS,
            items: group.iter().map(|&(tx, ty)| tile_name(tx, ty)).collect(),
            item_specs: vec![],
            inputs: geometry.to_vec(),
            after: std::iter::once(super::focus::FOCUS_TASK)
                .chain(std::iter::once(super::sharp::SHARP_TASK))
                .map(String::from)
                .collect(),
            after_items: vec![],
            params,
        });
    }
    let cells: Vec<String> = tasks.iter().map(|t| t.name.clone()).collect();
    let windows: Vec<String> =
        (0..photos.div_ceil(WINDOW_PHOTOS as usize)).map(|w| format!("ghost-window-{w}")).collect();
    // A photo's footprints: about one per cell of its pixels at the cells' size.
    let footprints = photo_pixels >> (2 * s.level);
    let window_memory = MEMORY_BASE
        + photo_pixels * super::PHOTO_PER_PIXEL
        + u64::from(WINDOW_PHOTOS) * footprints * WINDOW_PER_FOOTPRINT;
    for (w, name) in windows.iter().enumerate() {
        tasks.push(PlannedTask {
            name: name.clone(),
            kind: &GHOST_WINDOW,
            items: vec![],
            item_specs: vec![],
            inputs: vec![output],
            after: cells.clone(),
            after_items: vec![],
            params: BTreeMap::from([
                size.clone(),
                (PARAM_WINDOW_PHOTOS.to_string(), WINDOW_PHOTOS.to_string()),
                (PARAM_WINDOW.to_string(), w.to_string()),
                (PARAM_MEMORY.to_string(), window_memory.to_string()),
            ]),
        });
    }
    let task_of: BTreeMap<(u32, u32), usize> =
        order.iter().enumerate().map(|(i, &t)| (t, i / per_task)).collect();
    let mut judges = Vec::new();
    for (k, group) in groups.iter().enumerate() {
        let mut blocks: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
        for &tile in *group {
            blocks.entry(block_of(tile)).or_default().push(tile);
        }
        let mut read = BTreeSet::new();
        let mut window_cells = 0u64;
        let mut kept = BTreeSet::new();
        for tiles in blocks.values() {
            let w = window_of(plan, s, tiles);
            window_cells = window_cells.max(u64::from(w.w) * u64::from(w.h));
            read.extend(tiles_meeting(plan, s.level, &w).filter_map(|t| task_of.get(&t).copied()));
            kept.extend(tiles_meeting(plan, s.level, &w));
        }
        // The cells of one block are moved into its window; those of several are held beside it.
        let kept_cells = if blocks.len() > 1 { kept.len() as u64 * cells_of_tile } else { 0 };
        let mut after = windows.clone();
        after.extend(read.iter().map(|j| format!("ghost-cells-{j}")));
        let mut params = texts.clone();
        params
            .insert(PARAM_CELLS.to_string(), read.iter().map(usize::to_string).collect::<Vec<_>>().join(","));
        params.insert(PARAM_WINDOWS.to_string(), windows.len().to_string());
        let held = window_cells * JUDGE_PER_WINDOW + kept_cells * KEPT_PER_WINDOW;
        let memory = MEMORY_BASE + held * windows_per_cell;
        params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        let name = format!("ghost-{k}");
        tasks.push(PlannedTask {
            name: name.clone(),
            kind: &GHOST,
            items: group.iter().map(|&(tx, ty)| tile_name(tx, ty)).collect(),
            item_specs: vec![],
            inputs: vec![output],
            after,
            after_items: vec![],
            params,
        });
        judges.push(name);
    }
    (tasks, judges)
}

/// The index's parameters with the filter on: the count of judges and the report's settings.
pub(super) fn index_params(judges: usize, texts: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = texts.clone();
    out.insert(PARAM_GHOST.to_string(), judges.to_string());
    out
}

#[derive(Debug)]
pub(super) struct CellsTask;
#[derive(Debug)]
pub(super) struct GhostWindowTask;
#[derive(Debug)]
pub(super) struct GhostTask;

pub(super) static CELLS: CellsTask = CellsTask;
pub(super) static GHOST_WINDOW: GhostWindowTask = GhostWindowTask;
pub(super) static GHOST: GhostTask = GhostTask;

/// The output of a cells task: the lists of its tiles' cells, and per window task the footprints
/// asked of its photos.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GhostCells {
    lists: ContentHash,
    footprints: BTreeMap<u32, ContentHash>,
}

/// The output of a judge task: the masks of its tiles (a tile with no judged cell has none) and
/// per image its judged and rejected cells there.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GhostMasks {
    pub level: u32,
    pub tiles: Vec<MaskEntry>,
    pub images: BTreeMap<u32, ImageCounts>,
}

/// A tile's masks: its entry, its payload, and per image its judged and rejected cells.
type TileMasks = (MaskEntry, Option<Payload>, BTreeMap<u32, ImageCounts>);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MaskEntry {
    pub tx: u32,
    pub ty: u32,
    pub masks: Option<ContentHash>,
}

/// The windows of the cells of a task's tiles: a `c10.ghost_lists` container whose chunk 1 holds,
/// per tile, its indices `tx`, `ty` and cell rectangle (x0, y0, w, h), then per cell its window
/// count `n` and the `n` image ids in score order; u32 little-endian.
fn encode_lists(tiles: &[TileLists]) -> Result<Payload, TaskFailure> {
    let mut b = Vec::new();
    for ((tx, ty), r, lists) in tiles {
        for v in [*tx, *ty, r.x0, r.y0, r.w, r.h] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for list in lists {
            b.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for i in list {
                b.extend_from_slice(&i.to_le_bytes());
            }
        }
    }
    payload_container(LISTS_KIND, b)
}

/// A tile's cells with the image ids of their windows.
type TileLists = ((u32, u32), Rect, Vec<Vec<u32>>);

fn read_lists(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<TileLists>, TaskFailure> {
    let chunk = payload_chunk(store, LISTS_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let mut out = Vec::new();
    while !r.done() {
        let (tx, ty) = (r.u32()?, r.u32()?);
        let rect = Rect { x0: r.u32()?, y0: r.u32()?, w: r.u32()?, h: r.u32()? };
        let n = rect.w as usize * rect.h as usize;
        let mut lists = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let k = r.u32()? as usize;
            let mut list = Vec::with_capacity(k.min(1 << 16));
            for _ in 0..k {
                list.push(r.u32()?);
            }
            lists.push(list);
        }
        out.push(((tx, ty), rect, lists));
    }
    Ok(out)
}

/// A photo of a ghost window, its size and the footprints each cells task (its index) asks of it.
type AskedPhoto = (Photo, (u32, u32), Vec<(u32, Vec<Footprint>)>);

/// The footprints one cells task asks of a photo.
struct AskedCells {
    image: u64,
    photo: ContentHash,
    size: (u32, u32),
    footprints: Vec<Footprint>,
}

/// The footprints of a window task's photos from one cells task: a `c10.ghost_footprints`
/// container whose chunk 1 holds, per photo, its image id (u64), pinned hash (32 bytes), width,
/// height and footprint count `n` (u32 each), then `n` footprints (centre, edge along the
/// columns, edge along the rows: x, y as f32 each, and the sub-samples per side, u8);
/// little-endian.
fn encode_footprints(entries: &[AskedCells]) -> Result<Payload, TaskFailure> {
    let mut b = Vec::new();
    for a in entries {
        let n = u32::try_from(a.footprints.len()).map_err(|_| wrong_input("over 2³² footprints"))?;
        b.extend_from_slice(&a.image.to_le_bytes());
        b.extend_from_slice(a.photo.as_bytes());
        for v in [a.size.0, a.size.1, n] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for f in &a.footprints {
            for v in [f.centre, f.du, f.dv].iter().flatten() {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.push(f.k);
        }
    }
    payload_container(FOOTPRINTS_KIND, b)
}

fn read_footprints(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<AskedCells>, TaskFailure> {
    let chunk = payload_chunk(store, FOOTPRINTS_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let mut out = Vec::new();
    while !r.done() {
        let image = r.u64()?;
        let photo = ContentHash::from_bytes(r.take(32)?.try_into().map_err(|_| r.short())?);
        let size = (r.u32()?, r.u32()?);
        let n = r.u32()? as usize;
        let mut footprints = Vec::with_capacity(n.min(1 << 24));
        for _ in 0..n {
            let mut v = [0f32; 6];
            for x in &mut v {
                *x = f32::from_le_bytes(r.take(4)?.try_into().map_err(|_| r.short())?);
            }
            let k = r.take(1)?[0];
            if k == 0 || u32::from(k) > ghost::MAX_CELL_SUBSAMPLES {
                return Err(wrong_input(format!("{name}: a footprint's sub-samples are out of range")));
            }
            footprints.push(Footprint { centre: [v[0], v[1]], du: [v[2], v[3]], dv: [v[4], v[5]], k });
        }
        out.push(AskedCells { image, photo, size, footprints });
    }
    Ok(out)
}

/// The masks of a tile: a `c10.ghost_masks` container whose chunk 1 holds the cell rectangle
/// (x0, y0, w, h as u32), then per cell its class (u8), its rejected count `n` (u32) and the `n`
/// rejected image ids (u32, ascending); little-endian.
fn encode_masks(part: &MaskPart) -> Result<Payload, TaskFailure> {
    let mut b = Vec::new();
    for v in [part.rect.x0, part.rect.y0, part.rect.w, part.rect.h] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for (class, rejected) in part.class.iter().zip(&part.rejected) {
        b.push(*class);
        b.extend_from_slice(&(rejected.len() as u32).to_le_bytes());
        for i in rejected {
            b.extend_from_slice(&i.to_le_bytes());
        }
    }
    payload_container(MASKS_KIND, b)
}

fn read_masks(store: &dyn ArtifactStore, name: &ContentHash) -> Result<MaskPart, TaskFailure> {
    let chunk = payload_chunk(store, MASKS_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let rect = Rect { x0: r.u32()?, y0: r.u32()?, w: r.u32()?, h: r.u32()? };
    let n = rect.w as usize * rect.h as usize;
    let mut part = MaskPart { rect, class: Vec::with_capacity(n.min(1 << 20)), rejected: Vec::new() };
    for _ in 0..n {
        part.class.push(r.take(1)?[0]);
        let k = r.u32()? as usize;
        let mut list = Vec::with_capacity(k.min(1 << 16));
        for _ in 0..k {
            list.push(r.u32()?);
        }
        part.rejected.push(list);
    }
    if !r.done() {
        return Err(wrong_input(format!("{name}: bytes past the cells")));
    }
    Ok(part)
}

/// The judge tasks whose masks colour task `k` reads: its own judge, then those of the colour
/// groups (`order` in groups of `per_task` tiles) with a tile within `radius` tiles of one of its
/// own. With the blend the colour task selects the lattice points of a ring about its tiles
/// (`parallaxcraft_raster::seams::ring`) as their own tasks do, so it reads their masks too;
/// without, `radius` is 0.
pub(super) fn judges_read(
    judges: &[String],
    order: &[(u32, u32)],
    per_task: usize,
    k: usize,
    radius: u32,
) -> Vec<String> {
    let Some(own) = judges.get(k) else { return Vec::new() };
    let group_of: BTreeMap<(u32, u32), usize> = order
        .chunks(per_task.max(1))
        .enumerate()
        .flat_map(|(g, at)| at.iter().map(move |&t| (t, g)))
        .collect();
    let r = i64::from(radius);
    let mut near = std::collections::BTreeSet::new();
    for &(tx, ty) in order.chunks(per_task.max(1)).nth(k).unwrap_or(&[]) {
        for dy in -r..=r {
            for dx in -r..=r {
                let (x, y) = (i64::from(tx) + dx, i64::from(ty) + dy);
                if let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y))
                    && let Some(&g) = group_of.get(&(x, y))
                    && g != k
                {
                    near.insert(g);
                }
            }
        }
    }
    std::iter::once(own.clone()).chain(near.into_iter().filter_map(|g| judges.get(g).cloned())).collect()
}

/// The masks that a colour task reads: the outputs of the judge tasks of [`judges_read`] (the
/// tiles of each judge are its own, so the parts do not overlap).
pub(super) fn masks_for(
    store: &dyn ArtifactStore,
    plan: &RasterPlan,
    names: &[ContentHash],
) -> Result<Option<Masks>, TaskFailure> {
    let mut level = None;
    let mut parts = BTreeMap::new();
    for name in names {
        let m: GhostMasks = get_json(store, name, GHOST_KIND)?;
        if level.is_some_and(|l| l != m.level) {
            return Err(wrong_input("judges of different cell sizes"));
        }
        level = Some(m.level);
        for e in &m.tiles {
            if let Some(hash) = e.masks {
                parts.insert((e.tx, e.ty), read_masks(store, &hash)?);
            }
        }
    }
    Ok(level.map(|level| Masks { level, tile: plan.tile_size, parts }))
}

/// Per image, the judged and rejected cells of a judge task's output.
pub(super) fn image_counts(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<BTreeMap<u32, ImageCounts>, TaskFailure> {
    Ok(get_json::<GhostMasks>(store, name, GHOST_KIND)?.images)
}

impl TaskKind for CellsTask {
    fn info(&self) -> KindInfo {
        kind_info(CELLS_KIND)
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        super::scene_values()
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan_name = input.inputs.get(4).ok_or_else(|| wrong_input("no plan input"))?;
        let plan = plan_of(env.store(), plan_name)?;
        let level = task_level(&input.params)?;
        let judged = index_param(&input.params, PARAM_JUDGED)? as usize;
        let photos = window_photos(&input.params)?;
        let tiles = input.items.iter().map(|i| parse_tile(i)).collect::<Result<Vec<_>, _>>()?;
        let l = tracing::info_span!("load").in_scope(|| load_part(env, input, &plan, &tiles))?;
        let focus = super::focus::focus_of(env.store(), input)?;
        let focus = focus.for_cameras(&l.cameras);
        let sharpness = super::sharp::sharp_of(env.store(), input, &l.cameras)?;
        let scene = l.scene(input)?.with_focus(focus.as_ref()).with_sharp(Some(&sharpness));
        let mut lists = Vec::with_capacity(input.items.len());
        let mut per_camera: BTreeMap<usize, Vec<Footprint>> = BTreeMap::new();
        let mut queries = 0;
        for (tx, ty) in tiles {
            env.check_cancel()?;
            let rect = tile_cells(&plan, level, tx, ty);
            let g = tracing::info_span!("cells")
                .in_scope(|| cell_geometry(&scene, &plan.grid, level, judged, rect));
            queries += g.queries;
            let (tile_lists, footprints) = g.into_parts(&scene);
            for (c, fps) in footprints {
                per_camera.entry(c).or_default().extend(fps);
            }
            lists.push(((tx, ty), rect, tile_lists));
        }
        let mut out_windows: BTreeMap<u32, Vec<AskedCells>> = BTreeMap::new();
        for (c, footprints) in per_camera {
            let window = u32::try_from(c / photos as usize).map_err(|_| wrong_input("too many photos"))?;
            out_windows.entry(window).or_default().push(AskedCells {
                image: l.cameras[c].image,
                photo: l.photos[c].hash,
                size: parallaxcraft_camera::CameraModel::size(&l.cameras[c].model),
                footprints,
            });
        }
        let (lists_hash, lists_bytes) = encode_lists(&lists)?;
        let mut packed = vec![(lists_hash, lists_bytes)];
        let mut out = GhostCells { lists: lists_hash, footprints: BTreeMap::new() };
        for (w, entries) in out_windows {
            let (hash, bytes) = encode_footprints(&entries)?;
            out.footprints.insert(w, hash);
            packed.push((hash, bytes));
        }
        let names = Names::needs(std::iter::once(out.lists).chain(out.footprints.values().copied()));
        env.count(STAT_RAY_QUERIES, queries);
        put_packed(env, CELLS_KIND, &out, &names, packed)
    }
}

impl TaskKind for GhostWindowTask {
    fn info(&self) -> KindInfo {
        kind_info(GHOST_WINDOW_KIND)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    /// Reads only the footprints: each names its photo and the photo's size.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let window = index_param(&input.params, PARAM_WINDOW)?;
        let [_, cells @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a ghost window task reads the plan and the cells tasks"));
        };
        let store = env.store();
        // Per photo, the footprints of each cells task that asked it, in task order.
        let mut photos: BTreeMap<u64, AskedPhoto> = BTreeMap::new();
        for (task, name) in cells.iter().enumerate() {
            let task = u32::try_from(task).map_err(|_| wrong_input("too many cells tasks"))?;
            let g: GhostCells = get_json(store, name, CELLS_KIND)?;
            let Some(hash) = g.footprints.get(&window) else { continue };
            for a in read_footprints(store, hash)? {
                let entry =
                    photos.entry(a.image).or_insert_with(|| (Photo { hash: a.photo }, a.size, Vec::new()));
                if (entry.0.hash, entry.1) != (a.photo, a.size) {
                    return Err(wrong_input(format!("two photos of image {}", a.image)));
                }
                entry.2.push((task, a.footprints));
            }
        }
        let mut colours: BTreeMap<u32, Vec<super::Coloured>> = BTreeMap::new();
        for (image, (photo, size, asked)) in photos {
            env.check_cancel()?;
            let all: Vec<Footprint> = asked.iter().flat_map(|(_, f)| f.iter().copied()).collect();
            let wrong_size =
                || wrong_input(format!("the photo {} is not {} × {}", photo.hash, size.0, size.1));
            let part = ghost::part(&all, size).ok_or_else(wrong_size)?;
            let (w, h, bands, data) = read_photo(env, input, &photo, size, part, None)?;
            let image_part = Image { width: w, height: h, bands, data: &data };
            let mut sampled = ghost::colours(&all, size, &image_part, (part[0], part[1]))
                .ok_or_else(wrong_size)?
                .into_iter();
            for (task, f) in asked {
                colours.entry(task).or_default().push((image, sampled.by_ref().take(f.len()).collect()));
            }
        }
        let mut out = Window::default();
        let mut packed = Vec::new();
        for (task, entries) in colours {
            let (hash, bytes) = encode_colours(&entries)?;
            out.colours.insert(task, hash);
            packed.push((hash, bytes));
        }
        let names = Names::needs(out.colours.values().copied());
        put_packed(env, WINDOW_KIND, &out, &names, packed)
    }
}

impl TaskKind for GhostTask {
    fn info(&self) -> KindInfo {
        kind_info(GHOST_KIND)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let s = parse(&input.params).map_err(wrong_input)?;
        let n_windows = index_param(&input.params, PARAM_WINDOWS)? as usize;
        let tasks: Vec<u32> = input
            .params
            .get(PARAM_CELLS)
            .map(|v| {
                v.split(',').filter(|t| !t.is_empty()).map(|t| t.parse::<u32>()).collect::<Result<_, _>>()
            })
            .transpose()
            .map_err(|_| wrong_input("the cells tasks of a judge"))?
            .unwrap_or_default();
        let [plan, rest @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a judge reads the plan, the windows and the cells tasks"));
        };
        if rest.len() != n_windows + tasks.len() {
            return Err(wrong_input("a judge's inputs are not its windows and cells tasks"));
        }
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let s = s.fitted(lattice((plan.grid.width, plan.grid.height), s.level));
        let (windows, cells_tasks) = rest.split_at(n_windows);
        let windows: Vec<Window> =
            windows.iter().map(|w| get_json(store, w, WINDOW_KIND)).collect::<Result<_, _>>()?;
        let mine: Vec<(u32, u32)> = input.items.iter().map(|i| parse_tile(i)).collect::<Result<_, _>>()?;
        let mut blocks: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
        for &tile in &mine {
            blocks.entry(block_of(tile)).or_default().push(tile);
        }
        let block_windows: Vec<Rect> = blocks.values().map(|tiles| window_of(&plan, &s, tiles)).collect();
        let meets = |w: &Rect, r: &Rect| {
            r.x0 < w.x0 + w.w && w.x0 < r.x0 + r.w && r.y0 < w.y0 + w.h && w.y0 < r.y0 + r.h
        };
        // The cells of every block's window, by the tile that holds them, with their windows'
        // colours. The colours of the other cells of those tasks are read past.
        let mut tiles: Vec<Cells> = Vec::new();
        for (&task, name) in tasks.iter().zip(cells_tasks) {
            env.check_cancel()?;
            let g: GhostCells = get_json(store, name, CELLS_KIND)?;
            let mut streams: BTreeMap<u32, std::vec::IntoIter<[u8; 3]>> = BTreeMap::new();
            for w in &windows {
                let Some(hash) = w.colours.get(&task) else { continue };
                for (image, colours) in read_colours(store, hash)? {
                    let image = u32::try_from(image).map_err(|_| wrong_input("an image id over 2³²"))?;
                    if streams.insert(image, colours.into_iter()).is_some() {
                        return Err(wrong_input(format!("two windows coloured image {image}")));
                    }
                }
            }
            for (_, rect, lists) in read_lists(store, &g.lists)? {
                let mut cells = Cells::empty(rect);
                for (k, (slot, list)) in cells.windows.iter_mut().zip(lists).enumerate() {
                    let cell =
                        Rect { x0: rect.x0 + k as u32 % rect.w, y0: rect.y0 + k as u32 / rect.w, w: 1, h: 1 };
                    let held = block_windows.iter().any(|w| meets(w, &cell));
                    if held {
                        slot.reserve_exact(list.len());
                    }
                    for image in list {
                        let rgb = streams
                            .get_mut(&image)
                            .and_then(Iterator::next)
                            .ok_or_else(|| wrong_input(format!("no colour of image {image} for a cell")))?;
                        if held {
                            slot.push((image, rgb));
                        }
                    }
                }
                if block_windows.iter().any(|w| meets(w, &rect)) {
                    tiles.push(cells);
                }
            }
            if let Some((image, _)) = streams.iter().find(|(_, s)| s.len() > 0) {
                return Err(wrong_input(format!("colours of image {image} that no cell took")));
            }
        }
        let n = lattice((plan.grid.width, plan.grid.height), s.level);
        let mut out = GhostMasks { level: s.level, ..GhostMasks::default() };
        let mut packed = Vec::new();
        for (b, (tiles_of_block, window)) in blocks.values().zip(&block_windows).enumerate() {
            env.check_cancel()?;
            let mut cells = Cells::empty(*window);
            // A tile that no later block reads gives its cells away.
            let (later, done): (Vec<Cells>, Vec<Cells>) =
                tiles.into_iter().partition(|t| block_windows[b + 1..].iter().any(|w| meets(w, &t.rect)));
            tiles = later;
            tiles.iter().for_each(|t| cells.blit(t));
            done.into_iter().for_each(|t| cells.take(t));
            let target = bounds(&plan, s.level, tiles_of_block);
            let judged = tracing::info_span!("judge").in_scope(|| judge(&cells, n, &s, target));
            drop(cells);
            let parts: Vec<Result<TileMasks, TaskFailure>> = tiles_of_block
                .par_iter()
                .map(|&(tx, ty)| {
                    let r = tile_cells(&plan, s.level, tx, ty);
                    let part = judged.part(r);
                    let counts = judged.counts(r);
                    let any = part.class.iter().any(|&c| c != ghost::Class::None as u8)
                        || part.rejected.iter().any(|l| !l.is_empty());
                    let payload = if any { Some(encode_masks(&part)?) } else { None };
                    Ok((MaskEntry { tx, ty, masks: payload.as_ref().map(|p| p.0) }, payload, counts))
                })
                .collect();
            for p in parts {
                let (entry, payload, counts) = p?;
                out.tiles.push(entry);
                packed.extend(payload);
                for (image, c) in counts {
                    let o = out.images.entry(image).or_default();
                    o.judged += c.judged;
                    o.rejected += c.rejected;
                }
            }
        }
        let at: BTreeMap<(u32, u32), usize> = mine.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        out.tiles.sort_by_key(|e| at.get(&(e.tx, e.ty)).copied().unwrap_or(usize::MAX));
        let names = Names::needs(out.tiles.iter().filter_map(|e| e.masks));
        put_packed(env, GHOST_KIND, &out, &names, packed)
    }
}
