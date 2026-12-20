//! The blend task of C10 (FV-01; plans/fv/dense.md §5.14a, the item "Blend in linear light with a
//! Laplacian pyramid"; the method is `parallaxcraft_raster::blend`). With the step setting `blend`
//! = `pyramid` (the default) the colour tasks look for each pixel's second valid source (the
//! image across the nearest seam, `parallaxcraft_raster::seams`), the
//! windows sample both sources, the merges give unblended tiles (the colours of both,
//! `parallaxcraft_raster::product::UNBLENDED_KIND`), and a blend task per merge task gives the
//! tiles of the product:
//!
//! | Kind | Split | Output |
//! | --- | --- | --- |
//! | `c10.blend` | one per merge task, the same tiles, after its merge and the merges whose tiles meet its windows | its tiles blended ([`Tiles`], with the merge's layered count), which the enhancement or the fill reads in place of the merges' |
//!
//! A blend task takes its tiles a block of [`BLOCK_SIDE`] × [`BLOCK_SIDE`] at a time: the box of
//! the block's tiles widened by the blend's reach ([`reach`] of [`BLEND_LEVELS`]: the pyramid's,
//! the estimates of the images' colours past their validity, the specks' and the ramp's, two
//! rings of tiles) is its window. With the default seams the window's seams first move off the
//! edges of the images' data ([`ramp`]), then the specks of one photo within another move to their
//! second sources ([`specks`]; the task parameter `seams` = `content` keeps the seams moved by
//! image content), so each value is the whole raster's ([`parallaxcraft_raster::blend`], "The
//! window and the split") and the bytes do not depend on the split or the task order.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_raster::BLEND_LEVELS;
use parallaxcraft_raster::blend::{Second, blend, ramp, reach, specks};
use parallaxcraft_raster::grid::{Pixels, Reason, Rect};
use parallaxcraft_raster::product::{TileEntry, TileHeader, TileOutcome, decode_unblended_tile};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;

use super::{
    BLOCK_SIDE, Encoded, MEMORY_BASE, PARAM_MEMORY, RasterPlan, TILES_KIND, Tiles, declared_memory,
    encoded_tile, get_json, kind_info, parse_tile, plan_of, put_tiles, tile_name, wrong_input,
};
use crate::info::{CONTENT, GHOSTING_FILTER, SEAMS};
use crate::stage::PlannedTask;
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

/// The memory of a blend task per pixel of a block's window: the unblended pixels (16) and their
/// copy within the pyramid's reach of the block (16), one image's pyramid at a time (nine planes
/// of `f32` on levels 0 to 2, the colour's three and its weight only there, and five above: 21/16
/// and 1/48 of the pixels), the mixed levels (seven planes, the mosaic's three among them, 4/3 of
/// the pixels) and the collapse with its expansions (eight planes), the blended block, the colours
/// of one image past its validity with their weights (24, pxc-mfly) and the pairs' smoothed cells
/// (14: on `gopro-415`'s 255 windows at most 27.7 bytes per pixel, median 3.6, and 3.1 more while
/// they were summed, with seven sums per cell, pxc-3a6d; three since pxc-n7n8).
const BLEND_PER_PIXEL: u64 = 16 + 16 + 48 + 38 + 43 + 8 + 24 + 14;

/// A tile of a block's window as read: its rectangle, its pixels and second sources; none for a
/// tile with no colour task.
type ReadTile = Option<(Rect, Pixels, Second)>;

#[derive(Debug)]
pub(super) struct BlendTask;

pub(super) static BLEND: BlendTask = BlendTask;

/// The pixels of a level-0 unblended tile with its second sources: its payload read and
/// checked, or its empty outcome.
pub(super) fn read_unblended(
    store: &dyn ArtifactStore,
    plan: &RasterPlan,
    e: &TileEntry,
) -> Result<(Pixels, Second), TaskFailure> {
    let rect = plan.grid.tile_rect(plan.tile_size, e.tx, e.ty);
    match e.outcome {
        TileOutcome::Empty { reason } => {
            Ok((Pixels::empty(rect.w, rect.h, reason), Second::none(rect.w as usize * rect.h as usize)))
        }
        TileOutcome::Payload { hash } => {
            let bytes = store.get(&hash, &READ_BUDGET)?;
            let (h, px, second) =
                decode_unblended_tile(&hash, &bytes).map_err(|x| wrong_input(x.to_string()))?;
            if (h.level, h.tx, h.ty, h.width, h.height) != (0, e.tx, e.ty, rect.w, rect.h) {
                return Err(wrong_input(format!("tile {hash} is not tile 0:{}:{}", e.tx, e.ty)));
            }
            Ok((px, second))
        }
    }
}

/// The block of a tile.
fn block_of((tx, ty): (u32, u32)) -> (u32, u32) {
    (tx / BLOCK_SIDE, ty / BLOCK_SIDE)
}

/// The pixel box `[x0, y0, x1, y1)` of some tiles, widened by the blend's reach within the raster.
fn window_of(plan: &RasterPlan, tiles: &[(u32, u32)]) -> [u32; 4] {
    let t = plan.tile_size;
    let r = reach(BLEND_LEVELS);
    let mut b = [u32::MAX, u32::MAX, 0, 0];
    for &(tx, ty) in tiles {
        let rect = plan.grid.tile_rect(t, tx, ty);
        b = [b[0].min(rect.x0), b[1].min(rect.y0), b[2].max(rect.x0 + rect.w), b[3].max(rect.y0 + rect.h)];
    }
    [
        b[0].saturating_sub(r),
        b[1].saturating_sub(r),
        b[2].saturating_add(r).min(plan.grid.width),
        b[3].saturating_add(r).min(plan.grid.height),
    ]
}

/// The tiles whose pixels meet the box `[x0, y0, x1, y1)`.
fn tiles_in(t: u32, b: [u32; 4]) -> impl Iterator<Item = (u32, u32)> {
    (b[1] / t..b[3].div_ceil(t)).flat_map(move |ty| (b[0] / t..b[2].div_ceil(t)).map(move |tx| (tx, ty)))
}

/// The blend tasks of a planned raster with the given parameters, one per merge task of the
/// colour order `order` ([`BLOCK_SIDE`]² tiles a merge): their names, in merge order.
pub(super) fn plan_tasks(
    plan: &RasterPlan,
    output: ContentHash,
    order: &[(u32, u32)],
    params: &BTreeMap<String, String>,
) -> (Vec<PlannedTask>, Vec<String>) {
    let per_merge = (BLOCK_SIDE * BLOCK_SIDE) as usize;
    let merge_of: BTreeMap<(u32, u32), usize> =
        order.iter().enumerate().map(|(i, &k)| (k, i / per_merge)).collect();
    let mut tasks = Vec::new();
    for (k, group) in order.chunks(per_merge).enumerate() {
        // The merges whose tiles meet the window of a block of this task, its own first.
        let mut read = BTreeSet::new();
        let mut blocks: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
        for &tile in group {
            blocks.entry(block_of(tile)).or_default().push(tile);
        }
        let mut pixels = 0u64;
        for tiles in blocks.values() {
            let w = window_of(plan, tiles);
            pixels = pixels.max(u64::from(w[2] - w[0]) * u64::from(w[3] - w[1]));
            read.extend(tiles_in(plan.tile_size, w).filter_map(|t| merge_of.get(&t).copied()));
        }
        read.remove(&k);
        let mut after = vec![format!("merge-{k}")];
        after.extend(read.into_iter().map(|m| format!("merge-{m}")));
        let mut params = params.clone();
        params.insert(PARAM_MEMORY.to_string(), (MEMORY_BASE + pixels * BLEND_PER_PIXEL).to_string());
        tasks.push(PlannedTask {
            name: format!("blend-{k}"),
            kind: &BLEND,
            items: group.iter().map(|&(tx, ty)| tile_name(tx, ty)).collect(),
            item_specs: vec![],
            inputs: vec![output],
            after,
            after_items: vec![],
            params,
        });
    }
    let names = tasks.iter().map(|t| t.name.clone()).collect();
    (tasks, names)
}

impl TaskKind for BlendTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.blend")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan, own, others @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a blend task reads the plan, its merge and the merges about it"));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let own: Tiles = get_json(store, own, TILES_KIND)?;
        let mut entries: BTreeMap<(u32, u32), TileEntry> =
            own.tiles.iter().map(|e| ((e.tx, e.ty), e.clone())).collect();
        for name in others {
            let t: Tiles = get_json(store, name, TILES_KIND)?;
            entries.extend(t.tiles.into_iter().map(|e| ((e.tx, e.ty), e)));
        }
        let mine: Vec<(u32, u32)> = input.items.iter().map(|i| parse_tile(i)).collect::<Result<_, _>>()?;
        if mine.iter().any(|t| !own.tiles.iter().any(|e| (e.tx, e.ty) == *t)) {
            return Err(wrong_input("a tile of the blend task is not a tile of its merge"));
        }
        let occupied = plan.occupied_tiles();
        let ramp_on = input.params.get(SEAMS).is_none_or(|v| v != CONTENT);
        let cut = input.params.get(GHOSTING_FILTER).is_some_and(|v| v == "on");
        let (nx, _) = plan.grid.tiles(plan.tile_size);
        let mut blocks: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
        for &tile in &mine {
            blocks.entry(block_of(tile)).or_default().push(tile);
        }
        let size = (plan.grid.width, plan.grid.height);
        let t = plan.tile_size;
        let mut out = Tiles { layered: own.layered, ..Tiles::default() };
        let mut packed = Vec::new();
        for tiles in blocks.values() {
            env.check_cancel()?;
            let w = window_of(&plan, tiles);
            let window = Rect { x0: w[0], y0: w[1], w: w[2] - w[0], h: w[3] - w[1] };
            // The window's unblended pixels, read on the task's threads; a tile with no colour
            // task is a surface gap, an occupied one with no outcome a planning fault.
            let read: Vec<Result<ReadTile, TaskFailure>> = tiles_in(t, w)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(tx, ty)| match entries.get(&(tx, ty)) {
                    Some(e) => {
                        let (px, second) = read_unblended(store, &plan, e)?;
                        Ok(Some((plan.grid.tile_rect(t, tx, ty), px, second)))
                    }
                    None if occupied.get((ty * nx + tx) as usize).copied().unwrap_or(false) => {
                        Err(wrong_input(format!("the blend read no outcome of tile {tx}:{ty}")))
                    }
                    None => Ok(None),
                })
                .collect();
            let n = window.w as usize * window.h as usize;
            let mut px = Pixels::empty(window.w, window.h, Reason::SurfaceGap);
            let mut second = Second::none(n);
            for r in read {
                let Some((rect, tile_px, tile_second)) = r? else { continue };
                let (x0, y0) = (rect.x0.max(window.x0), rect.y0.max(window.y0));
                let (x1, y1) = (
                    (rect.x0 + rect.w).min(window.x0 + window.w),
                    (rect.y0 + rect.h).min(window.y0 + window.h),
                );
                let part = Rect { x0: x0 - rect.x0, y0: y0 - rect.y0, w: x1 - x0, h: y1 - y0 };
                px.blit(x0 - window.x0, y0 - window.y0, &tile_px.crop(&part));
                second.blit(
                    window.w,
                    x0 - window.x0,
                    y0 - window.y0,
                    &tile_second.crop(rect.w, &part),
                    part.w,
                );
            }
            // The blended box of the block's tiles, cut into its tiles.
            let (bx0, by0) =
                (tiles.iter().map(|t| t.0).min().unwrap_or(0), tiles.iter().map(|t| t.1).min().unwrap_or(0));
            let (bx1, by1) =
                (tiles.iter().map(|t| t.0).max().unwrap_or(0), tiles.iter().map(|t| t.1).max().unwrap_or(0));
            let first = plan.grid.tile_rect(t, bx0, by0);
            let last = plan.grid.tile_rect(t, bx1, by1);
            let target = Rect {
                x0: first.x0,
                y0: first.y0,
                w: last.x0 + last.w - first.x0,
                h: last.y0 + last.h - first.y0,
            };
            // With the default seams the seams move off the edges of the images' data before the
            // blend (the ramp), then the specks of one photo within another move to their second
            // sources; the seams moved by image content keep their own.
            if ramp_on {
                ramp(&window, &mut px, &mut second);
                specks(&window, &mut px, &mut second);
            }
            let blended = blend(&window, &px, &second, size, BLEND_LEVELS, &target, cut);
            drop((px, second));
            let encoded: Vec<Result<Encoded, TaskFailure>> = tiles
                .par_iter()
                .map(|&(tx, ty)| {
                    let rect = plan.grid.tile_rect(t, tx, ty);
                    let part =
                        Rect { x0: rect.x0 - target.x0, y0: rect.y0 - target.y0, w: rect.w, h: rect.h };
                    let header = TileHeader { level: 0, tx, ty, width: rect.w, height: rect.h };
                    encoded_tile(header, &blended.crop(&part))
                })
                .collect();
            for e in encoded {
                let (entry, payload) = e?;
                out.tiles.push(entry);
                packed.extend(payload);
            }
        }
        // The tiles in the order of the task's items.
        let at: BTreeMap<(u32, u32), usize> = mine.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        out.tiles.sort_by_key(|e| at.get(&(e.tx, e.ty)).copied().unwrap_or(usize::MAX));
        put_tiles(env, &out, packed)
    }
}
