//! The colour enhancement tasks of C10 (FV-09; plans/fv/dense.md §5.14a "Colour enhancement",
//! "Tasks, scale, repeatability"; the method is `parallaxcraft_raster::enhance`). With the step
//! setting `colour_enhancement` = `on` they run between the merges and the gap fill:
//!
//! | Kind | Split | Output |
//! | --- | --- | --- |
//! | `c10.enhance_stats` | one per merge task, after it | the lightness histogram of its observed pixels and its layered count |
//! | `c10.enhance_levels` | one, after every statistics task | the derived values of the levels from the summed histograms (or the reason the raster is left unchanged), with the raster's layered count |
//! | `c10.enhance_reduce` | one per block of [`block_tiles`] tiles whose window meets an occupied tile, with the shadows on | the block's samples of the coarse level (values and weights), from the block and a halo of `2^(c+1)` pixels |
//! | `c10.enhance_coarse` | one, after every reduction, with the shadows on | the filtered lightness of the split level over the whole raster |
//! | `c10.enhance_apply` | one per block with an occupied tile | the block's tiles with their new colours ([`Tiles`] with the block's part of the step's account) |
//!
//! The statistics read no setting and the levels only the contrast and the brightness, so a
//! change of the shadows or the saturation reuses them, and every task the colours (the merged
//! tiles, or with the blend the blend tasks' tiles, are the intermediate artifact of the blended
//! raster). The fill then reads the tiles of the applications, not of the merges or blends. Each value is a fixed function of a fixed neighbourhood
//! on the common lattice ([`parallaxcraft_raster::enhance::Lattice`]), so the bytes do not depend
//! on the blocks or the order of the tasks, and no task holds the raster whole.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_artifact::NameRule;
use parallaxcraft_raster::enhance::{
    self, Brightness, FILTER_BYTES_PER_PIXEL, Histogram, Lattice, Levels, Plane, Record, Settings, Tally,
};
use parallaxcraft_raster::grid::{Pixels, Reason, Rect, State};
use parallaxcraft_raster::product::{TileEntry, TileHeader, TileOutcome};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{ContentHash, Resources};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{
    BLOCK_SIDE, Bytes, Encoded, FORMAT_VERSION, MEMORY_BASE, MERGE_PER_PIXEL, PARAM_MEMORY, RasterPlan,
    TILES_KIND, Tiles, declared_memory, encoded_tile, get_json, payload_chunk, payload_container, plan_of,
    put_tiles, read_tile, wrong_input,
};
use crate::info::{
    C10 as INFO, COLOUR_ENHANCEMENT, ENHANCEMENT_BRIGHTNESS, ENHANCEMENT_CONTRAST, ENHANCEMENT_SATURATION,
    ENHANCEMENT_SHADOWS,
};
use crate::stage::{Names, PlannedTask, put_json};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

const STATS_KIND: &str = "c10.enhance_stats";
const LEVELS_KIND: &str = "c10.enhance_levels";
const PLANES_KIND: &str = "c10.enhance_planes";
/// The task parameter of a block: its pixels `x0,y0,x1,y1`.
const PARAM_BLOCK: &str = "block";
/// The task parameter of an application that reads the coarse task's output.
const PARAM_SHADOWS_ON: &str = "coarse";
/// The memory of a statistics task per pixel of its tiles (read and its histogram's work, as a
/// merge's).
const STATS_PER_PIXEL: u64 = MERGE_PER_PIXEL;
/// The memory of a reduction per pixel of its window: the pixels, the lightness and weight
/// planes and their pyramid (ours).
const REDUCE_PER_PIXEL: u64 = 48;
/// The memory of the coarse task per sample of its first level: the input pyramid and weights,
/// one remapped pyramid, the coefficients and the temporaries (ours).
const COARSE_PER_SAMPLE: u64 = 96;

/// The step's enhancement from its settings: none unless `colour_enhancement` is `on`; the
/// strengths that it does not set at their defaults.
pub(super) fn settings_of(settings: &BTreeMap<String, String>) -> Result<Option<Settings>, String> {
    if settings.get(COLOUR_ENHANCEMENT).is_none_or(|v| v != "on") {
        return Ok(None);
    }
    let text = |key: &str| -> Result<String, String> {
        let spec = INFO.param(key).ok_or_else(|| format!("no parameter {key}"))?;
        match settings.get(key) {
            Some(v) => spec.check(v),
            None => Ok(spec.default.to_string()),
        }
    };
    parse(&|k| text(k)).map(Some)
}

/// The settings from their canonical texts.
fn parse(text: &dyn Fn(&str) -> Result<String, String>) -> Result<Settings, String> {
    let number = |key: &str| -> Result<f64, String> {
        let t = text(key)?;
        t.parse::<f64>().map_err(|_| format!("{key}: {t:?} is not a number"))
    };
    let brightness = match text(ENHANCEMENT_BRIGHTNESS)?.as_str() {
        "auto" => Brightness::Auto,
        "keep" => Brightness::Keep,
        _ => Brightness::Lightness(number(ENHANCEMENT_BRIGHTNESS)?),
    };
    Ok(Settings {
        contrast: number(ENHANCEMENT_CONTRAST)?,
        brightness,
        shadows: number(ENHANCEMENT_SHADOWS)?,
        saturation: number(ENHANCEMENT_SATURATION)?,
    })
}

/// The settings a task was given ([`task_params`]).
fn task_settings(params: &BTreeMap<String, String>) -> Result<Settings, TaskFailure> {
    parse(&|k| params.get(k).cloned().ok_or_else(|| format!("the task has no {k}"))).map_err(wrong_input)
}

/// The settings in canonical text, as task parameters.
fn task_params(s: &Settings) -> BTreeMap<String, String> {
    let word = |v: f64| if v == 0.0 { "0".to_string() } else { v.to_string() };
    BTreeMap::from([
        (ENHANCEMENT_CONTRAST.to_string(), word(s.contrast)),
        (ENHANCEMENT_BRIGHTNESS.to_string(), s.brightness.text()),
        (ENHANCEMENT_SHADOWS.to_string(), word(s.shadows)),
        (ENHANCEMENT_SATURATION.to_string(), word(s.saturation)),
    ])
}

/// The side of a block in tiles: at least the colour tasks' and four halos, so a window is at
/// most 2.25 times its block.
pub(super) fn block_tiles(lat: &Lattice, shadows: bool, tile: u32) -> u32 {
    let halo = if shadows { lat.halo() } else { 0 };
    BLOCK_SIDE.max((4 * halo).div_ceil(u64::from(tile)).min(u64::from(u32::MAX)) as u32)
}

/// The step's account of a block, then of the raster ([`Tiles::enhancement`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Enhanced {
    /// The settings, the levels and the counts (of the block; joined, of the raster).
    pub record: Record,
    /// The lightness after the step of the block's pixels (none once joined: the record's
    /// percentiles).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Histogram>,
    /// The raster's pixels with more than one layer (from the merges).
    pub layered: u64,
}

/// The joined account of the blocks' parts (the fill): the same settings and levels, the counts
/// summed and the percentiles after the step.
pub(super) fn join(parts: Vec<Enhanced>) -> Result<Option<Enhanced>, TaskFailure> {
    let mut it = parts.into_iter();
    let Some(first) = it.next() else { return Ok(None) };
    let same =
        |r: &Record| Record { pixels: 0, gamut_pixels: 0, gain_limited_pixels: 0, after: None, ..r.clone() };
    let key = same(&first.record);
    let mut tally = Tally {
        pixels: first.record.pixels,
        gamut: first.record.gamut_pixels,
        gain_limited: first.record.gain_limited_pixels,
        after: first.after.unwrap_or_default(),
    };
    for p in it {
        if same(&p.record) != key || p.layered != first.layered {
            return Err(wrong_input("the blocks of the enhancement disagree on its settings or levels"));
        }
        tally.merge(&Tally {
            pixels: p.record.pixels,
            gamut: p.record.gamut_pixels,
            gain_limited: p.record.gain_limited_pixels,
            after: p.after.unwrap_or_default(),
        });
    }
    let s = parse(&|k| {
        Ok(match k {
            ENHANCEMENT_CONTRAST => key.contrast.to_string(),
            ENHANCEMENT_BRIGHTNESS => key.brightness.clone(),
            ENHANCEMENT_SHADOWS => key.shadows.to_string(),
            _ => key.saturation.to_string(),
        })
    })
    .map_err(wrong_input)?;
    Ok(Some(Enhanced { record: Record::new(&s, key.levels, &tally), after: None, layered: first.layered }))
}

/// The output of a statistics task.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stats {
    histogram: Histogram,
    layered: u64,
}

/// The output of the levels task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LevelsOut {
    levels: Levels,
    layered: u64,
}

#[derive(Debug)]
pub(super) struct StatsTask;
#[derive(Debug)]
pub(super) struct LevelsTask;
#[derive(Debug)]
pub(super) struct ReduceTask;
#[derive(Debug)]
pub(super) struct CoarseTask;
#[derive(Debug)]
pub(super) struct ApplyTask;

pub(super) static STATS: StatsTask = StatsTask;
pub(super) static LEVELS: LevelsTask = LevelsTask;
pub(super) static REDUCE: ReduceTask = ReduceTask;
pub(super) static COARSE: CoarseTask = CoarseTask;
pub(super) static APPLY: ApplyTask = ApplyTask;

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo {
        id,
        version: FORMAT_VERSION * 1_000_000 + parallaxcraft_raster::KERNEL_VERSION * 1000 + enhance::VERSION,
        required: true,
        input_errors: &["wrong_input"],
        variants: 1,
    }
}

/// The pixel rectangle `x0,y0,x1,y1` of a task parameter.
fn rect_param(params: &BTreeMap<String, String>) -> Result<[u32; 4], TaskFailure> {
    let text = params.get(PARAM_BLOCK).ok_or_else(|| wrong_input("the task has no block"))?;
    let v: Vec<u32> =
        text.split(',').map(str::parse).collect::<Result<_, _>>().map_err(|_| wrong_input("a bad block"))?;
    let r: [u32; 4] = v.try_into().map_err(|_| wrong_input("a bad block"))?;
    if r[0] >= r[2] || r[1] >= r[3] {
        return Err(wrong_input("an empty block"));
    }
    Ok(r)
}

fn lattice(plan: &RasterPlan) -> Lattice {
    Lattice::new(plan.grid.width, plan.grid.height)
}

/// The tile entries of the merges' outputs `names`, by tile.
fn merged(
    store: &dyn ArtifactStore,
    names: &[ContentHash],
) -> Result<BTreeMap<(u32, u32), TileEntry>, TaskFailure> {
    let mut out = BTreeMap::new();
    for name in names {
        let t: Tiles = get_json(store, name, TILES_KIND)?;
        for e in t.tiles {
            out.insert((e.tx, e.ty), e);
        }
    }
    Ok(out)
}

/// The pixels of the rectangle `r` (raster pixels) from the tiles of `entries`; a tile with no
/// entry is a surface gap (no colour task: the plan's unoccupied tiles).
fn window_pixels(
    store: &dyn ArtifactStore,
    plan: &RasterPlan,
    entries: &BTreeMap<(u32, u32), TileEntry>,
    r: [u32; 4],
) -> Result<Pixels, TaskFailure> {
    let t = plan.tile_size;
    let mut out = Pixels::empty(r[2] - r[0], r[3] - r[1], Reason::SurfaceGap);
    let tiles: Vec<(u32, u32)> = (r[1] / t..r[3].div_ceil(t))
        .flat_map(|ty| (r[0] / t..r[2].div_ceil(t)).map(move |tx| (tx, ty)))
        .collect();
    let read: Vec<Result<Option<(Rect, Pixels)>, TaskFailure>> = tiles
        .par_iter()
        .map(|&(tx, ty)| {
            let Some(e) = entries.get(&(tx, ty)) else { return Ok(None) };
            let rect = plan.grid.tile_rect(t, tx, ty);
            Ok(Some((rect, read_tile(store, plan, e)?)))
        })
        .collect();
    for item in read {
        let Some((rect, px)) = item? else { continue };
        // The part of the tile inside the rectangle.
        let (x0, y0) = (rect.x0.max(r[0]), rect.y0.max(r[1]));
        let (x1, y1) = ((rect.x0 + rect.w).min(r[2]), (rect.y0 + rect.h).min(r[3]));
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        let part = px.crop(&Rect { x0: x0 - rect.x0, y0: y0 - rect.y0, w: x1 - x0, h: y1 - y0 });
        out.blit(x0 - r[0], y0 - r[1], &part);
    }
    Ok(out)
}

/// Publishes planes as one `c10.enhance_planes` container: per plane its `x0, y0, w, h` (u32)
/// and its values (f32), little-endian.
fn put_planes(env: &dyn TaskEnv, planes: &[&Plane]) -> Result<ContentHash, TaskFailure> {
    let mut bytes = Vec::new();
    for p in planes {
        for v in [p.x0, p.y0, p.w, p.h] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for f in &p.v {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    let (_, bytes) = payload_container(PLANES_KIND, bytes)?;
    Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
}

fn read_planes(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<Plane>, TaskFailure> {
    let chunk = payload_chunk(store, PLANES_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let mut out = Vec::new();
    while !r.done() {
        let (x0, y0, w, h) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        let n =
            (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)).ok_or_else(|| r.short())?;
        let v = r.take(n)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        out.push(Plane { x0, y0, w, h, v });
    }
    Ok(out)
}

impl TaskKind for StatsTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.enhance_stats")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan, tiles] = input.inputs.as_slice() else {
            return Err(wrong_input("a statistics task reads the plan and one merge's tiles"));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let t: Tiles = get_json(store, tiles, TILES_KIND)?;
        let parts: Vec<Result<Histogram, TaskFailure>> = t
            .tiles
            .par_iter()
            .filter(|e| matches!(e.outcome, TileOutcome::Payload { .. }))
            .map(|e| {
                let mut h = Histogram::default();
                h.add(&read_tile(store, &plan, e)?);
                Ok(h)
            })
            .collect();
        let mut histogram = Histogram::default();
        for h in parts {
            histogram.merge(&h?);
        }
        put_json(store, env.scope(), STATS_KIND, &Stats { histogram, layered: t.layered }, &Names::NONE)
    }
}

impl TaskKind for LevelsTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.enhance_levels")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let store = env.store();
        let mut histogram = Histogram::default();
        let mut layered = 0;
        for name in input.inputs.iter().skip(1) {
            let s: Stats = get_json(store, name, STATS_KIND)?;
            histogram.merge(&s.histogram);
            layered += s.layered;
        }
        // Only the contrast and the brightness reach the levels; the other strengths are not
        // parameters of this task.
        let s = parse(&|k| match k {
            ENHANCEMENT_CONTRAST | ENHANCEMENT_BRIGHTNESS => {
                input.params.get(k).cloned().ok_or_else(|| format!("the task has no {k}"))
            }
            _ => Ok("0".into()),
        })
        .map_err(wrong_input)?;
        let out = LevelsOut { levels: Levels::of(&histogram, &s), layered };
        put_json(store, env.scope(), LEVELS_KIND, &out, &Names::NONE)
    }
}

impl TaskKind for ReduceTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.enhance_reduce")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan, levels, merges @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a reduction reads the plan, the levels and merges' tiles"));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let levels: LevelsOut = get_json(store, levels, LEVELS_KIND)?;
        if levels.levels.unchanged.is_some() {
            return put_planes(env, &[]);
        }
        let block = rect_param(&input.params)?;
        let lat = lattice(&plan);
        let window = lat.window(block, lat.coarse_halo(), lat.coarse_level());
        let px = window_pixels(store, &plan, &merged(store, merges)?, window)?;
        env.check_cancel()?;
        let (v, w) = enhance::lightness_planes(&px, window[0], window[1], &levels.levels);
        drop(px);
        let (v, w) = enhance::owned_coarse(&lat, block, v, w);
        put_planes(env, &[&v, &w])
    }
}

impl TaskKind for CoarseTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.enhance_coarse")
    }

    /// One task over the coarse level: it runs on every CPU slot it gets.
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan, levels, parts @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the coarse task reads the plan, the levels and the reductions"));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let levels: LevelsOut = get_json(store, levels, LEVELS_KIND)?;
        if levels.levels.unchanged.is_some() {
            return put_planes(env, &[]);
        }
        let s = task_settings(&input.params)?;
        let lat = lattice(&plan);
        let (cw, ch) = lat.dims(lat.coarse_level());
        let (mut v, mut w) = (Plane::zeros(0, 0, cw, ch), Plane::zeros(0, 0, cw, ch));
        for name in parts {
            let [pv, pw] = <[Plane; 2]>::try_from(read_planes(store, name)?)
                .map_err(|_| wrong_input("a reduction gives two planes"))?;
            v.blit(&pv);
            w.blit(&pw);
        }
        env.check_cancel()?;
        put_planes(env, &[&enhance::coarse(&lat, v, w, enhance::Remap::of(s.shadows))])
    }
}

impl TaskKind for ApplyTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.enhance_apply")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let shadows_on = input.params.contains_key(PARAM_SHADOWS_ON);
        let (plan, levels, coarse, merges) = match (shadows_on, input.inputs.as_slice()) {
            (true, [p, l, c, m @ ..]) => (p, l, Some(c), m),
            (false, [p, l, m @ ..]) => (p, l, None, m),
            _ => {
                return Err(wrong_input(
                    "an application reads the plan, the levels, the coarse task and merges",
                ));
            }
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let levels: LevelsOut = get_json(store, levels, LEVELS_KIND)?;
        let s = task_settings(&input.params)?;
        let block = rect_param(&input.params)?;
        let entries = merged(store, merges)?;
        let t = plan.tile_size;
        let owned: Vec<TileEntry> = entries
            .values()
            .filter(|e| {
                let r = plan.grid.tile_rect(t, e.tx, e.ty);
                r.x0 >= block[0] && r.x0 < block[2] && r.y0 >= block[1] && r.y0 < block[3]
            })
            .cloned()
            .collect();
        let mut tally = Tally::default();
        let record = |tally: &Tally| Enhanced {
            record: Record::new(&s, levels.levels.clone(), tally),
            after: Some(tally.after.clone()),
            layered: levels.layered,
        };
        if levels.levels.unchanged.is_some() {
            let out = Tiles { tiles: owned, enhancement: Some(record(&tally)), ..Tiles::default() };
            return put_tiles(env, &out, Vec::new());
        }
        let lat = lattice(&plan);
        let window = if coarse.is_some() { lat.window(block, lat.halo(), lat.split()) } else { block };
        let px = window_pixels(store, &plan, &entries, window)?;
        env.check_cancel()?;
        let filtered = match coarse {
            Some(name) => {
                let [split] = <[Plane; 1]>::try_from(read_planes(store, name)?)
                    .map_err(|_| wrong_input("the coarse task gives one plane"))?;
                let (v, w) = enhance::lightness_planes(&px, window[0], window[1], &levels.levels);
                Some(enhance::filtered(&lat, v, w, &split, enhance::Remap::of(s.shadows)))
            }
            None => None,
        };
        env.check_cancel()?;
        let done: Vec<Result<(Encoded, Tally), TaskFailure>> = owned
            .par_iter()
            .map(|e| {
                let mut tally = Tally::default();
                if !matches!(e.outcome, TileOutcome::Payload { .. }) {
                    return Ok(((e.clone(), None), tally));
                }
                let r = plan.grid.tile_rect(t, e.tx, e.ty);
                let mut tile = px.crop(&Rect { x0: r.x0 - window[0], y0: r.y0 - window[1], w: r.w, h: r.h });
                for p in 0..tile.state.len() {
                    if tile.state[p] != State::Observed as u8 {
                        continue;
                    }
                    let (x, y) = (r.x0 + p as u32 % r.w, r.y0 + p as u32 / r.w);
                    let c1 = levels.levels.level(enhance::linear(&tile.rgb[3 * p..3 * p + 3]));
                    let l1 = enhance::lightness(enhance::luma(c1)) as f32;
                    let o = filtered.as_ref().map(|f| f.at(x, y));
                    let rgb = enhance::finish(&s, c1, l1, o, &mut tally);
                    tile.rgb[3 * p..3 * p + 3].copy_from_slice(&rgb);
                }
                let header = TileHeader { level: 0, tx: e.tx, ty: e.ty, width: r.w, height: r.h };
                Ok((encoded_tile(header, &tile)?, tally))
            })
            .collect();
        let mut out = Tiles::default();
        let mut packed = Vec::new();
        for d in done {
            let ((entry, payload), part) = d?;
            out.tiles.push(entry);
            packed.extend(payload);
            tally.merge(&part);
        }
        out.enhancement = Some(record(&tally));
        put_tiles(env, &out, packed)
    }
}

/// The enhancement tasks of a planned raster, and the tasks whose tiles the fill reads (in place
/// of the merges). `order` is the colour order of the occupied tiles, [`BLOCK_SIDE`]² a merge;
/// `tiles_from` names the tasks that give the tiles of merge `k`, `merge` or with the blend
/// `blend` (`<tiles_from>-<k>`).
pub(super) fn plan_tasks(
    plan: &RasterPlan,
    output: ContentHash,
    order: &[(u32, u32)],
    s: &Settings,
    tiles_from: &str,
) -> (Vec<PlannedTask>, Vec<String>) {
    let t = plan.tile_size;
    let (w, h) = (plan.grid.width, plan.grid.height);
    let lat = lattice(plan);
    let shadows = s.shadows > 0.0;
    let per_merge = (BLOCK_SIDE * BLOCK_SIDE) as usize;
    let merge_of: BTreeMap<(u32, u32), usize> =
        order.iter().enumerate().map(|(i, &k)| (k, i / per_merge)).collect();
    let merges = order.len().div_ceil(per_merge);
    let task = |name: String, kind: &'static dyn TaskKind, after: Vec<String>, params| PlannedTask {
        name,
        kind,
        items: vec![],
        item_specs: vec![],
        inputs: vec![output],
        after,
        after_items: vec![],
        params,
    };
    let memory = |bytes: u64| (PARAM_MEMORY.to_string(), (MEMORY_BASE + bytes).to_string());
    let mut tasks = Vec::new();
    let stats: Vec<String> = (0..merges).map(|k| format!("enhance-stats-{k}")).collect();
    for (k, name) in stats.iter().enumerate() {
        let tiles = order.len().saturating_sub(k * per_merge).min(per_merge) as u64;
        let params = BTreeMap::from([memory(tiles * u64::from(t) * u64::from(t) * STATS_PER_PIXEL)]);
        tasks.push(task(name.clone(), &STATS, vec![format!("{tiles_from}-{k}")], params));
    }
    let settings = task_params(s);
    let mut levels_params: BTreeMap<String, String> = settings
        .iter()
        .filter(|(k, _)| *k == ENHANCEMENT_CONTRAST || *k == ENHANCEMENT_BRIGHTNESS)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    levels_params.extend([memory(0)]);
    tasks.push(task("enhance-levels".into(), &LEVELS, stats, levels_params));
    // The merges whose tiles meet a window of pixels.
    let merges_in = |r: [u32; 4]| -> Vec<String> {
        let mut set = BTreeSet::new();
        for ty in r[1] / t..r[3].div_ceil(t) {
            for tx in r[0] / t..r[2].div_ceil(t) {
                if let Some(k) = merge_of.get(&(tx, ty)) {
                    set.insert(*k);
                }
            }
        }
        set.into_iter().map(|k| format!("{tiles_from}-{k}")).collect()
    };
    let side = block_tiles(&lat, shadows, t) * t;
    let blocks: Vec<[u32; 4]> = (0..h.div_ceil(side))
        .flat_map(|by| {
            (0..w.div_ceil(side))
                .map(move |bx| [bx * side, by * side, ((bx + 1) * side).min(w), ((by + 1) * side).min(h)])
        })
        .collect();
    let area = |r: [u32; 4]| u64::from(r[2] - r[0]) * u64::from(r[3] - r[1]);
    let block_text = |b: [u32; 4]| b.map(|v| v.to_string()).join(",");
    let mut after_apply = vec!["enhance-levels".to_string()];
    if shadows {
        let mut reductions = Vec::new();
        for b in &blocks {
            let window = lat.window(*b, lat.coarse_halo(), lat.coarse_level());
            let read = merges_in(window);
            if read.is_empty() {
                continue;
            }
            let name = format!("enhance-reduce-{}-{}", b[0] / side, b[1] / side);
            let mut after = vec!["enhance-levels".to_string()];
            after.extend(read);
            let params = BTreeMap::from([
                memory(area(window) * REDUCE_PER_PIXEL),
                (PARAM_BLOCK.to_string(), block_text(*b)),
            ]);
            tasks.push(task(name.clone(), &REDUCE, after, params));
            reductions.push(name);
        }
        let (cw, ch) = lat.dims(lat.coarse_level());
        let mut params = settings.clone();
        params.extend([memory(u64::from(cw) * u64::from(ch) * COARSE_PER_SAMPLE)]);
        let mut after = vec!["enhance-levels".to_string()];
        after.extend(reductions);
        tasks.push(task("enhance-coarse".into(), &COARSE, after, params));
        after_apply.push("enhance-coarse".into());
    }
    let mut applies = Vec::new();
    for b in &blocks {
        if merges_in(*b).is_empty() {
            continue;
        }
        let window = if shadows { lat.window(*b, lat.halo(), lat.split()) } else { *b };
        let mut after = after_apply.clone();
        after.extend(merges_in(window));
        let name = format!("enhance-apply-{}-{}", b[0] / side, b[1] / side);
        let mut params = settings.clone();
        params.extend([
            memory(area(window) * FILTER_BYTES_PER_PIXEL),
            (PARAM_BLOCK.to_string(), block_text(*b)),
        ]);
        if shadows {
            params.insert(PARAM_SHADOWS_ON.to_string(), "1".into());
        }
        tasks.push(task(name.clone(), &APPLY, after, params));
        applies.push(name);
    }
    (tasks, applies)
}
