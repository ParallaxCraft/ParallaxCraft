//! The measured sharpness of the photos for the source score (`parallaxcraft_raster::sharp`,
//! pxc-6pcj). In the second round, beside the focus task:
//!
//! | Kind | Split | Output |
//! | --- | --- | --- |
//! | `c10.sharp_nodes` | one per four colour tasks, their tiles | the nodes centred in its tiles with each camera's patch, per window task the patches asked of its photos ([`encode_patches`]) |
//! | `c10.sharp_window` | one per [`WINDOW_PHOTOS`] photos, after every nodes task: each photo decoded once (the part under all its patches) | per nodes task the energy and grey pixels of its patches in these photos ([`encode_greys`]); with the seams moved by image content the energies alone ([`Energies`]) |
//! | `c10.sharp_shift` | one per nodes task, after every window; none with the seams moved by image content | per patch of its nodes its energy and its shift against the node's consensus ([`Energies`]) |
//! | `c10.sharp` | one task, after the shift tasks, else the windows | the fields of the photos (`parallaxcraft_raster::sharp::SharpField`) and, for the blend with the default seams, the gains of their light (`parallaxcraft_raster::light`) in blocks of nodes ([`encode_light`]) |
//!
//! The colour tasks and the ghosting filter's cells tasks read the field (their input after the
//! focus) and score with it, at the weight of their seams (pxc-susb; the plan error term with the
//! default seams only, pxc-1wfi). The merge tasks read the gains of their tiles' photos and give the
//! colours the common light ([`light_of`], pxc-za3l8). The nodes and the field do not depend on the
//! split: a node belongs to the tile of its centre, a shift task holds all patches of its nodes, and
//! the field sorts what it reads. The photos are decoded once more (the parts under the patches); a shift
//! task holds the grey pixels of its nodes' patches only, never those of the whole raster.
//!
//! The grey pixels are about 1 KB a patch, 25 bytes an output pixel at 100 photos a node, and only
//! the shift tasks read them: the windows' outputs go from the store during the stage, once the
//! shift tasks have ended ([`KeepRule::UntilConsumersEnd`], pxc-lm83). The outputs of the nodes and
//! the shift tasks are small and stay as a cache: a run with another blend makes its field from the
//! same shifts, one with other seams its windows from the same nodes.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_raster::grid::Rect;
use parallaxcraft_raster::light::{BLOCK, Gains, MOST, gains, nodes_read};
use parallaxcraft_raster::sharp::{
    CameraSharp, Measured, NodePatch, PATCH, Patch, SharpField, field, grey_energy, node_patches,
    node_shifts, nodes_in, patch_grey,
};
use parallaxcraft_raster::surface::Camera;
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::{ContentHash, KeepRule};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{
    BLOCK_SIDE, Bytes, Image, MEMORY_BASE, PARAM_MEMORY, PARAM_WINDOW, PARAM_WINDOW_PHOTOS, PHOTO_PER_PIXEL,
    Parts, Payload, Photo, RasterPlan, WINDOW_PHOTOS, declared_memory, index_param, kind_info, load_part,
    parse_tile, payload_chunk, payload_container, plan_of, put_packed, read_photo, tile_name, window_photos,
    wrong_input,
};
use crate::stage::{Names, PlannedTask, get_json, put_json};
use crate::task::{KindInfo, STAT_RAY_QUERIES, TaskEnv, TaskFailure, TaskInput, TaskKind};

const NODES_KIND: &str = "c10.sharp_nodes";
const SHARP_WINDOW_KIND: &str = "c10.sharp_window";
const SHIFT_KIND: &str = "c10.sharp_shift";
const SHARP_KIND: &str = "c10.sharp";
/// The container of [`Energies`], of the shift tasks or of windows with [`PARAM_ENERGIES`].
const ENERGIES_KIND: &str = SHIFT_KIND;
const PATCHES_KIND: &str = "c10.sharp_patches";
const GREYS_KIND: &str = "c10.sharp_greys";
const LIGHT_KIND: &str = "c10.light";
/// The parameter of the field task that asks for the gains of the light, set for the tiles that are
/// blended with the default seams.
const PARAM_LIGHT: &str = "light";
/// The parameter of a window that writes the energies of its patches and no grey pixels, set where
/// the score has no plan error term.
const PARAM_ENERGIES: &str = "energies_only";
/// The parameter of a shift task: the index of its nodes task.
const PARAM_NODES: &str = "nodes";
/// The name of the field task, which the tasks that score read after the focus.
pub(super) const SHARP_TASK: &str = "sharp";

/// The colour tasks' groups of tiles in a nodes task: each loads its part of the surface, which
/// neighbouring groups share (ours, pxc-6pcj).
const GROUPS_PER_TASK: usize = 4;
/// The cameras of a node the declarations count with (ours: a declaration, never a limit; 17 on
/// `phone-42-checker`).
const CAMERAS_PER_NODE: u64 = 48;
/// The memory of a patch: its place in a nodes task, a window and the field (ours).
const PER_PATCH: u64 = 128;
/// The memory of a nodes task per node beside its patches: the probes' top points (ours).
const PER_NODE: u64 = 8 << 10;
/// The bytes of a patch's grey pixels and their record ([`encode_greys`]), or of its [`Measured`]
/// as a JSON value and its text (a window with [`PARAM_ENERGIES`]).
const PER_GREY: u64 = (PATCH as u64) * (PATCH as u64) + 48;
/// The memory of a patch's gain in the field task: its light by node and by photo, the filled rings
/// and the encoded block (ours).
const PER_GAIN: u64 = 128;

#[derive(Debug)]
pub(super) struct NodesTask;
#[derive(Debug)]
pub(super) struct SharpWindowTask;
#[derive(Debug)]
pub(super) struct ShiftTask;
#[derive(Debug)]
pub(super) struct SharpTask;
pub(super) static NODES: NodesTask = NodesTask;
pub(super) static SHARP_WINDOW: SharpWindowTask = SharpWindowTask;
pub(super) static SHIFT: ShiftTask = ShiftTask;
pub(super) static SHARP: SharpTask = SharpTask;

/// The output of a nodes task: per window task, the patches asked of its photos.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Nodes {
    patches: BTreeMap<u32, ContentHash>,
}

/// The output of a window task: per nodes task (its index), the patches measured in its photos.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Greys {
    patches: BTreeMap<u32, ContentHash>,
}

/// The output of a shift task: the patches of its nodes measured; of a window with
/// [`PARAM_ENERGIES`]: the patches of its photos, with no shift.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Energies {
    measured: Vec<Measured>,
}

/// The output of the field task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sharpness {
    field: SharpField,
    /// The mean log gain of each photo's light, by image id (none without [`PARAM_LIGHT`]).
    means: BTreeMap<u64, [f32; 3]>,
    /// The blocks of [`BLOCK`] × [`BLOCK`] nodes with the gains at them: the block's column and row
    /// and its payload ([`encode_light`]).
    light: Vec<([u32; 2], ContentHash)>,
}

/// The log gains at the nodes of a block, by image id: the column and the row in the block, and the
/// gains of red, green and blue.
type BlockGains = BTreeMap<u64, Vec<([u8; 2], [f32; 3])>>;

/// A patch measured in a photo by a window: its node, the photo position of its centre, its
/// energy, its light and its grey pixels (8 bits, row by row).
struct Grey {
    node: [u32; 2],
    at: [f32; 2],
    slope: [f32; 2],
    energy: f64,
    light: [f32; 3],
    grey: Vec<u8>,
}

/// The patches of one photo measured by a window.
struct PhotoGreys {
    image: u64,
    size: (u32, u32),
    patches: Vec<Grey>,
}

/// The patches one nodes task asks of a photo.
struct Asked {
    image: u64,
    photo: ContentHash,
    size: (u32, u32),
    patches: Vec<Patch>,
}

/// A photo of a sharpness window, its size and the patches asked of it (with the index of the
/// nodes task that asked each).
type AskedPhoto = (Photo, (u32, u32), Vec<(u32, Patch)>);

/// The nodes most in a rectangle of `tiles` tiles of side `tile` pixels.
fn nodes_of(tiles: usize, tile: u32) -> u64 {
    tiles as u64 * u64::from(tile.div_ceil(parallaxcraft_raster::sharp::NODE_STEP)).pow(2)
}

/// The tasks of the measured sharpness: the nodes tasks (one per [`GROUPS_PER_TASK`] of the
/// colour tasks' groups of `order`'s tiles), the windows, with `plan_error` (the score has the plan
/// error term) the shift tasks, and the field task, which makes the gains of the light too when
/// `light` is set.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_tasks(
    plan: &RasterPlan,
    output: ContentHash,
    geometry: &[ContentHash],
    order: &[(u32, u32)],
    shared: &BTreeMap<String, String>,
    (photos, photo_pixels): (usize, u64),
    parts: &Parts,
    plan_error: bool,
    light: bool,
) -> Vec<PlannedTask> {
    let per_task = (BLOCK_SIDE * BLOCK_SIDE) as usize * GROUPS_PER_TASK;
    let cameras = CAMERAS_PER_NODE.min(photos as u64).max(1);
    let mut tasks = Vec::new();
    for (k, group) in order.chunks(per_task).enumerate() {
        let mut params = shared.clone();
        params.insert(PARAM_WINDOW_PHOTOS.to_string(), WINDOW_PHOTOS.to_string());
        let nodes = nodes_of(group.len(), plan.tile_size);
        let memory = MEMORY_BASE + parts.size(group).with(nodes * (PER_NODE + cameras * PER_PATCH));
        params.insert(PARAM_MEMORY.to_string(), memory.to_string());
        tasks.push(PlannedTask {
            name: format!("sharp-nodes-{k}"),
            kind: &NODES,
            items: group.iter().map(|&(tx, ty)| tile_name(tx, ty)).collect(),
            item_specs: vec![],
            inputs: geometry.to_vec(),
            after: vec![],
            after_items: vec![],
            params,
        });
    }
    let nodes: Vec<String> = tasks.iter().map(|t| t.name.clone()).collect();
    let all_patches = nodes_of(order.len(), plan.tile_size) * cameras;
    let windows: Vec<String> =
        (0..photos.div_ceil(WINDOW_PHOTOS as usize)).map(|w| format!("sharp-window-{w}")).collect();
    // A window's patches: at most all of them, as many as its photos' share.
    let window_patches = all_patches.min(all_patches * u64::from(WINDOW_PHOTOS) / photos.max(1) as u64 + 1);
    let window_memory =
        MEMORY_BASE + photo_pixels * PHOTO_PER_PIXEL + window_patches * (PER_PATCH + PER_GREY);
    for (w, name) in windows.iter().enumerate() {
        let mut params = BTreeMap::from([
            (PARAM_WINDOW_PHOTOS.to_string(), WINDOW_PHOTOS.to_string()),
            (PARAM_WINDOW.to_string(), w.to_string()),
            (PARAM_MEMORY.to_string(), window_memory.to_string()),
        ]);
        if !plan_error {
            params.insert(PARAM_ENERGIES.to_string(), "on".to_string());
        }
        tasks.push(PlannedTask {
            name: name.clone(),
            kind: &SHARP_WINDOW,
            items: vec![],
            item_specs: vec![],
            inputs: vec![output],
            after: nodes.clone(),
            after_items: vec![],
            params,
        });
    }
    let mut shifts = Vec::new();
    // Without the plan error term no task reads a shift.
    let shifted = if plan_error { order } else { &[] };
    for (k, group) in shifted.chunks(per_task).enumerate() {
        let name = format!("sharp-shift-{k}");
        let memory = MEMORY_BASE + nodes_of(group.len(), plan.tile_size) * cameras * (PER_PATCH + PER_GREY);
        tasks.push(PlannedTask {
            name: name.clone(),
            kind: &SHIFT,
            items: vec![],
            item_specs: vec![],
            inputs: vec![],
            after: windows.clone(),
            after_items: vec![],
            params: BTreeMap::from([
                (PARAM_NODES.to_string(), k.to_string()),
                (PARAM_MEMORY.to_string(), memory.to_string()),
            ]),
        });
        shifts.push(name);
    }
    let per_patch = PER_PATCH + if light { PER_GAIN } else { 0 };
    let mut params =
        BTreeMap::from([(PARAM_MEMORY.to_string(), (MEMORY_BASE + all_patches * per_patch).to_string())]);
    if light {
        params.insert(PARAM_LIGHT.to_string(), "on".to_string());
    }
    tasks.push(PlannedTask {
        name: SHARP_TASK.into(),
        kind: &SHARP,
        items: vec![],
        item_specs: vec![],
        inputs: vec![],
        after: if plan_error { shifts } else { windows },
        after_items: vec![],
        params,
    });
    tasks
}

/// The field of `cameras` that a scoring task reads (its input after the focus).
pub(super) fn sharp_of(
    store: &dyn ArtifactStore,
    input: &TaskInput,
    cameras: &[Camera],
) -> Result<CameraSharp, TaskFailure> {
    let name = input.inputs.get(6).ok_or_else(|| wrong_input("no sharpness input after the focus"))?;
    let s: Sharpness = get_json(store, name, SHARP_KIND)?;
    Ok(s.field.for_cameras(cameras))
}

/// The memory of the gains that a merge task of `tiles` tiles holds ([`light_of`]): its own blocks
/// and those about them.
pub(super) fn light_memory(tiles: usize, tile: u32) -> u64 {
    9 * nodes_of(tiles, tile) * CAMERAS_PER_NODE * PER_GAIN / 2
}

/// The gains of the light of the photos `images` at the nodes that the pixels of `rects` read, from
/// the field task's output `name`.
pub(super) fn light_of(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    images: &BTreeSet<u64>,
    rects: &[Rect],
) -> Result<BTreeMap<u64, Gains>, TaskFailure> {
    let s: Sharpness = get_json(store, name, SHARP_KIND)?;
    let mut blocks = BTreeSet::new();
    for r in rects {
        let [a0, b0, a1, b1] = nodes_read(r.x0, r.y0, r.x0 + r.w, r.y0 + r.h);
        blocks.extend((b0 / BLOCK..=b1 / BLOCK).flat_map(|b| (a0 / BLOCK..=a1 / BLOCK).map(move |a| [a, b])));
    }
    let mut out: BTreeMap<u64, Gains> = images
        .iter()
        .filter_map(|i| Some((*i, Gains { mean: *s.means.get(i)?, ..Gains::default() })))
        .collect();
    for (block, hash) in s.light.iter().filter(|x| blocks.contains(&x.0)) {
        read_light(store, *block, hash, &mut out)?;
    }
    Ok(out)
}

/// The gains at the nodes of a block: a `c10.light` container whose chunk 1 holds, per photo, its
/// image id (u64) and node count `n` (u32), then `n` nodes (the column and the row in the block, a
/// byte each; the log gains of red, green and blue as i16 each, in steps of [`MOST`]/32767);
/// little-endian.
fn encode_light(entries: &BlockGains) -> Result<Payload, TaskFailure> {
    let mut b = Vec::new();
    for (image, nodes) in entries {
        let n = u32::try_from(nodes.len()).map_err(|_| wrong_input("over 2³² nodes"))?;
        b.extend_from_slice(&image.to_le_bytes());
        b.extend_from_slice(&n.to_le_bytes());
        for (at, g) in nodes {
            b.extend_from_slice(at);
            for v in g {
                let v = (f64::from(*v) / MOST * f64::from(i16::MAX)).round() as i16;
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    payload_container(LIGHT_KIND, b)
}

/// The nodes of a stored block put into the gains of their photos, those of other photos left out.
fn read_light(
    store: &dyn ArtifactStore,
    block: [u32; 2],
    name: &ContentHash,
    out: &mut BTreeMap<u64, Gains>,
) -> Result<(), TaskFailure> {
    let chunk = payload_chunk(store, LIGHT_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    while !r.done() {
        let image = r.u64()?;
        let n = r.u32()? as usize;
        let nodes = r.take(n.checked_mul(8).ok_or_else(|| r.short())?)?;
        let Some(gains) = out.get_mut(&image) else { continue };
        for v in nodes.as_chunks::<8>().0 {
            let at = [block[0] * BLOCK + u32::from(v[0]), block[1] * BLOCK + u32::from(v[1])];
            let g = [[v[2], v[3]], [v[4], v[5]], [v[6], v[7]]]
                .map(|b| (f64::from(i16::from_le_bytes(b)) / f64::from(i16::MAX) * MOST) as f32);
            gains.nodes.insert(at, g);
        }
    }
    Ok(())
}

/// The patches of a window task's photos from one nodes task: a `c10.sharp_patches` container
/// whose chunk 1 holds, per photo, its image id (u64), pinned hash (32 bytes), width, height and
/// patch count `n` (u32 each), then `n` patches (the node's column and row, u32 each; the centre,
/// the photo vector of an output pixel along the columns and along the rows, the plan slope of
/// the camera's ray: x, y as f32 each); little-endian.
fn encode_patches(entries: &[Asked]) -> Result<Payload, TaskFailure> {
    let mut b = Vec::new();
    for a in entries {
        let n = u32::try_from(a.patches.len()).map_err(|_| wrong_input("over 2³² patches"))?;
        b.extend_from_slice(&a.image.to_le_bytes());
        b.extend_from_slice(a.photo.as_bytes());
        for v in [a.size.0, a.size.1, n] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for p in &a.patches {
            for v in p.node {
                b.extend_from_slice(&v.to_le_bytes());
            }
            for v in [p.centre, p.du, p.dv, p.slope].iter().flatten() {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    payload_container(PATCHES_KIND, b)
}

fn read_patches(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<Asked>, TaskFailure> {
    let chunk = payload_chunk(store, PATCHES_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let mut out = Vec::new();
    let f32_of = |r: &mut Bytes<'_>| -> Result<f32, TaskFailure> {
        Ok(f32::from_le_bytes(r.take(4)?.try_into().map_err(|_| r.short())?))
    };
    while !r.done() {
        let image = r.u64()?;
        let photo = ContentHash::from_bytes(r.take(32)?.try_into().map_err(|_| r.short())?);
        let size = (r.u32()?, r.u32()?);
        let n = r.u32()? as usize;
        let mut patches = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let node = [r.u32()?, r.u32()?];
            let mut v = [0f32; 8];
            for x in &mut v {
                *x = f32_of(&mut r)?;
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(wrong_input(format!("{name}: a patch is not finite")));
            }
            patches.push(Patch {
                node,
                centre: [v[0], v[1]],
                du: [v[2], v[3]],
                dv: [v[4], v[5]],
                slope: [v[6], v[7]],
            });
        }
        out.push(Asked { image, photo, size, patches });
    }
    Ok(out)
}

/// The patches of one nodes task measured in a window's photos: a `c10.sharp_greys` container
/// whose chunk 1 holds, per photo, its image id (u64), width, height and patch count `n` (u32
/// each), then `n` patches (the node's column and row, u32 each; the photo position of the
/// centre and the plan slope of the camera's ray, x and y as f32 each; the energy as f64; the
/// light of the three channels as f32 each; the [`PATCH`] × [`PATCH`] grey pixels, a byte each,
/// row by row); little-endian.
fn encode_greys(entries: &[PhotoGreys]) -> Result<Payload, TaskFailure> {
    let mut b = Vec::new();
    for e in entries {
        let n = u32::try_from(e.patches.len()).map_err(|_| wrong_input("over 2³² patches"))?;
        b.extend_from_slice(&e.image.to_le_bytes());
        for v in [e.size.0, e.size.1, n] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for p in &e.patches {
            for v in p.node {
                b.extend_from_slice(&v.to_le_bytes());
            }
            for v in p.at.iter().chain(&p.slope) {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&p.energy.to_le_bytes());
            for v in p.light {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&p.grey);
        }
    }
    payload_container(GREYS_KIND, b)
}

fn read_greys(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<PhotoGreys>, TaskFailure> {
    let chunk = payload_chunk(store, GREYS_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let side = (PATCH * PATCH) as usize;
    let f32_of = |r: &mut Bytes<'_>| -> Result<f32, TaskFailure> {
        Ok(f32::from_le_bytes(r.take(4)?.try_into().map_err(|_| r.short())?))
    };
    let mut out = Vec::new();
    while !r.done() {
        let image = r.u64()?;
        let size = (r.u32()?, r.u32()?);
        let n = r.u32()? as usize;
        let mut patches = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let node = [r.u32()?, r.u32()?];
            let at = [f32_of(&mut r)?, f32_of(&mut r)?];
            let slope = [f32_of(&mut r)?, f32_of(&mut r)?];
            let energy = f64::from_le_bytes(r.take(8)?.try_into().map_err(|_| r.short())?);
            let light = [f32_of(&mut r)?, f32_of(&mut r)?, f32_of(&mut r)?];
            if !(at.iter().chain(&slope).chain(&light).all(|v| v.is_finite()) && energy.is_finite()) {
                return Err(wrong_input(format!("{name}: a patch is not finite")));
            }
            patches.push(Grey { node, at, slope, energy, light, grey: r.take(side)?.to_vec() });
        }
        out.push(PhotoGreys { image, size, patches });
    }
    Ok(out)
}

impl TaskKind for NodesTask {
    fn info(&self) -> KindInfo {
        kind_info(NODES_KIND)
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
        let per = window_photos(&input.params)? as usize;
        let tiles = input.items.iter().map(|i| parse_tile(i)).collect::<Result<Vec<_>, _>>()?;
        let l = tracing::info_span!("load").in_scope(|| load_part(env, input, &plan, &tiles))?;
        let scene = l.scene(input)?;
        let mut nodes = Vec::new();
        for &(tx, ty) in &tiles {
            nodes.extend(nodes_in(&plan.grid.tile_rect(plan.tile_size, tx, ty)));
        }
        nodes.sort_unstable();
        env.check_cancel()?;
        let measured: Vec<(Vec<(usize, Patch)>, u64)> = tracing::info_span!("patches")
            .in_scope(|| nodes.par_iter().map(|&n| node_patches(&scene, &plan.grid, n)).collect());
        let mut per_camera: BTreeMap<usize, Vec<Patch>> = BTreeMap::new();
        let mut queries = 0;
        for (patches, q) in measured {
            queries += q;
            for (c, p) in patches {
                per_camera.entry(c).or_default().push(p);
            }
        }
        let mut windows: BTreeMap<u32, Vec<Asked>> = BTreeMap::new();
        for (c, patches) in per_camera {
            let window = u32::try_from(c / per).map_err(|_| wrong_input("too many photos"))?;
            windows.entry(window).or_default().push(Asked {
                image: l.cameras[c].image,
                photo: l.photos[c].hash,
                size: parallaxcraft_camera::CameraModel::size(&l.cameras[c].model),
                patches,
            });
        }
        let mut out = Nodes { patches: BTreeMap::new() };
        let mut packed = Vec::new();
        for (w, entries) in windows {
            let (hash, bytes) = encode_patches(&entries)?;
            out.patches.insert(w, hash);
            packed.push((hash, bytes));
        }
        env.count(STAT_RAY_QUERIES, queries);
        let names = Names::needs(out.patches.values().copied());
        put_packed(env, NODES_KIND, &out, &names, packed)
    }
}

impl TaskKind for SharpWindowTask {
    fn info(&self) -> KindInfo {
        kind_info(SHARP_WINDOW_KIND)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    /// Only the shift tasks (or the field task, with [`PARAM_ENERGIES`]) read the patches of a
    /// window (module document).
    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }

    /// Reads only the patches: each names its photo and the photo's size.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let window = index_param(&input.params, PARAM_WINDOW)?;
        let [_, nodes @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a sharpness window reads the plan and the nodes tasks"));
        };
        let store = env.store();
        let mut photos: BTreeMap<u64, AskedPhoto> = BTreeMap::new();
        for (k, name) in nodes.iter().enumerate() {
            let k = u32::try_from(k).map_err(|_| wrong_input("over 2³² nodes tasks"))?;
            let n: Nodes = get_json(store, name, NODES_KIND)?;
            let Some(hash) = n.patches.get(&window) else { continue };
            for a in read_patches(store, hash)? {
                let entry =
                    photos.entry(a.image).or_insert_with(|| (Photo { hash: a.photo }, a.size, Vec::new()));
                if (entry.0.hash, entry.1) != (a.photo, a.size) {
                    return Err(wrong_input(format!("two photos of image {}", a.image)));
                }
                entry.2.extend(a.patches.into_iter().map(|p| (k, p)));
            }
        }
        let energies_only = input.params.contains_key(PARAM_ENERGIES);
        let mut measured: Vec<Measured> = Vec::new();
        let mut per_task: BTreeMap<u32, Vec<PhotoGreys>> = BTreeMap::new();
        for (image, (photo, size, patches)) in photos {
            env.check_cancel()?;
            let wrong_size =
                || wrong_input(format!("the photo {} is not {} × {}", photo.hash, size.0, size.1));
            let all: Vec<Patch> = patches.iter().map(|x| x.1).collect();
            let part = parallaxcraft_raster::sharp::part(&all, size).ok_or_else(wrong_size)?;
            let (w, h, bands, data) = read_photo(env, input, &photo, size, part, None)?;
            if bands == 0 || data.len() < w as usize * h as usize * bands as usize {
                return Err(wrong_size());
            }
            let image_part = Image { width: w, height: h, bands, data: &data };
            if energies_only {
                tracing::info_span!("energy").in_scope(|| {
                    let of_photo = patches.par_iter().map(|(_, p)| {
                        let (g, light) = patch_grey(p, size, &image_part, (part[0], part[1]));
                        Measured {
                            node: p.node,
                            image,
                            size,
                            at: p.centre,
                            energy: grey_energy(&g),
                            shift: None,
                            light,
                        }
                    });
                    // Indexed: in the order of the patches.
                    let mut of_photo: Vec<Measured> = of_photo.collect();
                    measured.append(&mut of_photo);
                });
                continue;
            }
            let greys: Vec<Grey> = tracing::info_span!("energy").in_scope(|| {
                patches
                    .par_iter()
                    .map(|(_, p)| {
                        let (g, light) = patch_grey(p, size, &image_part, (part[0], part[1]));
                        Grey {
                            node: p.node,
                            at: p.centre,
                            slope: p.slope,
                            energy: grey_energy(&g),
                            light,
                            grey: g.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect(),
                        }
                    })
                    .collect()
            });
            let mut by_task: BTreeMap<u32, Vec<Grey>> = BTreeMap::new();
            for ((k, _), g) in patches.iter().zip(greys) {
                by_task.entry(*k).or_default().push(g);
            }
            for (k, patches) in by_task {
                per_task.entry(k).or_default().push(PhotoGreys { image, size, patches });
            }
        }
        if energies_only {
            return put_json(store, env.scope(), ENERGIES_KIND, &Energies { measured }, &Names::NONE);
        }
        let mut out = Greys { patches: BTreeMap::new() };
        let mut packed = Vec::new();
        for (k, entries) in per_task {
            let (hash, bytes) = encode_greys(&entries)?;
            out.patches.insert(k, hash);
            packed.push((hash, bytes));
        }
        let names = Names::needs(out.patches.values().copied());
        put_packed(env, SHARP_WINDOW_KIND, &out, &names, packed)
    }
}

impl TaskKind for ShiftTask {
    fn info(&self) -> KindInfo {
        kind_info(SHIFT_KIND)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    /// Reads, from every window, the patches of its nodes task's nodes; per node the shifts
    /// against the node's consensus ([`node_shifts`]), which do not depend on the order of the
    /// patches.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let k = index_param(&input.params, PARAM_NODES)?;
        let store = env.store();
        type Seen = (u64, (u32, u32), Grey);
        let mut nodes: BTreeMap<[u32; 2], Vec<Seen>> = BTreeMap::new();
        for name in &input.inputs {
            env.check_cancel()?;
            let g: Greys = get_json(store, name, SHARP_WINDOW_KIND)?;
            let Some(hash) = g.patches.get(&k) else { continue };
            for p in read_greys(store, hash)? {
                for grey in p.patches {
                    nodes.entry(grey.node).or_default().push((p.image, p.size, grey));
                }
            }
        }
        let measured: Vec<Measured> = tracing::info_span!("shifts").in_scope(|| {
            nodes
                .into_par_iter()
                .flat_map_iter(|(_, mut list)| {
                    list.sort_by_key(|x| x.0);
                    let greys: Vec<NodePatch<'_>> = list
                        .iter()
                        .map(|x| NodePatch { grey: x.2.grey.as_slice(), slope: x.2.slope })
                        .collect();
                    let shifts = node_shifts(&greys);
                    list.into_iter()
                        .zip(shifts)
                        .map(|((image, size, g), d)| Measured {
                            node: g.node,
                            image,
                            size,
                            at: g.at,
                            energy: g.energy,
                            shift: d.map(|v| [v[0] as f32, v[1] as f32]),
                            light: g.light,
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        });
        put_json(store, env.scope(), ENERGIES_KIND, &Energies { measured }, &Names::NONE)
    }
}

impl TaskKind for SharpTask {
    fn info(&self) -> KindInfo {
        kind_info(SHARP_KIND)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let store = env.store();
        let mut measured = Vec::new();
        for name in &input.inputs {
            let e: Energies = get_json(store, name, ENERGIES_KIND)?;
            measured.extend(e.measured);
        }
        let mut out = Sharpness {
            field: tracing::info_span!("field").in_scope(|| field(&measured)),
            means: BTreeMap::new(),
            light: Vec::new(),
        };
        let mut packed = Vec::new();
        if input.params.contains_key(PARAM_LIGHT) {
            env.check_cancel()?;
            let gains = tracing::info_span!("light").in_scope(|| gains(&measured));
            drop(measured);
            // Each block's nodes by photo, in node order.
            let mut blocks: BTreeMap<[u32; 2], BlockGains> = BTreeMap::new();
            for (image, g) in gains {
                out.means.insert(image, g.mean);
                for ([a, b], v) in g.nodes {
                    let at = [(a % BLOCK) as u8, (b % BLOCK) as u8];
                    let block = blocks.entry([a / BLOCK, b / BLOCK]).or_default();
                    block.entry(image).or_default().push((at, v));
                }
            }
            for (at, mut photos) in blocks {
                for nodes in photos.values_mut() {
                    nodes.sort_unstable_by_key(|x| [x.0[1], x.0[0]]);
                }
                let (hash, bytes) = encode_light(&photos)?;
                out.light.push((at, hash));
                packed.push((hash, bytes));
            }
        }
        let names = Names::needs(out.light.iter().map(|x| x.1));
        put_packed(env, SHARP_KIND, &out, &names, packed)
    }
}
