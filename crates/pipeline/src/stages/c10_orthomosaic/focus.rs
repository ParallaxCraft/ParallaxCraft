//! The focus of the photos for the source score (`parallaxcraft_raster::focus`, pxc-mzeu).
//!
//! In the first round, beside the plan, a blur task per window of [`WINDOW_PHOTOS`] photos
//! (`c10.blur`) decodes each of its photos and gives the blur width of each cell
//! (`parallaxcraft_image::review::blur_cells`). In the second round one focus task (`c10.focus`)
//! loads the scene, casts the ray of each cell's centre to the surface for its depth, fits each
//! photo's model of blur against depth and gives the models with the blur that counts as sharp.
//! The colour tasks and the ghosting filter's cells tasks read it (their input after the plan) and
//! score with it. The photos are decoded once more than without it: on `phone-42-checker` (42
//! photos of 12 megapixels) about a second of CPU time per photo.

use std::collections::BTreeMap;

use parallaxcraft_camera::CameraModel;
use parallaxcraft_image::review::{BlurCells, blur_cells, luma};
use parallaxcraft_raster::focus::{Focus, cell_depths, focus, samples};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::ContentHash;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::parts::SurfaceSize;
use super::{
    DECODE_LIMITS, MAX_PHOTO_BYTES, MEMORY_BASE, PARAM_MEMORY, PARAM_WINDOW, PARAM_WINDOW_PHOTOS,
    PHOTO_PER_PIXEL, WINDOW_PHOTOS, declared_memory, index_param, kind_info, load, read_cameras,
    window_photos, wrong_input,
};
use super::{read_component, read_inventory};
use crate::photo::PhotoError;
use crate::stage::{Names, PlannedTask, get_json, put_json};
use crate::task::{KindInfo, STAT_RAY_QUERIES, TaskEnv, TaskFailure, TaskInput, TaskKind};
use parallaxcraft_types::ExcludedImages;

const BLUR_KIND: &str = "c10.blur";
const FOCUS_KIND: &str = "c10.focus";
/// The name of the focus task, which the tasks that score read after the plan.
pub(super) const FOCUS_TASK: &str = "focus";
/// Per photo pixel of a blur task beside the decode: the luma.
const LUMA_PER_PIXEL: u64 = 4;
/// Per photo of the focus task: its cells' widths, depths and samples (ours: 64-pixel cells of
/// a 27-megapixel photo are 6,600, at 40 bytes each).
const FOCUS_PER_PHOTO: u64 = 1 << 20;

#[derive(Debug)]
pub(super) struct BlurTask;
#[derive(Debug)]
pub(super) struct FocusTask;
pub(super) static BLUR: BlurTask = BlurTask;
pub(super) static FOCUS: FocusTask = FocusTask;

/// The output of a blur task: the cells of each photo of its window, by image id.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Blurs {
    photos: Vec<(u64, BlurCells)>,
}

/// The blur tasks of the first round: one per window of photos, with the exclusion (`shared`).
pub(super) fn blur_tasks(
    inventory: ContentHash,
    component: ContentHash,
    shared: &BTreeMap<String, String>,
    (photos, photo_pixels): (usize, u64),
) -> Vec<PlannedTask> {
    let memory = MEMORY_BASE + photo_pixels * (PHOTO_PER_PIXEL + LUMA_PER_PIXEL);
    (0..photos.div_ceil(WINDOW_PHOTOS as usize))
        .map(|w| {
            let mut params = shared.clone();
            params.insert(PARAM_WINDOW_PHOTOS.to_string(), WINDOW_PHOTOS.to_string());
            params.insert(PARAM_WINDOW.to_string(), w.to_string());
            params.insert(PARAM_MEMORY.to_string(), memory.to_string());
            PlannedTask {
                name: blur_name(w),
                kind: &BLUR,
                items: vec![],
                item_specs: vec![],
                inputs: vec![inventory, component],
                after: vec![],
                after_items: vec![],
                params,
            }
        })
        .collect()
}

pub(super) fn blur_name(w: usize) -> String {
    format!("blur-{w}")
}

/// The focus task of the second round: the scene inputs, then the blur tasks' outputs.
pub(super) fn focus_task(
    scene_inputs: Vec<ContentHash>,
    blurs: Vec<ContentHash>,
    shared: &BTreeMap<String, String>,
    surface: SurfaceSize,
) -> PlannedTask {
    let mut params = shared.clone();
    let photos = blurs.len() as u64 * u64::from(WINDOW_PHOTOS);
    let memory = MEMORY_BASE + surface.with(photos * FOCUS_PER_PHOTO);
    params.insert(PARAM_MEMORY.to_string(), memory.to_string());
    let mut inputs = scene_inputs;
    inputs.extend(blurs);
    PlannedTask {
        name: FOCUS_TASK.into(),
        kind: &FOCUS,
        items: vec![],
        item_specs: vec![],
        inputs,
        after: vec![],
        after_items: vec![],
        params,
    }
}

/// The focus that a scoring task reads (its input after the plan).
pub(super) fn focus_of(store: &dyn ArtifactStore, input: &TaskInput) -> Result<Focus, TaskFailure> {
    let name = input.inputs.get(5).ok_or_else(|| wrong_input("no focus input after the plan"))?;
    get_json(store, name, FOCUS_KIND)
}

impl TaskKind for BlurTask {
    fn info(&self) -> KindInfo {
        kind_info(BLUR_KIND)
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let window = index_param(&input.params, PARAM_WINDOW)? as usize;
        let per = window_photos(&input.params)? as usize;
        let [inventory, component] = input.inputs.as_slice() else {
            return Err(wrong_input("a blur task reads the image list and the component"));
        };
        let store = env.store();
        let excluded = ExcludedImages::of_settings(&input.params).map_err(wrong_input)?;
        let inventory = read_inventory(store, inventory)?;
        let component = read_component(store, component)?;
        let (cameras, photos) = read_cameras(&inventory, &excluded, &component).map_err(wrong_input)?;
        let mut out = Blurs { photos: Vec::new() };
        for c in (window * per..(window + 1) * per).take_while(|&c| c < cameras.len()) {
            env.check_cancel()?;
            let size = cameras[c].model.size();
            let at = crate::photo::locate(env, input, photos[c].hash)?;
            let pinned = at.pinned(photos[c].hash, MAX_PHOTO_BYTES);
            let whole = parallaxcraft_image::Part { x0: 0, y0: 0, x1: size.0, y1: size.1 };
            let image = crate::photo::decoded_part(env, &pinned, &DECODE_LIMITS, size, whole)
                .map_err(|e| match e {
                    PhotoError::Failure(f) => f,
                    PhotoError::Decode(e) => wrong_input(format!("{}/{}: {e}", at.root, at.path)),
                })?
                .map_err(wrong_input)?;
            let cells = tracing::info_span!("blur_cells")
                .in_scope(|| blur_cells(&luma(&image), image.width, image.height));
            out.photos.push((cameras[c].image, cells));
        }
        put_json(store, env.scope(), BLUR_KIND, &out, &Names::NONE)
    }
}

impl TaskKind for FocusTask {
    fn info(&self) -> KindInfo {
        kind_info(FOCUS_KIND)
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        super::scene_values()
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let store = env.store();
        let mut cells: BTreeMap<u64, BlurCells> = BTreeMap::new();
        for name in input.inputs.get(4..).unwrap_or(&[]) {
            let b: Blurs = get_json(store, name, BLUR_KIND)?;
            cells.extend(b.photos);
        }
        let l = tracing::info_span!("load").in_scope(|| load(env, input, None))?;
        let scene = l.scene(input)?;
        env.check_cancel()?;
        let per_photo: Vec<(u64, Vec<(f64, f64)>)> = tracing::info_span!("depths").in_scope(|| {
            (0..l.cameras.len())
                .into_par_iter()
                .filter_map(|c| {
                    let cam = &l.cameras[c];
                    let b = cells.get(&cam.image)?;
                    let (w, h) = cam.model.size();
                    if b.cell == 0 || (b.columns, b.rows) != (w.div_ceil(b.cell), h.div_ceil(b.cell)) {
                        return None;
                    }
                    let depths = cell_depths(&scene, c, b.cell, b.columns, b.rows);
                    Some((cam.image, samples(&depths, &b.sigma, b.columns, b.rows)))
                })
                .collect()
        });
        let queries: u64 = cells.values().map(|b| u64::from(b.columns) * u64::from(b.rows)).sum();
        env.count(STAT_RAY_QUERIES, queries);
        let out = tracing::info_span!("fit").in_scope(|| focus(&per_photo));
        put_json(store, env.scope(), FOCUS_KIND, &out, &Names::NONE)
    }
}
