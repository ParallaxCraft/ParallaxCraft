//! C10 plan-view orthomosaic (MVP-C10; plans/fv/dense.md §5.14a, "MVP method"; plans/fv/jobs.md
//! §4.4 row "Plan-view orthomosaic"). The method is in `parallaxcraft-raster` (layer 2), with
//! the visibility operation of `parallaxcraft-visibility`; this module has the task contracts,
//! the reads of the inputs, the storage of the outputs, and the bounded reads of the product.
//!
//! # Reads
//!
//! - `c01`, the image list: where the photos are, their pinned hashes, and their sensors.
//! - `c04`, the model frame (the state result of the step): the plan frame and the work volume.
//!   The fallback to the work-volume frame when no model frame was ever set (dense §5.14a,
//!   "Extent") is not reachable here: a C10 step always binds a C4 result, and a switched-off or
//!   failed C4 makes the step "not run" (plans/plan.md §3.4). A frame the user set by hand
//!   ([`MODEL_ORIENTATION_KEY`], pxc-gx1b) is a setting the step reads: its plan gives the turned
//!   frame to the tasks ([`HAND_FRAME_PARAM`]), so a turn makes this step run again and no other.
//!
//! # Projection
//!
//! The raster is seen along the model frame: from its top by default (the plan view), or from
//! another of its sides, or along a view the step gives as a rotation of the model frame (the
//! step parameters [`PROJECTION`] and [`VIEW`]; the GUI gives the current view of the 3D view).
//! The plan frame is `Q · P`: `Q` of the model frame and `P` the plan axes of the projection in the
//! model frame (right, up, towards the viewer as columns); the manifest keeps both, and the
//! raster export checks them against the frame it writes.
//! - exactly one surface: `c08` (full) or `c09` (decimated), the choice of the step. The
//!   product's frame names the orientation it was made from and its component; the cameras of
//!   that orientation are used, never the current ones, and the model frame must belong to the
//!   same orientation and component (else the stage refuses: `frame_of_other_orientation`).
//!
//! # The surface and camera layouts read here
//!
//! The surface product is the one of MVP-C8 (`surface`, [`crate::stages::c08_mesh`]): its
//! payload of role [`SURFACE_ROLE`] is a `pxc.surface` container
//! ([`parallaxcraft_artifact::surface::SurfaceMesh`]) with the positions and the faces in the
//! internal frame of the component named by the product's `frame`. A `decimated_surface` of C9
//! ([`crate::stages::c09_decimate`]) has the same layout and roles (a given-back result names
//! the unchanged full surface as its payload). [`read_surface`] and the task's decode are
//! the places that know this; [`put_surface`] writes such a payload for stage snapshots. The cameras come from the orientation component payload of C4's
//! [`OrientedComponent`] layout with the image of each pose and the calibration of each sensor
//! (the fields that the depth stage also reads); [`read_cameras`] is the one place for that.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Output |
//! | --- | --- | --- | --- |
//! | `c10.plan` | one CPU task | required | [`PlanOutcome`]: the plan frame, the pixel size (automatic, given, or from a largest side), the grid and its tiles, the part of the surface that the tasks of each tile hold ([`parts`]), and the orientation without its tie points, which those tasks read; or a typed end with no grid |
//! | `c10.blur` | one CPU task per [`WINDOW_PHOTOS`] photos of the component, in camera order, beside the plan: each photo decoded whole, one at a time ([`focus`]) | required | the blur width of each 64-pixel cell of its photos |
//! | `c10.focus` | one CPU task after the plan, over the blur tasks' cells: the depth of each cell by a ray, a model of blur against depth per photo | required | the photos' models and the blur that counts as sharp (`parallaxcraft_raster::focus::Focus`), which the colour and ghosting cells tasks read after the plan |
//! | `c10.fringe` | one CPU task per [`WINDOW_PHOTOS`] photos of an even sample of each sensor's, beside the plan: each photo decoded whole, one at a time ([`fringe`]) | required | what its photos say about the shifts of red and blue, per sensor |
//! | `c10.fringe_fit` | one CPU task after them | required | per sensor the shifts of red and blue against the luma, or none, which the windows take out of its photos |
//! | `c10.sharp_nodes` | one CPU task per four colour tasks, their tiles, after the plan: the nodes centred in its tiles ([`sharp`]) | required | each camera's patch of each node, per window task |
//! | `c10.sharp_window` | one CPU task per [`WINDOW_PHOTOS`] photos, after every nodes task: each photo decoded once (the part under its patches) | required | per nodes task, the edge energy, the light and the grey pixels of its patches in these photos (released once the shift tasks have ended); with the seams moved by image content no grey pixels |
//! | `c10.sharp_shift` | one CPU task per nodes task, after every sharpness window; none with the seams moved by image content, whose score has no plan error term | required | per patch of its nodes, its energy, its light and its plan error against the point where the nodes' rays meet |
//! | `c10.sharp` | one CPU task after the shift tasks | required | the photos' fields of measured sharpness and plan error (`parallaxcraft_raster::sharp::SharpField`), which the colour and ghosting cells tasks read after the focus, and for the blend with the default seams the gains that take each photo to the common light (`parallaxcraft_raster::light`), which the merges read |
//! | `c10.colour` | one task per square block of [`BLOCK_SIDE`] × [`BLOCK_SIDE`] occupied tiles, blocks in row order, the occupied tiles of partly empty blocks joined in that order up to a block's count; a GPU variant (`raster.colour`: the ray queries on the device, the same tiles) | required | the geometry pass of its tiles ([`Geometry`]): each tile with its states, reasons and sources (with the blend, each pixel's second valid source too: an unblended tile) but no colours, and per window the samples its pixels ask of the window's photos ([`encode_requests`]); released once the windows and the merges have ended |
//! | `c10.window` | one CPU task per [`WINDOW_PHOTOS`] photos of the component, in camera order, after every colour task: each photo decoded once (the part under all its requests), the colour fringes of its sensor taken out ([`fringe`]), and sampled for every colour task | required | per colour task, the colours of its pixels that chose these photos ([`Window`], [`encode_colours`]); released once the merges have ended |
//! | `c10.merge` | one CPU task per colour task, after it, the sharpness and every window: its tiles with their colours, with the blend and the default seams in the common light ([`sharp`]) | required | the outcome of each owned tile ([`Tiles`]): a payload (with the blend an unblended tile, with both sources' colours), or valid empty |
//! | `c10.blend` | with `blend` = `pyramid` (the default): one CPU task per merge task, after it and the merges whose tiles meet its windows ([`blend`]) | required | the merge's tiles blended, which the enhancement or the fill reads in place of the merges' |
//! | `c10.enhance_*` | with `colour_enhancement` = `on` only: statistics per merge, the levels, reductions and applications per block of tiles, one coarse task ([`enhance`]) | required | the applications' tiles with their new colours, which the fill reads in place of the merges' or blends' |
//! | `c10.fill` | one CPU task over the whole raster, read a row of tiles at a time with the gaps joined across the rows (`parallaxcraft_raster::fill::GapFill`), on every CPU slot it gets (the tile reads, the gaps' decisions, the changed tiles) | required | the level-0 tiles after the gap fill, and the fill report |
//! | `c10.index` | one CPU task, the level-0 tiles read a row of tiles at a time into the reduced levels (`parallaxcraft_raster::levels::Pyramid`), on every CPU slot it gets | required | the manifest (the raster schema of `parallaxcraft-raster::product`) with the reduced levels and the counts |
//!
//! No task holds the whole raster, so no size of the grid is refused for itself. The tasks of tiles
//! that cast rays (colour, sharpness nodes, ghosting cells) hold the part of the surface that
//! their rays can meet, which the plan task cut ([`parts`]), so their memory follows their tiles
//! and not the surface; the plan, the focus and the fill ask rays all over it and hold it whole.
//! Each task
//! declares its peak memory (plans/fv/jobs.md §4.3 "Memory bound"; the parameter `memory`, set by
//! the stage): the plan task the surface with its index and the parts it writes, a colour task its
//! part, the geometry pass of its tiles and its requests (and on the GPU its part's index and a
//! round of queries, the parameter `gpu_memory`), a window one
//! photo at a time at its size, a piece of its requests and the colours of its photos, a blur task one photo at a time with
//! its luma, a fringe task one photo at a time with its reduced planes, the focus task the surface, a merge its tiles, a blend the
//! pyramids of a block's window, the fill the surface and the rows it holds (a row of tiles and the halo of the width
//! check), the index the rows of the reduced levels (two rows of tiles of each level above). A
//! task whose memory no budget of the workstation holds pauses the job before it starts, with the
//! task and the memory it asks for (the shortfall of the job system), never a smaller raster. The
//! stage declares the bytes of the level tiles it writes once its plan exists
//! ([`StagePackage::storage`]).
//!
//! The plan runs first (a planning round, with the blur and the fringe tasks): the focus, colour, window, merge, fill, and index tasks are planned from
//! its grid and its occupied tiles ([`RasterPlan::occupied`]): only those get a colour task. A
//! tile that no face of the surface meets in plan has no top point, so the fill gives it the
//! valid empty outcome of a surface gap with no ray asked (the outcome its colour task would
//! give); a frame that a small far part of the surface widens is mostly such tiles. When it gives no grid the stage ends before dispatch, with no colour task:
//! `no_extent` (the surface, the work volume, and the region do not meet in plan), `no_pixel_size` (no place
//! of the automatic pixel size gave a value: the user gives a size in a new request), or
//! `out_of_range` (a side above the pixel indices of a raster, 2³² − 1; the pixel is never made
//! larger). Each is a `no_valid_solution` end with its reason (open point of the bead: the
//! terminal end of "no automatic pixel size"). With no observed pixel nothing is published:
//! `no_observed_pixel`.
//!
//! The fill and the index check the outcomes against the expected domain of the grid, never
//! against the files that exist: a tile with no outcome fails the task (`missing_tile`, an
//! execution failure, never empty space). The split does not change the result.
//!
//! The colour work is photo-major (pxc-rlzv): a colour task of a block of tiles chooses each
//! pixel's photo and samples but decodes no photo; each window decodes its photos once for the
//! requests of all colour tasks (dense §5.14a: an image's rectified window is an intermediate
//! artifact); the merges put the colours in the tiles. On `gopro-415` the colour tasks decoded
//! each photo about 38 times before, each part from the photo's first row (no restart markers).
//! Each pixel's colour is the same arithmetic on the same samples as one task sampling the photo
//! itself, so the values do not depend on the split.
//!
//! References (plans/fv/platform.md §3.4): the output of a colour task needs its tile and request
//! payloads, of a window its colour payloads, of a merge or fill task its tile payloads.
//!
//! # Step parameters
//!
//! The specs are [`crate::info::C10`]'s:
//!
//! - `pixel_size` ([`crate::workflow::PIXEL_SIZE`]): `auto` or a positive number in model
//!   units; `long_side` ([`LONG_SIDE`]): the largest side in pixels in its place; `region`
//!   ([`REGION`]): a plan rectangle that clips the extent. These are parameters of `c10.plan`
//!   (the others follow from its output).
//! - `fill` ([`FILL`]): which enclosed holes the fill closes, `holes` (the default), `gaps` or
//!   `off` (`parallaxcraft_raster::fill::FillMode`), a parameter of `c10.fill` when not the
//!   default.
//! - `top_surface` ([`TOP_SURFACE`]): the rule of the top surface, a parameter of every task
//!   that casts plan rays (`c10.plan` for the automatic pixel size, `c10.colour`, `c10.fill`).
//! - `blend` ([`BLEND`]): `pyramid` (the default) or `off`, a parameter of `c10.colour` and
//!   `c10.merge` when `off` (the blend tasks are then not planned, and the bytes are those of each
//!   pixel's selected photo alone).
//! - `colour_enhancement` ([`crate::info::COLOUR_ENHANCEMENT`]) and its four strengths: the
//!   enhancement tasks ([`enhance`]), planned only when it is `on`, so a step without it keeps
//!   its keys and bytes. The product then records the step (the manifest's `enhancement`) and has
//!   the limit `colour_enhanced`.
//!
//! A parameter at its default is not given to its task, so the keys of a step that does not set
//! it stay those it had before the parameter existed. The choice of the surface is the binding.
//! There is no seam setting: the seams follow the source score of each pixel (dense §5.14a), and
//! the blend hides the steps across them. There is no background setting: that is the export's
//! (C13).
//!
//! # While upstream stages are stubs
//!
//! A step whose bound surface was made by a stub (its product name starts with `stub.`) runs the
//! C10 stub kind `stub.c10`, so that the stub run of MVP-00 keeps working. This branch goes when
//! MVP-C8 and MVP-C9 land.

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::ContainerWriter;
use parallaxcraft_artifact::pack::add_items;
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_artifact::surface::{FACES_CHUNK, POSITIONS_CHUNK, faces_of, positions_of};
use parallaxcraft_raster::blend::Second;
use parallaxcraft_raster::colour::{Image, ROUND_WALKS, Rays, Request, Sources, tiles_geometry_with};
use parallaxcraft_raster::fill::{FillMode, FillReport};
use parallaxcraft_raster::grid::{
    Grid, NO_SOURCE, Pixels, PlanFrame, PlanRect, Projection, Reason, State, Volume, occupied_tiles,
    plan_extent,
};
use parallaxcraft_raster::pixel_size::{PixelSize, automatic, for_long_side};
use parallaxcraft_raster::product::{
    Counts, FrameSource, Level, MANIFEST_ROLE, Manifest, PixelSource, STATES, TileEntry, TileHeader,
    TileOutcome, UNIT, check_domain, decode_manifest, decode_tile, encode_manifest, encode_tile,
    encode_unblended_tile, tile_role,
};
use parallaxcraft_raster::surface::{Camera, Scene, TopSurface};
use parallaxcraft_raster::{KERNEL_VERSION, MAX_SUBSAMPLES, TILE_SIZE};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::{
    ContentHash, ContentRef, DeclaredStorage, EXCLUDED_IMAGES_KEY, ExcludedImages, ImageId, KeepRule,
    Resources, SolutionStatus,
};
use parallaxcraft_visibility::SurfaceIndex;
use parallaxcraft_visibility::gpu::{GpuRays, PASS_QUERIES};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::c01_ingest::{Inventory, read_inventory};
use super::c04_model_frame::{
    HAND_FRAME_PARAM, MODEL_ORIENTATION_KEY, ModelFrameState, OrientedComponent, component_payloads,
    hand_param, read_component, read_state, task_frame,
};
use super::stub::{StubKind, StubStage};

mod blend;
mod content_seams;
mod enhance;
mod focus;
mod fringe;
mod ghost;
mod parts;
mod sharp;
use crate::held_rays::HeldRays;
use crate::info::C10 as INFO;
use crate::info::{
    BLEND, BLEND_OFF, CONTENT, FILL, FRONT_FACING, GHOSTING_FILTER, LONG_SIDE, PROJECTION, REGION, SEAMS,
    TOP_SURFACE, TOPMOST, VIEW, parse_region, parse_rotation,
};
use crate::photo::PhotoError;
use crate::stage::{
    Assembled, KnownSizes, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage,
    get_json, put_json,
};
use crate::task::{
    KindInfo, STAT_RAY_CPU_DECIDED, STAT_RAY_QUERIES, STAT_WORK_RASTER_PIXELS, TaskEnv, TaskFailure,
    TaskInput, TaskKind,
};
use crate::workflow::PIXEL_SIZE;
use parallaxcraft_frame::ModelFrame;
use parts::{Parts, SurfaceSize};

/// The role of the mesh payload in a surface product (module document).
pub const SURFACE_ROLE: &str = "surface";
/// The side in tiles of the square blocks of tiles that the colour tasks take
/// ([`colour_order`]); a task holds up to `BLOCK_SIDE²` tiles, which bounds the memory of its
/// geometry pass. A compact block reads fewer photos than a row of as many tiles, and shorter
/// parts of them (pxc-2px4, gopro-415 1/16 region, CPU variant: 16 tiles in a row 3,397 part
/// decodes, 1,586 thread-s; 4 × 4 blocks 3,078, 1,148 thread-s). Larger blocks of 8 × 8 decoded
/// fewer again (1,492) but ran longer on the GPU variant: fewer, longer tasks and a long tail.
pub const BLOCK_SIDE: u32 = 4;

/// The photos of a window task (`c10.window`): each decodes its photos once, one at a time, for
/// the requests of every colour task (pxc-rlzv).
pub const WINDOW_PHOTOS: u32 = 4;

const PLAN_KIND: &str = "c10.plan";
const ORIENTATION_KIND: &str = "c10.orientation";
const TILES_KIND: &str = "c10.tiles";
/// A pack of tiles that the fill changed; its JSON chunk is their number.
const FILL_PACK_KIND: &str = "c10.fill_pack";
const GEOMETRY_KIND: &str = "c10.geometry";
const WINDOW_KIND: &str = "c10.window";
const REQUESTS_KIND: &str = "c10.requests";
const COLOURS_KIND: &str = "c10.colours";
/// The most pixels of a piece of the requests to a window ([`encode_requests`]): a window holds the
/// samples of one piece at a time, at most 17 MB and as much again as read (ours, pxc-l0edk; with
/// the requests of all its photos at once, and those of the photo at hand twice, the heaviest
/// windows of `gopro-415` held 1.6 GiB).
const PIECE_PIXELS: u32 = 1 << 16;
/// The task parameters of the windows: the photos of a window ([`WINDOW_PHOTOS`]; colour and
/// window tasks), the index of a window, the index of the colour task a merge task finishes.
const PARAM_WINDOW_PHOTOS: &str = "window_photos";
const PARAM_WINDOW: &str = "window";
const PARAM_TASK: &str = "task";
const MAX_PHOTO_BYTES: u64 = 1 << 30;
const DECODE_LIMITS: parallaxcraft_image::DecodeLimits =
    parallaxcraft_image::DecodeLimits { max_pixels: 1 << 28, max_bytes: 4 << 30 };

/// The geometry of a surface snapshot in the internal frame of its component (stage tests and
/// snapshots; [`put_surface`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceMesh {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Puts a surface payload of component `frame` in the store (stage tests and snapshots): a
/// checked `pxc.surface` container with the geometry, vertex ids in order, support 1, no
/// colours, and the bounds of the positions as its work volume.
pub fn put_surface(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    mesh: &SurfaceMesh,
    frame: ContentRef,
) -> Result<ContentHash, TaskFailure> {
    use parallaxcraft_artifact::depth::VolumeBox;
    use parallaxcraft_artifact::surface::{MODEL_UNITS, SurfaceHeader, SurfaceMesh as Stored, Topology};

    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &mesh.positions {
        for a in 0..3 {
            min[a] = min[a].min(p[a]);
            max[a] = max[a].max(p[a]);
        }
    }
    let (n, f) = (mesh.positions.len(), mesh.triangles.len());
    let stored = Stored {
        header: SurfaceHeader {
            frame,
            work_volume: VolumeBox::axis_aligned(min, max),
            resolution: 1.0,
            unit: MODEL_UNITS.into(),
            kernel: "snapshot".into(),
            params: BTreeMap::new(),
            threshold: 1,
            vertices: n as u64,
            faces: f as u64,
            supported_area: 0.0,
            topology: Topology::default(),
            colour: None,
            decimation: None,
            height_field: None,
        },
        positions: mesh.positions.clone(),
        ids: (0..n as u64).collect(),
        faces: mesh.triangles.clone(),
        vertex_support: vec![1; n],
        face_support: vec![1; f],
        colours: None,
        observed: None,
        needs: Vec::new(),
    };
    let (_, bytes) = stored.encode().map_err(|e| wrong_input(e.to_string()))?;
    Ok(store.put(scope, &bytes, NameRule::Container)?.name)
}

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

fn invalid(detail: impl Into<String>) -> StageError {
    StageError::Invalid(detail.into())
}

/// A surface product: its content and its mesh payload (the one place that knows the layout).
pub fn read_surface(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<(ProductContent, ContentHash), StageError> {
    let bytes = store.get(header, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(header, &bytes)
        .map_err(|e| invalid(format!("the surface product {header}: {e}")))?;
    if content.product.starts_with("stub.") {
        return Ok((content, *header));
    }
    if content.product != "surface" && content.product != "decimated_surface" {
        return Err(invalid(format!("{header} is a {}, not a surface", content.product)));
    }
    let payload = content
        .payloads
        .iter()
        .find(|p| p.role == SURFACE_ROLE)
        .map(|p| p.hash)
        .ok_or_else(|| invalid(format!("the surface product {header} has no {SURFACE_ROLE} payload")))?;
    Ok((content, payload))
}

/// The cameras of an oriented component, with the photo of each (the one place that knows how
/// C10 reads the orientation), of either camera model: a fisheye photo is read along its own rays
/// (`parallaxcraft_raster::surface::Camera`), never through the frame model. An image that is not
/// eligible in the image list, or that the user excluded, is left out.
pub fn read_cameras(
    inventory: &Inventory,
    excluded: &ExcludedImages,
    component: &OrientedComponent,
) -> Result<(Vec<Camera>, Vec<Photo>), String> {
    let c = component;
    if c.images.len() != c.poses.len() {
        return Err(format!(
            "orientation_incomplete: the component has {} poses and names the image of {}",
            c.poses.len(),
            c.images.len()
        ));
    }
    let mut cameras = Vec::new();
    let mut photos = Vec::new();
    let mut order: Vec<(ImageId, usize)> = c.images.iter().copied().zip(0..).collect();
    order.sort();
    for (id, k) in order {
        let record = inventory
            .image(id)
            .ok_or_else(|| format!("unknown_image: image {id} is not in the image list"))?;
        if !record.eligible || excluded.contains(&record.label) {
            continue;
        }
        let calibration =
            c.calibrations.iter().find(|s| s.sensor == record.sensor).ok_or_else(|| {
                format!("orientation_incomplete: no calibration of sensor {}", record.sensor)
            })?;
        let model = parallaxcraft_camera::Camera::new(
            calibration.model,
            record.content.width,
            record.content.height,
            c.terms(k, &calibration.terms),
        )
        .map_err(|e| format!("calibration_invalid: sensor {}: {e}", record.sensor))?;
        cameras.push(Camera::new(id.0, c.poses[k], model, None));
        photos.push(Photo { hash: record.content.hash });
    }
    Ok((cameras, photos))
}

/// The pinned bytes of a camera's photo: found by their hash through the job's image list
/// ([`crate::photo::locate`]), so no key holds a source location (D14.11).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Photo {
    pub hash: ContentHash,
}

/// The bound inputs of a step.
struct Bound {
    inventory: ContentHash,
    state_value: ContentHash,
    state: ModelFrameState,
    surface_content: ProductContent,
    mesh: ContentHash,
    component: ContentHash,
}

fn bound_surface(inputs: &StageInputs<'_>) -> Result<ContentHash, StageError> {
    let mut given = INFO.one_of.iter().filter_map(|r| inputs.reads.get(*r));
    match (given.next(), given.next()) {
        (Some(h), None) => Ok(*h),
        _ => Err(invalid("bind exactly one surface: the mesh (c08) or the decimated surface (c09)")),
    }
}

fn reads_a_stub(inputs: &StageInputs<'_>) -> Result<bool, StageError> {
    let (content, _) = read_surface(inputs.store, &bound_surface(inputs)?)?;
    Ok(content.product.starts_with("stub."))
}

fn bind(inputs: &StageInputs<'_>) -> Result<Bound, StageError> {
    let read = |r: &str| inputs.reads.get(r).copied().ok_or_else(|| invalid(format!("{r} is not bound")));
    let inventory = read("c01")?;
    let state_value = read("c04")?;
    let surface = bound_surface(inputs)?;
    let state = read_state(inputs.store, &state_value)
        .map_err(|e| invalid(format!("the model frame (c04) is not set: {e}")))?;
    let (surface_content, mesh) = read_surface(inputs.store, &surface)?;
    let frame = surface_content.frame.ok_or_else(|| invalid("the surface names no frame"))?;
    if frame != state.frame_ref() {
        return Err(invalid(format!(
            "frame_of_other_orientation: the surface is in component {} of {}, the model frame belongs to component {} of {}",
            frame.local.0, frame.payload, state.component, state.orientation
        )));
    }
    match surface_content.solution_status {
        SolutionStatus::Complete | SolutionStatus::Partial => {}
        other => return Err(invalid(format!("the surface has the status {other:?}"))),
    }
    let component = component_payloads(inputs.store, &state.orientation)?
        .into_iter()
        .find(|(id, _)| *id == state.component)
        .map(|(_, h)| h)
        .ok_or_else(|| {
            invalid(format!("no_component: the orientation has no component {}", state.component))
        })?;
    Ok(Bound { inventory, state_value, state, surface_content, mesh, component })
}

/// The exclusion as task parameters: empty when the user excluded no image.
fn excluded_params(inputs: &StageInputs<'_>) -> Result<BTreeMap<String, String>, StageError> {
    let excluded = ExcludedImages::of_settings(inputs.settings).map_err(invalid)?;
    Ok(if excluded.is_empty() {
        BTreeMap::new()
    } else {
        BTreeMap::from([(EXCLUDED_IMAGES_KEY.to_string(), excluded.to_text())])
    })
}

/// What every geometry task reads: the image list, the model frame state, the mesh, and the
/// component, in this order.
fn scene_inputs(b: &Bound) -> Vec<ContentHash> {
    vec![b.inventory, b.state_value, b.mesh, b.component]
}

/// The scene of a task, from its first four inputs.
struct Loaded {
    index: SurfaceIndex,
    /// The orientation without its tie points.
    orientation: OrientedComponent,
    cameras: Vec<Camera>,
    photos: Vec<Photo>,
    /// The plan frame: the model frame turned by the projection.
    frame: PlanFrame,
    projection: Projection,
    /// The plan axes in the model frame (columns).
    projection_axes: Matrix3<f64>,
    volume: Volume,
}

/// The plan frame: the model frame turned by the plan axes `axes` (columns, in the model frame)
/// of the projection.
fn plan_frame(model: &ModelFrame, axes: &Matrix3<f64>) -> Result<PlanFrame, TaskFailure> {
    // The model frame is X_model = Qᵀ X_internal; its rotation is Qᵀ, so Q is its inverse.
    let r = model.rotation();
    let q: Matrix3<f64> = UnitQuaternion::inverse(&r).to_rotation_matrix().into_inner();
    PlanFrame::new(q).and_then(|f| f.turned(axes)).map_err(|e| wrong_input(e.to_string()))
}

/// The projection of a task's parameters ([`PROJECTION`], absent: `top`) and its plan axes in
/// the model frame (columns): those of the side, or of the [`VIEW`] the step gives.
fn projection_of(params: &BTreeMap<String, String>) -> Result<(Projection, Matrix3<f64>), TaskFailure> {
    let word = params.get(PROJECTION).map_or("top", String::as_str);
    let projection =
        Projection::from_word(word).ok_or_else(|| wrong_input(format!("projection {word:?}")))?;
    if let Some(axes) = projection.side_axes() {
        return Ok((projection, axes));
    }
    let text = params.get(VIEW).ok_or_else(|| wrong_input("the projection view has no view"))?;
    let [w, x, y, z] = parse_rotation(text).ok_or_else(|| wrong_input(format!("view {text:?}")))?;
    let turn = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));
    Ok((projection, turn.to_rotation_matrix().into_inner()))
}

/// The scene of a task that asks rays all over the surface: the whole surface. `plan` is that of
/// a task after the plan task.
fn load(env: &dyn TaskEnv, input: &TaskInput, plan: Option<&RasterPlan>) -> Result<Loaded, TaskFailure> {
    let store = env.store();
    // The orientation without its tie points: no C10 task reads them.
    let orientation = |component: &ContentHash| {
        if let Some(plan) = plan {
            return get_json(store, &plan.orientation, ORIENTATION_KIND);
        }
        let c = read_component(store, component)?;
        Ok(OrientedComponent { points: Vec::new(), observers: Vec::new(), ..c })
    };
    load_with(env, input, orientation, |mesh| {
        // The two layers it reads, one at a time, each taken over by the index.
        let head = store.head(mesh, &READ_BUDGET)?;
        let layer = |id: u32, bytes: usize| -> Result<Vec<u8>, TaskFailure> {
            let b = store.chunk(mesh, &head, id, &READ_BUDGET)?;
            let whole = b.len().is_multiple_of(bytes);
            whole.then_some(b).ok_or_else(|| wrong_input(format!("the surface payload {mesh}: chunk {id}")))
        };
        let vertices: Vec<Vector3<f64>> = {
            let positions = positions_of(&layer(POSITIONS_CHUNK, 24)?);
            positions.into_iter().map(Vector3::from).collect()
        };
        let faces = faces_of(&layer(FACES_CHUNK, 12)?);
        env.check_cancel()?;
        SurfaceIndex::of(vertices, faces).map_err(|e| wrong_input(e.to_string()))
    })
}

/// The scene of a task over `tiles` of `plan`: the part of the surface that their rays can meet
/// ([`parts`]), which gives the answers of the whole surface.
fn load_part(
    env: &dyn TaskEnv,
    input: &TaskInput,
    plan: &RasterPlan,
    tiles: &[(u32, u32)],
) -> Result<Loaded, TaskFailure> {
    let ny = plan.grid.tiles(plan.tile_size).1;
    let store = env.store();
    load_with(
        env,
        input,
        |_| get_json(store, &plan.orientation, ORIENTATION_KIND),
        |_| parts::load_part(store, &plan.parts, ny, tiles),
    )
}

/// The scene from the orientation and the index that `orientation` and `index` make of the names of
/// the component and the mesh.
fn load_with(
    env: &dyn TaskEnv,
    input: &TaskInput,
    orientation: impl FnOnce(&ContentHash) -> Result<OrientedComponent, TaskFailure>,
    index: impl FnOnce(&ContentHash) -> Result<SurfaceIndex, TaskFailure>,
) -> Result<Loaded, TaskFailure> {
    let excluded = ExcludedImages::of_settings(&input.params).map_err(wrong_input)?;
    let [inventory, state, mesh, component, ..] = input.inputs.as_slice() else {
        return Err(wrong_input(
            "a C10 task reads the image list, the model frame, the mesh, and the component",
        ));
    };
    let store = env.store();
    let inventory = read_inventory(store, inventory)?;
    let state = read_state(store, state)?;
    let orientation = orientation(component)?;
    let (cameras, photos) = read_cameras(&inventory, &excluded, &orientation).map_err(wrong_input)?;
    env.check_cancel()?;
    let index = tracing::info_span!("load.surface").in_scope(|| index(mesh))?;
    let (projection, projection_axes) = projection_of(&input.params)?;
    // The frame the user set by hand, when the plan gave it (pxc-gx1b), else the state's.
    let frame = plan_frame(&task_frame(&state, &input.params)?, &projection_axes)?;
    let v = &state.volume;
    let volume = Volume::new(v.centre, v.axes, v.half_extents).map_err(|e| wrong_input(e.to_string()))?;
    Ok(Loaded { index, orientation, cameras, photos, frame, projection, projection_axes, volume })
}

impl Loaded {
    /// The scene with the top surface rule of the task's parameters (absent: the default), and the
    /// score's height error and sharpness and plan error weights of their seams (with the seams
    /// moved by image content, [`parallaxcraft_raster::CONTENT_SCORE_HEIGHT_ERROR`],
    /// [`parallaxcraft_raster::CONTENT_SHARP_WEIGHT`] and no plan error term: not measured there,
    /// pxc-1wfi).
    fn scene(&self, input: &TaskInput) -> Result<Scene<'_>, TaskFailure> {
        let top_surface = match input.params.get(TOP_SURFACE).map(String::as_str) {
            None => TopSurface::default(),
            Some(FRONT_FACING) => TopSurface::FrontFacing,
            Some(TOPMOST) => TopSurface::Topmost,
            Some(other) => return Err(wrong_input(format!("top surface {other:?}"))),
        };
        let (height_error, sharp_weight, shift_weight) = if content_seams::content(&input.params) {
            (
                parallaxcraft_raster::CONTENT_SCORE_HEIGHT_ERROR,
                parallaxcraft_raster::CONTENT_SHARP_WEIGHT,
                0.0,
            )
        } else {
            (
                parallaxcraft_raster::SCORE_HEIGHT_ERROR,
                parallaxcraft_raster::SHARP_WEIGHT,
                parallaxcraft_raster::SHIFT_WEIGHT,
            )
        };
        Ok(Scene::new(&self.index, self.frame, self.volume, &self.cameras)
            .with_top_surface(top_surface)
            .with_height_error(height_error)
            .with_sharp_weight(sharp_weight)
            .with_shift_weight(shift_weight))
    }
}

/// The task kind of the colour tasks.
const COLOUR_KIND: &str = "c10.colour";
/// The statistic of the colour rounds answered on the CPU because another task held the device
/// longer than a round waits for it ([`HeldRays`]).
const STAT_DEVICE_HELD_ROUNDS: &str = "c10.rounds_on_cpu";

/// The output of `c10.plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum PlanOutcome {
    Planned(Box<RasterPlan>),
    NoExtent,
    NoPixelSize {
        places: u32,
    },
    /// The extent has no length for a largest side.
    NoLongSidePixel,
    /// A side is beyond the range of a raster's pixel indices.
    OutOfRange {
        detail: String,
    },
}

/// The grid of a raster and where its values came from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RasterPlan {
    pub grid: Grid,
    pub pixel_source: PixelSource,
    /// The automatic size, when it was asked for: with its place counts.
    pub automatic: Option<PixelSize>,
    /// `Q` (columns: the plan axes in the internal frame: the model axes turned by the
    /// projection).
    pub plan_frame: [[f64; 3]; 3],
    /// The side the raster is seen from, and its plan axes in the model frame (columns).
    #[serde(default)]
    pub projection: Projection,
    #[serde(default = "parallaxcraft_raster::product::identity_axes")]
    pub projection_axes: [[f64; 3]; 3],
    pub tile_size: u32,
    pub kernel_version: u32,
    /// The occupied tiles ([`parallaxcraft_raster::grid::occupied_tiles`]) as runs of tile
    /// indices in row order, `[first, count]`.
    pub occupied: Vec<[u32; 2]>,
    /// The parts of the surface that the tasks of the occupied tiles hold (a `c10.parts`
    /// container).
    pub parts: ContentHash,
    /// The orientation without its tie points (a [`OrientedComponent`]), for the tasks of tiles: a
    /// component with its points is 80 MB of text on gopro-415, of which a task reads the 415
    /// cameras.
    pub orientation: ContentHash,
}

impl RasterPlan {
    /// Whether each tile, in row order, is occupied.
    fn occupied_tiles(&self) -> Vec<bool> {
        let (nx, ny) = self.grid.tiles(self.tile_size);
        let mut out = vec![false; nx as usize * ny as usize];
        for &[first, count] in &self.occupied {
            for k in first..first.saturating_add(count) {
                if let Some(o) = out.get_mut(k as usize) {
                    *o = true;
                }
            }
        }
        out
    }
}

/// Runs of the `true` values, `[first, count]`.
fn runs(flags: &[bool]) -> Vec<[u32; 2]> {
    let mut out: Vec<[u32; 2]> = Vec::new();
    for (k, _) in flags.iter().enumerate().filter(|(_, f)| **f) {
        let k = k as u32;
        match out.last_mut() {
            Some(r) if r[0] + r[1] == k => r[1] += 1,
            _ => out.push([k, 1]),
        }
    }
    out
}

impl PlanOutcome {
    fn no_valid_solution(&self) -> Option<String> {
        Some(match self {
            PlanOutcome::Planned(_) => return None,
            PlanOutcome::NoExtent => {
                "no_extent: the surface, the work volume, and the region do not meet in plan".into()
            }
            PlanOutcome::NoLongSidePixel => {
                "no_pixel_size: the extent has no length, so no largest side gives a pixel size".into()
            }
            PlanOutcome::NoPixelSize { places } => format!(
                "no_pixel_size: none of the {places} sample places gave an automatic pixel size; give a pixel size"
            ),
            PlanOutcome::OutOfRange { detail } => format!("out_of_range: {detail}"),
        })
    }
}

/// The outcomes of tiles (the output of `c10.colour` and `c10.fill`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tiles {
    pub tiles: Vec<TileEntry>,
    /// Pixels with more than one layer (`parallaxcraft_raster::surface::Top::layers`).
    pub layered: u64,
    /// The gap fill (the output of `c10.fill`).
    pub fill: Option<FillReport>,
    /// The colour enhancement: of the block (the output of `c10.enhance_apply`), or joined (of
    /// `c10.fill` when the step has it on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enhancement: Option<enhance::Enhanced>,
    /// With the seams moved by image content: the observed pixels whose image the seams changed
    /// (the output of `c10.seam_apply`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_changed: Option<u64>,
    /// With the ghosting filter, the counts of its observed pixels (the output of `c10.merge` and
    /// `c10.seam_apply`, from their colour task), which the index reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ghost: Option<parallaxcraft_raster::ghost::PixelCounts>,
}

impl Tiles {
    /// The index reads the payload of each tile: their bytes are needed.
    fn names(&self) -> Names {
        Names::needs(self.tiles.iter().filter_map(|t| match t.outcome {
            TileOutcome::Payload { hash } => Some(hash),
            TileOutcome::Empty { .. } => None,
        }))
    }
}

/// The output of a colour task (`c10.geometry`): its tiles with their states, reasons and
/// sources but no colours yet (the merge sets them), and the requests of each window that its
/// pixels chose a photo of.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Geometry {
    tiles: Vec<TileEntry>,
    layered: u64,
    /// Per window, its requests from this task's pixels ([`encode_requests`]).
    requests: BTreeMap<u32, ContentHash>,
    /// With the ghosting filter, the counts of its observed pixels ([`ghost`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ghost: Option<parallaxcraft_raster::ghost::PixelCounts>,
}

/// The output of a window task (`c10.window`): per colour task, the colours of its pixels that
/// chose the window's photos ([`encode_colours`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {
    colours: BTreeMap<u32, ContentHash>,
}

#[derive(Debug)]
struct PlanTask;
#[derive(Debug)]
struct ColourTask;
#[derive(Debug)]
struct WindowTask;
#[derive(Debug)]
struct MergeTask;
#[derive(Debug)]
struct FillTask;
#[derive(Debug)]
struct IndexTask;

static PLAN: PlanTask = PlanTask;
static COLOUR: ColourTask = ColourTask;
static WINDOW: WindowTask = WindowTask;
static MERGE: MergeTask = MergeTask;
static FILL_TASK: FillTask = FillTask;
static INDEX: IndexTask = IndexTask;
static STUB_KIND: StubKind = StubKind { id: "stub.c10", per_image: false, export: false };
static STUB_KINDS: [&dyn TaskKind; 1] = [&STUB_KIND];
static STUB: StubStage = StubStage { info: &INFO, kinds: &STUB_KINDS, kind: &STUB_KIND };
static KINDS: [&dyn TaskKind; 27] = [
    &PLAN,
    &COLOUR,
    &WINDOW,
    &MERGE,
    &FILL_TASK,
    &INDEX,
    &STUB_KIND,
    &blend::BLEND,
    &enhance::STATS,
    &enhance::LEVELS,
    &enhance::REDUCE,
    &enhance::COARSE,
    &enhance::APPLY,
    &ghost::CELLS,
    &ghost::GHOST_WINDOW,
    &ghost::GHOST,
    &content_seams::STACK,
    &content_seams::PASS,
    &content_seams::APPLY,
    &focus::BLUR,
    &focus::FOCUS,
    &fringe::MEASURE,
    &fringe::FIT,
    &sharp::NODES,
    &sharp::SHARP_WINDOW,
    &sharp::SHIFT,
    &sharp::SHARP,
];

/// The version of the stage's own outputs beside the method's (the plan's fields): raised when
/// they change. 1: the plan has the occupied tiles. 2: the fill and the index read rows of tiles
/// (the width check never takes another gap's pixels as its bound). 3: the tiles output declares
/// its tile payloads (pxc-tqf8). 4: the colour tasks give geometry and requests, the windows
/// sample each photo once, the merges give the tiles (pxc-rlzv). 5: with the blend the colour
/// tasks' tiles and the merges' are unblended tiles with the second sources, and blend tasks give
/// the tiles (pxc-erho). 6: the plan has the parts of the surface that the tasks of its tiles hold
/// (pxc-i8ie). 7: the windows read the fringes of the sensors after the plan (pxc-nwxq). 8: the
/// requests to the windows are in pieces, which a window reads one at a time (pxc-l0edk). 9: the
/// merges carry the ghosting filter's counts of their pixels to the index (pxc-868kv).
const FORMAT_VERSION: u32 = 9;

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo {
        id,
        version: FORMAT_VERSION * 1_000_000
            + KERNEL_VERSION * 1000
            + parallaxcraft_visibility::KERNEL_VERSION,
        required: true,
        input_errors: &["wrong_input"],
        variants: 1,
    }
}

/// The parameter of each task with its declared peak memory in bytes (module document; set by
/// the stage, read by [`TaskKind::memory`]).
const PARAM_MEMORY: &str = "memory";
/// The parameter of a colour task with the device memory of its GPU variant.
const PARAM_GPU_MEMORY: &str = "gpu_memory";
/// Memory beside the declared parts: the task's own small buffers and the stores' reads (ours).
const MEMORY_BASE: u64 = 64 << 20;
/// The device memory of a colour task beside its index: the queries of a round and their answers
/// (the kernel's registry entry).
const DEVICE_QUERIES: u64 = 200 << 20;
/// Per pixel of the geometry pass of a colour task: its colours, states, reasons and sources,
/// the top of each pixel and its assignment (64); and while the pass runs over all the task's
/// tiles at once (pxc-9y7v), its plan position (24), its top point (64), its place in the order of
/// the walks (8) and its choice (48). A choice holds which sub-samples are visible, not where they
/// are (pxc-i8ie): the positions are worked out when the tile is finished.
const GEOMETRY_PER_PIXEL: u64 = 64 + 144;
/// The positions of a source's samples in its photo, of a pixel of the finished tiles (at most
/// `MAX_SUBSAMPLES²` of 16 bytes), and their encoded copy in the requests to the windows.
const SAMPLES_PER_SOURCE: u64 = 2 * 16 * (MAX_SUBSAMPLES as u64) * (MAX_SUBSAMPLES as u64);
/// Per pixel of a colour task's tiles: its requests to the windows, a count and the samples.
const REQUEST_PER_PIXEL: u64 = 1 + SAMPLES_PER_SOURCE;
/// Per pixel of a colour task's tiles with the blend: the second source's layers (7), its target
/// (8), its choice and assignment (48), and its samples.
const SECOND_PER_PIXEL: u64 = 7 + 8 + 48 + SAMPLES_PER_SOURCE;
/// Per lattice point of the ring of a colour task's tiles with the blend
/// ([`parallaxcraft_raster::seams::ring`]): its plan position (24), top point (64) and choice (48)
/// while the ring is selected, and its label (40).
const RING_PER_POINT: u64 = 24 + 64 + 48 + 40;
/// Per photo pixel while a window task reads a photo: its decoded samples (at most 4 bands of 16
/// bits, 8 bytes), and beside them its file and their 8-bit copy, or the planes that take its
/// colour fringes out (at most 10 bytes, `parallaxcraft_image::fringe::correct`).
const PHOTO_PER_PIXEL: u64 = 18;
/// Per photo pixel of a window's photos: the colours of the pixels that chose them, as three bytes
/// and, once every photo is read, in the encoded outputs and their pack (ours). With seams by content
/// every valid source of a pixel asks its photo, up to
/// [`parallaxcraft_raster::content_seams::SEAM_SOURCES`] in place of two.
const WINDOW_PER_PHOTO_PIXEL: u64 = 2;
/// The piece of requests that a window holds at a time, as read and as samples ([`PIECE_PIXELS`]).
const WINDOW_PIECE: u64 = 2 * PIECE_PIXELS as u64 * (1 + 16 * (MAX_SUBSAMPLES * MAX_SUBSAMPLES) as u64);
/// Per pixel of a merge task's tiles: the tile read and its encoded copy, and the colours.
const MERGE_PER_PIXEL: u64 = 32;
/// Per pixel of a row of level-0 tiles that a fill or index task reads: the decoded tiles and the
/// row they are copied into.
const READ_PER_BAND_PIXEL: u64 = 18;
/// Per tile of the grid: its outcome in the tile lists of the fill and the index (both levels'
/// lists in the index).
const PER_TILE: u64 = 512;
/// The changed tiles that the fill publishes in one pack (pxc-i8ie): in one pack for all of them
/// gopro-415's (994 MB) were held twice, as tiles and as the pack.
const FILL_PACK_TILES: usize = 128;
/// Per pixel of the fill's pack while it is published: the encoded tile (at most its colours,
/// state, reason and source) and its copy in the pack.
const FILL_PACK_PER_PIXEL: u64 = 2 * 9;

/// The declared memory of a task ([`PARAM_MEMORY`]).
fn declared_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_MEMORY)?.parse().ok()
}

/// The memory of the tasks after the plan, from the grid (module document).
struct GridMemory {
    window: u64,
    fill: u64,
    index: u64,
}

impl GridMemory {
    fn of(plan: &RasterPlan, surface: SurfaceSize, photo_pixels: u64, sources: Sources) -> Self {
        let g = &plan.grid;
        let t = plan.tile_size;
        let band = u64::from(g.width) * u64::from(t) * READ_PER_BAND_PIXEL;
        let (nx, ny) = g.tiles(t);
        let tiles = u64::from(nx) * u64::from(ny) * PER_TILE;
        Self {
            // One photo decoded and one piece of its requests read at a time, the colours of all the
            // window's photos.
            window: MEMORY_BASE
                + WINDOW_PIECE
                + photo_pixels.saturating_mul(PHOTO_PER_PIXEL)
                + photo_pixels.saturating_mul(
                    u64::from(WINDOW_PHOTOS) * WINDOW_PER_PHOTO_PIXEL * sources.count().max(2) as u64 / 2,
                ),
            // The rows while the gaps are found, then the packs of the changed tiles.
            fill: MEMORY_BASE
                + tiles
                + surface.with(
                    (band + parallaxcraft_raster::fill::memory(g.width, t))
                        .max(FILL_PACK_TILES as u64 * u64::from(t) * u64::from(t) * FILL_PACK_PER_PIXEL),
                ),
            index: MEMORY_BASE
                + band
                + 2 * tiles
                + parallaxcraft_raster::levels::Pyramid::memory(g.width, g.height, t),
        }
    }

    /// A colour task of `tiles` tiles over the part `part` of the surface, with the `ring` lattice
    /// points of its seams' ring.
    fn colour(part: SurfaceSize, tiles: usize, tile: u32, sources: Sources, ring: u64, halo: u64) -> u64 {
        let (second, ring) = match sources {
            Sources::Two => (SECOND_PER_PIXEL, ring * RING_PER_POINT),
            Sources::One => (0, 0),
            Sources::Seams => {
                (u64::from(parallaxcraft_raster::content_seams::SEAM_SOURCES) * SECOND_PER_PIXEL, 0)
            }
        };
        let pass = ring
            + halo * GEOMETRY_PER_PIXEL
            + tiles as u64
                * u64::from(tile)
                * u64::from(tile)
                * (GEOMETRY_PER_PIXEL + REQUEST_PER_PIXEL + second);
        // The GPU variant lays the device's index out on the host before the pass.
        MEMORY_BASE + part.with(pass.max(2 * part.on_device()))
    }

    fn merge(tiles: usize, tile: u32) -> u64 {
        MEMORY_BASE + tiles as u64 * u64::from(tile) * u64::from(tile) * MERGE_PER_PIXEL
    }
}

/// The bytes of the level tiles that the stage writes (with no compression gain): the occupied
/// level-0 tiles (colours, states, reasons, two-byte sources) and every reduced level (colours and
/// states). The fill's rewrites of the few tiles with a filled pixel are not counted.
fn level_bytes(plan: &RasterPlan) -> u64 {
    let t = u64::from(plan.tile_size);
    let occupied: u64 = plan.occupied.iter().map(|r| u64::from(r[1])).sum();
    let mut bytes = occupied * t * t * 7;
    let (mut w, mut h) = (plan.grid.width, plan.grid.height);
    for _ in 0..parallaxcraft_raster::levels::reduced_levels(w, h, plan.tile_size) {
        (w, h) = (w.div_ceil(2), h.div_ceil(2));
        bytes += u64::from(w) * u64::from(h) * 4;
    }
    bytes
}

fn plan_of(store: &dyn ArtifactStore, name: &ContentHash) -> Result<RasterPlan, TaskFailure> {
    match get_json::<PlanOutcome>(store, name, PLAN_KIND)? {
        PlanOutcome::Planned(p) => Ok(*p),
        other => Err(wrong_input(format!("the plan has no grid: {other:?}"))),
    }
}

/// The values of the tasks that read [`Loaded::scene`] ([`TaskKind::method`]): a task has no
/// top surface parameter when it is the default.
fn scene_values() -> BTreeMap<String, String> {
    super::method_values(&[(TOP_SURFACE, &TopSurface::default())])
}

impl TaskKind for PlanTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.plan")
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        scene_values()
    }

    /// The surface index is built on every CPU slot it gets (it runs alone, before the colour
    /// tasks).
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let l = load(env, input, None)?;
        let scene = l.scene(input)?;
        let text = input.params.get(PIXEL_SIZE).map_or("auto", String::as_str);
        let region = match input.params.get(REGION) {
            None => None,
            Some(t) => Some(parse_region(t).ok_or_else(|| wrong_input(format!("region {t:?}")))?),
        };
        let long_side = match input.params.get(LONG_SIDE) {
            None => None,
            Some(t) => Some(t.parse::<u32>().map_err(|_| wrong_input(format!("long side {t:?}")))?),
        };
        let q = l.frame.q();
        let plan_frame = [0, 1, 2].map(|k| [q[(0, k)], q[(1, k)], q[(2, k)]]);
        let extent = plan_extent(l.index.vertices(), &l.frame, &l.volume).and_then(|e| match region {
            None => Some(e),
            Some(r) => e.clip(&PlanRect { min: [r[0], r[1]], max: [r[2], r[3]] }),
        });
        let outcome = match extent {
            None => PlanOutcome::NoExtent,
            Some(extent) => {
                let (pixel, source, auto) = if let Some(n) = long_side {
                    match for_long_side(&extent, n) {
                        Some(v) => (v, PixelSource::LongSide, None),
                        None => {
                            return put_json(
                                env.store(),
                                env.scope(),
                                PLAN_KIND,
                                &PlanOutcome::NoLongSidePixel,
                                &Names::NONE,
                            );
                        }
                    }
                } else if text == "auto" {
                    let auto = automatic(&scene, &extent);
                    match auto {
                        PixelSize::Size { value, .. } => (value, PixelSource::Automatic, Some(auto)),
                        PixelSize::NoValue { places } => {
                            return put_json(
                                env.store(),
                                env.scope(),
                                PLAN_KIND,
                                &PlanOutcome::NoPixelSize { places },
                                &Names::NONE,
                            );
                        }
                    }
                } else {
                    let v: f64 = text.parse().map_err(|_| wrong_input(format!("pixel size {text:?}")))?;
                    (v, PixelSource::Given, None)
                };
                match Grid::new(&extent, pixel) {
                    Ok(grid) => {
                        let (vertices, faces) = (l.index.vertices(), l.index.triangles());
                        let occupied = occupied_tiles(&grid, TILE_SIZE, &l.frame, vertices, faces);
                        let nx = grid.tiles(TILE_SIZE).0.max(1) as usize;
                        let tiles: Vec<(u32, u32)> = (0..occupied.len())
                            .filter(|&k| occupied[k])
                            .map(|k| ((k % nx) as u32, (k / nx) as u32))
                            .collect();
                        env.check_cancel()?;
                        PlanOutcome::Planned(Box::new(RasterPlan {
                            grid,
                            pixel_source: source,
                            automatic: auto,
                            plan_frame,
                            projection: l.projection,
                            projection_axes: [0, 1, 2].map(|k| {
                                let a = &l.projection_axes;
                                [a[(0, k)], a[(1, k)], a[(2, k)]]
                            }),
                            tile_size: TILE_SIZE,
                            kernel_version: KERNEL_VERSION,
                            occupied: runs(&occupied),
                            parts: parts::put_parts(env, &scene, &grid, TILE_SIZE, &tiles)?,
                            orientation: put_json(
                                env.store(),
                                env.scope(),
                                ORIENTATION_KIND,
                                &l.orientation,
                                &Names::NONE,
                            )?,
                        }))
                    }
                    Err(e) => PlanOutcome::OutOfRange { detail: e.to_string() },
                }
            }
        };
        let names = match &outcome {
            PlanOutcome::Planned(plan) => {
                env.count(STAT_WORK_RASTER_PIXELS, u64::from(plan.grid.width) * u64::from(plan.grid.height));
                Names::needs([plan.parts, plan.orientation])
            }
            _ => Names::NONE,
        };
        put_json(env.store(), env.scope(), PLAN_KIND, &outcome, &names)
    }
}

/// Reads and decodes `part` of the pinned photo of a camera of `size` into 8-bit samples, with the
/// colour fringes `fringe` of its sensor taken out ([`fringe`]; none: the photo's own samples).
fn read_photo(
    env: &dyn TaskEnv,
    input: &TaskInput,
    photo: &Photo,
    size: (u32, u32),
    [x0, y0, x1, y1]: [u32; 4],
    fringe: Option<&parallaxcraft_image::fringe::Fringe>,
) -> Result<(u32, u32, u8, Vec<u8>), TaskFailure> {
    use parallaxcraft_image::fringe::{correct, cut, widen};
    let at = crate::photo::locate(env, input, photo.hash)?;
    let pinned = at.pinned(photo.hash, MAX_PHOTO_BYTES);
    let part = parallaxcraft_image::Part { x0, y0, x1, y1 };
    let held = fringe.map_or(part, |f| widen(part, size, f));
    let mut d = crate::photo::decoded_part(env, &pinned, &DECODE_LIMITS, size, held)
        .map_err(|e| match e {
            PhotoError::Failure(f) => f,
            PhotoError::Decode(e) => wrong_input(format!("{}/{}: {e}", at.root, at.path)),
        })?
        .map_err(wrong_input)?;
    if let Some(f) = fringe {
        let _fringe = tracing::info_span!("fringe").entered();
        correct(&mut d, (held.x0, held.y0), size, f);
        d = cut(&d, held, part);
    }
    let data = match d.samples {
        parallaxcraft_image::Samples::U8(v) => v,
        parallaxcraft_image::Samples::U16(v) => v.into_iter().map(|s| (s >> 8) as u8).collect(),
    };
    Ok((d.width, d.height, d.bands, data))
}

/// A tile's payload: its name and its encoded bytes, until they are published packed
/// ([`put_tiles`]).
type Payload = (ContentHash, Vec<u8>);

/// A tile's outcome with its payload ([`encoded_tile`]).
type Encoded = (TileEntry, Option<Payload>);

/// Encodes a tile and gives its outcome with its payload: valid empty with no payload when all its
/// pixels are empty for one reason (at a reduced level: all empty).
fn encoded_tile(header: TileHeader, px: &Pixels) -> Result<Encoded, TaskFailure> {
    let all_empty = px.state.iter().all(|&s| s == 0);
    let uniform = if header.level == 0 { px.uniform_empty() } else { all_empty.then_some(Reason::None) };
    let (outcome, payload) = match uniform {
        Some(reason) => (TileOutcome::Empty { reason }, None),
        None => {
            let (hash, bytes) = encode_tile(header, px).map_err(|e| wrong_input(e.to_string()))?;
            (TileOutcome::Payload { hash }, Some((hash, bytes)))
        }
    };
    Ok((TileEntry { tx: header.tx, ty: header.ty, outcome }, payload))
}

/// [`encoded_tile`] of a level-0 tile with its second sources (an unblended tile) when it has
/// them.
fn encoded_layers(header: TileHeader, px: &Pixels, second: Option<&Second>) -> Result<Encoded, TaskFailure> {
    let Some(second) = second else { return encoded_tile(header, px) };
    match px.uniform_empty() {
        Some(reason) => {
            Ok((TileEntry { tx: header.tx, ty: header.ty, outcome: TileOutcome::Empty { reason } }, None))
        }
        None => {
            let (hash, bytes) =
                encode_unblended_tile(header, px, second).map_err(|e| wrong_input(e.to_string()))?;
            Ok((
                TileEntry { tx: header.tx, ty: header.ty, outcome: TileOutcome::Payload { hash } },
                Some((hash, bytes)),
            ))
        }
    }
}

/// Publishes tile outcomes with the payloads of `packed` in the same container (plans/fv/
/// platform.md §3.4 "Pack files"): one publication for the tiles of a task, its flushes paid once
/// (pxc-9y7v: a publication per tile made most of the 16,573 flushes of C10 on `gopro-415`). Each
/// payload keeps its own name, so the product and its readers are those of tiles stored alone;
/// the store reads a payload from its range here and keeps this container while it keeps one.
fn put_tiles(env: &dyn TaskEnv, tiles: &Tiles, packed: Vec<Payload>) -> Result<ContentHash, TaskFailure> {
    put_packed(env, TILES_KIND, tiles, &tiles.names(), packed)
}

/// Publishes `value` as the JSON chunk of a container of `kind` that carries the payloads of
/// `packed` ([`put_tiles`]).
fn put_packed<T: Serialize>(
    env: &dyn TaskEnv,
    kind: &str,
    value: &T,
    names: &Names,
    packed: Vec<Payload>,
) -> Result<ContentHash, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let json = parallaxcraft_types::canonical::to_canonical_json(value).map_err(|e| encode(e.to_string()))?;
    let mut writer = ContainerWriter::new(kind, 1).map_err(|e| encode(e.to_string()))?;
    names.write(&mut writer);
    writer.chunk(1, 1, json).map_err(|e| encode(e.to_string()))?;
    if !packed.is_empty() {
        add_items(&mut writer, packed).map_err(|e| encode(e.to_string()))?;
    }
    let (_, bytes) = writer.finish().map_err(|e| encode(e.to_string()))?;
    Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
}

/// The GPU places of a colour task: one of the 8 of a GPU, so 8 are in flight. With the device
/// held for each ray-service call only ([`HeldRays`]), a task holds it a fifth of its time or
/// less; with 4 in flight the stage was bound by their CPU work, not the device (pxc-bu25).
const GPU_PLACES: u32 = 1;

/// The occupied tiles in the order the colour tasks take them: blocks of `side` × `side` tiles in
/// row order, each block's tiles in row order. A task takes the next `side²` of them, so it holds
/// one whole block, or the occupied parts of neighbouring blocks at the surface's edges.
fn colour_order(occupied: &[bool], nx: u32, ny: u32, side: u32) -> Vec<(u32, u32)> {
    let side = side.max(1);
    let mut out = Vec::new();
    for by in (0..ny).step_by(side as usize) {
        for bx in (0..nx).step_by(side as usize) {
            for ty in by..(by + side).min(ny) {
                for tx in bx..(bx + side).min(nx) {
                    if occupied[(ty * nx + tx) as usize] {
                        out.push((tx, ty));
                    }
                }
            }
        }
    }
    out
}

fn tile_name(tx: u32, ty: u32) -> String {
    format!("{tx}:{ty}")
}

fn parse_tile(item: &str) -> Result<(u32, u32), TaskFailure> {
    let (a, b) = item.split_once(':').ok_or_else(|| wrong_input(format!("{item:?} is not a tile")))?;
    match (a.parse(), b.parse()) {
        (Ok(x), Ok(y)) => Ok((x, y)),
        _ => Err(wrong_input(format!("{item:?} is not a tile"))),
    }
}

impl TaskKind for ColourTask {
    fn info(&self) -> KindInfo {
        kind_info(COLOUR_KIND)
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        scene_values()
    }

    /// The ray tests on the GPU (plans/speed.md §S4 "C10 plan-view orthomosaic"): the same
    /// tiles.
    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_raster::gpu::KERNEL_ID)
    }

    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    /// Only the windows and the merges (or the stack tasks of the seams) read the unblended tiles
    /// and the requests, most of what the step writes. Each setting of a later run either goes to
    /// the colour tasks themselves or leaves those readers hits, so none makes them again.
    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        params.get(PARAM_GPU_MEMORY)?.parse().ok()
    }

    fn gpu_host_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let _colour = tracing::info_span!("colour", tiles = input.items.len()).entered();
        let plan_name = input.inputs.get(4).ok_or_else(|| wrong_input("no plan input"))?;
        let plan = plan_of(env.store(), plan_name)?;
        let mut tiles = Vec::with_capacity(input.items.len());
        for item in &input.items {
            let (tx, ty) = parse_tile(item)?;
            let (nx, ny) = plan.grid.tiles(plan.tile_size);
            if tx >= nx || ty >= ny {
                return Err(wrong_input(format!("tile {item} is outside the grid")));
            }
            tiles.push((tx, ty));
        }
        let l = tracing::info_span!("load").in_scope(|| load_part(env, input, &plan, &tiles))?;
        let focus = focus::focus_of(env.store(), input)?;
        let focus = focus.for_cameras(&l.cameras);
        let sharpness = sharp::sharp_of(env.store(), input, &l.cameras)?;
        let scene = l.scene(input)?.with_focus(focus.as_ref()).with_sharp(Some(&sharpness));
        // The GPU variant: the index of the task's part on the device, the ray queries of the
        // geometry pass there, the close ones and the rest on the CPU. The tiles, and so the bytes,
        // are those of the CPU variant; the share of the queries that the CPU decided goes to the
        // task's statistics. The device is held for each ray-service call only ([`HeldRays`]): the
        // CPU rounds between (the candidates, the confirmations) run beside the other GPU tasks'
        // device work (plans/speed.md §S3 "Who holds the GPU when").
        let runner = if input.on_gpu() { Some(env.gpu_runner()?) } else { None };
        let device = match &runner {
            Some(r) => Some(
                tracing::info_span!("gpu.index")
                    .in_scope(|| GpuRays::new(r, &l.index, PASS_QUERIES, env.cancel()))?,
            ),
            None => None,
        };
        let held = device.as_ref().map(|rays| HeldRays::new(rays, env));
        let rays = held.as_ref().map_or(Rays::Cpu, |d| Rays::Device(d));
        // All tiles of the task in one pass: their walks share the rounds, one device call a round
        // for all of them, at most a tile's pixels in a round (pxc-9y7v).
        env.check_cancel()?;
        let rects: Vec<_> =
            tiles.iter().map(|&(tx, ty)| plan.grid.tile_rect(plan.tile_size, tx, ty)).collect();
        let sources = sources_of(&input.params);
        // With the ghosting filter, the masks of the judges it reads (its inputs after the plan, the
        // focus and the sharpness).
        let after = 7;
        let masks = ghost::masks_for(env.store(), &plan, input.inputs.get(after..).unwrap_or(&[]))?;
        let geometries: Vec<_> = tracing::info_span!("geometry")
            .in_scope(|| {
                tiles_geometry_with(&scene, &plan.grid, &rects, rays, ROUND_WALKS, sources, masks.as_ref())
            })
            .map_err(|e| held.as_ref().and_then(HeldRays::failure).unwrap_or_else(|| e.into()))?;
        let geometries: Vec<_> = tiles.into_iter().zip(geometries).collect();
        let queries: u64 = geometries.iter().map(|(_, g)| g.queries).sum();
        // Every query of a CPU attempt is decided on the CPU; of a GPU attempt, the close ones and
        // those of the rounds that the device was held for (each answered close).
        let cpu_decided = device.as_ref().map_or(queries, |d| d.counts().close);
        let (cpu_rounds, cpu_round_queries) = held.as_ref().map_or((0, 0), HeldRays::on_cpu);
        let cpu_decided = cpu_decided + cpu_round_queries;
        if cpu_rounds > 0 {
            env.count(STAT_DEVICE_HELD_ROUNDS, cpu_rounds);
        }
        drop(held);
        drop(device);
        drop(runner);
        // The requests of each window: the pixels of the task's tiles that chose each of its
        // photos, with their samples, in tile order then pixel order (the order the merge puts
        // the colours back in).
        let photos = window_photos(&input.params)?;
        let _requests = tracing::info_span!("requests").entered();
        let mut out =
            Geometry { layered: geometries.iter().map(|(_, g)| g.layered).sum(), ..Geometry::default() };
        for (_, g) in &geometries {
            if let Some(c) = &g.ghost {
                out.ghost.get_or_insert_default().join(c);
            }
        }
        // Each tile's pass taken apart in tile order: its pixels, and its requests joined per
        // window and photo (their samples moved, held once).
        let mut tiles = Vec::with_capacity(geometries.len());
        let mut windows: BTreeMap<u32, BTreeMap<usize, Request>> = BTreeMap::new();
        for ((tx, ty), g) in geometries {
            // With the seam step, every valid source of each pixel with its score (a stack tile).
            let (px, second, stack, requests) = match sources {
                Sources::Seams => {
                    let (px, stack, requests) = g.into_stack();
                    (px, None, Some(stack), requests)
                }
                Sources::Two => {
                    let (px, second, requests) = g.into_requests();
                    (px, Some(second), None, requests)
                }
                Sources::One => {
                    let (px, _, requests) = g.into_requests();
                    (px, None, None, requests)
                }
            };
            for (c, r) in requests {
                let window =
                    u32::try_from(c / photos as usize).map_err(|_| wrong_input("too many photos"))?;
                match windows.entry(window).or_default().entry(c) {
                    std::collections::btree_map::Entry::Vacant(e) => {
                        e.insert(r);
                    }
                    std::collections::btree_map::Entry::Occupied(mut e) => e.get_mut().append(&r),
                }
            }
            tiles.push(((tx, ty), px, second, stack));
        }
        let mut packed = Vec::new();
        for (window, requests) in windows {
            let entries: Vec<Asked> = requests
                .into_iter()
                .map(|(c, request)| Asked {
                    image: l.cameras[c].image,
                    photo: l.photos[c].hash,
                    size: parallaxcraft_camera::CameraModel::size(&l.cameras[c].model),
                    request,
                })
                .collect();
            let (hash, bytes) = encode_requests(&entries)?;
            out.requests.insert(window, hash);
            packed.push((hash, bytes));
        }
        drop(_requests);
        // The tiles with their states, reasons and sources (the merge sets the colours), encoded
        // on the task's threads, kept in their order, and published in one container with the
        // requests.
        let _store = tracing::info_span!("store").entered();
        let encoded: Vec<Encoded> = tiles
            .into_par_iter()
            .map(|((tx, ty), px, second, stack)| {
                if let Some(stack) = stack {
                    return content_seams::encoded_stack(tx, ty, &px, stack);
                }
                encoded_layers(
                    TileHeader { level: 0, tx, ty, width: px.w, height: px.h },
                    &px,
                    second.as_ref(),
                )
            })
            .collect::<Result<_, _>>()?;
        for (entry, payload) in encoded {
            out.tiles.push(entry);
            packed.extend(payload);
        }
        let names =
            Names::needs(out.tiles.iter().filter_map(payload_of).chain(out.requests.values().copied()));
        let stored = put_packed(env, GEOMETRY_KIND, &out, &names, packed)?;
        env.count(STAT_RAY_QUERIES, queries);
        env.count(STAT_RAY_CPU_DECIDED, cpu_decided);
        Ok(stored)
    }
}

fn window_photos(params: &BTreeMap<String, String>) -> Result<u32, TaskFailure> {
    params
        .get(PARAM_WINDOW_PHOTOS)
        .and_then(|v| v.parse().ok())
        .filter(|&n: &u32| n > 0)
        .ok_or_else(|| wrong_input("no photo count of a window"))
}

/// The sources a colour task's walks look for, and the layers of the merges' tiles: with the blend
/// (the default) the second valid source too ([`blend`]).
fn sources_of(params: &BTreeMap<String, String>) -> Sources {
    if content_seams::content(params) {
        Sources::Seams
    } else if params.get(BLEND).is_some_and(|v| v == BLEND_OFF) {
        Sources::One
    } else {
        Sources::Two
    }
}

fn index_param(params: &BTreeMap<String, String>, key: &str) -> Result<u32, TaskFailure> {
    params.get(key).and_then(|v| v.parse().ok()).ok_or_else(|| wrong_input(format!("no {key} parameter")))
}

impl TaskKind for WindowTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.window")
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        fringe::values()
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    /// Only the merges (or the stack tasks of the seams) read the colours, and each setting of a
    /// later run that gives them other parameters gives the colour tasks other ones too.
    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }

    /// Reads only the fringes and the requests: each names its photo and the photo's size, so a
    /// window reads no image list and no orientation.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let window = index_param(&input.params, PARAM_WINDOW)?;
        let [_, fringes, geometry @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("a window task reads the plan, the fringes and the geometry"));
        };
        let store = env.store();
        let fringes = fringe::Fringes::read(store, fringes)?;
        // Where the requests of every colour task for the photos of this window are, per photo in
        // task order: only their index is held ([`read_request`] reads a piece of them).
        let mut photos: BTreeMap<u64, Wanted> = BTreeMap::new();
        {
            let _read = tracing::info_span!("requests").entered();
            for (task, name) in geometry.iter().enumerate() {
                let task = u32::try_from(task).map_err(|_| wrong_input("too many colour tasks"))?;
                let g: Geometry = get_json(store, name, GEOMETRY_KIND)?;
                let Some(hash) = g.requests.get(&window) else { continue };
                for (k, piece) in (0u32..).zip(read_request_index(store, hash)?) {
                    let entry = photos.entry(piece.image).or_insert_with(|| Wanted {
                        photo: Photo { hash: piece.photo },
                        size: piece.size,
                        part: piece.part,
                        requests: BTreeMap::new(),
                    });
                    if (entry.photo.hash, entry.size) != (piece.photo, piece.size) {
                        return Err(wrong_input(format!("two photos of image {}", piece.image)));
                    }
                    let (a, b) = (entry.part, piece.part);
                    entry.part = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                    let of_task = entry.requests.entry(task).or_insert((*hash, Vec::new()));
                    of_task.1.push((k, piece.pixels));
                }
            }
        }
        // Each photo is decoded once, the part under all its requests, and sampled for all of
        // them, a piece at a time; the colours go back to each task in the order it asked.
        let mut colours: BTreeMap<u32, Vec<Coloured>> = BTreeMap::new();
        for (image, Wanted { photo, size, part, requests }) in photos {
            env.check_cancel()?;
            let wrong_size =
                || wrong_input(format!("the photo {} is not {} × {}", photo.hash, size.0, size.1));
            let (w, h, bands, data) = {
                let _photo = tracing::info_span!("photo").entered();
                read_photo(env, input, &photo, size, part, fringes.of(image))?
            };
            let _sample = tracing::info_span!("sample").entered();
            let image_part = Image { width: w, height: h, bands, data: &data };
            for (task, (name, pieces)) in requests {
                let mut read = store.open_container(&name, &READ_BUDGET)?;
                let mut of_task = Vec::with_capacity(pieces.iter().map(|&(_, n)| n as usize).sum());
                for (k, pixels) in pieces {
                    let request = read_request(read.as_mut(), &name, k, pixels)?;
                    of_task.extend(
                        request.colours(size, &image_part, (part[0], part[1])).ok_or_else(wrong_size)?,
                    );
                }
                colours.entry(task).or_default().push((image, of_task));
            }
        }
        let _store = tracing::info_span!("store").entered();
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

impl TaskKind for MergeTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.merge")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let task = index_param(&input.params, PARAM_TASK)?;
        let [plan, geometry, sharpness, windows @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input(
                "a merge task reads the plan, its geometry, the sharpness and the windows",
            ));
        };
        let store = env.store();
        let plan = plan_of(store, plan)?;
        let g: Geometry = get_json(store, geometry, GEOMETRY_KIND)?;
        // The colours of each photo for this task's pixels, in the order they were asked.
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
        let missing =
            |image: u32| wrong_input(format!("no colour of image {image} for a pixel that chose it"));
        let sources = sources_of(&input.params);
        // The gains that take each photo's colours to the common light, before the blend; without
        // the blend the colours stay those of the photos.
        let rect_of = |e: &TileEntry| plan.grid.tile_rect(plan.tile_size, e.tx, e.ty);
        let light = match sources {
            Sources::Two => {
                let rects: Vec<_> = g.tiles.iter().filter(|e| payload_of(e).is_some()).map(rect_of).collect();
                sharp::light_of(store, sharpness, &streams.keys().copied().collect(), &rects)?
            }
            Sources::One | Sources::Seams => BTreeMap::new(),
        };
        let lit = |image: u32, (x, y): (u32, u32), rgb: [u8; 3]| match light.get(&u64::from(image)) {
            Some(gains) => gains.apply(x, y, rgb),
            None => rgb,
        };
        let mut next = |image: u32| -> Result<[u8; 3], TaskFailure> {
            streams.get_mut(&u64::from(image)).and_then(Iterator::next).ok_or_else(|| missing(image))
        };
        let mut out = Tiles { layered: g.layered, ghost: g.ghost, ..Tiles::default() };
        let mut packed = Vec::new();
        for e in g.tiles {
            let TileOutcome::Payload { .. } = e.outcome else {
                out.tiles.push(e);
                continue;
            };
            // Each pixel's colours in the order its colour task asked them: its selected image's,
            // then its second source's (each photo's colours come in pixel order).
            let (mut px, mut second) = match sources {
                Sources::One => (read_tile(store, &plan, &e)?, None),
                Sources::Seams => {
                    return Err(wrong_input("a merge task of the seam step (a stack task's work)"));
                }
                Sources::Two => {
                    let (px, second) = blend::read_unblended(store, &plan, &e)?;
                    (px, Some(second))
                }
            };
            let rect = rect_of(&e);
            for p in 0..px.state.len() {
                if px.state[p] != State::Observed as u8 {
                    continue;
                }
                let at = (rect.x0 + p as u32 % px.w, rect.y0 + p as u32 / px.w);
                let rgb = lit(px.source[p], at, next(px.source[p])?);
                px.rgb[3 * p..3 * p + 3].copy_from_slice(&rgb);
                if let Some(s) = second.as_mut().filter(|s| s.source[p] != NO_SOURCE) {
                    let rgb = lit(s.source[p], at, next(s.source[p])?);
                    s.rgb[3 * p..3 * p + 3].copy_from_slice(&rgb);
                }
            }
            let header = TileHeader { level: 0, tx: e.tx, ty: e.ty, width: px.w, height: px.h };
            let (entry, payload) = encoded_layers(header, &px, second.as_ref())?;
            out.tiles.push(entry);
            packed.extend(payload);
        }
        if let Some((image, _)) = streams.iter().find(|(_, s)| s.len() > 0) {
            return Err(wrong_input(format!("colours of image {image} that no pixel took")));
        }
        put_tiles(env, &out, packed)
    }
}

/// The payload of a tile outcome, if it has one.
fn payload_of(e: &TileEntry) -> Option<ContentHash> {
    match e.outcome {
        TileOutcome::Payload { hash } => Some(hash),
        TileOutcome::Empty { .. } => None,
    }
}

/// A photo of a window, the part of it under all its requests, and per colour task (its index) that
/// asked it, the task's requests: their container, and the place and the pixels of each piece.
struct Wanted {
    photo: Photo,
    size: (u32, u32),
    part: [u32; 4],
    requests: BTreeMap<u32, (ContentHash, Vec<(u32, u32)>)>,
}

/// The colours of the pixels of one colour task that chose a photo, in the order they asked: the
/// photo's image id and the colours ([`encode_colours`]).
type Coloured = (u64, Vec<[u8; 3]>);

/// The samples that one colour task's pixels ask of a photo ([`encode_requests`]).
struct Asked {
    image: u64,
    /// The photo's pinned hash and size, so that a window reads no image list.
    photo: ContentHash,
    size: (u32, u32),
    request: Request,
}

/// A piece of the requests of a window from one geometry task, without its samples
/// ([`encode_requests`]).
struct Piece {
    image: u64,
    photo: ContentHash,
    size: (u32, u32),
    pixels: u32,
    /// The pixels of the photo under the piece's samples ([`Request::part`]).
    part: [u32; 4],
}

/// The chunks of the counts and of the samples of piece `k` of a `c10.requests` container.
fn piece_chunks(k: u32) -> Result<[u32; 2], TaskFailure> {
    let first = k.checked_mul(2).and_then(|k| k.checked_add(3));
    first.map(|f| [f - 1, f]).ok_or_else(|| wrong_input("too many pieces of requests"))
}

/// The requests of a window from one geometry task ([`Geometry::requests`]): a `c10.requests`
/// container, little-endian, of pieces of at most [`PIECE_PIXELS`] pixels that chose one photo, the
/// photos in camera order and the pieces of a photo in pixel order, so that a window holds one piece
/// at a time. Chunk 1 is their index: per piece the photo's image id (u64), pinned hash (32 bytes),
/// width and height (u32 each), the pixel count `n` (u32) and the part of the photo under the
/// samples (4 × u32). Then per piece two chunks ([`piece_chunks`]): the `n` sample counts (u8 each),
/// and the samples (x, y as f64 each) as records for the store's record filter.
fn encode_requests(entries: &[Asked]) -> Result<Payload, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let mut writer = ContainerWriter::new(REQUESTS_KIND, 2).map_err(|e| encode(e.to_string()))?;
    let (mut index, mut pieces) = (Vec::new(), 0u32);
    for a in entries {
        let mut left = a.request.samples.as_slice();
        for counts in a.request.counts.chunks(PIECE_PIXELS as usize) {
            let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
            let (samples, rest) =
                left.split_at_checked(n).ok_or_else(|| encode("a request lacks samples".into()))?;
            left = rest;
            let piece = Request { counts: counts.to_vec(), samples: samples.to_vec() };
            let part = piece.part(a.size).ok_or_else(|| encode("a request of an empty photo".into()))?;
            index.extend_from_slice(&a.image.to_le_bytes());
            index.extend_from_slice(a.photo.as_bytes());
            for v in [a.size.0, a.size.1, counts.len() as u32].into_iter().chain(part) {
                index.extend_from_slice(&v.to_le_bytes());
            }
            let [of_counts, of_samples] = piece_chunks(pieces)?;
            let bytes: Vec<u8> =
                piece.samples.iter().flat_map(|s| [s.x.to_le_bytes(), s.y.to_le_bytes()]).flatten().collect();
            writer
                .chunk(of_counts, counts.len() as u64, piece.counts)
                .and_then(|w| w.records(of_samples, n as u64, bytes, 8, 2))
                .map_err(|e| encode(e.to_string()))?;
            pieces += 1;
        }
    }
    writer.chunk(1, u64::from(pieces), index).map_err(|e| encode(e.to_string()))?;
    writer.finish().map_err(|e| encode(e.to_string()))
}

/// The pieces of a container of requests, in their order.
fn read_request_index(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<Piece>, TaskFailure> {
    let index = payload_chunk(store, REQUESTS_KIND, name)?;
    let mut index = Bytes { bytes: &index, at: 0, name };
    let mut out = Vec::new();
    while !index.done() {
        let image = index.u64()?;
        let photo = ContentHash::from_bytes(index.take(32)?.try_into().map_err(|_| index.short())?);
        let size = (index.u32()?, index.u32()?);
        let pixels = index.u32()?;
        let part = [index.u32()?, index.u32()?, index.u32()?, index.u32()?];
        if pixels == 0 || pixels > PIECE_PIXELS {
            return Err(wrong_input(format!("{name}: a piece of {pixels} pixels")));
        }
        if part[0] >= part[2] || part[1] >= part[3] || part[2] > size.0 || part[3] > size.1 {
            return Err(wrong_input(format!("{name}: a part outside its photo")));
        }
        out.push(Piece { image, photo, size, pixels, part });
    }
    Ok(out)
}

/// Piece `k` of a container of requests, of `pixels` pixels.
fn read_request(
    read: &mut dyn parallaxcraft_store::ContainerRead,
    name: &ContentHash,
    k: u32,
    pixels: u32,
) -> Result<Request, TaskFailure> {
    let [of_counts, of_samples] = piece_chunks(k)?;
    let counts = read.chunk(of_counts, &READ_BUDGET)?;
    if counts.len() != pixels as usize
        || counts.iter().any(|&c| c == 0 || u32::from(c) > MAX_SUBSAMPLES * MAX_SUBSAMPLES)
    {
        return Err(wrong_input(format!("{name}: a pixel's sample count is out of range")));
    }
    let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
    let bytes = read.chunk(of_samples, &READ_BUDGET)?;
    let mut bytes = Bytes { bytes: &bytes, at: 0, name };
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        samples.push(Vector2::new(bytes.f64()?, bytes.f64()?));
    }
    if !bytes.done() {
        return Err(wrong_input(format!("{name}: samples past the piece's pixels")));
    }
    Ok(Request { counts, samples })
}

/// The colours of one geometry task's pixels from a window ([`Window::colours`]): a `c10.colours`
/// container whose chunk 1 holds, per photo, the image id (u64), the pixel count `n` (u32), and
/// `n` sRGB colours (3 bytes each), in the order the task asked; little-endian.
fn encode_colours(entries: &[Coloured]) -> Result<Payload, TaskFailure> {
    let mut bytes = Vec::new();
    for (image, colours) in entries {
        let n = u32::try_from(colours.len()).map_err(|_| wrong_input("a window of over 2³² pixels"))?;
        bytes.extend_from_slice(&image.to_le_bytes());
        bytes.extend_from_slice(&n.to_le_bytes());
        bytes.extend(colours.iter().flatten());
    }
    payload_container(COLOURS_KIND, bytes)
}

fn read_colours(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Vec<Coloured>, TaskFailure> {
    let chunk = payload_chunk(store, COLOURS_KIND, name)?;
    let mut r = Bytes { bytes: &chunk, at: 0, name };
    let mut out = Vec::new();
    while !r.done() {
        let image = r.u64()?;
        let n = r.u32()? as usize;
        let rgb = r.take(n.checked_mul(3).ok_or_else(|| r.short())?)?;
        out.push((image, rgb.as_chunks::<3>().0.to_vec()));
    }
    Ok(out)
}

/// A container of `kind` with `bytes` as its chunk 1, and its name.
fn payload_container(kind: &str, bytes: Vec<u8>) -> Result<Payload, TaskFailure> {
    let encode = |e: String| TaskFailure::Error { code: "encode".into(), detail: e };
    let mut writer = ContainerWriter::new(kind, 1).map_err(|e| encode(e.to_string()))?;
    writer.chunk(1, bytes.len() as u64, bytes).map_err(|e| encode(e.to_string()))?;
    let (hash, bytes) = writer.finish().map_err(|e| encode(e.to_string()))?;
    Ok((hash, bytes))
}

/// Chunk 1 of the stored container `name` of `kind`.
fn payload_chunk(store: &dyn ArtifactStore, kind: &str, name: &ContentHash) -> Result<Vec<u8>, TaskFailure> {
    let head = store.head(name, &READ_BUDGET)?;
    if head.kind() != kind {
        return Err(wrong_input(format!("{name} is a {}, not a {kind}", head.kind())));
    }
    Ok(store.chunk(name, &head, 1, &READ_BUDGET)?.to_vec())
}

/// A little-endian reader of a payload chunk.
struct Bytes<'a> {
    bytes: &'a [u8],
    at: usize,
    name: &'a ContentHash,
}

impl<'a> Bytes<'a> {
    fn done(&self) -> bool {
        self.at >= self.bytes.len()
    }

    fn short(&self) -> TaskFailure {
        wrong_input(format!("{}: the payload ends early", self.name))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], TaskFailure> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or_else(|| self.short())?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, TaskFailure> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| self.short())?))
    }

    fn u64(&mut self) -> Result<u64, TaskFailure> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| self.short())?))
    }

    fn f64(&mut self) -> Result<f64, TaskFailure> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().map_err(|_| self.short())?))
    }
}

/// The level-0 tile outcomes checked against the expected domain of the grid, in row order.
fn checked_entries(plan: &RasterPlan, entries: Vec<TileEntry>) -> Result<Vec<TileEntry>, TaskFailure> {
    let g = &plan.grid;
    check_domain(0, g.width, g.height, plan.tile_size, entries).map_err(|e| match e {
        parallaxcraft_raster::product::CheckError::MissingTile { .. } => {
            TaskFailure::Error { code: "missing_tile".into(), detail: e.to_string() }
        }
        other => wrong_input(other.to_string()),
    })
}

/// The pixels of a level-0 tile: its payload read and checked, or its empty outcome.
fn read_tile(store: &dyn ArtifactStore, plan: &RasterPlan, e: &TileEntry) -> Result<Pixels, TaskFailure> {
    let rect = plan.grid.tile_rect(plan.tile_size, e.tx, e.ty);
    match e.outcome {
        TileOutcome::Empty { reason } => Ok(Pixels::empty(rect.w, rect.h, reason)),
        TileOutcome::Payload { hash } => {
            let bytes = store.get(&hash, &READ_BUDGET)?;
            let (h, px) = decode_tile(&hash, &bytes).map_err(|x| wrong_input(x.to_string()))?;
            if (h.level, h.tx, h.ty, h.width, h.height) != (0, e.tx, e.ty, rect.w, rect.h) {
                return Err(wrong_input(format!("tile {hash} is not tile 0:{}:{}", e.tx, e.ty)));
            }
            Ok(px)
        }
    }
}

/// One row of level-0 tiles as rows of the raster (the tiles read on the task's threads; the
/// first failing tile in row order gives the error).
fn read_band(store: &dyn ArtifactStore, plan: &RasterPlan, row: &[TileEntry]) -> Result<Pixels, TaskFailure> {
    let g = &plan.grid;
    let Some(first) = row.first() else { return Ok(Pixels::empty(g.width, 0, Reason::None)) };
    let height = g.tile_rect(plan.tile_size, first.tx, first.ty).h;
    let tiles: Vec<Result<Pixels, TaskFailure>> = row.par_iter().map(|e| read_tile(store, plan, e)).collect();
    let mut band = Pixels::empty(g.width, height, Reason::None);
    for (e, px) in row.iter().zip(tiles) {
        let px = px?;
        band.blit(g.tile_rect(plan.tile_size, e.tx, e.ty).x0, 0, &px);
    }
    Ok(band)
}

impl TaskKind for FillTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.fill")
    }

    fn method(&self, _settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        scene_values()
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let plan_name = input.inputs.get(4).ok_or_else(|| wrong_input("no plan input"))?;
        let plan = plan_of(env.store(), plan_name)?;
        // The tile lists and the scene are read side by side; an error of the tiles comes first.
        let (entries, l) = rayon::join(
            || -> Result<(Vec<TileEntry>, u64, Option<enhance::Enhanced>), TaskFailure> {
                let mut entries = Vec::new();
                let mut layered = 0;
                let mut parts = Vec::new();
                for name in &input.inputs[5..] {
                    let t: Tiles = get_json(env.store(), name, TILES_KIND)?;
                    layered += t.layered;
                    entries.extend(t.tiles);
                    parts.extend(t.enhancement);
                }
                // With the enhancement the tiles are the applications': the account of the step
                // is joined, and the layered count is the merges' (in it).
                let enhanced = enhance::join(parts)?;
                if let Some(e) = &enhanced {
                    layered = e.layered;
                }
                // The tiles with no colour task: surface gaps (module document).
                let nx = plan.grid.tiles(plan.tile_size).0.max(1);
                for (k, _) in plan.occupied_tiles().iter().enumerate().filter(|(_, o)| !**o) {
                    let k = k as u32;
                    entries.push(TileEntry {
                        tx: k % nx,
                        ty: k / nx,
                        outcome: TileOutcome::Empty { reason: Reason::SurfaceGap },
                    });
                }
                Ok((checked_entries(&plan, entries)?, layered, enhanced))
            },
            || load(env, input, Some(&plan)),
        );
        let (mut entries, layered, enhancement) = entries?;
        let l = l?;
        let scene = l.scene(input)?;
        let mode = match input.params.get(FILL) {
            None => FillMode::default(),
            Some(w) => FillMode::from_word(w).ok_or_else(|| wrong_input(format!("fill {w:?}")))?,
        };
        let mut gaps = parallaxcraft_raster::fill::GapFill::new(&scene, &plan.grid, mode);
        let nx = plan.grid.tiles(plan.tile_size).0.max(1) as usize;
        for row in entries.chunks(nx) {
            env.check_cancel()?;
            gaps.push(&read_band(env.store(), &plan, row)?);
        }
        env.check_cancel()?;
        let (report, filled) = gaps.finish();
        // The fill changes a pixel only from empty to filled: the tiles with a filled pixel are
        // read again and stored with it, the others keep their outcome.
        let (w, t) = (plan.grid.width as usize, plan.tile_size as usize);
        let mut by_tile: BTreeMap<usize, Vec<(usize, [u8; 3])>> = BTreeMap::new();
        for (p, rgb) in filled {
            let (x, y) = (p % w, p / w);
            let k = (y / t) * nx + x / t;
            let local = (y % t)
                * plan.grid.tile_rect(plan.tile_size, (x / t) as u32, (y / t) as u32).w as usize
                + x % t;
            by_tile.entry(k).or_default().push((local, rgb));
        }
        // Published in packs of [`FILL_PACK_TILES`], so that the encoded tiles of a large raster are
        // never held together.
        let by_tile: Vec<_> = by_tile.into_iter().collect();
        for batch in by_tile.chunks(FILL_PACK_TILES) {
            env.check_cancel()?;
            let changed: Vec<Result<(usize, Encoded), TaskFailure>> = batch
                .par_iter()
                .map(|(k, values)| {
                    let e = entries.get(*k).ok_or_else(|| wrong_input("a filled pixel outside the grid"))?;
                    let mut px = read_tile(env.store(), &plan, e)?;
                    parallaxcraft_raster::fill::apply(&mut px, values);
                    let header = TileHeader { level: 0, tx: e.tx, ty: e.ty, width: px.w, height: px.h };
                    Ok((*k, encoded_tile(header, &px)?))
                })
                .collect();
            let mut packed = Vec::new();
            for c in changed {
                let (k, (e, payload)) = c?;
                entries[k] = e;
                packed.extend(payload);
            }
            put_packed(env, FILL_PACK_KIND, &packed.len(), &Names::NONE, packed)?;
        }
        let out = Tiles { tiles: entries, layered, fill: Some(report), enhancement, ..Tiles::default() };
        put_tiles(env, &out, Vec::new())
    }

    /// The tile reads, the gaps' decisions and the changed tiles' encodes run on every CPU slot it
    /// gets (it runs alone, after the colour tasks).
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }
}

impl TaskKind for IndexTask {
    fn info(&self) -> KindInfo {
        kind_info("c10.index")
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [plan_name, filled, ghosting @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the index reads the plan and the fill output"));
        };
        let plan = plan_of(env.store(), plan_name)?;
        let ghosting = ghost::report(env.store(), &input.params, ghosting)?;
        let t: Tiles = get_json(env.store(), filled, TILES_KIND)?;
        let fill = t.fill.ok_or_else(|| wrong_input("the fill output has no fill report"))?;
        let entries = checked_entries(&plan, t.tiles)?;
        let mut counts = Counts { layered: t.layered, ..Counts::default() };
        let g = plan.grid;
        let tile = plan.tile_size;
        let mut levels = vec![Level { level: 0, width: g.width, height: g.height, tiles: Vec::new() }];
        let (mut w, mut h) = (g.width, g.height);
        for level in 1..=parallaxcraft_raster::levels::reduced_levels(g.width, g.height, tile) {
            (w, h) = (w.div_ceil(2), h.div_ceil(2));
            levels.push(Level { level, width: w, height: h, tiles: Vec::new() });
        }
        // Each complete row of tiles of a reduced level is encoded on the task's threads, in row
        // order, and its payloads published in one container ([`put_tiles`]), which the
        // manifest's references keep.
        let mut emit = |level: u32, ty: u32, rows: &Pixels| -> Result<(), TaskFailure> {
            let nx = rows.w.div_ceil(tile);
            let tiles: Vec<Result<Encoded, TaskFailure>> = (0..nx)
                .into_par_iter()
                .map(|tx| {
                    let x0 = tx * tile;
                    let rect =
                        parallaxcraft_raster::grid::Rect { x0, y0: 0, w: tile.min(rows.w - x0), h: rows.h };
                    let header = TileHeader { level, tx, ty, width: rect.w, height: rect.h };
                    encoded_tile(header, &rows.crop(&rect))
                })
                .collect();
            let mut row = Tiles::default();
            let mut packed = Vec::new();
            for t in tiles {
                let (entry, payload) = t?;
                row.tiles.push(entry);
                packed.extend(payload);
            }
            if !packed.is_empty() {
                put_tiles(env, &row, packed)?;
            }
            levels[level as usize].tiles.extend(row.tiles);
            Ok(())
        };
        let mut pyramid = parallaxcraft_raster::levels::Pyramid::new(g.width, g.height, tile);
        let nx = g.tiles(tile).0.max(1) as usize;
        for row in entries.chunks(nx) {
            env.check_cancel()?;
            let band = read_band(env.store(), &plan, row)?;
            counts.add(&band);
            pyramid.push(&band, &mut emit)?;
        }
        pyramid.finish(&mut emit)?;
        levels[0].tiles = entries;
        let frame = PlanFrame::new(Matrix3::from_fn(|r, c| plan.plan_frame[c][r]))
            .map_err(|e| wrong_input(e.to_string()))?;
        let manifest = Manifest {
            kernel_version: KERNEL_VERSION,
            plan_frame: plan.plan_frame,
            frame_source: FrameSource::ModelFrame,
            projection: plan.projection,
            projection_axes: plan.projection_axes,
            grid: g,
            model_geometry: g.model_geometry(),
            internal_geometry: g.internal_geometry(&frame),
            unit: UNIT.into(),
            pixel_source: plan.pixel_source,
            states: STATES.into(),
            tile_size: plan.tile_size,
            levels,
            counts,
            fill,
            enhancement: t.enhancement.map(|e| e.record),
            ghosting,
        };
        manifest.check().map_err(|e| wrong_input(e.to_string()))?;
        let (_, bytes) = encode_manifest(&manifest).map_err(|e| wrong_input(e.to_string()))?;
        Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
    }

    /// The tile reads, the reduced levels and their encodes run on every CPU slot it gets (it
    /// runs alone, after the fill).
    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![Resources::TASK_PARALLEL]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        declared_memory(params)
    }
}

/// The C10 package.
#[derive(Debug)]
pub struct OrthomosaicPackage;

pub static STAGE: OrthomosaicPackage = OrthomosaicPackage;

impl StagePackage for OrthomosaicPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    /// A colour task reads the largest photo ([`GridMemory`]; its scene not counted: the surface
    /// is not known before the plan) (pxc-82zw).
    fn least_memory(&self, _settings: &BTreeMap<String, String>, known: &KnownSizes) -> Option<u64> {
        let (w, h) = known.largest_photo?;
        Some(MEMORY_BASE + PHOTO_PER_PIXEL * u64::from(w) * u64::from(h))
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.plan(inputs);
        }
        let b = bind(inputs)?;
        // The exclusion, the top surface rule and the projection go to every task that casts
        // plan rays through the cameras, and only when set to other than the default, so that a
        // step that sets none keeps its task keys.
        let mut shared = excluded_params(inputs)?;
        for key in [TOP_SURFACE, PROJECTION, VIEW] {
            if let Some(v) = inputs.settings.get(key)
                && Some(v.as_str()) != INFO.param(key).map(|p| p.default)
            {
                shared.insert(key.to_string(), v.clone());
            }
        }
        // A frame set by hand turns the plan frame (pxc-gx1b): its rotation goes to the tasks.
        let hands = inputs.settings.get(MODEL_ORIENTATION_KEY).map(String::as_str);
        if let Some(rotation) = hand_param(inputs.store, &b.state, hands).map_err(invalid)? {
            shared.insert(HAND_FRAME_PARAM.to_string(), rotation);
        }
        let surface = SurfaceSize::of(inputs.store, &b.mesh)?;
        // The photos of the component, and the largest, which a window task reads one at a time.
        let excluded = ExcludedImages::of_settings(inputs.settings).map_err(invalid)?;
        let inventory = read_inventory(inputs.store, &b.inventory)?;
        let component = read_component(inputs.store, &b.component)?;
        let (photos, photo_pixels) = {
            let (cameras, _) = read_cameras(&inventory, &excluded, &component).map_err(invalid)?;
            let largest = cameras
                .iter()
                .map(|c| {
                    let (w, h) = parallaxcraft_camera::CameraModel::size(&c.model);
                    u64::from(w) * u64::from(h)
                })
                .max()
                .unwrap_or(0);
            (cameras.len(), largest)
        };
        let Some(planned) = inputs.tasks.iter().find(|t| t.name == "plan") else {
            let mut params = shared.clone();
            // The pieces of the parts, and their coded bytes.
            let memory = MEMORY_BASE + surface.with(2 * surface.encoded());
            params.insert(PARAM_MEMORY.to_string(), memory.to_string());
            params.insert(
                PIXEL_SIZE.to_string(),
                inputs.settings.get(PIXEL_SIZE).cloned().unwrap_or_else(|| "auto".into()),
            );
            for key in [LONG_SIDE, REGION] {
                if let Some(v) = inputs.settings.get(key) {
                    params.insert(key.to_string(), v.clone());
                }
            }
            let task = PlannedTask {
                name: "plan".into(),
                kind: &PLAN,
                items: vec![],
                item_specs: vec![],
                inputs: scene_inputs(&b),
                after: vec![],
                after_items: vec![],
                params,
            };
            // The blur of the photos' cells beside the plan, for the focus of the second round.
            let mut tasks = vec![task];
            tasks.extend(focus::blur_tasks(
                b.inventory,
                b.component,
                &excluded_params(inputs)?,
                (photos, photo_pixels),
            ));
            // And the colour fringes of their sensors, for the windows.
            tasks.extend(fringe::plan_tasks(
                (&inventory, &component),
                &excluded,
                [b.inventory, b.component],
                &excluded_params(inputs)?,
                photo_pixels,
            ));
            return Ok(Planned { tasks, complete: false });
        };
        let output = planned.output.ok_or_else(|| invalid("the plan task has no output"))?;
        let outcome: PlanOutcome = get_json(inputs.store, &output, PLAN_KIND)?;
        let PlanOutcome::Planned(plan) = outcome else {
            return Ok(Planned { tasks: vec![], complete: true });
        };
        let (nx, ny) = plan.grid.tiles(plan.tile_size);
        let seam = content_seams::settings_of(inputs.settings).map_err(invalid)?;
        let sources = if seam.is_some() { Sources::Seams } else { Sources::Two };
        let memory = GridMemory::of(&plan, surface, photo_pixels, sources);
        let parts = Parts::read(inputs.store, &plan.parts, ny, None).map_err(|e| invalid(e.to_string()))?;
        let mut geometry = scene_inputs(&b);
        geometry.push(output);
        let occupied = plan.occupied_tiles();
        let order = colour_order(&occupied, nx, ny, BLOCK_SIDE);
        let tiles: Vec<String> = order.iter().map(|&(tx, ty)| tile_name(tx, ty)).collect();
        // Photo-major colour (pxc-rlzv): the colour tasks choose each pixel's photo and samples
        // (the geometry pass) and ask each window for them; a window task decodes each of its
        // photos once and samples it for every colour task; a merge task per colour task puts
        // the colours in its tiles. The values do not depend on the split (dense §5.14a).
        let window_photos = WINDOW_PHOTOS.to_string();
        // The focus of the photos from the blur tasks' cells, which every scoring task reads after
        // the plan ([`focus`]).
        let blurs = (0..photos.div_ceil(WINDOW_PHOTOS as usize))
            .map(|w| {
                let name = focus::blur_name(w);
                inputs
                    .tasks
                    .iter()
                    .find(|t| t.name == name)
                    .and_then(|t| t.output)
                    .ok_or_else(|| invalid(format!("the blur task {name} has no output")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let fringes = inputs
            .tasks
            .iter()
            .find(|t| t.name == fringe::FIT_TASK)
            .and_then(|t| t.output)
            .ok_or_else(|| invalid("the fringe task has no output"))?;
        let mut tasks = vec![focus::focus_task(scene_inputs(&b), blurs, &shared, surface)];
        // Pyramid is the default.
        let blend_off = inputs.settings.get(BLEND).is_some_and(|v| v == BLEND_OFF);
        // The measured sharpness of the photos, which every scoring task reads after the focus (the
        // plan errors with the default seams only: the score of the others has no such term,
        // [`Loaded::scene`]), and the gains of their light, which the merges of the default seams
        // read for the blend ([`sharp`]).
        tasks.extend(sharp::plan_tasks(
            &plan,
            output,
            &geometry,
            &order,
            &shared,
            (photos, photo_pixels),
            &parts,
            seam.is_none(),
            seam.is_none() && !blend_off,
        ));
        // The blend off goes to the colour and merge tasks only when set.
        let blend_param = || blend_off.then(|| (BLEND.to_string(), BLEND_OFF.to_string()));
        // The seams moved by image content (FV-01): their settings go to the colour tasks (which
        // walk every valid source), to the seam tasks, which take the place of the merges, and to
        // the judges of the ghosting filter, whose cameras come in the same score order (its
        // height error is that of the seams, [`Loaded::scene`]).
        let seam_params: BTreeMap<String, String> =
            seam.as_ref().map(content_seams::params_of).unwrap_or_default();
        // The ghosting filter before the colour tasks (FV-08): each colour task reads the masks of
        // the judge of its tiles, and with the blend those of the judges about them.
        let ghosting = ghost::settings_of(inputs.settings).map_err(invalid)?;
        let judges = match &ghosting {
            Some(filter) => {
                let mut judge_params = shared.clone();
                judge_params.extend(seam_params.clone());
                let (more, judges) = ghost::plan_tasks(
                    &plan,
                    output,
                    &geometry,
                    &order,
                    &judge_params,
                    filter,
                    (photos, photo_pixels),
                    &parts,
                );
                tasks.extend(more);
                judges
            }
            None => Vec::new(),
        };
        let per_task = (BLOCK_SIDE * BLOCK_SIDE) as usize;
        for (k, (group, at)) in tiles.chunks(per_task).zip(order.chunks(per_task)).enumerate() {
            let mut params = shared.clone();
            params.extend(blend_param());
            params.extend(seam_params.clone());
            let sources = sources_of(&params);
            let ring = match sources {
                Sources::Two => {
                    let rects: Vec<_> =
                        at.iter().map(|&(tx, ty)| plan.grid.tile_rect(plan.tile_size, tx, ty)).collect();
                    parallaxcraft_raster::seams::ring_len(&plan.grid, &rects)
                }
                Sources::One | Sources::Seams => 0,
            };
            // The tiles about this task's whose selection its halo (the rim rule) and with the blend
            // its ring repeat.
            let reach = match sources {
                Sources::Two => {
                    parallaxcraft_raster::seams::ring_margin().max(parallaxcraft_raster::colour::rim_reach())
                }
                Sources::One | Sources::Seams => parallaxcraft_raster::colour::rim_reach(),
            };
            let radius = reach.div_ceil(plan.tile_size.max(1));
            let rects: Vec<_> =
                at.iter().map(|&(tx, ty)| plan.grid.tile_rect(plan.tile_size, tx, ty)).collect();
            let halo = parallaxcraft_raster::colour::halo_len(&plan.grid, &rects);
            let part = parts.size(at);
            params.insert(
                PARAM_MEMORY.to_string(),
                GridMemory::colour(part, group.len(), plan.tile_size, sources, ring, halo).to_string(),
            );
            params.insert(PARAM_GPU_MEMORY.to_string(), (DEVICE_QUERIES + part.on_device()).to_string());
            params.insert(PARAM_WINDOW_PHOTOS.to_string(), window_photos.clone());
            tasks.push(PlannedTask {
                name: format!("colour-{k}"),
                kind: &COLOUR,
                items: group.to_vec(),
                item_specs: vec![],
                inputs: geometry.clone(),
                after: std::iter::once(focus::FOCUS_TASK)
                    .chain(std::iter::once(sharp::SHARP_TASK))
                    .map(String::from)
                    .chain(ghost::judges_read(&judges, &order, per_task, k, radius))
                    .collect(),
                after_items: vec![],
                params,
            });
        }
        let colour: Vec<String> =
            tasks.iter().filter(|t| t.name.starts_with("colour-")).map(|t| t.name.clone()).collect();
        let windows: Vec<String> =
            (0..photos.div_ceil(WINDOW_PHOTOS as usize)).map(|w| format!("window-{w}")).collect();
        for (w, name) in windows.iter().enumerate() {
            let mut params = shared.clone();
            params.insert(PARAM_MEMORY.to_string(), memory.window.to_string());
            params.insert(PARAM_WINDOW_PHOTOS.to_string(), window_photos.clone());
            params.insert(PARAM_WINDOW.to_string(), w.to_string());
            tasks.push(PlannedTask {
                name: name.clone(),
                kind: &WINDOW,
                items: vec![],
                item_specs: vec![],
                inputs: vec![output, fringes],
                after: colour.clone(),
                after_items: vec![],
                params,
            });
        }
        let mut merges = Vec::new();
        if let Some(seam) = &seam {
            let mut params = seam_params.clone();
            params.extend(blend_param());
            let more = content_seams::plan_tasks(&plan, output, &order, seam, &params, &windows);
            merges.extend(more.iter().filter(|t| t.name.starts_with("merge-")).map(|t| t.name.clone()));
            tasks.extend(more);
        }
        for (k, group) in tiles.chunks((BLOCK_SIDE * BLOCK_SIDE) as usize).enumerate() {
            if seam.is_some() {
                break;
            }
            let name = format!("merge-{k}");
            let mut after = vec![format!("colour-{k}"), sharp::SHARP_TASK.to_string()];
            after.extend(windows.iter().cloned());
            tasks.push(PlannedTask {
                name: name.clone(),
                kind: &MERGE,
                items: vec![],
                item_specs: vec![],
                inputs: vec![output],
                after,
                after_items: vec![],
                params: BTreeMap::from_iter(
                    [
                        (
                            PARAM_MEMORY.to_string(),
                            (GridMemory::merge(group.len(), plan.tile_size)
                                + sharp::light_memory(group.len(), plan.tile_size))
                            .to_string(),
                        ),
                        (PARAM_TASK.to_string(), k.to_string()),
                    ]
                    .into_iter()
                    .chain(blend_param()),
                ),
            });
            merges.push(name);
        }
        // The blend after the merges (FV-01): the enhancement or the fill reads its tiles.
        let (tiles_from, blended) = match blend_off {
            true => ("merge", merges),
            false => {
                // The seams moved by image content keep their own: no ramp in their blend. With the
                // ghosting filter the colours past validity keep their weight (`blend`'s `cut`).
                let mut params = match seam {
                    Some(_) => BTreeMap::from([(SEAMS.to_string(), CONTENT.to_string())]),
                    None => BTreeMap::new(),
                };
                if ghosting.is_some() {
                    params.insert(GHOSTING_FILTER.to_string(), "on".to_string());
                }
                let (more, names) = blend::plan_tasks(&plan, output, &order, &params);
                tasks.extend(more);
                ("blend", names)
            }
        };
        // The colour enhancement between the merges or blends and the fill (FV-09): the fill
        // reads the applications' tiles.
        let fill_after = match enhance::settings_of(inputs.settings).map_err(invalid)? {
            Some(s) => {
                let (more, applies) = enhance::plan_tasks(&plan, output, &order, &s, tiles_from);
                tasks.extend(more);
                applies
            }
            None => blended,
        };
        let mut fill_params = shared;
        if let Some(mode) = inputs.settings.get(FILL).filter(|v| v.as_str() != FillMode::default().word()) {
            fill_params.insert(FILL.to_string(), mode.clone());
        }
        fill_params.insert(PARAM_MEMORY.to_string(), memory.fill.to_string());
        tasks.push(PlannedTask {
            name: "fill".into(),
            kind: &FILL_TASK,
            items: vec![],
            item_specs: vec![],
            inputs: geometry,
            after: fill_after,
            after_items: vec![],
            params: fill_params,
        });
        // With the filter the index reads the judges and the merges for its report (never the colour
        // tasks: their outputs are gone in a later run that only the index is new in).
        let mut index_after = vec!["fill".to_string()];
        let mut index_params = BTreeMap::new();
        if let Some((_, texts)) = &ghosting {
            index_after.extend(judges.iter().cloned());
            index_after.extend((0..judges.len()).map(|k| format!("merge-{k}")));
            index_params = ghost::index_params(judges.len(), texts);
        }
        index_params.insert(PARAM_MEMORY.to_string(), memory.index.to_string());
        tasks.push(PlannedTask {
            name: "index".into(),
            kind: &INDEX,
            items: vec![],
            item_specs: vec![],
            inputs: vec![output],
            after: index_after,
            after_items: vec![],
            params: index_params,
        });
        Ok(Planned { tasks, complete: true })
    }

    /// The level tiles ([`level_bytes`]), once the plan task has its grid; nothing before (the
    /// grid's pixel size can come from the automatic size, which the plan task finds).
    fn storage(&self, inputs: &StageInputs<'_>) -> Option<DeclaredStorage> {
        let output = inputs.tasks.iter().find(|t| t.name == "plan")?.output?;
        let PlanOutcome::Planned(plan) = get_json::<PlanOutcome>(inputs.store, &output, PLAN_KIND).ok()?
        else {
            return None;
        };
        let levels =
            parallaxcraft_raster::levels::reduced_levels(plan.grid.width, plan.grid.height, plan.tile_size);
        Some(DeclaredStorage {
            bytes: level_bytes(&plan),
            provisional: false,
            what: format!(
                "orthomosaic tiles of {} × {} pixels and {levels} reduced levels",
                plan.grid.width, plan.grid.height
            ),
            offer: None,
        })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        if reads_a_stub(inputs)? {
            return STUB.assemble(inputs, scope);
        }
        let b = bind(inputs)?;
        let output = |name: &str| {
            inputs
                .tasks
                .iter()
                .find(|t| t.name == name)
                .and_then(|t| t.output)
                .ok_or_else(|| invalid(format!("the {name} task has no output")))
        };
        let outcome: PlanOutcome = get_json(inputs.store, &output("plan")?, PLAN_KIND)?;
        if let Some(reason) = outcome.no_valid_solution() {
            return Ok(Assembled::NoValidSolution { reason });
        }
        let manifest_name = output("index")?;
        let bytes = inputs
            .store
            .get(&manifest_name, &READ_BUDGET)
            .map_err(|e| StageError::Unavailable(e.to_string()))?;
        let manifest = decode_manifest(&manifest_name, &bytes).map_err(|e| invalid(e.to_string()))?;
        if manifest.counts.observed == 0 {
            return Ok(Assembled::NoValidSolution {
                reason: format!(
                    "no_observed_pixel: none of the {} pixels has a valid sample",
                    manifest.grid.pixels()
                ),
            });
        }
        let mut payloads = vec![RoleHash { role: MANIFEST_ROLE.into(), hash: manifest_name }];
        for l in &manifest.levels {
            for t in &l.tiles {
                if let TileOutcome::Payload { hash } = t.outcome {
                    payloads.push(RoleHash { role: tile_role(l.level, t.tx, t.ty), hash });
                }
            }
        }
        let mut usable = BTreeMap::new();
        let c = &manifest.counts;
        usable.insert("observed_pixels".to_string(), c.observed.to_string());
        usable.insert("filled_pixels".to_string(), c.filled.to_string());
        usable.insert("empty_pixels".to_string(), c.empty.values().sum::<u64>().to_string());
        usable.insert("layered_pixels".to_string(), c.layered.to_string());
        usable.insert("width".to_string(), manifest.grid.width.to_string());
        usable.insert("height".to_string(), manifest.grid.height.to_string());
        usable.insert("pixel_size".to_string(), manifest.grid.pixel.to_string());
        let fringes = fringe::Fringes::read(inputs.store, &output(fringe::FIT_TASK)?)
            .map_err(|e| invalid(format!("{e:?}")))?
            .corrected();
        usable.insert("fringe_sensors".to_string(), fringes.len().to_string());
        if let Some(g) = &manifest.ghosting {
            usable.insert("ghosting_changed_pixels".to_string(), g.pixels.changed.to_string());
            usable.insert("ghosting_uncertain_pixels".to_string(), g.pixels.uncertain.to_string());
            usable.insert("ghosting_inconsistent_images".to_string(), g.inconsistent.len().to_string());
        }
        if let Some(e) = &manifest.enhancement {
            usable.insert("enhanced_pixels".to_string(), e.pixels.to_string());
            usable.insert("enhancement_gamut_pixels".to_string(), e.gamut_pixels.to_string());
            usable.insert("enhancement_gain_limited_pixels".to_string(), e.gain_limited_pixels.to_string());
        }
        if let Some(seam) = content_seams::settings_of(inputs.settings).map_err(invalid)? {
            let outputs: Vec<(String, ContentHash)> =
                inputs.tasks.iter().filter_map(|t| t.output.map(|o| (t.name.clone(), o))).collect();
            let report = content_seams::report(inputs.store, &seam, &outputs)
                .map_err(|e| invalid(format!("{e:?}")))?;
            usable.extend(report);
        }
        let excluded = ExcludedImages::of_settings(inputs.settings).map_err(invalid)?;
        if !excluded.is_empty() {
            let inventory = read_inventory(inputs.store, &b.inventory)?;
            let component = read_component(inputs.store, &b.component)?;
            let left_out = component
                .images
                .iter()
                .filter_map(|id| inventory.image(*id))
                .filter(|r| r.eligible && excluded.contains(&r.label))
                .count();
            if left_out > 0 {
                usable.insert("excluded_images".to_string(), left_out.to_string());
            }
        }
        let mut limits: Vec<Limit> = b.surface_content.limits.clone();
        limits.push(Limit {
            code: "scale_not_known".into(),
            detail: "the grid is in model units, not metres".into(),
        });
        if !fringes.is_empty() {
            limits.push(Limit {
                code: "colour_fringes_corrected".into(),
                detail: format!(
                    "the colour fringes of the lens were taken out of the photos of {}",
                    fringes.join("; ")
                ),
            });
        }
        if manifest.enhancement.is_some() {
            limits.push(Limit {
                code: "colour_enhanced".into(),
                detail:
                    "the colours were enhanced (colour_enhancement on): the raster is no source of colour \
                         measurements"
                        .into(),
            });
        }
        let tiles = manifest.levels[0].tiles.len() as u64;
        let mut content = ProductContent {
            product: parallaxcraft_raster::product::PRODUCT.into(),
            product_version: parallaxcraft_raster::product::PRODUCT_VERSION,
            payloads,
            inputs: inputs.reads.iter().map(|(r, h)| RoleHash { role: r.clone(), hash: *h }).collect(),
            frame: Some(b.state.frame_ref()),
            defines: vec![],
            solution_status: b.surface_content.solution_status,
            usable,
            items: ItemTally { planned: tiles, with_result: tiles, missing: BTreeMap::new() },
            limits,
        };
        content.normalise();
        let (_, bytes) = content.encode().map_err(|e| invalid(e.to_string()))?;
        let header = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        Ok(Assembled::Product { header, content: Box::new(content) })
    }
}

/// A bounded reader of a published orthomosaic: the grid in the internal frame of the product's
/// component, and rows or regions of a level read tile by tile (never the whole raster).
#[derive(Debug)]
pub struct Reader<'a> {
    store: &'a dyn ArtifactStore,
    pub content: ProductContent,
    pub manifest: Manifest,
}

/// A block of rows of a level: 8-bit sRGB, and the state of each pixel (0 empty, 1 filled,
/// 2 observed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowBlock {
    pub width: u32,
    pub rows: u32,
    pub rgb: Vec<u8>,
    pub state: Vec<u8>,
    /// The image id of the photo that coloured each observed pixel
    /// (`parallaxcraft_raster::grid::NO_SOURCE` for none).
    pub source: Vec<u32>,
}

/// Opens a published orthomosaic by its product header.
pub fn open<'a>(store: &'a dyn ArtifactStore, header: &ContentHash) -> Result<Reader<'a>, StageError> {
    let bytes = store.get(header, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let content = ProductContent::decode(header, &bytes).map_err(|e| invalid(e.to_string()))?;
    if content.product != parallaxcraft_raster::product::PRODUCT {
        return Err(invalid(format!("{header} is a {}, not an orthomosaic", content.product)));
    }
    let name = content
        .payloads
        .iter()
        .find(|p| p.role == MANIFEST_ROLE)
        .map(|p| p.hash)
        .ok_or_else(|| invalid("the orthomosaic has no manifest"))?;
    let bytes = store.get(&name, &READ_BUDGET).map_err(|e| StageError::Unavailable(e.to_string()))?;
    let manifest = decode_manifest(&name, &bytes).map_err(|e| invalid(e.to_string()))?;
    Ok(Reader { store, content, manifest })
}

impl Reader<'_> {
    /// Reads a rectangle (x0, y0, w, h) of a level, tile by tile.
    pub fn read_region(
        &self,
        level: u32,
        rect: parallaxcraft_raster::grid::Rect,
    ) -> Result<Pixels, StageError> {
        let l =
            self.manifest.levels.get(level as usize).ok_or_else(|| invalid(format!("no level {level}")))?;
        if rect.w == 0 || rect.h == 0 || rect.x0 + rect.w > l.width || rect.y0 + rect.h > l.height {
            return Err(invalid("the region is not inside the level"));
        }
        let t = self.manifest.tile_size;
        let nx = l.width.div_ceil(t);
        let mut out = Pixels::empty(rect.w, rect.h, Reason::None);
        for ty in rect.y0 / t..=(rect.y0 + rect.h - 1) / t {
            for tx in rect.x0 / t..=(rect.x0 + rect.w - 1) / t {
                let entry =
                    l.tiles.get((ty * nx + tx) as usize).ok_or_else(|| invalid("a tile is missing"))?;
                let (tw, th) = (t.min(l.width - tx * t), t.min(l.height - ty * t));
                let px = match entry.outcome {
                    TileOutcome::Empty { reason } => Pixels::empty(tw, th, reason),
                    TileOutcome::Payload { hash } => {
                        let bytes = self
                            .store
                            .get(&hash, &READ_BUDGET)
                            .map_err(|e| StageError::Unavailable(e.to_string()))?;
                        decode_tile(&hash, &bytes).map_err(|e| invalid(e.to_string()))?.1
                    }
                };
                // The overlap of the tile and the region.
                let (ax, ay) = ((tx * t).max(rect.x0), (ty * t).max(rect.y0));
                let (bx, by) = ((tx * t + tw).min(rect.x0 + rect.w), (ty * t + th).min(rect.y0 + rect.h));
                let part = px.crop(&parallaxcraft_raster::grid::Rect {
                    x0: ax - tx * t,
                    y0: ay - ty * t,
                    w: bx - ax,
                    h: by - ay,
                });
                out.blit(ax - rect.x0, ay - rect.y0, &part);
            }
        }
        Ok(out)
    }

    /// Reads `rows` full rows of the full raster from row `y0`.
    pub fn read_rows(&self, y0: u32, rows: u32) -> Result<RowBlock, StageError> {
        let w = self.manifest.grid.width;
        let px = self.read_region(0, parallaxcraft_raster::grid::Rect { x0: 0, y0, w, h: rows })?;
        Ok(RowBlock { width: w, rows, rgb: px.rgb, state: px.state, source: px.source })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window reads the requests of a colour task piece by piece: together the pieces are the
    /// pixels and samples the task asked, in its order and photo by photo (a lost or moved one
    /// colours other pixels), and each piece's part holds every photo pixel under its samples.
    #[test]
    fn requests_in_pieces_are_the_requests() {
        let tmp = tempfile::tempdir().unwrap();
        let root = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let store = parallaxcraft_store::LocalFolder::open(root).unwrap();
        let scope = TempScope::new("test", "requests").unwrap();
        let size = (640, 480);
        // The first photo's pixels fill one piece and start a second; the second's are a few.
        let asked: Vec<Asked> = [(7, PIECE_PIXELS + 3), (9, 5)]
            .into_iter()
            .map(|(image, n)| {
                let counts: Vec<u8> = (0..n).map(|i| 1 + (i % 3) as u8).collect();
                let k: u32 = counts.iter().map(|&c| u32::from(c)).sum();
                let samples = (0..k).map(|i| {
                    Vector2::new(f64::from(i % 631) + 0.25, f64::from(i * 7 % 467) + image as f64 / 16.0)
                });
                let request = Request { counts, samples: samples.collect() };
                Asked { image, photo: ContentHash::from_bytes([image as u8; 32]), size, request }
            })
            .collect();
        let (name, bytes) = encode_requests(&asked).unwrap();
        store.put(&scope, &bytes, NameRule::Container).unwrap();

        let pieces = read_request_index(&store, &name).unwrap();
        let of: Vec<(u64, u32)> = pieces.iter().map(|p| (p.image, p.pixels)).collect();
        assert_eq!(of, [(7, PIECE_PIXELS), (7, 3), (9, 5)]);
        let mut read = store.open_container(&name, &READ_BUDGET).unwrap();
        let mut got = [Request::default(), Request::default()];
        for (k, p) in (0u32..).zip(&pieces) {
            let request = read_request(read.as_mut(), &name, k, p.pixels).unwrap();
            assert_eq!((p.size, Some(p.part)), (size, request.part(size)));
            got[usize::from(p.image == 9)].append(&request);
        }
        for (a, got) in asked.iter().zip(got) {
            assert!(got.counts == a.request.counts && got.samples == a.request.samples);
        }
    }

    /// The colour tasks own every occupied tile once (a lost tile is a hole in the raster, a
    /// doubled one two outcomes), block by block, also on a grid that is no multiple of the block.
    #[test]
    fn colour_order_takes_each_occupied_tile_once_in_blocks() {
        let (nx, ny) = (11u32, 7u32);
        let occupied: Vec<bool> = (0..nx * ny).map(|k| k % 5 != 3).collect();
        let order = colour_order(&occupied, nx, ny, 4);
        let mut seen = vec![0u32; occupied.len()];
        for &(tx, ty) in &order {
            seen[(ty * nx + tx) as usize] += 1;
        }
        let expected: Vec<u32> = occupied.iter().map(|&o| u32::from(o)).collect();
        assert_eq!(seen, expected);
        // Blocks in row order: the block of each tile never goes back.
        let blocks: Vec<(u32, u32)> = order.iter().map(|&(tx, ty)| (ty / 4, tx / 4)).collect();
        assert!(blocks.windows(2).all(|w| w[0] <= w[1]), "{blocks:?}");
    }
}
