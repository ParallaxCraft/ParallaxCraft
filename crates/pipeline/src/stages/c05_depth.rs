//! C5 depth maps (MVP-C5; plans/fv/dense.md §5.10 "MVP depth method" and rows "Neighbour views",
//! "Depth range", "Depth and normal per pixel", "Matching cost", "Filter", "Storage"; §5.11
//! "Footprint summary"; the stage contracts at the start of dense §5). The method is in
//! `parallaxcraft-mvs` (layer 2); this module has the task contracts, the reads, and the product.
//!
//! # Task kinds
//!
//! | Kind | Split | Failure | Input | Output |
//! | --- | --- | --- | --- | --- |
//! | `c05.plan` | one CPU task | required | the image list, the model frame state, the payload of its component; for an orientation that converged on a kept base, its base orientations | the frozen stage plan ([`StagePlan`]) and the view plan of each view ([`StagePlan::of_view`]), or the reason there is none |
//! | `c05.pass_a` | one task per planned view (the sweep), a batch with the view as its item | the item's error `image_undecodable` | the view plan of each item; the pinned photos of the image and of its planned neighbours | the item manifest: the pass A map (`pxc.depth.estimate`) of each item |
//! | `c05.propagate` | in place of `c05.pass_a` with `method = propagation`; on a node with a GPU a group of views that share their neighbours (`a-g<k>`, module `groups`), else one task per view | the same | the same, for each view of the group | the same |
//! | `c05.pass_b` | one task per planned view, only in variant A+B (`variant = a_b`) | skippable: `image_undecodable`, `no_estimate` | its view plan; the pinned photos as pass A; the committed pass A maps of the view and of every view of its neighbours | the pass B map (`pxc.depth.estimate`) |
//! | `c05.filter` | one task per planned view | skippable: `no_estimate` | its view plan; the committed maps of its variant (pass A, or pass B in variant A+B) of the view and of every view of its neighbours | the depth map (`pxc.depth.map`) |
//!
//! Two planning rounds: the plan task, then the pass A tasks and a filter task for each planned
//! view. Each view is an item of a pass A task with its own key (its view plan and the view), so
//! a map is reused whatever group computed it (plans/fv/jobs.md §4.3 "Item keys inside batches",
//! §4.4 "Depth tasks are groups"). The view plan is the stage plan cut to what the view's tasks
//! read: its own camera and calibration, its neighbours' cameras, its neighbour list and depth
//! range, the frame, the work volume and the settings (pxc-eegv). Its pass A item, pass B task and
//! filter task bind it in place of the stage plan, so a new orientation that keeps a camera and
//! all it reads bit for bit (C3 `base` = `keep`, which keeps the frame pair too) keeps their keys:
//! the filtered map is a cache hit (plans/fv/platform.md §5.16 "New images added"). A filter also
//! reads its neighbours' pass A maps, so it runs again when a neighbour reads a changed camera.
//! Such a continued orientation also triangulates base-only tracks again, so the shared counts
//! and sparse depths of a base view move a little: its plan task reads the base orientations too
//! and gives a kept view that no added or changed camera enters the plan its base gave it
//! ([`parallaxcraft_mvs::plan::keep_base`], pxc-gdkq). A photo that fits one perspective view has one view, and its
//! tasks and items are named by the
//! image as in the MVP (`<image>`, the same keys); a fisheye or very wide photo has virtual views
//! (M4-01, dense §5.10 "Virtual views"), each with its tasks `<image>/<view>`. The item stays the
//! physical image with all its views: a view whose task fails or is skipped makes the image's
//! item missing (an execution failure, never a smaller image). A filter task reads the pass A
//! items of its view and of every view of every planned neighbour (variant A): it starts when all
//! of them have their end, so it always reads final maps, in any order of commit. In variant A+B
//! (dense §5.10 paragraph "Pass dependencies") a pass B task of each view waits in the same way
//! for the pass A items of its view and its neighbours, and the filter reads the pass B maps; a
//! pass B task with no pass A map of its own view is skipped (`no_estimate`), and a neighbour
//! with none is absent from its geometric term. Variant A makes no pass B task. The pass A and
//! pass B maps are estimation layers ([`KeepRule::UntilConsumersEnd`], plans/fv/jobs.md §4.5
//! "Lifetime and clean-up"): only the pass B and filter tasks that bind them read them, the
//! product and its checks read the filtered maps alone, so the host releases each one during the
//! stage once its readers have ended. A neighbour's
//! vote is one per physical image, from the view that owns the place. A neighbour with no committed map (a skipped task) is absent: it gives
//! no evidence and is never replaced. A neighbour photo that cannot be decoded is absent in pass
//! A; the reference photo that cannot be decoded gives its view's item the error
//! `image_undecodable`.
//!
//! References (plans/fv/platform.md §3.4): the stage plan needs the valid-pixel artifact of each
//! masked source and names the frame's payload for provenance.
//!
//! # Reads
//!
//! - `c01`, the image list: the pinned bytes, the source, the stored size, and the sensor of each
//!   image. Only eligible images are used.
//! - `c03`, the orientation: the payload of the component of the model frame (layout in
//!   [`super::c04_model_frame`], read by [`read_scene`] alone).
//! - `c04`, the model frame state: the component and its work volume. It must name the bound
//!   orientation (dense §5.14a); else the stage ends with `no_valid_solution`.
//!
//! # Step parameters
//!
//! `size` (`full`, `1/2`, `1/4`, `1/8`, `1/16` of the photo side; default `1/2`), `filter` (the
//! strength of small-region removal: `off`, `keep_detail`, `balanced`, `remove_more`; default
//! `keep_detail`; the island sizes are in [`FilterStrength::island_size`]), `neighbours` (the
//! neighbour count k, 1 to 16; default 16) and `method` (pass A by `sweep`, the default, or by
//! `propagation`; [`DepthMethod`]; in the plan task's parameters only for the propagation, so a
//! sweep keeps its keys, and it picks the kind of the pass A tasks), `variant` (`a`, the default:
//! pass A, then the filter; `a_b`: pass A, pass B, then the filter, [`parallaxcraft_mvs::pass_b`];
//! A+B needs the propagation): declared once in
//! [`crate::info::C05`], which the
//! workflow model checks a pipeline file's `params` table against and this module reads its
//! defaults from. Every other value of the method is a versioned constant of
//! `parallaxcraft-mvs` ([`parallaxcraft_mvs::DepthParams`]), written in each map header.
//!
//! A pass A task asks for [`PASS_A_THREADS`] CPU slots (fewer on a smaller node), loads its
//! views in parallel on them and runs its rows in parallel. Every pixel is computed alone, so the
//! map has the same bytes on any thread count (jobs §4.7: no change of profile). With one task per
//! image the stage keeps the parallelism of the images, and the last maps of the stage no longer
//! run on one core each.
//!
//! # On the GPU
//!
//! Pass A of both methods and the filter's evidence have GPU variants (`mvs.sweep`,
//! `mvs.propagate`, `mvs.filter`: [`parallaxcraft_mvs::gpu`], plans/speed.md §S4 "C5 depth
//! maps"). When the run's `gpu` setting allows it and the node's self-test passed them, the
//! planner runs a task's GPU variant first; out of memory or work past the baseline limits moves
//! it to the CPU variant at the same size. The maps keep the header of their method's CPU kernel
//! (the method is the same); the task keys differ by the execution profile.
//!
//! The propagation's pass A has a second variant of each profile with the finest level in bands
//! (pxc-mg9v; dense §5.10 row "Tiles", [`parallaxcraft_mvs::propagate::Tiles`]): the same maps
//! with less host and device memory ([`BANDS_SAVE_PER_PIXEL`], [`GPU_PASS_A_BANDS_PER_PIXEL`]),
//! never fewer views or a lower size (row M4-10), at the cost of the borders' rows: the finest
//! level computes 6 × 109 rows more (a third more on a map of 2000 rows, 15 % on 4284). The order
//! is GPU whole, GPU in bands, CPU whole, CPU in bands: a node whose budget does not hold a
//! variant takes the next that it holds, and a task that runs out of memory moves to the next.
//!
//! Pass B has the same four variants ([`PassBTask`], [`gpu_pass_b_bands_memory`]): its one level
//! whole or in bands as wide as its passes reach, the same maps. Either way it holds its
//! neighbours' maps resolved, not decoded ([`parallaxcraft_mvs::pass_b::resolve`]), and on the
//! GPU it writes their maps and its images to the device a round at a time as it reads them, so
//! the host holds the states of the map and its own pass A map.
//!
//! The filter has a second variant of each profile in the same way ([`filter_by_image`],
//! pxc-mg9v): the same map with the neighbour images read one at a time, two of them in memory at
//! most, in place of the maps of every neighbour ([`filter_by_image_memory`] against
//! [`filter_memory`]); on the GPU one neighbour image at a time on the device too, whose memory
//! does not grow with the count of neighbours
//! ([`parallaxcraft_mvs::gpu::vote::gpu_memory_by_image`]) and whose pixel buffers bind one level
//! at a time, so it takes maps of up to about 33 MP where the GPU vote with every map stops at
//! about 25 MP. Its order is GPU with every map, GPU by image, CPU with every map, CPU by image.
//!
//! # The product
//!
//! `depth_maps`, version 1, in the frame of the component. Payloads: `plan` (the stage plan),
//! `items` (the item manifest: the outcome of each planned image, with its absent neighbours and
//! the reason of an empty map; for an image with virtual views also its view ids and the
//! coverage of its valid region: the sampled share of the region with a view, the samples lost
//! to the support), and `map:<image id>` (one filtered map per image with a filter result, valid
//! empty maps included), or `map:<image id>/<view id>` per view of an image with virtual views. Usable content: `maps` (maps with depth) and
//! `valid_samples`. With no supported pixel in the component, the stage ends with
//! `no_valid_solution` (`no_depth`). A planned image with no map makes the product `partial`
//! (dense §5: reduced input), with the count by reason in the item tally.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::depth::{
    Absent, DepthError, DepthEstimate, DepthHeader, DepthView, MapChunks, MapOutcome, PhysicalCamera,
    PhysicalImage, VolumeBox,
};
use parallaxcraft_artifact::orientation::{COMPONENT_KIND, Component};
use parallaxcraft_artifact::product::{ItemTally, Limit, ProductContent, RoleHash};
use parallaxcraft_mvs::gpu::propagate::PackedView;
use parallaxcraft_mvs::plan::{DepthPlan, Scene, SceneCamera, ScenePoint};
use parallaxcraft_mvs::view::{Coverage, GreyView, is_photo_view};
use parallaxcraft_mvs::{DepthMethod, DepthParams, DepthSize, FilterStrength, Propagation};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, StoreError, TempScope};
use parallaxcraft_types::{
    ContentHash, DeclaredStorage, EXCLUDED_IMAGES_KEY, ExcludedImages, ImageId, ItemResult, ItemSpec,
    KeepRule, Resources, SolutionStatus,
};
use serde::{Deserialize, Serialize};

use super::c01_ingest::{
    DECODE_LIMITS, Inventory, MAX_FILE_BYTES, REGION_KIND, UsableRegion, read_inventory,
};
use super::c04_model_frame::{
    ModelFrameState, OrientedComponent, base_chain, component_payloads, oriented_of, read_component,
    read_state,
};
use super::depth_storage::{DepthStorage, DepthVariant, provisional_view_pixels};
use crate::info::C05 as INFO;
use crate::photo::{PhotoError, packed_view};
use crate::stage::{
    Assembled, KnownSizes, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage,
    get_json, put_items, put_json,
};
use crate::task::{GpuLease, GpuVariant, KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};

mod groups;

/// The most views of a pass A group (plans/fv/jobs.md §4.4): the forecast counts the tasks by it.
pub use groups::MOST_VIEWS as GROUP_MOST_VIEWS;

/// The step parameter of the depth size.
pub const PARAM_SIZE: &str = "size";
/// The step parameter of the filter strength.
pub const PARAM_FILTER: &str = "filter";
/// The step parameter of the neighbour count k.
pub const PARAM_NEIGHBOURS: &str = "neighbours";
/// The step parameter of the depth method of pass A.
pub const PARAM_METHOD: &str = "method";
/// The step parameter of the propagation's pass multiplier.
pub const PARAM_PASSES: &str = "passes";
/// The step parameter of the estimation variant: `a` or `a_b`.
pub const PARAM_VARIANT: &str = "variant";
/// The step parameter of the masks: `on`, the imported masks (and image circles) of the image
/// list act in depth; `off`, they do not.
pub const PARAM_MASKS: &str = "masks";
/// The task parameter of the most pixels of a view at the map size in the plan: what sizes the
/// GPU memory a pass A or filter task reserves (a 24 MP photo needs twice a 12 MP one's,
/// pxc-bojt). Not a step parameter.
pub const PARAM_MAP_PIXELS: &str = "map_pixels";
/// The task parameter of a filter task's planned neighbours: the layers of the vote's textures, so
/// what its GPU memory holds besides the map size (pxc-ztk5). Not a step parameter.
pub const PARAM_PLANNED: &str = "planned";
/// The version of the `depth_maps` product.
pub const PRODUCT_VERSION: u32 = 1;

const PLAN_KIND: &str = "c05.plan";
const ITEMS_KIND: &str = "c05.items";
/// The version of the plan, pass A and items tasks, so a cached result of an old rule is never
/// reused: 2 since the overlap fill-in of the neighbour choice runs only for a view with no
/// tie-point neighbour (pxc-nihn); 3 since the plan holds the propagation's iterations at the
/// chosen size (`fine_iterations`, pxc-s2ag); 4 since the propagation's level schedule, cost and
/// checks and the neighbour order by shared tie points (pxc-07qz); 5 since it reads the images at
/// the map size (pxc-zzy4); 6 since a pass A map also holds the propagation's levels at 1/2 and
/// 1/4 of the map with their inliers (pxc-07qz); 7 since the propagation ranks its offered
/// planes by the joint view selection (pxc-mod5); 8 since it reads them at twice the map size
/// again (pxc-lpem); 9 since its checks keep a normal within 32° of its surroundings, not 60°
/// (pxc-l191); 10 since a pass A map stores its valid samples only and the GPU reads the images
/// in 16 bits a texel (pxc-1scd); 11 since a pass A task is a group of views whose output is
/// its item manifest (pxc-diy0); 12 since its maps are stored coded (LZ4 after the record filter,
/// pxc-0j5a); 13 since the plan writes a view plan for each view, which its pass A item, pass B
/// and filter tasks bind in place of the stage plan (pxc-eegv); 14 since the propagation searches
/// past the work volume and stores the depths inside it (pxc-sxa3); 15 since a neighbour with
/// virtual views is read through one stereographic view of the photo's own sampling (pxc-irnb).
const KIND_VERSION: u32 = 15;
/// The version of the plan task: [`KIND_VERSION`] until 14; 15 since a fisheye's virtual views
/// follow the lens's sampling at the chosen size within `view::VIEW_SAMPLING_BOUND` both ways
/// (pxc-wybh). A one-view photo's plan is the same, so its pass A, pass B and filter tasks, which
/// bind its view plans, keep their keys.
const PLAN_KIND_VERSION: u32 = 15;
/// The version of the filter task: 2 since its maps are stored in pixel tiles (schema version 2
/// of `pxc.depth.map`, pxc-tl9), so a cached map of the old form is never reused; 3 since the sum
/// vote over the stored levels (pxc-i7nj); 4 since the vote's tolerance is 1.8 sample radii, not 2
/// (pxc-ipci); 5 since its maps store their valid samples only (schema version 3, pxc-1scd); 6 since
/// a kept pixel takes the mean of its depth and its supporting neighbours' (pxc-pl30); 7 since the
/// vote judges a pixel at the mean depth of its neighbours within a wider tolerance (pxc-561t); 8
/// since its maps are stored coded (LZ4 after the record filter, pxc-0j5a); 9 since a map stores
/// its depths as 24-bit floats and its normals at 8 bits a component (schema version 4, pxc-dwxs);
/// 10 since a map's tiles store their depths and confidences as residuals to a prediction (schema
/// version 5, pxc-rdh1); 11 since a map stores the normals of its chosen size alone, at 5 bits a
/// component (schema version 6, pxc-x90n); 12 since a map stores the confidences of its chosen
/// size alone (schema version 7, pxc-bg01); 13 since the footprint summary of a virtual view counts
/// the photo's pixels, not the view's (pxc-irnb).
const FILTER_KIND_VERSION: u32 = 13;

/// The run report's counters of C5 (beside the results, never in them; summed over the maps):
/// the pixels of the views with image data, those with an accepted hypothesis, those with a
/// fitted normal, and the valid pass A samples.
pub const STAT_PASS_A_IN_VIEW: &str = "depth.pass_a.in_view";
pub const STAT_PASS_A_ACCEPTED: &str = "depth.pass_a.accepted";
pub const STAT_PASS_A_WITH_NORMAL: &str = "depth.pass_a.with_normal";
pub const STAT_PASS_A_VALID: &str = "depth.pass_a.valid";
/// The propagation's checks of the finest level: the pixels in view each one removed, by reason
/// (`depth.pass_a.check.<reason>`, the words of `parallaxcraft_mvs::checks::REASONS`).
pub const STAT_PASS_A_CHECK: &str = "depth.pass_a.check";
/// The propagation: the pixels its checks kept whose depth lies outside the work volume, so the
/// map stores none there (`parallaxcraft_mvs::propagate`, the search interval).
pub const STAT_PASS_A_OUTSIDE: &str = "depth.pass_a.outside";
/// The coverage of the groups of pass A on the GPU ([`PassATask::group_on_gpu`]; plans/fv/jobs.md
/// §4.4 "Depth tasks are groups"): the planned neighbours of their views, those that are views of
/// the same group, the images the views read (references and neighbours present), and the images
/// the groups loaded for them (each read once while it stays in its slot).
pub const STAT_GROUP_NEIGHBOURS: &str = "depth.pass_a.group.neighbours";
pub const STAT_GROUP_NEIGHBOURS_IN_GROUP: &str = "depth.pass_a.group.neighbours_in_group";
pub const STAT_GROUP_IMAGES_READ: &str = "depth.pass_a.group.images_read";
pub const STAT_GROUP_IMAGES_LOADED: &str = "depth.pass_a.group.images_loaded";
/// Pass B's counters (variant A+B): its valid samples, and the pixels in view that each check
/// removed (`depth.pass_b.check.<reason>`).
pub const STAT_PASS_B_VALID: &str = "depth.pass_b.valid";
pub const STAT_PASS_B_CHECK: &str = "depth.pass_b.check";
/// The filter's counters: the samples that passed the vote, those removed as small islands, and
/// those kept.
pub const STAT_FILTER_VOTED: &str = "depth.filter.voted";
pub const STAT_FILTER_ISLANDS: &str = "depth.filter.islands";
pub const STAT_FILTER_KEPT: &str = "depth.filter.kept";
/// The CPU slots a pass A task asks for: its rows run in parallel. Not every slot: a task first
/// loads its photos one after the other, and the stage has one task per image to fill the rest.
pub const PASS_A_THREADS: u32 = 8;
/// The CPU slots a filter task asks for. Half of [`PASS_A_THREADS`]: a third of its time it
/// reads, encodes and stores its maps on few threads, and the filters of the last pass A maps
/// all become ready at once, so more tasks fill a node better than more threads a task (pxc-1scd).
const FILTER_THREADS: u32 = 4;

/// One planned image, by its pinned bytes. A task finds the bytes by their hash through the
/// job's image list ([`crate::photo::locate`]): no plan holds a source location (D14.11), so a
/// relink to the same bytes keeps the plan and every depth key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedSource {
    pub image: PhysicalImage,
    /// The valid pixels that act in depth (C1's valid-pixel artifact of the image's imported
    /// mask; the setting `masks`): its masked pixels get no depth and give no support. Written
    /// only with one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<ContentHash>,
}

impl PlannedSource {
    pub fn new(image: PhysicalImage) -> Self {
        Self { image, mask: None }
    }
}

/// The frozen stage plan: the plan of the method, the sources, and the settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagePlan {
    pub plan: DepthPlan,
    /// One per planned image, in the order of `plan.views`.
    pub sources: Vec<PlannedSource>,
    pub size: DepthSize,
    pub filter: FilterStrength,
    /// The neighbour count k.
    pub neighbours: usize,
    /// The images of the component that the user excluded: left out with their observations.
    /// Written only when there are some, so a plan with none keeps its bytes.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub excluded: u64,
    /// The depth method of pass A. Written only for the propagation, so a sweep's plan keeps its
    /// bytes.
    #[serde(default, skip_serializing_if = "Method::is_sweep")]
    pub method: Method,
    /// The propagation's pass multiplier. Written only when not 1, so a plan of the default
    /// keeps its bytes.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub passes: u32,
    /// The estimation variant. Written only for A+B, so a plan of variant A keeps its bytes.
    #[serde(default, skip_serializing_if = "DepthVariant::is_a")]
    pub variant: DepthVariant,
    /// The view plan of each view, in the order of `plan.views` ([`StagePlan::of_view`]): the
    /// input of that view's pass A item, pass B task and filter task. Empty in a view plan.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub view_plans: Vec<ContentHash>,
    /// The views that keep the plan of their base orientation (an orientation continued under
    /// C3 `base` = `keep`; [`parallaxcraft_mvs::plan::keep_base`]). Written only when there are
    /// some, so the plan of any other orientation keeps its bytes. Zero in a view plan.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub base_plans: u64,
}

/// The depth method of pass A (the setting `method`): the method's values are the start values
/// of [`DepthMethod`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    #[default]
    Sweep,
    Propagation,
}

impl Method {
    fn is_sweep(&self) -> bool {
        *self == Method::Sweep
    }

    /// The setting word.
    pub fn text(self) -> &'static str {
        match self {
            Method::Sweep => "sweep",
            Method::Propagation => "propagation",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match DepthMethod::parse(text)? {
            DepthMethod::Sweep => Some(Method::Sweep),
            DepthMethod::Propagation(_) => Some(Method::Propagation),
        }
    }

    fn depth_method(self) -> DepthMethod {
        match self {
            Method::Sweep => DepthMethod::Sweep,
            Method::Propagation => DepthMethod::Propagation(Propagation::default()),
        }
    }
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

fn one() -> u32 {
    1
}

fn is_one(n: &u32) -> bool {
    *n == 1
}

impl StagePlan {
    fn params(&self) -> DepthParams {
        Settings {
            size: self.size,
            filter: self.filter,
            neighbours: self.neighbours,
            method: self.method,
            passes: self.passes,
            variant: self.variant,
            // The masks are in the sources: no value of the method.
            masks: false,
        }
        .params()
    }

    fn source(&self, image: ImageId) -> Option<&PlannedSource> {
        self.sources.iter().find(|s| s.image.image == image)
    }

    /// The images that the tasks of view `view` of `image` read: the image and its planned
    /// neighbours.
    fn read_by(&self, image: ImageId, view: u32) -> Option<BTreeSet<ImageId>> {
        let vp = self.plan.view_plan(image, view)?;
        Some(std::iter::once(image).chain(vp.neighbours.iter().map(|n| n.image)).collect())
    }

    /// The view plan of view `view` of `image` (plans/fv/jobs.md §4.3 "Item keys inside
    /// batches", pxc-eegv): this plan cut to what that view's pass A, pass B and filter read, so
    /// their keys name what their method reads and not the whole orientation. It holds the
    /// view's plan whole; the other views of its image and every view of each planned
    /// neighbour with their image, camera and view only (a neighbour's own neighbours and range
    /// are not read); their sources; and the frame, the work volume, the size and the settings.
    /// The tasks compute on it what they compute on the stage plan: an image whose pose,
    /// calibration, neighbours and range stay keeps its view plan, and one near an added or
    /// moved camera gets another. None for a view that is not planned.
    pub fn of_view(&self, image: ImageId, view: u32) -> Option<StagePlan> {
        let read = self.read_by(image, view)?;
        let views = self
            .plan
            .views
            .iter()
            .filter(|v| read.contains(&v.image.image))
            .map(|v| {
                if v.image.image == image && v.view.view == view {
                    v.clone()
                } else {
                    parallaxcraft_mvs::plan::ViewPlan {
                        image: v.image,
                        camera: v.camera,
                        view: v.view,
                        neighbours: vec![],
                        chosen_by: vec![],
                        proposal: None,
                        proposal_source: String::new(),
                        coverage: None,
                    }
                }
            })
            .collect();
        Some(StagePlan {
            plan: DepthPlan {
                frame: self.plan.frame,
                volume: self.plan.volume,
                size_level: self.plan.size_level,
                views,
            },
            sources: self.sources.iter().filter(|s| read.contains(&s.image.image)).cloned().collect(),
            size: self.size,
            filter: self.filter,
            neighbours: self.neighbours,
            excluded: self.excluded,
            method: self.method,
            passes: self.passes,
            variant: self.variant,
            view_plans: vec![],
            base_plans: 0,
        })
    }

    /// The most map pixels of a view that the tasks of view `view` of `image` read (their
    /// memory, [`PARAM_MAP_PIXELS`]): of its own image's views and its neighbours'.
    fn pixels_read_by(&self, image: ImageId, view: u32) -> u64 {
        let read = self.read_by(image, view).unwrap_or_default();
        self.plan
            .views
            .iter()
            .filter(|v| read.contains(&v.image.image))
            .map(|v| self.pixels_of(v))
            .max()
            .unwrap_or(0)
    }

    /// The most map pixels of a view of `v`'s image that a task reads: the view's own; of an image
    /// with virtual views, those of its photo at the chosen size, which the view it is matched
    /// through may have ([`parallaxcraft_mvs::view::neighbour_view`]).
    fn pixels_of(&self, v: &parallaxcraft_mvs::plan::ViewPlan) -> u64 {
        let own = v.view.pixels() as u64;
        if is_photo_view(&v.view) {
            return own;
        }
        let level = self.plan.size_level;
        let (w, h) = parallaxcraft_mvs::view::level_size(v.camera.width, v.camera.height, level);
        own.max(u64::from(w) * u64::from(h))
    }
}

/// The output of `c05.plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum PlanOutcome {
    Planned(Box<StagePlan>),
    /// The inputs give no plan: the stage ends with `no_valid_solution` and this reason.
    Refused {
        reason: String,
    },
}

impl PlanOutcome {
    /// The tasks read the mask of each planned source: its bytes are needed. The frame's payload
    /// (the orientation component) is named for provenance only: the plan holds the views. Not
    /// under a raised kind version (pxc-tqf8): an earlier plan lacks only a provenance name and
    /// mask names that C1's regions hold too, and the depth items keep their keys.
    pub fn names(&self) -> Names {
        match self {
            PlanOutcome::Planned(plan) => Names::needs(
                plan.sources.iter().filter_map(|s| s.mask).chain(plan.view_plans.iter().copied()),
            )
            .and_provenance([plan.plan.frame.payload]),
            PlanOutcome::Refused { .. } => Names::NONE,
        }
    }
}

/// The outcome of one planned image in the item manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ItemOutcome {
    /// A filtered map with supported pixels: `valid` of the `in_view` pixels with image data.
    Depth {
        #[serde(with = "parallaxcraft_types::u64_text")]
        valid: u64,
        #[serde(with = "parallaxcraft_types::u64_text")]
        in_view: u64,
    },
    /// A valid empty map, with its reason.
    Empty { reason: String },
    /// No map: the code of the skipped task.
    Missing { code: String },
}

/// One entry of the item manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemEntry {
    pub image: PhysicalImage,
    pub outcome: ItemOutcome,
    /// The planned neighbours that gave no data, with the reason.
    pub absent: Vec<Absent>,
    /// The planned virtual views of the image, by view id (none for the one view of a photo).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<u32>,
    /// The coverage of the image's valid region by its virtual views.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<Coverage>,
}

/// The item manifest of the product.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemManifest {
    pub items: Vec<ItemEntry>,
}

/// What a published `depth_maps` product holds: the stage plan, the item manifest, and the
/// map of each image with one (read the maps with
/// [`parallaxcraft_artifact::depth::DepthMap::decode`]).
#[derive(Clone, Debug, PartialEq)]
pub struct DepthProduct {
    pub content: ProductContent,
    pub plan: StagePlan,
    pub items: ItemManifest,
    /// One entry per view: an image with virtual views has one per view, by view id.
    pub maps: Vec<(ImageId, ContentHash)>,
}

/// Reads a published `depth_maps` product (C6 and the tests read it this way).
pub fn read_product(store: &dyn ArtifactStore, header: &ContentHash) -> Result<DepthProduct, TaskFailure> {
    let bytes = store.get(header, &READ_BUDGET)?;
    let content = ProductContent::decode(header, &bytes).map_err(|e| wrong_input(e.to_string()))?;
    if content.product != INFO.output {
        return Err(wrong_input(format!("{header} is a {}, not a {}", content.product, INFO.output)));
    }
    let role = |r: &str| {
        content
            .payloads
            .iter()
            .find(|p| p.role == r)
            .map(|p| p.hash)
            .ok_or_else(|| wrong_input(format!("{header} has no {r}")))
    };
    let plan = read_plan(store, &role("plan")?)?;
    let items = get_json(store, &role("items")?, ITEMS_KIND)?;
    let mut maps = Vec::new();
    for p in &content.payloads {
        if let Some(id) = p.role.strip_prefix("map:") {
            // `map:<image>` for the one view of a photo, `map:<image>/<view>` for a virtual view.
            let bad = || wrong_input(format!("the role {:?} has no image and view id", p.role));
            let (image, view) = match id.split_once('/') {
                Some((i, v)) => (i, v.parse::<u32>().map_err(|_| bad())?),
                None => (id, 0),
            };
            maps.push((image.parse::<ImageId>().map_err(|_| bad())?, view, p.hash));
        }
    }
    maps.sort_by_key(|(image, view, _)| (*image, *view));
    let maps = maps.into_iter().map(|(image, _, hash)| (image, hash)).collect();
    Ok(DepthProduct { content, plan, items, maps })
}

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

/// The work volume of a model frame state as the box of the depth schema.
pub fn volume_box(state: &ModelFrameState) -> VolumeBox {
    parallaxcraft_mvs::plan::volume_box(state.frame.rotation, state.volume.centre, state.volume.half_extents)
}

/// The scene the method reads, and the source of each camera: from the image list, the model
/// frame state, and the payload of the component (the one place that knows how C5 reads the
/// orientation). An image of the orientation that is not eligible in the image list, or that the
/// user excluded, is left out, with its observations.
pub fn read_scene(
    inventory: &Inventory,
    excluded: &ExcludedImages,
    state: &ModelFrameState,
    component: &OrientedComponent,
) -> Result<(Scene, Vec<PlannedSource>), String> {
    scene_of(inventory, excluded, state, component, false)
}

/// [`read_scene`]; with `leave_unknown`, an image that is not in the image list is left out like
/// an image that is not eligible (a base orientation's image that the list no longer has).
fn scene_of(
    inventory: &Inventory,
    excluded: &ExcludedImages,
    state: &ModelFrameState,
    component: &OrientedComponent,
    leave_unknown: bool,
) -> Result<(Scene, Vec<PlannedSource>), String> {
    let c = component;
    if c.images.len() != c.poses.len() {
        return Err(format!(
            "orientation_incomplete: the component has {} poses and names the image of {}",
            c.poses.len(),
            c.images.len()
        ));
    }
    if !c.observers.is_empty() && c.observers.len() != c.points.len() {
        return Err(format!(
            "orientation_incomplete: the component has {} points and the observers of {}",
            c.points.len(),
            c.observers.len()
        ));
    }
    let mut cameras = Vec::new();
    let mut sources = Vec::new();
    // The camera index of each pose, when its image is used.
    let mut index: Vec<Option<u32>> = Vec::with_capacity(c.poses.len());
    for (k, (pose, id)) in c.poses.iter().zip(&c.images).enumerate() {
        let record = match inventory.image(*id) {
            Some(record) => record,
            None if leave_unknown => {
                index.push(None);
                continue;
            }
            None => return Err(format!("unknown_image: image {id} is not in the image list")),
        };
        if !record.eligible || excluded.contains(&record.label) {
            index.push(None);
            continue;
        }
        let calibration =
            c.calibrations.iter().find(|k| k.sensor == record.sensor).ok_or_else(|| {
                format!("orientation_incomplete: no calibration of sensor {}", record.sensor)
            })?;
        let image = PhysicalImage { image: *id, hash: record.content.hash };
        index.push(Some(cameras.len() as u32));
        cameras.push(SceneCamera {
            image,
            camera: PhysicalCamera {
                model: calibration.model,
                terms: c.terms(k, &calibration.terms),
                width: record.content.width,
                height: record.content.height,
            },
            pose: *pose,
        });
        sources.push(PlannedSource::new(image));
    }
    let points = c
        .points
        .iter()
        .enumerate()
        .map(|(p, xyz)| ScenePoint {
            xyz: *xyz,
            cameras: c
                .observers
                .get(p)
                .map(|o| o.iter().filter_map(|k| index.get(*k as usize).copied().flatten()).collect())
                .unwrap_or_default(),
        })
        .collect();
    let frame = state.frame_ref();
    Ok((Scene { frame, volume: volume_box(state), cameras, points }, sources))
}

/// What the plan task reads to plan the component of a base orientation: in the image list, the
/// exclusions, the frame, the work volume and the settings of this run, so that a kept view's
/// plan is the one its base gave it when they were the same (plans/fv/platform.md §5.16 "New
/// images added").
struct BasePlans<'a> {
    store: &'a dyn ArtifactStore,
    inventory: &'a Inventory,
    excluded: &'a ExcludedImages,
    state: &'a ModelFrameState,
    params: &'a DepthParams,
}

impl BasePlans<'_> {
    /// The plan of component `id` of the first of `bases` (the base orientations, nearest first,
    /// as [`super::c04_model_frame::base_chain`] gives them), itself on its own base's plan where
    /// that component was continued under `keep` ([`parallaxcraft_mvs::plan::keep_base`]). None
    /// when the base has no such component or its scene gives no plan: then every view is
    /// planned on this run's scene.
    fn plan(
        &self,
        bases: &[ContentHash],
        id: u32,
        env: &dyn TaskEnv,
    ) -> Result<Option<DepthPlan>, TaskFailure> {
        let Some((first, rest)) = bases.split_first() else { return Ok(None) };
        env.check_cancel()?;
        let payloads = component_payloads(self.store, first).map_err(|e| wrong_input(format!("{e:?}")))?;
        let Some((_, payload)) = payloads.iter().find(|(k, _)| *k == id) else { return Ok(None) };
        let full: Component = get_json(self.store, payload, COMPONENT_KIND)?;
        let deeper = full.continued.as_ref().map(|k| k.base_component.0);
        let component = oriented_of(full, payload)?;
        let Ok((scene, _)) = scene_of(self.inventory, self.excluded, self.state, &component, true) else {
            return Ok(None);
        };
        drop(component);
        let Ok(mut plan) = parallaxcraft_mvs::plan::plan(&scene, self.params) else { return Ok(None) };
        drop(scene);
        if let Some(id) = deeper
            && let Some(base) = self.plan(rest, id, env)?
        {
            parallaxcraft_mvs::plan::keep_base(&mut plan, &base);
        }
        Ok(Some(plan))
    }
}

#[derive(Debug)]
struct PlanTask;
/// The pass A task of one depth method: its kind id and its GPU kernel.
#[derive(Debug)]
struct PassATask {
    id: &'static str,
    method: Method,
    kernel: &'static str,
}
/// The pass B task (variant A+B).
#[derive(Debug)]
struct PassBTask;
#[derive(Debug)]
struct FilterTask;

static PLAN: PlanTask = PlanTask;
static PASS_A: PassATask =
    PassATask { id: "c05.pass_a", method: Method::Sweep, kernel: parallaxcraft_mvs::gpu::SWEEP_KERNEL };
static PROPAGATE: PassATask = PassATask {
    id: "c05.propagate",
    method: Method::Propagation,
    kernel: parallaxcraft_mvs::gpu::propagate::PROPAGATE_KERNEL,
};
static PASS_B: PassBTask = PassBTask;
static FILTER: FilterTask = FilterTask;
static KINDS: [&dyn TaskKind; 5] = [&PLAN, &PASS_A, &PROPAGATE, &PASS_B, &FILTER];

impl PassATask {
    /// The pass A task of a method.
    fn of(method: Method) -> &'static PassATask {
        match method {
            Method::Sweep => &PASS_A,
            Method::Propagation => &PROPAGATE,
        }
    }
}

/// The level of the maps of a depth step with `params` (0: the photo's size), for the memory
/// floors of the stages that read them ([`KnownSizes::depth_level`]).
pub fn depth_level(params: &BTreeMap<String, String>) -> Option<u32> {
    Settings::read(params).ok().map(|s| s.size.level())
}

/// The settings of a step: its parameters, checked against their specs in [`INFO`] (the one list
/// of words, ranges and defaults, shared with the workflow model), then read by the method.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    size: DepthSize,
    filter: FilterStrength,
    neighbours: usize,
    method: Method,
    passes: u32,
    variant: DepthVariant,
    masks: bool,
}

impl Settings {
    fn read(params: &BTreeMap<String, String>) -> Result<Self, String> {
        let text = |key: &str| -> Result<String, String> {
            let spec =
                INFO.param(key).ok_or_else(|| format!("the depth step declares no parameter {key}"))?;
            params.get(key).map_or_else(|| Ok(spec.default.to_string()), |t| spec.check(t))
        };
        let (size, filter, neighbours) = (text(PARAM_SIZE)?, text(PARAM_FILTER)?, text(PARAM_NEIGHBOURS)?);
        let method = text(PARAM_METHOD)?;
        let passes = text(PARAM_PASSES)?;
        let variant = text(PARAM_VARIANT)?;
        let variant = DepthVariant::parse(&variant)
            .ok_or_else(|| format!("variant {variant:?} is not an estimation variant"))?;
        let method =
            Method::parse(&method).ok_or_else(|| format!("method {method:?} is not a depth method"))?;
        if variant == DepthVariant::AB && method != Method::Propagation {
            return Err(
                "variant a_b needs the propagation: pass B refines its maps (method = propagation)".into()
            );
        }
        Ok(Self {
            size: DepthSize::parse(&size)
                .ok_or_else(|| format!("size {size:?} is not a size of the method"))?,
            filter: FilterStrength::parse(&filter)
                .ok_or_else(|| format!("filter {filter:?} is not a strength of the method"))?,
            neighbours: neighbours
                .parse()
                .map_err(|_| format!("neighbours {neighbours:?} is not a count"))?,
            method,
            passes: passes.parse().map_err(|_| format!("passes {passes:?} is not a count"))?,
            variant,
            masks: text(PARAM_MASKS)? == "on",
        })
    }

    /// The method's parameters: these settings, every start value at its default.
    fn params(&self) -> DepthParams {
        let method = match self.method.depth_method() {
            DepthMethod::Propagation(p) => DepthMethod::Propagation(Propagation { passes: self.passes, ..p }),
            m => m,
        };
        let pass_b = (self.variant == DepthVariant::AB).then(parallaxcraft_mvs::PassB::default);
        DepthParams {
            neighbours_tried: self.neighbours,
            method,
            pass_b,
            ..DepthParams::with_settings(self.size, self.filter)
        }
    }

    /// The settings in canonical text, the parameters of the plan task. The method always: the
    /// plan task reads them back with the step's defaults, so a sweep must be named once the
    /// propagation is the default (pxc-v0j).
    fn canonical(&self) -> BTreeMap<String, String> {
        BTreeMap::from([
            (PARAM_SIZE.to_string(), self.size.text().to_string()),
            (PARAM_FILTER.to_string(), self.filter.text().to_string()),
            (PARAM_NEIGHBOURS.to_string(), self.neighbours.to_string()),
            (PARAM_METHOD.to_string(), self.method.text().to_string()),
            (PARAM_PASSES.to_string(), self.passes.to_string()),
            (PARAM_VARIANT.to_string(), self.variant.text().to_string()),
            (PARAM_MASKS.to_string(), if self.masks { "on" } else { "off" }.to_string()),
        ])
    }

    /// The method values of every C5 task under the step's settings ([`TaskKind::method`]): all
    /// of them for each, as every map names them all in its header. None for settings that the
    /// plan refuses.
    fn method_of(settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        Self::read(settings).map(|s| super::method_values(&[("depth", &s.params())])).unwrap_or_default()
    }
}

impl TaskKind for PlanTask {
    fn info(&self) -> KindInfo {
        KindInfo {
            id: "c05.plan",
            version: PLAN_KIND_VERSION,
            required: true,
            input_errors: &["wrong_input"],
            variants: 1,
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        Settings::method_of(settings)
    }

    /// The image list, the model frame, the component, then the base orientations of a
    /// component continued under `keep` ([`DepthPackage::plan_task`]).
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let [list, state, payload, bases @ ..] = input.inputs.as_slice() else {
            return Err(wrong_input("the image list, the model frame, the component, its base orientations"));
        };
        let settings = Settings::read(&input.params).map_err(wrong_input)?;
        let excluded = ExcludedImages::of_settings(&input.params).map_err(wrong_input)?;
        let inventory = read_inventory(env.store(), list)?;
        let state = read_state(env.store(), state)?;
        let full: Component = get_json(env.store(), payload, COMPONENT_KIND)?;
        let continued = full.continued.as_ref().map(|k| k.base_component.0);
        let component = oriented_of(full, payload)?;
        let params = settings.params();
        let base = BasePlans {
            store: env.store(),
            inventory: &inventory,
            excluded: &excluded,
            state: &state,
            params: &params,
        };
        let left_out = component
            .images
            .iter()
            .filter_map(|id| inventory.image(*id))
            .filter(|r| r.eligible && excluded.contains(&r.label))
            .count() as u64;
        let outcome = match read_scene(&inventory, &excluded, &state, &component) {
            Err(reason) => PlanOutcome::Refused { reason },
            Ok((scene, sources)) => match parallaxcraft_mvs::plan::plan(&scene, &params) {
                Err(e) => PlanOutcome::Refused { reason: format!("no_plan: {e}") },
                Ok(mut plan) => {
                    // A component continued under `keep`: the views that no added or changed
                    // camera reaches keep their base plan.
                    let base_plans = match continued {
                        Some(id) => match base.plan(bases, id, env)? {
                            Some(base) => parallaxcraft_mvs::plan::keep_base(&mut plan, &base),
                            None => 0,
                        },
                        None => 0,
                    };
                    // The sources in the order of the views, with their masks when they act.
                    let mut planned = Vec::with_capacity(plan.views.len());
                    for v in &plan.views {
                        let Some(mut source) = sources.iter().find(|s| s.image == v.image).cloned() else {
                            continue;
                        };
                        if settings.masks {
                            source.mask = valid_pixels(env.store(), &inventory, v.image.image)?;
                        }
                        planned.push(source);
                    }
                    let sources = planned;
                    let Settings { size, filter, neighbours, method, passes, variant, masks: _ } = settings;
                    let mut stage = StagePlan {
                        plan,
                        sources,
                        size,
                        filter,
                        neighbours,
                        excluded: left_out,
                        method,
                        passes,
                        variant,
                        view_plans: vec![],
                        base_plans,
                    };
                    // The view plan of each view, the input of its tasks.
                    let mut view_plans = Vec::with_capacity(stage.plan.views.len());
                    for v in &stage.plan.views {
                        env.check_cancel()?;
                        let one = stage
                            .of_view(v.image.image, v.view.view)
                            .map(|p| PlanOutcome::Planned(Box::new(p)))
                            .ok_or_else(|| wrong_input("a view of the plan is not planned"))?;
                        view_plans.push(put_json(env.store(), env.scope(), PLAN_KIND, &one, &one.names())?);
                    }
                    stage.view_plans = view_plans;
                    PlanOutcome::Planned(Box::new(stage))
                }
            },
        };
        put_json(env.store(), env.scope(), PLAN_KIND, &outcome, &outcome.names())
    }
}

/// The valid-pixel artifact of an image (C1's usable region: its imported mask, its sensor's
/// image circle); None for a whole image.
fn valid_pixels(
    store: &dyn ArtifactStore,
    inventory: &Inventory,
    image: ImageId,
) -> Result<Option<ContentHash>, TaskFailure> {
    let record = inventory
        .image(image)
        .ok_or_else(|| wrong_input(format!("image {image} is not in the image list")))?;
    let region: UsableRegion = get_json(store, &record.region, REGION_KIND)?;
    match region.region.as_str() {
        "whole_image" => Ok(None),
        "masked" => Ok(region.valid),
        other => Err(wrong_input(format!("the region {other:?} is not known to this version"))),
    }
}

/// The valid pixels of a planned image, one per photo pixel (None: all valid).
fn source_mask(
    env: &dyn TaskEnv,
    source: &PlannedSource,
    size: (u32, u32),
) -> Result<Option<Vec<bool>>, TaskFailure> {
    let Some(name) = source.mask else { return Ok(None) };
    let bytes = env.store().get(&name, &READ_BUDGET)?;
    let mask = parallaxcraft_image::mask::ValidMask::decode(&bytes)
        .map_err(|e| wrong_input(format!("the valid pixels {name}: {e}")))?;
    if (mask.width(), mask.height()) != size {
        return Err(wrong_input(format!(
            "the valid pixels {name} are {} × {}, the photo {} × {}",
            mask.width(),
            mask.height(),
            size.0,
            size.1
        )));
    }
    let mut valid = Vec::with_capacity(size.0 as usize * size.1 as usize);
    for y in 0..size.1 {
        valid.extend((0..size.0).map(|x| mask.get(x, y)));
    }
    Ok(Some(valid))
}

fn read_plan(store: &dyn ArtifactStore, name: &ContentHash) -> Result<StagePlan, TaskFailure> {
    match get_json::<PlanOutcome>(store, name, PLAN_KIND)? {
        PlanOutcome::Planned(p) => Ok(*p),
        PlanOutcome::Refused { reason } => Err(wrong_input(format!("the stage has no plan: {reason}"))),
    }
}

/// The item of a pass B or filter task: the image, and the view for a virtual view
/// (`<image>/<view>`; the one view of a photo is `<image>`, so its keys are the MVP's).
fn item_param(input: &TaskInput) -> Result<(ImageId, u32), TaskFailure> {
    parse_item(input.items.first().ok_or_else(|| wrong_input("one item: the image"))?)
}

/// The image and view of an item text ([`view_item`]).
fn parse_item(text: &str) -> Result<(ImageId, u32), TaskFailure> {
    let bad = || wrong_input(format!("{text:?} is not an image id with an optional view id"));
    let (image, view) = match text.split_once('/') {
        Some((i, v)) => (i, v.parse().map_err(|_| bad())?),
        None => (text, 0),
    };
    Ok((image.parse().map_err(|_| bad())?, view))
}

/// The item text of a view ([`item_param`]).
fn view_item(image: ImageId, view: u32) -> String {
    if view == 0 { image.to_string() } else { format!("{image}/{view}") }
}

/// A photo that could not be made into a view.
enum Load {
    Undecodable(String),
    /// A neighbour with virtual views that sees none of the reference view: absent, with this
    /// reason.
    NoOverlap,
    Failure(TaskFailure),
}

/// The grey view of a planned image in one of its depth views (its one view, a virtual view, or
/// a view directed at a reference's footprint): its pinned photo, decoded and resampled to
/// `level`, through the scratch cache ([`crate::photo::packed_view`]).
fn load_view(
    env: &dyn TaskEnv,
    input: &TaskInput,
    plan: &StagePlan,
    image: ImageId,
    view: &DepthView,
    level: u32,
) -> Result<PackedView, Load> {
    let source = plan
        .source(image)
        .ok_or_else(|| Load::Failure(wrong_input(format!("image {image} is not planned"))))?;
    let camera = plan
        .plan
        .view_of(image)
        .ok_or_else(|| Load::Failure(wrong_input(format!("image {image} has no view"))))?
        .camera;
    let at = crate::photo::locate(env, input, source.image.hash).map_err(Load::Failure)?;
    let photo = at.pinned(source.image.hash, MAX_FILE_BYTES);
    let undecodable = |e: &dyn std::fmt::Display| Load::Undecodable(format!("{}/{}: {e}", at.root, at.path));
    let valid = source_mask(env, source, (camera.width, camera.height)).map_err(Load::Failure)?;
    let mask = source.mask.as_ref().zip(valid.as_deref());
    match packed_view(
        env,
        &photo,
        &DECODE_LIMITS,
        &camera,
        view,
        level,
        mask,
        rereads_photo(plan, image, view),
    ) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(undecodable(&e)),
        Err(PhotoError::Decode(e)) => Err(undecodable(&e)),
        Err(PhotoError::Failure(f)) => Err(Load::Failure(f)),
    }
}

/// Whether the stage makes another view of `image`'s photo than `view` (so the decoded photo is
/// worth keeping in the scratch cache, [`crate::photo::derived`]): a photo with virtual views or
/// read through views directed at footprints, or a sweep with pass B, which reads the photos at a
/// finer level than pass A. A photo's one view at one level is made once (pxc-fyhg).
fn rereads_photo(plan: &StagePlan, image: ImageId, view: &DepthView) -> bool {
    let one_view = plan.plan.views_of(image).count() == 1 && is_photo_view(view);
    !one_view || (plan.method.is_sweep() && plan.variant == DepthVariant::AB)
}

/// The images of a task: the reference view, its planned neighbours in the plan's order (None:
/// absent), and the absent ones with their reasons.
type TaskImages = (PackedView, Vec<Option<PackedView>>, Vec<Absent>);

/// An image that a GPU group task read for a slot ([`PassATask::group_on_gpu`]), or why not.
type Loaded = (groups::Placement, Result<PackedView, Load>);

/// How many of `writes`, the images of a group's view in the order it writes them, a task reads
/// ahead within `budget` bytes ([`PACKED_BYTES_PER_PIXEL`] a pixel of each image's view at its
/// key in `keys`): the first ones, as many as fit.
fn ahead_count(writes: &[groups::Placement], keys: &[(ImageId, DepthView)], budget: u64) -> usize {
    let mut used = 0u64;
    writes
        .iter()
        .take_while(|p| {
            let pixels = keys.get(p.key).map_or(u64::MAX, |(_, v)| v.pixels() as u64);
            used = used.saturating_add(PACKED_BYTES_PER_PIXEL.saturating_mul(pixels));
            used <= budget
        })
        .count()
}

/// The grey views of a task's images, for the solvers that read pixels (the CPU's, and the sweep).
fn grey_views(
    reference: &PackedView,
    neighbours: &[Option<PackedView>],
) -> (GreyView, Vec<Option<GreyView>>) {
    use rayon::prelude::*;
    let grey = |v: &Option<PackedView>| v.as_ref().map(PackedView::grey);
    (reference.grey(), neighbours.par_iter().map(grey).collect())
}

/// The images of a pass A or pass B task of view plan `vp` at image level `level` (the plan's
/// size, or one finer: twice the map size, [`parallaxcraft_mvs::propagate::image_view`]): the
/// reference view, its planned neighbours in the plan's order (None: absent, with the reason in
/// the list), loaded in parallel on the task's slots while a GPU attempt warms up `kernel`.
fn load_images(
    env: &dyn TaskEnv,
    input: &TaskInput,
    plan: &StagePlan,
    vp: &parallaxcraft_mvs::plan::ViewPlan,
    level: u32,
    kernel: &str,
) -> Result<TaskImages, TaskFailure> {
    use rayon::prelude::*;
    let through = read_views(plan, vp, level)?;
    // The reference and its neighbours load in parallel on the task's slots (the GPU variant
    // asks for them too), then are taken in the plan's order.
    let mut loaded = with_warm_up(input, env, kernel, || {
        through
            .par_iter()
            .map(|(i, v)| match v {
                Some(v) => load_view(env, input, plan, *i, v, level),
                None => Err(Load::NoOverlap),
            })
            .collect::<Vec<_>>()
    })
    .into_iter();
    let reference = match loaded.next() {
        Some(Ok(v)) => v,
        Some(Err(e)) => return Err(reference_failure(e)),
        None => return Err(wrong_input("no reference view")),
    };
    let mut absent = Vec::new();
    let mut views = Vec::with_capacity(vp.neighbours.len());
    for (n, load) in vp.neighbours.iter().zip(loaded) {
        views.push(neighbour_of(*n, load, &mut absent)?);
    }
    Ok((reference, views, absent))
}

/// Gives items `z` of `0..count` one by one, each made by `make` once: when the one asked for is
/// not made yet, it and the next of a round of `round` are made in parallel. A task that asks for
/// its inputs in order so reads them on its threads and holds at most a round of them (pass B's
/// images and maps on the GPU). None: past `count`, or asked for again.
fn in_rounds<T: Send>(
    count: usize,
    round: usize,
    make: impl Fn(usize) -> T + Sync,
) -> impl FnMut(usize) -> Option<T> {
    use rayon::prelude::*;
    let mut made: BTreeMap<usize, T> = BTreeMap::new();
    let mut next = 0;
    move |z| {
        if z >= next {
            let to = (z + round.max(1)).min(count);
            made.extend((z..to).into_par_iter().map(|k| (k, make(k))).collect::<Vec<_>>());
            next = next.max(to);
        }
        made.remove(&z)
    }
}

/// The failure of a task whose reference view could not be loaded.
fn reference_failure(load: Load) -> TaskFailure {
    match load {
        Load::Undecodable(detail) => TaskFailure::Error { code: "image_undecodable".into(), detail },
        Load::Failure(f) => f,
        Load::NoOverlap => wrong_input("no reference view"),
    }
}

/// A loaded neighbour, or None with its reason in `absent` (an execution failure ends the task).
fn neighbour_of<T>(
    image: PhysicalImage,
    load: Result<T, Load>,
    absent: &mut Vec<Absent>,
) -> Result<Option<T>, TaskFailure> {
    match load {
        Ok(v) => Ok(Some(v)),
        Err(Load::Undecodable(_)) => {
            absent.push(Absent { image, reason: "undecodable".into() });
            Ok(None)
        }
        Err(Load::NoOverlap) => {
            absent.push(Absent { image, reason: "no_overlap".into() });
            Ok(None)
        }
        Err(Load::Failure(f)) => Err(f),
    }
}

/// The view each image of a pass A or pass B task of view plan `vp` is read through at image
/// level `level`, the reference first, then the planned neighbours in the plan's order: the
/// reference's own; a neighbour's one view, or, for a neighbour with virtual views, a view of it
/// directed at the reference view's footprint (`neighbour_view`: one cost per physical image, no
/// border of its views); None: a neighbour with no such view.
fn read_views(
    plan: &StagePlan,
    vp: &parallaxcraft_mvs::plan::ViewPlan,
    level: u32,
) -> Result<Vec<(ImageId, Option<DepthView>)>, TaskFailure> {
    // A view of the plan has the size of the map; a directed one is made at the image level.
    let at_image_level = |v: &DepthView| {
        if level < plan.plan.size_level { parallaxcraft_mvs::propagate::image_view(v) } else { *v }
    };
    let mut through: Vec<(ImageId, Option<DepthView>)> =
        vec![(vp.image.image, Some(at_image_level(&vp.view)))];
    for n in &vp.neighbours {
        let first = plan
            .plan
            .view_of(n.image)
            .ok_or_else(|| wrong_input(format!("neighbour {} is not planned", n.image)))?;
        let one = plan.plan.views_of(n.image).count() == 1 && is_photo_view(&first.view);
        through.push((
            n.image,
            if one {
                Some(at_image_level(&first.view))
            } else {
                parallaxcraft_mvs::view::neighbour_view(
                    &vp.view,
                    vp.proposal,
                    &plan.plan.volume,
                    &first.camera,
                    parallaxcraft_mvs::view::physical_pose(&first.view),
                    level,
                    !plan.method.is_sweep(),
                )
                .ok()
            },
        ));
    }
    Ok(through)
}

impl TaskKind for PassATask {
    /// The sweep has one CPU variant; the propagation two, the second with its finest level in
    /// bands ([`PassATask::tiles`]), as its GPU variants.
    fn info(&self) -> KindInfo {
        KindInfo {
            id: self.id,
            version: KIND_VERSION,
            required: false,
            input_errors: &["image_undecodable"],
            variants: match self.method {
                Method::Sweep => 1,
                Method::Propagation => 2,
            },
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        Settings::method_of(settings)
    }

    /// The CPU variants: the propagation's holds its images, their grey views and mips at twice
    /// the map size ([`doubled_images_memory`]) above its states, at least the floor of the GPU
    /// variant; in bands, [`BANDS_SAVE_PER_PIXEL`] less.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let cpu = |memory: Option<u64>| Resources {
            cpu: PASS_A_THREADS,
            memory: memory.unwrap_or(Resources::TASK_DEFAULT.memory),
            ..Resources::TASK_DEFAULT
        };
        match self.method {
            Method::Sweep => vec![cpu(None)],
            Method::Propagation => {
                let images = doubled_images_memory(params);
                let whole = memory_of(params).zip(images).map(|(m, i)| m + i).max(gpu_pass_a_memory(params));
                let saved = |m: u64| m.saturating_sub(BANDS_SAVE_PER_PIXEL * map_pixels(params).unwrap_or(0));
                vec![cpu(whole), cpu(whole.map(saved))]
            }
        }
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(self.kernel)
    }

    /// The floor of every variant: the sweep's working set ([`memory_of`]); the propagation's on
    /// the GPU with its finest level in bands, which holds none of its images
    /// ([`gpu_pass_a_bands_memory`]), its other variants more.
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        match self.method {
            Method::Sweep => memory_of(params),
            Method::Propagation => gpu_pass_a_bands_memory(params),
        }
    }

    /// The propagation's GPU variant ([`gpu_pass_a_memory`]), at least its kernel's.
    fn gpu_host_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        match self.method {
            Method::Sweep => None,
            Method::Propagation => {
                gpu_pass_a_memory(params).map(|m| m.max(parallaxcraft_mvs::gpu::HOST_MEMORY))
            }
        }
    }

    /// The propagation's GPU variant with its finest level in bands: the GPU memory of a band's
    /// states ([`parallaxcraft_mvs::gpu::propagate::gpu_memory_in_bands`]) and the host memory of
    /// [`gpu_pass_a_bands_memory`].
    fn smaller_gpu_variants(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<GpuVariant> {
        let (Method::Propagation, Some(map), Some(memory)) =
            (self.method, map_pixels(params), gpu_pass_a_bands_memory(params))
        else {
            return Vec::new();
        };
        let gpu_memory = parallaxcraft_mvs::gpu::propagate::gpu_memory_in_bands(map, image_scale(params));
        vec![GpuVariant { gpu_memory, memory }]
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        match self.method {
            Method::Sweep => gpu_memory_of(params),
            Method::Propagation => {
                Some(parallaxcraft_mvs::gpu::propagate::gpu_memory(map_pixels(params)?, image_scale(params)))
            }
        }
    }

    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    fn shares_device(&self) -> bool {
        true
    }

    /// A pass A map is read by the pass B or filter tasks that bind it only (module doc).
    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }

    /// A group of views (plans/fv/jobs.md §4.4 "Depth tasks are groups"): each view an item with
    /// its own map. On the GPU the propagation keeps the images of the group on the device
    /// ([`PassATask::group_on_gpu`]); the sweep and the CPU variants take the views one by one
    /// ([`PassATask::one_view`]). A reference photo that cannot be decoded is its item's error;
    /// any other failure ends the attempt.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        if input.inputs.len() != input.items.len() {
            return Err(wrong_input("one input for each item: the view plan of its view"));
        }
        input.batch_items()?;
        // Each view on its view plan ([`StagePlan::of_view`]), the input its item's key names.
        let plans = input
            .inputs
            .iter()
            .map(|name| read_plan(env.store(), name))
            .collect::<Result<Vec<_>, TaskFailure>>()?;
        let views = input
            .items
            .iter()
            .zip(&plans)
            .map(|(item, plan)| {
                if plan.method != self.method {
                    return Err(wrong_input(format!(
                        "a {} task of a plan of the {} method",
                        self.id,
                        plan.method.text()
                    )));
                }
                let (image, view) = parse_item(item)?;
                let vp = plan
                    .plan
                    .view_plan(image, view)
                    .ok_or_else(|| wrong_input(format!("view {view} of image {image} is not planned")))?;
                Ok((plan, vp))
            })
            .collect::<Result<Vec<_>, TaskFailure>>()?;
        let Some((first, _)) = views.first() else { return Err(wrong_input("no item")) };
        // The propagation reads the images at twice the map size below the photo's size.
        let level = match self.method {
            Method::Sweep => first.plan.size_level,
            Method::Propagation => parallaxcraft_mvs::propagate::image_level(first.plan.size_level),
        };
        if views
            .iter()
            .any(|(p, _)| p.plan.size_level != first.plan.size_level || p.params() != first.params())
        {
            return Err(wrong_input("the view plans of a batch differ in size or settings"));
        }
        // Pass A is the same in both variants: its maps are those of variant A.
        let params = DepthParams { pass_b: None, ..first.params() };
        let outputs = if input.on_gpu() && self.method == Method::Propagation {
            self.group_on_gpu(input, env, &views, level, &params)?
        } else {
            let mut outputs = Vec::with_capacity(views.len());
            for (plan, vp) in &views {
                outputs.push(match self.one_view(input, env, plan, vp, level, &params) {
                    Ok(name) => Ok(name),
                    Err(TaskFailure::Error { code, .. }) if code == "image_undecodable" => Err(code),
                    Err(e) => return Err(e),
                });
            }
            outputs
        };
        let items = input
            .items
            .iter()
            .zip(outputs)
            .map(|(item, out)| match out {
                Ok(name) => ItemResult::output(item, name),
                Err(code) => ItemResult::error(item, &code),
            })
            .collect();
        put_items(env.store(), env.scope(), items)
    }
}

/// The slots of a group's images on the device: as many as one view reads at most (its
/// reference and 16 neighbours), so a group holds the device memory of one view's task
/// ([`TaskKind::gpu_memory`]) and its views each find all their images there.
const GROUP_SLOTS: usize = 1 + parallaxcraft_artifact::depth::MAX_NEIGHBOURS;

impl PassATask {
    /// How the propagation runs the finest level of view plan `vp`: whole in the first variant
    /// of each profile, in bands in the second ([`TaskKind::smaller_gpu_variants`], the second
    /// of [`TaskKind::resources`]), where a task-sized resource end moves the task (plans/fv/
    /// jobs.md §4.3 "Retry budget"; dense §5.10 row "Tiles"). The same maps either way.
    fn tiles(
        input: &TaskInput,
        vp: &parallaxcraft_mvs::plan::ViewPlan,
    ) -> parallaxcraft_mvs::propagate::Tiles {
        match input.variant {
            0 => parallaxcraft_mvs::propagate::Tiles::Whole,
            _ => parallaxcraft_mvs::propagate::Tiles::quarters(vp.view.height),
        }
    }

    /// The bytes of images a GPU group task reads ahead ([`PassATask::group_on_gpu`]):
    /// [`FETCH_AHEAD_PER_PIXEL`] a map pixel in the first variant of its profile
    /// ([`gpu_pass_a_memory`]), none in the smaller second ([`gpu_pass_a_bands_memory`]).
    fn fetch_ahead_bytes(input: &TaskInput) -> u64 {
        match input.variant {
            0 => FETCH_AHEAD_PER_PIXEL.saturating_mul(map_pixels(&input.params).unwrap_or(0)),
            _ => 0,
        }
    }

    /// Pass A of one view, its images read for it alone: the sweep's on the GPU or the CPU, the
    /// propagation's on the CPU.
    fn one_view(
        &self,
        input: &TaskInput,
        env: &dyn TaskEnv,
        plan: &StagePlan,
        vp: &parallaxcraft_mvs::plan::ViewPlan,
        level: u32,
        params: &DepthParams,
    ) -> Result<ContentHash, TaskFailure> {
        let passes = parallaxcraft_mvs::gpu::Passes::Paced;
        let (reference, views, absent) = load_images(env, input, plan, vp, level, self.kernel)?;
        env.check_cancel()?;
        let sweep = tracing::info_span!("sweep", method = self.method.text(), gpu = input.on_gpu()).entered();
        let (reference, views) = grey_views(&reference, &views);
        let neighbours: Vec<Option<&GreyView>> = views.iter().map(Option::as_ref).collect();
        let (estimate, counts) = if input.on_gpu() {
            // The lease goes in: pass A drops it once its outputs are downloaded.
            let (e, c, _) = parallaxcraft_mvs::gpu::pass_a::<GpuLease>(
                env.gpu()?,
                &plan.plan,
                vp,
                &reference,
                &neighbours,
                absent,
                params,
                passes,
                env.cancel(),
            )?;
            (e, c)
        } else {
            let flag = env.cancel();
            let cancelled = || flag.load(Ordering::Relaxed);
            match self.method {
                Method::Sweep => parallaxcraft_mvs::sweep::pass_a(
                    &plan.plan,
                    vp,
                    &reference,
                    &neighbours,
                    absent,
                    params,
                    &cancelled,
                ),
                Method::Propagation => parallaxcraft_mvs::propagate::pass_a_in(
                    &plan.plan,
                    vp,
                    &reference,
                    &neighbours,
                    absent,
                    params,
                    Self::tiles(input, vp),
                    &cancelled,
                ),
            }
            .map_err(|_| TaskFailure::Cancelled)?
        };
        drop(sweep);
        self.publish_pass_a(env, &estimate, &counts)
    }

    /// Pass A by propagation of a group's views on the GPU, in the group's order (pxc-diy0): the
    /// images the views read stay on the device in [`GROUP_SLOTS`] slots
    /// ([`parallaxcraft_mvs::gpu::propagate::GroupImages`]), each written to the slot that
    /// [`groups::slot_plan`] gives it when a view first reads it, so an image that several views
    /// of the group read is read once while it stays. The images a view writes are read in
    /// parallel in rounds of as many as the task has threads, so the host holds a round of
    /// images, never the group's; the first of them, as many as [`PassATask::fetch_ahead_bytes`]
    /// holds, are read on one thread while the view before runs. An image that is a later view's
    /// reference keeps its mask in bits until then. The maps are those of each view's own task: the same images at the
    /// same places of their atlases. A view whose reference photo cannot be decoded is its item's
    /// `image_undecodable`; a neighbour that cannot be is absent from every view that reads it.
    fn group_on_gpu(
        &self,
        input: &TaskInput,
        env: &dyn TaskEnv,
        views: &[(&StagePlan, &parallaxcraft_mvs::plan::ViewPlan)],
        level: u32,
        params: &DepthParams,
    ) -> Result<Vec<Result<ContentHash, String>>, TaskFailure> {
        use parallaxcraft_mvs::gpu::propagate::GroupImages;
        use rayon::prelude::*;
        // The images each view reads (the reference first, then its neighbours in the plan's
        // order; None: no view of it), each by its key in `keys`, with the view whose plan
        // names it first (every view plan that names an image has its source and camera).
        let mut keys: Vec<(ImageId, DepthView)> = Vec::new();
        let mut named_by: Vec<usize> = Vec::new();
        let mut reads: Vec<Vec<Option<usize>>> = Vec::with_capacity(views.len());
        for (t, (plan, vp)) in views.iter().enumerate() {
            let through = read_views(plan, vp, level)?;
            reads.push(
                through
                    .into_iter()
                    .map(|(image, view)| {
                        view.map(|v| {
                            keys.iter().position(|k| *k == (image, v)).unwrap_or_else(|| {
                                keys.push((image, v));
                                named_by.push(t);
                                keys.len() - 1
                            })
                        })
                    })
                    .collect(),
            );
        }
        let steps: Vec<Vec<usize>> = reads.iter().map(|r| r.iter().flatten().copied().collect()).collect();
        let placements = groups::slot_plan(&steps, GROUP_SLOTS)
            .ok_or_else(|| wrong_input(format!("a view reads more than {GROUP_SLOTS} images")))?;
        let references: Vec<Option<usize>> = reads.iter().map(|r| r.first().copied().flatten()).collect();
        // The group's coverage for the run report: its views' planned neighbours, and those that
        // are references of the group.
        let in_group: BTreeSet<ImageId> = views.iter().map(|(_, vp)| vp.image.image).collect();
        let planned = views.iter().flat_map(|(_, vp)| &vp.neighbours);
        env.count(STAT_GROUP_NEIGHBOURS, planned.clone().count() as u64);
        env.count(
            STAT_GROUP_NEIGHBOURS_IN_GROUP,
            planned.filter(|n| in_group.contains(&n.image)).count() as u64,
        );
        let runner = env.gpu_runner()?;
        let all: Vec<DepthView> = keys.iter().map(|(_, v)| *v).collect();
        let mut images = GroupImages::new(&runner, GROUP_SLOTS, &all)?;
        // The keys whose photo could not be read, with the reason of their absence.
        let mut failed: BTreeMap<usize, &'static str> = BTreeMap::new();
        let mut masks: BTreeMap<usize, groups::Bits> = BTreeMap::new();
        let threads = rayon::current_num_threads().max(1);
        let passes = parallaxcraft_mvs::gpu::Passes::Paced;
        let load = |p: &groups::Placement| {
            let (image, view) = keys[p.key];
            (*p, load_view(env, input, views[named_by[p.key]].0, image, &view, level))
        };
        // The images view t writes: its placements that write, but for photos that failed.
        let writes_of = |t: usize, failed: &BTreeMap<usize, &'static str>| -> Vec<groups::Placement> {
            placements[t].iter().filter(|p| p.write && !failed.contains_key(&p.key)).copied().collect()
        };
        let budget = Self::fetch_ahead_bytes(input);
        // The writes of the next view, and the loads of the first of them, which were read while
        // the view before ran.
        let mut next: Option<(Vec<groups::Placement>, Vec<Loaded>)> = None;
        let mut outputs = Vec::with_capacity(views.len());
        for (t, (plan, vp)) in views.iter().enumerate() {
            env.check_cancel()?;
            let (writes, fetched) = next.take().unwrap_or_else(|| (writes_of(t, &failed), Vec::new()));
            env.count(STAT_GROUP_IMAGES_LOADED, writes.len() as u64);
            // Each image to its slot, in the order of the writes.
            let mut put = |loaded: Vec<Loaded>| -> Result<(), TaskFailure> {
                for (p, load) in loaded {
                    match load {
                        Ok(packed) => {
                            if references[t..].contains(&Some(p.key)) {
                                masks.insert(p.key, groups::Bits::of(&packed.valid_mask()));
                            }
                            images.put(&runner, p.slot, p.key, &packed)?;
                        }
                        Err(Load::Failure(f)) => return Err(f),
                        Err(Load::Undecodable(_)) => {
                            failed.insert(p.key, "undecodable");
                        }
                        Err(Load::NoOverlap) => {
                            failed.insert(p.key, "no_overlap");
                        }
                    }
                }
                Ok(())
            };
            let rest = writes.get(fetched.len()..).unwrap_or_default();
            put(fetched)?;
            for (r, round) in rest.chunks(threads).enumerate() {
                let read = || round.par_iter().map(&load).collect::<Vec<_>>();
                // The first reads of the task beside the kernel's warm-up.
                let loaded =
                    if t == 0 && r == 0 { with_warm_up(input, env, self.kernel, read) } else { read() };
                put(loaded)?;
            }
            let Some(reference) = references[t] else { return Err(wrong_input("no reference view")) };
            if failed.contains_key(&reference) {
                outputs.push(Err("image_undecodable".to_string()));
                continue;
            }
            // The view's images by slot, and its absent neighbours in the plan's order.
            let mut slots = Vec::with_capacity(reads[t].len());
            let mut absent = Vec::new();
            for (z, key) in reads[t].iter().enumerate() {
                let reason = match key {
                    None => Some("no_overlap"),
                    Some(k) => failed.get(k).copied(),
                };
                match (reason, key) {
                    (Some(reason), _) => {
                        slots.push(None);
                        if z > 0 {
                            absent.push(Absent { image: vp.neighbours[z - 1], reason: reason.into() });
                        }
                    }
                    (None, Some(k)) => {
                        let slot = placements[t].iter().find(|p| p.key == *k).map(|p| p.slot);
                        slots.push(slot.map(|s| (*k, s)));
                    }
                    (None, None) => slots.push(None),
                }
            }
            let mask = masks
                .remove(&reference)
                .map(|b| b.to_mask())
                .ok_or_else(|| wrong_input(format!("view {t} of the group has no mask")))?;
            env.count(STAT_GROUP_IMAGES_READ, slots.iter().flatten().count() as u64);
            let device = images.images(&slots, mask)?;
            // The first writes of the next view are read while this view runs, on a thread of
            // the task that its passes leave idle while they wait for the device (plans/fv/
            // jobs.md §4.7 "Depth working sets": fetched ahead, bounded), and go to their slots
            // after it: the same images in the same order as read after it.
            let ahead_writes = views.get(t + 1).map(|_| writes_of(t + 1, &failed));
            let ahead = ahead_writes.as_deref().map_or(0, |w| ahead_count(w, &keys, budget));
            let mut fetched = Vec::new();
            let published = rayon::in_place_scope(|s| {
                if let Some(w) = ahead_writes.as_deref().filter(|_| ahead > 0) {
                    let (fetched, load) = (&mut fetched, &load);
                    s.spawn(move |_| {
                        let _ahead = tracing::info_span!("view.ahead", images = ahead).entered();
                        *fetched = w[..ahead].iter().map(load).collect();
                    });
                }
                let sweep = tracing::info_span!("sweep", method = self.method.text(), gpu = true).entered();
                // A lease for each level's device part: its checks and seed run beside another
                // task's passes.
                let (estimate, counts, _) = parallaxcraft_mvs::gpu::propagate::pass_a_in(
                    &runner,
                    &mut || env.gpu(),
                    &plan.plan,
                    vp,
                    &device,
                    absent,
                    params,
                    Self::tiles(input, vp),
                    passes,
                    env.cancel(),
                )?;
                drop(device);
                drop(sweep);
                self.publish_pass_a(env, &estimate, &counts)
            });
            outputs.push(Ok(published?));
            next = ahead_writes.map(|w| (w, fetched));
        }
        Ok(outputs)
    }
}

impl PassATask {
    /// Counts where pass A kept and lost pixels, summed over the maps by the run report, and
    /// publishes the map.
    fn publish_pass_a(
        &self,
        env: &dyn TaskEnv,
        estimate: &DepthEstimate,
        counts: &parallaxcraft_mvs::sweep::SweepCounts,
    ) -> Result<ContentHash, TaskFailure> {
        env.count(STAT_PASS_A_IN_VIEW, counts.in_view);
        env.count(STAT_PASS_A_ACCEPTED, counts.swept);
        env.count(STAT_PASS_A_WITH_NORMAL, counts.with_normal);
        env.count(STAT_PASS_A_VALID, counts.valid);
        if self.method == Method::Propagation {
            for (reason, n) in parallaxcraft_mvs::checks::REASONS.iter().zip(counts.checks) {
                env.count(&format!("{STAT_PASS_A_CHECK}.{reason}"), n);
            }
            env.count(STAT_PASS_A_OUTSIDE, counts.outside);
        }
        publish(env, || estimate.encode())
    }
}

/// Encodes a task's map and publishes it: its output.
fn publish(
    env: &dyn TaskEnv,
    encode: impl FnOnce() -> Result<(ContentHash, Vec<u8>), DepthError>,
) -> Result<ContentHash, TaskFailure> {
    let (_, bytes) = {
        let _encode = tracing::info_span!("encode").entered();
        encode().map_err(|e| wrong_input(e.to_string()))?
    };
    let _put = tracing::info_span!("put").entered();
    Ok(env.store().put(env.scope(), &bytes, NameRule::Container)?.name)
}

/// Runs `read`, the reads of a task, while for a GPU attempt a thread opens the device (the
/// first time in the runner process) and compiles the pipelines of `kernel`
/// ([`parallaxcraft_mvs::gpu::prepare`]): the task then holds the device for its uploads,
/// passes and downloads only (plans/speed.md §S3 "Who holds the GPU when"). A warm-up that
/// fails changes nothing: the device part meets the same error and reports it.
fn with_warm_up<T>(input: &TaskInput, env: &dyn TaskEnv, kernel: &str, read: impl FnOnce() -> T) -> T {
    if !input.on_gpu() {
        return read();
    }
    std::thread::scope(|s| {
        let warm = s.spawn(|| {
            let _warm = tracing::info_span!("gpu.warm", kernel).entered();
            if let Ok(runner) = env.gpu_runner() {
                let _ = parallaxcraft_mvs::gpu::prepare(&runner, kernel);
            }
        });
        let out = read();
        let _ = warm.join();
        out
    })
}

/// The GPU places of a GPU task of pass A or the filter: one of the 8 of a GPU, so 8 are in
/// flight where the memory allows (8 at 1/2 on a discrete GPU, 2 at full size). A pass A task
/// holds the device about a quarter of its time, a filter task a twentieth: with four in flight
/// the device stood idle while all four read, packed, encoded or published (busy 55 % between
/// the first and the last hold on `phone-28` at 1/2), with eight it is busy 85 % (pxc-wygw).
const GPU_PLACES: u32 = 1;

/// The GPU memory of a per-image task of the sweep or the filter: the kernels' working set
/// scales with the pixels of a view ([`parallaxcraft_mvs::gpu::gpu_memory`]). So eight tasks at
/// the default 1/2 fit the budget of a discrete GPU where two at full size do (plans/speed.md
/// §S3 "Who holds the GPU when").
/// The system memory of a pass A task of one view, its runner's included:
/// [`MEMORY_BASE`] and [`MEMORY_PER_PIXEL`] bytes per map pixel. Measured on `phone-28` with the
/// GPU (pxc-z2ba, runner peaks of the stage): 722 MiB at 1/4 (0.76 MP), 2056 MiB at 1/2
/// (3.05 MP), so about 280 MiB and 610 bytes a pixel, rounded up here.
fn memory_of(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(MEMORY_BASE + MEMORY_PER_PIXEL * map_pixels(params)?)
}

/// The fixed part of a depth task's memory (the runner, its device, the plan).
const MEMORY_BASE: u64 = 320 << 20;
/// The memory of a depth task per pixel of its view: its own layers and its neighbours' images.
const MEMORY_PER_PIXEL: u64 = 640;
/// What images at twice the map size add per map pixel to a pass A task of the propagation:
/// three more image pixels of 17 views (grey, mask, mips, the device upload). Measured on
/// `synthetic-ring24` at 1/2 with the GPU (pxc-lpem, runner peaks of the stage): 1027 MB
/// against 610 MB at the map size for 0.48 MP views, about 870 bytes a pixel, rounded up.
const IMAGES_PER_PIXEL: u64 = 896;

/// The image pixels of a map pixel the propagation reads at the size setting of `params`: 2
/// below the photo's size, 1 at it ([`parallaxcraft_mvs::propagate::image_scale`]).
fn image_scale(params: &BTreeMap<String, String>) -> u32 {
    if params.get(PARAM_SIZE).is_some_and(|s| s == DepthSize::Full.text()) { 1 } else { 2 }
}

/// What the propagation's images at twice the map size add to a task's memory (none at full size).
fn doubled_images_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(if image_scale(params) > 1 { IMAGES_PER_PIXEL * map_pixels(params)? } else { 0 })
}

/// The system memory of a pass A task of the propagation on the GPU, its runner's included: its
/// images go to the device as they are read ([`PassATask::group_on_gpu`]), so it holds no more
/// than a round of them and [`parallaxcraft_gpu::runner::STAGING_BYTES`] of staging while it
/// reads, and then the states of its levels on the host with the images it reads ahead for the
/// next view: [`MEMORY_BASE`], the staging, and [`GPU_PASS_A_PER_PIXEL`] and
/// [`FETCH_AHEAD_PER_PIXEL`] bytes per map pixel at any size. The masks a group keeps for its
/// later references are a bit an image pixel, half a byte per map pixel each: within the margin.
fn gpu_pass_a_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(
        MEMORY_BASE
            + parallaxcraft_gpu::runner::STAGING_BYTES
            + (GPU_PASS_A_PER_PIXEL + FETCH_AHEAD_PER_PIXEL) * map_pixels(params)?,
    )
}

/// The bytes per map pixel of the images a GPU pass A task of the propagation reads ahead: the
/// first images that a group's next view writes, read while a view runs and held with the
/// states of its finest level ([`PassATask::group_on_gpu`]). An image is
/// [`PACKED_BYTES_PER_PIXEL`] a pixel of its view, which has twice the map's side below the
/// photo's size: four images at 1/2, sixteen at full size. On `gopro-415` at 1/2 (415 views in 56
/// groups, the trace of a whole run, pxc-mg9v) a later view of a group wrote 5 images on
/// average, and the first four of each were 68 % of them.
const FETCH_AHEAD_PER_PIXEL: u64 = 48;

/// The bytes of a packed image per pixel of its view: its grey in 16 bits and its mips, half the
/// level again ([`PackedView`]).
const PACKED_BYTES_PER_PIXEL: u64 = 3;

/// The host memory of a GPU pass A task per map pixel: the states of its finest level (the
/// hypotheses, the intervals, the words of the device, the fields of the checks and the stored
/// map). Measured with the GPU at 1/2 (pxc-diy0, runner peaks of the kind): 1.40 GB on
/// `phone-28` (3.05 MP maps), 2.33 GB on 30 photos of `gopro-415` (6.78 MP), so about 250 bytes
/// a pixel above the base and the staging, rounded up here. Before the images streamed, 1.74 and
/// 3.60 GB.
const GPU_PASS_A_PER_PIXEL: u64 = 288;

/// The system memory of a GPU pass A task of the propagation whose finest level runs in bands
/// ([`PassATask::tiles`]): [`gpu_pass_a_memory`] with [`GPU_PASS_A_BANDS_PER_PIXEL`].
fn gpu_pass_a_bands_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(
        MEMORY_BASE
            + parallaxcraft_gpu::runner::STAGING_BYTES
            + GPU_PASS_A_BANDS_PER_PIXEL * map_pixels(params)?,
    )
}

/// [`GPU_PASS_A_PER_PIXEL`] with the finest level in bands: the stored map, its depths and what
/// its checks keep, the level before's states and the coarser stored levels whole (about 35
/// bytes a pixel), and the states of a band, at most 2/5 of the pixels, in place of the level's
/// ([`parallaxcraft_mvs::propagate::Tiles::quarters`]); the level before runs whole, a quarter of
/// the pixels. Measured (pxc-mg9v, 17 cameras of 16 neighbours, a 24.5 MP map at full size on
/// the GPU, a fresh process): 90 bytes a pixel above the images; the rest is the margin of the
/// runner's own reads.
const GPU_PASS_A_BANDS_PER_PIXEL: u64 = 144;

/// What the finest level in bands takes off a CPU pass A task of the propagation per map pixel;
/// its images stay whole. Measured (pxc-mg9v, peak resident memory of the pass, a fresh process
/// each, 17 cameras of 16 neighbours, map 3000 × 2000): 382 → 260 bytes a pixel at full size,
/// 688 → 569 at 1/2, the same maps; a little less here. A taller map saves more (its border is
/// a smaller part of a band).
const BANDS_SAVE_PER_PIXEL: u64 = 112;

/// The system memory of a pass B task on the CPU, its runner's included: pass A's on the CPU
/// ([`memory_of`], [`doubled_images_memory`]) and its maps ([`PASS_B_MAPS_PER_PIXEL`]).
fn cpu_pass_b_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(memory_of(params)? + doubled_images_memory(params)? + PASS_B_MAPS_PER_PIXEL * map_pixels(params)?)
}

/// The bytes per map pixel of the maps a pass B task holds: its own pass A map with its levels
/// ([`ESTIMATE_PIXEL_BYTES`] and a third) and its 16 neighbours' resolved maps, 12 bytes a pixel
/// each ([`parallaxcraft_mvs::pass_b::resolve`]; their decoded maps go as they are resolved).
const PASS_B_MAPS_PER_PIXEL: u64 =
    ESTIMATE_PIXEL_BYTES * 4 / 3 + 12 * parallaxcraft_artifact::depth::MAX_NEIGHBOURS as u64;

/// The system memory of a pass B task on the GPU, its runner's included: [`MEMORY_BASE`], the
/// staging, and [`GPU_PASS_B_PER_PIXEL`] bytes per map pixel.
fn gpu_pass_b_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(MEMORY_BASE + parallaxcraft_gpu::runner::STAGING_BYTES + GPU_PASS_B_PER_PIXEL * map_pixels(params)?)
}

/// [`gpu_pass_b_memory`] with the map size in bands ([`GPU_PASS_B_BANDS_PER_PIXEL`]).
fn gpu_pass_b_bands_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(
        MEMORY_BASE
            + parallaxcraft_gpu::runner::STAGING_BYTES
            + GPU_PASS_B_BANDS_PER_PIXEL * map_pixels(params)?,
    )
}

/// The host memory per map pixel of a pass B task on the GPU: the states of the map size as
/// pass A's finest level ([`GPU_PASS_A_PER_PIXEL`]) and its own pass A map; its images and its
/// neighbours' resolved maps go to the device a round of its threads at a time, before the states
/// are made.
const GPU_PASS_B_PER_PIXEL: u64 = GPU_PASS_A_PER_PIXEL + ESTIMATE_PIXEL_BYTES * 4 / 3;

/// [`GPU_PASS_B_PER_PIXEL`] with the map size in bands: a band's states as pass A's
/// ([`GPU_PASS_A_BANDS_PER_PIXEL`]) and the own map.
const GPU_PASS_B_BANDS_PER_PIXEL: u64 = GPU_PASS_A_BANDS_PER_PIXEL + ESTIMATE_PIXEL_BYTES * 4 / 3;

/// The system memory of a filter task, its runner's included: [`MEMORY_BASE`], the decoded pass
/// A maps of its view and of 16 neighbours with their coarser levels ([`ESTIMATE_PIXEL_BYTES`]
/// and a third for the levels), and the vote's own layers ([`FILTER_VOTE_PER_PIXEL`]), per map
/// pixel. A fixed 2 GiB held a 3 MP map and not a 7 MP one: measured with the GPU at 1/2
/// (pxc-diy0, runner peaks of the kind), 1.34–1.49 GB on `phone-28` (3.05 MP maps), 2.50–3.21 GB
/// on 30 photos of `gopro-415` (6.78 MP; the most in a runner that ran a pass A task before).
fn filter_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    let maps = (1 + parallaxcraft_artifact::depth::MAX_NEIGHBOURS as u64) * ESTIMATE_PIXEL_BYTES * 4 / 3;
    Some(MEMORY_BASE + (maps + FILTER_VOTE_PER_PIXEL) * map_pixels(params)?)
}

/// The memory of the filter's vote per map pixel: its evidence, its levels and its output.
const FILTER_VOTE_PER_PIXEL: u64 = 160;

/// The system memory of a filter task's second CPU variant ([`filter_by_image`]), its runner's
/// included: [`MEMORY_BASE`] and [`FILTER_BY_IMAGE_PER_PIXEL`] bytes per map pixel.
fn filter_by_image_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(MEMORY_BASE + FILTER_BY_IMAGE_PER_PIXEL * map_pixels(params)?)
}

/// The memory per map pixel of the filter with one neighbour image at a time: its own map, the
/// image being voted and the next being read (each a map with its coarser levels), the vote's
/// tally of each pixel and its levels, and the filtered map; none of it grows with the count of
/// neighbours. Measured (pxc-mg9v, peak resident memory above the process's before the filter, 4
/// threads, the same map either way): 17 cameras of 16 neighbours, 124 bytes a pixel at 6 MP and
/// 110 at 24.5 MP, where every map in memory took 356 and 318 (2.7 against 7.8 GB at 24.5 MP);
/// the runner peaks of the 28 filter tasks of `phone-28` at 1/2 (3.05 MP, 1 to 16 neighbours),
/// 84 to 120 above the runner's base, every map 54 to 313. A neighbour image with several views
/// (virtual views) holds all of their maps, as in [`filter_memory`].
const FILTER_BY_IMAGE_PER_PIXEL: u64 = 160;

fn gpu_memory_of(params: &BTreeMap<String, String>) -> Option<u64> {
    Some(parallaxcraft_mvs::gpu::gpu_memory(map_pixels(params)?))
}

/// The most map pixels of a view of the plan, from the task's params.
fn map_pixels(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_MAP_PIXELS)?.parse().ok()
}

/// How many GPU pass A tasks of `kind` with `params` the node of `budget` runs at once
/// (plans/fv/jobs.md §4.3 "Memory bound", §4.7): by its GPU places, its GPU memory and its
/// memory; at least 1. The stage cuts its groups by it ([`groups::group_count`]), so a smaller
/// budget gives other groups, never more than the node runs. Its first GPU variant's: the
/// propagation's smaller one runs where the node does not hold that one.
fn gpu_pass_a_places(budget: &Resources, kind: &PassATask, params: &BTreeMap<String, String>) -> usize {
    let fit = |have: u64, need: Option<u64>| {
        need.filter(|n| *n > 0).map_or(usize::MAX, |n| usize::try_from(have / n).unwrap_or(usize::MAX))
    };
    let memory = match kind.method {
        Method::Sweep => kind.memory(&[], params),
        Method::Propagation => gpu_pass_a_memory(params),
    };
    let gpu = usize::try_from(budget.gpu / kind.gpu_places().max(1)).unwrap_or(usize::MAX);
    let places =
        gpu.min(fit(budget.gpu_memory, kind.gpu_memory(&[], params))).min(fit(budget.memory, memory));
    places.max(1)
}

/// The task kind of the filter.
const FILTER_KIND: &str = "c05.filter";
/// The task kind of pass B.
const PASS_B_KIND: &str = "c05.pass_b";

/// The pass A maps that this process's last filter task read, by name. The filter tasks of
/// nearby images read mostly the same maps (each its own and its neighbours'), and a runner runs
/// its tasks one after another, so the next filter task reads only the maps it does not share.
/// A map is named by its content, so an entry is never out of date. A task drops the entries it
/// does not read before it reads its own, and keeps at most [`KEPT_BYTES`] of its maps for the
/// next (the maps it held anyway while it ran); any other attempt of the process drops them
/// first ([`before_attempt`]), so only a run of filter tasks keeps maps between its tasks.
static KEPT: Mutex<Vec<(ContentHash, Arc<DepthEstimate>)>> = Mutex::new(Vec::new());
/// The most bytes of decoded pass A maps a process keeps between filter tasks: the 9 maps of a
/// task at 8 neighbours and 1/2 of a 12 MP photo (330 MB), about half of those at the default
/// 16, a few at full size.
pub const KEPT_BYTES: u64 = 512 << 20;

/// Called by a runner before each attempt with its task kind: the maps kept for the next
/// filter task ([`KEPT`]) go unless this attempt is one, so a runner that goes on to other work
/// keeps none.
pub fn before_attempt(kind: &str) {
    if kind != FILTER_KIND {
        KEPT.lock().unwrap_or_else(PoisonError::into_inner).clear();
    }
}
/// The bytes of one pixel of a decoded pass A map, at most: depth, normal code, inliers, mask and
/// validity (the coarser levels have no mask).
const ESTIMATE_PIXEL_BYTES: u64 = 12;

fn read_estimate(store: &dyn ArtifactStore, name: &ContentHash) -> Result<DepthEstimate, TaskFailure> {
    let bytes = store.get(name, &READ_BUDGET)?;
    DepthEstimate::decode(name, &bytes).map_err(|e| wrong_input(format!("{name}: {e}")))
}

/// What the stage's checks read of a filtered map: its header and the pixels of its view with
/// image data, by a checked ranged read (plans/fv/platform.md §3.4) of its head, its header,
/// its view mask and the tile index of level 0. The product commit reads again only what the
/// product and stage checks need (plans/fv/jobs.md §4.5); the task checked the whole map before
/// it published it. Reading every map whole took 2.9 s of a 28 s C5 on `phone-28` (pxc-wygw).
fn read_map_head(store: &dyn ArtifactStore, name: &ContentHash) -> Result<(DepthHeader, u64), StageError> {
    let unavailable = |e: StoreError| StageError::Unavailable(e.to_string());
    let invalid = |e: DepthError| StageError::Invalid(format!("the depth map {name}: {e}"));
    let head = store.head(name, &READ_BUDGET).map_err(unavailable)?;
    MapChunks::open(&head).map_err(invalid)?;
    let ids = [MapChunks::HEADER, MapChunks::MASK, MapChunks::index_id(0)];
    let chunks = store.chunks(name, &head, &ids, &READ_BUDGET).map_err(unavailable)?;
    let [json, mask, index] = chunks.as_slice() else {
        return Err(StageError::Invalid(format!("the depth map {name}: a short read")));
    };
    let header = MapChunks::header(json).map_err(invalid)?;
    let in_view = MapChunks::view_pixels(&header, mask).map_err(invalid)?;
    MapChunks::index(&header, 0, index).map_err(invalid)?;
    Ok((header, in_view))
}

/// The pass A maps of a view and of every view of its planned neighbour images, from the maps a
/// task read or named (by image and view; each with its name): its own map (None: it has none),
/// and per neighbour image the maps of its views (empty: the image misses one, and is added to
/// `absent` as `no_estimate`; a failed view is the failure of its image, never a region with no
/// depth), with the names of the maps taken.
type ViewMaps<'m, T> = (Option<&'m (T, ContentHash)>, Vec<Vec<&'m (T, ContentHash)>>, Vec<ContentHash>);

fn view_maps<'m, T>(
    plan: &StagePlan,
    vp: &parallaxcraft_mvs::plan::ViewPlan,
    maps: &'m BTreeMap<(ImageId, u32), (T, ContentHash)>,
    absent: &mut Vec<Absent>,
) -> ViewMaps<'m, T> {
    let own = maps.get(&(vp.image.image, vp.view.view));
    let mut reads: Vec<ContentHash> = own.iter().map(|(_, name)| *name).collect();
    let neighbours = vp
        .neighbours
        .iter()
        .map(|n| {
            let found: Option<Vec<_>> =
                plan.plan.views_of(n.image).map(|v| maps.get(&(n.image, v.view.view))).collect();
            match found {
                Some(maps) if !maps.is_empty() => {
                    reads.extend(maps.iter().map(|(_, name)| *name));
                    maps
                }
                _ => {
                    if !absent.iter().any(|a| a.image == *n) {
                        absent.push(Absent { image: *n, reason: "no_estimate".into() });
                    }
                    Vec::new()
                }
            }
        })
        .collect();
    (own, neighbours, reads)
}

/// The decoded maps of [`view_maps`]' neighbour images.
fn decoded<'m>(images: &[Vec<&'m (Arc<DepthEstimate>, ContentHash)>]) -> Vec<Vec<&'m DepthEstimate>> {
    images.iter().map(|maps| maps.iter().map(|(e, _)| &**e).collect()).collect()
}

impl TaskKind for PassBTask {
    /// Two CPU variants, as the propagation's pass A: the map size whole, then in bands
    /// ([`PassATask::tiles`]), as its GPU variants.
    fn info(&self) -> KindInfo {
        KindInfo {
            id: PASS_B_KIND,
            version: KIND_VERSION,
            required: false,
            input_errors: &["image_undecodable", "no_estimate"],
            variants: 2,
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        Settings::method_of(settings)
    }

    /// The CPU variants ([`cpu_pass_b_memory`], at least the GPU variant's): whole, and in bands
    /// [`BANDS_SAVE_PER_PIXEL`] less.
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let cpu = |memory: Option<u64>| Resources {
            cpu: PASS_A_THREADS,
            memory: memory.unwrap_or(Resources::TASK_DEFAULT.memory),
            ..Resources::TASK_DEFAULT
        };
        let whole = cpu_pass_b_memory(params).max(gpu_pass_b_memory(params));
        let saved = |m: u64| m.saturating_sub(BANDS_SAVE_PER_PIXEL * map_pixels(params).unwrap_or(0));
        vec![cpu(whole), cpu(whole.map(saved))]
    }

    /// The floor of every variant: the GPU's in bands ([`gpu_pass_b_bands_memory`]), its other
    /// variants more.
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        gpu_pass_b_bands_memory(params)
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_mvs::gpu::propagate::PASS_B_KERNEL)
    }

    /// The GPU variant ([`gpu_pass_b_memory`]), at least its kernel's.
    fn gpu_host_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        gpu_pass_b_memory(params).map(|m| m.max(parallaxcraft_mvs::gpu::HOST_MEMORY))
    }

    /// The GPU variant with the map size in bands: the GPU memory of a band's states
    /// ([`parallaxcraft_mvs::gpu::propagate::pass_b_gpu_memory_in_bands`]) and the host memory of
    /// [`gpu_pass_b_bands_memory`].
    fn smaller_gpu_variants(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<GpuVariant> {
        let (Some(map), Some(memory)) = (map_pixels(params), gpu_pass_b_bands_memory(params)) else {
            return Vec::new();
        };
        let gpu_memory =
            parallaxcraft_mvs::gpu::propagate::pass_b_gpu_memory_in_bands(map, image_scale(params));
        vec![GpuVariant { gpu_memory, memory }]
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        Some(parallaxcraft_mvs::gpu::propagate::pass_b_gpu_memory(map_pixels(params)?, image_scale(params)))
    }

    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    fn shares_device(&self) -> bool {
        true
    }

    /// A pass B map is read by the filter tasks that bind it only (module doc).
    fn keep(&self) -> KeepRule {
        KeepRule::UntilConsumersEnd
    }

    /// Pass B of one view: the header of each map first (which view it is), its own map, then
    /// each neighbour's map read and resolved ([`parallaxcraft_mvs::pass_b::resolve`]), so the
    /// task holds the resolved maps and none of the decoded ones. On the GPU the images and the
    /// resolved maps go to the device as they are read, a round of the task's threads at a time
    /// ([`in_rounds`]); on the CPU every image is read, as grey views, and every map resolved.
    /// The map size runs whole or in bands by the variant ([`PassATask::tiles`]).
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        use parallaxcraft_mvs::gpu::propagate::{DeviceImages, PASS_B_KERNEL};
        use parallaxcraft_mvs::pass_b::{Resolved, resolve};
        use rayon::prelude::*;
        let Some((plan, maps)) = input.inputs.split_first() else {
            return Err(wrong_input("the stage plan, then the pass A maps"));
        };
        let plan = read_plan(env.store(), plan)?;
        if plan.variant != DepthVariant::AB || plan.method != Method::Propagation {
            return Err(wrong_input("a pass B task of a plan of variant a or of the sweep"));
        }
        let (image, view) = item_param(input)?;
        let vp = plan
            .plan
            .view_plan(image, view)
            .ok_or_else(|| wrong_input(format!("view {view} of image {image} is not planned")))?;
        let named: BTreeMap<(ImageId, u32), (DepthHeader, ContentHash)> = {
            let _heads = tracing::info_span!("maps.heads").entered();
            maps.par_iter()
                .map(|name| {
                    env.check_cancel()?;
                    let h = read_estimate_header(env.store(), name)?;
                    Ok(((h.image.image, h.view.view), (h, *name)))
                })
                .collect::<Result<_, TaskFailure>>()?
        };
        let mut absent = Vec::new();
        let (own, theirs, _) = view_maps(&plan, vp, &named, &mut absent);
        let Some((_, own)) = own else {
            return Err(TaskFailure::Error {
                code: "no_estimate".into(),
                detail: format!("view {view} of image {image} has no committed pass A map"),
            });
        };
        let own = read_estimate(env.store(), own)?;
        let theirs: Vec<Vec<ContentHash>> =
            theirs.iter().map(|maps| maps.iter().map(|(_, name)| *name).collect()).collect();
        let params = plan.params();
        // Planned neighbour j's maps, read and resolved against the view.
        let resolved = |j: usize| -> Result<Vec<Resolved>, TaskFailure> {
            env.check_cancel()?;
            let _read = tracing::info_span!("maps.read").entered();
            theirs[j]
                .iter()
                .map(|name| Ok(resolve(&vp.view, &read_estimate(env.store(), name)?, &params)))
                .collect()
        };
        let level = parallaxcraft_mvs::propagate::image_level(plan.plan.size_level);
        let tiles = PassATask::tiles(input, vp);
        let mut photo_absent = Vec::new();
        let merged = |mut absent: Vec<Absent>, photo_absent: Vec<Absent>| {
            for a in photo_absent {
                if !absent.iter().any(|b| b.image == a.image) {
                    absent.push(a);
                }
            }
            absent.sort_by_key(|a| a.image);
            absent
        };
        let (estimate, counts) = if input.on_gpu() {
            let runner = env.gpu_runner()?;
            let through = read_views(&plan, vp, level)?;
            let views: Vec<Option<DepthView>> = through.iter().map(|(_, v)| *v).collect();
            let load = |z: usize| match &through[z] {
                (i, Some(v)) => load_view(env, input, &plan, *i, v, level),
                (_, None) => Err(Load::NoOverlap),
            };
            let round = rayon::current_num_threads();
            let mut next = in_rounds(through.len(), round, load);
            // The images go to the device as they are read, while the kernel's pipelines compile.
            let images = with_warm_up(input, env, PASS_B_KERNEL, || {
                DeviceImages::read(&runner, &views, |z| match next(z) {
                    None => Err(wrong_input(format!("no image {z} of the view's reads"))),
                    Some(load) if z == 0 => load.map(Some).map_err(reference_failure),
                    Some(load) => neighbour_of(vp.neighbours[z - 1], load, &mut photo_absent),
                })
            })?;
            let absent = merged(absent, photo_absent);
            env.check_cancel()?;
            let mut next = in_rounds(theirs.len(), round, resolved);
            let _b = tracing::info_span!("pass_b", gpu = true).entered();
            // A lease for each band's device part only, as pass A's.
            let (e, c, _) = parallaxcraft_mvs::gpu::propagate::pass_b(
                &runner,
                &mut || env.gpu(),
                &plan.plan,
                vp,
                &images,
                absent,
                &own,
                &mut |j| next(j).unwrap_or_else(|| Ok(Vec::new())),
                &params,
                tiles,
                parallaxcraft_mvs::gpu::Passes::Paced,
                env.cancel(),
            )?;
            (e, c)
        } else {
            let (reference, views, photo_absent) = load_images(env, input, &plan, vp, level, PASS_B_KERNEL)?;
            let absent = merged(absent, photo_absent);
            // The CPU reads grey views: the packed ones go.
            let (reference, views) = {
                let grey = grey_views(&reference, &views);
                drop((reference, views));
                grey
            };
            let maps: Vec<Vec<Resolved>> =
                (0..theirs.len()).into_par_iter().map(resolved).collect::<Result<_, _>>()?;
            env.check_cancel()?;
            let flag = env.cancel();
            let cancelled = || flag.load(Ordering::Relaxed);
            let neighbours: Vec<Option<&GreyView>> = views.iter().map(Option::as_ref).collect();
            let _b = tracing::info_span!("pass_b", gpu = false).entered();
            parallaxcraft_mvs::pass_b::pass_b(
                &plan.plan,
                vp,
                &reference,
                &neighbours,
                absent,
                &own,
                maps,
                &params,
                tiles,
                &cancelled,
            )
            .map_err(|_| TaskFailure::Cancelled)?
        };
        env.count(STAT_PASS_B_VALID, counts.valid);
        for (reason, n) in parallaxcraft_mvs::checks::REASONS.iter().zip(counts.checks) {
            env.count(&format!("{STAT_PASS_B_CHECK}.{reason}"), n);
        }
        publish(env, || estimate.encode())
    }
}

impl TaskKind for FilterTask {
    /// Two CPU variants: the vote with every map in memory, then the same vote with the
    /// neighbour images read one at a time ([`filter_by_image`]).
    fn info(&self) -> KindInfo {
        KindInfo {
            id: FILTER_KIND,
            version: FILTER_KIND_VERSION,
            required: false,
            input_errors: &["no_estimate"],
            variants: 2,
        }
    }

    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        Settings::method_of(settings)
    }

    /// The CPU variants: the sum vote in parallel on these slots, with every map in memory
    /// ([`filter_memory`]), then with one neighbour image at a time ([`filter_by_image_memory`]).
    /// The GPU variant is the vote's kernel ([`parallaxcraft_mvs::gpu::vote`], pxc-a45x; the GPU
    /// form of the old evidence vote, [`parallaxcraft_mvs::gpu::filter`], is not used).
    fn resources(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<Resources> {
        let cpu = |memory: Option<u64>| Resources::cpu(FILTER_THREADS, memory.unwrap_or(2 << 30), 0);
        vec![cpu(filter_memory(params)), cpu(filter_by_image_memory(params))]
    }

    fn gpu_kernel(&self) -> Option<&'static str> {
        Some(parallaxcraft_mvs::gpu::vote::VOTE_KERNEL)
    }

    fn gpu_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        // Params without the count (not from the plan): the most neighbours.
        let planned = params
            .get(PARAM_PLANNED)
            .and_then(|n| n.parse().ok())
            .unwrap_or(parallaxcraft_artifact::depth::MAX_NEIGHBOURS);
        Some(parallaxcraft_mvs::gpu::vote::gpu_memory(map_pixels(params)?, planned))
    }

    /// Measured (pxc-a45x, RTX 4090 and 32 threads, the CPU variant on its 4 slots): 14.2 s on
    /// the CPU against 6.5 s on the GPU a task at full size on `phone-28`, 14.8 against 6.6 s on 64
    /// `gopro-415` photos at 1/2, 3.2 against 2.1 s on `phone-28` at 1/2; the larger maps' ratio.
    /// So a filter that is ready while pass A holds the GPU places runs on free CPU slots, as it
    /// did before the vote ran on the GPU, where it waited for a place (pxc-nwvs).
    fn cpu_per_gpu(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Option<f64> {
        Some(2.2)
    }

    /// The maps as the CPU variant holds them, and the packed levels and their staging
    /// ([`parallaxcraft_mvs::gpu::vote::HOST_BYTES_PER_PIXEL`]) in place of the vote's layers.
    fn gpu_host_memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        let maps = (1 + parallaxcraft_artifact::depth::MAX_NEIGHBOURS as u64) * ESTIMATE_PIXEL_BYTES * 4 / 3;
        let per_pixel = maps + parallaxcraft_mvs::gpu::vote::HOST_BYTES_PER_PIXEL;
        Some(MEMORY_BASE + per_pixel * map_pixels(params)?)
    }

    fn gpu_places(&self) -> u32 {
        GPU_PLACES
    }

    /// The GPU vote with one neighbour image at a time ([`filter_by_image`]): its GPU memory does
    /// not grow with the count of neighbours
    /// ([`parallaxcraft_mvs::gpu::vote::gpu_memory_by_image`], 100 bytes a map pixel where the
    /// first's is 216 at 16 neighbours), and it holds two neighbour images in host memory, not
    /// every map ([`filter_by_image_memory`]).
    fn smaller_gpu_variants(&self, _items: &[String], params: &BTreeMap<String, String>) -> Vec<GpuVariant> {
        let (Some(map), Some(memory)) = (map_pixels(params), filter_by_image_memory(params)) else {
            return Vec::new();
        };
        vec![GpuVariant { gpu_memory: parallaxcraft_mvs::gpu::vote::gpu_memory_by_image(map), memory }]
    }

    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan, maps)) = input.inputs.split_first() else {
            return Err(wrong_input("the stage plan, then the pass A maps"));
        };
        let plan = read_plan(env.store(), plan)?;
        let (image, view) = item_param(input)?;
        let vp = plan
            .plan
            .view_plan(image, view)
            .ok_or_else(|| wrong_input(format!("view {view} of image {image} is not planned")))?;
        // The second variant of each profile; the old evidence vote has no smaller form and runs
        // whole.
        if input.variant > 0
            && let Some(vote) = plan.params().vote
        {
            return filter_by_image(input, env, &plan, vp, maps, &vote);
        }
        // The maps of the last filter task that this one reads too; the others go before any read.
        let mut kept = std::mem::take(&mut *KEPT.lock().unwrap_or_else(PoisonError::into_inner));
        kept.retain(|(n, _)| maps.contains(n));
        let (estimates, mut read) =
            with_warm_up(input, env, parallaxcraft_mvs::gpu::vote::VOTE_KERNEL, || {
                use rayon::prelude::*;
                let _read = tracing::info_span!("maps.read").entered();
                // The maps not kept are read and checked in parallel, on the task's slots.
                let read = maps
                    .par_iter()
                    .map(|name| {
                        env.check_cancel()?;
                        Ok((
                            *name,
                            match kept.iter().find(|(n, _)| n == name) {
                                Some((_, e)) => Arc::clone(e),
                                None => Arc::new(read_estimate(env.store(), name)?),
                            },
                        ))
                    })
                    .collect::<Result<Vec<_>, TaskFailure>>()?;
                let estimates: BTreeMap<_, _> = read
                    .iter()
                    .map(|(name, e)| ((e.header.image.image, e.header.view.view), (Arc::clone(e), *name)))
                    .collect();
                Ok::<_, TaskFailure>((estimates, read))
            })?;
        drop(kept);
        let mut bytes = 0u64;
        read.retain(|(_, e)| {
            let coarse: usize = e.coarse.iter().map(|c| c.depth.len()).sum();
            bytes += (e.header.view.pixels() + coarse) as u64 * ESTIMATE_PIXEL_BYTES;
            bytes <= KEPT_BYTES
        });
        *KEPT.lock().unwrap_or_else(PoisonError::into_inner) = read;
        let mut absent =
            estimates.get(&(image, view)).map(|(e, _)| e.header.absent.clone()).unwrap_or_default();
        // The maps of every view of each neighbour image; a neighbour that misses one is absent.
        let (own, neighbours, mut reads) = view_maps(&plan, vp, &estimates, &mut absent);
        let (own, neighbours) = (own.map(|(e, _)| &**e), decoded(&neighbours));
        let Some(own) = own else {
            return Err(TaskFailure::Error {
                code: "no_estimate".into(),
                detail: format!("view {view} of image {image} has no committed {} map", plan.variant.layer()),
            });
        };
        let params = plan.params();
        let filter = tracing::info_span!("filter", gpu = input.on_gpu()).entered();
        let (mut map, counts) = match params.vote {
            Some(vote) if input.on_gpu() => {
                use parallaxcraft_mvs::gpu::vote;
                let own_views = plan.plan.views_of(vp.image.image).count();
                let maps = {
                    let _stage = tracing::info_span!("vote.stage").entered();
                    vote::VoteMaps::stage(&*env.gpu_runner()?, own, &neighbours, own_views, &vote, &params)?
                };
                // The lease goes in: the filter drops it once the votes are downloaded.
                let (map, counts, _) = vote::filter::<GpuLease>(
                    env.gpu()?,
                    &plan.plan,
                    vp,
                    own,
                    maps,
                    absent,
                    &params,
                    parallaxcraft_mvs::gpu::Passes::Paced,
                    env.cancel(),
                )?;
                (map, counts)
            }
            _ => parallaxcraft_mvs::filter::filter(&plan.plan, vp, own, &neighbours, absent, &params),
        };
        drop(filter);
        // Where the filter keeps and loses samples, summed over the maps by the run report.
        env.count(STAT_FILTER_VOTED, counts.voted);
        env.count(STAT_FILTER_ISLANDS, counts.islands);
        env.count(STAT_FILTER_KEPT, counts.kept);
        reads.sort();
        map.reads = reads;
        publish(env, || map.encode())
    }
}

/// The header of a stored pass A (or pass B) map, by a ranged read of its head and its header
/// chunk: which view it is, with no level decoded.
fn read_estimate_header(store: &dyn ArtifactStore, name: &ContentHash) -> Result<DepthHeader, TaskFailure> {
    let invalid = |e: String| wrong_input(format!("{name}: {e}"));
    let head = store.head(name, &READ_BUDGET)?;
    parallaxcraft_artifact::depth::DEPTH_ESTIMATE_SCHEMA
        .check_head(&head)
        .map_err(|e| invalid(e.to_string()))?;
    // Every depth container keeps its header in the same chunk and form.
    let json = store.chunk(name, &head, MapChunks::HEADER, &READ_BUDGET)?;
    MapChunks::header(&json).map_err(|e| invalid(e.to_string()))
}

/// The filter's second variant of each profile (pxc-mg9v; dense §5.10 row "Tiles", row M4-10):
/// the sum vote of [`FilterTask`] with the neighbour images read one at a time, the same map in
/// less memory ([`filter_by_image_memory`]): on the CPU
/// ([`parallaxcraft_mvs::vote::filter_by_image`]), or on the GPU with one neighbour image on the
/// device at a time ([`parallaxcraft_mvs::gpu::vote::filter_by_image`]), which holds the device
/// for each neighbour's step only. It reads the header of each map first (which view it is), then
/// its own map, then the maps of each neighbour image when the vote comes to it: twice with the
/// default mean, which needs every neighbour before the vote at the mean depth. It keeps no maps
/// for the next filter task ([`KEPT`]).
fn filter_by_image(
    input: &TaskInput,
    env: &dyn TaskEnv,
    plan: &StagePlan,
    vp: &parallaxcraft_mvs::plan::ViewPlan,
    maps: &[ContentHash],
    vote: &parallaxcraft_mvs::params::SumVote,
) -> Result<ContentHash, TaskFailure> {
    use rayon::prelude::*;
    KEPT.lock().unwrap_or_else(PoisonError::into_inner).clear();
    let (image, view) = (vp.image.image, vp.view.view);
    // On the GPU the vote's pipelines compile while the heads and the own map are read.
    let (named, own) = with_warm_up(input, env, parallaxcraft_mvs::gpu::vote::BY_IMAGE_WARM_UP, || {
        let named: BTreeMap<(ImageId, u32), (DepthHeader, ContentHash)> = {
            let _heads = tracing::info_span!("maps.heads").entered();
            maps.par_iter()
                .map(|name| {
                    env.check_cancel()?;
                    let h = read_estimate_header(env.store(), name)?;
                    Ok(((h.image.image, h.view.view), (h, *name)))
                })
                .collect::<Result<_, TaskFailure>>()?
        };
        let own = named.get(&(image, view)).map(|(_, name)| read_estimate(env.store(), name)).transpose()?;
        Ok::<_, TaskFailure>((named, own))
    })?;
    let mut absent = own.as_ref().map(|e| e.header.absent.clone()).unwrap_or_default();
    let (_, images, mut reads) = view_maps(plan, vp, &named, &mut absent);
    let Some(own) = own else {
        return Err(TaskFailure::Error {
            code: "no_estimate".into(),
            detail: format!("view {view} of image {image} has no committed {} map", plan.variant.layer()),
        });
    };
    let sizes: Vec<Vec<(u32, u32)>> =
        images.iter().map(|maps| maps.iter().map(|(h, _)| (h.view.width, h.view.height)).collect()).collect();
    let images: Vec<Vec<ContentHash>> =
        images.iter().map(|maps| maps.iter().map(|(_, name)| *name).collect()).collect();
    let read = |j: usize| -> Result<Vec<DepthEstimate>, TaskFailure> {
        env.check_cancel()?;
        let _read = tracing::info_span!("maps.read").entered();
        images[j].iter().map(|name| read_estimate(env.store(), name)).collect()
    };
    let params = plan.params();
    let (mut map, counts) = if input.on_gpu() {
        use parallaxcraft_mvs::gpu::vote;
        let runner = env.gpu_runner()?;
        let own_views = plan.plan.views_of(image).count();
        let staged = {
            let _stage = tracing::info_span!("vote.stage").entered();
            vote::ByImage::stage(&runner, &own, &sizes, own_views, vote, &params)?
        };
        let _filter = tracing::info_span!("filter", gpu = true, by_image = true).entered();
        // The device for each neighbour's step only: the reads and the packing go between.
        let (map, counts, _) = vote::filter_by_image(
            &runner,
            || env.gpu(),
            &plan.plan,
            vp,
            &own,
            staged,
            &read,
            absent,
            &params,
            parallaxcraft_mvs::gpu::Passes::Paced,
            env.cancel(),
        )?;
        (map, counts)
    } else {
        let _filter = tracing::info_span!("filter", gpu = false, by_image = true).entered();
        parallaxcraft_mvs::vote::filter_by_image(
            &plan.plan,
            vp,
            &own,
            images.len(),
            &read,
            absent,
            vote,
            &params,
        )?
    };
    env.count(STAT_FILTER_VOTED, counts.voted);
    env.count(STAT_FILTER_ISLANDS, counts.islands);
    env.count(STAT_FILTER_KEPT, counts.kept);
    reads.sort();
    map.reads = reads;
    publish(env, || map.encode())
}

/// The C5 package.
#[derive(Debug)]
pub struct DepthPackage;

pub static STAGE: DepthPackage = DepthPackage;

fn bound<'a>(inputs: &'a StageInputs<'_>, read: &str) -> Result<&'a ContentHash, StageError> {
    inputs.reads.get(read).ok_or_else(|| StageError::Invalid(format!("the stage {read} is not bound")))
}

fn pass_b_name(image: ImageId, view: u32) -> String {
    format!("b-{}", view_item(image, view))
}

fn filter_name(image: ImageId, view: u32) -> String {
    format!("f-{}", view_item(image, view))
}

impl DepthPackage {
    /// The first round: the plan task, from the bound reads.
    fn plan_task(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let (list, orientation, frame) =
            (bound(inputs, "c01")?, bound(inputs, "c03")?, bound(inputs, "c04")?);
        let settings = Settings::read(inputs.settings).map_err(StageError::Invalid)?;
        // An orientation of the sub-model review mode is not one model (plans/fv/sparse.md §5.5
        // "Sub-model review mode (R1)").
        if super::c03_orient::not_globally_adjusted(inputs.store, orientation)? {
            return Err(StageError::Invalid(format!(
                "{}: the orientation was made with global_adjustment off; orient again with it on",
                super::c03_orient::NOT_GLOBALLY_ADJUSTED
            )));
        }
        let state = read_state(inputs.store, frame).map_err(|e| {
            StageError::Invalid(format!("no_model_frame: the bound model frame cannot be read: {e}"))
        })?;
        if state.orientation != *orientation {
            return Err(StageError::Invalid(format!(
                "frame_of_other_orientation: the model frame belongs to {}, the bound orientation is {orientation}",
                state.orientation
            )));
        }
        let component = component_payloads(inputs.store, orientation)?
            .into_iter()
            .find(|(id, _)| *id == state.component)
            .map(|(_, h)| h)
            .ok_or_else(|| {
                StageError::Invalid(format!(
                    "no_component: the orientation has no component {}",
                    state.component
                ))
            })?;
        let mut params = settings.canonical();
        // Only with an exclusion, so that a block with none keeps its task keys.
        let excluded = ExcludedImages::of_settings(inputs.settings).map_err(StageError::Invalid)?;
        if !excluded.is_empty() {
            params.insert(EXCLUDED_IMAGES_KEY.to_string(), excluded.to_text());
        }
        // An orientation that converged on a kept base: its base orientations too, from which
        // the plan task gives a kept view the plan of its base ([`BasePlans`]). No other
        // orientation names them, so its plan task keeps its key.
        let bases = match super::c03_orient::converged_on_kept_base(inputs.store, orientation)? {
            true => base_chain(inputs.store, orientation)?,
            false => vec![],
        };
        let task = PlannedTask {
            name: "plan".into(),
            kind: &PLAN,
            items: vec![],
            item_specs: vec![],
            inputs: [*list, *frame, component].into_iter().chain(bases).collect(),
            after: vec![],
            after_items: vec![],
            params,
        };
        Ok(Planned { tasks: vec![task], complete: false })
    }

    fn stage_plan(&self, inputs: &StageInputs<'_>) -> Result<(ContentHash, StagePlan), StageError> {
        let output = inputs
            .tasks
            .iter()
            .find(|t| t.name == "plan")
            .and_then(|t| t.output)
            .ok_or_else(|| StageError::Invalid("the plan task has no output".into()))?;
        match get_json::<PlanOutcome>(inputs.store, &output, PLAN_KIND)? {
            PlanOutcome::Planned(p) => Ok((output, *p)),
            PlanOutcome::Refused { reason } => Err(StageError::Invalid(reason)),
        }
    }
}

impl StagePackage for DepthPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    /// The floor of a pass A task of the largest photo's map ([`TaskKind::memory`]: what its
    /// smallest variant needs; every pass A task declares the largest view of the plan), once
    /// the image list is known (pxc-82zw); in variant A+B, at least a pass B task's.
    fn least_memory(&self, settings: &BTreeMap<String, String>, known: &KnownSizes) -> Option<u64> {
        let s = Settings::read(settings).ok()?;
        let known = KnownSizes { depth_level: Some(s.size.level()), ..*known };
        let params = BTreeMap::from([
            (PARAM_SIZE.to_string(), s.size.text().to_string()),
            (PARAM_MAP_PIXELS.to_string(), known.map_pixels(known.largest_photo)?.to_string()),
        ]);
        let pass_a = PassATask::of(s.method).memory(&[], &params)?;
        match s.variant {
            DepthVariant::AB => Some(pass_a.max(PASS_B.memory(&[], &params)?)),
            _ => Some(pass_a),
        }
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        if !inputs.tasks.iter().any(|t| t.name == "plan") {
            return self.plan_task(inputs);
        }
        let (_, plan) = self.stage_plan(inputs)?;
        // The size and the largest view size the GPU memory each task reserves (`map_pixels`).
        let most = plan.plan.views.iter().map(|v| plan.pixels_of(v)).max();
        let params = BTreeMap::from([
            (PARAM_SIZE.to_string(), plan.size.text().to_string()),
            (PARAM_MAP_PIXELS.to_string(), most.unwrap_or(0).to_string()),
        ]);
        let kind = PassATask::of(plan.method);
        // The view plan of each view's item ([`StagePlan::of_view`]): what its tasks bind.
        if plan.view_plans.len() != plan.plan.views.len() {
            return Err(StageError::Invalid(format!(
                "the plan has {} view plans for {} views",
                plan.view_plans.len(),
                plan.plan.views.len()
            )));
        }
        let view_plan: BTreeMap<String, ContentHash> = plan
            .plan
            .views
            .iter()
            .zip(&plan.view_plans)
            .map(|(v, h)| (view_item(v.image.image, v.view.view), *h))
            .collect();
        let view_plan_of = |item: &str| view_plan[item];
        // Pass A in groups of views that share their neighbours (jobs §4.4, [`groups`]): as many
        // as fill the node's pass A places a whole number of times. Each view is an item with its
        // own key (its view plan, at place `at` of the batch's inputs, and the view), whatever
        // its group; one with a committed result of another batch is a batch of its own (jobs
        // §4.3 "Item keys inside batches").
        let item_spec = |at: u32, item: &str| ItemSpec {
            inputs: vec![at],
            params: BTreeMap::from([("view".to_string(), item.to_string())]),
            access: BTreeMap::new(),
        };
        let images = plan.plan.images();
        let index: BTreeMap<ImageId, usize> = images.iter().enumerate().map(|(u, i)| (i.image, u)).collect();
        let unit_views: Vec<Vec<&parallaxcraft_mvs::plan::ViewPlan>> =
            images.iter().map(|i| plan.plan.views_of(i.image).collect()).collect();
        let items: Vec<Vec<String>> = unit_views
            .iter()
            .map(|vs| vs.iter().map(|v| view_item(v.image.image, v.view.view)).collect())
            .collect();
        let reads: Vec<Vec<usize>> = unit_views
            .iter()
            .enumerate()
            .map(|(u, vs)| {
                let neighbours =
                    vs.iter().flat_map(|v| v.neighbours.iter().filter_map(|n| index.get(&n.image)));
                std::iter::once(u).chain(neighbours.copied()).collect()
            })
            .collect();
        // Groups save reads only where the propagation keeps its images on a device: on a node
        // with no GPU, and for the sweep, each view is a task of its own; so is each view of an
        // image with a committed result of another batch.
        let grouping = inputs.budget.gpu > 0 && plan.method == Method::Propagation;
        let grouped: Vec<bool> = items
            .iter()
            .map(|vs| {
                grouping
                    && !vs.iter().any(|i| inputs.items.reusable(kind, &item_spec(0, i), &[view_plan_of(i)]))
            })
            .collect();
        let views: usize = items.iter().zip(&grouped).filter(|(_, g)| **g).map(|(vs, _)| vs.len()).sum();
        let count = groups::group_count(views, gpu_pass_a_places(&inputs.budget, kind, &params));
        let batches = groups::batches(&items, &reads, &grouped, count);
        // The pass A task of each view's item, by item.
        let holder: BTreeMap<&str, &str> = batches
            .iter()
            .flat_map(|(name, items)| items.iter().map(|i| (i.as_str(), name.as_str())))
            .collect();
        // Every pass A task before any filter: the coordinator grants a stage's ready tasks in
        // plan order, pass A is the device's work and a filter waits for nine of them, so a
        // ready filter never takes the place of a pass A task. On `phone-28` at 1/2 (pxc-wygw),
        // interleaved the last pass A task started 4 s after the others and the filters of its
        // neighbours after it; with the filters first, the ready filters took the places and the
        // device stood idle while pass A tasks waited.
        let mut tasks: Vec<PlannedTask> = Vec::with_capacity(batches.len() + 2 * plan.plan.views.len());
        for (name, items) in &batches {
            tasks.push(PlannedTask {
                name: name.clone(),
                kind,
                item_specs: items.iter().zip(0u32..).map(|(i, at)| item_spec(at, i)).collect(),
                items: items.clone(),
                inputs: items.iter().map(|i| view_plan_of(i)).collect(),
                after: vec![],
                after_items: vec![],
                params: params.clone(),
            });
        }
        // The items of a view's pass A maps and of every view of each of its neighbour images:
        // what its pass B task (variant A+B) or its filter (variant A) reads.
        let pass_a_items = |v: &parallaxcraft_mvs::plan::ViewPlan| -> Vec<(String, String)> {
            let mut items = vec![view_item(v.image.image, v.view.view)];
            for n in &v.neighbours {
                items.extend(plan.plan.views_of(n.image).map(|nv| view_item(n.image, nv.view.view)));
            }
            items.into_iter().filter_map(|i| Some((holder.get(i.as_str())?.to_string(), i))).collect()
        };
        // A pass B or filter task binds its view plan, and its memory follows the views it reads:
        // its key changes only with what it reads.
        let own_params = |v: &parallaxcraft_mvs::plan::ViewPlan| {
            let pixels = plan.pixels_read_by(v.image.image, v.view.view);
            BTreeMap::from([
                (PARAM_SIZE.to_string(), plan.size.text().to_string()),
                (PARAM_MAP_PIXELS.to_string(), pixels.to_string()),
            ])
        };
        let filter_reads = match plan.variant {
            DepthVariant::A => None,
            DepthVariant::AB => {
                for v in &plan.plan.views {
                    let item = view_item(v.image.image, v.view.view);
                    tasks.push(PlannedTask {
                        name: pass_b_name(v.image.image, v.view.view),
                        kind: &PASS_B,
                        inputs: vec![view_plan_of(&item)],
                        items: vec![item],
                        item_specs: vec![],
                        after: vec![],
                        after_items: pass_a_items(v),
                        params: own_params(v),
                    });
                }
                Some(pass_b_name as fn(ImageId, u32) -> String)
            }
        };
        for v in &plan.plan.views {
            let (id, view) = (v.image.image, v.view.view);
            // Variant A+B: the pass B tasks of its view and of every view of each neighbour.
            let (after, after_items) = match filter_reads {
                Some(layer) => {
                    let mut after = vec![layer(id, view)];
                    for n in &v.neighbours {
                        after.extend(plan.plan.views_of(n.image).map(|nv| layer(n.image, nv.view.view)));
                    }
                    (after, vec![])
                }
                None => (vec![], pass_a_items(v)),
            };
            let item = view_item(id, view);
            tasks.push(PlannedTask {
                name: filter_name(id, view),
                kind: &FILTER,
                inputs: vec![view_plan_of(&item)],
                items: vec![item],
                item_specs: vec![],
                after,
                after_items,
                params: {
                    let mut params = own_params(v);
                    params.insert(PARAM_PLANNED.to_string(), v.neighbours.len().to_string());
                    params
                },
            });
        }
        Ok(Planned { tasks, complete: true })
    }

    /// The depth layers of the variant (pass A and the filtered maps; pass B too in variant
    /// A+B): from the view plan once the plan task has its output, else a provisional count of
    /// one view per used photo of the component at the chosen size (plans/fv/jobs.md §4.12).
    fn storage(&self, inputs: &StageInputs<'_>) -> Option<DeclaredStorage> {
        let layers = |v: DepthVariant| match v {
            DepthVariant::A => "pass A, filtered",
            DepthVariant::AB => "pass A, pass B, filtered",
        };
        if let Ok((_, plan)) = self.stage_plan(inputs) {
            return Some(DeclaredStorage {
                bytes: DepthStorage::of_plan(&plan, plan.variant).total(),
                provisional: false,
                what: format!("depth layers ({}) of {} views", layers(plan.variant), plan.plan.views.len()),
                offer: None,
            });
        }
        let (list, orientation, frame) =
            (bound(inputs, "c01").ok()?, bound(inputs, "c03").ok()?, bound(inputs, "c04").ok()?);
        let settings = Settings::read(inputs.settings).ok()?;
        let excluded = ExcludedImages::of_settings(inputs.settings).ok()?;
        let inventory = read_inventory(inputs.store, list).ok()?;
        let state = read_state(inputs.store, frame).ok()?;
        let (_, component) = component_payloads(inputs.store, orientation)
            .ok()?
            .into_iter()
            .find(|(id, _)| *id == state.component)?;
        let component = read_component(inputs.store, &component).ok()?;
        let (scene, _) = read_scene(&inventory, &excluded, &state, &component).ok()?;
        let level = settings.size.level();
        let pixels =
            scene.cameras.iter().map(|c| provisional_view_pixels(c.camera.width, c.camera.height, level));
        Some(DeclaredStorage {
            bytes: DepthStorage::of(pixels, settings.variant).total(),
            provisional: true,
            what: format!(
                "depth layers ({}) of about {} views, before the view plan",
                layers(settings.variant),
                scene.cameras.len()
            ),
            offer: None,
        })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let (plan_hash, plan) = self.stage_plan(inputs)?;
        let mut payloads = vec![RoleHash { role: "plan".into(), hash: plan_hash }];
        let mut manifest = ItemManifest::default();
        let mut missing: BTreeMap<String, u64> = BTreeMap::new();
        let (mut with_depth, mut valid_samples, mut pixels_in_view) = (0u64, 0u64, 0u64);
        let task = |name: &str| inputs.tasks.iter().find(|t| t.name == name);
        // The error of a view's item in the pass A group that holds it (a split group's halves
        // have names of their own, so by the item).
        let pass_a_error = |item: &str| {
            let holder =
                inputs.tasks.iter().find(|t| t.name.starts_with("a-") && t.items.iter().any(|i| i == item));
            holder.and_then(|t| t.item(item).err())
        };
        // One item per physical image with all its views (jobs §4.4 "Depth tasks are groups"): it
        // has a result only when every view has one.
        let images = plan.plan.images();
        for image in &images {
            let id = image.image;
            let views: Vec<&parallaxcraft_mvs::plan::ViewPlan> = plan.plan.views_of(id).collect();
            let skipped = views.iter().find_map(|v| {
                let view = v.view.view;
                match task(&filter_name(id, view)).and_then(|t| t.output) {
                    Some(_) => None,
                    // The code of the task that gave no result: pass A first, as it skips pass B
                    // and the filter, then pass B.
                    None => Some(
                        pass_a_error(&view_item(id, view))
                            .or_else(|| task(&pass_b_name(id, view)).and_then(|t| t.skip.clone()))
                            .or_else(|| task(&filter_name(id, view)).and_then(|t| t.skip.clone()))
                            .unwrap_or_else(|| "no_result".into()),
                    ),
                }
            });
            let virtual_ids: Vec<u32> = if views.len() == 1 && is_photo_view(&views[0].view) {
                vec![]
            } else {
                views.iter().map(|v| v.view.view).collect()
            };
            let coverage = views.first().and_then(|v| v.coverage);
            if let Some(code) = skipped {
                *missing.entry(code.clone()).or_default() += 1;
                manifest.items.push(ItemEntry {
                    image: *image,
                    outcome: ItemOutcome::Missing { code },
                    absent: vec![],
                    views: virtual_ids,
                    coverage,
                });
                continue;
            }
            let (mut valid, mut in_view_sum, mut absent, mut reason) = (0u64, 0u64, Vec::new(), None);
            let mut any_depth = false;
            for v in &views {
                let view = v.view.view;
                let output = task(&filter_name(id, view))
                    .and_then(|t| t.output)
                    .ok_or_else(|| StageError::Invalid(format!("view {view} of image {id} has no output")))?;
                // The output checks: a map of this view of this image, in this frame, at this
                // size, whose outcome is its valid count's.
                let (h, in_view) = &read_map_head(inputs.store, &output)?;
                if h.image != *image
                    || h.view.view != view
                    || h.frame != plan.plan.frame
                    || h.size_level != plan.plan.size_level
                {
                    return Err(StageError::Invalid(format!(
                        "the depth map of view {view} of image {id} is not the planned map"
                    )));
                }
                if (h.valid == 0) != matches!(h.outcome, MapOutcome::Empty { .. }) {
                    return Err(StageError::Invalid(format!(
                        "the depth map of view {view} of image {id}: the outcome does not match the valid count"
                    )));
                }
                // A virtual view's depth in places of the physical grid (its view pixels
                // oversample the lens).
                valid += h.places.unwrap_or(h.valid);
                in_view_sum += in_view;
                match &h.outcome {
                    MapOutcome::Empty { reason: r } => {
                        reason.get_or_insert_with(|| r.clone());
                    }
                    MapOutcome::Depth => any_depth = true,
                }
                for a in &h.absent {
                    if !absent.contains(a) {
                        absent.push(a.clone());
                    }
                }
                payloads.push(RoleHash { role: format!("map:{}", view_item(id, view)), hash: output });
            }
            absent.sort_by_key(|a: &Absent| a.image);
            // The pixels with image data in the physical image grid: the views overlap, so an
            // image with virtual views counts the covered samples of its grid, not each view's.
            let in_view = match coverage {
                Some(c) => c.covered * u64::from(c.stride) * u64::from(c.stride),
                None => in_view_sum,
            };
            let outcome = if any_depth && valid > 0 {
                with_depth += 1;
                valid_samples += valid;
                pixels_in_view += in_view;
                ItemOutcome::Depth { valid, in_view }
            } else {
                ItemOutcome::Empty { reason: reason.unwrap_or_else(|| "no_agreement".into()) }
            };
            manifest.items.push(ItemEntry { image: *image, outcome, absent, views: virtual_ids, coverage });
        }
        let planned = images.len() as u64;
        let mapped = planned - missing.values().sum::<u64>();
        if valid_samples == 0 {
            return Ok(Assembled::NoValidSolution {
                reason: format!(
                    "no_depth: no supported pixel in the component ({planned} images planned, {mapped} maps, \
                     none with depth)"
                ),
            });
        }
        payloads.push(RoleHash {
            role: "items".into(),
            hash: put_json(inputs.store, scope, ITEMS_KIND, &manifest, &Names::NONE)?,
        });
        let partial = !missing.is_empty();
        let limits = if partial {
            vec![Limit {
                code: "depth_items_missing".into(),
                detail: format!("{} of {planned} images have no depth map", planned - mapped),
            }]
        } else {
            vec![]
        };
        let mut usable = BTreeMap::new();
        usable.insert("maps".to_string(), with_depth.to_string());
        usable.insert("valid_samples".to_string(), valid_samples.to_string());
        // The share of the pixels with image data of the maps with depth that kept a sample (the
        // item manifest has it per map).
        if pixels_in_view > 0 {
            usable.insert(
                "valid_share".to_string(),
                format!("{:.4}", valid_samples as f64 / pixels_in_view as f64),
            );
        }
        if plan.excluded > 0 {
            usable.insert("excluded_images".to_string(), plan.excluded.to_string());
        }
        // The views planned as their base orientation planned them (C3 `base` = `keep`).
        if plan.base_plans > 0 {
            usable.insert("base_view_plans".to_string(), plan.base_plans.to_string());
        }
        let mut content = ProductContent {
            product: INFO.output.into(),
            product_version: PRODUCT_VERSION,
            payloads,
            inputs: inputs.reads.iter().map(|(r, h)| RoleHash { role: r.clone(), hash: *h }).collect(),
            frame: Some(plan.plan.frame),
            defines: vec![],
            solution_status: if partial { SolutionStatus::Partial } else { SolutionStatus::Complete },
            usable,
            items: ItemTally {
                planned,
                with_result: mapped,
                missing: missing.into_iter().map(|(k, v)| (k, v.to_string())).collect(),
            },
            limits,
        };
        content.normalise();
        let (_, bytes) = content.encode().map_err(|e| StageError::Invalid(e.to_string()))?;
        let header = inputs
            .store
            .put(scope, &bytes, NameRule::Container)
            .map_err(|e| StageError::Unavailable(e.to_string()))?
            .name;
        Ok(Assembled::Product { header, content: Box::new(content) })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::info::ParamKind;

    /// The memory floor of the preflight is what a pass A task of the largest photo declares
    /// once the stage is planned, at each size and method (pxc-82zw): more refuses a job that
    /// fits, less lets a job run C1 to C4 before C5 cannot fit.
    #[test]
    fn the_preflight_floor_is_the_pass_a_task_of_the_largest_photo() {
        let known = KnownSizes { largest_photo: Some((4000, 3000)), ..KnownSizes::default() };
        for size in DepthSize::ALL {
            for (method, kind) in [("sweep", &PASS_A), ("propagation", &PROPAGATE)] {
                let settings = BTreeMap::from([
                    (PARAM_SIZE.to_string(), size.text().to_string()),
                    (PARAM_METHOD.to_string(), method.to_string()),
                ]);
                let map = (4000u64 >> size.level()) * (3000u64 >> size.level());
                let params = BTreeMap::from([
                    (PARAM_SIZE.to_string(), size.text().to_string()),
                    (PARAM_MAP_PIXELS.to_string(), map.to_string()),
                ]);
                let floor = DepthPackage.least_memory(&settings, &known).unwrap();
                assert_eq!(Some(floor), kind.memory(&[], &params), "{size:?} {method}");
            }
            // Variant A+B also runs pass B, whose floor holds its own map above pass A's.
            let settings = BTreeMap::from([
                (PARAM_SIZE.to_string(), size.text().to_string()),
                (PARAM_VARIANT.to_string(), "a_b".to_string()),
            ]);
            let map = (4000u64 >> size.level()) * (3000u64 >> size.level());
            let params = BTreeMap::from([
                (PARAM_SIZE.to_string(), size.text().to_string()),
                (PARAM_MAP_PIXELS.to_string(), map.to_string()),
            ]);
            let floor = DepthPackage.least_memory(&settings, &known).unwrap();
            assert_eq!(Some(floor), PASS_B.memory(&[], &params), "{size:?} a_b");
            assert!(PROPAGATE.memory(&[], &params) < Some(floor), "{size:?} a_b");
        }
        assert_eq!(DepthPackage.least_memory(&BTreeMap::new(), &KnownSizes::default()), None);
    }

    /// Pass A names registered kernels whose first variant is the GPU's: with the GPU on, the
    /// planner gives its tasks the GPU profile, which is part of the task key (`coord::cache`);
    /// with it off, the CPU variant keeps the keys of a run without GPU.
    #[test]
    fn pass_a_has_gpu_variants_with_their_own_profile() {
        let registry = crate::stages::kernel_registry().unwrap();
        for kind in [&PASS_A as &dyn TaskKind, &PROPAGATE] {
            let id = kind.gpu_kernel().unwrap();
            let entry = registry.get(&parallaxcraft_gpu::KernelId::new(id).unwrap()).unwrap();
            let keys: Vec<String> = entry.variants.iter().map(|v| v.profile.key()).collect();
            assert_eq!(keys.len(), 2, "{id}");
            assert_eq!(keys[0], parallaxcraft_gpu::ExecutionProfile::gpu().key());
            assert_ne!(keys[0], keys[1], "{id}: the GPU and the CPU variant have other keys");
        }
    }

    /// Each value of each step parameter reaches the method's parameters (and so the map
    /// headers) and the parameters of the plan task (and so its cache key and those of the tasks
    /// that read its plan); the defaults are the method's defaults.
    #[test]
    fn every_setting_value_reaches_the_method_and_the_plan_key() {
        let default = Settings::read(&BTreeMap::new()).unwrap();
        // The method's defaults, but the depth method: the step's default is the propagation
        // (pxc-v0j), the method's the sweep.
        let method = DepthParams { method: Method::Propagation.depth_method(), ..DepthParams::default() };
        assert_eq!(default.params(), method);
        let mut keys = BTreeSet::from([default.canonical()]);
        for spec in INFO.params {
            let values: Vec<String> = match spec.kind {
                ParamKind::Choice(words) => words.iter().map(|w| w.to_string()).collect(),
                ParamKind::Integer { min, max } => (min..=max).map(|v| v.to_string()).collect(),
                _ => Vec::new(),
            };
            assert!(!values.is_empty(), "{}: no values", spec.key);
            for value in values {
                let settings =
                    Settings::read(&BTreeMap::from([(spec.key.to_string(), value.clone())])).unwrap();
                let p = settings.params();
                let method = p.canonical();
                let reached = match spec.key {
                    PARAM_SIZE => p.size.text() == value && method["size"] == value,
                    PARAM_FILTER => {
                        p.filter.text() == value
                            && method["island_size"] == p.filter.vote_islands().to_string()
                    }
                    PARAM_NEIGHBOURS => method["neighbours_tried"] == value,
                    PARAM_PASSES => method["propagation.passes"] == value,
                    // The masks reach the plan's sources (`masks_act_in_depth`), not the method.
                    PARAM_MASKS => settings.masks == (value == "on"),
                    // Variant A+B names pass B with its values; variant A has none of them.
                    PARAM_VARIANT => {
                        p.variant().text() == value
                            && settings.variant.text() == value
                            && method.get("variant").map_or("a", String::as_str) == value
                            && method.contains_key("pass_b.weight") == (value == "a_b")
                    }
                    // The method also picks the kind of the pass A tasks (and so their keys).
                    PARAM_METHOD => {
                        p.method.text() == value
                            && method["kernel"] == p.method.kernel()
                            && PassATask::of(settings.method).id
                                == if value == "sweep" { "c05.pass_a" } else { "c05.propagate" }
                    }
                    _ => false,
                };
                assert!(reached, "{} = {value}", spec.key);
                // Every value is in the plan task's parameters.
                assert_eq!(settings.canonical().get(spec.key), Some(&value), "{} = {value}", spec.key);
                assert_eq!(
                    keys.insert(settings.canonical()),
                    value != spec.default,
                    "{} = {value}",
                    spec.key
                );
            }
        }
        // The strengths remove ever larger islands, off none.
        let islands: Vec<usize> = FilterStrength::ALL.iter().map(|s| s.vote_islands()).collect();
        assert!(islands[0] == 0 && islands.windows(2).all(|w| w[0] < w[1]), "{islands:?}");
    }
}
