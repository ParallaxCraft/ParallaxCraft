//! C3 orientation (MVP-C3; plans/fv/sparse.md §5 intro, §5.5, §5.6; plans/fv/jobs.md §4.4 row
//! "Orientation"). The tracks and verified pairs of C2 become oriented cameras: poses, one
//! calibration per sensor, tie points, components, the solution status, and the review records
//! (the product schema: [`parallaxcraft_artifact::orientation`]). The method is
//! `parallaxcraft-sfm` (the incremental engine) on `parallaxcraft-ba` (Levenberg–Marquardt with
//! the Schur complement on the points).
//!
//! # Tasks
//!
//! | Kind | Failure kind | Split | Output |
//! | --- | --- | --- | --- |
//! | `c03.plan` | required | one | the input of the method from the image list and the matches, the components of the accepted view graph, the adjustment groups ([`OrientPlan`], in the form of [`PLAN_SCHEMA`]) |
//! | `c03.reconstruct` | required; a chain of segments | one chain for each component of the view graph | a segment state ([`crate::stage::put_segment`]) of the reconstruction of the component: poses, its own calibration copy, points ([`parallaxcraft_sfm::ReconRecord`], with the growth state while the chain goes on, and the finished reconstructions of the starts before the current one) |
//! | `c03.links` | required | one, after every reconstruction chain | the link decision on the geometry built without the provisional links, and the check of the stationary candidates ([`parallaxcraft_sfm::link`]: the link-decision record; when it joined parts or tracks or checked candidates, the plan with its tracks built again and the parts after the joins; [`LinkOutput`]) |
//! | `c03.adjust` | required; a chain of segments | one chain for each adjustment group (of the parts after the joins, when the link task joined any) | a segment state: the state of the end sequence after a round, or inside the solve of a round ([`EndState`], [`parallaxcraft_sfm::SolveCut`]); at the end, converged and checked components, or the reason ([`GroupOutcome`]); the last segment also verifies again the ordinary links of a sensor whose calibration changed past the stated amount (it reads their stored candidates and verified pairs, [`again`]), tries the images that merged sub-models left without a pose ([`parallaxcraft_sfm::grow_after_end`]), runs the track extension with known poses on the published components (it reads their C1 feature sets), and the end sequence again on the tracks extended or added ([`parallaxcraft_sfm::adjust_after_end`]) |
//!
//! References (plans/fv/platform.md §3.4): a segment envelope needs its state; the link output
//! needs its joined plan and parts; a plan needs the blocks of its tracks; the review names a
//! continued orientation's base, and a component each camera's feature set, for provenance only.
//!
//! # Memory
//!
//! No task holds the tracks of the whole set (pxc-jp5z). The plan task reads the observations of
//! the matches as a stream and writes the tracks of its plan in blocks as they come ([`blocks`]);
//! of all of them it keeps the images of each track ([`TrackImages`]), which the partition, the
//! sizes and the tie-point ladders are counted from. A reconstruction or adjustment chain reads
//! the tracks of its own images ([`TrackSlice`]), block by block, so its memory follows its
//! component, sub-model or group ([`chain_memory`]). The link task works on one cluster at a
//! time of the components that share something ([`clusters`]), and holds the tracks and the
//! reconstructions of that one ([`links_memory`]); in the review mode, which joins no
//! sub-models, it holds one sub-model at a time and what they share ([`links_apart_memory`]). A
//! continued run holds the whole plan in each of them: its base has points of tracks all over
//! the set.
//!
//! # Chains
//!
//! Reconstruction and adjustment are chains of segments (plans/fv/jobs.md §4.3; sparse §5
//! "A reconstruction or adjustment segment ends with the chain statuses"). A reconstruction
//! segment is growth steps up to [`parallaxcraft_sfm::Params::growth_work_per_segment`] of work
//! (segment 1 also finds the start; where growth ends, the segment looks for a new start among
//! the images that growth did not reach, and goes on with it: each start gives a
//! component of its own, sparse §5.5 "Components"); it ends `continue`, `no_more_images`,
//! `stalled` (no valid first start), or
//! at the maximum length [`parallaxcraft_sfm::Params::growth_max_segments`] `maximum_length`,
//! with the images that still wait not oriented (`segment_limit`). An adjustment segment is one
//! round of the end sequence; where a solve of the group's size takes longer than about
//! [`SOLVE_SECONDS_PER_SEGMENT`], a segment ends inside it after a fixed number of attempted
//! steps (the task parameter `solve_steps`, from the size and the method, [`Adjustment::solve_steps`];
//! not a setting), and the next segment continues the solve from its stored state to the same
//! bits (pxc-zxvj); the chain's maximum length counts those segments ([`adjust_chain_max`]). The
//! chain ends `converged` (a settled set), `maximum_length` (the
//! last round published a set that did not settle), the solver's stop (`stalled`, `singular`,
//! `maximum_length`), or `stalled` (no publication). Each state holds what an equal
//! continuation needs, so a stop after any segment resumes to the product of a run with no
//! stop. A solve that does not converge is a valid end with its reason, never a task failure;
//! an interrupted solve is a task failure. The commit step reads only the end state of each
//! adjustment chain ([`chain_ends`]).
//!
//! # Parameters
//!
//! The step settings ([`Settings`], declared in [`crate::info::C03`]; plans/settings.md "C3"):
//! `terms`, the calibration terms to adjust for every sensor (not set: the saved term states);
//! `auto_terms`, whether step 2 of the observability test holds weak terms (`on`) or every free
//! term is estimated (`off`); `min_track_length`, the fewest support images of a published tie
//! point; `principal_point`, one principal point per sensor (`sensor`) or one per photo with
//! the focal length and distortion shared (`photo`). They are parameters of the plan task (its key) and reach the method through the
//! plan. `start` = `new` orients from the start calibrations of the image list; `continue`
//! makes the published orientation of the block (the stage's current product in the pinned
//! revision) an input of the plan task, which keeps its cameras whose image, feature set and
//! sensor did not change and orients the others on it ([`continued`]; plans/fv/sparse.md §5.5
//! "Continuing an orientation"); with no published orientation it plans what `new` plans.
//! `base` is a parameter of the link and adjustment tasks only (the reconstruction is the same
//! for both): `keep` holds the kept cameras, calibrations and points, `adjust` adjusts every
//! image from the base's values. Every other stated value is a versioned kernel parameter
//! ([`parallaxcraft_sfm::Params`], with its default) under [`KERNEL_VERSION`], written out in
//! the review record. `verify_again` turns the verification again after a calibration change on
//! ([`again`]; its stated amount is a kernel value). The seed is [`SEED`] mixed with the component's place in the view-graph
//! order. The method of the reduced camera system of each chain (factored, or matrix-free for a
//! problem whose factored estimate does not fit the node's memory: plans/fv/sparse.md §5.6 "The
//! large problem") is chosen at planning from the size of its component or group
//! ([`chain_memory`]) and is a parameter of its tasks (`reduced`); it is not a setting. A group
//! whose final adjustment fits by neither method with the whole tie-point set is adjusted with
//! a lower tie-point limit, the highest of its ladder that fits ([`reduce`], [`adjustment_for`];
//! plans/fv/sparse.md §5.6 "Fewer tie points for the large problem"), its other tracks
//! triangulated after it: a parameter of its adjustment task (`tie_limit`), reported in the
//! group's review, not a setting; with no rung that fits, the stage is refused before any chain
//! runs, with the memory it needs and what to change.
//!
//! # Product
//!
//! One payload for each published component and one review payload. Complete: a complete
//! inventory and matches, every eligible image oriented in one component with a settled
//! observation set, and calibrations whose valid region covers the image. Partial with its
//! limits otherwise. No published component: `no_valid_solution`, nothing is published.

pub mod again;
pub mod blocks;
pub mod continued;
pub mod reduce;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::{ContainerWriter, Head, ReferenceKind};
use parallaxcraft_artifact::matches::{
    CandidateMatch, Candidates, Critical, FeatureSet, FocalStart, LinkState, PairState,
    SupportKind as MatchSupport, Verified, VerifyOutcome,
};
use parallaxcraft_artifact::orientation::{
    AddedObservation, BorderReview, COMPONENT_KIND, COMPONENT_ROLE, Calibration, CalibrationReview, Camera,
    CameraReview, Component, ComponentReview, CovarianceRecord, ExtensionReview, GroupReview,
    LinkDecisionReview, LinkFit, LinkReview, MergeDecisionReview, NoStartReview, NotOriented,
    ObservationState, OpenLink, PRODUCT_VERSION, PartitionReview, REVIEW_KIND, REVIEW_ROLE, Residuals,
    Review, SensorChangeReview, SolveRecord, StartRecord, SubModelReview, TiePoint, TiePointReduction,
    TrackObservation, UnfitLens, VerifyAgainReview,
};
use parallaxcraft_artifact::product::{ItemTally, Limit, LocalEntity, ProductContent, RoleHash};
use parallaxcraft_artifact::schema::{ANY_SIZE, ChunkSpec, Schema};
use parallaxcraft_sfm::clusters::{self, Cluster, ClusterStore};
use parallaxcraft_sfm::end::{ComponentResult, GroupResult};
use parallaxcraft_sfm::extend::{ExtendRecord, ImageKeys, Key, KeySource};
use parallaxcraft_sfm::{
    EndState, ImageIn, LinkIn, LinkMatch, ObsIn, PairIn, Params, PointRecord, ReconRecord, ReducedMethod,
    RoundEnd, SegmentEnd, SensorIn, SensorStart, SfmInput, SupportKind, TrackImages, TrackIn, TrackSlice,
    WaitMatch, WaitingIn,
};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET, TempScope};
use parallaxcraft_types::sensor::{FrameTerm, FrameTermStates, StartSource, TermState};
use parallaxcraft_types::{
    ChainStatus, ContentHash, FrameStatus, ImageId, LocalId, Pose, Resources, SensorId, SolutionStatus,
};
use serde::{Deserialize, Serialize};

use super::c01_ingest::{Inventory, read_inventory};
use super::c02_match::{MatchesTable, read_matches_table};
use super::method_values;
use crate::info::{
    AUTO_TERMS, BASE, BASE_ADJUST, BASE_KEEP, C03 as INFO, FOCAL_LENGTH, FOCAL_LENGTH_PRIOR,
    GLOBAL_ADJUSTMENT, MIN_TRACK_LENGTH, PARTITION, PRINCIPAL_POINT, START, START_CONTINUE, SUBMODEL_SIZE,
    TERM_WORDS, TERMS, VERIFY_AGAIN, word_set,
};
use crate::sizing::Room;
use crate::stage::{
    Assembled, ChainEnd, Names, Planned, PlannedTask, StageError, StageInfo, StageInputs, StagePackage,
    chain_ends, get_json, put_json, put_segment, read_segment,
};
use crate::task::{KindInfo, TaskEnv, TaskFailure, TaskInput, TaskKind};
use crate::workflow::TIE_POINT_LIMIT;
use blocks::{Block, BlockWriter};

/// The version of the three kinds: the method of `parallaxcraft-sfm`, its parameters, and the
/// checks. Raise it when any of them changes.
pub const KERNEL_VERSION: u32 = 49;
/// The reservation of a segment of either chain: its poses, points and solves run side by side,
/// with the same result on any number of threads, so it declares the whole node
/// ([`Resources::TASK_PARALLEL`]; plans/fv/platform.md §3.10 rule 4). The chains of a block of
/// many components still run beside each other: each starts on a quarter of the node when the
/// rest is taken (pxc-0qk1). A fixed 16 slots, chosen on phone-28 for those blocks (pxc-kao0),
/// held one chain alone on gopro-415 to 7.3 of 32 cores (pxc-ooow).
const CHAIN_RESOURCES: Resources = Resources::TASK_PARALLEL;
/// The parts of [`chain_memory`]: the runner process, its threads and the plan's header; per
/// observation of the plan that the task reads ([`blocks`]: its tracks, the method's indices over
/// them), those of its part, of its cluster in the link task, or all of them in a continued run;
/// then per observation and per point of the task's own component, group or block. Measured on
/// fresh runners, one task each, replaying the recorded tasks of kept runs (pxc-g2jn), where every
/// task read the whole plan: fullframe-2047 at 1/4 (a plan of 9.41 M observations; a
/// reconstruction of 5 images peaked at 971 MiB, nearly all of it the plan; the first round of
/// the end sequence of 2,047 images, 9.34 M observations and 1.60 M points, at 7,556 MiB, the
/// largest round of the run at 9,042 MiB), phone-42-checker at 1/4 (195 k observations and 34 k
/// points: 244 MiB at most) and phone-28 at 1/4 (60 MiB).
const CHAIN_MEMORY_BASE: u64 = 256 << 20;
const CHAIN_MEMORY_PER_PLAN_OBSERVATION: u64 = 128;
const CHAIN_MEMORY_PER_OBSERVATION: u64 = 768;
const CHAIN_MEMORY_PER_POINT: u64 = 1024;
/// The copies of the factor of the reduced system that a task holds at once with the factored
/// method: the end sequence keeps the rows of its check system and their factor, and a component
/// checked on its own beside it has its rows, their factor and the shifted copy of its rank proof.
/// A solve holds one.
const FACTOR_COPIES: u64 = 5;
/// The most unknowns of an image (its pose, its own principal point and focal length) and of a
/// sensor (every term free).
const IMAGE_UNKNOWNS: usize = 6 + 2 + 1;
const SENSOR_UNKNOWNS: usize = FrameTerm::ALL.len();
/// Per observation and per point of the parts that the link task holds at once
/// ([`links_memory`]): fullframe-2047 at 1/4 (9.41 M observations, 1.57 M points, the plan of
/// 9.41 M) peaked at 3,244 MiB, phone-42-checker at 45 MiB (pxc-g2jn).
const LINKS_MEMORY_PER_OBSERVATION: u64 = 256;
const LINKS_MEMORY_PER_POINT: u64 = 512;
/// Per observation of the whole plan, of which the link task keeps the images of each track for
/// the plan after a merge or a join: 5 bytes and those of the track ([`TrackImages`]), twice
/// while they are put in order.
const LINKS_MEMORY_PER_SET_OBSERVATION: u64 = 16;
/// The parts of [`links_apart_memory`]. Per observation and per point of the sub-model that the
/// link task of the review mode holds: the fit to the one calibration takes the most. Measured
/// on generated flights (pxc-l3tw): a largest sub-model of 1.01 M observations and 0.23 M points
/// (13.03 M observations in 14 sub-models) peaked at 696 MiB, one of 2.38 M and 0.52 M at 1,465
/// MiB, 589 bytes an observation between them with its points.
const LINKS_APART_MEMORY_PER_OBSERVATION: u64 = 640;
const LINKS_APART_MEMORY_PER_POINT: u64 = 512;
/// Per track that two sub-models share: its point in both with its tolerance, 112 bytes each,
/// and its place in the lists of the border.
const LINKS_APART_MEMORY_PER_SHARED_TRACK: u64 = 256;
/// Per observation of the whole plan, while the plan of the parts is made: 438 MiB of the process
/// for 13.03 M observations.
const LINKS_APART_MEMORY_PER_SET_OBSERVATION: u64 = 32;
/// The parts of the reservation of the plan task ([`PlanTask`]): the process with a block of the
/// plan being written, and per observation of the matches, which pass through it, what it keeps
/// of them: the header of the matches with its pairs, the spans of the tracks, and the images of
/// the tracks of the plan ([`TrackImages`]). Measured (pxc-jp5z): gopro-415 (2.43 M observations
/// in the matches) 149 MiB, 185 copies of phone-28 side by side (13.07 M) 456 MiB. A continued
/// run holds its tracks too: as measured when every plan task held them (pxc-g2jn;
/// fullframe-2047 at 1/4, 14.19 M observations in the matches, 1,692 MiB).
const PLAN_MEMORY_BASE: u64 = 128 << 20;
const PLAN_MEMORY_PER_OBSERVATION: u64 = 40;
const PLAN_MEMORY_PER_OBSERVATION_CONTINUED: u64 = 144;
/// Per image of the matrix-free method ([`chain_memory`]): its part of the preconditioner's
/// clusters (a dense factor for a group of 8 images with four neighbours each, at most 40
/// images of eight unknowns: 102 kB an image when no two share a neighbour) and of its coarse
/// system (the sparse rows of the groups, held up to 64 times while they are summed: 40 kB on
/// a generated block of 600 images, more on a larger one); the diagonal block of its camera and
/// that block's factor, its place in the node lists, and its part of the vectors of the inner
/// solves and of the rank check (about forty vectors of the reduced system: 4 kB). Stated from
/// the sizes of the method's arrays (pxc-773z, pxc-78m3).
const CHAIN_MEMORY_PER_IMAGE_FREE: u64 = 256 << 10;
/// The internal trial switch of the method of the reduced system (pxc-773z, M2-09): set to
/// `matrix_free`, the chains use the matrix-free method also where the factored one fits the
/// budget. It is in the keys through the tasks' `reduced` parameter; production runs never set
/// it: the method is chosen by the memory budget ([`reduced_for`]), and it is not a setting.
pub const TRIAL_REDUCED_ENV: &str = "PXC_TRIAL_REDUCED";
/// The internal trial switch of the fewer tie points of the final adjustment (pxc-1ifc): set to
/// a limit, every group's adjustment uses the highest rung of its ladder at or below it
/// ([`reduce`]) also where the whole set fits the budget. In the keys through the adjustment
/// tasks' `tie_limit` parameter; production runs never set it (the budget chooses,
/// [`adjustment_for`]), and it is not a setting.
pub const TRIAL_TIE_LIMIT_ENV: &str = "PXC_TRIAL_TIE_LIMIT";
/// The internal trial switch of the cut of the adjustment solves (pxc-zxvj): set to a number of
/// attempted steps, every adjustment chain ends a segment after that many steps of a solve also
/// where a whole solve fits its time ([`Adjustment::solve_steps`]). In the keys through the
/// tasks' `solve_steps` parameter; production runs never set it, and it is not a setting.
pub const TRIAL_SOLVE_STEPS_ENV: &str = "PXC_TRIAL_SOLVE_STEPS";
/// Per point and per observation of the whole tie-point set of a group whose adjustment uses
/// fewer ([`reduced_chain_memory`]): what every segment holds beside the reduced problem (the
/// reconstructions of the group as read, the published points and their review, the outcome
/// written at the end). Stated from the sizes of those records (about half of the measured
/// [`CHAIN_MEMORY_PER_POINT`], which also holds the point's part of the solve), checked on a run
/// (pxc-1ifc).
const HELD_MEMORY_PER_POINT: u64 = 512;
const HELD_MEMORY_PER_OBSERVATION: u64 = 32;
/// The run seed of the reconstructions.
pub const SEED: u64 = 0x6333_6f72_6965_6e74;

const PLAN_KIND: &str = "c03.plan";
const LINKS_KIND: &str = "c03.links";
const RECONSTRUCTION_KIND: &str = "c03.reconstruction";
const GROUP_KIND: &str = "c03.group";
const END_KIND: &str = "c03.end";

const PLAN_HEADER: u32 = 1;
const PLAN_BLOCKS: u32 = 2;
const PLAN_BASE_POINTS: u32 = 4;
const PLAN_BASE_SUPPORT: u32 = 5;
const PLAN_KEPT: u32 = 6;
const PLAN_AGAIN: u32 = 7;
const PLAN_BASE_POINT_LEN: usize = 36;
const PLAN_BASE_SUPPORT_LEN: usize = 4;
const PLAN_KEPT_LEN: usize = 12;

const fn plan_chunk(id: u32, name: &'static str, element_size: Option<u64>) -> ChunkSpec {
    let max_elements = if element_size.is_some() { ANY_SIZE } else { 1 };
    ChunkSpec { id, name, required: true, max_elements, max_bytes: ANY_SIZE, element_size }
}

/// The container of an [`OrientPlan`] ([`put_plan`], [`StoredPlan`]): the plan in canonical JSON
/// with no tracks, then the arrays of a continued plan and of the verification again. Its tracks
/// are in containers of their own that it names ([`blocks`]): almost all of a plan is tracks (on
/// 415 photos they were 593 of the 595 MB of a plan in JSON alone, pxc-h2x3), and a task reads
/// those of its own part.
///
/// | Chunk | One element (little-endian) |
/// | --- | --- |
/// | `blocks` | the blocks of the tracks ([`blocks::Block`]): name 32 bytes, tracks and observations `u64` |
/// | `base_points` | the base points of a continued plan ([`parallaxcraft_sfm::BasePoint`]): place of its component in the base input `u32`, track `u32`, number of support images `u32`, x, y, z `f64` |
/// | `base_support` | image `u32`, by base point, in the order of its support |
/// | `kept` | the kept points ([`continued::KeptPoint`]): base component id `u32`, place in its points `u32`, track `u32` |
/// | `again` | the links of the verification again ([`again::AgainPair`]): images a, b `u32`, candidates and verified pair 32 bytes each |
pub const PLAN_SCHEMA: Schema = Schema {
    kind: PLAN_KIND,
    version: 6,
    chunks: &[
        plan_chunk(PLAN_HEADER, "plan", None),
        plan_chunk(PLAN_BLOCKS, "blocks", Some(Block::LEN as u64)),
        plan_chunk(PLAN_BASE_POINTS, "base_points", Some(PLAN_BASE_POINT_LEN as u64)),
        plan_chunk(PLAN_BASE_SUPPORT, "base_support", Some(PLAN_BASE_SUPPORT_LEN as u64)),
        plan_chunk(PLAN_KEPT, "kept", Some(PLAN_KEPT_LEN as u64)),
        plan_chunk(PLAN_AGAIN, "again", Some(again::PAIR_LEN as u64)),
    ],
    max_references: ANY_SIZE,
    record_order: "blocks as they were written",
};

/// An image of the plan: the local index of the method is its place in `OrientPlan::images`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanImage {
    pub id: ImageId,
    pub content: ContentHash,
    pub sensor: SensorId,
    pub width: u32,
    pub height: u32,
    /// Its C1 feature set, which the track extension reads ([`PlanKeys`]); absent when the
    /// matches have none for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<ContentHash>,
}

/// The C1 key points of the images of a plan, read from the store for the track extension
/// ([`parallaxcraft_sfm::extend`]).
#[derive(Debug)]
pub struct PlanKeys<'a> {
    pub store: &'a dyn ArtifactStore,
    pub images: &'a [PlanImage],
}

impl KeySource for PlanKeys<'_> {
    fn keys(&self, image: u32) -> Result<Option<ImageKeys>, String> {
        let Some(name) = self.images.get(image as usize).and_then(|i| i.features) else { return Ok(None) };
        let bytes = self.store.get(&name, &READ_BUDGET).map_err(|e| format!("{name}: {e}"))?;
        let set = FeatureSet::decode(&bytes, &name, &READ_BUDGET).map_err(|e| format!("{name}: {e}"))?;
        let keys = set
            .keypoints
            .iter()
            .map(|k| Key {
                pixel: [k.x, k.y],
                sigma: k.sigma,
                orientation: k.orientation,
                location: k.location,
            })
            .collect();
        Ok(Some(ImageKeys { keys, descriptors: set.descriptors }))
    }
}

/// The output of `c03.plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrientPlan {
    pub params: Params,
    /// The input of the method, with local image and sensor indices. Its tracks are those of the
    /// tie-point selection, and the stationary candidates: the method reads no other. They are
    /// stored apart from this header ([`blocks`]).
    pub input: SfmInput,
    /// The eligible images, by id.
    pub images: Vec<PlanImage>,
    /// The sensors, by local index.
    pub sensors: Vec<SensorId>,
    /// The components of the accepted view graph (local image indices).
    pub components: Vec<Vec<u32>>,
    /// The adjustment groups (component indices).
    pub groups: Vec<Vec<usize>>,
    /// The size of each component: what the memory of its tasks is counted from.
    pub sizes: Vec<ComponentSize>,
    /// The partition of each component into overlapping sub-models (plans/fv/sparse.md §5.5
    /// "Partition and merge"), when a component is cut or the review mode is on; empty, each
    /// component is one reconstruction chain.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub partitions: Vec<parallaxcraft_sfm::Partition>,
    /// The size of each sub-model, in the order of the components and their sub-models.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub submodel_sizes: Vec<ComponentSize>,
    /// The sub-model that held each image as its own (local index, sub-model in the order of
    /// the components and their sub-models), in a plan that the link task built again after a
    /// merge (which has no partition): the partition borders of [`reduce`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub submodel_of: Vec<(u32, u32)>,
    /// The ladder of lower tie-point limits of each group's adjustment ([`reduce::ladder`]):
    /// empty when no group has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reductions: Vec<Vec<reduce::Rung>>,
    /// The observations that the adjustment of each group reads ([`TrackSlice::adjustment`]).
    pub group_reads: Vec<u64>,
    /// The clusters of images that share nothing ([`clusters::clusters`]): the link task holds
    /// one at a time. None in a plan that it built again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clusters: Vec<Cluster>,
    /// Images that no task orients, with the reason (local index).
    pub not_oriented: Vec<(u32, String)>,
    /// The limits of the inputs, passed on.
    pub upstream: Vec<Limit>,
    /// An input is partial.
    pub upstream_partial: bool,
    /// What the plan task decided about the base of a continued orientation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<continued::Continuation>,
    /// The kept points of a continued orientation (stored apart from the header, like the
    /// tracks).
    #[serde(skip)]
    pub kept: Vec<continued::KeptPoint>,
    /// The verification again after a calibration change ([`again`]; step setting
    /// `verify_again`): what it reads of the matches product; `None` when the setting is off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub again: Option<again::AgainPlan>,
    /// The ordinary accepted links that it verifies again (stored apart from the header).
    #[serde(skip)]
    pub again_pairs: Vec<again::AgainPair>,
}

impl OrientPlan {
    /// The images of each reconstruction chain: the sub-models when the plan has a partition,
    /// else the components.
    pub fn units(&self) -> Vec<Vec<u32>> {
        if self.partitions.is_empty() {
            return self.components.clone();
        }
        self.partitions
            .iter()
            .flat_map(|p| p.submodels.iter().map(|m| m.images().into_iter().collect()))
            .collect()
    }

    /// The size of each reconstruction chain, in the order of [`OrientPlan::units`].
    pub fn unit_sizes(&self) -> &[ComponentSize] {
        if self.partitions.is_empty() { &self.sizes } else { &self.submodel_sizes }
    }

    /// The sub-model that holds each image as its own: from the partition, else as the link task
    /// kept it ([`OrientPlan::submodel_of`]).
    pub fn primary_submodels(&self) -> BTreeMap<u32, u32> {
        if self.partitions.is_empty() {
            return self.submodel_of.iter().copied().collect();
        }
        let mut out = BTreeMap::new();
        let mut next = 0u32;
        for p in &self.partitions {
            for m in &p.submodels {
                out.extend(m.core.iter().map(|&i| (i, next)));
                next += 1;
            }
        }
        out
    }

    /// The cluster that needs the most memory in the link task: the number of its reconstruction
    /// chains, the sum of their sizes, and the observations of its tracks.
    fn largest_cluster(&self) -> (usize, ComponentSize, u64) {
        let of: HashMap<u32, usize> = self
            .clusters
            .iter()
            .enumerate()
            .flat_map(|(c, x)| x.images.iter().map(move |i| (*i, c)))
            .collect();
        let mut sums: Vec<(usize, ComponentSize, u64)> =
            self.clusters.iter().map(|c| (0, ComponentSize::default(), c.observations)).collect();
        for (images, size) in self.units().iter().zip(self.unit_sizes()) {
            let cluster = images.first().and_then(|i| of.get(i)).and_then(|c| sums.get_mut(*c));
            if let Some((units, sum, _)) = cluster {
                *units += 1;
                *sum = sum.add(*size);
            }
        }
        sums.into_iter().max_by_key(|&(_, size, read)| links_memory(size, read, 0)).unwrap_or_default()
    }

    /// Whether the link task goes over the sub-models one at a time: the review mode, which joins
    /// none ([`clusters`]).
    fn links_apart(&self) -> bool {
        !self.params.global_adjustment && !self.partitions.is_empty() && self.input.base.is_none()
    }

    /// The sub-model that needs the most memory in the link task of the review mode, and the
    /// tracks that sub-models share, over all borders ([`links_apart_memory`]).
    fn largest_chain(&self) -> (ComponentSize, u64) {
        let largest = self.unit_sizes().iter().copied().max_by_key(|s| links_apart_memory(*s, 0, 0));
        let borders = self.partitions.iter().flat_map(|p| &p.borders);
        (largest.unwrap_or_default(), borders.map(|b| u64::from(b.tracks)).sum())
    }

    /// The images of a group.
    pub fn group_images(&self, g: usize) -> BTreeSet<u32> {
        let members = self.groups.get(g).map_or(&[][..], Vec::as_slice);
        members.iter().filter_map(|&k| self.components.get(k)).flatten().copied().collect()
    }

    /// The tracks of a group in the order of the reduction ([`reduce`]), from those of the plan
    /// or of the group's slice.
    pub fn group_tracks<'a>(&self, tracks: &'a TrackImages, g: usize) -> reduce::GroupTracks<'a> {
        reduce::GroupTracks::new(&self.input.images, tracks, &self.group_images(g), &self.primary_submodels())
    }

    /// What the adjustment of each group reads and may leave out, from the tracks of the plan:
    /// its ladder ([`OrientPlan::reductions`]; none when no group has one) and the observations
    /// of its slice ([`OrientPlan::group_reads`]).
    pub fn plan_groups(&mut self, tracks: &TrackImages) {
        let ladders: Vec<Vec<reduce::Rung>> =
            (0..self.groups.len()).map(|g| reduce::ladder(&self.group_tracks(tracks, g))).collect();
        self.reductions = if ladders.iter().all(Vec::is_empty) { vec![] } else { ladders };
        // The groups of each image: more than one for a copy in the sub-model review mode.
        let mut groups_of: Vec<Vec<usize>> = vec![vec![]; self.input.images.len()];
        for g in 0..self.groups.len() {
            for i in self.group_images(g) {
                if let Some(of) = groups_of.get_mut(i as usize) {
                    of.push(g);
                }
            }
        }
        self.group_reads = vec![0; self.groups.len()];
        let mut seen: Vec<usize> = Vec::new();
        for t in tracks.iter() {
            seen.clear();
            seen.extend(t.images.iter().filter_map(|i| groups_of.get(*i as usize)).flatten());
            seen.sort_unstable();
            seen.dedup();
            for &g in &seen {
                self.group_reads[g] += t.images.len() as u64;
            }
        }
    }
}

fn plan_error(detail: impl std::fmt::Display) -> TaskFailure {
    TaskFailure::Error { code: "encode".into(), detail: format!("the orientation plan: {detail}") }
}

/// Writes a plan, in the form of [`PLAN_SCHEMA`], whose tracks are in `blocks`.
fn put_plan(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    mut plan: OrientPlan,
    blocks: &[Block],
) -> Result<ContentHash, TaskFailure> {
    let (mut base_points, mut base_support) = (Vec::new(), Vec::new());
    let (mut points, mut support) = (0u64, 0u64);
    for (c, comp) in plan.input.base.iter_mut().flat_map(|b| b.components.iter_mut()).enumerate() {
        for p in std::mem::take(&mut comp.changed) {
            let len = u32::try_from(p.support.len()).map_err(plan_error)?;
            base_points.extend_from_slice(&(c as u32).to_le_bytes());
            base_points.extend_from_slice(&p.track.to_le_bytes());
            base_points.extend_from_slice(&len.to_le_bytes());
            for v in p.x {
                base_points.extend_from_slice(&v.to_le_bytes());
            }
            for i in &p.support {
                base_support.extend_from_slice(&i.to_le_bytes());
            }
            points += 1;
            support += u64::from(len);
        }
    }
    let kept = std::mem::take(&mut plan.kept);
    let mut kept_bytes = Vec::with_capacity(kept.len() * PLAN_KEPT_LEN);
    for k in &kept {
        for v in [k.component, k.point, k.track] {
            kept_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let again_pairs = std::mem::take(&mut plan.again_pairs);
    let header = parallaxcraft_types::canonical::to_canonical_json(&plan).map_err(plan_error)?;
    let mut w = ContainerWriter::new(PLAN_KIND, PLAN_SCHEMA.version).map_err(plan_error)?;
    for b in blocks {
        w.reference(b.name, ReferenceKind::NeedsBytes);
    }
    w.chunk(PLAN_HEADER, 1, header)
        .and_then(|w| w.chunk(PLAN_BLOCKS, blocks.len() as u64, Block::encode(blocks)))
        .and_then(|w| w.chunk(PLAN_BASE_POINTS, points, base_points))
        .and_then(|w| w.chunk(PLAN_BASE_SUPPORT, support, base_support))
        .and_then(|w| w.chunk(PLAN_KEPT, kept.len() as u64, kept_bytes))
        .and_then(|w| w.chunk(PLAN_AGAIN, again_pairs.len() as u64, again::encode_pairs(&again_pairs)))
        .map_err(plan_error)?;
    let (_, bytes) = w.finish().map_err(plan_error)?;
    Ok(store.put(scope, &bytes, NameRule::Container)?.name)
}

/// A stored plan without its tracks: all that the planning and the product of the stage read,
/// and from where a task reads the tracks of its part ([`StoredPlan::read`]).
#[derive(Clone, Debug)]
pub struct StoredPlan {
    pub plan: OrientPlan,
    name: ContentHash,
    head: Head,
    blocks: Vec<Block>,
}

impl StoredPlan {
    pub fn open(store: &dyn ArtifactStore, name: &ContentHash) -> Result<Self, TaskFailure> {
        let bad = |e: String| wrong_input(format!("the plan {name}: {e}"));
        let head = store.head(name, &READ_BUDGET)?;
        PLAN_SCHEMA.check_head(&head).map_err(|e| bad(e.to_string()))?;
        let json = store.chunk(name, &head, PLAN_HEADER, &READ_BUDGET)?;
        let blocks = Block::decode(&store.chunk(name, &head, PLAN_BLOCKS, &READ_BUDGET)?);
        let plan = serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
        Ok(Self { plan, name: *name, head, blocks })
    }

    /// The observations of all its tracks.
    pub fn observations(&self) -> u64 {
        self.blocks.iter().map(|b| b.observations).sum()
    }

    /// The plan with the tracks of `slice` and all else that it stores, checked.
    pub fn read(mut self, store: &dyn ArtifactStore, slice: &TrackSlice) -> Result<OrientPlan, TaskFailure> {
        self.read_arrays(store)?;
        self.plan.input.tracks = blocks::read_tracks(store, &self.blocks, slice)?;
        Ok(self.plan)
    }

    /// Fills the plan with all that it stores beside its header but the tracks.
    fn read_arrays(&mut self, store: &dyn ArtifactStore) -> Result<(), TaskFailure> {
        self.plan.kept = self.kept(store)?;
        self.plan.again_pairs = again::decode_pairs(&self.chunk(store, PLAN_AGAIN)?);
        self.read_base_points(store)
    }

    fn chunk(&self, store: &dyn ArtifactStore, id: u32) -> Result<Vec<u8>, TaskFailure> {
        Ok(store.chunk(&self.name, &self.head, id, &READ_BUDGET)?)
    }

    fn read_base_points(&mut self, store: &dyn ArtifactStore) -> Result<(), TaskFailure> {
        let Some(mut base) = self.plan.input.base.take() else { return Ok(()) };
        let bad = |e: String| wrong_input(format!("the plan {}: {e}", self.name));
        let points = self.chunk(store, PLAN_BASE_POINTS)?;
        let support = self.chunk(store, PLAN_BASE_SUPPORT)?;
        let mut rest = support.as_chunks::<PLAN_BASE_SUPPORT_LEN>().0.iter().map(|w| u32::from_le_bytes(*w));
        for record in points.as_chunks::<PLAN_BASE_POINT_LEN>().0 {
            let [c, track, len] = words(&record[..12]);
            let f =
                |k: usize| f64::from_le_bytes(record[12 + 8 * k..20 + 8 * k].try_into().unwrap_or_default());
            let support: Vec<u32> = rest.by_ref().take(len as usize).collect();
            let comp = base
                .components
                .get_mut(c as usize)
                .ok_or_else(|| bad("a base point of no component".into()))?;
            if support.len() != len as usize {
                return Err(bad(format!("base point {track} is longer than the support")));
            }
            comp.changed.push(parallaxcraft_sfm::BasePoint { track, x: [f(0), f(1), f(2)], support });
        }
        self.plan.input.base = Some(base);
        Ok(())
    }

    /// The kept points of a continued plan.
    fn kept(&self, store: &dyn ArtifactStore) -> Result<Vec<continued::KeptPoint>, TaskFailure> {
        let kept = self.chunk(store, PLAN_KEPT)?;
        Ok(kept
            .as_chunks::<PLAN_KEPT_LEN>()
            .0
            .iter()
            .map(|r| {
                let [component, point, track] = words(r);
                continued::KeptPoint { component, point, track }
            })
            .collect())
    }

    /// The observations that the reconstruction chain of a component or sub-model of this size
    /// reads ([`StoredPlan::growth_slice`]).
    fn growth_reads(&self, size: ComponentSize) -> u64 {
        if self.plan.input.base.is_some() { self.observations() } else { size.observations }
    }

    /// The observations that the adjustment of group `g` reads ([`StoredPlan::group_slice`]).
    fn group_reads(&self, g: usize) -> u64 {
        let own = self.plan.group_reads.get(g).copied().filter(|_| self.plan.input.base.is_none());
        own.unwrap_or_else(|| self.observations())
    }

    /// The tracks that the reconstruction chain of `images` reads. A continued plan is read
    /// whole by every chain: its base holds points of tracks all over the set.
    fn growth_slice(&self, images: &BTreeSet<u32>) -> TrackSlice {
        if self.plan.input.base.is_some() { TrackSlice::whole() } else { TrackSlice::growth(images) }
    }

    /// The tracks that the adjustment of the group of `images` reads.
    fn group_slice(&self, images: &BTreeSet<u32>) -> TrackSlice {
        if self.plan.input.base.is_some() { TrackSlice::whole() } else { TrackSlice::adjustment(images) }
    }
}

/// The little-endian 32-bit words of a record.
fn words<const N: usize>(record: &[u8]) -> [u32; N] {
    let mut out = [0; N];
    for (w, b) in out.iter_mut().zip(record.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*b);
    }
    out
}

const STATE_HEADER: u32 = 1;
const STATE_COUNTS: u32 = 2;
const STATE_POINTS: u32 = 3;
const STATE_ACTIVE: u32 = 4;
const STATE_KEPT_OUT: u32 = 5;
const STATE_REFUSED: u32 = 6;
const STATE_PASSED: u32 = 7;
const STATE_COUNT_LEN: usize = 8;
const STATE_POINT_LEN: usize = 40;
const STATE_ACTIVE_LEN: usize = 4;
/// An element of a pair chunk ([`pair_chunk`]): two `u32`.
const STATE_PAIR_LEN: usize = 8;

/// The chunks of a state container ([`put_state`]): the state in canonical JSON with no
/// points, then the points of each of its point lists as arrays.
///
/// | Chunk | One element (little-endian) |
/// | --- | --- |
/// | `counts` | the number of points of one list `u64`, in the order of the lists |
/// | `points` | track `u32`, component `u32`, number of active images `u32`, on `u32` (0 or 1), x, y, z `f64` |
/// | `active` | image `u32`, by point, in the order of its active set |
/// | `kept_out` | track `u32`, image `u32` (the end state only) |
/// | `refused` | track index `u32`, component `u32`: the tracks whose triangulation the last revival of growth refused ([`parallaxcraft_sfm::GrowthState::refused`]; a reconstruction state only) |
/// | `passed` | track `u32`, image `u32`: the observations that passed the check of the round before a solve that a segment cut ([`parallaxcraft_sfm::SolveCut::passed`]; the end state only, empty with no cut) |
const STATE_CHUNKS: [ChunkSpec; 7] = [
    plan_chunk(STATE_HEADER, "state", None),
    plan_chunk(STATE_COUNTS, "counts", Some(STATE_COUNT_LEN as u64)),
    plan_chunk(STATE_POINTS, "points", Some(STATE_POINT_LEN as u64)),
    plan_chunk(STATE_ACTIVE, "active", Some(STATE_ACTIVE_LEN as u64)),
    plan_chunk(STATE_KEPT_OUT, "kept_out", Some(STATE_PAIR_LEN as u64)),
    plan_chunk(STATE_REFUSED, "refused", Some(STATE_PAIR_LEN as u64)),
    plan_chunk(STATE_PASSED, "passed", Some(STATE_PAIR_LEN as u64)),
];

/// The state of a reconstruction segment ([`ReconRecord`]); its point lists are those of the
/// record, then of each earlier start, depth first. Every task of the chain reads the one
/// before (pxc-m3zo: 22 MB of JSON a state on 415 photos, a JSON read of a million points
/// several times its size); the refused tracks of the growth state are an array too (pxc-b6wg:
/// 440,000 of them a state on fullframe-2047).
pub const RECONSTRUCTION_SCHEMA: Schema = Schema {
    kind: RECONSTRUCTION_KIND,
    version: 3,
    chunks: &[STATE_CHUNKS[0], STATE_CHUNKS[1], STATE_CHUNKS[2], STATE_CHUNKS[3], STATE_CHUNKS[5]],
    max_references: 0,
    record_order: "point lists depth first: a record, then its earlier starts; points in the order of the list; refused tracks in ascending order",
};

/// The state of the end sequence between two segments ([`EndState`]): its point list, and the
/// points of a cut solve as a second list when it has one ([`parallaxcraft_sfm::SolveCut`]);
/// the observations kept out, and those that passed the check before a cut solve.
pub const END_SCHEMA: Schema = Schema {
    kind: END_KIND,
    version: 3,
    chunks: &[
        STATE_CHUNKS[0],
        STATE_CHUNKS[1],
        STATE_CHUNKS[2],
        STATE_CHUNKS[3],
        STATE_CHUNKS[4],
        STATE_CHUNKS[6],
    ],
    max_references: 0,
    record_order: "points in the order of the state, then those of the cut solve in the order of its problem; kept-out and passed observations in the order of the state",
};

/// The outcome of a group's end sequence ([`GroupOutcome`]): the point lists of its
/// reconstruction records, each depth first, in the order of the records.
pub const GROUP_SCHEMA: Schema = Schema {
    kind: GROUP_KIND,
    version: 2,
    chunks: &[STATE_CHUNKS[0], STATE_CHUNKS[1], STATE_CHUNKS[2], STATE_CHUNKS[3]],
    max_references: 0,
    record_order: "point lists of each record depth first, records in order; points in the order of the list",
};

/// The point lists of a state as arrays.
#[derive(Default)]
struct PointArrays {
    counts: Vec<u8>,
    points: Vec<u8>,
    active: Vec<u8>,
    lists: u64,
    total: u64,
    active_total: u64,
}

impl PointArrays {
    fn push(&mut self, list: Vec<PointRecord>) -> Result<(), TaskFailure> {
        self.counts.extend_from_slice(&(list.len() as u64).to_le_bytes());
        self.lists += 1;
        for p in list {
            let component = u32::try_from(p.component).map_err(state_error)?;
            let active = u32::try_from(p.active.len()).map_err(state_error)?;
            for w in [p.track, component, active, u32::from(p.on)] {
                self.points.extend_from_slice(&w.to_le_bytes());
            }
            for v in p.x {
                self.points.extend_from_slice(&v.to_le_bytes());
            }
            for i in p.active {
                self.active.extend_from_slice(&i.to_le_bytes());
            }
            self.total += 1;
            self.active_total += u64::from(active);
        }
        Ok(())
    }

    /// Takes the point lists of a record and its earlier starts, depth first.
    fn push_record(&mut self, r: &mut ReconRecord) -> Result<(), TaskFailure> {
        self.push(std::mem::take(&mut r.points))?;
        for e in &mut r.earlier {
            self.push_record(e)?;
        }
        Ok(())
    }
}

/// Reads the point lists of a state, in order.
struct PointLists<'a> {
    counts: std::slice::Iter<'a, [u8; STATE_COUNT_LEN]>,
    points: std::slice::Iter<'a, [u8; STATE_POINT_LEN]>,
    active: std::slice::Iter<'a, [u8; STATE_ACTIVE_LEN]>,
}

impl PointLists<'_> {
    fn next_list(&mut self) -> Result<Vec<PointRecord>, String> {
        let count = self.counts.next().ok_or("fewer point lists than the state has")?;
        let count = u64::from_le_bytes(*count) as usize;
        if count > self.points.len() {
            return Err("a point list is longer than the points".into());
        }
        let mut out = Vec::with_capacity(count);
        for p in self.points.by_ref().take(count) {
            let [track, component, active, on] = words::<4>(&p[..16]);
            let x: [f64; 3] = std::array::from_fn(|k| {
                f64::from_le_bytes(p[16 + 8 * k..24 + 8 * k].try_into().unwrap_or([0; 8]))
            });
            if active as usize > self.active.len() || on > 1 {
                return Err(format!("point of track {track}: a bad record"));
            }
            let active = self.active.by_ref().take(active as usize).map(|b| u32::from_le_bytes(*b)).collect();
            out.push(PointRecord { track, component: component as usize, x, active, on: on == 1 });
        }
        Ok(out)
    }

    fn fill_record(&mut self, r: &mut ReconRecord) -> Result<(), String> {
        r.points = self.next_list()?;
        for e in &mut r.earlier {
            self.fill_record(e)?;
        }
        Ok(())
    }

    /// Every element was read.
    fn finish(&self) -> Result<(), String> {
        if self.counts.len() + self.points.len() + self.active.len() == 0 {
            Ok(())
        } else {
            Err("elements of no point list".into())
        }
    }
}

fn state_error(detail: impl std::fmt::Display) -> TaskFailure {
    TaskFailure::Error { code: "encode".into(), detail: format!("a C3 state: {detail}") }
}

/// The chunk of pairs of a state schema: the kept-out observations of an end state, or the
/// refused tracks of a reconstruction state.
fn pair_chunks(schema: &Schema) -> Vec<u32> {
    let pairs = [STATE_KEPT_OUT, STATE_REFUSED, STATE_PASSED];
    schema.chunks.iter().map(|c| c.id).filter(|id| pairs.contains(id)).collect()
}

/// Writes a state of [`STATE_CHUNKS`]: its header (the value with its point lists taken out),
/// the point arrays, and the pairs of each pair chunk of the schema ([`pair_chunks`]), in its
/// order.
fn put_state<T: Serialize>(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    schema: &Schema,
    (header, arrays, pairs): (&T, PointArrays, &[&[(u32, u32)]]),
) -> Result<ContentHash, TaskFailure> {
    let json = parallaxcraft_types::canonical::to_canonical_json(header).map_err(state_error)?;
    let mut w = ContainerWriter::new(schema.kind, schema.version).map_err(state_error)?;
    w.chunk(STATE_HEADER, 1, json)
        .and_then(|w| w.chunk(STATE_COUNTS, arrays.lists, arrays.counts))
        .and_then(|w| w.chunk(STATE_POINTS, arrays.total, arrays.points))
        .and_then(|w| w.chunk(STATE_ACTIVE, arrays.active_total, arrays.active))
        .map_err(state_error)?;
    let ids = pair_chunks(schema);
    if ids.len() != pairs.len() {
        return Err(state_error(format!("{} pair lists for {} pair chunks", pairs.len(), ids.len())));
    }
    for (id, pairs) in ids.into_iter().zip(pairs) {
        let bytes: Vec<u8> =
            pairs.iter().flat_map(|(a, b)| [a.to_le_bytes(), b.to_le_bytes()]).flatten().collect();
        w.chunk(id, pairs.len() as u64, bytes).map_err(state_error)?;
    }
    let (_, bytes) = w.finish().map_err(state_error)?;
    Ok(store.put(scope, &bytes, NameRule::Container)?.name)
}

/// The elements of a pair chunk.
type Pairs = Vec<(u32, u32)>;

/// Reads a state of [`put_state`], checked: its header, and a reader of its point lists that
/// the caller fills them from; the pairs of each pair chunk of the schema, in its order.
fn get_state<T: serde::de::DeserializeOwned>(
    store: &dyn ArtifactStore,
    name: &ContentHash,
    schema: &Schema,
    fill: impl FnOnce(&mut T, &mut PointLists<'_>) -> Result<(), String>,
) -> Result<(T, Vec<Pairs>), TaskFailure> {
    let bad = |e: String| wrong_input(format!("the state {name}: {e}"));
    let head = store.head(name, &READ_BUDGET)?;
    schema.check_head(&head).map_err(|e| bad(e.to_string()))?;
    let chunk = |id| store.chunk(name, &head, id, &READ_BUDGET);
    let mut value: T = serde_json::from_slice(&chunk(STATE_HEADER)?).map_err(|e| bad(e.to_string()))?;
    let (counts, points, active) = (chunk(STATE_COUNTS)?, chunk(STATE_POINTS)?, chunk(STATE_ACTIVE)?);
    let mut lists = PointLists {
        counts: counts.as_chunks().0.iter(),
        points: points.as_chunks().0.iter(),
        active: active.as_chunks().0.iter(),
    };
    fill(&mut value, &mut lists).and_then(|()| lists.finish()).map_err(bad)?;
    let mut pairs = Vec::new();
    for id in pair_chunks(schema) {
        let bytes = chunk(id)?;
        pairs.push(
            bytes
                .as_chunks::<STATE_PAIR_LEN>()
                .0
                .iter()
                .map(|r| (words::<2>(r)[0], words::<2>(r)[1]))
                .collect(),
        );
    }
    Ok((value, pairs))
}

/// Writes the state of a reconstruction segment.
pub fn put_reconstruction(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    mut record: ReconRecord,
) -> Result<ContentHash, TaskFailure> {
    let mut arrays = PointArrays::default();
    arrays.push_record(&mut record)?;
    let refused = record.growth.as_mut().map(|g| std::mem::take(&mut g.refused)).unwrap_or_default();
    put_state(store, scope, &RECONSTRUCTION_SCHEMA, (&record, arrays, &[&refused]))
}

/// Reads the state of a reconstruction segment, checked.
pub fn read_reconstruction(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<ReconRecord, TaskFailure> {
    let (mut record, mut pairs) =
        get_state(store, name, &RECONSTRUCTION_SCHEMA, |r: &mut ReconRecord, lists| lists.fill_record(r))?;
    let refused = pairs.pop().unwrap_or_default();
    match record.growth.as_mut() {
        Some(g) => g.refused = refused,
        None if !refused.is_empty() => {
            return Err(wrong_input(format!("the state {name}: refused tracks with no growth state")));
        }
        None => {}
    }
    Ok(record)
}

/// Writes the state of the end sequence between two rounds.
pub fn put_end_state(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    mut state: EndState,
) -> Result<ContentHash, TaskFailure> {
    let mut arrays = PointArrays::default();
    arrays.push(std::mem::take(&mut state.points))?;
    let mut passed = Vec::new();
    if let Some(cut) = state.cut.as_mut() {
        arrays.push(std::mem::take(&mut cut.points))?;
        passed = std::mem::take(&mut cut.passed);
    }
    let kept_out = std::mem::take(&mut state.kept_out);
    put_state(store, scope, &END_SCHEMA, (&state, arrays, &[&kept_out, &passed]))
}

/// Reads the state of the end sequence, checked.
pub fn read_end_state(store: &dyn ArtifactStore, name: &ContentHash) -> Result<EndState, TaskFailure> {
    let (mut state, pairs) = get_state(store, name, &END_SCHEMA, |s: &mut EndState, lists| {
        s.points = lists.next_list()?;
        if let Some(cut) = s.cut.as_mut() {
            cut.points = lists.next_list()?;
        }
        Ok(())
    })?;
    let [kept_out, passed]: [Vec<(u32, u32)>; 2] =
        pairs.try_into().map_err(|_| wrong_input(format!("the state {name}: not two pair lists")))?;
    state.kept_out = kept_out;
    match state.cut.as_mut() {
        Some(cut) => cut.passed = passed,
        None if !passed.is_empty() => {
            return Err(wrong_input(format!("the state {name}: passed observations with no cut solve")));
        }
        None => {}
    }
    Ok(state)
}

/// Writes the outcome of a group's end sequence.
pub fn put_group_outcome(
    store: &dyn ArtifactStore,
    scope: &TempScope,
    mut outcome: GroupOutcome,
) -> Result<ContentHash, TaskFailure> {
    let mut arrays = PointArrays::default();
    for r in &mut outcome.records {
        arrays.push_record(r)?;
    }
    put_state(store, scope, &GROUP_SCHEMA, (&outcome, arrays, &[]))
}

/// Reads the outcome of a group's end sequence, checked.
pub fn read_group_outcome(
    store: &dyn ArtifactStore,
    name: &ContentHash,
) -> Result<GroupOutcome, TaskFailure> {
    let fill = |g: &mut GroupOutcome, lists: &mut PointLists<'_>| {
        g.records.iter_mut().try_for_each(|r| lists.fill_record(r))
    };
    Ok(get_state(store, name, &GROUP_SCHEMA, fill)?.0)
}

/// The output of `c03.adjust`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupOutcome {
    pub group: u32,
    /// The reconstructions of the components of the group, in their order: one for each start
    /// of each view-graph component ([`ReconRecord::parts`]).
    pub records: Vec<ReconRecord>,
    /// `None` when no component of the group started.
    pub result: Option<GroupResult>,
    /// The images that merged sub-models left without a pose and that got one on the adjusted
    /// model ([`parallaxcraft_sfm::grow_after_end`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub posed_after: Vec<u32>,
    /// The record of the track extension after the end sequence, when it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extension: Option<ExtendRecord>,
    /// The record of the verification again after a calibration change, when it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_again: Option<again::AgainRecord>,
    /// The fewer tie points of the adjustment, when it used them ([`reduce`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tie_points: Option<TiePointReduction>,
    /// The sensors whose frame model does not project their lens
    /// ([`parallaxcraft_sfm::evidence::unfit_lenses`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unfit: Vec<parallaxcraft_sfm::evidence::UnfitLens>,
}

/// The review record of an adjustment with fewer tie points, from its task's parameters and the
/// triangulation after it.
fn tie_point_reduction(
    params: &BTreeMap<String, String>,
    limit: u32,
    after: &parallaxcraft_sfm::AfterRecord,
) -> Result<TiePointReduction, TaskFailure> {
    let missing = || wrong_input("an adjustment with fewer tie points has no size");
    let get = |k: &str| params.get(k).and_then(|v| v.parse::<u64>().ok()).ok_or_else(missing);
    let size = ComponentSize::of_params(params).ok_or_else(missing)?;
    let all =
        ComponentSize { points: get(PARAM_ALL_POINTS)?, observations: get(PARAM_ALL_OBSERVATIONS)?, ..size };
    let read = plan_observations_of(params).ok_or_else(missing)?;
    Ok(TiePointReduction {
        limit,
        method: reduced_of(params).ok_or_else(missing)?.name().into(),
        adjusted_points: size.points,
        adjusted_observations: size.observations,
        all_points: all.points,
        all_observations: all.observations,
        deferred_tracks: after.tracks,
        triangulated_points: after.points,
        triangulated_observations: after.observations,
        memory_whole: least_memory(|m| chain_memory(all, read, m)),
        memory_reduced: chain_task_memory(params).ok_or_else(missing)?,
    })
}

/// The output of `c03.links`: the link-decision record of the round, and when it joined parts or
/// tracks, the plan with its tracks built again (components: the parts after the joins, each a
/// component of its own; groups and sizes of those) and the parts, each the segment envelope of
/// a finished reconstruction, so that the adjustment reads them as it reads the end of a
/// reconstruction chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkOutput {
    pub record: parallaxcraft_sfm::LinkRecord,
    /// The merge of the sub-models, when the plan has a partition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merge: Option<parallaxcraft_sfm::MergeRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joined: Option<JoinedParts>,
}

impl LinkOutput {
    /// The adjustment reads the joined plan and parts: their bytes are needed.
    pub fn names(&self) -> Names {
        Names::needs(self.joined.iter().flat_map(|j| std::iter::once(j.plan).chain(j.parts.iter().copied())))
    }
}

/// The review payload names the base of a continued orientation for provenance only: no reader
/// reads its bytes through the review.
fn review_names(review: &Review) -> Names {
    Names::provenance(review.continuation.iter().map(|c| c.base))
}

/// A component payload names the feature set of each camera for provenance only: a continued
/// orientation compares the hash; the bytes are the matches product's. So is the base product
/// whose frame a continued component keeps: its frame pair names it.
pub fn component_names(component: &Component) -> Names {
    Names::provenance(
        component
            .cameras
            .iter()
            .filter_map(|c| c.features)
            .chain(component.continued.iter().map(|k| k.frame.payload)),
    )
}

/// The joined parts of a [`LinkOutput`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinedParts {
    pub plan: ContentHash,
    pub parts: Vec<ContentHash>,
}

/// A track of the matches product: its id, whether the tie-point selection kept it, and its
/// observations (image, stored-grid pixel with centre (0, 0), feature scale in pixels).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LinkTrack {
    pub id: u32,
    pub selected: bool,
    pub obs: Vec<(ImageId, [f64; 2], f64)>,
    /// The location id of each observation in its image's feature set, in `obs` order (empty:
    /// not known, all 0).
    pub locations: Vec<u32>,
    /// A stationary candidate (never selected): C3 checks it after the reconstruction.
    pub stationary: bool,
}

/// What C3 reads from the matches product, with persistent image ids.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Links {
    /// The tracks of the tie-point selection and the stationary candidates: the method reads no
    /// other. Empty where they pass one by one ([`each_track`]).
    pub tracks: Vec<LinkTrack>,
    /// The tracks of the matches outside the stationary candidates, selected or not.
    pub track_count: usize,
    /// Accepted links of the view graph: images (a < b), support kind, inlier count, and the
    /// relative-pose hypotheses (`x_b = R x_a + t`, |t| = 1).
    pub pairs: Vec<(ImageId, ImageId, SupportKind, u32, Vec<Pose>)>,
    /// Eligible images that have no result in the matches, with the reason.
    pub absent: Vec<(ImageId, String)>,
    /// The start records of the field-of-view search of C2, by sensor: a sensor with a record
    /// that holds a start starts from it, as the pairs that C2 verified with it did.
    pub starts: BTreeMap<SensorId, FocalStart>,
    /// The provisional links of the view graph.
    pub provisional: Vec<ProvisionalLink>,
    /// The images with no calibration start and their candidate matches ([`read_waiting`]).
    pub waiting: Vec<WaitingImage>,
    /// The feature set of each image that has one.
    pub features: BTreeMap<ImageId, ContentHash>,
    /// The ordinary accepted links with their candidates and verified pair (images as the pair
    /// has them), for the verification again after a calibration change ([`again`]).
    pub ordinary: Vec<(ImageId, ImageId, ContentHash, ContentHash)>,
    /// The tracks of the matches product (selected or not, stationary candidates included), the
    /// tie-point limit of its selection, and its masks for tie points.
    pub track_ids: u32,
    pub tie_limit: u32,
    pub tie_masks: Vec<(ImageId, ContentHash)>,
}

/// An image with no calibration start and its candidate matches to images with a start
/// ([`parallaxcraft_sfm::WaitingIn`]): (its location, its pixel, its feature scale, the selected
/// track at the location in the other image), ascending, each (location, track) once.
#[derive(Clone, Debug, PartialEq)]
pub struct WaitingImage {
    pub image: ImageId,
    pub matches: Vec<(u32, [f64; 2], f64, u32)>,
}

/// Gives each track of the matches that the method reads (the tie-point selection and the
/// stationary candidates) in order, read in bounded parts: what `each` made of them counts only
/// when this gives `Ok` ([`MatchesTable::each_track`]).
pub fn each_track(
    store: &dyn ArtifactStore,
    m: &MatchesTable,
    each: &mut dyn FnMut(&LinkTrack) -> Result<(), TaskFailure>,
) -> Result<(), TaskFailure> {
    let images = &m.tracks.header.images;
    let mut t = LinkTrack::default();
    m.each_track(store, &mut |k, observations| {
        // A stationary candidate takes no part in the orientation until its check after the
        // reconstruction keeps it (sparse §5.4 "Stationary tracks"): it is read, never selected.
        let flag = |flags: &[bool]| flags.get(k as usize).copied().unwrap_or(false);
        t.id = k;
        t.stationary = flag(&m.tracks.stationary);
        t.selected = !t.stationary && flag(&m.selection.selected);
        if !t.selected && !t.stationary {
            return Ok(());
        }
        t.obs.clear();
        t.locations.clear();
        for o in observations {
            let image = images
                .get(o.image as usize)
                .ok_or_else(|| wrong_input(format!("image index {}", o.image)))?;
            t.obs.push((image.image, [f64::from(o.x), f64::from(o.y)], f64::from(o.sigma)));
            t.locations.push(o.location);
        }
        each(&t)
    })
}

/// The selected track at each of `ends` (image index in the matches, location), where there is
/// one: one read of the observations, none for no end.
fn tracks_at(
    store: &dyn ArtifactStore,
    m: &MatchesTable,
    ends: impl Iterator<Item = (u32, u32)>,
) -> Result<HashMap<(u32, u32), u32>, TaskFailure> {
    let mut at: HashMap<(u32, u32), Option<u32>> = ends.map(|e| (e, None)).collect();
    if !at.is_empty() {
        m.each_track(store, &mut |k, observations| {
            let flag = |flags: &[bool]| flags.get(k as usize).copied().unwrap_or(false);
            if flag(&m.selection.selected) && !flag(&m.tracks.stationary) {
                for o in observations {
                    if let Some(t) = at.get_mut(&(o.image, o.location)) {
                        *t = Some(k);
                    }
                }
            }
            Ok(())
        })?;
    }
    Ok(at.into_iter().filter_map(|(e, t)| Some((e, t?))).collect())
}

/// The matches of a verified pair that the descriptor search gave: guided ones are never the
/// evidence of a link.
fn searched(pair: &Verified) -> impl Iterator<Item = &CandidateMatch> {
    let guided = |k: usize| pair.guided.get(k).copied().unwrap_or(false);
    pair.inliers.iter().enumerate().filter(move |(k, _)| !guided(*k)).map(|(_, m)| m)
}

/// The key points of a feature set (no descriptors).
fn key_points(
    store: &dyn ArtifactStore,
    features: &ContentHash,
) -> Result<Vec<parallaxcraft_artifact::matches::KeyPoint>, TaskFailure> {
    let set = FeatureSet::decode_points(&store.get(features, &READ_BUDGET)?, features, &READ_BUDGET)
        .map_err(|e| wrong_input(format!("{features}: {e}")))?;
    Ok(set.keypoints)
}

/// The candidate matches of the images `waiting` (of sensors with no start) to the images that
/// are not waiting (sparse §5.5 "Images with no calibration start"): each candidate match of
/// such a pair whose location in the other image is in a selected track. They join no track.
pub fn read_waiting(
    store: &dyn ArtifactStore,
    m: &MatchesTable,
    waiting: &BTreeSet<ImageId>,
) -> Result<Vec<WaitingImage>, TaskFailure> {
    if waiting.is_empty() {
        return Ok(vec![]);
    }
    let images = &m.tracks.header.images;
    let index_of: BTreeMap<ImageId, u32> =
        images.iter().enumerate().map(|(k, i)| (i.image, k as u32)).collect();
    let pairs: Vec<_> = m
        .tracks
        .header
        .pairs
        .iter()
        .filter(|p| p.candidates.is_some() && waiting.contains(&p.a) != waiting.contains(&p.b))
        .collect();
    // Per pair: the waiting image, the index of the other, and per candidate match the key point
    // of the one and the location in the other.
    type Ends = Vec<(u32, u32)>;
    let mut listed: Vec<(ImageId, u32, Ends)> = Vec::new();
    for p in pairs {
        let (w, other) = if waiting.contains(&p.a) { (p.a, p.b) } else { (p.b, p.a) };
        let (Some(&wi), Some(&oi)) = (index_of.get(&w), index_of.get(&other)) else { continue };
        let Some(features) = images[wi as usize].features else { continue };
        let Some(name) = p.candidates else { continue };
        let c = Candidates::decode(&store.get(&name, &READ_BUDGET)?, &name, &READ_BUDGET)
            .map_err(|e| wrong_input(format!("{name}: {e}")))?;
        let ends = if c.header.features_a == features {
            c.matches.iter().map(|m| (m.feature_a, m.location_b)).collect()
        } else if c.header.features_b == features {
            c.matches.iter().map(|m| (m.feature_b, m.location_a)).collect()
        } else {
            return Err(wrong_input(format!("{name}: no feature set of image {w}")));
        };
        listed.push((w, oi, ends));
    }
    let ends = listed.iter().flat_map(|(_, oi, ends)| ends.iter().map(move |(_, l)| (*oi, *l)));
    let track_at = tracks_at(store, m, ends)?;
    // By image: (location, track) to (pixel, scale), the first match of each.
    type Found = BTreeMap<(u32, u32), ([f64; 2], f64)>;
    let mut found: BTreeMap<ImageId, Found> = BTreeMap::new();
    let mut points: BTreeMap<ImageId, Vec<parallaxcraft_artifact::matches::KeyPoint>> = BTreeMap::new();
    for (w, oi, ends) in listed {
        if let std::collections::btree_map::Entry::Vacant(e) = points.entry(w)
            && let Some(features) = images[index_of[&w] as usize].features
        {
            e.insert(key_points(store, &features)?);
        }
        let list = found.entry(w).or_default();
        for (feature, location) in ends {
            let point = points.get(&w).and_then(|p| p.get(feature as usize));
            let (Some(&track), Some(kp)) = (track_at.get(&(oi, location)), point) else { continue };
            list.entry((kp.location, track))
                .or_insert(([f64::from(kp.x), f64::from(kp.y)], f64::from(kp.sigma)));
        }
    }
    Ok(found
        .into_iter()
        .map(|(image, list)| WaitingImage {
            image,
            matches: list.into_iter().map(|((l, t), (px, s))| (l, px, s, t)).collect(),
        })
        .collect())
}

/// The eligible images of the sensors that have no focal length after C2: no start record with
/// a start, and no usable start of their own (the rule of [`make_plan`]).
pub fn no_start_images(inventory: &Inventory, links: &Links) -> BTreeSet<ImageId> {
    inventory
        .eligible()
        .filter(|i| {
            let found = links.starts.get(&i.sensor).and_then(|f| f.start()).is_some();
            let usable = inventory
                .sensor(i.sensor)
                .is_some_and(|r| r.sensor.start_source != StartSource::NoFocalLength);
            !found && !usable
        })
        .map(|i| i.id)
        .collect()
}

/// A provisional link of the view graph: its images as C2 orders them, why C2 held it, its
/// searched matches mapped to the selected tracks at its two ends, as (track at a, track at b),
/// the relative-pose hypotheses of its verified pair (`x_b = R x_a + t`), and its other searched
/// matches ([`parallaxcraft_sfm::LinkIn`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ProvisionalLink {
    pub a: ImageId,
    pub b: ImageId,
    pub class: &'static str,
    pub tracks: Vec<(u32, u32)>,
    pub hypotheses: Vec<Pose>,
    pub free: Vec<LinkMatch>,
}

fn wrong_input(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: "wrong_input".into(), detail: detail.into() }
}

fn product_of(store: &dyn ArtifactStore, header: &ContentHash) -> Result<ProductContent, TaskFailure> {
    let bytes = store.get(header, &READ_BUDGET)?;
    ProductContent::decode(header, &bytes).map_err(|e| wrong_input(format!("the product {header}: {e}")))
}

/// The observations of all tracks of a matches product, from its usable counts (the product
/// header alone): what the plan task reads ([`plan_memory`]).
fn matches_observations(store: &dyn ArtifactStore, matches: &ContentHash) -> Result<u64, StageError> {
    let content = product_of(store, matches).map_err(|e| StageError::Invalid(e.to_string()))?;
    content
        .usable
        .get("observations")
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| StageError::Invalid(format!("the matches {matches} count no observations")))
}

/// Reads the links of a matches product of C2 with its tracks in memory ([`links_of`],
/// [`each_track`]).
pub fn read_links(store: &dyn ArtifactStore, matches: &ContentHash) -> Result<Links, TaskFailure> {
    let m = read_matches_table(store, matches)?;
    let mut links = links_of(store, &m)?;
    each_track(store, &m, &mut |t| {
        links.tracks.push(t.clone());
        Ok(())
    })?;
    Ok(links)
}

/// The links of a matches product of C2 without its tracks: the count of all, the accepted links
/// of the view graph with the relative-pose hypotheses of their verified pair (in the frames of
/// the start calibrations that C3 starts from too), the provisional links, and the images with
/// no result in the matches.
pub fn links_of(store: &dyn ArtifactStore, m: &MatchesTable) -> Result<Links, TaskFailure> {
    let images = &m.tracks.header.images;
    let stationary = m.tracks.stationary.iter().filter(|s| **s).count();
    let mut links = Links { track_count: m.tracks.spans.len() - stationary, ..Links::default() };
    for image in images {
        if let Some(reason) = &image.absent {
            links.absent.push((image.image, format!("absent_in_matches: {reason}")));
        }
        if let Some(f) = image.features {
            links.features.insert(image.image, f);
        }
    }
    for p in &m.tracks.header.pairs {
        if p.state != PairState::Verified || p.link != Some(LinkState::Accepted) {
            continue;
        }
        let name =
            p.verified.ok_or_else(|| wrong_input(format!("the link ({}, {}) has no pair", p.a, p.b)))?;
        let bytes = store.get(&name, &READ_BUDGET)?;
        let pair =
            Verified::decode(&bytes, &name, &READ_BUDGET).map_err(|e| wrong_input(format!("{name}: {e}")))?;
        let VerifyOutcome::Verified { support, inliers, poses, .. } = pair.header.outcome else {
            return Err(wrong_input(format!("{name}: a link without a verified outcome")));
        };
        let kind = match support {
            MatchSupport::General => SupportKind::General,
            MatchSupport::Planar => SupportKind::Planar,
            MatchSupport::Rotation => SupportKind::Rotation,
        };
        links.pairs.push((p.a, p.b, kind, inliers, poses));
        if let Some(c) = p.candidates {
            links.ordinary.push((p.a, p.b, c, name));
        }
    }
    links.track_ids = m.tracks.spans.len() as u32;
    links.tie_limit = m.selection.header.limit;
    links.tie_masks = m.tracks.header.tie_masks.clone();
    links.starts = m.tracks.header.starts.iter().map(|r| (r.sensor, r.clone())).collect();
    // The provisional links: each searched match (guided matches are never evidence) whose two
    // locations are in selected tracks gives the pair of tracks (sparse §5.5 "Provisional
    // critical links": the link's matches mapped to the tracks at its two ends).
    let held: Vec<_> = m
        .tracks
        .header
        .pairs
        .iter()
        .filter(|p| p.state == PairState::Verified && p.link == Some(LinkState::Provisional))
        .collect();
    if held.is_empty() {
        return Ok(links);
    }
    let index_of: BTreeMap<ImageId, u32> =
        images.iter().enumerate().map(|(k, i)| (i.image, k as u32)).collect();
    let mut read = Vec::with_capacity(held.len());
    for p in held {
        let (Some(&ia), Some(&ib)) = (index_of.get(&p.a), index_of.get(&p.b)) else { continue };
        let name =
            p.verified.ok_or_else(|| wrong_input(format!("the link ({}, {}) has no pair", p.a, p.b)))?;
        let bytes = store.get(&name, &READ_BUDGET)?;
        let pair =
            Verified::decode(&bytes, &name, &READ_BUDGET).map_err(|e| wrong_input(format!("{name}: {e}")))?;
        read.push((p, ia, ib, name, pair));
    }
    let ends = read.iter().flat_map(|(_, ia, ib, _, pair)| {
        searched(pair).flat_map(move |m| [(*ia, m.location_a), (*ib, m.location_b)])
    });
    let track_at = tracks_at(store, m, ends)?;
    let mut points: BTreeMap<ContentHash, Vec<parallaxcraft_artifact::matches::KeyPoint>> = BTreeMap::new();
    for (p, ia, ib, name, pair) in read {
        let hypotheses = match &pair.header.outcome {
            VerifyOutcome::Verified { poses, .. } => poses.clone(),
            _ => vec![],
        };
        // The key points of the two feature sets, for the ends in no selected track.
        for features in [pair.header.features_a, pair.header.features_b] {
            if let std::collections::btree_map::Entry::Vacant(e) = points.entry(features) {
                e.insert(key_points(store, &features)?);
            }
        }
        let (kp_a, kp_b) = (&points[&pair.header.features_a], &points[&pair.header.features_b]);
        let mut tracks: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut free: Vec<LinkMatch> = Vec::new();
        for m in searched(&pair) {
            let (ta, tb) =
                (track_at.get(&(ia, m.location_a)).copied(), track_at.get(&(ib, m.location_b)).copied());
            if let (Some(ta), Some(tb)) = (ta, tb) {
                tracks.insert((ta, tb));
                continue;
            }
            let (Some(a), Some(b)) = (kp_a.get(m.feature_a as usize), kp_b.get(m.feature_b as usize)) else {
                return Err(wrong_input(format!("{name}: a match of no key point")));
            };
            free.push(LinkMatch {
                pixel_a: [f64::from(a.x), f64::from(a.y)],
                scale_a: f64::from(a.sigma),
                track_a: ta,
                location_a: m.location_a,
                pixel_b: [f64::from(b.x), f64::from(b.y)],
                scale_b: f64::from(b.sigma),
                track_b: tb,
                location_b: m.location_b,
            });
        }
        let class = match p.critical {
            Some(Critical::Bridge) => "bridge",
            Some(Critical::WeakCut { .. }) => "weak_cut",
            Some(Critical::LongLoop { .. }) => "long_loop",
            None => "provisional",
        };
        links.provisional.push(ProvisionalLink {
            a: p.a,
            b: p.b,
            class,
            tracks: tracks.into_iter().collect(),
            hypotheses,
            free,
        });
    }
    Ok(links)
}

/// The settings of a step: its parameters, checked against their specs in [`INFO`] (the one list
/// of words, ranges, and defaults, shared with the workflow model), then read by the method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The terms to adjust for every sensor, in the order of [`FrameTerm::ALL`]; `None` keeps
    /// the saved term states of each sensor.
    pub terms: Option<Vec<FrameTerm>>,
    pub auto_terms: bool,
    pub min_track_length: usize,
    /// Each image has its own principal point (`principal_point` = `photo`).
    pub principal_point_per_image: bool,
    /// Each image has its own focal length (`focal_length` = `photo`).
    pub focal_length_per_image: bool,
    /// The prior of an image's own focal length, percent of its sensor's, in canonical text
    /// (`focal_length_prior`).
    pub focal_length_prior: String,
    /// `start` = `continue`: the published orientation is the base of the run.
    pub continued: bool,
    /// `base` = `adjust`: a continued run adjusts every image (else it keeps its base).
    pub adjust_base: bool,
    pub partition: PartitionMode,
    /// The most own images of a sub-model; `None`, from the node's memory.
    pub submodel_size: Option<usize>,
    /// Off: the sub-model review mode.
    pub global_adjustment: bool,
    /// The verification again after a calibration change ([`again`]).
    pub verify_again: bool,
}

/// The step setting `partition` (plans/fv/sparse.md §5.5 "Partition and merge").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionMode {
    /// A component of at least the small-job size, larger than the sub-model size, is cut.
    Auto,
    /// Every component larger than the sub-model size is cut.
    On,
    /// None is cut.
    Off,
}

impl PartitionMode {
    const WORDS: [(Self, &'static str); 3] = [(Self::Auto, "auto"), (Self::On, "on"), (Self::Off, "off")];

    fn word(self) -> &'static str {
        Self::WORDS.iter().find(|(m, _)| *m == self).map_or("auto", |(_, w)| w)
    }
}

impl Settings {
    /// The settings of a step's parameters; a key that is not set takes its default.
    pub fn read(params: &BTreeMap<String, String>) -> Result<Self, String> {
        let text = |key: &str| -> Result<Option<String>, String> {
            let spec =
                INFO.param(key).ok_or_else(|| format!("the orient step declares no parameter {key}"))?;
            params.get(key).map(|t| spec.check(t)).transpose()
        };
        let default = |key: &str| INFO.param(key).map_or("", |p| p.default).to_string();
        let terms = text(TERMS)?.map(|t| {
            word_set(&t)
                .iter()
                .filter_map(|w| TERM_WORDS.iter().position(|x| x == w).map(|k| FrameTerm::ALL[k]))
                .collect()
        });
        let auto = text(AUTO_TERMS)?.unwrap_or_else(|| default(AUTO_TERMS));
        let min = text(MIN_TRACK_LENGTH)?.unwrap_or_else(|| default(MIN_TRACK_LENGTH));
        let principal = text(PRINCIPAL_POINT)?.unwrap_or_else(|| default(PRINCIPAL_POINT));
        let focal = text(FOCAL_LENGTH)?.unwrap_or_else(|| default(FOCAL_LENGTH));
        let focal_prior = text(FOCAL_LENGTH_PRIOR)?.unwrap_or_else(|| default(FOCAL_LENGTH_PRIOR));
        let start = text(START)?.unwrap_or_else(|| default(START));
        let base = text(BASE)?.unwrap_or_else(|| default(BASE));
        let partition = text(PARTITION)?.unwrap_or_else(|| default(PARTITION));
        let size = text(SUBMODEL_SIZE)?.unwrap_or_else(|| default(SUBMODEL_SIZE));
        let global = text(GLOBAL_ADJUSTMENT)?.unwrap_or_else(|| default(GLOBAL_ADJUSTMENT));
        let again = text(VERIFY_AGAIN)?.unwrap_or_else(|| default(VERIFY_AGAIN));
        Ok(Self {
            verify_again: again == "on",
            continued: start == START_CONTINUE,
            adjust_base: base == BASE_ADJUST,
            partition: PartitionMode::WORDS
                .iter()
                .find(|(_, w)| *w == partition)
                .map_or(PartitionMode::Auto, |(m, _)| *m),
            submodel_size: match size.as_str() {
                "auto" => None,
                n => Some(n.parse().map_err(|_| format!("{SUBMODEL_SIZE} {n:?} is not a count"))?),
            },
            global_adjustment: global == "on",
            principal_point_per_image: principal == "photo",
            focal_length_per_image: focal == "photo",
            focal_length_prior: focal_prior,
            terms,
            auto_terms: auto == "on",
            min_track_length: min
                .parse()
                .map_err(|_| format!("{MIN_TRACK_LENGTH} {min:?} is not a count"))?,
        })
    }

    /// The settings in canonical text, the parameters of the plan task (`terms` only when set).
    /// `start` is a parameter of the plan task only when a base exists ([`OrientPackage`]), and
    /// `base` of the link and adjustment tasks only.
    pub fn canonical(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::from([
            (AUTO_TERMS.to_string(), if self.auto_terms { "on" } else { "off" }.to_string()),
            (MIN_TRACK_LENGTH.to_string(), self.min_track_length.to_string()),
            (
                PRINCIPAL_POINT.to_string(),
                if self.principal_point_per_image { "photo" } else { "sensor" }.to_string(),
            ),
            (
                FOCAL_LENGTH.to_string(),
                if self.focal_length_per_image { "photo" } else { "sensor" }.to_string(),
            ),
            (PARTITION.to_string(), self.partition.word().to_string()),
            (SUBMODEL_SIZE.to_string(), self.submodel_size.map_or("auto".to_string(), |n| n.to_string())),
            (GLOBAL_ADJUSTMENT.to_string(), if self.global_adjustment { "on" } else { "off" }.to_string()),
            (VERIFY_AGAIN.to_string(), if self.verify_again { "on" } else { "off" }.to_string()),
        ]);
        // The prior only matters, and is only a parameter, with a focal length per photo.
        if self.focal_length_per_image {
            out.insert(FOCAL_LENGTH_PRIOR.to_string(), self.focal_length_prior.clone());
        }
        if let Some(terms) = &self.terms {
            let words: Vec<&str> = terms.iter().map(|t| TERM_WORDS[t.index()]).collect();
            let text = if words.is_empty() { crate::info::NO_WORDS.to_string() } else { words.join(",") };
            out.insert(TERMS.to_string(), text);
        }
        out
    }

    /// The method's parameters: these settings, every other value at its default (the sub-model
    /// size given as a count; the plan task resolves `auto` for each component,
    /// [`component_limit`]).
    pub fn params(&self) -> Params {
        Params {
            auto_terms: self.auto_terms,
            min_track_length: self.min_track_length,
            principal_point_per_image: self.principal_point_per_image,
            focal_length_per_image: self.focal_length_per_image,
            focal_length_prior: self.focal_length_prior.parse::<f64>().map_or(0.001, |p| p / 100.0),
            submodel_size: if self.partition == PartitionMode::Off {
                0
            } else {
                self.submodel_size.unwrap_or(0)
            },
            global_adjustment: self.global_adjustment,
            again: parallaxcraft_sfm::again::AgainParams { on: self.verify_again, ..Default::default() },
            ..Params::default()
        }
    }

    /// The plan task reads the node's memory: it sizes the sub-models by it.
    pub fn needs_node_memory(&self) -> bool {
        self.partition != PartitionMode::Off && self.submodel_size.is_none()
    }

    /// The term states of a sensor under `terms` (plans/fv/sparse.md §5.6 "Parameters"): a listed
    /// term is free (a given start stays the start); a term left out keeps a fixed-by-default
    /// state and is otherwise fixed by the user at its start value. A state that the user sets
    /// comes before the focal-plane rule of b1. Not set: the saved states.
    pub fn states(&self, saved: FrameTermStates) -> FrameTermStates {
        let Some(terms) = &self.terms else { return saved };
        FrameTermStates(FrameTerm::ALL.map(|t| match (terms.contains(&t), saved.get(t)) {
            (true, TermState::FreeFromGivenStart) => TermState::FreeFromGivenStart,
            (true, _) => TermState::Free,
            (false, TermState::FixedByDefault) => TermState::FixedByDefault,
            (false, _) => TermState::FixedByUser,
        }))
    }
}

/// The plan of an orientation from the inventory and the links with their tracks in memory
/// ([`plan_of`]).
pub fn make_plan(
    inventory: &Inventory,
    links: &Links,
    settings: &Settings,
) -> Result<OrientPlan, TaskFailure> {
    let mut tracks = Vec::new();
    let (mut plan, _) = plan_of(
        inventory,
        links,
        settings,
        |each| links.tracks.iter().try_for_each(each),
        |t| {
            tracks.push(t);
            Ok(())
        },
    )?;
    plan.input.tracks = tracks;
    Ok(plan)
}

/// What [`plan_of`] does with each track of the matches.
type EachTrack<'a> = &'a mut dyn FnMut(&LinkTrack) -> Result<(), TaskFailure>;

/// The plan of an orientation from the inventory and the links, without its tracks. `tracks`
/// gives those of the matches in order ([`each_track`]; `links` holds none), and `planned` takes
/// each one that the method reads as the plan has it: the plan itself needs their images alone,
/// which it gives too, so no two of them are held at once (pxc-jp5z).
fn plan_of(
    inventory: &Inventory,
    links: &Links,
    settings: &Settings,
    tracks: impl FnOnce(EachTrack<'_>) -> Result<(), TaskFailure>,
    mut planned: impl FnMut(TrackIn) -> Result<(), TaskFailure>,
) -> Result<(OrientPlan, TrackImages), TaskFailure> {
    let params = settings.params();
    let mut eligible: Vec<_> = inventory.eligible().collect();
    eligible.sort_by_key(|i| i.id);
    let local: BTreeMap<ImageId, u32> = eligible.iter().enumerate().map(|(k, i)| (i.id, k as u32)).collect();
    let mut sensors: Vec<SensorId> =
        eligible.iter().map(|i| i.sensor).collect::<BTreeSet<_>>().into_iter().collect();
    sensors.sort();
    let sensor_index: BTreeMap<SensorId, usize> = sensors.iter().enumerate().map(|(k, s)| (*s, k)).collect();
    let mut not_oriented = Vec::new();
    let sensor_in: Vec<SensorIn> = sensors
        .iter()
        .map(|s| {
            let first = eligible.iter().find(|i| i.sensor == *s);
            let (width, height) = first.map_or((0, 0), |i| (i.content.width, i.content.height));
            let record = inventory.sensor(*s);
            let found = links.starts.get(s).and_then(|f| f.start().map(|t| (f.model, t)));
            let (terms, states, start) = match record {
                Some(r) if found.is_some() => {
                    (found.map_or(r.sensor.terms, |f| f.1), r.sensor.term_states, SensorStart::Usable)
                }
                Some(r) if r.sensor.start_source != StartSource::NoFocalLength => {
                    (r.sensor.terms, r.sensor.term_states, SensorStart::Usable)
                }
                Some(r) => (
                    r.sensor.terms,
                    r.sensor.term_states,
                    SensorStart::NoFocalLength {
                        reason: r.no_focal.map_or("no focal length".into(), |n| {
                            serde_json::to_value(n)
                                .ok()
                                .and_then(|v| v.as_str().map(str::to_owned))
                                .unwrap_or_default()
                        }),
                    },
                ),
                None => (
                    Default::default(),
                    Default::default(),
                    SensorStart::NoFocalLength { reason: "the sensor is not in the inventory".into() },
                ),
            };
            let model = found.map(|f| f.0).or(record.map(|r| r.sensor.model)).unwrap_or_default();
            SensorIn { model, width, height, terms, states: settings.states(states), start }
        })
        .collect();
    let images: Vec<ImageIn> = eligible
        .iter()
        .enumerate()
        .map(|(k, i)| ImageIn { id: k as u32, sensor: sensor_index[&i.sensor] })
        .collect();
    let absent: BTreeSet<ImageId> = links.absent.iter().map(|(i, _)| *i).collect();
    for (image, reason) in &links.absent {
        if let Some(&k) = local.get(image) {
            not_oriented.push((k, format!("no_features: {reason}")));
        }
    }
    // The tracks that the provisional links and the images with no start name, and those of them
    // that the plan has in its selection.
    let named: HashSet<u32> = links
        .provisional
        .iter()
        .flat_map(|l| {
            let free = l.free.iter().flat_map(|m| [m.track_a, m.track_b]).flatten();
            l.tracks.iter().flat_map(|&(x, y)| [x, y]).chain(free)
        })
        .chain(links.waiting.iter().flat_map(|w| w.matches.iter().map(|m| m.3)))
        .collect();
    let mut in_plan: HashSet<u32> = HashSet::new();
    let mut track_images = TrackImages::new(&images, &sensor_in);
    tracks(&mut |t| {
        // The method reads the tracks of the tie-point selection, and the stationary candidates
        // for their check.
        if !t.selected && !t.stationary {
            return Ok(());
        }
        let location = |n: usize| t.locations.get(n).copied().unwrap_or(0);
        let obs: Vec<_> = t
            .obs
            .iter()
            .enumerate()
            .filter(|(_, (i, _, _))| !absent.contains(i))
            .filter_map(|(n, (i, px, s))| {
                local.get(i).map(|&k| ObsIn {
                    image: k,
                    pixel: *px,
                    scale: *s,
                    location: location(n),
                    added: false,
                })
            })
            .collect();
        if obs.len() < 2 {
            return Ok(());
        }
        if t.selected && named.contains(&t.id) {
            in_plan.insert(t.id);
        }
        let track = TrackIn { id: t.id, selected: t.selected, obs, stationary: t.stationary };
        track_images.push(&track);
        planned(track)
    })?;
    // The inverse relative pose (x_a = Rᵀ x_b − Rᵀ t), with |t| = 1 kept.
    let inverse = |p: &Pose| {
        let r = p.rotation.inverse();
        Pose { rotation: r, translation: -(r * p.translation) }
    };
    let pairs: Vec<PairIn> = links
        .pairs
        .iter()
        .filter_map(|(a, b, kind, inliers, hypotheses)| {
            let (ka, kb) = (*local.get(a)?, *local.get(b)?);
            let (a, b, hypotheses) = if ka < kb {
                (ka, kb, hypotheses.clone())
            } else {
                (kb, ka, hypotheses.iter().map(inverse).collect())
            };
            Some(PairIn { a, b, kind: *kind, inliers: *inliers, hypotheses })
        })
        .collect();
    // The provisional links between eligible images, their tracks those of the plan.
    let links_in: Vec<LinkIn> = links
        .provisional
        .iter()
        .filter_map(|l| {
            let (ka, kb) = (*local.get(&l.a)?, *local.get(&l.b)?);
            let mut tracks: Vec<(u32, u32)> = l
                .tracks
                .iter()
                .filter(|(x, y)| in_plan.contains(x) && in_plan.contains(y))
                .map(|&(x, y)| if ka < kb { (x, y) } else { (y, x) })
                .collect();
            tracks.sort_unstable();
            let planned_track = |t: Option<u32>| t.filter(|t| in_plan.contains(t));
            let free: Vec<LinkMatch> = l
                .free
                .iter()
                .map(|m| LinkMatch {
                    track_a: planned_track(m.track_a),
                    track_b: planned_track(m.track_b),
                    ..*m
                })
                .map(|m| {
                    if ka < kb {
                        m
                    } else {
                        LinkMatch {
                            pixel_a: m.pixel_b,
                            scale_a: m.scale_b,
                            track_a: m.track_b,
                            location_a: m.location_b,
                            pixel_b: m.pixel_a,
                            scale_b: m.scale_a,
                            track_b: m.track_a,
                            location_b: m.location_a,
                        }
                    }
                })
                .collect();
            let hypotheses =
                if ka < kb { l.hypotheses.clone() } else { l.hypotheses.iter().map(inverse).collect() };
            Some(LinkIn { a: ka.min(kb), b: ka.max(kb), class: l.class.into(), tracks, hypotheses, free })
        })
        .collect();
    // The images with no start, their matches on the tracks of the plan; until the link task
    // tries them, their reason is their sensor's.
    let waiting: Vec<WaitingIn> = links
        .waiting
        .iter()
        .filter_map(|w| {
            let image = *local.get(&w.image)?;
            let matches: Vec<WaitMatch> = w
                .matches
                .iter()
                .filter(|m| in_plan.contains(&m.3))
                .map(|&(location, pixel, scale, track)| WaitMatch { location, pixel, scale, track })
                .collect();
            Some(WaitingIn { image, matches })
        })
        .collect();
    for i in &images {
        if let SensorStart::NoFocalLength { reason } = &sensor_in[i.sensor].start
            && !not_oriented.iter().any(|(k, _)| *k == i.id)
        {
            not_oriented.push((i.id, format!("no_focal_length: {reason}")));
        }
    }
    let input = SfmInput {
        sensors: sensor_in,
        images,
        tracks: vec![],
        pairs,
        links: links_in,
        waiting,
        loop_pairs: vec![],
        base: None,
    };
    let (components, alone) = parallaxcraft_sfm::view_graph_components(&input);
    for k in alone {
        if !not_oriented.iter().any(|(i, _)| *i == k) {
            not_oriented.push((k, "no_verified_pairs".into()));
        }
    }
    not_oriented.sort();
    let groups = parallaxcraft_sfm::adjustment_groups(&input, &components);
    let sizes = component_sizes(&input.images, &track_images, &components, &params);
    let plan = OrientPlan {
        images: eligible
            .iter()
            .map(|i| PlanImage {
                id: i.id,
                content: i.content.hash,
                sensor: i.sensor,
                width: i.content.width,
                height: i.content.height,
                features: links.features.get(&i.id).copied(),
            })
            .collect(),
        sensors,
        components: components.iter().map(|c| c.iter().copied().collect()).collect(),
        groups,
        sizes,
        partitions: vec![],
        submodel_sizes: vec![],
        submodel_of: vec![],
        reductions: vec![],
        group_reads: vec![],
        clusters: vec![],
        not_oriented,
        upstream: vec![],
        upstream_partial: false,
        again: params.again.on.then(|| again::AgainPlan {
            tie_limit: links.tie_limit,
            track_ids: links.track_ids,
            tie_masks: links.tie_masks.iter().filter_map(|(i, m)| Some((*local.get(i)?, *m))).collect(),
        }),
        again_pairs: if params.again.on {
            links
                .ordinary
                .iter()
                .filter_map(|&(a, b, candidates, verified)| {
                    Some(again::AgainPair { a: *local.get(&a)?, b: *local.get(&b)?, candidates, verified })
                })
                .collect()
        } else {
            vec![]
        },
        params,
        input,
        continuation: None,
        kept: vec![],
    };
    Ok((plan, track_images))
}

/// The size of a view-graph component in the plan: its images, and the selected tracks with
/// at least two observations in it (the points an adjustment can have) with those observations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentSize {
    pub images: u64,
    pub points: u64,
    pub observations: u64,
    /// The bytes of one copy of the sparse factor of its reduced camera system, from the images
    /// that these tracks couple, in the order of the solver
    /// ([`parallaxcraft_sfm::CameraGraph::factor_bytes`]). An adjustment of fewer tracks or with
    /// held terms has a smaller one, but for the ties of the ordering.
    pub factor: u64,
}

impl ComponentSize {
    /// The size of two components in one adjustment group. They meet in sensor terms only, which
    /// are eliminated last, so their factors add (the block of a shared sensor counted twice).
    fn add(self, other: Self) -> Self {
        Self {
            images: self.images + other.images,
            points: self.points + other.points,
            observations: self.observations + other.observations,
            factor: self.factor + other.factor,
        }
    }

    /// The adjustment of the same images on the tracks of a rung ([`reduce`]): the factor of the
    /// whole set bounds its own.
    fn of_rung(self, rung: reduce::Rung) -> Self {
        Self { points: rung.points, observations: rung.observations, ..self }
    }

    /// As task parameters (they set the reservation, [`chain_memory`]).
    fn params(self) -> [(String, String); 4] {
        [
            (PARAM_IMAGES.into(), self.images.to_string()),
            (PARAM_POINTS.into(), self.points.to_string()),
            (PARAM_OBSERVATIONS.into(), self.observations.to_string()),
            (PARAM_FACTOR.into(), self.factor.to_string()),
        ]
    }

    /// As the parameters of a chain task, with the observations of the plan that it reads and the
    /// method of the reduced system of its solves and checks.
    fn chain_params(self, read: u64, reduced: ReducedMethod) -> impl Iterator<Item = (String, String)> {
        self.params().into_iter().chain([
            (PARAM_PLAN_OBSERVATIONS.to_string(), read.to_string()),
            (PARAM_REDUCED.to_string(), reduced.name().to_string()),
        ])
    }

    fn of_params(params: &BTreeMap<String, String>) -> Option<Self> {
        let get = |k: &str| params.get(k)?.parse().ok();
        Some(Self {
            images: get(PARAM_IMAGES)?,
            points: get(PARAM_POINTS)?,
            observations: get(PARAM_OBSERVATIONS)?,
            factor: get(PARAM_FACTOR)?,
        })
    }
}

const PARAM_IMAGES: &str = "images";
const PARAM_POINTS: &str = "points";
const PARAM_OBSERVATIONS: &str = "observations";
const PARAM_FACTOR: &str = "factor_bytes";
const PARAM_REDUCED: &str = "reduced";
/// The lower tie-point limit of an adjustment with fewer tie points ([`Adjustment`]), and the
/// points and observations of the group's whole set (its reservation, [`reduced_chain_memory`]).
const PARAM_TIE_LIMIT: &str = "tie_limit";
const PARAM_ALL_POINTS: &str = "all_points";
const PARAM_ALL_OBSERVATIONS: &str = "all_observations";
/// The observations of the plan that a task of either chain or the link task holds: those of its
/// own part or cluster, or all ([`blocks`]; they set its reservation, [`chain_memory`],
/// [`links_memory`]).
const PARAM_PLAN_OBSERVATIONS: &str = "plan_observations";
/// The observations of the whole plan, for the reservation of the link task ([`links_memory`]).
const PARAM_SET_OBSERVATIONS: &str = "set_observations";
/// The tracks that sub-models share, for the reservation of the link task in the review mode
/// ([`links_apart_memory`]; the size is then that of its largest sub-model).
const PARAM_SHARED_TRACKS: &str = "shared_tracks";
/// The observations of the matches product that the plan task reads (they set its reservation,
/// [`plan_memory`]).
const PARAM_MATCHES_OBSERVATIONS: &str = "matches_observations";

/// The observations of the plan that a task holds, from its parameters.
fn plan_observations_of(params: &BTreeMap<String, String>) -> Option<u64> {
    params.get(PARAM_PLAN_OBSERVATIONS)?.parse().ok()
}

/// The reservation of the plan task ([`PLAN_MEMORY_BASE`]), from the observations of the matches
/// that pass through it; a continued run holds those of its plan.
pub fn plan_memory(matches_observations: u64, continued: bool) -> u64 {
    let each = if continued { PLAN_MEMORY_PER_OBSERVATION_CONTINUED } else { PLAN_MEMORY_PER_OBSERVATION };
    PLAN_MEMORY_BASE.saturating_add(matches_observations.saturating_mul(each))
}

/// The lower tie-point limit of an adjustment task, from its parameters (none: the whole set).
fn tie_limit_of(params: &BTreeMap<String, String>) -> Option<u32> {
    params.get(PARAM_TIE_LIMIT)?.parse().ok()
}

/// The method of the reduced system of a chain task, from its parameters.
fn reduced_of(params: &BTreeMap<String, String>) -> Option<ReducedMethod> {
    ReducedMethod::of_name(params.get(PARAM_REDUCED)?)
}

/// The reservation of a chain task ([`chain_memory`] with its method; an adjustment with fewer
/// tie points, [`reduced_chain_memory`]).
fn chain_task_memory(params: &BTreeMap<String, String>) -> Option<u64> {
    let (size, read, method) =
        (ComponentSize::of_params(params)?, plan_observations_of(params)?, reduced_of(params)?);
    if tie_limit_of(params).is_none() {
        return Some(chain_memory(size, read, method));
    }
    let get = |k: &str| params.get(k)?.parse::<u64>().ok();
    let all =
        ComponentSize { points: get(PARAM_ALL_POINTS)?, observations: get(PARAM_ALL_OBSERVATIONS)?, ..size };
    let rung = reduce::Rung { limit: 0, points: size.points, observations: size.observations };
    Some(reduced_chain_memory(all, rung, read, method))
}

/// The peak memory of an adjustment of a group of size `all` with the tie points of `rung`
/// ([`reduce`]): the chain task of the reduced problem ([`chain_memory`]), and what it holds of
/// the whole set ([`HELD_MEMORY_PER_POINT`]).
pub fn reduced_chain_memory(
    all: ComponentSize,
    rung: reduce::Rung,
    plan_observations: u64,
    reduced: ReducedMethod,
) -> u64 {
    chain_memory(all.of_rung(rung), plan_observations, reduced)
        .saturating_add(all.points.saturating_mul(HELD_MEMORY_PER_POINT))
        .saturating_add(all.observations.saturating_mul(HELD_MEMORY_PER_OBSERVATION))
}

/// The time of one segment of an adjustment chain whose solves are cut (plans/fv/jobs.md §4.3
/// "Long sequential work is a chain of segments": a segment ends at a fixed number of attempted
/// solver iterations, sized for about 10 minutes at the planned problem size; never at a time, so
/// the keys do not depend on the speed of a node; pxc-zxvj). A task lost inside a long solve
/// repeats at most this much of it, not its whole round.
pub const SOLVE_SECONDS_PER_SEGMENT: u64 = 600;
/// The attempted steps a second of a solve times its observations, per method of the reduced
/// system: the block of the tier-1 bench of `crates/ba` (plans/speed.md §S4 decision 4: 6 × 100
/// images, 1,283,010 observations, one job of 16 cores; factored 58 steps in 83 s, matrix-free
/// 200 steps in 2,099 s). A larger factored problem fills its factor more and takes longer a
/// step; the segment is then longer, not shorter.
pub const SOLVE_RATE_FACTORED: u64 = 1_283_010 * 58 / 83;
pub const SOLVE_RATE_MATRIX_FREE: u64 = 1_283_010 * 200 / 2_099;

/// The task parameter of the attempted solver steps of one adjustment segment
/// ([`Adjustment::solve_steps`]); absent: a segment is a whole round.
const PARAM_SOLVE_STEPS: &str = "solve_steps";

/// The fixed maximum length of a group's adjustment chain: a segment for each round of the end
/// sequence, more for a round whose solve is cut after `steps` attempted steps (its last
/// segment can begin at the step limit), and under a kept base twice the rounds (they begin
/// again with the kept part alone after a failed scoped solve, [`parallaxcraft_sfm::end_round`]).
fn adjust_chain_max(params: &parallaxcraft_sfm::Params, steps: Option<u32>, kept_base: bool) -> u32 {
    let rounds = params.end_rounds as u32 * if kept_base { 2 } else { 1 };
    let per_round = steps.map_or(1, |n| params.solve.max_iterations as u32 / n.max(1) + 1);
    rounds.saturating_mul(per_round)
}

/// The attempted solver steps of one segment of an adjustment task ([`PARAM_SOLVE_STEPS`]).
fn solve_steps_of(params: &BTreeMap<String, String>) -> Result<Option<u32>, TaskFailure> {
    params
        .get(PARAM_SOLVE_STEPS)
        .map(|v| {
            v.parse::<u32>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| wrong_input(format!("{PARAM_SOLVE_STEPS} {v}")))
        })
        .transpose()
}

/// How a group's final adjustment runs: the method of its reduced system, and a lower tie-point
/// limit when the whole set does not fit ([`adjustment_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Adjustment {
    pub reduced: ReducedMethod,
    pub rung: Option<reduce::Rung>,
}

impl Adjustment {
    /// The attempted solver steps of one segment of the group's adjustment chain, sized for
    /// [`SOLVE_SECONDS_PER_SEGMENT`] at the size it adjusts and its method; `None` where a whole
    /// solve fits (a segment is then a whole round of the end sequence).
    pub fn solve_steps(self, size: ComponentSize, max_iterations: usize) -> Option<u32> {
        let observations = self.rung.map_or(size.observations, |r| r.observations).max(1);
        let rate = match self.reduced {
            ReducedMethod::Factored => SOLVE_RATE_FACTORED,
            ReducedMethod::MatrixFree => SOLVE_RATE_MATRIX_FREE,
        };
        let steps = (SOLVE_SECONDS_PER_SEGMENT * rate / observations).max(1);
        (steps < max_iterations as u64).then_some(steps as u32)
    }

    /// The parameters of the group's adjustment task: the size it adjusts (with a rung, the
    /// kept tracks, and the whole set apart), the plan it reads, the method, the limit.
    fn params(self, size: ComponentSize, plan_observations: u64) -> Vec<(String, String)> {
        let Some(r) = self.rung else { return size.chain_params(plan_observations, self.reduced).collect() };
        size.of_rung(r)
            .chain_params(plan_observations, self.reduced)
            .chain([
                (PARAM_TIE_LIMIT.to_string(), r.limit.to_string()),
                (PARAM_ALL_POINTS.to_string(), size.points.to_string()),
                (PARAM_ALL_OBSERVATIONS.to_string(), size.observations.to_string()),
            ])
            .collect()
    }
}

/// How a group of size `size` with the ladder `ladder` is adjusted on the node of `budget`
/// (plans/fv/sparse.md §5.6 "The large problem", "Fewer tie points for the large problem";
/// pxc-qadf): the whole tie-point set where it fits ([`reduced_for`]: factored, else
/// matrix-free); else the highest rung of the ladder whose adjustment fits, factored where it
/// can; else the stage cannot run, and says what memory it needs and what to change. `trial`
/// ([`TRIAL_TIE_LIMIT_ENV`]) takes the highest rung at or below it wherever it fits.
fn adjustment_for(
    size: ComponentSize,
    ladder: &[reduce::Rung],
    plan_observations: u64,
    budget: &Resources,
    forced: bool,
    trial: Option<u32>,
) -> Result<Adjustment, StageError> {
    let tried = ladder.iter().filter(|r| trial.is_none_or(|t| r.limit <= t));
    let whole_first = trial.is_none() || ladder.iter().all(|r| trial.is_some_and(|t| r.limit > t));
    if whole_first && let Ok(reduced) = reduced_for(size, plan_observations, budget, forced) {
        return Ok(Adjustment { reduced, rung: None });
    }
    let methods: &[ReducedMethod] = if forced {
        &[ReducedMethod::MatrixFree]
    } else {
        &[ReducedMethod::Factored, ReducedMethod::MatrixFree]
    };
    for rung in tried {
        for &m in methods {
            if reduced_chain_memory(size, *rung, plan_observations, m) <= budget.memory {
                return Ok(Adjustment { reduced: m, rung: Some(*rung) });
            }
        }
    }
    let mib = |b: u64| b >> 20;
    let whole = least_memory(|m| chain_memory(size, plan_observations, m));
    let fewest = match ladder.last() {
        Some(r) => format!(
            " ({} MiB with the fewest tie points the adjustment may use: {} per image, {} points and {} \
             observations)",
            mib(least_memory(|m| reduced_chain_memory(size, *r, plan_observations, m))),
            r.limit,
            r.points,
            r.observations
        ),
        None => String::new(),
    };
    Err(StageError::Invalid(format!(
        "the adjustment of {} images, {} points and {} observations needs {whole} bytes ({} MiB) of \
         memory{fewest}; the node's budget is {} MiB: lower the tie point limit of the matching step \
         ({TIE_POINT_LIMIT}), match at a smaller size, or use a machine with more memory",
        size.images,
        size.points,
        size.observations,
        mib(whole),
        mib(budget.memory)
    )))
}

/// The smaller estimate of the two methods of the reduced system.
fn least_memory(estimate: impl Fn(ReducedMethod) -> u64) -> u64 {
    estimate(ReducedMethod::Factored).min(estimate(ReducedMethod::MatrixFree))
}

/// The limit of the internal trial of fewer tie points ([`TRIAL_TIE_LIMIT_ENV`]).
fn tie_limit_trial() -> Result<Option<u32>, StageError> {
    match std::env::var(TRIAL_TIE_LIMIT_ENV) {
        Err(_) => Ok(None),
        Ok(text) => text
            .parse()
            .map(Some)
            .map_err(|_| StageError::Invalid(format!("{TRIAL_TIE_LIMIT_ENV}={text}: a whole number"))),
    }
}

/// The steps the internal trial [`TRIAL_SOLVE_STEPS_ENV`] asks for.
fn solve_steps_trial() -> Result<Option<u32>, StageError> {
    match std::env::var(TRIAL_SOLVE_STEPS_ENV) {
        Err(_) => Ok(None),
        Ok(text) => text.parse().ok().filter(|n| *n > 0).map(Some).ok_or_else(|| {
            StageError::Invalid(format!("{TRIAL_SOLVE_STEPS_ENV}={text}: a positive whole number"))
        }),
    }
}

/// [`reduced_of`] for a task that runs.
fn reduced_param(input: &TaskInput) -> Result<ReducedMethod, TaskFailure> {
    reduced_of(&input.params).ok_or_else(|| wrong_input("no method of the reduced system"))
}

/// The method of the reduced system of a problem of this size (plans/fv/sparse.md §5.6 "The
/// large problem"; M2-09): factored where its task fits the node's memory budget, else
/// matrix-free; neither: the stage cannot run, and says what memory it needs. `forced` (the
/// internal trial [`TRIAL_REDUCED_ENV`]) takes the matrix-free method wherever it fits.
fn reduced_for(
    size: ComponentSize,
    plan_observations: u64,
    budget: &Resources,
    forced: bool,
) -> Result<ReducedMethod, StageError> {
    let fits = |m| chain_memory(size, plan_observations, m) <= budget.memory;
    if !forced && fits(ReducedMethod::Factored) {
        return Ok(ReducedMethod::Factored);
    }
    if fits(ReducedMethod::MatrixFree) {
        return Ok(ReducedMethod::MatrixFree);
    }
    Err(StageError::Invalid(format!(
        "the adjustment of {} images, {} points and {} observations needs {} bytes of memory; the node's budget is {}",
        size.images,
        size.points,
        size.observations,
        chain_memory(size, plan_observations, ReducedMethod::MatrixFree),
        budget.memory
    )))
}

/// Whether the internal trial asks for the matrix-free method ([`TRIAL_REDUCED_ENV`]).
fn reduced_forced() -> Result<bool, StageError> {
    match std::env::var(TRIAL_REDUCED_ENV) {
        Err(_) => Ok(false),
        Ok(text) if text == ReducedMethod::MatrixFree.name() => Ok(true),
        Ok(text) => {
            Err(StageError::Invalid(format!("{TRIAL_REDUCED_ENV}={text}: only matrix_free is a trial")))
        }
    }
}

/// The size of each component in the plan ([`ComponentSize`]); the bit graph of its images, which
/// gives the size of its factor, takes an eighth of a byte per pair of images while it is made.
/// An image can be in more than one of them (the copies of a sub-model).
fn component_sizes(
    images: &[ImageIn],
    tracks: &TrackImages,
    components: &[BTreeSet<u32>],
    params: &Params,
) -> Vec<ComponentSize> {
    let sensor_of: BTreeMap<u32, usize> = images.iter().map(|i| (i.id, i.sensor)).collect();
    // Per image: its components, and its place and its sensor's among those of each.
    type Place = (usize, usize);
    let mut of_image: HashMap<u32, Vec<(usize, Place)>> = HashMap::new();
    let mut graphs: Vec<parallaxcraft_sfm::CameraGraph> = Vec::with_capacity(components.len());
    for (c, images) in components.iter().enumerate() {
        let mut sensors: BTreeMap<usize, usize> = BTreeMap::new();
        for (k, i) in images.iter().enumerate() {
            let next = sensors.len();
            let s = *sensors.entry(sensor_of.get(i).copied().unwrap_or(0)).or_insert(next);
            of_image.entry(*i).or_default().push((c, (k, s)));
        }
        graphs.push(parallaxcraft_sfm::CameraGraph::new(images.len(), sensors.len()));
    }
    let mut sizes: Vec<ComponentSize> = components
        .iter()
        .map(|c| ComponentSize { images: c.len() as u64, ..ComponentSize::default() })
        .collect();
    let mut seen: Vec<(usize, Vec<Place>)> = Vec::new();
    for t in tracks.iter() {
        seen.clear();
        for &(c, at) in t.images.iter().filter_map(|i| of_image.get(i)).flatten() {
            match seen.iter_mut().find(|(k, _)| *k == c) {
                Some((_, images)) => images.push(at),
                None => seen.push((c, vec![at])),
            }
        }
        for (c, images) in seen.iter().filter(|(_, images)| images.len() >= 2) {
            sizes[*c].points += 1;
            sizes[*c].observations += images.len() as u64;
            graphs[*c].point(images);
        }
    }
    let own = 2 * usize::from(params.principal_point_per_image) + usize::from(params.focal_length_per_image);
    for (size, graph) in sizes.iter_mut().zip(graphs) {
        size.factor = graph.factor_bytes(6 + own, SENSOR_UNKNOWNS);
    }
    sizes
}

/// The most bytes of one copy of the factor of the reduced system of `images` images: dense, its
/// lower triangle.
fn dense_factor(images: u64) -> u64 {
    let unknowns = (IMAGE_UNKNOWNS as u64).saturating_mul(images).saturating_add(SENSOR_UNKNOWNS as u64);
    unknowns.saturating_mul(unknowns).saturating_mul(4)
}

/// The peak memory of a task of either chain (`c03.reconstruct`, `c03.adjust`), from the size of
/// its component, group or block and the observations of the plan it reads ([`blocks`];
/// plans/fv/sparse.md §5.6 "The large problem": counted from the cameras, observations and tracks
/// before the start; plans/fv/jobs.md §4.3 "Memory bound"). Per observation read: its copy and
/// the method's indices over it. Per observation of the task's own problem: three
/// adjustment problems of the end sequence, and the solver's Jacobian and E blocks of one
/// linearisation; per point: its state and its blocks. A growth that orients its whole component
/// ends with a global adjustment of it, so a reconstruction counts as an adjustment
/// (phone-42-checker: 203 MiB against 244). Then by the method of the reduced system of its
/// solves: factored, the copies of the sparse factor of the reduced camera system that the checks
/// hold ([`FACTOR_COPIES`] of [`ComponentSize::factor`], known from the tracks before the start;
/// a dense bound in its place grew with the square of the images and gave the factored method up
/// where a corridor of images still has a factor of a few megabytes, pxc-fmoc); matrix-free, its
/// preconditioner, blocks and vectors per image ([`CHAIN_MEMORY_PER_IMAGE_FREE`]) and the Krylov
/// basis that the rank check may keep (`rank_basis_bytes` of [`Params::checks`]).
pub fn chain_memory(size: ComponentSize, plan_observations: u64, reduced: ReducedMethod) -> u64 {
    let common = CHAIN_MEMORY_BASE
        .saturating_add(plan_observations.saturating_mul(CHAIN_MEMORY_PER_PLAN_OBSERVATION))
        .saturating_add(size.observations.saturating_mul(CHAIN_MEMORY_PER_OBSERVATION))
        .saturating_add(size.points.saturating_mul(CHAIN_MEMORY_PER_POINT));
    match reduced {
        ReducedMethod::Factored => common.saturating_add(size.factor.saturating_mul(FACTOR_COPIES)),
        ReducedMethod::MatrixFree => common
            .saturating_add(size.images.saturating_mul(CHAIN_MEMORY_PER_IMAGE_FREE))
            .saturating_add(Params::default().checks.rank_basis_bytes as u64),
    }
}

/// The peak memory of the link task (`c03.links`), which holds one cluster of parts at a time
/// ([`clusters`]; the largest one counts): it solves nothing, and holds the tracks of the cluster
/// (`plan_observations`) twice where a join rebuilds them ([`CHAIN_MEMORY_BASE`]), then its parts
/// of the reconstruction, per observation and per point (`size`); of the whole plan
/// (`set_observations`) it keeps the images of each track.
pub fn links_memory(size: ComponentSize, plan_observations: u64, set_observations: u64) -> u64 {
    CHAIN_MEMORY_BASE
        .saturating_add(plan_observations.saturating_mul(2 * CHAIN_MEMORY_PER_PLAN_OBSERVATION))
        .saturating_add(size.observations.saturating_mul(LINKS_MEMORY_PER_OBSERVATION))
        .saturating_add(size.points.saturating_mul(LINKS_MEMORY_PER_POINT))
        .saturating_add(set_observations.saturating_mul(LINKS_MEMORY_PER_SET_OBSERVATION))
}

/// The peak memory of the link task in the review mode, which holds one sub-model at a time
/// ([`parallaxcraft_sfm::clusters`]; the largest one counts, `size`): the observations that it
/// grew on, its state as stored and as worked on, and the solve that fits it to the one
/// calibration of its sensor, and of all sub-models the evidence of the tracks they share
/// (`shared_tracks`). When no sub-model is held any more, it counts the plan of the parts from
/// the images of each track of the whole plan (`set_observations`).
pub fn links_apart_memory(size: ComponentSize, shared_tracks: u64, set_observations: u64) -> u64 {
    let sub_model = (size.observations.saturating_mul(LINKS_APART_MEMORY_PER_OBSERVATION))
        .saturating_add(size.points.saturating_mul(LINKS_APART_MEMORY_PER_POINT))
        .saturating_add(size.factor)
        .saturating_add(shared_tracks.saturating_mul(LINKS_APART_MEMORY_PER_SHARED_TRACK));
    let set = set_observations.saturating_mul(LINKS_APART_MEMORY_PER_SET_OBSERVATION);
    CHAIN_MEMORY_BASE.saturating_add(sub_model.max(set))
}

/// The parameters of the link task of a plan of `set` observations, which give its reservation
/// ([`links_memory`], in the review mode [`links_apart_memory`]); refused when the node cannot
/// hold it, before any chain runs.
fn links_params(
    plan: &OrientPlan,
    set: u64,
    budget: &Resources,
) -> Result<BTreeMap<String, String>, StageError> {
    let (size, read, shared, needs, what) = if plan.links_apart() {
        let (size, shared) = plan.largest_chain();
        let what = format!("the links of a sub-model of {} images", size.images);
        (size, size.observations, Some(shared), links_apart_memory(size, shared, set), what)
    } else {
        let (parts, size, read) = plan.largest_cluster();
        (size, read, None, links_memory(size, read, set), format!("the links of {parts} parts"))
    };
    Room::of(budget, 1).holds(needs, &what)?;
    let counts = [(PARAM_PLAN_OBSERVATIONS, read), (PARAM_SET_OBSERVATIONS, set)];
    let counts = counts.into_iter().chain(shared.map(|n| (PARAM_SHARED_TRACKS, n)));
    Ok(size.params().into_iter().chain(counts.map(|(k, n)| (k.to_string(), n.to_string()))).collect())
}

/// The task parameter of the node's memory, bytes: the plan task sizes the sub-models by it
/// ([`Settings::needs_node_memory`]).
const PARAM_NODE_MEMORY: &str = "node_memory";

/// The most own images of a sub-model of a component of this size whose growth fits `memory`
/// with the factored solver ([`chain_memory`]), its copies counted at the most a sub-model of
/// two borders takes ([`parallaxcraft_sfm::partition::PartitionParams`]); the sub-model's points
/// and observations at the component's rates, and its factor too (a factor grows faster than its
/// images, so a part has less), at most dense. Its growth reads its own observations, or in a
/// continued run the `whole` plan ([`blocks`]). The whole component when it fits, and when no
/// sub-model of at least three images fits (a partition cannot help it then).
pub fn submodel_limit(
    size: ComponentSize,
    whole: Option<u64>,
    memory: u64,
    params: &parallaxcraft_sfm::partition::PartitionParams,
) -> u64 {
    let of = |n: u64| {
        let copies = 2.0 * (params.overlap_share * n as f64).ceil().max(params.overlap_cameras as f64);
        let m = n + copies as u64;
        let rate = |v: u64| (u128::from(v) * u128::from(m) / u128::from(size.images.max(1))) as u64;
        ComponentSize {
            images: m,
            points: rate(size.points),
            observations: rate(size.observations),
            factor: rate(size.factor).min(dense_factor(m)),
        }
    };
    let factored =
        |s: ComponentSize| chain_memory(s, whole.unwrap_or(s.observations), ReducedMethod::Factored);
    let fits = |n: u64| factored(of(n)) <= memory;
    if size.images < 3 || factored(size) <= memory || !fits(3) {
        return size.images;
    }
    let (mut lo, mut hi) = (3, size.images);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) { lo = mid } else { hi = mid }
    }
    lo
}

/// The sub-model size of one component under the settings (step settings `partition` and
/// `submodel_size`; `whole` as in [`submodel_limit`]): `None` when it is not cut.
pub fn component_limit(
    settings: &Settings,
    size: ComponentSize,
    whole: Option<u64>,
    node_memory: Option<u64>,
    params: &parallaxcraft_sfm::partition::PartitionParams,
) -> Option<u64> {
    let limit = match settings.partition {
        PartitionMode::Off => return None,
        PartitionMode::Auto if size.images < params.min_images as u64 => return None,
        _ => match settings.submodel_size {
            Some(n) => n as u64,
            None => submodel_limit(size, whole, node_memory?, params),
        },
    };
    (size.images > limit).then_some(limit)
}

/// The partition of the plan's components (plans/fv/sparse.md §5.5 "Partition and merge"), from
/// the images of its tracks: each component the settings cut is planned into overlapping sub-models
/// ([`parallaxcraft_sfm::partition::partition`]). The plan keeps no partition when none is cut
/// and the global adjustment is on: each component is then one chain, as before. A continued
/// plan is cut on its targets, the size counted on their rates ("Scale and partition": the base
/// is not cut again); call it after the continuation. The global engine of the M1-18 trial has
/// no partition into sub-models (sparse §5.5).
pub fn plan_partitions(
    plan: &mut OrientPlan,
    tracks: &TrackImages,
    settings: &Settings,
    node_memory: Option<u64>,
) {
    if plan.params.global.engine == parallaxcraft_sfm::Engine::Global {
        return;
    }
    let params = plan.params.partition;
    let whole = plan.input.base.is_some().then_some(tracks.observations() as u64);
    let mut cut = false;
    let own: Vec<BTreeSet<u32>> = plan
        .components
        .iter()
        .map(|c| parallaxcraft_sfm::partition::own_images(&plan.input, &c.iter().copied().collect()))
        .collect();
    let own_sizes = if plan.input.base.is_some() {
        component_sizes(&plan.input.images, tracks, &own, &plan.params)
    } else {
        plan.sizes.clone()
    };
    let partitions: Vec<parallaxcraft_sfm::Partition> = plan
        .components
        .iter()
        .zip(&own_sizes)
        .map(|(c, size)| {
            let images: BTreeSet<u32> = c.iter().copied().collect();
            match component_limit(settings, *size, whole, node_memory, &params) {
                Some(limit) => {
                    let p = parallaxcraft_sfm::partition::partition(
                        &plan.input,
                        tracks,
                        &images,
                        limit as usize,
                        &params,
                    );
                    cut |= p.submodels.len() > 1;
                    p
                }
                None => parallaxcraft_sfm::Partition {
                    submodels: vec![parallaxcraft_sfm::SubModel { core: c.clone(), copies: vec![] }],
                    borders: vec![],
                },
            }
        })
        .collect();
    if !cut && plan.params.global_adjustment {
        return;
    }
    plan.partitions = partitions;
    let units: Vec<BTreeSet<u32>> = plan.units().into_iter().map(|u| u.into_iter().collect()).collect();
    plan.submodel_sizes = component_sizes(&plan.input.images, tracks, &units, &plan.params);
}

#[derive(Debug)]
struct PlanTask;
#[derive(Debug)]
struct ReconstructTask;
#[derive(Debug)]
struct LinksTask;
#[derive(Debug)]
struct AdjustTask;

static PLAN: PlanTask = PlanTask;
static RECONSTRUCT: ReconstructTask = ReconstructTask;
static LINKS: LinksTask = LinksTask;
static ADJUST: AdjustTask = AdjustTask;
static KINDS: [&dyn TaskKind; 4] = [&PLAN, &RECONSTRUCT, &LINKS, &ADJUST];

fn kind_info(id: &'static str) -> KindInfo {
    KindInfo { id, version: KERNEL_VERSION, required: true, input_errors: &["wrong_input"], variants: 1 }
}

impl TaskKind for PlanTask {
    fn info(&self) -> KindInfo {
        kind_info("c03.plan")
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        Some(plan_memory(params.get(PARAM_MATCHES_OBSERVATIONS)?.parse().ok()?, params.contains_key(START)))
    }

    /// The plan holds the values that every later task reads.
    fn method(&self, settings: &BTreeMap<String, String>) -> BTreeMap<String, String> {
        Settings::read(settings).map(|s| method_values(&[("orient", &s.params())])).unwrap_or_default()
    }

    /// The image list and the matches, and for a continued run the base. The tracks go from the
    /// matches into the plan's blocks as they are read; a continued run holds them, to compare
    /// each one with the points of the base.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let (images, matches, base) = match input.inputs.as_slice() {
            [images, matches] => (images, matches, None),
            [images, matches, base] => (images, matches, Some(base)),
            _ => return Err(wrong_input("the image list, the matches, and the base of a continued run")),
        };
        let inventory = read_inventory(env.store(), images)?;
        let table = read_matches_table(env.store(), matches)?;
        let mut links = links_of(env.store(), &table)?;
        links.waiting = read_waiting(env.store(), &table, &no_start_images(&inventory, &links))?;
        env.check_cancel()?;
        let settings = Settings::read(&input.params).map_err(wrong_input)?;
        let node_memory = match input.params.get(PARAM_NODE_MEMORY) {
            Some(m) => Some(m.parse().map_err(|_| wrong_input(format!("{PARAM_NODE_MEMORY} {m:?}")))?),
            None if settings.needs_node_memory() => return Err(wrong_input("no node_memory")),
            None => None,
        };
        let mut writer = BlockWriter::new(env.store(), env.scope(), blocks::BLOCK_OBSERVATIONS);
        let mut held: Vec<TrackIn> = Vec::new();
        let (mut plan, tracks) = plan_of(
            &inventory,
            &links,
            &settings,
            |each| each_track(env.store(), &table, each),
            |t| {
                writer.push(&t)?;
                if base.is_some() {
                    held.push(t);
                }
                Ok(())
            },
        )?;
        let blocks = writer.finish()?;
        drop(table);
        env.check_cancel()?;
        // A continued orientation is cut after its continuation, on its targets (plans/fv/
        // sparse.md §5.5 "Scale and partition").
        if base.is_none() {
            plan_partitions(&mut plan, &tracks, &settings, node_memory);
        }
        // The image list is bound by its inventory payload: its limits come from the inventory.
        plan.upstream.extend(super::c01_ingest::image_list_limits(&inventory));
        plan.upstream_partial |= super::c01_ingest::image_list_partial(&inventory);
        let content = product_of(env.store(), matches)?;
        plan.upstream.extend(content.limits);
        plan.upstream_partial |= content.solution_status != SolutionStatus::Complete;
        plan.upstream.sort();
        plan.upstream.dedup();
        if let Some(base) = base {
            let base = continued::read_base(env.store(), base)?;
            env.check_cancel()?;
            plan.input.tracks = held;
            let (c, kept) = continued::continue_plan(&mut plan, &tracks, &links, &base, matches)?;
            plan.input.tracks = vec![];
            plan.continuation = Some(c);
            plan.kept = kept;
            plan_partitions(&mut plan, &tracks, &settings, node_memory);
        }
        plan.clusters = clusters::clusters(&plan.input, &tracks);
        plan.plan_groups(&tracks);
        put_plan(env.store(), env.scope(), plan, &blocks)
    }
}

fn index_item(input: &TaskInput) -> Result<usize, TaskFailure> {
    let [item] = input.items.as_slice() else { return Err(wrong_input("one item")) };
    item.parse().map_err(|_| wrong_input(format!("{item:?} is not an index")))
}

/// The maximum length of a chain: the task parameter `max`, which the second planning round
/// sets from the plan's parameters.
fn chain_max(params: &BTreeMap<String, String>) -> Option<u32> {
    params.get("max")?.parse().ok().filter(|m| *m > 0)
}

/// The segment index of a task, and the maximum length of its chain, checked against the value
/// of the plan.
fn segment_of(kind: &dyn TaskKind, input: &TaskInput, planned: u32) -> Result<(u32, u32), TaskFailure> {
    let index = input.segment.ok_or_else(|| wrong_input("a segment task with no index"))?;
    let max =
        kind.chain_length(&input.items, &input.params).ok_or_else(|| wrong_input("no maximum length"))?;
    if max != planned {
        return Err(wrong_input(format!("a maximum length of {max}, the plan says {planned}")));
    }
    if index == 0 || index > max {
        return Err(wrong_input(format!("segment {index} of a chain of at most {max}")));
    }
    Ok((index, max))
}

/// The state of a segment that ended with `continue`: the state that the next one reads.
fn continued(store: &dyn ArtifactStore, segment: &ContentHash) -> Result<ContentHash, TaskFailure> {
    let s = read_segment(store, segment)?;
    if s.status != ChainStatus::Continue {
        return Err(wrong_input(format!("segment {segment} ended the chain ({:?})", s.status)));
    }
    Ok(s.state)
}

impl TaskKind for ReconstructTask {
    fn info(&self) -> KindInfo {
        kind_info("c03.reconstruct")
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![CHAIN_RESOURCES]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        chain_task_memory(params)
    }

    /// One segment of the reconstruction chain of a component ([`parallaxcraft_sfm::reconstruct_segment`]):
    /// the plan, of whose tracks it reads those of the component ([`blocks`]), and for segment
    /// k > 1 the state of segment k − 1.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let k = index_item(input)?;
        let (plan, previous) = match input.inputs.as_slice() {
            [plan] => (plan, None),
            [plan, previous] => (plan, Some(previous)),
            _ => return Err(wrong_input("the plan, then the state of the segment before")),
        };
        let stored = StoredPlan::open(env.store(), plan)?;
        let (index, max) = segment_of(self, input, stored.plan.params.growth_max_segments)?;
        if (index == 1) != previous.is_none() {
            return Err(wrong_input(format!("segment {index} with {} inputs", input.inputs.len())));
        }
        let images: BTreeSet<u32> = stored
            .plan
            .units()
            .get(k)
            .ok_or_else(|| wrong_input(format!("the plan has no component or sub-model {k}")))?
            .iter()
            .copied()
            .collect();
        let slice = stored.growth_slice(&images);
        let plan = stored.read(env.store(), &slice)?;
        let previous: Option<ReconRecord> = match previous {
            Some(p) => Some(read_reconstruction(env.store(), &continued(env.store(), p)?)?),
            None => None,
        };
        let params = plan.params.with_reduced(reduced_param(input)?);
        let ctx = parallaxcraft_sfm::Ctx::new(&plan.input, &params);
        let seed = parallaxcraft_sfm::component_seed(SEED, k);
        let end =
            parallaxcraft_sfm::reconstruct_segment(&ctx, &images, seed, previous.as_ref(), index >= max)
                .map_err(wrong_input)?;
        env.check_cancel()?;
        let (status, record) = match end {
            SegmentEnd::Continue(r) => (ChainStatus::Continue, r),
            SegmentEnd::NoMoreImages(r) => (ChainStatus::NoMoreImages, r),
            SegmentEnd::NoStart(r) => (ChainStatus::Stalled, r),
            SegmentEnd::MaximumLength(r) => (ChainStatus::MaximumLength, r),
        };
        let state = put_reconstruction(env.store(), env.scope(), record)?;
        put_segment(env.store(), env.scope(), status, state)
    }

    fn chain_length(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        chain_max(params)
    }
}

impl TaskKind for LinksTask {
    fn info(&self) -> KindInfo {
        kind_info("c03.links")
    }

    /// It holds the parts of one cluster at a time, in the review mode one sub-model.
    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        let size = ComponentSize::of_params(params)?;
        let set = params.get(PARAM_SET_OBSERVATIONS)?.parse().ok()?;
        match params.get(PARAM_SHARED_TRACKS) {
            Some(shared) => Some(links_apart_memory(size, shared.parse().ok()?, set)),
            None => Some(links_memory(size, plan_observations_of(params)?, set)),
        }
    }

    /// The merge of the sub-models when the plan has a partition (kept apart in the review mode),
    /// then the link decision (none in the review mode), one cluster of parts at a time
    /// ([`clusters::link_clusters`]): the plan, then the end state of the reconstruction chain of
    /// each component or sub-model, in order. A merge or a join gives the parts after it with
    /// their plan.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let Some((plan, ends)) = input.inputs.split_first() else {
            return Err(wrong_input("the plan, then the reconstructions"));
        };
        let mut stored = StoredPlan::open(env.store(), plan)?;
        stored.read_arrays(env.store())?;
        let plan = &stored.plan;
        if ends.len() != plan.unit_sizes().len() {
            return Err(wrong_input("one reconstruction for each component or sub-model"));
        }
        // A continued run under `keep` never moves a kept base ([`parallaxcraft_sfm::link::decide_with`]).
        let keep =
            plan.input.base.is_some() && input.params.get(BASE).map(String::as_str) != Some(BASE_ADJUST);
        let mut parts = LinkedParts {
            env,
            stored: &stored,
            ends,
            writer: BlockWriter::new(env.store(), env.scope(), blocks::BLOCK_OBSERVATIONS),
            images: TrackImages::new(&plan.input.images, &plan.input.sensors),
            rebuilt: BTreeSet::new(),
        };
        let units = plan.units();
        let units = clusters::Units { images: &units, partitions: &plan.partitions };
        let linked =
            clusters::link_clusters(&plan.input, &plan.params, &plan.clusters, units, keep, &mut parts)?;
        env.check_cancel()?;
        let joined = match linked.parts {
            Some(list) => {
                let (tracks, blocks) = parts.tracks_after()?;
                let plan = plan_after(stored.plan, linked.joined, &list, &tracks);
                let plan = put_plan(env.store(), env.scope(), plan, &blocks)?;
                Some(JoinedParts { plan, parts: list.into_iter().map(|p| p.segment).collect() })
            }
            None => None,
        };
        let output = LinkOutput { record: linked.record, merge: linked.merge, joined };
        put_json(env.store(), env.scope(), LINKS_KIND, &output, &output.names())
    }
}

/// The plan of the parts after a merge or a join, whose tracks are those of `tracks`; `joined`:
/// its input when a join changed it.
fn plan_after(
    plan: OrientPlan,
    joined: Option<SfmInput>,
    parts: &[LinkedPart],
    tracks: &TrackImages,
) -> OrientPlan {
    let submodel_of = plan.primary_submodels().into_iter().collect();
    let input = joined.unwrap_or(plan.input);
    let components: Vec<BTreeSet<u32>> = parts.iter().map(|p| p.images.iter().copied().collect()).collect();
    // A kept point whose track a join changed is triangulated again.
    let mut kept = plan.kept;
    if !kept.is_empty() {
        let changed: BTreeSet<u32> = input.base.iter().flat_map(|b| b.changed.iter().copied()).collect();
        let left: BTreeSet<u32> = tracks.iter().map(|t| t.id).filter(|t| !changed.contains(t)).collect();
        kept.retain(|k| left.contains(&k.track));
    }
    let mut next = OrientPlan {
        kept,
        groups: parallaxcraft_sfm::part_groups(&input, &plan.params, &components),
        sizes: component_sizes(&input.images, tracks, &components, &plan.params),
        components: components.into_iter().map(|c| c.into_iter().collect()).collect(),
        input,
        partitions: vec![],
        submodel_sizes: vec![],
        submodel_of,
        reductions: vec![],
        clusters: vec![],
        ..plan
    };
    next.plan_groups(tracks);
    next
}

/// Where the link task reads the clusters of a plan and puts what it makes of them.
struct LinkedParts<'a> {
    env: &'a dyn TaskEnv,
    stored: &'a StoredPlan,
    /// The end of each reconstruction chain.
    ends: &'a [ContentHash],
    /// The tracks of the clusters that joined something, and which these are.
    writer: BlockWriter<'a>,
    images: TrackImages,
    rebuilt: BTreeSet<usize>,
}

/// A part that the link task wrote: a finished reconstruction, and its images.
#[derive(Clone)]
struct LinkedPart {
    segment: ContentHash,
    images: Vec<u32>,
}

impl LinkedParts<'_> {
    /// The tracks after the joins: the images of each, by track id, and the blocks. Those of the
    /// clusters that joined nothing pass from the plan's blocks into the new ones; with no join
    /// the blocks stay.
    fn tracks_after(mut self) -> Result<(TrackImages, Vec<Block>), TaskFailure> {
        let joined = !self.rebuilt.is_empty();
        let clusters = self.stored.plan.clusters.iter().enumerate();
        let left = clusters.filter(|(c, _)| !self.rebuilt.contains(c)).flat_map(|(_, c)| &c.images);
        let left: BTreeSet<u32> = left.copied().collect();
        blocks::each_track(
            self.env.store(),
            &self.stored.blocks,
            &TrackSlice::adjustment(&left),
            &mut |t| {
                self.images.push(&t);
                if joined { self.writer.push(&t) } else { Ok(()) }
            },
        )?;
        let blocks = if joined { self.writer.finish()? } else { self.stored.blocks.clone() };
        Ok((self.images.by_id(), blocks))
    }
}

impl ClusterStore for LinkedParts<'_> {
    type Part = LinkedPart;
    type Error = TaskFailure;

    fn tracks(&self, cluster: usize) -> Result<Vec<TrackIn>, TaskFailure> {
        self.env.check_cancel()?;
        let images = self.stored.plan.clusters[cluster].images.iter().copied().collect();
        blocks::read_tracks(self.env.store(), &self.stored.blocks, &TrackSlice::adjustment(&images))
    }

    fn grown_on(&self, images: &BTreeSet<u32>) -> Result<Vec<TrackIn>, TaskFailure> {
        self.env.check_cancel()?;
        blocks::read_tracks(self.env.store(), &self.stored.blocks, &TrackSlice::growth(images))
    }

    fn unit(&self, unit: usize) -> Result<ReconRecord, TaskFailure> {
        self.env.check_cancel()?;
        let end = &self.ends[unit];
        let s = read_segment(self.env.store(), end)?;
        let record = read_reconstruction(self.env.store(), &s.state)?;
        if !s.status.done() || record.growth.is_some() {
            return Err(wrong_input(format!("the reconstruction {end} has not ended")));
        }
        Ok(record)
    }

    fn put(&mut self, part: ReconRecord) -> Result<LinkedPart, TaskFailure> {
        let images = part.images.clone();
        let state = put_reconstruction(self.env.store(), self.env.scope(), part)?;
        let segment = put_segment(self.env.store(), self.env.scope(), ChainStatus::NoMoreImages, state)?;
        Ok(LinkedPart { segment, images })
    }

    fn part(&self, part: &LinkedPart) -> Result<ReconRecord, TaskFailure> {
        read_reconstruction(self.env.store(), &read_segment(self.env.store(), &part.segment)?.state)
    }

    fn rebuilt(&mut self, cluster: usize, tracks: Vec<TrackIn>) -> Result<(), TaskFailure> {
        self.rebuilt.insert(cluster);
        for t in &tracks {
            self.images.push(t);
            self.writer.push(t)?;
        }
        Ok(())
    }
}

impl TaskKind for AdjustTask {
    fn info(&self) -> KindInfo {
        kind_info("c03.adjust")
    }

    fn resources(&self, _items: &[String], _params: &BTreeMap<String, String>) -> Vec<Resources> {
        vec![CHAIN_RESOURCES]
    }

    fn memory(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u64> {
        chain_task_memory(params)
    }

    /// One round of the end sequence of a group ([`parallaxcraft_sfm::end_round`]): the plan, of
    /// whose tracks it reads those that the group sees ([`blocks`]), the end state of the
    /// reconstruction chain of each component of the group, and for segment k > 1 the state of
    /// segment k − 1.
    fn run(&self, input: &TaskInput, env: &dyn TaskEnv) -> Result<ContentHash, TaskFailure> {
        let g = index_item(input)?;
        let Some((plan, rest)) = input.inputs.split_first() else {
            return Err(wrong_input("the plan, then the reconstructions"));
        };
        let stored = StoredPlan::open(env.store(), plan)?;
        // `base` = `adjust`: the ordinary end sequence, the base gives start values only.
        let keep = input.params.get(BASE).map(String::as_str) != Some(BASE_ADJUST);
        let steps = solve_steps_of(&input.params)?;
        let planned = adjust_chain_max(&stored.plan.params, steps, keep && stored.plan.input.base.is_some());
        let (index, _) = segment_of(self, input, planned)?;
        let members = stored
            .plan
            .groups
            .get(g)
            .cloned()
            .ok_or_else(|| wrong_input(format!("the plan has no group {g}")))?;
        let images = stored.plan.group_images(g);
        let slice = stored.group_slice(&images);
        let mut plan = stored.read(env.store(), &slice)?;
        // Fewer tie points (plans/fv/sparse.md §5.6): the tracks the lower limit leaves out are
        // not selected for the end sequence and the track extension, and are triangulated after.
        let deferred = match tie_limit_of(&input.params) {
            Some(limit) => plan.group_tracks(&TrackImages::of(&plan.input), g).deferred(limit),
            None => vec![],
        };
        for &ti in &deferred {
            plan.input.tracks[ti].selected = false;
        }
        let deferred_ids: BTreeSet<u32> = deferred.iter().map(|&ti| plan.input.tracks[ti].id).collect();
        let (ends, previous) = match (index, rest.split_last()) {
            (1, _) => (rest, None),
            (_, Some((previous, ends))) => (ends, Some(previous)),
            (_, None) => return Err(wrong_input("no state of the segment before")),
        };
        if members.len() != ends.len() {
            return Err(wrong_input("one reconstruction for each component of the group"));
        }
        // One reconstruction for each start of each chain, in the order of the chains and starts.
        let mut records: Vec<ReconRecord> = Vec::with_capacity(ends.len());
        for end in ends {
            let s = read_segment(env.store(), end)?;
            let record = read_reconstruction(env.store(), &s.state)?;
            if !s.status.done() || record.growth.is_some() {
                return Err(wrong_input(format!("the reconstruction {end} has not ended")));
            }
            records.extend(record.parts());
        }
        let mut parts: Vec<_> = records.iter().filter_map(|r| r.recon(&plan.input)).collect();
        for part in &mut parts {
            part.points.retain(|key, _| !deferred_ids.contains(&key.0));
        }
        if parts.is_empty() {
            // No component of the group started: nothing to adjust.
            let outcome = GroupOutcome {
                group: g as u32,
                records,
                result: None,
                posed_after: vec![],
                extension: None,
                verified_again: None,
                tie_points: None,
                unfit: vec![],
            };
            let state = put_group_outcome(env.store(), env.scope(), outcome)?;
            return put_segment(env.store(), env.scope(), ChainStatus::Stalled, state);
        }
        let params = plan.params.with_reduced(reduced_param(input)?);
        let ctx = if keep {
            parallaxcraft_sfm::Ctx::new(&plan.input, &params)
        } else {
            parallaxcraft_sfm::Ctx::new(&plan.input, &params).without_base()
        };
        let state: EndState = match previous {
            None => parallaxcraft_sfm::end_begin(&ctx, &parts),
            Some(p) => read_end_state(env.store(), &continued(env.store(), p)?)?,
        };
        if state.segment != index {
            return Err(wrong_input(format!("segment {index} read the state of segment {}", state.segment)));
        }
        let end =
            parallaxcraft_sfm::end_round(&ctx, &state, steps.map(|n| n as usize)).map_err(wrong_input)?;
        env.check_cancel()?;
        match end {
            RoundEnd::Continue(next) => {
                let state = put_end_state(env.store(), env.scope(), next)?;
                put_segment(env.store(), env.scope(), ChainStatus::Continue, state)
            }
            RoundEnd::Done(mut result, mut status) => {
                // The verification again after a calibration change (sparse §5.5; [`again`]) and
                // the track extension with known poses on the published components, then the
                // end sequence again on the tracks they extended or added, once for both (sparse
                // §5.5 "Track extension with known poses"); in this segment, since its input is
                // the extended tracks.
                let (mut extension, mut verified_again) = (None, None);
                let mut changed: Option<SfmInput> = None;
                if params.again.on
                    && result.failure.is_none()
                    && deferred.is_empty()
                    && plan.input.base.is_none()
                {
                    let cancel = || env.check_cancel();
                    let (joined, record) =
                        again::verify_again(env.store(), &plan, &plan.input, &params, &result, &cancel)?;
                    env.check_cancel()?;
                    changed = joined;
                    verified_again = Some(record);
                }
                // The images that merged sub-models left without a pose are tried on the adjusted
                // model (sparse §5.5 "Images that no sub-model posed").
                let left = if params.global_adjustment && !plan.submodel_of.is_empty() {
                    parallaxcraft_sfm::left_after_end(&records, &result)
                } else {
                    BTreeSet::new()
                };
                let current = changed.as_ref().unwrap_or(&plan.input);
                let after = parallaxcraft_sfm::grow_after_end(current, &params, &result, left, keep);
                env.check_cancel()?;
                if params.extend.on && result.failure.is_none() {
                    let keys = PlanKeys { store: env.store(), images: &plan.images };
                    let (extended, record) =
                        parallaxcraft_sfm::extend::extend(current, &params, &after.records, &keys)
                            .map_err(|e| wrong_input(format!("the track extension: {e}")))?;
                    env.check_cancel()?;
                    if extended.is_some() {
                        changed = extended;
                    }
                    extension = Some(record);
                }
                let mut posed_after = Vec::new();
                if changed.is_some() || !after.posed.is_empty() {
                    let input = changed.as_ref().unwrap_or(&plan.input);
                    let again = parallaxcraft_sfm::adjust_after_end(
                        input,
                        &params,
                        &result,
                        &after,
                        changed.is_some(),
                        keep,
                    );
                    env.check_cancel()?;
                    if let Some(r) = verified_again.as_mut().filter(|_| changed.is_some()) {
                        (r.adjusted, r.kept) = (true, again.is_some());
                    }
                    if let Some((again, grown)) = again {
                        if grown {
                            for r in &mut records {
                                r.not_oriented.retain(|(i, _)| !after.posed.contains(i));
                            }
                            let posed = again.components.iter().flat_map(|c| &c.images).map(|p| p.image);
                            posed_after = posed.filter(|i| after.posed.contains(i)).collect();
                            posed_after.sort_unstable();
                        }
                        status = if again.components.iter().all(|c| c.settled) {
                            ChainStatus::Converged
                        } else {
                            ChainStatus::MaximumLength
                        };
                        result = again;
                    }
                }
                // Every engine ends here, so here the camera model is checked against the lens.
                let unfit = {
                    let input = changed.as_ref().unwrap_or(&plan.input);
                    let ctx = parallaxcraft_sfm::Ctx::new(input, &params);
                    parallaxcraft_sfm::evidence::unfit_lenses(&ctx, &result, &params.global.evidence, SEED)
                };
                env.check_cancel()?;
                let tie_points = match tie_limit_of(&input.params) {
                    Some(limit) => {
                        for &ti in &deferred {
                            plan.input.tracks[ti].selected = true;
                        }
                        let full = parallaxcraft_sfm::Ctx::new(&plan.input, &params);
                        let ctx = if keep { full } else { full.without_base() };
                        let batch = ComponentSize::of_params(&input.params).map_or(1, |s| s.points) as usize;
                        let after = parallaxcraft_sfm::triangulate_after(&ctx, &mut result, &deferred, batch);
                        env.check_cancel()?;
                        Some(tie_point_reduction(&input.params, limit, &after)?)
                    }
                    None => None,
                };
                let outcome = GroupOutcome {
                    group: g as u32,
                    records,
                    result: Some(result),
                    posed_after,
                    extension,
                    verified_again,
                    tie_points,
                    unfit,
                };
                let state = put_group_outcome(env.store(), env.scope(), outcome)?;
                put_segment(env.store(), env.scope(), status, state)
            }
        }
    }

    fn chain_length(&self, _items: &[String], params: &BTreeMap<String, String>) -> Option<u32> {
        chain_max(params)
    }
}

/// The third round: one adjustment chain for each group. When the link task joined nothing, the
/// groups of the plan, each reading the ends of its reconstruction chains; else the groups of the
/// joined parts, each reading its parts from the link task's output.
fn adjust_round(
    inputs: &StageInputs<'_>,
    first: StoredPlan,
    output: ContentHash,
) -> Result<Planned, StageError> {
    let state: LinkOutput = get_json(inputs.store, &task_output(inputs, "links")?, LINKS_KIND)?;
    let joined = state.joined.as_ref();
    let stored = match joined {
        Some(j) => StoredPlan::open(inputs.store, &j.plan)?,
        None => first,
    };
    let plan = &stored.plan;
    let (budget, forced, trial) = (inputs.budget, reduced_forced()?, tie_limit_trial()?);
    let steps_trial = solve_steps_trial()?;
    let base = base_param(inputs, plan)?;
    let mut tasks = Vec::new();
    for (g, members) in plan.groups.iter().enumerate() {
        let size = group_size(plan, members);
        let read = stored.group_reads(g);
        let ladder = plan.reductions.get(g).map_or(&[][..], Vec::as_slice);
        let adjustment = adjustment_for(size, ladder, read, &budget, forced, trial)?;
        let steps = steps_trial.or(adjustment.solve_steps(size, plan.params.solve.max_iterations));
        let kept_base = base.as_ref().is_some_and(|(_, word)| word == BASE_KEEP);
        let (inputs, after) = match &joined {
            None => (vec![output], members.iter().map(|k| format!("reconstruct-{k}")).collect()),
            Some(j) => {
                let mut list = vec![j.plan];
                for &k in members {
                    list.push(
                        *j.parts.get(k).ok_or_else(|| StageError::Invalid(format!("no joined part {k}")))?,
                    );
                }
                (list, vec![])
            }
        };
        tasks.push(PlannedTask {
            name: format!("adjust-{g}"),
            kind: &ADJUST,
            items: vec![g.to_string()],
            item_specs: vec![],
            inputs,
            after,
            after_items: vec![],
            params: BTreeMap::from_iter(
                [("max".to_string(), adjust_chain_max(&plan.params, steps, kept_base).to_string())]
                    .into_iter()
                    .chain(adjustment.params(size, read))
                    .chain(steps.map(|n| (PARAM_SOLVE_STEPS.to_string(), n.to_string())))
                    .chain(base.clone()),
            ),
        });
    }
    Ok(Planned { tasks, complete: true })
}

/// The size of the group of components `members`: the sum of theirs.
fn group_size(plan: &OrientPlan, members: &[usize]) -> ComponentSize {
    members
        .iter()
        .map(|&k| plan.sizes.get(k).copied().unwrap_or_default())
        .fold(ComponentSize::default(), ComponentSize::add)
}

/// The `base` parameter of the link and adjustment tasks of a continued plan (none otherwise).
fn base_param(inputs: &StageInputs<'_>, plan: &OrientPlan) -> Result<Option<(String, String)>, StageError> {
    if plan.input.base.is_none() {
        return Ok(None);
    }
    let settings = Settings::read(inputs.settings).map_err(StageError::Invalid)?;
    let word = if settings.adjust_base { BASE_ADJUST } else { BASE_KEEP };
    Ok(Some((BASE.to_string(), word.to_string())))
}

/// The output of the link task, when the stage has one.
fn link_output(inputs: &StageInputs<'_>) -> Result<Option<LinkOutput>, StageError> {
    match inputs.tasks.iter().find(|t| t.name == "links").and_then(|t| t.output) {
        Some(o) => Ok(Some(get_json(inputs.store, &o, LINKS_KIND)?)),
        None => Ok(None),
    }
}

fn task_output(inputs: &StageInputs<'_>, name: &str) -> Result<ContentHash, StageError> {
    inputs
        .tasks
        .iter()
        .find(|t| t.name == name)
        .and_then(|t| t.output)
        .ok_or_else(|| StageError::Invalid(format!("the {name} task has no output")))
}

/// The outcome of a group: the end state of its adjustment chain (plans/fv/jobs.md §4.3: the
/// commit step reads only the last segment of each chain).
fn group_outcome(
    inputs: &StageInputs<'_>,
    ends: &BTreeMap<String, ChainEnd>,
    g: usize,
) -> Result<GroupOutcome, StageError> {
    let chain = format!("adjust-{g}");
    let end = ends.get(&chain).ok_or_else(|| StageError::Invalid(format!("no chain {chain}")))?;
    let (Some(state), Some(status)) = (end.state, end.status) else {
        return Err(StageError::Invalid(format!("the chain {chain} has no committed end")));
    };
    if !status.done() {
        return Err(StageError::Invalid(format!("the chain {chain} has not ended")));
    }
    let s = read_segment(inputs.store, &state)?;
    Ok(read_group_outcome(inputs.store, &s.state)?)
}

/// The C3 package.
#[derive(Debug)]
pub struct OrientPackage;

pub static STAGE: OrientPackage = OrientPackage;

impl StagePackage for OrientPackage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &KINDS
    }

    /// A continued orientation reads the published one.
    fn keyed_current(&self, settings: &BTreeMap<String, String>) -> bool {
        settings.get(START).is_some_and(|s| s == START_CONTINUE)
    }

    fn plan(&self, inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        let bound = |r: &str| {
            inputs.reads.get(r).copied().ok_or_else(|| StageError::Invalid(format!("{r} is not bound")))
        };
        if inputs.tasks.is_empty() {
            let settings = Settings::read(inputs.settings).map_err(StageError::Invalid)?;
            let mut params = settings.canonical();
            let mut task_inputs = vec![bound("c01")?, bound("c02")?];
            // A continued run reads the published orientation; with none it plans a new one.
            if let Some(current) = inputs.current.filter(|_| settings.continued) {
                // A continued orientation has no sub-model review mode (plans/fv/sparse.md §5.5
                // "Scale and partition", M2-09): its sub-models with kept images grow in the base's
                // frame on its held calibrations, so they are one model with the base already, and
                // publishing them apart would only split the kept cameras of a base component; a
                // review product is never a base nor an input of dense matching.
                if !settings.global_adjustment {
                    return Err(StageError::Invalid(format!(
                        "{START} = {START_CONTINUE} has no sub-model review mode: {GLOBAL_ADJUSTMENT} \
                         = off needs {START} = new"
                    )));
                }
                task_inputs.push(continued::base_of(inputs.store, &current, &bound("c02")?)?);
                params.insert(START.into(), START_CONTINUE.into());
            }
            if settings.needs_node_memory() {
                params.insert(PARAM_NODE_MEMORY.to_string(), inputs.budget.memory.to_string());
            }
            let observations = matches_observations(inputs.store, &bound("c02")?)?;
            Room::of(&inputs.budget, 1).holds(
                plan_memory(observations, params.contains_key(START)),
                &format!("the plan of {observations} observations"),
            )?;
            params.insert(PARAM_MATCHES_OBSERVATIONS.to_string(), observations.to_string());
            let task = PlannedTask {
                name: "plan".into(),
                kind: &PLAN,
                items: vec![],
                item_specs: vec![],
                inputs: task_inputs,
                after: vec![],
                after_items: vec![],
                params,
            };
            return Ok(Planned { tasks: vec![task], complete: false });
        }
        let output = task_output(inputs, "plan")?;
        let stored = StoredPlan::open(inputs.store, &output)?;
        if inputs.tasks.iter().any(|t| t.name == "links") {
            return adjust_round(inputs, stored, output);
        }
        let plan = &stored.plan;
        // The second round: the reconstruction chains of the components or sub-models, from the
        // plan (each task starts a chain named by it), and the link task after all of them.
        let mut tasks = Vec::new();
        let forced = reduced_forced()?;
        // Merged sub-models are adjusted together: a group that the node cannot adjust is refused
        // before any chain runs (plans/fv/sparse.md §5.6: leaving out the global adjustment is
        // the user's choice, never a fallback).
        if !plan.partitions.is_empty() && plan.params.global_adjustment {
            let trial = tie_limit_trial()?;
            for (g, members) in plan.groups.iter().enumerate() {
                let ladder = plan.reductions.get(g).map_or(&[][..], Vec::as_slice);
                let (size, read) = (group_size(plan, members), stored.group_reads(g));
                adjustment_for(size, ladder, read, &inputs.budget, forced, trial)?;
            }
        }
        let sizes = plan.unit_sizes();
        for (k, &size) in sizes.iter().enumerate() {
            let read = stored.growth_reads(size);
            let reduced = reduced_for(size, read, &inputs.budget, forced)?;
            tasks.push(PlannedTask {
                name: format!("reconstruct-{k}"),
                kind: &RECONSTRUCT,
                items: vec![k.to_string()],
                item_specs: vec![],
                inputs: vec![output],
                after: vec![],
                after_items: vec![],
                params: BTreeMap::from_iter(
                    [("max".to_string(), plan.params.growth_max_segments.to_string())]
                        .into_iter()
                        .chain(size.chain_params(read, reduced)),
                ),
            });
        }
        if sizes.is_empty() {
            return Ok(Planned { tasks, complete: true });
        }
        let links = links_params(plan, stored.observations(), &inputs.budget)?;
        tasks.push(PlannedTask {
            name: "links".into(),
            kind: &LINKS,
            items: vec![],
            item_specs: vec![],
            inputs: vec![output],
            after: (0..sizes.len()).map(|k| format!("reconstruct-{k}")).collect(),
            after_items: vec![],
            params: links.into_iter().chain(base_param(inputs, plan)?).collect(),
        });
        Ok(Planned { tasks, complete: false })
    }

    fn assemble(&self, inputs: &StageInputs<'_>, scope: &TempScope) -> Result<Assembled, StageError> {
        let mut stored = StoredPlan::open(inputs.store, &task_output(inputs, "plan")?)?;
        let plan = &stored.plan;
        // A continued run with nothing to orient: its base stays the product.
        if let Some(c) = plan.continuation.as_ref().filter(|c| c.up_to_date) {
            let content = product_of(inputs.store, &c.base)?;
            return Ok(Assembled::Product { header: c.base, content: Box::new(content) });
        }
        let links = link_output(inputs)?;
        let mut partition = match links.as_ref().and_then(|l| l.merge.as_ref()) {
            Some(m) => Some(
                partition_review(plan, m).map_err(|e| StageError::Invalid(format!("product check: {e}")))?,
            ),
            None => None,
        };
        let tried = links
            .as_ref()
            .map(|l| parallaxcraft_sfm::attach::reasons(&plan.input, &l.record.attached))
            .unwrap_or_default();
        if let Some(j) = links.as_ref().and_then(|l| l.joined.as_ref()) {
            stored = StoredPlan::open(inputs.store, &j.plan)?;
        }
        let kept = stored.kept(inputs.store)?;
        let mut plan = stored.plan;
        // The images with no start that the link task tried: oriented, or not with its reason.
        for (image, why) in tried {
            plan.not_oriented.retain(|(k, _)| *k != image);
            if let Some(why) = why {
                plan.not_oriented.push((image, why));
            }
        }
        plan.not_oriented.sort();
        let ends = chain_ends(inputs.tasks);
        let outcomes: Vec<GroupOutcome> =
            (0..plan.groups.len()).map(|g| group_outcome(inputs, &ends, g)).collect::<Result<_, _>>()?;
        let built = match &plan.continuation {
            None => build_product(&plan, &outcomes),
            Some(c) => {
                let base = continued::read_base(inputs.store, &c.base)?;
                let keep = base_param(inputs, &plan)?.is_some_and(|(_, w)| w == BASE_KEEP);
                continued::build_continued(&plan, &outcomes, &base, &kept, keep)
            }
        }
        .map_err(|e| StageError::Invalid(format!("product check: {e}")))?;
        let Some(mut built) = built else {
            return Ok(Assembled::NoValidSolution { reason: no_component_reason(&plan, &outcomes) });
        };
        if let Some(p) = partition.as_mut() {
            // Those posed at the merge and those posed on the adjusted model, with a pose at the end.
            for &i in outcomes.iter().flat_map(|o| &o.posed_after) {
                p.posed_after.extend(plan.images.get(i as usize).map(|m| m.id));
            }
            let posed: BTreeSet<ImageId> =
                built.components.iter().flat_map(|c| &c.cameras).map(|k| k.image).collect();
            p.posed_after.retain(|i| posed.contains(i));
            p.posed_after.sort();
            p.posed_after.dedup();
        }
        built.review.partition = partition;
        let mut extension: Option<ExtendRecord> = None;
        for record in outcomes.iter().filter_map(|o| o.extension.as_ref()) {
            extension.get_or_insert_with(ExtendRecord::default).add(record);
        }
        if let Some(e) = extension.filter(|e| e.predicted > 0) {
            built.review.extension = Some(ExtensionReview {
                predicted: e.predicted,
                in_band: e.in_band,
                distinct: e.distinct,
                one_to_one: e.one_to_one,
                added: e.added,
                tracks: e.tracks,
            });
        }
        let mut verified_again: Option<again::AgainRecord> = None;
        for record in outcomes.iter().filter_map(|o| o.verified_again.as_ref()) {
            let total = verified_again.get_or_insert_with(Default::default);
            total.add(record);
            total.adjusted |= record.adjusted;
        }
        if let Some(a) = verified_again.filter(|a| a.sensors.iter().any(|s| s.changed)) {
            let count = |f: fn(&again::AgainRecord) -> bool| {
                outcomes.iter().filter_map(|o| o.verified_again.as_ref()).filter(|r| f(r)).count() as u32
            };
            let j = &a.join;
            built.review.verify_again = Some(VerifyAgainReview {
                sensors: a
                    .sensors
                    .iter()
                    .map(|s| SensorChangeReview {
                        sensor: plan.sensors[s.sensor],
                        moved_px: s.moved_px,
                        gained: s.gained,
                        lost: s.lost,
                        changed: s.changed,
                    })
                    .collect(),
                pairs: a.pairs,
                verified: a.verified,
                inliers_before: a.inliers_before,
                inliers_after: a.inliers_after,
                new_matches: a.new_matches,
                masked: a.masked,
                in_track: j.in_track,
                extended: j.extended,
                tracks_extended: j.tracks_extended,
                new_tracks: j.new_tracks,
                new_observations: j.new_observations,
                over_limit: j.over_limit,
                conflicts: j.conflicts,
                adjusted: count(|r| r.adjusted),
                kept: count(|r| r.kept),
            });
        }
        if let Some(l) = links.filter(|l| !l.record.is_empty()) {
            built.review.links = Some(
                link_review(&plan, &l.record)
                    .map_err(|e| StageError::Invalid(format!("product check: {e}")))?,
            );
        }
        let mut payloads = vec![RoleHash {
            role: REVIEW_ROLE.into(),
            hash: put_json(inputs.store, scope, REVIEW_KIND, &built.review, &review_names(&built.review))?,
        }];
        for c in &built.components {
            let hash = put_json(inputs.store, scope, COMPONENT_KIND, c, &component_names(c))?;
            payloads.push(RoleHash { role: format!("{COMPONENT_ROLE}{}", c.id.0), hash });
        }
        let mut content = ProductContent {
            product: INFO.output.into(),
            product_version: PRODUCT_VERSION,
            payloads,
            inputs: ["c01", "c02"]
                .iter()
                .filter_map(|r| inputs.reads.get(*r).map(|h| RoleHash { role: (*r).into(), hash: *h }))
                .chain(
                    plan.continuation
                        .as_ref()
                        .map(|c| RoleHash { role: continued::BASE_ROLE.into(), hash: c.base }),
                )
                .collect(),
            frame: None,
            defines: built
                .components
                .iter()
                .flat_map(|c| {
                    [
                        LocalEntity { entity: "component".into(), local: c.id },
                        LocalEntity { entity: "frame".into(), local: c.id },
                    ]
                })
                .collect(),
            solution_status: built.status,
            usable: built.usable,
            items: built.items,
            limits: built.limits,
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

/// The review of the partition and merge, from the first plan (its sub-models) and the merge
/// record.
pub fn partition_review(
    plan: &OrientPlan,
    m: &parallaxcraft_sfm::MergeRecord,
) -> Result<PartitionReview, String> {
    let id = |k: u32| plan.images.get(k as usize).map(|i| i.id).ok_or_else(|| format!("no image {k}"));
    let ids = |list: &[u32]| list.iter().map(|k| id(*k)).collect::<Result<Vec<_>, _>>();
    let mut submodels = Vec::new();
    let mut borders = Vec::new();
    for (c, p) in plan.partitions.iter().enumerate() {
        let first = submodels.len() as u32;
        for b in &p.borders {
            borders.push(BorderReview {
                submodels: [first + b.a, first + b.b],
                pairs: b.pairs,
                cameras: b.cameras,
                tracks: b.tracks,
                weak: b.weak,
                base: b.base,
            });
        }
        for s in &p.submodels {
            submodels.push(SubModelReview {
                component: c as u32,
                images: ids(&s.core)?,
                copies: ids(&s.copies)?,
            });
        }
    }
    let outcome = |o: parallaxcraft_sfm::link::Outcome| {
        match o {
            parallaxcraft_sfm::link::Outcome::Accepted => "accepted",
            parallaxcraft_sfm::link::Outcome::Rejected => "rejected",
            parallaxcraft_sfm::link::Outcome::Unresolved => "unresolved",
        }
        .to_string()
    };
    Ok(PartitionReview {
        globally_adjusted: plan.params.global_adjustment,
        submodels,
        borders,
        decisions: m
            .decisions
            .iter()
            .map(|d| MergeDecisionReview {
                submodels: d.submodels,
                cameras: d.cameras,
                points: d.points,
                outcome: outcome(d.outcome),
                reason: d.reason.clone(),
                scale: d.fit.as_ref().map(|f| f.scale),
                inliers: d.fit.as_ref().map_or(0, |f| f.inliers),
                held_out: d.held_out,
                joint: d.joint,
            })
            .collect(),
        joint_solves: m.solves.len() as u32,
        joint_rejected: m.solves.iter().map(|s| s.rejected).sum(),
        parts_out: m.merged.len() as u32,
        copies_replaced: m.copies_replaced,
        copies_removed: m.copies_removed,
        posed_after: ids(&m.posed_after)?,
    })
}

/// The limit code of an orientation of the sub-model review mode: no global adjustment.
pub const NOT_GLOBALLY_ADJUSTED: &str = "not_globally_adjusted";

/// The limit code of an orientation with a sensor whose frame model does not project its lens
/// ([`parallaxcraft_sfm::evidence::unfit_lenses`], plans/fv/sparse.md §5.1 "Frame or fisheye for
/// wide lenses").
pub const CAMERA_MODEL_DOES_NOT_FIT: &str = "camera_model_does_not_fit";

/// The orientation was made in the sub-model review mode ([`NOT_GLOBALLY_ADJUSTED`]): dense
/// matching refuses it (plans/fv/sparse.md §5.5 "Sub-model review mode (R1)").
pub fn not_globally_adjusted(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
) -> Result<bool, TaskFailure> {
    Ok(product_of(store, orientation)?.limits.iter().any(|l| l.code == NOT_GLOBALLY_ADJUSTED))
}

/// A component of the orientation converged on a kept base ([`continued::KEPT_BASE`]): the
/// depth stage then reads its base orientations too.
pub fn converged_on_kept_base(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
) -> Result<bool, TaskFailure> {
    Ok(product_of(store, orientation)?.limits.iter().any(|l| l.code == continued::KEPT_BASE))
}

/// The product of an orientation before it is stored.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub components: Vec<Component>,
    pub review: Review,
    pub status: SolutionStatus,
    pub usable: BTreeMap<String, String>,
    pub items: ItemTally,
    pub limits: Vec<Limit>,
}

/// The stable code of a reason: the text before the first `:` or ` (`.
fn code_of(reason: &str) -> &str {
    let end = reason.find([':', '(']).unwrap_or(reason.len());
    reason[..end].trim()
}

fn no_component_reason(plan: &OrientPlan, outcomes: &[GroupOutcome]) -> String {
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    for (_, r) in not_oriented(plan, outcomes) {
        *reasons.entry(code_of(&r).to_string()).or_default() += 1;
    }
    let list: Vec<String> = reasons.iter().map(|(c, n)| format!("{c} ({n})")).collect();
    format!(
        "no_valid_component: no component converged and passed its checks; not oriented: {}",
        list.join(", ")
    )
}

/// The reason of each image that is not oriented, by local index (the first reason given).
fn not_oriented(plan: &OrientPlan, outcomes: &[GroupOutcome]) -> BTreeMap<u32, String> {
    let mut out: BTreeMap<u32, String> = BTreeMap::new();
    for (i, r) in &plan.not_oriented {
        out.entry(*i).or_insert_with(|| r.clone());
    }
    for o in outcomes {
        if let Some(result) = &o.result {
            for (i, r) in &result.not_oriented {
                out.insert(*i, r.clone());
            }
        }
        for rec in &o.records {
            for (i, r) in &rec.not_oriented {
                out.entry(*i).or_insert_with(|| r.clone());
            }
        }
    }
    out
}

fn residuals(r: &parallaxcraft_sfm::end::Residuals) -> Residuals {
    Residuals {
        count: r.count,
        rms_px: r.rms_px,
        mean_px: r.mean_px,
        p50_px: r.p50_px,
        p90_px: r.p90_px,
        p95_px: r.p95_px,
        max_px: r.max_px,
        rms_normalised: r.rms_normalised,
        max_normalised: r.max_normalised,
        p50_normalised: r.p50_normalised,
        p90_normalised: r.p90_normalised,
        p95_normalised: r.p95_normalised,
    }
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// The review of a link-decision record, with image ids.
pub fn link_review(plan: &OrientPlan, r: &parallaxcraft_sfm::LinkRecord) -> Result<LinkReview, String> {
    let id = |k: u32| plan.images.get(k as usize).map(|i| i.id).ok_or_else(|| format!("no image {k}"));
    let pair = |(a, b): (u32, u32)| -> Result<[ImageId; 2], String> { Ok([id(a)?, id(b)?]) };
    let mut out = LinkReview {
        decisions: Vec::with_capacity(r.decisions.len()),
        open: Vec::with_capacity(r.open.len()),
        parts_in: r.parts_in,
        parts_out: r.parts_out,
        tracks_joined: r.tracks_joined,
        joins_refused: r.joins_refused,
        stationary_candidates: r.stationary_candidates,
        stationary_removed: r.stationary_removed,
        no_start: Vec::with_capacity(r.attached.len()),
    };
    for d in &r.decisions {
        out.decisions.push(LinkDecisionReview {
            part_images: d.part_images.clone(),
            links: d.links.iter().map(|l| pair(*l)).collect::<Result<_, _>>()?,
            shared: d.shared,
            matched: d.matched,
            dropped: d.dropped,
            fit_set: d.fit_set,
            check_set: d.check_set,
            outcome: match d.outcome {
                parallaxcraft_sfm::link::Outcome::Accepted => "accepted",
                parallaxcraft_sfm::link::Outcome::Rejected => "rejected",
                parallaxcraft_sfm::link::Outcome::Unresolved => "unresolved",
            }
            .into(),
            reason: d.reason.clone(),
            fit: d.fit.as_ref().map(|f| LinkFit {
                scale: f.scale,
                rotation_deg: f.rotation_deg,
                move_share: f.move_share,
                rms: f.rms,
                condition: f.condition,
                inliers: f.inliers,
            }),
            held_out: d.held_out,
        });
    }
    for (a, b, why) in &r.open {
        out.open.push(OpenLink { link: pair((*a, *b))?, reason: why.clone() });
    }
    for a in &r.attached {
        out.no_start.push(NoStartReview {
            image: id(a.image)?,
            oriented: a.part.is_some(),
            parts_passed: a.passed.len() as u32,
            correspondences: a.correspondences,
            joined: a.joined,
            focal: a.focal,
            reason: a.reason.clone(),
        });
    }
    Ok(out)
}

/// The published components, the review, and the status (a pure function; `Ok(None)` when no
/// component is published). `Err` names a failed product check.
pub fn build_product(plan: &OrientPlan, outcomes: &[GroupOutcome]) -> Result<Option<Built>, String> {
    let (components, review) = build_parts(plan, outcomes, false)?;
    finish_product(plan, outcomes, components, review, vec![])
}

/// The components and review records of the outcomes; `keep`: a continued run under `base` =
/// `keep`, whose components with kept cameras say so
/// ([`parallaxcraft_artifact::orientation::ContinuedComponent`]).
fn build_parts(
    plan: &OrientPlan,
    outcomes: &[GroupOutcome],
    keep: bool,
) -> Result<(Vec<Component>, Review), String> {
    let image = |k: u32| plan.images.get(k as usize).ok_or_else(|| format!("no image {k}"));
    let mut components = Vec::new();
    let mut review = Review::default();
    for o in outcomes {
        let members = plan.groups.get(o.group as usize).ok_or("an outcome of no group")?;
        let mut group_images: BTreeSet<ImageId> = BTreeSet::new();
        for k in members {
            for i in plan.components.get(*k).ok_or("a group of no component")? {
                group_images.insert(image(*i)?.id);
            }
        }
        let mut group = GroupReview {
            components: vec![],
            images: group_images.into_iter().collect(),
            failure: None,
            solves: vec![],
            calibrations: vec![],
            tie_points: o.tie_points.clone(),
        };
        let Some(result) = &o.result else {
            group.failure = Some("no_component_started".into());
            review.groups.push(group);
            continue;
        };
        group.failure = result.failure.clone();
        group.solves = result
            .solves
            .iter()
            .map(|s| SolveRecord {
                round: s.round,
                stop: s.stop.clone(),
                iterations: s.iterations,
                accepted: s.accepted,
                start_cost: s.start_cost,
                final_cost: s.final_cost,
                sigma0_squared: s.variance_factor.and_then(|v| finite(v.0)),
                degrees_of_freedom: s.variance_factor.map_or(0, |v| v.1),
                sigma0_approximate: s.variance_approximate,
                loss: s.loss.clone(),
                loss_scale: s.loss_scale,
                kinds: vec![("image_points".into(), s.image_points, s.image_points_mean_square)],
                rejected_before: s.rejected_before,
                rejected_normalised: s.rejected_normalised,
                rejected_cap: s.rejected_cap,
                reduced: s.reduced.clone(),
                inner_solves: s.inner_solves,
                inner_iterations: s.inner_iterations,
                inner_limited: s.inner_limited,
                inner_failed: s.inner_failed,
                cuts: s.cuts,
            })
            .collect();
        let sensor = |s: usize| plan.sensors.get(s).copied().ok_or_else(|| format!("no sensor {s}"));
        for s in &result.sensors {
            group.calibrations.push(CalibrationReview {
                sensor: sensor(s.sensor)?,
                terms: s.terms,
                saved: s.saved,
                effective: s.effective.clone(),
                sigma: s.sigma.iter().filter_map(|(t, v)| finite(*v).map(|v| (*t, v))).collect(),
                correlation: s.correlation.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect(),
                position_sigma_px: s.position_sigma_px.and_then(finite),
                residual_grid: parallaxcraft_artifact::orientation::ResidualGrid {
                    columns: s.residual_grid.columns,
                    rows: s.residual_grid.rows,
                    cells: s.residual_grid.cells.clone(),
                },
                radial: parallaxcraft_artifact::orientation::RadialProfile {
                    bins: s
                        .radial
                        .bins
                        .iter()
                        .map(|b| parallaxcraft_artifact::orientation::RadialBin {
                            radius_px: b.radius_px,
                            mean_px: b.mean_px,
                            standard_error_px: b.standard_error_px,
                            rms_px: b.rms_px,
                            tangential_rms_px: b.tangential_rms_px,
                            count: b.count,
                        })
                        .collect(),
                    unexplained: s.radial.unexplained,
                },
                unfit: o.unfit.iter().find(|u| u.sensor == s.sensor).map(|u| UnfitLens {
                    frame_closure: u.frame_closure,
                    fisheye_closure: u.fisheye_closure,
                    fisheye_f: u.fisheye_f,
                    pairs: u.pairs as u64,
                    off_deg: u.off_deg,
                }),
            });
        }
        if result.failure.is_none() {
            for c in &result.components {
                let id = LocalId(components.len() as u32);
                let component = component_of(plan, result, c, id, keep)?;
                // The start of the reconstruction that the component came from.
                let start = o
                    .records
                    .iter()
                    .find(|r| r.poses.iter().any(|(i, _)| *i == c.reference))
                    .and_then(|r| r.start.as_ref())
                    .map(|s| -> Result<StartRecord, String> {
                        Ok(StartRecord {
                            a: image(s.a)?.id,
                            b: image(s.b)?.id,
                            third: Some(image(s.third)?.id),
                            weak: s.weak,
                            points: s.points as u64,
                            median_angle_deg: s.median_angle_deg,
                            refused: s.refused.clone(),
                        })
                    })
                    .transpose()?;
                let pose_covariance = |i: u32| -> Vec<f64> {
                    c.covariance
                        .as_ref()
                        .ok()
                        .and_then(|k| k.poses.iter().find(|(at, _)| *at == i))
                        .map(|(_, m)| m.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect())
                        .unwrap_or_default()
                };
                let covariance = match &c.covariance {
                    Ok(k) => Ok(CovarianceRecord {
                        datum: k.datum.clone(),
                        reference: k.reference.map(|i| image(i).map(|m| m.id)).transpose()?,
                        scale_image: k.scale_image.map(|i| image(i).map(|m| m.id)).transpose()?,
                        reason: k.reason.clone(),
                        datum_ratio: k.datum_ratio,
                        scaled: k.scaled,
                    }),
                    Err(e) => Err(e.clone()),
                };
                review.components.push(ComponentReview {
                    id,
                    group: o.group,
                    start,
                    residuals: residuals(&c.residuals),
                    cameras: c
                        .per_image
                        .iter()
                        .map(|r| {
                            Ok(CameraReview {
                                image: image(r.image)?.id,
                                tie_points: r.tie_points,
                                residuals: residuals(&r.residuals),
                                pose_covariance: pose_covariance(r.image),
                                from_base: false,
                            })
                        })
                        .collect::<Result<_, String>>()?,
                    rank_ratio: c.rank_ratio,
                    rank_method: c.rank_method.clone(),
                    tie_points: component.points.len() as u64,
                    covariance,
                });
                group.components.push(id);
                components.push(component);
            }
        }
        review.groups.push(group);
    }
    Ok((components, review))
}

/// The product of the components and review records: the images not oriented, the checks, the
/// limits (with `extra`, which make it partial), the counts.
fn finish_product(
    plan: &OrientPlan,
    outcomes: &[GroupOutcome],
    components: Vec<Component>,
    mut review: Review,
    extra: Vec<Limit>,
) -> Result<Option<Built>, String> {
    let image = |k: u32| plan.images.get(k as usize).ok_or_else(|| format!("no image {k}"));
    let local: BTreeMap<ImageId, u32> =
        plan.images.iter().enumerate().map(|(k, i)| (i.id, k as u32)).collect();
    let oriented: BTreeSet<u32> =
        components.iter().flat_map(|c| &c.cameras).filter_map(|c| local.get(&c.image).copied()).collect();
    let all_settled = components.iter().all(|c| c.settled);
    let all_cover = components.iter().flat_map(|c| &c.calibrations).all(|k| k.covers_image);
    let reasons = not_oriented(plan, outcomes);
    for k in 0..plan.images.len() as u32 {
        if oriented.contains(&k) {
            continue;
        }
        let reason = reasons.get(&k).cloned().unwrap_or_else(|| "not_oriented".into());
        review.not_oriented.push(NotOriented { image: image(k)?.id, reason });
    }
    review.parameters = parameters(&plan.params);
    check(&components)?;
    if components.is_empty() {
        return Ok(None);
    }
    let missing_count = review.not_oriented.len();
    let mut limits = plan.upstream.clone();
    let mut limit = |code: &str, detail: String| limits.push(Limit { code: code.into(), detail });
    if missing_count > 0 {
        limit("images_not_oriented", format!("{missing_count} eligible images are not oriented"));
    }
    if components.len() > 1 {
        limit("separate_components", format!("{} components, each in its own frame", components.len()));
    }
    if !all_settled {
        limit(
            "observation_set_not_settled",
            "the observation set of a component changed in its last round; both sets are named".into(),
        );
    }
    if !all_cover {
        limit("calibration_does_not_cover_image", "a valid region does not cover the whole image".into());
    }
    if !plan.params.global_adjustment {
        limit(
            NOT_GLOBALLY_ADJUSTED,
            "the sub-model review mode: each sub-model is adjusted apart with one held calibration per sensor"
                .into(),
        );
    }
    let unfit: Vec<String> = review
        .groups
        .iter()
        .filter(|g| g.failure.is_none())
        .flat_map(|g| &g.calibrations)
        .filter_map(|k| Some((k.sensor, k.unfit?)))
        .map(|(s, u)| format!("{} (rotations {:.0}° apart)", s.0, u.off_deg))
        .collect();
    if !unfit.is_empty() {
        limit(
            CAMERA_MODEL_DOES_NOT_FIT,
            format!(
                "the frame model does not project the lens of sensor {}, and the camera positions are not to be \
                 trusted: set the sensor's camera model to fisheye and run again",
                unfit.join(", ")
            ),
        );
    }
    let extra_free = extra.is_empty();
    limits.extend(extra);
    limits.sort();
    limits.dedup();
    let complete = !plan.upstream_partial
        && missing_count == 0
        && components.len() == 1
        && all_settled
        && all_cover
        && unfit.is_empty()
        && extra_free
        && plan.params.global_adjustment;
    let mut missing = BTreeMap::new();
    for n in &review.not_oriented {
        let e = missing.entry(code_of(&n.reason).to_string()).or_insert(0u64);
        *e += 1;
    }
    let tie_points: usize = components.iter().map(|c| c.points.len()).sum();
    Ok(Some(Built {
        usable: BTreeMap::from([
            ("oriented_images".to_string(), oriented.len().to_string()),
            ("components".to_string(), components.len().to_string()),
            ("tie_points".to_string(), tie_points.to_string()),
            ("not_oriented".to_string(), missing_count.to_string()),
        ]),
        items: ItemTally {
            planned: plan.images.len() as u64,
            with_result: oriented.len() as u64,
            missing: missing.into_iter().map(|(k, v)| (k, v.to_string())).collect(),
        },
        status: if complete { SolutionStatus::Complete } else { SolutionStatus::Partial },
        components,
        review,
        limits,
    }))
}

fn component_of(
    plan: &OrientPlan,
    result: &GroupResult,
    c: &ComponentResult,
    id: LocalId,
    keep: bool,
) -> Result<Component, String> {
    let image = |k: u32| plan.images.get(k as usize).ok_or_else(|| format!("no image {k}"));
    let mut cameras = Vec::new();
    let mut used: BTreeSet<usize> = BTreeSet::new();
    for p in &c.images {
        let i = image(p.image)?;
        let s = plan.input.images.get(p.image as usize).ok_or("no input image")?.sensor;
        used.insert(s);
        cameras.push(Camera {
            image: i.id,
            content: i.content,
            sensor: i.sensor,
            width: i.width,
            height: i.height,
            pose: p.pose,
            principal: p.principal,
            focal: p.focal,
            features: i.features,
        });
    }
    cameras.sort_by_key(|c| c.image);
    let mut calibrations = Vec::new();
    for s in used {
        let r = result.sensors.iter().find(|r| r.sensor == s).ok_or("a camera of no published sensor")?;
        let input = &plan.input.sensors[s];
        calibrations.push(Calibration {
            sensor: plan.sensors[s],
            model: input.model,
            width: input.width,
            height: input.height,
            terms: r.terms,
            valid_radius: r.valid_radius,
            covers_image: r.covers_image,
        });
    }
    calibrations.sort_by_key(|c| c.sensor);
    let ids = |v: &[u32]| -> Result<Vec<ImageId>, String> {
        let mut out = v.iter().map(|k| image(*k).map(|i| i.id)).collect::<Result<Vec<_>, _>>()?;
        out.sort();
        Ok(out)
    };
    let mut points = Vec::new();
    for p in &c.points {
        // The support in image-id order, each with its location.
        let mut support: Vec<(ImageId, u32)> = p
            .support
            .iter()
            .zip(p.locations.iter().copied().chain(std::iter::repeat(0)))
            .map(|(k, l)| image(*k).map(|i| (i.id, l)))
            .collect::<Result<_, _>>()?;
        support.sort();
        let mut others = p
            .others
            .iter()
            .map(|&(k, location, rejected)| {
                Ok(TrackObservation {
                    image: image(k)?.id,
                    location,
                    state: if rejected { ObservationState::Rejected } else { ObservationState::NotOriented },
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        others.sort_by_key(|o| (o.image, o.location));
        points.push(TiePoint {
            track: p.track,
            x: p.x,
            support: support.iter().map(|s| s.0).collect(),
            locations: support.iter().map(|s| s.1).collect(),
            others,
            solved: ids(&p.solved)?,
            max_error_px: p.max_error_px,
            max_error_normalised: p.max_error_normalised,
            angle_deg: p.angle_deg,
            mean_scale: p.mean_scale,
            uncertainty_ratio: p.uncertainty_ratio,
            uncertainty_capped: p.uncertainty_capped,
            added: p
                .added
                .iter()
                .map(|(k, pixel)| image(*k).map(|i| AddedObservation { image: i.id, pixel: *pixel }))
                .collect::<Result<_, _>>()?,
        });
    }
    points.sort_by_key(|p| p.track);
    let continued = if keep { continued::continued_of(plan, result, c)? } else { None };
    Ok(Component {
        id,
        frame: FrameStatus::ScaleNotKnown,
        reference: image(c.reference)?.id,
        scale_image: c.scale_image.map(image).transpose()?.map(|i| i.id),
        settled: c.settled,
        cameras,
        calibrations,
        points,
        continued,
    })
}

/// The product checks: each component has two or more cameras, each image at most once in the
/// product, finite geometry, a calibration for each camera, and tie points with two or more
/// support images that are cameras of the component.
fn check(components: &[Component]) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for c in components {
        if c.cameras.len() < 2 {
            return Err(format!("component {} has fewer than two cameras", c.id.0));
        }
        let own: BTreeSet<ImageId> = c.cameras.iter().map(|k| k.image).collect();
        for k in &c.cameras {
            if !seen.insert(k.image) {
                return Err(format!("image {} is in two components", k.image));
            }
            let (q, t) = (k.pose.rotation.coords, k.pose.translation);
            if !q.iter().chain(t.iter()).all(|v| v.is_finite()) {
                return Err(format!("the pose of image {} is not finite", k.image));
            }
            if !c.calibrations.iter().any(|s| s.sensor == k.sensor) {
                return Err(format!("image {} has no calibration", k.image));
            }
        }
        if !own.contains(&c.reference) {
            return Err(format!("the reference of component {} is not one of its cameras", c.id.0));
        }
        for p in &c.points {
            if p.support.len() < 2
                || !p.support.iter().all(|i| own.contains(i))
                || !p.x.iter().all(|v| v.is_finite())
            {
                return Err(format!("tie point {} of component {} is not valid", p.track, c.id.0));
            }
        }
    }
    Ok(())
}

fn parameters(params: &Params) -> Vec<(String, String)> {
    let mut out = vec![
        ("kernel_version".to_string(), KERNEL_VERSION.to_string()),
        ("seed".to_string(), SEED.to_string()),
    ];
    if let Ok(serde_json::Value::Object(map)) = serde_json::to_value(params) {
        for (k, v) in map {
            out.push((k, v.to_string()));
        }
    }
    out.sort();
    out
}

/// Reads one component of an orientation product.
pub fn read_component(store: &dyn ArtifactStore, payload: &ContentHash) -> Result<Component, TaskFailure> {
    get_json(store, payload, COMPONENT_KIND)
}

/// Reads the review records of an orientation product.
pub fn read_review(store: &dyn ArtifactStore, orientation: &ContentHash) -> Result<Review, TaskFailure> {
    let content = product_of(store, orientation)?;
    let payload = content
        .payloads
        .iter()
        .find(|p| p.role == REVIEW_ROLE)
        .ok_or_else(|| wrong_input(format!("{orientation} has no review")))?;
    get_json(store, &payload.hash, REVIEW_KIND)
}

/// Reads a whole orientation product through the checked readers: its content, every component
/// (in payload order), and the review.
pub fn read_orientation(
    store: &dyn ArtifactStore,
    orientation: &ContentHash,
) -> Result<(ProductContent, Vec<Component>, Review), TaskFailure> {
    let content = product_of(store, orientation)?;
    let components = content
        .payloads
        .iter()
        .filter(|p| p.role.starts_with(COMPONENT_ROLE))
        .map(|p| read_component(store, &p.hash))
        .collect::<Result<Vec<_>, _>>()?;
    let review = read_review(store, orientation)?;
    Ok((content, components, review))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use parallaxcraft_camera::{CameraModel, Projection};
    use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

    use super::*;

    /// What a task of a test runs in: a store in a folder.
    struct Env(parallaxcraft_store::LocalFolder, TempScope, std::sync::atomic::AtomicBool);

    impl Env {
        fn open(folder: &std::path::Path) -> Self {
            let root = cap_std::fs::Dir::open_ambient_dir(folder, cap_std::ambient_authority()).unwrap();
            let store = parallaxcraft_store::LocalFolder::open(root).unwrap();
            Self(store, TempScope::new("test", "links").unwrap(), false.into())
        }
    }

    impl TaskEnv for Env {
        fn store(&self) -> &dyn ArtifactStore {
            &self.0
        }
        fn scope(&self) -> &TempScope {
            &self.1
        }
        fn source_root(&self, root: &str) -> Result<cap_std::fs::Dir, TaskFailure> {
            Err(TaskFailure::SourceUnreadable(root.into()))
        }
        fn cancel(&self) -> &std::sync::atomic::AtomicBool {
            &self.2
        }
    }

    /// pxc-773z (plans/fv/sparse.md §5.6 "The large problem", M2-09): the method of the reduced
    /// system follows the node's memory: factored where its estimate fits, matrix-free where
    /// only that one fits, refused with the memory needed where neither fits; the trial takes
    /// the matrix-free method where it fits. The method is a parameter of the chain task (its
    /// key), and its reservation follows it.
    #[test]
    fn the_reduced_method_follows_the_memory_budget() {
        let size =
            ComponentSize { images: 2000, points: 300_000, observations: 1_500_000, factor: 300_000_000 };
        let read = 2_000_000;
        let (factored, free) = (
            chain_memory(size, read, ReducedMethod::Factored),
            chain_memory(size, read, ReducedMethod::MatrixFree),
        );
        assert!(free < factored, "{free} {factored}");
        let budget = |memory| Resources { memory, ..Resources::TASK_DEFAULT };
        let choice = |memory, forced| reduced_for(size, read, &budget(memory), forced);
        assert_eq!(choice(factored, false).unwrap(), ReducedMethod::Factored);
        assert_eq!(choice(factored, true).unwrap(), ReducedMethod::MatrixFree);
        assert_eq!(choice(factored - 1, false).unwrap(), ReducedMethod::MatrixFree);
        let refused = choice(free - 1, false).unwrap_err().to_string();
        assert!(refused.contains(&free.to_string()), "{refused}");
        for m in [ReducedMethod::Factored, ReducedMethod::MatrixFree] {
            let params = BTreeMap::from_iter(size.chain_params(read, m));
            assert_eq!(
                (reduced_of(&params), chain_task_memory(&params)),
                (Some(m), Some(chain_memory(size, read, m)))
            );
        }
    }

    /// pxc-fmoc (plans/fv/sparse.md §5.6 "The large problem"): the factored method is counted by
    /// the factor that the tracks give, not by the images. A corridor of 3,000 images, each
    /// track in three neighbours, needs less memory factored than matrix-free, and its factor
    /// grows with its length; with the dense bound it was given up. Images that all see one
    /// track have the dense factor.
    #[test]
    fn a_corridor_is_counted_by_its_sparse_factor() {
        let sized = |images: u32, tracks: Vec<Vec<u32>>| {
            let input = SfmInput {
                images: (0..images).map(|id| ImageIn { id, sensor: 0 }).collect(),
                tracks: tracks
                    .into_iter()
                    .map(|t| TrackIn {
                        id: t[0],
                        selected: true,
                        obs: t.into_iter().map(|image| ObsIn { image, ..ObsIn::default() }).collect(),
                        stationary: false,
                    })
                    .collect(),
                ..SfmInput::default()
            };
            let tracks = TrackImages::of(&input);
            component_sizes(&input.images, &tracks, &[(0..images).collect()], &Params::default())[0]
        };
        let corridor = |n: u32| sized(n, (0..n - 2).map(|k| vec![k, k + 1, k + 2]).collect());
        let long = corridor(3_000);
        assert_eq!((long.images, long.points, long.observations), (3_000, 2_998, 8_994));
        let memory = |m| chain_memory(long, long.observations, m);
        assert!(memory(ReducedMethod::Factored) < memory(ReducedMethod::MatrixFree), "{long:?}");
        let grown = long.factor as f64 / corridor(1_500).factor as f64;
        assert!((1.9..2.1).contains(&grown), "{grown}");
        let all = sized(60, vec![(0..60).collect()]);
        let triangle = 4 * (6 * 60 + SENSOR_UNKNOWNS as u64).pow(2);
        assert!(all.factor > triangle && all.factor < dense_factor(60), "{} {triangle}", all.factor);
    }

    /// pxc-1ifc (plans/fv/sparse.md §5.6 "Fewer tie points for the large problem"): the whole
    /// set where it fits; else the highest rung that fits, factored where it can; else a refusal
    /// that names the memory and what to change. The task's reservation is the estimate the
    /// choice was made on, so a reduced task is never admitted at a size that does not fit.
    #[test]
    fn fewer_tie_points_only_when_the_whole_set_does_not_fit() {
        let size =
            ComponentSize { images: 400, points: 2_000_000, observations: 9_000_000, factor: 10_000_000 };
        let read = 9_000_000;
        let ladder = [
            reduce::Rung { limit: 2000, points: 900_000, observations: 4_000_000 },
            reduce::Rung { limit: 1414, points: 600_000, observations: 2_700_000 },
            reduce::Rung { limit: 1000, points: 400_000, observations: 1_800_000 },
        ];
        let budget = |memory| Resources { memory, ..Resources::TASK_DEFAULT };
        let choose = |memory, trial| adjustment_for(size, &ladder, read, &budget(memory), false, trial);
        let whole = least_memory(|m| chain_memory(size, read, m));
        assert_eq!(choose(whole, None).unwrap().rung, None);
        let at = |k: usize, m| reduced_chain_memory(size, ladder[k], read, m);
        let picked = choose(whole - 1, None).unwrap();
        assert_eq!(picked, Adjustment { reduced: ReducedMethod::Factored, rung: Some(ladder[0]) });
        assert!(at(0, ReducedMethod::Factored) < whole);
        let low = choose(at(1, ReducedMethod::Factored), None).unwrap();
        assert_eq!(low.rung, Some(ladder[1]));
        let floor = at(2, ReducedMethod::MatrixFree).min(at(2, ReducedMethod::Factored));
        assert_eq!(choose(floor, None).unwrap().rung, Some(ladder[2]));
        let refused = choose(floor - 1, None).unwrap_err().to_string();
        assert!(refused.contains(&whole.to_string()) && refused.contains(TIE_POINT_LIMIT), "{refused}");
        assert!(refused.contains(&format!("{} MiB with the fewest", floor >> 20)), "{refused}");
        // The trial takes its rung where the whole set fits; a trial above the ladder changes nothing.
        assert_eq!(choose(u64::MAX, Some(1500)).unwrap().rung, Some(ladder[1]));
        assert_eq!(choose(u64::MAX, Some(5000)).unwrap().rung, Some(ladder[0]));
        assert_eq!(choose(u64::MAX, Some(900)).unwrap().rung, None);
        let params = BTreeMap::from_iter(low.params(size, read));
        assert_eq!(tie_limit_of(&params), Some(1414));
        assert_eq!(chain_task_memory(&params), Some(at(1, low.reduced)));
    }

    /// pxc-g2jn (plans/fv/jobs.md §4.7: a reservation holds the peak working set): each C3
    /// kind declares at least the peak that its tasks reached on fullframe-2047 at 1/4 (fresh
    /// runners, one task each), and the end sequence of the whole set fits a workstation of 12
    /// GiB. Before, a reconstruction of 5 images declared 0.54 GiB beside a plan of 9.41 M
    /// observations that it reads whole (0.95 GiB used), and the adjustment 15.2 GiB (8.8 used).
    #[test]
    fn the_reservations_hold_the_measured_peaks() {
        const MIB: u64 = 1 << 20;
        let read = 9_412_910;
        let size = |images, points, observations| ComponentSize { images, points, observations, factor: 0 };
        let factored = |s| chain_memory(s, read, ReducedMethod::Factored);
        assert!(factored(size(5, 7_347, 17_648)) >= 971 * MIB);
        let whole = size(2_047, 1_603_912, 9_335_756);
        assert!(factored(whole) >= 9_042 * MIB && factored(whole) <= 12 << 30, "{}", factored(whole) / MIB);
        assert!(links_memory(size(2_047, 1_572_575, 9_412_910), read, read) >= 3_244 * MIB);
        assert!(plan_memory(14_194_346, true) >= 1_692 * MIB);
        // gopro-415, and 185 copies of phone-28 side by side, of which a node of 2 GiB holds the
        // plan (pxc-jp5z).
        assert!(plan_memory(2_425_019, false) >= 149 * MIB);
        let copies = plan_memory(13_067_660, false);
        assert!((456 * MIB..=1_568 * MIB).contains(&copies), "{}", copies / MIB);
        // One component of 13 M observations in the review mode, whose links a node of 2 GiB
        // holds, and one with larger sub-models (pxc-l3tw).
        let apart = links_apart_memory(size(465, 231_539, 1_010_571), 280_335, 13_032_064);
        assert!((696 * MIB..=1_568 * MIB).contains(&apart), "{}", apart / MIB);
        let larger = links_apart_memory(size(1_129, 515_113, 2_379_150), 43_109, 6_429_939);
        assert!(larger >= 1_465 * MIB, "{}", larger / MIB);
        // phone-42-checker at 1/4: the reconstruction and the end sequence of 42 images.
        assert!(chain_memory(size(42, 34_114, 195_267), 195_267, ReducedMethod::Factored) >= 244 * MIB);
    }

    /// The stored plan is read back bit for bit, its header alone has everything but the
    /// tracks, and a track outside the selection or a plan cut short is refused: every task of
    /// the two chains works on what this read gives.
    #[test]
    fn plan_is_read_back_as_it_was_written() {
        let tmp = tempfile::tempdir().unwrap();
        let root = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let store = parallaxcraft_store::LocalFolder::open(root).unwrap();
        let scope = TempScope::new("test", "plan").unwrap();
        let obs = |image: u32, at: f32| ObsIn {
            image,
            pixel: [f64::from(at + 0.1), f64::from(-at)],
            scale: f64::from(at / 3.0),
            location: at as u32 + 5,
            added: at > 2.0,
        };
        let plan = OrientPlan {
            params: Params::default(),
            input: SfmInput {
                tracks: vec![
                    TrackIn {
                        id: 7,
                        selected: true,
                        obs: vec![obs(0, 47.66), obs(2, 289.63)],
                        stationary: false,
                    },
                    TrackIn {
                        id: 9,
                        selected: true,
                        obs: vec![obs(0, 1.0), obs(1, 2.0), obs(2, 3.0)],
                        stationary: false,
                    },
                ],
                // A continued plan: its base points are stored apart from the header.
                base: Some(parallaxcraft_sfm::BaseIn {
                    components: vec![parallaxcraft_sfm::BaseComponentIn {
                        id: 2,
                        changed: vec![parallaxcraft_sfm::BasePoint {
                            track: 9,
                            x: [0.1, -2.5, 1e-9],
                            support: vec![0, 1],
                        }],
                        ..Default::default()
                    }],
                    targets: vec![2],
                    changed: vec![9],
                    sensors: vec![0],
                }),
                ..SfmInput::default()
            },
            images: vec![],
            sensors: vec![SensorId(4)],
            components: vec![vec![0, 1, 2]],
            groups: vec![vec![0]],
            sizes: vec![ComponentSize { images: 3, points: 2, observations: 5, factor: 7 }],
            partitions: vec![],
            submodel_sizes: vec![],
            submodel_of: vec![(1, 0)],
            reductions: vec![vec![reduce::Rung { limit: 1000, points: 1, observations: 2 }]],
            group_reads: vec![5],
            clusters: vec![Cluster { images: vec![0, 1, 2], tracks: 2, observations: 5, stationary: 0 }],
            not_oriented: vec![(3, "no_verified_pairs".into())],
            upstream: vec![],
            upstream_partial: true,
            continuation: None,
            kept: vec![continued::KeptPoint { component: 2, point: 4, track: 7 }],
            again: Some(again::AgainPlan { tie_limit: 4000, track_ids: 9, tie_masks: vec![] }),
            again_pairs: vec![again::AgainPair {
                a: 0,
                b: 1,
                candidates: ContentHash::from_bytes([3; 32]),
                verified: ContentHash::from_bytes([4; 32]),
            }],
        };
        let write = |mut plan: OrientPlan, full: usize| {
            let mut writer = BlockWriter::new(&store, &scope, full);
            std::mem::take(&mut plan.input.tracks).iter().try_for_each(|t| writer.push(t))?;
            put_plan(&store, &scope, plan, &writer.finish()?)
        };
        let name = write(plan.clone(), blocks::BLOCK_OBSERVATIONS).unwrap();
        let stored = StoredPlan::open(&store, &name).unwrap();
        assert_eq!(stored.observations(), 5);
        let header = stored.plan.clone();
        assert_eq!(stored.read(&store, &TrackSlice::whole()).unwrap(), plan);
        let mut no_tracks = SfmInput { tracks: vec![], ..plan.input.clone() };
        no_tracks.base.as_mut().unwrap().components[0].changed.clear();
        assert_eq!(
            header,
            OrientPlan { input: no_tracks, kept: vec![], again_pairs: vec![], ..plan.clone() }
        );

        let mut unselected = plan.clone();
        unselected.input.tracks[0].selected = false;
        assert!(write(unselected, blocks::BLOCK_OBSERVATIONS).is_err());

        // Cut into blocks of a few tracks, the plan reads the same, and each slice gives the
        // tracks that the rule takes of the whole plan, from the blocks that have its images. The
        // reads that the plan states are those of the slices.
        let tracks: Vec<TrackIn> = (0..60u32)
            .map(|k| TrackIn {
                id: 3 * k,
                selected: k % 9 != 0,
                obs: (k / 10..k / 10 + 2 + k % 3).map(|i| obs(i, (k + i) as f32)).collect(),
                stationary: k % 9 == 0,
            })
            .collect();
        let mut cut = OrientPlan {
            input: SfmInput {
                images: (0..10).map(|id| ImageIn { id, sensor: 0 }).collect(),
                ..SfmInput::default()
            },
            components: vec![vec![0, 1, 2, 3], vec![5, 6, 7]],
            groups: vec![vec![0], vec![1]],
            kept: vec![],
            again: None,
            again_pairs: vec![],
            ..plan.clone()
        };
        cut.input.tracks.clone_from(&tracks);
        let images = TrackImages::of(&cut.input);
        cut.plan_groups(&images);
        let sets = [0, 1].map(|g| cut.group_images(g));
        cut.sizes = component_sizes(&cut.input.images, &images, &sets, &cut.params);
        let stored = StoredPlan::open(&store, &write(cut, 7).unwrap()).unwrap();
        assert!(stored.blocks.len() > 10, "{} blocks", stored.blocks.len());
        let count = |tracks: &[TrackIn]| tracks.iter().map(|t| t.obs.len() as u64).sum::<u64>();
        assert_eq!(stored.observations(), count(&tracks));
        let read = |slice: &TrackSlice| stored.clone().read(&store, slice).unwrap().input.tracks;
        assert_eq!(read(&TrackSlice::whole()), tracks);
        for (g, set) in sets.iter().enumerate() {
            let inside = |t: &TrackIn| t.obs.iter().filter(|o| set.contains(&o.image)).count();
            let within: Vec<TrackIn> = tracks
                .iter()
                .filter(|t| inside(t) >= 2)
                .map(|t| {
                    let obs = t.obs.iter().filter(|o| set.contains(&o.image)).copied().collect();
                    TrackIn { obs, ..t.clone() }
                })
                .collect();
            let touching: Vec<TrackIn> = tracks.iter().filter(|t| inside(t) >= 1).cloned().collect();
            assert!(!within.is_empty() && within.len() < touching.len() && touching.len() < tracks.len());
            assert_eq!(read(&stored.growth_slice(set)), within);
            assert_eq!(read(&stored.group_slice(set)), touching);
            assert_eq!(stored.growth_reads(stored.plan.sizes[g]), count(&within));
            assert_eq!(stored.group_reads(g), count(&touching));
        }

        // A plan that counts more observations than its block has.
        let mut blocks = StoredPlan::open(&store, &name).unwrap().blocks;
        blocks[0].observations += 1;
        let long = put_plan(&store, &scope, header, &blocks).unwrap();
        let read = StoredPlan::open(&store, &long).unwrap().read(&store, &TrackSlice::whole());
        assert!(matches!(read, Err(TaskFailure::Error { .. })));
    }

    /// The link task reads the tracks of one cluster at a time and loses none: the plan after a
    /// join has the tracks of the joined cluster as the join made them and every other as it was,
    /// in the order of their ids; with no join it keeps the blocks of the plan before.
    #[test]
    fn the_plan_after_a_join_has_the_tracks_of_every_cluster() {
        let tmp = tempfile::tempdir().unwrap();
        let env = Env::open(tmp.path());
        // Track k is in the images of cluster k % 3: 0, 3, 6 and 9; 1, 4, 7 and 10; 2, 5, 8 and 11.
        let of = |t: &TrackIn| (t.obs[0].image % 3) as usize;
        let tracks: Vec<TrackIn> = (0..90u32)
            .map(|k| {
                let first = k / 3 % 3;
                let image = |i: u32| ObsIn {
                    image: 3 * i + k % 3,
                    pixel: [f64::from(k), f64::from(i)],
                    scale: 1.0,
                    location: k,
                    added: false,
                };
                let obs = (first..first + 2).map(image).collect();
                TrackIn { id: 2 * k, selected: k % 7 != 0, obs, stationary: k % 7 == 0 }
            })
            .collect();
        let settings = Settings::read(&BTreeMap::new()).unwrap();
        let mut plan = make_plan(&Inventory::default(), &Links::default(), &settings).unwrap();
        plan.input.images = (0..12).map(|id| ImageIn { id, sensor: 0 }).collect();
        let whole = |tracks: &[TrackIn]| {
            TrackImages::of(&SfmInput {
                tracks: tracks.to_vec(),
                images: plan.input.images.clone(),
                ..Default::default()
            })
        };
        plan.clusters = clusters::clusters(&plan.input, &whole(&tracks));
        assert_eq!(plan.clusters.len(), 3);
        let mut writer = BlockWriter::new(env.store(), env.scope(), 7);
        tracks.iter().for_each(|t| writer.push(t).unwrap());
        let before = writer.finish().unwrap();
        let name = put_plan(env.store(), env.scope(), plan.clone(), &before).unwrap();
        let stored = StoredPlan::open(env.store(), &name).unwrap();
        let parts = || LinkedParts {
            env: &env,
            stored: &stored,
            ends: &[],
            writer: BlockWriter::new(env.store(), env.scope(), 7),
            images: TrackImages::new(&plan.input.images, &[]),
            rebuilt: BTreeSet::new(),
        };
        for c in 0..3 {
            let own: Vec<TrackIn> = tracks.iter().filter(|t| of(t) == c).cloned().collect();
            assert_eq!(parts().tracks(c).unwrap(), own);
        }
        // A chain of images 0, 1, 3 and 4 grew on the tracks with two observations in them.
        let grown = parts().grown_on(&BTreeSet::from([0, 1, 3, 4])).unwrap();
        let own = |t: &&TrackIn| t.obs.iter().all(|o| [0, 1, 3, 4].contains(&o.image));
        assert_eq!(grown, tracks.iter().filter(own).cloned().collect::<Vec<_>>());
        let (images, blocks) = parts().tracks_after().unwrap();
        assert!(images == whole(&tracks) && blocks == before);

        // Cluster 1 joined: two tracks are one, a candidate went, a new track was built.
        let mut rebuilt: Vec<TrackIn> = tracks.iter().filter(|t| of(t) == 1).cloned().collect();
        let mut taken = rebuilt.remove(4);
        rebuilt[2].obs.append(&mut taken.obs);
        rebuilt.retain(|t| !t.stationary);
        rebuilt.push(TrackIn { id: parallaxcraft_sfm::input::BUILT_TRACKS, ..rebuilt[0].clone() });
        let mut after: Vec<TrackIn> = tracks.iter().filter(|t| of(t) != 1).chain(&rebuilt).cloned().collect();
        after.sort_by_key(|t| t.id);
        let mut joined = parts();
        joined.rebuilt(1, rebuilt).unwrap();
        let (images, blocks) = joined.tracks_after().unwrap();
        assert!(images == whole(&after));
        assert_eq!(blocks::read_tracks(env.store(), &blocks, &TrackSlice::whole()).unwrap(), after);
    }

    /// A flight of `rows` strips of `row` photos over a hilly ground, every track made of its
    /// number alone: a set of any size that no one holds.
    struct Flight {
        row: u32,
        sensor: SensorIn,
        camera: parallaxcraft_camera::Camera,
        poses: Vec<Pose>,
    }

    impl Flight {
        /// The photos are this far apart along a strip, and the strips.
        const STEP: [f64; 2] = [2.2, 3.3];
        const POINTS_PER_IMAGE: u32 = 480;

        fn new(row: u32, rows: u32) -> Self {
            let terms = FrameTerms::pinhole(3600.0);
            let sensor = SensorIn {
                model: CameraModelKind::Frame,
                width: 4000,
                height: 3000,
                terms,
                states: FrameTermStates::default(),
                start: parallaxcraft_sfm::SensorStart::Usable,
            };
            let camera = parallaxcraft_camera::Camera::new(sensor.model, 4000, 3000, terms).unwrap();
            let pose = |i: u32| {
                let mut off = Self::offsets(1, i);
                let [x, y] = [f64::from(i % row) * Self::STEP[0], f64::from(i / row) * Self::STEP[1]];
                let centre = nalgebra::Vector3::new(x + off(0.2), y + off(0.2), off(0.5) - 10.0);
                let turn = nalgebra::UnitQuaternion::from_euler_angles(off(0.1), off(0.1), off(0.05));
                Pose::from_centre(turn, &centre)
            };
            Self { row, sensor, camera, poses: (0..row * rows).map(pose).collect() }
        }

        /// Draws of `key`, each within ± what it is asked for.
        fn offsets(kind: u64, key: u32) -> impl FnMut(f64) -> f64 {
            let mut s = (kind << 32) | u64::from(key);
            move |by| {
                // SplitMix64.
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                by * ((z ^ (z >> 31)) as f64 / (u64::MAX / 2) as f64 - 1.0)
            }
        }

        fn images(&self) -> u32 {
            self.poses.len() as u32
        }

        fn points(&self) -> u32 {
            self.images() * Self::POINTS_PER_IMAGE
        }

        fn point(&self, k: u32) -> nalgebra::Vector3<f64> {
            let mut off = Self::offsets(2, k);
            let half = |n: u32, step: f64| f64::from(n) * step / 2.0;
            let (x, y) = (half(self.row, Self::STEP[0]), half(self.images() / self.row, Self::STEP[1]));
            nalgebra::Vector3::new(x + off(x), y + off(y), off(1.5))
        }

        /// The track of a point: about a third of the photos that see it, to 0.4 pixels.
        fn track(&self, k: u32) -> TrackIn {
            let x = self.point(k);
            let mut off = Self::offsets(3, k);
            let near = |at: f64, step: f64, by: i64, n: u32| {
                let c = (at / step).round() as i64;
                (c - by).max(0)..=(c + by).min(i64::from(n) - 1)
            };
            let mut obs = Vec::new();
            for r in near(x.y, Self::STEP[1], 3, self.images() / self.row) {
                for c in near(x.x, Self::STEP[0], 4, self.row) {
                    let image = r as u32 * self.row + c as u32;
                    let at = self.poses[image as usize].scene_to_camera(&x);
                    let seen = self.camera.project(&at);
                    let (Projection::InRaster(px), true) = (seen, off(1.0) > 0.28) else { continue };
                    // The blocks hold 32-bit pixels.
                    let pixel = [px.x, px.y].map(|v| f64::from((v + off(0.4)) as f32));
                    obs.push(ObsIn { image, pixel, scale: 2.0, location: k, added: false });
                }
            }
            TrackIn { id: k, selected: true, obs, stationary: false }
        }

        /// The finished reconstruction of a sub-model at the truth, but for its focal length.
        fn state(&self, images: &BTreeSet<u32>, tracks: &[TrackIn], f: f64) -> ReconRecord {
            let point = |t: &TrackIn| {
                let active = t.obs.iter().map(|o| o.image).collect();
                PointRecord { track: t.id, component: 0, x: self.point(t.id).into(), active, on: true }
            };
            ReconRecord {
                images: images.iter().copied().collect(),
                sensors: vec![(0, FrameTerms { f, ..self.sensor.terms })],
                poses: images.iter().map(|&i| (i, self.poses[i as usize])).collect(),
                reference: images.first().copied(),
                points: tracks.iter().map(point).collect(),
                principal: vec![],
                focal: vec![],
                start: None,
                not_oriented: vec![],
                growth: None,
                earlier: vec![],
                base: vec![],
                base_links: vec![],
            }
        }
    }

    /// The most memory that this process held, bytes.
    fn peak_memory() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:")).unwrap();
        line.trim().trim_end_matches("kB").trim().parse::<u64>().unwrap() << 10
    }

    const LINKS_WORK: &str = "PXC_LINKS_WORK";
    const LINKS_ROWS: &str = "PXC_LINKS_ROWS";
    const LINKS_NODE_MIB: &str = "PXC_LINKS_NODE_MIB";

    /// Tier 2 (`jobs.py run --cpus 16`, no GPU, `--profile trial`): the link task of one
    /// component of 13 million observations in the review mode, on a node of 2 GiB (1.75 GiB for
    /// tasks): it is cut into the sub-models of that node, and the task stays inside what it
    /// declares, which the node has room for. The sub-models are written as their growth would
    /// leave them, the second largest with a focal length of its own, so it is fitted to that of
    /// the largest (the most memory a fit takes, and one fit is enough to show it). The task runs
    /// in a process of its own, this test again with the folder of its store. `PXC_LINKS_ROWS`,
    /// `PXC_LINKS_NODE_MIB`: other than 60 strips of 100 photos and 1,792 MiB.
    #[test]
    #[ignore = "tier 2: the links of a component of 13 M observations on a node of 2 GiB"]
    fn the_links_of_a_large_component_fit_a_small_node() {
        if let Some(work) = std::env::var_os(LINKS_WORK) {
            let env = Env::open(std::path::Path::new(&work));
            let task = std::fs::read(std::path::Path::new(&work).join("task.json")).unwrap();
            let (inputs, params): (Vec<ContentHash>, BTreeMap<String, String>) =
                serde_json::from_slice(&task).unwrap();
            let input = TaskInput {
                kind: LINKS_KIND.into(),
                kind_version: KERNEL_VERSION,
                items: vec![],
                item_specs: vec![],
                inputs,
                params,
                segment: None,
                profile: "cpu".into(),
                variant: 0,
            };
            let output = LINKS.run(&input, &env).unwrap();
            println!("\nlinks: {output} {}", peak_memory());
            return;
        }
        let clock = std::time::Instant::now();
        let set_to = |name: &str, or: u32| std::env::var(name).map_or(or, |n| n.parse().unwrap());
        let rows = set_to(LINKS_ROWS, 60);
        let flight = Flight::new(100, rows);
        let memory = u64::from(set_to(LINKS_NODE_MIB, 1792)) << 20;
        let budget = Resources { memory, ..Resources::TASK_DEFAULT };
        let tmp = tempfile::tempdir().unwrap();
        let env = Env::open(tmp.path());

        let review = BTreeMap::from([(GLOBAL_ADJUSTMENT.to_string(), "off".to_string())]);
        let settings = Settings::read(&review).unwrap();
        let mut plan = make_plan(&Inventory::default(), &Links::default(), &settings).unwrap();
        plan.input.sensors = vec![flight.sensor.clone()];
        plan.input.images = (0..flight.images()).map(|id| ImageIn { id, sensor: 0 }).collect();
        for a in 0..flight.images() {
            for (r, c) in [(0, 1), (0, 2), (1, 0), (1, 1)] {
                if a % flight.row + c < flight.row && a / flight.row + r < rows {
                    let (b, kind) = (a + r * flight.row + c, parallaxcraft_sfm::SupportKind::General);
                    plan.input.pairs.push(PairIn { a, b, kind, inliers: 100, hypotheses: vec![] });
                }
            }
        }
        let mut writer = BlockWriter::new(env.store(), env.scope(), blocks::BLOCK_OBSERVATIONS);
        let mut tracks = TrackImages::new(&plan.input.images, &plan.input.sensors);
        for t in (0..flight.points()).map(|k| flight.track(k)).filter(|t| t.obs.len() >= 2) {
            tracks.push(&t);
            writer.push(&t).unwrap();
        }
        let blocks = writer.finish().unwrap();
        let whole: BTreeSet<u32> = (0..flight.images()).collect();
        plan.components = vec![whole.iter().copied().collect()];
        plan.sizes = component_sizes(&plan.input.images, &tracks, std::slice::from_ref(&whole), &plan.params);
        plan_partitions(&mut plan, &tracks, &settings, Some(budget.memory));
        plan.clusters = clusters::clusters(&plan.input, &tracks);
        assert_eq!(plan.clusters.len(), 1);
        let set = tracks.observations() as u64;
        drop(tracks);
        let mut inputs = vec![put_plan(env.store(), env.scope(), plan.clone(), &blocks).unwrap()];
        let mut by_size: Vec<usize> = (0..plan.unit_sizes().len()).collect();
        by_size.sort_by_key(|&k| std::cmp::Reverse(plan.unit_sizes()[k].observations));
        for (k, images) in plan.units().iter().enumerate() {
            let images: BTreeSet<u32> = images.iter().copied().collect();
            let own = blocks::read_tracks(env.store(), &blocks, &TrackSlice::growth(&images)).unwrap();
            let state = flight.state(&images, &own, if k == by_size[1] { 3601.0 } else { 3600.0 });
            let state = put_reconstruction(env.store(), env.scope(), state).unwrap();
            inputs.push(put_segment(env.store(), env.scope(), ChainStatus::NoMoreImages, state).unwrap());
        }
        let params = links_params(&plan, set, &budget).unwrap();
        let declared = LINKS.memory(&[], &params).unwrap();
        let (chain, shared) = plan.largest_chain();
        let (_, cluster, read) = plan.largest_cluster();
        eprintln!(
            "{set} observations, {} sub-models, the largest {chain:?}, {shared} shared tracks; {:.0} s\n\
             the link task declares {} MiB, the whole cluster {} MiB",
            plan.units().len(),
            clock.elapsed().as_secs_f64(),
            declared >> 20,
            links_memory(cluster, read, set) >> 20,
        );

        std::fs::write(tmp.path().join("task.json"), serde_json::to_vec(&(&inputs, &params)).unwrap())
            .unwrap();
        let clock = std::time::Instant::now();
        let name = "stages::c03_orient::tests::the_links_of_a_large_component_fit_a_small_node";
        // ubs:ignore[rust.security.command-executable] This test's own executable.
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--ignored", "--nocapture"])
            .env(LINKS_WORK, tmp.path())
            .env("RAYON_NUM_THREADS", "16")
            // As a runner has them (`parallaxcraft-worker`, `RUNNER_TUNABLES`).
            .env("GLIBC_TUNABLES", "glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=4194304")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&ran.stdout);
        let line = text.lines().find_map(|l| l.strip_prefix("links: "));
        let Some((output, peak)) = line.and_then(|l| l.split_once(' ')) else {
            std::panic::panic_any(format!("{text}\n{}", String::from_utf8_lossy(&ran.stderr)))
        };
        let peak: u64 = peak.parse().unwrap();
        eprintln!("it held {} MiB at most; {:.0} s", peak >> 20, clock.elapsed().as_secs_f64());

        let output: LinkOutput = get_json(env.store(), &output.parse().unwrap(), LINKS_KIND).unwrap();
        let merge = output.merge.unwrap();
        let accepted =
            merge.decisions.iter().filter(|d| d.outcome == parallaxcraft_sfm::link::Outcome::Accepted);
        assert!(accepted.count() + 1 >= plan.units().len(), "{:?}", merge.decisions);
        let parts = output.joined.unwrap().parts;
        assert_eq!(parts.len(), plan.units().len());
        let (mut posed, mut terms) = (BTreeSet::new(), BTreeSet::new());
        for p in &parts {
            let state = read_segment(env.store(), p).unwrap().state;
            let part = read_reconstruction(env.store(), &state).unwrap();
            assert!(part.poses.iter().all(|(i, _)| posed.insert(*i)), "an image posed twice");
            terms.extend(part.sensors.iter().map(|(_, t)| t.f.to_bits()));
        }
        assert_eq!((posed.len(), terms.len()), (whole.len(), 1), "every image, one calibration");
        assert!(peak <= declared, "{} MiB held, {} MiB declared", peak >> 20, declared >> 20);
    }

    /// A state of a quarter of a million points (more than gopro-415 at 1/4 holds; a million
    /// costs 10 s in the unoptimised test build) is read back as it was written, with its
    /// points and its growth's refused tracks in arrays (a JSON header of a few hundred bytes),
    /// an end state with its own fields
    /// too, and a state cut short is refused: every segment of both chains continues from what
    /// this read gives.
    #[test]
    fn a_large_state_is_read_back_without_json() {
        let tmp = tempfile::tempdir().unwrap();
        let root = cap_std::fs::Dir::open_ambient_dir(tmp.path(), cap_std::ambient_authority()).unwrap();
        let store = parallaxcraft_store::LocalFolder::open(root).unwrap();
        let scope = TempScope::new("test", "state").unwrap();
        let points: Vec<PointRecord> = (0..250_000u32)
            .map(|k| PointRecord {
                track: k,
                component: (k % 3) as usize,
                x: [f64::from(k) * 0.1, -1.0 / f64::from(k + 1), f64::from(k).sqrt()],
                active: (0..2 + k % 3).map(|i| (k + i) % 415).collect(),
                on: k % 7 != 0,
            })
            .collect();
        let earlier = ReconRecord {
            images: vec![1, 2],
            sensors: vec![],
            poses: vec![],
            reference: Some(1),
            points: points[..10].to_vec(),
            principal: vec![],
            focal: vec![],
            start: None,
            not_oriented: vec![(9, "no_start".into())],
            growth: None,
            earlier: vec![],
            base: vec![],
            base_links: vec![],
        };
        let state_points = points[..1000].to_vec();
        let growth = parallaxcraft_sfm::GrowthState {
            waiting: vec![(3, None, 1)],
            last_global: 2,
            released: false,
            pair_undone: vec![],
            anew_above: Some(2),
            poses: vec![],
            regions: vec![(0, "3ff0000000000000".into(), "covers".into())],
            revived: vec![(1, "00000000000000ff".into())],
            refused: (0..100_000u32).map(|t| (2 * t, t % 2)).collect(),
        };
        let record = ReconRecord { points, earlier: vec![earlier.clone()], growth: Some(growth), ..earlier };
        let name = put_reconstruction(&store, &scope, record.clone()).unwrap();
        assert!(read_reconstruction(&store, &name).unwrap() == record);
        let head = store.head(&name, &READ_BUDGET).unwrap();
        assert!(
            store.chunk(&name, &head, STATE_HEADER, &READ_BUDGET).unwrap().len() < 1024,
            "no points in JSON"
        );

        let state = EndState {
            round: 3,
            group_images: vec![1, 2],
            sensors: vec![],
            poses: vec![],
            component_of: vec![(1, 0), (2, 0)],
            references: vec![1],
            points: state_points,
            principal: vec![(2, [0.5, -0.25])],
            focal: vec![(2, 1.5)],
            not_oriented: vec![],
            solves: vec![],
            kept_out: vec![(4, 1), (8, 2)],
            fallback: None,
            segment: 4,
            cut: None,
        };
        let name = put_end_state(&store, &scope, state.clone()).unwrap();
        assert_eq!(read_end_state(&store, &name).unwrap(), state);
        // With a cut solve (pxc-zxvj): its points and passed observations in arrays, every value
        // of its solver state exact (the infinite scale of least squares too).
        let solver = parallaxcraft_ba::SolveState {
            gauges: vec![parallaxcraft_ba::ComponentGauge::Internal {
                reference: 0,
                scale: 1,
                distance: 0.1,
            }],
            bases: vec![None, Some(nalgebra::Matrix3x2::new(1.0, 0.0, 0.0, 1.0 / 3.0, 0.0, -0.5))],
            loss: parallaxcraft_ba::Loss::LEAST_SQUARES,
            start_cost: 1e3 / 7.0,
            lambda: 1e-4,
            nu: 2.0,
            iterations: 7,
            accepted: 5,
            rejected_in_a_row: 1,
            last_step_small: false,
            forcing: Some((0.1, 1e-3 / 3.0)),
            inner: parallaxcraft_ba::InnerReport {
                solves: 7,
                iterations: 90,
                limited: 2,
                failed: 0,
                residual: 0.3,
            },
            point_damping: vec![(3, 4.0)],
            flat: vec![(142.0, 1e-9)],
            edge: Some((vec![2, 5], 142.5)),
        };
        let cut = parallaxcraft_sfm::SolveCut {
            candidates: vec![(0, vec![FrameTerm::F, FrameTerm::K1])],
            free: vec![(0, vec![FrameTerm::F])],
            held: Some(vec![(
                0,
                vec![(FrameTerm::K1, parallaxcraft_ba::analysis::HoldReason::NullDirection)],
            )]),
            rejected_before: 3,
            passed: (0..1000u32).map(|t| (t, t % 3)).collect(),
            sensors: vec![parallaxcraft_types::sensor::FrameTerms { f: 1000.0 / 3.0, ..Default::default() }],
            cameras: vec![(parallaxcraft_sfm::pose_bits(&Pose::identity()), [0.1, -0.2], 1.0 / 7.0)],
            cuts: 2,
            points: (0..50u32)
                .map(|t| PointRecord {
                    track: t,
                    component: 0,
                    x: [t as f64 / 3.0, 1.0, -2.0],
                    active: vec![],
                    on: true,
                })
                .collect(),
            solver,
        };
        let cut_state = EndState { cut: Some(Box::new(cut)), ..state.clone() };
        let name = put_end_state(&store, &scope, cut_state.clone()).unwrap();
        assert_eq!(read_end_state(&store, &name).unwrap(), cut_state);

        // A state whose point lists name more points than it holds.
        let json = parallaxcraft_types::canonical::to_canonical_json(&record).unwrap();
        let mut w = ContainerWriter::new(RECONSTRUCTION_KIND, RECONSTRUCTION_SCHEMA.version).unwrap();
        w.chunk(STATE_HEADER, 1, json)
            .unwrap()
            .chunk(STATE_COUNTS, 2, [2u64.to_le_bytes(), 0u64.to_le_bytes()].concat())
            .unwrap()
            .chunk(STATE_POINTS, 1, vec![0; STATE_POINT_LEN])
            .unwrap()
            .chunk(STATE_ACTIVE, 0, vec![])
            .unwrap()
            .chunk(STATE_REFUSED, 0, vec![])
            .unwrap();
        let (_, bytes) = w.finish().unwrap();
        let short = store.put(&scope, &bytes, NameRule::Container).unwrap().name;
        assert!(matches!(read_reconstruction(&store, &short), Err(TaskFailure::Error { .. })));
    }

    /// Each value of each step parameter reaches the method (its parameters, or the term states
    /// of the sensors) and the parameters of the plan task (its cache key, and so the keys of
    /// the tasks that read the plan); the defaults are the method's defaults and the saved
    /// states.
    #[test]
    fn every_setting_value_reaches_the_method_and_the_plan_key() {
        let read = |k: &str, v: &str| Settings::read(&BTreeMap::from([(k.to_string(), v.to_string())]));
        let default = Settings::read(&BTreeMap::new()).unwrap();
        assert_eq!(default.params(), Params::default());
        // b1 free from the focal-plane rule, the rest of the saved states at their defaults.
        let mut saved = FrameTermStates::default();
        saved.0[FrameTerm::B1.index()] = TermState::FreeFromGivenStart;
        assert_eq!(default.states(saved), saved);
        let mut keys = BTreeSet::from([default.canonical()]);
        let mut fresh = |s: &Settings| keys.insert(s.canonical());

        for (k, word) in TERM_WORDS.iter().enumerate() {
            let s = read(TERMS, word).unwrap();
            let states = s.states(saved);
            for t in FrameTerm::ALL {
                let free = matches!(states.get(t), TermState::Free | TermState::FreeFromGivenStart);
                assert_eq!(free, t == FrameTerm::ALL[k], "terms = {word}: {t:?}");
            }
            assert!(fresh(&s), "terms = {word}");
        }
        // A user state comes before the focal-plane rule; a listed b1 keeps its given start.
        let none = read(TERMS, "none").unwrap().states(saved);
        assert_eq!(none.get(FrameTerm::B1), TermState::FixedByUser);
        assert_eq!(none.get(FrameTerm::F), TermState::FixedByUser);
        assert_eq!(none.get(FrameTerm::K4), TermState::FixedByDefault);
        assert_eq!(
            read(TERMS, "b1").unwrap().states(saved).get(FrameTerm::B1),
            TermState::FreeFromGivenStart
        );
        // The default set given explicitly is the user's choice: its key differs from no setting.
        let explicit = read(TERMS, INFO.param(TERMS).unwrap().default).unwrap();
        assert_eq!(explicit.states(FrameTermStates::default()), FrameTermStates::default());
        assert!(fresh(&explicit) && fresh(&read(TERMS, "none").unwrap()));
        assert!(read(TERMS, "f,x").is_err());

        let off = read(AUTO_TERMS, "off").unwrap();
        assert!(
            !off.params().auto_terms && off.params().observability_limits().position_sigma_px.is_infinite()
        );
        assert!(fresh(&off));
        for n in [3usize, 4, 1000] {
            let s = read(MIN_TRACK_LENGTH, &n.to_string()).unwrap();
            assert_eq!(s.params().min_track_length, n);
            assert!(fresh(&s), "min_track_length = {n}");
        }
        assert!(read(MIN_TRACK_LENGTH, "1").is_err());

        // The partition and the review mode (pxc-1mk5; sparse §5.5 "Partition and merge"): each
        // value its own key and its method value; the sizes from the node's memory only when the
        // plan task needs them.
        assert!(default.needs_node_memory() && default.params().global_adjustment);
        for (k, v) in
            [(PARTITION, "on"), (PARTITION, "off"), (GLOBAL_ADJUSTMENT, "off"), (SUBMODEL_SIZE, "40")]
        {
            assert!(fresh(&read(k, v).unwrap()), "{k} = {v}");
        }
        assert!(!read(GLOBAL_ADJUSTMENT, "off").unwrap().params().global_adjustment);
        let sized = read(SUBMODEL_SIZE, "40").unwrap();
        assert!(sized.params().submodel_size == 40 && !sized.needs_node_memory());
        assert!(!read(PARTITION, "off").unwrap().needs_node_memory());
        assert!(read(SUBMODEL_SIZE, "2").is_err() && read(PARTITION, "always").is_err());

        // The size of each component's sub-models: `off` never cuts; `auto` leaves a small job
        // whole, `on` does not; `auto` sizes from the memory: a set whose growth fits the node is
        // one part, one that does not is cut into sub-models that fit.
        let p = parallaxcraft_sfm::partition::PartitionParams::default();
        let small = ComponentSize { images: 150, points: 30_000, observations: 120_000, factor: 2_000_000 };
        let at = |partition: &str, size: &str| {
            Settings::read(&BTreeMap::from([
                (PARTITION.to_string(), partition.to_string()),
                (SUBMODEL_SIZE.to_string(), size.to_string()),
            ]))
            .unwrap()
        };
        assert_eq!(component_limit(&at("off", "50"), small, None, None, &p), None);
        assert_eq!(component_limit(&at("auto", "50"), small, None, None, &p), None);
        assert_eq!(component_limit(&at("on", "50"), small, None, None, &p), Some(50));
        assert_eq!(component_limit(&at("on", "150"), small, None, None, &p), None);
        let large =
            ComponentSize { images: 20_000, points: 4_000_000, observations: 16_000_000, factor: 8 << 30 };
        let read = large.observations;
        let whole = chain_memory(large, read, ReducedMethod::Factored);
        let of = |held, memory| component_limit(&at("auto", "auto"), large, held, memory, &p);
        let limit = |memory| of(None, memory);
        assert_eq!(limit(Some(whole)), None, "fits: one part");
        let budget = whole / 4;
        let n = limit(Some(budget)).expect("cut");
        assert!(n > 1000 && n < large.images, "{n}");
        let rate = |v: u64| v * n / large.images;
        let sub = ComponentSize {
            images: n,
            points: rate(large.points),
            observations: rate(large.observations),
            factor: rate(large.factor),
        };
        assert!(chain_memory(sub, sub.observations, ReducedMethod::Factored) <= budget);
        assert_eq!(limit(None), None, "no memory given");
        // A growth reads its own part alone: a node that holds no whole plan cuts the component
        // too. In a continued run every growth reads the plan whole, and the component is left
        // whole there (the planner refuses it then).
        let little = Some(CHAIN_MEMORY_BASE + read * CHAIN_MEMORY_PER_PLAN_OBSERVATION);
        assert!(limit(little).is_some_and(|m| m < large.images));
        assert_eq!(of(Some(read), little), None);
    }
}
