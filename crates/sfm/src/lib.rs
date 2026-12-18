#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Orientation: incremental reconstruction, components, adjustment groups, and the end
//! sequence (plans/fv/sparse.md §5.5, §5.6; plans/fv/platform.md §3.3 row `parallaxcraft-sfm`).
//! Own code; the method sources are named in each module.
//!
//! The stage runs in four task kinds (the pipeline adapter): a plan task forms the components
//! of the accepted view graph and the adjustment groups ([`view_graph_components`],
//! [`adjustment_groups`]); one reconstruction task per component of the view graph
//! ([`grow::reconstruct`]: one or more starts, each a component of the result); one link task
//! that decides the provisional links and the joins of the parts on that geometry
//! ([`link::decide`]), then attaches the images with no calibration start by P4Pf
//! ([`attach::attach`]); one adjustment task per group ([`end::adjust_group`]), of the parts after
//! the joins. [`orient`] runs the same functions in one call, for tests.
//!
//! Choices where the plan gives no number or form (MVP-C3; written in its close reason):
//! - every stated value is in [`params::Params`] with its default;
//! - local adjustments hold the sensor terms; growth-stage global adjustments free f and k1,
//!   then k2 from ten oriented images of the sensor, and all saved-free terms at the last
//!   release; every global solve runs the observability test first;
//! - the absolute-pose threshold is the widest level of the match stage (0.004 × the mean
//!   image side); the inlier ladder comes with M1-03;
//! - a waiting image has 10 tries; each growth step starts by triangulating again the tracks
//!   that have no switched-on point (a refused point can return at the next step);
//! - when growth by absolute pose has stalled after the calibration release, an image with too
//!   few 2D–3D correspondences is posed from a verified pair with an oriented image
//!   ([`Params::pair_pose`], grow.rs `pair_pose`; the hybrid pose of Camposeco et al. 2018 with
//!   the relative pose known; pxc-2yf2);
//! - the start candidates are tested in the order of their robust matches times the reach of
//!   their growth forecast ([`Params::start_by_reach`], grow.rs `forecast`), and when the
//!   growth of a start ends, a new start takes the images that it did not reach, each start a
//!   component of its own ([`Params::start_again`]); a track that two components see has a
//!   point in each ([`model::PointKey`]; sparse §5.5 "Start pair", "Components"; pxc-gzq);
//! - the end filter refits the point of a track after a rejection, cameras fixed
//!   ([`Recon::refit`]), so the observation set it gives is the one the next solve keeps;
//! - the reconstruction of a component is a chain of segments of growth steps, each up to
//!   [`Params::growth_work_per_segment`] of work ([`reconstruct_segment`]), the
//!   adjustment of a group a chain of segments of the end sequence, each one round or the part
//!   of a round's solve up to a stated number of its attempted steps ([`end_begin`],
//!   [`end_round`], [`SolveCut`]); each segment state holds what an equal continuation needs, so
//!   a chain cut anywhere gives the result of the one-call functions.

pub mod again;
pub mod attach;
pub mod continued;
pub mod end;
pub mod extend;
pub mod global;
pub mod grow;
pub mod input;
pub mod link;
pub mod loops;
pub mod merge;
pub mod model;
pub mod params;
pub mod partition;
pub mod rotavg;

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_camera::Camera;
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::FrameTerms;
use serde::{Deserialize, Serialize};

pub use end::{
    AfterRecord, EndState, GroupResult, RoundEnd, SolveCut, adjust_group, end_begin, end_round,
    triangulate_after,
};
pub use grow::{
    GrowthState, Reconstruction, SegmentEnd, StartInfo, global_adjust, growth_adjust, reconstruct,
    reconstruct_segment,
};
pub use input::{
    BaseCamera, BaseComponentIn, BaseIn, BasePoint, ImageIn, LinkIn, LinkMatch, ObsIn, PairIn, SensorIn,
    SensorStart, SfmInput, SupportKind, TrackIn, WaitMatch, WaitingIn,
};
pub use link::{Joined, LinkRecord};
pub use merge::MergeRecord;
pub use model::{Ctx, Point, Recon};
pub use parallaxcraft_ba::ReducedMethod;
pub use params::{Engine, GlobalParams, LinkParams, Params};
pub use partition::{Partition, SubModel};

/// The engine behind the stage (plans/fv/sparse.md §5.5: engines behind one trait; the global
/// engine and the hybrid are the M1-18 trial). [`grow::reconstruct`] runs the engine of the
/// parameters ([`engine`]); the link decision and the end sequence after it are the same for
/// every engine.
pub trait Reconstructor: std::fmt::Debug + Send + Sync {
    /// Reconstructs one component of the view graph.
    fn reconstruct(&self, ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction;
}

/// The incremental engine.
#[derive(Clone, Copy, Debug, Default)]
pub struct Incremental;

impl Reconstructor for Incremental {
    fn reconstruct(&self, ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
        grow::reconstruct_incremental(ctx, images, seed)
    }
}

/// The global engine ([`global`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Global;

impl Reconstructor for Global {
    fn reconstruct(&self, ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
        global::reconstruct(ctx, images, seed)
    }
}

/// The hybrid: global rotations, then incremental growth ([`global::hybrid_rotations`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Hybrid;

impl Reconstructor for Hybrid {
    fn reconstruct(&self, ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
        grow::reconstruct_hybrid(ctx, images, seed)
    }
}

/// The engine of the parameters ([`GlobalParams::engine`]).
pub fn engine(params: &Params) -> &'static dyn Reconstructor {
    match params.global.engine {
        Engine::Incremental => &Incremental,
        Engine::Global => &Global,
        Engine::Hybrid => &Hybrid,
    }
}

/// The components of the accepted view graph (images joined by verified pairs), each with two
/// or more images, ordered by their lowest image id; and the images in no verified pair.
pub fn view_graph_components(input: &SfmInput) -> (Vec<BTreeSet<u32>>, Vec<u32>) {
    let images: BTreeSet<u32> = input.images.iter().map(|i| i.id).collect();
    let mut parent: BTreeMap<u32, u32> = images.iter().map(|i| (*i, *i)).collect();
    fn root(parent: &BTreeMap<u32, u32>, mut i: u32) -> u32 {
        while let Some(&p) = parent.get(&i) {
            if p == i {
                break;
            }
            i = p;
        }
        i
    }
    let mut paired = BTreeSet::new();
    for p in &input.pairs {
        if !(images.contains(&p.a) && images.contains(&p.b)) || p.a == p.b {
            continue;
        }
        paired.insert(p.a);
        paired.insert(p.b);
        let (ra, rb) = (root(&parent, p.a), root(&parent, p.b));
        if ra != rb {
            parent.insert(ra.max(rb), ra.min(rb));
        }
    }
    let mut comps: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for &i in &paired {
        comps.entry(root(&parent, i)).or_default().insert(i);
    }
    let alone = images.iter().copied().filter(|i| !paired.contains(i)).collect();
    (comps.into_values().filter(|c| c.len() >= 2).collect(), alone)
}

/// The adjustment groups: components that share a sensor with a saved-free term, joined
/// transitively; each a list of component indices, ordered by the lowest one.
pub fn adjustment_groups(input: &SfmInput, components: &[BTreeSet<u32>]) -> Vec<Vec<usize>> {
    let sensor_of: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
    let free_sensor = |s: usize| {
        input.sensors.get(s).is_some_and(|x| {
            x.states.0.iter().any(|t| {
                matches!(
                    t,
                    parallaxcraft_types::sensor::TermState::Free
                        | parallaxcraft_types::sensor::TermState::FreeFromGivenStart
                )
            })
        })
    };
    let mut group: Vec<usize> = (0..components.len()).collect();
    let mut owner: BTreeMap<usize, usize> = BTreeMap::new();
    for (c, imgs) in components.iter().enumerate() {
        for i in imgs {
            let Some(&s) = sensor_of.get(i) else { continue };
            if !free_sensor(s) {
                continue;
            }
            match owner.get(&s) {
                Some(&o) => {
                    let (a, b) = (find(&group, o), find(&group, c));
                    if a != b {
                        group[a.max(b)] = a.min(b);
                    }
                }
                None => {
                    owner.insert(s, c);
                }
            }
        }
    }
    let mut out: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for c in 0..components.len() {
        out.entry(find(&group, c)).or_default().push(c);
    }
    out.into_values().collect()
}

fn find(group: &[usize], mut c: usize) -> usize {
    while group[c] != c {
        c = group[c];
    }
    c
}

/// A pose by the bits of its values (w, x, y, z of the quaternion, then t), hexadecimal: a
/// segment state reads it back bit for bit. The stored pose form cannot do this: it normalises
/// a quaternion that is off unit length by more than rounding, and canonical JSON has no
/// negative zero.
pub type PoseBits = [String; 7];

/// The bits of a pose.
pub fn pose_bits(pose: &Pose) -> PoseBits {
    let (q, t) = pose.to_parts();
    let v = [q[0], q[1], q[2], q[3], t[0], t[1], t[2]];
    v.map(|x| format!("{:016x}", x.to_bits()))
}

/// A pose from its bits, as it was.
pub fn pose_from_bits(bits: &PoseBits) -> Result<Pose, String> {
    let mut v = [0.0; 7];
    for (x, text) in v.iter_mut().zip(bits) {
        *x = f64::from_bits(u64::from_str_radix(text, 16).map_err(|_| format!("{text:?} is not a value"))?);
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err("a pose value is not finite".into());
    }
    let q = nalgebra::Quaternion::new(v[0], v[1], v[2], v[3]);
    if (q.norm() - 1.0).abs() > 1e-9 {
        return Err(format!("the rotation quaternion has length {}", q.norm()));
    }
    Ok(Pose {
        rotation: nalgebra::UnitQuaternion::new_unchecked(q),
        translation: nalgebra::Vector3::new(v[4], v[5], v[6]),
    })
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// A point of a reconstruction record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointRecord {
    pub track: u32,
    /// The component of the point in its state ([`model::PointKey`]); 0 in a reconstruction.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub component: usize,
    pub x: [f64; 3],
    pub active: Vec<u32>,
    pub on: bool,
}

/// The stored result of a reconstruction segment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReconRecord {
    pub images: Vec<u32>,
    /// The calibration copy of each sensor (index, terms).
    pub sensors: Vec<(usize, FrameTerms)>,
    pub poses: Vec<(u32, Pose)>,
    pub reference: Option<u32>,
    pub points: Vec<PointRecord>,
    /// The principal-point offset of each image that has its own ([`Recon::principal`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub principal: Vec<(u32, [f64; 2])>,
    /// The focal-length offset of each image that has its own ([`Recon::focal`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub focal: Vec<(u32, f64)>,
    pub start: Option<StartInfo>,
    pub not_oriented: Vec<(u32, String)>,
    /// The state of growth while the reconstruction chain goes on (a segment that ends with
    /// `continue`); `None` in a finished reconstruction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub growth: Option<GrowthState>,
    /// The finished reconstructions of the starts before this one, in their order
    /// ([`Reconstruction::earlier`]); `images` of each are the images given to its start.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub earlier: Vec<ReconRecord>,
    /// The base components (their index in [`BaseIn::components`]) whose kept cameras this part
    /// holds: a part of a continued run that grew from a base component, or a join of such
    /// parts. Empty for a part of a new start.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base: Vec<usize>,
    /// The images whose pose passed in this part and in other base parts of its view-graph
    /// component: each stays in the part with the most active observations (the lowest base
    /// component on a tie) and links the base components that it passed in (plans/fv/sparse.md
    /// §5.5 "Continuing an orientation", "Growth"): (image, the base components).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub base_links: Vec<(u32, Vec<usize>)>,
}

impl ReconRecord {
    /// The record of a reconstruction.
    pub fn of(images: &BTreeSet<u32>, r: &Reconstruction) -> Self {
        let (sensors, poses, reference, points) = match &r.recon {
            Some(rc) => (
                rc.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(),
                rc.poses.iter().map(|(i, p)| (*i, *p)).collect(),
                rc.references.first().copied(),
                rc.points
                    .iter()
                    .map(|(key, p)| PointRecord {
                        track: key.0,
                        component: key.1,
                        x: [p.x.x, p.x.y, p.x.z],
                        active: p.active.iter().copied().collect(),
                        on: p.on,
                    })
                    .collect(),
            ),
            None => (vec![], vec![], None, vec![]),
        };
        Self {
            images: images.iter().copied().collect(),
            sensors,
            poses,
            reference,
            points,
            principal: r.recon.as_ref().map(Recon::principal_record).unwrap_or_default(),
            focal: r.recon.as_ref().map(Recon::focal_record).unwrap_or_default(),
            start: r.start.clone(),
            not_oriented: r.not_oriented.iter().map(|(i, s)| (*i, s.clone())).collect(),
            growth: None,
            earlier: r.earlier.iter().map(|e| Self::of(&e.images(), e)).collect(),
            base: r.base.clone(),
            base_links: r.base_links.clone(),
        }
    }

    /// The reconstructions of the record apart, one for each start, in the order of the starts.
    /// An image that a later start oriented has no reason left in the starts before it, so the
    /// first reason of an image over the list is the reason of an image that is not oriented.
    pub fn parts(&self) -> Vec<ReconRecord> {
        let mut parts = self.earlier.clone();
        parts.push(ReconRecord { earlier: vec![], ..self.clone() });
        let posed: BTreeSet<u32> = parts.iter().flat_map(|p| p.poses.iter().map(|(i, _)| *i)).collect();
        for p in &mut parts {
            p.not_oriented.retain(|(i, _)| !posed.contains(i));
        }
        parts
    }

    /// The state of this start again (`None` when it found no valid start, or a stored
    /// calibration has no valid region); the starts before it are apart ([`ReconRecord::parts`]).
    pub fn recon(&self, input: &SfmInput) -> Option<Recon> {
        let reference = self.reference?;
        let mut cameras = BTreeMap::new();
        for (s, terms) in &self.sensors {
            let sensor = input.sensors.get(*s)?;
            cameras.insert(*s, Camera::new(sensor.model, sensor.width, sensor.height, *terms).ok()?);
        }
        Some(Recon {
            cameras,
            poses: self.poses.iter().copied().collect(),
            component_of: self.poses.iter().map(|(i, _)| (*i, 0)).collect(),
            references: vec![reference],
            points: self
                .points
                .iter()
                .map(|p| {
                    (
                        (p.track, p.component),
                        Point {
                            x: nalgebra::Vector3::from(p.x),
                            active: p.active.iter().copied().collect(),
                            on: p.on,
                        },
                    )
                })
                .collect(),
            principal: Recon::principal_from(&self.principal),
            focal: Recon::focal_from(&self.focal),
        })
    }
}

/// The whole orientation in one call (the functions of the three task kinds, in order).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Orientation {
    pub components: Vec<BTreeSet<u32>>,
    /// The partition of each component (one sub-model with no copies when it is not cut).
    pub partitions: Vec<partition::Partition>,
    /// The reconstruction of each sub-model, in the order of the components and their
    /// sub-models.
    pub records: Vec<ReconRecord>,
    /// The merge of the sub-models, when a component was cut or the review mode is on.
    pub merge: Option<merge::MergeRecord>,
    /// The link decision, and when it joined something the input with its tracks built again
    /// and the parts after the joins (then `groups` are groups of these parts).
    pub links: Joined,
    /// The record of the track extension over all groups, when it ran (the inputs it extended
    /// are not kept here).
    pub extension: Option<extend::ExtendRecord>,
    pub groups: Vec<(Vec<usize>, GroupResult)>,
    /// Images in no verified pair, or of a component that did not start or was not published.
    pub not_oriented: BTreeMap<u32, String>,
}

/// The seed of the reconstruction of one component, from the run seed and the component's
/// position in the view-graph order.
pub fn component_seed(seed: u64, component: usize) -> u64 {
    parallaxcraft_geometry::sample::mix_seed(&[seed, component as u64])
}

/// The partition of each view-graph component (plans/fv/sparse.md §5.5 "Partition and merge"):
/// a component with more than [`Params::submodel_size`] own images (when it is set) is cut into
/// overlapping sub-models ([`partition::partition`]); every other is one sub-model with no
/// copies. The own images of a continued input ([`SfmInput::base`]) are its targets: the base is
/// not cut again ("Scale and partition").
pub fn partitions(
    input: &SfmInput,
    components: &[BTreeSet<u32>],
    params: &Params,
) -> Vec<partition::Partition> {
    components
        .iter()
        .map(|c| {
            // The global engine has no partition into sub-models (sparse §5.5).
            if params.submodel_size > 0
                && params.global.engine != Engine::Global
                && partition::own_images(input, c).len() > params.submodel_size
            {
                partition::partition(input, c, params.submodel_size, &params.partition)
            } else {
                partition::Partition {
                    submodels: vec![partition::SubModel {
                        core: c.iter().copied().collect(),
                        copies: vec![],
                    }],
                    borders: vec![],
                }
            }
        })
        .collect()
}

/// The parts of the published components of an end sequence: the records that the track
/// extension and the end sequence after it start from.
pub fn published_records(result: &GroupResult) -> Vec<ReconRecord> {
    let sensors: Vec<(usize, FrameTerms)> = result.sensors.iter().map(|s| (s.sensor, s.terms)).collect();
    result
        .components
        .iter()
        .map(|c| ReconRecord {
            images: c.images.iter().map(|x| x.image).collect(),
            sensors: sensors.clone(),
            poses: c.images.iter().map(|x| (x.image, x.pose)).collect(),
            reference: Some(c.reference),
            points: c
                .points
                .iter()
                .map(|p| PointRecord {
                    track: p.track,
                    component: 0,
                    x: p.x,
                    active: p.support.clone(),
                    on: true,
                })
                .collect(),
            principal: c
                .images
                .iter()
                .filter(|x| x.principal != [0.0, 0.0])
                .map(|x| (x.image, x.principal))
                .collect(),
            focal: c.images.iter().filter(|x| x.focal != 0.0).map(|x| (x.image, x.focal)).collect(),
            start: None,
            not_oriented: vec![],
            growth: None,
            earlier: vec![],
            // The link decision is past: only it reads a part's base components.
            base: vec![],
            base_links: vec![],
        })
        .collect()
}

/// Whether the parts of the reconstructions go through [`merge::merge`]: a component was cut, or
/// the review mode keeps one pose per image and one held calibration.
pub fn merges(partitions: &[partition::Partition], params: &Params) -> bool {
    !params.global_adjustment || partitions.iter().any(|p| p.submodels.len() > 1)
}

/// The parts of the sub-models' reconstructions, merged ([`merge::merge`]; the review mode: kept
/// apart, with one held calibration, [`merge::hold_calibration`]). `records` are the
/// reconstructions of the sub-models of `partitions`, in their order.
pub fn merge_parts(
    input: &SfmInput,
    params: &Params,
    partitions: &[partition::Partition],
    records: &[ReconRecord],
) -> (Vec<ReconRecord>, merge::MergeRecord) {
    let mut parts = Vec::new();
    let mut submodel = Vec::new();
    for (u, r) in records.iter().enumerate() {
        for p in r.parts() {
            parts.push(p);
            submodel.push(u);
        }
    }
    let mut primary = BTreeMap::new();
    let mut first = 0usize;
    for p in partitions {
        for (i, k) in p.primary() {
            primary.insert(i, first + k);
        }
        first += p.submodels.len();
    }
    let sources = merge::Sources { submodel: &submodel, primary: &primary };
    let (mut out, record) = merge::merge(input, params, &parts, sources, params.global_adjustment);
    if !params.global_adjustment {
        merge::hold_calibration(input, params, &mut out);
    }
    (out, record)
}

/// The adjustment groups of parts that are each a component: in the review mode each part alone
/// (its calibration held, it shares no free term), else by [`adjustment_groups`].
pub fn part_groups(input: &SfmInput, params: &Params, parts: &[ReconRecord]) -> Vec<Vec<usize>> {
    if !params.global_adjustment {
        return (0..parts.len()).map(|k| vec![k]).collect();
    }
    let sets: Vec<BTreeSet<u32>> = parts.iter().map(|p| p.images.iter().copied().collect()).collect();
    adjustment_groups(input, &sets)
}

/// The track extension with known poses after the end sequence of a group (plans/fv/sparse.md
/// §5.5 "Track extension with known poses"): the tracks of `input` extended by the published
/// components of `result` ([`extend::extend`]), then the end sequence again from these
/// components on the extended tracks. `None` when the extension added nothing, or when the end
/// sequence after it did not publish every image that `result` published (then `result`
/// stands). Also the record of the extension. `keep`: the end sequence holds a continued input's
/// base ([`Ctx::without_base`] when not).
pub fn extend_after_end(
    input: &SfmInput,
    params: &Params,
    result: &GroupResult,
    keys: &dyn extend::KeySource,
    keep: bool,
) -> Result<(Option<GroupResult>, extend::ExtendRecord), String> {
    if result.failure.is_some() || result.components.is_empty() {
        return Ok((None, extend::ExtendRecord::default()));
    }
    let records = published_records(result);
    let (extended, record) = extend::extend(input, params, &records, keys)?;
    let Some(extended) = extended else { return Ok((None, record)) };
    Ok((adjust_after_end(&extended, params, result, keep), record))
}

/// The end sequence again from the published components of `result`, on `input`: the input of
/// the end sequence with tracks extended or added after it (the track extension, the verification
/// again after a calibration change, [`again`]). The new result is kept only when it publishes and
/// orients no fewer images; else `None`, and the first result stands.
pub fn adjust_after_end(
    input: &SfmInput,
    params: &Params,
    result: &GroupResult,
    keep: bool,
) -> Option<GroupResult> {
    if result.failure.is_some() || result.components.is_empty() {
        return None;
    }
    let records = published_records(result);
    let ctx = if keep { Ctx::new(input, params) } else { Ctx::new(input, params).without_base() };
    let parts: Vec<Recon> = records.iter().filter_map(|r| r.recon(input)).collect();
    let again = adjust_group(&ctx, &parts);
    let posed = |g: &GroupResult| g.components.iter().map(|c| c.images.len()).sum::<usize>();
    let kept = again.failure.is_none() && posed(&again) >= posed(result);
    kept.then_some(again)
}

/// Runs plan, reconstruction, and adjustment in one call, without the track extension (it reads
/// the key points of the images: [`orient_with_keys`]).
pub fn orient(input: &SfmInput, params: &Params, seed: u64) -> Orientation {
    orient_with(input, params, seed, true)
}

/// [`orient`] of a continued input ([`SfmInput::base`]) under `base` = `keep` (`keep`) or
/// `adjust`: the same growth, then the link decision and the end sequence of the value
/// ([`link::decide_with`]; under `adjust` the end sequence holds nothing,
/// [`Ctx::without_base`]). For an input with no base the two are [`orient`].
pub fn orient_with(input: &SfmInput, params: &Params, seed: u64, keep: bool) -> Orientation {
    // With no key points nothing can fail: the error arm is never taken.
    orient_with_keys(input, params, seed, keep, None).unwrap_or_default()
}

/// [`orient_with`], each adjustment followed by the track extension on the key points of `keys`
/// (none: no extension, [`extend_after_end`]).
pub fn orient_with_keys(
    input: &SfmInput,
    params: &Params,
    seed: u64,
    keep: bool,
    keys: Option<&dyn extend::KeySource>,
) -> Result<Orientation, String> {
    let keep = keep && input.base.is_some();
    let ctx = Ctx::new(input, params);
    let (components, alone) = view_graph_components(input);
    let mut not_oriented: BTreeMap<u32, String> =
        alone.into_iter().map(|i| (i, "no_verified_pairs".to_string())).collect();
    let partitions = partitions(input, &components, params);
    let units: Vec<BTreeSet<u32>> =
        partitions.iter().flat_map(|p| p.submodels.iter().map(partition::SubModel::images)).collect();
    let records: Vec<ReconRecord> = units
        .iter()
        .enumerate()
        .map(|(u, imgs)| ReconRecord::of(imgs, &grow::reconstruct(&ctx, imgs, component_seed(seed, u))))
        .collect();
    let merged = merges(&partitions, params).then(|| merge_parts(input, params, &partitions, &records));
    let all: Vec<ReconRecord> = match &merged {
        Some((parts, _)) => parts.clone(),
        None => records.iter().flat_map(ReconRecord::parts).collect(),
    };
    // The review mode decides no link: a join would make one component of sub-models adjusted
    // apart.
    let links = if params.global_adjustment {
        link::decide_with(input, params, &all, keep)
    } else {
        let n = all.len() as u32;
        Joined {
            record: LinkRecord { round: 1, parts_in: n, parts_out: n, ..Default::default() },
            joined: None,
        }
    };
    for (image, why) in attach::reasons(input, &links.record.attached) {
        match why {
            None => not_oriented.remove(&image),
            Some(why) => not_oriented.insert(image, why),
        };
    }
    // The groups of the view-graph components, each with the parts of its chains; after a merge,
    // the groups of the merged parts; after a join, the groups of the joined parts; each part a
    // component of its own.
    type Groups = Vec<(Vec<usize>, Vec<ReconRecord>)>;
    let groups_of = |input: &SfmInput, parts: &[ReconRecord]| -> Groups {
        part_groups(input, params, parts)
            .into_iter()
            .map(|g| {
                let starts = g.iter().map(|&c| parts[c].clone()).collect();
                (g, starts)
            })
            .collect()
    };
    let (input, groups_of): (&SfmInput, Groups) = match (&links.joined, &merged) {
        (None, None) => (
            input,
            adjustment_groups(input, &components)
                .into_iter()
                .map(|g| {
                    let starts = g.iter().flat_map(|&c| records[c].parts()).collect();
                    (g, starts)
                })
                .collect(),
        ),
        (None, Some((parts, _))) => (input, groups_of(input, parts)),
        (Some((rebuilt, parts)), _) => (rebuilt, groups_of(rebuilt, parts)),
    };
    let ctx = if keep { Ctx::new(input, params) } else { Ctx::new(input, params).without_base() };
    let mut groups = Vec::new();
    let mut extension: Option<extend::ExtendRecord> = None;
    for (g, starts) in groups_of {
        let parts: Vec<Recon> = starts.iter().filter_map(|r| r.recon(input)).collect();
        for (i, why) in starts.iter().flat_map(|r| &r.not_oriented) {
            not_oriented.entry(*i).or_insert_with(|| why.clone());
        }
        if parts.is_empty() {
            continue;
        }
        let mut result = adjust_group(&ctx, &parts);
        if let Some(keys) = keys {
            let (again, record) = extend_after_end(input, params, &result, keys, keep)?;
            if let Some(again) = again {
                result = again;
            }
            let total = extension.get_or_insert_with(extend::ExtendRecord::default);
            total.add(&record);
        }
        for (i, why) in &result.not_oriented {
            not_oriented.insert(*i, why.clone());
        }
        groups.push((g, result));
    }
    Ok(Orientation {
        components,
        partitions,
        records,
        merge: merged.map(|(_, r)| r),
        links,
        extension,
        groups,
        not_oriented,
    })
}
