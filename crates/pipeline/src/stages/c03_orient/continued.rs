//! A continued orientation (C3 `start` = `continue`; plans/fv/sparse.md §5.5 "Continuing an
//! orientation"). The plan task reads the base (the orientation product that is current in the
//! job's pinned revision, a declared input of the task), decides the kept images and the
//! targets, moves the base's points to the tracks of this run by observation identity (image
//! and location id in a kept image, whose feature set is the base's), and gives the method its
//! base ([`parallaxcraft_sfm::BaseIn`]). The assembly copies the kept records of the base into
//! the product unchanged: the kept points under this run's track ids, the base's review records
//! of the kept cameras (marked as the base's), and the base components that no added image and
//! no changed track reaches.

use std::collections::{BTreeMap, BTreeSet};

use parallaxcraft_artifact::orientation::{
    CameraReview, Component, ContinuationReview, ContinuedComponent, GroupReview, Review,
};
use parallaxcraft_artifact::product::{Limit, ProductContent};
use parallaxcraft_sfm::continued::{BasePublished, base_in};
use parallaxcraft_sfm::end::{ComponentResult, GroupResult};
use parallaxcraft_sfm::{SensorStart, TrackImages, view_graph_components};
use parallaxcraft_store::ArtifactStore;
use parallaxcraft_types::sensor::{FrameTerm, FrameTerms, TermState};
use parallaxcraft_types::{ContentHash, ContentRef, ImageId, LocalId};
use serde::{Deserialize, Serialize};

use super::{
    Built, GroupOutcome, Links, OrientPlan, build_parts, component_sizes, finish_product, parameters,
    read_orientation,
};
use crate::task::TaskFailure;

/// The code of a base that the run cannot continue.
pub const BASE_NOT_USABLE: &str = "base_not_usable";
/// The input role of the base in the product of a continued run.
pub const BASE_ROLE: &str = "base";
/// The limit of a product with a component that converged on a kept base.
pub const KEPT_BASE: &str = "converged_on_kept_base";
/// The limit of kept cameras that disagree with the added images.
pub const KEPT_BASE_DISAGREES: &str = "kept_base_disagrees";

/// The continuation record of a plan: what the plan task decided about the base.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Continuation {
    /// The base: its product header.
    pub base: ContentHash,
    /// The kept images.
    pub kept: Vec<ImageId>,
    /// The images that the run orients, each with why.
    pub targets: Vec<(ImageId, String)>,
    /// Images that the base left not oriented with the same pose inputs: not tried again.
    pub not_tried: Vec<ImageId>,
    pub kept_tracks: u64,
    pub changed_tracks: u64,
    /// The base components that no added image and no changed track reaches: the product holds
    /// them as the base does.
    pub untouched: Vec<LocalId>,
    /// The parameters of the base run that differ from this run's.
    pub base_parameters: Vec<(String, String)>,
    /// Nothing to orient and nothing changed: the step computes nothing, and the base stays
    /// the product.
    pub up_to_date: bool,
}

/// A kept point: the base point (its component id and its place in the component's points)
/// and the track of this run that holds its observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct KeptPoint {
    pub component: u32,
    pub point: u32,
    pub track: u32,
}

/// A base point on a track of the run: track id, position, support images (local indices).
type BasePoint = (u32, [f64; 3], Vec<u32>);

/// The base as the plan task and the assembly read it.
#[derive(Clone, Debug)]
pub struct BaseRead {
    pub header: ContentHash,
    pub content: ProductContent,
    pub components: Vec<Component>,
    pub review: Review,
}

/// The base of a continued run whose current orientation is `current`: `current`, unless it
/// was itself continued under `keep` on the same matches (`matches`): then its own base, so
/// that the run with `base` = `adjust` that clears its limit (or a run of `keep` again) has
/// the same plan and reconstruction (plans/fv/sparse.md §5.5 "Keys and reuse").
pub fn base_of(
    store: &dyn ArtifactStore,
    current: &ContentHash,
    matches: &ContentHash,
) -> Result<ContentHash, crate::stage::StageError> {
    let content = super::product_of(store, current)?;
    let role = |r: &str| content.inputs.iter().find(|x| x.role == r).map(|x| x.hash);
    let kept = content.limits.iter().any(|l| l.code == KEPT_BASE);
    Ok(match role(BASE_ROLE) {
        Some(base) if kept && role("c02") == Some(*matches) => base,
        _ => *current,
    })
}

/// Reads the base through the checked readers.
pub fn read_base(store: &dyn ArtifactStore, header: &ContentHash) -> Result<BaseRead, TaskFailure> {
    let (content, components, review) = read_orientation(store, header)?;
    Ok(BaseRead { header: *header, content, components, review })
}

fn not_usable(detail: impl Into<String>) -> TaskFailure {
    TaskFailure::Error { code: BASE_NOT_USABLE.into(), detail: detail.into() }
}

/// Why a base camera is not kept (empty: kept): its image is still eligible, its feature set
/// is the one that the base's observations name, its sensor has the camera model and stored
/// size of the base's calibration, and no term that the user fixed at another value.
fn keep_test(
    plan: &OrientPlan,
    links: &Links,
    k: u32,
    component: &Component,
    camera: &parallaxcraft_artifact::orientation::Camera,
) -> String {
    let Some(image) = plan.images.get(k as usize) else { return "not_eligible".into() };
    if links.absent.iter().any(|(i, _)| *i == camera.image) {
        return "no_features".into();
    }
    if camera.features.is_none() || links.features.get(&camera.image) != camera.features.as_ref() {
        return "feature_set_changed".into();
    }
    if image.sensor != camera.sensor {
        return "sensor_changed".into();
    }
    let Some(cal) = component.calibrations.iter().find(|c| c.sensor == camera.sensor) else {
        return "no_base_calibration".into();
    };
    let Some(sensor) = plan.input.images.get(k as usize).and_then(|i| plan.input.sensors.get(i.sensor))
    else {
        return "not_eligible".into();
    };
    if sensor.model != cal.model || sensor.width != cal.width || sensor.height != cal.height {
        return "calibration_model_or_size_changed".into();
    }
    let fixed: Vec<&str> = FrameTerm::ALL
        .iter()
        .filter(|t| {
            sensor.states.get(**t) == TermState::FixedByUser && sensor.terms.get(**t) != cal.terms.get(**t)
        })
        .map(|t| crate::info::TERM_WORDS[t.index()])
        .collect();
    if fixed.is_empty() { String::new() } else { format!("fixed_term_differs ({})", fixed.join(",")) }
}

/// Continues `plan` (made by [`super::make_plan`] from the same inputs, its tracks in place, and
/// their images in `tracks`) from `base`: the kept images and the targets, the kept and changed
/// tracks, the held sensors, the base of the method, and the components of the run (those of the
/// view graph with a target or a changed track, each joined to every base component that it
/// touches). Gives the kept points.
/// A base with no kept image is refused ([`BASE_NOT_USABLE`]), never a new start.
pub fn continue_plan(
    plan: &mut OrientPlan,
    tracks: &TrackImages,
    links: &Links,
    base: &BaseRead,
    matches: &ContentHash,
) -> Result<(Continuation, Vec<KeptPoint>), TaskFailure> {
    let local: BTreeMap<ImageId, u32> =
        plan.images.iter().enumerate().map(|(k, i)| (i.id, k as u32)).collect();
    let ids: Vec<ImageId> = plan.images.iter().map(|i| i.id).collect();
    let same_matches = base.content.inputs.iter().any(|r| r.role == "c02" && r.hash == *matches);
    let ours = parameters(&plan.params);
    let base_parameters: Vec<(String, String)> =
        base.review.parameters.iter().filter(|p| !ours.contains(p)).cloned().collect();
    let same_inputs =
        same_matches && base_parameters.is_empty() && base.review.parameters.len() == ours.len();

    // Kept images (with their place in the base's components) and targets.
    let mut kept: BTreeMap<u32, usize> = BTreeMap::new();
    let mut targets: BTreeMap<u32, String> = BTreeMap::new();
    let mut refused: Vec<String> = Vec::new();
    let mut held: BTreeMap<usize, FrameTerms> = BTreeMap::new();
    for (c, comp) in base.components.iter().enumerate() {
        for cam in &comp.cameras {
            let Some(&k) = local.get(&cam.image) else {
                refused.push(format!("{}: not_eligible", cam.image.0));
                continue;
            };
            let why = keep_test(plan, links, k, comp, cam);
            if why.is_empty() {
                kept.insert(k, c);
                let s = plan.input.images[k as usize].sensor;
                if let Some(cal) = comp.calibrations.iter().find(|x| x.sensor == cam.sensor) {
                    held.entry(s).or_insert(cal.terms);
                }
            } else {
                refused.push(format!("{}: {why}", cam.image.0));
                targets.insert(k, format!("base_camera_not_kept: {why}"));
            }
        }
    }
    if kept.is_empty() {
        return Err(not_usable(format!("no base camera can be kept: {}", refused.join("; "))));
    }
    if base.components.iter().flat_map(|c| &c.points).any(|p| p.locations.len() != p.support.len()) {
        return Err(not_usable("the base names no observation identities"));
    }
    // The held sensors: the base calibration, a start that is usable.
    for (&s, terms) in &held {
        let sensor = &mut plan.input.sensors[s];
        sensor.terms = *terms;
        sensor.start = SensorStart::Usable;
    }
    let held_images: BTreeSet<u32> =
        plan.input.images.iter().filter(|i| held.contains_key(&i.sensor)).map(|i| i.id).collect();
    plan.input.waiting.retain(|w| !held_images.contains(&w.image));
    plan.not_oriented.retain(|(k, r)| {
        !kept.contains_key(k) && !(held_images.contains(k) && r.starts_with("no_focal_length"))
    });
    let mut not_tried: Vec<u32> = Vec::new();
    for n in &base.review.not_oriented {
        let Some(&k) = local.get(&n.image) else { continue };
        if kept.contains_key(&k) || targets.contains_key(&k) {
            continue;
        }
        if same_inputs {
            not_tried.push(k);
            plan.not_oriented.retain(|(i, _)| *i != k);
            plan.not_oriented.push((k, format!("not_tried_again: {}", n.reason)));
        } else {
            targets.insert(k, "not_oriented_in_base".into());
        }
    }
    let unusable: BTreeSet<u32> = plan.not_oriented.iter().map(|(k, _)| *k).collect();
    for k in 0..ids.len() as u32 {
        if !kept.contains_key(&k) && !not_tried.contains(&k) && !unusable.contains(&k) {
            targets.entry(k).or_insert_with(|| "added".into());
        }
    }

    // The observation identities of the base points in the kept images; the points whose every
    // support image is kept.
    let mut owner: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
    let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut whole: BTreeSet<(u32, u32)> = BTreeSet::new();
    for (c, comp) in base.components.iter().enumerate() {
        for (p, point) in comp.points.iter().enumerate() {
            let at = (c as u32, p as u32);
            if point.support.iter().all(|i| local.get(i).is_some_and(|k| kept.contains_key(k))) {
                whole.insert(at);
            }
            let all = point
                .support
                .iter()
                .zip(&point.locations)
                .chain(point.others.iter().map(|o| (&o.image, &o.location)));
            for (image, location) in all {
                if let Some(&k) = local.get(image).filter(|k| kept.contains_key(k)) {
                    owner.insert((k, *location), at);
                    *count.entry(at).or_default() += 1;
                }
            }
        }
    }
    // Each track of the run: kept (its observations in kept images are those of exactly one
    // base point, all of them, and it has none in a target) or changed.
    let mut kept_points: Vec<KeptPoint> = Vec::new();
    let mut changed: BTreeSet<u32> = BTreeSet::new();
    let mut points: Vec<Vec<BasePoint>> = vec![vec![]; base.components.len()];
    for t in &plan.input.tracks {
        let mut refs: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut other = t.stationary;
        for o in &t.obs {
            if targets.contains_key(&o.image) {
                other = true;
            } else if kept.contains_key(&o.image) {
                match owner.get(&(o.image, o.location)) {
                    Some(r) => *refs.entry(*r).or_default() += 1,
                    None => other = true,
                }
            }
        }
        let single = if refs.len() == 1 { refs.iter().next().map(|(r, n)| (*r, *n)) } else { None };
        if let Some(((c, p), _)) = single {
            let point = &base.components[c as usize].points[p as usize];
            let support = point.support.iter().filter_map(|i| local.get(i).copied()).collect();
            points[c as usize].push((t.id, point.x, support));
        }
        match single {
            Some(((c, p), n)) if !other && count.get(&(c, p)) == Some(&n) && whole.contains(&(c, p)) => {
                kept_points.push(KeptPoint {
                    component: base.components[c as usize].id.0,
                    point: p,
                    track: t.id,
                });
            }
            _ => {
                changed.insert(t.id);
            }
        }
    }

    // The components of the run: those of the view graph, each joined to every base component
    // whose kept cameras it touches (they are joined by their kept points, whatever the pairs
    // say), cut to the kept images and targets; those with a target, or with other matches or
    // parameters than the base's a changed track seen twice in them (with the same, the base
    // tried those tracks).
    let (mut sets, _) = view_graph_components(&plan.input);
    for c in 0..base.components.len() {
        let mine: BTreeSet<u32> = kept.iter().filter(|(_, b)| **b == c).map(|(k, _)| *k).collect();
        if mine.is_empty() {
            continue;
        }
        let (touching, rest): (Vec<_>, Vec<_>) = sets.into_iter().partition(|s| !s.is_disjoint(&mine));
        let mut joined: BTreeSet<u32> = mine;
        for s in touching {
            joined.extend(s);
        }
        sets = rest;
        sets.push(joined);
    }
    let run: BTreeSet<u32> = kept.keys().chain(targets.keys()).copied().collect();
    let changed_in = |set: &BTreeSet<u32>| {
        plan.input
            .tracks
            .iter()
            .filter(|t| changed.contains(&t.id))
            .any(|t| t.obs.iter().filter(|o| set.contains(&o.image)).count() >= 2)
    };
    let mut sets: Vec<BTreeSet<u32>> = sets
        .into_iter()
        .map(|s| s.intersection(&run).copied().collect::<BTreeSet<u32>>())
        .filter(|s| {
            s.iter().any(|k| targets.contains_key(k)) || (!same_inputs && s.len() >= 2 && changed_in(s))
        })
        .collect();
    sets.sort_by_key(|s| s.first().copied());
    let in_run: BTreeSet<u32> = sets.iter().flatten().copied().collect();
    let untouched: Vec<LocalId> = base
        .components
        .iter()
        .enumerate()
        .filter(|(c, _)| kept.values().any(|b| b == c))
        .filter(|(c, _)| !kept.iter().any(|(k, b)| b == c && in_run.contains(k)))
        .map(|(_, comp)| comp.id)
        .collect();
    // Nothing to orient, the same matches and parameters: the base is this run's product.
    let up_to_date = targets.is_empty() && refused.is_empty() && same_inputs;

    let published: Vec<BasePublished> = base
        .components
        .iter()
        .zip(points)
        .map(|(comp, points)| BasePublished {
            id: comp.id.0,
            reference: local.get(&comp.reference).copied().unwrap_or(u32::MAX),
            cameras: comp
                .cameras
                .iter()
                .filter_map(|c| Some((*local.get(&c.image)?, c.pose, c.principal, c.focal)))
                .filter(|(k, ..)| in_run.contains(k))
                .collect(),
            points,
        })
        .collect();
    let kept_set: BTreeSet<u32> = kept.keys().copied().filter(|k| in_run.contains(k)).collect();
    let target_set: BTreeSet<u32> = targets.keys().copied().collect();
    let held_set: BTreeSet<usize> = held.keys().copied().collect();
    plan.input.base = Some(base_in(&plan.input, &published, &kept_set, &target_set, &changed, &held_set));
    plan.groups = parallaxcraft_sfm::adjustment_groups(&plan.input, &sets);
    plan.sizes = component_sizes(&plan.input.images, tracks, &sets, &plan.params);
    plan.components = sets.iter().map(|s| s.iter().copied().collect()).collect();
    plan.not_oriented.sort();
    plan.not_oriented.dedup();
    let id_of = |k: &u32| ids[*k as usize];
    let continuation = Continuation {
        base: base.header,
        kept: kept.keys().map(id_of).collect(),
        targets: targets.iter().map(|(k, why)| (id_of(k), why.clone())).collect(),
        not_tried: not_tried.iter().map(id_of).collect(),
        kept_tracks: kept_points.len() as u64,
        changed_tracks: changed.len() as u64,
        untouched,
        base_parameters,
        up_to_date,
    };
    kept_points.sort();
    Ok((continuation, kept_points))
}

/// The continuation of a component of a run under `keep`: its kept cameras and their base
/// component, the cameras that disagree with the added images, a scoped solve that did not
/// publish. `None` for a component with no kept camera.
pub(super) fn continued_of(
    plan: &OrientPlan,
    result: &GroupResult,
    c: &ComponentResult,
) -> Result<Option<ContinuedComponent>, String> {
    let (Some(base), Some(continuation)) = (&plan.input.base, &plan.continuation) else { return Ok(None) };
    let image = |k: u32| plan.images.get(k as usize).map(|i| i.id).ok_or_else(|| format!("no image {k}"));
    let posed: BTreeSet<u32> = c.images.iter().map(|p| p.image).collect();
    let mut owners = base.components.iter().filter(|b| b.cameras.iter().any(|k| posed.contains(&k.image)));
    let (Some(owner), None) = (owners.next(), owners.next()) else {
        return Ok(None);
    };
    let mut kept_cameras: Vec<ImageId> = owner
        .cameras
        .iter()
        .filter(|k| posed.contains(&k.image))
        .map(|k| image(k.image))
        .collect::<Result<_, _>>()?;
    kept_cameras.sort();
    let disagreeing = c
        .kept_check
        .iter()
        .filter(|k| k.disagrees)
        .map(|k| Ok((image(k.image)?, k.checked, k.failing)))
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Some(ContinuedComponent {
        base_component: LocalId(owner.id),
        // The base component's own pair; [`build_continued`] follows a continued base to its.
        frame: ContentRef { payload: continuation.base, local: LocalId(owner.id) },
        kept_cameras,
        kept_points: 0,
        disagreeing,
        scoped_failure: result.scoped_failure.clone(),
    }))
}

/// The product of a continued run: the components of the outcomes, with the kept points and
/// the base's camera records under `keep`, then the untouched base components as the base has
/// them, the continuation record, and the limits of a kept base.
pub fn build_continued(
    plan: &OrientPlan,
    outcomes: &[GroupOutcome],
    base: &BaseRead,
    kept: &[KeptPoint],
    keep: bool,
) -> Result<Option<Built>, String> {
    let c = plan.continuation.as_ref().ok_or("a plan with no continuation")?;
    let (mut components, mut review) = build_parts(plan, outcomes, keep)?;
    let by_id: BTreeMap<u32, &Component> = base.components.iter().map(|b| (b.id.0, b)).collect();
    let mut kept_of: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    for k in kept {
        kept_of.entry(k.component).or_default().push((k.point, k.track));
    }
    let base_review = |id: LocalId| base.review.components.iter().find(|r| r.id == id);
    // The kept points of a component: its base's points on kept tracks, each under this run's
    // track id, while every support image is a camera of the component.
    let kept_points = |b: &Component, own: &BTreeSet<ImageId>| {
        let mut out: Vec<_> = kept_of
            .get(&b.id.0)
            .into_iter()
            .flatten()
            .filter_map(|&(p, track)| b.points.get(p as usize).map(|x| (x, track)))
            .filter(|(x, _)| x.support.iter().all(|i| own.contains(i)))
            .map(|(x, track)| parallaxcraft_artifact::orientation::TiePoint { track, ..x.clone() })
            .collect();
        out.sort_by_key(|p| p.track);
        out
    };
    for comp in &mut components {
        let Some(cc) = comp.continued.as_mut() else { continue };
        let b = by_id.get(&cc.base_component.0).ok_or("a continued component of no base component")?;
        // The frame is the base component's: a continued base names its own base's pair.
        if let Some(k) = &b.continued {
            cc.frame = k.frame;
        }
        let own: BTreeSet<ImageId> = comp.cameras.iter().map(|k| k.image).collect();
        let added = kept_points(b, &own);
        cc.kept_points = added.len() as u64;
        comp.points.extend(added);
        comp.points.sort_by_key(|p| p.track);
        if comp.points.windows(2).any(|w| w[0].track == w[1].track) {
            return Err(format!("component {}: a kept point on a changed track", comp.id.0));
        }
        let from_base = base_review(b.id);
        if let Some(r) = review.components.iter_mut().find(|r| r.id == comp.id) {
            for cam in r.cameras.iter_mut().filter(|k| cc.kept_cameras.contains(&k.image)) {
                if let Some(old) = from_base.and_then(|x| x.cameras.iter().find(|y| y.image == cam.image)) {
                    *cam = CameraReview { from_base: true, ..old.clone() };
                }
            }
            r.tie_points = comp.points.len() as u64;
        }
    }
    // The base components that nothing reached, as the base has them.
    for id in &c.untouched {
        let b = by_id.get(&id.0).ok_or("an untouched component of no base component")?;
        let own: BTreeSet<ImageId> = b.cameras.iter().map(|k| k.image).collect();
        let points = kept_points(b, &own);
        let new = LocalId(components.len() as u32);
        let group = review.groups.len() as u32;
        if let Some(r) = base_review(b.id) {
            let mut r = r.clone();
            r.id = new;
            r.group = group;
            r.tie_points = points.len() as u64;
            for cam in &mut r.cameras {
                cam.from_base = true;
            }
            review.components.push(r);
        }
        review.groups.push(GroupReview {
            components: vec![new],
            images: own.iter().copied().collect(),
            failure: None,
            solves: vec![],
            calibrations: vec![],
            tie_points: None,
        });
        components.push(Component {
            id: new,
            continued: b.continued.clone().map(|old| ContinuedComponent {
                base_component: b.id,
                kept_cameras: own.iter().copied().collect(),
                kept_points: points.len() as u64,
                ..old
            }),
            points,
            ..(*b).clone()
        });
    }
    let oriented: BTreeSet<ImageId> = components.iter().flat_map(|k| &k.cameras).map(|k| k.image).collect();
    let mut links: Vec<(ImageId, Vec<LocalId>)> = Vec::new();
    if let Some(b) = &plan.input.base {
        for (image, parts) in outcomes.iter().flat_map(|o| &o.records).flat_map(|r| &r.base_links) {
            let image = plan.images.get(*image as usize).ok_or("a link of no image")?.id;
            let parts = parts.iter().filter_map(|p| b.components.get(*p)).map(|p| LocalId(p.id)).collect();
            links.push((image, parts));
        }
    }
    links.sort();
    links.dedup();
    review.continuation = Some(ContinuationReview {
        base: c.base,
        mode: if keep { crate::info::BASE_KEEP } else { crate::info::BASE_ADJUST }.into(),
        kept: c.kept.clone(),
        targets: c.targets.clone(),
        not_tried: c.not_tried.clone(),
        kept_tracks: c.kept_tracks,
        changed_tracks: c.changed_tracks,
        links,
        no_longer_oriented: base
            .components
            .iter()
            .flat_map(|b| &b.cameras)
            .map(|k| k.image)
            .filter(|i| !oriented.contains(i))
            .collect(),
        base_parameters: c.base_parameters.clone(),
    });
    let mut extra = Vec::new();
    let on_base: Vec<String> =
        components.iter().filter(|k| k.continued.is_some()).map(|k| k.id.0.to_string()).collect();
    if !on_base.is_empty() {
        extra.push(Limit {
            code: KEPT_BASE.into(),
            detail: format!(
                "components {} converged on a kept base: the base was adjusted without the added images \
                 (base = adjust solves all images together)",
                on_base.join(", ")
            ),
        });
    }
    let disagree: Vec<String> = components
        .iter()
        .filter_map(|k| k.continued.as_ref())
        .flat_map(|k| &k.disagreeing)
        .map(|(i, checked, failing)| format!("{} ({failing} of {checked})", i.0))
        .collect();
    if !disagree.is_empty() {
        extra.push(Limit {
            code: KEPT_BASE_DISAGREES.into(),
            detail: format!(
                "kept cameras that disagree with the added images: {} (base = adjust solves them again)",
                disagree.join(", ")
            ),
        });
    }
    finish_product(plan, outcomes, components, review, extra)
}
