//! The stage plan of the depth stage (dense §5.10 rows "Neighbour views" and "Depth range";
//! "Admissible depth"): per reference image its view, its frozen neighbour list, and its
//! proposal interval. The plan is computed once, from the bound orientation and work volume, and
//! never changes while its tasks run: an absent neighbour is never replaced.

use std::collections::BTreeMap;

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{DepthView, PhysicalCamera, PhysicalImage, VolumeBox};
use parallaxcraft_types::{ContentRef, ImageId, Pose};
use serde::{Deserialize, Serialize};

use crate::params::DepthParams;
use crate::view::{Coverage, image_views, owner_view};

/// An oriented camera of the component.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCamera {
    pub image: PhysicalImage,
    pub camera: PhysicalCamera,
    /// The internal frame to the camera.
    pub pose: Pose,
}

/// An accepted sparse point with the cameras (indices into [`Scene::cameras`]) that observe it.
#[derive(Clone, Debug, PartialEq)]
pub struct ScenePoint {
    pub xyz: [f64; 3],
    pub cameras: Vec<u32>,
}

/// What the depth stage reads of one component: its frame, its work volume, its oriented
/// cameras, and its accepted sparse points (none for imported poses with no tracks).
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub frame: ContentRef,
    pub volume: VolumeBox,
    pub cameras: Vec<SceneCamera>,
    pub points: Vec<ScenePoint>,
}

/// The plan of one reference image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewPlan {
    pub image: PhysicalImage,
    pub camera: PhysicalCamera,
    /// The view at the chosen size.
    pub view: DepthView,
    /// The planned neighbours, most shared tie points first, equal counts in the stable
    /// physical-image order (frozen).
    pub neighbours: Vec<PhysicalImage>,
    /// How each neighbour was chosen: `tie_points` or `overlap`.
    pub chosen_by: Vec<String>,
    /// The proposal interval (z in the view), none when no sparse point helps.
    pub proposal: Option<[f64; 2]>,
    /// `own_points`, `neighbour_points`, or `none`.
    pub proposal_source: String,
    /// The coverage of the image's valid region by its virtual views (on each of its views);
    /// none for the one view of a photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<Coverage>,
}

/// The frozen stage plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthPlan {
    pub frame: ContentRef,
    pub volume: VolumeBox,
    pub size_level: u32,
    pub views: Vec<ViewPlan>,
}

impl DepthPlan {
    /// The plan of the first view of an image (its one view, for a photo that fits one).
    pub fn view_of(&self, image: ImageId) -> Option<&ViewPlan> {
        self.views.iter().find(|v| v.image.image == image)
    }

    /// The plans of the views of an image, by view id.
    pub fn views_of(&self, image: ImageId) -> impl Iterator<Item = &ViewPlan> {
        self.views.iter().filter(move |v| v.image.image == image)
    }

    /// The plan of one view of an image.
    pub fn view_plan(&self, image: ImageId, view: u32) -> Option<&ViewPlan> {
        self.views.iter().find(|v| v.image.image == image && v.view.view == view)
    }

    /// The physical images of the plan in the stable order, each once.
    pub fn images(&self) -> Vec<PhysicalImage> {
        let mut out: Vec<PhysicalImage> = self.views.iter().map(|v| v.image).collect();
        out.dedup();
        out
    }
}

/// A plan that cannot be made: the stage refuses, with the reason.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum PlanError {
    #[error("the component has no work volume: {0}")]
    NoWorkVolume(String),
    #[error("the camera of image {image} cannot be used: {reason}")]
    Camera { image: ImageId, reason: String },
    #[error("the component has no oriented camera")]
    NoCamera,
    #[error("the parameters cannot be used: {0}")]
    Params(String),
}

/// The admissible depth interval of a view ray: where the ray is inside the work volume, as
/// z in the view. `d` is the ray direction in the view frame scaled to z = 1. The near end is 0
/// when the camera is inside the volume. None when the ray does not meet the volume.
pub fn admissible(
    view: &DepthView,
    rotation: &UnitQuaternion<f64>,
    b: &VolumeBox,
    d: &Vector3<f64>,
) -> Option<(f64, f64)> {
    let origin = rotation * view.centre();
    let dir = rotation * (view.pose.rotation.inverse() * d);
    let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
    for a in 0..3 {
        if dir[a].abs() < 1e-300 {
            if origin[a] < b.min[a] || origin[a] > b.max[a] {
                return None;
            }
            continue;
        }
        let (ta, tb) = ((b.min[a] - origin[a]) / dir[a], (b.max[a] - origin[a]) / dir[a]);
        let (lo, hi) = if ta < tb { (ta, tb) } else { (tb, ta) };
        t0 = t0.max(lo);
        t1 = t1.min(hi);
    }
    (t1 > t0 && t1.is_finite()).then_some((t0, t1))
}

/// The work volume as the box of the depth schema: `rotation` (w, x, y, z) turns the internal
/// frame into the box axes (the `Qᵀ` of the model frame), `centre` is the box centre in the
/// internal frame, `half` the half extents along the box axes.
pub fn volume_box(rotation: [f64; 4], centre: [f64; 3], half: [f64; 3]) -> VolumeBox {
    let q =
        UnitQuaternion::new_normalize(Quaternion::new(rotation[0], rotation[1], rotation[2], rotation[3]));
    let c = q * Vector3::from(centre);
    VolumeBox {
        rotation,
        min: [c.x - half[0], c.y - half[1], c.z - half[2]],
        max: [c.x + half[0], c.y + half[1], c.z + half[2]],
    }
}

/// The acute angle, radians, between the ray lines from two centres to a point.
pub fn triangulation_angle(x: &Vector3<f64>, a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    let (u, v) = (x - a, x - b);
    let (nu, nv) = (u.norm(), v.norm());
    if nu <= 0.0 || nv <= 0.0 {
        return 0.0;
    }
    (u.dot(&v).abs() / (nu * nv)).clamp(0.0, 1.0).acos()
}

/// The conditioning weight of a shared point: grows with its triangulation angle up to 5°,
/// then stays 1; times the scale agreement of the two distances (Goesele et al. 2007).
fn point_weight(angle: f64, ra: f64, rb: f64) -> f64 {
    let w = (angle.to_degrees() / 5.0).min(1.0);
    let scale = if ra > 0.0 && rb > 0.0 { (ra / rb).min(rb / ra) } else { 0.0 };
    w * w * scale
}

fn band_of(bands: &[f64; 7], angle_deg: f64) -> usize {
    (0..6).find(|b| angle_deg < bands[b + 1]).unwrap_or(5)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

struct Candidate {
    index: usize,
    score: f64,
    band: usize,
}

/// Chooses up to `k` candidates, taking the best remaining one from each angle band in turn
/// (an equal share of the six bands, DP-008), then fills from the best of any band.
fn spread_over_bands(mut cands: Vec<Candidate>, k: usize) -> Vec<usize> {
    cands.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
    let mut chosen = Vec::new();
    let mut taken = vec![false; cands.len()];
    loop {
        let mut any = false;
        for band in 0..6 {
            if chosen.len() >= k {
                return chosen;
            }
            if let Some(i) = (0..cands.len()).find(|i| !taken[*i] && cands[*i].band == band) {
                taken[i] = true;
                chosen.push(cands[i].index);
                any = true;
            }
        }
        if !any {
            return chosen;
        }
    }
}

/// The plan of every oriented camera of the scene.
pub fn plan(scene: &Scene, params: &DepthParams) -> Result<DepthPlan, PlanError> {
    params.check().map_err(PlanError::Params)?;
    let rotation = scene.volume.rotation().map_err(PlanError::NoWorkVolume)?;
    if scene.cameras.is_empty() {
        return Err(PlanError::NoCamera);
    }
    let level = params.size.level();
    // The views of each camera: one for a photo that fits one perspective view, else its
    // virtual views (dense §5.10 "Virtual views (D19)").
    // In parallel: a fisheye's views take seconds (pxc-hta5: 4 s for a 3 Mpx one).
    let made: Vec<_> = {
        use rayon::prelude::*;
        scene
            .cameras
            .par_iter()
            .map(|c| {
                image_views(&c.camera, c.pose, level)
                    .map_err(|e| PlanError::Camera { image: c.image.image, reason: e.to_string() })
            })
            .collect::<Result<_, _>>()?
    };
    let (views, coverage): (Vec<Vec<DepthView>>, Vec<_>) =
        made.into_iter().map(|m| (m.views, m.coverage)).unzip();
    let centres: Vec<Vector3<f64>> = scene.cameras.iter().map(|c| c.pose.centre()).collect();
    // Shared points per camera pair, with the points of each camera.
    let mut seen_by: Vec<Vec<usize>> = vec![Vec::new(); scene.cameras.len()];
    for (p, point) in scene.points.iter().enumerate() {
        for c in &point.cameras {
            if let Some(list) = seen_by.get_mut(*c as usize) {
                list.push(p);
            }
        }
    }
    // The owner view of each point of a camera with virtual views (the view index; none when no
    // view holds it), once per camera.
    let owners: Vec<Vec<Option<usize>>> = (0..scene.cameras.len())
        .map(|i| {
            if views[i].len() == 1 {
                return Vec::new();
            }
            seen_by[i]
                .iter()
                .map(|p| owner_view(&views[i], &Vector3::from(scene.points[*p].xyz)).map(|o| o.0))
                .collect()
        })
        .collect();
    let mut plans = Vec::with_capacity(scene.cameras.len());
    for ((i, cam), (k, view)) in scene
        .cameras
        .iter()
        .enumerate()
        .flat_map(|(i, c)| views[i].iter().enumerate().map(move |kv| ((i, c), kv)))
    {
        // The points of the reference view: those of its camera whose ray it owns (all of
        // them for the one view of a photo).
        let own: Vec<usize> = if views[i].len() == 1 {
            seen_by[i].clone()
        } else {
            seen_by[i].iter().zip(&owners[i]).filter(|(_, o)| **o == Some(k)).map(|(p, _)| *p).collect()
        };
        let mut shared: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for p in &own {
            for c in &scene.points[*p].cameras {
                let c = *c as usize;
                if c != i && c < scene.cameras.len() {
                    shared.entry(c).or_default().push(*p);
                }
            }
        }
        let best = shared.values().map(Vec::len).max().unwrap_or(0);
        let mut cands = Vec::new();
        for (j, points) in &shared {
            if scene.cameras[*j].image.image == cam.image.image
                || points.len() < params.min_shared_points
                || (points.len() as f64) < params.min_shared_share * best as f64
            {
                continue;
            }
            let mut angles = Vec::with_capacity(points.len());
            let mut score = 0.0;
            for p in points {
                let x = Vector3::from(scene.points[*p].xyz);
                let a = triangulation_angle(&x, &centres[i], &centres[*j]);
                score += point_weight(a, (x - centres[i]).norm(), (x - centres[*j]).norm());
                angles.push(a.to_degrees());
            }
            let band = band_of(&params.angle_bands_deg, median(&mut angles));
            cands.push(Candidate { index: *j, score, band });
        }
        let k = params.neighbours_tried;
        let mut chosen: Vec<(usize, &'static str)> =
            spread_over_bands(cands, k).into_iter().map(|j| (j, "tie_points")).collect();
        // The overlap fill-in, only for a view with fewer tie-point neighbours than
        // `overlap_fill_below` (pxc-nihn: on phone-28 the cameras it adds to a weakly overlapped
        // view give false inliers on blurred patches, which outvote its one true neighbour).
        if chosen.len() < k && chosen.len() < params.overlap_fill_below {
            for j in overlap_ranking(view, &views, &centres, i, &rotation, &scene.volume, params) {
                if chosen.len() >= k {
                    break;
                }
                if !chosen.iter().any(|(c, _)| *c == j) && scene.cameras[j].image.image != cam.image.image {
                    chosen.push((j, "overlap"));
                }
            }
        }
        chosen.sort_by_key(|(j, _)| scene.cameras[*j].image);
        chosen.dedup_by_key(|(j, _)| scene.cameras[*j].image.image);
        // Most shared tie points first (the propagation always evaluates the first three of
        // the list, pxc-07qz), equal counts in the physical-image order.
        chosen.sort_by_key(|(j, _)| std::cmp::Reverse(shared.get(j).map_or(0, Vec::len)));
        let (proposal, source) = proposal_interval(scene, view, i, &own, &chosen, params);
        plans.push(ViewPlan {
            image: cam.image,
            camera: cam.camera,
            view: *view,
            neighbours: chosen.iter().map(|(j, _)| scene.cameras[*j].image).collect(),
            chosen_by: chosen.iter().map(|(_, by)| (*by).to_string()).collect(),
            proposal,
            proposal_source: source.into(),
            coverage: coverage[i],
        });
    }
    plans.sort_by_key(|p| (p.image, p.view.view));
    Ok(DepthPlan { frame: scene.frame, volume: scene.volume, size_level: level, views: plans })
}

/// Cameras that see the reference view inside the work volume, best first: the share of a
/// grid of points on the admissible part of reference rays that each camera sees, times the
/// conditioning weight of the median triangulation angle.
fn overlap_ranking(
    v: &DepthView,
    views: &[Vec<DepthView>],
    centres: &[Vector3<f64>],
    i: usize,
    rotation: &UnitQuaternion<f64>,
    volume: &VolumeBox,
    params: &DepthParams,
) -> Vec<usize> {
    let (cols, rows, depths) = params.overlap_grid;
    let mut points = Vec::new();
    for gy in 0..rows {
        for gx in 0..cols {
            let u = (f64::from(gx) + 0.5) / f64::from(cols) * f64::from(v.width) - 0.5;
            let w = (f64::from(gy) + 0.5) / f64::from(rows) * f64::from(v.height) - 0.5;
            let d = v.ray(u, w);
            let Some((z0, z1)) = admissible(v, rotation, volume, &d) else { continue };
            let near = z0.max(z1 / 100.0);
            for k in 0..depths {
                // Even in inverse depth from the near to the far end.
                let s = (f64::from(k) + 0.5) / f64::from(depths);
                let z = 1.0 / (1.0 / near + s * (1.0 / z1 - 1.0 / near));
                let x_view = d * z;
                points.push(v.pose.camera_to_scene(&x_view));
            }
        }
    }
    if points.is_empty() {
        return Vec::new();
    }
    let mut ranked: Vec<(f64, usize)> = Vec::new();
    for (j, vjs) in views.iter().enumerate() {
        if j == i {
            continue;
        }
        let mut angles = Vec::new();
        for x in &points {
            // Seen when one of the camera's views holds the point.
            if vjs
                .iter()
                .any(|vj| vj.project(&vj.pose.scene_to_camera(x)).is_some_and(|(u, w)| vj.in_raster(u, w)))
            {
                angles.push(triangulation_angle(x, &centres[i], &centres[j]));
            }
        }
        let share = angles.len() as f64 / points.len() as f64;
        if share < params.min_overlap {
            continue;
        }
        let w = (median(&mut angles).to_degrees() / 5.0).min(1.0);
        ranked.push((share * w * w, j));
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.into_iter().filter(|(s, _)| *s > 0.0).map(|(_, j)| j).collect()
}

/// The plan of a continued orientation under C3 `base` = `keep` (dense §5.10 row "Neighbour
/// views", plans/fv/platform.md §5.16 "New images added"): `fresh` is the plan of its scene,
/// `base` the plan that its base orientation gives the same component in the same frame, work
/// volume and settings. An image is kept when its views are the same in both plans (its pose,
/// camera and size bit for bit). A view keeps its base plan (neighbours and proposal interval)
/// when its image is kept and so is every neighbour of it in both plans: no added or changed
/// camera enters its neighbours. The continued run triangulates base-only tracks again and adds
/// points, so the shared counts and sparse depths of such a view move a little; its depth inputs
/// stay those of its base, and its maps are cache hits (pxc-gdkq). Gives the number of views on
/// their base plan.
pub fn keep_base(fresh: &mut DepthPlan, base: &DepthPlan) -> u64 {
    fn views(plan: &DepthPlan) -> BTreeMap<ImageId, Vec<(&PhysicalImage, &PhysicalCamera, &DepthView)>> {
        let mut out: BTreeMap<ImageId, Vec<_>> = BTreeMap::new();
        for v in &plan.views {
            out.entry(v.image.image).or_default().push((&v.image, &v.camera, &v.view));
        }
        out
    }
    let before = views(base);
    let kept: std::collections::BTreeSet<ImageId> =
        views(fresh).into_iter().filter(|(i, v)| before.get(i) == Some(v)).map(|(i, _)| i).collect();
    let reached = |list: &[PhysicalImage]| list.iter().any(|n| !kept.contains(&n.image));
    let mut on_base = 0;
    for v in &mut fresh.views {
        let Some(b) = base.view_plan(v.image.image, v.view.view) else { continue };
        if kept.contains(&v.image.image) && !reached(&v.neighbours) && !reached(&b.neighbours) {
            *v = b.clone();
            on_base += 1;
        }
    }
    on_base
}

/// The proposal interval of a view: robust quantiles of the depths of the sparse points it
/// sees, widened by the margin; with too few, the points of its neighbours projected into it.
fn proposal_interval(
    scene: &Scene,
    view: &DepthView,
    i: usize,
    own: &[usize],
    neighbours: &[(usize, &str)],
    params: &DepthParams,
) -> (Option<[f64; 2]>, &'static str) {
    let depth_of = |p: usize| -> Option<f64> {
        let x = view.pose.scene_to_camera(&Vector3::from(scene.points[p].xyz));
        (x.z > 0.0 && x.z.is_finite()).then_some(x.z)
    };
    let mut zs: Vec<f64> = own.iter().filter_map(|p| depth_of(*p)).collect();
    let mut source = "own_points";
    if zs.len() < params.min_proposal_points {
        source = "neighbour_points";
        zs = scene
            .points
            .iter()
            .enumerate()
            .filter(|(_, pt)| {
                pt.cameras
                    .iter()
                    .any(|c| *c as usize != i && neighbours.iter().any(|(j, _)| *j == *c as usize))
            })
            .filter_map(|(p, _)| {
                let x = view.pose.scene_to_camera(&Vector3::from(scene.points[p].xyz));
                let (u, w) = view.project(&x)?;
                view.in_raster(u, w).then_some(x.z)
            })
            .collect();
    }
    if zs.is_empty() {
        return (None, "none");
    }
    zs.sort_by(f64::total_cmp);
    let q = |s: f64| zs[((s * (zs.len() - 1) as f64).round() as usize).min(zs.len() - 1)];
    let (lo, hi) = (q(params.proposal_quantiles.0), q(params.proposal_quantiles.1));
    let margin = ((hi - lo) * params.margin_span_share).max(hi * params.margin_far_share);
    let near = (lo - params.margin_below_factor * margin).max(0.0);
    (Some([near, hi + margin]), source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::testkit::plane_scene;

    /// The overlap fill-in runs only for a view with fewer tie-point neighbours than
    /// `overlap_fill_below`: by default a view with none gets cameras by overlap and the others
    /// keep their tie-point lists (pxc-nihn); at k every list is filled, the first rule.
    #[test]
    fn overlap_fill_in_only_below_its_threshold() -> Result<(), String> {
        let mut scene = plane_scene(4, 0.2, 4.0, 0.0, (160, 120), 160.0).scene(4);
        // Camera 0 shares no tie point.
        for p in &mut scene.points {
            p.cameras.retain(|c| *c != 0);
        }
        scene.points.retain(|p| p.cameras.len() >= 2);
        let p = DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail);
        let by = |plan: &DepthPlan, i: usize| plan.views[i].chosen_by.clone();
        let default = plan(&scene, &p).map_err(|e| e.to_string())?;
        assert!(!by(&default, 0).is_empty() && by(&default, 0).iter().all(|b| b == "overlap"));
        for i in 1..4 {
            assert_eq!(by(&default, i), vec!["tie_points"; 2], "view {i}");
        }
        let filled = plan(&scene, &DepthParams { overlap_fill_below: p.neighbours_tried, ..p })
            .map_err(|e| e.to_string())?;
        assert!(by(&filled, 1).iter().any(|b| b == "overlap"));
        Ok(())
    }
}
