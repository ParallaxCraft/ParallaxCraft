//! Tier-0 cases of the depth views (M4-01, dense §5.10 "Virtual views (D19)", row "Fisheye
//! images"): the views of a physical image, the owner rule, and support counted by physical
//! image. On analytic depth (true maps of the test kit's scenes), no depth estimation.

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::{DepthEstimate, DepthMap, PhysicalCamera};
use parallaxcraft_camera::{CameraModel, Projection};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

use crate::filter::{SampleMap, filter, votes_by_image};
use crate::params::{DepthParams, DepthSize, FilterStrength};
use crate::plan::{DepthPlan, ViewPlan, plan};
use crate::testkit::{TestScene, fisheye_room, image_id, index_of};
use crate::view::{
    VIEW_ID_FACE, image_views, is_photo_view, level_model_camera, owner_view, physical_ray, view_geometry,
};

fn params() -> DepthParams {
    DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail)
}

/// The room, its plan at the full size, and the true pass A map of every view of the plan.
struct Room {
    scene: TestScene,
    plan: DepthPlan,
    truth: Vec<(ViewPlan, DepthEstimate)>,
}

/// The room of the tests, made once (its plan and true maps take seconds unoptimised).
fn room() -> Result<&'static Room, String> {
    static ROOM: std::sync::OnceLock<Result<Room, String>> = std::sync::OnceLock::new();
    ROOM.get_or_init(make_room).as_ref().map_err(Clone::clone)
}

fn make_room() -> Result<Room, String> {
    let scene = fisheye_room();
    let p = params();
    let plan = plan(&scene.scene(4), &p).map_err(|e| e.to_string())?;
    let truth = plan
        .views
        .iter()
        .map(|vp| Ok((vp.clone(), scene.truth_estimate_of(&plan, vp, &p).ok_or("no truth map")?)))
        .collect::<Result<_, String>>()?;
    Ok(Room { scene, plan, truth })
}

impl Room {
    /// The true maps of every view of image `i`, by view id.
    fn maps_of(&self, i: usize) -> Vec<&DepthEstimate> {
        self.truth.iter().filter(|(vp, _)| vp.image == image_id(i)).map(|(_, e)| e).collect()
    }

    /// The filtered map of one view, its neighbours read with all their views.
    fn filtered(&self, vp: &ViewPlan) -> Result<DepthMap, String> {
        let own = self.truth.iter().find(|(v, _)| v == vp).map(|(_, e)| e).ok_or("no map")?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| self.maps_of(index_of(n))).collect();
        let (map, _) = filter(&self.plan, vp, own, &neighbours, Vec::new(), &params());
        map.check().map_err(|e| e.to_string())?;
        Ok(map)
    }
}

/// The face of a view id (`1 + face · VIEW_ID_FACE + tile`; the forward face is 0).
fn face(view: u32) -> u32 {
    (view - 1) / VIEW_ID_FACE
}

#[derive(Clone, Copy, Debug)]
enum Case {
    /// Two virtual views of one neighbour give one vote: a reference sample that two views of a
    /// fisheye neighbour both hold is supported by that image once.
    TwoViewsOfANeighbourGiveOneVote,
    /// Where two views of one image overlap with different depths, the owner's depth is used,
    /// and none when the owner has none.
    TheOwnerGivesTheDepth,
    /// The outer views of a fisheye image get their own neighbours.
    OuterViewsGetTheirOwnNeighbours,
    /// A very wide perspective camera that does not fit one view gets virtual views; one that
    /// fits keeps the one view of the MVP.
    AVeryWidePerspectiveCameraGetsVirtualViews,
}

/// The depth tasks read the final maps of their neighbours, every view of each, through the
/// owner rule (dense §5.10 "Virtual views"; M4-01 cases; M4-ESTIMATE, M4-DEPTH and M4-JOBS add
/// theirs).
#[test]
fn depth_tasks_read_final_neighbour_maps() -> Result<(), String> {
    let room = room()?;
    let p = params();
    for case in [
        Case::TwoViewsOfANeighbourGiveOneVote,
        Case::TheOwnerGivesTheDepth,
        Case::OuterViewsGetTheirOwnNeighbours,
        Case::AVeryWidePerspectiveCameraGetsVirtualViews,
    ] {
        let fail = |why: String| format!("{case:?}: {why}");
        match case {
            Case::TwoViewsOfANeighbourGiveOneVote | Case::TheOwnerGivesTheDepth => {
                // Image 3 (a pinhole looking along +z) against the views of fisheye image 0.
                let vp = room.plan.view_of(image_id(3).image).ok_or("no plan of image 3")?;
                let j = vp
                    .neighbours
                    .iter()
                    .position(|n| *n == image_id(0))
                    .ok_or_else(|| fail("image 0 is no neighbour of image 3".into()))?;
                let reference = SampleMap::of_estimate(room.maps_of(3)[0], &p);
                let fisheye = room.maps_of(0);
                let views: Vec<_> = fisheye.iter().map(|e| e.header.view).collect();
                let sample_maps = |edit: &dyn Fn(usize, &DepthEstimate) -> SampleMap| -> Vec<Vec<SampleMap>> {
                    vp.neighbours
                        .iter()
                        .enumerate()
                        .map(|(k, _)| {
                            if k == j {
                                fisheye.iter().enumerate().map(|(v, e)| edit(v, e)).collect()
                            } else {
                                Vec::new()
                            }
                        })
                        .collect()
                };
                // The reference samples whose point two views of image 0 hold, with its owner.
                let overlap: Vec<(usize, usize)> = (0..reference.valid.len())
                    .filter(|i| reference.valid[*i])
                    .filter_map(|i| {
                        let x = reference.view.pose.camera_to_scene(&reference.points[i]);
                        let holding = views
                            .iter()
                            .filter(|v| {
                                v.project(&v.pose.scene_to_camera(&x)).is_some_and(|(u, w)| v.in_raster(u, w))
                            })
                            .count();
                        (holding >= 2).then(|| owner_view(&views, &x).map(|o| (i, o.0))).flatten()
                    })
                    .collect();
                if overlap.len() < 20 {
                    return Err(fail(format!(
                        "{} reference samples in an overlap of two views",
                        overlap.len()
                    )));
                }
                let truth = sample_maps(&|_, e| SampleMap::of_estimate(e, &p));
                let votes = votes_by_image(&reference, &truth, &p);
                let supported = overlap.iter().filter(|(i, _)| votes[*i].support & (1 << j) != 0).count();
                if let Case::TwoViewsOfANeighbourGiveOneVote = case {
                    // One bit per physical image: supported once, and the filter's confidence
                    // counts physical images only.
                    if supported * 10 < overlap.len() * 9 {
                        return Err(fail(format!(
                            "{supported} of {} overlap samples supported",
                            overlap.len()
                        )));
                    }
                    let estimate = room.maps_of(3)[0];
                    let neighbours: Vec<Vec<&DepthEstimate>> =
                        vp.neighbours.iter().map(|n| room.maps_of(index_of(n))).collect();
                    let (map, _) = filter(&room.plan, vp, estimate, &neighbours, Vec::new(), &p);
                    let most = map.levels[0].confidence.iter().copied().max().unwrap_or(0);
                    if usize::from(most) > 1 + vp.neighbours.len() {
                        return Err(fail(format!(
                            "confidence {most} past 1 + {} images",
                            vp.neighbours.len()
                        )));
                    }
                    continue;
                }
                // One owner view: its depth made wrong (25 % farther), every other view true.
                // The samples it owns are not supported by image 0, though another view of it
                // agrees there.
                let mut count = vec![0usize; views.len()];
                overlap.iter().for_each(|(_, o)| count[*o] += 1);
                let owner = (0..views.len()).max_by_key(|o| count[*o]).unwrap_or(0);
                let owned: Vec<usize> =
                    overlap.iter().filter(|(_, o)| *o == owner).map(|(i, _)| *i).collect();
                let wrong = |gone: bool| {
                    sample_maps(&|v, e| {
                        let mut depth = e.depth.clone();
                        let mut valid = e.valid.clone();
                        if v == owner {
                            depth.iter_mut().for_each(|z| *z *= 1.25);
                            if gone {
                                valid.iter_mut().for_each(|b| *b = false);
                            }
                        }
                        SampleMap::new(e.header.view, &depth, &e.normal, &valid, &p)
                    })
                };
                let votes = votes_by_image(&reference, &wrong(false), &p);
                let still = owned.iter().filter(|i| votes[**i].support & (1 << j) != 0).count();
                let against = owned.iter().filter(|i| votes[**i].contradiction & (1 << j) != 0).count();
                if owned.len() < 10 || still > owned.len() / 20 || against * 2 < owned.len() {
                    return Err(fail(format!(
                        "wrong owner depth: {still} supported, {against} contradicted of {}",
                        owned.len()
                    )));
                }
                // The owner with no depth there: no evidence at all from image 0.
                let votes = votes_by_image(&reference, &wrong(true), &p);
                if let Some(i) =
                    owned.iter().find(|i| (votes[**i].support | votes[**i].contradiction) & (1 << j) != 0)
                {
                    return Err(fail(format!("sample {i} has evidence from a view that does not own it")));
                }
            }
            Case::OuterViewsGetTheirOwnNeighbours => {
                let views: Vec<&ViewPlan> = room.plan.views_of(image_id(0).image).collect();
                // The neighbours of the views (all tiles) of a face: 1 right (+x), 2 left (−x).
                let of_face = |f: u32| -> Vec<_> {
                    views
                        .iter()
                        .filter(|v| !is_photo_view(&v.view) && face(v.view.view) == f)
                        .flat_map(|v| v.neighbours.iter().map(|n| n.image))
                        .collect()
                };
                // Image 2 looks along +x: a neighbour of the right views, never of the left ones.
                let (right, left) = (of_face(1), of_face(2));
                if !right.contains(&image_id(2).image) || left.contains(&image_id(2).image) || left.is_empty()
                {
                    return Err(fail(format!(
                        "right view neighbours {right:?}, left view neighbours {left:?}"
                    )));
                }
                if views.iter().any(|v| v.neighbours.is_empty()) {
                    return Err(fail("a view of the fisheye has no neighbour".into()));
                }
            }
            Case::AVeryWidePerspectiveCameraGetsVirtualViews => {
                let pose = room.scene.cameras[3].pose;
                let frame = |f: f64| PhysicalCamera {
                    model: CameraModelKind::Frame,
                    terms: FrameTerms::pinhole(f),
                    width: 200,
                    height: 150,
                };
                // f = 70: the corners are 61° from the axis, past the one-view bound of 60°.
                let wide = image_views(&frame(70.0), pose, 0).map_err(|e| e.to_string())?;
                let coverage = wide.coverage.ok_or_else(|| fail("no coverage".into()))?;
                let base = coverage.samples - coverage.lost_to_support;
                if wide.views.len() < 2 || wide.views.iter().any(is_photo_view) || coverage.covered < base {
                    return Err(fail(format!("{} views, coverage {coverage:?}", wide.views.len())));
                }
                // f = 160: 38° at the corners, one view, the MVP's.
                let normal = image_views(&frame(160.0), pose, 0).map_err(|e| e.to_string())?;
                let one = view_geometry(&frame(160.0), pose, 0).map_err(|e| e.to_string())?;
                if normal.views != vec![one] || normal.coverage.is_some() {
                    return Err(fail(format!("{} views", normal.views.len())));
                }
            }
        }
    }
    Ok(())
}

/// The filter with the neighbour images read one at a time (the smaller variant, pxc-mg9v) gives
/// the map of the filter with all of them in memory where the reference image and its neighbours
/// have several views: the owner rule of both and the order of an image's views hold.
#[test]
fn the_filter_by_image_gives_the_whole_map_on_virtual_views() -> Result<(), String> {
    let room = room()?;
    let p = params();
    let vote = p.vote.ok_or("no sum vote")?;
    let mut several = 0;
    for vp in room.plan.views_of(image_id(0).image) {
        let own = room.truth.iter().find(|(v, _)| v == vp).map(|(_, e)| e).ok_or("no map")?;
        let images: Vec<Vec<DepthEstimate>> =
            vp.neighbours.iter().map(|n| room.maps_of(index_of(n)).into_iter().cloned().collect()).collect();
        several += images.iter().filter(|maps| maps.len() > 1).count();
        let read = |j: usize| -> Result<Vec<DepthEstimate>, String> { Ok(images[j].clone()) };
        let (map, _) =
            crate::vote::filter_by_image(&room.plan, vp, own, images.len(), &read, Vec::new(), &vote, &p)?;
        if map != room.filtered(vp)? {
            return Err(format!("view {} of image 0 differs", vp.view.view));
        }
    }
    assert!(several > 0, "no neighbour with several views");
    Ok(())
}

/// The fisheye full-field case (plans/plan.md §8.10 "Fisheye cases"; evaluation §8.3): the
/// virtual views of a fisheye with observations at and past 90° cover its whole valid region;
/// C5 keeps depth in the outer field (the rays behind the image plane), and each place of the
/// physical image has its depth from one view only, so overlapping views add no sample. This
/// catches a central crop and double counting.
#[test]
fn fisheye_full_field_is_covered_once() -> Result<(), String> {
    let room = room()?;
    let views: Vec<&ViewPlan> = room.plan.views_of(image_id(0).image).collect();
    let coverage = views[0].coverage.ok_or("the fisheye has no coverage")?;
    if views.len() < 5
        || coverage.covered + coverage.lost_to_support < coverage.samples - coverage.outside_region
    {
        return Err(format!("{} views, coverage {coverage:?}", views.len()));
    }
    let maps: Vec<DepthMap> = views.iter().map(|vp| room.filtered(vp)).collect::<Result<_, _>>()?;
    let depth_views: Vec<_> = maps.iter().map(|m| m.header.view).collect();
    // Every kept sample is its view's own place.
    for (k, m) in maps.iter().enumerate() {
        let l = &m.levels[0];
        for i in (0..l.valid.len()).filter(|i| l.valid[*i]) {
            let (u, v) = ((i % l.width as usize) as f64, (i / l.width as usize) as f64);
            let x = m.header.view.pose.camera_to_scene(&m.header.view.point(u, v, f64::from(l.depth[i])));
            if owner_view(&depth_views, &x).map(|o| o.0) != Some(k) {
                return Err(format!("view {k} keeps sample {i}, which another view owns"));
            }
        }
    }
    // The places of the physical grid in the outer field (95° to 112° from the axis) that see
    // a surface: their owner view keeps a depth at the nearest pixel.
    let cam = level_model_camera(&views[0].camera, 0).map_err(|e| e.to_string())?;
    let pose = room.scene.cameras[0].pose;
    let (mut outer, mut kept) = (0, 0);
    for y in 0..96 {
        for x in 0..96 {
            let Ok(ray) = cam.back_project(&nalgebra::Vector2::new(f64::from(x), f64::from(y))) else {
                continue;
            };
            let theta = ray.direction.z.acos().to_degrees();
            if !(95.0..112.0).contains(&theta) {
                continue;
            }
            let d = pose.rotation.inverse() * ray.direction.into_inner();
            let Some((owner, p)) = owner_view(&depth_views, &(pose.centre() + d)) else { continue };
            outer += 1;
            let view = &depth_views[owner];
            let Some((u, v)) = view.project(&p) else { continue };
            let l = &maps[owner].levels[0];
            let i = (v.round() as usize).min(l.height as usize - 1) * l.width as usize
                + (u.round() as usize).min(l.width as usize - 1);
            kept += usize::from(l.valid[i]);
        }
    }
    if outer < 300 || kept * 10 < outer * 8 {
        return Err(format!("{kept} of {outer} outer-field places have depth"));
    }
    Ok(())
}

/// The depth boundary of `conventions_survive_every_boundary` for a virtual view: a stored depth
/// is the z of the view frame, not the distance along the ray, and it is positive where the
/// physical camera's z is not.
#[test]
fn conventions_survive_every_boundary_of_a_virtual_view() -> Result<(), String> {
    let scene = fisheye_room();
    let cam = &scene.cameras[0];
    let views = image_views(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?.views;
    // A point 100° from the axis towards +x, 3 away: behind the physical image plane.
    let theta = 100f64.to_radians();
    let x =
        cam.pose.centre() + cam.pose.rotation.inverse() * Vector3::new(theta.sin(), 0.0, theta.cos()) * 3.0;
    let (k, p) = owner_view(&views, &x).ok_or("no view holds the point")?;
    let view = &views[k];
    assert!(cam.pose.scene_to_camera(&x).z < 0.0 && p.z > 0.0);
    let (u, v) = view.project(&p).ok_or("no projection")?;
    // Stored depth = view z; the point comes back through the view, not the ray distance.
    assert!((view.pose.camera_to_scene(&view.point(u, v, p.z)) - x).norm() < 1e-9);
    assert!((p.z - p.norm()).abs() > 1e-3, "z {} is the ray distance", p.z);
    // The view pixel's ray, turned into the physical frame, is the physical ray of the point,
    // and the full fisheye model projects it into the photo.
    let ray = physical_ray(view, u, v).normalize();
    let truth = cam.pose.scene_to_camera(&x).normalize();
    assert!((ray - truth).norm() < 1e-9);
    let lens = level_model_camera(&cam.physical(), 0).map_err(|e| e.to_string())?;
    assert!(matches!(lens.project(&ray), Projection::InRaster(_)));
    Ok(())
}

/// The footprint summaries of a fisheye's views together count each pixel of its photo once, with
/// the footprint of a photo pixel (pxc-irnb: they counted view pixels, up to 2.8 times the
/// photo's). On the true maps, each view keeping what it owns, against the photo's own pixels.
#[test]
fn the_footprints_of_the_views_are_those_of_the_photo() -> Result<(), String> {
    let room = room()?;
    let (volume, level) = (&room.plan.volume, room.plan.size_level);
    let views: Vec<_> = room.plan.views_of(image_id(0).image).map(|v| v.view).collect();
    let camera = room.scene.cameras[0].physical();
    let lens = level_model_camera(&camera, level).map_err(|e| e.to_string())?;
    let (mut samples, mut medians) = (0u64, Vec::new());
    for (k, est) in room.maps_of(0).into_iter().enumerate() {
        let view = est.header.view;
        let (w, h) = (view.width, view.height);
        let keep: Vec<bool> = (0..est.valid.len())
            .map(|i| {
                let (u, v) = ((i % w as usize) as f64, (i / w as usize) as f64);
                let x = view.pose.camera_to_scene(&view.point(u, v, f64::from(est.depth[i])));
                est.valid[i] && owner_view(&views, &x).map(|o| o.0) == Some(k)
            })
            .collect();
        let kept = crate::filter::kept_level(w, h, &est.depth, &est.normal, &keep, &vec![2; keep.len()]);
        let (_, bins) = crate::filter::footprint_summary(volume, &kept, &view, &camera, level, &params());
        samples += bins.iter().map(|b| b.samples).sum::<u64>();
        medians.extend(bins.iter().map(|b| (b.median, b.samples)));
    }
    // The photo's pixels that see the room in the work volume, and the footprint of each from the
    // surface points of the pixels beside it.
    let pose = crate::view::physical_pose(&views[0]);
    let surface = |x: f64, y: f64| -> Option<Vector3<f64>> {
        let ray = lens.back_project(&nalgebra::Vector2::new(x, y)).ok()?.direction.into_inner();
        let (k, _) = owner_view(&views, &pose.camera_to_scene(&ray))?;
        let (u, v) = views[k].project(&(crate::view::from_physical(&views[k]) * ray))?;
        let (z, _) = room.scene.surface(&views[k], u, v)?;
        Some(views[k].pose.camera_to_scene(&views[k].point(u, v, z)))
    };
    let (w, h) = lens.size();
    let mut truth = Vec::new();
    for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (f64::from(x), f64::from(y)))) {
        let (Some(a), Some(b), Some(c)) = (surface(x, y), surface(x + 0.1, y), surface(x, y + 0.1)) else {
            continue;
        };
        truth.push((b - a).cross(&(c - a)).norm().sqrt() * 10.0);
    }
    let share = samples as f64 / truth.len() as f64;
    assert!((share - 1.0).abs() < 0.05, "{samples} samples of {} photo pixels", truth.len());
    truth.sort_by(f64::total_cmp);
    medians.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = samples / 2;
    let mut below = 0;
    let median = medians.iter().find(|m| {
        below += m.1;
        below > half
    });
    let (median, true_median) = (median.map_or(0.0, |m| m.0), truth[truth.len() / 2]);
    assert!((median / true_median - 1.0).abs() < 0.1, "footprint {median}, the photo's {true_median}");
    Ok(())
}

/// The view a neighbour with virtual views is matched through holds the patches of the surfaces
/// that its photo sees: its border takes no sample from them (pxc-irnb: on the room 7 % of the
/// samples, in the pairs that face each other up to 80 %, were outside a view cut at 80°).
#[test]
fn a_wide_neighbour_is_read_through_a_view_that_holds_the_patches_it_sees() -> Result<(), String> {
    use crate::view::{neighbour_pixel, neighbour_view, physical_pose};
    let room = room()?;
    let level = room.plan.size_level;
    let (mut seen, mut lost) = (0u64, 0u64);
    for (vp, est) in &room.truth {
        for n in &vp.neighbours {
            let first = room.plan.view_of(n.image).ok_or("no plan")?;
            if is_photo_view(&first.view) {
                continue;
            }
            let pose = physical_pose(&first.view);
            let cam = level_model_camera(&first.camera, level).map_err(|e| e.to_string())?;
            let view =
                neighbour_view(&vp.view, vp.proposal, &room.plan.volume, &first.camera, pose, level, true)
                    .map_err(|e| e.to_string())?;
            let w = est.header.view.width as usize;
            for i in (0..est.valid.len()).step_by(7).filter(|i| est.valid[*i]) {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let normal = Vector3::from(parallaxcraft_artifact::depth::decode_normal(est.normal[i]));
                let x0 = vp.view.ray(x, y) * f64::from(est.depth[i]);
                // The corners of the patch on its plane.
                for (dx, dy) in [(-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0), (2.0, 2.0)] {
                    let ray = vp.view.ray(x + dx, y + dy);
                    let t = normal.dot(&x0) / normal.dot(&ray);
                    let s = vp.view.pose.camera_to_scene(&(ray * t));
                    let in_photo = matches!(cam.project(&pose.scene_to_camera(&s)), Projection::InRaster(_));
                    if !(t.is_finite() && t > 0.0 && in_photo) {
                        continue;
                    }
                    seen += 1;
                    let held = neighbour_pixel(&view, &view.pose.scene_to_camera(&s))
                        .is_some_and(|(a, b)| view.in_raster(a, b));
                    lost += u64::from(!held);
                }
            }
        }
    }
    assert!(seen > 50_000, "{seen} samples");
    assert!(lost * 1000 < seen, "{lost} of {seen} samples outside the view");
    Ok(())
}
