//! Tier-0 tests of the point fusion on analytic depth: true depth and normals of tiny
//! synthetic scenes (the test kit of `parallaxcraft-mvs`), no depth estimation.

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{VolumeBox, encode_normal};
use parallaxcraft_mvs::DepthParams;
use parallaxcraft_mvs::filter::SampleMap;
use parallaxcraft_mvs::testkit::{Quad, TestCamera, TestScene, axis_box, plane_scene};
use parallaxcraft_mvs::view::view_geometry;
use parallaxcraft_pointcloud::block::Point as CloudPoint;

use crate::cloud::{Fused, FusionSource, Subset, fuse, fuse_tile, fuse_timed, seeing};
use crate::colour::{ColourImage, linear_to_srgb8};
use crate::lattice::{Lattice, Tile};
use crate::params::FusionParams;
use crate::testkit::{Analytic, analytic};

/// A fusion of an analytic input: the CPU kernel ([`cpu`]), or the GPU path (the tier-1 test
/// `gpu::tests::gpu_fusion_meets_the_truth_thresholds` runs the cases below with it).
pub(crate) type Fuser<'a> =
    dyn Fn(&Analytic, &Lattice, &FusionParams, &DepthParams) -> Result<Fused, String> + 'a;

pub(crate) fn cpu(s: &Analytic, l: &Lattice, p: &FusionParams, dp: &DepthParams) -> Result<Fused, String> {
    fuse(s, l, p, dp).map_err(|e| e.to_string())
}

/// The cell of a scene: the footprint at the plane depth `z` (density 100).
fn run(
    fuser: &Fuser,
    scene: &TestScene,
    cell: f64,
    colours: &[[f32; 3]],
) -> Result<(Fused, Lattice), String> {
    let dp = DepthParams::default();
    let source = analytic(scene, colours, &dp)?;
    let lattice = Lattice::new(scene.volume, cell, 1 << 20).map_err(|e| e.to_string())?;
    let fused = fuser(&source, &lattice, &FusionParams::default(), &dp)?;
    Ok((fused, lattice))
}

fn pos(p: &CloudPoint) -> Vector3<f64> {
    Vector3::from(p.position)
}

/// The distance of a point from the plane of a quad.
fn plane_distance(q: &Quad, x: &Vector3<f64>) -> f64 {
    q.u.cross(&q.v).normalize().dot(&(x - q.origin)).abs()
}

#[test]
fn a_plane_gives_one_supported_layer() -> Result<(), String> {
    plane_layer(&cpu)
}

pub(crate) fn plane_layer(fuser: &Fuser) -> Result<(), String> {
    let scene = plane_scene(4, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let cell = 4.0 / 60.0;
    let (fused, _) = run(fuser, &scene, cell, &[[0.5, 0.5, 0.5]])?;
    let pts = &fused.points;
    assert!(pts.len() > 500, "{} points", pts.len());
    let truth = scene.quads[0].u.cross(&scene.quads[0].v).normalize();
    for p in pts {
        assert!(plane_distance(&scene.quads[0], &pos(p)) < 0.2 * cell, "a point off the plane");
        let n = Vector3::new(f64::from(p.normal[0]), f64::from(p.normal[1]), f64::from(p.normal[2]));
        assert!(n.dot(&truth).abs() > 5f64.to_radians().cos(), "a normal off the plane normal");
        assert!((1..=4).contains(&p.support));
    }
    // Most points are seen and supported by all four cameras.
    let four = pts.iter().filter(|p| p.support == 4).count();
    assert!(four * 2 > pts.len(), "{four} of {} points have support 4", pts.len());
    // One layer: few points have another within 0.4 cell.
    let r = 0.4 * cell;
    let key =
        |x: &Vector3<f64>| [(x.x / r).floor() as i64, (x.y / r).floor() as i64, (x.z / r).floor() as i64];
    let mut grid: std::collections::BTreeMap<[i64; 3], Vec<usize>> = std::collections::BTreeMap::new();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(&pos(p))).or_default().push(i);
    }
    let close = pts
        .iter()
        .enumerate()
        .filter(|(i, p)| {
            let k = key(&pos(p));
            (0..27).any(|d: i64| {
                let n = [k[0] + d % 3 - 1, k[1] + (d / 3) % 3 - 1, k[2] + d / 9 - 1];
                grid.get(&n).is_some_and(|v| v.iter().any(|j| j != i && (pos(p) - pos(&pts[*j])).norm() < r))
            })
        })
        .count();
    assert!(close * 10 < pts.len(), "{close} of {} points have a neighbour within 0.4 cell", pts.len());
    assert_eq!(fused.counts.uncoloured, 0);
    Ok(())
}

#[test]
fn a_noisy_plane_thins_to_one_point_a_cell_without_holes() -> Result<(), String> {
    noisy_plane(&cpu)
}

/// A plane in a work volume turned against it, its depth noisy by about a cell (3 % of the depth
/// at a footprint of 1/60 of it): the thinning leaves about one point a cell² (the old two-pass
/// rule left 1.75 here, and 2 on a plane along the lattice axes) and no spot of the plane farther
/// than a cell from a point.
pub(crate) fn noisy_plane(fuser: &Fuser) -> Result<(), String> {
    let cell = 4.0 / 60.0;
    let dp = DepthParams::default();
    let mut scene = plane_scene(8, 0.2, 4.0, 0.0, (64, 48), 60.0);
    let q = UnitQuaternion::from_euler_angles(0.785, 0.615, 0.0);
    let c = q * Vector3::new(0.0, 0.0, 4.0);
    scene.volume = VolumeBox {
        rotation: [q.w, q.i, q.j, q.k],
        min: [c.x - 1.5, c.y - 1.5, c.z - 1.5],
        max: [c.x + 1.5, c.y + 1.5, c.z + 1.5],
    };
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    crate::testkit::jitter(&mut source, 0.03);
    let lattice = Lattice::new(scene.volume, cell, 1 << 20).map_err(|e| e.to_string())?;
    let fused = fuser(&source, &lattice, &FusionParams::default(), &dp)?;
    // The plane is z = 4 in the scene frame; its middle square of 2 x 2 is seen by every camera.
    let inner: Vec<[f64; 2]> = fused
        .points
        .iter()
        .filter(|p| p.position[0].abs() < 1.0 && p.position[1].abs() < 1.0)
        .map(|p| [p.position[0], p.position[1]])
        .collect();
    let density = inner.len() as f64 * cell * cell / 4.0;
    assert!((0.8..1.3).contains(&density), "{density:.3} points a cell²");
    // Spots a quarter cell apart over the middle square, each within a cell of a point.
    let r = cell;
    let mut grid: std::collections::HashMap<[i64; 2], Vec<[f64; 2]>> = std::collections::HashMap::new();
    for p in &inner {
        grid.entry([(p[0] / r).floor() as i64, (p[1] / r).floor() as i64]).or_default().push(*p);
    }
    let steps = (1.8 / (0.25 * cell)) as i64;
    for i in 0..=steps {
        for j in 0..=steps {
            let s = [-0.9 + 0.25 * cell * i as f64, -0.9 + 0.25 * cell * j as f64];
            let k = [(s[0] / r).floor() as i64, (s[1] / r).floor() as i64];
            let near = (0..9).any(|d: i64| {
                grid.get(&[k[0] + d % 3 - 1, k[1] + d / 3 - 1])
                    .is_some_and(|v| v.iter().any(|p| (p[0] - s[0]).hypot(p[1] - s[1]) <= cell))
            });
            assert!(near, "no point within a cell of {s:?}");
        }
    }
    Ok(())
}

#[test]
fn no_point_between_two_surfaces() -> Result<(), String> {
    two_surfaces(&cpu)
}

pub(crate) fn two_surfaces(fuser: &Fuser) -> Result<(), String> {
    let f = 60.0;
    let cell = 4.0 / f;
    // A step: two parallel planes 1.8 cells apart (more than the group tolerance, within one
    // cell support), and a thin wall of two faces 1 cell apart with opposed normals. The
    // surfaces lie between the lattice planes (z0), so that cells see both.
    let gap = 1.8 * cell;
    let z0 = 4.0 + 0.37 * cell;
    let step = TestScene {
        quads: vec![
            Quad {
                origin: Vector3::new(-3.0, -3.0, z0),
                u: Vector3::new(3.0, 0.0, 0.0),
                v: Vector3::new(0.0, 6.0, 0.0),
                seed: 1,
                cell: 0.1,
            },
            Quad {
                origin: Vector3::new(0.0, -3.0, z0 + gap),
                u: Vector3::new(3.0, 0.0, 0.0),
                v: Vector3::new(0.0, 6.0, 0.0),
                seed: 2,
                cell: 0.1,
            },
        ],
        cameras: plane_scene(3, 0.5, 4.0, 0.0, (64, 48), f).cameras,
        volume: axis_box([-4.0, -4.0, 2.0], [4.0, 4.0, 6.0]),
        background: 128,
    };
    let mut wall_cams = plane_scene(2, 1.0, 4.0, 0.0, (64, 48), f).cameras;
    let up = Vector3::new(0.0, -1.0, 0.0);
    for x in [-0.5, 0.5] {
        let c = Vector3::new(x, 0.0, 8.0 + cell);
        wall_cams.push(TestCamera::look_at(c, c - Vector3::new(0.0, 0.0, 1.0), up, f, 64, 48));
    }
    let wall = TestScene {
        quads: vec![
            Quad {
                origin: Vector3::new(-3.0, -3.0, z0),
                u: Vector3::new(6.0, 0.0, 0.0),
                v: Vector3::new(0.0, 6.0, 0.0),
                seed: 3,
                cell: 0.1,
            },
            Quad {
                origin: Vector3::new(-3.0, -3.0, z0 + cell),
                u: Vector3::new(6.0, 0.0, 0.0),
                v: Vector3::new(0.0, 6.0, 0.0),
                seed: 4,
                cell: 0.1,
            },
        ],
        cameras: wall_cams,
        volume: axis_box([-4.0, -4.0, 2.0], [4.0, 4.0, 6.0]),
        background: 128,
    };
    for (name, scene) in [("step", &step), ("thin wall", &wall)] {
        let (fused, _) = run(fuser, scene, cell, &[[0.5, 0.5, 0.5]])?;
        assert!(fused.points.len() > 300, "{name}: {} points", fused.points.len());
        for p in &fused.points {
            let d = scene.quads.iter().map(|q| plane_distance(q, &pos(p))).fold(f64::INFINITY, f64::min);
            assert!(d < 0.25 * cell, "{name}: a point {:.2} cells from both surfaces", d / cell);
        }
        // The surfaces are separated into groups, not rejected as inseparable.
        assert_eq!(fused.counts.rejected_inseparable, 0, "{name}");
        for q in &scene.quads {
            let near = fused.points.iter().filter(|p| plane_distance(q, &pos(p)) < 0.25 * cell).count();
            assert!(
                near * 4 > fused.points.len(),
                "{name}: {near} of {} points on a surface",
                fused.points.len()
            );
        }
    }
    Ok(())
}

#[test]
fn no_point_outside_a_rotated_work_volume() -> Result<(), String> {
    rotated_volume(&cpu)
}

pub(crate) fn rotated_volume(fuser: &Fuser) -> Result<(), String> {
    // The plane (8 × 8) crosses the faces of the rotated 2 × 2 × 2 box.
    let mut scene = plane_scene(3, 0.4, 4.0, 0.2, (64, 48), 60.0);
    let q = UnitQuaternion::from_euler_angles(0.3, -0.2, 0.7);
    scene.volume = VolumeBox { rotation: [q.w, q.i, q.j, q.k], min: [-1.0, -1.0, 3.0], max: [1.0, 1.0, 5.0] };
    scene.volume.min = {
        // The box centred on the plane centre in box coordinates.
        let c = q * Vector3::new(0.0, 0.0, 4.0);
        [c.x - 1.0, c.y - 1.0, c.z - 1.0]
    };
    scene.volume.max = [scene.volume.min[0] + 2.0, scene.volume.min[1] + 2.0, scene.volume.min[2] + 2.0];
    let (fused, lattice) = run(fuser, &scene, 4.0 / 60.0, &[[0.5, 0.5, 0.5]])?;
    assert!(fused.points.len() > 100, "{} points", fused.points.len());
    for p in &fused.points {
        assert!(lattice.inside(&pos(p)), "a point outside the work volume");
    }
    Ok(())
}

#[test]
fn colour_is_the_mean_in_linear_light_of_the_supporting_images() -> Result<(), String> {
    colour_mean(&cpu)
}

pub(crate) fn colour_mean(fuser: &Fuser) -> Result<(), String> {
    // Two cameras symmetric about the plane normal, one black, one white (linear 0 and 1):
    // the linear mean is 0.5, which is sRGB 188; a mean of the encoded values would be 128.
    let scene = plane_scene(2, 0.4, 4.0, 0.0, (64, 48), 60.0);
    let (fused, _) = run(fuser, &scene, 4.0 / 60.0, &[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])?;
    let both: Vec<&CloudPoint> = fused.points.iter().filter(|p| p.support == 2).collect();
    assert!(both.len() > 100);
    let expected = linear_to_srgb8(0.5);
    for p in both {
        let colour = p.colour.ok_or("a point with no colour")?;
        assert!(colour.iter().all(|c| c.abs_diff(expected) <= 2), "{colour:?}, not {expected}");
    }
    Ok(())
}

/// `max_check_images` (the C6 setting): a cap bounds the support count and enters the key; a
/// cap no group reaches changes nothing.
#[test]
fn a_cap_on_check_images_bounds_the_support() -> Result<(), String> {
    check_cap(&cpu)?;
    let params = FusionParams { max_check_images: Some(2), ..FusionParams::default() };
    assert_eq!(params.canonical().get("max_check_images").map(String::as_str), Some("2"));
    assert!(!FusionParams::default().canonical().contains_key("max_check_images"));
    for bad in [0, 256] {
        assert!(FusionParams { max_check_images: Some(bad), ..FusionParams::default() }.check().is_err());
    }
    Ok(())
}

pub(crate) fn check_cap(fuser: &Fuser) -> Result<(), String> {
    let scene = plane_scene(3, 0.4, 4.0, 0.0, (64, 48), 60.0);
    let (free, lattice) = run(fuser, &scene, 4.0 / 60.0, &[[0.5, 0.5, 0.5]])?;
    assert!(free.points.iter().any(|p| p.support == 3));
    let dp = DepthParams::default();
    let source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let fuse_with = |cap: u32| -> Result<Fused, String> {
        let params = FusionParams { max_check_images: Some(cap), ..FusionParams::default() };
        fuser(&source, &lattice, &params, &dp)
    };
    let capped = fuse_with(2)?;
    assert!(capped.points.len() > 100);
    assert!(capped.points.iter().all(|p| (1..=2).contains(&p.support)));
    assert_eq!(fuse_with(3)?.points, free.points);
    Ok(())
}

/// `colours = off` (the C6 setting): no photo is read, the points are the same, with no colour.
#[test]
fn colours_off_reads_no_photo_and_keeps_the_points() -> Result<(), String> {
    let scene = plane_scene(2, 0.4, 4.0, 0.0, (64, 48), 60.0);
    let (with, lattice) = run(&cpu, &scene, 4.0 / 60.0, &[[0.5, 0.5, 0.5]])?;
    let dp = DepthParams::default();
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    source.colours.clear(); // a photo read would index an empty list
    let params = FusionParams { colours: false, ..FusionParams::default() };
    let without = fuse(&source, &lattice, &params, &dp).map_err(|e| e.to_string())?;
    assert!(!with.points.is_empty());
    assert_eq!(without.points.len(), with.points.len());
    for (a, b) in with.points.iter().zip(&without.points) {
        assert_eq!((a.position, a.normal, a.support), (b.position, b.normal, b.support));
        assert!(a.colour.is_some() && b.colour.is_none());
    }
    assert_eq!(params.canonical().get("colours").map(String::as_str), Some("off"));
    assert!(!FusionParams::default().canonical().contains_key("colours"));
    Ok(())
}

/// The cloud check of `confidence_threshold_excludes_planted_points` (dense §10, MVP-C6): the
/// planted points of a plane that three physical images see keep a support count of 3 when one
/// of the images also gives a second (virtual) view, a crop with its principal point moved: the
/// samples of several views of one physical image do not raise the count.
#[test]
fn virtual_views_of_one_image_count_once() -> Result<(), String> {
    let scene = plane_scene(3, 0.4, 4.0, 0.2, (64, 48), 60.0);
    let dp = DepthParams::default();
    let mut source = analytic(&scene, &[[0.5, 0.5, 0.5]], &dp)?;
    let cam = &scene.cameras[2];
    let mut view = view_geometry(&cam.physical(), cam.pose, 0).map_err(|e| e.to_string())?;
    view.view = 1;
    view.cx += 8.0;
    let n = view.pixels();
    let (mut depth, mut normal, mut valid) = (vec![0f32; n], vec![[0i16; 2]; n], vec![false; n]);
    for i in 0..n {
        let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v) {
            let nrm = if nrm.dot(&view.ray(u, v)) > 0.0 { -nrm } else { nrm };
            depth[i] = z as f32;
            normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
            valid[i] = true;
        }
    }
    source.views[2].push(SampleMap::new(view, &depth, &normal, &valid, &dp));
    let lattice = Lattice::new(scene.volume, 4.0 / 60.0, 1 << 20).map_err(|e| e.to_string())?;
    let fused = fuse(&source, &lattice, &FusionParams::default(), &dp).map_err(|e| e.to_string())?;
    let middle: Vec<&CloudPoint> =
        fused.points.iter().filter(|p| p.position[0].abs() < 0.3 && p.position[1].abs() < 0.3).collect();
    assert!(middle.len() > 10, "{} planted points", middle.len());
    assert!(fused.points.iter().all(|p| (1..=3).contains(&p.support)), "a view counted as an image");
    assert!(middle.iter().all(|p| p.support == 3));
    Ok(())
}

/// The true sample map of a view of a scene.
fn true_map(
    scene: &TestScene,
    view: parallaxcraft_artifact::depth::DepthView,
    dp: &DepthParams,
) -> SampleMap {
    let n = view.pixels();
    let (mut depth, mut normal, mut valid) = (vec![0f32; n], vec![[0i16; 2]; n], vec![false; n]);
    for i in 0..n {
        let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
        if let Some((z, nrm)) = scene.surface(&view, u, v) {
            let nrm = if nrm.dot(&view.ray(u, v)) > 0.0 { -nrm } else { nrm };
            depth[i] = z as f32;
            normal[i] = encode_normal([nrm.x, nrm.y, nrm.z]);
            valid[i] = z > 0.0;
        }
    }
    SampleMap::new(view, &depth, &normal, &valid, dp)
}

/// Point extraction over physical places (dense §5.10 "Virtual views", M4-01): the virtual
/// views of a fisheye give one sample per place of the physical image grid, read from its owner
/// view; the same views at 1.5 times the sampling give the same samples, though their pixels
/// that the views own are several times as many, and each sample lies on the true surface.
#[test]
fn finer_virtual_views_give_no_more_samples() -> Result<(), String> {
    let scene = parallaxcraft_mvs::testkit::fisheye_room();
    let cam = &scene.cameras[0];
    let dp = DepthParams::default();
    let lens = parallaxcraft_mvs::view::level_model_camera(&cam.physical(), 0).map_err(|e| e.to_string())?;
    let views = cam.views();
    assert!(views.len() > 1, "{} views", views.len());
    let finer: Vec<_> = views
        .iter()
        .map(|v| parallaxcraft_artifact::depth::DepthView {
            width: v.width * 3 / 2,
            height: v.height * 3 / 2,
            fx: v.fx * 1.5,
            fy: v.fy * 1.5,
            cx: (v.cx + 0.5) * 1.5 - 0.5,
            cy: (v.cy + 0.5) * 1.5 - 0.5,
            ..*v
        })
        .collect();
    let maps: Vec<SampleMap> = views.iter().map(|v| true_map(&scene, *v, &dp)).collect();
    let finer: Vec<SampleMap> = finer.iter().map(|v| true_map(&scene, *v, &dp)).collect();
    let extract = |maps: &[SampleMap], lens: Option<&parallaxcraft_camera::Camera>| {
        let mut far: f64 = 0.0;
        let n = crate::cloud::owner_samples(maps, lens, &dp, |k, p, _, _| {
            let view = &maps[k].view;
            let (u, v) = view.project(p).unwrap_or((-1.0, -1.0));
            if let Some((z, _)) = scene.surface(view, u, v) {
                far = far.max((p.z - z).abs() / z);
            }
        });
        (n, far)
    };
    let (places, far) = extract(&maps, Some(&lens));
    let (finer_places, finer_far) = extract(&finer, Some(&lens));
    let (pixels, _) = extract(&maps, None);
    assert!(places > 4000, "{places} places");
    assert!(finer_places.abs_diff(places) * 100 <= places, "{finer_places} against {places}");
    assert!(pixels > 3 * places, "{pixels} owned pixels against {places} places");
    // Off the true surface only at the room's edges, where the local plane meets another wall.
    assert!(far < 0.5 && finer_far < 0.5, "{far} {finer_far}");
    Ok(())
}

/// Threads inside a task (plans/fv/platform.md §3.10 rule 4): the images run in parallel, and
/// the result is the same at any thread count, colours (sums over images) included.
#[test]
fn the_fusion_is_the_same_at_any_thread_count() -> Result<(), String> {
    let scene = plane_scene(6, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let colours = [[0.2, 0.4, 0.6], [0.7, 0.1, 0.3], [0.35, 0.8, 0.05]];
    let in_pool = |threads: usize| -> Result<Fused, String> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
        pool.install(|| run(&cpu, &scene, 4.0 / 60.0, &colours)).map(|(fused, _)| fused)
    };
    let serial = in_pool(1)?;
    assert!(serial.points.len() > 500, "{} points", serial.points.len());
    for threads in [3, 8] {
        assert_eq!(in_pool(threads)?, serial, "{threads} threads");
    }
    Ok(())
}

/// Tiles (M4-04): the tiles of a partition of the nodes give together the points of one fusion
/// of the whole lattice, bit for bit, and its counts. Slabs of the last axis give them in the
/// same order; tiles of every axis, some one node wide, give the same points in another order.
/// The scene is tilted, its depth noisy, and its points are colour sums of three images, so the
/// thinning across a tile border, the consensus move and the see-through vote all reach the
/// halo. The photos have a colour of their own at every pixel, and the whole fusion reads them
/// whole while a tile reads only the window its points fall in: the windows hold every pixel
/// the reads take.
#[test]
fn tiles_give_the_points_of_one_fusion() -> Result<(), String> {
    let scene = plane_scene(6, 0.4, 4.0, 0.3, (64, 48), 60.0);
    let dp = DepthParams::default();
    let mut source = analytic(&scene, &[[0.2, 0.4, 0.6], [0.7, 0.1, 0.3], [0.35, 0.8, 0.05]], &dp)?;
    for (i, photo) in source.colours.iter_mut().enumerate() {
        for (j, c) in photo.rgb.iter_mut().enumerate() {
            let h = ((j as u64) << 8 ^ i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            c[0] = (h & 0xff) as f32 / 255.0;
            c[1] = (h >> 8 & 0xff) as f32 / 255.0;
        }
    }
    // Depth noise of about a cell, so that groups stack along the normal and the thinning rounds
    // reach across the halo.
    crate::testkit::jitter(&mut source, 0.012);
    let params = FusionParams::default();
    let lattice = Lattice::new(scene.volume, 0.7 * 4.0 / 60.0, 1 << 20).map_err(|e| e.to_string())?;
    let (whole, _) = fuse_timed(&WholePhotos(&source), &lattice, &params, &dp).map_err(|e| e.to_string())?;
    assert!(whole.points.len() > 1000, "{} points", whole.points.len());
    let n = lattice.nodes();
    // Splits along each axis: a third, one node wide, the rest.
    let cuts = |a: usize| -> Vec<[u64; 2]> {
        let t = n[a] / 3;
        vec![[0, t], [t, t + 1], [t + 1, n[a]]]
    };
    // Each tile reads only the images that can see it.
    let mut fewer = 0;
    let mut run = |tiles: Vec<Tile>| -> Result<Fused, String> {
        let mut all = Fused::default();
        for tile in tiles {
            let images = seeing(source.views.iter().map(|v| v.iter().map(|m| &m.view)), &lattice, &tile);
            fewer += usize::from(images.len() < source.views.len());
            let subset = Subset { source: &source, images };
            let (f, _) = fuse_tile(&subset, &lattice, &tile, &params, &dp).map_err(|e| e.to_string())?;
            all.points.extend(f.points);
            let (a, b) = (&mut all.counts, f.counts);
            a.groups += b.groups;
            a.rejected_inseparable += b.rejected_inseparable;
            a.rejected_outside += b.rejected_outside;
            a.rejected_unsupported += b.rejected_unsupported;
            a.thinned += b.thinned;
            a.uncoloured += b.uncoloured;
            a.seen_through += b.seen_through;
        }
        all.counts.samples = whole.counts.samples;
        all.counts.samples_outside = whole.counts.samples_outside;
        Ok(all)
    };
    let slabs = run(cuts(2).into_iter().map(|z| Tile { nodes: [[0, n[0]], [0, n[1]], z] }).collect())?;
    assert_eq!(slabs, whole, "slabs of the last axis");
    let mut tiles = Vec::new();
    for z in cuts(2) {
        for y in cuts(1) {
            for x in cuts(0) {
                tiles.push(Tile { nodes: [x, y, z] });
            }
        }
    }
    let mut mixed = run(tiles)?;
    assert_eq!(mixed.counts, whole.counts);
    let key = |p: &CloudPoint| p.position.map(f64::to_bits);
    let mut sorted = whole.points.clone();
    sorted.sort_by_key(key);
    mixed.points.sort_by_key(key);
    assert!(mixed.points == sorted, "tiles of every axis");
    assert!(fewer > 0, "some tile reads fewer images");
    Ok(())
}

/// A source that reads every photo whole: it cannot tell a photo's camera before reading it.
struct WholePhotos<'a>(&'a Analytic);

impl FusionSource for WholePhotos<'_> {
    type Error = String;
    fn images(&self) -> usize {
        self.0.images()
    }
    fn views(&self, i: usize) -> Result<Vec<SampleMap>, String> {
        self.0.views(i)
    }
    fn colour(&self, i: usize) -> Result<ColourImage, String> {
        self.0.colour(i)
    }
}

/// A lattice whose estimated surface is above the cell limit is refused in the plan, never made
/// coarser, and the refusal names the finest voxel that fits: that voxel is accepted and one a
/// little finer is not (T-SURF-0 phase 1, resource limits). The covered area of a bin is the
/// largest of one image, not the sum over the images that see it.
#[test]
fn a_lattice_over_the_surface_limit_is_refused_with_the_finest_voxel_that_fits() {
    use crate::FusionError;
    use crate::volume::{VolumeParams, covered_area, finest_voxel, volume_lattice};
    use parallaxcraft_artifact::depth::FootprintBin;

    let bin = |bin, samples, median| FootprintBin { bin, samples, median };
    let (a, b) = ([bin(0, 400, 0.05), bin(1, 100, 0.1)], [bin(0, 100, 0.05), bin(2, 0, 0.1)]);
    let area = covered_area(&[&a, &b]);
    assert!((area - 2.0).abs() < 1e-12, "covered area {area}");

    let volume = axis_box([0.0, 0.0, 0.0], [10.0, 10.0, 1.0]);
    let params = VolumeParams { max_surface_cells: 10_000, ..VolumeParams::default() };
    let footprint = |voxel: f64| voxel / params.voxel_factor;
    let finest = finest_voxel(&volume, area, &params);
    let refused = volume_lattice(volume, footprint(0.5 * finest), area, &params);
    let named = format!("{finest:e}");
    assert!(matches!(&refused, Err(FusionError::TooLarge(why)) if why.contains(&named)), "{refused:?}");
    assert!(volume_lattice(volume, footprint(finest * (1.0 + 1e-9)), area, &params).is_ok());
    assert!(volume_lattice(volume, footprint(finest * (1.0 - 1e-6)), area, &params).is_err());
}
