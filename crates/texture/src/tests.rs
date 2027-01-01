//! Tests of visibility and vertex colours on a tiny analytic scene ([`crate::gpu::scene`]).

use parallaxcraft_camera::{Camera, FrameCamera};
use parallaxcraft_fusion::colour::{ColourImage, WindowBounds};
use parallaxcraft_types::Pose;
use parallaxcraft_visibility::rays::Mirror;

use crate::colour::{ColourError, ColourSource, Observed, Rays};
use crate::gpu::{CHECKER, Paint, Scene, level_shots, scene, scene_of};
use crate::index::fins;

/// The known scene from one camera straight ahead. The front vertices come out red, the seen
/// back vertices blue with no red bled in at the silhouette (also through the gap between the
/// surface's border and the true one, which the border fins close), and the hidden back
/// vertices are not observed.
fn check_known_scene(s: &Scene, seen: &Observed) {
    assert_eq!(seen.images, 1);
    let is = |c: &[f64; 3], e: [f64; 3]| (0..3).all(|k| (c[k] - e[k]).abs() < 1e-9);
    let p = &s.positions;
    for (v, c) in seen.colours.iter().enumerate() {
        let shadow = p[v].x.abs().max(p[v].y.abs());
        let front = p[v].z == 0.0;
        match (front, c) {
            (true, Some(c)) => assert!(is(c, [1.0, 0.0, 0.0]), "front vertex {v}: {c:?}"),
            // On the border most of the bilinear sample meets a fin or the back square.
            (true, None) => assert!(shadow > 0.45, "front vertex {v} at {:?} is not observed", p[v]),
            (false, Some(c)) => assert!(is(c, [0.0, 0.0, 1.0]), "back vertex {v} at {:?}: {c:?}", p[v]),
            (false, None) => {
                assert!(!(0.75..1.95).contains(&shadow), "back vertex {v} at {:?} is not observed", p[v]);
            }
        }
        // The back vertices at 0.6 are hidden by the true front square (their rays cross the
        // front plane at 0.5), not by the surface's (0.48): the fins hide them.
        if !front && shadow < 0.65 {
            assert!(c.is_none(), "back vertex {v} at {:?} is hidden", p[v]);
        }
    }
}

/// The fins of a large surface are made from its edges in ranges of the vertices (pxc-vy2k): the
/// same fins in the same order as from all of them at once, two at each of the 4 × 10 + 4 × 20
/// open edges. Their numbers are those of the index, and so of a kept tree of it.
#[test]
fn the_fins_do_not_depend_on_the_ranges() -> Result<(), String> {
    let s = scene(&[([0.0, 0.0, -5.0], [0.0; 3])])?;
    let (positions, faces) = s.hiding.surface();
    let whole = fins(positions, faces, 0.1, 1);
    assert_eq!(whole.1.len(), 2 * (4 * 10 + 4 * 20));
    assert_eq!(fins(positions, faces, 0.1, 7), whole);
    Ok(())
}

/// The known scene on the CPU path, and on the device path with the kernel's `f32` mirror in
/// place of the device: the same colours bit for bit (the batches, the confirmation of the
/// close answers, the reach of the texel rays).
#[test]
fn occluded_vertices_are_not_coloured_and_edges_do_not_bleed() -> Result<(), String> {
    let s = scene(&[([0.0, 0.0, -5.0], [0.0; 3])])?;
    let cpu = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
    check_known_scene(&s, &cpu);
    let mirror = Mirror::new(s.hiding.index()).map_err(|e| e.to_string())?;
    let device = s.observe(Rays::Device(&mirror)).map_err(|e| format!("{e:?}"))?;
    assert_eq!(device, cpu);
    Ok(())
}

/// Tier 1: the known scene with the ray tests on the GPU of the node: the same assertions, and
/// the colours of the CPU path bit for bit; and twelve images of one camera with the texel rays
/// made and decided on the device (pxc-q4vb), the colours of the CPU path bit for bit. `Swarm/jobs.py run --gpu -- cargo test -p
/// parallaxcraft-texture vertex_colours_match_known_scene -- --ignored --nocapture`
#[test]
#[ignore = "needs a real GPU: run through jobs.py --gpu"]
fn vertex_colours_match_known_scene_on_the_gpu() -> Result<(), String> {
    let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
        .map_err(|e| e.to_string())?;
    eprintln!("device: {}", runner.info().line());
    let s = scene(&[([0.0, 0.0, -5.0], [0.0; 3])])?;
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let rays = parallaxcraft_visibility::gpu::GpuRays::new(&runner, s.hiding.index(), 4096, &cancel)
        .map_err(|e| e.to_string())?;
    let gpu = s.observe(Rays::Device(&rays)).map_err(|e| format!("{e:?}"))?;
    check_known_scene(&s, &gpu);
    assert_eq!(gpu, s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?);
    let c = rays.counts();
    eprintln!("{} ray queries, {} decided on the CPU ({:.2} %)", c.queries, c.close, 100.0 * c.close_share());
    // pxc-q4vb: the texel rays made and decided on the device, twelve images of one camera.
    let s = twelve_cameras()?;
    let rays = parallaxcraft_visibility::gpu::GpuRays::new(&runner, s.hiding.index(), 4096, &cancel)
        .map_err(|e| e.to_string())?;
    let taps = crate::gpu::GpuTaps::new(&rays, s.hiding.first_fin());
    let gpu = s.observe(Rays::Taps(&taps)).map_err(|e| format!("{e:?}"))?;
    assert_eq!(gpu, s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?);
    let c = rays.counts();
    eprintln!(
        "taps: {} ray queries, {} decided on the CPU ({:.2} %)",
        c.queries,
        c.close,
        100.0 * c.close_share()
    );
    // pxc-ctz7: each vertex at its footprint level of photo pyramids, and a fisheye past 90°.
    let s = scene_of(&level_shots()?, Paint::Checker(CHECKER))?;
    let rays = parallaxcraft_visibility::gpu::GpuRays::new(&runner, s.hiding.index(), 4096, &cancel)
        .map_err(|e| e.to_string())?;
    let cpu = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
    assert!(cpu.levels.len() > 2, "{:?}", cpu.levels);
    assert_eq!(s.observe(Rays::Device(&rays)).map_err(|e| format!("{e:?}"))?, cpu);
    let taps = crate::gpu::GpuTaps::new(&rays, s.hiding.first_fin());
    assert_eq!(s.observe(Rays::Taps(&taps)).map_err(|e| format!("{e:?}"))?, cpu);
    eprintln!("levels: samples {:?}, candidates {}", cpu.levels, cpu.candidates);
    Ok(())
}

/// The known scene from twelve cameras, whose photos fail at the images in `fail`.
struct Failing<'a> {
    scene: &'a Scene,
    fail: &'a [usize],
}

impl ColourSource for Failing<'_> {
    type Error = String;
    fn images(&self) -> usize {
        self.scene.images()
    }
    fn levels(&self, i: usize) -> std::ops::RangeInclusive<u32> {
        self.scene.levels(i)
    }
    fn view(&self, i: usize, level: u32) -> Result<(Camera, Pose), String> {
        self.scene.view(i, level)
    }
    fn photos(&self, i: usize, seen: &[(u32, WindowBounds)]) -> Result<Option<Vec<ColourImage>>, String> {
        if self.fail.contains(&i) { Err(format!("image {i}")) } else { self.scene.photos(i, seen) }
    }
    fn cancelled(&self) -> bool {
        false
    }
}

fn twelve_cameras() -> Result<Scene, String> {
    let mut cameras = Vec::new();
    for k in 0..12 {
        let a = f64::from(k) * 0.07;
        cameras.push(([0.5 * a.cos(), 0.4 * a.sin(), -3.0 - a], [0.05 * a, -0.1 * a, 0.02 * a]));
    }
    scene(&cameras)
}

/// The finish: a vertex that no image saw takes the mean in linear light of its observed
/// neighbours along edges, else the neutral grey (the neighbours of all those vertices are in
/// one list, pxc-29kb); a fan whose centre no image saw, a corner none saw beside it with other
/// neighbours, a lone triangle none saw, and the unobserved share of the area (a third of a face
/// per unobserved corner).
#[test]
fn unobserved_vertices_take_the_mean_of_their_observed_neighbours() {
    use crate::colour::{NEUTRAL, finish, to_linear, to_srgb};
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [5.0, 5.0, 0.0],
        [6.0, 5.0, 0.0],
        [5.0, 6.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [1, 7, 2]];
    let (red, blue, green) = ([200, 10, 10], [10, 10, 200], [10, 200, 10]);
    let stored = [None, Some(red), Some(blue), Some(green), None, None, None, None];
    let done = finish(&positions, &faces, &stored);
    let mean = |of: &[[u8; 3]]| {
        to_srgb([0, 1, 2].map(|c| of.iter().map(|s| to_linear(*s)[c]).sum::<f64>() / of.len() as f64))
    };
    let (fan, corner) = (mean(&[red, blue, green]), mean(&[red, blue]));
    assert_eq!(done.colours, vec![fan, red, blue, green, NEUTRAL, NEUTRAL, NEUTRAL, corner]);
    assert_eq!(done.observed, vec![false, true, true, true, false, false, false, false]);
    assert!((done.not_observed_area - (3.0 / 6.0 + 0.5)).abs() < 1e-12, "{}", done.not_observed_area);
}

/// pxc-crrd: the images are summed as they finish, in image order, a few ahead of the sums: the
/// colours are those of one thread, at any thread count and for any split of the vertices into
/// ranges (a task over a large range decodes each photo once).
#[test]
fn colours_do_not_depend_on_threads_or_ranges() -> Result<(), String> {
    let s = twelve_cameras()?;
    let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| e.to_string());
    let run =
        |n, range| pool(n)?.install(|| s.observe_with(&s, Rays::Cpu, range).map_err(|e| format!("{e:?}")));
    let all = 0..s.positions.len();
    let one = run(1, all.clone())?;
    assert!(one.images >= 10 && one.colours.iter().filter(|c| c.is_some()).count() > 300, "{}", one.images);
    assert_eq!(run(3, all.clone())?.colours, one.colours);
    let mid = all.end / 3;
    let mut parts = run(3, 0..mid)?.colours;
    parts.extend(run(2, mid..all.end)?.colours);
    assert_eq!(parts, one.colours);
    Ok(())
}

/// pxc-crrd: the first failure in image order is returned, as from the sequential pass, and the
/// pass ends (no thread waits on the sums of an image after it).
#[test]
fn the_first_failure_in_image_order_is_returned() -> Result<(), String> {
    let s = twelve_cameras()?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().map_err(|e| e.to_string())?;
    for fail in [&[7usize, 2][..], &[11], &[0, 1]] {
        let source = Failing { scene: &s, fail };
        let got = pool.install(|| s.observe_with(&source, Rays::Cpu, 0..s.positions.len()));
        let first = fail.iter().min().copied().unwrap_or_default();
        assert_eq!(got, Err(ColourError::Source(format!("image {first}"))));
    }
    Ok(())
}

/// The ray table of a shared camera gives each pixel the ray of the lens's own back-projection,
/// bit for bit (none where it gives none), over a distorted lens whose raster is not a whole
/// number of blocks; and only cameras equal to the bit share a table (pxc-he26: the colours of a
/// table are those without it).
#[test]
fn shared_camera_rays_are_the_back_projection() -> Result<(), String> {
    use crate::colour::{PixelRays, RAY_BLOCK, shared_cameras, texel_direction};
    use parallaxcraft_types::sensor::FrameTerms;
    let terms =
        FrameTerms { f: 60.0, cx: 3.25, cy: -1.5, k1: -0.31, k2: 0.12, p1: 0.002, ..FrameTerms::default() };
    let (w, h) = (2 * RAY_BLOCK + 7, RAY_BLOCK + 13);
    let camera = Camera::Frame(FrameCamera::new(w, h, terms).map_err(|e| e.to_string())?);
    let table = PixelRays::new(camera);
    let bits = |d: Option<nalgebra::Vector3<f64>>| d.map(|d| d.map(f64::to_bits));
    let mut rays = 0;
    // Down the columns, so a block is first filled from inside, not from its corner.
    for x in 0..w + 2 {
        for y in 0..h + 2 {
            let (x, y) = (f64::from(x), f64::from(y));
            let direct = texel_direction(&camera, x, y);
            assert_eq!(bits(table.direction(x, y)), bits(direct), "pixel ({x}, {y})");
            rays += usize::from(direct.is_some());
        }
    }
    assert!(rays > (w * h / 2) as usize, "the lens back-projects most pixels");
    let other = Camera::Frame(
        FrameCamera::new(w, h, FrameTerms { k2: f64::from_bits(0.12f64.to_bits() + 1), ..terms })
            .map_err(|e| e.to_string())?,
    );
    let (of, shared) = shared_cameras(&[Some(camera), Some(other), None, Some(camera)]);
    assert_eq!(of, [Some(0), None, None, Some(0)]);
    assert_eq!(shared, [camera]);
    Ok(())
}

/// The nearness decided on a hit's `t` interval is the nearness test's own answer at every `t`
/// of the interval (pxc-mu89: the colour pass takes it in place of the CPU's `t`), also with the
/// tolerance within rounding of the distance, scenes far from the origin and wide intervals; and
/// it decides the clear cases. pxc-umfa: also for unit directions (every texel ray), whose
/// length the test and the reach take as a bound, and no point at the reach of a unit ray is
/// near.
#[test]
fn nearness_on_an_interval_is_that_of_every_t_in_it() {
    use crate::colour::{near_in, reach};
    use nalgebra::Vector3;
    use parallaxcraft_visibility::rays::Ray;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut decided, mut clear) = (0, 0);
    for case in 0..20_000 {
        let scale = [1.0, 1e3, 1e6][case % 3];
        let o = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * scale;
        let d = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5);
        let unit = case / 3 % 4 == 3;
        let d = if unit { d.normalize() } else { d * [1.0, 1e-3, 30.0][case / 3 % 4] };
        let p = o + d * (10.0 * next()) + Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 0.01;
        let t0 = 10.0 * next();
        let width = t0 * [1e-7, 1e-4, 1e-2, 0.0][case / 9 % 4];
        let (lo, hi) = (t0, t0 + width);
        let at = |t: f64| (o + d * t - p).norm();
        // The tolerance at the distance of some t of the interval, or a little off it.
        let off = [0.0, 1e-12, -1e-12, 1e-6, -1e-6, 0.5, -0.5][case / 36 % 7];
        let tolerance = at(lo + width * next()) * (1.0 + off);
        if unit {
            assert!(at(reach(&o, &d, &p, tolerance)) > tolerance, "case {case}: near at the reach");
        }
        let r = Ray { origin: o, dir: d, t_max: 20.0 };
        let Some(near) = near_in(&r, lo, hi, &p, tolerance) else { continue };
        decided += 1;
        clear += usize::from(off.abs() >= 0.5);
        let mut ts = vec![lo, hi, lo.next_up(), hi.next_down(), 0.5 * (lo + hi)];
        ts.extend((0..16).map(|_| lo + width * next()));
        for t in ts.into_iter().filter(|t| (lo..=hi).contains(t)) {
            assert_eq!(at(t) <= tolerance, near, "case {case}: t {t} in [{lo}, {hi}], tolerance {tolerance}");
        }
    }
    // The tolerance half the distance away is decided whenever the interval is narrow.
    assert!(clear > 4_000 && decided > 7_000, "decided {decided}, of them clear {clear}");
}

/// pxc-b02m: the block cull of the colour pass is conservative. A block that an image leaves out
/// holds no vertex that passes the facing test and projects into the raster, over a distorted
/// lens and blocks placed just beyond the facing angle and the valid disc (down to `10⁻⁹` rad,
/// below the cull's slack), far from the origin, with zero normals; and it leaves out blocks
/// that lie clearly beyond either. M5-07: also for a fisheye whose valid region passes 90°, so
/// that blocks behind the camera's plane are kept where the lens sees them (the broad test never
/// removes a camera that can see the block).
#[test]
fn a_culled_block_holds_no_vertex_seen() -> Result<(), String> {
    use crate::colour::{BLOCK, ColourParams, Ordered, RangeVertices, valid_cone};
    use nalgebra::{UnitQuaternion, Vector3};
    use parallaxcraft_camera::{CameraModel, FisheyeCamera, Projection};
    use parallaxcraft_types::sensor::FrameTerms;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let terms =
        FrameTerms { f: 60.0, cx: 3.25, cy: -1.5, k1: -0.31, k2: 0.12, p1: 0.002, ..FrameTerms::default() };
    let frame = Camera::Frame(FrameCamera::new(90, 70, terms).map_err(|e| e.to_string())?);
    let fisheye_terms = FrameTerms { f: 30.0, cx: 2.0, cy: -1.0, k1: -0.02, ..FrameTerms::default() };
    let fisheye =
        Camera::Fisheye(FisheyeCamera::new(120, 100, fisheye_terms, 1.95).map_err(|e| e.to_string())?);
    let cos_max = ColourParams::default().max_facing_deg.to_radians().cos();
    let theta = cos_max.acos();
    for camera in [frame, fisheye] {
        let edge = match &camera {
            Camera::Frame(c) => c.valid_radius().atan(),
            Camera::Fisheye(c) => c.valid_radius(),
        };
        let wide = edge > std::f64::consts::FRAC_PI_2;
        assert_eq!(wide, matches!(camera, Camera::Fisheye(_)), "the fisheye sees past 90°: {edge}");
        let (mut culled, mut facing, mut outside, mut behind_kept) = (0, 0, 0, 0);
        for case in 0..600 {
            let offset = [1e3, 0.0, -2e5][case % 3];
            let rotation = UnitQuaternion::from_euler_angles(next() * 6.0, next() * 6.0, next() * 6.0);
            let pose = Pose::from_centre(rotation, &Vector3::new(offset + next(), next(), next()));
            let centre = pose.centre();
            // A block at a distance in a direction from the camera at an angle from the optical
            // axis near the valid disc's edge; the normals near the facing angle from the
            // direction to the camera.
            let delta = [1e-9, 1e-6, 1e-4, 1e-2, 0.3, -0.3][case / 3 % 6];
            let dist = [0.05, 2.0, 50.0][case / 18 % 3];
            let spread = [1e-6, 1e-3, 1e-2][case / 54 % 3];
            let psi = (edge + delta).min(3.1);
            let az = next() * std::f64::consts::TAU;
            let axis_cam = Vector3::new(psi.sin() * az.cos(), psi.sin() * az.sin(), psi.cos());
            let to_scene = pose.rotation.inverse();
            let q = centre + to_scene * axis_cam * dist;
            let toward = (centre - q).normalize();
            let side = toward.cross(&Vector3::new(0.3, 0.5, 0.8)).normalize();
            let phi = (theta + [1e-9, 1e-6, 1e-3, 0.3, -0.2][case / 7 % 5]).min(3.1);
            let mut positions = Vec::new();
            let mut normals = Vec::new();
            for k in 0..BLOCK {
                let jitter = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (spread * dist);
                positions.push(q + jitter);
                let n = if k % 17 == 3 {
                    Vector3::zeros()
                } else {
                    let a = phi + (next() - 0.5) * spread;
                    (toward * a.cos() + side * a.sin()).normalize()
                };
                normals.push(n);
            }
            let (faces, spacing) = (vec![u32::MAX; positions.len()], vec![0.0; positions.len()]);
            let vertices = RangeVertices { first: 0, positions, normals, faces, spacing };
            let ordered = Ordered::new(vertices, cos_max);
            let [block] = ordered.blocks.as_slice() else { return Err("one block".into()) };
            let away = block.faces_away(&centre);
            let out = crate::colour::outside(block, &pose, &valid_cone(&camera));
            facing += usize::from(away);
            outside += usize::from(out);
            // A block behind the camera's plane that the lens can see is kept.
            behind_kept += usize::from(wide && !out && delta < 0.0 && psi > std::f64::consts::FRAC_PI_2);
            if !(away || out) {
                continue;
            }
            culled += 1;
            for (p, n) in ordered.position.iter().zip(&ordered.normal) {
                let d = centre - p;
                let dist = d.norm();
                let faces = dist > 0.0 && n.dot(&d) / dist >= cos_max;
                let seen = matches!(camera.project(&pose.scene_to_camera(p)), Projection::InRaster(_));
                assert!(!(away && faces), "case {case}: a vertex of a block facing away faces the camera");
                assert!(!(out && seen), "case {case}: a vertex of a block outside the disc is in the raster");
            }
        }
        assert!(
            facing > 100 && outside > 100 && culled > 200,
            "culled {culled}: facing {facing}, outside {outside}"
        );
        assert!(!wide || behind_kept > 50, "blocks behind the fisheye's plane kept: {behind_kept}");
    }
    Ok(())
}

/// pxc-q4vb: the tap path (the device makes the texel rays from the camera's table and decides
/// their nearness, here the kernels' `f32` mirror in place of the device) gives the colours of the
/// CPU path bit for bit, and decides most texels without the CPU.
#[test]
fn the_tap_path_gives_the_colours_of_the_cpu() -> Result<(), String> {
    use crate::taps::MirrorTaps;
    use std::sync::atomic::Ordering;
    let s = twelve_cameras()?;
    let taps = MirrorTaps::new(s.hiding.index(), s.hiding.first_fin()).map_err(|e| e.to_string())?;
    let cpu = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
    let got = s.observe(Rays::Taps(&taps)).map_err(|e| format!("{e:?}"))?;
    assert_eq!(got, cpu);
    let (texels, decided) = (taps.texels.load(Ordering::Relaxed), taps.cpu.load(Ordering::Relaxed));
    eprintln!("{texels} texels on the device, {decided} queries decided on the CPU");
    assert!(texels > 4_000 && decided * 10 < texels, "{decided} of {texels} on the CPU");
    // M5-07: the tables of a shared camera at each level its vertices take, and a fisheye of its
    // own (no table): the same colours.
    let s = scene_of(&level_shots()?, Paint::Checker(CHECKER))?;
    let taps = MirrorTaps::new(s.hiding.index(), s.hiding.first_fin()).map_err(|e| e.to_string())?;
    let cpu = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
    assert!(cpu.levels.len() > 2, "{:?}", cpu.levels);
    assert_eq!(s.observe(Rays::Taps(&taps)).map_err(|e| format!("{e:?}"))?, cpu);
    Ok(())
}

/// The taps of a device that another task holds at every second batch.
struct SometimesHeld {
    taps: crate::taps::MirrorTaps,
    batches: std::sync::atomic::AtomicUsize,
}

impl crate::taps::Taps for SometimesHeld {
    fn rays(&self) -> &dyn parallaxcraft_visibility::rays::RayService {
        self.taps.rays()
    }
    fn tables(
        &self,
        cameras: &[&crate::colour::PixelRays],
    ) -> Result<Vec<Option<usize>>, parallaxcraft_gpu::GpuError> {
        self.taps.tables(cameras)
    }
    fn table_size(&self, table: usize) -> (u32, u32) {
        self.taps.table_size(table)
    }
    fn most_vertices(&self) -> usize {
        self.taps.most_vertices()
    }
    fn batch(
        &self,
        image: &crate::taps::TapImage,
        segments: &[parallaxcraft_visibility::rays::Segment],
        vertices: &[crate::taps::TapVertex],
        words: &mut Vec<u32>,
        listed: &mut Vec<(u32, [u32; parallaxcraft_visibility::rays::FIRST_WORDS])>,
    ) -> Result<(), parallaxcraft_gpu::GpuError> {
        if self.batches.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2 == 0 {
            words.extend(vertices.iter().map(crate::taps::undecided_word));
            return Ok(());
        }
        self.taps.batch(image, segments, vertices, words, listed)
    }
    fn decided_on_cpu(&self, n: u64) {
        self.taps.decided_on_cpu(n);
    }
}

/// pxc-b8p8: a batch that finds the device held by another task is the CPU's: the same colours and
/// the same count of ray tests, at every level and in photos whose edge texels have no ray.
#[test]
fn a_tap_batch_without_the_device_gives_the_same_colours() -> Result<(), String> {
    for s in [twelve_cameras()?, scene_of(&level_shots()?, Paint::Checker(CHECKER))?] {
        let taps = crate::taps::MirrorTaps::new(s.hiding.index(), s.hiding.first_fin())
            .map_err(|e| e.to_string())?;
        let held = SometimesHeld { taps, batches: std::sync::atomic::AtomicUsize::new(0) };
        let cpu = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
        assert_eq!(s.observe(Rays::Taps(&held)).map_err(|e| format!("{e:?}"))?, cpu);
        assert!(held.batches.into_inner() > 1);
    }
    Ok(())
}

/// pxc-q4vb: the device's nearness of a hit ([`crate::taps::near`]) on the `f32` words it is given
/// (the origin and the vertex rounded relative to a centre, the direction off by up to its bound
/// in either direction, the tolerance rounded) is the CPU's own nearness test at every `t` of the
/// interval when it decides, and it decides the clear cases.
#[test]
fn the_device_nearness_is_that_of_the_cpu_at_every_t() {
    use crate::taps::{FAR, NEAR, SLACK, near};
    use nalgebra::Vector3;
    let mut seed = 0x51f1_5e3a_77c1_0b2du64;
    let mut next = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut decided, mut clear) = (0, 0);
    for case in 0..20_000 {
        let scale = [1.0, 30.0, 1e3][case % 3];
        let centre = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * scale * 3.0;
        let o = centre + Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * scale;
        let d = Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5).normalize();
        let p =
            o + d * (scale * next()) + Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5) * 0.01 * scale;
        let t0 = (p - o).dot(&d) * (1.0 + 0.01 * (next() - 0.5));
        let width = t0.abs() * [1e-6, 1e-4, 1e-2, 0.0][case / 3 % 4];
        let (lo, hi) = (t0.max(0.0) as f32, (t0.max(0.0) + width) as f32);
        let (lo64, hi64) = (f64::from(lo), f64::from(hi));
        let at = |t: f64| (o + d * t - p).norm();
        let off = [0.0, 1e-9, -1e-9, 1e-4, -1e-4, 0.5, -0.5][case / 12 % 7];
        let tolerance = at(lo64 + (hi64 - lo64) * next()) * (1.0 + off);
        let x = 8.0 * f32::EPSILON;
        let w = |v: Vector3<f64>| [v.x as f32, v.y as f32, v.z as f32];
        let dd = w(d).map(|c| c + if next() < 0.5 { 0.999 * x } else { -0.999 * x });
        let own = o.abs().sum() + p.abs().sum() + tolerance;
        let slack = ((f64::from(SLACK) * own) as f32).next_up();
        let state = near(w(o - centre), dd, w(p - centre), tolerance as f32, slack, lo, hi, x);
        if state != NEAR && state != FAR {
            continue;
        }
        decided += 1;
        clear += usize::from(off.abs() >= 0.5);
        let mut ts = vec![lo64, hi64, 0.5 * (lo64 + hi64)];
        ts.extend((0..8).map(|_| lo64 + (hi64 - lo64) * next()));
        for t in ts {
            assert_eq!(
                at(t) <= tolerance,
                state == NEAR,
                "case {case}: t {t} in [{lo}, {hi}], tolerance {tolerance}"
            );
        }
    }
    assert!(clear > 3_000 && decided > 5_000, "decided {decided}, of them clear {clear}");
}

/// pxc-q4vb: the tap kernels compile, and a batch binds and dispatches on wgpu's noop device; the
/// noop device computes nothing, so the words of the batch read as never written, which the pass
/// refuses.
#[test]
fn the_tap_kernels_compile_and_dispatch_on_the_noop_device() -> Result<(), String> {
    use crate::gpu::{GpuTaps, KERNEL_ID, TAPS_WGSL};
    let Some(runner) = parallaxcraft_gpu::runner::noop() else { return Err("no noop device".into()) };
    for entry in ["texel_rays", "decide"] {
        runner.pipeline(&format!("{KERNEL_ID}/{entry}"), TAPS_WGSL, entry).map_err(|e| e.to_string())?;
    }
    let s = twelve_cameras()?;
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let rays = parallaxcraft_visibility::gpu::GpuRays::new(&runner, s.hiding.index(), 4096, &cancel)
        .map_err(|e| e.to_string())?;
    let taps = GpuTaps::new(&rays, s.hiding.first_fin());
    match s.observe(Rays::Taps(&taps)) {
        Err(ColourError::Gpu(parallaxcraft_gpu::GpuError::Kernel(e))) if e.contains("not answered") => Ok(()),
        other => Err(format!("{other:?}")),
    }
}

/// M5-07, dense §5.13 "Vertex colours": each vertex takes the pyramid level that fits its
/// footprint in each image. A checker six times finer than the back square's vertex spacing:
/// from the level that fits, the inner back vertices take the checker's mean (red and blue in
/// equal shares: their mean within 0.05, their RMS spread about it under 0.1), less than half of
/// the spread from the photo alone (one level: the bilinear sample of a few pixels takes a
/// part of a square or two, aliasing). The same footprint covers more pixels in a close photo than
/// in one twice as far, so the close one takes a coarser level, and both give the mean.
#[test]
fn each_vertex_takes_the_level_that_fits_its_footprint() -> Result<(), String> {
    let shots = level_shots()?;
    let share = |c: &[f64; 3]| c[0] / (c[0] + c[2]);
    // The shares of the observed inner back vertices away from the front square's shadow edge
    // (the front square hides a part of the ring from the close photo).
    let shares = |s: &Scene, o: &Observed| -> Vec<f64> {
        let centre = s.views[0].pose.centre();
        let inner = |p: &nalgebra::Vector3<f64>| p.z == 1.0 && p.x.abs().max(p.y.abs()) < 1.85;
        let at = s.positions.iter().zip(&o.colours).filter(|(p, _)| inner(p) && clear_of_front(p, &centre));
        at.filter_map(|(p, c)| {
            let c = (*c)?;
            assert!(c[1] < 0.02, "{p:?}: {c:?}");
            Some(share(&c))
        })
        .collect()
    };
    let spread = |v: &[f64]| (v.iter().map(|s| (s - 0.5).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let mut mean_level = Vec::new();
    for shot in &shots[..2] {
        let s = scene_of(std::slice::from_ref(shot), Paint::Checker(CHECKER))?;
        let o = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
        let fitted = shares(&s, &o);
        let mean = fitted.iter().sum::<f64>() / fitted.len() as f64;
        assert!(fitted.len() > 60 && (mean - 0.5).abs() < 0.05, "{} vertices, mean {mean}", fitted.len());
        assert!(spread(&fitted) < 0.1, "spread {}", spread(&fitted));
        let (n, sum) =
            o.levels.iter().fold((0u64, 0u64), |(n, sum), (l, k)| (n + k, sum + u64::from(*l) * k));
        mean_level.push(sum as f64 / n as f64);
        let one = scene_of(&[crate::gpu::Shot { levels: 1, ..*shot }], Paint::Checker(CHECKER))?;
        let alone = shares(&one, &one.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?);
        assert!(
            spread(&alone) > 2.0 * spread(&fitted),
            "spread {} alone, {} fitted",
            spread(&alone),
            spread(&fitted)
        );
    }
    assert!(mean_level[0] > mean_level[1] + 0.5, "the close photo's levels {mean_level:?}");
    Ok(())
}

/// M5-07, D19: a fisheye's vertex colours through its own lens model, also of vertices past 90°
/// from its axis (behind the camera's plane): the broad test keeps their blocks, and each is the
/// colour of the surface it lies on (the front square red, the back one blue), away from the
/// edges (a texel of the level that fits is about a vertex spacing wide, so the band of one
/// vertex along a depth edge mixes the two).
#[test]
fn a_fisheye_colours_vertices_past_90_degrees() -> Result<(), String> {
    let fisheye = level_shots()?[2];
    let s = scene_of(&[fisheye], Paint::Plain)?;
    let o = s.observe(Rays::Cpu).map_err(|e| format!("{e:?}"))?;
    let pose = s.views[0].pose;
    let is = |c: &[f64; 3], e: [f64; 3]| (0..3).all(|k| (c[k] - e[k]).abs() < 1e-9);
    let mut behind = 0;
    let centre = pose.centre();
    for (p, c) in s.positions.iter().zip(&o.colours) {
        let Some(c) = c else { continue };
        let clear = clear_of_front(p, &centre);
        let inner = clear && p.x.abs().max(p.y.abs()) < if p.z == 0.0 { 0.4 } else { 1.8 };
        if inner {
            assert!(is(c, if p.z == 0.0 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] }), "{p:?}: {c:?}");
        }
        behind += usize::from(pose.scene_to_camera(p).z < 0.0);
    }
    assert!(behind > 20, "{behind} vertices observed past 90°");
    Ok(())
}

/// Whether a vertex is on the front square, or its ray to the camera centre `centre` crosses the
/// front square's plane more than a back vertex spacing from the true front square (0.56): away
/// from the band of a depth edge.
fn clear_of_front(p: &nalgebra::Vector3<f64>, centre: &nalgebra::Vector3<f64>) -> bool {
    let at = p + (centre - p) * (p.z / (p.z - centre.z));
    p.z == 0.0 || at.x.abs().max(at.y.abs()) > 0.76
}
