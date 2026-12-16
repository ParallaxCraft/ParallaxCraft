//! Tests of the generator (beads `pxc-qz7`, `pxc-hptg`; plans/fv/evaluation.md §8.3). Tier 0
//! makes its scenes smaller than the catalog's (the statements do not depend on the image size),
//! so that each test takes seconds; the ignored tier-1 test writes every scene at its size and
//! checks the wgpu path against the CPU path.

use nalgebra::Vector2;
use parallaxcraft_camera::CameraModel;
use parallaxcraft_eval::fixture::Fixture;
use parallaxcraft_synth::catalog::{self, SceneKind};
use parallaxcraft_synth::{Lens, SceneSpec, generate, observe, statement};
use parallaxcraft_types::sensor::{FrameTerms, StartSource};

/// The catalog's scene `name` at `width` × `height`, the lens scaled with the image.
fn shrunk(name: &str, width: u32, height: u32) -> SceneSpec {
    let spec = catalog::catalog().into_iter().find(|s| s.name == name).unwrap();
    let s = f64::from(width) / f64::from(spec.width);
    let t = spec.lens.terms;
    let lens = Lens { terms: FrameTerms { f: t.f * s, cx: t.cx * s, cy: t.cy * s, ..t }, ..spec.lens };
    SceneSpec { width, height, lens, samples: 1, ..spec }
}

/// Two generations of one spec give the same files, another seed other files; the folder opens
/// as a fixture with its masks and scale bars; the photos carry true Exif focal tags (else C1
/// gives "no focal length" and C3 cannot start). Catches nondeterminism (parallel rendering,
/// hash order) and a broken fixture layout.
#[test]
fn same_seed_gives_the_same_hashes() {
    let tmp = tempfile::tempdir().unwrap();
    for name in ["object", "fisheye-full-field"] {
        let spec = shrunk(name, 96, 72);
        let a = generate(&spec, &tmp.path().join(format!("{name}-a"))).unwrap();
        let b = generate(&spec, &tmp.path().join(format!("{name}-b"))).unwrap();
        assert_eq!(a.files, b.files, "{name}: the same seed gives the same files");
        assert!(a.files.keys().any(|k| k.starts_with("masks/")), "{name}: a usable region is written");
        let c = generate(&SceneSpec { seed: 8, ..spec }, &tmp.path().join(format!("{name}-c"))).unwrap();
        let first = a.files.keys().find(|k| k.starts_with("photos/")).unwrap();
        assert_ne!(a.files[first], c.files[first], "{name}: the seed changes the scene");
        let dir = format!("{name}-a");
        let truth = Fixture::open(&a.fixture(name, &dir), tmp.path()).unwrap().truth().unwrap();
        if name == "object" {
            assert_eq!(truth.scale_bars.len(), 3, "the ruler's lengths");
        }
    }
    // A focal length the start rule takes as plausible (the shrunk scenes' are too short).
    let spec = SceneSpec {
        width: 64,
        height: 48,
        lens: Lens::pinhole(240.0),
        cameras: 3,
        samples: 1,
        ..catalog::spec(SceneKind::Plane)
    };
    generate(&spec, &tmp.path().join("plane")).unwrap();
    let bytes = std::fs::read(tmp.path().join("plane/photos/plane_000.jpg")).unwrap();
    let meta = parallaxcraft_meta::read(&bytes);
    let start = parallaxcraft_meta::start::start_values(
        &meta,
        parallaxcraft_meta::PixelLayout { width: 64, height: 48, bands: 3, bit_depth: 8 },
    );
    assert_eq!(start.source, StartSource::FocalPlaneResolution, "{:?}", start.notes);
    assert_eq!((start.terms.f, start.terms.b1), (240.0, 0.0));
}

/// The intensity-weighted centre of the black disc around `at`, within `radius` pixels (the
/// white ring is wider, so only the disc is dark there), and its weight.
fn disc_centre(gray: &[u8], width: usize, at: [f64; 2], radius: f64) -> ([f64; 2], f64) {
    let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
    let height = gray.len() / width;
    let r = radius.ceil() as i64 + 1;
    for y in (at[1].round() as i64 - r)..=(at[1].round() as i64 + r) {
        for x in (at[0].round() as i64 - r)..=(at[0].round() as i64 + r) {
            let inside = (x as f64 - at[0]).hypot(y as f64 - at[1]) <= radius;
            if !inside || x < 0 || y < 0 || x as usize >= width || y as usize >= height {
                continue;
            }
            // White is 245 (0.96); weigh darkness below it.
            let w = (245.0 - f64::from(gray[y as usize * width + x as usize])).max(0.0);
            sx += w * x as f64;
            sy += w * y as f64;
            sw += w;
        }
    }
    ([sx / sw, sy / sw], sw)
}

fn depth_at(file: &[u8], width: usize, x: usize, y: usize) -> f32 {
    let at = 16 + (y * width + x) * 4;
    f32::from_le_bytes([file[at], file[at + 1], file[at + 2], file[at + 3]])
}

/// The grey values of an 8-bit RGB JPEG (the mean of R, G, B).
fn gray(bytes: &[u8]) -> Vec<u8> {
    let image = parallaxcraft_image::decode(bytes, &parallaxcraft_image::DecodeLimits::default()).unwrap();
    let parallaxcraft_image::Samples::U8(v) = image.samples else { return Vec::new() };
    v.chunks(3).map(|p| ((u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) / 3) as u8).collect()
}

/// Target pixels come from the stated equations (`-eval`), never from the renderer. Catches a
/// renderer or camera projection error, a half-pixel or transposed convention:
/// - a distorted frame camera (every radial and tangential term, an offset principal point) on
///   the analytic plane: the rendered black disc's centroid is at the analytic pixel;
/// - fisheye cameras with targets on the walls of a room, rays past 90° included: the
///   renderer's ray through each analytic pixel passes through the target's centre.
#[test]
fn control_points_are_at_their_analytic_pixels() {
    let tmp = tempfile::tempdir().unwrap();
    let mut terms = FrameTerms::pinhole(175.0);
    (terms.cx, terms.cy, terms.k1, terms.k2, terms.p1, terms.p2) = (3.0, -2.0, -0.08, 0.02, 0.001, -0.0008);
    let spec = SceneSpec {
        width: 200,
        height: 150,
        lens: Lens::frame(terms),
        cameras: 3,
        samples: 3,
        seed: 3,
        ..catalog::spec(SceneKind::Plane)
    };
    let folder = tmp.path().join("plane");
    generate(&spec, &folder).unwrap();
    let truth = Fixture::open(&parallaxcraft_synth::fixture_manifest("plane", "plane"), tmp.path())
        .unwrap()
        .truth()
        .unwrap();
    let mut checked = 0;
    for m in &truth.marker_pixels {
        let camera = truth.cameras.iter().find(|c| c.label == m.camera).unwrap();
        let target = truth.targets[&m.marker];
        let z = camera.pose.scene_to_camera(&target).z;
        let radius_px = 175.0 * 0.03 / z;
        let [x, y] = m.pixel.map(|v| v.round() as usize);
        let depth = std::fs::read(folder.join(format!("depth/{}.depth", camera.label))).unwrap();
        let d = f64::from(depth_at(&depth, 200, x, y));
        if d.is_nan() || (d - z).abs() >= 0.02 * z || radius_px < 2.5 {
            continue;
        }
        let photo = std::fs::read(folder.join("photos").join(camera.photo.as_deref().unwrap())).unwrap();
        let (centre, weight) = disc_centre(&gray(&photo), 200, m.pixel, radius_px * 1.3);
        if weight < 0.8 * std::f64::consts::PI * radius_px * radius_px * 240.0 {
            continue; // cut by the image edge
        }
        let error = (centre[0] - m.pixel[0]).hypot(centre[1] - m.pixel[1]);
        assert!(error < 0.1, "{} in {}: disc at {centre:?}, analytic {:?}", m.marker, m.camera, m.pixel);
        checked += 1;
    }
    assert!(checked >= 8, "only {checked} distorted targets were checked");

    let spec = shrunk("fisheye-ring", 240, 180);
    let folder = tmp.path().join("fisheye");
    generate(&spec, &folder).unwrap();
    let truth = Fixture::open(&parallaxcraft_synth::fixture_manifest("fisheye", "fisheye"), tmp.path())
        .unwrap()
        .truth()
        .unwrap();
    let (mut rays, mut past_90) = (0, 0);
    for m in &truth.marker_pixels {
        let c = truth.cameras.iter().find(|c| c.label == m.camera).unwrap();
        let lens = Lens::fisheye(c.terms, c.max_field_angle.unwrap().to_degrees());
        let camera = lens.camera(c.width, c.height).unwrap();
        let ray = camera.back_project(&Vector2::new(m.pixel[0], m.pixel[1])).unwrap().direction.into_inner();
        let to_target = c.pose.scene_to_camera(&truth.targets[&m.marker]).normalize();
        let angle = ray.cross(&to_target).norm().atan2(ray.dot(&to_target));
        assert!(angle < 1e-7, "{} in {}: the ray misses by {angle:e} rad", m.marker, m.camera);
        rays += 1;
        past_90 += usize::from(to_target.z < 0.0);
    }
    assert!(rays >= 20 && past_90 >= 2, "{rays} fisheye targets, {past_90} past 90°");
}

/// The hard-case statements at the truth, by the independent Jacobian: pure rotation leaves
/// translation and structure unobservable; the nadir plane names exactly its unobservable
/// terms, and with the calibration held nothing; convergent views of the same plane fix every
/// term. Catches a fixture with wrong observability (and a check that finds nothing or
/// everything).
#[test]
fn hard_case_statements_hold_at_the_truth() {
    let expect = [
        ("hard-pure-rotation", vec!["structure", "translation"]),
        ("hard-plane-nadir", vec!["cx", "cy", "f", "k1", "p1", "p2", "rotation", "structure", "translation"]),
        ("hard-plane-oblique", vec![]),
    ];
    for (name, unobservable) in expect {
        let spec = shrunk(name, 200, 150);
        let built = catalog::build(&spec).unwrap();
        let s = statement::check(&spec, &built).unwrap();
        let o = s.observability.unwrap();
        assert_eq!(o.unobservable, unobservable, "{name}");
        if name == "hard-plane-nadir" {
            assert_eq!(o.unobservable_with_calibration_held, Some(Vec::new()));
            assert_eq!(o.null_directions, 6);
        }
    }
}

/// The frozen thresholds file reads and has a family for every acceptance scene: a broken edit,
/// or a scene added to the catalog with no development study, fails here and not in the tier-1
/// gate run.
#[test]
fn frozen_thresholds_cover_the_catalog() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let t = parallaxcraft_synth::gate::load_thresholds(&repo).unwrap();
    for spec in catalog::catalog() {
        let family = parallaxcraft_synth::gate::family(&spec.name);
        assert!(t.family.contains_key(family), "{family}: no thresholds");
    }
}

/// A job whose C3 step refused reaches the measures and is judged by the stated outcome: the
/// pure-rotation case (outcome refusal) passes with no reconstruction with translation, the
/// plane (outcome valid) fails with the job's reasons. Catches what the first development study
/// showed (pxc-uwuu): a failed job judged before the refusal rule saw it, a camera-model failure
/// on an expected refusal, and a failure without the job's reasons.
#[test]
fn a_refused_orientation_is_judged_by_the_stated_outcome() {
    use parallaxcraft_eval::accuracy::evaluate_in;
    use parallaxcraft_eval::cases::{MEASURE_CASES, RunOutput};
    use parallaxcraft_eval::manifest::{DEFAULT_PROFILE, Threshold};
    use parallaxcraft_eval::record::State;

    let tmp = tempfile::tempdir().unwrap();
    let c03 = serde_json::json!({
        "step": "orient", "stage": "c03", "outcome": "no_valid_solution", "published": null,
        "reason": "no_valid_component", "tasks": 1, "committed": 0, "skipped": 0, "with_failed_attempts": 0
    });
    let result = serde_json::json!({ "status": "failed", "command": "pipeline.run", "stages": [c03] });
    let run = RunOutput {
        project: tmp.path().join("none.pxc"),
        result: serde_json::from_value(result).unwrap(),
        seconds: 1.0,
    };
    let case = |id: &str| MEASURE_CASES.iter().find(|c| c.id == id).unwrap();
    for (name, refusal) in [("hard-pure-rotation", true), ("plane", false)] {
        let dir = tmp.path().join(name);
        let mut manifest =
            generate(&shrunk(name, 96, 72), &dir).unwrap().fixture(name, dir.to_str().unwrap());
        let bar = Threshold { max: Some(0.0), min: None, source: "test".into() };
        manifest.thresholds.insert("orientation.reconstructions_with_translation".into(), bar);
        let fixture = Fixture::open(&manifest, std::path::Path::new("/"));
        let judged = |id| evaluate_in(case(id), name, DEFAULT_PROFILE, Some(&fixture), Some(Ok(&run)));
        let (orientation, camera) = (judged("orientation"), judged("camera_model"));
        if refusal {
            assert_eq!(orientation.state, State::Passed, "{name}: {:?}", orientation.values);
            assert_eq!(orientation.values.get("refused"), Some(&1.0));
            assert_eq!(camera.state, State::Reported, "{name}: no calibration to compare");
        } else {
            for r in [orientation, camera] {
                let State::Failed { reason } = &r.state else { panic!("{}: {:?}", r.check, r.state) };
                assert!(reason.contains("c03 no_valid_solution (no_valid_component)"), "{reason}");
            }
        }
    }
}

/// The case that the end sequence separates, at the truth: the useful pairs join the two groups
/// only through the bridge image, which has enough points for a pose but covers too few cells
/// of its image; the end rules remove it and leave one component per group. Catches a bridge
/// that keeps a valid spread (no split to test) and a group that another surface joins.
#[test]
fn end_sequence_separates_the_bridged_groups() {
    let spec = shrunk("hard-end-split", 200, 150);
    let built = catalog::build(&spec).unwrap();
    let s = statement::check(&spec, &built).unwrap();
    let e = s.end.unwrap();
    assert_eq!(e.pair_components.len(), 1, "{:?}", e.pair_components);
    assert_eq!(e.pair_components_without_removed.len(), 2, "{:?}", e.pair_components_without_removed);
    let bridge = &e.removed[0];
    assert!(bridge.observations >= 2 * s.min_shared && bridge.cells == 2, "{bridge:?}");
    assert_eq!(s.components, s.groups[..2]);
}

/// The fisheye full-field case (D19) breaks its required connection without the outer field:
/// with only observations below 70° from the axes, the useful pairs leave the two groups apart;
/// with the whole field they join. Its required region has no two central supports. Catches a
/// case that a central crop could pass.
#[test]
fn full_field_case_needs_the_outer_field() {
    let spec = shrunk("fisheye-full-field", 240, 180);
    let built = catalog::build(&spec).unwrap();
    let s = statement::check(&spec, &built).unwrap();
    let ff = s.full_field.unwrap();
    assert!(
        ff.link_points >= 40 && ff.link_points_central == 0,
        "{} / {}",
        ff.link_points,
        ff.link_points_central
    );
    assert!(ff.required_regions.iter().all(|r| r.min_support >= 2 && r.min_central_support < 2));
    let cams = observe::cameras(&built.shots).unwrap();
    let samples = observe::pool(&built.scene, &built.shots, &cams, built.authored.grid);
    let useful = |keep: &dyn Fn(&observe::Seen) -> bool| {
        let counts = observe::pair_counts(&samples, keep);
        let edges = counts.into_iter().filter(|(_, c)| *c >= built.authored.min_shared).map(|(k, _)| k);
        observe::components(built.shots.len(), edges).len()
    };
    assert_eq!(useful(&|_| true), 1);
    assert_eq!(useful(&|o| o.theta < 70f64.to_radians()), 2);
}

/// The M1 form of the C3 gate (plans/fv/sparse.md; plans/fv/evaluation.md §8.4 Proposed targets),
/// tier 1 (`Swarm/jobs.py run --gpu`, after `cargo build --release -p parallaxcraft-cli`; also
/// `cargo xtask accuracy m1-gate`): every acceptance scene, the hard, fisheye and lens cases
/// included, generated and run through C1 to C3 by the release CLI, judged by the orientation and
/// camera-model measures against the per-family thresholds frozen in
/// `tests/fixtures/synth/thresholds.toml` before the acceptance runs. Every orientation record
/// passes; a camera-model record passes or, where the family has no calibration bar, is reported.
#[test]
#[ignore = "tier 1: every acceptance scene through C1 to C3 with the release CLI"]
fn synthetic_scenes_meet_orientation_targets() {
    use parallaxcraft_eval::record::State;
    use parallaxcraft_synth::gate;

    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = tempfile::tempdir().unwrap();
    let thresholds = gate::load_thresholds(&repo).unwrap();
    let options = gate::Options {
        repo,
        out: out.path().to_path_buf(),
        development: false,
        only: Vec::new(),
        gpu: None,
        stage: gate::Stage::Orientation,
    };
    let records = gate::run(&options, Some(&thresholds)).unwrap().records;
    let wrong: Vec<String> = records
        .iter()
        .filter(|r| match &r.state {
            State::Passed => false,
            State::Reported => r.check.starts_with("orientation@"),
            _ => true,
        })
        .map(|r| format!("{}: {:?}", r.check, r.state))
        .collect();
    assert!(wrong.is_empty(), "{} of {} records:\n{}", wrong.len(), records.len(), wrong.join("\n"));
}

/// Tier 1 (`Swarm/jobs.py run`): every scene of the catalog and its development copies at
/// their size, each passing its statement, with render time and size.
#[test]
#[ignore = "tier 1: every scene at its size"]
fn every_scene_renders() {
    let tmp = tempfile::tempdir().unwrap();
    for spec in catalog::catalog().into_iter().chain(catalog::development()) {
        let start = std::time::Instant::now();
        let m = generate(&spec, &tmp.path().join(&spec.name)).unwrap();
        let bytes: u64 = m
            .files
            .keys()
            .map(|k| std::fs::metadata(tmp.path().join(&spec.name).join(k)).unwrap().len())
            .sum();
        println!(
            "cpu {:<24} {:>2} × {}×{} {:>6.2} s {:>6.1} MB",
            spec.name,
            spec.cameras,
            spec.width,
            spec.height,
            start.elapsed().as_secs_f64(),
            bytes as f64 / 1e6
        );
    }
}

/// The shader compiles and its bindings validate on wgpu's noop device (no GPU): a WGSL that
/// does not compile never lands.
#[test]
fn wgpu_renderer_compiles() {
    let runner = parallaxcraft_gpu::runner::noop().unwrap();
    let spec = shrunk("corridor", 16, 12);
    let built = catalog::build(&spec).unwrap();
    let shot = &built.shots[0];
    let camera = shot.lens.camera(shot.width, shot.height).unwrap();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    parallaxcraft_synth::gpu::render(&runner, &built.scene, &camera, &shot.pose, 0, 1, &cancel).unwrap();
}

/// The analytic truth of a box-on-plane scene (`truth.json` boxes and ground, the manifest's
/// volume; pxc-wk92) is the rendered scene inside its volume: each camera's rendered depth,
/// measured as a result against that truth by the depth measure of `parallaxcraft-eval`, is
/// valid and correct almost everywhere, with no false prediction. A scene with other geometry
/// (the fisheye room) states no dense truth. Catches a wrong volume, a box left out of the truth,
/// or a backdrop inside the volume, which would make the dense development study measure against
/// the wrong surface.
#[test]
fn box_scenes_have_analytic_dense_truth_that_matches_the_render() {
    use parallaxcraft_eval::align::Alignment;
    use parallaxcraft_eval::depth::{Image, ResultMap, Rules, SurfaceTruth, View, measure};
    use parallaxcraft_eval::orientation::DepthImage;

    let tmp = tempfile::tempdir().unwrap();
    for name in ["object", "plane"] {
        let spec = shrunk(name, 96, 72);
        let generated = generate(&spec, &tmp.path().join(name)).unwrap();
        let manifest = generated.fixture(name, name);
        let (g, d) = (manifest.geometry.clone().unwrap(), manifest.depth.clone().unwrap());
        let fixture = Fixture::open(&manifest, tmp.path()).unwrap();
        let truth = fixture.truth().unwrap();
        let scene = truth.scene.clone().unwrap();
        let raw: parallaxcraft_eval::truth::SynthTruth =
            serde_json::from_slice(&std::fs::read(tmp.path().join(name).join("truth.json")).unwrap())
                .unwrap();
        let depths: Vec<DepthImage> = raw
            .cameras
            .iter()
            .map(|c| {
                DepthImage::parse(&std::fs::read(tmp.path().join(name).join(&c.depth)).unwrap()).unwrap()
            })
            .collect();
        let valid: Vec<Vec<bool>> =
            depths.iter().map(|m| m.z.iter().map(|z| z.is_finite()).collect()).collect();
        let images: Vec<Image<'_>> = truth
            .cameras
            .iter()
            .zip(&depths)
            .zip(&valid)
            .map(|((c, m), v)| Image {
                truth: c,
                maps: vec![ResultMap {
                    view: View::of_truth(c, 0),
                    width: m.width,
                    height: m.height,
                    depth: &m.z,
                    valid: v,
                }],
            })
            .collect();
        let identity = Alignment {
            scale: 1.0,
            rotation: nalgebra::UnitQuaternion::identity(),
            translation: nalgebra::Vector3::zeros(),
            conditioning: 1.0,
            used: Vec::new(),
        };
        let rules = Rules {
            volume: [g.volume_min, g.volume_max],
            jump: d.jump,
            error_limit: d.error_limit,
            margin: d.margin,
        };
        let v = measure(&images, SurfaceTruth::Scene(&scene), &identity, d.level, &rules, &[]);
        assert!(v["known_surface_samples"] > 1000.0, "{name}: {v:?}");
        assert!(v["valid_share"] > 0.995 && v["correct_share"] > 0.99, "{name}: {v:?}");
        assert!(v.get("false_share").copied().unwrap_or(0.0) < 0.005, "{name}: {v:?}");
    }
    let spec = shrunk("fisheye-full-field", 96, 72);
    let generated = generate(&spec, &tmp.path().join("ff")).unwrap();
    assert!(generated.dense.is_none() && generated.fixture("ff", "ff").geometry.is_none());
}
