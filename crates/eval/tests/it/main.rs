//! Tier-0 tests of the evaluator (bead `pxc-qz7`, part 7): the alignment, the fixture reader,
//! and the records. The nightly `phone-28` frame is tier 1 and ignored here.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_eval::accuracy;
use parallaxcraft_eval::align::{AlignError, CameraPair, align};
use parallaxcraft_eval::cases::{MEASURE_CASES, PHONE28_CHECKS};
use parallaxcraft_eval::fixture::{Fixture, FixtureError};
use parallaxcraft_eval::manifest::{self, AlignmentSpec, Datum, FitFamily, Manifest, Threshold};
use parallaxcraft_eval::nightly;
use parallaxcraft_eval::record::{self, State};
use parallaxcraft_types::Pose;

mod c09_bench;
mod t_surf_0_phase2;

fn repo() -> PathBuf {
    Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..")
}

fn spec(fit: FitFamily, anchors: &[&str]) -> AlignmentSpec {
    let datum = match fit {
        FitFamily::Similarity => Datum::Free,
        FitFamily::Rigid => Datum::ScaleFixed,
        FitFamily::None => Datum::Fixed,
    };
    AlignmentSpec {
        datum,
        fit,
        anchors: anchors.iter().map(|s| s.to_string()).collect(),
        conditioning_limit: 1e-3,
        min_cameras: 3,
    }
}

/// Six truth cameras with no symmetry: various centres, each looking somewhere else.
fn truth_cameras() -> Vec<(String, Pose)> {
    (0..6)
        .map(|i| {
            let a = f64::from(i);
            let rotation = UnitQuaternion::from_euler_angles(0.3 * a - 0.7, 0.2 * a * a - 0.4, 1.1 * a);
            let centre = Vector3::new(3.0 * a.cos() + 0.4 * a, 2.0 * (0.7 * a).sin(), 1.0 + 0.3 * a);
            (format!("cam{i}"), Pose::from_centre(rotation, &centre))
        })
        .collect()
}

/// The result frame of a planted map X_t = s·Q·X_r + b: X_r = Qᵀ(X_t − b)/s, R_r = R_t·Q.
fn planted(s: f64, q: &UnitQuaternion<f64>, b: &Vector3<f64>, truth: &Pose) -> Pose {
    let centre = q.inverse() * (truth.centre() - b) / s;
    Pose::from_centre(truth.rotation * q, &centre)
}

fn pairs(truth: &[(String, Pose)], result: impl Fn(&Pose) -> Option<Pose>) -> Vec<CameraPair> {
    truth
        .iter()
        .map(|(label, pose)| CameraPair {
            label: label.clone(),
            truth: *pose,
            result: result(pose),
            weight: 1.0,
        })
        .collect()
}

#[test]
fn alignment_is_one_proper_fit_or_a_typed_failure() {
    let truth = truth_cameras();
    let q = UnitQuaternion::from_euler_angles(0.4, -1.2, 2.5);
    let b = Vector3::new(10.0, -3.0, 0.5);

    // Case: a planted similarity is recovered, and the errors after it are zero.
    let fit =
        align(&pairs(&truth, |t| Some(planted(2.5, &q, &b, t))), &spec(FitFamily::Similarity, &["cam0"]))
            .unwrap();
    assert!((fit.scale - 2.5).abs() < 1e-9, "scale {}", fit.scale);
    assert!(fit.rotation.angle_to(&q) < 1e-9 && (fit.translation - b).norm() < 1e-9);
    for (label, t) in &truth {
        let e = fit.camera_error(t, &planted(2.5, &q, &b, t));
        assert!(e.centre < 1e-9 && e.rotation < 1e-9, "{label}: {e:?}");
    }

    // Case: a rigid fit never takes another scale: a result at scale 2.5 keeps its error.
    let rigid =
        align(&pairs(&truth, |t| Some(planted(2.5, &q, &b, t))), &spec(FitFamily::Rigid, &[])).unwrap();
    assert_eq!(rigid.scale, 1.0);
    assert!(truth.iter().any(|(_, t)| rigid.camera_error(t, &planted(2.5, &q, &b, t)).centre > 0.1));

    // Case: no reflection. Mirrored centres with the true orientations (a nadir block that
    // mirrors): the rotation comes from the orientations, stays proper, and the centre errors
    // show the mirror instead of a reflection hiding it.
    let mirror = |t: &Pose| {
        let c = t.centre();
        Some(Pose::from_centre(t.rotation, &Vector3::new(c.x, -c.y, c.z)))
    };
    let mirrored = align(&pairs(&truth, mirror), &spec(FitFamily::Similarity, &[])).unwrap();
    assert!((mirrored.rotation.to_rotation_matrix().matrix().determinant() - 1.0).abs() < 1e-12);
    let worst = truth
        .iter()
        .map(|(_, t)| mirrored.camera_error(t, &mirror(t).unwrap_or(*t)).centre)
        .fold(0.0, f64::max);
    assert!(worst > 0.5, "a mirrored block must not align: worst centre error {worst}");

    // Degenerate sets fail with their reason, and no aligned value.
    let all_at_one_point = |t: &Pose| Some(Pose::from_centre(t.rotation, &Vector3::new(1.0, 2.0, 3.0)));
    let only = |n: usize| move |t: &Pose| truth_cameras().iter().take(n).any(|(_, p)| p == t).then_some(*t);
    let reversed = |t: &Pose| Some(Pose::from_centre(t.rotation, &(-t.centre())));
    let scrambled = |t: &Pose| {
        // Each result orientation turned by a different large rotation: no common Q.
        let i = truth_cameras().iter().position(|(_, p)| p == t).unwrap_or(0) as f64;
        Some(Pose::from_centre(
            t.rotation * UnitQuaternion::from_euler_angles(2.0 * i, -1.3 * i, 0.9 * i),
            &t.centre(),
        ))
    };
    type Case = (&'static str, Vec<CameraPair>, AlignmentSpec, fn(&AlignError) -> bool);
    let cases: Vec<Case> = vec![
        (
            "missing anchor",
            pairs(&truth, only(5)),
            spec(FitFamily::Similarity, &["cam5"]),
            |e| matches!(e, AlignError::MissingAnchor(a) if a == "cam5"),
        ),
        ("too few", pairs(&truth, only(2)), spec(FitFamily::Similarity, &[]), |e| {
            matches!(e, AlignError::TooFew { found: 2, needed: 3 })
        }),
        ("no spread", pairs(&truth, all_at_one_point), spec(FitFamily::Similarity, &[]), |e| {
            matches!(e, AlignError::NoSpread)
        }),
        (
            "negative scale",
            pairs(&truth, reversed),
            spec(FitFamily::Similarity, &[]),
            |e| matches!(e, AlignError::NonPositiveScale(s) if *s < 0.0),
        ),
        ("badly conditioned rotations", pairs(&truth, scrambled), spec(FitFamily::Similarity, &[]), |e| {
            matches!(e, AlignError::Conditioning { .. })
        }),
    ];
    for (name, pairs, spec, expected) in cases {
        let spec =
            AlignmentSpec { conditioning_limit: if name.starts_with("badly") { 1.0 } else { 1e-3 }, ..spec };
        let result = align(&pairs, &spec);
        assert!(matches!(&result, Err(e) if expected(e)), "{name}: {result:?}");
    }
}

/// A tiny frozen-style fixture in `dir`: two photos, a truth file, and its SHA-256 list.
fn tiny_fixture(dir: &Path) -> Manifest {
    let set = dir.join("tiny");
    fs::create_dir_all(set.join("photos/sub")).unwrap();
    fs::write(set.join("photos/a.jpg"), b"\xff\xd8 not really a jpeg a").unwrap();
    fs::write(set.join("photos/sub/b.JPG"), b"\xff\xd8 not really a jpeg b").unwrap();
    fs::write(set.join("photos/notes.txt"), b"not an image").unwrap();
    let truth = r#"{"units": "m", "f_px": 100.0, "size": [64, 48], "cameras": {
        "a": {"local": [0, 0, 5], "right": [1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, -1]}},
        "targets": {"T1": {"local": [0.5, 0.25, 0]}}}"#;
    fs::write(set.join("truth.json"), truth).unwrap();
    fs::write(set.join("marker_projections.csv"), "marker,photo,u,v\r\nT1,a,42.0,19.0\r\n").unwrap();
    write_sums(&set);
    let text = r#"
schema = 1
name = "tiny"
root = "tiny"
licence = "test"
origin = "test"
used_for_tuning = false
checksums = { file = "SHA256SUMS", algorithm = "sha256" }
input = { photos = "photos", variant = "test", not_eligible = [] }
truth = { provenance = "rendered", uncertainty = "exact", file = "truth.json", format = "local_axes", marker_projections = "marker_projections.csv" }
alignment = { datum = "free", fit = "similarity", conditioning_limit = 1e-3, min_cameras = 3 }
budget = { machine = "any", hours = 0.1 }
thresholds = { "orientation.centre_error" = { max = 0.01, source = "test" } }
"#;
    Manifest::parse(text, "tiny").unwrap()
}

fn write_sums(set: &Path) {
    use sha2::{Digest, Sha256};
    let mut lines = String::new();
    for p in ["marker_projections.csv", "photos/a.jpg", "photos/notes.txt", "photos/sub/b.JPG", "truth.json"]
    {
        let hash: String =
            Sha256::digest(fs::read(set.join(p)).unwrap()).iter().map(|b| format!("{b:02x}")).collect();
        lines.push_str(&format!("{hash}  {p}\n"));
    }
    fs::write(set.join("SHA256SUMS"), lines).unwrap();
}

#[test]
fn fixture_reader_checks_bytes_and_keeps_truth_out_of_the_pipeline() {
    let tmp = tempfile::tempdir().unwrap();
    let manifest = tiny_fixture(tmp.path());

    // The pipeline view: the input folder and its eligible images, nothing else.
    let fixture = Fixture::open(&manifest, tmp.path()).unwrap();
    let input = fixture.pipeline_input();
    assert_eq!(input.eligible, ["a.jpg", "sub/b.JPG"]);
    for name in ["truth.json", "marker_projections.csv", "SHA256SUMS"] {
        assert!(!input.photos.join(name).exists(), "{name} reached the pipeline view");
    }

    // The truth, converted once: y down (−up), pixels −0.5. The camera at z = 5 looks down
    // with "up" = +y, so +y in the world is up in the image (smaller v).
    let truth = fixture.truth().unwrap();
    let camera = &truth.cameras[0];
    assert_eq!(camera.photo.as_deref(), Some("a.jpg"));
    let p = camera.pose.scene_to_camera(&Vector3::new(0.5, 0.25, 0.0));
    assert!((p - Vector3::new(0.5, -0.25, 5.0)).norm() < 1e-12, "{p}");
    assert_eq!(truth.marker_pixels[0].pixel, [41.5, 18.5]);

    // One changed byte is refused: failed, not run.
    let photo = tmp.path().join("tiny/photos/a.jpg");
    let mut bytes = fs::read(&photo).unwrap();
    bytes[3] ^= 1;
    fs::write(&photo, &bytes).unwrap();
    let changed = Fixture::open(&manifest, tmp.path()).unwrap_err();
    assert!(matches!(&changed, FixtureError::Changed { path, .. } if path == "photos/a.jpg"), "{changed}");
    assert!(matches!(changed.state(), State::Failed { .. }));

    // A Git LFS pointer in place of a photo is "fixture not fetched": not run, not a decode error.
    fs::write(&photo, "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 3\n").unwrap();
    let pointer = Fixture::open(&manifest, tmp.path()).unwrap_err();
    assert!(matches!(pointer, FixtureError::NotFetched { .. }), "{pointer}");
    assert!(matches!(pointer.state(), State::NotRun { .. }));

    // A manifest whose truth lies in the input folder is refused before any run.
    let leak = toml::to_string(&Manifest {
        truth: parallaxcraft_eval::manifest::TruthSpec {
            file: Some("photos/truth.json".into()),
            ..manifest.truth.clone()
        },
        ..manifest.clone()
    })
    .unwrap();
    let refused = Manifest::parse(&leak, "tiny").unwrap_err();
    assert!(refused.to_string().contains("inside the input folder"), "{refused}");

    // The committed manifests all load, and none puts truth or comparison in the input folder.
    let names: Vec<_> = manifest::load_all(&repo()).unwrap().into_iter().map(|m| m.name).collect();
    assert_eq!(
        names,
        [
            "blendedmvs-dev",
            "blendedmvs-eval",
            "phone-28",
            "phone-42-checker",
            "subsurfacegeorobo-20m",
            "synthetic-aerial",
            "synthetic-object",
            "synthetic-reference",
            "synthetic-ring24"
        ]
    );

    // A committed fixture with masks has one for each eligible photo under the name its runs
    // import (eval runs once looked for another name and ran synthetic-object unmasked).
    for m in manifest::load_all(&repo()).unwrap().iter().filter(|m| m.input.masks.is_some()) {
        let input = Fixture::open(m, &repo()).unwrap().pipeline_input();
        let (folder, pattern) = input.mask_import().unwrap();
        for photo in &input.eligible {
            let stem = std::path::Path::new(photo).file_stem().unwrap().to_str().unwrap();
            let mask = folder.join(pattern.replace("{filename}", stem));
            assert!(mask.is_file(), "{}: no mask {}", m.name, mask.display());
        }
    }

    // The committed tier 2R table reads, and each frozen row carries every value and margin
    // (a hand edit that drops one would leave the row not run at the M1 exit).
    let table = parallaxcraft_eval::tier2r::load(&repo()).unwrap();
    for row in table.rows.iter().filter(|r| r.state == parallaxcraft_eval::tier2r::RowState::Frozen) {
        assert!(row.measures.iter().all(|m| m.reference.is_some() && m.margin.is_some()), "{}", row.id);
    }
}

/// A public set that is not downloaded is "not run" with its cause, never a pass; and a
/// manifest of one cannot drop the statements of its truth.
#[test]
fn public_set_without_its_download_is_not_run() {
    let tmp = tempfile::tempdir().unwrap();
    let manifest = manifest::load_named(&repo(), "blendedmvs-eval").unwrap();
    let missing = Fixture::open_in(&manifest, &repo(), tmp.path()).unwrap_err();
    assert!(matches!(&missing, FixtureError::NotFetched { why: "missing", .. }), "{missing}");
    assert!(matches!(missing.state(), State::NotRun { .. }));

    let mut silent = manifest.clone();
    silent.truth.units = None;
    let text = toml::to_string(&silent).unwrap();
    let refused = Manifest::parse(&text, "blendedmvs-eval").unwrap_err();
    assert!(refused.to_string().contains("units"), "{refused}");
}

#[test]
fn absent_measure_reads_not_run() {
    let tmp = tempfile::tempdir().unwrap();
    let manifest = tiny_fixture(tmp.path());
    let fixture = Fixture::open(&manifest, tmp.path());

    // Every slot without a measure is "not run", never passed, with its stage in the reason.
    for case in MEASURE_CASES.iter().filter(|c| c.measure.is_none()) {
        let r = accuracy::evaluate(case, "tiny", Some(&fixture), None);
        assert!(matches!(&r.state, State::NotRun { reason } if reason.contains(case.stage)), "{r:?}");
    }
    // A fixture with no manifest is not run too.
    let r = accuracy::evaluate(&MEASURE_CASES[0], "absent", None, None);
    assert!(matches!(r.state, State::NotRun { .. }));

    // Values: no threshold is "reported" (never passed); a threshold judges.
    let values = BTreeMap::from([("centre_error".to_string(), 0.02), ("rotation_error".to_string(), 0.001)]);
    assert_eq!(record::judge("orientation", &values, &BTreeMap::new()).0, State::Reported);
    let (state, used) = record::judge("orientation", &values, &manifest.thresholds);
    assert!(matches!(state, State::Failed { .. }) && used.len() == 1, "{state:?}");
    let bar = BTreeMap::from([(
        "orientation.centre_error".to_string(),
        Threshold { max: Some(0.05), min: None, source: "t".into() },
    )]);
    assert_eq!(record::judge("orientation", &values, &bar).0, State::Passed);
    let nan = BTreeMap::from([("centre_error".to_string(), f64::NAN)]);
    assert!(matches!(record::judge("orientation", &nan, &bar).0, State::Failed { .. }), "NaN never passes");
    let undefined = BTreeMap::from([("rotation_error".to_string(), 0.001)]);
    assert!(
        matches!(record::judge("orientation", &undefined, &bar).0, State::Failed { .. }),
        "a missing value never passes"
    );

    // The nightly frame with no run: every product check is not run, and the report lists each.
    let records = nightly::evaluate_phone28(&fixture, None);
    assert_eq!(records.len(), PHONE28_CHECKS.len() + 1);
    assert!(records.iter().all(|r| matches!(r.state, State::NotRun { .. })));
    let report = record::report("t", &records);
    assert!(records.iter().all(|r| report.contains(&format!("- `{}`:", r.check))));
}

/// The nightly frame (tier 1): `phone-28` through the current graph. A stage that added its
/// product check passes or reports it; the check of a stage that has not is "not run".
#[test]
#[ignore = "tier 1: phone-28 end to end, nightly"]
fn nightly_phone28_frame() {
    let tmp = tempfile::tempdir().unwrap();
    let records = nightly::run_phone28(&repo(), tmp.path()).unwrap();
    // The report is the run's evidence (the numbers of each check): print it before judging.
    eprintln!("{}", std::fs::read_to_string(tmp.path().join("report.md")).unwrap_or_default());
    assert_eq!(records[0].state, State::Reported, "{:?}", records[0]);
    for (check, r) in PHONE28_CHECKS.iter().zip(&records[1..]) {
        if check.check.is_some() {
            assert!(matches!(r.state, State::Passed | State::Reported) && !r.values.is_empty(), "{r:#?}");
        } else {
            assert!(matches!(r.state, State::NotRun { .. }), "{r:#?}");
        }
    }
    assert!(tmp.path().join("report.md").is_file());
}

/// The plan-view orthomosaic benchmark (tier 1; plans/fv/evaluation.md §8.4): the fixture's
/// photos through two requests of the current graph (C1 to C4, then the mapped box, frame, depth,
/// mesh, decimation, and the mosaic), measured against the ideal image of the known scene. With
/// no bar (D23) the record is reported; a mosaic along another direction fails it. The record
/// stores the run inputs the evaluator made.
fn orthomosaic_benchmark(name: &str) {
    let tmp = tempfile::tempdir().unwrap();
    let repo = repo();
    let fixture = Fixture::open(&manifest::load_named(&repo, name).unwrap(), &repo).unwrap();
    let bench = parallaxcraft_eval::ortho_bench::run(&repo, &fixture, tmp.path()).unwrap();
    let case = MEASURE_CASES.iter().find(|c| c.id == "orthomosaic").unwrap();
    let record = accuracy::evaluate(case, name, Some(&Ok(fixture)), Some(Ok(&bench.run)));
    eprintln!("{name}: {:.0} s, inputs {:?}\n{record:#?}", bench.run.seconds, bench.inputs);
    assert_eq!(record.state, State::Reported, "{record:#?}");
    let v = &record.values;
    assert!(v["measured_tiles"] > 0.0 && v.contains_key("shift_median"), "{v:?}");
}

#[test]
#[ignore = "tier 1: synthetic-aerial, two requests through C10"]
fn orthomosaic_benchmark_synthetic_aerial() {
    orthomosaic_benchmark("synthetic-aerial");
}

#[test]
#[ignore = "tier 1: synthetic-reference, two requests through C10"]
fn orthomosaic_benchmark_synthetic_reference() {
    orthomosaic_benchmark("synthetic-reference");
}

/// The height field (M5-03; dense §5.11): `synthetic-aerial` through depth, the dense cloud and
/// the mesh step as a height field along the world's up axis, once per cell rule (tier 1). Each
/// rule makes a surface, leaves less than half the cells without data, and puts the vertices
/// away from the box edges within two cells of the known heights (median); the numbers of both
/// rules are printed, for the choice of the default.
#[test]
#[ignore = "tier 1: synthetic-aerial, three requests through C8 as a height field"]
fn height_field_benchmark_synthetic_aerial() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = repo();
    let fixture = Fixture::open(&manifest::load_named(&repo, "synthetic-aerial").unwrap(), &repo).unwrap();
    let rules = parallaxcraft_eval::height_bench::run(&repo, &fixture, tmp.path()).unwrap();
    for (rule, v) in &rules {
        eprintln!("height field, cell rule {rule}: {v:#?}");
    }
    for (rule, v) in &rules {
        assert!(v["faces"] > 0.0 && v["empty_share"] < 0.5, "{rule}: {v:?}");
        assert!(v["vertical_median_abs"] <= 2.0 * v["cell_size_truth"], "{rule}: {v:?}");
    }
}

/// The depth (MVP-C5) and dense cloud (MVP-C6) measures on `synthetic-ring24` (tier 1): the
/// photos through the current graph, then both measures of that one run, reported with no bar.
#[test]
#[ignore = "tier 1: synthetic-ring24 through the graph"]
fn depth_and_cloud_measures_synthetic_ring24() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = repo();
    let fixture = Fixture::open(&manifest::load_named(&repo, "synthetic-ring24").unwrap(), &repo).unwrap();
    let run = nightly::run_graph(&repo, &fixture.pipeline_input().photos, tmp.path()).unwrap();
    let fixture = Ok(fixture);
    for id in ["depth", "dense_cloud"] {
        let case = MEASURE_CASES.iter().find(|c| c.id == id).unwrap();
        let record = accuracy::evaluate(case, "synthetic-ring24", Some(&fixture), Some(Ok(&run)));
        eprintln!("{id}: run {:.0} s\n{record:#?}", run.seconds);
        assert_eq!(record.state, State::Reported, "{record:#?}");
        let key = if id == "depth" { "correct_share" } else { "f_score" };
        assert!(record.values.contains_key(key), "{:?}", record.values);
    }
}

/// `keep_detail_filter_keeps_thin_part` (tier 1; plans/fv/dense.md §5.10 and its test table;
/// pxc-diy0): `synthetic-reference` through C5 at the default size, once with the default filter
/// ("keep detail") and once with the filter off, each a cold run, measured by the depth measure
/// with the manifest's thin regions: two walls 0.08 m thick, and a 0.1 m pole that is reported
/// only (under what the estimation resolves at 1/2). The default meets the manifest's
/// completeness on each wall, and the filter removes no connected thin part: on each wall at
/// least 0.9 times the correct share of the run with the filter off (both stated in the manifest
/// before the first run). Catches an island rule or a vote that deletes thin structures. The GPU
/// cuts of large views are bit for bit the whole layout
/// (`gpu_propagation_cut_to_small_limits_gives_the_same_estimate`) and the filter runs on whole
/// maps, so a tile border changes nothing here; the borders of a fisheye image's virtual views
/// need a fisheye scene with a thin part (not yet).
#[test]
#[ignore = "tier 1: synthetic-reference through C5, twice"]
fn keep_detail_filter_keeps_thin_part() {
    let tmp = tempfile::tempdir().unwrap();
    let repo = repo();
    let name = "synthetic-reference";
    let fixture = Fixture::open(&manifest::load_named(&repo, name).unwrap(), &repo).unwrap();
    let photos = fixture.pipeline_input().photos;
    let fixture = Ok(fixture);
    let case = MEASURE_CASES.iter().find(|c| c.id == "depth").unwrap();
    let run = |filter: Option<&str>, work: &Path| {
        let params: BTreeMap<String, toml::Table> = filter
            .map(|f| {
                BTreeMap::from([("depth".to_string(), toml::Table::from_iter([("filter".into(), f.into())]))])
            })
            .unwrap_or_default();
        let options = nightly::GraphOptions {
            last_kind: Some("depth"),
            params: Some(&params),
            masks: None,
            gpu: Some("auto"),
            camera_model: None,
        };
        let out = nightly::run_graph_ended(&repo, &photos, work, &options).unwrap();
        let record = accuracy::evaluate(case, name, Some(&fixture), Some(Ok(&out)));
        eprintln!("filter {}: run {:.0} s\n{:#?}", filter.unwrap_or("default"), out.seconds, record.values);
        record
    };
    let kept = run(None, &tmp.path().join("default"));
    let off = run(Some("off"), &tmp.path().join("off"));
    assert_eq!(kept.state, State::Passed, "the walls' completeness: {kept:#?}");
    for wall in ["wall_south", "wall_east"] {
        let value =
            |r: &record::Record, v: &str| r.values.get(&format!("{wall}.{v}")).copied().unwrap_or(f64::NAN);
        assert!(value(&off, "known_surface_samples") > 1000.0, "{wall}: {:?}", off.values);
        let (k, o) = (value(&kept, "correct_share"), value(&off, "correct_share"));
        assert!(k >= 0.9 * o, "{wall}: keep detail {k} against off {o}");
    }
}

/// The board truth of `phone-42-checker` (tier 1, bead pxc-5vuf): the photos through the current
/// graph, then every check of `board::BOARD_CHECKS`, each with its values. `PXC_CHECKER_WORK`
/// keeps the run in that folder; with `PXC_CHECKER_REUSE=1` a kept run is checked again.
#[test]
#[ignore = "tier 1: phone-42-checker through the graph, the board truth"]
fn board_truth_phone42_checker() {
    use parallaxcraft_eval::board;
    use parallaxcraft_eval::cases::Measured;

    let tmp = tempfile::tempdir().unwrap();
    let work = std::env::var_os("PXC_CHECKER_WORK").map_or_else(|| tmp.path().to_path_buf(), PathBuf::from);
    let reuse = std::env::var_os("PXC_CHECKER_REUSE").is_some();
    let (run, checks) = board::run_tier1(&repo(), &work, reuse).unwrap();
    eprintln!("phone-42-checker: run {:.0} s, status {:?}", run.seconds, run.result.status);
    for (id, measured) in &checks {
        match measured {
            Measured::Values(v) => {
                for (k, x) in v {
                    eprintln!("{id}.{k} = {x:.4}");
                }
            }
            other => eprintln!("{id}: {other:?}"),
        }
    }
    let keys = [
        ("board_orientation", "planarity_rms_mm"),
        ("board_orientation", "f_rel_diff"),
        ("board_depth", "error_mm_p50"),
        ("board_cloud", "board_rms_mm"),
        // The surface by area: its share of the board is reported also when it is 0 (C8 leaves
        // the board out today, pxc-qojm), so the test fails only when C8 has no surface.
        ("board_surface", "board_area_share"),
    ];
    for (id, key) in keys {
        assert!(matches!(&checks[id], Measured::Values(v) if v.contains_key(key)), "{id}: {:?}", checks[id]);
    }
}

/// The same-input rows (bead pxc-ybtu, D39): our stages C5 to C10 on the reference run's input to
/// each, measured against the reference's output. Tier 1, by hand: `PXC_PSX_FILES` names the
/// reference project's `.files` folder (local only), `PXC_SAME_INPUT_OUT` the folder of
/// `run.json`; the project is made in it and deleted at the end. Run in release with the GPU:
/// `cargo test --release -p parallaxcraft-eval --test it same_input -- --ignored --nocapture`.
/// With `PXC_SAME_INPUT_KEEP` set the run stops after the C8 rows and keeps its project for
/// [`same_input_c08_replay`]. `PXC_SAME_INPUT_ONLY=c06` stops after the C6 rows;
/// `PXC_SAME_INPUT_C06_TRIALS` adds C6 rows with other step parameters, on the CPU (pxc-5x1m).
#[test]
#[ignore = "tier 1: needs the local reference project and the GPU, minutes"]
fn same_input_rows_on_phone28() {
    use parallaxcraft_eval::same_input;
    let reference = PathBuf::from(std::env::var("PXC_PSX_FILES").expect("PXC_PSX_FILES"));
    let out = PathBuf::from(std::env::var("PXC_SAME_INPUT_OUT").expect("PXC_SAME_INPUT_OUT"));
    let work = out.join("project");
    // `PXC_SAME_INPUT_SET`: another photo set with a reference project (the C10 rows).
    let set = std::env::var("PXC_SAME_INPUT_SET").unwrap_or_else(|_| "phone-28".into());
    let options = same_input::Options {
        reference,
        photos: repo().join("fixtures").join(&set).join("photos"),
        work: work.clone(),
        size: std::env::var("PXC_SAME_INPUT_SIZE").unwrap_or_else(|_| "1/2".into()),
        exports: (set == "phone-28")
            .then(|| (repo().join("fixtures/phone-28/reference-run/exports"), set.clone())),
        only: std::env::var("PXC_SAME_INPUT_ONLY").ok(),
        through_c08: std::env::var_os("PXC_SAME_INPUT_KEEP").is_some(),
        // `name:key=value,key=value;name2:…` (`name:` alone: the defaults on the CPU).
        c06_trials: std::env::var("PXC_SAME_INPUT_C06_TRIALS")
            .unwrap_or_default()
            .split(';')
            .filter(|t| !t.is_empty())
            .map(|t| {
                let (name, rest) = t.split_once(':').unwrap_or((t, ""));
                let params = rest
                    .split(',')
                    .filter_map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
                    .collect();
                (name.to_string(), params)
            })
            .collect(),
        c05_params: Vec::new(),
    };
    let result = same_input::run(&options);
    if !options.through_c08 {
        let _ = fs::remove_dir_all(&work);
    }
    let report = result.unwrap();
    let text = serde_json::to_string_pretty(&report).unwrap();
    fs::write(out.join("run.json"), &text).unwrap();
    println!("{text}");
}

/// C8 alone on the project that [`same_input_rows_on_phone28`] kept (`PXC_SAME_INPUT_KEEP`) in
/// `PXC_SAME_INPUT_OUT`, on the reference's depth maps of its `run.json` (or on our own,
/// `PXC_C08_INPUT=ours`), at the thresholds of
/// `PXC_C08_THRESHOLDS` (default `2`), with the GPU unless `PXC_C08_GPU=off`; the rows go to
/// `replay.json` there. Seconds per trial of
/// the method's values; delete the folder when done.
#[test]
#[ignore = "tier 1: needs a kept same-input project"]
fn same_input_c08_replay() {
    use parallaxcraft_eval::same_input;
    let reference = PathBuf::from(std::env::var("PXC_PSX_FILES").expect("PXC_PSX_FILES"));
    let out = PathBuf::from(std::env::var("PXC_SAME_INPUT_OUT").expect("PXC_SAME_INPUT_OUT"));
    // Not the whole report: a measure with no value (NaN) is written as null.
    let kept: serde_json::Value = serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    // `PXC_C08_INPUT=ours`: our own C5 maps of the run instead (the control).
    let input = std::env::var("PXC_C08_INPUT").unwrap_or_else(|_| "depth".into());
    let depth = kept["snapshots"][input.as_str()].as_str().unwrap().parse().unwrap();
    let gpu = match std::env::var("PXC_C08_GPU").as_deref() {
        Ok("off") => parallaxcraft_gpu::GpuSetting::Off,
        _ => parallaxcraft_gpu::GpuSetting::Auto,
    };
    let thresholds = std::env::var("PXC_C08_THRESHOLDS").unwrap_or_else(|_| "2".into());
    let thresholds: Vec<&str> = thresholds.split(',').collect();
    let report = same_input::c08_replay(&reference, &out.join("project"), depth, &thresholds, gpu).unwrap();
    let text = serde_json::to_string_pretty(&report).unwrap();
    fs::write(out.join("replay.json"), &text).unwrap();
    println!("{text}");
}
