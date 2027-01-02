//! Tier-0 cases of C3 (MVP-C3) on the real job system:
//!
//! - the viewer's read of an orientation (pxc-n6q): `orientation.points` and the product row,
//!   on an orientation snapshot published here;
//! - reconstruction and adjustment as chains of segments (plans/fv/jobs.md §4.3), on the tiny
//!   corner scene of `parallaxcraft-synth` (C1 and C2 real). The method cases, and the
//!   bit-for-bit equality of a chain with the one-call engine, are in `parallaxcraft-sfm`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_client::{EngineClient, Query, Status};
use parallaxcraft_engine::harness::{StageHarness, publish_product_snapshot};
use parallaxcraft_engine::{Execution, InProcessClient};
use parallaxcraft_jobs::JobState;
use parallaxcraft_pipeline::stages::c02_match::{read_matches, read_matches_table};
use parallaxcraft_pipeline::stages::c03_orient::read_waiting;
use parallaxcraft_types::ContentHash;

use super::jobs::stop_once;
use super::published;

/// The first page gives each camera at its centre with the axes of its pose; the next pages
/// join to every tie point in order; a component that is not there and a product that is not a
/// published orientation are refused; the product row names the component the view shows.
#[test]
fn orientation_points_give_cameras_then_tie_points() {
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let turn = UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1);
    let component = super::c04::component(&turn, 40);
    let header = super::c04::snapshot(&h, &[(0, component.clone())]);
    publish_product_snapshot(h.engine_mut(), "orientation", header, "test-orientation").unwrap();
    let project = h.engine().project().path().to_path_buf();
    let mut c = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };
    let ask = |c: &mut InProcessClient, component, from| {
        c.query(Query::OrientationPoints {
            project: project.clone(),
            orientation: header.to_hex(),
            component,
            from,
            limit: 7,
            colouring: None,
        })
    };

    let first = ask(&mut c, None, None);
    assert_eq!(first.status, Status::Ok, "{:?}", first.reasons);
    assert_eq!((first.component, first.tie_points.len()), (Some(0), 0));
    assert_eq!(first.cameras.len(), component.poses.len());
    for (cam, pose) in first.cameras.iter().zip(&component.poses) {
        let centre = pose.centre();
        assert!((Vector3::from(cam.centre) - centre).norm() < 1e-12);
        for (k, axis) in [Vector3::x(), Vector3::y(), Vector3::z()].iter().enumerate() {
            let want = pose.camera_to_scene(axis) - centre;
            assert!((Vector3::from(cam.axes[k]) - want).norm() < 1e-12, "axis {k}");
        }
        // The snapshot's calibration has no focal length: no frustum extent.
        assert_eq!(cam.half_extent, None);
    }
    let (mut points, mut from) = (Vec::new(), first.next);
    while let Some(f) = from {
        let r = ask(&mut c, Some(0), Some(f));
        assert_eq!(r.status, Status::Ok, "{:?}", r.reasons);
        assert!(r.cameras.is_empty());
        points.extend(r.tie_points);
        from = r.next;
    }
    assert_eq!(points, component.points);

    assert_eq!(ask(&mut c, Some(5), None).status, Status::Refused);
    let rows = c.query(Query::ProductsList { project: project.clone() }).products;
    let row = rows.iter().find(|r| r.header == header.to_hex()).unwrap();
    assert_eq!(row.settings.get("shown_component").map(String::as_str), Some("0"));
    assert_eq!(row.settings.get("status").map(String::as_str), Some("complete"));
    let r = c.query(Query::OrientationPoints {
        project,
        orientation: "cd".repeat(32),
        component: None,
        from: None,
        limit: 7,
        colouring: None,
    });
    assert_eq!(r.status, Status::Refused, "not a published orientation");
}

/// C1 and C2 on the photos of `photos` in a new project in `dir`: the harness and the reads of
/// C3. C2 detects at full size (the scene is small).
fn upstream(dir: &Path, photos: &Path) -> (StageHarness, [(&'static str, ContentHash); 2]) {
    let mut h = StageHarness::new(dir).unwrap();
    h.add_source(photos).unwrap();
    let state = h.run("c01", &[]).unwrap();
    let list = published(&state, "c01").unwrap();
    let state = h.run_with_params("c02", &[("c01", list)], &[("size", "full")]).unwrap();
    let matches = published(&state, "c02").unwrap();
    (h, [("c01", list), ("c02", matches)])
}

/// The number of segments of each chain of C3, and the attempts of each segment that ended.
fn chains(state: &JobState) -> (BTreeMap<String, u32>, Vec<(String, usize)>) {
    let mut segments: BTreeMap<String, u32> = BTreeMap::new();
    let mut ended = Vec::new();
    for t in state.tasks.values().filter(|t| !t.superseded) {
        let Some(s) = &t.spec.segment else { continue };
        let n = segments.entry(s.chain.clone()).or_default();
        *n = (*n).max(s.index);
        let attempts = state.attempts.values().filter(|a| a.task == t.spec.id && a.end.is_some()).count();
        ended.push((t.spec.id.as_str().to_string(), attempts));
    }
    ended.sort();
    (segments, ended)
}

/// The resume case of sparse §5.6 (`nonconverged_adjustment_is_never_complete`: "resume after an
/// interrupted segment") at the stage: a stop after an adjustment segment committed
/// `continue` and before the next segment was added. The reopened job adds that segment once,
/// from the committed state, and C3 publishes the product of a run with no stop, with the same
/// chains; no segment runs twice.
#[test]
fn orientation_resumes_after_a_stop_between_segments() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    std::fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 3).unwrap();
    // With every term free the end sequence of these few views does not settle in its first
    // round, so its chain has two segments or more (asserted below). Four views settled in one
    // after pxc-oa57 (C2's refinement of the starts), three or five in two with either guided
    // search and without guided matching.
    let terms = [("terms", "f,cx,cy,k1,k2,k3,k4,p1,p2,p3,p4,b1,b2")];

    let (mut h, reads) = upstream(&tmp.path().join("plain"), &photos);
    let plain = h.run_with_params("c03", &reads, &terms).unwrap();
    let expected = published(&plain, "c03").ok_or_else(|| format!("{:?}", plain.stages)).unwrap();
    let (segments, ended) = chains(&plain);
    assert!(segments.contains_key("reconstruct-0"), "{segments:?}");
    assert!(segments.get("adjust-0").is_some_and(|n| *n >= 2), "{segments:?}");
    assert!(ended.iter().all(|(_, n)| *n == 1), "{ended:?}");

    let (mut h, again) = upstream(&tmp.path().join("stopped"), &photos);
    assert_eq!(again, reads, "the same reads");
    let job = h.start_with_params("c03", &reads, None, &terms).unwrap();
    h.set_stops(Some(stop_once("records segment_added")));
    let stopped = h.finish(job);
    assert!(stopped.is_err(), "the run stopped before an addition: {stopped:?}");
    let mut h = h.reopen().unwrap();
    let state = h.finish(job).unwrap();
    assert_eq!(published(&state, "c03"), Some(expected), "{:?}", state.stages);
    assert_eq!(chains(&state), (segments, ended), "the same chains, each segment ran once");
}

/// The candidate matches of an image with no calibration start (sparse §5.5 "Images with no
/// calibration start"), read by C3 from the real product of C2: each carries the waiting image's
/// own key point and the selected track at its match in the other image. Where that track also
/// observes the waiting image at the same location the pixels agree; a swapped pair end or a
/// wrong feature index gives another key point.
#[test]
fn a_waiting_image_reads_its_candidate_matches_on_the_tracks() {
    let tmp = tempfile::tempdir().unwrap();
    let photos = tmp.path().join("photos");
    std::fs::create_dir(&photos).unwrap();
    parallaxcraft_synth::corner::corner_photos(&photos, 4).unwrap();
    let (h, [_, (_, matches)]) = upstream(&tmp.path().join("p"), &photos);
    let store = h.engine().project().store();
    let m = read_matches(store, &matches).unwrap();
    // The second image: the end b of its pair with the first, a of the others.
    let image = m.tracks.header.images[1].image;
    let table = read_matches_table(store, &matches).unwrap();
    let waiting = read_waiting(store, &table, &BTreeSet::from([image])).unwrap();
    let [w] = waiting.as_slice() else { panic!("{waiting:?}") };
    assert_eq!(w.image, image);
    assert!(w.matches.windows(2).all(|p| (p[0].0, p[0].3) < (p[1].0, p[1].3)), "ascending, each once");
    let own: BTreeMap<(u32, u32), [f64; 2]> = m
        .tracks
        .observations
        .iter()
        .filter(|o| o.image == 1)
        .map(|o| ((o.track, o.location), [f64::from(o.x), f64::from(o.y)]))
        .collect();
    let mut agree = 0;
    for &(location, pixel, scale, track) in &w.matches {
        assert!(m.selection.selected[track as usize] && scale > 0.0);
        if let Some(p) = own.get(&(track, location)) {
            assert!((p[0] - pixel[0]).abs() < 1e-4 && (p[1] - pixel[1]).abs() < 1e-4, "{p:?} {pixel:?}");
            agree += 1;
        }
    }
    assert!(agree * 2 > w.matches.len(), "{agree} of {} on the tracks of the image", w.matches.len());
}

/// An orientation with stored review records of known values (M1-10, pxc-ruj0): one component of
/// three cameras on one sensor; image 2 is the bad camera; f and k1 are strongly correlated and
/// the radial profile carries the warning. The tie point `k` has the largest error `k` px.
fn review_snapshot(h: &mut StageHarness) -> ContentHash {
    use parallaxcraft_artifact::NameRule;
    use parallaxcraft_artifact::orientation::{
        COMPONENT_KIND, Calibration, CalibrationReview, Camera, Component, ComponentReview, CovarianceRecord,
        GroupReview, NotOriented, REVIEW_KIND, RadialBin, RadialProfile, ResidualGrid, Residuals, Review,
        SolveRecord, TiePoint, UnfitLens,
    };
    use parallaxcraft_artifact::product::{ItemTally, ProductContent, RoleHash};
    use parallaxcraft_pipeline::stage::{Names, put_json};
    use parallaxcraft_types::sensor::{EffectiveTermState, FrameTerm, FrameTermStates, FrameTerms};
    use parallaxcraft_types::{FrameStatus, ImageId, LocalId, Pose, SensorId, SolutionStatus};

    let terms = FrameTerms { f: 1000.0, k1: -0.05, ..FrameTerms::default() };
    let component = Component {
        id: LocalId(0),
        frame: FrameStatus::ScaleNotKnown,
        reference: ImageId(1),
        scale_image: Some(ImageId(3)),
        settled: true,
        cameras: (1..=3)
            .map(|i| Camera {
                image: ImageId(i),
                content: "ab".repeat(32).parse().unwrap(),
                sensor: SensorId(1),
                width: 800,
                height: 600,
                pose: Pose::identity(),
                principal: [0.0, 0.0],
                focal: 0.0,
                features: None,
            })
            .collect(),
        calibrations: vec![Calibration {
            sensor: SensorId(1),
            model: Default::default(),
            width: 800,
            height: 600,
            terms,
            valid_radius: 2000.0,
            covers_image: true,
        }],
        points: (1..=10u32)
            .map(|k| TiePoint {
                track: k,
                x: [f64::from(k), 0.0, 5.0],
                support: (1..=u64::from(2 + k % 2)).map(ImageId).collect(),
                solved: vec![],
                max_error_px: f64::from(k),
                max_error_normalised: f64::from(k) / 2.0,
                angle_deg: 10.0,
                mean_scale: 1.5,
                uncertainty_ratio: (k <= 8).then(|| f64::from(k) * 10.0),
                uncertainty_capped: k == 8,
                locations: vec![],
                others: vec![],
                added: vec![],
            })
            .collect(),
        continued: None,
    };
    let residuals =
        |rms: f64| Residuals { count: 100, rms_px: rms, max_px: 3.0 * rms, ..Residuals::default() };
    let mut covariance = vec![0.0; 36];
    for (k, v) in [1e-6, 4e-6, 1e-6, 0.01, 0.04, 0.01].iter().enumerate() {
        covariance[k * 6 + k] = *v;
    }
    let review = Review {
        components: vec![ComponentReview {
            id: LocalId(0),
            group: 0,
            start: None,
            residuals: residuals(0.6),
            cameras: [(1, 0.3, covariance), (2, 1.5, vec![]), (3, 0.5, vec![])]
                .into_iter()
                .map(|(i, rms, pose_covariance)| parallaxcraft_artifact::orientation::CameraReview {
                    image: ImageId(i),
                    tie_points: 100,
                    residuals: residuals(rms),
                    pose_covariance,
                    from_base: false,
                })
                .collect(),
            rank_ratio: 1e-3,
            rank_method: "factorisation".into(),
            tie_points: 10,
            covariance: Ok(CovarianceRecord {
                datum: "inner_minimum_trace".into(),
                reference: None,
                scale_image: None,
                reason: None,
                datum_ratio: 0.5,
                scaled: true,
            }),
        }],
        groups: vec![GroupReview {
            components: vec![LocalId(0)],
            images: (1..=4).map(ImageId).collect(),
            failure: None,
            solves: vec![SolveRecord {
                round: 1,
                stop: "converged".into(),
                iterations: 7,
                accepted: 7,
                start_cost: 2.0,
                final_cost: 1.0,
                sigma0_squared: Some(1.2),
                degrees_of_freedom: 400,
                sigma0_approximate: false,
                loss: "least_squares".into(),
                loss_scale: None,
                kinds: vec![],
                rejected_before: 0,
                rejected_normalised: 0,
                rejected_cap: 0,
                reduced: "factored".into(),
                inner_solves: 0,
                inner_iterations: 0,
                inner_limited: 0,
                inner_failed: 0,
                cuts: 0,
            }],
            calibrations: vec![CalibrationReview {
                sensor: SensorId(1),
                terms,
                saved: FrameTermStates::default(),
                effective: FrameTerm::ALL
                    .iter()
                    .map(|&t| {
                        let e = match t {
                            FrameTerm::F | FrameTerm::K1 => EffectiveTermState::Estimated,
                            FrameTerm::Cx => EffectiveTermState::HeldNotObservable,
                            _ if FrameTerm::default_state(t)
                                == parallaxcraft_types::sensor::TermState::Free =>
                            {
                                EffectiveTermState::NotAdjustedObservabilityNotEstablished
                            }
                            _ => EffectiveTermState::FixedByDefault,
                        };
                        (t, e)
                    })
                    .collect(),
                sigma: vec![(FrameTerm::F, 0.8), (FrameTerm::K1, 0.002)],
                correlation: vec![1.0, 0.95, 0.95, 1.0],
                position_sigma_px: None,
                residual_grid: ResidualGrid {
                    columns: 2,
                    rows: 1,
                    cells: vec![[0.1, 0.0, 5.0], [0.0, 0.0, 0.0]],
                },
                radial: RadialProfile {
                    bins: vec![RadialBin {
                        radius_px: 400.0,
                        mean_px: 0.4,
                        standard_error_px: 0.05,
                        rms_px: 0.6,
                        tangential_rms_px: 0.3,
                        count: 80,
                    }],
                    unexplained: true,
                },
                unfit: Some(UnfitLens {
                    frame_closure: 0.2,
                    fisheye_closure: 0.8,
                    fisheye_f: 101.0,
                    pairs: 55,
                    off_deg: 14.8,
                }),
            }],
            tie_points: None,
        }],
        not_oriented: vec![NotOriented { image: ImageId(4), reason: "no_verified_pairs".into() }],
        parameters: vec![],
        links: None,
        continuation: None,
        partition: None,
        extension: None,
        verify_again: None,
    };
    let store = h.engine().project().store();
    let scope = parallaxcraft_store::TempScope::new("test", "snapshot").unwrap();
    let mut content = ProductContent {
        product: "orientation".into(),
        product_version: 1,
        payloads: vec![
            RoleHash {
                role: "component:0".into(),
                hash: put_json(store, &scope, COMPONENT_KIND, &component, &Names::NONE).unwrap(),
            },
            RoleHash {
                role: "review".into(),
                hash: put_json(store, &scope, REVIEW_KIND, &review, &Names::NONE).unwrap(),
            },
        ],
        inputs: vec![],
        frame: None,
        defines: vec![],
        solution_status: SolutionStatus::Partial,
        usable: Default::default(),
        items: ItemTally { planned: 0, with_result: 0, missing: Default::default() },
        limits: vec![],
    };
    content.normalise();
    let (_, bytes) = content.encode().unwrap();
    let header = h.put(&bytes, NameRule::Container).unwrap();
    publish_product_snapshot(h.engine_mut(), "orientation", header, "test-orientation").unwrap();
    header
}

/// The review queries read the stored records (M1-10, pxc-ruj0): the calibration with its free,
/// fixed and held terms, the strong correlation and the radial warning; the camera table sorted
/// by the engine with the bad camera first and a missing precision last, never 0; a tie-point
/// value's histogram over every point, the count a shown range keeps (the totals do not move),
/// and a value that is not stored is "not available"; the coloured tie-point pages give only
/// the shown points, with their indices and values.
#[test]
fn orientation_review_queries_read_the_stored_records() {
    use parallaxcraft_commands::review::{CameraSort, PointColouring, PointValue, TiePointColour};
    let tmp = tempfile::tempdir().unwrap();
    let mut h = StageHarness::new(tmp.path()).unwrap();
    let header = review_snapshot(&mut h);
    let project = h.engine().project().path().to_path_buf();
    let orientation = header.to_hex();
    let mut c = InProcessClient { node: "test".into(), execution: Execution::Threads { slots: 1 } };

    let r = c.query(Query::OrientationReview {
        project: project.clone(),
        orientation: orientation.clone(),
        component: None,
    });
    assert_eq!(r.status, Status::Ok, "{:?}", r.reasons);
    let v = r.review.unwrap();
    assert_eq!((v.component, v.cameras, v.tie_points, v.not_oriented), (0, 3, 10, 1));
    assert!(v.frame.contains("scale not known"), "{}", v.frame);
    assert_eq!(v.solve.as_ref().and_then(|s| s.sigma0_squared), Some(1.2));
    let s = &v.sensors[0];
    let group = |t: &str| s.terms.iter().find(|r| r.term == t).map(|r| (r.group.as_str(), r.sigma)).unwrap();
    assert_eq!(group("f"), ("free", Some(0.8)));
    assert_eq!(group("cx"), ("held", None));
    assert_eq!(group("k4"), ("fixed", None));
    assert_eq!(s.strong, vec![("f".to_string(), "k1".to_string(), 0.95)]);
    assert!(
        s.radial_warning.as_deref().is_some_and(|w| w.contains("radial pattern")),
        "{:?}",
        s.radial_warning
    );
    assert!(
        s.model_warning.as_deref().is_some_and(|w| w.contains("fisheye") && w.contains("15°")),
        "{:?}",
        s.model_warning
    );
    assert_eq!(s.position_sigma_px, None, "not stored: not available, never 0");
    // The distortion of k1 −0.05 pulls the corners in: the profile ends below zero.
    assert!(s.distortion_profile.last().is_some_and(|p| p[1] < -1.0), "{:?}", s.distortion_profile);

    let cameras = |c: &mut InProcessClient, sort, descending, from, limit| {
        c.query(Query::OrientationCameras {
            project: project.clone(),
            orientation: orientation.clone(),
            component: Some(0),
            sort,
            descending,
            from,
            limit,
        })
    };
    let r = cameras(&mut c, CameraSort::RmsPx, true, None, 2);
    assert_eq!(r.status, Status::Ok, "{:?}", r.reasons);
    assert_eq!(r.camera_rows.iter().map(|r| r.image).collect::<Vec<_>>(), [2, 3]);
    assert_eq!((r.camera_total, r.next.as_deref()), (Some(3), Some("2")));
    let rest = cameras(&mut c, CameraSort::RmsPx, true, r.next, 2);
    assert_eq!(rest.camera_rows.iter().map(|r| r.image).collect::<Vec<_>>(), [1]);
    assert_eq!(rest.next, None);
    // Image 1 alone has a stored covariance: first in either direction, the others not available.
    for descending in [false, true] {
        let r = cameras(&mut c, CameraSort::PositionSigma, descending, None, 10);
        let rows: Vec<_> = r.camera_rows.iter().map(|r| (r.image, r.position_sigma)).collect();
        assert_eq!(rows, [(1, Some(0.2)), (2, None), (3, None)], "descending {descending}");
    }
    let r = cameras(&mut c, CameraSort::RotationSigma, false, None, 10);
    assert!((r.camera_rows[0].rotation_sigma_deg.unwrap() - 2e-3f64.to_degrees()).abs() < 1e-12);

    let quality = |c: &mut InProcessClient, value, min: Option<&str>| {
        c.query(Query::OrientationQuality {
            project: project.clone(),
            orientation: orientation.clone(),
            component: None,
            value,
            min: min.map(str::to_string),
            max: None,
            bins: Some(9),
        })
    };
    let q = quality(&mut c, PointValue::MaxErrorPx, Some("7.5")).quality.unwrap();
    assert_eq!((q.total, q.with_value, q.not_available, q.shown), (10, 10, 0, 3));
    assert_eq!((q.low, q.high, q.bins.iter().sum::<u64>()), (Some(1.0), Some(10.0), 10));
    assert_eq!(q.bins, [1, 1, 1, 1, 1, 1, 1, 1, 2]);
    assert!(q.percentiles.contains(&("p50".to_string(), 6.0)), "{:?}", q.percentiles);
    assert_eq!(q.unit, "px");
    let q = quality(&mut c, PointValue::Images, None).quality.unwrap();
    assert_eq!((q.low, q.high, q.shown), (Some(2.0), Some(3.0), 10));
    // Points 9 and 10 have no ratio: not available, never 0, and never in a range.
    let q = quality(&mut c, PointValue::UncertaintyRatio, Some("1")).quality.unwrap();
    assert_eq!((q.with_value, q.not_available, q.shown, q.low, q.capped), (8, 2, 8, Some(10.0), 1));
    assert!(q.not_available_reason.is_some());
    assert_eq!(quality(&mut c, PointValue::MaxErrorPx, Some("x")).status, Status::Refused);

    let page = c.query(Query::OrientationPoints {
        project: project.clone(),
        orientation: orientation.clone(),
        component: None,
        from: Some("0".into()),
        limit: 6,
        colouring: Some(PointColouring {
            value: TiePointColour::Value(PointValue::MaxErrorPx),
            min: Some("4".into()),
            max: None,
        }),
    });
    assert_eq!(page.status, Status::Ok, "{:?}", page.reasons);
    assert_eq!(page.tie_point_ids, [3, 4, 5]);
    assert_eq!(page.point_values, [Some(4.0), Some(5.0), Some(6.0)]);
    assert_eq!(page.tie_points.len(), 3);
    assert_eq!(page.next.as_deref(), Some("6"));
    assert_eq!(page.colour_scale, Some([1.0, 10.0]));
}

/// A continued orientation (plans/fv/sparse.md §5.5 "Continuing an orientation") on the real
/// job system: with no published orientation `continue` gives what `new` gives; the corner
/// scene oriented from four photos is the base of a run on six. Under
/// `keep` the base's cameras and calibration are the product's bit for bit and the added photos
/// are oriented on them (the product converged on a kept base); `keep` again on the same inputs
/// gives the same product; the automatic box of C4 keeps the base box's axes (`axes` = `kept`);
/// `adjust` continues from the same base, reuses its reconstruction chains, adjusts every image
/// and clears the limit; a run with
/// nothing new publishes its base again; `partition` = `on` cuts the targets only and keeps the
/// base, the sub-model review mode is refused; a base whose feature sets all changed is refused
/// (`base_not_usable`), never a new start.
#[test]
fn a_continued_orientation_orients_added_photos_on_its_base() {
    use parallaxcraft_jobs::AttemptEnd;
    use parallaxcraft_pipeline::stages::c03_orient::{continued, read_orientation};

    let tmp = tempfile::tempdir().unwrap();
    let all = tmp.path().join("all");
    std::fs::create_dir(&all).unwrap();
    parallaxcraft_synth::corner::corner_photos(&all, 6).unwrap();
    let (first, added) = (tmp.path().join("first"), tmp.path().join("added"));
    for (dir, photos) in [(&first, &[1, 2, 3, 4][..]), (&added, &[0, 5][..])] {
        std::fs::create_dir(dir).unwrap();
        for k in photos {
            let name = format!("corner_{k}.jpg");
            std::fs::copy(all.join(&name), dir.join(&name)).unwrap();
        }
    }
    let mut h = StageHarness::new(&tmp.path().join("p")).unwrap();
    let upstream = |h: &mut StageHarness, size: &str| {
        let list = published(&h.run("c01", &[]).unwrap(), "c01").unwrap();
        let state = h.run_with_params("c02", &[("c01", list)], &[("size", size)]).unwrap();
        [("c01", list), ("c02", published(&state, "c02").unwrap())]
    };
    let box_of = |h: &mut StageHarness, orientation: ContentHash, params: &[(&str, &str)]| {
        let state = h.run_with_params("c04", &[("c03", orientation)], params).unwrap();
        let value = published(&state, "c04").unwrap();
        parallaxcraft_pipeline::stages::c04_model_frame::read_state(h.engine().project().store(), &value)
            .unwrap()
            .volume
    };
    let continued_run = |h: &mut StageHarness, reads: &[(&str, ContentHash)], base: &str| {
        let state = h.run_with_params("c03", reads, &[("start", "continue"), ("base", base)]).unwrap();
        published(&state, "c03").ok_or_else(|| format!("{:?} {:?}", state.stages, state.pause)).unwrap()
    };

    h.add_source(&first).unwrap();
    let reads = upstream(&mut h, "full");
    let base = continued_run(&mut h, &reads, "keep");
    assert_eq!(published(&h.run("c03", &reads).unwrap(), "c03"), Some(base), "no base: the product of new");
    let store = h.engine().project().store();
    let (_, base_components, _) = read_orientation(store, &base).unwrap();
    let [b] = base_components.as_slice() else { panic!("one base component: {base_components:?}") };
    assert_eq!(b.cameras.len(), 4);
    assert!(b.cameras.iter().all(|k| k.features.is_some()));

    h.add_source(&added).unwrap();
    let reads = upstream(&mut h, "full");
    let keep = continued_run(&mut h, &reads, "keep");
    let store = h.engine().project().store();
    let (content, components, review) = read_orientation(store, &keep).unwrap();
    let c = review.continuation.as_ref().unwrap();
    assert_eq!((c.base, c.mode.as_str(), c.kept.len()), (base, "keep", 4), "{c:?}");
    assert_eq!(c.targets.iter().filter(|(_, why)| why == "added").count(), 2, "{c:?}");
    assert!(content.inputs.iter().any(|r| r.role == continued::BASE_ROLE && r.hash == base));
    assert!(content.limits.iter().any(|l| l.code == continued::KEPT_BASE), "{:?}", content.limits);
    let [k] = components.as_slice() else { panic!("one component: {components:?}") };
    assert_eq!(k.cameras.len(), 6, "the added photos are oriented");
    for cam in &b.cameras {
        assert_eq!(k.cameras.iter().find(|x| x.image == cam.image), Some(cam), "a kept camera is the base's");
    }
    assert_eq!(k.calibrations, b.calibrations, "the kept calibration is the base's");
    let on = k.continued.as_ref().unwrap();
    assert_eq!((on.base_component, on.kept_cameras.len()), (b.id, 4));
    // Its frame is the base component's: the frame pair names the base (pxc-eegv).
    assert_eq!(on.frame, parallaxcraft_types::ContentRef { payload: base, local: b.id });
    assert!(on.kept_points > 0 && on.scoped_failure.is_none(), "{on:?}");
    for p in k.points.iter().filter(|p| p.support.iter().all(|i| on.kept_cameras.contains(i))) {
        assert_eq!(p.locations.len(), p.support.len());
    }
    let kept_reviews = review.components[0].cameras.iter().filter(|r| r.from_base).count();
    assert_eq!(kept_reviews, 4, "the kept cameras keep the base's review records");

    let (before, after) = (box_of(&mut h, base, &[]), box_of(&mut h, keep, &[]));
    assert_eq!(before.axes, after.axes, "the model frame does not turn");
    assert_ne!(before.half_extents, after.half_extents, "new extents from the points");
    assert_ne!(box_of(&mut h, keep, &[("axes", "new")]).axes, before.axes, "axes from the points again");

    assert_eq!(continued_run(&mut h, &reads, "keep"), keep, "keep again: the same product");
    // A continued orientation is cut on its targets only (M2-09): the two added photos are one
    // part on the kept base, whose cameras stay the base's.
    let state = h.run_with_params("c03", &reads, &[("start", "continue"), ("partition", "on")]).unwrap();
    let on = published(&state, "c03").expect("partition = on continues");
    let (_, components, review) = read_orientation(h.engine().project().store(), &on).unwrap();
    assert_eq!(review.continuation.as_ref().map(|c| c.base), Some(base));
    let [k] = components.as_slice() else { panic!("one component: {components:?}") };
    assert_eq!(k.cameras.len(), 6);
    for cam in &b.cameras {
        assert_eq!(k.cameras.iter().find(|x| x.image == cam.image), Some(cam), "a kept camera is the base's");
    }
    let state = h.run_with_params("c03", &reads, &[("start", "continue"), ("base", "adjust")]).unwrap();
    let adjust = published(&state, "c03").unwrap();
    let ran: Vec<&str> = state
        .tasks
        .values()
        .filter(|t| state.attempts.values().any(|a| a.task == t.spec.id))
        .map(|t| t.spec.id.as_str())
        .collect();
    assert!(!ran.iter().any(|t| t.contains("plan") || t.contains("reconstruct")), "{ran:?}");
    assert!(ran.iter().any(|t| t.contains("adjust")), "{ran:?}");
    let store = h.engine().project().store();
    let (content, components, review) = read_orientation(store, &adjust).unwrap();
    let c = review.continuation.as_ref().unwrap();
    assert_eq!((c.base, c.mode.as_str()), (base, "adjust"), "the same base as keep");
    assert!(!content.limits.iter().any(|l| l.code == continued::KEPT_BASE), "{:?}", content.limits);
    assert!(components.iter().all(|k| k.continued.is_none()));
    assert_eq!(components.iter().map(|k| k.cameras.len()).sum::<usize>(), 6);
    assert_eq!(continued_run(&mut h, &reads, "keep"), adjust, "nothing new: the base stays");

    // A continued orientation has no sub-model review mode (M2-09).
    let refused = h.run_with_params("c03", &reads, &[("start", "continue"), ("global_adjustment", "off")]);
    assert!(refused.as_ref().map_or(true, |s| published(s, "c03").is_none()));
    assert!(format!("{refused:?}").contains("has no sub-model review mode"), "{refused:?}");

    // Features of another size: no base camera can be kept.
    let reads = upstream(&mut h, "1/2");
    let state = h.run_with_params("c03", &reads, &[("start", "continue")]).unwrap();
    assert!(published(&state, "c03").is_none());
    assert!(
        state.attempts.values().any(|a| matches!(&a.end, Some(AttemptEnd::Error { code, detail })
            if code == continued::BASE_NOT_USABLE && detail.contains("feature_set_changed"))),
        "{:?}",
        state.attempts.values().map(|a| &a.end).collect::<Vec<_>>()
    );
}
