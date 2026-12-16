//! The similarity fit of two reconstructions: truth with outliers, the rank test on its seven
//! degrees of freedom, the held-out rule on disjoint sets, and no mirror solution.

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_geometry::similarity::{
    self, Evidence, LinkDecision, Shared, Similarity, SimilarityFit, SimilarityParams,
};

use crate::uniform;

fn point(key: u64, a: Vector3<f64>, t: &Similarity, sd: f64) -> Shared {
    Shared {
        key,
        evidence: Evidence::Point { a, b: t.apply(&a), covariance: Matrix3::identity() * (sd * sd) },
    }
}

fn camera(key: u64, centre: Vector3<f64>, rotation: UnitQuaternion<f64>, t: &Similarity) -> [Shared; 2] {
    // R_B = R_A Qᵀ.
    [
        Shared { key, evidence: Evidence::Centre { a: centre, b: t.apply(&centre), sd: 0.01 } },
        Shared {
            key,
            evidence: Evidence::Rotation { a: rotation, b: rotation * t.rotation.inverse(), sd: 0.001 },
        },
    ]
}

fn close(fit: &SimilarityFit, truth: &Similarity) -> bool {
    match fit {
        SimilarityFit::Fitted { transform, .. } => {
            (transform.scale / truth.scale - 1.0).abs() < 1e-9
                && transform.rotation.angle_to(&truth.rotation) < 1e-9
                && (transform.translation - truth.translation).norm() < 1e-8
        }
        _ => false,
    }
}

pub fn cases() {
    let mut s = Sampler::new(51);
    let params = SimilarityParams::default();
    let truth = Similarity {
        scale: 2.7,
        rotation: UnitQuaternion::from_euler_angles(0.3, -0.5, 1.1),
        translation: Vector3::new(4.0, -2.0, 10.0),
    };
    let rnd =
        |s: &mut Sampler| Vector3::new(uniform(s, -5.0, 5.0), uniform(s, -5.0, 5.0), uniform(s, -2.0, 2.0));

    // Shared points with 25 % gross outliers: the truth, the outliers out.
    let mut items: Vec<Shared> = (0..40).map(|k| point(k, rnd(&mut s), &truth, 0.01)).collect();
    for item in items.iter_mut().step_by(4) {
        if let Evidence::Point { b, .. } = &mut item.evidence {
            *b += Vector3::new(uniform(&mut s, 1.0, 3.0), uniform(&mut s, -3.0, -1.0), 2.0);
        }
    }
    let fit = similarity::fit(&items, &params);
    assert!(close(&fit, &truth), "{fit:?}");
    if let SimilarityFit::Fitted { inliers, .. } = &fit {
        assert_eq!(inliers.len(), 30);
        assert!(inliers.iter().all(|i| i % 4 != 0));
    }

    // Camera centres on one straight line (a tunnel) do not fix the rotation about it: not
    // determined. With the shared camera rotations the joint fit is determined and true.
    let line = |k: u64| Vector3::new(f64::from(k as u32) * 0.7, 0.0, 0.0);
    let rot = |k: u64| UnitQuaternion::from_euler_angles(0.1 * k as f64, 0.2, -0.3);
    let centres: Vec<Shared> = (0..8).map(|k| camera(k, line(k), rot(k), &truth)[0]).collect();
    assert!(matches!(similarity::fit(&centres, &params), SimilarityFit::NotDetermined { .. }));
    let both: Vec<Shared> = (0..8).flat_map(|k| camera(k, line(k), rot(k), &truth)).collect();
    let fit = similarity::fit(&both, &params);
    assert!(close(&fit, &truth), "{fit:?}");
    // Points on one line: not determined; one camera alone: no scale.
    let points: Vec<Shared> = (0..10).map(|k| point(k, line(k), &truth, 0.01)).collect();
    assert!(matches!(similarity::fit(&points, &params), SimilarityFit::NotDetermined { .. }));
    let one = camera(0, line(1), rot(1), &truth);
    assert!(!matches!(similarity::fit(&one, &params), SimilarityFit::Fitted { .. }));
    // Points on one plane, well spread: determined.
    let flat: Vec<Shared> = (0..12)
        .map(|k| {
            point(k, Vector3::new(uniform(&mut s, -4.0, 4.0), uniform(&mut s, -4.0, 4.0), 0.0), &truth, 0.01)
        })
        .collect();
    assert!(close(&similarity::fit(&flat, &params), &truth));

    // The held-out rule: fit and check sets of one true link accept it.
    let fit_set: Vec<Shared> = (0..10).map(|k| point(k, rnd(&mut s), &truth, 0.01)).collect();
    let check_set: Vec<Shared> = (100..110).map(|k| point(k, rnd(&mut s), &truth, 0.01)).collect();
    assert!(matches!(
        similarity::fit_and_check(&fit_set, &check_set, &params),
        LinkDecision::Accepted { .. }
    ));
    // A false link whose fit set is consistent by itself (a repeated structure: another
    // transform) is not explained by the held-out tracks: rejected.
    let other = Similarity {
        scale: 2.7,
        rotation: UnitQuaternion::from_euler_angles(0.3, -0.5, 1.4),
        translation: Vector3::new(4.0, -1.0, 10.0),
    };
    let false_fit: Vec<Shared> = (0..10).map(|k| point(k, rnd(&mut s), &other, 0.01)).collect();
    assert!(matches!(
        similarity::fit_and_check(&false_fit, &check_set, &params),
        LinkDecision::Rejected { reason: "held_out_not_explained", .. }
    ));
    // Fit and check sets that share a key, or too few held-out items: unresolved.
    let shared_key: Vec<Shared> = (9..15).map(|k| point(k, rnd(&mut s), &truth, 0.01)).collect();
    assert!(matches!(
        similarity::fit_and_check(&fit_set, &shared_key, &params),
        LinkDecision::Unresolved { .. }
    ));
    assert!(matches!(
        similarity::fit_and_check(&fit_set, &check_set[..3], &params),
        LinkDecision::Unresolved { .. }
    ));

    // A mirrored frame: no similarity with det +1 explains it, so no accepted link.
    let mirror = |x: &Vector3<f64>| truth.apply(&Vector3::new(x.x, x.y, -x.z));
    let mirrored = |k: u64, a: Vector3<f64>| Shared {
        key: k,
        evidence: Evidence::Point { a, b: mirror(&a), covariance: Matrix3::identity() * 1e-4 },
    };
    let m_fit: Vec<Shared> = (0..15).map(|k| mirrored(k, rnd(&mut s))).collect();
    let m_check: Vec<Shared> = (100..110).map(|k| mirrored(k, rnd(&mut s))).collect();
    assert!(!matches!(similarity::fit_and_check(&m_fit, &m_check, &params), LinkDecision::Accepted { .. }));
}

/// All transforms of a loop of frames solved together (sparse §5.5 "Merge with care", M2-09):
/// four frames with known maps into frame 0, edges around the loop and one across it, each with
/// its own evidence (points; one edge with cameras on a line); a start with wrong scales and
/// rotations. The joint solution recovers every map, explains every true edge, and does not
/// explain a false edge whose own evidence fits another transform.
pub fn joint_cases() {
    let mut s = Sampler::new(77);
    let params = SimilarityParams::default();
    let truth = [
        Similarity { scale: 1.0, rotation: UnitQuaternion::identity(), translation: Vector3::zeros() },
        Similarity {
            scale: 0.6,
            rotation: UnitQuaternion::from_euler_angles(0.2, 0.1, -0.4),
            translation: Vector3::new(8.0, 1.0, -2.0),
        },
        Similarity {
            scale: 1.9,
            rotation: UnitQuaternion::from_euler_angles(-0.3, 0.5, 2.0),
            translation: Vector3::new(9.0, 9.0, 1.0),
        },
        Similarity {
            scale: 3.1,
            rotation: UnitQuaternion::from_euler_angles(0.0, -0.2, 3.0),
            translation: Vector3::new(-1.0, 8.0, 0.5),
        },
    ];
    // An edge's evidence: points of frame a (the root frame through truth[a]⁻¹), noise 0.002 in b.
    let edge = |s: &mut Sampler, a: usize, b: usize, key: u64, n: usize| -> Vec<Shared> {
        let rel = similarity::relative(&truth[a], &truth[b]);
        (0..n as u64)
            .map(|k| {
                let xa = Vector3::new(uniform(s, -5.0, 5.0), uniform(s, -5.0, 5.0), uniform(s, -1.0, 1.0));
                let noise = Vector3::new(uniform(s, -1.0, 1.0), uniform(s, -1.0, 1.0), uniform(s, -1.0, 1.0));
                Shared {
                    key: key + k,
                    evidence: Evidence::Point {
                        a: xa,
                        b: rel.apply(&xa) + noise * 0.002,
                        covariance: Matrix3::identity() * 4e-6,
                    },
                }
            })
            .collect()
    };
    let e01 = edge(&mut s, 0, 1, 0, 20);
    let e12 = edge(&mut s, 1, 2, 100, 20);
    let e02 = edge(&mut s, 0, 2, 300, 20);
    // Frames 2 and 3 share only cameras along a line, with their rotations.
    let rel23 = similarity::relative(&truth[2], &truth[3]);
    let e23: Vec<Shared> = (0..8u64)
        .flat_map(|k| {
            camera(
                200 + k,
                Vector3::new(0.7 * k as f64, 0.0, 0.0),
                UnitQuaternion::from_euler_angles(0.1 * k as f64, 0.2, -0.3),
                &rel23,
            )
        })
        .collect();
    let e30 = edge(&mut s, 3, 0, 400, 20);
    let edges = [
        similarity::JointEdge { a: 0, b: 1, evidence: &e01 },
        similarity::JointEdge { a: 1, b: 2, evidence: &e12 },
        similarity::JointEdge { a: 2, b: 3, evidence: &e23 },
        similarity::JointEdge { a: 3, b: 0, evidence: &e30 },
        similarity::JointEdge { a: 0, b: 2, evidence: &e02 },
    ];
    // Maps into frame 0 from the truth, each off in scale (×1.3) and rotation (5°).
    let off = UnitQuaternion::from_euler_angles(0.05, -0.06, 0.04);
    let start: Vec<Similarity> = truth
        .iter()
        .map(|t| {
            let to0 = similarity::relative(t, &truth[0]);
            Similarity { scale: to0.scale * 1.3, rotation: off * to0.rotation, translation: to0.translation }
        })
        .collect();
    let solved = similarity::joint(&start, 0, &edges, &params).expect("a joint solution");
    for (k, t) in truth.iter().enumerate() {
        let got = &solved.transforms[k];
        let want = similarity::relative(t, &truth[0]);
        assert!(
            (got.scale / want.scale - 1.0).abs() < 1e-3,
            "frame {k}: scale {} for {}",
            got.scale,
            want.scale
        );
        assert!(got.rotation.angle_to(&want.rotation) < 1e-3, "frame {k}: rotation");
        assert!((got.translation - want.translation).norm() < 1e-2, "frame {k}: translation");
    }
    for e in &edges {
        let rel = similarity::relative(&solved.transforms[e.a], &solved.transforms[e.b]);
        let h = similarity::held_out(&rel, e.evidence, &params);
        assert_eq!(h.explained, h.count, "edge {}-{}", e.a, e.b);
    }
    // A false edge 1-3 (a repeated structure: another transform) is not explained by the joint
    // solution of the true edges.
    let wrong =
        Similarity { scale: 1.0, rotation: UnitQuaternion::from_euler_angles(0.0, 0.0, 0.3), ..truth[3] };
    let rel = similarity::relative(&truth[1], &wrong);
    let false13: Vec<Shared> = (0..20u64)
        .map(|k| {
            let xa = Vector3::new(uniform(&mut s, -5.0, 5.0), uniform(&mut s, -5.0, 5.0), 0.0);
            Shared {
                key: 500 + k,
                evidence: Evidence::Point {
                    a: xa,
                    b: rel.apply(&xa),
                    covariance: Matrix3::identity() * 4e-6,
                },
            }
        })
        .collect();
    let joint13 = similarity::relative(&solved.transforms[1], &solved.transforms[3]);
    let h = similarity::held_out(&joint13, &false13, &params);
    assert!((h.explained as f64) < params.held_out_share * h.count as f64, "{h:?}");
}
