//! `frame_from_work_volume_recovers_known_rotation`, the tier-0 cases (plans/fv/sparse.md §5.5):
//! each case guards a way in which "up" or the frame could be wrong or unstable. The scenes are
//! tiny and made here; no stage runs.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_types::{Pose, Similarity};

use super::*;

/// A deterministic generator (xorshift64*), so that no scene needs a crate or a file.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// Random points whose scatter is exactly diagonal (every point comes with its mirror images in
/// the three coordinate planes) with the spread `s` along the scene axes, about the origin.
fn cloud(rng: &mut Rng, n: usize, s: [f64; 3]) -> Vec<Vector3<f64>> {
    let mut out = Vec::new();
    for _ in 0..n / 8 {
        let b = Vector3::new(rng.next().abs() * s[0], rng.next().abs() * s[1], rng.next().abs() * s[2]);
        for m in 0..8u32 {
            let sign = |bit: u32| if m & bit == 0 { 1.0 } else { -1.0 };
            out.push(Vector3::new(b.x * sign(1), b.y * sign(2), b.z * sign(4)));
        }
    }
    out
}

/// A regular grid about the origin with `n` points and the spacing `h` along each axis: equal
/// spreads wherever `n[i] * h[i]` is equal, so the axes are not defined by the points.
fn grid(n: [u32; 3], h: [f64; 3]) -> Vec<Vector3<f64>> {
    let c = |i: u32, n: u32, h: f64| (f64::from(i) - f64::from(n - 1) / 2.0) * h;
    let mut out = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                out.push(Vector3::new(c(i, n[0], h[0]), c(j, n[1], h[1]), c(k, n[2], h[2])));
            }
        }
    }
    out
}

/// A reference camera at `centre` that looks down the scene −Z with its image right along the
/// scene +X: camera x = X, y = −Y (down in the image), z = −Z.
fn nadir_pose(centre: Vector3<f64>) -> Pose {
    let rows = Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    let r = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(rows));
    Pose::from_centre(r, &centre)
}

/// A scene turned into another start frame by `turn`: points, camera centres, reference pose.
struct Scene {
    points: Vec<Vector3<f64>>,
    cams: Vec<Vector3<f64>>,
    reference: Pose,
}

fn turned(
    points: &[Vector3<f64>],
    cams: &[Vector3<f64>],
    reference: &Pose,
    turn: &UnitQuaternion<f64>,
) -> Scene {
    Scene {
        points: points.iter().map(|p| turn * p).collect(),
        cams: cams.iter().map(|c| turn * c).collect(),
        // x_cam = R (turnᵀ x_new) + t
        reference: Pose { rotation: reference.rotation * turn.inverse(), translation: reference.translation },
    }
}

fn some_turns() -> Vec<UnitQuaternion<f64>> {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    (0..12)
        .map(|_| {
            let axis = Vector3::new(rng.next(), rng.next(), rng.next() + 0.1);
            UnitQuaternion::from_scaled_axis(axis.normalize() * (rng.next() * 3.1))
        })
        .collect()
}

fn max_diff(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    (a - b).abs().max()
}

/// The automatic box with the default setting.
fn work_volume(
    points: &[Vector3<f64>],
    cams: &[Vector3<f64>],
    reference: &Pose,
) -> Result<WorkVolume, NoBox> {
    super::work_volume(points, cams, reference, BoxPoints::default())
}

/// A few far points do not stretch the default box, and what it leaves out is only them: a thin
/// mast with 1 % of the points keeps its top, the axes do not move, and a block that is covered
/// evenly keeps its whole extent (pxc-dl14: the far floor of `phone-28` made the box 5 times
/// too large; a share cut on every axis cut the tops of the buildings of `synthetic-aerial`).
#[test]
fn far_points_do_not_stretch_the_box_and_nothing_else_is_cut() {
    let cams = [Vector3::new(0.0, 0.0, 12.0), Vector3::new(1.0, 0.0, 12.0)];
    let reference = nadir_pose(cams[0]);
    let ground = grid([50, 40, 1], [0.1, 0.1, 1.0]);
    let mast = (1..=20).map(|i| Vector3::new(0.5, 0.3, 0.1 * f64::from(i)));
    let object: Vec<_> = ground.iter().copied().chain(mast).collect();
    // Far floor on both sides along X, 2 % of the points.
    let far = (0..40).map(|i| {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        Vector3::new(side * (8.0 + 0.5 * f64::from(i)), 0.05 * f64::from(i % 7), 0.0)
    });
    let all: Vec<_> = object.iter().copied().chain(far).collect();
    let arrays = |p: &[Vector3<f64>]| p.iter().map(arr).collect::<Vec<_>>();

    let whole = super::work_volume(&all, &cams, &reference, BoxPoints::All).expect("a box");
    assert_eq!(whole.points_outside(&arrays(&all)), 0);
    let most = work_volume(&all, &cams, &reference).expect("a box");
    most.validate().expect("a valid box");
    assert_eq!(most.axes, whole.axes, "the model frame is the same with both settings");
    assert_eq!(most.points_outside(&arrays(&object)), 0, "the ground and the mast are inside");
    assert_eq!(most.points_outside(&arrays(&all)), 40, "the far points are what is left out");
    assert!(most.half_extents[0] < 0.2 * whole.half_extents[0], "{most:?} {whole:?}");

    // An even block, also a round one: nothing is cut.
    let round: Vec<_> =
        grid([41, 41, 2], [0.1, 0.1, 0.1]).into_iter().filter(|p| p.xy().norm() < 2.0).collect();
    // Nor one whose points thin out to its edges with the square of the distance to them, as the
    // overlap of the photos falls off (pxc-clf2k: a wall at the edge of gopro-415 was cut).
    let thin = |i: u32| {
        let side = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        side * (1.0 - ((f64::from(i / 2) + 0.5) / 200.0).cbrt())
    };
    let thinned: Vec<_> = (0..400)
        .flat_map(|i| (0..8).map(move |j| Vector3::new(thin(i), 0.1 * (f64::from(j) - 3.5), 0.0)))
        .collect();
    for block in [&ground, &round, &thinned] {
        let v = work_volume(block, &cams, &reference).expect("a box");
        assert_eq!(v.points_outside(&arrays(block)), 0);
    }
}

/// A table scene photographed from above (cameras on +Z, the scene thin along Z), in every start
/// frame: the known rotation comes back, up is towards the cameras, and a second run and a
/// permutation of the points give the same box (a flipped eigenvector sign changes nothing).
#[test]
fn frame_from_work_volume_recovers_known_rotation() {
    let mut rng = Rng(7);
    let offset = Vector3::new(5.0, -3.0, 2.0);
    let points: Vec<_> = cloud(&mut rng, 200, [4.0, 2.0, 0.3]).iter().map(|p| p + offset).collect();
    let cams: Vec<_> =
        (0..6).map(|i| offset + Vector3::new(f64::from(i) - 2.5, 0.5 * f64::from(i % 2), 8.0)).collect();
    let reference = nadir_pose(cams[2]);

    for turn in some_turns() {
        let s = turned(&points, &cams, &reference, &turn);
        let volume = work_volume(&s.points, &s.cams, &s.reference).expect("a box");
        volume.validate().expect("a valid box");
        // Known rotation: Q is the turn, so Qᵀ · turn is the identity.
        let d =
            max_diff(&(volume.q().transpose() * turn.to_rotation_matrix().matrix()), &Matrix3::identity());
        assert!(d < 1e-9, "{d}: {:?} {:?}", volume.report, volume.q());
        assert_eq!(volume.report.up_sign, UpSign::CamerasAbove);
        assert_eq!(volume.report.z, AxisSource::Points);
        // Up is towards the cameras in every start frame.
        let mean = s.cams.iter().fold(Vector3::zeros(), |a, c| a + c) / s.cams.len() as f64;
        let centroid = s.points.iter().fold(Vector3::zeros(), |a, p| a + p) / s.points.len() as f64;
        assert!((mean - centroid).dot(&vec(volume.axes[2])) > 0.0);

        // Absolute, not a turn added: the same frame whatever rotation the transform has now.
        let frame = model_frame(&volume).expect("a frame");
        let a = frame.apply_to(&Similarity::identity()).expect("similarity");
        let current = Similarity::new(
            3.5,
            UnitQuaternion::from_scaled_axis(Vector3::new(0.3, -1.0, 0.2)),
            Vector3::new(1.0, 2.0, 3.0),
        )
        .expect("similarity");
        let b = frame.apply_to(&current).expect("similarity");
        assert!(a.rotation().angle_to(&b.rotation()) < 1e-12);
        assert_eq!((b.scale(), b.translation()), (3.5, Vector3::new(1.0, 2.0, 3.0)));
        // A box whose centre is not the internal origin: the known point is rotated, not moved.
        let known = Vector3::new(10.0, -4.0, 2.0);
        assert!((frame.rotation() * known - volume.q().transpose() * known).norm() < 1e-9);
        assert!(vec(volume.centre).norm() > 0.0);

        // The same box on a second run, and with the points in another order.
        let again = work_volume(&s.points, &s.cams, &s.reference).expect("a box");
        assert_eq!(volume, again);
        let reversed: Vec<_> = s.points.iter().rev().copied().collect();
        let other = work_volume(&reversed, &s.cams, &s.reference).expect("a box");
        assert!(max_diff(&volume.q(), &other.q()) < 1e-9);
        assert!((vec(volume.half_extents) - vec(other.half_extents)).norm() < 1e-9);
    }
}

/// Where the points do not give the axes, the fixed rules do: nearly symmetric scenes, a sign
/// axis nearly perpendicular to the reference axis, cameras on both sides, and the sign of up.
#[test]
fn axes_that_the_points_do_not_define_come_from_the_reference_camera() {
    let mut rng = Rng(11);
    let cams = [Vector3::new(0.0, 0.0, 8.0), Vector3::new(1.0, 0.0, 8.0)];
    let reference = nadir_pose(cams[0]);

    // Two nearly equal largest spreads (a round table): X is the reference +x projected into the
    // plane of the table, whatever the noise of the points says. Up is the thin axis.
    let round = grid([9, 9, 3], [0.5, 0.5, 0.1]);
    let mut noisy = round.clone();
    noisy.iter_mut().for_each(|p| *p += Vector3::new(rng.next() * 1e-3, rng.next() * 1e-3, 0.0));
    for s in [&round, &noisy] {
        let v = work_volume(s, &cams, &reference).expect("a box");
        assert_eq!((v.report.x, v.report.z), (AxisSource::ReferenceCamera, AxisSource::Points));
        assert!((vec(v.axes[0]) - Vector3::x()).norm() < 1e-3);
        assert!((vec(v.axes[2]) - Vector3::z()).norm() < 1e-3);
    }

    // Nearly equal in all three axes (a ball): the reference camera gives X and up. The nadir
    // camera looks down, so its image-up is the scene +Y: the frame is [+X, −Z, +Y].
    let ball = grid([5, 5, 5], [1.0, 1.0, 1.0]);
    let v = work_volume(&ball, &cams, &reference).expect("a box");
    assert_eq!((v.report.x, v.report.z), (AxisSource::ReferenceCamera, AxisSource::ReferenceCamera));
    assert_eq!(v.report.up_sign, UpSign::Reference(ReferenceAxis::NegY));
    assert!((vec(v.axes[0]) - Vector3::x()).norm() < 1e-9);
    assert!((vec(v.axes[2]) - Vector3::y()).norm() < 1e-9);
    v.validate().expect("a valid box");

    // Two nearly equal smallest spreads (a rod): X is the long axis, up is the image-up of the
    // reference camera in the plane across the rod (the scene +Y for the nadir camera).
    let rod = grid([21, 3, 3], [0.3, 0.4, 0.4]);
    let v = work_volume(&rod, &cams, &reference).expect("a box");
    assert_eq!((v.report.x, v.report.z), (AxisSource::Points, AxisSource::ReferenceCamera));
    assert!((vec(v.axes[0]) - Vector3::x()).norm() < 1e-9);
    assert!((vec(v.axes[2]) - Vector3::y()).norm() < 1e-9);
    v.validate().expect("a valid box");

    // Cameras on both sides (a ring at the height of the points): the image-up of the reference
    // camera decides up, and the report says so.
    let object = cloud(&mut rng, 200, [4.0, 3.0, 0.3]);
    let ring = [Vector3::new(0.0, 0.0, 0.3), Vector3::new(1.0, 0.0, -0.3)];
    let side = Pose::from_centre(
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(Matrix3::new(
            1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0,
        ))),
        &ring[0],
    ); // looks along +Y, image-up is +Z
    let v = work_volume(&object, &ring, &side).expect("a box");
    assert_eq!(v.report.up_sign, UpSign::Reference(ReferenceAxis::NegY));
    assert!(vec(v.axes[2]).dot(&Vector3::z()) > 0.99);

    // A sign axis nearly perpendicular to the reference axis: the largest spread is along +Y
    // while the reference +x is along +X, so the next axis (−y of the camera, scene +Y here) decides.
    let long_y = cloud(&mut rng, 200, [2.0, 4.0, 0.3]);
    let v = work_volume(&long_y, &cams, &reference).expect("a box");
    assert_eq!(v.report.x_sign, ReferenceAxis::NegY);
    assert!(vec(v.axes[0]).dot(&Vector3::y()) > 0.99);
    v.validate().expect("a valid box");
}

/// Points on one line or one plane give a box with positive extents, and too few or coinciding
/// points give no box, with the reason.
#[test]
fn degenerate_points_give_a_positive_box_or_a_reason() {
    let cams = [Vector3::new(0.0, 0.0, 8.0)];
    let reference = nadir_pose(cams[0]);

    let line: Vec<_> = (0..20).map(|i| Vector3::new(f64::from(i) - 9.5, 0.0, 0.0)).collect();
    let v = work_volume(&line, &cams, &reference).expect("a box");
    v.validate().expect("a valid box");
    assert!(v.report.flattened[1] && v.report.flattened[2] && !v.report.flattened[0]);
    assert!((vec(v.axes[0]) - Vector3::x()).norm() < 1e-9);
    let thin = v.half_extents[1] / v.half_extents[0];
    assert!((thin - FLAT_EXTENT_SHARE).abs() < 1e-12);

    let mut rng = Rng(5);
    let plane: Vec<_> = (0..50).map(|_| Vector3::new(rng.next() * 5.0, rng.next() * 2.0, 0.0)).collect();
    let v = work_volume(&plane, &cams, &reference).expect("a box");
    v.validate().expect("a valid box");
    assert!(v.report.flattened[2] && v.half_extents[2] > 0.0);
    assert!(vec(v.axes[2]).dot(&Vector3::z()) > 0.999999);

    assert_eq!(
        work_volume(&plane[..2], &cams, &reference),
        Err(NoBox::TooFewPoints { have: 2, need: MIN_POINTS as u64 })
    );
    assert_eq!(work_volume(&[Vector3::new(1.0, 2.0, 3.0); 10], &cams, &reference), Err(NoBox::NoExtent));
    let mut bad = plane.clone();
    bad[3].x = f64::NAN;
    assert_eq!(work_volume(&bad, &cams, &reference), Err(NoBox::NotFinite));
}

/// A box given by numbers in the world frame is stored in the internal frame so that the
/// transform `x_w = s R x_i + t` maps every corner of the stored box to the corner of the box
/// that was given; a bad number is refused and never repaired (plans/fv/app.md §6.6).
#[test]
fn box_by_numbers_converts_the_world_frame_to_the_internal_frame() {
    let world = Similarity::new(
        2.5,
        UnitQuaternion::from_scaled_axis(Vector3::new(0.3, -0.8, 1.1)),
        Vector3::new(10.0, -4.0, 7.0),
    )
    .unwrap();
    let centre = [3.0, -2.0, 5.0];
    let extents = [6.0, 4.0, 1.0];
    let turn = UnitQuaternion::from_scaled_axis(Vector3::new(-0.5, 0.2, 0.9));
    let q = turn.quaternion();
    let rotation = [q.w, q.i, q.j, q.k];
    let v = volume_from_world(centre, extents, rotation, &world).unwrap();
    v.validate().unwrap();
    assert_eq!(v.report.x, AxisSource::User);
    // The stored box is the given box in the internal frame: the length is divided by the scale.
    assert!((v.half_extents[0] - 6.0 / 2.5 / 2.0).abs() < 1e-12);
    let b = turn.to_rotation_matrix().into_inner();
    for m in 0..8u32 {
        let sign = |bit: u32| if m & bit == 0 { 0.5 } else { -0.5 };
        let corner = Vector3::new(sign(1) * extents[0], sign(2) * extents[1], sign(4) * extents[2]);
        let given = vec(centre) + b * corner;
        let local = Vector3::new(
            sign(1) * 2.0 * v.half_extents[0],
            sign(2) * 2.0 * v.half_extents[1],
            sign(4) * 2.0 * v.half_extents[2],
        );
        let stored = vec(v.centre) + v.q() * local;
        let back = world.scale() * (world.rotation() * stored) + world.translation();
        assert!((back - given).norm() < 1e-9, "corner {m}: {}", (back - given).norm());
    }
    // The numbers that a front end shows for a stored box are the numbers that were given.
    let (c, l, r) = volume_to_world(&v, &world);
    assert!((vec(c) - vec(centre)).norm() < 1e-9 && (vec(l) - vec(extents)).norm() < 1e-9, "{c:?} {l:?}");
    let same = r.iter().zip(rotation).map(|(a, b)| a * b).sum::<f64>().abs();
    assert!((same - 1.0).abs() < 1e-9, "the same rotation (up to the sign of the quaternion): {r:?}");
    assert_eq!(volume_from_world([f64::NAN, 0.0, 0.0], extents, rotation, &world), Err(FrameError::NotValid));
    assert_eq!(volume_from_world(centre, [1.0, 0.0, 1.0], rotation, &world), Err(FrameError::NotValid));
    assert_eq!(
        volume_from_world(centre, extents, [2.0, 0.0, 0.0, 0.0], &world),
        Err(FrameError::NotRotation)
    );
}

/// A camera at `centre` that looks along `forward` with image right along `right` (scene
/// directions, orthonormal): the camera frame is x = right, y = forward × right (down in the
/// image), z = forward.
fn looking(centre: Vector3<f64>, forward: Vector3<f64>, right: Vector3<f64>) -> Pose {
    let (z, x) = (forward.normalize(), right.normalize());
    let y = z.cross(&x);
    let rows = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
    let r = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(rows));
    Pose::from_centre(r, &centre)
}

/// A façade: a wall in the plane X–Z (wide and tall, thin along Y) photographed from the front
/// (−Y), the cameras level, with gravity −Z. The points rule takes the wall's normal as up (the
/// least spread); gravity gives the true up, and the box's X lies along the wall. A direction
/// turned by 40° is left out of the mean, and the report says how far the points rule was.
/// Directions that disagree (no common up) fall through to the ground plane, and a cloud with
/// no plane to the points rule. The scene is also turned into another start frame, which turns
/// the result with it.
#[test]
fn up_comes_from_gravity_then_the_ground_plane_then_the_points() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let wall = cloud(&mut rng, 1600, [10.0, 0.04, 6.0]);
    let cams: Vec<Vector3<f64>> = (0..12).map(|k| Vector3::new(f64::from(k) - 5.5, -20.0, 0.5)).collect();
    let poses: Vec<Pose> = cams.iter().map(|c| looking(*c, Vector3::y(), Vector3::x())).collect();
    // Down in each camera frame, about ±0.5° of noise, one turned by 40°.
    let mut down: Vec<Vector3<f64>> = poses
        .iter()
        .map(|p| {
            let noise = UnitQuaternion::from_scaled_axis(Vector3::new(rng.next(), rng.next(), 0.0) * 0.006);
            p.rotation * (noise * -Vector3::z())
        })
        .collect();
    down[3] = poses[3].rotation * (UnitQuaternion::from_scaled_axis(Vector3::x() * 0.7) * -Vector3::z());
    for turn in std::iter::once(UnitQuaternion::identity()).chain(some_turns().into_iter().take(1)) {
        let s = turned(&wall, &cams, &poses[0], &turn);
        let poses_t: Vec<Pose> = poses
            .iter()
            .map(|p| Pose { rotation: p.rotation * turn.inverse(), translation: p.translation })
            .collect();
        let scene_down: Vec<Vector3<f64>> =
            poses_t.iter().zip(&down).map(|(p, g)| p.rotation.inverse() * g).collect();
        let true_up = turn * Vector3::z();
        let hints = UpHints { down: scene_down.clone(), shown: vec![] };
        let v = work_volume_up(&s.points, &s.cams, &s.reference, BoxPoints::All, UpRule::Gravity, &hints)
            .unwrap();
        let q = v.q();
        let up = q.column(2).into_owned();
        assert!(up.angle(&true_up).to_degrees() < 0.5, "gravity up {:.3}°", up.angle(&true_up).to_degrees());
        assert!(q.column(0).dot(&(turn * Vector3::x())).abs() > 0.999, "X along the wall");
        assert_eq!((v.report.z, v.report.up_sign), (AxisSource::Gravity, UpSign::Gravity));
        let report = v.report.up.unwrap();
        let g = report.gravity.unwrap();
        assert!(g.holds && g.views == 12 && g.used == 11 && g.median_deg < 0.5, "{g:?}");
        assert!(report.to_points_deg > 85.0, "the points rule takes the wall's normal: {report:?}");
        // The wall is a plane at 90° from gravity: no witness against it (it may be a wall).
        assert!(report.plane.is_some_and(|p| p.holds) && !g.refused, "{report:?}");
        assert!(g.to_check_deg.is_some_and(|a| (a - 90.0).abs() < 1.0), "{g:?}");
        assert!(v.validate().is_ok());

        // Directions with no common up: the façade is the plane (its normal towards the cameras).
        let scattered: Vec<Vector3<f64>> = (0..12)
            .map(|k| {
                turn * Rotation3::from_euler_angles(0.0, f64::from(k), 0.5 * f64::from(k)) * Vector3::z()
            })
            .collect();
        let hints = UpHints { down: scattered, shown: vec![] };
        let v = work_volume_up(&s.points, &s.cams, &s.reference, BoxPoints::All, UpRule::Gravity, &hints)
            .unwrap();
        let report = v.report.up.unwrap();
        assert!(!report.gravity.unwrap().holds, "{report:?}");
        assert_eq!(v.report.z, AxisSource::Plane);
        assert!(report.plane.is_some_and(|p| p.holds));
        assert!(v.q().column(2).dot(&(turn * -Vector3::y())) > 0.999, "towards the cameras");

        // No gravity and the points rule: the old frame, with nothing else looked at.
        let hints = UpHints { down: scene_down, shown: vec![] };
        let old =
            work_volume_up(&s.points, &s.cams, &s.reference, BoxPoints::All, UpRule::Points, &hints).unwrap();
        assert_eq!(old, super::work_volume(&s.points, &s.cams, &s.reference, BoxPoints::All).unwrap());
        let report = old.report.up.unwrap();
        assert_eq!((report.gravity, report.plane, report.to_points_deg), (None, None, 0.0));
    }

    // A ground with a tall object on it: the plane rule finds the ground, where the points rule
    // tilts towards the object; a ball of points has no plane and keeps the points rule.
    let mut ground = cloud(&mut rng, 2400, [20.0, 12.0, 0.02]);
    ground.extend(cloud(&mut rng, 1600, [1.0, 1.0, 8.0]).iter().map(|p| p + Vector3::new(9.0, 6.0, 8.0)));
    let above: Vec<Vector3<f64>> =
        (0..8).map(|k| Vector3::new(f64::from(k) * 4.0 - 14.0, 0.0, 30.0)).collect();
    let reference = nadir_pose(above[0]);
    let none = UpHints::default();
    let v = work_volume_up(&ground, &above, &reference, BoxPoints::All, UpRule::Plane, &none).unwrap();
    assert_eq!(v.report.z, AxisSource::Plane);
    assert!(v.q().column(2).angle(&Vector3::z()).to_degrees() < 0.2);
    let points = super::work_volume(&ground, &above, &reference, BoxPoints::All).unwrap();
    assert!(points.q().column(2).angle(&Vector3::z()).to_degrees() > 2.0, "the object tilts the points rule");
    let ball = cloud(&mut rng, 1600, [5.0, 4.0, 3.0]);
    let v = work_volume_up(&ball, &above, &reference, BoxPoints::All, UpRule::Plane, &none).unwrap();
    assert_eq!(v.report.z, AxisSource::Points);
    assert!(v.report.up.unwrap().plane.is_some_and(|p| !p.holds));
}

/// The shown right-hand and down axes, in the scene, of a camera that looks along the azimuth
/// `yaw` with the pitch `pitch` (radians, up positive) and the roll `roll` (clockwise as seen from
/// behind), gravity −Z.
fn shown(yaw: f64, pitch: f64, roll: f64) -> [Vector3<f64>; 2] {
    let forward = Vector3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
    let level_right = Vector3::new(yaw.sin(), -yaw.cos(), 0.0);
    let level_down = forward.cross(&level_right);
    let turn = UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(forward), roll);
    [turn * level_right, turn * level_down]
}

/// With no stored gravity, up comes from the cameras held level: photos tilted up and down by up
/// to 60° (and two taken straight down) whose roll is within ±1° give up within 1°, a photo
/// turned by 30° is left out, and the sign puts the photos' down below. A ground plane within the
/// agreement gives up instead; a slope of 15° does not (a slope is not level), and photos that
/// all face one way leave up to the plane.
#[test]
fn without_gravity_up_comes_from_the_cameras_held_level() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let deg = f64::to_radians;
    let mut photos: Vec<[Vector3<f64>; 2]> = (0..16)
        .map(|k| {
            let pitch = if k < 2 { deg(-90.0) } else { deg(60.0) * rng.next() };
            shown(deg(23.0) * f64::from(k), pitch, deg(1.0) * rng.next())
        })
        .collect();
    photos[5] = shown(1.0, 0.2, deg(30.0));
    // A ball of points: no ground plane, so the level rule alone gives up.
    let ball = cloud(&mut rng, 1600, [5.0, 4.0, 3.0]);
    let cams: Vec<Vector3<f64>> = (0..8).map(|k| Vector3::new(f64::from(k), -20.0, 2.0)).collect();
    let reference = looking(cams[0], Vector3::y(), Vector3::x());
    for rule in [UpRule::Gravity, UpRule::Level] {
        let hints = UpHints { down: vec![], shown: photos.clone() };
        let v = work_volume_up(&ball, &cams, &reference, BoxPoints::All, rule, &hints).unwrap();
        let up = v.q().column(2).into_owned();
        assert!(up.angle(&Vector3::z()).to_degrees() < 1.0, "{:.3}°", up.angle(&Vector3::z()).to_degrees());
        assert_eq!((v.report.z, v.report.up_sign), (AxisSource::Level, UpSign::PhotosDown));
        let level = v.report.up.unwrap().level.unwrap();
        assert!(level.holds && level.views == 16 && level.used == 15 && level.median_deg < 1.0, "{level:?}");
    }
    let hints = UpHints { down: vec![], shown: photos.clone() };
    let v = work_volume_up(&ball, &cams, &reference, BoxPoints::All, UpRule::Plane, &hints).unwrap();
    assert_eq!(v.report.up.unwrap().level, None, "the rule plane does not look at the cameras");

    // A level ground with a ball on it: the plane agrees and gives up; tilted by 15°, it is a
    // slope and the cameras' up stays, with the angle in the report.
    for (tilt, source) in [(0.0, AxisSource::Plane), (15.0, AxisSource::Level)] {
        let turn = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), deg(tilt));
        let mut scene: Vec<Vector3<f64>> =
            cloud(&mut rng, 2400, [20.0, 12.0, 0.02]).iter().map(|p| turn * p).collect();
        scene.extend(ball.iter().map(|p| p * 0.2 + Vector3::new(0.0, 0.0, 3.0)));
        let v = work_volume_up(&scene, &cams, &reference, BoxPoints::All, UpRule::Level, &hints).unwrap();
        assert_eq!(v.report.z, source, "tilt {tilt}");
        let apart = v.report.up.unwrap().level.unwrap().to_plane_deg.unwrap();
        assert!((apart - tilt).abs() < 1.0, "{apart}");
        assert!(v.q().column(2).z > 0.9, "up, not down");
    }

    // Photos that all face one way: the tilt about their common axis is open, the plane decides.
    let one_way: Vec<[Vector3<f64>; 2]> =
        (0..12).map(|k| shown(0.3, deg(5.0) * f64::from(k % 4), 0.0)).collect();
    let ground = cloud(&mut rng, 2400, [20.0, 12.0, 0.02]);
    let hints = UpHints { down: vec![], shown: one_way };
    let v = work_volume_up(&ground, &cams, &reference, BoxPoints::All, UpRule::Level, &hints).unwrap();
    let level = v.report.up.unwrap().level.unwrap();
    assert!(!level.holds && level.spread < LEVEL_SPREAD, "{level:?}");
    assert_eq!(v.report.z, AxisSource::Plane);
}

/// A stored gravity read with a wrong sign or axis is consistent across the photos, so its
/// spread holds: the check refuses it when the level cameras (or, without them, a ground plane
/// with the cameras above) contradict it, and their up is taken; a right one is kept, with the
/// small angle to the check in the report (pxc-46r5: phone-28's gravity was suspected, and
/// nothing would have caught a wrong reading).
#[test]
fn a_gravity_that_the_level_cameras_or_the_ground_contradict_is_refused() {
    let mut rng = Rng(0x2F69_3A1B_5C4D_E8F7);
    let deg = f64::to_radians;
    let photos: Vec<[Vector3<f64>; 2]> = (0..16)
        .map(|k| shown(deg(23.0) * f64::from(k), deg(-50.0) * rng.next().abs(), deg(1.5) * rng.next()))
        .collect();
    let mut ground = cloud(&mut rng, 2400, [20.0, 12.0, 0.02]);
    ground.extend(cloud(&mut rng, 1600, [1.5, 1.5, 4.0]).iter().map(|p| p + Vector3::new(2.0, 1.0, 4.0)));
    let cams: Vec<Vector3<f64>> =
        (0..8).map(|k| Vector3::new(f64::from(k) * 4.0 - 14.0, -15.0, 12.0)).collect();
    let reference = nadir_pose(cams[0]);
    // Each photo's direction about 0.5° off.
    let mut noise = Rng(0x7A3D_91C4_0B5E_26F8);
    let mut down_of = |d: Vector3<f64>| -> Vec<Vector3<f64>> {
        (0..16).map(|_| d + Vector3::new(noise.next(), noise.next(), noise.next()) * 0.009).collect()
    };
    let cases = [
        ("right", -Vector3::z(), false),
        ("upside down", Vector3::z(), true),
        ("axis swapped", -Vector3::x(), true),
    ];
    for with_level in [true, false] {
        for (name, down, refused) in &cases {
            let shown = if with_level { photos.clone() } else { vec![] };
            let hints = UpHints { down: down_of(*down), shown };
            let v =
                work_volume_up(&ground, &cams, &reference, BoxPoints::All, UpRule::Gravity, &hints).unwrap();
            let g = v.report.up.unwrap().gravity.unwrap();
            assert!(g.holds, "{name}: the spread holds: {g:?}");
            // Without the level cameras the ground plane speaks only against an upside-down gravity.
            let expect = *refused && (with_level || *name == "upside down");
            assert_eq!(g.refused, expect, "{name}, level {with_level}: {g:?}");
            let up = v.q().column(2).into_owned();
            if expect || !*refused {
                assert!(up.angle(&Vector3::z()).to_degrees() < 3.0, "{name}: up {up:?}");
            }
            let source = if expect { AxisSource::Plane } else { AxisSource::Gravity };
            assert_eq!(v.report.z, source, "{name}, level {with_level}");
            if !*refused {
                assert!(g.to_check_deg.is_some_and(|a| a < 3.0), "{name}: {g:?}");
            }
        }
    }
}
