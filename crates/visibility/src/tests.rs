//! Tier-0 cases of the visibility operation (plans/fv/dense.md §5.13): what each guards is in
//! its name and comment. Scenes are a few faces made here.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use nalgebra::Vector3;

use super::*;

/// A square of two faces at height `z`, wound so that its normal points to +z.
fn square(z: f64, half: f64, first: u32) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let p = vec![[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]];
    let t = vec![[first, first + 1, first + 2], [first, first + 2, first + 3]];
    (p, t)
}

/// The tree gives the same nearest hit as a test of every face, on a surface of many small
/// faces in a fixed pseudo-random layout (guards the build and the walk: a face dropped from
/// its box, a box that cuts a face, a wrong child order), with the adversarial faces of T-IDX-0
/// (plans/fv/platform.md §3.2.6): duplicates (equal `t`, the lowest face wins), slivers with a
/// vertex on the opposite edge, zero-area faces, and a copy stacked `10⁻⁹` above (boxes that
/// nearly coincide, `t` that differ in the last bits).
#[test]
fn index_matches_brute_force() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for f in 0..300u32 {
        let c = [next() * 10.0, next() * 10.0, next() * 4.0];
        for _ in 0..3 {
            positions.push([c[0] + next() - 0.5, c[1] + next() - 0.5, c[2] + next() - 0.5]);
        }
        triangles.push([3 * f, 3 * f + 1, 3 * f + 2]);
    }
    for f in (0..300u32).step_by(5) {
        let [a, b, c] = triangles[f as usize];
        triangles.push([a, b, c]);
        let (pa, pb) = (positions[a as usize], positions[b as usize]);
        positions.push([0, 1, 2].map(|k| (pa[k] + pb[k]) / 2.0));
        triangles.push([a, b, positions.len() as u32 - 1]);
        triangles.push([a, a, b]);
        let base = positions.len() as u32;
        for v in [a, b, c] {
            let q = positions[v as usize];
            positions.push([q[0], q[1], q[2] + 1e-9]);
        }
        triangles.push([base, base + 1, base + 2]);
    }
    let index = SurfaceIndex::new(&positions, &triangles).unwrap();
    let mut hits = 0;
    for _ in 0..400 {
        let o = Vector3::new(next() * 10.0, next() * 10.0, 8.0);
        let d = Vector3::new(next() - 0.5, next() - 0.5, -1.0);
        let got = index.first_hit(&o, &d, 0.0, f64::INFINITY);
        let mut want: Option<Hit> = None;
        for f in 0..triangles.len() as u32 {
            if let Some(t) = index.intersect(f, &o, &d)
                && t >= 0.0
                && want.is_none_or(|w| t < w.t || (t == w.t && f < w.face))
            {
                want = Some(Hit { face: f, t });
            }
        }
        assert_eq!(got, want);
        hits += usize::from(got.is_some());
    }
    assert!(hits > 50, "the rays must hit faces to test anything ({hits})");
}

/// A roof above a floor, the roof wound to face down (a back face seen from above): it still
/// hides the floor from a camera above; a point on the floor seen past the roof is visible; a
/// self-hit on the face next to the target at a shared vertex does not hide; the occlusion-only
/// query of a point on no face follows the same rules.
#[test]
fn back_face_hides_and_self_hits_do_not() {
    let (mut p, mut t) = square(0.0, 10.0, 0);
    let (rp, rt) = square(5.0, 2.0, 4);
    p.extend(rp);
    // The roof wound the other way: its normal points down, away from the camera.
    t.extend(rt.into_iter().map(|[a, b, c]| [a, c, b]));
    let index = SurfaceIndex::new(&p, &t).unwrap();
    let above = Vector3::new(0.0, 0.0, 20.0);

    // The floor point under the roof is hidden by its back face.
    let under = Vector3::new(0.5, 0.25, 0.0);
    let floor_face =
        index.first_hit(&Vector3::new(0.5, 0.25, 1.0), &Vector3::new(0.0, 0.0, -1.0), 0.0, 2.0).unwrap();
    assert_eq!(index.face_point_visible(&above, &under, floor_face.face), Seen::Occluded);
    assert_eq!(index.point_visible(&above, &under), Seen::Occluded);

    // A floor point away from the roof is seen.
    let open = Vector3::new(7.0, 7.0, 0.0);
    let face =
        index.first_hit(&Vector3::new(7.0, 7.0, 1.0), &Vector3::new(0.0, 0.0, -1.0), 0.0, 2.0).unwrap();
    assert_eq!(index.face_point_visible(&above, &open, face.face), Seen::Visible);

    // The floor's diagonal: a point on the shared edge, tested as a point of face 0, is a
    // self-hit on face 1, never an occluder.
    let edge = Vector3::new(6.0, 6.0, 0.0);
    assert_eq!(index.face_point_visible(&above, &edge, 0), Seen::Visible);
    assert_eq!(index.face_point_visible(&above, &edge, 1), Seen::Visible);

    // The same point as a point on no face: another face is at it, so it is undecided.
    assert_eq!(index.point_visible(&above, &edge), Seen::Undecided);
    // A point in the air under the roof: hidden; above the roof: seen.
    assert_eq!(index.point_visible(&above, &Vector3::new(0.0, 0.5, 2.0)), Seen::Occluded);
    assert_eq!(index.point_visible(&above, &Vector3::new(0.0, 0.5, 6.0)), Seen::Visible);
}

/// A kept tree gives back the index that the build makes (the scratch cache of the colour
/// tasks), and a tree that does not fit the faces is refused, never walked: one of fewer faces,
/// a cut one, and one whose child points back to its parent (a walk that would never end).
#[test]
fn kept_tree_is_the_built_one_or_refused() {
    let (mut p, mut t) = square(0.0, 1.0, 0);
    for k in 1..6 {
        let (q, u) = square(f64::from(k), 1.0 + f64::from(k), p.len() as u32);
        p.extend(q);
        t.extend(u);
    }
    let built = SurfaceIndex::new(&p, &t).unwrap();
    let tree = built.tree_bytes();
    let kept = SurfaceIndex::with_tree(&p, &t, &tree).unwrap().unwrap();
    assert_eq!(kept.tree_bytes(), tree);
    assert!(SurfaceIndex::with_tree(&p, &t[..4], &tree).unwrap().is_none());
    assert!(SurfaceIndex::with_tree(&p, &t, &tree[..tree.len() - 1]).unwrap().is_none());
    // The root's left child (node 1, an inner node of 12 faces) made to point at the root.
    let mut cycle = tree.clone();
    let at = 8 + 4 * t.len() + NODE_BYTES + 48;
    assert_eq!(u32::from_le_bytes(cycle[at + 4..at + 8].try_into().unwrap()), 0, "node 1 is inner");
    cycle[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
    assert!(SurfaceIndex::with_tree(&p, &t, &cycle).unwrap().is_none());
}
