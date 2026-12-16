//! The triangle intersection rule of decimation (plans/fv/dense.md §5.12, row "Decimate"): two
//! triangles intersect when they have a common point other than a shared vertex or a shared
//! edge itself. Coplanar overlap is an intersection, and touching counts as an intersection:
//! the tolerance `eps` (a length) widens what counts as a contact and never permits an overlap.
//!
//! The test is our own: the planes of the two triangles and the segments in which each
//! triangle meets the plane of the other (the interval idea of Möller 1997, "A fast
//! triangle-triangle intersection test"), with the coplanar case in the plane.

use crate::mesh::{cross, dot, norm, sub};

type Tri = [[f64; 3]; 3];

fn unit_normal(t: &Tri) -> Option<[f64; 3]> {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let l = norm(n);
    (l > 0.0).then(|| [n[0] / l, n[1] / l, n[2] / l])
}

fn lerp(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Whether the direction `w` from the apex lies in the closed wedge spanned by `u1` and `u2`
/// (an angle below 180°), with a relative tolerance that counts a contact as inside.
fn in_wedge(u1: [f64; 3], u2: [f64; 3], w: [f64; 3]) -> bool {
    let n = cross(u1, u2);
    let scale = norm(n) * norm(w) * (norm(u1) + norm(u2)) * 1e-9;
    dot(cross(u1, w), n) >= -scale && dot(cross(w, u2), n) >= -scale
}

/// Whether two triangles intersect beyond what they share. `shared` holds the index pairs
/// `(i, j)` with `t1[i]` and `t2[j]` the same vertex. A degenerate triangle counts as
/// intersecting.
pub fn triangles_intersect(t1: &Tri, t2: &Tri, shared: &[(usize, usize)], eps: f64) -> bool {
    let (Some(n1), Some(n2)) = (unit_normal(t1), unit_normal(t2)) else {
        return true;
    };
    match shared {
        [] => disjoint_pair(t1, n1, t2, n2, eps),
        [(i, j)] => vertex_pair(t1, n1, *i, t2, n2, *j, eps),
        [(i1, j1), (i2, j2)] => {
            // Opposite vertices of the shared edge.
            let c1 = t1[3 - i1 - i2];
            let c2 = t2[3 - j1 - j2];
            let e0 = t1[*i1];
            let e1 = t1[*i2];
            if dot(n1, sub(c2, e0)).abs() > eps {
                // t2 meets the plane of t1 only along the shared edge.
                return false;
            }
            // Coplanar: an overlap when both lie on the same side of the shared edge.
            let along = sub(e1, e0);
            let s1 = dot(cross(along, sub(c1, e0)), n1);
            let s2 = dot(cross(along, sub(c2, e0)), n1);
            s1 * s2 >= 0.0
        }
        _ => true,
    }
}

/// The part of the plane `(n, origin)` that triangle `t` meets, beyond the apex `t[apex]` that
/// lies in the plane: `None` when `t` meets it only at the apex, else a direction from the apex
/// along which `t` lies in the plane. `Some(None)` marks a triangle that lies in the plane.
fn ray_in_plane(t: &Tri, apex: usize, n: [f64; 3], origin: [f64; 3], eps: f64) -> Option<Option<[f64; 3]>> {
    let v = t[apex];
    let a = t[(apex + 1) % 3];
    let b = t[(apex + 2) % 3];
    let (da, db) = (dot(n, sub(a, origin)), dot(n, sub(b, origin)));
    let (ia, ib) = (da.abs() <= eps, db.abs() <= eps);
    match (ia, ib) {
        (true, true) => Some(None),
        (true, false) => Some(Some(sub(a, v))),
        (false, true) => Some(Some(sub(b, v))),
        (false, false) if (da > 0.0) == (db > 0.0) => None,
        (false, false) => Some(Some(sub(lerp(a, b, da / (da - db)), v))),
    }
}

fn vertex_pair(t1: &Tri, n1: [f64; 3], i: usize, t2: &Tri, n2: [f64; 3], j: usize, eps: f64) -> bool {
    let v = t1[i];
    let wedge = |t: &Tri, k: usize| (sub(t[(k + 1) % 3], t[k]), sub(t[(k + 2) % 3], t[k]));
    let (u1, u2) = wedge(t1, i);
    let (w1, w2) = wedge(t2, j);
    let coplanar =
        || in_wedge(u1, u2, w1) || in_wedge(u1, u2, w2) || in_wedge(w1, w2, u1) || in_wedge(w1, w2, u2);
    // Both triangles contain the apex, so their common part is a segment from it: it goes
    // further when the ray of one triangle in the plane of the other enters the other.
    let one = match ray_in_plane(t2, j, n1, v, eps) {
        None => false,
        Some(None) => coplanar(),
        Some(Some(r)) => in_wedge(u1, u2, r),
    };
    let two = match ray_in_plane(t1, i, n2, v, eps) {
        None => false,
        Some(None) => coplanar(),
        Some(Some(r)) => in_wedge(w1, w2, r),
    };
    one || two
}

/// The interval of `t` on the line `origin + s·dir`, where `t` meets the plane `(n, p0)`.
fn interval(
    t: &Tri,
    n: [f64; 3],
    p0: [f64; 3],
    origin: [f64; 3],
    dir: [f64; 3],
    eps: f64,
) -> Option<(f64, f64)> {
    let d = t.map(|p| dot(n, sub(p, p0)));
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut put = |p: [f64; 3]| {
        let s = dot(sub(p, origin), dir);
        lo = lo.min(s);
        hi = hi.max(s);
    };
    for k in 0..3 {
        if d[k].abs() <= eps {
            put(t[k]);
        }
        let m = (k + 1) % 3;
        if (d[k] > eps && d[m] < -eps) || (d[k] < -eps && d[m] > eps) {
            put(lerp(t[k], t[m], d[k] / (d[k] - d[m])));
        }
    }
    (lo <= hi).then_some((lo, hi))
}

fn disjoint_pair(t1: &Tri, n1: [f64; 3], t2: &Tri, n2: [f64; 3], eps: f64) -> bool {
    let side = |t: &Tri, n: [f64; 3], p0: [f64; 3]| {
        let d = t.map(|p| dot(n, sub(p, p0)));
        (d.iter().all(|x| *x > eps) || d.iter().all(|x| *x < -eps), d.iter().all(|x| x.abs() <= eps))
    };
    let (apart2, flat2) = side(t2, n1, t1[0]);
    let (apart1, flat1) = side(t1, n2, t2[0]);
    if apart1 || apart2 {
        return false;
    }
    let dir = cross(n1, n2);
    let len = norm(dir);
    if flat1 || flat2 || len < 1e-9 {
        return coplanar_overlap(t1, t2, n1, eps);
    }
    let dir = [dir[0] / len, dir[1] / len, dir[2] / len];
    let origin = t1[0];
    match (interval(t1, n2, t2[0], origin, dir, eps), interval(t2, n1, t1[0], origin, dir, eps)) {
        (Some((a0, a1)), Some((b0, b1))) => a0.max(b0) <= a1.min(b1) + eps,
        _ => false,
    }
}

/// Two triangles in (nearly) one plane: the separating axis test on the edge normals in the
/// plane, where a gap of at most `eps` counts as a contact.
fn coplanar_overlap(t1: &Tri, t2: &Tri, n: [f64; 3], eps: f64) -> bool {
    for t in [t1, t2] {
        for k in 0..3 {
            let e = sub(t[(k + 1) % 3], t[k]);
            let axis = cross(n, e);
            let l = norm(axis);
            if l.is_nan() || l <= 0.0 {
                continue;
            }
            let axis = [axis[0] / l, axis[1] / l, axis[2] / l];
            let range = |u: &Tri| {
                u.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                    let s = dot(axis, *p);
                    (lo.min(s), hi.max(s))
                })
            };
            let ((a0, a1), (b0, b1)) = (range(t1), range(t2));
            if a1 < b0 - eps || b1 < a0 - eps {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The intersection rule on the cases that a collapse meets: apart, crossing, a shared
    /// vertex or edge with and without overlap past it, coplanar overlap, and a contact.
    #[test]
    fn triangle_intersection_rule() {
        let eps = 1e-9;
        let base: Tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        type Case<'a> = (&'a str, Tri, &'a [(usize, usize)], bool);
        let cases: &[Case<'_>] = &[
            ("above, apart", [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], &[], false),
            ("crossing", [[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [0.3, -0.5, 0.0]], &[], true),
            ("touching at a point", [[0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [1.0, 1.0, 1.0]], &[], true),
            ("coplanar overlap", [[0.1, 0.1, 0.0], [2.0, 0.1, 0.0], [0.1, 2.0, 0.0]], &[], true),
            ("coplanar apart", [[2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [2.0, 3.0, 0.0]], &[], false),
            (
                "shared vertex, folded away",
                [[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]],
                &[(0, 0)],
                false,
            ),
            (
                "shared vertex, piercing",
                [[0.0, 0.0, 0.0], [0.5, 0.2, -1.0], [0.2, 0.5, 1.0]],
                &[(0, 0)],
                true,
            ),
            (
                "shared vertex, coplanar apart",
                [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
                &[(0, 0)],
                false,
            ),
            (
                "shared vertex, coplanar overlap",
                [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
                &[(0, 0)],
                true,
            ),
            (
                "shared edge, bent",
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.5]],
                &[(1, 0), (2, 1)],
                false,
            ),
            (
                "shared edge, flat, other side",
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
                &[(1, 0), (2, 1)],
                false,
            ),
            (
                "shared edge, folded over",
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.2, 0.0]],
                &[(1, 0), (2, 1)],
                true,
            ),
        ];
        for (name, t2, shared, want) in cases {
            assert_eq!(triangles_intersect(&base, t2, shared, eps), *want, "{name}");
            let swapped: Vec<(usize, usize)> = shared.iter().map(|(i, j)| (*j, *i)).collect();
            assert_eq!(triangles_intersect(t2, &base, &swapped, eps), *want, "{name}, swapped");
        }
    }
}
