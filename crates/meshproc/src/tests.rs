//! The decimation cases of `decimation_meets_budget_and_keeps_full_mesh` (plans/fv/dense.md
//! §5.12, test table) for the three methods, ordered, parallel and tiled, on analytic surfaces
//! made here; its tile cases for the detail reduction; the same result of the parallel rounds and
//! of the tiles for any number of threads; and the refusal of invalid input.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};

use crate::decimate::decimate_with;
use crate::intersect::triangles_intersect;
use crate::mesh::edge_key;
use crate::tiled::decimate_tiled_with;
use crate::*;

const NEVER: &dyn Fn() -> bool = &|| false;

/// A grid sheet of `nx × ny` quads over `[0, sx] × [0, sy]` with height `z(x, y)`, ids from
/// `first_id`, and a fixed pattern of support counts.
fn sheet(nx: u32, ny: u32, sx: f64, sy: f64, first_id: u64, z: impl Fn(f64, f64) -> f64) -> Mesh {
    let mut m = Mesh { positions: vec![], triangles: vec![], ids: vec![], support: vec![] };
    for j in 0..=ny {
        for i in 0..=nx {
            let (x, y) = (sx * f64::from(i) / f64::from(nx), sy * f64::from(j) / f64::from(ny));
            m.positions.push([x, y, z(x, y)]);
            m.ids.push(first_id + u64::from(j * (nx + 1) + i));
            m.support.push(2 + (i * 7 + j * 13) % 11);
        }
    }
    let v = |i: u32, j: u32| j * (nx + 1) + i;
    for j in 0..ny {
        for i in 0..nx {
            m.triangles.push([v(i, j), v(i + 1, j), v(i + 1, j + 1)]);
            m.triangles.push([v(i, j), v(i + 1, j + 1), v(i, j + 1)]);
        }
    }
    m
}

/// An annulus of `rings` rings of `segments` vertices between radius 1 and 2, gently waved.
fn annulus(rings: u32, segments: u32) -> Mesh {
    let mut m = Mesh { positions: vec![], triangles: vec![], ids: vec![], support: vec![] };
    for r in 0..rings {
        let radius = 1.0 + f64::from(r) / f64::from(rings - 1);
        for s in 0..segments {
            let a = std::f64::consts::TAU * f64::from(s) / f64::from(segments);
            m.positions.push([radius * a.cos(), radius * a.sin(), 0.05 * (3.0 * a).sin() * radius]);
            m.ids.push(u64::from(r * segments + s));
            m.support.push(3);
        }
    }
    let v = |r: u32, s: u32| r * segments + s % segments;
    for r in 0..rings - 1 {
        for s in 0..segments {
            m.triangles.push([v(r, s), v(r, s + 1), v(r + 1, s + 1)]);
            m.triangles.push([v(r, s), v(r + 1, s + 1), v(r + 1, s)]);
        }
    }
    m
}

/// Joins surfaces into one (ids must not repeat).
fn join(parts: &[Mesh]) -> Mesh {
    let mut m = Mesh { positions: vec![], triangles: vec![], ids: vec![], support: vec![] };
    for p in parts {
        let base = m.positions.len() as u32;
        m.positions.extend(&p.positions);
        m.ids.extend(&p.ids);
        m.support.extend(&p.support);
        m.triangles.extend(p.triangles.iter().map(|t| t.map(|v| v + base)));
    }
    m
}

/// One triangle as a part of its own.
fn triangle(first_id: u64, at: [f64; 3]) -> Mesh {
    Mesh {
        positions: vec![at, [at[0] + 0.1, at[1], at[2]], [at[0], at[1] + 0.1, at[2]]],
        triangles: vec![[0, 1, 2]],
        ids: vec![first_id, first_id + 1, first_id + 2],
        support: vec![4, 4, 4],
    }
}

/// The pairs of triangles that intersect beyond what they share (brute force).
fn intersecting_pairs(m: &Mesh) -> usize {
    let tri = |t: &[u32; 3]| t.map(|v| m.positions[v as usize]);
    let mut count = 0;
    for i in 0..m.triangles.len() {
        for j in i + 1..m.triangles.len() {
            let (a, b) = (&m.triangles[i], &m.triangles[j]);
            let shared: Vec<(usize, usize)> =
                (0..3).flat_map(|x| (0..3).map(move |y| (x, y))).filter(|(x, y)| a[*x] == b[*y]).collect();
            if triangles_intersect(&tri(a), &tri(b), &shared, 1e-12) {
                count += 1;
            }
        }
    }
    count
}

/// The number of boundary loops: components of the boundary edges.
fn boundary_loops(m: &Mesh) -> usize {
    let mut count: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for t in &m.triangles {
        for k in 0..3 {
            *count.entry(edge_key(t[k], t[(k + 1) % 3])).or_default() += 1;
        }
    }
    let edges: Vec<(u32, u32)> = count.into_iter().filter(|(_, c)| *c == 1).map(|(e, _)| e).collect();
    let mut seen = BTreeSet::new();
    let mut loops = 0;
    for start in &edges {
        if seen.contains(start) {
            continue;
        }
        loops += 1;
        let mut stack = vec![*start];
        while let Some(e) = stack.pop() {
            if !seen.insert(e) {
                continue;
            }
            stack.extend(
                edges
                    .iter()
                    .filter(|f| !seen.contains(*f) && (f.0 == e.0 || f.0 == e.1 || f.1 == e.0 || f.1 == e.1)),
            );
        }
    }
    loops
}

fn euler(m: &Mesh) -> i64 {
    let edges: BTreeSet<(u32, u32)> =
        m.triangles.iter().flat_map(|t| (0..3).map(move |k| edge_key(t[k], t[(k + 1) % 3]))).collect();
    m.positions.len() as i64 - edges.len() as i64 + m.triangles.len() as i64
}

fn decimated(o: Outcome) -> Decimated {
    match o {
        Outcome::Decimated(d) => *d,
        other => std::panic::panic_any(format!("expected a decimated surface, got {other:?}")),
    }
}

/// A cap `z = h(1 - r²/R²)` of radius `R` about the centre of a sheet of side 1.
fn bump(h: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, y| {
        let r2 = (x - 0.5).powi(2) + (y - 0.5).powi(2);
        if r2 < 0.16 { h * (1.0 - r2 / 0.16) } else { 0.0 }
    }
}

/// A decimation method: [`decimate`] or [`decimate_parallel`].
type Method = fn(&Mesh, u64, Option<&ConvexVolume>, &dyn Fn() -> bool) -> Result<Outcome, DecimateError>;

/// The tiled method with tiles of a few faces, so the cases cross many tiles.
fn tiled(
    m: &Mesh,
    budget: u64,
    v: Option<&ConvexVolume>,
    _: &dyn Fn() -> bool,
) -> Result<Outcome, DecimateError> {
    decimate_tiled_with(m.clone(), budget, v, &|| false, 24)
}

#[test]
fn decimation_meets_budget_and_keeps_full_mesh() {
    let methods: [(&str, Method); 3] =
        [("ordered", decimate), ("parallel", decimate_parallel), ("tiled", tiled)];
    for (name, method) in methods {
        eprintln!("method {name}");
        cases(method);
    }
}

/// The cases of the test table with one method (named as the ordered function, so the cases
/// read the same for both).
fn cases(decimate: Method) {
    // Below the budget: nothing is made; the caller keeps the same surface.
    let small = sheet(4, 4, 1.0, 1.0, 0, |_, _| 0.0);
    assert_eq!(decimate(&small, 32, None, NEVER).unwrap(), Outcome::WithinBudget { faces: 32 });
    assert_eq!(decimate(&small, 40, None, NEVER).unwrap(), Outcome::WithinBudget { faces: 32 });

    // An annulus, whose interior edges join its two boundary loops: the loops and the part stay.
    let ring = annulus(3, 32);
    let d = decimated(decimate(&ring, 50, None, NEVER).unwrap());
    assert!(d.report.faces <= 50, "{:?}", d.report);
    assert_eq!(boundary_loops(&d.mesh), 2);
    assert_eq!(euler(&d.mesh), 0);
    assert_eq!((d.report.parts_before, d.report.parts_after), (1, 1));
    assert_eq!(intersecting_pairs(&d.mesh), 0);

    // Two close surfaces: a bump just under a flat sheet. Unchecked collapses push the bump
    // through the sheet (so the case can fail); checked ones never do.
    let close = |gap: f64| {
        join(&[sheet(16, 16, 1.0, 1.0, 0, bump(0.2)), sheet(8, 8, 1.0, 1.0, 10_000, move |_, _| 0.2 + gap)])
    };
    let pair = close(5e-4);
    let budget = (pair.face_count() / 8) as u64;
    let free = decimated(decimate_with(&pair, budget, None, NEVER, false).unwrap());
    assert!(intersecting_pairs(&free.mesh) > 0, "the case does not provoke an intersection");
    let d = decimated(decimate(&pair, budget, None, NEVER).unwrap());
    assert!(d.report.faces <= budget);
    assert_eq!(intersecting_pairs(&d.mesh), 0);
    assert_eq!(d.report.parts_after, 2);
    // A collapse refused at first is applied after later collapses free it.
    assert!(d.report.applied_after_refusal > 0, "{:?}", d.report);

    // A budget that cannot be reached: separate triangles keep their last face; the typed end
    // gives the achieved count.
    let parts = join(&[
        sheet(6, 6, 1.0, 1.0, 0, |_, _| 0.0),
        triangle(1000, [2.0, 0.0, 0.0]),
        triangle(1010, [3.0, 0.0, 0.0]),
        triangle(1020, [4.0, 0.0, 0.0]),
    ]);
    match decimate(&parts, 3, None, NEVER).unwrap() {
        Outcome::BudgetNotReached { report } => {
            assert!(report.faces >= 4, "{report:?}");
            assert_eq!(report.budget, 3);
        }
        other => std::panic::panic_any(format!("expected BudgetNotReached, got {other:?}")),
    }

    // The last face of a small part stays when the budget is reachable.
    let with_small = join(&[sheet(12, 12, 1.0, 1.0, 0, bump(0.1)), triangle(5000, [2.0, 0.0, 0.0])]);
    let d = decimated(decimate(&with_small, 40, None, NEVER).unwrap());
    assert_eq!((d.report.parts_before, d.report.parts_after), (2, 2));
    assert!(d.mesh.ids.contains(&5000) && d.mesh.ids.contains(&5001) && d.mesh.ids.contains(&5002));

    // Carried support: each vertex has the minimum of the source vertices merged into it, and
    // keeps the id of one of them.
    let src = sheet(12, 12, 1.0, 1.0, 0, bump(0.3));
    let d = decimated(decimate(&src, 60, None, NEVER).unwrap());
    let mut min: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ids: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
    for (s, v) in d.source_to_vertex.iter().enumerate() {
        let m = min.entry(*v).or_insert(u32::MAX);
        *m = (*m).min(src.support[s]);
        ids.entry(*v).or_default().insert(src.ids[s]);
    }
    for v in 0..d.mesh.vertex_count() as u32 {
        assert_eq!(d.mesh.support[v as usize], min[&v]);
        assert!(ids[&v].contains(&d.mesh.ids[v as usize]));
    }

    // Nothing leaves the work volume: a box whose top is at the apex of a bump. Without the
    // volume, the ordered pass puts vertices above the apex (so the case can fail; the tiles of
    // a few faces keep their new vertices inside their boxes and need not).
    let cap = sheet(16, 16, 1.0, 1.0, 0, bump(0.2));
    let unbound = decimated(crate::decimate::decimate(&cap, 30, None, NEVER).unwrap());
    assert!(
        unbound.mesh.positions.iter().any(|p| p[2] > 0.2 + 1e-9),
        "the case does not provoke leaving the box"
    );
    let volume = ConvexVolume::oriented_box(
        [0.5, 0.5, 0.1],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.5, 0.5, 0.1],
    )
    .unwrap();
    let d = decimated(decimate(&cap, 30, Some(&volume), NEVER).unwrap());
    assert!(d.report.faces <= 30);
    assert!(d.mesh.positions.iter().all(|p| volume.contains(*p)));
}

/// The parallel rounds and the tiles give the same surface on one thread and on four (D24): the
/// selection of a round is a minimum and every write of a round is made in key order; the tiles
/// come from a total order of the faces and each is one ordered pass; so no result depends on
/// which thread checks which collapse.
#[test]
fn parallel_methods_do_not_depend_on_threads() {
    let pair = join(&[sheet(16, 16, 1.0, 1.0, 0, bump(0.2)), sheet(8, 8, 1.0, 1.0, 10_000, |_, _| 0.2005)]);
    let budget = (pair.face_count() / 8) as u64;
    for method in [decimate_parallel as Method, tiled] {
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| method(&pair, budget, None, NEVER).unwrap())
        };
        let one = run(1);
        assert!(matches!(&one, Outcome::Decimated(d) if d.report.faces <= budget), "{one:?}");
        assert_eq!(run(4), one);
    }
}

/// The distance from `p` to the nearest triangle of `m` (brute force).
fn distance(m: &Mesh, p: [f64; 3]) -> f64 {
    let v = |i: u32| nalgebra::Vector3::from(m.positions[i as usize]);
    let p = nalgebra::Vector3::from(p);
    let segment = |a: nalgebra::Vector3<f64>, b: nalgebra::Vector3<f64>| {
        let t = ((p - a).dot(&(b - a)) / (b - a).norm_squared()).clamp(0.0, 1.0);
        (p - a - (b - a) * t).norm()
    };
    m.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(v);
            let n = (b - a).cross(&(c - a));
            let inside = [(a, b), (b, c), (c, a)].iter().all(|(s, e)| (e - s).cross(&(p - s)).dot(&n) >= 0.0);
            if inside {
                (p - a).dot(&n).abs() / n.norm()
            } else {
                segment(a, b).min(segment(b, c)).min(segment(c, a))
            }
        })
        .fold(f64::INFINITY, f64::min)
}

/// The tile cases of `decimation_meets_budget_and_keeps_full_mesh` for the detail reduction: a
/// bumpy sheet over a close flat one, and a lone triangle, in many small tiles. The result stays
/// on the source within the tolerance, a valid surface of the same parts and open borders with no
/// intersection across the tiles, far fewer faces on the flat part, and the same on any number of
/// threads.
#[test]
fn detail_reduction_in_tiles_keeps_the_surface() {
    let n = 24;
    let h = 1.0 / f64::from(n);
    let src = join(&[
        sheet(n, n, 1.0, 1.0, 0, bump(0.2)),
        sheet(n / 2, n / 2, 1.0, 1.0, 10_000, |_, _| 0.2 + 5e-4),
        triangle(50_000, [2.0, 0.0, 0.0]),
    ]);
    let size = vec![h; src.vertex_count()];
    let cancel = || false;
    let run = |threads, tile| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let (m, _, r) = detail::reduce_with(&src, &size, 0.1, None, &cancel, tile).unwrap();
            (m, r)
        })
    };
    let (one, report) = run(1, 400);
    assert!(report.passes[0].0 >= 4, "{report:?}");
    assert_eq!(run(4, 400), (one.clone(), report.clone()));
    // The fixed rims of the tiles leave no trace: about as few faces as one tile gives.
    let (whole, _) = run(1, usize::MAX);
    for (name, m) in [("tiles", &one), ("one tile", &whole)] {
        let t = m.check(None).unwrap();
        assert_eq!(t.parts, 3, "{name}");
        assert_eq!(boundary_loops(m), 3, "{name}");
        assert_eq!(intersecting_pairs(m), 0, "{name}");
        let far = src.positions.iter().map(|p| distance(m, *p)).fold(0.0, f64::max);
        assert!(far < 0.5 * h, "{name}: a source vertex is {} cells off", far / h);
        assert!(m.ids.windows(2).all(|w| w[0] < w[1]), "{name}");
    }
    assert!(one.face_count() * 4 < src.face_count(), "{report:?}");
    assert!(one.face_count() < whole.face_count() * 5 / 4, "{} {}", one.face_count(), whole.face_count());
    // A finer tolerance keeps more faces; a size that is not positive is refused.
    let finer = reduce(&src, &size, 0.01, None, &cancel).unwrap().0;
    assert!(finer.face_count() > whole.face_count());
    assert!(reduce(&src, &vec![0.0; size.len()], 0.1, None, &cancel).is_err());
}

/// A reduction that goes on from the state of an earlier one without holding it (`reduce_in_parts`,
/// pxc-vy2k: the gather of a large surface): in several groups of tiles and from several parts,
/// each vertex's state in a place of its own, the surface and report of the one that holds it. A
/// part that cannot be read ends it.
#[test]
fn the_reduction_in_parts_is_the_one_that_holds_the_states() {
    /// The states in parts of 60, the last vertex's first.
    struct Parts(Carried, bool);
    impl VertexStates for Parts {
        fn lengths(&self) -> Vec<u32> {
            self.0.weight.chunks(60).map(|c| c.len() as u32).collect()
        }
        fn read(&self, part: usize, at: &[u32]) -> Result<Vec<([f64; 10], f64)>, String> {
            assert!(at.windows(2).all(|w| w[0] < w[1]));
            if self.1 {
                return Err("gone".into());
            }
            let n = self.0.len() - 1;
            let v = |k: &u32| n - (60 * part + *k as usize);
            Ok(at.iter().map(|k| (self.0.quadric[v(k)], self.0.weight[v(k)])).collect())
        }
    }
    let n = 32;
    let h = 1.0 / f64::from(n);
    let src = join(&[sheet(n, n, 1.0, 1.0, 0, bump(0.2)), triangle(50_000, [2.0, 0.0, 0.0])]);
    let size = vec![h; src.vertex_count()];
    let cancel = || false;
    let (first, carried, _) = reduce_carried(&src, &size, None, None, 0.005, None, &cancel).unwrap();
    let less = vec![h; first.vertex_count()];
    let (whole, _, report) =
        detail::reduce_in(&first, &less, Some(&carried), None, 0.1, None, &cancel, 200).unwrap();
    assert!(report.passes[0].0 >= 4 && report.passes.iter().all(|p| p.1 < report.source_faces), "{report:?}");
    let places: Vec<u32> = (0..first.vertex_count() as u32).rev().collect();
    let fan = carried.fan.clone();
    let run = |states: &Parts| {
        let cut = (200, 500);
        detail::reduce_in_groups(first.clone(), fan.clone(), places.clone(), states, 0.1, None, &cancel, cut)
    };
    assert_eq!(run(&Parts(carried.clone(), false)).unwrap(), (whole, report));
    assert_eq!(run(&Parts(carried, true)), Err(DecimateError::States("gone".into())));
}

/// A surface that is not valid is refused before any work, never repaired.
#[test]
fn invalid_surface_is_refused() {
    let good = sheet(2, 2, 1.0, 1.0, 0, |_, _| 0.0);
    let mut flipped = good.clone();
    flipped.triangles[0] = [flipped.triangles[0][0], flipped.triangles[0][2], flipped.triangles[0][1]];
    let mut fin = good.clone();
    fin.positions.push([0.5, 0.5, 1.0]);
    fin.ids.push(99);
    fin.support.push(1);
    fin.triangles.push([0, 4, 9]); // the edge 0–4 now has three triangles
    let mut nan = good.clone();
    nan.positions[3][1] = f64::NAN;
    let mut range = good.clone();
    range.triangles[2][1] = 77;
    let mut dup = good.clone();
    dup.ids[1] = dup.ids[0];
    type Case = (&'static str, Mesh, fn(&MeshError) -> bool);
    let cases: Vec<Case> = vec![
        ("inconsistent winding", flipped, |e| matches!(e, MeshError::InconsistentWinding(..))),
        ("three triangles at an edge", fin, |e| matches!(e, MeshError::NonManifoldEdge(..))),
        ("not finite", nan, |e| matches!(e, MeshError::NotFinite(3))),
        ("index out of range", range, |e| matches!(e, MeshError::IndexOutOfRange(2))),
        ("duplicate id", dup, |e| matches!(e, MeshError::DuplicateId(0))),
    ];
    for (name, mesh, want) in cases {
        match decimate(&mesh, 1, None, NEVER) {
            Err(DecimateError::Input(e)) => assert!(want(&e), "{name}: {e}"),
            other => std::panic::panic_any(format!("{name}: {other:?}")),
        }
    }
    let outside =
        ConvexVolume::oriented_box([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.4; 3])
            .unwrap();
    assert!(matches!(
        decimate(&good, 1, Some(&outside), NEVER),
        Err(DecimateError::Input(MeshError::OutsideWorkVolume(_)))
    ));
}

/// The cheap conditioning bounds of the placement (pxc-t3q) decide only where they agree with
/// the eigenvalues: on sums of area-weighted planes whose normals spread from none (a flat
/// region) through a fan about one axis (a cylinder) to all directions, at many scales.
#[test]
fn conditioning_bounds_agree_with_eigenvalues() {
    use crate::quadric::{ILL_CONDITIONED_RATIO, Quadric};
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let unit = |v: [f64; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let (mut decided, mut well, mut ill) = (0, 0, 0);
    for case in 0..20_000 {
        let spread = [0.0, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0][case % 8];
        let cylinder = case % 3 == 0;
        let base = unit([rnd(), rnd(), rnd()]);
        let axis = unit([rnd(), rnd(), rnd()]);
        let scale = 10f64.powi((case % 7) as i32 - 3);
        let mut q = Quadric::default();
        for _ in 0..2 + case % 6 {
            let d = [rnd(), rnd(), rnd()];
            // A cylinder turns its normals about `axis` only.
            let d = if cylinder {
                let k = d[0] * 4.0;
                [k * axis[0], k * axis[1], k * axis[2]]
            } else {
                d
            };
            let n = unit([
                base[0] + spread * (d[1] * axis[2] - d[2] * axis[1] + d[0]),
                base[1] + spread * (d[2] * axis[0] - d[0] * axis[2] + d[1]),
                base[2] + spread * (d[0] * axis[1] - d[1] * axis[0] + d[2]),
            ]);
            let w = scale * (0.5 + rnd());
            q.add(&Quadric::plane(n, rnd() * scale, w));
        }
        let Some(fast) = q.conditioning() else { continue };
        let eig = nalgebra::SymmetricEigen::try_new(q.matrix(), f64::EPSILON, 1000).unwrap();
        let (lo, hi) =
            eig.eigenvalues.iter().fold((f64::INFINITY, 0.0_f64), |(lo, hi), &e| (lo.min(e), hi.max(e)));
        let slow = !(hi.is_nan() || lo.is_nan() || hi <= 0.0 || lo <= ILL_CONDITIONED_RATIO * hi);
        assert_eq!(fast, slow, "case {case}: lo {lo:e} hi {hi:e}");
        decided += 1;
        if fast { well += 1 } else { ill += 1 }
    }
    assert!(well > 1000 && ill > 1000 && decided > 10_000, "{well} well, {ill} ill of 20000");
}

/// The quota rounds of the tiled method end at the budget: each tile removes at most one face
/// more than its goal, and its changes are taken only when they fit what is still needed, so the
/// result is at most one face under the budget (changes of tiles taken past the need would leave
/// it further under).
#[test]
fn tiled_quota_rounds_end_at_the_budget() {
    let src = sheet(24, 24, 1.0, 1.0, 0, bump(0.3));
    for budget in [800u64, 301, 97] {
        let d = decimated(decimate_tiled_with(src.clone(), budget, None, &|| false, 64).unwrap());
        assert!(d.report.faces <= budget && d.report.faces + 1 >= budget, "{:?}", d.report);
    }
}
