//! Thin walls and close passages (plans/fv/evaluation.md §8.4, Proposed targets "Surface" and the
//! measure "Surface form"; plans/fv/dense.md §5.11, T-SURF-0): the checks of a result surface
//! against the known geometry of a fixture's thin-wall and close-passage regions. In truth units;
//! the regions and tolerances come from the fixture manifest. Like every measure here, it reads
//! only the result triangles and the truth: never the camera, surface or geometry code under test.
//!
//! - **Wall sides.** At each fixed place on the true wall, a finite segment along the wall's
//!   known normal, from `reach` behind its back side to `reach` in front of its front side (no
//!   other true surface on it), is intersected with every result triangle. Every intersection on
//!   the segment counts; hits closer than the manifest's intersection tolerance along the segment
//!   with the same facing are one hit (a shared triangle edge or vertex). That tolerance is its
//!   own small value, never the side tolerance, so two sheets are never merged. The segment has
//!   both sides when it has exactly two hits: the first within the side tolerance of the back
//!   side and facing back, the second within it of the front side and facing front. One hit never
//!   counts for both sides. A third hit fails the segment (a further sheet); the measure never
//!   picks the two hits nearest the truth from more. The separation of the two hits and each
//!   side's position error are measured.
//! - **Close passage.** The result triangles clipped to the manifest's local gap volume (an
//!   oriented box: the gap less the error bands beside the required surfaces): any area there is
//!   a surface across the passage (a false bridge), found also when none of its vertices is
//!   inside. The required surfaces must be present: each probe (a segment through one of them)
//!   has a hit within the side tolerance of it. Missing geometry never passes.

use nalgebra::Vector3;

use crate::surface::clip;

type V = Vector3<f64>;

/// The tolerances of the checks, in truth units (fixture manifest).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// The position tolerance of a required side or surface along its segment.
    pub side: f64,
    /// The numerical intersection tolerance: hits closer along a segment are one hit. Much
    /// smaller than the smallest permitted wall thickness.
    pub hit: f64,
}

/// A thin-wall region: the true wall between two parallel planes.
#[derive(Clone, Debug, PartialEq)]
pub struct Wall {
    /// The fixed places of the segments, on the wall's mid-plane.
    pub places: Vec<V>,
    /// The unit normal of the wall, from its back side to its front side.
    pub normal: V,
    /// The distance between the two sides.
    pub thickness: f64,
    /// How far each segment reaches beyond each side.
    pub reach: f64,
}

/// The outcome of one segment across a wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Segment {
    /// Both sides: their separation and the position error of each (signed, along the normal).
    Both { separation: f64, back: f64, front: f64 },
    /// One hit, at a side, facing out: the other side is missing.
    OneSide,
    /// No hit: both sides missing.
    NoSide,
    /// Two or more hits that are not the two sides in order (a hit off both sides, two at one
    /// side, the wrong order or a side facing in), or more than two hits: a false sheet.
    Failed { hits: usize },
}

/// The segments of a wall together.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallOutcome {
    pub segments: Vec<Segment>,
}

impl WallOutcome {
    fn count(&self, f: impl Fn(&Segment) -> bool) -> usize {
        self.segments.iter().filter(|s| f(s)).count()
    }

    pub fn both(&self) -> usize {
        self.count(|s| matches!(s, Segment::Both { .. }))
    }

    /// Segments with one side or none: missing geometry.
    pub fn missing(&self) -> usize {
        self.count(|s| matches!(s, Segment::OneSide | Segment::NoSide))
    }

    /// Segments with a false sheet.
    pub fn failed(&self) -> usize {
        self.count(|s| matches!(s, Segment::Failed { .. }))
    }

    /// Every segment has both sides.
    pub fn kept(&self) -> bool {
        !self.segments.is_empty() && self.both() == self.segments.len()
    }

    /// The largest position error of a side, over the segments with both sides.
    pub fn worst_side(&self) -> f64 {
        self.segments
            .iter()
            .filter_map(|s| match s {
                Segment::Both { back, front, .. } => Some(back.abs().max(front.abs())),
                _ => None,
            })
            .fold(0.0, f64::max)
    }

    /// The mean separation of the sides, over the segments with both sides (NaN with none).
    pub fn mean_separation(&self) -> f64 {
        let s: Vec<f64> = self
            .segments
            .iter()
            .filter_map(|s| match s {
                Segment::Both { separation, .. } => Some(*separation),
                _ => None,
            })
            .collect();
        if s.is_empty() { f64::NAN } else { s.iter().sum::<f64>() / s.len() as f64 }
    }
}

/// A hit of a segment: its distance along the segment and the facing of the triangle (+1 when its
/// normal, by its winding, points along the segment).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    s: f64,
    facing: f64,
}

/// The hits of the segment `o + s·d` (d a unit vector), s in [0, len], with the triangles, in
/// order; hits within `merge` along the segment with the same facing are one.
fn hits(tris: &[[V; 3]], o: &V, d: &V, len: f64, merge: f64) -> Vec<Hit> {
    let mut out = Vec::new();
    for [a, b, c] in tris {
        let (e1, e2) = (b - a, c - a);
        let p = d.cross(&e2);
        let det = e1.dot(&p);
        if det.abs() <= 1e-15 * e1.norm() * e2.norm() {
            continue;
        }
        let t = o - a;
        let u = t.dot(&p) / det;
        let q = t.cross(&e1);
        let w = d.dot(&q) / det;
        let s = e2.dot(&q) / det;
        if u < 0.0 || w < 0.0 || u + w > 1.0 || !(0.0..=len).contains(&s) {
            continue;
        }
        out.push(Hit { s, facing: e1.cross(&e2).dot(d).signum() });
    }
    out.sort_by(|a, b| a.s.total_cmp(&b.s));
    let mut merged: Vec<Hit> = Vec::with_capacity(out.len());
    for h in out {
        // A hit that continues a run of the same facing within the tolerance is the same hit.
        if merged.last().is_some_and(|m| h.s - m.s <= merge && h.facing == m.facing) {
            continue;
        }
        merged.push(h);
    }
    merged
}

/// The wall check (module text) on the result triangles.
pub fn wall_sides(tris: &[[V; 3]], wall: &Wall, tol: &Tolerances) -> WallOutcome {
    let n = wall.normal.normalize();
    let half = wall.thickness / 2.0;
    let start = wall.reach + half;
    let (back, front) = (wall.reach, wall.reach + wall.thickness);
    let segments = wall
        .places
        .iter()
        .map(|p| {
            let o = p - n * start;
            let h = hits(tris, &o, &n, 2.0 * start, tol.hit);
            let side =
                |hit: &Hit, at: f64, facing: f64| (hit.s - at).abs() <= tol.side && hit.facing == facing;
            match h.as_slice() {
                [] => Segment::NoSide,
                [one] if side(one, back, -1.0) || side(one, front, 1.0) => Segment::OneSide,
                [a, b] if side(a, back, -1.0) && side(b, front, 1.0) => {
                    Segment::Both { separation: b.s - a.s, back: a.s - back, front: b.s - front }
                }
                more => Segment::Failed { hits: more.len() },
            }
        })
        .collect();
    WallOutcome { segments }
}

/// An oriented box: `centre + Σ axes[k]·t_k` with |t_k| ≤ half[k]; the axes are orthonormal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedBox {
    pub centre: V,
    pub axes: [V; 3],
    pub half: [f64; 3],
}

impl OrientedBox {
    fn local(&self, p: &V) -> V {
        let d = p - self.centre;
        V::new(self.axes[0].dot(&d), self.axes[1].dot(&d), self.axes[2].dot(&d))
    }
}

/// A probe of a required surface: the segment `start + s·direction`, s in [0, length], crosses the
/// surface at s = `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probe {
    pub start: V,
    pub direction: V,
    pub length: f64,
    pub at: f64,
}

/// A close-passage region: its local gap volume and the probes of its required surfaces.
#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    pub gap: OrientedBox,
    pub probes: Vec<Probe>,
}

/// The outcome of a close passage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassageOutcome {
    /// The area of the result inside the gap volume, truth units².
    pub bridge_area: f64,
    /// The probes that found their surface, of `probes`.
    pub present: usize,
    pub probes: usize,
}

impl PassageOutcome {
    /// No surface across the gap (area at most `limit`) and every required surface present.
    pub fn kept(&self, limit: f64) -> bool {
        self.bridge_area <= limit && self.probes > 0 && self.present == self.probes
    }
}

/// The close-passage check (module text) on the result triangles.
pub fn passage(tris: &[[V; 3]], region: &Passage, tol: &Tolerances) -> PassageOutcome {
    let g = &region.gap;
    let (lo, hi) = (V::from(g.half.map(|h| -h)), V::from(g.half));
    let bridge_area = tris
        .iter()
        .flat_map(|t| clip(&t.map(|p| g.local(&p)), &lo, &hi))
        .map(|t| (t[1] - t[0]).cross(&(t[2] - t[0])).norm() / 2.0)
        .sum();
    let present = region
        .probes
        .iter()
        .filter(|p| {
            let d = p.direction.normalize();
            hits(tris, &p.start, &d, p.length, tol.hit).iter().any(|h| (h.s - p.at).abs() <= tol.side)
        })
        .count();
    PassageOutcome { bridge_area, present, probes: region.probes.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: Tolerances = Tolerances { side: 0.3, hit: 1e-9 };

    /// A square `centre ± a ± b` as two triangles sharing the diagonal from `-a-b` to `a+b`,
    /// wound so that its normal is a × b.
    fn square(centre: V, a: V, b: V) -> [[V; 3]; 2] {
        let (p, q, r, s) = (centre - a - b, centre + a - b, centre + a + b, centre - a + b);
        [[p, q, r], [p, r, s]]
    }

    /// A wall of the given thickness with its normal along z, segments at the centre (on the shared
    /// diagonal of the squares) and off it.
    fn wall(thickness: f64) -> Wall {
        Wall {
            places: vec![V::zeros(), V::new(0.4, -0.2, 0.0), V::new(-0.3, 0.5, 0.0)],
            normal: V::z(),
            thickness,
            reach: 1.0,
        }
    }

    /// Guards one sheet counted as two sides: a single sheet between the sides of a wall thinner
    /// than twice the side tolerance is within the tolerance of both, and the two triangles it
    /// is made of both hit the segment on their shared diagonal. Still one side, never both; with
    /// the two sides present the wall is kept, the sides' positions and separation measured.
    #[test]
    fn one_sheet_never_counts_for_both_sides() {
        let (x, y) = (V::x(), V::y());
        let w = wall(0.4);
        let mid: Vec<[V; 3]> = square(V::zeros(), x, y).to_vec();
        let out = wall_sides(&mid, &w, &TOL);
        assert_eq!(out.segments, vec![Segment::OneSide; 3], "{out:?}");
        assert!(!out.kept());

        // The two sides, each facing out (front along +z, back along -z), 0.05 off at the back.
        let mut sides: Vec<[V; 3]> = square(V::new(0.0, 0.0, 0.2), x, y).to_vec();
        sides.extend(square(V::new(0.0, 0.0, -0.25), y, x));
        let out = wall_sides(&sides, &w, &TOL);
        assert!(out.kept(), "{out:?}");
        assert!((out.mean_separation() - 0.45).abs() < 1e-12);
        assert!((out.worst_side() - 0.05).abs() < 1e-12);

        // The same two sheets facing in: not the sides of the wall.
        let mut inward: Vec<[V; 3]> = square(V::new(0.0, 0.0, 0.2), y, x).to_vec();
        inward.extend(square(V::new(0.0, 0.0, -0.2), x, y));
        assert_eq!(wall_sides(&inward, &w, &TOL).failed(), 3);
    }

    /// Guards a third sheet not failing: with both sides present, a further sheet inside the wall
    /// or outside it fails every segment it crosses, though the two hits nearest the true sides
    /// would pass.
    #[test]
    fn a_third_sheet_fails_the_wall() {
        let (x, y) = (V::x(), V::y());
        let w = wall(1.0);
        let mut sides: Vec<[V; 3]> = square(V::new(0.0, 0.0, 0.5), x, y).to_vec();
        sides.extend(square(V::new(0.0, 0.0, -0.5), y, x));
        assert!(wall_sides(&sides, &w, &TOL).kept());
        for z in [0.0, 0.8, -0.45] {
            let mut three = sides.clone();
            three.extend(square(V::new(0.0, 0.0, z), x, y));
            let out = wall_sides(&three, &w, &TOL);
            assert_eq!(out.segments, vec![Segment::Failed { hits: 3 }; 3], "a sheet at z = {z}: {out:?}");
        }
    }

    /// Guards a bridge with no vertex in the gap not being found: a ledge 0.5 above a floor, the
    /// gap volume between them less the error bands; one large triangle that crosses the gap
    /// diagonally with every vertex far outside it gives its clipped area. Without it, nothing;
    /// with the floor missing under the probes, the passage is not kept either.
    #[test]
    fn a_bridge_with_no_vertex_in_the_gap_is_found() {
        let (x, y, z) = (V::x(), V::y(), V::z());
        let floor: Vec<[V; 3]> = square(V::zeros(), x * 3.0, y * 3.0).to_vec();
        let ledge: Vec<[V; 3]> = square(V::new(-1.5, 0.0, 0.5), x * 1.5, y * 3.0).to_vec();
        let region = Passage {
            gap: OrientedBox { centre: V::new(-1.5, 0.0, 0.25), axes: [x, y, z], half: [1.0, 1.0, 0.15] },
            probes: [V::new(1.0, 0.0, -0.5), V::new(-1.0, 0.0, -0.5)]
                .into_iter()
                .zip([0.5, 1.0])
                .map(|(start, at)| Probe { start, direction: z, length: 2.0, at })
                .collect(),
        };
        let both: Vec<[V; 3]> = floor.iter().chain(&ledge).copied().collect();
        let clean = passage(&both, &region, &TOL);
        assert_eq!((clean.bridge_area, clean.present, clean.probes), (0.0, 2, 2));
        assert!(clean.kept(0.0));

        // A triangle in the plane x = -1.5 + (z - 0.25): its vertices at z = -5 and z = 5.
        let bridge = [V::new(-6.75, -10.0, -5.0), V::new(-6.75, 10.0, -5.0), V::new(3.25, 0.0, 5.0)];
        assert!(bridge.iter().all(|p| (p - region.gap.centre).abs().z > region.gap.half[2]));
        let mut bridged = both.clone();
        bridged.push(bridge);
        let out = passage(&bridged, &region, &TOL);
        // In the box: the slab |z - 0.25| ≤ 0.15 of the plane, |y| ≤ 1: a parallelogram of
        // 2 × 0.3·√2.
        assert!((out.bridge_area - 0.6 * 2f64.sqrt()).abs() < 1e-9, "{out:?}");
        assert!(!out.kept(0.0));

        let no_floor = passage(&ledge, &region, &TOL);
        assert_eq!((no_floor.bridge_area, no_floor.present), (0.0, 1));
        assert!(!no_floor.kept(0.0), "missing geometry passed");
    }
}
