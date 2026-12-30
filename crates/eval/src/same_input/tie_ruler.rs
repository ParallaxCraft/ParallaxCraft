//! The reference's triangulated tie points as a ruler of surfaces that neither surface made (bead
//! pxc-ivmi, after pxc-4qct). The reference mesh favours a surface made from its own depth maps
//! (pxc-l0zq); a tie point comes from the shared cameras and the photos' features alone. It is
//! still the reference's own, so a bias would favour the reference, and it lies on texture only.
//!
//! **What it can tell.** The ties err too: on the checker's board, whose plane is known, only 0.71
//! of them lie within 2 cells of the true plane, and two surfaces differ by about half as much here
//! as against the board (`checker_truth.rs`). So a share near 0.7 is the ceiling, not a poor
//! surface, a true difference is larger than the one shown, and one inside the interval says
//! nothing: thousands of ties (`gopro-415`) resolve half a point, a hundred do not.
//!
//! A tie is compared with a plane fitted the same way to each surface near it ([`Mesh::fit`]), not
//! with the nearest surface point: the nearest point of a rough surface is always nearer than the
//! surface it stands for. Only ties whose formal error along the plane's normal is below
//! [`SHARP_CELLS`] count, and the two surfaces are compared on the ties where both have a plane.

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use super::measure::{Fit, Mesh};
use super::{Row, pose_of};

type V = Vector3<f64>;

/// The most a tie's formal error along the normal may be, in reference cells.
const SHARP_CELLS: f64 = 0.7;
/// Fewest cameras of a tie: two rays always meet within their plane's error.
const MIN_CAMERAS: usize = 3;
/// How far from the tie a surface is looked for, in cells; no surface there is a hole, not an error.
const REACH_CELLS: f64 = 8.0;
/// The radius of the surface patch a plane is fitted to, in cells.
const PATCH_CELLS: f64 = 4.0;
/// The two planes describe the same side of the same surface above this cosine.
const SAME_SIDE: f64 = 0.8;
/// The side of the blocks of ties that count as one draw in the interval, in cells: neighbouring
/// ties share the error of the surface under them.
const BLOCK_CELLS: f64 = 64.0;

/// A tie point: its place and the covariance of a 1 px error in each of its projections.
#[derive(Debug, Clone)]
pub struct Tie {
    pub x: V,
    pub covariance: Matrix3<f64>,
}

impl Tie {
    /// The formal error along the unit vector `n`.
    fn sigma(&self, n: &V) -> f64 {
        n.dot(&(self.covariance * n)).max(0.0).sqrt()
    }
}

/// The tie points of a reference project that [`MIN_CAMERAS`] or more of its cameras see.
pub fn ties(chunk: &craft_psx::Chunk, points: &craft_psx::tie::TiePoints) -> Vec<Tie> {
    let mut cameras: BTreeMap<u32, (V, f64)> = BTreeMap::new();
    for c in chunk.cameras.iter().filter(|c| c.enabled) {
        let Some(t) = &c.transform else { continue };
        let Some(k) = chunk.sensor(c.sensor_id).and_then(|s| s.calibration.as_ref()) else { continue };
        cameras.insert(c.id, (pose_of(t).centre(), k.term("f")));
    }
    let mut seen: BTreeMap<u32, Vec<(V, f64)>> = BTreeMap::new();
    for (camera, projections) in &points.projections {
        let Some(c) = cameras.get(camera) else { continue };
        for track in projections.iter().filter_map(|p| p.track) {
            seen.entry(track).or_default().push(*c);
        }
    }
    let none = Vec::new();
    points
        .points
        .values()
        .flatten()
        .filter_map(|p| tie(V::from(p.position), seen.get(&p.track).unwrap_or(&none)))
        .collect()
}

/// A tie at `x` seen from `cameras` (centre, focal length in pixels): each view holds the point
/// across its ray to one pixel, f / d per unit, and not at all along it.
fn tie(x: V, cameras: &[(V, f64)]) -> Option<Tie> {
    if cameras.len() < MIN_CAMERAS {
        return None;
    }
    let mut information = Matrix3::zeros();
    for (c, f) in cameras {
        let d = x - c;
        let u = d.normalize();
        information += (Matrix3::identity() - u * u.transpose()) * (f / d.norm()).powi(2);
    }
    let covariance = information.try_inverse()?;
    covariance.iter().all(|v| v.is_finite()).then_some(Tie { x, covariance })
}

/// One sharp tie against two surfaces: the plane of each where it has one.
#[derive(Debug, Clone, Copy)]
pub struct Judged {
    pub x: V,
    pub ours: Option<Fit>,
    pub reference: Option<Fit>,
}

/// The sharp ties with a plane of either surface. The error is taken along the reference's normal
/// where it has one, so the choice of ties does not follow our surface.
pub fn judge(ties: &[Tie], ours: &Mesh, reference: &Mesh, cell: f64) -> Vec<Judged> {
    let fit = |m: &Mesh, x: &V| m.fit((*x).into(), REACH_CELLS * cell, PATCH_CELLS * cell, cell);
    ties.par_iter()
        .filter_map(|t| {
            let (o, r) = (fit(ours, &t.x), fit(reference, &t.x));
            let sharp = t.sigma(&r.or(o)?.normal) < SHARP_CELLS * cell;
            sharp.then_some(Judged { x: t.x, ours: o, reference: r })
        })
        .collect()
}

/// The mean of paired differences and the half width of its 95 % interval, with the differences of
/// one block of [`BLOCK_CELLS`] as one draw.
fn paired(d: &[(V, f64)], cell: f64) -> (f64, f64) {
    let n = d.len() as f64;
    let mean = d.iter().map(|(_, e)| e).sum::<f64>() / n;
    let mut blocks: BTreeMap<[i64; 3], f64> = BTreeMap::new();
    for (x, e) in d {
        let k = [x.x, x.y, x.z].map(|v| (v / (BLOCK_CELLS * cell)).floor() as i64);
        *blocks.entry(k).or_default() += e - mean;
    }
    let g = blocks.len() as f64;
    let sum: f64 = blocks.values().map(|s| s * s).sum();
    (mean, 1.96 * (sum * g / (g - 1.0)).sqrt() / n)
}

/// The rows of judged ties, `<name>_*`: `count` (the ties both surfaces are compared on), of each
/// surface `held_share` (the ties it has a plane at) and `within_1`, `_2`, `_3` cells, and of ours
/// the paired difference `minus_reference_within_<k>` with its interval `.._ci95`.
pub fn put(name: &str, judged: &[Judged], cell: f64, row: &mut Row) {
    if judged.is_empty() {
        return;
    }
    let all = judged.len() as f64;
    let held = |f: fn(&Judged) -> bool| judged.iter().filter(|j| f(j)).count() as f64 / all;
    row.ours.insert(format!("{name}_held_share"), held(|j| j.ours.is_some()));
    row.reference.insert(format!("{name}_held_share"), held(|j| j.reference.is_some()));
    let both: Vec<(V, f64, f64)> = judged
        .iter()
        .filter_map(|j| {
            let (o, r) = (j.ours?, j.reference?);
            (o.normal.dot(&r.normal).abs() > SAME_SIDE).then_some((
                j.x,
                o.distance.abs() / cell,
                r.distance.abs() / cell,
            ))
        })
        .collect();
    row.ours.insert(format!("{name}_count"), both.len() as f64);
    if both.is_empty() {
        return;
    }
    for k in [1.0, 2.0, 3.0] {
        let share = |d: fn(&(V, f64, f64)) -> f64| {
            both.iter().filter(|t| d(t) <= k).count() as f64 / both.len() as f64
        };
        row.ours.insert(format!("{name}_within_{k}"), share(|t| t.1));
        row.reference.insert(format!("{name}_within_{k}"), share(|t| t.2));
        let d: Vec<(V, f64)> = both
            .iter()
            .map(|(x, o, r)| (*x, f64::from(u8::from(*o <= k)) - f64::from(u8::from(*r <= k))))
            .collect();
        let (mean, half) = paired(&d, cell);
        row.ours.insert(format!("{name}_minus_reference_within_{k}"), mean);
        if half.is_finite() {
            row.ours.insert(format!("{name}_minus_reference_within_{k}_ci95"), half);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square plate of side 40 around the origin at height `z(x)`, in faces of side `40 / n`.
    fn plate(n: usize, z: impl Fn(usize, usize) -> f64) -> Mesh {
        let at = |i: usize| i as f64 * 40.0 / n as f64 - 20.0;
        let mut positions = Vec::new();
        for i in 0..=n {
            positions.extend((0..=n).map(|j| [at(i), at(j), z(i, j)]));
        }
        let mut faces = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let a = (i * (n + 1) + j) as u32;
                let b = a + n as u32 + 1;
                faces.extend([[a, b, a + 1], [b, b + 1, a + 1]]);
            }
        }
        Mesh::new(&positions, &faces, 4.0)
    }

    /// A rough surface around z = 0 and a smooth one displaced by 1.5 cells: the nearest point of
    /// the rough one is no measure of it, the plane is, however large the faces are (two faces of
    /// 40 cells, which a patch of 4 cells only cuts). A tie over a hole is not held and not
    /// compared, and one with a large error along the normal is left out.
    #[test]
    fn ties_measure_the_plane_of_each_surface() {
        let rough = plate(80, |i, j| if (i + j) % 2 == 0 { 0.8 } else { -0.8 });
        let displaced = plate(1, |_, _| 1.5);
        let sharp = Matrix3::identity() * 0.01;
        let tie = |x: f64, y: f64, covariance| Tie { x: V::new(x, y, 0.0), covariance };
        let mut ties: Vec<Tie> =
            (0..20).map(|k| tie(f64::from(k) - 10.0, 0.3 * f64::from(k) - 3.0, sharp)).collect();
        ties.push(tie(0.0, 0.0, Matrix3::from_diagonal(&V::new(0.01, 0.01, 1.0))));
        ties.push(tie(100.0, 0.0, sharp));
        let judged = judge(&ties, &displaced, &rough, 1.0);
        assert_eq!(judged.len(), 20, "the loose tie and the one over no surface are out");
        for j in &judged {
            let (o, r) = (j.ours.expect("a plane"), j.reference.expect("a plane"));
            assert!((o.distance.abs() - 1.5).abs() < 1e-9, "{}", o.distance);
            assert!(r.distance.abs() < 0.1, "{}", r.distance);
        }
        let mut row = Row::default();
        put("ties", &judged, 1.0, &mut row);
        assert_eq!(row.ours["ties_within_1"], 0.0);
        assert_eq!(row.ours["ties_within_2"], 1.0);
        assert_eq!(row.reference["ties_within_1"], 1.0);
        assert_eq!(row.ours["ties_minus_reference_within_1"], -1.0);
        assert_eq!(row.ours["ties_count"], 20.0);
    }

    /// The formal error of a tie is that of its rays: seen from one side at distance d with
    /// focal f, across the rays about d / f / sqrt(n), and along them larger by the short baseline.
    #[test]
    fn a_tie_is_loose_along_its_rays() {
        let cameras: Vec<(V, f64)> =
            [-1.0, 0.0, 1.0].iter().map(|x| (V::new(*x, 0.0, -10.0), 1000.0)).collect();
        assert!(tie(V::zeros(), &cameras[..2]).is_none());
        let t = tie(V::zeros(), &cameras).expect("three rays");
        assert!((t.sigma(&V::y()) / (0.01 / 3f64.sqrt()) - 1.0).abs() < 0.01);
        assert!(t.sigma(&V::z()) > 5.0 * t.sigma(&V::x()));
    }

    /// Ties that share a block are one draw: copying each tie ten times narrows nothing.
    #[test]
    fn copies_of_a_tie_do_not_narrow_the_interval() {
        let d: Vec<(V, f64)> =
            (0..50).map(|k| (V::new(f64::from(k) * 100.0, 0.0, 0.0), f64::from(k % 3 - 1))).collect();
        let copies: Vec<(V, f64)> = d.iter().flat_map(|t| std::iter::repeat_n(*t, 10)).collect();
        let (a, b) = (paired(&d, 1.0), paired(&copies, 1.0));
        assert!((a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12, "{a:?} {b:?}");
    }
}
