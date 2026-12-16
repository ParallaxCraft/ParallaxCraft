//! What the truth says about a capture, computed once when a fixture is made: which sample
//! points each camera truly sees, the shared points of each pair, the components, and the
//! observability of a hard case (plans/fv/evaluation.md §8.3 "Hard-case manifests").
//!
//! Projections here come from the stated equations ([`parallaxcraft_eval::analytic`]); the
//! production camera crate gives only the renderer's rays of the sample grid, the valid region
//! of each calibration (the domain) and the edge rays of the term scaling.
//!
//! **Observability check.** The Jacobian of every observation with respect to the camera
//! rotations and centres, the points and the declared free calibration terms (one sensor) is
//! formed by central differences of the stated projection equations, never from the production
//! adjustment, whose decision it checks. Observations are whitened (σ = 1 px). Each calibration
//! term is scaled to its image effect at the edge of the image (a unit of the term moves the
//! farthest edge pixel by one pixel; plans/fv/sparse.md §5.6 Parameters row), poses and points
//! to unit column norm, so a change of parameter unit changes nothing. The seven freedoms of the
//! similarity datum are null in that Jacobian (checked). The null space of the Jacobian holds the
//! datum and the null directions beyond it; a gap between null and kept singular values that is
//! not clear is "observability not established", and the fixture is not made. A named quantity
//! is unobservable when the null space has a share in its datum-invariant functionals, so the
//! datum itself never counts: a calibration term (its own column), `rotation` (the rotations of
//! the cameras against each other), `translation` (the camera centres modulo the similarity),
//! `structure` (the points against the cameras, beyond the centres alone) and `link` (the
//! rotation of one group of cameras against the other).
//! The translation of the cameras is also unobservable when all camera centres coincide: the
//! stations then cannot carry the scale of the datum (pure rotation), whatever the local rank
//! says at finite point depths.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, Matrix3, Vector3};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_eval::analytic;
use parallaxcraft_types::sensor::FrameTerm;
use rayon::prelude::*;

use crate::Shot;
use crate::scene::{Scene, Surface};

/// Whether the segment from `eye` to `x` is free of surfaces.
pub fn unoccluded(scene: &Scene, eye: &Vector3<f64>, x: &Vector3<f64>) -> bool {
    let d = x - eye;
    let dist = d.norm();
    if dist <= 0.0 {
        return false;
    }
    match scene.trace(eye, &(d / dist)) {
        Some(hit) => hit.distance >= dist * (1.0 - 1e-6) - 1e-6,
        None => true,
    }
}

/// One observation of a sample point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub shot: usize,
    pub pixel: [f64; 2],
    /// The field angle of the point in the camera, radians.
    pub theta: f64,
}

/// A surface point found by a camera's sample grid, with every camera that truly sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub point: Vector3<f64>,
    pub surface: Surface,
    pub seen: Vec<Seen>,
}

/// The largest angle between the viewing ray and the surface plane at which a point counts as
/// seen: views more grazing than 84° from the normal carry no features.
const MIN_FACING: f64 = 0.1;

/// Where the shot sees `x` (with its normal `n`): in the raster by the stated equations, inside
/// the valid region of its calibration, facing it, and not hidden.
pub fn sees(scene: &Scene, shot: &Shot, camera: &Camera, x: &Vector3<f64>, n: &Vector3<f64>) -> Option<Seen> {
    let pixel = shot.analytic_pixel(x)?;
    let p = shot.pose.scene_to_camera(x);
    if !camera.model_radius(&p).is_some_and(|r| r <= camera.valid_radius()) {
        return None;
    }
    let eye = shot.pose.centre();
    let to_eye = (eye - x).normalize();
    if n.dot(&to_eye).abs() < MIN_FACING || !unoccluded(scene, &eye, x) {
        return None;
    }
    Some(Seen { shot: 0, pixel, theta: p.x.hypot(p.y).atan2(p.z) })
}

/// The cameras of the shots.
pub fn cameras(shots: &[Shot]) -> Result<Vec<Camera>, crate::SynthError> {
    shots.iter().map(|s| s.lens.camera(s.width, s.height)).collect()
}

/// The sample pool: from each shot, a grid of `grid × grid·h/w` rays through its pixels; each
/// hit on a textured surface (not water, not the moving backdrop) with every shot that sees it.
pub fn pool(scene: &Scene, shots: &[Shot], cams: &[Camera], grid: u32) -> Vec<Sample> {
    let mut seeds: Vec<(Vector3<f64>, Vector3<f64>, Surface)> = Vec::new();
    for (shot, camera) in shots.iter().zip(cams) {
        let gx = grid;
        let gy = (u64::from(grid) * u64::from(shot.height) / u64::from(shot.width.max(1))).max(1) as u32;
        let eye = shot.pose.centre();
        let rays = crate::render::Rays::new(*camera);
        for j in 0..gy {
            for i in 0..gx {
                let x = (f64::from(i) + 0.5) * f64::from(shot.width) / f64::from(gx) - 0.5;
                let y = (f64::from(j) + 0.5) * f64::from(shot.height) / f64::from(gy) - 0.5;
                let Some(d) = rays.ray(&shot.pose, nalgebra::Vector2::new(x, y)) else {
                    continue;
                };
                if let Some(hit) = scene.trace(&eye, &d)
                    && !matches!(hit.surface, Surface::Water | Surface::Backdrop)
                {
                    seeds.push((hit.point, hit.normal, hit.surface));
                }
            }
        }
    }
    seeds
        .into_par_iter()
        .map(|(point, normal, surface)| {
            let seen = shots
                .iter()
                .zip(cams)
                .enumerate()
                .filter_map(|(k, (shot, camera))| {
                    sees(scene, shot, camera, &point, &normal).map(|s| Seen { shot: k, ..s })
                })
                .collect();
            Sample { point, surface, seen }
        })
        .collect()
}

/// The shared sample points of each pair of shots (`a < b`), counting only observations that
/// `keep` accepts.
pub fn pair_counts(samples: &[Sample], keep: impl Fn(&Seen) -> bool) -> BTreeMap<(usize, usize), usize> {
    let mut counts = BTreeMap::new();
    for s in samples {
        let seen: Vec<usize> = s.seen.iter().filter(|o| keep(o)).map(|o| o.shot).collect();
        for (i, &a) in seen.iter().enumerate() {
            for &b in &seen[i + 1..] {
                *counts.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }
    counts
}

/// The components of the graph of `n` shots with the edges `edges`, each sorted, in the order
/// of their first shot.
pub fn components(n: usize, edges: impl Iterator<Item = (usize, usize)>) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (a, b) in edges {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let r = root(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    groups.into_values().collect()
}

/// The result of the observability check.
#[derive(Clone, Debug, PartialEq)]
pub struct Observability {
    /// The named quantities that a null direction beyond the datum touches, sorted.
    pub unobservable: Vec<String>,
    /// The null directions beyond the datum.
    pub null_directions: usize,
    /// The largest null and the smallest kept singular value, relative to the largest.
    pub largest_null: f64,
    pub smallest_kept: f64,
    pub points: usize,
    pub observations: usize,
    pub columns: usize,
}

/// A singular value below this share of the largest is a null direction.
pub const NULL_LIMIT: f64 = 1e-8;
/// The smallest kept singular value must be above this share of the largest: between the two
/// limits the decision is "observability not established".
pub const KEPT_LIMIT: f64 = 1e-5;
/// A null direction touches a named quantity when its share in the quantity's columns is above
/// this.
pub const SHARE_LIMIT: f64 = 1e-4;

/// The input of the observability check: the shots (one sensor: the lens of the first shot),
/// the points and their observations (shot, point), the free terms, and named groups of shots
/// whose relative pose is a named quantity (`link`).
#[derive(Debug)]
pub struct Problem<'a> {
    pub shots: &'a [Shot],
    pub points: &'a [Vector3<f64>],
    pub observations: &'a [(usize, usize)],
    pub free: &'a [FrameTerm],
    /// Shots whose poses form the quantity `link` (the second group of a two-group case).
    pub link: &'a [usize],
}

fn rotate(r: &Matrix3<f64>, delta: &Vector3<f64>) -> Matrix3<f64> {
    r * nalgebra::Rotation3::new(*delta).into_inner()
}

/// The pixel of point `x` in shot `s` with the rotation increment `delta`, the centre `c` and
/// the terms `terms`.
fn project(
    s: &Shot,
    delta: &Vector3<f64>,
    c: &Vector3<f64>,
    x: &Vector3<f64>,
    terms: &[f64; 13],
) -> Option<[f64; 2]> {
    let r = rotate(&s.pose.rotation.to_rotation_matrix().into_inner(), delta);
    analytic::pixel(s.lens.analytic(), terms, s.width, s.height, &(r * (x - c)))
}

/// The observability check (module document). `None` when the problem has no observation.
pub fn observability(problem: &Problem<'_>) -> Result<Observability, String> {
    let shots = problem.shots;
    let Some(first) = shots.first() else { return Err("no shot".into()) };
    let terms0 = first.lens.terms.to_array();
    let (nc, np, nt) = (shots.len(), problem.points.len(), problem.free.len());
    let cols = 6 * nc + 3 * np + nt;
    let rows = 2 * problem.observations.len();
    if rows == 0 {
        return Err("no observation".into());
    }
    let scale = problem.points.iter().map(|p| p.norm()).fold(1.0, f64::max);
    let mut j = DMatrix::<f64>::zeros(rows, cols);
    for (k, &(si, pi)) in problem.observations.iter().enumerate() {
        let s = &shots[si];
        let c0 = s.pose.centre();
        let x0 = problem.points[pi];
        let mut put = |col: usize, f: &dyn Fn(f64) -> Option<[f64; 2]>, h: f64| -> Result<(), String> {
            let (Some(a), Some(b)) = (f(h), f(-h)) else {
                return Err(format!("observation {k} leaves the domain under a difference step"));
            };
            j[(2 * k, col)] = (a[0] - b[0]) / (2.0 * h);
            j[(2 * k + 1, col)] = (a[1] - b[1]) / (2.0 * h);
            Ok(())
        };
        let z = Vector3::zeros();
        for a in 0..3 {
            let e = Vector3::ith(a, 1.0);
            put(6 * si + a, &|h| project(s, &(e * h), &c0, &x0, &terms0), 1e-6)?;
            put(6 * si + 3 + a, &|h| project(s, &z, &(c0 + e * h), &x0, &terms0), 1e-6 * scale)?;
            put(6 * nc + 3 * pi + a, &|h| project(s, &z, &c0, &(x0 + e * h), &terms0), 1e-6 * scale)?;
        }
        for (t, term) in problem.free.iter().enumerate() {
            let idx = term.index();
            let h = if idx < 3 { 1e-4 } else { 1e-7 };
            put(
                6 * nc + 3 * np + t,
                &|h| {
                    let mut terms = terms0;
                    terms[idx] += h;
                    project(s, &z, &c0, &x0, &terms)
                },
                h,
            )?;
        }
    }
    // Column scales: calibration terms by their effect at the image edge, the rest to unit norm.
    let mut d = vec![1.0; cols];
    for (col, dj) in d.iter_mut().enumerate().take(6 * nc + 3 * np) {
        let norm = j.column(col).norm();
        if norm > 0.0 {
            *dj = norm;
        }
    }
    let edge = edge_rays(first)?;
    for (t, term) in problem.free.iter().enumerate() {
        let idx = term.index();
        let h = if idx < 3 { 1e-4 } else { 1e-7 };
        let mut effect: f64 = 0.0;
        for ray in &edge {
            let mut plus = terms0;
            let mut minus = terms0;
            plus[idx] += h;
            minus[idx] -= h;
            let m = first.lens.analytic();
            if let (Some(a), Some(b)) = (
                analytic::pixel(m, &plus, first.width, first.height, ray),
                analytic::pixel(m, &minus, first.width, first.height, ray),
            ) {
                effect = effect.max(((a[0] - b[0]).hypot(a[1] - b[1])) / (2.0 * h));
            }
        }
        if effect > 0.0 {
            d[6 * nc + 3 * np + t] = effect;
        }
    }
    for (col, dj) in d.iter().enumerate() {
        j.column_mut(col).scale_mut(1.0 / dj);
    }
    // The similarity datum: translation, rotation, scale, in the scaled parameters.
    let mut g = DMatrix::<f64>::zeros(7, cols);
    for (k, s) in shots.iter().enumerate() {
        let c = s.pose.centre();
        for a in 0..3 {
            let e = Vector3::ith(a, 1.0);
            let ec = e.cross(&c);
            for b in 0..3 {
                g[(a, 6 * k + 3 + b)] = e[b];
                g[(3 + a, 6 * k + b)] = -e[b];
                g[(3 + a, 6 * k + 3 + b)] = ec[b];
            }
        }
        for b in 0..3 {
            g[(6, 6 * k + 3 + b)] = c[b];
        }
    }
    for (k, x) in problem.points.iter().enumerate() {
        for a in 0..3 {
            let e = Vector3::ith(a, 1.0);
            let ex = e.cross(x);
            for b in 0..3 {
                g[(a, 6 * nc + 3 * k + b)] = e[b];
                g[(3 + a, 6 * nc + 3 * k + b)] = ex[b];
            }
        }
        for b in 0..3 {
            g[(6, 6 * nc + 3 * k + b)] = x[b];
        }
    }
    for (col, scale) in d.iter().enumerate() {
        g.column_mut(col).scale_mut(*scale);
    }
    // The datum must be null in the Jacobian: a check of the parameterisation.
    for r in 0..7 {
        let gr = g.row(r).transpose();
        let n = gr.norm();
        if n > 0.0 && (&j * &gr).norm() / n > 1e-6 * j.norm() {
            return Err(format!("datum direction {r} is not null in the Jacobian"));
        }
    }
    if cols > rows {
        return Err(format!("{cols} parameters and only {rows} observation rows"));
    }
    let svd = nalgebra::linalg::SVD::try_new(j, false, true, 1e-15, 20_000)
        .ok_or_else(|| "the singular value decomposition did not converge".to_string())?;
    let v_t = svd.v_t.ok_or_else(|| "no right singular vectors".to_string())?;
    let sigma = svd.singular_values;
    let largest = sigma.iter().copied().fold(0.0, f64::max);
    if largest <= 0.0 {
        return Err("the Jacobian is zero".into());
    }
    let mut null: Vec<usize> = Vec::new();
    let (mut largest_null, mut smallest_kept) = (0.0f64, f64::INFINITY);
    for (i, s) in sigma.iter().enumerate() {
        let rel = s / largest;
        if rel < NULL_LIMIT {
            null.push(i);
            largest_null = largest_null.max(rel);
        } else {
            smallest_kept = smallest_kept.min(rel);
        }
    }
    if smallest_kept < KEPT_LIMIT {
        return Err(format!(
            "observability not established: the smallest kept singular value is {smallest_kept:.3e} of the largest"
        ));
    }
    // The null space (datum included), one column per null direction.
    let n_mat = DMatrix::from_fn(cols, null.len(), |r, c| v_t[(null[c], r)]);
    let centre_cols: Vec<usize> = (0..nc).flat_map(|k| 6 * k + 3..6 * k + 6).collect();
    let rot_cols: Vec<usize> = (0..nc).flat_map(|k| 6 * k..6 * k + 3).collect();
    let pc_cols: Vec<usize> = centre_cols.iter().copied().chain(6 * nc..6 * nc + 3 * np).collect();
    let datum_on = |cols_: &[usize]| -> Vec<Vec<f64>> {
        (0..7).map(|r| cols_.iter().map(|&c| g[(r, c)]).collect()).collect()
    };
    let p_centres = share_outside(&n_mat, &centre_cols, &datum_on(&centre_cols));
    let p_pc = share_outside(&n_mat, &pc_cols, &datum_on(&pc_cols));
    let p_rot = share_outside(&n_mat, &rot_cols, &datum_on(&rot_cols));
    let mut unobservable: Vec<String> = Vec::new();
    for (t, term) in problem.free.iter().enumerate() {
        if n_mat.row(6 * nc + 3 * np + t).norm() > SHARE_LIMIT {
            unobservable.push(term.name().to_string());
        }
    }
    if p_rot > SHARE_LIMIT {
        unobservable.push("rotation".into());
    }
    let centres: Vec<Vector3<f64>> = shots.iter().map(|s| s.pose.centre()).collect();
    let spread = centres.iter().map(|c| (c - centres[0]).norm()).fold(0.0, f64::max);
    if p_centres > SHARE_LIMIT || spread <= 1e-9 * scale {
        unobservable.push("translation".into());
    }
    // Points against the cameras: the relative geometry of points and centres beyond the
    // relative geometry of the centres alone (the projectors are nested).
    if (p_pc * p_pc - p_centres * p_centres).max(0.0).sqrt() > SHARE_LIMIT {
        unobservable.push("structure".into());
    }
    if !problem.link.is_empty() && problem.link.len() < nc {
        // The rotation of the link group against the rest: per axis, +1/|B| on the group's
        // rotation columns and −1/|A| on the others.
        let (nb, na) = (problem.link.len() as f64, (nc - problem.link.len()) as f64);
        let mut share2 = 0.0;
        for a in 0..3 {
            let mut w = vec![0.0; cols];
            for k in 0..nc {
                w[6 * k + a] = if problem.link.contains(&k) { 1.0 / nb } else { -1.0 / na };
            }
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            for c in 0..null.len() {
                let dot: f64 = (0..cols).map(|r| w[r] * n_mat[(r, c)]).sum::<f64>() / norm;
                share2 += dot * dot;
            }
        }
        if share2.sqrt() > SHARE_LIMIT {
            unobservable.push("link".into());
        }
    }
    unobservable.sort();
    Ok(Observability {
        unobservable,
        null_directions: null.len().saturating_sub(7),
        largest_null,
        smallest_kept,
        points: np,
        observations: problem.observations.len(),
        columns: cols,
    })
}

/// The share of the columns `n` (restricted to the coordinates `cols`) outside the span of the
/// vectors `datum` (on the same coordinates): the Frobenius norm of the projection onto the
/// datum-invariant functionals of those coordinates.
fn share_outside(n: &DMatrix<f64>, cols: &[usize], datum: &[Vec<f64>]) -> f64 {
    // An orthonormal basis of the datum's span by Gram-Schmidt, dropping dependent vectors.
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for g in datum {
        let mut v = g.clone();
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                v.iter_mut().zip(b).for_each(|(x, y)| *x -= dot * y);
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-9 * scale.max(1e-300) {
            v.iter_mut().for_each(|x| *x /= norm);
            basis.push(v);
        }
    }
    let mut total = 0.0;
    for c in 0..n.ncols() {
        let mut x: Vec<f64> = cols.iter().map(|&r| n[(r, c)]).collect();
        for b in &basis {
            let dot: f64 = x.iter().zip(b).map(|(p, q)| p * q).sum();
            x.iter_mut().zip(b).for_each(|(p, q)| *p -= dot * q);
        }
        total += x.iter().map(|p| p * p).sum::<f64>();
    }
    total.sqrt()
}

/// Rays (camera frame) through pixels along the image edge of `shot`, from the stated
/// equations' domain: the renderer's camera back-projects the edge pixels.
fn edge_rays(shot: &Shot) -> Result<Vec<Vector3<f64>>, String> {
    let camera = shot.lens.camera(shot.width, shot.height).map_err(|e| e.to_string())?;
    let (w, h) = (f64::from(shot.width) - 1.0, f64::from(shot.height) - 1.0);
    let mut out = Vec::new();
    for i in 0..=16 {
        let t = f64::from(i) / 16.0;
        for (x, y) in [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)] {
            if let Ok(ray) = camera.back_project(&nalgebra::Vector2::new(x, y)) {
                out.push(ray.direction.into_inner());
            }
        }
    }
    if out.is_empty() {
        return Err("no edge pixel back-projects".into());
    }
    Ok(out)
}
