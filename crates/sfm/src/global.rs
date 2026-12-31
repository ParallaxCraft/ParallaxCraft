//! The global engine and the hybrid start of the M1-18 trial (plans/fv/sparse.md §5.5, the Global
//! row and the note "The global engine is the M1-18 trial"; D23.3). A second [`crate::Reconstructor`]:
//! it gives the parts of a view-graph component as the incremental engine does, and the link
//! decision and the end sequence after it are the same code.
//!
//! **Global** ([`reconstruct`]), for one component of the view graph:
//! 1. The start calibration and the rotation of each verified pair that the pairs' own points and
//!    their triangles give ([`crate::evidence`]), then the rotations of the images by
//!    [`crate::rotavg`]; each component of the averaged rotations is a part of its own (largest
//!    first), as the starts of the incremental engine are.
//! 2. The positions of the cameras and the points of a part together (Pan et al. 2024, §3.2):
//!    unknowns the camera centres `c_i`, the points `X_k` of the tracks that two or more of its
//!    images see, and a free depth `d_ik ≥ 0` per observation, from a seeded random start in
//!    [-1, 1]; the residual `v_ik − d_ik (X_k − c_i)` with `v_ik` the unit ray of the observation
//!    turned into the scene by the averaged rotation, under a Huber loss. Our solver:
//!    Levenberg–Marquardt with the depths eliminated per observation and the points per track
//!    (Schur), the reduced system of the centres factored, one centre held (the gauge of the
//!    translation; the scale is held by the damping). An image with fewer observations than
//!    N_min on tracks of the part has no position (it could not pass the pose-validity rule).
//! 3. The rank test of the solution (sparse §5.5: "the position solve passes a rank check after
//!    its gauge is removed (a connected direction graph does not show rank)"): the reduced
//!    system of the centres without damping, the scale direction made stiff, Jacobi-scaled; its
//!    smallest over its largest eigenvalue (inverse and power iteration on its factor, no dense
//!    eigen decomposition) at least [`crate::params::GlobalParams::position_condition_limit`].
//!    Points whose rays are parallel give no evidence there. A part that fails stays a failure
//!    (`positions_not_determined`): the trial records it.
//! 4. Then the rules of the incremental engine: points by the rules of a new point
//!    ([`crate::grow::revive_points`]), the hard criteria of a start on them (points and median
//!    triangulation angle), the growth-stage global adjustment of M1-05 with the staged
//!    calibration terms ([`crate::grow::global_adjust`], [`crate::grow::staged_terms`]), the
//!    pose-validity rule after each round, a later part starting from the calibration of the
//!    part before with the most images of the sensor ([`crate::grow::Prior`]).
//!
//! A continued run (a base, sparse §5.5 "Continuing an orientation") grows from its base: the
//! global engine has no growth, so it runs the incremental engine there.
//!
//! **Hybrid** ([`hybrid_rotations`]): the incremental engine with the averaged rotations of its
//! component as the start of each new pose (grow.rs: a two-point translation in RANSAC with the
//! rotation known, then the same refinement and pose-validity rule).
//!
//! Deterministic (D24): fixed orders, seeds from the component seed, sequential sums.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Cholesky, DMatrix, DVector, Matrix3, UnitQuaternion, Vector3};
use parallaxcraft_camera::Camera;
use parallaxcraft_geometry::sample::{Sampler, mix_seed};
use parallaxcraft_types::Pose;

use crate::grow::{self, Prior, Reconstruction, global_adjust, revive_points, staged_terms};
use crate::input::SensorStart;
use crate::model::{Ctx, Recon, camera_ray};
use crate::{evidence, rotavg};

/// The averaged rotations of the images of `images` with a usable start, by their component of
/// the averaging (the hybrid's start of each new pose; an image with no consistent rotation has
/// none).
pub fn hybrid_rotations(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    seed: u64,
) -> BTreeMap<u32, (usize, UnitQuaternion<f64>)> {
    let params = &ctx.params.global.rotation;
    let ep = &ctx.params.global.evidence;
    let cameras = evidence::calibrate(ctx, images, ep, seed);
    let edges = evidence::choose(&evidence::pairs(ctx, &cameras, images, ep), ep, params.outlier_deg);
    let averaged = rotavg::average(images, &edges, params);
    averaged.rotations.iter().filter_map(|(i, r)| Some((*i, (*averaged.component.get(i)?, *r)))).collect()
}

/// Reconstructs one component of the view graph by the global engine (module documentation).
pub fn reconstruct(ctx: &Ctx<'_>, images: &BTreeSet<u32>, seed: u64) -> Reconstruction {
    if ctx.input.base.is_some() {
        return grow::reconstruct_incremental(ctx, images, seed);
    }
    let gp = &ctx.params.global;
    let mut reasons: BTreeMap<u32, String> = BTreeMap::new();
    let mut usable: BTreeSet<u32> = BTreeSet::new();
    for &i in images {
        let Some(&s) = ctx.image_sensor.get(&i) else { continue };
        let sensor = &ctx.input.sensors[s];
        if let SensorStart::NoFocalLength { reason } = &sensor.start {
            reasons.insert(i, format!("no_focal_length: {reason}"));
            continue;
        }
        if let Err(e) = Camera::new(sensor.model, sensor.width, sensor.height, sensor.terms) {
            reasons.insert(i, format!("calibration_not_usable: {e}"));
            continue;
        }
        usable.insert(i);
    }
    let cameras = evidence::calibrate(ctx, &usable, &gp.evidence, seed);
    let found = evidence::pairs(ctx, &cameras, &usable, &gp.evidence);
    let edges = evidence::choose(&found, &gp.evidence, gp.rotation.outlier_deg);
    let averaged = rotavg::average(&usable, &edges, &gp.rotation);
    let in_edge: BTreeSet<u32> = edges.iter().flat_map(|e| [e.a, e.b]).collect();
    for &i in &usable {
        if !averaged.rotations.contains_key(&i) {
            let why = if in_edge.contains(&i) { "no_consistent_rotation" } else { "no_rotation_evidence" };
            reasons.insert(i, format!("no_valid_start: global: {why}"));
        }
    }
    let mut parts: Vec<Reconstruction> = Vec::new();
    for (c, comp) in averaged.components().into_iter().enumerate() {
        if comp.len() < 3 {
            for &i in &comp {
                reasons.insert(i, format!("no_valid_start: global: a part of {} images", comp.len()));
            }
            continue;
        }
        let prior = Prior::of(
            ctx,
            parts.iter().filter_map(|r| r.recon.as_ref()).map(|r| {
                (r.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(), r.poses.keys().copied().collect())
            }),
        );
        let part_seed = mix_seed(&[seed, 0x676c_6f62_616c, c as u64]);
        match part(ctx, &comp, &averaged.rotations, &cameras, &prior, part_seed) {
            Ok(r) => parts.push(r),
            Err(why) => {
                for &i in &comp {
                    reasons.insert(i, format!("no_valid_start: global: {why}"));
                }
            }
        }
    }
    let posed: BTreeSet<u32> =
        parts.iter().filter_map(|r| r.recon.as_ref()).flat_map(|r| r.poses.keys()).copied().collect();
    // A part keeps the reasons of its own images (left out, or refused by the pose rule).
    let explained: BTreeSet<u32> = parts.iter().flat_map(|r| r.not_oriented.keys()).copied().collect();
    reasons.retain(|i, _| !posed.contains(i) && !explained.contains(i));
    for &i in images {
        if !posed.contains(&i) && !explained.contains(&i) {
            reasons.entry(i).or_insert_with(|| "no_valid_start: global".into());
        }
    }
    let Some(mut last) = parts.pop() else {
        return Reconstruction {
            recon: None,
            start: None,
            not_oriented: reasons,
            earlier: vec![],
            base: vec![],
            base_links: vec![],
        };
    };
    // The reasons of the images no part posed go with the first part (the first reason of an
    // image over the parts is its reason, [`crate::ReconRecord::parts`]).
    match parts.first_mut() {
        Some(first) => first.not_oriented.extend(reasons),
        None => last.not_oriented.extend(reasons),
    }
    last.earlier = parts;
    last
}

/// One observation of the position solve.
#[derive(Clone, Copy, Debug)]
struct Obs {
    camera: usize,
    point: usize,
    /// The unit ray in the scene frame (the averaged rotation).
    v: Vector3<f64>,
}

/// One part: positions, the rank test, points, the hard start criteria, the adjustments.
fn part(
    ctx: &Ctx<'_>,
    comp: &BTreeSet<u32>,
    rotations: &BTreeMap<u32, UnitQuaternion<f64>>,
    starts: &BTreeMap<usize, Camera>,
    prior: &Prior,
    seed: u64,
) -> Result<Reconstruction, String> {
    let p = ctx.params;
    let gp = &p.global;
    let mut reasons: BTreeMap<u32, String> = BTreeMap::new();
    let mut cameras: BTreeMap<usize, Camera> = BTreeMap::new();
    for &i in comp {
        let Some(s) = ctx.usable_sensor(i) else { continue };
        if cameras.contains_key(&s) {
            continue;
        }
        // The calibration of an earlier part, else the one that the rotations were read with.
        let Some(camera) = prior.camera(s).or_else(|| starts.get(&s).copied()) else { continue };
        cameras.insert(s, camera);
    }
    // The rays of the selected tracks in the part's images, by track.
    let mut rays: BTreeMap<usize, Vec<(u32, Vector3<f64>)>> = BTreeMap::new();
    for &i in comp {
        let (Some(s), Some(r)) = (ctx.usable_sensor(i), rotations.get(&i)) else { continue };
        let Some(camera) = cameras.get(&s) else { continue };
        let turn = r.inverse();
        for &(ti, _) in ctx.image_obs.get(&i).map_or(&[][..], |v| v.as_slice()) {
            if !ctx.in_scope(ti) {
                continue;
            }
            let Some(px) = ctx.pixel(ti, i) else { continue };
            let Some(ray) = camera_ray(camera, &px) else { continue };
            rays.entry(ti).or_default().push((i, (turn * ray).normalize()));
        }
    }
    // Images with fewer than N_min observations on tracks that another image of the part sees
    // are left out, in turns (each turn can lower the counts of the others).
    let mut members: BTreeSet<u32> = comp.clone();
    loop {
        let mut count: BTreeMap<u32, usize> = BTreeMap::new();
        for obs in rays.values() {
            let n = obs.iter().filter(|(i, _)| members.contains(i)).count();
            if n >= 2 {
                for (i, _) in obs.iter().filter(|(i, _)| members.contains(i)) {
                    *count.entry(*i).or_default() += 1;
                }
            }
        }
        let out: Vec<u32> = members
            .iter()
            .copied()
            .filter(|i| count.get(i).copied().unwrap_or(0) < p.min_pose_inliers)
            .collect();
        if out.is_empty() {
            break;
        }
        for i in out {
            let n = count.get(&i).copied().unwrap_or(0);
            reasons.insert(i, format!("too_few_correspondences ({n})"));
            members.remove(&i);
        }
    }
    if members.len() < 3 {
        return Err(format!("{} images with enough observations", members.len()));
    }
    let images: Vec<u32> = members.iter().copied().collect();
    let index: BTreeMap<u32, usize> = images.iter().enumerate().map(|(k, i)| (*i, k)).collect();
    let mut obs: Vec<Obs> = Vec::new();
    let mut points = 0usize;
    for list in rays.values() {
        let seen: Vec<&(u32, Vector3<f64>)> = list.iter().filter(|(i, _)| index.contains_key(i)).collect();
        if seen.len() < 2 {
            continue;
        }
        for (i, v) in seen {
            obs.push(Obs { camera: index[i], point: points, v: *v });
        }
        points += 1;
    }
    // The held centre: the image with the most observations (the lowest on a tie).
    let mut per_camera = vec![0usize; images.len()];
    for o in &obs {
        per_camera[o.camera] += 1;
    }
    let held = (0..images.len()).fold(0, |b, k| if per_camera[k] > per_camera[b] { k } else { b });
    let solved =
        solve_positions(images.len(), held, points, &obs, gp.position_huber, gp.position_iterations, seed);
    let condition = rank_condition(&solved, held, &obs, gp.position_huber);
    if condition.is_nan() || condition < gp.position_condition_limit {
        return Err(format!("positions_not_determined (condition {condition:.2e})"));
    }
    // The centres in a frame of their own size: the RMS distance from their mean is 1.
    let n = images.len() as f64;
    let mean = solved.centres.iter().sum::<Vector3<f64>>() / n;
    let rms = (solved.centres.iter().map(|c| (c - mean).norm_squared()).sum::<f64>() / n).sqrt();
    if !(rms.is_finite() && rms > 0.0) {
        return Err("positions_not_determined (the centres coincide)".into());
    }
    let mut recon = Recon {
        cameras,
        poses: images
            .iter()
            .enumerate()
            .map(|(k, i)| (*i, Pose::from_centre(rotations[i], &((solved.centres[k] - mean) / rms))))
            .collect(),
        component_of: images.iter().map(|i| (*i, 0)).collect(),
        references: vec![images[held]],
        points: BTreeMap::new(),
        principal: BTreeMap::new(),
        focal: BTreeMap::new(),
    };
    revive_points(ctx, &mut recon);
    // The hard criteria of a start, on the part (plans/fv/sparse.md §5.5 "Start pair").
    let (count, angle) = median_angle(ctx, &recon);
    if count < p.start_hard_points || angle < p.start_hard_angle_deg {
        return Err(format!("{count} points with a median angle of {angle:.2}°"));
    }
    for round in 0..gp.adjust_rounds.max(1) {
        let terms = staged_terms(ctx, &recon, round > 0, prior);
        if !global_adjust(ctx, &mut recon, &terms) && !global_adjust(ctx, &mut recon, &BTreeMap::new()) {
            return Err("the adjustment did not converge".into());
        }
        let posed: Vec<u32> = recon.poses.keys().copied().collect();
        let invalid = recon.invalid_poses(ctx, &posed);
        for (i, why) in &invalid {
            recon.remove_image(*i);
            reasons.insert(*i, (*why).to_string());
        }
        recon.prune_points();
        if recon.poses.len() < 3 {
            return Err(format!("{} images passed the pose-validity rule", recon.poses.len()));
        }
        if !recon.references.iter().all(|r| recon.poses.contains_key(r)) {
            let best = recon
                .poses
                .keys()
                .copied()
                .max_by_key(|i| (recon.active_count(ctx, *i), std::cmp::Reverse(*i)));
            recon.references = best.into_iter().collect();
        }
        let added = revive_points(ctx, &mut recon);
        if invalid.is_empty() && added == 0 && round > 0 {
            break;
        }
    }
    for i in comp {
        if !recon.poses.contains_key(i) {
            reasons.entry(*i).or_insert_with(|| "no_correspondences".into());
        }
    }
    reasons.retain(|i, _| !recon.poses.contains_key(i));
    Ok(Reconstruction {
        recon: Some(recon),
        start: None,
        not_oriented: reasons,
        earlier: vec![],
        base: vec![],
        base_links: vec![],
    })
}

/// The count of the switched-on points and the median of their largest triangulation angles,
/// degrees.
fn median_angle(ctx: &Ctx<'_>, recon: &Recon) -> (usize, f64) {
    let mut angles: Vec<f64> =
        recon.points.iter().filter(|(_, p)| p.on).filter_map(|(k, _)| recon.point_angle(ctx, *k)).collect();
    angles.sort_by(f64::total_cmp);
    let n = angles.len();
    (n, if n == 0 { 0.0 } else { angles[n / 2].to_degrees() })
}

/// The solution of the position solve.
struct Positions {
    centres: Vec<Vector3<f64>>,
    points: Vec<Vector3<f64>>,
    depths: Vec<f64>,
}

/// The Huber weight of a residual norm.
fn huber_weight(norm: f64, knee: f64) -> f64 {
    if norm <= knee { 1.0 } else { knee / norm }
}

fn huber_cost(norm: f64, knee: f64) -> f64 {
    if norm <= knee { norm * norm } else { 2.0 * knee * norm - knee * knee }
}

fn residual(o: &Obs, s: &Positions, k: usize) -> Vector3<f64> {
    o.v - (s.points[o.point] - s.centres[o.camera]) * s.depths[k]
}

fn cost(obs: &[Obs], s: &Positions, knee: f64) -> f64 {
    obs.iter().enumerate().map(|(k, o)| huber_cost(residual(o, s, k).norm(), knee)).sum()
}

/// The blocks of one linearisation (module documentation, step 2): per observation the 3 × 3
/// block `M` that couples its camera and point after its depth is eliminated, its gradient
/// part `e`, and what the depth step needs.
struct Linear {
    m: Vec<Matrix3<f64>>,
    e: Vec<Vector3<f64>>,
    /// Per observation: w, the eliminated depth's diagonal s, u = X − c, r.
    w: Vec<f64>,
    s: Vec<f64>,
    u: Vec<Vector3<f64>>,
    r: Vec<Vector3<f64>>,
    /// The diagonal damping of each camera and point (λ times the diagonal of the normal matrix).
    camera_damping: Vec<f64>,
    point_damping: Vec<f64>,
}

fn linearise(obs: &[Obs], st: &Positions, knee: f64, lambda: f64, cameras: usize, points: usize) -> Linear {
    let mut out = Linear {
        m: Vec::with_capacity(obs.len()),
        e: Vec::with_capacity(obs.len()),
        w: Vec::with_capacity(obs.len()),
        s: Vec::with_capacity(obs.len()),
        u: Vec::with_capacity(obs.len()),
        r: Vec::with_capacity(obs.len()),
        camera_damping: vec![0.0; cameras],
        point_damping: vec![0.0; points],
    };
    for (k, o) in obs.iter().enumerate() {
        let d = st.depths[k];
        let u = st.points[o.point] - st.centres[o.camera];
        let r = o.v - u * d;
        let w = huber_weight(r.norm(), knee);
        let hdd = w * u.norm_squared();
        let s = hdd + lambda * hdd.max(1e-6);
        let wd = w * d;
        // With nothing to eliminate (u = 0, undamped) the depth couples nothing.
        let (m, e) = if s > 0.0 {
            (
                Matrix3::identity() * (wd * d) - (u * u.transpose()) * (wd * wd / s),
                r * wd - u * (w * wd * u.dot(&r) / s),
            )
        } else {
            (Matrix3::identity() * (wd * d), r * wd)
        };
        out.camera_damping[o.camera] += w * d * d;
        out.point_damping[o.point] += w * d * d;
        out.m.push(m);
        out.e.push(e);
        out.w.push(w);
        out.s.push(s);
        out.u.push(u);
        out.r.push(r);
    }
    if lambda > 0.0 {
        for v in out.camera_damping.iter_mut().chain(out.point_damping.iter_mut()) {
            *v = lambda * v.max(1e-6);
        }
    } else {
        out.camera_damping.fill(0.0);
        out.point_damping.fill(0.0);
    }
    out
}

/// The reduced system of the free centres (`held` left out) at a linearisation: the matrix, the
/// right-hand side (minus the reduced gradient), and the inverses of the point blocks. A point
/// whose block is not positive definite (or, with `evidence`, whose rays are parallel) and its
/// observations give no part.
fn reduced(
    obs: &[Obs],
    lin: &Linear,
    cameras: usize,
    points: usize,
    held: usize,
    evidence: bool,
) -> (DMatrix<f64>, DVector<f64>, Vec<Option<Matrix3<f64>>>) {
    let free = |k: usize| if k == held { None } else { Some(if k > held { k - 1 } else { k }) };
    let size = 3 * (cameras - 1);
    let mut s = DMatrix::<f64>::zeros(size, size);
    let mut g = DVector::<f64>::zeros(size);
    for (c, d) in lin.camera_damping.iter().enumerate() {
        if let Some(a) = free(c) {
            add_block(&mut s, a, a, &(Matrix3::identity() * *d));
        }
    }
    let mut of_point: Vec<Vec<usize>> = vec![Vec::new(); points];
    for (k, o) in obs.iter().enumerate() {
        of_point[o.point].push(k);
    }
    let mut inverses = Vec::with_capacity(points);
    for (p, list) in of_point.iter().enumerate() {
        let mut a = Matrix3::identity() * lin.point_damping[p];
        let mut gx = Vector3::zeros();
        for &k in list {
            a += lin.m[k];
            gx -= lin.e[k];
        }
        let inv = if evidence && !point_evidence(&a) {
            None
        } else {
            a.try_inverse().filter(|m| m.iter().all(|v| v.is_finite()))
        };
        inverses.push(inv);
        let Some(inv) = inv else { continue };
        // The camera blocks and gradient of the observations; then S_ab −= M_a A⁻¹ M_b and
        // −g_a −= M_a A⁻¹ g_X.
        let t: Vec<(Option<usize>, usize, Matrix3<f64>)> =
            list.iter().map(|&k| (free(obs[k].camera), k, lin.m[k] * inv)).collect();
        for &(x, kx, mx) in &t {
            let Some(a) = x else { continue };
            add_block(&mut s, a, a, &lin.m[kx]);
            let gpart = mx * gx + lin.e[kx];
            for i in 0..3 {
                g[3 * a + i] -= gpart[i];
            }
            for &(y, ky, _) in &t {
                let Some(b) = y else { continue };
                add_block(&mut s, a, b, &(-(mx * lin.m[ky])));
            }
        }
    }
    (s, g, inverses)
}

fn add_block(s: &mut DMatrix<f64>, a: usize, b: usize, m: &Matrix3<f64>) {
    for i in 0..3 {
        for j in 0..3 {
            s[(3 * a + i, 3 * b + j)] += m[(i, j)];
        }
    }
}

/// Whether a point block has evidence of depth: its smallest over its largest eigenvalue above
/// a limit (rays from one centre, or parallel ones, give none).
fn point_evidence(a: &Matrix3<f64>) -> bool {
    let Some(e) = nalgebra::SymmetricEigen::try_new(*a, 1e-14, 100) else { return false };
    let largest = e.eigenvalues.max();
    let smallest = e.eigenvalues.min();
    largest > 0.0 && smallest > 1e-8 * largest
}

/// The position solve (Levenberg–Marquardt; module documentation, step 2).
fn solve_positions(
    cameras: usize,
    held: usize,
    points: usize,
    obs: &[Obs],
    knee: f64,
    iterations: usize,
    seed: u64,
) -> Positions {
    let mut rng = Sampler::new(seed);
    let mut uniform = || 2.0 * ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64) - 1.0;
    let mut v3 = || Vector3::new(uniform(), uniform(), uniform());
    let centres: Vec<Vector3<f64>> = (0..cameras).map(|_| v3()).collect();
    let pts: Vec<Vector3<f64>> = (0..points).map(|_| v3()).collect();
    let mut st = Positions { centres, points: pts, depths: vec![1.0; obs.len()] };
    if cameras < 2 {
        return st;
    }
    let mut lambda = 1e-4;
    let mut current = cost(obs, &st, knee);
    let mut done = 0;
    while done < iterations {
        done += 1;
        let lin = linearise(obs, &st, knee, lambda, cameras, points);
        let (s, g, inverses) = reduced(obs, &lin, cameras, points, held, false);
        let Some(chol) = Cholesky::new(s) else {
            lambda *= 10.0;
            continue;
        };
        let dc = chol.solve(&g);
        let step_c = |k: usize| -> Vector3<f64> {
            if k == held {
                return Vector3::zeros();
            }
            let a = if k > held { k - 1 } else { k };
            Vector3::new(dc[3 * a], dc[3 * a + 1], dc[3 * a + 2])
        };
        // ΔX_p = A⁻¹ (−g_X + Σ M Δc).
        let mut rhs = vec![Vector3::zeros(); points];
        for (k, o) in obs.iter().enumerate() {
            rhs[o.point] += lin.e[k] + lin.m[k] * step_c(o.camera);
        }
        let dx: Vec<Vector3<f64>> =
            rhs.iter().zip(&inverses).map(|(r, inv)| inv.map_or(Vector3::zeros(), |m| m * r)).collect();
        let mut trial = Positions {
            centres: st.centres.iter().enumerate().map(|(k, c)| c + step_c(k)).collect(),
            points: st.points.iter().zip(&dx).map(|(x, d)| x + d).collect(),
            depths: st.depths.clone(),
        };
        let mut largest = 0.0f64;
        for (k, o) in obs.iter().enumerate() {
            let (w, u, r) = (lin.w[k], lin.u[k], lin.r[k]);
            let dd = if lin.s[k] > 0.0 {
                w * (u.dot(&r) + st.depths[k] * u.dot(&step_c(o.camera)) - st.depths[k] * u.dot(&dx[o.point]))
                    / lin.s[k]
            } else {
                0.0
            };
            trial.depths[k] = (st.depths[k] + dd).max(0.0);
            largest = largest.max(dd.abs());
        }
        for d in &dx {
            largest = largest.max(d.amax());
        }
        let next = cost(obs, &trial, knee);
        if next.is_finite() && next < current {
            let gain = (current - next) / current.max(f64::MIN_POSITIVE);
            st = trial;
            current = next;
            lambda = (lambda / 3.0).max(1e-12);
            if gain < 1e-10 || largest < 1e-12 {
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda > 1e16 {
                break;
            }
        }
    }
    st
}

/// The rank test of a position solution (module documentation, step 3): the condition of the
/// Jacobi-scaled reduced system of the free centres, undamped, the scale direction made stiff.
fn rank_condition(st: &Positions, held: usize, obs: &[Obs], knee: f64) -> f64 {
    let cameras = st.centres.len();
    let points = st.points.len();
    let lin = linearise(obs, st, knee, 0.0, cameras, points);
    let (mut s, _, _) = reduced(obs, &lin, cameras, points, held, true);
    let n = s.nrows();
    if n == 0 {
        return 0.0;
    }
    // The scale about the held centre is the null direction of the gauge.
    let mut gauge = DVector::<f64>::zeros(n);
    for k in 0..cameras {
        if k == held {
            continue;
        }
        let a = if k > held { k - 1 } else { k };
        let d = st.centres[k] - st.centres[held];
        for i in 0..3 {
            gauge[3 * a + i] = d[i];
        }
    }
    let norm = gauge.norm();
    if norm.is_nan() || norm <= 0.0 {
        return 0.0;
    }
    gauge /= norm;
    let mean_diagonal = (0..n).map(|i| s[(i, i)]).sum::<f64>() / n as f64;
    s += &gauge * gauge.transpose() * mean_diagonal;
    let scale: Vec<f64> =
        (0..n).map(|i| if s[(i, i)] > 0.0 { 1.0 / s[(i, i)].sqrt() } else { 0.0 }).collect();
    if scale.iter().any(|v| *v == 0.0 || !v.is_finite()) {
        return 0.0;
    }
    for i in 0..n {
        for j in 0..n {
            s[(i, j)] *= scale[i] * scale[j];
        }
    }
    let start = DVector::<f64>::from_fn(n, |i, _| 1.0 + 0.5 * ((i * 7919 % 97) as f64 / 97.0));
    // The largest eigenvalue by power iteration.
    let mut x = start.normalize();
    let mut largest = 0.0;
    for _ in 0..200 {
        let y = &s * &x;
        let ny = y.norm();
        if ny.is_nan() || ny <= 0.0 {
            return 0.0;
        }
        largest = x.dot(&y);
        x = y / ny;
    }
    // The smallest by inverse iteration on the factor.
    let Some(chol) = Cholesky::new(s.clone()) else { return 0.0 };
    let mut x = start.normalize();
    let mut smallest = f64::INFINITY;
    for _ in 0..200 {
        let y = chol.solve(&x);
        let ny = y.norm();
        if !(ny.is_finite() && ny > 0.0) {
            return 0.0;
        }
        x = y / ny;
        smallest = x.dot(&(&s * &x));
    }
    if largest > 0.0 { (smallest / largest).max(0.0) } else { 0.0 }
}
