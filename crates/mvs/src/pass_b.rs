//! Pass B, the second estimation of variant A+B (dense §5.10 row "Consistency", paragraph "Pass
//! dependencies"; Schönberger et al. 2016, Xu and Tao 2019): the propagation of
//! [`crate::propagate`] runs again on the map size, from the view's pass A map, with a geometric
//! term per planned neighbour added to the cost. The filter of variant A+B then reads the pass B
//! maps. The method is ours, from the plan and the papers.
//!
//! # Method
//!
//! 1. **Start.** The valid pixels of the pass A map at the map size, with their planes. The coarse
//!    prior is the one pass A's finest level had: the stored level at 1/2 of the map, smoothed and
//!    upsampled by [`crate::checks::seed`]; so a flat patch held by the prior in pass A is held in
//!    pass B too.
//! 2. **Passes.** [`PassB::passes`] full-grid passes of the propagation (the refinement, then the
//!    red and the black pixels), then the final refinement with every neighbour, whose inliers are
//!    stored. The random numbers come from the proposal identity as in pass A, with the view's seed
//!    mixed with [`SEED_SALT`], so pass B draws other numbers than pass A at the same pixel.
//! 3. **Cost.** The photometric cost of pass A (the combined cost of the neighbours with the prior)
//!    plus the geometric term: a hypothesis that has no photometric cost has no cost; the term
//!    only ranks. The checks of the finest level ([`crate::checks::check`]) then read the
//!    photometric cost of each pixel's final plane, so pass B never gives depth to a pixel that has
//!    no photometric support.
//! 4. **The geometric term** of plane (z, n) at pixel (x, y): its point P goes into each planned
//!    neighbour image j (of an image with several views, the owner view of the point). Behind j or
//!    outside its raster: nothing. Else j's pass A depth D at the nearest pixel, from its finest
//!    level down (the lookup of the sum vote, [`crate::vote`]), with its sample radius r_j scaled to
//!    the map size; no level with a depth: nothing (no evidence). With Z the depth of P in j and
//!    t = [`PassB::tolerance`] × max(r_j, the reference's lateral footprint at z):
//!    - D < Z − t: j's surface lies in front of P and hides it: occlusion, nothing;
//!    - D > Z + t: j sees past P: + [`PassB::weight`];
//!    - else the point Q of j at depth D, back in the reference, must reproject within
//!      [`DepthParams::reprojection_px`] of (x, y) and j's normal there must lie within
//!      [`DepthParams::normal_agreement_deg`] of n (the evidence rule of the filter); then support,
//!      − weight × (1 − |D − Z| / t), else incompatible, + weight.
//!
//!    The terms are summed over every planned neighbour and divided by the planned count: an
//!    absent neighbour or one with no evidence adds nothing, and the term does not depend on which
//!    neighbours entered the photometric mean.
//! 5. **Levels.** Pass B refines the map size only: the coarser stored levels of a pass B map are
//!    those of its pass A map, which the sum vote reads where a finer level has a hole.
//!
//! The neighbour maps are pass A's (committed, unfiltered), so a pass B map does not depend on the
//! order of the pass B tasks; an absent neighbour map is named in the header's absent list. A
//! neighbour's map is resolved ([`resolve`]) as it is read, and the task keeps the resolved map
//! only (12 bytes a pixel, where the decoded map with its levels is 16).
//!
//! **Bands** (pxc-mg9v; dense §5.10 row "Tiles"). The map size can run in bands of rows as pass A's
//! finest level does ([`crate::propagate`] "Bands", [`Tiles::Bands`]): each band's prior from the
//! stored level at 1/2 by its rows, its start from the pass A map's rows, checks 1 to 5 on its
//! core, and the islands of check 6 once on the whole map after the bands; the same map bit for
//! bit, with the states of a band in place of the map's. The geometric term reads a neighbour's
//! resolved map wherever the point projects, so those stay whole.

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::{Absent, DepthEstimate, DepthView, MapOutcome, decode_normal};
use rayon::prelude::*;

use crate::checks::{Field, Reason, islands, local, seed_rows};
use crate::params::DepthParams;
use crate::plan::{DepthPlan, ViewPlan};
use crate::propagate::{
    Hyp, Images, NONE, Schedule, Solve, Tiles, Work, bands, border, inside_volume, intervals, layers, mix,
    stored_into, view_seed,
};
use crate::sweep::{Cancelled, SweepCounts, header};
use crate::view::GreyView;

/// Mixed into the view's seed: pass B draws other numbers than pass A.
pub const SEED_SALT: u32 = 0xB50B_0001;

/// One level of a neighbour's pass A map: the arrays of its view.
struct NbLevel<'a> {
    view: DepthView,
    depth: &'a [f32],
    normal: &'a [[i16; 2]],
    valid: &'a [bool],
}

impl NbLevel<'_> {
    fn width(&self) -> usize {
        self.view.width as usize
    }

    fn depth_at(&self, x: usize, y: usize) -> Option<f64> {
        let i = y * self.width() + x;
        (self.valid[i] && self.depth[i] > 0.0).then(|| f64::from(self.depth[i]))
    }

    /// The sample radius of the valid pixel `(x, y)` at depth `z`: the largest 3D distance to
    /// its valid side pixels, at least one lateral footprint and at most `cap` of them (the
    /// radius of the sum vote).
    fn radius(&self, x: usize, y: usize, z: f64, cap: f64) -> f64 {
        let p = self.view.point(x as f64, y as f64, z);
        let footprint = z / (self.view.fx * self.view.fy).sqrt();
        let (w, h) = (self.width(), self.view.height as usize);
        let mut far: f64 = 0.0;
        for (ax, ay) in [(x + 1, y), (x.wrapping_sub(1), y), (x, y + 1), (x, y.wrapping_sub(1))] {
            if ax < w
                && ay < h
                && let Some(d) = self.depth_at(ax, ay)
            {
                far = far.max((self.view.point(ax as f64, ay as f64, d) - p).norm_squared());
            }
        }
        far.sqrt().max(footprint).min(cap * footprint)
    }
}

/// A neighbour view's pass A map resolved at its map size (step 4 of the method): per pixel the
/// depth of its finest level that has one (0: none, no evidence), that level's sample radius
/// scaled to the map size, and its normal code. A position `(u, v)` of the map size reads pixel
/// `(⌊u + ½⌋, ⌊v + ½⌋)`, and level `l` pixel `(⌊u + ½⌋ >> l, ⌊v + ½⌋ >> l)`: the lookup of the
/// sum vote. The GPU reads the same table. Made by [`resolve`].
#[derive(Debug)]
pub struct Resolved {
    pub view: DepthView,
    /// From the reference camera frame into the view's: `R x + t`.
    pub rel: (Matrix3<f64>, Vector3<f64>),
    pub depth: Vec<f32>,
    pub radius: Vec<f32>,
    pub normal: Vec<[i16; 2]>,
}

impl Resolved {
    fn new(map: &DepthView, e: &DepthEstimate, cap: f64) -> Self {
        use rayon::prelude::*;
        let view = e.header.view;
        let mut levels = vec![NbLevel { view, depth: &e.depth, normal: &e.normal, valid: &e.valid }];
        for (k, c) in e.coarse.iter().enumerate() {
            levels.push(NbLevel {
                view: view.at_level(k as u32 + 1, c.width, c.height),
                depth: &c.depth,
                normal: &c.normal,
                valid: &c.valid,
            });
        }
        let w = view.width as usize;
        let found: Vec<(f32, f32, [i16; 2])> = (0..view.pixels())
            .into_par_iter()
            .map(|i| {
                let (x0, y0) = (i % w, i / w);
                levels
                    .iter()
                    .enumerate()
                    .find_map(|(m, q)| {
                        let (qx, qy) = (x0 >> m, y0 >> m);
                        if qx >= q.width() || qy >= q.view.height as usize {
                            return None;
                        }
                        let d = q.depth_at(qx, qy)?;
                        let radius = q.radius(qx, qy, d, cap) / f64::from(1u32 << m);
                        Some((d as f32, radius as f32, q.normal[qy * q.width() + qx]))
                    })
                    .unwrap_or((0.0, 0.0, [0, 0]))
            })
            .collect();
        Self {
            view,
            rel: relative(map, &view),
            depth: found.iter().map(|f| f.0).collect(),
            radius: found.iter().map(|f| f.1).collect(),
            normal: found.iter().map(|f| f.2).collect(),
        }
    }
}

/// The pass A map of neighbour view `e` resolved against the reference map view `map` with the
/// sample radius cap of `params` (step 4 of the method): what the geometric term reads of it.
pub fn resolve(map: &DepthView, e: &DepthEstimate, params: &DepthParams) -> Resolved {
    Resolved::new(map, e, params.radius_cap)
}

/// One planned neighbour image: its views and, per view, its resolved pass A map.
struct NbImage {
    views: Vec<DepthView>,
    resolved: Vec<Resolved>,
}

/// The values of the geometric term of pass B for one reference map view (step 4 of the
/// method), without the neighbours' maps: the GPU holds those on the device.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Term {
    pub map: DepthView,
    /// 1 / √(fx fy) of the map: the lateral footprint per unit of depth.
    pub footprint: f64,
    pub planned: f64,
    pub weight: f64,
    pub tolerance: f64,
    pub cos_normal: f64,
    pub reprojection: f64,
}

impl Term {
    /// The term of the reference map view `map` of `planned` neighbour images, with the values of
    /// `params.pass_b` (its defaults when None).
    pub fn new(map: DepthView, planned: usize, params: &DepthParams) -> Self {
        let values = params.pass_b.unwrap_or_default();
        Self {
            map,
            footprint: 1.0 / (map.fx * map.fy).sqrt(),
            planned: planned.max(1) as f64,
            weight: values.weight,
            tolerance: values.tolerance,
            cos_normal: params.normal_agreement_deg.to_radians().cos(),
            reprojection: params.reprojection_px,
        }
    }
}

/// The geometric term of pass B for one reference view (step 4 of the method): its values and
/// the neighbours' resolved maps.
pub(crate) struct Geometry {
    pub term: Term,
    images: Vec<NbImage>,
}

/// The transform of points from the camera frame of `from` to that of `to`: `R x + t`.
fn relative(from: &DepthView, to: &DepthView) -> (Matrix3<f64>, Vector3<f64>) {
    let r = (to.pose.rotation * from.pose.rotation.inverse()).to_rotation_matrix().into_inner();
    (r, to.pose.translation - r * from.pose.translation)
}

impl Geometry {
    /// The term of the reference map view `map` against the resolved pass A maps of its planned
    /// neighbours (plan order, each with the maps of its views; empty: absent).
    pub fn new(map: DepthView, maps: Vec<Vec<Resolved>>, params: &DepthParams) -> Self {
        let term = Term::new(map, maps.len(), params);
        let images = maps
            .into_iter()
            .map(|resolved| NbImage { views: resolved.iter().map(|r| r.view).collect(), resolved })
            .collect();
        Self { term, images }
    }

    /// The geometric term of plane (z, n) at map pixel `(x, y)` (step 4 of the method).
    pub fn term(&self, x: f64, y: f64, z: f64, n: &Vector3<f64>) -> f64 {
        let g = &self.term;
        let p = g.map.point(x, y, z);
        let mut scene = None;
        let mut sum = 0.0;
        for img in &self.images {
            let k = match img.views.len() {
                0 => continue,
                1 => 0,
                _ => {
                    let s = *scene.get_or_insert_with(|| g.map.pose.camera_to_scene(&p));
                    match crate::view::owner_view(&img.views, &s) {
                        Some((k, _)) => k,
                        None => continue,
                    }
                }
            };
            let res = &img.resolved[k];
            let (r, t) = &res.rel;
            let pj = r * p + t;
            let Some((u, v)) = res.view.project(&pj) else { continue };
            if !res.view.in_raster(u, v) {
                continue;
            }
            // j's depth from its finest level down, with its radius at the map size.
            let i = (v + 0.5).floor() as usize * res.view.width as usize + (u + 0.5).floor() as usize;
            // No depth (0, or NaN in a damaged map): no evidence.
            if res.depth[i].partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                continue;
            }
            let (d, rj, code) = (f64::from(res.depth[i]), f64::from(res.radius[i]), res.normal[i]);
            let tol = g.tolerance * rj.max(z * g.footprint);
            let delta = d - pj.z;
            if delta < -tol {
                continue;
            }
            if delta > tol {
                sum += g.weight;
                continue;
            }
            // The point of j at depth D, back in the reference; j's normal in the reference frame.
            let q = r.transpose() * (pj * (d / pj.z) - t);
            let reprojects = g.map.project(&q).is_some_and(|(a, b)| (a - x).hypot(b - y) <= g.reprojection);
            let nj = r.transpose() * Vector3::from(decode_normal(code));
            if reprojects && nj.dot(n) >= g.cos_normal {
                sum -= g.weight * (1.0 - delta.abs() / tol);
            } else {
                sum += g.weight;
            }
        }
        sum / g.planned
    }
}

/// Runs pass B for one reference view of the plan: `reference` and `neighbours` as for
/// [`crate::propagate::pass_a`], `own` the view's pass A map, `maps` the resolved pass A maps of
/// the planned neighbour images ([`resolve`]; plan order, each with the maps of its views; empty:
/// no map, named in `absent` by the caller), the map size run as `tiles` says (the same map
/// either way). The values are those of `params.pass_b` (its defaults when None).
#[allow(clippy::too_many_arguments)]
pub fn pass_b(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &GreyView,
    neighbours: &[Option<&GreyView>],
    absent: Vec<Absent>,
    own: &DepthEstimate,
    maps: Vec<Vec<Resolved>>,
    params: &DepthParams,
    tiles: Tiles,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(DepthEstimate, SweepCounts), Cancelled> {
    let geometry = Geometry::new(view_plan.view, maps, params);
    pass_b_with(
        plan,
        view_plan,
        reference,
        neighbours,
        absent,
        own,
        Some(&geometry),
        params,
        tiles,
        &mut |work, start, sched| work.run(start, sched, cancelled),
    )
}

/// [`pass_b`] with the map size solved by `solve`, band by band as `tiles` says: the CPU's with
/// the term of `geometry`, or the GPU's, which holds its term on the device (`geometry` None).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pass_b_with<I: crate::cost::Image, E>(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    reference: &I,
    neighbours: &[Option<&I>],
    absent: Vec<Absent>,
    own: &DepthEstimate,
    geometry: Option<&Geometry>,
    params: &DepthParams,
    tiles: Tiles,
    solve: &mut Solve<'_, E>,
) -> Result<(DepthEstimate, SweepCounts), E> {
    let (params, prop) = crate::propagate::propagation_params(params);
    let values = params.pass_b.unwrap_or_default();
    let params = DepthParams { pass_b: Some(values), ..params };
    let map = view_plan.view;
    let images = Images::new(
        reference,
        neighbours,
        map,
        crate::propagate::image_scale(plan.size_level),
        prop.min_side,
    );
    let level = &images.levels[0];
    let n = map.pixels();
    let w = map.width as usize;
    let mut counts =
        SweepCounts { in_view: level.mask.iter().filter(|m| **m).count() as u64, ..SweepCounts::default() };
    let rotation = plan.volume.rotation();
    let fits = own.header.view == map && own.valid.len() == n;
    let usable = images.fits && fits && neighbours.iter().any(Option::is_some) && rotation.is_ok();
    let (mut depth, mut normal, mut inliers, mut valid) = layers(n);
    if usable && own.valid.iter().any(|v| *v) {
        let rotation = rotation.unwrap_or_else(|_| nalgebra::UnitQuaternion::identity());
        let nbs = images.neighbours(reference, neighbours);
        // The prior of pass A's finest level: its stored level at 1/2, smoothed and upsampled,
        // by the rows of each band.
        let coarse = own.coarse.first().filter(|c| c.valid.len() == c.width as usize * c.height as usize);
        let coarse = coarse.map(|c| {
            let view = map.at_level(1, c.width, c.height);
            let z: Vec<f64> = c.depth.par_iter().map(|d| f64::from(*d)).collect();
            let n: Vec<Vector3<f64>> =
                c.normal.par_iter().map(|code| Vector3::from(decode_normal(*code))).collect();
            (view, z, n, &c.valid)
        });
        let sched = Schedule { start: false, half: 0, full: values.passes, final_refine: true, finest: true };
        // The map's depths and what checks 1 to 5 kept of it, for its islands: 0 not kept, 1 kept
        // inside the work volume, 2 kept outside.
        let (mut finest_z, mut finest_kept) = (vec![0.0; n], vec![0u8; n]);
        for band in bands(map.height, tiles, border(sched)) {
            let rows = band.rows;
            let (prior, tol) = match &coarse {
                Some((view, z, nn, valid)) => {
                    let sd = seed_rows(&Field::whole(view, z, nn, &[]), valid, &map, rows);
                    (sd.z, sd.tol)
                }
                None => (Vec::new(), Vec::new()),
            };
            let start: Vec<Hyp> = (rows.0 as usize * w..rows.1 as usize * w)
                .into_par_iter()
                .map(|i| {
                    if own.valid[i] && own.depth[i] > 0.0 {
                        let n = Vector3::from(decode_normal(own.normal[i]));
                        Hyp { z: f64::from(own.depth[i]), n, ..NONE }
                    } else {
                        NONE
                    }
                })
                .collect();
            let work = Work {
                level,
                ref_mips: &images.ref_mips,
                neighbours: &nbs,
                planned: neighbours.len(),
                ref_scale: crate::cost::texture_scale(reference),
                prop,
                intervals: intervals(plan, view_plan, &map, &rotation, rows),
                seed: mix(view_seed(&view_plan.image, map.view, plan.size_level) ^ SEED_SALT),
                prior,
                tol,
                cos_init: prop.init_cone_deg.to_radians().cos(),
                geometry,
                rows,
            };
            let out = solve(&work, start, sched)?;
            // The checks read the photometric cost of each pixel's final plane.
            let z: Vec<f64> = out.par_iter().map(|h| h.z).collect();
            let nm: Vec<Vector3<f64>> = out.par_iter().map(|h| h.n).collect();
            let photo: Vec<f64> = out.par_iter().map(|h| h.photo).collect();
            let field = Field { view: &map, rows, z: &z, n: &nm, cost: &photo };
            // The core's states, in the band and in the map.
            let at = |row: u32| (row - rows.0) as usize * w;
            let (a, b) = (at(band.core.0), at(band.core.1));
            let core = &out[a..b];
            let to = band.core.0 as usize * w..band.core.1 as usize * w;
            let (kept, reasons) = local(&field, &level.mask, prop.normal_deg, band.core);
            let (inside, _) = inside_volume(&kept, core, &work.intervals[a..b]);
            counts.swept += core.iter().filter(|h| h.photo.is_finite()).count() as u64;
            for (c, r) in counts.checks.iter_mut().zip(reasons) {
                *c += r;
            }
            finest_z[to.clone()].copy_from_slice(&z[a..b]);
            for (f, (k, i)) in finest_kept[to.clone()].iter_mut().zip(kept.iter().zip(&inside)) {
                *f = u8::from(*k) + u8::from(*k && !*i);
            }
            stored_into(
                core,
                &inside,
                (&mut depth[to.clone()], &mut normal[to.clone()], &mut inliers[to.clone()], &mut valid[to]),
            );
        }
        // Check 6 on the whole map, after its bands: the islands lose their stored depth.
        let mut keep: Vec<bool> = finest_kept.par_iter().map(|k| *k > 0).collect();
        let field = Field::whole(&map, &finest_z, &[], &[]);
        counts.checks[Reason::Speckle as usize] +=
            islands(&field, &mut keep, params.filter.level_islands().0);
        (&mut depth, &mut normal, &mut inliers, &mut valid, &keep).into_par_iter().for_each(
            |(depth, normal, inliers, valid, keep)| {
                if !keep {
                    (*depth, *normal, *inliers, *valid) = (0.0, [0; 2], 0, false);
                }
            },
        );
        counts.outside = keep.iter().zip(&finest_kept).filter(|(k, f)| **k && **f == 2).count() as u64;
    }
    counts.valid = valid.iter().filter(|v| **v).count() as u64;
    counts.with_normal = counts.valid;
    let outcome = if counts.valid > 0 {
        MapOutcome::Depth
    } else {
        match &own.header.outcome {
            MapOutcome::Empty { reason } => MapOutcome::Empty { reason: reason.clone() },
            MapOutcome::Depth if !usable => MapOutcome::Empty { reason: "no_neighbour".into() },
            MapOutcome::Depth => MapOutcome::Empty { reason: "no_support".into() },
        }
    };
    let header = header(plan, view_plan, map, absent, &params, outcome, counts.valid, &depth, &valid, None);
    let view_mask = own.view_mask.clone();
    let coarse = own.coarse.clone();
    Ok((DepthEstimate { header, view_mask, depth, normal, inliers, valid, coarse }, counts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DepthMethod, DepthSize, FilterStrength, PassB, Propagation};
    use crate::plan::plan;
    use crate::testkit::{TestScene, image_id, index_of, step_scene};

    fn params(pass_b: Option<PassB>) -> DepthParams {
        DepthParams {
            method: DepthMethod::Propagation(Propagation { min_side: 24, ..Propagation::default() }),
            pass_b,
            ..DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail)
        }
    }

    /// Against the truth of view `image`: (valid share of the pixels that see a surface, share of
    /// the valid depths more than 2 % off, valid share of the back-plane pixels that a planned
    /// neighbour cannot see).
    fn truth(scene: &TestScene, plan: &DepthPlan, e: &DepthEstimate, image: usize) -> [f64; 3] {
        let view = e.header.view;
        let vp = plan.view_of(image_id(image).image).map(|v| v.neighbours.clone()).unwrap_or_default();
        let others: Vec<DepthView> =
            vp.iter().filter_map(|n| plan.view_of(n.image).map(|v| v.view)).collect();
        let (mut seen, mut valid, mut off, mut hidden, mut hidden_valid) = (0, 0, 0, 0, 0);
        for i in 0..view.pixels() {
            let (u, v) = ((i % view.width as usize) as f64, (i / view.width as usize) as f64);
            let Some((z, _)) = scene.surface(&view, u, v) else { continue };
            seen += 1;
            let p = view.pose.camera_to_scene(&view.point(u, v, z));
            let occluded = others.iter().any(|w| {
                let q = w.pose.scene_to_camera(&p);
                w.project(&q)
                    .filter(|(a, b)| w.in_raster(*a, *b))
                    .and_then(|(a, b)| scene.surface(w, a, b))
                    .is_some_and(|(zs, _)| zs < q.z * 0.99)
            });
            if occluded {
                hidden += 1;
            }
            if e.valid[i] {
                valid += 1;
                if occluded {
                    hidden_valid += 1;
                }
                if (f64::from(e.depth[i]) - z).abs() > 0.02 * z {
                    off += 1;
                }
            }
        }
        [
            f64::from(valid) / f64::from(seen.max(1)),
            f64::from(off) / f64::from(valid.max(1)),
            f64::from(hidden_valid) / f64::from(hidden.max(1)),
        ]
    }

    /// Pass A of every view of `scene`, then pass B of view `image`: the plan, the pass A maps,
    /// the pass B map.
    /// A pass B: the CPU's, or the GPU's in the tier-1 test.
    type PassBFn<'a> = &'a (
            dyn Fn(
        &DepthPlan,
        &ViewPlan,
        &GreyView,
        &[Option<&GreyView>],
        &DepthEstimate,
        &[Vec<&DepthEstimate>],
        &DepthParams,
    ) -> Result<DepthEstimate, String>
                + Sync
        );

    /// The neighbours' maps resolved against view plan `vp`'s map view.
    pub(crate) fn resolved(
        vp: &ViewPlan,
        maps: &[Vec<&DepthEstimate>],
        p: &DepthParams,
    ) -> Vec<Vec<Resolved>> {
        maps.iter().map(|views| views.iter().map(|e| resolve(&vp.view, e, p)).collect()).collect()
    }

    /// The CPU's pass B with the map size whole, or in bands, and its counts.
    #[allow(clippy::too_many_arguments)]
    fn cpu_in(
        plan: &DepthPlan,
        vp: &ViewPlan,
        reference: &GreyView,
        nbs: &[Option<&GreyView>],
        own: &DepthEstimate,
        maps: &[Vec<&DepthEstimate>],
        p: &DepthParams,
        tiles: Tiles,
    ) -> Result<(DepthEstimate, SweepCounts), String> {
        pass_b(plan, vp, reference, nbs, Vec::new(), own, resolved(vp, maps, p), p, tiles, &|| false)
            .map_err(|e| e.to_string())
    }

    fn cpu(
        plan: &DepthPlan,
        vp: &ViewPlan,
        reference: &GreyView,
        nbs: &[Option<&GreyView>],
        own: &DepthEstimate,
        maps: &[Vec<&DepthEstimate>],
        p: &DepthParams,
    ) -> Result<DepthEstimate, String> {
        cpu_in(plan, vp, reference, nbs, own, maps, p, Tiles::Whole).map(|(e, _)| e)
    }

    /// Pass A of view `image` of `scene`, then pass B of it by `b` against the true maps of its
    /// neighbours with `values`, on `threads` threads: the plan, the pass A map, the pass B map.
    fn on_truth(
        scene: &TestScene,
        image: usize,
        values: PassB,
        threads: usize,
        b: PassBFn,
    ) -> Result<(DepthPlan, DepthEstimate, DepthEstimate), String> {
        let p = params(Some(values));
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let greys: Vec<GreyView> = (0..scene.cameras.len())
            .map(|i| scene.grey(i, plan.size_level))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let vp = plan.view_of(image_id(image).image).ok_or("no view plan")?;
        let nbs: Vec<Option<&GreyView>> = vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let truths: Vec<DepthEstimate> = vp
            .neighbours
            .iter()
            .map(|n| {
                let mut e = scene.truth_estimate(&plan, index_of(n), &p).ok_or("no truth")?;
                scene.truth_coarse(&mut e, 2);
                Ok(e)
            })
            .collect::<Result<_, String>>()?;
        let maps: Vec<Vec<&DepthEstimate>> = truths.iter().map(|e| vec![e]).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
        pool.install(|| {
            let (a, _) = crate::propagate::pass_a(&plan, vp, &greys[image], &nbs, Vec::new(), &p, &|| false)
                .map_err(|e| e.to_string())?;
            let e = b(&plan, vp, &greys[image], &nbs, &a, &maps, &p)?;
            e.check().map_err(|e| e.to_string())?;
            Ok((plan.clone(), a, e))
        })
    }

    /// On the step with occlusion (view 1 of 4, 64 × 48, against the true maps of its
    /// neighbours), pass B by `b` removes most of pass A's outliers (depths more than 2 % off) and
    /// keeps the back plane where a neighbour cannot see it; without the geometric term (weight 0)
    /// the outliers stay. Measured on the CPU (with the joint view selection): the share off 0.083
    /// in pass A, 0.0095 in pass B, 0.085 at weight 0; valid 0.948 and 0.955, the occluded side
    /// 0.653 and 0.719. The maps name variant A+B. Returns pass B's map.
    fn removes_outliers(b: PassBFn) -> Result<DepthEstimate, String> {
        let scene = step_scene(4, 0.8, 10.0, (64, 48), 54.0);
        let (plan, a, e) = on_truth(&scene, 1, PassB::default(), 4, b)?;
        let (_, _, e0) = on_truth(&scene, 1, PassB { weight: 0.0, ..PassB::default() }, 4, b)?;
        let [ta, tb, t0] = [&a, &e, &e0].map(|e| truth(&scene, &plan, e, 1));
        eprintln!("pass A {ta:.4?}, pass B {tb:.4?}, weight 0 {t0:.4?}");
        assert_eq!(e.header.variant, "a_b");
        assert!(tb[1] < 0.6 * ta[1] && t0[1] > 0.8 * ta[1], "outliers: {ta:?} {tb:?} {t0:?}");
        assert!(tb[0] >= ta[0] - 0.005 && tb[2] >= ta[2] - 0.01, "completeness: {ta:?} {tb:?}");
        Ok(e)
    }

    /// [`removes_outliers`] on the CPU, which gives the same bytes on one thread and on four.
    #[test]
    fn pass_b_removes_outliers_and_keeps_the_occluded_side() -> Result<(), String> {
        let four = removes_outliers(&cpu)?;
        let scene = step_scene(4, 0.8, 10.0, (64, 48), 54.0);
        let (_, _, one) = on_truth(&scene, 1, PassB::default(), 1, &cpu)?;
        assert_eq!(four, one, "the same bytes on one thread and on four");
        Ok(())
    }

    /// The inputs of the band tests, without a pass A run: the tall step's view 1 of 3, 16 × 120
    /// (the front plane's top and bottom edges and its side in view), its true map as its pass A
    /// map with every seventh depth 5 % off (pass B moves them back from the pixels around) and
    /// none in the rows of the middle band, core and border (it must not start at random where
    /// the whole map does not), the true maps of its neighbours; one full-grid pass, so the
    /// border is 37 rows, and bands of 24-row cores: the plan, the grey views, the own map, the
    /// neighbours' maps, the parameters and the bands.
    #[allow(clippy::type_complexity)]
    pub(crate) fn tall_step()
    -> Result<(DepthPlan, Vec<GreyView>, DepthEstimate, Vec<DepthEstimate>, DepthParams, Tiles), String> {
        let scene = step_scene(3, 0.8, 10.0, (16, 120), 80.0);
        let p = params(Some(PassB { passes: 1, ..PassB::default() }));
        let sched = Schedule { start: false, half: 0, full: 1, final_refine: true, finest: true };
        let cut = bands(120, Tiles::Bands(24), border(sched));
        assert!(cut.len() == 5 && cut[2].rows == (11, 109), "{cut:?}");
        let plan = plan(&scene.scene(2), &p).map_err(|e| e.to_string())?;
        let greys: Vec<GreyView> = (0..scene.cameras.len())
            .map(|i| scene.grey(i, plan.size_level))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let truth = |i: usize| -> Result<DepthEstimate, String> {
            let mut e = scene.truth_estimate(&plan, i, &p).ok_or("no truth")?;
            scene.truth_coarse(&mut e, 2);
            Ok(e)
        };
        let mut own = truth(1)?;
        for d in own.depth.iter_mut().step_by(7) {
            *d *= 1.05;
        }
        let w = own.header.view.width as usize;
        own.valid[cut[2].rows.0 as usize * w..cut[2].rows.1 as usize * w].fill(false);
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let theirs = vp.neighbours.iter().map(|n| truth(index_of(n))).collect::<Result<_, _>>()?;
        Ok((plan.clone(), greys, own, theirs, p, Tiles::Bands(24)))
    }

    /// The map size in bands gives the whole map's estimate and counts bit for bit (the bands
    /// paragraph of the module text): five bands, the seams across the step's edges, one band
    /// with no start of its own.
    #[test]
    fn pass_b_in_bands_gives_the_whole_map() -> Result<(), String> {
        let (plan, greys, own, theirs, p, tiles) = tall_step()?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let nbs: Vec<Option<&GreyView>> = vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let maps: Vec<Vec<&DepthEstimate>> = theirs.iter().map(|e| vec![e]).collect();
        let run = |tiles| cpu_in(&plan, vp, &greys[1], &nbs, &own, &maps, &p, tiles);
        let (whole, counts) = run(Tiles::Whole)?;
        let (banded, banded_counts) = run(tiles)?;
        assert!(counts.valid > 600, "the whole map has depth: {counts:?}");
        assert!(whole == banded, "the bands give another map");
        assert_eq!(counts, banded_counts);
        Ok(())
    }

    /// The GPU's pass B on `runner` with the map size whole, or in bands, and its counts.
    #[cfg(feature = "gpu")]
    #[allow(clippy::too_many_arguments)]
    fn gpu_in(
        runner: &parallaxcraft_gpu::runner::Runner,
        plan: &DepthPlan,
        vp: &ViewPlan,
        reference: &GreyView,
        nbs: &[Option<&GreyView>],
        own: &DepthEstimate,
        maps: &[Vec<&DepthEstimate>],
        p: &DepthParams,
        tiles: Tiles,
    ) -> Result<(DepthEstimate, SweepCounts), String> {
        use parallaxcraft_gpu::GpuError;
        let (reference, nbs) = crate::gpu::check::packed(reference, nbs);
        let nbs: Vec<Option<&crate::gpu::propagate::PackedView>> = nbs.iter().map(Option::as_ref).collect();
        let images =
            crate::gpu::propagate::DeviceImages::of(runner, &reference, &nbs).map_err(|e| e.to_string())?;
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut resolved = |j: usize| -> Result<Vec<Resolved>, GpuError> {
            Ok(maps
                .get(j)
                .map(|views| views.iter().map(|e| resolve(&vp.view, e, p)).collect())
                .unwrap_or_default())
        };
        crate::gpu::propagate::pass_b(
            runner,
            &mut || Ok::<_, GpuError>(runner),
            plan,
            vp,
            &images,
            Vec::new(),
            own,
            &mut resolved,
            p,
            tiles,
            crate::gpu::Passes::Paced,
            &cancel,
        )
        .map(|(e, c, _)| (e, c))
        .map_err(|e| e.to_string())
    }

    #[cfg(feature = "gpu")]
    fn runner() -> Result<parallaxcraft_gpu::runner::Runner, String> {
        let runner = parallaxcraft_gpu::runner::Runner::open(&parallaxcraft_gpu::GpuSetting::Auto)
            .map_err(|e| e.to_string())?;
        eprintln!("device: {}", runner.info().line());
        Ok(runner)
    }

    /// Tier 1: [`removes_outliers`] with the GPU's pass B. `Swarm/jobs.py run --gpu -- cargo test
    /// -p parallaxcraft-mvs --features gpu --lib gpu_pass_b -- --ignored --nocapture`
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_pass_b_meets_the_truth_thresholds() -> Result<(), String> {
        let runner = runner()?;
        let gpu = |plan: &DepthPlan,
                   vp: &ViewPlan,
                   reference: &GreyView,
                   nbs: &[Option<&GreyView>],
                   own: &DepthEstimate,
                   maps: &[Vec<&DepthEstimate>],
                   p: &DepthParams| {
            gpu_in(&runner, plan, vp, reference, nbs, own, maps, p, Tiles::Whole).map(|(e, _)| e)
        };
        removes_outliers(&gpu).map(|_| ())
    }

    /// Tier 1: [`pass_b_in_bands_gives_the_whole_map`] on the GPU, whose bands run the cut
    /// pipelines with the geometric term: the GPU's whole map bit for bit.
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "tier 1: needs a real GPU"]
    fn gpu_pass_b_in_bands_gives_the_whole_map() -> Result<(), String> {
        let runner = runner()?;
        let (plan, greys, own, theirs, p, tiles) = tall_step()?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        let nbs: Vec<Option<&GreyView>> = vp.neighbours.iter().map(|n| greys.get(index_of(n))).collect();
        let maps: Vec<Vec<&DepthEstimate>> = theirs.iter().map(|e| vec![e]).collect();
        let run = |tiles| gpu_in(&runner, &plan, vp, &greys[1], &nbs, &own, &maps, &p, tiles);
        let (whole, counts) = run(Tiles::Whole)?;
        let (banded, banded_counts) = run(tiles)?;
        eprintln!("whole {counts:?}");
        assert!(counts.valid > 600, "the whole map has depth: {counts:?}");
        assert!(whole == banded, "the bands give another map");
        assert_eq!(counts, banded_counts);
        Ok(())
    }
}
