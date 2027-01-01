//! The geometric evidence test, the local-plane lookup, and the depth filter of variant A
//! (dense §5.10 "Geometric evidence", row "Filter", row "Storage"; §5.11 "Footprint summary").
//!
//! [`SampleMap`], [`lookup`], [`evidence`], and [`continuous`] are the one test and the one
//! lookup that the filter, fusion, and surface kernels share.

use std::collections::BTreeMap;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_artifact::depth::{
    Absent, DepthEstimate, DepthLevel, DepthMap, DepthView, FootprintBin, MAX_NEIGHBOURS, MapOutcome,
    Partition, PhysicalCamera, STORED_LEVELS, VolumeBox, decode_normal, level_size,
};
use rayon::prelude::*;

use crate::params::DepthParams;
use crate::plan::{DepthPlan, ViewPlan, triangulation_angle};
use crate::sweep::header;

/// The samples of one map level in its view frame, with the sample radius of each, over a
/// pixel window of the view (the whole view unless made by [`SampleMap::windowed`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SampleMap {
    pub view: DepthView,
    /// The pixels the samples cover, `[x0, y0, width, height]` in pixels of `view`. The vectors
    /// below are row by row over this window; [`SampleMap::index`] maps a pixel of the view to
    /// its place in them.
    pub window: [u32; 4],
    pub valid: Vec<bool>,
    /// The point of each sample in the view frame (zero where not valid).
    pub points: Vec<Vector3<f64>>,
    /// The unit normal in the view frame, facing the camera.
    pub normals: Vec<Vector3<f64>>,
    /// The sample radius: the 3D spacing to the adjacent valid samples, at least one lateral
    /// footprint and at most [`DepthParams::radius_cap`] footprints (DP-020).
    pub radius: Vec<f64>,
    /// The spread of the sample: the radius without the largest adjacent spacing (the second
    /// largest, within the same bounds), so that one neighbour across a depth edge does not
    /// widen it while noise, which spaces all neighbours, does. The volume fusion's compatibility
    /// tolerance (`parallaxcraft-fusion::volume`).
    pub spread: Vec<f64>,
}

impl SampleMap {
    /// The samples of a view with depths, codes of normals, and validity.
    pub fn new(
        view: DepthView,
        depth: &[f32],
        normal: &[[i16; 2]],
        valid: &[bool],
        params: &DepthParams,
    ) -> Self {
        Self::windowed(view, depth, normal, valid, params, [0, 0, view.width, view.height])
    }

    /// The samples of the pixels of `window` (`[x0, y0, width, height]`, clipped to the view)
    /// of a view with depths, codes of normals, and validity of the whole view. Each sample
    /// inside the window has the same point, normal and radius as in the map of the whole view
    /// (the radius reads the adjacent samples just outside the window the same way); a lookup
    /// that needs a pixel outside the window finds none. A caller that only looks up places
    /// inside the window gets the same results as with [`SampleMap::new`] for less work.
    pub fn windowed(
        view: DepthView,
        depth: &[f32],
        normal: &[[i16; 2]],
        valid: &[bool],
        params: &DepthParams,
        window: [u32; 4],
    ) -> Self {
        Self::of_region(view, [0, 0, view.width, view.height], depth, normal, valid, params, window)
    }

    /// [`SampleMap::windowed`] from the layers of a region of the view only: `region`
    /// (`[x0, y0, width, height]`, inside the view) is the rectangle that `depth`, `normal` and
    /// `valid` cover, row by row (a ranged read of a stored level). The window is clipped to the
    /// region, and a pixel outside the region counts as not valid. So a region that holds the
    /// window and the ring of one pixel around it (clipped to the view) gives the same samples
    /// as the whole view.
    pub fn of_region(
        view: DepthView,
        region: [u32; 4],
        depth: &[f32],
        normal: &[[i16; 2]],
        valid: &[bool],
        params: &DepthParams,
        window: [u32; 4],
    ) -> Self {
        let (w, h) = (view.width as usize, view.height as usize);
        let rx0 = (region[0] as usize).min(w);
        let ry0 = (region[1] as usize).min(h);
        let (rx1, ry1) = ((rx0 + region[2] as usize).min(w), (ry0 + region[3] as usize).min(h));
        let rw = region[2] as usize;
        let at = |x: usize, y: usize| (y - ry0) * rw + (x - rx0);
        let x0 = (window[0] as usize).clamp(rx0, rx1);
        let y0 = (window[1] as usize).clamp(ry0, ry1);
        let ww = (window[0] as usize + window[2] as usize).min(rx1).saturating_sub(x0);
        let wh = (window[1] as usize + window[3] as usize).min(ry1).saturating_sub(y0);
        let n = ww * wh;
        let point = |x: usize, y: usize| view.point(x as f64, y as f64, f64::from(depth[at(x, y)]));
        let mut local_valid = vec![false; n];
        let mut points = vec![Vector3::zeros(); n];
        let mut normals = vec![Vector3::zeros(); n];
        // Rows in parallel (on the slots of the task): every sample is its own pixel's.
        let row = ww.max(1);
        (local_valid.par_chunks_mut(row), points.par_chunks_mut(row), normals.par_chunks_mut(row))
            .into_par_iter()
            .enumerate()
            .for_each(|(ly, (local_valid, points, normals))| {
                for lx in 0..ww {
                    let (x, y) = (x0 + lx, y0 + ly);
                    let i = at(x, y);
                    if valid[i] {
                        local_valid[lx] = true;
                        points[lx] = point(x, y);
                        normals[lx] = Vector3::from(decode_normal(normal[i]));
                    }
                }
            });
        let lateral = (view.fx * view.fy).sqrt();
        let mut radius = vec![0.0; n];
        let mut spread = vec![0.0; n];
        (radius.par_chunks_mut(row), spread.par_chunks_mut(row)).into_par_iter().enumerate().for_each(
            |(ly, (radius, spread))| {
                for lx in (0..ww).filter(|lx| local_valid[ly * ww + lx]) {
                    let (x, y, k) = (x0 + lx, y0 + ly, ly * ww + lx);
                    let footprint = points[k].z / lateral;
                    let (far, second) = spacings(x, y, &points[k], |ax, ay| {
                        ((rx0..rx1).contains(&ax) && (ry0..ry1).contains(&ay) && valid[at(ax, ay)]).then(
                            || {
                                let inside = ax >= x0 && ax < x0 + ww && ay >= y0 && ay < y0 + wh;
                                if inside { points[(ay - y0) * ww + (ax - x0)] } else { point(ax, ay) }
                            },
                        )
                    });
                    radius[lx] = footprint.max(far.sqrt()).min(params.radius_cap * footprint);
                    spread[lx] = footprint.max(second.sqrt()).min(params.radius_cap * footprint);
                }
            },
        );
        let window = [x0 as u32, y0 as u32, ww as u32, wh as u32];
        Self { view, window, valid: local_valid, points, normals, radius, spread }
    }

    /// The depth and the sample radius of the pixels of `window` only, from the layers of
    /// `region` as [`SampleMap::of_region`] reads them: for each pixel of the window (clipped to
    /// the region as there), the same z and radius to the bit as that sample map's, as `f32`,
    /// and 0 for both where it has no sample. Without the points, normals and spreads of the
    /// whole window: what method D's blocks read of a map (pxc-ylfr: 8 bytes a pixel kept and
    /// none made in between, against 65 for the sample map).
    pub fn depth_radius(
        view: DepthView,
        region: [u32; 4],
        depth: &[f32],
        valid: &[bool],
        params: &DepthParams,
        window: [u32; 4],
    ) -> DepthRadius {
        let (w, h) = (view.width as usize, view.height as usize);
        let rx0 = (region[0] as usize).min(w);
        let ry0 = (region[1] as usize).min(h);
        let (rx1, ry1) = ((rx0 + region[2] as usize).min(w), (ry0 + region[3] as usize).min(h));
        let rw = region[2] as usize;
        let at = |x: usize, y: usize| (y - ry0) * rw + (x - rx0);
        let x0 = (window[0] as usize).clamp(rx0, rx1);
        let y0 = (window[1] as usize).clamp(ry0, ry1);
        let ww = (window[0] as usize + window[2] as usize).min(rx1).saturating_sub(x0);
        let wh = (window[1] as usize + window[3] as usize).min(ry1).saturating_sub(y0);
        let point = |x: usize, y: usize| view.point(x as f64, y as f64, f64::from(depth[at(x, y)]));
        let sample = |x: usize, y: usize| {
            ((rx0..rx1).contains(&x) && (ry0..ry1).contains(&y) && valid[at(x, y)]).then(|| point(x, y))
        };
        let lateral = (view.fx * view.fy).sqrt();
        let mut z = vec![0f32; ww * wh];
        let mut radius = vec![0f32; ww * wh];
        // Bands of rows in parallel, each with the points of its rows and the rows just outside
        // it (the adjacent samples the radius reads), made once a band.
        const BAND: usize = 16;
        let span = ww.max(1) * BAND;
        (z.par_chunks_mut(span), radius.par_chunks_mut(span)).into_par_iter().enumerate().for_each(
            |(band, (z, radius))| {
                let first = y0 + band * BAND;
                let rows = z.len() / ww.max(1);
                // Rows first - 1 ..= first + rows, columns x0 - 1 ..= x0 + ww: `None` where no
                // sample (or outside the region).
                let (cols, x_first) = (ww + 2, x0.wrapping_sub(1));
                let held: Vec<Option<Vector3<f64>>> = (0..rows + 2)
                    .flat_map(|r| {
                        let y = (first + r).wrapping_sub(1);
                        (0..cols).map(move |c| sample(x_first.wrapping_add(c), y))
                    })
                    .collect();
                let held_at = |x: usize, y: usize| {
                    let (c, r) = (x.wrapping_sub(x_first), y.wrapping_sub(first.wrapping_sub(1)));
                    held[r * cols + c]
                };
                for r in 0..rows {
                    let y = first + r;
                    for lx in 0..ww {
                        let x = x0 + lx;
                        let Some(p) = held_at(x, y) else { continue };
                        let footprint = p.z / lateral;
                        let (far, _) = spacings(x, y, &p, held_at);
                        z[r * ww + lx] = p.z as f32;
                        radius[r * ww + lx] =
                            footprint.max(far.sqrt()).min(params.radius_cap * footprint) as f32;
                    }
                }
            },
        );
        DepthRadius { window: [x0 as u32, y0 as u32, ww as u32, wh as u32], depth: z, radius }
    }

    /// The samples of an estimate.
    pub fn of_estimate(e: &DepthEstimate, params: &DepthParams) -> Self {
        Self::new(e.header.view, &e.depth, &e.normal, &e.valid, params)
    }

    /// The samples of a stored level of a filtered map.
    pub fn of_level(map: &DepthMap, level: usize, params: &DepthParams) -> Option<Self> {
        let l = map.levels.get(level)?;
        let view = map.header.view.at_level(level as u32, l.width, l.height);
        Some(Self::new(view, &l.depth, &l.normal, &l.valid, params))
    }

    /// The place of pixel `(x, y)` of the view in the vectors: None outside the view or the
    /// window.
    pub fn index(&self, x: i64, y: i64) -> Option<usize> {
        let [x0, y0, ww, wh] = self.window.map(i64::from);
        let (lx, ly) = (x - x0, y - y0);
        (x >= 0
            && y >= 0
            && x < i64::from(self.view.width)
            && y < i64::from(self.view.height)
            && lx >= 0
            && ly >= 0
            && lx < ww
            && ly < wh)
            .then(|| ly as usize * ww as usize + lx as usize)
    }
}

/// The depth and sample radius of a window of a map ([`SampleMap::depth_radius`]), row by row,
/// 0 where it has no sample.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthRadius {
    /// `[x0, y0, width, height]` in pixels of the view, clipped to the region read.
    pub window: [u32; 4],
    pub depth: Vec<f32>,
    pub radius: Vec<f32>,
}

/// The largest and the second largest squared spacing of the sample `p` at pixel `(x, y)` to
/// its adjacent samples (`sample` gives the point of a pixel, `None` where there is none), in
/// one order for every reader. Squares, then one root by the caller: the root is monotone and
/// correctly rounded, so that is the largest of the norms to the bit.
#[inline]
fn spacings(
    x: usize,
    y: usize,
    p: &Vector3<f64>,
    sample: impl Fn(usize, usize) -> Option<Vector3<f64>>,
) -> (f64, f64) {
    let (mut far, mut second): (f64, f64) = (0.0, 0.0);
    for (ax, ay) in [(x + 1, y), (x.wrapping_sub(1), y), (x, y + 1), (x, y.wrapping_sub(1))] {
        if let Some(q) = sample(ax, ay) {
            let s = (q - p).norm_squared();
            second = second.max(s.min(far));
            far = far.max(s);
        }
    }
    (far, second)
}

/// The continuity rule: two adjacent samples are one surface when each lies within
/// [`DepthParams::continuity`] × the larger sample radius of the other's tangent plane, and their
/// normals are within [`DepthParams::continuity_normal_deg`].
pub fn continuous(map: &SampleMap, a: usize, b: usize, params: &DepthParams) -> bool {
    if !(map.valid[a] && map.valid[b]) {
        return false;
    }
    let tol = params.continuity * map.radius[a].max(map.radius[b]);
    let d = map.points[b] - map.points[a];
    map.normals[a].dot(&d).abs() <= tol
        && map.normals[b].dot(&d).abs() <= tol
        && map.normals[a].dot(&map.normals[b]) >= params.continuity_normal_deg.to_radians().cos()
}

/// The surface measured on a query ray by the local-plane lookup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    /// The measured point in the map's view frame.
    pub point: Vector3<f64>,
    pub normal: Vector3<f64>,
    /// The largest sample radius of the samples used.
    pub radius: f64,
    /// The largest spread ([`SampleMap::spread`]) of the samples used.
    pub spread: f64,
}

/// The local-plane lookup: the surface that the valid samples near pixel `(u, v)` of the map
/// measure on the ray of that pixel. The query place (its nearest sample) must be valid; the
/// samples of its 2 × 2 cell that are continuous with it each give the intersection of the ray
/// with their tangent plane, weighted bilinearly. It never uses a sample across an invalid one
/// or a depth edge, and never extrapolates past one sample spacing. None (no evidence) when the
/// place is not valid, or the intersection is ill-conditioned or not positive.
pub fn lookup(map: &SampleMap, u: f64, v: f64, params: &DepthParams) -> Option<Measured> {
    if !map.view.in_raster(u, v) {
        return None;
    }
    let owner = map.index(u.round() as i64, v.round() as i64)?;
    if !map.valid[owner] {
        return None;
    }
    let d = map.view.ray(u, v);
    let dn = d.normalize();
    let cos_min = params.max_incidence_deg.to_radians().cos();
    let (x0, y0) = (u.floor(), v.floor());
    let (fx, fy) = (u - x0, v - y0);
    let mut sum_w = 0.0;
    let mut z = 0.0;
    let mut normal = Vector3::zeros();
    let mut radius: f64 = 0.0;
    let mut spread: f64 = 0.0;
    for (dx, dy, w) in
        [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)]
    {
        let Some(c) = map.index(x0 as i64 + dx, y0 as i64 + dy) else { continue };
        if c != owner && !continuous(map, owner, c, params) {
            continue;
        }
        let n = map.normals[c];
        let denom = n.dot(&d);
        let t = n.dot(&map.points[c]) / denom;
        if n.dot(&dn).abs() < cos_min || !(t.is_finite() && t > 0.0) {
            if c == owner {
                return None;
            }
            continue;
        }
        // A weight of zero still counts the owner, so that a query at a sample centre uses it.
        let w = if c == owner { w.max(1e-12) } else { w };
        sum_w += w;
        z += w * t;
        normal += w * n;
        radius = radius.max(map.radius[c]);
        spread = spread.max(map.spread[c]);
    }
    if sum_w <= 0.0 || normal.norm() <= 0.0 {
        return None;
    }
    Some(Measured { point: d * (z / sum_w), normal: normal.normalize(), radius, spread })
}

/// The result of the geometric evidence test of a scene point against a neighbour map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    /// The distances agree, and the normals and the reprojection agree.
    Support,
    /// The measured surface is nearer: the point is hidden from the neighbour. Never a
    /// contradiction.
    Occluded,
    /// The measured surface is farther: the neighbour sees through the point. A contradiction.
    SeeThrough,
    /// The distances agree, but the normal or the reprojection does not. A contradiction.
    Incompatible,
    /// No map, or no valid unmasked sample at the place. Never a contradiction.
    NoEvidence,
}

/// The reprojection check of a measured point (map view frame) in the reference view.
pub type Reprojects<'a> = &'a dyn Fn(&Vector3<f64>) -> bool;

/// The geometric evidence test (dense §5.10): `point` and `normal` (optional: a surface patch
/// gives one, a bare point not) in the map's view frame, `radius` the sample radius of the
/// point. `reprojects` checks the back-projected measured point (map view frame) in the
/// reference view, when there is one.
pub fn evidence(
    map: &SampleMap,
    point: &Vector3<f64>,
    normal: Option<&Vector3<f64>>,
    radius: f64,
    reprojects: Option<Reprojects<'_>>,
    params: &DepthParams,
) -> (Evidence, Option<Measured>) {
    let Some((u, v)) = map.view.project(point) else { return (Evidence::NoEvidence, None) };
    let Some(m) = lookup(map, u, v, params) else { return (Evidence::NoEvidence, None) };
    (judge(&m, point, normal, radius, reprojects, params), Some(m))
}

/// The class of [`evidence`] for the surface `m` that the lookup measured on the ray of `point`:
/// one lookup can be judged at several radii.
pub fn judge(
    m: &Measured,
    point: &Vector3<f64>,
    normal: Option<&Vector3<f64>>,
    radius: f64,
    reprojects: Option<Reprojects<'_>>,
    params: &DepthParams,
) -> Evidence {
    // Both points are on the same ray: compare their distances from the camera.
    let (dq, dm) = (point.norm(), m.point.norm());
    let tol = params.agreement * radius.max(m.radius);
    if dm < dq - tol {
        Evidence::Occluded
    } else if dm > dq + tol {
        Evidence::SeeThrough
    } else {
        let normal_ok =
            normal.is_none_or(|n| n.dot(&m.normal) >= params.normal_agreement_deg.to_radians().cos());
        let reprojection_ok = reprojects.is_none_or(|f| f(&m.point));
        if normal_ok && reprojection_ok { Evidence::Support } else { Evidence::Incompatible }
    }
}

/// The work-volume partition of the footprint summary: at most `bins` cells, as near to cubes
/// as the box allows (the cell side grows by 5 % until the count fits).
pub fn partition(volume: &VolumeBox, bins: u32) -> Partition {
    let e = [volume.max[0] - volume.min[0], volume.max[1] - volume.min[1], volume.max[2] - volume.min[2]];
    let bins = f64::from(bins.max(1));
    let mut cell = (e[0] * e[1] * e[2] / bins).cbrt().max(f64::MIN_POSITIVE);
    let count = |c: f64| e.map(|x| ((x / c).ceil() as u32).max(1));
    let mut n = count(cell);
    while f64::from(n[0]) * f64::from(n[1]) * f64::from(n[2]) > bins {
        cell *= 1.05;
        n = count(cell);
    }
    Partition { bins: n }
}

fn bin_of(volume: &VolumeBox, rotation: &UnitQuaternion<f64>, p: &Partition, x: &Vector3<f64>) -> u32 {
    let b = rotation * x;
    let mut idx = [0u32; 3];
    for a in 0..3 {
        let s = (b[a] - volume.min[a]) / (volume.max[a] - volume.min[a]);
        idx[a] = ((s * f64::from(p.bins[a])).floor().max(0.0) as u32).min(p.bins[a] - 1);
    }
    idx[0] + p.bins[0] * (idx[1] + p.bins[1] * idx[2])
}

/// The filter outcome of one sample, for tests and reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FilterCounts {
    /// Valid samples of the estimate.
    pub estimated: u64,
    /// Samples that passed the vote.
    pub voted: u64,
    /// Samples removed as small islands.
    pub islands: u64,
    /// Samples kept.
    pub kept: u64,
}

/// The evidence of one sample of the reference map against each planned neighbour map: bit j
/// is neighbour j. The vote of [`finish`] weighs it with the sample's inliers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Votes {
    /// The neighbour supports the sample ([`Evidence::Support`]).
    pub support: u16,
    /// The neighbour contradicts it ([`Evidence::SeeThrough`] or [`Evidence::Incompatible`]).
    pub contradiction: u16,
    /// A supporting neighbour whose triangulation angle with the reference counts.
    pub angle: u16,
}

/// The evidence of every sample of `reference` (the samples of the reference estimate) against
/// the planned neighbour maps (None: absent, no evidence): the CPU kernel of the filter's
/// evidence, whose GPU form is `gpu::filter`. Not valid samples get no votes.
pub fn votes(reference: &SampleMap, maps: &[Option<SampleMap>], params: &DepthParams) -> Vec<Votes> {
    votes_of(reference, maps.len(), &|j, _| maps[j].as_ref(), params)
}

/// [`votes`] against the maps of every view of each planned neighbour image (empty: absent).
/// A neighbour with several views gives the evidence of its owner view of the point
/// ([`crate::view::owner_view`], dense §5.10 "Virtual views"): one vote per physical image,
/// never the view that agrees better. With one view each, the same votes as [`votes`].
pub fn votes_by_image(reference: &SampleMap, maps: &[Vec<SampleMap>], params: &DepthParams) -> Vec<Votes> {
    let views: Vec<Vec<DepthView>> = maps.iter().map(|m| m.iter().map(|s| s.view).collect()).collect();
    votes_of(
        reference,
        maps.len(),
        &|j, x| match maps[j].as_slice() {
            [] => None,
            [one] => Some(one),
            many => crate::view::owner_view(&views[j], x).map(|(k, _)| &many[k]),
        },
        params,
    )
}

/// The votes with the map of neighbour j for a point (internal frame) given by `map_of`.
fn votes_of<'m>(
    reference: &SampleMap,
    neighbours: usize,
    map_of: &(dyn Fn(usize, &Vector3<f64>) -> Option<&'m SampleMap> + Sync),
    params: &DepthParams,
) -> Vec<Votes> {
    let view = reference.view;
    let w = view.width as usize;
    let centre_r = view.centre();
    let rot_r = view.pose.rotation;
    let min_angle = params.min_triangulation_deg.to_radians();
    (0..reference.valid.len())
        .into_par_iter()
        .map(|i| {
            if !reference.valid[i] {
                return Votes::default();
            }
            let (px, py) = ((i % w) as f64, (i / w) as f64);
            let x_int = view.pose.camera_to_scene(&reference.points[i]);
            let n_int = rot_r.inverse() * reference.normals[i];
            let reprojects = |m_view: &DepthView, m: &Vector3<f64>| -> bool {
                let scene = m_view.pose.camera_to_scene(m);
                view.project(&view.pose.scene_to_camera(&scene))
                    .is_some_and(|(u, v)| (u - px).hypot(v - py) <= params.reprojection_px)
            };
            let mut out = Votes::default();
            for j in 0..neighbours {
                let Some(map) = map_of(j, &x_int) else { continue };
                let x_j = map.view.pose.scene_to_camera(&x_int);
                let n_j = map.view.pose.rotation * n_int;
                let check = |m: &Vector3<f64>| reprojects(&map.view, m);
                let (class, _) = evidence(map, &x_j, Some(&n_j), reference.radius[i], Some(&check), params);
                match class {
                    Evidence::Support => {
                        out.support |= 1 << j;
                        if triangulation_angle(&x_int, &centre_r, &map.view.centre()) >= min_angle {
                            out.angle |= 1 << j;
                        }
                    }
                    Evidence::SeeThrough | Evidence::Incompatible => out.contradiction |= 1 << j,
                    Evidence::Occluded | Evidence::NoEvidence => {}
                }
            }
            out
        })
        .collect()
}

/// The filter of variant A for one reference image: the vote of its planned neighbours'
/// committed pass A maps (absent ones give no evidence and never count as agreement), the
/// triangulation-angle rule, small-region removal by the filter strength, the confidence, the
/// reduced levels, and the footprint summary. `neighbours` follows the plan's order, each with the
/// maps of its views (empty: an absent map, with its reason in `absent`). With the sum vote
/// ([`DepthParams::vote`], the default) the map is [`crate::vote::filter`]'s.
pub fn filter(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    neighbours: &[Vec<&DepthEstimate>],
    absent: Vec<Absent>,
    params: &DepthParams,
) -> (DepthMap, FilterCounts) {
    if let Some(vote) = &params.vote {
        return crate::vote::filter(plan, view_plan, estimate, neighbours, absent, vote, params);
    }
    let reference = SampleMap::of_estimate(estimate, params);
    let maps: Vec<Vec<SampleMap>> =
        neighbours.iter().map(|n| n.iter().map(|e| SampleMap::of_estimate(e, params)).collect()).collect();
    let votes = votes_by_image(&reference, &maps, params);
    finish(plan, view_plan, estimate, &reference, &votes, absent, params)
}

/// The rest of the filter after the evidence ([`votes`], or its GPU form): the vote, small-region
/// removal, the confidence, the levels, and the footprint summary. `reference` holds the samples
/// of `estimate`; `votes` has one entry per sample.
pub fn finish(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    reference: &SampleMap,
    votes: &[Votes],
    absent: Vec<Absent>,
    params: &DepthParams,
) -> (DepthMap, FilterCounts) {
    let view = estimate.header.view;
    let (w, h) = (view.width as usize, view.height as usize);
    let mut counts = FilterCounts::default();
    // The owner rule among the views of the reference image (dense §5.10 "Virtual views"): a
    // sample whose place another view owns is that view's to give, so one physical pixel never
    // gives two depths. The one view of a photo owns all its samples.
    let own_views: Vec<DepthView> = plan.views_of(view_plan.image.image).map(|v| v.view).collect();
    let me = own_views.iter().position(|v| v.view == view.view);
    let owned = |i: usize| -> bool {
        own_views.len() <= 1 || {
            let x = view.pose.camera_to_scene(&reference.points[i]);
            crate::view::owner_view(&own_views, &x).map(|o| o.0) == me
        }
    };
    let mut confidence = vec![0u8; w * h];
    let mut keep = vec![false; w * h];
    // Rows in parallel (on the slots of the task): each sample's vote is its own.
    let row = w.max(1);
    (counts.estimated, counts.voted) = (keep.par_chunks_mut(row), confidence.par_chunks_mut(row))
        .into_par_iter()
        .enumerate()
        .map(|(y, (keep, confidence))| {
            let (mut estimated, mut voted) = (0, 0);
            for x in (0..keep.len()).filter(|x| reference.valid[y * w + x]) {
                let i = y * w + x;
                estimated += 1;
                if !owned(i) {
                    continue;
                }
                let v = votes.get(i).copied().unwrap_or_default();
                // The weights in neighbour order: the sums are the same bytes whichever kernel
                // gave the evidence.
                let (mut w_sup, mut w_con) = (0.0, 0.0);
                for j in 0..MAX_NEIGHBOURS {
                    let inlier = estimate.inliers[i] & (1 << j) != 0;
                    if v.support & (1 << j) != 0 {
                        w_sup += if inlier { params.vote_support.0 } else { params.vote_support.1 };
                    } else if v.contradiction & (1 << j) != 0 {
                        w_con +=
                            if inlier { params.vote_contradiction.0 } else { params.vote_contradiction.1 };
                    }
                }
                let support = v.support.count_ones();
                if support >= 1 && v.angle != 0 && w_sup / (w_sup + w_con) > params.min_support_share {
                    keep[x] = true;
                    confidence[x] = u8::try_from(1 + support).unwrap_or(u8::MAX);
                    voted += 1;
                }
            }
            (estimated, voted)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    // Small-region removal: 8-connected regions of kept samples joined by the continuity rule;
    // a region is removed by its total size. Off (island size 0) removes none.
    let island = params.island_size();
    let mut label = vec![usize::MAX; w * h];
    for s in (0..w * h).filter(|_| island > 0) {
        if !keep[s] || label[s] != usize::MAX {
            continue;
        }
        let mut members = vec![s];
        label[s] = s;
        let mut k = 0;
        while k < members.len() {
            let c = members[k];
            k += 1;
            let (cx, cy) = ((c % w) as i64, (c / w) as i64);
            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let Some(nb) = reference.index(cx + dx, cy + dy) else { continue };
                if keep[nb] && label[nb] == usize::MAX && continuous(reference, c, nb, params) {
                    label[nb] = s;
                    members.push(nb);
                }
            }
        }
        if members.len() < island {
            counts.islands += members.len() as u64;
            for m in members {
                keep[m] = false;
                confidence[m] = 0;
            }
        }
    }
    counts.kept = keep.par_iter().filter(|k| **k).count() as u64;
    let level0 = kept_level(view.width, view.height, &estimate.depth, &estimate.normal, &keep, &confidence);
    (assemble(plan, view_plan, estimate, vec![level0], counts.kept, absent, params), counts)
}

/// A stored level of the pixels of a pass A level that the filter keeps, with their confidence.
pub(crate) fn kept_level(
    width: u32,
    height: u32,
    depth: &[f32],
    normal: &[[i16; 2]],
    keep: &[bool],
    confidence: &[u8],
) -> DepthLevel {
    let mut level = DepthLevel::empty(width, height);
    (&mut level.depth, &mut level.normal, &mut level.confidence, &mut level.valid)
        .into_par_iter()
        .enumerate()
        .filter(|(i, _)| keep[*i])
        .for_each(|(i, (d, n, c, valid))| {
            (*d, *n, *c, *valid) = (depth[i], normal[i], confidence[i], true);
        });
    level
}

/// The filtered map of `estimate` from its first filtered levels: the stored levels past them are
/// reductions of the last one; then the footprint summary, the header, and for a virtual view the
/// physical places of level 0. `kept` counts the valid samples of level 0.
pub(crate) fn assemble(
    plan: &DepthPlan,
    view_plan: &ViewPlan,
    estimate: &DepthEstimate,
    mut levels: Vec<DepthLevel>,
    kept: u64,
    absent: Vec<Absent>,
    params: &DepthParams,
) -> DepthMap {
    let view = estimate.header.view;
    levels.truncate(STORED_LEVELS);
    for l in levels.len() as u32..STORED_LEVELS as u32 {
        let finer = &levels[l as usize - 1];
        let fview = view.at_level(l - 1, finer.width, finer.height);
        let (cw, ch) = level_size(view.width, view.height, l);
        levels.push(reduce(finer, &fview, &view.at_level(l, cw, ch), params));
    }
    let footprints =
        footprint_summary(&plan.volume, &levels[0], &view, &view_plan.camera, plan.size_level, params);
    let outcome = if kept > 0 {
        MapOutcome::Depth
    } else {
        MapOutcome::Empty {
            reason: match &estimate.header.outcome {
                MapOutcome::Empty { reason } => reason.clone(),
                MapOutcome::Depth => "no_agreement".into(),
            },
        }
    };
    let mut header = header(
        plan,
        view_plan,
        view,
        absent,
        params,
        outcome,
        kept,
        &levels[0].depth,
        &levels[0].valid,
        Some(footprints),
    );
    header.absent.sort_by_key(|a| a.image);
    if !crate::view::is_photo_view(&view) {
        header.places = Some(places(view_plan, plan.size_level, &view, &levels[0].valid));
    }
    DepthMap { header, view_mask: estimate.view_mask.clone(), levels, reads: Vec::new() }
}

/// The places of the physical image grid at the chosen size that the kept samples of a virtual
/// view give: each sample's ray through the full calibration to its nearest place, each place
/// counted once.
fn places(view_plan: &ViewPlan, level: u32, view: &DepthView, keep: &[bool]) -> u64 {
    use parallaxcraft_camera::{CameraModel, Projection};
    let Ok(cam) = crate::view::level_model_camera(&view_plan.camera, level) else { return 0 };
    let (w, h) = cam.size();
    let mut seen = vec![false; w as usize * h as usize];
    let vw = view.width as usize;
    for i in (0..keep.len()).filter(|i| keep[*i]) {
        let ray = crate::view::physical_ray(view, (i % vw) as f64, (i / vw) as f64);
        if let Projection::InRaster(p) = cam.project(&ray) {
            let (x, y) = (p.x.round().clamp(0.0, f64::from(w - 1)), p.y.round().clamp(0.0, f64::from(h - 1)));
            seen[y as usize * w as usize + x as usize] = true;
        }
    }
    seen.iter().filter(|s| **s).count() as u64
}

/// One reduction of a filtered level (row "Storage"): of each 2 × 2 group, the valid samples
/// continuous with the nearest one form one local surface; its mean plane is intersected with
/// the coarse pixel's ray. Foreground and background depths are never averaged; the
/// confidence is the smallest of the group.
fn reduce(finer: &DepthLevel, fview: &DepthView, cview: &DepthView, params: &DepthParams) -> DepthLevel {
    let fine = SampleMap::new(*fview, &finer.depth, &finer.normal, &finer.valid, params);
    let cw = cview.width as usize;
    let (fw, fh) = (fview.width as usize, fview.height as usize);
    let mut out = DepthLevel::empty(cview.width, cview.height);
    let cos_min = params.max_incidence_deg.to_radians().cos();
    // Coarse rows in parallel (on the slots of the task); a group's samples in its own order.
    let row = cw.max(1);
    (
        out.depth.par_chunks_mut(row),
        out.normal.par_chunks_mut(row),
        out.confidence.par_chunks_mut(row),
        out.valid.par_chunks_mut(row),
    )
        .into_par_iter()
        .enumerate()
        .for_each(|(cy, (depth, normal_out, confidence, valid))| {
            for cx in 0..cw {
                let (mut group, mut g) = ([0usize; 4], 0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (x, y) = (2 * cx + dx, 2 * cy + dy);
                    if x < fw && y < fh && finer.valid[y * fw + x] {
                        group[g] = y * fw + x;
                        g += 1;
                    }
                }
                let group = &group[..g];
                let Some(&nearest) =
                    group.iter().min_by(|a, b| finer.depth[**a].total_cmp(&finer.depth[**b]))
                else {
                    continue;
                };
                let (mut surface, mut s) = ([0usize; 4], 0);
                for &i in group.iter().filter(|i| **i == nearest || continuous(&fine, nearest, **i, params)) {
                    surface[s] = i;
                    s += 1;
                }
                let surface = &surface[..s];
                let n = surface.len() as f64;
                let centre = surface.iter().fold(Vector3::zeros(), |a, i| a + fine.points[*i]) / n;
                let normal = surface.iter().fold(Vector3::zeros(), |a, i| a + fine.normals[*i]);
                if normal.norm() <= 0.0 {
                    continue;
                }
                let normal = normal.normalize();
                let d = cview.ray(cx as f64, cy as f64);
                let z = normal.dot(&centre) / normal.dot(&d);
                if normal.dot(&d.normalize()).abs() < cos_min || !(z.is_finite() && z > 0.0) {
                    continue;
                }
                depth[cx] = z as f32;
                normal_out[cx] = parallaxcraft_artifact::depth::encode_normal([normal.x, normal.y, normal.z]);
                confidence[cx] = group.iter().map(|i| finer.confidence[*i]).min().unwrap_or(0);
                valid[cx] = depth[cx].is_finite() && depth[cx] > 0.0;
            }
        });
    out
}

/// The footprint summary of one filtered map (dense §5.11): per occupied bin of the partition of
/// `volume`, the count and the median tangent-plane footprint of its samples. The one
/// definition: a later stage that finds a summary missing, or made for another work volume,
/// makes it again with this from the map's finest level.
///
/// The samples of a virtual view stand for the places of the photo (`camera` at `size_level`), not
/// for the view's own pixels, which are finer or coarser ([`view_samples`]): a map keeps the
/// samples its view owns, so the views of a photo count each place once.
pub fn footprint_summary(
    volume: &VolumeBox,
    level: &DepthLevel,
    view: &DepthView,
    camera: &PhysicalCamera,
    size_level: u32,
    params: &DepthParams,
) -> (Partition, Vec<FootprintBin>) {
    if !crate::view::is_photo_view(view)
        && let Ok(lens) = crate::view::level_model_camera(camera, size_level)
    {
        let p = partition(volume, params.footprint_bins);
        return (p, view_samples(volume, &p, level, view, &lens));
    }
    let p = partition(volume, params.footprint_bins);
    let rotation = volume.rotation().unwrap_or_else(|_| UnitQuaternion::identity());
    let w = view.width as usize;
    let lateral = (view.fx * view.fy).sqrt();
    // Each sample's bin and footprint in parallel, then the samples to their bins.
    let samples: Vec<(u32, f64)> = (0..level.valid.len())
        .into_par_iter()
        .filter(|i| level.valid[*i])
        .map(|i| {
            let (x, y) = ((i % w) as f64, (i / w) as f64);
            let z = f64::from(level.depth[i]);
            let d = view.ray(x, y);
            let n = Vector3::from(decode_normal(level.normal[i]));
            let cos = n.dot(&d.normalize()).abs().max(1e-6);
            let footprint = z / lateral / cos.sqrt();
            let scene = view.pose.camera_to_scene(&(d * z));
            (bin_of(volume, &rotation, &p, &scene), footprint)
        })
        .collect();
    let mut bins: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for (bin, footprint) in samples {
        bins.entry(bin).or_default().push(footprint);
    }
    let summary = bins
        .into_par_iter()
        .map(|(bin, mut f)| {
            f.sort_by(f64::total_cmp);
            FootprintBin { bin, samples: f.len() as u64, median: f[f.len() / 2] }
        })
        .collect();
    (p, summary)
}

/// The [`footprint_summary`] of a virtual view of the photo with `lens`: a sample counts as many
/// photo pixels as its view pixel covers (the area of its image through the lens), and its
/// footprint is that of one photo pixel on its tangent plane; the median is over photo pixels.
fn view_samples(
    volume: &VolumeBox,
    p: &Partition,
    level: &DepthLevel,
    view: &DepthView,
    lens: &parallaxcraft_camera::Camera,
) -> Vec<FootprintBin> {
    let rotation = volume.rotation().unwrap_or_else(|_| UnitQuaternion::identity());
    let back = crate::view::from_physical(view).inverse().to_rotation_matrix();
    let (right, down) = (back * Vector3::x() / view.fx, back * Vector3::y() / view.fy);
    let w = view.width as usize;
    // Each sample's bin, footprint and photo pixels in parallel, then the samples to their bins.
    let samples: Vec<(u32, f32, f64)> = (0..level.valid.len())
        .into_par_iter()
        .filter(|i| level.valid[*i])
        .filter_map(|i| {
            let z = f64::from(level.depth[i]);
            let d = view.ray((i % w) as f64, (i / w) as f64);
            let j = lens.project_with_derivatives(&(back * d))?.d_point;
            let (a, b) = (j * right, j * down);
            let pixels = (a.x * b.y - a.y * b.x).abs();
            // The view pixel on the tangent plane: its solid angle is 1 / (fx fy |d|³).
            let cos = Vector3::from(decode_normal(level.normal[i])).dot(&d.normalize()).abs().max(1e-6);
            let area = z * z / (view.fx * view.fy * d.norm() * cos);
            let footprint = (area / pixels).sqrt();
            let scene = view.pose.camera_to_scene(&(d * z));
            (pixels > 0.0 && footprint.is_finite())
                .then(|| (bin_of(volume, &rotation, p, &scene), pixels as f32, footprint))
        })
        .collect();
    let mut bins: BTreeMap<u32, Vec<(f64, f32)>> = BTreeMap::new();
    for (bin, pixels, footprint) in samples {
        bins.entry(bin).or_default().push((footprint, pixels));
    }
    bins.into_par_iter()
        .map(|(bin, mut f)| {
            f.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let total: f64 = f.iter().map(|s| f64::from(s.1)).sum();
            let mut below = 0.0;
            let median = f.iter().find(|s| {
                below += f64::from(s.1);
                2.0 * below > total
            });
            let median = median.or(f.last()).map_or(0.0, |s| s.0);
            FootprintBin { bin, samples: (total.round() as u64).max(1), median }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::params::{DepthSize, FilterStrength};
    use crate::plan::plan;
    use crate::testkit::{TestScene, image_id, index_of, plane_scene};

    fn params() -> DepthParams {
        DepthParams::with_settings(DepthSize::Full, FilterStrength::KeepDetail)
    }

    /// The plan and the true pass A maps of every view.
    fn truth(scene: &TestScene, p: &DepthParams) -> Result<(DepthPlan, Vec<DepthEstimate>), String> {
        let plan = plan(&scene.scene(2), p).map_err(|e| e.to_string())?;
        let maps = (0..scene.cameras.len())
            .map(|i| scene.truth_estimate(&plan, i, p).ok_or(format!("no map of {i}")))
            .collect::<Result<_, _>>()?;
        Ok((plan, maps))
    }

    fn run_filter(
        plan: &DepthPlan,
        maps: &[DepthEstimate],
        image: usize,
        p: &DepthParams,
    ) -> Result<(DepthMap, FilterCounts), String> {
        let vp = plan.view_of(image_id(image).image).ok_or("no view plan")?;
        let neighbours: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        let (map, counts) = filter(plan, vp, &maps[image], &neighbours, Vec::new(), p);
        map.check().map_err(|e| e.to_string())?;
        Ok((map, counts))
    }

    #[test]
    fn evidence_tells_support_occlusion_and_see_through_apart() -> Result<(), String> {
        let p = params();
        let scene = plane_scene(2, 3.0, 10.0, 0.0, (32, 24), 32.0);
        let (_, maps) = truth(&scene, &p)?;
        let map = SampleMap::of_estimate(&maps[0], &p);
        let view = map.view;
        let (u, v) = (15.0, 11.0);
        let z = scene.surface(&view, u, v).ok_or("no surface")?.0;
        let facing = Vector3::new(0.0, 0.0, -1.0);
        let at = |zq: f64, n: &Vector3<f64>| evidence(&map, &view.point(u, v, zq), Some(n), 0.3, None, &p).0;
        assert_eq!(at(z, &facing), Evidence::Support);
        assert_eq!(at(z + 0.02, &facing), Evidence::Support, "within the agreement tolerance");
        // The query point lies behind the measured surface: hidden, never a contradiction.
        assert_eq!(at(z * 1.3, &facing), Evidence::Occluded);
        // The query point lies in front of it: the map sees through it.
        assert_eq!(at(z * 0.7, &facing), Evidence::SeeThrough);
        assert_eq!(at(z, &Vector3::new(1.0, 0.0, 0.0)), Evidence::Incompatible, "a normal 90° off");
        // A place with no valid sample gives no evidence, also when its cell has valid ones.
        let mut holed = maps[0].clone();
        holed.valid[11 * 32 + 15] = false;
        let holed = SampleMap::of_estimate(&holed, &p);
        let (class, _) = evidence(&holed, &view.point(u + 0.2, v, z), Some(&facing), 0.3, None, &p);
        assert_eq!(class, Evidence::NoEvidence);
        Ok(())
    }

    /// The evidence vote's angle rule (the sum vote has none).
    #[test]
    fn no_depth_without_a_triangulation_angle() -> Result<(), String> {
        let p = DepthParams { vote: None, ..params() };
        // A baseline of 0.2 at depth 10: about 1.1°, below the 3° that counts.
        let narrow = plane_scene(3, 0.2, 10.0, 0.0, (32, 24), 32.0);
        let (plan, maps) = truth(&narrow, &p)?;
        let (map, counts) = run_filter(&plan, &maps, 1, &p)?;
        assert_eq!((counts.kept, map.header.valid), (0, 0), "{counts:?}");
        assert!(matches!(map.header.outcome, MapOutcome::Empty { .. }));
        let wide = plane_scene(3, 3.0, 10.0, 0.0, (32, 24), 32.0);
        let (plan, maps) = truth(&wide, &p)?;
        let (map, counts) = run_filter(&plan, &maps, 1, &p)?;
        assert!(counts.kept as f64 > 0.8 * counts.estimated as f64, "{counts:?}");
        // The stored map reads back as written, in its stored form.
        let (name, bytes) = map.encode().map_err(|e| e.to_string())?;
        assert_eq!(DepthMap::decode(&name, &bytes).map_err(|e| e.to_string())?, map.stored());
        Ok(())
    }

    /// Each strength removes the islands below its size, off none; "keep detail" keeps a free
    /// thin line that a stronger one removes.
    #[test]
    fn strengths_remove_islands_by_their_size_and_keep_detail_keeps_a_thin_line() -> Result<(), String> {
        for vote in [None, params().vote] {
            strengths_remove_islands(DepthParams { vote, ..params() })?;
        }
        Ok(())
    }

    fn strengths_remove_islands(p: DepthParams) -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.0, (32, 24), 32.0);
        let (plan, mut maps) = truth(&scene, &p)?;
        // The reference keeps a one-pixel line of 14 samples and an island of 3.
        let r = &mut maps[1];
        let line: Vec<usize> = (8..22).map(|x| 6 * 32 + x).collect();
        let island = [18 * 32 + 10, 18 * 32 + 11, 19 * 32 + 10];
        for i in 0..r.valid.len() {
            r.valid[i] = r.valid[i] && (line.contains(&i) || island.contains(&i));
            if !r.valid[i] {
                (r.depth[i], r.normal[i], r.inliers[i]) = (0.0, [0, 0], 0);
            }
        }
        r.header.valid = 17;
        let both: Vec<usize> =
            line.iter().copied().chain(island).collect::<BTreeSet<_>>().into_iter().collect();
        for (filter, expected) in [
            (FilterStrength::Off, both),
            (FilterStrength::KeepDetail, line),
            (FilterStrength::Balanced, vec![]),
        ] {
            let p = DepthParams { filter, ..p };
            let (map, counts) = run_filter(&plan, &maps, 1, &p)?;
            let kept: Vec<usize> =
                (0..map.levels[0].valid.len()).filter(|i| map.levels[0].valid[*i]).collect();
            assert_eq!(kept, expected, "{filter:?}: {counts:?}");
            assert_eq!(map.header.params["filter"], filter.text());
        }
        Ok(())
    }

    #[test]
    fn absent_neighbours_give_no_evidence_and_an_empty_map_is_valid() -> Result<(), String> {
        for vote in [None, params().vote] {
            absent_neighbours(DepthParams { vote, ..params() })?;
        }
        Ok(())
    }

    fn absent_neighbours(p: DepthParams) -> Result<(), String> {
        let scene = plane_scene(3, 3.0, 10.0, 0.0, (32, 24), 32.0);
        let (plan, maps) = truth(&scene, &p)?;
        let vp = plan.view_of(image_id(1).image).ok_or("no view plan")?;
        // No neighbour map: nothing is supported, the map is empty and still valid.
        let none = vec![Vec::new(); vp.neighbours.len()];
        let (map, counts) = filter(&plan, vp, &maps[1], &none, Vec::new(), &p);
        map.check().map_err(|e| e.to_string())?;
        assert_eq!(counts.kept, 0);
        // One absent neighbour does not block the other's support.
        let mut one: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        one[0] = Vec::new();
        let (_, counts) = filter(&plan, vp, &maps[1], &one, Vec::new(), &p);
        assert!(counts.kept > 0, "{counts:?}");
        // An empty pass A map filters to an empty map.
        let mut empty = maps[1].clone();
        empty.valid.iter_mut().for_each(|v| *v = false);
        empty.header.valid = 0;
        empty.header.outcome = MapOutcome::Empty { reason: "no_support".into() };
        let all: Vec<Vec<&DepthEstimate>> =
            vp.neighbours.iter().map(|n| maps.get(index_of(n)).into_iter().collect()).collect();
        let (map, _) = filter(&plan, vp, &empty, &all, Vec::new(), &p);
        map.check().map_err(|e| e.to_string())?;
        assert_eq!(map.header.outcome, MapOutcome::Empty { reason: "no_support".into() });
        Ok(())
    }

    /// What method D's blocks read of a map ([`SampleMap::depth_radius`]) is the depth and radius
    /// of the sample map over the same region and window to the bit (pxc-ylfr: same output),
    /// with holes, a window at the view's edges and one that the region clips.
    #[test]
    fn depth_radius_is_the_sample_maps_to_the_bit() -> Result<(), String> {
        let p = params();
        let (_, maps) = truth(&plane_scene(3, 3.0, 10.0, 0.4, (64, 48), 64.0), &p)?;
        let e = &maps[0];
        let view = e.header.view;
        let (w, h) = (view.width, view.height);
        // Holes: every 7th pixel and a band of rows, and a far step in depth.
        let mut valid = e.valid.clone();
        let mut depth = e.depth.clone();
        for (i, (v, d)) in valid.iter_mut().zip(depth.iter_mut()).enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            *v &= i % 7 != 3 && !(h / 3..h / 3 + 2).contains(&y);
            if x > w / 2 {
                *d *= 1.5;
            }
        }
        assert!(valid.iter().filter(|v| **v).count() > 100, "the scene has samples");
        let cases = [
            ([0, 0, w, h], [0, 0, w, h]),
            ([0, 0, w, h], [w / 4, h / 5, w / 3 + 1, h / 2 + 3]),
            ([w / 4 - 1, h / 5 - 1, w / 3 + 3, h / 2 + 5], [w / 4, h / 5, w / 3 + 1, h / 2 + 3]),
            ([w / 2, h / 2, w - w / 2, h - h / 2], [w / 2 - 3, h / 2 + 1, w, 40]),
            ([0, 0, 17, h], [0, 2, 16, h]),
        ];
        for (region, window) in cases {
            let [rx, ry, rw, rh] = region.map(|v| v as usize);
            let crop = |layer: &dyn Fn(usize) -> (f32, bool)| -> (Vec<f32>, Vec<bool>) {
                (ry..ry + rh).flat_map(|y| (rx..rx + rw).map(move |x| y * w as usize + x)).map(layer).unzip()
            };
            let (d, v) = crop(&|i| (depth[i], valid[i]));
            let normal = vec![[0i16, 0]; d.len()];
            let sm = SampleMap::of_region(view, region, &d, &normal, &v, &p, window);
            let lean = SampleMap::depth_radius(view, region, &d, &v, &p, window);
            assert_eq!(lean.window, sm.window, "region {region:?} window {window:?}");
            let z: Vec<f32> =
                sm.points.iter().zip(&sm.valid).map(|(q, ok)| if *ok { q.z as f32 } else { 0.0 }).collect();
            let r: Vec<f32> =
                sm.radius.iter().zip(&sm.valid).map(|(r, ok)| if *ok { *r as f32 } else { 0.0 }).collect();
            assert!(
                lean.depth.iter().zip(&z).all(|(a, b)| a.to_bits() == b.to_bits()),
                "depth {region:?} {window:?}"
            );
            assert!(
                lean.radius.iter().zip(&r).all(|(a, b)| a.to_bits() == b.to_bits()),
                "radius {region:?} {window:?}"
            );
            assert_eq!((lean.depth.len(), lean.radius.len()), (z.len(), r.len()));
        }
        Ok(())
    }
}
