//! The adjustment problem: sensors, cameras, points, image observations, and the parameter
//! layout with the internal gauge of each component.

use nalgebra::{Matrix3, Matrix3x2, Vector2, Vector3};
use parallaxcraft_camera::Camera;
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::FrameTerm;

/// A sensor of the problem: its calibration with the valid disc that this solve uses, and the
/// terms that the solve adjusts. The other terms keep their values bit for bit.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorBlock {
    pub camera: Camera,
    /// The adjusted terms, in the order of [`FrameTerm::ALL`].
    pub free: Vec<FrameTerm>,
}

/// A camera (one oriented image).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraBlock {
    pub pose: Pose,
    pub sensor: usize,
    /// Held at its pose (a camera outside a local adjustment that sees its points).
    pub fixed: bool,
    /// The component: each has its own internal gauge.
    pub component: usize,
    /// The principal-point offset of this image, pixels: added to the projection of its
    /// sensor's calibration, so the image's principal point is the sensor's (cx, cy) plus this
    /// (a principal point per image, the focal length and distortion shared: sensor-shift
    /// stabilisation moves the sensor behind the lens from photo to photo, pxc-lpob). Zero for
    /// one principal point per sensor.
    pub principal: Vector2<f64>,
    /// The offset is adjusted (ignored for a fixed camera, whose offset is held with its
    /// pose). Free offsets together with a free cx or cy of their sensor leave a null
    /// direction (their mean against the sensor's term): the caller holds one of the two.
    pub principal_free: bool,
    /// The focal-length offset of this image, pixels: added to its sensor's f, so the image's
    /// focal length is the sensor's plus this (a focal length per image, the principal point
    /// and distortion its sensor's: a phone lens changes its focal length with its focus
    /// position, pxc-o8uo). Zero for the sensor's focal length.
    pub focal: f64,
    /// The prior of the focal-length offset: its standard deviation, pixels, about zero (the
    /// sensor's f). `Some` adjusts the offset under that prior (ignored for a fixed camera,
    /// whose offset is held with its pose); `None` holds it. The prior is one more residual
    /// `focal / σ` of the cost, so free offsets and a free f of their sensor leave no null
    /// direction.
    pub focal_prior: Option<f64>,
}

impl CameraBlock {
    /// The prior standard deviation of the focal-length offset when the offset is adjusted.
    pub fn focal_free(&self) -> Option<f64> {
        self.focal_prior.filter(|s| !self.fixed && s.is_finite() && *s > 0.0)
    }
}

/// An image observation of a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    pub camera: usize,
    pub point: usize,
    /// The measured pixel in the stored grid.
    pub pixel: Vector2<f64>,
    /// The standard deviation of each pixel coordinate (tie-point accuracy × feature scale).
    pub sigma: f64,
}

/// A bundle-adjustment problem. Every point is adjusted; a point with no observation is left
/// out of the solve.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub sensors: Vec<SensorBlock>,
    pub cameras: Vec<CameraBlock>,
    pub points: Vec<Vector3<f64>>,
    pub observations: Vec<Observation>,
}

/// How the gauge of one component is fixed (plans/fv/sparse.md §5.6 "Two-frame gauge rule"):
/// exactly the degrees that its fixed cameras leave free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ComponentGauge {
    /// No fixed camera: the pose of the reference camera is held (six degrees) and the
    /// distance from it to the scale camera (one scalar).
    Internal { reference: usize, scale: usize, distance: f64 },
    /// One fixed camera: it is the reference; the distance from it to the scale camera fixes
    /// the scale (one fixed camera does not fix the scale).
    OneFixed { fixed: usize, scale: usize, distance: f64 },
    /// Two or more fixed cameras with distinct centres fix all seven degrees.
    Fixed,
    /// The component cannot be gauged: one camera only, or all centres at one place.
    Degenerate,
}

/// The role of one camera in the parameter layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CameraRole {
    Held,
    Free,
    /// The rotation and the two centre directions orthogonal to the baseline to `anchor`.
    Scale {
        anchor: usize,
        basis: Matrix3x2<f64>,
    },
}

/// The parameter layout of a solve: the order of the reduced (camera and sensor) unknowns.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Layout {
    pub roles: Vec<CameraRole>,
    /// The first reduced index of each camera's parameters: its pose unknowns
    /// (`pose_width`), then its two principal-point offsets when they are free, then its
    /// focal-length offset when it is free.
    pub camera_offset: Vec<usize>,
    pub camera_width: Vec<usize>,
    /// The pose unknowns of each camera (0, 5 or 6), the first of its `camera_width`.
    pub pose_width: Vec<usize>,
    /// The reduced index of each camera's first principal-point offset, when they are free.
    pub principal_at: Vec<Option<usize>>,
    /// The reduced index of each camera's focal-length offset and its prior standard deviation,
    /// when it is free.
    pub focal_at: Vec<Option<(usize, f64)>>,
    pub sensor_offset: Vec<usize>,
    /// Indices of the free terms in [`FrameTerm::ALL`] order.
    pub sensor_free: Vec<Vec<usize>>,
    /// Total reduced unknowns.
    pub reduced: usize,
    /// The observations of each point, in observation order (empty for a point with none).
    pub by_point: Groups,
    /// The observations of each camera, in observation order.
    pub by_camera: Groups,
    /// The E blocks of each point (`J_redᵀ J_p` of a camera or sensor it couples to), in the
    /// order of their first observation: per observation its camera, then its sensor; a node
    /// with no unknown has none. The same for every linearisation of a solve.
    pub point_blocks: PointBlocks,
    pub gauges: Vec<ComponentGauge>,
}

/// Lists of observation indices by an owner (a point or a camera), stored flat: 4 bytes an
/// observation and one start per owner (plans/fv/sparse.md §5.6 "The large problem": the
/// working set of a solve is counted from its observations).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Groups {
    start: Vec<usize>,
    items: Vec<u32>,
}

impl Groups {
    /// Groups `n` owners by `owner_of` of each item, in item order; an item whose owner is out
    /// of range is in no group.
    fn new(n: usize, owners: impl Iterator<Item = usize> + Clone) -> Self {
        let mut count = vec![0usize; n + 1];
        for o in owners.clone() {
            if o < n {
                count[o + 1] += 1;
            }
        }
        for k in 0..n {
            count[k + 1] += count[k];
        }
        let mut next = count.clone();
        let mut items = vec![0u32; count[n]];
        for (i, o) in owners.enumerate() {
            if o < n {
                items[next[o]] = i as u32;
                next[o] += 1;
            }
        }
        Self { start: count, items }
    }

    /// The items of owner `k`.
    pub(crate) fn of(&self, k: usize) -> &[u32] {
        &self.items[self.start[k]..self.start[k + 1]]
    }

    pub(crate) fn len(&self) -> usize {
        self.start.len() - 1
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &[u32]> {
        (0..self.len()).map(|k| self.of(k))
    }
}

/// The E blocks of every point, stored flat ([`Layout::point_blocks`]): per block its first
/// reduced unknown, its rows, and where its `rows × 3` values start (by column: the rows of
/// coordinate x, then y, then z).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PointBlocks {
    /// Per point: its first block; one more entry at the end.
    pub start: Vec<usize>,
    pub offset: Vec<u32>,
    pub rows: Vec<u32>,
    pub values_at: Vec<usize>,
    /// The number of values of all blocks.
    pub values: usize,
}

impl PointBlocks {
    /// The blocks of point `p`.
    pub(crate) fn of(&self, p: usize) -> std::ops::Range<usize> {
        self.start[p]..self.start[p + 1]
    }

    /// The blocks of a structure test: per point the first unknowns of its blocks, one row
    /// each.
    #[cfg(test)]
    pub(crate) fn of_offsets(points: &[Vec<usize>]) -> Self {
        let mut out = Self { start: vec![0], offset: vec![], rows: vec![], values_at: vec![], values: 0 };
        for blocks in points {
            for &o in blocks {
                out.offset.push(o as u32);
                out.rows.push(1);
                out.values_at.push(out.values);
                out.values += 3;
            }
            out.start.push(out.offset.len());
        }
        out
    }
}

/// The internal gauge of every component, by the stated rule: the reference camera is the
/// first free camera of the component (the caller orders cameras by stable id); the scale
/// camera is the free camera farthest from the reference (or the fixed camera), first in order
/// on a tie.
pub fn gauges(problem: &Problem) -> Vec<ComponentGauge> {
    let n = problem.cameras.iter().map(|c| c.component + 1).max().unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for comp in 0..n {
        let members: Vec<usize> =
            (0..problem.cameras.len()).filter(|&i| problem.cameras[i].component == comp).collect();
        let fixed: Vec<usize> = members.iter().copied().filter(|&i| problem.cameras[i].fixed).collect();
        let free: Vec<usize> = members.iter().copied().filter(|&i| !problem.cameras[i].fixed).collect();
        let centre = |i: usize| problem.cameras[i].pose.centre();
        let farthest = |from: usize, among: &[usize]| -> Option<(usize, f64)> {
            let mut best: Option<(usize, f64)> = None;
            for &i in among {
                let d = (centre(i) - centre(from)).norm();
                if i != from && best.is_none_or(|(_, bd)| d > bd) {
                    best = Some((i, d));
                }
            }
            best.filter(|(_, d)| *d > 0.0 && d.is_finite())
        };
        let gauge = match fixed.len() {
            0 => match free.first() {
                Some(&reference) => match farthest(reference, &free) {
                    Some((scale, distance)) => ComponentGauge::Internal { reference, scale, distance },
                    None => ComponentGauge::Degenerate,
                },
                None => ComponentGauge::Degenerate,
            },
            1 => match farthest(fixed[0], &free) {
                Some((scale, distance)) => ComponentGauge::OneFixed { fixed: fixed[0], scale, distance },
                None if free.is_empty() => ComponentGauge::Fixed,
                None => ComponentGauge::Degenerate,
            },
            _ => {
                let spread = fixed.iter().any(|&i| (centre(i) - centre(fixed[0])).norm() > 0.0);
                if spread { ComponentGauge::Fixed } else { ComponentGauge::Degenerate }
            }
        };
        out.push(gauge);
    }
    out
}

/// An orthonormal basis of the plane orthogonal to `d`.
fn orthogonal_basis(d: &Vector3<f64>) -> Matrix3x2<f64> {
    let d = d.normalize();
    let helper = if d.x.abs() < 0.9 { Vector3::x() } else { Vector3::y() };
    let a = d.cross(&helper).normalize();
    let b = d.cross(&a);
    Matrix3x2::from_columns(&[a, b])
}

impl Layout {
    pub(crate) fn new(problem: &Problem, gauges: Vec<ComponentGauge>) -> Self {
        Self::with_bases(problem, gauges, None)
    }

    /// The layout with the scale cameras' bases given per camera (a resumed solve keeps the
    /// bases of its start: [`crate::lm::SolveState::bases`]); `None`, or a camera with none,
    /// takes the basis orthogonal to its baseline now.
    pub(crate) fn with_bases(
        problem: &Problem,
        gauges: Vec<ComponentGauge>,
        bases: Option<&[Option<Matrix3x2<f64>>]>,
    ) -> Self {
        let given = |camera: usize| bases.and_then(|b| b.get(camera).copied().flatten());
        let mut roles: Vec<CameraRole> = problem
            .cameras
            .iter()
            .map(|c| if c.fixed { CameraRole::Held } else { CameraRole::Free })
            .collect();
        for g in &gauges {
            match *g {
                ComponentGauge::Internal { reference, scale, .. } => {
                    roles[reference] = CameraRole::Held;
                    let d = problem.cameras[scale].pose.centre() - problem.cameras[reference].pose.centre();
                    let basis = given(scale).unwrap_or_else(|| orthogonal_basis(&d));
                    roles[scale] = CameraRole::Scale { anchor: reference, basis };
                }
                ComponentGauge::OneFixed { fixed, scale, .. } => {
                    let d = problem.cameras[scale].pose.centre() - problem.cameras[fixed].pose.centre();
                    let basis = given(scale).unwrap_or_else(|| orthogonal_basis(&d));
                    roles[scale] = CameraRole::Scale { anchor: fixed, basis };
                }
                ComponentGauge::Fixed | ComponentGauge::Degenerate => {}
            }
        }
        let mut offset = 0;
        let mut camera_offset = Vec::with_capacity(roles.len());
        let mut camera_width = Vec::with_capacity(roles.len());
        let mut pose_width = Vec::with_capacity(roles.len());
        let mut principal_at = Vec::with_capacity(roles.len());
        let mut focal_at = Vec::with_capacity(roles.len());
        for (r, c) in roles.iter().zip(&problem.cameras) {
            let pw = match r {
                CameraRole::Held => 0,
                CameraRole::Free => 6,
                CameraRole::Scale { .. } => 5,
            };
            let mut w = pw;
            principal_at.push((c.principal_free && !c.fixed).then(|| {
                w += 2;
                offset + pw
            }));
            focal_at.push(c.focal_free().map(|sigma| {
                w += 1;
                (offset + w - 1, sigma)
            }));
            camera_offset.push(offset);
            camera_width.push(w);
            pose_width.push(pw);
            offset += w;
        }
        let mut sensor_offset = Vec::with_capacity(problem.sensors.len());
        let mut sensor_free = Vec::with_capacity(problem.sensors.len());
        for s in &problem.sensors {
            let mut free: Vec<usize> = s.free.iter().map(|t| t.index()).collect();
            free.sort_unstable();
            free.dedup();
            sensor_offset.push(offset);
            offset += free.len();
            sensor_free.push(free);
        }
        let obs = &problem.observations;
        let by_point = Groups::new(problem.points.len(), obs.iter().map(|o| o.point));
        let by_camera = Groups::new(problem.cameras.len(), obs.iter().map(|o| o.camera));
        let mut point_blocks = PointBlocks {
            start: vec![0],
            offset: Vec::new(),
            rows: Vec::new(),
            values_at: Vec::new(),
            values: 0,
        };
        for p in 0..by_point.len() {
            let first = point_blocks.offset.len();
            for &i in by_point.of(p) {
                let o = &obs[i as usize];
                let sensor = problem.cameras[o.camera].sensor;
                for (offset, rows) in [
                    (camera_offset[o.camera], camera_width[o.camera]),
                    (sensor_offset[sensor], sensor_free[sensor].len()),
                ] {
                    if rows == 0 || point_blocks.offset[first..].contains(&(offset as u32)) {
                        continue;
                    }
                    point_blocks.offset.push(offset as u32);
                    point_blocks.rows.push(rows as u32);
                    point_blocks.values_at.push(point_blocks.values);
                    point_blocks.values += rows * 3;
                }
            }
            point_blocks.start.push(point_blocks.offset.len());
        }
        Self {
            roles,
            camera_offset,
            camera_width,
            pose_width,
            principal_at,
            focal_at,
            sensor_offset,
            sensor_free,
            reduced: offset,
            by_point,
            by_camera,
            point_blocks,
            gauges,
        }
    }
}

impl Layout {
    /// Per camera: the basis of a scale camera.
    pub(crate) fn bases(&self) -> Vec<Option<Matrix3x2<f64>>> {
        self.roles
            .iter()
            .map(|r| match r {
                CameraRole::Scale { basis, .. } => Some(*basis),
                _ => None,
            })
            .collect()
    }
}

/// `[v]×`, the cross-product matrix.
pub(crate) fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}
