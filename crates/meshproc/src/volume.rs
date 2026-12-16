//! The work volume of the source surface, as a convex polytope (plans/fv/dense.md §5.11
//! "Work-volume boundary": the volume itself, not its axis-aligned box).

use crate::mesh::{dot, norm};

/// A convex volume: the points `p` with `dot(n, p) <= d` for every plane `(n, d)`, `n` a unit
/// normal pointing out. A point is inside when no plane is exceeded by more than the rounding
/// tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexVolume {
    planes: Vec<([f64; 3], f64)>,
    tolerance: f64,
}

/// The relative rounding tolerance of the containment check: a share of the largest extent
/// (ours: a few units of the last place of a coordinate, never a margin of the method).
pub const ROUNDING_SHARE: f64 = 1e-12;

/// A volume that cannot be used.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the work volume has a value that is not finite, a normal that is not a unit vector, or no extent")]
pub struct VolumeError;

impl ConvexVolume {
    /// An oriented box: `axes` are the unit axes of the box (rows), `half` its half extents.
    pub fn oriented_box(centre: [f64; 3], axes: [[f64; 3]; 3], half: [f64; 3]) -> Result<Self, VolumeError> {
        let mut planes = Vec::with_capacity(6);
        for (axis, h) in axes.iter().zip(half) {
            if !(h.is_finite() && h > 0.0) {
                return Err(VolumeError);
            }
            let c = dot(*axis, centre);
            planes.push((*axis, c + h));
            planes.push(([-axis[0], -axis[1], -axis[2]], -c + h));
        }
        let extent = half.iter().fold(0.0_f64, |m, h| m.max(*h)) + norm(centre);
        Self::from_planes(planes, extent)
    }

    /// A volume from its planes; `extent` sets the rounding tolerance.
    pub fn from_planes(planes: Vec<([f64; 3], f64)>, extent: f64) -> Result<Self, VolumeError> {
        let unit = |n: [f64; 3]| (norm(n) - 1.0).abs() < 1e-9;
        if planes.is_empty()
            || !extent.is_finite()
            || planes.iter().any(|(n, d)| !d.is_finite() || !n.iter().all(|c| c.is_finite()) || !unit(*n))
        {
            return Err(VolumeError);
        }
        Ok(Self { planes, tolerance: ROUNDING_SHARE * extent.max(1.0) })
    }

    /// The same volume with the rounding tolerance of the product that holds the surface (C8
    /// accepts a vertex within a fixed share of a voxel of its volume): a larger tolerance only,
    /// never a margin of the method.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self, VolumeError> {
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(VolumeError);
        }
        self.tolerance = self.tolerance.max(tolerance);
        Ok(self)
    }

    /// Whether `p` is inside, within the rounding tolerance.
    pub fn contains(&self, p: [f64; 3]) -> bool {
        self.planes.iter().all(|(n, d)| dot(*n, p) - d <= self.tolerance)
    }
}
