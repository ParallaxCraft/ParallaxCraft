//! More of the export transform (plans/fv/formats.md §3.8 "Export transform"). The type
//! [`ExportTransform`] is defined in the crate root for C11 and C13 alike: the writer receives the
//! resolved transform from the internal frame `b` to the file frame,
//! `x_e = s · Q · x_b + d`, with `s > 0`, `Q` a proper rotation, and `d` the frame translation
//! minus the shift. The transform is applied once, in `f64`, before any cast.
//!
//! In the MVP `s = 1` and the frame is the model frame: `Q` and `d` come from the product's
//! frame relation. A scale of 1 never claims a known metric scale: the frame status says what
//! is known.

use crate::{ExportError, ExportTransform};

/// How far from orthonormal `Q` may be (the `f64` rounding of a composed rotation).
const ORTHO_TOLERANCE: f64 = 1e-9;

impl ExportTransform {
    /// The check of the raster and surface exports: [`ExportTransform::validate`] (finite, `s > 0`)
    /// and `Q` a proper rotation (orthonormal, determinant +1, within 1e-9). A writer that reads
    /// a grid or a face winding needs this: a mirror would flip both.
    pub fn validate_proper(&self) -> Result<(), ExportError> {
        self.validate()?;
        let q = &self.rotation;
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|k| q[i][k] * q[j][k]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                if (dot - want).abs() > ORTHO_TOLERANCE {
                    return Err(ExportError::Input("the export rotation is not orthonormal".into()));
                }
            }
        }
        let det = q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1])
            - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0])
            + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
        if (det - 1.0).abs() > ORTHO_TOLERANCE {
            return Err(ExportError::Input(
                "the export rotation is not proper (determinant is not +1)".into(),
            ));
        }
        Ok(())
    }

    /// A step or edge vector: `s · Q · v`. A shift never changes a step.
    pub fn vector(&self, v: [f64; 3]) -> [f64; 3] {
        let q = &self.rotation;
        let row = |i: usize| self.scale * (q[i][0] * v[0] + q[i][1] * v[1] + q[i][2] * v[2]);
        [row(0), row(1), row(2)]
    }

    /// A normal: `Q · n`, no scale. A proper rotation keeps the face winding.
    pub fn normal(&self, n: [f64; 3]) -> [f64; 3] {
        let q = &self.rotation;
        let row = |i: usize| q[i][0] * n[0] + q[i][1] * n[1] + q[i][2] * n[2];
        [row(0), row(1), row(2)]
    }
}

/// The glTF axis change `(x, y, z) → (x, z, −y)` (glTF is Y-up, right-handed; plans/fv/formats.md
/// §7.5 "glTF 2.0 and GLB"). A proper rotation, so the face winding is unchanged.
pub fn gltf_axes(v: [f64; 3]) -> [f64; 3] {
    [v[0], v[2], -v[1]]
}
