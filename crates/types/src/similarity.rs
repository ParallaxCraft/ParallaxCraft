use nalgebra::{UnitQuaternion, Vector3};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::Pose;

/// A similarity transform from the internal frame of a component to its world frame:
/// `x_world = s · R · x_internal + t`. The scale is positive and the rotation proper: a
/// reflection cannot be stored (plans/plan.md §3.4 "Numbers").
///
/// A numeric scale of 1 says nothing about a physical scale: that is the frame status
/// ([`crate::FrameStatus`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    scale: f64,
    rotation: UnitQuaternion<f64>,
    translation: Vector3<f64>,
}

/// A similarity that cannot be made.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SimilarityError {
    /// The scale is not a finite positive number.
    #[error("the scale {0} is not a finite positive number")]
    Scale(f64),
    /// A rotation or translation value is not finite, or the quaternion is not of unit length.
    #[error("the rotation or translation is not valid: {0}")]
    Rigid(#[from] crate::PoseError),
}

impl Similarity {
    /// The identity transform.
    pub fn identity() -> Self {
        Self { scale: 1.0, rotation: UnitQuaternion::identity(), translation: Vector3::zeros() }
    }

    /// A similarity with a checked scale.
    pub fn new(
        scale: f64,
        rotation: UnitQuaternion<f64>,
        translation: Vector3<f64>,
    ) -> Result<Self, SimilarityError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(SimilarityError::Scale(scale));
        }
        if translation.iter().any(|v| !v.is_finite()) {
            return Err(SimilarityError::Rigid(crate::PoseError::NotFinite));
        }
        Ok(Self { scale, rotation, translation })
    }

    /// s.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// R.
    pub fn rotation(&self) -> UnitQuaternion<f64> {
        self.rotation
    }

    /// t.
    pub fn translation(&self) -> Vector3<f64> {
        self.translation
    }

    /// `s · R · x + t`.
    pub fn apply(&self, x_internal: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * x_internal * self.scale + self.translation
    }

    /// `Rᵀ · (x − t) / s`.
    pub fn apply_inverse(&self, x_world: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.inverse() * (x_world - self.translation) / self.scale
    }

    /// The rigid pose of a camera in the world frame, from its pose in the internal frame: the
    /// rotation `R_c · Rᵀ` and the centre `s · R · c + t`. Camera-frame lengths are then in
    /// world units.
    pub fn pose_to_world(&self, pose: &Pose) -> Pose {
        let rotation = pose.rotation * self.rotation.inverse();
        let centre = self.apply(&pose.centre());
        Pose::from_centre(rotation, &centre)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SimilarityText {
    s: f64,
    /// (w, x, y, z).
    q: [f64; 4],
    t: [f64; 3],
}

impl Serialize for Similarity {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let q = self.rotation.quaternion();
        SimilarityText {
            s: self.scale,
            q: [q.w, q.i, q.j, q.k],
            t: [self.translation.x, self.translation.y, self.translation.z],
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for Similarity {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = SimilarityText::deserialize(d)?;
        let rigid = Pose::from_parts(text.q, text.t).map_err(D::Error::custom)?;
        Similarity::new(text.s, rigid.rotation, rigid.translation).map_err(D::Error::custom)
    }
}
