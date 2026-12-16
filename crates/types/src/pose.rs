use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

/// The largest distance of a stored quaternion from unit length that a reader accepts (it then
/// normalises). A larger distance is damage, not rounding.
const UNIT_TOLERANCE: f64 = 1e-9;

/// A camera pose: the rigid transform from the scene (the internal frame of a component) to
/// the camera, `x_camera = R · x_scene + t`. The camera centre is derived:
/// `c = −Rᵀ · t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// R, from the scene to the camera.
    pub rotation: UnitQuaternion<f64>,
    /// t, in the camera frame.
    pub translation: Vector3<f64>,
}

/// A pose that cannot be stored or read.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PoseError {
    /// A value is NaN or infinite.
    #[error("the pose has a value that is not finite")]
    NotFinite,
    /// The quaternion is not of unit length within the reader's tolerance.
    #[error("the rotation quaternion has length {0}, not 1")]
    NotUnit(f64),
}

impl Pose {
    /// The pose with no rotation and no translation.
    pub fn identity() -> Self {
        Self { rotation: UnitQuaternion::identity(), translation: Vector3::zeros() }
    }

    /// The pose of a camera at `centre` with the rotation `rotation` (scene to camera).
    pub fn from_centre(rotation: UnitQuaternion<f64>, centre: &Vector3<f64>) -> Self {
        Self { rotation, translation: -(rotation * centre) }
    }

    /// `x_camera = R · x_scene + t`.
    pub fn scene_to_camera(&self, x_scene: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * x_scene + self.translation
    }

    /// `x_scene = Rᵀ · (x_camera − t)`.
    pub fn camera_to_scene(&self, x_camera: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.inverse() * (x_camera - self.translation)
    }

    /// A direction from the camera frame to the scene frame (no translation).
    pub fn direction_to_scene(&self, d_camera: &Unit<Vector3<f64>>) -> Unit<Vector3<f64>> {
        self.rotation.inverse() * *d_camera
    }

    /// The camera centre in the scene frame, `−Rᵀ · t`.
    pub fn centre(&self) -> Vector3<f64> {
        -(self.rotation.inverse() * self.translation)
    }

    /// The quaternion as (w, x, y, z) and the translation, the stored form.
    pub fn to_parts(&self) -> ([f64; 4], [f64; 3]) {
        let q = self.rotation.quaternion();
        ([q.w, q.i, q.j, q.k], [self.translation.x, self.translation.y, self.translation.z])
    }

    /// Reads the stored form. The quaternion must be finite and of unit length within a small
    /// tolerance; it is then normalised, unless it is of unit length within rounding already: a
    /// stored pose reads back bit for bit, so a canonical artifact that holds one stays
    /// canonical. `q` and `−q` are the same rotation and both are accepted as given.
    pub fn from_parts(q: [f64; 4], t: [f64; 3]) -> Result<Self, PoseError> {
        if q.iter().chain(t.iter()).any(|v| !v.is_finite()) {
            return Err(PoseError::NotFinite);
        }
        let quaternion = Quaternion::new(q[0], q[1], q[2], q[3]);
        let norm = quaternion.norm();
        if (norm - 1.0).abs() > UNIT_TOLERANCE {
            return Err(PoseError::NotUnit(norm));
        }
        let rotation = if (norm - 1.0).abs() <= 4.0 * f64::EPSILON {
            UnitQuaternion::new_unchecked(quaternion)
        } else {
            UnitQuaternion::new_normalize(quaternion)
        };
        Ok(Self { rotation, translation: Vector3::new(t[0], t[1], t[2]) })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PoseText {
    /// (w, x, y, z), scene to camera.
    q: [f64; 4],
    t: [f64; 3],
}

impl Serialize for Pose {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let (q, t) = self.to_parts();
        PoseText { q, t }.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Pose {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = PoseText::deserialize(d)?;
        Pose::from_parts(text.q, text.t).map_err(D::Error::custom)
    }
}
