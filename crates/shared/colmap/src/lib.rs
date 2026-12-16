#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The COLMAP sparse model: its types, the projection of the camera models that this crate
//! writes, the writer and strict reader of the text model (`cameras.txt`, `images.txt`,
//! `points3D.txt`) and of the binary model (`cameras.bin`, `images.bin`, `points3D.bin`, module
//! [`binary`]).
//! Bytes out: the crate reads and writes no file, and it has no dependency. It is written to
//! the `craft-libs` rules and moves there when it is stable (plans/fv/formats.md §7.6).
//!
//! # Specification
//!
//! COLMAP, "Output Format" and "Camera Models" (colmap.github.io/format.html and
//! colmap.github.io/cameras.html, documentation 4.x, read 2026-12-06), and the equations of the
//! models `OPENCV` and `FULL_OPENCV` in `src/colmap/sensor/models/opencv.h` of the COLMAP
//! repository (read only to get the equations; no code is copied).
//!
//! - `cameras.txt`: one line per camera, `CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]`.
//! - `images.txt`: two lines per image, `IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`, then the
//!   observations `X Y POINT3D_ID` one after the other on one line. An observation with no 3D
//!   point has the id `-1`. An image with no observation has an empty second line.
//! - `points3D.txt`: one line per point, `POINT3D_ID X Y Z R G B ERROR TRACK[]`, the track as
//!   `IMAGE_ID POINT2D_IDX` pairs; `POINT2D_IDX` is the index of the observation in the second
//!   line of its image, from 0.
//! - Lines that start with `#` are comments.
//! - The pose maps the world to the camera, `x_cam = R(q) · x_world + t`, with the Hamilton
//!   unit quaternion `q = (w, x, y, z)`. Camera axes: x right, y down, z forward.
//! - Pixels: the image corner is (0, 0), so the centre of the first pixel is (0.5, 0.5).
//! - Id types: camera and image ids `u32`, 3D point ids `u64`, observation indices `u32`. The
//!   largest value of each type is COLMAP's invalid id and is never written.
//! - A model with no `rigs.txt` and `frames.txt` is read by COLMAP with one trivial rig per
//!   camera; this writer writes the three files of the model with no rig.
//!
//! # The camera models
//!
//! For a point in the camera frame, `u = X/Z`, `v = Y/Z`, `r² = u² + v²`:
//!
//! ```text
//! PINHOLE       fx fy cx cy
//!               x = fx u + cx,  y = fy v + cy
//! OPENCV        fx fy cx cy k1 k2 p1 p2
//!               L = 1 + k1 r² + k2 r⁴
//! FULL_OPENCV   fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6
//!               L = (1 + k1 r² + k2 r⁴ + k3 r⁶) / (1 + k4 r² + k5 r⁴ + k6 r⁶)
//! both          u′ = u·L + 2 p1 u v + p2 (r² + 2u²)
//!               v′ = v·L + 2 p2 u v + p1 (r² + 2v²)
//!               x = fx u′ + cx,  y = fy v′ + cy
//! OPENCV_FISHEYE fx fy cx cy k1 k2 k3 k4
//!               θ = atan(r),  θd = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)
//!               u′ = u θd / r,  v′ = v θd / r   (u′ = u, v′ = v at r = 0)
//!               x = fx u′ + cx,  y = fy v′ + cy
//! ```
//!
//! `OPENCV_FISHEYE` takes θ from `X/Z`, so it holds no ray at or past 90° from the axis.
//!
//! # Determinism
//!
//! The writer adds no time or host value. Cameras, images and points are written in the order of
//! their ids; numbers are written in the shortest decimal form that reads back to the same
//! `f64`. The same model gives the same bytes.
//!
//! # Checks
//!
//! [`write_text`] refuses a model that COLMAP would read wrongly: an id twice or the invalid id,
//! a value that is not finite, a quaternion that is not of unit length, a camera parameter list
//! of the wrong length, an image of an unknown camera, a name that the text line cannot hold
//! (empty, absolute, with `\`, a space or another white-space or control character), or a
//! reference between an observation and a track entry that does not go both ways.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

pub mod binary;

/// The camera models that this crate writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CameraModel {
    /// `fx fy cx cy`.
    Pinhole,
    /// `fx fy cx cy k1 k2 p1 p2`.
    Opencv,
    /// `fx fy cx cy k1 k2 k3 k4`.
    OpencvFisheye,
    /// `fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6`.
    FullOpencv,
}

impl CameraModel {
    /// Every model of this crate.
    pub const ALL: [CameraModel; 4] =
        [CameraModel::Pinhole, CameraModel::Opencv, CameraModel::OpencvFisheye, CameraModel::FullOpencv];

    /// The model name of the text file.
    pub fn name(self) -> &'static str {
        match self {
            CameraModel::Pinhole => "PINHOLE",
            CameraModel::Opencv => "OPENCV",
            CameraModel::OpencvFisheye => "OPENCV_FISHEYE",
            CameraModel::FullOpencv => "FULL_OPENCV",
        }
    }

    /// The model id of the binary file.
    pub fn id(self) -> i32 {
        match self {
            CameraModel::Pinhole => 1,
            CameraModel::Opencv => 4,
            CameraModel::OpencvFisheye => 5,
            CameraModel::FullOpencv => 6,
        }
    }

    /// The model of a text name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.name() == name)
    }

    /// The model of a binary id.
    pub fn from_id(id: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.id() == id)
    }

    /// The number of parameters.
    pub fn param_count(self) -> usize {
        match self {
            CameraModel::Pinhole => 4,
            CameraModel::Opencv | CameraModel::OpencvFisheye => 8,
            CameraModel::FullOpencv => 12,
        }
    }
}

/// A camera (intrinsics).
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub id: u32,
    pub model: CameraModel,
    pub width: u32,
    pub height: u32,
    /// In the order of the model ([`CameraModel`]).
    pub params: Vec<f64>,
}

impl Camera {
    /// The pixel of a point in the camera frame by the equations of the model (crate
    /// document), or `None` when the point is not in front of the camera (`Z ≤ 0`) or the
    /// parameter list has the wrong length.
    pub fn project(&self, x: [f64; 3]) -> Option<[f64; 2]> {
        if x[2] <= 0.0 || self.params.len() != self.model.param_count() {
            return None;
        }
        let p = &self.params;
        let (u, v) = (x[0] / x[2], x[1] / x[2]);
        let r2 = u * u + v * v;
        let (ud, vd) = match self.model {
            CameraModel::Pinhole => (u, v),
            CameraModel::OpencvFisheye => {
                let r = r2.sqrt();
                if r == 0.0 {
                    (u, v)
                } else {
                    let t = r.atan();
                    let t2 = t * t;
                    let td = t * (1.0 + t2 * (p[4] + t2 * (p[5] + t2 * (p[6] + t2 * p[7]))));
                    (u * td / r, v * td / r)
                }
            }
            CameraModel::Opencv | CameraModel::FullOpencv => {
                let radial = if self.model == CameraModel::Opencv {
                    1.0 + r2 * (p[4] + r2 * p[5])
                } else {
                    (1.0 + r2 * (p[4] + r2 * (p[5] + r2 * p[8])))
                        / (1.0 + r2 * (p[9] + r2 * (p[10] + r2 * p[11])))
                };
                let (p1, p2) = (p[6], p[7]);
                (
                    u * radial + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u),
                    v * radial + 2.0 * p2 * u * v + p1 * (r2 + 2.0 * v * v),
                )
            }
        };
        Some([p[0] * ud + p[2], p[1] * vd + p[3]])
    }
}

/// An observation of an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point2D {
    /// The pixel position, the centre of the first pixel at (0.5, 0.5).
    pub xy: [f64; 2],
    /// The 3D point it observes, if any (written as `-1` when none).
    pub point3d: Option<u64>,
}

/// An image with its pose.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub id: u32,
    /// The unit quaternion `(w, x, y, z)` of `R`, world to camera.
    pub qvec: [f64; 4],
    /// `t` of `x_cam = R · x_world + t`.
    pub tvec: [f64; 3],
    pub camera_id: u32,
    /// The image path relative to the image root, with `/`.
    pub name: String,
    pub points: Vec<Point2D>,
}

/// A track entry: an image and the index of its observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TrackElement {
    pub image_id: u32,
    pub point2d_idx: u32,
}

/// A 3D point.
#[derive(Clone, Debug, PartialEq)]
pub struct Point3D {
    pub id: u64,
    pub xyz: [f64; 3],
    pub rgb: [u8; 3],
    /// The reprojection error in pixels (COLMAP writes `-1` when it is not known).
    pub error: f64,
    pub track: Vec<TrackElement>,
}

/// A sparse model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reconstruction {
    pub cameras: Vec<Camera>,
    pub images: Vec<Image>,
    pub points3d: Vec<Point3D>,
}

/// The three files of a text model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextModel {
    /// `cameras.txt`.
    pub cameras: String,
    /// `images.txt`.
    pub images: String,
    /// `points3D.txt`.
    pub points3d: String,
}

/// The file names of a text model.
pub const CAMERAS_TXT: &str = "cameras.txt";
pub const IMAGES_TXT: &str = "images.txt";
pub const POINTS3D_TXT: &str = "points3D.txt";

/// A model that the writer refuses, with the reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteError(pub String);

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the COLMAP model cannot be written: {}", self.0)
    }
}

impl std::error::Error for WriteError {}

fn refuse<T>(msg: String) -> Result<T, WriteError> {
    Err(WriteError(msg))
}

/// The largest distance of a quaternion from unit length that the writer accepts.
const UNIT_TOLERANCE: f64 = 1e-9;

fn finite(values: &[f64], what: impl Fn() -> String) -> Result<(), WriteError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        refuse(format!("{} has a value that is not finite", what()))
    }
}

/// Whether the text line can hold an image name: not empty, relative, with `/` only, and with
/// no white space or control character (the name is one field of the line).
pub fn name_ok(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name.chars().any(|c| c.is_whitespace() || c.is_control())
}

/// Checks a model (crate document, "Checks").
pub fn check(model: &Reconstruction) -> Result<(), WriteError> {
    let mut cameras = BTreeSet::new();
    for c in &model.cameras {
        if c.id == u32::MAX || !cameras.insert(c.id) {
            return refuse(format!("camera id {} is twice or the invalid id", c.id));
        }
        if c.params.len() != c.model.param_count() {
            return refuse(format!(
                "camera {} of model {} has {} parameters, not {}",
                c.id,
                c.model.name(),
                c.params.len(),
                c.model.param_count()
            ));
        }
        finite(&c.params, || format!("camera {}", c.id))?;
        if c.width == 0 || c.height == 0 {
            return refuse(format!("camera {} has no size", c.id));
        }
    }
    let mut images: BTreeMap<u32, &Image> = BTreeMap::new();
    for i in &model.images {
        if i.id == u32::MAX || images.insert(i.id, i).is_some() {
            return refuse(format!("image id {} is twice or the invalid id", i.id));
        }
        if !cameras.contains(&i.camera_id) {
            return refuse(format!("image {} names the unknown camera {}", i.id, i.camera_id));
        }
        if !name_ok(&i.name) {
            return refuse(format!(
                "image {}: the name {:?} is not one relative field of the line",
                i.id, i.name
            ));
        }
        finite(&i.qvec, || format!("image {}", i.id))?;
        finite(&i.tvec, || format!("image {}", i.id))?;
        let norm = i.qvec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if (norm - 1.0).abs() > UNIT_TOLERANCE {
            return refuse(format!("image {}: the quaternion has length {norm}, not 1", i.id));
        }
        if u32::try_from(i.points.len()).is_err() {
            return refuse(format!("image {} has more observations than a u32 index", i.id));
        }
        for p in &i.points {
            finite(&p.xy, || format!("an observation of image {}", i.id))?;
        }
    }
    let mut points: BTreeMap<u64, &Point3D> = BTreeMap::new();
    for p in &model.points3d {
        if p.id == u64::MAX || points.insert(p.id, p).is_some() {
            return refuse(format!("point id {} is twice or the invalid id", p.id));
        }
        finite(&p.xyz, || format!("point {}", p.id))?;
        if !p.error.is_finite() {
            return refuse(format!("point {}: the error is not finite", p.id));
        }
        let mut seen = BTreeSet::new();
        for t in &p.track {
            if !seen.insert(*t) {
                return refuse(format!("point {}: the track entry {t:?} is twice", p.id));
            }
            let back = images
                .get(&t.image_id)
                .and_then(|i| i.points.get(t.point2d_idx as usize))
                .and_then(|o| o.point3d);
            if back != Some(p.id) {
                return refuse(format!(
                    "point {}: the track entry (image {}, observation {}) is not an observation of this point",
                    p.id, t.image_id, t.point2d_idx
                ));
            }
        }
    }
    for i in &model.images {
        for (k, o) in i.points.iter().enumerate() {
            let Some(id) = o.point3d else { continue };
            let element = TrackElement { image_id: i.id, point2d_idx: k as u32 };
            if !points.get(&id).is_some_and(|p| p.track.contains(&element)) {
                return refuse(format!(
                    "image {}: observation {k} names point {id}, whose track does not name it",
                    i.id
                ));
            }
        }
    }
    Ok(())
}

/// `{}` of an `f64`: the shortest decimal form that reads back to the same value.
fn num(out: &mut String, v: f64) {
    let _ = write!(out, "{v}");
}

/// Writes the text model, after [`check`].
pub fn write_text(model: &Reconstruction) -> Result<TextModel, WriteError> {
    check(model)?;
    let mut cameras: Vec<&Camera> = model.cameras.iter().collect();
    cameras.sort_by_key(|c| c.id);
    let mut images: Vec<&Image> = model.images.iter().collect();
    images.sort_by_key(|i| i.id);
    let mut points: Vec<&Point3D> = model.points3d.iter().collect();
    points.sort_by_key(|p| p.id);

    let mut c = String::from("# Camera list with one line of data per camera:\n");
    c.push_str("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n");
    let _ = writeln!(c, "# Number of cameras: {}", cameras.len());
    for cam in cameras {
        let _ = write!(c, "{} {} {} {}", cam.id, cam.model.name(), cam.width, cam.height);
        for v in &cam.params {
            c.push(' ');
            num(&mut c, *v);
        }
        c.push('\n');
    }

    let observations: usize = images.iter().map(|i| i.points.len()).sum();
    let mut im = String::from("# Image list with two lines of data per image:\n");
    im.push_str("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n");
    im.push_str("#   POINTS2D[] as (X, Y, POINT3D_ID)\n");
    let _ = writeln!(im, "# Number of images: {}, observations: {observations}", images.len());
    for i in images {
        let _ = write!(im, "{}", i.id);
        for v in i.qvec.iter().chain(&i.tvec) {
            im.push(' ');
            num(&mut im, *v);
        }
        let _ = writeln!(im, " {} {}", i.camera_id, i.name);
        let mut first = true;
        for o in &i.points {
            if !first {
                im.push(' ');
            }
            first = false;
            num(&mut im, o.xy[0]);
            im.push(' ');
            num(&mut im, o.xy[1]);
            match o.point3d {
                Some(id) => {
                    let _ = write!(im, " {id}");
                }
                None => im.push_str(" -1"),
            }
        }
        im.push('\n');
    }

    let entries: usize = points.iter().map(|p| p.track.len()).sum();
    let mut pt = String::from("# 3D point list with one line of data per point:\n");
    pt.push_str("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n");
    let _ = writeln!(pt, "# Number of points: {}, track entries: {entries}", points.len());
    for p in points {
        let _ = write!(pt, "{}", p.id);
        for v in &p.xyz {
            pt.push(' ');
            num(&mut pt, *v);
        }
        let _ = write!(pt, " {} {} {} ", p.rgb[0], p.rgb[1], p.rgb[2]);
        num(&mut pt, p.error);
        for t in &p.track {
            let _ = write!(pt, " {} {}", t.image_id, t.point2d_idx);
        }
        pt.push('\n');
    }
    Ok(TextModel { cameras: c, images: im, points3d: pt })
}

/// A text model that the reader refuses, with the file, the line, and the reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadError(pub String);

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the COLMAP text model cannot be read: {}", self.0)
    }
}

impl std::error::Error for ReadError {}

/// The limits of [`read_text`]: hostile input is expected, so counts are never trusted.
#[derive(Clone, Copy, Debug)]
pub struct ReadLimits {
    /// The most bytes of one file.
    pub bytes: usize,
    /// The most cameras, images, or points.
    pub records: usize,
}

impl Default for ReadLimits {
    fn default() -> Self {
        ReadLimits { bytes: 1 << 30, records: 1 << 24 }
    }
}

fn data_lines<'a>(
    file: &'static str,
    text: &'a str,
    limits: &ReadLimits,
) -> Result<Vec<(usize, &'a str)>, ReadError> {
    if text.len() > limits.bytes {
        return Err(ReadError(format!("{file} is larger than {} bytes", limits.bytes)));
    }
    // The second line of an image can be empty, so empty lines are data in images.txt.
    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .map(|(n, l)| (n + 1, l.trim_end_matches('\r')))
        .filter(|(_, l)| !l.starts_with('#') && (file == IMAGES_TXT || !l.trim().is_empty()))
        .collect();
    if lines.len() > 2 * limits.records {
        return Err(ReadError(format!("{file} has more than {} records", limits.records)));
    }
    Ok(lines)
}

fn field<T: std::str::FromStr>(
    file: &str,
    line: usize,
    what: &str,
    value: Option<&str>,
) -> Result<T, ReadError> {
    value
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| ReadError(format!("{file} line {line}: {what} is missing or not a number")))
}

/// Reads a text model (the three files) strictly: every record complete, no unknown model, the
/// checks of [`check`] on the result. It reads no rig or frame file.
pub fn read_text(
    cameras: &str,
    images: &str,
    points3d: &str,
    limits: &ReadLimits,
) -> Result<Reconstruction, ReadError> {
    let mut model = Reconstruction::default();
    for (n, line) in data_lines(CAMERAS_TXT, cameras, limits)? {
        let mut f = line.split_ascii_whitespace();
        let id = field(CAMERAS_TXT, n, "CAMERA_ID", f.next())?;
        let camera_model = match f.next().and_then(CameraModel::from_name) {
            Some(m) => m,
            None => {
                return Err(ReadError(format!("{CAMERAS_TXT} line {n}: the model is missing or not read")));
            }
        };
        let width = field(CAMERAS_TXT, n, "WIDTH", f.next())?;
        let height = field(CAMERAS_TXT, n, "HEIGHT", f.next())?;
        let params =
            f.map(|v| field(CAMERAS_TXT, n, "a parameter", Some(v))).collect::<Result<Vec<f64>, _>>()?;
        model.cameras.push(Camera { id, model: camera_model, width, height, params });
    }
    let lines = data_lines(IMAGES_TXT, images, limits)?;
    let mut it = lines.into_iter();
    while let Some((n, line)) = it.next() {
        if line.trim().is_empty() {
            continue;
        }
        let mut f = line.split_ascii_whitespace();
        let id = field(IMAGES_TXT, n, "IMAGE_ID", f.next())?;
        let mut v = [0.0; 7];
        for (k, slot) in v.iter_mut().enumerate() {
            *slot = field(IMAGES_TXT, n, ["QW", "QX", "QY", "QZ", "TX", "TY", "TZ"][k], f.next())?;
        }
        let camera_id = field(IMAGES_TXT, n, "CAMERA_ID", f.next())?;
        let name = f.next().ok_or_else(|| ReadError(format!("{IMAGES_TXT} line {n}: no NAME")))?.to_string();
        if f.next().is_some() {
            return Err(ReadError(format!("{IMAGES_TXT} line {n}: more fields after NAME")));
        }
        let (m, obs) =
            it.next().ok_or_else(|| ReadError(format!("{IMAGES_TXT} line {n}: no observation line")))?;
        let values: Vec<&str> = obs.split_ascii_whitespace().collect();
        if values.len() % 3 != 0 {
            return Err(ReadError(format!("{IMAGES_TXT} line {m}: observations are not (X, Y, POINT3D_ID)")));
        }
        let mut points = Vec::with_capacity(values.len() / 3);
        for o in values.as_chunks::<3>().0 {
            let x = field(IMAGES_TXT, m, "X", Some(o[0]))?;
            let y = field(IMAGES_TXT, m, "Y", Some(o[1]))?;
            let point3d =
                if o[2] == "-1" { None } else { Some(field(IMAGES_TXT, m, "POINT3D_ID", Some(o[2]))?) };
            points.push(Point2D { xy: [x, y], point3d });
        }
        model.images.push(Image {
            id,
            qvec: [v[0], v[1], v[2], v[3]],
            tvec: [v[4], v[5], v[6]],
            camera_id,
            name,
            points,
        });
    }
    for (n, line) in data_lines(POINTS3D_TXT, points3d, limits)? {
        let mut f = line.split_ascii_whitespace();
        let id = field(POINTS3D_TXT, n, "POINT3D_ID", f.next())?;
        let mut xyz = [0.0; 3];
        for (k, slot) in xyz.iter_mut().enumerate() {
            *slot = field(POINTS3D_TXT, n, ["X", "Y", "Z"][k], f.next())?;
        }
        let mut rgb = [0u8; 3];
        for (k, slot) in rgb.iter_mut().enumerate() {
            *slot = field(POINTS3D_TXT, n, ["R", "G", "B"][k], f.next())?;
        }
        let error = field(POINTS3D_TXT, n, "ERROR", f.next())?;
        let rest: Vec<&str> = f.collect();
        if rest.len() % 2 != 0 {
            return Err(ReadError(format!(
                "{POINTS3D_TXT} line {n}: the track is not (IMAGE_ID, POINT2D_IDX)"
            )));
        }
        let track = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|t| {
                Ok(TrackElement {
                    image_id: field(POINTS3D_TXT, n, "IMAGE_ID", Some(t[0]))?,
                    point2d_idx: field(POINTS3D_TXT, n, "POINT2D_IDX", Some(t[1]))?,
                })
            })
            .collect::<Result<Vec<_>, ReadError>>()?;
        model.points3d.push(Point3D { id, xyz, rgb, error, track });
    }
    check(&model).map_err(|e| ReadError(e.0))?;
    Ok(model)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn model() -> Reconstruction {
        Reconstruction {
            cameras: vec![Camera {
                id: 1,
                model: CameraModel::Opencv,
                width: 40,
                height: 30,
                params: vec![50.0, 49.5, 20.25, 15.0, -0.1, 0.01, 0.001, -0.002],
            }],
            images: vec![
                Image {
                    id: 2,
                    qvec: [1.0, 0.0, 0.0, 0.0],
                    tvec: [0.5, -1.0, 2.0],
                    camera_id: 1,
                    name: "a/IMG_1.jpg".into(),
                    points: vec![
                        Point2D { xy: [10.5, 3.25], point3d: Some(7) },
                        Point2D { xy: [1.0, 2.0], point3d: None },
                    ],
                },
                Image {
                    id: 1,
                    qvec: [0.0, 1.0, 0.0, 0.0],
                    tvec: [0.0, 0.0, 0.0],
                    camera_id: 1,
                    name: "b/IMG_1.jpg".into(),
                    points: vec![],
                },
            ],
            points3d: vec![Point3D {
                id: 7,
                xyz: [0.1, 0.2, 3.0],
                rgb: [255, 0, 9],
                error: 0.5,
                track: vec![TrackElement { image_id: 2, point2d_idx: 0 }],
            }],
        }
    }

    /// The expected lines are written by hand from the format page (crate document).
    #[test]
    fn text_model_lines_follow_the_format_page() -> Result<(), WriteError> {
        let t = write_text(&model())?;
        let data =
            |s: &str| s.lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(data(&t.cameras), ["1 OPENCV 40 30 50 49.5 20.25 15 -0.1 0.01 0.001 -0.002"]);
        assert_eq!(
            data(&t.images),
            ["1 0 1 0 0 0 0 0 1 b/IMG_1.jpg", "", "2 1 0 0 0 0.5 -1 2 1 a/IMG_1.jpg", "10.5 3.25 7 1 2 -1"]
        );
        assert_eq!(data(&t.points3d), ["7 0.1 0.2 3 255 0 9 0.5 2 0"]);
        Ok(())
    }

    #[test]
    fn a_reference_that_does_not_go_both_ways_is_refused() {
        let mut m = model();
        m.images[0].points[1].point3d = Some(7);
        assert!(write_text(&m).is_err(), "an observation that the track does not name");
        let mut m = model();
        m.points3d[0].track.push(TrackElement { image_id: 2, point2d_idx: 1 });
        assert!(write_text(&m).is_err(), "a track entry on an observation of no point");
        let mut m = model();
        m.images[1].name = "IMG 1.jpg".into();
        assert!(write_text(&m).is_err(), "a name with a space");
        let mut m = model();
        m.cameras[0].params.pop();
        assert!(write_text(&m).is_err(), "a parameter list of the wrong length");
    }
}
