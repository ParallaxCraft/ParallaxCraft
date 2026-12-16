//! The binary model: `cameras.bin`, `images.bin`, `points3D.bin` (COLMAP "Output Format",
//! binary files; the layout was checked against the files that pycolmap 4.2.1 writes).
//!
//! Little-endian throughout. Each file starts with its record count as `u64`.
//!
//! ```text
//! cameras.bin   per camera: u32 CAMERA_ID, i32 MODEL_ID, u64 WIDTH, u64 HEIGHT, f64 PARAMS[]
//!               (the parameter count follows from the model)
//! images.bin    per image:  u32 IMAGE_ID, f64 QW QX QY QZ, f64 TX TY TZ, u32 CAMERA_ID,
//!               NAME as bytes ended by one 0 byte, u64 POINTS2D count, then per observation
//!               f64 X, f64 Y, u64 POINT3D_ID (u64::MAX when it observes no point)
//! points3D.bin  per point:  u64 POINT3D_ID, f64 X Y Z, u8 R G B, f64 ERROR, u64 TRACK length,
//!               then per entry u32 IMAGE_ID, u32 POINT2D_IDX
//! ```
//!
//! As with the text model, no `rigs.bin` and `frames.bin` are written: COLMAP reads a model
//! without them with one trivial rig per camera. The writer runs the checks of [`crate::check`],
//! so a binary model and the text model of the same [`Reconstruction`] hold the same content.
//! The reader is strict and treats its input as hostile: a count is never trusted before the
//! bytes it needs are there, names are bounded, and the result passes [`crate::check`].

use crate::{
    Camera, CameraModel, Image, Point2D, Point3D, ReadError, ReadLimits, Reconstruction, TrackElement,
    WriteError, check,
};

/// The file names of a binary model.
pub const CAMERAS_BIN: &str = "cameras.bin";
pub const IMAGES_BIN: &str = "images.bin";
pub const POINTS3D_BIN: &str = "points3D.bin";

/// The longest image name that the reader accepts, in bytes.
pub const MAX_NAME_BYTES: usize = 4096;

/// The three files of a binary model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinaryModel {
    /// `cameras.bin`.
    pub cameras: Vec<u8>,
    /// `images.bin`.
    pub images: Vec<u8>,
    /// `points3D.bin`.
    pub points3d: Vec<u8>,
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Writes the binary model, after [`check`]. Records are written in the order of their ids.
pub fn write_binary(model: &Reconstruction) -> Result<BinaryModel, WriteError> {
    check(model)?;
    let mut cameras: Vec<&Camera> = model.cameras.iter().collect();
    cameras.sort_by_key(|c| c.id);
    let mut images: Vec<&Image> = model.images.iter().collect();
    images.sort_by_key(|i| i.id);
    let mut points: Vec<&Point3D> = model.points3d.iter().collect();
    points.sort_by_key(|p| p.id);

    let mut c = Vec::new();
    put_u64(&mut c, cameras.len() as u64);
    for cam in cameras {
        put_u32(&mut c, cam.id);
        c.extend_from_slice(&cam.model.id().to_le_bytes());
        put_u64(&mut c, u64::from(cam.width));
        put_u64(&mut c, u64::from(cam.height));
        for v in &cam.params {
            put_f64(&mut c, *v);
        }
    }

    let mut im = Vec::new();
    put_u64(&mut im, images.len() as u64);
    for i in images {
        put_u32(&mut im, i.id);
        for v in i.qvec.iter().chain(&i.tvec) {
            put_f64(&mut im, *v);
        }
        put_u32(&mut im, i.camera_id);
        im.extend_from_slice(i.name.as_bytes());
        im.push(0);
        put_u64(&mut im, i.points.len() as u64);
        for o in &i.points {
            put_f64(&mut im, o.xy[0]);
            put_f64(&mut im, o.xy[1]);
            put_u64(&mut im, o.point3d.unwrap_or(u64::MAX));
        }
    }

    let mut pt = Vec::new();
    put_u64(&mut pt, points.len() as u64);
    for p in points {
        put_u64(&mut pt, p.id);
        for v in &p.xyz {
            put_f64(&mut pt, *v);
        }
        pt.extend_from_slice(&p.rgb);
        put_f64(&mut pt, p.error);
        put_u64(&mut pt, p.track.len() as u64);
        for t in &p.track {
            put_u32(&mut pt, t.image_id);
            put_u32(&mut pt, t.point2d_idx);
        }
    }
    Ok(BinaryModel { cameras: c, images: im, points3d: pt })
}

/// A bounded cursor over one file.
struct Cursor<'a> {
    file: &'static str,
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn new(file: &'static str, bytes: &'a [u8], limits: &ReadLimits) -> Result<Self, ReadError> {
        if bytes.len() > limits.bytes {
            return Err(ReadError(format!("{file} is larger than {} bytes", limits.bytes)));
        }
        Ok(Cursor { file, bytes, at: 0 })
    }

    fn err(&self, what: &str) -> ReadError {
        ReadError(format!("{} at byte {}: {what}", self.file, self.at))
    }

    fn take<const N: usize>(&mut self, what: &str) -> Result<[u8; N], ReadError> {
        let end = self.at.checked_add(N).filter(|&e| e <= self.bytes.len()).ok_or_else(|| self.err(what))?;
        let mut out = [0u8; N];
        out.copy_from_slice(&self.bytes[self.at..end]);
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self, what: &str) -> Result<u32, ReadError> {
        Ok(u32::from_le_bytes(self.take(what)?))
    }

    fn i32(&mut self, what: &str) -> Result<i32, ReadError> {
        Ok(i32::from_le_bytes(self.take(what)?))
    }

    fn u64(&mut self, what: &str) -> Result<u64, ReadError> {
        Ok(u64::from_le_bytes(self.take(what)?))
    }

    fn f64(&mut self, what: &str) -> Result<f64, ReadError> {
        Ok(f64::from_le_bytes(self.take(what)?))
    }

    /// A count of records of at least `min_bytes` each: refused when the rest of the file
    /// cannot hold that many, or past `limit`.
    fn count(&mut self, what: &str, min_bytes: usize, limit: usize) -> Result<usize, ReadError> {
        let n = self.u64(what)?;
        let rest = (self.bytes.len() - self.at) as u64;
        if n > limit as u64 || n.saturating_mul(min_bytes as u64) > rest {
            return Err(self.err(&format!("{what} {n} is past the limit or the file's length")));
        }
        Ok(n as usize)
    }

    fn name(&mut self) -> Result<String, ReadError> {
        let rest = &self.bytes[self.at..];
        let len = rest
            .iter()
            .take(MAX_NAME_BYTES + 1)
            .position(|&b| b == 0)
            .ok_or_else(|| self.err("the image name has no end within the name limit"))?;
        let name = std::str::from_utf8(&rest[..len]).map_err(|_| self.err("the image name is not UTF-8"))?;
        self.at += len + 1;
        Ok(name.to_string())
    }

    fn end(&self) -> Result<(), ReadError> {
        if self.at == self.bytes.len() { Ok(()) } else { Err(self.err("bytes after the last record")) }
    }
}

/// Reads a binary model (the three files) strictly: every record complete, no unknown model, no
/// bytes after the last record, the checks of [`check`] on the result.
pub fn read_binary(
    cameras: &[u8],
    images: &[u8],
    points3d: &[u8],
    limits: &ReadLimits,
) -> Result<Reconstruction, ReadError> {
    let mut model = Reconstruction::default();

    let mut c = Cursor::new(CAMERAS_BIN, cameras, limits)?;
    let n = c.count("the camera count", 24, limits.records)?;
    for _ in 0..n {
        let id = c.u32("CAMERA_ID")?;
        let model_id = c.i32("MODEL_ID")?;
        let camera_model = CameraModel::from_id(model_id)
            .ok_or_else(|| c.err(&format!("the model id {model_id} is not read")))?;
        let width = u32::try_from(c.u64("WIDTH")?).map_err(|_| c.err("WIDTH is past u32"))?;
        let height = u32::try_from(c.u64("HEIGHT")?).map_err(|_| c.err("HEIGHT is past u32"))?;
        let params =
            (0..camera_model.param_count()).map(|_| c.f64("a parameter")).collect::<Result<_, _>>()?;
        model.cameras.push(Camera { id, model: camera_model, width, height, params });
    }
    c.end()?;

    let mut c = Cursor::new(IMAGES_BIN, images, limits)?;
    // An image record has at least 4 + 56 + 4 + 1 + 8 bytes.
    let n = c.count("the image count", 73, limits.records)?;
    for _ in 0..n {
        let id = c.u32("IMAGE_ID")?;
        let mut v = [0.0; 7];
        for slot in &mut v {
            *slot = c.f64("the pose")?;
        }
        let camera_id = c.u32("CAMERA_ID")?;
        let name = c.name()?;
        let count = c.count("the observation count", 24, usize::MAX)?;
        let mut points = Vec::with_capacity(count);
        for _ in 0..count {
            let x = c.f64("X")?;
            let y = c.f64("Y")?;
            let p = c.u64("POINT3D_ID")?;
            points.push(Point2D { xy: [x, y], point3d: (p != u64::MAX).then_some(p) });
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
    c.end()?;

    let mut c = Cursor::new(POINTS3D_BIN, points3d, limits)?;
    // A point record has at least 8 + 24 + 3 + 8 + 8 bytes.
    let n = c.count("the point count", 51, limits.records)?;
    for _ in 0..n {
        let id = c.u64("POINT3D_ID")?;
        let mut xyz = [0.0; 3];
        for slot in &mut xyz {
            *slot = c.f64("the position")?;
        }
        let rgb = c.take::<3>("the colour")?;
        let error = c.f64("ERROR")?;
        let len = c.count("the track length", 8, usize::MAX)?;
        let mut track = Vec::with_capacity(len);
        for _ in 0..len {
            track.push(TrackElement { image_id: c.u32("IMAGE_ID")?, point2d_idx: c.u32("POINT2D_IDX")? });
        }
        model.points3d.push(Point3D { id, xyz, rgb, error, track });
    }
    c.end()?;

    check(&model).map_err(|e| ReadError(e.0))?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::model;
    use crate::{read_text, write_text};

    fn le(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    /// The expected bytes are written by hand from the layout of the module document, not by
    /// the writer: byte order, id widths, the name's end byte, and the invalid point id.
    #[test]
    fn binary_model_bytes_follow_the_format() -> Result<(), WriteError> {
        let b = write_binary(&model())?;
        let f = |v: f64| v.to_le_bytes();
        let mut cam = le(&[&1u64.to_le_bytes(), &1u32.to_le_bytes(), &4i32.to_le_bytes()]);
        cam.extend(le(&[&40u64.to_le_bytes(), &30u64.to_le_bytes()]));
        for v in [50.0, 49.5, 20.25, 15.0, -0.1, 0.01, 0.001, -0.002] {
            cam.extend(f(v));
        }
        assert_eq!(b.cameras, cam);

        let mut im = 2u64.to_le_bytes().to_vec();
        // Image 1 first (the order of ids), with no observation.
        im.extend(1u32.to_le_bytes());
        for v in [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
            im.extend(f(v));
        }
        im.extend(1u32.to_le_bytes());
        im.extend(b"b/IMG_1.jpg\0");
        im.extend(0u64.to_le_bytes());
        im.extend(2u32.to_le_bytes());
        for v in [1.0, 0.0, 0.0, 0.0, 0.5, -1.0, 2.0] {
            im.extend(f(v));
        }
        im.extend(1u32.to_le_bytes());
        im.extend(b"a/IMG_1.jpg\0");
        im.extend(2u64.to_le_bytes());
        im.extend(le(&[&f(10.5), &f(3.25), &7u64.to_le_bytes(), &f(1.0), &f(2.0), &[0xff; 8]]));
        assert_eq!(b.images, im);

        let mut pt = le(&[&1u64.to_le_bytes(), &7u64.to_le_bytes(), &f(0.1), &f(0.2), &f(3.0)]);
        pt.extend([255, 0, 9]);
        pt.extend(le(&[&f(0.5), &1u64.to_le_bytes(), &2u32.to_le_bytes(), &0u32.to_le_bytes()]));
        assert_eq!(b.points3d, pt);
        Ok(())
    }

    /// The binary and the text model of one reconstruction read back to the same content.
    #[test]
    fn binary_and_text_hold_the_same_content() -> Result<(), Box<dyn std::error::Error>> {
        let m = model();
        let b = write_binary(&m)?;
        let t = write_text(&m)?;
        let limits = ReadLimits::default();
        let from_binary = read_binary(&b.cameras, &b.images, &b.points3d, &limits)?;
        let from_text = read_text(&t.cameras, &t.images, &t.points3d, &limits)?;
        assert_eq!(from_binary, from_text);
        let mut sorted = m.clone();
        sorted.images.sort_by_key(|i| i.id);
        assert_eq!(from_binary, sorted);
        Ok(())
    }

    #[test]
    fn hostile_binary_input_is_refused() -> Result<(), WriteError> {
        let b = write_binary(&model())?;
        let limits = ReadLimits::default();
        let read = |c: &[u8], i: &[u8], p: &[u8]| read_binary(c, i, p, &limits);
        // A count past the bytes, a cut record, a byte after the end, an unknown model id.
        let mut huge = b.images.clone();
        huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read(&b.cameras, &huge, &b.points3d).is_err());
        assert!(read(&b.cameras, &b.images[..b.images.len() - 1], &b.points3d).is_err());
        let mut longer = b.points3d.clone();
        longer.push(0);
        assert!(read(&b.cameras, &b.images, &longer).is_err());
        let mut model_id = b.cameras.clone();
        model_id[12..16].copy_from_slice(&99i32.to_le_bytes());
        assert!(read(&model_id, &b.images, &b.points3d).is_err());
        // A name with no end byte.
        let mut open = b.images.clone();
        let name_end = 8 + 4 + 56 + 4 + "b/IMG_1.jpg".len();
        open[name_end] = b'x';
        assert!(read(&b.cameras, &open, &b.points3d).is_err());
        Ok(())
    }
}
