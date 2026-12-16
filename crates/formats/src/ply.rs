//! The point file writers of the point export (plans/fv/formats.md §7.2 rows "Point cloud" and
//! §7.5 row "PLY"; MVP-C11): PLY, binary little-endian or ASCII, and plain text.
//!
//! The PLY layout is the one of formats §7.2 (FX-067), one element:
//!
//! ```text
//! ply
//! format binary_little_endian 1.0        (or: format ascii 1.0)
//! comment ParallaxCraft point export
//! element vertex <count>
//! property double x                      (float when the precision rule allows it)
//! property double y
//! property double z
//! property float nx                      (normal)
//! property float ny
//! property float nz
//! property uchar red                     (colour)
//! property uchar green
//! property uchar blue
//! property uchar confidence              (confidence, last)
//! end_header
//! ```
//!
//! The attributes are a setting, each on or off ([`PointAttributes`]); a file holds the same
//! attributes for every point. A binary record is three little-endian `f64`, three `f32`, three
//! colour bytes (sRGB as stored, no conversion) and the support count, each when written.
//!
//! The text form ([`PointEncoding::Text`]) has no header: one point a line, the values in the
//! order of the PLY properties, separated by one space. ASCII PLY and text write each `f64` in
//! the shortest decimal form that gives the same `f64` back, and each `f32` normal the same way
//! (the precision rule of formats §7.2: "ASCII always double, with enough digits to give the
//! double value back"). Binary positions are `float` only when [`PositionType::choose`] allows it:
//! the worst-case error of `f32` over the whole range of the file is at most one tenth of the
//! stated point spacing in file units; with no stated spacing they are `double`. No `class` (M10). The one header
//! comment is fixed text, so the bytes never depend on the run (D24).

use serde::{Deserialize, Serialize};

use crate::{ExportTransform, FormatError};

/// How the points are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointEncoding {
    /// PLY, binary little-endian.
    PlyBinary,
    /// PLY, ASCII.
    PlyAscii,
    /// Plain text, one point a line, no header.
    Text,
}

/// The type of the positions in a binary PLY file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionType {
    Float,
    Double,
}

impl PositionType {
    /// The name in the PLY header and in the side file.
    pub fn name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Double => "double",
        }
    }

    /// The bytes of one coordinate in a binary record.
    pub fn bytes(self) -> usize {
        match self {
            Self::Float => 4,
            Self::Double => 8,
        }
    }

    /// The precision rule of formats §7.2 "Point cloud": `float` only for a binary PLY whose
    /// product states a point `spacing` (internal units) and when the worst-case position error of
    /// `f32` (√3 times half the spacing of adjacent `f32` values at the largest absolute
    /// coordinate that `bounds` (the box of the points, internal frame) gives after `transform`)
    /// is at most one tenth of the spacing in file units (`spacing · scale`). A bound over the
    /// whole range, never the error measured at one point. Else `double`.
    pub fn choose(
        encoding: PointEncoding,
        spacing: Option<f64>,
        bounds: [[f64; 3]; 2],
        transform: &ExportTransform,
    ) -> Self {
        let Some(spacing) = spacing.filter(|s| s.is_finite() && *s > 0.0) else { return Self::Double };
        if encoding != PointEncoding::PlyBinary || transform.validate().is_err() {
            return Self::Double;
        }
        let mut largest = 0.0f64;
        for corner in 0..8 {
            let x = std::array::from_fn(|a| bounds[(corner >> a) & 1][a]);
            for v in transform.position(x) {
                largest = largest.max(v.abs());
            }
        }
        if crate::surface::f32_positions_ok(largest, spacing * transform.scale) {
            Self::Float
        } else {
            Self::Double
        }
    }
}

/// The attributes after `x y z` that a file holds, in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointAttributes {
    pub normal: bool,
    pub colour: bool,
    pub confidence: bool,
}

/// The layout of one point file: the encoding and the attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointLayout {
    pub encoding: PointEncoding,
    /// The type of the positions of a binary PLY; ASCII and text are always `double`.
    pub positions: PositionType,
    pub attributes: PointAttributes,
}

/// One point as the writer takes it: the internal frame of the component, before the transform.
/// An attribute is `None` when the file does not hold it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlyPoint {
    pub position: [f64; 3],
    /// The unit normal, internal frame.
    pub normal: Option<[f32; 3]>,
    pub colour: Option<[u8; 3]>,
    /// The support count, 1 to 255.
    pub confidence: Option<u8>,
}

impl PointLayout {
    /// The layout that holds the attributes that `point` has.
    pub fn of(encoding: PointEncoding, point: &PlyPoint) -> Self {
        let attributes = PointAttributes {
            normal: point.normal.is_some(),
            colour: point.colour.is_some(),
            confidence: point.confidence.is_some(),
        };
        Self { encoding, positions: PositionType::Double, attributes }
    }

    /// The names of the values of a point, in file order (the PLY property names; the columns of
    /// a text file).
    pub fn columns(&self) -> Vec<&'static str> {
        let a = &self.attributes;
        let mut out = vec!["x", "y", "z"];
        if a.normal {
            out.extend(["nx", "ny", "nz"]);
        }
        if a.colour {
            out.extend(["red", "green", "blue"]);
        }
        if a.confidence {
            out.push("confidence");
        }
        out
    }

    /// The bytes of a binary record.
    pub fn record_bytes(&self) -> usize {
        let a = &self.attributes;
        3 * self.positions.bytes()
            + if a.normal { 12 } else { 0 }
            + if a.colour { 3 } else { 0 }
            + usize::from(a.confidence)
    }

    /// The header for `count` points; empty for text.
    pub fn header(&self, count: u64) -> Vec<u8> {
        let format = match self.encoding {
            PointEncoding::PlyBinary => "binary_little_endian",
            PointEncoding::PlyAscii => "ascii",
            PointEncoding::Text => return Vec::new(),
        };
        let mut h =
            format!("ply\nformat {format} 1.0\ncomment ParallaxCraft point export\nelement vertex {count}\n");
        for name in self.columns() {
            let ty = match name {
                "x" | "y" | "z" => {
                    if self.encoding == PointEncoding::PlyBinary {
                        self.positions.name()
                    } else {
                        "double"
                    }
                }
                "nx" | "ny" | "nz" => "float",
                _ => "uchar",
            };
            h.push_str(&format!("property {ty} {name}\n"));
        }
        h.push_str("end_header\n");
        h.into_bytes()
    }

    /// Appends one point. The transform is applied here, once, in `f64`; the normal turns by `Q`.
    /// A result that is not finite cannot be written (`Unrepresentable`). A point whose attributes
    /// are not those of the layout is refused.
    pub fn push_point(
        &self,
        out: &mut Vec<u8>,
        transform: &ExportTransform,
        point: &PlyPoint,
    ) -> Result<(), FormatError> {
        if Self::of(self.encoding, point).attributes != self.attributes {
            return Err(FormatError::Invalid("the point has not the attributes of the file".into()));
        }
        let p = transform.position(point.position);
        if !p.iter().all(|v| v.is_finite()) {
            return Err(FormatError::Unrepresentable(format!(
                "the position {:?} gives a coordinate that is not finite in the file frame",
                point.position
            )));
        }
        let normal = point.normal.map(|n| transform.normal(n.map(f64::from)).map(|v| v as f32));
        if normal.is_some_and(|n| !n.iter().all(|v| v.is_finite())) {
            return Err(FormatError::Unrepresentable("a normal is not finite in the file frame".into()));
        }
        if self.encoding == PointEncoding::PlyBinary {
            for v in p {
                match self.positions {
                    PositionType::Double => out.extend_from_slice(&v.to_le_bytes()),
                    PositionType::Float => {
                        let f = v as f32;
                        if !f.is_finite() {
                            return Err(FormatError::Unrepresentable(format!(
                                "the coordinate {v} does not fit a float position"
                            )));
                        }
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                }
            }
            for v in normal.iter().flatten() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend(point.colour.iter().flatten());
            out.extend(point.confidence);
            return Ok(());
        }
        // Text values: `Display` of `f64` and `f32` is the shortest form that reads back the same.
        let mut words: Vec<String> = p.iter().map(|v| v.to_string()).collect();
        words.extend(normal.iter().flatten().map(|v| v.to_string()));
        words.extend(point.colour.iter().flatten().map(|v| v.to_string()));
        words.extend(point.confidence.map(|v| v.to_string()));
        out.extend_from_slice(words.join(" ").as_bytes());
        out.push(b'\n');
        Ok(())
    }

    /// Checks a staged file of this layout: the header for `count` points, exactly `count`
    /// records, finite positions and normals, and every confidence (when written) accepted by
    /// `keeps`. The writer's own check of the staged set, not an independent reader.
    pub fn check(&self, bytes: &[u8], count: u64, keeps: impl Fn(u8) -> bool) -> Result<(), String> {
        let mut check = PointCheck::new(*self, count, keeps);
        check.push(bytes)?;
        check.finish()
    }

    /// The most bytes of a text record (ASCII PLY or text) that the memory of an export plans
    /// for: shortest `f64` positions of up to 25 characters and `f32` normals of up to 15, the
    /// colour bytes and the confidence, the separators. Longer values (a coordinate above
    /// 10^17) still write; only the memory plan assumes this size.
    pub fn planned_record_bytes(&self) -> usize {
        if self.encoding == PointEncoding::PlyBinary {
            return self.record_bytes();
        }
        let a = &self.attributes;
        3 * 26
            + if a.normal { 3 * 16 } else { 0 }
            + if a.colour { 3 * 4 } else { 0 }
            + if a.confidence { 4 } else { 0 }
    }
}

/// The longest text line that [`PointCheck`] holds while it waits for its end: far above any
/// record of finite values (a shortest `f64` has at most 330 characters).
const MAX_LINE: usize = 1 << 16;

/// [`PointLayout::check`] of a file that comes in parts of any size, binary or text, so the
/// whole file is never held.
#[derive(Debug)]
pub enum PointCheck<K> {
    Binary(BinaryCheck<K>),
    Text(TextCheck<K>),
}

impl<K: Fn(u8) -> bool> PointCheck<K> {
    /// The check of a file of `layout` with `count` points.
    pub fn new(layout: PointLayout, count: u64, keeps: K) -> Self {
        if layout.encoding == PointEncoding::PlyBinary {
            Self::Binary(BinaryCheck::new(layout, count, keeps))
        } else {
            Self::Text(TextCheck::new(layout, count, keeps))
        }
    }

    /// Checks the next bytes of the file.
    pub fn push(&mut self, part: &[u8]) -> Result<(), String> {
        match self {
            Self::Binary(c) => c.push(part),
            Self::Text(c) => c.push(part),
        }
    }

    /// The end of the file: it holds the header and exactly the records of `count` points.
    pub fn finish(self) -> Result<(), String> {
        match self {
            Self::Binary(c) => c.finish(),
            Self::Text(c) => c.finish(),
        }
    }
}

/// [`PointLayout::check`] of an ASCII PLY or text file that comes in parts of any size.
#[derive(Debug)]
pub struct TextCheck<K> {
    layout: PointLayout,
    count: u64,
    keeps: K,
    header: Vec<u8>,
    /// The bytes of the header matched so far.
    matched: usize,
    /// The start of a line that the parts so far cut.
    line: Vec<u8>,
    points: u64,
}

impl<K: Fn(u8) -> bool> TextCheck<K> {
    /// The check of a text file of `layout` with `count` points.
    pub fn new(layout: PointLayout, count: u64, keeps: K) -> Self {
        let header = layout.header(count);
        Self { layout, count, keeps, header, matched: 0, line: Vec::new(), points: 0 }
    }

    /// Checks the next bytes of the file.
    pub fn push(&mut self, mut part: &[u8]) -> Result<(), String> {
        if self.matched < self.header.len() {
            let n = part.len().min(self.header.len() - self.matched);
            let (head, rest) = part.split_at(n);
            if self.header.get(self.matched..self.matched + n) != Some(head) {
                return Err("the header is not the planned one".into());
            }
            self.matched += n;
            part = rest;
        }
        while let Some(end) = part.iter().position(|&b| b == b'\n') {
            let (head, rest) = part.split_at(end);
            if self.line.is_empty() {
                self.record(head)?;
            } else {
                let mut whole = std::mem::take(&mut self.line);
                whole.extend_from_slice(head);
                self.record(&whole)?;
            }
            part = rest.get(1..).unwrap_or_default();
        }
        self.line.extend_from_slice(part);
        if self.line.len() > MAX_LINE {
            return Err(format!("line {} is longer than {MAX_LINE} bytes", self.points));
        }
        Ok(())
    }

    fn record(&mut self, line: &[u8]) -> Result<(), String> {
        let i = self.points;
        if i >= self.count {
            return Err(format!("the body has more than {} lines", self.count));
        }
        let line = std::str::from_utf8(line).map_err(|_| format!("line {i} is not text"))?;
        let columns = self.layout.columns().len();
        let words: Vec<&str> = line.split(' ').collect();
        if words.len() != columns {
            return Err(format!("line {i} has {} values, not {columns}", words.len()));
        }
        let finite = |w: &[&str]| w.iter().all(|v| v.parse::<f64>().is_ok_and(f64::is_finite));
        if !finite(&words[..3]) {
            return Err(format!("point {i} has a position that is not finite"));
        }
        if self.layout.attributes.normal && !finite(&words[3..6]) {
            return Err(format!("point {i} has a normal that is not finite"));
        }
        if self.layout.attributes.confidence {
            let c = words[columns - 1].parse::<u8>().map_err(|_| format!("point {i}: confidence"))?;
            if !(self.keeps)(c) {
                return Err(confidence_bad(i, c));
            }
        }
        self.points += 1;
        Ok(())
    }

    /// The end of the file: the header and exactly `count` lines, each ended.
    pub fn finish(self) -> Result<(), String> {
        if self.matched < self.header.len() {
            return Err("the header is not the planned one".into());
        }
        if self.points != self.count || !self.line.is_empty() {
            return Err(format!(
                "the body has {} lines and {} bytes more, not {}",
                self.points,
                self.line.len(),
                self.count
            ));
        }
        Ok(())
    }
}

fn confidence_bad(point: u64, confidence: u8) -> String {
    format!("point {point} has confidence {confidence}, which the filter drops")
}

/// [`PointLayout::check`] of a binary file that comes in parts of any size, so the whole file is
/// never held.
#[derive(Debug)]
pub struct BinaryCheck<K> {
    layout: PointLayout,
    count: u64,
    keeps: K,
    header: Vec<u8>,
    /// The start of an element that the parts so far cut: the header, then a record.
    cut: Vec<u8>,
    in_body: bool,
    points: u64,
}

impl<K: Fn(u8) -> bool> BinaryCheck<K> {
    /// The check of a file of `layout` (binary) with `count` points.
    pub fn new(layout: PointLayout, count: u64, keeps: K) -> Self {
        let header = layout.header(count);
        Self { layout, count, keeps, header, cut: Vec::new(), in_body: false, points: 0 }
    }

    /// Checks the next bytes of the file.
    pub fn push(&mut self, mut part: &[u8]) -> Result<(), String> {
        let record = self.layout.record_bytes();
        // First the header, then a record that the parts before cut.
        while !self.in_body || !self.cut.is_empty() {
            let need = if self.in_body { record } else { self.header.len() };
            let (head, rest) = part.split_at(part.len().min(need - self.cut.len()));
            self.cut.extend_from_slice(head);
            part = rest;
            if self.cut.len() < need {
                return Ok(());
            }
            let whole = std::mem::take(&mut self.cut);
            if self.in_body {
                self.record(&whole)?;
            } else if whole == self.header {
                self.in_body = true;
            } else {
                return Err("the header is not the planned one".into());
            }
        }
        let records = part.chunks_exact(record);
        self.cut.extend_from_slice(records.remainder());
        for r in records {
            self.record(r)?;
        }
        Ok(())
    }

    fn record(&mut self, r: &[u8]) -> Result<(), String> {
        let i = self.points;
        let (position, rest) = r.split_at(3 * self.layout.positions.bytes());
        let finite = match self.layout.positions {
            PositionType::Double => {
                position.as_chunks::<8>().0.iter().all(|v| f64::from_le_bytes(*v).is_finite())
            }
            PositionType::Float => {
                position.as_chunks::<4>().0.iter().all(|v| f32::from_le_bytes(*v).is_finite())
            }
        };
        if !finite {
            return Err(format!("point {i} has a position that is not finite"));
        }
        if self.layout.attributes.normal
            && !rest.as_chunks::<4>().0.iter().take(3).all(|v| f32::from_le_bytes(*v).is_finite())
        {
            return Err(format!("point {i} has a normal that is not finite"));
        }
        if let Some(&c) = rest.last().filter(|_| self.layout.attributes.confidence)
            && !(self.keeps)(c)
        {
            return Err(confidence_bad(i, c));
        }
        self.points += 1;
        Ok(())
    }

    /// The end of the file: it holds the header and exactly the records of `count` points.
    pub fn finish(self) -> Result<(), String> {
        if !self.in_body {
            return Err("the header is not the planned one".into());
        }
        if self.points != self.count || !self.cut.is_empty() {
            return Err(format!(
                "the body has {} points and {} bytes more, not {} points",
                self.points,
                self.cut.len(),
                self.count
            ));
        }
        Ok(())
    }
}

/// The whole file of `points`, in the order given, with the attributes of the first point (an
/// empty file holds every attribute); a point with other attributes is refused.
pub fn encode(
    encoding: PointEncoding,
    transform: &ExportTransform,
    points: &[PlyPoint],
) -> Result<Vec<u8>, FormatError> {
    transform.validate()?;
    let layout = points.first().map_or(
        PointLayout {
            encoding,
            positions: PositionType::Double,
            attributes: PointAttributes { normal: true, colour: true, confidence: true },
        },
        |p| PointLayout::of(encoding, p),
    );
    let mut out = layout.header(points.len() as u64);
    if encoding == PointEncoding::PlyBinary {
        out.reserve(points.len() * layout.record_bytes());
    }
    for p in points {
        layout.push_point(&mut out, transform, p)?;
    }
    Ok(out)
}
