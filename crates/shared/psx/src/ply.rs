//! A binary little-endian PLY reader (the payload form of the surface and the tie points):
//! the header's elements and properties, and each property's values read as `f64` columns
//! (a list property as its flat values and per-row lengths). From the PLY format description
//! (Turk, 1994); ASCII and big-endian files are refused.

use crate::{Error, Limits, Result};

/// A scalar type of a property.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(s: &str) -> Option<Scalar> {
        Some(match s {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }

    fn read(self, b: &[u8]) -> f64 {
        let a = |n: usize| -> [u8; 8] {
            let mut x = [0u8; 8];
            x[..n].copy_from_slice(&b[..n]);
            x
        };
        match self {
            Scalar::I8 => f64::from(b[0] as i8),
            Scalar::U8 => f64::from(b[0]),
            Scalar::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
            Scalar::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
            Scalar::I32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Scalar::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Scalar::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Scalar::F64 => f64::from_le_bytes(a(8)),
        }
    }
}

/// A property of an element: a scalar, or a list with its count type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Property {
    pub name: String,
    pub scalar: Scalar,
    pub list_count: Option<Scalar>,
}

/// An element of the header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Element {
    pub name: String,
    pub count: u64,
    pub properties: Vec<Property>,
}

/// The values of one element: a column per property; a list property's values flat, with the
/// length of each row in `lengths`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Column {
    pub values: Vec<f64>,
    pub lengths: Vec<u32>,
}

/// A decoded file: each element with its columns, in header order.
#[derive(Debug, Clone, PartialEq)]
pub struct Ply {
    pub elements: Vec<(Element, Vec<Column>)>,
}

impl Ply {
    /// The element `name`.
    pub fn element(&self, name: &str) -> Option<&(Element, Vec<Column>)> {
        self.elements.iter().find(|(e, _)| e.name == name)
    }

    /// The column of property `prop` of element `el`.
    pub fn column(&self, el: &str, prop: &str) -> Option<&Column> {
        let (e, cols) = self.element(el)?;
        let i = e.properties.iter().position(|p| p.name == prop)?;
        cols.get(i)
    }
}

/// Parses a binary little-endian PLY file of at most `limits.max_elements` rows per element.
pub fn parse(path: &str, bytes: &[u8], limits: &Limits) -> Result<Ply> {
    let end = bytes
        .windows(11)
        .take(64 << 10)
        .position(|w| w == b"end_header\n")
        .ok_or_else(|| Error::format(path, "PLY: no end_header"))?;
    let header =
        std::str::from_utf8(&bytes[..end]).map_err(|_| Error::format(path, "PLY: header not text"))?;
    let mut lines = header.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err(Error::format(path, "PLY: no magic"));
    }
    let mut elements: Vec<Element> = Vec::new();
    let mut format_ok = false;
    for line in lines {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["format", "binary_little_endian", "1.0"] => format_ok = true,
            ["format", ..] => return Err(Error::format(path, format!("PLY: unsupported {line}"))),
            ["comment", ..] | ["obj_info", ..] | [] => {}
            ["element", name, count] => {
                let count: u64 = count.parse().map_err(|_| Error::format(path, "PLY: element count"))?;
                if count > limits.max_elements {
                    return Err(Error::limit(path, format!("{count} {name}")));
                }
                elements.push(Element { name: (*name).into(), count, properties: vec![] });
            }
            ["property", "list", c, s, name] => {
                let (Some(c), Some(s)) = (Scalar::parse(c), Scalar::parse(s)) else {
                    return Err(Error::format(path, format!("PLY: type in {line}")));
                };
                let e = elements.last_mut().ok_or_else(|| Error::format(path, "PLY: property first"))?;
                e.properties.push(Property { name: (*name).into(), scalar: s, list_count: Some(c) });
            }
            ["property", s, name] => {
                let s =
                    Scalar::parse(s).ok_or_else(|| Error::format(path, format!("PLY: type in {line}")))?;
                let e = elements.last_mut().ok_or_else(|| Error::format(path, "PLY: property first"))?;
                e.properties.push(Property { name: (*name).into(), scalar: s, list_count: None });
            }
            _ => return Err(Error::format(path, format!("PLY: header line {line}"))),
        }
    }
    if !format_ok {
        return Err(Error::format(path, "PLY: no binary little-endian format line"));
    }
    let mut at = end + 11;
    let mut out = Vec::new();
    for e in elements {
        let mut cols: Vec<Column> = e
            .properties
            .iter()
            .map(|p| Column {
                values: Vec::with_capacity(if p.list_count.is_none() { e.count as usize } else { 0 }),
                lengths: vec![],
            })
            .collect();
        for _ in 0..e.count {
            for (p, col) in e.properties.iter().zip(&mut cols) {
                let short = || Error::format(path, format!("PLY: {} ends early", e.name));
                match p.list_count {
                    None => {
                        let b = bytes.get(at..at + p.scalar.size()).ok_or_else(short)?;
                        col.values.push(p.scalar.read(b));
                        at += p.scalar.size();
                    }
                    Some(c) => {
                        let b = bytes.get(at..at + c.size()).ok_or_else(short)?;
                        let n = c.read(b);
                        at += c.size();
                        if !(0.0..=1024.0).contains(&n) {
                            return Err(Error::format(path, format!("PLY: list of {n}")));
                        }
                        let n = n as usize;
                        for _ in 0..n {
                            let b = bytes.get(at..at + p.scalar.size()).ok_or_else(short)?;
                            col.values.push(p.scalar.read(b));
                            at += p.scalar.size();
                        }
                        col.lengths.push(n as u32);
                    }
                }
            }
        }
        out.push((e, cols));
    }
    if at != bytes.len() {
        return Err(Error::format(path, format!("PLY: {} bytes after the last element", bytes.len() - at)));
    }
    Ok(Ply { elements: out })
}
