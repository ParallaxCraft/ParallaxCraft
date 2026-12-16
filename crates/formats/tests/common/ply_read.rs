//! A second PLY reader for the tests, written from the format's specification alone (header,
//! `ascii` and `binary_little_endian`/`binary_big_endian` bodies, scalar and list properties).
//! It shares no code with the writers in `src/`; third-party readers run only outside the
//! repository (oracle rule).

use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Property {
    Num(f64),
    List(Vec<f64>),
}

pub type Element = HashMap<String, Property>;

pub struct Ply {
    pub payload: HashMap<String, Vec<Element>>,
}

#[derive(Clone, Copy)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

fn scalar(name: &str) -> Scalar {
    let s = match name {
        "char" | "int8" => Some(Scalar::I8),
        "uchar" | "uint8" => Some(Scalar::U8),
        "short" | "int16" => Some(Scalar::I16),
        "ushort" | "uint16" => Some(Scalar::U16),
        "int" | "int32" => Some(Scalar::I32),
        "uint" | "uint32" => Some(Scalar::U32),
        "float" | "float32" => Some(Scalar::F32),
        "double" | "float64" => Some(Scalar::F64),
        _ => None,
    };
    s.expect("PLY: a known property type")
}

type Header = Vec<(String, usize, Vec<(String, Kind)>)>;

enum Kind {
    One(Scalar),
    List(Scalar, Scalar),
}

pub fn num(p: &Property) -> f64 {
    match p {
        Property::Num(v) => Some(*v),
        Property::List(_) => None,
    }
    .expect("a number, not a list")
}

pub fn read(bytes: &[u8]) -> Ply {
    let end = bytes.windows(11).position(|w| w == b"end_header\n").expect("PLY: end_header") + 11;
    let header = std::str::from_utf8(&bytes[..end]).expect("PLY: text header");
    let mut lines = header.lines();
    assert_eq!(lines.next(), Some("ply"), "PLY: magic");
    let mut format = "";
    let mut elements: Header = Vec::new();
    for line in lines {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.first().copied() {
            Some("format") => {
                assert_eq!(w[2], "1.0", "PLY: version");
                format = match w[1] {
                    "ascii" => "ascii",
                    "binary_little_endian" => "le",
                    "binary_big_endian" => "be",
                    _ => "",
                };
                assert!(!format.is_empty(), "PLY: format {}", w[1]);
            }
            Some("element") => elements.push((w[1].to_string(), w[2].parse().expect("count"), Vec::new())),
            Some("property") => {
                let kind = if w[1] == "list" {
                    (w[4].to_string(), Kind::List(scalar(w[2]), scalar(w[3])))
                } else {
                    (w[2].to_string(), Kind::One(scalar(w[1])))
                };
                elements.last_mut().expect("PLY: property before element").2.push(kind);
            }
            other => assert!(
                matches!(other, Some("comment" | "obj_info" | "end_header") | None),
                "PLY: header keyword {other:?}"
            ),
        }
    }
    let body = &bytes[end..];
    let mut payload = HashMap::new();
    if format == "ascii" {
        let text = std::str::from_utf8(body).expect("PLY: ascii body");
        // A value has its declared type: an ASCII `float` is read as f32, as in a binary file.
        let mut words = text.split_whitespace();
        let mut word = |s: Scalar| -> f64 {
            let w = words.next().expect("PLY: a value");
            match s {
                Scalar::F32 => f64::from(w.parse::<f32>().expect("PLY: a float")),
                _ => w.parse::<f64>().expect("PLY: a number"),
            }
        };
        for (name, count, props) in &elements {
            let rows = (0..*count)
                .map(|_| {
                    props
                        .iter()
                        .map(|(p, k)| {
                            let v = match k {
                                Kind::One(s) => Property::Num(word(*s)),
                                Kind::List(c, s) => {
                                    let n = word(*c) as usize;
                                    Property::List((0..n).map(|_| word(*s)).collect())
                                }
                            };
                            (p.clone(), v)
                        })
                        .collect()
                })
                .collect();
            payload.insert(name.clone(), rows);
        }
        assert!(words.next().is_none(), "PLY: values after the last element");
    } else {
        let big = format == "be";
        let mut at = 0usize;
        let mut take = |s: Scalar| -> f64 {
            let n = match s {
                Scalar::I8 | Scalar::U8 => 1,
                Scalar::I16 | Scalar::U16 => 2,
                Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
                Scalar::F64 => 8,
            };
            let mut b = [0u8; 8];
            b[..n].copy_from_slice(&body[at..at + n]);
            if big {
                b[..n].reverse();
            }
            at += n;
            match s {
                Scalar::I8 => f64::from(b[0] as i8),
                Scalar::U8 => f64::from(b[0]),
                Scalar::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
                Scalar::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
                Scalar::I32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                Scalar::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                Scalar::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                Scalar::F64 => f64::from_le_bytes(b),
            }
        };
        for (name, count, props) in &elements {
            let mut rows = Vec::with_capacity(*count);
            for _ in 0..*count {
                let mut e = Element::new();
                for (p, k) in props {
                    let v = match k {
                        Kind::One(s) => Property::Num(take(*s)),
                        Kind::List(c, s) => {
                            let n = take(*c) as usize;
                            Property::List((0..n).map(|_| take(*s)).collect())
                        }
                    };
                    e.insert(p.clone(), v);
                }
                rows.push(e);
            }
            payload.insert(name.clone(), rows);
        }
        assert_eq!(at, body.len(), "PLY: bytes after the last element");
    }
    Ply { payload }
}
