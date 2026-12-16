//! A minimal Exif block (CIPA DC-008, TIFF 6.0 little-endian) with true focal tags, so that the
//! ingest of MVP-C1 finds the start focal length of a generated scene (`pxc-qz7`, open point
//! "Synth image format and Exif"). Tags: Make, Model, FocalLength, FocalPlaneXResolution,
//! FocalPlaneYResolution, FocalPlaneResolutionUnit (3 = centimetre), FocalLengthIn35mmFilm.
//!
//! The sensor has a pixel pitch of [`PIXEL_PITCH_MM`], so `FocalLength = f_px · pitch` and the
//! focal-plane resolution is `10 / pitch` pixels per centimetre: rule (1) of
//! plans/fv/sparse.md §5.1 ("Start values") gives `f_px` back exactly. The 35 mm value is on the
//! image diagonal and rounded to whole millimetres, as the tag holds.

/// The pixel pitch of the synthetic sensor, in millimetres.
pub const PIXEL_PITCH_MM: f64 = 0.005;

/// The denominator of the focal length rational.
const FOCAL_DENOMINATOR: u32 = 1_000_000;

/// The diagonal of the 35 mm frame, in millimetres.
const DIAGONAL_35MM: f64 = 43.266_615;

enum Value {
    Ascii(Vec<u8>),
    Short(u16),
    Long(u32),
    Rational(u32, u32),
}

/// The APP1 payload (`Exif\0\0` and the TIFF block) for an image of `width` × `height` with the
/// focal length `f_px` in pixels.
pub fn app1(width: u32, height: u32, f_px: f64) -> Vec<u8> {
    let focal_mm = f_px * PIXEL_PITCH_MM;
    let focal = Value::Rational((focal_mm * f64::from(FOCAL_DENOMINATOR)).round() as u32, FOCAL_DENOMINATOR);
    let per_cm = (10.0 / PIXEL_PITCH_MM).round() as u32;
    let diagonal = f64::from(width).hypot(f64::from(height));
    let f35 = (f_px * DIAGONAL_35MM / diagonal).round().clamp(1.0, f64::from(u16::MAX)) as u16;
    let ascii = |s: &str| Value::Ascii(s.bytes().chain(std::iter::once(0)).collect());

    let mut tiff = b"II*\0".to_vec();
    tiff.extend_from_slice(&8u32.to_le_bytes());
    // IFD0: 3 entries; the Exif IFD follows IFD0 and its data.
    let ifd0 =
        [(0x010F, ascii("ParallaxCraft")), (0x0110, ascii("parallaxcraft-synth")), (0x8769, Value::Long(0))];
    let exif = [
        (0x920A, focal),
        (0xA20E, Value::Rational(per_cm, 1)),
        (0xA20F, Value::Rational(per_cm, 1)),
        (0xA210, Value::Short(3)),
        (0xA405, Value::Short(f35)),
    ];
    let exif_offset = 8 + ifd_size(&ifd0);
    let ifd0 = ifd0.map(|(tag, v)| match v {
        Value::Long(_) => (tag, Value::Long(exif_offset as u32)),
        other => (tag, other),
    });
    write_ifd(&mut tiff, &ifd0);
    write_ifd(&mut tiff, &exif);
    let mut out = b"Exif\0\0".to_vec();
    out.extend_from_slice(&tiff);
    out
}

/// The bytes of an IFD with its out-of-line data.
fn ifd_size(entries: &[(u16, Value)]) -> usize {
    2 + entries.len() * 12 + 4 + entries.iter().map(|(_, v)| out_of_line(v).len()).sum::<usize>()
}

/// The out-of-line bytes of a value (empty when it fits the 4-byte field).
fn out_of_line(v: &Value) -> Vec<u8> {
    match v {
        Value::Ascii(b) if b.len() > 4 => b.clone(),
        Value::Rational(n, d) => [n.to_le_bytes(), d.to_le_bytes()].concat(),
        _ => Vec::new(),
    }
}

/// Appends an IFD (entries sorted by tag, no next IFD) and its data at the end of `tiff`.
fn write_ifd(tiff: &mut Vec<u8>, entries: &[(u16, Value)]) {
    let start = tiff.len();
    let mut data_at = start + 2 + entries.len() * 12 + 4;
    let mut data = Vec::new();
    tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, v) in entries {
        let (kind, count, inline): (u16, u32, [u8; 4]) = match v {
            Value::Ascii(b) => {
                let mut field = [0u8; 4];
                if b.len() <= 4 {
                    field[..b.len()].copy_from_slice(b);
                }
                (2, b.len() as u32, field)
            }
            Value::Short(s) => {
                let mut field = [0u8; 4];
                field[..2].copy_from_slice(&s.to_le_bytes());
                (3, 1, field)
            }
            Value::Long(l) => (4, 1, l.to_le_bytes()),
            Value::Rational(..) => (5, 1, [0; 4]),
        };
        let extra = out_of_line(v);
        let field = if extra.is_empty() { inline } else { (data_at as u32).to_le_bytes() };
        data_at += extra.len();
        data.extend_from_slice(&extra);
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&kind.to_le_bytes());
        tiff.extend_from_slice(&count.to_le_bytes());
        tiff.extend_from_slice(&field);
    }
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff.extend_from_slice(&data);
}
