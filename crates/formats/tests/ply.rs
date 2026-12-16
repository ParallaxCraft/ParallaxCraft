//! `format_roundtrips_against_independent_reader`, the writer part (plans/fv/formats.md §7.2):
//! the bytes of a PLY written by hand from the specification, and a rotated, scaled file at a
//! large coordinate, with the expected values computed here (not by the writer).

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "common/ply_read.rs"]
mod ply_read;

use parallaxcraft_formats::ply::{PlyPoint, PointCheck, PointEncoding, PointLayout, PositionType, encode};
use parallaxcraft_formats::{ExportTransform, FormatError};

/// The file of two points under the identity transform, written out by hand: the header text
/// of the specification, then 3 × f64 little endian, 3 × uchar colour, 1 × uchar confidence.
#[test]
fn bytes_of_two_points_match_the_hand_written_file() {
    let points = [
        PlyPoint { position: [1.0, -2.0, 0.5], normal: None, colour: Some([255, 0, 7]), confidence: Some(3) },
        PlyPoint {
            position: [0.25, 4.0, -8.0],
            normal: None,
            colour: Some([1, 2, 3]),
            confidence: Some(255),
        },
    ];
    let got = encode(PointEncoding::PlyBinary, &ExportTransform::IDENTITY, &points).unwrap();

    let mut want = b"ply\nformat binary_little_endian 1.0\ncomment ParallaxCraft point export\n\
element vertex 2\nproperty double x\nproperty double y\nproperty double z\n\
property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar confidence\n\
end_header\n"
        .to_vec();
    // 1.0 = 0x3FF0000000000000, -2.0 = 0xC000000000000000, 0.5 = 0x3FE0000000000000.
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xF0, 0x3F]);
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0xC0]);
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xE0, 0x3F]);
    want.extend_from_slice(&[255, 0, 7, 3]);
    // 0.25 = 0x3FD0000000000000, 4.0 = 0x4010000000000000, -8.0 = 0xC020000000000000.
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xD0, 0x3F]);
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0x10, 0x40]);
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0x20, 0xC0]);
    want.extend_from_slice(&[1, 2, 3, 255]);
    assert_eq!(got, want);
}

/// The check of a file that comes in parts gives the same answer wherever the parts cut the header
/// and the records, binary and text alike; a file cut short, with bytes after the last record,
/// with a dropped confidence, or with a position that is not finite is refused.
#[test]
fn the_check_in_parts_sees_the_whole_file() {
    let point = |i: u8| PlyPoint {
        position: [f64::from(i) + 0.25, 2.0, 3.0],
        normal: Some([0.0, 0.0, 1.0]),
        colour: Some([i, 2, 3]),
        confidence: Some(i + 2),
    };
    let points = [point(0), point(1), point(2)];
    for encoding in [PointEncoding::PlyBinary, PointEncoding::PlyAscii, PointEncoding::Text] {
        let layout = PointLayout::of(encoding, &points[0]);
        let good = encode(encoding, &ExportTransform::IDENTITY, &points).unwrap();
        let check = |bytes: &[u8], size: usize, min: u8| {
            let mut check = PointCheck::new(layout, 3, |c| c >= min);
            bytes.chunks(size).try_for_each(|part| check.push(part)).and_then(|()| check.finish())
        };
        let (last, infinite) = if encoding == PointEncoding::PlyBinary {
            let last = good.len() - layout.record_bytes();
            let mut infinite = good.clone();
            infinite[last..last + 8].copy_from_slice(&f64::INFINITY.to_le_bytes());
            (last, infinite)
        } else {
            let last = good[..good.len() - 1].iter().rposition(|&b| b == b'\n').unwrap() + 1;
            let text = std::str::from_utf8(&good).unwrap();
            (last, text.replacen("2.25 ", "inf ", 1).into_bytes())
        };
        let longer = [good.as_slice(), b"0"].concat();
        for size in [1, 7, 41, good.len() + 1] {
            assert_eq!(check(&good, size, 2), Ok(()), "{encoding:?}, parts of {size}");
            for bad in [&good[..good.len() - 1], &good[..last], &good[..20], &longer, &infinite] {
                assert!(check(bad, size, 2).is_err(), "{encoding:?}, parts of {size}, {} bytes", bad.len());
            }
            assert!(check(&good, size, 3).is_err(), "{encoding:?}: the first point has confidence 2");
        }
    }
}

/// A cloud made without colours (C6 `colours = off`): no colour properties, records of
/// 3 × f64 and the confidence; a mix of points with and without colour is refused.
#[test]
fn a_file_without_colour_has_no_colour_properties() {
    let p = PlyPoint { position: [1.0, -2.0, 0.5], normal: None, colour: None, confidence: Some(3) };
    let got = encode(PointEncoding::PlyBinary, &ExportTransform::IDENTITY, &[p]).unwrap();
    let mut want = b"ply\nformat binary_little_endian 1.0\ncomment ParallaxCraft point export\n\
element vertex 1\nproperty double x\nproperty double y\nproperty double z\n\
property uchar confidence\nend_header\n"
        .to_vec();
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xF0, 0x3F]);
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0xC0]);
    want.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0xE0, 0x3F, 3]);
    assert_eq!(got, want);
    let mixed = [p, PlyPoint { colour: Some([1, 2, 3]), ..p }];
    assert!(encode(PointEncoding::PlyBinary, &ExportTransform::IDENTITY, &mixed).is_err());
}

/// A turn of 90° about z (x' = −y, y' = x), scale 2.5 and a shift, at coordinates near 10⁷
/// where an `f32` cast before the transform would lose the fraction: the file holds the f64
/// result of `s · Q · x + d`, and the order of the points is the order given.
#[test]
fn transform_is_applied_once_in_f64_at_large_coordinates() {
    let t = ExportTransform {
        scale: 2.5,
        rotation: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        shift: [100.0, -200.0, 0.0],
    };
    let x = [10_000_000.125, 20_000_000.375, 30.0625];
    let point = PlyPoint { position: x, normal: None, colour: Some([9, 8, 7]), confidence: Some(4) };
    let bytes = encode(PointEncoding::PlyBinary, &t, &[point]).unwrap();
    let body = &bytes[bytes.len() - 28..];
    let at = |i: usize| f64::from_le_bytes(body[8 * i..8 * i + 8].try_into().unwrap());
    // By hand: x' = −y, y' = x, z' = z; then × 2.5 and the shift.
    let want = [2.5 * -20_000_000.375 + 100.0, 2.5 * 10_000_000.125 - 200.0, 2.5 * 30.0625];
    assert_eq!([at(0), at(1), at(2)], want);
    assert!((at(0) as f32 as f64 - at(0)).abs() > 0.0, "an f32 would not hold this value");
    assert_eq!(&body[24..], &[9, 8, 7, 4]);
}

/// A position that leaves the range of `f64` after the transform cannot be written: the format
/// cannot represent the product, never a file with an infinity in it.
#[test]
fn a_coordinate_that_is_not_finite_is_unrepresentable() {
    let t = ExportTransform { scale: 1e300, ..ExportTransform::IDENTITY };
    let point =
        PlyPoint { position: [1e10, 0.0, 0.0], normal: None, colour: Some([0; 3]), confidence: Some(1) };
    let r = encode(PointEncoding::PlyBinary, &t, &[point]);
    assert!(matches!(r, Err(FormatError::Unrepresentable(_))), "{r:?}");
}

/// The settings of the point file (formats §7.2 row "Point cloud"): binary and ASCII PLY with
/// float normals read by a second PLY reader written from the specification (`common/ply_read.rs`), and the text form read here. The
/// normals turn by `Q` (never by the scale or the shift); ASCII and text give back the exact
/// `f64` of the binary file; each attribute switched off is absent, never written as 0.
#[test]
fn ascii_and_text_hold_the_same_values_as_binary_with_normals() {
    let t = ExportTransform {
        scale: 2.0,
        rotation: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        shift: [-1000.5, 0.0, 3.0],
    };
    let point = |i: u8| PlyPoint {
        position: [0.1 * f64::from(i) + 1e6 / 3.0, -2.0 / 7.0, 1e-9],
        normal: Some([0.6, 0.8, 0.0]),
        colour: Some([i, 2, 3]),
        confidence: Some(i + 1),
    };
    let points = [point(4), point(9)];
    let read = |enc| {
        let bytes = encode(enc, &t, &points).unwrap();
        ply_read::read(&bytes)
    };
    let num = ply_read::num;
    let names = ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "confidence"];
    let rows = |enc| -> Vec<Vec<f64>> {
        read(enc).payload["vertex"].iter().map(|e| names.iter().map(|n| num(&e[*n])).collect()).collect()
    };
    let binary = rows(PointEncoding::PlyBinary);
    assert_eq!(rows(PointEncoding::PlyAscii), binary, "ASCII gives back the exact values");
    // By hand: x' = 2 · (−y) + d, y' = 2 · x, z' = 2 · z + 3; n' = (−0.8, 0.6, 0).
    let p = points[0].position;
    assert_eq!(binary[0][..3], [2.0 * -p[1] - 1000.5, 2.0 * p[0], 2.0 * p[2] + 3.0]);
    assert_eq!(binary[0][3..], [f64::from(-0.8f32), f64::from(0.6f32), 0.0, 4.0, 2.0, 3.0, 5.0]);

    let text = String::from_utf8(encode(PointEncoding::Text, &t, &points).unwrap()).unwrap();
    // The normals are `float`: read as f32, as a reader of the side file's columns does.
    let value = |(i, w): (usize, &str)| {
        if (3..6).contains(&i) { f64::from(w.parse::<f32>().unwrap()) } else { w.parse::<f64>().unwrap() }
    };
    let lines: Vec<Vec<f64>> = text.lines().map(|l| l.split(' ').enumerate().map(value).collect()).collect();
    assert_eq!(lines, binary, "text: no header, one point a line, the PLY property order");

    // Normal and confidence off: only x y z and the colour, in both forms.
    let plain: Vec<_> = points.iter().map(|p| PlyPoint { normal: None, confidence: None, ..*p }).collect();
    let ply = String::from_utf8_lossy(&encode(PointEncoding::PlyAscii, &t, &plain).unwrap()).into_owned();
    assert!(!ply.contains(" nx\n") && !ply.contains("confidence"), "{ply}");
    let text = String::from_utf8(encode(PointEncoding::Text, &t, &plain).unwrap()).unwrap();
    assert!(text.lines().all(|l| l.split(' ').count() == 6), "{text}");
}

/// The precision rule of formats §7.2 on a tiny cloud: the bound is over the whole box after the
/// transform (the far corner decides, not the points), `float` only for a binary PLY with a stated
/// spacing, and a float file reads back within a tenth of the spacing, in a reader written from
/// the specification, and passes the writer's own check.
#[test]
fn float_positions_follow_the_stated_spacing_rule() {
    let bounds = [[0.0; 3], [10.0, 10.0, 10.0]];
    let id = ExportTransform::IDENTITY;
    let choose = |enc, spacing, bounds, t: &ExportTransform| PositionType::choose(enc, spacing, bounds, t);
    // f32 spacing at 10 is 2^-20 (9.5e-7): the bound 0.82 * 2^-20 = 7.9e-7 needs spacing >= 7.9e-6.
    assert_eq!(choose(PointEncoding::PlyBinary, Some(1e-3), bounds, &id), PositionType::Float);
    assert_eq!(choose(PointEncoding::PlyBinary, Some(1e-6), bounds, &id), PositionType::Double);
    assert_eq!(choose(PointEncoding::PlyBinary, None, bounds, &id), PositionType::Double);
    assert_eq!(choose(PointEncoding::PlyAscii, Some(1.0), bounds, &id), PositionType::Double);
    assert_eq!(choose(PointEncoding::Text, Some(1.0), bounds, &id), PositionType::Double);
    // A shift of 10^7 file units makes the same spacing too fine for float; the scale widens it.
    let shifted = ExportTransform { shift: [1e7, 0.0, 0.0], ..id };
    assert_eq!(choose(PointEncoding::PlyBinary, Some(1e-3), bounds, &shifted), PositionType::Double);
    let scaled = ExportTransform { scale: 1e5, ..shifted };
    assert_eq!(choose(PointEncoding::PlyBinary, Some(1e-3), bounds, &scaled), PositionType::Float);

    let points = [
        PlyPoint { position: [0.1, 9.9, 3.3], normal: None, colour: Some([1, 2, 3]), confidence: Some(5) },
        PlyPoint {
            position: [10.0, 0.7, 1.0 / 3.0],
            normal: None,
            colour: Some([4, 5, 6]),
            confidence: Some(9),
        },
    ];
    let layout = PointLayout {
        positions: PositionType::Float,
        ..PointLayout::of(PointEncoding::PlyBinary, &points[0])
    };
    let mut bytes = layout.header(2);
    for p in &points {
        layout.push_point(&mut bytes, &id, p).unwrap();
    }
    assert!(
        String::from_utf8_lossy(&bytes[..layout.header(2).len()])
            .contains("property float x\nproperty float y\nproperty float z\n")
    );
    layout.check(&bytes, 2, |_| true).unwrap();
    assert!(layout.check(&bytes[..bytes.len() - 1], 2, |_| true).is_err());
    let ply = ply_read::read(&bytes);
    for (row, p) in ply.payload["vertex"].iter().zip(&points) {
        for (axis, name) in ["x", "y", "z"].iter().enumerate() {
            let err = (ply_read::num(&row[*name]) - p.position[axis]).abs();
            assert!(err <= 1e-3 / 10.0, "{name}: {err}");
        }
        assert_eq!(ply_read::num(&row["red"]), f64::from(p.colour.unwrap()[0]));
    }
    // 12 bytes of positions, 3 of colour, 1 of confidence.
    assert_eq!(layout.record_bytes(), 16);
    // A coordinate beyond f32 is refused for a float file, never written as an infinity.
    let far = PlyPoint { position: [1e39, 0.0, 0.0], ..points[0] };
    assert!(matches!(layout.push_point(&mut Vec::new(), &id, &far), Err(FormatError::Unrepresentable(_))));
}
