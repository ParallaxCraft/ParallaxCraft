//! Tests of the shared value forms (plans/plan.md §3.8 "Task parameters", "Ids").

use parallaxcraft_types::canonical::{CanonicalError, format_es_number, to_canonical_json};
use parallaxcraft_types::{ContentHash, ImageId};
use serde_json::json;

#[test]
fn canonical_json_follows_rfc_8785() {
    // Numbers: RFC 8785 appendix B and the ECMAScript edge cases.
    for (v, text) in [
        (0.0, "0"),
        (-0.0, "0"),
        (1e21, "1e+21"),
        (1e-7, "1e-7"),
        (0.000001, "0.000001"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (333333333.3333333, "333333333.3333333"),
        (1.2345678901234568e20, "123456789012345680000"),
        (-1.5, "-1.5"),
        (4.5e15, "4500000000000000"),
    ] {
        assert_eq!(format_es_number(v).unwrap(), text, "{v:e}");
    }
    assert_eq!(format_es_number(f64::NAN), Err(CanonicalError::NotFinite));

    // Members sorted by UTF-16 code units (U+1F600 sorts before U+FB33 there, not in UTF-8),
    // no white space, minimal escapes with lower-case hex.
    let v = json!({"\u{fb33}": 1, "\u{1f600}": 2, "\u{20ac}": 3, "1": [true, null], "\r": "a\"\u{f}\u{7f}é"});
    let text = String::from_utf8(to_canonical_json(&v).unwrap()).unwrap();
    assert_eq!(
        text,
        "{\"\\r\":\"a\\\"\\u000f\u{7f}é\",\"1\":[true,null],\"\u{20ac}\":3,\"\u{1f600}\":2,\"\u{fb33}\":1}"
    );

    // Integers above 2^53 are refused: they must be decimal strings.
    assert!(matches!(
        to_canonical_json(&json!({"n": 9_007_199_254_740_993u64})),
        Err(CanonicalError::LargeInteger(_))
    ));
    let id = ImageId(u64::MAX);
    assert_eq!(to_canonical_json(&id).unwrap(), b"\"18446744073709551615\"");
}

#[test]
fn ids_and_hashes_refuse_non_canonical_text() {
    for bad in ["", "01", "+1", "1 ", "18446744073709551616", "0x10"] {
        assert!(bad.parse::<ImageId>().is_err(), "{bad:?}");
        assert!(serde_json::from_value::<ImageId>(json!(bad)).is_err(), "{bad:?}");
    }
    assert_eq!("0".parse::<ImageId>().unwrap(), ImageId(0));
    let h = ContentHash::from_bytes([0xab; 32]);
    assert_eq!(h.to_string().parse::<ContentHash>().unwrap(), h);
    assert!(h.to_string().to_uppercase().parse::<ContentHash>().is_err());
    assert!(h.to_string()[1..].parse::<ContentHash>().is_err());
}

/// The threshold is a whole number from 1 to 255 in one canonical text. 0 would mean "not
/// known", and 256 does not fit a support count: both are refused, and so is every other text.
#[test]
fn confidence_threshold_range_and_text_are_exact() {
    use parallaxcraft_types::ConfidenceThreshold as T;
    for ok in [1u64, 2, 254, 255] {
        assert_eq!(T::new(ok).unwrap().get(), ok as u8);
        assert_eq!(T::from_text(&ok.to_string()).unwrap().to_string(), ok.to_string());
    }
    for bad in [0u64, 256, 1000, u64::MAX] {
        assert!(T::new(bad).is_err(), "{bad}");
    }
    for text in ["", "0", "256", "03", "+3", "-1", " 3", "3 ", "2.5", "3e0", "0x3", "99999999999999999999999"]
    {
        assert!(T::from_text(text).is_err(), "{text:?}");
    }
    // The bound is inclusive.
    let t = T::new(5).unwrap();
    assert!(!t.keeps(4) && t.keeps(5) && t.keeps(6));
    assert!(T::DEFAULT.get() >= T::MIN);
    // The upper bound (C7 maximum) is inclusive too; one below the minimum keeps nothing and is
    // refused.
    use parallaxcraft_types::ConfidenceFilter as F;
    let f = F::new(t, Some(T::new(7).unwrap())).unwrap();
    assert_eq!((4..=8).map(|s| f.keeps(s)).collect::<Vec<_>>(), [false, true, true, true, false]);
    assert!(F::new(t, Some(T::new(5).unwrap())).is_ok());
    assert!(F::new(t, Some(T::new(4).unwrap())).is_err());
    assert!(F::from(t).keeps(255));
}

/// A stored pose reads back bit for bit. A bug with two causes, normalising the quaternion again
/// on read and serde_json's inexact float parsing (without `float_roundtrip`), changed the last
/// bit of some values, so a canonical artifact that held a pose failed its canonical check.
#[test]
fn stored_pose_reads_back_bit_for_bit() {
    use nalgebra::{UnitQuaternion, Vector3};
    use parallaxcraft_types::Pose;
    let mut changed = 0;
    for i in 0..500 {
        let f = f64::from(i);
        let q = UnitQuaternion::from_scaled_axis(Vector3::new((0.37 * f).sin(), (0.91 * f).cos(), 0.013 * f));
        let pose = Pose::from_centre(q, &Vector3::new(f, -2.0 * f, 0.5));
        let text = to_canonical_json(&pose).unwrap();
        let back: Pose = serde_json::from_slice(&text).unwrap();
        changed += usize::from(to_canonical_json(&back).unwrap() != text);
    }
    assert_eq!(changed, 0);
}
