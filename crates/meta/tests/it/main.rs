//! Tests of the capture metadata, the start rules, and the sensor key.

use parallaxcraft_meta::start::{NoFocalReason, StartNote, start_values};
use parallaxcraft_meta::{CaptureMetadata, ExifOrientation, PixelLayout, Rational, read, sensor_key};
use parallaxcraft_types::sensor::{FrameTerm, StartSource, TermState};

/// The bytes of one real photo. The folder is read at run time, as cargo sets it.
fn photo() -> Vec<u8> {
    let here = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    std::fs::read(here + "/../../fixtures/phone-28/photos/IMG_5346.jpeg").unwrap()
}

#[test]
fn phone_photo_metadata_is_read_and_hostile_bytes_give_none() {
    let bytes = photo();
    let m = read(&bytes);
    assert_eq!(m.orientation, ExifOrientation(6));
    assert!(m.orientation.swaps_axes());
    assert_eq!(m.make.as_deref(), Some("Apple"));
    assert_eq!(m.model.as_deref(), Some("iPhone 16"));
    assert!(m.lens_model.as_deref().is_some_and(|l| l.contains("iPhone 16")));
    assert!((m.focal_length.unwrap().value() - 5.96).abs() < 0.005);
    assert_eq!(m.focal_length_35mm, Some(52));
    // The maker note's acceleration (-0.0136, -0.6157, -0.7853) g as the down direction of the
    // back camera: -(a_y, a_x, a_z), the phone held upright (stored +x is down on the display)
    // and looking down.
    let g = m.gravity.unwrap();
    assert_eq!(g.source, parallaxcraft_meta::gravity::GravitySource::Apple);
    // The values as the photo stored them (the last is near π/4 by chance).
    #[allow(clippy::approx_constant)]
    let stored = [0.6157_f64, 0.0136, 0.7853];
    let n = stored[0].hypot(stored[1]).hypot(stored[2]);
    assert!((0..3).all(|k| (g.down[k] - stored[k] / n).abs() < 1e-3), "{g:?}");

    // No metadata or broken metadata: no guesses.
    for hostile in [&b""[..], b"\xFF\xD8\xFF\xE1\xFF\xFFExif\0\0MM\0*", bytes.get(..30).unwrap()] {
        let m = read(hostile);
        assert_eq!(m.orientation, ExifOrientation::NORMAL);
        assert_eq!((m.focal_length, m.focal_length_35mm, m.focal_plane_y_resolution), (None, None, None));
        assert_eq!(m.gravity, None);
    }
}

fn r(num: u32, den: u32) -> Option<Rational> {
    Rational::new(num, den)
}

fn meta() -> CaptureMetadata {
    CaptureMetadata {
        orientation: ExifOrientation::NORMAL,
        make: Some("Maker".into()),
        model: Some("Body".into()),
        body_serial: None,
        lens_make: None,
        lens_model: None,
        lens_serial: None,
        focal_length: None,
        focal_length_35mm: None,
        focal_plane_x_resolution: None,
        focal_plane_y_resolution: None,
        focal_plane_unit: None,
        digital_zoom: None,
        capture_time: None,
        gps: None,
        calibration: None,
        attitude: None,
        accuracy: None,
        gravity: None,
    }
}

const LAYOUT: PixelLayout = PixelLayout { width: 4000, height: 3000, bands: 3, bit_depth: 8 };

#[test]
fn start_rules_follow_the_exif_tags() {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
    // Rule (1): 8 mm with 250 px/mm (4 µm pixels) in every unit gives 2000 px.
    for (unit, per_unit) in [(None, 6350), (Some(1), 6350), (Some(2), 6350), (Some(3), 2500), (Some(4), 250)]
    {
        let m = CaptureMetadata {
            focal_length: r(8, 1),
            focal_plane_x_resolution: r(per_unit, 1),
            focal_plane_y_resolution: r(per_unit, 1),
            focal_plane_unit: unit,
            focal_length_35mm: Some(17),
            ..meta()
        };
        let s = start_values(&m, LAYOUT);
        assert_eq!(s.source, StartSource::FocalPlaneResolution, "unit {unit:?}");
        assert!(close(s.terms.f, 2000.0), "unit {unit:?}: f = {}", s.terms.f);
        assert_eq!((s.terms.b1, s.terms.cx, s.terms.k1), (0.0, 0.0, 0.0));
        assert!(s.notes.is_empty(), "{:?}", s.notes);
    }
    // µm (code 5): 0.25 px per µm.
    let m = CaptureMetadata {
        focal_length: r(8, 1),
        focal_plane_x_resolution: r(1, 4),
        focal_plane_y_resolution: r(1, 4),
        focal_plane_unit: Some(5),
        ..meta()
    };
    assert!(close(start_values(&m, LAYOUT).terms.f, 2000.0));

    // x and y apart by less than 0.1 %: b1 stays 0 and fixed by default; by more: b1 is free
    // from its given start, with a note.
    let aspect = |x: u32| CaptureMetadata {
        focal_length: r(8, 1),
        focal_plane_x_resolution: r(x, 1000),
        focal_plane_y_resolution: r(250_000, 1000),
        focal_plane_unit: Some(4),
        ..meta()
    };
    let s = start_values(&aspect(250_200), LAYOUT);
    assert_eq!((s.terms.b1, s.term_states.get(FrameTerm::B1)), (0.0, TermState::FixedByDefault));
    let s = start_values(&aspect(251_000), LAYOUT);
    assert!(close(s.terms.b1, 8.0), "b1 = {}", s.terms.b1);
    assert_eq!(s.term_states.get(FrameTerm::B1), TermState::FreeFromGivenStart);
    assert!(matches!(s.notes.as_slice(), [StartNote::AspectDiffers { .. }]));

    // Rule (2), also with the 35 mm value alone: F35 × diagonal ÷ 43.2666 (5000 px here).
    for focal in [r(6, 1), None] {
        let m = CaptureMetadata { focal_length: focal, focal_length_35mm: Some(52), ..meta() };
        let s = start_values(&m, LAYOUT);
        assert_eq!(s.source, StartSource::Exif35mm);
        assert!(close(s.terms.f, 52.0 * 5000.0 / 36f64.hypot(24.0)));
        assert_eq!(s.pixel_mm.is_some(), focal.is_some());
    }

    // An implausible focal length (synthetic-reference writes 3150 mm) or pixel size is noted,
    // and the next rule gives f.
    let m = CaptureMetadata {
        focal_length: r(3150, 1),
        focal_plane_x_resolution: r(250, 1),
        focal_plane_y_resolution: r(250, 1),
        focal_plane_unit: Some(4),
        focal_length_35mm: Some(28),
        ..meta()
    };
    let s = start_values(&m, LAYOUT);
    assert_eq!(s.source, StartSource::Exif35mm);
    assert_eq!(s.notes, [StartNote::FocalLengthImplausible { mm: 3150.0 }]);
    let m = CaptureMetadata { focal_length: r(8, 1), focal_plane_x_resolution: r(1, 1), ..m };
    let m = CaptureMetadata { focal_plane_y_resolution: r(1, 1), ..m };
    let s = start_values(&m, LAYOUT);
    assert_eq!(s.source, StartSource::Exif35mm);
    assert!(matches!(s.notes.as_slice(), [StartNote::PixelSizeImplausible { .. }]));

    // Rules (1) and (2) more than 5 % apart: rule (1) is used and both are noted.
    let m = CaptureMetadata {
        focal_length: r(8, 1),
        focal_plane_x_resolution: r(250, 1),
        focal_plane_y_resolution: r(250, 1),
        focal_plane_unit: Some(4),
        focal_length_35mm: Some(50),
        ..meta()
    };
    let s = start_values(&m, LAYOUT);
    assert!(close(s.terms.f, 2000.0));
    assert!(matches!(s.notes.as_slice(), [StartNote::RulesDisagree { .. }]));

    // Digital zoom: 0 is ignored, 1 and a zoom within 0.5 % of 1 are none, 2 doubles the f of
    // rule (1).
    for (zoom, f) in [
        (r(0, 1), 2000.0),
        (r(100, 100), 2000.0),
        (r(504, 503), 2000.0),
        (r(1006, 1000), 2012.0),
        (r(2, 1), 4000.0),
    ] {
        let m = CaptureMetadata { focal_length_35mm: None, digital_zoom: zoom, ..m.clone() };
        assert!(close(start_values(&m, LAYOUT).terms.f, f), "zoom {zoom:?}");
    }

    // No usable focal length: the state "no focal length" with its reason, f = 0, no default.
    let s = start_values(&meta(), LAYOUT);
    assert_eq!(
        (s.source, s.terms.f, s.no_focal),
        (StartSource::NoFocalLength, 0.0, Some(NoFocalReason::NoFocalMetadata))
    );
    let m = CaptureMetadata { focal_length: r(3150, 1), ..meta() };
    assert_eq!(start_values(&m, LAYOUT).no_focal, Some(NoFocalReason::FocalMetadataNotUsable));
}

#[test]
fn sensor_key_is_exact_except_a_zoom_near_one() {
    let base = CaptureMetadata { focal_length: r(52, 10), focal_length_35mm: Some(28), ..meta() };
    // Two encodings of one rational give one key; a zoom of 1 or 0 is no zoom.
    let other = CaptureMetadata { focal_length: r(520, 100), digital_zoom: r(1, 1), ..base.clone() };
    assert_eq!(sensor_key(&base, LAYOUT), sensor_key(&other, LAYOUT));
    let other = CaptureMetadata { digital_zoom: r(0, 100), ..base.clone() };
    assert_eq!(sensor_key(&base, LAYOUT), sensor_key(&other, LAYOUT));
    // A zoom within 0.5 % of 1 (phone-28 IMG_5371: 504/503) is no zoom, in the key (and in the start, below).
    let near = CaptureMetadata { digital_zoom: r(504, 503), ..base.clone() };
    assert_eq!(sensor_key(&base, LAYOUT), sensor_key(&near, LAYOUT));
    // A zoom step, a focal length one part in 10^6 longer, a rotated grid: each its own key.
    for other in [
        CaptureMetadata { digital_zoom: r(3, 2), ..base.clone() },
        CaptureMetadata { digital_zoom: r(1006, 1000), ..base.clone() },
        CaptureMetadata { digital_zoom: r(994, 1000), ..base.clone() },
        CaptureMetadata { focal_length: r(5_200_005, 1_000_000), ..base.clone() },
    ] {
        assert_ne!(sensor_key(&base, LAYOUT), sensor_key(&other, LAYOUT));
    }
    let rotated = PixelLayout { width: LAYOUT.height, height: LAYOUT.width, ..LAYOUT };
    assert_ne!(sensor_key(&base, LAYOUT), sensor_key(&base, rotated));
}

/// The order key of a capture time (pair selection by order, sparse §5.3): the epoch, a date
/// after a leap day, sub-seconds, and a stated offset. Guards the calendar arithmetic that
/// orders a walk.
#[test]
fn capture_time_order_key() {
    use parallaxcraft_meta::CaptureTime;
    let t = |year, month, day, hour, millis, offset_minutes| CaptureTime {
        year,
        month,
        day,
        hour,
        minute: 0,
        second: 0,
        millis,
        offset_minutes,
    };
    assert_eq!(t(1970, 1, 1, 0, 0, None).order_ms(), 0);
    assert_eq!(t(2000, 3, 1, 0, 0, None).order_ms(), 951_868_800_000);
    assert_eq!(t(2024, 12, 31, 23, 999, None).order_ms(), 1_735_686_000_000 + 999);
    assert_eq!(t(2000, 3, 1, 1, 0, Some(60)).order_ms(), 951_868_800_000);
}

/// A JPEG with this XMP packet in an APP1 segment after the SOI marker (the rest is a real
/// photo, so the Exif of the phone stays).
fn with_xmp(packet: &str) -> Vec<u8> {
    let bytes = photo();
    let mut body = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    body.extend_from_slice(packet.as_bytes());
    let len = u16::try_from(body.len() + 2).unwrap();
    let mut out = bytes[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(&bytes[2..]);
    out
}

fn packet(attributes: &str) -> String {
    format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
         <rdf:Description rdf:about=\"\" xmlns:drone-dji=\"http://www.dji.com/drone-dji/1.0/\" \
         xmlns:Camera=\"http://pix4d.com/camera/1.0/\" {attributes}/></rdf:RDF></x:xmpmeta>"
    )
}

/// The XMP rules of sparse §5.1 "Metadata" (M1-01): DewarpData only with DewarpFlag 0 and in
/// its stated term order (FE-016, the tangential pair swapped); the calibrated DJI centre; the
/// attitude precedence (FE-019); the accuracy rules (FE-020); the DJI position only when Exif has
/// none; (0, 0) is not a position. Guards a wrong term order and a wrong precedence, which would
/// start every drone block on a wrong calibration or attitude.
#[test]
fn xmp_starts_attitude_and_accuracy_follow_their_rules() {
    use parallaxcraft_meta::GpsPosition;
    use parallaxcraft_meta::xmp::{AccuracySource, AttitudeSource, MetadataCalibration};
    let dewarp =
        "drone-dji:DewarpData=\"2022-06-08;3713.29,3700.5,7.29,-1.08,-0.11,0.014,-0.00008,0.00003,-0.027\"";
    let m = read(&with_xmp(&packet(&format!("{dewarp} drone-dji:DewarpFlag=\"0\""))));
    let terms = m.calibration.as_ref().unwrap().terms(LAYOUT, None).unwrap();
    assert_eq!(
        (terms.f, terms.cx, terms.cy, terms.k1, terms.k2, terms.k3),
        (3700.5, 7.29, -1.08, -0.11, 0.014, -0.027)
    );
    assert_eq!((terms.p1, terms.p2), (0.00003, -0.00008), "the tangential terms come swapped");
    // DewarpFlag 1 (dewarped already) or no flag: DewarpData is not a start.
    for flag in ["drone-dji:DewarpFlag=\"1\"", ""] {
        assert_eq!(read(&with_xmp(&packet(&format!("{dewarp} {flag}")))).calibration, None);
    }
    // The calibrated focal length and optical centre (pixels from the corner).
    let m = read(&with_xmp(&packet(
        "drone-dji:CalibratedFocalLength=\"2900\" drone-dji:CalibratedOpticalCenterX=\"2010\" drone-dji:CalibratedOpticalCenterY=\"1490\"",
    )));
    assert!(matches!(m.calibration, Some(MetadataCalibration::DjiCalibrated { .. })));
    let t = m.calibration.unwrap().terms(LAYOUT, None).unwrap();
    assert_eq!((t.f, t.cx, t.cy), (2900.0, 10.0, -10.0));
    // Camera:PerspectiveFocalLength needs the pixel size.
    let m = read(&with_xmp(&packet(
        "Camera:PerspectiveFocalLength=\"8\" Camera:PerspectiveDistortion=\"0.1,0.2,0.3,0.004,0.005\"",
    )));
    let c = m.calibration.unwrap();
    assert!(c.terms(LAYOUT, None).is_err());
    let t = c.terms(LAYOUT, Some([0.004, 0.004])).unwrap();
    assert_eq!((t.f, t.k3, t.p1, t.p2), (2000.0, 0.3, 0.005, 0.004));

    // Attitude: gimbal before flight before Camera:.
    let all = "drone-dji:GimbalYawDegree=\"+10.5\" drone-dji:GimbalPitchDegree=\"-90.0\" drone-dji:GimbalRollDegree=\"0.0\" \
               drone-dji:FlightYawDegree=\"20\" drone-dji:FlightPitchDegree=\"1\" drone-dji:FlightRollDegree=\"2\" \
               Camera:Yaw=\"30\" Camera:Pitch=\"3\" Camera:Roll=\"4\"";
    let a = read(&with_xmp(&packet(all))).attitude.unwrap();
    assert_eq!((a.source, a.yaw, a.pitch), (AttitudeSource::DjiGimbal, 10.5, -90.0));
    let a =
        read(&with_xmp(&packet("Camera:Yaw=\"30\" Camera:Pitch=\"3\" Camera:Roll=\"4\""))).attitude.unwrap();
    assert_eq!((a.source, a.roll), (AttitudeSource::Camera, 4.0));

    // Accuracy: RTK only when all three are above 0, else Camera:.
    let acc = |a: &str| read(&with_xmp(&packet(a))).accuracy;
    let rtk = "drone-dji:RtkStdLon=\"0.02\" drone-dji:RtkStdLat=\"0.03\" drone-dji:RtkStdHgt=\"0.05\"";
    let camera = "Camera:GPSXYAccuracy=\"1.5\" Camera:GPSZAccuracy=\"3\"";
    assert_eq!(
        acc(&format!("{rtk} {camera}")).map(|a| (a.source, a.std_m)),
        Some((AccuracySource::DjiRtk, [0.02, 0.03, 0.05]))
    );
    let no_fix = rtk.replace("0.05", "0");
    assert_eq!(
        acc(&format!("{no_fix} {camera}")).map(|a| (a.source, a.std_m)),
        Some((AccuracySource::Camera, [1.5, 1.5, 3.0]))
    );

    // (0, 0) is kept, not a position.
    assert!(!GpsPosition::of_degrees(0.0, 0.0, None).unwrap().is_position());
    assert!(GpsPosition::of_degrees(-33.9, 151.2, None).unwrap().is_position());
}

/// The start precedence of sparse §5.1 "Start values": user values, then the metadata
/// calibration (kept whole, and replaced as a whole by any user value), then rules (1) and (2),
/// then a lens preset, then "no focal length"; the report names each source. A user calibration
/// that is empty, not finite, or names an unknown term is refused (`calibration_term_states_hold`).
#[test]
fn calibration_term_states_hold() {
    use parallaxcraft_meta::start::{StartNote, resolve};
    use parallaxcraft_meta::xmp::MetadataCalibration;
    use parallaxcraft_types::sensor::CameraModelKind;
    use parallaxcraft_types::{LensPreset, SensorSetup, TermSetup, UserTermState, term_of_name};
    let exif = CaptureMetadata { focal_length: r(6, 1), focal_length_35mm: Some(52), ..meta() };
    let rule2 = start_values(&exif, LAYOUT);
    let dewarp = MetadataCalibration::DjiDewarpData {
        values: [3000.0, 3001.0, 5.0, -4.0, 0.1, 0.0, 0.001, 0.002, 0.0],
    };
    let drone = CaptureMetadata { calibration: Some(dewarp), ..exif.clone() };

    // The metadata calibration wins over the rules, whole, with its terms' source, never fixed.
    let s = resolve(&drone, LAYOUT, None, true);
    assert_eq!(
        (s.source, s.terms.f, s.terms.k1, s.terms.p1),
        (StartSource::MetadataCalibration, 3001.0, 0.1, 0.002)
    );
    assert_eq!(s.given.get(&FrameTerm::K1), Some(&StartSource::MetadataCalibration));
    assert!(s.term_states.0.iter().all(|t| !matches!(t, TermState::FixedByUser)));
    // Off (`xmp_calibration = false`): the rules.
    assert_eq!(resolve(&drone, LAYOUT, None, false).terms, rule2.terms);

    // A user value replaces the metadata calibration as a whole; the user's f is free from it.
    let f = |v: f64| SensorSetup {
        terms: [(FrameTerm::F, TermSetup { value: Some(v), state: None })].into(),
        ..SensorSetup::default()
    };
    let s = resolve(&drone, LAYOUT, Some(&f(2500.0)), true);
    assert_eq!((s.source, s.terms.f, s.terms.k1, s.terms.cx), (StartSource::User, 2500.0, 0.0, 0.0));
    assert_eq!(s.term_states.get(FrameTerm::F), TermState::FreeFromGivenStart);
    assert!(s.notes.contains(&StartNote::MetadataCalibrationReplaced));
    // A state alone keeps the metadata calibration: k1 fixed at its value.
    let fix_k1 = SensorSetup {
        terms: [(FrameTerm::K1, TermSetup { value: None, state: Some(UserTermState::Fixed) })].into(),
        ..SensorSetup::default()
    };
    let s = resolve(&drone, LAYOUT, Some(&fix_k1), true);
    assert_eq!(
        (s.source, s.terms.k1, s.term_states.get(FrameTerm::K1)),
        (StartSource::MetadataCalibration, 0.1, TermState::FixedByUser)
    );
    // f in millimetres with the user's pixel size.
    let mm = SensorSetup { focal_mm: Some(8.0), pixel_mm: Some([0.004, 0.004]), ..SensorSetup::default() };
    assert_eq!(resolve(&meta(), LAYOUT, Some(&mm), true).terms.f, 2000.0);

    // A lens preset only when no metadata gives f: f = half diagonal ÷ tan(α/2); a wide preset
    // is noted for the fisheye model.
    let preset = |fov_deg| SensorSetup {
        lens_preset: Some(LensPreset { name: "action".into(), fov_deg }),
        ..SensorSetup::default()
    };
    let s = resolve(&meta(), LAYOUT, Some(&preset(90.0)), true);
    assert_eq!(s.source, StartSource::LensPreset);
    assert!((s.terms.f - 2500.0).abs() < 1e-9);
    assert_eq!(resolve(&exif, LAYOUT, Some(&preset(90.0)), true).terms, rule2.terms);
    let wide = resolve(&meta(), LAYOUT, Some(&preset(130.0)), true);
    assert!(matches!(wide.notes.as_slice(), [StartNote::WideLens { .. }]));
    assert_eq!(resolve(&meta(), LAYOUT, None, true).source, StartSource::NoFocalLength);
    // The fisheye model: a preset by the equidistant rule f = half diagonal ÷ (α/2), with no
    // wide-lens note; a metadata calibration (frame model) is no start of it.
    let fisheye = |setup: SensorSetup| SensorSetup { model: Some(CameraModelKind::Fisheye), ..setup };
    let s = resolve(&meta(), LAYOUT, Some(&fisheye(preset(180.0))), true);
    assert!((s.terms.f - 2500.0 / std::f64::consts::FRAC_PI_2).abs() < 1e-9 && s.notes.is_empty(), "{s:?}");
    let s = resolve(&drone, LAYOUT, Some(&fisheye(SensorSetup::default())), true);
    assert_eq!((s.source, s.terms), (StartSource::Exif35mm, rule2.terms));
    assert!(matches!(s.notes.as_slice(), [StartNote::MetadataCalibrationNotUsable { .. }]));

    // Refusals through the edit's checks.
    assert!(term_of_name("k5").is_err());
    assert_eq!(term_of_name("p2"), Ok(FrameTerm::P2));
    let empty =
        SensorSetup { terms: [(FrameTerm::K1, TermSetup::default())].into(), ..SensorSetup::default() };
    let p3 = SensorSetup {
        terms: [(FrameTerm::P3, TermSetup { value: Some(0.1), state: None })].into(),
        ..SensorSetup::default()
    };
    for bad in [f(f64::NAN), f(-1.0), f(f64::INFINITY), empty, preset(400.0), fisheye(p3)] {
        assert!(bad.check().is_err(), "{bad:?}");
    }
}
