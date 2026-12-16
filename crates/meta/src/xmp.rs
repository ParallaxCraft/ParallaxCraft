//! The XMP and maker metadata that ingest reads beside Exif (plans/fv/sparse.md §5.1 row
//! "Metadata"; M1-01): full start calibrations, the camera attitude, the position accuracy, and
//! the drone position when Exif has none. The XMP packet is parsed by `craft-metadata`
//! (`parse_xmp_with`, ISO 16684-1), with the two maker namespaces below.
//!
//! Namespaces, from the public tag documents of the makers:
//!
//! - `drone-dji` (`http://www.dji.com/drone-dji/1.0/`): `DewarpData`, `DewarpFlag`,
//!   `CalibratedFocalLength`, `CalibratedOpticalCenterX` and `Y`, the gimbal and flight angles
//!   (`GimbalYawDegree`, ...), the RTK standard deviations (`RtkStdLon`, `RtkStdLat`,
//!   `RtkStdHgt`), and the position (`GpsLatitude`, `GpsLongitude` or the older spelling
//!   `GpsLongtitude`, `AbsoluteAltitude`).
//! - `Camera` (`http://pix4d.com/camera/1.0/`): `PerspectiveFocalLength` (mm),
//!   `PerspectiveDistortion` (R1, R2, R3, T1, T2), `PrincipalPoint` (mm from the top-left
//!   corner), `Yaw`, `Pitch`, `Roll`, `GPSXYAccuracy`, `GPSZAccuracy`.
//!
//! # Full start calibrations ([`MetadataCalibration`])
//!
//! Read in this order; the first one present is the calibration of the image, and its terms stay
//! together (no term of another source is mixed into it):
//!
//! 1. **DJI DewarpData**, only when `DewarpFlag` is present and 0 (the image is not dewarped).
//!    The text is `date;v1,...,v9`. v2 is f (the y focal length; v1, the x focal length, is not
//!    used), v3 and v4 are cx and cy (offsets from the image centre in pixels), v5 and v6 are k1
//!    and k2, v7 and v8 are the two tangential terms in the order (p2, p1) of our convention
//!    (p1 goes with x, plans/fv/sparse.md §5.1), and v9 is k3. Nothing is rescaled to the file
//!    size (FE-016).
//! 2. **DJI calibrated focal length and optical centre**: f in pixels, and the principal point
//!    in pixels from the top-left corner, so cx = X − w/2 and cy = Y − h/2.
//! 3. **`Camera:PerspectiveFocalLength`** in millimetres with `PerspectiveDistortion` and
//!    `PrincipalPoint` (mm): it needs the pixel size of the focal-plane resolution, else it is
//!    not usable. The distortion is R1, R2, R3 (k1 to k3) and T1, T2. With the Brown form of the
//!    tag document, T2 multiplies r² + 2x² (our p1) and T1 multiplies 2xy (our p2).
//!
//! Each is a provisional start, never fixed (plans/fv/sparse.md §5.1, LC-012). Commercial
//! photogrammetry software reads only DewarpData (FE-016); the other two are a better start than
//! the Exif rules.
//!
//! # Attitude ([`Attitude`])
//!
//! The first group present, in this order (FE-019): DJI gimbal angles, DJI flight angles, the
//! `Camera:` yaw, pitch, and roll, then the Exif GPSImgDirection as yaw with pitch and roll 0.
//! The angles are stored in degrees as written; their conversion to a rotation is M3's.
//!
//! # Position accuracy ([`PositionAccuracy`])
//!
//! DJI RTK standard deviations when all three are above 0, else the `Camera:` XY and Z accuracy
//! (FE-020). Ingest uses them only when the user turns `xmp_accuracy` on.

use parallaxcraft_types::sensor::FrameTerms;
use serde::{Deserialize, Serialize};

use crate::PixelLayout;

const DJI: craft_metadata::XmpNamespace<'static> =
    craft_metadata::XmpNamespace { prefix: "drone-dji", uri: "http://www.dji.com/drone-dji/1.0/" };
const CAMERA: craft_metadata::XmpNamespace<'static> =
    craft_metadata::XmpNamespace { prefix: "Camera", uri: "http://pix4d.com/camera/1.0/" };

/// A full start calibration from metadata, as the file states it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tag", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetadataCalibration {
    /// DJI DewarpData with DewarpFlag 0: the nine numbers in the order of the file.
    DjiDewarpData { values: [f64; 9] },
    /// DJI CalibratedFocalLength (pixels) and CalibratedOpticalCenterX, Y (pixels from the
    /// top-left corner), when stated.
    DjiCalibrated { f_px: f64, centre_px: Option<[f64; 2]> },
    /// `Camera:PerspectiveFocalLength` (mm), `PrincipalPoint` (mm from the top-left corner) when
    /// stated, and `PerspectiveDistortion` (R1, R2, R3, T1, T2; missing values are 0).
    CameraPerspective { f_mm: f64, centre_mm: Option<[f64; 2]>, distortion: [f64; 5] },
}

impl MetadataCalibration {
    /// The terms of our frame model in the stored grid of `layout`; `pixel_mm` is the pixel
    /// size of the focal-plane resolution (x, y) when known. An error says why the calibration
    /// cannot be used (no pixel size, a value that is not finite, f not positive).
    pub fn terms(&self, layout: PixelLayout, pixel_mm: Option<[f64; 2]>) -> Result<FrameTerms, String> {
        let (w, h) = (f64::from(layout.width), f64::from(layout.height));
        let terms = match self {
            MetadataCalibration::DjiDewarpData { values: v } => FrameTerms {
                f: v[1],
                cx: v[2],
                cy: v[3],
                k1: v[4],
                k2: v[5],
                p2: v[6],
                p1: v[7],
                k3: v[8],
                ..FrameTerms::default()
            },
            MetadataCalibration::DjiCalibrated { f_px, centre_px } => {
                let [cx, cy] = centre_px.map_or([0.0, 0.0], |[x, y]| [x - w / 2.0, y - h / 2.0]);
                FrameTerms { f: *f_px, cx, cy, ..FrameTerms::default() }
            }
            MetadataCalibration::CameraPerspective { f_mm, centre_mm, distortion: d } => {
                let [px, py] = pixel_mm.ok_or("Camera:PerspectiveFocalLength needs the pixel size")?;
                let [cx, cy] = centre_mm.map_or([0.0, 0.0], |[x, y]| [x / px - w / 2.0, y / py - h / 2.0]);
                FrameTerms {
                    f: f_mm / py,
                    b1: f_mm / px - f_mm / py,
                    cx,
                    cy,
                    k1: d[0],
                    k2: d[1],
                    k3: d[2],
                    p2: d[3],
                    p1: d[4],
                    ..FrameTerms::default()
                }
            }
        };
        if !terms.to_array().iter().all(|t| t.is_finite()) {
            return Err("the metadata calibration has a value that is not finite".into());
        }
        if terms.f <= 0.0 || terms.f + terms.b1 <= 0.0 {
            return Err(format!("the metadata calibration has the focal length {} px", terms.f));
        }
        Ok(terms)
    }
}

/// The group an attitude came from, in the order of precedence (FE-019).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttitudeSource {
    DjiGimbal,
    DjiFlight,
    Camera,
    GpsImgDirection,
}

/// A camera attitude as the file states it, in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attitude {
    pub source: AttitudeSource,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
}

/// Where a position accuracy came from (FE-020).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccuracySource {
    /// DJI RTK standard deviations.
    DjiRtk,
    /// `Camera:GPSXYAccuracy` and `GPSZAccuracy`.
    Camera,
}

/// The accuracy of the capture position, standard deviations in metres: east, north, up.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionAccuracy {
    pub source: AccuracySource,
    pub std_m: [f64; 3],
}

/// What the XMP packet of a file gives.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XmpFacts {
    pub calibration: Option<MetadataCalibration>,
    pub attitude: Option<Attitude>,
    pub accuracy: Option<PositionAccuracy>,
    /// The DJI position: latitude, longitude (degrees) and the absolute altitude (m).
    pub dji_position: Option<(f64, f64, Option<f64>)>,
}

/// The first value of a property, as a number. DJI writes `+12.30`.
fn number(x: &craft_metadata::XmpData, key: &str) -> Option<f64> {
    x.properties.get(key)?.first()?.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Numbers of a comma-separated property.
fn numbers(text: &str) -> Option<Vec<f64>> {
    text.split(',').map(|v| v.trim().parse::<f64>().ok().filter(|v| v.is_finite())).collect()
}

fn three(x: &craft_metadata::XmpData, keys: [&str; 3]) -> Option<[f64; 3]> {
    Some([number(x, keys[0])?, number(x, keys[1])?, number(x, keys[2])?])
}

/// Reads the XMP facts of a parsed packet; `gps_img_direction` is the Exif GPSImgDirection.
pub fn facts(x: &craft_metadata::XmpData, gps_img_direction: Option<f64>) -> XmpFacts {
    let text = |key: &str| x.properties.get(key).and_then(|v| v.first()).map(|s| s.trim().to_string());
    let dewarp = (number(x, "drone-dji:DewarpFlag") == Some(0.0))
        .then(|| text("drone-dji:DewarpData"))
        .flatten()
        .and_then(|d| {
            // `date;v1,...,v9`; a packet without the date is read as the numbers alone.
            let values = d.rsplit_once(';').map_or(d.as_str(), |(_, v)| v);
            <[f64; 9]>::try_from(numbers(values)?).ok()
        })
        .map(|values| MetadataCalibration::DjiDewarpData { values });
    let calibrated = number(x, "drone-dji:CalibratedFocalLength").filter(|f| *f > 0.0).map(|f_px| {
        let centre = number(x, "drone-dji:CalibratedOpticalCenterX")
            .zip(number(x, "drone-dji:CalibratedOpticalCenterY"))
            .map(|(a, b)| [a, b]);
        MetadataCalibration::DjiCalibrated { f_px, centre_px: centre }
    });
    let perspective = number(x, "Camera:PerspectiveFocalLength").filter(|f| *f > 0.0).and_then(|f_mm| {
        let centre_mm = match text("Camera:PrincipalPoint") {
            Some(t) => Some(<[f64; 2]>::try_from(numbers(&t)?).ok()?),
            None => None,
        };
        let mut distortion = [0.0; 5];
        if let Some(t) = text("Camera:PerspectiveDistortion") {
            let d = numbers(&t)?;
            if d.len() > 5 {
                return None;
            }
            distortion[..d.len()].copy_from_slice(&d);
        }
        Some(MetadataCalibration::CameraPerspective { f_mm, centre_mm, distortion })
    });
    let attitude = [
        (
            AttitudeSource::DjiGimbal,
            ["drone-dji:GimbalYawDegree", "drone-dji:GimbalPitchDegree", "drone-dji:GimbalRollDegree"],
        ),
        (
            AttitudeSource::DjiFlight,
            ["drone-dji:FlightYawDegree", "drone-dji:FlightPitchDegree", "drone-dji:FlightRollDegree"],
        ),
        (AttitudeSource::Camera, ["Camera:Yaw", "Camera:Pitch", "Camera:Roll"]),
    ]
    .into_iter()
    .find_map(|(source, keys)| three(x, keys).map(|[yaw, pitch, roll]| Attitude { source, yaw, pitch, roll }))
    .or_else(|| {
        gps_img_direction.filter(|d| d.is_finite()).map(|yaw| Attitude {
            source: AttitudeSource::GpsImgDirection,
            yaw,
            pitch: 0.0,
            roll: 0.0,
        })
    });
    let rtk = three(x, ["drone-dji:RtkStdLon", "drone-dji:RtkStdLat", "drone-dji:RtkStdHgt"])
        .filter(|s| s.iter().all(|v| *v > 0.0))
        .map(|std_m| PositionAccuracy { source: AccuracySource::DjiRtk, std_m });
    let camera = number(x, "Camera:GPSXYAccuracy")
        .zip(number(x, "Camera:GPSZAccuracy"))
        .filter(|(xy, z)| *xy > 0.0 && *z > 0.0)
        .map(|(xy, z)| PositionAccuracy { source: AccuracySource::Camera, std_m: [xy, xy, z] });
    let longitude = number(x, "drone-dji:GpsLongitude").or_else(|| number(x, "drone-dji:GpsLongtitude"));
    let dji_position = number(x, "drone-dji:GpsLatitude")
        .zip(longitude)
        .map(|(lat, lon)| (lat, lon, number(x, "drone-dji:AbsoluteAltitude")));
    XmpFacts {
        calibration: dewarp.or(calibrated).or(perspective),
        attitude,
        accuracy: rtk.or(camera),
        dji_position,
    }
}

/// Parses an XMP packet with the maker namespaces; `None` when it is not XMP.
pub fn parse(packet: &str) -> Option<craft_metadata::XmpData> {
    craft_metadata::parse_xmp_with(packet, &[DJI, CAMERA]).ok()
}
