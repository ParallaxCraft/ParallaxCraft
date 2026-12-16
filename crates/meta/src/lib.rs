#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Capture metadata from Exif (plans/fv/sparse.md §5.1, rows "Metadata", "Sensor groups",
//! "Start values"), and what ingest makes of it: the start values of a sensor ([`start`]) and
//! the sensor key ([`sensor_key`]).
//!
//! The Exif and container parsing is `craft-metadata` and `craft-tiff` (CIPA DC-008 Exif 2.32;
//! ISO 16684-1 XMP). The text fields (make, model, serial numbers, lens) and the orientation
//! come from `craft-metadata`; the numbers of the start rules are read as the stored Exif
//! rationals from the Exif IFD, so that no rounded decimal is ever a key.
//!
//! - The Exif orientation is stored and never applied to pixels (plans/plan.md §3.8): one camera
//!   held upright and level keeps one sensor and one calibration.
//! - Missing or unreadable metadata gives `None`, never a guess. A value of zero in a focal
//!   length tag means "unknown" (Exif) and gives `None`.
//! - The capture time and the GNSS position are recorded as stored, for pair selection by order
//!   and by position (plans/fv/sparse.md §5.3, M1-04): [`CaptureTime`], [`GpsPosition`]. They
//!   are not observations (section 5.7 reads positions in M1-01 and M3).
//! - XMP ([`xmp`], M1-01): the full start calibration of the metadata (DJI DewarpData, the DJI
//!   calibrated focal length and optical centre, `Camera:PerspectiveFocalLength`), the camera
//!   attitude with its precedence, the position accuracy, and the DJI position when Exif has
//!   none (FE-018). The GPS rules (south and west negate, altitude reference 1 negates) are
//!   `craft-metadata`'s; a position of exactly (0, 0) is kept but is not a position
//!   ([`GpsPosition::is_position`]).
//! - Aperture, ISO, exposure, and lens make change no start value (LC-010).

pub mod gravity;
pub mod start;
pub mod xmp;

use craft_tiff::Value;
use parallaxcraft_types::sensor::SensorKey;
use serde::{Deserialize, Serialize};

/// Exif tags that the start rules read (CIPA DC-008, Exif IFD).
mod tag {
    pub const FOCAL_LENGTH: u16 = 0x920A;
    pub const FOCAL_PLANE_X_RESOLUTION: u16 = 0xA20E;
    pub const FOCAL_PLANE_Y_RESOLUTION: u16 = 0xA20F;
    pub const FOCAL_PLANE_RESOLUTION_UNIT: u16 = 0xA210;
    pub const DIGITAL_ZOOM_RATIO: u16 = 0xA404;
    pub const FOCAL_LENGTH_IN_35MM_FILM: u16 = 0xA405;
    /// GPSImgDirection (GPS IFD).
    pub const GPS_IMG_DIRECTION: u16 = 0x0011;
}

/// The Exif orientation code (1 to 8, CIPA DC-008 tag 0x0112). 1 when the file has none or an
/// invalid value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExifOrientation(pub u8);

impl ExifOrientation {
    /// Orientation 1: the stored grid is the display grid.
    pub const NORMAL: Self = Self(1);

    /// Whether the display swaps width and height (codes 5 to 8).
    pub fn swaps_axes(self) -> bool {
        (5..=8).contains(&self.0)
    }

    /// The down direction of the photo as it is shown, in the camera frame of the stored grid (x
    /// right, y down, z forward): the stored column 0 is the shown top for codes 5 and 6, and so on
    /// (CIPA DC-008, tag 0x0112). An invalid code counts as 1.
    pub fn shown_down(self) -> [f64; 3] {
        match self.0 {
            3 | 4 => [0.0, -1.0, 0.0],
            5 | 6 => [1.0, 0.0, 0.0],
            7 | 8 => [-1.0, 0.0, 0.0],
            _ => [0.0, 1.0, 0.0],
        }
    }

    /// The right-hand direction of the photo as it is shown, in the camera frame of the stored
    /// grid (see [`shown_down`](Self::shown_down)); mirrored codes give the mirrored direction.
    pub fn shown_right(self) -> [f64; 3] {
        match self.0 {
            2 | 3 => [-1.0, 0.0, 0.0],
            5 | 8 => [0.0, 1.0, 0.0],
            6 | 7 => [0.0, -1.0, 0.0],
            _ => [1.0, 0.0, 0.0],
        }
    }
}

/// An unsigned Exif rational (type RATIONAL) in reduced form, with a denominator that is not
/// zero. Two encodings of one value (52/1 and 520/10) are one `Rational`, and its [`value`]
/// is the correctly rounded quotient, so equal rationals give equal bits.
///
/// [`value`]: Rational::value
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "[u32; 2]", into = "[u32; 2]")]
pub struct Rational {
    num: u32,
    den: u32,
}

impl Rational {
    /// The reduced rational `num / den`; `None` when `den` is 0.
    pub fn new(num: u32, den: u32) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (mut a, mut b) = (num, den);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Some(Self { num: num / a, den: den / a })
    }

    pub fn num(self) -> u32 {
        self.num
    }

    pub fn den(self) -> u32 {
        self.den
    }

    /// The correctly rounded quotient.
    pub fn value(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }
}

impl TryFrom<[u32; 2]> for Rational {
    type Error = String;
    fn try_from([num, den]: [u32; 2]) -> Result<Self, Self::Error> {
        let r = Rational::new(num, den).ok_or("a rational with denominator 0")?;
        if (r.num, r.den) != (num, den) {
            return Err(format!("the rational {num}/{den} is not reduced"));
        }
        Ok(r)
    }
}

impl From<Rational> for [u32; 2] {
    fn from(r: Rational) -> Self {
        [r.num, r.den]
    }
}

/// The capture metadata that ingest records for one image.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureMetadata {
    pub orientation: ExifOrientation,
    pub make: Option<String>,
    pub model: Option<String>,
    pub body_serial: Option<String>,
    pub lens_make: Option<String>,
    pub lens_model: Option<String>,
    pub lens_serial: Option<String>,
    /// FocalLength (0x920A), millimetres: the focal length of the lens, without digital zoom.
    pub focal_length: Option<Rational>,
    /// FocalLengthIn35mmFilm (0xA405), millimetres.
    pub focal_length_35mm: Option<u32>,
    /// FocalPlaneXResolution (0xA20E): pixels per resolution unit, along the image width.
    pub focal_plane_x_resolution: Option<Rational>,
    /// FocalPlaneYResolution (0xA20F): pixels per resolution unit, along the image height.
    pub focal_plane_y_resolution: Option<Rational>,
    /// FocalPlaneResolutionUnit (0xA210), as stored.
    pub focal_plane_unit: Option<u16>,
    /// DigitalZoomRatio (0xA404), as stored (0 included).
    pub digital_zoom: Option<Rational>,
    /// The capture time: DateTimeOriginal, else DateTimeDigitized, else DateTime, each with its
    /// sub-seconds and offset tags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_time: Option<CaptureTime>,
    /// The GNSS position of the GPS tags (or of their XMP form, or of the DJI XMP position
    /// when Exif has none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gps: Option<GpsPosition>,
    /// A full start calibration from XMP ([`xmp`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<xmp::MetadataCalibration>,
    /// The camera attitude of the first group present ([`xmp`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attitude: Option<xmp::Attitude>,
    /// The position accuracy from XMP ([`xmp`]); ingest keeps it only with `xmp_accuracy` on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accuracy: Option<xmp::PositionAccuracy>,
    /// The direction of gravity that the camera stored, in the camera frame of the stored grid
    /// ([`gravity`]): the automatic up of the model frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravity: Option<gravity::Gravity>,
}

/// A capture time as the camera recorded it: a civil date and time, the sub-seconds in
/// milliseconds, and the offset from UTC in minutes when the file states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaptureTime {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub millis: u16,
    pub offset_minutes: Option<i16>,
}

impl CaptureTime {
    /// Milliseconds since 1970-01-01 of the civil time, less the offset when it is known: a key
    /// that orders the images of one camera body (whose offset is stated in all or none).
    pub fn order_ms(self) -> i64 {
        // Days from the civil date (the proleptic Gregorian calendar; H. Hinnant's algorithm).
        let (m, d) = (i64::from(self.month), i64::from(self.day));
        let y = i64::from(self.year) - i64::from(m <= 2);
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        let seconds = days * 86_400
            + i64::from(self.hour) * 3600
            + i64::from(self.minute) * 60
            + i64::from(self.second)
            - i64::from(self.offset_minutes.unwrap_or(0)) * 60;
        seconds * 1000 + i64::from(self.millis)
    }
}

/// A GNSS position as stored: latitude and longitude in nanodegrees (about 0.1 mm), the
/// altitude in millimetres above sea level (Exif GPSAltitude with its reference), when stored.
/// Integers, so that the record compares exactly and its text has one form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpsPosition {
    pub latitude_nanodeg: i64,
    pub longitude_nanodeg: i64,
    pub altitude_mm: Option<i64>,
}

impl GpsPosition {
    /// From degrees and metres; `None` for a value that is not finite or out of range.
    pub fn of_degrees(latitude: f64, longitude: f64, altitude: Option<f64>) -> Option<Self> {
        let ok = latitude.is_finite()
            && longitude.is_finite()
            && (-90.0..=90.0).contains(&latitude)
            && (-180.0..=180.0).contains(&longitude);
        // An altitude beyond 100 km is no capture altitude: it is left out, the position kept.
        let altitude_mm =
            altitude.filter(|a| a.is_finite() && a.abs() <= 1e5).map(|a| (a * 1000.0).round() as i64);
        ok.then(|| Self {
            latitude_nanodeg: (latitude * 1e9).round() as i64,
            longitude_nanodeg: (longitude * 1e9).round() as i64,
            altitude_mm,
        })
    }

    pub fn latitude(self) -> f64 {
        self.latitude_nanodeg as f64 / 1e9
    }

    pub fn longitude(self) -> f64 {
        self.longitude_nanodeg as f64 / 1e9
    }

    /// Metres above sea level.
    pub fn altitude(self) -> Option<f64> {
        self.altitude_mm.map(|a| a as f64 / 1000.0)
    }

    /// False for exactly (0, 0): a receiver with no fix writes it, so it is kept as stored but
    /// is not a position (FE-018).
    pub fn is_position(self) -> bool {
        (self.latitude_nanodeg, self.longitude_nanodeg) != (0, 0)
    }
}

/// A digital zoom within this share of 1 is no zoom (owner decision pxc-t1x, 2026-12-06): it
/// neither splits a sensor group nor enters the start values.
pub const ZOOM_TOLERANCE: f64 = 0.005;

impl CaptureMetadata {
    /// The digital zoom that acts: `None` when the tag is missing, 0 (no zoom was used), or
    /// within [`ZOOM_TOLERANCE`] of 1 (the same as none).
    pub fn effective_zoom(&self) -> Option<Rational> {
        self.digital_zoom.filter(|z| z.num != 0 && (z.value() - 1.0).abs() > ZOOM_TOLERANCE)
    }

    /// The length of one focal-plane resolution unit in millimetres: 2 inch, 3 cm, 4 mm, 5 µm;
    /// a missing unit or 1 ("no absolute unit") counts as inch. `None` for any other code.
    pub fn focal_plane_unit_mm(&self) -> Option<f64> {
        match self.focal_plane_unit {
            None | Some(1 | 2) => Some(25.4),
            Some(3) => Some(10.0),
            Some(4) => Some(1.0),
            Some(5) => Some(0.001),
            Some(_) => None,
        }
    }

    /// The pixel size from the focal-plane resolutions, in millimetres, x and y, when both
    /// resolutions and a known unit exist.
    pub fn focal_plane_pixel_mm(&self) -> Option<[f64; 2]> {
        let unit = self.focal_plane_unit_mm()?;
        let x = self.focal_plane_x_resolution.filter(|r| r.num != 0)?;
        let y = self.focal_plane_y_resolution.filter(|r| r.num != 0)?;
        Some([unit / x.value(), unit / y.value()])
    }
}

/// The first value of `tag` in `ifd` as a rational (stored type RATIONAL only).
fn rational(ifd: Option<&craft_tiff::Ifd>, tag: u16) -> Option<Rational> {
    match ifd?.value(tag)? {
        Value::Rational(v) => v.first().and_then(|(n, d)| Rational::new(*n, *d)),
        _ => None,
    }
}

/// Reads the capture metadata of a whole file. Metadata that is missing or cannot be read
/// gives `None` fields, never a guess.
pub fn read(bytes: &[u8]) -> CaptureMetadata {
    let m = craft_metadata::extract(bytes);
    let orientation = m
        .orientation
        .map(|o| ExifOrientation(u8::try_from(o.to_exif()).unwrap_or(1)))
        .filter(|o| (1..=8).contains(&o.0))
        .unwrap_or(ExifOrientation::NORMAL);
    let embedded = craft_metadata::embedded(bytes);
    let tiff = embedded.exif.as_deref().and_then(|b| craft_tiff::Tiff::parse(b).ok());
    let exif = tiff.as_ref().and_then(|t| t.ifds.first()).and_then(|i| i.exif.as_deref());
    let gps_ifd = tiff.as_ref().and_then(|t| t.ifds.first()).and_then(|i| i.gps.as_deref());
    let integer = |tag: u16| exif.and_then(|i| i.u32(tag));
    let direction = rational(gps_ifd, tag::GPS_IMG_DIRECTION).map(Rational::value);
    let facts = embedded
        .xmp
        .as_deref()
        .and_then(xmp::parse)
        .map(|x| xmp::facts(&x, direction))
        .unwrap_or_else(|| xmp::facts(&craft_metadata::XmpData::default(), direction));
    let gps = m
        .gps
        .and_then(|g| GpsPosition::of_degrees(g.latitude, g.longitude, g.altitude))
        .or_else(|| facts.dji_position.and_then(|(lat, lon, alt)| GpsPosition::of_degrees(lat, lon, alt)));
    let gravity = gravity::read(&gravity::Sources {
        bytes,
        tiff: embedded.exif.as_deref().zip(tiff.as_ref().and_then(|t| t.ifds.first())),
        make: m.make.as_deref(),
        model: m.model.as_deref(),
        lens_model: m.lens_model.as_deref(),
        attitude: facts.attitude.as_ref(),
        orientation,
    });
    CaptureMetadata {
        orientation,
        make: m.make,
        model: m.model,
        body_serial: m.serial_number,
        lens_make: m.lens_make,
        lens_model: m.lens_model,
        lens_serial: m.lens_serial_number,
        focal_length: rational(exif, tag::FOCAL_LENGTH).filter(|r| r.num != 0),
        focal_length_35mm: integer(tag::FOCAL_LENGTH_IN_35MM_FILM).filter(|v| *v != 0),
        focal_plane_x_resolution: rational(exif, tag::FOCAL_PLANE_X_RESOLUTION),
        focal_plane_y_resolution: rational(exif, tag::FOCAL_PLANE_Y_RESOLUTION),
        focal_plane_unit: integer(tag::FOCAL_PLANE_RESOLUTION_UNIT).and_then(|v| u16::try_from(v).ok()),
        digital_zoom: rational(exif, tag::DIGITAL_ZOOM_RATIO),
        capture_time: m.capture_time.filter(|t| t.precision.is_full()).map(|t| CaptureTime {
            year: t.year,
            month: t.month,
            day: t.day,
            hour: t.hour,
            minute: t.minute,
            second: t.second,
            millis: t.millis,
            offset_minutes: t.offset_minutes,
        }),
        gps,
        calibration: facts.calibration,
        attitude: facts.attitude,
        accuracy: facts.accuracy,
        gravity,
    }
}

/// The pixel layout of an image, as its decoded frame header gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelLayout {
    pub width: u32,
    pub height: u32,
    pub bands: u8,
    pub bit_depth: u8,
}

/// The sensor key of an image (plans/fv/sparse.md §5.1 "Sensor groups"): make, model, body
/// serial, lens serial, lens model, the stored-grid size, band count, bit depth, and the focal
/// length, 35 mm equivalent, pixel size, and digital zoom from metadata where they exist. The
/// numbers come from reduced rationals and integers, so two encodings of one value never split
/// a sensor. The one tolerance is on the digital zoom: a zoom within [`ZOOM_TOLERANCE`] of 1 is
/// no zoom (pxc-t1x); a zoom step beyond it gives its own sensor. An image with no focal
/// length is keyed without one. The full start calibration of the metadata, in the terms of our
/// frame model, is part of the key, so two different calibrations never share a sensor.
pub fn sensor_key(meta: &CaptureMetadata, layout: PixelLayout) -> SensorKey {
    SensorKey {
        make: meta.make.clone(),
        model: meta.model.clone(),
        body_serial: meta.body_serial.clone(),
        lens_serial: meta.lens_serial.clone(),
        lens_model: meta.lens_model.clone(),
        width: layout.width,
        height: layout.height,
        band_count: layout.bands,
        bit_depth: layout.bit_depth,
        focal_length_mm: meta.focal_length.map(Rational::value),
        focal_length_35mm: meta.focal_length_35mm.map(f64::from),
        pixel_size_mm: meta.focal_plane_pixel_mm(),
        digital_zoom: meta.effective_zoom().map(Rational::value),
        start_calibration: meta
            .calibration
            .as_ref()
            .and_then(|c| c.terms(layout, meta.focal_plane_pixel_mm()).ok()),
    }
}
