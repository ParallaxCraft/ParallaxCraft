//! The direction of gravity that a camera stored with a photo (pxc-gx1b): the automatic up of the
//! model frame (C4, plans/fv/sparse.md §5.5 "Work volume and model frame after orientation").
//!
//! The direction is given in the camera frame of the stored pixel grid (x right, y down, z
//! forward: `docs/conventions.md`), as the unit vector that points down. The first source of
//! this list that the file holds gives it.
//!
//! # Gravity vectors
//!
//! Two sources store the vector itself, each with its axes measured against the solved cameras of
//! a reference run (the directions rotated into the scene by the camera rotations agree; any other
//! axis order or sign does not):
//!
//! - **GoPro** (HERO8 and later): the GPMF record `GRAV` in the APP6 segment `GoPro\0` of the
//!   JPEG, three big-endian `f32`, already the down direction in our camera frame. gopro-415
//!   (HERO12, 415 photos): within 0.57° of their mean (median), 1.15° at most. The record is
//!   used only when the image orientation record `IORI` is absent or the identity: a photo that
//!   the camera turned (auto-rotation upside down) has its pixels turned against the body, and
//!   no photo set shows which frame `GRAV` is in then.
//! - **Apple** (iPhone, iPad): the maker note tag `0x0008` (three signed rationals, in g), in the
//!   frame of the device; for the back camera down is `−(a_y, a_x, a_z)` in our camera frame.
//!   phone-28 (iPhone 16, 27 photos): within 0.87° (median), 1.67° at most. Only for a lens
//!   whose model names the back camera; the front camera's axes were never measured.
//!
//! A vector that is not finite, or whose length is far from 1 g ([`MIN_LENGTH`], [`MAX_LENGTH`]:
//! the camera was being accelerated), gives no direction.
//!
//! # Electronic levels and gimbal angles (pxc-lu0g)
//!
//! Other cameras store the reading of their electronic level: the roll of the body (clockwise as
//! seen from behind, so that its right side goes down) and its pitch (the view above the horizon),
//! in degrees. Down is then [`down_of_level`]: `(cos p sin r, cos p cos r, −sin p)`, the roll taken
//! about the tilted view (a level shows the horizon's slope in the frame) and the pitch as the
//! height of the view. The tags, their units and the sense of their angles are those of the public
//! ExifTool tag tables (all of them "degrees of clockwise camera rotation" and "of upward camera
//! tilt"); each stored encoding was fitted on CC0 raw samples of raw.pixls.us against those values,
//! the sign of the pitch checked on the photos (a canopy above, a table below, a drone's oblique
//! view), and the sign of the roll on a Panasonic photo held upright, whose roll of −89.7° and Exif
//! orientation 8 (written by the camera) agree. The other brands' roll is in the sense of the tag
//! tables, with the decoded values equal to theirs:
//!
//! - **Canon** (maker note tag `0x4059`, LevelInfo, 32-bit values; EOS R5 Mark II and later): roll
//!   `−v[4]/10`, pitch `v[5]/10`, each turned into ±180°.
//! - **Panasonic** (maker note tags `0x0090`, `0x0091`, signed 16-bit; 42 bodies of the G, GH, GX,
//!   S, FZ, TZ and LX lines): roll `v/10`, pitch `−v/10`, the roll counted from the body's upright
//!   position however the camera turned its photo.
//! - **Pentax** (maker note tag `0x022B`, LevelInfo): roll `−b[1]/2`, pitch `−b[2]/2` (signed
//!   bytes; K-5, K-1, KP); on the K-3 Mark III roll `−s[3]/2`, pitch `−s[5]/2` (signed 16-bit,
//!   little-endian, at those byte offsets). Only while its level orientation is the normal one
//!   (`b[0] & 0x0F` = 1, on the K-3 Mark III `b[1]` = 0): the angles of a turned body count from
//!   the turned frame, and a reading off the level's range is flagged there.
//! - **DJI** (XMP `drone-dji:GimbalRollDegree`, `GimbalPitchDegree`): the camera on its gimbal, in
//!   the aviation sense (a pitch of −90° looks straight down; a positive roll lowers the right side).
//! - **Parrot** (XMP `Camera:Roll`, `Camera:Pitch`; Bebop, Bebop 2, Anafi): the same aviation sense
//!   as DJI. Checked on the raw.pixls.us samples (CC0): Bebop 2 (pitch +27.3°, roll 3.1°; the
//!   photo looks up at the sky over a horizon below its centre), Bebop Drone (0.05°, 0.10°) and
//!   Anafi (−0.01°, −0.00°; also `drone-parrot:CameraPitchDegree`), both level views.
//!
//! A roll and a pitch of exactly 0 are no reading: bodies without a level write them so (Panasonic
//! FZ45, FZ80, FZ82, FZ83, Pentax K-01 samples, every photo).
//!
//! - **Olympus and OM System** (maker note sub-IFD `0x2020`, tags `0x0903` roll and `0x0904`
//!   pitch, signed 16-bit tenths of a degree, each followed by a flag): roll `−v/10`, pitch `v/10`
//!   (OM-1, OM-1 Mark II, OM-5, OM-3, OM-5 Mark II, TG-7, E-M5 Mark III samples: roll within ±3°,
//!   pitch within ±4°, all held about level, so these two signs rest on the tag tables).
//! - **Fujifilm** (maker note `0x144D`, the roll, a signed rational; Exif `0x9405`, the camera
//!   elevation angle, degrees above the horizon, a signed rational; X-T30 III, X-E5, GFX100RF,
//!   GFX100S II, X-M5 samples): roll as stored (0 when absent), pitch as stored. Checked on a
//!   GFX100RF photo of pavement and a hedge at −38.6°: it looks steeply down. A body that writes
//!   no elevation gives no reading.
//!
//! Not read: Nikon keeps its level (OrientationInfo) inside the encrypted ShotInfo block; Sony
//! stores only the quarter turn of the body; Olympus bodies without the sub-IFD values (older
//! ones) give nothing.
//!
//! # A check by the Exif orientation
//!
//! A camera that turns its photos (Exif orientation) knows roughly where down is. A direction
//! more than [`ORIENTATION_LIMIT_DEG`] from the down of the photo as it is shown (both in the
//! plane of the image) is dropped: a wrong sign or axis there is far off, while a photo turned
//! by the photographer's own hand stays within it. A view within [`STEEP_DEG`] of straight up or
//! down is not checked: its orientation means little.
//!
//! The APP6 walk and the GPMF records are read here, the maker notes through `craft-tiff`'s maker
//! note locator and IFD parser. Generic camera attitude belongs in `craft-metadata` once it reads
//! maker-note levels (it has no structured attitude at the workspace's craft-libs rev).

use serde::{Deserialize, Serialize};

use crate::ExifOrientation;

/// The shortest stored vector that is read as gravity, as a share of 1 g.
pub const MIN_LENGTH: f64 = 0.5;
/// The longest stored vector that is read as gravity, as a share of 1 g.
pub const MAX_LENGTH: f64 = 2.0;
/// An `IORI` quaternion is the identity when its `|w|` is within this of 1.
const IDENTITY_TOLERANCE: f64 = 1e-3;
/// The deepest nesting of GPMF containers that is walked.
const MAX_DEPTH: usize = 4;
/// A direction further than this from the down of the photo as it is shown is dropped, in
/// degrees (module document).
pub const ORIENTATION_LIMIT_DEG: f64 = 135.0;
/// A view this close to straight up or down, in degrees, is not checked by its orientation.
pub const STEEP_DEG: f64 = 30.0;

/// Where a gravity direction came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GravitySource {
    /// The GPMF record `GRAV` of a GoPro photo.
    GoPro,
    /// The acceleration vector of an Apple maker note.
    Apple,
    /// The electronic level of a Canon maker note.
    Canon,
    /// The electronic level of a Panasonic maker note.
    Panasonic,
    /// The electronic level of a Pentax maker note.
    Pentax,
    /// The roll and pitch of an Olympus or OM System maker note.
    Olympus,
    /// The roll of a Fujifilm maker note and the camera elevation angle of its Exif.
    Fujifilm,
    /// The gimbal angles of the DJI XMP.
    DjiGimbal,
    /// The camera attitude of a Parrot XMP (`Camera:Roll`, `Camera:Pitch`).
    Parrot,
}

/// The direction of gravity when the photo was taken, in the camera frame of the stored pixel
/// grid (x right, y down, z forward): a unit vector that points down.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gravity {
    pub source: GravitySource,
    pub down: [f64; 3],
}

impl Gravity {
    /// A direction from a stored vector in the camera frame: `None` when it is not finite or its
    /// length is outside [`MIN_LENGTH`] to [`MAX_LENGTH`].
    pub fn of_vector(source: GravitySource, v: [f64; 3]) -> Option<Self> {
        let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        (length.is_finite() && (MIN_LENGTH..=MAX_LENGTH).contains(&length))
            .then(|| Self { source, down: v.map(|c| c / length) })
    }

    /// A direction from a level reading in degrees ([`down_of_level`]): `None` when an angle is
    /// not finite, the pitch is beyond ±90°, or both are exactly 0 (no reading, module document).
    pub fn of_level(source: GravitySource, roll_deg: f64, pitch_deg: f64) -> Option<Self> {
        let unread = roll_deg == 0.0 && pitch_deg == 0.0 && source != GravitySource::DjiGimbal;
        (!unread && roll_deg.is_finite() && pitch_deg.is_finite() && pitch_deg.abs() <= 90.0)
            .then(|| Self { source, down: down_of_level(roll_deg, pitch_deg) })
    }

    /// Whether the direction agrees with the down of the photo as it is shown (module document,
    /// "A check by the Exif orientation").
    pub fn agrees_with(&self, orientation: ExifOrientation) -> bool {
        let [x, y, z] = self.down;
        if z.abs() >= STEEP_DEG.to_radians().cos() {
            return true;
        }
        let [sx, sy, _] = orientation.shown_down();
        let cos = (x * sx + y * sy) / x.hypot(y);
        cos >= ORIENTATION_LIMIT_DEG.to_radians().cos()
    }
}

/// Down in the camera frame of a body with the roll `roll_deg` (clockwise as seen from behind)
/// and the pitch `pitch_deg` (the view above the horizon): `(cos p sin r, cos p cos r, −sin p)`.
pub fn down_of_level(roll_deg: f64, pitch_deg: f64) -> [f64; 3] {
    let (r, p) = (roll_deg.to_radians(), pitch_deg.to_radians());
    [p.cos() * r.sin(), p.cos() * r.cos(), -p.sin()]
}

/// What the gravity of a file is read from.
#[derive(Clone, Copy, Debug)]
pub struct Sources<'a> {
    /// The whole file.
    pub bytes: &'a [u8],
    /// The TIFF stream of the Exif block (the offsets of its maker note count from its start) and
    /// its first IFD, with the Exif IFD as its child.
    pub tiff: Option<(&'a [u8], &'a craft_tiff::Ifd)>,
    pub make: Option<&'a str>,
    pub model: Option<&'a str>,
    pub lens_model: Option<&'a str>,
    /// The camera attitude of the XMP.
    pub attitude: Option<&'a crate::xmp::Attitude>,
    pub orientation: ExifOrientation,
}

/// The gravity of a file: the first source of the module document that it holds, when the Exif
/// orientation does not contradict it.
pub fn read(s: &Sources<'_>) -> Option<Gravity> {
    let exif = s.tiff.and_then(|(_, ifd0)| ifd0.exif.as_deref());
    let found = gopro(s.bytes)
        .or_else(|| apple(exif?, s.lens_model?))
        .or_else(|| {
            let (tiff, ifd0) = s.tiff?;
            let note = maker_note(tiff, ifd0, s.make?)?;
            level_of_note(&note, s.make?, s.model.unwrap_or(""))
                .or_else(|| olympus_level(tiff, &note))
                .or_else(|| fujifilm_level(&note, ifd0.exif.as_deref()?))
        })
        .or_else(|| dji(s.attitude?))
        .or_else(|| parrot(s.make?, s.attitude?))?;
    found.agrees_with(s.orientation).then_some(found)
}

/// The DJI gimbal angles of the XMP (module document). All three angles exactly 0 is no reading:
/// cameras without a gimbal write them so (an Osmo Action sample).
fn dji(a: &crate::xmp::Attitude) -> Option<Gravity> {
    let unread = [a.yaw, a.pitch, a.roll].iter().all(|v| *v == 0.0);
    (a.source == crate::xmp::AttitudeSource::DjiGimbal && !unread)
        .then(|| Gravity::of_level(GravitySource::DjiGimbal, a.roll, a.pitch))
        .flatten()
}

/// The `Camera:` attitude of a Parrot body (module document): roll and pitch in the aviation
/// sense, as for DJI (a Bebop 2 sample at +27° looks up; Bebop and Anafi samples at ~0° look level).
/// Other writers of `Camera:` angles are not read: their zero attitude may be nadir.
fn parrot(make: &str, a: &crate::xmp::Attitude) -> Option<Gravity> {
    (a.source == crate::xmp::AttitudeSource::Camera && make.trim().eq_ignore_ascii_case("parrot"))
        .then(|| Gravity::of_level(GravitySource::Parrot, a.roll, a.pitch))
        .flatten()
}

/// The tag of the DNG private data (DNG 1.7, IFD0), which holds the maker note of a DNG.
const DNG_PRIVATE_DATA: u16 = 0xC634;
/// The largest offset of a maker note that the DNG private data names and that is laid out
/// again at that offset (bytes).
const MAX_NOTE_OFFSET: usize = 64 << 20;

/// The maker note of a file: the Exif tag in the TIFF stream `tiff` (the IFD0 `ifd0`), else the
/// DNG private data of IFD0. That data is the note itself (Pentax writes it so), or Adobe's
/// record `Adobe\0` `MakN`, its length, the byte order and offset of the note in the original
/// file, and the note: laid out again at that offset, so that offsets from the original TIFF
/// header still hold.
fn maker_note(tiff: &[u8], ifd0: &craft_tiff::Ifd, make: &str) -> Option<craft_tiff::makernote::MakerNote> {
    use craft_tiff::makernote::parse_makernote;
    let order = match tiff.get(..2)? {
        b"MM" => craft_tiff::ByteOrder::Big,
        b"II" => craft_tiff::ByteOrder::Little,
        _ => return None,
    };
    if let Some(entry) = ifd0.exif.as_deref().and_then(|e| e.get(MAKER_NOTE)) {
        return parse_makernote(tiff, entry.offset, entry.count() as u64, order, make);
    }
    let entry = ifd0.get(DNG_PRIVATE_DATA)?;
    let data = raw_bytes(&entry.value)?;
    if !data.starts_with(b"Adobe\0MakN") {
        return parse_makernote(tiff, entry.offset, entry.count() as u64, order, make);
    }
    let be = |at: usize| Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize);
    let length = be(10)?;
    let note_order = match data.get(14..16)? {
        b"MM" => craft_tiff::ByteOrder::Big,
        b"II" => craft_tiff::ByteOrder::Little,
        _ => return None,
    };
    let offset = be(16)?;
    let note = data.get(20..20usize.checked_add(length.checked_sub(6)?)?)?;
    if offset > MAX_NOTE_OFFSET {
        return None;
    }
    let mut laid = vec![0u8; offset];
    laid.extend_from_slice(note);
    parse_makernote(&laid, offset as u64, note.len() as u64, note_order, make)
}

/// Tags of the maker notes that hold a level (module document).
mod level_tag {
    pub const CANON_LEVEL_INFO: u16 = 0x4059;
    pub const PANASONIC_ROLL: u16 = 0x0090;
    pub const PANASONIC_PITCH: u16 = 0x0091;
    pub const PENTAX_LEVEL_INFO: u16 = 0x022B;
    /// The Olympus camera settings, a sub-IFD of the maker note, and its roll and pitch.
    pub const OLYMPUS_CAMERA_SETTINGS: u16 = 0x2020;
    pub const OLYMPUS_ROLL: u16 = 0x0903;
    pub const OLYMPUS_PITCH: u16 = 0x0904;
    /// The Fujifilm roll (maker note) and the Exif camera elevation angle (Exif IFD).
    pub const FUJIFILM_ROLL: u16 = 0x144D;
    pub const EXIF_CAMERA_ELEVATION: u16 = 0x9405;
}

/// An angle in degrees turned into (−180°, 180°].
fn wrapped(deg: f64) -> f64 {
    let w = deg.rem_euclid(360.0);
    if w > 180.0 { w - 360.0 } else { w }
}

/// The integers of a value, read as signed at their stored width.
fn signed(v: &craft_tiff::Value) -> Option<Vec<i64>> {
    use craft_tiff::Value;
    Some(match v {
        Value::Short(a) => a.iter().map(|x| i64::from(*x as i16)).collect(),
        Value::SShort(a) => a.iter().map(|x| i64::from(*x)).collect(),
        Value::Long(a) => a.iter().map(|x| i64::from(*x as i32)).collect(),
        Value::SLong(a) => a.iter().map(|x| i64::from(*x)).collect(),
        _ => return None,
    })
}

/// The bytes of a value stored as bytes.
fn raw_bytes(v: &craft_tiff::Value) -> Option<&[u8]> {
    match v {
        craft_tiff::Value::Undefined(b) | craft_tiff::Value::Byte(b) => Some(b),
        _ => None,
    }
}

/// The electronic level of a maker note (module document), with the Exif make and model.
pub fn level_of_note(note: &craft_tiff::makernote::MakerNote, make: &str, model: &str) -> Option<Gravity> {
    use craft_tiff::makernote::MakerNoteKind;
    let ifd = &note.ifd;
    let make = make.to_ascii_lowercase();
    match note.kind {
        MakerNoteKind::Plain if make.starts_with("canon") => {
            let v = signed(ifd.value(level_tag::CANON_LEVEL_INFO)?)?;
            let (roll, pitch) = (*v.get(4)? as f64 / 10.0, *v.get(5)? as f64 / 10.0);
            Gravity::of_level(GravitySource::Canon, -wrapped(roll), wrapped(pitch))
        }
        MakerNoteKind::Panasonic => {
            let first = |tag| signed(ifd.value(tag)?)?.first().copied();
            let (roll, pitch) = (first(level_tag::PANASONIC_ROLL)?, first(level_tag::PANASONIC_PITCH)?);
            Gravity::of_level(GravitySource::Panasonic, roll as f64 / 10.0, -(pitch as f64) / 10.0)
        }
        MakerNoteKind::Pentax | MakerNoteKind::PentaxAoc => {
            let b = raw_bytes(ifd.value(level_tag::PENTAX_LEVEL_INFO)?)?;
            let (roll, pitch) = if model.contains("K-3 Mark III") {
                let at = |i: usize| Some(i16::from_le_bytes([*b.get(i)?, *b.get(i + 1)?]));
                if *b.get(1)? != 0 {
                    return None;
                }
                (f64::from(at(3)?), f64::from(at(5)?))
            } else {
                if b.first()? & 0x0F != 1 {
                    return None;
                }
                (f64::from(*b.get(1)? as i8), f64::from(*b.get(2)? as i8))
            };
            Gravity::of_level(GravitySource::Pentax, -roll / 2.0, -pitch / 2.0)
        }
        _ => None,
    }
}

/// The level of an Olympus or OM System maker note (module document): the roll and pitch in tenths
/// of a degree in the sub-IFD `0x2020`, whose offset counts from the start of the note. The first
/// of each pair of values is the angle (the second is a flag).
pub fn olympus_level(tiff: &[u8], note: &craft_tiff::makernote::MakerNote) -> Option<Gravity> {
    if note.kind != craft_tiff::makernote::MakerNoteKind::OlympusNew {
        return None;
    }
    let offset = match note.ifd.value(level_tag::OLYMPUS_CAMERA_SETTINGS)? {
        craft_tiff::Value::Ifd(v) | craft_tiff::Value::Long(v) => u64::from(*v.first()?),
        _ => return None,
    };
    let opts = craft_tiff::ParseOptions {
        max_ifds: 4,
        max_depth: 1,
        value_budget: Some(1 << 20),
        ..Default::default()
    };
    let (settings, _) =
        craft_tiff::parse_ifd_at(tiff, note.base.checked_add(offset)?, note.order, note.base, false, &opts)
            .ok()?;
    let first = |tag| signed(settings.value(tag)?)?.first().copied();
    let (roll, pitch) = (first(level_tag::OLYMPUS_ROLL)?, first(level_tag::OLYMPUS_PITCH)?);
    Gravity::of_level(GravitySource::Olympus, -(roll as f64) / 10.0, pitch as f64 / 10.0)
}

/// The level of a Fujifilm body (module document): the roll of the maker note (`0x144D`) and the
/// camera elevation angle of the Exif IFD (`0x9405`, degrees above the horizon).
pub fn fujifilm_level(note: &craft_tiff::makernote::MakerNote, exif: &craft_tiff::Ifd) -> Option<Gravity> {
    if note.kind != craft_tiff::makernote::MakerNoteKind::Fujifilm {
        return None;
    }
    let rational = |v: &craft_tiff::Value| match v {
        craft_tiff::Value::SRational(r) => {
            r.first().filter(|(_, d)| *d != 0).map(|(n, d)| f64::from(*n) / f64::from(*d))
        }
        _ => None,
    };
    let pitch = rational(exif.value(level_tag::EXIF_CAMERA_ELEVATION)?)?;
    let roll = note.ifd.value(level_tag::FUJIFILM_ROLL).and_then(rational).unwrap_or(0.0);
    Gravity::of_level(GravitySource::Fujifilm, roll, pitch)
}

/// The payload of the first APP6 segment `GoPro\0` of a JPEG, before the scan data.
fn gopro_segment(bytes: &[u8]) -> Option<&[u8]> {
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let mut at = 2usize;
    loop {
        let marker = *bytes.get(at..at + 2)?.get(1)?;
        if bytes[at] != 0xFF {
            return None;
        }
        // Fill bytes before a marker.
        if marker == 0xFF {
            at += 1;
            continue;
        }
        // Start of scan or end of image: no APP segment follows.
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        // Markers without a length.
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            at += 2;
            continue;
        }
        let length = usize::from(u16::from_be_bytes(bytes.get(at + 2..at + 4)?.try_into().ok()?));
        let payload = bytes.get(at + 4..(at + 2).checked_add(length)?)?;
        if marker == 0xE6 && payload.starts_with(b"GoPro\0") {
            return payload.get(6..);
        }
        at = at.checked_add(2 + length)?;
    }
}

/// One GPMF record: key, type, and the values as stored.
struct Record<'a> {
    key: [u8; 4],
    kind: u8,
    data: &'a [u8],
}

/// The records of a GPMF stream, containers walked, in their order (at most [`MAX_DEPTH`]
/// deep). A record that runs past its container ends the walk of that container.
fn records<'a>(data: &'a [u8], depth: usize, out: &mut Vec<Record<'a>>) {
    let mut at = 0usize;
    while let Some(head) = data.get(at..at + 8) {
        let key = [head[0], head[1], head[2], head[3]];
        let (kind, size) = (head[4], usize::from(head[5]));
        let repeat = usize::from(u16::from_be_bytes([head[6], head[7]]));
        let length = size * repeat;
        let Some(body) = data.get(at + 8..at + 8 + length) else { return };
        if kind == 0 {
            if depth < MAX_DEPTH {
                records(body, depth + 1, out);
            }
        } else {
            out.push(Record { key, kind, data: body });
        }
        at += 8 + length.div_ceil(4) * 4;
    }
}

/// The values of a record of `f32` (`f`), big-endian.
fn floats(r: &Record<'_>) -> Option<Vec<f64>> {
    (r.kind == b'f' && r.data.len() % 4 == 0)
        .then(|| r.data.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_be_bytes(*c))).collect())
}

/// The gravity of a GoPro photo (module document).
fn gopro(bytes: &[u8]) -> Option<Gravity> {
    let mut all = Vec::new();
    records(gopro_segment(bytes)?, 0, &mut all);
    let value = |key: &[u8; 4]| all.iter().find(|r| &r.key == key).map(floats);
    if let Some(iori) = value(b"IORI") {
        let identity =
            iori.as_deref().is_some_and(|q| q.len() == 4 && (q[0].abs() - 1.0).abs() <= IDENTITY_TOLERANCE);
        if !identity {
            return None;
        }
    }
    let grav = value(b"GRAV")??;
    let [x, y, z] = <[f64; 3]>::try_from(grav).ok()?;
    Gravity::of_vector(GravitySource::GoPro, [x, y, z])
}

/// The Exif tag of the maker note.
const MAKER_NOTE: u16 = 0x927C;
/// The acceleration vector of an Apple maker note.
const APPLE_ACCELERATION: u16 = 0x0008;

/// The gravity of an Apple photo of the back camera (module document).
fn apple(exif: &craft_tiff::Ifd, lens_model: &str) -> Option<Gravity> {
    if !lens_model.to_ascii_lowercase().contains("back") {
        return None;
    }
    let craft_tiff::Value::Undefined(note) = exif.value(MAKER_NOTE)? else { return None };
    // `Apple iOS\0`, a version (two bytes), the byte order, then the directory; its value
    // offsets count from the start of the note.
    if !note.starts_with(b"Apple iOS\0") {
        return None;
    }
    let order = match note.get(12..14)? {
        b"MM" => craft_tiff::ByteOrder::Big,
        b"II" => craft_tiff::ByteOrder::Little,
        _ => return None,
    };
    let opts = craft_tiff::ParseOptions {
        max_ifds: 1,
        max_depth: 0,
        value_budget: Some(1 << 20),
        follow_children: false,
        ..Default::default()
    };
    let (ifd, _) = craft_tiff::parse_ifd_at(note, 14, order, 0, false, &opts).ok()?;
    let craft_tiff::Value::SRational(a) = ifd.value(APPLE_ACCELERATION)? else { return None };
    let v: Vec<f64> =
        a.iter().map(|(n, d)| if *d == 0 { f64::NAN } else { f64::from(*n) / f64::from(*d) }).collect();
    let [ax, ay, az] = <[f64; 3]>::try_from(v).ok()?;
    Gravity::of_vector(GravitySource::Apple, [-ay, -ax, -az])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A JPEG start, one APP6 `GoPro` segment with `records`, and an end.
    fn jpeg_with_gpmf(records: &[u8]) -> Vec<u8> {
        let mut payload = b"GoPro\0".to_vec();
        payload.extend_from_slice(records);
        let mut out = vec![0xFF, 0xD8, 0xFF, 0xE6];
        out.extend_from_slice(&u16::try_from(payload.len() + 2).unwrap_or(0).to_be_bytes());
        out.extend_from_slice(&payload);
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    fn record(key: &[u8; 4], kind: u8, values: &[f32]) -> Vec<u8> {
        let mut r = key.to_vec();
        let size = u8::try_from(values.len() * 4).unwrap_or(0);
        r.extend_from_slice(&[kind, size, 0, 1]);
        for v in values {
            r.extend_from_slice(&v.to_be_bytes());
        }
        r
    }

    fn container(body: &[u8]) -> Vec<u8> {
        let mut r = b"DEVC".to_vec();
        r.extend_from_slice(&[0, 1]);
        r.extend_from_slice(&u16::try_from(body.len()).unwrap_or(0).to_be_bytes());
        r.extend_from_slice(body);
        r
    }

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9)
    }

    /// The level reading as a down direction: level, straight down (a drone's nadir), right side
    /// down, and looking up. A wrong sign or axis order here puts up below the ground.
    #[test]
    fn a_level_reading_gives_down_in_the_camera_frame() {
        assert!(close(down_of_level(0.0, 0.0), [0.0, 1.0, 0.0]));
        assert!(close(down_of_level(0.0, -90.0), [0.0, 0.0, 1.0]), "nadir: down is forward");
        assert!(close(down_of_level(90.0, 0.0), [1.0, 0.0, 0.0]), "clockwise: the right side goes down");
        assert!(close(down_of_level(0.0, 30.0), [0.0, 30f64.to_radians().cos(), -0.5]), "up: down is behind");
        // Panasonic, held upright (raw.pixls.us DC-S1RM2): the camera turned its photo with
        // orientation 8, and the level reads −89.7° of roll; the other sign contradicts it.
        let upright = Gravity::of_level(GravitySource::Panasonic, -89.7, 20.7).unwrap();
        assert!(upright.agrees_with(ExifOrientation(8)) && !upright.agrees_with(ExifOrientation(6)));
        let flipped = Gravity::of_level(GravitySource::Panasonic, 89.7, 20.7).unwrap();
        assert!(!flipped.agrees_with(ExifOrientation(8)));
        // Straight down, any orientation; nothing read from exact zeros or a pitch past 90°.
        assert!(Gravity::of_level(GravitySource::Canon, 0.0, -80.0).unwrap().agrees_with(ExifOrientation(3)));
        assert_eq!(Gravity::of_level(GravitySource::Pentax, 0.0, 0.0), None);
        assert_eq!(Gravity::of_level(GravitySource::Canon, 0.0, 95.0), None);
    }

    fn note(
        kind: craft_tiff::makernote::MakerNoteKind,
        tag: u16,
        value: craft_tiff::Value,
    ) -> craft_tiff::makernote::MakerNote {
        let ifd = craft_tiff::Ifd {
            entries: vec![craft_tiff::Entry { tag, value, offset: 0 }],
            ..Default::default()
        };
        craft_tiff::makernote::MakerNote { kind, order: craft_tiff::ByteOrder::Little, base: 0, ifd }
    }

    fn roll_pitch(g: Option<Gravity>) -> Option<(f64, f64)> {
        let [x, y, z] = g?.down;
        Some((
            (x.atan2(y).to_degrees() * 10.0).round() / 10.0,
            ((-z).asin().to_degrees() * 10.0).round() / 10.0,
        ))
    }

    /// Each maker note's level, from the raw values of a sample photo (raw.pixls.us, CC0) to the
    /// roll and pitch of the tag tables; a turned Pentax level is not read.
    #[test]
    fn maker_note_levels_decode_as_the_samples_read() {
        use craft_tiff::Value;
        use craft_tiff::makernote::MakerNoteKind::{Panasonic, Pentax, Plain};
        // Canon EOS R5 Mark II: v[4] = 31, v[5] = 3233.
        let canon =
            note(Plain, level_tag::CANON_LEVEL_INFO, Value::Long(vec![40, 0, 0, 0, 31, 3233, 0, 0, 0, 0]));
        assert_eq!(roll_pitch(level_of_note(&canon, "Canon", "Canon EOS R5m2")), Some((-3.1, -36.7)));
        assert_eq!(level_of_note(&canon, "Leica", ""), None, "a plain note of another make");
        // Panasonic DC-G9: roll −46, pitch 760 (unsigned 16-bit, read signed).
        let mut pana = note(Panasonic, level_tag::PANASONIC_ROLL, Value::Short(vec![(-46i16) as u16]));
        pana.ifd.entries.push(craft_tiff::Entry {
            tag: level_tag::PANASONIC_PITCH,
            value: Value::Short(vec![760]),
            offset: 0,
        });
        assert_eq!(roll_pitch(level_of_note(&pana, "Panasonic", "DC-G9")), Some((-4.6, -76.0)));
        // Pentax K-1: orientation 1, roll −3, pitch −5 (signed bytes); turned (3), nothing.
        let k1 =
            |o: u8| note(Pentax, level_tag::PENTAX_LEVEL_INFO, Value::Undefined(vec![o, 0xFD, 0xFB, 0xF6]));
        assert_eq!(roll_pitch(level_of_note(&k1(1), "PENTAX", "PENTAX K-1")), Some((1.5, 2.5)));
        assert_eq!(level_of_note(&k1(3), "PENTAX", "PENTAX K-1"), None);
        // Pentax K-3 Mark III: roll 1 at byte 3, pitch −8 at byte 5 (little-endian).
        let k3 = |o: u8| {
            let b = vec![
                0, o, 0, 1, 0, 0xF8, 0xFF, 4, 0, 0, 0xE0, 0x0A, 0x3F, 0xC5, 0x57, 0x8C, 0x40, 0x0A, 0, 0xFE,
                0xFB, 0x4F, 0, 0x14, 0x14,
            ];
            note(Pentax, level_tag::PENTAX_LEVEL_INFO, Value::Undefined(b))
        };
        assert_eq!(
            roll_pitch(level_of_note(&k3(0), "RICOH IMAGING COMPANY, LTD.", "PENTAX K-3 Mark III")),
            Some((-0.5, 4.0))
        );
        assert_eq!(level_of_note(&k3(3), "RICOH IMAGING COMPANY, LTD.", "PENTAX K-3 Mark III"), None);
    }

    /// An Olympus sub-IFD `0x2020` laid out at offset 16 of the note (OM-1 sample: raw roll −13,
    /// pitch −6, each with a flag of 1) and a Fujifilm note with the Exif elevation (GFX100RF:
    /// −38.6°, an X-E5 at +8.4°): roll counted as the tag tables do, pitch as the height of the view.
    #[test]
    fn olympus_and_fujifilm_levels_decode_as_the_samples_read() {
        use craft_tiff::Value;
        use craft_tiff::makernote::MakerNoteKind::{Fujifilm, OlympusNew};
        let mut buf = vec![0u8; 16];
        buf.extend_from_slice(&2u16.to_le_bytes());
        for (tag, raw) in [(level_tag::OLYMPUS_ROLL, -13i16), (level_tag::OLYMPUS_PITCH, -6)] {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&8u16.to_le_bytes()); // SSHORT
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&raw.to_le_bytes());
            buf.extend_from_slice(&1i16.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        let olympus = note(OlympusNew, level_tag::OLYMPUS_CAMERA_SETTINGS, Value::Ifd(vec![16]));
        assert_eq!(roll_pitch(olympus_level(&buf, &olympus)), Some((1.3, -0.6)));
        let wrong_kind = note(Fujifilm, level_tag::OLYMPUS_CAMERA_SETTINGS, Value::Ifd(vec![16]));
        assert_eq!(olympus_level(&buf, &wrong_kind), None);

        let exif = |tenths: i32| craft_tiff::Ifd {
            entries: vec![craft_tiff::Entry {
                tag: level_tag::EXIF_CAMERA_ELEVATION,
                value: Value::SRational(vec![(tenths, 10)]),
                offset: 0,
            }],
            ..olympus.ifd.clone()
        };
        let fuji = note(Fujifilm, level_tag::FUJIFILM_ROLL, Value::SRational(vec![(-12, 10)]));
        assert_eq!(roll_pitch(fujifilm_level(&fuji, &exif(-386))), Some((-1.2, -38.6)));
        // No roll in the note: level; a pitch above the horizon looks up (down has z < 0).
        let no_roll = note(Fujifilm, 1, Value::Short(vec![0]));
        let g = fujifilm_level(&no_roll, &exif(84)).unwrap();
        assert!(g.down[2] < 0.0 && g.down[0] == 0.0, "{g:?}");
        assert_eq!(fujifilm_level(&fuji, &olympus.ifd), None, "no elevation: no down");
    }

    /// A DNG whose converter moved the maker note into Adobe's private data record: the note is
    /// laid out again at its original offset, so its offsets from the original TIFF header hold.
    #[test]
    fn a_dng_maker_note_in_the_adobe_record_is_read() {
        use craft_tiff::{ByteOrder, IfdBuilder, TiffWriter, Value};
        let at: u32 = 1000;
        // The note: one entry, LevelInfo LONG[10], its values right after the directory.
        let mut n = Vec::new();
        let le = ByteOrder::Little;
        le.put_u16(&mut n, 1);
        le.put_u16(&mut n, level_tag::CANON_LEVEL_INFO);
        le.put_u16(&mut n, 4);
        le.put_u32(&mut n, 10);
        le.put_u32(&mut n, at + 18);
        le.put_u32(&mut n, 0);
        for v in [40u32, 0, 0, 0, 31, 3233, 0, 0, 0, 0] {
            le.put_u32(&mut n, v);
        }
        let mut data = b"Adobe\0MakN".to_vec();
        data.extend_from_slice(&u32::try_from(n.len() + 6).unwrap().to_be_bytes());
        data.extend_from_slice(b"II");
        data.extend_from_slice(&at.to_be_bytes());
        data.extend_from_slice(&n);
        let mut ifd0 = IfdBuilder::new();
        ifd0.set(DNG_PRIVATE_DATA, Value::Byte(data));
        let tiff = TiffWriter { order: ByteOrder::Big, bigtiff: false }.write(&[ifd0]).unwrap();
        let parsed = craft_tiff::Tiff::parse(&tiff).unwrap();
        let sources = Sources {
            bytes: &tiff,
            tiff: Some((&tiff, &parsed.ifds[0])),
            make: Some("Canon"),
            model: Some("Canon EOS R5m2"),
            lens_model: None,
            attitude: None,
            orientation: ExifOrientation::NORMAL,
        };
        assert_eq!(roll_pitch(read(&sources)), Some((-3.1, -36.7)));
    }

    /// The record of a GoPro photo is read in its container, as the down direction; a turned image
    /// orientation, a record of another type, and damaged bytes give none.
    #[test]
    fn gopro_gravity_is_read_only_when_its_frame_is_known() {
        let grav = record(b"GRAV", b'f', &[-0.0006, 0.8449, 0.5349]);
        let iori = |w: f32| record(b"IORI", b'f', &[w, 0.0, 0.0, 1.0 - w.abs()]);
        let read = |body: &[u8]| gopro(&jpeg_with_gpmf(&container(body)));
        let g = read(&[grav.clone(), iori(1.0)].concat()).map(|g| g.down);
        let expected = [-0.0006, 0.8449, 0.5349].map(|c: f64| c / 0.8449f64.hypot(0.5349));
        assert!(g.is_some_and(|g| (0..3).all(|k| (g[k] - expected[k]).abs() < 1e-4)), "{g:?}");
        assert!(read(&grav).is_some(), "no IORI: the stored frame");
        assert_eq!(read(&[grav.clone(), iori(0.0)].concat()), None, "a turned image");
        assert_eq!(read(&record(b"GRAV", b'l', &[0.0, 1.0, 0.0])), None);
        assert_eq!(read(&record(b"GRAV", b'f', &[0.0, 0.1, 0.0])), None, "far from 1 g");
        let mut cut = jpeg_with_gpmf(&container(&grav));
        cut.truncate(cut.len() - 8);
        assert_eq!(gopro(&cut), None);
    }

    /// Parrot `Camera:` angles give the down of an aviation attitude (pitch up = positive, as the
    /// Bebop 2 sample); the same angles from another make are not read. A wrong sign would put
    /// up below the ground.
    #[test]
    fn parrot_attitude_is_read_only_for_parrot() {
        use crate::xmp::{Attitude, AttitudeSource};
        let a = Attitude { source: AttitudeSource::Camera, yaw: 162.8, pitch: 27.3, roll: 0.0 };
        let g = parrot("PARROT", &a).expect("read");
        let p = 27.3f64.to_radians();
        assert!(close(g.down, [0.0, p.cos(), -p.sin()]), "{:?}", g.down);
        assert!(g.down[2] < 0.0, "looking up: down is behind the view");
        assert_eq!(parrot("Sentera", &a), None);
        assert_eq!(parrot("PARROT", &Attitude { pitch: 0.0, roll: 0.0, ..a }), None, "all zero");
    }
}
