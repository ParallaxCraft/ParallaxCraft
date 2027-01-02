#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Image decode from bytes (plans/fv/sparse.md §5.1, rows "Decode" and "Pixel grid";
//! plans/fv/formats.md §7.5). JPEG, PNG and TIFF.
//!
//! - The format is found from the file content, never from the extension.
//! - The size is read from the frame header before any pixel allocation; width and height are
//!   those of the coded pixels. Exif dimension tags are never used.
//! - Pixels stay in the stored grid: the Exif orientation is metadata (`parallaxcraft-meta`)
//!   and is never applied here.
//! - The file's own sample type is kept (8 bit, or 12 bit widened to 16 bit by `craft-jpeg`).
//! - PNG and TIFF (unsigned 8 and 16 bit, grey and RGB) are read by [`raster`] through
//!   `craft-image-codecs`; the decode values that a file does not state are [`DecodeSettings`].
//!
//! JPEG follows ITU-T T.81; the frame header is B.2.2 of that standard. Pixel decode is
//! `craft-jpeg` (clean-room T.81 decoder of `craft-libs`).
//!
//! [`review`] gives the thumbnail (MVP-C1) and the sharpness score (the image quality step) of a
//! decoded image.
//!
//! Errors are typed and stable for given bytes and [`DECODER_VERSION`]: a decode error of a
//! file is a property of its content, so a task may record it as an item error.

use craft_jpeg::Limits;

pub mod circle;
pub mod fringe;
pub mod mask;
mod profile;
mod raster;
pub mod reduce;
pub mod review;
pub mod view_warp;
pub mod warp;

pub use profile::{DecodeProfile, decode_profile};

/// The decode values that a user states for a photo and its file does not (plans/fv/formats.md
/// §7.5): they are part of the decode key ([`DecodeSettings::key`]). The default states nothing:
/// the values come from the file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeSettings {
    /// Samples of PNG and TIFF that hold `0..2^n − 1` in wider samples (12-bit data in 16-bit
    /// samples): widened to the full 16-bit range at decode. A value that disagrees with the
    /// file or its sample width is refused ([`DecodeError::Disagree`]).
    pub bit_depth: Option<u8>,
}

impl DecodeSettings {
    /// The part of a decode key that these values make: empty for the default, so the keys of
    /// decodes that state nothing (every JPEG included) do not change.
    pub fn key(&self) -> String {
        self.bit_depth.map(|n| format!("bit_depth={n}")).unwrap_or_default()
    }
}

/// The version of this decoder, recorded with every stable decode error. It names the decoded
/// result, not the build: craft-jpeg at bd920eca (pxc-8c2s), at 157b024a and at 6ed339bc (pxc-4udg), whose reduced
/// decode runs in bands (pxc-aykl), give the same samples, damaged flags and errors as 9d804233,
/// so the name and the pixel caches keyed by it stay.
pub const DECODER_VERSION: &str = "parallaxcraft-image/1 craft-jpeg@9d804233";

/// A format found from the file content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    /// JPEG (ITU-T T.81), found by its SOI marker.
    Jpeg,
    /// PNG, found by its signature.
    Png,
    /// TIFF or BigTIFF, found by its byte-order mark and version.
    Tiff,
}

/// What the frame header of an image says, read with no pixel allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHeader {
    pub format: ImageFormat,
    /// Width of the stored pixel grid.
    pub width: u32,
    /// Height of the stored pixel grid.
    pub height: u32,
    /// Samples per pixel (bands).
    pub bands: u8,
    /// Bits per sample as coded.
    pub bit_depth: u8,
}

/// The samples of a decoded image, interleaved by pixel, rows top to bottom in the stored
/// grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Samples {
    /// 8-bit samples.
    U8(Vec<u8>),
    /// 16-bit samples (12-bit JPEG samples scaled to the full 16-bit range).
    U16(Vec<u16>),
}

/// A decoded image in its stored grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub bands: u8,
    pub samples: Samples,
}

/// The decode limits of one call: the work is refused before allocation above them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Maximum width × height.
    pub max_pixels: u64,
    /// Maximum bytes of decoder buffers and output together.
    pub max_bytes: u64,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        // 2^30 pixels and 8 GiB: above any camera of the first version, below the address space.
        Self { max_pixels: 1 << 30, max_bytes: 8 << 30 }
    }
}

/// Why bytes could not be decoded. Each kind is a stable property of the bytes and the
/// decoder version.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// The content is no format this decoder reads.
    #[error("not an image format that can be read")]
    UnknownFormat,
    /// The content is an image format of the plan that has no decoder in this version.
    #[error("{0}")]
    FormatNotRead(String),
    /// A value that a user stated for the decode contradicts what the file states or the width of
    /// its samples.
    #[error("the decode values disagree: {0}")]
    Disagree(String),
    /// The bytes break the format.
    #[error("the image data is not valid: {0}")]
    Malformed(String),
    /// A valid feature of the format that is not supported.
    #[error("the image uses a feature that is not supported: {0}")]
    Unsupported(String),
    /// The image is larger than the limits allow.
    #[error("the image is too large: {0}")]
    TooLarge(String),
    /// The entropy-coded data is damaged: the decoder kept part of the image. Never used as a
    /// complete image.
    #[error("the image data is damaged")]
    Damaged,
}

impl DecodeError {
    /// The stable error code of the kind, for item errors and reports.
    pub fn code(&self) -> &'static str {
        match self {
            DecodeError::UnknownFormat => "image_unknown_format",
            DecodeError::FormatNotRead(_) => "image_format_not_read",
            DecodeError::Disagree(_) => "image_decode_values_disagree",
            DecodeError::Malformed(_) => "image_malformed",
            DecodeError::Unsupported(_) => "image_unsupported",
            DecodeError::TooLarge(_) => "image_too_large",
            DecodeError::Damaged => "image_damaged",
        }
    }

    /// The bytes are of no image format that this version reads (`UnknownFormat`,
    /// `FormatNotRead`), as against bytes of a supported format that fail to decode.
    pub fn is_unsupported_format(&self) -> bool {
        matches!(self, DecodeError::UnknownFormat | DecodeError::FormatNotRead(_))
    }
}

/// The format of `bytes`, from their content.
pub fn detect_format(bytes: &[u8]) -> Option<ImageFormat> {
    let at = |magic: &[u8]| bytes.get(..magic.len()) == Some(magic);
    if at(&[0xFF, 0xD8, 0xFF]) {
        Some(ImageFormat::Jpeg)
    } else if at(b"\x89PNG\r\n\x1a\n") {
        Some(ImageFormat::Png)
    } else if at(b"II*\0") || at(b"MM\0*") || at(b"II+\0") || at(b"MM\0+") {
        Some(ImageFormat::Tiff)
    } else {
        None
    }
}

/// The name of an image format that this version knows by its content but cannot decode (raw,
/// DNG, HEIF, OpenEXR and WebP are R1: plans/scope.md).
fn format_without_decoder(bytes: &[u8]) -> Option<&'static str> {
    let at = |i: usize, magic: &[u8]| bytes.get(i..i + magic.len()) == Some(magic);
    if at(4, b"ftyp") && [&b"heic"[..], b"heix", b"mif1", b"msf1", b"avif"].iter().any(|b| at(8, b)) {
        Some("HEIF")
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        Some("WebP")
    } else {
        None
    }
}

/// Reads the frame header: format, size, bands, and bit depth, with no pixel allocation.
pub fn read_header(bytes: &[u8]) -> Result<ImageHeader, DecodeError> {
    match detect_format(bytes) {
        Some(ImageFormat::Jpeg) => jpeg_header(bytes),
        Some(format) => raster::layout(bytes, format, &DecodeLimits::default()).map(|l| l.header),
        None => Err(match format_without_decoder(bytes) {
            Some(name) => DecodeError::FormatNotRead(format!("{name} files are not read in this version")),
            None => DecodeError::UnknownFormat,
        }),
    }
}

/// Decodes the pixels in the stored grid, within `limits`.
pub fn decode(bytes: &[u8], limits: &DecodeLimits) -> Result<DecodedImage, DecodeError> {
    decode_level(bytes, limits, 0)
}

/// The largest reduction of [`decode_level`]: 1/8.
pub const MAX_LEVEL: u8 = craft_jpeg::MAX_SHRINK;

/// Decodes the pixels at `1 / 2^level` of the stored grid (each side rounded up; level 0 is the
/// stored grid itself), from the 8 × 8 blocks of the file: a fraction of the work of a full
/// decode, for a thumbnail or an overview. Level pixel `i` covers the stored pixels `i × 2^level`
/// to `(i + 1) × 2^level − 1`. The whole file is read at every level, so the errors (damaged data
/// too) and the limits are those of [`decode`].
pub fn decode_level(bytes: &[u8], limits: &DecodeLimits, level: u8) -> Result<DecodedImage, DecodeError> {
    decode_level_with(bytes, limits, level, &DecodeSettings::default())
}

/// [`decode_level`] with the decode values that the user states ([`DecodeSettings`]).
pub fn decode_level_with(
    bytes: &[u8],
    limits: &DecodeLimits,
    level: u8,
    settings: &DecodeSettings,
) -> Result<DecodedImage, DecodeError> {
    if let Some(format @ (ImageFormat::Png | ImageFormat::Tiff)) = detect_format(bytes) {
        return raster::decode(bytes, format, limits, level, settings);
    }
    if let Some(n) = settings.bit_depth {
        let header = read_header(bytes)?;
        if n != header.bit_depth {
            return Err(DecodeError::Disagree(format!(
                "the file states {} bits and the setting {n}",
                header.bit_depth
            )));
        }
    }
    let header = read_header(bytes)?;
    let pixels = u64::from(header.width) * u64::from(header.height);
    if pixels > limits.max_pixels {
        return Err(DecodeError::TooLarge(format!("{pixels} pixels, the limit is {}", limits.max_pixels)));
    }
    let mut jpeg_limits = Limits::default();
    jpeg_limits.max_pixels = limits.max_pixels;
    jpeg_limits.max_alloc = limits.max_bytes;
    let transform = adobe_transform(bytes);
    let decoded = match level {
        0 => craft_jpeg::decode(bytes, &jpeg_limits, transform),
        _ => craft_jpeg::decode_reduced(bytes, &jpeg_limits, transform, level),
    }
    .map_err(|e| match e {
        craft_jpeg::Error::LimitExceeded(m) => DecodeError::TooLarge(m),
        craft_jpeg::Error::Unsupported(m) => DecodeError::Unsupported(m),
        other => DecodeError::Malformed(other.to_string()),
    })?;
    if decoded.damaged {
        return Err(DecodeError::Damaged);
    }
    let samples = match decoded.samples {
        craft_jpeg::Samples::U8(v) => Samples::U8(v),
        craft_jpeg::Samples::U16(v) => Samples::U16(v),
    };
    Ok(DecodedImage { width: decoded.width, height: decoded.height, bands: decoded.components, samples })
}

/// A part of the stored grid: columns `x0..x1`, rows `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

/// [`decode`] with the decode values that the user states ([`DecodeSettings`]).
pub fn decode_with(
    bytes: &[u8],
    limits: &DecodeLimits,
    settings: &DecodeSettings,
) -> Result<DecodedImage, DecodeError> {
    decode_level_with(bytes, limits, 0, settings)
}

/// The pixels of `part` of the stored grid, the same samples as that part of [`decode`], and the
/// size of the whole grid. A sequential 8-bit JPEG is decoded a band of rows at a time up to the
/// part's last row (`craft_jpeg::Bands`, whose samples equal the whole decode's), holding only
/// the part; any other file is decoded whole and cut. A part that is not within the grid or is
/// empty is `Malformed`.
pub fn decode_part(
    bytes: &[u8],
    limits: &DecodeLimits,
    part: Part,
) -> Result<(DecodedImage, (u32, u32)), DecodeError> {
    let header = read_header(bytes)?;
    let pixels = u64::from(header.width) * u64::from(header.height);
    if pixels > limits.max_pixels {
        return Err(DecodeError::TooLarge(format!("{pixels} pixels, the limit is {}", limits.max_pixels)));
    }
    if part.x0 >= part.x1 || part.y0 >= part.y1 || part.x1 > header.width || part.y1 > header.height {
        return Err(DecodeError::Malformed(format!(
            "the part {part:?} is not within the image of {} × {}",
            header.width, header.height
        )));
    }
    let size = (header.width, header.height);
    let mut jpeg_limits = Limits::default();
    jpeg_limits.max_pixels = limits.max_pixels;
    jpeg_limits.max_alloc = limits.max_bytes;
    if header.format != ImageFormat::Jpeg {
        return Ok((cut(&decode(bytes, limits)?, part), size));
    }
    let transform = adobe_transform(bytes);
    let Ok(bands) = craft_jpeg::Bands::new(bytes, &jpeg_limits, transform) else {
        // Not a file the band decoder reads (or one it refuses): the whole decode says why.
        return Ok((cut(&decode(bytes, limits)?, part), size));
    };
    let comps = usize::from(bands.components());
    let (width, x0, x1) = (bands.width() as usize, part.x0 as usize, part.x1 as usize);
    let mut out = Vec::with_capacity((x1 - x0) * (part.y1 - part.y0) as usize * comps);
    let mut reader = bands.reader();
    let malformed = |e: craft_jpeg::Error| match e {
        craft_jpeg::Error::LimitExceeded(m) => DecodeError::TooLarge(m),
        craft_jpeg::Error::Unsupported(m) => DecodeError::Unsupported(m),
        other => DecodeError::Malformed(other.to_string()),
    };
    while let Some(band) = reader.next_band().map_err(malformed)? {
        for r in 0..band.rows {
            let y = band.y + r;
            if y < part.y0 || y >= part.y1 {
                continue;
            }
            let row = r as usize * width * comps;
            out.extend_from_slice(&band.samples[row + x0 * comps..row + x1 * comps]);
        }
        if band.y + band.rows >= part.y1 {
            break;
        }
    }
    if reader.damaged() {
        return Err(DecodeError::Damaged);
    }
    let image = DecodedImage {
        width: part.x1 - part.x0,
        height: part.y1 - part.y0,
        bands: bands.components(),
        samples: Samples::U8(out),
    };
    Ok((image, size))
}

/// The pixels of `part` (within the image) of a decoded image.
fn cut(image: &DecodedImage, part: Part) -> DecodedImage {
    let b = usize::from(image.bands);
    let (w, x0, x1) = (image.width as usize, part.x0 as usize, part.x1 as usize);
    fn rows<T: Copy>(s: &[T], w: usize, b: usize, x0: usize, x1: usize, y: std::ops::Range<u32>) -> Vec<T> {
        y.flat_map(|y| s[(y as usize * w + x0) * b..(y as usize * w + x1) * b].iter().copied()).collect()
    }
    let samples = match &image.samples {
        Samples::U8(s) => Samples::U8(rows(s, w, b, x0, x1, part.y0..part.y1)),
        Samples::U16(s) => Samples::U16(rows(s, w, b, x0, x1, part.y0..part.y1)),
    };
    DecodedImage { width: part.x1 - part.x0, height: part.y1 - part.y0, bands: image.bands, samples }
}

/// Walks the marker segments to the first frame header (SOFn, T.81 B.2.2).
fn jpeg_header(b: &[u8]) -> Result<ImageHeader, DecodeError> {
    let malformed = |m: &str| DecodeError::Malformed(m.to_string());
    let byte = |i: usize| b.get(i).copied().ok_or_else(|| malformed("the file ends before the frame header"));
    let be16 = |i: usize| -> Result<u16, DecodeError> { Ok(u16::from_be_bytes([byte(i)?, byte(i + 1)?])) };
    let mut i = 2usize;
    loop {
        if byte(i)? != 0xFF {
            return Err(malformed("a marker was expected"));
        }
        let marker = byte(i + 1)?;
        match marker {
            0xFF => i += 1,
            0x01 | 0xD0..=0xD7 => i += 2,
            0xD8 => return Err(malformed("a second start-of-image marker")),
            0xD9 | 0xDA => return Err(malformed("no frame header before the scan")),
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                let length = usize::from(be16(i + 2)?);
                if length < 8 {
                    return Err(malformed("the frame header is too short"));
                }
                let bit_depth = byte(i + 4)?;
                let height = be16(i + 5)?;
                let width = be16(i + 7)?;
                let bands = byte(i + 9)?;
                if height == 0 {
                    return Err(DecodeError::Unsupported("the height is defined by a DNL marker".into()));
                }
                if width == 0 || bands == 0 {
                    return Err(malformed("the frame header has a zero width or no components"));
                }
                return Ok(ImageHeader {
                    format: ImageFormat::Jpeg,
                    width: u32::from(width),
                    height: u32::from(height),
                    bands,
                    bit_depth,
                });
            }
            _ => {
                let length = usize::from(be16(i + 2)?);
                if length < 2 {
                    return Err(malformed("a marker segment has a length below 2"));
                }
                i = i.checked_add(2 + length).ok_or_else(|| malformed("a segment length overflows"))?;
            }
        }
    }
}

/// The transform byte of an APP14 "Adobe" segment before the first scan, if there is one.
fn adobe_transform(b: &[u8]) -> Option<u8> {
    let mut i = 2usize;
    loop {
        if *b.get(i)? != 0xFF {
            return None;
        }
        let marker = *b.get(i + 1)?;
        match marker {
            0xFF => i += 1,
            0x01 | 0xD0..=0xD7 => i += 2,
            0xD9 | 0xDA => return None,
            _ => {
                let length = usize::from(u16::from_be_bytes([*b.get(i + 2)?, *b.get(i + 3)?]));
                if marker == 0xEE && length >= 14 && b.get(i + 4..i + 9) == Some(b"Adobe") {
                    return b.get(i + 15).copied();
                }
                i = i.checked_add(2 + length)?;
            }
        }
    }
}
