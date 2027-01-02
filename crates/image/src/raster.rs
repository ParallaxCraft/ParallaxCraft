//! PNG and TIFF input (plans/fv/formats.md §7.5, row "JPEG, PNG, TIFF input"; plans/fv/sparse.md
//! §5.1 rows "Decode" and "Pixel grid"), through `craft-image-codecs` (which reads PNG through
//! `craft-png`'s chunk rules and TIFF, BigTIFF included, through `craft-tiff`'s directory walk).
//!
//! - Unsigned 8 and 16 bit, grey and RGB (a palette expands to RGB). Other sample types (float,
//!   32 bit), CMYK and Lab are [`DecodeError::Unsupported`].
//! - Pixels stay in the stored grid: the codec is asked to keep the orientation, which is
//!   metadata (`parallaxcraft-meta`).
//! - Alpha is dropped: the bands are the colour bands. The codec gives straight alpha (it
//!   un-premultiplies an associated alpha), so the colour samples are those of the file's colour.
//! - The decode is whole-image: there is no stream or region decode of these formats
//!   ([`crate::DecodeProfile::raster`]).
//! - The stated depth: a PNG `sBIT` chunk states the significant bits of its samples, which the
//!   PNG specification stores scaled to the sample width already. A user value
//!   ([`crate::DecodeSettings::bit_depth`]) states samples that hold `0..2^n − 1` in a wider
//!   sample (12-bit data in 16-bit samples): they are widened to the full 16-bit range, as
//!   `craft-jpeg` widens 12-bit samples, so that detection scales them by 65,535 all the same.
//!   A user value that disagrees with the file's statement, or with its sample width, is refused.

use craft_image_codecs::{
    ChannelLayout, CodecError, DecodeOptions, DecodeWarning, Limits, SampleType, decode_as_with, png_probe,
};

use crate::{DecodeError, DecodeLimits, DecodeSettings, DecodedImage, ImageFormat, ImageHeader, Samples};

/// The layout facts of a header, before any pixel is read.
pub(crate) struct Layout {
    pub header: ImageHeader,
    /// The bit depth that the file itself states for its samples, when it states one.
    pub stated: Option<u8>,
    /// Bands of the file with alpha and every extra sample, at most, for the memory bound.
    pub channels: u8,
}

pub(crate) fn layout(
    bytes: &[u8],
    format: ImageFormat,
    limits: &DecodeLimits,
) -> Result<Layout, DecodeError> {
    match format {
        ImageFormat::Png => png_layout(bytes, limits),
        ImageFormat::Tiff => tiff_layout(bytes, limits),
        ImageFormat::Jpeg => Err(DecodeError::Unsupported("a JPEG has no raster layout".into())),
    }
}

fn png_layout(bytes: &[u8], limits: &DecodeLimits) -> Result<Layout, DecodeError> {
    let (width, height, _) =
        png_probe::header_with_max_pixels(bytes, limits.max_pixels).map_err(from_codec)?;
    let model = png_probe::pixel_model(bytes).map_err(from_codec)?;
    let bands = if matches!(model.color_type, 0 | 4) { 1 } else { 3 };
    let bit_depth = if model.bit_depth < 8 || model.color_type == 3 { 8 } else { model.bit_depth };
    Ok(Layout {
        header: ImageHeader { format: ImageFormat::Png, width, height, bands, bit_depth },
        stated: png_sbit(bytes).filter(|_| model.color_type != 3),
        channels: model.channels(),
    })
}

/// The significant bits of a PNG's `sBIT` chunk (the most of its channels), if it has one before
/// the image data.
fn png_sbit(b: &[u8]) -> Option<u8> {
    let mut p = 8usize;
    while let Some(len) = b.get(p..p.checked_add(4)?) {
        let len = u32::from_be_bytes(len.try_into().ok()?) as usize;
        let start = p.checked_add(8)?;
        let kind = b.get(p.checked_add(4)?..start)?;
        match kind {
            b"IDAT" | b"IEND" => return None,
            b"sBIT" => {
                let payload = b.get(start..start.checked_add(len)?)?;
                return payload.iter().copied().max().filter(|v| (1..=16).contains(v));
            }
            _ => {}
        }
        p = start.checked_add(len)?.checked_add(4)?;
    }
    None
}

fn tiff_layout(bytes: &[u8], limits: &DecodeLimits) -> Result<Layout, DecodeError> {
    let malformed = |m: String| DecodeError::Malformed(m);
    let (tiff, complete) = craft_tiff::Tiff::parse_with_status(bytes, &Default::default())
        .map_err(|e| malformed(e.to_string()))?;
    if !complete {
        return Err(malformed("the directory chain is cut short".into()));
    }
    let ifd = tiff.ifds.into_iter().next().ok_or_else(|| malformed("the file has no directory".into()))?;
    let info = ifd.image().map_err(|e| malformed(e.to_string()))?;
    if info.width == 0 || info.height == 0 {
        return Err(malformed("the image has a zero width or height".into()));
    }
    let pixels = u64::from(info.width) * u64::from(info.height);
    if pixels > limits.max_pixels {
        return Err(DecodeError::TooLarge(format!("{pixels} pixels, the limit is {}", limits.max_pixels)));
    }
    let depth = match info.bits_per_sample.as_slice() {
        [] => 8,
        [first, rest @ ..] if rest.iter().all(|b| b == first) => *first,
        _ => return Err(DecodeError::Unsupported("samples of different widths".into())),
    };
    if !matches!(depth, 8 | 16) {
        return Err(DecodeError::Unsupported(format!("{depth}-bit samples; 8 and 16 bit are read")));
    }
    let bands = match info.photometric {
        0 | 1 => 1,
        2 | 3 => 3,
        other => return Err(DecodeError::Unsupported(format!("photometric interpretation {other}"))),
    };
    Ok(Layout {
        header: ImageHeader {
            format: ImageFormat::Tiff,
            width: info.width,
            height: info.height,
            bands,
            bit_depth: depth as u8,
        },
        stated: None,
        channels: u8::try_from(info.samples_per_pixel).unwrap_or(4).clamp(bands, 8),
    })
}

/// The effective depth of the samples and whether they are widened: the file's statement and the
/// user's value must agree, and a value cannot exceed the width of the samples.
fn effective(layout: &Layout, settings: &DecodeSettings) -> Result<Option<u8>, DecodeError> {
    let Some(user) = settings.bit_depth else { return Ok(None) };
    let width = layout.header.bit_depth;
    if user == 0 || user > width {
        return Err(DecodeError::Disagree(format!(
            "a stated depth of {user} bits does not fit {width}-bit samples"
        )));
    }
    if let Some(stated) = layout.stated {
        if stated != user {
            return Err(DecodeError::Disagree(format!(
                "the file states {stated} bits and the setting {user}"
            )));
        }
        // The file's own statement: its samples are scaled to the width already.
        return Ok(None);
    }
    Ok((user < width).then_some(user))
}

pub(crate) fn decode(
    bytes: &[u8],
    format: ImageFormat,
    limits: &DecodeLimits,
    level: u8,
    settings: &DecodeSettings,
) -> Result<DecodedImage, DecodeError> {
    let layout = layout(bytes, format, limits)?;
    let widen = effective(&layout, settings)?;
    let codec_limits = Limits::new(1 << 18, 1 << 18, limits.max_pixels, limits.max_bytes);
    let codec_format = match format {
        ImageFormat::Png => craft_image_codecs::Format::Png,
        _ => craft_image_codecs::Format::Tiff,
    };
    let options = DecodeOptions { limits: codec_limits, keep_orientation: true };
    let image = decode_as_with(codec_format, bytes, &options).map_err(from_codec)?;
    if image.warnings.iter().any(|w| matches!(w, DecodeWarning::Truncated { .. })) {
        return Err(DecodeError::Damaged);
    }
    let channels = image.layout().channels();
    let bands = match image.layout() {
        ChannelLayout::Gray | ChannelLayout::GrayA => 1,
        ChannelLayout::Rgb | ChannelLayout::Rgba => 3,
        other => return Err(DecodeError::Unsupported(format!("the colour model {other:?}"))),
    };
    let (width, height) = image.dimensions();
    let samples = match image.sample_type() {
        SampleType::U8 => {
            let data = image.as_u8().ok_or_else(|| DecodeError::Malformed("no 8-bit samples".into()))?;
            Samples::U8(drop_alpha(data, channels, bands))
        }
        SampleType::U16 => {
            let data =
                image.to_u16_samples().ok_or_else(|| DecodeError::Malformed("no 16-bit samples".into()))?;
            let mut v = drop_alpha(&data, channels, bands);
            if let Some(n) = widen {
                widen_samples(&mut v, n)?;
            }
            Samples::U16(v)
        }
        other => return Err(DecodeError::Unsupported(format!("{other:?} samples"))),
    };
    let full = DecodedImage { width, height, bands: bands as u8, samples };
    Ok(if level == 0 { full } else { reduce(&full, level) })
}

fn drop_alpha<T: Copy>(data: &[T], channels: usize, bands: usize) -> Vec<T> {
    if channels == bands {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len() / channels * bands);
    for px in data.chunks_exact(channels) {
        out.extend_from_slice(&px[..bands]);
    }
    out
}

/// Scales samples that hold `0..2^n − 1` to `0..65535`, rounding; a sample above the stated depth
/// contradicts it.
fn widen_samples(v: &mut [u16], n: u8) -> Result<(), DecodeError> {
    let max = (1u32 << n) - 1;
    for s in v.iter_mut() {
        let x = u32::from(*s);
        if x > max {
            return Err(DecodeError::Disagree(format!("a sample of {x} is above the stated {n} bits")));
        }
        *s = ((x * 65535 + max / 2) / max) as u16;
    }
    Ok(())
}

/// The image at `1 / 2^level` of the stored grid, each side rounded up: the mean of the stored
/// pixels that a level pixel covers (those inside the grid), rounded.
fn reduce(image: &DecodedImage, level: u8) -> DecodedImage {
    let step = 1usize << level.min(crate::MAX_LEVEL);
    let (w, h, b) = (image.width as usize, image.height as usize, usize::from(image.bands));
    let (ow, oh) = (w.div_ceil(step), h.div_ceil(step));
    fn mean<T: Copy + Into<u32>>(
        s: &[T],
        dims: (usize, usize, usize),
        step: usize,
        f: impl Fn(u32) -> T,
    ) -> Vec<T> {
        let (w, h, b) = dims;
        let (ow, oh) = (w.div_ceil(step), h.div_ceil(step));
        let mut out = Vec::with_capacity(ow * oh * b);
        for oy in 0..oh {
            for ox in 0..ow {
                let (x1, y1) = (((ox + 1) * step).min(w), ((oy + 1) * step).min(h));
                let n = ((x1 - ox * step) * (y1 - oy * step)) as u64;
                for c in 0..b {
                    let mut sum = 0u64;
                    for y in oy * step..y1 {
                        for x in ox * step..x1 {
                            sum += u64::from(s[(y * w + x) * b + c].into());
                        }
                    }
                    out.push(f(((sum + n / 2) / n) as u32));
                }
            }
        }
        out
    }
    let dims = (w, h, b);
    let samples = match &image.samples {
        Samples::U8(s) => Samples::U8(mean(s, dims, step, |v| v as u8)),
        Samples::U16(s) => Samples::U16(mean(s, dims, step, |v| v as u16)),
    };
    DecodedImage { width: ow as u32, height: oh as u32, bands: image.bands, samples }
}

fn from_codec(e: CodecError) -> DecodeError {
    match e {
        CodecError::LimitExceeded(m) => DecodeError::TooLarge(m),
        CodecError::Unsupported { reason, .. } => DecodeError::Unsupported(reason),
        CodecError::UnknownFormat => DecodeError::UnknownFormat,
        other => DecodeError::Malformed(other.to_string()),
    }
}
