//! The decode profile (plans/fv/formats.md §7.5: "the decode profile states for each image decoder
//! whether it can stream or decode a region, or needs the whole image, and its peak memory; the
//! task memory estimate uses it"): what a decode of a JPEG holds at its peak, from its frame
//! header and its first scan header, before any pixel is decoded (pxc-80g9).
//!
//! The decoder (craft-jpeg) has two paths:
//!
//! - **In bands**: a sequential Huffman-coded 8-bit frame whose components are all in its first
//!   scan, at full size or reduced ([`crate::decode_level`] with a level above 0: pull request
//!   7717 of craft-libs, pxc-aykl). It holds the output and a few rows of blocks at the level.
//! - **Whole image**: every other frame. It holds the quantized coefficients of every block of
//!   every component (`[i32; 64]`, 256 bytes a block: about 217 MB for a 27-megapixel photo with
//!   4:2:2 chroma, pxc-cmab), the reconstructed planes at the level (4 bytes a sample), and the
//!   output.

use serde::{Deserialize, Serialize};

use crate::DecodeError;

/// What the decode of one photo holds at its peak, from its headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeProfile {
    pub width: u32,
    pub height: u32,
    pub bands: u8,
    pub bit_depth: u8,
    /// The 8 × 8 blocks of all components, each padded to whole MCUs as coded.
    #[serde(with = "parallaxcraft_types::u64_text")]
    pub blocks: u64,
    /// The full-size decode runs in bands.
    pub banded: bool,
    /// A PNG or TIFF: decoded whole by the image codecs, with no stream or region decode. The
    /// peak is the codec's image (with alpha and the extra samples that the file has) and the
    /// output made from it. Not in profiles of JPEGs and of earlier versions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub raster: bool,
}

/// The rows of blocks that the decode in bands holds of each component at once, at most (the
/// band and its neighbours that the upsampling reads, and the reader's own lines), counted
/// generously: a reader holds a few MCU rows.
const BAND_ROWS: u64 = 16;

impl DecodeProfile {
    /// The profile that no header narrows: every component at full size (no subsampling, padded
    /// to 16 × 16 MCUs) and decoded whole. An upper bound of every profile of the frame size.
    pub fn bound(width: u32, height: u32, bands: u8, bit_depth: u8) -> Self {
        let side = |n: u32| u64::from(n).div_ceil(16) * 2;
        Self {
            width,
            height,
            bands,
            bit_depth,
            blocks: u64::from(bands) * side(width) * side(height),
            banded: false,
            raster: false,
        }
    }

    /// The bytes of the decoded samples at `1 / 2^level`.
    pub fn output(&self, level: u8) -> u64 {
        let level = u32::from(level.min(crate::MAX_LEVEL));
        let sample = if self.bit_depth > 8 { 2 } else { 1 };
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        w.div_ceil(1 << level) * h.div_ceil(1 << level) * u64::from(self.bands) * sample
    }

    /// The peak memory of a decode at `1 / 2^level` ([`crate::decode_level`]), the output
    /// included, the file's bytes not.
    pub fn peak(&self, level: u8) -> u64 {
        let output = self.output(level);
        if self.raster {
            // `blocks` holds the channels of the file; the codec's image and the copy that drops
            // the alpha and widens (a reduced level averages from the output at level 0).
            let sample = if self.bit_depth > 8 { 2 } else { 1 };
            let pixels = u64::from(self.width) * u64::from(self.height);
            return pixels * self.blocks * sample + self.output(0) + output;
        }
        let level = u32::from(level.min(crate::MAX_LEVEL));
        let (w, h, b) = (u64::from(self.width), u64::from(self.height), u64::from(self.bands));
        // The emit step's rows and column maps (f32 and index entries across the width).
        let rows = (w + h) * b * 24;
        let side = 8u64 >> level;
        if self.banded {
            // The reader's planes: rows of blocks, each `side` rows of the width at the level.
            return output + BAND_ROWS * side * w.div_ceil(1 << level) * b * 4 + rows;
        }
        self.blocks * 256 + self.blocks * side * side * 4 + output + rows
    }
}

/// The decode profile of a JPEG from its first bytes: `Ok(None)` when they end before the first
/// scan header (read more of the file); an error when they are not a JPEG that this decoder reads.
pub fn decode_profile(bytes: &[u8]) -> Result<Option<DecodeProfile>, DecodeError> {
    if let Some(format @ (crate::ImageFormat::Png | crate::ImageFormat::Tiff)) = crate::detect_format(bytes) {
        // A TIFF keeps its directory at any place of the file: it is read whole or not at all.
        return match crate::raster::layout(bytes, format, &crate::DecodeLimits::default()) {
            Ok(l) => Ok(Some(DecodeProfile {
                width: l.header.width,
                height: l.header.height,
                bands: l.header.bands,
                bit_depth: l.header.bit_depth,
                blocks: u64::from(l.channels),
                banded: false,
                raster: true,
            })),
            Err(DecodeError::Malformed(_)) if bytes.len() < 64 => Ok(None),
            Err(e) => Err(e),
        };
    }
    let malformed = |m: &str| DecodeError::Malformed(m.to_string());
    if bytes.get(..2).is_some_and(|b| b != [0xFF, 0xD8]) {
        return Err(DecodeError::UnknownFormat);
    }
    let byte = |i: usize| bytes.get(i).copied();
    let be16 = |i: usize| Some(u16::from_be_bytes([byte(i)?, byte(i + 1)?]));
    let mut frame: Option<(DecodeProfile, u8, bool)> = None;
    let mut i = 2usize;
    loop {
        let Some(mark) = byte(i) else { return Ok(None) };
        if mark != 0xFF {
            return Err(malformed("a marker was expected"));
        }
        let Some(marker) = byte(i + 1) else { return Ok(None) };
        match marker {
            0xFF => i += 1,
            0x01 | 0xD0..=0xD7 => i += 2,
            0xD8 => return Err(malformed("a second start-of-image marker")),
            0xD9 => return Err(malformed("no scan")),
            0xDA => {
                let Some((mut profile, components, sequential)) = frame else {
                    return Err(malformed("no frame header before the scan"));
                };
                let Some(in_scan) = byte(i + 4) else { return Ok(None) };
                profile.banded = sequential && profile.bit_depth == 8 && in_scan == components;
                return Ok(Some(profile));
            }
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                let (Some(length), Some(depth), Some(height), Some(width), Some(nf)) =
                    (be16(i + 2), byte(i + 4), be16(i + 5), be16(i + 7), byte(i + 9))
                else {
                    return Ok(None);
                };
                if usize::from(length) < 8 + 3 * usize::from(nf) || nf == 0 {
                    return Err(malformed("the frame header is too short"));
                }
                let mut sampling = Vec::with_capacity(usize::from(nf));
                for c in 0..usize::from(nf) {
                    let Some(hv) = byte(i + 11 + 3 * c) else { return Ok(None) };
                    sampling.push((u64::from(hv >> 4).max(1), u64::from(hv & 15).max(1)));
                }
                let hmax = sampling.iter().map(|s| s.0).max().unwrap_or(1);
                let vmax = sampling.iter().map(|s| s.1).max().unwrap_or(1);
                let mcux = u64::from(width).div_ceil(8 * hmax);
                let mcuy = u64::from(height).div_ceil(8 * vmax);
                let blocks = sampling.iter().map(|(h, v)| mcux * h * mcuy * v).sum();
                let profile = DecodeProfile {
                    width: u32::from(width),
                    height: u32::from(height),
                    bands: nf,
                    bit_depth: depth,
                    blocks,
                    banded: false,
                    raster: false,
                };
                frame = Some((profile, nf, matches!(marker, 0xC0 | 0xC1)));
                i += 2 + usize::from(length);
            }
            _ => {
                let Some(length) = be16(i + 2) else { return Ok(None) };
                if length < 2 {
                    return Err(malformed("a marker segment has a length below 2"));
                }
                i = i
                    .checked_add(2 + usize::from(length))
                    .ok_or_else(|| malformed("a segment length overflows"))?;
            }
        }
    }
}
