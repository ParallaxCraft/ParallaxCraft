//! Masks and the usable source region in the stored pixel frame (plans/fv/formats.md §7.5 row
//! "Masks"; plans/fv/sparse.md §5.1 "Usable source region", §5.2 row "Masks"; M1-01).
//!
//! A mask file has the pixel frame of the stored photo: it is never turned by an Exif or TIFF
//! orientation (plans/plan.md §3.8), and no colour profile acts on it. It is binary after the
//! import:
//!
//! - an 8-bit value above 128 is valid; 128 and below is excluded;
//! - a 16-bit value v is first rounded to the nearest 8-bit value, round(v / 257);
//! - alpha uses the same rule: a mask file with alpha (grey and alpha, RGBA) is read by its alpha;
//! - a colour mask with no alpha is read when its three bands are equal in every pixel (a grey
//!   mask saved as RGB), else refused;
//! - float samples are refused.
//!
//! This counts soft edges as excluded at the half level and reads masks made for commercial
//! photogrammetry software as it does (FE-039). A mask of another size is refused; a mask whose
//! size is the photo's with width and height swapped is refused with a hint about orientation.
//!
//! The mask files are decoded by `craft-image-codecs` (PNG, TIFF, JPEG), with the orientation
//! kept as stored.

use craft_image_codecs::{ChannelLayout, DecodeOptions, Limits, SampleType};

/// The valid pixels of an image: one bit per pixel, rows from the top of the stored grid, each
/// row padded to a whole byte; bit `x % 8` (least significant first) of byte `x / 8` is pixel
/// x. 1 is valid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidMask {
    width: u32,
    height: u32,
    bits: Vec<u8>,
}

/// The tag of the encoded form ([`ValidMask::encode`]).
const MAGIC: &[u8; 8] = b"PXCVALID";

impl ValidMask {
    /// Every pixel valid.
    pub fn all_valid(width: u32, height: u32) -> Self {
        let stride = (width as usize).div_ceil(8);
        let mut bits = vec![0xFF; stride * height as usize];
        let tail = width % 8;
        if tail != 0 {
            for row in bits.chunks_exact_mut(stride) {
                if let Some(last) = row.last_mut() {
                    *last = (1u8 << tail) - 1;
                }
            }
        }
        Self { width, height, bits }
    }

    /// No pixel valid.
    pub fn none_valid(width: u32, height: u32) -> Self {
        Self { width, height, bits: vec![0; (width as usize).div_ceil(8) * height as usize] }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// The bits: rows of ⌈width ÷ 8⌉ bytes, bit `x % 8` of byte `x / 8` is pixel x, 1 valid
    /// (for a kernel that reads the mask as it is stored).
    pub fn bits(&self) -> &[u8] {
        &self.bits
    }

    fn stride(&self) -> usize {
        (self.width as usize).div_ceil(8)
    }

    /// Whether pixel (x, y) is valid; a pixel outside the grid is not.
    pub fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let i = y as usize * self.stride() + x as usize / 8;
        self.bits[i] >> (x % 8) & 1 == 1
    }

    /// Sets pixel (x, y), which must be inside the grid.
    pub fn set(&mut self, x: u32, y: u32, valid: bool) {
        let i = y as usize * self.stride() + x as usize / 8;
        if valid {
            self.bits[i] |= 1 << (x % 8);
        } else {
            self.bits[i] &= !(1 << (x % 8));
        }
    }

    /// The number of valid pixels.
    pub fn valid_count(&self) -> u64 {
        self.bits.iter().map(|b| u64::from(b.count_ones())).sum()
    }

    /// Valid where both are valid. Both have one size.
    pub fn and(&mut self, other: &ValidMask) {
        for (a, b) in self.bits.iter_mut().zip(&other.bits) {
            *a &= b;
        }
    }

    /// Excludes the pixels whose centre lies outside the circle (centre and radius in pixels
    /// of this grid, pixel centres at integer coordinates).
    pub fn and_circle(&mut self, centre: [f64; 2], radius: f64) {
        let r2 = radius * radius;
        for y in 0..self.height {
            let dy = f64::from(y) - centre[1];
            for x in 0..self.width {
                let dx = f64::from(x) - centre[0];
                if dx * dx + dy * dy > r2 {
                    self.set(x, y, false);
                }
            }
        }
    }

    /// The mask of the half-size level: an odd last row or column is dropped, as in the
    /// reduction of [`crate::reduce`], and a reduced pixel is valid only when all four of its
    /// source pixels are (plans/fv/sparse.md §5.2 row "Masks", plans/fv/platform.md §3.6).
    pub fn halve(&self) -> ValidMask {
        let (w, h) = (self.width / 2, self.height / 2);
        let mut out = Self::none_valid(w, h);
        for y in 0..h {
            for x in 0..w {
                let all = self.get(2 * x, 2 * y)
                    && self.get(2 * x + 1, 2 * y)
                    && self.get(2 * x, 2 * y + 1)
                    && self.get(2 * x + 1, 2 * y + 1);
                if all {
                    out.set(x, y, true);
                }
            }
        }
        out
    }

    /// The bytes of the region artifact: the tag, width and height (little endian), the bits.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.bits.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&self.bits);
        out
    }

    /// Reads [`ValidMask::encode`]; an error for other bytes (padding bits set included).
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let bad = || "not a valid-pixel mask".to_string();
        let (magic, rest) = bytes.split_at_checked(8).ok_or_else(bad)?;
        if magic != MAGIC {
            return Err(bad());
        }
        let (w, rest) = rest.split_at_checked(4).ok_or_else(bad)?;
        let (h, bits) = rest.split_at_checked(4).ok_or_else(bad)?;
        let width = u32::from_le_bytes(w.try_into().map_err(|_| bad())?);
        let height = u32::from_le_bytes(h.try_into().map_err(|_| bad())?);
        let mask = Self { width, height, bits: bits.to_vec() };
        if (width as usize).div_ceil(8).checked_mul(height as usize) != Some(bits.len())
            || mask.bits != {
                let mut m = mask.clone();
                m.and(&Self::all_valid(width, height));
                m.bits
            }
        {
            return Err(bad());
        }
        Ok(mask)
    }
}

/// Why a mask file is refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MaskError {
    #[error("the mask file cannot be decoded: {0}")]
    Decode(String),
    #[error("the mask is {mask_width} × {mask_height} pixels, the photo {width} × {height}")]
    Size { mask_width: u32, mask_height: u32, width: u32, height: u32 },
    #[error(
        "the mask is {mask_width} × {mask_height} pixels, the photo {width} × {height}: width and \
         height are swapped; a mask is in the stored pixel frame of the photo, never turned by its \
         orientation"
    )]
    Swapped { mask_width: u32, mask_height: u32, width: u32, height: u32 },
    #[error("the mask has {0}: a mask is one grey band (or grey with alpha) of 8 or 16 bits")]
    Layout(String),
}

impl MaskError {
    /// The stable code of the error.
    pub fn code(&self) -> &'static str {
        match self {
            MaskError::Decode(_) => "mask_undecodable",
            MaskError::Size { .. } => "mask_size",
            MaskError::Swapped { .. } => "mask_size_swapped",
            MaskError::Layout(_) => "mask_layout",
        }
    }
}

/// The threshold of formats §7.5 on an 8-bit value.
fn valid8(v: u8) -> bool {
    v > 128
}

/// A 16-bit value rounded to the nearest 8-bit value, round(v / 257) (exact: v / 257 is never
/// half-way between two integers).
fn to8(v: u16) -> u8 {
    u8::try_from((u32::from(v) * 2 + 257) / 514).unwrap_or(u8::MAX)
}

/// Reads a mask file for a photo of `width × height` in its stored grid. `max_bytes` bounds the
/// decoder's allocation.
pub fn read_mask(bytes: &[u8], width: u32, height: u32, max_bytes: u64) -> Result<ValidMask, MaskError> {
    let (w, h) = craft_image_codecs::probe_size(bytes).map_err(|e| MaskError::Decode(e.to_string()))?;
    if (w, h) != (width, height) {
        let size = (w, h, width, height);
        return Err(if (w, h) == (height, width) && width != height {
            MaskError::Swapped { mask_width: size.0, mask_height: size.1, width, height }
        } else {
            MaskError::Size { mask_width: size.0, mask_height: size.1, width, height }
        });
    }
    let limits = Limits::new(width, height, u64::from(width) * u64::from(height), max_bytes);
    let options = DecodeOptions { limits, keep_orientation: true };
    let image =
        craft_image_codecs::decode_with(bytes, &options).map_err(|e| MaskError::Decode(e.to_string()))?;
    if (image.width(), image.height()) != (width, height) {
        return Err(MaskError::Decode("the decoded size is not the size of the header".into()));
    }
    let channels = image.layout().channels();
    // The channel that is the mask: alpha when there is one, else the grey (or equal RGB) band.
    let (channel, equal_rgb) = match image.layout() {
        ChannelLayout::Gray => (0, false),
        ChannelLayout::GrayA => (1, false),
        ChannelLayout::Rgba => (3, false),
        ChannelLayout::Rgb => (0, true),
        other => return Err(MaskError::Layout(format!("the colour layout {other:?}"))),
    };
    let values: Vec<u8> = match image.sample_type() {
        SampleType::U8 => image.data().to_vec(),
        SampleType::U16 => {
            image.data().as_chunks::<2>().0.iter().map(|b| to8(u16::from_ne_bytes(*b))).collect()
        }
        other => return Err(MaskError::Layout(format!("{other:?} samples"))),
    };
    let mut mask = ValidMask::none_valid(width, height);
    for (i, px) in values.chunks_exact(channels).enumerate() {
        if equal_rgb && (px[0] != px[1] || px[1] != px[2]) {
            return Err(MaskError::Layout("colour (red, green and blue differ) and no alpha".into()));
        }
        if valid8(px[channel]) {
            let i = i as u64;
            let (x, y) = ((i % u64::from(width)) as u32, (i / u64::from(width)) as u32);
            mask.set(x, y, true);
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 16-bit rounding of formats §7.5: round(v / 257), so 128.5 × 257 rounds to 129.
    #[test]
    fn sixteen_bit_rounding_is_round_of_v_over_257() {
        for v in [0u16, 1, 128, 129, 32_896, 32_897, 33_024, 33_025, 65_535] {
            assert_eq!(f64::from(to8(v)), (f64::from(v) / 257.0).round(), "{v}");
        }
    }

    fn png(image: &craft_image_codecs::Image) -> Vec<u8> {
        craft_image_codecs::encode(image, craft_image_codecs::Format::Png, &Default::default()).unwrap()
    }

    fn valid(mask: &ValidMask) -> Vec<bool> {
        (0..mask.width()).map(|x| mask.get(x, 0)).collect()
    }

    /// The mask rules of formats §7.5 row "Masks", one case each, on real PNG files: valid above
    /// 128 (128 itself is excluded); 16-bit values rounded to 8 bits first; alpha by the same
    /// rule; another size refused; a swapped size refused with its hint. A wrong rule would
    /// exclude or keep the edge pixels of every mask.
    #[test]
    fn mask_rules_hold() {
        use craft_image_codecs::{ChannelLayout as L, Image};
        let limit = 1 << 20;
        let gray = png(&Image::from_u8(3, 1, L::Gray, vec![128, 129, 255]).unwrap());
        assert_eq!(valid(&read_mask(&gray, 3, 1, limit).unwrap()), [false, true, true]);
        // 33_024 / 257 = 128.498 (128: excluded); 33_025 / 257 = 128.502 (129: valid).
        let deep = png(&Image::from_u16(3, 1, L::Gray, &[33_024, 33_025, 0]).unwrap());
        assert_eq!(valid(&read_mask(&deep, 3, 1, limit).unwrap()), [false, true, false]);
        // Alpha is the mask: white with alpha 0 is excluded, black with alpha 255 is valid.
        let alpha = png(&Image::from_u8(2, 1, L::GrayA, vec![255, 0, 0, 255]).unwrap());
        assert_eq!(valid(&read_mask(&alpha, 2, 1, limit).unwrap()), [false, true]);
        let e = read_mask(&gray, 4, 1, limit).unwrap_err();
        assert_eq!(e.code(), "mask_size", "{e}");
        let tall = png(&Image::from_u8(1, 3, L::Gray, vec![255; 3]).unwrap());
        let e = read_mask(&tall, 3, 1, limit).unwrap_err();
        assert!(e.code() == "mask_size_swapped" && e.to_string().contains("swapped"), "{e}");
    }
}
