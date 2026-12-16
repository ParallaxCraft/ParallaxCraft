//! The grey image of detection (plans/fv/sparse.md §5.2 row "Grey image"): Rec. 601 weights on
//! the encoded (not linearised) RGB values, in f32, scaled to 0..1 by the stated bit depth of
//! the samples. This is the one exception to the linear-light rule (plans/plan.md §3.8
//! "Colour"). 12-bit JPEG samples arrive widened to the full 16-bit range, so 16-bit samples
//! scale by 65,535.

use parallaxcraft_image::{DecodedImage, Samples};

use crate::FeatureError;

/// The Rec. 601 luma weights (ITU-R BT.601).
pub const REC601: [f32; 3] = [0.299, 0.587, 0.114];

/// A grey image in the stored grid, values 0..1, rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct GreyImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

pub(crate) fn bands(image: &DecodedImage) -> Result<usize, FeatureError> {
    let bands = usize::from(image.bands);
    let pixels = (image.width as usize).checked_mul(image.height as usize).ok_or(FeatureError::Size)?;
    let len = match &image.samples {
        Samples::U8(v) => v.len(),
        Samples::U16(v) => v.len(),
    };
    if bands == 0 || pixels.checked_mul(bands) != Some(len) {
        return Err(FeatureError::Size);
    }
    Ok(bands)
}

/// The grey image of a decoded image: 1 or 2 bands give the first band; 3 or more give the
/// Rec. 601 weights of the first three.
pub fn grey(image: &DecodedImage) -> Result<GreyImage, FeatureError> {
    let bands = bands(image)?;
    let (width, height) = (image.width as usize, image.height as usize);
    let to_grey = |px: &[f32]| -> f32 {
        if bands >= 3 { REC601[0] * px[0] + REC601[1] * px[1] + REC601[2] * px[2] } else { px[0] }
    };
    let mut data = Vec::with_capacity(width * height);
    match &image.samples {
        Samples::U8(v) => {
            let scale = 1.0 / 255.0;
            for px in v.chunks_exact(bands) {
                let f: [f32; 3] = std::array::from_fn(|i| f32::from(px[i.min(bands - 1)]) * scale);
                data.push(to_grey(&f));
            }
        }
        Samples::U16(v) => {
            let scale = 1.0 / 65535.0;
            for px in v.chunks_exact(bands) {
                let f: [f32; 3] = std::array::from_fn(|i| f32::from(px[i.min(bands - 1)]) * scale);
                data.push(to_grey(&f));
            }
        }
    }
    Ok(GreyImage { width, height, data })
}

/// The index of the pixel nearest a position along an axis of `n` pixels, clamped to the grid:
/// the pixel "under" a key point, whose colour it gets and whose mask bit it is checked against.
pub(crate) fn pixel_index(v: f32, n: usize) -> usize {
    if v.is_finite() && v > 0.0 { (v.round() as usize).min(n.saturating_sub(1)) } else { 0 }
}

/// The 8-bit colour at a position of the stored grid (the nearest pixel; grey images repeat
/// the value, 16-bit samples keep their high byte).
pub fn colour_at(image: &DecodedImage, x: f32, y: f32) -> [u8; 3] {
    let Ok(bands) = bands(image) else { return [0; 3] };
    let (w, h) = (image.width as usize, image.height as usize);
    let at = (pixel_index(y, h) * w + pixel_index(x, w)) * bands;
    let pick = |i: usize| -> u8 {
        let i = at + i.min(bands.saturating_sub(1)).min(2);
        match &image.samples {
            Samples::U8(v) => v.get(i).copied().unwrap_or(0),
            Samples::U16(v) => v.get(i).map_or(0, |s| (s >> 8) as u8),
        }
    };
    if bands >= 3 { [pick(0), pick(1), pick(2)] } else { [pick(0); 3] }
}
