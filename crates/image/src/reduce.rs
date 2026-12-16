//! The one reduction of an image to half size and the pyramid built from it, with the
//! valid-region rule (plans/fv/platform.md §3.6 "Resampling rules" and §3.2.6 T-IMG-0;
//! plans/fv/sparse.md §5.2 row "Masks"; M1-01). The CPU code of resampling lives here, one
//! implementation for every consumer.
//!
//! - **Reduction.** Each output pixel is the mean of a 2 × 2 block of the input, summed as
//!   `0.25 × ((a + b) + (c + d))`; an odd last row or column is dropped. The box mean is the
//!   filter before the shrink: no point sampling, no aliasing of a pattern finer than 2 px into
//!   a coarser one. Pixel centres follow plans/plan.md §3.8: output pixel i covers input pixels
//!   2i and 2i + 1, so its centre is input coordinate 2i + 0.5.
//! - **Valid region.** With a [`ValidMask`], a reduced pixel is valid only when all four of its
//!   source pixels are; an excluded source pixel is never a black pixel, and valid neighbours
//!   never make an output pixel valid. The value of an invalid output pixel is the mean of its
//!   valid sources (0 when none) and is never read as data: excluded values do not leak into
//!   valid ones, and a change of only the excluded content changes no valid value.
//!
//! The detector of `parallaxcraft-features` reduces its grey image with [`halve`], so the
//! feature bytes are those of its own earlier reduction (same sums in the same order).

use crate::mask::ValidMask;

/// Half size by the mean of each 2 × 2 block; an odd last row or column is dropped.
pub fn halve(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let (a, b) = (&src[2 * y * w..(2 * y + 1) * w], &src[(2 * y + 1) * w..(2 * y + 2) * w]);
        for x in 0..nw {
            out.push(0.25 * ((a[2 * x] + a[2 * x + 1]) + (b[2 * x] + b[2 * x + 1])));
        }
    }
    (out, nw, nh)
}

/// [`halve`] with the valid-region rule: the reduced values and the reduced mask. A valid
/// output pixel has the value [`halve`] gives; an invalid one the mean of its valid sources.
pub fn halve_masked(src: &[f32], mask: &ValidMask) -> (Vec<f32>, ValidMask) {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let (mut out, nw, nh) = halve(src, w, h);
    let reduced = mask.halve();
    for y in 0..nh {
        for x in 0..nw {
            if reduced.get(x as u32, y as u32) {
                continue;
            }
            let (mut sum, mut n) = (0.0f32, 0.0f32);
            for (sx, sy) in [(2 * x, 2 * y), (2 * x + 1, 2 * y), (2 * x, 2 * y + 1), (2 * x + 1, 2 * y + 1)] {
                if mask.get(sx as u32, sy as u32) {
                    sum += src[sy * w + sx];
                    n += 1.0;
                }
            }
            out[y * nw + x] = if n > 0.0 { sum / n } else { 0.0 };
        }
    }
    (out, reduced)
}

/// One level of a [`Pyramid`]: the values, the size, and the valid pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    pub values: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub valid: ValidMask,
}

/// Levels 0 (the image), 1 (half size), ... each from the one before by [`halve_masked`].
#[derive(Clone, Debug, PartialEq)]
pub struct Pyramid {
    pub levels: Vec<Level>,
}

impl Pyramid {
    /// The pyramid of `values` (`valid.width() × valid.height()`, rows from the top) down to
    /// the last level whose sides are both at least `min_side`, at most `max_levels` levels.
    /// An error when `values` does not have the size of the mask.
    pub fn build(
        values: Vec<f32>,
        valid: ValidMask,
        min_side: usize,
        max_levels: usize,
    ) -> Result<Self, String> {
        let (width, height) = (valid.width() as usize, valid.height() as usize);
        if width.checked_mul(height) != Some(values.len()) {
            return Err(format!("{} values for a {width} × {height} image", values.len()));
        }
        let mut levels = vec![Level { values, width, height, valid }];
        while levels.len() < max_levels {
            let Some(last) = levels.last() else { break };
            if last.width / 2 < min_side.max(1) || last.height / 2 < min_side.max(1) {
                break;
            }
            let (values, valid) = halve_masked(&last.values, &last.valid);
            let (width, height) = (last.width / 2, last.height / 2);
            levels.push(Level { values, width, height, valid });
        }
        Ok(Self { levels })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The valid-region rule of platform §3.6: an output pixel is valid only when all its
    /// sources are, a change of only the excluded content changes no valid value, and a valid
    /// value is the plain reduction's. Guards a reduction that lets excluded pixels in.
    #[test]
    fn excluded_pixels_never_reach_a_valid_reduced_pixel() {
        let (w, h) = (7usize, 5usize);
        let img: Vec<f32> = (0..w * h).map(|i| (i * 37 % 11) as f32 / 10.0).collect();
        let mut mask = ValidMask::all_valid(w as u32, h as u32);
        mask.and_circle([1.0, 1.0], 2.5);
        let (a, ra) = halve_masked(&img, &mask);
        let mut other = img.clone();
        for y in 0..h {
            for x in 0..w {
                if !mask.get(x as u32, y as u32) {
                    other[y * w + x] = 99.0;
                }
            }
        }
        let (b, rb) = halve_masked(&other, &mask);
        let (plain, nw, nh) = halve(&img, w, h);
        assert_eq!((ra.width() as usize, ra.height() as usize, ra), (nw, nh, rb));
        let mut valid = 0;
        for y in 0..nh {
            for x in 0..nw {
                let all =
                    (0..2).all(|dy| (0..2).all(|dx| mask.get((2 * x + dx) as u32, (2 * y + dy) as u32)));
                let v = mask.halve().get(x as u32, y as u32);
                assert_eq!(v, all);
                if v {
                    valid += 1;
                    assert_eq!((a[y * nw + x], b[y * nw + x]), (plain[y * nw + x], plain[y * nw + x]));
                }
            }
        }
        assert!(valid > 0 && valid < nw * nh);
    }
}
