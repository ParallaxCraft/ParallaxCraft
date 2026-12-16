//! The local contrast option (plans/fv/sparse.md §5.1 row "Local contrast option (for dark
//! scenes)", §5.2 row "Masks"): contrast-limited adaptive histogram equalisation of the grey
//! image before detection, written from Zuiderveld 1994, "Contrast limited adaptive histogram
//! equalization" (Graphics Gems IV).
//!
//! The stated values (Proposal; the default of a measured setting later):
//!
//! | Value | Here |
//! | --- | --- |
//! | Tiles | [`TILES`] × [`TILES`] over the image; pixel x of a w-pixel side is in tile ⌊x · T ÷ w⌋ |
//! | Histogram | [`BINS`] bins over 0..1 (values outside are clamped), of the valid pixels of the tile only |
//! | Clip limit | [`CLIP`] × the mean bin count of the tile; the clipped excess is spread evenly over all bins once, so a bin can end above the limit by that share: the slope of a tile's mapping is at most CLIP + 1 (a plain stretch of 0..1 has slope 1) |
//! | Mapping | the cumulative clipped histogram ÷ the tile's valid count, to 0..1, linear inside a bin |
//! | Interpolation | bilinear between the mappings of the four nearest tile centres; at the image border the nearest tiles repeat |
//! | Mask | a tile with fewer than [`MIN_VALID_SHARE`] of its pixels valid has no mapping of its own; a pixel normalises the weights of the tiles of its interpolation that have one, and keeps its value when none has; an excluded pixel always keeps its value |
//!
//! Linear inside a bin, where the paper gives each bin one output level: the grey image is float
//! (a 16-bit photo has 256 levels inside one bin), and a mapping by steps would put steps into
//! smooth gradients that the difference of Gaussians takes for structure. A valid pixel's output
//! depends only on valid pixels, so a change of the excluded content changes no valid value.

use crate::grey::GreyImage;
use crate::taint::Taint;

/// The tiles along each side of the image.
pub const TILES: usize = 8;
/// The histogram bins over the grey values 0..1.
pub const BINS: usize = 256;
/// The clip limit, a multiple of the mean bin count of a tile.
pub const CLIP: f64 = 2.0;
/// The least share of valid pixels for a tile to have a mapping of its own.
pub const MIN_VALID_SHARE: f64 = 0.25;

/// The bin of a grey value and its place inside the bin (0..1).
fn bin(v: f32) -> (usize, f32) {
    let t = v.clamp(0.0, 1.0) * BINS as f32;
    let b = (t as usize).min(BINS - 1);
    (b, (t - b as f32).clamp(0.0, 1.0))
}

/// The two tiles of a pixel's interpolation along one side and their weights.
fn axis(v: usize, n: usize) -> [(usize, f32); 2] {
    let f = (v as f32 + 0.5) * TILES as f32 / n as f32 - 0.5;
    let f0 = f.floor();
    let a = f - f0;
    let clamp = |i: f32| i.clamp(0.0, (TILES - 1) as f32) as usize;
    [(clamp(f0), 1.0 - a), (clamp(f0 + 1.0), a)]
}

/// The mapping of one tile's histogram of `count` valid pixels: the clipped cumulative histogram
/// at the bin edges, 0 to 1.
fn mapping(hist: &[f64; BINS], count: u64) -> [f32; BINS + 1] {
    let n = count as f64;
    let limit = CLIP * n / BINS as f64;
    let mut clipped = *hist;
    let mut excess = 0.0;
    for v in &mut clipped {
        if *v > limit {
            excess += *v - limit;
            *v = limit;
        }
    }
    let share = excess / BINS as f64;
    let mut cdf = [0f32; BINS + 1];
    let mut sum = 0.0;
    for (b, v) in clipped.iter().enumerate() {
        sum += v + share;
        cdf[b + 1] = (sum / n) as f32;
    }
    cdf
}

/// Equalises the local contrast of `image` in place; `excluded` (the image's taint) marks the
/// pixels that take no part and keep their values.
pub(crate) fn equalise(image: &mut GreyImage, excluded: Option<&Taint>) {
    let (w, h) = (image.width, image.height);
    if w == 0 || h == 0 || image.data.len() != w * h {
        return;
    }
    let tile = |v: usize, n: usize| v * TILES / n;
    let is_excluded = |x: usize, y: usize| excluded.is_some_and(|e| e.at(x, y));
    let mut hists = vec![[0f64; BINS]; TILES * TILES];
    let mut pixels = vec![0u64; TILES * TILES];
    let mut valid = vec![0u64; TILES * TILES];
    for y in 0..h {
        let row = tile(y, h) * TILES;
        for x in 0..w {
            let t = row + tile(x, w);
            pixels[t] += 1;
            if !is_excluded(x, y) {
                valid[t] += 1;
                hists[t][bin(image.data[y * w + x]).0] += 1.0;
            }
        }
    }
    let maps: Vec<Option<[f32; BINS + 1]>> = (0..TILES * TILES)
        .map(|t| {
            let enough = valid[t] > 0 && valid[t] as f64 >= MIN_VALID_SHARE * pixels[t] as f64;
            enough.then(|| mapping(&hists[t], valid[t]))
        })
        .collect();
    let columns: Vec<[(usize, f32); 2]> = (0..w).map(|x| axis(x, w)).collect();
    for y in 0..h {
        let rows = axis(y, h);
        for (x, xs) in columns.iter().enumerate() {
            if is_excluded(x, y) {
                continue;
            }
            let v = &mut image.data[y * w + x];
            let (b, f) = bin(*v);
            let (mut sum, mut weight) = (0f32, 0f32);
            for (ty, wy) in rows {
                for &(tx, wx) in xs {
                    let wt = wy * wx;
                    if wt <= 0.0 {
                        continue;
                    }
                    if let Some(cdf) = &maps[ty * TILES + tx] {
                        sum += wt * (cdf[b] + f * (cdf[b + 1] - cdf[b]));
                        weight += wt;
                    }
                }
            }
            if weight > 0.0 {
                *v = sum / weight;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deviation(values: &[f32]) -> f32 {
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt()
    }

    /// Contrast-limited and with the mask rules (Zuiderveld 1994; sparse §5.2 row "Masks"): a
    /// dark, low-contrast area gains contrast, but at most by the clip's bound on the slope of a
    /// mapping (CLIP + 1), where a plain equalisation would stretch its five bins about fifty
    /// times; with a mask, the tiles with too few valid pixels give no correction, so a valid
    /// pixel whose interpolation has only such tiles keeps its value, as every excluded pixel
    /// does. Guards a missing or wrong clip, a no-op mapping, and thin tiles or excluded pixels
    /// steering the result.
    #[test]
    fn local_contrast_is_limited_and_skips_tiles_with_few_valid_pixels() {
        let (w, h) = (128, 128);
        let mut state = 7u64;
        let mut noise = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        // The left half dark (0.02..0.04), the right half bright and textured (0.2..0.8).
        let data: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.02 + 0.02 * noise() } else { 0.2 + 0.6 * noise() })
            .collect();
        let original = GreyImage { width: w, height: h, data };
        let mut out = original.clone();
        equalise(&mut out, None);
        // Pixels whose interpolation has dark tiles only (tile width 16: x < 40).
        let dark = |image: &GreyImage| -> Vec<f32> {
            (8..120).flat_map(|y| (8..40).map(move |x| (x, y))).map(|(x, y)| image.data[y * w + x]).collect()
        };
        let gain = deviation(&dark(&out)) / deviation(&dark(&original));
        assert!(gain > 2.0 && gain <= 1.02 * (CLIP as f32 + 1.0), "gain {gain}");

        // Tiles 0..3 × 0..3 have one valid pixel in 16, below MIN_VALID_SHARE.
        let excluded = Taint::from_fn(w, h, |x, y| x < 48 && y < 48 && (x % 4 != 0 || y % 4 != 0));
        let mut out = original.clone();
        equalise(&mut out, Some(&excluded));
        let mut changed = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let (before, after) = (original.data[y * w + x], out.data[y * w + x]);
                if excluded.at(x, y) || (x < 40 && y < 40) {
                    assert_eq!(before.to_bits(), after.to_bits(), "({x}, {y})");
                } else if x >= 72 {
                    changed = (changed.0 + usize::from(before != after), changed.1 + 1);
                }
            }
        }
        assert!(changed.0 * 10 > changed.1 * 9, "{changed:?}");
    }
}
