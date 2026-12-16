//! The warp resampler (plans/fv/platform.md §3.6 "Resampling rules", §3.10; plans/fv/formats.md
//! §7.2 "Undistorted export"; M1-08): an output image whose pixel centres map to positions of a
//! source image, as for an undistorted image or a virtual view of a photo. One implementation
//! for every consumer: the camera exports call it, and the depth views can move onto it (M4-01).
//! It knows no camera: the caller gives the mapping ([`MapSample`] per output pixel centre),
//! computed in `f64` from its cameras. The GPU form of the photo warp ([`crate::view_warp`],
//! kernel `image.warp`) computes the same mapping in `f32` and filters with the same rules.
//!
//! # Pixel grid
//!
//! The pixel-centre convention of plans/plan.md §3.8: pixel `(i, j)` has its centre at `(i, j)`
//! and covers `[i − 0.5, i + 0.5) × [j − 0.5, j + 0.5)`, in the output and in the source.
//!
//! # Rules
//!
//! 1. **Centre rule, first.** An output pixel is valid only when its centre has a mapping (the
//!    caller's `None` is a ray with no valid projection: outside the valid domain of the
//!    calibration) and the source pixel that holds the mapped position is inside the raster
//!    and usable ([`ValidMask`]). Valid neighbours inside the footprint never make it valid.
//! 2. **Footprint.** The filter follows the local mapping. The output pixel's box
//!    `[−½, ½]²` is subdivided into `nx × ny` sub-pixels, `nx = ⌈‖J eₓ‖⌉` and `ny = ⌈‖J e_y‖⌉`
//!    (`J` the Jacobian at the centre: source pixels per output pixel along each output axis),
//!    each at most [`MAX_SUBDIVISION`] and 1 up to a stretch of [`SUBDIVIDE_ABOVE`]. Each sub-pixel centre is mapped through the caller's
//!    mapping itself, never through `J`, so a curved mapping near the outer field of a wide lens
//!    is followed, and read by bilinear interpolation of its four source pixels. With no shrink
//!    (`n = 1`) this is bilinear interpolation at the centre; a shrink in one rotated direction
//!    subdivides only along the output axes that it stretches (a box filter in the output
//!    following the local mapping, after Greene and Heckbert 1986 and Heckbert 1989). The mean
//!    of bilinear samples placed symmetrically gives a linear source back exactly.
//! 3. **Support.** The nominal footprint is the bilinear weight of every sub-pixel, inside the
//!    raster or not, with a mapping or not (each sub-pixel weighs 1). The support fraction is the
//!    weight on usable source pixels over the nominal weight, computed before anything is
//!    removed; a valid output pixel needs at least [`MIN_SUPPORT`], else it is invalid. The
//!    weights are never negative, so the signed sum of the valid weights equals their absolute
//!    sum (the ratio of platform §3.6 is 1, above any bound): no cancellation, and no fallback
//!    filter is needed.
//! 4. **Value.** The weighted mean of the usable source pixels, the weights normalised over
//!    them: an unusable or outside source pixel never gives colour to a valid output pixel, and
//!    the normalisation never makes the valid region larger. Values are in linear light (the
//!    caller converts 8-bit sRGB with [`srgb_to_linear`] and back with [`linear_to_srgb`],
//!    which clamps, never wraps). The sums run over the sub-pixels in row order and the four
//!    bilinear neighbours in a fixed order, in `f64`: the result does not depend on tiling or
//!    threads.
//! 5. **Tiles.** Output rows are computed in any bands: each pixel depends only on the mapping
//!    of points inside its own box, so tiled and untiled runs are equal.

use crate::mask::ValidMask;

/// The least share of the nominal footprint weight on usable source pixels for a valid output
/// pixel.
pub const MIN_SUPPORT: f64 = 0.5;
/// The most sub-pixels along one output axis: a stronger shrink is filtered with this many
/// (it aliases rather than reading an unbounded window).
pub const MAX_SUBDIVISION: u32 = 16;
/// The stretch up to which one bilinear sample is the footprint. A pinhole at the photo's own
/// focal length stretches by a hair above 1 almost everywhere: 2 × 2 sub-pixels there would blur
/// every image and read four times as much, against an aliasing that the bilinear weights
/// already bound at so small a shrink. The GPU form uses the same value. Measured against the
/// limits 1.0 and 1.5 (pxc-n4ob, `tests/it` `subdivide_limit`): on phone-28 crops the error to
/// an area-averaged render is lower with one sample at a stretch of 1.1 and level at 1.25, and
/// lower with 2 × 2 at 1.5; 2 × 2 costs 5 times the CPU time of one sample.
pub const SUBDIVIDE_ABOVE: f64 = 1.25;

/// The mapping of one output position: the source position and the Jacobian
/// `∂(source x, source y)/∂(output x, output y)`, row-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapSample {
    pub pos: [f64; 2],
    pub jacobian: [f64; 4],
}

impl MapSample {
    /// The sub-pixels per output axis of rule 2.
    pub fn subdivision(&self) -> [u32; 2] {
        let [a, b, c, d] = self.jacobian;
        let n = |l: f64| {
            if !l.is_finite() {
                MAX_SUBDIVISION
            } else if l <= SUBDIVIDE_ABOVE {
                1
            } else {
                (l.ceil() as u32).clamp(1, MAX_SUBDIVISION)
            }
        };
        [n(a.hypot(c)), n(b.hypot(d))]
    }
}

/// The source of a warp: interleaved linear values, `bands` per pixel, rows from the top.
#[derive(Clone, Copy, Debug)]
pub struct WarpSource<'a> {
    pub width: u32,
    pub height: u32,
    pub bands: usize,
    pub values: &'a [f32],
    pub usable: &'a ValidMask,
}

/// Rows of a warped image.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpedRows {
    pub width: u32,
    pub first_row: u32,
    pub rows: u32,
    pub bands: usize,
    /// Linear values, interleaved; 0 in an invalid pixel (never read as data).
    pub values: Vec<f32>,
    pub valid: Vec<bool>,
    /// Output pixels that pass the centre rule but have too little support.
    pub low_support: u64,
    /// Output pixels read with more than one sub-pixel.
    pub subdivided: u64,
}

/// Adds the bilinear sample at `q` to the sums: the usable weight and the weighted values.
fn bilinear(source: &WarpSource<'_>, q: [f64; 2], usable: &mut f64, out: &mut [f64]) {
    let (x0, y0) = (q[0].floor(), q[1].floor());
    let (fx, fy) = (q[0] - x0, q[1] - y0);
    let (w, h) = (i64::from(source.width), i64::from(source.height));
    for (dx, dy, weight) in
        [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)]
    {
        let (sx, sy) = (x0 as i64 + dx, y0 as i64 + dy);
        if weight <= 0.0 || sx < 0 || sy < 0 || sx >= w || sy >= h || !source.usable.get(sx as u32, sy as u32)
        {
            continue;
        }
        *usable += weight;
        let k = (sy as usize * source.width as usize + sx as usize) * source.bands;
        for (o, v) in out.iter_mut().zip(&source.values[k..k + source.bands]) {
            *o += weight * f64::from(*v);
        }
    }
}

/// The filter of rules 2 to 4 for the output pixel at `(x, y)` whose centre maps to `centre`:
/// the weighted mean into `out` and the support fraction, or `None` with no usable weight.
pub fn filter(
    source: &WarpSource<'_>,
    map: &dyn Fn(f64, f64) -> Option<MapSample>,
    x: f64,
    y: f64,
    centre: &MapSample,
    out: &mut [f64],
) -> Option<f64> {
    out.iter_mut().for_each(|v| *v = 0.0);
    let [nx, ny] = centre.subdivision();
    let mut usable = 0.0;
    if nx == 1 && ny == 1 {
        bilinear(source, centre.pos, &mut usable, out);
    } else {
        for ky in 0..ny {
            let oy = y + (f64::from(ky) + 0.5) / f64::from(ny) - 0.5;
            for kx in 0..nx {
                let ox = x + (f64::from(kx) + 0.5) / f64::from(nx) - 0.5;
                if let Some(m) = map(ox, oy) {
                    bilinear(source, m.pos, &mut usable, out);
                }
            }
        }
    }
    if usable <= 0.0 {
        return None;
    }
    out.iter_mut().for_each(|v| *v /= usable);
    Some(usable / f64::from(nx * ny))
}

/// Whether the source pixel that holds a position is inside the raster and usable (rule 1).
pub fn centre_usable(usable: &ValidMask, pos: [f64; 2]) -> bool {
    let (x, y) = ((pos[0] + 0.5).floor(), (pos[1] + 0.5).floor());
    x >= 0.0 && y >= 0.0 && usable.get(x as u32, y as u32)
}

/// Warps output rows `first_row .. first_row + rows` of an output `width` wide (rules 1 to 5).
/// `map` gives the sample of an output position, or `None` when it has no valid projection.
pub fn warp_rows(
    source: &WarpSource<'_>,
    map: &dyn Fn(f64, f64) -> Option<MapSample>,
    width: u32,
    first_row: u32,
    rows: u32,
) -> WarpedRows {
    let bands = source.bands;
    let n = width as usize * rows as usize;
    let mut out = WarpedRows {
        width,
        first_row,
        rows,
        bands,
        values: vec![0.0; n * bands],
        valid: vec![false; n],
        low_support: 0,
        subdivided: 0,
    };
    let mut acc = vec![0.0f64; bands];
    for j in 0..rows {
        let y = f64::from(first_row + j);
        for i in 0..width {
            let x = f64::from(i);
            let Some(centre) = map(x, y) else { continue };
            if !centre_usable(source.usable, centre.pos) {
                continue;
            }
            if centre.subdivision() != [1, 1] {
                out.subdivided += 1;
            }
            match filter(source, map, x, y, &centre, &mut acc) {
                Some(support) if support >= MIN_SUPPORT => {
                    let o = j as usize * width as usize + i as usize;
                    out.valid[o] = true;
                    for (dst, v) in out.values[o * bands..(o + 1) * bands].iter_mut().zip(&acc) {
                        *dst = *v as f32;
                    }
                }
                _ => out.low_support += 1,
            }
        }
    }
    out
}

/// The linear value of every 8-bit sRGB byte (IEC 61966-2-1).
pub fn srgb_to_linear() -> [f32; 256] {
    let mut t = [0.0; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        *v = (if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }) as f32;
    }
    t
}

/// The 8-bit sRGB byte whose linear value is nearest to `lin`, by a search over the table (so
/// the result does not depend on the rounding of an inverse formula); clamped to 0 and 255.
pub fn linear_to_srgb(table: &[f32; 256], lin: f32) -> u8 {
    let (mut lo, mut hi) = (0usize, 255usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let boundary = (table[mid] + table[mid + 1]) * 0.5;
        if lin > boundary { lo = mid + 1 } else { hi = mid }
    }
    lo as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn affine(a: [f64; 4], t: [f64; 2]) -> impl Fn(f64, f64) -> Option<MapSample> {
        move |x, y| {
            Some(MapSample { pos: [a[0] * x + a[1] * y + t[0], a[2] * x + a[3] * y + t[1]], jacobian: a })
        }
    }

    fn ramp(w: u32, h: u32) -> Vec<f32> {
        (0..h).flat_map(|y| (0..w).map(move |x| (x + 3 * y) as f32)).collect()
    }

    /// The identity map copies the source; a half-pixel shift is the bilinear mean; a linear
    /// ramp stays exact under a rotation with a shrink (the weights are symmetric).
    #[test]
    fn warp_reproduces_simple_maps() {
        let (w, h) = (12, 10);
        let values = ramp(w, h);
        let usable = ValidMask::all_valid(w, h);
        let src = WarpSource { width: w, height: h, bands: 1, values: &values, usable: &usable };
        let id = warp_rows(&src, &affine([1.0, 0.0, 0.0, 1.0], [0.0, 0.0]), w, 0, h);
        assert!(id.valid.iter().all(|&v| v));
        assert_eq!(id.values, values);
        let half = warp_rows(&src, &affine([1.0, 0.0, 0.0, 1.0], [0.5, 0.0]), 4, 2, 3);
        assert!((half.values[0] - (values[2 * 12] + values[2 * 12 + 1]) / 2.0).abs() < 1e-5);
        // A rotation by 30° with a shrink of 2.5 along one axis, inside the raster.
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let a = [2.5 * c, -s, 2.5 * s, c];
        let big = ramp(80, 80);
        let usable = ValidMask::all_valid(80, 80);
        let src = WarpSource { width: 80, height: 80, bands: 1, values: &big, usable: &usable };
        let out = warp_rows(&src, &affine(a, [40.0, 40.0]), 6, 0, 6);
        for (k, v) in out.values.iter().enumerate() {
            let (x, y) = ((k % 6) as f64, (k / 6) as f64);
            let p = [a[0] * x + a[1] * y + 40.0, a[2] * x + a[3] * y + 40.0];
            assert!((f64::from(*v) - (p[0] + 3.0 * p[1])).abs() < 1e-3, "{k}: {v} against {p:?}");
        }
        assert_eq!(out.subdivided, 36, "a shrink of 2.5 is read with 3 sub-pixels");
    }

    /// Mask rule first: an unusable source pixel never colours a valid output pixel, the centre
    /// rule decides validity, and tiled and untiled runs give the same output.
    #[test]
    fn invalid_source_never_colours_a_valid_pixel() {
        let (w, h) = (16, 16);
        let mut values = vec![0.25f32; (w * h) as usize];
        let mut usable = ValidMask::all_valid(w, h);
        // A border of unusable pixels with a colour that no valid neighbour has.
        for y in 0..h {
            for x in 0..w {
                if x < 3 || y > 12 {
                    usable.set(x, y, false);
                    values[(y * w + x) as usize] = 9.0;
                }
            }
        }
        let src = WarpSource { width: w, height: h, bands: 1, values: &values, usable: &usable };
        let map = affine([0.9, 0.1, -0.1, 0.9], [0.3, 0.7]);
        let all = warp_rows(&src, &map, w, 0, h);
        assert!(all.valid.iter().any(|&v| v) && all.valid.iter().any(|&v| !v));
        for (k, v) in all.values.iter().enumerate() {
            if all.valid[k] {
                assert!((v - 0.25).abs() < 1e-6, "pixel {k} took the colour of an unusable pixel: {v}");
                let (x, y) = (f64::from(k as u32 % w), f64::from(k as u32 / w));
                let p = map(x, y).map(|m| m.pos).unwrap_or_default();
                assert!(centre_usable(&usable, p), "pixel {k} is valid with an unusable centre");
            }
        }
        let mut tiled = Vec::new();
        for band in [0..5u32, 5..6, 6..16] {
            let part = warp_rows(&src, &map, w, band.start, band.end - band.start);
            tiled.extend(part.values.iter().zip(&part.valid).map(|(v, b)| (*v, *b)));
        }
        let whole: Vec<(f32, bool)> = all.values.iter().copied().zip(all.valid.iter().copied()).collect();
        assert_eq!(tiled, whole);
    }

    #[test]
    fn srgb_round_trip_is_exact() {
        let t = srgb_to_linear();
        assert!((0..=255u8).all(|b| linear_to_srgb(&t, t[b as usize]) == b));
        assert_eq!(linear_to_srgb(&t, 7.0), 255);
        assert_eq!(linear_to_srgb(&t, -1.0), 0);
    }
}
