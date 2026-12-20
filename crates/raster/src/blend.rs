//! The blend of the observed colours: a masked Laplacian pyramid in linear light (crate document,
//! "The blend"; plans/fv/dense.md §5.14a, the item "Blend in linear light with a Laplacian
//! pyramid", DP-093).
//!
//! The input of a window of the raster is, per observed pixel, the colour of its selected image
//! (the seam selection: the recorded source of [`Pixels`]; with the default seams after the ramp
//! near the edges of each image's data, [`ramp`], and the move of the specks of one photo within
//! another to their second sources, [`specks`]) and the colour of its second valid
//! image ([`Second`]: the image across the nearest seam, crate document "Colour"), or none when
//! the pixel has exactly one valid source. Per image `i`:
//!
//! - its validity weight `V_i` is 1 where it gave one of the two colours, and past them where it
//!   has a colour from a pair (below); its seam weight `T_i` where it is the selected image of a
//!   pixel with a second source a ramp ([`HELD_LOW`]) of the share of the observed pixels under a
//!   binomial kernel of radius 7 ([`SOFT`]) about the pixel where it is a source (where the pixels
//!   selected as other images mostly hold it as their second source, [`ACROSS_LOW`], 1 less the
//!   excess of the second source's share over it), times the share of the pixels selected as it
//!   among those selected as it or as the second source under the same kernel (a seam between the
//!   two is soft over seven pixels on each side at level 0), 1 where the pixel has one source, and
//!   1 less the selected image's weight where it is the second source (`T_i ≤ V_i`, the seam
//!   weights of a pixel sum to 1): near the edge of the selected image's sources (its frame edge,
//!   a junction, a pixel of a third image) the pixel is the second source's at level 0, and its own
//!   image takes the finest band back over a few pixels;
//! - its colour `C_i` where it is a source (linear light), with a colour weight `O_i` of 1 there;
//!   past its validity, at an observed pixel with two sources where its pair with one of them has
//!   an estimate ([`pairs`]: the gain of one photo over the other, low-passed over the pixels where
//!   both are sources), the colour of that source at that gain, with a colour weight `O_i` of
//!   [`PAST_COLOUR_WEIGHT`]; its difference to the mosaic `D_i`: its colour less the selected
//!   colour (none where it is the selected image);
//! - its masked Gaussian pyramid on the common lattice: sample `k` of level `l + 1` sits at sample
//!   `2k` of level `l` (pixel `2^(l+1) k` of the raster), and a level is the binomial kernel
//!   `[1 4 6 4 1] / 16` summed over the samples that exist (Burt and Adelson 1983, a = 0.375),
//!   applied to `O_i · C_i`, `O_i`, `V_i · D_i`, `V_i` and `T_i`; the value of a level is a
//!   weighted sum over the summed validity, `O_i` for the colour (normalised convolution);
//! - its band of level `l` is its value there less the expansion of its value of level `l + 1`
//!   (the same kernel scaled by two, normalised by the expanded weights); the top level is its
//!   value: of `C_i` up to the [`FINE_LEVELS`], of `D_i` above them, where each level also adds
//!   the band of the mosaic `M` of the selected colours (its pyramid over the observed pixels).
//!
//! Each level mixes the bands of the images by their seam weights of that level, each faded by
//! the share of the level's observed pixels that the image's validity holds, normalised
//! by their sum: an image's band exists wherever its seam weight is above zero (its validity holds
//! its selection), so a missing band never enters as black, and the empty pixels never enter.
//! The fade of a share is 1 at a share of 1, falls linearly to a floor of 0.001 at a share of
//! [`FADE_LOW`] and stays there below: an image whose validity holds only part of the kernel
//! (past its frame edge, or past the band where it is a second source) gives way to an image that
//! holds all of it, so at a seam along a frame edge the image valid on both sides takes the coarse
//! bands and the seam is blended on the side where both are valid. The collapse adds the mixed
//! band of each level to the expansion of the level above normalised by the observed pixels (the
//! sum of the seam weights): the blended colour, clamped to 0 … 1 and stored as 8-bit sRGB. A
//! blended colour with a channel below 0 takes each channel within the span of the pixel's two
//! sources (its own colour and its second's): the bands of photos that differ much (dense specks of
//! many photos with parallax, an edge two photos place apart), mixed with other weights on each
//! level, are not a convex mix, and clamped per channel such a colour was a saturated or black
//! dot (pxc-n7n8: with one gain per pair, [`pairs`], and [`PAST_COLOUR_WEIGHT`], on `gopro-415`'s
//! replayed layers the pixels near seams far in colour from both their sources fell from 7196 to
//! 1608 per million, and the seam excess from 0.811 to 0.786 grey levels, with the own colour at
//! such pixels). The span, not the own colour: where two photos place an edge apart, the pixels of
//! one photo's bright side within the other's dark side fall below 0 in a patch, and with the own
//! colour each took the bright side among dark blended neighbours, a grey patch with a speckled
//! rim (pxc-x2ph: the scale card of `gopro-415`; on its replayed card region the two-source pixels
//! that stand out of their 3 × 3 neighbourhood by 40 levels fell from 34 to 18 per million, on a
//! 14-megapixel region from 126 to 109, seam excess and colours far from both sources the same).
//! Where an image's validity holds the kernel, its colour's bands are those of the mosaic and its
//! difference's, and the two forms agree.
//!
//! Where it does not, the forms differ. The difference is none on the image's own region, so a
//! difference's band carries the mosaic's step across a seam where the image's validity ends (a
//! frame edge, a junction: 85 % of `gopro-415`'s seam pixel pairs lack the image across as the
//! second source on one side or both); on level 0 that step is the sharpest part of the seam,
//! and the colour's band has none of it (pxc-9p2k: the seam excess of `gopro-415`'s replayed
//! layers fell from 2.34 grey levels to 1.66). The colour form on the coarser levels levels the
//! steps further, but there an image's colour is a mean over part of the kernel: photos that
//! agree differ by the texture between the parts, and an image's colour spreads into the holes
//! of its validity; the colour form holds levels 0 and 1, where the colours past validity
//! (below) fill those holes ([`FINE_LEVELS`]). The difference form spreads only differences
//! (pxc-erho: a floor of four photos that agree, 6 levels, colour error to the pattern 0.066 with
//! the colour form on all levels, 0.0027 with the differences, 0.0025 with no blend). Photos that
//! agree give the mosaic.
//!
//! Past an image's validity its difference is not known, and taken as none an image whose
//! validity ends at a seam carried the mosaic's step in its coarse bands (pxc-3a6d). So there, at a
//! pixel with two sources, the image takes the colour of a source at its gain over that source,
//! low-passed over the pixels where both are sources ([`pairs`]): a photo's exposure carries past
//! its frame edge and its validity holds the kernels of the levels about the seam, so the seam is
//! blended as where both photos are valid; photos that agree have a gain of 1 and give the mosaic,
//! with no texture of their own past their validity. A pixel with one source gives no colour past
//! validity (the image valid across keeps the pixel and takes the seam on its own side), and the
//! share of level 0's seam weights counts only sources, so at a frame edge the pixel still goes to
//! its second source at the finest level. On `gopro-415`'s replayed layers the seam excess fell from
//! 1.57 grey levels to 0.81 (0.90 with an estimate only where the pair holds 1/64 of its footprint,
//! 0.99 with that and the colours past validity counted in level 0's shares). In the colours of
//! the fine levels the colours past validity weigh less than the image's own
//! ([`PAST_COLOUR_WEIGHT`]): at a speck of a photo its band is its colour less a mean about it, and
//! colours past its validity at the gain of a few pixels that differ in content made that mean far
//! brighter or darker than the photo. On level 1 they also stand for the image where its validity
//! has a hole, so its own colour does not spread there (pxc-3n52: with the soft seam at level 0,
//! on the 14-megapixel region of `gopro-415`'s replayed layers the seam excess fell from 0.540 grey
//! levels to 0.495, the reference run 0.289 at the same places; the seams of specks of one photo
//! within another and of slivers, where no image covers both sides, keep most of the rest).
//!
//! A pixel with exactly one valid source then takes that image's colour, whatever the weights of
//! the other images on coarser levels; pixel states, reasons and the recorded source do not
//! change, so the observed pixels are those of the colour step.
//!
//! # The window and the split
//!
//! Every value is a fixed function, in a fixed order of operations (the kernel's taps in order, the
//! images in ascending id; the shares of level 0 and the sums of the pairs are of whole numbers), of
//! a fixed neighbourhood of the common lattice. A pixel's blended
//! colour reads the input less than [`reach`] pixels away, so a window that holds a rectangle
//! and that many pixels around it (or the raster's border) gives that rectangle the colours of
//! the whole raster blended at once, bit for bit: the result does not depend on the split. Only
//! the pairs read the whole window; the pyramids work on the pixels within [`pyramid_reach`] of
//! the rectangle (pxc-3a6d: over all of it they took 14 % more time).

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::grid::{NO_SOURCE, Pixels, Rect, State, linear_to_srgb, srgb_to_linear};
use crate::pyramid::{Plane, expand_sum, reduce_sum_onto};

mod pairs;
mod ramp;
mod specks;

use pairs::Pairs;
pub use ramp::{RAMP, ramp, ramp_reach};
pub use specks::{SPECK, VOTE, specks, specks_reach};

/// The pixels around a rectangle whose input its blend with `levels` levels above level 0 reads:
/// the pyramid's reach ([`pyramid_reach`]), for the colour of an image past its validity at a
/// pixel read there the pixels about it that the estimate of the pair reads
/// ([`pairs::fill_reach`]), about those the pixels that their move as specks reads
/// ([`specks_reach`]; [`specks`] after the ramp), and about those the pixels that their move by
/// the ramp near the edges of the images' data reads ([`ramp_reach`]; [`ramp`] on the window
/// before the blend).
pub fn reach(levels: u32) -> u32 {
    pyramid_reach(levels) + pairs::fill_reach(levels) + specks_reach() + ramp_reach()
}

/// The pixels around a rectangle whose image colours its pyramid of `levels` levels reads: the
/// band of level `l` reads less than `6 · 2^l` pixels about its sample, the collapse from level
/// `l` less than `2^(l+1)` more, and the top level `L` its own `2^(L+1)` and the collapse
/// `2^(L+1)`, so `4 · 2^L − 4`, and the seam weights of level 0 read seven pixels more (the
/// radius of the kernel of their shares, [`SOFT`]). A pixel farther than this from every seam has
/// only its selected image's weight on every level.
pub fn pyramid_reach(levels: u32) -> u32 {
    (4u32 << levels.min(24)) - 4 + SOFT as u32
}

/// The pixels of `window` within `r` pixels of `target` along each axis.
fn about(window: &Rect, target: &Rect, r: u32) -> Rect {
    let x0 = target.x0.saturating_sub(r).max(window.x0);
    let y0 = target.y0.saturating_sub(r).max(window.y0);
    let x1 = (target.x0 + target.w).saturating_add(r).min(window.x0 + window.w);
    let y1 = (target.y0 + target.h).saturating_add(r).min(window.y0 + window.h);
    Rect { x0, y0, w: x1 - x0, h: y1 - y0 }
}

/// The radius of the kernel of the soft seam at level 0 ([`selection_weights`]): within it of a
/// seam the selected image's seam weight falls with the share of the pixels selected as the
/// second source, and within it of the edge of the selected image's sources with their share
/// ([`HELD_LOW`]). Ours, pxc-3n52: on the 14-megapixel region of `gopro-415`'s replayed layers
/// (with the colour form on levels 0 and 1, [`FINE_LEVELS`], the colours past validity at 0.5)
/// the seam excess was 0.508 grey levels with a hard seam at level 0, 0.494 with a radius of 2 and
/// 0.490 with 3 (the reference run 0.289 at the same places), the colour of the ghosting test's
/// minority object about it 0.0137 hard and 0.0131 with 3. Ours, pxc-zmjq: with the specks moved
/// ([`specks`]), on that region 0.453 with 3, 0.449 with 4, 0.445 with 5 and 0.439 with 7 (the
/// reference run 0.264 at the same places), the minority object 0.0104 with 3 and 0.0103 with 5
/// and 7; on the whole of `gopro-415` the judge's seam excess 0.327 with 3 and 0.316 with 7 (the
/// reference run 0.288 at the same places), its sharpness 0.945 and 0.942 of the control, its
/// agreement 0.673 and 0.675.
const SOFT: usize = 7;

/// The kernel of the soft seam at level 0, per axis: binomial, of radius [`SOFT`] (its square
/// sums to `4^(2 SOFT)`, below 2^32).
const SOFT_KERNEL: [u32; 2 * SOFT + 1] = binomial();

const _: () = assert!(4 * SOFT < 32, "the soft seam's sums pass 2^32");

/// The binomial coefficients of `N − 1`: a row of Pascal's triangle.
const fn binomial<const N: usize>() -> [u32; N] {
    let mut k = [0u32; N];
    k[0] = 1;
    let mut n = 1;
    while n < N {
        let mut i = n;
        while i > 0 {
            k[i] += k[i - 1];
            i -= 1;
        }
        n += 1;
    }
    k
}

/// The second valid source of each pixel of a rectangle, beside its [`Pixels`] (whose source is
/// the selected image): the image id, [`NO_SOURCE`] where the pixel has one valid source (or is
/// not observed), and its colour (8-bit sRGB, 3 per pixel).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Second {
    pub source: Vec<u32>,
    pub rgb: Vec<u8>,
}

impl Second {
    /// No second source at any of `n` pixels.
    pub fn none(n: usize) -> Self {
        Self { source: vec![NO_SOURCE; n], rgb: vec![0; 3 * n] }
    }

    /// Copies a rectangle `src` of width `src_w` into this one of width `w` at (x, y).
    pub fn blit(&mut self, w: u32, x: u32, y: u32, src: &Second, src_w: u32) {
        let n = src_w as usize;
        if n == 0 {
            return;
        }
        for (r, row) in src.source.chunks(n).enumerate() {
            let d = (y as usize + r) * w as usize + x as usize;
            self.source[d..d + n].copy_from_slice(row);
            self.rgb[3 * d..3 * (d + n)].copy_from_slice(&src.rgb[3 * r * n..3 * (r + 1) * n]);
        }
    }

    /// The rectangle `rect` of this one of width `w`, as its own.
    pub fn crop(&self, w: u32, rect: &Rect) -> Second {
        let mut out = Second::none(rect.w as usize * rect.h as usize);
        let n = rect.w as usize;
        for r in 0..rect.h as usize {
            let s = (rect.y0 as usize + r) * w as usize + rect.x0 as usize;
            out.source[r * n..(r + 1) * n].copy_from_slice(&self.source[s..s + n]);
            out.rgb[3 * r * n..3 * (r + 1) * n].copy_from_slice(&self.rgb[3 * s..3 * (s + n)]);
        }
        out
    }
}

/// The samples of a level along each side of a raster of `size`.
fn dims(size: (u32, u32), level: u32) -> (u32, u32) {
    let d = |n: u32| (u64::from(n).div_ceil(1u64 << level.min(32))) as u32;
    (d(size.0), d(size.1))
}

/// The samples `[first, end)` of the level above whose kernel meets the samples `[lo, hi)` of a
/// level, within the `n` samples of the level above.
fn grown(lo: u32, hi: u32, n: u32) -> (u32, u32) {
    // Sample k meets 2k − 2 ..= 2k + 2: k from ceil((lo − 2) / 2) to floor((hi + 1) / 2).
    let first = (i64::from(lo) - 1).div_euclid(2).max(0);
    let end = ((i64::from(hi) + 1).div_euclid(2) + 1).min(i64::from(n)).max(first);
    (first as u32, end as u32)
}

/// The window of the level above `p` that [`grown`] gives, within `n` samples per side.
fn grown_window(p: &Plane, n: (u32, u32)) -> (u32, u32, u32, u32) {
    let (x0, x1) = grown(p.x0, p.x0 + p.w, n.0);
    let (y0, y1) = grown(p.y0, p.y0 + p.h, n.1);
    (x0, y0, x1 - x0, y1 - y0)
}

/// One level of an image's pyramid: its weighted colour with its colour weight and its weighted
/// difference to the mosaic (linear light; the colour only up to the level above the
/// [`FINE_LEVELS`]), its validity weight and its seam weight, on one window.
struct ImageLevel {
    /// The weighted colour and its weight (1 where the image is a source, [`PAST_COLOUR_WEIGHT`]
    /// past its validity).
    colour: Option<([Plane; 3], Plane)>,
    diff: [Plane; 3],
    valid: Plane,
    seam: Plane,
}

impl ImageLevel {
    /// Level `l` (above 0): every plane summed by the kernel at every sample of the level above
    /// that the kernel meets (so a window's values do not depend on how far the window reaches).
    fn reduce(&self, n: (u32, u32), l: u32) -> ImageLevel {
        let (x0, y0, w, h) = grown_window(&self.valid, n);
        let r = |p: &Plane| reduce_sum_onto(p, x0, y0, w, h);
        let colour = self
            .colour
            .as_ref()
            .filter(|_| l <= FINE_LEVELS + 1)
            .map(|(c, own)| (c.each_ref().map(r), r(own)));
        ImageLevel { colour, diff: self.diff.each_ref().map(r), valid: r(&self.valid), seam: r(&self.seam) }
    }

    /// The weighted colour on a fine level, else the weighted difference to the mosaic, and the
    /// weight they are summed with.
    fn values(&self, fine: bool) -> (&[Plane; 3], &Plane) {
        match (&self.colour, fine) {
            (Some((c, own)), true) => (c, own),
            _ => (&self.diff, &self.valid),
        }
    }
}

/// One mixed level: the seam-weighted bands of the images and their summed seam weights, and
/// the support of the level: the observed pixels summed as the validities are, on the level and
/// expanded from the level above.
struct Mixed {
    band: [Plane; 3],
    seam: Plane,
    observed: Plane,
    expanded: Option<Plane>,
    /// The selected colours of the observed pixels summed as `observed` (the mosaic's pyramid).
    mosaic: [Plane; 3],
}

/// The box `[x0, y0, x1, y1)` of each image's valid pixels in the window (window pixels), for the
/// images with a seam weight above zero in it (the selected image of a pixel, or its second source
/// where the selection's weight is below 1: [`selection_weights`]), in ascending id. An image with
/// none has no weight on any level of the window, and leaving it out does not change a value.
fn image_boxes(window: &Rect, px: &Pixels, second: &Second, selection: &[f32]) -> Vec<(u32, [usize; 4])> {
    let w = window.w as usize;
    let mut boxes: BTreeMap<u32, ([usize; 4], bool)> = BTreeMap::new();
    for (p, &state) in px.state.iter().enumerate() {
        if state != State::Observed as u8 {
            continue;
        }
        let (x, y) = (p % w, p / w);
        for (id, weighted) in [(px.source[p], true), (second.source[p], selection[p] < 1.0)] {
            if id == NO_SOURCE {
                continue;
            }
            let e = boxes.entry(id).or_insert(([x, y, x + 1, y + 1], false));
            e.0 = [e.0[0].min(x), e.0[1].min(y), e.0[2].max(x + 1), e.0[3].max(y + 1)];
            e.1 |= weighted;
        }
    }
    boxes.into_iter().filter(|(_, (_, weighted))| *weighted).map(|(id, (b, _))| (id, b)).collect()
}

/// The selected image's seam weight at level 0 of each pixel of the window (row order): where the
/// pixel has a second source, the ramp ([`held`]) of the share of the observed pixels under the
/// kernel [`SOFT_KERNEL`]² about it where the selected image is a source (its colours past its
/// validity do not count: [`pairs`]; where the pixels selected as other images mostly hold it as
/// their second source, [`ACROSS_LOW`], 1 less the excess of the second source's share where it is
/// a source over that share), times the share of the observed pixels selected as it among
/// those selected as it or as the second source under the same kernel (the soft seam: within
/// [`SOFT`] pixels of a seam between the two the pixel takes some of the second's finest band); 1
/// elsewhere. The rest of the pixel's seam weight is its second source's.
fn selection_weights(window: &Rect, px: &Pixels, second: &Second) -> Vec<f32> {
    let (w, h) = (window.w as usize, window.h as usize);
    let observed = |p: usize| px.state[p] == State::Observed as u8;
    let selected = |p: usize| if observed(p) { px.source[p] } else { NO_SOURCE };
    let mut out = vec![1.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        // The rows of the soft seam's square about the row: the last pixel of the run of one
        // selected image from each pixel.
        let rows = y.saturating_sub(SOFT)..(y + SOFT + 1).min(h);
        let runs: Vec<Vec<u32>> = rows
            .clone()
            .map(|r| {
                let mut end = vec![0u32; w];
                for x in (0..w).rev() {
                    let same = x + 1 < w && selected(r * w + x + 1) == selected(r * w + x);
                    end[x] = if same { end[x + 1] } else { x as u32 };
                }
                end
            })
            .collect();
        for (x, o) in row.iter_mut().enumerate() {
            let p = y * w + x;
            if !observed(p) || second.source[p] == NO_SOURCE {
                continue;
            }
            let a = px.source[p];
            // The square selected as `a` alone (each of its rows one run): shares of 1.
            let (x0, x1) = (x.saturating_sub(SOFT), (x + SOFT).min(w - 1));
            let alone =
                rows.clone().zip(&runs).all(|(r, end)| selected(r * w + x0) == a && end[x0] as usize >= x1);
            if alone {
                *o = held(1.0);
                continue;
            }
            let b = second.source[p];
            // Sums of whole numbers below 2^32 ([`SOFT_KERNEL`]): exact in any order. `all`: the
            // observed pixels; `kept` and `kept_b`: those where `a`, `b` is a source; `sa`, `sb`:
            // those selected as `a`, as `b` and not `a`.
            let (mut sa, mut sb, mut kept, mut kept_b, mut all) = (0u32, 0u32, 0u32, 0u32, 0u32);
            for (j, ky) in SOFT_KERNEL.iter().enumerate() {
                let Some(yy) = (y + j).checked_sub(SOFT).filter(|&v| v < h) else { continue };
                for (i, kx) in SOFT_KERNEL.iter().enumerate() {
                    let Some(xx) = (x + i).checked_sub(SOFT).filter(|&v| v < w) else { continue };
                    let q = yy * w + xx;
                    let k = ky * kx * u32::from(observed(q));
                    let (s, t) = (px.source[q], second.source[q]);
                    let (sel_a, sel_b) = (u32::from(s == a), u32::from(s == b));
                    all += k;
                    sa += k * sel_a;
                    sb += k * sel_b * (1 - sel_a);
                    kept += k * (sel_a | u32::from(t == a));
                    kept_b += k * (sel_b | u32::from(t == b));
                }
            }
            // `sa`, `kept` and `all` hold the pixel itself, so the shares are defined.
            let share = (f64::from(kept) / f64::from(all)) as f32;
            // Where the pixels selected as other images (`all - sa`) mostly hold `a` as their second
            // source (`kept - sa`: a seam held from the far side), `a` gives its finest band to `b`
            // only as far as `b`'s sources hold more of the kernel.
            let (others, held_across) = (all - sa, kept - sa);
            let across = if others == 0 { 1.0 } else { (f64::from(held_across) / f64::from(others)) as f32 };
            let share = if across >= ACROSS_LOW {
                let share_b = (f64::from(kept_b) / f64::from(all)) as f32;
                1.0 - (share_b - share).max(0.0)
            } else {
                share
            };
            *o = held(share) * (f64::from(sa) / f64::from(sa + sb)) as f32;
        }
    });
    out
}

/// Level 0 of image `id` in the window, whose valid pixels lie in the box `[x0, y0, x1, y1)`,
/// with the selected images' seam weights `selection` ([`selection_weights`]): where it is a
/// source, its colour; past its validity, where the pairs give it one ([`pairs`]), that colour,
/// with a validity weight of 1 and no seam weight.
fn image_level(
    window: &Rect,
    px: &Pixels,
    second: &Second,
    selection: &[f32],
    pairs: &Pairs,
    id: u32,
    [x0, y0, x1, y1]: [usize; 4],
) -> ImageLevel {
    let (w, h) = (window.w as usize, window.h as usize);
    // Its colours past its validity: at the observed pixels with two sources, of which it is
    // neither, within the reach of the estimates about its valid pixels.
    let partners = pairs.partners(id);
    let past: Vec<(u32, u32, [f32; 3])> = if partners.is_empty() {
        Vec::new()
    } else {
        let r = pairs.reach();
        let (fx0, fx1) = (x0.saturating_sub(r), (x1 + r).min(w));
        let active = pairs.active(partners, window);
        let active = &active;
        (y0.saturating_sub(r)..(y1 + r).min(h))
            .into_par_iter()
            .flat_map_iter(|y| {
                let mut row = pairs.row(window, y);
                active.runs(window, y, fx0, fx1).into_iter().flat_map(|(a, b)| a..b).filter_map(move |x| {
                    let p = y * w + x;
                    let (s, t) = (px.source[p], second.source[p]);
                    if px.state[p] != State::Observed as u8 || t == NO_SOURCE || s == id || t == id {
                        return None;
                    }
                    let c = pairs.fill(partners, window, px, second, x, &mut row)?;
                    Some((x as u32, y as u32, c.map(|v| v as f32)))
                })
            })
            .collect()
    };
    let [x0, y0, x1, y1] = past.iter().fold([x0, y0, x1, y1], |b, &(x, y, _)| {
        let (x, y) = (x as usize, y as usize);
        [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)]
    });
    let (pw, ph) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let (gx, gy) = (window.x0 + x0 as u32, window.y0 + y0 as u32);
    let zero = || Plane::zeros(gx, gy, pw, ph);
    let (mut colour, mut own) = ([zero(), zero(), zero()], zero()); // the colour and its weight
    let mut out = ImageLevel { colour: None, diff: [zero(), zero(), zero()], valid: zero(), seam: zero() };
    for r in 0..ph as usize {
        for c in 0..pw as usize {
            let p = (y0 + r) * w + x0 + c;
            if px.state[p] != State::Observed as u8 {
                continue;
            }
            let q = r * pw as usize + c;
            // The image's colour: the selected one where it is the selected image, the second
            // source's where it is the second source.
            let (rgb, seam) = if px.source[p] == id {
                (&px.rgb, selection[p])
            } else if second.source[p] == id {
                (&second.rgb, 1.0 - selection[p])
            } else {
                continue;
            };
            for k in 0..3 {
                let c = srgb_to_linear(rgb[3 * p + k]);
                colour[k].v[q] = c as f32;
                out.diff[k].v[q] = (c - srgb_to_linear(px.rgb[3 * p + k])) as f32;
            }
            out.seam.v[q] = seam;
            out.valid.v[q] = 1.0;
            own.v[q] = 1.0;
        }
    }
    for &(x, y, c) in &past {
        let (x, y) = (x as usize, y as usize);
        let (p, q) = (y * w + x, (y - y0) * pw as usize + x - x0);
        for k in 0..3 {
            colour[k].v[q] = PAST_COLOUR_WEIGHT * c[k];
            out.diff[k].v[q] = (f64::from(c[k]) - srgb_to_linear(px.rgb[3 * p + k])) as f32;
        }
        own.v[q] = PAST_COLOUR_WEIGHT;
        out.valid.v[q] = 1.0;
    }
    out.colour = Some((colour, own));
    out
}

/// The share of the observed pixels under the kernel that an image's validity holds at and below
/// which its seam weight is faded to [`FADE_FLOOR`] ([`fade`]; ours, pxc-0z1r and pxc-9p2k: on
/// `gopro-415`'s unblended layers the seam excess of the whole raster was 2.34 grey levels from a
/// share of 0.75, 1.98 from 0.95 and 1.86 from 0.99 with the differences on every level, 1.66
/// from 0.95 and 1.57 from 0.99 with the colours on level 0 ([`FINE_LEVELS`]); with the
/// differences on the frame edge of the raster tests 3.78, 1.79 and 0.39 of 41.7 unblended, and
/// the exposure step 3.76, 3.38 and 3.20 of 11.2).
const FADE_LOW: f32 = 0.99;

/// The weight of an image's colours past its validity in its colours of the fine levels, where
/// its own colours weigh 1 (module document; ours, pxc-n7n8: on a region of `gopro-415`'s replayed
/// layers, with one gain per pair and a colour below 0 left to the pixel's own, the colour form on
/// level 0 only, the seam excess was 1.120 grey levels at 1, 1.077 at 0.3, 1.059 at 0.1 and 1.053
/// at 0, and the colour of the minority object of the ghosting filter's test about it 0.0016,
/// 0.0086, 0.0118 and 0.0139 of 0.015 allowed). With the colour form on levels 0 and 1
/// ([`FINE_LEVELS`]) these colours also fill the holes of the image's validity on level 1, where
/// its own colour would spread (pxc-3n52: on the 14-megapixel region of `gopro-415`'s replayed
/// layers after the ramp, with the soft seam [`SOFT`], the seam excess was 0.484 grey levels at
/// 0.4, 0.490 at 0.5 and 0.495 at 0.6, 0.540 with level 0 alone at 0.1 and no soft seam, the
/// reference run 0.289 at the same places; the minority object's colour 0.0160, 0.0131 and 0.0104,
/// 0.0118 before).
const PAST_COLOUR_WEIGHT: f32 = 0.6;

/// The levels from level 0 up to which each image's bands are of its own colours; above them they
/// are of its difference to the mosaic, with the mosaic's bands added (module document). Ours,
/// pxc-9p2k: on `gopro-415`'s replayed layers the seam excess was 2.34 grey levels with none (the
/// difference form on every level), 1.66 with level 0, 0.82 with levels 0 to 2, 0.49 to level 4
/// and 0.44 with all; but from level 1 up an image's own colour spreads into the holes of its
/// validity, and the colour of an object that the ghosting filter cut from a photo came back
/// about the object (the error there 0.032 to the pattern at level 1, 0.015 allowed). The colours
/// past validity at [`PAST_COLOUR_WEIGHT`] fill those holes where a pair gives them (pxc-3n52:
/// level 1 at 0.6, error 0.0104; to level 2 at 1 the ghosting test's pole was at 0.0053 of 0.0050
/// allowed, and the colour form on level 1 with the colours past validity at 0.1 0.0276).
const FINE_LEVELS: u32 = 1;

/// The least factor of the fade: an image's band stays defined wherever its seam weight is.
const FADE_FLOOR: f32 = 1.0e-3;

/// The share of the observed pixels under the soft seam's kernel ([`SOFT_KERNEL`]²) about a pixel
/// where its selected image is a source, at and below which that image's seam weight at level 0 is
/// faded to [`FADE_FLOOR`], rising linearly to its full weight at a share of 1 ([`held`]): within
/// about three pixels of the edge of the image's sources (its frame edge, a junction, a pixel of a
/// third image) the pixel is its second source's at level 0, and over the next two pixels the image
/// takes its finest band back. Ours, pxc-m3us: the fade was of the share under the kernel
/// `[1 4 6 4 1]²` from 0.99, all or nothing within two pixels; one pixel of another image there
/// gave the finest band to the second source, which at a seam where only one side holds the image
/// across (x|o) is a third photo on the other side, with a step at the seam. On `gopro-415`'s two
/// regions of kit-0d16 replayed (main's moves and blend, the judge's seam pairs at our seams, net
/// of their controls) all seams were 0.0763 and 0.0799, the x|o seams 0.1649 and 0.1099 and the
/// blend's part there (the output's step less each photo's own) +0.065/+0.047 and +0.057/+0.060;
/// with this ramp from 0.75, 0.85, 0.90, 0.95 and 0.99 all seams 0.0775, 0.0733, 0.0718, 0.0697 and
/// 0.0720 on the first region and 0.0795, 0.0775, 0.0761, 0.0738 and 0.0753 on the second (0.93 and
/// 0.97 within 0.001 of 0.95), every class better from 0.85 to 0.97, the x|o part back at
/// +0.068/+0.059 from 0.99 on the first region; at 0.95 x|o 0.1467 and 0.0971, the blend's part
/// there +0.052/+0.044 and +0.053/+0.044, the gradient 2 to 8 pixels from the seams within 0.3 % of
/// before. The edge kernel from 0.75 or 0.5 kept the image's band nearer its edge and stepped more
/// (0.0896 and 0.0962 on the first region); fading the second source's part by its own share too
/// helped x|o and lost x|x (0.0737 at 0.90).
const HELD_LOW: f32 = 0.95;

/// The factor of the selected image's seam weight at level 0 where its sources hold `share` of the
/// observed pixels under the soft seam's kernel: [`FADE_FLOOR`] up to [`HELD_LOW`], rising linearly
/// to 1 at a share of 1.
fn held(share: f32) -> f32 {
    let ramp = ((share - HELD_LOW) / (1.0 - HELD_LOW)).clamp(0.0, 1.0);
    FADE_FLOOR + (1.0 - FADE_FLOOR) * ramp
}

/// The share of the observed pixels under the soft seam's kernel selected as another image than a
/// pixel's selected image that hold the selected image as their second source, at and above which
/// the selected image's share for [`held`] is taken against its second source's: 1 less the excess
/// of the second source's share (where it is a source) over its own, so it gives its finest band
/// to the second source only as far as the second source's sources hold more of the kernel. At a
/// seam held from one side (x|o: only the side across holds the photo across as its second source)
/// the far side's photo is the one valid across the seam, and its own second source is a third
/// photo that a few pixels of yet other photos fade no less. Ours, pxc-mik1: on `gopro-415`'s two
/// regions of kit-0d16 replayed (as at [`HELD_LOW`]), the mean |step| across the seam pixel of the
/// x|o crossings was 3.19 and 2.86 grey levels against the far side's photo's own 2.14 and 1.88,
/// all of it at level 0, where that photo held 0.47 of the seam weight at its first pixel: its
/// ramp faded it in 66 % of the crossings, for a third photo whose sources held the kernel less
/// than its own in 90 %. With this rule the step fell to 2.79 and 2.54; all seams 0.0683 and
/// 0.0727 (from 0.0697 and 0.0738), x|o 0.1306 and 0.0861 (from 0.1467 and 0.0971), x|x 0.0187
/// and 0.0350 (0.0178, 0.0334), o|o 0.0910 and 0.1272 (0.0896, 0.1244); the blend's part at x|o
/// +0.033/+0.020 and +0.038/+0.033 (from +0.052/+0.044 and +0.053/+0.044). From 0.5, 0.65, 0.75,
/// 0.8 and 0.9 all seams 0.0703, 0.0685, 0.0687, 0.0690 and 0.0696 on the first region, 0.0714,
/// 0.0728, 0.0727, 0.0732 and 0.0731 on the second; the seam pixel's step rises with the bound
/// (2.61, 2.74, 2.85, 2.91 and 3.07 on the first region). Taken against the second source
/// everywhere (no bound) the seam pixel stepped 2.54 on the first region, but o|o seams, where
/// neither side holds the other's photo, stepped 0.1577 (0.0896) and all seams 0.0833: there the
/// selected image's level-0 band at the end of its sources is a mean over part of the kernel, and
/// the second source takes it.
const ACROSS_LOW: f32 = 0.7;

/// The factor of an image's seam weight at a sample where its validity holds `share` of the
/// observed pixels under the kernel: [`FADE_FLOOR`] up to [`FADE_LOW`], rising linearly to 1 at a
/// share of 1. Near the edge of an image's validity (its frame edge, where no other image has it as
/// the second source) its value is a mean over part of the kernel; the images valid across the edge
/// take the bands there, so the seam is blended on the image's side.
fn fade(share: f32) -> f32 {
    let ramp = ((share - FADE_LOW) / (1.0 - FADE_LOW)).clamp(0.0, 1.0);
    FADE_FLOOR + (1.0 - FADE_FLOOR) * ramp
}

/// Adds the mixed bands and the mixing weights of an image's `levels` to `mix`: the bands of its
/// colour up to the [`FINE_LEVELS`], of its difference to the mosaic above them. The mixing
/// weight of a sample is the image's seam weight there, faded by the share of the kernel's
/// observed pixels that the image's validity holds ([`fade`]).
fn add_image(levels: &[ImageLevel], mix: &mut [Mixed]) {
    let top = levels.len() - 1;
    for (l, lv) in levels.iter().enumerate() {
        let (x0, y0, w, h) = (lv.valid.x0, lv.valid.y0, lv.valid.w, lv.valid.h);
        let fine = l as u32 <= FINE_LEVELS;
        let (values, weight) = lv.values(fine);
        // The expansion of the level above (its weighted values and their weight) onto this one.
        let below = (l < top).then(|| {
            let (up, up_weight) = levels[l + 1].values(fine);
            let e = |p: &Plane| expand_sum(p, x0, y0, w, h);
            (up.each_ref().map(e), e(up_weight))
        });
        let m = &mut mix[l];
        let (dx, dy, mw) = ((x0 - m.seam.x0) as usize, (y0 - m.seam.y0) as usize, m.seam.w as usize);
        let observed = &m.observed;
        let [b0, b1, b2] = &mut m.band;
        let rows =
            b0.v.par_chunks_mut(mw)
                .zip(b1.v.par_chunks_mut(mw))
                .zip(b2.v.par_chunks_mut(mw))
                .zip(m.seam.v.par_chunks_mut(mw))
                .skip(dy)
                .take(h as usize);
        rows.enumerate().for_each(|(r, (((o0, o1), o2), ot))| {
            let out = [o0, o1, o2];
            let seen = &observed.v[(dy + r) * mw..(dy + r + 1) * mw];
            for c in 0..w as usize {
                let q = r * w as usize + c;
                let t = lv.seam.v[q];
                if t <= 0.0 {
                    continue;
                }
                // The share of the observed pixels under the kernel that the image's validity
                // holds (its validity is within the observed pixels, by the same sums).
                let t = t * fade((lv.valid.v[q] / seen[dx + c]).min(1.0));
                // t > 0 implies a weight above zero (the seam weight is at most the colour weight,
                // 1 where the image is a source, and so at most the validity, by the same sums),
                // and so an expanded weight above zero.
                let v = weight.v[q];
                for k in 0..3 {
                    let g = values[k].v[q] / v;
                    let band = match &below {
                        Some((ec, ev)) => g - ec[k].v[q] / ev.v[q],
                        None => g,
                    };
                    out[k][dx + c] += t * band;
                }
                ot[dx + c] += t;
            }
        });
    }
}

/// The blended colours of the observed pixels of `target`, a rectangle of `window` (global
/// pixels of a raster of `size`), with `levels` levels above level 0: `px` and `second` hold the
/// window's pixels (module document). The window must hold [`reach`] pixels around `target` where
/// the raster has them, for the colours of the whole raster blended at once. The states, reasons
/// and sources of `target` are those of `px`.
pub fn blend(
    window: &Rect,
    px: &Pixels,
    second: &Second,
    size: (u32, u32),
    levels: u32,
    target: &Rect,
) -> Pixels {
    let mut out = px.crop(&Rect { x0: target.x0 - window.x0, y0: target.y0 - window.y0, ..*target });
    let pairs = Pairs::new(window, px, second, levels);
    // The pyramid reads the pixels within its reach of the target; the rest of the window holds
    // the pixels the pairs' estimates there read.
    let inner = about(window, target, pyramid_reach(levels));
    let cropped = (inner != *window).then(|| {
        let r = Rect { x0: inner.x0 - window.x0, y0: inner.y0 - window.y0, ..inner };
        (px.crop(&r), second.crop(window.w, &r))
    });
    let (window, px, second) = match &cropped {
        Some((p, s)) => (&inner, p, s),
        None => (window, px, second),
    };
    let selection = selection_weights(window, px, second);
    let boxes = image_boxes(window, px, second, &selection);
    if boxes.is_empty() {
        return out;
    }
    // The mixed levels over the window's samples.
    let mut mix: Vec<Mixed> = Vec::with_capacity(levels as usize + 1);
    let mut at = Plane::zeros(window.x0, window.y0, window.w, window.h);
    for l in 0..=levels {
        if l > 0 {
            let (x0, y0, w, h) = grown_window(&at, dims(size, l));
            at = Plane::zeros(x0, y0, w, h);
        }
        let (observed, mosaic) = match mix.last() {
            None => {
                let mut o = at.clone();
                let mut m = [at.clone(), at.clone(), at.clone()];
                for (p, &s) in px.state.iter().enumerate() {
                    if s == State::Observed as u8 {
                        o.v[p] = 1.0;
                        for (k, plane) in m.iter_mut().enumerate() {
                            plane.v[p] = srgb_to_linear(px.rgb[3 * p + k]) as f32;
                        }
                    }
                }
                (o, m)
            }
            Some(m) => {
                let r = |p: &Plane| reduce_sum_onto(p, at.x0, at.y0, at.w, at.h);
                (r(&m.observed), m.mosaic.each_ref().map(r))
            }
        };
        mix.push(Mixed {
            band: [at.clone(), at.clone(), at.clone()],
            seam: at.clone(),
            observed,
            expanded: None,
            mosaic,
        });
    }
    for l in 0..levels as usize {
        let (x0, y0, w, h) = (mix[l].seam.x0, mix[l].seam.y0, mix[l].seam.w, mix[l].seam.h);
        mix[l].expanded = Some(expand_sum(&mix[l + 1].observed, x0, y0, w, h));
    }
    // The images in ascending id: each pixel's sums run in the same order in every window.
    for (id, bounds) in boxes {
        let mut pyramid = Vec::with_capacity(levels as usize + 1);
        pyramid.push(image_level(window, px, second, &selection, &pairs, id, bounds));
        for l in 1..=levels {
            let next = pyramid[l as usize - 1].reduce(dims(size, l), l);
            pyramid.push(next);
        }
        add_image(&pyramid, &mut mix);
    }
    // Above the fine levels the images' bands are of their differences to the mosaic: each such
    // level adds the mosaic's band, weighted by the level's summed seam weight.
    for l in (FINE_LEVELS as usize + 1)..mix.len() {
        let below = mix.get(l + 1).map(|up| {
            let (x0, y0, w, h) = (mix[l].seam.x0, mix[l].seam.y0, mix[l].seam.w, mix[l].seam.h);
            up.mosaic.each_ref().map(|p| expand_sum(p, x0, y0, w, h))
        });
        let m = &mut mix[l];
        for (k, band) in m.band.iter_mut().enumerate() {
            band.v.par_iter_mut().enumerate().for_each(|(s, o)| {
                let (t, u) = (m.seam.v[s], m.observed.v[s]);
                if t <= 0.0 || u <= 0.0 {
                    return;
                }
                let value = m.mosaic[k].v[s] / u;
                let band = match (&below, &m.expanded) {
                    (Some(e), Some(eu)) if eu.v[s] > 0.0 => value - e[k].v[s] / eu.v[s],
                    _ => value,
                };
                *o += t * band;
            });
        }
    }
    // The collapse: level l is its mixed band plus the expansion of the level above normalised by
    // the observed pixels; each level is kept as (observed weight · colour).
    let mut above: Option<[Plane; 3]> = None;
    for m in mix.iter().rev() {
        let (x0, y0, w, h) = (m.seam.x0, m.seam.y0, m.seam.w, m.seam.h);
        let ex = above.as_ref().map(|c| c.each_ref().map(|p| expand_sum(p, x0, y0, w, h)));
        let mut colour = [m.seam.same_window(), m.seam.same_window(), m.seam.same_window()];
        for (k, plane) in colour.iter_mut().enumerate() {
            plane.v.par_iter_mut().enumerate().for_each(|(s, o)| {
                let (t, u) = (m.seam.v[s], m.observed.v[s]);
                if t <= 0.0 || u <= 0.0 {
                    return;
                }
                let base = match (&ex, &m.expanded) {
                    (Some(c), Some(eu)) if eu.v[s] > 0.0 => c[k].v[s] / eu.v[s],
                    _ => 0.0,
                };
                *o = u * (m.band[k].v[s] / t + base);
            });
        }
        above = Some(colour);
    }
    let Some(colour) = above else { return out };
    let seam = &mix[0].observed;
    let (ww, tw) = (window.w as usize, target.w as usize);
    let (ox, oy) = ((target.x0 - window.x0) as usize, (target.y0 - window.y0) as usize);
    for r in 0..target.h as usize {
        for c in 0..tw {
            let p = r * tw + c;
            if out.state[p] != State::Observed as u8 {
                continue;
            }
            let wp = (oy + r) * ww + ox + c;
            if second.source[wp] == NO_SOURCE || seam.v[wp] <= 0.0 {
                continue; // one valid source: its own colour (already in `out`)
            }
            let c: [f64; 3] = std::array::from_fn(|k| f64::from(colour[k].v[wp] / seam.v[wp]));
            let c = if c.iter().any(|&v| v < 0.0) {
                // Not a convex mix: each channel within the span of the pixel's two sources
                // (module document).
                let own = |k: usize| srgb_to_linear(out.rgb[3 * p + k]);
                let sec = |k: usize| srgb_to_linear(second.rgb[3 * wp + k]);
                std::array::from_fn(|k| c[k].clamp(own(k).min(sec(k)), own(k).max(sec(k))))
            } else {
                c
            };
            for k in 0..3 {
                out.rgb[3 * p + k] = linear_to_srgb(c[k]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Reason;

    /// A deterministic hash of a few numbers, 0 … 1.
    fn noise(a: u32, b: u32, c: u32) -> f64 {
        let mut h = u64::from(a).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(b).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h ^= u64::from(c).wrapping_mul(0x1656_67B1_9E37_79F9);
        h ^= h >> 31;
        h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^= h >> 32;
        (h % 1_000_003) as f64 / 1_000_003.0
    }

    /// A window of `w × h` with every pixel observed by `first(x, y)` (colour `colour(id, x, y)`) and
    /// a second source `second(x, y)`.
    fn scene(
        w: u32,
        h: u32,
        first: impl Fn(u32, u32) -> Option<u32>,
        second: impl Fn(u32, u32) -> Option<u32>,
        colour: impl Fn(u32, u32, u32) -> [u8; 3],
    ) -> (Pixels, Second) {
        let n = (w * h) as usize;
        let mut px = Pixels::empty(w, h, Reason::Occlusion);
        let mut sec = Second::none(n);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize;
                let Some(a) = first(x, y) else { continue };
                px.state[p] = State::Observed as u8;
                px.reason[p] = Reason::None as u8;
                px.source[p] = a;
                px.rgb[3 * p..3 * p + 3].copy_from_slice(&colour(a, x, y));
                if let Some(b) = second(x, y).filter(|&b| b != a) {
                    sec.source[p] = b;
                    sec.rgb[3 * p..3 * p + 3].copy_from_slice(&colour(b, x, y));
                }
            }
        }
        (px, sec)
    }

    fn whole(w: u32, h: u32) -> Rect {
        Rect { x0: 0, y0: 0, w, h }
    }

    #[test]
    fn one_source_pixels_keep_their_colour_and_empty_pixels_stay_empty() {
        let (w, h) = (96, 24);
        // Image 1 left, image 2 right, far apart in colour; both valid everywhere except a column
        // band seen by one image only, and a block that no image sees.
        let empty = |x: u32, y: u32| (40..44).contains(&x) && (4..8).contains(&y);
        let single = |x: u32| (44..50).contains(&x);
        let (px, sec) = scene(
            w,
            h,
            |x, y| (!empty(x, y)).then_some(if x < 48 { 1 } else { 2 }),
            |x, _| (!single(x)).then_some(if x < 48 { 2 } else { 1 }),
            |id, _, _| if id == 1 { [230, 40, 40] } else { [30, 60, 220] },
        );
        let out = blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h));
        assert_eq!((&out.state, &out.reason, &out.source), (&px.state, &px.reason, &px.source));
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) as usize;
                if empty(x, y) {
                    assert_eq!(&out.rgb[3 * p..3 * p + 3], &[0, 0, 0], "empty pixel ({x}, {y}) has a colour");
                } else if single(x) {
                    assert_eq!(
                        &out.rgb[3 * p..3 * p + 3],
                        &px.rgb[3 * p..3 * p + 3],
                        "one-source pixel ({x}, {y})"
                    );
                }
            }
        }
        // Next to the one-source band, the two-source pixels did blend: the coarse levels moved them.
        let p = (12 * w + 38) as usize;
        assert_ne!(&out.rgb[3 * p..3 * p + 3], &px.rgb[3 * p..3 * p + 3]);
    }

    #[test]
    fn a_missing_band_is_not_black() {
        // Two images of the same colour over the left part, nothing on the right: an empty pixel
        // never pulls a band towards black, so every observed pixel keeps the colour.
        let (w, h) = (64, 40);
        let (px, sec) = scene(
            w,
            h,
            |x, y| (x < 30 || y < 10).then_some(if (x / 7 + y / 5) % 2 == 0 { 3 } else { 5 }),
            |x, y| (x % 3 != 0).then_some(if (x / 7 + y / 5) % 2 == 0 { 5 } else { 3 }),
            |_, _, _| [181, 120, 64],
        );
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h));
        for p in 0..(w * h) as usize {
            if px.state[p] == State::Observed as u8 {
                assert_eq!(&out.rgb[3 * p..3 * p + 3], &[181, 120, 64], "pixel {p}");
            }
        }
    }

    #[test]
    fn an_exposure_step_spreads_across_the_seam() {
        // One surface seen by two images whose exposures differ by 25 %: the selected image
        // switches at x = 128; with the blend the step between neighbours is a small part of the
        // whole step, and far from the seam each side keeps its image's colour.
        let (w, h) = (256, 8);
        let texture = |x: u32, y: u32| 0.25 + 0.1 * noise(x, y, 7);
        let lin = |id: u32, x: u32, y: u32| texture(x, y) * if id == 1 { 1.0 } else { 1.25 };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let (px, sec) = scene(
            w,
            h,
            |x, _| Some(if x < 128 { 1 } else { 2 }),
            |x, _| Some(if x < 128 { 2 } else { 1 }),
            colour,
        );
        let levels = 4;
        let out = blend(&whole(w, h), &px, &sec, (w, h), levels, &whole(w, h));
        let at = |rgb: &[u8], x: u32, y: u32| f64::from(rgb[3 * (y * w + x) as usize]);
        // The step of the means of 8 columns either side of the seam, raw and blended.
        let side = |rgb: &[u8], xs: std::ops::Range<u32>| {
            let n = (xs.len() * h as usize) as f64;
            xs.flat_map(|x| (0..h).map(move |y| (x, y))).map(|(x, y)| at(rgb, x, y)).sum::<f64>() / n
        };
        let raw = side(&px.rgb, 128..136) - side(&px.rgb, 120..128);
        let blended = side(&out.rgb, 128..136) - side(&out.rgb, 120..128);
        assert!(raw > 10.0, "raw step {raw}");
        assert!(blended.abs() < 0.25 * raw, "blended step {blended} of raw {raw}");
        // The blend's own reach: no ramp or specks here.
        let reach = reach(levels) - ramp_reach() - specks_reach();
        for y in 0..h {
            for x in (0..128 - reach).chain(128 + reach..w) {
                assert!(
                    (at(&out.rgb, x, y) - at(&px.rgb, x, y)).abs() <= 1.0,
                    "({x}, {y}) far from the seam"
                );
            }
        }
    }

    #[test]
    fn a_seam_at_a_frame_edge_is_blended() {
        // Image 1, at 0.6 of the exposure of the others, ends at x = 96 (its frame edge): on its
        // side the image across (2) is the second source, on the other side image 3 is. Its
        // colour past the edge is image 2's at their gain where both are sources, so its coarse
        // bands carry no step there: the step between neighbours at the seam is a small part of
        // the whole step.
        let (w, h) = (192, 12);
        let texture = |x: u32, y: u32| 0.2 + 0.15 * noise(x, y, 9);
        let lin = |id: u32, x: u32, y: u32| texture(x, y) * if id == 1 { 0.6 } else { 1.0 };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let (px, sec) = scene(
            w,
            h,
            |x, _| Some(if x < 96 { 1 } else { 2 }),
            |x, _| {
                Some(if x < 90 {
                    4
                } else if x < 96 {
                    2
                } else {
                    3
                })
            },
            colour,
        );
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h));
        let at = |rgb: &[u8], x: u32, y: u32| f64::from(rgb[3 * (y * w + x) as usize]);
        let side = |rgb: &[u8], xs: std::ops::Range<u32>| {
            let n = (xs.len() * h as usize) as f64;
            xs.flat_map(|x| (0..h).map(move |y| (x, y))).map(|(x, y)| at(rgb, x, y)).sum::<f64>() / n
        };
        let raw = side(&px.rgb, 96..100) - side(&px.rgb, 92..96);
        let blended = side(&out.rgb, 96..100) - side(&out.rgb, 92..96);
        // With no colour of image 1 past its edge the blended step was 9.19 of 29.8 (pxc-3a6d).
        assert!(raw > 10.0, "raw step {raw}");
        assert!(blended.abs() < 0.25 * raw, "blended step {blended} of raw {raw}");
    }

    #[test]
    fn a_third_photo_takes_no_finest_band_at_a_seam_held_from_one_side() {
        // Image 1 meets image 2 at x = 32; image 1's side holds image 2 as the second source on its
        // last two columns (image 4 before them), image 2's side holds image 3, which no pixel of
        // image 1 holds (a seam held from one side, x|o). Image 2's sources lack a few columns of
        // the soft seam's kernel at the seam and image 3's lack more: image 2 keeps the finest band,
        // and image 3's texture (stripes of every other row) does not show on image 2's side
        // (pxc-mik1: it stepped 67 grey levels at the seam pixel).
        let (w, h) = (64, 16);
        let lin = |id: u32, _x: u32, y: u32| if id == 3 { [0.15, 0.45][(y % 2) as usize] } else { 0.3 };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let (px, sec) = scene(
            w,
            h,
            |x, _| Some(if x < 32 { 1 } else { 2 }),
            |x, _| {
                Some(if x < 30 {
                    4
                } else if x < 32 {
                    2
                } else {
                    3
                })
            },
            colour,
        );
        let out = blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h));
        let at = |x: u32, y: u32| i32::from(out.rgb[3 * (y * w + x) as usize]);
        for x in 28..40 {
            for y in 0..h - 1 {
                let step = (at(x, y + 1) - at(x, y)).abs();
                assert!(step <= 2, "({x}, {y}): image 3's stripes step {step}");
            }
        }
    }

    #[test]
    fn dense_specks_of_differing_photos_keep_their_colours() {
        // Specks of three photos of differing exposure, where photo 2 sees a dark blue object in
        // places that the others see as ground (parallax): the pair gains there are far from the
        // exposures, and the bands of the photos mixed with different weights per level are not a
        // convex mix. No blended pixel may take a colour of neither of its sources: no channel
        // clipped at black, no chromaticity far from both (pxc-n7n8: on `gopro-415` such places
        // took saturated purple, yellow and cyan dots).
        let (w, h) = (96, 64);
        let ground = |x: u32, y: u32| {
            let t = 0.18 + 0.12 * noise(x, y, 21);
            [t * 1.1, t, t * 0.8]
        };
        let object = |x: u32, y: u32| noise(x / 3, y / 3, 22) < 0.3;
        let lin = |id: u32, x: u32, y: u32| -> [f64; 3] {
            if id == 2 && object(x, y) {
                return [0.01, 0.015, 0.09];
            }
            let e = [1.0, 1.7, 0.55][id as usize - 1];
            ground(x, y).map(|v| v * e)
        };
        let colour = |id, x, y| lin(id, x, y).map(linear_to_srgb);
        let pick = |x: u32, y: u32, k: u32| 1 + (noise(x / 2, y / 2, k) * 3.0) as u32 % 3;
        let (px, sec) = scene(w, h, |x, y| Some(pick(x, y, 23)), |x, y| Some(pick(x, y, 24)), colour);
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h));
        let chroma = |c: &[u8]| {
            let s = c.iter().map(|&v| f64::from(v)).sum::<f64>() + 30.0;
            [f64::from(c[0]) / s, f64::from(c[1]) / s, f64::from(c[2]) / s]
        };
        let off = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max);
        let (mut clipped, mut far) = (0, 0);
        for p in 0..(w * h) as usize {
            let o = &out.rgb[3 * p..3 * p + 3];
            let (s1, s2) = (&px.rgb[3 * p..3 * p + 3], &sec.rgb[3 * p..3 * p + 3]);
            clipped += usize::from((0..3).any(|k| o[k] == 0 && s1[k] > 0 && s2[k] > 0));
            far += usize::from(off(chroma(o), chroma(s1)).min(off(chroma(o), chroma(s2))) > 0.12);
        }
        // Before pxc-n7n8 221 pixels clipped and 224 far; after it 1 and 2, darker than the object.
        assert!(
            clipped + far <= 6,
            "{clipped} pixels clipped at black, {far} far in colour from both sources"
        );
    }

    /// A scene with regions, islands, two sources, one-source pixels and empty pixels.
    /// Regions of 12 images with stray pixels, holes, and second sources of any image: a window
    /// holds a few of the images as selected ones and more as second sources only.
    fn rough_scene(w: u32, h: u32) -> (Pixels, Second) {
        let region = |x: u32, y: u32| {
            let id = (x / 23 + 5 * (y / 19)) % 12;
            if noise(x, y, 1) < 0.05 { (id + 1 + (noise(x, y, 2) * 4.0) as u32) % 12 } else { id }
        };
        scene(
            w,
            h,
            |x, y| (noise(x / 5, y / 5, 3) > 0.08).then(|| region(x, y)),
            |x, y| (noise(x, y, 4) > 0.15).then(|| (region(x, y) + 1 + (noise(x, y, 5) * 11.0) as u32) % 12),
            |id, x, y| {
                let v = |c: u32| (40.0 + 150.0 * noise(x, y, 10 + c) * (0.6 + 0.08 * f64::from(id))) as u8;
                [v(0), v(1), v(2)]
            },
        )
    }

    #[test]
    fn a_block_with_its_reach_gives_the_whole_raster_blend() {
        let (w, h) = (150, 110);
        let (px, sec) = rough_scene(w, h);
        for levels in [2, 3] {
            let all = blend(&whole(w, h), &px, &sec, (w, h), levels, &whole(w, h));
            // The blend's own reach: no ramp or specks here.
            let r = reach(levels) - ramp_reach() - specks_reach();
            let tile = 32;
            for ty in (0..h).step_by(tile as usize) {
                for tx in (0..w).step_by(tile as usize) {
                    let target = Rect { x0: tx, y0: ty, w: tile.min(w - tx), h: tile.min(h - ty) };
                    let (x0, y0) = (tx.saturating_sub(r), ty.saturating_sub(r));
                    let (x1, y1) = ((target.x0 + target.w + r).min(w), (target.y0 + target.h + r).min(h));
                    let window = Rect { x0, y0, w: x1 - x0, h: y1 - y0 };
                    let part =
                        blend(&window, &px.crop(&window), &sec.crop(w, &window), (w, h), levels, &target);
                    let expected = all.crop(&target);
                    assert_eq!(part, expected, "levels {levels}, tile ({tx}, {ty})");
                }
            }
        }
    }
}
