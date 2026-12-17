//! The blend of the observed colours: a masked Laplacian pyramid in linear light (crate document,
//! "The blend"; plans/fv/dense.md §5.14a, the item "Blend in linear light with a Laplacian
//! pyramid", DP-093).
//!
//! The input of a window of the raster is, per observed pixel, the colour of its selected image
//! (the seam selection: the recorded source of [`Pixels`]) and the colour of its second valid
//! image ([`Second`]: the image across the nearest seam, crate document "Colour"), or none when
//! the pixel has exactly one valid source. Per image `i`:
//!
//! - its validity weight `V_i` is 1 where it gave one of the two colours, its seam weight `T_i`
//!   where it is the selected image of a pixel with a second source the fade (below) of the
//!   share of the observed pixels under the kernel `[1 4 6 4 1]²` about the pixel that `V_i`
//!   holds, 1 where the pixel has one source, and 1 less the selected image's weight where it is
//!   the second source (`T_i ≤ V_i`, the seam weights of a pixel sum to 1): near the edge of the
//!   selected image's validity (its frame edge) the pixel is the second source's at level 0;
//! - its colour `C_i` where `V_i` is 1 (linear light), and its difference to the mosaic `D_i`:
//!   `C_i` less the selected colour (none where it is the selected image);
//! - its masked Gaussian pyramid on the common lattice: sample `k` of level `l + 1` sits at sample
//!   `2k` of level `l` (pixel `2^(l+1) k` of the raster), and a level is the binomial kernel
//!   `[1 4 6 4 1] / 16` summed over the samples that exist (Burt and Adelson 1983, a = 0.375),
//!   applied to `V_i · C_i`, `V_i · D_i`, `V_i` and `T_i`; the value of a level is a weighted
//!   sum over the summed validity (normalised convolution);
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
//! sum of the seam weights): the blended colour, clamped to 0 … 1 and stored as 8-bit sRGB.
//! Where an image's validity holds the kernel, its colour's bands are those of the mosaic and its
//! difference's, and the two forms agree.
//!
//! Where it does not, the forms differ. The difference is none on the image's own region, so a
//! difference's band carries the mosaic's step across a seam where the image's validity ends (a
//! frame edge, a junction: 85 % of `gopro-415`'s seam pixel pairs lack the image across as the
//! second source on one side or both); on level 0 that step is the sharpest part of the seam,
//! and the colour's band has none of it (pxc-9p2k: the seam excess of `gopro-415`'s replayed
//! layers fell from 2.34 grey levels to 1.66). The colour form on the coarser levels would level
//! the steps further, but there an image's colour is a mean over part of the kernel: photos that
//! agree differ by the texture between the parts, and an image's colour spreads into the holes
//! of its validity ([`FINE_LEVELS`]). The difference form spreads only differences, which are
//! smooth where the photos differ by exposure (pxc-erho: a floor of four photos that agree, 6
//! levels, colour error to the pattern 0.066 with the colour form on all levels, 0.0027 with
//! the differences, 0.0025 with no blend). Photos that agree give the mosaic.
//!
//! A pixel with exactly one valid source then takes that image's colour, whatever the weights of
//! the other images on coarser levels; pixel states, reasons and the recorded source do not
//! change, so the observed pixels are those of the colour step.
//!
//! # The window and the split
//!
//! Every value is a fixed function, in a fixed order of operations (the kernel's taps in order, the
//! images in ascending id; the shares of level 0 are sums of whole numbers), of a fixed
//! neighbourhood of the common lattice. A pixel's blended
//! colour reads the input less than [`reach`] pixels away, so a window that holds a rectangle
//! and that many pixels around it (or the raster's border) gives that rectangle the colours of
//! the whole raster blended at once, bit for bit: the result does not depend on the split.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::grid::{NO_SOURCE, Pixels, Rect, State, linear_to_srgb, srgb_to_linear};
use crate::pyramid::{Plane, expand_sum, reduce_sum_onto};

/// The pixels around a rectangle whose input its blend with `levels` levels above level 0 reads:
/// the band of level `l` reads less than `6 · 2^l` pixels about its sample, the collapse from
/// level `l` less than `2^(l+1)` more, and the top level `L` its own `2^(L+1)` and the collapse
/// `2^(L+1)`, so the reach is `4 · 2^L − 4`, and the seam weights of level 0 read two pixels
/// more (the radius of the kernel of their shares).
pub fn reach(levels: u32) -> u32 {
    (4u32 << levels.min(24)) - 4 + EDGE as u32
}

/// The radius of the kernel of the selection's share at level 0 ([`selection_weights`]).
const EDGE: usize = 2;

/// The kernel of the selection's share at level 0, per axis: the pyramid's binomial kernel.
const EDGE_KERNEL: [f32; 2 * EDGE + 1] = [1.0, 4.0, 6.0, 4.0, 1.0];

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

/// One level of an image's pyramid: its weighted colour and its weighted difference to the
/// mosaic (linear light; the colour only up to the level above the [`FINE_LEVELS`]), its validity
/// weight and its seam weight, on one window.
struct ImageLevel {
    colour: Option<[Plane; 3]>,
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
        let colour = self.colour.as_ref().filter(|_| l <= FINE_LEVELS + 1).map(|c| c.each_ref().map(r));
        ImageLevel { colour, diff: self.diff.each_ref().map(r), valid: r(&self.valid), seam: r(&self.seam) }
    }

    /// The weighted colour on a fine level, else the weighted difference to the mosaic.
    fn values(&self, fine: bool) -> &[Plane; 3] {
        match (&self.colour, fine) {
            (Some(c), true) => c,
            _ => &self.diff,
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
/// pixel has a second source, the fade ([`fade`]) of the share of the observed pixels under the
/// kernel [`EDGE_KERNEL`]² about it that the selected image's validity holds; 1 elsewhere. The
/// rest of the pixel's seam weight is its second source's.
fn selection_weights(window: &Rect, px: &Pixels, second: &Second) -> Vec<f32> {
    let (w, h) = (window.w as usize, window.h as usize);
    let observed = |p: usize| px.state[p] == State::Observed as u8;
    let mut out = vec![1.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let p = y * w + x;
            if !observed(p) || second.source[p] == NO_SOURCE {
                continue;
            }
            let a = px.source[p];
            // Sums of whole numbers below 2^24: exact in any order.
            let (mut held, mut all) = (0.0f32, 0.0f32);
            for (j, ky) in EDGE_KERNEL.iter().enumerate() {
                let Some(yy) = (y + j).checked_sub(EDGE).filter(|&v| v < h) else { continue };
                for (i, kx) in EDGE_KERNEL.iter().enumerate() {
                    let Some(xx) = (x + i).checked_sub(EDGE).filter(|&v| v < w) else { continue };
                    let q = yy * w + xx;
                    if !observed(q) {
                        continue;
                    }
                    all += ky * kx;
                    if px.source[q] == a || second.source[q] == a {
                        held += ky * kx;
                    }
                }
            }
            *o = fade(held / all);
        }
    });
    out
}

/// Level 0 of image `id` in the window over the box `[x0, y0, x1, y1)` of its valid pixels, with
/// the selected images' seam weights `selection` ([`selection_weights`]).
fn image_level(
    window: &Rect,
    px: &Pixels,
    second: &Second,
    selection: &[f32],
    id: u32,
    [x0, y0, x1, y1]: [usize; 4],
) -> ImageLevel {
    let w = window.w as usize;
    let (pw, ph) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let (gx, gy) = (window.x0 + x0 as u32, window.y0 + y0 as u32);
    let zero = || Plane::zeros(gx, gy, pw, ph);
    let mut colour = [zero(), zero(), zero()];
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
        }
    }
    out.colour = Some(colour);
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

/// The levels from level 0 up to which each image's bands are of its own colours; above them they
/// are of its difference to the mosaic, with the mosaic's bands added (module document). Ours,
/// pxc-9p2k: on `gopro-415`'s replayed layers the seam excess was 2.34 grey levels with none (the
/// difference form on every level), 1.66 with level 0, 0.82 with levels 0 to 2, 0.49 to level 4
/// and 0.44 with all; but from level 1 up an image's own colour spreads into the holes of its
/// validity, and the colour of an object that the ghosting filter cut from a photo came back
/// about the object (the error there 0.032 to the pattern at level 1, 0.015 allowed).
const FINE_LEVELS: u32 = 0;

/// The least factor of the fade: an image's band stays defined wherever its seam weight is.
const FADE_FLOOR: f32 = 1.0e-3;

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
        let values = lv.values(fine);
        // The expansion of the level above (its weighted values and its validity) onto this one.
        let below = (l < top).then(|| {
            let up = &levels[l + 1];
            let e = |p: &Plane| expand_sum(p, x0, y0, w, h);
            (up.values(fine).each_ref().map(e), e(&up.valid))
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
                // t > 0 implies a validity weight above zero (the seam weight is at most the
                // validity, by the same sums), and so an expanded validity above zero.
                let v = lv.valid.v[q];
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
        pyramid.push(image_level(window, px, second, &selection, id, bounds));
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
            for k in 0..3 {
                out.rgb[3 * p + k] = linear_to_srgb(f64::from(colour[k].v[wp] / seam.v[wp]));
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
        let reach = reach(levels);
        for y in 0..h {
            for x in (0..128 - reach).chain(128 + reach..w) {
                assert!(
                    (at(&out.rgb, x, y) - at(&px.rgb, x, y)).abs() <= 1.0,
                    "({x}, {y}) far from the seam"
                );
            }
        }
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
            let r = reach(levels);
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
