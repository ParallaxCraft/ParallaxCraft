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
//!   two is soft over seven pixels on each side at level 0; below that bound, next to a pixel
//!   across that holds it as second source, what it gives up goes to the second source only as far
//!   as that is a source across no less, [`ACROSS_GAP`]), 1 where the pixel has one source, and
//!   1 less the selected image's weight where it is the second source (`T_i ≤ V_i`, the seam
//!   weights of a pixel sum to 1): near the edge of the selected image's sources (its frame edge,
//!   a junction, a pixel of a third image) the pixel is the second source's at level 0, and its own
//!   image takes the finest band back over a few pixels;
//! - its colour `C_i` where it is a source (linear light), with a colour weight `O_i` of 1 there;
//!   past its validity, at an observed pixel with two sources where its pair with one of them has
//!   an estimate ([`pairs`]: the gain of one photo over the other, low-passed over the pixels where
//!   both are sources), the colour of that source at that gain, with a colour weight `O_i` of
//!   [`PAST_COLOUR_WEIGHT`] ([`PAST_COLOUR_FAINT`] past a seam that a side does not cover,
//!   `past_a_seam` of [`images`]); its difference to the mosaic `D_i`: its colour less the selected
//!   colour (none where it is the selected image);
//! - its masked Gaussian pyramid on the common lattice: sample `k` of level `l + 1` sits at sample
//!   `2k` of level `l` (pixel `2^(l+1) k` of the raster), and a level is the binomial kernel
//!   `[1 4 6 4 1] / 16` summed over the samples that exist (Burt and Adelson 1983, a = 0.375),
//!   applied to `O_i · C_i`, `O_i`, `V_i · D_i`, `V_i` and `T_i`; the value of a level is a
//!   weighted sum over the summed validity, `O_i` for the colour (normalised convolution);
//! - its band of level `l` is its value there less the expansion of its value of level `l + 1`
//!   (the same kernel scaled by two, normalised by the expanded weights); the top level is its
//!   value: of `C_i` up to the [`FINE_LEVELS`], of `D_i` above them, where each level also adds
//!   the band of the mosaic `M` of the selected colours (its pyramid over the observed pixels);
//!   on the mixed levels below the top ([`MIXED_LEVEL`] to [`MIXED_TOP`]), of `C_i` as far as its
//!   [`colour_part`] of the share of the observed pixels under the kernel of the level above that
//!   `O_i` holds, the rest of `D_i` with the mosaic's (all of `D_i` where the ghosting filter cut
//!   samples).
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
//! Where no image is valid across a seam (an occlusion edge, a junction, a side that does not hold
//! the photo across), the difference form carries the mosaic's step there on every level above
//! the fine ones, and the colour form spreads it only over the fine levels' width; an image's
//! colour on the level above them is a mean over its own side, and its band there holds none of
//! the step, which goes to the coarser levels (a wider ramp). But where an image's colours hold
//! most of the kernel of the level above, the part they lack is a corner of other photos (a
//! junction of photos that each lack the one diagonally across) or the far end of such a ramp,
//! and the mean over the rest carries the texture between the parts. So on the mixed levels
//! ([`MIXED_LEVEL`] to [`MIXED_TOP`]) an image's band is of its colour where its colours hold little
//! of the kernel of the level above, of its difference where they hold most of it ([`MIXED_LOW`],
//! [`MIXED_HIGH`]), and of its difference where the ghosting filter cut samples, where its colour
//! would spread about the object cut from it.
//!
//! Where both photos of a seam are sources on both sides (each side holds the photo across as its
//! second source), every form gives the mix of the two photos, and the seam's step is how the levels
//! change from one photo's content to the other's: photos that agree give the mosaic, but their
//! content differs by their misfit (about two pixels on `gopro-415`) and their shading, and on the
//! mixed levels the seam weights' own reduction changed it within a few pixels, a step above each
//! photo's own there. So on the mixed levels an image's seam weights are spread by the kernel where
//! its own colours hold the level's kernel ([`spread_seam`], [`SPREAD_LOW`]), and the level above is
//! reduced from the spread weights: the change runs over a wider band there and on each coarser
//! level, and where an image's sources end (a third photo, a hole, a seam no side covers) its seam
//! weights stay its own.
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
//! within another and of slivers, where no image covers both sides, keep most of the rest). But the
//! colours past validity are the other photo's content: past a seam that a side does not cover
//! (the image's pixels about do not hold the photo there as their second source, or none of that
//! photo's pixels about hold the image: an occlusion edge, a junction, a hole, a side the image does
//! not see) they carried the far side's content into the image's fine bands at the seam, so there
//! they weigh almost nothing ([`PAST_COLOUR_FAINT`]) and the image's own colours carry its bands past
//! the seam; they keep their weight where the ghosting filter cut samples, where they stand for a
//! photo about the object cut from it (`blend`'s `cut`; pxc-mfly and pxc-k566: `gopro-415`'s seams
//! where neither side holds the photo across stepped a fifth as much, where one side does 0.85 as
//! much).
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
//! the rectangle (pxc-3a6d: over all of it they took 14 % more time), each image's only on the
//! cells of 8 × 8 samples it holds ([`cells`], pxc-7z5e: 2.3 to 2.6 times as fast as on the box about
//! them, the same bytes).

use rayon::prelude::*;

use crate::grid::{NO_SOURCE, Pixels, Rect, State, linear_to_srgb, srgb_to_linear};
use crate::pyramid::{Plane, expand_sum, reduce_sum_onto};

mod cells;
mod images;
mod pairs;
mod ramp;
mod soft;
mod specks;

use cells::{Level, WITH_COLOUR, WITHOUT_COLOUR, add_image, reduce, spread_seam};
use images::{Holders, Window};
use pairs::Pairs;
pub use ramp::{RAMP, ramp, ramp_reach};
use soft::selection_weights;
pub use specks::{SPECK, VOTE, specks, specks_reach};

/// The pixels around a rectangle whose input its blend with `levels` levels above level 0 reads:
/// the pyramid's reach ([`pyramid_reach`]), for the colour of an image past its validity at a
/// pixel read there the pixels about it that the estimate of the pair reads
/// ([`pairs::fill_reach`]), about those the pixels that their move as specks reads
/// ([`specks_reach`]; [`specks`] after the ramp), and about those the pixels that their move by
/// the ramp near the edges of the images' data reads ([`ramp_reach`]; [`ramp`] on the window
/// before the blend).
pub fn reach(levels: u32) -> u32 {
    pyramid_reach(levels) + pairs::fill_reach(levels).max(PAST_NEAR as u32) + specks_reach() + ramp_reach()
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

/// The weight of an image's colours past its validity in its colours of the fine levels where it
/// is past a seam that a side does not cover (`past_a_seam` of [`images`]): there they stand for the image
/// only where none of its own colours reach, and its own colours carry its bands past the seam.
/// The colours past validity are the other photo's content at the image's gain, so at a seam
/// between photos that differ in content (an occlusion edge, a relief edge seen from two sides)
/// each image's bands held the seam's own step and the mix overshot it; where the image's side
/// holds the photo across as its second source and that photo's side holds the image, both photos
/// cover the seam and the colours past validity keep their weight, as they do where the ghosting
/// filter cut samples (they stand for a photo about the object cut from it, so that its own colour
/// does not bring it back). Where only the image's side holds the photo across (x|o), the photo's
/// side is one the image does not see, and its colours past validity there are that photo's
/// content all the same. Ours,
/// pxc-mfly: on the two regions of `gopro-415`'s replayed layers the seam step of the judge
/// (epmx; own seams, median less control) fell from 0.0678 to 0.0546 and from 0.0718 to 0.0600,
/// where neither side holds the photo across as its second source from 0.0940 to 0.0345 and from
/// 0.1274 to 0.0701, where one side holds it from 0.1277 to 0.1131 and from 0.0843 to 0.0740, where
/// both do 0.0184 and 0.0348 before, 0.0184 and 0.0352 after; the detail 2 to 4 pixels from a
/// seam the same within 0.4 %. At every pixel past validity the step was 0.0466 and 0.0565 but
/// where both sides hold the photo across 0.0217 and 0.0386, and the ghosting test's minority
/// object came back (0.031 of 0.015 allowed; 0.0177 by this rule, hence `blend`'s `cut`); with a
/// seam where none of the image's pixels about it holds the photo there 0.0593 and 0.0631. Ours,
/// pxc-k566 (the same regions and judge): with them faint also where none of the photo's pixels
/// about holds the image, all seams 0.0468 and 0.0550, x|o 0.0996 and 0.0601, o|o 0.0136 and
/// 0.0546, x|x 0.0175 and 0.0352 (the reference at our seams: x|o 0.046 and 0.005, o|o 0.047 and
/// 0.003, x|x 0.026 and 0.014); where fewer than half of them hold it, x|x stepped more (0.0198 and
/// 0.0362 where the image's pixels hold the photo, 0.0209 and 0.0386 also where it has none about),
/// as it did counting only the photo's pixels at a seam with the image (0.0188 and 0.0357), and
/// with the photo's side alone (no test of the image's side) o|o 0.0593 and 0.0853; at a weight of
/// 0.1 there all seams 0.0484 on the first region. The ghosting test's minority object by this rule
/// 0.0213 (0.0106 with `cut`).
const PAST_COLOUR_FAINT: f32 = 1.0e-4;

/// The radius of the square about a pixel past an image's validity whose pixels selected as the
/// image and as the photo selected at the pixel tell whether it is past a seam that a side does
/// not cover (`past_a_seam` of [`images`]). Ours, pxc-mfly (with [`PAST_COLOUR_FAINT`], the image's side
/// alone): the judge's seam step 0.0546 and 0.0600 with 4, 0.0593 and 0.0631 with 4 where none of
/// the image's pixels holds the photo there, 0.0606 and 0.0667 with 7 at that rule (the step with
/// 2 at it 0.0611 and 0.0651); pxc-k566 (with the photo's side, its radius): 0.0468 and 0.0550 with
/// 4, with 2 0.0463 and 0.0556 but x|x 0.0195 and 0.0364 (0.0175 and 0.0352), with 6 0.0479 and
/// 0.0556.
const PAST_NEAR: usize = 4;

/// The levels from level 0 up to which each image's bands are of its own colours; above them they
/// are of its difference to the mosaic, with the mosaic's bands added (module document). Ours,
/// pxc-9p2k: on `gopro-415`'s replayed layers the seam excess was 2.34 grey levels with none (the
/// difference form on every level), 1.66 with level 0, 0.82 with levels 0 to 2, 0.49 to level 4
/// and 0.44 with all; but from level 1 up an image's own colour spreads into the holes of its
/// validity, and the colour of an object that the ghosting filter cut from a photo came back
/// about the object (the error there 0.032 to the pattern at level 1, 0.015 allowed). The colours
/// past validity at [`PAST_COLOUR_WEIGHT`] fill those holes where a pair gives them (pxc-3n52:
/// level 1 at 0.6, error 0.0104; to level 2 at 1 the ghosting test's pole was at 0.0053 of 0.0050
/// allowed, and the colour form on level 1 with the colours past validity at 0.1 0.0276). On the
/// levels above them the bands are of the colours in part ([`MIXED_LEVEL`], [`MIXED_TOP`]).
const FINE_LEVELS: u32 = 1;

/// The first level above the [`FINE_LEVELS`] where an image's band is of its colour as far as its
/// [`colour_part`], the rest of its difference to the mosaic (with the mosaic's band; module
/// document); the mixed levels run from it to [`MIXED_TOP`].
const MIXED_LEVEL: u32 = FINE_LEVELS + 1;

/// The last mixed level ([`MIXED_LEVEL`]): on level 3 too an image's band is of its colour as far as
/// its colours hold little of the kernel of level 4, by the same [`colour_part`]. Ours, pxc-z1id: on
/// `gopro-415`'s two regions of kit-0d16 replayed (main's moves and blend, the judge's seam pairs at
/// our seams, net of their controls; the reference at the same pairs 0.0432 and 0.0199) all seams
/// were 0.0320 and 0.0440 with level 2 alone and 0.0282 and 0.0411 with level 3: near holes 0.0733
/// and 0.0129 to 0.0690 and 0.0125, tangles 0.0082 and 0.0378 to 0.0009 and 0.0318 (x|o 0.0543 and
/// 0.0518 to 0.0419 and 0.0332, o|o -0.0815 and 0.0365 to -0.0957 and 0.0269, x|x 0.0096 and 0.0241
/// to 0.0100 and 0.0256), isolated seams 0.0057 and 0.0205 to 0.0074 and 0.0214; x|x 0.0175 and
/// 0.0337 to 0.0184 and 0.0331, x|o 0.0674 and 0.0370 to 0.0546 and 0.0254, o|o -0.0217 and 0.0211 to
/// -0.0328 and 0.0226. On level 3 from 0.65 to 0.9 all seams 0.0283 and 0.0416, from 0.6 to 0.85
/// 0.0283 and 0.0415 (isolated 0.0058 and 0.0215), from 0.5 to 0.8 0.0276 and 0.0417 (tangles
/// 0.0025 and 0.0333), from 0.7 to 0.95 0.0288 and 0.0405 (near holes 0.0713 on the first region,
/// isolated 0.0080); from 0.65 to 0.9 on both levels 0.0295 and 0.0421; on level 4 too 0.0282 on the
/// first region with near holes 0.0747 and isolated seams 0.0084. The known pattern at half the pixel
/// with four levels, where level 3 sits as level 2 does at three (its colour error 0.0017 unblended,
/// 0.0067 allowed): 0.0023 with level 2 alone, 0.0052 by this, 0.0131 with the colour form on level 3,
/// 0.0062 from 0.7 to 0.95 and 0.0069 from 0.75 to 0.95; at a quarter of the pixel with five levels
/// the same part on level 4 too 0.0076 of 0.0072 allowed.
const MIXED_TOP: u32 = MIXED_LEVEL + 1;

/// The share of the observed pixels under the kernel of the level above a mixed level that an
/// image's colours hold (its own at 1, those past its validity at their weight) at and below which
/// its band on the mixed level is all of its colour ([`colour_part`]). Ours, pxc-0t5e (level 2): on
/// `gopro-415`'s two regions of kit-0d16 replayed (main's moves and blend, the judge's seam pairs at
/// our seams, net of their controls) all seams were 0.0468 and 0.0550 with the difference form on
/// level 2 and 0.0313 and 0.0429 with the colour form there; with this part from 0.7 to 0.9 0.0320
/// and 0.0440: near holes 0.0864 and 0.0288 to 0.0733 and 0.0129, tangles 0.0273 and 0.0544 to
/// 0.0082 and 0.0378, where one side holds the photo across (x|o) 0.0996 and 0.0598 to 0.0674 and
/// 0.0370, where neither does (o|o) 0.0137 and 0.0549 to -0.0217 and 0.0211, where both do (x|x)
/// 0.0177 and 0.0352 to 0.0175 and 0.0337. From 0.5 to 0.8 all seams 0.0381 and 0.0487, from 0.65
/// to 0.9 0.0337 and 0.0446, from 0.7 to 0.95 0.0313 and 0.0435. The known pattern's colour error
/// (four photos that agree, 3 levels; 0.0025 unblended, 0.0075 allowed) was 0.0127 with the colour
/// form on level 2, 0.0047 with the difference form, 0.0063 by this part, 0.0071 to 0.95, 0.0048
/// from 0.5 to 0.8. The same part on level 1 too lost the gain (all seams 0.0398 and 0.0499 from 0.7
/// to 0.95); the colour form on level 2 where the two sources of the pixels about differ (in part
/// from a relative difference at the pair's gain of 0.01, all from 0.02) kept less of it with x|x
/// worse (0.0343 and 0.0462, x|x 0.0181 on the first region); on level 3 too: [`MIXED_TOP`]. With
/// the ghosting filter's cut the minority object's
/// colour was 0.0130 of 0.015 allowed by this rule, the colour of the object cut from a photo spread
/// about it (0.0106 without the mixed level).
const MIXED_LOW: f32 = 0.7;

/// The share at and above which an image's band on a mixed level is all of its difference
/// ([`MIXED_LOW`]).
const MIXED_HIGH: f32 = 0.9;

/// The part of an image's band on a mixed level ([`MIXED_LEVEL`] to [`MIXED_TOP`]) that is of its
/// colour where its colours hold `share` of the observed pixels under the kernel of the level above:
/// 1 up to [`MIXED_LOW`], falling linearly to 0 at [`MIXED_HIGH`].
fn colour_part(share: f32) -> f32 {
    ((MIXED_HIGH - share) / (MIXED_HIGH - MIXED_LOW)).clamp(0.0, 1.0)
}

/// The share of the observed pixels under the kernel of a mixed level ([`MIXED_LEVEL`] to
/// [`MIXED_TOP`]) that an image's own colours hold (its own at 1, those past its validity at their
/// weight) above which its seam weights there are spread by the kernel ([`spread_seam`]), all of the
/// spread at a share of 1.
///
/// Measured (pxc-vh5g, `gopro-415` regions 1 and 2, the judge's net step at our seams, main first):
/// all seams 0.0282 and 0.0411 to 0.0252 and 0.0362, seams both sides cover (x|x) 0.0184 and 0.0331
/// to 0.0104 and 0.0252, tangles 0.0009 and 0.0318 to -0.0018 and 0.0290, isolated seams 0.0074 and
/// 0.0214 to -0.0020 and 0.0128, near holes 0.0690 and 0.0125 to 0.0681 and 0.0123; seams one side
/// covers 0.0546 and 0.0254 to 0.0562 and 0.0265, those no side covers -0.0328 and 0.0226 to -0.0304
/// and 0.0237 (their pairs step as before, the steps beside them a little less); the gradient 0 to
/// 8 pixels from the seams -0.3 to -0.4 %. From 0.95 x|x 0.0093 and 0.0239, the other classes and the
/// gradient a little worse (seams no side covers 0.0251 on the second region, the gradient -0.4 %),
/// from 0.8 x|x 0.0090 and 0.0235 with the gradient -0.5 %, from 0.995 all seams 0.0249 and 0.0367.
/// On level 3 alone all seams 0.0283 and 0.0395, on levels 2 to 4 0.0251 and 0.0359, twice on levels
/// 2 and 3 0.0232 and 0.0356, on levels 1 to 3 0.0234 and 0.0356, both with seams one side covers on
/// the second region 0.0283 and 0.0289 and the gradient -0.4 to -0.9 %. A wider soft seam on level 0
/// where both sides cover (20 pixels) gave 0.0221 and 0.0344, the gradient -1.7 %, at two to three
/// times the blend's time; a gate by the share of pixels that hold only the two photos, 0.0268 and
/// 0.0392. The known pattern's colour error 0.0063 to 0.0065 (3 levels) and 0.0052 to 0.0053 (4
/// levels), the dense specks 1 clipped and 3 far as before.
const SPREAD_LOW: f32 = 0.99;

/// The part of the spread of an image's seam weights on a mixed level where its own colours hold
/// `share` of the observed pixels under the kernel: 0 up to [`SPREAD_LOW`], rising linearly to 1 at
/// a share of 1.
fn spread_part(share: f32) -> f32 {
    ((share - SPREAD_LOW) / (1.0 - SPREAD_LOW)).clamp(0.0, 1.0)
}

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

/// Below [`ACROSS_LOW`], at a pixel next to one selected as another image that holds the selected
/// image as its second source, the excess of the share of the pixels selected as other images under
/// the soft seam's kernel that hold the selected image as second source over the share of them where
/// the second source is a source, at and above which the second source takes none of the selected
/// image's seam weight at level 0: of what [`held`] and the soft seam give up it takes all up to an
/// excess of [`ACROSS_SLACK`], falling linearly to none at this; the rest stays the selected image's.
/// In a tangle of seams the photo across an x|o seam is held by only part of the far side, so the
/// bound is not met; its sources hold less than [`HELD_LOW`] of the kernel, and the whole finest band
/// went to its second source, a third photo that is a source only on its own side and often in a
/// patch there. Ours, pxc-hdg3: on `gopro-415`'s two regions of kit-0d16 replayed (as at
/// [`HELD_LOW`]), the x|o seam pixel stepped 0.57 and 0.59 grey levels above the far side's photo's
/// own where it has both pixels (mean |step| 2.79 and 2.54, its own 2.14 and 1.88); in the 21 % of
/// crossings below the bound the far side's photo held none of level 0 there (its share 0.65, the
/// third photo's 0.27 to 0.61, a source at the next pixel in half to two thirds), 1.5 to 2.1 above
/// its own, 0.37 and 0.32 of the excess. With this rule the seam pixel's step fell to 2.64 and 2.43
/// (the first o-side pixel 2.62 to 2.56 and 2.21 to 2.18, the x side's last two pixels as before);
/// all seams 0.0678 and 0.0718 (from 0.0683 and 0.0727), x|o 0.1277 and 0.0843 (0.1306, 0.0861),
/// x|x 0.0184 and 0.0348 (0.0187, 0.0350), o|o 0.0940 and 0.1274 (0.0910, 0.1272); the blend's part
/// at x|o +0.031/+0.018 and +0.035/+0.031 (from +0.033/+0.020 and +0.038/+0.033); the gradient 2
/// pixels and more from the seams as before, 0 to 2 pixels -0.2 and -0.3 %. Without the slack,
/// from 0.2, 0.3, 0.5, 0.7 and 1 all seams 0.0692, 0.0685, 0.0681, 0.0684 and 0.0683 on the first
/// region, 0.0715, 0.0715, 0.0713, 0.0716 and 0.0724 on the second (the seam pixel 2.55, 2.56,
/// 2.60, 2.63 and 2.67 on the first); from 0.6 with the slack 0.0680 and 0.0719. At every pixel below
/// the bound (no neighbour across holding the selected image) the seam pixel fell as far (2.59 and
/// 2.40 from 0.5 without the slack) but o|o seams, where the pixel across does not hold the selected
/// photo, stepped more (0.0971 and 0.1306, all seams 0.0689 and 0.0716; o|o 0.1049 from 0.2: the
/// pairs whose seam pixels it changed stepped more and their controls less); the second source's own
/// share in place of the far side's (it takes what is given up only as far as its share ramps from
/// 0.3 to 0.6) lost o|o more (0.1201 and 0.1342).
const ACROSS_GAP: f32 = 0.5;

/// The excess of [`ACROSS_GAP`] up to which the second source still takes all the selected image
/// gives up. Where photos are tangled in specks the far side holds the selected image and the second
/// source about equally by chance. Ours, pxc-hdg3: in the test of dense specks of differing photos
/// 0 pixels were clipped at black and 5 far in colour with this, as before the rule, 2 and 5
/// without the slack (a few pixels away the selected photo, which sees a dark object, kept some
/// of the finest band and the coarse levels the weights reduce), 1 and 5 from 0.1, 0 and 6 from 0.2;
/// on `gopro-415`'s two regions all seams 0.0681, 0.0678, 0.0678 and 0.0680 on the first from 0,
/// 0.1, 0.15 and 0.2, and 0.0713, 0.0718, 0.0718 and 0.0720 on the second.
const ACROSS_SLACK: f32 = 0.15;

/// The factor of an image's seam weight at a sample where its validity holds `share` of the
/// observed pixels under the kernel: [`FADE_FLOOR`] up to [`FADE_LOW`], rising linearly to 1 at a
/// share of 1. Near the edge of an image's validity (its frame edge, where no other image has it as
/// the second source) its value is a mean over part of the kernel; the images valid across the edge
/// take the bands there, so the seam is blended on the image's side.
fn fade(share: f32) -> f32 {
    let ramp = ((share - FADE_LOW) / (1.0 - FADE_LOW)).clamp(0.0, 1.0);
    FADE_FLOOR + (1.0 - FADE_FLOOR) * ramp
}

/// The mosaic's band on level `l` of `mix`: at each sample with observed pixels its value less the
/// expansion of its value on the level above (its value on the top level).
fn mosaic_band(mix: &[Mixed], l: usize) -> [Plane; 3] {
    let m = &mix[l];
    let below = mix.get(l + 1).map(|up| {
        let (x0, y0, w, h) = (m.seam.x0, m.seam.y0, m.seam.w, m.seam.h);
        up.mosaic.each_ref().map(|p| expand_sum(p, x0, y0, w, h))
    });
    std::array::from_fn(|k| {
        let mut band = m.seam.same_window();
        band.v.par_iter_mut().enumerate().for_each(|(s, o)| {
            let u = m.observed.v[s];
            if u <= 0.0 {
                return;
            }
            let value = m.mosaic[k].v[s] / u;
            *o = match (&below, &m.expanded) {
                (Some(e), Some(eu)) if eu.v[s] > 0.0 => value - e[k].v[s] / eu.v[s],
                _ => value,
            };
        });
        band
    })
}

/// The blended colours of the observed pixels of `target`, a rectangle of `window` (global
/// pixels of a raster of `size`), with `levels` levels above level 0: `px` and `second` hold the
/// window's pixels (module document). The window must hold [`reach`] pixels around `target` where
/// the raster has them, for the colours of the whole raster blended at once. The states, reasons
/// and sources of `target` are those of `px`. `cut`: whether the ghosting filter cut samples from
/// the photos (its masks): then the colours past validity weigh [`PAST_COLOUR_WEIGHT`] everywhere,
/// and the images' bands on the mixed levels are of their differences.
pub fn blend(
    window: &Rect,
    px: &Pixels,
    second: &Second,
    size: (u32, u32),
    levels: u32,
    target: &Rect,
    cut: bool,
) -> Pixels {
    let mut out = px.crop(&Rect { x0: target.x0 - window.x0, y0: target.y0 - window.y0, ..*target });
    let pairs = Pairs::new(window, px, second, levels);
    // The pyramid reads the pixels within its reach of the target, and whether a pixel there is
    // past a seam a side does not cover the pixels [`PAST_NEAR`] about it; the rest of
    // the window holds the pixels the pairs' estimates there read.
    let inner = about(window, target, pyramid_reach(levels) + PAST_NEAR as u32);
    let cropped = (inner != *window).then(|| {
        let r = Rect { x0: inner.x0 - window.x0, y0: inner.y0 - window.y0, ..inner };
        (px.crop(&r), second.crop(window.w, &r))
    });
    let (window, px, second) = match &cropped {
        Some((p, s)) => (&inner, p, s),
        None => (window, px, second),
    };
    let arch = pulp::Arch::new();
    let selection = selection_weights(arch, window, px, second);
    let holders = Holders::new(window, px, second, &selection);
    if holders.weighted().next().is_none() {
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
    // The mosaic's band on each mixed level below the top, for the images' bands there (none where
    // the ghosting filter cut samples: there the colour form stays on the fine levels).
    let mut mixed: Vec<Option<[Plane; 3]>> = if cut {
        Vec::new()
    } else {
        (MIXED_LEVEL..=MIXED_TOP.min(levels.saturating_sub(1)))
            .map(|l| Some(mosaic_band(&mix, l as usize)))
            .collect()
    };
    // One image's pyramid at a time, on the cells it holds (the colour only up to the level above
    // the [`MIXED_TOP`]), the memory used again for the next.
    let mut pyramid: Vec<Level> = (0u32..)
        .zip(&mix)
        .map(|(l, m)| Level::over(&m.seam, if l <= MIXED_TOP + 1 { WITH_COLOUR } else { WITHOUT_COLOUR }))
        .collect();
    let mut spread = Vec::new();
    let of_window =
        Window { window, px, second, selection: &selection, pairs: &pairs, holders: &holders, cut, arch };
    // The images in ascending id: each pixel's sums run in the same order in every window.
    for (id, own) in holders.weighted() {
        pyramid.iter_mut().for_each(Level::clear);
        of_window.image_level(id, own, &mut pyramid[0]);
        for l in 1..=levels {
            // On a mixed level (below the top: `l - 1 < levels`; with the ghosting filter's cut too)
            // the seam weights spread where the image's own colours hold the kernel, and the level
            // above is reduced from the spread weights ([`spread_seam`]).
            let (below, above) = pyramid.split_at_mut(l as usize);
            let (Some(below), Some(above)) = (below.last_mut(), above.first_mut()) else { break };
            if (MIXED_LEVEL..=MIXED_TOP).contains(&(l - 1)) {
                spread_seam(arch, below, &mix[l as usize - 1].observed, &mut spread);
            }
            reduce(below, above, dims(size, l));
        }
        add_image(arch, &pyramid, &mut mix, &mixed);
    }
    // Above the fine levels the images' bands are of their differences to the mosaic (on the mixed
    // levels as far as their colours' part leaves them): each such level adds the mosaic's band,
    // weighted by the level's summed seam weight.
    for l in (FINE_LEVELS as usize + 1)..mix.len() {
        let kept = (l as u32).checked_sub(MIXED_LEVEL).and_then(|i| mixed.get_mut(i as usize)?.take());
        let mosaic = kept.unwrap_or_else(|| mosaic_band(&mix, l));
        let m = &mut mix[l];
        for (k, band) in m.band.iter_mut().enumerate() {
            band.v.par_iter_mut().enumerate().for_each(|(s, o)| {
                let (t, u) = (m.seam.v[s], m.observed.v[s]);
                if t <= 0.0 || u <= 0.0 {
                    return;
                }
                *o += t * mosaic[k].v[s];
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
        let out = blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h), false);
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
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h), false);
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
        let out = blend(&whole(w, h), &px, &sec, (w, h), levels, &whole(w, h), false);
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
    fn a_difference_at_a_seam_both_sides_cover_spreads_over_the_mixed_levels() {
        // Two photos see one textured surface, and one of them also stripes 32 pixels apart along the
        // seam at x = 128 (the photos' content differs at the scale of the mixed levels: their misfit,
        // their shading); each is a source on both sides of the seam (x|x). On the mixed levels the
        // change from one photo's content to the other's runs over a wider band than the seam
        // weights' (`spread_seam`), so the step across the seam is a small part of the stripes'
        // (pxc-vh5g: the steepest step 0.15 of the stripes' over the step beside the seam, 0.20
        // without the spread; pxc-3lrl: 0.145 with the level above reduced from the spread).
        let (w, h) = (256, 64);
        let texture = |x: u32, y: u32| 0.3 + 0.01 * (noise(x, y, 3) - 0.5);
        let stripes = |y: u32| 0.06 * (std::f64::consts::TAU * f64::from(y) / 32.0).sin();
        let lin = |id: u32, x: u32, y: u32| texture(x, y) + if id == 2 { stripes(y) } else { 0.0 };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let side = |x: u32, _| Some(if x < 128 { 1 } else { 2 });
        let (px, sec) = scene(w, h, side, |x, _| Some(if x < 128 { 2 } else { 1 }), colour);
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h), false);
        // The steps across the seam (3 pixels apart) and beside it, and the stripes' step at full
        // strength, in grey levels.
        let at = |rgb: &[u8], x: u32, y: u32| f64::from(rgb[3 * (y * w + x) as usize]);
        let step = |x: u32| {
            (0..h).map(|y| (at(&out.rgb, x, y) - at(&out.rgb, x + 3, y)).abs()).sum::<f64>() / f64::from(h)
        };
        let full =
            (0..h).map(|y| (at(&px.rgb, 200, y) - at(&px.rgb, 50, y)).abs()).sum::<f64>() / f64::from(h);
        let across = (122..132).map(step).fold(0.0, f64::max);
        let beside = (40..50).chain(200..210).map(step).sum::<f64>() / 20.0;
        assert!(
            across - beside < 0.17 * full,
            "step {across:.2} across the seam, {beside:.2} beside it, {full:.2} the stripes'"
        );
    }

    #[test]
    fn a_step_at_a_seam_no_side_covers_spreads_over_the_mixed_level() {
        // Photos 1 and 3 see a dark surface left of x = 128, photos 2 and 4 a bright one right of
        // it (an occlusion edge): 1 is selected on the left with 3 as its second source, 2 on the
        // right with 4, and no pixel holds a photo of the other side, so no image is valid across
        // the seam. On the mixed level each image's band is of its colour there (its colours hold
        // half the kernel above), which spreads the step wider than the difference form; with the
        // ghosting filter's cut the colour form stays on the fine levels, as before the mixed level.
        let (w, h) = (256, 16);
        let lin = |id: u32, x: u32, y: u32| 0.1 * noise(x, y, 5) + if id % 2 == 1 { 0.15 } else { 0.35 };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let (px, sec) = scene(
            w,
            h,
            |x, _| Some(if x < 128 { 1 } else { 2 }),
            |x, _| Some(if x < 128 { 3 } else { 4 }),
            colour,
        );
        let levels = 4;
        let mixed = blend(&whole(w, h), &px, &sec, (w, h), levels, &whole(w, h), false);
        let fine = blend(&whole(w, h), &px, &sec, (w, h), levels, &whole(w, h), true);
        let at = |rgb: &[u8], x: u32, y: u32| f64::from(rgb[3 * (y * w + x) as usize]);
        // The step of the means of 2 columns either side of the seam.
        let step = |rgb: &[u8]| {
            let side = |xs: std::ops::Range<u32>| {
                let n = (xs.len() * h as usize) as f64;
                xs.flat_map(|x| (0..h).map(move |y| (x, y))).map(|(x, y)| at(rgb, x, y)).sum::<f64>() / n
            };
            side(128..130) - side(126..128)
        };
        let (raw, mixed_step, fine_step) = (step(&px.rgb), step(&mixed.rgb), step(&fine.rgb));
        assert!(raw > 40.0, "raw step {raw}");
        assert!(
            fine_step < 0.5 * raw,
            "step {fine_step} of raw {raw} with the colour form on the fine levels"
        );
        assert!(
            mixed_step < 0.7 * fine_step,
            "step {mixed_step} on the mixed level, {fine_step} without, raw {raw}"
        );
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
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h), false);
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
    fn past_a_seam_a_side_does_not_cover_the_colours_past_validity_weigh_little() {
        // Image 1 meets image 2 at x = 32. Image 3 is the second source on both sides, with image
        // 1's texture on its side and a texture of its own on image 2's (an occlusion edge: the
        // photos see different things there). Neither side holds the photo across, so past their
        // validity images 1 and 2 have image 3's colours at their gains, which in their fine bands
        // carried the far side's texture to the seam: with them at their full weight (as with the
        // ghosting filter's cuts) the seam steps more over its controls. Where each side holds the
        // photo across as its second source nothing changes.
        let (w, h) = (64, 64);
        let lin = |id: u32, x: u32, y: u32| {
            let n = |seed| 0.2 * (noise(seed, x, y) - 0.5);
            match (id, x < 32) {
                (1, _) | (3, true) => 0.3 + n(1),
                (2, _) => 0.5 + n(2),
                _ => 0.5 + n(13),
            }
        };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let excess = |out: &Pixels| {
            let g = |x: u32, y: u32| f64::from(out.rgb[3 * (y * w + x) as usize]);
            let (mut step, mut control) = (0.0, 0.0);
            for y in 4..h - 4 {
                step += (g(30, y) - g(33, y)).abs();
                control += (10..20).chain(44..54).map(|x| (g(x, y) - g(x + 3, y)).abs()).sum::<f64>() / 20.0;
            }
            (step - control) / f64::from(h - 8)
        };
        let side = |x: u32, _| Some(if x < 32 { 1 } else { 2 });
        let (px, sec) = scene(w, h, side, |_, _| Some(3), colour);
        let (own, full) = [false, true]
            .map(|cut| excess(&blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h), cut)))
            .into();
        assert!(own < full - 0.25, "seam excess {own:.2} grey levels, {full:.2} with the full weight");
        let (px, sec) = scene(w, h, side, |x, _| Some(if x < 32 { 2 } else { 1 }), colour);
        let [a, b] = [false, true].map(|cut| blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h), cut));
        assert_eq!(a, b, "a seam both sides cover");
        // Only image 1's side holds the photo across (x|o): image 2 sees image 1's side too and image
        // 2's side holds image 3, which sees a texture of its own there. Image 1's colours past its
        // validity are image 2's content on the side image 1 does not see; that side does not hold
        // image 1, so they weigh little too.
        let lin = |id: u32, x: u32, y: u32| {
            let n = |seed| 0.2 * (noise(seed, x, y) - 0.5);
            match (id, x < 32) {
                (1, _) | (2, true) => 0.3 + n(1),
                (2, false) => 0.5 + n(2),
                _ => 0.5 + n(13),
            }
        };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let (px, sec) = scene(w, h, side, |x, _| Some(if x < 32 { 2 } else { 3 }), colour);
        let (own, full) = [false, true]
            .map(|cut| excess(&blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h), cut)))
            .into();
        assert!(own < full - 0.25, "x|o: seam excess {own:.2} grey levels, {full:.2} with the full weight");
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
        let out = blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h), false);
        let at = |x: u32, y: u32| i32::from(out.rgb[3 * (y * w + x) as usize]);
        for x in 28..40 {
            for y in 0..h - 1 {
                let step = (at(x, y + 1) - at(x, y)).abs();
                assert!(step <= 2, "({x}, {y}): image 3's stripes step {step}");
            }
        }
    }

    #[test]
    fn a_third_photo_takes_no_finest_band_where_the_far_side_holds_the_photo_in_part() {
        // As above, but image 1's side holds image 2 as the second source on its last column and on
        // every other row of the column before (image 4 elsewhere): about 0.6 of the pixels across
        // under the soft seam's kernel hold image 2, below [`ACROSS_LOW`], and image 2's sources hold
        // too little of the kernel for its ramp. Image 3 is a source on image 2's side only, and
        // image 2 at the seam is held next across: there image 2 keeps the finest band, so image 3's
        // stripes do not show at the seam pixel (pxc-hdg3: they stepped 64 grey levels there).
        let (w, h) = (64, 16);
        let lin = |id: u32, _x: u32, y: u32| if id == 3 { [0.15, 0.45][(y % 2) as usize] } else { 0.3 };
        let colour = |id, x, y| [linear_to_srgb(lin(id, x, y)); 3];
        let held = |x: u32, y: u32| x == 31 || (x == 30 && y % 2 == 0);
        let (px, sec) = scene(
            w,
            h,
            |x, _| Some(if x < 32 { 1 } else { 2 }),
            |x, y| {
                Some(if x >= 32 {
                    3
                } else if held(x, y) {
                    2
                } else {
                    4
                })
            },
            colour,
        );
        let out = blend(&whole(w, h), &px, &sec, (w, h), 3, &whole(w, h), false);
        let at = |x: u32, y: u32| i32::from(out.rgb[3 * (y * w + x) as usize]);
        for y in 0..h - 1 {
            let step = (at(32, y + 1) - at(32, y)).abs();
            assert!(step <= 2, "(32, {y}): image 3's stripes step {step}");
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
        let out = blend(&whole(w, h), &px, &sec, (w, h), 4, &whole(w, h), false);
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
            let all = blend(&whole(w, h), &px, &sec, (w, h), levels, &whole(w, h), false);
            // The blend's own reach: no ramp or specks here.
            let r = reach(levels) - ramp_reach() - specks_reach();
            let tile = 32;
            for ty in (0..h).step_by(tile as usize) {
                for tx in (0..w).step_by(tile as usize) {
                    let target = Rect { x0: tx, y0: ty, w: tile.min(w - tx), h: tile.min(h - ty) };
                    let (x0, y0) = (tx.saturating_sub(r), ty.saturating_sub(r));
                    let (x1, y1) = ((target.x0 + target.w + r).min(w), (target.y0 + target.h + r).min(h));
                    let window = Rect { x0, y0, w: x1 - x0, h: y1 - y0 };
                    let part = blend(
                        &window,
                        &px.crop(&window),
                        &sec.crop(w, &window),
                        (w, h),
                        levels,
                        &target,
                        false,
                    );
                    let expected = all.crop(&target);
                    assert_eq!(part, expected, "levels {levels}, tile ({tx}, {ty})");
                }
            }
        }
    }
}
