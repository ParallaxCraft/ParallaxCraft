//! The ramp near the edges of each image's data (plans/fv/dense.md §5.14a, "Default seams": each
//! output pixel goes to the image with the best score among the images with data there, with a
//! soft ramp near the edges of each image's data; DP-090), on the seam selection before the blend.
//!
//! The score alone puts a seam wherever the better image's data ends: a frame edge, a mask, or a
//! hole where the surface hides part of the photo (DP-091). There the image across has no data on
//! the far side, the blend has nothing to mix on that side, and the seam stays a step; along
//! ridges, rims and crevices, where each photo sees one side, the holes leave specks of the other
//! photo, each a ring of such steps (pxc-01kg: on a region of `gopro-415` the components of at
//! most 64 pixels held 0.6 % of the observed pixels and bordered 43 % of the seam pixel pairs).
//!
//! The ramp moves such a seam into the image whose data ends, where both images have data. Its
//! seeds are the edges of the images' data at the seams: an observed pixel of image `A` beside
//! (one of its four neighbours, left, right, up, down, the first that holds) an observed pixel of
//! image `B` whose data does not reach it, `B` not its second source (with the second source the
//! image across the nearest seam wherever that image has a valid sample, `crate::seams`). A pixel
//! of `B` whose second source is `A` takes `A`, and `B` becomes its second source, where the
//! nearest seed of `B`'s data within [`RAMP`] pixels (Euclidean; at one distance the first in
//! the order of the offset, rows then columns) is one of `A`'s; a pixel whose second source is
//! not that image keeps its own. This is the ramp at its steepest: within [`RAMP`] pixels of the
//! edge an image gives way to the image whose data reaches there, whatever their scores (the
//! blend's input carries no scores; near a seam they differ little). Every decision reads the
//! selection as it came, so the result does not depend on the order of the pixels, and a pixel
//! reads the input less than [`ramp_reach`] pixels away: a window that holds that many pixels
//! about a pixel (or the raster's border) gives it the move of the whole raster.
//!
//! On a 14-megapixel region of `gopro-415`'s replayed layers (the blend of pxc-x2ph after it) the
//! seam excess fell from 0.800 grey levels to 0.737, 0.650, 0.601 and 0.571 with a ramp of 3, 6,
//! 10 and 16 pixels; [`RAMP`] is that of DP-090, the gain past it small for the pixels it moves.

use rayon::prelude::*;

use crate::grid::{NO_SOURCE, Pixels, Rect, State};

use super::Second;

/// The width of the ramp near the edges of each image's data, output pixels (DP-090's ten;
/// measured on `gopro-415`, module document).
pub const RAMP: u32 = 10;

/// The pixels about a pixel whose input its move reads: the seeds within [`RAMP`] and the
/// neighbours that make them.
pub const fn ramp_reach() -> u32 {
    RAMP + 1
}

/// The offsets `(dy, dx)` from a seed to a pixel within `r` pixels, nearest first, then by `dy`
/// and `dx`.
fn offsets(r: u32) -> Vec<(i64, i64)> {
    let r = i64::from(r);
    let mut out: Vec<(i64, i64)> = (-r..=r)
        .flat_map(|dy| (-r..=r).map(move |dx| (dy, dx)))
        .filter(|&(dy, dx)| (dy, dx) != (0, 0) && dy * dy + dx * dx <= r * r)
        .collect();
    out.sort_by_key(|&(dy, dx)| (dy * dy + dx * dx, dy, dx));
    out
}

/// Moves the seams of the pixels of `window` off the edges of the images' data (module
/// document): the selected and second sources (and their colours) of the pixels that move are
/// exchanged. A pixel less than [`ramp_reach`] pixels from a side of the window that is not the
/// raster's border may move otherwise than in the whole raster. Gives the number of pixels moved.
pub fn ramp(window: &Rect, px: &mut Pixels, second: &mut Second) -> u64 {
    let (w, h) = (window.w as usize, window.h as usize);
    if w == 0 || h == 0 {
        return 0;
    }
    let moves: Vec<usize> = {
        let (source, state, other) = (&px.source, &px.state, &second.source);
        let image =
            |p: usize| (state[p] == State::Observed as u8 && source[p] != NO_SOURCE).then_some(source[p]);
        // The seeds: per pixel its image and the image whose data ends at it.
        let seeds: Vec<Option<(u32, u32)>> = (0..w * h)
            .into_par_iter()
            .map(|q| {
                let a = image(q)?;
                let (x, y) = (q % w, q / w);
                let around = [
                    (x > 0).then(|| q - 1),
                    (x + 1 < w).then(|| q + 1),
                    (y > 0).then(|| q - w),
                    (y + 1 < h).then(|| q + w),
                ];
                around
                    .into_iter()
                    .flatten()
                    .find_map(|n| image(n).filter(|&b| b != a && other[q] != b).map(|b| (a, b)))
            })
            .collect();
        // The seeds summed over the window, for the test of a box about a pixel.
        let mut sum = vec![0u32; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut row = 0u32;
            for x in 0..w {
                row += u32::from(seeds[y * w + x].is_some());
                sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + row;
            }
        }
        let r = RAMP as usize;
        let near = |x: usize, y: usize| {
            let (x0, y0, x1, y1) =
                (x.saturating_sub(r), y.saturating_sub(r), (x + r + 1).min(w), (y + r + 1).min(h));
            sum[y1 * (w + 1) + x1] + sum[y0 * (w + 1) + x0] > sum[y0 * (w + 1) + x1] + sum[y1 * (w + 1) + x0]
        };
        let offsets = offsets(RAMP);
        (0..w * h)
            .into_par_iter()
            .filter(|&p| {
                let (Some(b), a) = (image(p), other[p]) else { return false };
                if a == NO_SOURCE || a == b || !near(p % w, p / w) {
                    return false;
                }
                let (x, y) = ((p % w) as i64, (p / w) as i64);
                for &(dy, dx) in &offsets {
                    let (qx, qy) = (x - dx, y - dy);
                    if qx < 0 || qy < 0 || qx >= w as i64 || qy >= h as i64 {
                        continue;
                    }
                    if let Some((sa, sb)) = seeds[qy as usize * w + qx as usize]
                        && sb == b
                    {
                        return sa == a;
                    }
                }
                false
            })
            .collect()
    };
    for &p in &moves {
        std::mem::swap(&mut px.source[p], &mut second.source[p]);
        for k in 0..3 {
            std::mem::swap(&mut px.rgb[3 * p + k], &mut second.rgb[3 * p + k]);
        }
    }
    moves.len() as u64
}
