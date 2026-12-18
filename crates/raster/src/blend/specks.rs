//! The specks of the selection (plans/fv/dense.md §5.14a, "Default seams"), on the seam selection
//! after the ramp ([`super::ramp`]) and before the blend.
//!
//! Where two photos score about the same, the score alone flips between them pixel by pixel on a
//! rough surface: specks of one photo within another, a few pixels each, where the photo around is
//! valid too. Each speck is a ring of seam pixel pairs, and at the scale of a few pixels the two
//! photos' textures do not line up, so the blend cannot hide the ring.
//!
//! A pixel whose selected image `A` holds a speck (its 4-connected component of observed pixels
//! selected as `A` has at most [`SPECK`] pixels) and whose second source `B` is valid there takes
//! `B`, and `A` becomes its second source, where more of the observed pixels within [`VOTE`]
//! pixels (a square) are selected as `B` than as `A`. A speck of a photo where the photo around
//! has no valid sample (it is hidden there) keeps its photo. Every decision reads the selection as
//! it came, so the result does not depend on the order of the pixels, and a pixel reads the input
//! less than [`specks_reach`] pixels away: a window that holds that many pixels about a pixel (or
//! the raster's border) gives it the move of the whole raster.

use rayon::prelude::*;

use crate::grid::{NO_SOURCE, Pixels, Rect, State};

use super::Second;

/// The most pixels of a speck. Ours, pxc-zmjq: on the 14-megapixel region of `gopro-415`'s
/// replayed layers after the ramp, the seam excess against the reference run at the same places
/// (its value there in brackets) was 0.489 (0.281) grey levels with no move, 0.465 (0.269) with
/// specks of up to 8 pixels, 0.453 (0.264) with 24 and 0.450 (0.262) with 64; the reach grows with
/// it.
pub const SPECK: u32 = 24;

/// The radius of the square of the vote about a pixel of a speck. Ours, pxc-zmjq: on that region
/// 0.459 (0.266) with 2, 0.453 (0.264) with 3 and 0.454 (0.263) with 5.
pub const VOTE: u32 = 3;

/// The pixels about a pixel whose input its move reads: its component up to one pixel past
/// [`SPECK`] (within [`SPECK`] steps of it) and the square of the vote.
pub const fn specks_reach() -> u32 {
    if SPECK > VOTE { SPECK + 1 } else { VOTE + 1 }
}

/// Moves the specks of the selection of the pixels of `window` to their second sources (module
/// document): the selected and second sources (and their colours) of the pixels that move are
/// exchanged. A pixel less than [`specks_reach`] pixels from a side of the window that is not the
/// raster's border may move otherwise than in the whole raster. Gives the number of pixels moved.
pub fn specks(window: &Rect, px: &mut Pixels, second: &mut Second) -> u64 {
    let (w, h) = (window.w as usize, window.h as usize);
    if w == 0 || h == 0 {
        return 0;
    }
    let moves: Vec<usize> = {
        let (source, state, other) = (&px.source, &px.state, &second.source);
        let image =
            |p: usize| (state[p] == State::Observed as u8 && source[p] != NO_SOURCE).then_some(source[p]);
        let (v, n) = (VOTE as usize, SPECK as usize);
        (0..w * h)
            .into_par_iter()
            .filter(|&p| {
                let (Some(a), b) = (image(p), other[p]) else { return false };
                if b == NO_SOURCE || b == a {
                    return false;
                }
                let (x, y) = (p % w, p / w);
                // The vote: the observed pixels of the square selected as each of the two.
                let (mut na, mut nb) = (0u32, 0u32);
                for qy in y.saturating_sub(v)..(y + v + 1).min(h) {
                    for qx in x.saturating_sub(v)..(x + v + 1).min(w) {
                        match image(qy * w + qx) {
                            Some(c) if c == a => na += 1,
                            Some(c) if c == b => nb += 1,
                            _ => {}
                        }
                    }
                }
                nb > na && component_at_most(p, a, n, w, h, &image)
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

/// Whether the 4-connected component of the pixels selected as `a` that holds `p` has at most
/// `n` pixels: a search from `p` that stops at its `n + 1`-th pixel (so it reads pixels at most
/// `n` steps away).
fn component_at_most(
    p: usize,
    a: u32,
    n: usize,
    w: usize,
    h: usize,
    image: &impl Fn(usize) -> Option<u32>,
) -> bool {
    let mut seen: Vec<usize> = Vec::with_capacity(n + 1);
    seen.push(p);
    let mut next = 0;
    while next < seen.len() {
        let q = seen[next];
        next += 1;
        let (x, y) = (q % w, q / w);
        let around = [
            (x > 0).then(|| q - 1),
            (x + 1 < w).then(|| q + 1),
            (y > 0).then(|| q - w),
            (y + 1 < h).then(|| q + w),
        ];
        for r in around.into_iter().flatten() {
            if image(r) == Some(a) && !seen.contains(&r) {
                seen.push(r);
                if seen.len() > n {
                    return false;
                }
            }
        }
    }
    true
}
