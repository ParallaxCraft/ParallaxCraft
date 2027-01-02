//! The seam weights of the selected images at level 0 (module document of [`super`]; the rules at
//! [`super::SOFT`], [`super::HELD_LOW`], [`super::ACROSS_LOW`] and [`super::ACROSS_GAP`]).
//!
//! The shares of a pixel are sums of whole numbers under the kernel [`SOFT_KERNEL`]² about it, exact
//! in any order. So they are made for a block of pixels at a time, per image that is a source there,
//! along rows and then along columns (pxc-7z5e: pixel by pixel, 225 samples each, they took 16 % of
//! the blend).

use pulp::{Simd, WithSimd};
use rayon::prelude::*;

use crate::grid::{NO_SOURCE, Pixels, Rect, State};

use super::{ACROSS_GAP, ACROSS_LOW, ACROSS_SLACK, SOFT, SOFT_KERNEL, Second, held};

/// The side of a block of pixels.
const SIDE: usize = 16;
/// The side of the square that the sums of a block read.
const READ: usize = SIDE + 2 * SOFT;

/// A weight of 0 or 1, or an image id, per pixel of the square that a block reads, row by row.
type Square = [[u32; READ]; READ];
/// A sum per pixel of a block.
type Sums = [[u32; SIDE]; SIDE];

/// The sums of `of` under the kernel about each pixel of the block.
#[inline(always)]
fn sums(of: &Square) -> Sums {
    let mut rows = [[0u32; SIDE]; READ];
    for (out, row) in rows.iter_mut().zip(of) {
        for (m, k) in SOFT_KERNEL.iter().enumerate() {
            for (c, o) in out.iter_mut().enumerate() {
                *o += k * row[m + c];
            }
        }
    }
    let mut out = [[0u32; SIDE]; SIDE];
    for (r, out) in out.iter_mut().enumerate() {
        for (m, k) in SOFT_KERNEL.iter().enumerate() {
            for (o, v) in out.iter_mut().zip(&rows[r + m]) {
                *o += k * v;
            }
        }
    }
    out
}

/// The sums of the pixels selected as image `id`, and of those where it is a source.
#[inline(always)]
fn sums_of(selected: &Square, second: &Square, id: u32) -> (Sums, Sums) {
    let (mut own, mut source) = ([[0u32; READ]; READ], [[0u32; READ]; READ]);
    for r in 0..READ {
        for c in 0..READ {
            own[r][c] = u32::from(selected[r][c] == id);
            source[r][c] = u32::from(selected[r][c] == id) | u32::from(second[r][c] == id);
        }
    }
    (sums(&own), sums(&source))
}

/// The selected image's seam weight at level 0 of each pixel of the window (row order): where the
/// pixel has a second source, the ramp ([`held`]) of the share of the observed pixels under the
/// kernel [`SOFT_KERNEL`]² about it where the selected image is a source (its colours past its
/// validity do not count: [`super::pairs`]; where the pixels selected as other images mostly hold it
/// as their second source, [`ACROSS_LOW`], 1 less the excess of the second source's share where it is
/// a source over that share), times the share of the observed pixels selected as it among
/// those selected as it or as the second source under the same kernel (the soft seam: within
/// [`SOFT`] pixels of a seam between the two the pixel takes some of the second's finest band); below
/// the bound, next to a pixel selected as another image that holds it as second source, of what that
/// gives up the second source takes only the part [`ACROSS_GAP`] passes; 1 elsewhere. The rest of
/// the pixel's seam weight is its second source's.
pub(super) fn selection_weights(arch: pulp::Arch, window: &Rect, px: &Pixels, second: &Second) -> Vec<f32> {
    let w = window.w as usize;
    let mut out = vec![1.0f32; w * window.h as usize];
    if w == 0 {
        return out;
    }
    out.par_chunks_mut(w * SIDE).enumerate().for_each(|(b, rows)| {
        arch.dispatch(Blocks { window, px, second, y0: b * SIDE, rows });
    });
    out
}

/// A row of blocks of pixels from the window row `y0`, into `rows` (a [`WithSimd`] value, not a
/// closure, as the kernels of [`super::cells`]).
struct Blocks<'a> {
    window: &'a Rect,
    px: &'a Pixels,
    second: &'a Second,
    y0: usize,
    rows: &'a mut [f32],
}

impl WithSimd for Blocks<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        for x0 in (0..self.window.w as usize).step_by(SIDE) {
            block(self.window, self.px, self.second, (x0, self.y0), self.rows);
        }
    }
}

/// The weights of the block of pixels from (x0, y0) of the window, into `rows`, the window's rows
/// from `y0`.
#[inline(always)]
fn block(window: &Rect, px: &Pixels, second: &Second, (x0, y0): (usize, usize), rows: &mut [f32]) {
    let (w, h) = (window.w as usize, window.h as usize);
    let (x1, y1) = ((x0 + SIDE).min(w), (y0 + SIDE).min(h));
    let observed = |p: usize| px.state[p] == State::Observed as u8;
    let two = |p: usize| observed(p) && second.source[p] != NO_SOURCE;
    if !(y0..y1).any(|y| (y * w + x0..y * w + x1).any(two)) {
        return;
    }
    // The observed pixels of the square about the block, their selected and their second images.
    let mut seen: Square = [[0; READ]; READ];
    let mut selected: Square = [[NO_SOURCE; READ]; READ];
    let mut other: Square = [[NO_SOURCE; READ]; READ];
    let (mut first, mut alone) = (None, true);
    for r in SOFT.saturating_sub(y0)..READ.min(h + SOFT - y0) {
        for c in SOFT.saturating_sub(x0)..READ.min(w + SOFT - x0) {
            let p = (y0 + r - SOFT) * w + x0 + c - SOFT;
            if observed(p) {
                seen[r][c] = 1;
                selected[r][c] = px.source[p];
                other[r][c] = second.source[p];
                alone &= *first.get_or_insert(px.source[p]) == px.source[p];
            }
        }
    }
    if alone {
        // Every square is of one selected image: shares of 1.
        for y in y0..y1 {
            for x in x0..x1 {
                if two(y * w + x) {
                    rows[(y - y0) * w + x] = held(1.0);
                }
            }
        }
        return;
    }
    // Of each pixel with a second source: `all`: the observed pixels; `sa`, `sb`: those selected
    // as its selected image `a`, as its second source `b`; `kept`, `kept_b`: those where `a`, `b`
    // is a source.
    let all = sums(&seen);
    let zero: Sums = [[0; SIDE]; SIDE];
    let (mut sa, mut sb, mut kept, mut kept_b) = (zero, zero, zero, zero);
    let mut done: Vec<u32> = Vec::with_capacity(16);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = y * w + x;
            if !two(p) {
                continue;
            }
            for id in [px.source[p], second.source[p]] {
                if done.contains(&id) {
                    continue;
                }
                done.push(id);
                let (own, source) = sums_of(&selected, &other, id);
                for r in 0..SIDE {
                    for c in 0..SIDE {
                        if selected[r + SOFT][c + SOFT] == id {
                            (sa[r][c], kept[r][c]) = (own[r][c], source[r][c]);
                        }
                        if other[r + SOFT][c + SOFT] == id {
                            (sb[r][c], kept_b[r][c]) = (own[r][c], source[r][c]);
                        }
                    }
                }
            }
        }
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let p = y * w + x;
            if !two(p) {
                continue;
            }
            let (r, c) = (y - y0, x - x0);
            let (a, b) = (px.source[p], second.source[p]);
            let (all, sa, kept, kept_b) = (all[r][c], sa[r][c], kept[r][c], kept_b[r][c]);
            let sb = if a == b { 0 } else { sb[r][c] };
            // `sa`, `kept` and `all` hold the pixel itself, so the shares are defined.
            let share = (f64::from(kept) / f64::from(all)) as f32;
            let share_b = (f64::from(kept_b) / f64::from(all)) as f32;
            // Where the pixels selected as other images (`all - sa`) mostly hold `a` as their second
            // source (`kept - sa`: a seam held from the far side), `a` gives its finest band to `b`
            // only as far as `b`'s sources hold more of the kernel.
            let (others, held_across) = (all - sa, kept - sa);
            let across = if others == 0 { 1.0 } else { (f64::from(held_across) / f64::from(others)) as f32 };
            let share = if across >= ACROSS_LOW { 1.0 - (share_b - share).max(0.0) } else { share };
            let weight = held(share) * (f64::from(sa) / f64::from(sa + sb)) as f32;
            // Below that bound, at a pixel next to one selected as another image that holds `a` as its
            // second source, `b` takes what `a` gives up only as far as `b` is a source of the pixels
            // selected as other images no less than they hold `a` ([`ACROSS_GAP`]); the rest stays
            // `a`'s. (`others` is above zero below the bound.)
            let (qr, qc) = (r + SOFT, c + SOFT);
            let next_to_held = [(qr, qc + 1), (qr, qc - 1), (qr + 1, qc), (qr - 1, qc)]
                .iter()
                .any(|&(r, c)| seen[r][c] == 1 && selected[r][c] != a && other[r][c] == a);
            rows[r * w + x] = if across < ACROSS_LOW && next_to_held {
                // `ab`: the pixels selected as `a` with `b` as their second source.
                let mut ab = 0u32;
                for (j, ky) in SOFT_KERNEL.iter().enumerate() {
                    for (i, kx) in SOFT_KERNEL.iter().enumerate() {
                        ab += ky
                            * kx
                            * u32::from(selected[r + j][c + i] == a)
                            * u32::from(other[r + j][c + i] == b);
                    }
                }
                let present_b = (f64::from(kept_b - ab) / f64::from(others)) as f32;
                let excess = (across - present_b - ACROSS_SLACK).max(0.0);
                let passed = (1.0 - excess / (ACROSS_GAP - ACROSS_SLACK)).clamp(0.0, 1.0);
                1.0 - (1.0 - weight) * passed
            } else {
                weight
            };
        }
    }
}
