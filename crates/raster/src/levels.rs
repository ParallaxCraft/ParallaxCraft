//! Reduced levels (crate document, "Tiles, reduced levels, and the product").

use rayon::prelude::*;

use crate::grid::{Pixels, Reason, State, linear_to_srgb, srgb_to_linear};

/// The reduced levels of a raster made from its level-0 rows as they come, a band at a time
/// ([`Pyramid::push`], then [`Pyramid::finish`]): each level holds the rows of the level above it
/// until it has two rows of tiles of them, reduces them to one row of tiles, gives that row
/// (the level, the tile row, its pixels) and passes it on to the next level. So a level holds at
/// most two rows of tiles of the level above it, and its rows are those of [`reduce`] on the
/// whole level above (only the last band of a level can have an odd number of rows).
#[derive(Debug)]
pub struct Pyramid {
    tile: u32,
    /// The rows of the level above, and the next tile row, of each reduced level.
    levels: Vec<(Pixels, u32)>,
}

impl Pyramid {
    /// The reduced levels of a raster of `width × height` pixels and tiles of `tile` pixels
    /// ([`reduced_levels`]).
    pub fn new(width: u32, height: u32, tile: u32) -> Self {
        let n = reduced_levels(width, height, tile.max(1));
        let levels = (0..n).map(|_| (Pixels::empty(0, 0, Reason::None), 0)).collect();
        Self { tile: tile.max(1), levels }
    }

    /// The peak memory of the pyramid of a raster `width` pixels wide, without the rows given
    /// to it: each reduced level holds up to two rows of tiles of the level above (the level
    /// widths add up to less than twice the raster's, one more pixel a level), and the rows it
    /// reduces, its row of tiles and their crops while it gives them, all of [`Pixels`] (9 bytes
    /// a pixel).
    pub fn memory(width: u32, height: u32, tile: u32) -> u64 {
        let levels = u64::from(reduced_levels(width, height, tile.max(1)));
        let (w, t) = (u64::from(width), u64::from(tile));
        let per_pixel = 9;
        // Held: 2t rows of each level above, the widths adding up to 2w + levels; then a take of
        // 2t rows of the widest (w), its reduced row (w / 2) and its crops (w / 2).
        per_pixel * t * (2 * (2 * w + levels) + 2 * w + w)
    }

    /// The next rows of level 0, in order from the top; `emit` gets each complete tile row of a
    /// reduced level.
    pub fn push<E>(
        &mut self,
        rows: &Pixels,
        emit: &mut impl FnMut(u32, u32, &Pixels) -> Result<(), E>,
    ) -> Result<(), E> {
        self.feed(0, rows, false, emit)
    }

    /// The last rows of every level, after the last [`Pyramid::push`].
    pub fn finish<E>(mut self, emit: &mut impl FnMut(u32, u32, &Pixels) -> Result<(), E>) -> Result<(), E> {
        for k in 0..self.levels.len() {
            let empty = Pixels::empty(0, 0, Reason::None);
            self.feed(k, &empty, true, emit)?;
        }
        Ok(())
    }

    /// Rows of the level above reduced level `k + 1`; at the end, all that is held.
    fn feed<E>(
        &mut self,
        k: usize,
        rows: &Pixels,
        end: bool,
        emit: &mut impl FnMut(u32, u32, &Pixels) -> Result<(), E>,
    ) -> Result<(), E> {
        let Some((held, _)) = self.levels.get_mut(k) else { return Ok(()) };
        if rows.h > 0 {
            held.append_rows(rows);
        }
        loop {
            let (held, next) = &mut self.levels[k];
            let take = if held.h >= 2 * self.tile {
                2 * self.tile
            } else if end && held.h > 0 {
                held.h
            } else {
                return Ok(());
            };
            let out = reduce(&held.take_rows(take));
            let ty = *next;
            *next += 1;
            emit(k as u32 + 1, ty, &out)?;
            self.feed(k + 1, &out, false, emit)?;
        }
    }
}

/// The level that halves `src` from the same origin: a reduced pixel is observed only when every
/// pixel of its footprint (clipped to the raster) is observed, filled when all are observed or
/// filled and one or more is filled, and else empty; its colour is the linear mean of the
/// non-empty pixels. Reduced levels keep no reason (the reason of an empty reduced pixel is
/// [`Reason::None`]).
pub fn reduce(src: &Pixels) -> Pixels {
    let (w, h) = (src.w.div_ceil(2), src.h.div_ceil(2));
    let mut out = Pixels::empty(w, h, Reason::None);
    if w == 0 || h == 0 {
        return out;
    }
    // Rows of the reduced level on the threads of the current pool; each row is its own.
    out.state
        .par_chunks_mut(w as usize)
        .zip(out.rgb.par_chunks_mut(3 * w as usize))
        .enumerate()
        .for_each(|(y, (state, rgb))| reduce_row(src, y as u32, state, rgb));
    out
}

/// One row `y` of the reduced level: its states and colours (both start empty and black).
fn reduce_row(src: &Pixels, y: u32, state: &mut [u8], rgb: &mut [u8]) {
    let rows = if 2 * y + 1 < src.h { 2 } else { 1 };
    let empty = State::Empty as u8;
    for x in 0..state.len() as u32 {
        let cols = if 2 * x + 1 < src.w { 2 } else { 1 };
        let i0 = (2 * y * src.w + 2 * x) as usize;
        // A footprint with no observed or filled pixel stays empty: no colour to sum.
        let any = (0..rows).any(|dy| {
            let i = i0 + (dy * src.w) as usize;
            src.state[i..i + cols as usize].iter().any(|&s| s != empty)
        });
        if !any {
            continue;
        }
        let mut sum = [0.0; 3];
        let (mut count, mut observed, mut filled) = (0u32, 0u32, 0u32);
        for dy in 0..rows {
            for dx in 0..cols {
                let i = i0 + (dy * src.w + dx) as usize;
                match State::from_byte(src.state[i]) {
                    Some(State::Observed) => observed += 1,
                    Some(State::Filled) => filled += 1,
                    _ => continue,
                }
                count += 1;
                for k in 0..3 {
                    sum[k] += srgb_to_linear(src.rgb[3 * i + k]);
                }
            }
        }
        let footprint = rows * cols;
        let o = x as usize;
        state[o] = if observed == footprint {
            State::Observed as u8
        } else if observed + filled == footprint {
            State::Filled as u8
        } else {
            empty
        };
        if state[o] != empty && count > 0 {
            for k in 0..3 {
                rgb[3 * o + k] = linear_to_srgb(sum[k] / count as f64);
            }
        }
    }
}

/// The number of reduced levels of a raster: levels are made until one tile holds the level.
pub fn reduced_levels(width: u32, height: u32, tile: u32) -> u32 {
    let (mut w, mut h, mut n) = (width, height, 0);
    while w > tile || h > tile {
        w = w.div_ceil(2);
        h = h.div_ceil(2);
        n += 1;
    }
    n
}
