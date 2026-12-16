//! The common lattice of the raster's pyramids (plans/fv/dense.md §5.14a: one output grid and one
//! pyramid origin hold for the whole raster): the blend ([`crate::blend`]) and the colour
//! enhancement ([`crate::enhance`]) build their levels on it. Sample `i` of level `k + 1` sits at
//! sample `2i` of level `k` (pixel `2^(k+1) i` of level 0); a level is the binomial kernel
//! `[1 4 6 4 1] / 16` (Burt and Adelson 1983 with a = 0.375, exact in binary) summed over the
//! samples that exist; an expansion is the same kernel scaled by two. Every sum runs in the order
//! of the kernel's taps, so a value depends on its neighbourhood only, never on the window that
//! holds it.

use rayon::prelude::*;

/// The reduction kernel (binomial, a = 0.375).
pub(crate) const KERNEL: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];

/// A rectangle of samples of one level of the common lattice, rows top to bottom: `x0`, `y0`
/// are the global sample indices of its first column and row.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub v: Vec<f32>,
}

impl Plane {
    pub fn zeros(x0: u32, y0: u32, w: u32, h: u32) -> Plane {
        Plane { x0, y0, w, h, v: vec![0.0; w as usize * h as usize] }
    }

    /// The value at global sample (x, y), which must be inside.
    pub fn at(&self, x: u32, y: u32) -> f32 {
        self.v[(y - self.y0) as usize * self.w as usize + (x - self.x0) as usize]
    }

    /// The part `[x0, x0 + w) × [y0, y0 + h)` (global indices), which must be inside.
    pub fn crop(&self, x0: u32, y0: u32, w: u32, h: u32) -> Plane {
        let mut out = Plane::zeros(x0, y0, w, h);
        for r in 0..h as usize {
            let s = (y0 - self.y0) as usize + r;
            let from = s * self.w as usize + (x0 - self.x0) as usize;
            out.v[r * w as usize..(r + 1) * w as usize].copy_from_slice(&self.v[from..from + w as usize]);
        }
        out
    }

    /// Copies `src` into this one where they meet.
    pub fn blit(&mut self, src: &Plane) {
        let x0 = src.x0.max(self.x0);
        let x1 = (src.x0 + src.w).min(self.x0 + self.w);
        let y0 = src.y0.max(self.y0);
        let y1 = (src.y0 + src.h).min(self.y0 + self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let n = (x1 - x0) as usize;
        for y in y0..y1 {
            let d = (y - self.y0) as usize * self.w as usize + (x0 - self.x0) as usize;
            let s = (y - src.y0) as usize * src.w as usize + (x0 - src.x0) as usize;
            self.v[d..d + n].copy_from_slice(&src.v[s..s + n]);
        }
    }

    pub(crate) fn same_window(&self) -> Plane {
        Plane::zeros(self.x0, self.y0, self.w, self.h)
    }

    pub(crate) fn zip(&self, other: &Plane, f: impl Fn(f32, f32) -> f32 + Sync) -> Plane {
        let mut out = self.same_window();
        out.v.par_iter_mut().zip(self.v.par_iter().zip(&other.v)).for_each(|(o, (a, b))| *o = f(*a, *b));
        out
    }
}

/// The kernel sum of the level above `src` over the samples of `src` (missing samples add
/// nothing), at the samples of the level above that sit on a sample of `src`: first along rows,
/// then along columns, each sum in the order of the kernel.
pub(crate) fn reduce_sum(src: &Plane) -> Plane {
    let (x0, x1) = (src.x0.div_ceil(2), (src.x0 + src.w).div_ceil(2));
    let (y0, y1) = (src.y0.div_ceil(2), (src.y0 + src.h).div_ceil(2));
    reduce_sum_onto(src, x0, y0, x1 - x0, y1 - y0)
}

/// [`reduce_sum`] at the samples `[x0, x0 + w) × [y0, y0 + h)` of the level above.
pub(crate) fn reduce_sum_onto(src: &Plane, x0: u32, y0: u32, w: u32, h: u32) -> Plane {
    let (w, h) = (w as usize, h as usize);
    let sw = src.w as usize;
    let mut hor = vec![0f32; src.h as usize * w];
    if w > 0 {
        hor.par_chunks_mut(w).enumerate().for_each(|(r, row)| {
            let s = &src.v[r * sw..(r + 1) * sw];
            for (k, o) in row.iter_mut().enumerate() {
                let c = 2 * (i64::from(x0) + k as i64) - i64::from(src.x0);
                let mut acc = 0f32;
                for (m, kw) in KERNEL.iter().enumerate() {
                    let i = c + m as i64 - 2;
                    if i >= 0 && (i as usize) < sw {
                        acc += kw * s[i as usize];
                    }
                }
                *o = acc;
            }
        });
    }
    let mut out = Plane::zeros(x0, y0, w as u32, h as u32);
    if w > 0 {
        out.v.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            let c = 2 * (i64::from(y0) + j as i64) - i64::from(src.y0);
            for (m, kw) in KERNEL.iter().enumerate() {
                let r = c + m as i64 - 2;
                if r >= 0 && (r as u32) < src.h {
                    let line = &hor[r as usize * w..(r as usize + 1) * w];
                    for (o, v) in row.iter_mut().zip(line) {
                        *o += kw * v;
                    }
                }
            }
        });
    }
    out
}

/// The taps of the expansion at fine index `x`: the coarse indices and their weights (the kernel
/// scaled by two; the normalisation by the weights makes the scale irrelevant).
pub(crate) fn expand_taps(x: i64) -> ([i64; 3], [f32; 3], usize) {
    if x % 2 == 0 {
        let i = x / 2;
        ([i - 1, i, i + 1], [1.0, 6.0, 1.0], 3)
    } else {
        let i = (x - 1) / 2;
        ([i, i + 1, 0], [4.0, 4.0, 0.0], 2)
    }
}

/// The kernel sum of `src` (a coarse level) at the fine samples of the window
/// `[x0, x0 + w) × [y0, y0 + h)` of the level below it (missing samples add nothing).
pub(crate) fn expand_sum(src: &Plane, x0: u32, y0: u32, w: u32, h: u32) -> Plane {
    let (w, sw) = (w as usize, src.w as usize);
    let mut hor = vec![0f32; src.h as usize * w];
    if w > 0 {
        hor.par_chunks_mut(w).enumerate().for_each(|(r, row)| {
            let s = &src.v[r * sw..(r + 1) * sw];
            for (k, o) in row.iter_mut().enumerate() {
                let (idx, taps, n) = expand_taps(i64::from(x0) + k as i64);
                let mut acc = 0f32;
                for t in 0..n {
                    let i = idx[t] - i64::from(src.x0);
                    if i >= 0 && (i as usize) < sw {
                        acc += taps[t] * s[i as usize];
                    }
                }
                *o = acc;
            }
        });
    }
    let mut out = Plane::zeros(x0, y0, w as u32, h);
    if w > 0 {
        out.v.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            let (idx, taps, n) = expand_taps(i64::from(y0) + j as i64);
            for t in 0..n {
                let r = idx[t] - i64::from(src.y0);
                if r >= 0 && (r as u32) < src.h {
                    let line = &hor[r as usize * w..(r as usize + 1) * w];
                    for (o, v) in row.iter_mut().zip(line) {
                        *o += taps[t] * v;
                    }
                }
            }
        });
    }
    out
}
