//! The excluded samples of a masked detection (plans/fv/sparse.md §5.2 row "Masks"): a taint map
//! carried through exactly the operations that make the scale space, so the support tests of the
//! detector use the mask grown by the cumulative support of every filter that made a level (the
//! pre-filter of a reduced detection size included), not only by the radius of the last filter.
//!
//! The image itself is never changed: excluded pixels keep their values and are never filled
//! with a constant, so a mask edge makes no artificial edge. A sample is tainted when its value
//! can depend on an excluded pixel; a value that is not tainted is the same whatever the excluded
//! pixels hold, bit for bit, because every filter sums its taps in a fixed order.
//!
//! | Operation of the image | Rule of the taint |
//! | --- | --- |
//! | Mean of each 2 × 2 block (a reduced detection size) | a reduced pixel is tainted when any of its four sources is: the rule of `ValidMask::halve`; an odd last row or column is dropped, as the image's |
//! | Double size, linear interpolation | an interpolated sample is tainted when any sample it interpolates is |
//! | Separable Gaussian blur, radius ⌈k σ⌉, replicated borders | dilation by the square of that radius, clamped to the grid (the replicated border reads only clamped samples) |
//! | Every second sample to the next octave | every second sample |
//!
//! The dilation runs in O(w h) whatever the radius: a running count of tainted samples over the
//! rows of the window, then a prefix count along each row. Nothing of this runs without a mask.

/// The tainted samples of one grid, rows from the top: `true` can depend on an excluded pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Taint {
    pub(crate) w: usize,
    pub(crate) h: usize,
    bits: Vec<bool>,
}

impl Taint {
    /// The taint of a `w` × `h` grid from its excluded pixels (`excluded(x, y)`).
    pub(crate) fn from_fn(w: usize, h: usize, excluded: impl Fn(usize, usize) -> bool) -> Self {
        let mut bits = Vec::with_capacity(w * h);
        for y in 0..h {
            bits.extend((0..w).map(|x| excluded(x, y)));
        }
        Self { w, h, bits }
    }

    /// Whether sample (x, y) is tainted; a sample outside the grid is.
    #[inline]
    pub(crate) fn at(&self, x: usize, y: usize) -> bool {
        x >= self.w || y >= self.h || self.bits[y * self.w + x]
    }

    /// The taint of the 2 × 2 mean reduction: (w ÷ 2) × (h ÷ 2), tainted when any source is.
    pub(crate) fn halve(&self) -> Self {
        let (nw, nh) = (self.w / 2, self.h / 2);
        Self::from_fn(nw, nh, |x, y| {
            self.at(2 * x, 2 * y)
                || self.at(2 * x + 1, 2 * y)
                || self.at(2 * x, 2 * y + 1)
                || self.at(2 * x + 1, 2 * y + 1)
        })
    }

    /// The taint of the doubled image ((2w − 1) × (2h − 1), sample 2i is pixel i): a sample at
    /// an odd index interpolates the two pixels beside it, so it is tainted when either is.
    pub(crate) fn double(&self) -> Self {
        let (nw, nh) = ((2 * self.w).saturating_sub(1), (2 * self.h).saturating_sub(1));
        Self::from_fn(nw, nh, |x, y| {
            let (x0, x1, y0, y1) = (x / 2, x.div_ceil(2), y / 2, y.div_ceil(2));
            self.at(x0, y0) || self.at(x1, y0) || self.at(x0, y1) || self.at(x1, y1)
        })
    }

    /// Every second sample, as the next octave ((w + 1) ÷ 2) × ((h + 1) ÷ 2).
    pub(crate) fn downsample(&self) -> Self {
        let (nw, nh) = (self.w.div_ceil(2), self.h.div_ceil(2));
        Self::from_fn(nw, nh, |x, y| self.bits[2 * y * self.w + 2 * x])
    }

    /// The taint after a separable filter of radius `r` with replicated borders: a sample is
    /// tainted when any sample of the square [x − r, x + r] × [y − r, y + r], clamped to the grid,
    /// is.
    pub(crate) fn dilate(&self, r: usize) -> Self {
        let (w, h) = (self.w, self.h);
        if r == 0 || w == 0 || h == 0 {
            return self.clone();
        }
        // Rows: a running count per column of the tainted samples of rows y − r ..= y + r.
        let mut rows = vec![false; w * h];
        let mut counts = vec![0u32; w];
        let add = |counts: &mut [u32], y: usize, sign: bool| {
            for (c, b) in counts.iter_mut().zip(&self.bits[y * w..(y + 1) * w]) {
                if *b {
                    if sign { *c += 1 } else { *c -= 1 }
                }
            }
        };
        for y in 0..(r + 1).min(h) {
            add(&mut counts, y, true);
        }
        for y in 0..h {
            for (o, c) in rows[y * w..(y + 1) * w].iter_mut().zip(&counts) {
                *o = *c > 0;
            }
            if y + r + 1 < h {
                add(&mut counts, y + r + 1, true);
            }
            if y >= r {
                add(&mut counts, y - r, false);
            }
        }
        // Columns: a prefix count along each row.
        let mut bits = vec![false; w * h];
        let mut prefix = vec![0u32; w + 1];
        for y in 0..h {
            let row = &rows[y * w..(y + 1) * w];
            for x in 0..w {
                prefix[x + 1] = prefix[x] + u32::from(row[x]);
            }
            for (x, o) in bits[y * w..(y + 1) * w].iter_mut().enumerate() {
                *o = prefix[(x + r + 1).min(w)] > prefix[x.saturating_sub(r)];
            }
        }
        Self { w, h, bits }
    }
}

/// The taint of the Gaussian levels of one octave, `levels[i]` that of the detector's level i.
#[derive(Debug)]
pub(crate) struct OctaveTaint {
    pub(crate) levels: Vec<Taint>,
}

impl OctaveTaint {
    /// Whether the difference-of-Gaussians sample (i, x, y), level i + 1 minus level i, is
    /// tainted.
    #[inline]
    pub(crate) fn dog(&self, i: usize, x: usize, y: usize) -> bool {
        self.levels[i].at(x, y) || self.levels[i + 1].at(x, y)
    }

    /// Whether a sample of the 3 × 3 × 3 extremum test around (i, x, y) is tainted.
    pub(crate) fn cube(&self, i: usize, x: usize, y: usize) -> bool {
        (0..3).any(|di| (0..3).any(|dy| (0..3).any(|dx| self.dog(i + di - 1, x + dx - 1, y + dy - 1))))
    }

    /// Whether a sample that one quadratic refinement step at (i, x, y) reads is tainted: the
    /// centre, its 6 face and 12 edge neighbours in (scale, x, y); never the 8 corners.
    pub(crate) fn step(&self, i: usize, x: usize, y: usize) -> bool {
        (0..3).any(|di| {
            (0..3).any(|dy| {
                (0..3).any(|dx| {
                    let corner = di != 1 && dy != 1 && dx != 1;
                    !corner && self.dog(i + di - 1, x + dx - 1, y + dy - 1)
                })
            })
        })
    }

    /// Whether the gradient of level `level` at (x, y) is invalid: a sample of its stencil, the
    /// four ±1 neighbours, is tainted.
    #[inline]
    pub(crate) fn gradient(&self, level: usize, x: usize, y: usize) -> bool {
        let t = &self.levels[level];
        t.at(x + 1, y) || t.at(x - 1, y) || t.at(x, y + 1) || t.at(x, y - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The O(w h) dilation equals the square of radius r clamped to the grid, at the borders
    /// and for a radius past the grid: a wrong window end would let a key point's support reach
    /// an excluded pixel unseen.
    #[test]
    fn dilation_is_the_clamped_square() {
        let (w, h) = (23, 17);
        let seeds = [(0, 0), (22, 5), (11, 16), (7, 8)];
        let t = Taint::from_fn(w, h, |x, y| seeds.contains(&(x, y)));
        for r in [1, 2, 5, 30] {
            let d = t.dilate(r);
            for y in 0..h {
                for x in 0..w {
                    let near = seeds.iter().any(|&(sx, sy)| x.abs_diff(sx) <= r && y.abs_diff(sy) <= r);
                    assert_eq!(d.at(x, y), near, "r {r} at ({x}, {y})");
                }
            }
        }
    }
}
