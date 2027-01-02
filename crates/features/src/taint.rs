//! The excluded samples of a masked detection (plans/fv/sparse.md §5.2 row "Masks"). A mask edge
//! is treated as the image's own border is: the filters read the nearest valid sample in place of
//! an excluded one (at a border they replicate it), and a key point keeps a margin from it.
//!
//! So nothing of an excluded pixel reaches a result: every value is made of valid samples, bit
//! for bit the same whatever the excluded pixels hold. A mask edge makes no artificial edge: a
//! flat area stays exactly flat across it. And only the key points within the margin are lost
//! beside a mask or an image circle. (Dropping every key point that the whole radius of any
//! filter reached lost 12 px at the finest scale, 9° of a fisheye's field: pxc-0ky2.)
//!
//! | Step | Rule |
//! | --- | --- |
//! | Mean of each 2 × 2 block (a reduced detection size) | a reduced pixel is excluded when any of its four sources is: the rule of `ValidMask::halve`; an odd last row or column is dropped, as the image's |
//! | Double size, linear interpolation | an interpolated sample is excluded when any sample it interpolates is |
//! | The start image, before its first blur | an excluded sample takes the value of its nearest valid sample ([`Taint::fill`]); the levels are then the plain detector's |
//! | Every second sample to the next octave | excluded when any sample of its 2 × 2 block is, so a thin excluded line stays one |
//! | The margin of scale i ([`OctaveTaint::near`]) | no excluded sample in the square of radius ⌈m σ_i⌉ + 1 around the sample point, m = `Settings::mask_margin_sigmas` |
//! | A gradient ([`OctaveTaint::gradient`]) | invalid when a sample of its stencil is excluded |
//!
//! Nothing of this runs without a mask.

/// No valid sample is known for an excluded one.
const NONE: u32 = u32::MAX;

/// The excluded samples of one grid, rows from the top.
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

    /// Whether sample (x, y) is excluded; a sample outside the grid is.
    #[inline]
    pub(crate) fn at(&self, x: usize, y: usize) -> bool {
        x >= self.w || y >= self.h || self.bits[y * self.w + x]
    }

    /// The taint of the 2 × 2 mean reduction: (w ÷ 2) × (h ÷ 2), excluded when any source is.
    pub(crate) fn halve(&self) -> Self {
        Self::from_fn(self.w / 2, self.h / 2, |x, y| self.block(x, y))
    }

    /// The taint of the doubled image ((2w − 1) × (2h − 1), sample 2i is pixel i): a sample at
    /// an odd index interpolates the two pixels beside it, so it is excluded when either is.
    pub(crate) fn double(&self) -> Self {
        let (nw, nh) = ((2 * self.w).saturating_sub(1), (2 * self.h).saturating_sub(1));
        Self::from_fn(nw, nh, |x, y| {
            let (x0, x1, y0, y1) = (x / 2, x.div_ceil(2), y / 2, y.div_ceil(2));
            self.at(x0, y0) || self.at(x1, y0) || self.at(x0, y1) || self.at(x1, y1)
        })
    }

    /// The next octave, ((w + 1) ÷ 2) × ((h + 1) ÷ 2): excluded when any sample of the 2 × 2
    /// block is that lies in the grid.
    pub(crate) fn downsample(&self) -> Self {
        Self::from_fn(self.w.div_ceil(2), self.h.div_ceil(2), |x, y| self.block(x, y))
    }

    /// Whether an excluded sample lies in the 2 × 2 block (x, y), clamped to the grid.
    fn block(&self, x: usize, y: usize) -> bool {
        let (x0, y0) = (2 * x, 2 * y);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        self.at(x0, y0) || self.at(x1, y0) || self.at(x0, y1) || self.at(x1, y1)
    }

    /// Gives every excluded sample of `image` the value of its nearest valid sample (0 when the
    /// grid has none).
    pub(crate) fn fill(&self, image: &mut [f32]) {
        let nearest = self.nearest();
        for (i, from) in nearest.iter().enumerate() {
            if self.bits[i] {
                image[i] = if *from == NONE { 0.0 } else { image[*from as usize] };
            }
        }
    }

    /// The index of the nearest valid sample of every sample (its own when it is valid) by jump
    /// flooding (Rong and Tan 2006): steps of falling powers of two, each excluded sample taking
    /// the nearest of the valid samples known to the 3 × 3 samples a step away. Integers only, a
    /// tie going to the one seen first, so the GPU kernel gives the same indices.
    fn nearest(&self) -> Vec<u32> {
        let (w, h) = (self.w, self.h);
        let excluded: Vec<usize> = (0..w * h).filter(|&i| self.bits[i]).collect();
        let mut known: Vec<u32> = (0..w * h).map(|i| if self.bits[i] { NONE } else { i as u32 }).collect();
        let mut next = known.clone();
        for step in flood_steps(w, h) {
            for &i in &excluded {
                let (x, y) = (i % w, i / w);
                let mut best = NONE;
                let mut least = u64::MAX;
                for sy in [y.checked_sub(step), Some(y), Some(y + step)].into_iter().flatten() {
                    for sx in [x.checked_sub(step), Some(x), Some(x + step)].into_iter().flatten() {
                        if sx >= w || sy >= h || known[sy * w + sx] == NONE {
                            continue;
                        }
                        let from = known[sy * w + sx];
                        let (fx, fy) = (from as usize % w, from as usize / w);
                        let (dx, dy) = (fx.abs_diff(x) as u64, fy.abs_diff(y) as u64);
                        if dx * dx + dy * dy < least {
                            (best, least) = (from, dx * dx + dy * dy);
                        }
                    }
                }
                next[i] = best;
            }
            std::mem::swap(&mut known, &mut next);
        }
        known
    }

    /// Every sample with an excluded one in the square [x − r, x + r] × [y − r, y + r], clamped
    /// to the grid. O(w h) whatever the radius: a running count of excluded samples over the rows
    /// of the window, then a prefix count along each row.
    pub(crate) fn dilate(&self, r: usize) -> Self {
        let (w, h) = (self.w, self.h);
        if r == 0 || w == 0 || h == 0 {
            return self.clone();
        }
        // Rows: a running count per column of the excluded samples of rows y − r ..= y + r.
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

/// The steps of the jump flooding of a `w` × `h` grid: the powers of two below its longer side,
/// falling to 1.
pub(crate) fn flood_steps(w: usize, h: usize) -> impl Iterator<Item = usize> {
    let bits = w.max(h).next_power_of_two().trailing_zeros();
    (0..bits).rev().map(|b| 1 << b)
}

/// The margin radius in samples at scale σ: `margin` × σ and one sample more, whole samples.
pub(crate) fn margin_radius(margin: f32, sigma: f32) -> usize {
    (margin * sigma).ceil() as usize + 1
}

/// The taint of one octave: its excluded samples, and `margins[i − 1]` the samples within the
/// margin of scale i of one.
#[derive(Debug)]
pub(crate) struct OctaveTaint {
    pub(crate) excluded: Taint,
    pub(crate) margins: Vec<Taint>,
}

impl OctaveTaint {
    /// Whether the sample point (i, x, y) of the scales 1.. is within the margin of an excluded
    /// sample. The samples of its extremum test and of a refinement step are beside it, so past
    /// the margin they are all valid.
    #[inline]
    pub(crate) fn near(&self, i: usize, x: usize, y: usize) -> bool {
        self.margins[i - 1].at(x, y)
    }

    /// Whether the gradient at (x, y) is invalid on every level: a sample of its stencil, the
    /// four ±1 neighbours, is excluded.
    #[inline]
    pub(crate) fn gradient(&self, x: usize, y: usize) -> bool {
        let t = &self.excluded;
        t.at(x + 1, y) || t.at(x - 1, y) || t.at(x, y + 1) || t.at(x, y - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The O(w h) dilation equals the square of radius r clamped to the grid, at the borders
    /// and for a radius past the grid: a wrong window end would let a key point stand inside the
    /// margin unseen.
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

    /// Every excluded sample gets the value of a valid one that is the nearest or, where the jump
    /// flooding misses it, less than a sample further; also when a single valid sample in a
    /// corner has to reach the whole grid. A value left from an excluded pixel would be background
    /// in the model.
    #[test]
    fn excluded_samples_take_the_nearest_valid_value() {
        let (w, h) = (37, 29);
        let circle = Taint::from_fn(w, h, |x, y| (x as f32 - 20.0).hypot(y as f32 - 13.0) > 11.0);
        let corner = Taint::from_fn(w, h, |x, y| (x, y) != (36, 0));
        for t in [circle, corner] {
            // A valid sample holds its index, an excluded one a value of no sample.
            let mut image: Vec<f32> =
                (0..w * h).map(|i| if t.at(i % w, i / w) { -1.0 } else { i as f32 }).collect();
            t.fill(&mut image);
            for (i, v) in image.iter().enumerate() {
                let far = |j: usize| ((i % w) as f32 - (j % w) as f32).hypot((i / w) as f32 - (j / w) as f32);
                let least = (0..w * h).filter(|&j| !t.at(j % w, j / w)).map(far).fold(f32::MAX, f32::min);
                assert!(*v >= 0.0 && far(*v as usize) < least + 1.0, "sample {i}: {v}");
            }
        }
    }
}
