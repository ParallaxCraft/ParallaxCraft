//! The pyramid of one image on the cells it holds (pxc-7z5e). An image's sources and its colours
//! past its validity lie along its seams and in patches: on `gopro-415` the boxes about them added
//! up to 40 megapixels for a block whose sources and colours past validity are 6, and the
//! pyramid's time and memory traffic went to zeros. So a level of an image is a set of cells of
//! [`SIDE`]² samples of the common lattice, only those with a validity weight above zero in them;
//! every sample outside them is zero. The sums are those of [`crate::pyramid`]: the same kernels,
//! first along rows, then along columns, each in the order of its taps, where a missing sample adds
//! nothing and a zero sample adds zero: the same bits.

use pulp::{Simd, WithSimd};

use crate::pyramid::{KERNEL, Plane};

use super::{FINE_LEVELS, MIXED_LEVEL, Mixed, colour_part, fade, spread_part};

/// The side of a cell, samples of its level: a vector register of `f32`, for which [`reduce`] is
/// written. It does not change a value.
pub(super) const SIDE: usize = 8;

/// The log2 of [`SIDE`].
pub(super) const SHIFT: u32 = SIDE.trailing_zeros();

/// The samples of a cell, rows top to bottom.
pub(super) const AREA: usize = SIDE * SIDE;

/// One plane of a cell.
pub(super) type Cell = [f32; AREA];

/// The planes of a level: the weighted difference to the mosaic (3), its validity weight, the seam
/// weight, and, on the levels that read them, the weighted colour (3) and its weight.
pub(super) const DIFF: usize = 0;
pub(super) const VALID: usize = 3;
pub(super) const SEAM: usize = 4;
pub(super) const COLOUR: usize = 5;
pub(super) const OWN: usize = 8;

/// The planes of a level with the colour, and without.
pub(super) const WITH_COLOUR: usize = 9;
pub(super) const WITHOUT_COLOUR: usize = 5;

/// No cell at this place of the index.
const NONE: u32 = u32::MAX;
/// A cell that was made and holds nothing.
const EMPTY: u32 = u32::MAX - 1;

/// One level of an image's pyramid: its cells with their planes, and their place on the grid of the
/// cells that meet the level's window.
#[derive(Default)]
pub(super) struct Level {
    /// The grid's first cell and its size.
    origin: (u32, u32),
    size: (usize, usize),
    /// Per grid cell its place among the level's cells ([`NONE`], [`EMPTY`]).
    index: Vec<u32>,
    /// The places of `index` in use, to clear it.
    touched: Vec<usize>,
    /// The cells, global cell coordinates.
    pub at: Vec<(u32, u32)>,
    pub planes: usize,
    /// The cells' planes, `planes` a cell.
    data: Vec<Cell>,
}

impl Level {
    /// An empty level over the samples of the window of `like`, with `planes` planes a cell.
    pub fn over(like: &Plane, planes: usize) -> Level {
        let side = SIDE as u32;
        let (x0, y0) = (like.x0 / side, like.y0 / side);
        let (x1, y1) = ((like.x0 + like.w).div_ceil(side), (like.y0 + like.h).div_ceil(side));
        let size = ((x1 - x0) as usize, (y1 - y0) as usize);
        Level { origin: (x0, y0), size, index: vec![NONE; size.0 * size.1], planes, ..Level::default() }
    }

    /// Takes every cell out (the memory stays for the next image).
    pub fn clear(&mut self) {
        for i in self.touched.drain(..) {
            self.index[i] = NONE;
        }
        self.at.clear();
        self.data.clear();
    }

    /// The place on the grid of the global cell (cx, cy), none outside it.
    fn slot(&self, cx: i64, cy: i64) -> Option<usize> {
        let x = usize::try_from(cx - i64::from(self.origin.0)).ok().filter(|&x| x < self.size.0)?;
        let y = usize::try_from(cy - i64::from(self.origin.1)).ok().filter(|&y| y < self.size.1)?;
        Some(y * self.size.0 + x)
    }

    /// The planes of the cell (cx, cy), which must be on the grid; made with zeros when new.
    pub fn cell_mut(&mut self, cx: u32, cy: u32) -> Option<&mut [Cell]> {
        let i = self.slot(i64::from(cx), i64::from(cy))?;
        if self.index[i] >= EMPTY {
            if self.index[i] == NONE {
                self.touched.push(i);
            }
            self.index[i] = self.at.len() as u32;
            self.at.push((cx, cy));
            self.data.resize(self.data.len() + self.planes, [0.0; AREA]);
        }
        let k = self.index[i] as usize * self.planes;
        Some(&mut self.data[k..k + self.planes])
    }

    /// Plane `p` of the cell in place `k`.
    fn plane(&self, k: usize, p: usize) -> &Cell {
        &self.data[k * self.planes + p]
    }

    /// The places of the `N × N` cells from the global cell (cx, cy).
    fn around<const N: usize>(&self, cx: i64, cy: i64) -> [[u32; N]; N] {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| self.slot(cx + c as i64, cy + r as i64).map_or(NONE, |i| self.index[i]))
        })
    }

    /// Takes out the last cell made, which holds nothing.
    fn drop_last(&mut self) {
        if let Some((cx, cy)) = self.at.pop() {
            self.data.truncate(self.at.len() * self.planes);
            if let Some(i) = self.slot(i64::from(cx), i64::from(cy)) {
                self.index[i] = EMPTY;
            }
        }
    }
}

/// Row `r` of `N` cells side by side (`cells`: their places in `level`; zeros where there is none),
/// plane `p`, into `row` (at least `N` cells wide).
#[inline(always)]
fn read_row(level: &Level, cells: &[u32], p: usize, r: usize, row: &mut [f32]) {
    for (&k, out) in cells.iter().zip(row.as_chunks_mut::<SIDE>().0) {
        *out = if k < EMPTY { level.plane(k as usize, p).as_chunks::<SIDE>().0[r] } else { [0.0; SIDE] };
    }
}

/// Level `to` from the level `from` below it: every plane of `to` summed by the kernel
/// ([`crate::pyramid::reduce_sum_onto`]) at every sample that the kernel of a cell of `from` meets,
/// of the `n` samples per side of the raster's level.
pub(super) fn reduce(from: &Level, to: &mut Level, n: (u32, u32)) {
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = pulp::x86::V3::try_new() {
        return simd.vectorize(
            #[inline(always)]
            || reduce_cells(Avx2(simd), from, to, n),
        );
    }
    reduce_cells(Plain, from, to, n);
}

/// Eight samples side by side.
type Lane = [f32; SIDE];

/// The operations of [`reduce`] on a [`Lane`]: written out, because from loops over the samples the
/// compiler made one sample at a time (pxc-7z5e). No multiply-add in one step: the same bits.
trait Lanes: Copy {
    fn mul(self, k: f32, v: Lane) -> Lane;
    fn add(self, a: Lane, b: Lane) -> Lane;
    /// The even samples, then the odd ones.
    fn apart(self, v: Lane) -> Lane;
}

/// One sample at a time.
#[derive(Clone, Copy)]
struct Plain;

impl Lanes for Plain {
    #[inline(always)]
    fn mul(self, k: f32, v: Lane) -> Lane {
        v.map(|v| k * v)
    }

    #[inline(always)]
    fn add(self, a: Lane, b: Lane) -> Lane {
        std::array::from_fn(|i| a[i] + b[i])
    }

    #[inline(always)]
    fn apart(self, v: Lane) -> Lane {
        std::array::from_fn(|i| if i < SIDE / 2 { v[2 * i] } else { v[2 * i + 1 - SIDE] })
    }
}

/// The eight at once.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx2(pulp::x86::V3);

#[cfg(target_arch = "x86_64")]
impl Lanes for Avx2 {
    #[inline(always)]
    fn mul(self, k: f32, v: Lane) -> Lane {
        pulp::cast(self.0.avx._mm256_mul_ps(self.0.avx._mm256_set1_ps(k), pulp::cast(v)))
    }

    #[inline(always)]
    fn add(self, a: Lane, b: Lane) -> Lane {
        pulp::cast(self.0.avx._mm256_add_ps(pulp::cast(a), pulp::cast(b)))
    }

    #[inline(always)]
    fn apart(self, v: Lane) -> Lane {
        let order = pulp::cast::<[i32; 8], std::arch::x86_64::__m256i>([0, 2, 4, 6, 1, 3, 5, 7]);
        pulp::cast(self.0.avx2._mm256_permutevar8x32_ps(pulp::cast(v), order))
    }
}

/// The eight samples of `v` from `at` on.
#[inline(always)]
fn lane(v: &[f32; 2 * SIDE], at: usize) -> Lane {
    let mut out = [0.0; SIDE];
    out.copy_from_slice(&v[at..at + SIDE]);
    out
}

/// [`reduce`].
#[inline(always)]
fn reduce_cells<L: Lanes>(l: L, from: &Level, to: &mut Level, n: (u32, u32)) {
    // Per cell of `from` a bit for each plane with a sample other than zero.
    let held: Vec<u32> = from
        .data
        .chunks_exact(from.planes)
        .map(|cell| {
            let held = |plane: &Cell| plane.iter().fold(false, |any, &v| any | (v != 0.0));
            cell.iter().enumerate().fold(0, |bits, (p, plane)| bits | u32::from(held(plane)) << p)
        })
        .collect();
    for &(cx, cy) in &from.at {
        // The samples 2k − 2 ..= 2k + 2 of the cell's samples a ..= b: k from a / 2 − 1 to
        // (b + 2) / 2, in two cells along each axis at most.
        let meets = |c: u32| {
            let (a, b) = (i64::from(c) * SIDE as i64, i64::from(c + 1) * SIDE as i64 - 1);
            (((a - 1).div_euclid(2)).max(0) >> SHIFT, ((b + 2) / 2) >> SHIFT)
        };
        let ((x0, x1), (y0, y1)) = (meets(cx), meets(cy));
        for ty in y0..=y1 {
            for tx in x0..=x1 {
                if to.slot(tx, ty).is_some_and(|i| to.index[i] == NONE) {
                    reduce_cell(l, from, &held, to, (tx as u32, ty as u32), n);
                }
            }
        }
    }
}

/// The rows, and the columns, of the level below that a cell's sums read.
const REDUCED: usize = 2 * SIDE + 3;

/// One cell of [`reduce`].
#[inline(always)]
fn reduce_cell<L: Lanes>(
    l: L,
    from: &Level,
    held: &[u32],
    to: &mut Level,
    (cx, cy): (u32, u32),
    n: (u32, u32),
) {
    // The cells of the level below from the one that holds the cell's first sample less two.
    let cells: [[u32; 4]; 4] = from.around(2 * i64::from(cx) - 1, 2 * i64::from(cy) - 1);
    let planes = to.planes;
    let (w, h) = (
        (n.0.saturating_sub(cx * SIDE as u32) as usize).min(SIDE),
        (n.1.saturating_sub(cy * SIDE as u32) as usize).min(SIDE),
    );
    let Some(out) = to.cell_mut(cx, cy) else { return };
    for (p, out) in out.iter_mut().enumerate().take(planes) {
        // The cells where the plane is not all zeros: the difference is zero where the image is the
        // selected one, the seam weight in the colours past validity. Zeros give the sum zero.
        let cells = cells.map(|line| {
            line.map(|k| {
                let held = k < EMPTY && held[k as usize] >> p & 1 == 1;
                held.then(|| from.plane(k as usize, p).as_chunks::<SIDE>().0)
            })
        });
        let lines = cells.each_ref().map(|line| line.iter().any(Option::is_some));
        if !lines.contains(&true) {
            continue;
        }
        let mut hor = [[0.0f32; SIDE]; REDUCED];
        for (r, hor) in hor.iter_mut().enumerate() {
            let at = SIDE - 2 + r;
            if !lines[at / SIDE] {
                continue;
            }
            // The row's even and odd samples apart; the taps of sample k are its samples
            // SIDE − 2 + 2k on, from even[FIRST + k] on.
            let (mut even, mut odd) = ([0.0f32; 2 * SIDE], [0.0f32; 2 * SIDE]);
            for (c, cell) in cells[at / SIDE].iter().enumerate() {
                if let Some(cell) = cell {
                    let apart = l.apart(cell[at % SIDE]);
                    let to = c * SIDE / 2..(c + 1) * SIDE / 2;
                    even[to.clone()].copy_from_slice(&apart[..SIDE / 2]);
                    odd[to].copy_from_slice(&apart[SIDE / 2..]);
                }
            }
            const FIRST: usize = (SIDE - 2) / 2;
            let mut sum = l.mul(KERNEL[0], lane(&even, FIRST));
            sum = l.add(sum, l.mul(KERNEL[1], lane(&odd, FIRST)));
            sum = l.add(sum, l.mul(KERNEL[2], lane(&even, FIRST + 1)));
            sum = l.add(sum, l.mul(KERNEL[3], lane(&odd, FIRST + 1)));
            *hor = l.add(sum, l.mul(KERNEL[4], lane(&even, FIRST + 2)));
        }
        for (j, out) in out.as_chunks_mut::<SIDE>().0.iter_mut().enumerate() {
            let mut sum = l.mul(KERNEL[0], hor[2 * j]);
            for m in 1..KERNEL.len() {
                sum = l.add(sum, l.mul(KERNEL[m], hor[2 * j + m]));
            }
            *out = sum;
        }
        // No samples past the raster's level.
        if w < SIDE || h < SIDE {
            for (i, v) in out.iter_mut().enumerate() {
                if i % SIDE >= w || i / SIDE >= h {
                    *v = 0.0;
                }
            }
        }
    }
    // Every other plane is zero where the validity is.
    if out[VALID].iter().all(|&v| v == 0.0) {
        to.drop_last();
    }
}

/// The samples of the level above along an axis that the expansion onto a cell reads.
const EXPANDED: usize = SIDE / 2 + 2;

/// The kernel sum ([`crate::pyramid::expand_sum`]) of plane `p` of the level `up` at the samples of
/// the cell (cx, cy) of the level below it.
#[inline(always)]
fn expand_cell(up: &Level, cells: &[[u32; 2]; 2], (cx, cy): (u32, u32), p: usize) -> Cell {
    // The first sample read is SIDE · c / 2 − 1: in the first of two cells along each axis.
    let first = |c: u32| if c.is_multiple_of(2) { SIDE - 1 } else { SIDE / 2 - 1 };
    let (fx, fy) = (first(cx), first(cy));
    let mut hor = [[0.0f32; SIDE]; EXPANDED];
    for (r, hor) in hor.iter_mut().enumerate() {
        let at = fy + r;
        let mut row = [0.0f32; 2 * SIDE];
        read_row(up, &cells[at / SIDE], p, at % SIDE, &mut row);
        let v: [f32; EXPANDED] = std::array::from_fn(|i| row[fx + i]);
        for i in 0..SIDE / 2 {
            hor[2 * i] = 1.0 * v[i] + 6.0 * v[i + 1] + 1.0 * v[i + 2];
            hor[2 * i + 1] = 4.0 * v[i + 1] + 4.0 * v[i + 2];
        }
    }
    let mut out = [0.0f32; AREA];
    for i in 0..SIDE / 2 {
        for c in 0..SIDE {
            out[2 * i * SIDE + c] = 1.0 * hor[i][c] + 6.0 * hor[i + 1][c] + 1.0 * hor[i + 2][c];
            out[(2 * i + 1) * SIDE + c] = 4.0 * hor[i + 1][c] + 4.0 * hor[i + 2][c];
        }
    }
    out
}

/// A level and the cells of it that the expansion onto a cell reads ([`above`]).
type Above<'a> = (&'a Level, [[u32; 2]; 2]);

/// [`expand_cell`] of the level above, none at the top.
#[inline(always)]
fn expand(up: &Option<Above<'_>>, cell: (u32, u32), p: usize) -> Option<Cell> {
    up.as_ref().map(
        #[inline(always)]
        |(up, cells)| expand_cell(up, cells, cell, p),
    )
}

/// The cells of the level above that the expansion onto the cell (cx, cy) reads.
fn above(up: &Level, (cx, cy): (u32, u32)) -> [[u32; 2]; 2] {
    let first = |c: u32| (i64::from(c) * SIDE as i64 / 2 - 1).div_euclid(SIDE as i64);
    up.around(first(cx), first(cy))
}

/// A cell of a dense plane, zeros where the plane has no sample.
#[inline(always)]
fn read(p: &Plane, (cx, cy): (u32, u32)) -> Cell {
    let mut out = [0.0f32; AREA];
    visit(p, (cx, cy), |r, c, at, n| {
        out[r * SIDE + c..r * SIDE + c + n].copy_from_slice(&p.v[at..at + n]);
    });
    out
}

/// Adds a cell to a dense plane, where the plane has its samples.
#[inline(always)]
fn add(p: &mut Plane, cell: (u32, u32), v: &Cell) {
    let window = Plane { v: Vec::new(), ..*p };
    visit(&window, cell, |r, c, at, n| {
        for (o, v) in p.v[at..at + n].iter_mut().zip(&v[r * SIDE + c..r * SIDE + c + n]) {
            *o += v;
        }
    });
}

/// Calls `f(row, column, place, samples)` for each row of the cell that meets the window of `p`: the
/// row's first sample in the cell, its place in the plane, and the samples from there.
#[inline(always)]
fn visit(p: &Plane, (cx, cy): (u32, u32), mut f: impl FnMut(usize, usize, usize, usize)) {
    let side = SIDE as u32;
    let (x0, x1) = ((cx * side).max(p.x0), ((cx + 1) * side).min(p.x0 + p.w));
    let (y0, y1) = ((cy * side).max(p.y0), ((cy + 1) * side).min(p.y0 + p.h));
    if x0 >= x1 {
        return;
    }
    for y in y0..y1 {
        let at = (y - p.y0) as usize * p.w as usize + (x0 - p.x0) as usize;
        f((y - cy * side) as usize, (x0 - cx * side) as usize, at, (x1 - x0) as usize);
    }
}

/// The seam weights of a mixed level, spread by the kernel where the image's own colours hold it
/// ([`super::SPREAD_LOW`]); `observed`: the level's observed pixels, `scratch`: for the cells' new
/// weights.
pub(super) fn spread_seam(
    arch: pulp::Arch,
    level: &mut Level,
    observed: &Plane,
    scratch: &mut Vec<(usize, Cell)>,
) {
    if level.planes <= OWN {
        return;
    }
    scratch.clear();
    arch.dispatch(Spread { level, observed, out: scratch });
    for &(k, seam) in scratch.iter() {
        let p = k * level.planes + SEAM;
        level.data[p] = seam;
    }
}

/// The new seam weights of the cells of [`spread_seam`] that change, by their places. A
/// [`WithSimd`] value, not a closure: `Arch::dispatch` does not inline a closure's body into the
/// function that the vector instructions are enabled for, and it compiles without them.
struct Spread<'a> {
    level: &'a Level,
    observed: &'a Plane,
    out: &'a mut Vec<(usize, Cell)>,
}

impl WithSimd for Spread<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        for (k, &cell) in self.level.at.iter().enumerate() {
            if let Some(seam) = spread_cell(self.level, k, cell, self.observed) {
                self.out.push((k, seam));
            }
        }
    }
}

/// One cell of [`spread_seam`]: none where nothing is spread.
#[inline(always)]
fn spread_cell(level: &Level, k: usize, (cx, cy): (u32, u32), observed: &Plane) -> Option<Cell> {
    let own = level.plane(k, OWN);
    let seen = read(observed, (cx, cy));
    let part: Cell = std::array::from_fn(|i| {
        let share = (own[i] / seen[i]).min(1.0);
        if seen[i] > 0.0 { spread_part(share) } else { 0.0 }
    });
    if part.iter().all(|&p| p <= 0.0) {
        return None;
    }
    let cells: [[u32; 3]; 3] = level.around(i64::from(cx) - 1, i64::from(cy) - 1);
    let mut rows = [[0.0f32; SIDE]; SIDE + 4];
    for (r, out) in rows.iter_mut().enumerate() {
        let at = SIDE - 2 + r;
        let mut row = [0.0f32; 3 * SIDE];
        read_row(level, &cells[at / SIDE], SEAM, at % SIDE, &mut row);
        for (m, k) in KERNEL.iter().enumerate() {
            for (c, o) in out.iter_mut().enumerate() {
                *o += k * row[SIDE - 2 + m + c];
            }
        }
    }
    let mut out = *level.plane(k, SEAM);
    for r in 0..SIDE {
        let mut sum = [0.0f32; SIDE];
        for (m, k) in KERNEL.iter().enumerate() {
            for (s, v) in sum.iter_mut().zip(&rows[r + m]) {
                *s += k * v;
            }
        }
        for c in 0..SIDE {
            let (o, p) = (out[r * SIDE + c], part[r * SIDE + c]);
            out[r * SIDE + c] = if p > 0.0 { o + p * (sum[c] - o) } else { o };
        }
    }
    Some(out)
}

/// Adds the mixed bands and the mixing weights of an image's `levels` to `mix`: the bands of its
/// colour up to the [`FINE_LEVELS`], of its difference to the mosaic above them, and on each mixed
/// level for which `mosaic` (from the [`MIXED_LEVEL`] up) gives the mosaic's band, the colour's band
/// as far as its [`colour_part`] (the rest the difference's; the mosaic's band at each level above
/// the fine ones is added later, for all images at once). The mixing weight of a sample is the
/// image's seam weight there, faded by the share of the kernel's observed pixels that the image's
/// validity holds ([`fade`]).
pub(super) fn add_image(
    arch: pulp::Arch,
    levels: &[Level],
    mix: &mut [Mixed],
    mosaic: &[Option<[Plane; 3]>],
) {
    for (l, m) in mix.iter_mut().enumerate() {
        let mosaic = (l as u32).checked_sub(MIXED_LEVEL).and_then(|i| mosaic.get(i as usize)?.as_ref());
        let fine = l as u32 <= FINE_LEVELS;
        arch.dispatch(Add { level: &levels[l], up: levels.get(l + 1), fine, m, mosaic });
    }
}

/// One level of [`add_image`].
struct Add<'a> {
    level: &'a Level,
    up: Option<&'a Level>,
    fine: bool,
    m: &'a mut Mixed,
    mosaic: Option<&'a [Plane; 3]>,
}

impl WithSimd for Add<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        for k in 0..self.level.at.len() {
            if self.level.plane(k, SEAM).iter().any(|&t| t > 0.0) {
                add_cell(self.level, self.up, k, self.fine, self.m, self.mosaic);
            }
        }
    }
}

/// One cell of [`add_image`]: the cell in place `k` of `level`, with the level above it (none at the
/// top). Where the seam weight is above zero so are the weights it divides by: the seam weight is at
/// most the colour weight (1 where the image is a source), and so at most the validity, by the same
/// sums, and so their expansions are above zero too.
#[inline(always)]
fn add_cell(
    level: &Level,
    up: Option<&Level>,
    k: usize,
    fine: bool,
    m: &mut Mixed,
    mosaic: Option<&[Plane; 3]>,
) {
    let cell = level.at[k];
    let up = up.map(|up| (up, above(up, cell)));
    let (values, weight) = if fine { (COLOUR, OWN) } else { (DIFF, VALID) };
    let (v, up_v) = (level.plane(k, weight), expand(&up, cell, weight));
    let (seam, valid) = (level.plane(k, SEAM), level.plane(k, VALID));
    let seen = read(&m.observed, cell);
    let t: Cell = std::array::from_fn(|i| {
        let t = seam[i] * fade((valid[i] / seen[i]).min(1.0));
        if seam[i] > 0.0 { t } else { 0.0 }
    });
    // On a mixed level below the top, the part of the colour's band, of the share of the observed
    // pixels under the kernel of the level above that the image's colours hold.
    let mixed = mosaic.zip(m.expanded.as_ref()).and_then(|(mosaic, expanded)| {
        let (up_own, up_seen) = (expand(&up, cell, OWN)?, read(expanded, cell));
        let part: Cell = std::array::from_fn(|i| {
            let part = colour_part((up_own[i] / up_seen[i]).min(1.0));
            if seam[i] > 0.0 { part } else { 0.0 }
        });
        part.iter().any(|&p| p > 0.0).then_some((mosaic, up_own, part))
    });
    for c in 0..3 {
        let g = level.plane(k, values + c);
        let mut band: Cell = std::array::from_fn(|i| g[i] / v[i]);
        if let Some((e, ev)) = expand(&up, cell, values + c).zip(up_v) {
            for i in 0..AREA {
                band[i] -= e[i] / ev[i];
            }
        }
        if let Some((mosaic, up_own, part)) = &mixed
            && let Some(up_colour) = expand(&up, cell, COLOUR + c)
        {
            let (colour, own) = (level.plane(k, COLOUR + c), level.plane(k, OWN));
            let mosaic = read(&mosaic[c], cell);
            for i in 0..AREA {
                let colour_band = colour[i] / own[i] - up_colour[i] / up_own[i];
                let with = band[i] + part[i] * (colour_band - band[i] - mosaic[i]);
                band[i] = if part[i] > 0.0 { with } else { band[i] };
            }
        }
        let part: Cell = std::array::from_fn(|i| {
            let b = t[i] * band[i];
            if seam[i] > 0.0 { b } else { 0.0 }
        });
        add(&mut m.band[c], cell, &part);
    }
    add(&mut m.seam, cell, &t);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyramid::{expand_sum, reduce_sum_onto};

    /// The sums on the cells are those of the dense planes bit for bit: patches of an image at the
    /// raster's corners and borders and across cells, one level up and back down.
    #[test]
    fn the_sums_on_cells_equal_those_of_the_dense_planes() {
        let n = (53u32, 42u32);
        let mut dense = Plane::zeros(0, 0, n.0, n.1);
        let mut level = Level::over(&dense, WITHOUT_COLOUR);
        for (k, v) in dense.v.iter_mut().enumerate() {
            let (x, y) = (k as u32 % n.0, k as u32 / n.0);
            let patch =
                (x < 3 && y < 2) || (x > 49 && y > 38) || ((14..19).contains(&x) && (15..17).contains(&y));
            if patch {
                *v = ((k * 7919) % 101) as f32 / 97.0 + 0.01;
                let cell = level.cell_mut(x / SIDE as u32, y / SIDE as u32).expect("a cell of the window");
                cell[VALID][(y as usize % SIDE) * SIDE + x as usize % SIDE] = *v;
            }
        }
        let m = (n.0.div_ceil(2), n.1.div_ceil(2));
        let up = reduce_sum_onto(&dense, 0, 0, m.0, m.1);
        let mut level_up = Level::over(&up, WITHOUT_COLOUR);
        reduce(&level, &mut level_up, m);
        let bits = |v: &Cell| v.map(f32::to_bits);
        // A processor without the vector unit gives the same.
        let mut plain = Level::over(&up, WITHOUT_COLOUR);
        reduce_cells(Plain, &level, &mut plain, m);
        assert_eq!(plain.at, level_up.at);
        assert!(plain.data.iter().zip(&level_up.data).all(|(a, b)| bits(a) == bits(b)));
        let mut made = 0;
        for cy in 0..m.1.div_ceil(SIDE as u32) {
            for cx in 0..m.0.div_ceil(SIDE as u32) {
                let [[k]] = level_up.around::<1>(i64::from(cx), i64::from(cy));
                let got = if k < EMPTY { *level_up.plane(k as usize, VALID) } else { [0.0; AREA] };
                made += usize::from(k < EMPTY);
                assert_eq!(bits(&got), bits(&read(&up, (cx, cy))), "reduced cell ({cx}, {cy})");
            }
        }
        assert!(made < 12, "{made} of 12 cells made for three patches");
        let down = expand_sum(&up, 0, 0, n.0, n.1);
        for cy in 0..n.1.div_ceil(SIDE as u32) {
            for cx in 0..n.0.div_ceil(SIDE as u32) {
                let got = expand_cell(&level_up, &above(&level_up, (cx, cy)), (cx, cy), VALID);
                let want = read(&down, (cx, cy));
                for i in 0..AREA {
                    let (x, y) = (cx * SIDE as u32 + (i % SIDE) as u32, cy * SIDE as u32 + (i / SIDE) as u32);
                    if x < n.0 && y < n.1 {
                        assert_eq!(got[i].to_bits(), want[i].to_bits(), "expanded sample ({x}, {y})");
                    }
                }
            }
        }
    }
}
