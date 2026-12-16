//! The spatial index of the intersection check: a uniform grid of triangle boxes that always
//! holds the current state of the surface (a collapse removes and inserts the triangles it
//! changes before the next candidate is checked).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use rayon::prelude::*;

type Cell = [i64; 3];

/// A cell as a map key, hashed as three words (the standard hash of an array writes a length
/// and bytes, and the standard hasher is built against hostile keys, which cells are not).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key(Cell);

impl Hash for Key {
    fn hash<H: Hasher>(&self, h: &mut H) {
        for c in self.0 {
            h.write_u64(c as u64);
        }
    }
}

/// A multiply–rotate hash of whole words with a final mix (the 64-bit finaliser of
/// MurmurHash3), so that small neighbouring cells spread over the table.
#[derive(Debug, Default)]
struct CellHasher(u64);

impl Hasher for CellHasher {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.write_u64(u64::from(*b));
        }
    }

    fn write_u64(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }
}

#[derive(Debug)]
pub(crate) struct Grid {
    size: f64,
    cells: HashMap<Key, Vec<u32>, BuildHasherDefault<CellHasher>>,
    /// The cell range of each indexed triangle.
    span: Vec<Option<(Cell, Cell)>>,
    /// The triangles too large for the grid.
    large: Vec<u32>,
    /// The visit stamp of each triangle, for queries without repeats.
    stamp: Vec<u32>,
    clock: u32,
}

/// The largest number of cells along an axis that one box may cover in the grid. A triangle
/// with a larger box is kept in a list that every query returns, and a larger query box
/// returns every triangle: a hostile input cannot make a loop over a huge range, and no query
/// misses a triangle.
const MAX_CELLS_PER_AXIS: i64 = 64;

/// The bits of each axis in a packed cell of [`Grid::build`].
const PACK_BITS: u32 = 21;

/// [`Grid::build`] sorts the cells of at least this many triangles on the threads of the pool;
/// fewer (a detail-reduction tile holds about [`crate::TILE_FACES`]) are inserted in turn.
const PARALLEL_BUILD: usize = 1 << 16;

impl Grid {
    pub fn new(size: f64, faces: usize) -> Self {
        Self {
            size,
            cells: HashMap::default(),
            span: vec![None; faces],
            large: Vec::new(),
            stamp: vec![0; faces],
            clock: 0,
        }
    }

    /// The grid of the boxes of triangles `0..boxes.len()`, as [`Self::insert`] in that order
    /// would make it: the same cell ranges, the same large list, and each cell's triangles in
    /// ascending order. Many triangles go on the threads of the current rayon pool: the
    /// (cell, triangle) pairs are sorted, and each cell's list is made at once.
    pub fn build(size: f64, boxes: &[([f64; 3], [f64; 3])]) -> Self {
        let mut g = Self::new(size, 0);
        let span: Vec<_> = boxes.par_iter().map(|(lo, hi)| g.range(*lo, *hi)).collect();
        g.span = span;
        g.stamp = vec![0; boxes.len()];
        g.large = (0..boxes.len() as u32).filter(|f| g.span[*f as usize].is_none()).collect();
        // The cells packed into one word, each axis from its least cell: 21 bits an axis.
        let (lo, hi) = g
            .span
            .par_iter()
            .flatten()
            .fold(
                || ([i64::MAX; 3], [i64::MIN; 3]),
                |(lo, hi), (a, b)| ([0, 1, 2].map(|k| lo[k].min(a[k])), [0, 1, 2].map(|k| hi[k].max(b[k]))),
            )
            .reduce(
                || ([i64::MAX; 3], [i64::MIN; 3]),
                |x, y| ([0, 1, 2].map(|k| x.0[k].min(y.0[k])), [0, 1, 2].map(|k| x.1[k].max(y.1[k]))),
            );
        let fits = (0..3).all(|k| lo[k] > hi[k] || hi[k] - lo[k] < 1 << PACK_BITS);
        if boxes.len() < PARALLEL_BUILD || !fits {
            for (f, s) in g.span.iter().enumerate() {
                if let Some((a, b)) = s {
                    Self::each_cell(*a, *b, |c| g.cells.entry(Key(c)).or_default().push(f as u32));
                }
            }
            return g;
        }
        let pack =
            |c: Cell| ((((c[0] - lo[0]) << PACK_BITS) | (c[1] - lo[1])) << PACK_BITS | (c[2] - lo[2])) as u64;
        let unpack = |w: u64| {
            let mask = (1u64 << PACK_BITS) - 1;
            [(w >> (2 * PACK_BITS)) & mask, (w >> PACK_BITS) & mask, w & mask].map(|x| x as i64)
        };
        let mut pairs: Vec<(u64, u32)> = g
            .span
            .par_iter()
            .enumerate()
            .flat_map_iter(|(f, s)| {
                s.iter().flat_map(move |(a, b)| {
                    let (a, b) = (*a, *b);
                    (a[0]..=b[0]).flat_map(move |x| {
                        (a[1]..=b[1])
                            .flat_map(move |y| (a[2]..=b[2]).map(move |z| (pack([x, y, z]), f as u32)))
                    })
                })
            })
            .collect();
        pairs.par_sort_unstable();
        let groups: Vec<&[(u64, u32)]> = pairs.chunk_by(|x, y| x.0 == y.0).collect();
        g.cells.reserve(groups.len());
        for list in groups {
            let c = unpack(list[0].0);
            g.cells
                .insert(Key([c[0] + lo[0], c[1] + lo[1], c[2] + lo[2]]), list.iter().map(|p| p.1).collect());
        }
        g
    }

    /// The cell range of a box; `None` when it is too large for the grid.
    fn range(&self, lo: [f64; 3], hi: [f64; 3]) -> Option<(Cell, Cell)> {
        let mut a = [0i64; 3];
        let mut b = [0i64; 3];
        for k in 0..3 {
            let (x, y) = ((lo[k] / self.size).floor(), (hi[k] / self.size).floor());
            if !(x.is_finite() && y.is_finite())
                || y - x > MAX_CELLS_PER_AXIS as f64
                || x.abs() > 1e15
                || y.abs() > 1e15
            {
                return None;
            }
            a[k] = x as i64;
            b[k] = y as i64;
        }
        Some((a, b))
    }

    fn each_cell(a: Cell, b: Cell, mut f: impl FnMut(Cell)) {
        for x in a[0]..=b[0] {
            for y in a[1]..=b[1] {
                for z in a[2]..=b[2] {
                    f([x, y, z]);
                }
            }
        }
    }

    pub fn insert(&mut self, face: u32, lo: [f64; 3], hi: [f64; 3]) {
        match self.range(lo, hi) {
            Some((a, b)) => {
                Self::each_cell(a, b, |c| self.cells.entry(Key(c)).or_default().push(face));
                self.span[face as usize] = Some((a, b));
            }
            None => self.large.push(face),
        }
    }

    pub fn remove(&mut self, face: u32) {
        if let Some(k) = self.large.iter().position(|f| *f == face) {
            self.large.swap_remove(k);
        }
        let Some((a, b)) = self.span[face as usize].take() else { return };
        Self::each_cell(a, b, |c| {
            if let Some(list) = self.cells.get_mut(&Key(c)) {
                if let Some(k) = list.iter().position(|f| *f == face) {
                    list.swap_remove(k);
                }
                if list.is_empty() {
                    self.cells.remove(&Key(c));
                }
            }
        });
    }

    /// Gives an indexed triangle its new box: nothing to do while the cells stay the same.
    pub fn moved(&mut self, face: u32, lo: [f64; 3], hi: [f64; 3]) {
        let span = self.span[face as usize];
        if span.is_none() || span != self.range(lo, hi) {
            self.remove(face);
            self.insert(face, lo, hi);
        }
    }

    /// The triangles whose cells meet the box, each once, ascending; reads the grid only, so
    /// several threads can query at once.
    pub fn query_shared(&self, lo: [f64; 3], hi: [f64; 3], out: &mut Vec<u32>) {
        out.clear();
        out.extend_from_slice(&self.large);
        match self.range(lo, hi) {
            None => {
                out.extend(self.span.iter().enumerate().filter(|(_, s)| s.is_some()).map(|(f, _)| f as u32))
            }
            Some((a, b)) => Self::each_cell(a, b, |c| {
                if let Some(list) = self.cells.get(&Key(c)) {
                    out.extend_from_slice(list);
                }
            }),
        }
        out.sort_unstable();
        out.dedup();
    }

    /// The triangles whose cells meet the box, each once, in no fixed order.
    pub fn query(&mut self, lo: [f64; 3], hi: [f64; 3], out: &mut Vec<u32>) {
        out.clear();
        self.clock = self.clock.wrapping_add(1);
        if self.clock == 0 {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.clock = 1;
        }
        out.extend_from_slice(&self.large);
        let Some((a, b)) = self.range(lo, hi) else {
            out.extend(self.span.iter().enumerate().filter(|(_, s)| s.is_some()).map(|(f, _)| f as u32));
            return;
        };
        let clock = self.clock;
        let (cells, stamp) = (&self.cells, &mut self.stamp);
        Self::each_cell(a, b, |c| {
            if let Some(list) = cells.get(&Key(c)) {
                for &f in list {
                    if stamp[f as usize] != clock {
                        stamp[f as usize] = clock;
                        out.push(f);
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Grid::build`] on the threads makes the grid that inserting the triangles in turn makes:
    /// the same queries, so the same decimation (bead pxc-s5oq). Boxes over several cells, at
    /// negative cells, too large for the grid, and not finite.
    #[test]
    fn build_matches_inserts() {
        let n = PARALLEL_BUILD + 1000;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let boxes: Vec<_> = (0..n)
            .map(|i| {
                let lo = [0; 3].map(|_| 100.0 * next() - 50.0);
                let reach = if i % 997 == 0 { 100.0 } else { 2.5 };
                let mut hi = [0, 1, 2].map(|k| lo[k] + reach * next());
                if i % 4999 == 0 {
                    hi[1] = f64::NAN;
                }
                (lo, hi)
            })
            .collect();
        let built = Grid::build(1.0, &boxes);
        let mut inserted = Grid::new(1.0, n);
        for (f, (lo, hi)) in boxes.iter().enumerate() {
            inserted.insert(f as u32, *lo, *hi);
        }
        assert!(!inserted.large.is_empty());
        assert_eq!(built.span, inserted.span);
        assert_eq!(built.large, inserted.large);
        assert_eq!(built.cells.len(), inserted.cells.len());
        for (cell, list) in &inserted.cells {
            assert_eq!(built.cells.get(cell), Some(list));
        }
    }
}
