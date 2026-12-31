//! The reduced camera system as a block-sparse matrix and its Cholesky factorisation
//! (plans/fv/sparse.md §5.6: sparse Cholesky of the camera system; Triggs et al. 2000, §6).
//!
//! A node is a free camera (5 or 6 unknowns) or a sensor with free terms. Two nodes are
//! coupled when a point is seen by both (or a camera by its sensor). The nodes are put in a
//! minimum-degree elimination order (exact elimination graph on bit rows; ties by node
//! index, so the order is the same on every run), which also gives the pattern of the factor
//! with its fill. The factor is stored by rows of blocks: row `i` holds the blocks `(i, c)` of
//! the earlier nodes `c` of its pattern, then its diagonal block.
//!
//! Each row of the reduced system is formed on its own (the rows run on the threads of the
//! task): its blocks of the normal matrix, the damping, then the eliminated points in point
//! order. A long row (a sensor couples to every point it sees) is formed in chunks of a stated
//! number of points, added in chunk order. The factorisation runs by levels of the row
//! dependencies, and in each level by blocks: the diagonal blocks of the level's nodes, then
//! the blocks of their columns in the later rows, each block on its own on the threads with the
//! arithmetic of the row-by-row factorisation (a banded system, one node per level, still
//! spreads its columns over the threads). So no value depends on the thread count (D24). The
//! solves are sequential.
//!
//! Why not a dense factorisation: on a block of 1,000 images the reduced system is 96 % zeros
//! and its dense factorisation was 80 % of a step (plans/speed.md §S4 "C3 orientation").
//!
//! Why our own block factorisation and not `faer`'s sparse Cholesky (which plans/fv/platform.md
//! §3.2.3 names for the adjustment): the structure is known before any number (camera and
//! sensor blocks, coupled by the points), so the ordering, the fill and the storage are a few
//! hundred lines with no general sparse machinery; its order of operations is ours, fixed on
//! every machine (no run-time SIMD dispatch, no thread-count-dependent reduction); and it adds
//! no dependency. Measured (pxc-ujp, release, one thread, the generated strip block of
//! plans/speed.md §S4): a step of 1,000 images 46.5 s with the dense factorisation (38.7 s of
//! it the factorisation), 10 to 11.5 s with this one (1.4 s the factorisation).

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use crate::lm::blocks_of;
use crate::problem::PointBlocks;

/// The structure of the reduced system of one layout: nodes, order, and factor pattern.
#[derive(Clone, Debug)]
pub(crate) struct Structure {
    /// Per node position (elimination order): the node's first unknown in the reduced vector.
    pub offset: Vec<usize>,
    pub width: Vec<usize>,
    /// The node position of the unknown that starts a node (`usize::MAX` for the others).
    pub pos_of_offset: Vec<usize>,
    /// Per node position: the earlier node positions of its factor row (fill included),
    /// ascending.
    pub row: Vec<Vec<usize>>,
    /// Per node position: the start of each block of its row in the row's storage; the last
    /// entry is the start of the diagonal block.
    pub start: Vec<Vec<usize>>,
    /// Per node position: (point, block) of every point block of the node, by point.
    pub points: Vec<Vec<(u32, u32)>>,
    /// The node positions by level: a row depends only on rows of earlier levels.
    pub levels: Vec<Vec<usize>>,
    /// Per node position `c`: the later rows `i` of its column, with the index `t` of `c` in
    /// `row[i]`, by row.
    pub column: Vec<Vec<(usize, usize)>>,
}

/// Bit rows of a symmetric node graph.
struct Bits {
    words: usize,
    rows: Vec<u64>,
}

impl Bits {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        Self { words, rows: vec![0; n * words] }
    }
    fn set(&mut self, i: usize, j: usize) {
        self.rows[i * self.words + j / 64] |= 1 << (j % 64);
    }
    fn clear(&mut self, i: usize, j: usize) {
        self.rows[i * self.words + j / 64] &= !(1 << (j % 64));
    }
    fn row(&self, i: usize) -> &[u64] {
        &self.rows[i * self.words..(i + 1) * self.words]
    }
    fn count(&self, i: usize) -> u32 {
        self.row(i).iter().map(|w| w.count_ones()).sum()
    }
    fn members(&self, i: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for (k, &w) in self.row(i).iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                out.push(k * 64 + b);
                w &= w - 1;
            }
        }
        out
    }

    /// The minimum-degree elimination of the nodes on the exact elimination graph, those marked
    /// `last` after all the others (ties by node index): the order, and per node its neighbours
    /// when it is eliminated, fill included, ascending (its column of the factor). The bit rows
    /// are used up.
    fn eliminate(&mut self, last: &[bool]) -> (Vec<usize>, Vec<Vec<usize>>) {
        let n = last.len();
        let mut degree: Vec<u32> = (0..n).map(|v| self.count(v)).collect();
        let mut alive = vec![true; n];
        let mut order = Vec::with_capacity(n);
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut scratch = vec![0u64; self.words];
        for _ in 0..n {
            let Some(v) = (0..n).filter(|&v| alive[v]).min_by_key(|&v| (last[v], degree[v], v)) else {
                break;
            };
            let nb = self.members(v);
            scratch.copy_from_slice(self.row(v));
            for &u in &nb {
                let w = self.words;
                for (d, s) in self.rows[u * w..(u + 1) * w].iter_mut().zip(&scratch) {
                    *d |= s;
                }
                self.clear(u, u);
                self.clear(u, v);
                degree[u] = self.count(u);
            }
            alive[v] = false;
            order.push(v);
            neighbours[v] = nb;
        }
        (order, neighbours)
    }
}

/// The bytes that the pattern of a [`Structure`] takes per block of the factor: its place in the
/// row, in the row's storage, and in its column.
const PATTERN_BYTES_PER_BLOCK: u64 = 32;

/// The coupling of the cameras and sensors of a problem that is not built yet, from the images
/// that see each point: what sizes the factored method before any number (plans/fv/sparse.md
/// §5.6 "The large problem": the choice of the method by memory; pxc-fmoc).
pub struct CameraGraph {
    cameras: usize,
    sensors: usize,
    graph: Bits,
}

impl std::fmt::Debug for CameraGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CameraGraph")
            .field("cameras", &self.cameras)
            .field("sensors", &self.sensors)
            .finish_non_exhaustive()
    }
}

impl CameraGraph {
    /// Free cameras and sensors with free terms, none coupled yet.
    pub fn new(cameras: usize, sensors: usize) -> Self {
        Self { cameras, sensors, graph: Bits::new(cameras + sensors) }
    }

    /// Couples the images of a point: each its camera and its sensor.
    pub fn point(&mut self, seen: &[(usize, usize)]) {
        for &(a, s) in seen {
            for &(b, t) in seen {
                let (s, t) = (self.cameras + s, self.cameras + t);
                for (i, j) in [(a, b), (a, t), (s, b), (s, t)] {
                    if i != j {
                        self.graph.set(i, j);
                    }
                }
            }
        }
    }

    /// The bytes of one copy of the factor of the reduced system, its pattern counted with it:
    /// the elimination of the solver ([`Structure::with_last`], the sensors last) on this graph,
    /// `camera` and `sensor` unknowns a node. A problem of fewer points has at most the same
    /// couplings.
    pub fn factor_bytes(mut self, camera: usize, sensor: usize) -> u64 {
        let width = |v: usize| if v < self.cameras { camera } else { sensor } as u64;
        let last: Vec<bool> = (0..self.cameras + self.sensors).map(|v| v >= self.cameras).collect();
        let (order, neighbours) = self.graph.eliminate(&last);
        order
            .iter()
            .flat_map(|&v| std::iter::once(v).chain(neighbours[v].iter().copied()).map(move |u| (v, u)))
            .map(|(v, u)| 8 * width(v) * width(u) + PATTERN_BYTES_PER_BLOCK)
            .sum()
    }
}

impl Structure {
    /// The structure from the nodes (`(offset, width)`, in node order) and, per point, the
    /// first unknowns of its blocks. The nodes marked `last` are ordered after all the others
    /// (minimum degree within each of the two sets; none marked: plain minimum degree). The
    /// checks put the sensors last: the factor of the leading rows is then the factor of the
    /// camera block, and the trailing rows give the Schur complement onto the sensor terms
    /// ([`schur_tail`]).
    pub(crate) fn with_last(
        nodes: &[(usize, usize)],
        reduced: usize,
        point_blocks: &PointBlocks,
        last: &[bool],
    ) -> Self {
        let n = nodes.len();
        let mut node_of_offset = vec![usize::MAX; reduced];
        for (k, &(o, _)) in nodes.iter().enumerate() {
            node_of_offset[o] = k;
        }
        let mut graph = Bits::new(n);
        let point_count = point_blocks.start.len() - 1;
        for p in 0..point_count {
            let blocks = &point_blocks.offset[point_blocks.of(p)];
            for &a in blocks {
                for &c in blocks {
                    let (a, c) = (a as usize, c as usize);
                    let (na, nc) = (node_of_offset[a], node_of_offset[c]);
                    if na != nc {
                        graph.set(na, nc);
                    }
                }
            }
        }
        let (order, neighbours) = graph.eliminate(last);
        let mut pos = vec![0usize; n];
        for (k, &v) in order.iter().enumerate() {
            pos[v] = k;
        }
        let mut row: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (k, &v) in order.iter().enumerate() {
            for &u in &neighbours[v] {
                row[pos[u]].push(k);
            }
        }
        let offset: Vec<usize> = order.iter().map(|&v| nodes[v].0).collect();
        let width: Vec<usize> = order.iter().map(|&v| nodes[v].1).collect();
        let mut pos_of_offset = vec![usize::MAX; reduced];
        for (k, &o) in offset.iter().enumerate() {
            pos_of_offset[o] = k;
        }
        let mut points: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n];
        for p in 0..point_count {
            for (b, &o) in point_blocks.offset[point_blocks.of(p)].iter().enumerate() {
                points[pos_of_offset[o as usize]].push((p as u32, b as u32));
            }
        }
        Self::assemble((offset, width, pos_of_offset), row, points)
    }

    /// The structure of nodes already in elimination order, with the earlier node positions of
    /// each factor row (fill included, ascending), and no points: a reduced system read back for
    /// a replay of its factorisation.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn from_rows(width: Vec<usize>, row: Vec<Vec<usize>>) -> Self {
        let offset: Vec<usize> = width
            .iter()
            .scan(0, |at, &w| {
                let o = *at;
                *at += w;
                Some(o)
            })
            .collect();
        let reduced = width.iter().sum();
        let mut pos_of_offset = vec![usize::MAX; reduced];
        for (k, &o) in offset.iter().enumerate() {
            pos_of_offset[o] = k;
        }
        let points = vec![Vec::new(); width.len()];
        Self::assemble((offset, width, pos_of_offset), row, points)
    }

    /// The storage starts, levels and columns of a structure from its nodes and factor rows.
    fn assemble(
        (offset, width, pos_of_offset): (Vec<usize>, Vec<usize>, Vec<usize>),
        row: Vec<Vec<usize>>,
        points: Vec<Vec<(u32, u32)>>,
    ) -> Self {
        let n = width.len();
        let start = (0..n)
            .map(|i| {
                let mut s = Vec::with_capacity(row[i].len() + 1);
                let mut at = 0;
                for &c in &row[i] {
                    s.push(at);
                    at += width[i] * width[c];
                }
                s.push(at);
                s
            })
            .collect();
        let mut level = vec![0usize; n];
        let mut levels: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            level[i] = row[i].iter().map(|&c| level[c] + 1).max().unwrap_or(0);
            if levels.len() <= level[i] {
                levels.resize(level[i] + 1, Vec::new());
            }
            levels[level[i]].push(i);
        }
        let mut column: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for (i, r) in row.iter().enumerate() {
            for (t, &c) in r.iter().enumerate() {
                column[c].push((i, t));
            }
        }
        Self { offset, width, pos_of_offset, row, start, points, levels, column }
    }

    pub(crate) fn len(&self) -> usize {
        self.width.len()
    }

    /// The storage length of row `i`.
    pub(crate) fn row_len(&self, i: usize) -> usize {
        self.start[i].last().copied().unwrap_or(0) + self.width[i] * self.width[i]
    }

    /// The start of block `(i, c)` in row `i` (`c == i`: the diagonal block).
    pub(crate) fn block(&self, i: usize, c: usize) -> Option<usize> {
        if c == i {
            return self.start[i].last().copied();
        }
        self.row[i].binary_search(&c).ok().map(|t| self.start[i][t])
    }
}

/// The rows of the reduced system and its right side (each per node position).
pub(crate) struct Rows {
    pub values: Vec<Vec<f64>>,
    pub rhs: Vec<Vec<f64>>,
}

/// The length of the chunks of points of one row that are formed apart.
const POINT_CHUNK: usize = 2048;

/// The bytes of the later chunks of long rows that may be held beside the rows, at the least.
/// Not tunable: no value depends on it.
const CHUNK_BYTES: usize = 64 << 20;

/// Forms every row of the reduced system: `init` writes the normal-matrix blocks, the damping
/// and the right side of a row; then the points of the row are eliminated in point order. The
/// later chunks of long rows take at most the memory of the rows once more ([`CHUNK_BYTES`] on
/// a small system).
pub(crate) fn form_rows<F>(
    st: &Structure,
    blocks: (&PointBlocks, &[f64]),
    inverses: &[Option<Matrix3<f64>>],
    gp: &[Vector3<f64>],
    init: F,
) -> Rows
where
    F: Fn(usize, &mut [f64], &mut [f64]) + Sync,
{
    let rows: usize = (0..st.len()).map(|i| 8 * st.row_len(i)).sum();
    form_rows_within(st, blocks, inverses, gp, init, rows.max(CHUNK_BYTES))
}

/// [`form_rows`] with the bytes of the later chunks that may be held: the chunks are formed and
/// added in batches, always in the same order (a sensor's row spans every camera and has a chunk
/// for every [`POINT_CHUNK`] of its points, so all of its chunks together grow with the square
/// of the images: 7 GB at 10,000 images of 240 points each, more than a banded factor).
fn form_rows_within<F>(
    st: &Structure,
    (blocks, e): (&PointBlocks, &[f64]),
    inverses: &[Option<Matrix3<f64>>],
    gp: &[Vector3<f64>],
    init: F,
    most: usize,
) -> Rows
where
    F: Fn(usize, &mut [f64], &mut [f64]) + Sync,
{
    // Work items: a row, or a chunk of the points of a long row (a sensor couples to every
    // point it sees). The first chunk of a row holds its init; the others are added to it in
    // chunk order. The chunks depend only on the problem, never on the threads.
    let items: Vec<(usize, usize)> = (0..st.len())
        .flat_map(|i| (0..st.points[i].len().div_ceil(POINT_CHUNK).max(1)).map(move |c| (i, c)))
        .collect();
    let form = |&(i, chunk): &(usize, usize)| {
        let wi = st.width[i];
        let mut values = vec![0.0; st.row_len(i)];
        let mut rhs = vec![0.0; wi];
        if chunk == 0 {
            init(i, &mut values, &mut rhs);
        }
        // Where each block of the row starts, by the node of its column.
        let mut slot = vec![usize::MAX; st.len()];
        for (t, &c) in st.row[i].iter().enumerate() {
            slot[c] = st.start[i][t];
        }
        slot[i] = st.start[i][st.row[i].len()];
        let list = &st.points[i];
        let span = &list[(chunk * POINT_CHUNK).min(list.len())..((chunk + 1) * POINT_CHUNK).min(list.len())];
        for &(p, b) in span {
            let (p, b) = (p as usize, b as usize);
            let Some(vinv) = inverses[p] else { continue };
            let Some(a) = blocks_of(blocks, e, p).nth(b) else { continue };
            // f = E_a V⁻¹ over the rows of the block.
            let (ae, ar) = (a.e, a.rows);
            let mut f = [[0.0f64; 3]; 13];
            for (r, fr) in f.iter_mut().enumerate().take(a.rows) {
                for (k, fk) in fr.iter_mut().enumerate() {
                    *fk = ae[r] * vinv[(0, k)] + ae[ar + r] * vinv[(1, k)] + ae[2 * ar + r] * vinv[(2, k)];
                }
            }
            let g = &gp[p];
            for (r, fr) in f.iter().enumerate().take(a.rows) {
                rhs[r] += fr[0] * g.x + fr[1] * g.y + fr[2] * g.z;
            }
            for c in blocks_of(blocks, e, p) {
                let cp = st.pos_of_offset[c.offset];
                if cp > i {
                    continue;
                }
                let at = slot[cp];
                if at == usize::MAX {
                    continue;
                }
                let wc = st.width[cp];
                let ce = c.e;
                let (c0, c1, c2) = (&ce[..c.rows], &ce[c.rows..2 * c.rows], &ce[2 * c.rows..3 * c.rows]);
                for (r, fr) in f.iter().enumerate().take(a.rows) {
                    let dst = &mut values[at + r * wc..at + r * wc + c.rows];
                    for (((d, x), y), z) in dst.iter_mut().zip(c0).zip(c1).zip(c2) {
                        *d -= fr[0] * x + fr[1] * y + fr[2] * z;
                    }
                }
            }
        }
        (values, rhs)
    };
    let mut values: Vec<Vec<f64>> = Vec::with_capacity(st.len());
    let mut rhs: Vec<Vec<f64>> = Vec::with_capacity(st.len());
    let mut rest = items.as_slice();
    while !rest.is_empty() {
        // The next items whose later chunks fit, at least one.
        let mut held = 0;
        let mut count = 0;
        for &(i, chunk) in rest {
            held += if chunk == 0 { 0 } else { 8 * st.row_len(i) };
            if count > 0 && held > most {
                break;
            }
            count += 1;
        }
        let (batch, later) = rest.split_at(count);
        rest = later;
        let formed: Vec<(Vec<f64>, Vec<f64>)> = batch.par_iter().map(form).collect();
        for (&(_, chunk), (v, r)) in batch.iter().zip(formed) {
            match (chunk, values.last_mut(), rhs.last_mut()) {
                (0, _, _) | (_, None, _) | (_, _, None) => {
                    values.push(v);
                    rhs.push(r);
                }
                (_, Some(lv), Some(lr)) => {
                    for (a, b) in lv.iter_mut().zip(v) {
                        *a += b;
                    }
                    for (a, b) in lr.iter_mut().zip(r) {
                        *a += b;
                    }
                }
            }
        }
    }
    Rows { values, rhs }
}

/// In-place Cholesky of a row-major `w × w` block (lower triangle); `false` when it is not
/// positive definite.
fn chol_block(m: &mut [f64], w: usize) -> bool {
    for j in 0..w {
        let mut d = m[j * w + j];
        for k in 0..j {
            d -= m[j * w + k] * m[j * w + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return false;
        }
        let d = d.sqrt();
        m[j * w + j] = d;
        for i in j + 1..w {
            let mut s = m[i * w + j];
            for k in 0..j {
                s -= m[i * w + k] * m[j * w + k];
            }
            m[i * w + j] = s / d;
        }
    }
    true
}

/// Factors the rows in place (`L Lᵀ`, up-looking by rows); `false` when the system is not
/// positive definite.
pub(crate) fn factor(st: &Structure, rows: &mut Rows) -> bool {
    factor_prefix(st, &mut rows.values, st.len())
}

/// Factors the rows of the first `count` node positions in place (the leading block); the
/// other rows are left as they are. `false` when the leading block is not positive definite.
///
/// By levels of the node dependencies (a node's level is past those of the earlier nodes of its
/// row): in each level, first the diagonal blocks of its nodes (their rows are final), then the
/// blocks of its nodes' columns in the rows below. Each block is computed alone, with the sums
/// of the row-by-row factorisation in the same order ([`column_block`], [`diagonal_block`]), on
/// the threads of the task, and written back in order: no value depends on the thread count
/// (D24). A banded system (a sequence of photos) has one node per level, and its work is in the
/// column of that node: by rows, its factorisation ran on one thread.
pub(crate) fn factor_prefix(st: &Structure, values: &mut [Vec<f64>], count: usize) -> bool {
    for level in &st.levels {
        let nodes: Vec<usize> = level.iter().copied().filter(|&c| c < count).collect();
        if nodes.is_empty() {
            continue;
        }
        let done = &*values;
        let diagonals: Vec<Option<Vec<f64>>> =
            nodes.par_iter().map(|&c| diagonal_block(st, c, &done[c])).collect();
        for (&c, d) in nodes.iter().zip(diagonals) {
            let Some(d) = d else { return false };
            let at = st.start[c][st.row[c].len()];
            values[c][at..at + d.len()].copy_from_slice(&d);
        }
        // The blocks (i, c) of the level's columns: row i, its block t.
        let blocks: Vec<(usize, usize, usize)> = nodes
            .iter()
            .flat_map(|&c| st.column[c].iter().filter(|&&(i, _)| i < count).map(move |&(i, t)| (i, t, c)))
            .collect();
        let done = &*values;
        let formed: Vec<Vec<f64>> =
            blocks.par_iter().map(|&(i, t, c)| column_block(st, (i, t), &done[i], &done[c])).collect();
        for (&(i, t, _), b) in blocks.iter().zip(formed) {
            let at = st.start[i][t];
            values[i][at..at + b.len()].copy_from_slice(&b);
        }
    }
    true
}

/// Block `t` of row `i` of the factor (column `c = st.row[i][t]`), from the row's unfactored
/// block, its factored blocks before `t` (`ri`) and the factored row `c` (`rc`):
/// `(S(i,c) − Σ L(i,k) L(c,k)ᵀ) L(c,c)⁻ᵀ` over the shared earlier nodes `k`, in node order.
fn column_block(st: &Structure, (i, t): (usize, usize), ri: &[f64], rc: &[f64]) -> Vec<f64> {
    let c = st.row[i][t];
    let (wi, wc) = (st.width[i], st.width[c]);
    let at = st.start[i][t];
    let mut x = ri[at..at + wi * wc].to_vec();
    let (mut a, mut b) = (0, 0);
    let (ri_row, rc_row) = (&st.row[i][..t], &st.row[c]);
    while a < ri_row.len() && b < rc_row.len() {
        let (ka, kb) = (ri_row[a], rc_row[b]);
        if ka < kb {
            a += 1;
        } else if kb < ka {
            b += 1;
        } else {
            let wk = st.width[ka];
            let (ai, ac) = (st.start[i][a], st.start[c][b]);
            for r in 0..wi {
                for q in 0..wc {
                    let mut s = 0.0;
                    for m in 0..wk {
                        s += ri[ai + r * wk + m] * rc[ac + q * wk + m];
                    }
                    x[r * wc + q] -= s;
                }
            }
            a += 1;
            b += 1;
        }
    }
    // X ← X L(c,c)⁻ᵀ.
    let dc = st.start[c][st.row[c].len()];
    for r in 0..wi {
        for q in 0..wc {
            let mut s = x[r * wc + q];
            for m in 0..q {
                s -= x[r * wc + m] * rc[dc + q * wc + m];
            }
            x[r * wc + q] = s / rc[dc + q * wc + q];
        }
    }
    x
}

/// The factored diagonal block of row `i` from its factored blocks (`ri`):
/// `chol(S(i,i) − Σ L(i,c) L(i,c)ᵀ)`, the sum in node order; `None` when it is not positive
/// definite.
fn diagonal_block(st: &Structure, i: usize, ri: &[f64]) -> Option<Vec<f64>> {
    let wi = st.width[i];
    let di = st.start[i][st.row[i].len()];
    let mut d = ri[di..di + wi * wi].to_vec();
    for (t, &c) in st.row[i].iter().enumerate() {
        let wc = st.width[c];
        let at = st.start[i][t];
        for r in 0..wi {
            for q in 0..=r {
                let mut s = 0.0;
                for m in 0..wc {
                    s += ri[at + r * wc + m] * ri[at + q * wc + m];
                }
                d[r * wi + q] -= s;
            }
        }
    }
    chol_block(&mut d, wi).then_some(d)
}

/// The blocks of row `t` (a trailing node position, at or after `stop`) of the columns before
/// `stop`, from the factored rows before it ([`schur_tail`]); its other blocks are left as
/// they are.
fn factor_tail_row(st: &Structure, i: usize, ri: &mut [f64], rows: &[Vec<f64>], stop: usize) {
    for (t, &c) in st.row[i].iter().enumerate() {
        if c >= stop {
            break;
        }
        let b = column_block(st, (i, t), ri, &rows[c]);
        let at = st.start[i][t];
        ri[at..at + b.len()].copy_from_slice(&b);
    }
}

/// Solves `L Lᵀ x = rhs` with a factored system; gives the solution by node position.
pub(crate) fn solve(st: &Structure, rows: &Rows) -> Vec<Vec<f64>> {
    let mut y = rows.rhs.clone();
    solve_prefix(st, &rows.values, st.len(), &mut y);
    y
}

/// Solves `L Lᵀ x = y` in place with the factored leading block of the first `count` node
/// positions (`y` by node position, at least `count` of them).
pub(crate) fn solve_prefix(st: &Structure, values: &[Vec<f64>], count: usize, y: &mut [Vec<f64>]) {
    let n = count;
    for i in 0..n {
        let wi = st.width[i];
        let ri = &values[i];
        let mut yi = std::mem::take(&mut y[i]);
        for (t, &c) in st.row[i].iter().enumerate() {
            let wc = st.width[c];
            let at = st.start[i][t];
            for (r, v) in yi.iter_mut().enumerate() {
                for q in 0..wc {
                    *v -= ri[at + r * wc + q] * y[c][q];
                }
            }
        }
        let di = st.start[i][st.row[i].len()];
        for r in 0..wi {
            let mut s = yi[r];
            for m in 0..r {
                s -= ri[di + r * wi + m] * yi[m];
            }
            yi[r] = s / ri[di + r * wi + r];
        }
        y[i] = yi;
    }
    for i in (0..n).rev() {
        let wi = st.width[i];
        let ri = &values[i];
        let di = st.start[i][st.row[i].len()];
        let mut yi = std::mem::take(&mut y[i]);
        for r in (0..wi).rev() {
            let mut s = yi[r];
            for m in r + 1..wi {
                s -= ri[di + m * wi + r] * yi[m];
            }
            yi[r] = s / ri[di + r * wi + r];
        }
        for (t, &c) in st.row[i].iter().enumerate() {
            let wc = st.width[c];
            let at = st.start[i][t];
            for q in 0..wc {
                let mut s = 0.0;
                for (r, v) in yi.iter().enumerate() {
                    s += ri[at + r * wc + q] * v;
                }
                y[c][q] -= s;
            }
        }
        y[i] = yi;
    }
}

/// `y = S x` with the unfactored rows of the leading block of the first `count` node
/// positions (`x` and the result by node position). Each row of `y` on its own, on the threads
/// of the task: its own blocks in node order, its diagonal block, then the transposed blocks of
/// the later rows in row order (a fixed order: no value depends on the thread count).
pub(crate) fn multiply_prefix(
    st: &Structure,
    values: &[Vec<f64>],
    count: usize,
    x: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    (0..count)
        .into_par_iter()
        .map(|j| {
            let wj = st.width[j];
            let rj = &values[j];
            let mut yj = vec![0.0; wj];
            for (t, &c) in st.row[j].iter().enumerate() {
                let wc = st.width[c];
                let at = st.start[j][t];
                for (r, v) in yj.iter_mut().enumerate() {
                    for q in 0..wc {
                        *v += rj[at + r * wc + q] * x[c][q];
                    }
                }
            }
            let dj = st.start[j][st.row[j].len()];
            for (r, v) in yj.iter_mut().enumerate() {
                for q in 0..wj {
                    // The diagonal block holds its lower triangle; the upper is its mirror.
                    let a = if q <= r { rj[dj + r * wj + q] } else { rj[dj + q * wj + r] };
                    *v += a * x[j][q];
                }
            }
            for &(i, t) in st.column[j].iter().take_while(|&&(i, _)| i < count) {
                let (wi, ri, at) = (st.width[i], &values[i], st.start[i][t]);
                for r in 0..wi {
                    for (q, v) in yj.iter_mut().enumerate() {
                        *v += ri[at + r * wj + q] * x[i][r];
                    }
                }
            }
            yj
        })
        .collect()
}

/// The largest absolute row sum of the leading block of the first `count` node positions
/// (unfactored rows): an upper bound of its largest eigenvalue (Gershgorin).
pub(crate) fn row_sum_bound(st: &Structure, values: &[Vec<f64>], count: usize) -> f64 {
    let mut sums: Vec<Vec<f64>> = (0..count).map(|i| vec![0.0; st.width[i]]).collect();
    for i in 0..count {
        let wi = st.width[i];
        let ri = &values[i];
        for (t, &c) in st.row[i].iter().enumerate() {
            let wc = st.width[c];
            let at = st.start[i][t];
            for r in 0..wi {
                for q in 0..wc {
                    let a = ri[at + r * wc + q].abs();
                    sums[i][r] += a;
                    sums[c][q] += a;
                }
            }
        }
        let di = st.start[i][st.row[i].len()];
        for r in 0..wi {
            for q in 0..wi {
                sums[i][r] += if q <= r { ri[di + r * wi + q] } else { ri[di + q * wi + r] }.abs();
            }
        }
    }
    sums.iter().flatten().fold(0.0f64, |m, v| m.max(*v))
}

/// The Schur complement onto the trailing node positions (`count` on): `S_tt − L_tc L_tcᵀ`,
/// with `factored` holding the rows after [`factor_prefix`] of the first `count` positions.
/// Dense, row-major, over the unknowns of the trailing positions in position order.
pub(crate) fn schur_tail(st: &Structure, factored: &[Vec<f64>], count: usize) -> (Vec<f64>, usize) {
    let tail: Vec<usize> = (count..st.len()).collect();
    let mut at = vec![0usize; st.len()];
    let mut m = 0;
    for &t in &tail {
        at[t] = m;
        m += st.width[t];
    }
    // The blocks L(t, c) of the leading columns, each trailing row on its own.
    let rows: Vec<Vec<f64>> = tail
        .par_iter()
        .map(|&t| {
            let mut rt = factored[t].clone();
            factor_tail_row(st, t, &mut rt, factored, count);
            rt
        })
        .collect();
    let mut out = vec![0.0; m * m];
    for (a, &t) in tail.iter().enumerate() {
        let (wt, rt) = (st.width[t], &rows[a]);
        // S(t, t') of the earlier trailing positions and of itself (lower triangle).
        for (k, &c) in st.row[t].iter().enumerate() {
            if c < count {
                continue;
            }
            let (wc, b) = (st.width[c], st.start[t][k]);
            for r in 0..wt {
                for q in 0..wc {
                    out[(at[t] + r) * m + at[c] + q] = rt[b + r * wc + q];
                }
            }
        }
        let di = st.start[t][st.row[t].len()];
        for r in 0..wt {
            for q in 0..=r {
                out[(at[t] + r) * m + at[t] + q] = rt[di + r * wt + q];
            }
        }
        // − Σ L(t, c) L(t', c)ᵀ over the shared leading columns, for every t' ≤ t.
        for (b, &u) in tail.iter().enumerate().take(a + 1) {
            let (wu, ru) = (st.width[u], &rows[b]);
            let (row_t, row_u) = (&st.row[t], &st.row[u]);
            let (mut x, mut y) = (0, 0);
            while x < row_t.len() && y < row_u.len() && row_t[x] < count && row_u[y] < count {
                let (kx, ky) = (row_t[x], row_u[y]);
                if kx < ky {
                    x += 1;
                } else if ky < kx {
                    y += 1;
                } else {
                    let wk = st.width[kx];
                    let (bt, bu) = (st.start[t][x], st.start[u][y]);
                    for r in 0..wt {
                        for q in 0..wu {
                            let mut s = 0.0;
                            for l in 0..wk {
                                s += rt[bt + r * wk + l] * ru[bu + q * wk + l];
                            }
                            out[(at[t] + r) * m + at[u] + q] -= s;
                        }
                    }
                    x += 1;
                    y += 1;
                }
            }
        }
    }
    // The upper triangle from the lower.
    for r in 0..m {
        for q in r + 1..m {
            out[r * m + q] = out[q * m + r];
        }
    }
    (out, m)
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector};

    use super::*;

    /// The sparse factorisation solves what a dense one solves, on a node graph whose
    /// elimination makes fill (a ring of cameras with a sensor node coupled to all).
    #[test]
    fn sparse_solve_matches_dense_with_fill() {
        // Nodes: 8 cameras of width 6 in a ring (each sees its two neighbours), one sensor of
        // width 3 coupled to every camera.
        let mut nodes = Vec::new();
        let mut off = 0;
        for _ in 0..8 {
            nodes.push((off, 6));
            off += 6;
        }
        nodes.push((off, 3));
        let reduced = off + 3;
        let points: Vec<Vec<usize>> =
            (0..8).map(|k| vec![nodes[k].0, nodes[(k + 1) % 8].0, nodes[8].0]).collect();
        let st = Structure::with_last(&nodes, reduced, &PointBlocks::of_offsets(&points), &[false; 9]);
        assert!(st.row.iter().map(Vec::len).sum::<usize>() > 16, "the ring makes fill: {:?}", st.row);
        // The size that the choice of the method counts with is the storage of this factor.
        let mut graph = CameraGraph::new(8, 1);
        (0..8).for_each(|k| graph.point(&[(k, 0), ((k + 1) % 8, 0)]));
        let stored: usize = (0..st.len()).map(|i| 8 * st.row_len(i) + 32 * (st.row[i].len() + 1)).sum();
        assert_eq!(graph.factor_bytes(6, 3), stored as u64);
        // A symmetric positive definite matrix with that pattern.
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut a = DMatrix::<f64>::zeros(reduced, reduced);
        for blocks in &points {
            let mut j = DMatrix::<f64>::zeros(4, reduced);
            for &o in blocks {
                let w = nodes.iter().find(|n| n.0 == o).map_or(0, |n| n.1);
                for r in 0..4 {
                    for k in 0..w {
                        j[(r, o + k)] = next();
                    }
                }
            }
            a += j.transpose() * &j;
        }
        for i in 0..reduced {
            a[(i, i)] += 1.0;
        }
        let b = DVector::from_fn(reduced, |_, _| next());
        let mut rows = Rows {
            values: (0..st.len()).map(|i| vec![0.0; st.row_len(i)]).collect(),
            rhs: (0..st.len()).map(|i| (0..st.width[i]).map(|r| b[st.offset[i] + r]).collect()).collect(),
        };
        for i in 0..st.len() {
            for c in st.row[i].iter().copied().chain([i]) {
                let at = st.block(i, c).unwrap_or(0);
                let wc = st.width[c];
                for r in 0..st.width[i] {
                    for q in 0..wc {
                        rows.values[i][at + r * wc + q] = a[(st.offset[i] + r, st.offset[c] + q)];
                    }
                }
            }
        }
        assert!(factor(&st, &mut rows));
        let x = solve(&st, &rows);
        let dense = a.clone().cholesky().map(|c| c.solve(&b)).unwrap_or_else(|| DVector::zeros(reduced));
        for i in 0..st.len() {
            for r in 0..st.width[i] {
                let d = (x[i][r] - dense[st.offset[i] + r]).abs();
                assert!(
                    d < 1e-10 * (1.0 + dense.amax()),
                    "node {i} row {r}: {} against {}",
                    x[i][r],
                    dense[st.offset[i] + r]
                );
            }
        }
    }

    /// The rows are the same bits whatever the memory of their later chunks (pxc-fmoc): a sensor
    /// of three chunks of points, formed at once and one chunk at a time.
    #[test]
    fn rows_do_not_depend_on_the_memory_of_their_chunks() {
        let nodes = [(0, 1), (1, 1), (2, 1)];
        let count = 2 * POINT_CHUNK + 100;
        let points: Vec<Vec<usize>> = (0..count).map(|p| vec![p % 2, 2]).collect();
        let blocks = PointBlocks::of_offsets(&points);
        let st = Structure::with_last(&nodes, 3, &blocks, &[false, false, true]);
        let e: Vec<f64> = (0..blocks.values).map(|k| 1.0 / (3 + k % 97) as f64).collect();
        let inverses: Vec<_> =
            (0..count).map(|p| Some(Matrix3::identity() * (1.0 / (1 + p % 7) as f64))).collect();
        let gp = vec![Vector3::new(0.3, -0.7, 0.1); count];
        let form = |most| {
            let rows = form_rows_within(&st, (&blocks, &e), &inverses, &gp, |_, v, _| v.fill(0.1), most);
            rows.values.into_iter().chain(rows.rhs).flatten().map(f64::to_bits).collect::<Vec<u64>>()
        };
        assert_eq!(form(0), form(usize::MAX));
    }

    /// The operations of the checks (pxc-o80) on a ring of cameras with two sensor nodes put
    /// last: the product, the factor and solve of the leading (camera) block, and the Schur
    /// complement onto the sensors, against dense algebra.
    #[test]
    fn camera_block_and_schur_tail_match_dense() {
        let mut nodes = Vec::new();
        let mut off = 0;
        for _ in 0..8 {
            nodes.push((off, 6));
            off += 6;
        }
        nodes.push((off, 4));
        nodes.push((off + 4, 2));
        let reduced = off + 6;
        // Each point: two neighbouring cameras and the sensor of the first (even cameras use
        // sensor 8, odd ones sensor 9).
        let points: Vec<Vec<usize>> = (0..8)
            .map(|k| vec![nodes[k].0, nodes[(k + 1) % 8].0, nodes[8 + k % 2].0, nodes[8 + (k + 1) % 2].0])
            .collect();
        let mut last = [false; 10];
        last[8] = true;
        last[9] = true;
        let st = Structure::with_last(&nodes, reduced, &PointBlocks::of_offsets(&points), &last);
        let count = 8;
        assert!(st.offset[count..].iter().all(|&o| o >= off), "the sensors are last: {:?}", st.offset);
        let mut seed = 3u64;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut a = DMatrix::<f64>::zeros(reduced, reduced);
        for blocks in &points {
            let mut j = DMatrix::<f64>::zeros(5, reduced);
            for &o in blocks {
                let w = nodes.iter().find(|n| n.0 == o).map_or(0, |n| n.1);
                for r in 0..5 {
                    for k in 0..w {
                        j[(r, o + k)] = next();
                    }
                }
            }
            a += j.transpose() * &j;
        }
        for i in 0..reduced {
            a[(i, i)] += 0.5;
        }
        let values: Vec<Vec<f64>> = (0..st.len())
            .map(|i| {
                let mut v = vec![0.0; st.row_len(i)];
                for c in st.row[i].iter().copied().chain([i]) {
                    let at = st.block(i, c).unwrap_or(0);
                    let wc = st.width[c];
                    for r in 0..st.width[i] {
                        for q in 0..wc {
                            v[at + r * wc + q] = a[(st.offset[i] + r, st.offset[c] + q)];
                        }
                    }
                }
                v
            })
            .collect();
        // The unknowns in position order, as indices of `a`.
        let index = |from: usize, to: usize| -> Vec<usize> {
            let mut out = Vec::new();
            for i in from..to {
                out.extend((0..st.width[i]).map(|r| st.offset[i] + r));
            }
            out
        };
        let (lead, tail) = (index(0, count), index(count, st.len()));
        let sub = |rows: &[usize], cols: &[usize]| {
            DMatrix::from_fn(rows.len(), cols.len(), |r, c| a[(rows[r], cols[c])])
        };
        let close = |x: f64, y: f64, what: &str| {
            assert!((x - y).abs() <= 1e-10 * (1.0 + y.abs()), "{what}: {x} against {y}");
        };
        // The product with the whole matrix.
        let all = index(0, st.len());
        let x: Vec<Vec<f64>> = (0..st.len()).map(|i| (0..st.width[i]).map(|_| next()).collect()).collect();
        let y = multiply_prefix(&st, &values, st.len(), &x);
        let xd = DVector::from_iterator(reduced, x.iter().flatten().copied());
        let yd = sub(&all, &all) * &xd;
        for (k, v) in y.iter().flatten().enumerate() {
            close(*v, yd[k], "product");
        }
        // The camera block: factor and solve.
        let mut f = values.clone();
        assert!(factor_prefix(&st, &mut f, count));
        let mut z: Vec<Vec<f64>> = x[..count].to_vec();
        solve_prefix(&st, &f, count, &mut z);
        let acc = sub(&lead, &lead);
        let xl = DVector::from_iterator(lead.len(), x[..count].iter().flatten().copied());
        let zd = acc.clone().cholesky().map(|c| c.solve(&xl)).unwrap_or_else(|| DVector::zeros(lead.len()));
        for (k, v) in z.iter().flatten().enumerate() {
            close(*v, zd[k], "camera solve");
        }
        // The Schur complement onto the sensors.
        let (m, n) = schur_tail(&st, &f, count);
        let act = sub(&lead, &tail);
        let dense = sub(&tail, &tail)
            - act.transpose() * acc.cholesky().map(|c| c.solve(&act)).unwrap_or(act.clone());
        assert_eq!(n, tail.len());
        for r in 0..n {
            for c in 0..n {
                close(m[r * n + c], dense[(r, c)], "Schur complement");
            }
        }
    }
}
