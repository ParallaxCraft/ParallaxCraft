//! The errors of one model over all ray correspondences of a pair, several at a time.
//!
//! Robust estimation spends most of its time here: each hypothesis is compared with every
//! correspondence. [`RayPairs`] holds the correspondences by component, in blocks of [`LANES`],
//! with what does not depend on the model worked out once, and the kernels run on the
//! processor's vector unit (`pulp`: AVX2, NEON, or one value at a time).
//!
//! The results are those of [`essential::epipolar_error`](crate::essential::epipolar_error),
//! [`essential::robust_cost`](crate::essential::robust_cost) and
//! [`homography::transfer_error_sq`](crate::homography::transfer_error_sq) bit for bit: the same
//! operations in the same order, no fused multiply-add, and sums over the correspondences in
//! their order.
//!
//! Two early ends leave the results as they are: [`RayPairs`] stops counting inliers when the
//! rest cannot reach the asked count, and stops a cost at the asked limit (its terms are never
//! negative, so it does not fall again).
//!
//! **The far test** (pxc-na5w) leaves them as they are too. Most hypotheses of robust estimation
//! are wrong, so most correspondences lie far outside the threshold, and there the square roots
//! and divisions of an error decide nothing. Before them, a test of the error's square in
//! products alone, with a margin past the rounding of the full form, shows a vector of
//! correspondences all outside: an epipolar error `|q| ÷ g` above the threshold when
//! `q² > g² θ² (1 + 10⁻¹²)`, where the full form rounds within a few units of 2⁻⁵³; a biweight
//! loss of exactly 1 from the same test at the loss's scale; a transfer error `cᵀ (J Jᵀ)⁻¹ c` at
//! least `|c|² ÷ tr(J Jᵀ)`, above the threshold when that is 1.01 θ² (a matrix the error accepts
//! has a condition below 10¹², so the full form is within 10⁻³ of its value). Such a vector
//! gives no inlier, a loss of 1 each, and no term of the normal equations, without the rest.

use std::ops::Deref;

use nalgebra::{Matrix3, Matrix3x2, SMatrix, SVector};
use pulp::{Simd, WithSimd};

use crate::essential::GRADIENT_LIMIT;
use crate::homography::SignedMap;
use crate::observation::{RayPair, skew, tangent_basis};
use crate::pixel::CONDITION_LIMIT;

/// The correspondences in one block: a whole number of every processor's vectors.
const LANES: usize = 8;

/// One value of each correspondence of a block.
type Column = [f64; LANES];

/// The relative margin of the far test of an epipolar error and of the biweight (see the module
/// text): far above the rounding of their full forms, a few units of 2⁻⁵³.
const FAR_MARGIN: f64 = 1e-12;
/// The far test of a transfer error: `|c|² ÷ tr(J Jᵀ)` at least this many times θ².
const TRANSFER_FAR: f64 = 1.01;

/// Up to [`LANES`] correspondences by component; NaN past the last one.
#[derive(Clone, Debug)]
struct Block {
    ray_a: [Column; 3],
    ray_b: [Column; 3],
    /// The derivatives of the rays, by column and row.
    d_a: [[Column; 3]; 2],
    d_b: [[Column; 3]; 2],
    /// The sum of the norms of the two derivatives.
    d_norm: Column,
    /// The tangent basis `T` of the ray in b by column, and `Tᵀ [ray]×` by row.
    tangent: [[Column; 3]; 2],
    turned: [[Column; 3]; 2],
}

const EMPTY: Block = Block {
    ray_a: [[f64::NAN; LANES]; 3],
    ray_b: [[f64::NAN; LANES]; 3],
    d_a: [[[f64::NAN; LANES]; 3]; 2],
    d_b: [[[f64::NAN; LANES]; 3]; 2],
    d_norm: [f64::NAN; LANES],
    tangent: [[[f64::NAN; LANES]; 3]; 2],
    turned: [[[f64::NAN; LANES]; 3]; 2],
};

/// The correspondences of a pair for robust estimation (see the module text). It reads as the
/// slice of them.
#[derive(Clone, Debug)]
pub struct RayPairs {
    pairs: Vec<RayPair>,
    blocks: Vec<Block>,
}

impl Deref for RayPairs {
    type Target = [RayPair];
    fn deref(&self) -> &[RayPair] {
        &self.pairs
    }
}

impl From<Vec<RayPair>> for RayPairs {
    fn from(pairs: Vec<RayPair>) -> Self {
        let blocks = pairs.chunks(LANES).map(Block::of).collect();
        Self { pairs, blocks }
    }
}

impl Block {
    fn of(pairs: &[RayPair]) -> Self {
        let mut out = EMPTY;
        let by_column = |to: &mut [[Column; 3]; 2], lane: usize, m: &Matrix3x2<f64>| {
            for (c, column) in to.iter_mut().enumerate() {
                for (r, v) in column.iter_mut().enumerate() {
                    v[lane] = m[(r, c)];
                }
            }
        };
        for (lane, p) in pairs.iter().enumerate() {
            for k in 0..3 {
                out.ray_a[k][lane] = p.a.ray[k];
                out.ray_b[k][lane] = p.b.ray[k];
            }
            by_column(&mut out.d_a, lane, &p.a.d_pixel);
            by_column(&mut out.d_b, lane, &p.b.d_pixel);
            out.d_norm[lane] = p.a.d_pixel.norm() + p.b.d_pixel.norm();
            let t = tangent_basis(&p.b.ray);
            by_column(&mut out.tangent, lane, &t);
            by_column(&mut out.turned, lane, &(t.transpose() * skew(&p.b.ray)).transpose());
        }
        out
    }
}

impl RayPairs {
    /// The correspondences whose epipolar error under `e` is at most `threshold`, ascending;
    /// `None` when they are fewer than `at_least`.
    pub fn epipolar_inliers(&self, e: &Matrix3<f64>, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        let far = far_square(threshold, 1.0 + FAR_MARGIN);
        let kernel = EpipolarError { e: rows(e), limit: GRADIENT_LIMIT, norm: e.norm(), far };
        pulp::Arch::new().dispatch(Within { pairs: self, kernel, threshold, at_least })
    }

    /// The correspondences whose transfer error under `map` is at most `threshold`, ascending;
    /// `None` when they are fewer than `at_least`.
    pub fn transfer_inliers(&self, map: &SignedMap, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        let kernel = TransferError { m: rows(&map.signed()), far: far_square(threshold, TRANSFER_FAR) };
        pulp::Arch::new().dispatch(Within { pairs: self, kernel, threshold, at_least })
    }

    /// The sum of the biweight losses of the epipolar errors
    /// ([`essential::robust_cost`](crate::essential::robust_cost)); `None` when it is not less
    /// than `below`.
    pub(crate) fn biweight_below(&self, e: &Matrix3<f64>, threshold: f64, below: f64) -> Option<f64> {
        let kernel = Biweight::new(e, threshold);
        pulp::Arch::new().dispatch(SumBelow { pairs: self, kernel, below })
    }

    /// The normal equations `(Σ w j jᵀ, Σ w r j)` of the epipolar errors `r` of `e` over moves of
    /// `e` along `d`, with `j = ∂r/∂d` and the weights `w` of the biweight at `threshold`.
    pub(crate) fn biweight_normal(
        &self,
        e: &Matrix3<f64>,
        d: &[Matrix3<f64>; MOVES],
        threshold: f64,
    ) -> (SMatrix<f64, MOVES, MOVES>, SVector<f64, MOVES>) {
        let of = Biweight::new(e, threshold);
        let sums = pulp::Arch::new().dispatch(Normal { pairs: self, of, d: d.each_ref().map(rows) });
        let mut jtj = SMatrix::<f64, MOVES, MOVES>::zeros();
        let mut jtr = SVector::<f64, MOVES>::zeros();
        let mut sums = sums.into_iter();
        for r in 0..MOVES {
            for (c, sum) in (0..=r).zip(&mut sums) {
                (jtj[(r, c)], jtj[(c, r)]) = (sum, sum);
            }
        }
        for (to, sum) in jtr.iter_mut().zip(sums) {
            *to = sum;
        }
        (jtj, jtr)
    }
}

fn rows(m: &Matrix3<f64>) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]))
}

/// The bound of a far test, `θ² · factor`; NaN (no vector is ever far) for a threshold that is
/// not finite, where the full forms can give an infinite error that still counts.
fn far_square(threshold: f64, factor: f64) -> f64 {
    if threshold.is_finite() { threshold * threshold * factor } else { f64::NAN }
}

/// Every lane of a mask holds.
#[inline(always)]
fn all<S: Simd>(simd: S, mask: S::m64s) -> bool {
    simd.first_true_m64s(simd.not_m64s(mask)) == S::F64_LANES
}

/// One value for each correspondence of a vector.
trait Kernel {
    fn values<S: Simd>(&self, simd: S, block: &Block, part: usize) -> S::f64s;
}

/// The values of a kernel over a block.
#[inline(always)]
fn values<S: Simd, K: Kernel>(simd: S, kernel: &K, block: &Block) -> Column {
    let mut out = [0.0; LANES];
    let (parts, _) = S::as_mut_simd_f64s(&mut out);
    for (part, v) in parts.iter_mut().enumerate() {
        *v = kernel.values(simd, block, part);
    }
    out
}

/// The correspondences whose value is at most the threshold.
struct Within<'a, K> {
    pairs: &'a RayPairs,
    kernel: K,
    threshold: f64,
    at_least: usize,
}

impl<K: Kernel> WithSimd for Within<'_, K> {
    type Output = Option<Vec<usize>>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let n = self.pairs.pairs.len();
        let mut set = Vec::with_capacity(n);
        for (b, block) in self.pairs.blocks.iter().enumerate() {
            let first = b * LANES;
            if set.len() + (n - first) < self.at_least {
                return None;
            }
            let errors = values(simd, &self.kernel, block);
            // Every lane writes its index and only an inlier moves on: no branch to mispredict.
            // The lanes past the last correspondence are NaN, so never inliers.
            let (mut found, mut count) = ([0usize; LANES], 0);
            for (lane, e) in errors.iter().enumerate() {
                found[count % LANES] = first + lane;
                count += usize::from(*e <= self.threshold);
            }
            set.extend_from_slice(&found[..count]);
        }
        (set.len() >= self.at_least).then_some(set)
    }
}

/// The sum of the values (none negative), while it is less than a limit.
struct SumBelow<'a, K> {
    pairs: &'a RayPairs,
    kernel: K,
    below: f64,
}

impl<K: Kernel> WithSimd for SumBelow<'_, K> {
    type Output = Option<f64>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let n = self.pairs.pairs.len();
        let mut sum = 0.0;
        for (b, block) in self.pairs.blocks.iter().enumerate() {
            let terms = values(simd, &self.kernel, block);
            for t in terms.iter().take(n - b * LANES) {
                sum += t;
            }
            if sum >= self.below {
                return None;
            }
        }
        (sum < self.below).then_some(sum)
    }
}

/// The degrees of freedom of an essential matrix.
const MOVES: usize = 5;
/// The sums of the normal equations: the lower triangle by row, then the right-hand side.
const SUMS: usize = MOVES * (MOVES + 1) / 2 + MOVES;

/// The sums of [`RayPairs::biweight_normal`].
struct Normal<'a> {
    pairs: &'a RayPairs,
    of: Biweight,
    d: [[[f64; 3]; 3]; MOVES],
}

impl WithSimd for Normal<'_> {
    type Output = [f64; SUMS];

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut sums = [0.0; SUMS];
        for block in &self.pairs.blocks {
            let mut terms = [[0.0; LANES]; SUMS];
            let mut any = false;
            for part in 0..LANES / S::F64_LANES {
                any |= self.terms(simd, block, part, &mut terms);
            }
            // A block of far correspondences adds only zeros, which change no sum: a sum starts
            // at +0 and is never −0 (x + (−x) rounds to +0), and s + 0 = s.
            if !any {
                continue;
            }
            // In the order of the correspondences. Those without a weight, and the lanes past
            // the last one, add zeros.
            for lane in 0..LANES {
                for (sum, t) in sums.iter_mut().zip(&terms) {
                    *sum += t[lane];
                }
            }
        }
        sums
    }
}

impl Normal<'_> {
    /// Writes the terms of vector `part` of a block; false (and nothing written) when all its
    /// correspondences are far.
    #[inline(always)]
    fn terms<S: Simd>(&self, simd: S, block: &Block, part: usize, out: &mut [Column; SUMS]) -> bool {
        let constraint = constraint(simd, &self.of.e, block, part);
        if self.of.far(simd, &constraint) {
            return false;
        }
        let at = constraint.with_length(simd);
        let (u, inside) = self.of.share(simd, &at, block, part);
        let (a, b) = (load3::<S>(&block.ray_a, part), load3::<S>(&block.ray_b, part));
        let cube = simd.mul_f64s(simd.mul_f64s(at.g, at.g), at.g);
        let mut j = [simd.splat_f64s(0.0); MOVES];
        for (j, d) in j.iter_mut().zip(&self.d) {
            let db = apply(simd, d, a);
            let dga = by_d(simd, apply_left(simd, b, d), &block.d_a, part);
            let dgb = by_d(simd, db, &block.d_b, part);
            let turn = simd.add_f64s(dot2(simd, at.ga, dga), dot2(simd, at.gb, dgb));
            *j = simd.sub_f64s(
                simd.div_f64s(dot3(simd, b, db), at.g),
                simd.div_f64s(simd.mul_f64s(at.q, turn), cube),
            );
        }
        let v = simd.sub_f64s(simd.splat_f64s(1.0), u);
        let w = simd.mul_f64s(v, v);
        let residual = simd.div_f64s(simd.mul_f64s(w, at.q), at.g);
        let mut out = out.iter_mut();
        for r in 0..MOVES {
            let wj = simd.mul_f64s(w, j[r]);
            for (c, to) in (0..=r).zip(&mut out) {
                store(simd, to, part, inside, simd.mul_f64s(wj, j[c]));
            }
        }
        for (j, to) in j.iter().zip(out) {
            store(simd, to, part, inside, simd.mul_f64s(residual, *j));
        }
        true
    }
}

/// Stores `v` as vector `part` of a column, 0 where `inside` does not hold.
#[inline(always)]
fn store<S: Simd>(simd: S, to: &mut Column, part: usize, inside: S::m64s, v: S::f64s) {
    S::as_mut_simd_f64s(to).0[part] = simd.select_f64s(inside, v, simd.splat_f64s(0.0));
}

/// Vector `part` of a column.
#[inline(always)]
fn load<S: Simd>(column: &Column, part: usize) -> S::f64s {
    S::as_simd_f64s(column).0[part]
}

#[inline(always)]
fn load3<S: Simd>(columns: &[Column; 3], part: usize) -> [S::f64s; 3] {
    [load::<S>(&columns[0], part), load::<S>(&columns[1], part), load::<S>(&columns[2], part)]
}

#[inline(always)]
fn splat3<S: Simd>(simd: S, v: [f64; 3]) -> [S::f64s; 3] {
    [simd.splat_f64s(v[0]), simd.splat_f64s(v[1]), simd.splat_f64s(v[2])]
}

/// `a₀ b₀ + a₁ b₁`.
#[inline(always)]
fn dot2<S: Simd>(simd: S, a: [S::f64s; 2], b: [S::f64s; 2]) -> S::f64s {
    simd.add_f64s(simd.mul_f64s(a[0], b[0]), simd.mul_f64s(a[1], b[1]))
}

/// `(a₀ b₀ + a₁ b₁) + a₂ b₂`.
#[inline(always)]
fn dot3<S: Simd>(simd: S, a: [S::f64s; 3], b: [S::f64s; 3]) -> S::f64s {
    simd.add_f64s(dot2(simd, [a[0], a[1]], [b[0], b[1]]), simd.mul_f64s(a[2], b[2]))
}

/// The product of a matrix given by its rows and a column vector.
#[inline(always)]
fn apply<S: Simd>(simd: S, m: &[[f64; 3]; 3], v: [S::f64s; 3]) -> [S::f64s; 3] {
    [dot3(simd, splat3(simd, m[0]), v), dot3(simd, splat3(simd, m[1]), v), dot3(simd, splat3(simd, m[2]), v)]
}

/// The product of a row vector and a matrix given by its rows.
#[inline(always)]
fn apply_left<S: Simd>(simd: S, v: [S::f64s; 3], m: &[[f64; 3]; 3]) -> [S::f64s; 3] {
    [
        dot3(simd, v, splat3(simd, [m[0][0], m[1][0], m[2][0]])),
        dot3(simd, v, splat3(simd, [m[0][1], m[1][1], m[2][1]])),
        dot3(simd, v, splat3(simd, [m[0][2], m[1][2], m[2][2]])),
    ]
}

/// The product of a row vector and the derivative of a ray.
#[inline(always)]
fn by_d<S: Simd>(simd: S, v: [S::f64s; 3], d: &[[Column; 3]; 2], part: usize) -> [S::f64s; 2] {
    [dot3(simd, v, load3::<S>(&d[0], part)), dot3(simd, v, load3::<S>(&d[1], part))]
}

/// The epipolar constraint `q = b_bᵀ E b_a`, its gradients with respect to the pixel of a and
/// of b, and the square and the length of both together.
struct Epipolar<S: Simd> {
    q: S::f64s,
    ga: [S::f64s; 2],
    gb: [S::f64s; 2],
    square: S::f64s,
    g: S::f64s,
}

/// [`Epipolar`] before the length of the gradient.
struct Constraint<S: Simd> {
    q: S::f64s,
    ga: [S::f64s; 2],
    gb: [S::f64s; 2],
    square: S::f64s,
}

impl<S: Simd> Constraint<S> {
    #[inline(always)]
    fn with_length(self, simd: S) -> Epipolar<S> {
        let Constraint { q, ga, gb, square } = self;
        Epipolar { q, ga, gb, square, g: simd.sqrt_f64s(square) }
    }

    /// Every correspondence of the vector has `q² > g² · far` (a NaN `far`: none).
    #[inline(always)]
    fn far(&self, simd: S, far: f64) -> bool {
        all(
            simd,
            simd.greater_than_f64s(
                simd.mul_f64s(self.q, self.q),
                simd.mul_f64s(self.square, simd.splat_f64s(far)),
            ),
        )
    }
}

#[inline(always)]
fn constraint<S: Simd>(simd: S, e: &[[f64; 3]; 3], block: &Block, part: usize) -> Constraint<S> {
    let (a, b) = (load3::<S>(&block.ray_a, part), load3::<S>(&block.ray_b, part));
    let eb = apply(simd, e, a);
    let ga = by_d(simd, apply_left(simd, b, e), &block.d_a, part);
    let gb = by_d(simd, eb, &block.d_b, part);
    let square = simd.add_f64s(dot2(simd, ga, ga), dot2(simd, gb, gb));
    Constraint { q: dot3(simd, b, eb), ga, gb, square }
}

/// The epipolar error in pixels; NaN where there is none. +∞ for a vector of correspondences
/// whose errors are all above the threshold of `far` ([`far_square`]).
struct EpipolarError {
    e: [[f64; 3]; 3],
    limit: f64,
    norm: f64,
    far: f64,
}

impl Kernel for EpipolarError {
    #[inline(always)]
    fn values<S: Simd>(&self, simd: S, block: &Block, part: usize) -> S::f64s {
        let constraint = constraint(simd, &self.e, block, part);
        if constraint.far(simd, self.far) {
            return simd.splat_f64s(f64::INFINITY);
        }
        let Epipolar { q, square, g, .. } = constraint.with_length(simd);
        let scale = simd.mul_f64s(simd.splat_f64s(self.norm), load::<S>(&block.d_norm, part));
        let flat = simd.less_than_or_equal_f64s(g, simd.mul_f64s(simd.splat_f64s(self.limit), scale));
        let error = simd.div_f64s(simd.abs_f64s(q), g);
        let nan = simd.splat_f64s(f64::NAN);
        // An infinite gradient has no error; a q that is not finite gives none by itself.
        let finite = simd.less_than_f64s(square, simd.splat_f64s(f64::INFINITY));
        simd.select_f64s(flat, nan, simd.select_f64s(finite, error, nan))
    }
}

/// Tukey's biweight loss of the epipolar error: 1 where there is none.
struct Biweight {
    e: [[f64; 3]; 3],
    norm: f64,
    c2: f64,
    /// The bound of the far test ([`far_square`]).
    far: f64,
}

impl Biweight {
    fn new(e: &Matrix3<f64>, threshold: f64) -> Self {
        Biweight {
            e: rows(e),
            norm: e.norm(),
            c2: threshold * threshold,
            far: far_square(threshold, 1.0 + FAR_MARGIN),
        }
    }

    /// Every correspondence of the vector has a loss of exactly 1 (see the module text).
    #[inline(always)]
    fn far<S: Simd>(&self, simd: S, constraint: &Constraint<S>) -> bool {
        constraint.far(simd, self.far)
    }

    /// The square of the error as a share of the squared threshold, and where it counts: there
    /// is an error and it is below the threshold.
    #[inline(always)]
    fn share<S: Simd>(&self, simd: S, at: &Epipolar<S>, block: &Block, part: usize) -> (S::f64s, S::m64s) {
        let scale = simd.mul_f64s(simd.splat_f64s(self.norm), load::<S>(&block.d_norm, part));
        let steep = simd.less_than_f64s(simd.mul_f64s(simd.splat_f64s(GRADIENT_LIMIT), scale), at.g);
        let finite = simd.less_than_f64s(simd.abs_f64s(at.q), simd.splat_f64s(f64::INFINITY));
        let c2 = simd.mul_f64s(simd.mul_f64s(at.g, at.g), simd.splat_f64s(self.c2));
        let u = simd.div_f64s(simd.mul_f64s(at.q, at.q), c2);
        let below = simd.less_than_f64s(u, simd.splat_f64s(1.0));
        (u, simd.and_m64s(simd.and_m64s(steep, finite), below))
    }
}

impl Kernel for Biweight {
    #[inline(always)]
    fn values<S: Simd>(&self, simd: S, block: &Block, part: usize) -> S::f64s {
        let one = simd.splat_f64s(1.0);
        let constraint = constraint(simd, &self.e, block, part);
        if self.far(simd, &constraint) {
            return one;
        }
        let at = constraint.with_length(simd);
        let (u, inside) = self.share(simd, &at, block, part);
        let v = simd.sub_f64s(one, simd.select_f64s(inside, u, one));
        simd.sub_f64s(one, simd.mul_f64s(simd.mul_f64s(v, v), v))
    }
}

/// The transfer error of a signed map in pixels; NaN where there is none.
/// +∞ for a vector of correspondences whose errors are all above the threshold of `far`
/// ([`far_square`]).
struct TransferError {
    m: [[f64; 3]; 3],
    far: f64,
}

impl Kernel for TransferError {
    #[inline(always)]
    fn values<S: Simd>(&self, simd: S, block: &Block, part: usize) -> S::f64s {
        let (a, b) = (load3::<S>(&block.ray_a, part), load3::<S>(&block.ray_b, part));
        let h = apply(simd, &self.m, a);
        let along = dot3(simd, b, h);
        let cross = cross3(simd, b, h);
        let (d_a, d_b) = (
            [load3::<S>(&block.d_a[0], part), load3::<S>(&block.d_a[1], part)],
            [load3::<S>(&block.d_b[0], part), load3::<S>(&block.d_b[1], part)],
        );
        // The constraint and its derivative, one row for each tangent of the ray in b. The
        // derivative on the side of b has the other sign in `transfer`; only its products count.
        let t = [load3::<S>(&block.tangent[0], part), load3::<S>(&block.tangent[1], part)];
        let turned = [load3::<S>(&block.turned[0], part), load3::<S>(&block.turned[1], part)];
        let c = [dot3(simd, t[0], cross), dot3(simd, t[1], cross)];
        let left = [apply_left(simd, turned[0], &self.m), apply_left(simd, turned[1], &self.m)];
        // tᵀ [h]× is t × h.
        let right = [cross3(simd, t[0], h), cross3(simd, t[1], h)];
        let j0 = [
            dot3(simd, left[0], d_a[0]),
            dot3(simd, left[0], d_a[1]),
            dot3(simd, right[0], d_b[0]),
            dot3(simd, right[0], d_b[1]),
        ];
        let j1 = [
            dot3(simd, left[1], d_a[0]),
            dot3(simd, left[1], d_a[1]),
            dot3(simd, right[1], d_b[0]),
            dot3(simd, right[1], d_b[1]),
        ];
        // cᵀ (J Jᵀ)⁻¹ c.
        let (m00, m11) = (dot4(simd, j0, j0), dot4(simd, j1, j1));
        let trace = simd.add_f64s(m00, m11);
        // The far test: the error is at least |c|² ÷ tr(J Jᵀ).
        if all(
            simd,
            simd.greater_than_f64s(dot2(simd, c, c), simd.mul_f64s(trace, simd.splat_f64s(self.far))),
        ) {
            return simd.splat_f64s(f64::INFINITY);
        }
        let m01 = dot4(simd, j0, j1);
        let det = simd.sub_f64s(simd.mul_f64s(m00, m11), simd.mul_f64s(m01, m01));
        let least = simd.mul_f64s(simd.mul_f64s(simd.splat_f64s(CONDITION_LIMIT), trace), trace);
        let (i00, i11) = (simd.div_f64s(m11, det), simd.div_f64s(m00, det));
        let i01 = simd.div_f64s(simd.neg_f64s(m01), det);
        let e = dot2(simd, [dot2(simd, c, [i00, i01]), dot2(simd, c, [i01, i11])], c);
        let zero = simd.splat_f64s(0.0);
        let valid = simd.and_m64s(
            simd.and_m64s(simd.less_than_f64s(zero, along), simd.less_than_f64s(zero, trace)),
            simd.and_m64s(
                simd.less_than_f64s(least, det),
                simd.less_than_f64s(simd.abs_f64s(e), simd.splat_f64s(f64::INFINITY)),
            ),
        );
        let error = simd.sqrt_f64s(simd.select_f64s(simd.less_than_f64s(zero, e), e, zero));
        simd.select_f64s(valid, error, simd.splat_f64s(f64::NAN))
    }
}

/// `a × b`.
#[inline(always)]
fn cross3<S: Simd>(simd: S, a: [S::f64s; 3], b: [S::f64s; 3]) -> [S::f64s; 3] {
    [
        simd.sub_f64s(simd.mul_f64s(a[1], b[2]), simd.mul_f64s(a[2], b[1])),
        simd.sub_f64s(simd.mul_f64s(a[2], b[0]), simd.mul_f64s(a[0], b[2])),
        simd.sub_f64s(simd.mul_f64s(a[0], b[1]), simd.mul_f64s(a[1], b[0])),
    ]
}

/// `((a₀ b₀ + a₁ b₁) + a₂ b₂) + a₃ b₃`.
#[inline(always)]
fn dot4<S: Simd>(simd: S, a: [S::f64s; 4], b: [S::f64s; 4]) -> S::f64s {
    simd.add_f64s(dot3(simd, [a[0], a[1], a[2]], [b[0], b[1], b[2]]), simd.mul_f64s(a[3], b[3]))
}

#[cfg(test)]
mod tests {
    use nalgebra::{Rotation3, Vector3};

    use super::*;
    use crate::essential::pinhole_pair;
    use crate::sample::Sampler;

    struct FarVectors<'a> {
        pairs: &'a RayPairs,
        e: [[f64; 3]; 3],
        far: f64,
    }

    impl WithSimd for FarVectors<'_> {
        type Output = usize;
        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> usize {
            let parts = LANES / S::F64_LANES;
            (0..self.pairs.blocks.len() * parts)
                .filter(|k| {
                    constraint(simd, &self.e, &self.pairs.blocks[k / parts], k % parts).far(simd, self.far)
                })
                .count()
        }
    }

    /// The far test (pxc-na5w) changes no bit of any result: the inliers of the epipolar and the
    /// transfer error, the robust cost, and the normal equations are those of the full forms
    /// (the far test off), on a scene with 60 % wrong correspondences, for hypotheses from the
    /// true one to far off, thresholds from 0.3 to 50 pixels and at errors of the hypotheses,
    /// and a threshold that is not finite.
    /// It is taken on part of the vectors.
    #[test]
    fn the_far_test_changes_no_result() {
        let mut rng = Sampler::new(5);
        let mut uniform =
            |lo: f64, hi: f64| lo + (hi - lo) * (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let (r, t) =
            (Rotation3::new(Vector3::new(0.05, -0.1, 0.02)).into_inner(), Vector3::new(1.0, 0.1, 0.05));
        let mut pairs = Vec::new();
        while pairs.len() < 203 {
            let z = uniform(3.0, 9.0);
            let x = Vector3::new(uniform(-0.6, 0.6) * z, uniform(-0.45, 0.45) * z, z);
            pairs.extend(pinhole_pair(&x, &r, &t.normalize(), 1000.0));
        }
        for i in (0..200).filter(|i| i % 5 < 3) {
            pairs.swap(i, 202 - i);
            (pairs[i].a, pairs[202 - i].a) = (pairs[202 - i].a, pairs[i].a);
        }
        let lanes = RayPairs::from(pairs);
        let (mut far_vectors, mut all_vectors) = (0, 0);
        for k in 0..24 {
            let off = 0.002 * k as f64;
            let turn = Rotation3::new(Vector3::new(off, -0.5 * off, 0.3 * off)).into_inner();
            let e = skew(&(t + Vector3::new(0.0, off, -off)).normalize()) * turn * r;
            let e = e / e.norm();
            let map = SignedMap { matrix: turn * r, sign: 1.0 };
            let d: [Matrix3<f64>; MOVES] =
                std::array::from_fn(|m| skew(&Vector3::new(1.0, m as f64, 0.5)) * r);
            // Fixed thresholds, and thresholds at errors of the hypotheses themselves.
            let own = lanes.iter().step_by(7).flat_map(|p| {
                [
                    crate::essential::epipolar_error(&e, p),
                    crate::homography::transfer_error_sq(&map, p).map(f64::sqrt),
                ]
            });
            let fixed = [0.3, 1.0, 3.0, 10.0, 50.0, f64::INFINITY];
            for threshold in fixed.into_iter().chain(own.flatten()) {
                let both = |far: bool| {
                    let factor = |f: f64| if far { far_square(threshold, f) } else { f64::NAN };
                    let epipolar = EpipolarError {
                        e: rows(&e),
                        limit: GRADIENT_LIMIT,
                        norm: e.norm(),
                        far: factor(1.0 + FAR_MARGIN),
                    };
                    let transfer = TransferError { m: rows(&map.signed()), far: factor(TRANSFER_FAR) };
                    let of = || Biweight { far: factor(1.0 + FAR_MARGIN), ..Biweight::new(&e, threshold) };
                    let arch = pulp::Arch::new();
                    (
                        arch.dispatch(Within { pairs: &lanes, kernel: epipolar, threshold, at_least: 0 }),
                        arch.dispatch(Within { pairs: &lanes, kernel: transfer, threshold, at_least: 0 }),
                        arch.dispatch(SumBelow { pairs: &lanes, kernel: of(), below: f64::INFINITY })
                            .map(f64::to_bits),
                        arch.dispatch(Normal { pairs: &lanes, of: of(), d: d.each_ref().map(rows) })
                            .map(f64::to_bits),
                    )
                };
                assert_eq!(both(true), both(false), "hypothesis {k}, threshold {threshold}");
                let far = far_square(threshold, 1.0 + FAR_MARGIN);
                far_vectors += pulp::Arch::new().dispatch(FarVectors { pairs: &lanes, e: rows(&e), far });
                all_vectors +=
                    pulp::Arch::new().dispatch(FarVectors { pairs: &lanes, e: rows(&e), far: 0.0 });
            }
        }
        assert!(
            far_vectors > all_vectors / 10 && far_vectors < all_vectors,
            "{far_vectors} of {all_vectors}"
        );
    }
}
