//! A dense Cholesky factorisation whose work is in matrix products (pxc-8qf8): recursive, by
//! halves, so that most of its arithmetic is the products `C −= A Bᵀ` of the halves, and those
//! products can run on another device ([`Products`]: plain `f64` on the CPU threads, or the
//! emulated `f64` products of [`crate::ozaki`] on a GPU). The leaves (at most [`LEAF`] unknowns)
//! and the triangular leaves run on the CPU.
//!
//! For the dense trailing part of a reduced camera system (the near-dense system of a set whose
//! photos see each other widely): the measure of pxc-8qf8 weighs it against the block-sparse
//! factorisation of [`crate::sparse`].

use rayon::prelude::*;

/// The largest block factored or solved without a product.
pub const LEAF: usize = 128;

/// The products of the factorisation.
pub trait Products {
    /// `C = A Bᵀ`: `a` is `m × k`, `b` is `n × k`, row-major; `C` is `m × n`, row-major.
    fn product(&self, a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Option<Vec<f64>>;
}

/// The plain `f64` products on the CPU threads: blocks of four rows of `C` in parallel, each
/// block against the rows of `B` four at a time (sixteen sums kept in registers, each over `k` in
/// order), so that every entry is one sum in a fixed order and no value depends on the thread
/// count.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuProducts;

/// The sum `Σ x_l y_l` in `l` order.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0.0, |s, (a, b)| s + a * b)
}

/// Rows `a[0..ra]` against rows `b[0..rb]` (at most four each, `k` long), the sums in `l` order.
fn block4(a: [&[f64]; 4], b: [&[f64]; 4], k: usize) -> [[f64; 4]; 4] {
    let mut s = [[0.0f64; 4]; 4];
    for l in 0..k {
        let x = [a[0][l], a[1][l], a[2][l], a[3][l]];
        let y = [b[0][l], b[1][l], b[2][l], b[3][l]];
        for (sr, xr) in s.iter_mut().zip(x) {
            for (sv, yv) in sr.iter_mut().zip(y) {
                *sv += xr * yv;
            }
        }
    }
    s
}

impl Products for CpuProducts {
    fn product(&self, a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Option<Vec<f64>> {
        let mut c = vec![0.0; m * n];
        if n == 0 || k == 0 {
            return Some(c);
        }
        // Rows of B in groups that fit a core's cache next to four rows of A.
        let group = (32_768 / k.max(1)).clamp(4, 256) / 4 * 4;
        c.par_chunks_mut(4 * n).enumerate().for_each(|(blk, out)| {
            let i0 = blk * 4;
            let ra = (m - i0).min(4);
            let row_a = |r: usize| &a[(i0 + r.min(ra - 1)) * k..(i0 + r.min(ra - 1) + 1) * k];
            let rows_a = [row_a(0), row_a(1), row_a(2), row_a(3)];
            for g0 in (0..n).step_by(group) {
                for j0 in (g0..(g0 + group).min(n)).step_by(4) {
                    let rb = (n - j0).min(4);
                    if ra < 4 || rb < 4 {
                        for r in 0..ra {
                            for q in 0..rb {
                                out[r * n + j0 + q] = dot(rows_a[r], &b[(j0 + q) * k..(j0 + q + 1) * k]);
                            }
                        }
                        continue;
                    }
                    let row_b = |q: usize| &b[(j0 + q) * k..(j0 + q + 1) * k];
                    let s = block4(rows_a, [row_b(0), row_b(1), row_b(2), row_b(3)], k);
                    for (r, sr) in s.iter().enumerate() {
                        out[r * n + j0..r * n + j0 + 4].copy_from_slice(sr);
                    }
                }
            }
        });
        Some(c)
    }
}

/// A row-major square matrix of order `n` (only the lower triangle is read and written).
#[derive(Clone, Debug)]
pub struct Dense {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Dense {
    /// The block of rows `r0..r0 + rows` and columns `c0..c0 + cols`, row-major.
    fn block(&self, (r0, rows): (usize, usize), (c0, cols): (usize, usize)) -> Vec<f64> {
        let mut out = Vec::with_capacity(rows * cols);
        for r in r0..r0 + rows {
            out.extend_from_slice(&self.a[r * self.n + c0..r * self.n + c0 + cols]);
        }
        out
    }

    fn put(&mut self, (r0, rows): (usize, usize), (c0, cols): (usize, usize), v: &[f64]) {
        for (k, r) in (r0..r0 + rows).enumerate() {
            self.a[r * self.n + c0..r * self.n + c0 + cols].copy_from_slice(&v[k * cols..(k + 1) * cols]);
        }
    }

    /// Subtracts `v` (rows × cols) from the block; with `lower`, only where column ≤ row (a
    /// diagonal block).
    fn subtract(&mut self, (r0, rows): (usize, usize), (c0, cols): (usize, usize), v: &[f64], lower: bool) {
        let n = self.n;
        self.a[r0 * n..(r0 + rows) * n].par_chunks_mut(n).enumerate().for_each(|(k, row)| {
            let end = if lower { (k + 1).min(cols) } else { cols };
            for (d, s) in row[c0..c0 + end].iter_mut().zip(&v[k * cols..k * cols + end]) {
                *d -= s;
            }
        });
    }
}

/// Factors `m` in place (`L Lᵀ`, the lower triangle); `None` when it is not positive definite
/// or a product failed.
pub fn factor(m: &mut Dense, products: &dyn Products) -> Option<()> {
    let n = m.n;
    factor_block(m, 0, n, products)
}

fn factor_block(m: &mut Dense, r0: usize, n: usize, products: &dyn Products) -> Option<()> {
    if n <= LEAF {
        return leaf_factor(m, r0, n);
    }
    let n1 = n / 2;
    let n2 = n - n1;
    factor_block(m, r0, n1, products)?;
    // L21 = A21 L11⁻ᵀ.
    let l11 = m.block((r0, n1), (r0, n1));
    let mut x = m.block((r0 + n1, n2), (r0, n1));
    solve_right(&mut x, n2, &l11, n1, products)?;
    m.put((r0 + n1, n2), (r0, n1), &x);
    // A22 −= L21 L21ᵀ.
    let p = products.product(&x, &x, n2, n2, n1)?;
    m.subtract((r0 + n1, n2), (r0 + n1, n2), &p, true);
    factor_block(m, r0 + n1, n2, products)
}

fn leaf_factor(m: &mut Dense, r0: usize, n: usize) -> Option<()> {
    let w = m.n;
    for j in r0..r0 + n {
        let mut d = m.a[j * w + j];
        for k in r0..j {
            d -= m.a[j * w + k] * m.a[j * w + k];
        }
        if d <= 0.0 || !d.is_finite() {
            return None;
        }
        let d = d.sqrt();
        m.a[j * w + j] = d;
        for i in j + 1..r0 + n {
            let mut s = m.a[i * w + j];
            for k in r0..j {
                s -= m.a[i * w + k] * m.a[j * w + k];
            }
            m.a[i * w + j] = s / d;
        }
    }
    Some(())
}

/// `X ← X L⁻ᵀ` for `x` (`rows × n`, row-major) and the lower triangular `l` (`n × n`,
/// row-major): recursive by halves of `L`, the coupling by a product.
fn solve_right(x: &mut [f64], rows: usize, l: &[f64], n: usize, products: &dyn Products) -> Option<()> {
    if n <= LEAF {
        x.par_chunks_mut(n).for_each(|r| {
            for q in 0..n {
                let mut s = r[q];
                for k in 0..q {
                    s -= r[k] * l[q * n + k];
                }
                r[q] = s / l[q * n + q];
            }
        });
        return Some(());
    }
    let na = n / 2;
    let nc = n - na;
    let sub = |r0: usize, rr: usize, c0: usize, cc: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(rr * cc);
        for r in r0..r0 + rr {
            out.extend_from_slice(&l[r * n + c0..r * n + c0 + cc]);
        }
        out
    };
    let cols = |x: &[f64], c0: usize, cc: usize| -> Vec<f64> {
        let mut out = Vec::with_capacity(rows * cc);
        for r in 0..rows {
            out.extend_from_slice(&x[r * n + c0..r * n + c0 + cc]);
        }
        out
    };
    let (la, lb, lc) = (sub(0, na, 0, na), sub(na, nc, 0, na), sub(na, nc, na, nc));
    let mut x1 = cols(x, 0, na);
    solve_right(&mut x1, rows, &la, na, products)?;
    let p = products.product(&x1, &lb, rows, nc, na)?;
    let mut x2 = cols(x, na, nc);
    for (d, s) in x2.iter_mut().zip(&p) {
        *d -= s;
    }
    solve_right(&mut x2, rows, &lc, nc, products)?;
    for r in 0..rows {
        x[r * n..r * n + na].copy_from_slice(&x1[r * na..(r + 1) * na]);
        x[r * n + na..(r + 1) * n].copy_from_slice(&x2[r * nc..(r + 1) * nc]);
    }
    Some(())
}

/// Solves `L Lᵀ x = b` with a factored matrix.
pub fn solve(m: &Dense, b: &[f64]) -> Vec<f64> {
    let n = m.n;
    let mut y = b.to_vec();
    for i in 0..n {
        let mut s = y[i];
        for k in 0..i {
            s -= m.a[i * n + k] * y[k];
        }
        y[i] = s / m.a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= m.a[k * n + i] * y[k];
        }
        y[i] = s / m.a[i * n + i];
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A symmetric positive definite matrix `G Gᵀ + n I` from a fixed generator.
    fn spd(n: usize) -> Dense {
        let mut s = 7u64;
        let g: Vec<f64> = (0..n * n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let mut a = CpuProducts.product(&g, &g, n, n, n).unwrap_or_default();
        for i in 0..n {
            a[i * n + i] += n as f64;
        }
        Dense { n, a }
    }

    /// The recursive factorisation solves the system as the leaf alone does, past several
    /// levels of halves (orders that are not powers of two).
    #[test]
    fn recursive_factor_solves_the_system() {
        for n in [5, LEAF + 1, 3 * LEAF + 7] {
            let m = spd(n);
            let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
            let mut f = m.clone();
            assert!(factor(&mut f, &CpuProducts).is_some(), "n {n}");
            let x = solve(&f, &b);
            let mut worst = 0.0f64;
            for i in 0..n {
                let ax: f64 = (0..n).map(|j| m.a[i.max(j) * n + i.min(j)] * x[j]).sum();
                worst = worst.max((ax - b[i]).abs());
            }
            assert!(worst < 1e-10, "n {n}: residual {worst:e}");
        }
    }
}
