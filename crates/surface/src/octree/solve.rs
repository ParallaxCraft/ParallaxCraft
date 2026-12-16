//! The TGV-L1 solve of method D on one grid (Bredies, Kunisch and Pock 2010; Zach 2008; the
//! primal-dual algorithm of Chambolle and Pock 2011 with the diagonal preconditioning of Pock and
//! Chambolle 2011).
//!
//! Minimises over the field `u` (one value per cell) and the helper field `v` (three per cell)
//!
//! `lambda_tv Σ |∇u − v| + lambda_tgv Σ |∇v| + lambda_data Σ_cells Σ_bins count · |u − centre|`
//!
//! with `∇` the forward differences of [`Grid::grad`] (to the mean of the finer cells across a
//! face). With `tgv` off, `v` stays zero: the TV-L1 form. The steps are the diagonal
//! preconditioning of the stacked operator: 1/3 and 1/2 for the duals (their rows hold 3 and 2
//! units of weight), the inverse column sums for `u` and `v`; over-relaxation 1. The data step is
//! exact: the minimiser of a weighted sum of absolute distances to the bin centres and a squared
//! distance to the moved value, found by walking the bins in order (the weighted median of the
//! centres and the shifted copies of the moved value).
//!
//! Every update of one half-step reads only the other half's arrays, and each cell writes only
//! its own values, so the result does not depend on how the cells are split between threads.

use rayon::prelude::*;

use super::tree::{Grid, Transposed};
use super::{BINS, OctreeParams};
use crate::Cancelled;

/// The fields of a solve: `u` (one per cell) and `v` (three per cell).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fields {
    pub u: Vec<f32>,
    pub v: Vec<f32>,
}

/// The minimiser of `(u − u0)² / 2 + s Σ count_k |u − centre_k|`.
#[inline]
pub fn data_step(u0: f32, s: f32, counts: &[f32; BINS], centres: &[f32; BINS]) -> f32 {
    let total: f32 = counts.iter().sum();
    if total <= 0.0 {
        return u0;
    }
    let mut w = -total;
    let mut lower = f32::NEG_INFINITY;
    for i in 0..=BINS {
        let cand = u0 - s * w;
        if i == BINS || cand < centres[i] {
            return cand.max(lower);
        }
        w += 2.0 * counts[i];
        lower = centres[i];
    }
    u0
}

/// The data value a cell starts from: the weighted median of its votes, or 0 with none.
pub fn start_value(counts: &[f32; BINS], centres: &[f32; BINS]) -> f32 {
    let total: f32 = counts.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut acc = 0f32;
    for i in 0..BINS {
        acc += counts[i];
        if acc >= total / 2.0 {
            return centres[i];
        }
    }
    0.0
}

/// `iterations` steps on `grid` from `start`.
pub fn solve(
    grid: &Grid,
    hist: &[[f32; BINS]],
    start: Fields,
    params: &OctreeParams,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Fields, Cancelled> {
    const CHUNK: usize = 1 << 12;
    let n = grid.len();
    let centres = super::vote::centres();
    let back = Transposed::new(grid);
    let tgv = params.tgv;
    let Fields { mut u, mut v } = start;
    if v.len() != 3 * n {
        v = vec![0f32; 3 * n];
    }
    let mut ubar = u.clone();
    let mut vbar = v.clone();
    let mut p = vec![0f32; 3 * n];
    let mut q = vec![0f32; if tgv { 9 * n } else { 0 }];
    let (a1, a0) = (params.lambda_tv, params.lambda_tgv);
    let sigma_p = if tgv { 1.0 / 3.0 } else { 0.5 };
    let sigma_q = 0.5f32;
    for it in 0..params.iterations {
        if it % 16 == 0 && cancel() {
            return Err(Cancelled);
        }
        // The dual step.
        let (ub, vb) = (&ubar, &vbar);
        p.par_chunks_mut(3 * CHUNK).enumerate().for_each(|(ci, pc)| {
            for (k, pk) in pc.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let c = ci * CHUNK + k;
                let mut g = [0f32; 3];
                for a in 0..3 {
                    g[a] =
                        pk[a] + sigma_p * (grid.grad(ub, 1, 0, c, a) - if tgv { vb[3 * c + a] } else { 0.0 });
                }
                let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                let scale = if norm > a1 { a1 / norm } else { 1.0 };
                for a in 0..3 {
                    pk[a] = g[a] * scale;
                }
            }
        });
        if tgv {
            q.par_chunks_mut(9 * CHUNK).enumerate().for_each(|(ci, qc)| {
                for (k, qk) in qc.as_chunks_mut::<9>().0.iter_mut().enumerate() {
                    let c = ci * CHUNK + k;
                    let mut norm = 0f32;
                    for b in 0..3 {
                        for a in 0..3 {
                            let x = qk[3 * b + a] + sigma_q * grid.grad(vb, 3, b, c, a);
                            qk[3 * b + a] = x;
                            norm += x * x;
                        }
                    }
                    let norm = norm.sqrt();
                    if norm > a0 {
                        let scale = a0 / norm;
                        qk.iter_mut().for_each(|x| *x *= scale);
                    }
                }
            });
        }
        // The primal step with over-relaxation.
        let (pr, qr) = (&p, &q);
        u.par_chunks_mut(CHUNK)
            .zip(ubar.par_chunks_mut(CHUNK))
            .zip(v.par_chunks_mut(3 * CHUNK).zip(vbar.par_chunks_mut(3 * CHUNK)))
            .enumerate()
            .for_each(|(ci, ((uc, ubc), (vc, vbc)))| {
                for k in 0..uc.len() {
                    let c = ci * CHUNK + k;
                    let col = back.colsum[c];
                    let tau_u = if col > 0.0 { 1.0 / col } else { 1.0 };
                    let old = uc[k];
                    let moved = old - tau_u * back.grad_t(pr, c, 3, 0);
                    let mut s = tau_u * params.lambda_data;
                    if params.normalise > 0.0 {
                        let total: f32 = hist[c].iter().sum();
                        if total > 0.0 {
                            s *= params.normalise / total;
                        }
                    }
                    let new = data_step(moved, s, &hist[c], &centres);
                    uc[k] = new;
                    ubc[k] = 2.0 * new - old;
                    if tgv {
                        let tau_v = 1.0 / (1.0 + col);
                        for b in 0..3 {
                            let old = vc[3 * k + b];
                            let new = old - tau_v * (-pr[3 * c + b] + back.grad_t(qr, c, 9, 3 * b));
                            vc[3 * k + b] = new;
                            vbc[3 * k + b] = 2.0 * new - old;
                        }
                    }
                }
            });
    }
    Ok(Fields { u, v })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact data step against a dense search of the objective.
    #[test]
    fn data_step_is_the_minimiser() {
        let centres = crate::octree::vote::centres();
        let counts = [0.0, 2.0, 0.0, 0.5, 3.0, 0.0, 0.0, 1.0, 0.0, 6.0];
        for (u0, s) in [(0.3f32, 0.05f32), (-2.0, 0.2), (1.7, 0.01), (0.0, 1.0), (-0.4, 0.0)] {
            let f = |u: f32| {
                (u - u0).powi(2) / 2.0
                    + s * counts.iter().zip(&centres).map(|(c, b)| c * (u - b).abs()).sum::<f32>()
            };
            let got = data_step(u0, s, &counts, &centres);
            let best = (0..=40_000)
                .map(|i| -3.0 + i as f32 * 1.5e-4)
                .fold(f32::NAN, |m, x| if m.is_nan() || f(x) < f(m) { x } else { m });
            assert!(
                f(got) <= f(best) + 1e-5,
                "u0 {u0} s {s}: {got} ({}) against {best} ({})",
                f(got),
                f(best)
            );
        }
    }
}
