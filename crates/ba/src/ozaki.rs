//! Double-precision matrix products from exact small-integer ones (pxc-8qf8; Ozaki, Uchino and
//! Imamura 2026, "Ozaki scheme II"; Mazumder, Calotoiu and Hoefler 2026: notes in docs/papers).
//!
//! `C = A Bᵀ` for `f64` matrices, computed as one exact integer product and one rounding:
//!
//! 1. Each row of `A` and of `B` is scaled by a power of two so that its largest entry is
//!    `2^b` at most, and rounded to an integer (`b` from the inner dimension, at least 53 up to
//!    `k = 2^17`: [`Scheme::bits`]). The only loss of the scheme is this rounding: an entry
//!    keeps its bits down to `2^-b` of the largest entry of its row.
//! 2. The exact integer product `C' = A' B'ᵀ` (a GPU computes it from its residues modulo 16
//!    pairwise coprime moduli of at most 256: each residue is a signed 8-bit integer, each
//!    residue product an exact 32-bit sum of packed 8-bit dot products, and the Chinese
//!    remainder theorem gives `C'` back, since `|C'| < M / 2` for the product `M` of the moduli).
//! 3. `C'` times the two powers of two back, rounded once to the nearest `f64` (ties to even;
//!    a result below the normal range is zero, one past it infinite).
//!
//! Every step is exact integer arithmetic up to the one rounding of step 3 (and the rounding of
//! the scaled inputs in step 1), so the result does not depend on the order of any sum: the CPU
//! function [`product`] and the GPU kernel (`gpu` feature) give the same bits on every device and
//! thread count (D24), where two plain `f64` products agree only when they sum in one order.
//!
//! Where it differs from the papers: the papers truncate the scaled entries; here they are
//! rounded to the nearest integer (half the error, same cost). The papers rebuild `C'` in
//! floating point (a double-double sum of the residue terms); here it is rebuilt exactly in
//! 32-bit limbs, because the kernels have no 64-bit floats (plans/speed.md §S3 rule 1), and the
//! rounding to `f64` is the integer rule above, written the same way on both sides.

use std::fmt;

/// The moduli: pairwise coprime, at most 256, so that each residue is a signed 8-bit integer;
/// their product `M` is about `2^125.4` (below `2^127`, so a sum of two values below `M` fits
/// 128 bits).
pub const MODULI: [u32; 16] =
    [256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193];

/// The largest inner dimension: a residue product sums `k` terms of at most `128²` in a signed
/// 32-bit integer.
pub const MAX_INNER: usize = 1 << 17;

/// Why a product was not computed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProductError {
    /// An entry is not finite.
    NotFinite,
    /// The inner dimension is past [`MAX_INNER`].
    InnerTooLarge(usize),
    /// The slices do not match the dimensions.
    Shape,
}

impl fmt::Display for ProductError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFinite => write!(f, "an entry of the product is not finite"),
            Self::InnerTooLarge(k) => write!(f, "inner dimension {k} past {MAX_INNER}"),
            Self::Shape => write!(f, "the matrices do not match their dimensions"),
        }
    }
}

impl std::error::Error for ProductError {}

/// The product of all [`MODULI`].
pub fn modulus_product() -> u128 {
    MODULI.iter().fold(1u128, |p, &m| p * u128::from(m))
}

/// The constants of the scheme for one inner dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scheme {
    /// The inner dimension.
    pub k: usize,
    /// The scaled entries are integers of magnitude at most `2^bits`.
    pub bits: u32,
}

impl Scheme {
    /// The scheme of inner dimension `k`: the most bits with `k · 2^(2·bits) < M / 2`, so that
    /// the residues determine the integer product.
    pub fn new(k: usize) -> Result<Self, ProductError> {
        if k > MAX_INNER {
            return Err(ProductError::InnerTooLarge(k));
        }
        let half = modulus_product() >> 1;
        let k = k.max(1);
        let mut bits = 0u32;
        // k · 2^(2(bits+1)) < M/2, with one bit spare for the rounding up to 2^bits itself.
        while (k as u128) << (2 * (bits + 1) + 1) < half {
            bits += 1;
        }
        Ok(Self { k, bits: bits.min(62) })
    }
}

/// The rows of a matrix scaled to integers: per row the exponent `e` with
/// `entry ≈ integer · 2^-e`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scaled {
    pub rows: usize,
    pub k: usize,
    /// Row-major, `rows × k`.
    pub ints: Vec<i64>,
    pub exponents: Vec<i32>,
}

/// `x · 2^e` rounded to the nearest integer (ties away from zero), for `|x · 2^e| ≤ 2^62`.
fn scaled_round(x: f64, e: i32) -> i64 {
    let bits = x.to_bits();
    let negative = bits >> 63 != 0;
    let field = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    if field == 0 && fraction == 0 {
        return 0;
    }
    // x = mantissa · 2^(power), the mantissa an integer below 2^53.
    let (mantissa, power) =
        if field == 0 { (fraction, -1074) } else { (fraction | (1u64 << 52), field - 1075) };
    let shift = power + e;
    let magnitude = if shift >= 0 {
        mantissa << shift.min(62)
    } else if shift < -54 {
        0
    } else {
        let s = (-shift) as u32;
        let kept = mantissa >> s;
        let half = 1u64 << (s - 1);
        let rest = mantissa & ((1u64 << s) - 1);
        kept + u64::from(rest >= half)
    };
    let magnitude = magnitude as i64;
    if negative { -magnitude } else { magnitude }
}

/// The exponent of the largest magnitude of `row`: `max = f · 2^E` with `f` in `[0.5, 1)`; `None`
/// for a row of zeros.
fn top_exponent(row: &[f64]) -> Option<i32> {
    let largest = row.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if largest == 0.0 {
        return None;
    }
    let bits = largest.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    Some(if field == 0 {
        // Subnormal: the exponent from the highest set bit of the fraction.
        let fraction = bits & ((1u64 << 52) - 1);
        -1074 + (64 - fraction.leading_zeros() as i32)
    } else {
        field - 1022
    })
}

/// Scales each row of `a` (`rows × k`, row-major) to integers of at most `2^bits` (step 1).
pub fn scale_rows(a: &[f64], rows: usize, scheme: Scheme) -> Result<Scaled, ProductError> {
    let k = scheme.k;
    if a.len() != rows * k {
        return Err(ProductError::Shape);
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(ProductError::NotFinite);
    }
    use rayon::prelude::*;
    let mut ints = vec![0i64; rows * k];
    let mut exponents = vec![0i32; rows];
    if k > 0 {
        ints.par_chunks_mut(k).zip(a.par_chunks(k)).zip(exponents.par_iter_mut()).for_each(
            |((out, row), e)| {
                let Some(top) = top_exponent(row) else { return };
                *e = scheme.bits as i32 - top;
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = scaled_round(v, *e);
                }
            },
        );
    }
    Ok(Scaled { rows, k, ints, exponents })
}

/// The `f64` nearest to `±magnitude · 2^power` (ties to even); zero below the normal range,
/// infinite past it. The integer rule of step 3, the same in the kernel.
pub fn round_to_f64(negative: bool, magnitude: u128, power: i32) -> f64 {
    let sign = u64::from(negative) << 63;
    if magnitude == 0 {
        return 0.0;
    }
    let top = 127 - magnitude.leading_zeros() as i32;
    let (mut mantissa, mut top) = if top <= 52 {
        ((magnitude << (52 - top)) as u64, top)
    } else {
        let s = (top - 52) as u32;
        let kept = (magnitude >> s) as u64;
        let guard = (magnitude >> (s - 1)) & 1 == 1;
        let sticky = magnitude & ((1u128 << (s - 1)) - 1) != 0;
        let up = guard && (sticky || kept & 1 == 1);
        (kept + u64::from(up), top)
    };
    if mantissa == 1u64 << 53 {
        mantissa >>= 1;
        top += 1;
    }
    let biased = top + power + 1023;
    if biased >= 2047 {
        return f64::from_bits(sign | (0x7ffu64 << 52));
    }
    if biased <= 0 {
        return f64::from_bits(sign);
    }
    f64::from_bits(sign | ((biased as u64) << 52) | (mantissa & ((1u64 << 52) - 1)))
}

/// `C = A Bᵀ` by the scheme, on the CPU: `a` is `m × k`, `b` is `n × k`, both row-major; `C`
/// is `m × n`, row-major. The exact integer product is summed in 128 bits (the GPU kernel
/// reaches the same integer through the residues), so the bits are the kernel's.
pub fn product(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Result<Vec<f64>, ProductError> {
    let scheme = Scheme::new(k)?;
    let sa = scale_rows(a, m, scheme)?;
    let sb = scale_rows(b, n, scheme)?;
    Ok(product_scaled(&sa, &sb))
}

/// Step 2 and 3 of [`product`] on scaled rows.
pub fn product_scaled(sa: &Scaled, sb: &Scaled) -> Vec<f64> {
    use rayon::prelude::*;
    let k = sa.k;
    let mut c = vec![0.0f64; sa.rows * sb.rows];
    if k == 0 || sb.rows == 0 {
        return c;
    }
    c.par_chunks_mut(sb.rows).enumerate().for_each(|(i, out)| {
        let ai = &sa.ints[i * k..(i + 1) * k];
        for (j, o) in out.iter_mut().enumerate() {
            let bj = &sb.ints[j * k..(j + 1) * k];
            let exact: i128 = ai.iter().zip(bj).map(|(&x, &y)| i128::from(x) * i128::from(y)).sum();
            *o = round_to_f64(exact < 0, exact.unsigned_abs(), -(sa.exponents[i] + sb.exponents[j]));
        }
    });
    c
}

/// The constants of the residues and the Chinese remainder theorem, as the kernel reads them:
/// per modulus `m`, `(M / m)⁻¹ mod m`, `2^32 mod m`, and `M / m` in four 32-bit limbs (least
/// significant first); then `M` and `(M − 1) / 2` in limbs.
pub fn crt_table() -> Vec<u32> {
    let big = modulus_product();
    let limbs = |v: u128| [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32];
    let mut out = Vec::with_capacity(MODULI.len() * 8 + 8);
    for &m in &MODULI {
        let part = big / u128::from(m);
        let r = (part % u128::from(m)) as u32;
        // The inverse of r modulo m by search (m ≤ 256).
        let inverse = (1..m).find(|&y| (r * y) % m == 1).unwrap_or(0);
        out.extend([m, inverse, ((1u64 << 32) % u64::from(m)) as u32, 0]);
        out.extend(limbs(part));
    }
    out.extend(limbs(big));
    out.extend(limbs((big - 1) / 2));
    out
}

/// The signed 8-bit residue of `x` modulo `m`, in two's complement in the low byte: the
/// representative in `[-m/2, m/2)` (`m` even) or `[-(m-1)/2, (m-1)/2]` (`m` odd).
pub fn residue(x: i64, m: u32) -> u8 {
    let r = x.rem_euclid(i64::from(m)) as i32;
    let m = m as i32;
    let signed = if 2 * r >= m { r - m } else { r };
    signed as i8 as u8
}

/// The exact integer of the residues `q[t]` of [`MODULI`] (Chinese remainder theorem), signed:
/// the value in `(-M/2, M/2]`. The reference of the kernel's limb arithmetic.
pub fn from_residues(q: &[u32; 16]) -> i128 {
    let big = modulus_product();
    let mut x = 0u128;
    for (&m, &r) in MODULI.iter().zip(q) {
        let part = big / u128::from(m);
        let inverse = {
            let p = (part % u128::from(m)) as u32;
            (1..m).find(|&y| (p * y) % m == 1).unwrap_or(0)
        };
        let w = (r % m) * inverse % m;
        x += u128::from(w) * part;
        if x >= big {
            x -= big;
        }
    }
    if x > (big - 1) / 2 { -((big - x) as i128) } else { x as i128 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    /// The residues determine the integer: the scheme's bound `k · 2^(2b) < M/2` holds at the
    /// largest inner dimension and the reconstruction gives back products of extreme rows.
    #[test]
    fn residues_give_back_the_integer_product() {
        for k in [1usize, 7, 4096, MAX_INNER] {
            let s = Scheme::new(k).unwrap_or_else(|e| panic!("{e}"));
            assert!(s.bits >= 53, "k {k}: {} bits", s.bits);
            let top = (k as u128) << (2 * s.bits);
            assert!(top < modulus_product() / 2, "k {k}");
            // The extreme integer product ±k · 2^(2b) and a value near zero.
            for exact in [top as i128, -(top as i128), 12345, -1, 0] {
                let q: [u32; 16] = std::array::from_fn(|t| exact.rem_euclid(i128::from(MODULI[t])) as u32);
                assert_eq!(from_residues(&q), exact, "k {k}");
            }
        }
    }

    /// The integer rounding of step 3 is the IEEE rounding of the exact value in the normal
    /// range (Rust's `as f64` rounds an integer to nearest, ties to even).
    #[test]
    fn rounding_is_round_to_nearest_even() {
        let mut next = lcg(5);
        for i in 0..20_000u32 {
            let bits = 1 + (i % 126);
            let mag =
                ((next().abs() * 2f64.powi(52)) as u128) << bits.saturating_sub(52) | u128::from(i) << 3 | 1;
            let mag = mag & ((1u128 << bits) | ((1u128 << bits) - 1));
            for power in [-200, -60, 0, 17] {
                let want = (mag as f64) * 2f64.powi(power);
                assert_eq!(round_to_f64(false, mag, power).to_bits(), want.to_bits(), "{mag} {power}");
                assert_eq!(round_to_f64(true, mag, power).to_bits(), (-want).to_bits());
            }
        }
        // Ties: halfway between two f64 goes to the even one.
        let tie = (1u128 << 53) + 1; // 2^53 + 1 is halfway between 2^53 and 2^53 + 2.
        assert_eq!(round_to_f64(false, tie, 0), 9007199254740992.0);
        let tie = (1u128 << 53) + 3;
        assert_eq!(round_to_f64(false, tie, 0), 9007199254740996.0);
    }

    /// The error of the emulated product against a compensated sum: within its bound (the
    /// rounding of the scaled entries, `2^-(b+1)` of the largest entry of each row, carried
    /// through the other row, plus the one final rounding), below one unit of `2^-53 Σ|a||b|`
    /// on rows of one magnitude and near the plain `f64` product's error on rows whose entries
    /// spread over ten orders of magnitude (where the scaling loses most).
    #[test]
    fn product_error_is_within_its_bound() {
        let (m, n, k) = (9, 11, 300);
        for (case, decades) in [("even", 0i32), ("spread", 11)] {
            let mut next = lcg(11);
            let spread =
                |v: f64, i: usize| if decades == 0 { v } else { v * 10f64.powi((i as i32 % decades) - 5) };
            let a: Vec<f64> = (0..m * k).map(|i| spread(next(), i)).collect();
            let b: Vec<f64> = (0..n * k).map(|i| spread(next(), i / 3)).collect();
            let c = product(&a, &b, m, n, k).unwrap_or_else(|e| panic!("{e}"));
            let bits = Scheme::new(k).unwrap_or_else(|e| panic!("{e}")).bits;
            let (mut worst, mut plain) = (0.0f64, 0.0f64);
            for i in 0..m {
                let ai = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    let bj = &b[j * k..(j + 1) * k];
                    // Two-product and two-sum: the exact sum to about 2^-106 relative.
                    let (mut hi, mut lo, mut absum) = (0.0f64, 0.0f64, 0.0f64);
                    for (&x, &y) in ai.iter().zip(bj) {
                        let p = x * y;
                        let pe = x.mul_add(y, -p);
                        let s = hi + p;
                        let bb = s - hi;
                        lo += (hi - (s - bb)) + (p - bb) + pe;
                        hi = s;
                        absum += p.abs();
                    }
                    let exact = hi + lo;
                    let max_a = ai.iter().fold(0.0f64, |t, v| t.max(v.abs()));
                    let max_b = bj.iter().fold(0.0f64, |t, v| t.max(v.abs()));
                    let sum_a: f64 = ai.iter().map(|v| v.abs()).sum();
                    let sum_b: f64 = bj.iter().map(|v| v.abs()).sum();
                    let unit = 2f64.powi(-(bits as i32) - 1);
                    let bound = exact.abs() * f64::EPSILON / 2.0
                        + unit * (max_a * sum_b + max_b * sum_a + unit * max_a * max_b * k as f64);
                    let err = (c[i * n + j] - exact).abs();
                    assert!(err <= bound * 1.01, "{case} ({i}, {j}): error {err:e} past its bound {bound:e}");
                    let scale = absum * f64::EPSILON / 2.0;
                    worst = worst.max(err / scale);
                    let naive: f64 = ai.iter().zip(bj).map(|(x, y)| x * y).sum();
                    plain = plain.max((naive - exact).abs() / scale);
                }
            }
            eprintln!("{case}: emulated {worst:.2}, plain f64 {plain:.2} units of 2^-53 Σ|ab|");
            if decades == 0 {
                assert!(worst < 1.0, "{case}: {worst} units");
            } else {
                assert!(worst < 2.0 * plain.max(1.0), "{case}: {worst} units, plain {plain}");
            }
        }
    }
}
