//! Real roots of small polynomials, for the minimal solvers.
//!
//! Method: the real roots of the derivative split the real line into intervals where the
//! polynomial is monotone; each interval with a sign change holds exactly one root, found by
//! bisection safeguarded Newton steps. The outer intervals end at the Cauchy bound
//! `1 + max |c_i / c_n|`. A root of even multiplicity (the polynomial touches zero at a critical
//! point) is kept when the value there is zero to rounding. Own derivation; the bound is
//! Cauchy's (1829).

/// The real roots of `c[0] + c[1]·x + … + c[n]·xⁿ`, ascending. High coefficients that are zero
/// relative to the largest one are dropped first. Non-finite coefficients give no roots.
pub fn real_roots(c: &[f64]) -> Vec<f64> {
    if c.iter().any(|v| !v.is_finite()) {
        return Vec::new();
    }
    let scale = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return Vec::new();
    }
    let mut n = c.len();
    while n > 0 && c[n - 1].abs() <= scale * 1e-14 {
        n -= 1;
    }
    let c = &c[..n];
    match n {
        0 | 1 => Vec::new(),
        2 => vec![-c[0] / c[1]],
        3 => quadratic(c[0], c[1], c[2]),
        _ => monotone_split(c),
    }
}

/// The value of the polynomial at x (Horner).
pub fn eval(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &ci| acc * x + ci)
}

/// The product of two polynomials (increasing order).
pub fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    out
}

/// The sum of two polynomials (increasing order).
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len().max(b.len())];
    for (i, v) in a.iter().enumerate() {
        out[i] += v;
    }
    for (i, v) in b.iter().enumerate() {
        out[i] += v;
    }
    out
}

/// The polynomial times a scalar.
pub fn scale(a: &[f64], s: f64) -> Vec<f64> {
    a.iter().map(|v| v * s).collect()
}

fn quadratic(c0: f64, c1: f64, c2: f64) -> Vec<f64> {
    let disc = c1 * c1 - 4.0 * c2 * c0;
    if disc < 0.0 {
        // A double root that rounding pushed below zero.
        if disc > -1e-14 * (c1 * c1 + (4.0 * c2 * c0).abs()) {
            return vec![-c1 / (2.0 * c2)];
        }
        return Vec::new();
    }
    // The stable form: no cancellation in q.
    let sign = if c1 >= 0.0 { 1.0 } else { -1.0 };
    let q = -0.5 * (c1 + sign * disc.sqrt());
    let mut roots = Vec::with_capacity(2);
    if q != 0.0 {
        roots.push(q / c2);
        roots.push(c0 / q);
    } else {
        roots.push(0.0);
        roots.push(-c1 / c2);
    }
    roots.sort_by(f64::total_cmp);
    roots.dedup();
    roots
}

fn monotone_split(c: &[f64]) -> Vec<f64> {
    let n = c.len() - 1;
    let lead = c[n];
    let bound = 1.0 + c[..n].iter().fold(0.0f64, |m, v| m.max((v / lead).abs()));
    let derivative: Vec<f64> = (1..=n).map(|i| c[i] * i as f64).collect();
    let mut knots = vec![-bound];
    knots.extend(real_roots(&derivative).into_iter().filter(|x| x.abs() < bound));
    knots.push(bound);
    let magnitude = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut roots: Vec<f64> = Vec::new();
    for w in knots.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (fa, fb) = (eval(c, a), eval(c, b));
        if fa == 0.0 {
            roots.push(a);
            continue;
        }
        if fa.signum() != fb.signum() && fb != 0.0 {
            roots.push(bracketed(c, &derivative, a, b, fa));
        }
    }
    let last = bound;
    if eval(c, last) == 0.0 {
        roots.push(last);
    }
    // Touching roots at critical points.
    for &k in &knots[1..knots.len() - 1] {
        let tol = 1e-12 * magnitude * (1.0 + k.abs()).powi(n as i32);
        if eval(c, k).abs() <= tol {
            roots.push(k);
        }
    }
    roots.sort_by(f64::total_cmp);
    roots.dedup_by(|x, y| (*x - *y).abs() <= 1e-12 * (1.0 + y.abs()));
    roots
}

/// The one root in [a, b], where the polynomial is monotone and changes sign.
fn bracketed(c: &[f64], d: &[f64], mut a: f64, mut b: f64, fa: f64) -> f64 {
    let sa = fa.signum();
    let mut x = 0.5 * (a + b);
    for _ in 0..200 {
        let fx = eval(c, x);
        if fx == 0.0 {
            return x;
        }
        if fx.signum() == sa {
            a = x;
        } else {
            b = x;
        }
        let dx = eval(d, x);
        let newton = x - fx / dx;
        x = if dx != 0.0 && newton > a && newton < b { newton } else { 0.5 * (a + b) };
        if (b - a).abs() <= 1e-15 * (1.0 + x.abs()) {
            break;
        }
    }
    x
}
