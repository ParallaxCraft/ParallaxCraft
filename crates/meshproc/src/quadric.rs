//! The error quadric of Garland and Heckbert (1997): the weighted sum of squared distances to a
//! set of planes, `Q(p) = pᵀAp + 2bᵀp + c`.

use nalgebra::{Matrix3, Vector3};

use crate::mesh::{cross, dot, norm, sub};

/// The eigenvalue ratio below which the system for the best position is ill-conditioned (ours):
/// a flat or a cylindrical region, where the best position is not defined along a direction.
pub const ILL_CONDITIONED_RATIO: f64 = 1e-7;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Quadric {
    /// xx, xy, xz, yy, yz, zz.
    a: [f64; 6],
    b: [f64; 3],
    c: f64,
}

impl Quadric {
    /// The plane `dot(n, p) + d = 0` (unit `n`), weighted by `w`.
    pub fn plane(n: [f64; 3], d: f64, w: f64) -> Self {
        Self {
            a: [
                w * n[0] * n[0],
                w * n[0] * n[1],
                w * n[0] * n[2],
                w * n[1] * n[1],
                w * n[1] * n[2],
                w * n[2] * n[2],
            ],
            b: [w * d * n[0], w * d * n[1], w * d * n[2]],
            c: w * d * d,
        }
    }

    /// The plane of a triangle, weighted by its area; `None` for zero area.
    pub fn triangle(p: [[f64; 3]; 3]) -> Option<(Self, f64)> {
        let n = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let len = norm(n);
        if len.is_nan() || len <= 0.0 {
            return None;
        }
        let unit = [n[0] / len, n[1] / len, n[2] / len];
        let area = 0.5 * len;
        Some((Self::plane(unit, -dot(unit, p[0]), area), area))
    }

    pub fn add(&mut self, o: &Self) {
        for i in 0..6 {
            self.a[i] += o.a[i];
        }
        for i in 0..3 {
            self.b[i] += o.b[i];
        }
        self.c += o.c;
    }

    /// The same planes with every weight times `s`.
    pub fn scaled(&self, s: f64) -> Self {
        Self { a: self.a.map(|v| v * s), b: self.b.map(|v| v * s), c: self.c * s }
    }

    /// The ten terms, to carry a quadric between tasks: `a` (xx, xy, xz, yy, yz, zz), `b`, `c`.
    pub fn terms(&self) -> [f64; 10] {
        let (a, b) = (self.a, self.b);
        [a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], self.c]
    }

    /// The quadric of [`Self::terms`].
    pub fn from_terms(t: [f64; 10]) -> Self {
        Self { a: [t[0], t[1], t[2], t[3], t[4], t[5]], b: [t[6], t[7], t[8]], c: t[9] }
    }

    pub fn sum(&self, o: &Self) -> Self {
        let mut s = *self;
        s.add(o);
        s
    }

    pub(crate) fn matrix(&self) -> Matrix3<f64> {
        let a = &self.a;
        Matrix3::new(a[0], a[1], a[2], a[1], a[3], a[4], a[2], a[4], a[5])
    }

    /// `A p + b`.
    fn gradient_half(&self, p: [f64; 3]) -> [f64; 3] {
        let a = &self.a;
        [
            a[0] * p[0] + a[1] * p[1] + a[2] * p[2] + self.b[0],
            a[1] * p[0] + a[3] * p[1] + a[4] * p[2] + self.b[1],
            a[2] * p[0] + a[4] * p[1] + a[5] * p[2] + self.b[2],
        ]
    }

    /// The error at `p`, never below zero (rounding can make it slightly negative).
    pub fn error(&self, p: [f64; 3]) -> f64 {
        let g = self.gradient_half(p);
        // pᵀAp + 2bᵀp + c = pᵀ(Ap + b) + bᵀp + c.
        (dot(p, g) + dot(self.b, p) + self.c).max(0.0)
    }

    /// The conditioning decision of [`Self::optimum`] from cheap bounds, when they settle it
    /// with a wide margin: `Some(true)` well conditioned, `Some(false)` not, `None` when only
    /// the eigenvalues can tell. For a symmetric positive semi-definite `A` with trace `t` the
    /// largest eigenvalue lies in `[t/3, t]`, so `lo/hi ≥ det/t³` (`lo ≥ det/hi²`), and
    /// `lo ≤ vᵀAv/vᵀv` for any `v`. The margin (a factor of 4 on each side of the ratio) is
    /// many orders above the rounding of these bounds and of the eigenvalues (about 1e-14 of
    /// `t`), so the decision is the one the eigenvalues give.
    pub(crate) fn conditioning(&self) -> Option<bool> {
        let a = &self.a;
        if !a.iter().all(|x| x.is_finite()) {
            return None;
        }
        let t = a[0] + a[3] + a[5];
        if !(t > 0.0 && t.is_finite()) {
            return None;
        }
        let det = a[0] * (a[3] * a[5] - a[4] * a[4]) - a[1] * (a[1] * a[5] - a[4] * a[2])
            + a[2] * (a[1] * a[4] - a[3] * a[2]);
        if det / (t * t * t) > 4.0 * ILL_CONDITIONED_RATIO {
            return Some(true);
        }
        // Two directions across the row of the largest diagonal entry (the dominant normal of a
        // flat region): their Rayleigh quotients bound the smallest eigenvalue from above.
        let rows = [[a[0], a[1], a[2]], [a[1], a[3], a[4]], [a[2], a[4], a[5]]];
        let k = if a[0] >= a[3] && a[0] >= a[5] {
            0
        } else if a[3] >= a[5] {
            1
        } else {
            2
        };
        let r = rows[k];
        let j = if r[0].abs() <= r[1].abs() && r[0].abs() <= r[2].abs() {
            0
        } else if r[1].abs() <= r[2].abs() {
            1
        } else {
            2
        };
        let mut e = [0.0; 3];
        e[j] = 1.0;
        let v1 = cross(r, e);
        let v2 = cross(r, v1);
        let rayleigh = |v: [f64; 3]| {
            let vv = dot(v, v);
            let av = [dot(rows[0], v), dot(rows[1], v), dot(rows[2], v)];
            if vv > 0.0 { dot(v, av) / vv } else { f64::INFINITY }
        };
        let upper = rayleigh(v1).min(rayleigh(v2));
        if upper.is_finite() && upper * 3.0 / t < ILL_CONDITIONED_RATIO / 4.0 {
            return Some(false);
        }
        None
    }

    /// The position of least error, when the system is well conditioned.
    pub fn optimum(&self) -> Option<[f64; 3]> {
        let m = self.matrix();
        match self.conditioning() {
            Some(true) => {}
            Some(false) => return None,
            None => {
                // Capped (pxc-1d0): nalgebra's uncapped eigen never returns on a non-converging
                // matrix.
                let eig = nalgebra::SymmetricEigen::try_new(m, f64::EPSILON, 1000)?;
                let (lo, hi) = eig
                    .eigenvalues
                    .iter()
                    .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &e| (lo.min(e), hi.max(e)));
                if hi.is_nan() || lo.is_nan() || hi <= 0.0 || lo <= ILL_CONDITIONED_RATIO * hi {
                    return None;
                }
            }
        }
        let inv = m.try_inverse()?;
        let p = inv * -Vector3::new(self.b[0], self.b[1], self.b[2]);
        let p = [p.x, p.y, p.z];
        p.iter().all(|c| c.is_finite()).then_some(p)
    }

    /// The point of least error on the segment `a`–`b`, as the parameter `t` in `[0, 1]`.
    pub fn on_segment(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        let d = sub(b, a);
        let ad = {
            let x = self.gradient_half(d);
            // A d (without b).
            [x[0] - self.b[0], x[1] - self.b[1], x[2] - self.b[2]]
        };
        let curvature = dot(d, ad);
        let slope = dot(self.gradient_half(a), d);
        if curvature > 0.0 && curvature.is_finite() {
            let t = -slope / curvature;
            if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.5 }
        } else {
            // No curvature along the edge: the lower end, the midpoint on a tie.
            let (ea, eb) = (self.error(a), self.error(b));
            if ea < eb {
                0.0
            } else if eb < ea {
                1.0
            } else {
                0.5
            }
        }
    }
}
