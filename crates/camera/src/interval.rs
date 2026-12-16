//! Closed intervals for the bounds of the valid-region check (Moore, Kearfott and Cloud,
//! *Introduction to Interval Analysis*, SIAM 2009: the natural interval extension). Each
//! operation widens its result outward by a relative [`WIDEN`] so that rounding of the
//! floating-point end points cannot make an enclosure too narrow.

use std::ops::{Add, Mul, Neg, Sub};

/// The relative outward widening of every result (a few ulps of f64, with room).
const WIDEN: f64 = 4.0 * f64::EPSILON;

/// A closed interval `[lo, hi]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub fn new(lo: f64, hi: f64) -> Self {
        widen(lo.min(hi), lo.max(hi))
    }

    pub fn point(v: f64) -> Self {
        Self { lo: v, hi: v }
    }

    /// The largest absolute value in the interval.
    pub fn mag(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }

    /// The square, which is never negative.
    pub fn sqr(self) -> Self {
        if self.lo >= 0.0 {
            widen(self.lo * self.lo, self.hi * self.hi)
        } else if self.hi <= 0.0 {
            widen(self.hi * self.hi, self.lo * self.lo)
        } else {
            widen(0.0, self.mag() * self.mag())
        }
    }

    pub fn scale(self, s: f64) -> Self {
        Self::new(self.lo * s, self.hi * s)
    }

    /// cos over the interval (end points and the extrema at multiples of π inside).
    pub fn cos(self) -> Self {
        let mut lo = self.lo.cos().min(self.hi.cos());
        let mut hi = self.lo.cos().max(self.hi.cos());
        let first = (self.lo / std::f64::consts::PI).ceil();
        let last = (self.hi / std::f64::consts::PI).floor();
        if first <= last {
            // k π inside: cos = (−1)^k.
            let mut k = first;
            while k <= last && k <= first + 1.0 {
                if (k.rem_euclid(2.0)).abs() < 0.5 {
                    hi = 1.0;
                } else {
                    lo = -1.0;
                }
                k += 1.0;
            }
        }
        widen(lo, hi)
    }

    /// sin over the interval: cos(a − π/2).
    pub fn sin(self) -> Self {
        let h = std::f64::consts::FRAC_PI_2;
        Self { lo: self.lo - h, hi: self.hi - h }.cos()
    }

    /// Whether every value is above `v`.
    pub fn above(self, v: f64) -> bool {
        self.lo > v
    }
}

fn widen(lo: f64, hi: f64) -> Interval {
    // Relative only: an exact zero stays exact (an absolute pad would make subnormal numbers,
    // which are very slow).
    let pad = |v: f64| v.abs() * WIDEN;
    Interval { lo: lo - pad(lo), hi: hi + pad(hi) }
}

impl Add for Interval {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        widen(self.lo + o.lo, self.hi + o.hi)
    }
}

impl Sub for Interval {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        widen(self.lo - o.hi, self.hi - o.lo)
    }
}

impl Neg for Interval {
    type Output = Self;
    fn neg(self) -> Self {
        Self { lo: -self.hi, hi: -self.lo }
    }
}

impl Mul for Interval {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let c = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi];
        let lo = c.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = c.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        widen(lo, hi)
    }
}

impl Add<f64> for Interval {
    type Output = Self;
    fn add(self, o: f64) -> Self {
        self + Interval::point(o)
    }
}

impl Mul<f64> for Interval {
    type Output = Self;
    fn mul(self, o: f64) -> Self {
        self.scale(o)
    }
}
