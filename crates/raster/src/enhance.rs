//! Colour enhancement of the orthomosaic (FV-09; plans/fv/dense.md §5.14a "Colour enhancement",
//! the step setting `colour_enhancement`). It changes the look, never the content: it runs on the
//! observed pixels after their colour and before the gap fill, in linear light; pixel states never
//! change, and the gap fill then takes its colours from the enhanced border. It is off by default.
//!
//! Y is the luminance of a pixel's linear colour ([`LUMA`]), E the sRGB encoding curve, and the
//! lightness is E(Y), from 0 to 1 ([`lightness`]).
//!
//! # Statistics and levels ([`Histogram`], [`Levels`])
//!
//! A histogram of the lightness of the observed pixels in [`BINS`] equal bins, with integer
//! counts, so their sum over any split is exact. Its 0.5th and 99.5th percentiles and its median
//! (each the lower edge of its bin) give a gain `a` and an offset `o`, the same for the three
//! channels, that move the two percentiles towards [`LOW_TARGET`] and [`HIGH_TARGET`] by the
//! share `enhancement_contrast`; the gain is limited to [`GAIN_LIMITS`] (the upper target kept).
//! Then the luminance, as a share of the upper target's, is raised to the exponent that brings
//! the median to the lightness of `enhancement_brightness` (`auto`: [`AUTO_LIGHTNESS`]; `keep`: no
//! exponent), limited to [`EXPONENT_LIMITS`], and the colour is scaled by the ratio of the new
//! luminance to the old one (its hue kept). A raster with no observed pixel or less than
//! [`MIN_RANGE`] between its percentiles is left unchanged, with the reason.
//!
//! # Shadows: the local Laplacian filter on the common pyramid
//!
//! The lightness after the levels, with weight 1 on observed pixels and 0 elsewhere, has a masked
//! Gaussian pyramid on the common origin of the raster ([`Lattice`]): sample `i` of level `k + 1`
//! sits at sample `2i` of level `k` (pixel `2^(k+1) i` of level 0), and a level is the binomial
//! kernel `[1 4 6 4 1] / 16` (Burt and Adelson 1983 with a = 0.375, exact in binary) applied to the
//! weighted values and to the weights, the values divided by the weights where these are above
//! zero (normalised convolution). An expansion is the same kernel scaled by two, normalised by the
//! coarse weights. The pyramid goes up to the level of one sample ([`Lattice::top`]).
//!
//! Each output coefficient of level `l` is that of the remapped input (Paris et al. 2011): around
//! the local value `g` (the input pyramid at that level and place) a difference up to
//! [`DETAIL`] stays (detail), the part above it is multiplied by `1 − s` (`s` =
//! `enhancement_shadows`). Two rules make it one fixed computation at any size: the remap is
//! applied at level `max(0, l − 3)` of the input pyramid, and it is evaluated at the local values
//! `j · SPACING` only, a coefficient being the linear interpolation, by its local value, between
//! those of the two nearest (the sampled form of Aubry et al. 2014; the spacing [`SPACING`] is
//! ours). The coarsest level is the input's. The filter's change is kept only where it lifts:
//! the lightness becomes the input plus the positive part of the change, made smooth over
//! [`LIFT_SMOOTH`] ([`smooth_lift`]), and the lift of a pixel is limited to a luminance gain of
//! [`LIFT_GAIN`].
//!
//! # Saturation and gamut
//!
//! `grey + (1 + q (1 − S)) (colour − grey)`, with grey the luminance, `q` =
//! `enhancement_saturation` and `S = (max − min) / max` of the channels. A colour with a channel
//! outside 0 … 1 is then moved towards its grey (the luminance limited to 0 … 1) by the smallest
//! step that brings it inside, and encoded as the colour step encodes it.
//!
//! # Split and repeatability ([`Lattice::split`])
//!
//! The coefficients of the levels from the split level `S` up are made by one coarse task from the
//! input pyramid at level `S − 3` of the whole raster ([`coarse`]), which the blocks give
//! ([`owned_coarse`]); the levels below `S` per block of tiles from the block and a halo
//! ([`Lattice::halo`], [`filtered`]), collapsed from the coarse task's level `S`. Each value is a
//! fixed function, in a fixed order of operations, of a fixed neighbourhood on the common
//! lattice, so the result does not depend on the block split or the task order, and no task holds
//! the raster whole: `S` is the smallest level at least 3 whose level `S − 3` holds at most
//! [`COARSE_SAMPLES`] samples.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::grid::{Pixels, State, linear_to_srgb, srgb_to_linear};
pub use crate::pyramid::Plane;
use crate::pyramid::{expand_sum, reduce_sum};

/// The version of the method (in the keys of its tasks): a change of a constant or a rule raises
/// it.
pub const VERSION: u32 = 1;
/// The bins of the lightness histogram.
pub const BINS: usize = 4096;
/// The lower percentile, a share in thousandths (0.5 %, Paris et al. 2011).
pub const LOW_PERCENTILE: u64 = 5;
/// The upper percentile, a share in thousandths (99.5 %).
pub const HIGH_PERCENTILE: u64 = 995;
/// The lightness the lower percentile moves towards (Proposal).
pub const LOW_TARGET: f64 = 0.02;
/// The lightness the upper percentile moves towards (Proposal).
pub const HIGH_TARGET: f64 = 0.95;
/// The least lightness between the two percentiles for a change (Proposal).
pub const MIN_RANGE: f64 = 1.0 / 64.0;
/// The limits of the gain of the levels (Proposal).
pub const GAIN_LIMITS: [f64; 2] = [0.25, 4.0];
/// The lightness of the median with `enhancement_brightness` `auto` (Proposal).
pub const AUTO_LIGHTNESS: f64 = 0.5;
/// The limits of the exponent of the brightness (Proposal).
pub const EXPONENT_LIMITS: [f64; 2] = [0.5, 2.0];
/// The difference of lightness from the local value that is detail, `r` (Proposal).
pub const DETAIL: f32 = 0.2;
/// The spacing of the local values at which the remap is evaluated, `r / 2` (ours, Proposal).
pub const SPACING: f32 = DETAIL / 2.0;
/// The width over which the positive part of the filter's change is made smooth.
pub const LIFT_SMOOTH: f32 = 0.01;
/// The largest luminance gain of the lift of a pixel (Proposal).
pub const LIFT_GAIN: f64 = 4.0;
/// The remap of the coefficients of level `l` is applied at level `l − REMAP_BELOW` (Paris et
/// al. 2011).
pub const REMAP_BELOW: u32 = 3;
/// The most samples of the level the coarse task starts from (ours: about 100 MB of its work).
pub const COARSE_SAMPLES: u64 = 1 << 22;
/// The weights of the luminance of linear sRGB (Rec. 709).
pub const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// The brightness setting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Brightness {
    /// The median to [`AUTO_LIGHTNESS`].
    Auto,
    /// No exponent.
    Keep,
    /// The median to this lightness (0.2 to 0.8).
    Lightness(f64),
}

impl Brightness {
    /// The canonical word or number.
    pub fn text(&self) -> String {
        match self {
            Brightness::Auto => "auto".into(),
            Brightness::Keep => "keep".into(),
            Brightness::Lightness(v) => v.to_string(),
        }
    }
}

/// The four strengths of the step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// `enhancement_contrast`, 0 to 1.
    pub contrast: f64,
    pub brightness: Brightness,
    /// `enhancement_shadows`, 0 to 1.
    pub shadows: f64,
    /// `enhancement_saturation`, 0 to 1.
    pub saturation: f64,
}

impl Settings {
    /// The start values of the design (Proposal).
    pub const DEFAULT: Settings =
        Settings { contrast: 1.0, brightness: Brightness::Auto, shadows: 0.5, saturation: 0.25 };
}

/// The luminance of a linear colour.
pub fn luma(c: [f64; 3]) -> f64 {
    LUMA[0] * c[0] + LUMA[1] * c[1] + LUMA[2] * c[2]
}

/// The lightness E(Y) of a luminance (the sRGB curve, not limited at 1; 0 below 0).
pub fn lightness(y: f64) -> f64 {
    let y = y.max(0.0);
    if y <= 0.003_130_8 { 12.92 * y } else { 1.055 * y.powf(1.0 / 2.4) - 0.055 }
}

/// The luminance of a lightness (the inverse of [`lightness`]).
pub fn luminance(l: f64) -> f64 {
    let l = l.max(0.0);
    if l <= 0.04045 { l / 12.92 } else { ((l + 0.055) / 1.055).powf(2.4) }
}

/// The linear colour of an 8-bit sRGB colour.
pub fn linear(rgb: &[u8]) -> [f64; 3] {
    [srgb_to_linear(rgb[0]), srgb_to_linear(rgb[1]), srgb_to_linear(rgb[2])]
}

/// The bin of a lightness.
fn bin(l: f64) -> usize {
    ((l.max(0.0) * BINS as f64) as usize).min(BINS - 1)
}

/// The lightness histogram of observed pixels: integer counts, stored as the non-zero bins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Histogram {
    pub counts: Vec<u64>,
}

impl Default for Histogram {
    fn default() -> Self {
        Self { counts: vec![0; BINS] }
    }
}

impl Serialize for Histogram {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let pairs: Vec<[u64; 2]> =
            self.counts.iter().enumerate().filter(|(_, n)| **n > 0).map(|(b, n)| [b as u64, *n]).collect();
        pairs.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Histogram {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let pairs = Vec::<[u64; 2]>::deserialize(d)?;
        let mut h = Histogram::default();
        for [b, n] in pairs {
            let slot = h
                .counts
                .get_mut(b as usize)
                .ok_or_else(|| serde::de::Error::custom(format!("histogram bin {b} past {BINS}")))?;
            *slot += n;
        }
        Ok(h)
    }
}

impl Histogram {
    /// Counts the observed pixels of `px`.
    pub fn add(&mut self, px: &Pixels) {
        for (p, &s) in px.state.iter().enumerate() {
            if s == State::Observed as u8 {
                self.counts[bin(lightness(luma(linear(&px.rgb[3 * p..3 * p + 3]))))] += 1;
            }
        }
    }

    /// Adds a lightness.
    pub fn count(&mut self, l: f64) {
        self.counts[bin(l)] += 1;
    }

    pub fn merge(&mut self, other: &Histogram) {
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
    }

    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// The percentile of `thousandths`: the lower edge of the first bin whose cumulative count
    /// reaches the rank `⌈share · n⌉` (at least 1); none with no count.
    pub fn percentile(&self, thousandths: u64) -> Option<f64> {
        let n = self.total();
        if n == 0 {
            return None;
        }
        let rank = (u128::from(thousandths) * u128::from(n)).div_ceil(1000).max(1);
        let mut seen = 0u128;
        for (b, &c) in self.counts.iter().enumerate() {
            seen += u128::from(c);
            if seen >= rank {
                return Some(b as f64 / BINS as f64);
            }
        }
        None
    }
}

/// The derived values of the levels (the product records them).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Levels {
    /// The 0.5th percentile, the median and the 99.5th percentile of the lightness.
    pub low: f64,
    pub median: f64,
    pub high: f64,
    /// The colour becomes `gain · (colour − offset)` (linear).
    pub gain: f64,
    pub offset: f64,
    /// The exponent of the luminance as a share of [`Levels::top`].
    pub exponent: f64,
    /// The luminance of the upper target.
    pub top: f64,
    /// Why the raster is left unchanged, if it is.
    pub unchanged: Option<String>,
}

impl Levels {
    /// The levels of a raster with the histogram `h` under `s`.
    pub fn of(h: &Histogram, s: &Settings) -> Levels {
        let (Some(low), Some(median), Some(high)) =
            (h.percentile(LOW_PERCENTILE), h.percentile(500), h.percentile(HIGH_PERCENTILE))
        else {
            return Levels::unchanged(0.0, 0.0, 0.0, "no_observed_pixel: the raster has no observed pixel");
        };
        if high - low < MIN_RANGE {
            return Levels::unchanged(
                low,
                median,
                high,
                &format!(
                    "narrow_range: the lightness between the 0.5th and 99.5th percentiles is {} (less than 1/64)",
                    high - low
                ),
            );
        }
        let c = s.contrast;
        let (tl, th) = (low + c * (LOW_TARGET - low), high + c * (HIGH_TARGET - high));
        let (yl, yh, ytl, yth) = (luminance(low), luminance(high), luminance(tl), luminance(th));
        let raw = (yth - ytl) / (yh - yl);
        let gain = raw.clamp(GAIN_LIMITS[0], GAIN_LIMITS[1]);
        // With the gain limited the upper target is kept.
        let offset = if gain == raw { yl - ytl / gain } else { yh - yth / gain };
        let target = match s.brightness {
            Brightness::Keep => None,
            Brightness::Auto => Some(AUTO_LIGHTNESS),
            Brightness::Lightness(v) => Some(v),
        };
        let exponent = target.map_or(1.0, |b| {
            let um = gain * (luminance(median) - offset) / yth;
            let ub = luminance(b) / yth;
            if um > 0.0 && um < 1.0 && ub > 0.0 {
                (ub.ln() / um.ln()).clamp(EXPONENT_LIMITS[0], EXPONENT_LIMITS[1])
            } else {
                1.0
            }
        });
        Levels { low, median, high, gain, offset, exponent, top: yth, unchanged: None }
    }

    fn unchanged(low: f64, median: f64, high: f64, why: &str) -> Levels {
        Levels {
            low,
            median,
            high,
            gain: 1.0,
            offset: 0.0,
            exponent: 1.0,
            top: 1.0,
            unchanged: Some(why.to_string()),
        }
    }

    /// The colour after the levels and the brightness (linear).
    pub fn level(&self, lin: [f64; 3]) -> [f64; 3] {
        let c = lin.map(|v| (self.gain * (v - self.offset)).max(0.0));
        if self.exponent == 1.0 {
            return c;
        }
        let y = luma(c);
        if y <= 0.0 {
            return c;
        }
        let ratio = self.top * (y / self.top).powf(self.exponent) / y;
        c.map(|v| v * ratio)
    }
}

/// The positive part of `d`, made smooth over [`LIFT_SMOOTH`]: 0 at and below 0, `d` from
/// `LIFT_SMOOTH` up, `d · smoothstep(d / LIFT_SMOOTH)` between (continuous with its slope,
/// increasing).
pub fn smooth_lift(d: f32) -> f32 {
    if d <= 0.0 {
        0.0
    } else if d >= LIFT_SMOOTH {
        d
    } else {
        let t = d / LIFT_SMOOTH;
        d * t * t * (3.0 - 2.0 * t)
    }
}

/// What the step changed, counted per pixel (summed over the blocks).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tally {
    /// Observed pixels the step went over.
    pub pixels: u64,
    /// Pixels whose colour the gamut rule moved.
    pub gamut: u64,
    /// Pixels whose lift the gain limit cut.
    pub gain_limited: u64,
    /// The lightness after the step.
    pub after: Histogram,
}

impl Tally {
    pub fn merge(&mut self, other: &Tally) {
        self.pixels += other.pixels;
        self.gamut += other.gamut;
        self.gain_limited += other.gain_limited;
        self.after.merge(&other.after);
    }
}

/// The step on one colour: the levels' colour `c1` (from [`Levels::level`]), its lightness `l1`
/// as the pyramid had it, and the filtered lightness `o` (none with the shadows off). Gives the
/// 8-bit sRGB colour.
pub fn finish(s: &Settings, c1: [f64; 3], l1: f32, o: Option<f32>, tally: &mut Tally) -> [u8; 3] {
    let y1 = luma(c1);
    let (mut c, mut y) = (c1, y1);
    if let Some(o) = o {
        let lift = smooth_lift(o - l1);
        if lift > 0.0 {
            let mut yn = luminance(f64::from(l1 + lift));
            if yn > LIFT_GAIN * y1 {
                yn = LIFT_GAIN * y1;
                tally.gain_limited += 1;
            }
            if y1 > 0.0 {
                c = c1.map(|v| v * yn / y1);
                y = yn;
            }
        }
    }
    if s.saturation > 0.0 {
        let (mx, mn) = (c[0].max(c[1]).max(c[2]), c[0].min(c[1]).min(c[2]));
        if mx > 0.0 {
            let f = 1.0 + s.saturation * (1.0 - (mx - mn) / mx);
            c = c.map(|v| y + f * (v - y));
        }
    }
    if c.iter().any(|v| !(0.0..=1.0).contains(v)) {
        tally.gamut += 1;
        let g = y.clamp(0.0, 1.0);
        let mut k: f64 = 1.0;
        for v in c {
            if v > 1.0 {
                k = k.min((1.0 - g) / (v - g));
            } else if v < 0.0 {
                k = k.min(g / (g - v));
            }
        }
        c = c.map(|v| g + k * (v - g));
    }
    tally.pixels += 1;
    tally.count_after(c);
    c.map(linear_to_srgb)
}

impl Tally {
    fn count_after(&mut self, c: [f64; 3]) {
        self.after.count(lightness(luma(c)));
    }
}

/// The step's account in the product (the manifest's `enhancement`): the setting's strengths,
/// the statistics and derived values of the levels, what the gamut rule and the gain limit
/// changed, and the percentiles after the step (dense §5.14a "Product and report").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// [`VERSION`].
    pub version: u32,
    pub contrast: f64,
    /// `auto`, `keep` or the lightness.
    pub brightness: String,
    pub shadows: f64,
    pub saturation: f64,
    pub levels: Levels,
    /// Observed pixels the step went over.
    pub pixels: u64,
    /// Pixels whose colour the gamut rule moved.
    pub gamut_pixels: u64,
    /// Pixels whose lift the gain limit cut.
    pub gain_limited_pixels: u64,
    /// The 0.5th percentile, the median and the 99.5th percentile of the lightness after the
    /// step (none with no pixel changed, or before the counts are joined).
    pub after: Option<[f64; 3]>,
}

impl Record {
    /// The account of `tally` under `s` with `levels`; the percentiles after from its histogram.
    pub fn new(s: &Settings, levels: Levels, tally: &Tally) -> Record {
        let after = match (
            tally.after.percentile(LOW_PERCENTILE),
            tally.after.percentile(500),
            tally.after.percentile(HIGH_PERCENTILE),
        ) {
            (Some(a), Some(b), Some(c)) => Some([a, b, c]),
            _ => None,
        };
        Record {
            version: VERSION,
            contrast: s.contrast,
            brightness: s.brightness.text(),
            shadows: s.shadows,
            saturation: s.saturation,
            levels,
            pixels: tally.pixels,
            gamut_pixels: tally.gamut,
            gain_limited_pixels: tally.gain_limited,
            after,
        }
    }

    /// The share of the step's pixels that the gamut rule moved, and that the gain limit cut.
    pub fn shares(&self) -> (f64, f64) {
        let n = self.pixels.max(1) as f64;
        (self.gamut_pixels as f64 / n, self.gain_limited_pixels as f64 / n)
    }
}

fn ratio(num: &Plane, den: &Plane) -> Plane {
    num.zip(den, |n, d| if d > 0.0 { n / d } else { 0.0 })
}

/// The masked reduction of values `v` with weights `w`: the values and the weights of the level
/// above.
pub fn reduce_pair(v: &Plane, w: &Plane) -> (Plane, Plane) {
    let num = reduce_sum(&v.zip(w, |a, b| a * b));
    let den = reduce_sum(w);
    (ratio(&num, &den), den)
}

/// The masked reduction of values `v` with weights `w` whose reduced weights `next` are known
/// (the same values as [`reduce_pair`]).
fn reduce_with(v: &Plane, w: &Plane, next: &Plane) -> Plane {
    ratio(&reduce_sum(&v.zip(w, |a, b| a * b)), next)
}

/// The masked expansion of the coarse values `v` with weights `w` onto the window of `onto`.
fn expand(v: &Plane, w: &Plane, onto: &Plane) -> Plane {
    let num = expand_sum(&v.zip(w, |a, b| a * b), onto.x0, onto.y0, onto.w, onto.h);
    let den = expand_sum(w, onto.x0, onto.y0, onto.w, onto.h);
    ratio(&num, &den)
}

/// The remap of the shadows: the detail threshold `r` and the share `1 − s` of a difference
/// above it that is kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Remap {
    pub detail: f32,
    pub keep: f32,
}

impl Remap {
    /// The remap of the step setting `enhancement_shadows` = `shadows`, with [`DETAIL`].
    pub fn of(shadows: f64) -> Remap {
        Remap { detail: DETAIL, keep: (1.0 - shadows) as f32 }
    }

    /// The spacing of the sampled local values: `r / 2` ([`SPACING`] with [`DETAIL`]: a halving
    /// is exact).
    fn spacing(&self) -> f32 {
        self.detail / 2.0
    }
}

/// The remap of `v` about the local value `g` (where the weight is above zero; 0 elsewhere).
fn remap(v: &Plane, w: &Plane, g: f32, m: Remap) -> Plane {
    let r = m.detail;
    v.zip(w, |x, wt| {
        if wt <= 0.0 {
            return 0.0;
        }
        let d = x - g;
        let a = d.abs();
        if a <= r { x } else { g + d.signum() * (r + m.keep * (a - r)) }
    })
}

/// The Laplacian coefficients of level `l` from the values of levels `l` and `l + 1` (0 where the
/// weight of level `l` is zero).
fn laplacian(r: &Plane, r1: &Plane, w: &Plane, w1: &Plane) -> Plane {
    let e = expand(r1, w1, r);
    let mut out = r.same_window();
    out.v.par_iter_mut().enumerate().for_each(|(i, o)| {
        if w.v[i] > 0.0 {
            *o = r.v[i] - e.v[i];
        }
    });
    out
}

/// The masked Gaussian pyramid from `v`, `w` (its base level) up `levels` levels more.
pub fn pyramid(v: Plane, w: Plane, levels: u32) -> (Vec<Plane>, Vec<Plane>) {
    let (mut gs, mut ws) = (vec![v], vec![w]);
    for k in 0..levels as usize {
        let (v, w) = reduce_pair(&gs[k], &ws[k]);
        gs.push(v);
        ws.push(w);
    }
    (gs, ws)
}

/// The level at which the coefficients of level `l` remap their input.
fn remap_level(l: u32) -> u32 {
    l.saturating_sub(REMAP_BELOW)
}

/// The output coefficients of the levels `lo..hi` from the input pyramid `g`, `w` whose first
/// plane is level `base` and that reaches level `hi` at least. Each level's remap level is at
/// least `base`. `keep` is `1 − s`.
fn coefficients(g: &[Plane], w: &[Plane], base: u32, lo: u32, hi: u32, m: Remap) -> Vec<Plane> {
    let spacing = m.spacing();
    let mut out: Vec<Plane> = (lo..hi).map(|l| g[(l - base) as usize].same_window()).collect();
    // The levels that share a remap level share one remapped pyramid per local value.
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for l in lo..hi {
        groups.entry(remap_level(l).max(base)).or_default().push(l);
    }
    for (p, ls) in groups {
        let top = ls.iter().copied().max().unwrap_or(p);
        let (mut gmin, mut gmax) = (f32::INFINITY, f32::NEG_INFINITY);
        for &l in &ls {
            let k = (l - base) as usize;
            for (x, wt) in g[k].v.iter().zip(&w[k].v) {
                if *wt > 0.0 {
                    gmin = gmin.min(*x);
                    gmax = gmax.max(*x);
                }
            }
        }
        if gmin > gmax {
            continue;
        }
        let (jlo, jhi) = ((gmin / spacing).floor() as i64, (gmax / spacing).floor() as i64 + 1);
        for j in jlo..=jhi {
            let gamma = j as f32 * spacing;
            let pb = (p - base) as usize;
            let mut rs = vec![remap(&g[pb], &w[pb], gamma, m)];
            for k in p..=top {
                let kb = (k - base) as usize;
                let next = reduce_with(&rs[(k - p) as usize], &w[kb], &w[kb + 1]);
                rs.push(next);
            }
            for &l in &ls {
                let (lb, lp) = ((l - base) as usize, (l - p) as usize);
                let a = laplacian(&rs[lp], &rs[lp + 1], &w[lb], &w[lb + 1]);
                let (gl, wl) = (&g[lb], &w[lb]);
                out[(l - lo) as usize].v.par_iter_mut().enumerate().for_each(|(i, o)| {
                    if wl.v[i] <= 0.0 {
                        return;
                    }
                    let f = gl.v[i] / spacing;
                    let jj = f.floor();
                    let t = f - jj;
                    let jj = jj as i64;
                    if jj == j {
                        *o += (1.0 - t) * a.v[i];
                    } else if jj + 1 == j {
                        *o += t * a.v[i];
                    }
                });
            }
        }
    }
    out
}

/// The collapse of the output coefficients `out` (levels `lo..lo + out.len()`) onto the values
/// `top` of the level above them, with the weights `w` (first plane level `base`).
fn collapse(top: Plane, out: &[Plane], w: &[Plane], base: u32, lo: u32) -> Plane {
    let mut o = top;
    for (k, coef) in out.iter().enumerate().rev() {
        let l = lo + k as u32;
        let e = expand(&o, &w[(l + 1 - base) as usize], coef);
        o = e.zip(coef, |a, b| a + b);
    }
    o
}

/// The level-0 lattice of a raster: the levels, the split, the halos.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lattice {
    pub width: u32,
    pub height: u32,
    /// The most samples of the coarse task's first level ([`COARSE_SAMPLES`]; smaller in tests).
    pub coarse_samples: u64,
}

impl Lattice {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, coarse_samples: COARSE_SAMPLES }
    }

    /// The samples of level `level` along each side.
    pub fn dims(&self, level: u32) -> (u32, u32) {
        let d = |n: u32| (u64::from(n).div_ceil(1u64 << level.min(63))) as u32;
        (d(self.width), d(self.height))
    }

    /// The coarsest level: one sample.
    pub fn top(&self) -> u32 {
        let mut l = 0;
        while self.dims(l).0 > 1 || self.dims(l).1 > 1 {
            l += 1;
        }
        l
    }

    /// The split level `S`: the coarse task makes the coefficients from it up.
    pub fn split(&self) -> u32 {
        let mut c = 0;
        loop {
            let (w, h) = self.dims(c);
            if u64::from(w) * u64::from(h) <= self.coarse_samples {
                break;
            }
            c += 1;
        }
        (c + REMAP_BELOW).min(self.top())
    }

    /// The level the coarse task starts from.
    pub fn coarse_level(&self) -> u32 {
        remap_level(self.split())
    }

    /// The halo of a block for the levels below the split, level-0 pixels: an output coefficient
    /// of level `l` reads less than `6 · 2^l` pixels about it, the collapse from level `l` less
    /// than `2^(l+1)` more, so `4 · 2^S` holds every level below `S` and the coarse samples the
    /// collapse expands.
    pub fn halo(&self) -> u64 {
        4u64 << self.split()
    }

    /// The halo of a block for its samples of the coarse level `c`: less than `2^(c+1)`.
    pub fn coarse_halo(&self) -> u64 {
        2u64 << self.coarse_level()
    }

    /// The pixels `[x0, x1) × [y0, y1)` widened by `halo`, their start aligned down and their end
    /// up to `2^align`, within the raster.
    pub fn window(&self, [x0, y0, x1, y1]: [u32; 4], halo: u64, align: u32) -> [u32; 4] {
        let a = 1u64 << align;
        let lo = |v: u32| (u64::from(v).saturating_sub(halo) / a * a) as u32;
        let hi =
            |v: u32, n: u32| (u64::from(v) + halo).div_ceil(a).saturating_mul(a).min(u64::from(n)) as u32;
        [lo(x0), lo(y0), hi(x1, self.width), hi(y1, self.height)]
    }

    /// The samples of level `level` at the pixels `[x0, x1)`: `[⌈x0 / 2^level⌉, ⌈x1 / 2^level⌉)`.
    pub fn samples(level: u32, x0: u32, x1: u32) -> (u32, u32) {
        let a = 1u64 << level;
        (u64::from(x0).div_ceil(a) as u32, u64::from(x1).div_ceil(a) as u32)
    }
}

/// The lightness after the levels, and the weight, of the pixels of `px` (its first pixel at
/// level-0 pixel `(x0, y0)`): weight 1 on observed pixels, 0 elsewhere.
pub fn lightness_planes(px: &Pixels, x0: u32, y0: u32, levels: &Levels) -> (Plane, Plane) {
    let mut v = Plane::zeros(x0, y0, px.w, px.h);
    let mut w = Plane::zeros(x0, y0, px.w, px.h);
    v.v.par_iter_mut().zip(w.v.par_iter_mut()).enumerate().for_each(|(p, (v, w))| {
        if px.state[p] == State::Observed as u8 {
            *v = lightness(luma(levels.level(linear(&px.rgb[3 * p..3 * p + 3])))) as f32;
            *w = 1.0;
        }
    });
    (v, w)
}

/// The samples of the coarse level that a block owns (those at the block's pixels `[x0, x1) ×
/// [y0, y1)`), from the lightness planes of its window ([`Lattice::coarse_halo`] about it): the
/// values and the weights.
pub fn owned_coarse(lat: &Lattice, block: [u32; 4], v: Plane, w: Plane) -> (Plane, Plane) {
    let c = lat.coarse_level();
    let (gs, ws) = pyramid(v, w, c);
    let (x0, x1) = Lattice::samples(c, block[0], block[2]);
    let (y0, y1) = Lattice::samples(c, block[1], block[3]);
    let (g, w) = (&gs[c as usize], &ws[c as usize]);
    (g.crop(x0, y0, x1 - x0, y1 - y0), w.crop(x0, y0, x1 - x0, y1 - y0))
}

/// The coarse task: from the whole coarse level (values and weights), the filtered lightness at
/// the split level ([`Lattice::split`]), over the whole raster.
pub fn coarse(lat: &Lattice, v: Plane, w: Plane, m: Remap) -> Plane {
    let (c, s, t) = (lat.coarse_level(), lat.split(), lat.top());
    let (gs, ws) = pyramid(v, w, t - c);
    let out = coefficients(&gs, &ws, c, s, t, m);
    let top = gs[(t - c) as usize].clone();
    collapse(top, &out, &ws, c, s)
}

/// A block's task: the filtered lightness over its window (the lightness planes `v`, `w` of the
/// window at level 0, its start aligned to `2^S`), from the coarse task's split level `split`.
/// Exact at the pixels of the block when the window holds its halo ([`Lattice::halo`]).
pub fn filtered(lat: &Lattice, v: Plane, w: Plane, split: &Plane, m: Remap) -> Plane {
    let s = lat.split();
    let (gs, ws) = pyramid(v, w, s);
    let out = coefficients(&gs, &ws, 0, 0, s, m);
    let at = &gs[s as usize];
    let top = split.crop(at.x0, at.y0, at.w, at.h);
    collapse(top, &out, &ws, 0, 0)
}

/// The step over a whole raster held in memory, split in square blocks of `block` pixels as the
/// stage splits it (each block's work reads the unchanged pixels of its window): the levels and
/// what the step changed. For tests and trials; the stage runs the same functions in its tasks.
pub fn enhance_in_blocks(px: &mut Pixels, s: &Settings, lat: &Lattice, block: u32) -> (Levels, Tally) {
    enhance_in_blocks_with(px, s, lat, block, Remap::of(s.shadows))
}

/// [`enhance_in_blocks`] with the remap `m` of the shadows (its threshold other than [`DETAIL`]:
/// for the measure that chooses it).
pub fn enhance_in_blocks_with(
    px: &mut Pixels,
    s: &Settings,
    lat: &Lattice,
    block: u32,
    m: Remap,
) -> (Levels, Tally) {
    let mut h = Histogram::default();
    h.add(px);
    let levels = Levels::of(&h, s);
    let mut tally = Tally::default();
    if levels.unchanged.is_some() {
        return (levels, tally);
    }
    let block = block.max(1);
    let (pw, ph) = (px.w, px.h);
    let blocks: Vec<[u32; 4]> = (0..ph.div_ceil(block))
        .flat_map(|by| {
            (0..pw.div_ceil(block)).map(move |bx| {
                [bx * block, by * block, ((bx + 1) * block).min(pw), ((by + 1) * block).min(ph)]
            })
        })
        .collect();
    let planes = |rect: [u32; 4]| {
        let crop = px.crop(&crate::grid::Rect {
            x0: rect[0],
            y0: rect[1],
            w: rect[2] - rect[0],
            h: rect[3] - rect[1],
        });
        lightness_planes(&crop, rect[0], rect[1], &levels)
    };
    let split = (s.shadows > 0.0).then(|| {
        let c = lat.coarse_level();
        let (cw, ch) = lat.dims(c);
        let (mut v, mut w) = (Plane::zeros(0, 0, cw, ch), Plane::zeros(0, 0, cw, ch));
        for &b in &blocks {
            let (bv, bw) = planes(lat.window(b, lat.coarse_halo(), c));
            let (ov, ow) = owned_coarse(lat, b, bv, bw);
            v.blit(&ov);
            w.blit(&ow);
        }
        coarse(lat, v, w, m)
    });
    let mut out = px.clone();
    for &b in &blocks {
        let o = split.as_ref().map(|sp| {
            let (v, w) = planes(lat.window(b, lat.halo(), lat.split()));
            filtered(lat, v, w, sp, m)
        });
        for y in b[1]..b[3] {
            for x in b[0]..b[2] {
                let p = (y * px.w + x) as usize;
                if px.state[p] != State::Observed as u8 {
                    continue;
                }
                let c1 = levels.level(linear(&px.rgb[3 * p..3 * p + 3]));
                let l1 = lightness(luma(c1)) as f32;
                let rgb = finish(s, c1, l1, o.as_ref().map(|o| o.at(x, y)), &mut tally);
                out.rgb[3 * p..3 * p + 3].copy_from_slice(&rgb);
            }
        }
    }
    *px = out;
    (levels, tally)
}

/// The peak memory of [`filtered`] per pixel of its window: the input pyramid and its weights,
/// one remapped pyramid, the coefficients, the reductions' and expansions' temporaries (ours,
/// from the planes it holds), and the window's pixels.
pub const FILTER_BYTES_PER_PIXEL: u64 = 96;

#[cfg(test)]
mod tests;
