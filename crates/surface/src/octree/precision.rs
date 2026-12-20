//! Each map's matching precision, from how well it agrees with the other maps (pxc-9nb9): the
//! factor on its pixel in the distance weight ([`super::OctreeParams::distance_weight`]).
//!
//! A map's depth error grows with its pixel, but not alike for every map. On the checker board of
//! `phone-42-checker` the close-ups err 2 to 5 times more in their neighbours' pixels than the far
//! photos (their match window holds less texture of the 25 mm squares), so in millimetres they are
//! no better, and weighting them by their pixel alone made the board worse; on `gopro-415` the
//! near maps are the better ones. What a map measures is read here from the maps themselves.
//!
//! **Samples.** An even grid of about [`SAMPLES`] of each map's valid pixels (fewer where the maps'
//! samples would pass the memory their reader has) whose four
//! neighbours have a depth and lie on its plane (within 4 pixels): the point, the normal of the
//! four, the pixel (depth over focal length) and the cosine of the map's ray to the normal.
//!
//! **Pairs.** Each sample of map e projected into map m, read at the nearest pixel: the distance
//! of m's point from the sample's tangent plane, where it is within [`GATE_PX`] of the larger
//! pixel (the same surface) and m's ray meets the plane within [`MAX_INCIDENCE_DEG`]. A lateral
//! offset of the read pixel along the surface leaves that distance alone. A pair of at least
//! [`MIN_PAIR`] such samples gives its spread s = 1.4826 × the median distance and the mean
//! squares a² (of e) and b² (of m) of each pixel times its ray's cosine there: a map errs along its
//! ray, and the plane's distance takes the cosine of that error (pxc-s94y; without it the grazing
//! part of a map looked the more precise).
//!
//! **Solve.** Each map errs by its precision k (pixels) times its pixel, the two independently:
//! s² = k_e² a² + k_m² b². Least squares over the pairs, each row divided by s² (a relative misfit)
//! and weighted by the root of its count, gives each k². The factor of a map is k over the median
//! k of the maps that met another; a map with none (or a k² that is not positive) takes 1.
//!
//! **Slope** (pxc-s94y). One map errs differently over its depth: on `phone-42-checker` most maps
//! err more of their pixels where they are near (slopes of -0.6 to -1). Each map's samples split
//! into two bands at their median pixel, and the pairs of the bands ([`BANDS`]² a pair of maps, each
//! of [`MIN_PAIR`]) give each band its k by the same solve; the slope of the map's factor over its
//! pixel is the line through its bands' k (log over log), held within ±[`MAX_SLOPE`] and set where
//! the far band's pixel is at least [`MIN_BAND_RATIO`] of the near band's. The whole map's k stays
//! its factor at its middle pixel ([`Precision`]).
//!
//! **Check** (pxc-bll5). The solve holds only where maps err independently. On `gopro-415` the
//! errors against the reference of maps whose cameras stand close together share most of their
//! part (a correlation of 0.83 within 1.5 camera spacings, 0.28 at 6 to 12, none past 12): such
//! pairs agree, and k rewards a map for close neighbours (k against the maps' error -0.11, against
//! the distance to the nearest camera +0.35). Each pair's samples split by the angle between the
//! two rays there (narrow within [`NARROW_DEG`]); independent maps get the same k from either
//! part. Where the narrow pairs' and the wide pairs' k rank the maps unalike (a rank correlation
//! below [`MIN_AGREEMENT`] over at least [`MIN_CHECKED_MAPS`] maps with both), every map takes
//! factor 1: the pixel alone. The checker board's maps agree at 0.74 and keep their factors;
//! `gopro-415`'s 381 at 0.18, where the wide pairs' k alone (which follows the maps' error better,
//! 0.36) made the surface worse than the pixel alone.
//!
//! Against the board's truth on `phone-42-checker` (its 18 maps that see the board), k follows each
//! map's median depth error in its neighbours' pixels with a rank correlation of 0.905 (pearson
//! 0.91; 0.88 without the cosines); the texture strength of the 5 × 5 match window did 0.67 at
//! best, and the pixel alone -0.64. Each pair is measured from both sides (the plan reads the maps
//! twice).

use nalgebra::{DMatrix, DVector, Vector3};
use parallaxcraft_artifact::depth::DepthView;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::vote::DepthImage;

/// The samples taken of each map (an even grid over its valid pixels), where memory allows.
pub const SAMPLES: usize = 4096;
/// The bytes one sample holds.
pub const SAMPLE_BYTES: usize = std::mem::size_of::<(Vector3<f64>, Vector3<f64>, f64, f64)>();
/// The fewest samples of a pair that count.
pub const MIN_PAIR: usize = 32;
/// The largest distance between a sample and another map's surface that counts as the same
/// surface, in the larger of the two pixels.
pub const GATE_PX: f64 = 4.0;
/// The largest angle between a sample's normal and the other map's ray, degrees.
pub const MAX_INCIDENCE_DEG: f64 = 75.0;
/// The angle between the two maps' rays at a sample below which the pair is narrow, degrees (see
/// the module, **Check**).
pub const NARROW_DEG: f64 = 15.0;
/// The least rank correlation between the maps' k of the narrow and of the wide pairs that keeps
/// the factors (see the module, **Check**).
pub const MIN_AGREEMENT: f64 = 0.5;
/// The fewest maps with a k of both the narrow and the wide pairs that the check judges by; with
/// fewer the factors stay.
pub const MIN_CHECKED_MAPS: usize = 8;
/// The depth bands of a map whose factors give its slope over its depth (see the module): the
/// samples nearer and further than their median pixel.
pub const BANDS: usize = 2;
/// The quantiles of a map's sample pixels: the lower end of the factor's slope, the split of the
/// bands, the upper end.
pub const PIXEL_QUANTILES: [f64; 3] = [0.1, 0.5, 0.9];
/// The least ratio of a map's far band pixel to its near band pixel that gives a slope: a map of
/// one depth has none.
pub const MIN_BAND_RATIO: f64 = 1.2;
/// The steepest slope of a factor over the pixel (log over log): at -1 a map errs alike in model
/// units over its depth, at 1 its error grows with the square of its pixel.
pub const MAX_SLOPE: f64 = 1.0;

/// One map's samples (see the module): the point and the unit normal in the internal frame, and
/// the pixel.
#[derive(Clone, Debug, Default)]
pub struct Samples {
    points: Vec<(Vector3<f64>, Vector3<f64>, f64, f64)>,
    /// The pixels of the samples at the quantiles [`PIXEL_QUANTILES`]: the reach of the map's
    /// depth, and its middle, where its near band ends (0 with no sample).
    pixels: [f64; 3],
    /// The root mean square pixel of the samples of each band (near, far).
    band_pixel: [f64; BANDS],
    /// The map's camera centre in the internal frame.
    centre: Vector3<f64>,
}

impl Samples {
    /// About `count` samples of a map whose view is `view` and whose depth is `depth` (row by row,
    /// 0: no sample).
    pub fn of(view: &DepthView, depth: &[f32], count: usize) -> Self {
        let (w, h) = (view.width as usize, view.height as usize);
        if depth.len() != w * h {
            return Self::default();
        }
        let valid = depth.iter().filter(|d| **d > 0.0).count();
        let stride = ((valid as f64 / count.max(1) as f64).sqrt().floor() as usize).max(1);
        let focal = (view.fx * view.fy).sqrt();
        let at = |x: usize, y: usize| -> Option<Vector3<f64>> {
            let d = f64::from(depth[y * w + x]);
            (d > 0.0).then(|| view.point(x as f64, y as f64, d))
        };
        let back = view.pose.rotation.inverse();
        let mut points = Vec::new();
        for y in (1..h.saturating_sub(1)).step_by(stride) {
            for x in (1..w.saturating_sub(1)).step_by(stride) {
                let Some(p) = at(x, y) else { continue };
                let (Some(l), Some(r), Some(u), Some(d)) =
                    (at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1))
                else {
                    continue;
                };
                let Some(n) = (r - l).cross(&(d - u)).try_normalize(f64::MIN_POSITIVE) else { continue };
                // A depth step between the four is no plane.
                let reach = 4.0 * p.z / focal;
                if [l, r, u, d].iter().any(|q| n.dot(&(q - p)).abs() > reach) {
                    continue;
                }
                let cos = n.dot(&p).abs() / p.norm();
                points.push((view.pose.camera_to_scene(&p), back * n, p.z / focal, cos));
            }
        }
        let mut sorted: Vec<f64> = points.iter().map(|p| p.2).collect();
        sorted.sort_by(f64::total_cmp);
        let at =
            |q: f64| sorted.get(((sorted.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
        let pixels = PIXEL_QUANTILES.map(at);
        let mut sums = [(0.0, 0usize); BANDS];
        for p in &sorted {
            let b = usize::from(*p > pixels[1]);
            sums[b].0 += p * p;
            sums[b].1 += 1;
        }
        let band_pixel = sums.map(|(s, n)| if n > 0 { (s / n as f64).sqrt() } else { 0.0 });
        Self { points, pixels, band_pixel, centre: view.centre() }
    }

    /// The band of a pixel of this map: 0 up to the middle of its samples' pixels, 1 beyond.
    fn band(&self, pixel: f64) -> usize {
        usize::from(pixel > self.pixels[1])
    }

    /// The number of samples.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// One pair of maps (see the module): map `e` sampled, map `m` read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    pub e: usize,
    pub m: usize,
    /// The squared spread of the distances.
    pub spread2: f64,
    /// The mean squared pixel of map e and of map m at the samples.
    pub a2: f64,
    pub b2: f64,
    /// The samples that counted.
    pub n: usize,
}

/// What [`pair`] finds of two maps: the whole maps' pair, the pairs of their depth bands, and the
/// pairs of the narrow and of the wide samples ([`NARROW_DEG`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Found {
    pub whole: Option<Pair>,
    pub bands: Vec<Pair>,
    pub narrow: Option<Pair>,
    pub wide: Option<Pair>,
}

/// The pairs of map `e`'s samples and map `m` (its samples, view and depth, as [`Samples::of`]
/// reads them): the whole maps' (None when fewer than [`MIN_PAIR`] samples meet m's surface) and,
/// with `bands`, each pair of their depth bands that holds [`MIN_PAIR`] (`e` and `m` of a band
/// pair are the map's number × [`BANDS`] + its band); and the pairs of its samples where the two
/// rays meet within [`NARROW_DEG`] and beyond it, each where it holds [`MIN_PAIR`].
pub fn pair(
    e: usize,
    samples: &Samples,
    m: usize,
    other: &Samples,
    view: &DepthView,
    depth: &[f32],
    bands: bool,
) -> Found {
    let (w, h) = (view.width as usize, view.height as usize);
    if depth.len() != w * h {
        return Found::default();
    }
    let cos_max = MAX_INCIDENCE_DEG.to_radians().cos();
    let cos_narrow = NARROW_DEG.to_radians().cos();
    let focal = (view.fx * view.fy).sqrt();
    let centre = view.centre();
    // Each sample that counts: its distance, its pixel and m's along the normal, their bands, and
    // whether the two rays meet narrow.
    let mut met: Vec<(f64, f64, f64, usize, bool)> = Vec::new();
    for (x, n, a, cos_e) in &samples.points {
        let xc = view.pose.scene_to_camera(x);
        let Some((u, v)) = view.project(&xc) else { continue };
        if !view.in_raster(u, v) {
            continue;
        }
        let (pu, pv) = ((u.round().max(0.0) as usize).min(w - 1), (v.round().max(0.0) as usize).min(h - 1));
        let d = f64::from(depth[pv * w + pu]);
        if d <= 0.0 {
            continue;
        }
        let Some(ray) = (x - centre).try_normalize(f64::MIN_POSITIVE) else { continue };
        let cos_m = n.dot(&ray).abs();
        if cos_m < cos_max {
            continue;
        }
        let q = view.pose.camera_to_scene(&view.point(pu as f64, pv as f64, d));
        let b = d / focal;
        let dist = n.dot(&(q - x)).abs();
        if dist > GATE_PX * a.max(b) {
            continue;
        }
        let narrow =
            (x - samples.centre).try_normalize(f64::MIN_POSITIVE).is_some_and(|r| r.dot(&ray) > cos_narrow);
        met.push((dist, a * cos_e, b * cos_m, samples.band(*a) * BANDS + other.band(b), narrow));
    }
    let of = |e: usize, m: usize, rows: &mut Vec<(f64, f64, f64, usize, bool)>| -> Option<Pair> {
        if rows.len() < MIN_PAIR {
            return None;
        }
        let count = rows.len();
        let (a2, b2) = rows.iter().fold((0.0, 0.0), |s, r| (s.0 + r.1 * r.1, s.1 + r.2 * r.2));
        let k = count / 2;
        rows.select_nth_unstable_by(k, |p, q| p.0.total_cmp(&q.0));
        let spread = 1.4826 * rows[k].0;
        (spread > 0.0).then_some(Pair {
            e,
            m,
            spread2: spread * spread,
            a2: a2 / count as f64,
            b2: b2 / count as f64,
            n: count,
        })
    };
    let mut by_band = Vec::new();
    if bands {
        for g in 0..BANDS * BANDS {
            let mut rows: Vec<_> = met.iter().filter(|r| r.3 == g).copied().collect();
            by_band.extend(of(e * BANDS + g / BANDS, m * BANDS + g % BANDS, &mut rows));
        }
    }
    let mut narrow: Vec<_> = met.iter().filter(|r| r.4).copied().collect();
    let mut wide: Vec<_> = met.iter().filter(|r| !r.4).copied().collect();
    Found {
        narrow: of(e, m, &mut narrow),
        wide: of(e, m, &mut wide),
        whole: of(e, m, &mut met),
        bands: by_band,
    }
}

/// Each of `n` unknowns' precision k (pixels) from its pairs (see the module), in order: None for
/// one that met none or whose k² is not positive.
fn solve_raw(n: usize, pairs: &[Pair]) -> Vec<Option<f64>> {
    let mut ata = DMatrix::<f64>::zeros(n, n);
    let mut atb = DVector::<f64>::zeros(n);
    let mut seen = vec![false; n];
    for p in pairs.iter().filter(|p| p.e < n && p.m < n && p.e != p.m) {
        let s = (p.n as f64).sqrt() / p.spread2;
        let (ra, rb, rr) = (p.a2 * s, p.b2 * s, p.spread2 * s);
        ata[(p.e, p.e)] += ra * ra;
        ata[(p.m, p.m)] += rb * rb;
        ata[(p.e, p.m)] += ra * rb;
        ata[(p.m, p.e)] += ra * rb;
        atb[p.e] += ra * rr;
        atb[p.m] += rb * rr;
        seen[p.e] = true;
        seen[p.m] = true;
    }
    // A map that met no other has an empty row: a unit diagonal keeps the system solvable (its
    // value is not read); a tiny ridge on the others where pairs alone leave it singular.
    let largest = (0..n).map(|k| ata[(k, k)]).fold(0.0, f64::max);
    for k in 0..n {
        ata[(k, k)] += if seen[k] { largest * 1e-12 } else { 1.0 };
    }
    let Some(x) = ata.cholesky().map(|c| c.solve(&atb)) else { return vec![None; n] };
    (0..n).map(|m| (seen[m] && x[m] > 0.0).then(|| x[m].sqrt())).collect()
}

/// Whether the maps err independently enough for the solve (see the module, **Check**): the k of
/// the narrow pairs and of the wide pairs rank the maps alike (a rank correlation of at least
/// [`MIN_AGREEMENT`] over the maps with both), or too few maps have both to tell.
fn independent(n: usize, found: &[Found]) -> bool {
    let narrow: Vec<Pair> = found.iter().filter_map(|f| f.narrow).collect();
    let wide: Vec<Pair> = found.iter().filter_map(|f| f.wide).collect();
    let (kn, kw) = (solve_raw(n, &narrow), solve_raw(n, &wide));
    let both: Vec<(f64, f64)> = kn.iter().zip(&kw).filter_map(|(a, b)| Some(((*a)?, (*b)?))).collect();
    if both.len() < MIN_CHECKED_MAPS {
        return true;
    }
    let ranks = |v: Vec<f64>| -> Vec<f64> {
        let mut order: Vec<usize> = (0..v.len()).collect();
        order.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
        let mut r = vec![0.0; v.len()];
        for (i, o) in order.into_iter().enumerate() {
            r[o] = i as f64;
        }
        r
    };
    let (a, b) = (ranks(both.iter().map(|p| p.0).collect()), ranks(both.iter().map(|p| p.1).collect()));
    let mean = (both.len() as f64 - 1.0) / 2.0;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(&b) {
        ab += (x - mean) * (y - mean);
        aa += (x - mean) * (x - mean);
        bb += (y - mean) * (y - mean);
    }
    ab / (aa * bb).sqrt().max(f64::MIN_POSITIVE) >= MIN_AGREEMENT
}

/// A map's precision factor at a pixel of it (see the module): `k` at pixel `lo` and below, ×
/// (p / `lo`)^`slope` up to pixel `hi`, held beyond. The default (k 1, no slope) is the median
/// map's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Precision {
    pub k: f32,
    pub slope: f32,
    pub lo: f32,
    pub hi: f32,
}

impl Default for Precision {
    fn default() -> Self {
        Self::whole(1.0)
    }
}

impl Precision {
    /// One factor over the whole map.
    pub fn whole(k: f32) -> Self {
        Self { k, slope: 0.0, lo: 0.0, hi: 0.0 }
    }

    /// The factor at `pixel` (the GPU kernel computes the same in f32: octree.wgsl `precision_at`).
    pub fn at(&self, pixel: f32) -> f32 {
        if self.slope == 0.0 || !(self.lo > 0.0 && self.hi >= self.lo) {
            return self.k;
        }
        self.k * (pixel.clamp(self.lo, self.hi) / self.lo).powf(self.slope)
    }
}

/// Each of `n` maps' precision ([`Precision`], in map order) from the pairs of the whole maps and
/// of their depth bands ([`pair`]; none: one factor a map) and the maps' samples: the whole map's k
/// over the median k of the maps that met another (a map with none takes 1), at the map's middle
/// pixel; with both its bands' k, the slope of the line through them over their pixels (log over
/// log, within ±[`MAX_SLOPE`], where the far band's pixel is [`MIN_BAND_RATIO`] of the near one's)
/// from the tenth to the ninetieth percentile of its pixels.
pub fn factors(n: usize, found: &[Found], samples: &[Samples]) -> Vec<Precision> {
    let whole: Vec<Pair> = found.iter().filter_map(|f| f.whole).collect();
    let bands: Vec<Pair> = found.iter().flat_map(|f| f.bands.iter().copied()).collect();
    if !independent(n, found) {
        return vec![Precision::default(); n];
    }
    let k = solve_raw(n, &whole);
    let mut known: Vec<f64> = k.iter().flatten().copied().collect();
    if known.len() < 2 {
        return vec![Precision::default(); n];
    }
    known.sort_by(f64::total_cmp);
    let median = known[known.len() / 2];
    let kb = if bands.is_empty() { Vec::new() } else { solve_raw(n * BANDS, &bands) };
    (0..n)
        .map(|m| {
            let Some(km) = k[m] else { return Precision::default() };
            let whole = Precision::whole((km / median) as f32);
            let (Some(s), Some(Some(near)), Some(Some(far))) =
                (samples.get(m), kb.get(m * BANDS), kb.get(m * BANDS + 1))
            else {
                return whole;
            };
            let [pn, pf] = s.band_pixel;
            if !(pn > 0.0 && pf >= MIN_BAND_RATIO * pn) {
                return whole;
            }
            let slope = ((far / near).ln() / (pf / pn).ln()).clamp(-MAX_SLOPE, MAX_SLOPE);
            let [lo, mid, hi] = s.pixels;
            // The whole map's factor at its middle pixel, the slope from its bands.
            Precision {
                k: (km / median * (lo / mid).powf(slope)) as f32,
                slope: slope as f32,
                lo: lo as f32,
                hi: hi as f32,
            }
        })
        .collect()
}

/// The precision of each map (see the module), each pair from both sides, with `bands` its slope
/// over its depth bands too; maps of one physical image ([`DepthImage::image`]) are not paired.
pub fn map_precision(maps: &[DepthImage], bands: bool) -> Vec<Precision> {
    let samples: Vec<Samples> = maps.par_iter().map(|m| Samples::of(&m.view, &m.depth, SAMPLES)).collect();
    let found: Vec<Found> = (0..maps.len())
        .into_par_iter()
        .flat_map_iter(|m| {
            let image = maps[m].image(m as u32);
            let (samples, maps) = (&samples, maps);
            (0..maps.len())
                .filter(move |e| *e != m && maps[*e].image(*e as u32) != image)
                .map(move |e| pair(e, &samples[e], m, &samples[m], &maps[m].view, &maps[m].depth, bands))
        })
        .collect();
    factors(maps.len(), &found, &samples)
}

#[cfg(test)]
mod tests {
    use parallaxcraft_mvs::params::DepthParams;

    use super::*;
    use crate::tests::{maps, plane};

    /// Six cameras over a plane, every other one with three times the depth noise of the rest (in
    /// its own pixels; the noise held over 4 × 4 pixel blocks, so the normals inside a block are the
    /// plane's): the noisy maps come out with factors about three times the others'. Catches a solve
    /// that gives a pair's spread to the wrong map, or a pair that reads the wrong pixel or frame.
    #[test]
    fn noisier_maps_get_the_larger_factor() -> Result<(), String> {
        let scene = plane(4.0, 0.2, 6);
        let mut images: Vec<DepthImage> =
            maps(&scene, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        // A fixed hash of (map, block) to [-1, 1): uniform, so √3 × it has unit spread.
        let noise = |i: usize, bx: usize, by: usize| {
            let mut h = (i as u64) << 40 ^ (bx as u64) << 20 ^ by as u64;
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        for (i, m) in images.iter_mut().enumerate() {
            let k = if i % 2 == 0 { 0.2 } else { 0.6 };
            let focal = (m.view.fx * m.view.fy).sqrt();
            let w = m.view.width as usize;
            for (p, d) in m.depth.iter_mut().enumerate().filter(|(_, d)| **d > 0.0) {
                let z = f64::from(*d);
                *d = (z + k * z / focal * 3f64.sqrt() * noise(i, p % w / 4, p / w / 4)) as f32;
            }
        }
        let f: Vec<f32> = map_precision(&images, false).iter().map(|p| p.k).collect();
        let mean = |odd: usize| {
            let v: Vec<f32> = f.iter().skip(odd).step_by(2).copied().collect();
            v.iter().sum::<f32>() / v.len() as f32
        };
        let ratio = mean(1) / mean(0);
        assert!((2.0..4.5).contains(&ratio), "noisy/clean factor {ratio} (want about 3): {f:?}");
        Ok(())
    }

    /// Twelve cameras in a row over a plane (neighbours' rays meet at about 7 degrees, the row's
    /// ends at 60), every other map with three times the depth noise of the rest. Alone that noise
    /// keeps the factors (about three times). Under a larger error that each three neighbours share
    /// (a field over the plane, alike in their depths, at levels unlike the alternating ones) the
    /// narrow pairs rank the maps by their own noise and the wide ones by the shared error, and
    /// every map takes factor 1. Catches a check that trips on independent maps, or misses maps
    /// that agree because they err together (`gopro-415`, pxc-bll5).
    #[test]
    fn maps_that_err_together_take_no_factor() -> Result<(), String> {
        let mut scene = parallaxcraft_mvs::testkit::plane_scene(12, 0.25, 2.0, 0.0, (96, 72), 80.0);
        scene.volume =
            parallaxcraft_artifact::depth::VolumeBox::axis_aligned([-4.0, -2.0, 1.0], [4.0, 2.0, 3.0]);
        let clean: Vec<DepthImage> =
            maps(&scene, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        let hash = |a: u64, b: i64, c: i64| {
            let mut h = a << 40 ^ (b as u64 & 0xfffff) << 20 ^ (c as u64 & 0xfffff);
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        let noisy = |shared: f64| -> Vec<Precision> {
            let mut images = clean.clone();
            for (i, m) in images.iter_mut().enumerate() {
                let own = if i % 2 == 0 { 0.2 } else { 0.6 };
                // Clusters 0 and 2 err much, 1 and 3 little: unlike the alternating own noise.
                let common = shared * if (i / 3) % 2 == 0 { 1.5 } else { 0.3 };
                let focal = (m.view.fx * m.view.fy).sqrt();
                let w = m.view.width as usize;
                let view = m.view;
                for (p, d) in m.depth.iter_mut().enumerate().filter(|(_, d)| **d > 0.0) {
                    let z = f64::from(*d);
                    let x = view.pose.camera_to_scene(&view.point((p % w) as f64, (p / w) as f64, z));
                    // The shared field over the plane in cells of about 4 pixels, alike in the maps
                    // of one cluster.
                    let field =
                        hash(100 + (i / 3) as u64, (x.x / 0.1).floor() as i64, (x.y / 0.1).floor() as i64);
                    let px = z / focal * 3f64.sqrt();
                    *d = (z
                        + own * px * hash(i as u64, (p % w / 4) as i64, (p / w / 4) as i64)
                        + common * px * field) as f32;
                }
            }
            map_precision(&images, false)
        };
        let alone = noisy(0.0);
        let mean =
            |f: &[Precision], odd: usize| f.iter().skip(odd).step_by(2).map(|p| p.k).sum::<f32>() / 6.0;
        let ratio = mean(&alone, 1) / mean(&alone, 0);
        assert!(
            (2.0..4.5).contains(&ratio),
            "independent maps: noisy/clean factor {ratio} (want about 3): {alone:?}"
        );
        let together = noisy(1.0);
        assert!(
            together.iter().all(|p| *p == Precision::default()),
            "maps that err together kept factors: {together:?}"
        );
        Ok(())
    }

    /// Six cameras over a plane tilted by 0.6 rad (each map's depth spans about 2.4 times), the
    /// noise in each map's pixels growing with its pixel in every other map (as pixel^0.7) and
    /// falling in the rest (pixel^-0.7): the slopes come out with those signs, and each map's
    /// factor at its middle pixel stays its whole factor. Catches bands taken from the wrong
    /// map's pixels in a pair, or a slope of the wrong sign.
    #[test]
    fn a_noise_that_grows_with_depth_gives_a_rising_slope() -> Result<(), String> {
        let mut scene = parallaxcraft_mvs::testkit::plane_scene(6, 0.5, 4.0, 0.8, (96, 72), 80.0);
        scene.volume =
            parallaxcraft_artifact::depth::VolumeBox::axis_aligned([-4.0, -3.0, 1.5], [4.0, 3.0, 8.0]);
        let mut images: Vec<DepthImage> =
            maps(&scene, &DepthParams::default())?.iter().map(|t| DepthImage::of_samples(&t.map)).collect();
        let noise = |i: usize, bx: usize, by: usize| {
            let mut h = (i as u64) << 40 ^ (bx as u64) << 20 ^ by as u64;
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            (h >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        for (i, m) in images.iter_mut().enumerate() {
            let slope = if i % 2 == 0 { 0.7 } else { -0.7 };
            let focal = (m.view.fx * m.view.fy).sqrt();
            let mid = super::super::vote::median_pixel(std::slice::from_ref(m));
            let w = m.view.width as usize;
            for (p, d) in m.depth.iter_mut().enumerate().filter(|(_, d)| **d > 0.0) {
                let z = f64::from(*d);
                let k = 0.4 * (z / focal / mid).powf(slope);
                *d = (z + k * z / focal * 3f64.sqrt() * noise(i, p % w / 4, p / w / 4)) as f32;
            }
        }
        let whole = map_precision(&images, false);
        let sloped = map_precision(&images, true);
        let mean = |odd: usize| sloped.iter().skip(odd).step_by(2).map(|s| s.slope).sum::<f32>() / 3.0;
        let (rising, falling) = (mean(0), mean(1));
        assert!(
            rising > 0.3 && falling < -0.3,
            "mean slopes {rising} and {falling} (want about 0.7 and -0.7): {sloped:?}"
        );
        for (i, (w, s)) in whole.iter().zip(&sloped).enumerate() {
            let mid = super::super::vote::median_pixel(std::slice::from_ref(&images[i])) as f32;
            let at = s.at(mid) / w.k;
            assert!((0.8..1.25).contains(&at), "map {i}: factor at the middle {at} of the whole one");
        }
        Ok(())
    }
}
