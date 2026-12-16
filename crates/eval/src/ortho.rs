//! The plan-view orthomosaic measure (plans/fv/evaluation.md §8.4 "Plan-view orthomosaic"): the
//! tile shift by a correlation search against the ideal image in the fixed evaluation grid, and
//! the three coverage values. No bar here: the fixture manifest's thresholds judge the values.
//!
//! The comparison is in one grid: the output and the ideal image have the same size, pixel for
//! pixel, one colour signal each (the manifest fixes the signal; the caller gives it). For each
//! tile of the fixed tile grid:
//!
//! - **Eligible** is decided by the truth alone: the fixed eligible truth pixels are those of the
//!   tile whose ideal value is valid at every offset of the search window; a tile is eligible
//!   when it has at least one such pixel and its ideal signal varies on them by at least the
//!   minimum texture (a standard deviation).
//! - The common set holds the eligible truth pixels whose output pixel is observed (filled pixels
//!   never count). Below the minimum share of the eligible truth pixels, or with zero variance of
//!   the output or of the ideal signal on it at any offset, the tile has no measured shift.
//! - For every integer offset d of the window, the normalised correlation compares the output at
//!   p with the ideal image at p + d over the common set. A peak on the border of the window, or
//!   a second local peak (not next to the best) within the ambiguity margin of it, gives no
//!   measured shift. The peak is refined by a parabola along each axis.
//! - The shift of a tile is the length of its refined offset, in evaluation pixels.
//!
//! The report: the median and the 95th percentile of the measured shifts (none with no measured
//! tile: never a pass), the eligible, measured, and missing tiles, the observed coverage (the
//! share of eligible truth pixels with an observed output pixel), the usable-tile coverage (the
//! share of eligible tiles with a measured shift), and the correct-tile share (the share of
//! eligible tiles with a measured shift within the tolerance). Missing tiles stay in every
//! denominator.
//!
//! The truth side ([`ideal`]) renders the known scene straight down in the fixed evaluation grid
//! of the manifest ([`OrthoSpec`]): each pixel is the mean signal of its point samples; it is
//! valid truth when all its samples lie on one surface (no height step inside the pixel) and
//! enough truth cameras see its centre. The output side ([`sample_mosaic`]) samples our
//! mosaic at the evaluation pixel centres mapped by the inverse of the one alignment, through
//! the mosaic's declared pixel transform; it fits nothing. [`direction_error_deg`] is the angle
//! between our mosaic's projection direction and the mapped one.

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Vector3};

use crate::align::Alignment;
use crate::analytic::Pinhole;
use crate::frozen::FrozenScene;
use crate::manifest::{OrthoSpec, Signal};
use crate::truth::TruthCamera;

/// The fixed rules of the measure (from the fixture manifest).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShiftRules {
    /// Tile side in evaluation pixels.
    pub tile: u32,
    /// The search window: offsets from −window to +window along each axis.
    pub window: i32,
    /// The minimum share of the eligible truth pixels in the common set.
    pub min_share: f64,
    /// The minimum standard deviation of the ideal signal on the eligible truth pixels.
    pub min_texture: f64,
    /// A second peak within this of the best correlation makes the tile ambiguous.
    pub ambiguity: f64,
    /// The tile-shift tolerance of the correct-tile share, in evaluation pixels.
    pub tolerance: f64,
}

/// One image in the evaluation grid: a signal and its mask (observed output pixels, or valid
/// truth pixels).
#[derive(Clone, Copy, Debug)]
pub struct Plane<'a> {
    pub width: u32,
    pub height: u32,
    pub value: &'a [f64],
    pub mask: &'a [bool],
}

impl Plane<'_> {
    fn at(&self, x: i64, y: i64) -> Option<f64> {
        if x < 0 || y < 0 || x >= i64::from(self.width) || y >= i64::from(self.height) {
            return None;
        }
        let i = (y as usize) * self.width as usize + x as usize;
        self.mask[i].then_some(self.value[i])
    }
}

/// What happened to one eligible tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TileShift {
    Measured(f64),
    /// Too few observed pixels in the common set.
    Missing,
    /// No variance of a signal on the common set.
    Blank,
    /// The peak is on the border of the window, or not unique.
    Ambiguous,
}

/// The report of the measure.
#[derive(Clone, Debug, PartialEq)]
pub struct ShiftReport {
    pub tiles: Vec<TileShift>,
    pub eligible_pixels: u64,
    pub observed_pixels: u64,
}

fn mean_sd(v: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = v.clone().count() as f64;
    let mean = v.clone().sum::<f64>() / n;
    let var = v.map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.max(0.0).sqrt())
}

/// The normalised correlation of two equally long signals, or none with zero variance.
fn ncc(a: &[f64], b: &[f64]) -> Option<f64> {
    let (ma, sa) = mean_sd(a.iter().copied());
    let (mb, sb) = mean_sd(b.iter().copied());
    if !(sa > 1e-12 && sb > 1e-12) {
        return None;
    }
    let n = a.len() as f64;
    Some(a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / (n * sa * sb))
}

/// The vertex of the parabola through three samples at −1, 0, +1 (within ±0.5).
fn vertex(l: f64, c: f64, r: f64) -> f64 {
    let den = l - 2.0 * c + r;
    if den < 0.0 { (0.5 * (l - r) / den).clamp(-0.5, 0.5) } else { 0.0 }
}

/// Measures every eligible tile of the fixed tile grid.
pub fn tile_shifts(output: &Plane<'_>, ideal: &Plane<'_>, rules: &ShiftRules) -> ShiftReport {
    let (w, h, t, win) = (ideal.width, ideal.height, rules.tile, rules.window);
    let mut report = ShiftReport { tiles: Vec::new(), eligible_pixels: 0, observed_pixels: 0 };
    let side = (2 * win + 1) as usize;
    for ty in 0..h.div_ceil(t) {
        for tx in 0..w.div_ceil(t) {
            // The fixed eligible truth pixels: ideal valid at every offset.
            let mut eligible = Vec::new();
            for y in ty * t..((ty + 1) * t).min(h) {
                for x in tx * t..((tx + 1) * t).min(w) {
                    let (x, y) = (i64::from(x), i64::from(y));
                    let all = (-win..=win).all(|dy| {
                        (-win..=win).all(|dx| ideal.at(x + i64::from(dx), y + i64::from(dy)).is_some())
                    });
                    if all {
                        eligible.push((x, y));
                    }
                }
            }
            if eligible.is_empty() {
                continue;
            }
            let (_, texture) = mean_sd(eligible.iter().filter_map(|&(x, y)| ideal.at(x, y)));
            if texture < rules.min_texture {
                continue;
            }
            report.eligible_pixels += eligible.len() as u64;
            let common: Vec<(i64, i64, f64)> =
                eligible.iter().filter_map(|&(x, y)| output.at(x, y).map(|v| (x, y, v))).collect();
            report.observed_pixels += common.len() as u64;
            if (common.len() as f64) < rules.min_share * eligible.len() as f64 || common.is_empty() {
                report.tiles.push(TileShift::Missing);
                continue;
            }
            let out: Vec<f64> = common.iter().map(|c| c.2).collect();
            let mut scores = vec![f64::NAN; side * side];
            let mut blank = false;
            for dy in -win..=win {
                for dx in -win..=win {
                    let ideal_at: Vec<f64> = common
                        .iter()
                        .map(|&(x, y, _)| ideal.at(x + i64::from(dx), y + i64::from(dy)).unwrap_or(f64::NAN))
                        .collect();
                    match ncc(&out, &ideal_at) {
                        Some(s) => scores[(dy + win) as usize * side + (dx + win) as usize] = s,
                        None => blank = true,
                    }
                }
            }
            if blank {
                report.tiles.push(TileShift::Blank);
                continue;
            }
            report.tiles.push(peak(&scores, side, rules.ambiguity));
        }
    }
    report
}

/// The accepted peak of a score grid, refined, as a shift length; or ambiguous.
fn peak(scores: &[f64], side: usize, margin: f64) -> TileShift {
    let s = |x: usize, y: usize| scores[y * side + x];
    let mut best = (0, 0);
    for y in 0..side {
        for x in 0..side {
            if s(x, y) > s(best.0, best.1) {
                best = (x, y);
            }
        }
    }
    let (bx, by) = best;
    if bx == 0 || by == 0 || bx == side - 1 || by == side - 1 {
        return TileShift::Ambiguous;
    }
    // A second local maximum, not next to the best, within the margin.
    for y in 1..side - 1 {
        for x in 1..side - 1 {
            if x.abs_diff(bx) <= 1 && y.abs_diff(by) <= 1 {
                continue;
            }
            let v = s(x, y);
            let local = (y - 1..=y + 1).all(|yy| (x - 1..=x + 1).all(|xx| s(xx, yy) <= v));
            if local && v >= s(bx, by) - margin {
                return TileShift::Ambiguous;
            }
        }
    }
    let c = (side / 2) as f64;
    let fx = bx as f64 - c + vertex(s(bx - 1, by), s(bx, by), s(bx + 1, by));
    let fy = by as f64 - c + vertex(s(bx, by - 1), s(bx, by), s(bx, by + 1));
    TileShift::Measured(fx.hypot(fy))
}

/// The nearest-rank percentile of sorted values.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = ((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

impl ShiftReport {
    /// The reported values (E §8.4): the shift statistics only when a tile was measured.
    pub fn values(&self, tolerance: f64) -> BTreeMap<String, f64> {
        let mut shifts: Vec<f64> = self
            .tiles
            .iter()
            .filter_map(|t| if let TileShift::Measured(s) = t { Some(*s) } else { None })
            .collect();
        shifts.sort_by(f64::total_cmp);
        let eligible = self.tiles.len() as f64;
        let share = |n: usize| if eligible > 0.0 { n as f64 / eligible } else { 0.0 };
        let mut v = BTreeMap::new();
        v.insert("eligible_tiles".into(), eligible);
        v.insert("measured_tiles".into(), shifts.len() as f64);
        v.insert("missing_tiles".into(), eligible - shifts.len() as f64);
        let observed = if self.eligible_pixels > 0 {
            self.observed_pixels as f64 / self.eligible_pixels as f64
        } else {
            0.0
        };
        v.insert("observed_coverage".into(), observed);
        v.insert("usable_tile_coverage".into(), share(shifts.len()));
        v.insert("correct_tile_share".into(), share(shifts.iter().filter(|s| **s <= tolerance).count()));
        if !shifts.is_empty() {
            v.insert("shift_median".into(), percentile(&shifts, 0.5));
            v.insert("shift_p95".into(), percentile(&shifts, 0.95));
        }
        v
    }
}

impl ShiftRules {
    /// The rules of a manifest's orthomosaic section.
    pub fn of(spec: &OrthoSpec) -> Self {
        Self {
            tile: spec.tile,
            window: spec.window,
            min_share: spec.min_share,
            min_texture: spec.min_texture,
            ambiguity: spec.ambiguity,
            tolerance: spec.tolerance,
        }
    }
}

/// The signal of a colour (0 to 1 per channel).
fn signal_of(signal: Signal, c: [f64; 3]) -> f64 {
    match signal {
        Signal::Luma601 => 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2],
    }
}

/// The world (x, y) of a point of the evaluation grid given in pixel units from its corner
/// (`(i + 0.5, j + 0.5)` is the centre of pixel (i, j)): columns along +x, rows along −y.
pub fn grid_point(spec: &OrthoSpec, ci: f64, cj: f64) -> [f64; 2] {
    [spec.corner[0] + ci * spec.pixel, spec.corner[1] - cj * spec.pixel]
}

/// An image in the evaluation grid with its mask (valid truth, or observed output).
#[derive(Clone, Debug, PartialEq)]
pub struct GridImage {
    pub width: u32,
    pub height: u32,
    pub value: Vec<f64>,
    pub mask: Vec<bool>,
}

impl GridImage {
    pub fn plane(&self) -> Plane<'_> {
        Plane { width: self.width, height: self.height, value: &self.value, mask: &self.mask }
    }
}

/// Whether a truth camera sees the world point `p`: in front of it, inside its image, and not
/// hidden by the scene.
fn sees(scene: &FrozenScene, camera: &TruthCamera, p: &Vector3<f64>) -> bool {
    let t = &camera.terms;
    let pinhole = Pinhole { f: t.f, cx: t.cx, cy: t.cy, width: camera.width, height: camera.height };
    let r: Matrix3<f64> = camera.pose.rotation.to_rotation_matrix().into_inner();
    let inside = pinhole.pixel(&r, &camera.pose.translation, p).is_some_and(|[u, v]| {
        (-0.5..f64::from(camera.width) - 0.5).contains(&u)
            && (-0.5..f64::from(camera.height) - 0.5).contains(&v)
    });
    let c = camera.pose.centre();
    inside && scene.clear(&[c.x, c.y, c.z], &[p.x, p.y, p.z])
}

/// The ideal image of the known scene seen straight down, in the evaluation grid, and its valid
/// truth mask. `cameras` are the truth cameras of the eligible images.
pub fn ideal(scene: &FrozenScene, cameras: &[TruthCamera], spec: &OrthoSpec) -> GridImage {
    let (w, h, n) = (spec.width, spec.height, spec.supersample);
    let mut out = GridImage {
        width: w,
        height: h,
        value: vec![0.0; (w * h) as usize],
        mask: vec![false; (w * h) as usize],
    };
    for j in 0..h {
        for i in 0..w {
            let mut sum = 0.0;
            let mut first = None;
            let mut one_surface = true;
            for b in 0..n {
                for a in 0..n {
                    let step = |k: u32| (f64::from(k) + 0.5) / f64::from(n);
                    let [x, y] = grid_point(spec, f64::from(i) + step(a), f64::from(j) + step(b));
                    match scene.from_above(x, y) {
                        Some((surface, _, colour)) => {
                            one_surface &= *first.get_or_insert(surface) == surface;
                            sum += signal_of(spec.signal, colour);
                        }
                        None => one_surface = false,
                    }
                }
            }
            let k = (j * w + i) as usize;
            out.value[k] = sum / f64::from(n * n);
            let [x, y] = grid_point(spec, f64::from(i) + 0.5, f64::from(j) + 0.5);
            out.mask[k] = one_surface
                && scene.top(x, y).is_some_and(|(_, z)| {
                    let p = Vector3::new(x, y, z);
                    cameras.iter().filter(|c| sees(scene, c, &p)).take(spec.min_views).count()
                        >= spec.min_views
                });
        }
    }
    out
}

/// Level 0 of our mosaic: 8-bit colours and pixel states (0 empty, 1 filled, 2 observed), rows
/// top to bottom, and the declared pixel transform in the internal frame of its component: the
/// centre of pixel (i, j) is `origin + (i + 0.5) · column_step + (j + 0.5) · row_step`.
#[derive(Clone, Copy, Debug)]
pub struct Mosaic<'a> {
    pub width: u32,
    pub height: u32,
    pub rgb: &'a [u8],
    pub state: &'a [u8],
    pub origin: Vector3<f64>,
    pub column_step: Vector3<f64>,
    pub row_step: Vector3<f64>,
}

/// The state of an observed pixel.
const OBSERVED: u8 = 2;

impl Mosaic<'_> {
    /// The up direction of the mosaic's plan (against its projection), in its internal frame:
    /// the columns go along the model x axis and the rows along −y, so up is `row × column`.
    fn up(&self) -> Vector3<f64> {
        self.row_step.cross(&self.column_step).normalize()
    }
}

/// The internal point of a world point: the inverse of the one alignment `X_t = s·Q·X_r + b`.
fn to_result(alignment: &Alignment, x: &Vector3<f64>) -> Vector3<f64> {
    alignment.rotation.inverse() * (x - alignment.translation) / alignment.scale
}

/// The angle in degrees between the projection direction of our mosaic, taken to the world by
/// the alignment, and the mapped direction (world down).
pub fn direction_error_deg(mosaic: &Mosaic<'_>, alignment: &Alignment) -> f64 {
    let up = alignment.rotation * mosaic.up();
    up.xy().norm().atan2(up.z).to_degrees()
}

/// Our mosaic sampled at the mapped centres of the evaluation pixels, by the manifest's rule: a
/// pixel is observed only when every source pixel of the filter is observed. The signal is that
/// of the stored values scaled to 0..1.
pub fn sample_mosaic(mosaic: &Mosaic<'_>, alignment: &Alignment, spec: &OrthoSpec) -> GridImage {
    let (w, h) = (spec.width, spec.height);
    let mut out = GridImage {
        width: w,
        height: h,
        value: vec![0.0; (w * h) as usize],
        mask: vec![false; (w * h) as usize],
    };
    let (c, r) = (mosaic.column_step, mosaic.row_step);
    let at = |i: i64, j: i64| -> Option<f64> {
        if i < 0 || j < 0 || i >= i64::from(mosaic.width) || j >= i64::from(mosaic.height) {
            return None;
        }
        let k = j as usize * mosaic.width as usize + i as usize;
        (mosaic.state[k] == OBSERVED).then(|| {
            let rgb = &mosaic.rgb[3 * k..3 * k + 3];
            signal_of(spec.signal, [0, 1, 2].map(|q| f64::from(rgb[q]) / 255.0))
        })
    };
    for j in 0..h {
        for i in 0..w {
            let [x, y] = grid_point(spec, f64::from(i) + 0.5, f64::from(j) + 0.5);
            // Any height on the line of the pixel centre: the projection drops it.
            let d = to_result(alignment, &Vector3::new(x, y, 0.0)) - mosaic.origin;
            let u = d.dot(&c) / c.norm_squared() - 0.5;
            let v = d.dot(&r) / r.norm_squared() - 0.5;
            let (i0, j0) = (u.floor(), v.floor());
            let (fx, fy) = (u - i0, v - j0);
            let (i0, j0) = (i0 as i64, j0 as i64);
            let corners = [at(i0, j0), at(i0 + 1, j0), at(i0, j0 + 1), at(i0 + 1, j0 + 1)];
            if let [Some(a), Some(b), Some(cc), Some(dd)] = corners {
                let k = (j * w + i) as usize;
                out.value[k] = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (cc * (1.0 - fx) + dd * fx) * fy;
                out.mask[k] = true;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(x: f64, y: f64) -> f64 {
        (0.7 * x + 0.2 * y).sin() + (0.3 * x - 0.9 * y + 1.0).cos() + 0.5 * (1.3 * x + 0.4 * y).sin()
    }

    /// A known sub-pixel shift is found in every tile; tiles with too few observed pixels are
    /// missing (and stay in the denominators); a flat ideal tile is not eligible; a blank output
    /// is never a zero shift.
    #[test]
    fn tile_shift_finds_a_known_offset_and_counts_missing_tiles() {
        let (w, h) = (96u32, 64u32);
        let n = (w * h) as usize;
        let (sx, sy) = (1.25, -0.5);
        let ideal: Vec<f64> =
            (0..n).map(|i| signal((i % w as usize) as f64, (i / w as usize) as f64)).collect();
        // The output at p shows the scene at p + (sx, sy).
        let out: Vec<f64> =
            (0..n).map(|i| signal((i % w as usize) as f64 + sx, (i / w as usize) as f64 + sy)).collect();
        let valid = vec![true; n];
        // The right column of tiles is barely observed.
        let observed: Vec<bool> =
            (0..n).map(|i| (i % w as usize) < 64 || (i / w as usize) % 8 == 0).collect();
        let rules = ShiftRules {
            tile: 32,
            window: 4,
            min_share: 0.5,
            min_texture: 0.05,
            ambiguity: 1e-3,
            tolerance: 1.5,
        };
        let ideal_plane = Plane { width: w, height: h, value: &ideal, mask: &valid };
        let r =
            tile_shifts(&Plane { width: w, height: h, value: &out, mask: &observed }, &ideal_plane, &rules);
        let v = r.values(rules.tolerance);
        assert_eq!(v["eligible_tiles"], 6.0, "{r:?}");
        assert_eq!(v["missing_tiles"], 2.0, "{r:?}");
        let want = sx.hypot(sy);
        for t in &r.tiles {
            if let TileShift::Measured(s) = t {
                assert!((s - want).abs() < 0.15, "{s} vs {want}");
            }
        }
        assert!((v["usable_tile_coverage"] - 4.0 / 6.0).abs() < 1e-12);
        assert!((v["correct_tile_share"] - 4.0 / 6.0).abs() < 1e-12);
        assert!(v["observed_coverage"] < 0.8 && v["observed_coverage"] > 0.6, "{v:?}");

        // A flat ideal image has no eligible tile; a blank output has no measured shift.
        let flat = vec![0.5; n];
        let none = tile_shifts(
            &Plane { width: w, height: h, value: &out, mask: &valid },
            &Plane { value: &flat, ..ideal_plane },
            &rules,
        );
        assert!(none.tiles.is_empty());
        let blank =
            tile_shifts(&Plane { width: w, height: h, value: &flat, mask: &valid }, &ideal_plane, &rules);
        assert!(blank.tiles.iter().all(|t| *t == TileShift::Blank));
        assert!(!blank.values(1.5).contains_key("shift_median"));
    }

    use nalgebra::UnitQuaternion;
    use parallaxcraft_types::Pose;
    use parallaxcraft_types::sensor::FrameTerms;

    use crate::manifest::Resampling;

    /// Our mosaic of `scene`, made as the product makes it: a plan raster along model axes that
    /// the alignment maps to (`axes`: the world directions of model x, y, z), with `pixel` world
    /// units, 8-bit colours, observed where the scene has a surface.
    fn mosaic_of(
        scene: &FrozenScene,
        alignment: &Alignment,
        axes: [Vector3<f64>; 3],
        corner: [f64; 2],
        pixel: f64,
        size: (u32, u32),
    ) -> (Vec<u8>, Vec<u8>, [Vector3<f64>; 3]) {
        let inverse = |v: Vector3<f64>| alignment.rotation.inverse() * v / alignment.scale;
        let origin = super::to_result(alignment, &Vector3::new(corner[0], corner[1], 0.0));
        let (column, row) = (inverse(axes[0] * pixel), inverse(-axes[1] * pixel));
        let (mut rgb, mut state) = (Vec::new(), Vec::new());
        for j in 0..size.1 {
            for i in 0..size.0 {
                // The world point of the pixel centre, on the plane through the corner.
                let w = Vector3::new(corner[0], corner[1], 0.0) + axes[0] * pixel * (f64::from(i) + 0.5)
                    - axes[1] * pixel * (f64::from(j) + 0.5);
                match scene.from_above(w.x, w.y) {
                    Some((_, _, c)) => {
                        rgb.extend(c.map(|v| (v * 255.0).round() as u8));
                        state.push(OBSERVED);
                    }
                    None => {
                        rgb.extend([0, 0, 0]);
                        state.push(0);
                    }
                }
            }
        }
        (rgb, state, [origin, column, row])
    }

    /// The mapped frame of the benchmark: a mosaic made along the mapped axes, in a component
    /// frame with another rotation, scale, and origin, and with its own pixel size and corner,
    /// samples back onto the ideal image with no shift and full coverage of the valid truth; a
    /// plan tilted by 2° shows that angle. Guards the inverse map, the axis signs, and the half
    /// pixel of both grids.
    #[test]
    fn a_mosaic_in_the_mapped_frame_samples_back_with_no_shift() {
        let scene = FrozenScene::small(25.0);
        let spec = OrthoSpec {
            corner: [-3.0, 3.0],
            pixel: 0.05,
            width: 120,
            height: 120,
            supersample: 3,
            min_views: 1,
            signal: Signal::Luma601,
            resampling: Resampling::Bilinear,
            tile: 40,
            window: 3,
            min_share: 0.5,
            min_texture: 0.0,
            ambiguity: 0.01,
            tolerance: 0.5,
            angular_tolerance_deg: 0.5,
        };
        // A truth camera 20 m above, looking down: x right, y down (world −y), z forward (−z).
        let down = UnitQuaternion::from_matrix(&Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0));
        let camera = TruthCamera {
            label: "c".into(),
            photo: Some("c.jpg".into()),
            pose: Pose::from_centre(down, &Vector3::new(0.0, 0.0, 20.0)),
            width: 1600,
            height: 1200,
            terms: FrameTerms::pinhole(1000.0),
            model: parallaxcraft_types::sensor::CameraModelKind::Frame,
            max_field_angle: None,
        };
        let truth = ideal(&scene, &[camera], &spec);
        let valid = truth.mask.iter().filter(|v| **v).count();
        // The box edges (one surface per pixel) leave some pixels out, not most.
        assert!(valid > 13_000 && valid < 14_400, "{valid}");
        let alignment = Alignment {
            scale: 2.5,
            rotation: UnitQuaternion::from_euler_angles(0.4, -0.3, 1.2),
            translation: Vector3::new(5.0, -2.0, 7.0),
            conditioning: 1.0,
            used: Vec::new(),
        };
        let measure = |axes: [Vector3<f64>; 3]| {
            let (rgb, state, [origin, column_step, row_step]) =
                mosaic_of(&scene, &alignment, axes, [-3.37, 3.21], 0.031, (240, 240));
            let mosaic =
                Mosaic { width: 240, height: 240, rgb: &rgb, state: &state, origin, column_step, row_step };
            let output = sample_mosaic(&mosaic, &alignment, &spec);
            let values =
                tile_shifts(&output.plane(), &truth.plane(), &ShiftRules::of(&spec)).values(spec.tolerance);
            (direction_error_deg(&mosaic, &alignment), values)
        };
        let (direction, v) = measure([Vector3::x(), Vector3::y(), Vector3::z()]);
        assert!(direction < 1e-9, "{direction}");
        assert!(v["observed_coverage"] > 0.999, "{v:?}");
        assert!(
            v["usable_tile_coverage"] == 1.0 && v["shift_median"] < 0.1 && v["shift_p95"] < 0.15,
            "{v:?}"
        );
        let tilt = UnitQuaternion::from_euler_angles(2f64.to_radians(), 0.0, 0.0);
        let (direction, _) = measure([tilt * Vector3::x(), tilt * Vector3::y(), tilt * Vector3::z()]);
        assert!((direction - 2.0).abs() < 1e-9, "{direction}");
    }
}
