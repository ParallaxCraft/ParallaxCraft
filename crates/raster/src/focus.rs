//! The focus of each photo, for the source score (crate document, "Colour"; pxc-mzeu).
//!
//! A photo is sharp at the depth it was focused on and blurs away from it: by the thin lens the
//! blur circle grows with the distance of `1/z` from the focused `1/z_f` (z the depth along the
//! camera's axis), so the blur width in photo pixels is modelled as
//! `σ(z)² = s0² + k² (1/z − 1/z_f)²`, with `s0` the photo's own sharpness (the lens, the
//! processing, a shake) and `k` how fast it falls off. A close photo of `phone-42-checker`
//! (IMG_5412) was focused on the globe (σ about 1.1 pixels there) and has the floor and the board
//! behind it at 3 pixels; from far photos the falloff is small and `σ` is about `s0` everywhere.
//!
//! The model of each photo is fitted to the blur widths of the cells of the photo
//! (`parallaxcraft_image::review::blur_cells`) at the depth of each cell's centre (the first hit of
//! its ray on the surface, [`cell_depths`]); a cell beside a step of the depth (a neighbour more
//! than [`DEPTH_STEP_SHARE`] nearer or farther) is left out, as its edges may lie on either side.
//! For each `1/z_f` on a grid of [`FIT_STEPS`] values over the cells' range of `1/z` (and its
//! width again on each side), `σ²` against `(1/z − 1/z_f)²` is a line with no negative terms,
//! fitted by reweighted least squares to the least absolute error of `σ` ([`FIT_ROUNDS`] rounds);
//! the `1/z_f` of the least error wins (the first of equal errors). A smooth function of depth,
//! the model gives a slope its own blur without the noise of single cells, which broke the
//! choice into pieces when the cells were used as they are (pxc-hyfi: 2 to 3 times the seams).
//!
//! The score takes a photo's plan length of a pixel `r` times `max(1, σ(z)/σ_n)`: a photo's
//! pixel is as coarse as its blur makes it. `σ_n`, the blur that counts as sharp, is the
//! [`NORM_QUANTILE`] quantile of the photos' typical blur (the median of each photo's `σ` over its
//! cells): only a part of a photo blurred beyond what most photos have at their usual depth loses
//! (on `phone-42-checker` at the board: the close photos IMG_5412, IMG_5417, IMG_5418; a lower
//! `σ_n` also takes the board from the far photos that see it well, and the close ones, a few
//! pixels off there, win it and its lines break).

use std::collections::BTreeMap;

use nalgebra::Vector2;
use parallaxcraft_camera::CameraModel;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::surface::Scene;

/// The values of `1/z_f` tried by the fit (ours).
pub const FIT_STEPS: usize = 241;
/// The reweighting rounds of the fit of each `1/z_f` (ours).
pub const FIT_ROUNDS: usize = 8;
/// The fewest cells that give a photo its model (ours).
pub const FIT_MIN_CELLS: usize = 50;
/// The largest step of the depth, as a share of a cell's depth, to a neighbour of a cell that the
/// fit reads (ours).
pub const DEPTH_STEP_SHARE: f64 = 0.1;
/// The quantile of the photos' typical blur that counts as sharp (ours, pxc-mzeu).
pub const NORM_QUANTILE: f64 = 0.9;

/// The blur model of a photo: `σ(z)² = base² + gain² (1/z − focus)²`, in photo pixels.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Defocus {
    pub base: f64,
    pub gain: f64,
    /// `1/z_f`, the inverse of the depth in focus (internal units).
    pub focus: f64,
}

impl Defocus {
    /// The blur width at depth `z` (camera axis), photo pixels.
    pub fn sigma(&self, z: f64) -> f64 {
        let d = self.gain * (1.0 / z - self.focus);
        (self.base * self.base + d * d).sqrt()
    }
}

/// The models of the photos (by image id) and the blur that counts as sharp.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Focus {
    pub models: BTreeMap<u64, Defocus>,
    /// `σ_n`, photo pixels (none: no photo has a model).
    pub norm: Option<f64>,
}

/// [`Focus`] by camera index of a scene.
#[derive(Clone, Debug, Default)]
pub struct CameraFocus {
    models: Vec<Option<Defocus>>,
    norm: f64,
}

impl Focus {
    /// The models of `cameras` by their index, with the norm; none without a norm.
    pub fn for_cameras(&self, cameras: &[crate::surface::Camera]) -> Option<CameraFocus> {
        let norm = self.norm.filter(|n| n.is_finite() && *n > 0.0)?;
        Some(CameraFocus {
            models: cameras.iter().map(|c| self.models.get(&c.image).copied()).collect(),
            norm,
        })
    }
}

impl CameraFocus {
    /// The factor of camera `c`'s resolution at depth `z`: `max(1, σ(z)/σ_n)`, 1 without a model.
    pub fn factor(&self, c: usize, z: f64) -> f64 {
        match self.models.get(c).copied().flatten() {
            Some(m) if z > 0.0 => (m.sigma(z) / self.norm).max(1.0),
            _ => 1.0,
        }
    }
}

/// The depth ([`crate::surface::Camera::depth`]: camera z, the distance for a fisheye) of the
/// first surface hit of the ray through the centre of each cell of `side` pixels of camera `c`'s
/// photo (`columns × rows`, row by row), when the ray meets the surface.
pub fn cell_depths(scene: &Scene<'_>, c: usize, side: u32, columns: u32, rows: u32) -> Vec<Option<f64>> {
    let cam = &scene.cameras[c];
    let (w, h) = cam.model.size();
    let rt = cam.rotation().transpose();
    (0..rows * columns)
        .map(|k| {
            let (col, row) = (k % columns, k / columns);
            let x = (f64::from(col * side) + f64::from(side) / 2.0).min(f64::from(w) - 0.5);
            let y = (f64::from(row * side) + f64::from(side) / 2.0).min(f64::from(h) - 0.5);
            let ray = cam.model.back_project(&Vector2::new(x, y)).ok()?;
            let dir = rt * ray.direction.into_inner();
            let origin = cam.centre() + rt * ray.origin;
            let hit = scene.index.first_hit(&origin, &dir, 0.0, f64::INFINITY)?;
            cam.depth(&(cam.rotation() * (origin + dir * hit.t) + cam.pose.translation))
        })
        .collect()
}

/// The (depth, blur width) samples of a photo's cells that the fit reads: a width and a depth,
/// and no step of the depth to a neighbour of more than [`DEPTH_STEP_SHARE`].
pub fn samples(depths: &[Option<f64>], sigma: &[Option<f32>], columns: u32, rows: u32) -> Vec<(f64, f64)> {
    let (cols, rows) = (columns as usize, rows as usize);
    let mut out = Vec::new();
    if depths.len() != cols * rows || sigma.len() != cols * rows {
        return out;
    }
    for r in 0..rows {
        for c in 0..cols {
            let (Some(z), Some(s)) = (depths[r * cols + c], sigma[r * cols + c]) else { continue };
            let mut flat = true;
            for nr in r.saturating_sub(1)..(r + 2).min(rows) {
                for nc in c.saturating_sub(1)..(c + 2).min(cols) {
                    if let Some(n) = depths[nr * cols + nc] {
                        flat &= (n - z).abs() <= DEPTH_STEP_SHARE * z;
                    }
                }
            }
            if flat && s.is_finite() {
                out.push((z, f64::from(s)));
            }
        }
    }
    out
}

/// The line `σ² = a + b x` (a, b ≥ 0) of the least absolute error of `σ`, and that mean error.
fn fit_line(x: &[f64], s: &[f64], w: &mut [f64]) -> (f64, f64, f64) {
    w.fill(1.0);
    let (mut a, mut b) = (0.0, 0.0);
    for _ in 0..FIT_ROUNDS {
        let (mut sw, mut sx, mut ss) = (0.0, 0.0, 0.0);
        for ((xi, si), wi) in x.iter().zip(s).zip(w.iter()) {
            sw += wi;
            sx += wi * xi;
            ss += wi * si * si;
        }
        let (mx, ms) = (sx / sw, ss / sw);
        let (mut vx, mut cx) = (0.0, 0.0);
        for ((xi, si), wi) in x.iter().zip(s).zip(w.iter()) {
            vx += wi * (xi - mx) * (xi - mx);
            cx += wi * (xi - mx) * (si * si - ms);
        }
        b = if vx > 0.0 { (cx / vx).max(0.0) } else { 0.0 };
        a = (ms - b * mx).max(0.0);
        for ((xi, si), wi) in x.iter().zip(s).zip(w.iter_mut()) {
            let pred = (a + b * xi).sqrt();
            *wi = 1.0 / (si - pred).abs().max(0.05) / pred.max(0.3);
        }
    }
    let cost = x.iter().zip(s).map(|(xi, si)| (si - (a + b * xi).sqrt()).abs()).sum::<f64>() / x.len() as f64;
    (a, b, cost)
}

/// The model of a photo from its (depth, blur width) samples (module document); none from fewer
/// than [`FIT_MIN_CELLS`].
pub fn fit(samples: &[(f64, f64)]) -> Option<Defocus> {
    if samples.len() < FIT_MIN_CELLS {
        return None;
    }
    let u: Vec<f64> = samples.iter().map(|&(z, _)| 1.0 / z).collect();
    let s: Vec<f64> = samples.iter().map(|&(_, s)| s).collect();
    let (lo, hi) = u.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
    let span = hi - lo;
    let mut x = vec![0.0; u.len()];
    let mut w = vec![0.0; u.len()];
    let mut best: Option<(f64, Defocus)> = None;
    for k in 0..FIT_STEPS {
        let focus = lo - span + 3.0 * span * k as f64 / (FIT_STEPS - 1) as f64;
        for (xi, ui) in x.iter_mut().zip(&u) {
            *xi = (ui - focus) * (ui - focus);
        }
        let (a, b, cost) = fit_line(&x, &s, &mut w);
        if best.as_ref().is_none_or(|(c, _)| cost < *c) {
            best = Some((cost, Defocus { base: a.sqrt(), gain: b.sqrt(), focus }));
        }
        if span == 0.0 {
            break;
        }
    }
    best.map(|(_, m)| m).filter(|m| m.base.is_finite() && m.gain.is_finite() && m.focus.is_finite())
}

/// The focus of the photos from each one's samples ([`samples`]), by image id: the models, and
/// `σ_n` as the [`NORM_QUANTILE`] quantile (the lower of the two values about it) of the photos'
/// typical blur, the median of the model's `σ` over the photo's samples.
pub fn focus(per_photo: &[(u64, Vec<(f64, f64)>)]) -> Focus {
    let fitted: Vec<(u64, Defocus, f64)> = per_photo
        .par_iter()
        .filter_map(|(image, samples)| {
            let m = fit(samples)?;
            let mut s: Vec<f64> = samples.iter().map(|&(z, _)| m.sigma(z)).collect();
            s.sort_by(f64::total_cmp);
            Some((*image, m, s[s.len() / 2]))
        })
        .collect();
    let mut typical: Vec<f64> = fitted.iter().map(|f| f.2).collect();
    typical.sort_by(f64::total_cmp);
    let norm = (!typical.is_empty()).then(|| {
        typical[((NORM_QUANTILE * (typical.len() - 1) as f64).floor() as usize).min(typical.len() - 1)]
    });
    Focus { models: fitted.into_iter().map(|(i, m, _)| (i, m)).collect(), norm }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards the fit: blur widths of a known model (with outliers, as single cells give) bring the
    /// model back, so the focus depth and the falloff are where the photo has them.
    #[test]
    fn the_fit_finds_the_depth_in_focus() {
        let truth = Defocus { base: 1.1, gain: 9.0, focus: 1.0 / 1.9 };
        let mut samples: Vec<(f64, f64)> = (0..400)
            .map(|k| {
                let z = 1.5 + 4.0 * f64::from(k) / 400.0;
                let noise = 0.15 * ((f64::from(k) * 2.3).sin());
                (z, truth.sigma(z) + noise)
            })
            .collect();
        for k in (0..400).step_by(20) {
            samples[k].1 = 0.1;
        }
        let m = fit(&samples).expect("a model");
        for z in [1.6, 1.9, 3.0, 5.0] {
            assert!(
                (m.sigma(z) - truth.sigma(z)).abs() < 0.2,
                "at {z}: {} for {}",
                m.sigma(z),
                truth.sigma(z)
            );
        }
        assert!((1.0 / m.focus - 1.9).abs() < 0.15, "focus at {}", 1.0 / m.focus);
    }

    /// Guards the norm: only blur beyond what most photos have counts (a set of sharp photos and
    /// one blurred one: the blurred one's factor is above 1, the sharp ones' are 1).
    #[test]
    fn only_a_blur_beyond_most_photos_counts() {
        let flat = |s: f64| (0..100).map(|k| (5.0 + 0.01 * f64::from(k), s)).collect::<Vec<_>>();
        let mut photos: Vec<(u64, Vec<(f64, f64)>)> =
            (1..=19).map(|i| (i, flat(1.2 + 0.01 * i as f64))).collect();
        photos.push((20, flat(3.0)));
        let f = focus(&photos);
        let n = f.norm.expect("a norm");
        assert!(n < 1.5, "norm {n}");
        assert!(f.models[&20].sigma(5.0) / n > 1.9);
        assert!(f.models[&3].sigma(5.0) / n <= 1.0);
    }
}
