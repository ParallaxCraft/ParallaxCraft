//! The camera-model measures of plans/fv/evaluation.md §8.4 "Calibration" (the Calibration row
//! of "Proposed targets"; LC-026, LC-027): an estimated calibration against the true one of the
//! same images, on fixed rays that the fixture fixes, never on rays that the estimated
//! calibration chooses.
//!
//! - **Fixed rays.** Source pixels on a grid of the fixture's spacing over the whole image,
//!   edges and corners included, kept where the image's usable source region holds them (every
//!   pixel around the point); each is taken back through the true model ([`Lens::checked_ray`]).
//!   Every ray weighs the same. An estimate of the other model family is judged inside the valid
//!   region that the fixture fixes for it from the true lens, where it states one.
//! - **Total projection error.** The distance in full-image pixels between the source pixel and
//!   the estimated projection of its ray with every estimated term active; its RMS and 95th
//!   percentile over the usable region and over each required region of the fixture. It holds
//!   across model families. A ray that the estimated model cannot project (no solution, or a
//!   point where a check of plan §3.8 fails) is a failed ray, counted, never a value.
//! - **Distortion field.** Only when the two models are of one family: the estimated and the
//!   true distortion of the same model point, both taken to pixels with the true linear terms.
//!   Across families it is not applicable (no value), which is not a pass.
//! - **Parameters.** |f_est − f_true| / f_true with the signed bias apart, for one family and an
//!   observable f; the principal point distance in pixels where cx and cy are observable (an
//!   offset in pixels from the image centre in both families).
//! - **Coverage.** The fixed source pixels where the estimated calibration fails the checks of
//!   §3.8 (back-projection, radial derivative, fold), over the whole usable region: a separate
//!   condition, never a reason to drop a ray.
//!
//! No image transform is fitted.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::analytic::{Lens, Model};
use crate::orientation::quantile;

/// A required region of the image, in stored-grid pixels: one or more rectangles
/// `[x_min, y_min, x_max, y_max]` (inclusive).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PixelRegion {
    pub name: String,
    pub rects: Vec<[f64; 4]>,
}

impl PixelRegion {
    fn contains(&self, p: [f64; 2]) -> bool {
        self.rects.iter().any(|r| p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3])
    }
}

/// The usable source region of an image: 8-bit grey, row-major, usable where above 128 (plans/
/// fv/formats.md §7.5 "Masks").
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub width: u32,
    pub height: u32,
    pub values: Vec<u8>,
}

impl Mask {
    /// Whether a point between pixel centres is in the region: every pixel around it is usable
    /// (the nearest pixel alone takes in points up to half a pixel past the region's edge, where
    /// the true lens of a fisheye has no ray).
    fn usable(&self, p: [f64; 2]) -> bool {
        let at = |x: f64, y: f64| {
            (0.0..f64::from(self.width)).contains(&x)
                && (0.0..f64::from(self.height)).contains(&y)
                && self.values.get(y as usize * self.width as usize + x as usize).is_some_and(|&v| v > 128)
        };
        let ([x0, y0], [x1, y1]) = (p.map(f64::floor), p.map(f64::ceil));
        at(x0, y0) && at(x1, y0) && at(x0, y1) && at(x1, y1)
    }
}

/// One sensor: its true and its estimated lens, and the usable region of its images.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorPair {
    pub truth: Lens,
    pub estimated: Lens,
    pub usable: Option<Mask>,
}

/// The fixed rules of the measure (from the fixture manifest).
#[derive(Clone, Copy, Debug)]
pub struct Rules<'a> {
    /// The spacing of the fixed source pixels, in pixels.
    pub grid_px: f64,
    pub regions: &'a [PixelRegion],
    /// The valid region of an estimate of the other model family
    /// ([`crate::manifest::CameraModelSpec::other_family_radius_px`]).
    pub other_family_radius_px: Option<f64>,
    pub f_observable: bool,
    pub principal_point_observable: bool,
}

/// The fixed source pixels of an image of `width` × `height`: a grid of about `step` pixels
/// from edge to edge, both edges included.
pub fn source_pixels(width: u32, height: u32, step: f64) -> Vec<[f64; 2]> {
    let axis = |size: u32| {
        let last = f64::from(size.max(1) - 1);
        let n = (last / step.max(1.0)).ceil().max(1.0) as usize;
        (0..=n).map(move |i| last * i as f64 / n as f64)
    };
    axis(height).flat_map(|y| axis(width).map(move |x| [x, y])).collect()
}

fn same_family(a: &Model, b: &Model) -> bool {
    matches!((a, b), (Model::Frame, Model::Frame) | (Model::Fisheye { .. }, Model::Fisheye { .. }))
}

/// RMS of a list.
fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// The measure over every sensor (the rays of all sensors pooled; the parameter errors of the
/// worst sensor). `Err` when the truth itself cannot back-project a fixed pixel of its usable
/// region (a fixture fault).
pub fn measure(sensors: &[SensorPair], rules: &Rules<'_>) -> Result<BTreeMap<String, f64>, String> {
    let mut values = BTreeMap::new();
    let mut projection = Vec::new();
    let mut by_region: BTreeMap<&str, Vec<f64>> =
        rules.regions.iter().map(|r| (r.name.as_str(), vec![])).collect();
    let mut field = Vec::new();
    let mut failed = 0usize;
    let mut coverage_failures = 0usize;
    let mut rays = 0usize;
    let mut field_applicable = true;
    let mut f_worst: Option<(f64, f64)> = None;
    let mut pp_worst: Option<f64> = None;
    for s in sensors {
        let (t, e) = (&s.truth, &s.estimated);
        let family = same_family(&t.model, &e.model);
        field_applicable &= family;
        let radius = rules.other_family_radius_px.filter(|_| !family).unwrap_or(f64::INFINITY);
        let centre = [t.width, t.height].map(|n| f64::from(n) / 2.0 - 0.5);
        for px in source_pixels(t.width, t.height, rules.grid_px) {
            if s.usable.as_ref().is_some_and(|m| !m.usable(px))
                || (px[0] - centre[0]).hypot(px[1] - centre[1]) > radius
            {
                continue;
            }
            rays += 1;
            if e.checked_ray(px).is_err() {
                coverage_failures += 1;
            }
            let d = t.linear_inverse(px);
            let m = t
                .undistort(d, d)
                .ok_or_else(|| format!("the true model does not back-project pixel {px:?}"))?;
            let ray = t.checked_ray(px).map_err(|why| format!("the true model at pixel {px:?}: {why:?}"))?;
            match e.checked_pixel(&ray) {
                Ok(q) => {
                    let error = (q[0] - px[0]).hypot(q[1] - px[1]);
                    projection.push(error);
                    for region in rules.regions.iter().filter(|r| r.contains(px)) {
                        by_region.entry(region.name.as_str()).or_default().push(error);
                    }
                }
                Err(_) => failed += 1,
            }
            if family {
                let q = t.linear_pixel(e.distort(m));
                field.push((q[0] - px[0]).hypot(q[1] - px[1]));
            }
        }
        if family && rules.f_observable {
            let bias = (e.terms[0] - t.terms[0]) / t.terms[0];
            if f_worst.is_none_or(|(w, _)| bias.abs() > w) {
                f_worst = Some((bias.abs(), bias));
            }
        }
        if rules.principal_point_observable {
            let d = (e.terms[1] - t.terms[1]).hypot(e.terms[2] - t.terms[2]);
            pp_worst = Some(pp_worst.map_or(d, |w: f64| w.max(d)));
        }
    }
    values.insert("rays".into(), rays as f64);
    values.insert("failed_rays".into(), failed as f64);
    values.insert("coverage_failures".into(), coverage_failures as f64);
    values.insert("field_applicable".into(), f64::from(u8::from(field_applicable && !sensors.is_empty())));
    if !projection.is_empty() {
        values.insert("projection_rms_px".into(), rms(&projection));
        values.insert("projection_p95_px".into(), quantile(&projection, 0.95).unwrap_or(f64::NAN));
    }
    for (name, errors) in &by_region {
        if !errors.is_empty() {
            values.insert(format!("projection_rms_px_{name}"), rms(errors));
            values.insert(format!("projection_p95_px_{name}"), quantile(errors, 0.95).unwrap_or(f64::NAN));
        }
    }
    if field_applicable && !field.is_empty() {
        values.insert("field_rms_px".into(), rms(&field));
    }
    if let Some((error, bias)) = f_worst {
        values.insert("f_error".into(), error);
        values.insert("f_bias".into(), bias);
    }
    if let Some(d) = pp_worst {
        values.insert("principal_point_error_px".into(), d);
    }
    Ok(values)
}

/// The standard deviations of a sensor's estimated f, cx and cy that the run states (pixels,
/// σ0 applied), with the correlation of cx and cy; `None` for a term it did not estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub f: Option<f64>,
    pub cx: Option<f64>,
    pub cy: Option<f64>,
    pub cxy_correlation: f64,
}

/// The parameter errors in units of the run's own standard deviations, for a sensor whose
/// `spread` is known (pxc-dyxy: is a miss of the bars a bias, or what these photos hold?):
/// `f_error_sigmas` = |Δf| / σf and `f_sigma` = σf / f (relative, as `f_error`), and
/// `principal_point_sigmas`, the Mahalanobis distance of (Δcx, Δcy) under their 2 × 2
/// covariance, with `principal_point_sigma_px` = √(σcx² + σcy²); each of the sensor whose
/// ratio is largest. Reported, never judged.
pub fn in_sigmas(
    sensors: &[SensorPair],
    spread: &[Option<Spread>],
    rules: &Rules<'_>,
) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    let mut f_worst: Option<(f64, f64)> = None;
    let mut pp_worst: Option<(f64, f64)> = None;
    for (s, spread) in sensors.iter().zip(spread) {
        let Some(spread) = spread else { continue };
        let (t, e) = (&s.truth, &s.estimated);
        if same_family(&t.model, &e.model)
            && rules.f_observable
            && let Some(sf) = spread.f.filter(|v| *v > 0.0)
        {
            let ratio = (e.terms[0] - t.terms[0]).abs() / sf;
            if f_worst.is_none_or(|(w, _)| ratio > w) {
                f_worst = Some((ratio, sf / t.terms[0]));
            }
        }
        if rules.principal_point_observable
            && let (Some(sx), Some(sy)) = (spread.cx, spread.cy)
        {
            let (dx, dy) = (e.terms[1] - t.terms[1], e.terms[2] - t.terms[2]);
            let r = spread.cxy_correlation.clamp(-0.999, 0.999);
            let (u, v) = (dx / sx, dy / sy);
            let m2 = (u * u - 2.0 * r * u * v + v * v) / (1.0 - r * r);
            let ratio = m2.max(0.0).sqrt();
            if ratio.is_finite() && pp_worst.is_none_or(|(w, _)| ratio > w) {
                pp_worst = Some((ratio, sx.hypot(sy)));
            }
        }
    }
    if let Some((ratio, sigma)) = f_worst {
        values.insert("f_error_sigmas".into(), ratio);
        values.insert("f_sigma".into(), sigma);
    }
    if let Some((ratio, sigma)) = pp_worst {
        values.insert("principal_point_sigmas".into(), ratio);
        values.insert("principal_point_sigma_px".into(), sigma);
    }
    values
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    fn frame(f: f64, k1: f64) -> Lens {
        let mut terms = [0.0; 13];
        terms[0] = f;
        terms[3] = k1;
        Lens { model: Model::Frame, terms, width: 400, height: 300 }
    }

    fn rules(other_family_radius_px: Option<f64>) -> Rules<'static> {
        Rules {
            grid_px: 50.0,
            regions: &[],
            other_family_radius_px,
            f_observable: true,
            principal_point_observable: true,
        }
    }

    /// The fixed rays end where the fixture says, for a right and for a wrong estimate alike. A
    /// fisheye whose usable pixels reach its stated field has no ray for a grid point up to half a
    /// pixel past them, which made the measure "not run" (pxc-0ky2); a frame estimate of a wide
    /// fisheye is judged inside the region its fixture fixes, an estimate of the same family over
    /// the whole image.
    #[test]
    fn fixed_rays_stay_in_the_region_of_the_fixture() {
        let mut truth = frame(150.0, 0.0);
        truth.model = Model::Fisheye { max_theta: 0.9 };
        let values = (0..120_000u32)
            .map(|i| {
                let p = [f64::from(i % 400), f64::from(i / 400)];
                if truth.checked_ray(p).is_ok() { 255 } else { 0 }
            })
            .collect();
        let usable = Some(Mask { width: 400, height: 300, values });
        // Every grid spacing puts other points between the pixels beside the field's edge.
        for grid_px in [3.0, 7.0, 11.0] {
            let pair = SensorPair { truth, estimated: truth, usable: usable.clone() };
            let v = measure(&[pair], &Rules { grid_px, ..rules(None) }).unwrap();
            assert!(v["rays"] > 50.0 && v["failed_rays"] == 0.0, "{v:?}");
        }
        truth.model = Model::Fisheye { max_theta: 2.0 };
        let rays = |estimated: Lens, radius| {
            measure(&[SensorPair { truth, estimated, usable: None }], &rules(radius)).unwrap()["rays"]
        };
        let whole = rays(truth, None);
        assert_eq!(rays(truth, Some(120.0)), whole);
        assert!(rays(frame(150.0, 0.0), Some(120.0)) < 0.5 * whole);
    }

    /// Catches a distortion field compared across model families (a frame k1 and a fisheye k1
    /// act on different quantities) and a projection error that drops the rays the estimated
    /// model cannot project.
    #[test]
    fn distortion_field_is_not_applicable_across_families() {
        let rules = rules(None);
        let same = measure(
            &[SensorPair { truth: frame(300.0, -0.05), estimated: frame(300.0, -0.05), usable: None }],
            &rules,
        )
        .unwrap();
        assert!(same["field_rms_px"] < 1e-9 && same["projection_rms_px"] < 1e-9, "{same:?}");
        assert_eq!((same["failed_rays"], same["f_error"]), (0.0, 0.0));

        let mut fisheye = frame(300.0, -0.05);
        fisheye.model = Model::Fisheye { max_theta: 1.5 };
        let across =
            measure(&[SensorPair { truth: frame(300.0, -0.05), estimated: fisheye, usable: None }], &rules)
                .unwrap();
        assert_eq!(across["field_applicable"], 0.0);
        assert!(!across.contains_key("field_rms_px") && !across.contains_key("f_error"), "{across:?}");
        assert!(across["projection_rms_px"] > 1.0, "the total projection error holds across families");

        // A strong negative k1 folds before the corner: those rays fail, never vanish.
        let folded = measure(
            &[SensorPair { truth: frame(300.0, 0.0), estimated: frame(300.0, -0.6), usable: None }],
            &rules,
        )
        .unwrap();
        assert!(folded["failed_rays"] > 0.0 && folded["coverage_failures"] > 0.0, "{folded:?}");
        assert_eq!(folded["rays"], across["rays"]);
    }

    /// Catches a principal-point ratio that ignores the correlation of cx and cy: an offset along
    /// the strongly correlated direction is about one σ, the same offset across it many.
    #[test]
    fn errors_in_sigmas_use_the_principal_point_correlation() {
        let rules = rules(None);
        let moved = |dx: f64, dy: f64| {
            let mut e = frame(303.0, 0.0);
            (e.terms[1], e.terms[2]) = (dx, dy);
            [SensorPair { truth: frame(300.0, 0.0), estimated: e, usable: None }]
        };
        let spread = [Some(Spread { f: Some(1.5), cx: Some(1.0), cy: Some(1.0), cxy_correlation: 0.9 })];
        let along = in_sigmas(&moved(1.0, 1.0), &spread, &rules);
        let across = in_sigmas(&moved(1.0, -1.0), &spread, &rules);
        assert!((along["f_error_sigmas"] - 2.0).abs() < 1e-9 && (along["f_sigma"] - 0.005).abs() < 1e-12);
        assert!((along["principal_point_sigmas"] - (2.0f64 / 1.9).sqrt()).abs() < 1e-9, "{along:?}");
        assert!((across["principal_point_sigmas"] - 20.0f64.sqrt()).abs() < 1e-9, "{across:?}");
        assert!(in_sigmas(&moved(1.0, 1.0), &[None], &rules).is_empty());
    }
}
