//! The read-only review of a published orientation (app subplan §6.5 "Review panes (D9)",
//! "Quality values"; plans/fv/dense.md §5.15 "Review data (D9)"): `orientation.review`,
//! `orientation.cameras` and `orientation.quality`, and the tie-point values that colour the
//! pages of `orientation.points`.
//!
//! Every number comes from the records the adjustment stored (the component and the review
//! payload of the orientation): nothing is estimated again here. The answers only group them
//! (the camera table sorted, a value binned into a histogram with percentiles, the standard
//! deviation of a stored covariance diagonal) and draw the stored terms (the distortion plot
//! evaluates the camera model of the published calibration). A value not stored is `None`
//! ("not available"), never 0.

use parallaxcraft_artifact::orientation::{
    Calibration, CalibrationReview, Component, ComponentReview, GroupReview, Residuals, TiePoint,
};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_commands::review::{
    CameraRow, CameraSort, ErrorNumbers, PointValue, QualityView, RadialRow, ReviewView, STRONG_CORRELATION,
    SensorReview, SolveView, TermRow, TiePointReductionView,
};
use parallaxcraft_commands::{Query, QueryResult, Status, component_frame};
use parallaxcraft_pipeline::stages::c03_orient::read_review;
use parallaxcraft_project::ProjectError;
use parallaxcraft_types::sensor::{EffectiveTermState, FrameTerm, FrameTerms, TermState};

use crate::EngineError;
use crate::orientation_view::Opened;

/// The most rows of one `orientation.cameras` page.
pub const MAX_CAMERA_ROWS: u64 = 10_000;
/// The histogram bins of `orientation.quality` when none are asked, and the most.
pub const DEFAULT_BINS: u32 = 40;
pub const MAX_BINS: u32 = 1000;
/// The cells along the longer image side of the distortion plot.
const DISTORTION_CELLS: u32 = 16;
/// The samples of the distortion profile.
const PROFILE_SAMPLES: usize = 24;
/// The samples along each image side when the share outside the valid region is counted.
const SHARE_SAMPLES: u32 = 256;

/// Answers the three review queries for the in-process client: it opens the project read-only.
pub(crate) fn answer(node: &str, query: Query) -> QueryResult {
    let name = match &query {
        Query::OrientationReview { .. } => "orientation.review",
        Query::OrientationCameras { .. } => "orientation.cameras",
        _ => "orientation.quality",
    };
    run(node, query).unwrap_or_else(|e| {
        let status = match &e {
            EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
            EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
            _ => Status::Failed,
        };
        QueryResult::refused(name, status, e.to_string())
    })
}

fn run(node: &str, query: Query) -> Result<QueryResult, EngineError> {
    match query {
        Query::OrientationReview { project, orientation, component } => {
            let opened = Opened::open(node, &project, &orientation)?;
            let c = opened.component(component)?;
            let (group, records, not_oriented) = records(&opened, c)?;
            let mut r = QueryResult::new("orientation.review", Status::Ok);
            r.component = Some(c.id.0);
            let mut view = review(&opened, c, &group, &records);
            view.not_oriented = not_oriented;
            r.review = Some(Box::new(view));
            Ok(r)
        }
        Query::OrientationCameras { project, orientation, component, sort, descending, from, limit } => {
            if !(1..=MAX_CAMERA_ROWS).contains(&limit) {
                return Err(EngineError::Refused(format!("limit: a page holds 1 to {MAX_CAMERA_ROWS} rows")));
            }
            let start = match &from {
                None => 0,
                Some(text) => parallaxcraft_types::u64_text::parse(text)
                    .ok_or_else(|| EngineError::Refused(format!("from: {text:?} is not a row index")))?,
            };
            let opened = Opened::open(node, &project, &orientation)?;
            let c = opened.component(component)?;
            let (_, records, _) = records(&opened, c)?;
            let rows = camera_rows(&records, sort, descending);
            let total = rows.len() as u64;
            if start > total || (start == total && total > 0) {
                return Err(EngineError::Refused(format!("from: the table has {total} rows")));
            }
            let end = start.saturating_add(limit).min(total);
            let mut r = QueryResult::new("orientation.cameras", Status::Ok);
            r.component = Some(c.id.0);
            r.camera_total = Some(total);
            r.camera_rows = rows[start as usize..end as usize].to_vec();
            r.next = (end < total).then(|| end.to_string());
            Ok(r)
        }
        Query::OrientationQuality { project, orientation, component, value, min, max, bins } => {
            let bins = bins.unwrap_or(DEFAULT_BINS);
            if !(1..=MAX_BINS).contains(&bins) {
                return Err(EngineError::Refused(format!("bins: 1 to {MAX_BINS}")));
            }
            let range = range(min.as_deref(), max.as_deref())?;
            let opened = Opened::open(node, &project, &orientation)?;
            let c = opened.component(component)?;
            let mut r = QueryResult::new("orientation.quality", Status::Ok);
            r.component = Some(c.id.0);
            r.quality = Some(Box::new(quality(&opened.header.to_hex(), c, value, bins, range)));
            Ok(r)
        }
        _ => Err(EngineError::Refused("not a review query".into())),
    }
}

/// The stored records of component `c`: its adjustment group, its review numbers, and the count
/// of eligible images of the orientation that are not oriented.
fn records(opened: &Opened, c: &Component) -> Result<(GroupReview, ComponentReview, u64), EngineError> {
    let damaged = |what: String| {
        EngineError::Project(ProjectError::Damaged(format!("the orientation {}: {what}", opened.header)))
    };
    let review =
        read_review(opened.project.store(), &opened.header).map_err(|e| damaged(format!("{e:?}")))?;
    let records = review
        .components
        .iter()
        .find(|r| r.id == c.id)
        .cloned()
        .ok_or_else(|| damaged(format!("no review of component {}", c.id.0)))?;
    let group = review
        .groups
        .iter()
        .find(|g| g.components.contains(&c.id))
        .cloned()
        .ok_or_else(|| damaged(format!("no adjustment group of component {}", c.id.0)))?;
    Ok((group, records, review.not_oriented.len() as u64))
}

/// The shown range of `min` and `max` (number texts); refused when one is not a number or the
/// range is empty.
pub(crate) fn range(min: Option<&str>, max: Option<&str>) -> Result<(Option<f64>, Option<f64>), EngineError> {
    let number = |name: &str, text: Option<&str>| -> Result<Option<f64>, EngineError> {
        text.map(|t| {
            t.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| EngineError::Refused(format!("{name}: {t:?} is not a number")))
        })
        .transpose()
    };
    let (lo, hi) = (number("min", min)?, number("max", max)?);
    if let (Some(a), Some(b)) = (lo, hi)
        && a > b
    {
        return Err(EngineError::Refused(format!("min {a} is above max {b}")));
    }
    Ok((lo, hi))
}

/// Whether a value is in the shown range: every value with no range; with one, only a value
/// within it (a point with no value is not shown).
pub(crate) fn in_range(value: Option<f64>, (lo, hi): (Option<f64>, Option<f64>)) -> bool {
    if lo.is_none() && hi.is_none() {
        return true;
    }
    value.is_some_and(|v| lo.is_none_or(|lo| v >= lo) && hi.is_none_or(|hi| v <= hi))
}

/// The stored value of a tie point; none: not stored (the uncertainty ratio, pxc-z0ai) or not
/// finite.
pub(crate) fn point_value(p: &TiePoint, value: PointValue) -> Option<f64> {
    let v = match value {
        PointValue::MaxErrorPx => p.max_error_px,
        PointValue::MaxErrorNormalised => p.max_error_normalised,
        PointValue::Images => p.support.len() as f64,
        PointValue::AngleDeg => p.angle_deg,
        PointValue::MeanScalePx => p.mean_scale,
        PointValue::UncertaintyRatio => p.uncertainty_ratio?,
    };
    v.is_finite().then_some(v)
}

/// The sorted finite values.
fn sorted(values: &[Option<f64>]) -> Vec<f64> {
    let mut v: Vec<f64> = values.iter().flatten().copied().collect();
    v.sort_by(f64::total_cmp);
    v
}

/// The value at quantile `q` of sorted values (the nearest rank, as the adjustment's
/// percentiles).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    sorted[((q * (n - 1) as f64).round() as usize).min(n - 1)]
}

/// The colour scale of the values: the smallest to the 99th percentile (the largest when they
/// are equal); none without values.
pub(crate) fn scale(values: &[Option<f64>]) -> Option<[f64; 2]> {
    let s = sorted(values);
    let (lo, hi) = (*s.first()?, quantile(&s, 0.99));
    Some([lo, if hi > lo { hi } else { s[s.len() - 1] }])
}

fn quality(
    orientation: &str,
    c: &Component,
    value: PointValue,
    bins: u32,
    range: (Option<f64>, Option<f64>),
) -> QualityView {
    let values: Vec<Option<f64>> = c.points.iter().map(|p| point_value(p, value)).collect();
    let s = sorted(&values);
    let total = values.len() as u64;
    let mut q = QualityView {
        orientation: orientation.to_string(),
        component: c.id.0,
        value,
        unit: value.unit().to_string(),
        total,
        with_value: s.len() as u64,
        not_available: total - s.len() as u64,
        not_available_reason: (value == PointValue::UncertaintyRatio && s.len() < values.len())
            .then(|| "the point has no valid projection in one of its images".to_string()),
        capped: if value == PointValue::UncertaintyRatio {
            c.points.iter().filter(|p| p.uncertainty_capped).count() as u64
        } else {
            0
        },
        shown: values.iter().filter(|v| in_range(**v, range)).count() as u64,
        scale: scale(&values),
        ..QualityView::default()
    };
    let (Some(&lo), Some(&hi)) = (s.first(), s.last()) else { return q };
    let width = (hi - lo) / f64::from(bins);
    let mut counts = vec![0u64; bins as usize];
    for v in &s {
        let k = if width > 0.0 { ((v - lo) / width) as usize } else { 0 };
        counts[k.min(bins as usize - 1)] += 1;
    }
    q.low = Some(lo);
    q.high = Some(hi);
    q.bins = counts;
    q.percentiles = [("p5", 0.05), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p95", 0.95), ("p99", 0.99)]
        .iter()
        .map(|(name, at)| ((*name).to_string(), quantile(&s, *at)))
        .chain(std::iter::once(("max".to_string(), hi)))
        .collect();
    q
}

fn errors(r: &Residuals) -> ErrorNumbers {
    ErrorNumbers {
        count: r.count,
        rms_px: r.rms_px,
        mean_px: r.mean_px,
        p50_px: r.p50_px,
        p90_px: r.p90_px,
        p95_px: r.p95_px,
        max_px: r.max_px,
        rms_normalised: r.rms_normalised,
        p50_normalised: r.p50_normalised,
        p90_normalised: r.p90_normalised,
        p95_normalised: r.p95_normalised,
        max_normalised: r.max_normalised,
    }
}

/// The largest standard deviation of the rotation (degrees) and of the centre from a stored
/// 6 × 6 pose covariance (rotation first); none when it is not stored.
fn pose_sigmas(covariance: &[f64]) -> (Option<f64>, Option<f64>) {
    if covariance.len() != 36 {
        return (None, None);
    }
    let largest = |from: usize| {
        (from..from + 3)
            .map(|k| covariance[k * 6 + k])
            .try_fold(0.0f64, |m, v| (v.is_finite() && v >= 0.0).then(|| m.max(v)))
            .map(f64::sqrt)
    };
    (largest(0).map(f64::to_degrees), largest(3))
}

/// The camera table of a component, sorted by `sort` (a value not available last in either
/// direction), then by image id.
fn camera_rows(records: &ComponentReview, sort: CameraSort, descending: bool) -> Vec<CameraRow> {
    let mut rows: Vec<CameraRow> = records
        .cameras
        .iter()
        .map(|c| {
            let (rotation, position) = pose_sigmas(&c.pose_covariance);
            CameraRow {
                image: c.image.0,
                tie_points: c.tie_points,
                errors: errors(&c.residuals),
                position_sigma: position,
                rotation_sigma_deg: rotation,
            }
        })
        .collect();
    let key = |r: &CameraRow| -> Option<f64> {
        match sort {
            CameraSort::Image => Some(r.image as f64),
            CameraSort::Projections => Some(r.errors.count as f64),
            CameraSort::RmsPx => Some(r.errors.rms_px),
            CameraSort::MeanPx => Some(r.errors.mean_px),
            CameraSort::P95Px => Some(r.errors.p95_px),
            CameraSort::MaxPx => Some(r.errors.max_px),
            CameraSort::RmsNormalised => Some(r.errors.rms_normalised),
            CameraSort::MaxNormalised => Some(r.errors.max_normalised),
            CameraSort::PositionSigma => r.position_sigma,
            CameraSort::RotationSigma => r.rotation_sigma_deg,
        }
        .filter(|v| v.is_finite())
    };
    rows.sort_by(|a, b| {
        let order = match (key(a), key(b)) {
            (Some(x), Some(y)) => {
                let o = x.total_cmp(&y);
                if descending { o.reverse() } else { o }
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        };
        order.then(a.image.cmp(&b.image))
    });
    rows
}

/// The snake-case name of a serialised choice.
fn word<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_value(value).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn review(opened: &Opened, c: &Component, group: &GroupReview, records: &ComponentReview) -> ReviewView {
    let orientation = opened.header.to_hex();
    let solve = group.solves.last();
    let (covariance_datum, covariance_note) = match &records.covariance {
        Ok(k) => {
            let datum = match (k.datum.as_str(), k.reference) {
                ("fixed_camera", Some(reference)) => format!(
                    "fixed_camera: image {} fixed{}{}",
                    reference.0,
                    k.scale_image.map(|s| format!(", image {} fixes the scale", s.0)).unwrap_or_default(),
                    k.reason.as_ref().map(|r| format!(" ({r})")).unwrap_or_default()
                ),
                (d, _) => d.to_string(),
            };
            let note = if k.scaled {
                "precision of the last solve, scaled by its σ0²; conditional on the fixed and held terms"
            } else {
                "precision of the last solve, not scaled (σ0 not available); conditional on the fixed and held terms"
            };
            (Some(datum), note.to_string())
        }
        Err(reason) => (None, format!("camera precision not available: {reason}")),
    };
    let sensors = c
        .calibrations
        .iter()
        .filter_map(|k| group.calibrations.iter().find(|r| r.sensor == k.sensor).map(|r| sensor(k, r, solve)))
        .collect();
    ReviewView {
        frame: format!("{} (scale not known)", component_frame(&orientation, c.id.0)),
        orientation,
        component: c.id.0,
        components: opened.components.iter().map(|c| c.id.0).collect(),
        cameras: c.cameras.len() as u64,
        tie_points: c.points.len() as u64,
        errors: errors(&records.residuals),
        settled: c.settled,
        rank_ratio: records.rank_ratio,
        covariance_datum,
        covariance_note,
        solve: solve.map(|s| SolveView {
            round: s.round,
            stop: s.stop.clone(),
            iterations: s.iterations,
            sigma0_squared: s.sigma0_squared,
            degrees_of_freedom: s.degrees_of_freedom,
            sigma0_approximate: s.sigma0_approximate,
            loss: s.loss.clone(),
        }),
        tie_point_reduction: group.tie_points.as_ref().map(|t| TiePointReductionView {
            limit: t.limit,
            method: t.method.clone(),
            adjusted_points: t.adjusted_points,
            all_points: t.all_points,
            deferred_tracks: t.deferred_tracks,
            triangulated_points: t.triangulated_points,
            memory_whole_mib: t.memory_whole >> 20,
            memory_reduced_mib: t.memory_reduced >> 20,
        }),
        sensors,
        not_oriented: 0,
    }
}

fn sensor(
    k: &Calibration,
    r: &CalibrationReview,
    solve: Option<&parallaxcraft_artifact::orientation::SolveRecord>,
) -> SensorReview {
    let terms = FrameTerm::ALL
        .iter()
        .map(|&t| {
            let state = r.effective.iter().find(|(x, _)| *x == t).map(|(_, e)| *e);
            let group = match state {
                Some(EffectiveTermState::Estimated) => "free",
                Some(EffectiveTermState::FixedByUser | EffectiveTermState::FixedByDefault) => "fixed",
                Some(_) => "held",
                None => match r.saved.get(t) {
                    TermState::FixedByUser | TermState::FixedByDefault => "fixed",
                    _ => "held",
                },
            };
            TermRow {
                term: t.name().to_string(),
                value: r.terms.get(t),
                unit: if matches!(
                    t,
                    FrameTerm::F | FrameTerm::Cx | FrameTerm::Cy | FrameTerm::B1 | FrameTerm::B2
                ) {
                    "px".into()
                } else {
                    String::new()
                },
                saved: word(&r.saved.get(t)),
                state: state.map(|s| word(&s)).unwrap_or_else(|| "not_available".into()),
                group: group.into(),
                sigma: r.sigma.iter().find(|(x, _)| *x == t).map(|(_, s)| *s),
            }
        })
        .collect();
    let estimated: Vec<String> = r.sigma.iter().map(|(t, _)| t.name().to_string()).collect();
    let n = estimated.len();
    let correlation = if r.correlation.len() == n * n { r.correlation.clone() } else { Vec::new() };
    let mut strong = Vec::new();
    if !correlation.is_empty() {
        for a in 0..n {
            for b in a + 1..n {
                let rho = correlation[a * n + b];
                if rho.abs() >= STRONG_CORRELATION {
                    strong.push((estimated[a].clone(), estimated[b].clone(), rho));
                }
            }
        }
    }
    let sigma_label = match solve.and_then(|s| s.sigma0_squared) {
        Some(v) => format!(
            "a priori standard deviations from the observation weights (one over the feature scale), not scaled by \
             σ0²; σ0² of the last solve is {v:.4}{}",
            if solve.is_some_and(|s| s.sigma0_approximate) { " (approximate)" } else { "" }
        ),
        None => {
            "a priori standard deviations from the observation weights (one over the feature scale); σ0² not \
                 available"
                .to_string()
        }
    };
    let (w, h) = (r.residual_grid.columns, r.residual_grid.rows);
    let largest = r
        .radial
        .bins
        .iter()
        .filter(|b| b.count > 0)
        .max_by(|a, b| a.mean_px.abs().total_cmp(&b.mean_px.abs()));
    let radial_warning = r.radial.unexplained.then(|| {
        let at = largest.map_or_else(String::new, |b| {
            format!(" (mean {:+.2} px in the ring at {:.0} px from the principal point)", b.mean_px, b.radius_px)
        });
        format!(
            "The residuals show a radial pattern that the calibration model does not explain{at}: check the camera \
             model (frame or fisheye) and which distortion terms are free."
        )
    });
    let Distortion {
        columns: distortion_columns,
        rows: distortion_rows,
        grid: distortion,
        profile: distortion_profile,
    } = distortion(k);
    SensorReview {
        sensor: k.sensor.0.to_string(),
        model: word(&k.model),
        width: k.width,
        height: k.height,
        terms,
        sigma_label,
        estimated,
        correlation,
        strong,
        position_sigma_px: r.position_sigma_px,
        valid_radius_px: k.valid_radius,
        covers_image: k.covers_image,
        outside_share: outside_share(k),
        grid_columns: w,
        grid_rows: h,
        grid: r.residual_grid.cells.clone(),
        radial: r
            .radial
            .bins
            .iter()
            .map(|b| RadialRow {
                radius_px: b.radius_px,
                mean_px: b.mean_px,
                standard_error_px: b.standard_error_px,
                rms_px: b.rms_px,
                tangential_rms_px: b.tangential_rms_px,
                count: b.count,
            })
            .collect(),
        radial_warning,
        model_warning: r.unfit.map(|u| {
            format!(
                "The frame model does not project this lens: the fisheye model (f {:.0} px) explains {} image pairs \
                 better, and turns them {:.0}° from the published cameras. Do not trust the camera positions: set \
                 the camera model of the sensor to fisheye and run again.",
                u.fisheye_f, u.pairs, u.off_deg
            )
        }),
        distortion_columns,
        distortion_rows,
        distortion,
        distortion_profile,
    }
}

/// The principal point of a calibration in the pixel frame.
fn principal_point(k: &Calibration) -> nalgebra::Vector2<f64> {
    nalgebra::Vector2::new(
        f64::from(k.width) / 2.0 - 0.5 + k.terms.cx,
        f64::from(k.height) / 2.0 - 0.5 + k.terms.cy,
    )
}

/// The share of the image area outside the valid region (a disc about the principal point),
/// counted on a grid of pixel positions.
fn outside_share(k: &Calibration) -> f64 {
    if k.covers_image || k.width == 0 || k.height == 0 {
        return 0.0;
    }
    let pp = principal_point(k);
    let mut outside = 0u64;
    for j in 0..SHARE_SAMPLES {
        for i in 0..SHARE_SAMPLES {
            let x = (f64::from(i) + 0.5) / f64::from(SHARE_SAMPLES) * f64::from(k.width) - 0.5;
            let y = (f64::from(j) + 0.5) / f64::from(SHARE_SAMPLES) * f64::from(k.height) - 0.5;
            if ((x - pp.x).powi(2) + (y - pp.y).powi(2)).sqrt() > k.valid_radius {
                outside += 1;
            }
        }
    }
    outside as f64 / f64::from(SHARE_SAMPLES * SHARE_SAMPLES)
}

/// The distortion of the published terms: at ideal pixel positions (the same model with no
/// distortion terms), the displacement to the full model, on a grid and along the line from the
/// principal point to the farthest corner. Empty when the terms do not make a camera.
/// The distortion plot of a calibration: the grid size, the displacement of each cell (none
/// outside the valid region), and the radial profile (radius, radial displacement).
#[derive(Default)]
struct Distortion {
    columns: u32,
    rows: u32,
    grid: Vec<Option<[f64; 2]>>,
    profile: Vec<[f64; 2]>,
}

fn distortion(k: &Calibration) -> Distortion {
    let ideal_terms = FrameTerms { f: k.terms.f, cx: k.terms.cx, cy: k.terms.cy, ..FrameTerms::default() };
    let (Ok(full), Ok(ideal)) = (
        Camera::new(k.model, k.width, k.height, k.terms),
        Camera::new(k.model, k.width, k.height, ideal_terms),
    ) else {
        return Distortion::default();
    };
    let displacement = |q: nalgebra::Vector2<f64>| -> Option<nalgebra::Vector2<f64>> {
        let ray = ideal.back_project(&q).ok()?;
        full.project(&ray.direction.into_inner()).valid_pixel().map(|p| p - q)
    };
    let (w, h) = (f64::from(k.width), f64::from(k.height));
    let (columns, rows) = if w >= h {
        (DISTORTION_CELLS, ((f64::from(DISTORTION_CELLS) * h / w).round() as u32).max(1))
    } else {
        (((f64::from(DISTORTION_CELLS) * w / h).round() as u32).max(1), DISTORTION_CELLS)
    };
    let mut grid = Vec::with_capacity((columns * rows) as usize);
    for j in 0..rows {
        for i in 0..columns {
            let q = nalgebra::Vector2::new(
                (f64::from(i) + 0.5) / f64::from(columns) * w - 0.5,
                (f64::from(j) + 0.5) / f64::from(rows) * h - 0.5,
            );
            grid.push(displacement(q).map(|d| [d.x, d.y]));
        }
    }
    let pp = principal_point(k);
    let far = [(-0.5, -0.5), (w - 0.5, -0.5), (-0.5, h - 0.5), (w - 0.5, h - 0.5)]
        .iter()
        .map(|&(x, y)| nalgebra::Vector2::new(x, y) - pp)
        .max_by(|a, b| a.norm().total_cmp(&b.norm()))
        .unwrap_or_else(nalgebra::Vector2::zeros);
    let reach = far.norm();
    let mut profile = Vec::new();
    if reach > 0.0 {
        let u = far / reach;
        for s in 0..=PROFILE_SAMPLES {
            let radius = reach * s as f64 / PROFILE_SAMPLES as f64;
            if let Some(d) = displacement(pp + u * radius) {
                profile.push([radius, d.dot(&u)]);
            }
        }
    }
    Distortion { columns, rows, grid, profile }
}
