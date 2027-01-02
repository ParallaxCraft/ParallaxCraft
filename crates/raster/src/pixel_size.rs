//! The automatic pixel size (crate document, "The automatic pixel size").

use nalgebra::{Matrix2, Matrix3x2, Vector3};
use parallaxcraft_visibility::Seen;
use serde::{Deserialize, Serialize};

use crate::grid::{Grid, PlanRect};
use crate::surface::{Scene, Top};
use crate::{PIXEL_SIZE_MAX_PLACES, PIXEL_SIZE_MIN_VALUES, PIXEL_SIZE_PLACES};

/// The outcome of the automatic pixel size.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "result", rename_all = "snake_case")]
pub enum PixelSize {
    /// The size in model units, and the places that gave a value of all places.
    Size { value: f64, places_with_value: u32, places: u32 },
    /// No place gave a value: the step chooses no size.
    NoValue { places: u32 },
}

/// One camera's view of a top point: its axial footprint (the camera depth over the focal
/// length √(fx fy) of the full-size photo, the size of one photo pixel at that depth, as the
/// cloud footprint of C6) and its photo pixels per plan area (|det J| of the Jacobian from plan
/// coordinates on the face plane to source pixels); `None` when the camera gives no valid
/// sample there.
fn observation(scene: &Scene<'_>, camera: usize, top: &Top) -> Option<(f64, f64)> {
    let cam = &scene.cameras[camera];
    if (cam.centre() - top.point).dot(&top.normal) <= 0.0 {
        return None;
    }
    let px = cam.pixel(&top.point)?;
    if cam.masked(&px) || scene.sees(cam, &top.point, top.face) != Seen::Visible {
        return None;
    }
    let p_cam = cam.rotation() * top.point + cam.pose.translation;
    let terms = cam.model.terms();
    let focal = ((terms.f + terms.b1) * terms.f).sqrt();
    let footprint = cam.depth(&p_cam)? / focal;
    let d = cam.model.project_with_derivatives(&p_cam)?;
    // The plane under the plan axes: the model normal gives dz/dx and dz/dy.
    let nm = scene.frame.to_model(&top.normal);
    if nm.z == 0.0 {
        return None;
    }
    let q = scene.frame.q();
    let dx = q * Vector3::new(1.0, 0.0, -nm.x / nm.z);
    let dy = q * Vector3::new(0.0, 1.0, -nm.y / nm.z);
    let tangent = Matrix3x2::from_columns(&[dx, dy]);
    let j: Matrix2<f64> = d.d_point * cam.rotation() * tangent;
    let density = j.determinant().abs();
    (footprint.is_finite() && footprint > 0.0 && density.is_finite() && density > 0.0)
        .then_some((footprint, density))
}

/// The values of the places of the `n` × `n` lattice over `extent` that give one: each camera's
/// axial footprint with its weight, the photo pixels it has over the place's cell; one list per
/// place.
fn lattice(scene: &Scene<'_>, extent: &PlanRect, n: u32) -> Vec<Vec<(f64, f64)>> {
    let (w, h) = (extent.max[0] - extent.min[0], extent.max[1] - extent.min[1]);
    let area = (w / n as f64) * (h / n as f64);
    // A flat extent has no area: equal cell weights then.
    let cell = if area > 0.0 { area } else { 1.0 };
    let mut places = Vec::new();
    for b in 0..n {
        for a in 0..n {
            let xy = [
                extent.min[0] + (a as f64 + 0.5) / n as f64 * w,
                extent.min[1] + (b as f64 + 0.5) / n as f64 * h,
            ];
            let Some(top) = scene.top_at(xy) else { continue };
            let views: Vec<(f64, f64)> = (0..scene.cameras.len())
                .filter_map(|c| observation(scene, c, &top))
                .map(|(footprint, density)| (footprint, density * cell))
                .collect();
            if !views.is_empty() {
                places.push(views);
            }
        }
    }
    places
}

/// The automatic pixel size over the plan extent (crate document: the lattices, finer while
/// too few places give a value).
pub fn automatic(scene: &Scene<'_>, extent: &PlanRect) -> PixelSize {
    let mut n = PIXEL_SIZE_PLACES;
    let mut best = (lattice(scene, extent, n), n);
    while best.0.len() < PIXEL_SIZE_MIN_VALUES && n < PIXEL_SIZE_MAX_PLACES {
        n *= 2;
        let finer = lattice(scene, extent, n);
        if finer.len() >= best.0.len() {
            best = (finer, n);
        }
    }
    let (places, n) = best;
    if places.is_empty() {
        // The places of the finest lattice tried.
        return PixelSize::NoValue { places: n * n };
    }
    let places_with_value = places.len() as u32;
    let mut values: Vec<(f64, f64)> = places.into_iter().flatten().collect();
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = values.iter().map(|v| v.1).sum();
    let mut acc = 0.0;
    let mut value = values[values.len() - 1].0;
    for (v, wgt) in &values {
        acc += wgt;
        if acc >= total / 2.0 {
            value = *v;
            break;
        }
    }
    PixelSize::Size { value, places_with_value, places: n * n }
}

/// The pixel size that keeps the largest side of the grid of `extent` at or below `long_side`
/// pixels (crate document, "The pixel size from a largest side"): the longer side of the
/// extent over `long_side`, or, when the outward rounding to the lattice gives one pixel more,
/// over `long_side − 1`. `None` for an extent with no length or `long_side` below 2.
pub fn for_long_side(extent: &PlanRect, long_side: u32) -> Option<f64> {
    let length = (extent.max[0] - extent.min[0]).max(extent.max[1] - extent.min[1]);
    if !(length.is_finite() && length > 0.0) || long_side < 2 {
        return None;
    }
    let side = |pixel: f64| Grid::new(extent, pixel).map_or(u32::MAX, |g| g.width.max(g.height));
    let first = length / f64::from(long_side);
    if side(first) <= long_side {
        return Some(first);
    }
    // ceil(b / p) − floor(a / p) < (b − a) / p + 2 = long_side + 1 at this size.
    let coarser = length / f64::from(long_side - 1);
    // A rounding error of the division can still land on a lattice line: one step coarser.
    Some(if side(coarser) <= long_side { coarser } else { coarser * (1.0 + 4.0 * f64::EPSILON) })
}
