//! The image circle of one photo (plans/fv/sparse.md §5.1 "Usable source region"; M1-01): the
//! evidence that a circular fisheye image shows a sharp boundary on a circle, from which ingest
//! fits one circle per sensor.
//!
//! Method (all values on the luma, 0 to 1):
//!
//! 1. **Dark corners.** Each of the four corner patches (side 1/32 of the shorter side, at least
//!    4 px) has a mean below [`DARK`]. Else the photo shows no image circle and nothing more is
//!    computed (a normal photo costs four patch means, at the level of its thumbnail).
//! 2. **Edges on rays.** The photo is decoded at the level whose longer side is at most
//!    [`WORK_SIDE`] ([`work_level`]), and reduced by [`crate::reduce::halve`] when no level is
//!    that small. On each of [`RAYS`] rays from the image centre, walking in from
//!    the frame, the edge is the first sample at or above [`DARK`] (nearest sample at unit
//!    steps); it counts only when the frame end of the ray is dark and the mean of the 5 samples
//!    inside the edge exceeds the mean of the 5 outside it by at least [`CONTRAST`]: a sharp
//!    boundary, not only dark pixels (a dark cave wall gives no edge contrast on a circle).
//! 3. **Fit.** An algebraic circle fit (Kåsa) of the edge points, refitted twice on the points
//!    within [`INLIER_PX`] (work pixels) of the circle. The evidence holds when at least
//!    [`MIN_SHARE`] of all rays are inliers.
//!
//! The circle is given in the stored grid of the full image (pixel centres at integer
//! coordinates, plans/plan.md §3.8). Whether a sensor uses a circle (every image shows one, and
//! the circles agree) is the ingest's rule.

use serde::{Deserialize, Serialize};

/// A luma below this is dark.
pub const DARK: f32 = 0.06;
/// The least step of the mean luma across an edge.
pub const CONTRAST: f32 = 0.1;
/// The number of rays.
pub const RAYS: usize = 360;
/// The longest side of the work image.
pub const WORK_SIDE: usize = 1024;
/// The largest distance of an inlier edge point from the circle, work pixels.
pub const INLIER_PX: f64 = 2.0;
/// The least share of the rays whose edge is an inlier.
pub const MIN_SHARE: f64 = 0.9;

/// The image circle that one photo shows.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CircleEvidence {
    /// The centre in the stored grid, pixels.
    pub centre: [f64; 2],
    /// The radius, pixels.
    pub radius: f64,
    /// The share of the rays whose edge lies on the circle.
    pub share: f64,
}

fn patch_mean(luma: &[f32], w: usize, x0: usize, y0: usize, side: usize) -> f32 {
    let mut sum = 0.0f64;
    for y in y0..y0 + side {
        sum += luma[y * w + x0..y * w + x0 + side].iter().map(|v| f64::from(*v)).sum::<f64>();
    }
    (sum / (side * side) as f64) as f32
}

/// The circle `(cx, cy, r)` through points by the algebraic fit; `None` when degenerate.
fn fit(points: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    // Minimise Σ (x² + y² + D x + E y + F)²: the normal equations of [x y 1]·[D E F] = −(x² + y²).
    let mut m = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for [x, y] in points {
        let row = [*x, *y, 1.0];
        let rhs = -(x * x + y * y);
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += row[i] * row[j];
            }
            b[i] += row[i] * rhs;
        }
    }
    let det = |a: &[[f64; 3]; 3]| {
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    };
    let d = det(&m);
    if !d.is_finite() || d.abs() < 1e-12 {
        return None;
    }
    let solve = |k: usize| {
        let mut a = m;
        for (i, row) in a.iter_mut().enumerate() {
            row[k] = b[i];
        }
        det(&a) / d
    };
    let (dd, ee, ff) = (solve(0), solve(1), solve(2));
    let (cx, cy) = (-dd / 2.0, -ee / 2.0);
    let r2 = cx * cx + cy * cy - ff;
    (r2 > 0.0 && r2.is_finite()).then(|| (cx, cy, r2.sqrt()))
}

/// Whether the four corner patches of a luma (`width × height`) are dark (step 1 of the module
/// text): only such a photo can show an image circle. Any level of the photo can be asked.
pub fn dark_corners(luma: &[f32], width: u32, height: u32) -> bool {
    let (w, h) = (width as usize, height as usize);
    if w.checked_mul(h) != Some(luma.len()) || w < 16 || h < 16 {
        return false;
    }
    let side = (w.min(h) / 32).max(4);
    let corners = [(0, 0), (w - side, 0), (0, h - side), (w - side, h - side)];
    corners.iter().all(|&(x, y)| patch_mean(luma, w, x, y, side) < DARK)
}

/// The level of [`crate::decode_level`] that gives the work image of a photo of this size: the
/// first at most [`WORK_SIDE`] long.
pub fn work_level(width: u32, height: u32) -> u8 {
    let long = width.max(height) as usize;
    (0..crate::MAX_LEVEL).find(|l| long.div_ceil(1 << l) <= WORK_SIDE).unwrap_or(crate::MAX_LEVEL)
}

/// The image circle that a photo shows, in the stored grid, from its luma at `level` of
/// [`crate::decode_level`] (`width × height` of that level, rows from the top), or `None` when it
/// shows none.
pub fn image_circle(luma: &[f32], width: u32, height: u32, level: u8) -> Option<CircleEvidence> {
    if !dark_corners(luma, width, height) {
        return None;
    }
    let (w, h) = (width as usize, height as usize);
    let (mut work, mut ww, mut wh, mut scale) = (luma.to_vec(), w, h, 1usize << level);
    while ww.max(wh) > WORK_SIDE {
        (work, ww, wh) = crate::reduce::halve(&work, ww, wh);
        scale *= 2;
    }
    let at = |x: f64, y: f64| -> Option<f32> {
        let (xi, yi) = (x.round(), y.round());
        (xi >= 0.0 && yi >= 0.0 && (xi as usize) < ww && (yi as usize) < wh)
            .then(|| work[yi as usize * ww + xi as usize])
    };
    let (c0x, c0y) = ((ww as f64 - 1.0) / 2.0, (wh as f64 - 1.0) / 2.0);
    let mut points = Vec::new();
    for k in 0..RAYS {
        let a = std::f64::consts::TAU * k as f64 / RAYS as f64;
        let (dx, dy) = (a.cos(), a.sin());
        let samples: Vec<f32> =
            (0..).map_while(|i| at(c0x + dx * f64::from(i), c0y + dy * f64::from(i))).collect();
        if samples.last().is_none_or(|v| *v >= DARK) {
            continue;
        }
        let Some(edge) = samples.iter().rposition(|v| *v >= DARK) else { continue };
        let mean = |r: std::ops::Range<usize>| {
            let s = &samples[r];
            if s.is_empty() { None } else { Some(s.iter().sum::<f32>() / s.len() as f32) }
        };
        let inner = mean(edge.saturating_sub(5)..edge);
        let outer = mean(edge + 1..(edge + 6).min(samples.len()));
        if let (Some(i), Some(o)) = (inner, outer)
            && i - o >= CONTRAST
        {
            points.push([c0x + dx * edge as f64, c0y + dy * edge as f64]);
        }
    }
    let mut circle = fit(&points)?;
    let mut inliers = points.clone();
    for _ in 0..2 {
        let (cx, cy, r) = circle;
        inliers =
            points.iter().copied().filter(|[x, y]| ((x - cx).hypot(y - cy) - r).abs() <= INLIER_PX).collect();
        circle = fit(&inliers)?;
    }
    let share = inliers.len() as f64 / RAYS as f64;
    if share < MIN_SHARE {
        return None;
    }
    let (cx, cy, r) = circle;
    let s = scale as f64;
    Some(CircleEvidence { centre: [(cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5], radius: r * s, share })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc(w: usize, h: usize, c: [f64; 2], r: f64, inside: f32) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                if (x - c[0]).hypot(y - c[1]) <= r { inside } else { 0.01 }
            })
            .collect()
    }

    /// A circular fisheye frame gives its circle; a normal photo and a dark scene with no sharp
    /// boundary give none (sparse §5.1: darkness alone never removes pixels).
    #[test]
    fn a_sharp_circle_is_found_and_darkness_alone_is_not_one() {
        let (w, h) = (2400usize, 1800usize);
        let c = [1190.0, 905.0];
        let e = image_circle(&disc(w, h, c, 820.0, 0.6), w as u32, h as u32, 0).unwrap();
        assert!((e.centre[0] - c[0]).abs() < 3.0 && (e.centre[1] - c[1]).abs() < 3.0, "{e:?}");
        assert!((e.radius - 820.0).abs() < 4.0, "{e:?}");
        // Bright corners: no circle.
        assert_eq!(image_circle(&vec![0.5; w * h], w as u32, h as u32, 0), None);
        // Dark everywhere with a faint disc (no edge contrast): no circle.
        assert_eq!(image_circle(&disc(w, h, c, 820.0, 0.08), w as u32, h as u32, 0), None);
    }
}
