//! Virtual perspective views of a wide image (plans/fv/sparse.md §5.1, "Virtual perspective
//! views"; D19). The views are a function of the calibration and the usable source region
//! only: no image is read. Camera exports (M1-08) and dense views (M4-01) use these and make
//! none of their own.
//!
//! # Rules
//!
//! - **Faces.** The six signed axes of the physical camera frame, in the order of
//!   [`ViewFace::ALL`], each with a fixed right-handed view frame ([`ViewFace::rotation`]). A
//!   usable ray belongs to the face of its largest component, so its view z is at least 1/√3,
//!   also when its physical z is zero or negative. A face with no usable ray has no view. When
//!   every usable ray is within [`ONE_VIEW_MAX_ANGLE`] of the forward axis, the camera gets one
//!   forward view.
//! - **Extent.** The box of the perspective coordinates `q = (x/z, y/z)` of the face's rays,
//!   each side widened by the stated overlap angle and by the angle of `stride + 1` source
//!   pixels (the samples are `stride` apart), and cut at 45° plus that widening for a face
//!   (at [`MAX_VIEW_ANGLE`] in all cases).
//! - **Focal length.** `f_v = FOCAL_SAFETY · max σ_max(∂g/∂q) ÷ s`, where `g(q)` maps through the
//!   view rotation and the full physical calibration to stored source pixels and `s` is the
//!   sampling scale (source pixels per virtual pixel; 1 for full detail). The maximum is taken
//!   over the source samples in the view and a [`VIEW_GRID_SAMPLES`]² grid of the extent, valid
//!   points only. So the source detail at that scale is kept everywhere in the view.
//! - **Sampling bound** ([`ViewRequest::sampling_bound`] `Some(b)`, dense M4-01). The focal
//!   length follows the lens's sampling over the view instead of its finest stretch:
//!   `f_v = max(√(σ_hi · σ_lo), σ_hi ÷ b) ÷ s`, with `σ_hi` and `σ_lo` the largest and smallest
//!   `σ_max(∂g/∂q)` over the points of a [`VIEW_GRID_SAMPLES`]² grid of the view's extent that
//!   project into the raster. So a view is at most `b` times coarser than the photo at the
//!   chosen scale anywhere, and at most `b` times finer where `σ_hi ≤ b² σ_lo`. A view past
//!   `b² σ_lo` is finer than the photo by more than `b` somewhere (the coarse side always holds):
//!   it is cut in two at the middle of its rays' angle along x or y, whichever gives the halves
//!   fewer pixels, when they have at most [`CUT_GAIN`] of its pixels (each view's overlap and
//!   widening outweigh the oversampling a cut removes from small views, so cutting stops there);
//!   a view past `max_pixels` is cut along its longer angle. At most [`MAX_SPLIT_DEPTH`] cuts;
//!   each part is a view of its own whose axis is the centre of its rays and whose extent is its
//!   rays' widened as a face's. A view left past `b² σ_lo` keeps the finer focal length of the
//!   rule (more pixels, never a loss past `b`). Parts are numbered as tiles, depth first. A
//!   face that needs no cut is the face's view, as without the bound; more than `max_views`
//!   views in all refuses the request with the reason.
//! - **Budget.** Without the sampling bound, a view above `max_pixels` is split into k × k tiles
//!   of equal q steps (the smallest k that fits, at most [`MAX_TILES_PER_SIDE`]); more than
//!   `max_views` views in all, or a k past the limit, refuses the request with the reason. The
//!   scale is never reduced and the outer field never dropped.
//! - **Mask.** A virtual pixel is valid when its ray projects into the raster through the
//!   valid region of the calibration and its bilinear support (the 2 × 2 source pixels around
//!   the source position) is inside the raster and usable ([`VirtualView::valid_mask`]).
//! - **Coverage.** Of the usable source samples, [`VirtualViews`] counts those outside the
//!   valid region of the calibration, those whose resampling support (the 3 × 3 neighbourhood)
//!   leaves the raster or the usable region, and those inside a view.
//! - **Ids.** A view is named by the physical image, its face and its tile ([`ViewId`]); ids,
//!   rotations and order are stable for equal calibration, region, scale and overlap. Views of
//!   one image are never independent views: support is counted by [`ViewId::image`].

use nalgebra::{Matrix2, Matrix3, Rotation3, Vector2, Vector3};
use parallaxcraft_types::ImageId;
use parallaxcraft_types::sensor::FrameTerms;

use crate::{Camera, CameraModel, FrameCamera, Projection};

/// The largest angle from the forward axis at which all usable rays still get one view.
pub const ONE_VIEW_MAX_ANGLE: f64 = std::f64::consts::FRAC_PI_3;
/// No view reaches further than this from its axis (80°).
pub const MAX_VIEW_ANGLE: f64 = 80.0 * std::f64::consts::PI / 180.0;
/// The factor on the largest sampled stretch in the focal length of a view: the samples bound
/// the maximum from below.
pub const FOCAL_SAFETY: f64 = 1.02;
/// The samples per side of the grid over a view's extent in the focal-length check.
pub const VIEW_GRID_SAMPLES: usize = 33;
/// The most tiles per side when a view is split.
pub const MAX_TILES_PER_SIDE: u32 = 16;
/// The most cuts in two of one face under a sampling bound: at most 256 parts a face.
pub const MAX_SPLIT_DEPTH: u32 = 8;
/// A cut of a view past its sampling bound is taken when its halves together have at most this
/// share of the view's pixels: where the views' overlap outweighs the oversampling a cut
/// removes, cutting stops.
pub const CUT_GAIN: f64 = 0.8;

/// The face of a view: the signed axis of the physical camera frame it looks along.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ViewFace {
    /// +z.
    Forward,
    /// +x.
    Right,
    /// −x.
    Left,
    /// +y.
    Down,
    /// −y.
    Up,
    /// −z.
    Back,
}

impl ViewFace {
    /// The faces in their stable order.
    pub const ALL: [ViewFace; 6] =
        [ViewFace::Forward, ViewFace::Right, ViewFace::Left, ViewFace::Down, ViewFace::Up, ViewFace::Back];

    /// The rotation from the physical camera frame to the view frame: rows are the view's x
    /// (right), y (down) and z (the face axis), right-handed.
    pub fn rotation(self) -> Rotation3<f64> {
        let (x, y, z) = match self {
            ViewFace::Forward => ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ViewFace::Right => ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
            ViewFace::Left => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]),
            ViewFace::Down => ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
            ViewFace::Up => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
            ViewFace::Back => ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]),
        };
        let m = Matrix3::new(x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]);
        Rotation3::from_matrix_unchecked(m)
    }

    /// The face whose axis is closest to a direction (the largest signed component; ties go
    /// to the earlier face).
    pub fn of(direction: &Vector3<f64>) -> ViewFace {
        let mut best = ViewFace::Forward;
        let mut best_dot = f64::NEG_INFINITY;
        for face in ViewFace::ALL {
            let dot = (face.rotation() * direction).z;
            if dot > best_dot {
                best = face;
                best_dot = dot;
            }
        }
        best
    }
}

/// The id of a view: the physical image, the face and the tile (row-major; 0 when the view is
/// not split).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ViewId {
    pub image: ImageId,
    pub face: ViewFace,
    pub tile: u16,
}

/// What the caller states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewRequest {
    /// The physical image the views are of.
    pub image: ImageId,
    /// The sampling scale `s`, source pixels per virtual pixel (1 keeps full detail).
    pub scale: f64,
    /// The overlap of neighbouring views, as an angle (radians, below π/8).
    pub overlap: f64,
    /// The most pixels of one view; a larger view is split.
    pub max_pixels: u64,
    /// The most views in all.
    pub max_views: usize,
    /// The step of the source samples, in pixels (1 samples every pixel).
    pub stride: u32,
    /// The most loss of sampling against `scale`, either way (at least 1; module document):
    /// None gives every view the finest sampling over it (the source detail kept everywhere).
    pub sampling_bound: Option<f64>,
}

/// One virtual perspective view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualView {
    pub id: ViewId,
    /// From the physical camera frame to the view frame.
    pub rotation: Rotation3<f64>,
    /// The perspective camera of the view: a pinhole at the view size.
    pub camera: FrameCamera,
}

/// The views of one image, with the coverage of its usable source region.
#[derive(Clone, Debug, PartialEq)]
pub struct VirtualViews {
    pub views: Vec<VirtualView>,
    /// Usable source samples.
    pub samples: usize,
    /// Samples outside the valid region of the calibration.
    pub outside_region: usize,
    /// Samples inside the region whose resampling support leaves the raster or the usable
    /// region.
    pub lost_to_support: usize,
    /// Samples inside the region, with their support, inside a view.
    pub covered: usize,
}

impl VirtualViews {
    /// The covered share of the usable source region, apart from the samples lost to
    /// resampling support.
    pub fn covered_share(&self) -> f64 {
        let base = self.samples - self.lost_to_support;
        if base == 0 { 0.0 } else { self.covered as f64 / base as f64 }
    }
}

/// Why no views were made.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum ViewRefusal {
    /// A stated value is out of range.
    #[error("the view request is invalid: {0}")]
    Request(&'static str),
    /// The views at the stated scale exceed the budget.
    #[error(
        "the {face:?} view needs {pixels} pixels at the stated scale, past the budget of {max_pixels} per view and {max_views} views"
    )]
    OverBudget { face: ViewFace, pixels: u64, max_pixels: u64, max_views: usize },
    /// No usable source pixel is inside the valid region of the calibration.
    #[error("no usable source ray")]
    NoUsableRay,
}

/// Builds the views of one image (module document).
pub fn virtual_views(
    camera: &Camera,
    usable: &dyn Fn(u32, u32) -> bool,
    request: &ViewRequest,
) -> Result<VirtualViews, ViewRefusal> {
    if !(request.scale.is_finite() && request.scale > 0.0) {
        return Err(ViewRefusal::Request("the scale is not positive"));
    }
    if !(request.overlap >= 0.0 && request.overlap < std::f64::consts::FRAC_PI_8) {
        return Err(ViewRefusal::Request("the overlap is not in [0, π/8)"));
    }
    if request.stride == 0 || request.max_pixels == 0 || request.max_views == 0 {
        return Err(ViewRefusal::Request("a stride or budget of 0"));
    }
    if request.sampling_bound.is_some_and(|b| !(b.is_finite() && b >= 1.0)) {
        return Err(ViewRefusal::Request("the sampling bound is below 1"));
    }
    let (w, h) = camera.size();
    let usable_at = |x: i64, y: i64| {
        x >= 0 && y >= 0 && x < i64::from(w) && y < i64::from(h) && usable(x as u32, y as u32)
    };
    let axis = |n: u32| {
        let mut v: Vec<u32> = (0..n).step_by(request.stride as usize).collect();
        if v.last() != Some(&(n - 1)) {
            v.push(n - 1);
        }
        v
    };
    // The usable source samples and their rays.
    let mut samples = 0;
    let mut outside_region = 0;
    let mut rays: Vec<(Vector3<f64>, bool)> = Vec::new();
    for &y in &axis(h) {
        for &x in &axis(w) {
            if !usable(x, y) {
                continue;
            }
            samples += 1;
            match camera.back_project(&Vector2::new(f64::from(x), f64::from(y))) {
                Ok(ray) => {
                    let (xi, yi) = (i64::from(x), i64::from(y));
                    let support = (-1..=1).all(|dy| (-1..=1).all(|dx| usable_at(xi + dx, yi + dy)));
                    rays.push((ray.direction.into_inner(), support));
                }
                Err(_) => outside_region += 1,
            }
        }
    }
    if rays.is_empty() {
        return Err(ViewRefusal::NoUsableRay);
    }
    // The angle of `stride + 1` source pixels: q per pixel is 1/σ_min of ∂g/∂q.
    let mut pixel_angle: f64 = 0.0;
    for (b, _) in &rays {
        let face = ViewFace::of(b);
        let v = face.rotation() * b;
        if let Some(m) = stretch(camera, face, &Vector2::new(v.x / v.z, v.y / v.z)) {
            pixel_angle = pixel_angle.max(1.0 / singular_values(&m).1);
        }
    }
    let widen = request.overlap + (f64::from(request.stride) + 1.0) * pixel_angle;
    let forward_only = rays.iter().all(|(b, _)| b.z > 0.0 && b.z.acos() <= ONE_VIEW_MAX_ANGLE);
    // The extent of each face, in q.
    let mut extents: Vec<(ViewFace, Vector2<f64>, Vector2<f64>)> = Vec::new();
    for face in ViewFace::ALL {
        let r = face.rotation();
        let mut lo = Vector2::repeat(f64::INFINITY);
        let mut hi = Vector2::repeat(f64::NEG_INFINITY);
        for (b, _) in &rays {
            if (forward_only && face != ViewFace::Forward) || (!forward_only && ViewFace::of(b) != face) {
                continue;
            }
            let v = r * b;
            let q = Vector2::new(v.x / v.z, v.y / v.z);
            lo = lo.inf(&q);
            hi = hi.sup(&q);
        }
        if lo.x > hi.x {
            continue;
        }
        let cap = if forward_only {
            MAX_VIEW_ANGLE
        } else {
            (std::f64::consts::FRAC_PI_4 + widen).min(MAX_VIEW_ANGLE)
        };
        let grow = |q: f64, sign: f64| (q.atan() + sign * widen).clamp(-cap, cap).tan();
        let lo = Vector2::new(grow(lo.x, -1.0), grow(lo.y, -1.0));
        let hi = Vector2::new(grow(hi.x, 1.0), grow(hi.y, 1.0));
        extents.push((face, lo, hi));
    }
    // The views: focal length, size, tiles.
    let mut views = Vec::new();
    if let Some(bound) = request.sampling_bound {
        for (face, _, _) in &extents {
            let own: Vec<Vector3<f64>> = rays
                .iter()
                .filter(|(b, _)| forward_only || ViewFace::of(b) == *face)
                .map(|(b, _)| *b)
                .collect();
            let cap = if forward_only {
                MAX_VIEW_ANGLE
            } else {
                (std::f64::consts::FRAC_PI_4 + widen).min(MAX_VIEW_ANGLE)
            };
            let part = Part { face: *face, rotation: face.rotation(), rays: own };
            let mut parts = Vec::new();
            split_part(camera, request, bound, widen, cap, part, 0, &mut parts)?;
            if views.len() + parts.len() > request.max_views {
                let pixels = parts.iter().map(|(_, c)| u64::from(c.size().0) * u64::from(c.size().1)).sum();
                return Err(ViewRefusal::OverBudget {
                    face: *face,
                    pixels,
                    max_pixels: request.max_pixels,
                    max_views: request.max_views,
                });
            }
            for (tile, (rotation, view_camera)) in parts.into_iter().enumerate() {
                let tile =
                    u16::try_from(tile).map_err(|_| ViewRefusal::Request("too many parts of a face"))?;
                views.push(VirtualView {
                    id: ViewId { image: request.image, face: *face, tile },
                    rotation,
                    camera: view_camera,
                });
            }
        }
        return Ok(coverage(views, &rays, samples, outside_region));
    }
    for (face, lo, hi) in extents {
        let r = face.rotation();
        let mut most: f64 = 0.0;
        for (b, _) in &rays {
            let v = r * b;
            if v.z <= 0.0 {
                continue;
            }
            let q = Vector2::new(v.x / v.z, v.y / v.z);
            let inside = q.x >= lo.x && q.y >= lo.y && q.x <= hi.x && q.y <= hi.y;
            if inside && let Some(m) = stretch(camera, face, &q) {
                most = most.max(singular_values(&m).0);
            }
        }
        let n = VIEW_GRID_SAMPLES;
        for i in 0..n {
            for j in 0..n {
                let t = |k: usize| k as f64 / (n - 1) as f64;
                let q = Vector2::new(lo.x + (hi.x - lo.x) * t(i), lo.y + (hi.y - lo.y) * t(j));
                if let Some(m) = stretch(camera, face, &q) {
                    most = most.max(singular_values(&m).0);
                }
            }
        }
        if most <= 0.0 {
            continue;
        }
        let f_v = FOCAL_SAFETY * most / request.scale;
        let full_w = ((hi.x - lo.x) * f_v).ceil().max(1.0);
        let full_h = ((hi.y - lo.y) * f_v).ceil().max(1.0);
        let pixels = full_w * full_h;
        let over = |k: u32| {
            let k = f64::from(k);
            (full_w / k).ceil() * (full_h / k).ceil() > request.max_pixels as f64
        };
        let refuse = ViewRefusal::OverBudget {
            face,
            pixels: pixels.min(u64::MAX as f64) as u64,
            max_pixels: request.max_pixels,
            max_views: request.max_views,
        };
        let Some(k) = (1..=MAX_TILES_PER_SIDE).find(|&k| !over(k)) else {
            return Err(refuse);
        };
        if views.len() + (k * k) as usize > request.max_views {
            return Err(refuse);
        }
        let tile_w = (full_w / f64::from(k)).ceil();
        let tile_h = (full_h / f64::from(k)).ceil();
        for j in 0..k {
            for i in 0..k {
                let x0 = tile_w * f64::from(i);
                let y0 = tile_h * f64::from(j);
                let tw = tile_w.min(full_w - x0);
                let th = tile_h.min(full_h - y0);
                if tw < 1.0 || th < 1.0 {
                    continue;
                }
                // Pixel −0.5 of the tile is q = lo + x0 / f_v.
                let (wt, ht) = (tw as u32, th as u32);
                let ppx = -0.5 - lo.x * f_v - x0;
                let ppy = -0.5 - lo.y * f_v - y0;
                let terms = FrameTerms {
                    cx: ppx - (f64::from(wt) / 2.0 - 0.5),
                    cy: ppy - (f64::from(ht) / 2.0 - 0.5),
                    ..FrameTerms::pinhole(f_v)
                };
                let Ok(view_camera) = FrameCamera::new(wt, ht, terms) else {
                    return Err(ViewRefusal::Request("a view calibration is invalid"));
                };
                let tile = u16::try_from(j * k + i).map_err(|_| refuse)?;
                views.push(VirtualView {
                    id: ViewId { image: request.image, face, tile },
                    rotation: r,
                    camera: view_camera,
                });
            }
        }
    }
    Ok(coverage(views, &rays, samples, outside_region))
}

/// The views with the coverage of the usable source samples.
fn coverage(
    views: Vec<VirtualView>,
    rays: &[(Vector3<f64>, bool)],
    samples: usize,
    outside_region: usize,
) -> VirtualViews {
    let mut lost_to_support = 0;
    let mut covered = 0;
    for (b, support) in rays {
        if !support {
            lost_to_support += 1;
            continue;
        }
        if views.iter().any(|v| matches!(v.camera.project(&(v.rotation * b)), Projection::InRaster(_))) {
            covered += 1;
        }
    }
    VirtualViews { views, samples, outside_region, lost_to_support, covered }
}

/// A part of a face under a sampling bound: its view frame and the rays it holds.
struct Part {
    face: ViewFace,
    rotation: Rotation3<f64>,
    rays: Vec<Vector3<f64>>,
}

/// The box of the perspective coordinates of rays in a view frame (rays with z > 0 only).
fn ray_box(rotation: &Rotation3<f64>, rays: &[Vector3<f64>]) -> Option<(Vector2<f64>, Vector2<f64>)> {
    let mut lo = Vector2::repeat(f64::INFINITY);
    let mut hi = Vector2::repeat(f64::NEG_INFINITY);
    for b in rays {
        let v = rotation * b;
        if v.z <= 0.0 {
            continue;
        }
        let q = Vector2::new(v.x / v.z, v.y / v.z);
        lo = lo.inf(&q);
        hi = hi.sup(&q);
    }
    (lo.x <= hi.x).then_some((lo, hi))
}

/// The largest and smallest `σ_max(∂g/∂q)` over a grid of an extent, at the points that
/// project into the raster.
fn sampling_range(
    camera: &Camera,
    rotation: &Rotation3<f64>,
    lo: &Vector2<f64>,
    hi: &Vector2<f64>,
) -> Option<(f64, f64)> {
    let n = VIEW_GRID_SAMPLES;
    let inverse = rotation.inverse();
    let (mut most, mut least) = (0.0_f64, f64::INFINITY);
    for i in 0..n {
        for j in 0..n {
            let t = |k: usize| k as f64 / (n - 1) as f64;
            let q = Vector2::new(lo.x + (hi.x - lo.x) * t(i), lo.y + (hi.y - lo.y) * t(j));
            if !matches!(camera.project(&(inverse * Vector3::new(q.x, q.y, 1.0))), Projection::InRaster(_)) {
                continue;
            }
            if let Some(m) = stretch_by(camera, rotation, &q) {
                let s = singular_values(&m).0;
                if s > 0.0 {
                    most = most.max(s);
                    least = least.min(s);
                }
            }
        }
    }
    (most > 0.0).then_some((most, least))
}

/// A part's view before it is made: its widened extent, the range of its sampling and its focal
/// length and size under the bound.
struct Planned {
    lo: Vector2<f64>,
    hi: Vector2<f64>,
    most: f64,
    least: f64,
    f_v: f64,
    w: f64,
    h: f64,
}

impl Planned {
    fn ratio(&self) -> f64 {
        self.most / self.least
    }
}

/// The view of a part under the bound `bound`: its rays' box in its frame widened by `widen`
/// (cut at `cap`), and the focal length of the module document. None: it sees nothing of the
/// raster.
fn plan_part(camera: &Camera, part: &Part, scale: f64, bound: f64, widen: f64, cap: f64) -> Option<Planned> {
    let (lo, hi) = ray_box(&part.rotation, &part.rays)?;
    let grow = |q: f64, sign: f64| (q.atan() + sign * widen).clamp(-cap, cap).tan();
    let lo = Vector2::new(grow(lo.x, -1.0), grow(lo.y, -1.0));
    let hi = Vector2::new(grow(hi.x, 1.0), grow(hi.y, 1.0));
    let (most, least) = sampling_range(camera, &part.rotation, &lo, &hi)?;
    let f_v = (most * least).sqrt().max(most / bound) / scale;
    let w = ((hi.x - lo.x) * f_v).ceil().max(1.0);
    let h = ((hi.y - lo.y) * f_v).ceil().max(1.0);
    Some(Planned { lo, hi, most, least, f_v, w, h })
}

/// The two halves of a part, cut at the middle of its rays' angle along x or y; each with its
/// axis at the centre of its rays. None when a half has no ray.
fn halves(part: &Part, along_x: bool) -> Option<[Part; 2]> {
    let (lo, hi) = ray_box(&part.rotation, &part.rays)?;
    let mid = if along_x { (lo.x.atan() + hi.x.atan()) / 2.0 } else { (lo.y.atan() + hi.y.atan()) / 2.0 };
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for b in &part.rays {
        let v = part.rotation * b;
        let a = if along_x { v.x.atan2(v.z) } else { v.y.atan2(v.z) };
        if a < mid { first.push(*b) } else { second.push(*b) }
    }
    if first.is_empty() || second.is_empty() {
        return None;
    }
    let child = |rays: Vec<Vector3<f64>>| -> Option<Part> {
        let (clo, chi) = ray_box(&part.rotation, &rays)?;
        let centre = Vector2::new(
            ((clo.x.atan() + chi.x.atan()) / 2.0).tan(),
            ((clo.y.atan() + chi.y.atan()) / 2.0).tan(),
        );
        let axis = (part.rotation.inverse() * Vector3::new(centre.x, centre.y, 1.0)).normalize();
        Some(Part { face: part.face, rotation: axis_rotation(&axis), rays })
    };
    Some([child(first)?, child(second)?])
}

/// The views of a part under the sampling bound `bound` (module document), depth first. A part
/// past the bound is cut in two along the axis whose halves come nearer the bound, when they do
/// (the overlap of each view bounds how far cutting helps); a part past `max_pixels` is cut along
/// its longer angle. A part left past the bound keeps the finer focal length of the rule.
#[allow(clippy::too_many_arguments)]
fn split_part(
    camera: &Camera,
    request: &ViewRequest,
    bound: f64,
    widen: f64,
    cap: f64,
    part: Part,
    depth: u32,
    out: &mut Vec<(Rotation3<f64>, FrameCamera)>,
) -> Result<(), ViewRefusal> {
    let Some(planned) = plan_part(camera, &part, request.scale, bound, widen, cap) else { return Ok(()) };
    let over_budget = planned.w * planned.h > request.max_pixels as f64;
    let over_bound = planned.ratio() > bound * bound * (1.0 + 1e-9);
    if (over_budget || over_bound) && depth < MAX_SPLIT_DEPTH {
        // The pixels of the views of the halves of a cut (a half that sees nothing has none).
        let pixels = |halves: &[Part; 2]| -> f64 {
            halves
                .iter()
                .filter_map(|h| plan_part(camera, h, request.scale, bound, widen, cap))
                .map(|p| p.w * p.h)
                .sum()
        };
        let cuts: Vec<([Part; 2], f64)> = [true, false]
            .into_iter()
            .filter_map(|x| halves(&part, x))
            .map(|h| {
                let n = pixels(&h);
                (h, n)
            })
            .collect();
        let (lo, hi) = (planned.lo, planned.hi);
        let longer_x = hi.x.atan() - lo.x.atan() >= hi.y.atan() - lo.y.atan();
        let chosen = if over_bound {
            // The cut of the fewer pixels, when it saves pixels by the factor CUT_GAIN at least.
            cuts.into_iter()
                .filter(|(_, n)| *n < planned.w * planned.h * CUT_GAIN || over_budget)
                .min_by(|a, b| a.1.total_cmp(&b.1))
        } else {
            let mut cuts = cuts;
            let i = if cuts.len() == 2 && !longer_x { 1 } else { 0 };
            (i < cuts.len()).then(|| cuts.swap_remove(i))
        };
        if let Some((parts, _)) = chosen {
            for child in parts {
                split_part(camera, request, bound, widen, cap, child, depth + 1, out)?;
            }
            return Ok(());
        }
    }
    if over_budget {
        return Err(ViewRefusal::OverBudget {
            face: part.face,
            pixels: (planned.w * planned.h).min(u64::MAX as f64) as u64,
            max_pixels: request.max_pixels,
            max_views: request.max_views,
        });
    }
    let Planned { lo, f_v, w, h, .. } = planned;
    let terms = FrameTerms {
        cx: -0.5 - lo.x * f_v - (w / 2.0 - 0.5),
        cy: -0.5 - lo.y * f_v - (h / 2.0 - 0.5),
        ..FrameTerms::pinhole(f_v)
    };
    let view_camera = FrameCamera::new(w as u32, h as u32, terms)
        .map_err(|_| ViewRefusal::Request("a view calibration is invalid"))?;
    out.push((part.rotation, view_camera));
    Ok(())
}

impl VirtualView {
    /// The ray of a virtual pixel in the physical camera frame (unit).
    pub fn ray(&self, pixel: &Vector2<f64>) -> Vector3<f64> {
        let pp = self.camera.principal_point();
        let f = self.camera.terms().f;
        let v = Vector3::new((pixel.x - pp.x) / f, (pixel.y - pp.y) / f, 1.0);
        (self.rotation.inverse() * v).normalize()
    }

    /// The stored source pixel of a virtual pixel: its ray projected through the full
    /// physical calibration, when that is valid and inside the raster.
    pub fn source_pixel(&self, physical: &Camera, pixel: &Vector2<f64>) -> Option<Vector2<f64>> {
        match physical.project(&self.ray(pixel)) {
            Projection::InRaster(p) => Some(p),
            _ => None,
        }
    }

    /// The valid mask of the view, row-major: a source pixel exists and its bilinear support
    /// is inside the raster and usable.
    pub fn valid_mask(&self, physical: &Camera, usable: &dyn Fn(u32, u32) -> bool) -> Vec<bool> {
        let (w, h) = self.camera.size();
        let (sw, sh) = physical.size();
        let mut mask = Vec::with_capacity(w as usize * h as usize);
        for v in 0..h {
            for u in 0..w {
                let ok =
                    self.source_pixel(physical, &Vector2::new(f64::from(u), f64::from(v))).is_some_and(|p| {
                        let (x0, y0) = (p.x.floor(), p.y.floor());
                        x0 >= 0.0
                            && y0 >= 0.0
                            && x0 + 1.0 < f64::from(sw)
                            && y0 + 1.0 < f64::from(sh)
                            && [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
                                .iter()
                                .all(|(dx, dy)| usable((x0 + dx) as u32, (y0 + dy) as u32))
                    });
                mask.push(ok);
            }
        }
        mask
    }
}

/// The tile number of a directed view ([`directed_view`]): it is not one of the fixed set.
pub const DIRECTED_TILE: u16 = u16::MAX;

/// The steps of [`cone_axis`]: its axis is within about a degree of the smallest cone's.
const CONE_STEPS: u32 = 100;

/// The axis (unit) of a small circular cone around `directions` (rays in a camera's frame): the
/// centre of the smallest ball around the unit directions, found by moving towards the farthest of
/// them in shrinking steps (Badoiu and Clarkson, 2003), lies on that of the smallest cone. That
/// holds within a half space; past it (a very wide lens) the camera's own axis can be nearer to
/// all of them, so it and the mean are tried too, and the one whose farthest direction is nearest
/// is taken. None for no direction.
fn cone_axis(directions: &[Vector3<f64>]) -> Option<Vector3<f64>> {
    let unit: Vec<Vector3<f64>> = directions.iter().filter_map(|d| d.try_normalize(0.0)).collect();
    let mean = unit.iter().sum::<Vector3<f64>>() / unit.len().max(1) as f64;
    let mut centre = mean;
    for k in 1..=CONE_STEPS {
        let far = unit
            .iter()
            .max_by(|a, b| (*a - centre).norm_squared().total_cmp(&(*b - centre).norm_squared()))?;
        centre += (far - centre) / f64::from(k + 1);
    }
    let least = |axis: &Vector3<f64>| unit.iter().map(|d| d.dot(axis)).fold(f64::INFINITY, f64::min);
    [centre, mean, Vector3::z()]
        .iter()
        .filter_map(|c| c.try_normalize(1e-6))
        .max_by(|a, b| least(a).total_cmp(&least(b)))
}

/// A perspective view of `camera` looking along the axis of a small cone around `directions` (rays
/// in the physical camera frame), for reading a wide image as a matching neighbour: its extent is
/// the box of the directions within [`MAX_VIEW_ANGLE`] of that axis, widened by `margin` (radians)
/// on each side and cut at [`MAX_VIEW_ANGLE`]; its focal length follows the rule of the fixed views
/// (`FOCAL_SAFETY · max σ_max(∂g/∂q) ÷ scale` over a grid of the extent, or under a sampling
/// bound its rule over the grid points that project into the raster), lowered only as far as
/// `max_pixels` needs. The view frame has its z on the axis and its x in the plane of the
/// physical x axis and the axis (the identity when the axis is the physical z). Its id has the
/// face nearest the axis and the tile [`DIRECTED_TILE`].
pub fn directed_view(
    camera: &Camera,
    image: ImageId,
    directions: &[Vector3<f64>],
    scale: f64,
    margin: f64,
    max_pixels: u64,
    sampling_bound: Option<f64>,
) -> Result<VirtualView, ViewRefusal> {
    if !(scale.is_finite() && scale > 0.0 && margin.is_finite() && margin >= 0.0) || max_pixels == 0 {
        return Err(ViewRefusal::Request("a scale, margin or budget out of range"));
    }
    let Some(axis) = cone_axis(directions) else { return Err(ViewRefusal::NoUsableRay) };
    let rotation = axis_rotation(&axis);
    let cos_max = MAX_VIEW_ANGLE.cos();
    let mut lo = Vector2::repeat(f64::INFINITY);
    let mut hi = Vector2::repeat(f64::NEG_INFINITY);
    for d in directions {
        let v = rotation * d;
        if v.z > cos_max * v.norm() {
            let q = Vector2::new(v.x / v.z, v.y / v.z);
            lo = lo.inf(&q);
            hi = hi.sup(&q);
        }
    }
    if lo.x > hi.x {
        return Err(ViewRefusal::NoUsableRay);
    }
    let grow = |q: f64, sign: f64| (q.atan() + sign * margin).clamp(-MAX_VIEW_ANGLE, MAX_VIEW_ANGLE).tan();
    let lo = Vector2::new(grow(lo.x, -1.0), grow(lo.y, -1.0));
    let hi = Vector2::new(grow(hi.x, 1.0), grow(hi.y, 1.0));
    let mut f_v = if let Some(bound) = sampling_bound {
        if !(bound.is_finite() && bound >= 1.0) {
            return Err(ViewRefusal::Request("the sampling bound is below 1"));
        }
        let Some((most, least)) = sampling_range(camera, &rotation, &lo, &hi) else {
            return Err(ViewRefusal::NoUsableRay);
        };
        (most * least).sqrt().max(most / bound) / scale
    } else {
        let n = VIEW_GRID_SAMPLES;
        let mut most: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let t = |k: usize| k as f64 / (n - 1) as f64;
                let q = Vector2::new(lo.x + (hi.x - lo.x) * t(i), lo.y + (hi.y - lo.y) * t(j));
                if let Some(m) = stretch_by(camera, &rotation, &q) {
                    most = most.max(singular_values(&m).0);
                }
            }
        }
        if most <= 0.0 {
            return Err(ViewRefusal::NoUsableRay);
        }
        FOCAL_SAFETY * most / scale
    };
    let area = (hi.x - lo.x) * (hi.y - lo.y);
    if area * f_v * f_v > max_pixels as f64 {
        f_v = (max_pixels as f64 / area).sqrt() * 0.999;
    }
    let w = ((hi.x - lo.x) * f_v).ceil().max(1.0);
    let h = ((hi.y - lo.y) * f_v).ceil().max(1.0);
    let terms = FrameTerms {
        cx: -0.5 - lo.x * f_v - (w / 2.0 - 0.5),
        cy: -0.5 - lo.y * f_v - (h / 2.0 - 0.5),
        ..FrameTerms::pinhole(f_v)
    };
    let view_camera = FrameCamera::new(w as u32, h as u32, terms)
        .map_err(|_| ViewRefusal::Request("a view calibration is invalid"))?;
    Ok(VirtualView {
        id: ViewId { image, face: ViewFace::of(&axis), tile: DIRECTED_TILE },
        rotation,
        camera: view_camera,
    })
}

/// A stereographic view of a camera: point `p` of the view frame is at
/// `c + f · (p.x, p.y) / stereographic_divisor(p)`. It holds directions far past the 90° of a
/// perspective view, keeps angles, and its sampling grows only as `1 / cos²(θ/2)` with the angle
/// θ from its axis (a perspective view's as `1 / cos² θ`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideView {
    /// The physical camera frame to the view frame.
    pub rotation: Rotation3<f64>,
    pub width: u32,
    pub height: u32,
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
}

/// The largest angle from the axis of a [`WideView`].
pub const WIDE_VIEW_ANGLE: f64 = 150.0 * std::f64::consts::PI / 180.0;

/// What the x and y of a point are divided by in a stereographic view (its z in a perspective
/// one): zero only opposite the axis.
pub fn stereographic_divisor(p: &Vector3<f64>) -> f64 {
    0.5 * (p.norm() + p.z)
}

/// The direction at the stereographic coordinates `(x, y)`; its [`stereographic_divisor`] is 1.
pub fn stereographic_ray(x: f64, y: f64) -> Vector3<f64> {
    Vector3::new(x, y, 1.0 - 0.25 * (x * x + y * y))
}

/// The stereographic view of `camera` around `directions` (rays in the physical camera frame), for
/// reading a wide image as a matching neighbour: its axis is that of a small cone around them, its
/// extent the box of those within [`WIDE_VIEW_ANGLE`] of the axis, each
/// widened by `margin` (radians); its focal length follows the sampling bound of the fixed views
/// over the extent, lowered only as far as `max_pixels` needs.
pub fn wide_view(
    camera: &Camera,
    directions: &[Vector3<f64>],
    margin: f64,
    max_pixels: u64,
    sampling_bound: f64,
) -> Result<WideView, ViewRefusal> {
    if !(margin.is_finite() && margin >= 0.0 && sampling_bound.is_finite() && sampling_bound >= 1.0)
        || max_pixels == 0
    {
        return Err(ViewRefusal::Request("a margin, budget or sampling bound out of range"));
    }
    let Some(axis) = cone_axis(directions) else { return Err(ViewRefusal::NoUsableRay) };
    let rotation = axis_rotation(&axis);
    let cos_max = WIDE_VIEW_ANGLE.cos();
    let mut lo = Vector2::repeat(f64::INFINITY);
    let mut hi = Vector2::repeat(f64::NEG_INFINITY);
    for d in directions {
        let v = rotation * d;
        if v.z > cos_max * v.norm() {
            let q = v.xy() / stereographic_divisor(&v);
            // An angle at q is this much longer in the view than at its axis.
            let grow = Vector2::repeat(margin * (1.0 + 0.25 * q.norm_squared()));
            lo = lo.inf(&(q - grow));
            hi = hi.sup(&(q + grow));
        }
    }
    if lo.x > hi.x {
        return Err(ViewRefusal::NoUsableRay);
    }
    let back = rotation.inverse();
    let n = VIEW_GRID_SAMPLES;
    let (mut most, mut least) = (0.0f64, f64::INFINITY);
    for i in 0..n {
        for j in 0..n {
            let t = |k: usize| k as f64 / (n - 1) as f64;
            let q = Vector2::new(lo.x + (hi.x - lo.x) * t(i), lo.y + (hi.y - lo.y) * t(j));
            let p = back * stereographic_ray(q.x, q.y);
            if !matches!(camera.project(&p), Projection::InRaster(_)) {
                continue;
            }
            let Some(d) = camera.project_with_derivatives(&p) else { continue };
            let a = d.d_point * (back * Vector3::new(1.0, 0.0, -0.5 * q.x));
            let b = d.d_point * (back * Vector3::new(0.0, 1.0, -0.5 * q.y));
            let s = singular_values(&Matrix2::new(a.x, b.x, a.y, b.y)).0;
            if s > 0.0 {
                most = most.max(s);
                least = least.min(s);
            }
        }
    }
    if most <= 0.0 {
        return Err(ViewRefusal::NoUsableRay);
    }
    let size = hi - lo;
    let f = (most * least).sqrt().max(most / sampling_bound);
    let f = f.min((max_pixels as f64 / (size.x * size.y)).sqrt() * 0.999);
    Ok(WideView {
        rotation,
        width: (size.x * f).ceil().max(1.0) as u32,
        height: (size.y * f).ceil().max(1.0) as u32,
        f,
        cx: -0.5 - lo.x * f,
        cy: -0.5 - lo.y * f,
    })
}

/// The rotation from the physical camera frame to a view frame with its z on `axis` (unit) and
/// its x in the plane of the physical x axis and `axis`, right-handed (x right, y down).
pub fn axis_rotation(axis: &Vector3<f64>) -> Rotation3<f64> {
    let z = *axis;
    let (x, y) = match Vector3::y().cross(&z).try_normalize(1e-9) {
        Some(x) => (x, z.cross(&x)),
        None => {
            let y = z.cross(&Vector3::x()).normalize();
            (y.cross(&z), y)
        }
    };
    Rotation3::from_matrix_unchecked(Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]))
}

/// ∂g/∂q at q of a face: the source pixel's derivative by the perspective coordinates.
fn stretch(camera: &Camera, face: ViewFace, q: &Vector2<f64>) -> Option<Matrix2<f64>> {
    stretch_by(camera, &face.rotation(), q)
}

/// [`stretch`] for a view of any rotation.
fn stretch_by(camera: &Camera, r: &Rotation3<f64>, q: &Vector2<f64>) -> Option<Matrix2<f64>> {
    let r = *r;
    let p = r.inverse() * Vector3::new(q.x, q.y, 1.0);
    let d = camera.project_with_derivatives(&p)?;
    let rows = r.matrix();
    let ex = Vector3::new(rows[(0, 0)], rows[(0, 1)], rows[(0, 2)]);
    let ey = Vector3::new(rows[(1, 0)], rows[(1, 1)], rows[(1, 2)]);
    let a = d.d_point * ex;
    let b = d.d_point * ey;
    Some(Matrix2::new(a.x, b.x, a.y, b.y))
}

/// The largest and smallest singular values of a 2 × 2 matrix.
fn singular_values(m: &Matrix2<f64>) -> (f64, f64) {
    let fro2 = m.norm_squared();
    let det = m.determinant();
    let disc = (fro2 * fro2 - 4.0 * det * det).max(0.0).sqrt();
    (((fro2 + disc) / 2.0).sqrt(), ((fro2 - disc) / 2.0).max(0.0).sqrt())
}
