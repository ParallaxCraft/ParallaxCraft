//! Perspective depth views: the pinhole geometry of a photo at the chosen size, and the
//! undistortion of its pixels to that view (dense §5.10 row "Undistortion"; §5.10 "Masks";
//! plans/plan.md §3.8 "Pyramid levels").
//!
//! The view has the calibration of the photo at the level of the chosen size with no
//! distortion: the same focal lengths, skew, and principal point (docs/conventions.md, pyramid
//! levels). The photo is first reduced to that level by 2 × 2 box means (the filter that fits
//! the reduction), then sampled bilinearly at the distorted position of each view pixel. Only
//! the valid image region of the calibration is resampled. Masks: a reduced pixel is valid only
//! when all its source pixels are, and a view pixel only when all source pixels of its bilinear
//! footprint are; pixels outside the photo are not valid.

use nalgebra::{Rotation3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_artifact::depth::{DepthView, PhysicalCamera};
use parallaxcraft_camera::views::ONE_VIEW_MAX_ANGLE;
use parallaxcraft_camera::{
    Camera, CameraModel, FrameCamera, Projection, ViewFace, ViewRequest, VirtualView,
};
use parallaxcraft_image::{DecodedImage, Samples};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::CameraModelKind;

/// A view that cannot be made.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ViewError {
    #[error("the calibration cannot be used: {0}")]
    Calibration(String),
    #[error("the image does not fit its camera: {0}")]
    Image(String),
}

/// An undistorted grey view.
#[derive(Clone, Debug, PartialEq)]
pub struct GreyView {
    pub view: DepthView,
    /// Grey values in 8-bit grey levels (16-bit images are scaled to them); 0 where not valid.
    pub grey: Vec<f32>,
    /// The view mask: the pixels with image data.
    pub mask: Vec<bool>,
    /// The grey range (largest minus smallest) of the valid pixels.
    pub range: f32,
}

/// The steps of a 16-bit grey code: 0 to 65534 over the grey levels 0 to 255 ([`grey_code`]).
pub const GREY_STEPS: f32 = 65534.0;
/// The 16-bit grey code of a pixel that is not valid.
pub const NO_GREY: u16 = u16::MAX;

/// The 16-bit code of a grey value in 8-bit grey levels.
pub fn grey_code(grey: f32) -> u16 {
    (grey * (GREY_STEPS / 255.0) + 0.5).min(GREY_STEPS) as u16
}

/// The grey value of a code, in 8-bit grey levels; its code is `code` again.
pub fn grey_of_code(code: u16) -> f32 {
    f32::from(code) * (255.0 / GREY_STEPS)
}

impl GreyView {
    /// The view with each grey value at its nearest 16-bit code ([`grey_code`]): what C5 reads,
    /// from the photo or from its saved codes alike. A code is 1/257 of a grey level of an 8-bit
    /// photo.
    pub fn stepped(mut self) -> GreyView {
        self.grey.iter_mut().for_each(|g| *g = grey_of_code(grey_code(*g)));
        self
    }

    /// The 16-bit codes of the pixels ([`NO_GREY`] where not valid).
    pub fn codes(&self) -> impl Iterator<Item = u16> + '_ {
        self.grey.iter().zip(&self.mask).map(|(g, m)| if *m { grey_code(*g) } else { NO_GREY })
    }

    /// The stepped view of these codes ([`GreyView::codes`]).
    pub fn of_codes(view: DepthView, range: f32, codes: impl Iterator<Item = u16>) -> GreyView {
        let n = view.pixels();
        let (mut grey, mut mask) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for code in codes {
            mask.push(code != NO_GREY);
            grey.push(if code == NO_GREY { 0.0 } else { grey_of_code(code) });
        }
        GreyView { view, grey, mask, range }
    }

    /// The view one level coarser: a 2 × 2 box reduction of the grey values ([`reduce`]: a
    /// reduced pixel is valid only when its four pixels are), with the camera of that level
    /// ([`DepthView::at_level`]). The multi-scale start of the propagation reads it.
    pub fn reduced(&self) -> GreyView {
        let (w, h) = (self.view.width as usize, self.view.height as usize);
        let (grey, mask, rw, rh) = reduce(&self.grey, &self.mask, w, h);
        let (lo, hi) = grey
            .iter()
            .zip(&mask)
            .filter(|(_, v)| **v)
            .fold((f32::MAX, f32::MIN), |(lo, hi), (g, _)| (lo.min(*g), hi.max(*g)));
        GreyView {
            view: self.view.at_level(1, rw as u32, rh as u32),
            grey,
            mask,
            range: if hi >= lo { hi - lo } else { 0.0 },
        }
    }
}

/// The size of a view at `level` of a photo of `width × height`.
pub fn level_size(width: u32, height: u32, level: u32) -> (u32, u32) {
    ((width >> level).max(1), (height >> level).max(1))
}

/// The level camera of a physical camera, with its checked valid disc.
pub fn level_camera(camera: &PhysicalCamera, level: u32) -> Result<FrameCamera, ViewError> {
    // The dense stages handle the frame model only until M4 (virtual views): a fisheye
    // calibration is refused with a typed reason, never projected through the frame model.
    let full = parallaxcraft_camera::Camera::frame_for(
        camera.model,
        camera.width,
        camera.height,
        camera.terms,
        "the dense stages",
    )
    .map_err(|e| ViewError::Calibration(e.to_string()))?;
    let (w, h) = level_size(camera.width, camera.height, level);
    full.at_level(level, w, h).map_err(|e| ViewError::Calibration(e.to_string()))
}

/// The calibration of a physical camera of any model at `level`, with its checked region (the
/// virtual views and their resampling read it).
pub fn level_model_camera(camera: &PhysicalCamera, level: u32) -> Result<Camera, ViewError> {
    if camera.model == CameraModelKind::Frame {
        // The frame calibration of the one view, so both read the same region.
        return level_camera(camera, level).map(Camera::Frame);
    }
    let full = Camera::new(camera.model, camera.width, camera.height, camera.terms)
        .map_err(|e| ViewError::Calibration(e.to_string()))?;
    let (w, h) = level_size(camera.width, camera.height, level);
    full.at_level(level, w, h).map_err(|e| ViewError::Calibration(e.to_string()))
}

/// The overlap of the virtual views of one image, in pixels of the chosen size (dense §5.10 row
/// "Fisheye images"): with the owner rule a view gives depth only up to the bisector of its axis
/// and its neighbour view's, so its owned places keep at least this border (plus the camera
/// function's widening of `stride + 1` pixels) to its raster edge: the 5 × 5 cost window and the
/// propagation's near positions read image data there.
pub const VIEW_OVERLAP_PX: f64 = 8.0;
/// The largest overlap angle (4°): a camera of few pixels per degree gets this, not 8 pixels'
/// worth of its field, which would grow every view past its budget.
pub const MAX_VIEW_OVERLAP: f64 = 4.0 * std::f64::consts::PI / 180.0;
/// The most pixels of one virtual view (4 Mpx, or the pixels of the photo at the chosen size
/// when it has more): a larger view is split by the camera's function.
pub const VIEW_MAX_PIXELS: u64 = 1 << 22;
/// The sampling bound of the virtual views (dense §5.10 "Virtual views": the loss of sampling
/// against the chosen size, both ways): a view is at most this many times coarser or finer than
/// the photo at the chosen size along the lens's finest direction anywhere in it; where the
/// lens's sampling varies more over a view, the camera's function cuts it into smaller views
/// (`parallaxcraft_camera::virtual_views`, `ViewRequest::sampling_bound`).
pub const VIEW_SAMPLING_BOUND: f64 = 1.25;
/// The factor that relaxes the sampling bound of an image whose views at the bound exceed
/// [`MAX_VIEWS`], and the largest bound it relaxes to (then the finest sampling, in tiles).
pub const VIEW_BOUND_STEP: f64 = 1.25;
pub const VIEW_BOUND_MOST: f64 = 4.0;

/// The most virtual views of one image.
pub const MAX_VIEWS: usize = parallaxcraft_artifact::depth::MAX_IMAGE_VIEWS;
/// The source samples of an image that place its virtual views: the step is chosen so that about
/// this many are taken at the chosen size.
pub const VIEW_SAMPLES: u64 = 250_000;
/// The views per face in the view id: `1 + face · VIEW_ID_FACE + tile` (0 is the one view of a
/// photo that fits one perspective view).
pub const VIEW_ID_FACE: u32 = 256;

/// The views of a physical image at `level` (dense §5.10 "Virtual views (D19)"), with the
/// coverage of its valid region when it has virtual views.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageViews {
    pub views: Vec<DepthView>,
    pub coverage: Option<Coverage>,
}

/// The coverage of the valid region of an image by its virtual views, in source samples at the
/// chosen size ([`parallaxcraft_camera::VirtualViews`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coverage {
    /// The step of the samples in pixels of the chosen size.
    pub stride: u32,
    pub samples: u64,
    pub outside_region: u64,
    pub lost_to_support: u64,
    pub covered: u64,
}

/// Whether a physical camera fits one perspective depth view: a frame calibration whose rays
/// of the raster are all within [`ONE_VIEW_MAX_ANGLE`] of its axis (checked on the raster's
/// border, where a radial lens has its widest rays; points outside the valid region are left to
/// its own rule). Such a photo keeps the one undistorted view of the MVP.
pub fn fits_one_view(camera: &PhysicalCamera) -> Result<bool, ViewError> {
    if camera.model != CameraModelKind::Frame {
        return Ok(false);
    }
    let full = level_camera(camera, 0)?;
    let (w, h) = (f64::from(camera.width) - 1.0, f64::from(camera.height) - 1.0);
    let n = 64;
    let cos_max = ONE_VIEW_MAX_ANGLE.cos();
    for k in 0..=n {
        let t = f64::from(k) / f64::from(n);
        for (x, y) in [(t * w, 0.0), (t * w, h), (0.0, t * h), (w, t * h)] {
            if let Ok(ray) = full.back_project(&Vector2::new(x, y))
                && ray.direction.z < cos_max
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The view id of a virtual view of the camera's function.
pub fn view_id(v: &VirtualView) -> u32 {
    let face = ViewFace::ALL.iter().position(|f| *f == v.id.face).unwrap_or(0) as u32;
    1 + face * VIEW_ID_FACE + u32::from(v.id.tile)
}

/// The depth view of a virtual view: its pinhole at the chosen size and the pose of the photo
/// turned into the view frame.
pub fn depth_view_of(v: &VirtualView, id: u32, pose: Pose) -> Result<DepthView, ViewError> {
    let q = UnitQuaternion::from_rotation_matrix(&v.rotation);
    let p = v.camera.principal_point();
    let (width, height) = v.camera.size();
    let f = v.camera.terms().f;
    let view = DepthView {
        view: id,
        width,
        height,
        fx: f,
        fy: f,
        skew: 0.0,
        cx: p.x,
        cy: p.y,
        pose: Pose { rotation: q * pose.rotation, translation: q * pose.translation },
        from_physical: [q.w, q.i, q.j, q.k],
    };
    view.check().map_err(ViewError::Calibration)?;
    Ok(view)
}

/// The rotation from the physical camera frame to a view frame.
pub fn from_physical(view: &DepthView) -> UnitQuaternion<f64> {
    let [w, x, y, z] = view.from_physical;
    UnitQuaternion::new_normalize(nalgebra::Quaternion::new(w, x, y, z))
}

/// Whether a view is the one view of a photo (no rotation from the physical camera).
pub fn is_photo_view(view: &DepthView) -> bool {
    view.view == 0 && view.from_physical == [1.0, 0.0, 0.0, 0.0]
}

/// The depth views of a physical image at `level`: the one undistorted view of
/// [`view_geometry`] when the camera fits one view ([`fits_one_view`]), else the virtual views
/// of the camera's function at the chosen size, over the whole raster (the plan has no mask),
/// with the overlap of [`VIEW_OVERLAP_PX`].
pub fn image_views(camera: &PhysicalCamera, pose: Pose, level: u32) -> Result<ImageViews, ViewError> {
    if fits_one_view(camera)? {
        return Ok(ImageViews { views: vec![view_geometry(camera, pose, level)?], coverage: None });
    }
    let cam = level_model_camera(camera, level)?;
    let (w, h) = cam.size();
    let pixels = u64::from(w) * u64::from(h);
    let stride = ((pixels as f64 / VIEW_SAMPLES as f64).sqrt().floor() as u32).max(1);
    let f = cam.terms().f;
    let mut request = ViewRequest {
        image: parallaxcraft_types::ImageId(0),
        scale: 1.0,
        overlap: (VIEW_OVERLAP_PX / f).atan().min(MAX_VIEW_OVERLAP),
        max_pixels: pixels.max(VIEW_MAX_PIXELS),
        max_views: MAX_VIEWS,
        stride,
        sampling_bound: Some(VIEW_SAMPLING_BOUND),
    };
    // Where the bound needs more views than the budget, it is relaxed step by step (the outer
    // field is never dropped); past the last step the views keep the lens's finest sampling.
    let mut made = parallaxcraft_camera::virtual_views(&cam, &|_, _| true, &request);
    while let (Err(parallaxcraft_camera::ViewRefusal::OverBudget { .. }), Some(b)) =
        (&made, request.sampling_bound)
    {
        request.sampling_bound = Some(b * VIEW_BOUND_STEP).filter(|b| *b <= VIEW_BOUND_MOST);
        made = parallaxcraft_camera::virtual_views(&cam, &|_, _| true, &request);
    }
    let made = made.map_err(|e| ViewError::Calibration(e.to_string()))?;
    let views =
        made.views.iter().map(|v| depth_view_of(v, view_id(v), pose)).collect::<Result<Vec<_>, _>>()?;
    let coverage = Coverage {
        stride,
        samples: made.samples as u64,
        outside_region: made.outside_region as u64,
        lost_to_support: made.lost_to_support as u64,
        covered: made.covered as u64,
    };
    Ok(ImageViews { views, coverage: Some(coverage) })
}

/// The view id of a perspective view directed at a reference view's footprint
/// ([`neighbour_view`]): never a stored map.
pub const DIRECTED_VIEW: u32 = u32::MAX;
/// The view id of a stereographic one: its focal lengths and principal point apply to the
/// coordinates `(x, y) / stereographic_divisor` of a point ([`parallaxcraft_camera::WideView`]),
/// so only [`resample`] and the matching cost read it, never [`DepthView::project`].
pub const WIDE_VIEW: u32 = u32::MAX - 1;
/// The reference rays per side and the depths per ray that sample a reference view's footprint
/// for [`neighbour_view`].
const FOOTPRINT_GRID: (u32, u32, u32) = (16, 12, 8);

/// The pose of the physical camera of a view (the inverse of its rotation from the physical
/// frame, applied to its pose).
pub fn physical_pose(view: &DepthView) -> Pose {
    if view.from_physical == [1.0, 0.0, 0.0, 0.0] {
        return view.pose;
    }
    let back = from_physical(view).inverse();
    Pose { rotation: back * view.pose.rotation, translation: back * view.pose.translation }
}

/// The view through which a neighbour image that has virtual views is read for the matching of one
/// reference view (dense §5.10 "Virtual views"): a view of the neighbour's physical camera
/// directed at the reference view's footprint ([`footprint`]), holding all of it that the
/// neighbour's valid region sees, at the neighbour's sampling at the chosen size. So the neighbour
/// gives one cost per patch, whatever its own virtual views are.
///
/// With `wide` (the propagation) it is stereographic ([`parallaxcraft_camera::wide_view`], id
/// [`WIDE_VIEW`]): the footprint of cameras that face each other across a room, or near a surface,
/// is wider than any perspective view, and no border of this one takes a sample from a patch. The
/// matching cost projects three points of a patch and reads its samples by the affine map between
/// them, which a view that keeps angles gives as well as a perspective one. Without (the sweep,
/// whose kernel maps planes by homographies) it is perspective
/// ([`parallaxcraft_camera::directed_view`], id [`DIRECTED_VIEW`]) and a footprint past its
/// largest angle is cut.
pub fn neighbour_view(
    reference: &DepthView,
    proposal: Option<[f64; 2]>,
    volume: &parallaxcraft_artifact::depth::VolumeBox,
    camera: &PhysicalCamera,
    pose: Pose,
    level: u32,
    wide: bool,
) -> Result<DepthView, ViewError> {
    let refused = |e: parallaxcraft_camera::ViewRefusal| ViewError::Calibration(e.to_string());
    let cam = level_model_camera(camera, level)?;
    let directions = footprint(reference, proposal, volume, &cam, pose)?;
    if directions.is_empty() {
        return Err(ViewError::Calibration("the neighbour sees none of the reference view".into()));
    }
    let (w, h) = cam.size();
    let margin = (VIEW_OVERLAP_PX / cam.terms().f).atan().min(MAX_VIEW_OVERLAP);
    // Never more pixels than the photo has: what a task's memory counts for a neighbour.
    let max_pixels = u64::from(w) * u64::from(h);
    if !wide {
        let image = parallaxcraft_types::ImageId(0);
        let bound = Some(VIEW_SAMPLING_BOUND);
        let v = parallaxcraft_camera::directed_view(&cam, image, &directions, 1.0, margin, max_pixels, bound)
            .map_err(refused)?;
        return depth_view_of(&v, DIRECTED_VIEW, pose);
    }
    let v = parallaxcraft_camera::wide_view(&cam, &directions, margin, max_pixels, VIEW_SAMPLING_BOUND)
        .map_err(refused)?;
    let q = UnitQuaternion::from_rotation_matrix(&v.rotation);
    let view = DepthView {
        view: WIDE_VIEW,
        width: v.width,
        height: v.height,
        fx: v.f,
        fy: v.f,
        skew: 0.0,
        cx: v.cx,
        cy: v.cy,
        pose: Pose { rotation: q * pose.rotation, translation: q * pose.translation },
        from_physical: [q.w, q.i, q.j, q.k],
    };
    view.check().map_err(ViewError::Calibration)?;
    Ok(view)
}

/// Whether a view is stereographic ([`WIDE_VIEW`]); every other view is perspective.
pub fn is_wide(view: &DepthView) -> bool {
    view.view == WIDE_VIEW
}

/// The place in a neighbour's view of a point of the view's frame, as the matching cost reads it:
/// by the view's own projection ([`is_wide`]).
#[inline]
pub fn neighbour_pixel(view: &DepthView, y: &Vector3<f64>) -> Option<(f64, f64)> {
    let divisor = if is_wide(view) { parallaxcraft_camera::stereographic_divisor(y) } else { y.z };
    if divisor.is_nan() || divisor <= 0.0 {
        return None;
    }
    let iz = 1.0 / divisor;
    let (px, py) = (y.x * iz, y.y * iz);
    Some((view.cx + view.fx * px + view.skew * py, view.cy + view.fy * py))
}

/// The directions, in the frame of a neighbour's physical camera `cam` at `pose`, of a reference
/// view's footprint that the camera sees: a grid of reference rays ([`FOOTPRINT_GRID`]), those of
/// the raster's border included, at depths over the proposal interval on the part of each ray
/// inside the work volume. A ray that leaves the volume before the interval, or enters it after,
/// gives that end of it; without an interval, a ray gives its whole part.
fn footprint(
    reference: &DepthView,
    proposal: Option<[f64; 2]>,
    volume: &parallaxcraft_artifact::depth::VolumeBox,
    cam: &Camera,
    pose: Pose,
) -> Result<Vec<Vector3<f64>>, ViewError> {
    let rotation = volume.rotation().map_err(ViewError::Calibration)?;
    let (cols, rows, depths) = FOOTPRINT_GRID;
    let mut directions = Vec::new();
    for gy in 0..rows {
        for gx in 0..cols {
            let u = f64::from(gx) / f64::from(cols - 1) * f64::from(reference.width) - 0.5;
            let w = f64::from(gy) / f64::from(rows - 1) * f64::from(reference.height) - 0.5;
            let d = reference.ray(u, w);
            let Some((z0, z1)) = crate::plan::admissible(reference, &rotation, volume, &d) else { continue };
            let (z0, z1) = match proposal {
                Some([p0, p1]) if p0 < p1 => (p0.clamp(z0, z1), p1.clamp(z0, z1)),
                _ => (z0, z1),
            };
            let near = z0.max(z1 / 100.0);
            for k in 0..depths {
                // Even in inverse depth from the near to the far end.
                let s = f64::from(k) / f64::from(depths - 1);
                let z = 1.0 / (1.0 / near + s * (1.0 / z1 - 1.0 / near));
                let x = reference.pose.camera_to_scene(&(d * z));
                let p = pose.scene_to_camera(&x);
                if matches!(cam.project(&p), Projection::InRaster(_)) {
                    directions.push(p);
                }
            }
        }
    }
    Ok(directions)
}

/// The ray of a pixel of a view in the physical camera frame (z = 1 in the view).
pub fn physical_ray(view: &DepthView, u: f64, v: f64) -> Vector3<f64> {
    from_physical(view).inverse() * view.ray(u, v)
}

/// The rotation of a [`VirtualView`] as the view's quaternion (for tests and the plan).
pub fn rotation_of(view: &DepthView) -> Rotation3<f64> {
    from_physical(view).to_rotation_matrix()
}

/// The owner view of a scene point among the views of one physical image (dense §5.10 "Virtual
/// views"): a view whose raster holds its projection, then the view whose axis is closest to the
/// ray, then the lower view id (the order of `views`). Gives the view index and the point in its
/// frame. Never depends on depths or costs. The views of one image resample the same physical
/// pixels, so where one has image data at a place the others whose raster holds it have too
/// (up to the bilinear footprint at the edge of the valid region): the raster decides.
pub fn owner_view(views: &[DepthView], x: &Vector3<f64>) -> Option<(usize, Vector3<f64>)> {
    let mut best: Option<(usize, Vector3<f64>, f64)> = None;
    for (k, view) in views.iter().enumerate() {
        let p = view.pose.scene_to_camera(x);
        let Some((u, v)) = view.project(&p) else { continue };
        if !view.in_raster(u, v) {
            continue;
        }
        let axis = p.z / p.norm();
        if best.as_ref().is_none_or(|b| axis > b.2) {
            best = Some((k, p, axis));
        }
    }
    best.map(|(k, p, _)| (k, p))
}

/// The pinhole view of a physical camera at `level`, with the pose of the photo.
pub fn view_geometry(camera: &PhysicalCamera, pose: Pose, level: u32) -> Result<DepthView, ViewError> {
    let cam = level_camera(camera, level)?;
    let t = cam.terms();
    let p = cam.principal_point();
    let (width, height) = cam.size();
    let view = DepthView {
        view: 0,
        width,
        height,
        fx: t.f + t.b1,
        fy: t.f,
        skew: t.b2,
        cx: p.x,
        cy: p.y,
        pose,
        from_physical: [1.0, 0.0, 0.0, 0.0],
    };
    view.check().map_err(ViewError::Calibration)?;
    Ok(view)
}

/// The grey values of a decoded image in 8-bit grey levels (Rec. 601 luma of the stored
/// values for 3 or more bands; the one band otherwise).
fn grey_of(image: &DecodedImage) -> Result<Vec<f32>, ViewError> {
    let n = image.width as usize * image.height as usize;
    let bands = usize::from(image.bands);
    if bands == 0 {
        return Err(ViewError::Image("the image has no band".into()));
    }
    let len = match &image.samples {
        Samples::U8(v) => v.len(),
        Samples::U16(v) => v.len(),
    };
    if len != n * bands {
        return Err(ViewError::Image("the sample count does not match the size".into()));
    }
    Ok(match &image.samples {
        Samples::U8(v) => luma(v, bands, f32::from),
        Samples::U16(v) => luma(v, bands, |s| f32::from(s) * (255.0 / 65535.0)),
    })
}

/// The grey value of each pixel of `bands` samples ([`grey_of`]).
fn luma<S: Copy + Sync>(samples: &[S], bands: usize, value: impl Fn(S) -> f32 + Sync) -> Vec<f32> {
    use rayon::prelude::*;
    const BLOCK: usize = 1 << 14;
    let mut out = vec![0.0f32; samples.len() / bands];
    out.par_chunks_mut(BLOCK).zip(samples.par_chunks(BLOCK * bands)).for_each(|(out, samples)| {
        if let (3, pixels) = (bands, samples.as_chunks::<3>().0) {
            for (o, [r, g, b]) in out.iter_mut().zip(pixels) {
                *o = 0.299 * value(*r) + 0.587 * value(*g) + 0.114 * value(*b);
            }
            return;
        }
        for (o, p) in out.iter_mut().zip(samples.chunks_exact(bands)) {
            *o = match p {
                [r, g, b, ..] => 0.299 * value(*r) + 0.587 * value(*g) + 0.114 * value(*b),
                _ => value(p[0]),
            };
        }
    });
    out
}

/// One 2 × 2 box reduction of one band: a reduced pixel is the mean of its four source pixels,
/// valid only when all four are. `level` reductions of a photo give the raster of its depth
/// views at `level` (a later stage samples colour band by band with it).
pub fn reduce(grey: &[f32], mask: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<bool>, usize, usize) {
    let (rw, rh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = vec![0.0; rw * rh];
    let valid = reduce_mask(mask, w, h);
    // A side of one pixel has no pair: no reduced pixel is valid.
    if w >= 2 && h >= 2 {
        use rayon::prelude::*;
        out.par_chunks_mut(rw).zip(valid.par_chunks(rw)).enumerate().for_each(|(y, (out, valid))| {
            let (top, bottom) = (&grey[2 * y * w..(2 * y + 1) * w], &grey[(2 * y + 1) * w..(2 * y + 2) * w]);
            let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
            for ((o, ok), ([a, b], [c, d])) in out.iter_mut().zip(valid).zip(pairs) {
                let mean = (a + b + c + d) / 4.0;
                *o = if *ok { mean } else { 0.0 };
            }
        });
    }
    (out, valid, rw, rh)
}

/// The mask of [`reduce`].
pub(crate) fn reduce_mask(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let (rw, rh) = ((w / 2).max(1), (h / 2).max(1));
    let mut valid = vec![false; rw * rh];
    if w >= 2 && h >= 2 {
        for (y, valid) in valid.chunks_mut(rw).enumerate() {
            let (top, bottom) = (&mask[2 * y * w..(2 * y + 1) * w], &mask[(2 * y + 1) * w..(2 * y + 2) * w]);
            let pairs = top.as_chunks::<2>().0.iter().zip(bottom.as_chunks::<2>().0);
            for (ok, ([a, b], [c, d])) in valid.iter_mut().zip(pairs) {
                *ok = *a & *b & *c & *d;
            }
        }
    }
    valid
}

/// Bilinear sample of a grey raster with its mask: valid only when every source pixel with a
/// weight is valid and inside the raster.
pub fn bilinear(grey: &[f32], mask: &[bool], w: u32, h: u32, x: f64, y: f64) -> Option<f32> {
    // Also refuses NaN and infinities. For the non-negative values left, truncation is the
    // floor: no libm call on the baseline x86-64 target, in the innermost loop of the sweep.
    if !(x >= 0.0 && y >= 0.0 && x < f64::from(w) && y < f64::from(h)) {
        return None;
    }
    let (xi, yi) = (x as usize, y as usize);
    let (fx, fy) = (x - xi as f64, y - yi as f64);
    let (w, h) = (w as usize, h as usize);
    let need_x1 = fx > 1e-9;
    let need_y1 = fy > 1e-9;
    if xi >= w || yi >= h || (need_x1 && xi + 1 >= w) || (need_y1 && yi + 1 >= h) {
        return None;
    }
    let at = |cx: usize, cy: usize| -> Option<f32> {
        let i = cy * w + cx;
        mask[i].then(|| grey[i])
    };
    let v00 = at(xi, yi)?;
    let v10 = if need_x1 { at(xi + 1, yi)? } else { v00 };
    let v01 = if need_y1 { at(xi, yi + 1)? } else { v00 };
    let v11 = if need_x1 && need_y1 {
        at(xi + 1, yi + 1)?
    } else if need_x1 {
        v10
    } else {
        v01
    };
    let (fx, fy) = (fx as f32, fy as f32);
    let top = v00 + (v10 - v00) * fx;
    let bottom = v01 + (v11 - v01) * fx;
    Some(top + (bottom - top) * fy)
}

/// [`bilinear`] at each position `(us, vs)` (NaN: none) of a row, into `out` and `valid` (left as
/// they are where there is no sample): the same bits, four positions at a time where the
/// processor can (AVX2, chosen at run time; plans/fv/platform.md §3.10 rule 3).
fn bilinear_row(
    grey: &[f32],
    mask: &[bool],
    size: (usize, usize),
    us: &[f64],
    vs: &[f64],
    out: &mut [f32],
    valid: &mut [bool],
) {
    #[cfg(target_arch = "x86_64")]
    let done = match pulp::x86::V3::try_new() {
        Some(simd) => simd.vectorize(
            #[inline(always)]
            || bilinear_avx2(simd, grey, mask, size, us, vs, out, valid),
        ),
        None => 0,
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for i in done..us.len() {
        if let Some(g) = bilinear(grey, mask, size.0 as u32, size.1 as u32, us[i], vs[i]) {
            (out[i], valid[i]) = (g, true);
        }
    }
}

/// [`bilinear_row`] for the whole groups of four positions; the count done.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn bilinear_avx2(
    simd: pulp::x86::V3,
    grey: &[f32],
    mask: &[bool],
    (w, h): (usize, usize),
    us: &[f64],
    vs: &[f64],
    out: &mut [f32],
    valid: &mut [bool],
) -> usize {
    use std::arch::x86_64::{__m128, __m128i, __m256d, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LT_OQ};
    /// `a + (b − a) f`. A function and not a closure: a closure in a `let` cannot be
    /// `#[inline(always)]`, and one left a function of its own is compiled without the vector unit.
    #[inline(always)]
    fn toward(simd: pulp::x86::V3, a: __m128, b: __m128, f: __m128) -> __m128 {
        simd.sse._mm_add_ps(a, simd.sse._mm_mul_ps(simd.sse._mm_sub_ps(b, a), f))
    }
    let avx = simd.avx;
    let (zero, tiny) = (avx._mm256_set1_pd(0.0), avx._mm256_set1_pd(1e-9));
    let (wide, high) = (avx._mm256_set1_pd(w as f64), avx._mm256_set1_pd(h as f64));
    let groups = us.as_chunks::<4>().0;
    let outs = out.as_chunks_mut::<4>().0.iter_mut().zip(valid.as_chunks_mut::<4>().0);
    for ((u, v), (out, valid)) in groups.iter().zip(vs.as_chunks::<4>().0).zip(outs) {
        let (u, v): (__m256d, __m256d) = (pulp::cast(*u), pulp::cast(*v));
        // Ordered compares: false for NaN.
        let across = avx._mm256_and_pd(
            avx._mm256_cmp_pd::<_CMP_GE_OQ>(u, zero),
            avx._mm256_cmp_pd::<_CMP_LT_OQ>(u, wide),
        );
        let down = avx._mm256_and_pd(
            avx._mm256_cmp_pd::<_CMP_GE_OQ>(v, zero),
            avx._mm256_cmp_pd::<_CMP_LT_OQ>(v, high),
        );
        let inside = avx._mm256_movemask_pd(avx._mm256_and_pd(across, down));
        if inside == 0 {
            continue;
        }
        let (xi, yi) = (avx._mm256_cvttpd_epi32(u), avx._mm256_cvttpd_epi32(v));
        let fx = avx._mm256_sub_pd(u, avx._mm256_cvtepi32_pd(xi));
        let fy = avx._mm256_sub_pd(v, avx._mm256_cvtepi32_pd(yi));
        let need_x = avx._mm256_movemask_pd(avx._mm256_cmp_pd::<_CMP_GT_OQ>(fx, tiny));
        let need_y = avx._mm256_movemask_pd(avx._mm256_cmp_pd::<_CMP_GT_OQ>(fy, tiny));
        let (xi, yi): ([i32; 4], [i32; 4]) = (pulp::cast::<__m128i, _>(xi), pulp::cast::<__m128i, _>(yi));
        // The four source pixels of each position, with the weightless ones replaced as in the
        // scalar form.
        let mut quad = [[0.0f32; 4]; 4];
        for lane in 0..4 {
            let bit = 1 << lane;
            if inside & bit == 0 {
                continue;
            }
            let (x, y) = (xi[lane] as usize, yi[lane] as usize);
            let (dx, dy) = (usize::from(need_x & bit != 0), usize::from(need_y & bit != 0));
            if x + dx >= w || y + dy >= h {
                continue;
            }
            let at = [y * w + x, y * w + x + dx, (y + dy) * w + x, (y + dy) * w + x + dx];
            if at.iter().all(|i| mask[*i]) {
                for (q, i) in quad.iter_mut().zip(at) {
                    q[lane] = grey[i];
                }
                valid[lane] = true;
            }
        }
        let [v00, v10, v01, v11]: [__m128; 4] = pulp::cast(quad);
        let (fx, fy) = (avx._mm256_cvtpd_ps(fx), avx._mm256_cvtpd_ps(fy));
        let g = toward(simd, toward(simd, v00, v10, fx), toward(simd, v01, v11, fx), fy);
        let g: [f32; 4] = pulp::cast(g);
        for lane in 0..4 {
            if valid[lane] {
                out[lane] = g[lane];
            }
        }
    }
    4 * groups.len()
}

/// Resamples a decoded photo into any depth view of it at `level`: the one view of a photo by
/// [`undistort`] (the same bytes), any other (a virtual view, or a view directed at a footprint)
/// by its pixels' rays turned into the physical frame and projected through the full
/// calibration at the level, with the same reduction, bilinear sampling and mask rule.
pub fn resample(
    image: &DecodedImage,
    source_mask: Option<&[bool]>,
    camera: &PhysicalCamera,
    view: &DepthView,
    level: u32,
) -> Result<GreyView, ViewError> {
    if is_photo_view(view) && camera.model == CameraModelKind::Frame {
        let one = undistort(image, source_mask, camera, view.pose, level)?;
        if one.view == *view {
            return Ok(one);
        }
    }
    if (image.width, image.height) != (camera.width, camera.height) {
        return Err(ViewError::Image(format!(
            "the image is {} × {}, its camera {} × {}",
            image.width, image.height, camera.width, camera.height
        )));
    }
    let n = image.width as usize * image.height as usize;
    let mut grey = grey_of(image)?;
    let mut mask = match source_mask {
        Some(m) if m.len() == n => m.to_vec(),
        Some(_) => return Err(ViewError::Image("the mask does not match the image size".into())),
        None => vec![true; n],
    };
    let (mut w, mut h) = (image.width as usize, image.height as usize);
    for _ in 0..level {
        (grey, mask, w, h) = reduce(&grey, &mask, w, h);
    }
    let cam = level_model_camera(camera, level)?;
    if cam.size() != (w as u32, h as u32) {
        return Err(ViewError::Image("the reduced image does not match its level size".into()));
    }
    let to_physical = from_physical(view).inverse();
    let wide = is_wide(view);
    let (vw, vh) = (view.width as usize, view.height as usize);
    let mut out = vec![0.0f32; vw * vh];
    let mut valid = vec![false; vw * vh];
    {
        use rayon::prelude::*;
        (out.par_chunks_mut(vw.max(1)), valid.par_chunks_mut(vw.max(1)))
            .into_par_iter()
            .enumerate()
            .for_each(|(y, (out, valid))| {
                for x in 0..vw {
                    let ray = view.ray(x as f64, y as f64);
                    let ray = if wide { parallaxcraft_camera::stereographic_ray(ray.x, ray.y) } else { ray };
                    let Projection::InRaster(p) = cam.project(&(to_physical * ray)) else { continue };
                    if let Some(g) = bilinear(&grey, &mask, w as u32, h as u32, p.x, p.y) {
                        out[x] = g;
                        valid[x] = true;
                    }
                }
            });
    }
    let (lo, hi) = out
        .iter()
        .zip(&valid)
        .filter(|(_, v)| **v)
        .fold((f32::MAX, f32::MIN), |(lo, hi), (g, _)| (lo.min(*g), hi.max(*g)));
    let range = if hi >= lo { hi - lo } else { 0.0 };
    Ok(GreyView { view: *view, grey: out, mask: valid, range })
}

/// Undistorts a decoded photo to its pinhole view at `level`. `source_mask` (one value per
/// photo pixel, true = usable) is optional.
pub fn undistort(
    image: &DecodedImage,
    source_mask: Option<&[bool]>,
    camera: &PhysicalCamera,
    pose: Pose,
    level: u32,
) -> Result<GreyView, ViewError> {
    if (image.width, image.height) != (camera.width, camera.height) {
        return Err(ViewError::Image(format!(
            "the image is {} × {}, its camera {} × {}",
            image.width, image.height, camera.width, camera.height
        )));
    }
    let n = image.width as usize * image.height as usize;
    let mut grey = grey_of(image)?;
    let mut mask = match source_mask {
        Some(m) if m.len() == n => m.to_vec(),
        Some(_) => return Err(ViewError::Image("the mask does not match the image size".into())),
        None => vec![true; n],
    };
    let (mut w, mut h) = (image.width as usize, image.height as usize);
    for _ in 0..level {
        (grey, mask, w, h) = reduce(&grey, &mask, w, h);
    }
    let cam = level_camera(camera, level)?;
    let view = view_geometry(camera, pose, level)?;
    if (view.width as usize, view.height as usize) != (w, h) {
        return Err(ViewError::Image("the reduced image does not match its level size".into()));
    }
    let mut out = vec![0.0f32; w * h];
    let mut valid = vec![false; w * h];
    {
        use rayon::prelude::*;
        let row = w.max(1);
        (out.par_chunks_mut(row), valid.par_chunks_mut(row)).into_par_iter().enumerate().for_each_init(
            || [vec![0.0f64; w], vec![0.0f64; w], vec![0.0f64; w]],
            |[rays, us, vs], (y, (out, valid))| {
                for (x, ray) in rays.iter_mut().enumerate() {
                    *ray = view.ray(x as f64, y as f64).x;
                }
                cam.project_row(view.ray(0.0, y as f64).y, rays, us, vs);
                bilinear_row(&grey, &mask, (w, h), us, vs, out, valid);
            },
        );
    }
    let (lo, hi) = out
        .iter()
        .zip(&valid)
        .filter(|(_, v)| **v)
        .fold((f32::MAX, f32::MIN), |(lo, hi), (g, _)| (lo.min(*g), hi.max(*g)));
    let range = if hi >= lo { hi - lo } else { 0.0 };
    Ok(GreyView { view, grey: out, mask: valid, range })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of positions is sampled to the bits that each position alone gives: between pixels,
    /// exactly on them (no weight on the next one), past the raster, beside masked pixels, and NaN.
    #[test]
    fn a_row_samples_to_the_bits_of_its_positions() {
        let (w, h) = (23usize, 17usize);
        let random = |i: usize, k: u32| crate::propagate::uniform(7, i as u32, 0, 0, k);
        let grey: Vec<f32> = (0..w * h).map(|i| (255.0 * random(i, 0)) as f32).collect();
        let mask: Vec<bool> = (0..w * h).map(|i| random(i, 1) < 0.9).collect();
        let n = 4003;
        let place = |i: usize, k: u32, side: usize| match i % 5 {
            0 => (random(i, k) * side as f64).floor(),
            1 if i % 3 == 0 => f64::NAN,
            _ => random(i, k) * (side as f64 + 2.0) - 1.0,
        };
        let us: Vec<f64> = (0..n).map(|i| place(i, 2, w)).collect();
        let vs: Vec<f64> = (0..n).map(|i| place(i, 3, h)).collect();
        let (mut out, mut valid) = (vec![0.0f32; n], vec![false; n]);
        bilinear_row(&grey, &mask, (w, h), &us, &vs, &mut out, &mut valid);
        for i in 0..n {
            let one = bilinear(&grey, &mask, w as u32, h as u32, us[i], vs[i]);
            assert_eq!(one.map(f32::to_bits), valid[i].then_some(out[i].to_bits()), "({}, {})", us[i], vs[i]);
        }
        let sampled = valid.iter().filter(|v| **v).count();
        assert!(sampled > n / 3 && sampled < n * 9 / 10, "{sampled}");
    }
}
