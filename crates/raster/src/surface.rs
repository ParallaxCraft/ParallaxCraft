//! The scene of a raster (the bound surface, the plan frame, the work volume, and the cameras)
//! and the top surface point of a plan position.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use nalgebra::{Matrix2, Matrix3, Matrix3x2, Vector2, Vector3};
use parallaxcraft_camera::{Camera as LensCamera, CameraModel, Projection};
use parallaxcraft_types::Pose;
use parallaxcraft_visibility::rays::{Facing, FrontHits, OrientedBox, Ray};
use parallaxcraft_visibility::reach::Reach;
use parallaxcraft_visibility::{Seen, SurfaceIndex};

use crate::focus::CameraFocus;
use crate::grid::{PlanFrame, Volume};
use crate::sharp::CameraSharp;

/// Which face of a plan ray is the top surface (crate document, "The top surface"; the step
/// setting `top_surface`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TopSurface {
    /// The highest face that faces up by its winding.
    FrontFacing,
    /// The highest face, whatever its facing (the default: measured against the reference run).
    #[default]
    Topmost,
}

/// The share of the ray length within which two hits are one layer (a shared edge or vertex).
const LAYER_MERGE_SHARE: f64 = 1e-9;

/// The smaller singular value of a 2 × 2 matrix.
fn smaller_singular_value(j: &Matrix2<f64>) -> f64 {
    let (a, b, c, d) = (j[(0, 0)], j[(0, 1)], j[(1, 0)], j[(1, 1)]);
    let s1 = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    let disc = (s1 * s1 - 4.0 * det * det).max(0.0).sqrt();
    // The smaller eigenvalue of JᵀJ: (s1 − disc)/2, written to avoid cancellation.
    let larger = (s1 + disc) / 2.0;
    if larger <= 0.0 { 0.0 } else { (det * det / larger).max(0.0).sqrt() }
}

/// A mask of an image: `true` where the pixel is masked (no data).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask {
    pub width: u32,
    pub height: u32,
    /// One value per pixel, rows top to bottom.
    pub masked: Vec<bool>,
}

impl Mask {
    /// Whether the pixel of the stored grid that holds a point (pixel centres at whole numbers)
    /// is masked; a point outside the grid counts as masked.
    pub fn at(&self, p: &Vector2<f64>) -> bool {
        let (x, y) = (p.x.round(), p.y.round());
        if !(x >= 0.0 && y >= 0.0 && x < self.width as f64 && y < self.height as f64) {
            return true;
        }
        self.masked.get(y as usize * self.width as usize + x as usize).copied().unwrap_or(true)
    }
}

/// A camera of the orientation that the surface was made from, of either camera model: the
/// frame model, or the fisheye model, whose photos C10 reads along their own rays (the
/// projection, the valid cone, the depth and the Jacobian of the footprint are the model's).
#[derive(Clone, Debug)]
pub struct Camera {
    /// The image id: the tie rule of the score.
    pub image: u64,
    /// Scene (internal frame) to camera.
    pub pose: Pose,
    pub model: LensCamera,
    pub mask: Option<Mask>,
    rotation: Matrix3<f64>,
    centre: Vector3<f64>,
}

impl Camera {
    pub fn new(image: u64, pose: Pose, model: impl Into<LensCamera>, mask: Option<Mask>) -> Self {
        let model = model.into();
        let rotation = pose.rotation.to_rotation_matrix().into_inner();
        let centre = pose.centre();
        Self { image, pose, model, mask, rotation, centre }
    }

    /// The camera centre in the internal frame.
    pub fn centre(&self) -> &Vector3<f64> {
        &self.centre
    }

    /// The rotation matrix, scene to camera.
    pub fn rotation(&self) -> &Matrix3<f64> {
        &self.rotation
    }

    /// The photo pixel of an internal point, when it projects into the raster of the photo
    /// inside the valid region.
    pub fn pixel(&self, x: &Vector3<f64>) -> Option<Vector2<f64>> {
        match self.model.project(&(self.rotation * x + self.pose.translation)) {
            Projection::InRaster(p) => Some(p),
            Projection::OutsideRaster(_) | Projection::NoValidProjection(_) => None,
        }
    }

    /// The cone test of the valid region ([`parallaxcraft_visibility::reach`]): its angle from the
    /// optical axis is `atan(r)` of the frame model's radius, and the fisheye model's field angle
    /// θ itself, which may pass 90°.
    pub fn valid_cone(&self) -> Reach {
        Reach::valid(match &self.model {
            LensCamera::Frame(c) => c.valid_radius().atan(),
            LensCamera::Fisheye(c) => c.valid_radius(),
        })
    }

    /// The depth of a point of the camera frame, the quantity of the photo's focus
    /// ([`crate::focus`]): z for the frame model, the distance for the fisheye model (whose
    /// field passes 90°, where z is not positive). `None` when it is not a positive number.
    pub fn depth(&self, p_camera: &Vector3<f64>) -> Option<f64> {
        let d = match self.model {
            LensCamera::Frame(_) => p_camera.z,
            LensCamera::Fisheye(_) => p_camera.norm(),
        };
        (d.is_finite() && d > 0.0).then_some(d)
    }

    /// Whether a photo pixel is masked.
    pub fn masked(&self, p: &Vector2<f64>) -> bool {
        self.mask.as_ref().is_some_and(|m| m.at(p))
    }
}

/// The inputs of the method.
#[derive(Debug)]
pub struct Scene<'a> {
    pub index: &'a SurfaceIndex,
    pub frame: PlanFrame,
    pub volume: Volume,
    /// The cameras, by image id.
    pub cameras: &'a [Camera],
    /// Which face is the top of a plan ray.
    pub top_surface: TopSurface,
    /// The focus of the cameras' photos, which the score's resolution takes ([`crate::focus`]);
    /// none: every photo counts as sharp.
    pub focus: Option<&'a CameraFocus>,
    /// The measured sharpness of the cameras' photos, whose term the score adds
    /// ([`crate::sharp`]); none: no term.
    pub sharp: Option<&'a CameraSharp>,
    /// The weight of the sharpness term ([`crate::SHARP_WEIGHT`], or
    /// [`crate::CONTENT_SHARP_WEIGHT`] with the seams moved by image content).
    pub sharp_weight: f64,
    /// The weight of the plan error term ([`crate::SHIFT_WEIGHT`]; 0 with the seams moved by image
    /// content, where it is not measured).
    pub shift_weight: f64,
    /// The height error of the score, output pixels ([`crate::SCORE_HEIGHT_ERROR`], or
    /// [`crate::CONTENT_SCORE_HEIGHT_ERROR`] with the seams moved by image content).
    pub height_error: f64,
    /// The model z above the volume where the plan rays start, and their length.
    ray_start: f64,
    ray_length: f64,
}

/// The top surface point of a plan position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Top {
    pub face: u32,
    /// The point in the internal frame.
    pub point: Vector3<f64>,
    /// The unit normal of the face by its winding, in the internal frame (its up component is
    /// positive with [`TopSurface::FrontFacing`], of either sign with [`TopSurface::Topmost`]).
    pub normal: Vector3<f64>,
    /// Layers inside the volume along the ray (1 or more): of front-facing faces, or with
    /// [`TopSurface::Topmost`] of all faces.
    pub layers: u32,
}

impl<'a> Scene<'a> {
    pub fn new(index: &'a SurfaceIndex, frame: PlanFrame, volume: Volume, cameras: &'a [Camera]) -> Self {
        let (lo, hi) = volume.model_bounds(&frame);
        let margin = (hi.z - lo.z).max(f64::MIN_POSITIVE) * 0.01;
        Self {
            index,
            frame,
            volume,
            cameras,
            top_surface: TopSurface::default(),
            focus: None,
            sharp: None,
            sharp_weight: crate::SHARP_WEIGHT,
            shift_weight: crate::SHIFT_WEIGHT,
            height_error: crate::SCORE_HEIGHT_ERROR,
            ray_start: hi.z + margin,
            ray_length: hi.z - lo.z + 2.0 * margin,
        }
    }

    /// The same scene with another rule for the top surface.
    pub fn with_top_surface(mut self, top_surface: TopSurface) -> Self {
        self.top_surface = top_surface;
        self
    }

    /// The same scene with the focus of the photos ([`crate::focus`]).
    pub fn with_focus(mut self, focus: Option<&'a CameraFocus>) -> Self {
        self.focus = focus;
        self
    }

    /// The same scene with the measured sharpness of the photos ([`crate::sharp`]).
    pub fn with_sharp(mut self, sharp: Option<&'a CameraSharp>) -> Self {
        self.sharp = sharp;
        self
    }

    /// The terms of camera `c`'s measured sharpness and plan error at a point,
    /// `hypot(w · s, v · d)` with the scene's weights ([`Scene::with_sharp_weight`],
    /// [`Scene::with_shift_weight`]; [`crate::sharp`]; 0 without the field or outside the photo).
    pub fn sharp_term(&self, c: usize, point: &Vector3<f64>) -> f64 {
        self.sharp.map_or(0.0, |s| {
            let cam = &self.cameras[c];
            cam.pixel(point).map_or(0.0, |px| {
                let size = cam.model.size();
                let d = if self.shift_weight > 0.0 { self.shift_weight * s.shift(c, size, &px) } else { 0.0 };
                (self.sharp_weight * s.term(c, size, &px)).hypot(d)
            })
        })
    }

    /// The same scene with another weight of the sharpness term ([`Scene::sharp_term`]).
    pub fn with_sharp_weight(mut self, weight: f64) -> Self {
        self.sharp_weight = weight;
        self
    }

    /// The same scene with another weight of the plan error term ([`Scene::sharp_term`]).
    pub fn with_shift_weight(mut self, weight: f64) -> Self {
        self.shift_weight = weight;
        self
    }

    /// The plan slope of camera `c`'s ray at an internal point: the plan shift of the ray's hit
    /// per unit of height of the surface below the point, away from the camera, along the output
    /// columns (+x of the plan) and rows (−y), [`crate::sharp`] "Shift". `None` for a camera not
    /// above the point.
    pub fn ray_slope(&self, c: usize, point: &Vector3<f64>) -> Option<[f64; 2]> {
        let p = self.frame.to_model(point);
        let o = self.frame.to_model(self.cameras[c].centre());
        let up = o.z - p.z;
        (up > 0.0).then(|| [(p.x - o.x) / up, -(p.y - o.y) / up]).filter(|s| s.iter().all(|v| v.is_finite()))
    }

    /// The same scene with another height error of the score ([`Scene::by_score`]).
    pub fn with_height_error(mut self, height_error: f64) -> Self {
        self.height_error = height_error;
        self
    }

    /// The factor of camera `c`'s resolution at a point for its photo's blur there
    /// ([`CameraFocus::factor`]; 1 without the focus).
    pub fn focus_factor(&self, c: usize, point: &Vector3<f64>) -> f64 {
        self.focus.map_or(1.0, |f| {
            let cam = &self.cameras[c];
            cam.depth(&(cam.rotation() * point + cam.pose.translation)).map_or(1.0, |z| f.factor(c, z))
        })
    }

    /// The faces that a plan ray takes as hits.
    pub fn facing(&self) -> Facing {
        match self.top_surface {
            TopSurface::FrontFacing => Facing::Front,
            TopSurface::Topmost => Facing::Any,
        }
    }

    /// The internal point of a plan position at model height `z`.
    pub fn plan_point(&self, xy: [f64; 2], z: f64) -> Vector3<f64> {
        self.frame.to_internal(&Vector3::new(xy[0], xy[1], z))
    }

    /// The model height of an internal point.
    pub fn height(&self, x: &Vector3<f64>) -> f64 {
        self.frame.to_model(x).z
    }

    /// The top surface point at a plan position (crate document, "The top surface"): the first
    /// hit of the plan ray of the faces of [`Scene::facing`] (a face whose normal by its winding
    /// points against the ray has a positive up component).
    pub fn top_at(&self, xy: [f64; 2]) -> Option<Top> {
        let r = self.top_ray(xy);
        let hits =
            self.index.front_hits(&r.origin, &r.dir, r.t_max, self.layer_merge(), self.facing(), |x| {
                self.volume.contains(x)
            });
        self.top_of(&r, hits)
    }

    /// The plan ray of a plan position: from above the work volume down the up axis.
    pub fn top_ray(&self, xy: [f64; 2]) -> Ray {
        Ray { origin: self.plan_point(xy, self.ray_start), dir: -self.frame.up(), t_max: self.ray_length }
    }

    /// The distance along a plan ray within which two hits are one layer.
    pub fn layer_merge(&self) -> f64 {
        LAYER_MERGE_SHARE * self.ray_length
    }

    /// The work volume as the box of a front-hits query.
    pub fn volume_box(&self) -> OrientedBox {
        self.volume.oriented()
    }

    /// The top point of a plan ray from its front hits.
    pub fn top_of(&self, r: &Ray, hits: Option<FrontHits>) -> Option<Top> {
        let h = hits?;
        let normal = self.index.face_normal(h.face)?.normalize();
        Some(Top { face: h.face, point: r.origin + r.dir * h.t, normal, layers: h.layers })
    }

    /// The point on the plane through `top` (its face's plane) under a plan position.
    pub fn on_plane(
        &self,
        plane_point: &Vector3<f64>,
        normal: &Vector3<f64>,
        xy: [f64; 2],
    ) -> Option<Vector3<f64>> {
        let up = self.frame.up();
        let o = self.plan_point(xy, 0.0);
        let denom = normal.dot(&up);
        // Either side of the plane: a plane along the up axis has no point under a plan position.
        if denom == 0.0 {
            return None;
        }
        let s = normal.dot(&(plane_point - o)) / denom;
        let p = o + up * s;
        p.iter().all(|v| v.is_finite()).then_some(p)
    }

    /// The cameras by score at a top point (crate document, "Colour"), for an output pixel of
    /// `pixel` model units: the plan error of the camera's sample in output pixels,
    /// `hypot(e · t, max(r, 1))` with `e` the scene's height error ([`Scene::height_error`]). `t` is the plan shift of the sample per unit of error of
    /// the surface along `normal` (the unit normal of the smoothed slope, [`Scene::slope_normal`]
    /// on the lattice of [`crate::NORMAL_STEP`]): the plan distance from the point to the camera
    /// over the camera's distance from the slope's plane, the tangent of the view ray's angle
    /// from up on a level surface. `r` is the plan
    /// length of one photo pixel ([`Scene::plan_pixel`] on the plane of `tangents`, the smoothed
    /// slope of [`Slopes`]) over the output pixel: a photo coarser
    /// than the output, or one that sees the face at a grazing angle, smears it. A camera level
    /// with the point or below it, or behind the face, comes last. A top face that faces down
    /// (`topmost`) is seen from below, so there down takes the place of up. Exact ties by the
    /// lower image id. `cams` are indices into the cameras.
    pub fn by_score(
        &self,
        top: &Top,
        tangents: &Matrix3x2<f64>,
        normal: &Vector3<f64>,
        cams: &[usize],
        pixel: f64,
    ) -> Vec<usize> {
        let mut ranked = self.ranked(top, tangents, normal, &cams.into(), pixel);
        std::iter::from_fn(|| ranked.next(self)).collect()
    }

    /// The cameras of [`Scene::by_score`] one at a time ([`Ranked`]): the same order, with the
    /// resolution of a camera worked out only when it can still come next.
    pub fn ranked(
        &self,
        top: &Top,
        tangents: &Matrix3x2<f64>,
        normal: &Vector3<f64>,
        cams: &Arc<[usize]>,
        pixel: f64,
    ) -> Ranked {
        let up = self.frame.up();
        let up = if top.normal.dot(&up) < 0.0 { -up } else { up };
        let normal = if normal.dot(&up) < 0.0 { -normal } else { *normal };
        let mut ranked = Ranked {
            top: *top,
            tangents: *tangents,
            up,
            normal,
            pixel,
            cams: Arc::clone(cams),
            first: [Shifted(f64::INFINITY, u32::MAX); RANKED_FIRST],
            rest: None,
            next: 0,
            keyed: BinaryHeap::new(),
        };
        let mut all: Vec<Shifted> = (0..cams.len()).map(|k| ranked.shifted(self, k)).collect();
        if all.len() > RANKED_FIRST {
            all.select_nth_unstable_by(RANKED_FIRST - 1, Shifted::cmp);
            all.truncate(RANKED_FIRST);
        }
        all.sort_unstable_by(Shifted::cmp);
        ranked.first[..all.len()].copy_from_slice(&all);
        ranked
    }

    /// The internal unit normal, on the side of up, of a surface of plan gradient `g` (dz/dx,
    /// dz/dy of the model).
    pub fn slope_normal(&self, g: [f64; 2]) -> Vector3<f64> {
        self.frame.q() * Vector3::new(-g[0], -g[1], 1.0).normalize()
    }

    /// The internal directions of a unit step of plan x and of plan y on a surface of plan
    /// gradient `g` (dz/dx, dz/dy of the model).
    pub fn plan_tangents(&self, g: [f64; 2]) -> Matrix3x2<f64> {
        let q = self.frame.q();
        Matrix3x2::from_columns(&[q * Vector3::new(1.0, 0.0, g[0]), q * Vector3::new(0.0, 1.0, g[1])])
    }

    /// The plan length that one photo pixel of a camera covers at a top point, in model units:
    /// the inverse of the smaller singular value of the Jacobian from plan coordinates on the
    /// plane of the top face ([`Scene::plan_tangents`]) to photo pixels, so the length along the
    /// direction in which the photo is coarsest (along the slope when the camera sees the face at
    /// a grazing angle). For the frame model the photo pixels are those of the pinhole of the
    /// camera's focal length: the score ignores the few percent by which the lens distortion
    /// changes the scale, and so costs a few products per camera. The fisheye model's scale
    /// changes by far more across its field (the image radius grows with the field angle, not its
    /// tangent), so its Jacobian is the model's own. `None` when the camera is behind the face or
    /// the point is not in front of the camera (no valid projection, for the fisheye model).
    pub fn plan_pixel(&self, camera: usize, top: &Top, tangents: &Matrix3x2<f64>) -> Option<f64> {
        let cam = &self.cameras[camera];
        if (cam.centre() - top.point).dot(&top.normal) <= 0.0 {
            return None;
        }
        let p = cam.rotation() * top.point + cam.pose.translation;
        let rt = cam.rotation() * tangents;
        let j = match &cam.model {
            LensCamera::Frame(model) => {
                if p.z.is_nan() || p.z <= 0.0 {
                    return None;
                }
                // d(pixel)/d(camera point) of the pinhole, f/z · [[1, 0, −x/z], [0, 1, −y/z]].
                let a = model.terms().f / p.z;
                let (u, v) = (p.x / p.z, p.y / p.z);
                Matrix2::new(
                    a * (rt[(0, 0)] - u * rt[(2, 0)]),
                    a * (rt[(0, 1)] - u * rt[(2, 1)]),
                    a * (rt[(1, 0)] - v * rt[(2, 0)]),
                    a * (rt[(1, 1)] - v * rt[(2, 1)]),
                )
            }
            LensCamera::Fisheye(model) => model.project_with_derivatives(&p)?.d_point * rt,
        };
        let s = smaller_singular_value(&j);
        (s.is_finite() && s > 0.0).then_some(1.0 / s).filter(|v| v.is_finite())
    }

    /// Whether a camera sees a point on the face `face` (the visibility operation).
    pub fn sees(&self, camera: &Camera, point: &Vector3<f64>, face: u32) -> Seen {
        self.index.face_point_visible(camera.centre(), point, face)
    }
}

/// The candidates of a pixel in the order of [`Scene::by_score`], one at a time. The score of a
/// camera is at least its bound `hypot(e · t, 1)`, so the cameras are kept by their shift `e · t`
/// (the bound grows with it), and the exact score (with the resolution, [`Scene::plan_pixel`]) is
/// worked out only for a camera whose bound is not above the best score worked out yet: the next
/// camera is then the best of those worked out, whatever the order of equal bounds. Most pixels
/// take their first or second camera, so most cameras are never worked out, and only the first
/// [`RANKED_FIRST`] are kept until a pixel passes them: a round of the geometry pass holds the
/// candidates of a tile's pixels, and a list of every camera for each took hundreds of megabytes
/// in small blocks (pxc-i8ie).
#[derive(Clone, Debug)]
pub struct Ranked {
    top: Top,
    tangents: Matrix3x2<f64>,
    /// Up and the slope's normal, on the side the top face is seen from.
    up: Vector3<f64>,
    normal: Vector3<f64>,
    pixel: f64,
    cams: Arc<[usize]>,
    /// The first cameras by shift (as many as there are), then those after them, once asked for.
    first: [Shifted; RANKED_FIRST],
    rest: Option<Vec<Shifted>>,
    next: usize,
    /// The cameras worked out and not yet given, least score (then image id) first.
    keyed: BinaryHeap<Reverse<Keyed>>,
}

/// The cameras of a [`Ranked`] kept from the start.
const RANKED_FIRST: usize = 24;

/// A camera by its shift: `e · t`, and its place in the candidates.
#[derive(Clone, Copy, Debug)]
struct Shifted(f64, u32);

impl Shifted {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// A score with its tie rule: the score, then the lower image id.
#[derive(Clone, Copy, Debug)]
struct Keyed(f64, u64, usize);

impl PartialEq for Keyed {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Keyed {}

impl PartialOrd for Keyed {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Keyed {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

impl Ranked {
    /// The candidate of place `k` by its shift.
    fn shifted(&self, scene: &Scene<'_>, k: usize) -> Shifted {
        let v = scene.cameras[self.cams[k]].centre() - self.top.point;
        let height = self.up.dot(&v);
        let across = self.normal.dot(&v);
        let shift = if height > 0.0 && across > 0.0 {
            scene.height_error * (v - self.up * height).norm() / across
        } else {
            f64::INFINITY
        };
        Shifted(shift, k as u32)
    }

    /// The candidate of place `at` by shift.
    fn at(&mut self, scene: &Scene<'_>, at: usize) -> Option<Shifted> {
        if at >= self.cams.len() {
            return None;
        }
        if at < RANKED_FIRST {
            return Some(self.first[at]);
        }
        if self.rest.is_none() {
            let last = self.first[RANKED_FIRST - 1];
            let all = (0..self.cams.len()).map(|k| self.shifted(scene, k));
            let mut rest: Vec<Shifted> = all.filter(|s| s.cmp(&last).is_gt()).collect();
            rest.sort_unstable_by(Shifted::cmp);
            self.rest = Some(rest);
        }
        self.rest.as_ref()?.get(at - RANKED_FIRST).copied()
    }

    /// The next camera in score order, or `None` when all were given.
    pub fn next(&mut self, scene: &Scene<'_>) -> Option<usize> {
        self.next_scored(scene).map(|(c, _)| c)
    }

    /// [`Ranked::next`] with the camera's score (the plan error of its sample in output pixels;
    /// infinite for a camera level with the point, below it, or behind the face).
    pub fn next_scored(&mut self, scene: &Scene<'_>) -> Option<(usize, f64)> {
        while let Some(Shifted(shift, k)) = self.at(scene, self.next) {
            let (bound, c) = (shift.hypot(1.0), self.cams[k as usize]);
            if self.keyed.peek().is_some_and(|Reverse(k)| bound > k.0) {
                break;
            }
            self.next += 1;
            let key = if bound.is_finite() {
                match scene.plan_pixel(c, &self.top, &self.tangents) {
                    Some(r) => shift
                        .hypot((scene.focus_factor(c, &self.top.point) * r / self.pixel).max(1.0))
                        .hypot(scene.sharp_term(c, &self.top.point)),
                    None => f64::INFINITY,
                }
            } else {
                f64::INFINITY
            };
            self.keyed.push(Reverse(Keyed(key, scene.cameras[c].image, c)));
        }
        self.keyed.pop().map(|Reverse(k)| (k.2, k.0))
    }
}

/// The slope of the top surface at the scale of a lattice (crate document, "Colour"), for the
/// resolution term of the score (and on a coarser lattice for its height error's normal): the top
/// surface seen from above is a height field; its gradient at a node of a lattice every
/// [`crate::SLOPE_STEP`] pixels (or the step of [`Slopes::with_step`]) from the raster's corner is
/// the minmod of the two one-sided differences of the heights of the top points at the nodes (the
/// one of smaller size when both have one sign, else zero; one alone when a neighbour has no top
/// point), so a node beside a step of the surface (the edge of an object on the floor) keeps the
/// slope of its own side. A pixel takes the bilinear interpolation of the gradients of the four
/// nodes around its centre. A node's value depends on the raster only, never on the rectangle that
/// asks for it, so a split of the raster into rectangles changes nothing; faces
/// smaller than the lattice no longer break the choice into single pixels.
#[derive(Clone, Debug)]
pub struct Slopes {
    /// The pixels between two nodes.
    step: u32,
    /// The first node (column, row) and the nodes per row.
    n0: i64,
    m0: i64,
    width: usize,
    /// The gradient (dz/dx, dz/dy of the plan) per node, rows of nodes from `m0`.
    gradient: Vec<[f64; 2]>,
}

impl Slopes {
    /// The lattice nodes around the pixels of `rect`.
    pub fn new(scene: &Scene<'_>, grid: &crate::grid::Grid, rect: &crate::grid::Rect) -> Self {
        Self::with_step(scene, grid, rect, crate::SLOPE_STEP)
    }

    /// The nodes of a lattice every `every` pixels around the pixels of `rect`.
    pub fn with_step(
        scene: &Scene<'_>,
        grid: &crate::grid::Grid,
        rect: &crate::grid::Rect,
        every: u32,
    ) -> Self {
        let b = f64::from(every);
        let cell = |c: u32| ((f64::from(c) + 0.5) / b).floor() as i64;
        let (n0, n1) = (cell(rect.x0), cell(rect.x0 + rect.w.max(1) - 1) + 1);
        let (m0, m1) = (cell(rect.y0), cell(rect.y0 + rect.h.max(1) - 1) + 1);
        // Heights with a margin of one node for the differences.
        let hw = (n1 - n0 + 3) as usize;
        let hh = (m1 - m0 + 3) as usize;
        let at = |n: i64, m: i64| grid.plan_at(n as f64 * b, m as f64 * b);
        let heights: Vec<Option<f64>> = (0..hw * hh)
            .map(|k| {
                let (n, m) = (n0 - 1 + (k % hw) as i64, m0 - 1 + (k / hw) as i64);
                scene.top_at(at(n, m)).map(|t| scene.height(&t.point))
            })
            .collect();
        let h = |a: usize, c: usize| heights[c * hw + a];
        // One node apart in plan: x grows with the column, y falls with the row.
        let step = b * grid.pixel;
        let diff = |lo: Option<f64>, mid: Option<f64>, hi: Option<f64>| {
            let Some(c) = mid else { return 0.0 };
            match (lo.map(|l| (c - l) / step), hi.map(|u| (u - c) / step)) {
                (Some(a), Some(b)) if a * b > 0.0 => {
                    if a.abs() < b.abs() {
                        a
                    } else {
                        b
                    }
                }
                (Some(_), Some(_)) => 0.0,
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 0.0,
            }
        };
        let width = (n1 - n0 + 1) as usize;
        let rows = (m1 - m0 + 1) as usize;
        let mut gradient = Vec::with_capacity(width * rows);
        for r in 0..rows {
            for c in 0..width {
                let (a, d) = (c + 1, r + 1);
                let gx = diff(h(a - 1, d), h(a, d), h(a + 1, d));
                let gy = -diff(h(a, d - 1), h(a, d), h(a, d + 1));
                gradient.push([gx, gy]);
            }
        }
        Self { step: every, n0, m0, width, gradient }
    }

    /// The plan gradient of the top surface at the centre of pixel (i, j) of the rectangle.
    pub fn gradient(&self, i: u32, j: u32) -> [f64; 2] {
        self.gradient_at(f64::from(i) + 0.5, f64::from(j) + 0.5)
    }

    /// The plan gradient at a point of the rectangle given in pixel units from the raster's
    /// corner ([`crate::grid::Grid::plan_at`]).
    pub fn gradient_at(&self, x: f64, y: f64) -> [f64; 2] {
        let b = f64::from(self.step);
        let (ci, cj) = (x / b, y / b);
        let (n, m) = (ci.floor(), cj.floor());
        let (fx, fy) = (ci - n, cj - m);
        let (c, r) = ((n as i64 - self.n0) as usize, (m as i64 - self.m0) as usize);
        let g = |c: usize, r: usize| self.gradient.get(r * self.width + c).copied().unwrap_or([0.0, 0.0]);
        let mut out = [0.0; 2];
        for (dr, wy) in [(0, 1.0 - fy), (1, fy)] {
            for (dc, wx) in [(0, 1.0 - fx), (1, fx)] {
                let v = g(c + dc, r + dr);
                out[0] += wx * wy * v[0];
                out[1] += wx * wy * v[1];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::testkit::{Kit, Material, rotation_q};

    /// Guards the score on a slope (pxc-dce2, pxc-6n37): a camera high above a steep face sees it
    /// at a grazing angle, so one photo pixel covers a long plan length up the slope (smeared text
    /// on the globe of `phone-42-checker`), and a height error along the face's normal moves its
    /// sample further in plan than the facing camera's (0.73 against 0.57 of the error), though
    /// its view is nearer to up. The camera that faces the slope comes first, for a fine output
    /// pixel and for a coarse one, where the photo of the high camera is still finer than the
    /// output and the height error alone decides.
    #[test]
    fn grazing_camera_yields_to_a_facing_one_at_fine_pixels() {
        let mut kit = Kit::default();
        kit.floor(0, 10, 0, 8, 0.0, |_, _| false);
        // A ramp rising three units per unit of x, its normal towards −x and up.
        kit.quad([4.0, 2.0, 0.0], [5.0, 2.0, 3.0], [5.0, 6.0, 3.0], [4.0, 6.0, 0.0], Material::Floor);
        kit.camera([5.8, 4.0, 11.0], [4.5, 4.0, 1.5]);
        kit.camera([1.5, 4.0, 9.0], [4.5, 4.0, 1.5]);
        let q = rotation_q();
        let (index, cameras, _) = kit.render(&q);
        let scene = Scene::new(
            &index,
            Kit::frame(&q),
            Kit::volume(&q, [-1.0, -1.0, -1.0], [11.0, 9.0, 12.0]),
            &cameras,
        );
        let top = scene.top_at([4.5, 4.0]).unwrap();
        assert!((scene.height(&top.point) - 1.5).abs() < 1e-9);
        // The high camera covers about 0.21 of plan up the slope with one photo pixel, the facing
        // one about 0.10.
        let tangents = scene.plan_tangents([3.0, 0.0]);
        let r: Vec<f64> = (0..2).map(|c| scene.plan_pixel(c, &top, &tangents).unwrap()).collect();
        assert!(r[0] > 0.18 && r[0] < 0.24 && r[1] < 0.12, "{r:?}");
        let normal = scene.slope_normal([3.0, 0.0]);
        assert_eq!(scene.by_score(&top, &tangents, &normal, &[0, 1], 0.04), vec![1, 0]);
        assert_eq!(scene.by_score(&top, &tangents, &normal, &[0, 1], 0.2), vec![1, 0]);
    }

    /// Guards the lazy order of [`Ranked`]: it gives the cameras in the order of the full sort by
    /// the score, though it works out the resolution of only some of them.
    #[test]
    fn ranked_order_is_the_full_sort() {
        let mut kit = Kit::default();
        kit.floor(0, 12, 0, 10, 0.0, |_, _| false);
        kit.dome([6.0, 5.0, 0.0], 2.5, 8, |_| 0.0);
        // More cameras than a pixel's list keeps from the start.
        for k in 0..30 {
            let a = std::f64::consts::TAU * k as f64 / 12.0;
            let r = 1.0 + 0.24 * k as f64;
            kit.camera([6.0 + r * a.cos(), 5.0 + r * a.sin(), 3.0 + 0.5 * (k % 5) as f64], [6.0, 5.0, 1.0]);
        }
        let q = rotation_q();
        let (index, cameras, _) = kit.render(&q);
        // Without the focus, and with photos blurred 1 to 2.6 times the sharp blur, whose
        // factor only raises their keys (the lazy order's bound holds).
        let blurred = crate::focus::Focus {
            models: cameras
                .iter()
                .map(|c| {
                    (
                        c.image,
                        crate::focus::Defocus {
                            base: 1.0 + 0.8 * (c.image % 3) as f64,
                            gain: 0.0,
                            focus: 0.0,
                        },
                    )
                })
                .collect(),
            norm: Some(1.0),
        };
        let blurred = blurred.for_cameras(&cameras);
        let mut points = 0;
        // And with the height error of the seams moved by image content.
        for (focus, e) in [
            (None, crate::SCORE_HEIGHT_ERROR),
            (blurred.as_ref(), crate::SCORE_HEIGHT_ERROR),
            (blurred.as_ref(), crate::CONTENT_SCORE_HEIGHT_ERROR),
        ] {
            let scene = Scene::new(
                &index,
                Kit::frame(&q),
                Kit::volume(&q, [-1.0, -1.0, -1.0], [13.0, 11.0, 8.0]),
                &cameras,
            )
            .with_focus(focus)
            .with_height_error(e);
            let cams: Vec<usize> = (0..cameras.len()).collect();
            let up = scene.frame.up();
            for (x, y) in [(6.0, 5.0), (7.9, 5.3), (4.4, 6.1), (6.2, 2.9), (1.0, 1.0), (10.5, 8.5)] {
                let top = scene.top_at([x, y]).unwrap();
                for (g, pixel) in [([0.0, 0.0], 0.02), ([1.5, -0.7], 0.02), ([0.3, 0.2], 0.3)] {
                    let tangents = scene.plan_tangents(g);
                    let n = scene.slope_normal(g);
                    let mut full: Vec<(f64, u64, usize)> = cams
                        .iter()
                        .map(|&c| {
                            let v = cameras[c].centre() - top.point;
                            let h = up.dot(&v);
                            let t = (v - up * h).norm() / n.dot(&v);
                            let key = match scene.plan_pixel(c, &top, &tangents) {
                                Some(r) if h > 0.0 && n.dot(&v) > 0.0 => {
                                    let f = focus.map_or(1.0, |_| 1.0 + 0.8 * (cameras[c].image % 3) as f64);
                                    (e * t).hypot((f * r / pixel).max(1.0))
                                }
                                _ => f64::INFINITY,
                            };
                            (key, cameras[c].image, c)
                        })
                        .collect();
                    full.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    let full: Vec<usize> = full.into_iter().map(|k| k.2).collect();
                    assert_eq!(
                        scene.by_score(&top, &tangents, &n, &cams, pixel),
                        full,
                        "at ({x}, {y}), {g:?}, {pixel}"
                    );
                    points += 1;
                }
            }
        }
        assert_eq!(points, 54);
    }
}
