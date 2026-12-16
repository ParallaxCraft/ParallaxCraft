//! The depth measure on a rendered scene (plans/fv/evaluation.md §8.4 "Depth maps"; MVP-C5,
//! extended by M4-09). One implementation: our runs ([`crate::cases`]) and the reference's stored
//! maps of tier 2R ([`crate::dense_reference`]) go through [`measure`].
//!
//! - **Evaluation views.** Each truth camera of an eligible image, at the manifest's evaluation
//!   level `L` of its photo (size `w >> L` by `h >> L`, the pyramid convention of
//!   `docs/conventions.md`: a principal point `p` becomes `(p + 0.5)/2^L − 0.5`). They come from
//!   the truth, never from the layout of the result. Each evaluation pixel has the weight 1 and
//!   belongs to its physical image only. A camera with lens terms is evaluated through its own
//!   model ([`EvalView`]); a fisheye image is covered whole, rays at and past 90° included, each
//!   pixel in the one axis view of its camera nearest its ray, so depth stays z in a perspective
//!   view and overlapping views count a pixel once.
//! - **Required regions** (the manifest's `[[depth.region]]`): field-angle bands of the
//!   evaluation pixels, each with its own values `<region>.<value>` beside the pooled ones, so a
//!   region (the outer field of a fisheye) meets its own thresholds.
//! - **Truth per pixel.** The ray of the pixel centre against the analytic scene: the first
//!   surface it meets, when that is in the evaluation volume, is the known surface (its z in the
//!   view). Known empty space is the depth interval of the ray inside the volume and in front of
//!   the known surface less the manifest's margin, or up to the bound of the volume when the ray
//!   meets no surface there. A ray that does not cross the volume has no truth. On a set with
//!   rendered reference depth and no surface (BlendedMVS, [`SurfaceTruth::Rendered`]; plans/fv/
//!   evaluation.md §8.4) the evaluation level is 0 and the known surface is the rendered z of the
//!   pixel; its known empty space is the ray in front of it less the margin; a pixel with no
//!   rendered depth has no truth, and so does the space behind a rendered depth.
//! - **Prediction.** Each valid sample of the result's map (its first stored level, the chosen
//!   size) is lifted with the camera, pose, and pixel mapping of its own depth view, then mapped
//!   by the one alignment of the reconstruction. Adjacent valid samples make triangles by a fixed
//!   diagonal (from `(i, j)` to `(i + 1, j + 1)`), never across an invalid sample or a depth jump
//!   larger than the manifest's relative jump. The part of a valid sample's pixel cell that none of
//!   its triangles covers is its footprint, at its own depth in its own view: each cell is four
//!   quarters, each quarter is two halves split by that diagonal, and a half lies in exactly one
//!   triangle of the quad of samples around it, so a half whose triangle was not made is a piece
//!   of the footprint. The prediction at an evaluation pixel is the nearest positive z, in the
//!   evaluation view, of the intersections of its ray with every triangle and footprint piece
//!   (exact ray and triangle intersection, so z is never interpolated in the image plane). A
//!   piece with a corner not in front of the evaluation camera is left out and counted
//!   (`behind_pieces`).
//! - **Values** (pooled over all evaluation pixels of all eligible images, equal weights):
//!   `valid_share` (known-surface pixels with a finite positive prediction, over all known-surface
//!   pixels), `correct_share` (those with a relative error `|z − z_true| / z_true` within the
//!   manifest's limit), the median and 90th percentile of the relative error (nearest rank) on
//!   the pixels valid in both, `missing_samples`, `false_share` (pixels whose prediction is inside
//!   their known-empty interval, over all pixels with such an interval, a ray with a known surface
//!   farther away included; a missing prediction is not false), and `no_truth_predictions`
//!   (predictions on rays with no truth). A missing map gives no valid pixel.
//!
//! The result side reads only the stored numbers of the depth view (`fx, fy, skew, cx, cy`, the
//! pose), with the stated convention of `parallaxcraft-artifact`'s depth schema written out again
//! here: `u = cx + fx·X/Z + skew·Y/Z`, `v = cy + fy·Y/Z`.

use std::collections::BTreeMap;

use nalgebra::Vector3;
use parallaxcraft_types::Pose;

use crate::align::Alignment;
use crate::surface::AnalyticScene;

type V = Vector3<f64>;

/// The fixed rules of the depth measure (from the fixture manifest).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    /// The evaluation volume, an axis-aligned box in the evaluation frame.
    pub volume: [[f64; 3]; 2],
    /// The relative depth jump past which two adjacent samples are not joined.
    pub jump: f64,
    /// The relative error limit of a correct depth.
    pub error_limit: f64,
    /// The known surface less this distance (along the ray, in z of the view) bounds known empty
    /// space.
    pub margin: f64,
}

/// A pinhole view: `u = cx + fx·X/Z + skew·Y/Z`, `v = cy + fy·Y/Z`, pixel centres at whole
/// numbers, `x_view = R·x_frame + t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub skew: f64,
    pub cx: f64,
    pub cy: f64,
    pub pose: Pose,
}

impl View {
    /// The direction of pixel `(u, v)` in the view frame, at z = 1.
    pub(crate) fn ray(&self, u: f64, v: f64) -> V {
        let y = (v - self.cy) / self.fy;
        V::new((u - self.cx - self.skew * y) / self.fx, y, 1.0)
    }

    /// The pixel of a view-frame point in front of the camera.
    pub(crate) fn project(&self, p: &V) -> Option<[f64; 2]> {
        (p.z > 0.0).then(|| {
            let (x, y) = (p.x / p.z, p.y / p.z);
            [self.cx + self.fx * x + self.skew * y, self.cy + self.fy * y]
        })
    }

    /// The evaluation view of a truth camera at level `level` of its photo: an ideal pinhole
    /// (the truth readers refuse distortion), with the principal point offsets of `docs/conventions.md`.
    pub fn of_truth(camera: &crate::truth::TruthCamera, level: u32) -> View {
        let s = f64::from(1u32 << level.min(16));
        let t = &camera.terms;
        let (w, h) = (f64::from(camera.width), f64::from(camera.height));
        View {
            width: (camera.width >> level).max(1),
            height: (camera.height >> level).max(1),
            fx: (t.f + t.b1) / s,
            fy: t.f / s,
            skew: t.b2 / s,
            cx: (w / 2.0 + t.cx) / s - 0.5,
            cy: (h / 2.0 + t.cy) / s - 0.5,
            pose: camera.pose,
        }
    }
}

/// An evaluation view: a truth camera at the manifest's level, with the ray of each pixel centre
/// (`None`: the pixel is outside the usable image of the camera's model). Depth is z in a
/// perspective view (plans/plan.md §3.8): a pinhole or frame camera is its own perspective view;
/// a fisheye image is covered by the six axis views of its camera (front, right, left, down, up,
/// back), and each pixel belongs to the one whose axis is nearest its ray, so rays at and past 90°
/// are evaluated and overlapping views never count a pixel twice. Each ray is scaled to unit z in
/// its own view: the ray parameter of an intersection is its depth there.
#[derive(Clone, Debug)]
pub struct EvalView {
    pub width: u32,
    pub height: u32,
    pub pose: Pose,
    projection: Projection,
    rays: Vec<Option<V>>,
}

#[derive(Clone, Copy, Debug)]
enum Projection {
    Pinhole(View),
    Lens(crate::analytic::Lens),
}

impl EvalView {
    /// A pinhole evaluation view.
    pub fn pinhole(view: View) -> EvalView {
        let rays = (0..view.height)
            .flat_map(|j| (0..view.width).map(move |i| Some(view.ray(f64::from(i), f64::from(j)))))
            .collect();
        EvalView {
            width: view.width,
            height: view.height,
            pose: view.pose,
            projection: Projection::Pinhole(view),
            rays,
        }
    }

    /// The evaluation view of a truth camera at level `level` of its photo: an ideal pinhole as
    /// [`View::of_truth`] when the camera has no lens terms, else its frame or fisheye model with
    /// the terms at the level (f, b1, b2 divided by `2^level`, the principal point by the pyramid
    /// convention of `docs/conventions.md`, the distortion terms as they are) and its stated
    /// maximum field angle.
    pub fn of_truth(camera: &crate::truth::TruthCamera, level: u32) -> EvalView {
        use crate::analytic::{Lens, Model};
        use parallaxcraft_types::sensor::CameraModelKind;

        let pin = View::of_truth(camera, level);
        let t = camera.terms.to_array();
        let lens_terms = t[3..11].iter().any(|v| *v != 0.0);
        let model = match camera.model {
            CameraModelKind::Frame if !lens_terms => return EvalView::pinhole(pin),
            CameraModelKind::Frame => Model::Frame,
            CameraModelKind::Fisheye => {
                Model::Fisheye { max_theta: camera.max_field_angle.unwrap_or(std::f64::consts::PI) }
            }
        };
        let s = f64::from(1u32 << level.min(16));
        let (w, h) = (pin.width, pin.height);
        let mut terms = t;
        terms[0] = t[0] / s;
        terms[1] = (f64::from(camera.width) / 2.0 + t[1]) / s - f64::from(w) / 2.0;
        terms[2] = (f64::from(camera.height) / 2.0 + t[2]) / s - f64::from(h) / 2.0;
        terms[11] = t[11] / s;
        terms[12] = t[12] / s;
        let lens = Lens { model, terms, width: w, height: h };
        let fisheye = matches!(model, Model::Fisheye { .. });
        let rays = (0..h)
            .flat_map(|j| (0..w).map(move |i| (i, j)))
            .map(|(i, j)| {
                let d = lens.checked_ray([f64::from(i), f64::from(j)]).ok()?;
                // Unit z in the pixel's own perspective view: the camera's own for a frame camera,
                // the nearest axis view for a fisheye.
                let axis = if fisheye { d.x.abs().max(d.y.abs()).max(d.z.abs()) } else { d.z };
                (axis > 0.0).then(|| d / axis)
            })
            .collect();
        EvalView { width: w, height: h, pose: camera.pose, projection: Projection::Lens(lens), rays }
    }

    /// The ray of pixel `(i, j)` in the camera frame, scaled to unit depth in its own view.
    fn ray(&self, i: u32, j: u32) -> Option<V> {
        self.rays[(j * self.width + i) as usize]
    }

    /// The pixel of a camera-frame point; `None` behind a pinhole or past a lens's usable field.
    fn project(&self, p: &V) -> Option<[f64; 2]> {
        match &self.projection {
            Projection::Pinhole(v) => v.project(p),
            Projection::Lens(l) => l.checked_pixel(p).ok(),
        }
    }

    /// How far a triangle's pixels may lie outside the box of its corners' pixels: none for a
    /// pinhole (straight edges stay straight), one pixel for a lens model.
    fn pad(&self) -> f64 {
        match self.projection {
            Projection::Pinhole(_) => 0.0,
            Projection::Lens(_) => 1.0,
        }
    }
}

/// A required region of the evaluation views (from the manifest): the pixels whose ray makes a
/// field angle with the camera axis in `[min_deg, max_deg)` and, with `bounds`, whose known
/// surface point lies in that box of the evaluation frame (a thin part of the scene: its
/// completeness is the region's valid and correct shares); its values named `<name>.<value>`.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub name: String,
    pub min_deg: f64,
    pub max_deg: f64,
    pub bounds: Option<[[f64; 3]; 2]>,
}

impl Region {
    /// Whether a pixel of field angle `field` (degrees) whose known surface point is `surface`
    /// belongs to the region.
    fn holds(&self, field: f64, surface: Option<V>) -> bool {
        let inside = match (self.bounds, surface) {
            (None, _) => true,
            (Some([lo, hi]), Some(p)) => (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]),
            (Some(_), None) => false,
        };
        field >= self.min_deg && field < self.max_deg && inside
    }
}

/// One map of the result: its depth view (in the result frame) and its first stored level.
#[derive(Clone, Copy, Debug)]
pub struct ResultMap<'a> {
    pub view: View,
    pub width: u32,
    pub height: u32,
    /// z in the depth view, one per sample, row by row.
    pub depth: &'a [f32],
    pub valid: &'a [bool],
}

/// One physical image: its truth camera and the result maps of that image (none: a missing map).
#[derive(Clone, Debug)]
pub struct Image<'a> {
    pub truth: &'a crate::truth::TruthCamera,
    pub maps: Vec<ResultMap<'a>>,
}

/// A footprint piece: its sample and its corners in the image plane of the depth view.
type Piece = ((i64, i64), [(f64, f64); 3]);

/// The nearest positive z, in `eval`, of the lifted and aligned triangles and footprint pieces of
/// `map`, for each pixel of `eval` (`f64::INFINITY`: no intersection). Returns the pieces left
/// out because a corner is not in front of `eval`.
fn rasterise(
    map: &ResultMap<'_>,
    eval: &EvalView,
    alignment: &Alignment,
    rules: &Rules,
    z: &mut [f64],
) -> u64 {
    let (w, h) = (map.width as usize, map.height as usize);
    let at = |i: usize, j: usize| j * w + i;
    let sample = |i: i64, j: i64| -> Option<f64> {
        if i < 0 || j < 0 || i as usize >= w || j as usize >= h {
            return None;
        }
        let k = at(i as usize, j as usize);
        let d = f64::from(map.depth[k]);
        (map.valid[k] && d.is_finite() && d > 0.0).then_some(d)
    };
    let joined = |a: f64, b: f64| (a - b).abs() <= rules.jump * a.min(b);
    // A point of the depth view at pixel (u, v) and depth d, in the evaluation view.
    let to_eval = |u: f64, v: f64, d: f64| -> V {
        let x_view = map.view.ray(u, v) * d;
        let x_frame = map.view.pose.camera_to_scene(&x_view);
        eval.pose.scene_to_camera(&alignment.point(&x_frame))
    };
    let mut behind = 0u64;
    let mut draw = |t: [V; 3], z: &mut [f64]| {
        if t.iter().any(|p| eval.project(p).is_none()) {
            behind += 1;
            return;
        }
        draw_triangle(&t, eval, z);
    };
    // The two triangles of the quad at (a, b): A = (a,b),(a+1,b),(a+1,b+1); B = (a,b),(a+1,b+1),(a,b+1).
    let triangle_made = |a: i64, b: i64, upper: bool| -> bool {
        let third = if upper { sample(a + 1, b) } else { sample(a, b + 1) };
        match (sample(a, b), sample(a + 1, b + 1), third) {
            (Some(p), Some(q), Some(r)) => joined(p, q) && joined(q, r) && joined(p, r),
            _ => false,
        }
    };
    for b in -1..h as i64 {
        for a in -1..w as i64 {
            for upper in [true, false] {
                if triangle_made(a, b, upper) {
                    let corners = if upper {
                        [(a, b), (a + 1, b), (a + 1, b + 1)]
                    } else {
                        [(a, b), (a + 1, b + 1), (a, b + 1)]
                    };
                    let t =
                        corners.map(|(i, j)| to_eval(i as f64, j as f64, sample(i, j).unwrap_or(f64::NAN)));
                    draw(t, z);
                    continue;
                }
                // The footprint pieces in this triangle of the quad, of each valid corner sample.
                let (af, bf) = (a as f64, b as f64);
                let m = (af + 0.5, bf + 0.5);
                let pieces: &[Piece] = if upper {
                    &[
                        ((a, b), [(af, bf), (af + 0.5, bf), m]),
                        ((a + 1, b), [(af + 0.5, bf), (af + 1.0, bf), m]),
                        ((a + 1, b), [(af + 1.0, bf), (af + 1.0, bf + 0.5), m]),
                        ((a + 1, b + 1), [(af + 1.0, bf + 0.5), (af + 1.0, bf + 1.0), m]),
                    ]
                } else {
                    &[
                        ((a, b), [(af, bf), m, (af, bf + 0.5)]),
                        ((a, b + 1), [(af, bf + 0.5), m, (af, bf + 1.0)]),
                        ((a, b + 1), [(af, bf + 1.0), m, (af + 0.5, bf + 1.0)]),
                        ((a + 1, b + 1), [(af + 0.5, bf + 1.0), m, (af + 1.0, bf + 1.0)]),
                    ]
                };
                for ((i, j), corners) in pieces {
                    if let Some(d) = sample(*i, *j) {
                        draw(corners.map(|(u, v)| to_eval(u, v, d)), z);
                    }
                }
            }
        }
    }
    behind
}

/// The nearest intersection of each evaluation pixel ray with the triangle `t` (in the
/// evaluation camera frame, every corner with a pixel), as depth in the pixel's own view, into `z`.
fn draw_triangle(t: &[V; 3], eval: &EvalView, z: &mut [f64]) {
    let Some(px) = t.iter().map(|p| eval.project(p)).collect::<Option<Vec<_>>>() else { return };
    let pad = eval.pad();
    let (umin, umax) = px
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p[0] - pad), b.max(p[0] + pad)));
    let (vmin, vmax) = px
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p[1] - pad), b.max(p[1] + pad)));
    let (w, h) = (f64::from(eval.width), f64::from(eval.height));
    if !(umax >= 0.0 && vmax >= 0.0 && umin <= w - 1.0 && vmin <= h - 1.0) {
        return;
    }
    let (i0, i1) = (umin.max(0.0).ceil() as u32, umax.min(w - 1.0).floor() as u32);
    let (j0, j1) = (vmin.max(0.0).ceil() as u32, vmax.min(h - 1.0).floor() as u32);
    let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
    for j in j0..=j1 {
        for i in i0..=i1 {
            // Möller and Trumbore (1997), the ray from the view centre at unit depth.
            let Some(d) = eval.ray(i, j) else { continue };
            let p = d.cross(&e2);
            let det = e1.dot(&p);
            if det.abs() < 1e-300 {
                continue;
            }
            let s = -t[0];
            let bu = s.dot(&p) / det;
            let q = s.cross(&e1);
            let bv = d.dot(&q) / det;
            const EDGE: f64 = 1e-12;
            if bu < -EDGE || bv < -EDGE || bu + bv > 1.0 + EDGE {
                continue;
            }
            let depth = e2.dot(&q) / det;
            let k = (j * eval.width + i) as usize;
            if depth > 0.0 && depth < z[k] {
                z[k] = depth;
            }
        }
    }
}

/// The truth of the known surface: the analytic scene, or rendered reference depth by truth
/// camera label (module text).
#[derive(Clone, Copy, Debug)]
pub enum SurfaceTruth<'a> {
    Scene(&'a AnalyticScene),
    Rendered(&'a BTreeMap<String, crate::truth::RenderedDepth>),
}

/// The truth of one evaluation pixel from rendered depth `z` (0: none).
fn rendered_truth(z: f32, margin: f64) -> (Option<f64>, Option<[f64; 2]>) {
    let z = f64::from(z);
    if z <= 0.0 {
        return (None, None);
    }
    (Some(z), (z - margin > 0.0).then_some([0.0, z - margin]))
}

/// The truth of one evaluation pixel: the known surface z, and the known empty interval in z.
fn truth_of(
    scene: &AnalyticScene,
    eval: &EvalView,
    i: u32,
    j: u32,
    rules: &Rules,
) -> (Option<f64>, Option<[f64; 2]>) {
    let Some(d_view) = eval.ray(i, j) else { return (None, None) };
    let o = eval.pose.centre();
    let d = eval.pose.camera_to_scene(&d_view) - o;
    // The ray parameter is the depth in the pixel's view, since the view ray has unit depth.
    let (mut t_in, mut t_out) = (0.0f64, f64::INFINITY);
    for k in 0..3 {
        let (lo, hi) = (rules.volume[0][k], rules.volume[1][k]);
        if d[k] == 0.0 {
            if o[k] < lo || o[k] > hi {
                return (None, None);
            }
            continue;
        }
        let (a, b) = ((lo - o[k]) / d[k], (hi - o[k]) / d[k]);
        t_in = t_in.max(a.min(b));
        t_out = t_out.min(a.max(b));
    }
    if t_in > t_out {
        return (None, None);
    }
    let hit = scene.first_hit(&o, &d);
    let surface = hit.filter(|t| *t >= t_in && *t <= t_out);
    let end = t_out.min(hit.map_or(f64::INFINITY, |t| t - rules.margin));
    let empty = (end > t_in).then_some([t_in, end]);
    (surface, empty)
}

/// The counts of one pool of evaluation pixels (all of them, or one region).
#[derive(Default)]
struct Tally {
    errors: Vec<f64>,
    known: u64,
    valid: u64,
    correct: u64,
    empty_rays: u64,
    false_predictions: u64,
}

impl Tally {
    fn add(&mut self, surface: Option<f64>, empty: Option<[f64; 2]>, predicted: Option<f64>, limit: f64) {
        if let Some(t) = surface {
            self.known += 1;
            if let Some(p) = predicted {
                self.valid += 1;
                let e = (p - t).abs() / t;
                self.errors.push(e);
                self.correct += u64::from(e <= limit);
            }
        }
        if let Some([a, b]) = empty {
            self.empty_rays += 1;
            self.false_predictions += u64::from(predicted.is_some_and(|p| p >= a && p <= b));
        }
    }

    /// The values of the pool, each name after `prefix`.
    fn values(mut self, prefix: &str, v: &mut BTreeMap<String, f64>) {
        self.errors.sort_by(f64::total_cmp);
        let e = &self.errors;
        let rank = |q: f64| e[((q * e.len() as f64).ceil() as usize).clamp(1, e.len()) - 1];
        let share = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 / of as f64 };
        let mut put = |name: &str, x: f64| {
            v.insert(format!("{prefix}{name}"), x);
        };
        put("valid_share", share(self.valid, self.known));
        put("correct_share", share(self.correct, self.known));
        if !e.is_empty() {
            put("relative_error_median", rank(0.5));
            put("relative_error_p90", rank(0.9));
        }
        if self.empty_rays > 0 {
            put("false_share", share(self.false_predictions, self.empty_rays));
        }
        put("known_surface_samples", self.known as f64);
        put("missing_samples", (self.known - self.valid) as f64);
        put("known_empty_rays", self.empty_rays as f64);
        put("false_predictions", self.false_predictions as f64);
    }
}

/// The measure (module text), over all evaluation pixels and, apart, over each required region
/// (its values named `<region>.<value>`).
pub fn measure(
    images: &[Image<'_>],
    truth: SurfaceTruth<'_>,
    alignment: &Alignment,
    level: u32,
    rules: &Rules,
    regions: &[Region],
) -> BTreeMap<String, f64> {
    let mut all = Tally::default();
    let mut per_region: Vec<Tally> = regions.iter().map(|_| Tally::default()).collect();
    let (mut no_truth, mut behind, mut maps) = (0u64, 0u64, 0u64);
    for image in images {
        let eval = EvalView::of_truth(image.truth, level);
        let rendered = match truth {
            SurfaceTruth::Rendered(maps) => match maps.get(&image.truth.label) {
                Some(r) if level == 0 && (r.width, r.height) == (eval.width, eval.height) => Some(r),
                _ => continue,
            },
            SurfaceTruth::Scene(_) => None,
        };
        let mut z = vec![f64::INFINITY; eval.width as usize * eval.height as usize];
        for map in &image.maps {
            maps += 1;
            behind += rasterise(map, &eval, alignment, rules, &mut z);
        }
        for j in 0..eval.height {
            for i in 0..eval.width {
                let predicted = z[(j * eval.width + i) as usize];
                let predicted = (predicted.is_finite() && predicted > 0.0).then_some(predicted);
                let known = match (truth, rendered) {
                    (_, Some(r)) => rendered_truth(r.z[(j * eval.width + i) as usize], rules.margin),
                    (SurfaceTruth::Scene(scene), None) => truth_of(scene, &eval, i, j, rules),
                    (SurfaceTruth::Rendered(_), None) => (None, None),
                };
                match known {
                    (None, None) => no_truth += u64::from(predicted.is_some()),
                    (surface, empty) => {
                        all.add(surface, empty, predicted, rules.error_limit);
                        if regions.is_empty() {
                            continue;
                        }
                        let Some(d) = eval.ray(i, j) else { continue };
                        let field = d.x.hypot(d.y).atan2(d.z).to_degrees();
                        // The known surface point: the ray parameter is the depth in the view.
                        let point = surface.map(|t| {
                            let o = eval.pose.centre();
                            o + (eval.pose.camera_to_scene(&d) - o) * t
                        });
                        for (r, t) in regions.iter().zip(&mut per_region) {
                            if r.holds(field, point) {
                                t.add(surface, empty, predicted, rules.error_limit);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut v = BTreeMap::new();
    all.values("", &mut v);
    for (r, t) in regions.iter().zip(per_region) {
        t.values(&format!("{}.", r.name), &mut v);
    }
    v.insert("no_truth_predictions".into(), no_truth as f64);
    v.insert("error_limit".into(), rules.error_limit);
    v.insert("images".into(), images.len() as f64);
    v.insert("maps".into(), maps as f64);
    v.insert("behind_pieces".into(), behind as f64);
    v
}

#[cfg(test)]
mod tests {
    use nalgebra::UnitQuaternion;
    use parallaxcraft_types::sensor::FrameTerms;

    use super::*;
    use crate::truth::TruthCamera;

    const RULES: Rules =
        Rules { volume: [[-6.0, -6.0, -1.0], [6.0, 6.0, 5.0]], jump: 0.05, error_limit: 0.005, margin: 0.05 };

    fn identity() -> Alignment {
        Alignment {
            scale: 1.0,
            rotation: UnitQuaternion::identity(),
            translation: V::zeros(),
            conditioning: 1.0,
            used: Vec::new(),
        }
    }

    /// A view along +z from the origin, `f` = 10, the principal point at (pu, pv).
    fn view(w: u32, h: u32, pu: f64, pv: f64, centre: V) -> View {
        View {
            width: w,
            height: h,
            fx: 10.0,
            fy: 10.0,
            skew: 0.0,
            cx: pu,
            cy: pv,
            pose: Pose::from_centre(UnitQuaternion::identity(), &centre),
        }
    }

    fn map<'a>(view: View, w: u32, h: u32, depth: &'a [f32], valid: &'a [bool]) -> ResultMap<'a> {
        ResultMap { view, width: w, height: h, depth, valid }
    }

    fn predict(m: &ResultMap<'_>, eval: &View) -> Vec<f64> {
        let mut z = vec![f64::INFINITY; (eval.width * eval.height) as usize];
        rasterise(m, &EvalView::pinhole(*eval), &identity(), &RULES, &mut z);
        z
    }

    /// The analytic depth cases of E §8.4: two 2 × 2 blocks at z = 10 and z = 5 side by side are
    /// not joined across the jump (a ray in the far block's last cell gets the far depth, never a
    /// value between); a ray between the samples of one block meets its triangle; an isolated
    /// sample keeps its whole cell; and after a sideways move of the evaluation camera, a
    /// foreground footprint over a background triangle wins.
    #[test]
    fn rasterised_prediction_keeps_jumps_isolated_samples_and_the_nearer_depth() {
        // Columns 0 and 1 at z = 10, columns 2 and 3 at z = 5, rows 0 and 1; sample (6, 0) alone.
        let (w, h) = (8, 2);
        let mut depth = vec![0.0f32; 16];
        let mut valid = vec![false; 16];
        for j in 0..2 {
            for i in 0..4 {
                depth[j * 8 + i] = if i < 2 { 10.0 } else { 5.0 };
                valid[j * 8 + i] = true;
            }
        }
        depth[6] = 5.0;
        valid[6] = true;
        let own = view(w, h, 0.0, 0.0, V::zeros());
        let m = map(own, w, h, &depth, &valid);
        // One evaluation pixel whose ray passes through (u, v) of the map's image plane (the
        // principal point moves the pixel centre).
        let at = |u: f64, v: f64| predict(&m, &view(1, 1, -u, -v, V::zeros()))[0];
        assert!((at(0.5, 0.5) - 10.0).abs() < 1e-9, "inside the far block's triangles");
        assert!((at(1.25, 0.4) - 10.0).abs() < 1e-9, "the far sample's footprint, not a bridge");
        assert!((at(1.75, 0.4) - 5.0).abs() < 1e-9, "the near sample's footprint");
        assert!((at(6.4, 0.1) - 5.0).abs() < 1e-9 && (at(5.6, -0.4) - 5.0).abs() < 1e-9, "the isolated cell");
        assert!(at(6.6, 0.0).is_infinite() && at(6.0, 0.6).is_infinite(), "nothing past the cell");

        // A far block (z = 10, columns 0..2, rows 0..2) and an isolated near sample at (5, 0),
        // z = 5. Moved by 4.5 along x, the evaluation ray at u = −4, v = 0.25 of the map's own
        // image plane meets both; the nearer wins.
        let mut depth = vec![0.0f32; 18];
        let mut valid = vec![false; 18];
        for j in 0..3 {
            for i in 0..3 {
                depth[j * 6 + i] = 10.0;
                valid[j * 6 + i] = true;
            }
        }
        depth[5] = 5.0;
        valid[5] = true;
        let m = map(own, 6, 3, &depth, &valid);
        let moved = view(1, 1, 4.0, -0.25, V::new(4.5, 0.0, 0.0));
        assert!((predict(&m, &moved)[0] - 5.0).abs() < 1e-9);
        valid[5] = false;
        let m = map(own, 6, 3, &depth, &valid);
        assert!((predict(&m, &moved)[0] - 10.0).abs() < 1e-9, "the background triangle alone");
    }

    /// The ground z = 0 seen straight down from z = 10 by an 8 × 8 camera: a map with the true
    /// depth but for one sample 0.3 % off (correct), one 2 % off (valid, not correct), one wrong
    /// foreground sample at 60 % of the depth (isolated by the jump: valid, not correct, and a false
    /// prediction in known empty space), and one invalid sample (missing). The same map in a frame
    /// at half the scale, with the alignment's scale 2, gives the same values.
    #[test]
    fn depth_measure_gives_the_hand_values() {
        let scene = AnalyticScene { boxes: Vec::new(), ground: Some(0.0) };
        let down = UnitQuaternion::from_axis_angle(&V::x_axis(), std::f64::consts::PI);
        let truth = TruthCamera {
            label: "a".into(),
            photo: Some("a.jpg".into()),
            pose: Pose::from_centre(down, &V::new(0.0, 0.0, 10.0)),
            width: 8,
            height: 8,
            terms: FrameTerms::pinhole(8.0),
            model: parallaxcraft_types::sensor::CameraModelKind::Frame,
            max_field_angle: None,
        };
        let own = View::of_truth(&truth, 0);
        let mut depth = vec![10.0f32; 64];
        let mut valid = vec![true; 64];
        depth[9] = 10.03;
        depth[20] = 10.2;
        depth[42] = 6.0;
        valid[54] = false;
        let images = [Image { truth: &truth, maps: vec![map(own, 8, 8, &depth, &valid)] }];
        let v = measure(&images, SurfaceTruth::Scene(&scene), &identity(), 0, &RULES, &[]);
        let expect = [
            ("valid_share", 63.0 / 64.0),
            ("correct_share", 61.0 / 64.0),
            ("false_share", 1.0 / 64.0),
            ("missing_samples", 1.0),
            ("known_surface_samples", 64.0),
            ("no_truth_predictions", 0.0),
            ("relative_error_median", 0.0),
        ];
        for (k, x) in expect {
            assert!((v[k] - x).abs() < 1e-6, "{k}: {} (expected {x}); {v:?}", v[k]);
        }

        // A box region holds the pixels whose known surface point is in it, never those whose
        // ray only passes through it: the ground at x >= 0 is columns 4 to 7 (32 pixels, among
        // them the 2 % sample and the invalid one); a box above the ground holds none.
        let boxed = |name: &str, lo: [f64; 3], hi: [f64; 3]| Region {
            name: name.into(),
            min_deg: 0.0,
            max_deg: 180.0,
            bounds: Some([lo, hi]),
        };
        let regions = [
            boxed("east", [0.0, -6.0, -0.5], [6.0, 6.0, 0.5]),
            boxed("above", [-6.0, -6.0, 1.0], [6.0, 6.0, 2.0]),
        ];
        let r = measure(&images, SurfaceTruth::Scene(&scene), &identity(), 0, &RULES, &regions);
        assert_eq!(r["east.known_surface_samples"], 32.0, "{r:?}");
        assert!((r["east.valid_share"] - 31.0 / 32.0).abs() < 1e-9, "{r:?}");
        assert!((r["east.correct_share"] - 30.0 / 32.0).abs() < 1e-9, "{r:?}");
        assert_eq!(r["above.known_surface_samples"], 0.0, "{r:?}");

        // Half the scale: depths and the camera centre halved; the alignment doubles them.
        let half: Vec<f32> = depth.iter().map(|d| d / 2.0).collect();
        let small = View { pose: Pose::from_centre(down, &V::new(0.0, 0.0, 5.0)), ..own };
        let images = [Image { truth: &truth, maps: vec![map(small, 8, 8, &half, &valid)] }];
        let doubled = Alignment { scale: 2.0, ..identity() };
        let w = measure(&images, SurfaceTruth::Scene(&scene), &doubled, 0, &RULES, &[]);
        for (k, x) in expect {
            assert!((w[k] - x).abs() < 1e-6, "{k} at half scale: {}; {w:?}", w[k]);
        }

        // No map: nothing valid, nothing false.
        let images = [Image { truth: &truth, maps: Vec::new() }];
        let v = measure(&images, SurfaceTruth::Scene(&scene), &identity(), 0, &RULES, &[]);
        assert_eq!((v["valid_share"], v["false_share"], v["missing_samples"]), (0.0, 0.0, 64.0));
    }

    /// A fisheye evaluation view covers its whole usable image, rays past 90° included (E §8.4
    /// "Depth maps", D19): a fisheye camera 1 above the ground z = 0, looking along +x with a
    /// 110° field, and the exact map of a wide pinhole looking straight down from the same place.
    /// The ground behind the camera (field angle past 90°) is evaluated in the outer region and
    /// predicted exactly; a measure that took z of the fisheye camera (negative there) or cut the
    /// field at 90° finds no valid outer pixel. Two copies of the map (overlapping virtual views
    /// of one image) change no value.
    #[test]
    fn fisheye_views_cover_the_outer_field_and_count_overlap_once() {
        use nalgebra::{Matrix3, Rotation3};

        let scene = AnalyticScene { boxes: Vec::new(), ground: Some(0.0) };
        let rules = Rules {
            volume: [[-50.0, -50.0, -1.0], [50.0, 50.0, 5.0]],
            jump: 0.05,
            error_limit: 0.005,
            margin: 0.05,
        };
        // World to camera: camera x = world −y, y = world −z, z = world +x.
        let along_x =
            Rotation3::from_matrix_unchecked(Matrix3::new(0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0));
        let centre = V::new(0.0, 0.0, 1.0);
        let truth = TruthCamera {
            label: "f".into(),
            photo: Some("f.jpg".into()),
            pose: Pose::from_centre(UnitQuaternion::from_rotation_matrix(&along_x), &centre),
            width: 32,
            height: 32,
            terms: FrameTerms::pinhole(8.0),
            model: parallaxcraft_types::sensor::CameraModelKind::Fisheye,
            max_field_angle: Some(110f64.to_radians()),
        };
        let down = UnitQuaternion::from_axis_angle(&V::x_axis(), std::f64::consts::PI);
        let (w, h) = (64u32, 64u32);
        let own = View {
            width: w,
            height: h,
            fx: 8.0,
            fy: 8.0,
            skew: 0.0,
            cx: 31.5,
            cy: 31.5,
            pose: Pose::from_centre(down, &centre),
        };
        let depth = vec![1.0f32; (w * h) as usize];
        let valid = vec![true; (w * h) as usize];
        let outer = [Region { name: "outer".into(), min_deg: 90.0, max_deg: 180.0, bounds: None }];
        let one = [Image { truth: &truth, maps: vec![map(own, w, h, &depth, &valid)] }];
        let v = measure(&one, SurfaceTruth::Scene(&scene), &identity(), 0, &rules, &outer);
        assert!(v["outer.known_surface_samples"] > 20.0, "{v:?}");
        assert!(v["outer.correct_share"] > 0.5, "{v:?}");
        assert!(v["outer.relative_error_p90"] < 1e-9, "{v:?}");
        assert!(v["valid_share"] > 0.5 && v["relative_error_p90"] < 1e-9, "{v:?}");
        let two = [Image {
            truth: &truth,
            maps: vec![map(own, w, h, &depth, &valid), map(own, w, h, &depth, &valid)],
        }];
        let w2 = measure(&two, SurfaceTruth::Scene(&scene), &identity(), 0, &rules, &outer);
        for k in [
            "valid_share",
            "correct_share",
            "known_surface_samples",
            "outer.valid_share",
            "outer.known_surface_samples",
        ] {
            assert_eq!(v[k], w2[k], "{k}");
        }
    }
}
