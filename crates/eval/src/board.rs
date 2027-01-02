//! The truth checks of `phone-42-checker` (bead pxc-5vuf): a printed checkerboard of known
//! geometry (9 × 6 inner corners, 25.0 mm squares, flat on a wooden board) whose corners were
//! measured in the photos (`truth/corners.json`, with OpenCV, outside the repository), against
//! the products of a run.
//!
//! - **C3** ([`orientation_check`]): our adjusted calibration against an independent OpenCV
//!   calibration on the same corners (`truth/opencv-calibration.json`): f, the principal point,
//!   and the distortion inside the board's image region and at the image corners. The board
//!   corners triangulated from our poses and calibration: their reprojection error, the
//!   flatness (RMS from their plane), the spacing (the ratio of the two directions, the right
//!   angle, the spans with the board as the scale), and the scale (mm per unit of the internal
//!   frame).
//! - **C5** ([`depth_check`]): each depth map of a photo with the board, on its pixels inside the
//!   board's corner quad: the valid share and the depth error against the board plane, in mm
//!   and in pixels of disparity (how far the point moves in the map's first neighbour views);
//!   and the whole-map valid share of every map, as on `phone-28`.
//! - **C6** ([`cloud_check`]) and **C8** ([`surface_check`]): the points (vertices) on the board
//!   against its plane, their density; a sphere fitted to the points of the globe: the residual
//!   (its roundness), and the radius without the raised equator ring against the tape-measured
//!   one (`truth/sizes.json`; the scale is the board's, so its error is in the radius too).
//!
//! The board plane, its axes and the scale come from the corners triangulated in our own C3
//! product, so C5 to C8 are judged against the board as C3 placed it; the C3 values say how
//! well C3 placed it. The camera model is the one of `docs/conventions.md`, written out in
//! [`crate::analytic`]: nothing here calls the code under test.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use nalgebra::{Matrix2, Matrix3, Matrix4, Vector2, Vector3, Vector4};
use parallaxcraft_types::Pose;
use serde::Deserialize;

use crate::analytic::{Terms13, frame_pixel};
use crate::cases::{Measured, RunOutput, published};

/// The fixture.
pub const CHECKER: &str = "phone-42-checker";

/// Inner corners along a row and along a column.
pub const COLS: usize = 9;
pub const ROWS: usize = 6;

/// The side of a printed square, mm.
pub const SQUARE_MM: f64 = 25.0;

/// The truth files, relative to the fixture root.
pub const CORNERS_FILE: &str = "truth/corners.json";
pub const OPENCV_FILE: &str = "truth/opencv-calibration.json";
pub const SIZES_FILE: &str = "truth/sizes.json";

/// Points farther from the board plane than this are not on the board, mm (a square: the
/// board's own errors are far smaller, the floor and the globe's stand far larger).
const BOARD_SLAB_MM: f64 = 25.0;

/// The globe's candidate points: at least this high over the board plane (above the stand's
/// foot and the cable), mm, and at most this far from the board's centre along the plane.
const GLOBE_MIN_HEIGHT_MM: f64 = 120.0;
const GLOBE_MAX_REACH_MM: f64 = 1500.0;
/// The sphere's radius range and the inlier distance of its fit, mm.
const GLOBE_RADIUS_MM: (f64, f64) = (60.0, 400.0);
const GLOBE_INLIER_MM: f64 = 3.0;
/// The globe's raised equator ring: the half width of the band left out of the second fit, mm,
/// and the directions tried for the ring's axis.
const GLOBE_RING_HALF_MM: f64 = 5.0;
const GLOBE_RING_AXES: usize = 2000;

/// The neighbour views that a depth sample's disparity error is measured in.
const DISPARITY_NEIGHBOURS: usize = 4;

// ---------------------------------------------------------------------------------------------
// The truth files.

/// `truth/corners.json`: the 54 corners of each photo where the whole board was found, in the
/// stored grid, the centre of the first pixel at (0, 0); row-major, 9 per row, corner `(i, j)`
/// at `(25 i, 25 j)` mm on the board, the same physical corner at the same index in every photo.
#[derive(Clone, Debug, Deserialize)]
pub struct BoardCorners {
    pub board: BoardSpec,
    pub image_size: [u32; 2],
    /// By photo file stem.
    pub views: BTreeMap<String, BoardView>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BoardSpec {
    pub inner_corners: [usize; 2],
    pub square_mm: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BoardView {
    pub found: bool,
    #[serde(default)]
    pub corners: Vec<[f64; 2]>,
}

impl BoardCorners {
    /// Reads and checks the file: the board of [`COLS`] × [`ROWS`] corners of [`SQUARE_MM`],
    /// and 54 finite corners in the image for every photo where it was found.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let c: Self = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if c.board.inner_corners != [COLS, ROWS] || c.board.square_mm != SQUARE_MM {
            return Err(format!("{}: not the 9 × 6 board of 25 mm squares", path.display()));
        }
        let [w, h] = c.image_size.map(f64::from);
        for (stem, v) in c.views.iter().filter(|(_, v)| v.found) {
            let inside = |p: &[f64; 2]| p[0] >= -0.5 && p[1] >= -0.5 && p[0] < w - 0.5 && p[1] < h - 0.5;
            if v.corners.len() != COLS * ROWS || !v.corners.iter().all(inside) {
                return Err(format!("{}: {stem} has not 54 corners in the image", path.display()));
            }
        }
        Ok(c)
    }

    /// The photos with the board and their corners.
    pub fn found(&self) -> impl Iterator<Item = (&str, &[[f64; 2]])> {
        self.views.iter().filter(|(_, v)| v.found).map(|(s, v)| (s.as_str(), v.corners.as_slice()))
    }
}

/// `truth/opencv-calibration.json`: OpenCV's calibration from the board corners, in OpenCV's
/// terms (`cx`, `cy` pixel positions; its `p1`, `p2` are our `p2`, `p1`).
#[derive(Clone, Debug, Deserialize)]
pub struct OpencvCalibration {
    pub image_size: [u32; 2],
    pub views: usize,
    pub rms_px: f64,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
    pub k3: f64,
    /// The standard deviation of each term, by OpenCV's name.
    pub std: BTreeMap<String, f64>,
}

impl OpencvCalibration {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The terms in the frame model of `docs/conventions.md` (one focal length: OpenCV's run
    /// fixed the aspect ratio).
    pub fn terms(&self) -> Terms13 {
        let [w, h] = self.image_size.map(f64::from);
        let (cx, cy) = (self.cx - (w / 2.0 - 0.5), self.cy - (h / 2.0 - 0.5));
        [self.fx, cx, cy, self.k1, self.k2, self.k3, 0.0, self.p2, self.p1, 0.0, 0.0, 0.0, 0.0]
    }

    fn sigma(&self, term: &str) -> f64 {
        self.std.get(term).copied().unwrap_or(f64::NAN)
    }
}

/// `truth/sizes.json`: sizes measured on the objects of the scene (more may follow).
#[derive(Clone, Debug, Deserialize)]
pub struct Sizes {
    pub globe: Option<GlobeSize>,
}

/// The desk globe's radius from a tape around it, mm. The tape reads high more easily than low,
/// so the accepted band is not centred on the reading.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct GlobeSize {
    pub radius_mm: f64,
    pub radius_min_mm: f64,
    pub radius_max_mm: f64,
}

impl GlobeSize {
    /// The values of a fitted radius against the measured one: the error in mm and as a share,
    /// and whether it lies in the band (1 or 0).
    pub fn values(&self, fitted_mm: f64) -> [(&'static str, f64); 3] {
        let error = fitted_mm - self.radius_mm;
        let inside = (self.radius_min_mm..=self.radius_max_mm).contains(&fitted_mm);
        [
            ("globe_radius_error_mm", error),
            ("globe_radius_error_rel", error / self.radius_mm),
            ("globe_radius_in_band", f64::from(u8::from(inside))),
        ]
    }
}

/// The truth of the fixture: the corners, and OpenCV's calibration and the measured sizes when
/// their files are there.
#[derive(Clone, Debug)]
pub struct BoardTruth {
    pub corners: BoardCorners,
    pub opencv: Option<OpencvCalibration>,
    pub globe: Option<GlobeSize>,
}

impl BoardTruth {
    /// Reads the truth files of the fixture folder `root`.
    pub fn read(root: &Path) -> Result<Self, String> {
        let corners = BoardCorners::read(&root.join(CORNERS_FILE))?;
        let opencv_path = root.join(OPENCV_FILE);
        let opencv = opencv_path.exists().then(|| OpencvCalibration::read(&opencv_path)).transpose()?;
        let sizes_path = root.join(SIZES_FILE);
        let globe = if sizes_path.exists() {
            let name = sizes_path.display();
            let text = std::fs::read_to_string(&sizes_path).map_err(|e| format!("{name}: {e}"))?;
            serde_json::from_str::<Sizes>(&text).map_err(|e| format!("{name}: {e}"))?.globe
        } else {
            None
        };
        Ok(Self { corners, opencv, globe })
    }
}

// ---------------------------------------------------------------------------------------------
// Geometry.

/// A camera: its pose (scene to camera) and frame model at the stored grid.
#[derive(Clone, Copy, Debug)]
pub struct Cam {
    pub pose: Pose,
    pub terms: Terms13,
    pub width: u32,
    pub height: u32,
}

impl Cam {
    pub fn pixel(&self, x: &Vector3<f64>) -> Option<[f64; 2]> {
        frame_pixel(&self.terms, self.width, self.height, &self.pose.scene_to_camera(x))
    }
}

/// The normalised point `(x, y, 1)` in the camera frame whose frame-model pixel is `pixel`:
/// Newton's method on the model from the pinhole guess. None when it does not converge.
pub fn undistort(terms: &Terms13, width: u32, height: u32, pixel: [f64; 2]) -> Option<Vector3<f64>> {
    let (w, h) = (f64::from(width), f64::from(height));
    let f = terms[0];
    let target = Vector2::new(pixel[0], pixel[1]);
    let model = |x: &Vector2<f64>| {
        frame_pixel(terms, width, height, &Vector3::new(x.x, x.y, 1.0)).map(|p| Vector2::new(p[0], p[1]))
    };
    let mut x = Vector2::new(
        (pixel[0] - (w / 2.0 - 0.5 + terms[1])) / f,
        (pixel[1] - (h / 2.0 - 0.5 + terms[2])) / f,
    );
    for _ in 0..60 {
        let r = model(&x)? - target;
        if r.norm() < 1e-9 {
            return Some(Vector3::new(x.x, x.y, 1.0));
        }
        let step = 1e-7;
        let mut j = Matrix2::zeros();
        for k in 0..2 {
            let mut d = Vector2::zeros();
            d[k] = step;
            let col = (model(&(x + d))? - model(&(x - d))?) / (2.0 * step);
            j.set_column(k, &col);
        }
        x -= j.try_inverse()? * r;
    }
    let r = model(&x)? - target;
    (r.norm() < 1e-6).then_some(Vector3::new(x.x, x.y, 1.0))
}

/// The point nearest to the rays (centre, unit direction) in least squares; None when they are
/// near parallel.
fn nearest_to_rays(rays: &[(Vector3<f64>, Vector3<f64>)]) -> Option<Vector3<f64>> {
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    for (c, d) in rays {
        let m = Matrix3::identity() - d * d.transpose();
        a += m;
        b += m * c;
    }
    let e = nalgebra::SymmetricEigen::try_new(a, f64::EPSILON, 1000)?;
    let (lo, hi) = (e.eigenvalues.min(), e.eigenvalues.max());
    // NaN eigenvalues refuse too.
    if lo.is_nan() || hi.is_nan() || lo <= 1e-9 * hi {
        return None;
    }
    a.try_inverse().map(|inv| inv * b)
}

/// A point seen at `pixel` in each camera: the nearest point to the rays, then Gauss-Newton on
/// the reprojection error. With the residual of each view, px.
pub fn triangulate(obs: &[(Cam, [f64; 2])]) -> Option<(Vector3<f64>, Vec<f64>)> {
    if obs.len() < 2 {
        return None;
    }
    let rays: Vec<_> = obs
        .iter()
        .map(|(cam, p)| {
            let x = undistort(&cam.terms, cam.width, cam.height, *p)?;
            Some((cam.pose.centre(), cam.pose.rotation.inverse() * x.normalize()))
        })
        .collect::<Option<_>>()?;
    let mut x = nearest_to_rays(&rays)?;
    let residuals = |x: &Vector3<f64>| -> Option<Vec<f64>> {
        obs.iter()
            .flat_map(|(cam, p)| match cam.pixel(x) {
                Some(q) => [Some(q[0] - p[0]), Some(q[1] - p[1])],
                None => [None, None],
            })
            .collect()
    };
    let cost = |r: &[f64]| r.iter().map(|v| v * v).sum::<f64>();
    let mut r = residuals(&x)?;
    let scale = rays.iter().map(|(c, _)| (c - x).norm()).fold(0.0, f64::max).max(f64::MIN_POSITIVE);
    for _ in 0..20 {
        let step = 1e-7 * scale;
        let mut jtj = Matrix3::zeros();
        let mut jtr = Vector3::zeros();
        let mut cols = Vec::with_capacity(3);
        for k in 0..3 {
            let mut d = Vector3::zeros();
            d[k] = step;
            let (plus, minus) = (residuals(&(x + d))?, residuals(&(x - d))?);
            cols.push(plus.iter().zip(&minus).map(|(a, b)| (a - b) / (2.0 * step)).collect::<Vec<_>>());
        }
        for a in 0..3 {
            jtr[a] = cols[a].iter().zip(&r).map(|(j, r)| j * r).sum();
            for b in 0..3 {
                jtj[(a, b)] = cols[a].iter().zip(&cols[b]).map(|(p, q)| p * q).sum();
            }
        }
        let Some(delta) = jtj.try_inverse().map(|inv| inv * jtr) else { break };
        let next = x - delta;
        match residuals(&next) {
            Some(rn) if cost(&rn) < cost(&r) => {
                let done = cost(&r) - cost(&rn) < 1e-12 * cost(&r).max(1e-30);
                (x, r) = (next, rn);
                if done {
                    break;
                }
            }
            _ => break,
        }
    }
    Some((x, r.chunks(2).map(|c| c[0].hypot(c[1])).collect()))
}

/// A plane: a point on it and its unit normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub point: Vector3<f64>,
    pub normal: Vector3<f64>,
}

impl Plane {
    /// The signed distance of `x` along the normal.
    pub fn height(&self, x: &Vector3<f64>) -> f64 {
        self.normal.dot(&(x - self.point))
    }
}

/// The least-squares plane of at least 3 points that are not on one line.
pub fn fit_plane(points: &[Vector3<f64>]) -> Option<Plane> {
    if points.len() < 3 {
        return None;
    }
    let mean = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let cov = points.iter().map(|p| (p - mean) * (p - mean).transpose()).sum::<Matrix3<f64>>();
    let e = nalgebra::SymmetricEigen::try_new(cov, f64::EPSILON, 1000)?;
    let order = {
        let mut o = [0, 1, 2];
        o.sort_by(|a, b| e.eigenvalues[*a].total_cmp(&e.eigenvalues[*b]));
        o
    };
    let (mid, big) = (e.eigenvalues[order[1]], e.eigenvalues[order[2]]);
    if mid.is_nan() || big.is_nan() || mid <= 1e-12 * big {
        return None;
    }
    Some(Plane { point: mean, normal: e.eigenvectors.column(order[0]).normalize() })
}

/// The board as its triangulated corners place it, in the internal frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoardFit {
    /// Corner `(i, j)` ≈ `origin + i·a + j·b` (least squares over the corners).
    pub origin: Vector3<f64>,
    pub a: Vector3<f64>,
    pub b: Vector3<f64>,
    /// The corners' plane, its normal on the cameras' side.
    pub plane: Plane,
    /// mm per unit of the internal frame: the square's 25 mm over the mean of |a| and |b|.
    pub unit_mm: f64,
    /// The RMS distance of the corners from the grid fit and from the plane, and the largest
    /// distance from the plane, in units of the internal frame.
    pub grid_rms: f64,
    pub planarity_rms: f64,
    pub planarity_max: f64,
}

impl BoardFit {
    /// Fits the board to corners `(i, j, x)`; `toward` is a point on the cameras' side.
    pub fn fit(corners: &[(usize, usize, Vector3<f64>)], toward: &Vector3<f64>) -> Option<Self> {
        let points: Vec<_> = corners.iter().map(|c| c.2).collect();
        let mut plane = fit_plane(&points)?;
        if plane.height(toward) < 0.0 {
            plane.normal = -plane.normal;
        }
        let mut m = Matrix3::zeros();
        let mut rhs = Matrix3::zeros();
        for (i, j, x) in corners {
            let v = Vector3::new(1.0, *i as f64, *j as f64);
            m += v * v.transpose();
            rhs += v * x.transpose();
        }
        let sol = m.try_inverse()? * rhs;
        let row = |k: usize| Vector3::new(sol[(k, 0)], sol[(k, 1)], sol[(k, 2)]);
        let (origin, a, b) = (row(0), row(1), row(2));
        let unit_mm = SQUARE_MM / ((a.norm() + b.norm()) / 2.0);
        let n = corners.len() as f64;
        let grid =
            corners.iter().map(|(i, j, x)| (origin + a * *i as f64 + b * *j as f64 - x).norm_squared());
        let heights: Vec<f64> = points.iter().map(|p| plane.height(p).abs()).collect();
        Some(Self {
            origin,
            a,
            b,
            plane,
            unit_mm,
            grid_rms: (grid.sum::<f64>() / n).sqrt(),
            planarity_rms: (heights.iter().map(|h| h * h).sum::<f64>() / n).sqrt(),
            planarity_max: heights.iter().copied().fold(0.0, f64::max),
        })
    }

    /// The position of `x` along the board's axes, in squares: `(s, t)` with the corner
    /// `(i, j)` at `(i, j)`; the inner corners span `[0, 8] × [0, 5]`.
    pub fn board_coords(&self, x: &Vector3<f64>) -> Option<(f64, f64)> {
        let d = x - self.origin;
        let g =
            Matrix2::new(self.a.dot(&self.a), self.a.dot(&self.b), self.a.dot(&self.b), self.b.dot(&self.b));
        let st = g.try_inverse()? * Vector2::new(self.a.dot(&d), self.b.dot(&d));
        Some((st.x, st.y))
    }

    /// Whether `x` lies over the inner corners' rectangle, within [`BOARD_SLAB_MM`] of the plane.
    pub(crate) fn on_board(&self, x: &Vector3<f64>) -> bool {
        let inside = self.board_coords(x).is_some_and(|(s, t)| {
            (0.0..=(COLS - 1) as f64).contains(&s) && (0.0..=(ROWS - 1) as f64).contains(&t)
        });
        inside && self.plane.height(x).abs() * self.unit_mm <= BOARD_SLAB_MM
    }

    /// The centre of the inner corners' rectangle.
    fn centre(&self) -> Vector3<f64> {
        self.origin + self.a * ((COLS - 1) as f64 / 2.0) + self.b * ((ROWS - 1) as f64 / 2.0)
    }
}

/// A sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
    pub centre: Vector3<f64>,
    pub radius: f64,
}

impl Sphere {
    pub fn distance(&self, x: &Vector3<f64>) -> f64 {
        (x - self.centre).norm() - self.radius
    }
}

/// The algebraic least-squares sphere of at least 4 points (`|x − c|² = r²` linear in `c` and
/// `r² − |c|²`), about their mean for conditioning.
pub fn fit_sphere(points: &[Vector3<f64>]) -> Option<Sphere> {
    if points.len() < 4 {
        return None;
    }
    let mean = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let mut a = Matrix4::zeros();
    let mut b = Vector4::zeros();
    for p in points {
        let q = p - mean;
        let v = Vector4::new(2.0 * q.x, 2.0 * q.y, 2.0 * q.z, 1.0);
        a += v * v.transpose();
        b += v * q.norm_squared();
    }
    let s = a.try_inverse()? * b;
    let c = Vector3::new(s[0], s[1], s[2]);
    let r2 = s[3] + c.norm_squared();
    (r2 > 0.0 && r2.is_finite()).then(|| Sphere { centre: c + mean, radius: r2.sqrt() })
}

/// The sphere with the most points within `tol`, its radius in `radius`: random 4-point
/// samples (a fixed seed: the same result every run), then least squares on its inliers, twice.
/// With the inlier indices.
pub fn ransac_sphere(
    points: &[Vector3<f64>],
    radius: (f64, f64),
    tol: f64,
    iterations: usize,
) -> Option<(Sphere, Vec<usize>)> {
    if points.len() < 4 {
        return None;
    }
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let inliers = |s: &Sphere| -> Vec<usize> {
        (0..points.len()).filter(|k| s.distance(&points[*k]).abs() <= tol).collect()
    };
    let count = |s: &Sphere| points.iter().filter(|p| s.distance(p).abs() <= tol).count();
    let mut best: Option<(Sphere, usize)> = None;
    for _ in 0..iterations {
        let sample: Vec<_> = (0..4).map(|_| points[next(points.len())]).collect();
        let Some(s) = fit_sphere(&sample) else { continue };
        if !(radius.0..=radius.1).contains(&s.radius) {
            continue;
        }
        let n = count(&s);
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((s, n));
        }
    }
    let (mut sphere, _) = best?;
    for _ in 0..2 {
        let used: Vec<_> = inliers(&sphere).into_iter().map(|k| points[k]).collect();
        sphere = fit_sphere(&used)?;
    }
    let kept = inliers(&sphere);
    Some((sphere, kept))
}

/// The sphere of `points` without a raised ring around a great circle: of `axes` directions
/// spread over a half sphere, the band of half width `half` around the centre's plane whose
/// points stand highest over `sphere` (mean distance) is left out, and the rest is fitted again,
/// twice. A band with under 2 % of the points is not judged. With the ring's mean height.
pub fn fit_without_ring(
    points: &[Vector3<f64>],
    sphere: Sphere,
    half: f64,
    axes: usize,
) -> Option<(Sphere, f64)> {
    // The search needs no more than 10,000 points.
    let sample: Vec<_> = points.iter().step_by(points.len().div_ceil(10_000).max(1)).collect();
    // The mean height of the band around the plane with normal `axis`.
    let height_of = |axis: &Vector3<f64>| -> Option<f64> {
        let (mut sum, mut n) = (0.0, 0_usize);
        for p in &sample {
            if axis.dot(&(*p - sphere.centre)).abs() <= half {
                sum += sphere.distance(p);
                n += 1;
            }
        }
        (n * 50 >= sample.len() && n > 0).then_some(sum / n as f64)
    };
    let mut best: Option<(Vector3<f64>, f64)> = None;
    let take = |best: &mut Option<(Vector3<f64>, f64)>, axis: Vector3<f64>| {
        if let Some(h) = height_of(&axis)
            && best.is_none_or(|(_, top)| h > top)
        {
            *best = Some((axis, h));
        }
    };
    for k in 0..axes {
        let z = (k as f64 + 0.5) / axes as f64;
        let turn = k as f64 * 2.399_963_229_728_653;
        let s = (1.0 - z * z).sqrt();
        take(&mut best, Vector3::new(s * turn.cos(), s * turn.sin(), z));
    }
    // The spread directions are about 3 degrees apart, a band's width at the globe's size: refine.
    for step in [0.02, 0.01, 0.005, 0.0025, 0.00125] {
        for _ in 0..4 {
            let (axis, _) = best?;
            let u = axis.cross(&Vector3::x()).try_normalize(0.1).unwrap_or_else(|| axis.cross(&Vector3::y()));
            let w = axis.cross(&u);
            for d in [u, -u, w, -w] {
                take(&mut best, (axis + d * step).normalize());
            }
        }
    }
    let (axis, height) = best?;
    let mut fitted = sphere;
    for _ in 0..2 {
        let rest: Vec<_> =
            points.iter().filter(|p| axis.dot(&(*p - fitted.centre)).abs() > half).copied().collect();
        fitted = fit_sphere(&rest)?;
    }
    Some((fitted, height))
}

/// The value at share `q` of the sorted values (nearest rank); NaN when empty.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// The distortion of a frame model at `pixel`: the pixel less the pinhole pixel of its
/// undistorted point.
fn distortion_at(terms: &Terms13, width: u32, height: u32, pixel: [f64; 2]) -> Option<Vector2<f64>> {
    let x = undistort(terms, width, height, pixel)?;
    let (w, h) = (f64::from(width), f64::from(height));
    let pinhole =
        Vector2::new(w / 2.0 - 0.5 + terms[1] + terms[0] * x.x, h / 2.0 - 0.5 + terms[2] + terms[0] * x.y);
    Some(Vector2::new(pixel[0], pixel[1]) - pinhole)
}

// ---------------------------------------------------------------------------------------------
// The board in a run.

/// The board as a run's C3 product places it.
#[derive(Clone, Debug)]
pub struct RunBoard {
    pub fit: BoardFit,
    /// The cameras of the photos with the board, by image id, with their stems.
    pub cameras: BTreeMap<u64, (String, Cam)>,
    /// The calibration of their sensor (the first one's).
    pub terms: Terms13,
    /// Reprojection residuals of the triangulated corners, px; and by photo stem.
    pub residuals: Vec<f64>,
    pub view_residuals: BTreeMap<String, Vec<f64>>,
    /// The photos with the board, and how many of them C3 oriented in its largest component.
    pub photos: usize,
}

fn stem(label: &str) -> &str {
    Path::new(label).file_stem().and_then(|s| s.to_str()).unwrap_or(label)
}

/// Triangulates the board's corners from the largest component of the run's C3 product.
pub fn run_board(run: &RunOutput, truth: &BoardTruth) -> Result<RunBoard, Measured> {
    let o = crate::cases::oriented(run)?;
    let component = o.largest().ok_or_else(|| Measured::Failed("no oriented component".into()))?;
    let mut cameras = BTreeMap::new();
    let mut corners_of = Vec::new();
    for (label_stem, corners) in truth.corners.found() {
        let camera =
            component.cameras.iter().find(|k| o.labels.get(&k.image).is_some_and(|l| stem(l) == label_stem));
        let Some(k) = camera else { continue };
        let Some(cal) = component.calibrations.iter().find(|s| s.sensor == k.sensor) else { continue };
        let cam =
            Cam { pose: k.pose, terms: k.terms(&cal.terms).to_array(), width: k.width, height: k.height };
        cameras.insert(k.image.0, (label_stem.to_string(), cam));
        corners_of.push((label_stem, cam, corners));
    }
    if corners_of.len() < 2 {
        return Err(Measured::Failed(format!(
            "{} photos with the board oriented: fewer than 2",
            corners_of.len()
        )));
    }
    let mut triangulated = Vec::new();
    let mut residuals = Vec::new();
    let mut view_residuals: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for j in 0..ROWS {
        for i in 0..COLS {
            let obs: Vec<_> = corners_of.iter().map(|(_, cam, c)| (*cam, c[j * COLS + i])).collect();
            if let Some((x, r)) = triangulate(&obs) {
                triangulated.push((i, j, x));
                for ((stem, _, _), e) in corners_of.iter().zip(&r) {
                    view_residuals.entry(stem.to_string()).or_default().push(*e);
                }
                residuals.extend(r);
            }
        }
    }
    if triangulated.len() < COLS * ROWS {
        return Err(Measured::Failed(format!("{} of 54 board corners triangulated", triangulated.len())));
    }
    let toward = corners_of.iter().map(|(_, cam, _)| cam.pose.centre()).sum::<Vector3<f64>>()
        / corners_of.len() as f64;
    let fit = BoardFit::fit(&triangulated, &toward)
        .ok_or_else(|| Measured::Failed("the board corners do not fit a grid".into()))?;
    let terms = corners_of[0].1.terms;
    Ok(RunBoard { fit, cameras, terms, residuals, view_residuals, photos: truth.corners.found().count() })
}

/// C3 against the board (see the module text).
pub fn orientation_check(run: &RunOutput, truth: &BoardTruth) -> Measured {
    let b = match run_board(run, truth) {
        Ok(b) => b,
        Err(m) => return m,
    };
    let f = &b.fit;
    let mut v = BTreeMap::new();
    let mut put = |k: &str, x: f64| {
        if x.is_finite() {
            v.insert(k.to_string(), x);
        }
    };
    put("board_photos", b.photos as f64);
    put("board_photos_oriented", b.cameras.len() as f64);
    put("corner_reprojection_rms_px", rms(&b.residuals));
    put("corner_reprojection_max_px", b.residuals.iter().copied().fold(0.0, f64::max));
    put("unit_mm", f.unit_mm);
    put("planarity_rms_mm", f.planarity_rms * f.unit_mm);
    put("planarity_max_mm", f.planarity_max * f.unit_mm);
    put("grid_rms_mm", f.grid_rms * f.unit_mm);
    put("spacing_ratio", f.a.norm() / f.b.norm());
    put("right_angle_error_deg", 90.0 - f.a.angle(&f.b).to_degrees());
    put("row_span_error_mm", (COLS - 1) as f64 * f.a.norm() * f.unit_mm - (COLS - 1) as f64 * SQUARE_MM);
    put("column_span_error_mm", (ROWS - 1) as f64 * f.b.norm() * f.unit_mm - (ROWS - 1) as f64 * SQUARE_MM);
    let (w, h) = b.cameras.values().next().map_or((0, 0), |(_, c)| (c.width, c.height));
    put("f_px", b.terms[0]);
    if let Some(cv) = &truth.opencv {
        let ocv = cv.terms();
        put("opencv_rms_px", cv.rms_px);
        put("opencv_views", cv.views as f64);
        put("f_opencv_px", ocv[0]);
        put("f_rel_diff", b.terms[0] / ocv[0] - 1.0);
        put("f_opencv_sigma_rel", cv.sigma("fx").max(cv.sigma("fy")) / ocv[0]);
        put("principal_point_diff_px", (b.terms[1] - ocv[1]).hypot(b.terms[2] - ocv[2]));
        put("principal_point_opencv_sigma_px", cv.sigma("cx").hypot(cv.sigma("cy")));
        if cv.image_size == [w, h] {
            // The two models' mapping of one ray: the pixel OpenCV's model gives for the ray
            // that ours gives for `p`, less `p`. It holds the differences of f, the principal
            // point and the distortion together (they trade off against each other).
            let diff = |p: [f64; 2]| -> Option<f64> {
                let ray = undistort(&b.terms, w, h, p)?;
                let q = frame_pixel(&ocv, w, h, &ray)?;
                Some((q[0] - p[0]).hypot(q[1] - p[1]))
            };
            let board: Vec<f64> =
                truth.corners.found().flat_map(|(_, c)| c.iter().filter_map(|p| diff(*p))).collect();
            put("model_diff_board_rms_px", rms(&board));
            put("model_diff_board_max_px", board.iter().copied().fold(0.0, f64::max));
            let (wf, hf) = (f64::from(w) - 1.0, f64::from(h) - 1.0);
            let image_corners = [[0.0, 0.0], [wf, 0.0], [0.0, hf], [wf, hf]];
            let corners: Vec<f64> = image_corners.into_iter().filter_map(diff).collect();
            if corners.len() == 4 {
                put("model_diff_image_corner_max_px", corners.iter().copied().fold(0.0, f64::max));
            }
            let largest = |t: &Terms13| {
                image_corners
                    .into_iter()
                    .filter_map(|p| distortion_at(t, w, h, p).map(|d| d.norm()))
                    .fold(0.0, f64::max)
            };
            put("distortion_image_corner_px", largest(&b.terms));
            put("distortion_image_corner_opencv_px", largest(&ocv));
            // The camera-model measure of plans/fv/evaluation.md §8.4 with OpenCV's calibration
            // in the place of the truth (a comparison, never truth): the total projection error
            // of fixed rays every 32 px, the distortion field, f and principal point.
            let lens = |terms: Terms13| crate::analytic::Lens {
                model: crate::analytic::Model::Frame,
                terms,
                width: w,
                height: h,
            };
            let pair =
                crate::camera_model::SensorPair { truth: lens(ocv), estimated: lens(b.terms), usable: None };
            let rules = crate::camera_model::Rules {
                grid_px: 32.0,
                regions: &[],
                other_family_radius_px: None,
                f_observable: true,
                principal_point_observable: true,
            };
            if let Ok(m) = crate::camera_model::measure(&[pair], &rules) {
                for (k, x) in m {
                    put(&format!("opencv_camera_model.{k}"), x);
                }
            }
        }
    }
    // Per photo: the reprojection RMS of the triangulated corners.
    for (stem, r) in &b.view_residuals {
        put(&format!("view.{stem}.reprojection_rms_px"), rms(r));
    }
    Measured::Values(v)
}

/// C5 against the board plane (see the module text). Error sizes are of the absolute error;
/// `bias_mm` is the signed median (positive: behind the board, seen from the camera).
pub fn depth_check(run: &RunOutput, truth: &BoardTruth) -> Measured {
    use parallaxcraft_artifact::depth::{DepthMap, DepthView};
    use parallaxcraft_pipeline::stages::c05_depth::read_product;
    use parallaxcraft_project::{OpenMode, Project};
    use parallaxcraft_store::{ArtifactStore, READ_BUDGET};

    let b = match run_board(run, truth) {
        Ok(b) => b,
        Err(m) => return m,
    };
    let read = || -> Result<BTreeMap<String, f64>, Measured> {
        let fail = |e: String| Measured::Failed(e);
        let header = published(run, "c05")?;
        let project =
            Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| fail(e.to_string()))?;
        let store = project.store();
        let p = read_product(store, &header).map_err(|e| fail(format!("the depth product: {e}")))?;
        let decode = |hash: &parallaxcraft_types::ContentHash| -> Result<DepthMap, Measured> {
            let bytes = store.get(hash, &READ_BUDGET).map_err(|e| fail(e.to_string()))?;
            DepthMap::decode(hash, &bytes).map_err(|e| fail(e.to_string()))
        };
        // Pass 1: every map's view at its first level, and the whole-map valid share.
        let mut views: BTreeMap<u64, DepthView> = BTreeMap::new();
        let (mut valid_all, mut mask_all) = (0u64, 0u64);
        for (image, hash) in &p.maps {
            let m = decode(hash)?;
            let level = m.levels.first().ok_or_else(|| fail(format!("map {image}: no level")))?;
            valid_all += level.valid.iter().filter(|v| **v).count() as u64;
            mask_all += m.view_mask.iter().filter(|v| **v).count() as u64;
            let view = if m.header.view.width == level.width {
                m.header.view
            } else {
                let s = (f64::from(m.header.view.width) / f64::from(level.width)).log2().round() as u32;
                m.header.view.at_level(s, level.width, level.height)
            };
            views.insert(image.0, view);
        }
        let mut v = BTreeMap::new();
        v.insert("maps".to_string(), p.maps.len() as f64);
        v.insert("valid_share".to_string(), valid_all as f64 / mask_all.max(1) as f64);
        // Pass 2: the maps of the photos with the board.
        let u = b.fit.unit_mm;
        let (n, p0) = (b.fit.plane.normal, b.fit.plane.point);
        let (mut quad_all, mut valid_board) = (0u64, 0u64);
        let (mut err_mm, mut signed_mm, mut err_px) = (Vec::new(), Vec::new(), Vec::new());
        let mut normal_deg = Vec::new();
        let mut weakest = f64::INFINITY;
        let mut maps = 0;
        for (image, hash) in &p.maps {
            let Some((label, cam)) = b.cameras.get(&image.0) else { continue };
            let Some(corners) = truth.corners.views.get(label).map(|v| &v.corners) else { continue };
            let view = views[&image.0];
            // The view frame is the camera's: its centre must be the C3 camera's.
            if (view.centre() - cam.pose.centre()).norm() > 1e-6 * (cam.pose.centre() - p0).norm() {
                return Err(fail(format!("map {label}: not in the frame of the C3 product")));
            }
            let m = decode(hash)?;
            let level = &m.levels[0];
            let from_physical = {
                let q = m.header.view.from_physical;
                nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]))
            };
            let quad: Vec<(f64, f64)> = [0, COLS - 1, COLS * ROWS - 1, COLS * (ROWS - 1)]
                .iter()
                .map(|k| {
                    let x = undistort(&cam.terms, cam.width, cam.height, corners[*k])?;
                    view.project(&(from_physical * x))
                })
                .collect::<Option<_>>()
                .ok_or_else(|| fail(format!("map {label}: a board corner does not map into the view")))?;
            let inside = |x: f64, y: f64| {
                let s: Vec<f64> = (0..4)
                    .map(|k| {
                        let (a, c) = (quad[k], quad[(k + 1) % 4]);
                        (c.0 - a.0) * (y - a.1) - (c.1 - a.1) * (x - a.0)
                    })
                    .collect();
                s.iter().all(|v| *v >= 0.0) || s.iter().all(|v| *v <= 0.0)
            };
            let lo =
                |k: usize| quad.iter().map(|q| if k == 0 { q.0 } else { q.1 }).fold(f64::INFINITY, f64::min);
            let hi = |k: usize| {
                quad.iter().map(|q| if k == 0 { q.0 } else { q.1 }).fold(f64::NEG_INFINITY, f64::max)
            };
            let (x0, x1) =
                (lo(0).floor().max(0.0) as u32, (hi(0).ceil() as u32).min(level.width.saturating_sub(1)));
            let (y0, y1) =
                (lo(1).floor().max(0.0) as u32, (hi(1).ceil() as u32).min(level.height.saturating_sub(1)));
            let neighbours: Vec<DepthView> = m
                .header
                .neighbours
                .iter()
                .filter_map(|nb| views.get(&nb.image.0).copied())
                .take(DISPARITY_NEIGHBOURS)
                .collect();
            let rot_t = view.pose.rotation.inverse();
            let centre = view.centre();
            let (mut quad_n, mut valid_n, mut map_err, mut map_signed) = (0u64, 0u64, Vec::new(), Vec::new());
            let (mut map_normal, mut map_pixel, mut map_incidence) = (Vec::new(), Vec::new(), Vec::new());
            let (mut map_px, mut map_angle) = (Vec::new(), Vec::new());
            let focal = (view.fx * view.fy).sqrt();
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (xf, yf) = (f64::from(x), f64::from(y));
                    if !inside(xf, yf) {
                        continue;
                    }
                    quad_n += 1;
                    let k = (y * level.width + x) as usize;
                    if !level.valid[k] {
                        continue;
                    }
                    valid_n += 1;
                    let z = f64::from(level.depth[k]);
                    let dir = rot_t * view.ray(xf, yf);
                    let z_true = n.dot(&(p0 - centre)) / n.dot(&dir);
                    let e = (z - z_true) * u;
                    signed_mm.push(e);
                    err_mm.push(e.abs());
                    map_err.push(e.abs());
                    map_signed.push(e);
                    // The stored normal against the board's, degrees (either facing).
                    let nm = Vector3::from(parallaxcraft_artifact::depth::decode_normal(level.normal[k]));
                    let deg = (rot_t * nm).dot(&n).abs().min(1.0).acos().to_degrees();
                    map_normal.push(deg);
                    normal_deg.push(deg);
                    // The map's pixel on the board (mm) and its ray's angle to the board normal, against
                    // its error: whether a nearer or a less grazing map measures the board better.
                    map_pixel.push(z_true / focal * u);
                    map_incidence.push((n.dot(&dir).abs() / dir.norm()).min(1.0).acos().to_degrees());
                    let (got, want) = (centre + dir * z, centre + dir * z_true);
                    let shifts: Vec<f64> = neighbours
                        .iter()
                        .filter_map(|nv| {
                            let a = nv.project(&nv.pose.scene_to_camera(&got))?;
                            let c = nv.project(&nv.pose.scene_to_camera(&want))?;
                            Some((a.0 - c.0).hypot(a.1 - c.1))
                        })
                        .collect();
                    if !shifts.is_empty() {
                        let px = quantile(&sorted(shifts), 0.5);
                        err_px.push(px);
                        map_px.push(px);
                    }
                    // The triangulation angle at the board point to the map's neighbours (median).
                    let angles: Vec<f64> = neighbours
                        .iter()
                        .map(|nv| (centre - want).angle(&(nv.centre() - want)).to_degrees())
                        .collect();
                    if !angles.is_empty() {
                        map_angle.push(quantile(&sorted(angles), 0.5));
                    }
                }
            }
            maps += 1;
            quad_all += quad_n;
            valid_board += valid_n;
            let share = valid_n as f64 / quad_n.max(1) as f64;
            weakest = weakest.min(share);
            let map_err = sorted(map_err);
            v.insert(format!("map.{label}.board_valid_share"), share);
            if !map_err.is_empty() {
                v.insert(format!("map.{label}.error_mm_p50"), quantile(&map_err, 0.5));
                v.insert(format!("map.{label}.error_mm_p90"), quantile(&map_err, 0.9));
                // The map's own offset from the board: the signed median, which fusion cannot
                // average away between maps.
                v.insert(format!("map.{label}.bias_mm"), quantile(&sorted(map_signed), 0.5));
                v.insert(format!("map.{label}.normal_deg_p50"), quantile(&sorted(map_normal), 0.5));
                v.insert(format!("map.{label}.pixel_mm_p50"), quantile(&sorted(map_pixel), 0.5));
                v.insert(format!("map.{label}.incidence_deg_p50"), quantile(&sorted(map_incidence), 0.5));
                if !map_px.is_empty() {
                    let px = sorted(map_px);
                    v.insert(format!("map.{label}.error_px_p50"), quantile(&px, 0.5));
                    v.insert(format!("map.{label}.error_px_p90"), quantile(&px, 0.9));
                }
                if !map_angle.is_empty() {
                    v.insert(format!("map.{label}.angle_deg_p50"), quantile(&sorted(map_angle), 0.5));
                }
            }
        }
        let (err_mm, signed_mm, err_px) = (sorted(err_mm), sorted(signed_mm), sorted(err_px));
        v.insert("board_maps".into(), f64::from(maps));
        v.insert("board_pixels".into(), quad_all as f64);
        v.insert("board_valid_share".into(), valid_board as f64 / quad_all.max(1) as f64);
        if maps > 0 {
            v.insert("board_valid_share_min".into(), weakest);
        }
        if !err_mm.is_empty() {
            for (k, q) in [("p50", 0.5), ("p90", 0.9), ("p99", 0.99)] {
                v.insert(format!("error_mm_{k}"), quantile(&err_mm, q));
                v.insert(format!("error_px_{k}"), quantile(&err_px, q));
            }
            v.insert("bias_mm".into(), quantile(&signed_mm, 0.5));
            // The tails by side: p01 too near (negative), p99 too deep (positive).
            v.insert("signed_mm_p01".into(), quantile(&signed_mm, 0.01));
            v.insert("signed_mm_p99".into(), quantile(&signed_mm, 0.99));
            let normal_deg = sorted(normal_deg);
            v.insert("normal_deg_p50".into(), quantile(&normal_deg, 0.5));
            v.insert("normal_deg_p90".into(), quantile(&normal_deg, 0.9));
        }
        Ok(v.into_iter().filter(|(_, x)| x.is_finite()).collect())
    };
    match read() {
        Ok(v) => Measured::Values(v),
        Err(m) => m,
    }
}

/// The values of points (cloud points or surface vertices) against the board and the globe.
pub fn points_values(points: &[Vector3<f64>], fit: &BoardFit) -> BTreeMap<String, f64> {
    points_and_globe(points, fit).0
}

/// [`points_values`] and the globe's fitted sphere (in scene units), when one was found.
fn points_and_globe(points: &[Vector3<f64>], fit: &BoardFit) -> (BTreeMap<String, f64>, Option<Sphere>) {
    let u = fit.unit_mm;
    let mut v = BTreeMap::new();
    let mut found = None;
    v.insert("points".to_string(), points.len() as f64);
    let heights: Vec<f64> =
        points.iter().filter(|p| fit.on_board(p)).map(|p| fit.plane.height(p) * u).collect();
    v.insert("board_points".into(), heights.len() as f64);
    let area_cm2 = ((COLS - 1) as f64 * SQUARE_MM) * ((ROWS - 1) as f64 * SQUARE_MM) / 100.0;
    v.insert("board_points_per_cm2".into(), heights.len() as f64 / area_cm2);
    if !heights.is_empty() {
        v.insert("board_rms_mm".into(), rms(&heights));
        v.insert("board_bias_mm".into(), heights.iter().sum::<f64>() / heights.len() as f64);
        v.insert("board_p95_mm".into(), quantile(&sorted(heights.iter().map(|h| h.abs()).collect()), 0.95));
    }
    let centre = fit.centre();
    let candidates: Vec<Vector3<f64>> = points
        .iter()
        .filter(|p| {
            let d = *p - centre;
            let along = d - fit.plane.normal * fit.plane.normal.dot(&d);
            fit.plane.height(p) * u >= GLOBE_MIN_HEIGHT_MM && along.norm() * u <= GLOBE_MAX_REACH_MM
        })
        .copied()
        .collect();
    // At most 50,000 candidates, evenly by index: the fit needs no more.
    let stride = candidates.len().div_ceil(50_000).max(1);
    let sample: Vec<_> = candidates.iter().step_by(stride).copied().collect();
    let radius = (GLOBE_RADIUS_MM.0 / u, GLOBE_RADIUS_MM.1 / u);
    if let Some((sphere, inliers)) = ransac_sphere(&sample, radius, GLOBE_INLIER_MM / u, 1000) {
        let d: Vec<f64> = inliers.iter().map(|k| sphere.distance(&sample[*k]) * u).collect();
        v.insert("globe_points".into(), (d.len() * stride) as f64);
        found = Some(sphere);
        v.insert("globe_inlier_share".into(), d.len() as f64 / sample.len() as f64);
        v.insert("globe_radius_mm".into(), sphere.radius * u);
        v.insert("globe_rms_mm".into(), rms(&d));
        v.insert("globe_p95_mm".into(), quantile(&sorted(d.iter().map(|x| x.abs()).collect()), 0.95));
        let used: Vec<_> = inliers.iter().map(|k| sample[*k]).collect();
        if let Some((s, height)) = fit_without_ring(&used, sphere, GLOBE_RING_HALF_MM / u, GLOBE_RING_AXES) {
            v.insert("globe_radius_noring_mm".into(), s.radius * u);
            v.insert("globe_ring_height_mm".into(), height * u);
        }
    }
    (v, found)
}

/// Adds the globe's radius against its measured size, judged on the fit without the ring.
fn judge_globe(v: &mut BTreeMap<String, f64>, truth: &BoardTruth) {
    let (Some(globe), Some(fitted)) = (truth.globe, v.get("globe_radius_noring_mm").copied()) else {
        return;
    };
    v.extend(globe.values(fitted).map(|(k, x)| (k.to_string(), x)));
}

/// The supports at which [`support_values`] measures the board again: 2 (seen twice) and the
/// pipeline file's saved threshold of C7 (`examples/stub-run.toml`, 4), which the mesh and the
/// point export read.
const BOARD_SUPPORTS: [u8; 2] = [2, 4];

/// The board values of the points with at least each support of [`BOARD_SUPPORTS`]
/// (`support<k>.board_points`, `.board_rms_mm`, `.board_p95_mm`) and the share of the board's
/// points that one image alone supports: where the cloud's board error sits.
pub fn support_values(points: &[Vector3<f64>], support: &[u8], fit: &BoardFit) -> BTreeMap<String, f64> {
    let u = fit.unit_mm;
    let board: Vec<(f64, u8)> = points
        .iter()
        .zip(support)
        .filter(|(p, _)| fit.on_board(p))
        .map(|(p, s)| (fit.plane.height(p) * u, *s))
        .collect();
    let mut v = BTreeMap::new();
    if board.is_empty() {
        return v;
    }
    let share =
        |f: &dyn Fn(&(f64, u8)) -> bool| board.iter().filter(|x| f(x)).count() as f64 / board.len() as f64;
    v.insert("board_support1_share".into(), share(&|(_, s)| *s == 1));
    v.insert("board_over_2mm_share".into(), share(&|(h, _)| h.abs() > 2.0));
    for k in BOARD_SUPPORTS {
        let h: Vec<f64> = board.iter().filter(|(_, s)| *s >= k).map(|(h, _)| *h).collect();
        v.insert(format!("support{k}.board_points"), h.len() as f64);
        if !h.is_empty() {
            v.insert(format!("support{k}.board_rms_mm"), rms(&h));
            v.insert(
                format!("support{k}.board_p95_mm"),
                quantile(&sorted(h.iter().map(|x| x.abs()).collect()), 0.95),
            );
        }
    }
    v
}

/// C6 against the board and the globe.
pub fn cloud_check(run: &RunOutput, truth: &BoardTruth) -> Measured {
    use parallaxcraft_pipeline::stages::c06_dense_cloud::{read_block, read_dense_cloud};
    use parallaxcraft_project::{OpenMode, Project};

    let b = match run_board(run, truth) {
        Ok(b) => b,
        Err(m) => return m,
    };
    let read = || -> Result<(Vec<Vector3<f64>>, Vec<u8>), Measured> {
        let fail = |e: String| Measured::Failed(e);
        let header = published(run, "c06")?;
        let project =
            Project::open(&run.project, OpenMode::ReadOnly, "eval").map_err(|e| fail(e.to_string()))?;
        let c =
            read_dense_cloud(project.store(), &header).map_err(|e| fail(format!("the dense cloud: {e}")))?;
        let (mut points, mut support) = (Vec::new(), Vec::new());
        for block in &c.refs.blocks {
            let block =
                read_block(project.store(), block).map_err(|e| fail(format!("block {block}: {e}")))?;
            points.extend(block.position.iter().map(|p| Vector3::from(*p)));
            support.extend_from_slice(&block.support);
        }
        Ok((points, support))
    };
    match read() {
        Ok((points, support)) => {
            let mut v = points_values(&points, &b.fit);
            v.extend(support_values(&points, &support, &b.fit));
            judge_globe(&mut v, truth);
            Measured::Values(v)
        }
        Err(m) => m,
    }
}

/// The sample spacing of [`area_values`] on a face, mm.
const AREA_STEP_MM: f64 = 1.0;

/// The board by area, on the faces of a surface: each face is cut into n² equal triangles
/// (n from its longest edge and [`AREA_STEP_MM`]), and each sub-triangle's centre stands for
/// its area. `board_area_share` is the share of the board's rectangle that faces over it cover
/// (0 without one), `board_area_rms_mm` and `board_area_bias_mm` the area-weighted height. A flat
/// board can be covered by a few large faces with no vertex over it, so vertices alone do not
/// tell whether the surface reaches it.
pub fn area_values(positions: &[[f64; 3]], faces: &[[u32; 3]], fit: &BoardFit) -> BTreeMap<String, f64> {
    let u = fit.unit_mm;
    let (mut area, mut sum, mut sum_sq) = (0.0, 0.0, 0.0);
    for f in faces {
        let at = |k: u32| positions.get(k as usize).map(|p| Vector3::from(*p));
        let (Some(a), Some(b), Some(c)) = (at(f[0]), at(f[1]), at(f[2])) else { continue };
        let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm()) * u;
        let n = (longest / AREA_STEP_MM).ceil().clamp(1.0, 1024.0) as usize;
        let piece = (b - a).cross(&(c - a)).norm() * 0.5 * u * u / (n * n) as f64;
        let (e1, e2) = ((b - a) / n as f64, (c - a) / n as f64);
        // Sub-triangles: the upright ones at (i, j) with i + j < n, the inverted ones at i + j < n - 1.
        for i in 0..n {
            for j in 0..n - i {
                let base = a + e1 * i as f64 + e2 * j as f64;
                let mut centres = vec![base + (e1 + e2) / 3.0];
                if i + j + 1 < n {
                    centres.push(base + (e1 + e2) * (2.0 / 3.0));
                }
                for x in centres.iter().filter(|x| fit.on_board(x)) {
                    let h = fit.plane.height(x) * u;
                    area += piece;
                    sum += piece * h;
                    sum_sq += piece * h * h;
                }
            }
        }
    }
    let board_mm2 = ((COLS - 1) as f64 * SQUARE_MM) * ((ROWS - 1) as f64 * SQUARE_MM);
    let mut v = BTreeMap::new();
    v.insert("board_area_share".to_string(), area / board_mm2);
    if area > 0.0 {
        v.insert("board_area_rms_mm".into(), (sum_sq / area).sqrt());
        v.insert("board_area_bias_mm".into(), sum / area);
    }
    v
}

/// The globe by area: the sub-triangle centres of the faces ([`area_values`]'s sampling) that lie
/// in the globe's candidate region and within [`GLOBE_INLIER_MM`] of `sphere` (the sphere fitted
/// to the vertices). `globe_area_rms_mm` is their area-weighted distance from the sphere and
/// `globe_area_radius_mm` the sphere's radius plus their area-weighted mean distance: the radius
/// the surface has by area, which fewer vertices on a smooth part do not move.
pub fn globe_area_values(
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    fit: &BoardFit,
    sphere: &Sphere,
) -> BTreeMap<String, f64> {
    let u = fit.unit_mm;
    let centre = fit.centre();
    let (mut area, mut sum, mut sum_sq) = (0.0, 0.0, 0.0);
    for f in faces {
        let at = |k: u32| positions.get(k as usize).map(|p| Vector3::from(*p));
        let (Some(a), Some(b), Some(c)) = (at(f[0]), at(f[1]), at(f[2])) else { continue };
        let longest = (b - a).norm().max((c - b).norm()).max((a - c).norm()) * u;
        let n = (longest / AREA_STEP_MM).ceil().clamp(1.0, 1024.0) as usize;
        let piece = (b - a).cross(&(c - a)).norm() * 0.5 * u * u / (n * n) as f64;
        let (e1, e2) = ((b - a) / n as f64, (c - a) / n as f64);
        for i in 0..n {
            for j in 0..n - i {
                let base = a + e1 * i as f64 + e2 * j as f64;
                let mut centres = vec![base + (e1 + e2) / 3.0];
                if i + j + 1 < n {
                    centres.push(base + (e1 + e2) * (2.0 / 3.0));
                }
                for x in &centres {
                    let d = *x - centre;
                    let along = d - fit.plane.normal * fit.plane.normal.dot(&d);
                    if fit.plane.height(x) * u < GLOBE_MIN_HEIGHT_MM || along.norm() * u > GLOBE_MAX_REACH_MM
                    {
                        continue;
                    }
                    let dist = sphere.distance(x) * u;
                    if dist.abs() > GLOBE_INLIER_MM {
                        continue;
                    }
                    area += piece;
                    sum += piece * dist;
                    sum_sq += piece * dist * dist;
                }
            }
        }
    }
    let mut v = BTreeMap::new();
    if area > 0.0 {
        v.insert("globe_area_mm2".to_string(), area);
        v.insert("globe_area_rms_mm".into(), (sum_sq / area).sqrt());
        v.insert("globe_area_radius_mm".into(), sphere.radius * u + sum / area);
    }
    v
}

/// C8 against the board and the globe: the vertices as points, and the board and the globe by
/// area ([`area_values`], [`globe_area_values`]).
pub fn surface_check(run: &RunOutput, truth: &BoardTruth) -> Measured {
    let b = match run_board(run, truth) {
        Ok(b) => b,
        Err(m) => return m,
    };
    match crate::cases::published_surface(run) {
        Ok(p) => {
            let points: Vec<_> = p.surface.positions.iter().map(|x| Vector3::from(*x)).collect();
            let (mut v, sphere) = points_and_globe(&points, &b.fit);
            v.extend(area_values(&p.surface.positions, &p.surface.faces, &b.fit));
            if let Some(s) = sphere {
                v.extend(globe_area_values(&p.surface.positions, &p.surface.faces, &b.fit, &s));
            }
            judge_globe(&mut v, truth);
            Measured::Values(v)
        }
        Err(m) => m,
    }
}

/// A check of the board truth on a run.
pub type BoardCheckFn = fn(&RunOutput, &BoardTruth) -> Measured;

/// The checks, by id, with their stage.
pub const BOARD_CHECKS: &[(&str, &str, BoardCheckFn)] = &[
    ("board_orientation", "c03", orientation_check),
    ("board_depth", "c05", depth_check),
    ("board_cloud", "c06", cloud_check),
    ("board_surface", "c08", surface_check),
];

/// Every check of [`BOARD_CHECKS`] on a run of the fixture in `repo`, by id.
pub fn run_checks(repo: &Path, run: &RunOutput) -> Result<BTreeMap<String, Measured>, String> {
    let manifest = crate::manifest::load_named(repo, CHECKER).map_err(|e| e.to_string())?;
    let truth = BoardTruth::read(&repo.join(&manifest.root))?;
    Ok(BOARD_CHECKS.iter().map(|(id, _, f)| (id.to_string(), f(run, &truth))).collect())
}

/// The photos folder of the fixture, after its checksums are checked.
pub fn photos(repo: &Path) -> Result<PathBuf, String> {
    let manifest = crate::manifest::load_named(repo, CHECKER).map_err(|e| e.to_string())?;
    let fixture = crate::fixture::Fixture::open(&manifest, repo).map_err(|e| e.to_string())?;
    Ok(fixture.pipeline_input().photos)
}

/// The tier 1 run (bead pxc-5vuf): the fixture's photos through the current graph
/// ([`crate::nightly::run_graph`]: the CLI, `--gpu auto`) into `work`, then [`run_checks`]. The
/// run is kept as `work/run.json`; with `reuse`, a kept run is checked again without running.
pub fn run_tier1(
    repo: &Path,
    work: &Path,
    reuse: bool,
) -> Result<(RunOutput, BTreeMap<String, Measured>), String> {
    let kept = work.join("run.json");
    let run = if reuse && kept.is_file() {
        let text = std::fs::read_to_string(&kept).map_err(|e| format!("{}: {e}", kept.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", kept.display()))?;
        RunOutput {
            project: PathBuf::from(v["project"].as_str().ok_or("run.json: no project")?),
            result: serde_json::from_value(v["result"].clone()).map_err(|e| format!("run.json: {e}"))?,
            seconds: v["seconds"].as_f64().unwrap_or(0.0),
        }
    } else {
        let run = crate::nightly::run_graph(repo, &photos(repo)?, work)?;
        let v = serde_json::json!({ "project": run.project, "seconds": run.seconds, "result": run.result });
        std::fs::write(&kept, v.to_string()).map_err(|e| format!("{}: {e}", kept.display()))?;
        run
    };
    let checks = run_checks(repo, &run)?;
    Ok((run, checks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;

    fn terms() -> Terms13 {
        [1000.0, 12.0, -7.0, 0.08, -0.05, 0.01, 0.0, 0.0005, -0.0003, 0.0, 0.0, 0.0, 0.0]
    }

    /// The board corners seen by cameras around it: triangulated back to the corners within
    /// rounding, so the grid fit gives the board's 25 mm, a flat board, and right angles; the
    /// undistortion inverts the frame model.
    #[test]
    fn board_from_projected_corners() {
        let (w, h) = (1200, 900);
        // A board in an arbitrary frame: 0.01 units per mm, tilted.
        let rot = UnitQuaternion::from_euler_angles(0.3, -0.2, 0.7);
        let origin = Vector3::new(0.4, -0.1, 2.0);
        let corner = |i: usize, j: usize| origin + rot * Vector3::new(0.25 * i as f64, 0.25 * j as f64, 0.0);
        let normal = rot * Vector3::z();
        let centre = corner(4, 2) + rot * Vector3::new(0.125, 0.125, 0.0);
        let cams: Vec<Cam> = (0..5)
            .map(|k| {
                let a = k as f64 * 0.5 - 1.0;
                let c = centre + normal * -3.0 + rot * Vector3::new(a.sin() * 1.5, a.cos() * 0.8 - 0.4, 0.0);
                let r = UnitQuaternion::face_towards(&(centre - c), &(rot * Vector3::y()));
                Cam { pose: Pose::from_centre(r.inverse(), &c), terms: terms(), width: w, height: h }
            })
            .collect();
        let mut tri = Vec::new();
        for j in 0..ROWS {
            for i in 0..COLS {
                let obs: Vec<_> = cams.iter().map(|c| (*c, c.pixel(&corner(i, j)).unwrap())).collect();
                for (c, p) in &obs {
                    let x = undistort(&c.terms, w, h, *p).unwrap();
                    let back = frame_pixel(&c.terms, w, h, &x).unwrap();
                    assert!((back[0] - p[0]).hypot(back[1] - p[1]) < 1e-6);
                }
                let (x, r) = triangulate(&obs).unwrap();
                assert!((x - corner(i, j)).norm() < 1e-7, "{i} {j}");
                assert!(r.iter().all(|r| *r < 1e-5));
                tri.push((i, j, x));
            }
        }
        let fit = BoardFit::fit(&tri, &cams[0].pose.centre()).unwrap();
        assert!((fit.unit_mm - 100.0).abs() < 1e-6, "{}", fit.unit_mm);
        assert!(fit.planarity_max * fit.unit_mm < 1e-5 && fit.grid_rms * fit.unit_mm < 1e-5);
        assert!((fit.a.angle(&fit.b).to_degrees() - 90.0).abs() < 1e-6);
        // The normal points to the cameras; board coordinates in squares.
        assert!(fit.plane.height(&cams[2].pose.centre()) > 0.0);
        let (s, t) = fit.board_coords(&corner(3, 4)).unwrap();
        assert!((s - 3.0).abs() < 1e-9 && (t - 4.0).abs() < 1e-9);
        assert!(fit.on_board(&(corner(2, 2) + normal * 0.1)));
        assert!(!fit.on_board(&(corner(2, 2) + normal * 0.5)));
        assert!(!fit.on_board(&corner(8, 5).lerp(&corner(9, 6), 0.5)));
    }

    /// OpenCV's terms map to ours: the same pixel for the same camera point, with OpenCV's
    /// equations written out (its p1 pairs with 2xy in x).
    #[test]
    fn opencv_terms_match_its_equations() {
        let cv = OpencvCalibration {
            image_size: [5712, 4284],
            views: 18,
            rms_px: 0.9,
            fx: 4320.0,
            fy: 4320.0,
            cx: 2839.0,
            cy: 2166.0,
            k1: 0.3,
            k2: -2.0,
            p1: 0.002,
            p2: -0.0004,
            k3: 3.9,
            std: BTreeMap::new(),
        };
        let p = Vector3::new(0.21, -0.13, 1.0);
        let (x, y) = (p.x, p.y);
        let r2 = x * x + y * y;
        let l = 1.0 + cv.k1 * r2 + cv.k2 * r2 * r2 + cv.k3 * r2 * r2 * r2;
        let xd = x * l + 2.0 * cv.p1 * x * y + cv.p2 * (r2 + 2.0 * x * x);
        let yd = y * l + cv.p1 * (r2 + 2.0 * y * y) + 2.0 * cv.p2 * x * y;
        let want = [cv.fx * xd + cv.cx, cv.fy * yd + cv.cy];
        let got = frame_pixel(&cv.terms(), 5712, 4284, &p).unwrap();
        assert!((got[0] - want[0]).abs() < 1e-9 && (got[1] - want[1]).abs() < 1e-9, "{got:?} {want:?}");
    }

    /// The sphere of a cap of points with outliers (a plane under it, noise far away) is found
    /// with its radius; the noise is not in its inliers.
    #[test]
    fn sphere_found_among_outliers() {
        let truth = Sphere { centre: Vector3::new(1.0, 2.0, 3.0), radius: 0.15 };
        let mut points = Vec::new();
        for k in 0..2000 {
            let (a, b) = (k as f64 * 0.137, (k as f64 * 0.071).sin() * 1.2);
            let d = Vector3::new(b.cos() * a.cos(), b.cos() * a.sin(), b.sin());
            points.push(truth.centre + d * (truth.radius + 1e-4 * (k as f64 * 0.9).sin()));
        }
        for k in 0..1500 {
            points.push(Vector3::new(0.5 + (k % 40) as f64 * 0.025, 1.5 + (k / 40) as f64 * 0.025, 2.8));
        }
        let (s, inliers) = ransac_sphere(&points, (0.05, 0.4), 0.001, 400).unwrap();
        assert!((s.radius - 0.15).abs() < 1e-4 && (s.centre - truth.centre).norm() < 1e-4, "{s:?}");
        assert!(inliers.len() >= 2000 && inliers.len() < 2100, "{}", inliers.len());
    }

    /// A raised ring on a tilted great circle pulls the sphere fit's radius up; the second fit
    /// finds the ring, leaves it out and gives the radius back, which the tape band accepts.
    #[test]
    fn ring_left_out_of_the_globe_fit() {
        let axis = Vector3::new(0.3, -0.2, 0.9).normalize();
        let points: Vec<Vector3<f64>> = (0..20_000)
            .map(|k| {
                let z = 1.0 - 2.0 * (k as f64 + 0.5) / 20_000.0;
                let turn = k as f64 * 2.399_963_229_728_653;
                let s = (1.0 - z * z).sqrt();
                let d = Vector3::new(s * turn.cos(), s * turn.sin(), z);
                let ridge = if (axis.dot(&d) * 150.0).abs() <= 4.0 { 2.5 } else { 0.0 };
                d * (150.0 + ridge)
            })
            .collect();
        let all = fit_sphere(&points).unwrap();
        let (s, height) = fit_without_ring(&points, all, 5.0, 2000).unwrap();
        assert!(all.radius > 150.05, "{all:?}");
        assert!((s.radius - 150.0).abs() < 0.01 && height > 1.5, "{s:?} {height}");
        let globe = GlobeSize { radius_mm: 151.2, radius_min_mm: 149.6, radius_max_mm: 151.5 };
        assert_eq!(globe.values(s.radius)[2].1, 1.0);
        assert_eq!(globe.values(151.6)[2].1, 0.0);
    }

    /// The surface measure is by area: a board under two large faces whose vertices all lie off
    /// the board (no vertex to measure) is covered whole, at the faces' height; a face beside the
    /// board covers none of it.
    #[test]
    fn surface_area_covers_the_board_without_vertices_on_it() {
        // 0.01 units per mm: the squares are 0.25 units, the board 2 x 1.25 units at z = 0.
        let fit = BoardFit {
            origin: Vector3::zeros(),
            a: Vector3::new(0.25, 0.0, 0.0),
            b: Vector3::new(0.0, 0.25, 0.0),
            plane: Plane { point: Vector3::zeros(), normal: Vector3::z() },
            unit_mm: 100.0,
            grid_rms: 0.0,
            planarity_rms: 0.0,
            planarity_max: 0.0,
        };
        let z = 0.01; // 1 mm above the board
        let positions = [
            [-1.0, -1.0, z],
            [3.0, -1.0, z],
            [3.0, 3.0, z],
            [-1.0, 3.0, z],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ];
        let faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6]];
        let points: Vec<_> = positions.iter().map(|p| Vector3::from(*p)).collect();
        assert_eq!(points_values(&points, &fit)["board_points"], 0.0);
        let v = area_values(&positions, &faces, &fit);
        assert!((v["board_area_share"] - 1.0).abs() < 0.02, "{v:?}");
        assert!(
            (v["board_area_rms_mm"] - 1.0).abs() < 1e-9 && (v["board_area_bias_mm"] - 1.0).abs() < 1e-9,
            "{v:?}"
        );
        assert_eq!(area_values(&positions, &faces[2..], &fit)["board_area_share"], 0.0);
    }

    /// A coarse mesh of a sphere has the sphere's radius by area, whatever its vertex count.
    #[test]
    fn globe_by_area_ignores_the_vertex_count() {
        let fit = BoardFit {
            origin: Vector3::zeros(),
            a: Vector3::new(25.0, 0.0, 0.0),
            b: Vector3::new(0.0, 25.0, 0.0),
            plane: Plane { point: Vector3::zeros(), normal: Vector3::z() },
            unit_mm: 1.0,
            grid_rms: 0.0,
            planarity_rms: 0.0,
            planarity_max: 0.0,
        };
        let sphere = Sphere { centre: Vector3::new(0.0, 0.0, 200.0), radius: 150.0 };
        let p = |x: f64, y: f64, z: f64| {
            let d = Vector3::new(x, y, z).normalize() * 150.0;
            let q = sphere.centre + d;
            [q.x, q.y, q.z]
        };
        // One flat face of 30 mm sides over the top: its sag from the sphere is under 1 mm.
        let positions = [p(-0.1, -0.1, 1.0), p(0.1, -0.1, 1.0), p(0.0, 0.1, 1.0)];
        let v = globe_area_values(&positions, &[[0, 1, 2]], &fit, &sphere);
        assert!(v["globe_area_mm2"] > 100.0, "{v:?}");
        assert!((v["globe_area_radius_mm"] - 150.0).abs() < 1.0, "{v:?}");
        assert!(v["globe_area_rms_mm"] < 1.0, "{v:?}");
    }
}
