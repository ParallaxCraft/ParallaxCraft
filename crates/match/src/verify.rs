//! Two-view verification on rays (plans/fv/sparse.md §5.4 rows "Two-view geometry", "Robust
//! estimation", "Degenerate cases"; "Residuals by camera model").
//!
//! 1. Each candidate match is back-projected through the start calibration of its two images
//!    to unit rays with ∂ray/∂pixel. A key point outside the valid image region is not used;
//!    the candidate stays stored. A pair whose image has no calibration start ("no focal
//!    length") is a valid unresolved result: its candidates wait for the focal-start search.
//! 2. LO-RANSAC fits the three support kinds on the rays at the widest threshold
//!    θ₀ = 0.004 × the mean of the widths and heights of the two images: the essential matrix
//!    (five points), the homography between rays (four points, one sign per hypothesis), and
//!    the rotation (two points). Each kind has its own sample cap and its own stream, seeded
//!    from the pair's key; the plane and rotation runs stop at the samples that would find a
//!    model holding half the general fit's inliers ([`Settings::degenerate_share`]): one far
//!    below cannot win step 4, and in a general scene they drew to their caps (pxc-2vn0). When both images are frame sensors ([`Settings::perspective`]), the
//!    fundamental matrix (seven points, refit by eight) is fitted beside them on the undistorted
//!    pixels ([`parallaxcraft_geometry::fundamental`]): a general model that does not depend on
//!    the start focal length, which can be wrong by tens of percent (sparse §5.4 "Two-view
//!    geometry", FE-035). The homography is not fitted a second time on pixels: for a frame
//!    sensor the homography between rays is the homography between undistorted pixels up to the
//!    two start matrices, with the same inliers, and its error is already in stored pixels.
//! 3. The inlier ladder: when the model with the most inliers at θ₀ has more than 64, the
//!    threshold moves down θₖ = θ₀ · 0.75ᵏ (k ≤ 9) step by step; each model is refitted at every
//!    step from its fit at the step before, and the ladder stops when no model keeps half of the
//!    most inliers at θ₀. Then the essential matrix is fitted again at the chosen θ*
//!    ([`essential_at`]): the best of its five-point samples there and the ladder's fit, each
//!    moved to a minimum of a robust cost in pixels ([`essential::refine`]). θ₀ holds almost
//!    every match of a pair with a narrow field of view under many different E, so the run at θ₀
//!    stops after a few samples with any of them, and a linear refit does not leave its basin:
//!    on `phone-28` the pose of a pair then changed with the seed by 6 to 8° (median over the
//!    pairs), and F gave 32 to 49 % of the fits although the start was right (pxc-unmu).
//! 4. GRIC (σ = θ* ÷ 2, the errors of all usable candidates in the four pixel coordinates)
//!    chooses the support kind by the rule of [`gric::select`] with its margin
//!    ([`gric::DEGENERACY_MARGIN`], measured in pxc-o0zo): general (E, or F when it keeps
//!    [`Settings::fundamental_gain`] times E's inliers and has the lower GRIC), planar, or pure
//!    rotation, the more degenerate kind unless a more general one is lower by
//!    the margin. When F gives the general support, the model is the essential matrix on rays
//!    (the start calibrations) fitted to F's inliers at θ*, and the pose comes from it: F
//!    proves consistent matches, not a pose (sparse §5.5), and `K_bᵀ F K_a` on the nearest
//!    essential matrix is a start hypothesis of that fit only (pxc-d2hb). The margin grows with
//!    √n, so on a pair of few matches it hides the matches off a plane or a rotation: with
//!    [`Settings::false_alarms`] set, a pair without the ladder takes the more general model when
//!    the matches that the simpler one leaves over are evidence for it on their own
//!    ([`stands_beside`], pxc-202wj).
//! 5. The pair is verified with at least 15 inliers of the chosen model at θ*, else it is
//!    unresolved with its reason. With [`Settings::false_alarms`] set (off by default; the
//!    focal-start search uses it, [`crate::focal`] step 9), as good a fit by wrong matches alone
//!    must be unlikely too: at most 10 to that power of them are expected ([`evidence`], the
//!    chance of one wrong match measured on the pair). A sample cap reached before the confidence
//!    marks it weakly verified. The relative-pose hypotheses: the cheirality-checked pose of E
//!    (on its inliers at θ*); every physically admissible pose of a plane; none for a rotation.
//! 6. The kept inliers: the chosen model's at the wider threshold `max(θ*, keep · θ₀)`
//!    ([`Settings::keep`]). θ* is the threshold at which the model fits best, not a bound on a
//!    true match: the start calibration leaves lens distortion out, so true matches near the
//!    edge of the image lie several θ* from the model. Outliers among the kept matches are left
//!    to orientation's tests per point (sparse §5.5), as the reference's own matches are
//!    (pxc-4eap).
//!
//! 7. The guided pass verifies the merged matches again from the models of the first
//!    verification ([`verify_from`]): each kind is moved to θ₀ by local optimisation instead of
//!    sampled, and E at θ* is the better of the ladder's fit and the first E, each refined,
//!    with no new five-point samples. The first verification's samples found the basin; on
//!    `gopro-415` the second verification was half of the verification time (pxc-2vn0).
//!
//! The stated values are [`Settings::default`], versioned with [`KERNEL_VERSION`].

use nalgebra::{Matrix2, Matrix3, Rotation3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_artifact::matches::{
    CandidateMatch, KeyPoint, StartCalibration, SupportKind, VerifyOutcome,
};
use parallaxcraft_camera::Camera;
use parallaxcraft_camera::CameraModel;
use parallaxcraft_geometry::batch::RayPairs;
use parallaxcraft_geometry::essential::{self, RelativePose};
use parallaxcraft_geometry::evidence;
use parallaxcraft_geometry::fundamental;
use parallaxcraft_geometry::gric::{self, ModelDimensions};
use parallaxcraft_geometry::homography::{self, SignedMap};
use parallaxcraft_geometry::observation::{RayObservation, RayPair};
use parallaxcraft_geometry::pixel::{PixelObservation, PixelPair};
use parallaxcraft_geometry::ransac::{self, Problem};
use parallaxcraft_geometry::rotation;
use parallaxcraft_geometry::sample::{Sampler, mix_seed};
use parallaxcraft_types::Pose;

/// The kernel id of the CPU verification (plans/fv/platform.md §3.6).
pub const KERNEL_ID: &str = "c2.verify.rays";
/// Its version: the method, its stated values, and the meaning of the output. 2: the faster
/// five-point solver of pxc-c4k (`parallaxcraft_geometry::essential`), whose solutions differ
/// from those of 1 in their last bits. 3 (pxc-it07): F for two frame sensors, the margin rule
/// of model selection, and guided matching ([`crate::guided`]). 4 (pxc-it07): a guided match
/// that the descriptor search proposed too keeps the search's record (key points, distances).
/// 5 (pxc-ee2n): a guided match agrees with the first inliers in orientation and scale change.
/// 6 (pxc-4eap): the kept inliers and the guided band at the wider threshold of
/// [`Settings::keep`]. 7 (pxc-d2hb): when F gives the general support, E and the pose are
/// fitted on rays to F's inliers, not taken from `K_bᵀ F K_a`. 8 (pxc-35qk): the geometric cut
/// ([`Settings::cut`]), the neighbour filter of the guided matches ([`Settings::neighbours`]) and
/// the tile search of the guided pass ([`Settings::guided_tiles`]). 9 (pxc-unmu): the ladder
/// refits at each step, and E is the best refined start at θ* ([`Settings::starts`]). 10
/// (pxc-2vn0): the plane and rotation runs draw at most the samples tied to the general fit
/// ([`Settings::degenerate_share`]), and the guided pass verifies from the first verification's
/// models ([`verify_from`]). 11 (pxc-oa57): the starts and the ladder's E refined to
/// [`Settings::start_gain`], the best start then to the end.
pub const KERNEL_VERSION: u32 = 11;

/// The stated values of verification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// θ₀ ÷ the mean of the image widths and heights.
    pub widest: f64,
    pub ladder_step: f64,
    pub ladder_levels: u32,
    /// The ladder is used only above this inlier count at θ₀.
    pub ladder_above: usize,
    /// The fewest inliers of a verified pair, whatever its evidence.
    pub min_inliers: usize,
    /// The fewest inliers of a pair that only a rotation joins. It has no pose, so nothing later
    /// tests it, and a still background behind a turning object gives many small ones, which are
    /// structure and no chance.
    pub min_rotation_inliers: usize,
    /// log₁₀ of the most false alarms ([`evidence`]) of a verified pair; `None`, the default,
    /// verifies by the counts alone.
    pub false_alarms: Option<f64>,
    pub confidence: f64,
    /// Sample caps of E, H, R, and F.
    pub caps: [u32; 4],
    pub lo_rounds: u32,
    /// The five-point hypotheses at θ* that are refined ([`essential_at`]): those of the lowest
    /// robust cost. Over 12 seeds on the pairs of `phone-28` (pxc-unmu, [`Settings::loss`] 1), the
    /// spread of a pair's rotation at the 90th percentile was 6 to 15° with 10 of them, and 7 to
    /// 53° with the result of one LO-RANSAC at θ* instead.
    pub starts: usize,
    /// The refinement of each start of [`essential_at`] and of the ladder's E ends when a step
    /// lowers the robust cost by less than this share of it ([`essential::refine_until`]); the
    /// start that wins is then refined on to [`essential::refine`]'s end. On the verification
    /// tasks of gopro-415 (pxc-oa57) 1e-3 against 1e-6 everywhere keeps the same verified pairs
    /// and inliers and the pair rotations within 0.014° at the 90th percentile (a second seed
    /// moves them 1.75°); with the descriptor rows of image a made once a task
    /// ([`crate::search::Rows`]) the 287 tasks take 532 instead of 606 CPU-s. After C3, phone-28,
    /// phone-42-checker and synthetic-ring24 keep their tie points and cameras (within 0.0001°).
    /// 1e-2 moved the pair rotations 0.22° at the 90th percentile for 4 % less CPU.
    pub start_gain: f64,
    /// The scale of the robust cost ÷ θ: an error from there on has no weight. θ* keeps half of
    /// the matches, so a cost that ends there fits E to the centre of the image only. Measured on
    /// the pairs of `phone-28` for 1, 1.5, 2.34, 3.5, 4.685, 6 and 9 (pxc-unmu, 8 seeds, size
    /// 1/4 and 1/2): at 1 the median rotation error against the reference run's cameras is 1.46
    /// and 1.68° and the 90th percentile of the spread over the seeds 5.6 and 14.8°; at 3.5
    /// 1.30 and 1.34°, 0.9 and 0.8°; wider values change little more and verify fewer pairs.
    pub loss: f64,
    /// Fit F on undistorted pixels when both images are frame sensors.
    pub perspective: bool,
    /// The margin of the model-selection rule, per √n.
    pub margin: f64,
    /// F replaces E as the general fit only when it keeps more than this many times E's inliers
    /// at the chosen threshold (the focal start is off) and has the lower GRIC. With the right
    /// start E keeps 89–100 % of F's inliers on a 0.42-pixel threshold, with a start 30–100 %
    /// off 52–63 % (pxc-it07); F's two extra parameters fit noise, so GRIC alone prefers it
    /// even with the right start, and its pose comes through the start calibration anyway.
    pub fundamental_gain: f64,
    /// The threshold of the kept inliers ÷ θ₀, never below θ* (step 6 of the module text); 0
    /// keeps the inliers at θ*. Measured on `phone-28` (pxc-4eap, same-input rows) for 0,
    /// 0.5625, 0.75 and 1: θ* kept 57 % of the reference's own matches (7,028 tie points), 1
    /// keeps 89 % (10,036, unfiltered 10,011) with the better poses; our C2+C3 at 1/4 gives 7,152
    /// tie points against 5,276, rotation RMS 0.096° against 0.142°; the wider values are close to
    /// each other.
    pub keep: f64,
    /// The geometric cut (the C2 step setting `geometric_cut`): on, a verified pair keeps the
    /// chosen model's inliers at the kept threshold (step 6); off, it keeps every usable match
    /// it was given, and the model only verifies the pair and sets the guided band (pxc-35qk).
    pub cut: bool,
    /// The neighbour filter ([`crate::neighbours`], the C2 step setting `pair_filter`) on the
    /// guided matches of the second pass, as on the candidates of the first.
    pub neighbours: bool,
    /// The search of the guided pass (the C2 step setting `guided_search`): the band of the
    /// pair's model ([`crate::guided::search`]), or the tiles around each location's place
    /// carried by the first inliers ([`crate::guided::search_tiles`]).
    pub guided_tiles: bool,
    /// The match rule of the tile search ([`crate::search::Rule`]).
    pub rule: crate::search::Rule,
    /// The sample caps of the plane and rotation runs at θ₀, tied to the general fit: the
    /// samples that find, at [`Settings::confidence`], a model holding this share of the most
    /// inliers of E or F, never above [`Settings::caps`]; 0 keeps the fixed caps (pxc-2vn0).
    /// A plane or rotation far below the general fit's inliers cannot win the model selection,
    /// and in a general scene their runs drew to the cap.
    pub degenerate_share: f64,
    /// The tiles of the guided tile search ([`crate::guided::TileWindow`]).
    pub tile_window: crate::guided::TileWindow,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            widest: 0.004,
            ladder_step: 0.75,
            ladder_levels: 10,
            ladder_above: 64,
            min_inliers: 15,
            min_rotation_inliers: 15,
            false_alarms: None,
            confidence: 0.999,
            caps: [5000, 5000, 1000, 5000],
            lo_rounds: 4,
            starts: 10,
            start_gain: 1e-3,
            loss: 3.5,
            perspective: true,
            margin: gric::DEGENERACY_MARGIN,
            fundamental_gain: 1.25,
            keep: 1.0,
            cut: true,
            neighbours: false,
            guided_tiles: false,
            rule: crate::search::Rule::Mutual,
            degenerate_share: 0.5,
            tile_window: crate::guided::TileWindow::default(),
        }
    }
}

/// One image of a pair: its start calibration (none: no focal length) and its key points by
/// feature id.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub camera: Option<&'a Camera>,
    pub points: &'a [KeyPoint],
    pub width: u32,
    pub height: u32,
}

/// The camera of a start calibration; none when the calibration fails the camera's checks (the
/// pair is then unresolved as having no calibration start).
pub fn camera(start: &StartCalibration) -> Option<Camera> {
    Camera::new(start.model, start.width, start.height, start.terms).ok()
}

/// The result of verifying one pair.
#[derive(Clone, Debug, PartialEq)]
pub struct Verification {
    pub outcome: VerifyOutcome,
    /// The inlier candidates, in candidate order.
    pub inliers: Vec<CandidateMatch>,
    /// Candidates whose two key points back-project in the valid region.
    pub usable: u32,
}

fn unresolved(reason: &str, usable: u32) -> Verification {
    Verification {
        outcome: VerifyOutcome::Unresolved { reason: reason.to_string() },
        inliers: Vec::new(),
        usable,
    }
}

/// The ray of a key point with its pixel derivative.
fn observe(camera: &Camera, p: &KeyPoint) -> Option<RayObservation> {
    let ray = camera.back_project(&Vector2::new(f64::from(p.x), f64::from(p.y))).ok()?;
    let d = camera.project_with_derivatives(&ray.direction.into_inner())?;
    RayObservation::new(ray.direction.into_inner(), &d.d_point)
}

/// The start matrix of the undistorted pixels of a frame camera: `u = f (x, y) + c` for the
/// model coordinates (x, y) and the principal point c.
pub fn start_matrix(camera: &Camera) -> Matrix3<f64> {
    let (f, c) = (camera.terms().f, camera.principal_point());
    Matrix3::new(f, 0.0, c.x, 0.0, f, c.y, 0.0, 0.0, 1.0)
}

/// The undistorted pixel of a frame camera's ray (in front: z > 0), with
/// `∂(undistorted)/∂(stored) = f · (∂(stored)/∂(x, y))⁻¹` from the projection's derivative at
/// the model point (x, y, 1).
pub fn undistorted(camera: &Camera, ray: &Vector3<f64>) -> Option<PixelObservation> {
    if !matches!(camera, Camera::Frame(_)) || ray.z <= 0.0 {
        return None;
    }
    let (x, y) = (ray.x / ray.z, ray.y / ray.z);
    let d = camera.project_with_derivatives(&Vector3::new(x, y, 1.0))?;
    let a = Matrix2::new(d.d_point[(0, 0)], d.d_point[(0, 1)], d.d_point[(1, 0)], d.d_point[(1, 1)]);
    let k = start_matrix(camera);
    let point = Vector2::new(k[(0, 0)] * x + k[(0, 2)], k[(1, 1)] * y + k[(1, 2)]);
    PixelObservation::new(point, a.try_inverse()? * k[(0, 0)])
}

/// The essential matrix of a fundamental matrix with two start matrices, `K_bᵀ F K_a` moved to
/// the nearest essential matrix (two equal singular values, one zero); `None` when its SVD
/// does not converge.
pub fn essential_of(f: &Matrix3<f64>, ka: &Matrix3<f64>, kb: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let e = kb.transpose() * f * ka;
    let svd = nalgebra::SVD::try_new(e, true, true, f64::EPSILON, 1000)?;
    let (u, v_t) = (svd.u?, svd.v_t?);
    let s = 0.5 * (svd.singular_values[0] + svd.singular_values[1]);
    if !(s.is_finite() && s > 0.0) {
        return None;
    }
    Some(u * Matrix3::from_diagonal(&Vector3::new(s, s, 0.0)) * v_t)
}

struct EssentialProblem<'a>(&'a RayPairs);
pub(crate) struct PlaneProblem<'a>(pub(crate) &'a RayPairs);
struct RotationProblem<'a>(&'a RayPairs);
struct FundamentalProblem<'a>(&'a [PixelPair]);

impl Problem for FundamentalProblem<'_> {
    type Model = Matrix3<f64>;
    fn sample_size(&self) -> usize {
        7
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<Matrix3<f64>> {
        fundamental::seven_point(self.0, sample)
    }
    fn refit(&self, inliers: &[usize], _model: &Matrix3<f64>) -> Option<Matrix3<f64>> {
        fundamental::eight_point(self.0, inliers)
    }
    fn error(&self, model: &Matrix3<f64>, i: usize) -> Option<f64> {
        fundamental::epipolar_error(model, self.0.get(i)?)
    }
}

impl Problem for EssentialProblem<'_> {
    type Model = Matrix3<f64>;
    fn sample_size(&self) -> usize {
        5
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<Matrix3<f64>> {
        let ray = |i: usize, b: bool| self.0.get(sample[i]).map(|p| if b { p.b.ray } else { p.a.ray });
        let (Some(a0), Some(a1), Some(a2), Some(a3), Some(a4)) =
            (ray(0, false), ray(1, false), ray(2, false), ray(3, false), ray(4, false))
        else {
            return Vec::new();
        };
        let (Some(b0), Some(b1), Some(b2), Some(b3), Some(b4)) =
            (ray(0, true), ray(1, true), ray(2, true), ray(3, true), ray(4, true))
        else {
            return Vec::new();
        };
        essential::five_point(&[a0, a1, a2, a3, a4], &[b0, b1, b2, b3, b4])
    }
    fn refit(&self, inliers: &[usize], _model: &Matrix3<f64>) -> Option<Matrix3<f64>> {
        essential::fit_linear(self.0, inliers)
    }
    fn error(&self, model: &Matrix3<f64>, i: usize) -> Option<f64> {
        essential::epipolar_error(model, self.0.get(i)?)
    }
    fn within(&self, model: &Matrix3<f64>, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        self.0.epipolar_inliers(model, threshold, at_least)
    }
}

impl Problem for PlaneProblem<'_> {
    type Model = SignedMap;
    fn sample_size(&self) -> usize {
        4
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<SignedMap> {
        homography::four_point(self.0, sample).into_iter().collect()
    }
    fn refit(&self, inliers: &[usize], model: &SignedMap) -> Option<SignedMap> {
        homography::fit_linear(self.0, inliers, model)
    }
    fn error(&self, model: &SignedMap, i: usize) -> Option<f64> {
        homography::transfer_error_sq(model, self.0.get(i)?).map(f64::sqrt)
    }
    fn within(&self, model: &SignedMap, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        self.0.transfer_inliers(model, threshold, at_least)
    }
}

impl Problem for RotationProblem<'_> {
    type Model = SignedMap;
    fn sample_size(&self) -> usize {
        2
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<SignedMap> {
        rotation::fit(self.0, sample).into_iter().collect()
    }
    fn refit(&self, inliers: &[usize], _model: &SignedMap) -> Option<SignedMap> {
        rotation::fit(self.0, inliers)
    }
    fn error(&self, model: &SignedMap, i: usize) -> Option<f64> {
        homography::transfer_error_sq(model, self.0.get(i)?).map(f64::sqrt)
    }
    fn within(&self, model: &SignedMap, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        self.0.transfer_inliers(model, threshold, at_least)
    }
}

/// A fitted model of one support kind.
#[derive(Clone, Debug)]
enum Model {
    Essential(Matrix3<f64>),
    Map(SignedMap),
    Fundamental(Matrix3<f64>),
}

/// The fit of one support kind: its model, inliers, and whether its run was confident.
#[derive(Clone, Debug)]
struct Fit {
    model: Model,
    inliers: Vec<usize>,
    confident: bool,
}

/// The fits by index: E, H, R (on rays), F (on undistorted pixels).
const KINDS: [SupportKind; 4] =
    [SupportKind::General, SupportKind::Planar, SupportKind::Rotation, SupportKind::General];
const DIMENSIONS: [ModelDimensions; 4] =
    [gric::ESSENTIAL, gric::HOMOGRAPHY, gric::ROTATION, gric::FUNDAMENTAL];

/// The correspondences of a pair: rays, and their undistorted pixels for two frame sensors.
struct Data<'a> {
    rays: &'a RayPairs,
    pixels: Option<&'a [PixelPair]>,
}

fn errors(data: &Data<'_>, kind: usize, model: &Model) -> Vec<Option<f64>> {
    (0..data.rays.len())
        .map(|i| match (kind, model) {
            (0, Model::Essential(e)) => EssentialProblem(data.rays).error(e, i),
            (1, Model::Map(m)) => PlaneProblem(data.rays).error(m, i),
            (2, Model::Map(m)) => RotationProblem(data.rays).error(m, i),
            (3, Model::Fundamental(f)) => data.pixels.and_then(|p| FundamentalProblem(p).error(f, i)),
            _ => None,
        })
        .collect()
}

/// The wrong matches tried for the chance that one agrees with a model, at least (fewer when the
/// pair has no more).
const TRIED: usize = 1000;

/// What fixes a model of each kind.
const SAMPLES: [evidence::Sample; 4] =
    [evidence::ESSENTIAL, evidence::HOMOGRAPHY, evidence::ROTATION, evidence::FUNDAMENTAL];

/// The chance that a wrong match of the pair agrees with `model` at `theta`.
fn chance(data: &Data<'_>, model: &Model, theta: f64) -> f64 {
    let wrong: Vec<(usize, usize)> = evidence::shifted(data.rays.len(), TRIED).collect();
    let hits = match (model, data.pixels) {
        (Model::Fundamental(_), None) => return 1.0,
        (Model::Fundamental(f), Some(p)) => {
            let pairs: Vec<PixelPair> =
                wrong.iter().map(|&(i, j)| PixelPair { a: p[i].a, b: p[j].b }).collect();
            ransac::inliers(&FundamentalProblem(&pairs), f, theta).len()
        }
        (model, _) => {
            let pairs: Vec<RayPair> =
                wrong.iter().map(|&(i, j)| RayPair { a: data.rays[i].a, b: data.rays[j].b }).collect();
            let pairs = RayPairs::from(pairs);
            match model {
                Model::Essential(e) => ransac::inliers(&EssentialProblem(&pairs), e, theta).len(),
                Model::Map(m) => ransac::inliers(&PlaneProblem(&pairs), m, theta).len(),
                Model::Fundamental(_) => 0,
            }
        }
    };
    evidence::chance(hits, wrong.len())
}

/// Whether the fit `k` stands on its own matches beside the more degenerate fit `c`: on those that
/// `c` leaves over. A general model through a plane, or a plane through a rotation, holds all
/// matches of the simpler one whatever they are, and a few more by its free parameters: two
/// matches fix what an essential or a fundamental matrix adds to a plane or a rotation, three
/// what a plane adds to a rotation.
fn stands_beside(
    data: &Data<'_>,
    fits: &[Option<Fit>; 4],
    k: usize,
    c: usize,
    theta: f64,
    limit: f64,
) -> bool {
    let (Some(fit), Some(simple)) = (&fits[k], &fits[c]) else { return false };
    let more = fit.inliers.iter().filter(|i| simple.inliers.binary_search(i).is_err()).count();
    let left = data.rays.len() - simple.inliers.len();
    let sample = evidence::Sample { size: if k == 1 { 3 } else { 2 }, ..SAMPLES[k] };
    evidence::log10_false_alarms(left, more, chance(data, &fit.model, theta), sample) <= limit
}

fn run<P: Problem>(
    problem: &P,
    settings: &ransac::Settings,
    seed: u64,
    wrap: fn(P::Model) -> Model,
) -> Option<Fit> {
    let outcome = ransac::lo_ransac(problem, settings, &mut Sampler::new(seed))?;
    Some(Fit { model: wrap(outcome.model), inliers: outcome.inliers, confident: outcome.confident })
}

fn refit<P: Problem>(problem: &P, settings: &ransac::Settings, model: P::Model) -> (P::Model, Vec<usize>) {
    let set = ransac::inliers(problem, &model, settings.threshold);
    ransac::optimise(problem, settings, model, set)
}

/// The fits moved to the tighter threshold `theta`: local optimisation of each model, and for E
/// the robust refinement after it.
fn tightened(fits: &[Option<Fit>; 4], data: &Data<'_>, theta: f64, s: &Settings) -> [Option<Fit>; 4] {
    let pairs = data.rays;
    std::array::from_fn(|k| {
        let f = fits[k].as_ref()?;
        let at = ransac::Settings {
            threshold: theta,
            confidence: s.confidence,
            max_samples: s.caps[k],
            lo_rounds: s.lo_rounds,
        };
        let (model, inliers) = match (k, &f.model) {
            (0, Model::Essential(e)) => {
                let problem = EssentialProblem(pairs);
                let (m, set) = refit(&problem, &at, *e);
                match essential::refine_until(&m, pairs, s.loss * theta, s.start_gain) {
                    Some((e, _)) => (Model::Essential(e), ransac::inliers(&problem, &e, theta)),
                    None => (Model::Essential(m), set),
                }
            }
            (1, Model::Map(m)) => {
                let (m, set) = refit(&PlaneProblem(pairs), &at, *m);
                (Model::Map(m), set)
            }
            (2, Model::Map(m)) => {
                let (m, set) = refit(&RotationProblem(pairs), &at, *m);
                (Model::Map(m), set)
            }
            (3, Model::Fundamental(m)) => {
                let (m, set) = refit(&FundamentalProblem(data.pixels?), &at, *m);
                (Model::Fundamental(m), set)
            }
            _ => return None,
        };
        Some(Fit { model, inliers, confident: f.confident })
    })
}

/// The essential matrix of `pairs` at the threshold `theta`, with its inliers: the lowest
/// [`essential::robust_cost`] after a refinement to [`Settings::start_gain`] over `starts` and,
/// with a seed, the [`Settings::starts`] best hypotheses of five-point samples, refined on to
/// [`essential::refine`]'s end. The sample count is the one of
/// [`ransac`] for the most inliers seen. The robust cost decides, not the inlier count: two
/// models that keep the same matches differ in how well they fit them.
fn essential_at(
    pairs: &RayPairs,
    starts: &[Matrix3<f64>],
    theta: f64,
    s: &Settings,
    seed: Option<u64>,
) -> Option<(Matrix3<f64>, Vec<usize>)> {
    let problem = EssentialProblem(pairs);
    let (n, k) = (pairs.len(), problem.sample_size());
    let count = |e: &Matrix3<f64>| ransac::inliers(&problem, e, theta).len();
    let mut best: Vec<(f64, Matrix3<f64>)> = Vec::with_capacity(s.starts + 1);
    if let Some(seed) = seed
        && n >= k
    {
        let mut most = starts.iter().map(count).max().unwrap_or(0);
        let mut rng = Sampler::new(seed);
        let mut drawn = 0;
        while drawn < s.caps[0].min(ransac::needed_samples(most as f64 / n as f64, k, s.confidence)) {
            drawn += 1;
            for e in problem.minimal(&rng.distinct(k, n)) {
                // With all places taken, only a cost below the highest kept one gets one.
                let below = match best.last() {
                    Some(highest) if best.len() >= s.starts => highest.0,
                    _ => f64::INFINITY,
                };
                let Some(cost) = essential::robust_cost_below(&e, pairs, s.loss * theta, below) else {
                    continue;
                };
                most = problem.within(&e, theta, most + 1).map_or(most, |set| set.len());
                best.insert(best.partition_point(|b| b.0 <= cost), (cost, e));
                best.truncate(s.starts);
            }
        }
    }
    let (e, _) = starts
        .iter()
        .chain(best.iter().map(|b| &b.1))
        .filter_map(|e| essential::refine_until(e, pairs, s.loss * theta, s.start_gain))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    let e = essential::refine(&e, pairs, s.loss * theta).map_or(e, |(e, _)| e);
    Some((e, ransac::inliers(&problem, &e, theta)))
}

/// The essential matrix on rays of the inliers `inliers` of another model (F) at `theta`
/// ([`essential_at`], from the hypotheses `starts` too), and its cheirality-checked pose. `None`
/// without a pose in front.
///
/// F proves consistent matches, not a pose (sparse §5.5): `K_bᵀ F K_a` moved to the nearest
/// essential matrix is no estimate of E. With a narrow field of view F is weakly determined
/// along the directions that E fixes, and on `phone-28` (IMG_5371-IMG_5372, f = 1.5 × width) the
/// pose of the projected F fitted none of the pair's 397 tracks within θ₀ (pxc-d2hb).
fn essential_on_inliers(
    pairs: &[RayPair],
    inliers: &[usize],
    starts: &[Matrix3<f64>],
    theta: f64,
    s: &Settings,
    seed: u64,
) -> Option<(Matrix3<f64>, RelativePose)> {
    let subset: Vec<RayPair> = inliers.iter().filter_map(|&i| pairs.get(i).copied()).collect();
    let subset = RayPairs::from(subset);
    let (e, set) = essential_at(&subset, starts, theta, s, Some(seed))?;
    let p = essential::relative_pose(&e, &subset, &set)?;
    Some((e, p))
}

fn pose(p: &RelativePose) -> Pose {
    Pose {
        rotation: UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(p.rotation)),
        translation: p.translation,
    }
}

fn row_major(m: &Matrix3<f64>) -> [f64; 9] {
    std::array::from_fn(|i| m[(i / 3, i % 3)])
}

/// The models of a verification's four support kinds at its chosen threshold, for the
/// verification of a superset of its candidates ([`verify_from`]).
#[derive(Clone, Debug)]
pub struct Models {
    fits: [Option<(Model, bool)>; 4],
}

impl Models {
    /// The model of a pair whose relative pose is known (`x_b = R x_a + t`): its essential matrix
    /// `[t]ₓ R` alone, as the start of [`verify_from`]. The verification again after a calibration
    /// change (sparse §5.5) starts from the adjusted poses: no samples, and the support kind of
    /// the link stays general. `None` with no baseline.
    pub fn of_pose(pose: &Pose) -> Option<Self> {
        let t = pose.translation;
        let n = t.norm();
        if !(n.is_finite() && n > 1e-12) {
            return None;
        }
        let r: Matrix3<f64> = pose.rotation.to_rotation_matrix().into_inner();
        let e = (t / n).cross_matrix() * r;
        e.iter()
            .all(|v| v.is_finite())
            .then_some(Self { fits: [Some((Model::Essential(e), true)), None, None, None] })
    }
}

/// Verifies one pair. `seed` comes from the pair's key.
pub fn verify(
    candidates: &[CandidateMatch],
    a: &View<'_>,
    b: &View<'_>,
    seed: u64,
    s: &Settings,
) -> Verification {
    verify_with(candidates, a, b, seed, s, None).0
}

/// Verifies one pair as [`verify`] does, and returns the models of its support kinds when the
/// pair reached the model selection.
pub fn verify_models(
    candidates: &[CandidateMatch],
    a: &View<'_>,
    b: &View<'_>,
    seed: u64,
    s: &Settings,
) -> (Verification, Option<Models>) {
    verify_with(candidates, a, b, seed, s, None)
}

/// Verifies a pair whose candidates hold those of an earlier verification with the models
/// `prior` (the guided pass, [`crate::guided::second_pass`]): each support kind starts from its
/// earlier model, moved to θ₀ by local optimisation, instead of from samples, and E at the
/// ladder's θ* is the better of the ladder's fit and the earlier E, each refined, without new
/// five-point samples. The added matches lie where the earlier inliers carry them and agree
/// with them, so the earlier models are in the basin that the samples found (pxc-2vn0).
pub fn verify_from(
    candidates: &[CandidateMatch],
    a: &View<'_>,
    b: &View<'_>,
    seed: u64,
    s: &Settings,
    prior: &Models,
) -> (Verification, Option<Models>) {
    verify_with(candidates, a, b, seed, s, Some(prior))
}

/// The four fits at θ₀ from samples. E and F come first: the plane and rotation runs draw at
/// most the samples that would find a share [`Settings::degenerate_share`] of the more general
/// fit's inliers.
fn sampled(data: &Data<'_>, theta0: f64, seed: u64, s: &Settings) -> [Option<Fit>; 4] {
    let pairs = data.rays;
    let at = |cap: u32| ransac::Settings {
        threshold: theta0,
        confidence: s.confidence,
        max_samples: cap,
        lo_rounds: s.lo_rounds,
    };
    // A fit below the fewest inliers that can be evidence verifies nothing: no samples for it.
    let worth = |k: usize| match s.false_alarms {
        Some(limit) => {
            let least = evidence::least_inliers(pairs.len(), TRIED, limit, SAMPLES[k]).max(s.min_inliers);
            let share = least as f64 / pairs.len().max(1) as f64;
            s.caps[k].min(ransac::needed_samples(share, SAMPLES[k].size, s.confidence))
        }
        None => s.caps[k],
    };
    let essential = run(&EssentialProblem(pairs), &at(worth(0)), mix_seed(&[seed, 0]), Model::Essential);
    let fundamental = match data.pixels {
        Some(p) => run(&FundamentalProblem(p), &at(worth(3)), mix_seed(&[seed, 3]), Model::Fundamental),
        None => None,
    };
    let general = [&essential, &fundamental].iter().filter_map(|f| f.as_ref()).map(|f| f.inliers.len()).max();
    let tied = |k: usize, size: usize| match general {
        Some(m) if s.degenerate_share > 0.0 && !pairs.is_empty() => {
            let share = s.degenerate_share * m as f64 / pairs.len() as f64;
            worth(k).min(ransac::needed_samples(share, size, s.confidence))
        }
        _ => worth(k),
    };
    let plane = run(&PlaneProblem(pairs), &at(tied(1, 4)), mix_seed(&[seed, 1]), Model::Map);
    let rotation = run(&RotationProblem(pairs), &at(tied(2, 2)), mix_seed(&[seed, 2]), Model::Map);
    [essential, plane, rotation, fundamental]
}

/// The four fits at θ₀ from the models of an earlier verification ([`verify_from`]).
fn carried(prior: &Models, data: &Data<'_>, theta0: f64, s: &Settings) -> [Option<Fit>; 4] {
    let pairs = data.rays;
    std::array::from_fn(|k| {
        let (model, confident) = prior.fits[k].as_ref()?;
        let at = ransac::Settings {
            threshold: theta0,
            confidence: s.confidence,
            max_samples: s.caps[k],
            lo_rounds: s.lo_rounds,
        };
        let (model, inliers) = match (k, model) {
            (0, Model::Essential(e)) => {
                let (m, set) = refit(&EssentialProblem(pairs), &at, *e);
                (Model::Essential(m), set)
            }
            (1, Model::Map(m)) => {
                let (m, set) = refit(&PlaneProblem(pairs), &at, *m);
                (Model::Map(m), set)
            }
            (2, Model::Map(m)) => {
                let (m, set) = refit(&RotationProblem(pairs), &at, *m);
                (Model::Map(m), set)
            }
            (3, Model::Fundamental(m)) => {
                let (m, set) = refit(&FundamentalProblem(data.pixels?), &at, *m);
                (Model::Fundamental(m), set)
            }
            _ => return None,
        };
        (!inliers.is_empty()).then_some(Fit { model, inliers, confident: *confident })
    })
}

fn verify_with(
    candidates: &[CandidateMatch],
    a: &View<'_>,
    b: &View<'_>,
    seed: u64,
    s: &Settings,
    prior: Option<&Models>,
) -> (Verification, Option<Models>) {
    let unresolved = |reason: &str, usable: u32| (unresolved(reason, usable), None);
    let (Some(ca), Some(cb)) = (a.camera, b.camera) else {
        return unresolved("no_calibration_start", 0);
    };
    let perspective = s.perspective && matches!(ca, Camera::Frame(_)) && matches!(cb, Camera::Frame(_));
    let mut pairs = Vec::with_capacity(candidates.len());
    let mut pixels: Vec<PixelPair> = Vec::with_capacity(if perspective { candidates.len() } else { 0 });
    let mut index = Vec::with_capacity(candidates.len());
    for (n, m) in candidates.iter().enumerate() {
        let (Some(pa), Some(pb)) = (a.points.get(m.feature_a as usize), b.points.get(m.feature_b as usize))
        else {
            continue;
        };
        let (Some(oa), Some(ob)) = (observe(ca, pa), observe(cb, pb)) else { continue };
        if perspective {
            // A frame ray behind the camera has no undistorted pixel: not usable for either.
            let (Some(ua), Some(ub)) = (undistorted(ca, &oa.ray), undistorted(cb, &ob.ray)) else {
                continue;
            };
            pixels.push(PixelPair { a: ua, b: ub });
        }
        pairs.push(RayPair { a: oa, b: ob });
        index.push(n);
    }
    let usable = pairs.len() as u32;
    if pairs.len() < s.min_inliers {
        return unresolved("too_few_usable_candidates", usable);
    }
    let pairs = RayPairs::from(pairs);
    let data = Data { rays: &pairs, pixels: perspective.then_some(pixels.as_slice()) };
    let theta0 = s.widest
        * (f64::from(a.width) + f64::from(a.height) + f64::from(b.width) + f64::from(b.height))
        / 4.0;
    let mut fits = match prior {
        None => sampled(&data, theta0, seed, s),
        Some(p) => carried(p, &data, theta0, s),
    };
    // The ladder, against the most inliers of a model at θ₀.
    let most = |fits: &[Option<Fit>; 4]| fits.iter().flatten().map(|f| f.inliers.len()).max();
    let Some(widest) = most(&fits) else {
        return unresolved("no_model", usable);
    };
    let (mut level, mut theta) = (0u32, theta0);
    if widest > s.ladder_above {
        for k in 1..s.ladder_levels {
            let next = theta0 * s.ladder_step.powi(k as i32);
            let tight = tightened(&fits, &data, next, s);
            if 2 * most(&tight).unwrap_or(0) < widest {
                break;
            }
            (fits, level, theta) = (tight, k, next);
        }
    }
    if let Some(f) = fits[0].as_mut()
        && let Model::Essential(e) = f.model
    {
        // From an earlier verification: its E is a start, and no samples are drawn.
        let earlier = match prior.and_then(|p| p.fits[0].as_ref()) {
            Some((Model::Essential(e), _)) => Some(*e),
            _ => None,
        };
        let starts: Vec<Matrix3<f64>> = std::iter::once(e).chain(earlier).collect();
        let draw = prior.is_none().then(|| mix_seed(&[seed, 5]));
        if let Some((e, set)) = essential_at(&pairs, &starts, theta, s, draw) {
            (f.model, f.inliers) = (Model::Essential(e), set);
        }
    }
    let models =
        Models { fits: std::array::from_fn(|k| fits[k].as_ref().map(|f| (f.model.clone(), f.confident))) };
    let sigma = theta / 2.0;
    let mut scores: [Option<f64>; 4] = [None; 4];
    for (k, f) in fits.iter().enumerate() {
        if let Some(f) = f {
            let sq: Vec<Option<f64>> =
                errors(&data, k, &f.model).into_iter().map(|e| e.map(|e| e * e)).collect();
            scores[k] = Some(gric::gric(&sq, sigma, DIMENSIONS[k]));
        }
    }
    // The general fit: E, unless F keeps clearly more inliers and has the lower GRIC.
    let kept = |k: usize| fits[k].as_ref().map_or(0, |f| f.inliers.len()) as f64;
    let general = match (scores[0], scores[3]) {
        (Some(e), Some(f)) if f < e && kept(3) > s.fundamental_gain * kept(0) => 3,
        (None, Some(_)) => 3,
        _ => 0,
    };
    let chosen = match gric::select(scores[general], scores[1], scores[2], pairs.len(), s.margin) {
        Some(gric::Support::General) => general,
        Some(gric::Support::Planar) => 1,
        Some(gric::Support::Rotation) => 2,
        None => return unresolved("no_model", usable),
    };
    // The margin of GRIC grows with √n, so on a pair of few matches it hides the matches off a
    // plane or a rotation: there their own evidence decides.
    let mut chosen = chosen;
    if let Some(limit) = s.false_alarms.filter(|_| widest <= s.ladder_above) {
        if chosen == 2 && stands_beside(&data, &fits, 1, 2, theta, limit) {
            chosen = 1;
        }
        if matches!(chosen, 1 | 2) && stands_beside(&data, &fits, general, chosen, theta, limit) {
            chosen = general;
        }
    }
    let Some(fit) = fits[chosen].take() else {
        return unresolved("no_model", usable);
    };
    let least = if chosen == 2 { s.min_inliers.max(s.min_rotation_inliers) } else { s.min_inliers };
    let by_chance = |limit: f64| {
        let p = chance(&data, &fit.model, theta);
        evidence::log10_false_alarms(pairs.len(), fit.inliers.len(), p, SAMPLES[chosen]) > limit
    };
    if fit.inliers.len() < least || s.false_alarms.is_some_and(by_chance) {
        return unresolved("too_few_inliers", usable);
    }
    let mut fundamental_model = None;
    let (model, sign, poses) = match &fit.model {
        Model::Essential(e) => match essential::relative_pose(e, &pairs, &fit.inliers) {
            Some(p) => (row_major(e), 1.0, vec![pose(&p)]),
            None => return unresolved("no_pose_in_front", usable),
        },
        Model::Fundamental(f) => {
            let projected = essential_of(f, &start_matrix(ca), &start_matrix(cb));
            let own = match fits[0].as_ref().map(|e| &e.model) {
                Some(Model::Essential(e)) => Some(*e),
                _ => None,
            };
            let starts: Vec<Matrix3<f64>> = projected.into_iter().chain(own).collect();
            let seed = mix_seed(&[seed, 4]);
            let Some((e, p)) = essential_on_inliers(&pairs, &fit.inliers, &starts, theta, s, seed) else {
                return unresolved("no_pose_in_front", usable);
            };
            fundamental_model = Some(Box::new(row_major(f)));
            (row_major(&e), 1.0, vec![pose(&p)])
        }
        Model::Map(m) if chosen == 1 => {
            let poses: Vec<Pose> = homography::decompose(m, &pairs, &fit.inliers).iter().map(pose).collect();
            if poses.is_empty() {
                return unresolved("no_admissible_plane_pose", usable);
            }
            (row_major(&m.matrix), m.sign, poses)
        }
        Model::Map(m) => (row_major(&m.matrix), m.sign, Vec::new()),
    };
    // The kept inliers (step 6): the chosen model's at the wider threshold.
    let kept_px = (s.keep * theta0).max(theta);
    let kept: Vec<usize> = if !s.cut {
        (0..pairs.len()).collect()
    } else if kept_px > theta {
        errors(&data, chosen, &fit.model)
            .iter()
            .enumerate()
            .filter(|(_, e)| e.is_some_and(|e| e <= kept_px))
            .map(|(i, _)| i)
            .collect()
    } else {
        fit.inliers
    };
    let inliers: Vec<CandidateMatch> = kept.iter().map(|&i| candidates[index[i]]).collect();
    let verification = Verification {
        outcome: VerifyOutcome::Verified {
            support: KINDS[chosen],
            model,
            sign,
            level,
            threshold_px: theta,
            inlier_threshold_px: kept_px,
            inliers: inliers.len() as u32,
            weak: !fit.confident,
            poses,
            gric: [scores[0], scores[1], scores[2]],
            fundamental: fundamental_model,
            gric_fundamental: scores[3],
            guided: 0,
        },
        inliers,
        usable,
    };
    (verification, Some(models))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{self as descriptor, Tiles};
    use crate::testscene;

    /// Perspective verification (sparse §5.4 rows "Two-view geometry", "Residuals by camera
    /// model"): with a focal start 30 % off, the essential matrix on rays keeps only about half
    /// the matches at the ladder's threshold, while the fundamental matrix on undistorted pixels
    /// (which does not depend on f) keeps them all; GRIC in pixels selects it, and the pair
    /// stores it with the pose of its essential matrix under the start.
    #[test]
    fn a_wrong_focal_start_keeps_its_inliers_through_the_fundamental_matrix() {
        let axis = nalgebra::Unit::new_normalize(nalgebra::Vector3::new(0.3, 1.0, 0.2));
        let turn = nalgebra::Rotation3::from_axis_angle(&axis, 0.5);
        let (a, b) = testscene::moved(300, 0, 11, turn, nalgebra::Vector3::new(-2.0, 0.3, 0.5));
        let candidates = descriptor::search(&a, &b, Tiles::default(), &|| false).unwrap();
        let start = camera(&testscene::start(1.3 * testscene::F)).unwrap();
        let (va, vb) = (testscene::view(&start, &a), testscene::view(&start, &b));
        // Few plane and rotation samples: the scene is general, and the test is about E and F.
        // The inliers at the ladder's threshold (keep 0): wider, E keeps the matches too.
        let s = Settings { caps: [5000, 100, 100, 5000], keep: 0.0, ..Settings::default() };
        let with_f = verify(&candidates, &va, &vb, 3, &s);
        let rays_only = verify(&candidates, &va, &vb, 3, &Settings { perspective: false, ..s });
        let VerifyOutcome::Verified { fundamental, poses, .. } = &with_f.outcome else {
            panic!("{:?}", with_f.outcome)
        };
        assert!(fundamental.is_some() && poses.len() == 1, "{:?}", with_f.outcome);
        assert!(
            with_f.inliers.len() * 100 >= candidates.len() * 95,
            "{} of {}",
            with_f.inliers.len(),
            candidates.len()
        );
        assert!(with_f.inliers.iter().all(|m| m.location_a == m.location_b));
        assert!(
            rays_only.inliers.len() * 10 < with_f.inliers.len() * 8,
            "E alone keeps {} of {}",
            rays_only.inliers.len(),
            with_f.inliers.len()
        );
    }

    /// Small photos of an object on a plain ground (pxc-202wj): 12 true matches are a pair although
    /// they are few, and 150 wrong ones that crowd on a tenth of the image's width are none,
    /// although more than 15 of them always agree with some model.
    #[test]
    fn a_pair_is_judged_by_its_evidence_not_by_a_count() {
        let turn = nalgebra::Rotation3::from_axis_angle(&nalgebra::Vector3::y_axis(), 0.3);
        let (a, b) = testscene::moved(150, 0, 5, turn, nalgebra::Vector3::new(-3.0, 0.3, 0.5));
        let matched = |pairs: &mut dyn Iterator<Item = (u32, u32)>| -> Vec<CandidateMatch> {
            pairs
                .map(|(i, j)| CandidateMatch {
                    location_a: i,
                    location_b: j,
                    feature_a: i,
                    feature_b: j,
                    d1: 0,
                    d2_a: 1,
                    d2_b: 1,
                })
                .collect()
        };
        let start = camera(&testscene::start(testscene::F)).unwrap();
        // Few samples: the 12 matches need no more, and the wrong ones agree in any.
        let s = Settings { caps: [100; 4], min_inliers: 8, false_alarms: Some(-3.0), ..Settings::default() };
        let few = matched(&mut (0..12).map(|k| (k, k)));
        let wrong = matched(&mut (0..150).map(|k| (k, (k + 70) % 150)));
        let (mut small_a, mut small_b) = (a.clone(), b.clone());
        for k in small_a.keypoints.iter_mut().chain(&mut small_b.keypoints) {
            (k.x, k.y) = (800.0 + 0.1 * (k.x - 800.0), 600.0 + 0.1 * (k.y - 600.0));
        }
        for seed in 1..=4 {
            let v = verify(&few, &testscene::view(&start, &a), &testscene::view(&start, &b), seed, &s);
            assert!(matches!(v.outcome, VerifyOutcome::Verified { .. }), "seed {seed}: {:?}", v.outcome);
            let (va, vb) = (testscene::view(&start, &small_a), testscene::view(&start, &small_b));
            let v = verify(&wrong, &va, &vb, seed, &s);
            assert!(!matches!(v.outcome, VerifyOutcome::Verified { .. }), "seed {seed}: {:?}", v.outcome);
            let counted = Settings { min_inliers: 15, false_alarms: None, ..s };
            let v = verify(&wrong, &va, &vb, seed, &counted);
            assert!(matches!(v.outcome, VerifyOutcome::Verified { .. }), "seed {seed}: no trap");
        }
    }

    /// The essential matrix of a pair with a narrow field of view (f = 2.5 × width, as long phone
    /// lenses) does not depend on the seed (pxc-unmu). Many different E hold every match within
    /// θ₀ there, and the fit at θ* started from any of them: on such a scene the seeds 1 to 4
    /// kept 267, 282 and 300 matches at three ladder levels, and the fourth gave the support to F
    /// with the right start. Nor does the pose that F's inliers give when F has the support: the
    /// pose of `K_bᵀ F K_a` on the nearest essential matrix fitted none of the 300 inliers at θ*
    /// (pxc-d2hb).
    #[test]
    fn a_narrow_field_of_view_gives_one_essential_matrix_on_every_seed() {
        let axis = nalgebra::Unit::new_normalize(nalgebra::Vector3::new(0.1, 1.0, 0.1));
        let turn = nalgebra::Rotation3::from_axis_angle(&axis, 0.1);
        let f = 4000.0;
        let (a, b) = testscene::moved_with(300, 0, 2, f, turn, nalgebra::Vector3::new(-1.0, 0.3, 0.5));
        let candidates: Vec<CandidateMatch> = (0..a.keypoints.len() as u32)
            .map(|k| CandidateMatch {
                location_a: k,
                location_b: k,
                feature_a: k,
                feature_b: k,
                d1: 0,
                d2_a: 1,
                d2_b: 1,
            })
            .collect();
        let start = camera(&testscene::start(f)).unwrap();
        let (va, vb) = (testscene::view(&start, &a), testscene::view(&start, &b));
        // Few plane and rotation samples: the scene is general. The inliers at θ* (keep 0).
        let s = Settings { caps: [5000, 100, 100, 5000], keep: 0.0, ..Settings::default() };
        let mut first: Option<Pose> = None;
        let mut theta = 0.0;
        for seed in 1..=4 {
            let v = verify(&candidates, &va, &vb, seed, &s);
            let VerifyOutcome::Verified { fundamental, poses, threshold_px, .. } = &v.outcome else {
                panic!("{:?}", v.outcome)
            };
            assert!(fundamental.is_none() && poses.len() == 1, "seed {seed}: {:?}", v.outcome);
            assert!(v.inliers.len() >= 290, "seed {seed} keeps {} of 300", v.inliers.len());
            let one = first.get_or_insert(poses[0]);
            let turn = one.rotation.angle_to(&poses[0].rotation).to_degrees();
            let shift = one.translation.angle(&poses[0].translation).to_degrees();
            assert!(turn < 0.01 && shift < 0.1, "seed {seed}: {turn}° and {shift}° from seed 1");
            theta = *threshold_px;
        }
        // The pose of F's inliers, from the projected F and three samples.
        let observed = |v: &View<'_>| -> Vec<RayObservation> {
            v.points.iter().map(|p| observe(&start, p).unwrap()).collect()
        };
        let pairs: Vec<RayPair> =
            observed(&va).into_iter().zip(observed(&vb)).map(|(a, b)| RayPair { a, b }).collect();
        let pairs = RayPairs::from(pairs);
        let pixel = |o: &RayObservation| undistorted(&start, &o.ray).unwrap();
        let pixels: Vec<PixelPair> =
            pairs.iter().map(|p| PixelPair { a: pixel(&p.a), b: pixel(&p.b) }).collect();
        let all: Vec<usize> = (0..pairs.len()).collect();
        let k = start_matrix(&start);
        let projected = essential_of(&fundamental::eight_point(&pixels, &all).unwrap(), &k, &k).unwrap();
        let few = Settings { caps: [3, 0, 0, 0], ..s };
        let (_, p) = essential_on_inliers(&pairs, &all, &[projected], theta, &few, 2).unwrap();
        let e = p.translation.cross_matrix() * p.rotation;
        let fits = ransac::inliers(&EssentialProblem(&pairs), &e, theta).len();
        assert!(fits >= 285, "the pose fits {fits} of 300 inliers");

        // The guided pass's verification from the first's models (pxc-2vn0): it draws no samples,
        // yet on every seed of a first verification of half the matches it lands on the pose of
        // a verification of all of them from samples.
        let mut all = verify(&candidates, &va, &vb, 1, &s);
        let VerifyOutcome::Verified { poses, .. } = &mut all.outcome else { panic!("{:?}", all.outcome) };
        let fresh = poses[0];
        for seed in 1..=4 {
            let (half, models) = verify_models(&candidates[..150], &va, &vb, seed, &s);
            assert!(
                matches!(half.outcome, VerifyOutcome::Verified { .. }),
                "seed {seed}: {:?}",
                half.outcome
            );
            let (v, _) = verify_from(&candidates, &va, &vb, seed, &s, &models.unwrap());
            let VerifyOutcome::Verified { fundamental, poses, .. } = &v.outcome else {
                panic!("seed {seed}: {:?}", v.outcome)
            };
            assert!(fundamental.is_none() && poses.len() == 1, "seed {seed}: {:?}", v.outcome);
            assert!(v.inliers.len() >= 290, "seed {seed} keeps {} of 300", v.inliers.len());
            let turn = fresh.rotation.angle_to(&poses[0].rotation).to_degrees();
            let shift = fresh.translation.angle(&poses[0].translation).to_degrees();
            assert!(turn < 0.01 && shift < 0.1, "seed {seed}: {turn}° and {shift}° from the sampled fit");
        }
    }

    /// The verification again after a calibration change (sparse §5.5; pxc-8ck2): a strong lens
    /// that the start leaves out (no distortion, a focal length 20 % short, as gopro-415's start
    /// against its adjusted calibration) moves the outer field tens of pixels off the start's rays, so the verification with the start loses those matches; verified again from the
    /// adjusted relative pose with the adjusted calibration (the lens's distortion), it keeps them.
    /// A verification that still used the start calibration would keep what the start kept. The
    /// outer field: over 450 px from the centre (the scene fills about 600 px on each side).
    #[test]
    fn a_pair_verified_again_with_the_adjusted_lens_gains_the_outer_field() {
        let turn = nalgebra::Rotation3::from_axis_angle(&nalgebra::Vector3::y_axis(), 0.25);
        let shift = nalgebra::Vector3::new(-2.0, 1.5, 0.3);
        let (mut a, mut b) = testscene::moved(400, 0, 9, turn, shift);
        // The scene's pinhole, through which the key points are made.
        let pinhole = camera(&testscene::start(testscene::F)).unwrap();
        // The start of the match stage: a focal length 20 % short, no distortion.
        let start = camera(&testscene::start(0.8 * testscene::F)).unwrap();
        let lens = Camera::new(
            Default::default(),
            testscene::WIDTH,
            testscene::HEIGHT,
            parallaxcraft_types::sensor::FrameTerms { k1: -0.2, ..testscene::start(testscene::F).terms },
        )
        .unwrap();
        // The key points through the lens: the pinhole pixel's ray, projected with distortion.
        for p in a.keypoints.iter_mut().chain(b.keypoints.iter_mut()) {
            let ray = pinhole.back_project(&Vector2::new(f64::from(p.x), f64::from(p.y))).unwrap();
            let q = lens.project(&ray.direction.into_inner()).valid_pixel().unwrap();
            (p.x, p.y) = (q.x as f32, q.y as f32);
        }
        let candidates: Vec<CandidateMatch> = (0..a.keypoints.len() as u32)
            .map(|k| CandidateMatch {
                location_a: k,
                location_b: k,
                feature_a: k,
                feature_b: k,
                d1: 0,
                d2_a: 1,
                d2_b: 1,
            })
            .collect();
        let pose = Pose { rotation: UnitQuaternion::from_rotation_matrix(&turn), translation: shift };
        let prior = Models::of_pose(&pose).unwrap();
        let s = Settings::default();
        let outer = |v: &Verification| {
            v.inliers
                .iter()
                .filter(|m| {
                    let k = a.keypoints[m.feature_a as usize];
                    let (dx, dy) = (f64::from(k.x) - 800.0, f64::from(k.y) - 600.0);
                    (dx * dx + dy * dy).sqrt() > 450.0
                })
                .count()
        };
        let all_outer = outer(&Verification {
            outcome: VerifyOutcome::Unresolved { reason: String::new() },
            inliers: candidates.clone(),
            usable: 0,
        });
        let (with_start, _) = verify_from(
            &candidates,
            &testscene::view(&start, &a),
            &testscene::view(&start, &b),
            1,
            &s,
            &prior,
        );
        let (with_lens, _) =
            verify_from(&candidates, &testscene::view(&lens, &a), &testscene::view(&lens, &b), 1, &s, &prior);
        assert!(matches!(with_lens.outcome, VerifyOutcome::Verified { .. }), "{:?}", with_lens.outcome);
        assert!(
            with_lens.inliers.len() * 100 >= candidates.len() * 98,
            "{} of {}",
            with_lens.inliers.len(),
            candidates.len()
        );
        assert!(
            all_outer >= 20 && outer(&with_lens) * 100 >= all_outer * 95,
            "{} of {all_outer}",
            outer(&with_lens)
        );
        // The start: 336 of 400, 20 of 37 in the outer field.
        assert!(
            outer(&with_start) * 4 < all_outer * 3 && with_start.inliers.len() * 10 < candidates.len() * 9,
            "the start keeps {} of {} ({} of {all_outer} outer)",
            with_start.inliers.len(),
            candidates.len(),
            outer(&with_start)
        );
    }

    /// The kept inliers (pxc-4eap): lens distortion that the start leaves out moves true matches
    /// at the edge of the image a few pixels off the model; the ladder's θ* fits the centre and
    /// cut them (on `phone-28` it kept 57 % of the reference's own matches). The kept threshold
    /// holds them, while θ* still sets the model, the pose and the minimum count.
    #[test]
    fn unmodelled_distortion_keeps_the_true_matches_at_the_edge() {
        let turn = nalgebra::Rotation3::from_axis_angle(&nalgebra::Vector3::y_axis(), 0.3);
        let (mut a, mut b) = testscene::moved(300, 0, 5, turn, nalgebra::Vector3::new(-3.0, 1.5, 0.5));
        // Barrel distortion the pinhole start does not know: up to 30 px in the corners.
        let (cx, cy) = (f64::from(testscene::WIDTH) / 2.0, f64::from(testscene::HEIGHT) / 2.0);
        let r_max2 = cx * cx + cy * cy;
        for p in a.keypoints.iter_mut().chain(b.keypoints.iter_mut()) {
            let (dx, dy) = (f64::from(p.x) - cx, f64::from(p.y) - cy);
            let r2 = (dx * dx + dy * dy) / r_max2;
            let shrink = 1.0 - 30.0 / r_max2.sqrt() * r2;
            (p.x, p.y) = ((cx + dx * shrink) as f32, (cy + dy * shrink) as f32);
        }
        let candidates = descriptor::search(&a, &b, Tiles::default(), &|| false).unwrap();
        let start = camera(&testscene::start(testscene::F)).unwrap();
        let (va, vb) = (testscene::view(&start, &a), testscene::view(&start, &b));
        let s = Settings { caps: [5000, 100, 100, 5000], ..Settings::default() };
        let ladder = verify(&candidates, &va, &vb, 3, &Settings { keep: 0.0, ..s });
        let kept = verify(&candidates, &va, &vb, 3, &Settings { keep: 1.0, ..s });
        let outcome = |v: &Verification| match &v.outcome {
            VerifyOutcome::Verified { level, threshold_px, inlier_threshold_px, poses, .. } => {
                (*level, *threshold_px, *inlier_threshold_px, poses.clone())
            }
            other => panic!("{other:?}"),
        };
        let (level, theta, kept_px, poses) = outcome(&kept);
        assert!(level > 0 && (kept_px - 5.6).abs() < 1e-9 && theta < kept_px, "{:?}", kept.outcome);
        // The same model and pose: only the kept set differs.
        assert_eq!((level, theta, poses), {
            let (l, t, k, p) = outcome(&ladder);
            assert_eq!(k, t);
            (l, t, p)
        });
        let true_matches = candidates.iter().filter(|m| m.location_a == m.location_b).count();
        assert!(kept.inliers.iter().all(|m| m.location_a == m.location_b));
        assert!(kept.inliers.len() * 100 >= true_matches * 98, "{} of {true_matches}", kept.inliers.len());
        assert!(
            ladder.inliers.len() * 100 < kept.inliers.len() * 95,
            "θ* keeps {} of {}",
            ladder.inliers.len(),
            kept.inliers.len()
        );
    }
}
