//! The focal-start search of one sensor with no usable focal length (plans/fv/sparse.md §5.1
//! "Start values", rule (3), and "Frame or fisheye for wide lenses"; §5.4 "Calibration-start
//! sequence", step 3). A pure function of the stored candidate matches of the sensor's K pairs
//! and the starts of the other sensors; it writes nothing.
//!
//! 1. Candidates: diagonal fields of view α on a coarse grid per model ([`FocalSettings`]); when
//!    the best candidate of a model is at an end of its grid, the grid grows in the same steps
//!    while α stays in the model's domain (frame: below 180°; fisheye: up to twice the default
//!    maximum field angle of a fisheye calibration, [`FISHEYE_DEFAULT_MAX_FIELD_ANGLE`]). Then
//!    the best is refined in the smaller step on both sides, short of the coarse neighbours;
//!    each refined candidate has its own fits, and a score is never interpolated.
//! 2. The candidate camera: f from the model's own projection of the reference radius r_d (the
//!    half diagonal of the image, or the radius of the image circle when one is given):
//!    f = r_d ÷ tan(α/2) for the frame model, f = r_d ÷ (α/2) for the fisheye model (Kannala and
//!    Brandt 2006, equidistant), the principal point at the centre of the image or the circle,
//!    no distortion.
//! 3. The score of a candidate: the matches of each pair become rays through it and a five-point
//!    essential matrix is fitted in LO-RANSAC ([`verify::verify`] with the homography and
//!    rotation fits off; Nistér 2004, Chum et al. 2003) at the widest threshold only: one pixel
//!    threshold for every candidate, no ladder, so a ladder level never changes the ranking. The
//!    pair adds its inliers when the fit verifies. The seed of a pair is the search seed mixed
//!    with the pair's index, the same for every candidate, so candidates differ only by f.
//! 4. A pair whose best fit is a plane or a pure rotation gives no score. Each pair with inliers
//!    is verified in full (essential matrix, ray homography, rotation, GRIC; Torr 1998, with the
//!    check caps) once per tested model, at its own best coarse candidate of the model. The verification with the
//!    most inliers over the models gives the pair's best fit (a tie goes to a plane or a
//!    rotation); when that is not general support, the pair adds nothing to any model, else it
//!    adds to each model whose own verification found general support. A plane and a pure
//!    rotation give a homography between the rays of every f of the frame model, so the check
//!    does not need the exact f; and across the models, because the wrong model bends the rays
//!    of a rotation until an essential matrix fits part of them better than a homography. The
//!    full verification of every candidate would give the same rule at many times the cost (the
//!    homography and rotation fits run to their sample caps on a general scene).
//! 5. The cap of a pair: its candidates are thinned evenly to at most `n_cap` before the fits,
//!    so a pair adds at most `n_cap` and one rich pair cannot decide the sensor alone. Our
//!    choice over the plan's min(inliers, n_cap) on all candidates: on a pair with many more
//!    candidates than n_cap, every f near the peak would add the same n_cap, a flat top that
//!    hides the peak; thinning keeps the cap and the slope, and bounds the work of a fit.
//! 6. The best candidate of a model: around the highest score, the neighbours within the tie
//!    share of it count as equal (RANSAC moves an inlier count by one or two), and the middle
//!    of that run is the best (the lower of two), so a flat top gives its centre. The best over
//!    the models gives the model (a tie keeps the model listed first), and the other model's
//!    best is reported. The caller tests only the recorded model when the user or a full start
//!    calibration set it.
//! 7. The result: no pair scored for any candidate: "no focal length". A candidate within the
//!    margin of the highest score that is not in its peak (the run of neighbouring candidates
//!    within the margin), or a peak wider than the stated width: "focal length not determined",
//!    with the best candidate still the start. Else fewer scoring pairs than stated at the best
//!    candidate: a weak start; else a start.
//! 8. Planar pairs: when the pairs above give no plain start, or fewer pairs score than are planar,
//!    the pairs whose best fit is a plane are tried together. A planar pair says nothing about f;
//!    one plane in several views does ([`crate::focal_plane`]). Three views are not enough here:
//!    with k1 free they give as many equations as unknowns, so nothing checks the result. Each
//!    candidate of the same grids, grown the same way and refined in its own smaller steps, gets an
//!    adjustment of the views of the plane, and the lowest cost is the best. It is a start only
//!    when the views fix f: the candidates whose cost is within the stated tolerance of the lowest
//!    are neighbours and span at most the stated width, the best is not at the end of the domain,
//!    the plane explains the stated share of the pairs' own homographies, and the view centres are
//!    apart (a pure rotation has homographies too, and stays "no focal length"). Else the result of
//!    steps 1 to 7 stays: a plane that does not fix f gives no start of its own, and a start from
//!    fewer pairs than are planar becomes "focal length not determined" (a fisheye candidate can
//!    bend the rays of a few planar pairs until they look general). The model listed first stays
//!    unless the other is better by the margin: with its k1 a fisheye model follows a common frame
//!    lens closely.
//!
//! Bounded work: per model at most the coarse grid (13 with the stated values), its growth
//! (frame: 3 below and 1 above; fisheye: 9 below and 2 above, of which one direction runs), and
//! the refinement (8): at most 24 frame and 30 fisheye candidates, so at most 54 × K = 1,080
//! essential-matrix fits and 2 × K = 40 full verifications for K = 20 and both models, each
//! bounded by the sample caps of verification. [`FocalResult::fits`] counts them. The planar step
//! adds at most one adjustment per candidate, of at most 2 × K views. The fits of a
//! batch (a coarse grid, its checks, a growth step, the refinement) run in parallel and are
//! collected in order, so the result does not depend on the threads.

use nalgebra::Vector2;
use parallaxcraft_artifact::matches::{CandidateMatch, KeyPoint, SupportKind, VerifyOutcome};
use parallaxcraft_camera::{Camera, CameraModel, CoverTarget, FISHEYE_DEFAULT_MAX_FIELD_ANGLE};
use parallaxcraft_geometry::sample::mix_seed;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};
use rayon::prelude::*;

use crate::focal_plane::{self, PlaneFit, PlanePair, PlaneSettings};
use crate::verify::{self, View};

/// The kernel id of the CPU focal-start search (plans/fv/platform.md §3.6).
pub const KERNEL_ID: &str = "c2.focal.fov";
/// Its version: raised when the search, its candidates, or its stated values change.
/// 2 (pxc-yu7y): planar pairs give a start together (step 8).
pub const KERNEL_VERSION: u32 = 2;

/// The stated count K of pairs of a sensor (Proposal: 20).
pub const PAIRS: usize = 20;

/// The stated values of the search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocalSettings {
    /// The pairs of a sensor, at most (K).
    pub pairs: usize,
    /// The first and last coarse candidate of the frame model, degrees (diagonal field).
    pub frame: [f64; 2],
    /// The first and last coarse candidate of the fisheye model, degrees.
    pub fisheye: [f64; 2],
    /// The coarse step, degrees.
    pub step: f64,
    /// The step of the refinement around the best candidate, degrees.
    pub refine_step: f64,
    /// The candidates of a pair, at most (thinned evenly): the most a pair adds to a score.
    pub n_cap: usize,
    /// Scoring pairs at the best candidate of a start that is not weak, at least.
    pub min_pairs: u32,
    /// The share of the highest score within which neighbouring candidates count as equal.
    pub tie: f64,
    /// The share of the highest score within which a candidate belongs to a peak.
    pub margin: f64,
    /// The widest peak of a determined focal length, degrees.
    pub max_width: f64,
    /// The verification: the widest threshold, one level. The score uses its essential-matrix
    /// fit alone; the support check of a pair uses all of it with `check_caps`.
    pub verify: verify::Settings,
    /// The sample caps of E, H and R in the support check of a pair.
    pub check_caps: [u32; 3],
    /// The views, the widest peak (degrees), the cost above the lowest within which a candidate
    /// belongs to the peak (in variances of the noise, and at least `margin` of the lowest cost),
    /// the share of the pairs' own inliers, and the distance of the view centres ÷ the distance
    /// of the plane, of a start from planar pairs (step 8).
    pub plane_views: u32,
    pub plane_width: f64,
    pub plane_tolerance: f64,
    pub plane_share: f64,
    pub plane_baseline: f64,
    /// The steps of its refinements, degrees, each around the best so far: the cost of a plane is
    /// so sharp that on the 2° grid the model whose grid lies nearer to f would win.
    pub plane_steps: [f64; 3],
    pub plane: PlaneSettings,
}

impl Default for FocalSettings {
    /// Proposals: K = 20; frame 40° to 160° and fisheye 100° to 220° in steps of 10°, refined
    /// by 2° (sparse §5.1). Ours: n_cap 500 (a real pair keeps hundreds of candidates and a fit
    /// of 500 still costs little), 3 scoring pairs, a tie of 1 % (above the one or two inliers
    /// RANSAC moves on a pair of a hundred), a margin of 5 % (the inliers of the neighbouring
    /// coarse candidates of a wide lens fall further), a peak of at most 40° (four coarse
    /// steps: a wider top is no measurement of f), and check caps of 5,000, 500 and 200: a plane
    /// or a rotation that is a pair's best fit holds a large share of its matches, and the
    /// four-point fit at 50 % and the two-point fit at 30 % reach the confidence of 0.999 within
    /// 108 and 73 samples; on a general scene a lower cap only lowers the homography and
    /// rotation fits, which lose to the essential matrix anyway.
    fn default() -> Self {
        Self {
            pairs: PAIRS,
            frame: [40.0, 160.0],
            fisheye: [100.0, 220.0],
            step: 10.0,
            refine_step: 2.0,
            n_cap: 500,
            min_pairs: 3,
            tie: 0.01,
            margin: 0.05,
            max_width: 40.0,
            // On rays only: the fundamental matrix does not depend on f, so it tells nothing
            // about a candidate. The plane and rotation caps of its checks are its own
            // (`check_caps`), not tied to the general fit.
            verify: verify::Settings {
                ladder_levels: 1,
                perspective: false,
                degenerate_share: 0.0,
                ..verify::Settings::default()
            },
            check_caps: [5000, 500, 200],
            plane_views: 4,
            plane_width: 20.0,
            plane_tolerance: 25.0,
            plane_share: 0.5,
            plane_baseline: 0.1,
            plane_steps: [2.0, 0.5, 0.125],
            plane: PlaneSettings::default(),
        }
    }
}

/// One image of a pair.
#[derive(Clone, Copy, Debug)]
pub enum Side<'a> {
    /// On the searched sensor: verified through the candidate calibration.
    Searched,
    /// On another sensor, with its usable start.
    Known(&'a Camera),
}

/// One of the K pairs: its stored candidate matches and the key points of its images by feature
/// id (in the stored image of each).
#[derive(Clone, Copy, Debug)]
pub struct FocalPair<'a> {
    pub candidates: &'a [CandidateMatch],
    pub a: &'a [KeyPoint],
    pub b: &'a [KeyPoint],
    pub side_a: Side<'a>,
    pub side_b: Side<'a>,
    /// Which image a and b are: any number that only the pairs of the same image share.
    pub images: [u32; 2],
}

/// The input of the search of one sensor.
#[derive(Clone, Copy, Debug)]
pub struct FocalSearch<'a> {
    /// The stored image size of the sensor.
    pub width: u32,
    pub height: u32,
    /// The fitted image circle of a circular fisheye sensor: its centre in the pixel frame and
    /// its radius, pixels.
    pub circle: Option<([f64; 2], f64)>,
    /// The models to test, the default first (it keeps a tie).
    pub models: &'a [CameraModelKind],
    /// The K pairs, the most candidate matches first ([`choose_pairs`]); pairs past K and pairs
    /// with no image on the sensor are not used.
    pub pairs: &'a [FocalPair<'a>],
    pub seed: u64,
}

/// The state of the sensor's start after the search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocalState {
    /// A start value.
    Start,
    /// A start from fewer scoring pairs than stated; still a start value.
    Weak,
    /// "Focal length not determined": a second peak or a wide peak. The best candidate is the
    /// start, verification then uses the widest threshold, and f stays free.
    NotDetermined,
    /// No pair gave a score: the sensor keeps "no focal length".
    NoFocalLength,
}

/// One scored candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub model: CameraModelKind,
    /// The diagonal field of view (across the circle when one is given), degrees.
    pub fov_deg: f64,
    /// The y focal length, pixels.
    pub f: f64,
    /// The sum over the pairs of their inliers.
    pub score: u64,
    /// The pairs that gave a score.
    pub pairs: u32,
}

/// The result of the search: one start record of the sensor.
#[derive(Clone, Debug, PartialEq)]
pub struct FocalResult {
    pub state: FocalState,
    /// The best candidate over the tested models; none with "no focal length".
    pub start: Option<Candidate>,
    /// The start terms: f, and the principal point at the centre of the image or its circle.
    pub terms: Option<FrameTerms>,
    /// The best candidate of the other tested model, for the report.
    pub other: Option<Candidate>,
    /// Why the state is not a plain start (empty for a start).
    pub reason: String,
    /// Every scored candidate, by model in the order tested, then by field of view.
    pub candidates: Vec<Candidate>,
    /// The pairs (indices into the input) that had inliers under a model but give it no score:
    /// their best fit over the models is a plane, a pure rotation or no geometry, or their own
    /// full verification under the model found no general support.
    pub excluded: Vec<(CameraModelKind, usize)>,
    /// The verifications run: essential-matrix fits and full verifications.
    pub fits: u32,
}

/// The pairs a search uses: the `k` with the most candidate matches, ties by the lower pair
/// key; `pairs` holds the key and the candidate count of each eligible pair (both images on the
/// sensor, or the other image on a sensor with a usable start). Indices into `pairs`, in the
/// order of choice.
pub fn choose_pairs<K: Ord>(pairs: &[(K, usize)], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    order.sort_by(|&i, &j| pairs[j].1.cmp(&pairs[i].1).then(pairs[i].0.cmp(&pairs[j].0)));
    order.truncate(k);
    order
}

/// Whether `alpha` (degrees) is in the domain of the model's start calibration.
fn in_domain(model: CameraModelKind, alpha: f64) -> bool {
    match model {
        CameraModelKind::Frame => alpha > 0.0 && alpha < 180.0,
        CameraModelKind::Fisheye => {
            alpha > 0.0 && alpha <= 2.0 * FISHEYE_DEFAULT_MAX_FIELD_ANGLE.to_degrees()
        }
    }
}

/// The highest key of a sequence, ties to the middle one.
fn best_by<T>(list: &[T], key: impl Fn(&T) -> u64) -> Option<usize> {
    let top = list.iter().map(&key).max()?;
    let tied: Vec<usize> = (0..list.len()).filter(|&i| key(&list[i]) == top).collect();
    tied.get((tied.len().saturating_sub(1)) / 2).copied()
}

/// The run of neighbours around index `at` of a sequence whose scores are at least `floor`.
fn run_around(list: &[Candidate], at: usize, floor: f64) -> (usize, usize) {
    let (mut lo, mut hi) = (at, at);
    while lo > 0 && list[lo - 1].score as f64 >= floor {
        lo -= 1;
    }
    while hi + 1 < list.len() && list[hi + 1].score as f64 >= floor {
        hi += 1;
    }
    (lo, hi)
}

/// The peak of a sequence ordered by α with a score: the index of the highest score, the run of
/// neighbours within `tie` of it, and the middle of that run (the best candidate).
struct Peak {
    top: usize,
    lo: usize,
    hi: usize,
    best: usize,
}

fn peak(list: &[Candidate], tie: f64) -> Option<Peak> {
    let top = best_by(list, |c| c.score).filter(|&t| list[t].score > 0)?;
    let (lo, hi) = run_around(list, top, (1.0 - tie) * list[top].score as f64);
    Some(Peak { top, lo, hi, best: lo + (hi - lo) / 2 })
}

/// The view of one image of a pair: the candidate camera on the searched sensor (of `size`).
fn view<'v>(side: Side<'v>, candidate: &'v Camera, points: &'v [KeyPoint], size: (u32, u32)) -> View<'v> {
    match side {
        Side::Searched => View { camera: Some(candidate), points, width: size.0, height: size.1 },
        Side::Known(c) => {
            let (width, height) = c.size();
            View { camera: Some(c), points, width, height }
        }
    }
}

/// A pair ready for the fits: its thinned candidates.
struct Prepared<'a> {
    index: usize,
    pair: &'a FocalPair<'a>,
    candidates: Vec<CandidateMatch>,
}

/// The fits of one candidate: the inliers of each pair's essential matrix (none: not fitted or
/// not verified).
struct Row {
    alpha: f64,
    f: f64,
    inliers: Vec<Option<u32>>,
}

struct Scorer<'a> {
    input: &'a FocalSearch<'a>,
    s: &'a FocalSettings,
    pairs: Vec<Prepared<'a>>,
    /// The reference radius, and the principal-point terms with the cover target.
    radius: f64,
    centre: [f64; 2],
    target: CoverTarget,
    fits: u32,
}

impl Scorer<'_> {
    fn focal(&self, model: CameraModelKind, alpha: f64) -> f64 {
        let half = alpha.to_radians() / 2.0;
        match model {
            CameraModelKind::Frame => self.radius / half.tan(),
            CameraModelKind::Fisheye => self.radius / half,
        }
    }

    fn terms(&self, f: f64) -> FrameTerms {
        FrameTerms { f, cx: self.centre[0], cy: self.centre[1], ..FrameTerms::default() }
    }

    fn camera(&self, model: CameraModelKind, f: f64) -> Option<Camera> {
        Camera::with_cover_target(model, self.input.width, self.input.height, self.terms(f), self.target).ok()
    }

    /// The support and inliers of pair `j` through `camera`, when it verifies.
    fn fit(&self, camera: &Camera, j: usize, settings: &verify::Settings) -> Option<(SupportKind, u32)> {
        let p = &self.pairs[j];
        let size = (self.input.width, self.input.height);
        let va = view(p.pair.side_a, camera, p.pair.a, size);
        let vb = view(p.pair.side_b, camera, p.pair.b, size);
        let seed = mix_seed(&[self.input.seed, p.index as u64]);
        match verify::verify(&p.candidates, &va, &vb, seed, settings).outcome {
            VerifyOutcome::Verified { support, inliers, .. } => Some((support, inliers)),
            VerifyOutcome::Unresolved { .. } => None,
        }
    }

    /// The essential-matrix fits of the active pairs at each α, in parallel, in order.
    fn rows(&mut self, model: CameraModelKind, alphas: &[f64], active: &[bool]) -> Vec<Row> {
        let essential = verify::Settings { caps: [self.s.verify.caps[0], 0, 0, 0], ..self.s.verify };
        let cameras: Vec<(f64, f64, Option<Camera>)> = alphas
            .iter()
            .map(|&alpha| {
                let f = self.focal(model, alpha);
                (alpha, f, self.camera(model, f))
            })
            .collect();
        let jobs: Vec<(usize, usize)> = cameras
            .iter()
            .enumerate()
            .filter(|(_, c)| c.2.is_some())
            .flat_map(|(c, _)| (0..self.pairs.len()).filter(|&j| active[j]).map(move |j| (c, j)))
            .collect();
        let this = &*self;
        let results: Vec<Option<u32>> = jobs
            .par_iter()
            .map(|&(c, j)| {
                let camera = cameras[c].2.as_ref()?;
                this.fit(camera, j, &essential).filter(|f| f.0 == SupportKind::General).map(|f| f.1)
            })
            .collect();
        self.fits += jobs.len() as u32;
        let mut rows: Vec<Row> = cameras
            .iter()
            .map(|&(alpha, f, _)| Row { alpha, f, inliers: vec![None; self.pairs.len()] })
            .collect();
        for (&(c, j), r) in jobs.iter().zip(results) {
            rows[c].inliers[j] = r;
        }
        rows
    }

    /// The coarse grid of a model.
    fn coarse(&mut self, model: CameraModelKind) -> Vec<Row> {
        let s = *self.s;
        let [first, last] = match model {
            CameraModelKind::Frame => s.frame,
            CameraModelKind::Fisheye => s.fisheye,
        };
        if !(s.step > 0.0 && last >= first) {
            return Vec::new();
        }
        let steps = ((last - first) / s.step).round() as i64;
        let alphas: Vec<f64> =
            (0..=steps).map(|k| first + k as f64 * s.step).filter(|&a| in_domain(model, a)).collect();
        let all = vec![true; self.pairs.len()];
        self.rows(model, &alphas, &all)
    }

    /// The full verification of each pair with inliers on the grid, at its own best candidate.
    fn checks(&mut self, model: CameraModelKind, rows: &[Row]) -> Vec<Option<(SupportKind, u32)>> {
        let at: Vec<Option<f64>> = (0..self.pairs.len())
            .map(|j| {
                let own = best_by(rows, |r| u64::from(r.inliers[j].unwrap_or(0)))?;
                rows[own].inliers[j].is_some_and(|n| n > 0).then_some(rows[own].f)
            })
            .collect();
        let [e, h, r] = self.s.check_caps;
        let full = verify::Settings { caps: [e, h, r, 0], ..self.s.verify };
        let this = &*self;
        let checks: Vec<Option<(SupportKind, u32)>> = at
            .par_iter()
            .enumerate()
            .map(|(j, f)| {
                let camera = this.camera(model, (*f)?)?;
                this.fit(&camera, j, &full)
            })
            .collect();
        self.fits += at.iter().filter(|f| f.is_some()).count() as u32;
        checks
    }

    /// The candidate of a row: the capped inliers of the active pairs.
    fn candidate(&self, model: CameraModelKind, row: &Row, active: &[bool]) -> Candidate {
        let mut c = Candidate { model, fov_deg: row.alpha, f: row.f, score: 0, pairs: 0 };
        for (n, _) in row.inliers.iter().zip(active).filter(|(_, a)| **a) {
            if let Some(n) = n {
                c.score += u64::from(*n).min(self.s.n_cap as u64);
                c.pairs += 1;
            }
        }
        c
    }

    /// The growth and refinement of a model's grid with its active pairs: the scored sequence,
    /// ordered by α.
    fn finish(&mut self, model: CameraModelKind, mut rows: Vec<Row>, active: &[bool]) -> Vec<Candidate> {
        let s = *self.s;
        let score = |this: &Self, rows: &[Row]| -> Vec<Candidate> {
            rows.iter().map(|r| this.candidate(model, r, active)).collect()
        };
        // Growth at an end, while the peak reaches it.
        loop {
            let list = score(self, &rows);
            let Some(p) = peak(&list, s.tie) else { break };
            let (low, high) = (list[0].fov_deg - s.step, list[list.len() - 1].fov_deg + s.step);
            if p.lo == 0 && in_domain(model, low) {
                let row = self.rows(model, &[low], active);
                rows.splice(0..0, row);
            } else if p.hi == list.len() - 1 && in_domain(model, high) {
                let row = self.rows(model, &[high], active);
                rows.extend(row);
            } else {
                break;
            }
        }
        // Refinement around the best, short of its coarse neighbours.
        let list = score(self, &rows);
        if let Some(p) = peak(&list, s.tie)
            && s.refine_step > 0.0
        {
            let centre = list[p.best].fov_deg;
            let mut fine = Vec::new();
            let mut k = 1;
            while (k as f64) * s.refine_step < s.step - 1e-9 {
                for alpha in [centre - k as f64 * s.refine_step, centre + k as f64 * s.refine_step] {
                    if in_domain(model, alpha) && !rows.iter().any(|r| (r.alpha - alpha).abs() < 1e-9) {
                        fine.push(alpha);
                    }
                }
                k += 1;
            }
            let more = self.rows(model, &fine, active);
            rows.extend(more);
            rows.sort_by(|p, q| p.alpha.total_cmp(&q.alpha));
        }
        score(self, &rows)
    }
}

/// A candidate of the planar step.
struct PlaneRow {
    alpha: f64,
    f: f64,
    fit: PlaneFit,
}

impl Scorer<'_> {
    /// The adjustments of one plane at each α, in parallel, in order; candidates without one are
    /// left out.
    fn plane_rows(
        &mut self,
        model: CameraModelKind,
        alphas: &[f64],
        pairs: &[PlanePair],
        views: usize,
    ) -> Vec<PlaneRow> {
        self.fits += alphas.len() as u32;
        let this = &*self;
        let threshold =
            this.s.verify.widest * (f64::from(this.input.width) + f64::from(this.input.height)) / 2.0;
        alphas
            .par_iter()
            .filter_map(|&alpha| {
                let f = this.focal(model, alpha);
                let camera = |k1: f64| {
                    let (w, h) = (this.input.width, this.input.height);
                    let terms = FrameTerms { k1, ..this.terms(f) };
                    Camera::with_cover_target(model, w, h, terms, this.target).ok()
                };
                let s = &this.s.plane;
                let fit = focal_plane::fit(pairs, views, &camera, threshold, this.s.verify.min_inliers, s)?;
                Some(PlaneRow { alpha, f, fit })
            })
            .collect()
    }

    /// The coarse grid of a model, its growth and its refinement on one plane, ordered by α.
    fn plane_sequence(&mut self, model: CameraModelKind, pairs: &[PlanePair], views: usize) -> Vec<PlaneRow> {
        let s = *self.s;
        let [first, last] = match model {
            CameraModelKind::Frame => s.frame,
            CameraModelKind::Fisheye => s.fisheye,
        };
        if !(s.step > 0.0 && last >= first) {
            return Vec::new();
        }
        let steps = ((last - first) / s.step).round() as i64;
        let alphas: Vec<f64> =
            (0..=steps).map(|k| first + k as f64 * s.step).filter(|&a| in_domain(model, a)).collect();
        let mut rows = self.plane_rows(model, &alphas, pairs, views);
        let (mut low, mut high) = (first, last);
        while let Some(best) = lowest(&rows).map(|k| rows[k].alpha) {
            let next = if best <= low {
                low - s.step
            } else if best >= high {
                high + s.step
            } else {
                break;
            };
            if !in_domain(model, next) {
                break;
            }
            (low, high) = (low.min(next), high.max(next));
            rows.extend(self.plane_rows(model, &[next], pairs, views));
            rows.sort_by(|p, q| p.alpha.total_cmp(&q.alpha));
        }
        let mut coarse = s.step;
        for fine in s.plane_steps {
            let Some(centre) = lowest(&rows).map(|k| rows[k].alpha) else { break };
            if fine.is_nan() || fine <= 0.0 {
                break;
            }
            let each = (1..).map(|k| f64::from(k) * fine).take_while(|d| *d < coarse - 1e-9);
            let more: Vec<f64> =
                each.flat_map(|d| [centre - d, centre + d]).filter(|&a| in_domain(model, a)).collect();
            rows.extend(self.plane_rows(model, &more, pairs, views));
            rows.sort_by(|p, q| p.alpha.total_cmp(&q.alpha));
            coarse = fine;
        }
        rows
    }

    /// Step 8: the start that the planar pairs `planar` (indices into the prepared pairs) give
    /// together, with every candidate tried; or why they give none.
    fn plane(&mut self, models: &[CameraModelKind], planar: &[usize]) -> Result<PlaneStart, String> {
        let mut images: Vec<u32> = Vec::new();
        let mut pairs: Vec<PlanePair> = Vec::new();
        for &j in planar {
            let p = &self.pairs[j];
            let searched = matches!((p.pair.side_a, p.pair.side_b), (Side::Searched, Side::Searched));
            if !searched || p.pair.images[0] == p.pair.images[1] {
                continue;
            }
            let views = p.pair.images.map(|i| {
                images.iter().position(|k| *k == i).unwrap_or_else(|| {
                    images.push(i);
                    images.len() - 1
                })
            });
            let at = |k: &KeyPoint| Vector2::new(f64::from(k.x), f64::from(k.y));
            let step = p.candidates.len().div_ceil(self.s.plane.matches.max(1)).max(1);
            let matches = p
                .candidates
                .iter()
                .step_by(step)
                .filter_map(|m| {
                    Some([at(p.pair.a.get(m.feature_a as usize)?), at(p.pair.b.get(m.feature_b as usize)?)])
                })
                .collect();
            pairs.push(PlanePair { views, matches, seed: mix_seed(&[self.input.seed, p.index as u64]) });
        }
        let s = *self.s;
        if images.len() < s.plane_views as usize || pairs.len() < s.min_pairs as usize {
            return Err(format!("planar pairs: {} of {} images", pairs.len(), images.len()));
        }
        let sequences: Vec<Vec<PlaneRow>> =
            models.iter().map(|&m| self.plane_sequence(m, &pairs, images.len())).collect();
        let mut chosen: Option<(usize, usize, f64)> = None;
        for (k, rows) in sequences.iter().enumerate() {
            let Some(best) = lowest(rows) else { continue };
            let cost = rows[best].fit.cost;
            if chosen.is_none_or(|c| cost < (1.0 - s.margin) * c.2) {
                chosen = Some((k, best, cost));
            }
        }
        let Some((m, best, cost)) = chosen else {
            return Err("one plane: no candidate fits".to_string());
        };
        let (rows, row) = (&sequences[m], &sequences[m][best]);
        let fit = &row.fit;
        if fit.views < s.plane_views || fit.pairs < s.min_pairs {
            return Err(format!("one plane: {} pairs of {} images", fit.pairs, fit.views));
        }
        if f64::from(fit.inliers) < s.plane_share * f64::from(fit.expected) {
            return Err(format!("one plane: {} of {} inliers", fit.inliers, fit.expected));
        }
        if fit.baseline < s.plane_baseline {
            return Err(format!("one plane: a baseline of {:.3} of its distance", fit.baseline));
        }
        // The variance of the noise of one coordinate, from the inliers at the best candidate.
        let matches: usize = pairs.iter().map(|p| p.matches.len()).sum();
        let threshold = s.verify.widest * (f64::from(self.input.width) + f64::from(self.input.height)) / 2.0;
        let outliers = (matches as f64 - f64::from(fit.inliers)) * threshold * threshold;
        let variance = (cost - outliers).max(0.0) / (2.0 * f64::from(fit.inliers).max(1.0));
        let limit = cost + (s.plane_tolerance * variance).max(s.margin * cost);
        let near: Vec<usize> = (0..rows.len()).filter(|&k| rows[k].fit.cost <= limit).collect();
        let (lo, hi) = (near.first().copied().unwrap_or(best), near.last().copied().unwrap_or(best));
        let (from, to) = (rows[lo].alpha, rows[hi].alpha);
        // A best or a near candidate at the end of the sequence: the peak is not closed there.
        if hi - lo + 1 != near.len() || to - from > s.plane_width || lo == 0 || hi + 1 == rows.len() {
            return Err(format!("one plane: {from:.0}° to {to:.0}° fit alike"));
        }
        let candidate = |k: usize, r: &PlaneRow| Candidate {
            model: models[k],
            fov_deg: r.alpha,
            f: r.f,
            score: u64::from(r.fit.inliers),
            pairs: r.fit.pairs,
        };
        Ok(PlaneStart {
            start: candidate(m, row),
            other: sequences
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != m)
                .find_map(|(k, rows)| lowest(rows).map(|b| candidate(k, &rows[b]))),
            candidates: sequences
                .iter()
                .enumerate()
                .flat_map(|(k, rows)| rows.iter().map(move |r| candidate(k, r)))
                .collect(),
        })
    }
}

/// The start of the planar step.
struct PlaneStart {
    start: Candidate,
    other: Option<Candidate>,
    candidates: Vec<Candidate>,
}

/// The row of the lowest cost, the first on a tie.
fn lowest(rows: &[PlaneRow]) -> Option<usize> {
    (0..rows.len()).min_by(|&i, &j| rows[i].fit.cost.total_cmp(&rows[j].fit.cost).then(i.cmp(&j)))
}

/// Runs the search of one sensor (plans/fv/sparse.md §5.1 "Start values", rule (3)).
pub fn search(input: &FocalSearch<'_>, s: &FocalSettings) -> FocalResult {
    let (mut result, mut scorer, models, planar) = search_pairs(input, s);
    let scoring = result.start.map_or(0, |c| c.pairs) as usize;
    let outnumbered = planar.len() > scoring;
    if planar.is_empty() || (result.state == FocalState::Start && !outnumbered) {
        return result;
    }
    match scorer.plane(&models, &planar) {
        Ok(p) => {
            result.state = FocalState::Start;
            result.start = Some(p.start);
            result.terms = Some(scorer.terms(p.start.f));
            result.other = p.other;
            result.reason = String::new();
            result.candidates = p.candidates;
        }
        Err(why) if result.start.is_some() && outnumbered => {
            result.state = FocalState::NotDetermined;
            result.reason =
                format!("mostly_planar: {} of {} pairs; {why}", planar.len(), planar.len() + scoring);
        }
        Err(why) => result.reason = format!("{}; {why}", result.reason),
    }
    result.fits = scorer.fits;
    result
}

/// Steps 1 to 7: the result of the pairs that are no plane, the scorer, the models tested, and
/// the prepared pairs whose best fit is a plane.
fn search_pairs<'a>(
    input: &'a FocalSearch<'a>,
    s: &'a FocalSettings,
) -> (FocalResult, Scorer<'a>, Vec<CameraModelKind>, Vec<usize>) {
    let (w, h) = (f64::from(input.width), f64::from(input.height));
    let (radius, centre, target) = match input.circle {
        Some((c, r)) => (
            r,
            [c[0] - (w / 2.0 - 0.5), c[1] - (h / 2.0 - 0.5)],
            CoverTarget::ImageCircle { centre: Vector2::new(c[0], c[1]), radius: r },
        ),
        None => (w.hypot(h) / 2.0, [0.0, 0.0], CoverTarget::ImageArea),
    };
    let thin = |c: &[CandidateMatch]| -> Vec<CandidateMatch> {
        let n = c.len();
        if n <= s.n_cap {
            return c.to_vec();
        }
        (0..s.n_cap).map(|j| c[j * n / s.n_cap]).collect()
    };
    let pairs: Vec<Prepared<'_>> = input
        .pairs
        .iter()
        .enumerate()
        .take(s.pairs)
        .filter(|(_, p)| matches!(p.side_a, Side::Searched) || matches!(p.side_b, Side::Searched))
        .map(|(index, pair)| Prepared { index, pair, candidates: thin(pair.candidates) })
        .collect();
    let n = pairs.len();
    let mut scorer = Scorer { input, s, pairs, radius, centre, target, fits: 0 };
    let mut models: Vec<CameraModelKind> = Vec::new();
    for &m in input.models {
        if !models.contains(&m) {
            models.push(m);
        }
    }
    let grids: Vec<Vec<Row>> = models.iter().map(|&m| scorer.coarse(m)).collect();
    let checks: Vec<Vec<Option<(SupportKind, u32)>>> =
        models.iter().zip(&grids).map(|(&m, rows)| scorer.checks(m, rows)).collect();
    // The best fit of each pair over the models decides whether it scores at all.
    let mut active = vec![vec![false; n]; models.len()];
    let mut planar = Vec::new();
    for j in 0..n {
        let mut decisive: Option<(SupportKind, u32)> = None;
        for c in checks.iter().filter_map(|c| c[j]) {
            if decisive.is_none_or(|d| c.1 > d.1 || (c.1 == d.1 && c.0 != SupportKind::General)) {
                decisive = Some(c);
            }
        }
        if decisive.is_some_and(|d| d.0 == SupportKind::General) {
            for (a, c) in active.iter_mut().zip(&checks) {
                a[j] = c[j].is_some_and(|c| c.0 == SupportKind::General);
            }
        }
        if decisive.is_some_and(|d| d.0 == SupportKind::Planar) {
            planar.push(j);
        }
    }
    let mut excluded = Vec::new();
    for (k, &m) in models.iter().enumerate() {
        for j in 0..n {
            if !active[k][j] && grids[k].iter().any(|r| r.inliers[j].is_some()) {
                excluded.push((m, scorer.pairs[j].index));
            }
        }
    }
    let sequences: Vec<Vec<Candidate>> =
        models.iter().zip(grids).zip(&active).map(|((&m, rows), a)| scorer.finish(m, rows, a)).collect();
    let candidates: Vec<Candidate> = sequences.iter().flatten().copied().collect();
    let peaks: Vec<Option<Peak>> = sequences.iter().map(|q| peak(q, s.tie)).collect();
    let mut chosen: Option<usize> = None;
    for (k, p) in peaks.iter().enumerate() {
        let score = |k: usize| peaks[k].as_ref().map_or(0, |p| sequences[k][p.top].score);
        if p.is_some() && chosen.is_none_or(|c| score(k) > score(c)) {
            chosen = Some(k);
        }
    }
    let mut result = FocalResult {
        state: FocalState::NoFocalLength,
        start: None,
        terms: None,
        other: None,
        reason: "no_pair_scored".to_string(),
        candidates,
        excluded,
        fits: scorer.fits,
    };
    let Some((m, p)) = chosen.and_then(|m| peaks[m].as_ref().map(|p| (m, p))) else {
        return (result, scorer, models, planar);
    };
    let list = &sequences[m];
    let (start, top) = (list[p.best], list[p.top].score);
    let floor = (1.0 - s.margin) * top as f64;
    let (lo, hi) = run_around(list, p.top, floor);
    let width = list[hi].fov_deg - list[lo].fov_deg;
    let second = list
        .iter()
        .enumerate()
        .find(|(i, c)| (*i < lo || *i > hi) && c.score as f64 >= floor)
        .map(|(_, c)| *c);
    (result.state, result.reason) = if let Some(c) = second {
        (FocalState::NotDetermined, format!("second_peak: {:.0}° scores {} of {}", c.fov_deg, c.score, top))
    } else if width > s.max_width {
        (
            FocalState::NotDetermined,
            format!("wide_peak: {:.0}° to {:.0}°", list[lo].fov_deg, list[hi].fov_deg),
        )
    } else if start.pairs < s.min_pairs {
        (FocalState::Weak, format!("few_pairs: {} of {}", start.pairs, s.min_pairs))
    } else {
        (FocalState::Start, String::new())
    };
    result.start = Some(start);
    result.terms = Some(scorer.terms(start.f));
    result.other = peaks
        .iter()
        .enumerate()
        .filter(|(k, _)| *k != m)
        .find_map(|(k, q)| q.as_ref().map(|q| sequences[k][q.best]));
    (result, scorer, models, planar)
}
