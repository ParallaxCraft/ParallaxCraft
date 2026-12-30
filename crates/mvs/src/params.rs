//! The computation inputs of the depth kernels: every start value, with its source. A value
//! here is a versioned input: a change of one changes [`DepthParams::canonical`], and so the
//! task keys; a change of a rule is a new [`KERNEL`] version. The crate document lists them
//! with their reasons.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The id and version of the depth kernels (pass A, filter, reduction): raise it when what
/// they compute, or their checks, change.
pub const KERNEL: &str = "mvs.cpu_sweep/1";

/// The id and version of the propagation method's pass A ([`crate::propagate`]); its filter,
/// reduction and product are those of [`KERNEL`]. The CPU reference and the GPU kernel compute
/// the same method, so the maps of both carry this id. Version 2: the level schedule, cost and
/// checks of pxc-07qz; 3: the images at the map size (pxc-zzy4); 4: at twice the map size below
/// the photo's size, an 8 × 8 window of image pixels (pxc-lpem); 5: the search reaches past the
/// work volume to the proposal interval and the maps store the depths inside it (pxc-sxa3); 6: a
/// pass evaluates the inliers of the pixel's plane beside its own neighbours (pxc-vdui).
pub const PROPAGATION_KERNEL: &str = "mvs.propagation/6";

/// The values of the propagation method (dense §5.10 row "Depth and normal per pixel"; M4-03):
/// the crate document of [`crate::propagate`] gives the method and their reasons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Propagation {
    /// The pass schedule multiplier (a step setting): every level runs this many times its
    /// passes (coarsest 6, middle levels 6 on the half grid and 2 on the full grid, the finest
    /// 1 and 1).
    pub passes: u32,
    /// Random normals lie in the cone of this half-angle, degrees, about the ray towards the
    /// camera.
    pub init_cone_deg: f64,
    /// Levels: the chosen size, then halvings while both sides of the map stay at least this many
    /// pixels.
    pub min_side: u32,
    /// The refinement turns a normal by adding this times a random unit vector.
    pub perturb_normal: f64,
    /// The refinement moves a depth by up to this times the distance to the neighbouring
    /// points.
    pub depth_step: f64,
    /// A patch is flat when its deviation, in grey levels of [0, 1], is below this times the
    /// texture scale of its image; a tenth of it near the coarse prior.
    pub flat: f64,
    /// The propagation step ranks its candidate planes by the joint view selection
    /// ([`crate::propagate`], step 2): per-pixel view weights from the costs of all candidates.
    /// Off: by the K-best rule alone. On by default (pxc-mod5, measured in its close reason: on
    /// `phone-28` at 1/2 against the reference's mesh, the far share 16.9 % → 15.3 % and 12 %
    /// more near pixels; the ring's truth unchanged).
    pub joint_views: bool,
    /// The checks after each level keep a pixel whose normal is within this many degrees of a
    /// normal of its surrounding points ([`crate::checks`], check 5). 32 (pxc-l191, measured in
    /// its close reason: `phone-28` at 1/2 against the reference's mesh); 60 before.
    pub normal_deg: f64,
}

impl Default for Propagation {
    fn default() -> Self {
        Self {
            passes: 1,
            init_cone_deg: 60.0,
            min_side: 64,
            perturb_normal: 0.2,
            depth_step: 2.0,
            flat: 0.0025,
            joint_views: true,
            normal_deg: 32.0,
        }
    }
}

/// The values of pass B, the second estimation of variant A+B ([`crate::pass_b`]; dense §5.10
/// row "Consistency", paragraph "Pass dependencies"): the propagation again on the map size, from
/// the pass A map, with a geometric term per planned neighbour added to the cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassB {
    /// The bound of the geometric term of one neighbour: a contradiction adds it, a support
    /// takes off up to it; the sum over the planned neighbours is divided by their count.
    pub weight: f64,
    /// The depth tolerance, in sample radii: this × the larger of the neighbour's sample radius
    /// and the reference's lateral footprint.
    pub tolerance: f64,
    /// Full-grid passes before the final refinement.
    pub passes: u32,
}

impl Default for PassB {
    fn default() -> Self {
        Self { weight: 0.1, tolerance: 2.0, passes: 2 }
    }
}

/// The estimation variant (the step setting `variant`; dense §5.10 paragraph "Pass
/// dependencies"): A, pass A then the filter; A+B, pass A, pass B, then the filter on the pass B
/// maps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Variant {
    #[default]
    A,
    AB,
}

impl Variant {
    /// The setting words, the default first.
    pub const WORDS: [&'static str; 2] = ["a", "a_b"];

    /// The setting word.
    pub fn text(self) -> &'static str {
        match self {
            Variant::A => "a",
            Variant::AB => "a_b",
        }
    }

    /// The variant of a setting word.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "a" => Some(Variant::A),
            "a_b" => Some(Variant::AB),
            _ => None,
        }
    }
}

/// The depth method of pass A (the step setting `method`). The filter, the levels and the
/// product are the same for both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepthMethod {
    /// The plane sweep of the MVP ([`crate::sweep`]): every hypothesis by projected shift.
    Sweep,
    /// PatchMatch-style propagation ([`crate::propagate`]): random start, red-black propagation,
    /// refinement.
    Propagation(Propagation),
}

impl DepthMethod {
    /// The setting words, the default first.
    pub const WORDS: [&'static str; 2] = ["sweep", "propagation"];

    /// The setting word.
    pub fn text(self) -> &'static str {
        match self {
            DepthMethod::Sweep => "sweep",
            DepthMethod::Propagation(_) => "propagation",
        }
    }

    /// The method of a setting word, with its start values.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "sweep" => Some(DepthMethod::Sweep),
            "propagation" => Some(DepthMethod::Propagation(Propagation::default())),
            _ => None,
        }
    }

    /// The kernel id of pass A of the method: the map headers and the parameters hold it.
    pub fn kernel(self) -> &'static str {
        match self {
            DepthMethod::Sweep => KERNEL,
            DepthMethod::Propagation(_) => PROPAGATION_KERNEL,
        }
    }
}

/// The largest matching window radius (9 × 9): the sweep keeps a window's samples on the stack.
pub const MAX_WINDOW_RADIUS: i32 = 4;

/// The largest pass schedule multiplier of the propagation.
pub const MAX_PASSES: u32 = 8;

/// The chosen depth-map size: the level of the photo (s = 2^level).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DepthSize {
    /// The photo size.
    #[serde(rename = "full")]
    Full,
    /// 1/2 of the photo side (the default; a Proposal that M4-03 confirms).
    #[serde(rename = "1/2")]
    Half,
    /// 1/4 of the photo side.
    #[serde(rename = "1/4")]
    Quarter,
    /// 1/8 of the photo side.
    #[serde(rename = "1/8")]
    Eighth,
    /// 1/16 of the photo side.
    #[serde(rename = "1/16")]
    Sixteenth,
}

impl DepthSize {
    /// Every registered size.
    pub const ALL: [DepthSize; 5] =
        [DepthSize::Full, DepthSize::Half, DepthSize::Quarter, DepthSize::Eighth, DepthSize::Sixteenth];

    /// The pyramid level of the size.
    pub fn level(self) -> u32 {
        match self {
            DepthSize::Full => 0,
            DepthSize::Half => 1,
            DepthSize::Quarter => 2,
            DepthSize::Eighth => 3,
            DepthSize::Sixteenth => 4,
        }
    }

    /// The text form (`full`, `1/2`, `1/4`, `1/8`, `1/16`).
    pub fn text(self) -> &'static str {
        match self {
            DepthSize::Full => "full",
            DepthSize::Half => "1/2",
            DepthSize::Quarter => "1/4",
            DepthSize::Eighth => "1/8",
            DepthSize::Sixteenth => "1/16",
        }
    }

    /// The size of a text form.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.text() == text)
    }
}

/// The filter strength (dense §5.10 row "Filter"): the island size of small-region removal.
/// The vote filter runs at every strength, `off` included: it gives the confidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilterStrength {
    /// No small-region removal.
    #[serde(rename = "off")]
    Off,
    /// Removes only small islands; a connected thin structure stays (the default, D12.1).
    #[serde(rename = "keep_detail")]
    KeepDetail,
    /// Removes larger islands.
    #[serde(rename = "balanced")]
    Balanced,
    /// Removes the largest islands.
    #[serde(rename = "remove_more")]
    RemoveMore,
}

impl FilterStrength {
    /// Every strength, the mildest first.
    pub const ALL: [FilterStrength; 4] = [
        FilterStrength::Off,
        FilterStrength::KeepDetail,
        FilterStrength::Balanced,
        FilterStrength::RemoveMore,
    ];

    /// The text form.
    pub fn text(self) -> &'static str {
        match self {
            FilterStrength::Off => "off",
            FilterStrength::KeepDetail => "keep_detail",
            FilterStrength::Balanced => "balanced",
            FilterStrength::RemoveMore => "remove_more",
        }
    }

    /// The strength of a text form.
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.text() == text)
    }

    /// The island size of the strength at the chosen depth-map size: a region of continuous
    /// valid samples with fewer samples is removed (0: none is).
    pub fn island_size(self) -> usize {
        match self {
            FilterStrength::Off => 0,
            FilterStrength::KeepDetail => 10,
            FilterStrength::Balanced => 40,
            FilterStrength::RemoveMore => 160,
        }
    }

    /// The island size of the sum vote ([`crate::vote`]): a 4-connected island of at most this
    /// many kept pixels is removed on every stored level, four times more per strength above
    /// keep detail (clean spec of C5 §3 step 6: 6 pixels at the reference's mildest mode); off
    /// removes none.
    pub fn vote_islands(self) -> usize {
        match self {
            FilterStrength::Off => 0,
            FilterStrength::KeepDetail => 6,
            FilterStrength::Balanced => 24,
            FilterStrength::RemoveMore => 96,
        }
    }

    /// The islands the checks of the propagation remove after each level ([`crate::checks`]):
    /// at most this many pixels on the finest level and on the others, four times more per
    /// strength above keep detail (off removes as keep detail).
    pub fn level_islands(self) -> (usize, usize) {
        let k = match self {
            FilterStrength::Off | FilterStrength::KeepDetail => 0,
            FilterStrength::Balanced => 1,
            FilterStrength::RemoveMore => 2,
        };
        (30 << (2 * k), 6 << (2 * k))
    }
}

/// The weights and the test of the sum vote ([`crate::vote`]): per outcome of a neighbour, the
/// weight when the neighbour is an inlier of the pixel on that level, then when it is not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SumVote {
    /// The neighbour's depth agrees within the tolerance.
    pub support: (i32, i32),
    /// The neighbour's depth lies behind the point: it sees past it.
    pub intersects: (i32, i32),
    /// The neighbour's depth lies in front of the point: its surface does not reach it.
    pub short: (i32, i32),
    /// The point projects into the neighbour where none of its levels has a depth.
    pub no_depth: (i32, i32),
    /// Per pixel of a neighbour level that lands in front of the pixel's depth in the reference.
    pub occlusion: (i32, i32),
    /// A pixel is kept when its sum is at least this.
    pub keep: i32,
    /// The depth tolerance of a neighbour's depth, in sample radii: this × the radius of
    /// [`Self::radius`]. 1.8 (pxc-ipci, measured in its close reason: `phone-28` at 1/2 against
    /// the reference's mesh, the far share 10.35 % → 9.64 % (reference 9.89), coverage 67.35 % →
    /// 66.60 % (66.49); 1.75 took coverage below the reference's; the ring holds at both sizes);
    /// 2 before, as the clean spec of C5 §3 has it.
    pub tolerance: f64,
    /// Which of the two sample radii, the pixel's and the neighbour's, the tolerance of a
    /// neighbour's depth takes.
    pub radius: VoteRadius,
    /// Which depth a pixel keeps and the vote judges: its own, or a mean of its depth and its
    /// neighbours' (step 7 of [`crate::vote`]).
    pub average: Average,
    /// The tolerance, in sample radii as [`Self::tolerance`], of the neighbours whose depths the
    /// mean of [`Average::First`] takes: 4, wider than the vote's, so that a noisy pixel is brought
    /// to its neighbours' surface (offline on 52 maps of `gopro-415` against the reference's mesh,
    /// a mean within 4 radii put fewer pixels far than one within the vote's 1.8, pxc-561t).
    pub mean_tolerance: f64,
    /// The tolerance of the vote at the mean depth ([`Average::First`]), in sample radii: 2.5.
    /// The default rule against [`Average::Kept`] at 1.8 (pxc-561t; one ruler against the
    /// reference's mesh, `xtask measure c5`): `gopro-415` coverage 68.65 % → 71.81 % (reference
    /// 70.86), far share 22.31 % → 22.45 % (25.98); `phone-28` coverage 65.08 % → 65.67 %
    /// (64.17), far 5.02 % → 4.74 % (8.44); the ring passes at both sizes. The vote tolerance alone
    /// at 2.0 reached 70.17 % on `gopro-415` and made the checker board's surface (C8) worse.
    pub mean_vote_tolerance: f64,
    /// [`Average::First`]: the least sum of the vote at the pixel's own depth that lets the vote
    /// at its mean depth keep it (-30) ...
    pub own_least: i32,
    /// ... unless at least this many neighbours have no depth at its place (3).
    pub empty_least: u32,
}

/// The depth of a pixel of the sum vote ([`SumVote::average`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Average {
    /// Its own depth.
    Off,
    /// A kept pixel takes the mean of its depth and the depths of the neighbours that support it
    /// in the vote (pxc-pl30; its measures are in the document of [`crate::vote`]).
    Kept,
    /// Every pixel first takes the mean of its depth and the depths of the neighbours within
    /// [`SumVote::mean_tolerance`], and the vote judges that depth (pxc-561t, the default).
    First,
}

impl Average {
    /// The word of the canonical text.
    pub fn text(self) -> &'static str {
        match self {
            Average::Off => "off",
            Average::Kept => "kept",
            Average::First => "first",
        }
    }
}

/// Which of the two sample radii the sum vote's tolerance takes ([`SumVote::radius`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoteRadius {
    /// The smaller: a noisy pixel, whose radius is large, needs a neighbour depth close to its
    /// own. Measured in pxc-l191 (variant A, before pxc-mod5 and pxc-lpem): on `phone-28` at 1/2
    /// the far share against the reference's mesh 16.9 % → 13.1 %, its coverage 76.8 % → 73.6 %;
    /// the ring's valid share at 1/2 93.2 % → 93.0 %.
    Smaller,
    /// The larger, as the clean spec of C5 §3 has it (the default).
    Larger,
}

impl VoteRadius {
    /// The word of the canonical text.
    pub fn text(self) -> &'static str {
        match self {
            VoteRadius::Smaller => "smaller",
            VoteRadius::Larger => "larger",
        }
    }

    /// The radius of the pixel (`own`) and of the neighbour (`other`) the tolerance takes.
    pub fn of(self, own: f64, other: f64) -> f64 {
        match self {
            VoteRadius::Smaller => own.min(other),
            VoteRadius::Larger => own.max(other),
        }
    }
}

impl Default for SumVote {
    /// The weights of the clean spec of C5 §3 (pxc-i7nj); "doesn't reach" weighs as on the
    /// reference's GPU path.
    fn default() -> Self {
        Self {
            support: (100, 15),
            intersects: (-50, -15),
            short: (-50, -5),
            no_depth: (-50, 0),
            occlusion: (-12, -4),
            keep: 1,
            tolerance: 1.8,
            radius: VoteRadius::Larger,
            average: Average::First,
            mean_tolerance: 4.0,
            mean_vote_tolerance: 2.5,
            own_least: -30,
            empty_least: 3,
        }
    }
}

/// The settings of the depth stage and the start values of its kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthParams {
    pub size: DepthSize,
    pub filter: FilterStrength,
    /// The method of pass A, with its own values.
    pub method: DepthMethod,
    /// Pass B (variant A+B) with its values; None: variant A. Pass B is the propagation's.
    pub pass_b: Option<PassB>,
    // View selection (dense §5.10 row "Neighbour views").
    /// Candidates tried per reference depth view, at most 16; the default 16, the reference's
    /// (pxc-07qz, `phone-28` at 1/2 by propagation: final valid share 19.7 % with 8, 20.4 %
    /// with 16, C5 wall +13 %; plans/fv/dense.md §5.10 row "Neighbour views").
    pub neighbours_tried: usize,
    /// Shared tie points a candidate needs (Proposal: 50).
    pub min_shared_points: usize,
    /// Share of the best candidate's shared count a candidate needs (a tenth).
    pub min_shared_share: f64,
    /// The triangulation-angle bands, degrees (DP-008).
    pub angle_bands_deg: [f64; 7],
    /// Grid of reference rays (columns, rows) and depths per ray for the overlap fallback.
    pub overlap_grid: (u32, u32, u32),
    /// The least overlap share of a camera that the overlap fallback adds.
    pub min_overlap: f64,
    /// The overlap fill-in runs only for a view with fewer tie-point neighbours than this (at
    /// most `neighbours_tried`, which is the first rule: fill every list up to k).
    pub overlap_fill_below: usize,
    // Depth range (row "Depth range").
    /// Sparse points a view needs for its own proposal interval; with fewer, the points of
    /// its neighbours are projected into it.
    pub min_proposal_points: usize,
    /// The quantiles of the point depths that bound the proposal interval.
    pub proposal_quantiles: (f64, f64),
    /// Margin: the larger of this share of the span and `margin_far_share` of the far depth,
    /// added once above and `margin_below_factor` times below (DP-014).
    pub margin_span_share: f64,
    pub margin_far_share: f64,
    pub margin_below_factor: f64,
    // The sweep (paragraph "MVP depth method").
    /// Hypotheses per pixel at most.
    pub hypothesis_budget: usize,
    /// The projected shift between hypotheses inside the proposal interval, view pixels.
    pub shift_step_in: f64,
    /// The projected shift between hypotheses outside it, view pixels.
    pub shift_step_out: f64,
    /// The largest share of the budget outside the proposal interval.
    pub outside_share: f64,
    /// Refinement rounds: each evaluates the two midpoints to the bracket ends and halves the
    /// bracket. Run twice: on the sweep plane in the bracket of the neighbouring hypotheses,
    /// then with the fitted normal in half that bracket.
    pub refine_rounds: u32,
    // Matching cost (row "Matching cost").
    /// The matching window radius (5 × 5).
    pub window_radius: i32,
    /// Bilateral weights: spatial σ in pixels, grey σ in 8-bit grey levels.
    pub sigma_space: f64,
    pub sigma_grey: f64,
    /// A patch with more than this share of invalid samples gives no cost (DP-005).
    pub max_invalid_share: f64,
    /// A patch with fewer valid samples gives no cost (DP-005).
    pub min_valid_samples: usize,
    /// Flat patch: σ below this × (grey range + 1)/256, in 8-bit grey levels (DP-005).
    pub flat_sigma: f64,
    // Support (row "Depth and normal per pixel").
    /// K, the best-K mean.
    pub best_k: usize,
    /// The relative threshold max(factor × best, floor) (DP-006; ranking only).
    pub relative_factor: f64,
    pub relative_floor: f64,
    /// The absolute bound of an inlier cost, in (1 − NCC)/2.
    pub absolute_bound: f64,
    /// The rejection cost: a missing or rejected view counts as this; above the bound.
    pub rejection_cost: f64,
    /// The largest angle, degrees, between a plane normal and a viewing ray: past it the
    /// plane is nearly parallel to the ray and gives no cost.
    pub max_incidence_deg: f64,
    // Normal fit.
    /// The fit window radius (connected pixels within it).
    pub fit_radius: i32,
    /// The least points of a plane.
    pub fit_min_points: usize,
    /// A point is accepted when its plane residual is at most this × the sample radius.
    pub fit_residual: f64,
    /// A point is accepted when its distance from the reference point is at most this × its
    /// pixel distance × the lateral footprint (a point past a depth step is not).
    pub fit_distance: f64,
    /// Rounds of the trimmed fit.
    pub fit_rounds: u32,
    // Geometric evidence and filter (paragraph "Geometric evidence", row "Filter").
    /// The sample radius is capped at this × the lateral footprint (DP-020: √10).
    pub radius_cap: f64,
    /// Depth agreement: |Δ| ≤ this × the larger sample radius (DP-020: 2).
    pub agreement: f64,
    /// Normal agreement, degrees (60: pxc-nihn, against truth and on phone-28; the crate
    /// document has the numbers).
    pub normal_agreement_deg: f64,
    /// Reprojection agreement in the reference view, pixels (4: pxc-nihn, with the normal).
    pub reprojection_px: f64,
    /// The smallest triangulation angle that counts, degrees.
    pub min_triangulation_deg: f64,
    /// The least weighted share of support among support and contradictions (exclusive).
    pub min_support_share: f64,
    /// Vote weights (DP-020, less its penalties for occlusion and no depth): support from an
    /// inlier view and from another neighbour; a contradiction from either.
    pub vote_support: (f64, f64),
    pub vote_contradiction: (f64, f64),
    /// Continuity: adjacent samples are one surface when each lies within this × the larger
    /// sample radius of the other's tangent plane, and their normals are within the angle.
    pub continuity: f64,
    pub continuity_normal_deg: f64,
    /// The vote of the filter: the sum vote over the stored levels ([`crate::vote`], the
    /// default since pxc-i7nj), or None for the evidence vote of level 0 with the weights,
    /// the share and the angle above ([`crate::filter::finish`]).
    pub vote: Option<SumVote>,
    /// The largest number of bins of the footprint partition.
    pub footprint_bins: u32,
}

impl Default for DepthParams {
    fn default() -> Self {
        Self {
            size: DepthSize::Half,
            filter: FilterStrength::KeepDetail,
            method: DepthMethod::Sweep,
            pass_b: None,
            neighbours_tried: 16,
            min_shared_points: 50,
            min_shared_share: 0.1,
            angle_bands_deg: [0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 180.0],
            overlap_grid: (8, 6, 5),
            min_overlap: 0.05,
            overlap_fill_below: 1,
            min_proposal_points: 10,
            proposal_quantiles: (0.02, 0.98),
            margin_span_share: 0.25,
            margin_far_share: 0.01,
            margin_below_factor: 1.5,
            hypothesis_budget: 160,
            shift_step_in: 1.0,
            shift_step_out: 2.0,
            outside_share: 0.25,
            refine_rounds: 4,
            window_radius: 2,
            sigma_space: 2.0,
            sigma_grey: 12.0,
            max_invalid_share: 0.6,
            min_valid_samples: 5,
            flat_sigma: 0.0025,
            best_k: 10,
            relative_factor: 1.15,
            relative_floor: 0.1,
            absolute_bound: 0.3,
            rejection_cost: 0.5,
            max_incidence_deg: 80.0,
            fit_radius: 2,
            fit_min_points: 6,
            fit_residual: 2.0,
            fit_distance: 4.0,
            fit_rounds: 3,
            radius_cap: 10f64.sqrt(),
            agreement: 2.0,
            normal_agreement_deg: 60.0,
            reprojection_px: 4.0,
            min_triangulation_deg: 3.0,
            min_support_share: 0.5,
            vote_support: (100.0, 15.0),
            vote_contradiction: (50.0, 15.0),
            continuity: 2.0,
            continuity_normal_deg: 45.0,
            vote: Some(SumVote::default()),
            footprint_bins: 512,
        }
    }
}

impl DepthParams {
    /// The parameters with the user settings `size` and `filter`, and every start value at its
    /// default.
    pub fn with_settings(size: DepthSize, filter: FilterStrength) -> Self {
        Self { size, filter, ..Self::default() }
    }

    /// The parameters in canonical text, the form that keys and headers hold: every value
    /// written out (D14.4), in the shortest form that reads back to the same `f64`.
    pub fn canonical(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        let mut put = |k: &str, v: String| {
            m.insert(k.to_string(), v);
        };
        let f = |v: f64| format!("{v:?}");
        put("kernel", self.method.kernel().into());
        // The values of the propagation, only with it: a sweep keeps its text (and its keys).
        if let DepthMethod::Propagation(p) = self.method {
            put("propagation.passes", p.passes.to_string());
            put("propagation.init_cone_deg", f(p.init_cone_deg));
            put("propagation.min_side", p.min_side.to_string());
            put("propagation.perturb_normal", f(p.perturb_normal));
            put("propagation.depth_step", f(p.depth_step));
            put("propagation.flat", f(p.flat));
            put("propagation.views", if p.joint_views { "joint" } else { "k_best" }.into());
            put("propagation.normal_deg", f(p.normal_deg));
        }
        // Variant A+B with the values of pass B, only with it: variant A keeps its text.
        if let Some(b) = self.pass_b {
            put("variant", Variant::AB.text().into());
            put("pass_b.weight", f(b.weight));
            put("pass_b.tolerance", f(b.tolerance));
            put("pass_b.passes", b.passes.to_string());
        }
        put("size", self.size.text().into());
        put("filter", self.filter.text().into());
        put("island_size", self.island_size().to_string());
        put("neighbours_tried", self.neighbours_tried.to_string());
        put("min_shared_points", self.min_shared_points.to_string());
        put("min_shared_share", f(self.min_shared_share));
        put("angle_bands_deg", self.angle_bands_deg.iter().map(|v| f(*v)).collect::<Vec<_>>().join(","));
        put(
            "overlap_grid",
            format!("{},{},{}", self.overlap_grid.0, self.overlap_grid.1, self.overlap_grid.2),
        );
        put("min_overlap", f(self.min_overlap));
        put("overlap_fill_below", self.overlap_fill_below.to_string());
        put("min_proposal_points", self.min_proposal_points.to_string());
        put(
            "proposal_quantiles",
            format!("{},{}", f(self.proposal_quantiles.0), f(self.proposal_quantiles.1)),
        );
        put("margin_span_share", f(self.margin_span_share));
        put("margin_far_share", f(self.margin_far_share));
        put("margin_below_factor", f(self.margin_below_factor));
        put("hypothesis_budget", self.hypothesis_budget.to_string());
        put("shift_step_in", f(self.shift_step_in));
        put("shift_step_out", f(self.shift_step_out));
        put("outside_share", f(self.outside_share));
        put("refine_rounds", self.refine_rounds.to_string());
        put("window_radius", self.window_radius.to_string());
        put("sigma_space", f(self.sigma_space));
        put("sigma_grey", f(self.sigma_grey));
        put("max_invalid_share", f(self.max_invalid_share));
        put("min_valid_samples", self.min_valid_samples.to_string());
        put("flat_sigma", f(self.flat_sigma));
        put("best_k", self.best_k.to_string());
        put("relative_factor", f(self.relative_factor));
        put("relative_floor", f(self.relative_floor));
        put("absolute_bound", f(self.absolute_bound));
        put("rejection_cost", f(self.rejection_cost));
        put("max_incidence_deg", f(self.max_incidence_deg));
        put("fit_radius", self.fit_radius.to_string());
        put("fit_min_points", self.fit_min_points.to_string());
        put("fit_residual", f(self.fit_residual));
        put("fit_distance", f(self.fit_distance));
        put("fit_rounds", self.fit_rounds.to_string());
        put("radius_cap", f(self.radius_cap));
        put("agreement", f(self.agreement));
        put("normal_agreement_deg", f(self.normal_agreement_deg));
        put("reprojection_px", f(self.reprojection_px));
        put("min_triangulation_deg", f(self.min_triangulation_deg));
        put("min_support_share", f(self.min_support_share));
        put("vote_support", format!("{},{}", f(self.vote_support.0), f(self.vote_support.1)));
        put(
            "vote_contradiction",
            format!("{},{}", f(self.vote_contradiction.0), f(self.vote_contradiction.1)),
        );
        put("continuity", f(self.continuity));
        put("continuity_normal_deg", f(self.continuity_normal_deg));
        // Which vote, then the values of the sum vote with it.
        put("vote", if self.vote.is_some() { "sum" } else { "evidence" }.into());
        if let Some(v) = self.vote {
            let two = |p: (i32, i32)| format!("{},{}", p.0, p.1);
            put("vote.support", two(v.support));
            put("vote.intersects", two(v.intersects));
            put("vote.short", two(v.short));
            put("vote.no_depth", two(v.no_depth));
            put("vote.occlusion", two(v.occlusion));
            put("vote.keep", v.keep.to_string());
            put("vote.tolerance", f(v.tolerance));
            put("vote.radius", v.radius.text().into());
            put("vote.average", v.average.text().into());
            put("vote.mean_tolerance", f(v.mean_tolerance));
            put("vote.mean_vote_tolerance", f(v.mean_vote_tolerance));
            put("vote.own_least", v.own_least.to_string());
            put("vote.empty_least", v.empty_least.to_string());
        }
        put("footprint_bins", self.footprint_bins.to_string());
        m
    }

    /// The parameters from their canonical text, the inverse of [`Self::canonical`]: how a later
    /// stage reads the values a map was made with from its header. Refused when a key is
    /// missing or unknown, a value does not parse, the kernel is another one, the text is not
    /// the canonical text of the values, or the values fail [`Self::check`].
    pub fn from_canonical(text: &BTreeMap<String, String>) -> Result<Self, String> {
        fn get<'a>(text: &'a BTreeMap<String, String>, k: &str) -> Result<&'a str, String> {
            text.get(k).map(String::as_str).ok_or_else(|| format!("no parameter {k}"))
        }
        fn list<T: std::str::FromStr>(text: &BTreeMap<String, String>, k: &str) -> Result<Vec<T>, String> {
            let v = get(text, k)?;
            v.split(',').map(|x| x.parse().map_err(|_| format!("{k} = {v:?} does not parse"))).collect()
        }
        fn one<T: std::str::FromStr>(text: &BTreeMap<String, String>, k: &str) -> Result<T, String> {
            let v = get(text, k)?;
            v.parse().map_err(|_| format!("{k} = {v:?} does not parse"))
        }
        let pair = |k: &str| -> Result<(f64, f64), String> {
            match list::<f64>(text, k)?[..] {
                [a, b] => Ok((a, b)),
                _ => Err(format!("{k} is not two numbers")),
            }
        };
        let ints = |k: &str| -> Result<(i32, i32), String> {
            match list::<i32>(text, k)?[..] {
                [a, b] => Ok((a, b)),
                _ => Err(format!("{k} is not two integers")),
            }
        };
        let vote = match get(text, "vote")? {
            "sum" => Some(SumVote {
                support: ints("vote.support")?,
                intersects: ints("vote.intersects")?,
                short: ints("vote.short")?,
                no_depth: ints("vote.no_depth")?,
                occlusion: ints("vote.occlusion")?,
                keep: one(text, "vote.keep")?,
                tolerance: one(text, "vote.tolerance")?,
                radius: match get(text, "vote.radius")? {
                    "smaller" => VoteRadius::Smaller,
                    "larger" => VoteRadius::Larger,
                    other => return Err(format!("vote radius {other:?} is not smaller or larger")),
                },
                average: match get(text, "vote.average")? {
                    "off" => Average::Off,
                    "kept" => Average::Kept,
                    "first" => Average::First,
                    other => return Err(format!("vote average {other:?} is not off, kept or first")),
                },
                mean_tolerance: one(text, "vote.mean_tolerance")?,
                mean_vote_tolerance: one(text, "vote.mean_vote_tolerance")?,
                own_least: one(text, "vote.own_least")?,
                empty_least: one(text, "vote.empty_least")?,
            }),
            "evidence" => None,
            other => return Err(format!("vote {other:?} is not a vote")),
        };
        let kernel = get(text, "kernel")?;
        let method = if kernel == KERNEL {
            DepthMethod::Sweep
        } else if kernel == PROPAGATION_KERNEL {
            DepthMethod::Propagation(Propagation {
                passes: one(text, "propagation.passes")?,
                init_cone_deg: one(text, "propagation.init_cone_deg")?,
                min_side: one(text, "propagation.min_side")?,
                perturb_normal: one(text, "propagation.perturb_normal")?,
                depth_step: one(text, "propagation.depth_step")?,
                flat: one(text, "propagation.flat")?,
                joint_views: match get(text, "propagation.views")? {
                    "joint" => true,
                    "k_best" => false,
                    other => return Err(format!("views {other:?} is not a view selection")),
                },
                normal_deg: one(text, "propagation.normal_deg")?,
            })
        } else {
            return Err(format!("the kernel {kernel} is neither {KERNEL} nor {PROPAGATION_KERNEL}"));
        };
        let pass_b = match text.get("variant").map(String::as_str) {
            None => None,
            Some("a_b") => Some(PassB {
                weight: one(text, "pass_b.weight")?,
                tolerance: one(text, "pass_b.tolerance")?,
                passes: one(text, "pass_b.passes")?,
            }),
            Some(other) => return Err(format!("variant {other:?} is not a variant with values")),
        };
        let size = get(text, "size")?;
        let filter = get(text, "filter")?;
        let grid = list::<u32>(text, "overlap_grid")?;
        let [gx, gy, gz] = grid[..] else { return Err("overlap_grid is not three integers".into()) };
        let angle_bands_deg: [f64; 7] = list::<f64>(text, "angle_bands_deg")?
            .try_into()
            .map_err(|_| "angle_bands_deg is not 7 numbers")?;
        let p = Self {
            size: DepthSize::parse(size).ok_or_else(|| format!("size {size:?} is not a size"))?,
            filter: FilterStrength::parse(filter)
                .ok_or_else(|| format!("filter {filter:?} is not a strength"))?,
            method,
            pass_b,
            neighbours_tried: one(text, "neighbours_tried")?,
            min_shared_points: one(text, "min_shared_points")?,
            min_shared_share: one(text, "min_shared_share")?,
            angle_bands_deg,
            overlap_grid: (gx, gy, gz),
            min_overlap: one(text, "min_overlap")?,
            overlap_fill_below: one(text, "overlap_fill_below")?,
            min_proposal_points: one(text, "min_proposal_points")?,
            proposal_quantiles: pair("proposal_quantiles")?,
            margin_span_share: one(text, "margin_span_share")?,
            margin_far_share: one(text, "margin_far_share")?,
            margin_below_factor: one(text, "margin_below_factor")?,
            hypothesis_budget: one(text, "hypothesis_budget")?,
            shift_step_in: one(text, "shift_step_in")?,
            shift_step_out: one(text, "shift_step_out")?,
            outside_share: one(text, "outside_share")?,
            refine_rounds: one(text, "refine_rounds")?,
            window_radius: one(text, "window_radius")?,
            sigma_space: one(text, "sigma_space")?,
            sigma_grey: one(text, "sigma_grey")?,
            max_invalid_share: one(text, "max_invalid_share")?,
            min_valid_samples: one(text, "min_valid_samples")?,
            flat_sigma: one(text, "flat_sigma")?,
            best_k: one(text, "best_k")?,
            relative_factor: one(text, "relative_factor")?,
            relative_floor: one(text, "relative_floor")?,
            absolute_bound: one(text, "absolute_bound")?,
            rejection_cost: one(text, "rejection_cost")?,
            max_incidence_deg: one(text, "max_incidence_deg")?,
            fit_radius: one(text, "fit_radius")?,
            fit_min_points: one(text, "fit_min_points")?,
            fit_residual: one(text, "fit_residual")?,
            fit_distance: one(text, "fit_distance")?,
            fit_rounds: one(text, "fit_rounds")?,
            radius_cap: one(text, "radius_cap")?,
            agreement: one(text, "agreement")?,
            normal_agreement_deg: one(text, "normal_agreement_deg")?,
            reprojection_px: one(text, "reprojection_px")?,
            min_triangulation_deg: one(text, "min_triangulation_deg")?,
            min_support_share: one(text, "min_support_share")?,
            vote_support: pair("vote_support")?,
            vote_contradiction: pair("vote_contradiction")?,
            continuity: one(text, "continuity")?,
            continuity_normal_deg: one(text, "continuity_normal_deg")?,
            vote,
            footprint_bins: one(text, "footprint_bins")?,
        };
        // Unknown keys, a derived value (island_size) that disagrees, or text that is not the
        // canonical form of its value.
        if p.canonical() != *text {
            return Err("the parameters are not the canonical text of their values".into());
        }
        p.check()?;
        Ok(p)
    }

    /// The island size of the filter: that of the sum vote ([`FilterStrength::vote_islands`]),
    /// else that of the evidence vote ([`FilterStrength::island_size`]).
    pub fn island_size(&self) -> usize {
        if self.vote.is_some() { self.filter.vote_islands() } else { self.filter.island_size() }
    }

    /// The estimation variant of the values.
    pub fn variant(&self) -> Variant {
        if self.pass_b.is_some() { Variant::AB } else { Variant::A }
    }

    /// Checks the values: the absolute bound is below the rejection cost, counts are in range.
    pub fn check(&self) -> Result<(), String> {
        if !(self.absolute_bound < self.rejection_cost
            && self.rejection_cost <= 1.0
            && self.absolute_bound > 0.0)
        {
            return Err("the absolute cost bound must be positive and below the rejection cost".into());
        }
        if self.neighbours_tried == 0 || self.neighbours_tried > parallaxcraft_artifact::depth::MAX_NEIGHBOURS
        {
            return Err("1 to 16 neighbours".into());
        }
        if self.best_k == 0
            || self.hypothesis_budget < 4
            || !(1..=MAX_WINDOW_RADIUS).contains(&self.window_radius)
            || self.fit_radius < 1
        {
            return Err("a count of the sweep is out of range (window radius 1 to 4)".into());
        }
        if self.vote.is_some_and(|v| {
            ![v.tolerance, v.mean_tolerance, v.mean_vote_tolerance].iter().all(|t| *t > 0.0 && t.is_finite())
        }) {
            return Err("the tolerances of the sum vote must be positive".into());
        }
        if let DepthMethod::Propagation(p) = self.method
            && !(p.normal_deg > 0.0 && p.normal_deg <= 90.0)
        {
            return Err("the normal angle of the checks must be above 0 and at most 90 degrees".into());
        }
        if self.overlap_fill_below > self.neighbours_tried {
            return Err("the overlap fill-in threshold must be at most the neighbour count".into());
        }
        if !(self.shift_step_in > 0.0 && self.shift_step_out > 0.0) {
            return Err("the shift steps must be positive".into());
        }
        if let Some(b) = self.pass_b {
            if !matches!(self.method, DepthMethod::Propagation(_)) {
                return Err("variant a_b needs the propagation: pass B refines its maps".into());
            }
            if !(b.weight >= 0.0 && b.weight.is_finite() && b.tolerance > 0.0 && b.tolerance.is_finite())
                || !(1..=MAX_PASSES).contains(&b.passes)
            {
                return Err(format!(
                    "a value of pass B is out of range (weight at least 0, tolerance above 0, 1 to {MAX_PASSES} passes)"
                ));
            }
        }
        if let DepthMethod::Propagation(p) = self.method {
            if !(1..=MAX_PASSES).contains(&p.passes) {
                return Err(format!("the pass schedule multiplier of the propagation is 1 to {MAX_PASSES}"));
            }
            if p.min_side < 8 {
                return Err("the smallest level side of the propagation is at least 8 pixels".into());
            }
            if !(p.init_cone_deg > 0.0 && p.init_cone_deg < self.max_incidence_deg)
                || !(p.perturb_normal > 0.0 && p.perturb_normal <= 2.0)
                || !(p.depth_step > 0.0 && p.depth_step <= 100.0)
                || !(p.flat >= 0.0 && p.flat < 1.0)
            {
                return Err("a value of the propagation is out of range".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A later stage reads the values a map was made with from its header: every value comes
    /// back, and text that is not the canonical text of values is refused.
    #[test]
    fn parameters_read_back_from_their_canonical_text() {
        let mut p = DepthParams::with_settings(DepthSize::Quarter, FilterStrength::KeepDetail);
        p.relative_floor = 0.125;
        p.vote_support = (90.0, 10.5);
        p.overlap_grid = (4, 3, 2);
        assert_eq!(DepthParams::from_canonical(&p.canonical()), Ok(p));
        let text = p.canonical();
        for (key, value) in [("agreement", "2"), ("unknown", "1"), ("kernel", "other"), ("island_size", "11")]
        {
            let mut t = text.clone();
            t.insert(key.into(), value.into());
            assert!(DepthParams::from_canonical(&t).is_err(), "{key} = {value}");
        }
        let mut t = text;
        t.remove("best_k");
        assert!(DepthParams::from_canonical(&t).is_err());
        // The evidence vote reads back with its island size.
        let evidence = DepthParams { vote: None, ..p };
        assert_eq!(DepthParams::from_canonical(&evidence.canonical()), Ok(evidence));
        // The propagation reads back with its own values; the sweep's text has none of them,
        // and a propagation text without one is refused.
        let mut q = p;
        let prop = Propagation { passes: 2, depth_step: 1.5, ..Propagation::default() };
        q.method = DepthMethod::Propagation(prop);
        let text = q.canonical();
        assert_eq!(DepthParams::from_canonical(&text), Ok(q));
        assert!(p.canonical().keys().all(|k| !k.starts_with("propagation.")));
        let mut t = text.clone();
        t.remove("propagation.flat");
        assert!(DepthParams::from_canonical(&t).is_err());
        // Variant A+B reads back with the values of pass B; variant A has none of its keys, and
        // pass B on the sweep is refused.
        let ab = DepthParams { pass_b: Some(PassB { weight: 0.25, ..PassB::default() }), ..q };
        assert_eq!(DepthParams::from_canonical(&ab.canonical()), Ok(ab));
        assert!(q.canonical().keys().all(|k| k != "variant" && !k.starts_with("pass_b.")));
        assert!(DepthParams { method: DepthMethod::Sweep, ..ab }.check().is_err());
    }
}
