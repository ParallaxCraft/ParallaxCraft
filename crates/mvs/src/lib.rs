#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Multi-view stereo of ParallaxCraft: view selection, undistortion, depth maps, and the depth
//! filter (plans/fv/platform.md §3.3 row `parallaxcraft-mvs`; plans/fv/dense.md §5.10). This
//! is the MVP method of MVP-C5: pass A in each perspective depth view by one of two methods (the
//! step setting `method`: the plane sweep of the MVP, or the propagation of M4-03, pulled forward
//! as speed work), then the filter (variant A), four filter strengths; or, after pass A by
//! propagation, pass B ([`pass_b`]: the propagation again with a geometric term against the
//! neighbours' pass A maps) and then the filter (variant A+B, the step setting `variant`, M4-02).
//! All give the same product schema (`parallaxcraft_artifact::depth`).
//!
//! The crate does no file, artifact, or network access and builds for `wasm32`: the task
//! adapter in `parallaxcraft-pipeline` reads and writes artifacts and gives typed data.
//!
//! # The parts
//!
//! - [`plan`]: the frozen stage plan. Per reference image: its view at the chosen size, its
//!   neighbour list, and its proposal interval. Also the admissible interval of a ray
//!   ([`plan::admissible`]: the ray inside the work volume, as positive z).
//! - [`view`]: the depth views of an image (its one pinhole view, or the virtual views of a
//!   fisheye or very wide photo, M4-01), their resampling with the mask rule, and the owner rule.
//! - [`sweep`]: pass A, the plane sweep, with the cost and support rules ([`sweep::score`]), the
//!   normal fit ([`sweep::fit_normal`]), and the normal pass (`sweep::normal_pass`: the fit
//!   and the final evaluation, for both methods).
//! - [`propagate`]: pass A by propagation over a pyramid of levels, with its own cost
//!   ([`cost`]: images at the map size, an affine patch warp, the neighbours' costs
//!   combined) and its checks after each level ([`checks`]: the per-level tests and the seed of
//!   the next level); its module text is the method.
//! - [`pass_b`]: pass B of variant A+B, the propagation on the map size from the pass A map with
//!   the geometric term of each planned neighbour's pass A map added to the cost.
//! - [`vote`]: the sum vote of the filter over the stored levels (the default).
//! - [`filter`]: the geometric evidence test and the local-plane lookup (public: fusion and
//!   the surface use the same test), the evidence vote, small-region removal, the reduced levels,
//!   and the footprint summary.
//!
//! # Method
//!
//! **Views.** One perspective view per photo that fits one (every ray of its raster border within
//! 60° of the axis), at the chosen size (full, 1/2, 1/4, 1/8, 1/16 of
//! the photo side). The view has the calibration of the photo at that
//! level with no distortion. The photo is reduced by 2 × 2 box means to the level, then sampled
//! bilinearly at the distorted position of each view pixel, inside the checked valid region of
//! the calibration only (Hartley and Zisserman 2004, ch. 7). Masks: a view pixel is valid only
//! when every source pixel that contributes to it is (dense §5.10 "Masks"). Grey values are the
//! Rec. 601 luma of the stored (encoded) values in 8-bit grey levels: the matching cost is
//! invariant to gain and offset, so linear grey brings nothing here.
//!
//! **Neighbours** (row "Neighbour views"; Goesele et al. 2007). A candidate shares at least 50
//! tie points with the reference and at least a tenth of the best candidate's count. Its score
//! sums over the shared points the conditioning weight `min(θ/5°, 1)²` of the triangulation
//! angle θ times the scale agreement `min(r_a/r_b, r_b/r_a)` of the two distances. The chosen
//! neighbours are spread over the six angle bands 0–5, 5–10, 10–20, 20–40, 40–60, 60–180° by
//! the median angle (DP-008): the best remaining candidate of each band in turn. k is the step
//! setting `neighbours` (1 to 16, default 16). A view with fewer tie-point neighbours than
//! [`params::DepthParams::overlap_fill_below`] (default 1: a view with none) gets cameras of the
//! component added by their overlap with the reference view inside the work volume: an 8 × 6
//! grid of reference rays, 5 points on the admissible part of each (even in inverse depth), the
//! share that a camera sees (at least 5 %), times the weight of its median angle. The MVP tests
//! every camera of the component for this; a spatial index comes with M4. The list is frozen in
//! order of shared tie points, most first (equal counts in the stable physical-image order); an
//! absent neighbour is never replaced.
//!
//! Why the fill-in is only for a view with no tie-point neighbour (pxc-nihn, `phone-28` at 1/2,
//! propagation, on the GPU): filling every list up to k added 172 cameras to 27 lists. On a
//! close-up that shares its surface with one or two other photos, those cameras see other
//! surfaces, yet on blurred patches they still pass as inliers of 25 to 50 % of its pixels
//! (NCC ≥ 0.4 by chance), and these false inliers outvote the one true neighbour in the best-K
//! ranking. View 26 (one tie-point neighbour) passed the vote with 0.2 % of its pixels; with
//! the fill-in only for a view with none (none on `phone-28`), 1.5 %, and the mean share of the
//! 27 views that passes the vote rose from 8.2 % to 10.1 % (16: 2.0 to 10.4 %, 21: 1.9 to
//! 6.2 %, 27: 0.7 to 2.5 %; no view lost), with C5 1.8 times faster (fewer neighbours). Testing the fill-in on the
//! view's own sparse points with a resolution bound instead (a far camera seeing a close-up)
//! added even more cameras (202) and lost on most views. The reference app has no fill-in
//! (DP-008: tie points only) and keeps 10 to 23 % on these views with one to three neighbours.
//! With the default of 8 neighbours (pxc-r0pu) the fill-in rule and the tolerances below
//! together took the end-to-end test of C5 on `phone-28` (1/2, propagation, GPU) from a valid
//! share of 0.076 to 0.108 and from 8391 to 11143 tie points at valid pixels, all within 5 % in
//! both, the median of the per-map median errors 0.0003 and 0.0004.
//!
//! **Depth range** (row "Depth range"; "Admissible depth"). The proposal interval of a view is
//! the 2 % to 98 % quantile of the depths of the sparse points it observes (at least 10; else
//! the points of its neighbours projected into it), with the margin max(span/4, 1 % of the far
//! depth) added once above and 1.5 times below (DP-014). The admissible interval of a pixel is
//! its ray inside the work volume. The sweep clips the proposal interval to it; when that is
//! empty or there is none, the pixel samples its admissible interval alone. The propagation
//! searches the admissible and proposal intervals joined and stores only the depths inside the
//! volume: a surface past the volume gives no depth, not one on the volume's face (pxc-sxa3,
//! [`propagate`]).
//!
//! **Hypotheses** (paragraph "MVP depth method"). Fronto-parallel planes at depths spaced by
//! the projected shift: from depth z the next is z + s/g(z), with g the largest projection
//! speed |dq/dz| of the planned neighbours whose projection is in front and within the raster
//! (plus the window radius), checked again at the predicted depth. s is 1 view pixel inside the
//! proposal interval and 2 outside; the steps widen to keep 160 hypotheses per pixel, with at
//! most a quarter outside the proposal interval. A neighbour's part of the ray is cut where its
//! projection is not finite. Zero is never a hypothesis. Refinement: 4 rounds that each score
//! the midpoints between the best depth and its bracket ends, move to the better accepted one
//! or else halve the bracket; first on the sweep plane between the neighbouring hypotheses,
//! then, once the normal is fitted, with the fitted plane in half that bracket (a slanted
//! surface seen through a fronto-parallel window is biased).
//!
//! **Propagation** (the setting `method = propagation`; [`propagate`], pxc-07qz). Coarse to
//! fine over levels of the map down to 64 pixels a side; on each, red-black passes in which a
//! pixel takes the best of the planes of 24 fixed positions around it (the 8 cheapest,
//! intersected with its ray) and of 8 refinement hypotheses, scored by [`cost`] (Galliani et al.
//! 2015; Xu and Tao 2019). The per-level checks of [`checks`] remove bad pixels; the kept ones,
//! smoothed and upsampled, start the next level and are its prior. The maps name the kernel
//! [`params::PROPAGATION_KERNEL`] and its values; the sweep's normal pass does not run.
//!
//! **Cost** (row "Matching cost"; Yoon and Kweon 2006). (1 − NCC)/2 in [0, 1] over a 5 × 5
//! window with bilateral weights `exp(−d²/(2·2²) − Δg²/(2·12²))` (d in pixels from the centre,
//! Δg the grey difference to the centre, 8-bit levels), taken from the reference patch. The
//! weighted means, variances, and covariance use the same weights over the same valid sample
//! pairs. Each sample is carried into the neighbour by its own plane intersection (the exact
//! homography); it needs a finite positive intersection, a positive z in the neighbour, and a
//! valid bilinear footprint. No cost: more than 60 % of the samples invalid, fewer than 5
//! valid, a flat patch in either image (weighted σ below 0.0025 × (grey range + 1)/256, the
//! grey range of the view, DP-005), a hypothesis behind the neighbour, or a plane more than
//! 80° from the reference or the neighbour ray.
//!
//! **Support** (row "Depth and normal per pixel"; DP-006 start values). The relative threshold
//! max(1.15 × best, 0.1) only ranks. Ranking cost: the mean of the K′ = min(10, planned
//! neighbours) smallest entries, an entry being a cost within the relative threshold (capped at
//! the rejection cost 0.5) or else the rejection cost; a missing view counts as the rejection
//! cost, so it never shrinks the denominator. Inliers: among those K′ entries, the costs within
//! the relative threshold and at most the absolute bound 0.3 (NCC ≥ 0.4). A hypothesis needs
//! one inlier neighbour image. Equal costs follow the stable physical-image order; equal ranks
//! keep the nearer depth.
//!
//! **Normal** (paragraph "MVP depth method"). A plane is fitted to the points of the valid
//! pixels connected to the pixel within a 5 × 5 window (4-connectivity, never across an
//! invalid pixel). A point is accepted when its distance from the reference point is at most
//! 4 × its pixel distance × the lateral footprint (z/√(fx·fy)), so a point past a depth step is
//! not, and in each of up to 3 trimmed least-squares rounds when its plane residual is at most
//! 2 × the sample radius. The reference pixel is always in: when it fails, no plane. At least 6
//! points, and a second variance of at least (footprint/2)² (the points do not lie on a line).
//! The normal faces the camera and is at most 80° from the ray. No plane, no depth. The final
//! hypothesis (the swept depth with the fitted normal) is scored again; its inliers are stored.
//!
//! **Geometric evidence** (paragraph "Geometric evidence"). [`filter::lookup`] intersects the
//! query ray with the tangent planes of the valid samples of its 2 × 2 cell that are continuous
//! with the owner sample (the nearest one, which must be valid), weighted bilinearly; the
//! largest interpolation distance is one sample spacing. The sample radius is the 3D spacing to
//! the adjacent valid samples, at least one lateral footprint and at most √10 of them (DP-020).
//! Distances along the ray agree within 2 × the larger sample radius (DP-020); then support
//! needs normals within 60° and the reprojection of the measured point within 4 view pixels of
//! the reference pixel, else the result is incompatible. Nearer: occluded; farther:
//! see-through. Continuity rule: adjacent samples each lie within 2 × the larger sample radius
//! of the other's tangent plane, with normals within 45°.
//!
//! The normal and reprojection tolerances (pxc-nihn) were 45° and 2 pixels. Against truth on a
//! synthetic scene with an occluder and slanted planes (8 photos of 480 × 360, propagation, the
//! photos blurred by 2 and 5 passes of a 3 × 3 box), 60° and 4 pixels keep 90.7 % and 85.9 % of
//! the true surface against 89.6 % and 84.1 %, with 0.20 % and 0.24 % of the kept depths more
//! than 3 % off against 0.15 % and 0.18 %; with no normal test the off share doubles (0.30 %,
//! 0.39 %), so the normal test stays. The reprojection test alone changes nothing there, but on
//! `phone-28` at 1/2, where calibration residuals reach about a pixel, the two together raise
//! the mean kept share (before small-region removal) by 26 %, most on the blurred views.
//!
//! **Filter** (row "Filter"). The default is the sum vote ([`vote`], pxc-i7nj): every stored
//! level of a pass A map (the map size and, for the propagation, its own results at 1/2 and 1/4)
//! is voted on by the planned neighbours' pass A maps, each neighbour's depth looked up from its
//! finest level down; support, a neighbour seeing past the point, a neighbour surface short of
//! it, no depth, and occlusion of the point by a neighbour's pixels each weigh more when the
//! neighbour is an inlier of the pixel on that level ([`params::SumVote`]: +100/+15, −50/−15,
//! −50/−5, −50/0, −12/−4 per occluding pixel); a sum below 1 deletes the pixel, and 4-connected
//! islands of at most 6 kept pixels (`keep_detail`; 24 `balanced`, 96 `remove_more`, none `off`)
//! are deleted on every level. Normals take no part. Against the evidence vote below, on the same
//! pass A maps (`phone-28` at 1/2 by propagation): the mean stored share 29.5 → 33.5 % (the
//! reference's 19.7 %), every view higher; of the reference's own samples we hold 76.5 → 80.7 %,
//! with the same depth agreement (median 0.07 %); on the `phone-42-checker` board, its share
//! 0.58 → 0.62 with the depth error p50/p90/p99 0.39/1.24/2.90 → 0.40/1.23/2.39 mm, and the C6
//! cloud's board RMS 1.74 → 1.16 mm.
//!
//! The evidence vote ([`params::DepthParams::vote`] None; [`filter::finish`]): each valid pass
//! A sample is tested against the committed pass A map of each planned neighbour (Schönberger et
//! al. 2016). Weights (DP-020 without its penalties for occlusion and no depth): support +100
//! from an inlier view, +15 from another; see-through and incompatible −50 and −15. A sample is
//! kept with support from at least one physical neighbour whose ray meets the reference ray at
//! the point at 3° or more (the smallest triangulation angle that counts), and a weighted support
//! share above 50 %. Then small-region removal takes away 8-connected regions (joined by the
//! continuity rule) below the island size of the filter strength, at the chosen size, by their
//! total size: `off` none, `keep_detail` fewer than 10 samples, `balanced` fewer than 40,
//! `remove_more` fewer than 160; a thin structure connected to a larger region stays. The
//! confidence of both votes is 1 + the supporting neighbours, saturated at 255; the vote runs at
//! every strength, `off` included.
//!
//! The evidence vote's island sizes grow by 4 (twice the side of a region) and were measured
//! against truth on the synthetic scenes of `parallaxcraft-synth` (12 photos of 600 × 450,
//! rendered, maps at 1/2 and 1/4, the share of kept samples whose depth is more than 3 % off):
//! on the plane that share falls
//! from 0.74 % with no removal to 0.10 % at 10 and 0.01 % at 40, and no larger size changes it
//! (completeness 98.9 % to 98.8 %); on the box stack, whose MVP maps are fragmented, it falls
//! from 2.9 % to 2.1 % at 10, 0.75 % at 40, and 0 at 160 at both sizes, while the accurate
//! samples fall to 57 %, 23 %, and 4 % of those with no removal. So `balanced` is the first size
//! past which a clean surface loses no more outliers, and `remove_more` the first that keeps no
//! outlier on the box stack. M4 measures them again with its method.
//!
//! **Levels** (row "Storage"). With the sum vote the 1/2 and 1/4 levels of a propagation map are
//! its own voted levels. Otherwise they are reduced from the filtered map: in
//! each 2 × 2 group the valid samples continuous with the nearest one form one local surface,
//! and the coarse pixel's ray is intersected with its mean plane; the confidence is the
//! smallest of the group. **Footprint summary** (dense §5.11): the work volume is cut into at
//! most 512 bins (cells as near to cubes as fit, the side grown by 5 % steps until the count
//! fits); per occupied bin, the count and median of the tangent-plane footprint
//! z/√(fx·fy)/√|cos θ| of the map's samples.
//!
//! All values are in [`params::DepthParams`] and its canonical text, which the task keys and the
//! map headers hold; the rules have the version [`params::KERNEL`]. The values that the
//! subplan gives are Proposals or reference values (DP-005, DP-006, DP-008, DP-014, DP-020); the
//! others are this package's working start values on the synthetic scenes, which M4 confirms or
//! replaces against truth.
//!
//! The method is written from the papers and the plan, not from any implementation (D7, D10):
//! Collins 1996 (space-sweep), Gallup et al. 2007 (multiple sweeping directions), Goesele et
//! al. 2007 (view selection), Yoon and Kweon 2006 (adaptive support weights), Schönberger et
//! al. 2016 (view selection and filtering), Hartley and Zisserman 2004.
//!
//! # On the GPU
//!
//! With the feature `gpu`, [`gpu`] has the same methods on the GPU (plans/speed.md §S4): pass A
//! (the sweep and the normal pass; the levels of the propagation, `gpu::propagate`)
//! and the evidence vote's evidence as WGSL kernels, checked against these CPU kernels in a
//! stated band, with the vote and the rest of the filter shared ([`filter::votes`] and
//! [`filter::finish`]). The sum vote runs on the CPU; its GPU form is pxc-opeq's.
//!
//! **Virtual views** (M4-01, dense §5.10 "Virtual views"). A fisheye, or a frame camera that does
//! not fit one view, is read through the virtual perspective views of the camera's function
//! (`parallaxcraft_camera::virtual_views`: cube faces, cut into smaller views of their own axes
//! where the lens's sampling varies past [`view::VIEW_SAMPLING_BOUND`] over a face, each sampled
//! within that bound of the photo at the chosen size both ways, overlap of 8 view pixels, at
//! most [`view::VIEW_MAX_PIXELS`] each), which cover its whole valid region; the plan states the
//! covered share. A place of the physical
//! image belongs to one view, its owner ([`view::owner_view`]: the view whose raster holds it,
//! then the axis closest to its ray, then the lower view id): the filter's vote, the footprint,
//! fusion and the colours read the owner only, so a neighbour image gives one cost and one vote
//! however many views it has. Each view has its own neighbours (from the tie points it owns), and
//! a neighbour with virtual views is read through one view of its photo directed at the reference
//! view's footprint ([`view::neighbour_view`]: stereographic for the propagation, so that it holds
//! footprints of any width, perspective for the sweep). A view's map counts its depth
//! in places of the physical grid (`places` of its header), and C6 extracts its points over those
//! places (`parallaxcraft_fusion::cloud::owner_samples`).
//!
//! # Not in this version
//!
//! Tiles of the filter (M4-10): the finest level of the propagation runs in bands
//! ([`propagate::Tiles`]), the filter's vote on the whole map.

pub mod checks;
pub mod cost;
pub mod filter;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod params;
pub mod pass_b;
pub mod plan;
pub mod propagate;
pub mod sweep;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;
pub mod view;
#[cfg(test)]
mod views_tests;
pub mod vote;

pub use params::{
    DepthMethod, DepthParams, DepthSize, FilterStrength, KERNEL, PROPAGATION_KERNEL, PassB, Propagation,
    Variant, VoteRadius,
};
