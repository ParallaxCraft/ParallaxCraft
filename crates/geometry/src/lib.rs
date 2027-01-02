#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Minimal solvers, robust estimation, model selection, and triangulation of ParallaxCraft
//! (plans/fv/platform.md §3.3 row `parallaxcraft-geometry`; plans/fv/sparse.md §5.4, §5.5).
//!
//! The ray solvers work on **unit rays** of central cameras, never on pixels divided by z, so
//! rays at 90° and past it work. The perspective solvers ([`fundamental`], [`pixel_homography`],
//! [`focal`]) work on undistorted pixels of frame sensors only, never on fisheye pixels. Every error that a threshold compares is a first-order error
//! in **stored-image pixels**: each observation carries its ray and the derivative of the ray
//! with respect to its pixel ([`observation::RayObservation`]), made by the camera model of
//! the caller. Rules of plans/fv/sparse.md §5.4 "Residuals by camera model":
//!
//! - epipolar models (the essential matrix): `q = b₂ᵀ E b₁`, `J = ∂q/∂(u₁, v₁, u₂, v₂)`, error
//!   `|q| ÷ ‖J‖`; a near-zero `‖J‖` gives no error (no evidence of translation), never an
//!   inlier;
//! - plane and rotation models (a 3 × 3 map `M` between rays with one sign `s` per
//!   hypothesis): `c = Tᵀ (b₂ × s M b₁)` with `T` a tangent basis at `b₂`, squared error
//!   `cᵀ (J Jᵀ)⁻¹ c`; a transferred ray that points away from the observed ray, or a singular
//!   `J Jᵀ`, gives no error.
//!
//! "In front" is the visibility rule of plans/fv/sparse.md §5.1.
//!
//! # Modules and their sources (D7: written from the papers, no code of another implementation)
//!
//! | Module | Method | Source |
//! | --- | --- | --- |
//! | [`sample`] | SplitMix64 with unbiased bounded draws (shared by C2 and C3) | Steele, Lea, Flood 2014 |
//! | [`observation`] | Unit rays with ∂ray/∂pixel, tangent bases | Design (sparse §5.4) |
//! | [`batch`] | The errors of one model over all ray correspondences, several at a time on the vector unit | The formulas of [`essential`] and [`homography`], bit for bit |
//! | [`essential`] | Five-point essential matrix by the action matrix of a Gröbner basis; linear least squares on 8 or more rays; decomposition to (R, t) with the cheirality test | Stewénius, Engels, Nistér 2006; Nistér 2004; Hartley and Zisserman 2004 §9.6 |
//! | [`pixel`] | Undistorted pixels with ∂(undistorted)/∂(stored); Hartley normalisation; whitened errors | Design (sparse §5.4); Hartley 1997 |
//! | [`fundamental`] | Seven- and eight-point F on undistorted pixels; the dominant-plane test of a sample and plane and parallax | Hartley and Zisserman 2004 §11.1, §13.3, Result 13.6; Hartley 1997; Chum, Werner, Matas 2005 |
//! | [`pixel_homography`] | Four-point and least-squares homography on normalised pixels with the oriented sign; its first-order error | Hartley and Zisserman 2004 §4.1, §4.4 |
//! | [`homography`] | Homography between rays (4 rays, DLT on homogeneous 3-vectors); decomposition to the physically admissible poses | Hartley and Zisserman 2004 §4.1; Ma, Soatto, Košecká, Sastry 2004 §5.3 |
//! | [`rotation`] | Rotation between rays from 2 or more pairs (orthogonal Procrustes) | Kabsch 1976; Umeyama 1991 |
//! | [`ransac`] | LO-RANSAC with an adaptive sample count and a cap | Fischler and Bolles 1981; Chum, Matas, Kittler 2003 |
//! | [`gric`] | Geometric robust information criterion; the selection rule with a margin toward the degenerate model (measured) | Torr 1998 |
//! | [`absolute`] | Absolute pose from 3 rays (P3P, own derivation of Grunert's problem to a quartic) in LO-RANSAC with MSAC scoring, refinement, the single-solution test, the inlier ladder | Grunert 1841; Haralick et al. 1994; Kabsch 1976; Chum, Matas, Kittler 2003; Torr and Zisserman 2000 |
//! | [`focal`] | P4Pf (known principal point, square pixels, no distortion): the null space of the projection rows and the row-orthogonality quadrics by an action matrix; robust estimation with the single-solution rule and the inlier ladder | Bujnak, Kukelova, Pajdla 2008; Larsson, Kukelova, Zheng 2017 (the problem and its null-space form; own derivation) |
//! | [`similarity`] | Robust similarity fit of two frames from shared points, centres and rotations; the rank test on its seven degrees of freedom; the held-out rule on disjoint sets | Umeyama 1991; Horn 1987; design (sparse §5.5) |
//! | [`maxflow`] | Maximum flow and the smallest minimum cut on a grid graph with whole-number capacities (the trees kept between paths) | Boykov and Kolmogorov 2004 |
//! | [`poly`] | Real roots of small polynomials: monotone intervals from the derivative's roots, safeguarded Newton | Design; Cauchy bound |
//! | [`triangulation`] | Triangulation angle, the linear multi-ray point, visibility | Design (sparse §5.5, §5.1) |
//!
//! All arithmetic is in f64 with a fixed order; no random source but [`sample::Sampler`],
//! seeded by the caller from a stable key (D24).

pub mod absolute;
pub mod batch;
mod decomp;
pub mod essential;
pub mod evidence;
pub mod focal;
pub mod fundamental;
pub mod gric;
pub mod homography;
pub mod maxflow;
pub mod observation;
pub mod pixel;
pub mod pixel_homography;
pub mod poly;
pub mod ransac;
pub mod rotation;
pub mod sample;
pub mod similarity;
pub mod triangulation;
