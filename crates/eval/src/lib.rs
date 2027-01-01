#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The one evaluator of ParallaxCraft, v0 (plans/fv/evaluation.md §8.3, §8.4, §10 row M0-08;
//! plans/plan.md §8.6, §8.7, §8.9). A dev crate: no production crate depends on it.
//!
//! What it holds, and in which module:
//!
//! - [`board`]: the truth checks of `phone-42-checker`: its printed board of known geometry
//!   against C3, C5, C6 and C8.
//! - [`analytic`]: the independent truth. The stated projection equations of
//!   `docs/conventions.md`, written out again here. This crate does not depend on
//!   `parallaxcraft-camera`, so analytic truth can never call the code it checks.
//! - [`manifest`]: the fixture manifests, `tests/fixtures/<name>.toml` (plan §8.7 rule 1).
//! - [`fixture`]: opening a fixture: its checksums first, then two views. The pipeline view
//!   holds only the reconstruction inputs (the photos folder); truth and comparison artifacts
//!   go to the evaluator view only.
//! - [`truth`]: readers of the truth files, converted once into the conventions of plan §3.8.
//! - [`align`]: the one alignment per reconstruction (plan §8.7 rule 4, E §8.4 "Alignment").
//! - [`record`]: result records (passed, failed, not run, and "reported" for a value that has
//!   no bar) and the report.
//! - [`cases`]: the one place where a stage adds its measure case and its `phone-28` product
//!   check. A slot with no measure reads "not run", never a simpler measure.
//! - [`accuracy`]: `cargo xtask accuracy`: every manifest and every case, into records and a
//!   report.
//! - [`nightly`]: the tier 1 frame: `phone-28` through the current graph, then its checks.
//! - [`held_out`]: `cargo xtask held-out`: C1 to C10 on photo sets that no value was chosen on.
//! - [`surface`]: the dense and surface measure on a rendered scene (accuracy, completeness,
//!   F-score at the manifest's distance), for a mesh and for a point cloud.
//! - [`depth`]: the depth measure on a rendered scene: each map lifted and aligned, its
//!   triangles and footprints rasterised into the truth views; valid, correct, and false shares.
//! - [`dense_reference`]: the reference's stored depth maps and clouds through the same depth
//!   and cloud measures, after the one alignment of their own cameras (tier 2R).
//! - [`depth_judge`]: C5 judged as the reference's maps were (AV-026): a 64 × 48 grid per map
//!   against the analytic depth of the truth camera, after the centre-spread scale.
//! - [`products`]: the `phone-28` product checks of C1, C4 to C7, C9, and C11 to C13.
//! - [`exports`]: the export files of a run opened in independent readers (C11 to C13).
//! - [`ortho`]: the plan-view orthomosaic measure: the ideal image in the fixed evaluation grid,
//!   our mosaic sampled at the mapped pixel centres, the tile shift and the coverages.
//! - [`frozen`]: the frozen rendered scenes written again (their generator's texture and the
//!   scene seen from above), the truth of [`ortho`].
//! - [`ortho_bench`]: the two workflow requests of the orthomosaic benchmark.
//! - [`stage_measure`]: the C2+C3 values of `cargo xtask measure c23` per photo and photo pair,
//!   against the reference run's tie points and cameras.
//!
//! # Choices where the plan is silent (bead `pxc-qz7`)
//!
//! - **A value with no bar** (D23: the MVP measures have no bar) has the state `reported`: it
//!   is neither "passed" nor "failed".
//! - **A checksum mismatch** is `failed` (the input under test is not the pinned one); a file
//!   that is a Git LFS pointer, or missing, is `not run` ("fixture not fetched"): plan §8.6,
//!   "an external download that is not there is not run".
//! - **Result files**: `results.json` (an array of records, pretty JSON) and `report.md`, in the
//!   output folder that the caller names (`cargo xtask accuracy` defaults to
//!   `target/accuracy/`).
//! - **Manifest hashes**: the frozen fixtures carry SHA-256 lists (`SHA256SUMS`,
//!   `files.sha256`), checked as they are. Our own generated scenes use BLAKE3 (plan §3.8).

pub mod accuracy;
pub mod align;
pub mod analytic;
pub mod board;
pub mod camera_model;
pub mod cases;
pub mod dense_reference;
pub mod depth;
pub mod depth_judge;
pub mod exports;
pub mod fixture;
pub mod frozen;
pub mod height_bench;
pub mod held_out;
pub mod manifest;
pub mod nightly;
pub mod orientation;
pub mod ortho;
pub mod ortho_bench;
pub mod products;
pub mod record;
pub mod same_input;
pub mod stage_measure;
pub mod surface;
pub mod thin;
pub mod tier2r;
pub mod truth;

/// The evaluator version, written into every result record. A change of a measure definition,
/// of the alignment, or of a truth reader changes it (plan §8.6: a changed evaluator makes the
/// records stale).
pub const EVALUATOR_VERSION: &str = "parallaxcraft-eval/1";
