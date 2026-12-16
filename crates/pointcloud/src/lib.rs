#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Dense cloud blocks, the support-count histogram, and the confidence filter (plans/fv/dense.md
//! §5.11 "Saved confidence threshold" and "Point cloud output"; plans/fv/platform.md §3.3 row
//! `parallaxcraft-pointcloud`; MVP-C7).
//!
//! Layer 2: it reads and writes no files. Bytes come in and go out.
//!
//! # The cloud product, as far as C7 reads it
//!
//! A `dense_cloud` product header (scope: one component) names these payloads by role:
//!
//! - `points:000000`, `points:000001`, ...: blocks of points, a container of kind
//!   [`block::BLOCK_KIND`] each ([`block::PointBlock`]); the order of the roles is the order of
//!   the points. A block holds at most [`block::MAX_POINTS`] points.
//! - `support_histogram`: a plain artifact ([`histogram::SupportHistogram`]), made by the fusion
//!   commit from the full-resolution cloud, before any threshold. A cloud with no such payload
//!   has "not known" counts, never 0.
//!
//! - `levels` and `level:r…`: the octree with levels of detail, for display only ([`levels`]).
//!
//! and `usable.points`, the number of points, which the histogram total must equal.
//!
//! # The filter
//!
//! A point with support count `s` is kept when `s >= threshold` ([`ConfidenceThreshold::keeps`]);
//! the bound is inclusive. The point export and the cloud view also apply the saved maximum
//! when there is one (`min <= s <= max`, [`parallaxcraft_types::ConfidenceFilter`]). The filter reads; it never changes, copies, or deletes a point of a
//! stored cloud, so a lower value brings the points back. [`page::collect_kept`] is the one
//! filter function; the histogram, the counts, and the pages all agree with it by test.

pub mod block;
pub mod cloud;
pub mod histogram;
pub mod levels;
pub mod page;

pub use parallaxcraft_types::ConfidenceThreshold;

/// A cloud block, histogram, or cloud header that cannot be used.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CloudError {
    /// A support count of 0: a point is supported by at least one physical image.
    #[error("point {index} has support count 0: a point has at least one supporting image")]
    ZeroSupport { index: u64 },
    #[error("the cloud data is not valid: {0}")]
    Invalid(String),
    #[error("the cloud data is damaged: {0}")]
    Damaged(String),
}
