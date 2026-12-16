use serde::{Deserialize, Serialize};

/// The solution status of a published product or stage result (plans/plan.md §4.3). It is
/// separate from the execution outcome of the tasks: a complete task ledger is not a complete
/// solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolutionStatus {
    /// Every planned item has a result and the solution conditions of the stage hold.
    Complete,
    /// A finished, checked product with counted and named gaps or unresolved limits. Never work
    /// in progress.
    Partial,
    /// No valid solution: nothing is published.
    Failed,
}

/// The chain status that the output state of a segment carries (plans/fv/jobs.md §4.3 "A chain
/// in the frozen plan"): `continue`, or `done` with its reason. `done` means only that no
/// further segment is planned; it does not mean that the solution is accepted (`stalled`,
/// `singular`, and `maximum_length` are unsuccessful ends of the chain, not task failures).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChainStatus {
    /// The next segment runs from this state.
    Continue,
    /// Done: the method converged.
    Converged,
    /// Done: no more images can be added (an incremental reconstruction).
    NoMoreImages,
    /// Done: the chain reached its maximum length without convergence.
    MaximumLength,
    /// Done: repeated rejection or stagnation.
    Stalled,
    /// Done: the problem is singular (rank or conditioning).
    Singular,
}

impl ChainStatus {
    /// No further segment is planned.
    pub fn done(self) -> bool {
        self != ChainStatus::Continue
    }
}

/// What is known of the relation of a frame to the physical world (plans/plan.md §3.4). A
/// numeric scale of 1, or no scale, never makes a frame "scaled".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameStatus {
    /// Model units: no physical scale is known (the model frame).
    ScaleNotKnown,
    /// A physical scale is known from evidence (the local metric frame).
    Scaled,
    /// Scale and a coordinate system with a known datum are known from evidence.
    Georeferenced,
}
