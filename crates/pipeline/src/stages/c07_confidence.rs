//! C7 saved confidence threshold: a setup edit, not a task (plans/fv/jobs.md §4.4; dense
//! §5.11). The package has no task kind and no stage code: the workflow model checks its value
//! (1 to 255, `workflow::parse_toml`), the engine commits it as a setup edit before the job
//! (`Engine::save_confidence_threshold`), and consumers read the effective value from the
//! pinned revision (`Revision::effective_confidence_threshold`; `StageInfo::settings`). The
//! value type, its default, and its bound are `parallaxcraft_types::ConfidenceThreshold`; the
//! filter and the histogram are in `parallaxcraft-pointcloud`.

use parallaxcraft_store::TempScope;

use crate::info::C07 as INFO;
use crate::stage::{Assembled, Planned, StageError, StageInfo, StageInputs, StagePackage};
use crate::task::TaskKind;

/// The registry entry of C7. A job never plans or assembles it.
#[derive(Debug)]
pub struct ConfidenceStage;

pub static STAGE: ConfidenceStage = ConfidenceStage;

const NO_JOB: &str = "c07 is a setup edit: it is never a step of a job";

impl StagePackage for ConfidenceStage {
    fn info(&self) -> &'static StageInfo {
        &INFO
    }

    fn kinds(&self) -> &'static [&'static dyn TaskKind] {
        &[]
    }

    fn plan(&self, _inputs: &StageInputs<'_>) -> Result<Planned, StageError> {
        Err(StageError::Invalid(NO_JOB.into()))
    }

    fn assemble(&self, _inputs: &StageInputs<'_>, _scope: &TempScope) -> Result<Assembled, StageError> {
        Err(StageError::Invalid(NO_JOB.into()))
    }
}
