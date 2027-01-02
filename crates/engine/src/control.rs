//! Job control from a front end that runs commands in a thread of its own (the GUI; app
//! subplan §3.5 "Job control in the first version"): the job of a command runs in this process,
//! and another thread pauses or cancels it and reads its progress through a [`JobControl`].

use std::path::Path;
use std::sync::Arc;

use parallaxcraft_client::{Command, CommandResult, EngineClient, JobControl, Query, QueryResult, Snapshot};
use parallaxcraft_jobs::JobId;
use parallaxcraft_project::OpenMode;

use crate::{Engine, EngineError, Execution, InProcessClient, report_of};

/// Opens a project for writing, with the pause flag and the progress watcher of `control`.
pub fn open_write(
    path: &Path,
    node: &str,
    execution: &Execution,
    control: &Arc<JobControl>,
) -> Result<Engine, EngineError> {
    Ok(attach(Engine::open(path, OpenMode::Write, node, execution.clone())?, control))
}

/// Gives the coordinator of `engine` the pause flag and the progress watcher of `control`.
pub(crate) fn attach(mut engine: Engine, control: &Arc<JobControl>) -> Engine {
    let epoch = engine.project().epoch().unwrap_or(0);
    engine.coord.set_pause_request(Some(control.pause.clone()));
    let watcher = Arc::clone(control);
    let meter = Arc::clone(&engine.meter);
    engine.coord.set_observer(Some(Box::new(move |state, seq, waiting| {
        let mut result = report_of(state);
        result.waiting = waiting.map(str::to_owned);
        if let Some(m) = meter.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
            result.time = Some(Box::new(m.read(state)));
        }
        watcher.publish(Snapshot { epoch, seq, result });
    })));
    engine
}

/// A resume needs a paused job: a running, cancelled, or ended job is refused with the reason.
pub(crate) fn refuse_unpaused(engine: &Engine, job: JobId) -> Result<(), EngineError> {
    let state = engine.coord.head(job).ok_or_else(|| EngineError::Refused(format!("no job {job}")))?;
    if state.cancelled {
        return Err(EngineError::Refused(format!("job {job} was cancelled: a cancelled job is not resumed")));
    }
    if state.status != parallaxcraft_jobs::JobStatus::Paused {
        return Err(EngineError::Refused(format!("job {job} is not paused")));
    }
    Ok(())
}

/// An in-process client whose commands run under one [`JobControl`]: the front end keeps a
/// clone of the control to pause or cancel the job of the command that runs, and to read its
/// progress. The control is reset at the start of each command.
#[derive(Debug)]
pub struct ControlledClient {
    pub client: InProcessClient,
    pub control: Arc<JobControl>,
}

impl EngineClient for ControlledClient {
    fn execute(&mut self, command: Command) -> CommandResult {
        self.control.reset();
        self.client.execute_with(command, &self.control)
    }

    fn query(&mut self, query: Query) -> QueryResult {
        self.client.query(query)
    }
}
