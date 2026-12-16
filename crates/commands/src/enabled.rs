//! The enabled rule of registered commands (app subplan §6.5 "Enabled state"): each menu item
//! asks the registry if its command can run in the current state, and shows the reason when it
//! cannot. A disabled entry means that the operation cannot run now (no project, a read-only
//! project, a job that runs, a missing input); it never stands for a feature that is not
//! finished (D12.2). The rule only guides the front end: the engine checks again and refuses.

use crate::{COMMANDS, CommandInfo};

/// The setting that `products.list` puts on the current orientation when the model frame of the
/// block belongs to it: the component of that frame.
pub const MODEL_FRAME_SETTING: &str = "model_frame_component";
/// The count that `products.list` puts beside it: the tie points of that component outside its
/// work volume, which the dense steps leave out.
pub const OUTSIDE_COUNT: &str = "tie_points_outside_work_volume";

/// What the enabled rule reads: the state of the client, as the engine gave it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnabledContext {
    /// A project is open.
    pub project: bool,
    /// Why the open project is read-only (the engine's reason), if it is.
    pub read_only: Option<String>,
    /// A job runs in this process.
    pub job_running: bool,
    /// The job shown can be paused, resumed, or cancelled.
    pub job: Option<JobControlState>,
    /// The inputs the block has for a step that needs them.
    pub block: BlockInputs,
}

/// What the block of the open project holds that a step needs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockInputs {
    /// It has a current orientation.
    pub orientation: bool,
    /// Its model frame belongs to that orientation.
    pub model_frame: bool,
}

/// The state of the job that a job control command acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobControlState {
    Running,
    Paused,
    /// Ended (ok, partial, failed, or cancelled): nothing to control.
    Ended,
}

/// Commands that need no open project.
const NO_PROJECT: &[&str] = &["project.create", "project.open", "pipeline.run"];

/// Whether a command can run now; `Err` gives the reason, in words for the user.
pub fn enabled(id: &str, cx: &EnabledContext) -> Result<(), String> {
    let Some(info) = info(id) else {
        return Err(format!("{id} is not a registered command"));
    };
    let job_control = matches!(id, "job.pause" | "job.resume" | "job.cancel");
    if !cx.project && !NO_PROJECT.contains(&id) {
        return Err("No project is open.".into());
    }
    if info.edits
        && let Some(reason) = &cx.read_only
    {
        return Err(format!("The project is read-only: {reason}."));
    }
    if job_control {
        return match (id, cx.job) {
            (_, None) => Err("No job is selected.".into()),
            ("job.pause", Some(JobControlState::Running)) => Ok(()),
            ("job.pause", Some(_)) => Err("The job does not run.".into()),
            ("job.resume", Some(JobControlState::Paused)) => Ok(()),
            ("job.resume", Some(_)) => Err("The job is not paused.".into()),
            (_, Some(JobControlState::Ended)) => Err("The job has ended.".into()),
            _ => Ok(()),
        };
    }
    if info.edits && cx.job_running {
        return Err("A job runs. Wait for it to end, or pause or cancel it.".into());
    }
    if id == "depth_maps.build" {
        if !cx.block.orientation {
            return Err("The block has no orientation: orient the images first.".into());
        }
        if !cx.block.model_frame {
            return Err("The orientation has no model frame: set the model frame first.".into());
        }
    }
    Ok(())
}

/// The registry entry of a command id.
pub fn info(id: &str) -> Option<&'static CommandInfo> {
    COMMANDS.iter().find(|c| c.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every edit is refused in a read-only process with the engine's reason; a read is not.
    #[test]
    fn a_read_only_project_disables_every_edit_with_its_reason() {
        let cx = EnabledContext {
            project: true,
            read_only: Some("another process has the project open for writing".into()),
            ..EnabledContext::default()
        };
        for c in COMMANDS {
            let r = enabled(c.id, &cx);
            if c.edits {
                let reason = r.expect_err(c.id);
                assert!(reason.contains("another process"), "{}: {reason}", c.id);
            } else if !matches!(c.id, "job.pause" | "job.resume" | "job.cancel") {
                assert_eq!(r, Ok(()), "{}", c.id);
            }
        }
    }

    /// Continue is enabled only for a paused job, pause only for a running one (app §3.5).
    #[test]
    fn job_controls_follow_the_job_state() {
        let cx = |job| EnabledContext { project: true, job: Some(job), ..EnabledContext::default() };
        assert!(enabled("job.pause", &cx(JobControlState::Running)).is_ok());
        assert!(enabled("job.resume", &cx(JobControlState::Running)).is_err());
        assert!(enabled("job.resume", &cx(JobControlState::Paused)).is_ok());
        assert!(enabled("job.cancel", &cx(JobControlState::Paused)).is_ok());
        assert!(enabled("job.cancel", &cx(JobControlState::Ended)).is_err());
    }
}
