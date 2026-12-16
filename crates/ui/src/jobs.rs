//! The job state the Jobs pane shows, and the close rule (app subplan §3.5 "Job state shown",
//! "Job control in the first version").
//!
//! - A job ends only by its durable final result (the answer of the command that ran it, or a
//!   status whose result is final), never by a progress value or the end of one stage.
//! - Snapshots apply in the order of the job system: an older one never replaces newer state;
//!   numbers of different epochs are never compared (a new epoch is a new snapshot).
//! - A value that is not known shows "not known", never zero.
//! - The window closes during a job only when its pause or cancel is durable.

use parallaxcraft_client::{CommandResult, Snapshot, Status};
use parallaxcraft_commands::enabled::JobControlState;

/// The job of this process that the Jobs pane follows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JobView {
    /// The job id, once the engine has named it.
    pub job: Option<String>,
    /// The command that runs it (`pipeline.run`, ...).
    pub command: String,
    /// The newest progress snapshot applied.
    pub snapshot: Option<Snapshot>,
    /// The durable final result, once it has come.
    pub result: Option<CommandResult>,
    /// The command runs in this process now.
    pub running: bool,
}

impl JobView {
    /// A job that starts with a command of this process.
    pub fn started(command: &str) -> Self {
        Self { command: command.into(), running: true, ..Self::default() }
    }

    /// Applies a snapshot if it is newer than the one shown. A snapshot after the final result
    /// changes nothing.
    pub fn apply_snapshot(&mut self, s: Snapshot) -> bool {
        if self.result.is_some() || self.snapshot.as_ref().is_some_and(|old| !s.newer_than(old)) {
            return false;
        }
        if self.job.is_none() {
            self.job = s.result.job.clone();
        }
        self.snapshot = Some(s);
        true
    }

    /// Applies the answer of the command that ran the job: its durable end (or the paused
    /// result, which ends the call and not the job).
    pub fn apply_final(&mut self, result: CommandResult) {
        self.running = false;
        if result.job.is_some() {
            self.job = result.job.clone();
        }
        self.result = Some(result);
    }

    /// What the Jobs pane shows as the state.
    pub fn shown(&self) -> Option<&CommandResult> {
        self.result.as_ref().or(self.snapshot.as_ref().map(|s| &s.result))
    }

    /// The state that the enabled rule of the job controls reads.
    pub fn control_state(&self) -> Option<JobControlState> {
        self.job.as_ref()?;
        if self.running {
            return Some(JobControlState::Running);
        }
        match self.result.as_ref().map(|r| r.status) {
            Some(Status::Paused) => Some(JobControlState::Paused),
            Some(Status::Running) => Some(JobControlState::Running),
            _ => Some(JobControlState::Ended),
        }
    }
}

/// A count for the user: the number, or "not known" when the engine gave none. Never 0 for
/// an unknown value.
pub fn count_text(value: Option<u64>) -> String {
    value.map_or_else(|| "not known".to_string(), |v| v.to_string())
}

/// What a close request during a job turned into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseState {
    /// No close was asked for.
    Open,
    /// The three choices are shown: keep the window open, pause and close, cancel and close.
    Asking,
    /// A pause was asked; the window waits until it is durable.
    Pausing,
    /// A cancel was asked; the window waits until it is durable.
    Cancelling,
    /// The window may close.
    MayClose,
}

/// The choice of the close question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseChoice {
    KeepOpen,
    PauseAndClose,
    CancelAndClose,
}

/// The close rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CloseRule {
    pub state: CloseState,
}

impl Default for CloseRule {
    fn default() -> Self {
        Self { state: CloseState::Open }
    }
}

impl CloseRule {
    /// A close request: with no job running here the window may close; else the user chooses.
    pub fn request(&mut self, job_running: bool) {
        self.state = match (self.state, job_running) {
            (_, false) => CloseState::MayClose,
            (CloseState::Open | CloseState::MayClose, true) => CloseState::Asking,
            (waiting, true) => waiting,
        };
    }

    /// The user's choice. The pause or cancel itself is the caller's to send.
    pub fn choose(&mut self, choice: CloseChoice) {
        if self.state != CloseState::Asking {
            return;
        }
        self.state = match choice {
            CloseChoice::KeepOpen => CloseState::Open,
            CloseChoice::PauseAndClose => CloseState::Pausing,
            CloseChoice::CancelAndClose => CloseState::Cancelling,
        };
    }

    /// The job's command has answered: its pause or cancel is durable in the job system (the
    /// engine answers only then). A job that ended on its own lets the window close too.
    pub fn job_ended(&mut self, result: &CommandResult) {
        let durable = result.status != Status::Running;
        if matches!(self.state, CloseState::Pausing | CloseState::Cancelling) && durable {
            self.state = CloseState::MayClose;
        }
    }

    pub fn may_close(&self) -> bool {
        self.state == CloseState::MayClose
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(epoch: u64, seq: u64, status: Status) -> Snapshot {
        let mut result = CommandResult::new("job.status", status);
        result.job = Some("1".into());
        Snapshot { epoch, seq, result }
    }

    /// An older snapshot never replaces newer state; a new epoch is newer; after the final result
    /// no snapshot changes what is shown (a late answer is dropped).
    #[test]
    fn snapshots_apply_in_order_and_never_after_the_end() {
        let mut v = JobView::started("pipeline.run");
        assert!(v.apply_snapshot(snap(3, 5, Status::Running)));
        assert!(!v.apply_snapshot(snap(3, 4, Status::Running)), "older in the same epoch");
        assert!(!v.apply_snapshot(snap(2, 99, Status::Running)), "an older epoch, whatever its number");
        assert!(v.apply_snapshot(snap(4, 1, Status::Running)), "a new epoch");
        let mut end = CommandResult::new("pipeline.run", Status::Ok);
        end.job = Some("1".into());
        v.apply_final(end);
        assert!(!v.apply_snapshot(snap(4, 2, Status::Running)), "nothing after the durable end");
        assert_eq!(v.shown().map(|r| r.status), Some(Status::Ok));
        assert_eq!(v.control_state(), Some(JobControlState::Ended));
    }

    /// The window never closes before the pause is durable: progress, or the end of the request
    /// to pause, is not enough; the job's answer is.
    #[test]
    fn no_close_before_the_durable_pause() {
        let mut rule = CloseRule::default();
        rule.request(true);
        assert_eq!(rule.state, CloseState::Asking);
        rule.choose(CloseChoice::PauseAndClose);
        assert!(!rule.may_close(), "asked, not durable");
        rule.request(true);
        assert_eq!(rule.state, CloseState::Pausing, "a second close request keeps waiting");
        rule.job_ended(&CommandResult::new("pipeline.run", Status::Paused));
        assert!(rule.may_close());

        let mut keep = CloseRule::default();
        keep.request(true);
        keep.choose(CloseChoice::KeepOpen);
        assert_eq!(keep.state, CloseState::Open);
        keep.request(false);
        assert!(keep.may_close(), "no job: the window closes");
    }

    #[test]
    fn an_unknown_count_is_not_zero() {
        assert_eq!(count_text(None), "not known");
        assert_eq!(count_text(Some(0)), "0");
    }
}
