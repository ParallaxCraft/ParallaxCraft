//! The Log pane's messages: levels, a level and text filter, repeats counted (app subplan §6.5
//! pane table, row "Log"). The messages are craft-ui's [`LogEvent`]s; the pane shows them in
//! craft-ui's [`EventList`](craft_ui::list::EventList) as a console, oldest first.

use std::borrow::Cow;

use craft_ui::list::{EventLogState, LogEvent};
use parallaxcraft_client::{CommandResult, Status};

/// The level of a message.
pub use craft_ui::list::EventLevel as Level;

/// Messages kept at most.
pub const KEPT: usize = 2000;

/// The word of a level, in English (the pane translates it).
pub fn word(level: Level) -> &'static str {
    match level {
        Level::Info => "Info",
        Level::Warning => "Warning",
        _ => "Error",
    }
}

/// The messages and the filter of the pane.
#[derive(Clone, Debug, Default)]
pub struct Log {
    events: Vec<LogEvent>,
    next_id: u64,
    /// The lowest level shown.
    pub state: EventLogState,
    /// Shown messages contain this text (case ignored).
    pub filter: String,
}

impl Log {
    /// Adds a message; the same message again right after counts as a repeat.
    pub fn push(&mut self, level: Level, text: impl Into<String>) {
        let text = text.into();
        if let Some(last) = self.events.last_mut()
            && last.level == level
            && last.message == text
        {
            last.count = last.count.saturating_add(1);
            return;
        }
        self.next_id += 1;
        self.events.push(LogEvent::new(self.next_id, level, "", text, 0));
        if self.events.len() > KEPT {
            self.events.drain(..self.events.len() - KEPT);
        }
    }

    /// One message for a result, with its reasons and warnings.
    pub fn result(&mut self, r: &CommandResult) {
        let level = match r.status {
            Status::Ok => Level::Info,
            Status::Partial | Status::Paused | Status::Running | Status::Cancelled => Level::Warning,
            Status::Unsupported | Status::Failed | Status::Refused => Level::Error,
        };
        let mut text = format!("{}: {:?}", r.command, r.status).to_lowercase();
        if let Some(job) = &r.job {
            text.push_str(&format!(" (job {job})"));
        }
        for reason in r.reasons.iter().chain(&r.warnings) {
            text.push_str("; ");
            text.push_str(reason);
        }
        self.push(level, text);
    }

    /// The messages the text filter lets through, oldest first; the level filter is the list's
    /// (`EventLog` over [`Log::state`]).
    pub fn matching(&self) -> Cow<'_, [LogEvent]> {
        if self.filter.is_empty() {
            return Cow::Borrowed(&self.events);
        }
        let filter = self.filter.to_lowercase();
        Cow::Owned(
            self.events.iter().filter(|e| e.message.to_lowercase().contains(&filter)).cloned().collect(),
        )
    }

    /// The messages both filters let through, oldest first.
    pub fn shown(&self) -> impl Iterator<Item = &LogEvent> {
        let filter = self.filter.to_lowercase();
        self.events.iter().filter(move |e| {
            e.level >= self.state.min_level
                && (filter.is_empty() || e.message.to_lowercase().contains(&filter))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A message repeated at once is one row with its count; the log keeps at most [`KEPT`].
    #[test]
    fn repeats_count_and_the_log_stays_bounded() {
        let mut log = Log::default();
        log.push(Level::Error, "a");
        log.push(Level::Error, "a");
        log.push(Level::Info, "a");
        let shown: Vec<_> = log.shown().map(|e| (e.level, e.count)).collect();
        assert_eq!(shown, [(Level::Error, 2), (Level::Info, 1)]);
        for i in 0..KEPT + 10 {
            log.push(Level::Info, i.to_string());
        }
        assert_eq!(log.shown().count(), KEPT);
        assert_eq!(log.shown().last().map(|e| e.message.as_str()), Some((KEPT + 9).to_string().as_str()));
    }
}
