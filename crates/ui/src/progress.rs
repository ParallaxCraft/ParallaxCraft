//! The progress window of a running job (app subplan §6.5, "Finished work only"; fact UI-027).
//!
//! A step that starts opens a progress window: the time of the whole run (its bar, the time
//! left as a range, the time used and the expected total), below it and smaller the step that
//! runs with its own name and place, the newest log lines, and buttons to pause, to cancel, and
//! to move the window to the background. The main number is always the whole run, over every
//! step that the user started (owner, 2026-12-10). The window is modal, as the reference's is;
//! "Run in the background" (or Escape) closes it and the GUI stays usable while the job runs,
//! with the same job in the Jobs pane.
//!
//! The times come from the job system's snapshot ([`RunTime`]), never from a value of our own:
//! a range that can go up, and then says why. The end of the job is its durable final result:
//! the window closes then, and the result is in the Jobs pane and the Log pane. A value that is
//! not known shows "not known yet".

use craft_ui::contract::{Bind, ShowContainer as _};
use craft_ui::dialog::Dialog as CraftDialog;
use craft_ui::sections::{DialogRole, FooterButton};
use egui::Ui;
use parallaxcraft_commands::StageReport;
use parallaxcraft_commands::estimate::{RunTime, clock};

use crate::shell::Shell;

/// The newest log lines the window shows.
const LOG_LINES: usize = 4;

/// The part of a stage that is done: its committed and skipped tasks of all its tasks. A stage
/// that has ended is done; a stage with no task count yet is not known.
pub fn stage_done(s: &StageReport) -> Option<f64> {
    if s.outcome != "not_run" {
        return Some(1.0);
    }
    (s.tasks > 0).then(|| ((s.committed + s.skipped) as f64 / s.tasks as f64).min(1.0))
}

/// The step that runs, for the line below the whole run: its name with its place among the
/// steps and its time left, and the part of its tasks that is done. The run's own step
/// ([`RunTime::step`]) when it is known, else the first stage with no end.
pub fn running_step(stages: &[StageReport], time: Option<&RunTime>) -> Option<(String, Option<f64>)> {
    let first = stages.iter().position(|s| s.outcome == "not_run");
    if let Some(step) = time.and_then(|t| t.step.as_ref()) {
        let at = usize::try_from(step.number).ok().and_then(|n| n.checked_sub(1));
        return Some((step.text(), at.and_then(|i| stages.get(i)).and_then(stage_done)));
    }
    let at = first?;
    Some((format!("{}, step {} of {}", stages[at].step, at + 1, stages.len()), stage_done(&stages[at])))
}

/// The whole run as the main thing shown, and the step that runs below it, smaller and under
/// its own name: the same in the progress window and the Jobs pane.
pub(crate) fn times(
    shell: &Shell,
    ui: &mut Ui,
    used_ms: u64,
    time: Option<&RunTime>,
    step: Option<&(String, Option<f64>)>,
) {
    let t = |s| shell.tr.t(s);
    let not_known = || t("not known yet").to_string();
    ui.label(t("Whole run"));
    // No bar while a step has no basis for a time: its share of the run is not known.
    if let Some(p) = time.and_then(|t| t.done_permille) {
        let bar = egui::ProgressBar::new(p as f32 / 1000.0).show_percentage();
        ui.add(bar).accessible_name(t("Whole run"));
    }
    let left = time.map_or_else(not_known, RunTime::left_text);
    ui.heading(format!("{} {left}", t("Time left:")));
    let total = time.map_or_else(not_known, RunTime::total_text);
    ui.label(format!("{} {}   {} {total}", t("Time used:"), clock(used_ms), t("Expected total:")));
    for note in time.map(RunTime::notes).unwrap_or_default() {
        ui.weak(note);
    }
    if let Some((text, done)) = step {
        ui.weak(match done {
            Some(p) => format!("{text} ({:.0} % {})", p * 100.0, t("of its tasks")),
            None => text.clone(),
        });
    }
}

/// Shows the progress window while a job of this process runs and the user has not moved it to
/// the background.
pub fn window(shell: &mut Shell, ui: &mut Ui) {
    let Some(job) = shell.job.clone() else { return };
    if !job.running || shell.progress_hidden {
        return;
    }
    let now = ui.input(|i| i.time);
    let started = *shell.job_started_at.get_or_insert(now);
    let used_ms = ((now - started).max(0.0) * 1000.0) as u64;
    let stages = job.snapshot.as_ref().map(|s| s.result.stages.clone()).unwrap_or_default();
    let shown = job.snapshot.as_ref().map(|s| &s.result);
    let time = shown.and_then(|r| r.time.clone());
    let step = running_step(&stages, time.as_deref());
    let waiting = shown.and_then(|r| r.waiting.clone());
    let t = |s| shell.tr.t(s);
    let title = format!("{} {}", t("Progress:"), job.command);
    let mut buttons = vec![FooterButton::new(t("Run in the background").to_owned(), DialogRole::Cancel)];
    // A search with no job (Locate photos) is cancelled through its control; it has no pause.
    let search = job.command == "images.relink";
    if search {
        buttons.push(FooterButton::new(t("Cancel the search").to_owned(), DialogRole::Other));
    }
    for (id, label) in
        [("job.pause", "Pause"), ("job.cancel", "Cancel the job")].into_iter().filter(|_| !search)
    {
        let button = FooterButton::new(t(label).to_owned(), DialogRole::Other);
        buttons.push(match shell.enabled(id) {
            Ok(()) => button,
            Err(reason) => button.disabled_reason(shell.tr.t(&reason).to_owned()),
        });
    }
    let lines: Vec<String> = shell.log.shown().map(|m| m.message.clone()).collect();
    let mut open = true;
    let shown = CraftDialog::new(title).buttons(buttons).opened(Bind::bound(&mut open)).show(ui, |ui, _| {
        if stages.is_empty() {
            ui.label(t("waiting for the job system"));
        }
        times(shell, ui, used_ms, time.as_deref(), step.as_ref());
        if let Some(w) = &waiting {
            ui.label(w.as_str());
        }
        for line in lines.iter().rev().take(LOG_LINES).rev() {
            ui.label(line.as_str());
        }
    });
    match shown.picked {
        Some(1) if search => shell.cancel_search(),
        Some(1) => shell.job_action("job.pause"),
        Some(2) => shell.job_action("job.cancel"),
        // "Run in the background", Escape, or the window's close: the job goes on.
        _ if shown.picked == Some(0) || shown.closed.is_some() || !open => shell.progress_hidden = true,
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use parallaxcraft_commands::estimate::StepTime;

    use super::*;

    fn stage(outcome: &str, tasks: u64, committed: u64) -> StageReport {
        StageReport {
            step: "s".into(),
            stage: "c".into(),
            outcome: outcome.into(),
            published: None,
            reason: None,
            tasks,
            committed,
            hits: 0,
            skipped: 0,
            with_failed_attempts: 0,
            reused: None,
            files: Vec::new(),
            ran_on: None,
            speed: None,
            stats: Default::default(),
            settings: Default::default(),
        }
    }

    /// The step that runs is never shown without its name and its place, with or without an
    /// estimate; a stage with no task count has no share, never 0 % or 100 %.
    #[test]
    fn the_running_step_has_its_name_and_its_place() {
        let stages = [stage("ok", 3, 3), stage("not_run", 4, 1), stage("not_run", 0, 0)];
        assert_eq!(running_step(&stages, None), Some(("s, step 2 of 3".into(), Some(0.25))));
        let step = StepTime { title: "Surface".into(), number: 3, of: 3, used_ms: 0, left: None };
        let time = RunTime { step: Some(step), ..RunTime::default() };
        let (text, done) = running_step(&stages, Some(&time)).expect("a step");
        assert_eq!((text.as_str(), done), ("Surface, step 3 of 3: time left not known yet", None));
        assert_eq!(running_step(&[], None), None);
    }
}
