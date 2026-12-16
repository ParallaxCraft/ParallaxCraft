//! The engine's part of clean-up (plans/fv/jobs.md §4.5 "Lifetime and clean-up"): the results
//! that a job's request pins, the grace clock of each project in this process, and the
//! `project.clean` and `products.pin` commands.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Duration;

use parallaxcraft_coord::{Cleaned, GraceClock};
use parallaxcraft_project::ProjectError;
use parallaxcraft_types::ContentHash;

use crate::planner::JobRequest;
use crate::{Engine, EngineError};

/// The grace clock of each project that this process scans, by its folder: the host's monotonic
/// clock. It outlives the engine of one command (a front end opens the project for each); a
/// restart of the process starts it again.
static GRACE_CLOCKS: LazyLock<Mutex<BTreeMap<PathBuf, GraceClock>>> = LazyLock::new(Mutex::default);

/// The results that a job's request pins: clean-up keeps them while the job has not ended.
pub(crate) fn request_pins(bytes: &[u8]) -> Result<Vec<ContentHash>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let request: JobRequest = toml::from_str(text).map_err(|e| e.to_string())?;
    Ok(request.pinned.into_values().collect())
}

/// A grace period as `project.clean` takes it: a whole number and a unit, `s`, `m`, `h`, or `d`.
pub fn parse_grace(text: &str) -> Result<Duration, String> {
    let bad = || format!("grace: {text:?} is not a whole number with s, m, h, or d (24h)");
    let unit = match text.chars().last() {
        Some('s') => 1,
        Some('m') => 60,
        Some('h') => 3600,
        Some('d') => 86_400,
        _ => return Err(bad()),
    };
    let number: u64 = text[..text.len() - 1].parse().map_err(|_| bad())?;
    number.checked_mul(unit).map(Duration::from_secs).ok_or_else(bad)
}

impl Engine {
    /// The clean-up of the project store with this process's grace clock of the project; with
    /// `dry_run` only the scan (it still starts the grace period of what it lists).
    pub fn clean(&mut self, grace: Duration, dry_run: bool) -> Result<Cleaned, EngineError> {
        let folder = self.project().path().to_path_buf();
        let mut clocks = GRACE_CLOCKS.lock().unwrap_or_else(PoisonError::into_inner);
        let clock = clocks.entry(folder).or_default();
        if dry_run {
            return Ok(Cleaned { scan: self.coord.cleanup_scan(grace, clock)?, ..Cleaned::default() });
        }
        Ok(self.coord.clean(grace, clock)?)
    }

    /// Pins a product, or takes its pin away. A pin names an artifact of the project's store.
    pub fn pin(&mut self, product: ContentHash, pinned: bool) -> Result<(), EngineError> {
        if pinned && self.project().store().size(&product).map_err(ProjectError::from)?.is_none() {
            return Err(EngineError::Refused(format!("product: {product} is not in the project")));
        }
        Ok(self.coord.pin(product, pinned)?)
    }

    /// The pinned artifacts.
    pub fn pins(&self) -> Vec<ContentHash> {
        self.coord.pins().iter().copied().collect()
    }
}
