#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Stage interfaces and the workflow model (plans/fv/platform.md §3.3 row
//! `parallaxcraft-pipeline`; plans/plan.md §4.3).
//!
//! - [`info`]: the static description of the 13 MVP stages (step kind, reads, output).
//! - [`text`]: the text of a file that the user gives, in the encodings that programs save.
//! - [`workflow`]: the typed workflow model (D21), its strict TOML front end and its one
//!   validation.
//! - With the feature `adapters` (the execution adapters, with layer 2 dependencies):
//!   [`task`] (task kinds and what a running task sees), [`stage`] (the plug-in point of a
//!   stage package), and [`stages`] (C1 ingest with its real execution, and the stubs of C2 to
//!   C13), and [`controls`] (the internal GPU concurrency controls of the depth work).
//!
//! # Plug-in places of a stage package
//!
//! A C bead replaces its stub module in `src/stages/cNN_*.rs` and keeps every other place:
//!
//! | Place | What the package gives |
//! | --- | --- |
//! | [`info`] (`INFOS`, one line) | its id, step kind, the results it reads, its output kind, and the saved settings (setup edits) it reads from the pinned revision |
//! | [`task::TaskKind`] | its task kinds: id, version, required or skippable, declared input errors, variants, and `run` |
//! | [`stage::StagePackage::plan`] | the split, in rounds when a plan task runs first |
//! | [`stage::StagePackage::assemble`] | the output checks and the canonical content of its product, state result, or staged export |
//! | [`workflow`] | its typed step: the step kind name and its bindings come from [`info`] |
//! | `stages::STAGES` (one line) | the registry entry; the engine and the runner find it there |
//! | `parallaxcraft_commands::COMMANDS` (one entry) | its command, once its method is there (no stub is a command) |
//! | `parallaxcraft_engine::harness::StageHarness` | its stage tests: the stage alone from pinned inputs |
//!
//! The job system does the plan records, keys, grants, retries, the commit, publication, and
//! progress; the engine publishes exports to user paths. A package never writes project state
//! and never writes outside the store.

pub mod info;
pub mod text;
pub mod workflow;

#[cfg(feature = "adapters")]
pub mod controls;
#[cfg(feature = "adapters")]
pub(crate) mod held_rays;
#[cfg(feature = "adapters")]
pub mod photo;
#[cfg(feature = "adapters")]
pub mod sizing;
#[cfg(feature = "adapters")]
pub mod stage;
#[cfg(feature = "adapters")]
pub mod stages;
#[cfg(feature = "adapters")]
pub mod task;
