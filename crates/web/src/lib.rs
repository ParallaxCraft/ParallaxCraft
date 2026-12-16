#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! The web target of ParallaxCraft (app subplan §6.8; §10 row M0-07). In the MVP it builds the
//! shell of `parallaxcraft-ui` for wasm32 over [`NoEngine`]: no viewer, and no command runs
//! (D12.2: the web build does not offer processing it cannot run; a client that calls one gets
//! `unsupported`). The browser entry that shows the shell comes with M0-15.
//!
//! Check that it compiles: `cargo check -p parallaxcraft-web --target wasm32-unknown-unknown`.

use parallaxcraft_ui::backend::NoEngine;
use parallaxcraft_ui::{Shell, Window};

/// The window of the web shell: no stage entries, no engine.
pub fn window() -> Window {
    Window::new(Shell::new(Box::new(NoEngine::default()), Vec::new()))
}

/// Shows one frame of the web shell.
pub fn frame(window: &mut Window, ui: &mut egui::Ui) {
    window.ui(ui);
}
