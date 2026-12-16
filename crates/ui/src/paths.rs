//! Paths the GUI asks for: a field that takes a typed or pasted path, with a Browse button that
//! opens the system's file picker (`pxc-nyu`). The picker is the host's file service
//! (`craft_host::Files`); the desktop app installs craft-dialogs' native service (an Open, Folder
//! or Save panel that never blocks the window), and remembers the last folder of each purpose.
//! Without a host (tests, a page with no file system) Browse files nothing and the field stays.

use std::sync::Arc;

use craft_host::{Host, PickRequest};
use craft_ui::contract::Bind;
use craft_ui::patterns::form_dialogs::PathRow;
use craft_ui::runtime::env::Env;
use egui::Ui;

/// The purpose of an export's picker: every export starts in the folder the last one chose.
pub const EXPORT: &str = "export";

/// The host the app installed, with its file service.
pub(crate) fn host(ui: &Ui) -> Option<Arc<Host>> {
    Env::of(ui).view().host().cloned()
}

/// The picker of an export's destination: a Save panel, as the destination is a new folder
/// named by the user (`suggested` is its first name). An export's files go in that folder, each
/// with its format's extension, so the panel offers no file type.
pub fn export_request(title: &str, suggested: &str) -> PickRequest {
    PickRequest::save(EXPORT).title(title).file_name(suggested)
}

/// A path field named `name` over `text`, with a Browse button that asks for `request`: the
/// answer fills the field on a later pass. Returns whether the text changed in this pass.
pub(crate) fn path_field(ui: &mut Ui, name: &str, text: &mut String, request: PickRequest) -> bool {
    let before = text.clone();
    let row = PathRow::new(name.to_owned(), Bind::bound(text)).pick(request).show(ui);
    if let Some(picked) = row.picked {
        *text = picked;
    }
    *text != before
}
