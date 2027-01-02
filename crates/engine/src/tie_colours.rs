//! The colours of the tie points of an orientation in the photos, for `orientation.points`
//! coloured by `photo` (app subplan §6.6 "Display modes"): the colours of the point export
//! ([`parallaxcraft_pipeline::stages::tie_colours`]), made the first time a view asks for them.
//!
//! They come from the key points of every camera, so they are made on a thread of their own: the
//! query answers `making` at once (the view draws the points in one colour meanwhile and asks
//! again), and no query waits for them. Those of the last component read are kept in memory,
//! named by the content hash of the orientation, so they are never stale. They are not kept in
//! the project: reading the orientation itself takes longer than making them (gopro-415, 1.5 M
//! observations: 0.65 s and 0.26 s; pxc-h2cey).

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use parallaxcraft_artifact::orientation::Component;
use parallaxcraft_pipeline::stages::tie_colours::tie_point_colours;
use parallaxcraft_project::{OpenMode, Project};
use parallaxcraft_types::ContentHash;

use crate::orientation_view::Opened;

/// The colours of one component, in the order of its tie points.
#[derive(Clone, Debug)]
pub(crate) enum Colours {
    Ready(Arc<Vec<[u8; 3]>>),
    Making,
    /// They could not be made: said once, and made again at the next ask.
    Failed(String),
}

/// The colours asked for last, by orientation and place of the component in it.
type Slot = Option<(ContentHash, usize, Colours)>;
static LAST: Mutex<Slot> = Mutex::new(None);

/// The colours of `component` of the orientation `opened` in the project at `path`, or that they
/// are being made now.
pub(crate) fn of(path: &Path, node: &str, opened: &Opened, component: &Component) -> Colours {
    let header = opened.header;
    let Some(at) = opened.components.iter().position(|c| c.id == component.id) else {
        return Colours::Failed("no such component".into());
    };
    let mut slot = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((h, a, colours)) = slot.as_ref()
        && (*h, *a) == (header, at)
    {
        let colours = colours.clone();
        if matches!(colours, Colours::Failed(_)) {
            *slot = None;
        }
        return colours;
    }
    let (path, node, components) = (path.to_path_buf(), node.to_string(), opened.components.clone());
    let make = move || -> Result<Vec<[u8; 3]>, String> {
        let started = std::time::Instant::now();
        let project = Project::open(&path, OpenMode::ReadOnly, &node).map_err(|e| e.to_string())?;
        // Another orientation asked for meanwhile takes the slot: these are no longer wanted.
        let wanted = || {
            let slot = LAST.lock().unwrap_or_else(PoisonError::into_inner);
            let mine = slot.as_ref().is_some_and(|(h, a, _)| (*h, *a) == (header, at));
            if mine { Ok(()) } else { Err(parallaxcraft_pipeline::task::TaskFailure::Cancelled) }
        };
        let colours = tie_point_colours(project.store(), &components[at], wanted).map_err(|e| match e {
            parallaxcraft_pipeline::task::TaskFailure::Error { detail, .. } => detail,
            other => format!("{other:?}"),
        })?;
        let seconds = started.elapsed().as_secs_f64();
        tracing::info!(orientation = %header, points = colours.len(), seconds, "tie point colours made");
        Ok(colours)
    };
    let spawned = std::thread::Builder::new().name("tie.colours".into()).spawn(move || {
        // A failure of the making, a panic too, is said to the next ask; it never stays making.
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make))
            .unwrap_or_else(|_| Err("the making stopped on an internal error".into()));
        let mut slot = LAST.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((h, a, colours)) = slot.as_mut()
            && (*h, *a) == (header, at)
        {
            *colours = made.map_or_else(Colours::Failed, |c| Colours::Ready(Arc::new(c)));
        }
    });
    match spawned {
        Ok(_) => {
            *slot = Some((header, at, Colours::Making));
            Colours::Making
        }
        Err(e) => Colours::Failed(format!("the colours cannot be started: {e}")),
    }
}
