//! The read-only query of a published orientation (C3) for the viewer: the cameras and a page of
//! the tie points of one component, in the internal frame of that component (app subplan §3.5:
//! a query that can return many items returns bounded pages; §6.6: the GUI reads products
//! through the engine).
//!
//! Every component of an orientation is in its own internal frame ("scale not known"), so one
//! view shows one component; with none named, the one with the most cameras ([`shown`]), which
//! the product row names too.

use std::sync::Arc;

use parallaxcraft_artifact::orientation::{COMPONENT_ROLE, Component};
use parallaxcraft_commands::review::{PhotoColours, TiePointColour};
use parallaxcraft_commands::{OrientedCamera, Query, QueryResult, Status};
use parallaxcraft_pipeline::info::C03;
use parallaxcraft_pipeline::stages::c03_orient::read_component;
use parallaxcraft_project::{OpenMode, Project, ProjectError, Revision};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_types::ContentHash;

use crate::EngineError;
use crate::decoded::LastDecoded;
use crate::tie_colours::{self, Colours};

/// The orientation being read, decoded once for its pages and review queries (pxc-583k).
static ORIENTATION: LastDecoded<Vec<Component>> = LastDecoded::new();

/// The most tie points of one page.
pub const MAX_POINTS: u64 = 100_000;

/// Answers `orientation.points` for the in-process client: it opens the project read-only, alone
/// (no job state is loaded), and reads its heads.
pub(crate) fn answer(node: &str, query: Query) -> QueryResult {
    run(node, query).unwrap_or_else(|e| {
        let status = match &e {
            EngineError::Refused(_) | EngineError::Conflict(_) => Status::Refused,
            EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
            _ => Status::Failed,
        };
        QueryResult::refused("orientation.points", status, e.to_string())
    })
}

/// The components of an orientation product, in payload order, through the checked reader;
/// decoded once while the same orientation is read.
pub(crate) fn components(
    store: &dyn ArtifactStore,
    header: &ContentHash,
) -> Result<Arc<Vec<Component>>, String> {
    ORIENTATION.get(header, || decode_components(store, header))
}

fn decode_components(store: &dyn ArtifactStore, header: &ContentHash) -> Result<Vec<Component>, String> {
    let bytes = store.get(header, &READ_BUDGET).map_err(|e| e.to_string())?;
    let content =
        parallaxcraft_artifact::product::ProductContent::decode(header, &bytes).map_err(|e| e.to_string())?;
    content
        .payloads
        .iter()
        .filter(|p| p.role.starts_with(COMPONENT_ROLE))
        .map(|p| read_component(store, &p.hash).map_err(|e| format!("{e:?}")))
        .collect()
}

/// The component a view shows when none is named: the most cameras, then the most tie points,
/// then the lowest local id.
pub(crate) fn shown(components: &[Component]) -> Option<&Component> {
    components
        .iter()
        .min_by_key(|c| (std::cmp::Reverse(c.cameras.len()), std::cmp::Reverse(c.points.len()), c.id.0))
}

/// The cameras of a component for the viewer: centre, axes, and the frustum at depth 1 from
/// the stored grid and the focal length of its sensor's calibration.
pub(crate) fn cameras(c: &Component) -> Vec<OrientedCamera> {
    c.cameras
        .iter()
        .map(|cam| {
            let ([w, x, y, z], _) = cam.pose.to_parts();
            let f = c.calibrations.iter().find(|k| k.sensor == cam.sensor).map(|k| k.terms.f);
            let half_extent = f
                .filter(|f| f.is_finite() && *f > 0.0)
                .map(|f| [f64::from(cam.width) / (2.0 * f), f64::from(cam.height) / (2.0 * f)]);
            OrientedCamera {
                image: cam.image.0,
                centre: cam.pose.centre().into(),
                axes: rows([w, x, y, z]),
                half_extent,
            }
        })
        .collect()
}

/// The rows of the rotation matrix of a unit quaternion (w, x, y, z): for a scene-to-camera
/// rotation, the camera axes x, y and z in the scene frame.
fn rows([w, x, y, z]: [f64; 4]) -> [[f64; 3]; 3] {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// A published orientation of a project opened read-only: the project, its header, and its
/// components.
pub(crate) struct Opened {
    pub project: Project,
    pub header: ContentHash,
    pub components: Arc<Vec<Component>>,
}

impl Opened {
    /// Opens `project` read-only and reads the orientation `orientation` (its product header),
    /// refused when it is not a published orientation of the project.
    pub(crate) fn open(
        node: &str,
        project: &std::path::Path,
        orientation: &str,
    ) -> Result<Self, EngineError> {
        let project = Project::open(project, OpenMode::ReadOnly, node)?;
        let header: ContentHash = orientation.parse().map_err(|_| {
            EngineError::Refused(format!("orientation: {orientation:?} is not an artifact name"))
        })?;
        let (_, head) = project.current_head()?;
        let published = head
            .block(Revision::SETTINGS_BLOCK)
            .is_some_and(|b| b.products.iter().any(|p| p.header == header && p.kind == C03.output));
        if !published {
            return Err(EngineError::Refused(format!(
                "{header} is not a published orientation of this project"
            )));
        }
        let components = components(project.store(), &header).map_err(|e| {
            EngineError::Project(ProjectError::Damaged(format!("the orientation {header}: {e}")))
        })?;
        Ok(Self { project, header, components })
    }

    /// The component `id`, or the one a view shows when none is named; refused when there is
    /// no such component.
    pub(crate) fn component(&self, id: Option<u32>) -> Result<&Component, EngineError> {
        let chosen = match id {
            None => shown(&self.components),
            Some(id) => self.components.iter().find(|c| c.id.0 == id),
        };
        chosen.ok_or_else(|| {
            let ids: Vec<String> = self.components.iter().map(|c| c.id.0.to_string()).collect();
            EngineError::Refused(format!(
                "component: the orientation has no such component (it has {})",
                if ids.is_empty() { "none".to_string() } else { ids.join(", ") }
            ))
        })
    }
}

fn run(node: &str, query: Query) -> Result<QueryResult, EngineError> {
    let Query::OrientationPoints { project, orientation, component, from, limit, colouring } = query else {
        return Err(EngineError::Refused("not an orientation query".into()));
    };
    if !(1..=MAX_POINTS).contains(&limit) {
        return Err(EngineError::Refused(format!("limit: a page holds 1 to {MAX_POINTS} tie points")));
    }
    let from = match &from {
        None => None,
        Some(text) => Some(
            parallaxcraft_types::u64_text::parse(text)
                .ok_or_else(|| EngineError::Refused(format!("from: {text:?} is not a tie point index")))?,
        ),
    };
    let range =
        colouring.as_ref().map(|c| crate::review::range(c.min.as_deref(), c.max.as_deref())).transpose()?;
    let photo = colouring.as_ref().is_some_and(|c| c.value == TiePointColour::PHOTO);
    if photo && range != Some((None, None)) {
        return Err(EngineError::Refused("min, max: a colour in the photos has no range".into()));
    }
    let opened = Opened::open(node, &project, &orientation)?;
    let c = opened.component(component)?;
    // The cameras' page asks too, so the colours are made while the points are read.
    let photo = photo.then(|| tie_colours::of(&project, node, &opened, c));
    let total = c.points.len() as u64;
    let mut r = QueryResult::new("orientation.points", Status::Ok);
    r.component = Some(c.id.0);
    r.photo_colours = photo.as_ref().map(|p| match p {
        Colours::Ready(_) => PhotoColours::Ready,
        Colours::Making => PhotoColours::Making,
        Colours::Failed(why) => PhotoColours::NotAvailable(why.clone()),
    });
    let Some(start) = from else {
        // The first page: the cameras; the tie points follow from index 0.
        r.cameras = cameras(c);
        r.next = (total > 0).then(|| "0".to_string());
        return Ok(r);
    };
    if start >= total {
        return Err(EngineError::Refused(format!("from: the component has {total} tie points")));
    }
    let end = start.saturating_add(limit).min(total);
    let page = &c.points[start as usize..end as usize];
    match (colouring.map(|c| c.value), range) {
        (Some(TiePointColour::Value(by)), Some(range)) => {
            let all: Vec<Option<f64>> = c.points.iter().map(|p| crate::review::point_value(p, by)).collect();
            r.colour_scale = crate::review::scale(&all);
            for (k, p) in page.iter().enumerate() {
                let value = crate::review::point_value(p, by);
                if crate::review::in_range(value, range) {
                    r.tie_points.push(p.x);
                    r.tie_point_ids.push(start + k as u64);
                    r.point_values.push(value);
                }
            }
        }
        _ => {
            r.tie_points = page.iter().map(|p| p.x).collect();
            if let Some(Colours::Ready(colours)) = &photo {
                r.tie_point_colours = colours[start as usize..end as usize].to_vec();
            }
        }
    }
    r.next = (end < total).then(|| end.to_string());
    Ok(r)
}
