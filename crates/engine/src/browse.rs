//! The list queries of the front ends (app subplan §6.5, panes "Project tree", "Image list" and
//! "Jobs pane"): the products and jobs of a project, and pages of its image inventory. Both open
//! the project read-only, so a read-only process sees only durable records
//! (`Project::current_revision`).

use std::collections::BTreeMap;
use std::path::Path;

use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_commands::enabled::{MODEL_FRAME_SETTING, OUTSIDE_COUNT};
use parallaxcraft_commands::{
    FileRow, ImageQuality, ImageRow, ImageSort, JobRow, MAX_REGION_PIXELS, ProductRow, Query, QueryResult,
    RasterInfo, RasterRegion, SensorRow, SensorSetupRow, Status, StatusView, TermRow, component_frame,
};
use parallaxcraft_meta::start::{NoFocalReason, StartNote};
use parallaxcraft_pipeline::stages::c01_ingest::{
    FileOutcome, ImageOutcome, ImageRecord, Inventory, SensorRecord, read_inventory,
};
use parallaxcraft_pipeline::stages::c01q_image_quality::{Sharpness, read_quality};
use parallaxcraft_pipeline::stages::c04_model_frame::read_state;
use parallaxcraft_pipeline::stages::c05_depth::ItemOutcome;
use parallaxcraft_pipeline::stages::c10_orthomosaic;
use parallaxcraft_pointcloud::levels::{LEVEL_ROLE_PREFIX, LEVELS_ROLE};
use parallaxcraft_project::{OpenMode, Project, ProjectError, Revision};
use parallaxcraft_store::{ArtifactStore, READ_BUDGET};
use parallaxcraft_types::sensor::{FrameTerm, StartSource, TermState};
use parallaxcraft_types::{ContentHash, ExcludedImages};
use parallaxcraft_types::{SensorSetup, UserTermState};

use crate::{Engine, EngineError, Execution, report_of};

/// The most images of one page.
pub const PAGE_LIMIT: u64 = 10_000;

/// The largest thumbnail read (a JPEG of at most 256 pixels a side is far smaller).
const THUMBNAIL_BUDGET: ReadBudget = ReadBudget { bytes: 4 << 20 };

/// Answers `images.list`, `images.sensors`, `images.files`, `images.thumbnail`,
/// `orthomosaic.region` and `products.list` for the in-process client.
pub(crate) fn answer(node: &str, execution: &Execution, query: Query) -> QueryResult {
    let name = match &query {
        Query::ImagesList { .. } => "images.list",
        Query::ImagesSensors { .. } => "images.sensors",
        Query::ImagesFiles { .. } => "images.files",
        Query::ImagesThumbnail { .. } => "images.thumbnail",
        Query::OrthomosaicRegion { .. } => "orthomosaic.region",
        _ => "products.list",
    };
    run(node, execution, query).unwrap_or_else(|e| {
        let status = match &e {
            EngineError::Refused(_) | EngineError::Project(ProjectError::NotAProject(_)) => Status::Refused,
            _ => Status::Failed,
        };
        QueryResult::refused(name, status, e.to_string())
    })
}

fn run(node: &str, execution: &Execution, query: Query) -> Result<QueryResult, EngineError> {
    match query {
        Query::ProductsList { project } => {
            let refusal = Project::write_refusal(&project)?;
            let engine = Engine::open(&project, OpenMode::ReadOnly, node, execution.clone())?;
            let (head, revision) = engine.project().current_head()?;
            let mut r = QueryResult::new("products.list", Status::Ok);
            r.read_only = refusal.map(|reason| reason.to_string());
            // The revision the list was read on: `products.make_current` names it.
            r.revision = Some(head.to_hex());
            if let Some(block) = revision.block(1) {
                let store = engine.project().store();
                r.products = block
                    .products
                    .iter()
                    .map(|p| {
                        let mut row = ProductRow {
                            header: p.header.to_hex(),
                            kind: p.kind.clone(),
                            scope: p.scope.clone(),
                            current: p.current,
                            out_of_date: p.out_of_date.clone(),
                            job: p.job.to_string(),
                            counts: Default::default(),
                            limits: Vec::new(),
                            settings: Default::default(),
                        };
                        content_of(store, &p.header, &mut row);
                        if p.current
                            && p.scope == "block"
                            && p.kind == parallaxcraft_pipeline::info::C03.output
                        {
                            let frame = block.state.get(parallaxcraft_pipeline::info::C04.output);
                            model_frame_setting(store, frame.map(|s| &s.value), &p.header, &mut row);
                        }
                        row
                    })
                    .collect();
            }
            r.jobs = engine
                .coord
                .jobs()
                .map(|j| JobRow {
                    job: j.job.to_string(),
                    request_id: j.request_id.clone(),
                    status: report_of(j).status,
                })
                .collect();
            r.pinned = engine.pins().iter().map(ContentHash::to_hex).collect();
            r.head_status = Some(Box::new(StatusView::of_head(&head.to_hex(), &r.products)));
            Ok(r)
        }
        Query::ImagesList { project, from, limit, sort } => {
            let (start, end) = page_bounds(from.as_deref(), limit)?;
            let mut r = QueryResult::new("images.list", Status::Ok);
            // No inventory yet: the count is not known, not 0.
            let Some(CurrentInventory { project, head, head_hash, inventory, missing }) =
                current_inventory(node, &project)?
            else {
                return Ok(r);
            };
            // The revision the page was read on: a choice made from it names it (W10).
            r.revision = Some(head_hash.to_hex());
            let excluded = head_excluded(&head)?;
            let total = inventory.images.len();
            r.image_total = Some(total as u64);
            let (start, end) = (start.min(total), end.min(total));
            let mut order: Vec<&ImageRecord> = inventory.images.iter().collect();
            let quality = head_quality(project.store(), &head)?;
            let measured = |i: &ImageRecord| quality.as_ref().and_then(|q| q.get(&i.content.hash));
            if sort == ImageSort::Sharpness {
                // Lowest first, so the images to look at are on the first page; an image with no
                // score after every measured one (it is not known to be unsharp); ties by id, so
                // the pages are stable.
                order.sort_by(|a, b| {
                    let by_score = match (measured(a), measured(b)) {
                        (Some(a), Some(b)) => a.score.total_cmp(&b.score),
                        (a, b) => b.is_some().cmp(&a.is_some()),
                    };
                    by_score.then(a.id.cmp(&b.id))
                });
            }
            r.images = order[start..end]
                .iter()
                .map(|i| ImageRow {
                    id: i.id.to_string(),
                    label: i.label.clone(),
                    path: i.source.path.clone(),
                    width: i.content.width,
                    height: i.content.height,
                    eligible: i.eligible,
                    excluded: excluded.contains(&i.label),
                    source_missing: missing.contains(&i.id),
                    outcome: match &i.outcome {
                        ImageOutcome::Ok => "ok".into(),
                        ImageOutcome::SourceChanged { .. } => "source changed".into(),
                        ImageOutcome::NotListed => "not found".into(),
                    },
                    sensor: i.sensor.to_string(),
                    quality: match (&quality, measured(i)) {
                        (None, _) => ImageQuality::NotRun,
                        (Some(_), None) => ImageQuality::NotMeasured,
                        (Some(_), Some(_)) => ImageQuality::Measured,
                    },
                    sharpness: measured(i).map(|s| s.score),
                    blur_px: measured(i).and_then(|s| s.blur_px),
                    thumbnail: i.content.thumbnail.to_string(),
                })
                .collect();
            if end < total {
                r.next = Some(end.to_string());
            }
            Ok(r)
        }
        Query::ImagesSensors { project } => {
            let mut r = QueryResult::new("images.sensors", Status::Ok);
            let Some(CurrentInventory { inventory, head, .. }) = current_inventory(node, &project)? else {
                return Ok(r);
            };
            // The setup the user saved since: the next ingest applies it.
            let edits = match head.block(Revision::SETTINGS_BLOCK) {
                Some(block) => crate::sensors::saved_edits(block)?,
                None => Default::default(),
            };
            r.sensors = inventory
                .sensors
                .iter()
                .map(|s| sensor_row(s, &inventory, edits.setup.get(&s.sensor.label)))
                .collect();
            Ok(r)
        }
        Query::ImagesFiles { project, from, limit } => {
            let (start, end) = page_bounds(from.as_deref(), limit)?;
            let mut r = QueryResult::new("images.files", Status::Ok);
            let Some(CurrentInventory { inventory, .. }) = current_inventory(node, &project)? else {
                return Ok(r);
            };
            let total = inventory.files.len();
            r.file_total = Some(total as u64);
            let (start, end) = (start.min(total), end.min(total));
            r.files = inventory.files[start..end]
                .iter()
                .map(|f| {
                    let (outcome, detail) = file_outcome(&f.outcome, &inventory);
                    FileRow { root: f.root.clone(), path: f.path.clone(), outcome: outcome.into(), detail }
                })
                .collect();
            if end < total {
                r.next = Some(end.to_string());
            }
            Ok(r)
        }
        Query::ImagesThumbnail { project, image } => {
            let Some(CurrentInventory { project, inventory, .. }) = current_inventory(node, &project)? else {
                return Err(EngineError::Refused("the block has no image inventory yet".into()));
            };
            let record =
                inventory.images.iter().find(|i| i.id.to_string() == image).ok_or_else(|| {
                    EngineError::Refused(format!("{image:?} is not an image of the inventory"))
                })?;
            let bytes = project
                .store()
                .get(&record.content.thumbnail, &THUMBNAIL_BUDGET)
                .map_err(|e| EngineError::Refused(format!("the thumbnail of {image} cannot be read: {e}")))?;
            let mut r = QueryResult::new("images.thumbnail", Status::Ok);
            r.thumbnail = Some(bytes);
            Ok(r)
        }
        Query::OrthomosaicRegion { project, orthomosaic, region } => {
            let project = Project::open(&project, OpenMode::ReadOnly, node)?;
            let header: ContentHash = orthomosaic.parse().map_err(|_| {
                EngineError::Refused(format!("orthomosaic: {orthomosaic:?} is not an artifact name"))
            })?;
            // Only an orthomosaic of this project's block, not any name the store holds.
            let (_, revision) = project.current_head()?;
            let known = revision.block(1).is_some_and(|b| {
                b.products
                    .iter()
                    .any(|p| p.header == header && p.kind == parallaxcraft_pipeline::info::C10.output)
            });
            if !known {
                return Err(EngineError::Refused(format!(
                    "{orthomosaic} is not an orthomosaic of the block"
                )));
            }
            let reader = c10_orthomosaic::open(project.store(), &header)
                .map_err(|e| EngineError::Refused(format!("the orthomosaic cannot be read: {e:?}")))?;
            let m = &reader.manifest;
            let mut r = QueryResult::new("orthomosaic.region", Status::Ok);
            r.raster = Some(Box::new(RasterInfo {
                levels: m.levels.iter().map(|l| [l.width, l.height]).collect(),
                pixel_size: m.grid.pixel,
                unit: m.unit.clone(),
                observed: m.counts.observed,
                filled: m.counts.filled,
                empty: m.counts.empty.values().sum(),
            }));
            if let Some(ask) = region {
                if u64::from(ask.w) * u64::from(ask.h) > MAX_REGION_PIXELS {
                    return Err(EngineError::Refused(format!(
                        "a region holds at most {MAX_REGION_PIXELS} pixels, not {} × {}",
                        ask.w, ask.h
                    )));
                }
                let rect = parallaxcraft_raster::grid::Rect { x0: ask.x0, y0: ask.y0, w: ask.w, h: ask.h };
                let px = reader
                    .read_region(ask.level, rect)
                    .map_err(|e| EngineError::Refused(format!("the region cannot be read: {e:?}")))?;
                r.region = Some(Box::new(RasterRegion { ask, rgb: px.rgb, state: px.state }));
            }
            Ok(r)
        }
        _ => Err(EngineError::Refused("not a list query".into())),
    }
}

/// Says on the row of the current orientation which of its components has the model frame
/// `frame` (the state of the block): the front ends need it before the depth step; and how many
/// of its tie points the work volume leaves out.
fn model_frame_setting(
    store: &dyn ArtifactStore,
    frame: Option<&ContentHash>,
    orientation: &ContentHash,
    row: &mut ProductRow,
) {
    let Some(frame) = frame else { return };
    match read_state(store, frame) {
        Ok(state) if state.orientation == *orientation => {
            row.settings.insert(MODEL_FRAME_SETTING.into(), state.component.to_string());
            row.counts.insert(OUTSIDE_COUNT.into(), state.points_outside);
        }
        // The frame of an older orientation: this one has none.
        Ok(_) => {}
        Err(e) => row.limits.push(format!("unreadable: the model frame: {e}")),
    }
}

/// The most images a limit of the product list names.
const NAMED_IMAGES: usize = 20;

/// The first [`NAMED_IMAGES`] of `named`, and how many more there are.
fn first_named(named: &[String]) -> String {
    let mut text = named.iter().take(NAMED_IMAGES).cloned().collect::<Vec<_>>().join(", ");
    if named.len() > NAMED_IMAGES {
        text.push_str(&format!(", and {} more", named.len() - NAMED_IMAGES));
    }
    text
}

/// The component of a product as its row states it (`settings.component`): none for a product
/// that names no one component (an orientation, a header that cannot be read).
pub(crate) fn product_component(
    store: &dyn parallaxcraft_store::ArtifactStore,
    header: &ContentHash,
) -> Option<u32> {
    let mut row = ProductRow {
        header: header.to_hex(),
        kind: String::new(),
        scope: "block".into(),
        current: false,
        out_of_date: None,
        job: String::new(),
        counts: Default::default(),
        limits: Vec::new(),
        settings: Default::default(),
    };
    content_of(store, header, &mut row);
    row.settings.get("component")?.parse().ok()
}

/// Fills the usable counts and the limits of a product row from its header. A header that
/// cannot be read leaves them empty (not known), and says so as a limit. The limit of a C2
/// product below its tie-point limit names the images (from the selection alone), and that of a
/// C5 product with images that have no depth map names them with the reason of each.
fn content_of(store: &dyn parallaxcraft_store::ArtifactStore, header: &ContentHash, row: &mut ProductRow) {
    let content = match store.get(header, &READ_BUDGET).map_err(|e| e.to_string()).and_then(|b| {
        parallaxcraft_artifact::product::ProductContent::decode(header, &b).map_err(|e| e.to_string())
    }) {
        Ok(c) => c,
        Err(e) => {
            row.limits.push(format!("unreadable: {e}"));
            return;
        }
    };
    for (key, value) in &content.usable {
        if let Some(n) = parallaxcraft_types::u64_text::parse(value) {
            row.counts.insert(key.clone(), n);
        }
    }
    // The octree of a dense cloud: a view then draws it by its levels of detail.
    if content.payloads.iter().any(|p| p.role == LEVELS_ROLE) {
        let nodes = content.payloads.iter().filter(|p| p.role.starts_with(LEVEL_ROLE_PREFIX)).count();
        row.counts.insert(parallaxcraft_commands::LEVEL_NODES.into(), nodes as u64);
    }
    for limit in &content.limits {
        let mut text = format!("{}: {}", limit.code, limit.detail);
        if limit.code == "below_tie_point_limit"
            && content.product == parallaxcraft_pipeline::info::C02.output
            && let Ok((m, below)) = parallaxcraft_pipeline::stages::c02_match::below_limit(store, header)
        {
            let named: Vec<String> =
                below.iter().map(|i| format!("image {} keeps {}", i.image, i.kept)).collect();
            text.push_str(&format!(" ({m}): {}", first_named(&named)));
        }
        if limit.code == "depth_items_missing"
            && content.product == parallaxcraft_pipeline::info::C05.output
            && let Ok(p) = parallaxcraft_pipeline::stages::c05_depth::read_product(store, header)
        {
            let named: Vec<String> = p
                .items
                .items
                .iter()
                .filter_map(|i| match &i.outcome {
                    ItemOutcome::Missing { code } => Some(format!("image {}: {code}", i.image.image)),
                    ItemOutcome::Depth { .. } | ItemOutcome::Empty { .. } => None,
                })
                .collect();
            text.push_str(&format!(" ({})", first_named(&named)));
        }
        row.limits.push(text);
    }
    if content.product == parallaxcraft_pipeline::info::C05.output {
        depth_settings(store, header, row);
    }
    if content.product == parallaxcraft_pipeline::info::C06.output {
        cloud_settings(store, header, row);
    }
    if content.product == parallaxcraft_pipeline::info::C08.output {
        surface_settings(store, header, row);
    }
    if content.product == parallaxcraft_pipeline::info::C09.output {
        decimated_settings(store, header, row);
    }
    if content.product == parallaxcraft_pipeline::info::C03.output {
        orientation_settings(store, header, content.solution_status, row);
    }
}

/// The settings of an orientation: its solution status, its components (cameras and tie points
/// each) and the one a view shows; and the limit `images_not_oriented` names the images with
/// their reasons (from the review records).
fn orientation_settings(
    store: &dyn parallaxcraft_store::ArtifactStore,
    header: &ContentHash,
    status: parallaxcraft_types::SolutionStatus,
    row: &mut ProductRow,
) {
    use parallaxcraft_types::SolutionStatus;
    let status = match status {
        SolutionStatus::Complete => "complete",
        SolutionStatus::Partial => "partial",
        SolutionStatus::Failed => "failed",
    };
    row.settings.insert("status".into(), status.into());
    match crate::orientation_view::components(store, header) {
        Ok(components) => {
            let list: Vec<String> = components
                .iter()
                .map(|c| format!("{}: {} images, {} tie points", c.id.0, c.cameras.len(), c.points.len()))
                .collect();
            row.settings.insert("component_list".into(), list.join("; "));
            // The same in a form the app reads: its project tree lists the components to choose.
            let images: Vec<String> =
                components.iter().map(|c| format!("{}:{}", c.id.0, c.cameras.len())).collect();
            row.settings.insert("component_images".into(), images.join(","));
            if let Some(c) = crate::orientation_view::shown(&components) {
                row.settings.insert("shown_component".into(), c.id.0.to_string());
                frame_settings(row, &header.to_hex(), c.id.0);
            }
        }
        Err(e) => row.limits.push(format!("unreadable: the components: {e}")),
    }
    let Ok(review) = parallaxcraft_pipeline::stages::c03_orient::read_review(store, header) else {
        if row.counts.get("not_oriented").is_some_and(|n| *n > 0) {
            row.limits.push("unreadable: the review records (the reasons of the images not oriented)".into());
        }
        return;
    };
    if review.not_oriented.is_empty() {
        return;
    }
    let mut named: Vec<String> = review
        .not_oriented
        .iter()
        .take(NAMED_IMAGES)
        .map(|n| format!("image {} ({})", n.image, n.reason))
        .collect();
    if review.not_oriented.len() > NAMED_IMAGES {
        named.push(format!("and {} more", review.not_oriented.len() - NAMED_IMAGES));
    }
    let text = named.join(", ");
    match row.limits.iter_mut().find(|l| l.starts_with("images_not_oriented")) {
        Some(limit) => limit.push_str(&format!(": {text}")),
        None => row.limits.push(format!("not oriented: {text}")),
    }
}

/// The settings of a decimated surface: the outcome (`decimated`, or `unchanged` when the full
/// surface met the budget and was given back), its source surface product, the label of its
/// support counts (`carried` from the full surface; `measured` when given back), and the voxel
/// size and colour coverage of its surface header.
fn decimated_settings(
    store: &dyn parallaxcraft_store::ArtifactStore,
    header: &ContentHash,
    row: &mut ProductRow,
) {
    use parallaxcraft_pipeline::stages::c09_decimate::read_summary;
    let (h, report) = match read_summary(store, header) {
        Ok(s) => s,
        Err(e) => {
            row.limits.push(format!("unreadable: the decimated surface: {e:?}"));
            return;
        }
    };
    let support = h.decimation.as_ref().map_or("measured", |d| d.support.as_str());
    for (key, value) in [
        ("outcome", report.outcome.clone()),
        ("source", report.source_product.to_hex()),
        ("support", support.to_string()),
        ("resolution", h.resolution.to_string()),
        ("unit", h.unit.clone()),
    ] {
        row.settings.insert(key.to_string(), value);
    }
    if let Some(c) = &h.colour {
        row.settings.insert("observed".into(), c.observed.to_string());
        row.settings.insert("not_observed".into(), c.not_observed.to_string());
    }
    frame_settings(row, &h.frame.payload.to_hex(), h.frame.local.0);
}

/// The component of a product and the frame of its coordinates: products that share the frame
/// are drawn together in the 3D view, with the work volume of the component.
fn frame_settings(row: &mut ProductRow, orientation: &str, component: u32) {
    row.settings.insert("component".into(), component.to_string());
    row.settings.insert("frame".into(), component_frame(orientation, component));
}

/// The settings of a depth product from its stage plan: the size, the filter strength, the
/// neighbour count and the depth method it was made with (the steps on depth, C6 and C8, show
/// what they read), and its component, by which those steps' dialogs find it.
fn depth_settings(
    store: &dyn parallaxcraft_store::ArtifactStore,
    header: &ContentHash,
    row: &mut ProductRow,
) {
    use parallaxcraft_pipeline::stages::c05_depth::read_product;
    // A product of the C5 stub has no stage plan: it states no settings.
    if let Ok(p) = read_product(store, header) {
        row.settings.insert("size".into(), p.plan.size.text().to_string());
        row.settings.insert("filter".into(), p.plan.filter.text().to_string());
        row.settings.insert("neighbours".into(), p.plan.neighbours.to_string());
        row.settings.insert("method".into(), p.plan.method.text().to_string());
        row.settings.insert("passes".into(), p.plan.passes.to_string());
        row.settings.insert("variant".into(), p.plan.variant.text().into());
        // Only where masks acted: a plan names a mask only when the setting is on.
        if p.plan.sources.iter().any(|s| s.mask.is_some()) {
            row.settings.insert("masks".into(), "on".into());
        }
        let frame = p.plan.plan.frame;
        frame_settings(row, &frame.payload.to_hex(), frame.local.0);
    }
}

/// The settings of a surface from its surface header: what the product row and the first view
/// state (the voxel size, the threshold, the topology summary, the colour coverage).
fn surface_settings(
    store: &dyn parallaxcraft_store::ArtifactStore,
    header: &ContentHash,
    row: &mut ProductRow,
) {
    use parallaxcraft_artifact::surface::CARRIED_SUPPORT;
    use parallaxcraft_pipeline::stages::c08_mesh::{DETAIL_KEY, read_surface_header};
    let h = match read_surface_header(store, header) {
        Ok(h) => h,
        Err(e) => {
            row.limits.push(format!("unreadable: the surface header: {e:?}"));
            return;
        }
    };
    let t = &h.topology;
    let detail = h.params.get(DETAIL_KEY);
    for (key, value) in [
        ("detail_tolerance", detail.map_or("none", String::as_str).to_string()),
        // A reduced vertex carries the support of those merged into it (dense §5.12); a height
        // field's cell the support of its cloud point (dense §5.11).
        (
            "support",
            if detail.is_some() || h.height_field.is_some() { CARRIED_SUPPORT } else { "measured" }
                .to_string(),
        ),
        ("resolution", h.resolution.to_string()),
        ("unit", h.unit.clone()),
        ("threshold", h.threshold.to_string()),
        ("vertices", h.vertices.to_string()),
        ("faces", h.faces.to_string()),
        ("parts", t.parts.to_string()),
        ("largest_part_faces", t.largest_part_faces.to_string()),
        ("boundary_edges", t.boundary_edges.to_string()),
        ("fan_vertices", t.fan_vertices.to_string()),
        ("rejected_patches", t.rejected_patches.to_string()),
    ] {
        row.settings.insert(key.to_string(), value);
    }
    // The surface type, and for a height field its cell rule and the cells with no data.
    row.settings.insert(
        "surface_type".into(),
        if h.height_field.is_some() { "height_field" } else { "any" }.to_string(),
    );
    if let Some(f) = &h.height_field {
        for (key, value) in [
            ("cell_rule", f.cell_rule.clone()),
            ("cell_size", f.cell_size.to_string()),
            ("cells", f.cells.to_string()),
            ("empty_cells", f.empty_cells.to_string()),
            ("empty_regions", f.empty_regions.to_string()),
        ] {
            row.settings.insert(key.to_string(), value);
        }
    }
    frame_settings(row, &h.frame.payload.to_hex(), h.frame.local.0);
    if let Some(c) = &h.colour {
        row.settings.insert("observed".into(), c.observed.to_string());
        row.settings.insert("not_observed".into(), c.not_observed.to_string());
    }
}

/// The settings of a dense cloud from its cloud header: what the product row and the first view
/// state (the spacing, the density, the footprint, the bounds, and the fusion counts).
fn cloud_settings(
    store: &dyn parallaxcraft_store::ArtifactStore,
    header: &ContentHash,
    row: &mut ProductRow,
) {
    use parallaxcraft_pipeline::stages::c06_dense_cloud::read_dense_cloud;
    let cloud = match read_dense_cloud(store, header) {
        Ok(c) => c.header,
        Err(e) => {
            row.limits.push(format!("unreadable: the cloud header: {e:?}"));
            return;
        }
    };
    let xyz = |p: &[f64; 3]| format!("{} {} {}", p[0], p[1], p[2]);
    let c = &cloud.counts;
    for (key, value) in [
        ("spacing", cloud.spacing.to_string()),
        ("density", cloud.density.to_string()),
        ("footprint", cloud.footprint.to_string()),
        ("bounds_lower", xyz(&cloud.bounds[0])),
        ("bounds_upper", xyz(&cloud.bounds[1])),
        ("samples", c.samples.to_string()),
        ("groups", c.groups.to_string()),
        ("rejected_inseparable", c.rejected_inseparable.to_string()),
        ("rejected_unsupported", c.rejected_unsupported.to_string()),
        ("rejected_outside", c.rejected_outside.to_string()),
    ] {
        row.settings.insert(key.to_string(), value);
    }
    frame_settings(row, &cloud.frame.payload.to_hex(), cloud.frame.local.0);
}

/// The first and the end index of a page.
fn page_bounds(from: Option<&str>, limit: u64) -> Result<(usize, usize), EngineError> {
    if !(1..=PAGE_LIMIT).contains(&limit) {
        return Err(EngineError::Refused(format!("limit must be 1 to {PAGE_LIMIT}, not {limit}")));
    }
    let from = match from {
        None => 0,
        Some(text) => parallaxcraft_types::u64_text::parse(text)
            .ok_or_else(|| EngineError::Refused(format!("from: {text:?} is not an index")))?,
    };
    let start = usize::try_from(from).unwrap_or(usize::MAX);
    Ok((start, start.saturating_add(usize::try_from(limit).unwrap_or(usize::MAX))))
}

/// The current image inventory of a project opened read-only.
pub(crate) struct CurrentInventory {
    /// Opened alone: no job state is loaded.
    pub project: Project,
    pub head: Revision,
    /// The id of `head`.
    pub head_hash: ContentHash,
    pub inventory: Inventory,
    /// The images whose source the last ingest or relink did not find ("source not found").
    pub missing: Vec<parallaxcraft_types::ImageId>,
}

/// The current inventory of the block, read-only, or none: no ingest has published one.
pub(crate) fn current_inventory(node: &str, project: &Path) -> Result<Option<CurrentInventory>, EngineError> {
    let project = Project::open(project, OpenMode::ReadOnly, node)?;
    let (head_hash, revision) = project.current_head()?;
    let Some(product) =
        revision.block(1).and_then(|b| b.current_product(parallaxcraft_pipeline::info::C01.output, "block"))
    else {
        return Ok(None);
    };
    let inventory = read_inventory(project.store(), &product.header)
        .map_err(|e| EngineError::Refused(format!("the image inventory cannot be read: {e:?}")))?;
    let missing =
        parallaxcraft_pipeline::stages::c01_ingest::read_source_map(project.store(), &product.header)
            .map(|m| m.not_found)
            .unwrap_or_default();
    Ok(Some(CurrentInventory { project, head: revision, head_hash, inventory, missing }))
}

/// The excluded images of the head revision `head`.
pub(crate) fn head_excluded(head: &Revision) -> Result<ExcludedImages, EngineError> {
    head.block(1)
        .map(|b| b.excluded_images())
        .transpose()
        .map(Option::unwrap_or_default)
        .map_err(|e| EngineError::Refused(format!("the saved excluded images are damaged: {e}")))
}

/// The sharpness of the photos by content hash.
pub(crate) type Quality = BTreeMap<ContentHash, Sharpness>;

/// What the image quality step measured, from its product in the head revision, or none: the step
/// has not run. A score belongs to the bytes of a photo, so it holds for a later inventory too.
pub(crate) fn head_quality(
    store: &dyn ArtifactStore,
    head: &Revision,
) -> Result<Option<Quality>, EngineError> {
    let Some(product) =
        head.block(1).and_then(|b| b.current_product(parallaxcraft_pipeline::info::C01Q.output, "block"))
    else {
        return Ok(None);
    };
    let table = read_quality(store, &product.header)
        .map_err(|e| EngineError::Refused(format!("the image quality cannot be read: {e}")))?;
    Ok(Some(table.scores.into_iter().map(|s| (s.hash, s.sharpness)).collect()))
}

/// The labels of the eligible images of the inventory whose sharpness score is below `value`, and
/// the number of eligible images with no score: those are not below any value.
pub(crate) fn labels_below_sharpness(
    inventory: &Inventory,
    quality: &Quality,
    value: f64,
) -> (Vec<String>, u64) {
    let (mut below, mut not_measured) = (Vec::new(), 0);
    for image in inventory.eligible() {
        match quality.get(&image.content.hash) {
            Some(s) if s.score < value => below.push(image.label.clone()),
            Some(_) => {}
            None => not_measured += 1,
        }
    }
    (below, not_measured)
}

fn sensor_row(s: &SensorRecord, inventory: &Inventory, setup: Option<&SensorSetup>) -> SensorRow {
    let key = &s.sensor.key;
    let name =
        [key.make.as_deref(), key.model.as_deref()].into_iter().flatten().collect::<Vec<_>>().join(" ");
    let no_focal = s.sensor.start_source == StartSource::NoFocalLength;
    SensorRow {
        id: s.sensor.id.to_string(),
        name: if name.is_empty() { s.sensor.label.clone() } else { name },
        images: inventory.images.iter().filter(|i| i.sensor == s.sensor.id).count() as u64,
        start_source: start_source_words(s.sensor.start_source).into(),
        f_px: (!no_focal).then_some(s.sensor.terms.f),
        pixel_mm: s.pixel_mm,
        no_focal: s.no_focal.map(|r| {
            match r {
                NoFocalReason::NoFocalMetadata => {
                    "the images have no focal length, focal-plane resolution, or 35 mm value"
                }
                NoFocalReason::FocalMetadataNotUsable => "there is focal metadata, but no rule can use it",
            }
            .to_string()
        }),
        notes: s.notes.iter().map(note_words).collect(),
        split_by: s.split_by.clone(),
        label: s.sensor.label.clone(),
        model: s.sensor.model.id().into(),
        given: s
            .given
            .iter()
            .map(|(t, src)| format!("{}: {}", parallaxcraft_types::term_name(*t), start_source_words(*src)))
            .collect(),
        made_from: s.made_from.clone(),
        merged_into: s.merged_into.and_then(|id| inventory.sensor(id)).map(|t| t.sensor.label.clone()),
        circle: match (&s.circle, &s.circle_not_used) {
            (Some(c), _) => Some(format!(
                "image circle at ({:.1}, {:.1}), radius {:.1} px: the area outside it is not used",
                c.centre[0], c.centre[1], c.radius
            )),
            (None, Some(why)) => Some(format!("no image circle is used: {why}")),
            (None, None) => None,
        },
        width: key.width,
        height: key.height,
        terms: term_rows(s, setup),
        setup: SensorSetupRow {
            model: setup.and_then(|u| u.model).map(|m| m.id().to_string()),
            focal_mm: setup.and_then(|u| u.focal_mm),
            pixel_mm: setup.and_then(|u| u.pixel_mm),
            lens_preset: setup.and_then(|u| u.lens_preset.as_ref()).map(|l| l.name.clone()),
            lens_fov: setup.and_then(|u| u.lens_preset.as_ref()).map(|l| l.fov_deg),
        },
    }
}

/// The terms of the sensor's camera model: the start value, the saved state, its source, and
/// what the user set for the next ingest.
fn term_rows(s: &SensorRecord, setup: Option<&SensorSetup>) -> Vec<TermRow> {
    s.sensor
        .model
        .terms()
        .iter()
        .map(|&t| {
            let state = s.sensor.term_states.get(t);
            let source = if t == FrameTerm::F {
                start_source_words(s.sensor.start_source)
            } else if let Some(src) = s.given.get(&t) {
                start_source_words(*src)
            } else if state == TermState::FixedByUser {
                "given by the user"
            } else {
                "the default"
            };
            let user = setup.and_then(|u| u.terms.get(&t));
            TermRow {
                term: t.name().into(),
                value: s.sensor.terms.get(t),
                state: match state {
                    TermState::Free => "free",
                    TermState::FreeFromGivenStart => "free_from_given_start",
                    TermState::FixedByUser => "fixed_by_user",
                    TermState::FixedByDefault => "fixed_by_default",
                }
                .into(),
                source: source.into(),
                user_value: user.and_then(|u| u.value),
                user_state: user.and_then(|u| u.state).map(|st| {
                    match st {
                        UserTermState::Fixed => "fixed",
                        UserTermState::Free => "free",
                    }
                    .into()
                }),
            }
        })
        .collect()
}

fn start_source_words(source: StartSource) -> &'static str {
    match source {
        StartSource::User => "given by the user",
        StartSource::MetadataCalibration => "a start calibration from metadata",
        StartSource::FocalPlaneResolution => "focal length and focal-plane resolution (rule 1)",
        StartSource::Exif35mm => "35 mm equivalent (rule 2)",
        StartSource::LensPreset => "a lens preset (rule 3)",
        StartSource::FieldOfViewSearch => "the field-of-view search (rule 3)",
        StartSource::NoFocalLength => "no focal length",
    }
}

fn note_words(note: &StartNote) -> String {
    match note {
        StartNote::FocalLengthImplausible { mm } => {
            format!("the focal length {mm} mm is not plausible; not used")
        }
        StartNote::PixelSizeImplausible { mm } => {
            format!("the pixel size {} × {} mm is not plausible; rule 1 not used", mm[0], mm[1])
        }
        StartNote::UnknownResolutionUnit { unit } => {
            format!("the focal-plane resolution unit {unit} is not an Exif unit; rule 1 not used")
        }
        StartNote::AspectDiffers { fx, fy } => format!("fx {fx:.1} and fy {fy:.1} differ: b1 is free"),
        StartNote::RulesDisagree { focal_plane, exif_35mm } => {
            format!("rule 1 gives {focal_plane:.1} px and rule 2 {exif_35mm:.1} px; rule 1 used")
        }
        StartNote::MetadataCalibrationNotUsable { reason } => {
            format!("the start calibration of the metadata is not used: {reason}")
        }
        StartNote::MetadataCalibrationReplaced => {
            "the user's values replace the start calibration of the metadata, whose terms stay together"
                .into()
        }
        StartNote::FocalMmWithoutPixelSize { mm } => {
            format!("the focal length {mm} mm is not used: no pixel size is known")
        }
        StartNote::LensPresetNotUsable { fov_deg } => {
            format!("the lens preset of {fov_deg}° cannot give a frame-model focal length")
        }
        StartNote::WideLens { fov_deg } => format!(
            "the diagonal field of view of the start is {fov_deg:.0}°: the fisheye model may fit the lens better"
        ),
    }
}

/// The outcome of a file of the report, and its detail in words.
fn file_outcome(outcome: &FileOutcome, inventory: &Inventory) -> (&'static str, String) {
    let label = |id| inventory.image(id).map_or_else(|| id.to_string(), |i| i.label.clone());
    match outcome {
        FileOutcome::Image { image } => ("image", label(*image)),
        FileOutcome::Duplicate { of } => ("duplicate", format!("the same bytes as {}", label(*of))),
        FileOutcome::Changed { image, .. } => {
            ("changed", format!("other bytes at the path of {}; it waits for a decision", label(*image)))
        }
        FileOutcome::Error { code, detail, .. } => ("error", format!("{code}: {detail}")),
        FileOutcome::NotSupported { code, detail, .. } => ("not_supported", format!("{code}: {detail}")),
        FileOutcome::Excluded { reason } => ("excluded", reason.clone()),
        FileOutcome::Skipped => ("skipped", "in a read batch that was skipped".into()),
    }
}
