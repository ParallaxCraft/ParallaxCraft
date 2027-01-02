//! The product checks of the nightly `phone-28` run for C1, C4 to C7, C9, and C11 to C13
//! (plans/fv/evaluation.md §10 "MVP (D23)": each stage package adds its own product checks;
//! plans/plan.md §10 "MVP gate of a stage": the product, validity, frame, and failure checks).
//!
//! Each check reads the product that the run published, through the stage's own reader (or, for
//! an export, the written files through our own readers: never an independent one, which is the
//! export gate's business), turns it into a small summary, and judges the summary. A missing
//! product, or a step that did not end `ok` or `partial`, fails or is not run with its reason;
//! it never passes. The values are numbers of the run, never an accuracy claim and never a
//! comparison with the reference run (D18).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use parallaxcraft_project::{OpenMode, Project};

use crate::cases::{Measured, RunOutput, published};

fn values<const N: usize>(pairs: [(&str, f64); N]) -> Measured {
    Measured::Values(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn open(run: &RunOutput) -> Result<Project, Measured> {
    Project::open(&run.project, OpenMode::ReadOnly, "eval")
        .map_err(|e| Measured::Failed(format!("the project: {e}")))
}

fn flag(b: bool) -> f64 {
    f64::from(u8::from(b))
}

// ---------------------------------------------------------------------------------------------
// C1: the image list.
// ---------------------------------------------------------------------------------------------

/// One image record of the list, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct ListedImage {
    /// Root and path of its source.
    pub source: String,
    /// The content hash of its bytes.
    pub content: String,
    pub sensor: String,
    pub eligible: bool,
    /// The bytes were read and checked by this ingest.
    pub read: bool,
}

/// One sensor of the list: its start focal length (0 with no focal length) and whether it states
/// "no focal length".
#[derive(Clone, Debug, PartialEq)]
pub struct ListedSensor {
    pub sensor: String,
    pub start_f: f64,
    pub no_focal: bool,
}

/// C1: every image listed once (one record per source and per content), each on a listed sensor,
/// every eligible image read by this ingest, and each sensor with a usable start or the stated
/// "no focal length". Values: the counts and the start f of the first sensor.
pub fn judge_image_list(
    images: &[ListedImage],
    sensors: &[ListedSensor],
    duplicate_files: usize,
) -> Measured {
    let mut sources = BTreeSet::new();
    let mut contents = BTreeSet::new();
    let known: BTreeSet<&str> = sensors.iter().map(|s| s.sensor.as_str()).collect();
    for i in images {
        if !sources.insert(&i.source) || !contents.insert(&i.content) {
            return Measured::Failed(format!("{} is listed twice", i.source));
        }
        if !known.contains(i.sensor.as_str()) {
            return Measured::Failed(format!("{}: its sensor {} is not listed", i.source, i.sensor));
        }
        if i.eligible && !i.read {
            return Measured::Failed(format!("{}: eligible but not read by this ingest", i.source));
        }
    }
    for s in sensors {
        let usable = s.start_f.is_finite() && s.start_f > 0.0;
        if usable == s.no_focal || (s.no_focal && s.start_f != 0.0) {
            return Measured::Failed(format!(
                "sensor {}: start f {} with no_focal {}",
                s.sensor, s.start_f, s.no_focal
            ));
        }
    }
    let eligible = images.iter().filter(|i| i.eligible).count();
    values([
        ("images", images.len() as f64),
        ("eligible_images", eligible as f64),
        ("not_eligible", (images.len() - eligible) as f64),
        ("sensors", sensors.len() as f64),
        ("sensors_without_focal", sensors.iter().filter(|s| s.no_focal).count() as f64),
        ("start_f_px", sensors.first().map_or(0.0, |s| s.start_f)),
        ("duplicate_files", duplicate_files as f64),
    ])
}

/// C1 (plans/fv/sparse.md §5.1): the published image list, read by its reader.
pub fn image_list_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use parallaxcraft_pipeline::stages::c01_ingest::{FileOutcome, ImageOutcome, read_inventory};

    let read = || -> Result<_, Measured> {
        let header = published(run, "c01")?;
        let project = open(run)?;
        read_inventory(project.store(), &header).map_err(|e| Measured::Failed(format!("the image list: {e}")))
    };
    let inv = match read() {
        Ok(i) => i,
        Err(m) => return m,
    };
    let images: Vec<ListedImage> = inv
        .images
        .iter()
        .map(|i| ListedImage {
            source: format!("{}/{}", i.source.root, i.source.path),
            content: i.content.hash.to_string(),
            sensor: i.sensor.to_string(),
            eligible: i.eligible,
            read: i.outcome == ImageOutcome::Ok,
        })
        .collect();
    let sensors: Vec<ListedSensor> = inv
        .sensors
        .iter()
        .map(|s| ListedSensor {
            sensor: s.sensor.id.to_string(),
            start_f: s.sensor.terms.f,
            no_focal: s.no_focal.is_some(),
        })
        .collect();
    let duplicates = inv.files.iter().filter(|f| matches!(f.outcome, FileOutcome::Duplicate { .. })).count();
    judge_image_list(&images, &sensors, duplicates)
}

// ---------------------------------------------------------------------------------------------
// C4: the model frame.
// ---------------------------------------------------------------------------------------------

/// The model frame state, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameSummary {
    /// The state names the orientation that the run published.
    pub orientation_matches: bool,
    /// Its component is one of that orientation.
    pub component_known: bool,
    pub component: u32,
    /// The box passes its own checks (finite, positive extents, proper axes).
    pub volume_valid: bool,
    /// The largest difference between the rotation of the frame and the transposed box axes.
    pub rotation_error: f64,
    pub half_extents: [f64; 3],
    pub automatic: bool,
}

/// C4: the frame belongs to the run's orientation and one of its components, its box is valid,
/// and the frame is the rotation of its box (`X_model = Qᵀ · X_internal`). Values: the component,
/// the box size, and whether the box is the automatic one.
pub fn judge_model_frame(s: &FrameSummary) -> Measured {
    if !s.orientation_matches {
        return Measured::Failed("the model frame names another orientation than the run's".into());
    }
    if !s.component_known {
        return Measured::Failed(format!("the orientation has no component {}", s.component));
    }
    if !s.volume_valid {
        return Measured::Failed("the work volume is not a valid box".into());
    }
    if s.rotation_error.is_nan() || s.rotation_error > 1e-9 {
        return Measured::Failed(format!(
            "the frame is not the rotation of its box ({:e})",
            s.rotation_error
        ));
    }
    let [x, y, z] = s.half_extents.map(|h| 2.0 * h);
    values([
        ("component", f64::from(s.component)),
        ("size_x", x),
        ("size_y", y),
        ("size_z", z),
        ("automatic_box", flag(s.automatic)),
    ])
}

/// C4 (plans/fv/sparse.md §5.5): the published model frame state, read by its reader.
pub fn model_frame_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use nalgebra::{Quaternion, UnitQuaternion};
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_pipeline::stages::c04_model_frame::{VolumeSource, read_state};

    let read = || -> Result<_, Measured> {
        let (orientation, state) = (published(run, "c03")?, published(run, "c04")?);
        let project = open(run)?;
        let s = read_state(project.store(), &state)
            .map_err(|e| Measured::Failed(format!("the model frame: {e}")))?;
        let (_, components, _) = read_orientation(project.store(), &orientation)
            .map_err(|e| Measured::Failed(format!("the orientation product: {e}")))?;
        Ok((orientation, s, components))
    };
    let (orientation, s, components) = match read() {
        Ok(r) => r,
        Err(m) => return m,
    };
    let [w, i, j, k] = s.frame.rotation;
    let q = UnitQuaternion::from_quaternion(Quaternion::new(w, i, j, k));
    let unit = (Quaternion::new(w, i, j, k).norm() - 1.0).abs() < 1e-9;
    let rotation_error = if unit {
        (q.to_rotation_matrix().into_inner() - s.volume.q().transpose()).abs().max()
    } else {
        f64::INFINITY
    };
    judge_model_frame(&FrameSummary {
        orientation_matches: s.orientation == orientation,
        component_known: components.iter().any(|c| c.id.0 == s.component),
        component: s.component,
        volume_valid: s.volume.validate().is_ok(),
        rotation_error,
        half_extents: s.volume.half_extents,
        automatic: s.volume_source == VolumeSource::Automatic,
    })
}

// ---------------------------------------------------------------------------------------------
// C5: the depth maps.
// ---------------------------------------------------------------------------------------------

/// The outcome of one planned image in the depth product's item manifest.
#[derive(Clone, Debug, PartialEq)]
pub enum ItemState {
    Depth { valid: u64 },
    Empty,
    Missing,
}

/// One stored map, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct MapSummary {
    pub image: u64,
    /// The map's header names the image of its role and the frame of the product.
    pub header_matches: bool,
    pub width: u32,
    pub height: u32,
    /// The pixels with image data (the view mask).
    pub mask_pixels: u64,
    /// The valid samples of its first level, counted, and as the header states them.
    pub valid: u64,
    pub header_valid: u64,
    /// A virtual view's valid places of the physical image grid, as its header states them
    /// (none for the one view of a photo, whose pixels are its places).
    pub places: Option<u64>,
}

impl MapSummary {
    /// The valid samples the map adds to its image's item: its places, else its pixels.
    fn counted(&self) -> u64 {
        self.places.unwrap_or(self.valid)
    }
}

/// The depth product, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthSummary {
    /// The images of the plan, with the outcome of each in the item manifest and the number of
    /// its maps when it has a result (its virtual views, or 1 for the one view of a photo).
    pub items: Vec<(u64, ItemState, usize)>,
    pub maps: Vec<MapSummary>,
    /// The oriented images of the model frame's component, and how many the plan left out as
    /// excluded.
    pub oriented: BTreeSet<u64>,
    pub excluded: u64,
    pub complete: bool,
}

/// C5: one planned item per oriented image of the frame's component (less the excluded ones);
/// a map for each view of each item with a result (an image with virtual views has one per view),
/// in the product's frame, whose counted valid samples (summed over the views, in places of the
/// physical grid) are the stated ones (more than zero for a map with depth, zero for an empty one), and no map for a
/// missing item. Values: the counts, the size of the first map, and the valid share (valid
/// samples over the pixels with image data), pooled and of the weakest map.
pub fn judge_depth(s: &DepthSummary) -> Measured {
    let planned: BTreeSet<u64> = s.items.iter().map(|(i, ..)| *i).collect();
    if planned.len() != s.items.len() {
        return Measured::Failed("an image has two items".into());
    }
    if !planned.is_subset(&s.oriented) || planned.len() as u64 + s.excluded != s.oriented.len() as u64 {
        return Measured::Failed(format!(
            "{} planned and {} excluded images, {} oriented in the component",
            planned.len(),
            s.excluded,
            s.oriented.len()
        ));
    }
    // Per image: its maps and their counted valid samples.
    let mut maps: BTreeMap<u64, (usize, u64)> = BTreeMap::new();
    for m in &s.maps {
        let e = maps.entry(m.image).or_default();
        (e.0, e.1) = (e.0 + 1, e.1 + m.counted());
    }
    if !maps.keys().all(|i| planned.contains(i)) {
        return Measured::Failed("a map with no item".into());
    }
    for m in &s.maps {
        if !m.header_matches || m.valid != m.header_valid || m.valid > m.mask_pixels {
            return Measured::Failed(format!(
                "the map of image {} does not match its header or its role",
                m.image
            ));
        }
    }
    for (image, state, views) in &s.items {
        let ok = match (state, maps.get(image)) {
            (ItemState::Depth { valid }, Some(&(n, counted))) => {
                n == *views && *valid > 0 && counted == *valid
            }
            (ItemState::Empty, Some(&(n, counted))) => n == *views && counted == 0,
            (ItemState::Missing, None) => true,
            _ => false,
        };
        if !ok {
            return Measured::Failed(format!("image {image}: the item {state:?} does not match its map"));
        }
    }
    let share = |m: &MapSummary| if m.mask_pixels == 0 { 0.0 } else { m.valid as f64 / m.mask_pixels as f64 };
    let (valid, pixels) = s.maps.iter().fold((0u64, 0u64), |(v, p), m| (v + m.valid, p + m.mask_pixels));
    let count = |f: fn(&ItemState) -> bool| s.items.iter().filter(|(_, st, _)| f(st)).count() as f64;
    let first = s.maps.first();
    values([
        ("planned_images", s.items.len() as f64),
        ("maps_with_depth", count(|st| matches!(st, ItemState::Depth { .. }))),
        ("empty_maps", count(|st| *st == ItemState::Empty)),
        ("missing_maps", count(|st| *st == ItemState::Missing)),
        ("width", first.map_or(0.0, |m| f64::from(m.width))),
        ("height", first.map_or(0.0, |m| f64::from(m.height))),
        ("valid_share", if pixels == 0 { 0.0 } else { valid as f64 / pixels as f64 }),
        ("valid_share_min", s.maps.iter().map(share).fold(f64::INFINITY, f64::min).min(1.0)),
        ("complete", flag(s.complete)),
    ])
}

/// The oriented images of the model frame's component, from the run's C3 and C4 products.
fn frame_component_images(project: &Project, run: &RunOutput) -> Result<BTreeSet<u64>, Measured> {
    use parallaxcraft_pipeline::stages::c03_orient::read_orientation;
    use parallaxcraft_pipeline::stages::c04_model_frame::read_state;

    let fail = |e: String| Measured::Failed(e);
    let state = read_state(project.store(), &published(run, "c04")?)
        .map_err(|e| fail(format!("the model frame: {e}")))?;
    let (_, components, _) = read_orientation(project.store(), &published(run, "c03")?)
        .map_err(|e| fail(format!("the orientation product: {e}")))?;
    let component = components
        .iter()
        .find(|c| c.id.0 == state.component)
        .ok_or_else(|| fail(format!("the orientation has no component {}", state.component)))?;
    Ok(component.cameras.iter().map(|k| k.image.0).collect())
}

/// C5 (plans/fv/dense.md §5.10, §5.11): the published depth product, read by its reader, every
/// map decoded (the decoder checks each valid sample: finite positive depth, support).
pub fn depth_maps_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use parallaxcraft_artifact::depth::DepthMap;
    use parallaxcraft_pipeline::stages::c05_depth::{ItemOutcome, read_product};
    use parallaxcraft_store::{ArtifactStore, READ_BUDGET};

    let read = || -> Result<DepthSummary, Measured> {
        let header = published(run, "c05")?;
        let project = open(run)?;
        let fail = |e: String| Measured::Failed(e);
        let p =
            read_product(project.store(), &header).map_err(|e| fail(format!("the depth product: {e}")))?;
        let mut maps = Vec::new();
        for (image, hash) in &p.maps {
            let bytes = project
                .store()
                .get(hash, &READ_BUDGET)
                .map_err(|e| fail(format!("the map of image {image}: {e}")))?;
            let m =
                DepthMap::decode(hash, &bytes).map_err(|e| fail(format!("the map of image {image}: {e}")))?;
            let level =
                m.levels.first().ok_or_else(|| fail(format!("the map of image {image} has no level")))?;
            maps.push(MapSummary {
                image: image.0,
                header_matches: m.header.image.image == *image && Some(m.header.frame) == p.content.frame,
                width: level.width,
                height: level.height,
                mask_pixels: m.view_mask.iter().filter(|v| **v).count() as u64,
                valid: level.valid.iter().filter(|v| **v).count() as u64,
                header_valid: m.header.valid,
                places: m.header.places,
            });
        }
        let items = p
            .items
            .items
            .iter()
            .map(|e| {
                let state = match e.outcome {
                    ItemOutcome::Depth { valid, .. } => ItemState::Depth { valid },
                    ItemOutcome::Empty { .. } => ItemState::Empty,
                    ItemOutcome::Missing { .. } => ItemState::Missing,
                };
                (e.image.image.0, state, e.views.len().max(1))
            })
            .collect();
        Ok(DepthSummary {
            items,
            maps,
            oriented: frame_component_images(&project, run)?,
            excluded: p.plan.excluded,
            complete: p.content.solution_status == parallaxcraft_types::SolutionStatus::Complete,
        })
    };
    match read() {
        Ok(s) => judge_depth(&s),
        Err(m) => m,
    }
}

// ---------------------------------------------------------------------------------------------
// C6: the dense cloud.
// ---------------------------------------------------------------------------------------------

/// The dense cloud, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct CloudSummary {
    /// The cloud's frame is that of the depth product it was made from.
    pub frame_matches: bool,
    /// The points the header states, and those of the blocks.
    pub header_points: u64,
    pub points: u64,
    /// The total of the stored support histogram.
    pub histogram_total: u64,
    /// Points not finite, or outside the work volume.
    pub outside: u64,
    /// Points by support count (index 0: support 0, never valid).
    pub support: Vec<u64>,
    /// Points with a stored colour.
    pub coloured: u64,
    /// Points stored grey for want of a colour sample.
    pub uncoloured: u64,
    pub spacing: f64,
    pub complete: bool,
}

/// C6: in the frame of its depth maps, its blocks hold the stated points, all finite and inside
/// the work volume, each with a support count of at least 1 that the histogram counts. Values:
/// the points, the spacing, the coloured share, and the support (confidence) range and median.
pub fn judge_cloud(s: &CloudSummary) -> Measured {
    if !s.frame_matches {
        return Measured::Failed("the cloud is not in the frame of its depth maps".into());
    }
    if s.points == 0 || s.points != s.header_points || s.histogram_total != s.points {
        return Measured::Failed(format!(
            "{} points in the blocks, {} in the header, {} in the histogram",
            s.points, s.header_points, s.histogram_total
        ));
    }
    if s.outside > 0 {
        return Measured::Failed(format!("{} points are not finite or outside the work volume", s.outside));
    }
    if s.support.first().is_some_and(|n| *n > 0) {
        return Measured::Failed("a point has no support".into());
    }
    let nonzero: Vec<usize> = (0..s.support.len()).filter(|k| s.support[*k] > 0).collect();
    let mut seen = 0;
    let median = (0..s.support.len()).find(|k| {
        seen += s.support[*k];
        2 * seen >= s.points
    });
    values([
        ("points", s.points as f64),
        ("spacing", s.spacing),
        ("coloured_share", (s.coloured - s.uncoloured.min(s.coloured)) as f64 / s.points as f64),
        ("support_min", nonzero.first().map_or(0.0, |k| *k as f64)),
        ("support_median", median.unwrap_or(0) as f64),
        ("support_max", nonzero.last().map_or(0.0, |k| *k as f64)),
        ("complete", flag(s.complete)),
    ])
}

/// C6 (plans/fv/dense.md §5.11): the published dense cloud, read by its reader, every block read.
pub fn dense_cloud_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use nalgebra::Vector3;
    use parallaxcraft_artifact::container::ReadBudget;
    use parallaxcraft_pipeline::stages::c05_depth::read_product;
    use parallaxcraft_pipeline::stages::c06_dense_cloud::{read_block, read_dense_cloud};
    use parallaxcraft_store::ArtifactStore;

    let read = || -> Result<CloudSummary, Measured> {
        let (header, depth) = (published(run, "c06")?, published(run, "c05")?);
        let project = open(run)?;
        let fail = |e: String| Measured::Failed(e);
        let store = project.store();
        let c = read_dense_cloud(store, &header).map_err(|e| fail(format!("the dense cloud: {e}")))?;
        let d = read_product(store, &depth).map_err(|e| fail(format!("the depth product: {e}")))?;
        let v = &c.header.work_volume;
        let r = v.rotation().map_err(fail)?;
        let mut s = CloudSummary {
            frame_matches: d.content.frame == Some(c.header.frame) && c.content.frame == Some(c.header.frame),
            header_points: c.header.points,
            points: 0,
            histogram_total: 0,
            outside: 0,
            support: vec![0; 256],
            coloured: 0,
            uncoloured: c.header.counts.uncoloured,
            spacing: c.header.spacing,
            complete: c.content.solution_status == parallaxcraft_types::SolutionStatus::Complete,
        };
        for b in &c.refs.blocks {
            let block = read_block(store, b).map_err(|e| fail(format!("block {b}: {e}")))?;
            s.points += block.len() as u64;
            s.coloured += block.colour.len() as u64;
            for (p, support) in block.position.iter().zip(&block.support) {
                let x = r * Vector3::from(*p);
                let inside = (0..3).all(|a| x[a] >= v.min[a] - 1e-9 && x[a] <= v.max[a] + 1e-9);
                s.outside += u64::from(!(p.iter().all(|c| c.is_finite()) && inside));
                s.support[usize::from(*support)] += 1;
            }
        }
        if let Some(h) = c.refs.histogram {
            let bytes = store.get(&h, &ReadBudget { bytes: 1 << 20 }).map_err(|e| fail(e.to_string()))?;
            let histogram = parallaxcraft_pointcloud::histogram::SupportHistogram::from_bytes(&bytes)
                .map_err(|e| fail(format!("the support histogram: {e}")))?;
            s.histogram_total = histogram.total();
        }
        Ok(s)
    };
    match read() {
        Ok(s) => judge_cloud(&s),
        Err(m) => m,
    }
}

// ---------------------------------------------------------------------------------------------
// C7: the saved confidence threshold.
// ---------------------------------------------------------------------------------------------

/// The threshold edit of the run and what the revision it made holds.
#[derive(Clone, Debug, PartialEq)]
pub struct ThresholdSummary {
    /// The value and the upper bound that the edit reports.
    pub value: Option<String>,
    pub max: Option<String>,
    /// The effective minimum and the saved maximum of the edit's revision.
    pub effective_min: u8,
    pub effective_max: Option<u8>,
    /// The threshold that the run's surface states, when the run made one.
    pub mesh_threshold: Option<u8>,
}

/// C7: the edit's value is a support count of 1 to 255, its bound (when given) is at least the
/// value, and the revision that holds the edit has them as its effective filter. Values: the
/// value, the bound (0: none), and the threshold of the run's surface.
pub fn judge_threshold(s: &ThresholdSummary) -> Measured {
    let parse = |t: &Option<String>| t.as_deref().map(str::parse::<u8>);
    let (value, max) = match (parse(&s.value), parse(&s.max)) {
        (Some(Ok(v)), None) if v >= 1 => (v, None),
        (Some(Ok(v)), Some(Ok(m))) if v >= 1 && m >= v => (v, Some(m)),
        _ => {
            return Measured::Failed(format!(
                "the edit's value {:?} and bound {:?} are not a filter",
                s.value, s.max
            ));
        }
    };
    if s.effective_min != value || s.effective_max != max {
        return Measured::Failed(format!(
            "the revision of the edit holds {} to {:?}, the edit {value} to {max:?}",
            s.effective_min, s.effective_max
        ));
    }
    values([
        ("threshold", f64::from(value)),
        ("max", f64::from(max.unwrap_or(0))),
        ("mesh_threshold", f64::from(s.mesh_threshold.unwrap_or(0))),
    ])
}

/// C7 (plans/fv/dense.md §5.11; jobs §4.4): the setup edit of the run's pipeline file, and the
/// revision it made, read again.
pub fn threshold_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use std::str::FromStr;

    use parallaxcraft_types::ContentHash;

    let Some(edit) = run.result.edits.iter().rev().find(|e| e.kind == "confidence_threshold") else {
        return Measured::NotRun("the run made no confidence threshold edit".into());
    };
    let read = || -> Result<ThresholdSummary, Measured> {
        let fail = |e: String| Measured::Failed(e);
        let project = open(run)?;
        let hash =
            ContentHash::from_str(&edit.revision).map_err(|e| fail(format!("the edit's revision: {e}")))?;
        let revision = project.read_revision(&hash).map_err(|e| fail(format!("the edit's revision: {e}")))?;
        let filter =
            revision.effective_confidence_filter().map_err(|e| fail(format!("the saved filter: {e}")))?;
        let mesh_threshold = match crate::cases::published_surface(run) {
            Ok(p) => Some(p.surface.header.threshold),
            Err(_) => None,
        };
        Ok(ThresholdSummary {
            value: edit.value.clone(),
            max: edit.max.clone(),
            effective_min: filter.min.get(),
            effective_max: filter.max.map(|m| m.get()),
            mesh_threshold,
        })
    };
    match read() {
        Ok(s) => judge_threshold(&s),
        Err(m) => m,
    }
}

// ---------------------------------------------------------------------------------------------
// C9: the decimated surface.
// ---------------------------------------------------------------------------------------------

/// The decimation result, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct DecimationSummary {
    /// The result names the surface the run's mesh step published, and is in its frame.
    pub source_matches: bool,
    /// `decimated` or `unchanged`.
    pub outcome: String,
    pub budget: u64,
    pub source_faces: u64,
    /// The faces the report states, and those of the stored surface.
    pub faces: u64,
    pub stored_faces: u64,
    pub vertices: u64,
    pub parts_before: u64,
    pub parts_after: u64,
    pub coloured: bool,
    pub complete: bool,
}

/// C9: the result of the run's surface, with as many faces as the report states: at most the
/// budget when decimated; the full surface given back when it met the budget. Values: the face
/// and vertex counts, the budget, the parts, colours, and the status.
pub fn judge_decimation(s: &DecimationSummary) -> Measured {
    if !s.source_matches {
        return Measured::Failed("the result does not name the run's surface or its frame".into());
    }
    if s.faces != s.stored_faces || s.faces == 0 {
        return Measured::Failed(format!(
            "the report states {} faces, the surface holds {}",
            s.faces, s.stored_faces
        ));
    }
    let ok = match s.outcome.as_str() {
        "decimated" => s.faces <= s.budget && s.faces < s.source_faces,
        "unchanged" => s.source_faces <= s.budget && s.faces == s.source_faces,
        _ => false,
    };
    if !ok {
        return Measured::Failed(format!(
            "{}: {} faces of {} for a budget of {}",
            s.outcome, s.faces, s.source_faces, s.budget
        ));
    }
    values([
        ("faces", s.faces as f64),
        ("vertices", s.vertices as f64),
        ("budget", s.budget as f64),
        ("source_faces", s.source_faces as f64),
        ("parts_before", s.parts_before as f64),
        ("parts_after", s.parts_after as f64),
        ("decimated", flag(s.outcome == "decimated")),
        ("coloured", flag(s.coloured)),
        ("complete", flag(s.complete)),
    ])
}

/// C9 (plans/fv/dense.md §5.13): the published decimation result, read by its reader.
pub fn decimation_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use parallaxcraft_pipeline::stages::c09_decimate::read_product;

    let read = || -> Result<DecimationSummary, Measured> {
        let (header, mesh) = (published(run, "c09")?, published(run, "c08")?);
        let project = open(run)?;
        let p = read_product(project.store(), &header)
            .map_err(|e| Measured::Failed(format!("the decimation result: {e}")))?;
        let source = crate::cases::published_surface(run)?;
        let r = &p.report;
        Ok(DecimationSummary {
            source_matches: r.source_product == mesh && p.surface.header.frame == source.surface.header.frame,
            outcome: r.outcome.clone(),
            budget: r.budget,
            source_faces: r.source_faces,
            faces: r.faces,
            stored_faces: p.surface.faces.len() as u64,
            vertices: p.surface.positions.len() as u64,
            parts_before: r.parts_before,
            parts_after: r.parts_after,
            coloured: p.surface.header.colour.is_some(),
            complete: p.content.solution_status == parallaxcraft_types::SolutionStatus::Complete,
        })
    };
    match read() {
        Ok(s) => judge_decimation(&s),
        Err(m) => m,
    }
}

// ---------------------------------------------------------------------------------------------
// C11 to C13: the exports, read back with our own readers.
// ---------------------------------------------------------------------------------------------

/// The files that the export step of `stage` published, by file name.
fn exported(run: &RunOutput, stage: &str) -> Result<BTreeMap<String, Vec<u8>>, Measured> {
    let Some(s) = run.result.stages.iter().find(|s| s.stage == stage) else {
        return Err(Measured::NotRun(format!("the run has no {stage} step")));
    };
    if !matches!(s.outcome.as_str(), "ok" | "partial") {
        return Err(Measured::Failed(format!(
            "the {stage} step ended {}{}",
            s.outcome,
            s.reason.as_deref().map(|r| format!(": {r}")).unwrap_or_default()
        )));
    }
    if s.files.is_empty() {
        return Err(Measured::Failed(format!("the {stage} step published no file")));
    }
    let base = run.project.parent().unwrap_or(Path::new("."));
    let mut files = BTreeMap::new();
    for f in &s.files {
        let path = base.join(f);
        let bytes = std::fs::read(&path).map_err(|e| Measured::Failed(format!("{}: {e}", path.display())))?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        files.insert(name, bytes);
    }
    Ok(files)
}

fn json_count(v: &serde_json::Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str()?.parse().ok())
}

/// The point export, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct PointExportSummary {
    /// The side file, or why it does not read.
    pub side: Result<parallaxcraft_formats::side::PointSideFile, String>,
    /// The point file's bytes against the side file: `Ok` when the header, every record, and
    /// every confidence agree with it.
    pub file: Result<u64, String>,
    /// The points of the run's cloud and the saved filter of the run's head.
    pub cloud_points: u64,
    pub saved_min: u8,
    pub saved_max: Option<u8>,
}

/// C11: the side file reads, names the model frame and the dense cloud, and states the saved
/// filter; the point file holds exactly the points it states, with finite values, each kept by
/// that filter; and no more points than the cloud. Values: the points and their share of the
/// cloud, the filter, and the file size.
pub fn judge_point_export(s: &PointExportSummary) -> Measured {
    let side = match &s.side {
        Ok(side) => side,
        Err(e) => return Measured::Failed(format!("the side file: {e}")),
    };
    let bytes = match &s.file {
        Ok(b) => *b,
        Err(e) => return Measured::Failed(format!("the point file: {e}")),
    };
    let points: u64 = side.points.parse().unwrap_or(u64::MAX);
    if side.frame != "model" || side.source != "dense_cloud" {
        return Measured::Failed(format!("the export is of {} in the {} frame", side.source, side.frame));
    }
    if points > s.cloud_points {
        return Measured::Failed(format!("{points} points exported from a cloud of {}", s.cloud_points));
    }
    if side.confidence_min != Some(s.saved_min) || side.confidence_max != s.saved_max {
        return Measured::Failed(format!(
            "the side file states the filter {:?} to {:?}, the project {} to {:?}",
            side.confidence_min, side.confidence_max, s.saved_min, s.saved_max
        ));
    }
    values([
        ("points", points as f64),
        ("kept_share", points as f64 / s.cloud_points.max(1) as f64),
        ("confidence_min", f64::from(s.saved_min)),
        ("columns", side.columns.len() as f64),
        ("file_bytes", bytes as f64),
    ])
}

/// C11 (plans/fv/formats.md §7.2): the published point file and side file, read back by the
/// formats crate's side-file reader and point-layout check.
pub fn points_export_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use parallaxcraft_formats::ply::{PointAttributes, PointLayout, PositionType};
    use parallaxcraft_formats::side::PointSideFile;
    use parallaxcraft_pipeline::stages::c06_dense_cloud::read_dense_cloud;
    use parallaxcraft_types::ConfidenceFilter;

    let read = || -> Result<PointExportSummary, Measured> {
        let files = exported(run, "c11")?;
        let fail = |e: String| Measured::Failed(e);
        let project = open(run)?;
        let cloud = read_dense_cloud(project.store(), &published(run, "c06")?)
            .map_err(|e| fail(format!("the dense cloud: {e}")))?;
        let replay = project.replay().map_err(|e| fail(format!("the project: {e}")))?;
        let (_, head) = project.current_revision(&replay).map_err(|e| fail(format!("the project: {e}")))?;
        let saved = head.effective_confidence_filter().map_err(|e| fail(format!("the saved filter: {e}")))?;
        let side = files
            .iter()
            .find(|(n, _)| n.ends_with(".json"))
            .ok_or_else(|| "no side file".to_string())
            .and_then(|(_, b)| PointSideFile::from_bytes(b).map_err(|e| e.to_string()));
        let file = side.as_ref().map_err(Clone::clone).and_then(|side| {
            let bytes = files.get(&side.file).ok_or(format!("no file {}", side.file))?;
            let has = |c: &str| side.columns.iter().any(|x| x == c);
            let layout = PointLayout {
                encoding: side.encoding,
                positions: if side.precision == "float" { PositionType::Float } else { PositionType::Double },
                attributes: PointAttributes {
                    normal: has("nx"),
                    colour: has("red"),
                    confidence: has("confidence"),
                },
            };
            if layout.columns() != side.columns.iter().map(String::as_str).collect::<Vec<_>>() {
                return Err(format!("the columns {:?} are not a point layout", side.columns));
            }
            let count: u64 = side.points.parse().map_err(|_| format!("the count {:?}", side.points))?;
            let filter = ConfidenceFilter { min: saved.min, max: saved.max };
            layout.check(bytes, count, |c| filter.keeps(c))?;
            Ok(bytes.len() as u64)
        });
        Ok(PointExportSummary {
            side: side.map_err(|e| e.to_string()),
            file,
            cloud_points: cloud.header.points,
            saved_min: saved.min.get(),
            saved_max: saved.max.map(|m| m.get()),
        })
    };
    match read() {
        Ok(s) => judge_point_export(&s),
        Err(m) => m,
    }
}

/// The camera export, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraExportSummary {
    /// `cameras.json`, parsed.
    pub json: Result<serde_json::Value, String>,
    /// The COLMAP text model read back: (images, points), or why it does not read; `None` when the
    /// export wrote none.
    pub colmap: Option<Result<(usize, usize), String>>,
    /// The oriented images of the frame's component.
    pub oriented: usize,
}

/// C12: `cameras.json` is our camera format in the model frame, with a pose for each oriented
/// image of the component and a reason for every other listed image; the COLMAP model, when
/// written, reads back with one image per oriented image. Values: the counts.
pub fn judge_camera_export(s: &CameraExportSummary) -> Measured {
    let json = match &s.json {
        Ok(j) => j,
        Err(e) => return Measured::Failed(format!("cameras.json: {e}")),
    };
    if json["format"] != parallaxcraft_formats::camera::CAMERA_FORMAT || json["frame"]["name"] != "model" {
        return Measured::Failed(format!(
            "cameras.json is a {} in the {} frame",
            json["format"], json["frame"]["name"]
        ));
    }
    let images = json["images"].as_array().map_or(&[][..], Vec::as_slice);
    let posed = images.iter().filter(|i| i.get("pose").is_some()).count();
    if posed != s.oriented || images.iter().any(|i| i.get("pose").is_none() && i.get("reason").is_none()) {
        return Measured::Failed(format!(
            "{posed} posed images for {} oriented ones, or one with neither",
            s.oriented
        ));
    }
    let (colmap_images, colmap_points) = match &s.colmap {
        None => (0, 0),
        Some(Err(e)) => return Measured::Failed(format!("the COLMAP model: {e}")),
        Some(Ok((i, p))) if *i == posed => (*i, *p),
        Some(Ok((i, _))) => return Measured::Failed(format!("the COLMAP model has {i} images, not {posed}")),
    };
    values([
        ("images", images.len() as f64),
        ("posed_images", posed as f64),
        ("sensors", json["sensors"].as_array().map_or(0, Vec::len) as f64),
        ("colmap", flag(s.colmap.is_some())),
        ("colmap_images", colmap_images as f64),
        ("colmap_points", colmap_points as f64),
    ])
}

/// C12 (plans/fv/formats.md §3.8, §7.2): the published camera files, read back.
pub fn cameras_export_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use craft_colmap::{CAMERAS_TXT, IMAGES_TXT, POINTS3D_TXT, ReadLimits, read_text};

    let read = || -> Result<CameraExportSummary, Measured> {
        let files = exported(run, "c12")?;
        let project = open(run)?;
        let oriented = frame_component_images(&project, run)?.len();
        let text = |n: &str| files.get(n).map(|b| String::from_utf8_lossy(b).into_owned());
        let json = files
            .get(parallaxcraft_formats::camera::CAMERA_JSON)
            .ok_or_else(|| "missing".to_string())
            .and_then(|b| serde_json::from_slice(b).map_err(|e| e.to_string()));
        let colmap = match (text(CAMERAS_TXT), text(IMAGES_TXT), text(POINTS3D_TXT)) {
            (Some(c), Some(i), Some(p)) => Some(
                read_text(&c, &i, &p, &ReadLimits::default())
                    .map(|m| (m.images.len(), m.points3d.len()))
                    .map_err(|e| e.to_string()),
            ),
            (None, None, None) => None,
            _ => Some(Err("only part of the text model was written".into())),
        };
        Ok(CameraExportSummary { json, colmap, oriented })
    };
    match read() {
        Ok(s) => judge_camera_export(&s),
        Err(m) => m,
    }
}

/// The raster export, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct RasterExportSummary {
    /// The side file, parsed.
    pub side: Result<serde_json::Value, String>,
    /// The PNG header of the image and of the mask: (width, height, bit depth, colour type).
    pub image: Option<(u32, u32, u8, u8)>,
    pub mask: Option<(u32, u32, u8, u8)>,
    /// The grid and the observed and filled pixel counts of the run's orthomosaic.
    pub grid: (u32, u32),
    pub observed: u64,
    pub filled: u64,
}

/// C13: the side file is the raster grid in the scale-not-known model frame; the image and the
/// mask are PNGs of the orthomosaic's grid (8-bit RGBA, 8-bit grey); the side file's counts are
/// the orthomosaic's. Values: the size and the observed and filled shares.
pub fn judge_raster_export(s: &RasterExportSummary) -> Measured {
    let side = match &s.side {
        Ok(j) => j,
        Err(e) => return Measured::Failed(format!("the side file: {e}")),
    };
    if side["schema"] != "parallaxcraft.raster-grid" || side["frame"]["status"] != "scale_not_known" {
        return Measured::Failed(format!(
            "the side file is a {} in a {} frame",
            side["schema"], side["frame"]["status"]
        ));
    }
    let (w, h) = s.grid;
    if s.image != Some((w, h, 8, 6)) || s.mask != Some((w, h, 8, 0)) {
        return Measured::Failed(format!(
            "the image {:?} and mask {:?} are not the {w} × {h} grid",
            s.image, s.mask
        ));
    }
    let count = |k: &str| json_count(&side["counts"][k]);
    let sized =
        json_count(&side["width"]) == Some(u64::from(w)) && json_count(&side["height"]) == Some(u64::from(h));
    if !sized || count("observed") != Some(s.observed) || count("filled") != Some(s.filled) {
        return Measured::Failed(format!(
            "the side file's size or counts are not the orthomosaic's: {}",
            side["counts"]
        ));
    }
    let total = (f64::from(w) * f64::from(h)).max(1.0);
    values([
        ("width", f64::from(w)),
        ("height", f64::from(h)),
        ("observed_share", s.observed as f64 / total),
        ("filled_share", s.filled as f64 / total),
    ])
}

/// C13 (plans/fv/formats.md §7.2): the published raster set, read back: the side file and the
/// PNG headers of the image and the mask.
pub fn raster_export_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use parallaxcraft_formats::check::png_header;
    use parallaxcraft_pipeline::stages::c10_orthomosaic::open as open_mosaic;

    let read = || -> Result<RasterExportSummary, Measured> {
        let files = exported(run, "c13")?;
        let project = open(run)?;
        let mosaic = open_mosaic(project.store(), &published(run, "c10")?)
            .map_err(|e| Measured::Failed(format!("the orthomosaic: {e}")))?;
        let side = files
            .iter()
            .find(|(n, _)| n.ends_with(".json"))
            .ok_or_else(|| "missing".to_string())
            .and_then(|(_, b)| serde_json::from_slice::<serde_json::Value>(b).map_err(|e| e.to_string()));
        let named = |key: &str| -> Option<&Vec<u8>> {
            let side = side.as_ref().ok()?;
            let name = if key == "mask" { side["mask"]["file"].as_str()? } else { side["image"].as_str()? };
            files.get(name)
        };
        let m = &mosaic.manifest;
        Ok(RasterExportSummary {
            image: named("image").and_then(|b| png_header(b)),
            mask: named("mask").and_then(|b| png_header(b)),
            side,
            grid: (m.grid.width, m.grid.height),
            observed: m.counts.observed,
            filled: m.counts.filled,
        })
    };
    match read() {
        Ok(s) => judge_raster_export(&s),
        Err(m) => m,
    }
}

/// The vertex and face counts of a PLY header, or why it does not read.
pub fn ply_counts(bytes: &[u8]) -> Result<(u64, u64), String> {
    let end = bytes.windows(11).position(|w| w == b"end_header\n").ok_or("no end_header")?;
    let header = std::str::from_utf8(&bytes[..end]).map_err(|_| "the header is not text")?;
    if !header.starts_with("ply\n") {
        return Err("not a PLY file".into());
    }
    let count = |element: &str| {
        header
            .lines()
            .find_map(|l| l.strip_prefix("element ")?.strip_prefix(element)?.trim().parse::<u64>().ok())
    };
    Ok((count("vertex ").ok_or("no vertex element")?, count("face ").ok_or("no face element")?))
}

/// The surface export, as the check sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceExportSummary {
    /// The side file, parsed.
    pub side: Result<serde_json::Value, String>,
    /// The PLY header's vertex and face counts (none: not a PLY export).
    pub ply: Option<Result<(u64, u64), String>>,
    /// The vertices and faces of the run's decimated surface.
    pub surface: (u64, u64),
}

/// C13 (surface): the side file is a surface export with the counts of the run's decimated
/// surface, and a PLY's header states the same counts. Values: the counts.
pub fn judge_surface_export(s: &SurfaceExportSummary) -> Measured {
    let side = match &s.side {
        Ok(j) => j,
        Err(e) => return Measured::Failed(format!("the side file: {e}")),
    };
    if side["schema"] != "parallaxcraft.surface-export" {
        return Measured::Failed(format!("the side file is a {}", side["schema"]));
    }
    let stated = (json_count(&side["vertices"]), json_count(&side["faces"]));
    if stated != (Some(s.surface.0), Some(s.surface.1)) {
        return Measured::Failed(format!("the side file states {stated:?}, the surface has {:?}", s.surface));
    }
    match &s.ply {
        Some(Err(e)) => return Measured::Failed(format!("the PLY file: {e}")),
        Some(Ok(c)) if *c != s.surface => {
            return Measured::Failed(format!("the PLY header states {c:?}, the surface has {:?}", s.surface));
        }
        _ => {}
    }
    values([("vertices", s.surface.0 as f64), ("faces", s.surface.1 as f64), ("ply", flag(s.ply.is_some()))])
}

/// C13 (surface; plans/fv/formats.md §7.5): the published surface set, read back: the side file
/// and the PLY header.
pub fn surface_export_check(run: &RunOutput, _comparison: &[PathBuf]) -> Measured {
    use parallaxcraft_pipeline::stages::c09_decimate::read_product;

    let read = || -> Result<SurfaceExportSummary, Measured> {
        let files = exported(run, "c13s")?;
        let project = open(run)?;
        let p = read_product(project.store(), &published(run, "c09")?)
            .map_err(|e| Measured::Failed(format!("the decimation result: {e}")))?;
        let side = files
            .iter()
            .find(|(n, _)| n.ends_with(".surface.json"))
            .ok_or_else(|| "missing".to_string())
            .and_then(|(_, b)| serde_json::from_slice::<serde_json::Value>(b).map_err(|e| e.to_string()));
        let ply = files.iter().find(|(n, _)| n.ends_with(".ply")).map(|(_, b)| ply_counts(b));
        Ok(SurfaceExportSummary {
            side,
            ply,
            surface: (p.surface.positions.len() as u64, p.surface.faces.len() as u64),
        })
    };
    match read() {
        Ok(s) => judge_surface_export(&s),
        Err(m) => m,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use parallaxcraft_client::{CommandResult, Status};

    use super::*;
    use crate::cases::PHONE28_CHECKS;

    fn values_of(m: Measured) -> BTreeMap<String, f64> {
        assert!(matches!(m, Measured::Values(_)), "expected values, got {m:?}");
        if let Measured::Values(v) = m { v } else { BTreeMap::new() }
    }

    fn fails(m: Measured, word: &str) {
        assert!(
            matches!(&m, Measured::Failed(r) if r.contains(word)),
            "expected a failure with {word:?}: {m:?}"
        );
    }

    /// A run of the stub-run graph whose steps all ended `outcome`, publishing nothing.
    fn run(outcome: &str, dir: &Path) -> RunOutput {
        let mut result = CommandResult::new("pipeline.run", Status::Failed);
        for stage in
            ["c01", "c02", "c03", "c04", "c05", "c06", "c08", "c09", "c10", "c11", "c12", "c13", "c13s"]
        {
            let report = serde_json::json!({
                "step": stage, "stage": stage, "outcome": outcome, "reason": "no_points: test",
                "tasks": 0, "committed": 0, "skipped": 0, "with_failed_attempts": 0,
            });
            result.stages.push(serde_json::from_value(report).unwrap());
        }
        RunOutput { project: dir.join("absent.pxc"), result, seconds: 0.0 }
    }

    /// No check passes on a run whose steps failed, that published nothing, or that has no
    /// steps: each fails or is not run, with a reason.
    #[test]
    fn checks_never_pass_without_their_products() {
        let tmp = tempfile::tempdir().unwrap();
        let mut empty = run("ok", tmp.path());
        empty.result.stages.clear();
        for r in [run("no_valid_solution", tmp.path()), run("ok", tmp.path()), empty] {
            for c in PHONE28_CHECKS {
                let m = (c.check.unwrap())(&r, &[]);
                assert!(
                    matches!(&m, Measured::Failed(x) | Measured::NotRun(x) if !x.is_empty()),
                    "{}: {m:?}",
                    c.id
                );
            }
        }
    }

    #[test]
    fn image_list_check_finds_doubles_unread_images_and_bad_starts() {
        let image = |n: usize| ListedImage {
            source: format!("photos/p{n}.jpg"),
            content: format!("h{n}"),
            sensor: "1".into(),
            eligible: true,
            read: true,
        };
        let sensor = ListedSensor { sensor: "1".into(), start_f: 3000.0, no_focal: false };
        let images: Vec<_> = (0..3).map(image).collect();
        let v = values_of(judge_image_list(&images, std::slice::from_ref(&sensor), 0));
        assert_eq!((v["eligible_images"], v["sensors"], v["start_f_px"]), (3.0, 1.0, 3000.0));

        let mut twice = images.clone();
        twice[2].content = "h0".into();
        fails(judge_image_list(&twice, std::slice::from_ref(&sensor), 0), "twice");
        let mut unread = images.clone();
        unread[1].read = false;
        fails(judge_image_list(&unread, std::slice::from_ref(&sensor), 0), "not read");
        let mut orphan = images.clone();
        orphan[0].sensor = "2".into();
        fails(judge_image_list(&orphan, std::slice::from_ref(&sensor), 0), "not listed");
        let defaulted = ListedSensor { no_focal: true, ..sensor };
        fails(judge_image_list(&images, &[defaulted], 0), "no_focal");
    }

    #[test]
    fn model_frame_check_needs_the_runs_orientation_and_the_box_rotation() {
        let good = FrameSummary {
            orientation_matches: true,
            component_known: true,
            component: 1,
            volume_valid: true,
            rotation_error: 1e-15,
            half_extents: [1.0, 2.0, 0.5],
            automatic: true,
        };
        let v = values_of(judge_model_frame(&good));
        assert_eq!((v["size_x"], v["size_y"], v["size_z"]), (2.0, 4.0, 1.0));
        fails(
            judge_model_frame(&FrameSummary { orientation_matches: false, ..good.clone() }),
            "another orientation",
        );
        fails(judge_model_frame(&FrameSummary { component_known: false, ..good.clone() }), "no component");
        fails(judge_model_frame(&FrameSummary { volume_valid: false, ..good.clone() }), "not a valid box");
        fails(judge_model_frame(&FrameSummary { rotation_error: f64::NAN, ..good }), "rotation of its box");
    }

    #[test]
    fn depth_check_matches_items_maps_and_the_component() {
        let map = |image: u64, valid: u64| MapSummary {
            image,
            header_matches: true,
            width: 4,
            height: 2,
            mask_pixels: 8,
            valid,
            header_valid: valid,
            places: None,
        };
        // Image 5 is a fisheye photo with three virtual views: its item counts their valid places
        // of the physical grid, 2 + 0 + 3, not their view pixels.
        let view = |valid: u64, places: u64| MapSummary { places: Some(places), ..map(5, valid) };
        let good = DepthSummary {
            items: vec![
                (1, ItemState::Depth { valid: 6 }, 1),
                (2, ItemState::Empty, 1),
                (3, ItemState::Missing, 1),
                (5, ItemState::Depth { valid: 5 }, 3),
            ],
            maps: vec![map(1, 6), map(2, 0), view(4, 2), view(0, 0), view(7, 3)],
            oriented: [1, 2, 3, 4, 5].into(),
            excluded: 1,
            complete: false,
        };
        let v = values_of(judge_depth(&good));
        assert_eq!((v["maps_with_depth"], v["empty_maps"], v["missing_maps"]), (2.0, 1.0, 1.0));
        assert_eq!((v["valid_share"], v["valid_share_min"]), (17.0 / 40.0, 0.0));
        let mut short = good.clone();
        short.maps.pop();
        fails(judge_depth(&short), "does not match its map");

        fails(judge_depth(&DepthSummary { excluded: 0, ..good.clone() }), "oriented in the component");
        let mut stray = good.clone();
        stray.maps.push(map(3, 2));
        fails(judge_depth(&stray), "does not match its map");
        let mut wrong = good.clone();
        wrong.maps[0].header_valid = 5;
        fails(judge_depth(&wrong), "header");
        let mut frame = good.clone();
        frame.maps[1].header_matches = false;
        fails(judge_depth(&frame), "header");
        let mut lost = good;
        lost.maps.remove(0);
        fails(judge_depth(&lost), "does not match its map");
    }

    #[test]
    fn cloud_check_counts_points_support_and_the_volume() {
        let mut support = vec![0u64; 256];
        support[2] = 5;
        support[3] = 3;
        support[9] = 2;
        let good = CloudSummary {
            frame_matches: true,
            header_points: 10,
            points: 10,
            histogram_total: 10,
            outside: 0,
            support,
            coloured: 10,
            uncoloured: 1,
            spacing: 0.01,
            complete: true,
        };
        let v = values_of(judge_cloud(&good));
        assert_eq!((v["support_min"], v["support_median"], v["support_max"]), (2.0, 2.0, 9.0));
        assert_eq!(v["coloured_share"], 0.9);
        fails(judge_cloud(&CloudSummary { frame_matches: false, ..good.clone() }), "frame");
        fails(judge_cloud(&CloudSummary { histogram_total: 9, ..good.clone() }), "histogram");
        fails(judge_cloud(&CloudSummary { outside: 1, ..good.clone() }), "outside");
        let mut unsupported = good;
        unsupported.support[0] = 1;
        unsupported.support[2] = 4;
        fails(judge_cloud(&unsupported), "no support");
    }

    #[test]
    fn threshold_check_reads_the_edit_back_from_its_revision() {
        let good = ThresholdSummary {
            value: Some("4".into()),
            max: None,
            effective_min: 4,
            effective_max: None,
            mesh_threshold: Some(4),
        };
        let v = values_of(judge_threshold(&good));
        assert_eq!((v["threshold"], v["max"], v["mesh_threshold"]), (4.0, 0.0, 4.0));
        let bounded = ThresholdSummary { max: Some("9".into()), effective_max: Some(9), ..good.clone() };
        assert_eq!(values_of(judge_threshold(&bounded))["max"], 9.0);
        fails(judge_threshold(&ThresholdSummary { effective_min: 3, ..good.clone() }), "revision");
        fails(judge_threshold(&ThresholdSummary { max: Some("2".into()), ..good.clone() }), "not a filter");
        fails(judge_threshold(&ThresholdSummary { value: Some("0".into()), ..good }), "not a filter");
    }

    #[test]
    fn decimation_check_holds_the_budget_or_the_surface_given_back() {
        let good = DecimationSummary {
            source_matches: true,
            outcome: "decimated".into(),
            budget: 100,
            source_faces: 500,
            faces: 98,
            stored_faces: 98,
            vertices: 60,
            parts_before: 1,
            parts_after: 1,
            coloured: true,
            complete: true,
        };
        assert_eq!(values_of(judge_decimation(&good))["faces"], 98.0);
        let given_back = DecimationSummary {
            outcome: "unchanged".into(),
            source_faces: 80,
            faces: 80,
            stored_faces: 80,
            ..good.clone()
        };
        assert_eq!(values_of(judge_decimation(&given_back))["decimated"], 0.0);
        fails(
            judge_decimation(&DecimationSummary { faces: 120, stored_faces: 120, ..good.clone() }),
            "budget",
        );
        fails(judge_decimation(&DecimationSummary { stored_faces: 97, ..good.clone() }), "holds");
        fails(judge_decimation(&DecimationSummary { source_matches: false, ..good }), "run's surface");
    }

    fn side(points: &str, min: Option<u8>) -> parallaxcraft_formats::side::PointSideFile {
        let text = serde_json::json!({
            "format": parallaxcraft_formats::side::SIDE_FORMAT, "version": 1, "file": "points.ply",
            "points": points, "precision": "f64", "encoding": "ply_binary", "columns": ["x", "y", "z", "confidence"],
            "frame": "model", "frame_status": "scale_not_known", "unit": "model units", "crs": null,
            "component": 1, "cloud": "00", "source": "dense_cloud",
            "transform": {"scale": 1.0, "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "shift": [0.0, 0.0, 0.0]},
            "shift": [0.0, 0.0, 0.0], "confidence_min": min,
        });
        serde_json::from_value(text).unwrap()
    }

    #[test]
    fn point_export_check_needs_the_saved_filter_and_a_readable_file() {
        let good = PointExportSummary {
            side: Ok(side("40", Some(4))),
            file: Ok(1000),
            cloud_points: 100,
            saved_min: 4,
            saved_max: None,
        };
        let v = values_of(judge_point_export(&good));
        assert_eq!((v["points"], v["kept_share"], v["columns"]), (40.0, 0.4, 4.0));
        fails(judge_point_export(&PointExportSummary { saved_min: 3, ..good.clone() }), "filter");
        fails(
            judge_point_export(&PointExportSummary { side: Ok(side("400", Some(4))), ..good.clone() }),
            "cloud of",
        );
        fails(
            judge_point_export(&PointExportSummary {
                file: Err("point 3 has confidence 2".into()),
                ..good.clone()
            }),
            "confidence 2",
        );
        fails(judge_point_export(&PointExportSummary { side: Err("missing".into()), ..good }), "side file");
    }

    #[test]
    fn camera_export_check_counts_posed_images_and_the_colmap_model() {
        let json = serde_json::json!({
            "format": parallaxcraft_formats::camera::CAMERA_FORMAT, "frame": {"name": "model"},
            "sensors": [{}], "images": [{"pose": []}, {"pose": []}, {"reason": "not oriented"}],
        });
        let good = CameraExportSummary { json: Ok(json.clone()), colmap: Some(Ok((2, 50))), oriented: 2 };
        let v = values_of(judge_camera_export(&good));
        assert_eq!((v["images"], v["posed_images"], v["colmap_points"]), (3.0, 2.0, 50.0));
        fails(judge_camera_export(&CameraExportSummary { oriented: 3, ..good.clone() }), "oriented");
        fails(
            judge_camera_export(&CameraExportSummary { colmap: Some(Ok((1, 50))), ..good.clone() }),
            "COLMAP",
        );
        let mut bare = json;
        bare["images"][2] = serde_json::json!({});
        fails(judge_camera_export(&CameraExportSummary { json: Ok(bare), ..good }), "neither");
    }

    #[test]
    fn raster_export_check_compares_the_grid_and_counts() {
        let side = serde_json::json!({
            "schema": "parallaxcraft.raster-grid", "frame": {"status": "scale_not_known"},
            "width": 20, "height": 10, "counts": {"valid": 150, "observed": 120, "filled": 30},
        });
        let good = RasterExportSummary {
            side: Ok(side.clone()),
            image: Some((20, 10, 8, 6)),
            mask: Some((20, 10, 8, 0)),
            grid: (20, 10),
            observed: 120,
            filled: 30,
        };
        let v = values_of(judge_raster_export(&good));
        assert_eq!((v["observed_share"], v["filled_share"]), (0.6, 0.15));
        fails(judge_raster_export(&RasterExportSummary { mask: None, ..good.clone() }), "grid");
        fails(judge_raster_export(&RasterExportSummary { observed: 119, ..good.clone() }), "counts");
        fails(judge_raster_export(&RasterExportSummary { image: Some((10, 20, 8, 6)), ..good }), "grid");
    }

    #[test]
    fn surface_export_check_reads_the_ply_header_and_side_counts() {
        let ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 12\nproperty double x\nelement face 20\nproperty list uchar uint vertex_indices\nend_header\n";
        assert_eq!(ply_counts(ply), Ok((12, 20)));
        assert!(ply_counts(b"solid x\n").is_err());
        let side = serde_json::json!({"schema": "parallaxcraft.surface-export", "vertices": 12, "faces": 20});
        let good = SurfaceExportSummary { side: Ok(side), ply: Some(ply_counts(ply)), surface: (12, 20) };
        assert_eq!(values_of(judge_surface_export(&good))["faces"], 20.0);
        fails(
            judge_surface_export(&SurfaceExportSummary { surface: (12, 21), ..good.clone() }),
            "side file states",
        );
        fails(judge_surface_export(&SurfaceExportSummary { ply: Some(Ok((12, 19))), ..good }), "PLY header");
    }
}
