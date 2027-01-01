//! Same-input stage benchmarks on `phone-28` (bead pxc-ybtu; D39): each of our stages run on the
//! reference run's own input to that stage, its result measured against the reference's output
//! of the same stage. A stage's own quality is then apart from the quality of its input: our C6 on
//! the reference's depth maps, not on ours.
//!
//! The reference project is read by `craft-psx` from its local copy (never committed; the
//! fixture keeps the small part). Its products become stage snapshots in our product forms:
//!
//! - **Orientation (C3).** The aligned cameras' poses (camera to the internal frame), the
//!   adjusted calibration as the 13 terms of our frame model (the same equations and pixel origin,
//!   as the C5 case of the engine tests uses), the tie points and their observers. The reference's
//!   region is saved as the work volume by numbers and C4 runs again on it, so every later stage
//!   has the reference's box (checked: the reference mesh, cut at its region, lies inside
//!   the box).
//! - **Depth maps (C5 → C6, C8).** Our C5 runs on that orientation (its row); the reference's maps
//!   then replace ours level by level in our product: each pixel of our undistorted view is taken
//!   to its place in the reference's grid, where the reference's z (camera-frame z, so the same
//!   value in both grids) is read bilinearly on one surface. The reference's grid is the pinhole
//!   of the adjusted calibration (no lens terms; the same grid as our view, so the place is the
//!   pixel itself at level 0), found by measurement: read through the lens terms instead, its
//!   depths agreed with our C5's at 0.08 % (median), its maps with each other at a mean support of
//!   3.2, and its valid share came out 19.2 %; as the pinhole, 0.03 %, 3.5, and 19.7 % (the
//!   reference's own figure). Normals from
//!   the depth's own gradient; the confidence by our definition (the image and the planned
//!   neighbours whose reference depth agrees within 0.5 %, at least 2: the reference stores none
//!   per sample, and its vote kept each);
//!   footprints by our one definition. C8 runs at our default threshold and at 2. C6 and C8 also
//!   run on our own maps of that orientation (the control rows).
//! - **Surface (C8 → C9, C10, C13).** The reference mesh in the internal frame, the faces with a
//!   vertex outside the work volume left out (counted). For C9 it replaces the mesh of our C8
//!   product on the reference's depth maps (that product's cameras and candidates kept, the
//!   reference's vertex colours); for C10 it is a surface snapshot, and C10 runs on the
//!   reference's plane (a second box with the axes of the reference's world frame, so the model
//!   frame's x and y are the world's) at the reference's pixel size.
//! - **Dense cloud (C6 → C11).** The leaf points of the octree, their confidence as the support.
//! - **Exports (C11 to C13).** The export steps on those snapshots, into folders of the work
//!   folder: time, files, bytes, and the element counts of a PLY.
//!
//! Measured against, never fitted to (D39): the reference is a comparison, never ground truth.

#[cfg(test)]
mod checker_truth;
mod confirm;
pub mod decimation;
pub mod measure;
pub mod mixes;
mod orient;
mod tie_ruler;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use craft_psx::{Limits, Source};
use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_artifact::NameRule;
use parallaxcraft_artifact::container::ReadBudget;
use parallaxcraft_artifact::depth::{DepthLevel, DepthMap, MapOutcome, encode_normal};
use parallaxcraft_artifact::product::{ProductContent, RoleHash};
use parallaxcraft_engine::frame::BoxNumbers;
use parallaxcraft_engine::harness::{StageHarness, publish_product_snapshot};
use parallaxcraft_jobs::{JobState, StageOutcome};
use parallaxcraft_pipeline::info::{FRONT_FACING, TOP_SURFACE, TOPMOST};
use parallaxcraft_pipeline::stage::{Names, put_json};
use parallaxcraft_pipeline::stages::c01_ingest::{Inventory, read_inventory};
use parallaxcraft_pipeline::stages::c04_model_frame::{OrientedComponent, SensorCalibration, put_component};
use parallaxcraft_pipeline::stages::c05_depth::{ItemManifest, ItemOutcome, read_product};
use parallaxcraft_pipeline::stages::{c06_dense_cloud, c08_mesh, c09_decimate, c10_orthomosaic};
use parallaxcraft_store::{ArtifactStore, TempScope};
use parallaxcraft_types::sensor::FrameTerms;
use parallaxcraft_types::{ContentHash, ContentRef, LocalId, Pose, SolutionStatus};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use measure::Spread;

/// The version of the result file.
pub const FORMAT: u32 = 1;

/// The reference project's dense-cloud cell (its build resolution), in its internal units: the
/// unit of the C5, C6 and C8 distances. Read from the project, never a constant: each run of the
/// reference has units of its own (two runs on `phone-28` differ by 8.3 % in every length, so
/// the cell of one is wrong in the other, pxc-9i0e). Its orthomosaic pixel is the cell over the
/// downscale of its depth maps, 2 (they are at 1/2).
fn reference_cell(chunk: &craft_psx::Chunk, ortho: &craft_psx::ortho::Orthomosaic) -> f64 {
    2.0 * ortho.pixel_size()[0] / chunk.transform.map_or(1.0, |t| t.scale)
}

/// What to run.
#[derive(Debug, Clone)]
pub struct Options {
    /// The reference project's `.files` folder.
    pub reference: PathBuf,
    /// The photos of the set (`phone-28`, or another set with a reference project).
    pub photos: PathBuf,
    /// A scratch folder for the project (deleted by the caller).
    pub work: PathBuf,
    /// Our C5 size (the reference's maps are at 1/2).
    pub size: String,
    /// The reference run's exports (`<name>.cams.xml`, `<name>.summary.json`) the reader is
    /// checked against.
    pub exports: Option<(PathBuf, String)>,
    /// `c10`: only the C10 rows (they need no C5 to C9); `c10ours`: those and C10 on our own
    /// surface (our C5 and C8 on the reference's cameras); `c10own`: only the rows on our surface in
    /// our own frame (`c10owntop`: only that with the topmost rule); `c10top`: only the row the
    /// scoreboard judges C10 by, `c10 topmost` (`cargo xtask measure c10`, pxc-7o3a); `c05`: only the C5 rows (the one-ruler
    /// row of bead pxc-8jlz with them); `ruler`: those, then C6 on our C5 maps with its own
    /// one-ruler row (bead pxc-qv33), then the C8 and C10 rows of the scoreboard (`judge_rows`,
    /// bead pxc-9i0e); `c06`: stop after the C6 rows; `c03`: only the C3 rows
    /// ([`orient`], bead pxc-2dhy); `prepare`: stop once the C5 rows and the reference's maps
    /// are in the project (the kept input of [`replay`]); `c05keep`: stop once our C5 is in the
    /// project, with no rows but its run's (the kept input of [`c05_judge`]).
    pub only: Option<String>,
    /// Stop after the C8 rows (a run that keeps its project for [`c08_replay`]).
    pub through_c08: bool,
    /// C6 variants run on the CPU after the C6 row, each a row `c06 <name>`: (name, step
    /// parameters).
    pub c06_trials: Vec<(String, Vec<(String, String)>)>,
    /// More step parameters of our C5 (`size` is [`Options::size`]).
    pub c05_params: Vec<(String, String)>,
}

/// One same-input row.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Row {
    /// `c05` … `c13s`.
    pub stage: String,
    /// The reference's product the stage starts from.
    pub input: String,
    /// The wall time of our stage alone, seconds (none when it did not run).
    pub seconds: Option<f64>,
    /// Our values and the reference's, by measure.
    pub ours: BTreeMap<String, f64>,
    pub reference: BTreeMap<String, f64>,
    /// How the stage ended when it gave no product, and notes.
    pub notes: Vec<String>,
    /// The resolved settings of the run that made the row (pxc-kq0w), as `<stage>/<name>` and
    /// `run/<name>` ([`run_settings`]); empty for a row judged with no run of its own.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, String>,
}

/// The resolved settings of the stage `stage` in the job `state` ran, as its report gives them,
/// as `<stage>/<name>`, and the run's own (GPU, device, budgets) as `run/<name>` (pxc-kq0w: a
/// measure record holds them, so a comparison sees any difference but the one under test).
pub fn run_settings(h: &StageHarness, state: &JobState, stage: &str) -> BTreeMap<String, String> {
    let report = h.engine().report(state.job);
    let mut out: BTreeMap<String, String> =
        report.run_settings.into_iter().map(|(k, v)| (format!("run/{k}"), v)).collect();
    for s in report.stages.into_iter().filter(|s| s.stage == stage) {
        out.extend(s.settings.into_iter().map(|(k, v)| (format!("{stage}/{k}"), v)));
    }
    out
}

/// The speed record of the stage `stage` in the job `state` ran (plans/speed.md §S7), as
/// `speed.<measure>` in seconds, bytes and shares: the stage's time, the device's share of it
/// (pxc-tdv3) and the largest runner peak, beside the quality rows of the same run. Times of
/// this process only: a run resumed from a stopped one counts its last part.
pub fn run_speed(h: &StageHarness, state: &JobState, stage: &str) -> BTreeMap<String, f64> {
    let report = h.engine().report(state.job);
    let Some(s) = report.stages.into_iter().filter(|s| s.stage == stage).find_map(|s| s.speed) else {
        return BTreeMap::new();
    };
    let secs = |ms: u64| ms as f64 / 1000.0;
    let mut out = BTreeMap::from([
        ("speed.wall_s".to_string(), secs(s.wall_ms)),
        ("speed.own_s".into(), secs(s.own_ms())),
        ("speed.task_wall_s".into(), secs(s.task_wall_ms)),
        ("speed.read_bytes".into(), s.read_bytes as f64),
        ("speed.written_bytes".into(), s.written_bytes as f64),
        ("speed.attempts".into(), s.attempts as f64),
        ("speed.hits".into(), s.hits as f64),
    ]);
    let optional = [
        ("speed.cpu_s", s.cpu_ms.map(secs)),
        ("speed.gpu_s", s.gpu_ms.map(secs)),
        ("speed.gpu_pass_s", s.gpu_pass_ms.map(secs)),
        ("speed.gpu_busy_share", s.gpu_busy_share()),
        ("speed.peak_memory_bytes", s.peak_memory_bytes.map(|b| b as f64)),
        ("speed.startup_s", s.startup_ms.map(secs)),
    ];
    out.extend(optional.into_iter().filter_map(|(k, v)| Some((k.to_string(), v?))));
    out
}

/// The result file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Report {
    pub format: u32,
    /// The reader's checks: counts read, and what they are checked against.
    pub reader: BTreeMap<String, f64>,
    pub rows: Vec<Row>,
    /// Slots and GPU setting of the stage runs.
    pub execution: String,
    /// The stage snapshots in the project, by name (`depth`: our C5 product with the reference's
    /// maps), for [`c08_replay`] on a kept project.
    #[serde(default)]
    pub snapshots: BTreeMap<String, String>,
}

struct Dir(PathBuf);

impl Source for Dir {
    fn read(&self, path: &str, _max: u64) -> std::io::Result<Vec<u8>> {
        std::fs::read(self.0.join(path))
    }
}

fn published(state: &JobState, step: &str) -> Result<ContentHash, String> {
    match state.stage(step).map(|s| &s.end) {
        Some(Some(
            StageOutcome::Ok { published: Some(p) } | StageOutcome::Partial { published: Some(p), .. },
        )) => Ok(*p),
        other => {
            // Why: the job's pause, and the stage's tasks that did not commit.
            let open: Vec<String> = state
                .tasks
                .values()
                .filter(|t| t.stage == step && !t.superseded && t.commit.is_none())
                .take(4)
                .map(|t| format!("{} skip {:?} terminal {:?}", t.spec.id, t.skip, t.terminal))
                .collect();
            Err(format!("{step}: {other:?}; pause {:?}; open tasks {open:?}", state.pause))
        }
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// The reference project, read once.
struct Reference {
    chunk: craft_psx::Chunk,
    ties: craft_psx::tie::TiePoints,
    /// Depth maps by (camera id, level).
    maps: BTreeMap<(u32, u32), craft_psx::depth::DepthMap>,
    model: craft_psx::model::Model,
    ortho: craft_psx::ortho::Orthomosaic,
    cloud: craft_psx::cloud::Points,
    /// [`reference_cell`].
    cell: f64,
    dir: Dir,
}

/// Reads the reference project; its depth maps only with `with_maps` (a replay of C6 or C8 on a
/// kept project measures against the mesh and the cloud alone), its dense cloud only with
/// `with_cloud` (C5 alone needs none: on a set of hundreds of photos the cloud is tens of millions
/// of points).
fn load(folder: &Path, report: &mut Report, with_maps: bool, with_cloud: bool) -> Result<Reference, String> {
    let dir = Dir(folder.to_path_buf());
    let l = Limits::LARGE;
    let started = Instant::now();
    let (chunk, frame) = craft_psx::chunk::first_frame(&dir, &l).map_err(err)?;
    let ties = craft_psx::tie::read(&dir, &frame, &l).map_err(err)?.ok_or("no tie points")?;
    let mut maps = BTreeMap::new();
    if with_maps {
        let index = craft_psx::depth::index(&dir, &frame, &l).map_err(err)?.ok_or("no depth maps")?;
        for b in 0..index.blocks.len() {
            for m in craft_psx::depth::read_block(&dir, &index, b, &|_, _| true, &l).map_err(err)? {
                maps.insert((m.camera, m.level), m);
            }
        }
    }
    let model = craft_psx::model::read(&dir, &frame, &l).map_err(err)?.ok_or("no surface")?;
    let ortho = craft_psx::ortho::index(&dir, &frame, &l).map_err(err)?.ok_or("no orthomosaic")?;
    let (cloud, declared) = if with_cloud {
        let cloud_index = craft_psx::cloud::index(&dir, &frame, &l).map_err(err)?.ok_or("no dense cloud")?;
        let tile = cloud_index.tiles.first().ok_or("a dense cloud with no tile")?;
        (craft_psx::cloud::read_points(&dir, tile, &l).map_err(err)?, tile.total)
    } else {
        (craft_psx::cloud::Points::default(), 0)
    };
    let cell = reference_cell(&chunk, &ortho);
    let r = &mut report.reader;
    r.insert("cell".into(), cell);
    r.insert("cameras_posed".into(), chunk.cameras.iter().filter(|c| c.transform.is_some()).count() as f64);
    r.insert("tie_points".into(), ties.points.values().map(Vec::len).sum::<usize>() as f64);
    r.insert("depth_maps_level0".into(), maps.keys().filter(|(_, l)| *l == 0).count() as f64);
    r.insert("surface_faces".into(), model.mesh.faces.len() as f64);
    r.insert("surface_vertices".into(), model.mesh.positions.len() as f64);
    if with_cloud {
        r.insert("dense_points".into(), cloud.positions.len() as f64);
        r.insert("dense_points_declared".into(), declared as f64);
    }
    r.insert("ortho_width".into(), f64::from(ortho.width));
    r.insert("ortho_height".into(), f64::from(ortho.height));
    r.insert("read_seconds".into(), started.elapsed().as_secs_f64());
    Ok(Reference { chunk, ties, maps, model, ortho, cloud, cell, dir })
}

/// The reader against the reference run's own exports: the cameras export (each pose and the
/// calibration, the largest difference) and the summary's counts.
fn check_reader(r: &Reference, folder: &Path, name: &str, report: &mut Report) -> Result<(), String> {
    let cams = std::fs::read(folder.join(format!("{name}.cams.xml"))).map_err(err)?;
    let export = craft_psx::parse_chunk(&cams).map_err(err)?;
    let (mut compared, mut pose_diff) = (0u32, 0f64);
    for c in &export.cameras {
        let Some(t) = &c.transform else { continue };
        let ours = r.chunk.cameras.iter().find(|o| o.label == c.label).and_then(|o| o.transform.as_ref());
        let Some(o) = ours else { return Err(format!("camera {} posed in the export only", c.label)) };
        pose_diff = t.iter().zip(o).map(|(a, b)| (a - b).abs()).fold(pose_diff, f64::max);
        compared += 1;
    }
    let mut f_diff = 0f64;
    for s in &export.sensors {
        let (Some(a), Some(b)) =
            (s.calibration.as_ref(), r.chunk.sensor(s.id).and_then(|o| o.calibration.as_ref()))
        else {
            continue;
        };
        for n in ["f", "cx", "cy", "k1", "k2", "k3", "p1", "p2", "b1", "b2"] {
            f_diff = f_diff.max((a.term(n) - b.term(n)).abs());
        }
    }
    let rr = &mut report.reader;
    rr.insert("export_cameras_compared".into(), f64::from(compared));
    rr.insert("export_pose_max_abs_diff".into(), pose_diff);
    rr.insert("export_calibration_max_abs_diff".into(), f_diff);
    let summary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join(format!("{name}.summary.json"))).map_err(err)?)
            .map_err(err)?;
    let num = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
    rr.insert("summary_tie_points".into(), num(&summary["tie_points"]));
    rr.insert("summary_dense_points".into(), num(&summary["dense_points"]));
    rr.insert("summary_faces".into(), num(&summary["models"][0]["faces"]));
    rr.insert("summary_vertices".into(), num(&summary["models"][0]["vertices"]));
    rr.insert("summary_ortho_width".into(), num(&summary["orthomosaic"]["width"]));
    rr.insert("summary_ortho_height".into(), num(&summary["orthomosaic"]["height"]));
    rr.insert("summary_ortho_pixel".into(), num(&summary["orthomosaic"]["resolution"]));
    rr.insert("ortho_pixel".into(), r.ortho.pixel_size()[0]);
    Ok(())
}

/// The camera frame to internal frame rotation and the centre of a 4 × 4 camera transform.
/// The stored rotation is orthonormal to its printed digits: it is read as it is, by the
/// quaternion of Shepperd's method, never by `Rotation3::from_matrix`, whose iteration from the
/// identity ends at another rotation for one near 180° away (seen on a tiny chunk, tier2r tests).
pub(crate) fn pose_of(t: &[f64; 16]) -> Pose {
    let to_internal = Matrix3::new(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(to_internal.transpose()));
    let rotation = UnitQuaternion::new_normalize(*q.quaternion());
    Pose::from_centre(rotation, &Vector3::new(t[3], t[7], t[11]))
}

/// The frame-camera terms of a reference calibration.
fn frame_terms(c: &craft_psx::Calibration) -> FrameTerms {
    let t = |n: &str| c.term(n);
    FrameTerms {
        f: t("f"),
        cx: t("cx"),
        cy: t("cy"),
        k1: t("k1"),
        k2: t("k2"),
        k3: t("k3"),
        k4: t("k4"),
        p1: t("p1"),
        p2: t("p2"),
        b1: t("b1"),
        b2: t("b2"),
        ..FrameTerms::default()
    }
}

/// The C3 snapshot: the aligned cameras of the inventory, matched by label.
fn component(
    r: &Reference,
    inventory: &Inventory,
) -> Result<(OrientedComponent, BTreeMap<u32, u32>), String> {
    let mut c = OrientedComponent {
        points: vec![],
        poses: vec![],
        reference: 0,
        images: vec![],
        calibrations: vec![],
        observers: vec![],
        principal: vec![],
        focal: vec![],
    };
    // Camera id -> pose index.
    let mut pose_of_camera = BTreeMap::new();
    for cam in r.chunk.cameras.iter().filter(|c| c.enabled) {
        let Some(t) = &cam.transform else { continue };
        let record = inventory
            .images
            .iter()
            .find(|i| {
                Path::new(&i.source.path).file_stem().and_then(|s| s.to_str()) == Some(cam.label.as_str())
            })
            .ok_or_else(|| format!("no photo for camera {}", cam.label))?;
        let cal = r
            .chunk
            .sensor(cam.sensor_id)
            .and_then(|s| s.calibration.as_ref())
            .ok_or_else(|| format!("no calibration for camera {}", cam.label))?;
        if !c.calibrations.iter().any(|s: &SensorCalibration| s.sensor == record.sensor) {
            c.calibrations.push(SensorCalibration {
                sensor: record.sensor,
                model: Default::default(),
                terms: frame_terms(cal),
            });
        }
        pose_of_camera.insert(cam.id, c.poses.len() as u32);
        c.poses.push(pose_of(t));
        c.images.push(record.id);
    }
    let mut observers: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (camera, projections) in &r.ties.projections {
        let Some(k) = pose_of_camera.get(camera) else { continue };
        for t in projections.iter().filter_map(|p| p.track) {
            observers.entry(t).or_default().push(*k);
        }
    }
    for p in r.ties.points.values().flatten() {
        c.points.push(p.position);
        c.observers.push(observers.get(&p.track).cloned().unwrap_or_default());
    }
    Ok((c, pose_of_camera))
}

fn orientation_snapshot(h: &StageHarness, c: &OrientedComponent) -> Result<ContentHash, String> {
    let store = h.engine().project().store();
    let scope = TempScope::new("bench", "same-input").map_err(err)?;
    let mut content = ProductContent {
        product: "orientation".into(),
        product_version: 1,
        payloads: vec![RoleHash {
            role: "component:1".into(),
            hash: put_component(store, &scope, c).map_err(err)?,
        }],
        inputs: vec![],
        frame: None,
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: Default::default(),
        items: Default::default(),
        limits: vec![],
    };
    content.normalise();
    h.put(&content.encode().map_err(err)?.1, NameRule::Container).map_err(err)
}

/// A box of the internal frame (`x = centre + axes · local`, `|local_i| ≤ half_i`) as box numbers
/// in the world frame of our C4 state `frame`.
fn box_numbers(
    store: &dyn ArtifactStore,
    frame: ContentHash,
    centre: [f64; 3],
    axes: Matrix3<f64>,
    half: [f64; 3],
) -> Result<BoxNumbers, String> {
    let state = parallaxcraft_pipeline::stages::c04_model_frame::read_state(store, &frame).map_err(err)?;
    let world = state.frame.apply_to(&parallaxcraft_types::Similarity::identity()).map_err(err)?;
    // As in [`pose_of`]: never `Rotation3::from_matrix`, which misses rotations near 180°.
    let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(
        world.rotation().to_rotation_matrix().into_inner() * axes,
    ));
    let q = UnitQuaternion::new_normalize(*q.quaternion());
    let c = world.scale() * (world.rotation() * Vector3::from(centre)) + world.translation();
    Ok(BoxNumbers {
        centre: [c.x, c.y, c.z],
        extents: half.map(|l| 2.0 * l * world.scale()),
        rotation: [q.w, q.i, q.j, q.k],
    })
}

/// A box of the internal frame: centre, axes (columns), half extents.
type InternalBox = ([f64; 3], Matrix3<f64>, [f64; 3]);

/// The reference region: centre, axes and half extents in the internal frame (which is ours).
fn region(r: &Reference) -> Result<InternalBox, String> {
    r.chunk.region.as_ref().map(region_box).ok_or_else(|| "no region".into())
}

/// A stored region as a box: the rows of its rotation are the box's axes (its summary export
/// holds the transposed matrix, the axes as columns).
fn region_box(g: &craft_psx::chunk::Region) -> InternalBox {
    (g.center, Matrix3::from_row_slice(&g.rotation).transpose(), g.size.map(|l| l / 2.0))
}

/// The box around the region and the whole reference mesh (its orthomosaic covers the whole
/// mesh) with the axes of the reference's world frame (the orthomosaic plane is the world's x and
/// y): the axes in the internal frame are the rows of the chunk rotation.
fn world_aligned(r: &Reference) -> Result<InternalBox, String> {
    let (centre, axes, half) = region(r)?;
    let rc = r.chunk.transform.map_or_else(Matrix3::identity, |t| Matrix3::from_row_slice(&t.rotation));
    let (c, wide) = (rc * Vector3::from(centre), (rc * axes).abs() * Vector3::from(half));
    let (mut lo, mut hi) = (c - wide, c + wide);
    for p in &r.model.mesh.positions {
        let u = rc * Vector3::from(p.map(f64::from));
        lo = lo.inf(&u);
        hi = hi.sup(&u);
    }
    let mid = rc.transpose() * ((lo + hi) / 2.0);
    let half = (hi - lo) / 2.0;
    Ok(([mid.x, mid.y, mid.z], rc.transpose(), [half.x, half.y, half.z]))
}

/// The angle in degrees between the reference's world Z and the photos' up: the mean of the down
/// directions they stored (C1's gravity, the up of our C4), each turned into the reference's
/// internal frame by its camera's pose. None when no posed photo stored one. The C10 rows draw on
/// the reference's world plane: past [`LEVEL_LIMIT_DEG`] the reference's orthomosaic is no top
/// view (pxc-yeyx: its recorded runs of phone-28 and phone-42-checker are 106.6 and 16.8 degrees
/// off; use their levelled copies).
fn reference_tilt(
    h: &StageHarness,
    r: &Reference,
    list: ContentHash,
    image_camera: &BTreeMap<u64, u32>,
) -> Result<Option<f64>, String> {
    let inventory = read_inventory(h.engine().project().store(), &list).map_err(err)?;
    let mut down = Vector3::zeros();
    for image in &inventory.images {
        let Some(g) = image.content.metadata.gravity else { continue };
        let camera = image_camera.get(&image.id.0).and_then(|id| r.chunk.camera(*id));
        let Some(t) = camera.and_then(|c| c.transform) else { continue };
        let rotation = Matrix3::new(t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]);
        down += (rotation * Vector3::from(g.down)).normalize();
    }
    let Some(up) = (-down).try_normalize(1e-9) else { return Ok(None) };
    let rc = r.chunk.transform.map_or_else(Matrix3::identity, |t| Matrix3::from_row_slice(&t.rotation));
    let world_z = rc.row(2).transpose().normalize();
    Ok(Some(world_z.dot(&up).clamp(-1.0, 1.0).acos().to_degrees()))
}

/// The largest angle between the reference's world Z and gravity at which its orthomosaic counts
/// as a top view: the photos' gravity directions spread about 0.9 degrees (median) on phone-28
/// and phone-42-checker.
const LEVEL_LIMIT_DEG: f64 = 1.0;

/// Saves a box of the internal frame as the work volume and runs C4 again (saving never changes
/// the model frame: the next C4 step does); the new C4 state.
fn set_box(
    h: &mut StageHarness,
    orientation: ContentHash,
    current: ContentHash,
    (centre, axes, half): InternalBox,
    op: &str,
    report: &mut Report,
) -> Result<ContentHash, String> {
    let numbers = box_numbers(h.engine().project().store(), current, centre, axes, half)?;
    h.engine_mut().save_work_volume(1, numbers, None, op).map_err(err)?;
    let frame = published(&h.run("c04", &[("c03", orientation)]).map_err(err)?, "c04")?;
    // The check: the work volume C5 to C13 read is this box.
    let v = work_volume(h, frame)?;
    let diff = (0..3).map(|a| ((v.max[a] - v.min[a]) / 2.0 - half[a]).abs()).fold(0.0, f64::max);
    report.reader.insert(format!("{op}_half_extent_max_diff"), diff);
    Ok(frame)
}

fn timed(f: impl FnOnce() -> Result<JobState, String>) -> Result<(JobState, f64), String> {
    let t = Instant::now();
    let s = f()?;
    Ok((s, t.elapsed().as_secs_f64()))
}

/// Runs every same-input row.
pub fn run(o: &Options) -> Result<Report, String> {
    let mut report = Report { format: FORMAT, ..Report::default() };
    // The C10 rows alone read no depth map of the reference.
    let c10_only = matches!(o.only.as_deref(), Some("c10" | "c10top" | "c10ours" | "c10own" | "c10owntop"));
    // A `c05keep` run measures nothing: it reads the reference's orientation, region and mesh.
    let keep = o.only.as_deref() == Some("c05keep");
    let r = load(&o.reference, &mut report, !c10_only && !keep, !keep)?;
    if let Some((folder, name)) = &o.exports {
        check_reader(&r, folder, name, &mut report)?;
    }
    let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    // A `c05keep`, `prepare` or `c10top` run stopped half way (a GPU job ends at 15 minutes)
    // goes on in its project: the tasks it committed are found again, not run.
    let resume = matches!(o.only.as_deref(), Some("c05keep" | "prepare" | "c10top"))
        && o.work.join("harness.pxc").exists();
    let mut h = if resume {
        StageHarness::open(&o.work, slots).map_err(err)?
    } else {
        StageHarness::with_slots(&o.work, slots).map_err(err)?
    };
    // `PXC_SAME_INPUT_GPU=off`: the CPU path, as a CPU job with no GPU time limit (C10 makes the
    // same raster on either path, bit for bit).
    let gpu = match std::env::var("PXC_SAME_INPUT_GPU").as_deref() {
        Ok("off") => parallaxcraft_gpu::GpuSetting::Off,
        _ => parallaxcraft_gpu::GpuSetting::Auto,
    };
    report.execution = format!("stage harness, {slots} slots, gpu {gpu:?}");
    h.engine_mut().set_gpu_in_threads(Some(gpu));
    watch_progress(&mut h, &format!("same input {}", o.only.as_deref().unwrap_or("all")));
    if !resume {
        h.add_source(&o.photos).map_err(err)?;
    }
    let list = published(&h.run("c01", &[]).map_err(err)?, "c01")?;
    let inventory = read_inventory(h.engine().project().store(), &list).map_err(err)?;
    if o.only.is_none() || o.only.as_deref() == Some("c03") {
        orient::c03_rows(&mut h, &r, list, &inventory, &mut report)?;
        if o.only.is_some() {
            // The repository of the photos (`<repo>/fixtures/phone-28/photos`): its synthetic
            // sets with camera truth.
            if let Some(repo) = o.photos.ancestors().nth(3) {
                orient::truth_rows(repo, &o.work.join("truth"), &["full", "1/2", "1/4"], &mut report)?;
            }
            return Ok(report);
        }
    }
    let (component, cameras) = component(&r, &inventory)?;
    let orientation = orientation_snapshot(&h, &component)?;
    publish_product_snapshot(h.engine_mut(), "orientation", orientation, "same-input-orientation")
        .map_err(err)?;
    let automatic = published(&h.run("c04", &[("c03", orientation)]).map_err(err)?, "c04")?;
    let frame = set_box(&mut h, orientation, automatic, region(&r)?, "region", &mut report)?;
    // The reference cuts its mesh at its region: a box that leaves part of it out is another box.
    let volume = work_volume(&h, frame)?;
    let grown = 2.0 * r.cell;
    let wide = parallaxcraft_artifact::depth::VolumeBox {
        min: volume.min.map(|v| v - grown),
        max: volume.max.map(|v| v + grown),
        ..volume
    };
    let outside = r.model.mesh.positions.iter().filter(|p| !inside(&wide, p.map(f64::from))).count() as f64
        / r.model.mesh.positions.len().max(1) as f64;
    report.reader.insert("region_mesh_outside_share".into(), outside);
    if outside > 0.001 {
        return Err(format!("{:.2} % of the reference mesh lies outside its region's box", outside * 100.0));
    }
    let image_camera: BTreeMap<u64, u32> =
        cameras.iter().map(|(cam, k)| (component.images[*k as usize].0, *cam)).collect();
    if c10_only {
        let ours = if matches!(o.only.as_deref(), Some("c10ours" | "c10own" | "c10owntop")) {
            let pins = [("c01", list), ("c03", orientation), ("c04", frame)];
            let state = h.run_with_params("c05", &pins, &[("size", &o.size)]).map_err(err)?;
            let depth = published(&state, "c05")?;
            let surface = published(&h.run("c08", &[("c05", depth)]).map_err(err)?, "c08")?;
            Some((surface, automatic))
        } else {
            None
        };
        let rows_of = match o.only.as_deref() {
            Some("c10own") => Some("own frame"),
            Some("c10owntop") => Some("own frame topmost"),
            Some("c10top") => Some("c10 topmost"),
            _ => None,
        };
        c10_rows(&mut h, &r, list, orientation, frame, &image_camera, ours, rows_of, &mut report)?;
        return Ok(report);
    }

    // C5 from the reference's orientation; `PXC_C5_VARIANT` names the step's variant (the C5
    // judge's trials of variant a_b), else the default.
    let variant = std::env::var("PXC_C5_VARIANT").ok();
    let mut params: Vec<(&str, &str)> = vec![("size", &o.size)];
    params.extend(variant.as_deref().map(|v| ("variant", v)));
    params.extend(o.c05_params.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    let (state, secs) = timed(|| {
        h.run_with_params("c05", &[("c01", list), ("c03", orientation), ("c04", frame)], &params).map_err(err)
    })?;
    let ours = published(&state, "c05")?;
    report.snapshots.insert("ours".into(), ours.to_string());
    let stats = state
        .stage("c05")
        .map(|s| parallaxcraft_engine::gpu::stage_stats(&state, &state.active_tasks(s).collect::<Vec<_>>()))
        .unwrap_or_default();
    if o.only.as_deref() == Some("c05keep") {
        // The rows are made apart, by [`c05_judge`] on the kept project, on the CPU.
        report.snapshots.insert("frame".into(), frame.to_string());
        report.snapshots.insert("list".into(), list.to_string());
        let mut row =
            Row { stage: "c05 run".into(), input: "reference orientation".into(), ..Row::default() };
        row.seconds = Some(secs);
        row.ours = stats.iter().map(|(k, v)| (k.clone(), *v as f64)).collect();
        row.ours.extend(run_speed(&h, &state, "c05"));
        row.settings = run_settings(&h, &state, "c05");
        report.rows.push(row);
        return Ok(report);
    }
    let mut row = c05_row(&h, &r, ours, &image_camera, secs)?;
    row.ours.extend(run_speed(&h, &state, "c05"));
    row.settings = run_settings(&h, &state, "c05");
    report.rows.push(row);
    report.rows.push(c05_ruler(&h, &r, ours, &image_camera, frame, &stats)?);
    if o.only.as_deref() == Some("c05") {
        return Ok(report);
    }
    if o.only.as_deref() == Some("ruler") {
        let (state, secs) = timed(|| h.run("c06", &[("c05", ours)]).map_err(err))?;
        let cloud = published(&state, "c06")?;
        report.rows.push(c06_ruler(&h, &r, cloud, frame, None, secs)?);
        // A failure here keeps the rows of C5 and C6.
        let stages = [("c01", list), ("c03", orientation), ("c04", frame), ("c05", ours)];
        if let Err(e) = judge_rows(&mut h, &r, stages.map(|s| s.1), &image_camera, &mut report) {
            report.rows.push(Row { stage: "c08 judge".into(), notes: vec![e], ..Row::default() });
        }
        return Ok(report);
    }

    // The reference's depth maps in our product.
    let depth = reference_depth(&h, &r, ours, &image_camera)?;
    let (depth, valid, mean_support) = depth;
    report.snapshots.insert("depth".into(), depth.to_string());
    if o.only.as_deref() == Some("prepare") {
        report.snapshots.insert("frame".into(), frame.to_string());
        return Ok(report);
    }

    // The reference mesh, for the distances of C6 and C8.
    let rmesh = whole_mesh(&r);

    // C6 from the reference's depth maps.
    let mut row = Row { stage: "c06".into(), input: "reference depth maps".into(), ..Row::default() };
    row.reference.insert("sample_support_mean".into(), mean_support[0]);
    row.reference.insert("sample_support_none_share".into(), mean_support[1]);
    match timed(|| h.run("c06", &[("c05", depth)]).map_err(err))
        .and_then(|(s, t)| Ok((published(&s, "c06")?, t)))
    {
        Ok((cloud, secs)) => c06_measure(&h, &r, &rmesh, cloud, valid, secs, &mut row)?,
        Err(e) => row.notes.push(e),
    }
    report.rows.push(row);
    // The control: C6 on our own maps of the same orientation, measured against the same cloud
    // and surface (its points per valid sample count our valid samples).
    let mut row = Row { stage: "c06 control".into(), input: "our depth maps".into(), ..Row::default() };
    let our_valid: u64 = read_product(h.engine().project().store(), &ours)
        .map_err(err)?
        .items
        .items
        .iter()
        .map(|e| if let ItemOutcome::Depth { valid, .. } = e.outcome { valid } else { 0 })
        .sum();
    match timed(|| h.run("c06", &[("c05", ours)]).map_err(err))
        .and_then(|(s, t)| Ok((published(&s, "c06")?, t)))
    {
        Ok((cloud, secs)) => c06_measure(&h, &r, &rmesh, cloud, our_valid, secs, &mut row)?,
        Err(e) => row.notes.push(e),
    }
    report.rows.push(row);
    if !o.c06_trials.is_empty() {
        h.engine_mut().set_gpu_in_threads(Some(parallaxcraft_gpu::GpuSetting::Off));
        for (name, params) in &o.c06_trials {
            let mut row =
                Row { stage: format!("c06 {name}"), input: "reference depth maps".into(), ..Row::default() };
            let p: Vec<(&str, &str)> = params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            row.notes.push(format!("cpu, {params:?}"));
            match timed(|| h.run_with_params("c06", &[("c05", depth)], &p).map_err(err))
                .and_then(|(s, t)| Ok((published(&s, "c06")?, t)))
            {
                Ok((cloud, secs)) => c06_measure(&h, &r, &rmesh, cloud, valid, secs, &mut row)?,
                Err(e) => row.notes.push(e),
            }
            eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
            report.rows.push(row);
        }
        h.engine_mut().set_gpu_in_threads(Some(parallaxcraft_gpu::GpuSetting::Auto));
    }
    if o.only.as_deref() == Some("c06") {
        return Ok(report);
    }

    // C8 from the reference's depth maps: at our default threshold, and at 2 (the scoreboard's
    // like-for-like threshold).
    // The control: C8 on our own maps of the same orientation.
    let mut row = Row { stage: "c08 control".into(), input: "our depth maps".into(), ..Row::default() };
    match timed(|| h.run("c08", &[("c05", ours)]).map_err(err))
        .and_then(|(s, t)| Ok((published(&s, "c08")?, t)))
    {
        Ok((made, secs)) => {
            c08_measure(&h, &r, &rmesh, made, secs, &[("reference", depth), ("ours", ours)], &mut row)?
        }
        Err(e) => row.notes.push(e),
    }
    report.rows.push(row);
    let mut surface = None;
    for threshold in ["auto", "2"] {
        let stage =
            if threshold == "auto" { "c08".to_string() } else { format!("c08 threshold {threshold}") };
        let mut row = Row { stage, input: "reference depth maps".into(), ..Row::default() };
        match timed(|| h.run_with_params("c08", &[("c05", depth)], &[("threshold", threshold)]).map_err(err))
            .and_then(|(s, t)| Ok((published(&s, "c08")?, t)))
        {
            Ok((made, secs)) => {
                c08_measure(&h, &r, &rmesh, made, secs, &[("reference", depth), ("ours", ours)], &mut row)?;
                surface = Some(made);
            }
            Err(e) => row.notes.push(e),
        }
        report.rows.push(row);
    }
    if o.through_c08 {
        return Ok(report);
    }

    // The reference mesh, in the work volume.
    let Kept { positions, faces, dropped } = reference_mesh(&r, &work_volume(&h, frame)?);

    // C9 from the reference's surface.
    let full = match surface {
        Some(surface) => Some(swapped_surface(&mut h, surface, &r, &positions, &faces)?),
        None => None,
    };
    if let Some(full) = full {
        for (label, divisor) in [("1/2", 2usize), ("1/10", 10), ("1/100", 100)] {
            let budget = (faces.len() / divisor).to_string();
            let mut row =
                Row { stage: format!("c09 {label}"), input: "reference surface".into(), ..Row::default() };
            row.reference.insert("faces_source".into(), r.model.mesh.faces.len() as f64);
            row.ours.insert("faces_source".into(), faces.len() as f64);
            row.notes
                .push(format!("{dropped} reference faces with a vertex outside the work volume left out"));
            row.ours.insert("budget".into(), (faces.len() / divisor) as f64);
            match timed(|| h.run_with_params("c09", &[("c08", full)], &[("budget", &budget)]).map_err(err))
                .and_then(|(s, t)| Ok((published(&s, "c09")?, t)))
            {
                Ok((dec, secs)) => c09_measure(&h, dec, &positions, &faces, secs, &mut row)?,
                Err(e) => row.notes.push(e),
            }
            report.rows.push(row);
        }
    } else {
        report.rows.push(Row {
            stage: "c09".into(),
            input: "reference surface".into(),
            notes: vec!["not run: no C8 product to carry the reference mesh".into()],
            ..Row::default()
        });
    }

    // The exports of the reference's cloud, orientation and surface.
    let frame_ref = ContentRef { payload: orientation, local: LocalId(1) };
    let cloud = cloud_snapshot(&mut h, &r, frame_ref)?;
    let at_or_above =
        |t: u8| r.cloud.confidence.as_ref().map_or(0, |c| c.iter().filter(|v| **v >= t).count());
    let pins = [("c06", cloud), ("c04", frame)];
    let mut row = export_row(&mut h, &o.work, "c11", "reference dense cloud", &pins, &[])?;
    row.reference.insert("points_confidence_3_up".into(), at_or_above(3) as f64);
    row.reference.insert("points".into(), r.cloud.positions.len() as f64);
    report.rows.push(row);
    let pins = [("c01", list), ("c03", orientation), ("c04", frame)];
    let root = o.photos.to_string_lossy().into_owned();
    // No tie points: their observations come from the C2 matches, which the reference's
    // orientation has none of in our forms.
    let params = [("mode", "original_photos"), ("image_root", root.as_str()), ("tie_points", "off")];
    let row = export_row(&mut h, &o.work, "c12", "reference orientation", &pins, &params)?;
    report.rows.push(row);
    let snapshot = surface_snapshot(&h, orientation, &positions, &faces)?;
    let pins = [("c08", full.unwrap_or(snapshot)), ("c04", frame)];
    let mut row = export_row(&mut h, &o.work, "c13s", "reference surface", &pins, &[])?;
    row.reference.insert("faces".into(), faces.len() as f64);
    report.rows.push(row);

    let (raster, plane) =
        c10_rows(&mut h, &r, list, orientation, frame, &image_camera, None, None, &mut report)?;
    match raster {
        Some(raster) => report.rows.push(export_row(
            &mut h,
            &o.work,
            "c13",
            "our mosaic of the reference surface",
            &[("c10", raster), ("c04", plane)],
            &[],
        )?),
        None => report.rows.push(Row {
            stage: "c13".into(),
            notes: vec!["not run: no C10 product".into()],
            ..Row::default()
        }),
    }
    Ok(report)
}

/// The rows the scoreboard judges C8 and C10 by (bead pxc-9i0e), after the one-ruler rows of C5
/// and C6: `c08 reference` (C8 on the reference's depth maps) and `c08 ours` (on our maps of its
/// orientation), each measured against its mesh; `c10 topmost` (C10 with the default top surface
/// on the reference's mesh, plane and pixel) and the same at our automatic pixel.
/// `products`: C1, C3, C4 and our C5.
fn judge_rows(
    h: &mut StageHarness,
    r: &Reference,
    [list, orientation, frame, ours]: [ContentHash; 4],
    image_camera: &BTreeMap<u64, u32>,
    report: &mut Report,
) -> Result<(), String> {
    let (depth, ..) = reference_depth(h, r, ours, image_camera)?;
    let rmesh = whole_mesh(r);
    for (name, key, label) in REPLAY_INPUTS {
        let maps = if key == "depth" { depth } else { ours };
        let mut row = Row { stage: format!("c08 {name}"), input: label.into(), ..Row::default() };
        match timed(|| h.run("c08", &[("c05", maps)]).map_err(err))
            .and_then(|(s, t)| Ok((published(&s, "c08")?, t)))
        {
            Ok((made, secs)) => {
                c08_measure(h, r, &rmesh, made, secs, &[("reference", depth), ("ours", ours)], &mut row)?
            }
            Err(e) => row.notes.push(e),
        }
        eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
        report.rows.push(row);
    }
    c10_rows(h, r, list, orientation, frame, image_camera, None, Some("c10 topmost"), report)?;
    Ok(())
}

/// C10 from the reference's surface and cameras, on the reference's plane (a model frame with
/// the axes of its world frame): with each top surface rule (`front_facing`, `topmost`), at its
/// pixel size and at our automatic size. With `ours` (our surface on the reference's cameras and
/// the automatic C4 frame), also our surface with each rule at the reference's pixel size, on the
/// reference's plane and on our own. The raster of the reference surface with the default rule
/// at the reference's size, and the plane.
#[allow(clippy::too_many_arguments)]
fn c10_rows(
    h: &mut StageHarness,
    r: &Reference,
    list: ContentHash,
    orientation: ContentHash,
    frame: ContentHash,
    image_camera: &BTreeMap<u64, u32>,
    ours: Option<(ContentHash, ContentHash)>,
    rows_of: Option<&str>,
    report: &mut Report,
) -> Result<(Option<ContentHash>, ContentHash), String> {
    let tilt = reference_tilt(h, r, list, image_camera)?;
    if let Some(t) = tilt {
        report.reader.insert("reference_frame_tilt_deg".into(), t);
    }
    let tilted = tilt.filter(|t| *t > LEVEL_LIMIT_DEG).map(|t| {
        format!(
            "the reference's world Z lies {t:.1} deg from the photos' gravity: its orthomosaic and this one are \
             no top views (use the levelled reference project, pxc-yeyx)"
        )
    });
    if let Some(n) = &tilted {
        eprintln!("same-input: {n}");
    }
    let plane = set_box(h, orientation, frame, world_aligned(r)?, "world_box", report)?;
    let state =
        parallaxcraft_pipeline::stages::c04_model_frame::read_state(h.engine().project().store(), &plane)
            .map_err(err)?;
    let our_scale = state.frame.apply_to(&parallaxcraft_types::Similarity::identity()).map_err(err)?.scale();
    let ref_scale = r.chunk.transform.map_or(1.0, |t| t.scale);
    let pixel = (r.ortho.pixel_size()[0] / ref_scale * our_scale).to_string();
    // The whole reference mesh: the reference's orthomosaic is made of it all.
    let all: Vec<[f64; 3]> = r.model.mesh.positions.iter().map(|p| p.map(f64::from)).collect();
    let whole = surface_snapshot(h, orientation, &all, &r.model.mesh.faces)?;
    let size = pixel.as_str();
    // (row, surface, C4 state, pixel size, top surface rule)
    let mut runs = vec![
        ("c10", whole, plane, size, FRONT_FACING),
        ("c10 auto pixel", whole, plane, "auto", FRONT_FACING),
        ("c10 topmost", whole, plane, size, TOPMOST),
        ("c10 topmost auto pixel", whole, plane, "auto", TOPMOST),
    ];
    if let Some((surface, own)) = ours {
        runs.extend([
            ("c10 ours", surface, plane, size, FRONT_FACING),
            ("c10 ours topmost", surface, plane, size, TOPMOST),
            ("c10 ours own frame", surface, own, size, FRONT_FACING),
            ("c10 ours own frame topmost", surface, own, size, TOPMOST),
        ]);
    }
    // A row's whole name is that row alone, a part of a name every row with it.
    if let Some(name) = rows_of {
        let exact = runs.iter().any(|r| r.0 == name);
        runs.retain(|r| if exact { r.0 == name } else { r.0.contains(name) });
    }
    let default = parallaxcraft_pipeline::info::C10.param(TOP_SURFACE).map_or("", |p| p.default);
    let mut kept = None;
    for (stage, surface, state, size, top) in runs {
        let input = if surface == whole { "reference surface" } else { "our surface" };
        let mut row =
            Row { stage: stage.into(), input: format!("{input}, reference cameras"), ..Row::default() };
        row.notes.push(format!("pixel size {size}, top surface {top}"));
        row.notes.extend(tilted.clone());
        let pins = [("c01", list), ("c04", state), ("c08", surface)];
        let params = [("pixel_size", size), (TOP_SURFACE, top)];
        match timed(|| h.run_with_params("c10", &pins, &params).map_err(err)).and_then(|(s, t)| {
            row.ours.extend(stage_stats(&s, "c10"));
            row.settings = run_settings(h, &s, "c10");
            Ok((published(&s, "c10")?, t))
        }) {
            Ok((raster, secs)) => {
                c10_measure(h, r, raster, &all, image_camera, state == plane, secs, &mut row)?;
                if surface == whole && size != "auto" && top == default {
                    kept = Some(raster);
                }
            }
            Err(e) => row.notes.push(e),
        }
        eprintln!("{}", serde_json::to_string(&row).unwrap_or_default());
        report.rows.push(row);
    }
    Ok((kept, plane))
}

/// The reference mesh as a surface snapshot of component 1 (no colours).
fn surface_snapshot(
    h: &StageHarness,
    orientation: ContentHash,
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> Result<ContentHash, String> {
    let store = h.engine().project().store();
    let scope = TempScope::new("bench", "same-input").map_err(err)?;
    let f = ContentRef { payload: orientation, local: LocalId(1) };
    let mesh = c10_orthomosaic::SurfaceMesh { positions: positions.to_vec(), triangles: faces.to_vec() };
    let payload = c10_orthomosaic::put_surface(store, &scope, &mesh, f).map_err(err)?;
    let mut content = ProductContent {
        product: "surface".into(),
        product_version: 1,
        payloads: vec![RoleHash { role: c10_orthomosaic::SURFACE_ROLE.into(), hash: payload }],
        inputs: vec![],
        frame: Some(f),
        defines: vec![],
        solution_status: SolutionStatus::Complete,
        usable: Default::default(),
        items: Default::default(),
        limits: vec![],
    };
    content.normalise();
    h.put(&content.encode().map_err(err)?.1, NameRule::Container).map_err(err)
}

/// The reference's leaf points as a cloud snapshot in component 1, the confidence as the support
/// count.
fn cloud_snapshot(h: &mut StageHarness, r: &Reference, frame: ContentRef) -> Result<ContentHash, String> {
    use parallaxcraft_pointcloud::block::PointBlock;
    let c = &r.cloud;
    let n = c.positions.len();
    let mut blocks = Vec::new();
    for start in (0..n).step_by(1 << 20) {
        let end = (start + (1 << 20)).min(n);
        blocks.push(PointBlock {
            position: c.positions[start..end].to_vec(),
            normal: c
                .normals
                .as_ref()
                .map_or_else(|| vec![[0.0, 0.0, 1.0]; end - start], |v| v[start..end].to_vec()),
            colour: c
                .colours
                .as_ref()
                .map_or_else(|| vec![[128; 3]; end - start], |v| v[start..end].to_vec()),
            support: c.confidence.as_ref().map_or_else(|| vec![1; end - start], |v| v[start..end].to_vec()),
        });
    }
    parallaxcraft_engine::harness::publish_cloud_snapshot_in_frame(
        h.engine_mut(),
        &blocks,
        true,
        Some(frame),
        "same-input-cloud",
    )
    .map_err(err)
}

/// An export step into a new folder of `work`: its time, the files and bytes written, and the
/// element counts of a PLY header.
fn export_row(
    h: &mut StageHarness,
    work: &Path,
    stage: &str,
    input: &str,
    pins: &[(&str, ContentHash)],
    params: &[(&str, &str)],
) -> Result<Row, String> {
    let mut row = Row { stage: stage.into(), input: input.into(), ..Row::default() };
    let dest = work.join("exports").join(stage);
    let output = Some(parallaxcraft_pipeline::workflow::Output { path: dest.clone(), replace: false });
    let started = Instant::now();
    let state =
        h.start_with_params(stage, pins, output, params).and_then(|job| h.finish(job)).map_err(err)?;
    let secs = started.elapsed().as_secs_f64();
    match state.stage(stage).map(|s| &s.end) {
        Some(Some(StageOutcome::Ok { .. } | StageOutcome::Partial { .. })) => row.seconds = Some(secs),
        other => {
            row.notes.push(format!("{other:?}; pause {:?}", state.pause));
            return Ok(row);
        }
    }
    let (mut files, mut bytes) = (0u64, 0u64);
    for e in std::fs::read_dir(&dest).map_err(err)? {
        let e = e.map_err(err)?;
        files += 1;
        bytes += e.metadata().map_err(err)?.len();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(".ply") {
            let mut head = vec![0u8; 4096];
            let got = std::io::Read::read(&mut std::fs::File::open(e.path()).map_err(err)?, &mut head)
                .map_err(err)?;
            head.truncate(got);
            let end = head.windows(10).position(|w| w == b"end_header").unwrap_or(0);
            for line in String::from_utf8_lossy(&head[..end]).lines() {
                if let ["element", what, count] = line.split_whitespace().collect::<Vec<_>>()[..] {
                    row.ours.insert(format!("{what}s"), count.parse().unwrap_or(f64::NAN));
                }
            }
        }
    }
    row.ours.insert("files".into(), files as f64);
    row.ours.insert("bytes".into(), bytes as f64);
    Ok(row)
}

/// The C4 state: the work volume box.
fn work_volume(
    h: &StageHarness,
    frame: ContentHash,
) -> Result<parallaxcraft_artifact::depth::VolumeBox, String> {
    let state =
        parallaxcraft_pipeline::stages::c04_model_frame::read_state(h.engine().project().store(), &frame)
            .map_err(err)?;
    Ok(parallaxcraft_pipeline::stages::c05_depth::volume_box(&state))
}

fn inside(volume: &parallaxcraft_artifact::depth::VolumeBox, p: [f64; 3]) -> bool {
    let Ok(rotation) = volume.rotation() else { return false };
    let b = rotation * Vector3::from(p);
    (0..3).all(|a| volume.min[a] <= b[a] && b[a] <= volume.max[a])
}

/// The whole reference mesh, for the distances of C6 and C8.
fn whole_mesh(r: &Reference) -> measure::Mesh {
    let positions: Vec<[f64; 3]> = r.model.mesh.positions.iter().map(|p| p.map(f64::from)).collect();
    measure::Mesh::new(&positions, &r.model.mesh.faces, 4.0 * r.cell)
}

/// The reference mesh in the work volume (internal frame).
struct Kept {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    /// The faces with a vertex outside, left out.
    dropped: usize,
}

/// The reference mesh with the faces that have a vertex outside the work volume left out, its
/// unused vertices dropped.
fn reference_mesh(r: &Reference, volume: &parallaxcraft_artifact::depth::VolumeBox) -> Kept {
    let m = &r.model.mesh;
    let keep: Vec<bool> = m.positions.iter().map(|p| inside(volume, p.map(f64::from))).collect();
    let mut index = vec![u32::MAX; m.positions.len()];
    let (mut positions, mut faces) = (Vec::new(), Vec::new());
    let mut dropped = 0;
    for f in &m.faces {
        if f.iter().any(|k| !keep[*k as usize]) {
            dropped += 1;
            continue;
        }
        faces.push(f.map(|k| {
            if index[k as usize] == u32::MAX {
                index[k as usize] = positions.len() as u32;
                positions.push(m.positions[k as usize].map(f64::from));
            }
            index[k as usize]
        }));
    }
    Kept { positions, faces, dropped }
}

fn budget() -> ReadBudget {
    *parallaxcraft_store::READ_BUDGET
}

/// The C5 row: our maps against the reference's at level 0, the reference's read on our grid
/// (at our size, which may differ from the reference's 1/2).
fn c05_row(
    h: &StageHarness,
    r: &Reference,
    product: ContentHash,
    image_camera: &BTreeMap<u64, u32>,
    secs: f64,
) -> Result<Row, String> {
    let store = h.engine().project().store();
    let p = read_product(store, &product).map_err(err)?;
    let mut row = Row { stage: "c05".into(), input: "reference orientation".into(), ..Row::default() };
    row.seconds = Some(secs);
    // Per map: our valid share, the reference's, the relative differences of every 16th pixel
    // both hold, and the pixels both, only ours, only the reference's hold.
    type MapCounts = (f64, f64, Vec<f64>, [u64; 3]);
    let jobs: Vec<(&ContentHash, &craft_psx::depth::DepthMap)> = p
        .maps
        .iter()
        .filter_map(|(image, hash)| Some((hash, r.maps.get(&(*image_camera.get(&image.0)?, 0))?)))
        .collect();
    let per_map: Vec<MapCounts> = jobs
        .par_iter()
        .map(|(hash, reference)| {
            let map = DepthMap::decode(hash, &store.get(hash, &budget()).map_err(err)?).map_err(err)?;
            let level = &map.levels[0];
            let sampled = resample(&map, 0, reference)?;
            let pixels = level.depth.len() as f64;
            let ours_share = level.valid.iter().filter(|v| **v).count() as f64 / pixels;
            let ref_share = sampled.iter().filter(|z| z.is_some()).count() as f64 / pixels;
            let (mut rel, mut counts) = (Vec::new(), [0u64; 3]);
            for (i, z) in sampled.iter().enumerate() {
                match (level.valid[i], z) {
                    (true, Some(z)) => {
                        counts[0] += 1;
                        if i % 16 == 0 {
                            rel.push((f64::from(level.depth[i]) - z).abs() / z);
                        }
                    }
                    (true, None) => counts[1] += 1,
                    (false, Some(_)) => counts[2] += 1,
                    _ => {}
                }
            }
            Ok((ours_share, ref_share, rel, counts))
        })
        .collect::<Result<_, String>>()?;
    let (mut ours_share, mut ref_share, mut n) = (0.0, 0.0, 0.0);
    let mut rel: Vec<f64> = Vec::new();
    let (mut both, mut ours_only, mut ref_only) = (0u64, 0u64, 0u64);
    for (o, t, d, c) in per_map {
        ours_share += o;
        ref_share += t;
        n += 1.0;
        rel.extend(d);
        both += c[0];
        ours_only += c[1];
        ref_only += c[2];
    }
    rel.sort_by(f64::total_cmp);
    let at = |q: f64| rel.get(((rel.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    row.ours.insert("maps".into(), n);
    row.ours.insert("valid_share".into(), ours_share / n.max(1.0));
    row.reference.insert("valid_share".into(), ref_share / n.max(1.0));
    row.ours.insert("agreement_median_rel".into(), at(0.5));
    row.ours.insert("agreement_p90_rel".into(), at(0.9));
    row.ours.insert(
        "within_1pct".into(),
        rel.iter().filter(|x| **x <= 0.01).count() as f64 / rel.len().max(1) as f64,
    );
    let total = (both + ours_only + ref_only).max(1) as f64;
    row.ours.insert("both_share_of_union".into(), both as f64 / total);
    row.ours.insert("ours_only_share_of_union".into(), ours_only as f64 / total);
    row.ours.insert("reference_only_share_of_union".into(), ref_only as f64 / total);
    Ok(row)
}

/// The far line of the one-ruler row, in reference cells: a pixel farther than this from the
/// reference mesh is far (the measure the reference's maps were judged by, bead pxc-8jlz).
pub const FAR_CELLS: f64 = 2.5;
/// Pixels per map whose distance is measured for the median (an even sample of its valid ones).
const RULER_SAMPLES: usize = 40_000;
/// The reach of the median's distances, in reference cells; a pixel with nothing within it counts
/// as infinitely far.
const RULER_REACH_CELLS: f64 = 10.0;

/// One valid pixel of a map lifted into the internal frame: its point, its confidence (0: none
/// stored), what the reference mesh drawn into the view holds there (its tag), and the area of
/// surface it stands for ([`pixel_area`]; 0 for a cloud's point, which has none).
#[derive(Clone, Copy, Debug)]
struct Pixel {
    point: [f64; 3],
    confidence: u8,
    tag: u8,
    area: f32,
}

/// Where a far pixel lies against the drawn mesh (the low two bits of a tag; 0: no mesh drawn):
/// no mesh on its ray ...
const ON_RAY_NONE: u8 = 1;
/// ... in front of the mesh's surface on its ray ...
const ON_RAY_FRONT: u8 = 2;
/// ... behind it.
const ON_RAY_BEHIND: u8 = 3;
/// The drawn mesh has an edge within [`EDGE_PIXELS`] of the pixel: a silhouette, a hole, or a
/// depth step of over [`EDGE_STEP`].
const TAG_EDGE: u8 = 4;
/// The other side's map has a depth at the pixel.
const TAG_OTHER: u8 = 8;
/// The other side's map has a depth within [`CONFIRM_REL`] of this pixel's inside
/// [`CONFIRM_PIXELS`] (bead pxc-p4ni: far pixels the reference's own maps hold at the same depth
/// are real surface that its mesh lacks).
const TAG_CONFIRMED: u8 = 16;
const CONFIRM_PIXELS: usize = 6;
const CONFIRM_REL: f64 = 0.01;
const EDGE_PIXELS: usize = 2;
const EDGE_STEP: f32 = 0.02;
/// The most a pixel's area grows with the slant of the surface it sees (1 / cos of about 76°): a
/// grazing surface of the drawn mesh does not let one pixel stand for a strip of the scene.
const SLANT_CAP: f64 = 4.0;

/// The valid pixels of one map lifted into the internal frame.
type Lifted = Vec<Pixel>;

/// The one-ruler values of one side's maps against the reference mesh (`area`: the areas of its
/// faces in the work volume), as [`RulerCounts::values`] gives them.
fn ruler_values(
    maps: &[Lifted],
    mesh: &measure::Mesh,
    area: &[f64],
    volume: &parallaxcraft_artifact::depth::VolumeBox,
    cell: f64,
) -> BTreeMap<String, f64> {
    let covered = Covered::new(area.len());
    let mut sum = RulerCounts::default();
    for map in maps {
        sum.merge(RulerCounts::of(map, mesh, &covered, volume, cell));
    }
    sum.values(&covered, area)
}

/// The faces of the ruler mesh that a near pixel landed on, shared by the maps counted at once.
struct Covered(Vec<std::sync::atomic::AtomicBool>);

impl Covered {
    fn new(faces: usize) -> Self {
        Self((0..faces).map(|_| std::sync::atomic::AtomicBool::new(false)).collect())
    }

    fn set(&self, face: u32) {
        self.0[face as usize].store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn get(&self, face: usize) -> bool {
        self.0[face].load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The counts of [`ruler_values`] over some maps: one map's at a time, so that a set of hundreds
/// of maps is measured without holding their pixels (bead pxc-f7gw).
#[derive(Default)]
struct RulerCounts {
    inside_n: u64,
    outside_n: u64,
    near_n: u64,
    /// Far pixels by ray class (none, front, behind), near an edge, where the other side has depth.
    on_ray: [u64; 4],
    edge: u64,
    other: u64,
    /// Far pixels the other side's map confirms ([`TAG_CONFIRMED`]).
    confirmed: u64,
    /// Inside and far pixels by confidence class (2, 3, 4, 5, 6 and up).
    conf_n: [u64; 5],
    conf_far: [u64; 5],
    /// The area of the pixels inside and of the near ones ([`Pixel::area`]).
    area_inside: f64,
    area_near: f64,
    /// The sampled distances in cells (None: nothing within reach), their confidences and areas.
    sampled: Vec<(Option<f64>, u8, f32)>,
}

/// The median and 90 % value of `(value, weight)` pairs by weight: the least value whose pairs up
/// to it hold that share of the weight. None without weight.
fn weighted_quantiles(mut d: Vec<(f64, f64)>) -> Option<[f64; 2]> {
    d.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = d.iter().map(|(_, w)| w).sum();
    if total <= 0.0 {
        return None;
    }
    let at = |q: f64| {
        let mut sum = 0.0;
        d.iter().find(|(_, w)| {
            sum += w;
            sum >= q * total
        })
    };
    let last = d.last()?.0;
    Some([0.5, 0.9].map(|q| at(q).map_or(last, |(v, _)| *v)))
}

fn confidence_class(c: u8) -> Option<usize> {
    (c >= 2).then(|| usize::from(c.min(6) - 2))
}

impl RulerCounts {
    /// The counts of one map's pixels; the faces its near pixels land on are set in `covered`.
    fn of(
        map: &[Pixel],
        mesh: &measure::Mesh,
        covered: &Covered,
        volume: &parallaxcraft_artifact::depth::VolumeBox,
        cell: f64,
    ) -> Self {
        let kept: Vec<&Pixel> = map.iter().filter(|p| inside(volume, p.point)).collect();
        let nearest = nearest_faces(&kept, mesh, cell);
        Self::count(map.len() - kept.len(), &kept, &nearest, mesh, covered, cell)
    }

    /// The counts of the pixels `kept` inside the work volume (`outside`: how many were not),
    /// `nearest` the mesh face within [`FAR_CELLS`] of each ([`nearest_faces`]).
    fn count<P: std::borrow::Borrow<Pixel> + Sync>(
        outside: usize,
        kept: &[P],
        nearest: &[Option<u32>],
        mesh: &measure::Mesh,
        covered: &Covered,
        cell: f64,
    ) -> Self {
        let mut c = Self { outside_n: outside as u64, inside_n: kept.len() as u64, ..Self::default() };
        for (p, f) in kept.iter().map(std::borrow::Borrow::<Pixel>::borrow).zip(nearest) {
            let k = confidence_class(p.confidence);
            if let Some(k) = k {
                c.conf_n[k] += 1;
            }
            c.area_inside += f64::from(p.area);
            match f {
                Some(f) => {
                    c.near_n += 1;
                    c.area_near += f64::from(p.area);
                    covered.set(*f);
                }
                None => {
                    c.on_ray[usize::from(p.tag & 3)] += 1;
                    c.edge += u64::from(p.tag & TAG_EDGE != 0);
                    c.other += u64::from(p.tag & TAG_OTHER != 0);
                    c.confirmed += u64::from(p.tag & TAG_CONFIRMED != 0);
                    if let Some(k) = k {
                        c.conf_far[k] += 1;
                    }
                }
            }
        }
        let stride = kept.len().div_ceil(RULER_SAMPLES).max(1);
        c.sampled = kept
            .par_iter()
            .step_by(stride)
            .map(|p| {
                let p: &Pixel = std::borrow::Borrow::borrow(p);
                (mesh.nearest(p.point, RULER_REACH_CELLS * cell).map(|d| d / cell), p.confidence, p.area)
            })
            .collect();
        c
    }

    fn merge(&mut self, o: Self) {
        self.inside_n += o.inside_n;
        self.outside_n += o.outside_n;
        self.near_n += o.near_n;
        for k in 0..4 {
            self.on_ray[k] += o.on_ray[k];
        }
        self.edge += o.edge;
        self.other += o.other;
        self.confirmed += o.confirmed;
        self.area_inside += o.area_inside;
        self.area_near += o.area_near;
        for k in 0..5 {
            self.conf_n[k] += o.conf_n[k];
            self.conf_far[k] += o.conf_far[k];
        }
        self.sampled.extend(o.sampled);
    }

    /// The one-ruler values of one side's maps against the reference mesh (`area`: the areas of
    /// its faces in the work volume): every valid pixel inside the work volume, near (within
    /// [`FAR_CELLS`]) or far; the share of the mesh's area that a near pixel lands on (its nearest
    /// face); the median and 90 % distance of an even sample of each map's pixels; with
    /// confidences, the median and the far share by confidence (2 to 5, 6 and up). The far pixels by
    /// where they lie against the mesh drawn into their view (shares of the pixels inside): with no
    /// mesh on their ray, in front of it, behind it; near an edge of the drawn mesh; where the other
    /// side's map has a depth; confirmed by the other side's maps or not ([`TAG_CONFIRMED`]).
    fn values(&self, covered: &Covered, area: &[f64]) -> BTreeMap<String, f64> {
        let Self {
            inside_n,
            outside_n,
            near_n,
            on_ray,
            edge,
            other,
            confirmed,
            conf_n,
            conf_far,
            area_inside,
            area_near,
            sampled,
        } = self;
        let (inside_n, outside_n, near_n, edge, other, confirmed) =
            (*inside_n, *outside_n, *near_n, *edge, *other, *confirmed);
        let total: f64 = area.iter().sum();
        let hit: f64 = area.iter().enumerate().filter(|(f, _)| covered.get(*f)).map(|(_, a)| a).sum();
        let mut v = BTreeMap::new();
        let all = inside_n + outside_n;
        let share = |n: u64| n as f64 / inside_n.max(1) as f64;
        v.insert("ruler_pixels".into(), inside_n as f64);
        v.insert("ruler_outside_share".into(), outside_n as f64 / all.max(1) as f64);
        v.insert("ruler_far_share".into(), 1.0 - near_n as f64 / inside_n.max(1) as f64);
        if on_ray[0] == 0 {
            v.insert("ruler_far_no_mesh".into(), share(on_ray[usize::from(ON_RAY_NONE)]));
            v.insert("ruler_far_front".into(), share(on_ray[usize::from(ON_RAY_FRONT)]));
            v.insert("ruler_far_behind".into(), share(on_ray[usize::from(ON_RAY_BEHIND)]));
            v.insert("ruler_far_edge".into(), share(edge));
            v.insert("ruler_far_other_depth".into(), share(other));
            // The far share split by the other side's maps (shares of the pixels inside; the two
            // add up to `ruler_far_share`).
            v.insert("ruler_far_confirmed".into(), share(confirmed));
            v.insert("ruler_far_unconfirmed".into(), share((inside_n - near_n).saturating_sub(confirmed)));
        }
        v.insert("ruler_near_pixels".into(), near_n as f64);
        v.insert("ruler_coverage".into(), hit / total.max(f64::MIN_POSITIVE));
        let quantiles = |d: &mut Vec<f64>| -> Option<[f64; 2]> {
            d.sort_by(f64::total_cmp);
            let at = |q: f64| d[((q * d.len() as f64).ceil() as usize).clamp(1, d.len()) - 1];
            (!d.is_empty()).then(|| [at(0.5), at(0.9)])
        };
        let mut d: Vec<f64> = sampled.iter().map(|(d, ..)| d.unwrap_or(f64::INFINITY)).collect();
        if let Some([p50, p90]) = quantiles(&mut d) {
            v.insert("ruler_median_cells".into(), p50);
            v.insert("ruler_p90_cells".into(), p90);
        }
        // By area (bead pxc-upea): each pixel weighted by the surface it stands for, so that the
        // far pixels, few but large, count as much as the surface they give C8.
        if *area_inside > 0.0 {
            v.insert("ruler_area_far_share".into(), 1.0 - area_near / area_inside);
            let d: Vec<(f64, f64)> =
                sampled.iter().map(|(d, _, a)| (d.unwrap_or(f64::INFINITY), f64::from(*a))).collect();
            if let Some([p50, p90]) = weighted_quantiles(d) {
                v.insert("ruler_area_median_cells".into(), p50);
                v.insert("ruler_area_p90_cells".into(), p90);
            }
        }
        for (k, name) in ["2", "3", "4", "5", "6up"].into_iter().enumerate() {
            let mut d: Vec<f64> = sampled
                .iter()
                .filter(|(_, c, _)| confidence_class(*c) == Some(k))
                .map(|(d, ..)| d.unwrap_or(f64::INFINITY))
                .collect();
            if let Some([p50, _]) = quantiles(&mut d) {
                v.insert(format!("ruler_median_cells_conf_{name}"), p50);
            }
            if conf_n[k] > 0 {
                v.insert(format!("ruler_share_conf_{name}"), share(conf_n[k]));
                v.insert(format!("ruler_far_share_conf_{name}"), conf_far[k] as f64 / conf_n[k] as f64);
            }
        }
        v
    }
}

/// The tags of the pixels of a view (row by row, `width` wide) from the reference mesh drawn into
/// it (`drawn`: depth, 0 where none), the side's own depths `own` and the other side's depths.
fn tags(drawn: &[f32], width: usize, own: &[Option<f64>], other: &[Option<f64>]) -> Vec<u8> {
    let height = drawn.len() / width.max(1);
    (0..drawn.len())
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let z = drawn[i];
            let mut tag = if other[i].is_some() { TAG_OTHER } else { 0 };
            if own[i].is_some_and(|zo| confirmed(other, width, height, x, y, zo)) {
                tag |= TAG_CONFIRMED;
            }
            'window: for yy in y.saturating_sub(EDGE_PIXELS)..=(y + EDGE_PIXELS).min(height - 1) {
                for xx in x.saturating_sub(EDGE_PIXELS)..=(x + EDGE_PIXELS).min(width - 1) {
                    let n = drawn[yy * width + xx];
                    if (n > 0.0) != (z > 0.0) || (z > 0.0 && (n - z).abs() > EDGE_STEP * z) {
                        tag |= TAG_EDGE;
                        break 'window;
                    }
                }
            }
            tag
        })
        .collect()
}

/// The mesh face within [`FAR_CELLS`] of each pixel's point (None: the pixel is far).
fn nearest_faces<P: std::borrow::Borrow<Pixel> + Sync>(
    kept: &[P],
    mesh: &measure::Mesh,
    cell: f64,
) -> Vec<Option<u32>> {
    kept.par_iter().map(|p| mesh.nearest_face(p.borrow().point, FAR_CELLS * cell).map(|(_, f)| f)).collect()
}

/// Whether `other` (row by row, `width` wide) has a depth within [`CONFIRM_REL`] of `z` inside
/// [`CONFIRM_PIXELS`] of pixel (`x`, `y`).
fn confirmed(other: &[Option<f64>], width: usize, height: usize, x: usize, y: usize, z: f64) -> bool {
    let (x0, x1) = (x.saturating_sub(CONFIRM_PIXELS), (x + CONFIRM_PIXELS).min(width - 1));
    (y.saturating_sub(CONFIRM_PIXELS)..=(y + CONFIRM_PIXELS).min(height - 1)).any(|yy| {
        other[yy * width + x0..=yy * width + x1].iter().flatten().any(|o| (o - z).abs() <= CONFIRM_REL * z)
    })
}

/// Lifts the valid pixels of `view` (`z`: the depth of each pixel, None: not valid) into the
/// internal frame; `drawn` is the reference mesh drawn into the view and `tags` the pixels' tags
/// without their ray class (from [`tags`]).
fn lift_tagged(
    view: &parallaxcraft_artifact::depth::DepthView,
    z: &[Option<f64>],
    confidence: Option<&[u8]>,
    drawn: &[f32],
    tags: &[u8],
) -> Lifted {
    let w = view.width as usize;
    z.par_iter()
        .enumerate()
        .filter_map(|(i, z)| {
            let z = (*z)?;
            let p = view.pose.camera_to_scene(&view.point((i % w) as f64, (i / w) as f64, z));
            let ray = match drawn.get(i).map(|d| f64::from(*d)) {
                None => 0,
                Some(m) if m <= 0.0 => ON_RAY_NONE,
                Some(m) if z < m => ON_RAY_FRONT,
                Some(_) => ON_RAY_BEHIND,
            };
            Some(Pixel {
                point: [p.x, p.y, p.z],
                confidence: confidence.map_or(0, |c| c[i]),
                tag: tags.get(i).copied().unwrap_or(0) | ray,
                area: pixel_area(view, drawn, i, z) as f32,
            })
        })
        .collect()
}

/// The area of surface that pixel `i` of `view` at depth `z` stands for: its footprint `z² / (fx fy)`
/// (the area of the pixel on a plane facing the camera's axis), times `cos α / cos θ` with `α` the
/// angle of its ray to the axis and `θ` the angle of its ray to the normal of the reference mesh
/// drawn into the view (`drawn`, from the drawn depths of the pixel and of its neighbours on each
/// axis), at most [`SLANT_CAP`]; without a drawn surface there (none, or a depth step to a
/// neighbour), the footprint alone.
fn pixel_area(view: &parallaxcraft_artifact::depth::DepthView, drawn: &[f32], i: usize, z: f64) -> f64 {
    let footprint = z * z / (view.fx * view.fy);
    let (w, h) = (view.width as usize, view.height as usize);
    let (x, y) = (i % w, i / w);
    let at = |x: usize, y: usize| {
        let d = f64::from(*drawn.get(y * w + x)?);
        (d > 0.0).then(|| view.point(x as f64, y as f64, d))
    };
    let slant = (|| {
        let a = at(x, y)?;
        // A neighbour on each axis: the next pixel, else the one before.
        let (xn, yn) = (
            if x + 1 < w { x + 1 } else { x.checked_sub(1)? },
            if y + 1 < h { y + 1 } else { y.checked_sub(1)? },
        );
        let (b, c) = (at(xn, y)?, at(x, yn)?);
        let step = f64::from(EDGE_STEP) * a.z;
        if (b.z - a.z).abs() > step || (c.z - a.z).abs() > step {
            return None;
        }
        let n = (b - a).cross(&(c - a));
        let ray = a.normalize();
        let cos_theta = (n.dot(&ray) / n.norm()).abs();
        let cos_alpha = ray.z;
        cos_theta.is_finite().then(|| cos_alpha / cos_theta.max(1.0 / SLANT_CAP))
    })();
    footprint * slant.unwrap_or(1.0).min(SLANT_CAP)
}

/// [`lift_tagged`] without the drawn mesh: no ray class or tags.
fn lift(map: &DepthMap, z: &[Option<f64>], confidence: Option<&[u8]>) -> Lifted {
    lift_tagged(&map.header.view, z, confidence, &[], &[])
}

/// The one-ruler row (C5 judged as the reference's maps were, bead pxc-8jlz): the pixels of our
/// maps and of the reference's stored maps (level 0, read into our grid; at another size than
/// ours, into the same view at the reference's size, bead pxc-32da) against the reference's own
/// mesh, both in the reference's internal frame (our C5 ran on its orientation), in its cloud
/// cells: shares per pixel of each side's own grid. Ours is level when its far share is not
/// above the reference's and its near pixels cover at least as much of the mesh. The far pixels
/// are split by where they lie against the mesh drawn into their view (bead pxc-l191).
fn c05_ruler(
    h: &StageHarness,
    r: &Reference,
    product: ContentHash,
    image_camera: &BTreeMap<u64, u32>,
    frame: ContentHash,
    stats: &BTreeMap<String, u64>,
) -> Result<Row, String> {
    let store = h.engine().project().store();
    let p = read_product(store, &product).map_err(err)?;
    let volume = work_volume(h, frame)?;
    let Ruler { mesh, area, dropped, positions, faces } = ruler_mesh(r, &volume);
    let (covered_ours, covered_theirs) = (Covered::new(area.len()), Covered::new(area.len()));
    // Map by map, each lifted, counted and dropped: a set of hundreds of 20 MP photos does not
    // hold its pixels at once (bead pxc-f7gw). The counts do not depend on the order.
    let jobs: Vec<(&ContentHash, &craft_psx::depth::DepthMap)> = p
        .maps
        .iter()
        .filter_map(|(image, hash)| Some((hash, r.maps.get(&(*image_camera.get(&image.0)?, 0))?)))
        .collect();
    let counted: Vec<(RulerCounts, RulerCounts, u64)> = jobs
        .par_iter()
        .map(|(hash, reference)| {
            let map = DepthMap::decode(hash, &store.get(hash, &budget()).map_err(err)?).map_err(err)?;
            let level = &map.levels[0];
            let view = map.header.view;
            let (w, hgt) = (level.width as usize, level.height as usize);
            let draw = |view: &parallaxcraft_artifact::depth::DepthView| {
                measure::render(&positions, &faces, view.width as usize, view.height as usize, |p| {
                    let c = view.pose.scene_to_camera(p);
                    view.project(&c).map(|(u, v)| (u, v, c.z))
                })
            };
            let drawn = draw(&view);
            let z: Vec<Option<f64>> =
                level.depth.iter().zip(&level.valid).map(|(d, v)| v.then_some(f64::from(*d))).collect();
            let zr = resample(&map, 0, reference)?;
            let ours = lift_tagged(&view, &z, Some(&level.confidence), &drawn, &tags(&drawn, w, &z, &zr));
            let ours = RulerCounts::of(&ours, &mesh, &covered_ours, &volume, r.cell);
            // The reference's pixels on its own grid (bead pxc-32da): at another size than ours,
            // the same undistorted view at the reference's level, our depths read there.
            let (at, rt) = (map.header.size_level, reference_level(&map, reference)?);
            let theirs = if rt == at {
                lift_tagged(&view, &zr, None, &drawn, &tags(&drawn, w, &zr, &z))
            } else {
                let rview = view_at(&map, rt);
                let zr = resample_on(&map, &rview, rt, reference)?;
                let z = regrid(&z, w, at, rt, (rview.width, rview.height));
                let drawn = draw(&rview);
                lift_tagged(&rview, &zr, None, &drawn, &tags(&drawn, rview.width as usize, &zr, &z))
            };
            let theirs = RulerCounts::of(&theirs, &mesh, &covered_theirs, &volume, r.cell);
            Ok((ours, theirs, (w * hgt) as u64))
        })
        .collect::<Result<_, String>>()?;
    let (mut ours, mut theirs, mut pixels) = (RulerCounts::default(), RulerCounts::default(), 0u64);
    let maps = counted.len();
    for (o, t, n) in counted {
        ours.merge(o);
        theirs.merge(t);
        pixels += n;
    }
    let mut row = Row { stage: "c05 ruler".into(), input: "reference orientation".into(), ..Row::default() };
    row.ours = ours.values(&covered_ours, &area);
    row.reference = theirs.values(&covered_theirs, &area);
    row.ours.insert("maps".into(), maps as f64);
    // Our pass A losses and the vote's, as shares of the maps' pixels (the reference's are in its
    // log, clean spec of C5 §1.3).
    row.ours.extend(crate::depth_judge::losses(stats, pixels));
    row.notes.push(ruler_note(dropped, r.cell));
    Ok(row)
}

/// The surface both one-ruler rows measure against: the reference mesh in the work volume and
/// the area of each of its faces.
struct Ruler {
    mesh: measure::Mesh,
    area: Vec<f64>,
    dropped: usize,
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
}

fn ruler_mesh(r: &Reference, volume: &parallaxcraft_artifact::depth::VolumeBox) -> Ruler {
    let Kept { positions, faces, dropped } = reference_mesh(r, volume);
    let mesh = measure::Mesh::new(&positions, &faces, 4.0 * r.cell);
    let area = faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|k| Vector3::from(positions[k as usize]));
            0.5 * (b - a).cross(&(c - a)).norm()
        })
        .collect();
    Ruler { mesh, area, dropped, positions, faces }
}

fn ruler_note(dropped: usize, cell: f64) -> String {
    format!(
        "distances in the reference's cloud cell ({cell:.6}); far: over {FAR_CELLS} cells; \
         {dropped} reference faces with a vertex outside the work volume left out"
    )
}

/// The depth products whose maps confirm the far points of a cloud in the C6 one-ruler row
/// ([`confirm::counts`]): the reference's maps on our grid confirm our cloud's, our maps the
/// reference cloud's.
#[derive(Clone, Copy)]
struct ConfirmMaps {
    reference: ContentHash,
    ours: ContentHash,
}

/// One side's one-ruler values of a cloud's points: as [`RulerCounts::values`] of one map, its far points
/// split by whether the maps of the C5 product `maps` hold them (`ruler_far_confirmed` and
/// `ruler_far_unconfirmed`, bead pxc-ugkf).
fn cloud_ruler_values(
    store: &dyn ArtifactStore,
    mut points: Lifted,
    maps: Option<&ContentHash>,
    ruler: &Ruler,
    volume: &parallaxcraft_artifact::depth::VolumeBox,
    cell: f64,
) -> Result<BTreeMap<String, f64>, String> {
    let all = points.len();
    points.retain(|p| inside(volume, p.point));
    let nearest = nearest_faces(&points, &ruler.mesh, cell);
    if let Some(product) = maps {
        let far: Vec<usize> = (0..points.len()).filter(|i| nearest[*i].is_none()).collect();
        let at: Vec<[f64; 3]> = far.iter().map(|i| points[*i].point).collect();
        let counts = confirm::counts(store, &confirm::map_hashes(store, product)?, &[(&at, f64::INFINITY)])?;
        for (i, n) in far.iter().zip(counts.into_iter().flatten()) {
            if n >= confirm::CONFIRM_MAPS {
                points[*i].tag |= TAG_CONFIRMED;
            }
        }
    }
    let covered = Covered::new(ruler.area.len());
    let counts = RulerCounts::count(all - points.len(), &points, &nearest, &ruler.mesh, &covered, cell);
    let mut v = counts.values(&covered, &ruler.area);
    // Points carry no ray class, so `values` leaves the far split out: it is written here, as
    // shares of the points inside that add up to `ruler_far_share` (unknown without the maps).
    if maps.is_some() {
        let inside = counts.inside_n.max(1) as f64;
        let far = counts.inside_n - counts.near_n;
        v.insert("ruler_far_confirmed".into(), counts.confirmed as f64 / inside);
        v.insert("ruler_far_unconfirmed".into(), far.saturating_sub(counts.confirmed) as f64 / inside);
    }
    Ok(v)
}

/// The C6 one-ruler row (bead pxc-qv33): the points of our cloud (made from our C5 maps on the
/// reference's orientation) and of the reference's cloud that two or more views support, against
/// the reference's mesh, as [`c05_ruler`] measures pixels. With `confirm`, the far points are split
/// by whether the other side's maps hold them ([`ConfirmMaps`]).
fn c06_ruler(
    h: &StageHarness,
    r: &Reference,
    cloud: ContentHash,
    frame: ContentHash,
    confirm: Option<ConfirmMaps>,
    secs: f64,
) -> Result<Row, String> {
    let store = h.engine().project().store();
    let product = c06_dense_cloud::read_dense_cloud(store, &cloud).map_err(err)?;
    let mut ours = Lifted::new();
    for b in &product.refs.blocks {
        let block = c06_dense_cloud::read_block(store, b).map_err(err)?;
        let supported = (0..block.len()).filter_map(|i| block.point(i)).filter(|p| p.support >= 2);
        ours.extend(supported.map(|p| Pixel { point: p.position, confidence: p.support, tag: 0, area: 0.0 }));
    }
    // The reference's class 7 is its points of one view.
    let class = r.cloud.class.as_ref().ok_or("the reference cloud has no classes")?;
    let theirs: Lifted = r
        .cloud
        .positions
        .iter()
        .zip(class)
        .filter(|(_, c)| **c != 7)
        .map(|(p, _)| Pixel { point: *p, confidence: 0, tag: 0, area: 0.0 })
        .collect();
    let volume = work_volume(h, frame)?;
    let ruler = ruler_mesh(r, &volume);
    let mut row = Row { stage: "c06 ruler".into(), input: "reference orientation".into(), ..Row::default() };
    row.seconds = Some(secs);
    row.ours =
        cloud_ruler_values(store, ours, confirm.as_ref().map(|c| &c.reference), &ruler, &volume, r.cell)?;
    row.reference =
        cloud_ruler_values(store, theirs, confirm.as_ref().map(|c| &c.ours), &ruler, &volume, r.cell)?;
    row.notes.push(ruler_note(ruler.dropped, r.cell));
    if confirm.is_some() {
        row.notes.push(format!(
            "far confirmed: at least {} of the other side's maps hold a depth within {} % inside \
             {CONFIRM_PIXELS} px (ours: the reference's maps; the reference's: ours)",
            confirm::CONFIRM_MAPS,
            confirm::CONFIRM_REL * 100.0
        ));
    }
    Ok(row)
}

/// The reference's z at each pixel of level `k` of our map's undistorted view: the pixel through
/// the frame model without lens terms (eval's own equations, `analytic::frame_pixel`) to the
/// reference's grid (at whatever size the reference kept, bead pxc-32da), where the reference's z
/// is read ([`bilinear`]).
fn resample(
    map: &DepthMap,
    k: u32,
    reference: &craft_psx::depth::DepthMap,
) -> Result<Vec<Option<f64>>, String> {
    let header = &map.header;
    let level = &map.levels[k as usize];
    let cam = &header.camera;
    let total = header.size_level + k;
    let (cw, ch) = parallaxcraft_artifact::depth::level_size(cam.width, cam.height, total);
    if (level.width, level.height) != (cw, ch) {
        return Err(format!(
            "level {k}: our grid {}x{}, the photo level {cw}x{ch}, the reference {}x{}",
            level.width, level.height, reference.width, reference.height
        ));
    }
    resample_on(map, &view_at(map, total), total, reference)
}

/// The level of the photo (its size halved that many times) whose size is the reference map's.
fn reference_level(map: &DepthMap, reference: &craft_psx::depth::DepthMap) -> Result<u32, String> {
    let cam = &map.header.camera;
    level_of(cam.width, cam.height, reference.width, reference.height).ok_or_else(|| {
        format!(
            "the reference map {}x{} is no level of the photo {}x{}",
            reference.width, reference.height, cam.width, cam.height
        )
    })
}

/// The level `t` of a `width x height` photo whose size is `(rw, rh)`: each side halved `t`
/// times, rounded down (our levels) or up (the reference rounds up: the 1/8 level of a 4284 px
/// side is 536 px, pxc-l0zq).
fn level_of(width: u32, height: u32, rw: u32, rh: u32) -> Option<u32> {
    let up = |n: u32, t: u32| n.div_ceil(1 << t).max(1);
    (0..=16).find(|t| {
        parallaxcraft_artifact::depth::level_size(width, height, *t) == (rw, rh)
            || (up(width, *t), up(height, *t)) == (rw, rh)
    })
}

/// The undistorted view of our map at level `total` of the photo (finer or coarser than the map's
/// level 0, at `size_level`), by the pyramid convention `p_L = (p + 0.5)/s − 0.5`.
fn view_at(map: &DepthMap, total: u32) -> parallaxcraft_artifact::depth::DepthView {
    let (v, cam) = (&map.header.view, &map.header.camera);
    let s = 2f64.powi(total as i32 - map.header.size_level as i32);
    let (width, height) = parallaxcraft_artifact::depth::level_size(cam.width, cam.height, total);
    parallaxcraft_artifact::depth::DepthView {
        width,
        height,
        fx: v.fx / s,
        fy: v.fy / s,
        skew: v.skew / s,
        cx: (v.cx + 0.5) / s - 0.5,
        cy: (v.cy + 0.5) / s - 0.5,
        ..*v
    }
}

/// The reference's z at each pixel of `view`, an undistorted view of our map's camera at level
/// `total` of the photo ([`view_at`]).
fn resample_on(
    map: &DepthMap,
    view: &parallaxcraft_artifact::depth::DepthView,
    total: u32,
    reference: &craft_psx::depth::DepthMap,
) -> Result<Vec<Option<f64>>, String> {
    let cam = &map.header.camera;
    if (view.width, view.height) != parallaxcraft_artifact::depth::level_size(cam.width, cam.height, total) {
        return Err(format!("a view of {}x{} at level {total} of the photo", view.width, view.height));
    }
    let rt = reference_level(map, reference)?;
    let (cw, ch) = (reference.width, reference.height);
    // The terms at the reference's level (plans/plan.md §3.8): f, b1, b2 divided by s, the
    // principal point (p + 0.5)/s − 0.5.
    let t = &cam.terms;
    let sl = f64::from(1u32 << rt);
    let ppx = (f64::from(cam.width) / 2.0 - 0.5 + t.cx + 0.5) / sl - 0.5;
    let ppy = (f64::from(cam.height) / 2.0 - 0.5 + t.cy + 0.5) / sl - 0.5;
    // The reference's grid is the pinhole of the calibration: no lens terms (module document).
    let terms = [
        t.f / sl,
        ppx - (f64::from(cw) / 2.0 - 0.5),
        ppy - (f64::from(ch) / 2.0 - 0.5),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        t.b1 / sl,
        t.b2 / sl,
    ];
    let w = view.width as usize;
    Ok((0..view.pixels())
        .into_par_iter()
        .map(|i| {
            let ray = view.ray((i % w) as f64, (i / w) as f64);
            let [a, b] = crate::analytic::frame_pixel(&terms, cw, ch, &ray)?;
            bilinear(reference, a, b)
        })
        .collect())
}

/// The values of a grid at level `from` of the photo (`width` wide) at each pixel of the same
/// view at level `to` (`size`): the nearest pixel, by the pyramid convention.
fn regrid(values: &[Option<f64>], width: usize, from: u32, to: u32, size: (u32, u32)) -> Vec<Option<f64>> {
    let height = values.len() / width.max(1);
    let ratio = 2f64.powi(to as i32 - from as i32);
    let at = |p: usize| ((p as f64 + 0.5) * ratio - 0.5).round();
    let w = size.0 as usize;
    (0..w * size.1 as usize)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (at(i % w), at(i / w));
            if x < 0.0 || y < 0.0 || x as usize >= width || y as usize >= height {
                return None;
            }
            values[y as usize * width + x as usize]
        })
        .collect()
}

/// The reference's z at the photo pixel (a, b): bilinear where the four pixels around are valid
/// and within 2 % of each other (one surface), else the nearest pixel.
fn bilinear(reference: &craft_psx::depth::DepthMap, a: f64, b: f64) -> Option<f64> {
    let (w, h) = (reference.width as usize, reference.height as usize);
    let at = |x: i64, y: i64| -> Option<f64> {
        if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
            return None;
        }
        let z = reference.z[y as usize * w + x as usize];
        (z > 0.0).then_some(f64::from(z))
    };
    let (x0, y0) = (a.floor() as i64, b.floor() as i64);
    let (fx, fy) = (a - x0 as f64, b - y0 as f64);
    let four = (at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1));
    if let (Some(z00), Some(z10), Some(z01), Some(z11)) = four {
        let (lo, hi) = (z00.min(z10).min(z01).min(z11), z00.max(z10).max(z01).max(z11));
        if hi - lo <= 0.02 * lo {
            return Some((z00 * (1.0 - fx) + z10 * fx) * (1.0 - fy) + (z01 * (1.0 - fx) + z11 * fx) * fy);
        }
    }
    at(a.round() as i64, b.round() as i64)
}

/// Our depth product with every map's levels replaced by the reference's; the valid samples at
/// level 0, their mean support, and the share with no supporting neighbour by our count.
fn reference_depth(
    h: &StageHarness,
    r: &Reference,
    ours: ContentHash,
    image_camera: &BTreeMap<u64, u32>,
) -> Result<(ContentHash, u64, [f64; 2]), String> {
    let store = h.engine().project().store();
    let scope = TempScope::new("bench", "same-input").map_err(err)?;
    let p = read_product(store, &ours).map_err(err)?;
    let mut content = p.content.clone();
    let mut items: ItemManifest = p.items.clone();
    let mut total = 0u64;
    let mut maps = BTreeMap::new();
    for (image, hash) in &p.maps {
        let camera = image_camera.get(&image.0).ok_or("a map of an image with no reference camera")?;
        let mut map = DepthMap::decode(hash, &store.get(hash, &budget()).map_err(err)?).map_err(err)?;
        for k in 0..map.levels.len() as u32 {
            // A level the reference does not keep stays empty.
            let level = match r.maps.get(&(*camera, k)) {
                Some(reference) => level_from(&map, k, &resample(&map, k, reference)?),
                None => DepthLevel::empty(map.levels[k as usize].width, map.levels[k as usize].height),
            };
            map.levels[k as usize] = level;
        }
        maps.insert(image.0, map);
    }
    // The confidence by our definition, from the reference's own depths.
    let support: BTreeMap<u64, Vec<u8>> =
        maps.iter().map(|(image, map)| (*image, support_of(map, &maps))).collect();
    let (mut sum, mut n, mut alone) = (0u64, 0u64, 0u64);
    for s in support.values().flatten().filter(|s| **s > 0) {
        sum += u64::from(*s);
        n += 1;
        alone += u64::from(*s == 1);
    }
    for (image, _) in &p.maps {
        let mut map = maps.remove(&image.0).ok_or("a map converted twice")?;
        set_confidence(&mut map, &support[&image.0]);
        let valid = map.levels[0].valid.iter().filter(|v| **v).count() as u64;
        total += valid;
        let params = parallaxcraft_mvs::DepthParams::from_canonical(&map.header.params).map_err(err)?;
        let (partition, footprints) = parallaxcraft_mvs::filter::footprint_summary(
            &map.header.work_volume,
            &map.levels[0],
            &map.header.view,
            &map.header.camera,
            map.header.size_level,
            &params,
        );
        map.header.valid = valid;
        map.header.partition = Some(partition);
        map.header.footprints = footprints;
        map.header.outcome =
            if valid > 0 { MapOutcome::Depth } else { MapOutcome::Empty { reason: "no_support".into() } };
        let new = store.put(&scope, &map.encode().map_err(err)?.1, NameRule::Container).map_err(err)?.name;
        let role = format!("map:{}", image.0);
        for pl in content.payloads.iter_mut().filter(|pl| pl.role == role) {
            pl.hash = new;
        }
        for e in items.items.iter_mut().filter(|e| e.image.image == *image) {
            let in_view = map.view_mask.iter().filter(|m| **m).count() as u64;
            e.outcome = if valid > 0 {
                ItemOutcome::Depth { valid, in_view }
            } else {
                ItemOutcome::Empty { reason: "no_support".into() }
            };
        }
    }
    let items_hash = put_json(store, &scope, "c05.items", &items, &Names::NONE).map_err(err)?;
    for pl in content.payloads.iter_mut().filter(|pl| pl.role == "items") {
        pl.hash = items_hash;
    }
    content.normalise();
    let header = h.put(&content.encode().map_err(err)?.1, NameRule::Container).map_err(err)?;
    Ok((header, total, [sum as f64 / n.max(1) as f64, alone as f64 / n.max(1) as f64]))
}

/// The support of each level-0 sample of `map`: 1 (the image) plus the planned neighbours whose
/// depth at the sample's place agrees within 0.5 % (the nearest pixel of their level 0), at most
/// 255: the confidence of our filter, counted on the reference's depths.
fn support_of(map: &DepthMap, maps: &BTreeMap<u64, DepthMap>) -> Vec<u8> {
    let level = &map.levels[0];
    let v = &map.header.view;
    let w = level.width as usize;
    let others: Vec<&DepthMap> = map.header.neighbours.iter().filter_map(|n| maps.get(&n.image.0)).collect();
    (0..level.depth.len())
        .into_par_iter()
        .map(|i| {
            if !level.valid[i] {
                return 0;
            }
            let z = f64::from(level.depth[i]);
            let y = ((i / w) as f64 - v.cy) / v.fy;
            let x = ((i % w) as f64 - v.cx - v.skew * y) / v.fx;
            let world = v.pose.camera_to_scene(&Vector3::new(x * z, y * z, z));
            let mut count = 1u32;
            for o in &others {
                let (ov, ol) = (&o.header.view, &o.levels[0]);
                let q = ov.pose.scene_to_camera(&world);
                if q.z <= 0.0 {
                    continue;
                }
                let (qx, qy) = (q.x / q.z, q.y / q.z);
                let (u, vv) = ((ov.fx * qx + ov.skew * qy + ov.cx).round(), (ov.fy * qy + ov.cy).round());
                if u < 0.0 || vv < 0.0 || u >= f64::from(ol.width) || vv >= f64::from(ol.height) {
                    continue;
                }
                let j = vv as usize * ol.width as usize + u as usize;
                if ol.valid[j] && (f64::from(ol.depth[j]) - q.z).abs() <= 0.005 * q.z {
                    count += 1;
                }
            }
            count.min(255) as u8
        })
        .collect()
}

/// Sets the confidence of every level: level 0 from `support`, a reduced level the smallest of
/// the valid level-0 samples of its block (a reduced pixel keeps the smallest of its group).
fn set_confidence(map: &mut DepthMap, support: &[u8]) {
    let (w0, h0) = (map.levels[0].width as usize, map.levels[0].height as usize);
    for k in 0..map.levels.len() {
        let s = 1usize << k;
        let l = &mut map.levels[k];
        let w = l.width as usize;
        for i in 0..l.depth.len() {
            if !l.valid[i] {
                continue;
            }
            let (x, y) = ((i % w) * s, (i / w) * s);
            let mut c = u8::MAX;
            for yy in y..(y + s).min(h0) {
                for xx in x..(x + s).min(w0) {
                    let j = yy * w0 + xx;
                    if support[j] > 0 {
                        c = c.min(support[j]);
                    }
                }
            }
            // The reference kept the sample, so its own vote found support: at least 2 (a stored
            // map of ours holds no kept sample with less). The share our count found none for is
            // reported.
            l.confidence[i] = if c == u8::MAX { 2 } else { c.max(2) };
        }
    }
}

/// A level from sampled depths: normals from the depth's gradient (central differences over two
/// pixels each side where both are valid and within 5 % of the centre, then over one, then one
/// side), facing the camera; confidence 2 until [`set_confidence`].
fn level_from(map: &DepthMap, k: u32, z: &[Option<f64>]) -> DepthLevel {
    let old = &map.levels[k as usize];
    let (w, h) = (old.width as usize, old.height as usize);
    let v = &map.header.view;
    let s = f64::from(1u32 << k);
    let (fx, fy) = (v.fx / s, v.fy / s);
    let (cx, cy) = ((v.cx + 0.5) / s - 0.5, (v.cy + 0.5) / s - 0.5);
    let point = |i: usize| -> Option<Vector3<f64>> {
        let d = z[i]?;
        Some(Vector3::new(((i % w) as f64 - cx) / fx * d, ((i / w) as f64 - cy) / fy * d, d))
    };
    let mask_w = map.levels[0].width as usize;
    let mut level = DepthLevel::empty(old.width, old.height);
    for i in 0..w * h {
        let Some(c) = point(i) else { continue };
        // Only where the view has image data (the mask is at the chosen size).
        let (mx, my) = ((i % w) << k, (i / w) << k);
        if !map.view_mask.get(my * mask_w + mx).copied().unwrap_or(false) {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let near = |j: Option<usize>| j.and_then(point).filter(|p| (p.z - c.z).abs() <= 0.05 * c.z);
        let step = |back: Option<usize>, ahead: Option<usize>| match (near(back), near(ahead)) {
            (Some(a), Some(b)) => Some(b - a),
            _ => None,
        };
        let one_side = |back: Option<usize>, ahead: Option<usize>| match (near(back), near(ahead)) {
            (Some(a), None) => Some(c - a),
            (None, Some(b)) => Some(b - c),
            _ => None,
        };
        let (l2, r2) = ((x >= 2).then(|| i - 2), (x + 2 < w).then_some(i + 2));
        let (l1, r1) = ((x >= 1).then(|| i - 1), (x + 1 < w).then_some(i + 1));
        let (u2, d2) = ((y >= 2).then(|| i - 2 * w), (y + 2 < h).then_some(i + 2 * w));
        let (u1, d1) = ((y >= 1).then(|| i - w), (y + 1 < h).then_some(i + w));
        let dx = step(l2, r2).or_else(|| step(l1, r1)).or_else(|| one_side(l1, r1));
        let dy = step(u2, d2).or_else(|| step(u1, d1)).or_else(|| one_side(u1, d1));
        let n = match (dx, dy) {
            (Some(a), Some(b)) => a.cross(&b).try_normalize(1e-12),
            _ => None,
        };
        let n = n.unwrap_or_else(|| -c.normalize());
        let n = if n.dot(&c) > 0.0 { -n } else { n };
        level.depth[i] = c.z as f32;
        level.normal[i] = encode_normal([n.x, n.y, n.z]);
        level.confidence[i] = 2;
        level.valid[i] = true;
    }
    level
}

/// C6 measures: points, points per valid sample, the cell, distances to the reference's cloud.
fn c06_measure(
    h: &StageHarness,
    r: &Reference,
    rmesh: &measure::Mesh,
    cloud: ContentHash,
    valid: u64,
    secs: f64,
    row: &mut Row,
) -> Result<(), String> {
    let store = h.engine().project().store();
    let product = c06_dense_cloud::read_dense_cloud(store, &cloud).map_err(err)?;
    let mut points = Vec::new();
    let mut support = Vec::new();
    for b in &product.refs.blocks {
        let block = c06_dense_cloud::read_block(store, b).map_err(err)?;
        for p in (0..block.len()).filter_map(|i| block.point(i)) {
            points.push(p.position);
            support.push(p.support);
        }
    }
    row.seconds = Some(secs);
    let reference: Vec<[f64; 3]> = r.cloud.positions.clone();
    let ref_class: Vec<u8> = r.cloud.class.clone().unwrap_or_default();
    let used: Vec<[f64; 3]> =
        reference.iter().zip(&ref_class).filter(|(_, c)| **c != 7).map(|(p, _)| *p).collect();
    row.ours.insert("points".into(), points.len() as f64);
    row.reference.insert("points".into(), reference.len() as f64);
    row.reference.insert("points_confidence_2_up".into(), used.len() as f64);
    row.ours.insert("points_per_valid_sample".into(), points.len() as f64 / valid.max(1) as f64);
    row.reference.insert("points_per_valid_sample".into(), reference.len() as f64 / valid.max(1) as f64);
    row.ours.insert("cell".into(), product.header.spacing);
    let cell = r.cell;
    row.reference.insert("cell".into(), cell);
    let theirs = measure::Points::new(reference.iter().copied(), 2.0 * cell);
    let d: Vec<Option<f64>> = points.par_iter().step_by(4).map(|p| theirs.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "to_reference_cells", measure::spread(&d, cell, 2.0));
    let mine = measure::Points::new(points.iter().copied(), 2.0 * cell);
    let d: Vec<Option<f64>> = used.par_iter().step_by(8).map(|p| mine.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "reference_covered_cells", measure::spread(&d, cell, 2.0));
    // Both clouds to the reference's surface (the reference's own cloud: a check of the reader).
    let d: Vec<Option<f64>> = points.par_iter().step_by(4).map(|p| rmesh.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "to_reference_mesh_cells", measure::spread(&d, cell, 2.0));
    let d: Vec<Option<f64>> =
        reference.par_iter().step_by(8).map(|p| rmesh.nearest(*p, 10.0 * cell)).collect();
    let s = measure::spread(&d, cell, 2.0);
    row.reference.insert("to_reference_mesh_cells_median".into(), s.median);
    row.reference.insert("to_reference_mesh_cells_p90".into(), s.p90);
    row.reference.insert("to_reference_mesh_cells_within_2".into(), s.within);
    // The part used downstream: ours of support 2 or more, the reference's of confidence 2 or
    // more (its class split).
    let two: Vec<[f64; 3]> = points.iter().zip(&support).filter(|(_, s)| **s >= 2).map(|(p, _)| *p).collect();
    row.ours.insert("points_support_2_up".into(), two.len() as f64);
    let d: Vec<Option<f64>> = two.par_iter().step_by(4).map(|p| rmesh.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "support_2_up_to_reference_mesh_cells", measure::spread(&d, cell, 2.0));
    let d: Vec<Option<f64>> = used.par_iter().step_by(8).map(|p| rmesh.nearest(*p, 10.0 * cell)).collect();
    let s = measure::spread(&d, cell, 2.0);
    row.reference.insert("support_2_up_to_reference_mesh_cells_median".into(), s.median);
    row.reference.insert("support_2_up_to_reference_mesh_cells_p90".into(), s.p90);
    row.reference.insert("support_2_up_to_reference_mesh_cells_within_2".into(), s.within);
    let d: Vec<Option<f64>> =
        reference.par_iter().step_by(8).map(|p| mine.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "reference_all_covered_cells", measure::spread(&d, cell, 2.0));
    let mine2 = measure::Points::new(two.iter().copied(), 2.0 * cell);
    let d: Vec<Option<f64>> = used.par_iter().step_by(8).map(|p| mine2.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "reference_covered_by_support_2_up_cells", measure::spread(&d, cell, 2.0));
    // Points floating far from the scene (pxc-fkfz): the share beyond twice the median distance
    // from the centre of the reference's used cloud, of ours of support 2 or more (the exported
    // part) and of the reference's used points.
    if !used.is_empty() {
        let n = used.len() as f64;
        let c = used.iter().fold([0.0; 3], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n, a[2] + p[2] / n]);
        row.ours.insert("support_2_up_far_from_centre_share".into(), far_share(&two, c));
        row.reference.insert("support_2_up_far_from_centre_share".into(), far_share(&used, c));
    }
    for (k, v) in [
        ("samples", product.header.counts.samples),
        ("groups", product.header.counts.groups),
        ("unsupported", product.header.counts.rejected_unsupported),
        ("inseparable", product.header.counts.rejected_inseparable),
        ("outside", product.header.counts.rejected_outside),
        ("thinned", product.header.counts.thinned),
        ("uncoloured", product.header.counts.uncoloured),
        ("seen_through", product.header.counts.seen_through),
    ] {
        row.ours.insert(format!("count_{k}"), v as f64);
    }
    Ok(())
}

/// The share of `points` farther from `c` than twice their median distance from it.
fn far_share(points: &[[f64; 3]], c: [f64; 3]) -> f64 {
    let mut r: Vec<f64> = points
        .iter()
        .map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt())
        .collect();
    if r.is_empty() {
        return 0.0;
    }
    r.sort_by(f64::total_cmp);
    let median = r[r.len() / 2];
    r.iter().filter(|d| **d > 2.0 * median).count() as f64 / r.len() as f64
}

/// A spread's values; none for a quantile past the reach of the queries (JSON has no infinity:
/// the record could not be read again).
fn put_spread(row: &mut Row, name: &str, s: Spread) {
    for (key, value) in [("median", s.median), ("p90", s.p90), ("within_2", s.within)] {
        if value.is_finite() {
            row.ours.insert(format!("{name}_{key}"), value);
        }
    }
}

/// Points spread over each surface for the C8 measures by area: a share of them is exact to
/// about 0.001.
const EVEN_POINTS: usize = 500_000;

/// C8 measures: faces, parts, area; accuracy (our surface to the reference mesh) and
/// completeness (the reference's surface to ours), each by vertex and by area, in reference
/// cells.
fn c08_measure(
    h: &StageHarness,
    r: &Reference,
    theirs: &measure::Mesh,
    surface: ContentHash,
    secs: f64,
    maps: &[(&str, ContentHash)],
    row: &mut Row,
) -> Result<(), String> {
    let ties = tie_ruler::ties(&r.chunk, &r.ties);
    c08_measure_mesh(h, &r.model.mesh, r.cell, theirs, &ties, surface, secs, maps, row)?;
    c08_cloud_fit(h, r, theirs, surface, row)
}

/// The reference's own cloud (every point not classed noise, 7; an even eighth of them) against both meshes,
/// where it was read: a second ruler from the same maps (pxc-118o). Against the reference mesh
/// alone the bar of 2 cells means more on one set than another: on phone-28 the reference's cloud
/// lies 0.96 within 2 cells of its own mesh, on gopro-415 0.61, so the shares of our vertices
/// near the reference mesh are read beside how near the reference's cloud is to each mesh.
fn c08_cloud_fit(
    h: &StageHarness,
    r: &Reference,
    theirs: &measure::Mesh,
    surface: ContentHash,
    row: &mut Row,
) -> Result<(), String> {
    if r.cloud.positions.is_empty() {
        return Ok(());
    }
    let cell = r.cell;
    let class = r.cloud.class.as_deref().unwrap_or_default();
    let used: Vec<[f64; 3]> = r
        .cloud
        .positions
        .iter()
        .enumerate()
        .filter(|(k, _)| class.get(*k).is_none_or(|c| *c != 7))
        .map(|(_, p)| *p)
        .step_by(8)
        .collect();
    let store = h.engine().project().store();
    let p = c08_mesh::read_surface(store, &surface).map_err(err)?;
    let mine = measure::Mesh::new(&p.surface.positions, &p.surface.faces, 4.0 * cell);
    let d: Vec<Option<f64>> = used.par_iter().map(|q| mine.nearest(*q, 10.0 * cell)).collect();
    put_spread(row, "reference_cloud_to_mesh_cells", measure::spread(&d, cell, 2.0));
    let d: Vec<Option<f64>> = used.par_iter().map(|q| theirs.nearest(*q, 10.0 * cell)).collect();
    let s = measure::spread(&d, cell, 2.0);
    for (key, value) in [("median", s.median), ("p90", s.p90), ("within_2", s.within)] {
        if value.is_finite() {
            row.reference.insert(format!("reference_cloud_to_mesh_cells_{key}"), value);
        }
    }
    Ok(())
}

/// The C8 measures against the reference mesh `rm` (`theirs`: its index), in its `cell`. `maps`:
/// the C5 products (named `reference` and `ours`) whose depth maps confirm or not the far parts
/// of either mesh ([`c08_confirm`]). `ties`: the reference's tie points, a ruler that neither mesh
/// made ([`tie_ruler`]; rows `ties_*`, and `ties_near_fixed_*` near the near-fixed part).
#[allow(clippy::too_many_arguments)]
fn c08_measure_mesh(
    h: &StageHarness,
    rm: &craft_psx::model::Mesh,
    cell: f64,
    theirs: &measure::Mesh,
    ties: &[tie_ruler::Tie],
    surface: ContentHash,
    secs: f64,
    maps: &[(&str, ContentHash)],
    row: &mut Row,
) -> Result<(), String> {
    let store = h.engine().project().store();
    let p = c08_mesh::read_surface(store, &surface).map_err(err)?;
    let m = &p.surface;
    row.seconds = Some(secs);
    let rpos: Vec<[f64; 3]> = rm.positions.iter().map(|p| p.map(f64::from)).collect();
    row.ours.insert("faces".into(), m.faces.len() as f64);
    row.reference.insert("faces".into(), rm.faces.len() as f64);
    for (side, faces) in [(&mut row.ours, &m.faces), (&mut row.reference, &rm.faces)] {
        let sizes = measure::part_sizes(faces);
        side.insert("parts".into(), sizes.len() as f64);
        side.insert(
            "largest_part_share".into(),
            sizes.first().map_or(0.0, |n| *n as f64 / faces.len() as f64),
        );
    }
    row.ours.insert("area".into(), measure::area(&m.positions, &m.faces));
    row.reference.insert("area".into(), measure::area(&rpos, &rm.faces));
    row.ours.insert("threshold".into(), f64::from(m.header.threshold));
    row.ours.insert("voxel".into(), m.header.resolution);
    row.reference.insert("cell".into(), cell);
    let accuracy: Vec<Option<f64>> =
        m.positions.par_iter().map(|p| theirs.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "accuracy_cells", measure::spread(&accuracy, cell, 2.0));
    let mine = measure::Mesh::new(&m.positions, &m.faces, 4.0 * cell);
    let completeness: Vec<Option<f64>> = rpos.par_iter().map(|p| mine.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "completeness_cells", measure::spread(&completeness, cell, 2.0));
    // The same by area: points spread evenly over each surface. The vertex shares above weigh the
    // parts that a mesh cuts finely more, so they move with the detail reduction.
    let by_area = |pos: &[[f64; 3]], faces: &[[u32; 3]], other: &measure::Mesh| {
        let points = measure::even_points(pos, faces, EVEN_POINTS);
        let d: Vec<Option<f64>> = points.par_iter().map(|p| other.nearest(*p, 10.0 * cell)).collect();
        (points, d)
    };
    let (accuracy_points, accuracy_area) = by_area(&m.positions, &m.faces, theirs);
    put_spread(row, "accuracy_by_area", measure::spread(&accuracy_area, cell, 2.0));
    let (completeness_points, completeness_area) = by_area(&rpos, &rm.faces, &mine);
    put_spread(row, "completeness_by_area", measure::spread(&completeness_area, cell, 2.0));
    // The far parts of each, by whether the depth maps hold surface there (pxc-t7lm), and where
    // the reference's near maps fixed its mesh (pxc-uw0i).
    let near = c08_confirm(
        h.engine().project().store(),
        cell,
        maps,
        [
            ("accuracy_cells", &m.positions, &accuracy),
            ("completeness_cells", &rpos, &completeness),
            ("accuracy_by_area", &accuracy_points, &accuracy_area),
            ("completeness_by_area", &completeness_points, &completeness_area),
        ],
        &completeness_points,
        row,
    )?;
    let judged = tie_ruler::judge(ties, &mine, theirs, cell);
    tie_ruler::put("ties", &judged, cell, row);
    if let Some(near) = near {
        let reach = NEAR_FIXED_REACH_CELLS * cell;
        let anchors = near_anchors(&completeness_points, &near, reach);
        let part: Vec<tie_ruler::Judged> =
            judged.iter().filter(|j| anchors.nearest(j.x.into(), reach).is_some()).copied().collect();
        tie_ruler::put("ties_near_fixed", &part, cell, row);
        c08_near_split(
            cell,
            (&completeness_points, &near, &completeness_area),
            (&accuracy_points, &accuracy_area),
            row,
        );
    }
    // Where the surface goes: the voxel states, and the candidate patches before the threshold
    // and the topology check (every patch that passed the geometric rule).
    for (key, value) in p.content.usable.iter().filter(|(k, _)| k.starts_with("diag_voxels_")) {
        if let Ok(v) = value.parse::<f64>() {
            row.ours.insert(key.trim_start_matches("diag_").into(), v);
        }
    }
    let candidates = p.candidates.ok_or_else(|| err("a height field has no candidate patches"))?;
    let c = c08_mesh::read_whole_candidates(store, &candidates).map_err(err)?;
    row.ours.insert("candidate_patches".into(), c.patches.len() as f64);
    row.ours.insert("candidate_rejected".into(), c.header.rejected as f64);
    row.ours.insert("candidate_area".into(), measure::area(&c.positions, &c.triangles));
    let all = measure::Mesh::new(&c.positions, &c.triangles, 4.0 * cell);
    let d: Vec<Option<f64>> = rpos.par_iter().map(|p| all.nearest(*p, 10.0 * cell)).collect();
    put_spread(row, "candidate_completeness_cells", measure::spread(&d, cell, 2.0));
    Ok(())
}

/// One measure of [`c08_confirm`]: its name, the points and their distances to the other mesh.
type Measured4<'a> = (&'a str, &'a [[f64; 3]], &'a [Option<f64>]);

/// The far parts of both meshes split by the depth maps (bead pxc-t7lm): the reference's mesh is
/// not truth, so a part of ours that is not near it may still be surface that maps hold, and a
/// part of its mesh that is not near ours may be surface that no map holds. `sets`: for each
/// measure (`accuracy_cells`, `completeness_cells`, `accuracy_by_area`, `completeness_by_area`)
/// the points measured and their distance to the other mesh. Far is beyond 2 cells (or no surface
/// within the search). Per measure and input of `maps`, `<measure>_far_confirmed_<input>` and
/// `<measure>_far_unconfirmed_<input>` are shares of all the points of the measure; the two add
/// up to its far share, `<measure>_far`. Returns which of `near` (the even points of the reference
/// mesh) the near maps of input `reference` fixed: held by at least [`confirm::CONFIRM_MAPS`] of
/// its maps at a depth below [`confirm::NEAR_DEPTH_OVER_BASELINE`] times the map's baseline (none
/// without that input). The same pass over each input's maps counts both.
fn c08_confirm(
    store: &dyn ArtifactStore,
    cell: f64,
    maps: &[(&str, ContentHash)],
    sets: [Measured4; 4],
    near: &[[f64; 3]],
    row: &mut Row,
) -> Result<Option<Vec<bool>>, String> {
    let far = |d: &Option<f64>| !d.is_some_and(|d| d / cell <= 2.0);
    let mut points = Vec::new();
    let mut ends = Vec::new();
    for (_, p, d) in &sets {
        points.extend(p.iter().zip(d.iter()).filter(|(_, d)| far(d)).map(|(p, _)| *p));
        ends.push(points.len());
    }
    for (key, p, d) in &sets {
        row.ours
            .insert(format!("{key}_far"), d.iter().filter(|d| far(d)).count() as f64 / p.len().max(1) as f64);
    }
    let mut fixed = None;
    for (input, product) in maps {
        let reference = *input == "reference";
        let mut count_sets = vec![(points.as_slice(), f64::INFINITY)];
        if reference {
            count_sets.push((near, confirm::NEAR_DEPTH_OVER_BASELINE));
        }
        let mut counts =
            confirm::counts(store, &confirm::map_hashes(store, product)?, &count_sets)?.into_iter();
        let far_counts = counts.next().unwrap_or_default();
        if reference {
            fixed = counts.next().map(|c| c.into_iter().map(|k| k >= confirm::CONFIRM_MAPS).collect());
        }
        let mut start = 0;
        for ((key, p, _), end) in sets.iter().zip(&ends) {
            let n = p.len().max(1) as f64;
            let confirmed = far_counts[start..*end].iter().filter(|k| **k >= confirm::CONFIRM_MAPS).count();
            row.ours.insert(format!("{key}_far_confirmed_{input}"), confirmed as f64 / n);
            row.ours.insert(format!("{key}_far_unconfirmed_{input}"), ((end - start) - confirmed) as f64 / n);
            start = *end;
        }
    }
    Ok(fixed)
}

/// Reference cells within which a point of a surface lies in the near-fixed part: a near-fixed
/// even point of the reference mesh that near (the 6sm8 kit's voxel of 16 cells; voxels of 48
/// gave the same sign). The even points of the reference mesh lie about 12 cells apart on
/// gopro-415.
const NEAR_FIXED_REACH_CELLS: f64 = 16.0;

/// The near-fixed even points of the reference mesh, for queries within `reach`.
fn near_anchors(points: &[[f64; 3]], fixed: &[bool], reach: f64) -> measure::Points {
    measure::Points::new(points.iter().zip(fixed).filter(|(_, f)| **f).map(|(p, _)| *p), reach)
}

/// The measures by area split by where the reference's near maps fixed its mesh (pxc-uw0i). On a
/// set like gopro-415 the reference mesh at long range is the average of the reference's own far
/// maps, so a surface from those maps agrees with it by construction: there the 2 cells are no
/// fair bar. `reference`: the even points of the reference mesh, whether near maps fixed each
/// ([`c08_confirm`]) and their distances to our surface; `ours`: the even points of our surface and
/// their distances to the reference mesh. A point of ours takes its class by place, never by its
/// own depth or distance: near-fixed when a near-fixed point of the reference lies within
/// [`NEAR_FIXED_REACH_CELLS`]. Rows: `near_fixed_area_share` (of each surface: ours and the
/// reference's), `accuracy_by_area_near_fixed_*` and `completeness_by_area_near_fixed_*`, and for
/// the rest, where the reference mesh was made from its far maps,
/// `accuracy_by_area_far_made_agreement_*` and `completeness_by_area_far_made_agreement_*`:
/// agreement with those maps' mesh, not accuracy.
///
/// The near-fixed part is no truth either where few near maps fixed it (pxc-l0zq): there the
/// reference mesh is close to the fusion of those few maps of the reference's, so C8 on its maps
/// shares their errors. Against the board of `phone-42-checker` (`checker_truth.rs`), C8 on 2 of
/// our maps lies within 2 cells of the board on 0.865 of its area, on the same 2 maps of the
/// reference's 0.710; on all maps 0.888 / 0.868, while the reference mesh scores them 0.915 /
/// 0.975. So the gopro-415 near-fixed gap at 2 near maps (ours 0.642 against 0.771, pxc-w6uk)
/// is the ruler's, not a sign that our depths are worse there. The reference's tie points, which
/// neither surface made, say the same of the whole near-fixed part of gopro-415 (pxc-4qct): within
/// 2 cells of them lie the reference mesh 0.675, ours 0.666 and our C8 on the reference's maps
/// 0.642, while agreement with the reference mesh gives the last two 0.814 and 0.881. Judge a
/// change here by the `ties_near_fixed_*` rows ([`tie_ruler`]) beside these.
fn c08_near_split(
    cell: f64,
    (rpoints, fixed, rdist): (&[[f64; 3]], &[bool], &[Option<f64>]),
    (points, dist): (&[[f64; 3]], &[Option<f64>]),
    row: &mut Row,
) {
    let reach = NEAR_FIXED_REACH_CELLS * cell;
    let anchors = near_anchors(rpoints, fixed, reach);
    let ours: Vec<bool> = points.par_iter().map(|p| anchors.nearest(*p, reach).is_some()).collect();
    for (name, class, d, side) in
        [("accuracy_by_area", &ours[..], dist, true), ("completeness_by_area", fixed, rdist, false)]
    {
        let share = class.iter().filter(|f| **f).count() as f64 / class.len().max(1) as f64;
        let values = if side { &mut row.ours } else { &mut row.reference };
        values.insert("near_fixed_area_share".into(), share);
        let part = |want: bool| -> Vec<Option<f64>> {
            class.iter().zip(d).filter(|(f, _)| **f == want).map(|(_, d)| *d).collect()
        };
        put_spread(row, &format!("{name}_near_fixed"), measure::spread(&part(true), cell, 2.0));
        put_spread(row, &format!("{name}_far_made_agreement"), measure::spread(&part(false), cell, 2.0));
    }
}

/// C8 alone on a project that a run with [`Options::through_c08`] kept: the rows of C8 on the
/// reference's depth maps (`depth`, the run's snapshot) at each threshold, measured against the
/// reference mesh. A trial of the method's values runs C8 again here in seconds; the volume and
/// candidates of a value set already run come from the project's task cache.
pub fn c08_replay(
    reference: &Path,
    work: &Path,
    depth: ContentHash,
    thresholds: &[&str],
    gpu: parallaxcraft_gpu::GpuSetting,
) -> Result<Report, String> {
    let mut report = Report { format: FORMAT, ..Report::default() };
    let dir = Dir(reference.to_path_buf());
    let l = Limits::LARGE;
    let (chunk, frame) = craft_psx::chunk::first_frame(&dir, &l).map_err(err)?;
    let model = craft_psx::model::read(&dir, &frame, &l).map_err(err)?.ok_or("no surface")?;
    let ortho = craft_psx::ortho::index(&dir, &frame, &l).map_err(err)?.ok_or("no orthomosaic")?;
    let cell = reference_cell(&chunk, &ortho);
    let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let mut h = StageHarness::open(work, slots).map_err(err)?;
    h.engine_mut().set_gpu_in_threads(Some(gpu.clone()));
    report.execution = format!("stage harness, {slots} slots, gpu {gpu:?}, C8 replay");
    report.snapshots.insert("depth".into(), depth.to_string());
    let rpos: Vec<[f64; 3]> = model.mesh.positions.iter().map(|p| p.map(f64::from)).collect();
    let rmesh = measure::Mesh::new(&rpos, &model.mesh.faces, 4.0 * cell);
    let ties = craft_psx::tie::read(&dir, &frame, &l)
        .map_err(err)?
        .map_or_else(Vec::new, |t| tie_ruler::ties(&chunk, &t));
    for threshold in thresholds {
        let mut row = Row {
            stage: format!("c08 threshold {threshold}"),
            input: "reference depth maps".into(),
            ..Row::default()
        };
        match timed(|| h.run_with_params("c08", &[("c05", depth)], &[("threshold", threshold)]).map_err(err))
            .and_then(|(s, t)| Ok((published(&s, "c08")?, t)))
        {
            Ok((made, secs)) => c08_measure_mesh(
                &h,
                &model.mesh,
                cell,
                &rmesh,
                &ties,
                made,
                secs,
                &[("reference", depth)],
                &mut row,
            )?,
            Err(e) => row.notes.push(e),
        }
        report.rows.push(row);
    }
    Ok(report)
}

/// The inputs of [`replay`]: the reference's depth maps, and our C5 maps of the reference's
/// orientation (the snapshot names of a `prepare` run, and the row inputs).
pub const REPLAY_INPUTS: [(&str, &str, &str); 2] =
    [("reference", "depth", "reference depth maps"), ("ours", "ours", "our depth maps")];

/// What a [`replay`] does with each input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayPart {
    /// Runs the stage and measures its product.
    Both,
    /// Runs the stage only (the GPU part of a large set) and keeps what it made in the project
    /// ([`RunMark`]), for a later [`ReplayPart::Judge`].
    Run,
    /// Measures what an earlier run made, without running the stage: the product of job `job`
    /// in the project when given, else the one the last [`ReplayPart::Run`] of the input kept.
    Judge { job: Option<u64> },
}

/// What a run of one input made, kept in the project folder (`measure-runs/<stage>-<input>.json`)
/// as soon as the run ends, so that the product is judged later or by another process (pxc-etub).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunMark {
    pub job: u64,
    pub product: String,
    pub seconds: f64,
    /// The stage's statistics (`stat <name>`).
    pub stats: BTreeMap<String, f64>,
    pub params: Vec<(String, String)>,
    /// The run's resolved settings ([`run_settings`]).
    #[serde(default)]
    pub settings: BTreeMap<String, String>,
}

fn mark_path(work: &Path, stage: &str, input: &str) -> PathBuf {
    work.join("measure-runs").join(format!("{stage}-{input}.json"))
}

/// The statistics of `stage` in a job: its steps' times, its GPU's use.
fn stage_stats(state: &JobState, stage: &str) -> BTreeMap<String, f64> {
    state
        .stage(stage)
        .map(|s| parallaxcraft_engine::gpu::stage_stats(state, &state.active_tasks(s).collect::<Vec<_>>()))
        .unwrap_or_default()
        .iter()
        .map(|(k, v)| (format!("stat {k}"), *v as f64))
        .collect()
}

/// How often a long run prints its progress line.
const PROGRESS_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// The progress line of a job: each stage with its tasks done of those planned so far, and the
/// time since the job started in this process.
pub fn progress_line(what: &str, state: &JobState, elapsed: f64) -> String {
    let stages: Vec<String> = state
        .stages
        .iter()
        .map(|s| {
            let (mut done, mut planned) = (0, 0);
            for t in state.active_tasks(s) {
                planned += 1;
                done += usize::from(t.closed());
            }
            let how = if s.end.is_some() {
                "ended"
            } else if s.reuse.is_some() {
                "reused"
            } else if !s.complete {
                "planning"
            } else {
                "running"
            };
            format!("{} {done}/{planned} tasks {how}", s.spec.id)
        })
        .collect();
    format!("{what}: job {}, {}, {elapsed:.0} s", state.job, stages.join(", "))
}

/// Prints a progress line of each job the harness runs, at most every [`PROGRESS_EVERY`], to
/// stderr: a person watching a run of hours knows how far it is.
pub fn watch_progress(h: &mut StageHarness, what: &str) {
    let what = what.to_string();
    let mut job = None;
    let mut started = Instant::now();
    let mut last: Option<Instant> = None;
    h.engine_mut().set_watch(Some(Box::new(move |state: &JobState| {
        if job != Some(state.job) {
            job = Some(state.job);
            started = Instant::now();
            last = Some(started);
            return;
        }
        if last.is_some_and(|l| l.elapsed() < PROGRESS_EVERY) {
            return;
        }
        last = Some(Instant::now());
        eprintln!("{}", progress_line(&what, state, started.elapsed().as_secs_f64()));
    })));
}

/// C6 or C8 alone (`stage`) on a project that a run with `only = "prepare"` kept (bead
/// pxc-n4or, `cargo xtask measure c6|c8`). It runs on each of `inputs` ([`REPLAY_INPUTS`] by
/// name) with the step parameters `params`, and each product is measured against the
/// reference's mesh and cloud: C6 as the C6 row and its one-ruler row, C8 as the C8 row.
/// `snapshots`: those of the prepare run. `part` says whether it runs, measures, or both
/// ([`ReplayPart`]). Each input's row goes to `done` as soon as that input ends, so a process
/// that dies later keeps it (pxc-etub).
#[allow(clippy::too_many_arguments)]
pub fn replay(
    reference: &Path,
    work: &Path,
    snapshots: &BTreeMap<String, String>,
    stage: &str,
    inputs: &[String],
    params: &[(String, String)],
    part: ReplayPart,
    done: &mut dyn FnMut(&Row),
) -> Result<Report, String> {
    use std::str::FromStr;

    if !matches!(stage, "c06" | "c08") {
        return Err(format!("no replay of stage {stage}: c06 or c08"));
    }
    if matches!(part, ReplayPart::Judge { job: Some(_) }) && inputs.len() != 1 {
        return Err("a judged job is of one input: name it".into());
    }
    let mut report = Report { format: FORMAT, snapshots: snapshots.clone(), ..Report::default() };
    let r = load(reference, &mut report, false, true)?;
    let hash = |k: &str| -> Result<ContentHash, String> {
        let text = snapshots.get(k).ok_or_else(|| format!("the kept project has no snapshot {k}"))?;
        ContentHash::from_str(text).map_err(err)
    };
    let frame = hash("frame")?;
    let slots = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let mut h = StageHarness::open(work, slots).map_err(err)?;
    h.engine_mut().set_gpu_in_threads(Some(parallaxcraft_gpu::GpuSetting::Auto));
    report.execution = format!("stage harness, {slots} slots, gpu auto, {stage} replay");
    let rmesh = whole_mesh(&r);
    let p: Vec<(&str, &str)> = params.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    for name in inputs {
        let (_, key, label) = REPLAY_INPUTS
            .iter()
            .find(|(n, ..)| n == name)
            .ok_or_else(|| format!("no input {name}: reference or ours"))?;
        let depth = hash(key)?;
        let mut row = Row { stage: format!("{stage} {name}"), input: (*label).into(), ..Row::default() };
        if !params.is_empty() {
            row.notes.push(format!("{params:?}"));
        }
        let made = match part {
            ReplayPart::Both | ReplayPart::Run => {
                watch_progress(&mut h, &format!("measure: {stage} {name}"));
                let run = timed(|| h.run_with_params(stage, &[("c05", depth)], &p).map_err(err));
                h.engine_mut().set_watch(None);
                if let Ok((state, _)) = &run {
                    row.ours.extend(stage_stats(state, stage));
                    row.settings = run_settings(&h, state, stage);
                }
                run.and_then(|(s, t)| {
                    let made = published(&s, stage)?;
                    let mark = RunMark {
                        job: s.job.0,
                        product: made.to_string(),
                        seconds: t,
                        stats: stage_stats(&s, stage),
                        params: params.to_vec(),
                        settings: run_settings(&h, &s, stage),
                    };
                    let file = mark_path(work, stage, name);
                    if let Some(dir) = file.parent() {
                        std::fs::create_dir_all(dir).map_err(err)?;
                    }
                    std::fs::write(&file, serde_json::to_vec_pretty(&mark).map_err(err)?).map_err(err)?;
                    Ok((made, Some(t)))
                })
            }
            ReplayPart::Judge { job: Some(job) } => {
                let state = h
                    .engine()
                    .coordinator()
                    .job(parallaxcraft_jobs::JobId(job))
                    .cloned()
                    .ok_or_else(|| format!("the project has no job {job}"));
                state.and_then(|s| {
                    row.ours.extend(stage_stats(&s, stage));
                    row.notes.push(format!("judged from job {job}; its time is not known here"));
                    Ok((published(&s, stage)?, None))
                })
            }
            ReplayPart::Judge { job: None } => {
                let file = mark_path(work, stage, name);
                std::fs::read(&file)
                    .map_err(|e| format!("{}: {e} (no kept run of {name}: run it first)", file.display()))
                    .and_then(|b| serde_json::from_slice::<RunMark>(&b).map_err(err))
                    .and_then(|m| {
                        if m.params != params {
                            row.notes.push(format!("the kept run had the parameters {:?}", m.params));
                        }
                        row.notes.push(format!("judged from job {}", m.job));
                        row.ours.extend(m.stats);
                        row.settings = m.settings;
                        Ok((ContentHash::from_str(&m.product).map_err(err)?, Some(m.seconds)))
                    })
            }
        };
        match made {
            Ok((made, secs)) if part == ReplayPart::Run => {
                row.seconds = secs;
                row.notes.push(format!("{stage} product {made}, not measured"));
            }
            Ok((made, secs)) if stage == "c06" => {
                let secs = secs.unwrap_or(f64::NAN);
                let valid: u64 = read_product(h.engine().project().store(), &depth)
                    .map_err(err)?
                    .items
                    .items
                    .iter()
                    .map(|e| if let ItemOutcome::Depth { valid, .. } = e.outcome { valid } else { 0 })
                    .sum();
                c06_measure(&h, &r, &rmesh, made, valid, secs, &mut row)?;
                let confirm = ConfirmMaps { reference: hash("depth")?, ours: hash("ours")? };
                let ruler = c06_ruler(&h, &r, made, frame, Some(confirm), secs)?;
                row.ours.extend(ruler.ours);
                row.reference.extend(ruler.reference);
                row.notes.extend(ruler.notes);
            }
            Ok((made, secs)) => {
                let maps = [("reference", hash("depth")?), ("ours", hash("ours")?)];
                c08_measure(&h, &r, &rmesh, made, secs.unwrap_or(f64::NAN), &maps, &mut row)?
            }
            Err(e) => row.notes.push(e),
        }
        if matches!(part, ReplayPart::Judge { job: Some(_) }) {
            row.seconds = None;
        }
        done(&row);
        report.rows.push(row);
    }
    Ok(report)
}

/// The C5 rows (the `c05` row and its one-ruler row) of a project that a run with `only =
/// "c05keep"` kept in `work`, from its report `kept`: our C5 ran there on the reference's
/// orientation, on the GPU, and this measures it on the CPU (bead pxc-f7gw: a set of hundreds of
/// photos is judged apart from its GPU run).
pub fn c05_judge(reference: &Path, work: &Path, kept: &Report) -> Result<Report, String> {
    use std::str::FromStr;

    let mut report = Report { format: FORMAT, snapshots: kept.snapshots.clone(), ..Report::default() };
    let r = load(reference, &mut report, true, false)?;
    let hash = |k: &str| -> Result<ContentHash, String> {
        let text = kept.snapshots.get(k).ok_or_else(|| format!("the kept project has no snapshot {k}"))?;
        ContentHash::from_str(text).map_err(err)
    };
    let run = kept.rows.iter().find(|r| r.stage == "c05 run").ok_or("the kept report has no row c05 run")?;
    let h = StageHarness::open(work, 1).map_err(err)?;
    let inventory = read_inventory(h.engine().project().store(), &hash("list")?).map_err(err)?;
    let (component, cameras) = component(&r, &inventory)?;
    let image_camera: BTreeMap<u64, u32> =
        cameras.iter().map(|(cam, k)| (component.images[*k as usize].0, *cam)).collect();
    let ours = hash("ours")?;
    report.rows.push(c05_row(&h, &r, ours, &image_camera, run.seconds.unwrap_or(f64::NAN))?);
    let stats: BTreeMap<String, u64> = run.ours.iter().map(|(k, v)| (k.clone(), *v as u64)).collect();
    report.rows.push(c05_ruler(&h, &r, ours, &image_camera, hash("frame")?, &stats)?);
    Ok(report)
}

/// Our C8 product with its mesh replaced by the reference's (its cameras and candidates kept),
/// published as the current surface.
fn swapped_surface(
    h: &mut StageHarness,
    surface: ContentHash,
    r: &Reference,
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
) -> Result<ContentHash, String> {
    let header = {
        let store = h.engine().project().store();
        let scope = TempScope::new("bench", "same-input").map_err(err)?;
        let p = c08_mesh::read_surface(store, &surface).map_err(err)?;
        let mut m = p.surface.clone();
        let n = positions.len();
        // The vertex map of the kept mesh back to the reference's, for the colours.
        let mut colour_of = BTreeMap::new();
        if let Some(c) = &r.model.mesh.colours {
            for (k, pos) in r.model.mesh.positions.iter().enumerate() {
                colour_of.insert(pos.map(f32::to_bits), c[k]);
            }
        }
        m.positions = positions.to_vec();
        m.ids = (0..n as u64).collect();
        m.faces = faces.to_vec();
        m.vertex_support = vec![2; n];
        m.face_support = vec![2; faces.len()];
        m.colours = Some(
            positions
                .iter()
                .map(|p| colour_of.get(&p.map(|v| (v as f32).to_bits())).copied().unwrap_or([128, 128, 128]))
                .collect(),
        );
        m.observed = Some(vec![true; n]);
        m.header.vertices = n as u64;
        m.header.faces = faces.len() as u64;
        m.header.topology.parts = measure::parts(faces) as u64;
        m.header.supported_area = measure::area(positions, faces);
        if let Some(c) = m.header.colour.as_mut() {
            c.observed = n as u64;
            c.not_observed = 0;
            c.not_observed_area = 0.0;
        }
        let hash = store.put(&scope, &m.encode().map_err(err)?.1, NameRule::Container).map_err(err)?.name;
        let mut content = p.content.clone();
        for pl in content.payloads.iter_mut().filter(|pl| pl.role == c08_mesh::ROLE_SURFACE) {
            pl.hash = hash;
        }
        content.normalise();
        h.put(&content.encode().map_err(err)?.1, NameRule::Container).map_err(err)?
    };
    publish_product_snapshot(h.engine_mut(), "surface", header, "same-input-surface").map_err(err)?;
    Ok(header)
}

/// C9 measures: faces against the budget, parts, the distance of the result's vertices to the
/// source mesh in mean source edges.
fn c09_measure(
    h: &StageHarness,
    dec: ContentHash,
    positions: &[[f64; 3]],
    faces: &[[u32; 3]],
    secs: f64,
    row: &mut Row,
) -> Result<(), String> {
    let store = h.engine().project().store();
    let p = c09_decimate::read_product(store, &dec).map_err(err)?;
    let m = &p.surface;
    row.seconds = Some(secs);
    row.ours.insert("faces".into(), m.faces.len() as f64);
    row.ours.insert("parts_before".into(), measure::parts(faces) as f64);
    row.ours.insert("parts_after".into(), measure::parts(&m.faces) as f64);
    let edge = measure::mean_edge(positions, faces);
    row.ours.insert("source_mean_edge".into(), edge);
    let source = measure::Mesh::new(positions, faces, 4.0 * edge);
    let d: Vec<Option<f64>> = m.positions.par_iter().map(|p| source.nearest(*p, 50.0 * edge)).collect();
    let s = measure::spread(&d, edge, 1.0);
    row.ours.insert("to_source_edges_median".into(), s.median);
    row.ours.insert("to_source_edges_p90".into(), s.p90);
    Ok(())
}

/// C10 measures: pixel size, size, covered area; the colour at each reference vertex that is the
/// highest in its reference pixel, in both mosaics; and when our raster has the reference's plane
/// (`same_plane`), per reference pixel (at our pixel nearest its centre) where both observed, the
/// colour and whether the same photo coloured it.
#[allow(clippy::too_many_arguments)]
fn c10_measure(
    h: &StageHarness,
    r: &Reference,
    raster: ContentHash,
    positions: &[[f64; 3]],
    image_camera: &BTreeMap<u64, u32>,
    same_plane: bool,
    secs: f64,
    row: &mut Row,
) -> Result<(), String> {
    let store = h.engine().project().store();
    let reader = c10_orthomosaic::open(store, &raster).map_err(err)?;
    let mf = &reader.manifest;
    row.seconds = Some(secs);
    let (w, hh) = (mf.grid.width, mf.grid.height);
    row.ours.insert("pixel".into(), mf.grid.pixel);
    row.ours.insert("width".into(), f64::from(w));
    row.ours.insert("height".into(), f64::from(hh));
    row.ours.insert("observed".into(), mf.counts.observed as f64);
    row.ours.insert("filled".into(), mf.counts.filled as f64);
    for (reason, n) in &mf.counts.empty {
        row.ours.insert(format!("empty_{reason}"), *n as f64);
    }
    row.ours.insert("covered_area".into(), mf.counts.observed as f64 * mf.grid.pixel * mf.grid.pixel);
    let o = &r.ortho;
    let [px, py] = o.pixel_size();
    row.reference.insert("pixel".into(), px);
    row.reference.insert("width".into(), f64::from(o.width));
    row.reference.insert("height".into(), f64::from(o.height));
    // The reference's full-resolution tiles.
    let l = Limits::LARGE;
    let mut tiles = BTreeMap::new();
    let mut sources = BTreeMap::new();
    let (mut covered, mut sourced) = (0u64, 0u64);
    for t in o.tiles.iter().filter(|t| t.level.is_none()) {
        let tile = craft_psx::ortho::read_tile(&r.dir, t, &l).map_err(err)?;
        covered += tile.covered.iter().filter(|c| **c).count() as u64;
        if let Some(s) = craft_psx::ortho::read_sources(&r.dir, t, &l).map_err(err)? {
            sourced += s.camera.iter().filter(|c| c.is_some()).count() as u64;
            sources.insert((t.x, t.y), s);
        }
        tiles.insert((t.x, t.y), tile);
    }
    row.reference.insert("observed".into(), sourced as f64);
    row.reference.insert("covered".into(), covered as f64);
    row.reference.insert("covered_area".into(), sourced as f64 * px * py);
    // Our level 0, whole.
    let rows = reader.read_rows(0, hh).map_err(err)?;
    let g = &mf.internal_geometry;
    let (c, rr, origin) = (Vector3::from(g.column_step), Vector3::from(g.row_step), Vector3::from(g.origin));
    // No chunk transform: the world frame is the internal one.
    let t = r.chunk.transform.unwrap_or(craft_psx::Similarity {
        rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        translation: [0.0; 3],
        scale: 1.0,
    });
    let rot = Matrix3::from_row_slice(&t.rotation);
    // The highest reference vertex in each reference pixel; where the mesh lies in the reference
    // grid (a check that the frames agree: the mesh fills the extent).
    let mut top: BTreeMap<(i64, i64), (f64, usize)> = BTreeMap::new();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for (k, p) in positions.iter().enumerate() {
        let wv = t.scale * (rot * Vector3::from(*p)) + Vector3::from(t.translation);
        for a in 0..2 {
            lo[a] = lo[a].min(wv[a]);
            hi[a] = hi[a].max(wv[a]);
        }
        let i = ((wv.x - o.extent[0]) / px - 0.5).round() as i64;
        let j = ((o.extent[1] - wv.y) / py - 0.5).round() as i64;
        let e = top.entry((i, j)).or_insert((f64::NEG_INFINITY, k));
        if wv.z > e.0 {
            *e = (wv.z, k);
        }
    }
    row.reference.insert("mesh_left_minus_extent".into(), lo[0] - o.extent[0]);
    row.reference.insert("mesh_right_minus_extent".into(), hi[0] - o.extent[2]);
    row.reference.insert("mesh_top_minus_extent".into(), hi[1] - o.extent[1]);
    row.reference.insert("mesh_bottom_minus_extent".into(), lo[1] - o.extent[3]);
    let mut diffs = Vec::new();
    for (&(i, j), &(_, k)) in &top {
        if i < 0 || j < 0 {
            continue;
        }
        let (tx, ty) = ((i / i64::from(o.tile_width)) as u32, (j / i64::from(o.tile_height)) as u32);
        let Some(tile) = tiles.get(&(tx, ty)) else { continue };
        let (x, y) = ((i % i64::from(o.tile_width)) as usize, (j % i64::from(o.tile_height)) as usize);
        if x >= tile.width as usize || y >= tile.height as usize || !tile.covered[y * tile.width as usize + x]
        {
            continue;
        }
        let ti = (y * tile.width as usize + x) * 3;
        let theirs = &tile.rgb[ti..ti + 3];
        let d = Vector3::from(positions[k]) - origin;
        let oi = (d.dot(&c) / c.norm_squared() - 0.5).round();
        let oj = (d.dot(&rr) / rr.norm_squared() - 0.5).round();
        if oi < 0.0 || oj < 0.0 || oi >= f64::from(w) || oj >= f64::from(hh) {
            continue;
        }
        let at = oj as usize * w as usize + oi as usize;
        if rows.state[at] != 2 {
            continue;
        }
        let ours = &rows.rgb[at * 3..at * 3 + 3];
        let diff: f64 = (0..3).map(|q| (f64::from(ours[q]) - f64::from(theirs[q])).abs()).sum::<f64>() / 3.0;
        diffs.push(diff);
    }
    diffs.sort_by(f64::total_cmp);
    let at =
        |q: f64| diffs.get(((diffs.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    row.ours.insert("colour_compared".into(), diffs.len() as f64);
    row.ours.insert("colour_diff_median".into(), at(0.5));
    row.ours.insert("colour_diff_p90".into(), at(0.9));
    if !same_plane {
        return Ok(());
    }

    // Per reference pixel: our pixel nearest its centre (the planes share their axes, so the
    // height drops out), where both observed: the colour, and the photo by its reference camera.
    let inv = rot.transpose();
    let mut per = PixelCompare::default();
    for ((tx, ty), s) in &sources {
        let tile = &tiles[&(*tx, *ty)];
        for y in 0..s.height as usize {
            for x in 0..s.width as usize {
                let k = y * s.width as usize + x;
                let Some(theirs) = s.camera[k] else { continue };
                let i = i64::from(*tx) * i64::from(o.tile_width) + x as i64;
                let j = i64::from(*ty) * i64::from(o.tile_height) + y as i64;
                let wv = Vector3::new(
                    o.extent[0] + (i as f64 + 0.5) * px,
                    o.extent[1] - (j as f64 + 0.5) * py,
                    0.0,
                );
                let d = inv * (wv - Vector3::from(t.translation)) / t.scale - origin;
                let oi = (d.dot(&c) / c.norm_squared() - 0.5).round();
                let oj = (d.dot(&rr) / rr.norm_squared() - 0.5).round();
                if oi < 0.0 || oj < 0.0 || oi >= f64::from(w) || oj >= f64::from(hh) {
                    per.theirs_only += 1;
                    continue;
                }
                let at = oj as usize * w as usize + oi as usize;
                if rows.state[at] != 2 {
                    per.theirs_only += 1;
                    continue;
                }
                per.both += 1;
                let ours = image_camera.get(&u64::from(rows.source[at])).copied();
                let same = ours == Some(theirs);
                per.same += u64::from(same);
                per.unmapped += u64::from(ours.is_none());
                let ti = k * 3;
                if tile.covered.get(k).copied().unwrap_or(false) {
                    let d: f64 = (0..3)
                        .map(|q| (f64::from(rows.rgb[at * 3 + q]) - f64::from(tile.rgb[ti + q])).abs())
                        .sum::<f64>()
                        / 3.0;
                    per.diffs.push(d);
                    if same {
                        per.same_diffs.push(d);
                    }
                }
            }
        }
    }
    per.diffs.sort_by(f64::total_cmp);
    per.same_diffs.sort_by(f64::total_cmp);
    let quantile =
        |v: &[f64], q: f64| v.get(((v.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    let at = |q: f64| quantile(&per.diffs, q);
    row.ours.insert("pixels_both_observed".into(), per.both as f64);
    row.ours.insert("pixels_reference_only".into(), per.theirs_only as f64);
    row.ours.insert("winner_same_share".into(), per.same as f64 / per.both.max(1) as f64);
    row.ours.insert("winner_unmapped".into(), per.unmapped as f64);
    row.ours.insert("pixel_colour_diff_median".into(), at(0.5));
    row.ours.insert("pixel_colour_diff_p90".into(), at(0.9));
    // Where both chose the same photo the difference is the sampling's; elsewhere it holds the
    // photos' own differences (exposure, view) too, which a choice of another photo brings.
    row.ours.insert("same_photo_colour_diff_median".into(), quantile(&per.same_diffs, 0.5));
    row.ours.insert("same_photo_colour_diff_p90".into(), quantile(&per.same_diffs, 0.9));
    Ok(())
}

/// The per-pixel comparison of two mosaics.
#[derive(Default)]
struct PixelCompare {
    both: u64,
    theirs_only: u64,
    same: u64,
    unmapped: u64,
    diffs: Vec<f64>,
    /// The colour differences where both chose the same photo: the sampling alone (pxc-fol5).
    same_diffs: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference rounds a level's size up where ours rounds down: the 1/8 level of the
    /// checker's 5712 x 4284 photos is 714 x 536 there, 714 x 535 here (pxc-l0zq: the checker's
    /// same-input project failed on it).
    #[test]
    fn reference_level_either_rounding() {
        assert_eq!(level_of(5712, 4284, 2856, 2142), Some(1));
        assert_eq!(level_of(5712, 4284, 714, 536), Some(3));
        assert_eq!(level_of(5712, 4284, 714, 535), Some(3));
        assert_eq!(level_of(5712, 4284, 714, 537), None);
    }

    /// A far pixel is confirmed by a depth of the other side within 1 % inside 6 pixels, the
    /// window cut at the image border (pxc-p4ni): the split of the far share rests on it.
    #[test]
    fn confirmation_window_and_tolerance() {
        let (w, h) = (20, 5);
        let mut other = vec![None; w * h];
        other[2 * w + 10] = Some(100.0);
        assert!(confirmed(&other, w, h, 4, 2, 100.9));
        assert!(!confirmed(&other, w, h, 4, 2, 102.0));
        assert!(!confirmed(&other, w, h, 3, 2, 100.0), "7 pixels away");
        assert!(!confirmed(&other, w, h, 19, 0, 100.0), "9 pixels away");
        assert!(confirmed(&other, w, h, 16, 4, 100.0), "the window is cut at the border");
    }

    /// The C8 split by the reference's near maps (pxc-uw0i): a point of our surface takes its class
    /// by place, so a displaced point near a near-fixed reference point stays near-fixed and is
    /// counted wrong there; a point near only far-made reference points is agreement, whatever its
    /// distance.
    #[test]
    fn near_fixed_class_by_place() {
        let cell = 0.5;
        let at = |x: f64| [x * cell, 0.0, 0.0];
        // The reference: fixed at 0 and 10 cells, far-made from 60 cells on.
        let rpoints = [at(0.0), at(10.0), at(60.0), at(70.0)];
        let fixed = [true, true, false, false];
        let rdist = [Some(0.1), None, Some(0.2), Some(0.3)];
        // Ours: 5 cells off the surface beside a fixed point (no reference surface within 2 cells),
        // on it beside one, and beside a far-made point 40 cells from the nearest fixed one.
        let points = [[5.0 * cell, 5.0 * cell, 0.0], at(12.0), at(50.0)];
        let dist = [Some(5.0 * cell), Some(0.0), Some(0.0)];
        let mut row = Row::default();
        c08_near_split(cell, (&rpoints, &fixed, &rdist), (&points, &dist), &mut row);
        let ours = |k: &str| row.ours.get(k).copied();
        assert_eq!(ours("near_fixed_area_share"), Some(2.0 / 3.0), "the displaced point stays");
        assert_eq!(ours("accuracy_by_area_near_fixed_within_2"), Some(0.5));
        assert_eq!(ours("accuracy_by_area_far_made_agreement_within_2"), Some(1.0));
        assert_eq!(row.reference.get("near_fixed_area_share").copied(), Some(0.5));
        assert_eq!(ours("completeness_by_area_near_fixed_within_2"), Some(0.5));
        assert_eq!(ours("completeness_by_area_far_made_agreement_within_2"), Some(1.0));
    }

    /// The by-area ruler (pxc-upea): a pixel on the axis stands for its footprint on a plane facing
    /// the camera, twice that on a plane at 60°, at most [`SLANT_CAP`] times it near grazing, and
    /// the footprint alone across a depth step of the drawn mesh; the weighted median follows the
    /// area, not the count.
    #[test]
    fn pixel_area_follows_range_and_slant() {
        use parallaxcraft_artifact::depth::DepthView;
        let (w, h, f, z0) = (17usize, 13usize, 1000.0, 4.0);
        let view = DepthView {
            view: 0,
            width: w as u32,
            height: h as u32,
            fx: f,
            fy: f,
            skew: 0.0,
            cx: 8.0,
            cy: 6.0,
            pose: Pose::identity(),
            from_physical: [1.0, 0.0, 0.0, 0.0],
        };
        // The plane z = z0 + k X of the camera frame, drawn: along each ray z = z0 / (1 - k x / f).
        let plane = |k: f64| -> Vec<f32> {
            (0..w * h).map(|i| (z0 / (1.0 - k * ((i % w) as f64 - 8.0) / f)) as f32).collect()
        };
        let i = 6 * w + 8;
        let footprint = z0 * z0 / (f * f);
        let area = |drawn: &[f32]| pixel_area(&view, drawn, i, z0) / footprint;
        assert!((area(&plane(0.0)) - 1.0).abs() < 1e-6);
        assert!((area(&plane(60f64.to_radians().tan())) - 2.0).abs() < 1e-4);
        assert!((area(&plane(85f64.to_radians().tan())) - SLANT_CAP).abs() < 1e-9);
        let mut step = plane(60f64.to_radians().tan());
        step[i + 1] *= 1.5;
        assert!((area(&step) - 1.0).abs() < 1e-9);
        assert!((area(&[]) - 1.0).abs() < 1e-9, "no drawn mesh");
        assert_eq!(weighted_quantiles(vec![(1.0, 1.0), (2.0, 1.0), (10.0, 9.0)]), Some([10.0, 10.0]));
        assert_eq!(weighted_quantiles(vec![(1.0, 0.0)]), None);
    }

    /// Our map at 1/4 of a 64 × 48 photo and the reference's at 1/2 (bead pxc-32da): the
    /// reference read on our grid, on its own grid (the same view at its level) and our depths on
    /// its grid all land where the pyramid convention puts a pixel. A half-pixel slip between the
    /// sizes would move every lifted pixel of the one-ruler row.
    #[test]
    fn the_reference_at_another_size_is_read_where_our_pixels_lie() -> Result<(), String> {
        use parallaxcraft_artifact::depth::{
            DepthHeader, DepthView, PhysicalCamera, PhysicalImage, VolumeBox,
        };
        let (pw, ph, f) = (64u32, 48u32, 50.0);
        let (w, h) = parallaxcraft_artifact::depth::level_size(pw, ph, 2);
        let view = DepthView {
            view: 0,
            width: w,
            height: h,
            fx: f / 4.0,
            fy: f / 4.0,
            skew: 0.0,
            cx: (f64::from(pw) / 2.0) / 4.0 - 0.5,
            cy: (f64::from(ph) / 2.0) / 4.0 - 0.5,
            pose: Pose::identity(),
            from_physical: [1.0, 0.0, 0.0, 0.0],
        };
        let mut level = DepthLevel::empty(w, h);
        level.depth.fill(3.0);
        level.valid.fill(true);
        let header = DepthHeader {
            image: PhysicalImage {
                image: parallaxcraft_types::ImageId(1),
                hash: ContentHash::from_bytes([7; 32]),
            },
            view,
            frame: ContentRef { payload: ContentHash::from_bytes([1; 32]), local: LocalId(0) },
            camera: PhysicalCamera {
                model: parallaxcraft_types::sensor::CameraModelKind::Frame,
                terms: FrameTerms { f, ..FrameTerms::default() },
                width: pw,
                height: ph,
            },
            size_level: 2,
            neighbours: vec![],
            absent: vec![],
            variant: "a".into(),
            kernel: "test".into(),
            params: BTreeMap::new(),
            work_volume: VolumeBox::axis_aligned([-1.0; 3], [1.0; 3]),
            outcome: MapOutcome::Depth,
            valid: u64::from(w * h),
            depth_range: None,
            coverage: None,
            partition: None,
            footprints: vec![],
            places: None,
        };
        let map =
            DepthMap { header, view_mask: vec![true; (w * h) as usize], levels: vec![level], reads: vec![] };
        // The reference at 1/2: a ramp in its own pixels, exact under bilinear reading.
        let (rw, rh) = parallaxcraft_artifact::depth::level_size(pw, ph, 1);
        let ramp = |u: f64, v: f64| 2.0 + 0.01 * u + 0.02 * v;
        let z = (0..rw * rh).map(|i| ramp(f64::from(i % rw), f64::from(i / rw)) as f32).collect();
        let reference = craft_psx::depth::DepthMap { camera: 0, level: 0, width: rw, height: rh, z };
        // On our grid: pixel u at 1/4 is (u + 0.5)·2 − 0.5 at 1/2.
        let ours = resample(&map, 0, &reference)?;
        let up = |p: usize| (p as f64 + 0.5) * 2.0 - 0.5;
        for (i, z) in ours.iter().enumerate() {
            let want = ramp(up(i % w as usize), up(i / w as usize));
            assert!(z.is_some_and(|z| (z - want).abs() < 1e-5), "pixel {i}: {z:?}, not {want}");
        }
        // On its own grid: the same view at level 1 reads each of its pixels back.
        assert_eq!(reference_level(&map, &reference)?, 1);
        let rview = view_at(&map, 1);
        assert_eq!((rview.width, rview.height), (rw, rh));
        let theirs = resample_on(&map, &rview, 1, &reference)?;
        for (i, z) in theirs.iter().enumerate() {
            let want = f64::from(reference.z[i]);
            assert!(z.is_some_and(|z| (z - want).abs() < 1e-5), "pixel {i}: {z:?}, not {want}");
        }
        // Ours on its grid: fine pixel x lies in coarse pixel x / 2.
        let coarse: Vec<Option<f64>> = (0..w * h).map(|i| Some(f64::from(i))).collect();
        let fine = regrid(&coarse, w as usize, 2, 1, (rw, rh));
        for (i, v) in fine.iter().enumerate() {
            let (x, y) = (i % rw as usize / 2, i / rw as usize / 2);
            assert_eq!(*v, Some((y * w as usize + x) as f64), "pixel {i}");
        }
        Ok(())
    }

    /// The region read from the stored project is the one its own summary export gives, axes as
    /// columns. Read transposed (until pxc-7l5l), the box left 7.6 % of the reference surface out
    /// of every same-input row.
    #[test]
    fn the_stored_region_is_the_exported_one() {
        let run = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/phone-28/reference-run");
        if !run.is_dir() {
            eprintln!("skipped: {} is absent (public snapshots leave it out)", run.display());
            return;
        }
        let files = std::fs::read_dir(&run)
            .unwrap()
            .flatten()
            .map(|e| e.path().join("phone-28.files"))
            .find(|p| p.is_dir())
            .unwrap();
        let (chunk, _) = craft_psx::chunk::first_frame(&Dir(files), &Limits::LARGE).unwrap();
        let (centre, axes, half) = region_box(&chunk.region.unwrap());
        let (c, a, h) = crate::cases::reference_region(&[run]).unwrap();
        assert!((Vector3::from(centre) - c).norm() < 1e-9);
        assert!((Vector3::from(half) - h).norm() < 1e-9);
        assert!((axes - a).norm() < 1e-9, "{axes} {a}");
    }
}
